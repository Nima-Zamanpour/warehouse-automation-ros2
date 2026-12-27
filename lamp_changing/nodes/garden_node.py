#!/usr/bin/env python3
"""The simulated garden as a ROS 2 robot: takes cmd_vel and gives the clock, odometry, 3D points and two flat scans.

The service `change_bulb` lets the arms change the bulb of the lamp above the robot. While they plan a way, the simulated time
stands still.

The platform follows its speed commands without wheel physics. Its odometry drifts: the way comes from wheels that slip,
the heading from the gyro in the lidar.
"""

import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.task import Future
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan, PointCloud2, PointField
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from change import Change  # noqa: E402
from garden import START, build_garden, fold_arms  # noqa: E402
from isaacimi.sim2d.motion import compose, relative  # noqa: E402
from husky import RACK  # noqa: E402
from lidar import flat_scan, scan  # noqa: E402
from night import Bulbs, Night  # noqa: E402
from robot import STEP  # noqa: E402
from scene import Wind  # noqa: E402

TICK = 0.01  # s
FASTEST, TURN = 0.8, 1.2  # m/s and rad/s. A Husky can do 1 m/s
SPEED_UP, TURN_UP = 1.0, 2.0  # m/s^2 and rad/s^2
SLAM_BAND = (0.25, 1.1)  # heights of things that do not move: below the lamps
DRIVE_BAND = (0.15, 1.6)  # everything that the robot could hit, up to the top of the lidar


class Odometer:
    """The way from the wheels, which slip, and the turn from the gyro"""

    def __init__(self, start, random):
        self.pose, self.random = np.array(start, float), random
        self.slip = 1 + random.normal(0, 0.02)
        self.scale = 1 + random.normal(0, 0.005)
        self.bias = np.radians(random.normal(0, 0.03))  # rad/s, left after setting it to zero

    def update(self, motion, seconds):
        """When the wheels stand still, so does the heading. Otherwise the gyro would drift by some degrees while the arms
        work, and the SLAM only corrects that after the robot has driven on."""
        if np.abs(motion).max() < 1e-9:
            return
        way, side, turn = motion
        noise = self.random.normal(0, 1, 3)
        way = way * self.slip + 0.04 * np.sqrt(abs(way)) * noise[0]
        side += 0.02 * np.sqrt(abs(motion[0])) * noise[1]  # wheels of a Husky slide sideways in every turn
        turn = turn * self.scale + self.bias * seconds + np.radians(0.015) * np.sqrt(seconds) * noise[2]
        self.pose = compose(self.pose, np.array([way, side, turn]))


class GardenNode(Node):
    def __init__(self):
        super().__init__("garden")
        seed = self.declare_parameter("seed", 1).value
        lamps = self.declare_parameter("lamps", 4).value
        self.speed = self.declare_parameter("speed", 1.0).value
        self.garden = build_garden(seed, lamps)
        self.m, self.d = self.garden.model, mujoco.MjData(self.garden.model)
        fold_arms(self.m, self.d, self.garden.joints)
        self.random, self.wind = np.random.default_rng(seed), Wind(self.m, seed=seed)
        self.bulbs, self.slots, self.empty = Bulbs(self.m, self.d, lamps), list(range(len(RACK))), set()
        self.arms = self.job = self.answer = None  # what the arms are doing
        self.jobs = []
        self.pose, self.v, self.command, self.heard = np.array(START), np.zeros(2), np.zeros(2), -1.0
        # The map starts at the true place, so that it is easy to compare with the real garden
        self.odometry = Odometer(START, np.random.default_rng(seed))
        self.body = self.m.body("robot").id
        mujoco.mj_forward(self.m, self.d)
        own = self.m.body_rootid[self.m.geom_bodyid] == self.body
        fixed = self.m.body_weldid[self.m.geom_bodyid] == 0
        self.hull = np.flatnonzero(own & fixed)  # the whole Husky, mount and mast. MuJoCo itself watches the arms
        top = self.d.geom_xpos[:, 2] + self.m.geom_aabb[:, 5]
        shown = (self.m.geom_rgba[:, 3] > 0) & (self.m.geom_type != mujoco.mjtGeom.mjGEOM_PLANE)
        inner = np.array(["socket" in self.m.body(b).name for b in self.m.geom_bodyid])  # inside the shade
        inner |= np.array(["shown" in self.m.body(b).name for b in self.m.geom_bodyid])
        inner |= self.m.geom_group == 4  # helpers that nobody sees
        self.others = np.flatnonzero(~own & shown & ~inner & (top > 0.05))  # without the ground and the path
        self.closest, self.touched = 9.0, set()

        self.clock = self.create_publisher(Clock, "/clock", 10)
        self.odom = self.create_publisher(Odometry, "odom", 10)
        self.points = self.create_publisher(PointCloud2, "points", 2)
        self.low = self.create_publisher(LaserScan, "scan", 5)
        self.all = self.create_publisher(LaserScan, "scan_obstacles", 5)
        self.true_pose = self.create_publisher(PoseStamped, "truth/pose", 5)  # only to check the results
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.report = self.create_publisher(String, "truth/report", latched)
        self.results = self.create_publisher(String, "truth/bulbs", latched)
        self.create_service(Trigger, "change_bulb", self.on_change)
        self.tf, self.fixed = TransformBroadcaster(self), StaticTransformBroadcaster(self)
        self.create_subscription(Twist, "cmd_vel", self.on_command, qos_profile_sensor_data)
        self.mast = self.d.site("lidar").xpos - [*START[:2], 0]
        self.fixed.sendTransform(self.transform("base_link", "lidar", (self.mast[0], 0.0, 0.0), self.mast[2]))

    def on_command(self, message):
        self.command, self.heard = np.array([message.linear.x, message.angular.z]), self.d.time

    async def on_change(self, request, response):
        """answers when the arms are done"""
        if self.arms:
            response.message = "the arms are busy"
            return response
        far = np.hypot(*(np.array(self.garden.hooks)[:, :2] - self.pose[:2]).T)
        k = int(far.argmin())
        if far[k] > 1.2:  # the cameras see that
            response.message = "no lamp here"
            return response
        self.answer = Future()
        self.v[:] = 0
        self.arms = Night(self.garden, self.d, self.bulbs, k, self.pose, self.wind, len(self.jobs), k in self.empty)
        self.job = Change(self.arms, self.slots, k in self.empty)
        self.job.tell = lambda text: self.get_logger().info(f"arms: {text}")
        self.motion, self.began = self.job.change(), self.d.time
        response.message = await self.answer
        response.success = response.message == "done"
        return response

    def work(self):
        """the arms do one step"""
        why = "running"
        try:
            next(self.motion)
        except StopIteration as end:
            why = end.value or "done"
        self.arms.command()
        self.wind.gust_for(STEP)
        self.bulbs.rest()
        mujoco.mj_step(self.m, self.d, round(STEP / self.m.opt.timestep))
        self.arms.measure()
        if why != "running":
            self.end_work(why)

    def end_work(self, why):
        a, k = self.arms, self.arms.k
        (self.empty.add if self.job.lamp_empty else self.empty.discard)(k)
        self.jobs.append(
            dict(
                lamp=k, says=why, good=a.finish(), seconds=round(self.d.time - self.began), squeeze=round(a.hardest),
                bumps={"-".join(p): v for p, v in a.bumps.items() if v[1] > 5}, notes=self.job.notes,
            )
        )  # fmt: skip
        self.results.publish(String(data=json.dumps(dict(jobs=self.jobs, missed_box=self.bulbs.missed))))
        self.arms = None
        self.answer.set_result(why)

    def stamp(self):
        return Time(nanoseconds=round(self.d.time * 1e9)).to_msg()

    def transform(self, parent, child, pose, height=0.0):
        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = self.stamp(), parent, child
        t.transform.translation.x, t.transform.translation.y = float(pose[0]), float(pose[1])
        t.transform.translation.z = float(height)
        t.transform.rotation.w, t.transform.rotation.z = float(np.cos(pose[2] / 2)), float(np.sin(pose[2] / 2))
        return t

    def drive(self):
        command = self.command if self.d.time - self.heard < 0.5 else np.zeros(2)
        command = np.clip(command, [-FASTEST, -TURN], [FASTEST, TURN])
        most = np.array([SPEED_UP, TURN_UP]) * TICK
        self.v += np.clip(command - self.v, -most, most)
        before, middle = self.pose.copy(), self.pose[2] + self.v[1] * TICK / 2
        self.pose = self.pose + TICK * np.array([self.v[0] * np.cos(middle), self.v[0] * np.sin(middle), self.v[1]])
        self.m.body_pos[self.body, :2] = self.pose[:2]
        self.m.body_quat[self.body] = [np.cos(self.pose[2] / 2), 0, 0, np.sin(self.pose[2] / 2)]
        self.odometry.update(relative(before, self.pose), TICK)

    def tell_odometry(self):
        t = self.transform("odom", "base_link", self.odometry.pose)
        self.tf.sendTransform(t)
        o = Odometry()
        o.header, o.child_frame_id = t.header, "base_link"
        o.pose.pose.position.x, o.pose.pose.position.y = t.transform.translation.x, t.transform.translation.y
        o.pose.pose.orientation = t.transform.rotation
        o.twist.twist.linear.x, o.twist.twist.angular.z = map(float, self.v)
        self.odom.publish(o)
        p = PoseStamped()
        p.header.stamp, p.header.frame_id = t.header.stamp, "map"
        p.pose.position.x, p.pose.position.y = map(float, self.pose[:2])
        p.pose.orientation = self.transform("map", "", self.pose).transform.rotation
        self.true_pose.publish(p)

    def tell_scan(self):
        around, own = scan(self.m, self.d, self.random)
        c, s = np.cos(self.pose[2]), np.sin(self.pose[2])
        turn, move = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), self.d.site("lidar").xpos
        around, own = (around - move) @ turn, (own - move) @ turn  # as seen from the lidar
        cloud = np.zeros((len(around) + len(own), 4), np.float32)  # the last number is 1 on the robot itself
        cloud[: len(around), :3], cloud[len(around) :, :3], cloud[len(around) :, 3] = around, own, 1
        p = PointCloud2(height=1, width=len(cloud), point_step=16, row_step=16 * len(cloud), is_dense=True)
        p.header.stamp, p.header.frame_id = self.stamp(), "lidar"
        p.fields = [PointField(name=n, offset=4 * i, datatype=7, count=1) for i, n in enumerate(("x", "y", "z", "own"))]
        p.data = cloud.tobytes()
        self.points.publish(p)
        for topic, band in ((self.low, SLAM_BAND), (self.all, DRIVE_BAND)):
            ranges = flat_scan(around, *(h - self.mast[2] for h in band))
            f = LaserScan(header=p.header, angle_min=-np.pi, scan_time=0.1, range_min=0.3, range_max=20.0)
            f.angle_increment = 2 * np.pi / len(ranges)
            f.angle_max = np.pi - f.angle_increment
            f.ranges = ranges.astype(np.float32).tolist()
            topic.publish(f)

    def watch(self):
        """How close does the robot get to something, and does it touch anything?"""
        near = (
            np.linalg.norm(self.d.geom_xpos[self.others, :2] - self.pose[:2], axis=1) - self.m.geom_rbound[self.others]
        )
        for g in self.others[near < 1.2]:
            for h in self.hull:
                far = mujoco.mj_geomDistance(self.m, self.d, h, g, 1.0, None)
                self.closest = min(self.closest, far)
                if far <= 0:
                    self.touched.add(int(g))
        for c in self.d.contact[: self.d.ncon]:
            self.touched.update(int(g) for g in c.geom if g in self.others)
        lamps = ";".join(
            f"{x:.3f},{y:.3f},{z:.3f},{a:.3f}" for (x, y, z), a in zip(self.garden.hooks, self.garden.poles)
        )
        self.report.publish(String(data=f"{self.closest:.3f}|{len(self.touched)}|{lamps}"))

    def run(self):
        steps, k, start = round(TICK / self.m.opt.timestep), 0, time.time()
        while rclpy.ok():
            if self.arms:  # the platform stands still
                for _ in range(round(2 * TICK / STEP)):
                    if self.arms:
                        self.work()
                k += 2 - k % 2
            else:
                self.drive()
                self.wind.gust_for(TICK)
                self.bulbs.rest()
                mujoco.mj_step(self.m, self.d, steps)
                k += 1
            self.clock.publish(Clock(clock=self.stamp()))
            if k % 2 == 0:
                self.tell_odometry()
            if k % (50 if self.arms else 10) == 0:  # while it stands still, fewer are enough
                self.tell_scan()
            if k % 20 == 5:  # not while the arms work, because then they touch the lamp
                self.watch()
            for _ in range(3):
                rclpy.spin_once(self, timeout_sec=0)
            late = time.time() - start - k * TICK / self.speed
            if late < 0:
                time.sleep(-late)
            elif late > 0.5:  # too slow for this speed: go on from here
                start += late


if __name__ == "__main__":
    rclpy.init()
    try:
        GardenNode().run()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
