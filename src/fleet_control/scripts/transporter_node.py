#!/usr/bin/env python3
"""Runs on each mobile robot: carries shelves between the places of warehouse.yaml and follows the traffic rules.

Finding a shelf, driving below it and lifting it come from the shelf transport node of isaacimi. New here are the road
with its zones, and the action move_shelf.

    transporter_node.py --robot amr1
"""

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from cell_interfaces.action import MoveShelf
from cell_interfaces.msg import ErrorCode
from cell_interfaces.srv import ReserveZone
from fleet_control.roads import Roads
from nav2_msgs.action import NavigateThroughPoses
from nav2_msgs.msg import SpeedLimit
from rclpy.action import ActionClient, ActionServer, GoalResponse
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.task import Future
from std_msgs.msg import Bool
from std_srvs.srv import Trigger

sys.path.append(str(Path(os.environ.get("CELL_WORKSPACE", "/ws")) / "isaacimi" / "examples" / "nodes"))
from geometry_msgs.msg import PoseStamped  # noqa: E402
from shelf_transport_node import (  # noqa: E402
    CAREFUL, FAST, LOADED, LOWERED, RAISED, ROBOT_SIZE, SHELF_SIZE, JobFailed, ShelfTransport, to_message,
)  # fmt: skip

from isaacimi.ros_tools import spin  # noqa: E402
from isaacimi.shelf_docking import find_shelf, in_front, turned_like, wrap  # noqa: E402
from isaacimi.sim2d.motion import compose, relative  # noqa: E402

PASSED = 0.8  # m from a point of the road: the robot is through
CONFIG = Path(get_package_share_directory("fleet_control")) / "config"
HOME_AFTER = 1.0  # s without an order
AT_HOME = 0.5  # m from its home: a person has brought the robot back
TRIES = 3


class Transporter(ShelfTransport):
    def __init__(self, robot: str, roads: Roads) -> None:
        super().__init__(robot, nav2=True)
        self.robot, self.roads, self.home = robot, roads, roads.homes[robot]
        self.point = None  # the last point of the road, or None at home
        self.zones = []  # that this robot owns, in driving direction
        self.load = None  # pose of the shelf on the robot
        self.delivered = None  # pose of the shelf in the map
        self.answer = None  # future of the order in progress
        self.next_job = None  # an order that came while the robot was on its way home
        self.going_home = self.out_of_order = False
        self.idle_since = 0.0
        self.traffic = self.create_client(ReserveZone, "/fleet/reserve_zone")
        self.through = ActionClient(self, NavigateThroughPoses, "navigate_through_poses")
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.fault_publisher = self.create_publisher(Bool, "out_of_order", latched)
        self.fault_publisher.publish(Bool(data=False))
        self.create_service(Trigger, "return_to_service", self.on_return)
        self.server = ActionServer(self, MoveShelf, "move_shelf", self.execute, goal_callback=self.on_goal)

    # Orders

    def on_goal(self, goal) -> GoalResponse:
        known = goal.source in self.roads.places and goal.goal in self.roads.places
        free = self.answer is None and not self.out_of_order
        return GoalResponse.ACCEPT if known and free else GoalResponse.REJECT

    async def execute(self, handle):
        self.answer, self.goal_handle = Future(), handle
        job = self.carry(self.roads.places[handle.request.source], self.roads.places[handle.request.goal])
        if self.job is None:
            self.job = job
        else:
            self.next_job = job  # the way home ends at the next point of the road
        error = await self.answer
        self.answer = None
        result = MoveShelf.Result()
        if error:
            result.error = ErrorCode(value=ErrorCode.MOTION_FAILED, message=error)
            handle.abort()
        else:
            result.shelf = self.delivered
            handle.succeed()
        return result

    def say(self, status: str) -> None:
        super().say(status)
        if getattr(self, "answer", None) is not None:
            self.goal_handle.publish_feedback(MoveShelf.Feedback(robot=self.robot, phase=status))

    def tick(self) -> None:
        if self.job is None and not self.out_of_order:
            if self.next_job is not None:
                self.job, self.next_job = self.next_job, None
            elif self.point is not None and self.answer is None and self.now - self.idle_since > HOME_AFTER:
                self.going_home, self.job = True, self.go_home()
        super().tick()

    def finish(self, result: bool, status: str) -> None:
        was_going_home, self.going_home = self.going_home, False
        super().finish(result, "waiting for a job" if was_going_home and result else status)
        self.idle_since = self.now
        # A robot that failed keeps its zones, because it still stands there. A person has to look at it.
        self.out_of_order = not result
        self.fault_publisher.publish(Bool(data=self.out_of_order))
        if self.out_of_order and self.next_job is not None:
            self.next_job = None  # it failed on its way home, so it cannot start the order that it has just accepted
        if self.answer is not None and self.next_job is None and not self.answer.done():
            self.answer.set_result("" if result else status)

    def on_return(self, request, response):
        """A person has repaired the robot, taken the shelf off it and brought it home."""
        if not self.out_of_order:
            response.message = "The robot is not out of order"
        elif self.job is not None:
            response.message = "The robot is already on its way back into service"
        elif not self.poses or not self.navigator.is_ready():
            response.message = "The robot does not know where it is yet"
        elif np.hypot(*(self.own_pose[:2] - np.array(self.home.pose[:2]))) > AT_HOME:
            x, y, _ = self.home.pose
            response.message = f"Bring the robot to its home first: x={x:.1f}, y={y:.1f}"
        else:
            self.job = self.return_to_service()
            response.success = True
        return response

    # What a robot does. Every ``yield`` waits for the next control step.

    def return_to_service(self):
        """Forget everything from before the fault. ``carry`` lowers the lift and tells Nav2 about the load."""
        self.point, self.load, self.footprint = None, None, ROBOT_SIZE
        for zone in self.roads.zones:  # all of them, as the robot can also be in the queue for one
            yield from self.ask(zone, False)
        self.zones = []

    def carry(self, source, goal):
        yield from self.wait_until(lambda: self.poses and self.scan_count and self.lift is not None, 20, "sensor data")
        yield from self.wait_until(self.navigator.is_ready, 60, "SLAM and Nav2")
        # The lidar looks below shelves and does not see their boards. The lowered robot fits under them.
        yield from self.set_lift(LOWERED)
        yield from self.navigator.set_load(None)

        self.say(f"driving to {source.name}")
        yield from self.follow(source.road, FAST, source.heading)
        yield from self.fetch(source)
        self.say(f"carrying the shelf to {goal.name}")
        yield from self.follow(goal.road, LOADED)
        yield from self.deliver(goal)

    def go_home(self):
        self.say("driving home")
        yield from self.follow(self.home.road, FAST, self.home.pose[2], until=lambda: self.next_job is not None)
        if self.next_job is not None:
            return
        home = np.array(self.home.pose)
        yield from self.travel([home], [home], FAST)
        self.point = None
        yield from self.keep_only([])

    def fetch(self, place):
        """Drive below a shelf, lift it and take it back to the road."""
        expected = np.array([*place.pose[:2], place.heading])
        look_out = np.array(place.look_out)
        yield from self.travel([look_out], [look_out], FAST)
        self.say("looking for the legs of the shelf")
        shelf = yield from self.look_for(self.to_odom(expected))
        yield from self.drive_to(in_front(shelf, place.distance), CAREFUL)
        self.say("driving under the shelf")
        shelf = yield from self.drive_under(shelf)
        self.say("lifting")
        yield from self.set_lift(RAISED)
        self.load = relative(self.pose, shelf)
        self.footprint = SHELF_SIZE
        yield from self.navigator.set_load(self.load)
        if place.side:
            side = np.array([*place.side, self.own_pose[2]])
            yield from self.drive_to(lambda: self.to_odom(side), CAREFUL)
        else:
            yield from self.drive_to(in_front(shelf, place.distance), CAREFUL)
        yield from self.back_to_road(LOADED)
        self.say("picked up")

    def deliver(self, place):
        """Put the shelf down at its place, and measure where it really stands."""
        x, y, yaw = place.pose
        # A shelf looks the same from both sides. Take the one with which the robot stands as planned.
        targets = [compose(np.array([x, y, yaw + turn]), relative(self.load, np.zeros(3))) for turn in (0, math.pi)]
        target = min(targets, key=lambda pose: abs(wrap(pose[2] - place.heading)))
        entry = np.array([*place.side, target[2]]) if place.side else in_front(target, place.distance)
        yield from self.travel([entry], [entry], LOADED)
        yield from self.drive_to(lambda: self.to_odom(target), CAREFUL)
        self.say("putting it down")
        yield from self.set_lift(LOWERED)
        self.footprint = ROBOT_SIZE
        yield from self.navigator.set_load(None)

        self.say("leaving")
        yield from self.drive_to(in_front(self.pose, place.distance), CAREFUL)
        yield from self.set_lift(RAISED)
        goal = self.to_odom(turned_like(np.array(place.pose), target[2] + self.load[2]))
        found = find_shelf(self.points, self.sensor, goal)
        self.load = None
        if found is None:
            raise JobFailed("the shelf is not where it was put down")
        self.show(found)
        self.delivered = PoseStamped(pose=to_message(turned_like(compose(self.correction, found), place.pose[2])))
        self.delivered.header.stamp, self.delivered.header.frame_id = self.get_clock().now().to_msg(), "map"
        self.say(
            f"the shelf is {100 * np.linalg.norm(found[:2] - goal[:2]):.1f} cm and "
            f"{math.degrees(abs(wrap(found[2] - goal[2]))):.1f} degrees from its goal"
        )
        yield from self.set_lift(LOWERED)
        yield from self.back_to_road(FAST)

    # The road

    def back_to_road(self, limits):
        point = self.roads.points[self.roads.names.index(self.point)]
        pose = np.array([point.x, point.y, self.own_pose[2]])
        yield from self.travel([pose], [pose], limits)

    def follow(self, goal: str, limits, heading: float | None = None, until=lambda: False):
        """Follow the road. Drive into a zone only after it was reserved, and give it back after leaving it."""
        points = self.roads.route(self.point, goal)
        while points and not until():
            if not (yield from self.reserve(points[0].zone)):
                self.say(f"waiting for zone {points[0].zone}")
                while not (yield from self.reserve(points[0].zone)):
                    yield from self.pause(0.3)
            # If the zone after it is free as well, there is no need to stop between them
            ahead, borders = [points[0]], 0
            for point in points[1:]:
                if point.zone != ahead[-1].zone:
                    borders += 1
                    if borders > 1 or not (yield from self.reserve(point.zone)):
                        break
                ahead.append(point)
            at_goal = len(ahead) == len(points)
            yield from self.drive_through(ahead, limits, heading if at_goal else None)
            self.point = ahead[-1].name
            yield from self.keep_only([ahead[-1].zone])
            points = points[len(ahead) :]

    def drive_through(self, points: list, limits, heading: float | None):
        yaw = self.own_pose[2] if heading is None else heading
        for _ in range(TRIES):
            points = yield from self.try_to_drive_through(points, limits, yaw, heading is not None)
            if not points:
                return
            self.say("waiting, Nav2 found no way")
            yield from self.pause(5)
        raise JobFailed(f"Nav2 found no way to {points[-1].name}")

    def try_to_drive_through(self, points: list, limits, yaw: float, turn: bool):
        """Returns the points that are left, or none if the robot has arrived.

        The points that it has passed are not among them: it has given their zones back, so it must not return there.
        ``turn`` says that it matters where the robot looks in the end.
        """
        self.navigator.limit_publisher.publish(SpeedLimit(percentage=True, speed_limit=100 * limits[0] / FAST[0]))
        request = NavigateThroughPoses.Goal(behavior_tree=str(CONFIG / "follow_road.xml"))
        for point in points:
            pose = PoseStamped(pose=to_message((point.x, point.y, yaw)))
            pose.header.frame_id = "map"
            request.poses.append(pose)
        answer = self.through.send_goal_async(request)
        yield from self.wait_until(answer.done, 10, "Nav2")
        if not answer.result().accepted:
            return points
        self.navigator.goal, self.navigator.close_since = answer.result(), None
        result = self.navigator.goal.get_result_async()
        start, passed = self.now, 0
        end = np.array([points[-1].x, points[-1].y, yaw])
        while not result.done():
            if self.now - start > 300:
                raise JobFailed("timeout while waiting for Nav2 to arrive")
            position = self.own_pose[:2]
            while passed < len(points) and np.hypot(*(position - (points[passed].x, points[passed].y))) < PASSED:
                yield from self.keep_only([p.zone for p in points[passed:]])
                passed += 1
            if self.navigator.hesitates(end):
                self.navigator.cancel()
                if turn:
                    here = np.array([*self.own_pose[:2], yaw])
                    yield from self.drive_to(lambda: self.to_odom(here), CAREFUL)
                return []
            yield
        self.navigator.goal = None
        if result.result().status == GoalStatus.STATUS_SUCCEEDED:
            return []
        return points[passed:] or points[-1:]

    def reserve(self, zone: str):
        if zone in self.zones:
            return True
        granted = yield from self.ask(zone, True)
        if granted:
            self.zones.append(zone)
        return granted

    def keep_only(self, zones: list):
        for zone in [zone for zone in self.zones if zone not in zones]:
            yield from self.ask(zone, False)
            self.zones.remove(zone)

    def ask(self, zone: str, reserve: bool):
        yield from self.wait_until(self.traffic.service_is_ready, 60, "the fleet control")
        answer = self.traffic.call_async(ReserveZone.Request(robot=self.robot, zone=zone, reserve=reserve))
        yield from self.wait_until(answer.done, 10, "the fleet control")
        return answer.result().granted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--robot", required=True, help="name in warehouse.yaml, and namespace")
    arguments = parser.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    rclpy.init()
    node = Transporter(arguments.robot, Roads.load(CONFIG / "warehouse.yaml"))
    try:
        spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
