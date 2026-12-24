#!/usr/bin/env python3
"""Shows the whole cell once: the transporter brings the shelf, then the arm puts one bin on the table.

A plain list of steps that stops at the first error. Decisions are the job of the behavior tree.

    ./cell.sh demo [SLOT]
"""

import argparse
import math
import sys
import time

import rclpy
from cell_interfaces.action import PlaceBin, TakeBin
from geometry_msgs.msg import Pose, PoseArray, PoseStamped
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import String
from take_bin import SLOTS, pose, run
from tf2_geometry_msgs import do_transform_pose_stamped
from tf2_ros import Buffer, TransformListener

TRANSPORT = "/evorobot/shelf_transport"
SHELF, STATION = (4.57, -2.77), (4.0, 4.0)  # x, y in the map


def bring_shelf(node) -> PoseStamped:
    """Let the transporter bring the shelf. Returns where its lidar saw the shelf in the end."""
    statuses, shelves = [], []
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(String, f"{TRANSPORT}/status", lambda message: statuses.append(message.data), latched)
    node.create_subscription(PoseStamped, f"{TRANSPORT}/shelf", shelves.append, 1)
    jobs = node.create_publisher(PoseArray, f"{TRANSPORT}/job", 1)

    # The first status is an old one. Whatever comes after it belongs to this job.
    deadline = time.monotonic() + 60
    while not (statuses and jobs.get_subscription_count()):
        if time.monotonic() > deadline:
            sys.exit("The transporter does not answer. Is the cell running?")
        rclpy.spin_once(node, timeout_sec=0.1)
    shown = len(statuses)
    job = PoseArray(poses=[Pose(), Pose()])
    for target, (x, y) in zip(job.poses, (SHELF, STATION)):
        target.position.x, target.position.y = x, y
    jobs.publish(job)

    while True:
        rclpy.spin_once(node, timeout_sec=0.1)
        for status in statuses[shown:]:
            print(f"Transporter: {status}", flush=True)
            if status == "done":
                return shelves[-1]
            if status.startswith("failed"):
                sys.exit(1)
        shown = len(statuses)


def seen_from_arm(node, tf_buffer, shelf: PoseStamped) -> PoseStamped:
    """The pose in the frame of the arm. A shelf looks the same from both sides, so turn x away from the arm."""
    while not tf_buffer.can_transform("world", shelf.header.frame_id, Time()):
        rclpy.spin_once(node, timeout_sec=0.1)
    result = do_transform_pose_stamped(shelf, tf_buffer.lookup_transform("world", shelf.header.frame_id, Time()))
    yaw = 2 * math.atan2(result.pose.orientation.z, result.pose.orientation.w)
    if math.cos(yaw) < 0:
        yaw += math.pi
    position = result.pose.position
    print(f"Shelf at x={position.x:.3f} m, y={position.y:.3f} m, {math.degrees(math.remainder(yaw, math.tau)):.1f} degrees")
    return pose(position.x, position.y, 0.0, qz=math.sin(yaw / 2), qw=math.cos(yaw / 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slot", nargs="?", default="middle_left", choices=SLOTS)
    slot = parser.parse_args().slot
    rclpy.init()
    node = rclpy.create_node("demo")
    tf_buffer = Buffer()
    TransformListener(tf_buffer, node)
    shelf = seen_from_arm(node, tf_buffer, bring_shelf(node))
    run(node, TakeBin, "take_bin", TakeBin.Goal(shelf=shelf, slot=slot))
    run(node, PlaceBin, "place_bin", PlaceBin.Goal(place=pose(0.0, -1.0, 0.75, qz=-0.70710678, qw=0.70710678)))
    print("Done")


if __name__ == "__main__":
    main()
