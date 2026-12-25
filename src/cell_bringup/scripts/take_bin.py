#!/usr/bin/env python3
"""Puts one bin from the delivered shelf on the conveyor, without the behavior tree. Useful to test the arm alone.

    ./cell.sh take middle_left
"""

import argparse
import sys

import rclpy
from action_msgs.msg import GoalStatus
from cell_interfaces.action import PlaceBin, TakeBin
from geometry_msgs.msg import PoseStamped
from rclpy.action import ActionClient

SLOTS = ["bottom_right", "bottom_left", "middle_right", "middle_left", "top_right", "top_left"]


def pose(x, y, z, qz=0.0, qw=1.0):
    message = PoseStamped()
    message.header.frame_id = "world"
    message.pose.position.x, message.pose.position.y, message.pose.position.z = x, y, z
    message.pose.orientation.z, message.pose.orientation.w = qz, qw
    return message


def run(node, action, name, goal):
    client = ActionClient(node, action, name)
    if not client.wait_for_server(30):
        sys.exit(f"The action {name} is not there. Is the station running?")
    future = client.send_goal_async(goal, feedback_callback=lambda message: print(message.feedback.phase))
    rclpy.spin_until_future_complete(node, future)
    if not future.result().accepted:
        sys.exit("The arm is busy")
    future = future.result().get_result_async()
    rclpy.spin_until_future_complete(node, future)
    if future.result().status != GoalStatus.STATUS_SUCCEEDED:
        sys.exit(f"Failed: {future.result().result.error.message}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slot", choices=SLOTS)
    slot = parser.parse_args().slot
    rclpy.init()
    node = rclpy.create_node("take_bin_client")
    run(node, TakeBin, "take_bin", TakeBin.Goal(shelf=pose(1.4975, 0.0, 0.0), slot=slot))
    run(node, PlaceBin, "place_bin", PlaceBin.Goal(place=pose(0.0, 1.0, 0.75, qz=0.70710678, qw=0.70710678)))
    print("Done")


if __name__ == "__main__":
    main()
