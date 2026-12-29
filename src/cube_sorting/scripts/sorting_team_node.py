#!/usr/bin/env python3
"""Lets one or more arms sort the cubes of one bin. Offers the action sort_cube, and gives each cube to a free arm.

The action ends as soon as the arm has left the bin. Then the camera can look for the next cube, and another arm can
take it, while the first one still puts its own cube away.
"""

import rclpy
from cell_interfaces.action import SortCube
from cell_interfaces.msg import ErrorCode
from cube_sorting.team import Team
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.task import Future

from isaacimi.ros_tools import spin


class SortingTeam(Node):
    def __init__(self) -> None:
        super().__init__("sorting_team")
        arms = self.declare_parameter("arms", ["sorter"]).value
        self.team = Team(arms)
        self.clients_of = {arm: ActionClient(self, SortCube, f"{arm}/sort_cube") for arm in arms}
        self.serving = False
        self.free_arm = Future()  # done when an arm has finished
        self.arm_goal = None  # of the arm above the bin
        self.server = ActionServer(
            self, SortCube, "sort_cube", self.sort, goal_callback=self.on_goal, cancel_callback=self.on_cancel
        )
        self.get_logger().info(f"Ready with {', '.join(arms)}")

    def on_goal(self, _):
        if self.serving:
            return GoalResponse.REJECT
        self.serving = True
        return GoalResponse.ACCEPT

    def on_cancel(self, _):
        if self.arm_goal:
            self.arm_goal.cancel_goal_async()
        return CancelResponse.ACCEPT

    async def sort(self, goal):
        error = await self.give_to_an_arm(goal)
        self.arm_goal, self.serving = None, False
        if goal.is_cancel_requested:
            goal.canceled()
        elif error.value:
            goal.abort()
        else:
            goal.succeed()
        return SortCube.Result(error=error)

    async def give_to_an_arm(self, goal) -> ErrorCode:
        while (arm := self.team.start()) is None:
            await self.free_arm
            if goal.is_cancel_requested:
                return ErrorCode()
        if not self.clients_of[arm].server_is_ready():
            self.finish(arm)
            return ErrorCode(value=ErrorCode.MOTION_FAILED, message=f"{arm} is not running")

        out_of_bin = Future()  # its result is the error of the arm, or None

        def on_feedback(message):
            goal.publish_feedback(message.feedback)
            if message.feedback.out_of_bin and not out_of_bin.done():
                self.team.left_bin(arm)
                out_of_bin.set_result(None)

        def on_result(future):
            error = future.result().result.error
            if error.value == ErrorCode.BLOCKED and self.team.in_bin == arm:
                self.get_logger().error(f"{arm} is stuck above the bin")
                self.team.stuck(arm)  # it keeps the bin, so no other arm drives into it
            else:
                self.finish(arm)
            if not out_of_bin.done():
                out_of_bin.set_result(error)
            elif error.value:
                self.get_logger().warning(f"{arm} did not put its cube away: {error.message}")

        handle = await self.clients_of[arm].send_goal_async(goal.request, feedback_callback=on_feedback)
        if not handle.accepted:
            self.finish(arm)
            return ErrorCode(value=ErrorCode.MOTION_FAILED, message=f"{arm} did not accept the cube")
        self.arm_goal = handle
        self.get_logger().info(f"{arm} takes the {goal.request.color} cube")
        handle.get_result_async().add_done_callback(on_result)
        return await out_of_bin or ErrorCode()

    def finish(self, arm: str) -> None:
        self.team.finished(arm)
        waiting, self.free_arm = self.free_arm, Future()
        waiting.set_result(True)


def main() -> None:
    rclpy.init()
    try:
        spin(SortingTeam())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
