#!/usr/bin/env python3
"""The control of all mobile robots: takes orders (action move_shelf), and decides who drives where and when."""

import math
from pathlib import Path

import rclpy
from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from cell_interfaces.action import MoveShelf
from cell_interfaces.msg import ErrorCode, ShelfList
from cell_interfaces.srv import ReserveZone
from fleet_control.roads import Roads
from fleet_control.scheduler import Scheduler, Traffic
from geometry_msgs.msg import PoseStamped
from rclpy.action import ActionClient, ActionServer
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.task import Future
from std_msgs.msg import Bool

from isaacimi.ros_tools import spin


class Fleet(Node):
    def __init__(self) -> None:
        super().__init__("fleet")
        roads = Roads.load(Path(get_package_share_directory("fleet_control")) / "config" / "warehouse.yaml")
        shelves = self.declare_parameter("shelves", "stock1 stock2").value.split()  # the places with a shelf
        self.scheduler = Scheduler(roads, {place: place for place in shelves})
        self.traffic = Traffic(roads.zones)
        self.robots = {name: ActionClient(self, MoveShelf, f"/{name}/move_shelf") for name in roads.homes}
        self.create_service(ReserveZone, "fleet/reserve_zone", self.on_zone)
        self.server = ActionServer(self, MoveShelf, "move_shelf", self.execute)
        self.measured = {}  # poses of the shelves that a robot has put down, by place
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.shelf_publisher = self.create_publisher(ShelfList, "fleet/shelves", latched)
        self.publish_shelves()
        for name in self.robots:
            on_message = lambda message, name=name: self.on_out_of_order(name, message.data)  # noqa: E731
            self.create_subscription(Bool, f"/{name}/out_of_order", on_message, latched)
        self.create_timer(0.5, self.assign)
        self.get_logger().info(f"Fleet control ready for {', '.join(self.robots)}")

    def on_zone(self, request, response):
        if request.zone not in self.traffic.owners:
            self.get_logger().error(f"{request.robot} asks for the unknown zone '{request.zone}'")
        elif request.reserve:
            response.granted = self.traffic.reserve(request.robot, request.zone)
        else:
            self.traffic.release(request.robot, request.zone)
            response.granted = True
        return response

    async def execute(self, handle):
        result = MoveShelf.Result()
        try:
            order = self.scheduler.add(handle.request.source, handle.request.goal, (handle, Future()))
        except ValueError as error:
            result.error = ErrorCode(value=ErrorCode.INVALID_GOAL, message=str(error))
            handle.abort()
            return result
        self.get_logger().info(f"Order {order.number}: {order.source} to {order.goal}")
        answer = await order.data[1]
        if answer is None:
            result.error = ErrorCode(value=ErrorCode.MOTION_FAILED, message="The robot gave no answer")
        else:
            result = answer
        if result.error.value == ErrorCode.NONE:
            handle.succeed()
        else:
            handle.abort()
        return result

    def on_out_of_order(self, name: str, out_of_order: bool) -> None:
        robot = self.scheduler.robots[name]
        if out_of_order and not robot.out_of_order:
            self.get_logger().error(
                f"{name} is out of order and gets no more orders. It still blocks its part of the road. Bring it to "
                f"its home without a shelf, then call /{name}/return_to_service"
            )
        elif robot.out_of_order and not out_of_order:
            self.get_logger().info(f"{name} is back in service")
            robot.road, robot.at_home = self.scheduler.roads.homes[name].road, True
        robot.out_of_order = out_of_order

    def assign(self) -> None:
        for name, client in self.robots.items():
            self.scheduler.robots[name].connected = client.server_is_ready()
        for order in self.scheduler.assign():
            self.get_logger().info(f"Order {order.number} goes to {order.robot}")
            goal = MoveShelf.Goal(source=order.source, goal=order.goal)
            sent = self.robots[order.robot].send_goal_async(
                goal, feedback_callback=lambda message, order=order: self.on_feedback(order, message.feedback)
            )
            sent.add_done_callback(lambda future, order=order: self.on_accepted(order, future.result()))

    def publish_shelves(self) -> None:
        message = ShelfList()
        for place in self.scheduler.shelves:
            message.places.append(place)
            message.poses.append(self.measured.get(place) or self.planned_pose(place))
        self.shelf_publisher.publish(message)

    def planned_pose(self, place: str) -> PoseStamped:
        x, y, yaw = self.scheduler.roads.places[place].pose
        message = PoseStamped()
        message.header.frame_id = "map"
        message.pose.position.x, message.pose.position.y = x, y
        message.pose.orientation.z, message.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return message

    def on_feedback(self, order, feedback) -> None:
        if feedback.phase == "looking for the legs of the shelf":
            order.at_shelf = True
        elif feedback.phase == "picked up":
            self.scheduler.picked_up(order)
            self.measured.pop(order.source, None)
            self.publish_shelves()
        order.data[0].publish_feedback(feedback)

    def on_accepted(self, order, handle) -> None:
        if not handle.accepted:
            self.get_logger().warning(f"{order.robot} did not accept order {order.number}, which now waits again")
            self.scheduler.put_back(order)
            return
        handle.get_result_async().add_done_callback(lambda future: self.done(order, future.result()))

    def done(self, order, answer) -> None:
        success = answer is not None and answer.status == GoalStatus.STATUS_SUCCEEDED
        robot = self.scheduler.robots[order.robot]
        if success:
            self.scheduler.finish(order, True)
            self.measured[order.goal] = answer.result.shelf
            self.publish_shelves()
            robot.road, robot.at_home = self.scheduler.roads.places[order.goal].road, False
        elif self.scheduler.fail(order):
            self.get_logger().warning(f"{robot.name} failed on its way. Order {order.number} waits for another robot")
            return
        self.get_logger().info(f"Order {order.number} is {'done' if success else 'failed'}")
        order.data[1].set_result(None if answer is None else answer.result)


def main() -> None:
    rclpy.init()
    try:
        spin(Fleet())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
