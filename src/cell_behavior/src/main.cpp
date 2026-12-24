// Loads a behavior tree from a file and runs it once.

#include <chrono>
#include <exception>
#include <memory>
#include <string>

#include <behaviortree_cpp/bt_factory.h>
#include <rclcpp/rclcpp.hpp>

#include "nodes.hpp"

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  const auto node = std::make_shared<rclcpp::Node>("cell_behavior");
  auto status = BT::NodeStatus::FAILURE;
  try {
    const auto file = node->declare_parameter<std::string>("tree_file");
    BT::BehaviorTreeFactory factory;
    register_nodes(factory, node);
    auto tree = factory.createTreeFromFile(file);

    do {
      rclcpp::spin_some(node);  // answers from ROS arrive here, between two ticks
      status = tree.tickOnce();
      tree.sleep(std::chrono::milliseconds(50));
    } while (rclcpp::ok() && status == BT::NodeStatus::RUNNING);
    tree.haltTree();
    RCLCPP_INFO(node->get_logger(), "The tree ended with %s", BT::toStr(status).c_str());
  } catch (const std::exception & error) {
    status = BT::NodeStatus::FAILURE;
    RCLCPP_ERROR(node->get_logger(), "%s", error.what());
  }
  rclcpp::shutdown();
  return status == BT::NodeStatus::SUCCESS ? 0 : 1;
}
