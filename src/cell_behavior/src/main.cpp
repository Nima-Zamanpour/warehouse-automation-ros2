// Loads the behavior trees from a file and runs one of them once.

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
    BT::BehaviorTreeFactory factory;
    register_nodes(factory, node);
    factory.registerBehaviorTreeFromFile(node->declare_parameter<std::string>("tree_file"));
    auto blackboard = BT::Blackboard::create();
    const auto slots = node->declare_parameter<std::string>("slots");
    blackboard->set("slots", BT::convertFromString<BT::SharedQueue<std::string>>(slots));
    // Places of the shelves, for the trees that need them
    for (const std::string name : {"source", "line", "next"}) {
      blackboard->set(name, node->declare_parameter<std::string>(name, ""));
    }
    blackboard->set("all_slots", slots);
    const auto goals = node->declare_parameter<std::string>("goals", "");
    blackboard->set("goals", BT::convertFromString<BT::SharedQueue<std::string>>(goals));
    auto tree = factory.createTree(node->declare_parameter<std::string>("tree"), blackboard);

    do {
      rclcpp::spin_some(node);  // answers from ROS arrive here, between two ticks
      status = tree.tickOnce();
      tree.sleep(std::chrono::milliseconds(50));
    } while (rclcpp::ok() && status == BT::NodeStatus::RUNNING);
    tree.haltTree();
    if (rclcpp::ok()) {
      rclcpp::spin_some(node);
    }
    RCLCPP_INFO(node->get_logger(), "The tree ended with %s", BT::toStr(status).c_str());
  } catch (const std::exception & error) {
    status = BT::NodeStatus::FAILURE;
    RCLCPP_ERROR(node->get_logger(), "%s", error.what());
  }
  rclcpp::shutdown();
  return status == BT::NodeStatus::SUCCESS ? 0 : 1;
}
