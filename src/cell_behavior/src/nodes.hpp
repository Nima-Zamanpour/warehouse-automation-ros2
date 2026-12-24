#pragma once

#include <behaviortree_cpp/bt_factory.h>
#include <rclcpp/rclcpp.hpp>

// Makes the nodes of this package known to the factory, so that a tree file can use them by name.
void register_nodes(BT::BehaviorTreeFactory & factory, const rclcpp::Node::SharedPtr & node);
