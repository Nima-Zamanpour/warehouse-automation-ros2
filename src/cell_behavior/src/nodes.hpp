#pragma once

#include <behaviortree_cpp/bt_factory.h>
#include <rclcpp/rclcpp.hpp>

// Makes the nodes of this package known to the factory, so that a tree file can use them by name.
//
// Every node has an output port "error". It is NONE after a success, and otherwise a name from ErrorCode.msg, or:
//   NO_SERVER   the other program is not running
//   REJECTED    the other program is busy
//   TRANSPORT   the mobile robot reported a failure
void register_nodes(BT::BehaviorTreeFactory & factory, const rclcpp::Node::SharedPtr & node);
