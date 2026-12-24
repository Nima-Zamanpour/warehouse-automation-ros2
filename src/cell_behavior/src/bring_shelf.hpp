#pragma once

#include <memory>
#include <optional>
#include <string>

#include <behaviortree_cpp/action_node.h>
#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

// Lets the mobile robot bring a shelf. It works with topics: a job goes out, and the status says when it is done.
class BringShelf : public BT::StatefulActionNode
{
public:
  BringShelf(const std::string & name, const BT::NodeConfig & config, const rclcpp::Node::SharedPtr & node);

  static BT::PortsList providedPorts();

private:
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;
  void onHalted() override;

  void on_status(const std::string & status);
  bool is_connected() const;
  bool is_idle() const;
  void send_job();
  std::optional<geometry_msgs::msg::PoseStamped> delivered_shelf() const;
  BT::NodeStatus fail(const std::string & error, const std::string & message);

  rclcpp::Node::SharedPtr node_;
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr job_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr status_subscription_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr shelf_subscription_;
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;

  std::string status_;  // the last one, empty before the first
  std::optional<geometry_msgs::msg::PoseStamped> shelf_;  // where the lidar saw it during this job
  bool sent_ = false, done_ = false;
  rclcpp::Time start_;
};
