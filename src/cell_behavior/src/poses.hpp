#pragma once

#include <algorithm>
#include <cmath>
#include <string>

#include <behaviortree_cpp/basic_types.h>
#include <geometry_msgs/msg/pose_stamped.hpp>

inline geometry_msgs::msg::PoseStamped make_pose(const std::string & frame, double x, double y, double z, double yaw)
{
  geometry_msgs::msg::PoseStamped pose;
  pose.header.frame_id = frame;
  pose.pose.position.x = x;
  pose.pose.position.y = y;
  pose.pose.position.z = z;
  pose.pose.orientation.z = std::sin(yaw / 2);
  pose.pose.orientation.w = std::cos(yaw / 2);
  return pose;
}

namespace BT
{
// Lets a tree file contain poses: "frame; x; y; z; yaw", in metres and degrees
template <>
inline geometry_msgs::msg::PoseStamped convertFromString(StringView text)
{
  std::string dense(text);
  dense.erase(std::remove(dense.begin(), dense.end(), ' '), dense.end());
  const auto parts = splitString(dense, ';');
  if (parts.size() != 5) {
    throw RuntimeError("A pose needs a frame, x, y, z and yaw: ", std::string(text));
  }
  double values[4];
  for (size_t i = 0; i < 4; ++i) {
    values[i] = convertFromString<double>(parts[i + 1]);
  }
  return make_pose(std::string(parts[0]), values[0], values[1], values[2], values[3] * M_PI / 180);
}
}  // namespace BT
