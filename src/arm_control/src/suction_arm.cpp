#include "arm_control/suction_arm.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

#include <moveit/robot_state/conversions.hpp>
#include <tf2_eigen/tf2_eigen.hpp>

using Eigen::Isometry3d;
using Eigen::Vector3d;
using namespace std::chrono_literals;

namespace arm_control
{
namespace
{
// MoveIt runs in the namespace of the node. It does not find that out by itself.
std::string namespace_of(const rclcpp::Node & node)
{
  const std::string name = node.get_namespace();
  return name == "/" ? "" : name;
}
}  // namespace

Isometry3d transform(const Vector3d & position, double yaw)
{
  return Eigen::Translation3d(position) * Eigen::AngleAxisd(yaw, Vector3d::UnitZ());
}

moveit_msgs::msg::CollisionObject make_object(const std::string & id, const std::string & frame)
{
  moveit_msgs::msg::CollisionObject object;
  object.id = id;
  object.header.frame_id = frame;
  object.pose.orientation.w = 1.0;
  object.operation = moveit_msgs::msg::CollisionObject::ADD;
  return object;
}

void add_box(moveit_msgs::msg::CollisionObject & object, const Isometry3d & pose, const Vector3d & size)
{
  shape_msgs::msg::SolidPrimitive box;
  box.type = shape_msgs::msg::SolidPrimitive::BOX;
  box.dimensions = {size.x(), size.y(), size.z()};
  object.primitives.push_back(box);
  object.primitive_poses.push_back(tf2::toMsg(pose));
}

SuctionArm::SuctionArm(const rclcpp::Node::SharedPtr & node, const Settings & settings)
: node_(node),
  arm_(node, moveit::planning_interface::MoveGroupInterface::Options(
    "arm", "robot_description", namespace_of(*node))),
  scene_(namespace_of(*node)),
  settings_(settings),
  tf_buffer_(node->get_clock()),
  tf_listener_(tf_buffer_)
{
  arm_.setEndEffectorLink(settings.tcp);
  arm_.setPlanningPipelineId(settings.pipeline);
  arm_.setPlannerId(settings.planner);
  arm_.setPlanningTime(5.0);
  arm_.setMaxVelocityScalingFactor(0.5);
  arm_.setMaxAccelerationScalingFactor(0.4);
  add_obstacles();

  const std::string gripper = settings.gripper_namespace.empty() ? "" : settings.gripper_namespace + "/";
  validity_ = node_->create_client<moveit_msgs::srv::GetStateValidity>("check_state_validity");
  suction_ = node_->create_client<std_srvs::srv::SetBool>(gripper + "suction");
  holding_subscription_ = node_->create_subscription<std_msgs::msg::Bool>(
    gripper + "holding", 1,
    [this](const std_msgs::msg::Bool & message) { on_holding(message.data); });
}

SuctionArm::~SuctionArm() { wait_for_worker(); }

void SuctionArm::wait_for_worker()
{
  if (worker_.joinable()) {
    worker_.join();
  }
}

// Motions

void SuctionArm::go_to(const Isometry3d & tool, Watch watch)
{
  // Joint goals from the closest solution give shorter ways than sampling for a pose
  auto state = arm_.getCurrentState(2.0);
  if (!state) {
    throw Failure(ErrorCode::MOTION_FAILED, "The state of the arm is unknown");
  }
  if (!state->setFromIK(state->getJointModelGroup("arm"), tool, settings_.tcp, 0.5)) {
    throw Failure(ErrorCode::NO_PATH, "The arm cannot reach this pose");
  }
  arm_.setJointValueTarget(*state);
  plan_and_execute(watch);
}

void SuctionArm::go_to(const std::string & named_pose, Watch watch)
{
  arm_.setNamedTarget(named_pose);
  plan_and_execute(watch);
}

void SuctionArm::plan_and_execute(Watch watch)
{
  start_from_here();
  // Some planners are random: a few ways are long, and some touch an obstacle after they were smoothed
  moveit_msgs::msg::RobotTrajectory best;
  double shortest = std::numeric_limits<double>::infinity();
  for (int i = 0; i < settings_.plans; ++i) {
    moveit::planning_interface::MoveGroupInterface::Plan plan;
    if (!arm_.plan(plan) || plan.trajectory.joint_trajectory.points.empty()) {
      continue;
    }
    const double duration = rclcpp::Duration(plan.trajectory.joint_trajectory.points.back().time_from_start).seconds();
    if (duration < shortest) {
      shortest = duration;
      best = plan.trajectory;
    }
  }
  if (std::isinf(shortest)) {
    throw Failure(ErrorCode::NO_PATH, "Found no way around the obstacles");
  }
  execute(best, settings_.free_speed, watch);
}

// MoveIt can also find the start itself, but it takes it from its planning scene. This is sometimes a moment old, and
// MoveIt then refuses to execute its own plan.
void SuctionArm::start_from_here()
{
  const auto state = arm_.getCurrentState(2.0);
  if (!state) {
    throw Failure(ErrorCode::MOTION_FAILED, "The state of the arm is unknown");
  }
  moveit_msgs::msg::RobotState start;
  moveit::core::robotStateToRobotStateMsg(*state, start, false);
  start.is_diff = true;  // the planning scene still knows what the gripper holds
  arm_.setStartState(start);
}

void SuctionArm::go_straight(const std::vector<Isometry3d> & tools, double speed, Watch watch)
{
  go_straight_one_of({tools}, speed, watch);
}

void SuctionArm::go_straight_one_of(
  const std::vector<std::vector<Isometry3d>> & ways, double speed, Watch watch)
{
  std::string blocked;  // why the first way is not free
  for (const auto & tools : ways) {
    std::vector<geometry_msgs::msg::Pose> waypoints;
    for (const auto & tool : tools) {
      waypoints.push_back(tf2::toMsg(tool));
    }
    start_from_here();
    moveit_msgs::msg::RobotTrajectory trajectory;
    const double done = arm_.computeCartesianPath(waypoints, 0.01, trajectory, true);
    if (done >= 0.999) {
      if (!blocked.empty()) {
        RCLCPP_INFO(node_->get_logger(), "Taking another way. %s", blocked.c_str());
      }
      execute(trajectory, speed, watch);
      return;
    }
    if (blocked.empty()) {
      blocked = "Only " + std::to_string(static_cast<int>(100 * done)) + " % of the straight way is free: " +
        what_blocks(waypoints);
    }
  }
  throw Failure(ErrorCode::NO_PATH, blocked);
}

// Follows the way again without regard to obstacles, and looks for the first contact
std::string SuctionArm::what_blocks(const std::vector<geometry_msgs::msg::Pose> & waypoints)
{
  moveit_msgs::msg::RobotTrajectory trajectory;
  const double done = arm_.computeCartesianPath(waypoints, 0.01, trajectory, false);
  for (const auto & point : trajectory.joint_trajectory.points) {
    auto request = std::make_shared<moveit_msgs::srv::GetStateValidity::Request>();
    request->group_name = "arm";
    request->robot_state.is_diff = true;
    request->robot_state.joint_state.name = trajectory.joint_trajectory.joint_names;
    request->robot_state.joint_state.position = point.positions;
    auto answer = validity_->async_send_request(request);
    if (answer.wait_for(1s) != std::future_status::ready) {
      return "MoveIt does not say why";
    }
    const auto result = answer.get();
    if (!result->valid && !result->contacts.empty()) {
      return result->contacts[0].contact_body_1 + " would touch " + result->contacts[0].contact_body_2;
    }
  }
  return "the arm cannot reach further than " + std::to_string(static_cast<int>(100 * done)) + " %";
}

// MoveIt only limits the speed of the joints. This makes the whole motion slower, so that the tool keeps a limit too.
void SuctionArm::limit_speed(trajectory_msgs::msg::JointTrajectory & trajectory, double speed)
{
  moveit::core::RobotState state(arm_.getRobotModel());
  state.setToDefaultValues();
  double factor = 1.0;
  Vector3d last_position;
  double last_time = 0.0;
  for (size_t i = 0; i < trajectory.points.size(); ++i) {
    state.setVariablePositions(trajectory.joint_names, trajectory.points[i].positions);
    state.updateLinkTransforms();
    const Vector3d position = state.getGlobalLinkTransform(settings_.tcp).translation();
    const double time = rclcpp::Duration(trajectory.points[i].time_from_start).seconds();
    if (i > 0 && time > last_time) {
      factor = std::max(factor, (position - last_position).norm() / (time - last_time) / speed);
    }
    last_position = position;
    last_time = time;
  }
  for (auto & point : trajectory.points) {
    point.time_from_start = rclcpp::Duration(point.time_from_start) * factor;
    for (auto & velocity : point.velocities) {
      velocity /= factor;
    }
    for (auto & acceleration : point.accelerations) {
      acceleration /= factor * factor;
    }
  }
}

void SuctionArm::execute(moveit_msgs::msg::RobotTrajectory trajectory, double speed, Watch watch)
{
  limit_speed(trajectory.joint_trajectory, speed);
  interrupted_ = false;
  watch_ = watch;
  const bool finished = static_cast<bool>(arm_.execute(trajectory));
  watch_ = Watch::NOTHING;
  if (canceling_()) {
    throw Canceled();
  }
  if (watch == Watch::LOSS && !holding_) {
    throw Failure(ErrorCode::LOST, "It fell off the gripper");
  }
  if (!finished && !interrupted_) {
    throw Failure(ErrorCode::MOTION_FAILED, "The arm did not finish its motion");
  }
  wait_until_still();
}

// The controller is done as soon as the arm is close to its goal. MoveIt refuses the next motion if the arm still moves
// away from the place where this motion was planned to start.
void SuctionArm::wait_until_still()
{
  auto last = arm_.getCurrentJointValues();
  for (int i = 0; i < 30; ++i) {
    node_->get_clock()->sleep_for(rclcpp::Duration(100ms));
    const auto now = arm_.getCurrentJointValues();
    double change = 0.0;
    for (size_t k = 0; k < std::min(last.size(), now.size()); ++k) {
      change = std::max(change, std::abs(now[k] - last[k]));
    }
    if (!now.empty() && change < 0.002) {
      return;
    }
    last = now;
  }
  throw Failure(ErrorCode::MOTION_FAILED, "The arm does not come to rest");
}

void SuctionArm::on_holding(bool holding)
{
  holding_ = holding;
  const Watch watch = watch_;
  if (((watch == Watch::CONTACT && holding) || (watch == Watch::LOSS && !holding)) && !interrupted_.exchange(true)) {
    arm_.stop();
  }
}

void SuctionArm::set_suction(bool on)
{
  auto request = std::make_shared<std_srvs::srv::SetBool::Request>();
  request->data = on;
  if (!suction_->wait_for_service(2s) || suction_->async_send_request(request).wait_for(2s) != std::future_status::ready) {
    throw Failure(ErrorCode::MOTION_FAILED, "The gripper does not answer");
  }
  node_->get_clock()->sleep_for(rclcpp::Duration(200ms));
}

// Poses

Isometry3d SuctionArm::to_planning_frame(const geometry_msgs::msg::PoseStamped & pose)
{
  try {
    const auto frame = tf_buffer_.lookupTransform(
      planning_frame(), pose.header.frame_id, tf2::TimePointZero, tf2::durationFromSec(1.0));
    Isometry3d local;
    tf2::fromMsg(pose.pose, local);
    return tf2::transformToEigen(frame) * local;
  } catch (const tf2::TransformException & error) {
    throw Failure(ErrorCode::INVALID_GOAL, error.what());
  }
}

Isometry3d SuctionArm::current_tool()
{
  const auto state = arm_.getCurrentState(2.0);
  if (!state) {
    throw Failure(ErrorCode::MOTION_FAILED, "The state of the arm is unknown");
  }
  return state->getGlobalLinkTransform(settings_.tcp);
}

// Boxes from the configuration that are always there
void SuctionArm::add_obstacles()
{
  std::vector<moveit_msgs::msg::CollisionObject> objects;
  for (const auto & name : node_->declare_parameter<std::vector<std::string>>("obstacle_names")) {
    const auto box = node_->declare_parameter<std::vector<double>>("obstacles." + name);
    objects.push_back(make_object(name, planning_frame()));
    add_box(objects.back(), transform({box.at(0), box.at(1), box.at(2)}), {box.at(3), box.at(4), box.at(5)});
  }
  scene_.applyCollisionObjects(objects);
}
}  // namespace arm_control
