#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Geometry>
#include <moveit/move_group_interface/move_group_interface.hpp>
#include <moveit/planning_scene_interface/planning_scene_interface.hpp>
#include <moveit_msgs/srv/get_state_validity.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include "cell_interfaces/msg/error_code.hpp"

namespace arm_control
{
using ErrorCode = cell_interfaces::msg::ErrorCode;

// Ends an action with an error
struct Failure : std::runtime_error
{
  Failure(uint8_t error, const std::string & message) : std::runtime_error(message), error(error) {}
  uint8_t error;
};

struct Canceled {};

struct Settings
{
  std::string gripper_namespace;     // of the topics of the simulated or real gripper, inside the one of the node
  std::string tcp;                   // link at the tip of the gripper
  std::string pipeline, planner;     // of MoveIt, for the empty arm
  int plans;                         // the shortest one is used
  double free_speed;                 // m/s, limit for planned motions
};

Eigen::Isometry3d transform(const Eigen::Vector3d & position, double yaw = 0.0);
moveit_msgs::msg::CollisionObject make_object(const std::string & id, const std::string & frame);
void add_box(moveit_msgs::msg::CollisionObject & object, const Eigen::Isometry3d & pose, const Eigen::Vector3d & size);

// An arm with a suction gripper. It moves with MoveIt, and offers its work as ROS actions.
class SuctionArm
{
public:
  SuctionArm(const rclcpp::Node::SharedPtr & node, const Settings & settings);
  virtual ~SuctionArm();

protected:
  // What the arm has to watch while it moves. It stops when this happens.
  enum class Watch { NOTHING, CONTACT, LOSS };

  template <typename Action>
  using Goal = rclcpp_action::ServerGoalHandle<Action>;

  // The work runs in a thread of its own. It may throw a Failure.
  template <typename Action>
  typename rclcpp_action::Server<Action>::SharedPtr make_server(
    const std::string & name, std::function<void(Goal<Action> &)> work);

  // Tells the client what comes next. This is also where a canceled action ends.
  template <typename Action>
  void report(Goal<Action> & goal, const std::string & phase);

  void wait_for_worker();

  // Motions of the tip of the gripper, in the planning frame
  void go_to(const Eigen::Isometry3d & tool, Watch watch);
  void go_to(const std::string & named_pose, Watch watch);
  void go_straight(const std::vector<Eigen::Isometry3d> & tools, double speed, Watch watch);
  // Takes the first of these ways that is free
  void go_straight_one_of(const std::vector<std::vector<Eigen::Isometry3d>> & ways, double speed, Watch watch);

  void set_suction(bool on);
  Eigen::Isometry3d current_tool();
  Eigen::Isometry3d to_planning_frame(const geometry_msgs::msg::PoseStamped & pose);
  std::string planning_frame() const { return arm_.getPlanningFrame(); }

  rclcpp::Node::SharedPtr node_;
  moveit::planning_interface::MoveGroupInterface arm_;
  moveit::planning_interface::PlanningSceneInterface scene_;
  std::atomic<bool> holding_{false};

private:
  template <typename Action>
  void run(const std::function<void(Goal<Action> &)> & work, const std::shared_ptr<Goal<Action>> & goal);

  std::string what_blocks(const std::vector<geometry_msgs::msg::Pose> & waypoints);
  void add_obstacles();
  void start_from_here();
  void plan_and_execute(Watch watch);
  void limit_speed(trajectory_msgs::msg::JointTrajectory & trajectory, double speed);
  void execute(moveit_msgs::msg::RobotTrajectory trajectory, double speed, Watch watch);
  void wait_until_still();
  void on_holding(bool holding);

  Settings settings_;
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  rclcpp::Client<moveit_msgs::srv::GetStateValidity>::SharedPtr validity_;
  rclcpp::Client<std_srvs::srv::SetBool>::SharedPtr suction_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr holding_subscription_;

  std::thread worker_;
  std::function<bool()> canceling_;
  std::atomic<bool> busy_{false}, interrupted_{false};
  std::atomic<Watch> watch_{Watch::NOTHING};
};

// Runs a node in the background. MoveIt waits for messages in its constructor, so the node has to run before.
template <typename Handler>
int spin(int argc, char ** argv, const std::string & name)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>(name);
  rclcpp::executors::MultiThreadedExecutor executor;
  executor.add_node(node);
  std::thread spinner([&executor] { executor.spin(); });
  {
    Handler handler(node);
    spinner.join();
  }
  rclcpp::shutdown();
  return 0;
}

// Templates

template <typename Action>
typename rclcpp_action::Server<Action>::SharedPtr SuctionArm::make_server(
  const std::string & name, std::function<void(Goal<Action> &)> work)
{
  return rclcpp_action::create_server<Action>(
    node_, name,
    [this](const auto &, const auto &) {
      // The arm can only do one thing at a time
      return busy_.exchange(true) ? rclcpp_action::GoalResponse::REJECT
                                  : rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
    },
    [this](const auto &) {
      arm_.stop();
      return rclcpp_action::CancelResponse::ACCEPT;
    },
    [this, work](const std::shared_ptr<Goal<Action>> goal) {
      wait_for_worker();
      worker_ = std::thread([this, work, goal] { run<Action>(work, goal); });
    });
}

template <typename Action>
void SuctionArm::run(const std::function<void(Goal<Action> &)> & work, const std::shared_ptr<Goal<Action>> & goal)
{
  auto result = std::make_shared<typename Action::Result>();
  canceling_ = [goal] { return goal->is_canceling(); };
  enum { SUCCEEDED, CANCELED, ABORTED } end = SUCCEEDED;
  try {
    work(*goal);
  } catch (const Canceled &) {
    end = CANCELED;
    result->error.message = "Canceled";
  } catch (const Failure & failure) {
    end = ABORTED;
    result->error.value = failure.error;
    result->error.message = failure.what();
    RCLCPP_WARN(node_->get_logger(), "%s", failure.what());
  }
  busy_ = false;  // first, so that whoever gets the result can send the next goal
  switch (end) {
    case SUCCEEDED: goal->succeed(result); break;
    case CANCELED: goal->canceled(result); break;
    case ABORTED: goal->abort(result); break;
  }
}

template <typename Action>
void SuctionArm::report(Goal<Action> & goal, const std::string & phase)
{
  if (goal.is_canceling()) {
    throw Canceled();
  }
  auto feedback = std::make_shared<typename Action::Feedback>();
  feedback->phase = phase;
  goal.publish_feedback(feedback);
  RCLCPP_INFO(node_->get_logger(), "%s", phase.c_str());
}
}  // namespace arm_control
