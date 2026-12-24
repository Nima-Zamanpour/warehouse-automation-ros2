// Takes Euro bins out of a shelf and puts them down. Offers the actions take_bin and place_bin.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Geometry>
#include <moveit/move_group_interface/move_group_interface.hpp>
#include <moveit/planning_scene_interface/planning_scene_interface.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include "cell_interfaces/action/place_bin.hpp"
#include "cell_interfaces/action/take_bin.hpp"

using cell_interfaces::action::PlaceBin;
using cell_interfaces::action::TakeBin;
using Eigen::Isometry3d;
using Eigen::Vector3d;
using namespace std::chrono_literals;

namespace
{
const Vector3d BIN_SIZE(0.60, 0.40, 0.20);  // x points away from the gripper
// How much bigger than they are bins are planned, on every side
constexpr double TIGHT = -0.005;  // to stand on something and to pass between the legs of the shelf
constexpr double SAFE = 0.02;     // to be carried around

constexpr double APPROACH = 0.12;   // m, distance to a bin before the slow part
constexpr double SEARCH = 0.04;     // m, how far behind the expected front to look for the bin
constexpr double EXIT_X = -0.98;     // m, front of a bin in the frame of the shelf when it is completely outside
constexpr double ABOVE = 0.08;      // m, height over the place before a bin is put down
constexpr double RELEASE = 0.012;   // m, height at which it is released, as a bin can hang a bit tilted

constexpr int PLANS = 4;  // the shortest one is used
constexpr double TOUCH_SPEED = 0.04, CARRY_SPEED = 0.25, FREE_SPEED = 0.5;  // m/s

struct Slot
{
  Vector3d face;
  double yaw, lift, exit_y;
};

// Both actions have the same error codes
struct Failure : std::runtime_error
{
  Failure(uint8_t error, const std::string & message) : std::runtime_error(message), error(error) {}
  uint8_t error;
};

struct Canceled {};

Isometry3d transform(const Vector3d & position, double yaw = 0.0)
{
  return Eigen::Translation3d(position) * Eigen::AngleAxisd(yaw, Vector3d::UnitZ());
}

// The tool points along x of the bin, and the long side of the gripper is horizontal.
Isometry3d tool_at(const Isometry3d & face)
{
  Eigen::Matrix3d rotation;
  rotation.col(0) = Vector3d::UnitY();
  rotation.col(1) = Vector3d::UnitZ();
  rotation.col(2) = Vector3d::UnitX();
  Isometry3d tool = face;
  tool.linear() = face.linear() * rotation;
  return tool;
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

// Position of a bin from the middle of its front
void add_bin(moveit_msgs::msg::CollisionObject & object, const Isometry3d & face, double margin)
{
  add_box(object, face * transform({BIN_SIZE.x() / 2, 0, 0}), BIN_SIZE + Vector3d::Constant(2 * margin));
}
}  // namespace

class BinHandling
{
public:
  explicit BinHandling(const rclcpp::Node::SharedPtr & node)
  : node_(node), arm_(node, "arm"), tf_buffer_(node->get_clock()), tf_listener_(tf_buffer_)
  {
    for (const auto & name : node_->declare_parameter<std::vector<std::string>>("slot_names")) {
      const std::string prefix = "slots." + name + ".";
      const auto face = node_->declare_parameter<std::vector<double>>(prefix + "face");
      slots_[name] = Slot{
        {face.at(0), face.at(1), face.at(2)}, node_->declare_parameter<double>(prefix + "yaw"),
        node_->declare_parameter<double>(prefix + "lift"), node_->declare_parameter<double>(prefix + "exit_y")};
    }

    const auto via = node_->declare_parameter<std::vector<double>>("via_points");
    for (size_t i = 0; i + 2 < via.size(); i += 3) {
      via_points_.emplace_back(via[i], via[i + 1], via[i + 2]);
    }

    arm_.setEndEffectorLink("tcp");
    arm_.setPlannerId("RRTConnect");
    arm_.setPlanningTime(5.0);
    arm_.setMaxVelocityScalingFactor(0.5);
    arm_.setMaxAccelerationScalingFactor(0.4);
    add_obstacles();

    suction_ = node_->create_client<std_srvs::srv::SetBool>("bin_arm/suction");
    holding_subscription_ = node_->create_subscription<std_msgs::msg::Bool>(
      "bin_arm/holding", 1, [this](const std_msgs::msg::Bool & message) { on_holding(message.data); });

    take_server_ = make_server<TakeBin>("take_bin", [this](auto & goal) { take(goal); });
    place_server_ = make_server<PlaceBin>("place_bin", [this](auto & goal) { place(goal); });
    RCLCPP_INFO(node_->get_logger(), "Ready for bins");
  }

  ~BinHandling()
  {
    if (worker_.joinable()) {
      worker_.join();
    }
  }

private:
  // What the arm has to watch while it moves
  enum class Watch { NOTHING, CONTACT, LOSS };

  template <typename Action>
  using Goal = rclcpp_action::ServerGoalHandle<Action>;

  template <typename Action>
  typename rclcpp_action::Server<Action>::SharedPtr make_server(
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
        if (worker_.joinable()) {
          worker_.join();
        }
        worker_ = std::thread([this, work, goal] { run<Action>(work, goal); });
      });
  }

  template <typename Action>
  void run(const std::function<void(Goal<Action> &)> & work, const std::shared_ptr<Goal<Action>> & goal)
  {
    auto result = std::make_shared<typename Action::Result>();
    canceling_ = [goal] { return goal->is_canceling(); };
    enum { SUCCEEDED, CANCELED, ABORTED } end = SUCCEEDED;
    try {
      work(*goal);
    } catch (const Canceled &) {
      end = CANCELED;
      result->message = "Canceled";
    } catch (const Failure & failure) {
      end = ABORTED;
      result->error = failure.error;
      result->message = failure.what();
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
  void report(Goal<Action> & goal, const std::string & phase)
  {
    if (goal.is_canceling()) {
      throw Canceled();
    }
    auto feedback = std::make_shared<typename Action::Feedback>();
    feedback->phase = phase;
    goal.publish_feedback(feedback);
    RCLCPP_INFO(node_->get_logger(), "%s", phase.c_str());
  }

  // The two actions

  void take(Goal<TakeBin> & goal)
  {
    const auto & request = *goal.get_goal();
    const auto found = slots_.find(request.slot);
    if (found == slots_.end()) {
      throw Failure(TakeBin::Result::INVALID_GOAL, "Unknown slot '" + request.slot + "'");
    }
    if (holding_) {
      throw Failure(TakeBin::Result::INVALID_GOAL, "The arm is already holding a bin");
    }
    const Slot & slot = found->second;
    const Isometry3d shelf = to_world(request.shelf);
    const Isometry3d expected = shelf * transform(slot.face, slot.yaw);

    report(goal, "Approaching the bin");
    release_object();
    show_shelf(shelf, request.slot);
    shelf_ = shelf;
    keep_away_from_shelf();
    go_to(tool_at(expected * transform({-APPROACH, 0, 0})), Watch::NOTHING);

    report(goal, "Reaching for the bin");
    // Now the arm may touch the bin
    scene_.applyCollisionObjects({remove_object("shelf_zone"), remove_object("bin_" + request.slot)});
    set_suction(true);
    try {
      go_straight({tool_at(expected * transform({SEARCH, 0, 0}))}, TOUCH_SPEED, Watch::CONTACT);
    } catch (...) {
      set_suction(false);
      throw;
    }
    if (!holding_) {
      set_suction(false);
      go_straight({tool_at(expected * transform({-APPROACH, 0, 0}))}, CARRY_SPEED, Watch::NOTHING);
      throw Failure(TakeBin::Result::NO_CONTACT, "There is no bin in slot '" + request.slot + "'");
    }

    report(goal, "Pulling the bin out");
    const Isometry3d face = current_face();
    hold_object(face, TIGHT);
    Isometry3d lifted = face;
    lifted.translation().z() += slot.lift;
    Vector3d position = shelf.inverse() * lifted.translation();
    position.y() = slot.exit_y;
    const Isometry3d straight = shelf * transform(position);
    position.x() = EXIT_X;
    go_straight({tool_at(lifted), tool_at(straight), tool_at(shelf * transform(position))}, CARRY_SPEED, Watch::LOSS);
  }

  void place(Goal<PlaceBin> & goal)
  {
    if (!holding_) {
      throw Failure(PlaceBin::Result::INVALID_GOAL, "The arm is not holding a bin");
    }
    const Isometry3d bottom = to_world(goal.get_goal()->place);
    const Isometry3d face = bottom * transform({-BIN_SIZE.x() / 2, 0, BIN_SIZE.z() / 2});

    report(goal, "Carrying the bin");
    hold_object(current_face(), SAFE);
    go_straight(route_to(transform({0, 0, ABOVE}) * face), CARRY_SPEED, Watch::LOSS);

    report(goal, "Putting the bin down");
    hold_object(current_face(), TIGHT);
    go_straight({tool_at(transform({0, 0, RELEASE}) * face)}, TOUCH_SPEED, Watch::LOSS);
    set_suction(false);
    release_object();

    report(goal, "Moving back");
    go_straight({tool_at(face * transform({-APPROACH, 0, 0}))}, CARRY_SPEED, Watch::NOTHING);
    keep_away_from_shelf();
    arm_.setNamedTarget("ready");
    plan_and_execute(Watch::NOTHING);
  }

  // Motions

  // A planned way would tilt the bin, and its content would fall out. This route keeps it upright: it passes the via
  // points at the height of the start, changes the height at the first one, and only turns to the left and right.
  std::vector<Isometry3d> route_to(const Isometry3d & goal)
  {
    std::vector<Isometry3d> route;
    double height = current_face().translation().z();
    for (const auto & via : via_points_) {
      route.push_back(tool_at(transform({via.x(), via.y(), height}, via.z())));
      if (height != goal.translation().z()) {
        height = goal.translation().z();
        route.push_back(tool_at(transform({via.x(), via.y(), height}, via.z())));
      }
    }
    route.push_back(tool_at(goal));
    return route;
  }

  // For the empty arm
  void go_to(const Isometry3d & tool, Watch watch)
  {
    // Joint goals from the closest solution give shorter ways than sampling for a pose
    auto state = arm_.getCurrentState(2.0);
    if (!state) {
      throw Failure(TakeBin::Result::MOTION_FAILED, "The state of the arm is unknown");
    }
    if (!state->setFromIK(state->getJointModelGroup("arm"), tool, "tcp", 0.5)) {
      throw Failure(TakeBin::Result::NO_PATH, "The arm cannot reach this pose");
    }
    arm_.setJointValueTarget(*state);
    plan_and_execute(watch);
  }

  void plan_and_execute(Watch watch)
  {
    arm_.setStartStateToCurrentState();
    // The planner is random: some ways are long, and some touch an obstacle after they were smoothed
    moveit_msgs::msg::RobotTrajectory best;
    double shortest = std::numeric_limits<double>::infinity();
    for (int i = 0; i < PLANS; ++i) {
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
      throw Failure(TakeBin::Result::NO_PATH, "Found no way around the obstacles");
    }
    execute(best, FREE_SPEED, watch);
  }

  void go_straight(const std::vector<Isometry3d> & tools, double speed, Watch watch)
  {
    std::vector<geometry_msgs::msg::Pose> waypoints;
    for (const auto & tool : tools) {
      waypoints.push_back(tf2::toMsg(tool));
    }
    arm_.setStartStateToCurrentState();
    moveit_msgs::msg::RobotTrajectory trajectory;
    const double done = arm_.computeCartesianPath(waypoints, 0.01, trajectory, true);
    if (done < 0.999) {
      throw Failure(
        TakeBin::Result::NO_PATH, "Only " + std::to_string(static_cast<int>(100 * done)) + " % of the straight way is free");
    }
    execute(trajectory, speed, watch);
  }

  // MoveIt only limits the speed of the joints. This makes the whole motion slower, so that the tool keeps a limit too.
  void limit_speed(trajectory_msgs::msg::JointTrajectory & trajectory, double speed)
  {
    moveit::core::RobotState state(arm_.getRobotModel());
    state.setToDefaultValues();
    double factor = 1.0;
    Vector3d last_position;
    double last_time = 0.0;
    for (size_t i = 0; i < trajectory.points.size(); ++i) {
      state.setVariablePositions(trajectory.joint_names, trajectory.points[i].positions);
      state.updateLinkTransforms();
      const Vector3d position = state.getGlobalLinkTransform("tcp").translation();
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

  void execute(moveit_msgs::msg::RobotTrajectory trajectory, double speed, Watch watch)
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
      set_suction(false);
      release_object();
      throw Failure(TakeBin::Result::BIN_LOST, "The bin fell off");
    }
    if (!finished && !interrupted_) {
      throw Failure(TakeBin::Result::MOTION_FAILED, "The arm did not finish its motion");
    }
    node_->get_clock()->sleep_for(rclcpp::Duration(200ms));  // until it stands still
  }

  void on_holding(bool holding)
  {
    holding_ = holding;
    const Watch watch = watch_;
    if (((watch == Watch::CONTACT && holding) || (watch == Watch::LOSS && !holding)) && !interrupted_.exchange(true)) {
      arm_.stop();
    }
  }

  void set_suction(bool on)
  {
    auto request = std::make_shared<std_srvs::srv::SetBool::Request>();
    request->data = on;
    if (!suction_->wait_for_service(2s) || suction_->async_send_request(request).wait_for(2s) != std::future_status::ready) {
      throw Failure(TakeBin::Result::MOTION_FAILED, "The gripper does not answer");
    }
    node_->get_clock()->sleep_for(rclcpp::Duration(200ms));
  }

  // Poses

  Isometry3d to_world(const geometry_msgs::msg::PoseStamped & pose)
  {
    try {
      const auto frame = tf_buffer_.lookupTransform(
        arm_.getPlanningFrame(), pose.header.frame_id, tf2::TimePointZero, tf2::durationFromSec(1.0));
      Isometry3d local;
      tf2::fromMsg(pose.pose, local);
      return tf2::transformToEigen(frame) * local;
    } catch (const tf2::TransformException & error) {
      throw Failure(TakeBin::Result::INVALID_GOAL, error.what());
    }
  }

  // Front of the bin that touches the cups
  Isometry3d current_face()
  {
    const auto state = arm_.getCurrentState(2.0);
    if (!state) {
      throw Failure(TakeBin::Result::MOTION_FAILED, "The state of the arm is unknown");
    }
    const Isometry3d tool = state->getGlobalLinkTransform("tcp");
    const Isometry3d turn = tool_at(Isometry3d::Identity());
    return tool * turn.inverse();
  }

  // Planning scene

  void add_obstacles()
  {
    std::vector<moveit_msgs::msg::CollisionObject> objects;
    for (const auto & name : node_->declare_parameter<std::vector<std::string>>("obstacle_names")) {
      const auto box = node_->declare_parameter<std::vector<double>>("obstacles." + name);
      objects.push_back(make_object(name, arm_.getPlanningFrame()));
      add_box(objects.back(), transform({box.at(0), box.at(1), box.at(2)}), {box.at(3), box.at(4), box.at(5)});
    }
    scene_.applyCollisionObjects(objects);
  }

  // The pose of a delivered shelf can be wrong by 2 cm and 1 degree. A planned way could pass so close that the arm hits
  // the real shelf, so this box around all of it is 5 cm larger. It ends in front of the arm's place before a bin.
  void keep_away_from_shelf()
  {
    if (!shelf_) {
      return;
    }
    auto zone = make_object("shelf_zone", arm_.getPlanningFrame());
    add_box(zone, *shelf_ * transform({0.01, 0, 0.9}), {0.80, 1.02, 1.8});
    if (!scene_.applyCollisionObject(zone)) {
      throw Failure(TakeBin::Result::MOTION_FAILED, "The planning scene does not answer");
    }
  }

  void show_shelf(const Isometry3d & pose, const std::string & needed_slot)
  {
    std::vector<moveit_msgs::msg::CollisionObject> objects{make_object("shelf", arm_.getPlanningFrame())};
    for (const double x : {-0.312, 0.32}) {
      for (const double y : {-0.435, 0.43}) {
        add_box(objects[0], pose * transform({x, y, 0.755}), {0.055, 0.055, 1.51});
      }
    }
    for (const double top : {0.315, 0.905, 1.495}) {
      add_box(objects[0], pose * transform({0.01, 0, top - 0.02}), {0.68, 0.86, 0.04});
    }
    for (const auto & [name, slot] : slots_) {
      // A slot that was emptied stays empty until somebody asks for it again
      if (name == needed_slot) {
        emptied_.erase(name);
      }
      if (emptied_.count(name) == 0) {
        objects.push_back(make_object("bin_" + name, arm_.getPlanningFrame()));
        add_bin(objects.back(), pose * transform(slot.face, slot.yaw), TIGHT);
      }
    }
    if (!scene_.applyCollisionObjects(objects)) {
      throw Failure(TakeBin::Result::MOTION_FAILED, "The planning scene does not answer");
    }
    emptied_[needed_slot] = true;
  }

  moveit_msgs::msg::CollisionObject remove_object(const std::string & id)
  {
    auto object = make_object(id, arm_.getPlanningFrame());
    object.operation = moveit_msgs::msg::CollisionObject::REMOVE;
    return object;
  }

  void hold_object(const Isometry3d & face, double margin)
  {
    moveit_msgs::msg::AttachedCollisionObject attached;
    attached.link_name = "cups";
    attached.touch_links = {"cups", "gripper"};
    attached.object = make_object("held_bin", arm_.getPlanningFrame());
    add_bin(attached.object, face, margin);
    scene_.applyAttachedCollisionObject(attached);
  }

  // The bin stays in the scene as an obstacle, at the place where it was released.
  void release_object()
  {
    if (scene_.getAttachedObjects({"held_bin"}).empty()) {
      return;
    }
    moveit_msgs::msg::AttachedCollisionObject attached;
    attached.link_name = "cups";
    attached.object = remove_object("held_bin");
    scene_.applyAttachedCollisionObject(attached);
  }

  rclcpp::Node::SharedPtr node_;
  moveit::planning_interface::MoveGroupInterface arm_;
  moveit::planning_interface::PlanningSceneInterface scene_;
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  std::map<std::string, Slot> slots_;
  std::map<std::string, bool> emptied_;
  std::optional<Isometry3d> shelf_;  // the last one
  std::vector<Vector3d> via_points_;  // x, y and yaw of the gripped side of the bin

  rclcpp::Client<std_srvs::srv::SetBool>::SharedPtr suction_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr holding_subscription_;
  rclcpp_action::Server<TakeBin>::SharedPtr take_server_;
  rclcpp_action::Server<PlaceBin>::SharedPtr place_server_;

  std::thread worker_;
  std::function<bool()> canceling_;
  std::atomic<bool> busy_{false}, holding_{false}, interrupted_{false};
  std::atomic<Watch> watch_{Watch::NOTHING};
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("bin_handling");
  rclcpp::executors::MultiThreadedExecutor executor;
  executor.add_node(node);
  // MoveIt waits for messages in its constructor, so the node has to run already
  std::thread spinner([&executor] { executor.spin(); });
  {
    BinHandling handling(node);
    spinner.join();
  }
  rclcpp::shutdown();
  return 0;
}
