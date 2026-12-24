#include "bring_shelf.hpp"

#include <cmath>

#include <tf2_eigen/tf2_eigen.hpp>

#include "poses.hpp"

namespace
{
const std::string TRANSPORT = "/evorobot/shelf_transport";

bool starts_with(const std::string & text, const std::string & start) { return text.rfind(start, 0) == 0; }
}  // namespace

BringShelf::BringShelf(
  const std::string & name, const BT::NodeConfig & config, const rclcpp::Node::SharedPtr & node)
: StatefulActionNode(name, config), node_(node), tf_buffer_(node->get_clock()), tf_listener_(tf_buffer_)
{
  job_ = node_->create_publisher<geometry_msgs::msg::PoseArray>(TRANSPORT + "/job", 1);
  // The status is latched: the first message that arrives is the last one of an earlier job
  status_subscription_ = node_->create_subscription<std_msgs::msg::String>(
    TRANSPORT + "/status", rclcpp::QoS(10).transient_local(),
    [this](const std_msgs::msg::String & message) { on_status(message.data); });
  shelf_subscription_ = node_->create_subscription<geometry_msgs::msg::PoseStamped>(
    TRANSPORT + "/shelf", 1, [this](const geometry_msgs::msg::PoseStamped & message) { shelf_ = message; });
}

BT::PortsList BringShelf::providedPorts()
{
  using Pose = geometry_msgs::msg::PoseStamped;
  return {
    BT::InputPort<Pose>("shelf", "where the shelf is, in the map"),
    BT::InputPort<Pose>("goal", "where it should go, in the map"),
    BT::InputPort<std::string>("frame", "world", "frame of the arm that needs the shelf"),
    BT::OutputPort<Pose>("delivered", "where the lidar sees it in the end. x points away from the arm."),
    BT::OutputPort<std::string>("error")};
}

BT::NodeStatus BringShelf::onStart()
{
  sent_ = done_ = false;
  start_ = node_->now();
  return onRunning();
}

BT::NodeStatus BringShelf::onRunning()
{
  if (!sent_) {
    if (is_connected()) {
      if (!is_idle()) {
        return fail("REJECTED", "The robot is busy: " + status_);
      }
      send_job();
    } else if ((node_->now() - start_).seconds() > 120) {
      return fail("NO_SERVER", "The robot does not answer");
    }
    return BT::NodeStatus::RUNNING;
  }
  if (!done_) {
    return BT::NodeStatus::RUNNING;
  }
  if (status_ != "done") {
    return fail("TRANSPORT", status_);
  }
  const auto delivered = delivered_shelf();
  if (!delivered) {
    return fail("TRANSPORT", "The place of the shelf is unknown");
  }
  setOutput("delivered", *delivered);
  setOutput("error", std::string("NONE"));
  return BT::NodeStatus::SUCCESS;
}

void BringShelf::onHalted()
{
  if (sent_ && !done_) {
    RCLCPP_WARN(node_->get_logger(), "The robot cannot cancel a job. It will finish this one.");
  }
}

void BringShelf::on_status(const std::string & status)
{
  status_ = status;
  if (sent_ && !done_) {
    RCLCPP_INFO(node_->get_logger(), "%s: %s", name().c_str(), status.c_str());
    done_ = is_idle();
  }
}

bool BringShelf::is_connected() const { return !status_.empty() && job_->get_subscription_count() > 0; }

bool BringShelf::is_idle() const
{
  return status_ == "done" || starts_with(status_, "failed") || starts_with(status_, "waiting for a job");
}

void BringShelf::send_job()
{
  geometry_msgs::msg::PoseArray job;
  for (const auto * port : {"shelf", "goal"}) {
    job.poses.push_back(getInput<geometry_msgs::msg::PoseStamped>(port).value().pose);
  }
  shelf_.reset();
  sent_ = true;
  job_->publish(job);
}

// The frame of the odometry moves whenever SLAM corrects it, so the pose is converted right away.
std::optional<geometry_msgs::msg::PoseStamped> BringShelf::delivered_shelf() const
{
  if (!shelf_) {
    return std::nullopt;
  }
  const auto frame = getInput<std::string>("frame").value();
  try {
    Eigen::Isometry3d local;
    tf2::fromMsg(shelf_->pose, local);
    const Eigen::Isometry3d pose =
      tf2::transformToEigen(tf_buffer_.lookupTransform(frame, shelf_->header.frame_id, tf2::TimePointZero)) * local;
    // A shelf looks the same from both sides
    double yaw = std::atan2(pose(1, 0), pose(0, 0));
    if (std::cos(yaw) < 0) {
      yaw += M_PI;
    }
    return make_pose(frame, pose.translation().x(), pose.translation().y(), 0.0, yaw);
  } catch (const tf2::TransformException & error) {
    RCLCPP_WARN(node_->get_logger(), "%s", error.what());
    return std::nullopt;
  }
}

BT::NodeStatus BringShelf::fail(const std::string & error, const std::string & message)
{
  RCLCPP_WARN(node_->get_logger(), "%s: %s (%s)", name().c_str(), error.c_str(), message.c_str());
  setOutput("error", error);
  return BT::NodeStatus::FAILURE;
}
