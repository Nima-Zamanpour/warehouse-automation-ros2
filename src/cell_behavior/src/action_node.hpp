#pragma once

#include <array>
#include <chrono>
#include <memory>
#include <optional>
#include <string>

#include <behaviortree_cpp/action_node.h>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>

#include "cell_interfaces/msg/error_code.hpp"

inline std::string error_name(uint8_t value)
{
  static const std::array<const char *, 13> names{
    "NONE", "INVALID_GOAL", "NO_PATH", "MOTION_FAILED", "NO_CONTACT", "LOST", "NO_CUBE", "NO_PICTURE", "TIMEOUT", "FULL",
    "NO_BIN", "NO_SHELF", "BLOCKED"};
  return value < names.size() ? names[value] : "UNKNOWN";
}

// A tree node that calls a ROS action. A tick never waits: it returns RUNNING until the result has arrived.
template <typename Action>
class ActionNode : public BT::StatefulActionNode
{
public:
  using Goal = typename Action::Goal;
  using Result = typename Action::Result;

  ActionNode(
    const std::string & name, const BT::NodeConfig & config, const rclcpp::Node::SharedPtr & node,
    const std::string & action)
  : StatefulActionNode(name, config), node_(node), client_(rclcpp_action::create_client<Action>(node, action))
  {
  }

  static BT::PortsList with_error(BT::PortsList ports)
  {
    ports.insert(BT::OutputPort<std::string>("error"));
    return ports;
  }

protected:
  virtual Goal make_goal() = 0;                // from the input ports
  virtual void use_result(const Result &) {}  // for the output ports, only after a success

private:
  using Handle = rclcpp_action::ClientGoalHandle<Action>;

  // The answers to one goal. Each goal has its own, so that a late answer to an old goal cannot be mistaken for a new one.
  struct Call
  {
    typename Handle::SharedPtr handle;
    std::optional<typename Handle::WrappedResult> result;
    bool rejected = false, halted = false;
  };

  BT::NodeStatus onStart() override
  {
    call_ = nullptr;
    start_ = std::chrono::steady_clock::now();
    return onRunning();
  }

  BT::NodeStatus onRunning() override
  {
    if (!call_) {
      if (client_->action_server_is_ready()) {
        send(make_goal());
      } else if (std::chrono::steady_clock::now() - start_ > std::chrono::minutes(2)) {
        return fail("NO_SERVER", "The action server is not there");
      }
      return BT::NodeStatus::RUNNING;
    }
    if (call_->rejected) {
      return fail("REJECTED", "The action server is busy");
    }
    if (!call_->result) {
      return BT::NodeStatus::RUNNING;
    }
    const auto & answer = *call_->result;
    if (answer.code != rclcpp_action::ResultCode::SUCCEEDED) {
      return fail(error_name(answer.result->error.value), answer.result->error.message);
    }
    use_result(*answer.result);
    setOutput("error", std::string("NONE"));
    return BT::NodeStatus::SUCCESS;
  }

  // The tree does not need the result any more
  void onHalted() override
  {
    if (!call_) {
      return;
    }
    call_->halted = true;
    if (call_->handle && !call_->result) {
      client_->async_cancel_goal(call_->handle);
    }
  }

  void send(const Goal & goal)
  {
    call_ = std::make_shared<Call>();
    typename rclcpp_action::Client<Action>::SendGoalOptions options;
    options.goal_response_callback = [call = call_, client = client_](typename Handle::SharedPtr handle) {
      call->handle = handle;
      call->rejected = !handle;
      if (handle && call->halted) {
        client->async_cancel_goal(handle);
      }
    };
    options.result_callback = [call = call_](const typename Handle::WrappedResult & result) { call->result = result; };
    client_->async_send_goal(goal, options);
    RCLCPP_INFO(node_->get_logger(), "%s", name().c_str());
  }

  BT::NodeStatus fail(const std::string & error, const std::string & message)
  {
    RCLCPP_INFO(node_->get_logger(), "%s: %s (%s)", name().c_str(), error.c_str(), message.c_str());
    setOutput("error", error);
    return BT::NodeStatus::FAILURE;
  }

  rclcpp::Node::SharedPtr node_;
  typename rclcpp_action::Client<Action>::SharedPtr client_;
  std::shared_ptr<Call> call_;
  std::chrono::steady_clock::time_point start_;
};
