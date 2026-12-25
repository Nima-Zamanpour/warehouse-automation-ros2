// Moves the bins on the conveyor. Offers the action run_conveyor.
// It does the work of a PLC: every 20 ms it reads the light barriers and sets the speed of the belts.

#include <chrono>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float64.hpp>

#include "cell_interfaces/action/run_conveyor.hpp"

using cell_interfaces::action::RunConveyor;
using cell_interfaces::msg::ErrorCode;
using Goal = rclcpp_action::ServerGoalHandle<RunConveyor>;
using namespace std::chrono_literals;

class Conveyor : public rclcpp::Node
{
public:
  Conveyor() : Node("conveyor_control")
  {
    speed_ = declare_parameter<double>("speed", 0.3);        // m/s
    timeout_ = declare_parameter<double>("timeout", 15.0);  // s, a bin needs 6 s at most
    has_outlet_ = declare_parameter<bool>("outlet", false);  // another conveyor takes the bins over
    if (has_outlet_) {
      outlet_ready_subscription_ = create_subscription<std_msgs::msg::Bool>(
        "conveyor/outlet_ready", 1, [this](const std_msgs::msg::Bool & message) { outlet_ready_ = message.data; });
      sending_ = create_publisher<std_msgs::msg::Bool>("conveyor/sending", 1);
    }
    const auto names = has_outlet_ ? std::vector<std::string>{"sorting"} : std::vector<std::string>{"sorting", "exit", "full"};
    for (const std::string & name : names) {
      barriers_[name] = create_subscription<std_msgs::msg::Bool>(
        "conveyor/barrier_" + name + "/blocked", 1,
        [this, name](const std_msgs::msg::Bool & message) { blocked_[name] = message.data; });
    }
    infeed_ = create_publisher<std_msgs::msg::Float64>("conveyor/infeed/speed", 1);
    outfeed_ = create_publisher<std_msgs::msg::Float64>("conveyor/outfeed/speed", 1);
    timer_ = rclcpp::create_timer(this, get_clock(), 20ms, [this] { cycle(); });
    server_ = rclcpp_action::create_server<RunConveyor>(
      this, "run_conveyor",
      [this](const auto &, const auto & goal) {
        const bool known = goal->target == RunConveyor::Goal::TO_SORTING || goal->target == RunConveyor::Goal::TO_EXIT;
        return goal_ || !known ? rclcpp_action::GoalResponse::REJECT : rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
      },
      [](const auto &) { return rclcpp_action::CancelResponse::ACCEPT; },
      [this](const std::shared_ptr<Goal> goal) {
        goal_ = goal;
        start_ = now();
        gap_seen_ = false;
      });
    RCLCPP_INFO(get_logger(), "Conveyor ready");
  }

private:
  void cycle()
  {
    if (!goal_) {
      move(0.0, 0.0);
    } else if (goal_->is_canceling()) {
      finish(ErrorCode::NONE, "Canceled");
    } else if (blocked_.size() < barriers_.size()) {
      // The light barriers have not reported yet
      move(0.0, 0.0);
      check_timeout();
    } else if (goal_->get_goal()->target == RunConveyor::Goal::TO_SORTING) {
      if (blocked_["sorting"]) {
        finish(ErrorCode::NONE, "A bin is at the sorting place");
      } else {
        move(speed_, 0.0);
        check_timeout();
      }
    } else if (has_outlet_) {
      hand_over();
    } else {
      // The bin before this one still stands in the light barrier. It has to leave it first.
      gap_seen_ = gap_seen_ || !blocked_["exit"];
      if (gap_seen_ && blocked_["exit"]) {
        finish(ErrorCode::NONE, "The bin has left the sorting place");
      } else if (blocked_["full"]) {
        finish(ErrorCode::FULL, "There is no space left at the end of the conveyor");
      } else {
        move(speed_, speed_);
        check_timeout();
      }
    }
  }

  // The other conveyor says when it has room, and this one says when it moves a bin. The other one is not ready any more
  // as soon as the bin has arrived. Machines in a line often agree in this way.
  void hand_over()
  {
    if (outlet_ready_) {
      if (!is_sending_) {
        is_sending_ = true;
        start_ = now();
      }
      // Stop when the bin has left this belt. Otherwise the next bin would come along.
      gap_seen_ = gap_seen_ || !blocked_["sorting"];
      move(gap_seen_ ? 0.0 : speed_, 0.0);
      check_timeout();
    } else if (is_sending_) {
      finish(ErrorCode::NONE, "The bin has been handed over");
    } else {
      move(0.0, 0.0);  // wait for room
    }
  }

  void check_timeout()
  {
    if ((now() - start_).seconds() > timeout_) {
      finish(ErrorCode::TIMEOUT, "No bin arrived at the light barrier");
    }
  }

  void move(double infeed, double outfeed)
  {
    std_msgs::msg::Float64 message;
    message.data = infeed;
    infeed_->publish(message);
    if (has_outlet_) {
      std_msgs::msg::Bool sending;
      sending.data = is_sending_;
      sending_->publish(sending);
    } else {
      message.data = outfeed;
      outfeed_->publish(message);
    }
  }

  void finish(uint8_t error, const std::string & message)
  {
    is_sending_ = false;
    move(0.0, 0.0);
    const auto goal = std::move(goal_);
    goal_ = nullptr;  // first, so that whoever gets the result can send the next goal
    auto result = std::make_shared<RunConveyor::Result>();
    result->error.value = error;
    result->error.message = message;
    if (goal->is_canceling()) {
      goal->canceled(result);
    } else if (error == ErrorCode::NONE) {
      goal->succeed(result);
    } else {
      goal->abort(result);
    }
    RCLCPP_INFO(get_logger(), "%s", message.c_str());
  }

  double speed_, timeout_;
  std::map<std::string, bool> blocked_;
  std::map<std::string, rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr> barriers_;
  rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr infeed_, outfeed_;
  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp_action::Server<RunConveyor>::SharedPtr server_;

  std::shared_ptr<Goal> goal_;  // the current one, if there is one
  rclcpp::Time start_;
  bool gap_seen_ = false;

  bool has_outlet_ = false, outlet_ready_ = false, is_sending_ = false;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr outlet_ready_subscription_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr sending_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<Conveyor>());
  rclcpp::shutdown();
  return 0;
}
