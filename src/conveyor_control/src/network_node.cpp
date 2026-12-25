// Moves the bins through the conveyor network. It does the work of a PLC: every 20 ms it reads the light barriers, runs
// the program in network.cpp, and sets the speeds of the belts.

#include <chrono>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/color_rgba.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_srvs/srv/trigger.hpp>

#include "cell_interfaces/msg/network_state.hpp"
#include "cell_interfaces/srv/read_color.hpp"
#include "network.hpp"

using cell_interfaces::msg::NetworkState;
using cell_interfaces::srv::ReadColor;
using std_msgs::msg::Bool;
using std_msgs::msg::ColorRGBA;
using std_msgs::msg::Float64;
using namespace std::chrono_literals;

// Publishes a value when it changes, and otherwise twice a second. This keeps the load low with many belts.
template <typename Message>
class Output
{
public:
  Output(rclcpp::Node & node, const std::string & topic) : publisher_(node.create_publisher<Message>(topic, 1)) {}

  void set(const Message & message, double time)
  {
    if (!last_ || *last_ != message || time - sent_ >= 0.5) {
      publisher_->publish(message);
      last_ = message;
      sent_ = time;
    }
  }

private:
  typename rclcpp::Publisher<Message>::SharedPtr publisher_;
  std::optional<Message> last_;
  double sent_ = 0.0;
};

class NetworkNode : public rclcpp::Node
{
public:
  NetworkNode() : Node("conveyor_network"), network_(load())
  {
    speed_ = declare_parameter<double>("speed", 0.4);  // m/s
    for (const auto & barrier : network_.barriers()) {
      subscribe("network/" + barrier + "/blocked", barrier, blocked_);
    }
    for (const auto & inlet : network_.inlets()) {
      subscribe(inlet + "/conveyor/sending", inlet, offers_);
      ready_.emplace_back(inlet, Output<Bool>(*this, inlet + "/conveyor/outlet_ready"));
    }
    for (const auto & zone : network_.zones()) {
      along_.emplace_back(*this, "network/" + zone.name + "/speed");
      if (zone.module) {
        across_.emplace(zone.name, Output<Float64>(*this, "network/" + zone.name + "/cross_speed"));
      }
    }
    for (const auto & zone : declare_parameter<std::vector<std::string>>("lights", std::vector<std::string>())) {
      lights_.emplace_back(zone, Output<ColorRGBA>(*this, "network/light_" + zone + "/color"));
    }
    state_ = create_publisher<NetworkState>("network/state", 1);
    camera_ = create_client<ReadColor>("network/read_color");
    reset_ = create_service<std_srvs::srv::Trigger>(
      "network/reset", [this](
        const std::shared_ptr<std_srvs::srv::Trigger::Request>, std::shared_ptr<std_srvs::srv::Trigger::Response> answer) {
        network_.reset();
        answer->success = true;
      });
    timer_ = rclcpp::create_timer(this, get_clock(), 20ms, [this] { cycle(); });
    RCLCPP_INFO(get_logger(), "Conveyor network ready");
  }

private:
  Network load()
  {
    std::vector<Network::Zone> zones;
    for (const auto & name : declare_parameter<std::vector<std::string>>("zone_names")) {
      const auto prefix = "zones." + name + ".";
      zones.push_back({name, declare_parameter<double>(prefix + "yaw"), declare_parameter<bool>(prefix + "module", false)});
    }
    return Network(
      zones, declare_parameter<std::vector<std::string>>("links"), declare_parameter<std::string>("scan_zone", ""),
      declare_parameter<double>("transfer_timeout", 12.0));
  }

  void subscribe(const std::string & topic, const std::string & name, std::map<std::string, bool> & values)
  {
    inputs_.push_back(create_subscription<Bool>(
      topic, 1, [name, &values](const Bool & message) { values[name] = message.data; }));
  }

  void cycle()
  {
    if (blocked_.size() < network_.barriers().size()) {
      return;  // the light barriers have not reported yet
    }
    const double time = now().seconds();
    network_.step(time, blocked_, offers_);
    read_color();

    for (size_t i = 0; i < network_.zones().size(); ++i) {
      const auto motion = network_.motion(i);
      along_[i].set(Float64().set__data(motion.along * speed_), time);
      const auto across = across_.find(network_.zones()[i].name);
      if (across != across_.end()) {
        across->second.set(Float64().set__data(motion.across * speed_), time);
      }
    }
    for (auto & [inlet, output] : ready_) {
      output.set(Bool().set__data(network_.is_ready(inlet)), time);
    }
    if (!network_.fault().empty() && network_.fault() != reported_fault_) {
      RCLCPP_ERROR(get_logger(), "%s. The network stands still until network/reset is called.", network_.fault().c_str());
    }
    reported_fault_ = network_.fault();
    publish_state(time);
  }

  void read_color()
  {
    if (!network_.wants_color() || asked_ || !camera_->service_is_ready()) {
      return;
    }
    asked_ = true;
    camera_->async_send_request(
      std::make_shared<ReadColor::Request>(), [this](rclcpp::Client<ReadColor>::SharedFuture answer) {
        asked_ = false;
        const auto & result = *answer.get();
        if (result.error.value != cell_interfaces::msg::ErrorCode::NONE) {
          RCLCPP_WARN(get_logger(), "The colour of a bin is unknown: %s", result.error.message.c_str());
          return;  // the next cycle asks again
        }
        RCLCPP_INFO(get_logger(), "The camera sees a bin with %s", result.color.c_str());
        network_.set_color(result.color);
      });
  }

  void publish_state(double time)
  {
    NetworkState message;
    message.fault = network_.fault();
    std::map<std::string, bool> green;
    for (size_t i = 0; i < network_.zones().size(); ++i) {
      message.zones.push_back(network_.zones()[i].name);
      message.states.push_back(static_cast<uint8_t>(network_.state(i)));
      message.colors.push_back(network_.color(i));
      green[network_.zones()[i].name] = network_.state(i) == Network::State::SENDING;
    }
    for (auto & [zone, output] : lights_) {
      ColorRGBA color;
      color.r = green[zone] ? 0.05F : 0.95F;
      color.g = green[zone] ? 0.85F : 0.05F;
      color.b = 0.05F;
      color.a = 1.0F;
      output.set(color, time);
    }
    if (message != last_state_ || time - state_sent_ >= 0.5) {
      state_->publish(message);
      last_state_ = message;
      state_sent_ = time;
    }
  }

  Network network_;
  double speed_;
  std::map<std::string, bool> blocked_, offers_;
  std::vector<rclcpp::Subscription<Bool>::SharedPtr> inputs_;
  std::vector<Output<Float64>> along_;
  std::map<std::string, Output<Float64>> across_;  // only the modules have this
  std::vector<std::pair<std::string, Output<Bool>>> ready_;
  std::vector<std::pair<std::string, Output<ColorRGBA>>> lights_;
  rclcpp::Publisher<NetworkState>::SharedPtr state_;
  rclcpp::Client<ReadColor>::SharedPtr camera_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_;
  rclcpp::TimerBase::SharedPtr timer_;
  std::string reported_fault_;
  NetworkState last_state_;
  double state_sent_ = 0.0;
  bool asked_ = false;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<NetworkNode>());
  rclcpp::shutdown();
  return 0;
}
