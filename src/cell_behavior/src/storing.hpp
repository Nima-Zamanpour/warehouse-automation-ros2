#pragma once

#include <algorithm>
#include <array>
#include <memory>
#include <string>
#include <vector>

#include <behaviortree_cpp/action_node.h>
#include <rclcpp/rclcpp.hpp>

#include "cell_interfaces/msg/shelf_list.hpp"
#include "poses.hpp"

// Waits until the fleet control reports a shelf at a place.
class WaitForShelf : public BT::StatefulActionNode
{
public:
  WaitForShelf(const std::string & name, const BT::NodeConfig & config, const rclcpp::Node::SharedPtr & node)
  : StatefulActionNode(name, config), node_(node)
  {
    subscription_ = node_->create_subscription<cell_interfaces::msg::ShelfList>(
      "/fleet/shelves", rclcpp::QoS(1).transient_local(),
      [this](const cell_interfaces::msg::ShelfList & message) { shelves_ = message; });
  }

  static BT::PortsList providedPorts()
  {
    return {
      BT::InputPort<std::string>("place", "a name from warehouse.yaml"),
      BT::OutputPort<geometry_msgs::msg::PoseStamped>("shelf", "where the lidar has seen it, in the map")};
  }

private:
  BT::NodeStatus onStart() override
  {
    RCLCPP_INFO(node_->get_logger(), "%s", name().c_str());
    return onRunning();
  }

  BT::NodeStatus onRunning() override
  {
    const auto place = getInput<std::string>("place").value();
    for (size_t i = 0; i < std::min(shelves_.places.size(), shelves_.poses.size()); ++i) {
      if (shelves_.places[i] == place) {
        setOutput("shelf", shelves_.poses[i]);
        return BT::NodeStatus::SUCCESS;
      }
    }
    return BT::NodeStatus::RUNNING;
  }

  void onHalted() override {}

  rclcpp::Node::SharedPtr node_;
  rclcpp::Subscription<cell_interfaces::msg::ShelfList>::SharedPtr subscription_;
  cell_interfaces::msg::ShelfList shelves_;
};

// Chooses a free slot for a bin. Every colour has its own level: bins of other colours only go there when nothing else
// is free. Without a colour, it only checks whether there is a free slot. The error is FULL if there is none.
class ChooseSlot : public BT::SyncActionNode
{
public:
  using SyncActionNode::SyncActionNode;

  static BT::PortsList providedPorts()
  {
    return {
      BT::InputPort<std::string>("slots", "all slots, separated by ;"),
      BT::BidirectionalPort<std::string>("used", "the ones that were chosen before"),
      BT::InputPort<std::string>("color", "", "of the bin"),
      BT::OutputPort<std::string>("slot"),
      BT::OutputPort<std::string>("error")};
  }

private:
  BT::NodeStatus tick() override
  {
    const auto slots = getInput<std::string>("slots").value(), color = getInput<std::string>("color").value();
    const auto used = getInput<std::string>("used").value();
    std::string best;
    for (const auto & part : BT::splitString(slots, ';')) {
      const std::string slot(part);
      if (used.find(slot + ";") == std::string::npos && (best.empty() || (!fits(best, color) && fits(slot, color)))) {
        best = slot;
      }
    }
    if (best.empty()) {
      setOutput("error", std::string("FULL"));
      return BT::NodeStatus::FAILURE;
    }
    setOutput("error", std::string("NONE"));
    if (!color.empty()) {
      setOutput("slot", best);
      setOutput("used", used + best + ";");
    }
    return BT::NodeStatus::SUCCESS;
  }

  static bool fits(const std::string & slot, const std::string & color)
  {
    static const std::array<std::pair<const char *, const char *>, 3> levels{
      {{"blue", "top"}, {"green", "middle"}, {"yellow", "bottom"}}};
    return std::any_of(levels.begin(), levels.end(), [&](const auto & level) {
      return color == level.first && slot.rfind(level.second, 0) == 0;
    });
  }
};
