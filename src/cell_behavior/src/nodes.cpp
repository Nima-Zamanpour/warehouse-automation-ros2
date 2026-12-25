#include "nodes.hpp"

#include "action_node.hpp"
#include "bring_shelf.hpp"
#include "cell_interfaces/action/find_bin.hpp"
#include "cell_interfaces/action/find_cube.hpp"
#include "cell_interfaces/action/find_shelf.hpp"
#include "cell_interfaces/action/move_shelf.hpp"
#include "cell_interfaces/action/pick_bin.hpp"
#include "cell_interfaces/action/place_bin.hpp"
#include "cell_interfaces/action/run_conveyor.hpp"
#include "cell_interfaces/action/sort_cube.hpp"
#include "cell_interfaces/action/store_bin.hpp"
#include "cell_interfaces/action/take_bin.hpp"
#include "poses.hpp"
#include "storing.hpp"

namespace action = cell_interfaces::action;
using Pose = geometry_msgs::msg::PoseStamped;

namespace
{
// Reads an input port. A missing one is a mistake in the tree file, so it ends the program.
template <typename T>
T need(const BT::TreeNode & node, const std::string & port)
{
  const auto value = node.getInput<T>(port);
  if (!value) {
    throw BT::RuntimeError(node.name(), ": ", value.error());
  }
  return value.value();
}

class TakeBin : public ActionNode<action::TakeBin>
{
public:
  using ActionNode::ActionNode;
  static BT::PortsList providedPorts()
  {
    return with_error({BT::InputPort<Pose>("shelf"), BT::InputPort<std::string>("slot")});
  }

private:
  Goal make_goal() override
  {
    Goal goal;
    goal.shelf = need<Pose>(*this, "shelf");
    goal.slot = need<std::string>(*this, "slot");
    return goal;
  }
};

class PlaceBin : public ActionNode<action::PlaceBin>
{
public:
  using ActionNode::ActionNode;
  static BT::PortsList providedPorts() { return with_error({BT::InputPort<Pose>("place")}); }

private:
  Goal make_goal() override
  {
    Goal goal;
    goal.place = need<Pose>(*this, "place");
    return goal;
  }
};

class RunConveyor : public ActionNode<action::RunConveyor>
{
public:
  using ActionNode::ActionNode;
  static BT::PortsList providedPorts()
  {
    return with_error({BT::InputPort<std::string>("until", "'sorting' or 'exit', where the bin should be")});
  }

private:
  Goal make_goal() override
  {
    const auto until = need<std::string>(*this, "until");
    if (until != "sorting" && until != "exit") {
      throw BT::RuntimeError(name(), ": the conveyor has no place '", until, "'");
    }
    Goal goal;
    goal.target = until == "sorting" ? Goal::TO_SORTING : Goal::TO_EXIT;
    return goal;
  }
};

class FindBin : public ActionNode<action::FindBin>
{
public:
  using ActionNode::ActionNode;
  static BT::PortsList providedPorts()
  {
    return with_error(
      {BT::InputPort<double>("patience", "how long to wait for a bin, in seconds"), BT::OutputPort<Pose>("bin"),
       BT::OutputPort<std::string>("color")});
  }

private:
  Goal make_goal() override
  {
    Goal goal;
    goal.patience = static_cast<float>(need<double>(*this, "patience"));
    return goal;
  }
  void use_result(const Result & result) override
  {
    setOutput("bin", result.bin);
    setOutput("color", result.color);
  }
};

class FindShelf : public ActionNode<action::FindShelf>
{
public:
  using ActionNode::ActionNode;
  static BT::PortsList providedPorts()
  {
    return with_error({BT::InputPort<Pose>("expected"), BT::OutputPort<Pose>("shelf")});
  }

private:
  Goal make_goal() override
  {
    Goal goal;
    goal.expected = need<Pose>(*this, "expected");
    return goal;
  }
  void use_result(const Result & result) override { setOutput("shelf", result.shelf); }
};

class PickBin : public ActionNode<action::PickBin>
{
public:
  using ActionNode::ActionNode;
  static BT::PortsList providedPorts() { return with_error({BT::InputPort<Pose>("bin")}); }

private:
  Goal make_goal() override
  {
    Goal goal;
    goal.place = need<Pose>(*this, "bin");
    return goal;
  }
};

class StoreBin : public ActionNode<action::StoreBin>
{
public:
  using ActionNode::ActionNode;
  static BT::PortsList providedPorts()
  {
    return with_error({BT::InputPort<Pose>("shelf"), BT::InputPort<std::string>("slot")});
  }

private:
  Goal make_goal() override
  {
    Goal goal;
    goal.shelf = need<Pose>(*this, "shelf");
    goal.slot = need<std::string>(*this, "slot");
    return goal;
  }
};

// Orders a transport from the fleet control. It can take minutes until a robot is free and the goal is empty.
class MoveShelf : public ActionNode<action::MoveShelf>
{
public:
  using ActionNode::ActionNode;
  static BT::PortsList providedPorts()
  {
    return with_error(
      {BT::InputPort<std::string>("source"), BT::InputPort<std::string>("goal", "names from warehouse.yaml"),
       BT::OutputPort<Pose>("delivered", "where the lidar sees the shelf in the end, in the map")});
  }

private:
  Goal make_goal() override
  {
    Goal goal;
    goal.source = need<std::string>(*this, "source");
    goal.goal = need<std::string>(*this, "goal");
    return goal;
  }
  void use_result(const Result & result) override { setOutput("delivered", result.shelf); }
};

class FindCube : public ActionNode<action::FindCube>
{
public:
  using ActionNode::ActionNode;
  static BT::PortsList providedPorts()
  {
    return with_error(
      {BT::InputPort<bool>("one_color", false, "ignore the cubes of the most frequent colour"),
       BT::OutputPort<Pose>("cube"), BT::OutputPort<std::string>("color")});
  }

private:
  Goal make_goal() override
  {
    Goal goal;
    goal.one_color = need<bool>(*this, "one_color");
    return goal;
  }
  void use_result(const Result & result) override
  {
    setOutput("cube", result.cube);
    setOutput("color", result.color);
  }
};

class SortCube : public ActionNode<action::SortCube>
{
public:
  using ActionNode::ActionNode;
  static BT::PortsList providedPorts()
  {
    return with_error({BT::InputPort<Pose>("cube"), BT::InputPort<std::string>("color")});
  }

private:
  Goal make_goal() override
  {
    Goal goal;
    goal.cube = need<Pose>(*this, "cube");
    goal.color = need<std::string>(*this, "color");
    return goal;
  }
};
}  // namespace

void register_nodes(BT::BehaviorTreeFactory & factory, const rclcpp::Node::SharedPtr & node)
{
  factory.registerNodeType<BringShelf>("BringShelf", node);
  factory.registerNodeType<ChooseSlot>("ChooseSlot");
  factory.registerNodeType<FindBin>("FindBin", node, "find_bin");
  factory.registerNodeType<FindShelf>("FindShelf", node, "find_shelf");
  factory.registerNodeType<PickBin>("PickBin", node, "pick_bin");
  factory.registerNodeType<StoreBin>("StoreBin", node, "store_bin");
  factory.registerNodeType<WaitForShelf>("WaitForShelf", node);
  factory.registerNodeType<MoveShelf>("MoveShelf", node, "/move_shelf");
  factory.registerNodeType<TakeBin>("TakeBin", node, "take_bin");
  factory.registerNodeType<PlaceBin>("PlaceBin", node, "place_bin");
  factory.registerNodeType<RunConveyor>("RunConveyor", node, "run_conveyor");
  factory.registerNodeType<FindCube>("FindCube", node, "find_cube");
  factory.registerNodeType<SortCube>("SortCube", node, "sorter/sort_cube");
}
