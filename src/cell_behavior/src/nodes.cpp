#include "nodes.hpp"

#include "action_node.hpp"
#include "bring_shelf.hpp"
#include "cell_interfaces/action/find_cube.hpp"
#include "cell_interfaces/action/place_bin.hpp"
#include "cell_interfaces/action/run_conveyor.hpp"
#include "cell_interfaces/action/sort_cube.hpp"
#include "cell_interfaces/action/take_bin.hpp"
#include "poses.hpp"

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

class FindCube : public ActionNode<action::FindCube>
{
public:
  using ActionNode::ActionNode;
  static BT::PortsList providedPorts()
  {
    return with_error({BT::OutputPort<Pose>("cube"), BT::OutputPort<std::string>("color")});
  }

private:
  Goal make_goal() override { return Goal(); }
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
  factory.registerNodeType<TakeBin>("TakeBin", node, "take_bin");
  factory.registerNodeType<PlaceBin>("PlaceBin", node, "place_bin");
  factory.registerNodeType<RunConveyor>("RunConveyor", node, "run_conveyor");
  factory.registerNodeType<FindCube>("FindCube", node, "find_cube");
  factory.registerNodeType<SortCube>("SortCube", node, "sort_cube");
}
