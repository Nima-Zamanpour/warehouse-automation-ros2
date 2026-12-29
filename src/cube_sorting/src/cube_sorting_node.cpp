// Takes cubes out of a bin and puts them into the box of their colour. Offers the action sort_cube in its namespace.

#include <cmath>
#include <map>

#include "arm_control/suction_arm.hpp"
#include "cell_interfaces/action/sort_cube.hpp"

using arm_control::ErrorCode;
using arm_control::Failure;
using cell_interfaces::action::SortCube;
using Eigen::Isometry3d;
using Eigen::Vector3d;

namespace
{
constexpr double CUBE = 0.05;     // m
constexpr double TRAVEL = 1.12;   // m, height of the gripper between bin and boxes: the cube passes over the rim
constexpr double APPROACH = 0.04;  // m, distance to a cube before the slow part
constexpr double SEARCH = 0.02;    // m, how far below the expected height to look for the cube
constexpr double RELEASE = 0.02;   // m, height from which a cube falls into its box
constexpr double PITCH = 0.085;    // m, between two cubes in a box. Each layer has 3 x 3.

constexpr double TOUCH_SPEED = 0.05, STRAIGHT_SPEED = 0.6, FREE_SPEED = 1.0;  // m/s

struct Box
{
  Vector3d floor;  // its middle
  int count = 0;   // cubes in it
};

// The gripper points down. Its other axis points away from the arm, so that the wrist never has to turn far.
Isometry3d tool_at(const Vector3d & position)
{
  Isometry3d tool = Isometry3d::Identity();
  tool.translation() = position;
  tool.linear() = (Eigen::AngleAxisd(std::atan2(position.y(), position.x()), Vector3d::UnitZ()) *
    Eigen::AngleAxisd(M_PI, Vector3d::UnitX())).toRotationMatrix();
  return tool;
}

Isometry3d at_height(Isometry3d tool, double height)
{
  tool.translation().z() = height;
  return tool;
}
}  // namespace

class CubeSorting : public arm_control::SuctionArm
{
public:
  explicit CubeSorting(const rclcpp::Node::SharedPtr & node)
  : SuctionArm(node, {"", "sorter_tcp", "pilz_industrial_motion_planner", "PTP", 1, FREE_SPEED})
  {
    for (const auto & color : node_->declare_parameter<std::vector<std::string>>("colors")) {
      const auto floor = node_->declare_parameter<std::vector<double>>("boxes." + color);
      boxes_[color].floor = {floor.at(0), floor.at(1), floor.at(2)};
    }
    server_ = make_server<SortCube>("sort_cube", [this](auto & goal) {
      try {
        sort(goal);
      } catch (const Failure &) {
        if (!clear_the_view()) {
          throw Failure(ErrorCode::BLOCKED, "The arm cannot move away from the bin");
        }
        throw;
      }
    });
    RCLCPP_INFO(node_->get_logger(), "Ready for cubes");
  }

  ~CubeSorting() override { wait_for_worker(); }

private:
  void sort(Goal<SortCube> & goal)
  {
    const auto & request = *goal.get_goal();
    const auto found = boxes_.find(request.color);
    if (found == boxes_.end()) {
      throw Failure(ErrorCode::INVALID_GOAL, "There is no box for the colour '" + request.color + "'");
    }
    Box & box = found->second;
    const Isometry3d cube = tool_at(to_planning_frame(request.cube).translation());
    const double top = cube.translation().z();

    report(goal, "Reaching for the " + request.color + " cube");
    rise();
    go_to(at_height(cube, TRAVEL), Watch::NOTHING);
    go_straight({at_height(cube, top + APPROACH)}, STRAIGHT_SPEED, Watch::NOTHING);
    set_suction(true);
    go_straight({at_height(cube, top - SEARCH)}, TOUCH_SPEED, Watch::CONTACT);
    if (!holding_) {
      throw Failure(ErrorCode::NO_CONTACT, "There is no cube at this place");
    }

    report(goal, "Putting it into its box");
    go_straight({at_height(current_tool(), TRAVEL)}, STRAIGHT_SPEED, Watch::LOSS);
    const Vector3d place = next_place(box);
    go_to(tool_at({place.x(), place.y(), TRAVEL}), Watch::LOSS);
    auto feedback = std::make_shared<SortCube::Feedback>();
    feedback->phase = "Above the box";
    feedback->out_of_bin = true;
    goal.publish_feedback(feedback);
    go_straight({tool_at(place + Vector3d(0, 0, CUBE + RELEASE))}, STRAIGHT_SPEED, Watch::LOSS);
    set_suction(false);
    ++box.count;
    rise();
  }

  // Where the bottom of the next cube goes
  static Vector3d next_place(const Box & box)
  {
    const int layer = box.count / 9, row = box.count % 9 / 3, column = box.count % 3;
    return box.floor + Vector3d(PITCH * (column - 1), PITCH * (row - 1), CUBE * layer);
  }

  // Out of a bin or box, before the arm moves to the side
  void rise()
  {
    const Isometry3d tool = current_tool();
    if (tool.translation().z() < TRAVEL - 0.005) {
      go_straight({at_height(tool, TRAVEL)}, STRAIGHT_SPEED, Watch::NOTHING);
    }
  }

  // After a failure: the camera has to see the bin again, and the other arm needs the space
  bool clear_the_view()
  {
    try {
      set_suction(false);
      rise();
      go_to("ready", Watch::NOTHING);
      return true;
    } catch (const Failure & failure) {
      RCLCPP_WARN(node_->get_logger(), "The arm could not move back: %s", failure.what());
      return false;
    }
  }

  std::map<std::string, Box> boxes_;
  rclcpp_action::Server<SortCube>::SharedPtr server_;
};

int main(int argc, char ** argv) { return arm_control::spin<CubeSorting>(argc, argv, "cube_sorting"); }
