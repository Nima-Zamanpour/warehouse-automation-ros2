// Takes Euro bins out of a shelf and puts them down. Offers the actions take_bin and place_bin.

#include <map>
#include <optional>

#include <moveit_msgs/msg/attached_collision_object.hpp>

#include "arm_control/suction_arm.hpp"
#include "cell_interfaces/action/place_bin.hpp"
#include "cell_interfaces/action/take_bin.hpp"

using arm_control::add_box;
using arm_control::ErrorCode;
using arm_control::Failure;
using arm_control::make_object;
using arm_control::transform;
using cell_interfaces::action::PlaceBin;
using cell_interfaces::action::TakeBin;
using Eigen::Isometry3d;
using Eigen::Vector3d;

namespace
{
const Vector3d BIN_SIZE(0.60, 0.40, 0.20);  // x points away from the gripper
// How much bigger than they are bins are planned, on every side
const Vector3d TIGHT(-0.005, -0.005, -0.005);  // to stand on something
const Vector3d SAFE(0.02, 0.02, 0.02);         // to be carried around
// In the shelf, a bin has less space than the error of the measured pose of the shelf, which is up to 2 cm. A larger size
// would refuse ways that are free. If the bin does get stuck, it comes off the gripper, and this is noticed.
const Vector3d IN_SHELF(-0.025, -0.025, -0.005);

constexpr double APPROACH = 0.12;   // m, distance to a bin before the slow part
constexpr double SEARCH = 0.04;     // m, how far behind the expected front to look for the bin
constexpr double EXIT_X = -0.98;     // m, front of a bin in the frame of the shelf when it is completely outside
constexpr double ABOVE = 0.08;      // m, height over the place before a bin is put down
constexpr double RELEASE = 0.012;   // m, height at which it is released, as a bin can hang a bit tilted

constexpr double TOUCH_SPEED = 0.04, CARRY_SPEED = 0.25, FREE_SPEED = 0.5;  // m/s

struct Slot
{
  Vector3d face;
  double yaw, lift, exit_y;
};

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

// Position of a bin from the middle of its front
void add_bin(moveit_msgs::msg::CollisionObject & object, const Isometry3d & face, const Vector3d & margin)
{
  add_box(object, face * transform({BIN_SIZE.x() / 2, 0, 0}), BIN_SIZE + 2 * margin);
}
}  // namespace

class BinHandling : public arm_control::SuctionArm
{
public:
  explicit BinHandling(const rclcpp::Node::SharedPtr & node)
  : SuctionArm(node, {"", "bin_arm", "tcp", "ompl", "RRTConnect", 4, FREE_SPEED})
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

    take_server_ = make_server<TakeBin>("take_bin", [this](auto & goal) { watch_loss([&] { take(goal); }); });
    place_server_ = make_server<PlaceBin>("place_bin", [this](auto & goal) { watch_loss([&] { place(goal); }); });
    RCLCPP_INFO(node_->get_logger(), "Ready for bins");
  }

  ~BinHandling() override { wait_for_worker(); }

private:
  // After a bin was lost, the gripper is empty for the planning scene as well
  void watch_loss(const std::function<void()> & work)
  {
    try {
      work();
    } catch (const Failure & failure) {
      if (failure.error == ErrorCode::LOST) {
        set_suction(false);
        release_object();
      }
      throw;
    }
  }

  // The two actions

  void take(Goal<TakeBin> & goal)
  {
    const auto & request = *goal.get_goal();
    const auto found = slots_.find(request.slot);
    if (found == slots_.end()) {
      throw Failure(ErrorCode::INVALID_GOAL, "Unknown slot '" + request.slot + "'");
    }
    if (holding_) {
      throw Failure(ErrorCode::INVALID_GOAL, "The arm is already holding a bin");
    }
    const Slot & slot = found->second;
    const Isometry3d shelf = to_planning_frame(request.shelf);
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
      throw Failure(ErrorCode::NO_CONTACT, "There is no bin in slot '" + request.slot + "'");
    }

    report(goal, "Pulling the bin out");
    const Isometry3d face = current_face();
    hold_object(face, IN_SHELF);
    Isometry3d lifted = face;
    lifted.translation().z() += slot.lift;
    Vector3d position = shelf.inverse() * lifted.translation();
    position.y() = slot.exit_y;
    const Isometry3d straight = shelf * transform(position);
    position.x() = EXIT_X;
    try {
      go_straight({tool_at(lifted), tool_at(straight), tool_at(shelf * transform(position))}, CARRY_SPEED, Watch::LOSS);
    } catch (const Failure & failure) {
      if (failure.error == ErrorCode::NO_PATH) {
        // The bin has not moved yet. Leave it there, so that it can be tried again.
        set_suction(false);
        release_object();
        scene_.applyCollisionObject(remove_object("held_bin"));
        go_straight({tool_at(face * transform({-APPROACH, 0, 0}))}, CARRY_SPEED, Watch::NOTHING);
      }
      throw;
    }
  }

  void place(Goal<PlaceBin> & goal)
  {
    if (!holding_) {
      throw Failure(ErrorCode::INVALID_GOAL, "The arm is not holding a bin");
    }
    const Isometry3d bottom = to_planning_frame(goal.get_goal()->place);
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
    go_to("ready", Watch::NOTHING);
  }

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

  // Poses

  // Front of the bin that touches the cups
  Isometry3d current_face()
  {
    const Isometry3d tool = current_tool();
    const Isometry3d turn = tool_at(Isometry3d::Identity());
    return tool * turn.inverse();
  }

  // Planning scene

  // The pose of a delivered shelf can be wrong by 2 cm and 1 degree. A planned way could pass so close that the arm hits
  // the real shelf, so this box around all of it is 5 cm larger. It ends in front of the arm's place before a bin.
  void keep_away_from_shelf()
  {
    if (!shelf_) {
      return;
    }
    auto zone = make_object("shelf_zone", planning_frame());
    add_box(zone, *shelf_ * transform({0.01, 0, 0.9}), {0.80, 1.02, 1.8});
    if (!scene_.applyCollisionObject(zone)) {
      throw Failure(ErrorCode::MOTION_FAILED, "The planning scene does not answer");
    }
  }

  void show_shelf(const Isometry3d & pose, const std::string & needed_slot)
  {
    std::vector<moveit_msgs::msg::CollisionObject> objects{make_object("shelf", planning_frame())};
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
        objects.push_back(make_object("bin_" + name, planning_frame()));
        add_bin(objects.back(), pose * transform(slot.face, slot.yaw), TIGHT);
      }
    }
    if (!scene_.applyCollisionObjects(objects)) {
      throw Failure(ErrorCode::MOTION_FAILED, "The planning scene does not answer");
    }
    emptied_[needed_slot] = true;
  }

  moveit_msgs::msg::CollisionObject remove_object(const std::string & id)
  {
    auto object = make_object(id, planning_frame());
    object.operation = moveit_msgs::msg::CollisionObject::REMOVE;
    return object;
  }

  void hold_object(const Isometry3d & face, const Vector3d & margin)
  {
    moveit_msgs::msg::AttachedCollisionObject attached;
    attached.link_name = "cups";
    attached.touch_links = {"cups", "gripper"};
    attached.object = make_object("held_bin", planning_frame());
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

  std::map<std::string, Slot> slots_;
  std::map<std::string, bool> emptied_;
  std::optional<Isometry3d> shelf_;  // the last one
  std::vector<Vector3d> via_points_;  // x, y and yaw of the gripped side of the bin

  rclcpp_action::Server<TakeBin>::SharedPtr take_server_;
  rclcpp_action::Server<PlaceBin>::SharedPtr place_server_;
};

int main(int argc, char ** argv) { return arm_control::spin<BinHandling>(argc, argv, "bin_handling"); }
