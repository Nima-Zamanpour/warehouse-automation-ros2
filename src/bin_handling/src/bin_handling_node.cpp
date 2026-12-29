// Moves Euro bins between shelves and conveyors. Offers the actions take_bin and place_bin (from a shelf to a conveyor),
// and pick_bin and store_bin (from a conveyor into a shelf).

#include <map>
#include <optional>
#include <set>

#include <moveit_msgs/msg/attached_collision_object.hpp>

#include "arm_control/suction_arm.hpp"
#include "cell_interfaces/action/pick_bin.hpp"
#include "cell_interfaces/action/place_bin.hpp"
#include "cell_interfaces/action/store_bin.hpp"
#include "cell_interfaces/action/take_bin.hpp"

using arm_control::add_box;
using arm_control::ErrorCode;
using arm_control::Failure;
using arm_control::make_object;
using arm_control::transform;
using cell_interfaces::action::PickBin;
using cell_interfaces::action::PlaceBin;
using cell_interfaces::action::StoreBin;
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
  : SuctionArm(node, {"bin_arm", "tcp", "ompl", "RRTConnect", 4, FREE_SPEED})
  {
    for (const auto & name : node_->declare_parameter<std::vector<std::string>>("slot_names")) {
      const std::string prefix = "slots." + name + ".";
      const auto face = node_->declare_parameter<std::vector<double>>(prefix + "face");
      slots_[name] = Slot{
        {face.at(0), face.at(1), face.at(2)}, node_->declare_parameter<double>(prefix + "yaw"),
        node_->declare_parameter<double>(prefix + "lift"), node_->declare_parameter<double>(prefix + "exit_y")};
    }

    for (const auto & [name, points] : {std::pair{"via_points", &via_points_}, {"store_via_points", &store_via_points_}}) {
      const auto via = node_->declare_parameter<std::vector<double>>(name, std::vector<double>{});
      for (size_t i = 0; i + 2 < via.size(); i += 3) {
        points->emplace_back(via[i], via[i + 1], via[i + 2]);
      }
    }
    carry_height_ = node_->declare_parameter<double>("carry_height", 0.0);
    const auto first = node_->declare_parameter<std::vector<double>>("first_bins", {0.0, 0.0, 0.0});
    first_bins_ = {first.at(0), first.at(1), first.at(2)};

    take_server_ = make_server<TakeBin>("take_bin", [this](auto & goal) { watch_loss([&] { take(goal); }); });
    place_server_ = make_server<PlaceBin>("place_bin", [this](auto & goal) { watch_loss([&] { place(goal); }); });
    pick_server_ = make_server<PickBin>("pick_bin", [this](auto & goal) { watch_loss([&] { pick(goal); }); });
    store_server_ = make_server<StoreBin>("store_bin", [this](auto & goal) { watch_loss([&] { store(goal); }); });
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

  // The actions

  void take(Goal<TakeBin> & goal)
  {
    const auto & request = *goal.get_goal();
    const Slot & slot = find_slot(request.slot);
    if (holding_) {
      throw Failure(ErrorCode::INVALID_GOAL, "The arm is already holding a bin");
    }
    const Isometry3d shelf = to_planning_frame(request.shelf);
    const Isometry3d expected = shelf * transform(slot.face, slot.yaw);

    report(goal, "Approaching the bin");
    release_object();
    emptied_.erase(request.slot);  // a slot that was emptied stays empty until somebody asks for it again
    show_shelf(shelf);
    emptied_.insert(request.slot);
    shelf_ = shelf;
    keep_away_from_shelf();
    go_to(tool_at(expected * transform({-APPROACH, 0, 0})), Watch::NOTHING);

    report(goal, "Reaching for the bin");
    // Now the arm may touch the bin
    scene_.applyCollisionObjects({remove_object("shelf_zone"), remove_object("bin_" + request.slot)});
    grip(expected, "There is no bin in slot '" + request.slot + "'");

    report(goal, "Pulling the bin out");
    const Isometry3d face = current_face();
    hold_object(IN_SHELF);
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
    hold_object(SAFE);
    const Isometry3d above = transform({0, 0, ABOVE}) * face;
    // If the shelf stands too close, the forearm has no space beside the pedestal at the height of the lowest bins
    Isometry3d raised = current_face();
    raised.translation().z() = above.translation().z();
    auto second = route_to(above, raised.translation().z());
    second.insert(second.begin(), tool_at(raised));
    go_straight_one_of({route_to(above, current_face().translation().z()), second}, CARRY_SPEED, Watch::LOSS);

    report(goal, "Putting the bin down");
    hold_object(TIGHT);
    go_straight({tool_at(transform({0, 0, RELEASE}) * face)}, TOUCH_SPEED, Watch::LOSS);
    set_suction(false);
    release_object();

    report(goal, "Moving back");
    go_straight({tool_at(face * transform({-APPROACH, 0, 0}))}, CARRY_SPEED, Watch::NOTHING);
    keep_away_from_shelf();
    go_to("ready", Watch::NOTHING);
  }

  void pick(Goal<PickBin> & goal)
  {
    if (holding_) {
      throw Failure(ErrorCode::INVALID_GOAL, "The arm is already holding a bin");
    }
    const Isometry3d bottom = to_planning_frame(goal.get_goal()->place);
    const Isometry3d expected = bottom * transform({-BIN_SIZE.x() / 2, 0, BIN_SIZE.z() / 2});

    report(goal, "Approaching the bin");
    release_object();
    // The first bin of each lane, side by side
    auto first_bins = make_object("first_bins", planning_frame());
    add_box(first_bins, expected * transform({BIN_SIZE.x() / 2, 0, 0}), first_bins_);
    scene_.applyCollisionObjects({remove_object("held_bin"), first_bins});
    go_to("turned", Watch::NOTHING);
    go_to(tool_at(expected * transform({-APPROACH, 0, 0})), Watch::NOTHING);
    scene_.applyCollisionObject(remove_object("first_bins"));

    report(goal, "Reaching for the bin");
    grip(expected, "There is no bin");

    report(goal, "Lifting the bin");
    hold_object(TIGHT);
    Isometry3d lifted = current_face();
    lifted.translation().z() = carry_height_;
    go_straight({tool_at(lifted)}, CARRY_SPEED, Watch::LOSS);
  }

  // The bins in a slot have about 1 cm of space on each side. So the pose of the shelf has to be measured well.
  void store(Goal<StoreBin> & goal)
  {
    const auto & request = *goal.get_goal();
    const Slot & slot = find_slot(request.slot);
    if (!holding_) {
      throw Failure(ErrorCode::INVALID_GOAL, "The arm is not holding a bin");
    }
    if (shelf_stamp_ != request.shelf.header.stamp) {
      shelf_stamp_ = request.shelf.header.stamp;
      std::vector<moveit_msgs::msg::CollisionObject> old_bins;
      for (const auto & [name, _] : slots_) {
        emptied_.insert(name);
        old_bins.push_back(remove_object("bin_" + name));  // they have left together with the last shelf
      }
      scene_.applyCollisionObjects(old_bins);
    }
    if (emptied_.count(request.slot) == 0) {
      throw Failure(ErrorCode::INVALID_GOAL, "There is already a bin in slot '" + request.slot + "'");
    }
    const Isometry3d shelf = to_planning_frame(request.shelf);
    const Isometry3d place = shelf * transform(slot.face, slot.yaw);

    report(goal, "Carrying the bin");
    scene_.applyCollisionObject(remove_object("shelf_zone"));
    show_shelf(shelf);
    shelf_ = shelf;
    hold_object(SAFE);
    const double height = current_face().translation().z(), final_height = place.translation().z() + slot.lift;
    std::vector<Isometry3d> route;
    for (const auto & via : store_via_points_) {
      route.push_back(tool_at(at_via_point(via, height)));
    }
    const Isometry3d outside = shelf * transform({EXIT_X, slot.exit_y, slot.face.z() + slot.lift}, slot.yaw);
    Isometry3d raised = outside;
    raised.translation().z() = height;
    // As in place(): the second way changes the height in front of the shelf, for the lowest bins
    auto second = route;
    route.push_back(tool_at(at_via_point(store_via_points_.back(), final_height)));
    route.push_back(tool_at(outside));
    second.push_back(tool_at(raised));
    second.push_back(tool_at(outside));
    go_straight_one_of({route, second}, CARRY_SPEED, Watch::LOSS);

    report(goal, "Putting the bin into the shelf");
    hold_object(IN_SHELF);
    // Straight in, then to the side: behind the posts there is more space than between them
    const Isometry3d inside = shelf * transform({slot.face.x(), slot.exit_y, slot.face.z() + slot.lift}, slot.yaw);
    go_straight({tool_at(inside), tool_at(transform({0, 0, slot.lift}) * place)}, CARRY_SPEED, Watch::LOSS);
    go_straight({tool_at(transform({0, 0, RELEASE}) * place)}, TOUCH_SPEED, Watch::LOSS);
    set_suction(false);
    release_object();
    scene_.applyCollisionObject(remove_object("held_bin"));

    report(goal, "Moving back");
    go_straight({tool_at(place * transform({-APPROACH, 0, 0}))}, CARRY_SPEED, Watch::NOTHING);
    emptied_.erase(request.slot);
    show_shelf(shelf);
    keep_away_from_shelf();
    go_to("ready", Watch::NOTHING);
  }

  const Slot & find_slot(const std::string & name) const
  {
    const auto found = slots_.find(name);
    if (found == slots_.end()) {
      throw Failure(ErrorCode::INVALID_GOAL, "Unknown slot '" + name + "'");
    }
    return found->second;
  }

  // From the place in front of a bin, until the cups hold it
  void grip(const Isometry3d & expected, const std::string & if_missing)
  {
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
      throw Failure(ErrorCode::NO_CONTACT, if_missing);
    }
  }

  // A planned way would tilt the bin, and its content would fall out. This route keeps it upright: it passes the via
  // points at the height of the start, changes the height at the first one, and only turns to the left and right.
  std::vector<Isometry3d> route_to(const Isometry3d & goal, double height)
  {
    std::vector<Isometry3d> route;
    for (const auto & via : via_points_) {
      route.push_back(tool_at(at_via_point(via, height)));
      if (height != goal.translation().z()) {
        height = goal.translation().z();
        route.push_back(tool_at(at_via_point(via, height)));
      }
    }
    route.push_back(tool_at(goal));
    return route;
  }

  // Poses

  // If the shelf stands a bit closer than planned, the bin has to stay away from it
  Isometry3d at_via_point(const Vector3d & via, double height) const
  {
    const double limit = shelf_ ? (*shelf_ * Vector3d(EXIT_X, 0, 0)).x() : via.x();
    return transform({std::min(via.x(), limit), via.y(), height}, via.z());
  }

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

  void show_shelf(const Isometry3d & pose)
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
      if (emptied_.count(name) == 0) {
        objects.push_back(make_object("bin_" + name, planning_frame()));
        add_bin(objects.back(), pose * transform(slot.face, slot.yaw), TIGHT);
      }
    }
    if (!scene_.applyCollisionObjects(objects)) {
      throw Failure(ErrorCode::MOTION_FAILED, "The planning scene does not answer");
    }
  }

  moveit_msgs::msg::CollisionObject remove_object(const std::string & id)
  {
    auto object = make_object(id, planning_frame());
    object.operation = moveit_msgs::msg::CollisionObject::REMOVE;
    return object;
  }

  // The place of the bin is relative to the tool. So it does not matter if MoveIt knows an older pose of the arm.
  void hold_object(const Vector3d & margin)
  {
    moveit_msgs::msg::AttachedCollisionObject attached;
    attached.link_name = "cups";
    attached.touch_links = {"cups", "gripper"};
    attached.object = make_object("held_bin", "tcp");
    add_bin(attached.object, tool_at(Isometry3d::Identity()).inverse(), margin);
    if (!scene_.applyAttachedCollisionObject(attached)) {
      throw Failure(ErrorCode::MOTION_FAILED, "The planning scene does not answer");
    }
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
  std::set<std::string> emptied_;
  std::optional<Isometry3d> shelf_;  // the last one
  builtin_interfaces::msg::Time shelf_stamp_;  // of the shelf that is being filled
  // x, y and yaw of the gripped side of the bin: from the shelf to the conveyor, and from the conveyor to the shelf
  std::vector<Vector3d> via_points_, store_via_points_;
  double carry_height_;  // m, of the middle of the bin
  Vector3d first_bins_;  // size of the box around the first bins of all lanes

  rclcpp_action::Server<TakeBin>::SharedPtr take_server_;
  rclcpp_action::Server<PlaceBin>::SharedPtr place_server_;
  rclcpp_action::Server<PickBin>::SharedPtr pick_server_;
  rclcpp_action::Server<StoreBin>::SharedPtr store_server_;
};

int main(int argc, char ** argv) { return arm_control::spin<BinHandling>(argc, argv, "bin_handling"); }
