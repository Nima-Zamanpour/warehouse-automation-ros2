// Tests the program of the conveyor network with a very simple model of the bins: a transfer takes two seconds.

#include <gtest/gtest.h>

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "../src/network.hpp"

using State = Network::State;

namespace
{
const std::vector<Network::Zone> ZONES{
  {"line1", 90, false}, {"line2", 90, false}, {"corner", 180, true}, {"merge", 180, true}, {"scan", 180, false},
  {"to_blue", 180, true}, {"to_green", 180, true}, {"blue", -90, false}, {"green", -90, false}};
const std::vector<std::string> LINKS{
  "in1 > line1 > merge", "in2 > line2 > corner > merge", "merge > scan > to_blue", "to_blue > blue blue",
  "to_blue > to_green > green"};

struct Plant
{
  Network network{ZONES, LINKS, "scan", 5.0};
  double time = 0.0;
  std::map<std::string, bool> blocked, offers;
  std::map<std::string, double> arriving;    // barrier -> when the bin gets there
  std::map<std::string, std::vector<std::string>> waiting{{"in1", {}}, {"in2", {}}};  // colours of the bins
  std::map<std::string, std::vector<std::string>> queue;                              // colours up to the scan zone
  std::vector<std::string> order;                                                     // the inlets, as they merged
  bool jammed = false;

  size_t index(const std::string & zone) const
  {
    return std::find_if(ZONES.begin(), ZONES.end(), [&](const auto & z) { return z.name == zone; }) - ZONES.begin();
  }
  State state(const std::string & zone) const { return network.state(index(zone)); }

  void step()
  {
    time += 0.1;
    for (const auto & zone : ZONES) {
      // Which barrier will see the bin? Only merge and corner are entered from the side.
      const auto motion = network.motion(index(zone.name));
      const std::string stop = "stop_" + zone.name, side = "side_" + zone.name;
      const std::string barrier = motion.across != 0.0 ? side : stop;
      if (state(zone.name) == State::RECEIVING) {
        if (!arriving.count(barrier)) {
          arriving[barrier] = time + 2.0;
        }
        blocked[barrier] = !jammed && time >= arriving[barrier];
      } else {
        arriving.erase(stop);
        arriving.erase(side);
        if (state(zone.name) == State::EMPTY) {
          blocked[stop] = blocked[side] = false;
        }
      }
    }
    for (auto & [inlet, bins] : waiting) {
      offers[inlet] = !bins.empty() && network.is_ready(inlet);
    }
    const auto line1 = state("line1"), line2 = state("line2"), merge = state("merge");
    network.step(time, blocked, offers);
    take("in1", line1, state("line1"));
    take("in2", line2, state("line2"));
    if (merge != State::RECEIVING && state("merge") == State::RECEIVING) {
      order.push_back(state("line1") == State::SENDING ? "in1" : "in2");
    }
    if (network.wants_color()) {
      auto & colors = queue[order[scanned]];
      network.set_color(colors.front());
      colors.erase(colors.begin());
      ++scanned;
    }
  }

  void take(const std::string & inlet, State before, State after)
  {
    if (before == State::RECEIVING && after != State::RECEIVING) {  // it can move on in the same cycle
      queue[inlet].push_back(waiting[inlet].front());
      waiting[inlet].erase(waiting[inlet].begin());
    }
  }

  void run(double seconds)
  {
    for (const double end = time + seconds; time < end;) {
      step();
    }
  }
  size_t scanned = 0;
};
}  // namespace

TEST(Network, SortsByColor)
{
  Plant plant;
  plant.waiting = {{"in1", {"green"}}, {"in2", {"blue"}}};
  plant.run(40);
  EXPECT_EQ(plant.state("blue"), State::OCCUPIED);
  EXPECT_EQ(plant.state("green"), State::OCCUPIED);
  EXPECT_EQ(plant.network.color(plant.index("blue")), "blue");
  EXPECT_EQ(plant.network.color(plant.index("green")), "green");
  EXPECT_EQ(plant.network.fault(), "");
}

TEST(Network, MergeTakesTurns)
{
  Plant plant;
  plant.waiting = {{"in1", {"blue", "blue", "blue"}}, {"in2", {"green", "green", "green"}}};
  for (int i = 0; i < 1200; ++i) {
    plant.step();
    for (const std::string lane : {"blue", "green"}) {  // the arm takes every bin away
      if (plant.state(lane) == State::OCCUPIED) {
        plant.blocked["stop_" + lane] = false;
      }
    }
  }
  const std::vector<std::string> fair{"in1", "in2", "in1", "in2", "in1", "in2"};
  EXPECT_EQ(plant.order, fair);
}

TEST(Network, NeverMovesTwoBinsIntoOneZone)
{
  Plant plant;
  plant.waiting = {{"in1", {"blue", "blue", "blue", "blue"}}, {"in2", {"blue", "green", "green"}}};
  for (int i = 0; i < 1500; ++i) {
    plant.step();
    // Every zone that receives has exactly one source, and all bins are still there
    size_t receiving = 0, sending = 0, bins = plant.waiting["in1"].size() + plant.waiting["in2"].size();
    for (size_t zone = 0; zone < ZONES.size(); ++zone) {
      const auto state = plant.network.state(zone);
      receiving += state == State::RECEIVING;
      sending += state == State::SENDING;
      bins += state == State::OCCUPIED || state == State::SENDING;
    }
    ASSERT_LE(receiving - sending, 2u);  // the two inlets
    ASSERT_EQ(bins, 7u);
  }
  // The blue lane is full, so everything behind it waits
  EXPECT_EQ(plant.state("blue"), State::OCCUPIED);
  EXPECT_EQ(plant.state("to_blue"), State::OCCUPIED);
  EXPECT_FALSE(plant.network.is_ready("in1"));
  EXPECT_EQ(plant.network.fault(), "");
}

TEST(Network, WaitsForTheColor)
{
  Network network(ZONES, LINKS, "scan", 5.0);
  network.step(0.0, {{"stop_scan", true}}, {});
  EXPECT_TRUE(network.wants_color());
  EXPECT_EQ(network.state(5), State::EMPTY);  // to_blue
  network.set_color("green");
  network.step(0.1, {{"stop_scan", true}}, {});
  EXPECT_EQ(network.state(5), State::RECEIVING);
  EXPECT_FALSE(network.wants_color());
}

// As in network.yaml: every lane is only for its colour
const std::vector<Network::Zone> LANES{
  {"scan", 180, false}, {"to_green", 180, true}, {"to_yellow", 180, true}, {"green", -90, false},
  {"yellow", -90, false}};
const std::vector<std::string> LANE_LINKS{
  "in > scan > to_green > green green", "to_green > to_yellow yellow", "to_yellow > yellow"};

TEST(Network, YellowBinsGoToTheYellowLane)
{
  Network network(LANES, LANE_LINKS, "scan", 5.0);
  network.step(0.0, {{"stop_scan", true}}, {});
  network.set_color("yellow");
  network.step(0.1, {{"stop_scan", true}}, {});
  network.step(1.0, {{"stop_to_green", true}}, {});
  EXPECT_EQ(network.state(2), State::RECEIVING);  // to_yellow
  network.step(2.0, {{"stop_to_yellow", true}}, {});
  EXPECT_EQ(network.state(4), State::RECEIVING);  // yellow
  network.step(3.0, {{"stop_yellow", true}}, {});
  EXPECT_EQ(network.state(4), State::OCCUPIED);
  EXPECT_EQ(network.color(4), "yellow");
  EXPECT_EQ(network.fault(), "");
}

TEST(Network, StopsForABinWithoutCubes)
{
  Network network(LANES, LANE_LINKS, "scan", 5.0);
  network.step(0.0, {{"stop_scan", true}}, {});
  network.set_color("none");
  network.step(0.1, {{"stop_scan", true}}, {});
  network.step(1.0, {{"stop_to_green", true}}, {});
  EXPECT_EQ(network.fault(), "There is no lane for the bin without cubes at to_green. Take it away");
  EXPECT_EQ(network.state(2), State::EMPTY);  // to_yellow
}

TEST(Network, StopsForABinOfUnknownColorAfterARestart)
{
  Network network(LANES, LANE_LINKS, "scan", 5.0);
  const std::string fault = "There is no lane for the bin of unknown colour at to_green. Take it away";
  network.step(0.0, {{"stop_to_green", true}}, {});
  EXPECT_EQ(network.fault(), fault);

  // It is still there
  network.reset();
  network.step(1.0, {{"stop_to_green", true}}, {});
  EXPECT_EQ(network.fault(), fault);

  // Now somebody has taken it away
  network.step(2.0, {{"stop_to_green", false}}, {});
  EXPECT_EQ(network.fault(), fault);
  network.reset();
  network.step(3.0, {{"stop_to_green", false}}, {});
  EXPECT_EQ(network.fault(), "");
  EXPECT_EQ(network.state(1), State::EMPTY);  // to_green
}

TEST(Network, StopsWhenABinIsStuck)
{
  Plant plant;
  plant.waiting = {{"in1", {"blue"}}, {"in2", {}}};
  plant.run(3);
  plant.jammed = true;
  plant.run(8);
  EXPECT_EQ(plant.network.fault(), "A bin is stuck between line1 and merge");
  for (size_t zone = 0; zone < ZONES.size(); ++zone) {
    EXPECT_EQ(plant.network.motion(zone).along, 0.0);
    EXPECT_EQ(plant.network.motion(zone).across, 0.0);
  }
  EXPECT_FALSE(plant.network.is_ready("in2"));

  plant.jammed = false;
  plant.network.reset();
  plant.run(20);
  EXPECT_EQ(plant.network.fault(), "");
  EXPECT_EQ(plant.state("blue"), State::OCCUPIED);
}

TEST(Network, DirectionsOfTheModules)
{
  Network network(ZONES, LINKS, "scan", 5.0);
  network.step(0.0, {{"stop_line1", true}}, {});
  // The bin goes north. The merge module points west, so north is on its right.
  EXPECT_EQ(network.motion(3).along, 0.0);
  EXPECT_EQ(network.motion(3).across, -1.0);
  EXPECT_EQ(network.motion(0).along, 1.0);
}

TEST(Network, RejectsUnknownZones)
{
  EXPECT_THROW(Network(ZONES, {"line1 > nowhere"}, "", 5.0), std::invalid_argument);
  EXPECT_THROW(Network(ZONES, LINKS, "nowhere", 5.0), std::invalid_argument);
}
