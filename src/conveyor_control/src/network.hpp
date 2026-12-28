#pragma once

#include <map>
#include <optional>
#include <string>
#include <vector>

// The program of the conveyor network. It knows nothing about ROS, so it can be tested without a simulation.
//
// Every zone has room for one bin. A bin only moves on when the next zone is empty, and that zone is reserved for it
// until it has arrived. So bins never touch, they queue on their own, and a merge works like a crossing with a traffic
// light. In every transfer, the belts of both zones run until the bin interrupts the light barrier of the next zone.
class Network
{
public:
  struct Zone
  {
    std::string name;
    double yaw = 0.0;     // direction of the belt, degrees
    bool module = false;  // can also move bins sideways
  };

  // Speed of a belt, as a share of the full speed: along its direction, and to the left of it
  struct Motion
  {
    double along = 0.0, across = 0.0;
  };

  enum class State { EMPTY, RECEIVING, OCCUPIED, SENDING };

  // links: "a > b > c", or "a > b blue" for bins of one colour. Names that are not zones are inlets: other conveyors that
  // hand over their bins.
  Network(
    const std::vector<Zone> & zones, const std::vector<std::string> & links, const std::string & scan_zone,
    double transfer_timeout);

  // One cycle. blocked: the light barriers by name. offers: the inlets that have a bin and are moving it.
  void step(double time, const std::map<std::string, bool> & blocked, const std::map<std::string, bool> & offers);

  // The bin in the scan zone waits for this
  bool wants_color() const;
  void set_color(const std::string & color);

  // Whether the inlet may move its bin. This ends when the bin has arrived.
  bool is_ready(const std::string & inlet) const;

  // Continue after a fault, when somebody has freed the bin, or taken it away if there was no way for it
  void reset();

  const std::string & fault() const { return fault_; }  // empty: none
  const std::vector<Zone> & zones() const { return zones_; }
  const std::vector<std::string> & inlets() const { return inlets_; }
  std::vector<std::string> barriers() const;
  Motion motion(size_t zone) const;
  State state(size_t zone) const { return places_[zone].state; }
  const std::string & color(size_t zone) const { return places_[zone].color; }

private:
  struct Link
  {
    std::optional<size_t> from;  // none: from an inlet
    std::string inlet;
    size_t to = 0;
    std::string color;    // empty: any
    std::string barrier;  // tells that the bin has arrived
    double yaw = 0.0;     // direction of the bin
    double started = 0.0;
    unsigned served = 0;  // number of the last transfer
  };
  struct Place
  {
    State state = State::EMPTY;
    std::string color;
    std::optional<size_t> transfer;   // the link that is moving a bin into or out of this zone
    std::optional<double> free_since;  // for the end of a lane
  };

  void add_link(const std::string & from, const std::string & to, const std::string & color);
  std::optional<size_t> find(const std::string & zone) const;
  std::optional<size_t> next_link(size_t zone) const;
  bool has_no_way(size_t zone) const;
  void check_ways();
  void finish_transfers(double time, const std::map<std::string, bool> & blocked);
  void clear_ends(double time, const std::map<std::string, bool> & blocked);
  void start_transfers(double time, const std::map<std::string, bool> & offers);

  std::vector<Zone> zones_;
  std::vector<Place> places_;
  std::vector<Link> links_;
  std::vector<std::string> inlets_;
  std::map<std::string, bool> blocked_;  // the light barriers in the last cycle
  std::string scan_zone_, fault_;
  double timeout_;
  unsigned transfers_ = 0;
  bool started_ = false;
};
