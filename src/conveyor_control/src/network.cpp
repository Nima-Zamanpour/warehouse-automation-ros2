#include "network.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace
{
constexpr double PICKED_UP_AFTER = 1.0;  // s without a bin at the end of a lane

double radians(double degrees) { return degrees * M_PI / 180.0; }

bool is_blocked(const std::map<std::string, bool> & blocked, const std::string & barrier)
{
  const auto found = blocked.find(barrier);
  return found != blocked.end() && found->second;
}
}  // namespace

Network::Network(
  const std::vector<Zone> & zones, const std::vector<std::string> & links, const std::string & scan_zone,
  double transfer_timeout)
: zones_(zones), places_(zones.size()), scan_zone_(scan_zone), timeout_(transfer_timeout)
{
  for (const auto & chain : links) {
    std::vector<std::string> names;
    std::string color, part;
    for (std::stringstream parts(chain); std::getline(parts, part, '>');) {
      std::stringstream words(part);
      std::string name;
      color.clear();
      words >> name >> color;
      names.push_back(name);
    }
    if (names.size() < 2) {
      throw std::invalid_argument("A link needs two zones: " + chain);
    }
    for (size_t i = 1; i < names.size(); ++i) {
      add_link(names[i - 1], names[i], i + 1 == names.size() ? color : "");
    }
  }
  if (!scan_zone_.empty() && !find(scan_zone_)) {
    throw std::invalid_argument("Unknown scan zone " + scan_zone_);
  }
}

void Network::add_link(const std::string & from, const std::string & to, const std::string & color)
{
  const auto target = find(to);
  if (!target) {
    throw std::invalid_argument("Unknown zone " + to);
  }
  Link link;
  link.from = find(from);
  link.to = *target;
  link.color = color;
  if (!link.from) {
    link.inlet = from;
    inlets_.push_back(from);
  }
  // A module takes a bin over in the direction in which it comes. All other belts have only one direction.
  const Zone & zone = zones_[link.to];
  link.yaw = zone.module && link.from ? zones_[*link.from].yaw : zone.yaw;
  const bool sideways = std::abs(std::sin(radians(link.yaw - zone.yaw))) > 0.5;
  link.barrier = (sideways ? "side_" : "stop_") + zone.name;
  links_.push_back(link);
}

std::optional<size_t> Network::find(const std::string & zone) const
{
  for (size_t i = 0; i < zones_.size(); ++i) {
    if (zones_[i].name == zone) {
      return i;
    }
  }
  return std::nullopt;
}

std::vector<std::string> Network::barriers() const
{
  std::vector<std::string> names;
  for (const auto & link : links_) {
    if (std::find(names.begin(), names.end(), link.barrier) == names.end()) {
      names.push_back(link.barrier);
    }
  }
  return names;
}

void Network::step(
  double time, const std::map<std::string, bool> & blocked, const std::map<std::string, bool> & offers)
{
  blocked_ = blocked;
  if (!started_) {
    // Bins that already stand in front of a light barrier when the program starts
    started_ = true;
    for (const auto & link : links_) {
      if (is_blocked(blocked, link.barrier)) {
        places_[link.to].state = State::OCCUPIED;
      }
    }
  }
  if (!fault_.empty()) {
    return;
  }
  finish_transfers(time, blocked);
  clear_ends(time, blocked);
  if (fault_.empty()) {
    check_ways();
  }
  if (fault_.empty()) {
    start_transfers(time, offers);
  }
}

void Network::finish_transfers(double time, const std::map<std::string, bool> & blocked)
{
  for (size_t i = 0; i < links_.size(); ++i) {
    Link & link = links_[i];
    Place & target = places_[link.to];
    if (target.state != State::RECEIVING || target.transfer != i) {
      continue;
    }
    if (is_blocked(blocked, link.barrier)) {
      target.state = State::OCCUPIED;
      target.transfer.reset();
      target.free_since.reset();
      if (link.from) {
        target.color = places_[*link.from].color;
        places_[*link.from] = Place();
      }
    } else if (time - link.started > timeout_) {
      fault_ = "A bin is stuck between " + (link.from ? zones_[*link.from].name : link.inlet) + " and " +
        zones_[link.to].name;
    }
  }
}

// At the end of a lane, an arm takes the bins away
void Network::clear_ends(double time, const std::map<std::string, bool> & blocked)
{
  for (size_t i = 0; i < zones_.size(); ++i) {
    Place & place = places_[i];
    const bool is_end =
      std::none_of(links_.begin(), links_.end(), [i](const Link & link) { return link.from == i; });
    if (!is_end || place.state != State::OCCUPIED) {
      continue;
    }
    if (is_blocked(blocked, "stop_" + zones_[i].name)) {
      place.free_since.reset();
    } else if (!place.free_since) {
      place.free_since = time;
    } else if (time - *place.free_since >= PICKED_UP_AFTER) {
      place = Place();
    }
  }
}

std::optional<size_t> Network::next_link(size_t zone) const
{
  if (zones_[zone].name == scan_zone_ && places_[zone].color.empty()) {
    return std::nullopt;
  }
  for (size_t i = 0; i < links_.size(); ++i) {
    if (links_[i].from == zone && (links_[i].color.empty() || links_[i].color == places_[zone].color)) {
      return i;
    }
  }
  return std::nullopt;
}

// A bin waits here, and no link is for its colour. In the scan zone, a bin without a colour only waits for the camera.
bool Network::has_no_way(size_t zone) const
{
  const Place & place = places_[zone];
  const bool is_end =
    std::none_of(links_.begin(), links_.end(), [zone](const Link & link) { return link.from == zone; });
  const bool is_scanned = zones_[zone].name != scan_zone_ || !place.color.empty();
  return place.state == State::OCCUPIED && !is_end && is_scanned && !next_link(zone);
}

void Network::check_ways()
{
  for (size_t zone = 0; zone < zones_.size(); ++zone) {
    if (has_no_way(zone)) {
      const auto & color = places_[zone].color;
      const std::string bin =
        color.empty() ? "bin of unknown colour" : color == "none" ? "bin without cubes" : "bin with " + color;
      fault_ = "There is no lane for the " + bin + " at " + zones_[zone].name + ". Take it away";
      return;
    }
  }
}

void Network::start_transfers(double time, const std::map<std::string, bool> & offers)
{
  for (size_t zone = 0; zone < zones_.size(); ++zone) {
    if (places_[zone].state != State::EMPTY) {
      continue;
    }
    // Several bins can wait for the same zone. The side that was served last has to wait.
    std::optional<size_t> best;
    for (size_t i = 0; i < links_.size(); ++i) {
      const Link & link = links_[i];
      if (link.to != zone) {
        continue;
      }
      const bool waits = link.from ? places_[*link.from].state == State::OCCUPIED && next_link(*link.from) == i
                                   : is_blocked(offers, link.inlet);
      if (waits && (!best || link.served < links_[*best].served)) {
        best = i;
      }
    }
    if (best) {
      Link & link = links_[*best];
      link.started = time;
      link.served = ++transfers_;
      places_[zone].state = State::RECEIVING;
      places_[zone].transfer = best;
      if (link.from) {
        places_[*link.from].state = State::SENDING;
        places_[*link.from].transfer = best;
      }
    }
  }
}

bool Network::wants_color() const
{
  const auto zone = find(scan_zone_);
  return zone && places_[*zone].state == State::OCCUPIED && places_[*zone].color.empty();
}

void Network::set_color(const std::string & color)
{
  if (wants_color()) {
    places_[*find(scan_zone_)].color = color;
  }
}

bool Network::is_ready(const std::string & inlet) const
{
  if (!fault_.empty()) {
    return false;
  }
  for (size_t i = 0; i < links_.size(); ++i) {
    if (!links_[i].from && links_[i].inlet == inlet) {
      const Place & place = places_[links_[i].to];
      return place.state == State::EMPTY || (place.state == State::RECEIVING && place.transfer == i);
    }
  }
  return false;
}

void Network::reset()
{
  if (fault_.empty()) {
    return;
  }
  fault_.clear();
  for (size_t zone = 0; zone < zones_.size(); ++zone) {
    const bool is_there = std::any_of(links_.begin(), links_.end(), [&](const Link & link) {
      return link.to == zone && is_blocked(blocked_, link.barrier);
    });
    if (has_no_way(zone) && !is_there) {
      places_[zone] = Place();
    }
  }
  for (auto & link : links_) {
    link.started = std::numeric_limits<double>::infinity();  // no time limit for this one
  }
}

Network::Motion Network::motion(size_t zone) const
{
  const Place & place = places_[zone];
  if (!fault_.empty() || (place.state != State::RECEIVING && place.state != State::SENDING)) {
    return {};
  }
  const double turn = radians(links_[*place.transfer].yaw - zones_[zone].yaw);
  return {std::round(std::cos(turn)), std::round(std::sin(turn))};
}
