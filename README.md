# Mobile manipulation cell

A small production line in simulation: a mobile robot brings a shelf with Euro bins, and an arm takes the bins out.
Built with ROS 2 Jazzy, MoveIt 2 and MuJoCo. It runs in Docker and needs no GPU.

![The robot brings a shelf, and the arm puts a bin from it on the table](docs/demo.gif)

[The same as a video](docs/demo.mp4). The number on the right is the playback speed.

**Status: in progress.** Working today:

- The mobile robot (Evorobot) finds a shelf with its lidar, drives below it, lifts it and brings it to the arm. It uses
  SLAM and Nav2.
- A UR10e with a vacuum gripper takes any of the six bins out of a delivered shelf and puts it on a table.
- In one full run for each of the six bins, all landed within 1 cm of the target.
- It notices a missing bin and a bin that falls off, and reports them as error codes.

The mobile robot and its software come from [isaacimi](https://github.com/Nima-Zamanpour/isaacimi). A demo script runs
the steps one after the other. The behavior tree that will replace it is not written yet.

## Run it

On Windows, use a terminal inside WSL.

```bash
./cell.sh build              # once: Docker images and ROS packages
./cell.sh cell               # opens the whole cell; add rviz:=true for RViz
./cell.sh demo               # in a second terminal: brings the shelf and puts one bin on the table

./cell.sh station            # only the arm with a delivered shelf: starts faster, for work on the arm
./cell.sh take middle_left   # in a second terminal

./cell.sh behavior           # in a second terminal: runs the behavior tree, still a placeholder
./cell.sh compile            # builds only the ROS packages, after a change
./cell.sh test               # the system test
```

`demo` brings a shelf from its first place, so start `cell` again before you run it again. It takes the name of a slot,
such as `./cell.sh demo top_right`. The slots are `bottom_`, `middle_` and `top_`, each with `left` and `right`, seen from
the arm.

## How it works

| Package | Content |
|---|---|
| `isaacimi/` | The simulator: MuJoCo, USD scenes, robots with ROS 2 plugins. Its branch `fixed-arms` adds arms from URDF files and suction cups |
| `src/cell_description` | The arm as URDF, the scenes `cell.yaml` (everything) and `station.yaml` (only the arm), and the keep-out map |
| `src/cell_interfaces` | The actions `TakeBin` and `PlaceBin` |
| `src/cell_behavior` | C++ program that runs a behavior tree (BehaviorTree.CPP 4). The tree is still a placeholder |
| `src/bin_handling` | C++ node that offers the two actions, configuration of MoveIt and `ros2_control`, system test |

The simulator, the controllers and MoveIt all read the same URDF file.

The robot and the arm share the frame `map`. A fixed transform says where the arm stands in it. After the robot has put
the shelf down, its lidar measures where the shelf really is, and the arm uses this pose. The shelf may therefore be a
few centimetres away from its goal. The measured pose itself can be wrong by up to 2 cm. While the arm moves freely, it
keeps 5 cm away from the shelf.

`take_bin` moves in front of the bin, then slowly forwards until the cups touch it. It lifts the bin above its
neighbour, turns it straight and pulls it out. This is needed because some bins stand a few degrees turned, with one
corner behind a leg of the shelf. `place_bin` carries the bin along a fixed route and puts it down.

MoveIt plans freely only while the arm is empty. With a bin, a free plan would tip it over, so the route turns only to
the left and right. MoveIt checks every step of it for collisions.

Both actions report the same errors: `INVALID_GOAL`, `NO_PATH`, `MOTION_FAILED`, `NO_CONTACT` and `BIN_LOST`.

The suction is a real force in the simulation, not a fixed connection. A bin that is too heavy or gets stuck falls off.

## Interfaces for the behavior tree

| What | Name | Type |
|---|---|---|
| Take a bin out of the shelf | `/take_bin` | action `cell_interfaces/TakeBin` |
| Put the bin down | `/place_bin` | action `cell_interfaces/PlaceBin` |
| Move a shelf | `/evorobot/shelf_transport/job` | topic `geometry_msgs/PoseArray`: the shelf, points on the way, the goal |
| State of the shelf transport | `/evorobot/shelf_transport/status` | topic `std_msgs/String`, latched. A job ends with `done` or `failed: ...` |

- The status is latched, so a new subscriber first gets the last message of the previous job.
- The transport ignores a job while it is busy, and reports this only in its log.
- The arm rejects a goal while it is busy. After `BIN_LOST`, its gripper is empty. After `NO_PATH` in `place_bin`,
  it still holds the bin.
- `station` has no mobile robot, so only the two actions work there. `cell` has everything.
- The pose of the delivered shelf comes on `/evorobot/shelf_transport/shelf`, shortly before `done`. Its x axis may point
  to the arm. `take_bin` needs it to point away: turn it by 180 degrees in this case, as `scripts/demo.py` does.

## Limits

- There is no camera. The places of the bins in the shelf are measured values in
  [station.yaml](src/bin_handling/config/station.yaml). The arm corrects only the distance, by touch.
- The arm always sees the same side of the shelf, because the robot starts on the right of it. The other side has not been
  measured.
- The gripper only reports that it holds something, not what. If the bins stand more than about 1 cm higher or lower than
  configured, the cups can grab the shelf instead.
- The bins are empty, and in the simulation they are closed boxes.
- The arm has not been tested on real hardware.

## Next steps

1. Behavior tree (BehaviorTree.CPP) that connects the shelf transport with the arm
2. Second station: a small arm sorts coloured cubes from the bins
3. Conveyor belt with light barriers and a PLC
4. Success rate and cycle time over many runs, with planned failures

## License

MIT. The meshes of the UR10e are not part of this repository, they come with the ROS package `ur_description`.
