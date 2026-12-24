# Mobile manipulation cell

A small production line in simulation. A mobile robot brings a shelf with six Euro bins. An arm puts the bins on a
conveyor. A second arm looks into each bin with a camera and sorts the coloured cubes into boxes. A behavior tree
connects all of it. Built with ROS 2 Jazzy, MoveIt 2, Nav2, BehaviorTree.CPP and MuJoCo. It runs in Docker and needs no
GPU.

![The robot brings a shelf, one arm puts a bin on the conveyor, and the other one sorts the cubes](docs/demo.gif)

[The same as a video](docs/demo.mp4). The number on the right is the playback speed.

## Run it

On Windows, use a terminal inside WSL.

```bash
./cell.sh build                        # once: Docker images and ROS packages
./cell.sh cell                         # opens the whole cell; seed:=2 for other cubes, rviz:=true for RViz
./cell.sh behavior                     # in a second terminal: brings the shelf and empties all six bins

./cell.sh station                      # without the mobile robot, the shelf is already there: starts faster
./cell.sh behavior tree:=Station       # in a second terminal

./cell.sh compile                      # builds only the ROS packages, after a change
./cell.sh test                         # all tests
```

`slots:="top_left;middle_right"` empties only some of the bins. The slots are `bottom_`, `middle_` and `top_`, each with
`left` and `right`, seen from the arm. The tree starts from a fresh cell, so start `cell` or `station` again before you
run it a second time.

## The behavior tree

The tree is in [cell.xml](src/cell_behavior/trees/cell.xml). In short:

```text
BringShelf
for each slot:
    TakeBin -> PlaceBin -> RunConveyor until "sorting"
    repeat: FindCube -> SortCube     until the camera sees no cube
    RunConveyor until "exit"
```

Each node calls one ROS action and returns `RUNNING` until the result is there, so a tick never waits. Only `BringShelf`
works with topics. Every node writes an error code to the blackboard, and the tree decides what it means:

| Error | What the tree does |
|---|---|
| `NO_CONTACT` from `TakeBin` | The slot is empty. Go on with the next one |
| `NO_PATH` from `TakeBin` | The bin is still in its slot, and the planner is random. Try once more |
| `NO_CUBE` from `FindCube` | The bin is empty. This is how the loop ends |
| Any other error with a cube | Look again, up to three times |
| Any other error with a bin | Stop. Somebody has to look at it |

## Tested

- The whole cell with all six bins: the 14 cubes ended in the right boxes. The video shows this run.
- The small scene without the mobile robot, three times with different cubes: all 18 bins and 46 cubes were right.
- Errors: an empty slot, a bin that falls off, a wrong pose of the shelf, and a place where the bin would hit the
  conveyor.
- Reach of the arm for every slot, if the shelf stands up to 2 cm and 1 degree away from its goal. This was only
  calculated.

These are single runs, not a success rate.

The system tests compare the result with the true positions in the simulation. The cell itself does not know these.

## Packages

| Package | Content |
|---|---|
| `isaacimi/` | The simulator: MuJoCo, USD scenes, robots with ROS 2 plugins, and the mobile robot with SLAM and Nav2. Its branch `fixed-arms` adds arms, suction cups, conveyor belts, light barriers and a depth camera |
| `src/cell_description` | URDF files of both arms and the conveyor, the scenes, and the keep-out map |
| `src/cell_interfaces` | The five actions and their error codes |
| `src/cell_behavior` | C++: the nodes of the tree, and the program that runs it |
| `src/arm_control` | C++ library for an arm with a suction gripper: motions with MoveIt, action servers, stop on contact or loss |
| `src/bin_handling` | C++: `take_bin` and `place_bin` for the UR10e |
| `src/conveyor_control` | C++: `run_conveyor`, with light barriers |
| `src/cube_sorting` | Python: `find_cube` with OpenCV. C++: `sort_cube` for the UR5e |
| `src/cell_bringup` | Launch files and system tests |

The simulator, the controllers and MoveIt all read the same URDF files.

## How it works

**Shelf.** The mobile robot (Evorobot) finds the shelf with its lidar, drives below it, lifts it and brings it to the
arm. After it has put the shelf down, the lidar measures where the shelf really is, and the arm uses this pose. The shelf
may therefore be up to 2 cm away from its goal. The measured pose itself can be wrong by up to 2 cm.

**Bins.** `take_bin` moves in front of the bin, then slowly forwards until the cups touch it. It lifts the bin above its
neighbour, turns it straight and pulls it out. This is needed because some bins stand a few degrees turned, with one
corner behind a leg of the shelf. With a bin, a free plan would tip it over, so the arm carries it along a fixed route and
turns it only to the left and right. MoveIt checks every step for collisions.

**Conveyor.** Two belts in a row. A bin stops at the sorting place when it blocks the first light barrier. The second
light barrier says that it has left. The third one is at the end and reports that the conveyor is full. The node works
like a PLC: every 20 ms it reads the light barriers and sets the speed of the belts.

**Cubes.** Their places, angles and colours are random. The camera above the sorting place gives a colour and a depth
picture. `find_cube` first keeps the pixels of one colour at the height of the top sides. Then it looks for the best place
of a 5 cm square, so cubes that touch each other are not mistaken for one. The arm moves down until its cup touches the
cube. After each cube the camera looks again, because the others may have moved.

**Two planners.** The UR10e works close to the shelf and plans around it with RRTConnect. This planner is random, so the
shortest of four plans is used. There is nothing between the bin and the boxes, so the UR5e uses PTP motions of the Pilz
planner, which are always the same.

The suction is a real force in the simulation, not a fixed connection. A bin that is too heavy or gets stuck falls off.

## Limits

- The places of the bins in the shelf are measured values in [station.yaml](src/bin_handling/config/station.yaml). The arm
  corrects only the distance, by touch.
- The arm always sees the same side of the shelf, because the robot starts on the right of it. The other side has not been
  measured.
- The gripper only reports that it holds something, not what.
- `sort_cube` counts the cubes in each box to find the next free place. It starts again at zero when the node restarts.
- The mobile robot cannot cancel a job. If the tree stops, the robot finishes its way.
- The conveyor is controlled by a ROS node, not by a real PLC.
- Nothing has been tested on real hardware.

## Next steps

1. Success rate and cycle time over many runs, with planned failures
2. A PLC program for the conveyor instead of the ROS node
3. Work at the same time: the next bin can already come while the cubes are sorted
4. Empty bins go back into the shelf

## License

MIT. The meshes of the arms are not part of this repository, they come with the ROS package `ur_description`.
