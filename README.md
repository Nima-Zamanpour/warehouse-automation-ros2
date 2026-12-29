# Warehouse with mobile robots, arms and conveyors

[![CI](https://github.com/Nima-Zamanpour/warehouse-automation-ros2/actions/workflows/ci.yml/badge.svg)](https://github.com/Nima-Zamanpour/warehouse-automation-ros2/actions/workflows/ci.yml)

A small automated warehouse in simulation. Two mobile robots bring shelves with Euro bins to two sorting lines. In each
line, an arm puts the bins on a conveyor, and a second arm looks into them with a camera and takes out the cubes with the
wrong colour. The conveyors of both lines merge into one. A camera reads the colour of each bin, and a separator sends it
into one of three lanes. At the end of the lanes, another arm puts the bins into empty shelves, and the mobile robots bring
these to the other side of the warehouse.

Built with ROS 2 Jazzy, MoveIt 2, Nav2, BehaviorTree.CPP, OpenCV and MuJoCo. It runs in Docker and needs no GPU.

![The mobile robots, two arms that sort one bin together, the conveyor network and the storing arm at work](docs/demo.gif)

[The same as a video](docs/demo.mp4). There, the number on the right is the playback speed. The GIF is 1.7 times faster.
Line 1 has a second sorting arm here (`two_arms:=true`).

## Related project

Robots that change light bulbs in a dark garden and assemble parts on a wall:
[mobile-manipulation-mujoco](https://github.com/Nima-Zamanpour/mobile-manipulation-mujoco)

## Run it

On Windows, use a terminal inside WSL. The simulation is a submodule, so clone with `--recursive`:

```bash
git clone --recursive https://github.com/Nima-Zamanpour/warehouse-automation-ros2.git
cd warehouse-automation-ros2
```

Then build and start it:

```bash
./cell.sh build                        # once: Docker images and ROS packages
./cell.sh factory                      # opens the whole warehouse; seed:=2 for other cubes, headless:=true, speed:=2
./cell.sh work                         # in a second terminal: starts both lines and the storing arm
```

There are smaller scenes for the single parts. They start faster:

| Scene | What it shows | Start the work with |
|---|---|---|
| `./cell.sh cell` | One mobile robot and one line | `./cell.sh behavior` |
| `./cell.sh station` | Only the line, the shelf is already there | `./cell.sh behavior tree:=Station` |
| `./cell.sh storing` | Only the storing arm, with six bins in the lanes | `./cell.sh behavior tree:=StoringStation line:=storing` |

`./cell.sh compile` builds only the ROS packages after a change, and `./cell.sh test` runs all tests. Start a scene again
before you run its work a second time.

## The way of a bin

```text
 stock shelf --AMR--> line 1: bin arm -> camera + sorting arm --+
                                                                 merge -> colour camera -> separator -> 3 lanes
 stock shelf --AMR--> line 2: bin arm -> camera + sorting arm --+                                         |
                                                                                                         v
                       other side of the warehouse <--AMR-- shelf <--------------------------------- storing arm
```

## The behavior trees

Each line and the storing arm run their own tree from [cell.xml](src/cell_behavior/trees/cell.xml). They do not talk to
each other. They only order transports from the same fleet control. In short:

```text
Line                                               Store
MoveShelf stock -> line                            for each place on the other side:
for each slot:                                         WaitForShelf, FindShelf
    TakeBin -> PlaceBin                                repeat: FindBin -> PickBin -> ChooseSlot -> StoreBin
    RunConveyor until "sorting"                            until the shelf is full, or no bin comes any more
    repeat: FindCube -> SortCube                       MoveShelf storing -> other side
        until the bin has only one colour
    RunConveyor until "exit"
MoveShelf line -> storing
```

Most nodes call one ROS action and return `RUNNING` until the result is there, so a tick never waits. Every node writes an
error code to the blackboard, and the tree decides what it means:

| Error | What the tree does |
|---|---|
| `NO_CONTACT` from `TakeBin` | The slot is empty. Go on with the next one |
| `NO_PATH` from `TakeBin` | The bin is still in its slot, and the planner is random. Try once more |
| `NO_CUBE` from `FindCube` | The bin is empty, or has only one colour. This is how the loop ends |
| `FULL` from `ChooseSlot`, `NO_BIN` from `FindBin` | The shelf is full, or no more bins come. Send the shelf away |
| Any other error with a cube | Look again, up to three times |
| Any other error with a bin | Stop. Somebody has to look at it |

## Tested

- The whole warehouse with 12 bins and 33 cubes, about 24 minutes of simulated time in 15 minutes on a laptop. All bins
  ended in two full shelves, each bin with cubes of one colour, and the 13 other cubes in the right boxes. The robots drove
  six orders.
- The same with two sorting arms on line 1 and 80 cubes, about 24 minutes of simulated time in 20 minutes. Again, all 12
  bins had cubes of one colour, and the 28 other cubes were in the right boxes. The two arms stayed at least 18 cm apart.
  The video shows this run.
- The storing arm alone, five times with different cubes and places of the shelf: all 30 bins were stored, and the shelf
  moved less than 1 cm.
- The mobile robots alone with four orders, three times. The conveyor network with four different mixes of bins, and one
  line with its mobile robot.
- One line without a mobile robot, 20 times with different cubes and two bins each: all 20 runs were right, with 40 bins
  and 116 cubes. In each run, the arm also looked into a slot that was already empty, and the tree went on.
- Errors: an empty slot, a bin that falls off, a wrong pose of the shelf, and a place where the bin would hit the
  conveyor.

Only the 20 runs of one line say something about the success rate. The others are one to five runs each. Long runs were
worth it, they showed three faults. The corrections of the SLAM map took longer and longer, until Nav2 gave up. The
storing arm still saw the bins of the first shelf when the second one was there. And Nav2 looks only every three seconds
of real time which points of the road a robot has passed. When the simulation ran at twice the normal speed, the robots
turned around for points that they had already left behind.

GitHub builds everything from zero after each push, and runs the unit tests, the conveyor network, one arm, one line
and the two sorting arms. The scenes with mobile robots are only tested locally, with `./cell.sh test`.

The system tests compare the result with the true positions in the simulation. The cell itself does not know these.

## Packages

| Package | Content |
|---|---|
| `isaacimi/` | The simulator: MuJoCo, USD scenes, robots with ROS 2 plugins, and the mobile robot with SLAM and Nav2. Its branch `faster-simulation` adds arms, suction cups, conveyor belts, light barriers and a depth camera |
| `src/cell_description` | URDF files of the arms and conveyors, the scenes and the programs that write them, the textures, and the keep-out maps |
| `src/cell_interfaces` | The actions, messages and error codes |
| `src/fleet_control` | Python: scheduler, road zones, and `move_shelf` for each mobile robot |
| `src/cell_behavior` | C++: the nodes of the tree, and the program that runs it |
| `src/arm_control` | C++ library for an arm with a suction gripper: motions with MoveIt, action servers, stop on contact or loss |
| `src/bin_handling` | C++: `take_bin`, `place_bin`, `pick_bin` and `store_bin` for the UR10e. Python: `find_bin` and `find_shelf` with the cameras above |
| `src/conveyor_control` | C++: `run_conveyor` for a line, and the control of the conveyor network |
| `src/cube_sorting` | Python: `find_cube` and the colour of a bin with OpenCV. C++: `sort_cube` for the UR5e |
| `src/cell_bringup` | Launch files and system tests |

The simulator, the controllers and MoveIt all read the same URDF files.

## How it works

**Traffic of the mobile robots.** Their road is a ring with one direction, divided into zones. Only one robot may be in a
zone, like trains on a track. A robot reserves the next zone before it enters, and waits at the end of its own zone until
it is free. As there are more zones than robots, they cannot block each other for ever. In addition, Nav2 sees the other
robot with the lidar. SLAM does not get to see it, because it would draw the robot into the map as a wall. The scheduler
gives the oldest order that can start to the closest free robot. An order starts only when its shelf is there and its
goal is free.

A robot that fails gets no more orders. If it was still on its way to the shelf, another robot does its order. It still
blocks its zone, so a person has to take the shelf off it and bring it to its home. After that,
`ros2 service call /amr1/return_to_service std_srvs/srv/Trigger` puts it back into service.

**Conveyor network.** 31 belts, each with a light barrier and room for one bin. A bin only moves on when the next belt is
empty and reserved for it. So bins never touch, and they queue on their own. The merge works like a crossing with a
traffic light: if bins wait on both sides, the sides take turns, and a lamp on each side shows green or red. If a bin
does not arrive in time, the network stops and reports where it is stuck. It also stops for a bin without cubes, or of
unknown colour, before that gets into a lane. Take the bin away and call the service `network/reset`. The rules are in a
C++ class without ROS, which has its own tests.

**One colour for each bin.** The bins start with mixed cubes. The camera counts them, and the arm takes out all colours
except the most frequent one. The cubes in the boxes are not used to fill up other bins.

**Two sorting arms.** With `two_arms:=true`, line 1 has a second arm on the other side of the belt, and each of its bins has
ten cubes, seven of them in one colour. The second arm is the same as the first one, turned by 180 degrees, so both have
the same settings. `sorting_team` gives each cube to a free arm. Only one arm may be above the bin: the next one starts
when the first one is above its own box. If an arm cannot move away from the bin, only this arm may try again.

**Speed.** The physics is C++ (MuJoCo) and needs only a small part of the time. With about 70 programs on one computer, the
messages cost more. So [setup.sh](docker/setup.sh) sends each message only to those who listen, the clock ticks every 20 ms
(`clock_dt` in the scenes), and a second process sends the frequent messages of the simulation.

**Storing.** A bin has less than 1 cm of space on each side in the lowest level. So a camera above the shelf measures
where its frame really is, to about 1 mm. The arm pushes the bin in straight, between the front posts, then moves it to
the side and puts it down. A bin only counts as arrived when two pictures in a row show it at the same place. Every
colour has its own level as long as there is space.

**Shelf.** The mobile robot (Evorobot) finds the shelf with its lidar, drives below it, lifts it and brings it to the
arm. After it has put the shelf down, the lidar measures where the shelf really is, and the arm uses this pose. The shelf
may therefore be up to 2 cm away from its goal. The measured pose itself can be wrong by up to 2 cm.

**Bins.** `take_bin` moves in front of the bin, then slowly forwards until the cups touch it. It lifts the bin above its
neighbour, turns it straight and pulls it out. This is needed because some bins stand a few degrees turned, with one
corner behind a leg of the shelf. With a bin, a free plan would tip it over, so the arm carries it along a fixed route and
turns it only to the left and right. MoveIt checks every step for collisions.

**Conveyor of a line.** Two belts in a row in the small scenes, one in the warehouse. A bin stops at the sorting place
when it blocks the first light barrier. The second light barrier says that it has left. The third one is at the end and
reports that the conveyor is full. The node works like a PLC: every 20 ms it reads the light barriers and sets the speed
of the belts.

**Cubes.** Their places, angles and colours are random. The camera above the sorting place gives a colour and a depth
picture. `find_cube` first keeps the pixels of one colour at the height of the top sides. Then it looks for the best place
of a 5 cm square, so cubes that touch each other are not mistaken for one. The arm moves down until its cup touches the
cube. After each cube the camera looks again, because the others may have moved.

**Two planners.** The UR10e works close to the shelf and plans around it with RRTConnect. This planner is random, so the
shortest of four plans is used. There is nothing between the bin and the boxes, so the UR5e uses PTP motions of the Pilz
planner, which are always the same.

**Textures.** All images are drawn by a program, [make_textures.py](src/cell_description/scripts/make_textures.py), and
[textures.yaml](src/cell_description/textures/textures.yaml) says which material gets which one. They change only the
pictures: the physics is exactly the same with and without them, and so are the distances that the lidar and the depth
cameras measure.

The suction is a real force in the simulation, not a fixed connection. A bin that is too heavy or gets stuck falls off.

## Limits

- The places of the bins in the shelf are measured values in [station.yaml](src/bin_handling/config/station.yaml). The arm
  corrects only the distance, by touch.
- The arm always sees the same side of the shelf, because the robot starts on the right of it. The other side has not been
  measured.
- The gripper only reports that it holds something, not what.
- The cup of the sorting arm sometimes touches the rim of a bin. The arm then stops, and the tree tries again.
- `sort_cube` counts the cubes in each box to find the next free place. It starts again at zero when the node restarts.
- The mobile robot cannot cancel a job. If the tree stops, the robot finishes its way.
- The conveyors are controlled by ROS nodes, not by a real PLC.
- The first shelf at the storing arm has to be empty. Full lanes stop the lines until it takes bins away.
- Two mobile robots and two lines were tested. More of them need new places in
  [warehouse.yaml](src/fleet_control/config/warehouse.yaml) and [network.yaml](src/conveyor_control/config/network.yaml).
- Nothing has been tested on real hardware.

## Next steps

1. Success rate and cycle time over many runs, with planned failures
2. A PLC program for the conveyors instead of the ROS nodes
3. Work at the same time in a line: the next bin can already come while the cubes are sorted
4. Fill up the bins with the cubes from the boxes

## Use of AI

I built this project with the help of an AI coding assistant.

## License

MIT. The meshes of the arms are not part of this repository, they come with the ROS package `ur_description`.
