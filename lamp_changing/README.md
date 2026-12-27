# Changing a light bulb at night, in the wind

**Status: step 3 of 5. The robot maps an unknown garden, parks at each lamp and changes its bulb, all in one simulation. The
cameras are still a stand-in.**

A mobile robot with two arms finds a hanging lamp in the dark with its 3D lidar, drives there and turns on its flashlights.
One arm holds the swinging lamp, the other one unscrews the old bulb and screws in a new one.

![What it should look like](concept.png)

## The robot

| Part | Product |
|---|---|
| Platform | Clearpath Husky A200 |
| Arms | 2 x Universal Robots UR5e |
| Grippers | 2 x Robotiq 2F-85 |
| Lidar | Ouster OS1, 45 degrees field of view |
| Gripper cameras | Intel RealSense D435, drawn as a box of the real size |

The models of the platform, arms, grippers and lidar are the official or widely used ones, see [models](models/README.md).
The mount that lifts the arms by 40 cm, the mast and the lights are my own design.

## Step 1: hold and screw

The left arm watches the lamp swing in the wind, predicts where it will be, follows it and closes the gripper around its
neck. It brings the lamp to rest and holds it. The right arm screws the bulb in or out, as far as its wrist can turn, lets
go, turns back and grips again. Then the right arm goes away, and the left one lets the lamp go where the wind holds it.

48 jobs with numbers that were not used before, robot 0.5 to 0.7 m in front of the lamp, wind up to 5 m/s plus gusts:

| | screw in | screw out |
|---|---|---|
| Job done | 23 of 24 | 24 of 24 |
| Said "done" but was not | 0 | 0 |
| Dropped bulbs | 0 | 0 |
| Touched something it should not | 0 | 0 |
| Hardest squeeze of the glass | 59 N | 64 N |
| Time | 84 s | 79 s |

- **The one that failed:** no free way below the lamp from there. In the whole job, the robot then parks somewhere else.
- **An earlier version** did 91 of 96 other jobs, with two hard hits (up to 450 N). What changed: the left gripper reaches 8 mm
  further around the round neck and lets go again if only its tips hold it, which its width tells. And while it follows the
  lamp, the arm checks every 20 ms that it stays away from the other arm.

How it works:

- **Predicting the swing:** a Kalman filter with the motion of a pendulum. Pictures arrive 60 ms late, so the arm aims at
  where the lamp is going to be.
- **Free ways:** two search trees grow towards each other (RRT-Connect). The way has to be free wherever the lamp swings to,
  and with open and with closed fingers.
- **Screwing:** the arm pushes with 5 N and gives in sideways, as the force mode of a UR5e. First backwards as far as
  the wrist can turn, then forwards until the torque reaches 1 Nm. Waiting for the click of the thread was not reliable.
- **Noticing mistakes:** after each turn it pulls with 10 N and checks how far the bulb has risen. If the thread did not
  catch, it starts again. If there is no free way, it takes the lamp from another side, and if that does not help, it stops.

What is still missing in this step: the place of the lamp and the socket comes from a stand-in for the cameras, with noise,
a fixed error and delay. The hanging lamp sometimes touches the arm that holds it lightly.

    ./cell.sh python3 lamp_changing/first_tests/test_screw.py in 0 12
    ./cell.sh python3 lamp_changing/first_tests/test_screw.py out 0 12
    ./cell.sh python3 lamp_changing/first_tests/film.py in 200 film.mp4

## What the first tests show

| Question | Result |
|---|---|
| Can the 2F-85 alone screw a bulb in and out? | 30 of 30 tries, up to 3 mm beside |
| Can the bulb be pushed in without turning? | No, with 100 N it stops at half the depth |
| Can both arms work without touching anything? | Yes, parked 45 to 75 cm in front of the lamp and up to 15 cm to the side, lamp neck at 1.5 or 1.6 m |
| Does the lidar find the lamp? | 117 of 120 new random places, 7 cm off on average. In the other 3 it was hidden, and the robot reported nothing |

The thread is a real E27 thread (3.6 mm per turn) made of small shapes. Only contact moves the bulb.

What the tests taught:

- Flat fingers touch a round bulb at two points, so the bulb tips over in a model with hard fingers. Real rubber flattens
  and resists that. The model has this friction now, and it works even with a cautious value.
- First turn backwards until it clicks, then forwards. Otherwise the thread may catch too late, and the bulb falls.
- Before each new grip the palm touches the bulb gently. Otherwise the bulb creeps out of the fingers.
- A piece of a wall between two things in front can look like a lamp. The search checks for what hides the space beside.

Not shown yet:

- In the test of the gripper alone, a simple wrist with limited force stands in for the arm, and the socket does not move.
- In the picture the arms are only posed.
- All lidar tests are in the same garden.
- In the gripper camera, the bulb hides a part of the socket. The camera may have to move, or the other arm looks too.

## Goals

The project is finished when all of this is measured on new places that were never used for development:

| Goal | How it is checked |
|---|---|
| **Reliable** | At least 90 of 100 whole jobs, and every failure is explained |
| **Notices mistakes** | Bulb not in the thread, slipped, lamp lost: the robot notices and tries again. It never drops a bulb or reports success wrongly |
| **Safe** | Limits for force, torque and speed, as for the real UR5e and 2F-85. No collisions |
| **Realistic** | Sensors with noise and delay, wind from calm to strong, different lamp heights, friction and bulbs |
| **Usable** | One command starts it. A report shows time, forces and result of each job |

It is a simulation. A real robot would still need tuning and tests of its own.

## Plan

The aim is to show **SLAM and mobile manipulation working together**: the map tells the arms where to work, and the arms
tell the platform when it has to stand somewhere else.

1. **Hold and screw.** Both real arms with real limits. The left one catches the swinging lamp, the right one screws.
2. **Map, find, drive.** The robot does not know the garden. It explores it in the dark with its lidar (SLAM) and enters
   every lamp it finds into the map. For each one it chooses a place to park from which both arms can reach the lamp and
   nothing is in the way, and drives there with Nav2. If the arms find no free way, it parks somewhere else.
   A live view in RViz shows the map as it grows. Each lamp has its own numbered marker, which changes its color when the
   bulb is swapped.
3. **The whole job.** Several lamps in one night, some of them broken. The robot takes the old bulb out, puts it away, screws
   the new one in and drives on to the next one. A behavior tree decides what to do when something goes wrong. Each lamp
   lights up when it is done, also in the map.
4. **See and learn.** The gripper cameras and the flashlight replace the stand-in for vision. A network learns from
   demonstrations by a person to bring the bulb to the socket.
5. **Prove it.** 100 new jobs in new gardens, with and without flashlight, a report and a video.

## Step 2, first part: the map

The robot starts at the gate of a dark garden that it does not know: 20 x 16 m, with trees, hedges, benches, a bird house
and four lamps, in other places for every seed. It drives on its own until it has seen everything from nearby.

12 gardens that were not used before:

| | |
|---|---|
| Lamps found | 48 of 48, none wrong |
| Lamps on the map | 7 cm off on average, at most 14 cm |
| Position of the robot | 3 cm off on average, at most 16 cm and 2.4 degrees |
| Time and way | 156 s and 61 m per garden |
| Touched | nothing, closest 13 cm |

9 times in 12 gardens, Nav2 gave up on a place because something was in the way. The robot then chose another one.

    lidar (3D) -> flat scan below the lamps  -> slam_toolbox -> map ----> where to look next -> Nav2 -> platform
               -> flat scan of all heights   -> Nav2 (what is in the way)
               -> all points, put on the map -> search for lamps -> numbered markers

- **Where to look next** ([search.py](search.py)): it tries 200 places that it can reach and counts how much new ground it
  would see from each. A long way counts against a place. Ground only counts as seen from less than 5 m, as the lidar may
  miss a lamp from farther away. So it keeps exploring after the map itself is complete.
- **Which one is a lamp** ([lamp_map.py](lamp_map.py)): something small in the air with nothing under it. It gets a number
  once the lidar has seen it from two places, and the beam that it hangs from. A bird house stands on a pole, so it does not
  count. The rule with the beam is newer than the 12 gardens above: when the robot stood still for minutes, the edge of a tree
  looked like a lamp. In the five nights of step 3, it found 20 of 20 lamps and none wrong.
- **3D map** ([map_3d_node.py](nodes/map_3d_node.py)): all lidar points in cubes of 8 cm, at the positions from the 2D SLAM.
  It is only for looking at so far. `ply:=FILE` saves it when the robot has seen everything.
- **A gyro is needed:** `slam_toolbox` only corrects the position after the robot has moved, not while it turns on the spot.
  With the heading from the wheels alone, it was up to 14 degrees off after a turn.
- **Two flat scans:** the SLAM only gets what stands still. Lamps that swing would blur the map, but Nav2 has to know them.

What is simple here: the platform follows its speed commands without wheel physics, but its odometry drifts: the wheels slip, and the
heading comes from a gyro with noise, a bias and a wrong scale. The ground is flat. The map starts at the true place of the robot, so that it is easy to compare. That does not help the robot.

    ./cell.sh ros2 launch lamp_changing/launch/map.launch.py seed:=1 rviz:=true
    ./cell.sh python3 lamp_changing/first_tests/test_map.py 1 600 1.0 map.png

## Step 2, second part: parking

When the garden is explored, the robot visits all lamps. For each one it chooses where to stand from the map
([park.py](park.py)): it tries 36 directions around the lamp, 60 cm in front of it. The robot must fit there and on the last
75 cm of the way, and the pole must not be on its own side. Nav2 drives to the start of these 75 cm. Then the docking server
of Nav2 brings the robot slowly below the lamp.

| 3 new gardens, 12 lamps | |
|---|---|
| Parked | 12 of 12, all at the first place |
| Distance to the lamp (60 cm wanted) | 56 to 68 cm |
| To the side | at most 7 cm |
| Touched | nothing, closest 30 cm |
| Time for exploring and all four lamps | 289 s |
| From these places, the arms screwed a bulb in / out | 9 of 12 / 11 of 12 |

- **The arms were a separate test here**, in the scene of step 1 with the lamp, pole and wind of the parked place. The four
  failures were all in one garden. The next part joins driving and arms.
- **Where the lamp is attached:** the wind pushes the lamps about 10 cm to the side. So the robot parks relative to the free
  end of the beam above the lamp, which the lidar sees from farther away.
- **From which side?** With the pole behind or beside the lamp, 26 of 30 jobs worked, with the pole on the side of the robot
  none of 6 (`test_side.py`).
- **No collision check while docking:** the lamp hangs above the front of the robot, which Nav2 would call a collision. Only
  the map says that the ground is free, so something new in the way would not be noticed.

    ./cell.sh ros2 launch lamp_changing/launch/map.launch.py seed:=1 rviz:=true change:=false
    ./cell.sh python3 lamp_changing/first_tests/test_park.py 1 500 park.json
    ./cell.sh python3 lamp_changing/first_tests/test_parked.py park.json

## Step 3, first part: the whole night

Driving and arms now work in one simulation ([night.py](night.py), [change.py](change.py)). The robot explores the garden,
parks at a lamp, takes the old bulb out, drops it into a box, takes a new one from a rack on its platform, screws it in, folds
its arms and drives on to the next lamp.

| Whole nights with 4 lamps each | |
|---|---|
| Bulbs changed, final version | 12 of 12 (gardens 308, 309, 310) |
| Bulbs changed just before the last two fixes | 8 of 8 (306, 307) |
| Said "done" but was not | 0 |
| Old bulbs beside the box | 0 |
| Time for one night, simulated | 15 to 18 minutes |
| Parked again at the same lamp | 3 times, and it worked each time |
| Touched while driving | nothing, closest 25 cm |

Garden 308 is not a new one: there the arms got stuck on each other at first, and it was used to fix that. The others were not
used before. So far these are only five gardens, not the 100 jobs of the goal.

Two things are not good yet, both in garden 309:

- Three times the swinging lamp hit the forearm of the left arm (84 to 123 N).
- One new bulb was squeezed with 245 N instead of the usual 60 N. Real glass could break. The cause is not clear yet.

    park_node ("which lamp, where to stand") -> Nav2, docking -> service change_bulb -> arms in garden_node
              <- "done", or the reason why not -> park at another place, up to 4 for each lamp

- **Parks again:** if the arms find no free way or the bulb does not go in, the robot leaves and tries another side of the
  lamp. It remembers whether the old bulb is already out and which new ones are left.
- **Always ready to drive:** before it leaves, both arms must be folded and the hand must be empty. If that is not possible,
  it does not drive but reports that it needs help.
- **Checks its work:** at the end it looks whether the lamp is lit. The simulation only lights it when a new bulb touches the
  contact at the end of the socket. The marker in RViz turns green.
- **The arms have their own small model** of what the robot knows: itself, the lamp and its pole, as seen from the robot. The
  forces, the wind and the threads are in the garden.
- **Standing still:** while the arms work for minutes, the gyro alone would drift by some degrees, and the SLAM only corrects
  that after driving on. In one test the next lamp was then 0.7 m off on the map, and the arms could not reach it. Now the
  heading only changes when the wheels turn.
- **The rack matters:** a rack that only held the cap let the bulbs lean up to 13 degrees. Then the thread did not catch in 6 of 6
  jobs. A ring that carries the glass solved it.

What is simple here:

- While the arms plan a way (up to about a minute of computing), the simulated time stands still.
- Only the bulb that the robot works with has real contacts. The others in the rack, in the box and in the lamps are only shown.
- The arms know bushes and trees only through the parking place, which must be free on the map. They do not see them themselves.
- The arms get the place of the lamp and the pole from a stand-in for the cameras, not from the lidar map.

    ./cell.sh ros2 launch lamp_changing/launch/map.launch.py seed:=1 rviz:=true
    ./cell.sh python3 lamp_changing/first_tests/test_night.py 1 2700 night.json
    ./cell.sh python3 lamp_changing/first_tests/test_change.py 20 26 6
    ./cell.sh python3 lamp_changing/first_tests/film_change.py 22 change.mp4

## First tests

In the simulation container:

    ./cell.sh python3 lamp_changing/first_tests/test_gripper.py
    ./cell.sh python3 lamp_changing/first_tests/test_reach.py 1.5
    ./cell.sh python3 lamp_changing/first_tests/test_lidar.py 1000 1120
    ./cell.sh python3 lamp_changing/first_tests/draw.py
