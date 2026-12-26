# Two robots that learned wall assembly from demonstrations

Two mobile robots drive along a wall. Robot 1 takes threaded rods from its tray and pushes each one into a hole with 1 mm
of space on each side. Robot 2 follows, puts a nut onto the end of each rod and turns it until it is tight at the wall.

The robots never park exactly where they should, so the goal is up to 27 mm away from where a robot expects it. Networks
correct this with two small cameras at each gripper. They learned that by imitating a person who showed the motion with
the mouse.

![Robot 1 inserts four rods, and robot 2 screws a nut onto each of them](../docs/wall_assembly.gif)

## Results

100 parking errors that were not in the demonstrations. A nut only counts if it is also tight at the end.

| | Rod into the hole | Nut onto the rod |
| --- | --- | --- |
| Program without cameras, trusts the parking position | 5 of 100 | 2 of 100 |
| Policy from demonstrations by a person | 98 of 100 (61 demonstrations) | 99 of 100 (50 demonstrations) |

On 10 whole jobs with 6 holes each, where both robots also drive and take the parts from their trays, 59 of 60 rods went in
and 54 of these 59 rods got a tight nut.

## How it works

| | Robot 1 | Robot 2 |
| --- | --- | --- |
| Drive to the next hole | Programmed, with a random parking error: up to 15 mm along the wall, 10 mm towards it, 1° | The same, but always two holes behind robot 1 |
| Take a part from the tray | Programmed. The tray moves with the robot, so its place is always known | The same |
| **Bring the part to its goal** | **Learned: rod into the hole** | **Learned: nut onto the end of the rod** |
| Fix it | The rod is held in the hole from now on, as if by mortar | Programmed: turn the nut until the motor cannot turn it any more |

1. **Demonstrate.** `record.py` shows the scene in a window. The mouse moves the part along the wall and a button
   pushes it forward, ten actions per second. Each action is saved with what the cameras saw.
2. **Imitate.** The network gets both pictures and predicts the next 16 actions at once. This is behavior cloning with
   action chunks, the main idea of ACT. It has no transformer and no variational part.
3. **Try.** The arm executes 4 of the 16 actions, then the network looks again.

## The thread

MuJoCo has no threads, so `world.py` calculates what one would do. A stop inside the nut blocks the rod, and moves back by
3 mm for each turn. So the nut never moves forward by pushing alone. If it sits crooked or more than 1.5 mm beside the rod,
turning does not help. When the nut reaches the wall, it presses harder with every turn, the friction grows, and the motor
stops at 0.5 Nm. With more than 1 Nm, it twisted the nut out of the fingers. Usually this takes
about 20 turns, so the gripper of robot 2 can spin without an end, like a nut runner.

## What made the difference for robot 1

The first network from the 61 demonstrations inserted 0 of 100 rods, although the same training worked with
demonstrations from a program. People move differently:

- **People pause.** In each direction, more than 75 % of the recorded actions were 0. The absolute error leads to the
  median, so the network learned to stand still. Now moments without movement are left out, and the squared error leads
  to the average movement instead: about half of the rods went in.
- **Pushes are larger than corrections.** A push is 6 mm, a correction sideways about 1 mm, so the training mostly
  learned to push, and the rod hit the wall beside the hole. Now each direction counts the same: 37 of 40.
- **A longer plan helps.** With 16 predicted actions instead of 8: 40 of 40.

These numbers come from other parking errors than the final test.

## What made the difference for robot 2

The same training worked for the nuts without any change. The first test gave 93 of 100, and the first whole jobs only 50
tight nuts on 58 rods. Most of these failures came from the program that turns the nut and from the simulation, not from
the network:

- **The test was too easy.** Robot 1 leaves its rods up to 1.6° crooked, but the rods in the test were straighter. With
  crooked rods, robot 2 alone also got only 84 of 100. This showed that the thread was calculated wrongly: it measured at
  the end of the rod how far the nut is beside it, not inside the nut.
- **The motor twisted the nut out of the fingers.** Now it starts gently and stops at a lower torque.
- **The nut slipped off before the thread caught.** Now the arm presses lightly while it turns.
- **Light parts sank into the wall**, because MuJoCo holds them softly. Their contacts are stiffer now.
- **A finger hid the next rod from a camera**, because the gripper stopped at any angle. Now it turns back after each nut.

After these changes, the unchanged network was tested again on 100 other parking errors and in 10 other jobs. These are the
results above.

What still fails is the network: sometimes it pushes a few millimetres beside the rod. Then it keeps pressing against the
end of the rod instead of pulling back. None of the 50 demonstrations shows how to do that.

## Run it

```bash
./cell.sh python3 wall_assembly/record.py nut          # record demonstrations. rod for robot 1, nut for robot 2
python wall_assembly/train.py nut                      # needs torch and onnx, but no GPU
./cell.sh python3 wall_assembly/evaluate.py nut        # 100 new parking errors. --blind for no cameras
./cell.sh python3 wall_assembly/demo.py docs/wall_assembly.mp4    # both robots together
```

The two trained networks are in this folder, the recorded demonstrations are not. To train again, record your own first.

## Limits

- Only in simulation, with one kind of rod and nut, and always the same light.
- The parking error is random. It does not come from a real SLAM system yet.
- The base slides to its goal, the wheels do not turn, and the arms do not check for collisions. The robots only keep
  their distance.
- Only the position of a part is learned. It always points straight into the wall, as seen from the robot.
- The thread is simplified: the first turn always catches, and nothing wears or gets damaged.
