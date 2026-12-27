# Robot models

Models of real products, made by others and used under their BSD licenses. Each folder holds the license.

| Folder | Product | Source | Version |
|---|---|---|---|
| `husky_a200` | Clearpath Husky A200 | [clearpath_common](https://github.com/clearpathrobotics/clearpath_common) | `3ef850050f5b55a4b6672e94fee2fa372be74405` |
| `ouster_os1` | Ouster OS1 lidar | [clearpath_common](https://github.com/clearpathrobotics/clearpath_common) | `3ef850050f5b55a4b6672e94fee2fa372be74405` |
| `robotiq_2f85` | Robotiq 2F-85 gripper | [mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) | `0b8773ab17a2472e819ac366cd9f73d4df352435` |

Changed: the `.dae` files of the Husky's bumper and the lidar were converted to `.obj`, because MuJoCo cannot read them.
Files that are not used were left out. The UR5e comes from the ROS package `ur_description`.
