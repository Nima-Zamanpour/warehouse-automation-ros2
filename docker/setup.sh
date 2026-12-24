#!/usr/bin/env bash
# Runs a command with ROS 2 and the packages of this workspace
source /opt/ros/jazzy/setup.bash
[ -f /ws/install/setup.bash ] && source /ws/install/setup.bash
exec "$@"
