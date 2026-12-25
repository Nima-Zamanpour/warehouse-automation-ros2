#!/usr/bin/env bash
# Runs a command with ROS 2 and the packages of this workspace
source /opt/ros/jazzy/setup.bash
[ -f /ws/install/setup.bash ] && source /ws/install/setup.bash
# The factory has about 70 programs. By default, CycloneDDS only allows about 30 on one computer.
export CYCLONEDDS_URI='<CycloneDDS><Domain><Discovery><ParticipantIndex>auto</ParticipantIndex><MaxAutoParticipantIndex>119</MaxAutoParticipantIndex></Discovery></Domain></CycloneDDS>'
exec "$@"
