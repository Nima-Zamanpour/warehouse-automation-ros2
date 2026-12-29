#!/usr/bin/env bash
# Runs a command with ROS 2 and the packages of this workspace
source /opt/ros/jazzy/setup.bash
[ -f /ws/install/setup.bash ] && source /ws/install/setup.bash
# The factory has about 70 programs. By default, CycloneDDS only allows about 30 on one computer.
# It also sends every message to all of them, and each one has to throw away what it does not want. With "spdp", only the
# search for other programs works like that, and messages go to those who listen.
export CYCLONEDDS_URI='<CycloneDDS><Domain><General><AllowMulticast>spdp</AllowMulticast></General><Discovery><ParticipantIndex>auto</ParticipantIndex><MaxAutoParticipantIndex>119</MaxAutoParticipantIndex></Discovery></Domain></CycloneDDS>'
exec "$@"
