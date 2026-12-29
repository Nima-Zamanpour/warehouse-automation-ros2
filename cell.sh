#!/usr/bin/env bash
# Runs the warehouse in Docker. Needs no GPU. On Windows, start it inside WSL.
#   ./cell.sh build            build the Docker images and the ROS packages
#   ./cell.sh factory          the whole warehouse (add seed:=2 for other cubes, two_arms:=true for a second sorting
#                              arm on line 1, headless:=true or speed:=2)
#   ./cell.sh work             in a second terminal: start the work in the warehouse
#   ./cell.sh cell             only one mobile robot and one line (same options, and rviz:=true)
#   ./cell.sh station          only the arms and the conveyor, with a delivered shelf (same options, and two_arms:=true for
#                              a second sorting arm. Then use tree:=StationOneColor)
#   ./cell.sh storing          only the storing arm, with bins in the lanes (same options)
#   ./cell.sh behavior         in a second terminal: run the behavior tree (add tree:=Station if only the station runs,
#                              and slots:="top_left;top_right" for some of the bins)
#   ./cell.sh take SLOT        in a second terminal: only put the bin from this slot on the conveyor
#   ./cell.sh compile          build only the ROS packages, after a change
#   ./cell.sh test             the system tests
#   ./cell.sh [command]        a shell, or any other command; joins the running container if there is one
set -e
cd "$(dirname "$0")"

IMAGE=warehouse-automation-ros2
NAME=warehouse-automation-ros2

run() {
  local terminal=(-i)
  [ -t 0 ] && [ -t 1 ] && terminal=(-it)
  if [ -n "$(docker ps -q -f "name=^${NAME}$")" ]; then
    docker exec "${terminal[@]}" "$NAME" /ws/docker/setup.sh "$@"
  else
    docker run --rm --init "${terminal[@]}" --name "$NAME" --ipc=host \
      -e DISPLAY="${DISPLAY:-}" -v /tmp/.X11-unix:/tmp/.X11-unix \
      -v "$PWD":/ws -v mm_build:/ws/build -v mm_install:/ws/install -v mm_log:/ws/log \
      -v mm_cache:/root/.cache/isaacimi "$IMAGE" /ws/docker/setup.sh "$@"
  fi
}

case "${1:-bash}" in
  build)
    docker image inspect isaacimi-mujoco > /dev/null 2>&1 ||
      docker build -t isaacimi-mujoco -f isaacimi/docker/mujoco.Dockerfile isaacimi/docker
    docker build -t "$IMAGE" docker
    run colcon build --base-paths src
    ;;
  compile) run colcon build --base-paths src ;;
  cell) run ros2 launch cell_bringup cell.launch.py "${@:2}" ;;
  factory) run ros2 launch cell_bringup factory.launch.py "${@:2}" ;;
  work) run ros2 launch cell_bringup work.launch.py "${@:2}" ;;
  storing) run ros2 launch cell_bringup storing_station.launch.py "${@:2}" ;;
  station) run ros2 launch cell_bringup station.launch.py "${@:2}" ;;
  take) run ros2 run cell_bringup take_bin.py "${@:2}" ;;
  behavior) run ros2 launch cell_behavior cell_behavior.launch.py "${@:2}" ;;
  test)
    run python3 -m pytest -q src/cube_sorting/test src/bin_handling/test src/fleet_control/test
    run build/conveyor_control/test_network
    run env SLOT=bottom_right CLOSER=0.035 launch_test src/cell_bringup/test/test_bin_arm.py  # a badly parked shelf
    for test in bin_arm station two_arms storing network cell fleet factory; do
      run launch_test "src/cell_bringup/test/test_$test.py"
    done
    ;;
  *) run "${@:-bash}" ;;
esac
