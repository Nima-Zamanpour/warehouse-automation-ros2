# The MuJoCo image of isaacimi plus arm planning and decision logic
FROM isaacimi-mujoco

RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-jazzy-moveit ros-jazzy-ur-description ros-jazzy-ur-moveit-config \
    ros-jazzy-ros2-control ros-jazzy-ros2-controllers \
    ros-jazzy-joint-state-topic-hardware-interface \
    ros-jazzy-behaviortree-cpp ros-jazzy-xacro \
    ros-jazzy-launch-testing-ament-cmake \
  && rm -rf /var/lib/apt/lists/*

ENV PYTHONPATH=/ws/isaacimi/src
WORKDIR /ws
CMD ["bash"]
