cmake_minimum_required(VERSION 3.16)
project(cell_interfaces)
find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)
rosidl_generate_interfaces(${PROJECT_NAME}
  msg/ErrorCode.msg
  action/FindCube.action
  action/PlaceBin.action
  action/RunConveyor.action
  action/SortCube.action
  action/TakeBin.action
  DEPENDENCIES geometry_msgs)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
