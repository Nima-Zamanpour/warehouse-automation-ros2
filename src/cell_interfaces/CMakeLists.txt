cmake_minimum_required(VERSION 3.16)
project(cell_interfaces)
find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)
rosidl_generate_interfaces(${PROJECT_NAME}
  msg/ErrorCode.msg
  msg/NetworkState.msg
  srv/ReadColor.srv
  msg/ShelfList.msg
  action/FindBin.action
  action/FindCube.action
  action/FindShelf.action
  action/PickBin.action
  action/StoreBin.action
  srv/ReserveZone.srv
  action/MoveShelf.action
  action/PlaceBin.action
  action/RunConveyor.action
  action/SortCube.action
  action/TakeBin.action
  DEPENDENCIES geometry_msgs)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
