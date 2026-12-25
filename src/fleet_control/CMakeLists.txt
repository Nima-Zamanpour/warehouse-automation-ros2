cmake_minimum_required(VERSION 3.16)
project(fleet_control)
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
install(PROGRAMS scripts/fleet_node.py scripts/robot_filter_node.py scripts/transporter_node.py
  DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config launch maps DESTINATION share/${PROJECT_NAME})
ament_python_install_package(${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_fleet test/test_fleet.py)
endif()
ament_package()
