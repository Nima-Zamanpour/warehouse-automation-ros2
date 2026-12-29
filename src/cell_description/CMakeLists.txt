cmake_minimum_required(VERSION 3.16)
project(cell_description)
find_package(ament_cmake REQUIRED)
find_package(ur_description REQUIRED)
find_program(XACRO xacro REQUIRED)

# The simulator reads plain URDF. The arm meshes stay in ur_description.
foreach(name bin_arm camera_mast conveyor sorter)
  set(URDF ${CMAKE_CURRENT_BINARY_DIR}/${name}.urdf)
  add_custom_command(
    OUTPUT ${URDF}
    COMMAND ${XACRO} ${CMAKE_CURRENT_SOURCE_DIR}/urdf/${name}.urdf.xacro -o ${URDF}
    DEPENDS urdf/${name}.urdf.xacro)
  list(APPEND URDFS ${URDF})
endforeach()
add_custom_target(urdf_files ALL DEPENDS ${URDFS})
# The belts of the network come from the settings of their program
set(NETWORK ${CMAKE_CURRENT_SOURCE_DIR}/../conveyor_control/config/network.yaml)
set(URDF ${CMAKE_CURRENT_BINARY_DIR}/conveyor_network.urdf)
add_custom_command(
  OUTPUT ${URDF}
  COMMAND ${XACRO} ${CMAKE_CURRENT_SOURCE_DIR}/urdf/conveyor_network.urdf.xacro network:=${NETWORK} -o ${URDF}
  DEPENDS urdf/conveyor_network.urdf.xacro ${NETWORK})
# A line that hands its bins over to the network. The feeder is a longer one, to test the network without arms.
set(LINE_ARGUMENTS "outfeed:=false")
set(FEEDER_ARGUMENTS "outfeed:=false" "first:=-1.40")
# With a second sorting arm, for the factory and for the station
set(LINE_TWO_ARMS_ARGUMENTS "outfeed:=false" "mast:=1.15")
set(TWO_ARMS_ARGUMENTS "mast:=1.15")
foreach(name line feeder line_two_arms two_arms)
  string(TOUPPER ${name} KEY)
  set(CONVEYOR ${CMAKE_CURRENT_BINARY_DIR}/conveyor_${name}.urdf)
  add_custom_command(
    OUTPUT ${CONVEYOR}
    COMMAND ${XACRO} ${CMAKE_CURRENT_SOURCE_DIR}/urdf/conveyor.urdf.xacro ${${KEY}_ARGUMENTS} -o ${CONVEYOR}
    DEPENDS urdf/conveyor.urdf.xacro)
  list(APPEND URDFS ${CONVEYOR})
endforeach()
list(APPEND URDFS ${URDF})
add_custom_target(more_urdf_files ALL DEPENDS ${URDFS})
install(FILES ${URDFS} DESTINATION share/${PROJECT_NAME}/urdf)
ament_package()
