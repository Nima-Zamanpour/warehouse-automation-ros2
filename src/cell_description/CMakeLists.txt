cmake_minimum_required(VERSION 3.16)
project(cell_description)
find_package(ament_cmake REQUIRED)
find_package(ur_description REQUIRED)
find_program(XACRO xacro REQUIRED)

# The simulator reads plain URDF. The arm meshes stay in ur_description.
set(ARM_URDF ${CMAKE_CURRENT_BINARY_DIR}/bin_arm.urdf)
add_custom_command(
  OUTPUT ${ARM_URDF}
  COMMAND ${XACRO} ${CMAKE_CURRENT_SOURCE_DIR}/urdf/bin_arm.urdf.xacro -o ${ARM_URDF}
  DEPENDS urdf/bin_arm.urdf.xacro)
add_custom_target(arm_urdf ALL DEPENDS ${ARM_URDF})
install(FILES ${ARM_URDF} DESTINATION share/${PROJECT_NAME}/urdf)
ament_package()
