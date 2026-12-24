cmake_minimum_required(VERSION 3.16)
project(cell_description)
find_package(ament_cmake REQUIRED)
find_package(ur_description REQUIRED)
find_program(XACRO xacro REQUIRED)

# The simulator reads plain URDF. The arm meshes stay in ur_description.
foreach(name bin_arm conveyor sorter)
  set(URDF ${CMAKE_CURRENT_BINARY_DIR}/${name}.urdf)
  add_custom_command(
    OUTPUT ${URDF}
    COMMAND ${XACRO} ${CMAKE_CURRENT_SOURCE_DIR}/urdf/${name}.urdf.xacro -o ${URDF}
    DEPENDS urdf/${name}.urdf.xacro)
  list(APPEND URDFS ${URDF})
endforeach()
add_custom_target(urdf_files ALL DEPENDS ${URDFS})
install(FILES ${URDFS} DESTINATION share/${PROJECT_NAME}/urdf)
ament_package()
