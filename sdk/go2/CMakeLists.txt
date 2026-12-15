cmake_minimum_required(VERSION 3.16)
project(go2_sport_worker LANGUAGES CXX)

set(UNITREE_SDK2_DIR "" CACHE PATH "Official unitree_sdk2 checkout")
if(NOT UNITREE_SDK2_DIR OR NOT EXISTS "${UNITREE_SDK2_DIR}/CMakeLists.txt")
  message(FATAL_ERROR "Set -DUNITREE_SDK2_DIR=/path/to/unitree_sdk2")
endif()
set(BUILD_EXAMPLES OFF CACHE BOOL "Skip SDK examples" FORCE)
add_subdirectory("${UNITREE_SDK2_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/unitree_sdk2" EXCLUDE_FROM_ALL)

add_executable(go2_sport_worker go2_sport_worker.cpp)
target_compile_features(go2_sport_worker PRIVATE cxx_std_17)
target_compile_options(go2_sport_worker PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(go2_sport_worker PRIVATE unitree_sdk2)

# Keep the SDK's Cyclone DDS ABI private, even in a sourced ROS shell.
set(dds_dir "${UNITREE_SDK2_DIR}/thirdparty/lib/${CMAKE_SYSTEM_PROCESSOR}")
target_link_options(go2_sport_worker PRIVATE -Wl,--disable-new-dtags)
set_target_properties(go2_sport_worker PROPERTIES
  BUILD_RPATH "${dds_dir}"
  INSTALL_RPATH "$ORIGIN/../lib")
install(TARGETS go2_sport_worker RUNTIME DESTINATION bin)
foreach(lib libddsc.so libddsc.so.0 libddscxx.so libddscxx.so.0)
  install(FILES "${dds_dir}/${lib}" DESTINATION lib)
endforeach()
install(FILES "${UNITREE_SDK2_DIR}/LICENSE" DESTINATION share/licenses/unitree_sdk2)
install(DIRECTORY "${UNITREE_SDK2_DIR}/licenses/" DESTINATION share/licenses/unitree_sdk2)
