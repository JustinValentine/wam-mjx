cmake_minimum_required(VERSION 3.5)
project(wam_sim_robot CXX)

if(NOT CMAKE_BUILD_TYPE)
   set(CMAKE_BUILD_TYPE "RelWithDebInfo")
endif()

# libbarrett's install prefix (it installs share/barrett/barrett-config.cmake there).
set(BARRETT_PREFIX /usr/local CACHE PATH "libbarrett install prefix")
if(NOT EXISTS "${BARRETT_PREFIX}/share/barrett/barrett-config.cmake")
   message(FATAL_ERROR "No libbarrett in ${BARRETT_PREFIX}: pass -DBARRETT_PREFIX=<prefix>")
endif()
include("${BARRETT_PREFIX}/share/barrett/barrett-config.cmake")
find_package(Boost REQUIRED COMPONENTS system thread)
link_directories(${BARRETT_LIBRARY_DIRS})

add_executable(wam_excitation wam_excitation.cpp)
target_include_directories(wam_excitation BEFORE PRIVATE ${BARRETT_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(wam_excitation PRIVATE ${BARRETT_DEFINITIONS})
target_link_libraries(wam_excitation ${BARRETT_LIBRARIES} Boost::system Boost::thread)
set_target_properties(wam_excitation PROPERTIES
   BUILD_WITH_INSTALL_RPATH TRUE
   INSTALL_RPATH "${BARRETT_PREFIX}/lib;/usr/local/lib"
   INSTALL_RPATH_USE_LINK_PATH TRUE)
