cmake_minimum_required(VERSION 3.20)
project(jingshe_native LANGUAGES CXX VERSION 0.1.0)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(JINGSHE_WITH_OPENVINO "Build the OpenVINO kernel" OFF)
find_package(OpenVINO QUIET COMPONENTS Runtime)

add_library(jingshe_kernel STATIC src/mock_backend.cpp)
target_include_directories(jingshe_kernel PUBLIC include)
target_compile_features(jingshe_kernel PUBLIC cxx_std_20)

if(JINGSHE_WITH_OPENVINO AND OpenVINO_FOUND)
  target_sources(jingshe_kernel PRIVATE src/openvino_backend.cpp)
  target_link_libraries(jingshe_kernel PUBLIC OPENVINO::OPENVINO)
  target_compile_definitions(jingshe_kernel PUBLIC JINGSHE_WITH_OPENVINO=1)
  message(STATUS "OpenVINO kernel: enabled")
else()
  message(STATUS "OpenVINO kernel: disabled (set -DJINGSHE_WITH_OPENVINO=ON and install OpenVINO)")
endif()