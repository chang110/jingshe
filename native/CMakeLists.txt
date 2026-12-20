cmake_minimum_required(VERSION 3.20)
project(jingshe_native LANGUAGES CXX VERSION 0.1.0)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(JINGSHE_WITH_OPENVINO "Build the OpenVINO kernel" OFF)
find_package(OpenVINO QUIET COMPONENTS Runtime)

set(JINGSHE_KERNEL_SRCS src/mock_backend.cpp src/spec/suffix_drafter.cpp)

if(JINGSHE_WITH_OPENVINO AND OpenVINO_FOUND)
  list(APPEND JINGSHE_KERNEL_SRCS src/openvino_backend.cpp)
  message(STATUS "OpenVINO kernel: enabled")
else()
  message(STATUS "OpenVINO kernel: disabled (set -DJINGSHE_WITH_OPENVINO=ON and install OpenVINO)")
endif()

option(JINGSHE_WITH_PYTHON "Build the pybind11 module jingshe_kernel" OFF)

if(JINGSHE_WITH_PYTHON)
  find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(jingshe_kernel src/bindings.cpp ${JINGSHE_KERNEL_SRCS})
  target_include_directories(jingshe_kernel PRIVATE include)
  if(JINGSHE_WITH_OPENVINO AND OpenVINO_FOUND)
    target_compile_definitions(jingshe_kernel PRIVATE JINGSHE_WITH_OPENVINO=1)
    target_link_libraries(jingshe_kernel PRIVATE openvino::runtime)
  endif()
  set_target_properties(jingshe_kernel PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/py
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/py)
else()
  add_library(jingshe_kernel STATIC ${JINGSHE_KERNEL_SRCS})
  target_include_directories(jingshe_kernel PUBLIC include)
  target_compile_features(jingshe_kernel PUBLIC cxx_std_20)
  if(JINGSHE_WITH_OPENVINO AND OpenVINO_FOUND)
    target_link_libraries(jingshe_kernel PUBLIC openvino::runtime)
    target_compile_definitions(jingshe_kernel PUBLIC JINGSHE_WITH_OPENVINO=1)
  endif()
endif()
