# SPDX-License-Identifier: MIT
# Written clean-room from docs/clean-room/driver-spec.md (sections 7 and 12.2).
#
# Builds GPGPU-Sim's simulator libraries and the driver layer for
# WebAssembly, in place of GPGPU-Sim's top-level CMakeLists.txt (which needs
# a CUDA toolkit, OpenGL and pthreads, and builds libcuda/ and libopencl/).
#
#   emcmake cmake -S driver -B BUILD -DGPGPUSIM_SOURCE_DIR=<gpgpu-sim tree> ...
#
# The tree must already have its NVIDIA-derived files deleted, the patches
# applied and include/gpgpu_context.h copied to libcuda/gpgpu_context.h
# (recipes/gpgpu-sim/build.sh does all three). Produces static libraries;
# build.sh links them into simulated-gpu.so and the standalone module.
cmake_minimum_required(VERSION 3.17)
project(gpgpu-sim-driver LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)
if(NOT GPGPUSIM_SOURCE_DIR)
  message(FATAL_ERROR "Set GPGPUSIM_SOURCE_DIR to the patched GPGPU-Sim tree")
endif()
set(G "${GPGPUSIM_SOURCE_DIR}")
foreach(deleted libcuda/cuda_runtime_api.cc libcuda/cuda_api.h src/cuda-sim/cuda-math.h)
  if(EXISTS "${G}/${deleted}")
    message(FATAL_ERROR "${G}/${deleted} is derived from NVIDIA files; delete it first")
  endif()
endforeach()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
find_package(CUDAToolkit REQUIRED)   # cmake/FindCUDAToolkit.cmake: our headers
find_package(BISON REQUIRED)
find_package(FLEX REQUIRED)
find_package(ZLIB REQUIRED)

# Assertions stay on: the simulator checks its own invariants with assert().
foreach(flags CMAKE_CXX_FLAGS_RELEASE CMAKE_C_FLAGS_RELEASE)
  string(REPLACE "-DNDEBUG" "" ${flags} "${${flags}}")
endforeach()
add_compile_definitions(DEBUG=0 TRACING_ON=1
  CUDART_VERSION=${CUDAToolkit_CUDART_VERSION} GPGPUSIM_NO_THREADS)
# No power model (O-27): patches/0014 guards its uses in the simulator.
set(GPGPUSIM_USE_POWER_MODEL OFF)

include_directories(${ZLIB_INCLUDE_DIRS})

# The build string normally comes from git; the wasm build fixes it. The build
# for Linux gives its own.
if(NOT GPGPUSIM_BUILD_STRING)
  set(GPGPUSIM_BUILD_STRING "gpgpu-sim_git-commit-c3eeb6d_wasm-driver")
endif()
configure_file("${G}/version.in" "${CMAKE_BINARY_DIR}/detailed_version")
add_custom_target(gen_build_string)

# src/: the entry point and shared utilities (src/CMakeLists.txt without
# accelwattch).
add_library(entrypoint STATIC
  ${G}/src/abstract_hardware_model.cc ${G}/src/debug.cc
  ${G}/src/gpgpusim_entrypoint.cc ${G}/src/option_parser.cc
  ${G}/src/statwrapper.cc ${G}/src/stream_manager.cc ${G}/src/trace.cc
  ${G}/src/utils.cc)
target_include_directories(entrypoint PUBLIC ${G}/src ${CUDAToolkit_INCLUDE_DIRS})

add_subdirectory(${G}/src/cuda-sim cuda-sim)
add_subdirectory(${G}/src/gpgpu-sim gpgpu-sim)
add_subdirectory(${G}/src/intersim2 intersim2)
# intersim2 names its include directories from PROJECT_SOURCE_DIR, which
# here is this directory: give it the simulator's.
target_include_directories(intersim PUBLIC ${G}/src ${G}/src/gpgpu-sim)
foreach(lib ptxsim gpgpusim intersim)
  target_include_directories(${lib} PUBLIC ${CUDAToolkit_INCLUDE_DIRS} ${ZLIB_INCLUDE_DIRS})
endforeach()

# The driver layer.
add_library(driver STATIC layer/driver.cc layer/sim_context.cc)
target_include_directories(driver PRIVATE ${G}/src ${G}/libcuda
  ${CUDAToolkit_INCLUDE_DIRS} ${CMAKE_CURRENT_BINARY_DIR}/cuda-sim)
add_dependencies(driver ptxsim)
