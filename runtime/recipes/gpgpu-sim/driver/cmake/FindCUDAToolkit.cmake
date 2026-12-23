# SPDX-License-Identifier: MIT
# Written clean-room from docs/clean-room/driver-spec.md (section 7).
#
# Stands in for CMake's FindCUDAToolkit. No CUDA toolkit is searched for or
# used: the "toolkit" is this component's own interface headers (driver
# include/), and the version is the one the simulator is compiled for, which
# GPGPU-Sim turns into CUDART_VERSION.
#
# Result variables: CUDAToolkit_FOUND, CUDAToolkit_INCLUDE_DIRS,
# CUDAToolkit_VERSION, CUDAToolkit_VERSION_MAJOR, CUDAToolkit_VERSION_MINOR,
# CUDAToolkit_CUDART_VERSION (major * 1000 + minor * 10).

set(CUDAToolkit_INCLUDE_DIRS "${CMAKE_CURRENT_LIST_DIR}/../include")
get_filename_component(CUDAToolkit_INCLUDE_DIRS "${CUDAToolkit_INCLUDE_DIRS}" ABSOLUTE)
if(NOT DEFINED SIM_INTERFACE_VERSION)
  set(SIM_INTERFACE_VERSION "11.8")
endif()
string(REPLACE "." ";" _sim_interface_parts "${SIM_INTERFACE_VERSION}")
list(GET _sim_interface_parts 0 CUDAToolkit_VERSION_MAJOR)
list(GET _sim_interface_parts 1 CUDAToolkit_VERSION_MINOR)
set(CUDAToolkit_VERSION "${CUDAToolkit_VERSION_MAJOR}.${CUDAToolkit_VERSION_MINOR}")
math(EXPR CUDAToolkit_CUDART_VERSION
     "${CUDAToolkit_VERSION_MAJOR} * 1000 + ${CUDAToolkit_VERSION_MINOR} * 10")
set(CUDAToolkit_FOUND TRUE)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(CUDAToolkit
  REQUIRED_VARS CUDAToolkit_INCLUDE_DIRS VERSION_VAR CUDAToolkit_VERSION)
