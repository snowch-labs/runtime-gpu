// SPDX-License-Identifier: MIT
// Written clean-room from docs/clean-room/driver-spec.md (section 5).
//
// The runtime-interface types GPGPU-Sim's sources name, with only the
// members those sources use. Names that those sources use come from the
// specification's table, the other names (sim_...) are this file's own; values are this file's own except where the specification fixes them.
#ifndef SIM_INTERFACE_DRIVER_TYPES_H
#define SIM_INTERFACE_DRIVER_TYPES_H

#include "vector_types.h"

// A status code; the simulator only tests for success.
enum cudaError_enum_sim { cudaSuccess = 0 };
typedef enum cudaError_enum_sim cudaError_t;

// Opaque stream and event handles.
struct CUstream_st;
struct CUevent_st;
typedef struct CUstream_st *cudaStream_t;
typedef struct CUevent_st *cudaEvent_t;

// Stream creation flag used by the device runtime model.
#define cudaStreamNonBlocking 0x01

// Rounding modes of the conversion helpers (cuda-math.h), in the order in
// which GPGPU-Sim's instructions.cc names them.
enum cudaRoundMode {
  cudaRoundZero = 0,
  cudaRoundNearest = 1,
  cudaRoundMinInf = 2,
  cudaRoundPosInf = 3
};

// Texture description types, used by GPGPU-Sim's texture model.
enum sim_channel_kind {
  cudaChannelFormatKindSigned = 0,
  cudaChannelFormatKindUnsigned = 1
};

struct cudaChannelFormatDesc {
  int x, y, z, w;
  enum sim_channel_kind f;
};

enum sim_address_mode {
  cudaAddressModeWrap = 0,
  cudaAddressModeClamp = 1
};

enum sim_filter_mode { cudaFilterModePoint = 0, cudaFilterModeLinear = 1 };

enum cudaTextureReadMode {
  cudaReadModeElementType = 0,
  cudaReadModeNormalizedFloat = 1
};

struct textureReference {
  int normalized;
  enum sim_filter_mode filterMode;
  enum sim_address_mode addressMode[3];
  struct cudaChannelFormatDesc channelDesc;
};

// Only passed by pointer (gpgpu_sim::set_prop); left incomplete.
struct cudaDeviceProp;

#endif
