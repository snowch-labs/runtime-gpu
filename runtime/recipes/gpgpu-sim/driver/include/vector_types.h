// SPDX-License-Identifier: MIT
// Written clean-room from docs/clean-room/driver-spec.md (section 5).
//
// The vector types GPGPU-Sim's sources name. Only dim3 is used: a
// three-component extent of unsigned ints, 12 bytes, whose omitted
// components are 1.
#ifndef SIM_INTERFACE_VECTOR_TYPES_H
#define SIM_INTERFACE_VECTOR_TYPES_H

struct dim3 {
  unsigned int x, y, z;
#ifdef __cplusplus
  dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
      : x(vx), y(vy), z(vz) {}
#endif
};

#ifdef __cplusplus
static_assert(sizeof(dim3) == 12, "dim3 is three unsigned ints");
#endif

#endif
