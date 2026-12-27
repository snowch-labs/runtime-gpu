// SPDX-License-Identifier: MIT
// Written clean-room from docs/clean-room/driver-spec.md (section 4.6), with
// the semantics of the PTX ISA's cvt, .sat, ex2 and rsqrt instructions.
//
// The conversion and arithmetic helpers that GPGPU-Sim's instructions.cc
// calls in namespace cuda_math. WebAssembly only rounds to nearest, so the
// directed roundings are made by converting to nearest and then moving one
// step towards the required direction when the result is not exact.
#ifndef SIM_INTERFACE_CUDA_MATH_H
#define SIM_INTERFACE_CUDA_MATH_H

#include <limits.h>
#include <math.h>

#include "driver_types.h"

// instructions.cc calls isnanf(), a C library extension. Provide it where the C library
// does not. Emscripten's math.h defines it as a macro, and glibc's declares a function.
#if !defined(isnanf) && !defined(__GLIBC__)
static inline int isnanf(float x) { return x != x; }
#endif

namespace cuda_math {

// Helpers of this file.

// Round a float to an integral float in the given mode.
static inline float round_integral(float x, enum cudaRoundMode mode) {
  switch (mode) {
    case cudaRoundZero:
      return truncf(x);
    case cudaRoundNearest:
      return nearbyintf(x);  // the default environment rounds to even
    case cudaRoundMinInf:
      return floorf(x);
    case cudaRoundPosInf:
      return ceilf(x);
  }
  return truncf(x);
}

// Compare the float f, obtained by rounding the integer v, with v exactly.
// Returns -1, 0 or 1 as f is below, equal to or above v.
static inline int compare_signed(float f, long long v) {
  if (f >= 9223372036854775808.0f) return 1;  // 2^63 exceeds every v
  long long g = (long long)f;  // f is integral: it rounds an integer
  return g < v ? -1 : (g > v ? 1 : 0);
}

static inline int compare_unsigned(float f, unsigned long long v) {
  if (f >= 18446744073709551616.0f) return 1;  // 2^64 exceeds every v
  unsigned long long g = (unsigned long long)f;
  return g < v ? -1 : (g > v ? 1 : 0);
}

// Move a nearest-rounded result one step in the direction of the mode when
// it lies on the wrong side of the exact value (cmp as above).
static inline float directed(float f, int cmp, enum cudaRoundMode mode) {
  if (cmp == 0) return f;
  switch (mode) {
    case cudaRoundZero:
      // Too large in magnitude: step towards zero.
      if ((f > 0.0f && cmp > 0) || (f < 0.0f && cmp < 0))
        return nextafterf(f, 0.0f);
      return f;
    case cudaRoundNearest:
      return f;
    case cudaRoundMinInf:
      return cmp > 0 ? nextafterf(f, -INFINITY) : f;
    case cudaRoundPosInf:
      return cmp < 0 ? nextafterf(f, INFINITY) : f;
  }
  return f;
}

static inline float from_signed(long long v, enum cudaRoundMode mode) {
  float f = (float)v;  // correctly rounded to nearest-even
  return directed(f, compare_signed(f, v), mode);
}

static inline float from_unsigned(unsigned long long v,
                                  enum cudaRoundMode mode) {
  float f = (float)v;
  return directed(f, compare_unsigned(f, v), mode);
}

// The functions that instructions.cc calls, sorted by name.

// cvt.*.f32.s32: rd is rm (down), ru is rp (up)
static inline float __int2float_rd(int v) { return from_signed(v, cudaRoundMinInf); }
static inline float __int2float_rn(int v) { return from_signed(v, cudaRoundNearest); }
static inline float __int2float_ru(int v) { return from_signed(v, cudaRoundPosInf); }
static inline float __int2float_rz(int v) { return from_signed(v, cudaRoundZero); }

// Correctly rounded IEEE division.
static inline float __internal_accurate_fdividef(float a, float b) {
  return a / b;
}

// cvt.*.f32.s64: rd is rm (down), ru is rp (up)
static inline float __ll2float_rd(long long v) { return from_signed(v, cudaRoundMinInf); }
static inline float __ll2float_rn(long long v) { return from_signed(v, cudaRoundNearest); }
static inline float __ll2float_ru(long long v) { return from_signed(v, cudaRoundPosInf); }
static inline float __ll2float_rz(long long v) { return from_signed(v, cudaRoundZero); }

// ex2.approx.f32 is evaluated as __powf(2, a); an exact power is conforming.
static inline float __powf(float base, float exponent) {
  if (base == 2.0f) return exp2f(exponent);
  return powf(base, exponent);
}

// The .sat modifier on floating point: clamp to [0, 1], NaN gives 0.
static inline float __saturatef(float x) {
  if (!(x > 0.0f)) return 0.0f;  // NaN, negative values and zeros
  return x > 1.0f ? 1.0f : x;
}

static inline double __saturatef(double x) {
  if (!(x > 0.0)) return 0.0;
  return x > 1.0 ? 1.0 : x;
}

// cvt.*.f32.u32: rd is rm (down), ru is rp (up)
static inline float __uint2float_rd(unsigned int v) { return from_unsigned(v, cudaRoundMinInf); }
static inline float __uint2float_rn(unsigned int v) { return from_unsigned(v, cudaRoundNearest); }
static inline float __uint2float_ru(unsigned int v) { return from_unsigned(v, cudaRoundPosInf); }
static inline float __uint2float_rz(unsigned int v) { return from_unsigned(v, cudaRoundZero); }

// cvt.*.f32.u64: rd is rm (down), ru is rp (up)
static inline float __ull2float_rd(unsigned long long v) { return from_unsigned(v, cudaRoundMinInf); }
static inline float __ull2float_rn(unsigned long long v) { return from_unsigned(v, cudaRoundNearest); }
static inline float __ull2float_ru(unsigned long long v) { return from_unsigned(v, cudaRoundPosInf); }
static inline float __ull2float_rz(unsigned long long v) { return from_unsigned(v, cudaRoundZero); }

// cvt.{rni,rzi,rpi,rmi}.s32.f32: NaN gives 0, out-of-range saturates.
static inline int float2int(float x, enum cudaRoundMode mode) {
  if (x != x) return 0;
  double r = round_integral(x, mode);
  if (r >= 2147483648.0) return INT_MAX;
  if (r <= -2147483648.0) return INT_MIN;
  return (int)r;
}

// cvt.{rni,rzi,rpi,rmi}.u32.f32: NaN and negative results give 0.
static inline unsigned int float2uint(float x, enum cudaRoundMode mode) {
  if (x != x) return 0;
  double r = round_integral(x, mode);
  if (r <= 0.0) return 0;
  if (r >= 4294967296.0) return UINT_MAX;
  return (unsigned int)r;
}

}  // namespace cuda_math

#endif
