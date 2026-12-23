// libdevice-compatible entry points (__nv_*) for the functions that Numba's
// CUDA target calls (numba/cuda/mathimpl.py and cudaimpl.py), built from
// LLVM libc and, where LLVM libc has no implementation yet, musl. No NVIDIA
// code is involved.
#include "src/math/acos.h"
#include "src/math/acosf.h"
#include "src/math/acoshf.h"
#include "src/math/asin.h"
#include "src/math/asinf.h"
#include "src/math/asinhf.h"
#include "src/math/atan.h"
#include "src/math/atan2.h"
#include "src/math/atan2f.h"
#include "src/math/atanf.h"
#include "src/math/atanhf.h"
#include "src/math/cbrt.h"
#include "src/math/cbrtf.h"
#include "src/math/ceil.h"
#include "src/math/ceilf.h"
#include "src/math/copysign.h"
#include "src/math/copysignf.h"
#include "src/math/cos.h"
#include "src/math/cosf.h"
#include "src/math/coshf.h"
#include "src/math/exp.h"
#include "src/math/expf.h"
#include "src/math/expm1.h"
#include "src/math/expm1f.h"
#include "src/math/fabs.h"
#include "src/math/fabsf.h"
#include "src/math/floor.h"
#include "src/math/floorf.h"
#include "src/math/fmax.h"
#include "src/math/fmaxf.h"
#include "src/math/fmin.h"
#include "src/math/fminf.h"
#include "src/math/fmod.h"
#include "src/math/fmodf.h"
#include "src/math/frexp.h"
#include "src/math/frexpf.h"
#include "src/math/hypot.h"
#include "src/math/hypotf.h"
#include "src/math/ldexp.h"
#include "src/math/ldexpf.h"
#include "src/math/llrint.h"
#include "src/math/log.h"
#include "src/math/log10.h"
#include "src/math/log10f.h"
#include "src/math/log1p.h"
#include "src/math/log1pf.h"
#include "src/math/log2.h"
#include "src/math/log2f.h"
#include "src/math/logf.h"
#include "src/math/modf.h"
#include "src/math/modff.h"
#include "src/math/pow.h"
#include "src/math/powf.h"
#include "src/math/remainder.h"
#include "src/math/remainderf.h"
#include "src/math/sin.h"
#include "src/math/sinf.h"
#include "src/math/sinhf.h"
#include "src/math/sqrt.h"
#include "src/math/sqrtf.h"
#include "src/math/tan.h"
#include "src/math/tanf.h"
#include "src/math/tanhf.h"
#include "src/math/trunc.h"
#include "src/math/truncf.h"

namespace m = LIBC_NAMESPACE;

extern "C" {
// musl, compiled with each name prefixed by musl_.
double musl_acosh(double);
double musl_asinh(double);
double musl_atanh(double);
double musl_cosh(double);
double musl_sinh(double);
double musl_tanh(double);
double musl_erf(double);
double musl_erfc(double);
float musl_erff(float);
float musl_erfcf(float);
double musl_tgamma(double);
float musl_tgammaf(float);
double musl_lgamma_r(double, int *);
float musl_lgammaf_r(float, int *);

#define F1(name, impl) float __nv_##name(float x) { return impl(x); }
#define D1(name, impl) double __nv_##name(double x) { return impl(x); }
#define F2(name, impl) float __nv_##name(float x, float y) { return impl(x, y); }
#define D2(name, impl) double __nv_##name(double x, double y) { return impl(x, y); }

D1(acos, m::acos) F1(acosf, m::acosf)
D1(acosh, musl_acosh) F1(acoshf, m::acoshf)
D1(asin, m::asin) F1(asinf, m::asinf)
D1(asinh, musl_asinh) F1(asinhf, m::asinhf)
D1(atan, m::atan) F1(atanf, m::atanf)
D1(atanh, musl_atanh) F1(atanhf, m::atanhf)
D1(cbrt, m::cbrt) F1(cbrtf, m::cbrtf)
D1(ceil, m::ceil) F1(ceilf, m::ceilf)
D1(cos, m::cos) F1(cosf, m::cosf) F1(fast_cosf, m::cosf)
D1(cosh, musl_cosh) F1(coshf, m::coshf)
D1(erf, musl_erf) F1(erff, musl_erff)
D1(erfc, musl_erfc) F1(erfcf, musl_erfcf)
D1(exp, m::exp)
D1(expm1, m::expm1) F1(expm1f, m::expm1f)
D1(fabs, m::fabs) F1(fabsf, m::fabsf)
D1(floor, m::floor) F1(floorf, m::floorf)
D1(log, m::log) F1(logf, m::logf) F1(fast_logf, m::logf)
D1(log10, m::log10) F1(log10f, m::log10f) F1(fast_log10f, m::log10f)
D1(log1p, m::log1p) F1(log1pf, m::log1pf)
D1(log2, m::log2) F1(log2f, m::log2f) F1(fast_log2f, m::log2f)
D1(sin, m::sin) F1(sinf, m::sinf) F1(fast_sinf, m::sinf)
D1(sinh, musl_sinh) F1(sinhf, m::sinhf)
D1(sqrt, m::sqrt) F1(sqrtf, m::sqrtf)
D1(tan, m::tan) F1(tanf, m::tanf) F1(fast_tanf, m::tanf)
D1(tanh, musl_tanh) F1(tanhf, m::tanhf)
D1(tgamma, musl_tgamma) F1(tgammaf, musl_tgammaf)
D1(trunc, m::trunc) F1(truncf, m::truncf)

D2(atan2, m::atan2) F2(atan2f, m::atan2f)
D2(copysign, m::copysign) F2(copysignf, m::copysignf)
D2(fmax, m::fmax) F2(fmaxf, m::fmaxf)
D2(fmin, m::fmin) F2(fminf, m::fminf)
D2(fmod, m::fmod) F2(fmodf, m::fmodf)
D2(hypot, m::hypot) F2(hypotf, m::hypotf)
D2(pow, m::pow) F2(powf, m::powf) F2(fast_powf, m::powf)
D2(remainder, m::remainder) F2(remainderf, m::remainderf)

double __nv_lgamma(double x) { int sign; return musl_lgamma_r(x, &sign); }
float __nv_lgammaf(float x) { int sign; return musl_lgammaf_r(x, &sign); }
double __nv_powi(double x, int n) { return m::pow(x, static_cast<double>(n)); }
float __nv_powif(float x, int n) { return m::powf(x, static_cast<float>(n)); }
double __nv_frexp(double x, int *e) { return m::frexp(x, e); }
float __nv_frexpf(float x, int *e) { return m::frexpf(x, e); }
double __nv_ldexp(double x, int e) { return m::ldexp(x, e); }
float __nv_ldexpf(float x, int e) { return m::ldexpf(x, e); }
double __nv_modf(double x, double *i) { return m::modf(x, i); }
float __nv_modff(float x, float *i) { return m::modff(x, i); }
long long __nv_llrint(double x) { return m::llrint(x); }
unsigned __nv_brev(unsigned x) { return __builtin_bitreverse32(x); }
unsigned long long __nv_brevll(unsigned long long x) { return __builtin_bitreverse64(x); }
int __nv_ffs(int x) { return __builtin_ffs(x); }
int __nv_ffsll(long long x) { return __builtin_ffsll(x); }
float __nv_fast_fdividef(float x, float y) { return x / y; }

// The exponential function. expf is LLVM libc's own (src/math/generic/expf.cpp),
// as for the other functions here.
float __nv_expf(float x) { return m::expf(x); }
// The fast form: e^x = 2^(x * log2(e)), as LLVM lowers a limited-precision exp
// (expandExp in llvm/lib/CodeGen/SelectionDAG/SelectionDAGBuilder.cpp), with the
// PTX instruction ex2.approx for the power of two.
static constexpr float LOG2E = 1.4426950408889634f;
float __nv_fast_expf(float x) { return __nvvm_ex2_approx_ftz_f(x * LOG2E); }
int __nv_isnand(double x) { return __builtin_isnan(x); }
int __nv_isnanf(float x) { return __builtin_isnan(x); }
int __nv_isinfd(double x) { return __builtin_isinf(x); }
int __nv_isinff(float x) { return __builtin_isinf(x); }
int __nv_isfinited(double x) { return __builtin_isfinite(x); }
int __nv_finitef(float x) { return __builtin_isfinite(x); }
}
