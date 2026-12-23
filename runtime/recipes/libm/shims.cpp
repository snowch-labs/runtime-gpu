// C names musl calls, served by LLVM libc.
#include "src/math/exp.h"
#include "src/math/expm1.h"
#include "src/math/fabs.h"
#include "src/math/floor.h"
#include "src/math/log.h"
#include "src/math/log1p.h"
#include "src/math/pow.h"
#include "src/math/sqrt.h"
#include "src/math/expf.h"
#include "src/math/expm1f.h"
#include "src/math/fabsf.h"
#include "src/math/floorf.h"
#include "src/math/logf.h"
#include "src/math/log1pf.h"
#include "src/math/powf.h"
#include "src/math/sqrtf.h"
#include "src/math/scalbn.h"
#include "src/math/scalbnf.h"
#include "src/math/sin.h"
#include "src/math/cos.h"
#include "src/math/sinf.h"
#include "src/math/cosf.h"

namespace m = LIBC_NAMESPACE;
extern "C" {
double exp(double x) { return m::exp(x); }
double expm1(double x) { return m::expm1(x); }
double fabs(double x) { return m::fabs(x); }
double floor(double x) { return m::floor(x); }
double log(double x) { return m::log(x); }
double log1p(double x) { return m::log1p(x); }
double pow(double x, double y) { return m::pow(x, y); }
double sqrt(double x) { return m::sqrt(x); }
double scalbn(double x, int n) { return m::scalbn(x, n); }
double sin(double x) { return m::sin(x); }
double cos(double x) { return m::cos(x); }
float expf(float x) { return m::expf(x); }
float expm1f(float x) { return m::expm1f(x); }
float fabsf(float x) { return m::fabsf(x); }
float floorf(float x) { return m::floorf(x); }
float logf(float x) { return m::logf(x); }
float log1pf(float x) { return m::log1pf(x); }
float powf(float x, float y) { return m::powf(x, y); }
float sqrtf(float x) { return m::sqrtf(x); }
float scalbnf(float x, int n) { return m::scalbnf(x, n); }
float sinf(float x) { return m::sinf(x); }
float cosf(float x) { return m::cosf(x); }
}
