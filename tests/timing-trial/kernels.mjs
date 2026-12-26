// SPDX-License-Identifier: MIT
// Hand-written PTX for trial 2. Each kernel isolates one effect whose cycles
// can be worked out by hand from the configuration.
const head = ".version 7.0\n.target sm_70\n.address_size 64\n";

// out[i] = (n dependent steps of x = x * 1.0001 + 0.5), x starting at i.
export const chain = (n) => head + `
.visible .entry chain(.param .u64 out_param)
{
  .reg .b64 %rd<4>; .reg .b32 %r<4>; .reg .f32 %f<4>;
  ld.param.u64 %rd1, [out_param];
  cvta.to.global.u64 %rd1, %rd1;
  mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
  mad.lo.s32 %r1, %r1, %r2, %r3;
  cvt.rn.f32.s32 %f1, %r1;
` + "  fma.rn.f32 %f1, %f1, 0f3F800347, 0f3F000000;\n".repeat(n) + `
  mul.wide.s32 %rd2, %r1, 4;
  add.s64 %rd2, %rd1, %rd2;
  st.global.f32 [%rd2], %f1;
  ret;
}
`;

// out[i] = a[i * stride]                                      (reads: 1)
// out[i] = a[i * stride] + a[i * stride + again]              (reads: 2)
// The second address depends on the first value (times 0), so the second
// read starts only after the first has come back.
export const reads = (count, stride, again = 0) => head + `
.visible .entry reads(.param .u64 a_param, .param .u64 out_param)
{
  .reg .b64 %rd<8>; .reg .b32 %r<8>; .reg .f32 %f<4>;
  ld.param.u64 %rd1, [a_param]; cvta.to.global.u64 %rd1, %rd1;
  ld.param.u64 %rd2, [out_param]; cvta.to.global.u64 %rd2, %rd2;
  mov.u32 %r1, %tid.x;
  mul.lo.s32 %r2, %r1, ${stride};
  mul.wide.s32 %rd3, %r2, 4;
  add.s64 %rd3, %rd1, %rd3;
  ld.global.f32 %f1, [%rd3];
` + (count === 2 ? `
  mov.b32 %r3, %f1;
  and.b32 %r3, %r3, 0;
  add.s32 %r3, %r3, ${again * 4};
  cvt.s64.s32 %rd4, %r3;
  add.s64 %rd4, %rd3, %rd4;
  ld.global.f32 %f2, [%rd4];
  add.f32 %f1, %f1, %f2;
` : "") + `
  mul.wide.s32 %rd5, %r1, 4;
  add.s64 %rd5, %rd2, %rd5;
  st.global.f32 [%rd5], %f1;
  ret;
}
`;

// out[r, c] = sum over k of a[r, k] * b[k, c], float32, n x n, one thread
// for each (r, c): block (n, n) or blocks of whole rows. Shaped like
// Numba's loop: two reads, one multiply-add and the address steps.
export const matmul = (n) => head + `
.visible .entry matmul(.param .u64 a_param, .param .u64 b_param, .param .u64 out_param)
{
  .reg .pred %p<2>; .reg .b64 %rd<12>; .reg .b32 %r<12>; .reg .f32 %f<6>;
  ld.param.u64 %rd1, [a_param]; cvta.to.global.u64 %rd1, %rd1;
  ld.param.u64 %rd2, [b_param]; cvta.to.global.u64 %rd2, %rd2;
  ld.param.u64 %rd3, [out_param]; cvta.to.global.u64 %rd3, %rd3;
  mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.y; mov.u32 %r3, %tid.y;
  mad.lo.s32 %r4, %r1, %r2, %r3;          // r
  mov.u32 %r5, %tid.x;                    // c
  mul.lo.s32 %r6, %r4, ${n};
  mul.wide.s32 %rd4, %r6, 4;
  add.s64 %rd5, %rd1, %rd4;               // &a[r, 0]
  mul.wide.s32 %rd6, %r5, 4;
  add.s64 %rd7, %rd2, %rd6;               // &b[0, c]
  mov.f32 %f1, 0f00000000;
  mov.u32 %r7, 0;
$L_loop:
  ld.global.f32 %f2, [%rd5];
  ld.global.f32 %f3, [%rd7];
  fma.rn.f32 %f1, %f2, %f3, %f1;
  add.s64 %rd5, %rd5, 4;
  add.s64 %rd7, %rd7, ${4 * n};
  add.s32 %r7, %r7, 1;
  setp.lt.s32 %p1, %r7, ${n};
  @%p1 bra $L_loop;
  add.s32 %r8, %r6, %r5;
  mul.wide.s32 %rd8, %r8, 4;
  add.s64 %rd9, %rd3, %rd8;
  st.global.f32 [%rd9], %f1;
  ret;
}
`;
