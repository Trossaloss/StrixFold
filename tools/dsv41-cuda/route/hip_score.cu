/* Test only: aux.hip's router score (its text, taken by extraction) on CUDA, to see how far the card's log1pf is from
 * the OCML algorithm the pair runs. Two parts are assumptions: v_rcp_f32 is taken as the correctly rounded reciprocal, and
 * the operations clang contracts under "fp contract(fast)" are left separate here (build.sh also makes a build with every multiply-add fused). */
#include <cuda_runtime.h>
#include <stdint.h>
__device__ __forceinline__ float tf_ds_rcp(float x) { return __frcp_rn(x); }
__device__ __forceinline__ float tf_ds_exp_rr(float x) {
    if (x == x) {
        if (x < -150.0f) x = -150.0f;
        else if (x > 100.0f) x = 100.0f;
    }
    const float n = floorf(__fmaf_rn(x, (float)1.4426950408889634, 0.5f));
    float r = fmaf(n, -0.693145751953125f, x);
    r = fmaf(n, -1.4286068203094172e-06f, r);
    float p = fmaf(r, (float)(1.0 / 5040.0), (float)(1.0 / 720.0));
    p = fmaf(p, r, (float)(1.0 / 120.0));
    p = fmaf(p, r, (float)(1.0 / 24.0));
    p = fmaf(p, r, (float)(1.0 / 6.0));
    p = fmaf(p, r, 0.5f);
    p = fmaf(p, r, 1.0f);
    p = fmaf(p, r, 1.0f);
    return ldexpf(p, (int)n);
}

// libdevice's log1pf (Triton's libdevice.log1p) as the kit's LLVM IR has it: frexp of s = x + 1 (the exponent from a
// double widening, the mantissa in f32), a double-float argument reduction, a compensated division by a hardware
// reciprocal, the atanh polynomial in r^2 and a final double-float addition -- every operation, constant and order the
// IR's, with the explicit fma's it has. The plain multiply-adds are left for the compiler to fuse, with the same
// contract(fast) policy Triton compiles with (AllowFPOpFusion::Fast): the kit's disassembly shows the backend fusing
// even the multiply of a same-valued operand, e.g. q0 + rcp * rest becomes one v_fmac, and fusing only some of them by
// hand would round differently. HIP's log1pf is OCML's own implementation of the same algorithm with -ffp-contract=off,
// so the two disagree in the last bit for about a third of the inputs.
__device__ __forceinline__ float tf_ds_log1p(float x) {
    const float ln2hi = __uint_as_float(0x3F317218u);
    const float ln2lo = __uint_as_float(0xB102E308u);
    const float s = x + 1.0f;
    const float b = s - 1.0f;
    const float c0 = b - s;
    const float c1 = c0 + 1.0f;
    const float d0 = x - b;
    const float d1 = d0 + c1;
    int e64 = 0;
    const double sd = frexp((double)s, &e64); // only the exponent is used
    (void)sd;
    int e32 = 0;
    const float m = frexpf(s, &e32); // only the mantissa is used
    // the reduced argument lands in [2/3, 4/3): minus one from frexp's exponent when the mantissa is below 2/3 (the
    // kit's code is v_frexp_exp_i32_f64, then v_subrev_co_ci with that comparison as the carry)
    const int e = e64 - ((m < __uint_as_float(0x3F2AAAABu)) ? 1 : 0);
    const float ef = (float)e;
    const float h = ef * ln2hi;
    const float l0 = __fmaf_rn(ef, ln2hi, -h);
    const float l1 = __fmaf_rn(ef, ln2lo, l0);
    const int ne = -e;
    const float y = ldexpf(s, ne);
    const float t1 = y - 1.0f;
    const float dy = ldexpf(d1, ne);
    const float t2 = t1 + 1.0f;
    const float t3 = y - t2;
    const float t4 = dy + t3;
    const float t5 = t1 + t4;
    const float u0 = y + 1.0f;
    const float u1 = u0 - 1.0f;
    const float u2 = y - u1;
    const float u3 = dy + u2;
    const float dn = u0 + u3;
    const float d2 = dn - u0;
    const float d3 = u3 - d2;
    const float rc = tf_ds_rcp(dn);
    const float q0 = t5 * rc;
    const float p0 = dn * q0;
    const float e1 = __fmaf_rn(q0, dn, -p0);
    const float e2 = __fmaf_rn(q0, d3, e1);
    const float p1 = p0 + e2;
    const float f0 = t5 - p1;
    const float f1 = t5 - t1;
    const float f2 = t4 - f1;
    const float f3 = t5 - f0;
    const float f4 = f3 - p1;
    const float f5 = f2 + f4;
    const float f6 = p1 - p0;
    const float f7 = f6 - e2;
    const float f8 = f7 + f5;
    const float f9 = f0 + f8;
    const float q1 = rc * f9;
    const float g0 = q0 + q1;
    const float g1 = g0 - q0;
    const float g2 = q1 - g1;
    const float p2 = dn * q1;
    const float e3 = __fmaf_rn(q1, dn, -p2);
    const float e4 = __fmaf_rn(q1, d3, e3);
    const float p3 = p2 + e4;
    const float h0 = f9 - p3;
    const float h1 = f0 - f9;
    const float h2 = f8 + h1;
    const float h3 = f9 - h0;
    const float h4 = h3 - p3;
    const float h5 = h2 + h4;
    const float h6 = p3 - p2;
    const float h7 = h6 - e4;
    const float h8 = h7 + h5;
    const float r20 = h0 + h8;
    const float w1 = g2 + rc * r20;
    const float r21 = g0 + w1;
    const float r2 = r21 * r21;
    const float pa = fmaf(r2, __uint_as_float(0x3E9B6DACu), __uint_as_float(0x3ECC95A3u));
    const float pb = fmaf(r2, pa, __uint_as_float(0x3F2AAADAu));
    const float r22 = r21 - g0;
    const float r23 = w1 - r22;
    const float m1 = h + l1;
    const float m2 = m1 - h;
    const float m3 = l1 - m2;
    const float r3 = r21 * r2;
    const float q3 = r3 * pb;
    const float a0 = r21 * 2.0f + q3;
    const float a1 = a0 - r21 * 2.0f;
    const float a2 = q3 - a1;
    const float a3 = r23 * 2.0f + a2;
    const float a4 = a0 + a3;
    const float a5 = a4 - a0;
    const float a6 = a3 - a5;
    const float b0 = m1 + a4;
    const float b1 = b0 - m1;
    const float b2 = b0 - b1;
    const float b3 = m1 - b2;
    const float b4 = a4 - b1;
    const float b5 = b4 + b3;
    const float b6 = m3 + a6;
    const float b7 = b6 - m3;
    const float b8 = b6 - b7;
    const float b9 = m3 - b8;
    const float b10 = a6 - b7;
    const float b11 = b10 + b9;
    const float b12 = b6 + b5;
    const float b13 = b0 + b12;
    const float b14 = b13 - b0;
    const float b15 = b12 - b14;
    const float b16 = b11 + b15;
    float res = b13 + b16;
    if (x == __uint_as_float(0x7F800000u)) res = __uint_as_float(0x7F800000u);
    if (x < -1.0f) res = __uint_as_float(0x7FC00000u);
    if (x == -1.0f) res = __uint_as_float(0xFF800000u);
    if (fabsf(x) < __uint_as_float(0x33800000u)) res = x;
    return res;
}

__device__ __forceinline__ float tf_ds_sqrt_softplus(float lg) {
    if (lg < -16.0f) return tf_ds_exp_rr(__fmul_rn(0.5f, lg));
    if (lg > 20.0f) return sqrtf(lg);
    return sqrtf(tf_ds_log1p(tf_ds_exp_rr(lg)));
}

extern "C" __global__ void hip_score(const float* in, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = tf_ds_sqrt_softplus(in[i]);
}
