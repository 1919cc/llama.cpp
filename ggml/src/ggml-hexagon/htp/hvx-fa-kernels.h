#ifndef HVX_FA_KERNELS_H
#define HVX_FA_KERNELS_H

#include <assert.h>
#include <math.h>
#include "hvx-utils.h"

// Little inner kernels for HVX

#if __HVX_ARCH__ < 79
#define HVX_OP_ADD_F32(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b))
#define HVX_OP_SUB_F32(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b))
#define HVX_OP_MUL_F32(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b))
#else
#define HVX_OP_ADD_F32(a, b) Q6_Vsf_vadd_VsfVsf(a, b)
#define HVX_OP_SUB_F32(a, b) Q6_Vsf_vsub_VsfVsf(a, b)
#define HVX_OP_MUL_F32(a, b) Q6_Vsf_vmpy_VsfVsf(a, b)
#endif

// This is a bit of a hack because the compiler is struggling to properly inline
// the default hvx_vec_f32_to_f16 with output into the local array.
static __attribute__((unused)) __attribute__((noinline)) void hvx_vec_f32_to_f16_a(void *ptr, HVX_Vector v0, HVX_Vector v1)
{
    *(HVX_Vector *) ptr = hvx_vec_f32_to_f16(v0, v1);
}

// Dot product of two F16 vectors, accumulating to float
static inline void hvx_dot_f16_f16_aa(float * restrict r, const void * restrict x, const void * restrict y, unsigned int n, float s) {
    const HVX_Vector * restrict vx = (const HVX_Vector * restrict) x; // fp16
    const HVX_Vector * restrict vy = (const HVX_Vector * restrict) y; // fp16

    uint32_t nvec = n / VLEN_FP16; // num full fp16 hvx vectors
    uint32_t nloe = n % VLEN_FP16; // leftover elements

    HVX_VectorPair rsum_p = Q6_W_vcombine_VV(Q6_V_vsplat_R(0), Q6_V_vsplat_R(0));

    uint32_t i = 0;

    #pragma unroll(4)
    for (i = 0; i < nvec; i++) {
        rsum_p = hvx_vec_mpyacc_f32_f16(rsum_p, vx[i], vy[i]);
    }

    if (nloe) {
        HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 2);
        HVX_Vector y_hf = Q6_V_vand_QV(bmask, vy[i]);
        HVX_Vector x_hf = Q6_V_vand_QV(bmask, vx[i]);

        rsum_p = hvx_vec_mpyacc_f32_f16(rsum_p, x_hf, y_hf);
    }

    HVX_Vector rsum = HVX_OP_ADD_F32(Q6_V_lo_W(rsum_p), Q6_V_hi_W(rsum_p));
    rsum = HVX_OP_MUL_F32(hvx_vec_splat_f32(s), hvx_vec_reduce_sum_f32(rsum));
    hvx_vec_store_u(r, 4, rsum);
}

static __attribute__((always_inline)) inline HVX_Vector hvx_fa_reduce_pair_f32(HVX_Vector v0, HVX_Vector v1, int32_t rt) {
    HVX_VectorPair p = Q6_W_vshuff_VVR(v1, v0, rt);
    return HVX_OP_ADD_F32(Q6_V_lo_W(p), Q6_V_hi_W(p));
}

static __attribute__((always_inline)) inline HVX_Vector hvx_fa_reduce_quad_f32(HVX_VectorPair p0, HVX_VectorPair p1, HVX_VectorPair p2, HVX_VectorPair p3) {
    HVX_Vector s01 = hvx_fa_reduce_pair_f32(
        HVX_OP_ADD_F32(Q6_V_lo_W(p0), Q6_V_hi_W(p0)),
        HVX_OP_ADD_F32(Q6_V_lo_W(p1), Q6_V_hi_W(p1)), 4);
    HVX_Vector s23 = hvx_fa_reduce_pair_f32(
        HVX_OP_ADD_F32(Q6_V_lo_W(p2), Q6_V_hi_W(p2)),
        HVX_OP_ADD_F32(Q6_V_lo_W(p3), Q6_V_hi_W(p3)), 4);
    return hvx_fa_reduce_pair_f32(s01, s23, 8);
}

static __attribute__((always_inline)) inline HVX_Vector hvx_fa_dot4_f16_64(HVX_Vector y0, size_t stride_x, const uint8_t * restrict x) {
    const HVX_VectorPair p0 = hvx_vec_mpy_f32_f16(*(const HVX_Vector *) (x + 0 * stride_x), y0);
    const HVX_VectorPair p1 = hvx_vec_mpy_f32_f16(*(const HVX_Vector *) (x + 1 * stride_x), y0);
    const HVX_VectorPair p2 = hvx_vec_mpy_f32_f16(*(const HVX_Vector *) (x + 2 * stride_x), y0);
    const HVX_VectorPair p3 = hvx_vec_mpy_f32_f16(*(const HVX_Vector *) (x + 3 * stride_x), y0);
    return hvx_fa_reduce_quad_f32(p0, p1, p2, p3);
}

static __attribute__((always_inline)) inline HVX_Vector hvx_fa_dot4_f16_128(HVX_Vector y0, HVX_Vector y1, size_t stride_x, const uint8_t * restrict x) {
    const HVX_Vector * vx0 = (const HVX_Vector *) (x + 0 * stride_x);
    const HVX_Vector * vx1 = (const HVX_Vector *) (x + 1 * stride_x);
    const HVX_Vector * vx2 = (const HVX_Vector *) (x + 2 * stride_x);
    const HVX_Vector * vx3 = (const HVX_Vector *) (x + 3 * stride_x);

    HVX_VectorPair p0 = hvx_vec_mpy_f32_f16(vx0[0], y0);
    HVX_VectorPair p1 = hvx_vec_mpy_f32_f16(vx1[0], y0);
    HVX_VectorPair p2 = hvx_vec_mpy_f32_f16(vx2[0], y0);
    HVX_VectorPair p3 = hvx_vec_mpy_f32_f16(vx3[0], y0);

    p0 = hvx_vec_mpyacc_f32_f16(p0, vx0[1], y1);
    p1 = hvx_vec_mpyacc_f32_f16(p1, vx1[1], y1);
    p2 = hvx_vec_mpyacc_f32_f16(p2, vx2[1], y1);
    p3 = hvx_vec_mpyacc_f32_f16(p3, vx3[1], y1);

    return hvx_fa_reduce_quad_f32(p0, p1, p2, p3);
}

static __attribute__((always_inline)) inline HVX_Vector hvx_fa_dot4_f16_256(
        HVX_Vector y0, HVX_Vector y1, HVX_Vector y2, HVX_Vector y3,
        size_t stride_x, const uint8_t * restrict x) {
    const HVX_Vector * vx0 = (const HVX_Vector *) (x + 0 * stride_x);
    const HVX_Vector * vx1 = (const HVX_Vector *) (x + 1 * stride_x);
    const HVX_Vector * vx2 = (const HVX_Vector *) (x + 2 * stride_x);
    const HVX_Vector * vx3 = (const HVX_Vector *) (x + 3 * stride_x);

    HVX_VectorPair p0 = hvx_vec_mpy_f32_f16(vx0[0], y0);
    HVX_VectorPair p1 = hvx_vec_mpy_f32_f16(vx1[0], y0);
    HVX_VectorPair p2 = hvx_vec_mpy_f32_f16(vx2[0], y0);
    HVX_VectorPair p3 = hvx_vec_mpy_f32_f16(vx3[0], y0);

    p0 = hvx_vec_mpyacc_f32_f16(p0, vx0[1], y1);
    p1 = hvx_vec_mpyacc_f32_f16(p1, vx1[1], y1);
    p2 = hvx_vec_mpyacc_f32_f16(p2, vx2[1], y1);
    p3 = hvx_vec_mpyacc_f32_f16(p3, vx3[1], y1);

    p0 = hvx_vec_mpyacc_f32_f16(p0, vx0[2], y2);
    p1 = hvx_vec_mpyacc_f32_f16(p1, vx1[2], y2);
    p2 = hvx_vec_mpyacc_f32_f16(p2, vx2[2], y2);
    p3 = hvx_vec_mpyacc_f32_f16(p3, vx3[2], y2);

    p0 = hvx_vec_mpyacc_f32_f16(p0, vx0[3], y3);
    p1 = hvx_vec_mpyacc_f32_f16(p1, vx1[3], y3);
    p2 = hvx_vec_mpyacc_f32_f16(p2, vx2[3], y3);
    p3 = hvx_vec_mpyacc_f32_f16(p3, vx3[3], y3);

    return hvx_fa_reduce_quad_f32(p0, p1, p2, p3);
}

static __attribute__((always_inline)) inline HVX_Vector hvx_fa_dot4_f16_512(
        HVX_Vector y0, HVX_Vector y1, HVX_Vector y2, HVX_Vector y3,
        const HVX_Vector * restrict vy, size_t stride_x, const uint8_t * restrict x) {
    const HVX_Vector * vx0 = (const HVX_Vector *) (x + 0 * stride_x);
    const HVX_Vector * vx1 = (const HVX_Vector *) (x + 1 * stride_x);
    const HVX_Vector * vx2 = (const HVX_Vector *) (x + 2 * stride_x);
    const HVX_Vector * vx3 = (const HVX_Vector *) (x + 3 * stride_x);

    HVX_VectorPair p0 = hvx_vec_mpy_f32_f16(vx0[0], y0);
    HVX_VectorPair p1 = hvx_vec_mpy_f32_f16(vx1[0], y0);
    HVX_VectorPair p2 = hvx_vec_mpy_f32_f16(vx2[0], y0);
    HVX_VectorPair p3 = hvx_vec_mpy_f32_f16(vx3[0], y0);

    p0 = hvx_vec_mpyacc_f32_f16(p0, vx0[1], y1);
    p1 = hvx_vec_mpyacc_f32_f16(p1, vx1[1], y1);
    p2 = hvx_vec_mpyacc_f32_f16(p2, vx2[1], y1);
    p3 = hvx_vec_mpyacc_f32_f16(p3, vx3[1], y1);

    p0 = hvx_vec_mpyacc_f32_f16(p0, vx0[2], y2);
    p1 = hvx_vec_mpyacc_f32_f16(p1, vx1[2], y2);
    p2 = hvx_vec_mpyacc_f32_f16(p2, vx2[2], y2);
    p3 = hvx_vec_mpyacc_f32_f16(p3, vx3[2], y2);

    p0 = hvx_vec_mpyacc_f32_f16(p0, vx0[3], y3);
    p1 = hvx_vec_mpyacc_f32_f16(p1, vx1[3], y3);
    p2 = hvx_vec_mpyacc_f32_f16(p2, vx2[3], y3);
    p3 = hvx_vec_mpyacc_f32_f16(p3, vx3[3], y3);

    #pragma clang loop unroll(full)
    for (uint32_t k = 4; k < 8; ++k) {
        const HVX_Vector yk = vy[k];
        p0 = hvx_vec_mpyacc_f32_f16(p0, vx0[k], yk);
        p1 = hvx_vec_mpyacc_f32_f16(p1, vx1[k], yk);
        p2 = hvx_vec_mpyacc_f32_f16(p2, vx2[k], yk);
        p3 = hvx_vec_mpyacc_f32_f16(p3, vx3[k], yk);
    }

    return hvx_fa_reduce_quad_f32(p0, p1, p2, p3);
}

static inline HVX_Vector hvx_fa_dot4_f16_generic(
        const void * restrict y, size_t stride_x, size_t nvec, size_t nloe, const uint8_t * restrict x) {
    const HVX_Vector * restrict vx0 = (const HVX_Vector * restrict) x;
    const HVX_Vector * restrict vx1 = (const HVX_Vector * restrict) (x + stride_x);
    const HVX_Vector * restrict vx2 = (const HVX_Vector * restrict) (x + stride_x * 2);
    const HVX_Vector * restrict vx3 = (const HVX_Vector * restrict) (x + stride_x * 3);
    const HVX_Vector * restrict vy  = (const HVX_Vector * restrict) y;

    HVX_VectorPair p0 = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
    HVX_VectorPair p1 = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
    HVX_VectorPair p2 = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
    HVX_VectorPair p3 = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());

    uint32_t i = 0;
    for (i = 0; i < nvec; i++) {
        HVX_Vector y_hf = vy[i];
        p0 = hvx_vec_mpyacc_f32_f16(p0, vx0[i], y_hf);
        p1 = hvx_vec_mpyacc_f32_f16(p1, vx1[i], y_hf);
        p2 = hvx_vec_mpyacc_f32_f16(p2, vx2[i], y_hf);
        p3 = hvx_vec_mpyacc_f32_f16(p3, vx3[i], y_hf);
    }

    if (nloe) {
        HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 2);
        HVX_Vector     y_hf  = Q6_V_vand_QV(bmask, vy[i]);
        p0 = hvx_vec_mpyacc_f32_f16(p0, Q6_V_vand_QV(bmask, vx0[i]), y_hf);
        p1 = hvx_vec_mpyacc_f32_f16(p1, Q6_V_vand_QV(bmask, vx1[i]), y_hf);
        p2 = hvx_vec_mpyacc_f32_f16(p2, Q6_V_vand_QV(bmask, vx2[i]), y_hf);
        p3 = hvx_vec_mpyacc_f32_f16(p3, Q6_V_vand_QV(bmask, vx3[i]), y_hf);
    }

    return hvx_fa_reduce_quad_f32(p0, p1, p2, p3);
}

// Schedule barrier between groups to prevent HVX register spilling
#define HVX_FA_SCHED_FENCE(v, ptr) __asm__ volatile("" : "+v"(v), "+r"(ptr))

// 32-row dot product using full binary-tree vshuff reduction (4 -> 8 -> 16 -> 32 -> 64)
#define HVX_FA_REDUCE_32_OCT(FN, ...)                                                          \
    do {                                                                                       \
        const size_t _s4 = stride_x * 4;                                                       \
        HVX_Vector _q0 = FN(__VA_ARGS__, x); x += _s4;                                         \
        HVX_Vector _q1 = FN(__VA_ARGS__, x); x += _s4;                                         \
        HVX_Vector _o0 = hvx_fa_reduce_pair_f32(_q0, _q1, 16);                                 \
        HVX_FA_SCHED_FENCE(_o0, x);                                                            \
        HVX_Vector _q2 = FN(__VA_ARGS__, x); x += _s4;                                         \
        HVX_Vector _q3 = FN(__VA_ARGS__, x); x += _s4;                                         \
        HVX_Vector _o1 = hvx_fa_reduce_pair_f32(_q2, _q3, 16);                                 \
        HVX_Vector _h0 = hvx_fa_reduce_pair_f32(_o0, _o1, 32);                                 \
        HVX_FA_SCHED_FENCE(_h0, x);                                                            \
        HVX_Vector _q4 = FN(__VA_ARGS__, x); x += _s4;                                         \
        HVX_Vector _q5 = FN(__VA_ARGS__, x); x += _s4;                                         \
        HVX_Vector _o2 = hvx_fa_reduce_pair_f32(_q4, _q5, 16);                                 \
        HVX_FA_SCHED_FENCE(_o2, x);                                                            \
        HVX_Vector _q6 = FN(__VA_ARGS__, x); x += _s4;                                         \
        HVX_Vector _q7 = FN(__VA_ARGS__, x);                                                   \
        HVX_Vector _o3 = hvx_fa_reduce_pair_f32(_q6, _q7, 16);                                 \
        HVX_Vector _h1 = hvx_fa_reduce_pair_f32(_o2, _o3, 32);                                 \
        return HVX_OP_MUL_F32(hvx_vec_splat_f32(s), hvx_fa_reduce_pair_f32(_h0, _h1, 64));     \
    } while (0)

#define HVX_FA_REDUCE_32_QUAD(FN, ...)                                                         \
    do {                                                                                       \
        const size_t _s4 = stride_x * 4;                                                       \
        HVX_Vector _q0 = FN(__VA_ARGS__, x); x += _s4; HVX_FA_SCHED_FENCE(_q0, x);             \
        HVX_Vector _q1 = FN(__VA_ARGS__, x); x += _s4;                                         \
        HVX_Vector _o0 = hvx_fa_reduce_pair_f32(_q0, _q1, 16); HVX_FA_SCHED_FENCE(_o0, x);     \
        HVX_Vector _q2 = FN(__VA_ARGS__, x); x += _s4; HVX_FA_SCHED_FENCE(_q2, x);             \
        HVX_Vector _q3 = FN(__VA_ARGS__, x); x += _s4;                                         \
        HVX_Vector _o1 = hvx_fa_reduce_pair_f32(_q2, _q3, 16);                                 \
        HVX_Vector _h0 = hvx_fa_reduce_pair_f32(_o0, _o1, 32); HVX_FA_SCHED_FENCE(_h0, x);     \
        HVX_Vector _q4 = FN(__VA_ARGS__, x); x += _s4; HVX_FA_SCHED_FENCE(_q4, x);             \
        HVX_Vector _q5 = FN(__VA_ARGS__, x); x += _s4;                                         \
        HVX_Vector _o2 = hvx_fa_reduce_pair_f32(_q4, _q5, 16); HVX_FA_SCHED_FENCE(_o2, x);     \
        HVX_Vector _q6 = FN(__VA_ARGS__, x); x += _s4; HVX_FA_SCHED_FENCE(_q6, x);             \
        HVX_Vector _q7 = FN(__VA_ARGS__, x);                                                   \
        HVX_Vector _o3 = hvx_fa_reduce_pair_f32(_q6, _q7, 16);                                 \
        HVX_Vector _h1 = hvx_fa_reduce_pair_f32(_o2, _o3, 32);                                 \
        return HVX_OP_MUL_F32(hvx_vec_splat_f32(s), hvx_fa_reduce_pair_f32(_h0, _h1, 64));     \
    } while (0)

static __attribute__((unused, noinline)) HVX_Vector hvx_dot_f16_f16_aa_rx32_64(
        const void * restrict y, const uint8_t * restrict x, size_t stride_x, float s) {
    const HVX_Vector * restrict vy = (const HVX_Vector * restrict) y;
    const HVX_Vector y0 = vy[0];
    HVX_FA_REDUCE_32_OCT(hvx_fa_dot4_f16_64, y0, stride_x);
}

static __attribute__((unused, noinline)) HVX_Vector hvx_dot_f16_f16_aa_rx32_128(
        const void * restrict y, const uint8_t * restrict x, size_t stride_x, float s) {
    const HVX_Vector * restrict vy = (const HVX_Vector * restrict) y;
    const HVX_Vector y0 = vy[0];
    const HVX_Vector y1 = vy[1];
    HVX_FA_REDUCE_32_OCT(hvx_fa_dot4_f16_128, y0, y1, stride_x);
}

static __attribute__((unused, noinline)) HVX_Vector hvx_dot_f16_f16_aa_rx32_256(
        const void * restrict y, const uint8_t * restrict x, size_t stride_x, float s) {
    const HVX_Vector * restrict vy = (const HVX_Vector * restrict) y;
    const HVX_Vector y0 = vy[0];
    const HVX_Vector y1 = vy[1];
    const HVX_Vector y2 = vy[2];
    const HVX_Vector y3 = vy[3];
    HVX_FA_REDUCE_32_QUAD(hvx_fa_dot4_f16_256, y0, y1, y2, y3, stride_x);
}

static __attribute__((unused, noinline)) HVX_Vector hvx_dot_f16_f16_aa_rx32_512(
        const void * restrict y, const uint8_t * restrict x, size_t stride_x, float s) {
    const HVX_Vector * restrict vy = (const HVX_Vector * restrict) y;
    const HVX_Vector y0 = vy[0];
    const HVX_Vector y1 = vy[1];
    const HVX_Vector y2 = vy[2];
    const HVX_Vector y3 = vy[3];
    HVX_FA_REDUCE_32_QUAD(hvx_fa_dot4_f16_512, y0, y1, y2, y3, vy, stride_x);
}

static __attribute__((unused, noinline)) HVX_Vector hvx_dot_f16_f16_aa_rx32_generic(
        const void * restrict y, const uint8_t * restrict x, size_t stride_x, size_t n, float s) {
    const size_t nvec = n / VLEN_FP16;
    const size_t nloe = n % VLEN_FP16;
    HVX_FA_REDUCE_32_QUAD(hvx_fa_dot4_f16_generic, y, stride_x, nvec, nloe);
}

#undef HVX_FA_REDUCE_32_QUAD
#undef HVX_FA_REDUCE_32_OCT
#undef HVX_FA_SCHED_FENCE

static inline HVX_Vector hvx_dot_f16_f16_aa_rx32(const void * restrict y,
                                                 const uint8_t * restrict x,
                                                 const size_t stride_x,
                                                 const size_t n,
                                                 float        s) {
    if (n == 64) {
        return hvx_dot_f16_f16_aa_rx32_64(y, x, stride_x, s);
    }
    if (n == 128) {
        return hvx_dot_f16_f16_aa_rx32_128(y, x, stride_x, s);
    }
    if (n == 256) {
        return hvx_dot_f16_f16_aa_rx32_256(y, x, stride_x, s);
    }
    if (n == 512) {
        return hvx_dot_f16_f16_aa_rx32_512(y, x, stride_x, s);
    }
    return hvx_dot_f16_f16_aa_rx32_generic(y, x, stride_x, n, s);
}

// MAD: y (F32) += x (F16) * s (F16)
static inline void hvx_mad_f32_f16_aa(float * restrict y, const void * restrict x, const __fp16 * restrict s, uint32_t n) {
    const HVX_Vector * restrict vx0 = (const HVX_Vector *) x;

    HVX_VectorPair * restrict vy_p = (HVX_VectorPair *) y;
    HVX_Vector * restrict vy = (HVX_Vector *) y;

    uint32_t nvec = n / VLEN_FP16; // num full fp16 hvx vectors
    uint32_t nloe = n % VLEN_FP16; // leftover elements

    HVX_Vector S0 = hvx_vec_splat_f16(*s);

    uint32_t i = 0;

    #pragma unroll(2)
    for (i = 0; i < nvec; ++i) {
        vy_p[i] = hvx_vec_mpyacc_f32_f16(vy_p[i], Q6_Vh_vshuff_Vh(vx0[i]), S0);
    }

    if (nloe) {
        HVX_VectorPair xy_p = vy_p[i];
        xy_p = hvx_vec_mpyacc_f32_f16(xy_p, Q6_Vh_vshuff_Vh(vx0[i]), S0);

        HVX_Vector xy = Q6_V_lo_W(xy_p);
        i = 2 * i;  // index for vy

        if (nloe >= VLEN_FP32) {
            vy[i] = xy;
            nloe -= VLEN_FP32; ++i; xy = Q6_V_hi_W(xy_p);
        }

        if (nloe) {
            hvx_vec_store_a(&vy[i], nloe * 4, xy);
        }
    }
}

// MAD: y (F32) += x0 (F16) * s0 (F16) + x1 (F16) * s1 (F16)
static inline void hvx_mad_f32_f16_aa_rx2(float * restrict y, const void * restrict x0, const void * restrict x1,
                                          const __fp16 * restrict s0, const __fp16 * restrict s1, uint32_t n) {
    const HVX_Vector * restrict vx0 = (const HVX_Vector *) x0;
    const HVX_Vector * restrict vx1 = (const HVX_Vector *) x1;

    HVX_VectorPair * restrict vy_p  = (HVX_VectorPair *) y;
    HVX_Vector * restrict vy        = (HVX_Vector *) y;

    uint32_t nvec = n / VLEN_FP16;  // num full fp16 hvx vectors
    uint32_t nloe = n % VLEN_FP16;  // leftover elements

    HVX_Vector S0 = hvx_vec_splat_f16(*s0);
    HVX_Vector S1 = hvx_vec_splat_f16(*s1);

    uint32_t i = 0;

    #pragma unroll(2)
    for (i = 0; i < nvec; ++i) {
        vy_p[i] = hvx_vec_mpyacc_f32_f16(vy_p[i], Q6_Vh_vshuff_Vh(vx0[i]), S0);
        vy_p[i] = hvx_vec_mpyacc_f32_f16(vy_p[i], Q6_Vh_vshuff_Vh(vx1[i]), S1);
    }

    if (nloe) {
        HVX_VectorPair xy_p = vy_p[i];
        xy_p = hvx_vec_mpyacc_f32_f16(xy_p, Q6_Vh_vshuff_Vh(vx0[i]), S0);
        xy_p = hvx_vec_mpyacc_f32_f16(xy_p, Q6_Vh_vshuff_Vh(vx1[i]), S1);

        HVX_Vector xy = Q6_V_lo_W(xy_p);
        i = 2 * i;  // index for vy

        if (nloe >= VLEN_FP32) {
            vy[i] = xy;
            nloe -= VLEN_FP32; ++i; xy = Q6_V_hi_W(xy_p);
        }

        if (nloe) {
            hvx_vec_store_a(&vy[i], nloe * 4, xy);
        }
    }
}
static inline void hvx_mad_f32_f16_aa_vec(float * restrict y, const void * restrict x, HVX_Vector S0, uint32_t n) {
    const HVX_Vector * restrict vx0 = (const HVX_Vector *) x;

    HVX_VectorPair * restrict vy_p = (HVX_VectorPair *) y;
    HVX_Vector * restrict vy = (HVX_Vector *) y;

    uint32_t nvec = n / VLEN_FP16; // num full fp16 hvx vectors
    uint32_t nloe = n % VLEN_FP16; // leftover elements

    uint32_t i = 0;

    #pragma unroll(2)
    for (i = 0; i < nvec; ++i) {
        vy_p[i] = hvx_vec_mpyacc_f32_f16(vy_p[i], Q6_Vh_vshuff_Vh(vx0[i]), S0);
    }

    if (nloe) {
        HVX_VectorPair xy_p = vy_p[i];
        xy_p = hvx_vec_mpyacc_f32_f16(xy_p, Q6_Vh_vshuff_Vh(vx0[i]), S0);

        HVX_Vector xy = Q6_V_lo_W(xy_p);
        i = 2 * i;  // index for vy

        if (nloe >= VLEN_FP32) {
            vy[i] = xy;
            nloe -= VLEN_FP32; ++i; xy = Q6_V_hi_W(xy_p);
        }

        if (nloe) {
            hvx_vec_store_a(&vy[i], nloe * 4, xy);
        }
    }
}

static inline void hvx_mad_f32_f16_aa_rx2_vec(float * restrict y, const void * restrict x0, const void * restrict x1,
                                          HVX_Vector S0, HVX_Vector S1, uint32_t n) {
    const HVX_Vector * restrict vx0 = (const HVX_Vector *) x0;
    const HVX_Vector * restrict vx1 = (const HVX_Vector *) x1;

    HVX_VectorPair * restrict vy_p  = (HVX_VectorPair *) y;
    HVX_Vector * restrict vy        = (HVX_Vector *) y;

    uint32_t nvec = n / VLEN_FP16;  // num full fp16 hvx vectors
    uint32_t nloe = n % VLEN_FP16;  // leftover elements

    uint32_t i = 0;

    #pragma unroll(2)
    for (i = 0; i < nvec; ++i) {
        vy_p[i] = hvx_vec_mpyacc_f32_f16(vy_p[i], Q6_Vh_vshuff_Vh(vx0[i]), S0);
        vy_p[i] = hvx_vec_mpyacc_f32_f16(vy_p[i], Q6_Vh_vshuff_Vh(vx1[i]), S1);
    }

    if (nloe) {
        HVX_VectorPair xy_p = vy_p[i];
        xy_p = hvx_vec_mpyacc_f32_f16(xy_p, Q6_Vh_vshuff_Vh(vx0[i]), S0);
        xy_p = hvx_vec_mpyacc_f32_f16(xy_p, Q6_Vh_vshuff_Vh(vx1[i]), S1);

        HVX_Vector xy = Q6_V_lo_W(xy_p);
        i = 2 * i;  // index for vy

        if (nloe >= VLEN_FP32) {
            vy[i] = xy;
            nloe -= VLEN_FP32; ++i; xy = Q6_V_hi_W(xy_p);
        }

        if (nloe) {
            hvx_vec_store_a(&vy[i], nloe * 4, xy);
        }
    }
}

static inline void hvx_scale_vec_f32_aa(uint8_t * restrict dst, const uint8_t * restrict src, const uint32_t n, HVX_Vector vs) {
    assert((size_t) dst % 128 == 0);
    assert((size_t) src % 128 == 0);

    const HVX_Vector * restrict vsrc = (const HVX_Vector * restrict) src;
    HVX_Vector * restrict vdst       = (HVX_Vector * restrict) dst;

    const uint32_t nvec = n / VLEN_FP32;
    const uint32_t nloe = n % VLEN_FP32;

    uint32_t i = 0;
    #pragma unroll(4)
    for (; i < nvec; ++i) {
        vdst[i] = HVX_OP_MUL_F32(vsrc[i], vs);
    }
    if (nloe) {
        hvx_vec_store_a(&vdst[i], nloe * sizeof(float), HVX_OP_MUL_F32(vsrc[i], vs));
    }
}

#endif /* HVX_FA_KERNELS_H */
