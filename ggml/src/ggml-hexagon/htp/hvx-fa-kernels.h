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

static inline void hvx_dot_f16_f16_aa_rx2_2h(const HVX_Vector * restrict vq0,
                                             const HVX_Vector * restrict vq1,
                                             const HVX_Vector * restrict vk0,
                                             const HVX_Vector * restrict vk1,
                                             const size_t                nvec,
                                             const size_t                nloe,
                                             HVX_Vector * restrict       r0_out,
                                             HVX_Vector * restrict       r1_out,
                                             HVX_Vector * restrict       b0_out,
                                             HVX_Vector * restrict       b1_out) {
    HVX_VectorPair a0 = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
    HVX_VectorPair a1 = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
    HVX_VectorPair b0 = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
    HVX_VectorPair b1 = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());

    for (uint32_t i = 0; i < nvec; ++i) {
        const HVX_Vector q0_v = vq0[i];
        const HVX_Vector q1_v = vq1[i];
        const HVX_Vector k0_v = vk0[i];
        const HVX_Vector k1_v = vk1[i];

        a0 = hvx_vec_mpyacc_f32_f16(a0, k0_v, q0_v);
        b0 = hvx_vec_mpyacc_f32_f16(b0, k0_v, q1_v);
        a1 = hvx_vec_mpyacc_f32_f16(a1, k1_v, q0_v);
        b1 = hvx_vec_mpyacc_f32_f16(b1, k1_v, q1_v);
    }

    if (nloe) {
        const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 2);
        const HVX_Vector     q0_v  = Q6_V_vand_QV(bmask, vq0[nvec]);
        const HVX_Vector     q1_v  = Q6_V_vand_QV(bmask, vq1[nvec]);
        const HVX_Vector     k0_v  = Q6_V_vand_QV(bmask, vk0[nvec]);
        const HVX_Vector     k1_v  = Q6_V_vand_QV(bmask, vk1[nvec]);

        a0 = hvx_vec_mpyacc_f32_f16(a0, k0_v, q0_v);
        b0 = hvx_vec_mpyacc_f32_f16(b0, k0_v, q1_v);
        a1 = hvx_vec_mpyacc_f32_f16(a1, k1_v, q0_v);
        b1 = hvx_vec_mpyacc_f32_f16(b1, k1_v, q1_v);
    }

    *r0_out = HVX_OP_ADD_F32(Q6_V_lo_W(a0), Q6_V_hi_W(a0));
    *r1_out = HVX_OP_ADD_F32(Q6_V_lo_W(a1), Q6_V_hi_W(a1));
    *b0_out = HVX_OP_ADD_F32(Q6_V_lo_W(b0), Q6_V_hi_W(b0));
    *b1_out = HVX_OP_ADD_F32(Q6_V_lo_W(b1), Q6_V_hi_W(b1));
}

static inline void hvx_dot_f16_f16_aa_rx32_2h(const void * restrict    q0,
                                              const void * restrict    q1,
                                              const uint8_t * restrict k,
                                              const size_t             stride_k,
                                              const size_t             n,
                                              const uint32_t           n_rows,
                                              const float              s,
                                              HVX_Vector * restrict    scores0_out,
                                              HVX_Vector * restrict    scores1_out) {
    const HVX_Vector * restrict vq0 = (const HVX_Vector *) q0;
    const HVX_Vector * restrict vq1 = (const HVX_Vector *) q1;

    const size_t nvec       = n / VLEN_FP16;
    const size_t nloe       = n % VLEN_FP16;
    const size_t stride_k_4 = stride_k * 4;

    HVX_Vector sums0 = Q6_V_vzero();
    HVX_Vector sums1 = Q6_V_vzero();

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t j = 0; j < n_rows; j += 4) {
        const HVX_Vector * restrict vk0 = (const HVX_Vector *) k;
        const HVX_Vector * restrict vk1 = (const HVX_Vector *) (k + stride_k);
        const HVX_Vector * restrict vk2 = (const HVX_Vector *) (k + stride_k * 2);
        const HVX_Vector * restrict vk3 = (const HVX_Vector *) (k + stride_k * 3);

        // Process 2 K rows at a time to keep register pressure under 32 HVX regs
        HVX_Vector ra0, ra1, rb0, rb1;
        hvx_dot_f16_f16_aa_rx2_2h(vq0, vq1, vk0, vk1, nvec, nloe, &ra0, &ra1, &rb0, &rb1);

        HVX_Vector ra2, ra3, rb2, rb3;
        hvx_dot_f16_f16_aa_rx2_2h(vq0, vq1, vk2, vk3, nvec, nloe, &ra2, &ra3, &rb2, &rb3);

        const HVX_Vector_x4  ra   = { .v = { ra0, ra1, ra2, ra3 } };
        const HVX_Vector_x4  rb   = { .v = { rb0, rb1, rb2, rb3 } };
        const HVX_VectorPred pred = Q6_Q_vsetq_R(j * SIZEOF_FP32);
        sums0 = Q6_V_vmux_QVV(pred, sums0, hvx_vec_reduce_sum_f32x4(ra));
        sums1 = Q6_V_vmux_QVV(pred, sums1, hvx_vec_reduce_sum_f32x4(rb));
        k += stride_k_4;
    }

    const HVX_Vector v_scale = hvx_vec_splat_f32(s);
    *scores0_out = HVX_OP_MUL_F32(v_scale, sums0);
    *scores1_out = HVX_OP_MUL_F32(v_scale, sums1);
}

static inline size_t hvx_fa_q8_0_kd_off(uint32_t DK) {
    const uint32_t nb = DK / QK8_0;
    // nb == 2 (DK == 64): round_up(68, 64) == 128 would collide with row 1; 64B is safe since all 4 rows load before stores.
    return (nb == 2u) ? 64u : hex_round_up((size_t) nb * sizeof(block_q8_0), 64u);
}

static inline void hvx_q8_0_x4_unpack_qs_d(
        const HVX_Vector      v0,
        const HVX_Vector      v1,
        const HVX_VectorPred  q32,
        const HVX_VectorPred  q64,
        const HVX_VectorPred  q96,
        HVX_Vector * restrict qs_out,
        HVX_Vector * restrict d_out) {
    HVX_Vector qs = Q6_V_vmux_QVV(q96, Q6_V_valign_VVR(v1, v0, 6), Q6_V_valign_VVR(v1, v0, 8));
    qs            = Q6_V_vmux_QVV(q64, Q6_V_valign_VVR(v1, v0, 4), qs);
    qs            = Q6_V_vmux_QVV(q32, Q6_V_valign_VVR(v1, v0, 2), qs);
    *qs_out       = qs;

    const HVX_Vector d01 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(v0, 34), v0, -2));
    const HVX_Vector d23 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(v0, 102), Q6_V_vror_VR(v0, 68), -2));
    *d_out               = Q6_V_lo_W(Q6_W_vshuff_VVR(d23, d01, -4));
}

static inline void hvx_prep_q8_0_k_block_full(
        uint8_t * restrict base,
        const size_t       row_stride,
        const uint32_t     n_rows,
        const size_t       kd_off,
        const uint32_t     n_full) {
    const HVX_VectorPred q32 = Q6_Q_vsetq_R(32);
    const HVX_VectorPred q64 = Q6_Q_vsetq_R(64);
    const HVX_VectorPred q96 = Q6_Q_vsetq_R(96);

    for (uint32_t r = 0; r < n_rows; r += 4u) {
        uint8_t * const k0     = base + (size_t) r * row_stride;
        uint8_t * const k1     = k0 + row_stride;
        uint8_t * const k2     = k0 + row_stride * 2;
        uint8_t * const k3     = k0 + row_stride * 3;
        uint8_t * const kd_dst = k0 + kd_off;

        for (uint32_t g = 0; g < n_full; ++g) {
            const size_t k_off = (size_t) g * 4u * sizeof(block_q8_0);
            HVX_Vector qs0, kd0, qs1, kd1, qs2, kd2, qs3, kd3;

            hvx_q8_0_x4_unpack_qs_d(*(const HVX_UVector *) (k0 + k_off), *(const HVX_UVector *) (k0 + k_off + VLEN), q32, q64, q96, &qs0, &kd0);
            ((HVX_Vector *) k0)[g] = qs0;

            hvx_q8_0_x4_unpack_qs_d(*(const HVX_UVector *) (k1 + k_off), *(const HVX_UVector *) (k1 + k_off + VLEN), q32, q64, q96, &qs1, &kd1);
            ((HVX_Vector *) k1)[g] = qs1;

            hvx_q8_0_x4_unpack_qs_d(*(const HVX_UVector *) (k2 + k_off), *(const HVX_UVector *) (k2 + k_off + VLEN), q32, q64, q96, &qs2, &kd2);
            ((HVX_Vector *) k2)[g] = qs2;

            hvx_q8_0_x4_unpack_qs_d(*(const HVX_UVector *) (k3 + k_off), *(const HVX_UVector *) (k3 + k_off + VLEN), q32, q64, q96, &qs3, &kd3);
            ((HVX_Vector *) k3)[g] = qs3;

            const HVX_Vector kd01    = Q6_V_lo_W(Q6_W_vshuff_VVR(kd1, kd0, -8));
            const HVX_Vector kd23    = Q6_V_lo_W(Q6_W_vshuff_VVR(kd3, kd2, -8));
            const HVX_Vector kd03    = Q6_V_lo_W(Q6_W_vshuff_VVR(kd23, kd01, -16));
            const HVX_Vector k_d_f32 = Q6_V_lo_W(hvx_vec_f16_to_f32(kd03));
            hvx_vec_store_u(kd_dst + (size_t) g * 64u, 64u, k_d_f32);
        }
    }
}

static inline void hvx_prep_q8_0_k_block_rem(
        uint8_t * restrict base,
        const size_t       row_stride,
        const uint32_t     n_rows,
        const size_t       kd_off,
        const uint32_t     n_full,
        const uint32_t     rem) {
    const HVX_VectorPred q32      = Q6_Q_vsetq_R(32);
    const HVX_VectorPred q64      = Q6_Q_vsetq_R(64);
    const HVX_VectorPred q96      = Q6_Q_vsetq_R(96);
    const size_t         k_off    = (size_t) n_full * 4u * sizeof(block_q8_0);
    const HVX_Vector     vzero    = Q6_V_vzero();
    const uint32_t       qs_bytes = rem * QK8_0;
    const HVX_VectorPred q_rem_kd = Q6_Q_vsetq_R(rem * sizeof(__fp16));

    for (uint32_t r = 0; r < n_rows; r += 4u) {
        uint8_t * const k0     = base + (size_t) r * row_stride;
        uint8_t * const k1     = k0 + row_stride;
        uint8_t * const k2     = k0 + row_stride * 2;
        uint8_t * const k3     = k0 + row_stride * 3;
        uint8_t * const kd_dst = k0 + kd_off + (size_t) n_full * 64u;
        HVX_Vector qs0, kd0, qs1, kd1, qs2, kd2, qs3, kd3;

        hvx_q8_0_x4_unpack_qs_d(*(const HVX_UVector *) (k0 + k_off), vzero, q32, q64, q96, &qs0, &kd0);
        hvx_q8_0_x4_unpack_qs_d(*(const HVX_UVector *) (k1 + k_off), vzero, q32, q64, q96, &qs1, &kd1);
        hvx_q8_0_x4_unpack_qs_d(*(const HVX_UVector *) (k2 + k_off), vzero, q32, q64, q96, &qs2, &kd2);
        hvx_q8_0_x4_unpack_qs_d(*(const HVX_UVector *) (k3 + k_off), vzero, q32, q64, q96, &qs3, &kd3);

        hvx_vec_store_a(&((HVX_Vector *) k0)[n_full], qs_bytes, qs0);
        hvx_vec_store_a(&((HVX_Vector *) k1)[n_full], qs_bytes, qs1);
        hvx_vec_store_a(&((HVX_Vector *) k2)[n_full], qs_bytes, qs2);
        hvx_vec_store_a(&((HVX_Vector *) k3)[n_full], qs_bytes, qs3);

        kd0 = Q6_V_vand_QV(q_rem_kd, kd0);
        kd1 = Q6_V_vand_QV(q_rem_kd, kd1);
        kd2 = Q6_V_vand_QV(q_rem_kd, kd2);
        kd3 = Q6_V_vand_QV(q_rem_kd, kd3);

        const HVX_Vector kd01    = Q6_V_lo_W(Q6_W_vshuff_VVR(kd1, kd0, -8));
        const HVX_Vector kd23    = Q6_V_lo_W(Q6_W_vshuff_VVR(kd3, kd2, -8));
        const HVX_Vector kd03    = Q6_V_lo_W(Q6_W_vshuff_VVR(kd23, kd01, -16));
        const HVX_Vector k_d_f32 = Q6_V_lo_W(hvx_vec_f16_to_f32(kd03));
        hvx_vec_store_u(kd_dst, 64u, k_d_f32);
    }
}

static inline HVX_Vector hvx_dot_q8_0_rx4_rem(
        const uint8_t * restrict q_qs,
        const float * restrict   q_d,
        const uint8_t * restrict k_base,
        const size_t             k_stride,
        const size_t             kd_off,
        const uint32_t           n_full,
        const uint32_t           rem) {
    const HVX_Vector * restrict k0   = (const HVX_Vector *) k_base;
    const HVX_Vector * restrict k1   = (const HVX_Vector *) (k_base + k_stride);
    const HVX_Vector * restrict k2   = (const HVX_Vector *) (k_base + k_stride * 2);
    const HVX_Vector * restrict k3   = (const HVX_Vector *) (k_base + k_stride * 3);
    const HVX_Vector            vq   = Q6_V_vand_QV(Q6_Q_vsetq_R(rem * QK8_0), ((const HVX_Vector *) q_qs)[n_full]);

    const HVX_Vector     p0   = Q6_Vw_vrmpy_VbVb(k0[n_full], vq);
    const HVX_Vector     p1   = Q6_Vw_vrmpy_VbVb(k1[n_full], vq);
    const HVX_VectorPair dp01 = Q6_W_vdeal_VVR(p1, p0, -4);
    const HVX_Vector     s01  = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dp01), Q6_V_hi_W(dp01));

    const HVX_Vector     p2   = Q6_Vw_vrmpy_VbVb(k2[n_full], vq);
    const HVX_Vector     p3   = Q6_Vw_vrmpy_VbVb(k3[n_full], vq);
    const HVX_VectorPair dp23 = Q6_W_vdeal_VVR(p3, p2, -4);
    const HVX_Vector     s23  = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dp23), Q6_V_hi_W(dp23));

    const HVX_VectorPair dp03     = Q6_W_vdeal_VVR(s23, s01, -4);
    const HVX_Vector     s03      = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dp03), Q6_V_hi_W(dp03));
    const HVX_VectorPair dp_f     = Q6_W_vdeal_VVR(s03, s03, -4);
    const HVX_Vector     dots_i32 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dp_f), Q6_V_hi_W(dp_f));

    HVX_Vector k_d_f32 = *(const HVX_UVector *) (k_base + kd_off + (size_t) n_full * 64u);
    k_d_f32            = Q6_V_lo_W(Q6_W_vshuff_VVR(k_d_f32, k_d_f32, -64));

    HVX_Vector qd = Q6_V_vand_QV(Q6_Q_vsetq_R(rem * sizeof(float)), *(const HVX_UVector *) (q_d + n_full * 4u));
    qd            = Q6_V_lo_W(Q6_W_vshuff_VVR(qd, qd, -16));
    qd            = Q6_V_lo_W(Q6_W_vshuff_VVR(qd, qd, -32));
    qd            = Q6_V_lo_W(Q6_W_vshuff_VVR(qd, qd, -64));

    return HVX_OP_MUL_F32(Q6_Vsf_equals_Vw(dots_i32), HVX_OP_MUL_F32(qd, k_d_f32));
}

static inline HVX_Vector hvx_dot_q8_0_rx4_full(
        const uint8_t * restrict q_qs,
        const float * restrict   q_d,
        const uint8_t * restrict k_base,
        const size_t             k_stride,
        const size_t             kd_off,
        const uint32_t           n_full) {
    const HVX_Vector * restrict k0    = (const HVX_Vector *) k_base;
    const HVX_Vector * restrict k1    = (const HVX_Vector *) (k_base + k_stride);
    const HVX_Vector * restrict k2    = (const HVX_Vector *) (k_base + k_stride * 2);
    const HVX_Vector * restrict k3    = (const HVX_Vector *) (k_base + k_stride * 3);
    const uint8_t * restrict    kd_p  = k_base + kd_off;
    const HVX_Vector * restrict vq_qs = (const HVX_Vector *) q_qs;

    HVX_Vector acc = Q6_V_vzero();

    for (uint32_t g = 0; g < n_full; ++g) {
        const HVX_Vector vq = vq_qs[g];

        const HVX_Vector     p0   = Q6_Vw_vrmpy_VbVb(k0[g], vq);
        const HVX_Vector     p1   = Q6_Vw_vrmpy_VbVb(k1[g], vq);
        const HVX_VectorPair dp01 = Q6_W_vdeal_VVR(p1, p0, -4);
        const HVX_Vector     s01  = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dp01), Q6_V_hi_W(dp01));

        const HVX_Vector     p2   = Q6_Vw_vrmpy_VbVb(k2[g], vq);
        const HVX_Vector     p3   = Q6_Vw_vrmpy_VbVb(k3[g], vq);
        const HVX_VectorPair dp23 = Q6_W_vdeal_VVR(p3, p2, -4);
        const HVX_Vector     s23  = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dp23), Q6_V_hi_W(dp23));

        const HVX_VectorPair dp03     = Q6_W_vdeal_VVR(s23, s01, -4);
        const HVX_Vector     s03      = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dp03), Q6_V_hi_W(dp03));
        const HVX_VectorPair dp_f     = Q6_W_vdeal_VVR(s03, s03, -4);
        const HVX_Vector     dots_i32 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dp_f), Q6_V_hi_W(dp_f));

        HVX_Vector k_d_f32 = *(const HVX_UVector *) (kd_p + (size_t) g * 64u);
        k_d_f32            = Q6_V_lo_W(Q6_W_vshuff_VVR(k_d_f32, k_d_f32, -64));

        HVX_Vector qd = *(const HVX_UVector *) (q_d + g * 4u);
        qd            = Q6_V_lo_W(Q6_W_vshuff_VVR(qd, qd, -16));
        qd            = Q6_V_lo_W(Q6_W_vshuff_VVR(qd, qd, -32));
        qd            = Q6_V_lo_W(Q6_W_vshuff_VVR(qd, qd, -64));

        const HVX_Vector scales = HVX_OP_MUL_F32(qd, k_d_f32);
        acc = HVX_OP_ADD_F32(acc, HVX_OP_MUL_F32(Q6_Vsf_equals_Vw(dots_i32), scales));
    }

    return acc;
}

static inline HVX_Vector hvx_dot_q8_0_reduce_4x4(HVX_Vector acc) {
    const HVX_VectorPair rp0 = Q6_W_vdeal_VVR(acc, acc, -4);
    const HVX_Vector     rt0 = HVX_OP_ADD_F32(Q6_V_lo_W(rp0), Q6_V_hi_W(rp0));
    const HVX_VectorPair rp1 = Q6_W_vdeal_VVR(rt0, rt0, -4);
    return HVX_OP_ADD_F32(Q6_V_lo_W(rp1), Q6_V_hi_W(rp1));
}

static inline HVX_Vector hvx_dot_q8_0_rx32_full(
        const uint8_t * restrict q_qs,
        const float * restrict   q_d,
        const uint8_t * restrict k_base,
        const size_t             k_stride,
        const size_t             kd_off,
        const uint32_t           n_full,
        const uint32_t           n_rows) {
    HVX_Vector   sums       = Q6_V_vzero();
    const size_t k_stride_4 = k_stride * 4;
    for (uint32_t j = 0; j < n_rows; j += 4) {
        HVX_Vector     sums_x4 = hvx_dot_q8_0_reduce_4x4(hvx_dot_q8_0_rx4_full(q_qs, q_d, k_base, k_stride, kd_off, n_full));
        HVX_VectorPred pred    = Q6_Q_vsetq_R(j * SIZEOF_FP32);
        sums                   = Q6_V_vmux_QVV(pred, sums, sums_x4);
        k_base += k_stride_4;
    }
    return sums;
}

static inline HVX_Vector hvx_dot_q8_0_rx32_rem(
        const uint8_t * restrict q_qs,
        const float * restrict   q_d,
        const uint8_t * restrict k_base,
        const size_t             k_stride,
        const size_t             kd_off,
        const uint32_t           n_full,
        const uint32_t           rem,
        const uint32_t           n_rows) {
    HVX_Vector   sums       = Q6_V_vzero();
    const size_t k_stride_4 = k_stride * 4;
    for (uint32_t j = 0; j < n_rows; j += 4) {
        HVX_Vector     sums_x4 = hvx_dot_q8_0_reduce_4x4(hvx_dot_q8_0_rx4_rem(q_qs, q_d, k_base, k_stride, kd_off, n_full, rem));
        HVX_VectorPred pred    = Q6_Q_vsetq_R(j * SIZEOF_FP32);
        sums                   = Q6_V_vmux_QVV(pred, sums, sums_x4);
        k_base += k_stride_4;
    }
    return sums;
}

static inline void hvx_dot_q8_0_rx4_full_2h(
        const uint8_t * restrict q0_qs,
        const float * restrict   q0_d,
        const uint8_t * restrict q1_qs,
        const float * restrict   q1_d,
        const uint8_t * restrict k_base,
        const size_t             k_stride,
        const size_t             kd_off,
        const uint32_t           n_full,
        HVX_Vector * restrict    acc0_out,
        HVX_Vector * restrict    acc1_out) {
    const HVX_Vector * restrict k0     = (const HVX_Vector *) k_base;
    const HVX_Vector * restrict k1     = (const HVX_Vector *) (k_base + k_stride);
    const HVX_Vector * restrict k2     = (const HVX_Vector *) (k_base + k_stride * 2);
    const HVX_Vector * restrict k3     = (const HVX_Vector *) (k_base + k_stride * 3);
    const uint8_t * restrict    kd_p   = k_base + kd_off;
    const HVX_Vector * restrict vq0_qs = (const HVX_Vector *) q0_qs;
    const HVX_Vector * restrict vq1_qs = (const HVX_Vector *) q1_qs;

    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();

    for (uint32_t g = 0; g < n_full; ++g) {
        const HVX_Vector vq0 = vq0_qs[g];
        const HVX_Vector vq1 = vq1_qs[g];

        const HVX_Vector     vk0    = k0[g];
        const HVX_Vector     vk1    = k1[g];
        const HVX_VectorPair dp01_0 = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(vk1, vq0), Q6_Vw_vrmpy_VbVb(vk0, vq0), -4);
        const HVX_Vector     s01_0  = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dp01_0), Q6_V_hi_W(dp01_0));
        const HVX_VectorPair dp01_1 = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(vk1, vq1), Q6_Vw_vrmpy_VbVb(vk0, vq1), -4);
        const HVX_Vector     s01_1  = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dp01_1), Q6_V_hi_W(dp01_1));

        const HVX_Vector     vk2    = k2[g];
        const HVX_Vector     vk3    = k3[g];
        const HVX_VectorPair dp23_0 = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(vk3, vq0), Q6_Vw_vrmpy_VbVb(vk2, vq0), -4);
        const HVX_Vector     s23_0  = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dp23_0), Q6_V_hi_W(dp23_0));
        const HVX_VectorPair dp23_1 = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(vk3, vq1), Q6_Vw_vrmpy_VbVb(vk2, vq1), -4);
        const HVX_Vector     s23_1  = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dp23_1), Q6_V_hi_W(dp23_1));

        const HVX_VectorPair dp03_0    = Q6_W_vdeal_VVR(s23_0, s01_0, -4);
        const HVX_Vector     s03_0     = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dp03_0), Q6_V_hi_W(dp03_0));
        const HVX_VectorPair dp_f_0    = Q6_W_vdeal_VVR(s03_0, s03_0, -4);
        const HVX_Vector     dots0_i32 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dp_f_0), Q6_V_hi_W(dp_f_0));

        const HVX_VectorPair dp03_1    = Q6_W_vdeal_VVR(s23_1, s01_1, -4);
        const HVX_Vector     s03_1     = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dp03_1), Q6_V_hi_W(dp03_1));
        const HVX_VectorPair dp_f_1    = Q6_W_vdeal_VVR(s03_1, s03_1, -4);
        const HVX_Vector     dots1_i32 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dp_f_1), Q6_V_hi_W(dp_f_1));

        HVX_Vector k_d_f32 = *(const HVX_UVector *) (kd_p + (size_t) g * 64u);
        k_d_f32            = Q6_V_lo_W(Q6_W_vshuff_VVR(k_d_f32, k_d_f32, -64));

        HVX_Vector qd0 = *(const HVX_UVector *) (q0_d + g * 4u);
        qd0            = Q6_V_lo_W(Q6_W_vshuff_VVR(qd0, qd0, -16));
        qd0            = Q6_V_lo_W(Q6_W_vshuff_VVR(qd0, qd0, -32));
        qd0            = Q6_V_lo_W(Q6_W_vshuff_VVR(qd0, qd0, -64));
        acc0           = HVX_OP_ADD_F32(acc0, HVX_OP_MUL_F32(Q6_Vsf_equals_Vw(dots0_i32), HVX_OP_MUL_F32(qd0, k_d_f32)));

        HVX_Vector qd1 = *(const HVX_UVector *) (q1_d + g * 4u);
        qd1            = Q6_V_lo_W(Q6_W_vshuff_VVR(qd1, qd1, -16));
        qd1            = Q6_V_lo_W(Q6_W_vshuff_VVR(qd1, qd1, -32));
        qd1            = Q6_V_lo_W(Q6_W_vshuff_VVR(qd1, qd1, -64));
        acc1           = HVX_OP_ADD_F32(acc1, HVX_OP_MUL_F32(Q6_Vsf_equals_Vw(dots1_i32), HVX_OP_MUL_F32(qd1, k_d_f32)));
    }

    *acc0_out = acc0;
    *acc1_out = acc1;
}

static inline void hvx_dot_q8_0_rx4_rem_2h(
        const uint8_t * restrict q0_qs,
        const float * restrict   q0_d,
        const uint8_t * restrict q1_qs,
        const float * restrict   q1_d,
        const uint8_t * restrict k_base,
        const size_t             k_stride,
        const size_t             kd_off,
        const uint32_t           n_full,
        const uint32_t           rem,
        HVX_Vector * restrict    acc0_out,
        HVX_Vector * restrict    acc1_out) {
    const HVX_Vector * restrict k0   = (const HVX_Vector *) k_base;
    const HVX_Vector * restrict k1   = (const HVX_Vector *) (k_base + k_stride);
    const HVX_Vector * restrict k2   = (const HVX_Vector *) (k_base + k_stride * 2);
    const HVX_Vector * restrict k3   = (const HVX_Vector *) (k_base + k_stride * 3);
    const HVX_VectorPred        q_qs = Q6_Q_vsetq_R(rem * QK8_0);
    const HVX_Vector            vq0  = Q6_V_vand_QV(q_qs, ((const HVX_Vector *) q0_qs)[n_full]);
    const HVX_Vector            vq1  = Q6_V_vand_QV(q_qs, ((const HVX_Vector *) q1_qs)[n_full]);

    const HVX_Vector     vk0    = k0[n_full];
    const HVX_Vector     vk1    = k1[n_full];
    const HVX_VectorPair dp01_0 = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(vk1, vq0), Q6_Vw_vrmpy_VbVb(vk0, vq0), -4);
    const HVX_Vector     s01_0  = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dp01_0), Q6_V_hi_W(dp01_0));
    const HVX_VectorPair dp01_1 = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(vk1, vq1), Q6_Vw_vrmpy_VbVb(vk0, vq1), -4);
    const HVX_Vector     s01_1  = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dp01_1), Q6_V_hi_W(dp01_1));

    const HVX_Vector     vk2    = k2[n_full];
    const HVX_Vector     vk3    = k3[n_full];
    const HVX_VectorPair dp23_0 = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(vk3, vq0), Q6_Vw_vrmpy_VbVb(vk2, vq0), -4);
    const HVX_Vector     s23_0  = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dp23_0), Q6_V_hi_W(dp23_0));
    const HVX_VectorPair dp23_1 = Q6_W_vdeal_VVR(Q6_Vw_vrmpy_VbVb(vk3, vq1), Q6_Vw_vrmpy_VbVb(vk2, vq1), -4);
    const HVX_Vector     s23_1  = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dp23_1), Q6_V_hi_W(dp23_1));

    const HVX_VectorPair dp03_0    = Q6_W_vdeal_VVR(s23_0, s01_0, -4);
    const HVX_Vector     s03_0     = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dp03_0), Q6_V_hi_W(dp03_0));
    const HVX_VectorPair dp_f_0    = Q6_W_vdeal_VVR(s03_0, s03_0, -4);
    const HVX_Vector     dots0_i32 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dp_f_0), Q6_V_hi_W(dp_f_0));

    const HVX_VectorPair dp03_1    = Q6_W_vdeal_VVR(s23_1, s01_1, -4);
    const HVX_Vector     s03_1     = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dp03_1), Q6_V_hi_W(dp03_1));
    const HVX_VectorPair dp_f_1    = Q6_W_vdeal_VVR(s03_1, s03_1, -4);
    const HVX_Vector     dots1_i32 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(dp_f_1), Q6_V_hi_W(dp_f_1));

    HVX_Vector k_d_f32 = *(const HVX_UVector *) (k_base + kd_off + (size_t) n_full * 64u);
    k_d_f32            = Q6_V_lo_W(Q6_W_vshuff_VVR(k_d_f32, k_d_f32, -64));

    const HVX_VectorPred q_qd = Q6_Q_vsetq_R(rem * sizeof(float));

    HVX_Vector qd0 = Q6_V_vand_QV(q_qd, *(const HVX_UVector *) (q0_d + n_full * 4u));
    qd0            = Q6_V_lo_W(Q6_W_vshuff_VVR(qd0, qd0, -16));
    qd0            = Q6_V_lo_W(Q6_W_vshuff_VVR(qd0, qd0, -32));
    qd0            = Q6_V_lo_W(Q6_W_vshuff_VVR(qd0, qd0, -64));
    *acc0_out      = HVX_OP_MUL_F32(Q6_Vsf_equals_Vw(dots0_i32), HVX_OP_MUL_F32(qd0, k_d_f32));

    HVX_Vector qd1 = Q6_V_vand_QV(q_qd, *(const HVX_UVector *) (q1_d + n_full * 4u));
    qd1            = Q6_V_lo_W(Q6_W_vshuff_VVR(qd1, qd1, -16));
    qd1            = Q6_V_lo_W(Q6_W_vshuff_VVR(qd1, qd1, -32));
    qd1            = Q6_V_lo_W(Q6_W_vshuff_VVR(qd1, qd1, -64));
    *acc1_out      = HVX_OP_MUL_F32(Q6_Vsf_equals_Vw(dots1_i32), HVX_OP_MUL_F32(qd1, k_d_f32));
}

static inline void hvx_dot_q8_0_rx32_full_2h(
        const uint8_t * restrict q0_qs,
        const float * restrict   q0_d,
        const uint8_t * restrict q1_qs,
        const float * restrict   q1_d,
        const uint8_t * restrict k_base,
        const size_t             k_stride,
        const size_t             kd_off,
        const uint32_t           n_full,
        const uint32_t           n_rows,
        HVX_Vector * restrict    scores0_out,
        HVX_Vector * restrict    scores1_out) {
    HVX_Vector   sums0      = Q6_V_vzero();
    HVX_Vector   sums1      = Q6_V_vzero();
    const size_t k_stride_4 = k_stride * 4;
    for (uint32_t j = 0; j < n_rows; j += 4) {
        HVX_Vector acc0, acc1;
        hvx_dot_q8_0_rx4_full_2h(q0_qs, q0_d, q1_qs, q1_d, k_base, k_stride, kd_off, n_full, &acc0, &acc1);
        const HVX_VectorPred pred = Q6_Q_vsetq_R(j * SIZEOF_FP32);
        sums0 = Q6_V_vmux_QVV(pred, sums0, hvx_dot_q8_0_reduce_4x4(acc0));
        sums1 = Q6_V_vmux_QVV(pred, sums1, hvx_dot_q8_0_reduce_4x4(acc1));
        k_base += k_stride_4;
    }
    *scores0_out = sums0;
    *scores1_out = sums1;
}

static inline void hvx_dot_q8_0_rx32_rem_2h(
        const uint8_t * restrict q0_qs,
        const float * restrict   q0_d,
        const uint8_t * restrict q1_qs,
        const float * restrict   q1_d,
        const uint8_t * restrict k_base,
        const size_t             k_stride,
        const size_t             kd_off,
        const uint32_t           n_full,
        const uint32_t           rem,
        const uint32_t           n_rows,
        HVX_Vector * restrict    scores0_out,
        HVX_Vector * restrict    scores1_out) {
    HVX_Vector   sums0      = Q6_V_vzero();
    HVX_Vector   sums1      = Q6_V_vzero();
    const size_t k_stride_4 = k_stride * 4;
    for (uint32_t j = 0; j < n_rows; j += 4) {
        HVX_Vector acc0, acc1;
        hvx_dot_q8_0_rx4_rem_2h(q0_qs, q0_d, q1_qs, q1_d, k_base, k_stride, kd_off, n_full, rem, &acc0, &acc1);
        const HVX_VectorPred pred = Q6_Q_vsetq_R(j * SIZEOF_FP32);
        sums0 = Q6_V_vmux_QVV(pred, sums0, hvx_dot_q8_0_reduce_4x4(acc0));
        sums1 = Q6_V_vmux_QVV(pred, sums1, hvx_dot_q8_0_reduce_4x4(acc1));
        k_base += k_stride_4;
    }
    *scores0_out = sums0;
    *scores1_out = sums1;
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
