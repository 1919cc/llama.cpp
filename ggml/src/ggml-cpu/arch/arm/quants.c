#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#include "ggml-quants.h"
#include "ggml-impl.h"
#include "ggml-cpu.h"
#include "simd-mappings.h"

#include "../../quants.h"
#include "../../ggml-cpu-impl.h"

#include <math.h>
#include <string.h>
#include <assert.h>
#include <float.h>
#include <stdlib.h> // for qsort
#include <stdio.h>  // for GGML_ASSERT

#define GROUP_MAX_EPS 1e-15f
#define GROUP_MAX_EPS_IQ3_XXS 1e-8f
#define GROUP_MAX_EPS_IQ2_S 1e-8f
#define GROUP_MAX_EPS_IQ1_M 1e-7f
#define GROUP_MAX_EPS_IQ1_S 1e-12f

#define UNUSED GGML_UNUSED

#if defined(__ARM_NEON)
#define B1(c,s,n)  0x ## n ## c ,  0x ## n ## s
#define B2(c,s,n) B1(c,s,n ## c), B1(c,s,n ## s)
#define B3(c,s,n) B2(c,s,n ## c), B2(c,s,n ## s)
#define B4(c,s,n) B3(c,s,n ## c), B3(c,s,n ## s)
#define B5(c,s,n) B4(c,s,n ## c), B4(c,s,n ## s)
#define B6(c,s,n) B5(c,s,n ## c), B5(c,s,n ## s)
#define B7(c,s,n) B6(c,s,n ## c), B6(c,s,n ## s)
#define B8(c,s  ) B7(c,s,     c), B7(c,s,     s)

// precomputed tables for expanding 8bits to 8 bytes:
static const uint64_t table_b2b_0[1 << 8] = { B8(00, 10) }; // ( b) << 4
#if !defined(__ARM_FEATURE_SVE)
static const uint64_t table_b2b_1[1 << 8] = { B8(10, 00) }; // (!b) << 4
#endif
#endif

void quantize_row_q8_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(QK8_0 == 32);
    assert(k % QK8_0 == 0);
    const int nb = k / QK8_0;

    block_q8_0 * GGML_RESTRICT y = vy;

#if defined(__ARM_NEON)
    for (int i = 0; i < nb; i++) {
        float32x4_t srcv [8];
        float32x4_t asrcv[8];
        float32x4_t amaxv[8];

        for (int j = 0; j < 8; j++) srcv[j]  = vld1q_f32(x + i*32 + 4*j);
        for (int j = 0; j < 8; j++) asrcv[j] = vabsq_f32(srcv[j]);

        for (int j = 0; j < 4; j++) amaxv[2*j] = vmaxq_f32(asrcv[2*j], asrcv[2*j+1]);
        for (int j = 0; j < 2; j++) amaxv[4*j] = vmaxq_f32(amaxv[4*j], amaxv[4*j+2]);
        for (int j = 0; j < 1; j++) amaxv[8*j] = vmaxq_f32(amaxv[8*j], amaxv[8*j+4]);

        const float amax = vmaxvq_f32(amaxv[0]);

        const float d = amax / ((1 << 7) - 1);
        const float id = d ? 1.0f/d : 0.0f;

        y[i].d = GGML_CPU_FP32_TO_FP16(d);

        for (int j = 0; j < 8; j++) {
            const float32x4_t v  = vmulq_n_f32(srcv[j], id);
            const int32x4_t   vi = vcvtnq_s32_f32(v);

            y[i].qs[4*j + 0] = vgetq_lane_s32(vi, 0);
            y[i].qs[4*j + 1] = vgetq_lane_s32(vi, 1);
            y[i].qs[4*j + 2] = vgetq_lane_s32(vi, 2);
            y[i].qs[4*j + 3] = vgetq_lane_s32(vi, 3);
        }
    }
#else
    GGML_UNUSED(nb);
    // scalar
    quantize_row_q8_0_ref(x, y, k);
#endif
}

void quantize_row_q8_1(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK8_1 == 0);
    const int nb = k / QK8_1;

    block_q8_1 * GGML_RESTRICT y = vy;
#if defined(__ARM_NEON)
    for (int i = 0; i < nb; i++) {
        float32x4_t srcv [8];
        float32x4_t asrcv[8];
        float32x4_t amaxv[8];

        for (int j = 0; j < 8; j++) srcv[j]  = vld1q_f32(x + i*32 + 4*j);
        for (int j = 0; j < 8; j++) asrcv[j] = vabsq_f32(srcv[j]);

        for (int j = 0; j < 4; j++) amaxv[2*j] = vmaxq_f32(asrcv[2*j], asrcv[2*j+1]);
        for (int j = 0; j < 2; j++) amaxv[4*j] = vmaxq_f32(amaxv[4*j], amaxv[4*j+2]);
        for (int j = 0; j < 1; j++) amaxv[8*j] = vmaxq_f32(amaxv[8*j], amaxv[8*j+4]);

        const float amax = vmaxvq_f32(amaxv[0]);

        const float d = amax / ((1 << 7) - 1);
        const float id = d ? 1.0f/d : 0.0f;

        y[i].d = GGML_CPU_FP32_TO_FP16(d);

        int32x4_t accv = vdupq_n_s32(0);

        for (int j = 0; j < 8; j++) {
            const float32x4_t v  = vmulq_n_f32(srcv[j], id);
            const int32x4_t   vi = vcvtnq_s32_f32(v);

            y[i].qs[4*j + 0] = vgetq_lane_s32(vi, 0);
            y[i].qs[4*j + 1] = vgetq_lane_s32(vi, 1);
            y[i].qs[4*j + 2] = vgetq_lane_s32(vi, 2);
            y[i].qs[4*j + 3] = vgetq_lane_s32(vi, 3);

            accv = vaddq_s32(accv, vi);
        }

        y[i].s = GGML_CPU_FP32_TO_FP16(d * vaddvq_s32(accv));
    }
#else
    GGML_UNUSED(nb);
    // scalar
    quantize_row_q8_1_ref(x, y, k);
#endif
}

// placeholder implementation for Apple targets
void quantize_row_q8_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q8_K_ref(x, y, k);
}

//===================================== Dot products =================================

void ggml_vec_dot_q1_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK1_0;  // 128
    const int nb = n / qk;

    assert(n % qk == 0);
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q1_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

#if defined(__ARM_NEON)
    static const uint8_t k_idx0[16] = {  0,  0,  0,  0,  0,  0,  0,  0,   1,  1,  1,  1,  1,  1,  1,  1 };
    static const uint8_t k_idx1[16] = {  2,  2,  2,  2,  2,  2,  2,  2,   3,  3,  3,  3,  3,  3,  3,  3 };
    static const uint8_t k_idx2[16] = {  4,  4,  4,  4,  4,  4,  4,  4,   5,  5,  5,  5,  5,  5,  5,  5 };
    static const uint8_t k_idx3[16] = {  6,  6,  6,  6,  6,  6,  6,  6,   7,  7,  7,  7,  7,  7,  7,  7 };
    static const uint8_t k_idx4[16] = {  8,  8,  8,  8,  8,  8,  8,  8,   9,  9,  9,  9,  9,  9,  9,  9 };
    static const uint8_t k_idx5[16] = { 10, 10, 10, 10, 10, 10, 10, 10,  11, 11, 11, 11, 11, 11, 11, 11 };
    static const uint8_t k_idx6[16] = { 12, 12, 12, 12, 12, 12, 12, 12,  13, 13, 13, 13, 13, 13, 13, 13 };
    static const uint8_t k_idx7[16] = { 14, 14, 14, 14, 14, 14, 14, 14,  15, 15, 15, 15, 15, 15, 15, 15 };
    static const uint8_t k_bmask[16] = { 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128 };

    const uint8x16_t idx0   = vld1q_u8(k_idx0);
    const uint8x16_t idx1   = vld1q_u8(k_idx1);
    const uint8x16_t idx2   = vld1q_u8(k_idx2);
    const uint8x16_t idx3   = vld1q_u8(k_idx3);
    const uint8x16_t idx4   = vld1q_u8(k_idx4);
    const uint8x16_t idx5   = vld1q_u8(k_idx5);
    const uint8x16_t idx6   = vld1q_u8(k_idx6);
    const uint8x16_t idx7   = vld1q_u8(k_idx7);
    const uint8x16_t bmask  = vld1q_u8(k_bmask);
    const uint8x16_t one_u8 = vdupq_n_u8(1);

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_q1_0 * GGML_RESTRICT vx0 = vx;
        const block_q1_0 * GGML_RESTRICT vx1 = (const block_q1_0 *) ((const uint8_t *) vx + bx);
        const block_q8_0 * GGML_RESTRICT vy0 = vy;
        const block_q8_0 * GGML_RESTRICT vy1 = (const block_q8_0 *) ((const uint8_t *) vy + by);

        float32x4_t sumv0 = vdupq_n_f32(0.0f);
        float32x4_t sumv1 = vdupq_n_f32(0.0f);

        for (int i = 0; i < nb; i++) {
            const uint8x16_t raw0 = vld1q_u8(vx0[i].qs);
            const uint8x16_t raw1 = vld1q_u8(vx1[i].qs);
            const uint8x16_t zip0 = vzip1q_u8(raw0, raw1);
            const uint8x16_t zip1 = vzip2q_u8(raw0, raw1);
            const block_q8_0 * GGML_RESTRICT yb0 = &vy0[i * 4];
            const block_q8_0 * GGML_RESTRICT yb1 = &vy1[i * 4];

            const float neg_dx0 = -GGML_CPU_FP16_TO_FP32(vx0[i].d);
            const float neg_dx1 = -GGML_CPU_FP16_TO_FP32(vx1[i].d);
            const float32x4_t v_dx = vld1q_f32(((const float[4]) { neg_dx0, neg_dx0, neg_dx1, neg_dx1 }));

            int32x4_t acc0 = vdupq_n_s32(0);
            int32x4_t acc1 = vdupq_n_s32(0);
            int32x4_t acc2 = vdupq_n_s32(0);
            int32x4_t acc3 = vdupq_n_s32(0);

#define Q1_0_SMMLA_16(acc, zvec, id_a, id_b, py0, py1) do { \
                const int8x16_t _xa = vreinterpretq_s8_u8(vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8((zvec), (id_a)), bmask), one_u8)); \
                const int8x16_t _xb = vreinterpretq_s8_u8(vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8((zvec), (id_b)), bmask), one_u8)); \
                const int64x2_t _y0 = vreinterpretq_s64_s8(vld1q_s8((py0))); \
                const int64x2_t _y1 = vreinterpretq_s64_s8(vld1q_s8((py1))); \
                (acc) = vmmlaq_s32((acc), _xa, vreinterpretq_s8_s64(vtrn1q_s64(_y0, _y1))); \
                (acc) = vmmlaq_s32((acc), _xb, vreinterpretq_s8_s64(vtrn2q_s64(_y0, _y1))); \
            } while (0)

            Q1_0_SMMLA_16(acc0, zip0, idx0, idx1, yb0[0].qs +  0, yb1[0].qs +  0);
            Q1_0_SMMLA_16(acc0, zip0, idx2, idx3, yb0[0].qs + 16, yb1[0].qs + 16);
            Q1_0_SMMLA_16(acc1, zip0, idx4, idx5, yb0[1].qs +  0, yb1[1].qs +  0);
            Q1_0_SMMLA_16(acc1, zip0, idx6, idx7, yb0[1].qs + 16, yb1[1].qs + 16);
            Q1_0_SMMLA_16(acc2, zip1, idx0, idx1, yb0[2].qs +  0, yb1[2].qs +  0);
            Q1_0_SMMLA_16(acc2, zip1, idx2, idx3, yb0[2].qs + 16, yb1[2].qs + 16);
            Q1_0_SMMLA_16(acc3, zip1, idx4, idx5, yb0[3].qs +  0, yb1[3].qs +  0);
            Q1_0_SMMLA_16(acc3, zip1, idx6, idx7, yb0[3].qs + 16, yb1[3].qs + 16);

#undef Q1_0_SMMLA_16

            const float dy0_0 = GGML_CPU_FP16_TO_FP32(yb0[0].d);
            const float dy1_0 = GGML_CPU_FP16_TO_FP32(yb1[0].d);
            const float dy0_1 = GGML_CPU_FP16_TO_FP32(yb0[1].d);
            const float dy1_1 = GGML_CPU_FP16_TO_FP32(yb1[1].d);
            const float dy0_2 = GGML_CPU_FP16_TO_FP32(yb0[2].d);
            const float dy1_2 = GGML_CPU_FP16_TO_FP32(yb1[2].d);
            const float dy0_3 = GGML_CPU_FP16_TO_FP32(yb0[3].d);
            const float dy1_3 = GGML_CPU_FP16_TO_FP32(yb1[3].d);

            float32x4_t a0 = vmulq_f32(vcvtq_f32_s32(acc0), vld1q_f32(((const float[4]) { dy0_0, dy1_0, dy0_0, dy1_0 })));
            float32x4_t a1 = vmulq_f32(vcvtq_f32_s32(acc1), vld1q_f32(((const float[4]) { dy0_1, dy1_1, dy0_1, dy1_1 })));
            a0 = vfmaq_f32(a0, vcvtq_f32_s32(acc2), vld1q_f32(((const float[4]) { dy0_2, dy1_2, dy0_2, dy1_2 })));
            a1 = vfmaq_f32(a1, vcvtq_f32_s32(acc3), vld1q_f32(((const float[4]) { dy0_3, dy1_3, dy0_3, dy1_3 })));

            sumv0 = vfmaq_f32(sumv0, a0, v_dx);
            sumv1 = vfmaq_f32(sumv1, a1, v_dx);
        }

        sumv0 = vaddq_f32(sumv0, sumv1);
        const float32x4_t sumv_rot = vextq_f32(sumv0, sumv0, 2);
        const float32x4_t sumv_out = vzip1q_f32(sumv0, sumv_rot);

        vst1_f32(s,      vget_low_f32(sumv_out));
        vst1_f32(s + bs, vget_high_f32(sumv_out));
        return;
    }
#endif

    float32x4_t sumv0 = vdupq_n_f32(0.0f);
    float32x4_t sumv1 = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        // vtstq_u8 | 1 yields -1 for bit=1 and +1 for bit=0 (exact negative of signs); negate d0 to restore sign
        const float neg_d0 = -GGML_CPU_FP16_TO_FP32(x[i].d);
        const uint8x16_t raw = vld1q_u8(x[i].qs);
        const block_q8_0 * GGML_RESTRICT yb = &y[i * 4];

        const int8x16_t s0 = vreinterpretq_s8_u8(vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8(raw, idx0), bmask), one_u8));
        const int8x16_t s1 = vreinterpretq_s8_u8(vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8(raw, idx1), bmask), one_u8));
        const int8x16_t s2 = vreinterpretq_s8_u8(vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8(raw, idx2), bmask), one_u8));
        const int8x16_t s3 = vreinterpretq_s8_u8(vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8(raw, idx3), bmask), one_u8));
        const int8x16_t s4 = vreinterpretq_s8_u8(vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8(raw, idx4), bmask), one_u8));
        const int8x16_t s5 = vreinterpretq_s8_u8(vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8(raw, idx5), bmask), one_u8));
        const int8x16_t s6 = vreinterpretq_s8_u8(vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8(raw, idx6), bmask), one_u8));
        const int8x16_t s7 = vreinterpretq_s8_u8(vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8(raw, idx7), bmask), one_u8));

        const int32x4_t p0 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), s0, vld1q_s8(yb[0].qs)), s1, vld1q_s8(yb[0].qs + 16));
        const int32x4_t p1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), s2, vld1q_s8(yb[1].qs)), s3, vld1q_s8(yb[1].qs + 16));
        const int32x4_t p2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), s4, vld1q_s8(yb[2].qs)), s5, vld1q_s8(yb[2].qs + 16));
        const int32x4_t p3 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), s6, vld1q_s8(yb[3].qs)), s7, vld1q_s8(yb[3].qs + 16));

        float32x4_t a0 = vmulq_n_f32(vcvtq_f32_s32(p0), GGML_CPU_FP16_TO_FP32(yb[0].d));
        float32x4_t a1 = vmulq_n_f32(vcvtq_f32_s32(p1), GGML_CPU_FP16_TO_FP32(yb[1].d));
        a0 = vmlaq_n_f32(a0, vcvtq_f32_s32(p2), GGML_CPU_FP16_TO_FP32(yb[2].d));
        a1 = vmlaq_n_f32(a1, vcvtq_f32_s32(p3), GGML_CPU_FP16_TO_FP32(yb[3].d));

        sumv0 = vmlaq_n_f32(sumv0, a0, neg_d0);
        sumv1 = vmlaq_n_f32(sumv1, a1, neg_d0);
    }

    *s = vaddvq_f32(vaddq_f32(sumv0, sumv1));
#else
    UNUSED(nb);
    UNUSED(x);
    UNUSED(y);
    ggml_vec_dot_q1_0_q8_0_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_q2_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK2_0;
    const int nb = n / qk;

    assert(n % qk == 0);
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q2_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

#if defined(__ARM_NEON)
    const uint8x16_t mask2 = vdupq_n_u8(0x03);
    const int8x16_t  one   = vdupq_n_s8(1);

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_q2_0 * GGML_RESTRICT vx0 = vx;
        const block_q2_0 * GGML_RESTRICT vx1 = (const block_q2_0 *) ((const uint8_t *) vx + bx);
        const block_q8_0 * GGML_RESTRICT vy0 = vy;
        const block_q8_0 * GGML_RESTRICT vy1 = (const block_q8_0 *) ((const uint8_t *) vy + by);

        float32x4_t sumv0 = vdupq_n_f32(0.0f);
        float32x4_t sumv1 = vdupq_n_f32(0.0f);

        for (int i = 0; i < nb; i++) {
            // Interleave (vx0, vx1) 32-bit words and (byte, byte >> 4) so 2-bit codes match UZP-deinterleaved Q8_0 lanes without LD4
            const uint32x4_t raw0 = vreinterpretq_u32_u8(vld1q_u8(vx0[i].qs));
            const uint32x4_t raw1 = vreinterpretq_u32_u8(vld1q_u8(vx1[i].qs));

            const uint8x16_t p01    = vreinterpretq_u8_u32(vzip1q_u32(raw0, raw1));
            const uint8x16_t p23    = vreinterpretq_u8_u32(vzip2q_u32(raw0, raw1));
            const uint8x16_t p01_s4 = vshrq_n_u8(p01, 4);
            const uint8x16_t p23_s4 = vshrq_n_u8(p23, 4);

            const uint8x16_t z0 = vzip1q_u8(p01, p01_s4);
            const uint8x16_t z1 = vzip2q_u8(p01, p01_s4);
            const uint8x16_t z2 = vzip1q_u8(p23, p23_s4);
            const uint8x16_t z3 = vzip2q_u8(p23, p23_s4);

            const block_q8_0 * GGML_RESTRICT yb0 = &vy0[i * 2];
            const block_q8_0 * GGML_RESTRICT yb1 = &vy1[i * 2];

            const int8x16_t y0_0l = vld1q_s8(yb0[0].qs);
            const int8x16_t y0_0h = vld1q_s8(yb0[0].qs + 16);
            const int8x16_t y1_0l = vld1q_s8(yb1[0].qs);
            const int8x16_t y1_0h = vld1q_s8(yb1[0].qs + 16);

            int32x4_t acc0 = vdupq_n_s32(0);
            acc0 = vmmlaq_s32(acc0, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(z0, mask2)), one),                vuzp1q_s8(y0_0l, y1_0l));
            acc0 = vmmlaq_s32(acc0, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(z0, 2), mask2)), one), vuzp2q_s8(y0_0l, y1_0l));
            acc0 = vmmlaq_s32(acc0, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(z1, mask2)), one),                vuzp1q_s8(y0_0h, y1_0h));
            acc0 = vmmlaq_s32(acc0, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(z1, 2), mask2)), one), vuzp2q_s8(y0_0h, y1_0h));

            const int8x16_t y0_1l = vld1q_s8(yb0[1].qs);
            const int8x16_t y0_1h = vld1q_s8(yb0[1].qs + 16);
            const int8x16_t y1_1l = vld1q_s8(yb1[1].qs);
            const int8x16_t y1_1h = vld1q_s8(yb1[1].qs + 16);

            int32x4_t acc1 = vdupq_n_s32(0);
            acc1 = vmmlaq_s32(acc1, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(z2, mask2)), one),                vuzp1q_s8(y0_1l, y1_1l));
            acc1 = vmmlaq_s32(acc1, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(z2, 2), mask2)), one), vuzp2q_s8(y0_1l, y1_1l));
            acc1 = vmmlaq_s32(acc1, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(z3, mask2)), one),                vuzp1q_s8(y0_1h, y1_1h));
            acc1 = vmmlaq_s32(acc1, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(z3, 2), mask2)), one), vuzp2q_s8(y0_1h, y1_1h));

            const float dx0   = GGML_CPU_FP16_TO_FP32(vx0[i].d);
            const float dx1   = GGML_CPU_FP16_TO_FP32(vx1[i].d);
            const float dy0_0 = GGML_CPU_FP16_TO_FP32(yb0[0].d);
            const float dy1_0 = GGML_CPU_FP16_TO_FP32(yb1[0].d);
            const float dy0_1 = GGML_CPU_FP16_TO_FP32(yb0[1].d);
            const float dy1_1 = GGML_CPU_FP16_TO_FP32(yb1[1].d);

            const float32x4_t v_dx  = vcombine_f32(vdup_n_f32(dx0), vdup_n_f32(dx1));
            const float32x2_t dy0_p = vset_lane_f32(dy1_0, vdup_n_f32(dy0_0), 1);
            const float32x2_t dy1_p = vset_lane_f32(dy1_1, vdup_n_f32(dy0_1), 1);

            sumv0 = vfmaq_f32(sumv0, vmulq_f32(vcvtq_f32_s32(acc0), vcombine_f32(dy0_p, dy0_p)), v_dx);
            sumv1 = vfmaq_f32(sumv1, vmulq_f32(vcvtq_f32_s32(acc1), vcombine_f32(dy1_p, dy1_p)), v_dx);
        }

        sumv0 = vaddq_f32(sumv0, sumv1);
        const float32x4_t sumv_rot = vextq_f32(sumv0, sumv0, 2);
        const float32x4_t sumv_out = vzip1q_f32(sumv0, sumv_rot);

        vst1_f32(s,      vget_low_f32(sumv_out));
        vst1_f32(s + bs, vget_high_f32(sumv_out));
        return;
    }
#endif

#if defined(__aarch64__)
    float32x4_t sumv0 = vdupq_n_f32(0.0f);
    float32x4_t sumv1 = vdupq_n_f32(0.0f);
    float32x4_t sumv2 = vdupq_n_f32(0.0f);
    float32x4_t sumv3 = vdupq_n_f32(0.0f);

    int i = 0;
    for (; i + 1 < nb; i += 2) {
        const uint8x16_t raw0   = vld1q_u8(x[i + 0].qs);
        const uint8x16_t raw1   = vld1q_u8(x[i + 1].qs);
        const uint8x16_t raw0_4 = vshrq_n_u8(raw0, 4);
        const uint8x16_t raw1_4 = vshrq_n_u8(raw1, 4);

        const uint8x16_t z00 = vzip1q_u8(raw0, raw0_4);
        const uint8x16_t z01 = vzip2q_u8(raw0, raw0_4);
        const uint8x16_t z10 = vzip1q_u8(raw1, raw1_4);
        const uint8x16_t z11 = vzip2q_u8(raw1, raw1_4);

        const block_q8_0 * GGML_RESTRICT yb = &y[i * 2];

        const int8x16_t y0l = vld1q_s8(yb[0].qs);
        const int8x16_t y0h = vld1q_s8(yb[0].qs + 16);
        const int8x16_t y1l = vld1q_s8(yb[1].qs);
        const int8x16_t y1h = vld1q_s8(yb[1].qs + 16);
        const int8x16_t y2l = vld1q_s8(yb[2].qs);
        const int8x16_t y2h = vld1q_s8(yb[2].qs + 16);
        const int8x16_t y3l = vld1q_s8(yb[3].qs);
        const int8x16_t y3h = vld1q_s8(yb[3].qs + 16);

        const int32x4_t p0 = ggml_vdotq_s32(
            ggml_vdotq_s32(vdupq_n_s32(0), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(z00, mask2)), one), vuzp1q_s8(y0l, y0h)),
            vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(z00, 2), mask2)), one), vuzp2q_s8(y0l, y0h));
        const int32x4_t p1 = ggml_vdotq_s32(
            ggml_vdotq_s32(vdupq_n_s32(0), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(z01, mask2)), one), vuzp1q_s8(y1l, y1h)),
            vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(z01, 2), mask2)), one), vuzp2q_s8(y1l, y1h));
        const int32x4_t p2 = ggml_vdotq_s32(
            ggml_vdotq_s32(vdupq_n_s32(0), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(z10, mask2)), one), vuzp1q_s8(y2l, y2h)),
            vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(z10, 2), mask2)), one), vuzp2q_s8(y2l, y2h));
        const int32x4_t p3 = ggml_vdotq_s32(
            ggml_vdotq_s32(vdupq_n_s32(0), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(z11, mask2)), one), vuzp1q_s8(y3l, y3h)),
            vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(z11, 2), mask2)), one), vuzp2q_s8(y3l, y3h));

        const float dx0 = GGML_CPU_FP16_TO_FP32(x[i + 0].d);
        const float dx1 = GGML_CPU_FP16_TO_FP32(x[i + 1].d);

        sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(p0), dx0 * GGML_CPU_FP16_TO_FP32(yb[0].d));
        sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(p1), dx0 * GGML_CPU_FP16_TO_FP32(yb[1].d));
        sumv2 = vmlaq_n_f32(sumv2, vcvtq_f32_s32(p2), dx1 * GGML_CPU_FP16_TO_FP32(yb[2].d));
        sumv3 = vmlaq_n_f32(sumv3, vcvtq_f32_s32(p3), dx1 * GGML_CPU_FP16_TO_FP32(yb[3].d));
    }
    for (; i < nb; ++i) {
        const uint8x16_t raw   = vld1q_u8(x[i].qs);
        const uint8x16_t raw_4 = vshrq_n_u8(raw, 4);
        const uint8x16_t z0    = vzip1q_u8(raw, raw_4);
        const uint8x16_t z1    = vzip2q_u8(raw, raw_4);
        const block_q8_0 * GGML_RESTRICT yb = &y[i * 2];

        const int8x16_t y0l = vld1q_s8(yb[0].qs);
        const int8x16_t y0h = vld1q_s8(yb[0].qs + 16);
        const int8x16_t y1l = vld1q_s8(yb[1].qs);
        const int8x16_t y1h = vld1q_s8(yb[1].qs + 16);

        const int32x4_t p0 = ggml_vdotq_s32(
            ggml_vdotq_s32(vdupq_n_s32(0), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(z0, mask2)), one), vuzp1q_s8(y0l, y0h)),
            vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(z0, 2), mask2)), one), vuzp2q_s8(y0l, y0h));
        const int32x4_t p1 = ggml_vdotq_s32(
            ggml_vdotq_s32(vdupq_n_s32(0), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(z1, mask2)), one), vuzp1q_s8(y1l, y1h)),
            vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(z1, 2), mask2)), one), vuzp2q_s8(y1l, y1h));

        const float dx = GGML_CPU_FP16_TO_FP32(x[i].d);
        sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(p0), dx * GGML_CPU_FP16_TO_FP32(yb[0].d));
        sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(p1), dx * GGML_CPU_FP16_TO_FP32(yb[1].d));
    }

    *s = vaddvq_f32(vaddq_f32(vaddq_f32(sumv0, sumv1), vaddq_f32(sumv2, sumv3)));
#else
    float32x4_t sumv0 = vdupq_n_f32(0.0f);
    float32x4_t sumv1 = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);
        const uint8x16_t raw = vld1q_u8(x[i].qs);
        const block_q8_0 * GGML_RESTRICT yb = &y[i * 2];

        const int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask2)), one);
        const int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 2), mask2)), one);
        const int8x16_t w2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 4), mask2)), one);
        const int8x16_t w3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 6)), one);

        const int8x8x4_t y0 = vld4_s8(yb[0].qs);
        const int8x8x4_t y1 = vld4_s8(yb[1].qs);

        int32x4_t p0 = ggml_vdotq_s32(vdupq_n_s32(0), w0, vcombine_s8(y0.val[0], y1.val[0]));
        p0           = ggml_vdotq_s32(p0,             w1, vcombine_s8(y0.val[1], y1.val[1]));
        int32x4_t p1 = ggml_vdotq_s32(vdupq_n_s32(0), w2, vcombine_s8(y0.val[2], y1.val[2]));
        p1           = ggml_vdotq_s32(p1,             w3, vcombine_s8(y0.val[3], y1.val[3]));

        const float32x4_t sc = vcombine_f32(
            vdup_n_f32(d0 * GGML_CPU_FP16_TO_FP32(yb[0].d)),
            vdup_n_f32(d0 * GGML_CPU_FP16_TO_FP32(yb[1].d)));

        sumv0 = vfmaq_f32(sumv0, vcvtq_f32_s32(p0), sc);
        sumv1 = vfmaq_f32(sumv1, vcvtq_f32_s32(p1), sc);
    }

    *s = vaddvq_f32(vaddq_f32(sumv0, sumv1));
#endif
#else
    UNUSED(nb);
    UNUSED(x);
    UNUSED(y);
    ggml_vec_dot_q2_0_q8_0_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_q4_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    assert(n % qk == 0);
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_q4_0 * GGML_RESTRICT vx0 = vx;
        const block_q4_0 * GGML_RESTRICT vx1 = (const block_q4_0 *) ((const uint8_t *) vx + bx);
        const block_q8_0 * GGML_RESTRICT vy0 = vy;
        const block_q8_0 * GGML_RESTRICT vy1 = (const block_q8_0 *) ((const uint8_t *) vy + by);

        const uint8x16_t m4b = vdupq_n_u8(0x0F);
        const int8x16_t  s8b = vdupq_n_s8(0x8);

        float32x4_t sumv0 = vdupq_n_f32(0.0f);
        float32x4_t sumv1 = vdupq_n_f32(0.0f);

        int i = 0;
        for (; i + 1 < nb; i += 2) {
            for (int k = 0; k < 2; ++k) {
                const block_q4_0 * GGML_RESTRICT b_x0 = &vx0[i + k];
                const block_q4_0 * GGML_RESTRICT b_x1 = &vx1[i + k];
                const block_q8_0 * GGML_RESTRICT b_y0 = &vy0[i + k];
                const block_q8_0 * GGML_RESTRICT b_y1 = &vy1[i + k];

                const uint8x16_t v0_0 = vld1q_u8(b_x0->qs);
                const uint8x16_t v0_1 = vld1q_u8(b_x1->qs);

                const uint8x16_t p0 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(v0_0), vreinterpretq_u64_u8(v0_1)));
                const uint8x16_t p1 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(v0_0), vreinterpretq_u64_u8(v0_1)));

                const int8x16_t l0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8  (p0, m4b)), s8b);
                const int8x16_t l1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8  (p1, m4b)), s8b);
                const int8x16_t l2 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)),   s8b);
                const int8x16_t l3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)),   s8b);

                const int8x16_t y0_l = vld1q_s8(b_y0->qs);
                const int8x16_t y0_h = vld1q_s8(b_y0->qs + 16);
                const int8x16_t y1_l = vld1q_s8(b_y1->qs);
                const int8x16_t y1_h = vld1q_s8(b_y1->qs + 16);

                const int8x16_t r0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));
                const int8x16_t r1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));
                const int8x16_t r2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));
                const int8x16_t r3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                uint16x4_t hd_u = vdup_n_u16(b_x0->d);
                hd_u = vset_lane_u16(b_x1->d, hd_u, 1);
                hd_u = vset_lane_u16(b_y0->d, hd_u, 2);
                hd_u = vset_lane_u16(b_y1->d, hd_u, 3);
                const float32x4_t fd    = vcvt_f32_f16(vreinterpret_f16_u16(hd_u));
                const float32x4_t scale = vmulq_f32(vzip1q_f32(fd, fd), vcombine_f32(vget_high_f32(fd), vget_high_f32(fd)));
#else
                const float dx0 = GGML_CPU_FP16_TO_FP32(b_x0->d);
                const float dx1 = GGML_CPU_FP16_TO_FP32(b_x1->d);
                const float dy0 = GGML_CPU_FP16_TO_FP32(b_y0->d);
                const float dy1 = GGML_CPU_FP16_TO_FP32(b_y1->d);
                const float32_t _scale[4] = { dx0 * dy0, dx0 * dy1, dx1 * dy0, dx1 * dy1 };
                const float32x4_t scale = vld1q_f32(_scale);
#endif

                int32x4_t acc_a = vmmlaq_s32(vdupq_n_s32(0), l0, r0);
                int32x4_t acc_b = vmmlaq_s32(vdupq_n_s32(0), l2, r2);
                acc_a = vmmlaq_s32(acc_a, l1, r1);
                acc_b = vmmlaq_s32(acc_b, l3, r3);
                if (k == 0) {
                    sumv0 = vmlaq_f32(sumv0, vcvtq_f32_s32(vaddq_s32(acc_a, acc_b)), scale);
                } else {
                    sumv1 = vmlaq_f32(sumv1, vcvtq_f32_s32(vaddq_s32(acc_a, acc_b)), scale);
                }
            }
        }
        for (; i < nb; ++i) {
            const block_q4_0 * GGML_RESTRICT b_x0 = &vx0[i];
            const block_q4_0 * GGML_RESTRICT b_x1 = &vx1[i];
            const block_q8_0 * GGML_RESTRICT b_y0 = &vy0[i];
            const block_q8_0 * GGML_RESTRICT b_y1 = &vy1[i];

            const uint8x16_t v0_0 = vld1q_u8(b_x0->qs);
            const uint8x16_t v0_1 = vld1q_u8(b_x1->qs);

            const uint8x16_t p0 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(v0_0), vreinterpretq_u64_u8(v0_1)));
            const uint8x16_t p1 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(v0_0), vreinterpretq_u64_u8(v0_1)));

            const int8x16_t l0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8  (p0, m4b)), s8b);
            const int8x16_t l1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8  (p1, m4b)), s8b);
            const int8x16_t l2 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)),   s8b);
            const int8x16_t l3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)),   s8b);

            const int8x16_t y0_l = vld1q_s8(b_y0->qs);
            const int8x16_t y0_h = vld1q_s8(b_y0->qs + 16);
            const int8x16_t y1_l = vld1q_s8(b_y1->qs);
            const int8x16_t y1_h = vld1q_s8(b_y1->qs + 16);

            const int8x16_t r0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));
            const int8x16_t r1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));
            const int8x16_t r2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));
            const int8x16_t r3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            uint16x4_t hd_u = vdup_n_u16(b_x0->d);
            hd_u = vset_lane_u16(b_x1->d, hd_u, 1);
            hd_u = vset_lane_u16(b_y0->d, hd_u, 2);
            hd_u = vset_lane_u16(b_y1->d, hd_u, 3);
            const float32x4_t fd    = vcvt_f32_f16(vreinterpret_f16_u16(hd_u));
            const float32x4_t scale = vmulq_f32(vzip1q_f32(fd, fd), vcombine_f32(vget_high_f32(fd), vget_high_f32(fd)));
#else
            const float dx0 = GGML_CPU_FP16_TO_FP32(b_x0->d);
            const float dx1 = GGML_CPU_FP16_TO_FP32(b_x1->d);
            const float dy0 = GGML_CPU_FP16_TO_FP32(b_y0->d);
            const float dy1 = GGML_CPU_FP16_TO_FP32(b_y1->d);
            const float32_t _scale[4] = { dx0 * dy0, dx0 * dy1, dx1 * dy0, dx1 * dy1 };
            const float32x4_t scale = vld1q_f32(_scale);
#endif

            int32x4_t acc_a = vmmlaq_s32(vdupq_n_s32(0), l0, r0);
            int32x4_t acc_b = vmmlaq_s32(vdupq_n_s32(0), l2, r2);
            acc_a = vmmlaq_s32(acc_a, l1, r1);
            acc_b = vmmlaq_s32(acc_b, l3, r3);
            sumv0 = vmlaq_f32(sumv0, vcvtq_f32_s32(vaddq_s32(acc_a, acc_b)), scale);
        }

        sumv0 = vaddq_f32(sumv0, sumv1);
        float32x4_t sumv2 = vextq_f32 (sumv0, sumv0, 2);
        float32x4_t sumv3 = vzip1q_f32(sumv0, sumv2);

        vst1_f32(s,      vget_low_f32 (sumv3));
        vst1_f32(s + bs, vget_high_f32(sumv3));

        return;
    }
#endif

    int ib = 0;
    float sumf = 0;

#if defined(__ARM_FEATURE_SVE)
    svfloat32_t sumv0 = svdup_n_f32(0.0f);
    svfloat32_t sumv1 = svdup_n_f32(0.0f);

    const int vector_length = ggml_cpu_get_sve_cnt()*8;

    // VLA Implementation using switch case
    switch (vector_length) {
        case 128:
            {
                // predicate for activating higher lanes for 4 float32 elements
                const svbool_t ph4 = svptrue_pat_b32(SV_VL4);

                for (; ib + 1 < nb; ib += 2) {
                    const block_q4_0 * GGML_RESTRICT x0 = &x[ib + 0];
                    const block_q4_0 * GGML_RESTRICT x1 = &x[ib + 1];
                    const block_q8_0 * GGML_RESTRICT y0 = &y[ib + 0];
                    const block_q8_0 * GGML_RESTRICT y1 = &y[ib + 1];

                    // load x
                    const svuint8_t qx0r = svld1rq_u8(svptrue_b8(), x0->qs);
                    const svuint8_t qx1r = svld1rq_u8(svptrue_b8(), x1->qs);

                    // 4-bit -> 8-bit
                    const svint8_t qx0l = svreinterpret_s8_u8(svand_n_u8_m(svptrue_b8(), qx0r, 0x0F));
                    const svint8_t qx0h = svreinterpret_s8_u8(svlsr_n_u8_m(svptrue_b8(), qx0r, 0x04));
                    const svint8_t qx1l = svreinterpret_s8_u8(svand_n_u8_m(svptrue_b8(), qx1r, 0x0F));
                    const svint8_t qx1h = svreinterpret_s8_u8(svlsr_n_u8_m(svptrue_b8(), qx1r, 0x04));

                    // sub 8
                    const svint8_t qx0ls = svsub_n_s8_x(svptrue_b8(), qx0h, 8);
                    const svint8_t qx0hs = svsub_n_s8_x(svptrue_b8(), qx0l, 8);
                    const svint8_t qx1ls = svsub_n_s8_x(svptrue_b8(), qx1h, 8);
                    const svint8_t qx1hs = svsub_n_s8_x(svptrue_b8(), qx1l, 8);

                    // load y
                    const svint8_t qy0h = svld1_s8(svptrue_b8(), y0->qs);
                    const svint8_t qy0l = svld1_s8(svptrue_b8(), y0->qs + 16);
                    const svint8_t qy1h = svld1_s8(svptrue_b8(), y1->qs);
                    const svint8_t qy1l = svld1_s8(svptrue_b8(), y1->qs + 16);

                    // dot product
                    sumv0 = svmla_n_f32_x(ph4, sumv0, svcvt_f32_s32_x(ph4, svadd_x(ph4,
                                    svdot_s32(svdup_n_s32(0), qx0ls, qy0l),
                                    svdot_s32(svdup_n_s32(0), qx0hs, qy0h))), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d));
                    sumv1 = svmla_n_f32_x(ph4, sumv1, svcvt_f32_s32_x(ph4, svadd_x(ph4,
                                    svdot_s32(svdup_n_s32(0), qx1ls, qy1l),
                                    svdot_s32(svdup_n_s32(0), qx1hs, qy1h))), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d));
                }

                sumf = svaddv_f32(svptrue_b32(), svadd_f32_x(svptrue_b32(), sumv0, sumv1));
            } break;
        case 256:
            {
                // predicate for activating higher lanes for 16 int8 elements
                const svbool_t ph16 = svptrue_pat_b8(SV_VL16);
                // predicate for activating lower lanes for  16 int8 elements
                const svbool_t pl16 = svnot_b_z(svptrue_b8(), ph16);

                for (; ib + 1 < nb; ib += 2) {
                    const block_q4_0 * GGML_RESTRICT x0 = &x[ib + 0];
                    const block_q4_0 * GGML_RESTRICT x1 = &x[ib + 1];
                    const block_q8_0 * GGML_RESTRICT y0 = &y[ib + 0];
                    const block_q8_0 * GGML_RESTRICT y1 = &y[ib + 1];

                    // load x
                    const svuint8_t qx0r = svld1rq_u8(svptrue_b8(), x0->qs);
                    const svuint8_t qx1r = svld1rq_u8(svptrue_b8(), x1->qs);

                    // 4-bit -> 8-bit
                    const svint8_t qx0 = svreinterpret_s8_u8(svlsr_n_u8_m(pl16, svand_n_u8_m(ph16, qx0r, 0x0F), 0x04));
                    const svint8_t qx1 = svreinterpret_s8_u8(svlsr_n_u8_m(pl16, svand_n_u8_m(ph16, qx1r, 0x0F), 0x04));

                    // sub 8
                    const svint8_t qx0s = svsub_n_s8_x(svptrue_b8(), qx0, 8);
                    const svint8_t qx1s = svsub_n_s8_x(svptrue_b8(), qx1, 8);

                    // load y
                    const svint8_t qy0 = svld1_s8(svptrue_b8(), y0->qs);
                    const svint8_t qy1 = svld1_s8(svptrue_b8(), y1->qs);

                    // dot product
                    sumv0 = svmla_n_f32_x(svptrue_b32(), sumv0, svcvt_f32_s32_x(svptrue_b32(),
                                svdot_s32(svdup_n_s32(0), qx0s, qy0)), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d));
                    sumv1 = svmla_n_f32_x(svptrue_b32(), sumv1, svcvt_f32_s32_x(svptrue_b32(),
                                svdot_s32(svdup_n_s32(0), qx1s, qy1)), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d));
                }

                sumf = svaddv_f32(svptrue_b32(), svadd_f32_x(svptrue_b32(), sumv0, sumv1));
            } break;
        case 512:
            {
                // predicate for activating higher lanes for 32 int8 elements
                const svbool_t ph32 = svptrue_pat_b8(SV_VL32);

                // predicate for activating higher lanes for 16 int8 elements
                const svbool_t ph16 = svptrue_pat_b8(SV_VL16);
                // predicate for activating lower lanes for 16 int8 elements from first 32 int8 activated lanes
                const svbool_t pl16 = svnot_b_z(ph32, ph16);

                for (; ib + 1 < nb; ib += 2) {
                    const block_q4_0 * GGML_RESTRICT x0 = &x[ib + 0];
                    const block_q4_0 * GGML_RESTRICT x1 = &x[ib + 1];
                    const block_q8_0 * GGML_RESTRICT y0 = &y[ib + 0];
                    const block_q8_0 * GGML_RESTRICT y1 = &y[ib + 1];

                    // load x
                    const svuint8_t qx0r = svld1rq_u8(ph32, x0->qs);
                    const svuint8_t qx1r = svld1rq_u8(ph32, x1->qs);

                    // 4-bit -> 8-bit
                    const svint8_t qx0 = svreinterpret_s8_u8(svlsr_n_u8_m(pl16, svand_n_u8_m(ph16, qx0r, 0x0F), 0x04));
                    const svint8_t qx1 = svreinterpret_s8_u8(svlsr_n_u8_m(pl16, svand_n_u8_m(ph16, qx1r, 0x0F), 0x04));

                    // sub 8
                    const svint8_t qx0s = svsub_n_s8_x(ph32, qx0, 8);
                    const svint8_t qx1s = svsub_n_s8_x(ph32, qx1, 8);

                    // load y
                    const svint8_t qy0 = svld1_s8(ph32, y0->qs);
                    const svint8_t qy1 = svld1_s8(ph32, y1->qs);

                    // dot product
                    sumv0 = svmla_n_f32_x(ph32, sumv0, svcvt_f32_s32_x(ph32,
                                svdot_s32(svdup_n_s32(0), qx0s, qy0)), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d));
                    sumv1 = svmla_n_f32_x(ph32, sumv1, svcvt_f32_s32_x(ph32,
                                svdot_s32(svdup_n_s32(0), qx1s, qy1)), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d));
                }

                sumf = svaddv_f32(ph32, svadd_f32_x(ph32, sumv0, sumv1));
            } break;
        default:
            assert(false && "Unsupported vector length");
            break;
    }

#elif defined(__ARM_NEON)
    float32x4_t sumv0 = vdupq_n_f32(0.0f);
    float32x4_t sumv1 = vdupq_n_f32(0.0f);

    for (; ib + 1 < nb; ib += 2) {
        const block_q4_0 * GGML_RESTRICT x0 = &x[ib + 0];
        const block_q4_0 * GGML_RESTRICT x1 = &x[ib + 1];
        const block_q8_0 * GGML_RESTRICT y0 = &y[ib + 0];
        const block_q8_0 * GGML_RESTRICT y1 = &y[ib + 1];

        const uint8x16_t m4b = vdupq_n_u8(0x0F);
        const int8x16_t  s8b = vdupq_n_s8(0x8);

        const uint8x16_t v0_0 = vld1q_u8(x0->qs);
        const uint8x16_t v0_1 = vld1q_u8(x1->qs);

        // 4-bit -> 8-bit
        const int8x16_t v0_0l = vreinterpretq_s8_u8(vandq_u8  (v0_0, m4b));
        const int8x16_t v0_0h = vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4));
        const int8x16_t v0_1l = vreinterpretq_s8_u8(vandq_u8  (v0_1, m4b));
        const int8x16_t v0_1h = vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4));

        // sub 8
        const int8x16_t v0_0ls = vsubq_s8(v0_0l, s8b);
        const int8x16_t v0_0hs = vsubq_s8(v0_0h, s8b);
        const int8x16_t v0_1ls = vsubq_s8(v0_1l, s8b);
        const int8x16_t v0_1hs = vsubq_s8(v0_1h, s8b);

        // load y
        const int8x16_t v1_0l = vld1q_s8(y0->qs);
        const int8x16_t v1_0h = vld1q_s8(y0->qs + 16);
        const int8x16_t v1_1l = vld1q_s8(y1->qs);
        const int8x16_t v1_1h = vld1q_s8(y1->qs + 16);

        // dot product into int32x4_t
        const int32x4_t p_0 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), v0_0ls, v1_0l), v0_0hs, v1_0h);
        const int32x4_t p_1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), v0_1ls, v1_1l), v0_1hs, v1_1h);

        sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(p_0), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d));
        sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(p_1), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d));
    }

    sumf = vaddvq_f32(sumv0) + vaddvq_f32(sumv1);
#endif
    for (; ib < nb; ++ib) {
        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const int v0 = (x[ib].qs[j] & 0x0F) - 8;
            const int v1 = (x[ib].qs[j] >>   4) - 8;

            sumi0 += (v0 * y[ib].qs[j]);
            sumi1 += (v1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += sumi*GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d);
    }

    *s = sumf;
}

void ggml_vec_dot_q4_1_q8_1(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_1;
    const int nb = n / qk;

    assert(n % qk == 0);
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_1 * GGML_RESTRICT x = vx;
    const block_q8_1 * GGML_RESTRICT y = vy;

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_q4_1 * GGML_RESTRICT vx0 = vx;
        const block_q4_1 * GGML_RESTRICT vx1 = (const block_q4_1 *) ((const uint8_t*)vx + bx);
        const block_q8_1 * GGML_RESTRICT vy0 = vy;
        const block_q8_1 * GGML_RESTRICT vy1 = (const block_q8_1 *) ((const uint8_t*)vy + by);

        float32x4_t sumv0 = vdupq_n_f32(0.0f);
        float32x4_t summs0 = vdupq_n_f32(0.0f);

        const uint8x16_t m4b = vdupq_n_u8(0x0F);

        for (int i = 0; i < nb; i++) {
            const block_q4_1 * GGML_RESTRICT b_x0 = &vx0[i];
            const block_q4_1 * GGML_RESTRICT b_x1 = &vx1[i];
            const block_q8_1 * GGML_RESTRICT b_y0 = &vy0[i];
            const block_q8_1 * GGML_RESTRICT b_y1 = &vy1[i];

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            // Load adjacent (d, m) and (d, s) FP16 pairs directly into SIMD regs (4 fcvtl vs 16 scalar converts, 0 stack)
            const float32x2_t x0_dm = vget_low_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(&b_x0->d))));
            const float32x2_t x1_dm = vget_low_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(&b_x1->d))));
            const float32x2_t y0_ds = vget_low_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(&b_y0->d))));
            const float32x2_t y1_ds = vget_low_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(&b_y1->d))));

            const float32x2_t xm01 = vzip2_f32(x0_dm, x1_dm);
            const float32x4_t v_ys = vcombine_f32(vdup_lane_f32(y0_ds, 1), vdup_lane_f32(y1_ds, 1));
            summs0 = vfmaq_f32(summs0, vcombine_f32(xm01, xm01), v_ys);

            const float32x4_t v_dx = vcombine_f32(vdup_lane_f32(x0_dm, 0), vdup_lane_f32(x1_dm, 0));
            const float32x2_t dy01 = vzip1_f32(y0_ds, y1_ds);
            const float32x4_t scale = vmulq_f32(v_dx, vcombine_f32(dy01, dy01));
#else
            const float mx0 = GGML_CPU_FP16_TO_FP32(b_x0->m);
            const float mx1 = GGML_CPU_FP16_TO_FP32(b_x1->m);
            const float sy0 = GGML_CPU_FP16_TO_FP32(b_y0->s);
            const float sy1 = GGML_CPU_FP16_TO_FP32(b_y1->s);
            const float32x2_t xm01 = vset_lane_f32(mx1, vdup_n_f32(mx0), 1);
            const float32x4_t v_ys = vcombine_f32(vdup_n_f32(sy0), vdup_n_f32(sy1));
            summs0 = vfmaq_f32(summs0, vcombine_f32(xm01, xm01), v_ys);

            const float32x4_t v_dx = vcombine_f32(vdup_n_f32(GGML_CPU_FP16_TO_FP32(b_x0->d)),
                                                  vdup_n_f32(GGML_CPU_FP16_TO_FP32(b_x1->d)));
            const float32x2_t dy01 = vset_lane_f32(GGML_CPU_FP16_TO_FP32(b_y1->d),
                                                   vdup_n_f32(GGML_CPU_FP16_TO_FP32(b_y0->d)), 1);
            const float32x4_t scale = vmulq_f32(v_dx, vcombine_f32(dy01, dy01));
#endif

            const uint8x16_t v0_0 = vld1q_u8(b_x0->qs);
            const uint8x16_t v0_1 = vld1q_u8(b_x1->qs);

            // 4-bit -> 8-bit
            const int64x2_t x0_l = vreinterpretq_s64_u8(vandq_u8  (v0_0, m4b));
            const int64x2_t x0_h = vreinterpretq_s64_u8(vshrq_n_u8(v0_0, 4));
            const int64x2_t x1_l = vreinterpretq_s64_u8(vandq_u8  (v0_1, m4b));
            const int64x2_t x1_h = vreinterpretq_s64_u8(vshrq_n_u8(v0_1, 4));

            // load y
            const int64x2_t y0_l = vreinterpretq_s64_s8(vld1q_s8(b_y0->qs));
            const int64x2_t y0_h = vreinterpretq_s64_s8(vld1q_s8(b_y0->qs + 16));
            const int64x2_t y1_l = vreinterpretq_s64_s8(vld1q_s8(b_y1->qs));
            const int64x2_t y1_h = vreinterpretq_s64_s8(vld1q_s8(b_y1->qs + 16));

            int32x4_t acc = vmmlaq_s32(vdupq_n_s32(0), vreinterpretq_s8_s64(vtrn1q_s64(x0_l, x1_l)), vreinterpretq_s8_s64(vtrn1q_s64(y0_l, y1_l)));
            acc = vmmlaq_s32(acc, vreinterpretq_s8_s64(vtrn2q_s64(x0_l, x1_l)), vreinterpretq_s8_s64(vtrn2q_s64(y0_l, y1_l)));
            acc = vmmlaq_s32(acc, vreinterpretq_s8_s64(vtrn1q_s64(x0_h, x1_h)), vreinterpretq_s8_s64(vtrn1q_s64(y0_h, y1_h)));
            acc = vmmlaq_s32(acc, vreinterpretq_s8_s64(vtrn2q_s64(x0_h, x1_h)), vreinterpretq_s8_s64(vtrn2q_s64(y0_h, y1_h)));

            sumv0 = vfmaq_f32(sumv0, vcvtq_f32_s32(acc), scale);
        }

        float32x4_t sumv1 = vextq_f32 (sumv0, sumv0, 2);
        float32x4_t sumv2 = vzip1q_f32(sumv0, sumv1);

        sumv2 = vaddq_f32(sumv2, summs0);

        vst1_f32(s,      vget_low_f32 (sumv2));
        vst1_f32(s + bs, vget_high_f32(sumv2));

        return;
    }
#endif

    int ib = 0;
    float sumf = 0;

#if defined(__ARM_NEON)
    float32x4_t sumv0 = vdupq_n_f32(0.0f);
    float32x4_t sumv1 = vdupq_n_f32(0.0f);

    float summs = 0;

    for (; ib + 1 < nb; ib += 2) {
        const block_q4_1 * GGML_RESTRICT x0 = &x[ib + 0];
        const block_q4_1 * GGML_RESTRICT x1 = &x[ib + 1];
        const block_q8_1 * GGML_RESTRICT y0 = &y[ib + 0];
        const block_q8_1 * GGML_RESTRICT y1 = &y[ib + 1];

        summs += GGML_CPU_FP16_TO_FP32(x0->m) * GGML_CPU_FP16_TO_FP32(y0->s) + GGML_CPU_FP16_TO_FP32(x1->m) * GGML_CPU_FP16_TO_FP32(y1->s);

        const uint8x16_t m4b = vdupq_n_u8(0x0F);

        const uint8x16_t v0_0 = vld1q_u8(x0->qs);
        const uint8x16_t v0_1 = vld1q_u8(x1->qs);

        // 4-bit -> 8-bit
        const int8x16_t v0_0l = vreinterpretq_s8_u8(vandq_u8  (v0_0, m4b));
        const int8x16_t v0_0h = vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4));
        const int8x16_t v0_1l = vreinterpretq_s8_u8(vandq_u8  (v0_1, m4b));
        const int8x16_t v0_1h = vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4));

        // load y
        const int8x16_t v1_0l = vld1q_s8(y0->qs);
        const int8x16_t v1_0h = vld1q_s8(y0->qs + 16);
        const int8x16_t v1_1l = vld1q_s8(y1->qs);
        const int8x16_t v1_1h = vld1q_s8(y1->qs + 16);

        // dot product into int32x4_t
        const int32x4_t p_0 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), v0_0l, v1_0l), v0_0h, v1_0h);
        const int32x4_t p_1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), v0_1l, v1_1l), v0_1h, v1_1h);

        sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(p_0), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d));
        sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(p_1), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d));
    }

    sumf = vaddvq_f32(sumv0) + vaddvq_f32(sumv1) + summs;

#endif
    for (; ib < nb; ++ib) {
        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const int v0 = (x[ib].qs[j] & 0x0F);
            const int v1 = (x[ib].qs[j] >>   4);

            sumi0 += (v0 * y[ib].qs[j]);
            sumi1 += (v1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d))*sumi + GGML_CPU_FP16_TO_FP32(x[ib].m)*GGML_CPU_FP16_TO_FP32(y[ib].s);
    }

    *s = sumf;
}

void ggml_vec_dot_mxfp4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_MXFP4 == 0);
    static_assert(QK_MXFP4 == QK8_0, "QK_MXFP4 and QK8_0 must be the same");

    const block_mxfp4 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    const int nb = n / QK_MXFP4;

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_mxfp4 * GGML_RESTRICT vx0 = vx;
        const block_mxfp4 * GGML_RESTRICT vx1 = (const block_mxfp4 *) ((const uint8_t *) vx + bx);
        const block_q8_0  * GGML_RESTRICT vy0 = vy;
        const block_q8_0  * GGML_RESTRICT vy1 = (const block_q8_0  *) ((const uint8_t *) vy + by);

        const int8x16_t  values = vld1q_s8(kvalues_mxfp4);
        const uint8x16_t m4b    = vdupq_n_u8(0x0f);
        float32x4_t      sumv0  = vdupq_n_f32(0.0f);
        float32x4_t      sumv1  = vdupq_n_f32(0.0f);

        int i = 0;
        for (; i + 1 < nb; i += 2) {
            for (int k = 0; k < 2; ++k) {
                const block_mxfp4 * GGML_RESTRICT b_x0 = &vx0[i + k];
                const block_mxfp4 * GGML_RESTRICT b_x1 = &vx1[i + k];
                const block_q8_0  * GGML_RESTRICT b_y0 = &vy0[i + k];
                const block_q8_0  * GGML_RESTRICT b_y1 = &vy1[i + k];

                const uint8x16_t q4_0 = vld1q_u8(b_x0->qs);
                const uint8x16_t q4_1 = vld1q_u8(b_x1->qs);

                const uint8x16_t p0 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(q4_0), vreinterpretq_u64_u8(q4_1)));
                const uint8x16_t p1 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(q4_0), vreinterpretq_u64_u8(q4_1)));

                const int8x16_t l0 = ggml_vqtbl1q_s8(values, vandq_u8  (p0, m4b));
                const int8x16_t l1 = ggml_vqtbl1q_s8(values, vandq_u8  (p1, m4b));
                const int8x16_t l2 = ggml_vqtbl1q_s8(values, vshrq_n_u8(p0, 4));
                const int8x16_t l3 = ggml_vqtbl1q_s8(values, vshrq_n_u8(p1, 4));

                const int8x16_t y0_l = vld1q_s8(b_y0->qs);
                const int8x16_t y0_h = vld1q_s8(b_y0->qs + 16);
                const int8x16_t y1_l = vld1q_s8(b_y1->qs);
                const int8x16_t y1_h = vld1q_s8(b_y1->qs + 16);

                const int8x16_t r0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));
                const int8x16_t r1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));
                const int8x16_t r2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));
                const int8x16_t r3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));

                const float dx0 = GGML_E8M0_TO_FP32_HALF(b_x0->e);
                const float dx1 = GGML_E8M0_TO_FP32_HALF(b_x1->e);
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                uint16x4_t hd_y = vdup_n_u16(b_y0->d);
                hd_y = vset_lane_u16(b_y1->d, hd_y, 1);
                hd_y = vset_lane_u16(b_y0->d, hd_y, 2);
                hd_y = vset_lane_u16(b_y1->d, hd_y, 3);
                const float32x4_t scale = vmulq_f32(vcombine_f32(vdup_n_f32(dx0), vdup_n_f32(dx1)),
                                                    vcvt_f32_f16(vreinterpret_f16_u16(hd_y)));
#else
                const float dy0 = GGML_CPU_FP16_TO_FP32(b_y0->d);
                const float dy1 = GGML_CPU_FP16_TO_FP32(b_y1->d);
                const float32_t _scale[4] = { dx0 * dy0, dx0 * dy1, dx1 * dy0, dx1 * dy1 };
                const float32x4_t scale = vld1q_f32(_scale);
#endif

                int32x4_t acc_a = vmmlaq_s32(vdupq_n_s32(0), l0, r0);
                int32x4_t acc_b = vmmlaq_s32(vdupq_n_s32(0), l2, r2);
                acc_a = vmmlaq_s32(acc_a, l1, r1);
                acc_b = vmmlaq_s32(acc_b, l3, r3);
                if (k == 0) {
                    sumv0 = vmlaq_f32(sumv0, vcvtq_f32_s32(vaddq_s32(acc_a, acc_b)), scale);
                } else {
                    sumv1 = vmlaq_f32(sumv1, vcvtq_f32_s32(vaddq_s32(acc_a, acc_b)), scale);
                }
            }
        }
        for (; i < nb; ++i) {
            const block_mxfp4 * GGML_RESTRICT b_x0 = &vx0[i];
            const block_mxfp4 * GGML_RESTRICT b_x1 = &vx1[i];
            const block_q8_0  * GGML_RESTRICT b_y0 = &vy0[i];
            const block_q8_0  * GGML_RESTRICT b_y1 = &vy1[i];

            const uint8x16_t q4_0 = vld1q_u8(b_x0->qs);
            const uint8x16_t q4_1 = vld1q_u8(b_x1->qs);

            const uint8x16_t p0 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(q4_0), vreinterpretq_u64_u8(q4_1)));
            const uint8x16_t p1 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(q4_0), vreinterpretq_u64_u8(q4_1)));

            const int8x16_t l0 = ggml_vqtbl1q_s8(values, vandq_u8  (p0, m4b));
            const int8x16_t l1 = ggml_vqtbl1q_s8(values, vandq_u8  (p1, m4b));
            const int8x16_t l2 = ggml_vqtbl1q_s8(values, vshrq_n_u8(p0, 4));
            const int8x16_t l3 = ggml_vqtbl1q_s8(values, vshrq_n_u8(p1, 4));

            const int8x16_t y0_l = vld1q_s8(b_y0->qs);
            const int8x16_t y0_h = vld1q_s8(b_y0->qs + 16);
            const int8x16_t y1_l = vld1q_s8(b_y1->qs);
            const int8x16_t y1_h = vld1q_s8(b_y1->qs + 16);

            const int8x16_t r0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));
            const int8x16_t r1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));
            const int8x16_t r2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));
            const int8x16_t r3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));

            const float dx0 = GGML_E8M0_TO_FP32_HALF(b_x0->e);
            const float dx1 = GGML_E8M0_TO_FP32_HALF(b_x1->e);
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            uint16x4_t hd_y = vdup_n_u16(b_y0->d);
            hd_y = vset_lane_u16(b_y1->d, hd_y, 1);
            hd_y = vset_lane_u16(b_y0->d, hd_y, 2);
            hd_y = vset_lane_u16(b_y1->d, hd_y, 3);
            const float32x4_t scale = vmulq_f32(vcombine_f32(vdup_n_f32(dx0), vdup_n_f32(dx1)),
                                                vcvt_f32_f16(vreinterpret_f16_u16(hd_y)));
#else
            const float dy0 = GGML_CPU_FP16_TO_FP32(b_y0->d);
            const float dy1 = GGML_CPU_FP16_TO_FP32(b_y1->d);
            const float32_t _scale[4] = { dx0 * dy0, dx0 * dy1, dx1 * dy0, dx1 * dy1 };
            const float32x4_t scale = vld1q_f32(_scale);
#endif

            int32x4_t acc_a = vmmlaq_s32(vdupq_n_s32(0), l0, r0);
            int32x4_t acc_b = vmmlaq_s32(vdupq_n_s32(0), l2, r2);
            acc_a = vmmlaq_s32(acc_a, l1, r1);
            acc_b = vmmlaq_s32(acc_b, l3, r3);
            sumv0 = vmlaq_f32(sumv0, vcvtq_f32_s32(vaddq_s32(acc_a, acc_b)), scale);
        }

        sumv0 = vaddq_f32(sumv0, sumv1);
        const float32x4_t sumv2 = vextq_f32 (sumv0, sumv0, 2);
        const float32x4_t sumv3 = vzip1q_f32(sumv0, sumv2);
        vst1_f32(s,      vget_low_f32 (sumv3));
        vst1_f32(s + bs, vget_high_f32(sumv3));
        return;
    }
#endif

    int ib = 0;
    float sumf = 0;

#if defined __ARM_NEON
    const int8x16_t values = vld1q_s8(kvalues_mxfp4);
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    uint8x16x2_t q4bits;
    int8x16x4_t q4b;
    int8x16x4_t q8b;
    int32x4_t prod_1;
    int32x4_t prod_2;

    for (; ib + 1 < nb; ib += 2) {
        q4bits.val[0] = vld1q_u8(x[ib + 0].qs);
        q4bits.val[1] = vld1q_u8(x[ib + 1].qs);
        q8b.val[0]    = vld1q_s8(y[ib + 0].qs);
        q8b.val[1]    = vld1q_s8(y[ib + 0].qs + 16);
        q8b.val[2]    = vld1q_s8(y[ib + 1].qs);
        q8b.val[3]    = vld1q_s8(y[ib + 1].qs + 16);

        q4b.val[0] = ggml_vqtbl1q_s8(values, vandq_u8  (q4bits.val[0], m4b));
        q4b.val[1] = ggml_vqtbl1q_s8(values, vshrq_n_u8(q4bits.val[0], 4));
        q4b.val[2] = ggml_vqtbl1q_s8(values, vandq_u8  (q4bits.val[1], m4b));
        q4b.val[3] = ggml_vqtbl1q_s8(values, vshrq_n_u8(q4bits.val[1], 4));

        prod_1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q4b.val[0], q8b.val[0]), q4b.val[1], q8b.val[1]);
        prod_2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q4b.val[2], q8b.val[2]), q4b.val[3], q8b.val[3]);

        sumf +=
            GGML_E8M0_TO_FP32_HALF(x[ib + 0].e) * GGML_CPU_FP16_TO_FP32(y[ib + 0].d) * vaddvq_s32(prod_1) +
            GGML_E8M0_TO_FP32_HALF(x[ib + 1].e) * GGML_CPU_FP16_TO_FP32(y[ib + 1].d) * vaddvq_s32(prod_2);
    }

#endif
    for (; ib < nb; ++ib) {
        const float d = GGML_CPU_FP16_TO_FP32(y[ib].d)*GGML_E8M0_TO_FP32_HALF(x[ib].e);
        int sumi1 = 0;
        int sumi2 = 0;
        for (int j = 0; j < QK_MXFP4/2; ++j) {
            sumi1 += y[ib].qs[j +          0] * kvalues_mxfp4[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j + QK_MXFP4/2] * kvalues_mxfp4[x[ib].qs[j] >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

void ggml_vec_dot_nvfp4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_NVFP4 == 0);

    const block_nvfp4 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    // Each NVFP4 super-block (64 elements) spans 2 q8_0 blocks
    const int nb = n / QK_NVFP4;

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_nvfp4 * GGML_RESTRICT vx0 = vx;
        const block_nvfp4 * GGML_RESTRICT vx1 = (const block_nvfp4 *) ((const uint8_t *) vx + bx);
        const block_q8_0  * GGML_RESTRICT vy0 = vy;
        const block_q8_0  * GGML_RESTRICT vy1 = (const block_q8_0  *) ((const uint8_t *) vy + by);

        const int8x16_t  values = vld1q_s8(kvalues_mxfp4);
        const uint8x16_t m4b    = vdupq_n_u8(0x0f);
        float32x4_t      sumv0  = vdupq_n_f32(0.0f);
        float32x4_t      sumv1  = vdupq_n_f32(0.0f);

        for (int ib = 0; ib < nb; ++ib) {
            const block_nvfp4 * GGML_RESTRICT b_x0 = &vx0[ib];
            const block_nvfp4 * GGML_RESTRICT b_x1 = &vx1[ib];
            const block_q8_0  * GGML_RESTRICT y0_0 = &vy0[2 * ib + 0];
            const block_q8_0  * GGML_RESTRICT y0_1 = &vy0[2 * ib + 1];
            const block_q8_0  * GGML_RESTRICT y1_0 = &vy1[2 * ib + 0];
            const block_q8_0  * GGML_RESTRICT y1_1 = &vy1[2 * ib + 1];

            // Half 0: sub-blocks 0 and 1 (each 8 lo + 8 hi nibbles) against y[2*ib]
            const uint8x16_t q4_x0_0 = vld1q_u8(b_x0->qs);
            const uint8x16_t q4_x1_0 = vld1q_u8(b_x1->qs);
            const int8x16_t  x0_lo_0 = ggml_vqtbl1q_s8(values, vandq_u8  (q4_x0_0, m4b));
            const int8x16_t  x0_hi_0 = ggml_vqtbl1q_s8(values, vshrq_n_u8(q4_x0_0, 4));
            const int8x16_t  x1_lo_0 = ggml_vqtbl1q_s8(values, vandq_u8  (q4_x1_0, m4b));
            const int8x16_t  x1_hi_0 = ggml_vqtbl1q_s8(values, vshrq_n_u8(q4_x1_0, 4));

            const int8x16_t y0_0a = vld1q_s8(y0_0->qs);
            const int8x16_t y0_0b = vld1q_s8(y0_0->qs + 16);
            const int8x16_t y1_0a = vld1q_s8(y1_0->qs);
            const int8x16_t y1_0b = vld1q_s8(y1_0->qs + 16);

            const float dy0_0 = GGML_CPU_FP16_TO_FP32(y0_0->d);
            const float dy1_0 = GGML_CPU_FP16_TO_FP32(y1_0->d);
            const float32_t _dy0[4] = { dy0_0, dy1_0, dy0_0, dy1_0 };
            const float32x4_t vdy0 = vld1q_f32(_dy0);

            {
                const int8x16_t l0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x0_lo_0), vreinterpretq_s64_s8(x1_lo_0)));
                const int8x16_t l1 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x0_hi_0), vreinterpretq_s64_s8(x1_hi_0)));
                const int8x16_t r0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_0a),   vreinterpretq_s64_s8(y1_0a)));
                const int8x16_t r1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_0a),   vreinterpretq_s64_s8(y1_0a)));
                const int32x4_t p0 = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), l0, r0), l1, r1);
                const float dx0 = GGML_CPU_UE4M3_TO_FP32(b_x0->d[0]);
                const float dx1 = GGML_CPU_UE4M3_TO_FP32(b_x1->d[0]);
                const float32_t _dx[4] = { dx0, dx0, dx1, dx1 };
                sumv0 = vmlaq_f32(sumv0, vcvtq_f32_s32(p0), vmulq_f32(vld1q_f32(_dx), vdy0));
            }
            {
                const int8x16_t l0 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x0_lo_0), vreinterpretq_s64_s8(x1_lo_0)));
                const int8x16_t l1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x0_hi_0), vreinterpretq_s64_s8(x1_hi_0)));
                const int8x16_t r0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_0b),   vreinterpretq_s64_s8(y1_0b)));
                const int8x16_t r1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_0b),   vreinterpretq_s64_s8(y1_0b)));
                const int32x4_t p1 = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), l0, r0), l1, r1);
                const float dx0 = GGML_CPU_UE4M3_TO_FP32(b_x0->d[1]);
                const float dx1 = GGML_CPU_UE4M3_TO_FP32(b_x1->d[1]);
                const float32_t _dx[4] = { dx0, dx0, dx1, dx1 };
                sumv1 = vmlaq_f32(sumv1, vcvtq_f32_s32(p1), vmulq_f32(vld1q_f32(_dx), vdy0));
            }

            // Half 1: sub-blocks 2 and 3 against y[2*ib + 1]
            const uint8x16_t q4_x0_1 = vld1q_u8(b_x0->qs + 16);
            const uint8x16_t q4_x1_1 = vld1q_u8(b_x1->qs + 16);
            const int8x16_t  x0_lo_1 = ggml_vqtbl1q_s8(values, vandq_u8  (q4_x0_1, m4b));
            const int8x16_t  x0_hi_1 = ggml_vqtbl1q_s8(values, vshrq_n_u8(q4_x0_1, 4));
            const int8x16_t  x1_lo_1 = ggml_vqtbl1q_s8(values, vandq_u8  (q4_x1_1, m4b));
            const int8x16_t  x1_hi_1 = ggml_vqtbl1q_s8(values, vshrq_n_u8(q4_x1_1, 4));

            const int8x16_t y0_1a = vld1q_s8(y0_1->qs);
            const int8x16_t y0_1b = vld1q_s8(y0_1->qs + 16);
            const int8x16_t y1_1a = vld1q_s8(y1_1->qs);
            const int8x16_t y1_1b = vld1q_s8(y1_1->qs + 16);

            const float dy0_1 = GGML_CPU_FP16_TO_FP32(y0_1->d);
            const float dy1_1 = GGML_CPU_FP16_TO_FP32(y1_1->d);
            const float32_t _dy1[4] = { dy0_1, dy1_1, dy0_1, dy1_1 };
            const float32x4_t vdy1 = vld1q_f32(_dy1);

            {
                const int8x16_t l0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x0_lo_1), vreinterpretq_s64_s8(x1_lo_1)));
                const int8x16_t l1 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x0_hi_1), vreinterpretq_s64_s8(x1_hi_1)));
                const int8x16_t r0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_1a),   vreinterpretq_s64_s8(y1_1a)));
                const int8x16_t r1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_1a),   vreinterpretq_s64_s8(y1_1a)));
                const int32x4_t p2 = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), l0, r0), l1, r1);
                const float dx0 = GGML_CPU_UE4M3_TO_FP32(b_x0->d[2]);
                const float dx1 = GGML_CPU_UE4M3_TO_FP32(b_x1->d[2]);
                const float32_t _dx[4] = { dx0, dx0, dx1, dx1 };
                sumv0 = vmlaq_f32(sumv0, vcvtq_f32_s32(p2), vmulq_f32(vld1q_f32(_dx), vdy1));
            }
            {
                const int8x16_t l0 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x0_lo_1), vreinterpretq_s64_s8(x1_lo_1)));
                const int8x16_t l1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x0_hi_1), vreinterpretq_s64_s8(x1_hi_1)));
                const int8x16_t r0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_1b),   vreinterpretq_s64_s8(y1_1b)));
                const int8x16_t r1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_1b),   vreinterpretq_s64_s8(y1_1b)));
                const int32x4_t p3 = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), l0, r0), l1, r1);
                const float dx0 = GGML_CPU_UE4M3_TO_FP32(b_x0->d[3]);
                const float dx1 = GGML_CPU_UE4M3_TO_FP32(b_x1->d[3]);
                const float32_t _dx[4] = { dx0, dx0, dx1, dx1 };
                sumv1 = vmlaq_f32(sumv1, vcvtq_f32_s32(p3), vmulq_f32(vld1q_f32(_dx), vdy1));
            }
        }

        sumv0 = vaddq_f32(sumv0, sumv1);
        const float32x4_t sumv2 = vextq_f32 (sumv0, sumv0, 2);
        const float32x4_t sumv3 = vzip1q_f32(sumv0, sumv2);
        vst1_f32(s,      vget_low_f32 (sumv3));
        vst1_f32(s + bs, vget_high_f32(sumv3));
        return;
    }
#endif

    float sumf = 0;

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FMA)
    const int8x16_t values = vld1q_s8(kvalues_mxfp4);
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    float32x4_t acc = vdupq_n_f32(0.0f);

    for (int ib = 0; ib < nb; ++ib) {
        const uint8x16_t q4bits_0 = vld1q_u8(x[ib].qs);
        const uint8x16_t q4bits_1 = vld1q_u8(x[ib].qs + 16);

        const int8x16_t q4_lo_0 = ggml_vqtbl1q_s8(values, vandq_u8  (q4bits_0, m4b));
        const int8x16_t q4_hi_0 = ggml_vqtbl1q_s8(values, vshrq_n_u8(q4bits_0, 4));
        const int8x16_t q4_lo_1 = ggml_vqtbl1q_s8(values, vandq_u8  (q4bits_1, m4b));
        const int8x16_t q4_hi_1 = ggml_vqtbl1q_s8(values, vshrq_n_u8(q4bits_1, 4));

#if defined(__ARM_FEATURE_DOTPROD)
        const int8x16_t q8_0a = vld1q_s8(y[2*ib].qs);
        const int8x16_t q8_0b = vld1q_s8(y[2*ib].qs + 16);
        const int8x16_t q8_lo_0 = vcombine_s8(vget_low_s8(q8_0a), vget_low_s8(q8_0b));
        const int8x16_t q8_hi_0 = vcombine_s8(vget_high_s8(q8_0a), vget_high_s8(q8_0b));

        const int8x16_t q8_1a = vld1q_s8(y[2*ib+1].qs);
        const int8x16_t q8_1b = vld1q_s8(y[2*ib+1].qs + 16);
        const int8x16_t q8_lo_1 = vcombine_s8(vget_low_s8(q8_1a), vget_low_s8(q8_1b));
        const int8x16_t q8_hi_1 = vcombine_s8(vget_high_s8(q8_1a), vget_high_s8(q8_1b));

        const int32x4_t p0 = vaddq_s32(
            vdotq_s32(vdupq_n_s32(0), q4_lo_0, q8_lo_0),
            vdotq_s32(vdupq_n_s32(0), q4_hi_0, q8_hi_0));
        const int32x4_t p1 = vaddq_s32(
            vdotq_s32(vdupq_n_s32(0), q4_lo_1, q8_lo_1),
            vdotq_s32(vdupq_n_s32(0), q4_hi_1, q8_hi_1));

        const int32x4_t sumi = vpaddq_s32(p0, p1);
#else
        const int8x8_t q4_0_lo = vget_low_s8(q4_lo_0);
        const int8x8_t q4_0_hi = vget_low_s8(q4_hi_0);
        const int8x8_t q4_1_lo = vget_high_s8(q4_lo_0);
        const int8x8_t q4_1_hi = vget_high_s8(q4_hi_0);
        const int8x8_t q4_2_lo = vget_low_s8(q4_lo_1);
        const int8x8_t q4_2_hi = vget_low_s8(q4_hi_1);
        const int8x8_t q4_3_lo = vget_high_s8(q4_lo_1);
        const int8x8_t q4_3_hi = vget_high_s8(q4_hi_1);

        const int8x8_t q8_0_lo = vld1_s8(y[2*ib].qs);
        const int8x8_t q8_0_hi = vld1_s8(y[2*ib].qs + 8);
        const int8x8_t q8_1_lo = vld1_s8(y[2*ib].qs + 16);
        const int8x8_t q8_1_hi = vld1_s8(y[2*ib].qs + 24);
        const int8x8_t q8_2_lo = vld1_s8(y[2*ib+1].qs);
        const int8x8_t q8_2_hi = vld1_s8(y[2*ib+1].qs + 8);
        const int8x8_t q8_3_lo = vld1_s8(y[2*ib+1].qs + 16);
        const int8x8_t q8_3_hi = vld1_s8(y[2*ib+1].qs + 24);

        const int32x4_t sumi = vld1q_s32(((const int32_t[4]) {
            vaddvq_s32(ggml_nvfp4_dot8(q4_0_lo, q8_0_lo, q4_0_hi, q8_0_hi)),
            vaddvq_s32(ggml_nvfp4_dot8(q4_1_lo, q8_1_lo, q4_1_hi, q8_1_hi)),
            vaddvq_s32(ggml_nvfp4_dot8(q4_2_lo, q8_2_lo, q4_2_hi, q8_2_hi)),
            vaddvq_s32(ggml_nvfp4_dot8(q4_3_lo, q8_3_lo, q4_3_hi, q8_3_hi)),
        }));
#endif

        const float dy0 = GGML_CPU_FP16_TO_FP32(y[2*ib].d);
        const float dy1 = GGML_CPU_FP16_TO_FP32(y[2*ib+1].d);
        const float32x4_t nvsc = vld1q_f32(((const float[4]) {
            GGML_CPU_UE4M3_TO_FP32(x[ib].d[0]),
            GGML_CPU_UE4M3_TO_FP32(x[ib].d[1]),
            GGML_CPU_UE4M3_TO_FP32(x[ib].d[2]),
            GGML_CPU_UE4M3_TO_FP32(x[ib].d[3])
        }));
        const float32x4_t scales = vmulq_f32(nvsc, vld1q_f32(((const float[4]) {dy0, dy0, dy1, dy1})));

        acc = vfmaq_f32(acc, vcvtq_f32_s32(sumi), scales);
    }
    sumf = vaddvq_f32(acc);
#else
    for (int ib = 0; ib < nb; ++ib) {
        for (int si = 0; si < 4; ++si) {
            const float d = ggml_ue4m3_to_fp32(x[ib].d[si]);
            const int q8b = si / 2;
            const int q8o = (si % 2) * QK_NVFP4_SUB;
            const float dy = GGML_CPU_FP16_TO_FP32(y[2*ib + q8b].d);

            int sumi_lo = 0, sumi_hi = 0;
            for (int j = 0; j < QK_NVFP4_SUB/2; ++j) {
                const uint8_t qv = x[ib].qs[si*(QK_NVFP4_SUB/2) + j];
                sumi_lo += y[2*ib + q8b].qs[q8o + j +               0] * kvalues_mxfp4[qv & 0xf];
                sumi_hi += y[2*ib + q8b].qs[q8o + j + QK_NVFP4_SUB/2] * kvalues_mxfp4[qv >>  4];
            }
            sumf += dy * d * (sumi_lo + sumi_hi);
        }
    }
#endif
    *s = sumf;
}

#if defined(__ARM_FEATURE_SVE)
static inline svbool_t load_as_svbool(const uint8_t * p, uint64_t vector_length) {
#if defined(__GNUC__) || defined(__clang__)
    if (vector_length < 512) {
        svbool_t r;
        __asm__("ldr %0, %1"
                : "=Upa"(r)
                : "Q"(*(const struct { char bytes[32]; } *) p));
        return r;
    }
#endif
    const svbool_t active = vector_length >= 512 ? svptrue_pat_b8(SV_VL32) : svptrue_b8();
    const uint64_t load_bytes = vector_length >= 512 ? 4 : svcntd();
    const svbool_t load = svwhilelt_b8_u64(0, load_bytes);
    const svuint8_t raw = svld1_u8(load, p);
    const svuint8_t sel = svlsr_n_u8_x(active, svindex_u8(0, 1), 3);
    const svuint8_t msk = svdupq_n_u8(1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128);
    return svcmpne_n_u8(active, svand_u8_x(active, svtbl_u8(raw, sel), msk), 0);
}
#endif

void ggml_vec_dot_q5_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    int ib = 0;
    float sumf = 0;

    assert(n % qk == 0);
    assert(qk == QK5_0);
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_q5_0 * GGML_RESTRICT vx0 = vx;
        const block_q5_0 * GGML_RESTRICT vx1 = (const block_q5_0 *) ((const uint8_t *) vx + bx);
        const block_q8_0 * GGML_RESTRICT vy0 = vy;
        const block_q8_0 * GGML_RESTRICT vy1 = (const block_q8_0 *) ((const uint8_t *) vy + by);

        const uint8x16_t m4b = vdupq_n_u8(0x0F);
        float32x4_t sumv0 = vdupq_n_f32(0.0f);

        float32x4_t sumv1 = vdupq_n_f32(0.0f);

        int i = 0;
        for (; i + 1 < nb; i += 2) {
            for (int k = 0; k < 2; ++k) {
                const block_q5_0 * GGML_RESTRICT b_x0 = &vx0[i + k];
                const block_q5_0 * GGML_RESTRICT b_x1 = &vx1[i + k];
                const block_q8_0 * GGML_RESTRICT b_y0 = &vy0[i + k];
                const block_q8_0 * GGML_RESTRICT b_y1 = &vy1[i + k];

                uint32_t qh0;
                uint32_t qh1;
                memcpy(&qh0, b_x0->qh, sizeof(qh0));
                memcpy(&qh1, b_x1->qh, sizeof(qh1));

                const int8x16_t qh_l0 = vcombine_s8(vcreate_s8(table_b2b_1[(qh0 >>  0) & 0xFF]), vcreate_s8(table_b2b_1[(qh1 >>  0) & 0xFF]));
                const int8x16_t qh_l1 = vcombine_s8(vcreate_s8(table_b2b_1[(qh0 >>  8) & 0xFF]), vcreate_s8(table_b2b_1[(qh1 >>  8) & 0xFF]));
                const int8x16_t qh_h0 = vcombine_s8(vcreate_s8(table_b2b_1[(qh0 >> 16) & 0xFF]), vcreate_s8(table_b2b_1[(qh1 >> 16) & 0xFF]));
                const int8x16_t qh_h1 = vcombine_s8(vcreate_s8(table_b2b_1[(qh0 >> 24)       ]), vcreate_s8(table_b2b_1[(qh1 >> 24)       ]));

                const uint8x16_t v0_0 = vld1q_u8(b_x0->qs);
                const uint8x16_t v0_1 = vld1q_u8(b_x1->qs);

                const uint8x16_t p0 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(v0_0), vreinterpretq_u64_u8(v0_1)));
                const uint8x16_t p1 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(v0_0), vreinterpretq_u64_u8(v0_1)));

                const int8x16_t l0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8  (p0, m4b)), qh_l0);
                const int8x16_t l1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8  (p1, m4b)), qh_l1);
                const int8x16_t l2 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)),   qh_h0);
                const int8x16_t l3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)),   qh_h1);

                const int8x16_t y0_l = vld1q_s8(b_y0->qs);
                const int8x16_t y0_h = vld1q_s8(b_y0->qs + 16);
                const int8x16_t y1_l = vld1q_s8(b_y1->qs);
                const int8x16_t y1_h = vld1q_s8(b_y1->qs + 16);

                const int8x16_t r0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));
                const int8x16_t r1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));
                const int8x16_t r2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));
                const int8x16_t r3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                uint16x4_t hd_u = vdup_n_u16(b_x0->d);
                hd_u = vset_lane_u16(b_x1->d, hd_u, 1);
                hd_u = vset_lane_u16(b_y0->d, hd_u, 2);
                hd_u = vset_lane_u16(b_y1->d, hd_u, 3);
                const float32x4_t fd    = vcvt_f32_f16(vreinterpret_f16_u16(hd_u));
                const float32x4_t scale = vmulq_f32(vzip1q_f32(fd, fd), vcombine_f32(vget_high_f32(fd), vget_high_f32(fd)));
#else
                const float dx0 = GGML_CPU_FP16_TO_FP32(b_x0->d);
                const float dx1 = GGML_CPU_FP16_TO_FP32(b_x1->d);
                const float dy0 = GGML_CPU_FP16_TO_FP32(b_y0->d);
                const float dy1 = GGML_CPU_FP16_TO_FP32(b_y1->d);
                const float32_t _scale[4] = { dx0 * dy0, dx0 * dy1, dx1 * dy0, dx1 * dy1 };
                const float32x4_t scale = vld1q_f32(_scale);
#endif

                int32x4_t acc_a = vmmlaq_s32(vdupq_n_s32(0), l0, r0);
                int32x4_t acc_b = vmmlaq_s32(vdupq_n_s32(0), l2, r2);
                acc_a = vmmlaq_s32(acc_a, l1, r1);
                acc_b = vmmlaq_s32(acc_b, l3, r3);
                if (k == 0) {
                    sumv0 = vmlaq_f32(sumv0, vcvtq_f32_s32(vaddq_s32(acc_a, acc_b)), scale);
                } else {
                    sumv1 = vmlaq_f32(sumv1, vcvtq_f32_s32(vaddq_s32(acc_a, acc_b)), scale);
                }
            }
        }
        for (; i < nb; ++i) {
            const block_q5_0 * GGML_RESTRICT b_x0 = &vx0[i];
            const block_q5_0 * GGML_RESTRICT b_x1 = &vx1[i];
            const block_q8_0 * GGML_RESTRICT b_y0 = &vy0[i];
            const block_q8_0 * GGML_RESTRICT b_y1 = &vy1[i];

            uint32_t qh0;
            uint32_t qh1;
            memcpy(&qh0, b_x0->qh, sizeof(qh0));
            memcpy(&qh1, b_x1->qh, sizeof(qh1));

            const int8x16_t qh_l0 = vcombine_s8(vcreate_s8(table_b2b_1[(qh0 >>  0) & 0xFF]), vcreate_s8(table_b2b_1[(qh1 >>  0) & 0xFF]));
            const int8x16_t qh_l1 = vcombine_s8(vcreate_s8(table_b2b_1[(qh0 >>  8) & 0xFF]), vcreate_s8(table_b2b_1[(qh1 >>  8) & 0xFF]));
            const int8x16_t qh_h0 = vcombine_s8(vcreate_s8(table_b2b_1[(qh0 >> 16) & 0xFF]), vcreate_s8(table_b2b_1[(qh1 >> 16) & 0xFF]));
            const int8x16_t qh_h1 = vcombine_s8(vcreate_s8(table_b2b_1[(qh0 >> 24)       ]), vcreate_s8(table_b2b_1[(qh1 >> 24)       ]));

            const uint8x16_t v0_0 = vld1q_u8(b_x0->qs);
            const uint8x16_t v0_1 = vld1q_u8(b_x1->qs);

            const uint8x16_t p0 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(v0_0), vreinterpretq_u64_u8(v0_1)));
            const uint8x16_t p1 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(v0_0), vreinterpretq_u64_u8(v0_1)));

            const int8x16_t l0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8  (p0, m4b)), qh_l0);
            const int8x16_t l1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8  (p1, m4b)), qh_l1);
            const int8x16_t l2 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)),   qh_h0);
            const int8x16_t l3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)),   qh_h1);

            const int8x16_t y0_l = vld1q_s8(b_y0->qs);
            const int8x16_t y0_h = vld1q_s8(b_y0->qs + 16);
            const int8x16_t y1_l = vld1q_s8(b_y1->qs);
            const int8x16_t y1_h = vld1q_s8(b_y1->qs + 16);

            const int8x16_t r0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));
            const int8x16_t r1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));
            const int8x16_t r2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));
            const int8x16_t r3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            uint16x4_t hd_u = vdup_n_u16(b_x0->d);
            hd_u = vset_lane_u16(b_x1->d, hd_u, 1);
            hd_u = vset_lane_u16(b_y0->d, hd_u, 2);
            hd_u = vset_lane_u16(b_y1->d, hd_u, 3);
            const float32x4_t fd    = vcvt_f32_f16(vreinterpret_f16_u16(hd_u));
            const float32x4_t scale = vmulq_f32(vzip1q_f32(fd, fd), vcombine_f32(vget_high_f32(fd), vget_high_f32(fd)));
#else
            const float dx0 = GGML_CPU_FP16_TO_FP32(b_x0->d);
            const float dx1 = GGML_CPU_FP16_TO_FP32(b_x1->d);
            const float dy0 = GGML_CPU_FP16_TO_FP32(b_y0->d);
            const float dy1 = GGML_CPU_FP16_TO_FP32(b_y1->d);
            const float32_t _scale[4] = { dx0 * dy0, dx0 * dy1, dx1 * dy0, dx1 * dy1 };
            const float32x4_t scale = vld1q_f32(_scale);
#endif

            int32x4_t acc_a = vmmlaq_s32(vdupq_n_s32(0), l0, r0);
            int32x4_t acc_b = vmmlaq_s32(vdupq_n_s32(0), l2, r2);
            acc_a = vmmlaq_s32(acc_a, l1, r1);
            acc_b = vmmlaq_s32(acc_b, l3, r3);
            sumv0 = vmlaq_f32(sumv0, vcvtq_f32_s32(vaddq_s32(acc_a, acc_b)), scale);
        }

        sumv0 = vaddq_f32(sumv0, sumv1);
        const float32x4_t sumv2 = vextq_f32 (sumv0, sumv0, 2);
        const float32x4_t sumv3 = vzip1q_f32(sumv0, sumv2);
        vst1_f32(s,      vget_low_f32 (sumv3));
        vst1_f32(s + bs, vget_high_f32(sumv3));
        return;
    }
#endif

#if defined(__ARM_FEATURE_SVE)
    svfloat32_t sumv0 = svdup_n_f32(0.0f);
    svfloat32_t sumv1 = svdup_n_f32(0.0f);

    const int vector_length = ggml_cpu_get_sve_cnt()*8;

    switch (vector_length) {
        case 128:
            {
                const svbool_t p16 = svptrue_pat_b8(SV_VL16);
                const svbool_t p4  = svptrue_pat_b32(SV_VL4);

                for (; ib + 1 < nb; ib += 2) {
                    const block_q5_0 * GGML_RESTRICT x0 = &x[ib];
                    const block_q5_0 * GGML_RESTRICT x1 = &x[ib + 1];
                    const block_q8_0 * GGML_RESTRICT y0 = &y[ib];
                    const block_q8_0 * GGML_RESTRICT y1 = &y[ib + 1];

                    const svbool_t qhl0p = load_as_svbool(x0->qh, vector_length);
                    const svbool_t qhh0p = load_as_svbool(((const uint8_t *) x0->qh + 2), vector_length);
                    const svbool_t qhl1p = load_as_svbool(x1->qh, vector_length);
                    const svbool_t qhh1p = load_as_svbool(((const uint8_t *) x1->qh + 2), vector_length);

                    const svint8_t qhl0 = svdup_n_s8_z(svnot_b_z(p16, qhl0p), 0x10);
                    const svint8_t qhh0 = svdup_n_s8_z(svnot_b_z(p16, qhh0p), 0x10);
                    const svint8_t qhl1 = svdup_n_s8_z(svnot_b_z(p16, qhl1p), 0x10);
                    const svint8_t qhh1 = svdup_n_s8_z(svnot_b_z(p16, qhh1p), 0x10);

                    const svuint8_t qx0r = svld1rq_u8(p16, x0->qs);
                    const svuint8_t qx1r = svld1rq_u8(p16, x1->qs);

                    const svint8_t qx0l = svreinterpret_s8_u8(svand_n_u8_x(p16, qx0r, 0x0F));
                    const svint8_t qx0h = svreinterpret_s8_u8(svlsr_n_u8_x(p16, qx0r, 0x04));
                    const svint8_t qx1l = svreinterpret_s8_u8(svand_n_u8_x(p16, qx1r, 0x0F));
                    const svint8_t qx1h = svreinterpret_s8_u8(svlsr_n_u8_x(p16, qx1r, 0x04));

                    const svint8_t qx0lf = svsub_s8_x(p16, qx0l, qhl0);
                    const svint8_t qx0hf = svsub_s8_x(p16, qx0h, qhh0);
                    const svint8_t qx1lf = svsub_s8_x(p16, qx1l, qhl1);
                    const svint8_t qx1hf = svsub_s8_x(p16, qx1h, qhh1);

                    const svint8_t qy0l = svld1_s8(p16, y0->qs);
                    const svint8_t qy0h = svld1_s8(p16, y0->qs + 16);
                    const svint8_t qy1l = svld1_s8(p16, y1->qs);
                    const svint8_t qy1h = svld1_s8(p16, y1->qs + 16);

                    sumv0 = svmla_n_f32_x(p4, sumv0, svcvt_f32_s32_x(p4, svadd_s32_x(p4,
                                    svdot_s32(svdup_n_s32(0), qx0lf, qy0l),
                                    svdot_s32(svdup_n_s32(0), qx0hf, qy0h))), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d));
                    sumv1 = svmla_n_f32_x(p4, sumv1, svcvt_f32_s32_x(p4, svadd_s32_x(p4,
                                    svdot_s32(svdup_n_s32(0), qx1lf, qy1l),
                                    svdot_s32(svdup_n_s32(0), qx1hf, qy1h))), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d));
                }

                sumf = svaddv_f32(p4, svadd_f32_x(p4, sumv0, sumv1));
            } break;
        case 256:
        case 512:
            {
                const svbool_t p32  = svptrue_pat_b8(SV_VL32);
                const svbool_t p16h = svptrue_pat_b8(SV_VL16);
                const svbool_t p16l = svnot_b_z(p32, p16h);
                const svbool_t p8   = svptrue_pat_b32(SV_VL8);

                for (; ib + 1 < nb; ib += 2) {
                    const block_q5_0 * GGML_RESTRICT x0 = &x[ib];
                    const block_q5_0 * GGML_RESTRICT x1 = &x[ib + 1];
                    const block_q8_0 * GGML_RESTRICT y0 = &y[ib];
                    const block_q8_0 * GGML_RESTRICT y1 = &y[ib + 1];

                    svbool_t qhbits0p = load_as_svbool(x0->qh, vector_length);
                    svbool_t qhbits1p = load_as_svbool(x1->qh, vector_length);
                    const svint8_t qhbits0 = svdup_n_s8_z(svnot_b_z(p32, qhbits0p), 0x10);
                    const svint8_t qhbits1 = svdup_n_s8_z(svnot_b_z(p32, qhbits1p), 0x10);

                    const svuint8_t qx0r = svld1rq_u8(p32, x0->qs);
                    const svuint8_t qx1r = svld1rq_u8(p32, x1->qs);

                    const svint8_t qx0 = svreinterpret_s8_u8(svlsr_n_u8_m(p16l, svand_n_u8_m(p16h, qx0r, 0x0F), 0x04));
                    const svint8_t qx1 = svreinterpret_s8_u8(svlsr_n_u8_m(p16l, svand_n_u8_m(p16h, qx1r, 0x0F), 0x04));

                    const svint8_t qx0f = svsub_s8_x(p32, qx0, qhbits0);
                    const svint8_t qx1f = svsub_s8_x(p32, qx1, qhbits1);

                    const svint8_t qy0 = svld1_s8(p32, y0->qs);
                    const svint8_t qy1 = svld1_s8(p32, y1->qs);

                    sumv0 = svmla_n_f32_x(p8, sumv0, svcvt_f32_s32_x(p8,
                                svdot_s32(svdup_n_s32(0), qx0f, qy0)), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d));
                    sumv1 = svmla_n_f32_x(p8, sumv1, svcvt_f32_s32_x(p8,
                                svdot_s32(svdup_n_s32(0), qx1f, qy1)), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d));
                }

                sumf = svaddv_f32(p8, svadd_f32_x(p8, sumv0, sumv1));
            } break;
        default:
            break;
    }

#elif defined(__ARM_NEON)
    float32x4_t sumv0 = vdupq_n_f32(0.0f);
    float32x4_t sumv1 = vdupq_n_f32(0.0f);

    uint32_t qh0;
    uint32_t qh1;

    uint64_t tmp0[4];
    uint64_t tmp1[4];

    for (; ib + 1 < nb; ib += 2) {
        const block_q5_0 * GGML_RESTRICT x0 = &x[ib];
        const block_q5_0 * GGML_RESTRICT x1 = &x[ib + 1];
        const block_q8_0 * GGML_RESTRICT y0 = &y[ib];
        const block_q8_0 * GGML_RESTRICT y1 = &y[ib + 1];

        const uint8x16_t m4b = vdupq_n_u8(0x0F);

        // extract the 5th bit via lookup table ((!b) << 4)
        memcpy(&qh0, x0->qh, sizeof(qh0));
        memcpy(&qh1, x1->qh, sizeof(qh1));

        tmp0[0] = table_b2b_1[(qh0 >>  0) & 0xFF];
        tmp0[1] = table_b2b_1[(qh0 >>  8) & 0xFF];
        tmp0[2] = table_b2b_1[(qh0 >> 16) & 0xFF];
        tmp0[3] = table_b2b_1[(qh0 >> 24)       ];

        tmp1[0] = table_b2b_1[(qh1 >>  0) & 0xFF];
        tmp1[1] = table_b2b_1[(qh1 >>  8) & 0xFF];
        tmp1[2] = table_b2b_1[(qh1 >> 16) & 0xFF];
        tmp1[3] = table_b2b_1[(qh1 >> 24)       ];

        const int8x16_t qhl0 = vld1q_s8((const int8_t *)(tmp0 + 0));
        const int8x16_t qhh0 = vld1q_s8((const int8_t *)(tmp0 + 2));
        const int8x16_t qhl1 = vld1q_s8((const int8_t *)(tmp1 + 0));
        const int8x16_t qhh1 = vld1q_s8((const int8_t *)(tmp1 + 2));

        const uint8x16_t v0_0 = vld1q_u8(x0->qs);
        const uint8x16_t v0_1 = vld1q_u8(x1->qs);

        // 4-bit -> 8-bit
        int8x16_t v0_0l = vreinterpretq_s8_u8(vandq_u8  (v0_0, m4b));
        int8x16_t v0_0h = vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4));
        int8x16_t v0_1l = vreinterpretq_s8_u8(vandq_u8  (v0_1, m4b));
        int8x16_t v0_1h = vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4));

        // add high bit and sub 16 (equivalent to sub 0x10 when bit is zero)
        const int8x16_t v0_0lf = vsubq_s8(v0_0l, qhl0);
        const int8x16_t v0_0hf = vsubq_s8(v0_0h, qhh0);
        const int8x16_t v0_1lf = vsubq_s8(v0_1l, qhl1);
        const int8x16_t v0_1hf = vsubq_s8(v0_1h, qhh1);

        // load y
        const int8x16_t v1_0l = vld1q_s8(y0->qs);
        const int8x16_t v1_0h = vld1q_s8(y0->qs + 16);
        const int8x16_t v1_1l = vld1q_s8(y1->qs);
        const int8x16_t v1_1h = vld1q_s8(y1->qs + 16);

        sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(vaddq_s32(
                        ggml_vdotq_s32(vdupq_n_s32(0), v0_0lf, v1_0l),
                        ggml_vdotq_s32(vdupq_n_s32(0), v0_0hf, v1_0h))), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d));
        sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(vaddq_s32(
                        ggml_vdotq_s32(vdupq_n_s32(0), v0_1lf, v1_1l),
                        ggml_vdotq_s32(vdupq_n_s32(0), v0_1hf, v1_1h))), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d));
    }

    sumf = vaddvq_f32(sumv0) + vaddvq_f32(sumv1);

#endif
    for (; ib < nb; ++ib) {
        uint32_t qh;
        memcpy(&qh, x[ib].qh, sizeof(qh));

        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const uint8_t xh_0 = ((qh & (1u << (j + 0 ))) >> (j + 0 )) << 4;
            const uint8_t xh_1 = ((qh & (1u << (j + 16))) >> (j + 12));

            const int32_t x0 = (int8_t)(((x[ib].qs[j] & 0x0F) | xh_0) - 16);
            const int32_t x1 = (int8_t)(((x[ib].qs[j] >>   4) | xh_1) - 16);

            sumi0 += (x0 * y[ib].qs[j]);
            sumi1 += (x1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d)) * sumi;
    }

    *s = sumf;
}

void ggml_vec_dot_q5_1_q8_1(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_1;
    const int nb = n / qk;

    int ib = 0;
    float sumf = 0;

    assert(n % qk == 0);
    assert(qk == QK5_1);
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_1 * GGML_RESTRICT x = vx;
    const block_q8_1 * GGML_RESTRICT y = vy;

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_q5_1 * GGML_RESTRICT vx0 = vx;
        const block_q5_1 * GGML_RESTRICT vx1 = (const block_q5_1 *) ((const uint8_t *) vx + bx);
        const block_q8_1 * GGML_RESTRICT vy0 = vy;
        const block_q8_1 * GGML_RESTRICT vy1 = (const block_q8_1 *) ((const uint8_t *) vy + by);

        const uint8x16_t m4b = vdupq_n_u8(0x0F);
        float32x4_t sumv0    = vdupq_n_f32(0.0f);
        float32x4_t sumv1    = vdupq_n_f32(0.0f);
        float32x4_t summs0   = vdupq_n_f32(0.0f);
        float32x4_t summs1   = vdupq_n_f32(0.0f);

        int i = 0;
        for (; i + 1 < nb; i += 2) {
            for (int k = 0; k < 2; ++k) {
                const block_q5_1 * GGML_RESTRICT b_x0 = &vx0[i + k];
                const block_q5_1 * GGML_RESTRICT b_x1 = &vx1[i + k];
                const block_q8_1 * GGML_RESTRICT b_y0 = &vy0[i + k];
                const block_q8_1 * GGML_RESTRICT b_y1 = &vy1[i + k];

                uint32_t qh0;
                uint32_t qh1;
                memcpy(&qh0, b_x0->qh, sizeof(qh0));
                memcpy(&qh1, b_x1->qh, sizeof(qh1));

                const int8x16_t qh_l0 = vcombine_s8(vcreate_s8(table_b2b_0[(qh0 >>  0) & 0xFF]), vcreate_s8(table_b2b_0[(qh1 >>  0) & 0xFF]));
                const int8x16_t qh_l1 = vcombine_s8(vcreate_s8(table_b2b_0[(qh0 >>  8) & 0xFF]), vcreate_s8(table_b2b_0[(qh1 >>  8) & 0xFF]));
                const int8x16_t qh_h0 = vcombine_s8(vcreate_s8(table_b2b_0[(qh0 >> 16) & 0xFF]), vcreate_s8(table_b2b_0[(qh1 >> 16) & 0xFF]));
                const int8x16_t qh_h1 = vcombine_s8(vcreate_s8(table_b2b_0[(qh0 >> 24)       ]), vcreate_s8(table_b2b_0[(qh1 >> 24)       ]));

                const uint8x16_t v0_0 = vld1q_u8(b_x0->qs);
                const uint8x16_t v0_1 = vld1q_u8(b_x1->qs);

                const uint8x16_t p0 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(v0_0), vreinterpretq_u64_u8(v0_1)));
                const uint8x16_t p1 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(v0_0), vreinterpretq_u64_u8(v0_1)));

                const int8x16_t l0 = vorrq_s8(vreinterpretq_s8_u8(vandq_u8  (p0, m4b)), qh_l0);
                const int8x16_t l1 = vorrq_s8(vreinterpretq_s8_u8(vandq_u8  (p1, m4b)), qh_l1);
                const int8x16_t l2 = vorrq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)),   qh_h0);
                const int8x16_t l3 = vorrq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)),   qh_h1);

                const int8x16_t y0_l = vld1q_s8(b_y0->qs);
                const int8x16_t y0_h = vld1q_s8(b_y0->qs + 16);
                const int8x16_t y1_l = vld1q_s8(b_y1->qs);
                const int8x16_t y1_h = vld1q_s8(b_y1->qs + 16);

                const int8x16_t r0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));
                const int8x16_t r1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));
                const int8x16_t r2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));
                const int8x16_t r3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                uint16x4_t h_x = vdup_n_u16(b_x0->d);
                h_x = vset_lane_u16(b_x1->d, h_x, 1);
                h_x = vset_lane_u16(b_x0->m, h_x, 2);
                h_x = vset_lane_u16(b_x1->m, h_x, 3);
                uint16x4_t h_y = vdup_n_u16(b_y0->d);
                h_y = vset_lane_u16(b_y1->d, h_y, 1);
                h_y = vset_lane_u16(b_y0->s, h_y, 2);
                h_y = vset_lane_u16(b_y1->s, h_y, 3);
                const float32x4_t fx    = vcvt_f32_f16(vreinterpret_f16_u16(h_x));
                const float32x4_t fy    = vcvt_f32_f16(vreinterpret_f16_u16(h_y));
                const float32x4_t scale = vmulq_f32(vzip1q_f32(fx, fx), vcombine_f32(vget_low_f32(fy), vget_low_f32(fy)));
                const float32x4_t ms_x  = vcombine_f32(vget_high_f32(fx), vget_high_f32(fx));
                const float32x4_t ms_y  = vzip2q_f32(fy, fy);
                if (k == 0) {
                    summs0 = vmlaq_f32(summs0, ms_x, ms_y);
                } else {
                    summs1 = vmlaq_f32(summs1, ms_x, ms_y);
                }
#else
                const float mx0 = GGML_CPU_FP16_TO_FP32(b_x0->m);
                const float mx1 = GGML_CPU_FP16_TO_FP32(b_x1->m);
                const float sy0 = GGML_CPU_FP16_TO_FP32(b_y0->s);
                const float sy1 = GGML_CPU_FP16_TO_FP32(b_y1->s);
                const float32_t summs_t[4] = { mx0 * sy0, mx1 * sy0, mx0 * sy1, mx1 * sy1 };
                if (k == 0) {
                    summs0 = vaddq_f32(summs0, vld1q_f32(summs_t));
                } else {
                    summs1 = vaddq_f32(summs1, vld1q_f32(summs_t));
                }
                const float dx0 = GGML_CPU_FP16_TO_FP32(b_x0->d);
                const float dx1 = GGML_CPU_FP16_TO_FP32(b_x1->d);
                const float dy0 = GGML_CPU_FP16_TO_FP32(b_y0->d);
                const float dy1 = GGML_CPU_FP16_TO_FP32(b_y1->d);
                const float32_t _scale[4] = { dx0 * dy0, dx0 * dy1, dx1 * dy0, dx1 * dy1 };
                const float32x4_t scale = vld1q_f32(_scale);
#endif

                int32x4_t acc_a = vmmlaq_s32(vdupq_n_s32(0), l0, r0);
                int32x4_t acc_b = vmmlaq_s32(vdupq_n_s32(0), l2, r2);
                acc_a = vmmlaq_s32(acc_a, l1, r1);
                acc_b = vmmlaq_s32(acc_b, l3, r3);
                if (k == 0) {
                    sumv0 = vmlaq_f32(sumv0, vcvtq_f32_s32(vaddq_s32(acc_a, acc_b)), scale);
                } else {
                    sumv1 = vmlaq_f32(sumv1, vcvtq_f32_s32(vaddq_s32(acc_a, acc_b)), scale);
                }
            }
        }
        for (; i < nb; ++i) {
            const block_q5_1 * GGML_RESTRICT b_x0 = &vx0[i];
            const block_q5_1 * GGML_RESTRICT b_x1 = &vx1[i];
            const block_q8_1 * GGML_RESTRICT b_y0 = &vy0[i];
            const block_q8_1 * GGML_RESTRICT b_y1 = &vy1[i];

            uint32_t qh0;
            uint32_t qh1;
            memcpy(&qh0, b_x0->qh, sizeof(qh0));
            memcpy(&qh1, b_x1->qh, sizeof(qh1));

            const int8x16_t qh_l0 = vcombine_s8(vcreate_s8(table_b2b_0[(qh0 >>  0) & 0xFF]), vcreate_s8(table_b2b_0[(qh1 >>  0) & 0xFF]));
            const int8x16_t qh_l1 = vcombine_s8(vcreate_s8(table_b2b_0[(qh0 >>  8) & 0xFF]), vcreate_s8(table_b2b_0[(qh1 >>  8) & 0xFF]));
            const int8x16_t qh_h0 = vcombine_s8(vcreate_s8(table_b2b_0[(qh0 >> 16) & 0xFF]), vcreate_s8(table_b2b_0[(qh1 >> 16) & 0xFF]));
            const int8x16_t qh_h1 = vcombine_s8(vcreate_s8(table_b2b_0[(qh0 >> 24)       ]), vcreate_s8(table_b2b_0[(qh1 >> 24)       ]));

            const uint8x16_t v0_0 = vld1q_u8(b_x0->qs);
            const uint8x16_t v0_1 = vld1q_u8(b_x1->qs);

            const uint8x16_t p0 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(v0_0), vreinterpretq_u64_u8(v0_1)));
            const uint8x16_t p1 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(v0_0), vreinterpretq_u64_u8(v0_1)));

            const int8x16_t l0 = vorrq_s8(vreinterpretq_s8_u8(vandq_u8  (p0, m4b)), qh_l0);
            const int8x16_t l1 = vorrq_s8(vreinterpretq_s8_u8(vandq_u8  (p1, m4b)), qh_l1);
            const int8x16_t l2 = vorrq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)),   qh_h0);
            const int8x16_t l3 = vorrq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)),   qh_h1);

            const int8x16_t y0_l = vld1q_s8(b_y0->qs);
            const int8x16_t y0_h = vld1q_s8(b_y0->qs + 16);
            const int8x16_t y1_l = vld1q_s8(b_y1->qs);
            const int8x16_t y1_h = vld1q_s8(b_y1->qs + 16);

            const int8x16_t r0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));
            const int8x16_t r1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));
            const int8x16_t r2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));
            const int8x16_t r3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            uint16x4_t h_x = vdup_n_u16(b_x0->d);
            h_x = vset_lane_u16(b_x1->d, h_x, 1);
            h_x = vset_lane_u16(b_x0->m, h_x, 2);
            h_x = vset_lane_u16(b_x1->m, h_x, 3);
            uint16x4_t h_y = vdup_n_u16(b_y0->d);
            h_y = vset_lane_u16(b_y1->d, h_y, 1);
            h_y = vset_lane_u16(b_y0->s, h_y, 2);
            h_y = vset_lane_u16(b_y1->s, h_y, 3);
            const float32x4_t fx    = vcvt_f32_f16(vreinterpret_f16_u16(h_x));
            const float32x4_t fy    = vcvt_f32_f16(vreinterpret_f16_u16(h_y));
            const float32x4_t scale = vmulq_f32(vzip1q_f32(fx, fx), vcombine_f32(vget_low_f32(fy), vget_low_f32(fy)));
            const float32x4_t ms_x  = vcombine_f32(vget_high_f32(fx), vget_high_f32(fx));
            const float32x4_t ms_y  = vzip2q_f32(fy, fy);
            summs0 = vmlaq_f32(summs0, ms_x, ms_y);
#else
            const float mx0 = GGML_CPU_FP16_TO_FP32(b_x0->m);
            const float mx1 = GGML_CPU_FP16_TO_FP32(b_x1->m);
            const float sy0 = GGML_CPU_FP16_TO_FP32(b_y0->s);
            const float sy1 = GGML_CPU_FP16_TO_FP32(b_y1->s);
            const float32_t summs_t[4] = { mx0 * sy0, mx1 * sy0, mx0 * sy1, mx1 * sy1 };
            summs0 = vaddq_f32(summs0, vld1q_f32(summs_t));
            const float dx0 = GGML_CPU_FP16_TO_FP32(b_x0->d);
            const float dx1 = GGML_CPU_FP16_TO_FP32(b_x1->d);
            const float dy0 = GGML_CPU_FP16_TO_FP32(b_y0->d);
            const float dy1 = GGML_CPU_FP16_TO_FP32(b_y1->d);
            const float32_t _scale[4] = { dx0 * dy0, dx0 * dy1, dx1 * dy0, dx1 * dy1 };
            const float32x4_t scale = vld1q_f32(_scale);
#endif

            int32x4_t acc_a = vmmlaq_s32(vdupq_n_s32(0), l0, r0);
            int32x4_t acc_b = vmmlaq_s32(vdupq_n_s32(0), l2, r2);
            acc_a = vmmlaq_s32(acc_a, l1, r1);
            acc_b = vmmlaq_s32(acc_b, l3, r3);
            sumv0 = vmlaq_f32(sumv0, vcvtq_f32_s32(vaddq_s32(acc_a, acc_b)), scale);
        }

        sumv0  = vaddq_f32(sumv0,  sumv1);
        summs0 = vaddq_f32(summs0, summs1);
        const float32x4_t sumv2 = vextq_f32 (sumv0, sumv0, 2);
        const float32x4_t sumv3 = vaddq_f32(vzip1q_f32(sumv0, sumv2), summs0);
        vst1_f32(s,      vget_low_f32 (sumv3));
        vst1_f32(s + bs, vget_high_f32(sumv3));
        return;
    }
#endif

#if defined(__ARM_FEATURE_SVE)
    svfloat32_t sumv0 = svdup_n_f32(0.0f);
    svfloat32_t sumv1 = svdup_n_f32(0.0f);

    float summs0 = 0.0f;
    float summs1 = 0.0f;

    const int vector_length = ggml_cpu_get_sve_cnt()*8;

    switch (vector_length) {
        case 128:
            {
                const svbool_t p16 = svptrue_pat_b8(SV_VL16);
                const svbool_t p4  = svptrue_pat_b32(SV_VL4);

                for (; ib + 1 < nb; ib += 2) {
                    const block_q5_1 * GGML_RESTRICT x0 = &x[ib];
                    const block_q5_1 * GGML_RESTRICT x1 = &x[ib + 1];
                    const block_q8_1 * GGML_RESTRICT y0 = &y[ib];
                    const block_q8_1 * GGML_RESTRICT y1 = &y[ib + 1];

                    summs0 += GGML_CPU_FP16_TO_FP32(x0->m) * GGML_CPU_FP16_TO_FP32(y0->s);
                    summs1 += GGML_CPU_FP16_TO_FP32(x1->m) * GGML_CPU_FP16_TO_FP32(y1->s);

                    const svbool_t qhl0p = load_as_svbool(x0->qh, vector_length);
                    const svbool_t qhh0p = load_as_svbool(((const uint8_t *) x0->qh + 2), vector_length);
                    const svbool_t qhl1p = load_as_svbool(x1->qh, vector_length);
                    const svbool_t qhh1p = load_as_svbool(((const uint8_t *) x1->qh + 2), vector_length);

                    const svint8_t qhl0 = svdup_n_s8_z(qhl0p, 0x10);
                    const svint8_t qhh0 = svdup_n_s8_z(qhh0p, 0x10);
                    const svint8_t qhl1 = svdup_n_s8_z(qhl1p, 0x10);
                    const svint8_t qhh1 = svdup_n_s8_z(qhh1p, 0x10);

                    const svuint8_t qx0r = svld1rq_u8(p16, x0->qs);
                    const svuint8_t qx1r = svld1rq_u8(p16, x1->qs);

                    const svint8_t qx0l = svreinterpret_s8_u8(svand_n_u8_x(p16, qx0r, 0x0F));
                    const svint8_t qx0h = svreinterpret_s8_u8(svlsr_n_u8_x(p16, qx0r, 0x04));
                    const svint8_t qx1l = svreinterpret_s8_u8(svand_n_u8_x(p16, qx1r, 0x0F));
                    const svint8_t qx1h = svreinterpret_s8_u8(svlsr_n_u8_x(p16, qx1r, 0x04));

                    const svint8_t qx0lf = svreinterpret_s8_u8(svorr_u8_x(p16, svreinterpret_u8_s8(qx0l), svreinterpret_u8_s8(qhl0)));
                    const svint8_t qx0hf = svreinterpret_s8_u8(svorr_u8_x(p16, svreinterpret_u8_s8(qx0h), svreinterpret_u8_s8(qhh0)));
                    const svint8_t qx1lf = svreinterpret_s8_u8(svorr_u8_x(p16, svreinterpret_u8_s8(qx1l), svreinterpret_u8_s8(qhl1)));
                    const svint8_t qx1hf = svreinterpret_s8_u8(svorr_u8_x(p16, svreinterpret_u8_s8(qx1h), svreinterpret_u8_s8(qhh1)));

                    const svint8_t qy0l = svld1_s8(p16, y0->qs);
                    const svint8_t qy0h = svld1_s8(p16, y0->qs + 16);
                    const svint8_t qy1l = svld1_s8(p16, y1->qs);
                    const svint8_t qy1h = svld1_s8(p16, y1->qs + 16);

                    sumv0 = svmla_n_f32_x(p4, sumv0, svcvt_f32_s32_x(p4, svadd_s32_x(p4,
                                    svdot_s32(svdup_n_s32(0), qx0lf, qy0l),
                                    svdot_s32(svdup_n_s32(0), qx0hf, qy0h))), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d));
                    sumv1 = svmla_n_f32_x(p4, sumv1, svcvt_f32_s32_x(p4, svadd_s32_x(p4,
                                    svdot_s32(svdup_n_s32(0), qx1lf, qy1l),
                                    svdot_s32(svdup_n_s32(0), qx1hf, qy1h))), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d));
                }

                sumf = svaddv_f32(p4, svadd_f32_x(p4, sumv0, sumv1)) + summs0 + summs1;
            } break;
        case 256:
        case 512:
            {
                const svbool_t p32  = svptrue_pat_b8(SV_VL32);
                const svbool_t p16h = svptrue_pat_b8(SV_VL16);
                const svbool_t p16l = svnot_b_z(p32, p16h);
                const svbool_t p8   = svptrue_pat_b32(SV_VL8);

                for (; ib + 1 < nb; ib += 2) {
                    const block_q5_1 * GGML_RESTRICT x0 = &x[ib];
                    const block_q5_1 * GGML_RESTRICT x1 = &x[ib + 1];
                    const block_q8_1 * GGML_RESTRICT y0 = &y[ib];
                    const block_q8_1 * GGML_RESTRICT y1 = &y[ib + 1];

                    summs0 += GGML_CPU_FP16_TO_FP32(x0->m) * GGML_CPU_FP16_TO_FP32(y0->s);
                    summs1 += GGML_CPU_FP16_TO_FP32(x1->m) * GGML_CPU_FP16_TO_FP32(y1->s);

                    const svbool_t qhbits0p = load_as_svbool(x0->qh, vector_length);
                    const svbool_t qhbits1p = load_as_svbool(x1->qh, vector_length);
                    const svint8_t qhbits0 = svdup_n_s8_z(qhbits0p, 0x10);
                    const svint8_t qhbits1 = svdup_n_s8_z(qhbits1p, 0x10);

                    const svuint8_t qx0r = svld1rq_u8(p32, x0->qs);
                    const svuint8_t qx1r = svld1rq_u8(p32, x1->qs);

                    const svint8_t qx0 = svreinterpret_s8_u8(svlsr_n_u8_m(p16l, svand_n_u8_m(p16h, qx0r, 0x0F), 0x04));
                    const svint8_t qx1 = svreinterpret_s8_u8(svlsr_n_u8_m(p16l, svand_n_u8_m(p16h, qx1r, 0x0F), 0x04));

                    const svint8_t qx0f = svreinterpret_s8_u8(svorr_u8_x(p32, svreinterpret_u8_s8(qx0), svreinterpret_u8_s8(qhbits0)));
                    const svint8_t qx1f = svreinterpret_s8_u8(svorr_u8_x(p32, svreinterpret_u8_s8(qx1), svreinterpret_u8_s8(qhbits1)));

                    const svint8_t qy0 = svld1_s8(p32, y0->qs);
                    const svint8_t qy1 = svld1_s8(p32, y1->qs);

                    sumv0 = svmla_n_f32_x(p8, sumv0, svcvt_f32_s32_x(p8,
                                svdot_s32(svdup_n_s32(0), qx0f, qy0)), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d));
                    sumv1 = svmla_n_f32_x(p8, sumv1, svcvt_f32_s32_x(p8,
                                svdot_s32(svdup_n_s32(0), qx1f, qy1)), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d));
                }

                sumf = svaddv_f32(p8, svadd_f32_x(p8, sumv0, sumv1)) + summs0 + summs1;
            } break;
        default:
            break;
    }

#elif defined(__ARM_NEON)
    float32x4_t sumv0 = vdupq_n_f32(0.0f);
    float32x4_t sumv1 = vdupq_n_f32(0.0f);

    float summs0 = 0.0f;
    float summs1 = 0.0f;

    uint32_t qh0;
    uint32_t qh1;

    uint64_t tmp0[4];
    uint64_t tmp1[4];

    for (; ib + 1 < nb; ib += 2) {
        const block_q5_1 * GGML_RESTRICT x0 = &x[ib];
        const block_q5_1 * GGML_RESTRICT x1 = &x[ib + 1];
        const block_q8_1 * GGML_RESTRICT y0 = &y[ib];
        const block_q8_1 * GGML_RESTRICT y1 = &y[ib + 1];

        const uint8x16_t m4b = vdupq_n_u8(0x0F);

        summs0 += GGML_CPU_FP16_TO_FP32(x0->m) * GGML_CPU_FP16_TO_FP32(y0->s);
        summs1 += GGML_CPU_FP16_TO_FP32(x1->m) * GGML_CPU_FP16_TO_FP32(y1->s);

        // extract the 5th bit via lookup table ((b) << 4)
        memcpy(&qh0, x0->qh, sizeof(qh0));
        memcpy(&qh1, x1->qh, sizeof(qh1));

        tmp0[0] = table_b2b_0[(qh0 >>  0) & 0xFF];
        tmp0[1] = table_b2b_0[(qh0 >>  8) & 0xFF];
        tmp0[2] = table_b2b_0[(qh0 >> 16) & 0xFF];
        tmp0[3] = table_b2b_0[(qh0 >> 24)       ];

        tmp1[0] = table_b2b_0[(qh1 >>  0) & 0xFF];
        tmp1[1] = table_b2b_0[(qh1 >>  8) & 0xFF];
        tmp1[2] = table_b2b_0[(qh1 >> 16) & 0xFF];
        tmp1[3] = table_b2b_0[(qh1 >> 24)       ];

        const int8x16_t qhl0 = vld1q_s8((const int8_t *)(tmp0 + 0));
        const int8x16_t qhh0 = vld1q_s8((const int8_t *)(tmp0 + 2));
        const int8x16_t qhl1 = vld1q_s8((const int8_t *)(tmp1 + 0));
        const int8x16_t qhh1 = vld1q_s8((const int8_t *)(tmp1 + 2));

        const uint8x16_t v0_0 = vld1q_u8(x0->qs);
        const uint8x16_t v0_1 = vld1q_u8(x1->qs);

        // 4-bit -> 8-bit
        const int8x16_t v0_0l = vreinterpretq_s8_u8(vandq_u8  (v0_0, m4b));
        const int8x16_t v0_0h = vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4));
        const int8x16_t v0_1l = vreinterpretq_s8_u8(vandq_u8  (v0_1, m4b));
        const int8x16_t v0_1h = vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4));

        // add high bit
        const int8x16_t v0_0lf = vorrq_s8(v0_0l, qhl0);
        const int8x16_t v0_0hf = vorrq_s8(v0_0h, qhh0);
        const int8x16_t v0_1lf = vorrq_s8(v0_1l, qhl1);
        const int8x16_t v0_1hf = vorrq_s8(v0_1h, qhh1);

        // load y
        const int8x16_t v1_0l = vld1q_s8(y0->qs);
        const int8x16_t v1_0h = vld1q_s8(y0->qs + 16);
        const int8x16_t v1_1l = vld1q_s8(y1->qs);
        const int8x16_t v1_1h = vld1q_s8(y1->qs + 16);

        sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(vaddq_s32(
                        ggml_vdotq_s32(vdupq_n_s32(0), v0_0lf, v1_0l),
                        ggml_vdotq_s32(vdupq_n_s32(0), v0_0hf, v1_0h))), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d));
        sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(vaddq_s32(
                        ggml_vdotq_s32(vdupq_n_s32(0), v0_1lf, v1_1l),
                        ggml_vdotq_s32(vdupq_n_s32(0), v0_1hf, v1_1h))), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d));
    }

    sumf = vaddvq_f32(sumv0) + vaddvq_f32(sumv1) + summs0 + summs1;

#endif
    for (; ib < nb; ++ib) {
        uint32_t qh;
        memcpy(&qh, x[ib].qh, sizeof(qh));

        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const uint8_t xh_0 = ((qh >> (j +  0)) << 4) & 0x10;
            const uint8_t xh_1 = ((qh >> (j + 12))     ) & 0x10;

            const int32_t x0 = (x[ib].qs[j] & 0xF) | xh_0;
            const int32_t x1 = (x[ib].qs[j] >>  4) | xh_1;

            sumi0 += (x0 * y[ib].qs[j]);
            sumi1 += (x1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d))*sumi + GGML_CPU_FP16_TO_FP32(x[ib].m)*GGML_CPU_FP16_TO_FP32(y[ib].s);
    }

    *s = sumf;
}

#if defined(__ARM_FEATURE_SVE) && defined(__ARM_FEATURE_MATMUL_INT8)
static inline uint64_t ggml_q8_0_pack_d_2x2(const block_q8_0 * GGML_RESTRICT x0, const block_q8_0 * GGML_RESTRICT x1,
                                            const block_q8_0 * GGML_RESTRICT y0, const block_q8_0 * GGML_RESTRICT y1) {
    return (uint64_t) x0->d | ((uint64_t) x1->d << 16) | ((uint64_t) y0->d << 32) | ((uint64_t) y1->d << 48);
}

// Scales of a 2x2 smmla tile, laid out as [y0x0, y0x1, y1x0, y1x1] in a 128-bit segment.
// d holds the four fp16 scales packed as [dx0, dx1, dy0, dy1] per 64-bit lane (see ggml_q8_0_pack_d_2x2); idx_dx/idx_dy
// move the wanted value into the even half of each 32-bit lane, which is the half svcvt_f32_f16 converts.
static inline svfloat32_t ggml_sve_q8_0_scale_2x2(svuint64_t d, svuint16_t idx_dx, svuint16_t idx_dy) {
    const svfloat16_t dh = svreinterpret_f16_u64(d);

    return svmul_f32_x(svptrue_b32(),
                       svcvt_f32_f16_x(svptrue_b32(), svtbl_f16(dh, idx_dx)),
                       svcvt_f32_f16_x(svptrue_b32(), svtbl_f16(dh, idx_dy)));
}

// One 2x2 smmla tile of a block at VL256: segment 0 sums bytes {0-7, 16-23}, segment 1 sums bytes {8-15, 24-31}.
static inline svint32_t ggml_sve_q8_0_mmla_2x2_256(const block_q8_0 * GGML_RESTRICT bx0, const block_q8_0 * GGML_RESTRICT bx1,
                                                   const block_q8_0 * GGML_RESTRICT by0, const block_q8_0 * GGML_RESTRICT by1) {
    const svbool_t pg8_32 = svptrue_pat_b8(SV_VL32);

    const svint8_t x0 = svld1_s8(pg8_32, bx0->qs);
    const svint8_t x1 = svld1_s8(pg8_32, bx1->qs);
    const svint8_t y0 = svld1_s8(pg8_32, by0->qs);
    const svint8_t y1 = svld1_s8(pg8_32, by1->qs);

    svint8_t l0 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(x0), svreinterpret_s64_s8(x1)));
    svint8_t l1 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(x0), svreinterpret_s64_s8(x1)));
    svint8_t r0 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(y0), svreinterpret_s64_s8(y1)));
    svint8_t r1 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(y0), svreinterpret_s64_s8(y1)));

    return svmmla_s32(svmmla_s32(svdup_n_s32(0), r0, l0), r1, l1);
}
#endif

void ggml_vec_dot_q8_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    assert(n % qk == 0);
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q8_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

#if defined(__ARM_FEATURE_SVE) && defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const int vector_length = ggml_cpu_get_sve_cnt()*8;

        // other vector lengths fall back to the NEON i8mm path below
        if (vector_length == 128 || vector_length == 256) {
            const block_q8_0 * GGML_RESTRICT vx0 = vx;
            const block_q8_0 * GGML_RESTRICT vx1 = (const block_q8_0 *) ((const uint8_t*)vx + bx);
            const block_q8_0 * GGML_RESTRICT vy0 = vy;
            const block_q8_0 * GGML_RESTRICT vy1 = (const block_q8_0 *) ((const uint8_t*)vy + by);

            // svtbl indices for ggml_sve_q8_0_scale_2x2: segment 0 takes the scales from 64-bit lane 0, segment 1 from lane 1
            static const uint16_t idx_dx_arr[16] = {
                0, 0, 1, 0, 0, 0, 1, 0,  4, 0, 5, 0, 4, 0, 5, 0,
            };
            static const uint16_t idx_dy_arr[16] = {
                2, 0, 2, 0, 3, 0, 3, 0,  6, 0, 6, 0, 7, 0, 7, 0,
            };
            const svuint16_t idx_dx = svld1_u16(svptrue_b16(), idx_dx_arr);
            const svuint16_t idx_dy = svld1_u16(svptrue_b16(), idx_dy_arr);

            svfloat32_t sum = svdup_n_f32(0.0f);

            switch (vector_length) {
                case 128:
                    {
                        const svbool_t pg128_all = svptrue_pat_b8(SV_VL16);

                        for (int i = 0; i < nb; ++i) {
                            const svint8_t x0_l = svld1_s8(pg128_all, vx0[i].qs);
                            const svint8_t x0_h = svld1_s8(pg128_all, vx0[i].qs + 16);
                            const svint8_t x1_l = svld1_s8(pg128_all, vx1[i].qs);
                            const svint8_t x1_h = svld1_s8(pg128_all, vx1[i].qs + 16);

                            const svint8_t y0_l = svld1_s8(pg128_all, vy0[i].qs);
                            const svint8_t y0_h = svld1_s8(pg128_all, vy0[i].qs + 16);
                            const svint8_t y1_l = svld1_s8(pg128_all, vy1[i].qs);
                            const svint8_t y1_h = svld1_s8(pg128_all, vy1[i].qs + 16);

                            svint8_t l0 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(x0_l), svreinterpret_s64_s8(x1_l)));
                            svint8_t l1 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(x0_l), svreinterpret_s64_s8(x1_l)));
                            svint8_t l2 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(x0_h), svreinterpret_s64_s8(x1_h)));
                            svint8_t l3 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(x0_h), svreinterpret_s64_s8(x1_h)));

                            svint8_t r0 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(y0_l), svreinterpret_s64_s8(y1_l)));
                            svint8_t r1 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(y0_l), svreinterpret_s64_s8(y1_l)));
                            svint8_t r2 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(y0_h), svreinterpret_s64_s8(y1_h)));
                            svint8_t r3 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(y0_h), svreinterpret_s64_s8(y1_h)));

                            svint32_t sumi = svmmla_s32(svmmla_s32(svmmla_s32(svmmla_s32(svdup_n_s32(0), r0, l0), r1, l1), r2, l2), r3, l3);

                            const svuint64_t d = svdup_n_u64(ggml_q8_0_pack_d_2x2(&vx0[i], &vx1[i], &vy0[i], &vy1[i]));

                            sum = svmla_f32_x(svptrue_b32(), sum, svcvt_f32_s32_x(svptrue_b32(), sumi),
                                              ggml_sve_q8_0_scale_2x2(d, idx_dx, idx_dy));
                        }
                    }
                    break;
                default: // 256
                    {
                        const svbool_t pg32_4 = svptrue_pat_b32(SV_VL4);

                        // Two blocks per iteration: fold the segments of each tile in integer so that segment 0 holds
                        // block i and segment 1 block i + 1, each converted to fp32 as one exact sum, as on NEON.
                        int i = 0;
                        for (; i + 1 < nb; i += 2) {
                            const svint32_t a = ggml_sve_q8_0_mmla_2x2_256(&vx0[i],     &vx1[i],     &vy0[i],     &vy1[i]);
                            const svint32_t b = ggml_sve_q8_0_mmla_2x2_256(&vx0[i + 1], &vx1[i + 1], &vy0[i + 1], &vy1[i + 1]);

                            // [a0 + a1, b0 + b1]
                            const svint32_t sumi = svadd_s32_x(svptrue_b32(), svext_s32(a, b, 4), svsel_s32(pg32_4, a, b));

                            const svuint64_t d = svdupq_n_u64(ggml_q8_0_pack_d_2x2(&vx0[i],     &vx1[i],     &vy0[i],     &vy1[i]),
                                                              ggml_q8_0_pack_d_2x2(&vx0[i + 1], &vx1[i + 1], &vy0[i + 1], &vy1[i + 1]));

                            sum = svmla_f32_x(svptrue_b32(), sum, svcvt_f32_s32_x(svptrue_b32(), sumi),
                                              ggml_sve_q8_0_scale_2x2(d, idx_dx, idx_dy));
                        }

                        sum = svadd_f32_x(svptrue_b32(), sum, svext_f32(sum, sum, 4));

                        if (i < nb) {
                            svint32_t sumi = ggml_sve_q8_0_mmla_2x2_256(&vx0[i], &vx1[i], &vy0[i], &vy1[i]);
                            sumi = svadd_s32_x(svptrue_b32(), sumi, svext_s32(sumi, sumi, 4));

                            const svuint64_t d = svdup_n_u64(ggml_q8_0_pack_d_2x2(&vx0[i], &vx1[i], &vy0[i], &vy1[i]));

                            sum = svmla_f32_x(svptrue_b32(), sum, svcvt_f32_s32_x(svptrue_b32(), sumi),
                                              ggml_sve_q8_0_scale_2x2(d, idx_dx, idx_dy));
                        }
                    }
                    break;
            }

            const svbool_t pg32_2 = svptrue_pat_b32(SV_VL2);
            svst1_f32(pg32_2, s, sum);
            svst1_f32(pg32_2, s + bs, svext_f32(sum, sum, 2));

            return;
        }
    }
#endif

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_q8_0 * GGML_RESTRICT vx0 = vx;
        const block_q8_0 * GGML_RESTRICT vx1 = (const block_q8_0 *) ((const uint8_t*)vx + bx);
        const block_q8_0 * GGML_RESTRICT vy0 = vy;
        const block_q8_0 * GGML_RESTRICT vy1 = (const block_q8_0 *) ((const uint8_t*)vy + by);

        float32x4_t sumv0 = vdupq_n_f32(0.0f);
        float32x4_t sumv1 = vdupq_n_f32(0.0f);

        int i = 0;
        for (; i + 1 < nb; i += 2) {
            const block_q8_0 * GGML_RESTRICT b_x0_0 = &vx0[i];
            const block_q8_0 * GGML_RESTRICT b_x1_0 = &vx1[i];
            const block_q8_0 * GGML_RESTRICT b_y0_0 = &vy0[i];
            const block_q8_0 * GGML_RESTRICT b_y1_0 = &vy1[i];

            const block_q8_0 * GGML_RESTRICT b_x0_1 = &vx0[i + 1];
            const block_q8_0 * GGML_RESTRICT b_x1_1 = &vx1[i + 1];
            const block_q8_0 * GGML_RESTRICT b_y0_1 = &vy0[i + 1];
            const block_q8_0 * GGML_RESTRICT b_y1_1 = &vy1[i + 1];

            // block 0
            const int8x16_t x0_l0 = vld1q_s8(b_x0_0->qs);
            const int8x16_t x0_h0 = vld1q_s8(b_x0_0->qs + 16);
            const int8x16_t x1_l0 = vld1q_s8(b_x1_0->qs);
            const int8x16_t x1_h0 = vld1q_s8(b_x1_0->qs + 16);

            const int8x16_t y0_l0 = vld1q_s8(b_y0_0->qs);
            const int8x16_t y0_h0 = vld1q_s8(b_y0_0->qs + 16);
            const int8x16_t y1_l0 = vld1q_s8(b_y1_0->qs);
            const int8x16_t y1_h0 = vld1q_s8(b_y1_0->qs + 16);

            const int8x16_t l0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x0_l0), vreinterpretq_s64_s8(x1_l0)));
            const int8x16_t l1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x0_l0), vreinterpretq_s64_s8(x1_l0)));
            const int8x16_t l2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x0_h0), vreinterpretq_s64_s8(x1_h0)));
            const int8x16_t l3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x0_h0), vreinterpretq_s64_s8(x1_h0)));

            const int8x16_t r0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_l0), vreinterpretq_s64_s8(y1_l0)));
            const int8x16_t r1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_l0), vreinterpretq_s64_s8(y1_l0)));
            const int8x16_t r2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_h0), vreinterpretq_s64_s8(y1_h0)));
            const int8x16_t r3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_h0), vreinterpretq_s64_s8(y1_h0)));

            int32x4_t acc0a = vmmlaq_s32(vdupq_n_s32(0), l0, r0);
            int32x4_t acc0b = vmmlaq_s32(vdupq_n_s32(0), l2, r2);
            acc0a = vmmlaq_s32(acc0a, l1, r1);
            acc0b = vmmlaq_s32(acc0b, l3, r3);
            const int32x4_t acc0 = vaddq_s32(acc0a, acc0b);

            // block 1
            const int8x16_t x0_l1 = vld1q_s8(b_x0_1->qs);
            const int8x16_t x0_h1 = vld1q_s8(b_x0_1->qs + 16);
            const int8x16_t x1_l1 = vld1q_s8(b_x1_1->qs);
            const int8x16_t x1_h1 = vld1q_s8(b_x1_1->qs + 16);

            const int8x16_t y0_l1 = vld1q_s8(b_y0_1->qs);
            const int8x16_t y0_h1 = vld1q_s8(b_y0_1->qs + 16);
            const int8x16_t y1_l1 = vld1q_s8(b_y1_1->qs);
            const int8x16_t y1_h1 = vld1q_s8(b_y1_1->qs + 16);

            const int8x16_t m0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x0_l1), vreinterpretq_s64_s8(x1_l1)));
            const int8x16_t m1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x0_l1), vreinterpretq_s64_s8(x1_l1)));
            const int8x16_t m2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x0_h1), vreinterpretq_s64_s8(x1_h1)));
            const int8x16_t m3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x0_h1), vreinterpretq_s64_s8(x1_h1)));

            const int8x16_t s0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_l1), vreinterpretq_s64_s8(y1_l1)));
            const int8x16_t s1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_l1), vreinterpretq_s64_s8(y1_l1)));
            const int8x16_t s2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_h1), vreinterpretq_s64_s8(y1_h1)));
            const int8x16_t s3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_h1), vreinterpretq_s64_s8(y1_h1)));

            int32x4_t acc1a = vmmlaq_s32(vdupq_n_s32(0), m0, s0);
            int32x4_t acc1b = vmmlaq_s32(vdupq_n_s32(0), m2, s2);
            acc1a = vmmlaq_s32(acc1a, m1, s1);
            acc1b = vmmlaq_s32(acc1b, m3, s3);
            const int32x4_t acc1 = vaddq_s32(acc1a, acc1b);

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            uint16x4_t hdx = vdup_n_u16(0);
            hdx = vld1_lane_u16(&b_x0_0->d, hdx, 0);
            hdx = vld1_lane_u16(&b_x1_0->d, hdx, 1);
            hdx = vld1_lane_u16(&b_x0_1->d, hdx, 2);
            hdx = vld1_lane_u16(&b_x1_1->d, hdx, 3);
            uint16x4_t hdy = vdup_n_u16(0);
            hdy = vld1_lane_u16(&b_y0_0->d, hdy, 0);
            hdy = vld1_lane_u16(&b_y1_0->d, hdy, 1);
            hdy = vld1_lane_u16(&b_y0_1->d, hdy, 2);
            hdy = vld1_lane_u16(&b_y1_1->d, hdy, 3);
            const float32x4_t fdx = vcvt_f32_f16(vreinterpret_f16_u16(hdx));
            const float32x4_t fdy = vcvt_f32_f16(vreinterpret_f16_u16(hdy));
            const float32x4_t scale0 = vmulq_f32(vzip1q_f32(fdx, fdx), vcombine_f32(vget_low_f32(fdy), vget_low_f32(fdy)));
            const float32x4_t scale1 = vmulq_f32(vzip2q_f32(fdx, fdx), vcombine_f32(vget_high_f32(fdy), vget_high_f32(fdy)));
#else
            const float dx0_0 = GGML_CPU_FP16_TO_FP32(b_x0_0->d);
            const float dx1_0 = GGML_CPU_FP16_TO_FP32(b_x1_0->d);
            const float dy0_0 = GGML_CPU_FP16_TO_FP32(b_y0_0->d);
            const float dy1_0 = GGML_CPU_FP16_TO_FP32(b_y1_0->d);
            const float32x4_t scale0 = vmulq_f32(
                vcombine_f32(vdup_n_f32(dx0_0), vdup_n_f32(dx1_0)),
                vcombine_f32(vset_lane_f32(dy1_0, vdup_n_f32(dy0_0), 1), vset_lane_f32(dy1_0, vdup_n_f32(dy0_0), 1)));
            const float dx0_1 = GGML_CPU_FP16_TO_FP32(b_x0_1->d);
            const float dx1_1 = GGML_CPU_FP16_TO_FP32(b_x1_1->d);
            const float dy0_1 = GGML_CPU_FP16_TO_FP32(b_y0_1->d);
            const float dy1_1 = GGML_CPU_FP16_TO_FP32(b_y1_1->d);
            const float32x4_t scale1 = vmulq_f32(
                vcombine_f32(vdup_n_f32(dx0_1), vdup_n_f32(dx1_1)),
                vcombine_f32(vset_lane_f32(dy1_1, vdup_n_f32(dy0_1), 1), vset_lane_f32(dy1_1, vdup_n_f32(dy0_1), 1)));
#endif
            sumv0 = vmlaq_f32(sumv0, vcvtq_f32_s32(acc0), scale0);
            sumv1 = vmlaq_f32(sumv1, vcvtq_f32_s32(acc1), scale1);
        }

        sumv0 = vaddq_f32(sumv0, sumv1);

        for (; i < nb; i++) {
            const block_q8_0 * GGML_RESTRICT b_x0 = &vx0[i];
            const block_q8_0 * GGML_RESTRICT b_y0 = &vy0[i];
            const block_q8_0 * GGML_RESTRICT b_x1 = &vx1[i];
            const block_q8_0 * GGML_RESTRICT b_y1 = &vy1[i];

            const int8x16_t x0_l = vld1q_s8(b_x0->qs);
            const int8x16_t x0_h = vld1q_s8(b_x0->qs + 16);
            const int8x16_t x1_l = vld1q_s8(b_x1->qs);
            const int8x16_t x1_h = vld1q_s8(b_x1->qs + 16);

            const int8x16_t y0_l = vld1q_s8(b_y0->qs);
            const int8x16_t y0_h = vld1q_s8(b_y0->qs + 16);
            const int8x16_t y1_l = vld1q_s8(b_y1->qs);
            const int8x16_t y1_h = vld1q_s8(b_y1->qs + 16);

            const float dx0 = GGML_CPU_FP16_TO_FP32(b_x0->d);
            const float dx1 = GGML_CPU_FP16_TO_FP32(b_x1->d);
            const float dy0 = GGML_CPU_FP16_TO_FP32(b_y0->d);
            const float dy1 = GGML_CPU_FP16_TO_FP32(b_y1->d);
            const float32x2_t vdy = vset_lane_f32(dy1, vdup_n_f32(dy0), 1);
            const float32x4_t scale = vmulq_f32(vcombine_f32(vdup_n_f32(dx0), vdup_n_f32(dx1)), vcombine_f32(vdy, vdy));

            const int8x16_t l0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x0_l), vreinterpretq_s64_s8(x1_l)));
            const int8x16_t l1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x0_l), vreinterpretq_s64_s8(x1_l)));
            const int8x16_t l2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x0_h), vreinterpretq_s64_s8(x1_h)));
            const int8x16_t l3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x0_h), vreinterpretq_s64_s8(x1_h)));

            const int8x16_t r0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));
            const int8x16_t r1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));
            const int8x16_t r2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));
            const int8x16_t r3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));

            int32x4_t acc_a = vmmlaq_s32(vdupq_n_s32(0), l0, r0);
            int32x4_t acc_b = vmmlaq_s32(vdupq_n_s32(0), l2, r2);
            acc_a = vmmlaq_s32(acc_a, l1, r1);
            acc_b = vmmlaq_s32(acc_b, l3, r3);
            sumv0 = vmlaq_f32(sumv0, vcvtq_f32_s32(vaddq_s32(acc_a, acc_b)), scale);
        }

        float32x4_t sumv_e = vextq_f32 (sumv0, sumv0, 2);
        float32x4_t sumv2  = vzip1q_f32(sumv0, sumv_e);

        vst1_f32(s,      vget_low_f32 (sumv2));
        vst1_f32(s + bs, vget_high_f32(sumv2));

        return;
    }
#endif

    int ib = 0;
    float sumf = 0;

#if defined(__ARM_FEATURE_SVE)
    svfloat32_t sumv0 = svdup_n_f32(0.0f);
    svfloat32_t sumv1 = svdup_n_f32(0.0f);

    const int vector_length = ggml_cpu_get_sve_cnt()*8;

    //VLA Implementation for SVE
    switch (vector_length) {
        case 128:
            {
                // predicate for activating lanes for 16 Int8 elements
                const svbool_t ph16 = svptrue_pat_b8 (SV_VL16);
                const svbool_t pl16 = svptrue_pat_b32(SV_VL4);

                for (; ib + 1 < nb; ib += 2) {
                    const block_q8_0 * GGML_RESTRICT x0 = &x[ib + 0];
                    const block_q8_0 * GGML_RESTRICT x1 = &x[ib + 1];
                    const block_q8_0 * GGML_RESTRICT y0 = &y[ib + 0];
                    const block_q8_0 * GGML_RESTRICT y1 = &y[ib + 1];

                    // load x
                    const svint8_t qx0_0 = svld1_s8(ph16, x0->qs);
                    const svint8_t qx0_1 = svld1_s8(ph16, x0->qs+16);
                    const svint8_t qx1_0 = svld1_s8(ph16, x1->qs);
                    const svint8_t qx1_1 = svld1_s8(ph16, x1->qs+16);

                    // load y
                    const svint8_t qy0_0 = svld1_s8(ph16, y0->qs);
                    const svint8_t qy0_1 = svld1_s8(ph16, y0->qs+16);
                    const svint8_t qy1_0 = svld1_s8(ph16, y1->qs);
                    const svint8_t qy1_1 = svld1_s8(ph16, y1->qs+16);

                    sumv0 = svmla_n_f32_x(pl16, sumv0, svcvt_f32_s32_x(pl16, svadd_x(pl16,
                                    svdot_s32(svdup_n_s32(0), qx0_0, qy0_0),
                                    svdot_s32(svdup_n_s32(0), qx0_1, qy0_1))), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d));
                    sumv1 = svmla_n_f32_x(pl16, sumv1, svcvt_f32_s32_x(pl16, svadd_x(pl16,
                                    svdot_s32(svdup_n_s32(0), qx1_0, qy1_0),
                                    svdot_s32(svdup_n_s32(0), qx1_1, qy1_1))), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d));
                }

                sumf = svaddv_f32(pl16, svadd_f32_x(pl16, sumv0, sumv1));
            } break;
        case 256:
            {
                //printf("sve256");
                for (; ib + 1 < nb; ib += 2) {
                    const block_q8_0 * GGML_RESTRICT x0 = &x[ib + 0];
                    const block_q8_0 * GGML_RESTRICT x1 = &x[ib + 1];
                    const block_q8_0 * GGML_RESTRICT y0 = &y[ib + 0];
                    const block_q8_0 * GGML_RESTRICT y1 = &y[ib + 1];

                    // load x
                    const svint8_t qx0 = svld1_s8(svptrue_b8(), x0->qs);
                    const svint8_t qx1 = svld1_s8(svptrue_b8(), x1->qs);

                    // load y
                    const svint8_t qy0 = svld1_s8(svptrue_b8(), y0->qs);
                    const svint8_t qy1 = svld1_s8(svptrue_b8(), y1->qs);

                    sumv0 = svmla_n_f32_x(svptrue_b32(), sumv0, svcvt_f32_s32_x(svptrue_b32(),
                                svdot_s32(svdup_n_s32(0), qx0, qy0)), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d));
                    sumv1 = svmla_n_f32_x(svptrue_b32(), sumv1, svcvt_f32_s32_x(svptrue_b32(),
                                svdot_s32(svdup_n_s32(0), qx1, qy1)), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d));
                }

                sumf = svaddv_f32(svptrue_b32(), svadd_f32_x(svptrue_b32(), sumv0, sumv1));
            } break;
        case 512:
            {
                // predicate for activating high 256 bit
                const svbool_t ph32 = svptrue_pat_b8(SV_VL32);
                // predicate for activating low 256 bit
                const svbool_t pl32 = svnot_b_z(svptrue_b8(), ph32);

                // predicate for activating high lanes for 8 float32 elements
                const svbool_t ph8 = svptrue_pat_b32(SV_VL8);
                // predicate for activating low lanes for 8 float32 elements
                const svbool_t pl8 = svnot_b_z(svptrue_b32(), ph8);

                svfloat32_t sumv00 = svdup_n_f32(0.0f);

                for (; ib + 1 < nb; ib += 2) {
                    const block_q8_0 * GGML_RESTRICT x0 = &x[ib + 0];
                    const block_q8_0 * GGML_RESTRICT x1 = &x[ib + 1];
                    const block_q8_0 * GGML_RESTRICT y0 = &y[ib + 0];
                    const block_q8_0 * GGML_RESTRICT y1 = &y[ib + 1];

                    //load 32 int8_t in first half of vector and put another 32 int8_t in second vector lower bits
                    // and add them to make one 64 element vector
                    // load x
                    const svint8_t qx_32 = svld1_s8(ph32, x0->qs);
                          svint8_t qx_64 = svld1_s8(pl32, x0->qs + 2);

                    qx_64 = svadd_s8_x(svptrue_b8(), qx_32, qx_64);

                    // load y
                    const svint8_t qy_32 = svld1_s8(ph32, y0->qs);
                          svint8_t qy_64 = svld1_s8(pl32, y0->qs + 2);

                    qy_64 = svadd_s8_x(svptrue_b8(), qy_32, qy_64);

                    // scale creation
                    const float32_t deq1 = GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d);
                    const float32_t deq2 = GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d);

                    // duplicate deq1 in first half of vector and deq2 in second half of vector
                    const svfloat32_t temp = svdup_f32_m(svdup_f32_z(ph8, deq1), pl8, deq2);

                    const svfloat32_t sumvt = svcvt_f32_s32_x(svptrue_b32(), svdot_s32(svdup_n_s32(0), qx_64, qy_64));

                    sumv00 = svmla_f32_m(svptrue_b32(), sumv00, sumvt, temp);
                }

                sumf = svaddv_f32(svptrue_b32(), sumv00);
                break;
            }
        default:
            assert(false && "Unsupported vector length");
            break;
    }
#elif defined(__ARM_NEON)
    float32x4_t sumv0 = vdupq_n_f32(0.0f);
    float32x4_t sumv1 = vdupq_n_f32(0.0f);

    for (; ib + 1 < nb; ib += 2) {
        const block_q8_0 * GGML_RESTRICT x0 = &x[ib + 0];
        const block_q8_0 * GGML_RESTRICT x1 = &x[ib + 1];
        const block_q8_0 * GGML_RESTRICT y0 = &y[ib + 0];
        const block_q8_0 * GGML_RESTRICT y1 = &y[ib + 1];

        const int8x16_t x0_0 = vld1q_s8(x0->qs);
        const int8x16_t x0_1 = vld1q_s8(x0->qs + 16);
        const int8x16_t x1_0 = vld1q_s8(x1->qs);
        const int8x16_t x1_1 = vld1q_s8(x1->qs + 16);

        // load y
        const int8x16_t y0_0 = vld1q_s8(y0->qs);
        const int8x16_t y0_1 = vld1q_s8(y0->qs + 16);
        const int8x16_t y1_0 = vld1q_s8(y1->qs);
        const int8x16_t y1_1 = vld1q_s8(y1->qs + 16);

        sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(vaddq_s32(
                        ggml_vdotq_s32(vdupq_n_s32(0), x0_0, y0_0),
                        ggml_vdotq_s32(vdupq_n_s32(0), x0_1, y0_1))), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d));

        sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(vaddq_s32(
                        ggml_vdotq_s32(vdupq_n_s32(0), x1_0, y1_0),
                        ggml_vdotq_s32(vdupq_n_s32(0), x1_1, y1_1))), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d));
    }

    sumf = vaddvq_f32(sumv0) + vaddvq_f32(sumv1);
#endif
    for (; ib < nb; ++ib) {
        int sumi = 0;

        for (int j = 0; j < qk; j++) {
            sumi += x[ib].qs[j]*y[ib].qs[j];
        }

        sumf += sumi*(GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d));
    }

    *s = sumf;
}

#if defined(__ARM_NEON)
static inline int8x16_t ggml_ptq1_0_decode_s8(uint8x16_t q, uint8x16_t v86, uint8x16_t v170) {
    // 2 parallel compares + 1 sub: q<=85 -> -1, 86..170 -> 0, q>=171 -> +1 (exact match to ((q*3)>>8)-1)
    const int8x16_t lt86  = vreinterpretq_s8_u8(vcltq_u8(q, v86));
    const int8x16_t gt170 = vreinterpretq_s8_u8(vcgtq_u8(q, v170));
    return vsubq_s8(lt86, gt170);
}

static inline void ggml_ptq1_0_decode_block_s8(
    const block_ptq1_0 * GGML_RESTRICT bx,
    int8x16_t out[8],
    uint8x16_t v86, uint8x16_t v170,
    uint8x16_t c3, uint8x16_t c9, uint8x16_t c27, uint8x16_t c81,
    uint8x8_t c3_8, uint8x8_t c81_8, uint8x8_t h_mul
) {
    const uint8x16_t a0  = vld1q_u8(bx->qs + 0);
    const uint8x8_t  b0  = vld1_u8(bx->qs + 16);
    const uint8x16_t b01 = vcombine_u8(b0, vmul_u8(b0, c3_8));

    uint16_t h16;
    memcpy(&h16, bx->qh, sizeof(h16));
    const uint8x8_t h_raw = vmul_u8(vreinterpret_u8_u16(vdup_n_u16(h16)), h_mul);

    out[0] = ggml_ptq1_0_decode_s8(a0,                                    v86, v170);
    out[1] = ggml_ptq1_0_decode_s8(vmulq_u8(a0, c3),                      v86, v170);
    out[2] = ggml_ptq1_0_decode_s8(vmulq_u8(a0, c9),                      v86, v170);
    out[3] = ggml_ptq1_0_decode_s8(vmulq_u8(a0, c27),                     v86, v170);
    out[4] = ggml_ptq1_0_decode_s8(vmulq_u8(a0, c81),                     v86, v170);
    out[5] = ggml_ptq1_0_decode_s8(b01,                                   v86, v170);
    out[6] = ggml_ptq1_0_decode_s8(vmulq_u8(b01, c9),                     v86, v170);
    out[7] = ggml_ptq1_0_decode_s8(vcombine_u8(vmul_u8(b0, c81_8), h_raw), v86, v170);
}
#endif

void ggml_vec_dot_ptq1_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK_PTQ1_0;
    const int nb = n / qk;

    assert(n % qk == 0);
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_ptq1_0 * GGML_RESTRICT x = vx;
    const block_q8_0   * GGML_RESTRICT y = vy;

#if defined(__ARM_NEON) && (QK_PTQ1_0 == 128)
    const uint8x16_t v86   = vdupq_n_u8(86);
    const uint8x16_t v170  = vdupq_n_u8(170);
    const uint8x16_t c3    = vdupq_n_u8(3);
    const uint8x16_t c9    = vdupq_n_u8(9);
    const uint8x16_t c27   = vdupq_n_u8(27);
    const uint8x16_t c81   = vdupq_n_u8(81);
    const uint8x8_t  c3_8  = vdup_n_u8(3);
    const uint8x8_t  c81_8 = vdup_n_u8(81);
    static const uint8_t k_hmul[8] = { 1, 1, 3, 3, 9, 9, 27, 27 };
    const uint8x8_t  h_mul = vld1_u8(k_hmul);

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        static const uint8_t k_hmul16[16] = { 1, 1, 3, 3, 9, 9, 27, 27, 1, 1, 3, 3, 9, 9, 27, 27 };
        const uint8x16_t h_mul16 = vld1q_u8(k_hmul16);

        const block_ptq1_0 * GGML_RESTRICT vx0 = vx;
        const block_ptq1_0 * GGML_RESTRICT vx1 = (const block_ptq1_0 *) ((const uint8_t *) vx + bx);
        const block_q8_0   * GGML_RESTRICT vy0 = vy;
        const block_q8_0   * GGML_RESTRICT vy1 = (const block_q8_0   *) ((const uint8_t *) vy + by);

        float32x4_t sumv0 = vdupq_n_f32(0.0f);
        float32x4_t sumv1 = vdupq_n_f32(0.0f);

#define PTQ1_0_SMMLA_8(acc, q01, py0, py1) \
        (acc) = vmmlaq_s32((acc), ggml_ptq1_0_decode_s8((q01), v86, v170), vcombine_s8(vld1_s8((py0)), vld1_s8((py1))))

        for (int i = 0; i < nb; ++i) {
            const uint64x2_t a0   = vreinterpretq_u64_u8(vld1q_u8(vx0[i].qs));
            const uint64x2_t a1   = vreinterpretq_u64_u8(vld1q_u8(vx1[i].qs));
            const uint8x16_t qa_l = vreinterpretq_u8_u64(vzip1q_u64(a0, a1));
            const uint8x16_t qa_h = vreinterpretq_u8_u64(vzip2q_u64(a0, a1));
            const uint8x16_t qb   = vcombine_u8(vld1_u8(vx0[i].qs + 16), vld1_u8(vx1[i].qs + 16));

            uint16_t h0, h1;
            memcpy(&h0, vx0[i].qh, sizeof(h0));
            memcpy(&h1, vx1[i].qh, sizeof(h1));
            const uint8x16_t qh = vmulq_u8(
                vcombine_u8(vreinterpret_u8_u16(vdup_n_u16(h0)), vreinterpret_u8_u16(vdup_n_u16(h1))),
                h_mul16);

            const block_q8_0 * GGML_RESTRICT yb0 = &vy0[i * 4];
            const block_q8_0 * GGML_RESTRICT yb1 = &vy1[i * 4];

            int32x4_t acc0 = vdupq_n_s32(0);
            PTQ1_0_SMMLA_8(acc0, qa_l,               yb0[0].qs +  0, yb1[0].qs +  0);
            PTQ1_0_SMMLA_8(acc0, qa_h,               yb0[0].qs +  8, yb1[0].qs +  8);
            PTQ1_0_SMMLA_8(acc0, vmulq_u8(qa_l, c3), yb0[0].qs + 16, yb1[0].qs + 16);
            PTQ1_0_SMMLA_8(acc0, vmulq_u8(qa_h, c3), yb0[0].qs + 24, yb1[0].qs + 24);

            int32x4_t acc1 = vdupq_n_s32(0);
            PTQ1_0_SMMLA_8(acc1, vmulq_u8(qa_l, c9),  yb0[1].qs +  0, yb1[1].qs +  0);
            PTQ1_0_SMMLA_8(acc1, vmulq_u8(qa_h, c9),  yb0[1].qs +  8, yb1[1].qs +  8);
            PTQ1_0_SMMLA_8(acc1, vmulq_u8(qa_l, c27), yb0[1].qs + 16, yb1[1].qs + 16);
            PTQ1_0_SMMLA_8(acc1, vmulq_u8(qa_h, c27), yb0[1].qs + 24, yb1[1].qs + 24);

            int32x4_t acc2 = vdupq_n_s32(0);
            PTQ1_0_SMMLA_8(acc2, vmulq_u8(qa_l, c81), yb0[2].qs +  0, yb1[2].qs +  0);
            PTQ1_0_SMMLA_8(acc2, vmulq_u8(qa_h, c81), yb0[2].qs +  8, yb1[2].qs +  8);
            PTQ1_0_SMMLA_8(acc2, qb,                  yb0[2].qs + 16, yb1[2].qs + 16);
            PTQ1_0_SMMLA_8(acc2, vmulq_u8(qb, c3),    yb0[2].qs + 24, yb1[2].qs + 24);

            int32x4_t acc3 = vdupq_n_s32(0);
            PTQ1_0_SMMLA_8(acc3, vmulq_u8(qb, c9),  yb0[3].qs +  0, yb1[3].qs +  0);
            PTQ1_0_SMMLA_8(acc3, vmulq_u8(qb, c27), yb0[3].qs +  8, yb1[3].qs +  8);
            PTQ1_0_SMMLA_8(acc3, vmulq_u8(qb, c81), yb0[3].qs + 16, yb1[3].qs + 16);
            PTQ1_0_SMMLA_8(acc3, qh,                yb0[3].qs + 24, yb1[3].qs + 24);

            const float32x2_t dy0 = vset_lane_f32(GGML_CPU_FP16_TO_FP32(yb1[0].d), vdup_n_f32(GGML_CPU_FP16_TO_FP32(yb0[0].d)), 1);
            const float32x2_t dy1 = vset_lane_f32(GGML_CPU_FP16_TO_FP32(yb1[1].d), vdup_n_f32(GGML_CPU_FP16_TO_FP32(yb0[1].d)), 1);
            const float32x2_t dy2 = vset_lane_f32(GGML_CPU_FP16_TO_FP32(yb1[2].d), vdup_n_f32(GGML_CPU_FP16_TO_FP32(yb0[2].d)), 1);
            const float32x2_t dy3 = vset_lane_f32(GGML_CPU_FP16_TO_FP32(yb1[3].d), vdup_n_f32(GGML_CPU_FP16_TO_FP32(yb0[3].d)), 1);

            const float32x4_t v_blk0 = vfmaq_f32(vmulq_f32(vcvtq_f32_s32(acc0), vcombine_f32(dy0, dy0)),
                                                 vcvtq_f32_s32(acc1), vcombine_f32(dy1, dy1));
            const float32x4_t v_blk1 = vfmaq_f32(vmulq_f32(vcvtq_f32_s32(acc2), vcombine_f32(dy2, dy2)),
                                                 vcvtq_f32_s32(acc3), vcombine_f32(dy3, dy3));

            const float32x4_t v_dx = vcombine_f32(vdup_n_f32(GGML_CPU_FP16_TO_FP32(vx0[i].d)),
                                                  vdup_n_f32(GGML_CPU_FP16_TO_FP32(vx1[i].d)));
            sumv0 = vfmaq_f32(sumv0, v_blk0, v_dx);
            sumv1 = vfmaq_f32(sumv1, v_blk1, v_dx);
        }

#undef PTQ1_0_SMMLA_8

        sumv0 = vaddq_f32(sumv0, sumv1);
        const float32x4_t sumv_rot = vextq_f32(sumv0, sumv0, 2);
        const float32x4_t sumv_out = vzip1q_f32(sumv0, sumv_rot);

        vst1_f32(s,      vget_low_f32(sumv_out));
        vst1_f32(s + bs, vget_high_f32(sumv_out));
        return;
    }
#endif

    float32x4_t sumv = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; ++i) {
        int8x16_t sq[8];
        ggml_ptq1_0_decode_block_s8(&x[i], sq, v86, v170, c3, c9, c27, c81, c3_8, c81_8, h_mul);

        const block_q8_0 * GGML_RESTRICT y0 = &y[i * 4 + 0];
        const block_q8_0 * GGML_RESTRICT y1 = &y[i * 4 + 1];
        const block_q8_0 * GGML_RESTRICT y2 = &y[i * 4 + 2];
        const block_q8_0 * GGML_RESTRICT y3 = &y[i * 4 + 3];

#if defined(__ARM_FEATURE_DOTPROD)
        const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), sq[0], vld1q_s8(y0->qs)), sq[1], vld1q_s8(y0->qs + 16));
        const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), sq[2], vld1q_s8(y1->qs)), sq[3], vld1q_s8(y1->qs + 16));
        const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), sq[4], vld1q_s8(y2->qs)), sq[5], vld1q_s8(y2->qs + 16));
        const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), sq[6], vld1q_s8(y3->qs)), sq[7], vld1q_s8(y3->qs + 16));

        const int32x4_t sums = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));
        const float dx = GGML_CPU_FP16_TO_FP32(x[i].d);
        const float32x2_t dy01 = vset_lane_f32(GGML_CPU_FP16_TO_FP32(y1->d), vdup_n_f32(GGML_CPU_FP16_TO_FP32(y0->d)), 1);
        const float32x2_t dy23 = vset_lane_f32(GGML_CPU_FP16_TO_FP32(y3->d), vdup_n_f32(GGML_CPU_FP16_TO_FP32(y2->d)), 1);
        sumv = vfmaq_f32(sumv, vmulq_n_f32(vcombine_f32(dy01, dy23), dx), vcvtq_f32_s32(sums));
#else
        int16x8_t p0 = vmlal_s8(vmull_s8(vget_low_s8(sq[0]), vld1_s8(y0->qs + 0)),  vget_high_s8(sq[0]), vld1_s8(y0->qs + 8));
        p0           = vmlal_s8(p0, vget_low_s8(sq[1]), vld1_s8(y0->qs + 16));
        p0           = vmlal_s8(p0, vget_high_s8(sq[1]), vld1_s8(y0->qs + 24));

        int16x8_t p1 = vmlal_s8(vmull_s8(vget_low_s8(sq[2]), vld1_s8(y1->qs + 0)),  vget_high_s8(sq[2]), vld1_s8(y1->qs + 8));
        p1           = vmlal_s8(p1, vget_low_s8(sq[3]), vld1_s8(y1->qs + 16));
        p1           = vmlal_s8(p1, vget_high_s8(sq[3]), vld1_s8(y1->qs + 24));

        int16x8_t p2 = vmlal_s8(vmull_s8(vget_low_s8(sq[4]), vld1_s8(y2->qs + 0)),  vget_high_s8(sq[4]), vld1_s8(y2->qs + 8));
        p2           = vmlal_s8(p2, vget_low_s8(sq[5]), vld1_s8(y2->qs + 16));
        p2           = vmlal_s8(p2, vget_high_s8(sq[5]), vld1_s8(y2->qs + 24));

        int16x8_t p3 = vmlal_s8(vmull_s8(vget_low_s8(sq[6]), vld1_s8(y3->qs + 0)),  vget_high_s8(sq[6]), vld1_s8(y3->qs + 8));
        p3           = vmlal_s8(p3, vget_low_s8(sq[7]), vld1_s8(y3->qs + 16));
        p3           = vmlal_s8(p3, vget_high_s8(sq[7]), vld1_s8(y3->qs + 24));

        const int32_t s_arr[4] = { vaddlvq_s16(p0), vaddlvq_s16(p1), vaddlvq_s16(p2), vaddlvq_s16(p3) };
        const float dx = GGML_CPU_FP16_TO_FP32(x[i].d);
        const float d1_arr[4] = {
            GGML_CPU_FP16_TO_FP32(y0->d),
            GGML_CPU_FP16_TO_FP32(y1->d),
            GGML_CPU_FP16_TO_FP32(y2->d),
            GGML_CPU_FP16_TO_FP32(y3->d),
        };
        sumv = vfmaq_f32(sumv, vmulq_n_f32(vld1q_f32(d1_arr), dx), vcvtq_f32_s32(vld1q_s32(s_arr)));
#endif
    }

    *s = vaddvq_f32(sumv);
#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_ptq1_0_q8_0_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_tq1_0_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_tq1_0 * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__ARM_NEON)
    uint8_t k_shift[16] = {1, 1, 1, 1, 3, 3, 3, 3, 9, 9, 9, 9, 27, 27, 27, 27};

    const uint8x16_t shift = vld1q_u8(k_shift);
    const uint8x16_t v86   = vdupq_n_u8(86);
    const uint8x16_t v170  = vdupq_n_u8(170);
    const uint8x16_t c3    = vdupq_n_u8(3);
    const uint8x16_t c9    = vdupq_n_u8(9);
    const uint8x16_t c27   = vdupq_n_u8(27);
    const uint8x16_t c81   = vdupq_n_u8(81);

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        static const uint8_t k_hshift0[16] = { 1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3 };
        static const uint8_t k_hshift1[16] = { 9, 9, 9, 9, 27, 27, 27, 27, 9, 9, 9, 9, 27, 27, 27, 27 };
        const uint8x16_t hshift0 = vld1q_u8(k_hshift0);
        const uint8x16_t hshift1 = vld1q_u8(k_hshift1);

        const block_tq1_0 * GGML_RESTRICT vx0 = vx;
        const block_tq1_0 * GGML_RESTRICT vx1 = (const block_tq1_0 *) ((const uint8_t *) vx + bx);
        const block_q8_K  * GGML_RESTRICT vy0 = vy;
        const block_q8_K  * GGML_RESTRICT vy1 = (const block_q8_K  *) ((const uint8_t *) vy + by);

        float32x4_t vfsum = vdupq_n_f32(0.0f);

        // Use 16B loads + vtrn1q/vtrn2q to halve load ops (66x 8B -> 33x 16B) and interleave independent smmla accumulators
#define TQ1_0_SMMLA_16(accA, accB, qa, qb, py0, py1) do { \
            const int64x2_t _y0 = vreinterpretq_s64_s8(vld1q_s8((py0))); \
            const int64x2_t _y1 = vreinterpretq_s64_s8(vld1q_s8((py1))); \
            (accA) = vmmlaq_s32((accA), ggml_ptq1_0_decode_s8((qa), v86, v170), vreinterpretq_s8_s64(vtrn1q_s64(_y0, _y1))); \
            (accB) = vmmlaq_s32((accB), ggml_ptq1_0_decode_s8((qb), v86, v170), vreinterpretq_s8_s64(vtrn2q_s64(_y0, _y1))); \
        } while (0)

        for (int i = 0; i < nb; ++i) {
            int32x4_t acc0 = vdupq_n_s32(0);
            int32x4_t acc1 = vdupq_n_s32(0);
            int32x4_t acc2 = vdupq_n_s32(0);
            int32x4_t acc3 = vdupq_n_s32(0);

            const int8_t * GGML_RESTRICT qy0 = vy0[i].qs;
            const int8_t * GGML_RESTRICT qy1 = vy1[i].qs;

            for (int off = 0; off < 32; off += 16) {
                const uint64x2_t qx0 = vreinterpretq_u64_u8(vld1q_u8(vx0[i].qs + off));
                const uint64x2_t qx1 = vreinterpretq_u64_u8(vld1q_u8(vx1[i].qs + off));
                const uint8x16_t qa  = vreinterpretq_u8_u64(vtrn1q_u64(qx0, qx1));
                const uint8x16_t qb  = vreinterpretq_u8_u64(vtrn2q_u64(qx0, qx1));
                TQ1_0_SMMLA_16(acc0, acc1, qa,                qb,                qy0 + off +   0, qy1 + off +   0);
                TQ1_0_SMMLA_16(acc2, acc3, vmulq_u8(qa, c3),  vmulq_u8(qb, c3),  qy0 + off +  32, qy1 + off +  32);
                TQ1_0_SMMLA_16(acc0, acc1, vmulq_u8(qa, c9),  vmulq_u8(qb, c9),  qy0 + off +  64, qy1 + off +  64);
                TQ1_0_SMMLA_16(acc2, acc3, vmulq_u8(qa, c27), vmulq_u8(qb, c27), qy0 + off +  96, qy1 + off +  96);
                TQ1_0_SMMLA_16(acc0, acc1, vmulq_u8(qa, c81), vmulq_u8(qb, c81), qy0 + off + 128, qy1 + off + 128);
            }

            {
                const uint64x2_t qx0 = vreinterpretq_u64_u8(vld1q_u8(vx0[i].qs + 32));
                const uint64x2_t qx1 = vreinterpretq_u64_u8(vld1q_u8(vx1[i].qs + 32));
                const uint8x16_t qa  = vreinterpretq_u8_u64(vtrn1q_u64(qx0, qx1));
                const uint8x16_t qb  = vreinterpretq_u8_u64(vtrn2q_u64(qx0, qx1));
                TQ1_0_SMMLA_16(acc2, acc3, qa,                qb,                qy0 + 160, qy1 + 160);
                TQ1_0_SMMLA_16(acc0, acc1, vmulq_u8(qa, c3),  vmulq_u8(qb, c3),  qy0 + 176, qy1 + 176);
                TQ1_0_SMMLA_16(acc2, acc3, vmulq_u8(qa, c9),  vmulq_u8(qb, c9),  qy0 + 192, qy1 + 192);
                TQ1_0_SMMLA_16(acc0, acc1, vmulq_u8(qa, c27), vmulq_u8(qb, c27), qy0 + 208, qy1 + 208);
                TQ1_0_SMMLA_16(acc2, acc3, vmulq_u8(qa, c81), vmulq_u8(qb, c81), qy0 + 224, qy1 + 224);
            }

            {
                uint32_t qh0, qh1;
                memcpy(&qh0, vx0[i].qh, sizeof(qh0));
                memcpy(&qh1, vx1[i].qh, sizeof(qh1));
                const uint8x16_t qh01 = vcombine_u8(
                    vreinterpret_u8_u32(vdup_n_u32(qh0)),
                    vreinterpret_u8_u32(vdup_n_u32(qh1)));
                const int64x2_t y0 = vreinterpretq_s64_s8(vld1q_s8(qy0 + 240));
                const int64x2_t y1 = vreinterpretq_s64_s8(vld1q_s8(qy1 + 240));
                acc2 = vmmlaq_s32(acc2, ggml_ptq1_0_decode_s8(vmulq_u8(qh01, hshift0), v86, v170), vreinterpretq_s8_s64(vtrn1q_s64(y0, y1)));
                acc3 = vmmlaq_s32(acc3, ggml_ptq1_0_decode_s8(vmulq_u8(qh01, hshift1), v86, v170), vreinterpretq_s8_s64(vtrn2q_s64(y0, y1)));
            }

            const int32x4_t sumi = vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3));

            const float32x4_t v_dx = vcombine_f32(vdup_n_f32(GGML_CPU_FP16_TO_FP32(vx0[i].d)),
                                                  vdup_n_f32(GGML_CPU_FP16_TO_FP32(vx1[i].d)));
            const float32x2_t dy01 = vset_lane_f32(vy1[i].d, vdup_n_f32(vy0[i].d), 1);
            const float32x4_t sc   = vmulq_f32(v_dx, vcombine_f32(dy01, dy01));

            vfsum = vfmaq_f32(vfsum, vcvtq_f32_s32(sumi), sc);
        }

#undef TQ1_0_SMMLA_16

        const float32x4_t sumv_rot = vextq_f32(vfsum, vfsum, 2);
        const float32x4_t sumv_out = vzip1q_f32(vfsum, sumv_rot);

        vst1_f32(s,      vget_low_f32(sumv_out));
        vst1_f32(s + bs, vget_high_f32(sumv_out));
        return;
    }
#endif

    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t sumi0 = vdupq_n_s32(0);
        int32x4_t sumi1 = vdupq_n_s32(0);
        int32x4_t sumi2 = vdupq_n_s32(0);
        int32x4_t sumi3 = vdupq_n_s32(0);
#else
        int16x8_t sumi0 = vdupq_n_s16(0);
        int16x8_t sumi1 = vdupq_n_s16(0);
#endif

        // first 32 bytes of 5 elements
        {
            uint8x16_t qx0 = vld1q_u8(x[i].qs + 0);
            uint8x16_t qx1 = vld1q_u8(x[i].qs + 16);
            uint8x16_t qx2 = vmulq_u8(qx0, c3);
            uint8x16_t qx3 = vmulq_u8(qx1, c3);
            uint8x16_t qx4 = vmulq_u8(qx0, c9);
            uint8x16_t qx5 = vmulq_u8(qx1, c9);
            uint8x16_t qx6 = vmulq_u8(qx0, c27);
            uint8x16_t qx7 = vmulq_u8(qx1, c27);
            uint8x16_t qx8 = vmulq_u8(qx0, c81);
            uint8x16_t qx9 = vmulq_u8(qx1, c81);

            // decode directly to signed {-1, 0, +1} via parallel compares
            int8x16_t sqx0 = ggml_ptq1_0_decode_s8(qx0, v86, v170);
            int8x16_t sqx1 = ggml_ptq1_0_decode_s8(qx1, v86, v170);
            int8x16_t sqx2 = ggml_ptq1_0_decode_s8(qx2, v86, v170);
            int8x16_t sqx3 = ggml_ptq1_0_decode_s8(qx3, v86, v170);
            int8x16_t sqx4 = ggml_ptq1_0_decode_s8(qx4, v86, v170);
            int8x16_t sqx5 = ggml_ptq1_0_decode_s8(qx5, v86, v170);
            int8x16_t sqx6 = ggml_ptq1_0_decode_s8(qx6, v86, v170);
            int8x16_t sqx7 = ggml_ptq1_0_decode_s8(qx7, v86, v170);
            int8x16_t sqx8 = ggml_ptq1_0_decode_s8(qx8, v86, v170);
            int8x16_t sqx9 = ggml_ptq1_0_decode_s8(qx9, v86, v170);

            const int8x16_t qy0 = vld1q_s8(y[i].qs +   0);
            const int8x16_t qy1 = vld1q_s8(y[i].qs +  16);
            const int8x16_t qy2 = vld1q_s8(y[i].qs +  32);
            const int8x16_t qy3 = vld1q_s8(y[i].qs +  48);
            const int8x16_t qy4 = vld1q_s8(y[i].qs +  64);
            const int8x16_t qy5 = vld1q_s8(y[i].qs +  80);
            const int8x16_t qy6 = vld1q_s8(y[i].qs +  96);
            const int8x16_t qy7 = vld1q_s8(y[i].qs + 112);
            const int8x16_t qy8 = vld1q_s8(y[i].qs + 128);
            const int8x16_t qy9 = vld1q_s8(y[i].qs + 144);

#if defined(__ARM_FEATURE_DOTPROD)
            sumi0 = vdotq_s32(sumi0, sqx0, qy0);
            sumi1 = vdotq_s32(sumi1, sqx1, qy1);
            sumi2 = vdotq_s32(sumi2, sqx2, qy2);
            sumi3 = vdotq_s32(sumi3, sqx3, qy3);
            sumi0 = vdotq_s32(sumi0, sqx4, qy4);
            sumi1 = vdotq_s32(sumi1, sqx5, qy5);
            sumi2 = vdotq_s32(sumi2, sqx6, qy6);
            sumi3 = vdotq_s32(sumi3, sqx7, qy7);
            sumi0 = vdotq_s32(sumi0, sqx8, qy8);
            sumi1 = vdotq_s32(sumi1, sqx9, qy9);
#else
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx0), vget_low_s8(qy0));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx0), vget_high_s8(qy0));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx1), vget_low_s8(qy1));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx1), vget_high_s8(qy1));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx2), vget_low_s8(qy2));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx2), vget_high_s8(qy2));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx3), vget_low_s8(qy3));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx3), vget_high_s8(qy3));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx4), vget_low_s8(qy4));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx4), vget_high_s8(qy4));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx5), vget_low_s8(qy5));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx5), vget_high_s8(qy5));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx6), vget_low_s8(qy6));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx6), vget_high_s8(qy6));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx7), vget_low_s8(qy7));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx7), vget_high_s8(qy7));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx8), vget_low_s8(qy8));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx8), vget_high_s8(qy8));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx9), vget_low_s8(qy9));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx9), vget_high_s8(qy9));
#endif
        }

        // last 16 bytes of 5-element, along with the 4 bytes of 4 elements
        {
            uint8x16_t qx0 = vld1q_u8(x[i].qs + 32);
            uint8x16_t qx1 = vmulq_u8(qx0, c3);
            uint8x16_t qx2 = vmulq_u8(qx0, c9);
            uint8x16_t qx3 = vmulq_u8(qx0, c27);
            uint8x16_t qx4 = vmulq_u8(qx0, c81);
            uint32_t qh;
            memcpy(&qh, x[i].qh, sizeof(qh)); // potentially unaligned
            uint8x16_t qx5 = vreinterpretq_u8_u32(vdupq_n_u32(qh));
            qx5 = vmulq_u8(qx5, shift);

            // decode directly to signed {-1, 0, +1} via parallel compares
            int8x16_t sqx0 = ggml_ptq1_0_decode_s8(qx0, v86, v170);
            int8x16_t sqx1 = ggml_ptq1_0_decode_s8(qx1, v86, v170);
            int8x16_t sqx2 = ggml_ptq1_0_decode_s8(qx2, v86, v170);
            int8x16_t sqx3 = ggml_ptq1_0_decode_s8(qx3, v86, v170);
            int8x16_t sqx4 = ggml_ptq1_0_decode_s8(qx4, v86, v170);
            int8x16_t sqx5 = ggml_ptq1_0_decode_s8(qx5, v86, v170);

            const int8x16_t qy0 = vld1q_s8(y[i].qs + 160);
            const int8x16_t qy1 = vld1q_s8(y[i].qs + 176);
            const int8x16_t qy2 = vld1q_s8(y[i].qs + 192);
            const int8x16_t qy3 = vld1q_s8(y[i].qs + 208);
            const int8x16_t qy4 = vld1q_s8(y[i].qs + 224);
            const int8x16_t qy5 = vld1q_s8(y[i].qs + 240);

#if defined(__ARM_FEATURE_DOTPROD)
            sumi2 = vdotq_s32(sumi2, sqx0, qy0);
            sumi3 = vdotq_s32(sumi3, sqx1, qy1);
            sumi0 = vdotq_s32(sumi0, sqx2, qy2);
            sumi1 = vdotq_s32(sumi1, sqx3, qy3);
            sumi2 = vdotq_s32(sumi2, sqx4, qy4);
            sumi3 = vdotq_s32(sumi3, sqx5, qy5);
#else
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx0), vget_low_s8(qy0));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx0), vget_high_s8(qy0));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx1), vget_low_s8(qy1));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx1), vget_high_s8(qy1));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx2), vget_low_s8(qy2));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx2), vget_high_s8(qy2));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx3), vget_low_s8(qy3));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx3), vget_high_s8(qy3));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx4), vget_low_s8(qy4));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx4), vget_high_s8(qy4));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx5), vget_low_s8(qy5));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx5), vget_high_s8(qy5));
#endif
        }

        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;

#if defined(__ARM_FEATURE_DOTPROD)
        sumi0 = vaddq_s32(vaddq_s32(sumi0, sumi1), vaddq_s32(sumi2, sumi3));

        sumf += d * (float) vaddvq_s32(sumi0);
#else
        sumi0 = vaddq_s16(sumi0, sumi1);

        sumf += d * (float) vaddlvq_s16(sumi0);
#endif
    }

    *s = sumf;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_tq1_0_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_tq2_0_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_tq2_0 * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__ARM_NEON)
    const uint8x16_t m3 = vdupq_n_u8(3);

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_tq2_0 * GGML_RESTRICT vx0 = vx;
        const block_tq2_0 * GGML_RESTRICT vx1 = (const block_tq2_0 *) ((const uint8_t *) vx + bx);
        const block_q8_K  * GGML_RESTRICT vy0 = vy;
        const block_q8_K  * GGML_RESTRICT vy1 = (const block_q8_K  *) ((const uint8_t *) vy + by);

        float32x4_t vfsum = vdupq_n_f32(0.0f);

        for (int i = 0; i < nb; ++i) {
            int32x4_t acc0 = vdupq_n_s32(0);
            int32x4_t acc1 = vdupq_n_s32(0);
            int32x4_t acc2 = vdupq_n_s32(0);
            int32x4_t acc3 = vdupq_n_s32(0);

            const int8_t * GGML_RESTRICT qy0 = vy0[i].qs;
            const int8_t * GGML_RESTRICT qy1 = vy1[i].qs;

            for (size_t j = 0; j < sizeof(x->qs); j += 32) {
                for (size_t k = 0; k < 32; k += 8) {
                    const uint8x16_t q01 = vcombine_u8(vld1_u8(vx0[i].qs + j + k), vld1_u8(vx1[i].qs + j + k));
                    const int8x16_t  s0  = vreinterpretq_s8_u8(vandq_u8(q01, m3));
                    const int8x16_t  s1  = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q01, 2), m3));
                    const int8x16_t  s2  = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q01, 4), m3));
                    const int8x16_t  s3  = vreinterpretq_s8_u8(vshrq_n_u8(q01, 6));

                    acc0 = vmmlaq_s32(acc0, s0, vcombine_s8(vld1_s8(qy0 + j*4 +  0 + k), vld1_s8(qy1 + j*4 +  0 + k)));
                    acc1 = vmmlaq_s32(acc1, s1, vcombine_s8(vld1_s8(qy0 + j*4 + 32 + k), vld1_s8(qy1 + j*4 + 32 + k)));
                    acc2 = vmmlaq_s32(acc2, s2, vcombine_s8(vld1_s8(qy0 + j*4 + 64 + k), vld1_s8(qy1 + j*4 + 64 + k)));
                    acc3 = vmmlaq_s32(acc3, s3, vcombine_s8(vld1_s8(qy0 + j*4 + 96 + k), vld1_s8(qy1 + j*4 + 96 + k)));
                }
            }

            const int32_t bsum0 = vaddlvq_s16(vaddq_s16(vld1q_s16(vy0[i].bsums), vld1q_s16(vy0[i].bsums + 8)));
            const int32_t bsum1 = vaddlvq_s16(vaddq_s16(vld1q_s16(vy1[i].bsums), vld1q_s16(vy1[i].bsums + 8)));
            const int32x4_t v_bsum = vld1q_s32(((const int32_t[4]) { bsum0, bsum1, bsum0, bsum1 }));
            const int32x4_t sumi   = vsubq_s32(vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3)), v_bsum);

            const float dx0 = GGML_CPU_FP16_TO_FP32(vx0[i].d);
            const float dx1 = GGML_CPU_FP16_TO_FP32(vx1[i].d);
            const float dy0 = vy0[i].d;
            const float dy1 = vy1[i].d;
            const float32x4_t sc = vld1q_f32(((const float[4]) { dx0 * dy0, dx0 * dy1, dx1 * dy0, dx1 * dy1 }));

            vfsum = vfmaq_f32(vfsum, vcvtq_f32_s32(sumi), sc);
        }

        const float32x4_t sumv_rot = vextq_f32(vfsum, vfsum, 2);
        const float32x4_t sumv_out = vzip1q_f32(vfsum, sumv_rot);

        vst1_f32(s,      vget_low_f32(sumv_out));
        vst1_f32(s + bs, vget_high_f32(sumv_out));
        return;
    }
#endif

    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t sumi0 = vdupq_n_s32(0);
        int32x4_t sumi1 = vdupq_n_s32(0);
        int32x4_t sumi2 = vdupq_n_s32(0);
        int32x4_t sumi3 = vdupq_n_s32(0);
#else
        int16x8_t sumi0 = vdupq_n_s16(0);
        int16x8_t sumi1 = vdupq_n_s16(0);
#endif

        for (size_t j = 0; j < sizeof(x->qs); j += 32) {
            uint8x16_t qx0 = vld1q_u8(x[i].qs + j);
            uint8x16_t qx1 = vld1q_u8(x[i].qs + j + 16);
            uint8x16_t qx2 = vshrq_n_u8(qx0, 2);
            uint8x16_t qx3 = vshrq_n_u8(qx1, 2);
            uint8x16_t qx4 = vshrq_n_u8(qx0, 4);
            uint8x16_t qx5 = vshrq_n_u8(qx1, 4);
            uint8x16_t qx6 = vshrq_n_u8(qx0, 6);
            uint8x16_t qx7 = vshrq_n_u8(qx1, 6);

            int8x16_t sqx0 = vreinterpretq_s8_u8(vandq_u8(qx0, m3));
            int8x16_t sqx1 = vreinterpretq_s8_u8(vandq_u8(qx1, m3));
            int8x16_t sqx2 = vreinterpretq_s8_u8(vandq_u8(qx2, m3));
            int8x16_t sqx3 = vreinterpretq_s8_u8(vandq_u8(qx3, m3));
            int8x16_t sqx4 = vreinterpretq_s8_u8(vandq_u8(qx4, m3));
            int8x16_t sqx5 = vreinterpretq_s8_u8(vandq_u8(qx5, m3));
            int8x16_t sqx6 = vreinterpretq_s8_u8(qx6);
            int8x16_t sqx7 = vreinterpretq_s8_u8(qx7);

            const int8x16_t qy0 = vld1q_s8(y[i].qs + j*4 +   0);
            const int8x16_t qy1 = vld1q_s8(y[i].qs + j*4 +  16);
            const int8x16_t qy2 = vld1q_s8(y[i].qs + j*4 +  32);
            const int8x16_t qy3 = vld1q_s8(y[i].qs + j*4 +  48);
            const int8x16_t qy4 = vld1q_s8(y[i].qs + j*4 +  64);
            const int8x16_t qy5 = vld1q_s8(y[i].qs + j*4 +  80);
            const int8x16_t qy6 = vld1q_s8(y[i].qs + j*4 +  96);
            const int8x16_t qy7 = vld1q_s8(y[i].qs + j*4 + 112);

#if defined(__ARM_FEATURE_DOTPROD)
            sumi0 = vdotq_s32(sumi0, sqx0, qy0);
            sumi1 = vdotq_s32(sumi1, sqx1, qy1);
            sumi2 = vdotq_s32(sumi2, sqx2, qy2);
            sumi3 = vdotq_s32(sumi3, sqx3, qy3);
            sumi0 = vdotq_s32(sumi0, sqx4, qy4);
            sumi1 = vdotq_s32(sumi1, sqx5, qy5);
            sumi2 = vdotq_s32(sumi2, sqx6, qy6);
            sumi3 = vdotq_s32(sumi3, sqx7, qy7);
#else
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx0), vget_low_s8(qy0));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx0), vget_high_s8(qy0));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx1), vget_low_s8(qy1));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx1), vget_high_s8(qy1));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx2), vget_low_s8(qy2));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx2), vget_high_s8(qy2));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx3), vget_low_s8(qy3));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx3), vget_high_s8(qy3));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx4), vget_low_s8(qy4));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx4), vget_high_s8(qy4));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx5), vget_low_s8(qy5));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx5), vget_high_s8(qy5));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx6), vget_low_s8(qy6));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx6), vget_high_s8(qy6));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx7), vget_low_s8(qy7));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx7), vget_high_s8(qy7));
#endif
        }

        const int16x8_t ysum0 = vld1q_s16(y[i].bsums);
        const int16x8_t ysum1 = vld1q_s16(y[i].bsums + 8);

        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;

#if defined(__ARM_FEATURE_DOTPROD)
        sumi0 = vaddq_s32(vaddq_s32(sumi0, sumi1), vaddq_s32(sumi2, sumi3));
        sumi0 = vsubq_s32(sumi0, vpaddlq_s16(vaddq_s16(ysum0, ysum1)));

        sumf += d * (float) vaddvq_s32(sumi0);
#else
        sumi0 = vaddq_s16(sumi0, sumi1);
        sumi0 = vsubq_s16(sumi0, vaddq_s16(ysum0, ysum1));

        sumf += d * (float) vaddlvq_s16(sumi0);
#endif
    }

    *s = sumf;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_tq2_0_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_q2_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q2_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_q2_K * GGML_RESTRICT vx0 = vx;
        const block_q2_K * GGML_RESTRICT vx1 = (const block_q2_K *) ((const uint8_t *) vx + bx);
        const block_q8_K * GGML_RESTRICT vy0 = vy;
        const block_q8_K * GGML_RESTRICT vy1 = (const block_q8_K *) ((const uint8_t *) vy + by);

        const uint8x16_t m3    = vdupq_n_u8(0x3);
        const uint8x16_t m4    = vdupq_n_u8(0xF);
        const int32x4_t  vzero = vdupq_n_s32(0);

        float32x4_t vfsum = vdupq_n_f32(0.0f);

        for (int i = 0; i < nb; ++i) {
            const float dx0    = GGML_CPU_FP16_TO_FP32(vx0[i].d);
            const float dx1    = GGML_CPU_FP16_TO_FP32(vx1[i].d);
            const float dminx0 = -GGML_CPU_FP16_TO_FP32(vx0[i].dmin);
            const float dminx1 = -GGML_CPU_FP16_TO_FP32(vx1[i].dmin);
            const float dy0    = vy0[i].d;
            const float dy1    = vy1[i].d;

            const uint8x16_t ms0 = vld1q_u8(vx0[i].scales);
            const uint8x16_t ms1 = vld1q_u8(vx1[i].scales);

            const uint8x16_t mins0 = vshrq_n_u8(ms0, 4);
            const uint8x16_t mins1 = vshrq_n_u8(ms1, 4);
            const int16x8_t m0_lo  = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(mins0)));
            const int16x8_t m0_hi  = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(mins0)));
            const int16x8_t m1_lo  = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(mins1)));
            const int16x8_t m1_hi  = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(mins1)));

            const ggml_int16x8x2_t bsum0 = ggml_vld1q_s16_x2(vy0[i].bsums);
            const ggml_int16x8x2_t bsum1 = ggml_vld1q_s16_x2(vy1[i].bsums);

            int32x4_t mm00 = vmlal_s16(vmull_s16(vget_low_s16(m0_lo), vget_low_s16(bsum0.val[0])), vget_high_s16(m0_lo), vget_high_s16(bsum0.val[0]));
            mm00 = vmlal_s16(vmlal_s16(mm00, vget_low_s16(m0_hi), vget_low_s16(bsum0.val[1])), vget_high_s16(m0_hi), vget_high_s16(bsum0.val[1]));

            int32x4_t mm01 = vmlal_s16(vmull_s16(vget_low_s16(m0_lo), vget_low_s16(bsum1.val[0])), vget_high_s16(m0_lo), vget_high_s16(bsum1.val[0]));
            mm01 = vmlal_s16(vmlal_s16(mm01, vget_low_s16(m0_hi), vget_low_s16(bsum1.val[1])), vget_high_s16(m0_hi), vget_high_s16(bsum1.val[1]));

            int32x4_t mm10 = vmlal_s16(vmull_s16(vget_low_s16(m1_lo), vget_low_s16(bsum0.val[0])), vget_high_s16(m1_lo), vget_high_s16(bsum0.val[0]));
            mm10 = vmlal_s16(vmlal_s16(mm10, vget_low_s16(m1_hi), vget_low_s16(bsum0.val[1])), vget_high_s16(m1_hi), vget_high_s16(bsum0.val[1]));

            int32x4_t mm11 = vmlal_s16(vmull_s16(vget_low_s16(m1_lo), vget_low_s16(bsum1.val[0])), vget_high_s16(m1_lo), vget_high_s16(bsum1.val[0]));
            mm11 = vmlal_s16(vmlal_s16(mm11, vget_low_s16(m1_hi), vget_low_s16(bsum1.val[1])), vget_high_s16(m1_hi), vget_high_s16(bsum1.val[1]));

            const int32x4_t mm_vec  = vpaddq_s32(vpaddq_s32(mm00, mm01), vpaddq_s32(mm10, mm11));
            const float32x4_t dmin_v = vld1q_f32(((const float[4]) { dminx0 * dy0, dminx0 * dy1, dminx1 * dy0, dminx1 * dy1 }));
            vfsum = vfmaq_f32(vfsum, vcvtq_f32_s32(mm_vec), dmin_v);

            const uint8x16_t sc0 = vandq_u8(ms0, m4);
            const uint8x16_t sc1 = vandq_u8(ms1, m4);
            const uint16x8_t sc0_lo = vmovl_u8(vget_low_u8(sc0));
            const uint16x8_t sc0_hi = vmovl_u8(vget_high_u8(sc0));
            const uint16x8_t sc1_lo = vmovl_u8(vget_low_u8(sc1));
            const uint16x8_t sc1_hi = vmovl_u8(vget_high_u8(sc1));

            const int32x4_t sc0_v[4] = {
                vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc0_lo))),
                vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sc0_lo))),
                vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc0_hi))),
                vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sc0_hi))),
            };
            const int32x4_t sc1_v[4] = {
                vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc1_lo))),
                vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sc1_lo))),
                vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc1_hi))),
                vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sc1_hi))),
            };

            int32x4_t sumi0 = vzero;
            int32x4_t sumi1 = vzero;

            for (int h = 0; h < 2; ++h) {
                const uint8_t * GGML_RESTRICT q2_0 = vx0[i].qs + 32 * h;
                const uint8_t * GGML_RESTRICT q2_1 = vx1[i].qs + 32 * h;
                const int8_t  * GGML_RESTRICT q8_0 = vy0[i].qs + 128 * h;
                const int8_t  * GGML_RESTRICT q8_1 = vy1[i].qs + 128 * h;

                const uint8x16_t qb0 = vcombine_u8(vld1_u8(q2_0 +  0), vld1_u8(q2_1 +  0));
                const uint8x16_t qb1 = vcombine_u8(vld1_u8(q2_0 +  8), vld1_u8(q2_1 +  8));
                const uint8x16_t qb2 = vcombine_u8(vld1_u8(q2_0 + 16), vld1_u8(q2_1 + 16));
                const uint8x16_t qb3 = vcombine_u8(vld1_u8(q2_0 + 24), vld1_u8(q2_1 + 24));

                const int32x4_t s0_a = vzip1q_s32(sc0_v[2 * h + 0], sc0_v[2 * h + 0]);
                const int32x4_t s1_a = vzip1q_s32(sc1_v[2 * h + 0], sc1_v[2 * h + 0]);
                const int32x4_t s0_b = vzip2q_s32(sc0_v[2 * h + 0], sc0_v[2 * h + 0]);
                const int32x4_t s1_b = vzip2q_s32(sc1_v[2 * h + 0], sc1_v[2 * h + 0]);

                int32x4_t p0 = vmmlaq_s32(vzero, vreinterpretq_s8_u8(vandq_u8(qb0, m3)), vcombine_s8(vld1_s8(q8_0 +  0), vld1_s8(q8_1 +  0)));
                p0           = vmmlaq_s32(p0,    vreinterpretq_s8_u8(vandq_u8(qb1, m3)), vcombine_s8(vld1_s8(q8_0 +  8), vld1_s8(q8_1 +  8)));
                sumi0 = vmlaq_s32(sumi0, p0, vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(s0_a), vreinterpretq_s64_s32(s1_a))));

                int32x4_t p1 = vmmlaq_s32(vzero, vreinterpretq_s8_u8(vandq_u8(qb2, m3)), vcombine_s8(vld1_s8(q8_0 + 16), vld1_s8(q8_1 + 16)));
                p1           = vmmlaq_s32(p1,    vreinterpretq_s8_u8(vandq_u8(qb3, m3)), vcombine_s8(vld1_s8(q8_0 + 24), vld1_s8(q8_1 + 24)));
                sumi1 = vmlaq_s32(sumi1, p1, vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(s0_a), vreinterpretq_s64_s32(s1_a))));

                int32x4_t p2 = vmmlaq_s32(vzero, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(qb0, 2), m3)), vcombine_s8(vld1_s8(q8_0 + 32), vld1_s8(q8_1 + 32)));
                p2           = vmmlaq_s32(p2,    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(qb1, 2), m3)), vcombine_s8(vld1_s8(q8_0 + 40), vld1_s8(q8_1 + 40)));
                sumi0 = vmlaq_s32(sumi0, p2, vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(s0_b), vreinterpretq_s64_s32(s1_b))));

                int32x4_t p3 = vmmlaq_s32(vzero, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(qb2, 2), m3)), vcombine_s8(vld1_s8(q8_0 + 48), vld1_s8(q8_1 + 48)));
                p3           = vmmlaq_s32(p3,    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(qb3, 2), m3)), vcombine_s8(vld1_s8(q8_0 + 56), vld1_s8(q8_1 + 56)));
                sumi1 = vmlaq_s32(sumi1, p3, vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(s0_b), vreinterpretq_s64_s32(s1_b))));

                const int32x4_t s0_c = vzip1q_s32(sc0_v[2 * h + 1], sc0_v[2 * h + 1]);
                const int32x4_t s1_c = vzip1q_s32(sc1_v[2 * h + 1], sc1_v[2 * h + 1]);
                const int32x4_t s0_d = vzip2q_s32(sc0_v[2 * h + 1], sc0_v[2 * h + 1]);
                const int32x4_t s1_d = vzip2q_s32(sc1_v[2 * h + 1], sc1_v[2 * h + 1]);

                int32x4_t p4 = vmmlaq_s32(vzero, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(qb0, 4), m3)), vcombine_s8(vld1_s8(q8_0 + 64), vld1_s8(q8_1 + 64)));
                p4           = vmmlaq_s32(p4,    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(qb1, 4), m3)), vcombine_s8(vld1_s8(q8_0 + 72), vld1_s8(q8_1 + 72)));
                sumi0 = vmlaq_s32(sumi0, p4, vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(s0_c), vreinterpretq_s64_s32(s1_c))));

                int32x4_t p5 = vmmlaq_s32(vzero, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(qb2, 4), m3)), vcombine_s8(vld1_s8(q8_0 + 80), vld1_s8(q8_1 + 80)));
                p5           = vmmlaq_s32(p5,    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(qb3, 4), m3)), vcombine_s8(vld1_s8(q8_0 + 88), vld1_s8(q8_1 + 88)));
                sumi1 = vmlaq_s32(sumi1, p5, vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(s0_c), vreinterpretq_s64_s32(s1_c))));

                int32x4_t p6 = vmmlaq_s32(vzero, vreinterpretq_s8_u8(vshrq_n_u8(qb0, 6)), vcombine_s8(vld1_s8(q8_0 +  96), vld1_s8(q8_1 +  96)));
                p6           = vmmlaq_s32(p6,    vreinterpretq_s8_u8(vshrq_n_u8(qb1, 6)), vcombine_s8(vld1_s8(q8_0 + 104), vld1_s8(q8_1 + 104)));
                sumi0 = vmlaq_s32(sumi0, p6, vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(s0_d), vreinterpretq_s64_s32(s1_d))));

                int32x4_t p7 = vmmlaq_s32(vzero, vreinterpretq_s8_u8(vshrq_n_u8(qb2, 6)), vcombine_s8(vld1_s8(q8_0 + 112), vld1_s8(q8_1 + 112)));
                p7           = vmmlaq_s32(p7,    vreinterpretq_s8_u8(vshrq_n_u8(qb3, 6)), vcombine_s8(vld1_s8(q8_0 + 120), vld1_s8(q8_1 + 120)));
                sumi1 = vmlaq_s32(sumi1, p7, vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(s0_d), vreinterpretq_s64_s32(s1_d))));
            }

            const float32x4_t d_v = vld1q_f32(((const float[4]) { dx0 * dy0, dx0 * dy1, dx1 * dy0, dx1 * dy1 }));
            vfsum = vfmaq_f32(vfsum, vcvtq_f32_s32(vaddq_s32(sumi0, sumi1)), d_v);
        }

        const float32x4_t sumv_rot = vextq_f32(vfsum, vfsum, 2);
        const float32x4_t sumv_out = vzip1q_f32(vfsum, sumv_rot);

        vst1_f32(s,      vget_low_f32(sumv_out));
        vst1_f32(s + bs, vget_high_f32(sumv_out));
        return;
    }
#endif

#ifdef __ARM_FEATURE_SVE
    const int vector_length = svcntb()*8;
    const svuint8_t m3s = svdup_n_u8(0x3);
    const svuint32_t m4s = svdup_n_u32(0xF);
    const svint32_t vzero_sv = svdup_n_s32(0);
    svfloat32_t acc_sum = svdup_n_f32(0);
    svbool_t pred_s32 = svptrue_pat_b32(SV_VL4);

    switch (vector_length) {
        case 128:
            for (int i = 0; i < nb; ++i) {
                const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
                svfloat32_t d_broad = svdup_n_f32((float32_t)d);
                const float dmin = -y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);
                svfloat32_t dmin_broad = svdup_n_f32((float32_t)dmin);

                const uint8_t * GGML_RESTRICT q2 = x[i].qs;
                const int8_t  * GGML_RESTRICT q8_sv = y[i].qs;
                const uint8_t * GGML_RESTRICT sc = x[i].scales;

                svuint32_t mins_and_scales_sve = svld1ub_u32(svptrue_b32(), sc);
                const svint32_t mins_sv_1 = svreinterpret_s32_u32(svlsr_n_u32_x(svptrue_b32(), mins_and_scales_sve, 4));

                mins_and_scales_sve = svld1ub_u32(svptrue_b32(), sc+4);
                const svint32_t mins_sv_2 = svreinterpret_s32_u32(svlsr_n_u32_x(svptrue_b32(), mins_and_scales_sve, 4));

                svint32_t q8sums_sv_1 = svld1sh_s32(svptrue_b32(), y[i].bsums);
                svint32_t q8sums_sv_2 = svld1sh_s32(svptrue_b32(), y[i].bsums+4);

                const svint32_t s0 = svadd_s32_x(svptrue_b32(), svmul_s32_x(svptrue_b32(), mins_sv_1, q8sums_sv_1), svmul_s32_x(svptrue_b32(), mins_sv_2, q8sums_sv_2));

                mins_and_scales_sve = svld1ub_u32(svptrue_b32(), sc+8);
                const svint32_t mins_sv_3 = svreinterpret_s32_u32(svlsr_n_u32_x(svptrue_b32(), mins_and_scales_sve, 4));

                mins_and_scales_sve = svld1ub_u32(svptrue_b32(), sc+12);
                const svint32_t mins_sv_4 = svreinterpret_s32_u32(svlsr_n_u32_x(svptrue_b32(), mins_and_scales_sve, 4));

                q8sums_sv_1 = svld1sh_s32(svptrue_b32(), y[i].bsums+8);
                q8sums_sv_2 = svld1sh_s32(svptrue_b32(), y[i].bsums+12);

                svint32_t s1 = svadd_s32_x(svptrue_b32(), svmul_s32_x(svptrue_b32(), mins_sv_3, q8sums_sv_1), svmul_s32_x(svptrue_b32(), mins_sv_4, q8sums_sv_2));

                svfloat32_t temp = svcvt_f32_s32_x(svptrue_b32(), svadd_s32_x(svptrue_b32(), s0, s1));

                acc_sum = svmla_f32_m(svptrue_b32(), acc_sum, temp, dmin_broad);

                svint32_t sumi1 = svdup_n_s32(0);

                {
                    const svuint8_t q2bits_1 = svld1_u8(svptrue_b8(), q2);
                    svint8_t q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), q2bits_1, m3s));
                    svint8_t q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;
                    const svint32_t scales_sv = svreinterpret_s32_u32(svand_u32_m(svptrue_b32(), svld1ub_u32(svptrue_b32(), sc), m4s));

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv, 0));

                    const svuint8_t q2bits_3 = svld1_u8(svptrue_b8(), q2+16);
                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), q2bits_3, m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv, 1));

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q2bits_1, 2), m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv, 2));

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q2bits_3, 2), m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv, 3));


                    const svint32_t scales_sv_1 = svreinterpret_s32_u32(svand_u32_m(svptrue_b32(), svld1ub_u32(svptrue_b32(), sc+4), m4s));

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q2bits_1, 4), m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv_1, 0));

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q2bits_3, 4), m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv_1, 1));

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q2bits_1, 6), m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv_1, 2));

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q2bits_3, 6), m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv_1, 3));

                    //-------------------------------

                    q2 += 32;
                    const svint32_t scales_sv_2 = svreinterpret_s32_u32(svand_u32_m(svptrue_b32(), svld1ub_u32(svptrue_b32(), sc+8), m4s));
                    const svuint8_t q2bits_2 = svld1_u8(svptrue_b8(), q2);

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), q2bits_2, m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv_2, 0));

                    const svuint8_t q2bits_4 = svld1_u8(svptrue_b8(), q2+16);
                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), q2bits_4, m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv_2, 1));


                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q2bits_2, 2), m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv_2, 2));

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q2bits_4, 2), m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv_2, 3));


                    const svint32_t scales_sv_3 = svreinterpret_s32_u32(svand_u32_m(svptrue_b32(), svld1ub_u32(svptrue_b32(), sc+12), m4s));

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q2bits_2, 4), m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv_3, 0));

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q2bits_4, 4), m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv_3, 1));



                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q2bits_2, 6), m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv_3, 2));

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q2bits_4, 6), m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv_3, 3));
                }
                acc_sum = svmla_f32_m(svptrue_b32(), acc_sum, svcvt_f32_s32_x(svptrue_b32(), sumi1), d_broad);
            }
            *s = svaddv_f32(svptrue_b32(), acc_sum);
            break;

        case 256:
        case 512:
            for (int i = 0; i < nb; ++i) {
                const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
                svfloat32_t d_broad = svdup_n_f32((float32_t)d);
                const float dmin = -y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);
                svfloat32_t dmin_broad = svdup_n_f32((float32_t)dmin);

                const uint8_t * GGML_RESTRICT q2 = x[i].qs;
                const int8_t  * GGML_RESTRICT q8_sv = y[i].qs;
                const uint8_t * GGML_RESTRICT sc = x[i].scales;

                const svuint32_t mins_and_scales_sve = svld1ub_u32(svptrue_pat_b32(SV_VL8), sc); sc += 8;
                const svint32_t scales_sv = svreinterpret_s32_u32(svand_u32_m(svptrue_pat_b32(SV_VL8), mins_and_scales_sve, m4s));
                const svint32_t mins_sv_1 = svreinterpret_s32_u32(svlsr_n_u32_x(svptrue_pat_b32(SV_VL8), mins_and_scales_sve, 4));
                svint32_t q8sums_sv_1 = svld1sh_s32(svptrue_pat_b32(SV_VL8), y[i].bsums);

                const svuint32_t mins_and_scales_sve_1 = svld1ub_u32(svptrue_pat_b32(SV_VL8), sc);
                const svint32_t scales_sv_1 = svreinterpret_s32_u32(svand_u32_m(svptrue_pat_b32(SV_VL8), mins_and_scales_sve_1, m4s));
                const svint32_t mins_sv_2 = svreinterpret_s32_u32(svlsr_n_u32_x(svptrue_pat_b32(SV_VL8), mins_and_scales_sve_1, 4));

                svint32_t q8sums_sv_2 = svld1sh_s32(svptrue_pat_b32(SV_VL8), y[i].bsums+8);

                svfloat32_t temp = svcvt_f32_s32_x(svptrue_pat_b32(SV_VL8), svadd_s32_x(svptrue_pat_b32(SV_VL8), svmul_s32_x(svptrue_pat_b32(SV_VL8), mins_sv_1, q8sums_sv_1), svmul_s32_x(svptrue_pat_b32(SV_VL8), mins_sv_2, q8sums_sv_2)));

                acc_sum = svmla_f32_m(svptrue_pat_b32(SV_VL8), acc_sum, temp, dmin_broad);

                svint32_t sumi1 = svdup_n_s32(0);

                {
                    const svuint8_t q2bits_1 = svld1_u8(svptrue_pat_b8(SV_VL32), q2);
                    svint8_t q2bytes_sv = svreinterpret_s8_u8(svand_u8_m(svptrue_pat_b8(SV_VL32), q2bits_1, m3s));
                    svint8_t q8bytes_sv = svld1_s8(svptrue_pat_b8(SV_VL32), q8_sv); q8_sv += 32;

                    svint32_t scale_1 = svsel(pred_s32, svdup_lane_s32(scales_sv, 0), svdup_lane_s32(scales_sv, 1));
                    sumi1 = svmla_s32_m(svptrue_pat_b32(SV_VL8), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), scale_1);

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_m(svptrue_pat_b8(SV_VL32), svlsr_n_u8_x(svptrue_pat_b8(SV_VL32), q2bits_1, 2), m3s));
                    q8bytes_sv = svld1_s8(svptrue_pat_b8(SV_VL32), q8_sv); q8_sv += 32;

                    svint32_t scale_2 = svsel(pred_s32, svdup_lane_s32(scales_sv, 2), svdup_lane_s32(scales_sv, 3));
                    sumi1 = svmla_s32_m(svptrue_pat_b32(SV_VL8), sumi1, svdot_s32(svdup_n_s32(0), q2bytes_sv, q8bytes_sv), scale_2);

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_m(svptrue_pat_b8(SV_VL32), svlsr_n_u8_x(svptrue_pat_b8(SV_VL32), q2bits_1, 4), m3s));
                    q8bytes_sv = svld1_s8(svptrue_pat_b8(SV_VL32), q8_sv); q8_sv += 32;

                    scale_1 = svsel(pred_s32, svdup_lane_s32(scales_sv, 4), svdup_lane_s32(scales_sv, 5));
                    sumi1 = svmla_s32_m(svptrue_pat_b32(SV_VL8), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), scale_1);

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_m(svptrue_pat_b8(SV_VL32), svlsr_n_u8_x(svptrue_pat_b8(SV_VL32), q2bits_1, 6), m3s));
                    q8bytes_sv = svld1_s8(svptrue_pat_b8(SV_VL32), q8_sv); q8_sv += 32;

                    scale_2 = svsel(pred_s32, svdup_lane_s32(scales_sv, 6), svdup_lane_s32(scales_sv, 7));
                    sumi1 = svmla_s32_m(svptrue_pat_b32(SV_VL8), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), scale_2);

                    q2 += 32;

                    const svuint8_t q2bits_2 = svld1_u8(svptrue_pat_b8(SV_VL32), q2);
                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_m(svptrue_pat_b8(SV_VL32), q2bits_2, m3s));
                    q8bytes_sv = svld1_s8(svptrue_pat_b8(SV_VL32), q8_sv); q8_sv += 32;

                    scale_1 = svsel(pred_s32, svdup_lane_s32(scales_sv_1, 0), svdup_lane_s32(scales_sv_1, 1));
                    sumi1 = svmla_s32_m(svptrue_pat_b32(SV_VL8), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), scale_1);

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_m(svptrue_pat_b8(SV_VL32), svlsr_n_u8_x(svptrue_pat_b8(SV_VL32), q2bits_2, 2), m3s));
                    q8bytes_sv = svld1_s8(svptrue_pat_b8(SV_VL32), q8_sv); q8_sv += 32;

                    scale_2 = svsel(pred_s32, svdup_lane_s32(scales_sv_1, 2), svdup_lane_s32(scales_sv_1, 3));
                    sumi1 = svmla_s32_m(svptrue_pat_b32(SV_VL8), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), scale_2);

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_m(svptrue_pat_b8(SV_VL32), svlsr_n_u8_x(svptrue_pat_b8(SV_VL32), q2bits_2, 4), m3s));
                    q8bytes_sv = svld1_s8(svptrue_pat_b8(SV_VL32), q8_sv); q8_sv += 32;

                    scale_1 = svsel(pred_s32, svdup_lane_s32(scales_sv_1, 4), svdup_lane_s32(scales_sv_1, 5));
                    sumi1 = svmla_s32_m(svptrue_pat_b32(SV_VL8), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), scale_1);

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_m(svptrue_pat_b8(SV_VL32), svlsr_n_u8_x(svptrue_pat_b8(SV_VL32), q2bits_2, 6), m3s));
                    q8bytes_sv = svld1_s8(svptrue_pat_b8(SV_VL32), q8_sv); q8_sv += 32;

                    scale_2 = svsel(pred_s32, svdup_lane_s32(scales_sv_1, 6), svdup_lane_s32(scales_sv_1, 7));
                    sumi1 = svmla_s32_m(svptrue_pat_b32(SV_VL8), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), scale_2);
                }
                acc_sum = svmla_f32_m(svptrue_pat_b32(SV_VL8), acc_sum, svcvt_f32_s32_x(svptrue_pat_b32(SV_VL8), sumi1), d_broad);
            }
            *s = svaddv_f32(svptrue_pat_b32(SV_VL8), acc_sum);
            break;

        default:
            assert(false && "Unsupported vector length");
            break;
    }

#elif __ARM_NEON
    const uint8x16_t m3 = vdupq_n_u8(0x3);
    const uint8x16_t m4 = vdupq_n_u8(0xF);

    const int32x4_t vzero = vdupq_n_s32(0);

    float sum = 0;

    for (int i = 0; i < nb; ++i) {
        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = -y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        const uint8_t * GGML_RESTRICT q2 = x[i].qs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;
        const uint8_t * GGML_RESTRICT sc = x[i].scales;

        const uint8x16_t mins_and_scales = vld1q_u8(sc);
        const uint8x16_t scales = vandq_u8(mins_and_scales, m4);
        const uint16x8_t sc_lo  = vmovl_u8(vget_low_u8(scales));
        const uint16x8_t sc_hi  = vmovl_u8(vget_high_u8(scales));
        const int32x4_t  sc32_0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc_lo)));
        const int32x4_t  sc32_1 = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sc_lo)));
        const int32x4_t  sc32_2 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc_hi)));
        const int32x4_t  sc32_3 = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sc_hi)));

        const uint8x16_t mins = vshrq_n_u8(mins_and_scales, 4);
        const ggml_int16x8x2_t q8sums = ggml_vld1q_s16_x2(y[i].bsums);
        const int16x8_t mins16_0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(mins)));
        const int16x8_t mins16_1 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(mins)));
        const int32x4_t s0 = vmlal_s16(vmull_s16(vget_low_s16 (mins16_0), vget_low_s16 (q8sums.val[0])),
                                       vget_high_s16(mins16_0), vget_high_s16(q8sums.val[0]));
        const int32x4_t s1 = vmlal_s16(vmull_s16(vget_low_s16 (mins16_1), vget_low_s16 (q8sums.val[1])),
                                       vget_high_s16(mins16_1), vget_high_s16(q8sums.val[1]));
        sum += dmin * vaddvq_s32(vaddq_s32(s0, s1));

        int32x4_t sumi0 = vzero;
        int32x4_t sumi1 = vzero;

        {
            const ggml_uint8x16x2_t q2b = ggml_vld1q_u8_x2(q2);
            const ggml_int8x16x4_t  q8a = ggml_vld1q_s8_x4(q8);
            const int32x4_t p0 = ggml_vdotq_s32(vzero, vreinterpretq_s8_u8(vandq_u8(q2b.val[0], m3)), q8a.val[0]);
            const int32x4_t p1 = ggml_vdotq_s32(vzero, vreinterpretq_s8_u8(vandq_u8(q2b.val[1], m3)), q8a.val[1]);
            const int32x4_t p2 = ggml_vdotq_s32(vzero, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2b.val[0], 2), m3)), q8a.val[2]);
            const int32x4_t p3 = ggml_vdotq_s32(vzero, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2b.val[1], 2), m3)), q8a.val[3]);
            sumi0 = vmlaq_s32(sumi0, vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), sc32_0);

            const ggml_int8x16x4_t  q8b = ggml_vld1q_s8_x4(q8 + 64);
            const int32x4_t p4 = ggml_vdotq_s32(vzero, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2b.val[0], 4), m3)), q8b.val[0]);
            const int32x4_t p5 = ggml_vdotq_s32(vzero, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2b.val[1], 4), m3)), q8b.val[1]);
            const int32x4_t p6 = ggml_vdotq_s32(vzero, vreinterpretq_s8_u8(vshrq_n_u8(q2b.val[0], 6)), q8b.val[2]);
            const int32x4_t p7 = ggml_vdotq_s32(vzero, vreinterpretq_s8_u8(vshrq_n_u8(q2b.val[1], 6)), q8b.val[3]);
            sumi1 = vmlaq_s32(sumi1, vpaddq_s32(vpaddq_s32(p4, p5), vpaddq_s32(p6, p7)), sc32_1);
        }
        {
            const ggml_uint8x16x2_t q2b = ggml_vld1q_u8_x2(q2 + 32);
            const ggml_int8x16x4_t  q8a = ggml_vld1q_s8_x4(q8 + 128);
            const int32x4_t p0 = ggml_vdotq_s32(vzero, vreinterpretq_s8_u8(vandq_u8(q2b.val[0], m3)), q8a.val[0]);
            const int32x4_t p1 = ggml_vdotq_s32(vzero, vreinterpretq_s8_u8(vandq_u8(q2b.val[1], m3)), q8a.val[1]);
            const int32x4_t p2 = ggml_vdotq_s32(vzero, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2b.val[0], 2), m3)), q8a.val[2]);
            const int32x4_t p3 = ggml_vdotq_s32(vzero, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2b.val[1], 2), m3)), q8a.val[3]);
            sumi0 = vmlaq_s32(sumi0, vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), sc32_2);

            const ggml_int8x16x4_t  q8b = ggml_vld1q_s8_x4(q8 + 192);
            const int32x4_t p4 = ggml_vdotq_s32(vzero, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2b.val[0], 4), m3)), q8b.val[0]);
            const int32x4_t p5 = ggml_vdotq_s32(vzero, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2b.val[1], 4), m3)), q8b.val[1]);
            const int32x4_t p6 = ggml_vdotq_s32(vzero, vreinterpretq_s8_u8(vshrq_n_u8(q2b.val[0], 6)), q8b.val[2]);
            const int32x4_t p7 = ggml_vdotq_s32(vzero, vreinterpretq_s8_u8(vshrq_n_u8(q2b.val[1], 6)), q8b.val[3]);
            sumi1 = vmlaq_s32(sumi1, vpaddq_s32(vpaddq_s32(p4, p5), vpaddq_s32(p6, p7)), sc32_3);
        }

        sum += d * vaddvq_s32(vaddq_s32(sumi0, sumi1));
    }

    *s = sum;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_q2_K_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_q3_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;

    const block_q3_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_q3_K * GGML_RESTRICT vx0 = vx;
        const block_q3_K * GGML_RESTRICT vx1 = (const block_q3_K *) ((const uint8_t *) vx + bx);
        const block_q8_K * GGML_RESTRICT vy0 = vy;
        const block_q8_K * GGML_RESTRICT vy1 = (const block_q8_K *) ((const uint8_t *) vy + by);

        const uint8x16_t m3b  = vdupq_n_u8(0x03);
        const uint8x16_t m0   = vdupq_n_u8(1);
        const uint8x16_t m1   = vdupq_n_u8(2);
        const uint8x16_t m2   = vdupq_n_u8(4);
        const uint8x16_t m3   = vdupq_n_u8(8);
        const int8x16_t  v32  = vdupq_n_s8(32);
        const int32x4_t  vzero = vdupq_n_s32(0);

        float32x4_t vfsum = vdupq_n_f32(0.0f);

        for (int i = 0; i < nb; ++i) {
            const block_q3_K * GGML_RESTRICT x0 = &vx0[i];
            const block_q3_K * GGML_RESTRICT x1 = &vx1[i];
            const block_q8_K * GGML_RESTRICT y0 = &vy0[i];
            const block_q8_K * GGML_RESTRICT y1 = &vy1[i];

            int8_t sc0[16];
            int8_t sc1[16];
            {
                uint32_t aux[3], utmp[4];
                memcpy(aux, x0->scales, 12);
                utmp[3] = ((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4);
                utmp[2] = ((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4);
                utmp[1] = (aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4);
                utmp[0] = (aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4);
                vst1q_s8(sc0, vsubq_s8(vreinterpretq_s8_u32(vld1q_u32(utmp)), v32));
            }
            {
                uint32_t aux[3], utmp[4];
                memcpy(aux, x1->scales, 12);
                utmp[3] = ((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4);
                utmp[2] = ((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4);
                utmp[1] = (aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4);
                utmp[0] = (aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4);
                vst1q_s8(sc1, vsubq_s8(vreinterpretq_s8_u32(vld1q_u32(utmp)), v32));
            }

            const uint8_t * GGML_RESTRICT q3_0 = x0->qs;
            const uint8_t * GGML_RESTRICT q3_1 = x1->qs;
            const int8_t  * GGML_RESTRICT q8_0 = y0->qs;
            const int8_t  * GGML_RESTRICT q8_1 = y1->qs;

            ggml_uint8x16x2_t qh0 = ggml_vld1q_u8_x2(x0->hmask);
            ggml_uint8x16x2_t qh1 = ggml_vld1q_u8_x2(x1->hmask);

            int32x4_t visum = vdupq_n_s32(0);
            int sc_idx = 0;

            for (int j = 0; j < QK_K / 128; ++j) {
                const ggml_uint8x16x2_t q3b0 = ggml_vld1q_u8_x2(q3_0); q3_0 += 32;
                const ggml_uint8x16x2_t q3b1 = ggml_vld1q_u8_x2(q3_1); q3_1 += 32;

                // First 64 elements (4 sub-blocks of 16)
                {
                    const ggml_int8x16x4_t y0_4 = ggml_vld1q_s8_x4(q8_0); q8_0 += 64;
                    const ggml_int8x16x4_t y1_4 = ggml_vld1q_s8_x4(q8_1); q8_1 += 64;

                    int8x16_t b0[4], b1[4];
                    b0[0] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3b0.val[0], m3b)),               vreinterpretq_s8_u8(vshlq_n_u8(vbicq_u8(m0, qh0.val[0]), 2)));
                    b0[1] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3b0.val[1], m3b)),               vreinterpretq_s8_u8(vshlq_n_u8(vbicq_u8(m0, qh0.val[1]), 2)));
                    b0[2] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3b0.val[0], 2), m3b)), vreinterpretq_s8_u8(vshlq_n_u8(vbicq_u8(m1, qh0.val[0]), 1)));
                    b0[3] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3b0.val[1], 2), m3b)), vreinterpretq_s8_u8(vshlq_n_u8(vbicq_u8(m1, qh0.val[1]), 1)));

                    b1[0] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3b1.val[0], m3b)),               vreinterpretq_s8_u8(vshlq_n_u8(vbicq_u8(m0, qh1.val[0]), 2)));
                    b1[1] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3b1.val[1], m3b)),               vreinterpretq_s8_u8(vshlq_n_u8(vbicq_u8(m0, qh1.val[1]), 2)));
                    b1[2] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3b1.val[0], 2), m3b)), vreinterpretq_s8_u8(vshlq_n_u8(vbicq_u8(m1, qh1.val[0]), 1)));
                    b1[3] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3b1.val[1], 2), m3b)), vreinterpretq_s8_u8(vshlq_n_u8(vbicq_u8(m1, qh1.val[1]), 1)));

                    for (int k = 0; k < 4; ++k) {
                        const int64x2_t x0_64 = vreinterpretq_s64_s8(b0[k]);
                        const int64x2_t x1_64 = vreinterpretq_s64_s8(b1[k]);
                        const int64x2_t y0_64 = vreinterpretq_s64_s8(y0_4.val[k]);
                        const int64x2_t y1_64 = vreinterpretq_s64_s8(y1_4.val[k]);
                        const int8x16_t lx_l  = vreinterpretq_s8_s64(vzip1q_s64(x0_64, x1_64));
                        const int8x16_t lx_h  = vreinterpretq_s8_s64(vzip2q_s64(x0_64, x1_64));
                        const int8x16_t ry_l  = vreinterpretq_s8_s64(vzip1q_s64(y0_64, y1_64));
                        const int8x16_t ry_h  = vreinterpretq_s8_s64(vzip2q_s64(y0_64, y1_64));
                        const int32x4_t vr    = vmmlaq_s32(vmmlaq_s32(vzero, lx_l, ry_l), lx_h, ry_h);
                        const int32x4_t bsc   = vld1q_s32(((const int32_t[4]) { sc0[sc_idx], sc0[sc_idx], sc1[sc_idx], sc1[sc_idx] }));
                        visum = vmlaq_s32(visum, vr, bsc);
                        sc_idx++;
                    }
                }

                // Second 64 elements (4 sub-blocks of 16)
                {
                    const ggml_int8x16x4_t y0_4 = ggml_vld1q_s8_x4(q8_0); q8_0 += 64;
                    const ggml_int8x16x4_t y1_4 = ggml_vld1q_s8_x4(q8_1); q8_1 += 64;

                    int8x16_t b0[4], b1[4];
                    b0[0] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3b0.val[0], 4), m3b)), vreinterpretq_s8_u8(vbicq_u8(m2, qh0.val[0])));
                    b0[1] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3b0.val[1], 4), m3b)), vreinterpretq_s8_u8(vbicq_u8(m2, qh0.val[1])));
                    b0[2] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3b0.val[0], 6), m3b)), vreinterpretq_s8_u8(vshrq_n_u8(vbicq_u8(m3, qh0.val[0]), 1)));
                    b0[3] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3b0.val[1], 6), m3b)), vreinterpretq_s8_u8(vshrq_n_u8(vbicq_u8(m3, qh0.val[1]), 1)));

                    b1[0] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3b1.val[0], 4), m3b)), vreinterpretq_s8_u8(vbicq_u8(m2, qh1.val[0])));
                    b1[1] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3b1.val[1], 4), m3b)), vreinterpretq_s8_u8(vbicq_u8(m2, qh1.val[1])));
                    b1[2] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3b1.val[0], 6), m3b)), vreinterpretq_s8_u8(vshrq_n_u8(vbicq_u8(m3, qh1.val[0]), 1)));
                    b1[3] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3b1.val[1], 6), m3b)), vreinterpretq_s8_u8(vshrq_n_u8(vbicq_u8(m3, qh1.val[1]), 1)));

                    for (int k = 0; k < 4; ++k) {
                        const int64x2_t x0_64 = vreinterpretq_s64_s8(b0[k]);
                        const int64x2_t x1_64 = vreinterpretq_s64_s8(b1[k]);
                        const int64x2_t y0_64 = vreinterpretq_s64_s8(y0_4.val[k]);
                        const int64x2_t y1_64 = vreinterpretq_s64_s8(y1_4.val[k]);
                        const int8x16_t lx_l  = vreinterpretq_s8_s64(vzip1q_s64(x0_64, x1_64));
                        const int8x16_t lx_h  = vreinterpretq_s8_s64(vzip2q_s64(x0_64, x1_64));
                        const int8x16_t ry_l  = vreinterpretq_s8_s64(vzip1q_s64(y0_64, y1_64));
                        const int8x16_t ry_h  = vreinterpretq_s8_s64(vzip2q_s64(y0_64, y1_64));
                        const int32x4_t vr    = vmmlaq_s32(vmmlaq_s32(vzero, lx_l, ry_l), lx_h, ry_h);
                        const int32x4_t bsc   = vld1q_s32(((const int32_t[4]) { sc0[sc_idx], sc0[sc_idx], sc1[sc_idx], sc1[sc_idx] }));
                        visum = vmlaq_s32(visum, vr, bsc);
                        sc_idx++;
                    }
                }

                if (j == 0) {
                    qh0.val[0] = vshrq_n_u8(qh0.val[0], 4);
                    qh0.val[1] = vshrq_n_u8(qh0.val[1], 4);
                    qh1.val[0] = vshrq_n_u8(qh1.val[0], 4);
                    qh1.val[1] = vshrq_n_u8(qh1.val[1], 4);
                }
            }

            const float dx0 = GGML_CPU_FP16_TO_FP32(x0->d);
            const float dx1 = GGML_CPU_FP16_TO_FP32(x1->d);
            const float dy0 = y0->d;
            const float dy1 = y1->d;
            const float32x4_t sb_scale = vld1q_f32(((const float[4]) { dx0 * dy0, dx0 * dy1, dx1 * dy0, dx1 * dy1 }));
            vfsum = vfmaq_f32(vfsum, vcvtq_f32_s32(visum), sb_scale);
        }

        vfsum = vzip1q_f32(vfsum, vextq_f32(vfsum, vfsum, 2));
        vst1_f32(s,      vget_low_f32 (vfsum));
        vst1_f32(s + bs, vget_high_f32(vfsum));
        return;
    }
#endif

#if defined(__ARM_FEATURE_SVE)

    uint32_t aux[3];
    uint32_t utmp[4];

    const int8_t m32 = 32;
    const int vector_length = svcntb()*8;
    const svuint8_t m3b_sv = svdup_n_u8(0x3);
    const svint32_t vzero_sv = svdup_n_s32(0);

    const svuint8_t m0_sv = svdup_n_u8(1);
    const svuint8_t m1_sv = svlsl_n_u8_x(svptrue_b8(), m0_sv, 1);
    const svuint8_t m2_sv = svlsl_n_u8_x(svptrue_b8(), m0_sv, 2);
    const svuint8_t m3_sv = svlsl_n_u8_x(svptrue_b8(), m0_sv, 3);

    float sum = 0;

    for (int i = 0; i < nb; ++i) {

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);

        const uint8_t * GGML_RESTRICT q3_sv = x[i].qs;
        const uint8_t * GGML_RESTRICT qh_sv = x[i].hmask;
        const int8_t  * GGML_RESTRICT q8_sv = y[i].qs;

        // Set up scales
        memcpy(aux, x[i].scales, 12);
        utmp[3] = ((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4);
        utmp[2] = ((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4);
        utmp[1] = (aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4);
        utmp[0] = (aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4);

        int8_t * scale = (int8_t *)utmp;

        for (int j = 0; j < 16; ++j) scale[j] -= m32;

        switch (vector_length) {
            case 128:
                {
                    svuint8_t qhbits_sv_1 = svld1_u8(svptrue_b8(), qh_sv);
                    svuint8_t qhbits_sv_2 = svld1_u8(svptrue_b8(), qh_sv+16);
                    svuint8_t q3h_sv;

                    svint32_t sumi1_1 = svdup_n_s32(0);
                    svint8_t q3bytes_sv;

                    for (int j = 0; j < QK_K/128; ++j) {

                        const svuint8_t q3bits_sv = svld1_u8(svptrue_b8(), q3_sv); q3_sv += 16;
                        const svuint8_t q3bits_sv_1 = svld1_u8(svptrue_b8(), q3_sv); q3_sv += 16;
                        svint8_t q8bytes_1_sv_1 = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;
                        svint8_t q8bytes_1_sv_2 = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                        q3h_sv = svlsl_n_u8_x(svptrue_b8(), svbic_u8_x(svptrue_b8(), m0_sv, qhbits_sv_1), 2);
                        q3bytes_sv = svsub_s8_x(svptrue_b8(), svreinterpret_s8_u8(svand_u8_m(svptrue_b8(), q3bits_sv, m3b_sv)), svreinterpret_s8_u8(q3h_sv));

                        sumi1_1 = svmla_s32_m(svptrue_b32(), sumi1_1, svdot_s32(vzero_sv, q3bytes_sv, q8bytes_1_sv_1), svdup_n_s32((int32_t)scale[0]));

                        q3h_sv = svlsl_n_u8_x(svptrue_b8(), svbic_u8_x(svptrue_b8(), m0_sv, qhbits_sv_2), 2);
                        q3bytes_sv = svsub_s8_x(svptrue_b8(), svreinterpret_s8_u8(svand_u8_m(svptrue_b8(), q3bits_sv_1, m3b_sv)), svreinterpret_s8_u8(q3h_sv));

                        sumi1_1 = svmla_s32_m(svptrue_b32(), sumi1_1, svdot_s32(vzero_sv, q3bytes_sv, q8bytes_1_sv_2), svdup_n_s32((int32_t)scale[1]));

                        q8bytes_1_sv_1 = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;
                        q8bytes_1_sv_2 = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                        q3h_sv = svlsl_n_u8_x(svptrue_b8(), svbic_u8_x(svptrue_b8(), m1_sv, qhbits_sv_1), 1);
                        q3bytes_sv = svsub_s8_x(svptrue_b8(), svreinterpret_s8_u8(svand_u8_m(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q3bits_sv, 2), m3b_sv)), svreinterpret_s8_u8(q3h_sv));

                        sumi1_1 = svmla_s32_m(svptrue_b32(), sumi1_1, svdot_s32(vzero_sv, q3bytes_sv, q8bytes_1_sv_1), svdup_n_s32((int32_t)scale[2]));

                        q3h_sv = svlsl_n_u8_x(svptrue_b8(), svbic_u8_x(svptrue_b8(), m1_sv, qhbits_sv_2), 1);
                        q3bytes_sv = svsub_s8_x(svptrue_b8(), svreinterpret_s8_u8(svand_u8_m(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q3bits_sv_1, 2), m3b_sv)), svreinterpret_s8_u8(q3h_sv));

                        sumi1_1 = svmla_s32_m(svptrue_b32(), sumi1_1, svdot_s32(vzero_sv, q3bytes_sv, q8bytes_1_sv_2), svdup_n_s32((int32_t)scale[3]));


                        scale += 4;
                        q8bytes_1_sv_1 = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;
                        q8bytes_1_sv_2 = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                        q3h_sv = svbic_u8_x(svptrue_b8(), m2_sv, qhbits_sv_1);
                        q3bytes_sv = svsub_s8_x(svptrue_b8(), svreinterpret_s8_u8(svand_u8_m(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q3bits_sv, 4), m3b_sv)), svreinterpret_s8_u8(q3h_sv));

                        sumi1_1 = svmla_s32_m(svptrue_b32(), sumi1_1, svdot_s32(vzero_sv, q3bytes_sv, q8bytes_1_sv_1), svdup_n_s32((int32_t)scale[0]));

                        q3h_sv = svbic_u8_x(svptrue_b8(), m2_sv, qhbits_sv_2);
                        q3bytes_sv = svsub_s8_x(svptrue_b8(), svreinterpret_s8_u8(svand_u8_m(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q3bits_sv_1, 4), m3b_sv)), svreinterpret_s8_u8(q3h_sv));

                        sumi1_1 = svmla_s32_m(svptrue_b32(), sumi1_1, svdot_s32(vzero_sv, q3bytes_sv, q8bytes_1_sv_2), svdup_n_s32((int32_t)scale[1]));


                        q8bytes_1_sv_1 = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;
                        q8bytes_1_sv_2 = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                        q3h_sv = svlsr_n_u8_x(svptrue_b8(), svbic_u8_x(svptrue_b8(), m3_sv, qhbits_sv_1), 1);
                        q3bytes_sv = svsub_s8_x(svptrue_b8(), svreinterpret_s8_u8(svand_u8_m(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q3bits_sv, 6), m3b_sv)), svreinterpret_s8_u8(q3h_sv));

                        sumi1_1 = svmla_s32_m(svptrue_b32(), sumi1_1, svdot_s32(vzero_sv, q3bytes_sv, q8bytes_1_sv_1), svdup_n_s32((int32_t)scale[2]));

                        q3h_sv = svlsr_n_u8_x(svptrue_b8(), svbic_u8_x(svptrue_b8(), m3_sv, qhbits_sv_2), 1);
                        q3bytes_sv = svsub_s8_x(svptrue_b8(), svreinterpret_s8_u8(svand_u8_m(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q3bits_sv_1, 6), m3b_sv)), svreinterpret_s8_u8(q3h_sv));

                        sumi1_1 = svmla_s32_m(svptrue_b32(), sumi1_1, svdot_s32(vzero_sv, q3bytes_sv, q8bytes_1_sv_2), svdup_n_s32((int32_t)scale[3]));

                        if (j == 0) {
                            qhbits_sv_1 = svlsr_n_u8_x(svptrue_b8(), qhbits_sv_1, 4);
                            qhbits_sv_2 = svlsr_n_u8_x(svptrue_b8(), qhbits_sv_2, 4);
                        }

                        scale += 4;
                    }

                    sum += d * (svaddv_s32(svptrue_b32(), sumi1_1));
                } break;
            case 256:
            case 512:
                {
                    svuint8_t qhbits_sv = svld1_u8(svptrue_pat_b8(SV_VL32), qh_sv);
                    svuint8_t q3h_sv;

                    svint32_t sumi1_1 = svdup_n_s32(0);
                    svint8_t q3bytes_sv;

                    for (int j = 0; j < QK_K/128; ++j) {

                        const svuint8_t q3bits_sv = svld1_u8(svptrue_pat_b8(SV_VL32), q3_sv); q3_sv += 32;
                        svint8_t q8bytes_1_sv_1 = svld1_s8(svptrue_pat_b8(SV_VL32), q8_sv); q8_sv += 32;
                        svint8_t q8bytes_1_sv_2 = svld1_s8(svptrue_pat_b8(SV_VL32), q8_sv); q8_sv += 32;

                        q3h_sv = svlsl_n_u8_x(svptrue_pat_b8(SV_VL32), svbic_u8_x(svptrue_pat_b8(SV_VL32), m0_sv, qhbits_sv), 2);
                        q3bytes_sv = svsub_s8_x(svptrue_pat_b8(SV_VL32), svreinterpret_s8_u8(svand_u8_m(svptrue_pat_b8(SV_VL32), q3bits_sv, m3b_sv)), svreinterpret_s8_u8(q3h_sv));


                        svint32_t scale_1 = svsel_s32(svptrue_pat_b32(SV_VL4), svdup_n_s32((int32_t)scale[0]), svdup_n_s32((int32_t)scale[1]));
                        sumi1_1 = svmla_s32_m(svptrue_pat_b32(SV_VL8), sumi1_1, svdot_s32(vzero_sv, q3bytes_sv, q8bytes_1_sv_1), scale_1);

                        q3h_sv = svlsl_n_u8_x(svptrue_pat_b8(SV_VL32), svbic_u8_x(svptrue_pat_b8(SV_VL32), m1_sv, qhbits_sv), 1);
                        q3bytes_sv = svsub_s8_x(svptrue_pat_b8(SV_VL32), svreinterpret_s8_u8(svand_u8_m(svptrue_pat_b8(SV_VL32), svlsr_n_u8_x(svptrue_pat_b8(SV_VL32), q3bits_sv, 2), m3b_sv)), svreinterpret_s8_u8(q3h_sv));

                        scale_1 = svsel_s32(svptrue_pat_b32(SV_VL4), svdup_n_s32((int32_t)scale[2]), svdup_n_s32((int32_t)scale[3]));
                        sumi1_1 = svmla_s32_m(svptrue_pat_b32(SV_VL8), sumi1_1, svdot_s32(vzero_sv, q3bytes_sv, q8bytes_1_sv_2), scale_1);

                        scale += 4;
                        q8bytes_1_sv_1 = svld1_s8(svptrue_pat_b8(SV_VL32), q8_sv); q8_sv += 32;
                        q8bytes_1_sv_2 = svld1_s8(svptrue_pat_b8(SV_VL32), q8_sv); q8_sv += 32;

                        q3h_sv = svbic_u8_x(svptrue_pat_b8(SV_VL32), m2_sv, qhbits_sv);
                        q3bytes_sv = svsub_s8_x(svptrue_pat_b8(SV_VL32), svreinterpret_s8_u8(svand_u8_m(svptrue_pat_b8(SV_VL32), svlsr_n_u8_x(svptrue_pat_b8(SV_VL32), q3bits_sv, 4), m3b_sv)), svreinterpret_s8_u8(q3h_sv));

                        scale_1 = svsel_s32(svptrue_pat_b32(SV_VL4), svdup_n_s32((int32_t)scale[0]), svdup_n_s32((int32_t)scale[1]));
                        sumi1_1 = svmla_s32_m(svptrue_pat_b32(SV_VL8), sumi1_1, svdot_s32(vzero_sv, q3bytes_sv, q8bytes_1_sv_1), scale_1);

                        q3h_sv = svlsr_n_u8_x(svptrue_pat_b8(SV_VL32), svbic_u8_x(svptrue_pat_b8(SV_VL32), m3_sv, qhbits_sv), 1);
                        q3bytes_sv = svsub_s8_x(svptrue_pat_b8(SV_VL32), svreinterpret_s8_u8(svand_u8_m(svptrue_pat_b8(SV_VL32), svlsr_n_u8_x(svptrue_pat_b8(SV_VL32), q3bits_sv, 6), m3b_sv)), svreinterpret_s8_u8(q3h_sv));

                        scale_1 = svsel_s32(svptrue_pat_b32(SV_VL4), svdup_n_s32((int32_t)scale[2]), svdup_n_s32((int32_t)scale[3]));
                        sumi1_1 = svmla_s32_m(svptrue_pat_b32(SV_VL8), sumi1_1, svdot_s32(vzero_sv, q3bytes_sv, q8bytes_1_sv_2), scale_1);

                        if (j == 0) {
                            qhbits_sv = svlsr_n_u8_x(svptrue_pat_b8(SV_VL32), qhbits_sv, 4);
                        }

                        scale += 4;
                    }

                    sum += d * (svaddv_s32(svptrue_pat_b32(SV_VL8), sumi1_1));
                } break;
            default:
                assert(false && "Unsupported vector length");
                break;
        }
    }
    *s = sum;

#elif __ARM_NEON

    uint32_t aux[3];
    uint32_t utmp[4];

    const uint8x16_t m3b = vdupq_n_u8(0x3);
    const int32x4_t  vzero = vdupq_n_s32(0);

    const uint8x16_t m0 = vdupq_n_u8(1);
    const uint8x16_t m1 = vshlq_n_u8(m0, 1);
    const uint8x16_t m2 = vshlq_n_u8(m0, 2);
    const uint8x16_t m3 = vshlq_n_u8(m0, 3);
    const int8_t m32 = 32;

    ggml_int8x16x4_t q3bytes;

    float sum = 0;

    for (int i = 0; i < nb; ++i) {

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);

        const uint8_t * GGML_RESTRICT q3 = x[i].qs;
        const uint8_t * GGML_RESTRICT qh = x[i].hmask;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        ggml_uint8x16x2_t qhbits = ggml_vld1q_u8_x2(qh);

        ggml_uint8x16x4_t q3h;

        int32_t isum = 0;

        // Set up scales
        memcpy(aux, x[i].scales, 12);
        utmp[3] = ((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4);
        utmp[2] = ((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4);
        utmp[1] = (aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4);
        utmp[0] = (aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4);

        int8_t * scale = (int8_t *)utmp;
        for (int j = 0; j < 16; ++j) scale[j] -= m32;

        for (int j = 0; j < QK_K/128; ++j) {

            const ggml_uint8x16x2_t q3bits = ggml_vld1q_u8_x2(q3); q3 += 32;
            const ggml_int8x16x4_t q8bytes_1 = ggml_vld1q_s8_x4(q8); q8 += 64;
            const ggml_int8x16x4_t q8bytes_2 = ggml_vld1q_s8_x4(q8); q8 += 64;

            q3h.val[0] = vshlq_n_u8(vbicq_u8(m0, qhbits.val[0]), 2);
            q3h.val[1] = vshlq_n_u8(vbicq_u8(m0, qhbits.val[1]), 2);
            q3h.val[2] = vshlq_n_u8(vbicq_u8(m1, qhbits.val[0]), 1);
            q3h.val[3] = vshlq_n_u8(vbicq_u8(m1, qhbits.val[1]), 1);

            q3bytes.val[0] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3bits.val[0], m3b)), vreinterpretq_s8_u8(q3h.val[0]));
            q3bytes.val[1] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3bits.val[1], m3b)), vreinterpretq_s8_u8(q3h.val[1]));
            q3bytes.val[2] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.val[0], 2), m3b)), vreinterpretq_s8_u8(q3h.val[2]));
            q3bytes.val[3] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.val[1], 2), m3b)), vreinterpretq_s8_u8(q3h.val[3]));

            isum += vaddvq_s32(ggml_vdotq_s32(vzero, q3bytes.val[0], q8bytes_1.val[0])) * scale[0];
            isum += vaddvq_s32(ggml_vdotq_s32(vzero, q3bytes.val[1], q8bytes_1.val[1])) * scale[1];
            isum += vaddvq_s32(ggml_vdotq_s32(vzero, q3bytes.val[2], q8bytes_1.val[2])) * scale[2];
            isum += vaddvq_s32(ggml_vdotq_s32(vzero, q3bytes.val[3], q8bytes_1.val[3])) * scale[3];

            scale += 4;

            q3h.val[0] = vbicq_u8(m2, qhbits.val[0]);
            q3h.val[1] = vbicq_u8(m2, qhbits.val[1]);
            q3h.val[2] = vshrq_n_u8(vbicq_u8(m3, qhbits.val[0]), 1);
            q3h.val[3] = vshrq_n_u8(vbicq_u8(m3, qhbits.val[1]), 1);

            q3bytes.val[0] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.val[0], 4), m3b)), vreinterpretq_s8_u8(q3h.val[0]));
            q3bytes.val[1] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.val[1], 4), m3b)), vreinterpretq_s8_u8(q3h.val[1]));
            q3bytes.val[2] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.val[0], 6), m3b)), vreinterpretq_s8_u8(q3h.val[2]));
            q3bytes.val[3] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.val[1], 6), m3b)), vreinterpretq_s8_u8(q3h.val[3]));

            isum += vaddvq_s32(ggml_vdotq_s32(vzero, q3bytes.val[0], q8bytes_2.val[0])) * scale[0];
            isum += vaddvq_s32(ggml_vdotq_s32(vzero, q3bytes.val[1], q8bytes_2.val[1])) * scale[1];
            isum += vaddvq_s32(ggml_vdotq_s32(vzero, q3bytes.val[2], q8bytes_2.val[2])) * scale[2];
            isum += vaddvq_s32(ggml_vdotq_s32(vzero, q3bytes.val[3], q8bytes_2.val[3])) * scale[3];

            scale += 4;

            if (j == 0) {
                qhbits.val[0] = vshrq_n_u8(qhbits.val[0], 4);
                qhbits.val[1] = vshrq_n_u8(qhbits.val[1], 4);
            }

        }
        sum += d * isum;

    }

    *s = sum;

#else
    UNUSED(kmask1);
    UNUSED(kmask2);
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_q3_K_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif

}

#ifdef __ARM_FEATURE_SVE
static inline svuint32_t ggml_decode_q4scales_and_mins_for_mmla(const uint32_t * vx_scales) {
    const svbool_t pg_all   = svptrue_pat_b32(SV_VL4);
    const svbool_t pg_false = svpfalse_b();            // 0x0000
    const svbool_t pg_lo_8  = svwhilelt_b8_s32(0,  8); // 0x00ff
    const svbool_t pg_odd   = svzip1_b32(pg_false, pg_lo_8);

    svuint32_t vutmp_hi, vutmp_lo;
    svuint32_t vx01 = svld1_u32(pg_lo_8, vx_scales);
    vutmp_hi = svzip1_u32(vx01, vx01);
    vutmp_hi = svlsr_n_u32_m(pg_odd, vutmp_hi, 2);
    vutmp_hi = svreinterpret_u32_u64(svand_n_u64_x(pg_all, svreinterpret_u64_u32(vutmp_hi), UINT64_C(0x303030303f3f3f3f)));
    const svuint32_t vx2 = svdup_u32(vx_scales[2]);
    vutmp_lo = svlsr_u32_x(pg_all, vx2, svreinterpret_u32_s32(svindex_s32(-2, 2)));
    vutmp_lo = svand_n_u32_z(pg_odd, vutmp_lo, UINT32_C(0x0f0f0f0f));
    svuint32_t vutmp = svorr_u32_z(pg_all, vutmp_hi, vutmp_lo);
    return vutmp;
}
#endif

void ggml_vec_dot_q4_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
#ifdef __ARM_FEATURE_MATMUL_INT8
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];
#ifdef __ARM_FEATURE_SVE
    const int vector_length = ggml_cpu_get_sve_cnt()*8;
#endif

#if defined(__ARM_FEATURE_SVE) && defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        svbool_t pg32_2 = svptrue_pat_b32(SV_VL2);

        const block_q4_K * GGML_RESTRICT vx0 = vx;
        const block_q8_K * GGML_RESTRICT vy0 = vy;
        const block_q4_K * GGML_RESTRICT vx1 = (const block_q4_K *) ((const uint8_t*)vx + bx);
        const block_q8_K * GGML_RESTRICT vy1 = (const block_q8_K *) ((const uint8_t*)vy + by);

        union {
            uint32_t u32[8];
            uint64_t u64[4];
        } new_utmp;

        svfloat32_t sumf1 = svdup_n_f32(0);

        switch (vector_length) {
            case 128:
                {
                    svbool_t pg_false = svpfalse_b();
                    svbool_t pg_lo_8  = svwhilelt_b8_s32(0,  8);
                    svbool_t vmins_mask1= svzip1_b32(pg_lo_8, pg_false);
                    svbool_t vmins_mask2 = svzip1_b32(pg_false, pg_lo_8);
                    svbool_t pg128_all  = svptrue_pat_b8(SV_VL16);
                    for (int i = 0; i < nb; ++i) {
                        svfloat32_t vy_d = svuzp1_f32(svdup_n_f32(vy0[i].d), svdup_n_f32(vy1[i].d));
                        svfloat32_t vx_d = svzip1_f32(svdup_n_f32(GGML_FP16_TO_FP32(vx0[i].d)), svdup_n_f32(GGML_FP16_TO_FP32(vx1[i].d)));
                        svfloat32_t svsuper_block_scales = svmul_f32_x(pg128_all, vy_d, vx_d);
                        svfloat32_t vx_dmins = svzip1_f32(svdup_n_f32(GGML_FP16_TO_FP32(vx0[i].dmin)), svdup_n_f32(GGML_FP16_TO_FP32(vx1[i].dmin)));
                        svfloat32_t vy_dmins = svuzp1_f32(svdup_n_f32(vy0[i].d), svdup_n_f32(vy1[i].d));
                        svfloat32_t svdmins = svmul_n_f32_x(pg128_all, svmul_f32_x(pg128_all, vy_dmins, vx_dmins), -1);
                        const uint8_t * GGML_RESTRICT q4_0 = vx0[i].qs;
                        const int8_t  * GGML_RESTRICT q8_0 = vy0[i].qs;
                        const uint8_t * GGML_RESTRICT q4_1 = vx1[i].qs;
                        const int8_t  * GGML_RESTRICT q8_1 = vy1[i].qs;
                        svint16_t lo = svld1_s16(pg128_all, vy0[i].bsums + 0);
                        svint16_t hi = svld1_s16(pg128_all, vy0[i].bsums + 8);
                        svint16_t sum_tmp1 = svuzp1_s16(lo, hi);
                        svint16_t sum_tmp2 = svuzp2_s16(lo, hi);
                        svint16_t svq8sums_0 = svadd_s16_x(pg128_all, sum_tmp1, sum_tmp2);
                        lo = svld1_s16(pg128_all, vy1[i].bsums + 0);
                        hi = svld1_s16(pg128_all, vy1[i].bsums + 8);
                        sum_tmp1 = svuzp1(lo, hi);
                        sum_tmp2 = svuzp2(lo, hi);
                        svint16_t svq8sums_1 = svadd_s16_x(pg128_all, sum_tmp1, sum_tmp2);
                        svuint32_t decoded_scales0 = ggml_decode_q4scales_and_mins_for_mmla((const uint32_t *)vx0[i].scales);
                        svuint32_t decoded_scales1 = ggml_decode_q4scales_and_mins_for_mmla((const uint32_t *)vx1[i].scales);
                        svuint32x2_t decoded_scales = svcreate2_u32(decoded_scales0, decoded_scales1);
                        svst2_u32(pg128_all, new_utmp.u32, decoded_scales);
                        svint16_t svmins8_0 = svreinterpret_s16_u16(svunpklo_u16(svreinterpret_u8_u32(svuzp1_u32(svld1_u32(vmins_mask1, new_utmp.u32+4), svdup_n_u32(0)))));
                        svint16_t svmins8_1 = svreinterpret_s16_u16(svunpklo_u16(svreinterpret_u8_u32(svuzp2_u32(svld1_u32(vmins_mask2, new_utmp.u32+4), svdup_n_u32(0)))));
                        svint32_t svsumfs_tmp1 = svreinterpret_s32_s64(svdot_s64(svdup_n_s64(0), svq8sums_0, svmins8_0));
                        svint32_t svsumfs_tmp2 = svreinterpret_s32_s64(svdot_s64(svdup_n_s64(0), svq8sums_0, svmins8_1));
                        svint32_t svsumfs_tmp3 = svtrn1_s32(svsumfs_tmp1, svsumfs_tmp2);
                        svint32_t svsumfs_tmp4 = svreinterpret_s32_s64(svdot_s64(svdup_n_s64(0), svq8sums_1, svmins8_0));
                        svint32_t svsumfs_tmp5 = svreinterpret_s32_s64(svdot_s64(svdup_n_s64(0), svq8sums_1, svmins8_1));
                        svint32_t svsumfs_tmp6 = svtrn1_s32(svsumfs_tmp4, svsumfs_tmp5);
                        svint32_t svsumfs_tmp7 = svreinterpret_s32_s64(svtrn2_s64(svreinterpret_s64_s32(svsumfs_tmp3), svreinterpret_s64_s32(svsumfs_tmp6)));
                        svint32_t svsumfs_tmp8 = svreinterpret_s32_s64(svtrn1_s64(svreinterpret_s64_s32(svsumfs_tmp3), svreinterpret_s64_s32(svsumfs_tmp6)));
                        svint32_t svsumfs_tmp = svadd_s32_x(pg128_all, svsumfs_tmp7, svsumfs_tmp8);
                        svint32_t svscales, sumi1, sumi2;
                        svint32_t acc_sumif1 = svdup_n_s32(0);
                        svint32_t acc_sumif2 = svdup_n_s32(0);
                        svint8_t q4bytes_0_l, q4bytes_0_h, q4bytes_1_l, q4bytes_1_h, l0, l1, l2, l3,
                                 q8bytes_0_h, q8bytes_0_l, q8bytes_1_h, q8bytes_1_l, r0, r1, r2, r3;
#pragma GCC unroll 1
                        for (int j = 0; j < QK_K/64; ++j) {
                            q4bytes_0_l = svreinterpret_s8_u8(svand_n_u8_x(pg128_all, svld1_u8(pg128_all, q4_0), 0xf));
                            q4bytes_1_l = svreinterpret_s8_u8(svand_n_u8_x(pg128_all, svld1_u8(pg128_all, q4_1), 0xf));
                            q4bytes_0_h = svreinterpret_s8_u8(svand_n_u8_x(pg128_all, svld1_u8(pg128_all, q4_0+16), 0xf));
                            q4bytes_1_h = svreinterpret_s8_u8(svand_n_u8_x(pg128_all, svld1_u8(pg128_all, q4_1+16), 0xf));
                            l0 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q4bytes_0_l), svreinterpret_s64_s8(q4bytes_1_l)));
                            l1 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q4bytes_0_l), svreinterpret_s64_s8(q4bytes_1_l)));
                            l2 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q4bytes_0_h), svreinterpret_s64_s8(q4bytes_1_h)));
                            l3 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q4bytes_0_h), svreinterpret_s64_s8(q4bytes_1_h)));
                            q8bytes_0_h = svld1_s8(pg128_all, q8_0);
                            q8bytes_1_h = svld1_s8(pg128_all, q8_1);
                            q8bytes_0_l = svld1_s8(pg128_all, q8_0+16);
                            q8bytes_1_l = svld1_s8(pg128_all, q8_1+16);
                            r0 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q8bytes_0_h), svreinterpret_s64_s8(q8bytes_1_h)));
                            r1 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q8bytes_0_h), svreinterpret_s64_s8(q8bytes_1_h)));
                            r2 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q8bytes_0_l), svreinterpret_s64_s8(q8bytes_1_l)));
                            r3 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q8bytes_0_l), svreinterpret_s64_s8(q8bytes_1_l)));
                            sumi1 = svmmla_s32(svmmla_s32(svmmla_s32(svmmla_s32(svdup_n_s32(0), r0, l0), r1, l1), r2, l2), r3, l3);
                            svscales = svreinterpret_s32_u32(svlsr_n_u32_x(pg128_all, svlsl_n_u32_x(pg128_all, svreinterpret_u32_u64(svdup_n_u64(new_utmp.u64[j/2])), 8*(4-2*(j%2)-1)), 24));
                            acc_sumif1 = svmla_s32_x(pg128_all, acc_sumif1, svscales, sumi1);

                            q4bytes_0_l = svreinterpret_s8_u8(svlsr_n_u8_x(pg128_all, svld1_u8(pg128_all, q4_0), 4));
                            q4bytes_1_l = svreinterpret_s8_u8(svlsr_n_u8_x(pg128_all, svld1_u8(pg128_all, q4_1), 4));
                            q4bytes_0_h = svreinterpret_s8_u8(svlsr_n_u8_x(pg128_all, svld1_u8(pg128_all, q4_0+16), 4));
                            q4bytes_1_h = svreinterpret_s8_u8(svlsr_n_u8_x(pg128_all, svld1_u8(pg128_all, q4_1+16), 4));
                            l0 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q4bytes_0_l), svreinterpret_s64_s8(q4bytes_1_l)));
                            l1 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q4bytes_0_l), svreinterpret_s64_s8(q4bytes_1_l)));
                            l2 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q4bytes_0_h), svreinterpret_s64_s8(q4bytes_1_h)));
                            l3 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q4bytes_0_h), svreinterpret_s64_s8(q4bytes_1_h)));
                            q8bytes_0_h = svld1_s8(pg128_all, q8_0+32);
                            q8bytes_1_h = svld1_s8(pg128_all, q8_1+32);
                            q8bytes_0_l = svld1_s8(pg128_all, q8_0+48);
                            q8bytes_1_l = svld1_s8(pg128_all, q8_1+48);
                            r0 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q8bytes_0_h), svreinterpret_s64_s8(q8bytes_1_h)));
                            r1 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q8bytes_0_h), svreinterpret_s64_s8(q8bytes_1_h)));
                            r2 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q8bytes_0_l), svreinterpret_s64_s8(q8bytes_1_l)));
                            r3 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q8bytes_0_l), svreinterpret_s64_s8(q8bytes_1_l)));
                            sumi2 = svmmla_s32(svmmla_s32(svmmla_s32(svmmla_s32(svdup_n_s32(0), r0, l0), r1, l1), r2, l2), r3, l3);
                            svscales = svreinterpret_s32_u32(svlsr_n_u32_x(pg128_all, svlsl_n_u32_x(pg128_all, svreinterpret_u32_u64(svdup_n_u64(new_utmp.u64[j/2])), 8*(4-2*(j%2)-2)), 24));
                            acc_sumif2 = svmla_s32_x(pg128_all, acc_sumif2, svscales, sumi2);
                            q4_0 += 32; q4_1 += 32; q8_0 += 64; q8_1 += 64;
                        }
                        sumf1 = svmla_f32_x(pg128_all,
                                svmla_f32_x(pg128_all,
                                    sumf1,
                                    svcvt_f32_x(pg128_all,
                                        svadd_s32_x(pg128_all, acc_sumif1, acc_sumif2)),
                                    svsuper_block_scales),
                                svdmins,
                                svcvt_f32_s32_x(pg128_all, svsumfs_tmp));
                    }  //end of for nb
                } // end of case 128
                break;
            case 256:
            case 512:
                {
                    const svbool_t pg32_4 = svptrue_pat_b32(SV_VL4);
                    const svbool_t pg8_16 = svptrue_pat_b8(SV_VL16);
                    const svbool_t pg256_all = svptrue_pat_b8(SV_ALL);
                    for (int i = 0; i < nb; ++i) {
                        const uint8_t * GGML_RESTRICT q4_0 = vx0[i].qs;
                        const int8_t  * GGML_RESTRICT q8_0 = vy0[i].qs;
                        const uint8_t * GGML_RESTRICT q4_1 = vx1[i].qs;
                        const int8_t  * GGML_RESTRICT q8_1 = vy1[i].qs;
                        svint32_t svscales, sumi1, sumi2;
                        svint32_t acc_sumif1 = svdup_n_s32(0);
                        svint32_t acc_sumif2 = svdup_n_s32(0);
                        svint8_t l0, l1, l2, l3, r0, r1, r2, r3;
                        svfloat32_t vx_d = svzip1_f32(svdup_n_f32(GGML_FP16_TO_FP32(vx0[i].d)), svdup_n_f32(GGML_FP16_TO_FP32(vx1[i].d)));
                        svfloat64_t vy_d_tmp = svreinterpret_f64_f32(svuzp1_f32(svdup_n_f32(vy0[i].d), svdup_n_f32(vy1[i].d)));
                        svfloat32_t vy_d = svreinterpret_f32_f64(svuzp1_f64(vy_d_tmp, vy_d_tmp));
                        svfloat32_t svsuper_block_scales = svmul_f32_z(pg32_4, vy_d, vx_d);
                        svfloat32_t vx_dmins = svzip1_f32(svdup_n_f32(GGML_FP16_TO_FP32(vx0[i].dmin)), svdup_n_f32(GGML_FP16_TO_FP32(vx1[i].dmin)));
                        svfloat64_t vy_dmins_tmp = svreinterpret_f64_f32(svuzp1_f32(svdup_n_f32(vy0[i].d), svdup_n_f32(vy1[i].d)));
                        svfloat32_t vy_dmins = svreinterpret_f32_f64(svuzp1_f64(vy_dmins_tmp, vy_dmins_tmp));
                        svfloat32_t svdmins = svmul_n_f32_x(pg32_4, svmul_f32_x(pg32_4, vx_dmins, vy_dmins), -1);
                        svint16_t rc1 = svuzp1_s16(svld1_s16(pg256_all, vy0[i].bsums), svld1_s16(pg256_all, vy1[i].bsums));
                        svint16_t rc2 = svuzp2_s16(svld1_s16(pg256_all, vy0[i].bsums), svld1_s16(pg256_all, vy1[i].bsums));
                        svint16_t svq8sums = svadd_s16_x(pg256_all, rc1, rc2);
                        svuint32_t decoded_scales0 = ggml_decode_q4scales_and_mins_for_mmla((const uint32_t *)vx0[i].scales);
                        svuint32_t decoded_scales1 = ggml_decode_q4scales_and_mins_for_mmla((const uint32_t *)vx1[i].scales);
                        svuint32x2_t decoded_scales = svcreate2_u32(decoded_scales0, decoded_scales1);
                        svst2_u32(pg8_16, new_utmp.u32, decoded_scales);
                        svint16_t new_svq8sums_0 = svreinterpret_s16_u64(svtrn1_u64(svreinterpret_u64_s16(svq8sums), svreinterpret_u64_s16(svq8sums)));
                        svint16_t new_svq8sums_1 = svreinterpret_s16_u64(svtrn2_u64(svreinterpret_u64_s16(svq8sums), svreinterpret_u64_s16(svq8sums)));
                        svuint64_t new_mins_0 = svdup_u64(new_utmp.u64[2]);
                        svuint64_t new_mins_1 = svdup_u64(new_utmp.u64[3]);
                        svint16_t new_svmins8_0 = svreinterpret_s16_u16(svunpklo_u16(svreinterpret_u8_u64(new_mins_0)));
                        svint16_t new_svmins8_1 = svreinterpret_s16_u16(svunpklo_u16(svreinterpret_u8_u64(new_mins_1)));
                        svint64_t dot_prod_0 = svdot_s64(svdup_s64(0), new_svmins8_0, new_svq8sums_0);
                        svint64_t dot_prod_1 = svdot_s64(dot_prod_0, new_svmins8_1, new_svq8sums_1);
                        svfloat32_t converted_dot_prod_1 = svcvt_f32_s64_x(pg256_all, dot_prod_1);
                        svfloat32_t svsumfs_tmp = svuzp1_f32(converted_dot_prod_1, converted_dot_prod_1);

#pragma GCC unroll 1
                        for (int j = 0; j < QK_K/64; ++j) {
                            svuint8_t q4bytes_0 = svand_n_u8_x(pg256_all, svld1_u8(pg256_all, q4_0), 0xf);
                            svuint8_t q4bytes_1 = svand_n_u8_x(pg256_all, svld1_u8(pg256_all, q4_1), 0xf);
                            svuint8_t q4bytes_2 = svlsr_n_u8_x(pg256_all, svld1_u8(pg256_all, q4_0), 4);
                            svuint8_t q4bytes_3 = svlsr_n_u8_x(pg256_all, svld1_u8(pg256_all, q4_1), 4);
                            l0 = svreinterpret_s8_u64(svzip1_u64(svreinterpret_u64_u8(q4bytes_0), svreinterpret_u64_u8(q4bytes_1)));
                            l1 = svreinterpret_s8_u64(svzip2_u64(svreinterpret_u64_u8(q4bytes_0), svreinterpret_u64_u8(q4bytes_1)));
                            l2 = svreinterpret_s8_u64(svzip1_u64(svreinterpret_u64_u8(q4bytes_2), svreinterpret_u64_u8(q4bytes_3)));
                            l3 = svreinterpret_s8_u64(svzip2_u64(svreinterpret_u64_u8(q4bytes_2), svreinterpret_u64_u8(q4bytes_3)));
                            svint8_t q8bytes_0 = svld1_s8(pg256_all, q8_0);
                            svint8_t q8bytes_1 = svld1_s8(pg256_all, q8_1);
                            svint8_t q8bytes_2 = svld1_s8(pg256_all, q8_0+32);
                            svint8_t q8bytes_3 = svld1_s8(pg256_all, q8_1+32);
                            r0 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q8bytes_0), svreinterpret_s64_s8(q8bytes_1)));
                            r1 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q8bytes_0), svreinterpret_s64_s8(q8bytes_1)));
                            r2 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q8bytes_2), svreinterpret_s64_s8(q8bytes_3)));
                            r3 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q8bytes_2), svreinterpret_s64_s8(q8bytes_3)));
                            sumi1 = svmmla(svmmla(svdup_n_s32(0), r0, l0), r1, l1);
                            svscales = svreinterpret_s32_u32(svlsr_n_u32_x(pg256_all, svlsl_n_u32_x(pg256_all, svreinterpret_u32_u64(svdup_n_u64(new_utmp.u64[j/2])), 8*(4-2*(j%2)-1)), 24));
                            acc_sumif1 = svmla_s32_x(pg256_all, acc_sumif1, svscales, sumi1);
                            sumi2 = svmmla(svmmla(svdup_n_s32(0), r2, l2), r3, l3);
                            svscales = svreinterpret_s32_u32(svlsr_n_u32_x(pg256_all, svlsl_n_u32_x(pg256_all, svreinterpret_u32_u64(svdup_n_u64(new_utmp.u64[j/2])), 8*(4-2*(j%2)-2)), 24));
                            acc_sumif2 = svmla_s32_x(pg256_all, acc_sumif2, svscales, sumi2);
                            q4_0 += 32; q4_1 += 32; q8_0 += 64; q8_1 += 64;
                        }
                        svint32_t acc_sumif = svadd_s32_x(pg256_all, acc_sumif1, acc_sumif2);
                        svint32_t swap_acc_sumif = svext_s32(acc_sumif, acc_sumif, 4);
                        acc_sumif = svadd_s32_x(pg32_4, acc_sumif, swap_acc_sumif);
                        sumf1 = svmla_f32_x(pg32_4,
                                svmla_f32_x(pg32_4,
                                    sumf1,
                                    svcvt_f32_x(pg32_4, acc_sumif),
                                    svsuper_block_scales),
                                svdmins,
                                svsumfs_tmp);
                    } // end of for nb
                } // end of case 256-512
                break;
            default:
                assert(false && "Unsupported vector length");
                break;
        }

        svst1_f32(pg32_2, s, sumf1);
        svst1_f32(pg32_2, s + bs, svreinterpret_f32_u8(svext_u8(svreinterpret_u8_f32(sumf1), svdup_n_u8(0), 8)));

        return;
    }
#elif defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_q4_K * GGML_RESTRICT x0 = x;
        const block_q4_K * GGML_RESTRICT x1 = (const block_q4_K *) ((const uint8_t *)vx + bx);
        const block_q8_K * GGML_RESTRICT y0 = y;
        const block_q8_K * GGML_RESTRICT y1 = (const block_q8_K *) ((const uint8_t *)vy + by);

        const uint8x16_t m4b   = vdupq_n_u8(0x0f);
        const int32x4_t  vzero = vdupq_n_s32(0);

        float32x4_t vfsum = vdupq_n_f32(0.0f);

        for (int i = 0; i < nb; ++i, ++x0, ++x1, ++y0, ++y1) {
            const uint8_t * GGML_RESTRICT qx0 = x0->qs;
            const uint8_t * GGML_RESTRICT qx1 = x1->qs;
            const  int8_t * GGML_RESTRICT qy0 = y0->qs;
            const  int8_t * GGML_RESTRICT qy1 = y1->qs;

            int32x4_t sc0_v[2], sc1_v[2];
            int16x8_t x0_mins, x1_mins;
            {
                uint32_t sm[3];
                memcpy(sm, x0->scales, 12);
                const uint32_t mins_0_3 = sm[1] & kmask1;
                const uint32_t mins_4_7 = ((sm[2] >> 4) & kmask2) | (((sm[1] >> 6) & kmask3) << 4);
                const uint32x2_t mv = vcreate_u32((uint64_t) mins_0_3 | ((uint64_t) mins_4_7 << 32));
                x0_mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mv)));
                const uint32_t sc_0_3 = sm[0] & kmask1;
                const uint32_t sc_4_7 = (sm[2] & kmask2) | (((sm[0] >> 6) & kmask3) << 4);
                const uint16x8_t sc16 = vmovl_u8(vreinterpret_u8_u32(vcreate_u32((uint64_t) sc_0_3 | ((uint64_t) sc_4_7 << 32))));
                sc0_v[0] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc16)));
                sc0_v[1] = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sc16)));
            }
            {
                uint32_t sm[3];
                memcpy(sm, x1->scales, 12);
                const uint32_t mins_0_3 = sm[1] & kmask1;
                const uint32_t mins_4_7 = ((sm[2] >> 4) & kmask2) | (((sm[1] >> 6) & kmask3) << 4);
                const uint32x2_t mv = vcreate_u32((uint64_t) mins_0_3 | ((uint64_t) mins_4_7 << 32));
                x1_mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mv)));
                const uint32_t sc_0_3 = sm[0] & kmask1;
                const uint32_t sc_4_7 = (sm[2] & kmask2) | (((sm[0] >> 6) & kmask3) << 4);
                const uint16x8_t sc16 = vmovl_u8(vreinterpret_u8_u32(vcreate_u32((uint64_t) sc_0_3 | ((uint64_t) sc_4_7 << 32))));
                sc1_v[0] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc16)));
                sc1_v[1] = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sc16)));
            }

            int32x4_t visum0 = vzero;
            int32x4_t visum1 = vzero;

            for (int j = 0; j < QK_K / 64; ++j, qx0 += 32, qx1 += 32, qy0 += 64, qy1 += 64) {
                const int8x16x4_t vy0 = vld1q_s8_x4(qy0);
                const int8x16x4_t vy1 = vld1q_s8_x4(qy1);

                const uint8x16x2_t vv0 = vld1q_u8_x2(qx0);
                const uint8x16x2_t vv1 = vld1q_u8_x2(qx1);

                // Pre-zip q4 bytes before nibble unpack (halves x-side zips)
                const uint8x16_t p0 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(vv0.val[0]), vreinterpretq_u64_u8(vv1.val[0])));
                const uint8x16_t p1 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(vv0.val[0]), vreinterpretq_u64_u8(vv1.val[0])));
                const uint8x16_t p2 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(vv0.val[1]), vreinterpretq_u64_u8(vv1.val[1])));
                const uint8x16_t p3 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(vv0.val[1]), vreinterpretq_u64_u8(vv1.val[1])));

                const int32x4_t s0p = (j & 1) ? vzip2q_s32(sc0_v[j >> 1], sc0_v[j >> 1]) : vzip1q_s32(sc0_v[j >> 1], sc0_v[j >> 1]);
                const int32x4_t s1p = (j & 1) ? vzip2q_s32(sc1_v[j >> 1], sc1_v[j >> 1]) : vzip1q_s32(sc1_v[j >> 1], sc1_v[j >> 1]);
                const int32x4_t bsc0 = vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(s0p), vreinterpretq_s64_s32(s1p)));
                const int32x4_t bsc1 = vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(s0p), vreinterpretq_s64_s32(s1p)));

                {
                    int32x4_t vr_a = vmmlaq_s32(vzero, vreinterpretq_s8_u8(vandq_u8(p0, m4b)),
                                                vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(vy0.val[0]), vreinterpretq_s64_s8(vy1.val[0]))));
                    int32x4_t vr_b = vmmlaq_s32(vzero, vreinterpretq_s8_u8(vandq_u8(p2, m4b)),
                                                vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(vy0.val[1]), vreinterpretq_s64_s8(vy1.val[1]))));
                    vr_a = vmmlaq_s32(vr_a, vreinterpretq_s8_u8(vandq_u8(p1, m4b)),
                                      vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(vy0.val[0]), vreinterpretq_s64_s8(vy1.val[0]))));
                    vr_b = vmmlaq_s32(vr_b, vreinterpretq_s8_u8(vandq_u8(p3, m4b)),
                                      vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(vy0.val[1]), vreinterpretq_s64_s8(vy1.val[1]))));
                    visum0 = vmlaq_s32(visum0, vaddq_s32(vr_a, vr_b), bsc0);
                }
                {
                    int32x4_t vr_a = vmmlaq_s32(vzero, vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)),
                                                vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(vy0.val[2]), vreinterpretq_s64_s8(vy1.val[2]))));
                    int32x4_t vr_b = vmmlaq_s32(vzero, vreinterpretq_s8_u8(vshrq_n_u8(p2, 4)),
                                                vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(vy0.val[3]), vreinterpretq_s64_s8(vy1.val[3]))));
                    vr_a = vmmlaq_s32(vr_a, vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)),
                                      vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(vy0.val[2]), vreinterpretq_s64_s8(vy1.val[2]))));
                    vr_b = vmmlaq_s32(vr_b, vreinterpretq_s8_u8(vshrq_n_u8(p3, 4)),
                                      vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(vy0.val[3]), vreinterpretq_s64_s8(vy1.val[3]))));
                    visum1 = vmlaq_s32(visum1, vaddq_s32(vr_a, vr_b), bsc1);
                }
            }

            {
                const int16x8_t y0_sums = vpaddq_s16(vld1q_s16(y0->bsums), vld1q_s16(y0->bsums + 8));
                const int16x8_t y1_sums = vpaddq_s16(vld1q_s16(y1->bsums), vld1q_s16(y1->bsums + 8));
                const int32x4_t b00 = vmlal_s16(vmull_s16(vget_low_s16(y0_sums), vget_low_s16(x0_mins)), vget_high_s16(y0_sums), vget_high_s16(x0_mins));
                const int32x4_t b01 = vmlal_s16(vmull_s16(vget_low_s16(y1_sums), vget_low_s16(x0_mins)), vget_high_s16(y1_sums), vget_high_s16(x0_mins));
                const int32x4_t b10 = vmlal_s16(vmull_s16(vget_low_s16(y0_sums), vget_low_s16(x1_mins)), vget_high_s16(y0_sums), vget_high_s16(x1_mins));
                const int32x4_t b11 = vmlal_s16(vmull_s16(vget_low_s16(y1_sums), vget_low_s16(x1_mins)), vget_high_s16(y1_sums), vget_high_s16(x1_mins));
                const int32x4_t vbias = vpaddq_s32(vpaddq_s32(b00, b01), vpaddq_s32(b10, b11));

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                uint16x4_t hx = vdup_n_u16(x0->d);
                hx = vset_lane_u16(x1->d, hx, 1);
                hx = vset_lane_u16(x0->dmin, hx, 2);
                hx = vset_lane_u16(x1->dmin, hx, 3);
                const float32x4_t fx = vcvt_f32_f16(vreinterpret_f16_u16(hx));
                const float32x2_t yp = vset_lane_f32(y1->d, vdup_n_f32(y0->d), 1);
                const float32x4_t vy_d = vcombine_f32(yp, yp);
                const float32x4_t superblock_scale = vmulq_f32(vzip1q_f32(fx, fx), vy_d);
                const float32x4_t dmins            = vmulq_f32(vzip2q_f32(fx, fx), vy_d);
#else
                const float32x4_t dmins = vld1q_f32(((const float[4]) {
                    GGML_CPU_FP16_TO_FP32(x0->dmin) * y0->d,
                    GGML_CPU_FP16_TO_FP32(x0->dmin) * y1->d,
                    GGML_CPU_FP16_TO_FP32(x1->dmin) * y0->d,
                    GGML_CPU_FP16_TO_FP32(x1->dmin) * y1->d,
                }));
                const float32x4_t superblock_scale = vld1q_f32(((const float[4]) {
                    GGML_CPU_FP16_TO_FP32(x0->d) * y0->d,
                    GGML_CPU_FP16_TO_FP32(x0->d) * y1->d,
                    GGML_CPU_FP16_TO_FP32(x1->d) * y0->d,
                    GGML_CPU_FP16_TO_FP32(x1->d) * y1->d,
                }));
#endif
                vfsum = vfmaq_f32(vfsum, vcvtq_f32_s32(vaddq_s32(visum0, visum1)), superblock_scale);
                vfsum = vfmsq_f32(vfsum, vcvtq_f32_s32(vbias), dmins);
            }
        }

        // vfsum = ABCD -> ACBD
        // AC -> s, BD -> (s+bs)
        vfsum = vzip1q_f32(vfsum, vextq_f32(vfsum, vfsum, 2));
        vst1_f32(s,      vget_low_f32 (vfsum));
        vst1_f32(s + bs, vget_high_f32(vfsum));

        return;
    }
#endif

#ifdef __ARM_FEATURE_SVE
    float sumf = 0;
    for (int i = 0; i < nb; ++i) {

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        const int16x8_t q8sums = vpaddq_s16(vld1q_s16(y[i].bsums), vld1q_s16(y[i].bsums + 8));

        memcpy(utmp, x[i].scales, K_SCALE_SIZE);

        uint32x2_t mins8 = { 0 };
        mins8 = vset_lane_u32(utmp[1] & kmask1, mins8, 0);
        mins8 = vset_lane_u32(((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4), mins8, 1);

        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[0] &= kmask1;

        const int16x8_t mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins8)));
        const int32x4_t prod = vaddq_s32(vmull_s16(vget_low_s16 (q8sums), vget_low_s16 (mins)),
                                         vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)));
        sumf -= dmin * vaddvq_s32(prod);

        const uint8_t * scales = (const uint8_t *)utmp;

        const uint8_t * GGML_RESTRICT q4 = x[i].qs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        const svuint8_t m4b = svdup_n_u8(0xf);
        const svint32_t mzero = svdup_n_s32(0);
        svint32_t sumi1 = svdup_n_s32(0);
        svint32_t sumi1_1 = svdup_n_s32(0);
        svint32_t sumi1_2 = svdup_n_s32(0);
        svint32_t sumi2 = svdup_n_s32(0);
        svint32_t sumi2_1 = svdup_n_s32(0);
        svint32_t sumi2_2 = svdup_n_s32(0);
        switch (vector_length) {
            case 128:
                {
                    for (int j = 0; j < QK_K/64; ++j) {
                        svint8_t q4bytes = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svld1_u8(svptrue_b8(), q4), m4b));
                        svint8_t q8bytes = svld1_s8(svptrue_b8(), q8); q8 += 16;
                        sumi1_1 = svmla_n_s32_x(svptrue_b32(), sumi1_1, svdot_s32(mzero, q4bytes, q8bytes), scales[2*j+0]);
                        q4bytes = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svld1_u8(svptrue_b8(), q4+16), m4b));
                        q8bytes = svld1_s8(svptrue_b8(), q8); q8 += 16;
                        sumi1_2 = svmla_n_s32_x(svptrue_b32(), sumi1_2, svdot_s32(mzero, q4bytes, q8bytes), scales[2*j+0]);

                        q4bytes = svreinterpret_s8_u8(svlsr_n_u8_x(svptrue_b8(), svld1_u8(svptrue_b8(), q4), 4));
                        q8bytes = svld1_s8(svptrue_b8(), q8); q8 += 16;
                        sumi2_1 = svmla_n_s32_x(svptrue_b32(), sumi2_1, svdot_s32(mzero, q4bytes, q8bytes), scales[2*j+1]);
                        q4bytes = svreinterpret_s8_u8(svlsr_n_u8_x(svptrue_b8(), svld1_u8(svptrue_b8(), q4+16), 4));
                        q8bytes = svld1_s8(svptrue_b8(), q8); q8 += 16;
                        sumi2_2 = svmla_n_s32_x(svptrue_b32(), sumi2_2, svdot_s32(mzero, q4bytes, q8bytes), scales[2*j+1]);
                        q4 += 32;
                    }
                    sumi1 = svadd_s32_x(svptrue_b32(), sumi1_1, sumi1_2);
                    sumi2 = svadd_s32_x(svptrue_b32(), sumi2_1, sumi2_2);
                    sumf += d * (svaddv_s32(svptrue_b32(), svadd_s32_x(svptrue_b32(), sumi1, sumi2)));
                } break;
            case 256:
            case 512:
                {
                    for (int j = 0; j < QK_K/64; ++j) {
                        const svuint8_t q4bits  = svld1_u8(svptrue_pat_b8(SV_VL32), q4); q4 += 32;
                        svint8_t q4bytes = svreinterpret_s8_u8(svand_u8_x(svptrue_pat_b8(SV_VL32), q4bits, m4b));
                        svint8_t q8bytes = svld1_s8(svptrue_pat_b8(SV_VL32), q8); q8 += 32;
                        sumi1 = svmla_n_s32_x(svptrue_pat_b32(SV_VL8), sumi1, svdot_s32(mzero, q4bytes, q8bytes), scales[2*j+0]);

                        q4bytes = svreinterpret_s8_u8(svlsr_n_u8_x(svptrue_pat_b8(SV_VL32), q4bits, 4));
                        q8bytes = svld1_s8(svptrue_pat_b8(SV_VL32), q8); q8 += 32;
                        sumi2 = svmla_n_s32_x(svptrue_pat_b32(SV_VL8), sumi2, svdot_s32(mzero, q4bytes, q8bytes), scales[2*j+1]);
                    }
                    sumf += d * (svaddv_s32(svptrue_pat_b32(SV_VL8), svadd_s32_x(svptrue_pat_b32(SV_VL8), sumi1, sumi2)));
                } break;
            default:
                assert(false && "Unsupported vector length");
                break;
        }
    }
    *s = sumf;
#elif defined __ARM_NEON
    const uint8x16_t m4b = vdupq_n_u8(0xf);
    const int32x4_t mzero = vdupq_n_s32(0);

    ggml_int8x16x2_t q4bytes;
    ggml_int8x16x2_t q8bytes;

    float sumf = 0;

    for (int i = 0; i < nb; ++i) {

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        const int16x8_t q8sums = vpaddq_s16(vld1q_s16(y[i].bsums), vld1q_s16(y[i].bsums + 8));

        memcpy(utmp, x[i].scales, 12);

        uint32x2_t mins8 = { 0 };
        mins8 = vset_lane_u32(utmp[1] & kmask1, mins8, 0);
        mins8 = vset_lane_u32(((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4), mins8, 1);

        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[0] &= kmask1;

        const int16x8_t mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins8)));
        const int32x4_t prod = vaddq_s32(vmull_s16(vget_low_s16 (q8sums), vget_low_s16 (mins)),
                                         vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)));
        sumf -= dmin * vaddvq_s32(prod);

        const uint8_t * scales = (const uint8_t *)utmp;

        const uint8_t * GGML_RESTRICT q4 = x[i].qs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        int32_t sumi1 = 0;
        int32_t sumi2 = 0;

        for (int j = 0; j < QK_K/64; ++j) {
            const ggml_uint8x16x2_t q4bits = ggml_vld1q_u8_x2(q4); q4 += 32;

            q8bytes = ggml_vld1q_s8_x2(q8); q8 += 32;
            q4bytes.val[0] = vreinterpretq_s8_u8(vandq_u8  (q4bits.val[0], m4b));
            q4bytes.val[1] = vreinterpretq_s8_u8(vandq_u8  (q4bits.val[1], m4b));

            const int32x4_t p1 = ggml_vdotq_s32(ggml_vdotq_s32(mzero, q4bytes.val[0], q8bytes.val[0]), q4bytes.val[1], q8bytes.val[1]);
            sumi1 += vaddvq_s32(p1) * scales[2*j+0];

            q8bytes = ggml_vld1q_s8_x2(q8); q8 += 32;
            q4bytes.val[0] = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.val[0], 4));
            q4bytes.val[1] = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.val[1], 4));

            const int32x4_t p2 = ggml_vdotq_s32(ggml_vdotq_s32(mzero, q4bytes.val[0], q8bytes.val[0]), q4bytes.val[1], q8bytes.val[1]);

            sumi2 += vaddvq_s32(p2) * scales[2*j+1];
        }

        sumf += d * (sumi1 + sumi2);

    }

    *s = sumf;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    UNUSED(kmask1);
    UNUSED(kmask2);
    UNUSED(kmask3);
    UNUSED(utmp);
    ggml_vec_dot_q4_K_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_q5_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy,  size_t by, int nrc) {
    assert(n % QK_K == 0);
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_q5_K * GGML_RESTRICT vx0 = vx;
        const block_q5_K * GGML_RESTRICT vx1 = (const block_q5_K *) ((const uint8_t *) vx + bx);
        const block_q8_K * GGML_RESTRICT vy0 = vy;
        const block_q8_K * GGML_RESTRICT vy1 = (const block_q8_K *) ((const uint8_t *) vy + by);

        const uint8x16_t m4b   = vdupq_n_u8(0x0f);
        const uint8x16_t mone  = vdupq_n_u8(1);
        const uint8x16_t mtwo  = vdupq_n_u8(2);
        const int32x4_t  vzero = vdupq_n_s32(0);
        float32x4_t vfsum = vdupq_n_f32(0.0f);

        for (int i = 0; i < nb; ++i) {
            const block_q5_K * GGML_RESTRICT x0 = &vx0[i];
            const block_q5_K * GGML_RESTRICT x1 = &vx1[i];
            const block_q8_K * GGML_RESTRICT y0 = &vy0[i];
            const block_q8_K * GGML_RESTRICT y1 = &vy1[i];

            int32x4_t sc0_v[2], sc1_v[2];
            int16x8_t x0_mins, x1_mins;
            {
                uint32_t sm[3];
                memcpy(sm, x0->scales, 12);
                const uint32_t m03 = sm[1] & kmask1;
                const uint32_t m47 = ((sm[2] >> 4) & kmask2) | (((sm[1] >> 6) & kmask3) << 4);
                const uint32x2_t mv = vcreate_u32((uint64_t) m03 | ((uint64_t) m47 << 32));
                x0_mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mv)));
                const uint32_t s03 = sm[0] & kmask1;
                const uint32_t s47 = (sm[2] & kmask2) | (((sm[0] >> 6) & kmask3) << 4);
                const uint16x8_t sc16 = vmovl_u8(vreinterpret_u8_u32(vcreate_u32((uint64_t) s03 | ((uint64_t) s47 << 32))));
                sc0_v[0] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc16)));
                sc0_v[1] = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sc16)));
            }
            {
                uint32_t sm[3];
                memcpy(sm, x1->scales, 12);
                const uint32_t m03 = sm[1] & kmask1;
                const uint32_t m47 = ((sm[2] >> 4) & kmask2) | (((sm[1] >> 6) & kmask3) << 4);
                const uint32x2_t mv = vcreate_u32((uint64_t) m03 | ((uint64_t) m47 << 32));
                x1_mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mv)));
                const uint32_t s03 = sm[0] & kmask1;
                const uint32_t s47 = (sm[2] & kmask2) | (((sm[0] >> 6) & kmask3) << 4);
                const uint16x8_t sc16 = vmovl_u8(vreinterpret_u8_u32(vcreate_u32((uint64_t) s03 | ((uint64_t) s47 << 32))));
                sc1_v[0] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc16)));
                sc1_v[1] = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sc16)));
            }

            const uint8_t * GGML_RESTRICT qx0 = x0->qs;
            const uint8_t * GGML_RESTRICT qx1 = x1->qs;
            const int8_t  * GGML_RESTRICT qy0 = y0->qs;
            const int8_t  * GGML_RESTRICT qy1 = y1->qs;

            const ggml_uint8x16x2_t qh0 = ggml_vld1q_u8_x2(x0->qh);
            const ggml_uint8x16x2_t qh1 = ggml_vld1q_u8_x2(x1->qh);
            // Pre-zip high bits once per superblock (halves high-bit unpack and x-side zips)
            uint8x16_t qhp0 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(qh0.val[0]), vreinterpretq_u64_u8(qh1.val[0])));
            uint8x16_t qhp1 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(qh0.val[0]), vreinterpretq_u64_u8(qh1.val[0])));
            uint8x16_t qhp2 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(qh0.val[1]), vreinterpretq_u64_u8(qh1.val[1])));
            uint8x16_t qhp3 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(qh0.val[1]), vreinterpretq_u64_u8(qh1.val[1])));

            int32x4_t visum0 = vzero;
            int32x4_t visum1 = vzero;

            for (int j = 0; j < QK_K / 64; ++j, qx0 += 32, qx1 += 32, qy0 += 64, qy1 += 64) {
                const ggml_int8x16x4_t vy0_4 = ggml_vld1q_s8_x4(qy0);
                const ggml_int8x16x4_t vy1_4 = ggml_vld1q_s8_x4(qy1);

                const ggml_uint8x16x2_t vv0 = ggml_vld1q_u8_x2(qx0);
                const ggml_uint8x16x2_t vv1 = ggml_vld1q_u8_x2(qx1);

                const uint8x16_t p0 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(vv0.val[0]), vreinterpretq_u64_u8(vv1.val[0])));
                const uint8x16_t p1 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(vv0.val[0]), vreinterpretq_u64_u8(vv1.val[0])));
                const uint8x16_t p2 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(vv0.val[1]), vreinterpretq_u64_u8(vv1.val[1])));
                const uint8x16_t p3 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(vv0.val[1]), vreinterpretq_u64_u8(vv1.val[1])));

                const int32x4_t s0p = (j & 1) ? vzip2q_s32(sc0_v[j >> 1], sc0_v[j >> 1]) : vzip1q_s32(sc0_v[j >> 1], sc0_v[j >> 1]);
                const int32x4_t s1p = (j & 1) ? vzip2q_s32(sc1_v[j >> 1], sc1_v[j >> 1]) : vzip1q_s32(sc1_v[j >> 1], sc1_v[j >> 1]);
                const int32x4_t bsc0 = vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(s0p), vreinterpretq_s64_s32(s1p)));
                const int32x4_t bsc1 = vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(s0p), vreinterpretq_s64_s32(s1p)));

                {
                    const int8x16_t l0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(p0, m4b), vshlq_n_u8(vandq_u8(mone, qhp0), 4)));
                    const int8x16_t l1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(p1, m4b), vshlq_n_u8(vandq_u8(mone, qhp1), 4)));
                    const int8x16_t l2 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(p2, m4b), vshlq_n_u8(vandq_u8(mone, qhp2), 4)));
                    const int8x16_t l3 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(p3, m4b), vshlq_n_u8(vandq_u8(mone, qhp3), 4)));
                    int32x4_t vr_a = vmmlaq_s32(vzero, l0, vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(vy0_4.val[0]), vreinterpretq_s64_s8(vy1_4.val[0]))));
                    int32x4_t vr_b = vmmlaq_s32(vzero, l2, vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(vy0_4.val[1]), vreinterpretq_s64_s8(vy1_4.val[1]))));
                    vr_a = vmmlaq_s32(vr_a, l1, vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(vy0_4.val[0]), vreinterpretq_s64_s8(vy1_4.val[0]))));
                    vr_b = vmmlaq_s32(vr_b, l3, vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(vy0_4.val[1]), vreinterpretq_s64_s8(vy1_4.val[1]))));
                    visum0 = vmlaq_s32(visum0, vaddq_s32(vr_a, vr_b), bsc0);
                }
                {
                    const int8x16_t l0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(p0, 4), vshlq_n_u8(vandq_u8(mtwo, qhp0), 3)));
                    const int8x16_t l1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(p1, 4), vshlq_n_u8(vandq_u8(mtwo, qhp1), 3)));
                    const int8x16_t l2 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(p2, 4), vshlq_n_u8(vandq_u8(mtwo, qhp2), 3)));
                    const int8x16_t l3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(p3, 4), vshlq_n_u8(vandq_u8(mtwo, qhp3), 3)));
                    int32x4_t vr_a = vmmlaq_s32(vzero, l0, vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(vy0_4.val[2]), vreinterpretq_s64_s8(vy1_4.val[2]))));
                    int32x4_t vr_b = vmmlaq_s32(vzero, l2, vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(vy0_4.val[3]), vreinterpretq_s64_s8(vy1_4.val[3]))));
                    vr_a = vmmlaq_s32(vr_a, l1, vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(vy0_4.val[2]), vreinterpretq_s64_s8(vy1_4.val[2]))));
                    vr_b = vmmlaq_s32(vr_b, l3, vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(vy0_4.val[3]), vreinterpretq_s64_s8(vy1_4.val[3]))));
                    visum1 = vmlaq_s32(visum1, vaddq_s32(vr_a, vr_b), bsc1);
                }

                qhp0 = vshrq_n_u8(qhp0, 2);
                qhp1 = vshrq_n_u8(qhp1, 2);
                qhp2 = vshrq_n_u8(qhp2, 2);
                qhp3 = vshrq_n_u8(qhp3, 2);
            }

            {
                const int16x8_t y0_sums = vpaddq_s16(vld1q_s16(y0->bsums), vld1q_s16(y0->bsums + 8));
                const int16x8_t y1_sums = vpaddq_s16(vld1q_s16(y1->bsums), vld1q_s16(y1->bsums + 8));
                const int32x4_t b00 = vmlal_s16(vmull_s16(vget_low_s16(y0_sums), vget_low_s16(x0_mins)), vget_high_s16(y0_sums), vget_high_s16(x0_mins));
                const int32x4_t b01 = vmlal_s16(vmull_s16(vget_low_s16(y1_sums), vget_low_s16(x0_mins)), vget_high_s16(y1_sums), vget_high_s16(x0_mins));
                const int32x4_t b10 = vmlal_s16(vmull_s16(vget_low_s16(y0_sums), vget_low_s16(x1_mins)), vget_high_s16(y0_sums), vget_high_s16(x1_mins));
                const int32x4_t b11 = vmlal_s16(vmull_s16(vget_low_s16(y1_sums), vget_low_s16(x1_mins)), vget_high_s16(y1_sums), vget_high_s16(x1_mins));
                const int32x4_t vbias = vpaddq_s32(vpaddq_s32(b00, b01), vpaddq_s32(b10, b11));

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                uint16x4_t hx = vdup_n_u16(x0->d);
                hx = vset_lane_u16(x1->d, hx, 1);
                hx = vset_lane_u16(x0->dmin, hx, 2);
                hx = vset_lane_u16(x1->dmin, hx, 3);
                const float32x4_t fx = vcvt_f32_f16(vreinterpret_f16_u16(hx));
                const float32x2_t yp = vset_lane_f32(y1->d, vdup_n_f32(y0->d), 1);
                const float32x4_t vy_d = vcombine_f32(yp, yp);
                const float32x4_t sb_scale = vmulq_f32(vzip1q_f32(fx, fx), vy_d);
                const float32x4_t dmins    = vmulq_f32(vzip2q_f32(fx, fx), vy_d);
#else
                const float dx0  = GGML_CPU_FP16_TO_FP32(x0->d);
                const float dx1  = GGML_CPU_FP16_TO_FP32(x1->d);
                const float dm0  = GGML_CPU_FP16_TO_FP32(x0->dmin);
                const float dm1  = GGML_CPU_FP16_TO_FP32(x1->dmin);
                const float32x4_t sb_scale = vld1q_f32(((const float[4]) { dx0 * y0->d, dx0 * y1->d, dx1 * y0->d, dx1 * y1->d }));
                const float32x4_t dmins    = vld1q_f32(((const float[4]) { dm0 * y0->d, dm0 * y1->d, dm1 * y0->d, dm1 * y1->d }));
#endif
                vfsum = vfmaq_f32(vfsum, vcvtq_f32_s32(vaddq_s32(visum0, visum1)), sb_scale);
                vfsum = vfmsq_f32(vfsum, vcvtq_f32_s32(vbias), dmins);
            }
        }

        vfsum = vzip1q_f32(vfsum, vextq_f32(vfsum, vfsum, 2));
        vst1_f32(s,      vget_low_f32 (vfsum));
        vst1_f32(s + bs, vget_high_f32(vfsum));
        return;
    }
#endif


#ifdef __ARM_NEON
    const uint8x16_t m4b = vdupq_n_u8(0xf);
    const uint8x16_t mone = vdupq_n_u8(1);
    const uint8x16_t mtwo = vdupq_n_u8(2);
    const int32x4_t mzero = vdupq_n_s32(0);

    ggml_int8x16x4_t q5bytes;

    float sumf = 0;

    for (int i = 0; i < nb; ++i) {

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        const int16x8_t q8sums = vpaddq_s16(vld1q_s16(y[i].bsums), vld1q_s16(y[i].bsums + 8));

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const uint8x8_t mins8 = vld1_u8((const uint8_t*)utmp + 8);
        const int16x8_t mins = vreinterpretq_s16_u16(vmovl_u8(mins8));
        const int32x4_t prod = vaddq_s32(vmull_s16(vget_low_s16 (q8sums), vget_low_s16 (mins)),
                                         vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)));
        int32_t sumi_mins = vaddvq_s32(prod);

        const uint8_t * scales = (const uint8_t *)utmp;

        const uint8_t * GGML_RESTRICT q5 = x[i].qs;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        ggml_uint8x16x2_t qhbits = ggml_vld1q_u8_x2(qh);

        ggml_uint8x16x4_t q5h;

        int32_t sumi = 0;

        for (int j = 0; j < QK_K/64; ++j) {

            const ggml_uint8x16x2_t q5bits = ggml_vld1q_u8_x2(q5); q5 += 32;
            const ggml_int8x16x4_t q8bytes = ggml_vld1q_s8_x4(q8); q8 += 64;

            q5h.val[0] = vshlq_n_u8(vandq_u8(mone, qhbits.val[0]), 4);
            q5h.val[1] = vshlq_n_u8(vandq_u8(mone, qhbits.val[1]), 4);
            q5h.val[2] = vshlq_n_u8(vandq_u8(mtwo, qhbits.val[0]), 3);
            q5h.val[3] = vshlq_n_u8(vandq_u8(mtwo, qhbits.val[1]), 3);
            qhbits.val[0] = vshrq_n_u8(qhbits.val[0], 2);
            qhbits.val[1] = vshrq_n_u8(qhbits.val[1], 2);

            q5bytes.val[0] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q5bits.val[0], m4b), q5h.val[0]));
            q5bytes.val[1] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q5bits.val[1], m4b), q5h.val[1]));
            q5bytes.val[2] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q5bits.val[0], 4), q5h.val[2]));
            q5bytes.val[3] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q5bits.val[1], 4), q5h.val[3]));

            sumi += vaddvq_s32(ggml_vdotq_s32(ggml_vdotq_s32(mzero, q5bytes.val[0], q8bytes.val[0]), q5bytes.val[1], q8bytes.val[1])) * *scales++;
            sumi += vaddvq_s32(ggml_vdotq_s32(ggml_vdotq_s32(mzero, q5bytes.val[2], q8bytes.val[2]), q5bytes.val[3], q8bytes.val[3])) * *scales++;
        }

        sumf += d * sumi - dmin * sumi_mins;
    }

    *s = sumf;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    UNUSED(kmask1);
    UNUSED(kmask2);
    UNUSED(kmask3);
    UNUSED(utmp);
    ggml_vec_dot_q5_K_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_q6_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
#ifdef __ARM_FEATURE_MATMUL_INT8
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q6_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#ifdef __ARM_FEATURE_SVE
    const int vector_length = ggml_cpu_get_sve_cnt()*8;
#endif
#if defined(__ARM_FEATURE_SVE) && defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const svbool_t pg32_2 = svptrue_pat_b32(SV_VL2);

        svfloat32_t sum = svdup_n_f32(0);

        const block_q6_K * GGML_RESTRICT vx0 = vx;
        const block_q8_K * GGML_RESTRICT vy0 = vy;
        const block_q6_K * GGML_RESTRICT vx1 = (const block_q6_K *) ((const uint8_t*)vx + bx);
        const block_q8_K * GGML_RESTRICT vy1 = (const block_q8_K *) ((const uint8_t*)vy + by);

        switch (vector_length) {
            case 128:
                {
                    const svbool_t pg128_all = svptrue_pat_b8(SV_ALL);
                    for (int i = 0; i < nb; ++i) {
                        const uint8_t * GGML_RESTRICT ql0 = vx0[i].ql;
                        const uint8_t * GGML_RESTRICT qh0 = vx0[i].qh;
                        const uint8_t * GGML_RESTRICT ql1 = vx1[i].ql;
                        const uint8_t * GGML_RESTRICT qh1 = vx1[i].qh;
                        const int8_t  * GGML_RESTRICT q80 = vy0[i].qs;
                        const int8_t  * GGML_RESTRICT q81 = vy1[i].qs;

                        const int8_t * GGML_RESTRICT scale0 = vx0[i].scales;
                        const int8_t * GGML_RESTRICT scale1 = vx1[i].scales;

                        svfloat32_t vy_d = svuzp1_f32(svdup_n_f32(vy0[i].d), svdup_n_f32(vy1[i].d));
                        svfloat32_t vx_d = svzip1_f32(svdup_n_f32(GGML_FP16_TO_FP32(vx0[i].d)), svdup_n_f32(GGML_FP16_TO_FP32(vx1[i].d)));
                        svfloat32_t svsuper_block_scales = svmul_f32_x(pg128_all, vy_d, vx_d);
                        // process q8sum summation 128 bit route
                        const svint16_t q8sums_01 = svld1_s16(pg128_all, vy0[i].bsums);
                        const svint16_t q8sums_02 = svld1_s16(pg128_all, vy0[i].bsums + 8);
                        const svint16_t q8sums_11 = svld1_s16(pg128_all, vy1[i].bsums);
                        const svint16_t q8sums_12 = svld1_s16(pg128_all, vy1[i].bsums + 8);
                        const svint64x2_t q6scales_0_tmp = svld2_s64(pg128_all, (const int64_t *)scale0);
                        const svint16_t q6scales_01 = svunpklo_s16(svreinterpret_s8_s64(svget2_s64(q6scales_0_tmp, 0)));
                        const svint16_t q6scales_02 = svunpklo_s16(svreinterpret_s8_s64(svget2_s64(q6scales_0_tmp, 1)));
                        const svint64x2_t q6scales_1_tmp = svld2_s64(pg128_all, (const int64_t *)scale1);
                        const svint16_t q6scales_11 = svunpklo_s16(svreinterpret_s8_s64(svget2_s64(q6scales_1_tmp, 0)));
                        const svint16_t q6scales_12 = svunpklo_s16(svreinterpret_s8_s64(svget2_s64(q6scales_1_tmp, 1)));
                        const svint64_t prod = svdup_n_s64(0);

                        svint32_t isum_tmp1 = svreinterpret_s32_s64(svdot_s64(svdot_s64(prod, q8sums_01, q6scales_01), q8sums_02, q6scales_02));
                        svint32_t isum_tmp2 = svreinterpret_s32_s64(svdot_s64(svdot_s64(prod, q8sums_01, q6scales_11), q8sums_02, q6scales_12));
                        svint32_t isum_tmp3 = svtrn1_s32(isum_tmp1, isum_tmp2);
                        svint32_t isum_tmp4 = svreinterpret_s32_s64(svdot_s64(svdot_s64(prod, q8sums_11, q6scales_01), q8sums_12, q6scales_02));
                        svint32_t isum_tmp5 = svreinterpret_s32_s64(svdot_s64(svdot_s64(prod, q8sums_11, q6scales_11), q8sums_12, q6scales_12));
                        svint32_t isum_tmp6 = svtrn1_s32(isum_tmp4, isum_tmp5);
                        svint32_t isum_tmp7 = svreinterpret_s32_s64(svtrn2_s64(svreinterpret_s64_s32(isum_tmp3), svreinterpret_s64_s32(isum_tmp6)));
                        svint32_t isum_tmp8 = svreinterpret_s32_s64(svtrn1_s64(svreinterpret_s64_s32(isum_tmp3), svreinterpret_s64_s32(isum_tmp6)));
                        svint32_t svisum_mins = svadd_s32_x(pg128_all, isum_tmp7, isum_tmp8);

                        // process mmla
                        svint8_t  l0, l1, r0, r1;
                        svint32_t isum_tmp = svdup_n_s32(0);
                        for (int j = 0; j < QK_K/128; ++j) {
                            for (int k = 0; k < 8; ++k) {
                                svuint8_t qhbits_0 = svld1_u8(pg128_all, qh0+16*(k%2));
                                svuint8_t qhbits_1 = svld1_u8(pg128_all, qh1+16*(k%2));
                                svuint8_t q6bits_0 = svld1_u8(pg128_all, ql0+16*(k%4));
                                svuint8_t q6bits_1 = svld1_u8(pg128_all, ql1+16*(k%4));
                                const int ql_pos = (k/4)*4;
                                svuint8_t q6bytes_0_lo = (ql_pos < 4) ? svand_n_u8_x(pg128_all, q6bits_0, 0xf) : svlsr_n_u8_x(pg128_all, q6bits_0, 4);
                                svuint8_t q6bytes_1_lo = (ql_pos < 4) ? svand_n_u8_x(pg128_all, q6bits_1, 0xf) : svlsr_n_u8_x(pg128_all, q6bits_1, 4);
                                const int qh_pos = (k/2)*2;
                                svuint8_t q6bytes_0_hi = svand_n_u8_x(pg128_all, qhbits_0, 0x3 << qh_pos);
                                svuint8_t q6bytes_1_hi = svand_n_u8_x(pg128_all, qhbits_1, 0x3 << qh_pos);
                                svint8_t  q6bytes_0, q6bytes_1;
                                if (qh_pos <= 4) {
                                    q6bytes_0 = svreinterpret_s8_u8(svmla_n_u8_x(pg128_all, q6bytes_0_lo, q6bytes_0_hi, 1 << (4 - qh_pos)));
                                    q6bytes_1 = svreinterpret_s8_u8(svmla_n_u8_x(pg128_all, q6bytes_1_lo, q6bytes_1_hi, 1 << (4 - qh_pos)));
                                } else {
                                    q6bytes_0 = svreinterpret_s8_u8(svorr_u8_x(pg128_all, q6bytes_0_lo, svlsr_n_u8_x(pg128_all, q6bytes_0_hi, (qh_pos - 4))));
                                    q6bytes_1 = svreinterpret_s8_u8(svorr_u8_x(pg128_all, q6bytes_1_lo, svlsr_n_u8_x(pg128_all, q6bytes_1_hi, (qh_pos - 4))));
                                }
                                svint8_t  q8bytes_0 = svld1_s8(pg128_all, q80+16*(k%8));
                                svint8_t  q8bytes_1 = svld1_s8(pg128_all, q81+16*(k%8));
                                l0 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q6bytes_0), svreinterpret_s64_s8(q6bytes_1)));
                                l1 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q6bytes_0), svreinterpret_s64_s8(q6bytes_1)));
                                r0 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q8bytes_0), svreinterpret_s64_s8(q8bytes_1)));
                                r1 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q8bytes_0), svreinterpret_s64_s8(q8bytes_1)));
                                svint32_t svscale = svzip1_s32(svdup_n_s32(scale0[k]), svdup_n_s32(scale1[k]));
                                isum_tmp = svmla_s32_x(pg128_all, isum_tmp, svmmla_s32(svmmla_s32(svdup_n_s32(0), r0, l0), r1, l1), svscale);
                            }
                            qh0 += 32;  qh1 += 32;
                            ql0 += 64;  ql1 += 64;
                            q80 += 128; q81 += 128;
                            scale0 += 8; scale1 += 8;
                        }
                        sum = svmla_f32_x(pg128_all, sum,
                                svcvt_f32_x(pg128_all, svmla_s32_x(pg128_all, isum_tmp,
                                        svisum_mins, svdup_n_s32(-32))),
                                svsuper_block_scales);
                    }
                } // end of case 128
                break;
            case 256:
            case 512:
                {
                    const svbool_t pg256_all = svptrue_pat_b8(SV_ALL);
                    const svbool_t pg32_4 = svptrue_pat_b32(SV_VL4);
                    for (int i = 0; i < nb; ++i) {
                        const uint8_t * GGML_RESTRICT ql0 = vx0[i].ql;
                        const uint8_t * GGML_RESTRICT qh0 = vx0[i].qh;
                        const uint8_t * GGML_RESTRICT ql1 = vx1[i].ql;
                        const uint8_t * GGML_RESTRICT qh1 = vx1[i].qh;
                        const int8_t  * GGML_RESTRICT q80 = vy0[i].qs;
                        const int8_t  * GGML_RESTRICT q81 = vy1[i].qs;

                        const int8_t * GGML_RESTRICT scale0 = vx0[i].scales;
                        const int8_t * GGML_RESTRICT scale1 = vx1[i].scales;
                        svfloat32_t vx_d = svzip1_f32(svdup_n_f32(GGML_FP16_TO_FP32(vx0[i].d)), svdup_n_f32(GGML_FP16_TO_FP32(vx1[i].d)));
                        svfloat64_t vy_d_tmp = svreinterpret_f64_f32(svuzp1_f32(svdup_n_f32(vy0[i].d), svdup_n_f32(vy1[i].d)));
                        svfloat32_t vy_d = svreinterpret_f32_f64(svuzp1_f64(vy_d_tmp, vy_d_tmp));
                        svfloat32_t svsuper_block_scales = svmul_f32_x(pg32_4, vy_d, vx_d);
                        // process q8sum summation 256 bit route
                        const svint16_t q8sums_0 = svld1_s16(pg256_all, vy0[i].bsums);
                        const svint16_t q8sums_1 = svld1_s16(pg256_all, vy1[i].bsums);
                        const svint16_t q6scales_0 = svunpklo_s16(svld1_s8(pg256_all, scale0));
                        const svint16_t q6scales_1 = svunpklo_s16(svld1_s8(pg256_all, scale1));
                        const svint64_t prod = svdup_n_s64(0);
                        svint32_t isum_tmp1  = svreinterpret_s32_s64(svdot_s64(prod, q8sums_0, q6scales_0));
                        svint32_t isum_tmp2  = svreinterpret_s32_s64(svdot_s64(prod, q8sums_0, q6scales_1));
                        svint32_t isum_tmp3  = svreinterpret_s32_s64(svdot_s64(prod, q8sums_1, q6scales_0));
                        svint32_t isum_tmp4  = svreinterpret_s32_s64(svdot_s64(prod, q8sums_1, q6scales_1));
                        svint32_t isum_tmp5  = svtrn1_s32(isum_tmp1, isum_tmp2);
                        svint32_t isum_tmp6  = svtrn1_s32(isum_tmp3, isum_tmp4);
                        svint32_t isum_tmp7  = svreinterpret_s32_s64(svtrn2_s64(svreinterpret_s64_s32(isum_tmp5), svreinterpret_s64_s32(isum_tmp6)));
                        svint32_t isum_tmp8  = svreinterpret_s32_s64(svtrn1_s64(svreinterpret_s64_s32(isum_tmp5), svreinterpret_s64_s32(isum_tmp6)));
                        svint32_t isum_tmp9  = svadd_s32_x(pg256_all, isum_tmp7, isum_tmp8);
                        svint32_t isum_tmp10 = svreinterpret_s32_u8(svext_u8(svreinterpret_u8_s32(isum_tmp9), svreinterpret_u8_s32(isum_tmp9), 16));
                        svint32_t svisum_mins = svadd_s32_z(pg32_4, isum_tmp9, isum_tmp10);

                        // process mmla
                        svint8_t l0, l1, r0, r1;
                        svint32_t isum_tmp = svdup_n_s32(0);
                        for (int j = 0; j < QK_K/128; ++j) {
                            for (int k = 0; k < 8; k+=2) { // process 2 block
                                svuint8_t qhbits_0  = svld1_u8(pg256_all, qh0);
                                svuint8_t qhbits_1  = svld1_u8(pg256_all, qh1);
                                svuint8_t q6bits_0  = svld1_u8(pg256_all, ql0+32*((k%4)/2));
                                svuint8_t q6bits_1  = svld1_u8(pg256_all, ql1+32*((k%4)/2));
                                const int ql_pos = (k/4)*4;
                                svuint8_t q6bytes_0_lo = (ql_pos < 4) ? svand_n_u8_x(pg256_all, q6bits_0, 0xf) : svlsr_n_u8_x(pg256_all, q6bits_0, 4);
                                svuint8_t q6bytes_1_lo = (ql_pos < 4) ? svand_n_u8_x(pg256_all, q6bits_1, 0xf) : svlsr_n_u8_x(pg256_all, q6bits_1, 4);
                                const int qh_pos = (k/2)*2;
                                svuint8_t q6bytes_0_hi = svand_n_u8_x(pg256_all, qhbits_0, 0x3 << qh_pos);
                                svuint8_t q6bytes_1_hi = svand_n_u8_x(pg256_all, qhbits_1, 0x3 << qh_pos);
                                svint8_t  q6bytes_0, q6bytes_1;
                                if (qh_pos <= 4) {
                                    q6bytes_0 = svreinterpret_s8_u8(svmla_n_u8_x(pg256_all, q6bytes_0_lo, q6bytes_0_hi, 1 << (4 - qh_pos)));
                                    q6bytes_1 = svreinterpret_s8_u8(svmla_n_u8_x(pg256_all, q6bytes_1_lo, q6bytes_1_hi, 1 << (4 - qh_pos)));
                                } else {
                                    q6bytes_0 = svreinterpret_s8_u8(svorr_u8_x(pg256_all, q6bytes_0_lo, svlsr_n_u8_x(pg256_all, q6bytes_0_hi, (qh_pos - 4))));
                                    q6bytes_1 = svreinterpret_s8_u8(svorr_u8_x(pg256_all, q6bytes_1_lo, svlsr_n_u8_x(pg256_all, q6bytes_1_hi, (qh_pos - 4))));
                                }
                                svint8_t  q8bytes_0 = svld1_s8(pg256_all, q80+32*(k/2));
                                svint8_t  q8bytes_1 = svld1_s8(pg256_all, q81+32*(k/2));
                                l0 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q6bytes_0), svreinterpret_s64_s8(q6bytes_1)));
                                l1 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q6bytes_0), svreinterpret_s64_s8(q6bytes_1)));
                                r0 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q8bytes_0), svreinterpret_s64_s8(q8bytes_1)));
                                r1 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q8bytes_0), svreinterpret_s64_s8(q8bytes_1)));
                                svint32_t svscale0 = svzip1_s32(svdup_n_s32(scale0[k]), svdup_n_s32(scale1[k]));
                                svint32_t svscale1 = svzip1_s32(svdup_n_s32(scale0[k+1]), svdup_n_s32(scale1[k+1]));
                                isum_tmp = svmla_s32_x(pg256_all, isum_tmp, svmmla_s32(svdup_n_s32(0), r0, l0), svscale0);
                                isum_tmp = svmla_s32_x(pg256_all, isum_tmp, svmmla_s32(svdup_n_s32(0), r1, l1), svscale1);
                            }
                            qh0 += 32;  qh1 += 32;
                            ql0 += 64;  ql1 += 64;
                            q80 += 128; q81 += 128;
                            scale0 += 8; scale1 += 8;
                        } // end of for
                        svint32_t swap_isum_tmp = svext_s32(isum_tmp, isum_tmp, 4);
                        isum_tmp = svadd_s32_x(pg32_4, isum_tmp, swap_isum_tmp);
                        sum = svmla_f32_x(pg32_4, sum,
                                svcvt_f32_x(pg32_4, svmla_s32_x(pg32_4, isum_tmp,
                                        svisum_mins, svdup_n_s32(-32))),
                                svsuper_block_scales);
                    }
                } // end of case 256
                break;
            default:
                assert(false && "Unsupported vector length");
                break;
        } // end of switch

        svst1_f32(pg32_2, s, sum);
        svst1_f32(pg32_2, s + bs, svreinterpret_f32_u8(svext_u8(svreinterpret_u8_f32(sum), svdup_n_u8(0), 8)));

        return;
    }
#elif defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_q6_K * GGML_RESTRICT x0 = x;
        const block_q6_K * GGML_RESTRICT x1 = (const block_q6_K *) ((const uint8_t *)vx + bx);
        const block_q8_K * GGML_RESTRICT y0 = y;
        const block_q8_K * GGML_RESTRICT y1 = (const block_q8_K *) ((const uint8_t *)vy + by);

        float32x4_t vfsum = vdupq_n_f32(0.0f);

        for (int i = 0; i < nb; ++i, ++x0, ++x1, ++y0, ++y1) {
            const uint8_t * GGML_RESTRICT ql0 = x0->ql;
            const uint8_t * GGML_RESTRICT ql1 = x1->ql;
            const uint8_t * GGML_RESTRICT qh0 = x0->qh;
            const uint8_t * GGML_RESTRICT qh1 = x1->qh;
            const  int8_t * GGML_RESTRICT qy0 = y0->qs;
            const  int8_t * GGML_RESTRICT qy1 = y1->qs;

            const uint8x16_t mone = vdupq_n_u8(0x30);
            const uint8x16_t  m4b = vdupq_n_u8(0x0f);

            int32x4_t visum = vdupq_n_s32(0);

            // process 8 blocks per iteration, totally 16 blocks
            for (int j = 0; j < 2; ++j, qh0 += 32, ql0 += 64, qh1 += 32, ql1 += 64) {
                int8x16_t vx0[8], vx1[8];

                // de-quantize vx0[8]
                {
                    const uint8x16x2_t qh_bits = vld1q_u8_x2(qh0);
                    const uint8x16x4_t ql_bits = vld1q_u8_x4(ql0);

                    uint8x16_t q6h_0 = vandq_u8(mone, vshlq_n_u8(qh_bits.val[0], 4));
                    uint8x16_t q6h_1 = vandq_u8(mone, vshlq_n_u8(qh_bits.val[1], 4));
                    uint8x16_t q6h_2 = vandq_u8(mone, vshlq_n_u8(qh_bits.val[0], 2));
                    uint8x16_t q6h_3 = vandq_u8(mone, vshlq_n_u8(qh_bits.val[1], 2));

                    vx0[0] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.val[0], m4b), q6h_0));
                    vx0[1] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.val[1], m4b), q6h_1));
                    vx0[2] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.val[2], m4b), q6h_2));
                    vx0[3] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.val[3], m4b), q6h_3));

                    q6h_0 = vandq_u8(mone, qh_bits.val[0]);
                    q6h_1 = vandq_u8(mone, qh_bits.val[1]);
                    q6h_2 = vandq_u8(mone, vshrq_n_u8(qh_bits.val[0], 2));
                    q6h_3 = vandq_u8(mone, vshrq_n_u8(qh_bits.val[1], 2));

                    vx0[4] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql_bits.val[0], 4), q6h_0));
                    vx0[5] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql_bits.val[1], 4), q6h_1));
                    vx0[6] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql_bits.val[2], 4), q6h_2));
                    vx0[7] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql_bits.val[3], 4), q6h_3));
                }

                // de-quantize vx1[8]
                {
                    const uint8x16x2_t qh_bits = vld1q_u8_x2(qh1);
                    const uint8x16x4_t ql_bits = vld1q_u8_x4(ql1);

                    uint8x16_t q6h_0 = vandq_u8(mone, vshlq_n_u8(qh_bits.val[0], 4));
                    uint8x16_t q6h_1 = vandq_u8(mone, vshlq_n_u8(qh_bits.val[1], 4));
                    uint8x16_t q6h_2 = vandq_u8(mone, vshlq_n_u8(qh_bits.val[0], 2));
                    uint8x16_t q6h_3 = vandq_u8(mone, vshlq_n_u8(qh_bits.val[1], 2));

                    vx1[0] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.val[0], m4b), q6h_0));
                    vx1[1] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.val[1], m4b), q6h_1));
                    vx1[2] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.val[2], m4b), q6h_2));
                    vx1[3] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.val[3], m4b), q6h_3));

                    q6h_0 = vandq_u8(mone, qh_bits.val[0]);
                    q6h_1 = vandq_u8(mone, qh_bits.val[1]);
                    q6h_2 = vandq_u8(mone, vshrq_n_u8(qh_bits.val[0], 2));
                    q6h_3 = vandq_u8(mone, vshrq_n_u8(qh_bits.val[1], 2));

                    vx1[4] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql_bits.val[0], 4), q6h_0));
                    vx1[5] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql_bits.val[1], 4), q6h_1));
                    vx1[6] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql_bits.val[2], 4), q6h_2));
                    vx1[7] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql_bits.val[3], 4), q6h_3));
                }

                // process 16 elements (one block with same scale) per iteration
                // - vx = concat(ql, qh) - 32
                // - r1,r2,r3,r4 = smmla(vx, vy)
                for (int k = 0; k < 8; ++k) {
                    const int blk = j * 8 + k;

                    const int8x16_t vy0 = vld1q_s8(qy0);
                    const int8x16_t vy1 = vld1q_s8(qy1);
                    qy0 += 16;
                    qy1 += 16;

                    const int32x4_t block_scale =
                        vcombine_s32(vdup_n_s32(x0->scales[blk]), vdup_n_s32(x1->scales[blk]));

                    // calculate four results at once with outer product
                    const int8x16_t vx_l = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(vx0[k]), vreinterpretq_s64_s8(vx1[k])));
                    const int8x16_t vx_h = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(vx0[k]), vreinterpretq_s64_s8(vx1[k])));
                    const int8x16_t vy_l = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(vy0), vreinterpretq_s64_s8(vy1)));
                    const int8x16_t vy_h = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(vy0), vreinterpretq_s64_s8(vy1)));
                    int32x4_t vr = vdupq_n_s32(0);
                    vr = vmmlaq_s32(vr, vx_l, vy_l);
                    vr = vmmlaq_s32(vr, vx_h, vy_h);

                    // apply block scale, will NOT overflow
                    // block_scale * sum_256(int6*int8) <= 2^(8+8+6+8) = 30 bits
                    visum = vmlaq_s32(visum, vr, block_scale);
                }
            }

            // adjust bias, apply superblock scale
            {
                int32_t bias[4];
                // NEON doesn't support int16 dot product, fallback to separated mul and add
                const int16x8x2_t q8sums0 = vld1q_s16_x2(y0->bsums);
                const int16x8x2_t q8sums1 = vld1q_s16_x2(y1->bsums);

                int8x16_t scales_s8 = vld1q_s8(x0->scales);
                const int16x8x2_t q6scales0 = {{vmovl_s8(vget_low_s8(scales_s8)), vmovl_s8(vget_high_s8(scales_s8))}};
                scales_s8 = vld1q_s8(x1->scales);
                const int16x8x2_t q6scales1 = {{vmovl_s8(vget_low_s8(scales_s8)), vmovl_s8(vget_high_s8(scales_s8))}};

                int32x4_t prod;
                prod = vaddq_s32(vaddq_s32(vmull_s16(vget_low_s16 (q8sums0.val[0]), vget_low_s16 (q6scales0.val[0])),
                                           vmull_s16(vget_high_s16(q8sums0.val[0]), vget_high_s16(q6scales0.val[0]))),
                                 vaddq_s32(vmull_s16(vget_low_s16 (q8sums0.val[1]), vget_low_s16 (q6scales0.val[1])),
                                           vmull_s16(vget_high_s16(q8sums0.val[1]), vget_high_s16(q6scales0.val[1]))));
                bias[0] = vaddvq_s32(prod);
                prod = vaddq_s32(vaddq_s32(vmull_s16(vget_low_s16 (q8sums1.val[0]), vget_low_s16 (q6scales0.val[0])),
                                           vmull_s16(vget_high_s16(q8sums1.val[0]), vget_high_s16(q6scales0.val[0]))),
                                 vaddq_s32(vmull_s16(vget_low_s16 (q8sums1.val[1]), vget_low_s16 (q6scales0.val[1])),
                                           vmull_s16(vget_high_s16(q8sums1.val[1]), vget_high_s16(q6scales0.val[1]))));
                bias[1] = vaddvq_s32(prod);
                prod = vaddq_s32(vaddq_s32(vmull_s16(vget_low_s16 (q8sums0.val[0]), vget_low_s16 (q6scales1.val[0])),
                                           vmull_s16(vget_high_s16(q8sums0.val[0]), vget_high_s16(q6scales1.val[0]))),
                                 vaddq_s32(vmull_s16(vget_low_s16 (q8sums0.val[1]), vget_low_s16 (q6scales1.val[1])),
                                           vmull_s16(vget_high_s16(q8sums0.val[1]), vget_high_s16(q6scales1.val[1]))));
                bias[2] = vaddvq_s32(prod);
                prod = vaddq_s32(vaddq_s32(vmull_s16(vget_low_s16 (q8sums1.val[0]), vget_low_s16 (q6scales1.val[0])),
                                           vmull_s16(vget_high_s16(q8sums1.val[0]), vget_high_s16(q6scales1.val[0]))),
                                 vaddq_s32(vmull_s16(vget_low_s16 (q8sums1.val[1]), vget_low_s16 (q6scales1.val[1])),
                                           vmull_s16(vget_high_s16(q8sums1.val[1]), vget_high_s16(q6scales1.val[1]))));
                bias[3] = vaddvq_s32(prod);

                const int32x4_t vibias = vmulq_n_s32(vld1q_s32(bias), 32);

                // note: the parentheses around the compound literal are required, vld1q_f32() is a
                // function-like macro on MSVC and would otherwise see four separate arguments
                const float32x4_t superblock_scale = vld1q_f32(((const float[4]) {
                    GGML_CPU_FP16_TO_FP32(x0->d) * y0->d,
                    GGML_CPU_FP16_TO_FP32(x0->d) * y1->d,
                    GGML_CPU_FP16_TO_FP32(x1->d) * y0->d,
                    GGML_CPU_FP16_TO_FP32(x1->d) * y1->d,
                }));

                visum = vsubq_s32(visum, vibias);
                vfsum = vmlaq_f32(vfsum, vcvtq_f32_s32(visum), superblock_scale);
            }
        }

        // vfsum = ABCD -> ACBD
        // AC -> s, BD -> (s+bs)
        vfsum = vzip1q_f32(vfsum, vextq_f32(vfsum, vfsum, 2));
        vst1_f32(s,      vget_low_f32 (vfsum));
        vst1_f32(s + bs, vget_high_f32(vfsum));

        return;
    }
#endif

#ifdef __ARM_FEATURE_SVE
    float sum = 0;
    svuint8_t m4b = svdup_n_u8(0xf);
    svint32_t vzero = svdup_n_s32(0);
    svuint8_t mone = svdup_n_u8(0x30);
    svint8_t q6bytes_1, q6bytes_2, q6bytes_3, q6bytes_4;
    svuint8_t q6h_1, q6h_2, q6h_3, q6h_4;

    for (int i = 0; i < nb; ++i) {
        const float d_all = GGML_CPU_FP16_TO_FP32(x[i].d);

        const uint8_t * GGML_RESTRICT q6 = x[i].ql;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        const int8_t * GGML_RESTRICT scale = x[i].scales;

        const svbool_t pg16_8 = svptrue_pat_b16(SV_VL8);
        const svint16_t q8sums_1 = svld1_s16(pg16_8, y[i].bsums);
        const svint16_t q8sums_2 = svld1_s16(pg16_8, y[i].bsums + 8);
        const svint16_t q6scales_1 = svunpklo_s16(svld1_s8(svptrue_pat_b8(SV_VL8), scale));
        const svint16_t q6scales_2 = svunpklo_s16(svld1_s8(svptrue_pat_b8(SV_VL8), scale + 8));
        const svint64_t prod = svdup_n_s64(0);
        int32_t isum_mins = svaddv_s64(svptrue_b64(), svadd_s64_x(svptrue_b64(), svdot_s64(prod, q8sums_1, q6scales_1),
                                                                                 svdot_s64(prod, q8sums_2, q6scales_2)));
        int32_t isum = 0;

        switch (vector_length) {
            case 128:
                {
                    const svbool_t pg32_4 = svptrue_pat_b32(SV_VL4);
                    const svbool_t pg8_16 = svptrue_pat_b8(SV_VL16);
                    svint32_t isum_tmp = svdup_n_s32(0);
                    for (int j = 0; j < QK_K/128; ++j) {
                        svuint8_t qhbits_1 = svld1_u8(pg8_16, qh);
                        svuint8_t qhbits_2 = svld1_u8(pg8_16, qh+16);
                        qh += 32;
                        svuint8_t q6bits_1 = svld1_u8(pg8_16, q6);
                        svuint8_t q6bits_2 = svld1_u8(pg8_16, q6+16);
                        svuint8_t q6bits_3 = svld1_u8(pg8_16, q6+32);
                        svuint8_t q6bits_4 = svld1_u8(pg8_16, q6+48);
                        q6 += 64;
                        svint8_t q8bytes_1 = svld1_s8(pg8_16, q8);
                        svint8_t q8bytes_2 = svld1_s8(pg8_16, q8+16);
                        svint8_t q8bytes_3 = svld1_s8(pg8_16, q8+32);
                        svint8_t q8bytes_4 = svld1_s8(pg8_16, q8+48);
                        q8 += 64;

                        q6h_1 = svand_u8_x(pg16_8, mone, svlsl_n_u8_x(pg16_8, qhbits_1, 4));
                        q6h_2 = svand_u8_x(pg16_8, mone, svlsl_n_u8_x(pg16_8, qhbits_2, 4));
                        q6h_3 = svand_u8_x(pg16_8, mone, svlsl_n_u8_x(pg16_8, qhbits_1, 2));
                        q6h_4 = svand_u8_x(pg16_8, mone, svlsl_n_u8_x(pg16_8, qhbits_2, 2));
                        q6bytes_1 = svreinterpret_s8_u8(svorr_u8_x(pg8_16, svand_u8_x(pg8_16, q6bits_1, m4b), q6h_1));
                        q6bytes_2 = svreinterpret_s8_u8(svorr_u8_x(pg8_16, svand_u8_x(pg8_16, q6bits_2, m4b), q6h_2));
                        q6bytes_3 = svreinterpret_s8_u8(svorr_u8_x(pg8_16, svand_u8_x(pg8_16, q6bits_3, m4b), q6h_3));
                        q6bytes_4 = svreinterpret_s8_u8(svorr_u8_x(pg8_16, svand_u8_x(pg8_16, q6bits_4, m4b), q6h_4));
                        isum_tmp = svmla_n_s32_x(pg32_4, isum_tmp, svdot_s32(vzero, q6bytes_1, q8bytes_1), scale[0]);
                        isum_tmp = svmla_n_s32_x(pg32_4, isum_tmp, svdot_s32(vzero, q6bytes_2, q8bytes_2), scale[1]);
                        isum_tmp = svmla_n_s32_x(pg32_4, isum_tmp, svdot_s32(vzero, q6bytes_3, q8bytes_3), scale[2]);
                        isum_tmp = svmla_n_s32_x(pg32_4, isum_tmp, svdot_s32(vzero, q6bytes_4, q8bytes_4), scale[3]);

                        scale += 4;
                        q8bytes_1 = svld1_s8(pg8_16, q8);
                        q8bytes_2 = svld1_s8(pg8_16, q8+16);
                        q8bytes_3 = svld1_s8(pg8_16, q8+32);
                        q8bytes_4 = svld1_s8(pg8_16, q8+48);
                        q8 += 64;

                        q6h_1 = svand_u8_x(pg16_8, mone, qhbits_1);
                        q6h_2 = svand_u8_x(pg16_8, mone, qhbits_2);
                        q6h_3 = svand_u8_x(pg16_8, mone, svlsr_n_u8_x(pg16_8, qhbits_1, 2));
                        q6h_4 = svand_u8_x(pg16_8, mone, svlsr_n_u8_x(pg16_8, qhbits_2, 2));
                        q6bytes_1 = svreinterpret_s8_u8(svorr_u8_x(pg8_16, svlsr_n_u8_x(pg8_16, q6bits_1, 4), q6h_1));
                        q6bytes_2 = svreinterpret_s8_u8(svorr_u8_x(pg8_16, svlsr_n_u8_x(pg8_16, q6bits_2, 4), q6h_2));
                        q6bytes_3 = svreinterpret_s8_u8(svorr_u8_x(pg8_16, svlsr_n_u8_x(pg8_16, q6bits_3, 4), q6h_3));
                        q6bytes_4 = svreinterpret_s8_u8(svorr_u8_x(pg8_16, svlsr_n_u8_x(pg8_16, q6bits_4, 4), q6h_4));
                        isum_tmp = svmla_n_s32_x(pg32_4, isum_tmp, svdot_s32(vzero, q6bytes_1, q8bytes_1), scale[0]);
                        isum_tmp = svmla_n_s32_x(pg32_4, isum_tmp, svdot_s32(vzero, q6bytes_2, q8bytes_2), scale[1]);
                        isum_tmp = svmla_n_s32_x(pg32_4, isum_tmp, svdot_s32(vzero, q6bytes_3, q8bytes_3), scale[2]);
                        isum_tmp = svmla_n_s32_x(pg32_4, isum_tmp, svdot_s32(vzero, q6bytes_4, q8bytes_4), scale[3]);
                        scale += 4;
                    }
                    isum += svaddv_s32(pg32_4, isum_tmp);
                    sum += d_all * y[i].d * (isum - 32 * isum_mins);
                }
                break;
            case 256:
            case 512:
                {
                    const svbool_t pg8_2 = svptrue_pat_b8(SV_VL2);
                    const svbool_t pg32_8 = svptrue_pat_b32(SV_VL8);
                    const svbool_t pg8_32 = svptrue_pat_b8(SV_VL32);
                    svint32_t isum_tmp = svdup_n_s32(0);
                    for (int j = 0; j < QK_K/128; j++) {
                        svuint8_t qhbits_1 = svld1_u8(pg8_32, qh);
                        qh += 32;
                        svuint8_t q6bits_1 = svld1_u8(pg8_32, q6);
                        svuint8_t q6bits_2 = svld1_u8(pg8_32, q6+32);
                        q6 += 64;
                        svint8_t q8bytes_1 = svld1_s8(pg8_32, q8);
                        svint8_t q8bytes_2 = svld1_s8(pg8_32, q8+32);
                        svint8_t q8bytes_3 = svld1_s8(pg8_32, q8+64);
                        svint8_t q8bytes_4 = svld1_s8(pg8_32, q8+96);
                        q8 += 128;
                        q6h_1 = svand_u8_x(pg8_32, mone, svlsl_n_u8_x(pg8_32, qhbits_1, 4));
                        q6h_2 = svand_u8_x(pg8_32, mone, svlsl_n_u8_x(pg8_32, qhbits_1, 2));
                        q6h_3 = svand_u8_x(pg8_32, mone, qhbits_1);
                        q6h_4 = svand_u8_x(pg8_32, mone, svlsr_n_u8_x(pg8_32, qhbits_1, 2));
                        q6bytes_1 = svreinterpret_s8_u8(svorr_u8_x(pg8_32, svand_u8_x(pg8_32, q6bits_1, m4b), q6h_1));
                        q6bytes_2 = svreinterpret_s8_u8(svorr_u8_x(pg8_32, svand_u8_x(pg8_32, q6bits_2, m4b), q6h_2));
                        q6bytes_3 = svreinterpret_s8_u8(svorr_u8_x(pg8_32, svlsr_n_u8_x(pg8_32, q6bits_1, 4), q6h_3));
                        q6bytes_4 = svreinterpret_s8_u8(svorr_u8_x(pg8_32, svlsr_n_u8_x(pg8_32, q6bits_2, 4), q6h_4));

                        svint8_t scale_lane_1_tmp = svld1_s8(pg8_2, scale);
                        scale_lane_1_tmp= svzip1_s8(scale_lane_1_tmp, scale_lane_1_tmp);
                        scale_lane_1_tmp= svzip1_s8(scale_lane_1_tmp, scale_lane_1_tmp);
                        svint8_t scale_lane_2_tmp = svld1_s8(pg8_2, scale+2);
                        scale_lane_2_tmp = svzip1_s8(scale_lane_2_tmp, scale_lane_2_tmp);
                        scale_lane_2_tmp = svzip1_s8(scale_lane_2_tmp, scale_lane_2_tmp);
                        svint8_t scale_lane_3_tmp = svld1_s8(pg8_2, scale+4);
                        scale_lane_3_tmp = svzip1_s8(scale_lane_3_tmp, scale_lane_3_tmp);
                        scale_lane_3_tmp = svzip1_s8(scale_lane_3_tmp, scale_lane_3_tmp);
                        svint8_t scale_lane_4_tmp = svld1_s8(pg8_2, scale+6);
                        scale_lane_4_tmp = svzip1_s8(scale_lane_4_tmp, scale_lane_4_tmp);
                        scale_lane_4_tmp = svzip1_s8(scale_lane_4_tmp, scale_lane_4_tmp);
                        svint32_t scale_lane_1 = svunpklo_s32(svunpklo_s16(scale_lane_1_tmp));
                        svint32_t scale_lane_2 = svunpklo_s32(svunpklo_s16(scale_lane_2_tmp));
                        svint32_t scale_lane_3 = svunpklo_s32(svunpklo_s16(scale_lane_3_tmp));
                        svint32_t scale_lane_4 = svunpklo_s32(svunpklo_s16(scale_lane_4_tmp));

                        isum_tmp = svmla_s32_x(pg32_8, isum_tmp, svdot_s32(vzero, q6bytes_1, q8bytes_1), scale_lane_1);
                        isum_tmp = svmla_s32_x(pg32_8, isum_tmp, svdot_s32(vzero, q6bytes_2, q8bytes_2), scale_lane_2);
                        isum_tmp = svmla_s32_x(pg32_8, isum_tmp, svdot_s32(vzero, q6bytes_3, q8bytes_3), scale_lane_3);
                        isum_tmp = svmla_s32_x(pg32_8, isum_tmp, svdot_s32(vzero, q6bytes_4, q8bytes_4), scale_lane_4);
                        scale += 8;
                    }
                    isum += svaddv_s32(pg32_8, isum_tmp);
                    sum += d_all * y[i].d * (isum - 32 * isum_mins);
                }
                break;
            default:
                assert(false && "Unsupported vector length");
                break;
        }
    }

    *s = sum;

#elif __ARM_NEON
    float sum = 0;

    const uint8x16_t m4b = vdupq_n_u8(0xF);
    const int32x4_t  vzero = vdupq_n_s32(0);
    //const int8x16_t  m32s = vdupq_n_s8(32);

    const uint8x16_t mone = vdupq_n_u8(3);

    ggml_int8x16x4_t q6bytes;
    ggml_uint8x16x4_t q6h;

    for (int i = 0; i < nb; ++i) {

        const float d_all = GGML_CPU_FP16_TO_FP32(x[i].d);

        const uint8_t * GGML_RESTRICT q6 = x[i].ql;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        const int8_t * GGML_RESTRICT scale = x[i].scales;

        const ggml_int16x8x2_t q8sums = ggml_vld1q_s16_x2(y[i].bsums);
        const int8x16_t scales = vld1q_s8(scale);
        const ggml_int16x8x2_t q6scales = {{vmovl_s8(vget_low_s8(scales)), vmovl_s8(vget_high_s8(scales))}};

        const int32x4_t prod = vaddq_s32(vaddq_s32(vmull_s16(vget_low_s16 (q8sums.val[0]), vget_low_s16 (q6scales.val[0])),
                                                   vmull_s16(vget_high_s16(q8sums.val[0]), vget_high_s16(q6scales.val[0]))),
                                         vaddq_s32(vmull_s16(vget_low_s16 (q8sums.val[1]), vget_low_s16 (q6scales.val[1])),
                                                   vmull_s16(vget_high_s16(q8sums.val[1]), vget_high_s16(q6scales.val[1]))));
        int32_t isum_mins = vaddvq_s32(prod);

        int32_t isum = 0;

        for (int j = 0; j < QK_K/128; ++j) {

            ggml_uint8x16x2_t qhbits = ggml_vld1q_u8_x2(qh); qh += 32;
            ggml_uint8x16x4_t q6bits = ggml_vld1q_u8_x4(q6); q6 += 64;
            ggml_int8x16x4_t q8bytes = ggml_vld1q_s8_x4(q8); q8 += 64;

            q6h.val[0] = vshlq_n_u8(vandq_u8(mone, qhbits.val[0]), 4);
            q6h.val[1] = vshlq_n_u8(vandq_u8(mone, qhbits.val[1]), 4);
            uint8x16_t shifted = vshrq_n_u8(qhbits.val[0], 2);
            q6h.val[2] = vshlq_n_u8(vandq_u8(mone, shifted), 4);
            shifted = vshrq_n_u8(qhbits.val[1], 2);
            q6h.val[3] = vshlq_n_u8(vandq_u8(mone, shifted), 4);

            //q6bytes.val[0] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.val[0], m4b), q6h.val[0])), m32s);
            //q6bytes.val[1] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.val[1], m4b), q6h.val[1])), m32s);
            //q6bytes.val[2] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.val[2], m4b), q6h.val[2])), m32s);
            //q6bytes.val[3] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.val[3], m4b), q6h.val[3])), m32s);
            q6bytes.val[0] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.val[0], m4b), q6h.val[0]));
            q6bytes.val[1] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.val[1], m4b), q6h.val[1]));
            q6bytes.val[2] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.val[2], m4b), q6h.val[2]));
            q6bytes.val[3] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.val[3], m4b), q6h.val[3]));

            isum += vaddvq_s32(ggml_vdotq_s32(vzero, q6bytes.val[0], q8bytes.val[0])) * scale[0] +
                    vaddvq_s32(ggml_vdotq_s32(vzero, q6bytes.val[1], q8bytes.val[1])) * scale[1] +
                    vaddvq_s32(ggml_vdotq_s32(vzero, q6bytes.val[2], q8bytes.val[2])) * scale[2] +
                    vaddvq_s32(ggml_vdotq_s32(vzero, q6bytes.val[3], q8bytes.val[3])) * scale[3];

            scale += 4;

            q8bytes = ggml_vld1q_s8_x4(q8); q8 += 64;

            shifted = vshrq_n_u8(qhbits.val[0], 4);
            q6h.val[0] = vshlq_n_u8(vandq_u8(mone, shifted), 4);
            shifted = vshrq_n_u8(qhbits.val[1], 4);
            q6h.val[1] = vshlq_n_u8(vandq_u8(mone, shifted), 4);
            shifted = vshrq_n_u8(qhbits.val[0], 6);
            q6h.val[2] = vshlq_n_u8(vandq_u8(mone, shifted), 4);
            shifted = vshrq_n_u8(qhbits.val[1], 6);
            q6h.val[3] = vshlq_n_u8(vandq_u8(mone, shifted), 4);

            //q6bytes.val[0] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.val[0], 4), q6h.val[0])), m32s);
            //q6bytes.val[1] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.val[1], 4), q6h.val[1])), m32s);
            //q6bytes.val[2] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.val[2], 4), q6h.val[2])), m32s);
            //q6bytes.val[3] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.val[3], 4), q6h.val[3])), m32s);
            q6bytes.val[0] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.val[0], 4), q6h.val[0]));
            q6bytes.val[1] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.val[1], 4), q6h.val[1]));
            q6bytes.val[2] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.val[2], 4), q6h.val[2]));
            q6bytes.val[3] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.val[3], 4), q6h.val[3]));

            isum += vaddvq_s32(ggml_vdotq_s32(vzero, q6bytes.val[0], q8bytes.val[0])) * scale[0] +
                    vaddvq_s32(ggml_vdotq_s32(vzero, q6bytes.val[1], q8bytes.val[1])) * scale[1] +
                    vaddvq_s32(ggml_vdotq_s32(vzero, q6bytes.val[2], q8bytes.val[2])) * scale[2] +
                    vaddvq_s32(ggml_vdotq_s32(vzero, q6bytes.val[3], q8bytes.val[3])) * scale[3];
            scale += 4;
        }
        //sum += isum * d_all * y[i].d;
        sum += d_all * y[i].d * (isum - 32 * isum_mins);

    }
    *s = sum;
#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_q6_K_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

#if defined (__ARM_NEON)
static const int8_t keven_signs_q2xs[1024] = {
     1,  1,  1,  1,  1,  1,  1,  1, -1,  1,  1,  1,  1,  1,  1, -1,  1, -1,  1,  1,  1,  1,  1, -1, -1, -1,  1,  1,  1,  1,  1,  1,
     1,  1, -1,  1,  1,  1,  1, -1, -1,  1, -1,  1,  1,  1,  1,  1,  1, -1, -1,  1,  1,  1,  1,  1, -1, -1, -1,  1,  1,  1,  1, -1,
     1,  1,  1, -1,  1,  1,  1, -1, -1,  1,  1, -1,  1,  1,  1,  1,  1, -1,  1, -1,  1,  1,  1,  1, -1, -1,  1, -1,  1,  1,  1, -1,
     1,  1, -1, -1,  1,  1,  1,  1, -1,  1, -1, -1,  1,  1,  1, -1,  1, -1, -1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1,  1,
     1,  1,  1,  1, -1,  1,  1, -1, -1,  1,  1,  1, -1,  1,  1,  1,  1, -1,  1,  1, -1,  1,  1,  1, -1, -1,  1,  1, -1,  1,  1, -1,
     1,  1, -1,  1, -1,  1,  1,  1, -1,  1, -1,  1, -1,  1,  1, -1,  1, -1, -1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1,  1,
     1,  1,  1, -1, -1,  1,  1,  1, -1,  1,  1, -1, -1,  1,  1, -1,  1, -1,  1, -1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1,  1,
     1,  1, -1, -1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1,  1,  1, -1, -1, -1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1, -1,
     1,  1,  1,  1,  1, -1,  1, -1, -1,  1,  1,  1,  1, -1,  1,  1,  1, -1,  1,  1,  1, -1,  1,  1, -1, -1,  1,  1,  1, -1,  1, -1,
     1,  1, -1,  1,  1, -1,  1,  1, -1,  1, -1,  1,  1, -1,  1, -1,  1, -1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1,  1,  1,
     1,  1,  1, -1,  1, -1,  1,  1, -1,  1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1,  1,  1,
     1,  1, -1, -1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1,  1,  1,  1, -1, -1, -1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1, -1,
     1,  1,  1,  1, -1, -1,  1,  1, -1,  1,  1,  1, -1, -1,  1, -1,  1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1, -1, -1,  1,  1,
     1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1,  1, -1, -1,  1,  1,  1, -1, -1,  1, -1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1, -1,
     1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1, -1, -1, -1,  1,  1,  1, -1,  1, -1, -1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1, -1,
     1,  1, -1, -1, -1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1, -1,  1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1,  1,
     1,  1,  1,  1,  1,  1, -1, -1, -1,  1,  1,  1,  1,  1, -1,  1,  1, -1,  1,  1,  1,  1, -1,  1, -1, -1,  1,  1,  1,  1, -1, -1,
     1,  1, -1,  1,  1,  1, -1,  1, -1,  1, -1,  1,  1,  1, -1, -1,  1, -1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1, -1,  1,
     1,  1,  1, -1,  1,  1, -1,  1, -1,  1,  1, -1,  1,  1, -1, -1,  1, -1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1, -1,  1,
     1,  1, -1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1, -1,  1,  1, -1, -1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1, -1,
     1,  1,  1,  1, -1,  1, -1,  1, -1,  1,  1,  1, -1,  1, -1, -1,  1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1,  1, -1,  1,
     1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1,  1, -1,  1,  1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1, -1,
     1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1, -1, -1,  1, -1,  1,  1, -1,  1, -1, -1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1, -1,
     1,  1, -1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1, -1,  1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1,  1,
     1,  1,  1,  1,  1, -1, -1,  1, -1,  1,  1,  1,  1, -1, -1, -1,  1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1, -1, -1,  1,
     1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1, -1, -1,  1,  1, -1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1, -1, -1, -1,
     1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1,  1, -1, -1,  1,  1, -1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1,  1, -1, -1, -1,
     1,  1, -1, -1,  1, -1, -1,  1, -1,  1, -1, -1,  1, -1, -1, -1,  1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1,  1,
     1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1, -1, -1, -1,  1,  1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1, -1, -1, -1, -1,
     1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1, -1,  1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1,  1,
     1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1, -1, -1, -1, -1, -1,  1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1,  1,
     1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1,  1,  1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1, -1,
};
#endif

void ggml_vec_dot_iq2_xxs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_xxs * GGML_RESTRICT x = vx;
    const block_q8_K    * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__ARM_NEON)

    const uint64_t * signs64 = (const uint64_t *)keven_signs_q2xs;

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_iq2_xxs * GGML_RESTRICT vx0 = vx;
        const block_iq2_xxs * GGML_RESTRICT vx1 = (const block_iq2_xxs *) ((const uint8_t *) vx + bx);
        const block_q8_K    * GGML_RESTRICT vy0 = vy;
        const block_q8_K    * GGML_RESTRICT vy1 = (const block_q8_K    *) ((const uint8_t *) vy + by);

        const int32x4_t vzero = vdupq_n_s32(0);
        float32x4_t vfsum = vdupq_n_f32(0.0f);

        for (int i = 0; i < nb; ++i) {
            const uint16_t * GGML_RESTRICT q2_0 = vx0[i].qs;
            const uint16_t * GGML_RESTRICT q2_1 = vx1[i].qs;
            const int8_t   * GGML_RESTRICT q8_0 = vy0[i].qs;
            const int8_t   * GGML_RESTRICT q8_1 = vy1[i].qs;

            int32x4_t sumi0 = vzero;
            int32x4_t sumi1 = vzero;

            for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
                uint32_t g0[4], g1[4];
                memcpy(g0, q2_0, sizeof(g0)); q2_0 += 8;
                memcpy(g1, q2_1, sizeof(g1)); q2_1 += 8;

                const int8x16_t y0_0 = vld1q_s8(q8_0 +  0);
                const int8x16_t y1_0 = vld1q_s8(q8_1 +  0);
                const int8x16_t y0_1 = vld1q_s8(q8_0 + 16);
                const int8x16_t y1_1 = vld1q_s8(q8_1 + 16);
                const int8x16_t y0_2 = vld1q_s8(q8_0 + 32);
                const int8x16_t y1_2 = vld1q_s8(q8_1 + 32);
                const int8x16_t y0_3 = vld1q_s8(q8_0 + 48);
                const int8x16_t y1_3 = vld1q_s8(q8_1 + 48);
                q8_0 += 64;
                q8_1 += 64;

                const int8x16_t w0 = vmulq_s8(
                    vcombine_s8(vld1_s8((const int8_t *) (iq2xxs_grid + ((g0[0] >>  0) & 0xFFu))), vld1_s8((const int8_t *) (iq2xxs_grid + ((g1[0] >>  0) & 0xFFu)))),
                    vcombine_s8(vld1_s8((const int8_t *) (signs64 + ((g0[1] >>  0) & 127u))),      vld1_s8((const int8_t *) (signs64 + ((g1[1] >>  0) & 127u)))));
                const int8x16_t w1 = vmulq_s8(
                    vcombine_s8(vld1_s8((const int8_t *) (iq2xxs_grid + ((g0[0] >>  8) & 0xFFu))), vld1_s8((const int8_t *) (iq2xxs_grid + ((g1[0] >>  8) & 0xFFu)))),
                    vcombine_s8(vld1_s8((const int8_t *) (signs64 + ((g0[1] >>  7) & 127u))),      vld1_s8((const int8_t *) (signs64 + ((g1[1] >>  7) & 127u)))));
                const int8x16_t w2 = vmulq_s8(
                    vcombine_s8(vld1_s8((const int8_t *) (iq2xxs_grid + ((g0[0] >> 16) & 0xFFu))), vld1_s8((const int8_t *) (iq2xxs_grid + ((g1[0] >> 16) & 0xFFu)))),
                    vcombine_s8(vld1_s8((const int8_t *) (signs64 + ((g0[1] >> 14) & 127u))),      vld1_s8((const int8_t *) (signs64 + ((g1[1] >> 14) & 127u)))));
                const int8x16_t w3 = vmulq_s8(
                    vcombine_s8(vld1_s8((const int8_t *) (iq2xxs_grid + ((g0[0] >> 24) & 0xFFu))), vld1_s8((const int8_t *) (iq2xxs_grid + ((g1[0] >> 24) & 0xFFu)))),
                    vcombine_s8(vld1_s8((const int8_t *) (signs64 + ((g0[1] >> 21) & 127u))),      vld1_s8((const int8_t *) (signs64 + ((g1[1] >> 21) & 127u)))));

                int32x4_t p0 = vmmlaq_s32(vzero, w0, vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(y0_0), vreinterpretq_s64_s8(y1_0))));
                p0           = vmmlaq_s32(p0,    w1, vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(y0_0), vreinterpretq_s64_s8(y1_0))));
                p0           = vmmlaq_s32(p0,    w2, vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(y0_1), vreinterpretq_s64_s8(y1_1))));
                p0           = vmmlaq_s32(p0,    w3, vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(y0_1), vreinterpretq_s64_s8(y1_1))));
                const int32x4_t sc0 = vcombine_s32(vdup_n_s32(1 + 2 * (int32_t) (g0[1] >> 28)), vdup_n_s32(1 + 2 * (int32_t) (g1[1] >> 28)));
                sumi0 = vmlaq_s32(sumi0, p0, sc0);

                const int8x16_t w4 = vmulq_s8(
                    vcombine_s8(vld1_s8((const int8_t *) (iq2xxs_grid + ((g0[2] >>  0) & 0xFFu))), vld1_s8((const int8_t *) (iq2xxs_grid + ((g1[2] >>  0) & 0xFFu)))),
                    vcombine_s8(vld1_s8((const int8_t *) (signs64 + ((g0[3] >>  0) & 127u))),      vld1_s8((const int8_t *) (signs64 + ((g1[3] >>  0) & 127u)))));
                const int8x16_t w5 = vmulq_s8(
                    vcombine_s8(vld1_s8((const int8_t *) (iq2xxs_grid + ((g0[2] >>  8) & 0xFFu))), vld1_s8((const int8_t *) (iq2xxs_grid + ((g1[2] >>  8) & 0xFFu)))),
                    vcombine_s8(vld1_s8((const int8_t *) (signs64 + ((g0[3] >>  7) & 127u))),      vld1_s8((const int8_t *) (signs64 + ((g1[3] >>  7) & 127u)))));
                const int8x16_t w6 = vmulq_s8(
                    vcombine_s8(vld1_s8((const int8_t *) (iq2xxs_grid + ((g0[2] >> 16) & 0xFFu))), vld1_s8((const int8_t *) (iq2xxs_grid + ((g1[2] >> 16) & 0xFFu)))),
                    vcombine_s8(vld1_s8((const int8_t *) (signs64 + ((g0[3] >> 14) & 127u))),      vld1_s8((const int8_t *) (signs64 + ((g1[3] >> 14) & 127u)))));
                const int8x16_t w7 = vmulq_s8(
                    vcombine_s8(vld1_s8((const int8_t *) (iq2xxs_grid + ((g0[2] >> 24) & 0xFFu))), vld1_s8((const int8_t *) (iq2xxs_grid + ((g1[2] >> 24) & 0xFFu)))),
                    vcombine_s8(vld1_s8((const int8_t *) (signs64 + ((g0[3] >> 21) & 127u))),      vld1_s8((const int8_t *) (signs64 + ((g1[3] >> 21) & 127u)))));

                int32x4_t p1 = vmmlaq_s32(vzero, w4, vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(y0_2), vreinterpretq_s64_s8(y1_2))));
                p1           = vmmlaq_s32(p1,    w5, vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(y0_2), vreinterpretq_s64_s8(y1_2))));
                p1           = vmmlaq_s32(p1,    w6, vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(y0_3), vreinterpretq_s64_s8(y1_3))));
                p1           = vmmlaq_s32(p1,    w7, vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(y0_3), vreinterpretq_s64_s8(y1_3))));
                const int32x4_t sc1 = vcombine_s32(vdup_n_s32(1 + 2 * (int32_t) (g0[3] >> 28)), vdup_n_s32(1 + 2 * (int32_t) (g1[3] >> 28)));
                sumi1 = vmlaq_s32(sumi1, p1, sc1);
            }

            const float dx0 = GGML_CPU_FP16_TO_FP32(vx0[i].d);
            const float dx1 = GGML_CPU_FP16_TO_FP32(vx1[i].d);
            const float dy0 = vy0[i].d;
            const float dy1 = vy1[i].d;
            const float32x4_t d_v = vld1q_f32(((const float[4]) { dx0 * dy0, dx0 * dy1, dx1 * dy0, dx1 * dy1 }));
            vfsum = vfmaq_f32(vfsum, vcvtq_f32_s32(vaddq_s32(sumi0, sumi1)), d_v);
        }

        vfsum = vmulq_n_f32(vfsum, 0.125f);
        const float32x4_t sumv_rot = vextq_f32(vfsum, vfsum, 2);
        const float32x4_t sumv_out = vzip1q_f32(vfsum, sumv_rot);

        vst1_f32(s,      vget_low_f32(sumv_out));
        vst1_f32(s + bs, vget_high_f32(sumv_out));
        return;
    }
#endif

    uint32_t aux32[4];
    const uint8_t * aux8 = (const uint8_t *)aux32;

    ggml_int8x16x4_t q2u;
    ggml_int8x16x4_t q2s;
    ggml_int8x16x4_t q8b;

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;
        float sumf1 = 0, sumf2 = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            q8b = ggml_vld1q_s8_x4(q8); q8 += 64;
            memcpy(aux32, q2, 4*sizeof(uint32_t)); q2 += 8;
            q2u.val[0] = vcombine_s8(vld1_s8((const void *)(iq2xxs_grid + aux8[ 0])), vld1_s8((const void *)(iq2xxs_grid + aux8[ 1])));
            q2u.val[1] = vcombine_s8(vld1_s8((const void *)(iq2xxs_grid + aux8[ 2])), vld1_s8((const void *)(iq2xxs_grid + aux8[ 3])));
            q2u.val[2] = vcombine_s8(vld1_s8((const void *)(iq2xxs_grid + aux8[ 8])), vld1_s8((const void *)(iq2xxs_grid + aux8[ 9])));
            q2u.val[3] = vcombine_s8(vld1_s8((const void *)(iq2xxs_grid + aux8[10])), vld1_s8((const void *)(iq2xxs_grid + aux8[11])));
            q2s.val[0] = vcombine_s8(vld1_s8((const void *)(signs64 + ((aux32[1] >>  0) & 127))), vld1_s8((const void *)(signs64 + ((aux32[1] >>  7) & 127))));
            q2s.val[1] = vcombine_s8(vld1_s8((const void *)(signs64 + ((aux32[1] >> 14) & 127))), vld1_s8((const void *)(signs64 + ((aux32[1] >> 21) & 127))));
            q2s.val[2] = vcombine_s8(vld1_s8((const void *)(signs64 + ((aux32[3] >>  0) & 127))), vld1_s8((const void *)(signs64 + ((aux32[3] >>  7) & 127))));
            q2s.val[3] = vcombine_s8(vld1_s8((const void *)(signs64 + ((aux32[3] >> 14) & 127))), vld1_s8((const void *)(signs64 + ((aux32[3] >> 21) & 127))));
            q2u.val[0] = vmulq_s8(q2u.val[0], q2s.val[0]);
            q2u.val[1] = vmulq_s8(q2u.val[1], q2s.val[1]);
            q2u.val[2] = vmulq_s8(q2u.val[2], q2s.val[2]);
            q2u.val[3] = vmulq_s8(q2u.val[3], q2s.val[3]);
            const int32x4_t p1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q2u.val[0], q8b.val[0]), q2u.val[1], q8b.val[1]);
            const int32x4_t p2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q2u.val[2], q8b.val[2]), q2u.val[3], q8b.val[3]);
            sumf1 += vaddvq_s32(p1) * (0.5f + (aux32[1] >> 28));
            sumf2 += vaddvq_s32(p2) * (0.5f + (aux32[3] >> 28));
        }
        sumf += d*(sumf1 + sumf2);
    }
    *s = 0.25f * sumf;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_iq2_xxs_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_iq2_xs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_xs * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__ARM_NEON)

    const uint64_t * signs64 = (const uint64_t *)keven_signs_q2xs;

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_iq2_xs * GGML_RESTRICT vx0 = vx;
        const block_iq2_xs * GGML_RESTRICT vx1 = (const block_iq2_xs *) ((const uint8_t *) vx + bx);
        const block_q8_K   * GGML_RESTRICT vy0 = vy;
        const block_q8_K   * GGML_RESTRICT vy1 = (const block_q8_K   *) ((const uint8_t *) vy + by);

        const int32x4_t vzero = vdupq_n_s32(0);
        float32x4_t vfsum = vdupq_n_f32(0.0f);

        for (int i = 0; i < nb; ++i) {
            const uint16_t * GGML_RESTRICT q2_0 = vx0[i].qs;
            const uint16_t * GGML_RESTRICT q2_1 = vx1[i].qs;
            const int8_t   * GGML_RESTRICT q8_0 = vy0[i].qs;
            const int8_t   * GGML_RESTRICT q8_1 = vy1[i].qs;

            int32x4_t sumi0 = vzero;
            int32x4_t sumi1 = vzero;

            for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                const uint8_t sb0 = vx0[i].scales[ib32];
                const uint8_t sb1 = vx1[i].scales[ib32];

                const int8x16_t y0_a = vld1q_s8(q8_0 +  0);
                const int8x16_t y1_a = vld1q_s8(q8_1 +  0);
                const int8x16_t y0_b = vld1q_s8(q8_0 + 16);
                const int8x16_t y1_b = vld1q_s8(q8_1 + 16);

                const uint16_t a00 = q2_0[0], a10 = q2_1[0];
                const uint16_t a01 = q2_0[1], a11 = q2_1[1];
                const uint16_t a02 = q2_0[2], a12 = q2_1[2];
                const uint16_t a03 = q2_0[3], a13 = q2_1[3];

                const int8x16_t w0 = vmulq_s8(
                    vcombine_s8(vld1_s8((const int8_t *) (iq2xs_grid + (a00 & 511u))), vld1_s8((const int8_t *) (iq2xs_grid + (a10 & 511u)))),
                    vcombine_s8(vld1_s8((const int8_t *) (signs64 + (a00 >> 9))),      vld1_s8((const int8_t *) (signs64 + (a10 >> 9)))));
                const int8x16_t w1 = vmulq_s8(
                    vcombine_s8(vld1_s8((const int8_t *) (iq2xs_grid + (a01 & 511u))), vld1_s8((const int8_t *) (iq2xs_grid + (a11 & 511u)))),
                    vcombine_s8(vld1_s8((const int8_t *) (signs64 + (a01 >> 9))),      vld1_s8((const int8_t *) (signs64 + (a11 >> 9)))));
                const int8x16_t w2 = vmulq_s8(
                    vcombine_s8(vld1_s8((const int8_t *) (iq2xs_grid + (a02 & 511u))), vld1_s8((const int8_t *) (iq2xs_grid + (a12 & 511u)))),
                    vcombine_s8(vld1_s8((const int8_t *) (signs64 + (a02 >> 9))),      vld1_s8((const int8_t *) (signs64 + (a12 >> 9)))));
                const int8x16_t w3 = vmulq_s8(
                    vcombine_s8(vld1_s8((const int8_t *) (iq2xs_grid + (a03 & 511u))), vld1_s8((const int8_t *) (iq2xs_grid + (a13 & 511u)))),
                    vcombine_s8(vld1_s8((const int8_t *) (signs64 + (a03 >> 9))),      vld1_s8((const int8_t *) (signs64 + (a13 >> 9)))));

                int32x4_t p0 = vmmlaq_s32(vzero, w0, vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(y0_a), vreinterpretq_s64_s8(y1_a))));
                p0           = vmmlaq_s32(p0,    w1, vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(y0_a), vreinterpretq_s64_s8(y1_a))));
                sumi0 = vmlaq_s32(sumi0, p0, vcombine_s32(vdup_n_s32(1 + 2 * (int32_t) (sb0 & 0xFu)), vdup_n_s32(1 + 2 * (int32_t) (sb1 & 0xFu))));

                int32x4_t p1 = vmmlaq_s32(vzero, w2, vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(y0_b), vreinterpretq_s64_s8(y1_b))));
                p1           = vmmlaq_s32(p1,    w3, vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(y0_b), vreinterpretq_s64_s8(y1_b))));
                sumi1 = vmlaq_s32(sumi1, p1, vcombine_s32(vdup_n_s32(1 + 2 * (int32_t) (sb0 >> 4)), vdup_n_s32(1 + 2 * (int32_t) (sb1 >> 4))));

                q2_0 += 4;
                q2_1 += 4;
                q8_0 += 32;
                q8_1 += 32;
            }

            const float dx0 = GGML_CPU_FP16_TO_FP32(vx0[i].d);
            const float dx1 = GGML_CPU_FP16_TO_FP32(vx1[i].d);
            const float dy0 = vy0[i].d;
            const float dy1 = vy1[i].d;
            const float32x4_t d_v = vld1q_f32(((const float[4]) { dx0 * dy0, dx0 * dy1, dx1 * dy0, dx1 * dy1 }));
            vfsum = vfmaq_f32(vfsum, vcvtq_f32_s32(vaddq_s32(sumi0, sumi1)), d_v);
        }

        vfsum = vmulq_n_f32(vfsum, 0.125f);
        const float32x4_t sumv_rot = vextq_f32(vfsum, vfsum, 2);
        const float32x4_t sumv_out = vzip1q_f32(vfsum, sumv_rot);

        vst1_f32(s,      vget_low_f32(sumv_out));
        vst1_f32(s + bs, vget_high_f32(sumv_out));
        return;
    }
#endif

    ggml_int8x16x4_t q2u;
    ggml_int8x16x4_t q2s;
    ggml_int8x16x4_t q8b;

    int32x4x4_t scales32;

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;
        const uint8x8_t scales8 = vld1_u8(x[i].scales);
        const uint8x8_t scales_l = vand_u8(scales8, vdup_n_u8(0xf));
        const uint8x8_t scales_h = vshr_n_u8(scales8, 4);
        uint8x16_t scales = vcombine_u8(vzip1_u8(scales_l, scales_h), vzip2_u8(scales_l, scales_h));
        scales = vaddq_u8(vshlq_n_u8(scales, 1), vdupq_n_u8(1));
        const uint16x8_t scales1 = vmovl_u8(vget_low_u8(scales));
        const uint16x8_t scales2 = vmovl_u8(vget_high_u8(scales));
        scales32.val[0] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(scales1)));
        scales32.val[1] = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(scales1)));
        scales32.val[2] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(scales2)));
        scales32.val[3] = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(scales2)));
        int32x4_t sumi = vdupq_n_s32(0);
        for (int ib64 = 0; ib64 < QK_K/64; ++ib64) {
            q8b = ggml_vld1q_s8_x4(q8); q8 += 64;
            q2u.val[0] = vcombine_s8(vld1_s8((const void *)(iq2xs_grid + (q2[0] & 511))), vld1_s8((const void *)(iq2xs_grid + (q2[1] & 511))));
            q2u.val[1] = vcombine_s8(vld1_s8((const void *)(iq2xs_grid + (q2[2] & 511))), vld1_s8((const void *)(iq2xs_grid + (q2[3] & 511))));
            q2u.val[2] = vcombine_s8(vld1_s8((const void *)(iq2xs_grid + (q2[4] & 511))), vld1_s8((const void *)(iq2xs_grid + (q2[5] & 511))));
            q2u.val[3] = vcombine_s8(vld1_s8((const void *)(iq2xs_grid + (q2[6] & 511))), vld1_s8((const void *)(iq2xs_grid + (q2[7] & 511))));
            q2s.val[0] = vcombine_s8(vld1_s8((const void *)(signs64 + (q2[0] >> 9))), vld1_s8((const void *)(signs64 + (q2[1] >> 9))));
            q2s.val[1] = vcombine_s8(vld1_s8((const void *)(signs64 + (q2[2] >> 9))), vld1_s8((const void *)(signs64 + (q2[3] >> 9))));
            q2s.val[2] = vcombine_s8(vld1_s8((const void *)(signs64 + (q2[4] >> 9))), vld1_s8((const void *)(signs64 + (q2[5] >> 9))));
            q2s.val[3] = vcombine_s8(vld1_s8((const void *)(signs64 + (q2[6] >> 9))), vld1_s8((const void *)(signs64 + (q2[7] >> 9))));
            q2u.val[0] = vmulq_s8(q2u.val[0], q2s.val[0]);
            q2u.val[1] = vmulq_s8(q2u.val[1], q2s.val[1]);
            q2u.val[2] = vmulq_s8(q2u.val[2], q2s.val[2]);
            q2u.val[3] = vmulq_s8(q2u.val[3], q2s.val[3]);
            const int32x4_t p1 = ggml_vdotq_s32(vdupq_n_s32(0), q2u.val[0], q8b.val[0]);
            const int32x4_t p2 = ggml_vdotq_s32(vdupq_n_s32(0), q2u.val[1], q8b.val[1]);
            const int32x4_t p3 = ggml_vdotq_s32(vdupq_n_s32(0), q2u.val[2], q8b.val[2]);
            const int32x4_t p4 = ggml_vdotq_s32(vdupq_n_s32(0), q2u.val[3], q8b.val[3]);
            const int32x4_t p = vpaddq_s32(vpaddq_s32(p1, p2), vpaddq_s32(p3, p4));
            sumi = vmlaq_s32(sumi, p, scales32.val[ib64]);
            q2 += 8;
        }
        sumf += d*vaddvq_s32(sumi);
    }
    *s = 0.125f * sumf;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_iq2_xs_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_iq2_s_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__ARM_NEON)

    static const uint8_t k_mask2[16] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80};
    const uint8x16_t mask2 = vld1q_u8(k_mask2);
    const uint8x16_t m1    = vdupq_n_u8(1);
    const int32x4_t  vzero = vdupq_n_s32(0);

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_iq2_s * GGML_RESTRICT vx0 = vx;
        const block_iq2_s * GGML_RESTRICT vx1 = (const block_iq2_s *) ((const uint8_t *) vx + bx);
        const block_q8_K  * GGML_RESTRICT vy0 = vy;
        const block_q8_K  * GGML_RESTRICT vy1 = (const block_q8_K  *) ((const uint8_t *) vy + by);

        static const uint8_t k_sign_tbl[64] = {
            0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4,
            1, 1, 1, 1, 1, 1, 1, 1, 5, 5, 5, 5, 5, 5, 5, 5,
            2, 2, 2, 2, 2, 2, 2, 2, 6, 6, 6, 6, 6, 6, 6, 6,
            3, 3, 3, 3, 3, 3, 3, 3, 7, 7, 7, 7, 7, 7, 7, 7,
        };
        const uint8x16_t st0 = vld1q_u8(k_sign_tbl +  0);
        const uint8x16_t st1 = vld1q_u8(k_sign_tbl + 16);
        const uint8x16_t st2 = vld1q_u8(k_sign_tbl + 32);
        const uint8x16_t st3 = vld1q_u8(k_sign_tbl + 48);

        float32x4_t vfsum = vdupq_n_f32(0.0f);

        for (int i = 0; i < nb; ++i) {
            const uint8_t * GGML_RESTRICT qs0 = vx0[i].qs;
            const uint8_t * GGML_RESTRICT qs1 = vx1[i].qs;
            const uint8_t * GGML_RESTRICT qh0 = vx0[i].qh;
            const uint8_t * GGML_RESTRICT qh1 = vx1[i].qh;
            const uint8_t * GGML_RESTRICT sg0 = vx0[i].qs + QK_K / 8;
            const uint8_t * GGML_RESTRICT sg1 = vx1[i].qs + QK_K / 8;
            const int8_t  * GGML_RESTRICT q8_0 = vy0[i].qs;
            const int8_t  * GGML_RESTRICT q8_1 = vy1[i].qs;

            int32x4_t sumi0 = vzero;
            int32x4_t sumi1 = vzero;

            for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                const uint32_t h0  = qh0[ib32];
                const uint32_t h1  = qh1[ib32];
                const uint8_t  sb0 = vx0[i].scales[ib32];
                const uint8_t  sb1 = vx1[i].scales[ib32];

                const int8x16_t y0_a = vld1q_s8(q8_0 +  0);
                const int8x16_t y1_a = vld1q_s8(q8_1 +  0);
                const int8x16_t y0_b = vld1q_s8(q8_0 + 16);
                const int8x16_t y1_b = vld1q_s8(q8_1 + 16);

                uint32_t sg0_w, sg1_w;
                memcpy(&sg0_w, sg0, sizeof(sg0_w));
                memcpy(&sg1_w, sg1, sizeof(sg1_w));
                const uint32x2_t sg_pair = vset_lane_u32(sg1_w, vdup_n_u32(sg0_w), 1);
                const uint8x16_t sgv     = vreinterpretq_u8_u32(vcombine_u32(sg_pair, sg_pair));

                const int8x16_t g0 = vcombine_s8(
                    vld1_s8((const int8_t *) (iq2s_grid + (qs0[0] | ((h0 << 8) & 0x300u)))),
                    vld1_s8((const int8_t *) (iq2s_grid + (qs1[0] | ((h1 << 8) & 0x300u)))));
                const int8x16_t g1 = vcombine_s8(
                    vld1_s8((const int8_t *) (iq2s_grid + (qs0[1] | ((h0 << 6) & 0x300u)))),
                    vld1_s8((const int8_t *) (iq2s_grid + (qs1[1] | ((h1 << 6) & 0x300u)))));
                const int8x16_t g2 = vcombine_s8(
                    vld1_s8((const int8_t *) (iq2s_grid + (qs0[2] | ((h0 << 4) & 0x300u)))),
                    vld1_s8((const int8_t *) (iq2s_grid + (qs1[2] | ((h1 << 4) & 0x300u)))));
                const int8x16_t g3 = vcombine_s8(
                    vld1_s8((const int8_t *) (iq2s_grid + (qs0[3] | ((h0 << 2) & 0x300u)))),
                    vld1_s8((const int8_t *) (iq2s_grid + (qs1[3] | ((h1 << 2) & 0x300u)))));

                const int8x16_t w0 = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8(sgv, st0), mask2), m1)), g0);
                const int8x16_t w1 = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8(sgv, st1), mask2), m1)), g1);
                const int8x16_t w2 = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8(sgv, st2), mask2), m1)), g2);
                const int8x16_t w3 = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8(sgv, st3), mask2), m1)), g3);

                int32x4_t p0 = vmmlaq_s32(vzero, w0, vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(y0_a), vreinterpretq_s64_s8(y1_a))));
                p0           = vmmlaq_s32(p0,    w1, vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(y0_a), vreinterpretq_s64_s8(y1_a))));
                sumi0 = vmlaq_s32(sumi0, p0, vcombine_s32(vdup_n_s32(1 + 2 * (int32_t) (sb0 & 0xFu)), vdup_n_s32(1 + 2 * (int32_t) (sb1 & 0xFu))));

                int32x4_t p1 = vmmlaq_s32(vzero, w2, vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(y0_b), vreinterpretq_s64_s8(y1_b))));
                p1           = vmmlaq_s32(p1,    w3, vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(y0_b), vreinterpretq_s64_s8(y1_b))));
                sumi1 = vmlaq_s32(sumi1, p1, vcombine_s32(vdup_n_s32(1 + 2 * (int32_t) (sb0 >> 4)), vdup_n_s32(1 + 2 * (int32_t) (sb1 >> 4))));

                qs0 += 4;
                qs1 += 4;
                sg0 += 4;
                sg1 += 4;
                q8_0 += 32;
                q8_1 += 32;
            }

            const float dx0 = GGML_CPU_FP16_TO_FP32(vx0[i].d);
            const float dx1 = GGML_CPU_FP16_TO_FP32(vx1[i].d);
            const float dy0 = vy0[i].d;
            const float dy1 = vy1[i].d;
            const float32x4_t d_v = vld1q_f32(((const float[4]) { dx0 * dy0, dx0 * dy1, dx1 * dy0, dx1 * dy1 }));
            vfsum = vfmaq_f32(vfsum, vcvtq_f32_s32(vaddq_s32(sumi0, sumi1)), d_v);
        }

        vfsum = vmulq_n_f32(vfsum, 0.125f);
        const float32x4_t sumv_rot = vextq_f32(vfsum, vfsum, 2);
        const float32x4_t sumv_out = vzip1q_f32(vfsum, sumv_rot);

        vst1_f32(s,      vget_low_f32(sumv_out));
        vst1_f32(s + bs, vget_high_f32(sumv_out));
        return;
    }
#endif

    static const uint8_t k_mask1[32] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
                                        0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03
    };

    const ggml_uint8x16x2_t mask1 = ggml_vld1q_u8_x2(k_mask1);

    ggml_int8x16x4_t q2s;
    ggml_int8x16x4_t q8b;

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {

        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;

        const uint8_t * GGML_RESTRICT qs    = x[i].qs;
        const uint8_t * GGML_RESTRICT qh    = x[i].qh;
        const uint8_t * GGML_RESTRICT signs = x[i].qs + QK_K / 8;
        const int8_t  * GGML_RESTRICT q8    = y[i].qs;

        const uint8x8_t scales8  = vld1_u8(x[i].scales);
        const uint8x8_t scales_l = vand_u8(scales8, vdup_n_u8(0xf));
        const uint8x8_t scales_h = vshr_n_u8(scales8, 4);
        uint8x16_t scales = vcombine_u8(vzip1_u8(scales_l, scales_h), vzip2_u8(scales_l, scales_h));
        scales = vaddq_u8(vshlq_n_u8(scales, 1), m1);
        const uint16x8_t sc16_0 = vmovl_u8(vget_low_u8(scales));
        const uint16x8_t sc16_1 = vmovl_u8(vget_high_u8(scales));
        const int32x4_t sc32[4] = {
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc16_0))),
            vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sc16_0))),
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sc16_1))),
            vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sc16_1))),
        };

        int32x4_t sumi = vzero;
        for (int ib64 = 0; ib64 < QK_K / 64; ++ib64) {
            q8b = ggml_vld1q_s8_x4(q8); q8 += 64;
            const uint32_t h0 = qh[2 * ib64 + 0];
            const uint32_t h1 = qh[2 * ib64 + 1];
            q2s.val[0] = vcombine_s8(vld1_s8((const int8_t *)(iq2s_grid + (qs[0] | ((h0 << 8) & 0x300u)))),
                                     vld1_s8((const int8_t *)(iq2s_grid + (qs[1] | ((h0 << 6) & 0x300u)))));
            q2s.val[1] = vcombine_s8(vld1_s8((const int8_t *)(iq2s_grid + (qs[2] | ((h0 << 4) & 0x300u)))),
                                     vld1_s8((const int8_t *)(iq2s_grid + (qs[3] | ((h0 << 2) & 0x300u)))));
            q2s.val[2] = vcombine_s8(vld1_s8((const int8_t *)(iq2s_grid + (qs[4] | ((h1 << 8) & 0x300u)))),
                                     vld1_s8((const int8_t *)(iq2s_grid + (qs[5] | ((h1 << 6) & 0x300u)))));
            q2s.val[3] = vcombine_s8(vld1_s8((const int8_t *)(iq2s_grid + (qs[6] | ((h1 << 4) & 0x300u)))),
                                     vld1_s8((const int8_t *)(iq2s_grid + (qs[7] | ((h1 << 2) & 0x300u)))));
            qs += 8;

            uint32_t sw0, sw1;
            memcpy(&sw0, signs + 0, sizeof(sw0));
            memcpy(&sw1, signs + 4, sizeof(sw1));
            signs += 8;

            const uint8x16_t sv0 = vreinterpretq_u8_u32(vdupq_n_u32(sw0));
            const uint8x16_t sv1 = vreinterpretq_u8_u32(vdupq_n_u32(sw1));
            const uint8x16_t s0  = vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8(sv0, mask1.val[0]), mask2), m1);
            const uint8x16_t s1  = vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8(sv0, mask1.val[1]), mask2), m1);
            const uint8x16_t s2  = vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8(sv1, mask1.val[0]), mask2), m1);
            const uint8x16_t s3  = vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8(sv1, mask1.val[1]), mask2), m1);

            const int32x4_t p1 = ggml_vdotq_s32(vzero, vmulq_s8(vreinterpretq_s8_u8(s0), q2s.val[0]), q8b.val[0]);
            const int32x4_t p2 = ggml_vdotq_s32(vzero, vmulq_s8(vreinterpretq_s8_u8(s1), q2s.val[1]), q8b.val[1]);
            const int32x4_t p3 = ggml_vdotq_s32(vzero, vmulq_s8(vreinterpretq_s8_u8(s2), q2s.val[2]), q8b.val[2]);
            const int32x4_t p4 = ggml_vdotq_s32(vzero, vmulq_s8(vreinterpretq_s8_u8(s3), q2s.val[3]), q8b.val[3]);
            const int32x4_t p  = vpaddq_s32(vpaddq_s32(p1, p2), vpaddq_s32(p3, p4));
            sumi = vmlaq_s32(sumi, p, sc32[ib64]);
        }
        sumf += d * vaddvq_s32(sumi);
    }

    *s = 0.125f * sumf;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_iq2_s_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif

}

void ggml_vec_dot_iq3_xxs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq3_xxs * GGML_RESTRICT x = vx;
    const block_q8_K    * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__ARM_NEON)

    const uint64_t * signs64 = (const uint64_t *)keven_signs_q2xs;

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_iq3_xxs * GGML_RESTRICT vx0 = vx;
        const block_iq3_xxs * GGML_RESTRICT vx1 = (const block_iq3_xxs *) ((const uint8_t *) vx + bx);
        const block_q8_K    * GGML_RESTRICT vy0 = vy;
        const block_q8_K    * GGML_RESTRICT vy1 = (const block_q8_K    *) ((const uint8_t *) vy + by);

        const int32x4_t vzero = vdupq_n_s32(0);
        float32x4_t     vfsum = vdupq_n_f32(0.0f);

        for (int i = 0; i < nb; ++i) {
            const uint8_t * GGML_RESTRICT q3_0  = vx0[i].qs;
            const uint8_t * GGML_RESTRICT q3_1  = vx1[i].qs;
            const uint8_t * GGML_RESTRICT gas0  = vx0[i].qs + QK_K / 4;
            const uint8_t * GGML_RESTRICT gas1  = vx1[i].qs + QK_K / 4;
            const int8_t  * GGML_RESTRICT q8_0  = vy0[i].qs;
            const int8_t  * GGML_RESTRICT q8_1  = vy1[i].qs;

            int32x4_t sumi0 = vzero;
            int32x4_t sumi1 = vzero;

            for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                uint32_t aux0, aux1;
                memcpy(&aux0, gas0, sizeof(aux0)); gas0 += sizeof(aux0);
                memcpy(&aux1, gas1, sizeof(aux1)); gas1 += sizeof(aux1);

                const int64x2_t y0_a = vreinterpretq_s64_s8(vld1q_s8(q8_0 +  0));
                const int64x2_t y1_a = vreinterpretq_s64_s8(vld1q_s8(q8_1 +  0));
                const int64x2_t y0_b = vreinterpretq_s64_s8(vld1q_s8(q8_0 + 16));
                const int64x2_t y1_b = vreinterpretq_s64_s8(vld1q_s8(q8_1 + 16));

                const uint32x4_t g0 = ggml_vld1q_u32(iq3xxs_grid[q3_0[0]], iq3xxs_grid[q3_0[1]], iq3xxs_grid[q3_1[0]], iq3xxs_grid[q3_1[1]]);
                const uint32x4_t g1 = ggml_vld1q_u32(iq3xxs_grid[q3_0[2]], iq3xxs_grid[q3_0[3]], iq3xxs_grid[q3_1[2]], iq3xxs_grid[q3_1[3]]);
                const uint32x4_t g2 = ggml_vld1q_u32(iq3xxs_grid[q3_0[4]], iq3xxs_grid[q3_0[5]], iq3xxs_grid[q3_1[4]], iq3xxs_grid[q3_1[5]]);
                const uint32x4_t g3 = ggml_vld1q_u32(iq3xxs_grid[q3_0[6]], iq3xxs_grid[q3_0[7]], iq3xxs_grid[q3_1[6]], iq3xxs_grid[q3_1[7]]);

                const int8x16_t w0 = vmulq_s8(vcombine_s8(vld1_s8((const int8_t *) (signs64 + ((aux0 >>  0) & 127))),
                                                          vld1_s8((const int8_t *) (signs64 + ((aux1 >>  0) & 127)))),
                                              vreinterpretq_s8_u32(g0));
                const int8x16_t w1 = vmulq_s8(vcombine_s8(vld1_s8((const int8_t *) (signs64 + ((aux0 >>  7) & 127))),
                                                          vld1_s8((const int8_t *) (signs64 + ((aux1 >>  7) & 127)))),
                                              vreinterpretq_s8_u32(g1));
                const int8x16_t w2 = vmulq_s8(vcombine_s8(vld1_s8((const int8_t *) (signs64 + ((aux0 >> 14) & 127))),
                                                          vld1_s8((const int8_t *) (signs64 + ((aux1 >> 14) & 127)))),
                                              vreinterpretq_s8_u32(g2));
                const int8x16_t w3 = vmulq_s8(vcombine_s8(vld1_s8((const int8_t *) (signs64 + ((aux0 >> 21) & 127))),
                                                          vld1_s8((const int8_t *) (signs64 + ((aux1 >> 21) & 127)))),
                                              vreinterpretq_s8_u32(g3));

                int32x4_t p0 = vmmlaq_s32(vzero, w0, vreinterpretq_s8_s64(vtrn1q_s64(y0_a, y1_a)));
                p0           = vmmlaq_s32(p0,    w1, vreinterpretq_s8_s64(vtrn2q_s64(y0_a, y1_a)));
                int32x4_t p1 = vmmlaq_s32(vzero, w2, vreinterpretq_s8_s64(vtrn1q_s64(y0_b, y1_b)));
                p1           = vmmlaq_s32(p1,    w3, vreinterpretq_s8_s64(vtrn2q_s64(y0_b, y1_b)));

                const int32x4_t vls = vcombine_s32(vdup_n_s32(1 + 2 * (int32_t) (aux0 >> 28)),
                                                   vdup_n_s32(1 + 2 * (int32_t) (aux1 >> 28)));
                if (ib32 & 1) {
                    sumi1 = vmlaq_s32(sumi1, vaddq_s32(p0, p1), vls);
                } else {
                    sumi0 = vmlaq_s32(sumi0, vaddq_s32(p0, p1), vls);
                }

                q3_0 += 8;
                q3_1 += 8;
                q8_0 += 32;
                q8_1 += 32;
            }

            const float dx0 = GGML_CPU_FP16_TO_FP32(vx0[i].d);
            const float dx1 = GGML_CPU_FP16_TO_FP32(vx1[i].d);
            const float dy0 = vy0[i].d;
            const float dy1 = vy1[i].d;
            const float32x4_t d_v = vld1q_f32(((const float[4]) { dx0 * dy0, dx0 * dy1, dx1 * dy0, dx1 * dy1 }));
            vfsum = vfmaq_f32(vfsum, vcvtq_f32_s32(vaddq_s32(sumi0, sumi1)), d_v);
        }

        vfsum = vmulq_n_f32(vfsum, 0.25f);
        const float32x4_t sumv_rot = vextq_f32(vfsum, vfsum, 2);
        const float32x4_t sumv_out = vzip1q_f32(vfsum, sumv_rot);

        vst1_f32(s,      vget_low_f32(sumv_out));
        vst1_f32(s + bs, vget_high_f32(sumv_out));
        return;
    }
#endif

    uint32_t aux32[2];

    ggml_int8x16x4_t q3s;
    ggml_int8x16x4_t q8b;

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT q3 = x[i].qs;
        const uint8_t * GGML_RESTRICT gas = x[i].qs + QK_K/4;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;
        float sumf1 = 0, sumf2 = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            q8b = ggml_vld1q_s8_x4(q8); q8 += 64;
            memcpy(aux32, gas, 2*sizeof(uint32_t)); gas += 2*sizeof(uint32_t);
            const uint32x4_t aux32x4_0 = ggml_vld1q_u32(iq3xxs_grid[q3[ 0]], iq3xxs_grid[q3[ 1]], iq3xxs_grid[q3[ 2]], iq3xxs_grid[q3[ 3]]);
            const uint32x4_t aux32x4_1 = ggml_vld1q_u32(iq3xxs_grid[q3[ 4]], iq3xxs_grid[q3[ 5]], iq3xxs_grid[q3[ 6]], iq3xxs_grid[q3[ 7]]);
            const uint32x4_t aux32x4_2 = ggml_vld1q_u32(iq3xxs_grid[q3[ 8]], iq3xxs_grid[q3[ 9]], iq3xxs_grid[q3[10]], iq3xxs_grid[q3[11]]);
            const uint32x4_t aux32x4_3 = ggml_vld1q_u32(iq3xxs_grid[q3[12]], iq3xxs_grid[q3[13]], iq3xxs_grid[q3[14]], iq3xxs_grid[q3[15]]);
            q3 += 16;
            q3s.val[0] = vcombine_s8(vld1_s8((const void *)(signs64 + ((aux32[0] >>  0) & 127))), vld1_s8((const void *)(signs64 + ((aux32[0] >>  7) & 127))));
            q3s.val[1] = vcombine_s8(vld1_s8((const void *)(signs64 + ((aux32[0] >> 14) & 127))), vld1_s8((const void *)(signs64 + ((aux32[0] >> 21) & 127))));
            q3s.val[2] = vcombine_s8(vld1_s8((const void *)(signs64 + ((aux32[1] >>  0) & 127))), vld1_s8((const void *)(signs64 + ((aux32[1] >>  7) & 127))));
            q3s.val[3] = vcombine_s8(vld1_s8((const void *)(signs64 + ((aux32[1] >> 14) & 127))), vld1_s8((const void *)(signs64 + ((aux32[1] >> 21) & 127))));
            q3s.val[0] = vmulq_s8(q3s.val[0], vreinterpretq_s8_u32(aux32x4_0));
            q3s.val[1] = vmulq_s8(q3s.val[1], vreinterpretq_s8_u32(aux32x4_1));
            q3s.val[2] = vmulq_s8(q3s.val[2], vreinterpretq_s8_u32(aux32x4_2));
            q3s.val[3] = vmulq_s8(q3s.val[3], vreinterpretq_s8_u32(aux32x4_3));
            const int32x4_t p1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q3s.val[0], q8b.val[0]), q3s.val[1], q8b.val[1]);
            const int32x4_t p2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q3s.val[2], q8b.val[2]), q3s.val[3], q8b.val[3]);
            sumf1 += vaddvq_s32(p1) * (0.5f + (aux32[0] >> 28));
            sumf2 += vaddvq_s32(p2) * (0.5f + (aux32[1] >> 28));
        }
        sumf += d*(sumf1 + sumf2);
    }
    *s = 0.5f * sumf;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_iq3_xxs_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_iq3_s_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq3_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__ARM_NEON)

    static const uint8_t k_mask2[16] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80};
    const uint8x16_t mask2 = vld1q_u8(k_mask2);
    const uint8x16_t m1    = vdupq_n_u8(1);
    const int32x4_t  vzero = vdupq_n_s32(0);

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_iq3_s * GGML_RESTRICT vx0 = vx;
        const block_iq3_s * GGML_RESTRICT vx1 = (const block_iq3_s *) ((const uint8_t *) vx + bx);
        const block_q8_K  * GGML_RESTRICT vy0 = vy;
        const block_q8_K  * GGML_RESTRICT vy1 = (const block_q8_K  *) ((const uint8_t *) vy + by);

        static const uint8_t k_sign_tbl[64] = {
            0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4,
            1, 1, 1, 1, 1, 1, 1, 1, 5, 5, 5, 5, 5, 5, 5, 5,
            2, 2, 2, 2, 2, 2, 2, 2, 6, 6, 6, 6, 6, 6, 6, 6,
            3, 3, 3, 3, 3, 3, 3, 3, 7, 7, 7, 7, 7, 7, 7, 7,
        };
        const uint8x16_t st0 = vld1q_u8(k_sign_tbl +  0);
        const uint8x16_t st1 = vld1q_u8(k_sign_tbl + 16);
        const uint8x16_t st2 = vld1q_u8(k_sign_tbl + 32);
        const uint8x16_t st3 = vld1q_u8(k_sign_tbl + 48);

        float32x4_t vfsum = vdupq_n_f32(0.0f);

        for (int i = 0; i < nb; ++i) {
            const uint8_t * GGML_RESTRICT qs0  = vx0[i].qs;
            const uint8_t * GGML_RESTRICT qs1  = vx1[i].qs;
            const uint8_t * GGML_RESTRICT qh0  = vx0[i].qh;
            const uint8_t * GGML_RESTRICT qh1  = vx1[i].qh;
            const uint8_t * GGML_RESTRICT sg0  = vx0[i].signs;
            const uint8_t * GGML_RESTRICT sg1  = vx1[i].signs;
            const int8_t  * GGML_RESTRICT q8_0 = vy0[i].qs;
            const int8_t  * GGML_RESTRICT q8_1 = vy1[i].qs;

            int32x4_t sumi0 = vzero;
            int32x4_t sumi1 = vzero;

            for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                const uint32_t h0  = qh0[ib32];
                const uint32_t h1  = qh1[ib32];
                const uint8_t  sb0 = vx0[i].scales[ib32 >> 1];
                const uint8_t  sb1 = vx1[i].scales[ib32 >> 1];

                const int64x2_t y0_a = vreinterpretq_s64_s8(vld1q_s8(q8_0 +  0));
                const int64x2_t y1_a = vreinterpretq_s64_s8(vld1q_s8(q8_1 +  0));
                const int64x2_t y0_b = vreinterpretq_s64_s8(vld1q_s8(q8_0 + 16));
                const int64x2_t y1_b = vreinterpretq_s64_s8(vld1q_s8(q8_1 + 16));

                uint32_t sg0_w, sg1_w;
                memcpy(&sg0_w, sg0, sizeof(sg0_w));
                memcpy(&sg1_w, sg1, sizeof(sg1_w));
                const uint32x2_t sg_pair = vset_lane_u32(sg1_w, vdup_n_u32(sg0_w), 1);
                const uint8x16_t sgv     = vreinterpretq_u8_u32(vcombine_u32(sg_pair, sg_pair));

                const uint32x4_t g0 = ggml_vld1q_u32(
                    iq3s_grid[qs0[0] | ((h0 << 8) & 256u)], iq3s_grid[qs0[1] | ((h0 << 7) & 256u)],
                    iq3s_grid[qs1[0] | ((h1 << 8) & 256u)], iq3s_grid[qs1[1] | ((h1 << 7) & 256u)]);
                const uint32x4_t g1 = ggml_vld1q_u32(
                    iq3s_grid[qs0[2] | ((h0 << 6) & 256u)], iq3s_grid[qs0[3] | ((h0 << 5) & 256u)],
                    iq3s_grid[qs1[2] | ((h1 << 6) & 256u)], iq3s_grid[qs1[3] | ((h1 << 5) & 256u)]);
                const uint32x4_t g2 = ggml_vld1q_u32(
                    iq3s_grid[qs0[4] | ((h0 << 4) & 256u)], iq3s_grid[qs0[5] | ((h0 << 3) & 256u)],
                    iq3s_grid[qs1[4] | ((h1 << 4) & 256u)], iq3s_grid[qs1[5] | ((h1 << 3) & 256u)]);
                const uint32x4_t g3 = ggml_vld1q_u32(
                    iq3s_grid[qs0[6] | ((h0 << 2) & 256u)], iq3s_grid[qs0[7] | ((h0 << 1) & 256u)],
                    iq3s_grid[qs1[6] | ((h1 << 2) & 256u)], iq3s_grid[qs1[7] | ((h1 << 1) & 256u)]);

                const int8x16_t w0 = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8(sgv, st0), mask2), m1)), vreinterpretq_s8_u32(g0));
                const int8x16_t w1 = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8(sgv, st1), mask2), m1)), vreinterpretq_s8_u32(g1));
                const int8x16_t w2 = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8(sgv, st2), mask2), m1)), vreinterpretq_s8_u32(g2));
                const int8x16_t w3 = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8(sgv, st3), mask2), m1)), vreinterpretq_s8_u32(g3));

                int32x4_t p0 = vmmlaq_s32(vzero, w0, vreinterpretq_s8_s64(vtrn1q_s64(y0_a, y1_a)));
                p0           = vmmlaq_s32(p0,    w1, vreinterpretq_s8_s64(vtrn2q_s64(y0_a, y1_a)));
                int32x4_t p1 = vmmlaq_s32(vzero, w2, vreinterpretq_s8_s64(vtrn1q_s64(y0_b, y1_b)));
                p1           = vmmlaq_s32(p1,    w3, vreinterpretq_s8_s64(vtrn2q_s64(y0_b, y1_b)));

                const int32_t ls0 = (ib32 & 1) ? (1 + 2 * (int32_t) (sb0 >> 4)) : (1 + 2 * (int32_t) (sb0 & 0xFu));
                const int32_t ls1 = (ib32 & 1) ? (1 + 2 * (int32_t) (sb1 >> 4)) : (1 + 2 * (int32_t) (sb1 & 0xFu));
                const int32x4_t vls = vcombine_s32(vdup_n_s32(ls0), vdup_n_s32(ls1));
                if (ib32 & 1) {
                    sumi1 = vmlaq_s32(sumi1, vaddq_s32(p0, p1), vls);
                } else {
                    sumi0 = vmlaq_s32(sumi0, vaddq_s32(p0, p1), vls);
                }

                qs0  += 8;
                qs1  += 8;
                sg0  += 4;
                sg1  += 4;
                q8_0 += 32;
                q8_1 += 32;
            }

            const float dx0 = GGML_CPU_FP16_TO_FP32(vx0[i].d);
            const float dx1 = GGML_CPU_FP16_TO_FP32(vx1[i].d);
            const float dy0 = vy0[i].d;
            const float dy1 = vy1[i].d;
            const float32x4_t d_v = vld1q_f32(((const float[4]) { dx0 * dy0, dx0 * dy1, dx1 * dy0, dx1 * dy1 }));
            vfsum = vfmaq_f32(vfsum, vcvtq_f32_s32(vaddq_s32(sumi0, sumi1)), d_v);
        }

        const float32x4_t sumv_rot = vextq_f32(vfsum, vfsum, 2);
        const float32x4_t sumv_out = vzip1q_f32(vfsum, sumv_rot);

        vst1_f32(s,      vget_low_f32(sumv_out));
        vst1_f32(s + bs, vget_high_f32(sumv_out));
        return;
    }
#endif

    typedef union {
        uint16x8_t vec_index;
        uint16_t   index[8];
    } vec_index_t;

    static const uint8_t k_mask1[32] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
                                        0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03
    };

    static const int16_t k_shift[8] = {8, 7, 6, 5, 4, 3, 2, 1};

    const ggml_uint8x16x2_t mask1 = ggml_vld1q_u8_x2(k_mask1);

    const int16x8_t  hshift = vld1q_s16(k_shift);
    const uint16x8_t m256   = vdupq_n_u16(256);

    ggml_int8x16x4_t q3s;
    ggml_int8x16x4_t q8b;
    vec_index_t idx;

    uint32_t scales32[2];
    const uint8_t * scales8 = (const uint8_t *)scales32;

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT qs    = x[i].qs;
        const uint8_t * GGML_RESTRICT qh    = x[i].qh;
        const uint8_t * GGML_RESTRICT signs = x[i].signs;
        const int8_t  * GGML_RESTRICT q8    = y[i].qs;

        memcpy(scales32, x[i].scales, 4);
        scales32[1] = (((scales32[0] >> 4) & 0x0f0f0f0f) << 1) | 0x01010101;
        scales32[0] = ((scales32[0] & 0x0f0f0f0f) << 1) | 0x01010101;

        int32x4_t acc = vzero;
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            q8b = ggml_vld1q_s8_x4(q8); q8 += 64;

            const uint8x16_t idx_l = vld1q_u8(qs); qs += 16;
            idx.vec_index = vorrq_u16(vmovl_u8(vget_low_u8 (idx_l)), vandq_u16(vshlq_u16(vdupq_n_u16(qh[ib32+0]), hshift), m256));
            const uint32x4_t aux32x4_0 = ggml_vld1q_u32(iq3s_grid[idx.index[0]], iq3s_grid[idx.index[1]],
                                                        iq3s_grid[idx.index[2]], iq3s_grid[idx.index[3]]);
            const uint32x4_t aux32x4_1 = ggml_vld1q_u32(iq3s_grid[idx.index[4]], iq3s_grid[idx.index[5]],
                                                        iq3s_grid[idx.index[6]], iq3s_grid[idx.index[7]]);
            idx.vec_index = vorrq_u16(vmovl_u8(vget_high_u8(idx_l)), vandq_u16(vshlq_u16(vdupq_n_u16(qh[ib32+1]), hshift), m256));
            const uint32x4_t aux32x4_2 = ggml_vld1q_u32(iq3s_grid[idx.index[0]], iq3s_grid[idx.index[1]],
                                                        iq3s_grid[idx.index[2]], iq3s_grid[idx.index[3]]);
            const uint32x4_t aux32x4_3 = ggml_vld1q_u32(iq3s_grid[idx.index[4]], iq3s_grid[idx.index[5]],
                                                        iq3s_grid[idx.index[6]], iq3s_grid[idx.index[7]]);

            uint32_t s0_w, s1_w;
            memcpy(&s0_w, signs + 0, sizeof(s0_w));
            memcpy(&s1_w, signs + 4, sizeof(s1_w));
            signs += 8;

            const uint8x16_t sv0 = vreinterpretq_u8_u32(vdupq_n_u32(s0_w));
            const uint8x16_t sv1 = vreinterpretq_u8_u32(vdupq_n_u32(s1_w));

            q3s.val[0] = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8(sv0, mask1.val[0]), mask2), m1)), vreinterpretq_s8_u32(aux32x4_0));
            q3s.val[1] = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8(sv0, mask1.val[1]), mask2), m1)), vreinterpretq_s8_u32(aux32x4_1));
            q3s.val[2] = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8(sv1, mask1.val[0]), mask2), m1)), vreinterpretq_s8_u32(aux32x4_2));
            q3s.val[3] = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(vtstq_u8(ggml_vqtbl1q_u8(sv1, mask1.val[1]), mask2), m1)), vreinterpretq_s8_u32(aux32x4_3));

            const int32x4_t p1 = ggml_vdotq_s32(ggml_vdotq_s32(vzero, q3s.val[0], q8b.val[0]), q3s.val[1], q8b.val[1]);
            const int32x4_t p2 = ggml_vdotq_s32(ggml_vdotq_s32(vzero, q3s.val[2], q8b.val[2]), q3s.val[3], q8b.val[3]);

            const int32x4_t p12 = vpaddq_s32(p1, p2);
            const int32x4_t scv = vcombine_s32(vdup_n_s32((int32_t) scales8[ib32/2+0]), vdup_n_s32((int32_t) scales8[ib32/2+4]));
            acc = vmlaq_s32(acc, p12, scv);
        }
        sumf += d * vaddvq_s32(acc);
    }
    *s = sumf;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_iq3_s_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_iq1_s_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq1_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined __ARM_NEON

    const uint16x8_t m7_u16  = vdupq_n_u16(7);
    const int16x8_t  one_s16 = vdupq_n_s16(1);

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_iq1_s * GGML_RESTRICT vx0 = vx;
        const block_iq1_s * GGML_RESTRICT vx1 = (const block_iq1_s *) ((const uint8_t *) vx + bx);
        const block_q8_K  * GGML_RESTRICT vy0 = vy;
        const block_q8_K  * GGML_RESTRICT vy1 = (const block_q8_K  *) ((const uint8_t *) vy + by);

        const int32x4_t vzero = vdupq_n_s32(0);
        float32x4_t     vfsum = vdupq_n_f32(0.0f);

        for (int i = 0; i < nb; ++i) {
            const uint8_t  * GGML_RESTRICT qs0  = vx0[i].qs;
            const uint8_t  * GGML_RESTRICT qs1  = vx1[i].qs;
            const uint16_t * GGML_RESTRICT qh0  = vx0[i].qh;
            const uint16_t * GGML_RESTRICT qh1  = vx1[i].qh;
            const int8_t   * GGML_RESTRICT q8_0 = vy0[i].qs;
            const int8_t   * GGML_RESTRICT q8_1 = vy1[i].qs;

            const uint16x8_t qh0_v = vld1q_u16(qh0);
            const uint16x8_t qh1_v = vld1q_u16(qh1);
            const int16x8_t  ls0_v = vaddq_s16(vreinterpretq_s16_u16(vshlq_n_u16(vandq_u16(vshrq_n_u16(qh0_v, 12), m7_u16), 1)), one_s16);
            const int16x8_t  ls1_v = vaddq_s16(vreinterpretq_s16_u16(vshlq_n_u16(vandq_u16(vshrq_n_u16(qh1_v, 12), m7_u16), 1)), one_s16);
            const int16x8_t  dl0_v = vbslq_s16(vcltzq_s16(vreinterpretq_s16_u16(qh0_v)), vnegq_s16(ls0_v), ls0_v);
            const int16x8_t  dl1_v = vbslq_s16(vcltzq_s16(vreinterpretq_s16_u16(qh1_v)), vnegq_s16(ls1_v), ls1_v);

            const int16x8_t bs0_v = vpaddq_s16(vld1q_s16(vy0[i].bsums), vld1q_s16(vy0[i].bsums + 8));
            const int16x8_t bs1_v = vpaddq_s16(vld1q_s16(vy1[i].bsums), vld1q_s16(vy1[i].bsums + 8));

            const int32x4_t d00  = vmlal_s16(vmull_s16(vget_low_s16(dl0_v), vget_low_s16(bs0_v)), vget_high_s16(dl0_v), vget_high_s16(bs0_v));
            const int32x4_t d01  = vmlal_s16(vmull_s16(vget_low_s16(dl0_v), vget_low_s16(bs1_v)), vget_high_s16(dl0_v), vget_high_s16(bs1_v));
            const int32x4_t d10  = vmlal_s16(vmull_s16(vget_low_s16(dl1_v), vget_low_s16(bs0_v)), vget_high_s16(dl1_v), vget_high_s16(bs0_v));
            const int32x4_t d11  = vmlal_s16(vmull_s16(vget_low_s16(dl1_v), vget_low_s16(bs1_v)), vget_high_s16(dl1_v), vget_high_s16(bs1_v));
            const int32x4_t sumd = vpaddq_s32(vpaddq_s32(d00, d01), vpaddq_s32(d10, d11));

            int32x4_t sumi0 = vzero;
            int32x4_t sumi1 = vzero;

            for (int ib = 0; ib < QK_K / 32; ++ib) {
                const uint32_t h0 = qh0[ib];
                const uint32_t h1 = qh1[ib];

                const int64x2_t y0_a = vreinterpretq_s64_s8(vld1q_s8(q8_0 +  0));
                const int64x2_t y1_a = vreinterpretq_s64_s8(vld1q_s8(q8_1 +  0));
                const int64x2_t y0_b = vreinterpretq_s64_s8(vld1q_s8(q8_0 + 16));
                const int64x2_t y1_b = vreinterpretq_s64_s8(vld1q_s8(q8_1 + 16));

                const int8x16_t w0 = vcombine_s8(
                    vld1_s8((const int8_t *) (iq1s_grid + (qs0[0] | ((h0 << 8) & 0x700u)))),
                    vld1_s8((const int8_t *) (iq1s_grid + (qs1[0] | ((h1 << 8) & 0x700u)))));
                const int8x16_t w1 = vcombine_s8(
                    vld1_s8((const int8_t *) (iq1s_grid + (qs0[1] | ((h0 << 5) & 0x700u)))),
                    vld1_s8((const int8_t *) (iq1s_grid + (qs1[1] | ((h1 << 5) & 0x700u)))));
                const int8x16_t w2 = vcombine_s8(
                    vld1_s8((const int8_t *) (iq1s_grid + (qs0[2] | ((h0 << 2) & 0x700u)))),
                    vld1_s8((const int8_t *) (iq1s_grid + (qs1[2] | ((h1 << 2) & 0x700u)))));
                const int8x16_t w3 = vcombine_s8(
                    vld1_s8((const int8_t *) (iq1s_grid + (qs0[3] | ((h0 >> 1) & 0x700u)))),
                    vld1_s8((const int8_t *) (iq1s_grid + (qs1[3] | ((h1 >> 1) & 0x700u)))));

                int32x4_t p0 = vmmlaq_s32(vzero, w0, vreinterpretq_s8_s64(vtrn1q_s64(y0_a, y1_a)));
                p0           = vmmlaq_s32(p0,    w1, vreinterpretq_s8_s64(vtrn2q_s64(y0_a, y1_a)));
                int32x4_t p1 = vmmlaq_s32(vzero, w2, vreinterpretq_s8_s64(vtrn1q_s64(y0_b, y1_b)));
                p1           = vmmlaq_s32(p1,    w3, vreinterpretq_s8_s64(vtrn2q_s64(y0_b, y1_b)));

                const int32x4_t vls = vcombine_s32(
                    vdup_n_s32(2 * (int32_t) ((h0 >> 12) & 7u) + 1),
                    vdup_n_s32(2 * (int32_t) ((h1 >> 12) & 7u) + 1));
                sumi0 = vmlaq_s32(sumi0, p0, vls);
                sumi1 = vmlaq_s32(sumi1, p1, vls);

                qs0  += 4;
                qs1  += 4;
                q8_0 += 32;
                q8_1 += 32;
            }

            const float dx0 = GGML_CPU_FP16_TO_FP32(vx0[i].d);
            const float dx1 = GGML_CPU_FP16_TO_FP32(vx1[i].d);
            const float dy0 = vy0[i].d;
            const float dy1 = vy1[i].d;
            const float32x4_t d_v = vld1q_f32(((const float[4]) { dx0 * dy0, dx0 * dy1, dx1 * dy0, dx1 * dy1 }));
            const float32x4_t blk = vfmaq_n_f32(vcvtq_f32_s32(vaddq_s32(sumi0, sumi1)), vcvtq_f32_s32(sumd), IQ1S_DELTA);
            vfsum = vfmaq_f32(vfsum, blk, d_v);
        }

        const float32x4_t sumv_rot = vextq_f32(vfsum, vfsum, 2);
        const float32x4_t sumv_out = vzip1q_f32(vfsum, sumv_rot);

        vst1_f32(s,      vget_low_f32(sumv_out));
        vst1_f32(s + bs, vget_high_f32(sumv_out));
        return;
    }
#endif

    ggml_int8x16x4_t q1b;
    ggml_int8x16x4_t q8b;

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint16_t * qh = x[i].qh;

        const uint16x8_t qh_v  = vld1q_u16(qh);
        const int16x8_t  ls_v  = vaddq_s16(vreinterpretq_s16_u16(vshlq_n_u16(vandq_u16(vshrq_n_u16(qh_v, 12), m7_u16), 1)), one_s16);
        const int16x8_t  dl_v  = vbslq_s16(vcltzq_s16(vreinterpretq_s16_u16(qh_v)), vnegq_s16(ls_v), ls_v);
        const int16x8_t  bs_v  = vpaddq_s16(vld1q_s16(y[i].bsums), vld1q_s16(y[i].bsums + 8));
        const int32_t    sumi3 = vaddvq_s32(vmlal_s16(vmull_s16(vget_low_s16(dl_v), vget_low_s16(bs_v)), vget_high_s16(dl_v), vget_high_s16(bs_v)));

        int32x4_t sumi0 = vdupq_n_s32(0);
        int32x4_t sumi1 = vdupq_n_s32(0);

        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const uint32_t h0 = qh[ib + 0];
            const uint32_t h1 = qh[ib + 1];

            q1b.val[0] = vcombine_s8(vld1_s8((const int8_t *)(iq1s_grid + (qs[0] | ((h0 << 8) & 0x700)))),
                                     vld1_s8((const int8_t *)(iq1s_grid + (qs[1] | ((h0 << 5) & 0x700)))));
            q1b.val[1] = vcombine_s8(vld1_s8((const int8_t *)(iq1s_grid + (qs[2] | ((h0 << 2) & 0x700)))),
                                     vld1_s8((const int8_t *)(iq1s_grid + (qs[3] | ((h0 >> 1) & 0x700)))));
            q1b.val[2] = vcombine_s8(vld1_s8((const int8_t *)(iq1s_grid + (qs[4] | ((h1 << 8) & 0x700)))),
                                     vld1_s8((const int8_t *)(iq1s_grid + (qs[5] | ((h1 << 5) & 0x700)))));
            q1b.val[3] = vcombine_s8(vld1_s8((const int8_t *)(iq1s_grid + (qs[6] | ((h1 << 2) & 0x700)))),
                                     vld1_s8((const int8_t *)(iq1s_grid + (qs[7] | ((h1 >> 1) & 0x700)))));
            qs += 8;

            q8b = ggml_vld1q_s8_x4(q8); q8 += 64;

            const int32x4_t p1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q1b.val[0], q8b.val[0]), q1b.val[1], q8b.val[1]);
            const int32x4_t p2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q1b.val[2], q8b.val[2]), q1b.val[3], q8b.val[3]);

            sumi0 = vmlaq_n_s32(sumi0, p1, 2 * (int32_t)((h0 >> 12) & 7u) + 1);
            sumi1 = vmlaq_n_s32(sumi1, p2, 2 * (int32_t)((h1 >> 12) & 7u) + 1);
        }

        sumf += y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d) * ((float) vaddvq_s32(vaddq_s32(sumi0, sumi1)) + IQ1S_DELTA * (float) sumi3);
    }

    *s = sumf;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_iq1_s_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_iq1_m_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq1_m * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    iq1m_scale_t scale;

#if defined __ARM_NEON
    const int32x4_t mask  = vdupq_n_s32(0x7);
    const int32x4_t mone  = vdupq_n_s32(1);
    const int32x4_t mzero = vdupq_n_s32(0);

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_iq1_m * GGML_RESTRICT vx0 = vx;
        const block_iq1_m * GGML_RESTRICT vx1 = (const block_iq1_m *) ((const uint8_t *) vx + bx);
        const block_q8_K  * GGML_RESTRICT vy0 = vy;
        const block_q8_K  * GGML_RESTRICT vy1 = (const block_q8_K  *) ((const uint8_t *) vy + by);

        static const int8_t k_delta16[4][16] = {
            { +1,+1,+1,+1,+1,+1,+1,+1, +1,+1,+1,+1,+1,+1,+1,+1 },
            { -1,-1,-1,-1,-1,-1,-1,-1, +1,+1,+1,+1,+1,+1,+1,+1 },
            { +1,+1,+1,+1,+1,+1,+1,+1, -1,-1,-1,-1,-1,-1,-1,-1 },
            { -1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1 },
        };
        float32x4_t vfsum = vdupq_n_f32(0.0f);

        for (int i = 0; i < nb; ++i) {
            const uint8_t  * GGML_RESTRICT qs0  = vx0[i].qs;
            const uint8_t  * GGML_RESTRICT qs1  = vx1[i].qs;
            const uint8_t  * GGML_RESTRICT qh0  = vx0[i].qh;
            const uint8_t  * GGML_RESTRICT qh1  = vx1[i].qh;
            const uint16_t * GGML_RESTRICT sc0  = (const uint16_t *) vx0[i].scales;
            const uint16_t * GGML_RESTRICT sc1  = (const uint16_t *) vx1[i].scales;
            const int8_t   * GGML_RESTRICT q8_0 = vy0[i].qs;
            const int8_t   * GGML_RESTRICT q8_1 = vy1[i].qs;

            iq1m_scale_t scale0, scale1;
            scale0.u16 = (sc0[0] >> 12) | ((sc0[1] >> 8) & 0x00f0) | ((sc0[2] >> 4) & 0x0f00) | (sc0[3] & 0xf000);
            scale1.u16 = (sc1[0] >> 12) | ((sc1[1] >> 8) & 0x00f0) | ((sc1[2] >> 4) & 0x0f00) | (sc1[3] & 0xf000);

            int32x4_t sumi1a = mzero;
            int32x4_t sumi1b = mzero;
            int32x4_t sumi2a = mzero;
            int32x4_t sumi2b = mzero;

            for (int ib = 0; ib < QK_K / 64; ++ib) {
                uint32_t s0_pack = sc0[ib];
                uint32_t s1_pack = sc1[ib];

                for (int k = 0; k < 4; ++k) {
                    const uint32_t h0 = qh0[k];
                    const uint32_t h1 = qh1[k];

                    const int64x2_t y0 = vreinterpretq_s64_s8(vld1q_s8(q8_0));
                    const int64x2_t y1 = vreinterpretq_s64_s8(vld1q_s8(q8_1));
                    const int8x16_t a0 = vreinterpretq_s8_s64(vtrn1q_s64(y0, y1));
                    const int8x16_t a1 = vreinterpretq_s8_s64(vtrn2q_s64(y0, y1));

                    const int8x16_t w0 = vcombine_s8(
                        vld1_s8((const int8_t *) (iq1s_grid + (qs0[2 * k + 0] | ((h0 << 8) & 0x700u)))),
                        vld1_s8((const int8_t *) (iq1s_grid + (qs1[2 * k + 0] | ((h1 << 8) & 0x700u)))));
                    const int8x16_t w1 = vcombine_s8(
                        vld1_s8((const int8_t *) (iq1s_grid + (qs0[2 * k + 1] | ((h0 << 4) & 0x700u)))),
                        vld1_s8((const int8_t *) (iq1s_grid + (qs1[2 * k + 1] | ((h1 << 4) & 0x700u)))));

                    const int8x16_t d0 = vld1q_s8(k_delta16[((h0 >> 3) & 1u) | ((h1 >> 2) & 2u)]);
                    const int8x16_t d1 = vld1q_s8(k_delta16[((h0 >> 7) & 1u) | ((h1 >> 6) & 2u)]);

                    const int32x4_t p  = vmmlaq_s32(vmmlaq_s32(mzero, w0, a0), w1, a1);
                    const int32x4_t pd = vmmlaq_s32(vmmlaq_s32(mzero, d0, a0), d1, a1);

                    const int32_t ls0 = 2 * (int32_t) (s0_pack & 7u) + 1;
                    const int32_t ls1 = 2 * (int32_t) (s1_pack & 7u) + 1;
                    s0_pack >>= 3;
                    s1_pack >>= 3;

                    const int32x4_t vls = vcombine_s32(vdup_n_s32(ls0), vdup_n_s32(ls1));
                    if (k & 1) {
                        sumi1b = vmlaq_s32(sumi1b, p,  vls);
                        sumi2b = vmlaq_s32(sumi2b, pd, vls);
                    } else {
                        sumi1a = vmlaq_s32(sumi1a, p,  vls);
                        sumi2a = vmlaq_s32(sumi2a, pd, vls);
                    }

                    q8_0 += 16;
                    q8_1 += 16;
                }

                qs0 += 8;
                qs1 += 8;
                qh0 += 4;
                qh1 += 4;
            }

            const float dx0 = GGML_CPU_FP16_TO_FP32(scale0.f16);
            const float dx1 = GGML_CPU_FP16_TO_FP32(scale1.f16);
            const float dy0 = vy0[i].d;
            const float dy1 = vy1[i].d;
            const float32x4_t d_v = vld1q_f32(((const float[4]) { dx0 * dy0, dx0 * dy1, dx1 * dy0, dx1 * dy1 }));
            const float32x4_t blk = vfmaq_n_f32(vcvtq_f32_s32(vaddq_s32(sumi1a, sumi1b)), vcvtq_f32_s32(vaddq_s32(sumi2a, sumi2b)), IQ1M_DELTA);
            vfsum = vfmaq_f32(vfsum, blk, d_v);
        }

        const float32x4_t sumv_rot = vextq_f32(vfsum, vfsum, 2);
        const float32x4_t sumv_out = vzip1q_f32(vfsum, sumv_rot);

        vst1_f32(s,      vget_low_f32(sumv_out));
        vst1_f32(s + bs, vget_high_f32(sumv_out));
        return;
    }
#endif

    ggml_int8x16x4_t deltas;
    deltas.val[0] = vcombine_s8(vdup_n_s8(+1), vdup_n_s8(+1));
    deltas.val[1] = vcombine_s8(vdup_n_s8(-1), vdup_n_s8(+1));
    deltas.val[2] = vcombine_s8(vdup_n_s8(+1), vdup_n_s8(-1));
    deltas.val[3] = vcombine_s8(vdup_n_s8(-1), vdup_n_s8(-1));

    ggml_int8x16x4_t q1b;
    ggml_int8x16x4_t q8b;

    uint32_t aux32;
    const uint8_t * aux8 = (const uint8_t *)&aux32;

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {

        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint8_t  * qh = x[i].qh;
        const uint16_t * sc = (const uint16_t *)x[i].scales;

        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);

        int32x4_t sumi1 = mzero;
        int32x4_t sumi2 = mzero;

        for (int ib = 0; ib < QK_K/32; ib += 2) {

            q1b.val[0] = vcombine_s8(vld1_s8((const int8_t *)(iq1s_grid + (qs[0] | ((qh[0] << 8) & 0x700)))),
                                     vld1_s8((const int8_t *)(iq1s_grid + (qs[1] | ((qh[0] << 4) & 0x700)))));
            q1b.val[1] = vcombine_s8(vld1_s8((const int8_t *)(iq1s_grid + (qs[2] | ((qh[1] << 8) & 0x700)))),
                                     vld1_s8((const int8_t *)(iq1s_grid + (qs[3] | ((qh[1] << 4) & 0x700)))));
            q1b.val[2] = vcombine_s8(vld1_s8((const int8_t *)(iq1s_grid + (qs[4] | ((qh[2] << 8) & 0x700)))),
                                     vld1_s8((const int8_t *)(iq1s_grid + (qs[5] | ((qh[2] << 4) & 0x700)))));
            q1b.val[3] = vcombine_s8(vld1_s8((const int8_t *)(iq1s_grid + (qs[6] | ((qh[3] << 8) & 0x700)))),
                                     vld1_s8((const int8_t *)(iq1s_grid + (qs[7] | ((qh[3] << 4) & 0x700)))));

            q8b = ggml_vld1q_s8_x4(q8); q8 += 64;

            const int32x4_t p1 = vpaddq_s32(ggml_vdotq_s32(mzero, q1b.val[0], q8b.val[0]), ggml_vdotq_s32(mzero, q1b.val[1], q8b.val[1]));
            const int32x4_t p2 = vpaddq_s32(ggml_vdotq_s32(mzero, q1b.val[2], q8b.val[2]), ggml_vdotq_s32(mzero, q1b.val[3], q8b.val[3]));
            const int32x4_t p12 = vpaddq_s32(p1, p2);

            const uint32_t * qh32 = (const uint32_t *)qh; // we are 4-byte aligned, so we can do that
            aux32 = ((qh32[0] >> 3) & 0x01010101) | ((qh32[0] >> 6) & 0x02020202);

            const int32x4_t p3 = vpaddq_s32(ggml_vdotq_s32(mzero, deltas.val[aux8[0]], q8b.val[0]), ggml_vdotq_s32(mzero, deltas.val[aux8[1]], q8b.val[1]));
            const int32x4_t p4 = vpaddq_s32(ggml_vdotq_s32(mzero, deltas.val[aux8[2]], q8b.val[2]), ggml_vdotq_s32(mzero, deltas.val[aux8[3]], q8b.val[3]));
            const int32x4_t p34 = vpaddq_s32(p3, p4);

            int32x4_t scales_4 = ggml_vld1q_u32(sc[ib/2] >> 0, sc[ib/2] >> 3, sc[ib/2] >> 6, sc[ib/2] >> 9);

            scales_4 = vaddq_s32(vshlq_n_s32(vandq_s32(scales_4, mask), 1), mone);

            sumi1 = vmlaq_s32(sumi1, scales_4, p12);
            sumi2 = vmlaq_s32(sumi2, scales_4, p34);

            qs += 8; qh += 4;

        }

        sumf += y[i].d * GGML_CPU_FP16_TO_FP32(scale.f16) * (vaddvq_s32(sumi1) + IQ1M_DELTA * vaddvq_s32(sumi2));
    }

    *s = sumf;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    UNUSED(scale);
    ggml_vec_dot_iq1_m_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_iq4_nl_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK4_NL == 0);
    static_assert(QK4_NL == QK8_0, "QK4_NL and QK8_0 must be the same");

    const block_iq4_nl * GGML_RESTRICT x = vx;
    const block_q8_0   * GGML_RESTRICT y = vy;

    const int nb = n / QK4_NL;

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_iq4_nl * GGML_RESTRICT vx0 = vx;
        const block_iq4_nl * GGML_RESTRICT vx1 = (const block_iq4_nl *) ((const uint8_t *) vx + bx);
        const block_q8_0   * GGML_RESTRICT vy0 = vy;
        const block_q8_0   * GGML_RESTRICT vy1 = (const block_q8_0   *) ((const uint8_t *) vy + by);

        const int8x16_t  values = vld1q_s8(kvalues_iq4nl);
        const uint8x16_t m4b    = vdupq_n_u8(0x0F);
        float32x4_t sumv0       = vdupq_n_f32(0.0f);
        float32x4_t sumv1       = vdupq_n_f32(0.0f);

        int i = 0;
        for (; i + 1 < nb; i += 2) {
            const block_iq4_nl * GGML_RESTRICT b_x0_0 = &vx0[i];
            const block_iq4_nl * GGML_RESTRICT b_x1_0 = &vx1[i];
            const block_q8_0   * GGML_RESTRICT b_y0_0 = &vy0[i];
            const block_q8_0   * GGML_RESTRICT b_y1_0 = &vy1[i];

            const block_iq4_nl * GGML_RESTRICT b_x0_1 = &vx0[i + 1];
            const block_iq4_nl * GGML_RESTRICT b_x1_1 = &vx1[i + 1];
            const block_q8_0   * GGML_RESTRICT b_y0_1 = &vy0[i + 1];
            const block_q8_0   * GGML_RESTRICT b_y1_1 = &vy1[i + 1];

            // Pre-zip packed 4-bit bytes before nibble unpack to halve x zip ops (4 -> 2 per block)
            const uint8x16_t v0_0 = vld1q_u8(b_x0_0->qs);
            const uint8x16_t v0_1 = vld1q_u8(b_x1_0->qs);
            const uint8x16_t u0_0 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(v0_0), vreinterpretq_u64_u8(v0_1)));
            const uint8x16_t u0_1 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(v0_0), vreinterpretq_u64_u8(v0_1)));

            const int8x16_t l0 = ggml_vqtbl1q_s8(values, vandq_u8  (u0_0, m4b));
            const int8x16_t l1 = ggml_vqtbl1q_s8(values, vandq_u8  (u0_1, m4b));
            const int8x16_t l2 = ggml_vqtbl1q_s8(values, vshrq_n_u8(u0_0, 4));
            const int8x16_t l3 = ggml_vqtbl1q_s8(values, vshrq_n_u8(u0_1, 4));

            const int8x16_t y0_l0 = vld1q_s8(b_y0_0->qs);
            const int8x16_t y0_h0 = vld1q_s8(b_y0_0->qs + 16);
            const int8x16_t y1_l0 = vld1q_s8(b_y1_0->qs);
            const int8x16_t y1_h0 = vld1q_s8(b_y1_0->qs + 16);

            const int8x16_t r0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_l0), vreinterpretq_s64_s8(y1_l0)));
            const int8x16_t r1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_l0), vreinterpretq_s64_s8(y1_l0)));
            const int8x16_t r2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_h0), vreinterpretq_s64_s8(y1_h0)));
            const int8x16_t r3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_h0), vreinterpretq_s64_s8(y1_h0)));

            int32x4_t acc0a = vmmlaq_s32(vdupq_n_s32(0), l0, r0);
            int32x4_t acc0b = vmmlaq_s32(vdupq_n_s32(0), l2, r2);
            acc0a = vmmlaq_s32(acc0a, l1, r1);
            acc0b = vmmlaq_s32(acc0b, l3, r3);
            const int32x4_t acc0 = vaddq_s32(acc0a, acc0b);

            const uint8x16_t v1_0 = vld1q_u8(b_x0_1->qs);
            const uint8x16_t v1_1 = vld1q_u8(b_x1_1->qs);
            const uint8x16_t u1_0 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(v1_0), vreinterpretq_u64_u8(v1_1)));
            const uint8x16_t u1_1 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(v1_0), vreinterpretq_u64_u8(v1_1)));

            const int8x16_t m0 = ggml_vqtbl1q_s8(values, vandq_u8  (u1_0, m4b));
            const int8x16_t m1 = ggml_vqtbl1q_s8(values, vandq_u8  (u1_1, m4b));
            const int8x16_t m2 = ggml_vqtbl1q_s8(values, vshrq_n_u8(u1_0, 4));
            const int8x16_t m3 = ggml_vqtbl1q_s8(values, vshrq_n_u8(u1_1, 4));

            const int8x16_t y0_l1 = vld1q_s8(b_y0_1->qs);
            const int8x16_t y0_h1 = vld1q_s8(b_y0_1->qs + 16);
            const int8x16_t y1_l1 = vld1q_s8(b_y1_1->qs);
            const int8x16_t y1_h1 = vld1q_s8(b_y1_1->qs + 16);

            const int8x16_t s0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_l1), vreinterpretq_s64_s8(y1_l1)));
            const int8x16_t s1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_l1), vreinterpretq_s64_s8(y1_l1)));
            const int8x16_t s2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_h1), vreinterpretq_s64_s8(y1_h1)));
            const int8x16_t s3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_h1), vreinterpretq_s64_s8(y1_h1)));

            int32x4_t acc1a = vmmlaq_s32(vdupq_n_s32(0), m0, s0);
            int32x4_t acc1b = vmmlaq_s32(vdupq_n_s32(0), m2, s2);
            acc1a = vmmlaq_s32(acc1a, m1, s1);
            acc1b = vmmlaq_s32(acc1b, m3, s3);
            const int32x4_t acc1 = vaddq_s32(acc1a, acc1b);

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            uint16x4_t hdx = vdup_n_u16(0);
            hdx = vld1_lane_u16(&b_x0_0->d, hdx, 0);
            hdx = vld1_lane_u16(&b_x1_0->d, hdx, 1);
            hdx = vld1_lane_u16(&b_x0_1->d, hdx, 2);
            hdx = vld1_lane_u16(&b_x1_1->d, hdx, 3);
            uint16x4_t hdy = vdup_n_u16(0);
            hdy = vld1_lane_u16(&b_y0_0->d, hdy, 0);
            hdy = vld1_lane_u16(&b_y1_0->d, hdy, 1);
            hdy = vld1_lane_u16(&b_y0_1->d, hdy, 2);
            hdy = vld1_lane_u16(&b_y1_1->d, hdy, 3);
            const float32x4_t fdx = vcvt_f32_f16(vreinterpret_f16_u16(hdx));
            const float32x4_t fdy = vcvt_f32_f16(vreinterpret_f16_u16(hdy));
            const float32x4_t scale0 = vmulq_f32(vzip1q_f32(fdx, fdx), vcombine_f32(vget_low_f32(fdy), vget_low_f32(fdy)));
            const float32x4_t scale1 = vmulq_f32(vzip2q_f32(fdx, fdx), vcombine_f32(vget_high_f32(fdy), vget_high_f32(fdy)));
#else
            const float dx0_0 = GGML_CPU_FP16_TO_FP32(b_x0_0->d);
            const float dx1_0 = GGML_CPU_FP16_TO_FP32(b_x1_0->d);
            const float dy0_0 = GGML_CPU_FP16_TO_FP32(b_y0_0->d);
            const float dy1_0 = GGML_CPU_FP16_TO_FP32(b_y1_0->d);
            const float32x2_t vdy0 = vset_lane_f32(dy1_0, vdup_n_f32(dy0_0), 1);
            const float32x4_t scale0 = vmulq_f32(vcombine_f32(vdup_n_f32(dx0_0), vdup_n_f32(dx1_0)), vcombine_f32(vdy0, vdy0));
            const float dx0_1 = GGML_CPU_FP16_TO_FP32(b_x0_1->d);
            const float dx1_1 = GGML_CPU_FP16_TO_FP32(b_x1_1->d);
            const float dy0_1 = GGML_CPU_FP16_TO_FP32(b_y0_1->d);
            const float dy1_1 = GGML_CPU_FP16_TO_FP32(b_y1_1->d);
            const float32x2_t vdy1 = vset_lane_f32(dy1_1, vdup_n_f32(dy0_1), 1);
            const float32x4_t scale1 = vmulq_f32(vcombine_f32(vdup_n_f32(dx0_1), vdup_n_f32(dx1_1)), vcombine_f32(vdy1, vdy1));
#endif
            sumv0 = vmlaq_f32(sumv0, vcvtq_f32_s32(acc0), scale0);
            sumv1 = vmlaq_f32(sumv1, vcvtq_f32_s32(acc1), scale1);
        }

        sumv0 = vaddq_f32(sumv0, sumv1);

        for (; i < nb; i++) {
            const block_iq4_nl * GGML_RESTRICT b_x0 = &vx0[i];
            const block_iq4_nl * GGML_RESTRICT b_x1 = &vx1[i];
            const block_q8_0   * GGML_RESTRICT b_y0 = &vy0[i];
            const block_q8_0   * GGML_RESTRICT b_y1 = &vy1[i];

            const uint8x16_t v0_0 = vld1q_u8(b_x0->qs);
            const uint8x16_t v0_1 = vld1q_u8(b_x1->qs);
            const uint8x16_t u0   = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(v0_0), vreinterpretq_u64_u8(v0_1)));
            const uint8x16_t u1   = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(v0_0), vreinterpretq_u64_u8(v0_1)));

            const int8x16_t l0 = ggml_vqtbl1q_s8(values, vandq_u8  (u0, m4b));
            const int8x16_t l1 = ggml_vqtbl1q_s8(values, vandq_u8  (u1, m4b));
            const int8x16_t l2 = ggml_vqtbl1q_s8(values, vshrq_n_u8(u0, 4));
            const int8x16_t l3 = ggml_vqtbl1q_s8(values, vshrq_n_u8(u1, 4));

            const int8x16_t y0_l = vld1q_s8(b_y0->qs);
            const int8x16_t y0_h = vld1q_s8(b_y0->qs + 16);
            const int8x16_t y1_l = vld1q_s8(b_y1->qs);
            const int8x16_t y1_h = vld1q_s8(b_y1->qs + 16);

            const int8x16_t r0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));
            const int8x16_t r1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));
            const int8x16_t r2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));
            const int8x16_t r3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));

            const float dx0 = GGML_CPU_FP16_TO_FP32(b_x0->d);
            const float dx1 = GGML_CPU_FP16_TO_FP32(b_x1->d);
            const float dy0 = GGML_CPU_FP16_TO_FP32(b_y0->d);
            const float dy1 = GGML_CPU_FP16_TO_FP32(b_y1->d);
            const float32x2_t vdy = vset_lane_f32(dy1, vdup_n_f32(dy0), 1);
            const float32x4_t scale = vmulq_f32(vcombine_f32(vdup_n_f32(dx0), vdup_n_f32(dx1)), vcombine_f32(vdy, vdy));

            int32x4_t acc_a = vmmlaq_s32(vdupq_n_s32(0), l0, r0);
            int32x4_t acc_b = vmmlaq_s32(vdupq_n_s32(0), l2, r2);
            acc_a = vmmlaq_s32(acc_a, l1, r1);
            acc_b = vmmlaq_s32(acc_b, l3, r3);
            sumv0 = vmlaq_f32(sumv0, vcvtq_f32_s32(vaddq_s32(acc_a, acc_b)), scale);
        }

        float32x4_t sumv_e = vextq_f32 (sumv0, sumv0, 2);
        float32x4_t sumv2  = vzip1q_f32(sumv0, sumv_e);
        vst1_f32(s,      vget_low_f32 (sumv2));
        vst1_f32(s + bs, vget_high_f32(sumv2));
        return;
    }
#endif

    int ib = 0;
    float sumf = 0;

#if defined __ARM_NEON
    const int8x16_t values = vld1q_s8(kvalues_iq4nl);
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    uint8x16x2_t q4bits;
    int8x16x4_t q4b;
    int8x16x4_t q8b;
    int32x4_t prod_1, prod_2;

    for (; ib + 1 < nb; ib += 2) {

        q4bits.val[0] = vld1q_u8(x[ib + 0].qs);
        q4bits.val[1] = vld1q_u8(x[ib + 1].qs);
        q8b.val[0]    = vld1q_s8(y[ib + 0].qs);
        q8b.val[1]    = vld1q_s8(y[ib + 0].qs + 16);
        q8b.val[2]    = vld1q_s8(y[ib + 1].qs);
        q8b.val[3]    = vld1q_s8(y[ib + 1].qs + 16);

        q4b.val[0] = ggml_vqtbl1q_s8(values, vandq_u8  (q4bits.val[0], m4b));
        q4b.val[1] = ggml_vqtbl1q_s8(values, vshrq_n_u8(q4bits.val[0], 4));
        q4b.val[2] = ggml_vqtbl1q_s8(values, vandq_u8  (q4bits.val[1], m4b));
        q4b.val[3] = ggml_vqtbl1q_s8(values, vshrq_n_u8(q4bits.val[1], 4));

        prod_1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q4b.val[0], q8b.val[0]), q4b.val[1], q8b.val[1]);
        prod_2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q4b.val[2], q8b.val[2]), q4b.val[3], q8b.val[3]);

        sumf +=
            GGML_CPU_FP16_TO_FP32(x[ib+0].d) * GGML_CPU_FP16_TO_FP32(y[ib + 0].d) * vaddvq_s32(prod_1) +
            GGML_CPU_FP16_TO_FP32(x[ib+1].d) * GGML_CPU_FP16_TO_FP32(y[ib + 1].d) * vaddvq_s32(prod_2);
    }

#endif
    for (; ib < nb; ++ib) {
        const float d = GGML_CPU_FP16_TO_FP32(y[ib].d)*GGML_CPU_FP16_TO_FP32(x[ib].d);
        int sumi1 = 0, sumi2 = 0;
        for (int j = 0; j < QK4_NL/2; ++j) {
            sumi1 += y[ib].qs[j+       0] * kvalues_iq4nl[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j+QK4_NL/2] * kvalues_iq4nl[x[ib].qs[j] >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

void ggml_vec_dot_iq4_xs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_K == 0);

    const block_iq4_xs * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_iq4_xs * GGML_RESTRICT vx0 = vx;
        const block_iq4_xs * GGML_RESTRICT vx1 = (const block_iq4_xs *) ((const uint8_t *) vx + bx);
        const block_q8_K   * GGML_RESTRICT vy0 = vy;
        const block_q8_K   * GGML_RESTRICT vy1 = (const block_q8_K   *) ((const uint8_t *) vy + by);

        const int8x16_t  values = vld1q_s8(kvalues_iq4nl);
        const uint8x16_t m4b    = vdupq_n_u8(0x0F);
        float32x4_t sumv0       = vdupq_n_f32(0.0f);

        for (int ibl = 0; ibl < nb; ++ibl) {
            const uint8_t * q4_0 = vx0[ibl].qs;
            const uint8_t * q4_1 = vx1[ibl].qs;
            const int8_t  * q8_0 = vy0[ibl].qs;
            const int8_t  * q8_1 = vy1[ibl].qs;
            uint16_t h0 = vx0[ibl].scales_h;
            uint16_t h1 = vx1[ibl].scales_h;

            int32x4_t sumi0 = vdupq_n_s32(0);
            int32x4_t sumi1 = vdupq_n_s32(0);
            for (int ib = 0; ib < QK_K / 64; ++ib) {
                const uint8_t sl0 = vx0[ibl].scales_l[ib];
                const uint8_t sl1 = vx1[ibl].scales_l[ib];
                const int32_t ls0_1 = ((sl0 & 0xf) | ((h0 << 4) & 0x30)) - 32;
                const int32_t ls0_2 = ((sl0 >>  4) | ((h0 << 2) & 0x30)) - 32;
                const int32_t ls1_1 = ((sl1 & 0xf) | ((h1 << 4) & 0x30)) - 32;
                const int32_t ls1_2 = ((sl1 >>  4) | ((h1 << 2) & 0x30)) - 32;
                h0 >>= 4;
                h1 >>= 4;

                const int32x4_t sc1 = vcombine_s32(vdup_n_s32(ls0_1), vdup_n_s32(ls1_1));
                const int32x4_t sc2 = vcombine_s32(vdup_n_s32(ls0_2), vdup_n_s32(ls1_2));

                // sub 0: pre-zip packed 4-bit bytes before nibble LUT (halves x zips)
                const uint8x16_t v0_0 = vld1q_u8(q4_0);
                const uint8x16_t v0_1 = vld1q_u8(q4_1);
                const uint8x16_t u0_0 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(v0_0), vreinterpretq_u64_u8(v0_1)));
                const uint8x16_t u0_1 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(v0_0), vreinterpretq_u64_u8(v0_1)));

                const int8x16_t l0 = ggml_vqtbl1q_s8(values, vandq_u8  (u0_0, m4b));
                const int8x16_t l1 = ggml_vqtbl1q_s8(values, vandq_u8  (u0_1, m4b));
                const int8x16_t l2 = ggml_vqtbl1q_s8(values, vshrq_n_u8(u0_0, 4));
                const int8x16_t l3 = ggml_vqtbl1q_s8(values, vshrq_n_u8(u0_1, 4));

                const int8x16_t y0_l0 = vld1q_s8(q8_0);
                const int8x16_t y0_h0 = vld1q_s8(q8_0 + 16);
                const int8x16_t y1_l0 = vld1q_s8(q8_1);
                const int8x16_t y1_h0 = vld1q_s8(q8_1 + 16);

                const int8x16_t r0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_l0), vreinterpretq_s64_s8(y1_l0)));
                const int8x16_t r1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_l0), vreinterpretq_s64_s8(y1_l0)));
                const int8x16_t r2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_h0), vreinterpretq_s64_s8(y1_h0)));
                const int8x16_t r3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_h0), vreinterpretq_s64_s8(y1_h0)));

                int32x4_t acc0a = vmmlaq_s32(vdupq_n_s32(0), l0, r0);
                int32x4_t acc0b = vmmlaq_s32(vdupq_n_s32(0), l2, r2);
                acc0a = vmmlaq_s32(acc0a, l1, r1);
                acc0b = vmmlaq_s32(acc0b, l3, r3);
                sumi0 = vmlaq_s32(sumi0, vaddq_s32(acc0a, acc0b), sc1);

                // sub 1
                const uint8x16_t v1_0 = vld1q_u8(q4_0 + 16); q4_0 += 32;
                const uint8x16_t v1_1 = vld1q_u8(q4_1 + 16); q4_1 += 32;
                const uint8x16_t u1_0 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(v1_0), vreinterpretq_u64_u8(v1_1)));
                const uint8x16_t u1_1 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(v1_0), vreinterpretq_u64_u8(v1_1)));

                const int8x16_t m0 = ggml_vqtbl1q_s8(values, vandq_u8  (u1_0, m4b));
                const int8x16_t m1 = ggml_vqtbl1q_s8(values, vandq_u8  (u1_1, m4b));
                const int8x16_t m2 = ggml_vqtbl1q_s8(values, vshrq_n_u8(u1_0, 4));
                const int8x16_t m3 = ggml_vqtbl1q_s8(values, vshrq_n_u8(u1_1, 4));

                const int8x16_t y0_l1 = vld1q_s8(q8_0 + 32);
                const int8x16_t y0_h1 = vld1q_s8(q8_0 + 48); q8_0 += 64;
                const int8x16_t y1_l1 = vld1q_s8(q8_1 + 32);
                const int8x16_t y1_h1 = vld1q_s8(q8_1 + 48); q8_1 += 64;

                const int8x16_t s0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_l1), vreinterpretq_s64_s8(y1_l1)));
                const int8x16_t s1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_l1), vreinterpretq_s64_s8(y1_l1)));
                const int8x16_t s2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_h1), vreinterpretq_s64_s8(y1_h1)));
                const int8x16_t s3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_h1), vreinterpretq_s64_s8(y1_h1)));

                int32x4_t acc1a = vmmlaq_s32(vdupq_n_s32(0), m0, s0);
                int32x4_t acc1b = vmmlaq_s32(vdupq_n_s32(0), m2, s2);
                acc1a = vmmlaq_s32(acc1a, m1, s1);
                acc1b = vmmlaq_s32(acc1b, m3, s3);
                sumi1 = vmlaq_s32(sumi1, vaddq_s32(acc1a, acc1b), sc2);
            }

            const int32x4_t sumi = vaddq_s32(sumi0, sumi1);
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            uint16x4_t hdx = vdup_n_u16(0);
            hdx = vld1_lane_u16(&vx0[ibl].d, hdx, 0);
            hdx = vld1_lane_u16(&vx1[ibl].d, hdx, 1);
            const float32x4_t fdx = vcvt_f32_f16(vreinterpret_f16_u16(hdx));
            const float32x2_t vdy = vset_lane_f32(vy1[ibl].d, vdup_n_f32(vy0[ibl].d), 1);
            const float32x4_t scale = vmulq_f32(vzip1q_f32(fdx, fdx), vcombine_f32(vdy, vdy));
#else
            const float dx0 = GGML_CPU_FP16_TO_FP32(vx0[ibl].d);
            const float dx1 = GGML_CPU_FP16_TO_FP32(vx1[ibl].d);
            const float32x2_t vdy = vset_lane_f32(vy1[ibl].d, vdup_n_f32(vy0[ibl].d), 1);
            const float32x4_t scale = vmulq_f32(vcombine_f32(vdup_n_f32(dx0), vdup_n_f32(dx1)), vcombine_f32(vdy, vdy));
#endif
            sumv0 = vmlaq_f32(sumv0, vcvtq_f32_s32(sumi), scale);
        }

        float32x4_t sumv1 = vextq_f32 (sumv0, sumv0, 2);
        float32x4_t sumv2 = vzip1q_f32(sumv0, sumv1);
        vst1_f32(s,      vget_low_f32 (sumv2));
        vst1_f32(s + bs, vget_high_f32(sumv2));
        return;
    }
#endif

#if defined __ARM_NEON
    const int8x16_t values = vld1q_s8(kvalues_iq4nl);
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    ggml_uint8x16x2_t q4bits;
    ggml_int8x16x4_t q4b;
    ggml_int8x16x4_t q8b;
    int32x4_t prod_1, prod_2;

    float sumf = 0;

    for (int ibl = 0; ibl < nb; ++ibl) {

        const int8_t  * q8 = y[ibl].qs;
        const uint8_t * q4 = x[ibl].qs;
        uint16_t h = x[ibl].scales_h;

        int sumi1 = 0, sumi2 = 0;
        for (int ib = 0; ib < QK_K/64; ++ib) {

            q4bits = ggml_vld1q_u8_x2(q4); q4 += 32;
            q8b    = ggml_vld1q_s8_x4(q8); q8 += 64;

            q4b.val[0] = ggml_vqtbl1q_s8(values, vandq_u8  (q4bits.val[0], m4b));
            q4b.val[1] = ggml_vqtbl1q_s8(values, vshrq_n_u8(q4bits.val[0], 4));
            q4b.val[2] = ggml_vqtbl1q_s8(values, vandq_u8  (q4bits.val[1], m4b));
            q4b.val[3] = ggml_vqtbl1q_s8(values, vshrq_n_u8(q4bits.val[1], 4));

            prod_1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q4b.val[0], q8b.val[0]), q4b.val[1], q8b.val[1]);
            prod_2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q4b.val[2], q8b.val[2]), q4b.val[3], q8b.val[3]);

            int ls1 = ((x[ibl].scales_l[ib] & 0xf) | ((h << 4) & 0x30)) - 32;
            int ls2 = ((x[ibl].scales_l[ib] >>  4) | ((h << 2) & 0x30)) - 32;
            h >>= 4;
            sumi1 += vaddvq_s32(prod_1) * ls1;
            sumi2 += vaddvq_s32(prod_2) * ls2;

        }

        sumf += GGML_CPU_FP16_TO_FP32(x[ibl].d) * y[ibl].d * (sumi1 + sumi2);
    }

    *s = sumf;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_iq4_xs_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)

void ggml_q4_0_i8mm_pack_rows(const void * GGML_RESTRICT x0v, const void * GGML_RESTRICT x1v, int nb, void * GGML_RESTRICT dst) {
    const block_q4_0 * GGML_RESTRICT x0 = x0v;
    const block_q4_0 * GGML_RESTRICT x1 = x1v;
    uint8_t * GGML_RESTRICT          d  = dst;

    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const int8x16_t  s8b = vdupq_n_s8(0x8);

    for (int i = 0; i < nb; i++, d += GGML_Q4_0_I8MM_PACK_BLOCK) {
        const uint8x16_t v0 = vld1q_u8(x0[i].qs);
        const uint8x16_t v1 = vld1q_u8(x1[i].qs);

        const int8x16_t x0_l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8  (v0, m4b)), s8b);
        const int8x16_t x0_h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v0, 4)),   s8b);
        const int8x16_t x1_l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8  (v1, m4b)), s8b);
        const int8x16_t x1_h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v1, 4)),   s8b);

        vst1q_s8((int8_t *) d +  0, vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x0_l), vreinterpretq_s64_s8(x1_l))));
        vst1q_s8((int8_t *) d + 16, vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x0_l), vreinterpretq_s64_s8(x1_l))));
        vst1q_s8((int8_t *) d + 32, vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x0_h), vreinterpretq_s64_s8(x1_h))));
        vst1q_s8((int8_t *) d + 48, vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x0_h), vreinterpretq_s64_s8(x1_h))));

        const float d0 = GGML_CPU_FP16_TO_FP32(x0[i].d);
        const float d1 = GGML_CPU_FP16_TO_FP32(x1[i].d);
        const float sc[4] = { d0, d0, d1, d1 };
        vst1q_f32((float *) (d + 64), vld1q_f32(sc));
    }
}

void ggml_q8_0_i8mm_pack_cols(const void * GGML_RESTRICT y0v, const void * GGML_RESTRICT y1v, int nb, void * GGML_RESTRICT dst) {
    const block_q8_0 * GGML_RESTRICT y0 = y0v;
    const block_q8_0 * GGML_RESTRICT y1 = y1v;
    uint8_t * GGML_RESTRICT          d  = dst;

    for (int i = 0; i < nb; i++, d += GGML_Q4_0_I8MM_PACK_BLOCK) {
        const int8x16_t y0_l = vld1q_s8(y0[i].qs);
        const int8x16_t y0_h = vld1q_s8(y0[i].qs + 16);
        const int8x16_t y1_l = vld1q_s8(y1[i].qs);
        const int8x16_t y1_h = vld1q_s8(y1[i].qs + 16);

        vst1q_s8((int8_t *) d +  0, vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l))));
        vst1q_s8((int8_t *) d + 16, vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l))));
        vst1q_s8((int8_t *) d + 32, vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h))));
        vst1q_s8((int8_t *) d + 48, vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h))));

        const float d0 = GGML_CPU_FP16_TO_FP32(y0[i].d);
        const float d1 = GGML_CPU_FP16_TO_FP32(y1[i].d);
        const float sc[4] = { d0, d1, d0, d1 };
        vst1q_f32((float *) (d + 64), vld1q_f32(sc));
    }
}

// RP row pairs x TP token pairs; each 2x2 lane accumulates fma(dx*dy, (float) dot, acc) block by block,
// the same operation sequence as the nrc == 2 path of ggml_vec_dot_q4_0_q8_0
static inline __attribute__((always_inline)) void ggml_gemm_q4_0_q8_0_i8mm_tile(
        int nb, const uint8_t * GGML_RESTRICT w, size_t ws, const uint8_t * GGML_RESTRICT a, size_t as,
        float * GGML_RESTRICT out, int ld, const int RP, const int TP) {
    float32x4_t acc[4][2];
    for (int r = 0; r < RP; r++) {
        for (int t = 0; t < TP; t++) {
            acc[r][t] = vdupq_n_f32(0.0f);
        }
    }

    for (int i = 0; i < nb; i++) {
        const size_t off = (size_t) i * GGML_Q4_0_I8MM_PACK_BLOCK;

        int8x16_t   b0[2], b1[2], b2[2], b3[2];
        float32x4_t dy[2];
        for (int t = 0; t < TP; t++) {
            const int8_t * p = (const int8_t *) (a + t*as + off);
            b0[t] = vld1q_s8(p +  0);
            b1[t] = vld1q_s8(p + 16);
            b2[t] = vld1q_s8(p + 32);
            b3[t] = vld1q_s8(p + 48);
            dy[t] = vld1q_f32((const float *) (p + 64));
        }
        for (int r = 0; r < RP; r++) {
            const int8_t *    p  = (const int8_t *) (w + r*ws + off);
            const int8x16_t   a0 = vld1q_s8(p +  0);
            const int8x16_t   a1 = vld1q_s8(p + 16);
            const int8x16_t   a2 = vld1q_s8(p + 32);
            const int8x16_t   a3 = vld1q_s8(p + 48);
            const float32x4_t dx = vld1q_f32((const float *) (p + 64));
            for (int t = 0; t < TP; t++) {
                int32x4_t s = vmmlaq_s32(vdupq_n_s32(0), a0, b0[t]);
                s = vmmlaq_s32(s, a1, b1[t]);
                s = vmmlaq_s32(s, a2, b2[t]);
                s = vmmlaq_s32(s, a3, b3[t]);
                acc[r][t] = vfmaq_f32(acc[r][t], vmulq_f32(dx, dy[t]), vcvtq_f32_s32(s));
            }
        }
    }

    // lanes: [r0 t0, r0 t1, r1 t0, r1 t1]
    for (int r = 0; r < RP; r++) {
        for (int t = 0; t < TP; t++) {
            float * o0 = out + (2*r + 0)*ld + 2*t;
            float * o1 = out + (2*r + 1)*ld + 2*t;
            vst1_f32(o0, vget_low_f32 (acc[r][t]));
            vst1_f32(o1, vget_high_f32(acc[r][t]));
        }
    }
}

void ggml_gemm_q4_0_q8_0_i8mm_packed(int nb, const void * GGML_RESTRICT wv, int n_rp, const void * GGML_RESTRICT av, int n_tp, float * GGML_RESTRICT out, int ld) {
    const uint8_t * w  = wv;
    const uint8_t * a  = av;
    const size_t    ps = (size_t) nb * GGML_Q4_0_I8MM_PACK_BLOCK;

    assert(n_rp >= 1 && n_rp <= 4);

    int t = 0;
    for (; t + 2 <= n_tp; t += 2) {
        switch (n_rp) {
            case 4: ggml_gemm_q4_0_q8_0_i8mm_tile(nb, w, ps, a + t*ps, ps, out + 2*t, ld, 4, 2); break;
            case 3: ggml_gemm_q4_0_q8_0_i8mm_tile(nb, w, ps, a + t*ps, ps, out + 2*t, ld, 3, 2); break;
            case 2: ggml_gemm_q4_0_q8_0_i8mm_tile(nb, w, ps, a + t*ps, ps, out + 2*t, ld, 2, 2); break;
            default: ggml_gemm_q4_0_q8_0_i8mm_tile(nb, w, ps, a + t*ps, ps, out + 2*t, ld, 1, 2); break;
        }
    }
    if (t < n_tp) {
        switch (n_rp) {
            case 4: ggml_gemm_q4_0_q8_0_i8mm_tile(nb, w, ps, a + t*ps, ps, out + 2*t, ld, 4, 1); break;
            case 3: ggml_gemm_q4_0_q8_0_i8mm_tile(nb, w, ps, a + t*ps, ps, out + 2*t, ld, 3, 1); break;
            case 2: ggml_gemm_q4_0_q8_0_i8mm_tile(nb, w, ps, a + t*ps, ps, out + 2*t, ld, 2, 1); break;
            default: ggml_gemm_q4_0_q8_0_i8mm_tile(nb, w, ps, a + t*ps, ps, out + 2*t, ld, 1, 1); break;
        }
    }
}


// IQ codebook rows unpacked to int8 for i8mm: per 32-block, int8 codes and two fp32 scales (one per 16 values)
static inline void ggml_iq_unpack32(enum ggml_type type, const void * GGML_RESTRICT row, int ib, int8_t * GGML_RESTRICT q, float * GGML_RESTRICT sc) {
    const uint64_t * signs64 = (const uint64_t *) keven_signs_q2xs;
    const int i = ib / 8;
    const int j = ib % 8;
    switch (type) {
        case GGML_TYPE_IQ2_XXS: {
            const block_iq2_xxs * x = (const block_iq2_xxs *) row + i;
            uint32_t aux32[2];
            memcpy(aux32, x->qs + 4*j, sizeof(aux32));
            const uint8_t * aux8 = (const uint8_t *) aux32;
            for (int l = 0; l < 4; ++l) {
                const int8x8_t g = vld1_s8((const int8_t *) (iq2xxs_grid + aux8[l]));
                const int8x8_t m = vld1_s8((const int8_t *) (signs64 + ((aux32[1] >> 7*l) & 127)));
                vst1_s8(q + 8*l, vmul_s8(g, m));
            }
            sc[0] = sc[1] = GGML_CPU_FP16_TO_FP32(x->d) * (0.5f + (aux32[1] >> 28)) * 0.25f;
        } break;
        case GGML_TYPE_IQ2_XS: {
            const block_iq2_xs * x = (const block_iq2_xs *) row + i;
            for (int l = 0; l < 4; ++l) {
                const uint16_t v = x->qs[4*j + l];
                const int8x8_t g = vld1_s8((const int8_t *) (iq2xs_grid + (v & 511)));
                const int8x8_t m = vld1_s8((const int8_t *) (signs64 + (v >> 9)));
                vst1_s8(q + 8*l, vmul_s8(g, m));
            }
            const float d = GGML_CPU_FP16_TO_FP32(x->d);
            sc[0] = d * (0.5f + (x->scales[j] & 0xf)) * 0.25f;
            sc[1] = d * (0.5f + (x->scales[j] >>  4)) * 0.25f;
        } break;
        case GGML_TYPE_IQ2_S: {
            const block_iq2_s * x = (const block_iq2_s *) row + i;
            const uint8_t * qs    = x->qs + 4*j;
            const uint8_t * signs = x->qs + QK_K/8 + 4*j;
            const uint8x8_t bits  = vcreate_u8(0x8040201008040201ULL);
            for (int l = 0; l < 4; ++l) {
                const int8x8_t g = vld1_s8((const int8_t *) (iq2s_grid + (qs[l] | (x->qh[j] << (8 - 2*l) & 0x300))));
                const int8x8_t m = vreinterpret_s8_u8(vtst_u8(vdup_n_u8(signs[l]), bits));
                vst1_s8(q + 8*l, vsub_s8(veor_s8(g, m), m));
            }
            const float d = GGML_CPU_FP16_TO_FP32(x->d);
            sc[0] = d * (0.5f + (x->scales[j] & 0xf)) * 0.25f;
            sc[1] = d * (0.5f + (x->scales[j] >>  4)) * 0.25f;
        } break;
        case GGML_TYPE_IQ3_XXS: {
            const block_iq3_xxs * x = (const block_iq3_xxs *) row + i;
            const uint8_t * qs = x->qs + 8*j;
            uint32_t aux32;
            memcpy(&aux32, x->qs + QK_K/4 + 4*j, sizeof(aux32));
            for (int l = 0; l < 4; ++l) {
                const uint32_t g2[2] = { iq3xxs_grid[qs[2*l + 0]], iq3xxs_grid[qs[2*l + 1]] };
                const int8x8_t g = vld1_s8((const int8_t *) g2);
                const int8x8_t m = vld1_s8((const int8_t *) (signs64 + ((aux32 >> 7*l) & 127)));
                vst1_s8(q + 8*l, vmul_s8(g, m));
            }
            sc[0] = sc[1] = GGML_CPU_FP16_TO_FP32(x->d) * (0.5f + (aux32 >> 28)) * 0.5f;
        } break;
        case GGML_TYPE_IQ1_S: {
            // y = dl * (grid + delta) with delta = +-1/8: store 8*grid + sign(delta), scale dl/8
            const block_iq1_s * x = (const block_iq1_s *) row + i;
            const uint8_t * qs = x->qs + 4*j;
            const uint16_t  qh = x->qh[j];
            const int8x8_t  dv = vdup_n_s8(qh & 0x8000 ? -1 : 1);
            for (int l = 0; l < 4; ++l) {
                const int8x8_t g = vld1_s8((const int8_t *) (iq1s_grid + (qs[l] | (((qh >> 3*l) & 7) << 8))));
                vst1_s8(q + 8*l, vadd_s8(vshl_n_s8(g, 3), dv));
            }
            sc[0] = sc[1] = GGML_CPU_FP16_TO_FP32(x->d) * (2*((qh >> 12) & 7) + 1) * 0.125f;
        } break;
        default:
            GGML_ABORT("unsupported type");
    }
}

bool ggml_iq_i8mm_type_supported(enum ggml_type type) {
    return type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S ||
           type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ1_S;
}

void ggml_iq_i8mm_pack_rows(enum ggml_type type, const void * GGML_RESTRICT x0, const void * GGML_RESTRICT x1, int nb, void * GGML_RESTRICT dst) {
    uint8_t * GGML_RESTRICT d = dst;
    int8_t q0[32], q1[32];
    float  s0[2], s1[2];
    for (int ib = 0; ib < nb; ib++, d += GGML_IQ_I8MM_PACK_BLOCK) {
        ggml_iq_unpack32(type, x0, ib, q0, s0);
        ggml_iq_unpack32(type, x1, ib, q1, s1);
        for (int h = 0; h < 2; h++) {
            const int64x2_t a = vreinterpretq_s64_s8(vld1q_s8(q0 + 16*h));
            const int64x2_t b = vreinterpretq_s64_s8(vld1q_s8(q1 + 16*h));
            vst1q_s8((int8_t *) d + 32*h +  0, vreinterpretq_s8_s64(vzip1q_s64(a, b)));
            vst1q_s8((int8_t *) d + 32*h + 16, vreinterpretq_s8_s64(vzip2q_s64(a, b)));
        }
        const float sc[8] = { s0[0], s0[0], s1[0], s1[0], s0[1], s0[1], s1[1], s1[1] };
        memcpy(d + 64, sc, sizeof(sc));
    }
}

void ggml_q8_K_i8mm_pack_cols(const void * GGML_RESTRICT y0v, const void * GGML_RESTRICT y1v, int nb, void * GGML_RESTRICT dst) {
    const block_q8_K * GGML_RESTRICT y0 = y0v;
    const block_q8_K * GGML_RESTRICT y1 = y1v;
    uint8_t * GGML_RESTRICT          d  = dst;

    for (int ib = 0; ib < nb; ib++, d += GGML_Q4_0_I8MM_PACK_BLOCK) {
        const int i = ib / 8;
        const int o = (ib % 8) * 32;
        for (int h = 0; h < 2; h++) {
            const int64x2_t a = vreinterpretq_s64_s8(vld1q_s8(y0[i].qs + o + 16*h));
            const int64x2_t b = vreinterpretq_s64_s8(vld1q_s8(y1[i].qs + o + 16*h));
            vst1q_s8((int8_t *) d + 32*h +  0, vreinterpretq_s8_s64(vzip1q_s64(a, b)));
            vst1q_s8((int8_t *) d + 32*h + 16, vreinterpretq_s8_s64(vzip2q_s64(a, b)));
        }
        const float sc[4] = { y0[i].d, y1[i].d, y0[i].d, y1[i].d };
        vst1q_f32((float *) (d + 64), vld1q_f32(sc));
    }
}

static inline __attribute__((always_inline)) void ggml_gemm_iq_q8_K_i8mm_tile(
        int nb, const uint8_t * GGML_RESTRICT w, size_t ws, const uint8_t * GGML_RESTRICT a, size_t as,
        float * GGML_RESTRICT out, int ld, const int RP, const int TP) {
    float32x4_t acc[4][2];
    for (int r = 0; r < RP; r++) {
        for (int t = 0; t < TP; t++) {
            acc[r][t] = vdupq_n_f32(0.0f);
        }
    }

    for (int i = 0; i < nb; i++) {
        int8x16_t   b0[2], b1[2], b2[2], b3[2];
        float32x4_t dy[2];
        for (int t = 0; t < TP; t++) {
            const int8_t * p = (const int8_t *) (a + t*as + (size_t) i * GGML_Q4_0_I8MM_PACK_BLOCK);
            b0[t] = vld1q_s8(p +  0);
            b1[t] = vld1q_s8(p + 16);
            b2[t] = vld1q_s8(p + 32);
            b3[t] = vld1q_s8(p + 48);
            dy[t] = vld1q_f32((const float *) (p + 64));
        }
        for (int r = 0; r < RP; r++) {
            const int8_t *    p   = (const int8_t *) (w + r*ws + (size_t) i * GGML_IQ_I8MM_PACK_BLOCK);
            const int8x16_t   a0  = vld1q_s8(p +  0);
            const int8x16_t   a1  = vld1q_s8(p + 16);
            const int8x16_t   a2  = vld1q_s8(p + 32);
            const int8x16_t   a3  = vld1q_s8(p + 48);
            const float32x4_t dxl = vld1q_f32((const float *) (p + 64));
            const float32x4_t dxh = vld1q_f32((const float *) (p + 80));
            for (int t = 0; t < TP; t++) {
                const int32x4_t sl = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a0, b0[t]), a1, b1[t]);
                const int32x4_t sh = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a2, b2[t]), a3, b3[t]);
                acc[r][t] = vfmaq_f32(acc[r][t], vmulq_f32(dxl, dy[t]), vcvtq_f32_s32(sl));
                acc[r][t] = vfmaq_f32(acc[r][t], vmulq_f32(dxh, dy[t]), vcvtq_f32_s32(sh));
            }
        }
    }

    for (int r = 0; r < RP; r++) {
        for (int t = 0; t < TP; t++) {
            vst1_f32(out + (2*r + 0)*ld + 2*t, vget_low_f32 (acc[r][t]));
            vst1_f32(out + (2*r + 1)*ld + 2*t, vget_high_f32(acc[r][t]));
        }
    }
}

void ggml_gemm_iq_q8_K_i8mm_packed(int nb, const void * GGML_RESTRICT wv, int n_rp, const void * GGML_RESTRICT av, int n_tp, float * GGML_RESTRICT out, int ld) {
    const uint8_t * w  = wv;
    const uint8_t * a  = av;
    const size_t    ws = (size_t) nb * GGML_IQ_I8MM_PACK_BLOCK;
    const size_t    as = (size_t) nb * GGML_Q4_0_I8MM_PACK_BLOCK;

    assert(n_rp >= 1 && n_rp <= 4);

    int t = 0;
    for (; t + 2 <= n_tp; t += 2) {
        switch (n_rp) {
            case 4: ggml_gemm_iq_q8_K_i8mm_tile(nb, w, ws, a + t*as, as, out + 2*t, ld, 4, 2); break;
            case 3: ggml_gemm_iq_q8_K_i8mm_tile(nb, w, ws, a + t*as, as, out + 2*t, ld, 3, 2); break;
            case 2: ggml_gemm_iq_q8_K_i8mm_tile(nb, w, ws, a + t*as, as, out + 2*t, ld, 2, 2); break;
            default: ggml_gemm_iq_q8_K_i8mm_tile(nb, w, ws, a + t*as, as, out + 2*t, ld, 1, 2); break;
        }
    }
    if (t < n_tp) {
        switch (n_rp) {
            case 4: ggml_gemm_iq_q8_K_i8mm_tile(nb, w, ws, a + t*as, as, out + 2*t, ld, 4, 1); break;
            case 3: ggml_gemm_iq_q8_K_i8mm_tile(nb, w, ws, a + t*as, as, out + 2*t, ld, 3, 1); break;
            case 2: ggml_gemm_iq_q8_K_i8mm_tile(nb, w, ws, a + t*as, as, out + 2*t, ld, 2, 1); break;
            default: ggml_gemm_iq_q8_K_i8mm_tile(nb, w, ws, a + t*as, as, out + 2*t, ld, 1, 1); break;
        }
    }
}

#endif // __aarch64__ && __ARM_FEATURE_MATMUL_INT8
