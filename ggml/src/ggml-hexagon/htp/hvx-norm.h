#ifndef HVX_NORM_H
#define HVX_NORM_H

#include <stdint.h>
#include "hvx-base.h"
#include "hvx-reduce.h"
#include "hvx-inverse.h"
#include "hvx-sqrt.h"
#include "hvx-repl.h"

static inline void hvx_fast_rms_norm_f32(const uint8_t * restrict src,
                                         uint8_t * restrict dst,
                                         const int num_elems,
                                         float     epsilon,
                                         float     scale) {

    const HVX_Vector * restrict v_src = (const HVX_Vector *) src;
    HVX_Vector * restrict v_dst       = (HVX_Vector *) dst;

    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;

    HVX_Vector sum0      = Q6_V_vzero();
    HVX_Vector sum1      = Q6_V_vzero();
    HVX_Vector epsilon_v = hvx_vec_splat_f32(epsilon);

    int i = 0;
    #pragma unroll(2)
    for (; i + 1 < nvec; i += 2) {
        HVX_Vector v0 = v_src[i];
        HVX_Vector v1 = v_src[i + 1];
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vmpy_VsfVsf(v0, v0));
        sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
    }
    if (i < nvec) {
        HVX_Vector v0 = v_src[i];
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vmpy_VsfVsf(v0, v0));
    }
    HVX_Vector sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, sum1);

    if (nloe > 0) {
        HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
        HVX_Vector v1 = Q6_V_vand_QV(bmask, v_src[nvec]);
        sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
    }

    sum_v = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_v));

    HVX_Vector denom_v        = hvx_vec_splat_f32(1.0f / (float) num_elems);
    HVX_Vector mean_v         = Q6_Vqf32_vmpy_VsfVsf(sum_v, denom_v);
    HVX_Vector mean_epsilon_v = Q6_Vqf32_vadd_Vqf32Vsf(mean_v, epsilon_v);

    HVX_Vector scale_v = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(mean_epsilon_v));
    if (scale != 0.0f) {
        scale_v = hvx_vec_mul_f32_f32(scale_v, hvx_vec_splat_f32(scale));
    }

    #pragma unroll(4)
    for (int j = 0; j < nvec; j++) {
        v_dst[j] = hvx_vec_mul_f32_f32(v_src[j], scale_v);
    }

    if (nloe > 0) {
        HVX_VectorPred bmask  = Q6_Q_vsetq_R(nloe * 4);
        HVX_Vector     v1     = Q6_V_vand_QV(bmask, v_src[nvec]);
        HVX_Vector     result = hvx_vec_mul_f32_f32(v1, scale_v);
        hvx_vec_store_a(&v_dst[nvec], nloe * 4, result);
    }
}

static inline void hvx_fast_rms_norm_mul_f32(const uint8_t * restrict src,
                                             const uint8_t * restrict weight,
                                             uint8_t * restrict dst,
                                             const int num_elems,
                                             float     epsilon,
                                             float     scale) {
    const HVX_Vector * restrict v_src    = (const HVX_Vector *) src;
    const HVX_Vector * restrict v_weight = (const HVX_Vector *) weight;
    HVX_Vector * restrict v_dst          = (HVX_Vector *) dst;

    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;

    HVX_Vector sum0      = Q6_V_vzero();
    HVX_Vector sum1      = Q6_V_vzero();
    HVX_Vector epsilon_v = hvx_vec_splat_f32(epsilon);

    int i = 0;
    #pragma unroll(2)
    for (; i + 1 < nvec; i += 2) {
        HVX_Vector v0 = v_src[i];
        HVX_Vector v1 = v_src[i + 1];
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vmpy_VsfVsf(v0, v0));
        sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
    }
    if (i < nvec) {
        HVX_Vector v0 = v_src[i];
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vmpy_VsfVsf(v0, v0));
    }
    HVX_Vector sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, sum1);

    if (nloe > 0) {
        HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
        HVX_Vector v1 = Q6_V_vand_QV(bmask, v_src[nvec]);
        sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
    }

    sum_v = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_v));

    HVX_Vector denom_v        = hvx_vec_splat_f32(1.0f / (float) num_elems);
    HVX_Vector mean_v         = Q6_Vqf32_vmpy_VsfVsf(sum_v, denom_v);
    HVX_Vector mean_epsilon_v = Q6_Vqf32_vadd_Vqf32Vsf(mean_v, epsilon_v);

    HVX_Vector scale_v = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(mean_epsilon_v));
    if (scale != 0.0f) {
        scale_v = hvx_vec_mul_f32_f32(scale_v, hvx_vec_splat_f32(scale));
    }

    #pragma unroll(4)
    for (int j = 0; j < nvec; j++) {
        v_dst[j] = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(v_src[j], scale_v), v_weight[j]);
    }

    if (nloe > 0) {
        HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
        HVX_Vector     v1    = Q6_V_vand_QV(bmask, v_src[nvec]);
        HVX_Vector     res_v = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(v1, scale_v), v_weight[nvec]);
        hvx_vec_store_a(&v_dst[nvec], nloe * 4, res_v);
    }
}

static inline void hvx_fast_rms_norm_mul_add_f32(const uint8_t * restrict src,
                                                 const uint8_t * restrict weight,
                                                 const uint8_t * restrict add,
                                                 uint8_t * restrict dst,
                                                 const int num_elems,
                                                 float     epsilon,
                                                 float     scale) {
    const HVX_Vector * restrict v_src    = (const HVX_Vector *) src;
    const HVX_Vector * restrict v_weight = (const HVX_Vector *) weight;
    const HVX_Vector * restrict v_add    = (const HVX_Vector *) add;
    HVX_Vector * restrict v_dst          = (HVX_Vector *) dst;

    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;

    HVX_Vector sum0      = Q6_V_vzero();
    HVX_Vector sum1      = Q6_V_vzero();
    HVX_Vector epsilon_v = hvx_vec_splat_f32(epsilon);

    int i = 0;
    #pragma unroll(2)
    for (; i + 1 < nvec; i += 2) {
        HVX_Vector v0 = v_src[i];
        HVX_Vector v1 = v_src[i + 1];
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vmpy_VsfVsf(v0, v0));
        sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
    }
    if (i < nvec) {
        HVX_Vector v0 = v_src[i];
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vmpy_VsfVsf(v0, v0));
    }
    HVX_Vector sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, sum1);

    if (nloe > 0) {
        HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
        HVX_Vector v1 = Q6_V_vand_QV(bmask, v_src[nvec]);
        sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
    }

    sum_v = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_v));

    HVX_Vector denom_v        = hvx_vec_splat_f32(1.0f / (float) num_elems);
    HVX_Vector mean_v         = Q6_Vqf32_vmpy_VsfVsf(sum_v, denom_v);
    HVX_Vector mean_epsilon_v = Q6_Vqf32_vadd_Vqf32Vsf(mean_v, epsilon_v);

    HVX_Vector scale_v = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(mean_epsilon_v));
    if (scale != 0.0f) {
        scale_v = hvx_vec_mul_f32_f32(scale_v, hvx_vec_splat_f32(scale));
    }

    #pragma unroll(4)
    for (int j = 0; j < nvec; j++) {
        HVX_Vector v4 = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(v_src[j], scale_v), v_weight[j]);
        v_dst[j] = hvx_vec_add_f32_f32(v4, v_add[j]);
    }

    if (nloe > 0) {
        HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
        HVX_Vector     v1    = Q6_V_vand_QV(bmask, v_src[nvec]);
        HVX_Vector     v4    = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(v1, scale_v), v_weight[nvec]);
        HVX_Vector     res_v = hvx_vec_add_f32_f32(v4, v_add[nvec]);
        hvx_vec_store_a(&v_dst[nvec], nloe * 4, res_v);
    }
}

static inline void hvx_fast_norm_f32(const uint8_t * restrict src,
                                     uint8_t * restrict dst,
                                     const int num_elems,
                                     float     epsilon) {

    const HVX_Vector * restrict v_src = (const HVX_Vector *) src;
    HVX_Vector * restrict v_dst       = (HVX_Vector *) dst;

    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;

    HVX_Vector sum_sq0   = Q6_V_vzero();
    HVX_Vector sum_sq1   = Q6_V_vzero();
    HVX_Vector sum_x0    = Q6_V_vzero();
    HVX_Vector sum_x1    = Q6_V_vzero();
    HVX_Vector epsilon_v = hvx_vec_splat_f32(epsilon);

    int i = 0;
    #pragma unroll(2)
    for (; i + 1 < nvec; i += 2) {
        HVX_Vector v0 = v_src[i];
        HVX_Vector v1 = v_src[i + 1];
        sum_sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum_sq0, Q6_Vqf32_vmpy_VsfVsf(v0, v0));
        sum_sq1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum_sq1, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
        sum_x0  = Q6_Vqf32_vadd_Vqf32Vsf(sum_x0, v0);
        sum_x1  = Q6_Vqf32_vadd_Vqf32Vsf(sum_x1, v1);
    }
    if (i < nvec) {
        HVX_Vector v0 = v_src[i];
        sum_sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum_sq0, Q6_Vqf32_vmpy_VsfVsf(v0, v0));
        sum_x0  = Q6_Vqf32_vadd_Vqf32Vsf(sum_x0, v0);
    }
    HVX_Vector sum_sq_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_sq0, sum_sq1);
    HVX_Vector sum_x_v  = Q6_Vqf32_vadd_Vqf32Vqf32(sum_x0,  sum_x1);

    if (nloe > 0) {
        HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
        HVX_Vector v1 = Q6_V_vand_QV(bmask, v_src[nvec]);
        sum_sq_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_sq_v, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
        sum_x_v  = Q6_Vqf32_vadd_Vqf32Vsf(sum_x_v, v1);
    }

    sum_sq_v = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_sq_v));
    sum_x_v  = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_x_v));

    HVX_Vector denom_v        = hvx_vec_splat_f32(1.0f / (float) num_elems);
    HVX_Vector mean_sq_v      = Q6_Vqf32_vmpy_VsfVsf(sum_sq_v, denom_v);
    HVX_Vector mean_x_v       = Q6_Vqf32_vmpy_VsfVsf(sum_x_v,  denom_v);
    HVX_Vector mean_x_b       = Q6_Vsf_equals_Vqf32(mean_x_v);
    HVX_Vector mean_x_sq_v    = Q6_Vqf32_vmpy_VsfVsf(mean_x_b, mean_x_b);
    HVX_Vector var_v          = Q6_Vqf32_vsub_Vqf32Vqf32(mean_sq_v, mean_x_sq_v);
    HVX_Vector var_epsilon_v  = Q6_Vqf32_vadd_Vqf32Vsf(var_v, epsilon_v);

    HVX_Vector scale_v = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(var_epsilon_v));

    #pragma unroll(4)
    for (int j = 0; j < nvec; j++) {
        v_dst[j] = hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(v_src[j], mean_x_b), scale_v);
    }

    if (nloe > 0) {
        HVX_VectorPred bmask  = Q6_Q_vsetq_R(nloe * 4);
        HVX_Vector     v1     = Q6_V_vand_QV(bmask, v_src[nvec]);
        HVX_Vector     result = hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(v1, mean_x_b), scale_v);
        hvx_vec_store_a(&v_dst[nvec], nloe * 4, result);
    }
}

static inline void hvx_fast_l2_norm_f32(const uint8_t * restrict src,
                                        uint8_t * restrict dst,
                                        const int num_elems,
                                        float     epsilon) {

    const HVX_Vector * restrict v_src = (const HVX_Vector *) src;
    HVX_Vector * restrict v_dst       = (HVX_Vector *) dst;

    HVX_Vector sum0 = Q6_V_vzero();
    HVX_Vector sum1 = Q6_V_vzero();

    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;

    int i = 0;
    #pragma unroll(2)
    for (; i + 1 < nvec; i += 2) {
        HVX_Vector v0 = v_src[i];
        HVX_Vector v1 = v_src[i + 1];
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vmpy_VsfVsf(v0, v0));
        sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
    }
    if (i < nvec) {
        HVX_Vector v0 = v_src[i];
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vmpy_VsfVsf(v0, v0));
    }
    HVX_Vector sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, sum1);

    if (nloe > 0) {
        HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 4);
        HVX_Vector v1 = Q6_V_vand_QV(bmask, v_src[nvec]);
        sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
    }

    HVX_Vector sum_sf  = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_v));
    HVX_Vector eps2_v  = hvx_vec_splat_f32(epsilon * epsilon);
    HVX_Vector scale_v = hvx_vec_rsqrt_f32(Q6_Vsf_vmax_VsfVsf(sum_sf, eps2_v));

    #pragma unroll(4)
    for (int j = 0; j < nvec; j++) {
        v_dst[j] = hvx_vec_mul_f32_f32(v_src[j], scale_v);
    }

    if (nloe > 0) {
        HVX_VectorPred bmask  = Q6_Q_vsetq_R(nloe * 4);
        HVX_Vector     v1     = Q6_V_vand_QV(bmask, v_src[nvec]);
        HVX_Vector     result = hvx_vec_mul_f32_f32(v1, scale_v);
        hvx_vec_store_a(&v_dst[nvec], nloe * 4, result);
    }
}

static inline void hvx_fast_l2_norm_f32_rows(const uint8_t * restrict src,
                                             uint8_t * restrict dst,
                                             const uint32_t num_rows,
                                             const int num_elems,
                                             const size_t src_stride,
                                             const size_t dst_stride,
                                             float epsilon) {
    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;
    const HVX_Vector eps2_v = hvx_vec_splat_f32(epsilon * epsilon);

    uint32_t ir = 0;
    if (nloe == 0 && nvec > 0) {
        #pragma clang loop unroll(disable)
        for (; ir + 4 <= num_rows; ir += 4) {
            const HVX_Vector * restrict s0 = (const HVX_Vector *) (src + (ir + 0) * src_stride);
            const HVX_Vector * restrict s1 = (const HVX_Vector *) (src + (ir + 1) * src_stride);
            const HVX_Vector * restrict s2 = (const HVX_Vector *) (src + (ir + 2) * src_stride);
            const HVX_Vector * restrict s3 = (const HVX_Vector *) (src + (ir + 3) * src_stride);
            HVX_Vector * restrict d0 = (HVX_Vector *) (dst + (ir + 0) * dst_stride);
            HVX_Vector * restrict d1 = (HVX_Vector *) (dst + (ir + 1) * dst_stride);
            HVX_Vector * restrict d2 = (HVX_Vector *) (dst + (ir + 2) * dst_stride);
            HVX_Vector * restrict d3 = (HVX_Vector *) (dst + (ir + 3) * dst_stride);

            HVX_Vector sum0 = Q6_V_vzero(), sum1 = Q6_V_vzero(), sum2 = Q6_V_vzero(), sum3 = Q6_V_vzero();
            for (int i = 0; i < nvec; ++i) {
                HVX_Vector v0 = s0[i], v1 = s1[i], v2 = s2[i], v3 = s3[i];
                sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_Vqf32_vmpy_VsfVsf(v0, v0));
                sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
                sum2 = Q6_Vqf32_vadd_Vqf32Vqf32(sum2, Q6_Vqf32_vmpy_VsfVsf(v2, v2));
                sum3 = Q6_Vqf32_vadd_Vqf32Vqf32(sum3, Q6_Vqf32_vmpy_VsfVsf(v3, v3));
            }
            HVX_Vector_x4 sums = { .v = {
                Q6_Vsf_equals_Vqf32(sum0),
                Q6_Vsf_equals_Vqf32(sum1),
                Q6_Vsf_equals_Vqf32(sum2),
                Q6_Vsf_equals_Vqf32(sum3),
            } };
            HVX_Vector s4  = hvx_vec_reduce_sum_f32x4(sums);
            HVX_Vector sc4 = hvx_vec_rsqrt_f32(Q6_Vsf_vmax_VsfVsf(s4, eps2_v));

            HVX_VectorPair p01 = Q6_W_vshuff_VVR(sc4, sc4, 4);
            HVX_VectorPair p02 = Q6_W_vshuff_VVR(Q6_V_lo_W(p01), Q6_V_lo_W(p01), 8);
            HVX_VectorPair p13 = Q6_W_vshuff_VVR(Q6_V_hi_W(p01), Q6_V_hi_W(p01), 8);
            HVX_Vector sv0 = Q6_V_lo_W(p02);
            HVX_Vector sv1 = Q6_V_lo_W(p13);
            HVX_Vector sv2 = Q6_V_hi_W(p02);
            HVX_Vector sv3 = Q6_V_hi_W(p13);

            for (int i = 0; i < nvec; ++i) {
                d0[i] = hvx_vec_mul_f32_f32(s0[i], sv0);
                d1[i] = hvx_vec_mul_f32_f32(s1[i], sv1);
                d2[i] = hvx_vec_mul_f32_f32(s2[i], sv2);
                d3[i] = hvx_vec_mul_f32_f32(s3[i], sv3);
            }
        }
    }
    for (; ir < num_rows; ++ir) {
        hvx_fast_l2_norm_f32(src + ir * src_stride, dst + ir * dst_stride, num_elems, epsilon);
    }
}

// F16 norm kernels: reduce and scale in f32 (via promote/narrow), matching the
// precision-preserving pattern used by the flash-attn f16 kernels.

static inline void hvx_fast_rms_norm_f16(const uint8_t * restrict src,
                                         uint8_t * restrict dst,
                                         const int num_elems,
                                         float     epsilon) {

    const HVX_Vector * restrict v_src = (HVX_Vector *) src;
    HVX_Vector * restrict v_dst       = (HVX_Vector *) dst;

    const int nvec = num_elems / VLEN_FP16;    // number of full f16 vectors
    const int nloe = num_elems % VLEN_FP16;    // leftover elements

    HVX_Vector epsilon_v = hvx_vec_splat_f32(epsilon);

#if __HVX_ARCH__ >= 79
    HVX_VectorPair sum_p0 = Q6_W_vzero();
    HVX_VectorPair sum_p1 = Q6_W_vzero();

    int i = 0;
    #pragma unroll(2)
    for (; i + 1 < nvec; i += 2) {
        HVX_Vector v0 = v_src[i];
        HVX_Vector v1 = v_src[i + 1];
        sum_p0 = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_p0, v0, v0);
        sum_p1 = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_p1, v1, v1);
    }
    if (i < nvec) {
        HVX_Vector v0 = v_src[i];
        sum_p0 = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_p0, v0, v0);
    }

    if (nloe > 0) {
        HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * SIZEOF_FP16);
        HVX_Vector v = Q6_V_vand_QV(bmask, v_src[nvec]);
        sum_p0 = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_p0, v, v);
    }

    HVX_Vector sum_lo = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sum_p0), Q6_V_lo_W(sum_p1));
    HVX_Vector sum_hi = Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(sum_p0), Q6_V_hi_W(sum_p1));
    HVX_Vector sum_v  = Q6_Vsf_vadd_VsfVsf(sum_lo, sum_hi);
#else
    HVX_Vector sum0 = Q6_V_vzero();
    HVX_Vector sum1 = Q6_V_vzero();

    #pragma unroll(4)
    for (int i = 0; i < nvec; i++) {
        HVX_Vector v = v_src[i];
        HVX_VectorPair sq = Q6_Wqf32_vmpy_VhfVhf(v, v);
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_V_lo_W(sq));
        sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_V_hi_W(sq));
    }

    if (nloe > 0) {
        HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * SIZEOF_FP16);
        HVX_Vector v = Q6_V_vand_QV(bmask, v_src[nvec]);
        HVX_VectorPair sq = Q6_Wqf32_vmpy_VhfVhf(v, v);
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_V_lo_W(sq));
        sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_V_hi_W(sq));
    }

    HVX_Vector sum_v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sum0, sum1));
#endif

    sum_v = hvx_vec_reduce_sum_f32(sum_v);

    HVX_Vector denom_v        = hvx_vec_splat_f32(1.0f / (float) num_elems);
    HVX_Vector mean_v         = Q6_Vqf32_vmpy_VsfVsf(sum_v, denom_v);
    HVX_Vector mean_epsilon_v = Q6_Vqf32_vadd_Vqf32Vsf(mean_v, epsilon_v);

    HVX_Vector scale_v = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(mean_epsilon_v));

#if __HVX_ARCH__ >= 81
    {
        const uint32_t sc_u = (uint32_t) Q6_R_vextract_VR(scale_v, 0);
        if ((uint32_t) (sc_u - 0x39000000u) <= 0x0e000000u) {
            const HVX_Vector sc_qf = hvx_vec_f32_to_qf32(scale_v);
            const HVX_Vector sc_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(sc_qf, sc_qf));
            #pragma unroll(4)
            for (int i = 0; i < nvec; i++) {
                v_dst[i] = Q6_Vhf_vmpy_VhfVhf(v_src[i], sc_hf);
            }
            if (nloe > 0) {
                HVX_Vector result = Q6_Vhf_vmpy_VhfVhf(v_src[nvec], sc_hf);
                hvx_vec_store_a(&v_dst[nvec], nloe * SIZEOF_FP16, result);
            }
            return;
        }
    }
#endif

    #pragma unroll(4)
    for (int i = 0; i < nvec; i++) {
        HVX_VectorPair p = hvx_vec_f16_to_f32_shuff(v_src[i]);
        HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p), scale_v);
        HVX_Vector q1 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p), scale_v);
        v_dst[i] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
    }

    if (nloe > 0) {
        HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * SIZEOF_FP16);
        HVX_Vector v1 = Q6_V_vand_QV(bmask, v_src[nvec]);
        HVX_VectorPair p = hvx_vec_f16_to_f32_shuff(v1);
        HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p), scale_v);
        HVX_Vector q1 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p), scale_v);
        HVX_Vector result = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
        hvx_vec_store_a(&v_dst[nvec], nloe * SIZEOF_FP16, result);
    }
}

static inline void hvx_fast_norm_f16(const uint8_t * restrict src,
                                     uint8_t * restrict dst,
                                     const int num_elems,
                                     float     epsilon) {

    const HVX_Vector * restrict v_src = (HVX_Vector *) src;
    HVX_Vector * restrict v_dst       = (HVX_Vector *) dst;

    const int nvec = num_elems / VLEN_FP16;
    const int nloe = num_elems % VLEN_FP16;

    const HVX_Vector one_hf = hvx_vec_splat_f16(1.0);
    HVX_Vector epsilon_v = hvx_vec_splat_f32(epsilon);

#if __HVX_ARCH__ >= 79
    HVX_VectorPair sum_sq_p = Q6_W_vzero();
    HVX_VectorPair sum_x_p  = Q6_W_vzero();

    #pragma unroll(4)
    for (int i = 0; i < nvec; i++) {
        HVX_Vector v = v_src[i];
        sum_sq_p = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_sq_p, v, v);
        sum_x_p  = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_x_p,  v, one_hf);
    }

    if (nloe > 0) {
        HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * SIZEOF_FP16);
        HVX_Vector v = Q6_V_vand_QV(bmask, v_src[nvec]);
        sum_sq_p = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_sq_p, v, v);
        sum_x_p  = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_x_p,  v, one_hf);
    }

    HVX_Vector sum_sq_v = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sum_sq_p), Q6_V_hi_W(sum_sq_p));
    HVX_Vector sum_x_v  = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sum_x_p),  Q6_V_hi_W(sum_x_p));
#else
    HVX_Vector sum_sq0 = Q6_V_vzero();
    HVX_Vector sum_sq1 = Q6_V_vzero();
    HVX_Vector sum_x0  = Q6_V_vzero();
    HVX_Vector sum_x1  = Q6_V_vzero();

    #pragma unroll(4)
    for (int i = 0; i < nvec; i++) {
        HVX_Vector v = v_src[i];
        HVX_VectorPair sq = Q6_Wqf32_vmpy_VhfVhf(v, v);
        HVX_VectorPair xp = Q6_Wqf32_vmpy_VhfVhf(v, one_hf);
        sum_sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum_sq0, Q6_V_lo_W(sq));
        sum_sq1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum_sq1, Q6_V_hi_W(sq));
        sum_x0  = Q6_Vqf32_vadd_Vqf32Vqf32(sum_x0,  Q6_V_lo_W(xp));
        sum_x1  = Q6_Vqf32_vadd_Vqf32Vqf32(sum_x1,  Q6_V_hi_W(xp));
    }

    if (nloe > 0) {
        HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * SIZEOF_FP16);
        HVX_Vector v = Q6_V_vand_QV(bmask, v_src[nvec]);
        HVX_VectorPair sq = Q6_Wqf32_vmpy_VhfVhf(v, v);
        HVX_VectorPair xp = Q6_Wqf32_vmpy_VhfVhf(v, one_hf);
        sum_sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum_sq0, Q6_V_lo_W(sq));
        sum_sq1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum_sq1, Q6_V_hi_W(sq));
        sum_x0  = Q6_Vqf32_vadd_Vqf32Vqf32(sum_x0,  Q6_V_lo_W(xp));
        sum_x1  = Q6_Vqf32_vadd_Vqf32Vqf32(sum_x1,  Q6_V_hi_W(xp));
    }

    HVX_Vector sum_sq_v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sum_sq0, sum_sq1));
    HVX_Vector sum_x_v  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sum_x0,  sum_x1));
#endif

    sum_sq_v = hvx_vec_reduce_sum_f32(sum_sq_v);
    sum_x_v  = hvx_vec_reduce_sum_f32(sum_x_v);

    HVX_Vector denom_v        = hvx_vec_splat_f32(1.0f / (float) num_elems);
    HVX_Vector mean_sq_v      = Q6_Vqf32_vmpy_VsfVsf(sum_sq_v, denom_v);
    HVX_Vector mean_x_v       = Q6_Vqf32_vmpy_VsfVsf(sum_x_v,  denom_v);
    HVX_Vector mean_x_b       = Q6_Vsf_equals_Vqf32(mean_x_v);
    HVX_Vector mean_x_sq_v    = Q6_Vqf32_vmpy_VsfVsf(mean_x_b, mean_x_b);
    HVX_Vector var_v          = Q6_Vqf32_vsub_Vqf32Vqf32(mean_sq_v, mean_x_sq_v);
    HVX_Vector var_epsilon_v  = Q6_Vqf32_vadd_Vqf32Vsf(var_v, epsilon_v);

    HVX_Vector scale_v  = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(var_epsilon_v));
    HVX_Vector scale_qf = hvx_vec_f32_to_qf32(scale_v);

    #pragma unroll(4)
    for (int j = 0; j < nvec; j++) {
        HVX_VectorPair p = hvx_vec_f16_to_f32_shuff(v_src[j]);
        HVX_Vector d0 = Q6_Vqf32_vsub_VsfVsf(Q6_V_lo_W(p), mean_x_b);
        HVX_Vector d1 = Q6_Vqf32_vsub_VsfVsf(Q6_V_hi_W(p), mean_x_b);
        HVX_Vector q0 = Q6_Vqf32_vmpy_Vqf32Vqf32(d0, scale_qf);
        HVX_Vector q1 = Q6_Vqf32_vmpy_Vqf32Vqf32(d1, scale_qf);
        v_dst[j] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
    }

    if (nloe > 0) {
        HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * SIZEOF_FP16);
        HVX_Vector v1 = Q6_V_vand_QV(bmask, v_src[nvec]);
        HVX_VectorPair p = hvx_vec_f16_to_f32_shuff(v1);
        HVX_Vector d0 = Q6_Vqf32_vsub_VsfVsf(Q6_V_lo_W(p), mean_x_b);
        HVX_Vector d1 = Q6_Vqf32_vsub_VsfVsf(Q6_V_hi_W(p), mean_x_b);
        HVX_Vector q0 = Q6_Vqf32_vmpy_Vqf32Vqf32(d0, scale_qf);
        HVX_Vector q1 = Q6_Vqf32_vmpy_Vqf32Vqf32(d1, scale_qf);
        HVX_Vector result = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
        hvx_vec_store_a(&v_dst[nvec], nloe * SIZEOF_FP16, result);
    }
}

static inline void hvx_fast_l2_norm_f16(const uint8_t * restrict src,
                                        uint8_t * restrict dst,
                                        const int num_elems,
                                        float     epsilon) {

    const HVX_Vector * restrict v_src = (HVX_Vector *) src;
    HVX_Vector * restrict v_dst       = (HVX_Vector *) dst;

    const int nvec = num_elems / VLEN_FP16;
    const int nloe = num_elems % VLEN_FP16;

#if __HVX_ARCH__ >= 79
    HVX_VectorPair sum_p0 = Q6_W_vzero();
    HVX_VectorPair sum_p1 = Q6_W_vzero();

    int i = 0;
    #pragma unroll(2)
    for (; i + 1 < nvec; i += 2) {
        HVX_Vector v0 = v_src[i];
        HVX_Vector v1 = v_src[i + 1];
        sum_p0 = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_p0, v0, v0);
        sum_p1 = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_p1, v1, v1);
    }
    if (i < nvec) {
        HVX_Vector v0 = v_src[i];
        sum_p0 = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_p0, v0, v0);
    }

    if (nloe > 0) {
        HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * SIZEOF_FP16);
        HVX_Vector v = Q6_V_vand_QV(bmask, v_src[nvec]);
        sum_p0 = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_p0, v, v);
    }

    HVX_Vector sum_lo = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sum_p0), Q6_V_lo_W(sum_p1));
    HVX_Vector sum_hi = Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(sum_p0), Q6_V_hi_W(sum_p1));
    HVX_Vector sum_sf = Q6_Vsf_vadd_VsfVsf(sum_lo, sum_hi);
#else
    HVX_Vector sum0 = Q6_V_vzero();
    HVX_Vector sum1 = Q6_V_vzero();

    #pragma unroll(4)
    for (int i = 0; i < nvec; i++) {
        HVX_Vector v = v_src[i];
        HVX_VectorPair sq = Q6_Wqf32_vmpy_VhfVhf(v, v);
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_V_lo_W(sq));
        sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_V_hi_W(sq));
    }

    if (nloe > 0) {
        HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * SIZEOF_FP16);
        HVX_Vector v = Q6_V_vand_QV(bmask, v_src[nvec]);
        HVX_VectorPair sq = Q6_Wqf32_vmpy_VhfVhf(v, v);
        sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(sum0, Q6_V_lo_W(sq));
        sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(sum1, Q6_V_hi_W(sq));
    }

    HVX_Vector sum_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sum0, sum1));
#endif

    sum_sf               = hvx_vec_reduce_sum_f32(sum_sf);
    HVX_Vector eps2_v    = hvx_vec_splat_f32(epsilon * epsilon);
    HVX_Vector scale_v   = hvx_vec_rsqrt_f32(Q6_Vsf_vmax_VsfVsf(sum_sf, eps2_v));

#if __HVX_ARCH__ >= 81
    {
        const uint32_t sc_u = (uint32_t) Q6_R_vextract_VR(scale_v, 0);
        if ((uint32_t) (sc_u - 0x39000000u) <= 0x0e000000u) {
            const HVX_Vector sc_qf = hvx_vec_f32_to_qf32(scale_v);
            const HVX_Vector sc_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(sc_qf, sc_qf));
            #pragma unroll(4)
            for (int i = 0; i < nvec; i++) {
                v_dst[i] = Q6_Vhf_vmpy_VhfVhf(v_src[i], sc_hf);
            }
            if (nloe > 0) {
                HVX_Vector result = Q6_Vhf_vmpy_VhfVhf(v_src[nvec], sc_hf);
                hvx_vec_store_a(&v_dst[nvec], nloe * SIZEOF_FP16, result);
            }
            return;
        }
    }
#endif

    #pragma unroll(4)
    for (int i = 0; i < nvec; i++) {
        HVX_VectorPair p = hvx_vec_f16_to_f32_shuff(v_src[i]);
        HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p), scale_v);
        HVX_Vector q1 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p), scale_v);
        v_dst[i] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
    }

    if (nloe > 0) {
        HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * SIZEOF_FP16);
        HVX_Vector v1 = Q6_V_vand_QV(bmask, v_src[nvec]);
        HVX_VectorPair p = hvx_vec_f16_to_f32_shuff(v1);
        HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p), scale_v);
        HVX_Vector q1 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p), scale_v);
        HVX_Vector result = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
        hvx_vec_store_a(&v_dst[nvec], nloe * SIZEOF_FP16, result);
    }
}

#if __HVX_ARCH__ >= 81
static inline bool hvx_norm_sc4_in_f16_range(HVX_Vector sc4) {
    uint32_t lo_u   = 0x39000000u;
    uint32_t span_u = 0x0e000000u;
    // keep constants local so LICM does not hold two HVX regs live across rsqrt
    __asm__("" : "+r"(lo_u), "+r"(span_u));
    const HVX_Vector     diff = Q6_Vw_vsub_VwVw(sc4, Q6_V_vsplat_R((int32_t) lo_u));
    const HVX_Vector     span = Q6_V_vsplat_R((int32_t) span_u);
    const HVX_VectorPred bad  = Q6_Q_vcmp_gt_VuwVuw(diff, span);
    HVX_Vector v_bad = Q6_V_vmux_QVV(bad, span, Q6_V_vzero());
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad, 4));
    v_bad = Q6_V_vor_VV(v_bad, Q6_V_vror_VR(v_bad, 8));
    return Q6_R_vextract_VR(v_bad, 0) == 0;
}
#endif

static inline void hvx_fast_l2_norm_f16_rows(const uint8_t * restrict src,
                                             uint8_t * restrict dst,
                                             const uint32_t num_rows,
                                             const int num_elems,
                                             const size_t src_stride,
                                             const size_t dst_stride,
                                             float epsilon) {
    uint32_t ir = 0;
#if __HVX_ARCH__ >= 79
    const int nvec = num_elems / VLEN_FP16;
    const int nloe = num_elems % VLEN_FP16;
    const HVX_Vector eps2_v = hvx_vec_splat_f32(epsilon * epsilon);

    if (num_elems == 16) {
        // Pack 4 rows of 16 f16 (32B) into one HVX vector and normalize without vextract
        const HVX_Vector     v_one_f16 = Q6_Vh_vsplat_R(0x3c00);
        const HVX_VectorPred q_32      = Q6_Q_vsetq_R(32);
        const HVX_VectorPred q_64      = Q6_Q_vsetq_R(64);
        HVX_Vector           m_lane0   = Q6_V_vand_QV(Q6_Q_vsetq_R(4), Q6_V_vsplat_R(-1));
        m_lane0 = Q6_V_vor_VV(m_lane0, Q6_V_vror_VR(m_lane0, 96));
        m_lane0 = Q6_V_vor_VV(m_lane0, Q6_V_vror_VR(m_lane0, 64));

        #pragma clang loop unroll(disable)
        for (; ir + 4 <= num_rows; ir += 4) {
            const HVX_Vector s0 = *(const HVX_Vector *) (src + (ir + 0) * src_stride);
            const HVX_Vector s1 = *(const HVX_Vector *) (src + (ir + 1) * src_stride);
            const HVX_Vector s2 = *(const HVX_Vector *) (src + (ir + 2) * src_stride);
            const HVX_Vector s3 = *(const HVX_Vector *) (src + (ir + 3) * src_stride);

            const HVX_Vector x01   = Q6_V_vmux_QVV(q_32, s0, Q6_V_vror_VR(s1, 96));
            const HVX_Vector x23   = Q6_V_vmux_QVV(q_32, s2, Q6_V_vror_VR(s3, 96));
            const HVX_Vector x0123 = Q6_V_vmux_QVV(q_64, x01, Q6_V_vror_VR(x23, 64));

            const HVX_VectorPair sq = Q6_Wsf_vmpy_VhfVhf(x0123, x0123);
            HVX_Vector sum = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sq), Q6_V_hi_W(sq));
            sum = Q6_Vsf_vadd_VsfVsf(sum, Q6_V_vror_VR(sum, 16));
            sum = Q6_Vsf_vadd_VsfVsf(sum, Q6_V_vror_VR(sum, 8));
            sum = Q6_Vsf_vadd_VsfVsf(sum, Q6_V_vror_VR(sum, 4));

            HVX_Vector sc = hvx_vec_rsqrt_f32(Q6_Vsf_vmax_VsfVsf(sum, eps2_v));
            sc = Q6_V_vand_VV(sc, m_lane0);
            sc = Q6_V_vor_VV(sc, Q6_V_vror_VR(sc, 124));
            sc = Q6_V_vor_VV(sc, Q6_V_vror_VR(sc, 120));
            sc = Q6_V_vor_VV(sc, Q6_V_vror_VR(sc, 112));

            const HVX_VectorPair xp  = Q6_Wsf_vmpy_VhfVhf(x0123, v_one_f16);
            const HVX_Vector     q0  = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(xp), sc);
            const HVX_Vector     q1  = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(xp), sc);
            const HVX_Vector     res = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));

            hvx_vec_store_a(dst + (ir + 0) * dst_stride, 32, res);
            hvx_vec_store_a(dst + (ir + 1) * dst_stride, 32, Q6_V_vror_VR(res, 32));
            hvx_vec_store_a(dst + (ir + 2) * dst_stride, 32, Q6_V_vror_VR(res, 64));
            hvx_vec_store_a(dst + (ir + 3) * dst_stride, 32, Q6_V_vror_VR(res, 96));
        }
    } else if (nloe == 0 && nvec == 2) {
        #pragma clang loop unroll(disable)
        for (; ir + 4 <= num_rows; ir += 4) {
            const HVX_Vector * restrict s0 = (const HVX_Vector *) (src + (ir + 0) * src_stride);
            const HVX_Vector * restrict s1 = (const HVX_Vector *) (src + (ir + 1) * src_stride);
            const HVX_Vector * restrict s2 = (const HVX_Vector *) (src + (ir + 2) * src_stride);
            const HVX_Vector * restrict s3 = (const HVX_Vector *) (src + (ir + 3) * src_stride);
            HVX_Vector * restrict d0 = (HVX_Vector *) (dst + (ir + 0) * dst_stride);
            HVX_Vector * restrict d1 = (HVX_Vector *) (dst + (ir + 1) * dst_stride);
            HVX_Vector * restrict d2 = (HVX_Vector *) (dst + (ir + 2) * dst_stride);
            HVX_Vector * restrict d3 = (HVX_Vector *) (dst + (ir + 3) * dst_stride);

            HVX_VectorPair sp0 = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wsf_vmpy_VhfVhf(s0[0], s0[0]), s0[1], s0[1]);
            HVX_VectorPair sp1 = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wsf_vmpy_VhfVhf(s1[0], s1[0]), s1[1], s1[1]);
            HVX_VectorPair sp2 = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wsf_vmpy_VhfVhf(s2[0], s2[0]), s2[1], s2[1]);
            HVX_VectorPair sp3 = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wsf_vmpy_VhfVhf(s3[0], s3[0]), s3[1], s3[1]);

            HVX_Vector_x4 sums = { .v = {
                Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sp0), Q6_V_hi_W(sp0)),
                Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sp1), Q6_V_hi_W(sp1)),
                Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sp2), Q6_V_hi_W(sp2)),
                Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sp3), Q6_V_hi_W(sp3)),
            } };
            HVX_Vector s4  = hvx_vec_reduce_sum_f32x4(sums);
            HVX_Vector sc4 = hvx_vec_rsqrt_f32(Q6_Vsf_vmax_VsfVsf(s4, eps2_v));
            // Reload s0..s3 from VTCM below instead of spilling 8 live vectors across rsqrt.
            __asm__ volatile("" ::: "memory");

#if __HVX_ARCH__ >= 81
            if (hvx_norm_sc4_in_f16_range(sc4)) {
                HVX_Vector     sc4_qf = hvx_vec_f32_to_qf32(sc4);
                HVX_Vector     sc_hf  = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(sc4_qf, sc4_qf));
                HVX_VectorPair p01    = Q6_W_vshuff_VVR(sc_hf, sc_hf, 4);
                HVX_VectorPair p02    = Q6_W_vshuff_VVR(Q6_V_lo_W(p01), Q6_V_lo_W(p01), 8);
                HVX_VectorPair p13    = Q6_W_vshuff_VVR(Q6_V_hi_W(p01), Q6_V_hi_W(p01), 8);
                HVX_Vector h0 = Q6_V_lo_W(p02), h1 = Q6_V_lo_W(p13), h2 = Q6_V_hi_W(p02), h3 = Q6_V_hi_W(p13);
                d0[0] = Q6_Vhf_vmpy_VhfVhf(s0[0], h0); d0[1] = Q6_Vhf_vmpy_VhfVhf(s0[1], h0);
                d1[0] = Q6_Vhf_vmpy_VhfVhf(s1[0], h1); d1[1] = Q6_Vhf_vmpy_VhfVhf(s1[1], h1);
                d2[0] = Q6_Vhf_vmpy_VhfVhf(s2[0], h2); d2[1] = Q6_Vhf_vmpy_VhfVhf(s2[1], h2);
                d3[0] = Q6_Vhf_vmpy_VhfVhf(s3[0], h3); d3[1] = Q6_Vhf_vmpy_VhfVhf(s3[1], h3);
                continue;
            }
#endif
            HVX_VectorPair p01 = Q6_W_vshuff_VVR(sc4, sc4, 4);
            HVX_VectorPair p02 = Q6_W_vshuff_VVR(Q6_V_lo_W(p01), Q6_V_lo_W(p01), 8);
            HVX_VectorPair p13 = Q6_W_vshuff_VVR(Q6_V_hi_W(p01), Q6_V_hi_W(p01), 8);
            HVX_Vector v0 = Q6_V_lo_W(p02), v1 = Q6_V_lo_W(p13), v2 = Q6_V_hi_W(p02), v3 = Q6_V_hi_W(p13);
            HVX_VectorPair p;
            p = hvx_vec_f16_to_f32_shuff(s0[0]); d0[0] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p), v0), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p), v0)));
            p = hvx_vec_f16_to_f32_shuff(s0[1]); d0[1] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p), v0), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p), v0)));
            p = hvx_vec_f16_to_f32_shuff(s1[0]); d1[0] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p), v1), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p), v1)));
            p = hvx_vec_f16_to_f32_shuff(s1[1]); d1[1] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p), v1), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p), v1)));
            p = hvx_vec_f16_to_f32_shuff(s2[0]); d2[0] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p), v2), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p), v2)));
            p = hvx_vec_f16_to_f32_shuff(s2[1]); d2[1] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p), v2), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p), v2)));
            p = hvx_vec_f16_to_f32_shuff(s3[0]); d3[0] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p), v3), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p), v3)));
            p = hvx_vec_f16_to_f32_shuff(s3[1]); d3[1] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p), v3), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p), v3)));
        }
    } else if (nloe == 0 && nvec > 0) {
        #pragma clang loop unroll(disable)
        for (; ir + 4 <= num_rows; ir += 4) {
            const HVX_Vector * restrict s0 = (const HVX_Vector *) (src + (ir + 0) * src_stride);
            const HVX_Vector * restrict s1 = (const HVX_Vector *) (src + (ir + 1) * src_stride);
            const HVX_Vector * restrict s2 = (const HVX_Vector *) (src + (ir + 2) * src_stride);
            const HVX_Vector * restrict s3 = (const HVX_Vector *) (src + (ir + 3) * src_stride);
            HVX_Vector * restrict d0 = (HVX_Vector *) (dst + (ir + 0) * dst_stride);
            HVX_Vector * restrict d1 = (HVX_Vector *) (dst + (ir + 1) * dst_stride);
            HVX_Vector * restrict d2 = (HVX_Vector *) (dst + (ir + 2) * dst_stride);
            HVX_Vector * restrict d3 = (HVX_Vector *) (dst + (ir + 3) * dst_stride);

            HVX_VectorPair sp0 = Q6_W_vzero(), sp1 = Q6_W_vzero(), sp2 = Q6_W_vzero(), sp3 = Q6_W_vzero();
            for (int i = 0; i < nvec; ++i) {
                HVX_Vector v0 = s0[i], v1 = s1[i], v2 = s2[i], v3 = s3[i];
                sp0 = Q6_Wsf_vmpyacc_WsfVhfVhf(sp0, v0, v0);
                sp1 = Q6_Wsf_vmpyacc_WsfVhfVhf(sp1, v1, v1);
                sp2 = Q6_Wsf_vmpyacc_WsfVhfVhf(sp2, v2, v2);
                sp3 = Q6_Wsf_vmpyacc_WsfVhfVhf(sp3, v3, v3);
            }
            HVX_Vector_x4 sums = { .v = {
                Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sp0), Q6_V_hi_W(sp0)),
                Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sp1), Q6_V_hi_W(sp1)),
                Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sp2), Q6_V_hi_W(sp2)),
                Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sp3), Q6_V_hi_W(sp3)),
            } };
            HVX_Vector s4  = hvx_vec_reduce_sum_f32x4(sums);
            HVX_Vector sc4 = hvx_vec_rsqrt_f32(Q6_Vsf_vmax_VsfVsf(s4, eps2_v));

#if __HVX_ARCH__ >= 81
            if (hvx_norm_sc4_in_f16_range(sc4)) {
                HVX_Vector     sc4_qf = hvx_vec_f32_to_qf32(sc4);
                HVX_Vector     sc_hf  = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(sc4_qf, sc4_qf));
                HVX_VectorPair p01    = Q6_W_vshuff_VVR(sc_hf, sc_hf, 4);
                HVX_VectorPair p02    = Q6_W_vshuff_VVR(Q6_V_lo_W(p01), Q6_V_lo_W(p01), 8);
                HVX_VectorPair p13    = Q6_W_vshuff_VVR(Q6_V_hi_W(p01), Q6_V_hi_W(p01), 8);
                HVX_Vector h0 = Q6_V_lo_W(p02), h1 = Q6_V_lo_W(p13), h2 = Q6_V_hi_W(p02), h3 = Q6_V_hi_W(p13);
                for (int i = 0; i < nvec; ++i) {
                    d0[i] = Q6_Vhf_vmpy_VhfVhf(s0[i], h0);
                    d1[i] = Q6_Vhf_vmpy_VhfVhf(s1[i], h1);
                    d2[i] = Q6_Vhf_vmpy_VhfVhf(s2[i], h2);
                    d3[i] = Q6_Vhf_vmpy_VhfVhf(s3[i], h3);
                }
                continue;
            }
#endif
            HVX_VectorPair p01 = Q6_W_vshuff_VVR(sc4, sc4, 4);
            HVX_VectorPair p02 = Q6_W_vshuff_VVR(Q6_V_lo_W(p01), Q6_V_lo_W(p01), 8);
            HVX_VectorPair p13 = Q6_W_vshuff_VVR(Q6_V_hi_W(p01), Q6_V_hi_W(p01), 8);
            HVX_Vector v0 = Q6_V_lo_W(p02), v1 = Q6_V_lo_W(p13), v2 = Q6_V_hi_W(p02), v3 = Q6_V_hi_W(p13);
            for (int i = 0; i < nvec; ++i) {
                HVX_VectorPair p;
                p = hvx_vec_f16_to_f32_shuff(s0[i]); d0[i] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p), v0), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p), v0)));
                p = hvx_vec_f16_to_f32_shuff(s1[i]); d1[i] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p), v1), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p), v1)));
                p = hvx_vec_f16_to_f32_shuff(s2[i]); d2[i] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p), v2), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p), v2)));
                p = hvx_vec_f16_to_f32_shuff(s3[i]); d3[i] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p), v3), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p), v3)));
            }
        }
    }
#endif
    for (; ir < num_rows; ++ir) {
        hvx_fast_l2_norm_f16(src + ir * src_stride, dst + ir * dst_stride, num_elems, epsilon);
    }
}

static __attribute__((noinline, unused)) void hvx_rms_norm_mul_f16_w32_ne128_bcast_rows(
        const uint8_t * restrict src,
        const uint8_t * restrict weight,
        uint8_t * restrict       dst,
        uint32_t                 num_rows,
        size_t                   src_stride,
        size_t                   dst_stride,
        float                    epsilon,
        float                    scale) {
    const HVX_Vector * restrict v_w = (const HVX_Vector *) weight;
    const HVX_VectorPair wp0 = Q6_W_vdeal_VVR(v_w[1], v_w[0], -4);
    const HVX_VectorPair wp1 = Q6_W_vdeal_VVR(v_w[3], v_w[2], -4);
    const HVX_Vector w0 = Q6_V_lo_W(wp0);
    const HVX_Vector w1 = Q6_V_hi_W(wp0);
    const HVX_Vector w2 = Q6_V_lo_W(wp1);
    const HVX_Vector w3 = Q6_V_hi_W(wp1);

    const HVX_Vector v_one_f16 = Q6_Vh_vsplat_R(0x3c00);
    const HVX_Vector denom_v   = hvx_vec_splat_f32(1.0f / 128.0f);
    const HVX_Vector epsilon_v = hvx_vec_splat_f32(epsilon);
    const HVX_Vector scale_opt = hvx_vec_splat_f32(scale);
    const bool       has_scale = (scale != 0.0f);

    uint32_t ir = 0;
#if __HVX_ARCH__ >= 79
    #pragma clang loop unroll(disable) pipeline(disable)
    for (; ir + 4 <= num_rows; ir += 4) {
        const HVX_Vector * restrict s0 = (const HVX_Vector *) (src + (ir + 0) * src_stride);
        const HVX_Vector * restrict s1 = (const HVX_Vector *) (src + (ir + 1) * src_stride);
        const HVX_Vector * restrict s2 = (const HVX_Vector *) (src + (ir + 2) * src_stride);
        const HVX_Vector * restrict s3 = (const HVX_Vector *) (src + (ir + 3) * src_stride);

        HVX_VectorPair sp0 = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wsf_vmpy_VhfVhf(s0[0], s0[0]), s0[1], s0[1]);
        HVX_VectorPair sp1 = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wsf_vmpy_VhfVhf(s1[0], s1[0]), s1[1], s1[1]);
        HVX_VectorPair sp2 = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wsf_vmpy_VhfVhf(s2[0], s2[0]), s2[1], s2[1]);
        HVX_VectorPair sp3 = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wsf_vmpy_VhfVhf(s3[0], s3[0]), s3[1], s3[1]);

        HVX_Vector_x4 sums = { .v = {
            Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sp0), Q6_V_hi_W(sp0)),
            Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sp1), Q6_V_hi_W(sp1)),
            Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sp2), Q6_V_hi_W(sp2)),
            Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sp3), Q6_V_hi_W(sp3)),
        } };
        HVX_Vector s4       = hvx_vec_reduce_sum_f32x4(sums);
        HVX_Vector mean_eps = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(s4, denom_v), epsilon_v);
        HVX_Vector sc4      = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(mean_eps));
        if (has_scale) {
            sc4 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sc4, scale_opt));
        }
        // Reload s0..s3 from VTCM below instead of spilling 8 live vectors across rsqrt.
        __asm__ volatile("" ::: "memory");

        HVX_VectorPair p01 = Q6_W_vshuff_VVR(sc4, sc4, 4);
        HVX_VectorPair p02 = Q6_W_vshuff_VVR(Q6_V_lo_W(p01), Q6_V_lo_W(p01), 8);
        HVX_VectorPair p13 = Q6_W_vshuff_VVR(Q6_V_hi_W(p01), Q6_V_hi_W(p01), 8);
        HVX_Vector sv[4] = { Q6_V_lo_W(p02), Q6_V_lo_W(p13), Q6_V_hi_W(p02), Q6_V_hi_W(p13) };
        const HVX_Vector * restrict sp[4] = { s0, s1, s2, s3 };
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            HVX_Vector * restrict vd = (HVX_Vector *) (dst + (ir + k) * dst_stride);
            HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(sp[k][0], v_one_f16);
            HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(sp[k][1], v_one_f16);
            HVX_Vector ws0 = Q6_Vqf32_vmpy_VsfVsf(w0, sv[k]);
            HVX_Vector ws1 = Q6_Vqf32_vmpy_VsfVsf(w1, sv[k]);
            HVX_Vector ws2 = Q6_Vqf32_vmpy_VsfVsf(w2, sv[k]);
            HVX_Vector ws3 = Q6_Vqf32_vmpy_VsfVsf(w3, sv[k]);
            vd[0] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(p0), ws1),
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p0), ws0)));
            vd[1] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(p1), ws3),
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p1), ws2)));
        }
    }
#endif
    #pragma nounroll
    for (; ir < num_rows; ++ir) {
        const HVX_Vector * restrict v_src = (const HVX_Vector *) (src + ir * src_stride);
        HVX_Vector * restrict       v_dst = (HVX_Vector *) (dst + ir * dst_stride);

        const HVX_Vector     s0_hf = v_src[0];
        const HVX_Vector     s1_hf = v_src[1];
        const HVX_VectorPair p0    = hvx_vec_mpy_f32_f16(s0_hf, v_one_f16);
        const HVX_VectorPair p1    = hvx_vec_mpy_f32_f16(s1_hf, v_one_f16);
        const HVX_Vector     x0    = Q6_V_lo_W(p0);
        const HVX_Vector     x1    = Q6_V_hi_W(p0);
        const HVX_Vector     x2    = Q6_V_lo_W(p1);
        const HVX_Vector     x3    = Q6_V_hi_W(p1);

        // Pre-multiply x * w in f32 so it overlaps with the sum-of-squares reduction and rsqrt.
        const HVX_Vector xw0 = hvx_vec_mul_f32_f32(x0, w0);
        const HVX_Vector xw1 = hvx_vec_mul_f32_f32(x1, w1);
        const HVX_Vector xw2 = hvx_vec_mul_f32_f32(x2, w2);
        const HVX_Vector xw3 = hvx_vec_mul_f32_f32(x3, w3);

#if __HVX_ARCH__ >= 79
        HVX_VectorPair sum_p = Q6_Wsf_vmpy_VhfVhf(s0_hf, s0_hf);
        sum_p                = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_p, s1_hf, s1_hf);
        HVX_Vector sum_v     = hvx_vec_reduce_sum_f32(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sum_p), Q6_V_hi_W(sum_p)));
#else
        HVX_Vector sum01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, x0), Q6_Vqf32_vmpy_VsfVsf(x1, x1));
        HVX_Vector sum23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2, x2), Q6_Vqf32_vmpy_VsfVsf(x3, x3));
        HVX_Vector sum_v = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sum01, sum23)));
#endif

        HVX_Vector mean_eps = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sum_v, denom_v), epsilon_v);
        HVX_Vector scale_v  = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(mean_eps));
        if (has_scale) {
            scale_v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(scale_v, scale_opt));
        }

        HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(xw0, scale_v);
        HVX_Vector q1 = Q6_Vqf32_vmpy_VsfVsf(xw1, scale_v);
        HVX_Vector q2 = Q6_Vqf32_vmpy_VsfVsf(xw2, scale_v);
        HVX_Vector q3 = Q6_Vqf32_vmpy_VsfVsf(xw3, scale_v);

        v_dst[0] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
        v_dst[1] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q3, q2));
    }
}

static __attribute__((noinline, unused)) void hvx_rms_norm_mul_f16_w32_ne256_bcast_rows(
        const uint8_t * restrict src,
        const uint8_t * restrict weight,
        uint8_t * restrict       dst,
        uint32_t                 num_rows,
        size_t                   src_stride,
        size_t                   dst_stride,
        float                    epsilon,
        float                    scale) {
    const HVX_Vector * restrict v_w = (const HVX_Vector *) weight;
    const HVX_Vector v_one_f16 = Q6_Vh_vsplat_R(0x3c00);
    const HVX_Vector denom_v   = hvx_vec_splat_f32(1.0f / 256.0f);
    const HVX_Vector epsilon_v = hvx_vec_splat_f32(epsilon);
    const HVX_Vector scale_opt = hvx_vec_splat_f32(scale);
    const bool       has_scale = (scale != 0.0f);

    uint32_t ir = 0;
#if __HVX_ARCH__ >= 79
    #pragma clang loop unroll(disable) pipeline(disable)
    for (; ir + 4 <= num_rows; ir += 4) {
        const HVX_Vector * restrict s0 = (const HVX_Vector *) (src + (ir + 0) * src_stride);
        const HVX_Vector * restrict s1 = (const HVX_Vector *) (src + (ir + 1) * src_stride);
        const HVX_Vector * restrict s2 = (const HVX_Vector *) (src + (ir + 2) * src_stride);
        const HVX_Vector * restrict s3 = (const HVX_Vector *) (src + (ir + 3) * src_stride);

        HVX_VectorPair sp0 = Q6_Wsf_vmpy_VhfVhf(s0[0], s0[0]);
        sp0 = Q6_Wsf_vmpyacc_WsfVhfVhf(sp0, s0[1], s0[1]);
        sp0 = Q6_Wsf_vmpyacc_WsfVhfVhf(sp0, s0[2], s0[2]);
        sp0 = Q6_Wsf_vmpyacc_WsfVhfVhf(sp0, s0[3], s0[3]);

        HVX_VectorPair sp1 = Q6_Wsf_vmpy_VhfVhf(s1[0], s1[0]);
        sp1 = Q6_Wsf_vmpyacc_WsfVhfVhf(sp1, s1[1], s1[1]);
        sp1 = Q6_Wsf_vmpyacc_WsfVhfVhf(sp1, s1[2], s1[2]);
        sp1 = Q6_Wsf_vmpyacc_WsfVhfVhf(sp1, s1[3], s1[3]);

        HVX_VectorPair sp2 = Q6_Wsf_vmpy_VhfVhf(s2[0], s2[0]);
        sp2 = Q6_Wsf_vmpyacc_WsfVhfVhf(sp2, s2[1], s2[1]);
        sp2 = Q6_Wsf_vmpyacc_WsfVhfVhf(sp2, s2[2], s2[2]);
        sp2 = Q6_Wsf_vmpyacc_WsfVhfVhf(sp2, s2[3], s2[3]);

        HVX_VectorPair sp3 = Q6_Wsf_vmpy_VhfVhf(s3[0], s3[0]);
        sp3 = Q6_Wsf_vmpyacc_WsfVhfVhf(sp3, s3[1], s3[1]);
        sp3 = Q6_Wsf_vmpyacc_WsfVhfVhf(sp3, s3[2], s3[2]);
        sp3 = Q6_Wsf_vmpyacc_WsfVhfVhf(sp3, s3[3], s3[3]);

        HVX_Vector_x4 sums = { .v = {
            Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sp0), Q6_V_hi_W(sp0)),
            Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sp1), Q6_V_hi_W(sp1)),
            Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sp2), Q6_V_hi_W(sp2)),
            Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sp3), Q6_V_hi_W(sp3)),
        } };
        HVX_Vector s4       = hvx_vec_reduce_sum_f32x4(sums);
        HVX_Vector mean_eps = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(s4, denom_v), epsilon_v);
        HVX_Vector sc4      = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(mean_eps));
        if (has_scale) {
            sc4 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sc4, scale_opt));
        }
        // Reload s0..s3 and v_w from VTCM below instead of spilling 8 weight vectors across rsqrt.
        __asm__ volatile("" ::: "memory");

        HVX_VectorPair p01 = Q6_W_vshuff_VVR(sc4, sc4, 4);
        HVX_VectorPair p02 = Q6_W_vshuff_VVR(Q6_V_lo_W(p01), Q6_V_lo_W(p01), 8);
        HVX_VectorPair p13 = Q6_W_vshuff_VVR(Q6_V_hi_W(p01), Q6_V_hi_W(p01), 8);
        HVX_Vector sv0 = Q6_V_lo_W(p02);
        HVX_Vector sv1 = Q6_V_lo_W(p13);
        HVX_Vector sv2 = Q6_V_hi_W(p02);
        HVX_Vector sv3 = Q6_V_hi_W(p13);

        HVX_Vector * restrict d0 = (HVX_Vector *) (dst + (ir + 0) * dst_stride);
        HVX_Vector * restrict d1 = (HVX_Vector *) (dst + (ir + 1) * dst_stride);
        HVX_Vector * restrict d2 = (HVX_Vector *) (dst + (ir + 2) * dst_stride);
        HVX_Vector * restrict d3 = (HVX_Vector *) (dst + (ir + 3) * dst_stride);

        #pragma clang loop unroll(disable)
        for (uint32_t j = 0; j < 4; ++j) {
            HVX_VectorPair wp = Q6_W_vdeal_VVR(v_w[2 * j + 1], v_w[2 * j + 0], -4);
            HVX_Vector     we = Q6_V_lo_W(wp);
            HVX_Vector     wo = Q6_V_hi_W(wp);
            HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(s0[j], v_one_f16);
            HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(s1[j], v_one_f16);
            d0[j] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(p0), Q6_Vqf32_vmpy_VsfVsf(wo, sv0)),
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_Vqf32_vmpy_VsfVsf(we, sv0))));
            d1[j] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(p1), Q6_Vqf32_vmpy_VsfVsf(wo, sv1)),
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p1), Q6_Vqf32_vmpy_VsfVsf(we, sv1))));
            HVX_VectorPair p2 = Q6_Wqf32_vmpy_VhfVhf(s2[j], v_one_f16);
            HVX_VectorPair p3 = Q6_Wqf32_vmpy_VhfVhf(s3[j], v_one_f16);
            d2[j] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(p2), Q6_Vqf32_vmpy_VsfVsf(wo, sv2)),
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p2), Q6_Vqf32_vmpy_VsfVsf(we, sv2))));
            d3[j] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(p3), Q6_Vqf32_vmpy_VsfVsf(wo, sv3)),
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p3), Q6_Vqf32_vmpy_VsfVsf(we, sv3))));
        }
    }
#endif
    if (ir < num_rows) {
        const HVX_VectorPair wp0 = Q6_W_vdeal_VVR(v_w[1], v_w[0], -4);
        const HVX_VectorPair wp1 = Q6_W_vdeal_VVR(v_w[3], v_w[2], -4);
        const HVX_VectorPair wp2 = Q6_W_vdeal_VVR(v_w[5], v_w[4], -4);
        const HVX_VectorPair wp3 = Q6_W_vdeal_VVR(v_w[7], v_w[6], -4);
        const HVX_Vector w0 = Q6_V_lo_W(wp0);
        const HVX_Vector w1 = Q6_V_hi_W(wp0);
        const HVX_Vector w2 = Q6_V_lo_W(wp1);
        const HVX_Vector w3 = Q6_V_hi_W(wp1);
        const HVX_Vector w4 = Q6_V_lo_W(wp2);
        const HVX_Vector w5 = Q6_V_hi_W(wp2);
        const HVX_Vector w6 = Q6_V_lo_W(wp3);
        const HVX_Vector w7 = Q6_V_hi_W(wp3);
    #pragma nounroll
    for (; ir < num_rows; ++ir) {
        const HVX_Vector * restrict v_src = (const HVX_Vector *) (src + ir * src_stride);
        HVX_Vector * restrict       v_dst = (HVX_Vector *) (dst + ir * dst_stride);

        const HVX_Vector     s0_hf = v_src[0];
        const HVX_Vector     s1_hf = v_src[1];
        const HVX_Vector     s2_hf = v_src[2];
        const HVX_Vector     s3_hf = v_src[3];
        const HVX_VectorPair p0    = hvx_vec_mpy_f32_f16(s0_hf, v_one_f16);
        const HVX_VectorPair p1    = hvx_vec_mpy_f32_f16(s1_hf, v_one_f16);
        const HVX_VectorPair p2    = hvx_vec_mpy_f32_f16(s2_hf, v_one_f16);
        const HVX_VectorPair p3    = hvx_vec_mpy_f32_f16(s3_hf, v_one_f16);

        const HVX_Vector x0 = Q6_V_lo_W(p0);
        const HVX_Vector x1 = Q6_V_hi_W(p0);
        const HVX_Vector x2 = Q6_V_lo_W(p1);
        const HVX_Vector x3 = Q6_V_hi_W(p1);
        const HVX_Vector x4 = Q6_V_lo_W(p2);
        const HVX_Vector x5 = Q6_V_hi_W(p2);
        const HVX_Vector x6 = Q6_V_lo_W(p3);
        const HVX_Vector x7 = Q6_V_hi_W(p3);

#if __HVX_ARCH__ >= 79
        HVX_VectorPair sum_p = Q6_Wsf_vmpy_VhfVhf(s0_hf, s0_hf);
        sum_p                = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_p, s1_hf, s1_hf);
        sum_p                = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_p, s2_hf, s2_hf);
        sum_p                = Q6_Wsf_vmpyacc_WsfVhfVhf(sum_p, s3_hf, s3_hf);
        HVX_Vector sum_v     = hvx_vec_reduce_sum_f32(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sum_p), Q6_V_hi_W(sum_p)));
#else
        HVX_Vector s01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, x0), Q6_Vqf32_vmpy_VsfVsf(x1, x1));
        HVX_Vector s23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2, x2), Q6_Vqf32_vmpy_VsfVsf(x3, x3));
        HVX_Vector s45 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x4, x4), Q6_Vqf32_vmpy_VsfVsf(x5, x5));
        HVX_Vector s67 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x6, x6), Q6_Vqf32_vmpy_VsfVsf(x7, x7));
        HVX_Vector sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(s01, s23),
                                                     Q6_Vqf32_vadd_Vqf32Vqf32(s45, s67));
        HVX_Vector sum_v  = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_qf));
#endif

        HVX_Vector mean_eps = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sum_v, denom_v), epsilon_v);
        HVX_Vector scale_v  = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(mean_eps));
        if (has_scale) {
            scale_v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(scale_v, scale_opt));
        }

        HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(hvx_vec_mul_f32_f32(x0, w0), scale_v);
        HVX_Vector q1 = Q6_Vqf32_vmpy_VsfVsf(hvx_vec_mul_f32_f32(x1, w1), scale_v);
        HVX_Vector q2 = Q6_Vqf32_vmpy_VsfVsf(hvx_vec_mul_f32_f32(x2, w2), scale_v);
        HVX_Vector q3 = Q6_Vqf32_vmpy_VsfVsf(hvx_vec_mul_f32_f32(x3, w3), scale_v);
        HVX_Vector q4 = Q6_Vqf32_vmpy_VsfVsf(hvx_vec_mul_f32_f32(x4, w4), scale_v);
        HVX_Vector q5 = Q6_Vqf32_vmpy_VsfVsf(hvx_vec_mul_f32_f32(x5, w5), scale_v);
        HVX_Vector q6 = Q6_Vqf32_vmpy_VsfVsf(hvx_vec_mul_f32_f32(x6, w6), scale_v);
        HVX_Vector q7 = Q6_Vqf32_vmpy_VsfVsf(hvx_vec_mul_f32_f32(x7, w7), scale_v);

        v_dst[0] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
        v_dst[1] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q3, q2));
        v_dst[2] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q5, q4));
        v_dst[3] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q7, q6));
    }
    }
}

#endif // HVX_NORM_H
