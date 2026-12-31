#include <HAP_farf.h>

#include <math.h>
#include <string.h>

#include "dma-queue.h"
#include "dma-pipeline.h"
#include "hvx-utils.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "hex-common.h"
#include "htp-tensor.h"
#include "htp-vtcm.h"
#include "hex-f16.h"
#include "glu-ops.h"

#define htp_glu_preamble                                 \
    const struct htp_tensor * src0 = gctx->octx->src[0]; \
    const struct htp_tensor * src1 = gctx->octx->src[1]; \
    const struct htp_tensor * dst  = gctx->octx->dst;    \
                                                         \
    const uint32_t ne00 = src0->ne[0];                   \
    const uint32_t ne01 = src0->ne[1];                   \
    const uint32_t ne02 = src0->ne[2];                   \
    const uint32_t ne03 = src0->ne[3];                   \
                                                         \
    const uint32_t nb00 = src0->nb[0];                   \
    const uint32_t nb01 = src0->nb[1];                   \
    const uint32_t nb02 = src0->nb[2];                   \
    const uint32_t nb03 = src0->nb[3];                   \
                                                         \
    const uint32_t ne10 = src1 ? src1->ne[0] : 0;        \
    const uint32_t ne11 = src1 ? src1->ne[1] : 0;        \
    const uint32_t ne12 = src1 ? src1->ne[2] : 0;        \
    const uint32_t ne13 = src1 ? src1->ne[3] : 0;        \
                                                         \
    const uint32_t nb10 = src1 ? src1->nb[0] : 0;        \
    const uint32_t nb11 = src1 ? src1->nb[1] : 0;        \
    const uint32_t nb12 = src1 ? src1->nb[2] : 0;        \
    const uint32_t nb13 = src1 ? src1->nb[3] : 0;        \
                                                         \
    const uint32_t ne0 = dst->ne[0];                     \
    const uint32_t ne1 = dst->ne[1];                     \
    const uint32_t ne2 = dst->ne[2];                     \
    const uint32_t ne3 = dst->ne[3];                     \
                                                         \
    const uint32_t nb0 = dst->nb[0];                     \
    const uint32_t nb1 = dst->nb[1];                     \
    const uint32_t nb2 = dst->nb[2];                     \
    const uint32_t nb3 = dst->nb[3];

struct htp_glu_context;

typedef void (*glu_compute_f32_fn_t)(const float * restrict src0,
                                     const float * restrict src1,
                                     float * restrict dst,
                                     const uint32_t num_rows,
                                     const struct htp_glu_context * gctx);

typedef void (*glu_compute_f16_fn_t)(const _Float16 * restrict src0,
                                     const _Float16 * restrict src1,
                                     _Float16 * restrict dst,
                                     const uint32_t num_rows,
                                     const struct htp_glu_context * gctx);

struct htp_glu_context {
    struct htp_ops_context * octx;

    void *                   compute;
    const char *             op_str;

    // Precomputed values
    dma_addr_t               data_src0;
    dma_addr_t               data_src1;
    dma_addr_t               data_dst;

    size_t                   src0_row_size;
    size_t                   src1_row_size;
    size_t                   dst_row_size;

    size_t                   src0_row_stride;
    size_t                   src1_row_stride;

    size_t                   src0_row_size_aligned;
    size_t                   src1_row_size_aligned;
    size_t                   dst_row_size_aligned;

    size_t                   src0_spad_half_size;
    size_t                   src1_spad_half_size;
    size_t                   dst_spad_half_size;

    uint32_t                 block;
    uint32_t                 src0_nrows;
    uint32_t                 src0_nrows_per_hvx;
    uint32_t                 row_start;
    int                      nc;

    uint8_t *                vtcm_src0;
    uint8_t *                vtcm_src1;
    uint8_t *                vtcm_dst;

    size_t                   vtcm_src0_size_per_hvx;
    size_t                   vtcm_src1_size_per_hvx;
    size_t                   vtcm_dst_size_per_hvx;
};

#define htp_glu_op_preamble                                            \
    const size_t src0_row_size_aligned = gctx->src0_row_size_aligned;  \
    const size_t src1_row_size_aligned = gctx->src1_row_size_aligned;  \
    const size_t dst_row_size_aligned  = gctx->dst_row_size_aligned;   \
    const int    nc                    = gctx->nc;

static __attribute__((noinline)) void hvx_swiglu_f32_tail(HVX_Vector * restrict vdst,
                                                          const HVX_Vector * restrict vsrc0,
                                                          const HVX_Vector * restrict vsrc1,
                                                          uint32_t nloe) {
    const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);
    HVX_Vector x   = vsrc0[0];
    HVX_Vector g   = vsrc1[0];
    HVX_Vector sig = hvx_vec_fast_sigmoid_f32_guard_2it(x, v_one, v_max_exp, v_min_exp);
#if __HVX_ARCH__ >= 79
    HVX_Vector res = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x, g), sig);
#else
    HVX_Vector xg  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, g));
    HVX_Vector res = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xg, sig));
#endif
    hvx_vec_store_a((void *) vdst, nloe * sizeof(float), res);
}

static __attribute__((noinline)) void hvx_swiglu_f32_aa(uint8_t * restrict dst, const uint8_t * restrict src0, const uint8_t * restrict src1, uint32_t n) {
    assert((unsigned long) dst  % 128 == 0);
    assert((unsigned long) src0 % 128 == 0);
    assert((unsigned long) src1 % 128 == 0);

    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;
    const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;

    const uint32_t epv  = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;

    const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);

    uint32_t i = 0;

    _Pragma("unroll(4)")
    for (; i < nvec; i++) {
        HVX_Vector x   = vsrc0[i];
        HVX_Vector g   = vsrc1[i];
        HVX_Vector sig = hvx_vec_fast_sigmoid_f32_guard_2it(x, v_one, v_max_exp, v_min_exp);
#if __HVX_ARCH__ >= 79
        vdst[i]        = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x, g), sig);
#else
        HVX_Vector xg  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, g));
        vdst[i]        = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xg, sig));
#endif
    }

    if (nloe) {
        hvx_swiglu_f32_tail(&vdst[i], &vsrc0[i], &vsrc1[i], nloe);
    }
}

// swiglu(x) = x0 * sigmoid(x0) * x1
static void swiglu_f32(const float * restrict src0,
                                                 const float * restrict src1,
                                                 float * restrict dst,
                                                 const uint32_t num_rows,
                                                 const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;

    if ((size_t) nc * sizeof(float) == src0_row_size_aligned) {
        hvx_swiglu_f32_aa((uint8_t *) dst, (const uint8_t *) src0, (const uint8_t *) src1, num_rows * (uint32_t) nc);
        return;
    }

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        const uint8_t * restrict src0_ptr = (const uint8_t *) src0 + (ib * src0_row_size_aligned);
        const uint8_t * restrict src1_ptr = (const uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr        = (uint8_t *) dst + (ib * dst_row_size_aligned);

        hvx_swiglu_f32_aa(dst_ptr, src0_ptr, src1_ptr, nc);
    }
}

static __attribute__((noinline)) void hvx_swiglu_oai_f32_tail(
    HVX_Vector * restrict       dst,
    const HVX_Vector * restrict s0,
    const HVX_Vector * restrict s1,
    float                       alpha,
    float                       limit,
    uint32_t                    nloe
) {
    const HVX_Vector v_limit     = hvx_vec_splat_f32(limit);
    const HVX_Vector v_neg_limit = hvx_vec_splat_f32(-limit);
    const HVX_Vector v_one       = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_al2       = hvx_vec_splat_f32(alpha * 0.721347511f);
    const HVX_Vector v_max_v     = hvx_vec_splat_f32(87.0f * 0.721347511f);
    const HVX_Vector v_min_v     = hvx_vec_splat_f32(-87.0f * 0.721347511f);
    HVX_Vector x   = Q6_Vsf_vmin_VsfVsf(s0[0], v_limit);
    HVX_Vector y1  = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmin_VsfVsf(s1[0], v_limit), v_neg_limit);
    HVX_Vector y   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(y1, v_one));
    HVX_Vector sig = hvx_vec_fast_sigmoid_f32_scaled_guard_2it(x, v_al2, v_one, v_max_v, v_min_v);
    HVX_Vector xy  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, y));
    HVX_Vector res = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xy, sig));
    hvx_vec_store_a((void *) dst, nloe * sizeof(float), res);
}

// Single-pass fused swiglu_oai: x = min(s0, limit), y = clamp(s1, -limit, limit) + 1, out = x * y * sigmoid(alpha * x)
static __attribute__((noinline)) void hvx_swiglu_oai_f32_aa(
    uint8_t * restrict       dst,
    const uint8_t * restrict src0,
    const uint8_t * restrict src1,
    float                    alpha,
    float                    limit,
    uint32_t                 n
) {
    assert((unsigned long) dst  % 128 == 0);
    assert((unsigned long) src0 % 128 == 0);
    assert((unsigned long) src1 % 128 == 0);

    HVX_Vector * restrict       vdst  = (HVX_Vector *) dst;
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;
    const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;

    const uint32_t nvec = n / VLEN_FP32;
    const uint32_t nloe = n % VLEN_FP32;

    const HVX_Vector v_limit     = hvx_vec_splat_f32(limit);
    const HVX_Vector v_neg_limit = hvx_vec_splat_f32(-limit);
    const HVX_Vector v_one       = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_al2       = hvx_vec_splat_f32(alpha * 0.721347511f);
    const HVX_Vector v_max_v     = hvx_vec_splat_f32(87.0f * 0.721347511f);
    const HVX_Vector v_min_v     = hvx_vec_splat_f32(-87.0f * 0.721347511f);

    uint32_t i = 0;
    _Pragma("unroll(4)")
    for (; i < nvec; i++) {
        HVX_Vector x  = Q6_Vsf_vmin_VsfVsf(vsrc0[i], v_limit);
        HVX_Vector y1 = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmin_VsfVsf(vsrc1[i], v_limit), v_neg_limit);
#if __HVX_ARCH__ >= 79
        HVX_Vector y  = Q6_Vsf_vadd_VsfVsf(y1, v_one);
#else
        HVX_Vector y  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(y1, v_one));
#endif
        HVX_Vector sig = hvx_vec_fast_sigmoid_f32_scaled_guard_2it(x, v_al2, v_one, v_max_v, v_min_v);
#if __HVX_ARCH__ >= 79
        vdst[i] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x, y), sig);
#else
        HVX_Vector xy = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, y));
        vdst[i]       = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xy, sig));
#endif
    }

    if (nloe) {
        hvx_swiglu_oai_f32_tail(&vdst[i], &vsrc0[i], &vsrc1[i], alpha, limit, nloe);
    }
}

// Single-pass fused swiglu_clamp: x = min(s0, limit), g = clamp(s1, -limit, limit), out = x * g * sigmoid(x)
static __attribute__((noinline)) void hvx_swiglu_clamp_f32_aa(
    uint8_t * restrict       dst,
    const uint8_t * restrict src0,
    const uint8_t * restrict src1,
    float                    limit,
    uint32_t                 n
) {
    assert((unsigned long) dst  % 128 == 0);
    assert((unsigned long) src0 % 128 == 0);
    assert((unsigned long) src1 % 128 == 0);

    HVX_Vector * restrict       vdst  = (HVX_Vector *) dst;
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;
    const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;

    const uint32_t nvec = n / VLEN_FP32;
    const uint32_t nloe = n % VLEN_FP32;

    const HVX_Vector v_limit     = hvx_vec_splat_f32(limit);
    const HVX_Vector v_neg_limit = hvx_vec_splat_f32(-limit);
    const HVX_Vector v_one       = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max_x     = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_x     = hvx_vec_splat_f32(-87.0f);

    uint32_t i = 0;
    _Pragma("unroll(4)")
    for (; i < nvec; i++) {
        HVX_Vector x   = Q6_Vsf_vmin_VsfVsf(vsrc0[i], v_limit);
        HVX_Vector g   = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmin_VsfVsf(vsrc1[i], v_limit), v_neg_limit);
        HVX_Vector sig = hvx_vec_fast_sigmoid_f32_guard_2it(x, v_one, v_max_x, v_min_x);
#if __HVX_ARCH__ >= 79
        vdst[i]        = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x, g), sig);
#else
        HVX_Vector xg  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, g));
        vdst[i]        = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xg, sig));
#endif
    }

    if (nloe) {
        HVX_Vector x   = Q6_Vsf_vmin_VsfVsf(vsrc0[i], v_limit);
        HVX_Vector g   = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmin_VsfVsf(vsrc1[i], v_limit), v_neg_limit);
        HVX_Vector sig = hvx_vec_fast_sigmoid_f32_guard_2it(x, v_one, v_max_x, v_min_x);
#if __HVX_ARCH__ >= 79
        HVX_Vector res = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x, g), sig);
#else
        HVX_Vector xg  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, g));
        HVX_Vector res = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xg, sig));
#endif
        hvx_vec_store_a((void *) &vdst[i], nloe * sizeof(float), res);
    }
}

// out = x * sigmoid(alpha * x) * (clamp(y, -limit, limit) + 1.f)
static void swiglu_oai_f32(const float * restrict src0,
                                                     const float * restrict src1,
                                                     float * restrict dst,
                                                     const uint32_t num_rows,
                                                     const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;
    const float alpha = ((const float *) (gctx->octx->op_params))[2];
    const float limit = ((const float *) (gctx->octx->op_params))[3];

    if ((size_t) nc * sizeof(float) == src0_row_size_aligned) {
        hvx_swiglu_oai_f32_aa((uint8_t *) dst, (const uint8_t *) src0, (const uint8_t *) src1, alpha, limit, num_rows * (uint32_t) nc);
        return;
    }

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        const uint8_t * restrict src0_ptr = (const uint8_t *) src0 + (ib * src0_row_size_aligned);
        const uint8_t * restrict src1_ptr = (const uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr        = (uint8_t *) dst + (ib * dst_row_size_aligned);

        hvx_swiglu_oai_f32_aa(dst_ptr, src0_ptr, src1_ptr, alpha, limit, nc);
    }
}

static void swiglu_clamp_f32(const float * restrict src0,
                                                       const float * restrict src1,
                                                       float * restrict dst,
                                                       const uint32_t                 num_rows,
                                                       const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;
    const float limit = ((const float *) (gctx->octx->op_params))[3];

    if ((size_t) nc * sizeof(float) == src0_row_size_aligned) {
        hvx_swiglu_clamp_f32_aa((uint8_t *) dst, (const uint8_t *) src0, (const uint8_t *) src1, limit, num_rows * (uint32_t) nc);
        return;
    }

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        const uint8_t * restrict src0_ptr = (const uint8_t *) src0 + (ib * src0_row_size_aligned);
        const uint8_t * restrict src1_ptr = (const uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr        = (uint8_t *) dst + (ib * dst_row_size_aligned);

        hvx_swiglu_clamp_f32_aa(dst_ptr, src0_ptr, src1_ptr, limit, nc);
    }
}

static const float GELU_COEF_A       = 0.044715f;
static const float SQRT_2_OVER_PI    = 0.79788456080286535587989211986876f;
static const float GLU_LOG2E_F       = 1.442695022f;
static const float GLU_HALF_LOG2E_F  = 0.721347511f;

// Compute sigmoid from pre-scaled v_qf = 0.5 * arg * log2(e) in Vqf32, guarded on guard_x in (min_x, max_x)
static inline HVX_Vector hvx_glu_sigmoid_from_log2_f32_2it(HVX_Vector v_qf,
                                                           HVX_Vector guard_x,
                                                           HVX_Vector one,
                                                           HVX_Vector max_x,
                                                           HVX_Vector min_x,
                                                           int        use_one_qf) {
    const HVX_Vector zero      = Q6_V_vzero();
    const HVX_Vector c_log2f   = Q6_V_vsplat_R(FAST_SIGMOID_LOG2F);
    const HVX_Vector c1_qf     = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(FAST_SIGMOID_C1), zero);
    const HVX_Vector c2_qf     = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(FAST_SIGMOID_C2), zero);
    const HVX_Vector inv_aprox = Q6_V_vsplat_R(0x7EEEEBB3);

    HVX_Vector in_int = hvx_vec_truncate_f32(Q6_Vsf_equals_Vqf32(v_qf));
    HVX_Vector f      = Q6_Vqf32_vsub_Vqf32Vsf(v_qf, Q6_Vsf_equals_Vw(in_int));
    HVX_Vector ff     = Q6_Vqf32_vmpy_Vqf32Vqf32(f, f);

    HVX_Vector v1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(ff, c2_qf), c_log2f);
    HVX_Vector v2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(f, c1_qf), ff), f);

    HVX_Vector v3 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(v2, v1)), in_int, 24);
    HVX_Vector v4 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(v2, v1));
#if __HVX_ARCH__ >= 79
    HVX_Vector v5 = Q6_Vsf_vsub_VsfVsf(v3, v4);
#else
    HVX_Vector v5 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v3, v4));
#endif

    // Parallel 2-step Goldschmidt kept in Vqf32: 1/v5 ~= r0 * (1 + e) * (1 + e^2)
    HVX_Vector r0 = Q6_Vw_vsub_VwVw(inv_aprox, v5);
    HVX_Vector e_qf;
    if (use_one_qf) {
        const HVX_Vector one_qf = Q6_Vqf32_vadd_VsfVsf(one, zero);
        e_qf = Q6_Vqf32_vsub_Vqf32Vqf32(one_qf, Q6_Vqf32_vmpy_VsfVsf(r0, v5));
    } else {
#if __HVX_ARCH__ >= 79
        // Avoid hoisting one_qf in higher-pressure callers to prevent HVX spills
        e_qf = Q6_Vqf32_vsub_VsfVsf(one, Q6_Vsf_vmpy_VsfVsf(r0, v5));
#else
        e_qf = Q6_Vqf32_vsub_VsfVsf(one, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0, v5)));
#endif
    }
    HVX_Vector e2   = Q6_Vqf32_vmpy_Vqf32Vqf32(e_qf, e_qf);
    HVX_Vector q1   = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r0, zero), Q6_Vqf32_vadd_Vqf32Vsf(e_qf, one));
    HVX_Vector q2   = Q6_Vqf32_vmpy_Vqf32Vqf32(q1, Q6_Vqf32_vadd_Vqf32Vsf(e2, one));
    HVX_Vector out  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(v3, zero), q2));

    const HVX_VectorPred pred_max = Q6_Q_vcmp_gt_VsfVsf(max_x, guard_x);
    const HVX_VectorPred pred_min = Q6_Q_vcmp_gt_VsfVsf(guard_x, min_x);
    out                           = Q6_V_vmux_QVV(pred_max, out, one);
    return Q6_V_vmux_QVV(pred_min, out, zero);
}

static __attribute__((noinline)) void hvx_geglu_f32_aa(uint8_t * restrict dst, const uint8_t * restrict src0, const uint8_t * restrict src1, uint32_t n) {
    assert((unsigned long) dst  % 128 == 0);
    assert((unsigned long) src0 % 128 == 0);
    assert((unsigned long) src1 % 128 == 0);

    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;
    const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;

    const uint32_t epv  = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;

    const HVX_Vector zero     = Q6_V_vzero();
    const HVX_Vector v_a_log2 = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(GELU_COEF_A * SQRT_2_OVER_PI * GLU_LOG2E_F), zero);
    const HVX_Vector v_b_log2 = hvx_vec_splat_f32(SQRT_2_OVER_PI * GLU_LOG2E_F);
    const HVX_Vector v_one    = hvx_vec_splat_f32(1.0f);
    // sqrt(2/pi) * (x + 0.044715 * x^3) == 43.5 at x == 9.987
    const HVX_Vector v_max_x  = hvx_vec_splat_f32(9.987f);
    const HVX_Vector v_min_x  = hvx_vec_splat_f32(-9.987f);

    uint32_t i = 0;

    _Pragma("unroll(4)")
    for (; i < nvec; i++) {
        HVX_Vector x     = vsrc0[i];
        HVX_Vector g     = vsrc1[i];
        HVX_Vector coef  = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, x), v_a_log2), v_b_log2);
        HVX_Vector v_qf  = Q6_Vqf32_vmpy_Vqf32Vqf32(coef, Q6_Vqf32_vadd_VsfVsf(x, zero));
        HVX_Vector sig2y = hvx_glu_sigmoid_from_log2_f32_2it(v_qf, x, v_one, v_max_x, v_min_x, 0);
#if __HVX_ARCH__ >= 79
        vdst[i]          = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x, g), sig2y);
#else
        HVX_Vector xg    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, g));
        vdst[i]          = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xg, sig2y));
#endif
    }

    if (nloe) {
        HVX_Vector x     = vsrc0[i];
        HVX_Vector g     = vsrc1[i];
        HVX_Vector coef  = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, x), v_a_log2), v_b_log2);
        HVX_Vector v_qf  = Q6_Vqf32_vmpy_Vqf32Vqf32(coef, Q6_Vqf32_vadd_VsfVsf(x, zero));
        HVX_Vector sig2y = hvx_glu_sigmoid_from_log2_f32_2it(v_qf, x, v_one, v_max_x, v_min_x, 0);
#if __HVX_ARCH__ >= 79
        HVX_Vector res   = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x, g), sig2y);
#else
        HVX_Vector xg    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, g));
        HVX_Vector res   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xg, sig2y));
#endif
        hvx_vec_store_a((void *) &vdst[i], nloe * sizeof(float), res);
    }
}

static __attribute__((noinline)) void hvx_geglu_quick_f32_aa(uint8_t * restrict dst, const uint8_t * restrict src0, const uint8_t * restrict src1, uint32_t n) {
    assert((unsigned long) dst  % 128 == 0);
    assert((unsigned long) src0 % 128 == 0);
    assert((unsigned long) src1 % 128 == 0);

    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;
    const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;

    const uint32_t epv  = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;

    const HVX_Vector v_scale_log2 = hvx_vec_splat_f32(1.702f * GLU_HALF_LOG2E_F);
    const HVX_Vector v_one        = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max_x      = hvx_vec_splat_f32(87.0f / 1.702f);
    const HVX_Vector v_min_x      = hvx_vec_splat_f32(-87.0f / 1.702f);

    uint32_t i = 0;

    _Pragma("unroll(4)")
    for (; i < nvec; i++) {
        HVX_Vector x         = vsrc0[i];
        HVX_Vector g         = vsrc1[i];
        HVX_Vector v_qf      = Q6_Vqf32_vmpy_VsfVsf(x, v_scale_log2);
        HVX_Vector sigmoid_x = hvx_glu_sigmoid_from_log2_f32_2it(v_qf, x, v_one, v_max_x, v_min_x, 1);
#if __HVX_ARCH__ >= 79
        vdst[i]              = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x, g), sigmoid_x);
#else
        HVX_Vector xg        = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, g));
        vdst[i]              = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xg, sigmoid_x));
#endif
    }

    if (nloe) {
        HVX_Vector x         = vsrc0[i];
        HVX_Vector g         = vsrc1[i];
        HVX_Vector v_qf      = Q6_Vqf32_vmpy_VsfVsf(x, v_scale_log2);
        HVX_Vector sigmoid_x = hvx_glu_sigmoid_from_log2_f32_2it(v_qf, x, v_one, v_max_x, v_min_x, 1);
#if __HVX_ARCH__ >= 79
        HVX_Vector result    = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x, g), sigmoid_x);
#else
        HVX_Vector xg        = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, g));
        HVX_Vector result    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xg, sigmoid_x));
#endif
        hvx_vec_store_a((void *) &vdst[i], nloe * sizeof(float), result);
    }
}

static __attribute__((noinline)) void hvx_geglu_erf_f32_vec(HVX_Vector * restrict vdst,
                                                            const HVX_Vector * restrict vsrc0,
                                                            const HVX_Vector * restrict vsrc1,
                                                            uint32_t nvec) {
    _Pragma("unroll(4)")
    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector x = vsrc0[i];
        HVX_Vector g = vsrc1[i];
        vdst[i] = hvx_vec_mul_f32_f32(hvx_vec_gelu_erf_f32(x), g);
    }
}

static __attribute__((noinline)) void hvx_geglu_erf_f32_tail(HVX_Vector * restrict vdst,
                                                             const HVX_Vector * restrict vsrc0,
                                                             const HVX_Vector * restrict vsrc1,
                                                             uint32_t nloe) {
    HVX_Vector x = vsrc0[0];
    HVX_Vector g = vsrc1[0];
    HVX_Vector result = hvx_vec_mul_f32_f32(hvx_vec_gelu_erf_f32(x), g);
    hvx_vec_store_a((void *) vdst, nloe * sizeof(float), result);
}

static inline void hvx_geglu_erf_f32_aa(uint8_t * restrict dst, const uint8_t * restrict src0, const uint8_t * restrict src1, uint32_t n) {
    assert((unsigned long) dst  % 128 == 0);
    assert((unsigned long) src0 % 128 == 0);
    assert((unsigned long) src1 % 128 == 0);

    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;
    const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;

    const uint32_t epv  = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;

    if (nvec) {
        hvx_geglu_erf_f32_vec(vdst, vsrc0, vsrc1, nvec);
    }

    if (nloe) {
        hvx_geglu_erf_f32_tail(&vdst[nvec], &vsrc0[nvec], &vsrc1[nvec], nloe);
    }
}

static __attribute__((noinline)) void hvx_geglu_f16_vec(HVX_Vector * restrict vdst,
                                                        const HVX_Vector * restrict vsrc0,
                                                        const HVX_Vector * restrict vsrc1,
                                                        uint32_t nvec) {
    const HVX_Vector v_2c = hvx_vec_splat_f16((_Float16) (2.0f * GELU_COEF_A * SQRT_2_OVER_PI));
    const HVX_Vector v_2s = hvx_vec_splat_f16((_Float16) (2.0f * SQRT_2_OVER_PI));

    // 0.5 * (1 + tanh(u)) = sigmoid(2 * u); disable unroll so SWP pipelines without HVX spills
    _Pragma("clang loop unroll(disable)")
    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector x = vsrc0[i];
        HVX_Vector g = vsrc1[i];
        HVX_Vector c = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x, x), v_2c), v_2s);
        HVX_Vector y = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(c, x));
        HVX_Vector s = hvx_vec_fast_sigmoid_f16(y);
#if __HVX_ARCH__ >= 85
        vdst[i]      = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vmpy_VhfVhf(x, s), g);
#else
        vdst[i]      = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x, s), g));
#endif
    }
}

static __attribute__((noinline)) void hvx_geglu_f16_tail(HVX_Vector * restrict vdst,
                                                         const HVX_Vector * restrict vsrc0,
                                                         const HVX_Vector * restrict vsrc1,
                                                         uint32_t nloe) {
    const HVX_Vector v_2c = hvx_vec_splat_f16((_Float16) (2.0f * GELU_COEF_A * SQRT_2_OVER_PI));
    const HVX_Vector v_2s = hvx_vec_splat_f16((_Float16) (2.0f * SQRT_2_OVER_PI));
    HVX_Vector x = vsrc0[0];
    HVX_Vector g = vsrc1[0];
    HVX_Vector c = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x, x), v_2c), v_2s);
    HVX_Vector y = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(c, x));
    HVX_Vector s = hvx_vec_fast_sigmoid_f16(y);
#if __HVX_ARCH__ >= 85
    HVX_Vector res = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vmpy_VhfVhf(x, s), g);
#else
    HVX_Vector res = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x, s), g));
#endif
    hvx_vec_store_a((void *) vdst, nloe * sizeof(_Float16), res);
}

static inline void hvx_geglu_f16_aa(uint8_t * restrict dst, const uint8_t * restrict src0, const uint8_t * restrict src1, uint32_t n) {
    assert((unsigned long) dst  % 128 == 0);
    assert((unsigned long) src0 % 128 == 0);
    assert((unsigned long) src1 % 128 == 0);

    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;
    const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;

    const uint32_t epv  = 128 / sizeof(_Float16);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;

    if (nvec) {
        hvx_geglu_f16_vec(vdst, vsrc0, vsrc1, nvec);
    }
    if (nloe) {
        hvx_geglu_f16_tail(vdst + nvec, vsrc0 + nvec, vsrc1 + nvec, nloe);
    }
}

// geglu(x, g) = gelu(x) * g
static void geglu_f32(const float * restrict src0,
                                                const float * restrict src1,
                                                float * restrict dst,
                                                const uint32_t num_rows,
                                                const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;

    if ((size_t) nc * sizeof(float) == src0_row_size_aligned) {
        hvx_geglu_f32_aa((uint8_t *) dst, (const uint8_t *) src0, (const uint8_t *) src1, num_rows * (uint32_t) nc);
        return;
    }

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        const uint8_t * restrict src0_ptr = (const uint8_t *) src0 + (ib * src0_row_size_aligned);
        const uint8_t * restrict src1_ptr = (const uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr        = (uint8_t *) dst + (ib * dst_row_size_aligned);

        hvx_geglu_f32_aa(dst_ptr, src0_ptr, src1_ptr, nc);
    }
}

// geglu_quick(x, g) = x * sigmoid(1.702 * x) * g
static void geglu_quick_f32(const float * restrict src0,
                            const float * restrict src1,
                            float * restrict dst,
                            const uint32_t num_rows,
                            const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;

    if ((size_t) nc * sizeof(float) == src0_row_size_aligned) {
        hvx_geglu_quick_f32_aa((uint8_t *) dst, (const uint8_t *) src0, (const uint8_t *) src1, num_rows * (uint32_t) nc);
        return;
    }

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        const uint8_t * restrict src0_ptr = (const uint8_t *) src0 + (ib * src0_row_size_aligned);
        const uint8_t * restrict src1_ptr = (const uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr        = (uint8_t *) dst + (ib * dst_row_size_aligned);

        hvx_geglu_quick_f32_aa(dst_ptr, src0_ptr, src1_ptr, nc);
    }
}

// geglu_erf(x, g) = gelu_erf(x) * g
static void geglu_erf_f32(const float * restrict src0,
                          const float * restrict src1,
                          float * restrict dst,
                          const uint32_t num_rows,
                          const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;

    if ((size_t) nc * sizeof(float) == src0_row_size_aligned) {
        hvx_geglu_erf_f32_aa((uint8_t *) dst, (const uint8_t *) src0, (const uint8_t *) src1, num_rows * (uint32_t) nc);
        return;
    }

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        const uint8_t * restrict src0_ptr = (const uint8_t *) src0 + (ib * src0_row_size_aligned);
        const uint8_t * restrict src1_ptr = (const uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr        = (uint8_t *) dst + (ib * dst_row_size_aligned);

        hvx_geglu_erf_f32_aa(dst_ptr, src0_ptr, src1_ptr, nc);
    }
}

static inline void hvx_reglu_f32_aa(uint8_t * restrict dst, const uint8_t * restrict src0, const uint8_t * restrict src1, uint32_t n) {
    assert((unsigned long) dst  % 128 == 0);
    assert((unsigned long) src0 % 128 == 0);
    assert((unsigned long) src1 % 128 == 0);

    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;
    const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;

    const uint32_t epv  = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;

    const HVX_Vector v_zero = Q6_V_vzero();

    uint32_t i = 0;

    _Pragma("unroll(4)")
    for (; i < nvec; i++) {
        HVX_Vector x = Q6_Vsf_vmax_VsfVsf(vsrc0[i], v_zero);
        vdst[i]      = hvx_vec_mul_f32_f32(x, vsrc1[i]);
    }

    if (nloe) {
        HVX_Vector x   = Q6_Vsf_vmax_VsfVsf(vsrc0[i], v_zero);
        HVX_Vector res = hvx_vec_mul_f32_f32(x, vsrc1[i]);
        hvx_vec_store_a((void *) &vdst[i], nloe * sizeof(float), res);
    }
}

// reglu(x, g) = relu(x) * g
static void reglu_f32(const float * restrict src0,
                      const float * restrict src1,
                      float * restrict dst,
                      const uint32_t num_rows,
                      const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;

    if ((size_t) nc * sizeof(float) == src0_row_size_aligned) {
        hvx_reglu_f32_aa((uint8_t *) dst, (const uint8_t *) src0, (const uint8_t *) src1, num_rows * (uint32_t) nc);
        return;
    }

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        const uint8_t * restrict src0_ptr = (const uint8_t *) src0 + (ib * src0_row_size_aligned);
        const uint8_t * restrict src1_ptr = (const uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr        = (uint8_t *) dst + (ib * dst_row_size_aligned);

        hvx_reglu_f32_aa(dst_ptr, src0_ptr, src1_ptr, nc);
    }
}

static __attribute__((noinline)) void hvx_sigglu_f32_vec(HVX_Vector * restrict vdst,
                                                         const HVX_Vector * restrict vsrc0,
                                                         const HVX_Vector * restrict vsrc1,
                                                         uint32_t nvec) {
    const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);

    _Pragma("clang loop pipeline(disable) unroll(disable)")
    for (uint32_t i = 0; i + 1 < nvec; i += 2) {
        HVX_VectorPair sigp = hvx_vec_fast_sigmoid_f32_guard_pair_2it(vsrc0[i + 0], vsrc0[i + 1], v_one, v_max_exp, v_min_exp);
#if __HVX_ARCH__ >= 79
        vdst[i + 0]         = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(sigp), vsrc1[i + 0]);
        vdst[i + 1]         = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(sigp), vsrc1[i + 1]);
#else
        vdst[i + 0]         = hvx_vec_mul_f32_f32(Q6_V_lo_W(sigp), vsrc1[i + 0]);
        vdst[i + 1]         = hvx_vec_mul_f32_f32(Q6_V_hi_W(sigp), vsrc1[i + 1]);
#endif
    }
}

static __attribute__((noinline)) void hvx_sigglu_f32_tail(HVX_Vector * restrict vdst,
                                                          const HVX_Vector * restrict vsrc0,
                                                          const HVX_Vector * restrict vsrc1,
                                                          uint32_t nloe) {
    const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector v_max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector v_min_exp = hvx_vec_splat_f32(-87.0f);

    HVX_Vector sig = hvx_vec_fast_sigmoid_f32_guard_2it(vsrc0[0], v_one, v_max_exp, v_min_exp);
#if __HVX_ARCH__ >= 79
    HVX_Vector res = Q6_Vsf_vmpy_VsfVsf(sig, vsrc1[0]);
#else
    HVX_Vector res = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(sig, vsrc1[0]));
#endif
    hvx_vec_store_a((void *) vdst, nloe * sizeof(float), res);
}

static inline void hvx_sigglu_f32_aa(uint8_t * restrict dst, const uint8_t * restrict src0, const uint8_t * restrict src1, uint32_t n) {
    assert((unsigned long) dst  % 128 == 0);
    assert((unsigned long) src0 % 128 == 0);
    assert((unsigned long) src1 % 128 == 0);

    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;
    const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;

    const uint32_t epv  = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    uint32_t       i    = 0;

    if (nvec >= 2) {
        const uint32_t nvec2 = nvec & ~1u;
        hvx_sigglu_f32_vec(vdst, vsrc0, vsrc1, nvec2);
        i = nvec2;
    }
    if (i < nvec) {
        hvx_sigglu_f32_tail(vdst + i, vsrc0 + i, vsrc1 + i, epv);
    }
    if (nloe) {
        hvx_sigglu_f32_tail(vdst + nvec, vsrc0 + nvec, vsrc1 + nvec, nloe);
    }
}

// sigglu(x, g) = sigmoid(x) * g
static void sigglu_f32(const float * restrict src0,
                       const float * restrict src1,
                       float * restrict dst,
                       const uint32_t num_rows,
                       const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;

    if ((size_t) nc * sizeof(float) == src0_row_size_aligned) {
        hvx_sigglu_f32_aa((uint8_t *) dst, (const uint8_t *) src0, (const uint8_t *) src1, num_rows * (uint32_t) nc);
        return;
    }

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        const uint8_t * restrict src0_ptr = (const uint8_t *) src0 + (ib * src0_row_size_aligned);
        const uint8_t * restrict src1_ptr = (const uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr        = (uint8_t *) dst + (ib * dst_row_size_aligned);

        hvx_sigglu_f32_aa(dst_ptr, src0_ptr, src1_ptr, nc);
    }
}

static __attribute__((noinline)) void hvx_swiglu_f16_vec(HVX_Vector * restrict vdst,
                                                         const HVX_Vector * restrict vsrc0,
                                                         const HVX_Vector * restrict vsrc1,
                                                         uint32_t nvec) {
#if __HVX_ARCH__ >= 81
    _Pragma("clang loop unroll(disable)")
    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector x   = vsrc0[i];
        HVX_Vector sig = hvx_vec_fast_sigmoid_f16(x);
#if __HVX_ARCH__ >= 85
        vdst[i]        = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vmpy_VhfVhf(x, sig), vsrc1[i]);
#else
        vdst[i]        = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x, sig), vsrc1[i]));
#endif
    }
#else
    _Pragma("clang loop pipeline(disable) unroll(disable)")
    for (uint32_t i = 0; i + 1 < nvec; i += 2) {
        HVX_Vector     x0   = vsrc0[i + 0];
        HVX_Vector     x1   = vsrc0[i + 1];
        HVX_VectorPair sigp = hvx_vec_fast_sigmoid_f16_pair(x0, x1);
        vdst[i + 0]         = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x0, Q6_V_lo_W(sigp)), vsrc1[i + 0]));
        vdst[i + 1]         = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x1, Q6_V_hi_W(sigp)), vsrc1[i + 1]));
    }
#endif
}

static __attribute__((noinline)) void hvx_swiglu_f16_tail(HVX_Vector * restrict vdst,
                                                          const HVX_Vector * restrict vsrc0,
                                                          const HVX_Vector * restrict vsrc1,
                                                          uint32_t nloe) {
    HVX_Vector x   = vsrc0[0];
    HVX_Vector sig = hvx_vec_fast_sigmoid_f16(x);
#if __HVX_ARCH__ >= 85
    HVX_Vector res = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vmpy_VhfVhf(x, sig), vsrc1[0]);
#else
    HVX_Vector res = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x, sig), vsrc1[0]));
#endif
    hvx_vec_store_a((void *) vdst, nloe * sizeof(_Float16), res);
}

static inline void hvx_swiglu_f16_aa(uint8_t * restrict dst, const uint8_t * restrict src0, const uint8_t * restrict src1, uint32_t n) {
    assert((unsigned long) dst  % 128 == 0);
    assert((unsigned long) src0 % 128 == 0);
    assert((unsigned long) src1 % 128 == 0);

    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;
    const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;

    const uint32_t epv  = 128 / sizeof(_Float16);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    uint32_t       i    = 0;

#if __HVX_ARCH__ >= 81
    if (nvec) {
        hvx_swiglu_f16_vec(vdst, vsrc0, vsrc1, nvec);
        i = nvec;
    }
#else
    if (nvec >= 2) {
        const uint32_t nvec2 = nvec & ~1u;
        hvx_swiglu_f16_vec(vdst, vsrc0, vsrc1, nvec2);
        i = nvec2;
    }
    if (i < nvec) {
        hvx_swiglu_f16_tail(vdst + i, vsrc0 + i, vsrc1 + i, epv);
    }
#endif
    (void) i;
    if (nloe) {
        hvx_swiglu_f16_tail(vdst + nvec, vsrc0 + nvec, vsrc1 + nvec, nloe);
    }
}

// swiglu(x, g) = x * sigmoid(x) * g
static void swiglu_f16(const _Float16 * restrict src0,
                       const _Float16 * restrict src1,
                       _Float16 * restrict dst,
                       const uint32_t num_rows,
                       const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;

    if ((size_t) nc * sizeof(_Float16) == src0_row_size_aligned) {
        hvx_swiglu_f16_aa((uint8_t *) dst, (const uint8_t *) src0, (const uint8_t *) src1, num_rows * (uint32_t) nc);
        return;
    }

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        const uint8_t * restrict src0_ptr = (const uint8_t *) src0 + (ib * src0_row_size_aligned);
        const uint8_t * restrict src1_ptr = (const uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr        = (uint8_t *) dst + (ib * dst_row_size_aligned);

        hvx_swiglu_f16_aa(dst_ptr, src0_ptr, src1_ptr, nc);
    }
}

static __attribute__((noinline)) void hvx_swiglu_oai_f16_vec(HVX_Vector * restrict vdst,
                                                             const HVX_Vector * restrict vsrc0,
                                                             const HVX_Vector * restrict vsrc1,
                                                             _Float16 alpha,
                                                             _Float16 limit,
                                                             uint32_t nvec) {
    const HVX_Vector v_alpha     = hvx_vec_splat_f16(alpha);
    const HVX_Vector v_limit     = hvx_vec_splat_f16(limit);
    const HVX_Vector v_neg_limit = hvx_vec_splat_f16(-limit);
    const HVX_Vector v_one       = hvx_vec_splat_f16((_Float16) 1.0f);

    _Pragma("clang loop unroll(disable)")
    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector x = Q6_Vhf_vmin_VhfVhf(v_limit, vsrc0[i]);
#if __HVX_ARCH__ >= 85
        HVX_Vector ax = Q6_Vhf_vmpy_VhfVhf(x, v_alpha);
#else
        HVX_Vector ax = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(x, v_alpha));
#endif
        HVX_Vector s = hvx_vec_fast_sigmoid_f16(ax);
#if __HVX_ARCH__ >= 85
        HVX_Vector g = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmax_VhfVhf(v_neg_limit, Q6_Vhf_vmin_VhfVhf(v_limit, vsrc1[i])), v_one);
        vdst[i] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vmpy_VhfVhf(x, s), g);
#else
        HVX_Vector g = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(
            Q6_Vhf_vmax_VhfVhf(v_neg_limit, Q6_Vhf_vmin_VhfVhf(v_limit, vsrc1[i])), v_one));
        vdst[i] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x, s), g));
#endif
    }
}

static __attribute__((noinline)) void hvx_swiglu_oai_f16_tail(HVX_Vector * restrict vdst,
                                                              const HVX_Vector * restrict vsrc0,
                                                              const HVX_Vector * restrict vsrc1,
                                                              _Float16 alpha,
                                                              _Float16 limit,
                                                              uint32_t nloe) {
    const HVX_Vector v_alpha     = hvx_vec_splat_f16(alpha);
    const HVX_Vector v_limit     = hvx_vec_splat_f16(limit);
    const HVX_Vector v_neg_limit = hvx_vec_splat_f16(-limit);
    const HVX_Vector v_one       = hvx_vec_splat_f16((_Float16) 1.0f);
    HVX_Vector x = Q6_Vhf_vmin_VhfVhf(v_limit, vsrc0[0]);
#if __HVX_ARCH__ >= 85
    HVX_Vector ax = Q6_Vhf_vmpy_VhfVhf(x, v_alpha);
#else
    HVX_Vector ax = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(x, v_alpha));
#endif
    HVX_Vector s = hvx_vec_fast_sigmoid_f16(ax);
#if __HVX_ARCH__ >= 85
    HVX_Vector g   = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmax_VhfVhf(v_neg_limit, Q6_Vhf_vmin_VhfVhf(v_limit, vsrc1[0])), v_one);
    HVX_Vector res = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vmpy_VhfVhf(x, s), g);
#else
    HVX_Vector g   = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(
        Q6_Vhf_vmax_VhfVhf(v_neg_limit, Q6_Vhf_vmin_VhfVhf(v_limit, vsrc1[0])), v_one));
    HVX_Vector res = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x, s), g));
#endif
    hvx_vec_store_a((void *) vdst, nloe * sizeof(_Float16), res);
}

static inline void hvx_swiglu_oai_f16_aa(uint8_t * restrict dst, const uint8_t * restrict src0, const uint8_t * restrict src1, _Float16 alpha, _Float16 limit, uint32_t n) {
    assert((unsigned long) dst  % 128 == 0);
    assert((unsigned long) src0 % 128 == 0);
    assert((unsigned long) src1 % 128 == 0);

    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;
    const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;

    const uint32_t epv  = 128 / sizeof(_Float16);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;

    if (nvec) {
        hvx_swiglu_oai_f16_vec(vdst, vsrc0, vsrc1, alpha, limit, nvec);
    }
    if (nloe) {
        hvx_swiglu_oai_f16_tail(vdst + nvec, vsrc0 + nvec, vsrc1 + nvec, alpha, limit, nloe);
    }
}

// out = x * sigmoid(alpha * x) * (clamp(y, -limit, limit) + 1.f)
static void swiglu_oai_f16(const _Float16 * restrict src0,
                           const _Float16 * restrict src1,
                           _Float16 * restrict dst,
                           const uint32_t num_rows,
                           const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;
    const _Float16 alpha = hex_f32_to_f16(((const float *) (gctx->octx->op_params))[2]);
    const _Float16 limit = hex_f32_to_f16(((const float *) (gctx->octx->op_params))[3]);

    if ((size_t) nc * sizeof(_Float16) == src0_row_size_aligned) {
        hvx_swiglu_oai_f16_aa((uint8_t *) dst, (const uint8_t *) src0, (const uint8_t *) src1, alpha, limit, num_rows * (uint32_t) nc);
        return;
    }

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        const uint8_t * restrict src0_ptr = (const uint8_t *) src0 + (ib * src0_row_size_aligned);
        const uint8_t * restrict src1_ptr = (const uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr        = (uint8_t *) dst + (ib * dst_row_size_aligned);

        hvx_swiglu_oai_f16_aa(dst_ptr, src0_ptr, src1_ptr, alpha, limit, nc);
    }
}

static __attribute__((noinline)) void hvx_swiglu_clamp_f16_vec(HVX_Vector * restrict vdst,
                                                               const HVX_Vector * restrict vsrc0,
                                                               const HVX_Vector * restrict vsrc1,
                                                               _Float16 limit,
                                                               uint32_t nvec) {
    const HVX_Vector v_limit     = hvx_vec_splat_f16(limit);
    const HVX_Vector v_neg_limit = hvx_vec_splat_f16(-limit);

    _Pragma("clang loop unroll(disable)")
    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector x = Q6_Vhf_vmin_VhfVhf(v_limit, vsrc0[i]);
        HVX_Vector s = hvx_vec_fast_sigmoid_f16(x);
        HVX_Vector g = Q6_Vhf_vmax_VhfVhf(v_neg_limit, Q6_Vhf_vmin_VhfVhf(v_limit, vsrc1[i]));
#if __HVX_ARCH__ >= 85
        vdst[i] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vmpy_VhfVhf(x, s), g);
#else
        vdst[i] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x, s), g));
#endif
    }
}

static __attribute__((noinline)) void hvx_swiglu_clamp_f16_tail(HVX_Vector * restrict vdst,
                                                                const HVX_Vector * restrict vsrc0,
                                                                const HVX_Vector * restrict vsrc1,
                                                                _Float16 limit,
                                                                uint32_t nloe) {
    const HVX_Vector v_limit     = hvx_vec_splat_f16(limit);
    const HVX_Vector v_neg_limit = hvx_vec_splat_f16(-limit);
    HVX_Vector x = Q6_Vhf_vmin_VhfVhf(v_limit, vsrc0[0]);
    HVX_Vector s = hvx_vec_fast_sigmoid_f16(x);
    HVX_Vector g = Q6_Vhf_vmax_VhfVhf(v_neg_limit, Q6_Vhf_vmin_VhfVhf(v_limit, vsrc1[0]));
#if __HVX_ARCH__ >= 85
    HVX_Vector res = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vmpy_VhfVhf(x, s), g);
#else
    HVX_Vector res = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x, s), g));
#endif
    hvx_vec_store_a((void *) vdst, nloe * sizeof(_Float16), res);
}

static inline void hvx_swiglu_clamp_f16_aa(uint8_t * restrict dst, const uint8_t * restrict src0, const uint8_t * restrict src1, _Float16 limit, uint32_t n) {
    assert((unsigned long) dst  % 128 == 0);
    assert((unsigned long) src0 % 128 == 0);
    assert((unsigned long) src1 % 128 == 0);

    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;
    const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;

    const uint32_t epv  = 128 / sizeof(_Float16);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;

    if (nvec) {
        hvx_swiglu_clamp_f16_vec(vdst, vsrc0, vsrc1, limit, nvec);
    }
    if (nloe) {
        hvx_swiglu_clamp_f16_tail(vdst + nvec, vsrc0 + nvec, vsrc1 + nvec, limit, nloe);
    }
}

static void swiglu_clamp_f16(const _Float16 * restrict src0,
                             const _Float16 * restrict src1,
                             _Float16 * restrict dst,
                             const uint32_t                 num_rows,
                             const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;
    const _Float16 limit = hex_f32_to_f16(((const float *) (gctx->octx->op_params))[3]);

    if ((size_t) nc * sizeof(_Float16) == src0_row_size_aligned) {
        hvx_swiglu_clamp_f16_aa((uint8_t *) dst, (const uint8_t *) src0, (const uint8_t *) src1, limit, num_rows * (uint32_t) nc);
        return;
    }

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        const uint8_t * restrict src0_ptr = (const uint8_t *) src0 + (ib * src0_row_size_aligned);
        const uint8_t * restrict src1_ptr = (const uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr        = (uint8_t *) dst + (ib * dst_row_size_aligned);

        hvx_swiglu_clamp_f16_aa(dst_ptr, src0_ptr, src1_ptr, limit, nc);
    }
}

// geglu(x, g) = gelu(x) * g, gelu via tanh approximation
static void geglu_f16(const _Float16 * restrict src0,
                      const _Float16 * restrict src1,
                      _Float16 * restrict dst,
                      const uint32_t num_rows,
                      const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;

    if ((size_t) nc * sizeof(_Float16) == src0_row_size_aligned) {
        hvx_geglu_f16_aa((uint8_t *) dst, (const uint8_t *) src0, (const uint8_t *) src1, num_rows * (uint32_t) nc);
        return;
    }

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        const uint8_t * restrict src0_ptr = (const uint8_t *) src0 + (ib * src0_row_size_aligned);
        const uint8_t * restrict src1_ptr = (const uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr        = (uint8_t *) dst + (ib * dst_row_size_aligned);

        hvx_geglu_f16_aa(dst_ptr, src0_ptr, src1_ptr, nc);
    }
}

static inline void hvx_reglu_f16_aa(uint8_t * restrict dst, const uint8_t * restrict src0, const uint8_t * restrict src1, uint32_t n) {
    assert((unsigned long) dst  % 128 == 0);
    assert((unsigned long) src0 % 128 == 0);
    assert((unsigned long) src1 % 128 == 0);

    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;
    const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;

    const uint32_t epv  = 128 / sizeof(_Float16);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;

    const HVX_Vector v_zero = Q6_V_vzero();

    uint32_t i = 0;

    _Pragma("unroll(4)")
    for (; i < nvec; i++) {
        HVX_Vector x = Q6_Vhf_vmax_VhfVhf(vsrc0[i], v_zero);
        vdst[i]      = hvx_vec_mul_f16_f16(x, vsrc1[i]);
    }

    if (nloe) {
        HVX_Vector x   = Q6_Vhf_vmax_VhfVhf(vsrc0[i], v_zero);
        HVX_Vector res = hvx_vec_mul_f16_f16(x, vsrc1[i]);
        hvx_vec_store_a((void *) &vdst[i], nloe * sizeof(_Float16), res);
    }
}

// reglu(x, g) = relu(x) * g
static void reglu_f16(const _Float16 * restrict src0,
                      const _Float16 * restrict src1,
                      _Float16 * restrict dst,
                      const uint32_t num_rows,
                      const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        const uint8_t * restrict src0_ptr = (const uint8_t *) src0 + (ib * src0_row_size_aligned);
        const uint8_t * restrict src1_ptr = (const uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr        = (uint8_t *) dst + (ib * dst_row_size_aligned);

        hvx_reglu_f16_aa(dst_ptr, src0_ptr, src1_ptr, nc);
    }
}

static __attribute__((noinline)) void hvx_sigglu_f16_vec(HVX_Vector * restrict vdst,
                                                         const HVX_Vector * restrict vsrc0,
                                                         const HVX_Vector * restrict vsrc1,
                                                         uint32_t nvec) {
#if __HVX_ARCH__ >= 81
    _Pragma("clang loop unroll(disable)")
    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector sig = hvx_vec_fast_sigmoid_f16(vsrc0[i]);
#if __HVX_ARCH__ >= 85
        vdst[i]        = Q6_Vhf_vmpy_VhfVhf(sig, vsrc1[i]);
#else
        vdst[i]        = hvx_vec_mul_f16_f16(sig, vsrc1[i]);
#endif
    }
#else
    for (uint32_t i = 0; i + 2 < nvec; i += 3) {
        HVX_Vector sig0 = hvx_vec_fast_sigmoid_f16(vsrc0[i + 0]);
        HVX_Vector sig1 = hvx_vec_fast_sigmoid_f16(vsrc0[i + 1]);
        HVX_Vector sig2 = hvx_vec_fast_sigmoid_f16(vsrc0[i + 2]);
        vdst[i + 0]     = hvx_vec_mul_f16_f16(sig0, vsrc1[i + 0]);
        vdst[i + 1]     = hvx_vec_mul_f16_f16(sig1, vsrc1[i + 1]);
        vdst[i + 2]     = hvx_vec_mul_f16_f16(sig2, vsrc1[i + 2]);
    }
#endif
}

static __attribute__((noinline)) void hvx_sigglu_f16_tail(HVX_Vector * restrict vdst,
                                                          const HVX_Vector * restrict vsrc0,
                                                          const HVX_Vector * restrict vsrc1,
                                                          uint32_t nloe) {
    HVX_Vector sig = hvx_vec_fast_sigmoid_f16(vsrc0[0]);
    HVX_Vector res = hvx_vec_mul_f16_f16(sig, vsrc1[0]);
    hvx_vec_store_a((void *) vdst, nloe * sizeof(_Float16), res);
}

static inline void hvx_sigglu_f16_aa(uint8_t * restrict dst, const uint8_t * restrict src0, const uint8_t * restrict src1, uint32_t n) {
    assert((unsigned long) dst  % 128 == 0);
    assert((unsigned long) src0 % 128 == 0);
    assert((unsigned long) src1 % 128 == 0);

    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;
    const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;

    const uint32_t epv  = 128 / sizeof(_Float16);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    uint32_t       i    = 0;

#if __HVX_ARCH__ >= 81
    if (nvec) {
        hvx_sigglu_f16_vec(vdst, vsrc0, vsrc1, nvec);
        i = nvec;
    }
#else
    if (nvec >= 3) {
        const uint32_t nvec3 = nvec - (nvec % 3);
        hvx_sigglu_f16_vec(vdst, vsrc0, vsrc1, nvec3);
        i = nvec3;
    }
#endif
    for (; i < nvec; i++) {
        hvx_sigglu_f16_tail(vdst + i, vsrc0 + i, vsrc1 + i, epv);
    }
    if (nloe) {
        hvx_sigglu_f16_tail(vdst + nvec, vsrc0 + nvec, vsrc1 + nvec, nloe);
    }
}

// sigglu(x, g) = sigmoid(x) * g
static void sigglu_f16(const _Float16 * restrict src0,
                       const _Float16 * restrict src1,
                       _Float16 * restrict dst,
                       const uint32_t num_rows,
                       const struct htp_glu_context * gctx) {
    htp_glu_op_preamble;

    if ((size_t) nc * sizeof(_Float16) == src0_row_size_aligned) {
        hvx_sigglu_f16_aa((uint8_t *) dst, (const uint8_t *) src0, (const uint8_t *) src1, num_rows * (uint32_t) nc);
        return;
    }

    for (uint32_t ib = 0; ib < num_rows; ib++) {
        const uint8_t * restrict src0_ptr = (const uint8_t *) src0 + (ib * src0_row_size_aligned);
        const uint8_t * restrict src1_ptr = (const uint8_t *) src1 + (ib * src1_row_size_aligned);
        uint8_t * restrict dst_ptr        = (uint8_t *) dst + (ib * dst_row_size_aligned);

        hvx_sigglu_f16_aa(dst_ptr, src0_ptr, src1_ptr, nc);
    }
}

struct glu_pipe_state {
    const struct htp_glu_context * gctx;
    uint32_t                       ir;
    uint32_t                       ir_end;
};

static bool glu_next_task(void * ctx, struct dma_pipe_task * task) {
    struct glu_pipe_state * s = (struct glu_pipe_state *) ctx;
    if (s->ir >= s->ir_end) {
        return false;
    }
    const uint32_t block_size = MIN((uint32_t) s->gctx->block, s->ir_end - s->ir);
    task->row = s->ir;
    task->off = 0;
    task->len = block_size;
    task->aux = 0;
    s->ir += block_size;
    return true;
}

static void glu_push_in(dma_queue * dma_q, void * ctx, const struct dma_pipe_task * task, void * in0_spad, void * in1_spad) {
    const struct htp_glu_context * gctx = ((struct glu_pipe_state *) ctx)->gctx;
    dma_queue_push(dma_q, dma_make_data(in0_spad, gctx->data_src0 + (size_t) task->row * gctx->src0_row_stride),
                   gctx->src0_row_size_aligned, gctx->src0_row_stride, gctx->src0_row_size, task->len);
    dma_queue_push(dma_q, dma_make_data(in1_spad, gctx->data_src1 + (size_t) task->row * gctx->src1_row_stride),
                   gctx->src1_row_size_aligned, gctx->src1_row_stride, gctx->src1_row_size, task->len);
}

static void glu_push_out(dma_queue * dma_q, void * ctx, const struct dma_pipe_task * task, void * out_spad) {
    const struct htp_glu_context * gctx = ((struct glu_pipe_state *) ctx)->gctx;
    dma_queue_push(dma_q, dma_make_data(gctx->data_dst + (size_t) task->row * gctx->dst_row_size, out_spad),
                   gctx->dst_row_size, gctx->dst_row_size_aligned, gctx->dst_row_size, task->len);
}

static void glu_compute_f32(void * ctx, const struct dma_pipe_task * task, void * out_spad, void * in0_spad, void * in1_spad) {
    const struct htp_glu_context * gctx = ((struct glu_pipe_state *) ctx)->gctx;
    glu_compute_f32_fn_t compute = (glu_compute_f32_fn_t) gctx->compute;
    compute((const float *) in0_spad, (const float *) in1_spad, (float *) out_spad, task->len, gctx);
}

static void glu_compute_f16(void * ctx, const struct dma_pipe_task * task, void * out_spad, void * in0_spad, void * in1_spad) {
    const struct htp_glu_context * gctx = ((struct glu_pipe_state *) ctx)->gctx;
    glu_compute_f16_fn_t compute = (glu_compute_f16_fn_t) gctx->compute;
    compute((const _Float16 *) in0_spad, (const _Float16 *) in1_spad, (_Float16 *) out_spad, task->len, gctx);
}

static void glu_thread_run(const htp_thread_t * th, unsigned int ith, const struct htp_glu_context * gctx, dma_pipe_compute_io2_fn compute) {
    const uint32_t src0_start_row = gctx->row_start + gctx->src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + gctx->src0_nrows_per_hvx, gctx->row_start + gctx->src0_nrows);
    if (src0_start_row >= src0_end_row) {
        return;
    }

    uint8_t * src0_spad_data = gctx->vtcm_src0 + (ith * gctx->vtcm_src0_size_per_hvx);
    uint8_t * src1_spad_data = gctx->vtcm_src1 + (ith * gctx->vtcm_src1_size_per_hvx);
    uint8_t * dst_spad_data  = gctx->vtcm_dst  + (ith * gctx->vtcm_dst_size_per_hvx);
    void *    in0_buf[2]     = { src0_spad_data, src0_spad_data + gctx->src0_spad_half_size };
    void *    in1_buf[2]     = { src1_spad_data, src1_spad_data + gctx->src1_spad_half_size };
    void *    out_buf[2]     = { dst_spad_data,  dst_spad_data  + gctx->dst_spad_half_size };

    struct glu_pipe_state s = {
        .gctx   = gctx,
        .ir     = src0_start_row,
        .ir_end = src0_end_row,
    };

    dma_pipe_io2_run(th->dma_q, th->trace, &s, in0_buf, in1_buf, out_buf,
                     glu_next_task, glu_push_in, compute, glu_push_out);
}

static void glu_f32_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    glu_thread_run(th, ith, (const struct htp_glu_context *) data, glu_compute_f32);
}

static void glu_f16_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    glu_thread_run(th, ith, (const struct htp_glu_context *) data, glu_compute_f16);
}

static int execute_op_glu_f32(struct htp_ops_context * octx) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    glu_compute_f32_fn_t compute_fn = NULL;
    const char *         op_type    = NULL;

    switch (octx->op) {
        case HTP_OP_GLU_SWIGLU:
            compute_fn = swiglu_f32;
            op_type    = "swiglu-f32";
            break;

        case HTP_OP_GLU_SWIGLU_OAI:
            compute_fn = swiglu_oai_f32;
            op_type    = "swiglu-oai-f32";
            break;

        case HTP_OP_GLU_SWIGLU_CLAMP:
            compute_fn = swiglu_clamp_f32;
            op_type    = "swiglu-clamp-f32";
            break;

        case HTP_OP_GLU_GEGLU:
            compute_fn = geglu_f32;
            op_type    = "geglu-f32";
            break;

        case HTP_OP_GLU_GEGLU_QUICK:
            compute_fn = geglu_quick_f32;
            op_type    = "geglu-quick-f32";
            break;

        case HTP_OP_GLU_GEGLU_ERF:
            compute_fn = geglu_erf_f32;
            op_type    = "geglu-erf-f32";
            break;

        case HTP_OP_GLU_REGLU:
            compute_fn = reglu_f32;
            op_type    = "reglu-f32";
            break;

        case HTP_OP_GLU_SIGMOID:
            compute_fn = sigglu_f32;
            op_type    = "sigglu-f32";
            break;

        default:
            FARF(ERROR, "Unsupported GLU Op %u\n", octx->op);
            return HTP_STATUS_NO_SUPPORT;
    }

    const struct htp_glu_kernel_params * kparams = (const struct htp_glu_kernel_params *) octx->kernel_params;

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t src0_nrows = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const size_t dst_row_size = dst->ne[0] * SIZEOF_FP32;

    uint32_t row_start = 0;
    uint32_t nrows     = src0_nrows;

    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(src0_nrows, 1, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        row_start = range.start;
        nrows     = range.count;
    }

    if (nrows == 0) {
        return HTP_STATUS_OK;
    }

    const uint32_t n_hvx = octx->n_hvx;

    // row_size   = bytes of useful data per row (what the kernel touches / what DMA copies).
    // row_stride = bytes between successive rows in DDR (may exceed row_size for non-contig src).
    const size_t nc_bytes        = dst_row_size;
    const size_t src0_row_size   = nc_bytes;
    const size_t src1_row_size   = nc_bytes;
    const size_t src0_row_stride = src0->nb[1];
    const size_t src1_row_stride = src1 ? src1->nb[1] : src0->nb[1];

    struct htp_glu_vtcm_layout L;
    htp_glu_vtcm_layout_build(&L, dst_row_size, n_hvx, kparams->vtcm_row_per_hvx);

    const size_t src0_row_size_aligned = L.row_size_aligned;
    const size_t src1_row_size_aligned = L.row_size_aligned;
    const size_t dst_row_size_aligned  = L.row_size_aligned;

    // Make sure the reserved vtcm size is sufficient
    if (kparams->vtcm_row_per_hvx == 0 || octx->ctx->vtcm_size < kparams->vtcm_size) {
        FARF(ERROR, "glu-%s : current VTCM reservation %zu is too small for even 1 row per thread, needed at least %zu\n", op_type, octx->ctx->vtcm_size,
             (src0_row_size_aligned + src1_row_size_aligned + dst_row_size_aligned) * n_hvx);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    if (src1) {
        FARF(HIGH, "%s: %ux%ux%ux%u x %ux%ux%ux%u -> %ux%ux%ux%u : src0-vtcm-size %zu src1-vtcm-size %zu dst-vtcm-size %zu\n",
             op_type, src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], src1->ne[0], src1->ne[1], src1->ne[2],
             src1->ne[3], dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3], L.src0_bytes_per_hvx * n_hvx,
             L.src1_bytes_per_hvx * n_hvx, L.dst_bytes_per_hvx * n_hvx);
    } else {
        FARF(HIGH, "%s: %ux%ux%ux%u -> %ux%ux%ux%u : src0-vtcm-size %zu src1-vtcm-size %zu dst-vtcm-size %zu\n", op_type,
             src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
             L.src0_bytes_per_hvx * n_hvx, L.src1_bytes_per_hvx * n_hvx, L.dst_bytes_per_hvx * n_hvx);
    }

    // Prepare context
    struct htp_glu_context gctx;
    gctx.octx    = octx;
    gctx.compute = (void *) compute_fn;
    gctx.op_str  = op_type;

    gctx.src0_nrows_per_hvx = fastdiv(nrows + n_hvx - 1, &octx->n_hvx_div);

    gctx.src0_row_size = src0_row_size;
    gctx.src1_row_size = src1_row_size;
    gctx.dst_row_size  = dst_row_size;

    gctx.src0_row_size_aligned = src0_row_size_aligned;
    gctx.src1_row_size_aligned = src1_row_size_aligned;
    gctx.dst_row_size_aligned  = dst_row_size_aligned;

    gctx.src0_row_stride = src0_row_stride;
    gctx.src1_row_stride = src1_row_stride;

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    gctx.vtcm_src0 = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    gctx.vtcm_src1 = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src1);
    gctx.vtcm_dst  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);

    gctx.vtcm_src0_size_per_hvx = (uint32_t) L.src0_bytes_per_hvx;
    gctx.vtcm_src1_size_per_hvx = (uint32_t) L.src1_bytes_per_hvx;
    gctx.vtcm_dst_size_per_hvx  = (uint32_t) L.dst_bytes_per_hvx;

    gctx.src0_spad_half_size = gctx.vtcm_src0_size_per_hvx >> 1;
    gctx.src1_spad_half_size = gctx.vtcm_src1_size_per_hvx >> 1;
    gctx.dst_spad_half_size  = gctx.vtcm_dst_size_per_hvx  >> 1;

    gctx.block      = L.block;
    gctx.src0_nrows = nrows;
    gctx.row_start  = row_start;

    gctx.nc = dst->ne[0];

    // Addresses and GLU logic
    dma_addr_t data_src0 = src0->data;
    dma_addr_t data_src1 = src1 ? src1->data : 0;

    if (!src1) {
         const int32_t swapped = octx->op_params[1];
         data_src1 = data_src0;
         gctx.src1_row_size = gctx.src0_row_size;

         size_t nc_in_bytes = gctx.nc * SIZEOF_FP32;
         if (swapped) {
             data_src0 += nc_in_bytes;
         } else {
             data_src1 += nc_in_bytes;
         }
    }

    gctx.data_src0 = data_src0;
    gctx.data_src1 = data_src1;
    gctx.data_dst  = dst->data;

    work_queue_run(octx->ctx->hvx_queue, glu_f32_thread, &gctx, n_hvx);
    return HTP_STATUS_OK;
}

static int execute_op_glu_f16(struct htp_ops_context * octx) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    glu_compute_f16_fn_t compute_fn = NULL;
    const char *         op_type    = NULL;

    switch (octx->op) {
        case HTP_OP_GLU_SWIGLU:
            compute_fn = swiglu_f16;
            op_type    = "swiglu-f16";
            break;

        case HTP_OP_GLU_SWIGLU_OAI:
            compute_fn = swiglu_oai_f16;
            op_type    = "swiglu-oai-f16";
            break;

        case HTP_OP_GLU_SWIGLU_CLAMP:
            compute_fn = swiglu_clamp_f16;
            op_type    = "swiglu-clamp-f16";
            break;

        case HTP_OP_GLU_GEGLU:
            compute_fn = geglu_f16;
            op_type    = "geglu-f16";
            break;

        case HTP_OP_GLU_REGLU:
            compute_fn = reglu_f16;
            op_type    = "reglu-f16";
            break;

        case HTP_OP_GLU_SIGMOID:
            compute_fn = sigglu_f16;
            op_type    = "sigglu-f16";
            break;

        default:
            FARF(ERROR, "Unsupported GLU Op %u\n", octx->op);
            return HTP_STATUS_NO_SUPPORT;
    }

    const struct htp_glu_kernel_params * kparams = (const struct htp_glu_kernel_params *) octx->kernel_params;

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t src0_nrows = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const size_t dst_row_size = dst->ne[0] * SIZEOF_FP16;

    uint32_t row_start = 0;
    uint32_t nrows     = src0_nrows;

    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(src0_nrows, 1, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        row_start = range.start;
        nrows     = range.count;
    }

    if (nrows == 0) {
        return HTP_STATUS_OK;
    }

    const uint32_t n_hvx = octx->n_hvx;

    // row_size   = bytes of useful data per row (what the kernel touches / what DMA copies).
    // row_stride = bytes between successive rows in DDR (may exceed row_size for non-contig src).
    const size_t nc_bytes        = dst_row_size;
    const size_t src0_row_size   = nc_bytes;
    const size_t src1_row_size   = nc_bytes;
    const size_t src0_row_stride = src0->nb[1];
    const size_t src1_row_stride = src1 ? src1->nb[1] : src0->nb[1];

    struct htp_glu_vtcm_layout L;
    htp_glu_vtcm_layout_build(&L, dst_row_size, n_hvx, kparams->vtcm_row_per_hvx);

    const size_t src0_row_size_aligned = L.row_size_aligned;
    const size_t src1_row_size_aligned = L.row_size_aligned;
    const size_t dst_row_size_aligned  = L.row_size_aligned;

    // Make sure the reserved vtcm size is sufficient
    if (kparams->vtcm_row_per_hvx == 0 || octx->ctx->vtcm_size < kparams->vtcm_size) {
        FARF(ERROR, "glu-%s : current VTCM reservation %zu is too small for even 1 row per thread, needed at least %zu\n", op_type, octx->ctx->vtcm_size,
             (src0_row_size_aligned + src1_row_size_aligned + dst_row_size_aligned) * n_hvx);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    if (src1) {
        FARF(HIGH, "%s: %ux%ux%ux%u x %ux%ux%ux%u -> %ux%ux%ux%u : src0-vtcm-size %zu src1-vtcm-size %zu dst-vtcm-size %zu\n",
             op_type, src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], src1->ne[0], src1->ne[1], src1->ne[2],
             src1->ne[3], dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3], L.src0_bytes_per_hvx * n_hvx,
             L.src1_bytes_per_hvx * n_hvx, L.dst_bytes_per_hvx * n_hvx);
    } else {
        FARF(HIGH, "%s: %ux%ux%ux%u -> %ux%ux%ux%u : src0-vtcm-size %zu src1-vtcm-size %zu dst-vtcm-size %zu\n", op_type,
             src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
             L.src0_bytes_per_hvx * n_hvx, L.src1_bytes_per_hvx * n_hvx, L.dst_bytes_per_hvx * n_hvx);
    }

    // Prepare context
    struct htp_glu_context gctx;
    gctx.octx    = octx;
    gctx.compute = (void *) compute_fn;
    gctx.op_str  = op_type;

    gctx.src0_nrows_per_hvx = fastdiv(nrows + n_hvx - 1, &octx->n_hvx_div);

    gctx.src0_row_size = src0_row_size;
    gctx.src1_row_size = src1_row_size;
    gctx.dst_row_size  = dst_row_size;

    gctx.src0_row_size_aligned = src0_row_size_aligned;
    gctx.src1_row_size_aligned = src1_row_size_aligned;
    gctx.dst_row_size_aligned  = dst_row_size_aligned;

    gctx.src0_row_stride = src0_row_stride;
    gctx.src1_row_stride = src1_row_stride;

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    gctx.vtcm_src0 = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    gctx.vtcm_src1 = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src1);
    gctx.vtcm_dst  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);

    gctx.vtcm_src0_size_per_hvx = (uint32_t) L.src0_bytes_per_hvx;
    gctx.vtcm_src1_size_per_hvx = (uint32_t) L.src1_bytes_per_hvx;
    gctx.vtcm_dst_size_per_hvx  = (uint32_t) L.dst_bytes_per_hvx;

    gctx.src0_spad_half_size = gctx.vtcm_src0_size_per_hvx >> 1;
    gctx.src1_spad_half_size = gctx.vtcm_src1_size_per_hvx >> 1;
    gctx.dst_spad_half_size  = gctx.vtcm_dst_size_per_hvx  >> 1;

    gctx.block      = L.block;
    gctx.src0_nrows = nrows;
    gctx.row_start  = row_start;

    gctx.nc = dst->ne[0];

    // Addresses and GLU logic
    dma_addr_t data_src0 = src0->data;
    dma_addr_t data_src1 = src1 ? src1->data : 0;

    if (!src1) {
         const int32_t swapped = octx->op_params[1];
         data_src1 = data_src0;
         gctx.src1_row_size = gctx.src0_row_size;

         size_t nc_in_bytes = gctx.nc * SIZEOF_FP16;
         if (swapped) {
             data_src0 += nc_in_bytes;
         } else {
             data_src1 += nc_in_bytes;
         }
    }

    gctx.data_src0 = data_src0;
    gctx.data_src1 = data_src1;
    gctx.data_dst  = dst->data;

    work_queue_run(octx->ctx->hvx_queue, glu_f16_thread, &gctx, n_hvx);
    return HTP_STATUS_OK;
}


int op_glu(struct htp_ops_context * octx) {
    switch (octx->src[0]->type) {
        case HTP_TYPE_F32:
            return execute_op_glu_f32(octx);

        case HTP_TYPE_F16:
            return execute_op_glu_f16(octx);

        default:
            return HTP_STATUS_NO_SUPPORT;
    }
}
