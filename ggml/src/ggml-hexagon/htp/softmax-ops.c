#include <HAP_farf.h>
#include <HAP_perf.h>

#include <math.h>
#include <string.h>

#include "dma-queue.h"
#include "dma-pipeline.h"
#include "work-queue.h"
#include "hvx-utils.h"
#include "hex-fastdiv.h"
#include "hex-common.h"
#include "htp-trace.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "htp-vtcm.h"
#include "htp/softmax-ops.h"
#include "hvx-flash-attn.h"

struct htp_softmax_context {
    struct htp_ops_context * octx;
    const struct htp_softmax_kernel_params * kparams;

    void *   prep;
    void *   softmax;

    dma_addr_t data_src0;
    dma_addr_t data_src1;
    dma_addr_t data_dst;

    uint8_t * vtcm_src0;
    uint8_t * vtcm_src1;
    uint8_t * vtcm_dst;
    uint8_t * vtcm_work;
    float *   vtcm_src2;

    uint32_t  vtcm_src0_size_per_hvx;
    uint32_t  vtcm_src1_size_per_hvx;
    uint32_t  vtcm_dst_size_per_hvx;
    uint32_t  vtcm_work_size_per_hvx;

    uint32_t  src0_spad_half_size;
    uint32_t  src1_spad_half_size;
    uint32_t  dst_spad_half_size;

    uint32_t  src0_row_size_aligned;
    uint32_t  src1_row_size_aligned;
    uint32_t  dst_row_size_aligned;

    bool     src0_f16;
    bool     dst_f16;
    bool     use_f16;
    bool     use_src2;

    uint32_t n_head;
    uint32_t n_head_log2;

    float    scale;
    float    max_bias;
    float    m0;
    float    m1;

    struct fastdiv_values div_ne01;
    struct fastdiv_values div_ne02;
    struct fastdiv_values div_ne12;
    struct fastdiv_values div_ne13;

    uint32_t src0_nrows_per_hvx;
    uint32_t row_start;
    uint32_t nrows;

    float    slopes[512] __attribute__((aligned(128)));
};

static inline HVX_Vector softmax_mul_f32(HVX_Vector a, HVX_Vector b) {
#if __HVX_ARCH__ >= 79
    return Q6_Vsf_vmpy_VsfVsf(a, b);
#else
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
#endif
}

static inline HVX_Vector softmax_sub_f32(HVX_Vector a, HVX_Vector b) {
#if __HVX_ARCH__ >= 79
    return Q6_Vsf_vsub_VsfVsf(a, b);
#else
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b));
#endif
}

static inline HVX_Vector softmax_scale_add_f32(HVX_Vector s, HVX_Vector scale_vec, HVX_Vector m) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(s, scale_vec), m));
}

static inline HVX_Vector softmax_scale_add_alibi_f32(HVX_Vector s, HVX_Vector scale_vec, HVX_Vector m, HVX_Vector slope_vec) {
#if __HVX_ARCH__ >= 79
    return Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s, scale_vec), Q6_Vsf_vmpy_VsfVsf(m, slope_vec));
#else
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s, scale_vec), Q6_Vqf32_vmpy_VsfVsf(m, slope_vec)));
#endif
}

static inline HVX_Vector softmax_max_tail(HVX_Vector cur_max, HVX_Vector v, int nloe, HVX_Vector neg_inf) {
    HVX_VectorPred q_mask = Q6_Q_vsetq_R(nloe * sizeof(float));
    return Q6_Vsf_vmax_VsfVsf(cur_max, Q6_V_vmux_QVV(q_mask, v, neg_inf));
}

typedef HVX_Vector (*softmax_prep_fn_t)(
    void * restrict dst,
    const void * restrict src0,
    const void * restrict mask,
    uint32_t ne00,
    float scale,
    float slope
);

static __attribute__((noinline)) HVX_Vector hvx_fast_softmax_prep_nomask(
    void * restrict dst,
    const void * restrict src0,
    const void * restrict mask,
    uint32_t ne00,
    float scale,
    float slope
) {
    (void) mask;
    (void) slope;
    const HVX_Vector * restrict v_src = (const HVX_Vector *) src0;
    HVX_Vector * restrict v_dst       = (HVX_Vector *) dst;

    const HVX_Vector neg_inf = hvx_vec_splat_f32(-INFINITY);
    HVX_Vector max0          = neg_inf;
    HVX_Vector max1          = neg_inf;

    const int nvec = (int) ne00 / VLEN_FP32;
    const int nloe = (int) ne00 % VLEN_FP32;
    const int n2   = nvec >> 1;

    if (scale == 1.0f) {
        _Pragma("clang loop unroll(disable)")
        for (int k = 0; k < n2; k++) {
            HVX_Vector v0    = v_src[2 * k + 0];
            HVX_Vector v1    = v_src[2 * k + 1];
            v_dst[2 * k + 0] = v0;
            v_dst[2 * k + 1] = v1;
            max0             = Q6_Vsf_vmax_VsfVsf(max0, v0);
            max1             = Q6_Vsf_vmax_VsfVsf(max1, v1);
        }

        if (nvec & 1) {
            HVX_Vector v0   = v_src[nvec - 1];
            v_dst[nvec - 1] = v0;
            max0            = Q6_Vsf_vmax_VsfVsf(max0, v0);
        }

        max0 = Q6_Vsf_vmax_VsfVsf(max0, max1);

        if (nloe > 0) {
            HVX_Vector v0 = v_src[nvec];
            hvx_vec_store_a(&v_dst[nvec], nloe * sizeof(float), v0);
            max0 = softmax_max_tail(max0, v0, nloe, neg_inf);
        }

        return hvx_vec_reduce_max_f32(max0);
    }

    const HVX_Vector scale_vec = hvx_vec_splat_f32(scale);

    _Pragma("clang loop unroll(disable)")
    for (int k = 0; k < n2; k++) {
        HVX_Vector v0    = softmax_mul_f32(v_src[2 * k + 0], scale_vec);
        HVX_Vector v1    = softmax_mul_f32(v_src[2 * k + 1], scale_vec);
        v_dst[2 * k + 0] = v0;
        v_dst[2 * k + 1] = v1;
        max0             = Q6_Vsf_vmax_VsfVsf(max0, v0);
        max1             = Q6_Vsf_vmax_VsfVsf(max1, v1);
    }

    if (nvec & 1) {
        HVX_Vector v0   = softmax_mul_f32(v_src[nvec - 1], scale_vec);
        v_dst[nvec - 1] = v0;
        max0            = Q6_Vsf_vmax_VsfVsf(max0, v0);
    }

    max0 = Q6_Vsf_vmax_VsfVsf(max0, max1);

    if (nloe > 0) {
        HVX_Vector v0 = softmax_mul_f32(v_src[nvec], scale_vec);
        hvx_vec_store_a(&v_dst[nvec], nloe * sizeof(float), v0);
        max0 = softmax_max_tail(max0, v0, nloe, neg_inf);
    }

    return hvx_vec_reduce_max_f32(max0);
}

static __attribute__((noinline)) HVX_Vector hvx_fast_softmax_prep_src16_nomask(
    void * restrict dst,
    const void * restrict src0,
    const void * restrict mask,
    uint32_t ne00,
    float scale,
    float slope
) {
    (void) mask;
    (void) slope;
    const HVX_Vector * restrict v_src = (const HVX_Vector *) src0;
    HVX_Vector * restrict v_dst       = (HVX_Vector *) dst;

    const HVX_Vector neg_inf = hvx_vec_splat_f32(-INFINITY);
    HVX_Vector max0          = neg_inf;
    HVX_Vector max1          = neg_inf;

    const int nvec_64 = (int) ne00 / VLEN_FP16;
    const int nloe_64 = (int) ne00 % VLEN_FP16;

    if (scale == 1.0f) {
        #pragma unroll(2)
        for (int i = 0; i < nvec_64; i++) {
            HVX_VectorPair p = hvx_vec_f16_to_f32(v_src[i]);
            HVX_Vector v0    = Q6_V_lo_W(p);
            HVX_Vector v1    = Q6_V_hi_W(p);

            v_dst[2 * i]     = v0;
            v_dst[2 * i + 1] = v1;
            max0             = Q6_Vsf_vmax_VsfVsf(max0, v0);
            max1             = Q6_Vsf_vmax_VsfVsf(max1, v1);
        }

        max0 = Q6_Vsf_vmax_VsfVsf(max0, max1);

        if (nloe_64 > 0) {
            HVX_VectorPair p = hvx_vec_f16_to_f32(v_src[nvec_64]);
            HVX_Vector v0    = Q6_V_lo_W(p);

            if (nloe_64 < VLEN_FP32) {
                hvx_vec_store_a(&v_dst[2 * nvec_64], nloe_64 * sizeof(float), v0);
                max0 = softmax_max_tail(max0, v0, nloe_64, neg_inf);
            } else {
                v_dst[2 * nvec_64] = v0;
                max0               = Q6_Vsf_vmax_VsfVsf(max0, v0);

                if (nloe_64 > VLEN_FP32) {
                    HVX_Vector v1 = Q6_V_hi_W(p);
                    hvx_vec_store_a(&v_dst[2 * nvec_64 + 1], (nloe_64 - VLEN_FP32) * sizeof(float), v1);
                    max0 = softmax_max_tail(max0, v1, nloe_64 - VLEN_FP32, neg_inf);
                }
            }
        }

        return hvx_vec_reduce_max_f32(max0);
    }

    const HVX_Vector scale_vec = hvx_vec_splat_f32(scale);

    _Pragma("clang loop unroll(disable)")
    for (int i = 0; i < nvec_64; i++) {
        HVX_VectorPair p = hvx_vec_f16_to_f32(v_src[i]);
        HVX_Vector v0    = softmax_mul_f32(Q6_V_lo_W(p), scale_vec);
        HVX_Vector v1    = softmax_mul_f32(Q6_V_hi_W(p), scale_vec);

        v_dst[2 * i]     = v0;
        v_dst[2 * i + 1] = v1;
        max0             = Q6_Vsf_vmax_VsfVsf(max0, v0);
        max1             = Q6_Vsf_vmax_VsfVsf(max1, v1);
    }

    max0 = Q6_Vsf_vmax_VsfVsf(max0, max1);

    if (nloe_64 > 0) {
        HVX_VectorPair p = hvx_vec_f16_to_f32(v_src[nvec_64]);
        HVX_Vector v0    = softmax_mul_f32(Q6_V_lo_W(p), scale_vec);

        if (nloe_64 < VLEN_FP32) {
            hvx_vec_store_a(&v_dst[2 * nvec_64], nloe_64 * sizeof(float), v0);
            max0 = softmax_max_tail(max0, v0, nloe_64, neg_inf);
        } else {
            v_dst[2 * nvec_64] = v0;
            max0               = Q6_Vsf_vmax_VsfVsf(max0, v0);

            if (nloe_64 > VLEN_FP32) {
                HVX_Vector v1 = softmax_mul_f32(Q6_V_hi_W(p), scale_vec);
                hvx_vec_store_a(&v_dst[2 * nvec_64 + 1], (nloe_64 - VLEN_FP32) * sizeof(float), v1);
                max0 = softmax_max_tail(max0, v1, nloe_64 - VLEN_FP32, neg_inf);
            }
        }
    }

    return hvx_vec_reduce_max_f32(max0);
}

static __attribute__((noinline)) HVX_Vector hvx_fast_softmax_prep_f16(
    void * restrict dst,
    const void * restrict src0,
    const void * restrict mask,
    uint32_t ne00,
    float scale,
    float slope
) {
    const HVX_Vector * restrict v_src  = (const HVX_Vector *) src0;
    HVX_Vector * restrict v_dst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict v_mask = (const HVX_Vector *) mask;

    const HVX_Vector scale_vec = hvx_vec_splat_f32(scale);
    const HVX_Vector slope_vec = hvx_vec_splat_f32(slope);
    const HVX_Vector neg_inf   = hvx_vec_splat_f32(-INFINITY);
    HVX_Vector max0            = neg_inf;
    HVX_Vector max1            = neg_inf;

    const int nvec_64 = (int) ne00 / VLEN_FP16;
    const int nloe_64 = (int) ne00 % VLEN_FP16;

    if (slope == 1.0f) {
        if (scale == 1.0f) {
            _Pragma("clang loop unroll(disable)")
            for (int i = 0; i < nvec_64; i++) {
                HVX_VectorPair p = hvx_vec_f16_to_f32(v_mask[i]);
                HVX_Vector v0    = hvx_vec_add_f32_f32(v_src[2 * i],     Q6_V_lo_W(p));
                HVX_Vector v1    = hvx_vec_add_f32_f32(v_src[2 * i + 1], Q6_V_hi_W(p));

                v_dst[2 * i]     = v0;
                v_dst[2 * i + 1] = v1;
                max0             = Q6_Vsf_vmax_VsfVsf(max0, v0);
                max1             = Q6_Vsf_vmax_VsfVsf(max1, v1);
            }
        } else {
            #pragma unroll(2)
            for (int i = 0; i < nvec_64; i++) {
                HVX_VectorPair p = hvx_vec_f16_to_f32(v_mask[i]);
                HVX_Vector v0    = softmax_scale_add_f32(v_src[2 * i],     scale_vec, Q6_V_lo_W(p));
                HVX_Vector v1    = softmax_scale_add_f32(v_src[2 * i + 1], scale_vec, Q6_V_hi_W(p));

                v_dst[2 * i]     = v0;
                v_dst[2 * i + 1] = v1;
                max0             = Q6_Vsf_vmax_VsfVsf(max0, v0);
                max1             = Q6_Vsf_vmax_VsfVsf(max1, v1);
            }
        }
    } else {
        #pragma unroll(2)
        for (int i = 0; i < nvec_64; i++) {
            HVX_VectorPair p = hvx_vec_f16_to_f32(v_mask[i]);
            HVX_Vector v0    = softmax_scale_add_alibi_f32(v_src[2 * i],     scale_vec, Q6_V_lo_W(p), slope_vec);
            HVX_Vector v1    = softmax_scale_add_alibi_f32(v_src[2 * i + 1], scale_vec, Q6_V_hi_W(p), slope_vec);

            v_dst[2 * i]     = v0;
            v_dst[2 * i + 1] = v1;
            max0             = Q6_Vsf_vmax_VsfVsf(max0, v0);
            max1             = Q6_Vsf_vmax_VsfVsf(max1, v1);
        }
    }

    max0 = Q6_Vsf_vmax_VsfVsf(max0, max1);

    if (nloe_64 > 0) {
        HVX_VectorPair p = hvx_vec_f16_to_f32(v_mask[nvec_64]);
        HVX_Vector m0    = Q6_V_lo_W(p);
        HVX_Vector s0    = v_src[2 * nvec_64];
        HVX_Vector v0    = softmax_scale_add_alibi_f32(s0, scale_vec, m0, slope_vec);

        if (nloe_64 < VLEN_FP32) {
            hvx_vec_store_a(&v_dst[2 * nvec_64], nloe_64 * sizeof(float), v0);
            max0 = softmax_max_tail(max0, v0, nloe_64, neg_inf);
        } else {
            v_dst[2 * nvec_64] = v0;
            max0               = Q6_Vsf_vmax_VsfVsf(max0, v0);

            if (nloe_64 > VLEN_FP32) {
                HVX_Vector m1 = Q6_V_hi_W(p);
                HVX_Vector s1 = v_src[2 * nvec_64 + 1];
                HVX_Vector v1 = softmax_scale_add_alibi_f32(s1, scale_vec, m1, slope_vec);
                hvx_vec_store_a(&v_dst[2 * nvec_64 + 1], (nloe_64 - VLEN_FP32) * sizeof(float), v1);
                max0 = softmax_max_tail(max0, v1, nloe_64 - VLEN_FP32, neg_inf);
            }
        }
    }

    return hvx_vec_reduce_max_f32(max0);
}

static __attribute__((noinline)) HVX_Vector hvx_fast_softmax_prep_f32(
    void * restrict dst,
    const void * restrict src0,
    const void * restrict mask,
    uint32_t ne00,
    float scale,
    float slope
) {
    const HVX_Vector * restrict v_src  = (const HVX_Vector *) src0;
    HVX_Vector * restrict v_dst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict v_mask = (const HVX_Vector *) mask;

    const HVX_Vector scale_vec = hvx_vec_splat_f32(scale);
    const HVX_Vector slope_vec = hvx_vec_splat_f32(slope);
    const HVX_Vector neg_inf   = hvx_vec_splat_f32(-INFINITY);
    HVX_Vector max0            = neg_inf;
    HVX_Vector max1            = neg_inf;

    const int nvec = (int) ne00 / VLEN_FP32;
    const int nloe = (int) ne00 % VLEN_FP32;
    const int n2   = nvec >> 1;

    if (slope == 1.0f) {
        if (scale == 1.0f) {
            _Pragma("clang loop unroll(disable)")
            for (int k = 0; k < n2; k++) {
                HVX_Vector v0    = hvx_vec_add_f32_f32(v_src[2 * k + 0], v_mask[2 * k + 0]);
                HVX_Vector v1    = hvx_vec_add_f32_f32(v_src[2 * k + 1], v_mask[2 * k + 1]);
                v_dst[2 * k + 0] = v0;
                v_dst[2 * k + 1] = v1;
                max0             = Q6_Vsf_vmax_VsfVsf(max0, v0);
                max1             = Q6_Vsf_vmax_VsfVsf(max1, v1);
            }
        } else {
            _Pragma("clang loop unroll(disable)")
            for (int k = 0; k < n2; k++) {
                HVX_Vector v0    = softmax_scale_add_f32(v_src[2 * k + 0], scale_vec, v_mask[2 * k + 0]);
                HVX_Vector v1    = softmax_scale_add_f32(v_src[2 * k + 1], scale_vec, v_mask[2 * k + 1]);
                v_dst[2 * k + 0] = v0;
                v_dst[2 * k + 1] = v1;
                max0             = Q6_Vsf_vmax_VsfVsf(max0, v0);
                max1             = Q6_Vsf_vmax_VsfVsf(max1, v1);
            }
        }
    } else {
        _Pragma("clang loop unroll(disable)")
        for (int k = 0; k < n2; k++) {
            HVX_Vector v0 = softmax_scale_add_alibi_f32(v_src[2 * k + 0], scale_vec, v_mask[2 * k + 0], slope_vec);
            HVX_Vector v1 = softmax_scale_add_alibi_f32(v_src[2 * k + 1], scale_vec, v_mask[2 * k + 1], slope_vec);

            v_dst[2 * k + 0] = v0;
            v_dst[2 * k + 1] = v1;
            max0             = Q6_Vsf_vmax_VsfVsf(max0, v0);
            max1             = Q6_Vsf_vmax_VsfVsf(max1, v1);
        }
    }

    if (nvec & 1) {
        HVX_Vector v0   = softmax_scale_add_alibi_f32(v_src[nvec - 1], scale_vec, v_mask[nvec - 1], slope_vec);
        v_dst[nvec - 1] = v0;
        max0            = Q6_Vsf_vmax_VsfVsf(max0, v0);
    }

    max0 = Q6_Vsf_vmax_VsfVsf(max0, max1);

    if (nloe > 0) {
        HVX_Vector v0 = softmax_scale_add_alibi_f32(v_src[nvec], scale_vec, v_mask[nvec], slope_vec);
        hvx_vec_store_a(&v_dst[nvec], nloe * sizeof(float), v0);
        max0 = softmax_max_tail(max0, v0, nloe, neg_inf);
    }

    return hvx_vec_reduce_max_f32(max0);
}

static __attribute__((noinline)) HVX_Vector hvx_fast_softmax_prep_src16_mask_f16(
    void * restrict dst,
    const void * restrict src0,
    const void * restrict mask,
    uint32_t ne00,
    float scale,
    float slope
) {
    const HVX_Vector * restrict v_src  = (const HVX_Vector *) src0;
    HVX_Vector * restrict v_dst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict v_mask = (const HVX_Vector *) mask;

    const HVX_Vector scale_vec = hvx_vec_splat_f32(scale);
    const HVX_Vector slope_vec = hvx_vec_splat_f32(slope);
    const HVX_Vector neg_inf   = hvx_vec_splat_f32(-INFINITY);
    HVX_Vector max0            = neg_inf;
    HVX_Vector max1            = neg_inf;

    const int nvec_64 = (int) ne00 / VLEN_FP16;
    const int nloe_64 = (int) ne00 % VLEN_FP16;

    if (slope == 1.0f) {
        #pragma unroll(2)
        for (int i = 0; i < nvec_64; i++) {
            HVX_VectorPair ps = hvx_vec_f16_to_f32(v_src[i]);
            HVX_VectorPair pm = hvx_vec_f16_to_f32(v_mask[i]);

            HVX_Vector v0 = softmax_scale_add_f32(Q6_V_lo_W(ps), scale_vec, Q6_V_lo_W(pm));
            HVX_Vector v1 = softmax_scale_add_f32(Q6_V_hi_W(ps), scale_vec, Q6_V_hi_W(pm));

            v_dst[2 * i]     = v0;
            v_dst[2 * i + 1] = v1;
            max0             = Q6_Vsf_vmax_VsfVsf(max0, v0);
            max1             = Q6_Vsf_vmax_VsfVsf(max1, v1);
        }
    } else {
        #pragma unroll(2)
        for (int i = 0; i < nvec_64; i++) {
            HVX_VectorPair ps = hvx_vec_f16_to_f32(v_src[i]);
            HVX_VectorPair pm = hvx_vec_f16_to_f32(v_mask[i]);

            HVX_Vector v0 = softmax_scale_add_alibi_f32(Q6_V_lo_W(ps), scale_vec, Q6_V_lo_W(pm), slope_vec);
            HVX_Vector v1 = softmax_scale_add_alibi_f32(Q6_V_hi_W(ps), scale_vec, Q6_V_hi_W(pm), slope_vec);

            v_dst[2 * i]     = v0;
            v_dst[2 * i + 1] = v1;
            max0             = Q6_Vsf_vmax_VsfVsf(max0, v0);
            max1             = Q6_Vsf_vmax_VsfVsf(max1, v1);
        }
    }

    max0 = Q6_Vsf_vmax_VsfVsf(max0, max1);

    if (nloe_64 > 0) {
        HVX_VectorPair ps = hvx_vec_f16_to_f32(v_src[nvec_64]);
        HVX_VectorPair pm = hvx_vec_f16_to_f32(v_mask[nvec_64]);
        HVX_Vector v0     = softmax_scale_add_alibi_f32(Q6_V_lo_W(ps), scale_vec, Q6_V_lo_W(pm), slope_vec);

        if (nloe_64 < VLEN_FP32) {
            hvx_vec_store_a(&v_dst[2 * nvec_64], nloe_64 * sizeof(float), v0);
            max0 = softmax_max_tail(max0, v0, nloe_64, neg_inf);
        } else {
            v_dst[2 * nvec_64] = v0;
            max0               = Q6_Vsf_vmax_VsfVsf(max0, v0);

            if (nloe_64 > VLEN_FP32) {
                HVX_Vector v1 = softmax_scale_add_alibi_f32(Q6_V_hi_W(ps), scale_vec, Q6_V_hi_W(pm), slope_vec);
                hvx_vec_store_a(&v_dst[2 * nvec_64 + 1], (nloe_64 - VLEN_FP32) * sizeof(float), v1);
                max0 = softmax_max_tail(max0, v1, nloe_64 - VLEN_FP32, neg_inf);
            }
        }
    }

    return hvx_vec_reduce_max_f32(max0);
}

static __attribute__((noinline)) HVX_Vector hvx_fast_softmax_prep_src16_mask_f32(
    void * restrict dst,
    const void * restrict src0,
    const void * restrict mask,
    uint32_t ne00,
    float scale,
    float slope
) {
    const HVX_Vector * restrict v_src  = (const HVX_Vector *) src0;
    HVX_Vector * restrict v_dst        = (HVX_Vector *) dst;
    const HVX_Vector * restrict v_mask = (const HVX_Vector *) mask;

    const HVX_Vector scale_vec = hvx_vec_splat_f32(scale);
    const HVX_Vector slope_vec = hvx_vec_splat_f32(slope);
    const HVX_Vector neg_inf   = hvx_vec_splat_f32(-INFINITY);
    HVX_Vector max0            = neg_inf;
    HVX_Vector max1            = neg_inf;

    const int nvec_64 = (int) ne00 / VLEN_FP16;
    const int nloe_64 = (int) ne00 % VLEN_FP16;

    if (slope == 1.0f) {
        #pragma unroll(2)
        for (int i = 0; i < nvec_64; i++) {
            HVX_VectorPair ps = hvx_vec_f16_to_f32(v_src[i]);

            HVX_Vector v0 = softmax_scale_add_f32(Q6_V_lo_W(ps), scale_vec, v_mask[2 * i]);
            HVX_Vector v1 = softmax_scale_add_f32(Q6_V_hi_W(ps), scale_vec, v_mask[2 * i + 1]);

            v_dst[2 * i]     = v0;
            v_dst[2 * i + 1] = v1;
            max0             = Q6_Vsf_vmax_VsfVsf(max0, v0);
            max1             = Q6_Vsf_vmax_VsfVsf(max1, v1);
        }
    } else {
        #pragma unroll(2)
        for (int i = 0; i < nvec_64; i++) {
            HVX_VectorPair ps = hvx_vec_f16_to_f32(v_src[i]);

            HVX_Vector v0 = softmax_scale_add_alibi_f32(Q6_V_lo_W(ps), scale_vec, v_mask[2 * i],     slope_vec);
            HVX_Vector v1 = softmax_scale_add_alibi_f32(Q6_V_hi_W(ps), scale_vec, v_mask[2 * i + 1], slope_vec);

            v_dst[2 * i]     = v0;
            v_dst[2 * i + 1] = v1;
            max0             = Q6_Vsf_vmax_VsfVsf(max0, v0);
            max1             = Q6_Vsf_vmax_VsfVsf(max1, v1);
        }
    }

    max0 = Q6_Vsf_vmax_VsfVsf(max0, max1);

    if (nloe_64 > 0) {
        HVX_VectorPair ps = hvx_vec_f16_to_f32(v_src[nvec_64]);
        HVX_Vector m0     = v_mask[2 * nvec_64];
        HVX_Vector v0     = softmax_scale_add_alibi_f32(Q6_V_lo_W(ps), scale_vec, m0, slope_vec);

        if (nloe_64 < VLEN_FP32) {
            hvx_vec_store_a(&v_dst[2 * nvec_64], nloe_64 * sizeof(float), v0);
            max0 = softmax_max_tail(max0, v0, nloe_64, neg_inf);
        } else {
            v_dst[2 * nvec_64] = v0;
            max0               = Q6_Vsf_vmax_VsfVsf(max0, v0);

            if (nloe_64 > VLEN_FP32) {
                HVX_Vector m1 = v_mask[2 * nvec_64 + 1];
                HVX_Vector v1 = softmax_scale_add_alibi_f32(Q6_V_hi_W(ps), scale_vec, m1, slope_vec);
                hvx_vec_store_a(&v_dst[2 * nvec_64 + 1], (nloe_64 - VLEN_FP32) * sizeof(float), v1);
                max0 = softmax_max_tail(max0, v1, nloe_64 - VLEN_FP32, neg_inf);
            }
        }
    }

    return hvx_vec_reduce_max_f32(max0);
}

typedef void (*softmax_fn_t)(
    uint8_t * restrict work,
    uint8_t * restrict dst,
    const int num_elems,
    const float * restrict sink_ptr,
    HVX_Vector max_vec
);

static __attribute__((noinline)) HVX_Vector hvx_softmax_exp_sum_f32(
    HVX_Vector * restrict v_work,
    const int num_elems,
    HVX_Vector max_vec
) {
    const int nvec = num_elems / VLEN_FP32;
    const int nloe = num_elems % VLEN_FP32;

    HVX_Vector sum_vec = Q6_V_vzero();

    _Pragma("clang loop unroll(disable)")
    for (int k = 0; k < nvec; k++) {
        HVX_Vector e0 = hvx_vec_exp_f32(softmax_sub_f32(v_work[k], max_vec));
        sum_vec       = Q6_Vqf32_vadd_Vqf32Vsf(sum_vec, e0);
        v_work[k]     = e0;
    }

    if (nloe > 0) {
        HVX_VectorPred q_mask = Q6_Q_vsetq_R(nloe * sizeof(float));
        HVX_Vector     v3     = hvx_vec_exp_f32(softmax_sub_f32(v_work[nvec], max_vec));
        HVX_Vector     v3_pad = Q6_V_vmux_QVV(q_mask, v3, Q6_V_vzero());

        sum_vec      = Q6_Vqf32_vadd_Vqf32Vsf(sum_vec, v3_pad);
        v_work[nvec] = v3_pad;
    }

    return hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_vec));
}

#define DEFINE_HVX_FAST_SOFTMAX(SFX, HAS_SINK, DST_F16)                                                       \
static __attribute__((noinline)) void hvx_fast_softmax_##SFX(                                                 \
    uint8_t * restrict work,                                                                                  \
    uint8_t * restrict dst,                                                                                   \
    const int num_elems,                                                                                      \
    const float * restrict sink_ptr,                                                                          \
    HVX_Vector max_vec                                                                                        \
) {                                                                                                           \
    HVX_Vector * restrict v_work = (HVX_Vector *) work;                                                       \
    HVX_Vector * restrict v_dst  = (HVX_Vector *) dst;                                                        \
    (void) sink_ptr;                                                                                          \
    (void) v_dst;                                                                                             \
                                                                                                              \
    const int nvec = num_elems / VLEN_FP32;                                                                   \
    const int nloe = num_elems % VLEN_FP32;                                                                   \
    const int n2   = nvec >> 1;                                                                               \
                                                                                                              \
    float sink_exp_val = 0.0f;                                                                                \
    if (HAS_SINK) {                                                                                           \
        union { float f; uint32_t u; } u_max;                                                                 \
        u_max.u = (uint32_t) Q6_R_vextract_VR(max_vec, 0);                                                    \
        float sink_val = *sink_ptr;                                                                           \
        float max_val;                                                                                        \
        if (sink_val > u_max.f) {                                                                             \
            max_val      = sink_val;                                                                          \
            sink_exp_val = 1.0f;                                                                              \
        } else {                                                                                              \
            max_val      = u_max.f;                                                                           \
            sink_exp_val = expf(sink_val - max_val);                                                          \
        }                                                                                                     \
        max_vec = hvx_vec_splat_f32(max_val);                                                                 \
    }                                                                                                         \
                                                                                                              \
    HVX_Vector sum_vec = hvx_softmax_exp_sum_f32(v_work, num_elems, max_vec);                                 \
    if (HAS_SINK) {                                                                                           \
        sum_vec = hvx_vec_add_f32_f32(sum_vec, hvx_vec_splat_f32(sink_exp_val));                              \
    }                                                                                                         \
                                                                                                              \
    HVX_VectorPred pos_sum   = Q6_Q_vcmp_gt_VwVw(sum_vec, Q6_V_vzero());                                      \
    HVX_Vector     v4        = hvx_vec_inverse_f32(sum_vec);                                                  \
    HVX_Vector     scale_vec = Q6_V_vmux_QVV(pos_sum, v4, hvx_vec_splat_f32(1.0f));                           \
                                                                                                              \
    if (DST_F16) {                                                                                            \
        const int nvec_64 = num_elems / VLEN_FP16;                                                            \
        const int nloe_64 = num_elems % VLEN_FP16;                                                            \
                                                                                                              \
        _Pragma("clang loop unroll(disable)")                                                                 \
        for (int i = 0; i < nvec_64; i++) {                                                                   \
            HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(v_work[2 * i],     scale_vec);                               \
            HVX_Vector q1 = Q6_Vqf32_vmpy_VsfVsf(v_work[2 * i + 1], scale_vec);                               \
            v_dst[i]      = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0)));                    \
        }                                                                                                     \
                                                                                                              \
        if (nloe_64 > 0) {                                                                                    \
            HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(v_work[2 * nvec_64], scale_vec);                             \
            HVX_Vector q1 = (nloe_64 > VLEN_FP32)                                                             \
                ? Q6_Vqf32_vmpy_VsfVsf(v_work[2 * nvec_64 + 1], scale_vec)                                    \
                : Q6_V_vzero();                                                                               \
            HVX_Vector d  = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0)));                    \
            hvx_vec_store_a(&v_dst[nvec_64], nloe_64 * sizeof(__fp16), d);                                    \
        }                                                                                                     \
    } else {                                                                                                  \
        _Pragma("clang loop unroll(disable)")                                                                 \
        for (int k = 0; k < n2; k++) {                                                                        \
            v_work[2 * k + 0] = softmax_mul_f32(v_work[2 * k + 0], scale_vec);                                \
            v_work[2 * k + 1] = softmax_mul_f32(v_work[2 * k + 1], scale_vec);                                \
        }                                                                                                     \
                                                                                                              \
        if (nvec & 1) {                                                                                       \
            v_work[nvec - 1] = softmax_mul_f32(v_work[nvec - 1], scale_vec);                                  \
        }                                                                                                     \
                                                                                                              \
        if (nloe > 0) {                                                                                       \
            hvx_vec_store_a(&v_work[nvec], nloe * sizeof(float), softmax_mul_f32(v_work[nvec], scale_vec));   \
        }                                                                                                     \
    }                                                                                                         \
}

DEFINE_HVX_FAST_SOFTMAX(f32_nosink, 0, 0)
DEFINE_HVX_FAST_SOFTMAX(f32_sink,   1, 0)
DEFINE_HVX_FAST_SOFTMAX(f16_nosink, 0, 1)
DEFINE_HVX_FAST_SOFTMAX(f16_sink,   1, 1)

#undef DEFINE_HVX_FAST_SOFTMAX

static __attribute__((noinline)) HVX_Vector softmax_alibi_slopes_vec(
    uint32_t h,
    uint32_t n_head_log2,
    float ln_m0,
    float ln_m1
) {
    return hvx_alibi_slopes_ln(h, 1, n_head_log2, ln_m0, ln_m1);
}

static __attribute__((noinline)) void softmax_init_alibi_slopes(
    float * restrict slopes,
    uint32_t n_head,
    uint32_t n_head_log2,
    float m0,
    float m1
) {
    const float ln_m0 = logf(m0);
    const float ln_m1 = logf(m1);
    for (uint32_t h = 0; h < n_head; h += 32) {
        hvx_vmem(&slopes[h]) = softmax_alibi_slopes_vec(h, n_head_log2, ln_m0, ln_m1);
    }
}

static const softmax_prep_fn_t softmax_prep_kernels[HTP_SOFTMAX_KERNEL_COUNT] = {
    [HTP_SOFTMAX_KERNEL_NOMASK]         = hvx_fast_softmax_prep_nomask,
    [HTP_SOFTMAX_KERNEL_MASK_F32]       = hvx_fast_softmax_prep_f32,
    [HTP_SOFTMAX_KERNEL_MASK_F16]       = hvx_fast_softmax_prep_f16,
    [HTP_SOFTMAX_KERNEL_SRC16_NOMASK]   = hvx_fast_softmax_prep_src16_nomask,
    [HTP_SOFTMAX_KERNEL_SRC16_MASK_F32] = hvx_fast_softmax_prep_src16_mask_f32,
    [HTP_SOFTMAX_KERNEL_SRC16_MASK_F16] = hvx_fast_softmax_prep_src16_mask_f16,
};

static const softmax_fn_t softmax_kernels[2][2] = {
    { hvx_fast_softmax_f32_nosink, hvx_fast_softmax_f32_sink },
    { hvx_fast_softmax_f16_nosink, hvx_fast_softmax_f16_sink },
};

struct softmax_pipe_state {
    const struct htp_softmax_context * smctx;
    dma_addr_t                         data_src1;
    dma_addr_t                         cur_src0_addr;
    dma_addr_t                         cur_src1_addr;
    dma_addr_t                         cur_dst_addr;
    dma_addr_t                         src1_addr_ring[4];
    uint8_t *                          work_vtcm;
    size_t                             src0_row_size;
    size_t                             dst_row_size;
    size_t                             mask_row_size;
    size_t                             src0_row_size_aligned;
    size_t                             src1_row_size_aligned;
    size_t                             dst_row_size_aligned;
    uint32_t                           ne00, ne01, ne02, ne03;
    uint32_t                           ne12, ne13;
    uint32_t                           nb11, nb12, nb13;
    uint32_t                           i1, i2, i3, i12, i13;
    softmax_prep_fn_t                  prep;
    softmax_fn_t                       softmax_fn;
    float                              scale;
    float                              slope;
    const float *                      sink_ptr;
    uint32_t                           prev_i2;
    uint32_t                           r;
    uint32_t                           r_end;
    bool                               has_bias;
    bool                               has_sinks;
    bool                               dst_f16;
};

static bool softmax_next_task(void * ctx, struct dma_pipe_task * task) {
    struct softmax_pipe_state * s = (struct softmax_pipe_state *) ctx;
    if (s->r >= s->r_end) {
        return false;
    }
    task->row = s->r++;
    task->off = 0;
    task->len = 0;
    task->aux = s->i2;
    if (s->has_sinks) {
        if (++s->i1 == s->ne01) {
            s->i1 = 0;
            if (++s->i2 == s->ne02) {
                s->i2 = 0;
            }
        }
    }
    return true;
}

static bool softmax_next_task_mask(void * ctx, struct dma_pipe_task * task) {
    struct softmax_pipe_state * s = (struct softmax_pipe_state *) ctx;
    if (s->r >= s->r_end) {
        return false;
    }
    const uint32_t r = s->r++;
    task->row = r;
    task->off = 0;
    task->len = 0;
    task->aux = s->i2;
    s->src1_addr_ring[r & 3] = s->cur_src1_addr;

    if (++s->i1 < s->ne01) {
        s->cur_src1_addr += s->nb11;
    } else {
        s->i1 = 0;
        if (++s->i2 == s->ne02) {
            s->i2  = 0;
            s->i12 = 0;
            ++s->i3;
            if (++s->i13 == s->ne13) {
                s->i13 = 0;
            }
        } else {
            if (++s->i12 == s->ne12) {
                s->i12 = 0;
            }
        }
        s->cur_src1_addr = s->data_src1 + (size_t) s->i12 * s->nb12 + (size_t) s->i13 * s->nb13;
    }
    return true;
}

static void softmax_push_in(dma_queue * dma_q, void * ctx, const struct dma_pipe_task * task, void * in_spad) {
    (void) task;
    struct softmax_pipe_state * s = (struct softmax_pipe_state *) ctx;
    const dma_addr_t src0_addr = s->cur_src0_addr;
    s->cur_src0_addr += s->src0_row_size;
    dma_queue_push(dma_q, dma_make_data(in_spad, src0_addr),
                   s->src0_row_size_aligned, s->src0_row_size, s->src0_row_size, 1);
}

static void softmax_push_in_mask(dma_queue * dma_q, void * ctx, const struct dma_pipe_task * task, void * in0_spad, void * in1_spad) {
    struct softmax_pipe_state * s = (struct softmax_pipe_state *) ctx;
    const dma_addr_t src0_addr = s->cur_src0_addr;
    s->cur_src0_addr += s->src0_row_size;
    const dma_addr_t src1_addr = s->src1_addr_ring[task->row & 3];

    dma_queue_push(dma_q, dma_make_data(in0_spad, src0_addr),
                   s->src0_row_size_aligned, s->src0_row_size, s->src0_row_size, 1);
    dma_queue_push(dma_q, dma_make_data(in1_spad, src1_addr),
                   s->src1_row_size_aligned, s->mask_row_size, s->mask_row_size, 1);
}

static void softmax_compute(void * ctx, const struct dma_pipe_task * task, void * out_spad, void * in_spad) {
    struct softmax_pipe_state * s = (struct softmax_pipe_state *) ctx;
    void * w_spad = s->dst_f16 ? (void *) s->work_vtcm : out_spad;

    if (s->has_sinks) {
        const uint32_t i2 = task->aux;
        if (i2 != s->prev_i2) {
            s->sink_ptr = s->smctx->vtcm_src2 + i2;
            s->prev_i2  = i2;
        }
    }

    HVX_Vector max_vec = s->prep(w_spad, in_spad, NULL, s->ne00, s->scale, 1.0f);
    s->softmax_fn((uint8_t *) w_spad, (uint8_t *) out_spad, s->ne00, s->sink_ptr, max_vec);
}

static void softmax_compute_mask(void * ctx, const struct dma_pipe_task * task, void * out_spad, void * in0_spad, void * in1_spad) {
    struct softmax_pipe_state * s = (struct softmax_pipe_state *) ctx;
    void * w_spad = s->dst_f16 ? (void *) s->work_vtcm : out_spad;

    if (s->has_bias || s->has_sinks) {
        const uint32_t i2 = task->aux;
        if (i2 != s->prev_i2) {
            if (s->has_bias) {
                s->slope = s->smctx->slopes[i2];
            }
            if (s->has_sinks) {
                s->sink_ptr = s->smctx->vtcm_src2 + i2;
            }
            s->prev_i2 = i2;
        }
    }

    HVX_Vector max_vec = s->prep(w_spad, in0_spad, in1_spad, s->ne00, s->scale, s->slope);
    s->softmax_fn((uint8_t *) w_spad, (uint8_t *) out_spad, s->ne00, s->sink_ptr, max_vec);
}

static void softmax_push_out(dma_queue * dma_q, void * ctx, const struct dma_pipe_task * task, void * out_spad) {
    (void) task;
    struct softmax_pipe_state * s = (struct softmax_pipe_state *) ctx;
    const dma_addr_t dst_addr = s->cur_dst_addr;
    s->cur_dst_addr += s->dst_row_size;
    dma_queue_push(dma_q, dma_make_data(dst_addr, out_spad),
                   s->dst_row_size, s->dst_row_size_aligned, s->dst_row_size, 1);
}

static void softmax_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const struct htp_softmax_context * smctx = (const struct htp_softmax_context *) data;
    struct htp_ops_context * octx = smctx->octx;
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * dst  = octx->dst;

    const uint32_t src0_start_row = smctx->row_start + smctx->src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + smctx->src0_nrows_per_hvx, smctx->row_start + smctx->nrows);

    if (src0_start_row >= src0_end_row) {
        return;
    }

    uint8_t * src0_vtcm_base = smctx->vtcm_src0 + (ith * smctx->vtcm_src0_size_per_hvx);
    uint8_t * dst_vtcm_base  = smctx->vtcm_dst  + (ith * smctx->vtcm_dst_size_per_hvx);
    void *    in_buf[2]      = { src0_vtcm_base, src0_vtcm_base + smctx->src0_spad_half_size };
    void *    out_buf[2]     = { dst_vtcm_base,  dst_vtcm_base  + smctx->dst_spad_half_size };

    const size_t src0_row_size = src0->ne[0] * (smctx->src0_f16 ? sizeof(__fp16) : sizeof(float));
    const size_t dst_row_size  = dst->ne[0]  * (smctx->dst_f16  ? sizeof(__fp16) : sizeof(float));

    uint32_t init_i1 = 0;
    uint32_t init_i2 = 0;
    if (smctx->use_src2) {
        const uint32_t r_div_ne01 = fastdiv(src0_start_row, &smctx->div_ne01);
        init_i1 = src0_start_row - r_div_ne01 * src0->ne[1];
        init_i2 = fastmodulo(r_div_ne01, src0->ne[2], &smctx->div_ne02);
    }

    struct softmax_pipe_state s = {
        .smctx                 = smctx,
        .cur_src0_addr         = smctx->data_src0 + (size_t) src0_start_row * src0_row_size,
        .cur_dst_addr          = smctx->data_dst  + (size_t) src0_start_row * dst_row_size,
        .work_vtcm             = smctx->dst_f16 ? (smctx->vtcm_work + ith * smctx->vtcm_work_size_per_hvx) : NULL,
        .src0_row_size         = src0_row_size,
        .dst_row_size          = dst_row_size,
        .src0_row_size_aligned = smctx->src0_row_size_aligned,
        .dst_row_size_aligned  = smctx->dst_row_size_aligned,
        .ne00                  = src0->ne[0],
        .ne01                  = src0->ne[1],
        .ne02                  = src0->ne[2],
        .i1                    = init_i1,
        .i2                    = init_i2,
        .prep                  = (softmax_prep_fn_t) smctx->prep,
        .softmax_fn            = (softmax_fn_t) smctx->softmax,
        .scale                 = smctx->scale,
        .slope                 = 1.0f,
        .sink_ptr              = NULL,
        .prev_i2               = (uint32_t) -1,
        .r                     = src0_start_row,
        .r_end                 = src0_end_row,
        .has_bias              = false,
        .has_sinks             = smctx->use_src2,
        .dst_f16               = smctx->dst_f16,
    };

    dma_pipe_io_run(th->dma_q, th->trace, &s, in_buf, out_buf,
                    softmax_next_task, softmax_push_in, softmax_compute, softmax_push_out);
}

static void softmax_thread_mask(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const struct htp_softmax_context * smctx = (const struct htp_softmax_context *) data;
    struct htp_ops_context * octx = smctx->octx;
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    const uint32_t src0_start_row = smctx->row_start + smctx->src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + smctx->src0_nrows_per_hvx, smctx->row_start + smctx->nrows);

    if (src0_start_row >= src0_end_row) {
        return;
    }

    uint8_t * src0_vtcm_base = smctx->vtcm_src0 + (ith * smctx->vtcm_src0_size_per_hvx);
    uint8_t * src1_vtcm_base = smctx->vtcm_src1 + (ith * smctx->vtcm_src1_size_per_hvx);
    uint8_t * dst_vtcm_base  = smctx->vtcm_dst  + (ith * smctx->vtcm_dst_size_per_hvx);
    void *    in0_buf[2]     = { src0_vtcm_base, src0_vtcm_base + smctx->src0_spad_half_size };
    void *    in1_buf[2]     = { src1_vtcm_base, src1_vtcm_base + smctx->src1_spad_half_size };
    void *    out_buf[2]     = { dst_vtcm_base,  dst_vtcm_base  + smctx->dst_spad_half_size };

    const size_t src0_row_size = src0->ne[0] * (smctx->src0_f16 ? sizeof(__fp16) : sizeof(float));
    const size_t dst_row_size  = dst->ne[0]  * (smctx->dst_f16  ? sizeof(__fp16) : sizeof(float));

    const uint32_t r_div_ne01 = fastdiv(src0_start_row, &smctx->div_ne01);
    const uint32_t init_i1    = src0_start_row - r_div_ne01 * src0->ne[1];
    const uint32_t init_i3    = fastdiv(r_div_ne01, &smctx->div_ne02);
    const uint32_t init_i2    = r_div_ne01 - init_i3 * src0->ne[2];
    const uint32_t init_i12   = (src1->ne[2] == src0->ne[2]) ? init_i2 : fastmodulo(init_i2, src1->ne[2], &smctx->div_ne12);
    const uint32_t init_i13   = (src1->ne[3] == src0->ne[3]) ? init_i3 : fastmodulo(init_i3, src1->ne[3], &smctx->div_ne13);

    struct softmax_pipe_state s = {
        .smctx                 = smctx,
        .data_src1             = smctx->data_src1,
        .cur_src0_addr         = smctx->data_src0 + (size_t) src0_start_row * src0_row_size,
        .cur_src1_addr         = smctx->data_src1 + (size_t) init_i1 * src1->nb[1] + (size_t) init_i12 * src1->nb[2] + (size_t) init_i13 * src1->nb[3],
        .cur_dst_addr          = smctx->data_dst  + (size_t) src0_start_row * dst_row_size,
        .work_vtcm             = smctx->dst_f16 ? (smctx->vtcm_work + ith * smctx->vtcm_work_size_per_hvx) : NULL,
        .src0_row_size         = src0_row_size,
        .dst_row_size          = dst_row_size,
        .mask_row_size         = smctx->use_f16 ? (src1->ne[0] * sizeof(__fp16)) : (src1->ne[0] * sizeof(float)),
        .src0_row_size_aligned = smctx->src0_row_size_aligned,
        .src1_row_size_aligned = smctx->src1_row_size_aligned,
        .dst_row_size_aligned  = smctx->dst_row_size_aligned,
        .ne00 = src0->ne[0], .ne01 = src0->ne[1], .ne02 = src0->ne[2], .ne03 = src0->ne[3],
        .ne12 = src1->ne[2], .ne13 = src1->ne[3],
        .nb11 = src1->nb[1], .nb12 = src1->nb[2], .nb13 = src1->nb[3],
        .i1 = init_i1, .i2 = init_i2, .i3 = init_i3, .i12 = init_i12, .i13 = init_i13,
        .prep                  = (softmax_prep_fn_t) smctx->prep,
        .softmax_fn            = (softmax_fn_t) smctx->softmax,
        .scale                 = smctx->scale,
        .slope                 = 1.0f,
        .sink_ptr              = NULL,
        .prev_i2               = (uint32_t) -1,
        .r                     = src0_start_row,
        .r_end                 = src0_end_row,
        .has_bias              = smctx->max_bias > 0.0f,
        .has_sinks             = smctx->use_src2,
        .dst_f16               = smctx->dst_f16,
    };

    dma_pipe_io2_run(th->dma_q, th->trace, &s, in0_buf, in1_buf, out_buf,
                     softmax_next_task_mask, softmax_push_in_mask, softmax_compute_mask, softmax_push_out);
}

static int execute_op_softmax_f32(struct htp_ops_context * octx) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * dst  = octx->dst;

    const char * op_type = "softmax-f32";

    const struct htp_softmax_kernel_params * kparams =
        (const struct htp_softmax_kernel_params *) octx->kernel_params;

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if (octx->ctx->vtcm_size < (size_t) kparams->vtcm_size) {
        FARF(ERROR, "%s : current VTCM reservation %zu is too small, needed %u\n",
             op_type, octx->ctx->vtcm_size, kparams->vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    const uint32_t src0_nrows = src0->ne[1] * src0->ne[2] * src0->ne[3];

    uint32_t row_start = 0;
    uint32_t nrows     = src0_nrows;

    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            src0_nrows, 1, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        row_start = range.start;
        nrows     = range.count;
        if (nrows < octx->n_hvx) {
            htp_ops_context_set_n_hvx(octx, nrows ? nrows : 1);
        }
    }

    if (nrows == 0) {
        return HTP_STATUS_OK;
    }

    const uint32_t n_hvx = octx->n_hvx;
    uint8_t * const vtcm_base = (uint8_t *) octx->ctx->vtcm_base;

    const bool src0_f16 = (kparams->flags & HTP_SOFTMAX_FLAG_SRC0_F16) != 0;
    const bool dst_f16  = (kparams->flags & HTP_SOFTMAX_FLAG_DST_F16)  != 0;
    const bool use_src1 = (kparams->flags & HTP_SOFTMAX_FLAG_USE_SRC1) != 0;
    const bool use_f16  = (kparams->flags & HTP_SOFTMAX_FLAG_SRC1_F16) != 0;
    const bool use_src2 = (kparams->flags & HTP_SOFTMAX_FLAG_USE_SRC2) != 0;

    struct htp_softmax_vtcm_layout layout;
    htp_softmax_vtcm_layout_build(&layout,
                                  src0->ne[0],
                                  use_src1 ? octx->src[1]->ne[0] : 0,
                                  kparams->n_head,
                                  src0_f16,
                                  dst_f16,
                                  use_src1,
                                  use_f16,
                                  use_src2,
                                  kparams->n_hvx);

    struct htp_softmax_context smctx = {
        .octx                  = octx,
        .kparams               = kparams,
        .prep                  = (void *) softmax_prep_kernels[kparams->kernel_type],
        .softmax               = (void *) softmax_kernels[dst_f16][use_src2],

        .data_src0             = src0->data,
        .data_src1             = use_src1 ? octx->src[1]->data : 0,
        .data_dst              = dst->data,

        .vtcm_src0             = VTCM_LAYOUT_PTR(uint8_t, vtcm_base, layout.off_src0),
        .vtcm_dst              = VTCM_LAYOUT_PTR(uint8_t, vtcm_base, layout.off_dst),
        .vtcm_src1             = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, vtcm_base, layout.off_src1, use_src1),
        .vtcm_work             = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, vtcm_base, layout.off_work, dst_f16),
        .vtcm_src2             = VTCM_LAYOUT_PTR_OPTIONAL(float,   vtcm_base, layout.off_src2, use_src2),

        .vtcm_src0_size_per_hvx = (uint32_t) layout.src0_bytes_per_hvx,
        .vtcm_src1_size_per_hvx = (uint32_t) layout.src1_bytes_per_hvx,
        .vtcm_dst_size_per_hvx  = (uint32_t) layout.dst_bytes_per_hvx,
        .vtcm_work_size_per_hvx = (uint32_t) layout.work_bytes_per_hvx,

        .src0_spad_half_size   = (uint32_t) layout.src0_spad_half_size,
        .src1_spad_half_size   = (uint32_t) layout.src1_spad_half_size,
        .dst_spad_half_size    = (uint32_t) layout.dst_spad_half_size,

        .src0_row_size_aligned = (uint32_t) layout.src0_spad_half_size,
        .src1_row_size_aligned = (uint32_t) layout.src1_spad_half_size,
        .dst_row_size_aligned  = (uint32_t) layout.dst_spad_half_size,

        .src0_f16              = src0_f16,
        .dst_f16               = dst_f16,
        .use_f16               = use_f16,
        .use_src2              = use_src2,

        .n_head                = kparams->n_head,
        .n_head_log2           = kparams->n_head_log2,

        .scale                 = kparams->scale,
        .max_bias              = kparams->max_bias,
        .m0                    = kparams->m0,
        .m1                    = kparams->m1,

        .div_ne01              = kparams->div_ne01,
        .div_ne02              = kparams->div_ne02,
        .div_ne12              = kparams->div_ne12,
        .div_ne13              = kparams->div_ne13,

        .src0_nrows_per_hvx    = fastdiv(nrows + n_hvx - 1, &octx->n_hvx_div),
        .row_start             = row_start,
        .nrows                 = nrows,
    };

    if (kparams->max_bias > 0.0f && use_src1) {
        softmax_init_alibi_slopes(smctx.slopes, kparams->n_head, kparams->n_head_log2, kparams->m0, kparams->m1);
    }

    if (use_src2) {
        const struct htp_tensor * src2 = octx->src[2];
        dma_queue * dma_q = octx->ctx->dma[0];
        dma_queue_push(dma_q, dma_make_data(smctx.vtcm_src2, src2->data), layout.src2_bytes, 0, src2->size, 1);
        dma_queue_pop(dma_q);
    }

    work_queue_func_t task_func = use_src1 ? softmax_thread_mask : softmax_thread;
    work_queue_run(octx->ctx->hvx_queue, task_func, &smctx, n_hvx);

    return HTP_STATUS_OK;
}

int op_softmax(struct htp_ops_context * octx) {
    if (octx->dst->type != HTP_TYPE_F32 && octx->dst->type != HTP_TYPE_F16) {
        return HTP_STATUS_NO_SUPPORT;
    }

    switch (octx->src[0]->type) {
        case HTP_TYPE_F32:
        case HTP_TYPE_F16:
            return execute_op_softmax_f32(octx);

        default:
            return HTP_STATUS_NO_SUPPORT;
    }
}
