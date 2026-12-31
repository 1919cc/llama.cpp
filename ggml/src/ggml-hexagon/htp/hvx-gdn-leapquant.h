#ifndef HVX_GDN_LEAPQUANT_H
#define HVX_GDN_LEAPQUANT_H

// LeapQuant (arXiv:2609.38166, arXiv:2610.39931) per-window two-sided smoothed
// INT8 recurrent-state codec and HVX retrieval kernel for Gated DeltaNet (128x128).
// Uses diagonal equilibration S ~= diag(row_scale) * S_q * diag(col_scale) + sparse
// top-32 outlier compensators.
// Layout per head (17,664 B vs 65,536 B FP32 = 3.71x smaller):
//   - q_state[128][128] : 16,384 B (1 HVX 128B vector per key row)
//   - row_scale_eff[128]:    512 B (folded into k[r]/q[r] scalars)
//   - col_scale[128]    :    512 B (applied once to 4 output HVX vectors at end)
//   - top-32 outliers   :    256 B (row, col, residual_f32 compensators)

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "hex-f16.h"

#if defined(__hexagon__) && defined(__HVX__)
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define HTP_GDN_LQ_SK             128u
#define HTP_GDN_LQ_SV             128u
#define HTP_GDN_LQ_MAX_COMP       32u
#define HTP_GDN_LQ_DEFAULT_WIN    32u
#define HTP_GDN_LQ_FTZ_BITS       0x29000000u  // 2^-45: prevents HVX QF32 mod-256 exp wrap

typedef struct {
    uint16_t row;
    uint16_t col;
    float    val;
} htp_gdn_lq_comp_t;

typedef struct {
    int8_t            q_state[HTP_GDN_LQ_SK * HTP_GDN_LQ_SV] __attribute__((aligned(128)));
    float             row_scale_eff[HTP_GDN_LQ_SK]           __attribute__((aligned(128)));
    float             col_scale[HTP_GDN_LQ_SV]               __attribute__((aligned(128)));
    htp_gdn_lq_comp_t comp[HTP_GDN_LQ_MAX_COMP];
    uint32_t          n_comp;
    uint32_t          window_len;
    uint32_t          step_in_window;
} htp_gdn_lq_state_t;

typedef struct {
    float    state_f32[HTP_GDN_LQ_SK * HTP_GDN_LQ_SV] __attribute__((aligned(128)));
    uint32_t window_len;
    uint32_t step_in_window;
    uint32_t n_leaps;
    bool     dirty_window;
} htp_gdn_lq_window_t;

static inline float htp_gdn_lq_ftz_f32(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    const uint32_t a = u & 0x7fffffffu;
    // Flush tiny sub-threshold magnitudes and non-finite NaN/Inf values to 0.0f
    return (a <= HTP_GDN_LQ_FTZ_BITS || (a & 0x7f800000u) == 0x7f800000u) ? 0.0f : x;
}

static inline int8_t htp_gdn_lq_round_clamp_s8(float x) {
    if (!hex_isfinite_f32(x)) {
        return 0;
    }
    if (x >= 127.0f) {
        return 127;
    }
    if (x <= -127.0f) {
        return -127;
    }
    float r = (x >= 0.0f) ? (x + 0.5f) : (x - 0.5f);
    int32_t v = (int32_t) r;
    if (v > 127) {
        v = 127;
    } else if (v < -127) {
        v = -127;
    }
    return (int8_t) v;
}

static inline size_t htp_gdn_lq_payload_bytes(void) {
    return HTP_GDN_LQ_SK * HTP_GDN_LQ_SV * sizeof(int8_t)
         + HTP_GDN_LQ_SK * sizeof(float)
         + HTP_GDN_LQ_SV * sizeof(float)
         + HTP_GDN_LQ_MAX_COMP * sizeof(htp_gdn_lq_comp_t);
}

// Compute per-value-column scale (RMS-based so single isolated entry spikes do not
// distort an entire column, while persistent value-channel outliers are absorbed cleanly).
static inline void htp_gdn_lq_compute_col_scale(
        const float * state_f32,
        float *       col_scale) {
    if (!state_f32 || !col_scale) {
        return;
    }
    double col_rms[HTP_GDN_LQ_SV];
    double sum_rms = 0.0;
    for (uint32_t c = 0; c < HTP_GDN_LQ_SV; ++c) {
        double sq = 0.0;
        for (uint32_t r = 0; r < HTP_GDN_LQ_SK; ++r) {
            const double v = (double) htp_gdn_lq_ftz_f32(state_f32[(size_t) r * HTP_GDN_LQ_SV + c]);
            sq += v * v;
        }
        col_rms[c] = sqrt(sq / (double) HTP_GDN_LQ_SK);
        sum_rms += col_rms[c];
    }
    const double mean_rms = sum_rms / (double) HTP_GDN_LQ_SV;
    const double denom    = (mean_rms > 1e-12) ? mean_rms : 1.0;
    for (uint32_t c = 0; c < HTP_GDN_LQ_SV; ++c) {
        double s = (col_rms[c] > 1e-12) ? (col_rms[c] / denom) : 1.0;
        if (s < 0.0625) {
            s = 0.0625;
        } else if (s > 64.0) {
            s = 64.0;
        }
        col_scale[c] = (float) s;
    }
}

// Portable LeapQuant state quantizer: two-sided diagonal equilibration + budget-safe top-r compensators.
static inline void htp_gdn_lq_quant_state_scalar(
        const float *        state_f32,
        htp_gdn_lq_state_t * dst,
        uint32_t             max_comp) {
    if (!state_f32 || !dst) {
        return;
    }
    if (max_comp > HTP_GDN_LQ_MAX_COMP) {
        max_comp = HTP_GDN_LQ_MAX_COMP;
    }

    float inv_col[HTP_GDN_LQ_SV];
    htp_gdn_lq_compute_col_scale(state_f32, dst->col_scale);
    for (uint32_t c = 0; c < HTP_GDN_LQ_SV; ++c) {
        inv_col[c] = (dst->col_scale[c] > 1e-30f) ? (1.0f / dst->col_scale[c]) : 0.0f;
    }

    // Pass 1: find row max1/max2 in equilibrated space; only clip single isolated spikes
    // when the total clipped count fits strictly inside the compensator budget.
    float    row_max1[HTP_GDN_LQ_SK];
    float    row_max2[HTP_GDN_LQ_SK];
    uint8_t  row_clip[HTP_GDN_LQ_SK];
    uint32_t n_clip_candidates = 0u;

    for (uint32_t r = 0; r < HTP_GDN_LQ_SK; ++r) {
        const float * row = state_f32 + (size_t) r * HTP_GDN_LQ_SV;
        float m1 = 0.0f;
        float m2 = 0.0f;
        for (uint32_t c = 0; c < HTP_GDN_LQ_SV; ++c) {
            const float a = fabsf(htp_gdn_lq_ftz_f32(row[c]) * inv_col[c]);
            if (a >= m1) {
                m2 = m1;
                m1 = a;
            } else if (a > m2) {
                m2 = a;
            }
        }
        row_max1[r] = m1;
        row_max2[r] = m2;
        if (max_comp > 0u && m2 > 1e-12f && m1 > 2.5f * m2) {
            row_clip[r] = 1u;
            n_clip_candidates++;
        } else {
            row_clip[r] = 0u;
        }
    }

    const bool allow_clip = (n_clip_candidates <= max_comp);
    uint32_t n_comp = 0u;
    float    min_comp_abs = 0.0f;
    uint32_t min_comp_idx = 0u;

    for (uint32_t r = 0; r < HTP_GDN_LQ_SK; ++r) {
        const float * row  = state_f32 + (size_t) r * HTP_GDN_LQ_SV;
        int8_t *      qrow = dst->q_state + (size_t) r * HTP_GDN_LQ_SV;
        const float   rmax = (allow_clip && row_clip[r]) ? row_max2[r] : row_max1[r];
        const float   d_r  = rmax / 127.0f;
        const float   inv_r = (d_r > 1e-30f) ? (1.0f / d_r) : 0.0f;
        dst->row_scale_eff[r] = d_r;

        for (uint32_t c = 0; c < HTP_GDN_LQ_SV; ++c) {
            const float  v  = htp_gdn_lq_ftz_f32(row[c]);
            const float  eq = v * inv_col[c];
            const int8_t q  = htp_gdn_lq_round_clamp_s8(eq * inv_r);
            qrow[c]         = q;

            if (max_comp > 0u) {
                const float err = v - ((float) q * d_r) * dst->col_scale[c];
                const float ae  = fabsf(err);
                if (ae > 1e-9f) {
                    if (n_comp < max_comp) {
                        dst->comp[n_comp].row = (uint16_t) r;
                        dst->comp[n_comp].col = (uint16_t) c;
                        dst->comp[n_comp].val = err;
                        n_comp++;
                        if (n_comp == max_comp) {
                            min_comp_abs = fabsf(dst->comp[0].val);
                            min_comp_idx = 0u;
                            for (uint32_t k = 1u; k < max_comp; ++k) {
                                float ak = fabsf(dst->comp[k].val);
                                if (ak < min_comp_abs) {
                                    min_comp_abs = ak;
                                    min_comp_idx = k;
                                }
                            }
                        }
                    } else if (ae > min_comp_abs) {
                        dst->comp[min_comp_idx].row = (uint16_t) r;
                        dst->comp[min_comp_idx].col = (uint16_t) c;
                        dst->comp[min_comp_idx].val = err;
                        min_comp_abs = fabsf(dst->comp[0].val);
                        min_comp_idx = 0u;
                        for (uint32_t k = 1u; k < max_comp; ++k) {
                            float ak = fabsf(dst->comp[k].val);
                            if (ak < min_comp_abs) {
                                min_comp_abs = ak;
                                min_comp_idx = k;
                            }
                        }
                    }
                }
            }
        }
    }
    dst->n_comp = n_comp;
}

static inline void htp_gdn_lq_dequant_state_scalar(
        const htp_gdn_lq_state_t * src,
        float *                    state_f32) {
    if (!src || !state_f32) {
        return;
    }
    for (uint32_t r = 0; r < HTP_GDN_LQ_SK; ++r) {
        const int8_t * qrow  = src->q_state + (size_t) r * HTP_GDN_LQ_SV;
        float *        row   = state_f32 + (size_t) r * HTP_GDN_LQ_SV;
        const float    eff_d = src->row_scale_eff[r];
        for (uint32_t c = 0; c < HTP_GDN_LQ_SV; ++c) {
            row[c] = ((float) qrow[c] * eff_d) * src->col_scale[c];
        }
    }
    const uint32_t n_comp = (src->n_comp <= HTP_GDN_LQ_MAX_COMP) ? src->n_comp : HTP_GDN_LQ_MAX_COMP;
    for (uint32_t k = 0; k < n_comp; ++k) {
        const uint32_t r = src->comp[k].row;
        const uint32_t c = src->comp[k].col;
        if (r < HTP_GDN_LQ_SK && c < HTP_GDN_LQ_SV) {
            state_f32[(size_t) r * HTP_GDN_LQ_SV + c] += src->comp[k].val;
        }
    }
}

// Scalar retrieval from compressed LeapQuant state:
//   mem_out[v] = col_scale[v] * sum_r (S_q[r, v] * (row_scale[r] * k[r])) + comp
//   out_vec[v] = col_scale[v] * sum_r (S_q[r, v] * (row_scale[r] * q[r])) + comp
static inline void htp_gdn_lq_matvec_pair_scalar(
        const htp_gdn_lq_state_t * st,
        const float *              k,
        const float *              q,
        float *                    mem_out,
        float *                    out_vec) {
    if (!st || !k || !q || !mem_out || !out_vec) {
        return;
    }
    for (uint32_t c = 0; c < HTP_GDN_LQ_SV; ++c) {
        mem_out[c] = 0.0f;
        out_vec[c] = 0.0f;
    }
    for (uint32_t r = 0; r < HTP_GDN_LQ_SK; ++r) {
        const int8_t * qrow  = st->q_state + (size_t) r * HTP_GDN_LQ_SV;
        const float    eff_d = st->row_scale_eff[r];
        const float    wk    = k[r] * eff_d;
        const float    wq    = q[r] * eff_d;
        for (uint32_t c = 0; c < HTP_GDN_LQ_SV; ++c) {
            const float w = (float) qrow[c];
            mem_out[c] += w * wk;
            out_vec[c] += w * wq;
        }
    }
    for (uint32_t c = 0; c < HTP_GDN_LQ_SV; ++c) {
        mem_out[c] *= st->col_scale[c];
        out_vec[c] *= st->col_scale[c];
    }
    const uint32_t n_comp = (st->n_comp <= HTP_GDN_LQ_MAX_COMP) ? st->n_comp : HTP_GDN_LQ_MAX_COMP;
    for (uint32_t i = 0; i < n_comp; ++i) {
        const uint32_t r = st->comp[i].row;
        const uint32_t c = st->comp[i].col;
        if (r < HTP_GDN_LQ_SK && c < HTP_GDN_LQ_SV) {
            const float val = st->comp[i].val;
            mem_out[c] += k[r] * val;
            out_vec[c] += q[r] * val;
        }
    }
}

// Exact FP32 GDN recurrent step: S = g * S + k * (beta * (v - g * S^T k))^T; out = S^T q
static inline void htp_gdn_lq_step_f32_scalar(
        float *       state_f32,
        const float * q,
        const float * k,
        const float * v,
        float         gate_g,
        float         beta,
        float *       out_vec) {
    if (!state_f32 || !q || !k || !v || !out_vec) {
        return;
    }
    const float g_clean = htp_gdn_lq_ftz_f32(gate_g);
    const float b_clean = htp_gdn_lq_ftz_f32(beta);
    float mem[HTP_GDN_LQ_SV];
    float delta[HTP_GDN_LQ_SV];
    for (uint32_t c = 0; c < HTP_GDN_LQ_SV; ++c) {
        mem[c]     = 0.0f;
        out_vec[c] = 0.0f;
    }
    for (uint32_t r = 0; r < HTP_GDN_LQ_SK; ++r) {
        const float * row = state_f32 + (size_t) r * HTP_GDN_LQ_SV;
        const float   kr  = htp_gdn_lq_ftz_f32(k[r]);
        for (uint32_t c = 0; c < HTP_GDN_LQ_SV; ++c) {
            mem[c] += row[c] * kr;
        }
    }
    for (uint32_t c = 0; c < HTP_GDN_LQ_SV; ++c) {
        delta[c] = htp_gdn_lq_ftz_f32(b_clean * (htp_gdn_lq_ftz_f32(v[c]) - g_clean * mem[c]));
    }
    for (uint32_t r = 0; r < HTP_GDN_LQ_SK; ++r) {
        float *     row = state_f32 + (size_t) r * HTP_GDN_LQ_SV;
        const float kr  = htp_gdn_lq_ftz_f32(k[r]);
        const float qr  = htp_gdn_lq_ftz_f32(q[r]);
        for (uint32_t c = 0; c < HTP_GDN_LQ_SV; ++c) {
            const float s_new = htp_gdn_lq_ftz_f32(g_clean * row[c] + kr * delta[c]);
            row[c]      = s_new;
            out_vec[c] += s_new * qr;
        }
    }
}

#if defined(__hexagon__) && defined(__HVX__)

static inline HVX_Vector hvx_gdn_lq_ftz_vec(HVX_Vector v, HVX_Vector v_abs_mask, HVX_Vector v_ftz_lim) {
    const HVX_Vector     va      = Q6_V_vand_VV(v, v_abs_mask);
    const HVX_Vector     v_inf   = Q6_V_vsplat_R(0x7f800000);
    const HVX_VectorPred q_ok    = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(va, v_ftz_lim), Q6_Q_vcmp_gt_VwVw(v_inf, va));
    return Q6_V_vmux_QVV(q_ok, v, Q6_V_vzero());
}

static inline HVX_Vector hvx_gdn_lq_splat_f32(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    return Q6_V_vsplat_R((int32_t) u);
}

// Native HVX per-value-column RMS scale computation across all 128x128 FP32 state elements:
// accumulates 4 HVX vectors (128 columns) per row in Vqf32 with FTZ+NaN/Inf sanitization.
static inline void hvx_gdn_lq_compute_col_scale_hvx(
        const float * restrict state_f32,
        float * restrict       col_scale) {
    const HVX_Vector * restrict vsrc = (const HVX_Vector *) state_f32;
    const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_ftz_lim  = Q6_V_vsplat_R((int32_t) HTP_GDN_LQ_FTZ_BITS);
    const HVX_Vector v_inf      = Q6_V_vsplat_R(0x7f800000);
    const HVX_Vector v_zero     = Q6_V_vzero();

    HVX_Vector sq0 = v_zero, sq1 = v_zero, sq2 = v_zero, sq3 = v_zero;
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0u; r < HTP_GDN_LQ_SK; ++r) {
        const HVX_Vector * restrict row = vsrc + r * 4u;
        HVX_Vector x0 = row[0], x1 = row[1], x2 = row[2], x3 = row[3];
        HVX_Vector a0 = Q6_V_vand_VV(x0, v_abs_mask);
        HVX_Vector a1 = Q6_V_vand_VV(x1, v_abs_mask);
        HVX_Vector a2 = Q6_V_vand_VV(x2, v_abs_mask);
        HVX_Vector a3 = Q6_V_vand_VV(x3, v_abs_mask);
        x0 = Q6_V_vmux_QVV(Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(a0, v_ftz_lim), Q6_Q_vcmp_gt_VwVw(v_inf, a0)), x0, v_zero);
        x1 = Q6_V_vmux_QVV(Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(a1, v_ftz_lim), Q6_Q_vcmp_gt_VwVw(v_inf, a1)), x1, v_zero);
        x2 = Q6_V_vmux_QVV(Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(a2, v_ftz_lim), Q6_Q_vcmp_gt_VwVw(v_inf, a2)), x2, v_zero);
        x3 = Q6_V_vmux_QVV(Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(a3, v_ftz_lim), Q6_Q_vcmp_gt_VwVw(v_inf, a3)), x3, v_zero);
        sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(x0, x0));
        sq1 = Q6_Vqf32_vadd_Vqf32Vqf32(sq1, Q6_Vqf32_vmpy_VsfVsf(x1, x1));
        sq2 = Q6_Vqf32_vadd_Vqf32Vqf32(sq2, Q6_Vqf32_vmpy_VsfVsf(x2, x2));
        sq3 = Q6_Vqf32_vadd_Vqf32Vqf32(sq3, Q6_Vqf32_vmpy_VsfVsf(x3, x3));
    }

    float sq_buf[HTP_GDN_LQ_SV] __attribute__((aligned(128)));
    HVX_Vector * restrict vsq = (HVX_Vector *) sq_buf;
    vsq[0] = Q6_Vsf_equals_Vqf32(sq0);
    vsq[1] = Q6_Vsf_equals_Vqf32(sq1);
    vsq[2] = Q6_Vsf_equals_Vqf32(sq2);
    vsq[3] = Q6_Vsf_equals_Vqf32(sq3);

    float col_rms[HTP_GDN_LQ_SV];
    float sum_rms = 0.0f;
    const float inv_sk = 1.0f / (float) HTP_GDN_LQ_SK;
    for (uint32_t c = 0u; c < HTP_GDN_LQ_SV; ++c) {
        const float rms = (hex_isfinite_f32(sq_buf[c]) && sq_buf[c] > 0.0f) ? sqrtf(sq_buf[c] * inv_sk) : 0.0f;
        col_rms[c] = rms;
        sum_rms += rms;
    }
    const float mean_rms = sum_rms * (1.0f / (float) HTP_GDN_LQ_SV);
    const float inv_den  = (mean_rms > 1e-12f) ? (1.0f / mean_rms) : 1.0f;
    for (uint32_t c = 0u; c < HTP_GDN_LQ_SV; ++c) {
        float s = (col_rms[c] > 1e-12f) ? (col_rms[c] * inv_den) : 1.0f;
        if (s < 0.0625f) {
            s = 0.0625f;
        } else if (s > 64.0f) {
            s = 64.0f;
        }
        col_scale[c] = s;
    }
}

// Native HVX fused INT8 GDN state retrieval for 128x128 state:
// Reads 1 HVX vector (128 int8s) per row instead of 4 FP32 vectors (4x less BW);
// col_scale is applied once after the 128-row loop (zero inner-loop overhead).
static inline void hvx_gdn_lq_matvec_pair_hvx(
        const htp_gdn_lq_state_t * restrict st,
        const float * restrict              k,
        const float * restrict              q,
        float * restrict                    mem_out,
        float * restrict                    out_vec) {
    const HVX_Vector * restrict qrows = (const HVX_Vector *) st->q_state;
    const HVX_Vector * restrict vcol  = (const HVX_Vector *) st->col_scale;
    const HVX_Vector v_abs_mask       = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_ftz_lim        = Q6_V_vsplat_R((int32_t) HTP_GDN_LQ_FTZ_BITS);

    HVX_Vector m0 = Q6_V_vzero();
    HVX_Vector m1 = Q6_V_vzero();
    HVX_Vector m2 = Q6_V_vzero();
    HVX_Vector m3 = Q6_V_vzero();

    HVX_Vector o0 = Q6_V_vzero();
    HVX_Vector o1 = Q6_V_vzero();
    HVX_Vector o2 = Q6_V_vzero();
    HVX_Vector o3 = Q6_V_vzero();

    for (uint32_t r = 0; r < HTP_GDN_LQ_SK; ++r) {
        const float      eff_d = st->row_scale_eff[r];
        const HVX_Vector v_wk  = hvx_gdn_lq_splat_f32(k[r] * eff_d);
        const HVX_Vector v_wq  = hvx_gdn_lq_splat_f32(q[r] * eff_d);

        // Linear unpack: Q6_Wh_vunpack_Vb -> lo[0..63], hi[64..127] (no vshuff needed).
        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(qrows[r]);
        const HVX_VectorPair p01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        const HVX_VectorPair p23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p16));

        const HVX_Vector w0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(p01));
        const HVX_Vector w1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(p01));
        const HVX_Vector w2 = Q6_Vsf_equals_Vw(Q6_V_lo_W(p23));
        const HVX_Vector w3 = Q6_Vsf_equals_Vw(Q6_V_hi_W(p23));

        m0 = Q6_Vqf32_vadd_Vqf32Vqf32(m0, Q6_Vqf32_vmpy_VsfVsf(w0, v_wk));
        m1 = Q6_Vqf32_vadd_Vqf32Vqf32(m1, Q6_Vqf32_vmpy_VsfVsf(w1, v_wk));
        m2 = Q6_Vqf32_vadd_Vqf32Vqf32(m2, Q6_Vqf32_vmpy_VsfVsf(w2, v_wk));
        m3 = Q6_Vqf32_vadd_Vqf32Vqf32(m3, Q6_Vqf32_vmpy_VsfVsf(w3, v_wk));

        o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0, Q6_Vqf32_vmpy_VsfVsf(w0, v_wq));
        o1 = Q6_Vqf32_vadd_Vqf32Vqf32(o1, Q6_Vqf32_vmpy_VsfVsf(w1, v_wq));
        o2 = Q6_Vqf32_vadd_Vqf32Vqf32(o2, Q6_Vqf32_vmpy_VsfVsf(w2, v_wq));
        o3 = Q6_Vqf32_vadd_Vqf32Vqf32(o3, Q6_Vqf32_vmpy_VsfVsf(w3, v_wq));
    }

    HVX_Vector * restrict vm = (HVX_Vector *) mem_out;
    HVX_Vector * restrict vo = (HVX_Vector *) out_vec;
    vm[0] = hvx_gdn_lq_ftz_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(m0), vcol[0])), v_abs_mask, v_ftz_lim);
    vm[1] = hvx_gdn_lq_ftz_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(m1), vcol[1])), v_abs_mask, v_ftz_lim);
    vm[2] = hvx_gdn_lq_ftz_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(m2), vcol[2])), v_abs_mask, v_ftz_lim);
    vm[3] = hvx_gdn_lq_ftz_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(m3), vcol[3])), v_abs_mask, v_ftz_lim);

    vo[0] = hvx_gdn_lq_ftz_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o0), vcol[0])), v_abs_mask, v_ftz_lim);
    vo[1] = hvx_gdn_lq_ftz_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o1), vcol[1])), v_abs_mask, v_ftz_lim);
    vo[2] = hvx_gdn_lq_ftz_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o2), vcol[2])), v_abs_mask, v_ftz_lim);
    vo[3] = hvx_gdn_lq_ftz_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o3), vcol[3])), v_abs_mask, v_ftz_lim);

    const uint32_t n_comp = (st->n_comp <= HTP_GDN_LQ_MAX_COMP) ? st->n_comp : HTP_GDN_LQ_MAX_COMP;
    for (uint32_t i = 0; i < n_comp; ++i) {
        const uint32_t r = st->comp[i].row;
        const uint32_t c = st->comp[i].col;
        if (r < HTP_GDN_LQ_SK && c < HTP_GDN_LQ_SV) {
            const float val = st->comp[i].val;
            mem_out[c] += k[r] * val;
            out_vec[c] += q[r] * val;
        }
    }
}

// Native HVX row pack: quantize 128 equilibrated FP32 elements into 1 HVX int8 vector
// with bitwise NaN/Inf/FTZ sanitization and pre-conversion [-127, 127] float clamp.
static inline void hvx_gdn_lq_pack_row_hvx(
        const float * restrict src_row,
        const float * restrict inv_col_scale,
        int8_t * restrict      dst_qrow,
        float                  inv_row_d) {
    const HVX_Vector * restrict vs  = (const HVX_Vector *) src_row;
    const HVX_Vector * restrict vic = (const HVX_Vector *) inv_col_scale;
    const float safe_inv_d          = hex_isfinite_f32(inv_row_d) ? inv_row_d : 0.0f;
    const HVX_Vector v_inv          = hvx_gdn_lq_splat_f32(safe_inv_d);
    const HVX_Vector v_p127         = hvx_gdn_lq_splat_f32(127.0f);
    const HVX_Vector v_n127         = hvx_gdn_lq_splat_f32(-127.0f);
    const HVX_Vector v_half_pos     = hvx_gdn_lq_splat_f32(0.5f);
    const HVX_Vector v_sign_mask    = Q6_V_vsplat_R((int32_t) 0x80000000u);
    const HVX_Vector v_abs_mask     = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_ftz_lim      = Q6_V_vsplat_R((int32_t) HTP_GDN_LQ_FTZ_BITS);
    const HVX_Vector v_inf          = Q6_V_vsplat_R(0x7f800000);
    const HVX_Vector v_zero         = Q6_V_vzero();

    HVX_Vector qi[4];
    #pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) {
        HVX_Vector vx  = vs[k];
        HVX_Vector va  = Q6_V_vand_VV(vx, v_abs_mask);
        vx             = Q6_V_vmux_QVV(Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(va, v_ftz_lim), Q6_Q_vcmp_gt_VwVw(v_inf, va)), vx, v_zero);
        HVX_Vector eq  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx, vic[k]));
        HVX_Vector x   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(eq, v_inv));
        x              = Q6_Vsf_vmin_VsfVsf(v_p127, Q6_Vsf_vmax_VsfVsf(v_n127, x));
        HVX_Vector rnd = Q6_V_vor_VV(v_half_pos, Q6_V_vand_VV(x, v_sign_mask));
        HVX_Vector xr  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(x, rnd));
        qi[k]          = Q6_Vw_equals_Vsf(xr);
    }
    const HVX_Vector h01 = Q6_Vh_vpack_VwVw_sat(qi[1], qi[0]);
    const HVX_Vector h23 = Q6_Vh_vpack_VwVw_sat(qi[3], qi[2]);
    *(HVX_Vector *) dst_qrow = Q6_Vb_vpack_VhVh_sat(h23, h01);
}

// Native HVX full-state dequantize: 128 int8 rows -> 128x128 FP32 state + compensators.
static inline void hvx_gdn_lq_dequant_state_hvx(
        const htp_gdn_lq_state_t * restrict src,
        float * restrict                    state_f32) {
    const HVX_Vector * restrict qrows = (const HVX_Vector *) src->q_state;
    const HVX_Vector * restrict vcol  = (const HVX_Vector *) src->col_scale;
    HVX_Vector * restrict       vdst  = (HVX_Vector *) state_f32;
    const HVX_Vector cs0 = vcol[0], cs1 = vcol[1], cs2 = vcol[2], cs3 = vcol[3];
    for (uint32_t r = 0; r < HTP_GDN_LQ_SK; ++r) {
        const HVX_Vector     v_d = hvx_gdn_lq_splat_f32(src->row_scale_eff[r]);
        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(qrows[r]);
        const HVX_VectorPair p01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        const HVX_VectorPair p23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p16));
#if __HVX_ARCH__ >= 79
        const HVX_Vector d0 = Q6_Vsf_vmpy_VsfVsf(v_d, cs0);
        const HVX_Vector d1 = Q6_Vsf_vmpy_VsfVsf(v_d, cs1);
        const HVX_Vector d2 = Q6_Vsf_vmpy_VsfVsf(v_d, cs2);
        const HVX_Vector d3 = Q6_Vsf_vmpy_VsfVsf(v_d, cs3);
        vdst[4u * r + 0u] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p01)), d0);
        vdst[4u * r + 1u] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p01)), d1);
        vdst[4u * r + 2u] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p23)), d2);
        vdst[4u * r + 3u] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p23)), d3);
#else
        const HVX_Vector d0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_d, cs0));
        const HVX_Vector d1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_d, cs1));
        const HVX_Vector d2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_d, cs2));
        const HVX_Vector d3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_d, cs3));
        vdst[4u * r + 0u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p01)), d0));
        vdst[4u * r + 1u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p01)), d1));
        vdst[4u * r + 2u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p23)), d2));
        vdst[4u * r + 3u] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p23)), d3));
#endif
    }
    const uint32_t n_comp = (src->n_comp <= HTP_GDN_LQ_MAX_COMP) ? src->n_comp : HTP_GDN_LQ_MAX_COMP;
    for (uint32_t i = 0; i < n_comp; ++i) {
        const uint32_t r = src->comp[i].row;
        const uint32_t c = src->comp[i].col;
        if (r < HTP_GDN_LQ_SK && c < HTP_GDN_LQ_SV) {
            state_f32[(size_t) r * HTP_GDN_LQ_SV + c] += src->comp[i].val;
        }
    }
}

static inline float hvx_gdn_lq_hmax_f32(HVX_Vector v) {
    HVX_Vector m = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 64));
    m = Q6_Vsf_vmax_VsfVsf(m, Q6_V_vror_VR(m, 32));
    m = Q6_Vsf_vmax_VsfVsf(m, Q6_V_vror_VR(m, 16));
    m = Q6_Vsf_vmax_VsfVsf(m, Q6_V_vror_VR(m, 8));
    m = Q6_Vsf_vmax_VsfVsf(m, Q6_V_vror_VR(m, 4));
    const uint32_t u = (uint32_t) Q6_R_vextract_VR(m, 0);
    float out = 0.0f;
    memcpy(&out, &u, sizeof(out));
    return out;
}

static inline uint32_t hvx_gdn_lq_hsum_i32(HVX_Vector v) {
    HVX_Vector s = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 64));
    s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 32));
    s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 16));
    s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 8));
    s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 4));
    return (uint32_t) Q6_R_vextract_VR(s, 0);
}

// Compute exact equilibrated (max1, max2) of a 128-element FP32 row with <= 16 live HVX regs (0 spills).
static inline void hvx_gdn_lq_row_max12_hvx(
        const float * restrict src_row,
        const float * restrict inv_col_scale,
        bool                   need_m2,
        float * restrict       out_m1,
        float * restrict       out_m2) {
    const HVX_Vector * restrict vs  = (const HVX_Vector *) src_row;
    const HVX_Vector * restrict vic = (const HVX_Vector *) inv_col_scale;
    const HVX_Vector v_abs_mask     = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_ftz_lim      = Q6_V_vsplat_R((int32_t) HTP_GDN_LQ_FTZ_BITS);
    const HVX_Vector v_inf          = Q6_V_vsplat_R(0x7f800000);
    const HVX_Vector v_zero         = Q6_V_vzero();

    HVX_Vector a[4];
    #pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) {
        HVX_Vector vx = vs[k];
        HVX_Vector va = Q6_V_vand_VV(vx, v_abs_mask);
        vx = Q6_V_vmux_QVV(Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(va, v_ftz_lim), Q6_Q_vcmp_gt_VwVw(v_inf, va)), vx, v_zero);
#if __HVX_ARCH__ >= 79
        HVX_Vector eq = Q6_Vsf_vmpy_VsfVsf(vx, vic[k]);
#else
        HVX_Vector eq = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx, vic[k]));
#endif
        a[k] = Q6_V_vand_VV(eq, v_abs_mask);
    }

    const HVX_Vector vm = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(a[0], a[1]), Q6_Vsf_vmax_VsfVsf(a[2], a[3]));
    const float m1 = hvx_gdn_lq_hmax_f32(vm);
    *out_m1 = m1;
    if (!need_m2 || m1 <= 0.0f) {
        *out_m2 = 0.0f;
        return;
    }

    const HVX_Vector v_m1  = hvx_gdn_lq_splat_f32(m1);
    const HVX_Vector v_one = Q6_V_vsplat_R(1);
    HVX_Vector v_cnt = v_zero;
    HVX_Vector v_m2  = v_zero;
    #pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) {
        const HVX_VectorPred q_eq = Q6_Q_vcmp_eq_VwVw(a[k], v_m1);
        v_cnt = Q6_Vw_vadd_VwVw(v_cnt, Q6_V_vmux_QVV(q_eq, v_one, v_zero));
        v_m2  = Q6_Vsf_vmax_VsfVsf(v_m2, Q6_V_vmux_QVV(q_eq, v_zero, a[k]));
    }
    const uint32_t m1_count = hvx_gdn_lq_hsum_i32(v_cnt);
    *out_m2 = (m1_count >= 2u) ? m1 : hvx_gdn_lq_hmax_f32(v_m2);
}

// Pack 128 FP32 elements into 1 HVX int8 row, store FP32 reconstruction error, and return row max-abs error.
static inline float hvx_gdn_lq_pack_row_and_err_hvx(
        const float * restrict src_row,
        const float * restrict inv_col_scale,
        const float * restrict col_scale,
        int8_t * restrict      dst_qrow,
        float * restrict       err_row,
        float                  row_d,
        float                  inv_row_d) {
    const HVX_Vector * restrict vs  = (const HVX_Vector *) src_row;
    const HVX_Vector * restrict vic = (const HVX_Vector *) inv_col_scale;
    const HVX_Vector * restrict vcs = (const HVX_Vector *) col_scale;
    HVX_Vector * restrict       ve  = (HVX_Vector *) err_row;

    const float safe_dr    = hex_isfinite_f32(row_d) ? row_d : 0.0f;
    const float safe_inv_d = hex_isfinite_f32(inv_row_d) ? inv_row_d : 0.0f;

    const HVX_Vector v_dr        = hvx_gdn_lq_splat_f32(safe_dr);
    const HVX_Vector v_inv       = hvx_gdn_lq_splat_f32(safe_inv_d);
    const HVX_Vector v_p127      = hvx_gdn_lq_splat_f32(127.0f);
    const HVX_Vector v_n127      = hvx_gdn_lq_splat_f32(-127.0f);
    const HVX_Vector v_half_pos  = hvx_gdn_lq_splat_f32(0.5f);
    const HVX_Vector v_sign_mask = Q6_V_vsplat_R((int32_t) 0x80000000u);
    const HVX_Vector v_abs_mask  = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_ftz_lim   = Q6_V_vsplat_R((int32_t) HTP_GDN_LQ_FTZ_BITS);
    const HVX_Vector v_inf       = Q6_V_vsplat_R(0x7f800000);
    const HVX_Vector v_zero      = Q6_V_vzero();

    HVX_Vector qi[4];
    HVX_Vector v_emax = v_zero;
    #pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) {
        HVX_Vector vx  = vs[k];
        HVX_Vector va  = Q6_V_vand_VV(vx, v_abs_mask);
        vx             = Q6_V_vmux_QVV(Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(va, v_ftz_lim), Q6_Q_vcmp_gt_VwVw(v_inf, va)), vx, v_zero);
#if __HVX_ARCH__ >= 79
        HVX_Vector eq  = Q6_Vsf_vmpy_VsfVsf(vx, vic[k]);
        HVX_Vector x   = Q6_Vsf_vmpy_VsfVsf(eq, v_inv);
#else
        HVX_Vector eq  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx, vic[k]));
        HVX_Vector x   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(eq, v_inv));
#endif
        x              = Q6_Vsf_vmin_VsfVsf(v_p127, Q6_Vsf_vmax_VsfVsf(v_n127, x));
        HVX_Vector rnd = Q6_V_vor_VV(v_half_pos, Q6_V_vand_VV(x, v_sign_mask));
        HVX_Vector xr  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(x, rnd));
        HVX_Vector qv  = Q6_Vw_equals_Vsf(xr);
        qi[k]          = qv;

        HVX_Vector qf  = Q6_Vsf_equals_Vw(qv);
#if __HVX_ARCH__ >= 79
        HVX_Vector rec = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(qf, v_dr), vcs[k]);
#else
        HVX_Vector qd  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(qf, v_dr));
        HVX_Vector rec = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(qd, vcs[k]));
#endif
        HVX_Vector err = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vx, rec));
        ve[k]          = err;
        v_emax         = Q6_Vsf_vmax_VsfVsf(v_emax, Q6_V_vand_VV(err, v_abs_mask));
    }
    const HVX_Vector h01 = Q6_Vh_vpack_VwVw_sat(qi[1], qi[0]);
    const HVX_Vector h23 = Q6_Vh_vpack_VwVw_sat(qi[3], qi[2]);
    *(HVX_Vector *) dst_qrow = Q6_Vb_vpack_VhVh_sat(h23, h01);
    return hvx_gdn_lq_hmax_f32(v_emax);
}

// Native HVX end-to-end LeapQuant state quantizer with zero HVX register spills and
// per-row HVX max-abs residual skip for sparse top-r outlier extraction.
static inline void hvx_gdn_lq_quant_state_hvx(
        const float * restrict        state_f32,
        htp_gdn_lq_state_t * restrict dst,
        uint32_t                      max_comp) {
    if (!state_f32 || !dst) {
        return;
    }
    if (max_comp > HTP_GDN_LQ_MAX_COMP) {
        max_comp = HTP_GDN_LQ_MAX_COMP;
    }

    float inv_col[HTP_GDN_LQ_SV] __attribute__((aligned(128)));
    hvx_gdn_lq_compute_col_scale_hvx(state_f32, dst->col_scale);
    for (uint32_t c = 0u; c < HTP_GDN_LQ_SV; ++c) {
        inv_col[c] = (dst->col_scale[c] > 1e-30f) ? (1.0f / dst->col_scale[c]) : 0.0f;
    }

    float    row_max1[HTP_GDN_LQ_SK];
    float    row_max2[HTP_GDN_LQ_SK];
    uint8_t  row_clip[HTP_GDN_LQ_SK];
    uint32_t n_clip_candidates = 0u;

    #pragma clang loop unroll(disable)
    for (uint32_t r = 0u; r < HTP_GDN_LQ_SK; ++r) {
        float m1 = 0.0f;
        float m2 = 0.0f;
        hvx_gdn_lq_row_max12_hvx(state_f32 + (size_t) r * HTP_GDN_LQ_SV, inv_col, max_comp > 0u, &m1, &m2);
        row_max1[r] = m1;
        row_max2[r] = m2;
        if (max_comp > 0u && m2 > 1e-12f && m1 > 2.5f * m2) {
            row_clip[r] = 1u;
            n_clip_candidates++;
        } else {
            row_clip[r] = 0u;
        }
    }

    const bool allow_clip = (n_clip_candidates <= max_comp);
    uint32_t n_comp       = 0u;
    float    min_comp_abs = 0.0f;
    uint32_t min_comp_idx = 0u;
    float    err_buf[HTP_GDN_LQ_SV] __attribute__((aligned(128)));

    #pragma clang loop unroll(disable)
    for (uint32_t r = 0u; r < HTP_GDN_LQ_SK; ++r) {
        const float * row   = state_f32 + (size_t) r * HTP_GDN_LQ_SV;
        int8_t *      qrow  = dst->q_state + (size_t) r * HTP_GDN_LQ_SV;
        const float   rmax  = (allow_clip && row_clip[r]) ? row_max2[r] : row_max1[r];
        const float   d_r   = rmax * (1.0f / 127.0f);
        const float   inv_r = (d_r > 1e-30f) ? (1.0f / d_r) : 0.0f;
        dst->row_scale_eff[r] = d_r;

        if (max_comp == 0u) {
            hvx_gdn_lq_pack_row_hvx(row, inv_col, qrow, inv_r);
            continue;
        }

        const float row_emax = hvx_gdn_lq_pack_row_and_err_hvx(row, inv_col, dst->col_scale, qrow, err_buf, d_r, inv_r);
        if (row_emax <= 1e-9f || (n_comp == max_comp && row_emax <= min_comp_abs)) {
            continue;
        }

        for (uint32_t c = 0u; c < HTP_GDN_LQ_SV; ++c) {
            const float err = err_buf[c];
            const float ae  = fabsf(err);
            if (ae <= 1e-9f) {
                continue;
            }
            if (n_comp < max_comp) {
                dst->comp[n_comp].row = (uint16_t) r;
                dst->comp[n_comp].col = (uint16_t) c;
                dst->comp[n_comp].val = err;
                n_comp++;
                if (n_comp == max_comp) {
                    min_comp_abs = fabsf(dst->comp[0].val);
                    min_comp_idx = 0u;
                    for (uint32_t k = 1u; k < max_comp; ++k) {
                        const float ak = fabsf(dst->comp[k].val);
                        if (ak < min_comp_abs) {
                            min_comp_abs = ak;
                            min_comp_idx = k;
                        }
                    }
                }
            } else if (ae > min_comp_abs) {
                dst->comp[min_comp_idx].row = (uint16_t) r;
                dst->comp[min_comp_idx].col = (uint16_t) c;
                dst->comp[min_comp_idx].val = err;
                min_comp_abs = fabsf(dst->comp[0].val);
                min_comp_idx = 0u;
                for (uint32_t k = 1u; k < max_comp; ++k) {
                    const float ak = fabsf(dst->comp[k].val);
                    if (ak < min_comp_abs) {
                        min_comp_abs = ak;
                        min_comp_idx = k;
                    }
                }
            }
        }
    }
    dst->n_comp = n_comp;
}

#endif // __hexagon__ && __HVX__

static inline void htp_gdn_lq_quant_state(
        const float *        state_f32,
        htp_gdn_lq_state_t * dst,
        uint32_t             max_comp) {
    if (!state_f32 || !dst) {
        return;
    }
#if defined(__hexagon__) && defined(__HVX__)
    if ((((uintptr_t) state_f32 | (uintptr_t) dst->q_state | (uintptr_t) dst->col_scale) & 127u) == 0u) {
        hvx_gdn_lq_quant_state_hvx(state_f32, dst, max_comp);
        return;
    }
#endif
    htp_gdn_lq_quant_state_scalar(state_f32, dst, max_comp);
}

static inline void htp_gdn_lq_dequant_state(
        const htp_gdn_lq_state_t * src,
        float *                    state_f32) {
    if (!src || !state_f32) {
        return;
    }
#if defined(__hexagon__) && defined(__HVX__)
    if ((((uintptr_t) src->q_state | (uintptr_t) src->col_scale | (uintptr_t) state_f32) & 127u) == 0u) {
        hvx_gdn_lq_dequant_state_hvx(src, state_f32);
        return;
    }
#endif
    htp_gdn_lq_dequant_state_scalar(src, state_f32);
}

static inline void htp_gdn_lq_matvec_pair(
        const htp_gdn_lq_state_t * st,
        const float *              k,
        const float *              q,
        float *                    mem_out,
        float *                    out_vec) {
    if (!st || !k || !q || !mem_out || !out_vec) {
        return;
    }
#if defined(__hexagon__) && defined(__HVX__)
    if ((((uintptr_t) st->q_state | (uintptr_t) st->col_scale | (uintptr_t) mem_out | (uintptr_t) out_vec) & 127u) == 0u) {
        hvx_gdn_lq_matvec_pair_hvx(st, k, q, mem_out, out_vec);
        return;
    }
#endif
    htp_gdn_lq_matvec_pair_scalar(st, k, q, mem_out, out_vec);
}

// Per-window LeapQuant runner: leaps W tokens in FP32, then requantizes via LeapQuant.
static inline void htp_gdn_lq_window_init(
        htp_gdn_lq_window_t *      win,
        const htp_gdn_lq_state_t * compressed_init,
        uint32_t                   window_len) {
    if (!win) {
        return;
    }
    win->window_len     = (window_len > 0u) ? window_len : HTP_GDN_LQ_DEFAULT_WIN;
    win->step_in_window = 0u;
    win->n_leaps        = 0u;
    win->dirty_window   = false;
    if (compressed_init) {
        htp_gdn_lq_dequant_state(compressed_init, win->state_f32);
    } else {
        memset(win->state_f32, 0, sizeof(win->state_f32));
    }
}

static inline void htp_gdn_lq_window_step(
        htp_gdn_lq_window_t * win,
        htp_gdn_lq_state_t *  checkpoint_out,
        const float *         q,
        const float *         k,
        const float *         v,
        float                 gate_g,
        float                 beta,
        uint32_t              max_comp,
        float *               out_vec) {
    if (!win || !checkpoint_out || !q || !k || !v || !out_vec) {
        return;
    }
    if (win->window_len == 0u) {
        win->window_len = HTP_GDN_LQ_DEFAULT_WIN;
    }
    htp_gdn_lq_step_f32_scalar(win->state_f32, q, k, v, gate_g, beta, out_vec);
    win->step_in_window++;
    win->dirty_window = true;
    if (win->step_in_window >= win->window_len) {
        htp_gdn_lq_quant_state(win->state_f32, checkpoint_out, max_comp);
        htp_gdn_lq_dequant_state(checkpoint_out, win->state_f32);
        win->step_in_window = 0u;
        win->dirty_window   = false;
        win->n_leaps++;
        checkpoint_out->window_len     = win->window_len;
        checkpoint_out->step_in_window = 0u;
    }
}

// DeltaS (arXiv Sep 2026) normalized GDN recurrent-state Frobenius drift:
// delta = ||S_after - S_before||_F / (||S_before||_F + 1e-6f).
static inline float htp_gdn_deltas_drift_f32_scalar(
        const float * s_before,
        const float * s_after,
        uint32_t      n) {
    if (!s_before || !s_after || n == 0u) {
        return 0.0f;
    }
    double diff_sq = 0.0;
    double base_sq = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        const double b = (double) htp_gdn_lq_ftz_f32(s_before[i]);
        const double d = (double) htp_gdn_lq_ftz_f32(s_after[i]) - b;
        diff_sq += d * d;
        base_sq += b * b;
    }
    return (float) (sqrt(diff_sq) / (sqrt(base_sq) + 1e-6));
}

#if defined(__hexagon__) && defined(__HVX__)
// Normalize to IEEE Vsf before every vror step to prevent Hexagon Clang-21 mixed Vqf32/Vsf miscompile.
static inline float hvx_gdn_deltas_reduce_sum_f32(HVX_Vector v) {
    HVX_Vector s = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64)));
    s = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s, Q6_V_vror_VR(s, 32)));
    s = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s, Q6_V_vror_VR(s, 16)));
    s = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s, Q6_V_vror_VR(s, 8)));
    s = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s, Q6_V_vror_VR(s, 4)));
    const uint32_t u = (uint32_t) Q6_R_vextract_VR(s, 0);
    float out = 0.0f;
    memcpy(&out, &u, sizeof(out));
    return out;
}

static inline float hvx_gdn_deltas_drift_f32_hvx(
        const float * restrict s_before,
        const float * restrict s_after,
        uint32_t               n) {
    const HVX_Vector * restrict vb = (const HVX_Vector *) s_before;
    const HVX_Vector * restrict va = (const HVX_Vector *) s_after;
    const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_ftz_lim  = Q6_V_vsplat_R((int32_t) HTP_GDN_LQ_FTZ_BITS);
    const uint32_t nv = n >> 5;
    HVX_Vector ds0 = Q6_V_vzero();
    HVX_Vector ds1 = Q6_V_vzero();
    HVX_Vector bs0 = Q6_V_vzero();
    HVX_Vector bs1 = Q6_V_vzero();
    uint32_t i = 0;
    for (; i + 1u < nv; i += 2u) {
        const HVX_Vector b0 = hvx_gdn_lq_ftz_vec(vb[i + 0u], v_abs_mask, v_ftz_lim);
        const HVX_Vector b1 = hvx_gdn_lq_ftz_vec(vb[i + 1u], v_abs_mask, v_ftz_lim);
        const HVX_Vector a0 = hvx_gdn_lq_ftz_vec(va[i + 0u], v_abs_mask, v_ftz_lim);
        const HVX_Vector a1 = hvx_gdn_lq_ftz_vec(va[i + 1u], v_abs_mask, v_ftz_lim);
        const HVX_Vector d0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a0, b0));
        const HVX_Vector d1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a1, b1));
        ds0 = Q6_Vqf32_vadd_Vqf32Vqf32(ds0, Q6_Vqf32_vmpy_VsfVsf(d0, d0));
        ds1 = Q6_Vqf32_vadd_Vqf32Vqf32(ds1, Q6_Vqf32_vmpy_VsfVsf(d1, d1));
        bs0 = Q6_Vqf32_vadd_Vqf32Vqf32(bs0, Q6_Vqf32_vmpy_VsfVsf(b0, b0));
        bs1 = Q6_Vqf32_vadd_Vqf32Vqf32(bs1, Q6_Vqf32_vmpy_VsfVsf(b1, b1));
    }
    if (i < nv) {
        const HVX_Vector b0 = hvx_gdn_lq_ftz_vec(vb[i], v_abs_mask, v_ftz_lim);
        const HVX_Vector a0 = hvx_gdn_lq_ftz_vec(va[i], v_abs_mask, v_ftz_lim);
        const HVX_Vector d0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a0, b0));
        ds0 = Q6_Vqf32_vadd_Vqf32Vqf32(ds0, Q6_Vqf32_vmpy_VsfVsf(d0, d0));
        bs0 = Q6_Vqf32_vadd_Vqf32Vqf32(bs0, Q6_Vqf32_vmpy_VsfVsf(b0, b0));
    }
    float diff_sq = hvx_gdn_deltas_reduce_sum_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(ds0, ds1)));
    float base_sq = hvx_gdn_deltas_reduce_sum_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(bs0, bs1)));
    for (uint32_t k = nv << 5; k < n; ++k) {
        const float b = htp_gdn_lq_ftz_f32(s_before[k]);
        const float d = htp_gdn_lq_ftz_f32(s_after[k]) - b;
        diff_sq += d * d;
        base_sq += b * b;
    }
    return sqrtf(diff_sq) / (sqrtf(base_sq) + 1e-6f);
}
#endif

static inline float htp_gdn_deltas_drift_f32(
        const float * s_before,
        const float * s_after,
        uint32_t      n) {
    if (!s_before || !s_after || n == 0u) {
        return 0.0f;
    }
#if defined(__hexagon__) && defined(__HVX__)
    if ((((uintptr_t) s_before | (uintptr_t) s_after) & 127u) == 0u) {
        return hvx_gdn_deltas_drift_f32_hvx(s_before, s_after, n);
    }
#endif
    return htp_gdn_deltas_drift_f32_scalar(s_before, s_after, n);
}

// Gated DeltaNet-2 (NeurIPS 2026) decoupled channel-wise erase/write recurrence:
//   mem[c]      = sum_r S[r, c] * k[r]
//   S_new[r, c] = FTZ(alpha * S[r, c] - (alpha * b_erase[r] * k[r]) * mem[c] + k[r] * (w_write[c] * v[c]))
//   out[c]      = sum_r S_new[r, c] * q[r]
// Reduces identically to GDN-1 when b_erase[r] == beta and w_write[c] == beta.
static inline float htp_gdn2_sanitize_f32(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    const uint32_t mag = u & 0x7fffffffu;
    return (mag > HTP_GDN_LQ_FTZ_BITS && mag < 0x7f800000u) ? x : 0.0f;
}

static inline void htp_gdn2_step_f32_scalar(
        float *       state_f32,
        const float * q,
        const float * k,
        const float * v,
        float         alpha,
        const float * b_erase,
        const float * w_write,
        float *       out_vec) {
    if (!state_f32 || !q || !k || !v || !b_erase || !w_write || !out_vec) {
        return;
    }
    const float a = htp_gdn2_sanitize_f32(alpha);
    float mem[HTP_GDN_LQ_SV];
    float wv[HTP_GDN_LQ_SV];
    for (uint32_t c = 0; c < HTP_GDN_LQ_SV; ++c) {
        mem[c]     = 0.0f;
        wv[c]      = htp_gdn2_sanitize_f32(htp_gdn2_sanitize_f32(w_write[c]) * htp_gdn2_sanitize_f32(v[c]));
        out_vec[c] = 0.0f;
    }
    for (uint32_t r = 0; r < HTP_GDN_LQ_SK; ++r) {
        const float * row = state_f32 + (size_t) r * HTP_GDN_LQ_SV;
        const float   kr  = htp_gdn2_sanitize_f32(k[r]);
        for (uint32_t c = 0; c < HTP_GDN_LQ_SV; ++c) {
            mem[c] += row[c] * kr;
        }
    }
    for (uint32_t c = 0; c < HTP_GDN_LQ_SV; ++c) {
        mem[c] = htp_gdn2_sanitize_f32(mem[c]);
    }
    for (uint32_t r = 0; r < HTP_GDN_LQ_SK; ++r) {
        float *     row  = state_f32 + (size_t) r * HTP_GDN_LQ_SV;
        const float kr   = htp_gdn2_sanitize_f32(k[r]);
        const float qr   = htp_gdn2_sanitize_f32(q[r]);
        const float ek_r = htp_gdn2_sanitize_f32(a * htp_gdn2_sanitize_f32(b_erase[r]) * kr);
        for (uint32_t c = 0; c < HTP_GDN_LQ_SV; ++c) {
            const float s_new = htp_gdn2_sanitize_f32(a * row[c] - ek_r * mem[c] + kr * wv[c]);
            row[c]      = s_new;
            out_vec[c] += s_new * qr;
        }
    }
    for (uint32_t c = 0; c < HTP_GDN_LQ_SV; ++c) {
        out_vec[c] = htp_gdn2_sanitize_f32(out_vec[c]);
    }
}

#if defined(__hexagon__) && defined(__HVX__)

static inline HVX_Vector hvx_gdn2_sanitize_vec(HVX_Vector v, HVX_Vector v_abs_mask, HVX_Vector v_ftz_lim, HVX_Vector v_inf_bits) {
    const HVX_Vector v_abs = Q6_V_vand_VV(v, v_abs_mask);
    const HVX_VectorPred q_ok = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(v_abs, v_ftz_lim), Q6_Q_vcmp_gt_VwVw(v_inf_bits, v_abs));
    return Q6_V_vmux_QVV(q_ok, v, Q6_V_vzero());
}

// Process one 64-column half (2 HVX vectors/row = 32 KiB L1D working set) with <=10 persistent HVX regs (0 spills).
static inline void hvx_gdn2_half_step_hvx(
        HVX_Vector * restrict       vs,
        const HVX_Vector * restrict vv,
        const HVX_Vector * restrict vw,
        HVX_Vector * restrict       vout,
        uint32_t                    col_voff,
        const float * restrict      q,
        const float * restrict      k,
        float                       a_clean,
        const float * restrict      b_erase) {
    const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_ftz_lim  = Q6_V_vsplat_R((int32_t) HTP_GDN_LQ_FTZ_BITS);
    const HVX_Vector v_inf_bits = Q6_V_vsplat_R(0x7f800000);
    const HVX_Vector v_alpha    = hvx_gdn_lq_splat_f32(a_clean);

    // Pass 1: mem = S^T k (2 Vqf32 accumulators)
    HVX_Vector m0 = Q6_V_vzero();
    HVX_Vector m1 = Q6_V_vzero();

    for (uint32_t r = 0; r < HTP_GDN_LQ_SK; ++r) {
        const HVX_Vector v_kr = hvx_gdn_lq_splat_f32(htp_gdn2_sanitize_f32(k[r]));
        const HVX_Vector * restrict row = vs + 4u * r + col_voff;
        m0 = Q6_Vqf32_vadd_Vqf32Vqf32(m0, Q6_Vqf32_vmpy_VsfVsf(row[0], v_kr));
        m1 = Q6_Vqf32_vadd_Vqf32Vqf32(m1, Q6_Vqf32_vmpy_VsfVsf(row[1], v_kr));
    }

    m0 = hvx_gdn2_sanitize_vec(Q6_Vsf_equals_Vqf32(m0), v_abs_mask, v_ftz_lim, v_inf_bits);
    m1 = hvx_gdn2_sanitize_vec(Q6_Vsf_equals_Vqf32(m1), v_abs_mask, v_ftz_lim, v_inf_bits);

    const HVX_Vector wv0 = hvx_gdn2_sanitize_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
        hvx_gdn2_sanitize_vec(vw[col_voff + 0u], v_abs_mask, v_ftz_lim, v_inf_bits),
        hvx_gdn2_sanitize_vec(vv[col_voff + 0u], v_abs_mask, v_ftz_lim, v_inf_bits))), v_abs_mask, v_ftz_lim, v_inf_bits);
    const HVX_Vector wv1 = hvx_gdn2_sanitize_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
        hvx_gdn2_sanitize_vec(vw[col_voff + 1u], v_abs_mask, v_ftz_lim, v_inf_bits),
        hvx_gdn2_sanitize_vec(vv[col_voff + 1u], v_abs_mask, v_ftz_lim, v_inf_bits))), v_abs_mask, v_ftz_lim, v_inf_bits);

    // Pass 2: decoupled erase/write state update + output projection (FTZ before every store)
    HVX_Vector o0 = Q6_V_vzero();
    HVX_Vector o1 = Q6_V_vzero();

    for (uint32_t r = 0; r < HTP_GDN_LQ_SK; ++r) {
        const float kr_f = htp_gdn2_sanitize_f32(k[r]);
        const float qr_f = htp_gdn2_sanitize_f32(q[r]);
        const float ek_f = htp_gdn2_sanitize_f32(a_clean * htp_gdn2_sanitize_f32(b_erase[r]) * kr_f);

        const HVX_Vector v_kr = hvx_gdn_lq_splat_f32(kr_f);
        const HVX_Vector v_qr = hvx_gdn_lq_splat_f32(qr_f);
        const HVX_Vector v_ek = hvx_gdn_lq_splat_f32(ek_f);

        HVX_Vector * restrict row = vs + 4u * r + col_voff;

        HVX_Vector s0 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(row[0], v_alpha), Q6_Vqf32_vmpy_VsfVsf(m0, v_ek));
        s0 = hvx_gdn2_sanitize_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(s0, Q6_Vqf32_vmpy_VsfVsf(wv0, v_kr))), v_abs_mask, v_ftz_lim, v_inf_bits);
        row[0] = s0;
        o0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0, Q6_Vqf32_vmpy_VsfVsf(s0, v_qr));

        HVX_Vector s1 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(row[1], v_alpha), Q6_Vqf32_vmpy_VsfVsf(m1, v_ek));
        s1 = hvx_gdn2_sanitize_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(s1, Q6_Vqf32_vmpy_VsfVsf(wv1, v_kr))), v_abs_mask, v_ftz_lim, v_inf_bits);
        row[1] = s1;
        o1 = Q6_Vqf32_vadd_Vqf32Vqf32(o1, Q6_Vqf32_vmpy_VsfVsf(s1, v_qr));
    }

    vout[col_voff + 0u] = hvx_gdn2_sanitize_vec(Q6_Vsf_equals_Vqf32(o0), v_abs_mask, v_ftz_lim, v_inf_bits);
    vout[col_voff + 1u] = hvx_gdn2_sanitize_vec(Q6_Vsf_equals_Vqf32(o1), v_abs_mask, v_ftz_lim, v_inf_bits);
}

// Native HVX Gated DeltaNet-2 step (128x128 FP32 state, zero HVX/Vqf32 spills, FTZ+finite guarded).
static inline void hvx_gdn2_step_f32_hvx(
        float * restrict       state_f32,
        const float * restrict q,
        const float * restrict k,
        const float * restrict v,
        float                  alpha,
        const float * restrict b_erase,
        const float * restrict w_write,
        float * restrict       out_vec) {
    HVX_Vector * restrict       vs   = (HVX_Vector *) state_f32;
    const HVX_Vector * restrict vv   = (const HVX_Vector *) v;
    const HVX_Vector * restrict vw   = (const HVX_Vector *) w_write;
    HVX_Vector * restrict       vout = (HVX_Vector *) out_vec;
    const float a_clean = htp_gdn2_sanitize_f32(alpha);

    hvx_gdn2_half_step_hvx(vs, vv, vw, vout, 0u, q, k, a_clean, b_erase);
    hvx_gdn2_half_step_hvx(vs, vv, vw, vout, 2u, q, k, a_clean, b_erase);
}

#endif // __hexagon__ && __HVX__

static inline void htp_gdn2_step_f32(
        float *       state_f32,
        const float * q,
        const float * k,
        const float * v,
        float         alpha,
        const float * b_erase,
        const float * w_write,
        float *       out_vec) {
    if (!state_f32 || !q || !k || !v || !b_erase || !w_write || !out_vec) {
        return;
    }
#if defined(__hexagon__) && defined(__HVX__)
    if ((((uintptr_t) state_f32 | (uintptr_t) v | (uintptr_t) w_write | (uintptr_t) out_vec) & 127u) == 0u) {
        hvx_gdn2_step_f32_hvx(state_f32, q, k, v, alpha, b_erase, w_write, out_vec);
        return;
    }
#endif
    htp_gdn2_step_f32_scalar(state_f32, q, k, v, alpha, b_erase, w_write, out_vec);
}

static inline void htp_gdn2_window_step(
        htp_gdn_lq_window_t * win,
        htp_gdn_lq_state_t *  checkpoint_out,
        const float *         q,
        const float *         k,
        const float *         v,
        float                 alpha,
        const float *         b_erase,
        const float *         w_write,
        uint32_t              max_comp,
        float *               out_vec) {
    if (!win || !checkpoint_out || !q || !k || !v || !b_erase || !w_write || !out_vec) {
        return;
    }
    if (win->window_len == 0u) {
        win->window_len = HTP_GDN_LQ_DEFAULT_WIN;
    }
    htp_gdn2_step_f32(win->state_f32, q, k, v, alpha, b_erase, w_write, out_vec);
    win->step_in_window++;
    win->dirty_window = true;
    if (win->step_in_window >= win->window_len) {
        htp_gdn_lq_quant_state(win->state_f32, checkpoint_out, max_comp);
        htp_gdn_lq_dequant_state(checkpoint_out, win->state_f32);
        win->step_in_window = 0u;
        win->dirty_window   = false;
        win->n_leaps++;
        checkpoint_out->window_len     = win->window_len;
        checkpoint_out->step_in_window = 0u;
    }
}

#ifdef __cplusplus
}
#endif

#endif // HVX_GDN_LEAPQUANT_H
