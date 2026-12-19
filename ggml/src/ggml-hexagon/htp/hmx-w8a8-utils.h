#ifndef HMX_W8A8_UTILS_H
#define HMX_W8A8_UTILS_H

#include <stddef.h>
#include <stdint.h>

#include "hvx-utils.h"

#ifndef HMX_W8A8_ACT_TILE_SIZE
#define HMX_W8A8_ACT_TILE_SIZE 2048
#endif

static inline HVX_Vector hmx_qf32_to_i32_zp128(HVX_Vector v_qf) {
    const HVX_Vector v_128p5 = Q6_V_vsplat_R(0x43008000);
    return Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_qf, v_128p5)));
}

static inline void hmx_w8a8_emit_scales_and_bias(
        HVX_Vector v_max_sf,
        float scale_const,
        HVX_Vector v_sum_w,
        HVX_Vector v_l1_w,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out) {

    // |sum_k (a - 128) * w_hat| <= 127 * l1_w = (l1_w << 7) - l1_w, with (l1_w << 7) <= 32768 * 2^p
    // Slack is >= l1_w >= 2^(p+7) for p > 0, so adding half-ULP (2^(p-1)) cannot overflow.
    HVX_Vector v_max_mag = Q6_Vw_vasl_VwR(v_l1_w, 7);
    HVX_Vector v_p       = Q6_Vw_vmax_VwVw(Q6_V_vzero(), Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(17), Q6_Vuw_vcl0_Vuw(v_max_mag)));
    HVX_Vector v_rnd     = Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(1), v_p), 1);
    HVX_Vector v_ib      = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(32768), v_p), v_rnd), Q6_Vw_vasl_VwR(v_sum_w, 7));

    HVX_Vector v_dw_base       = hvx_vec_mul_f32_f32(v_max_sf, hvx_vec_splat_f32(scale_const));
    HVX_Vector v_pow2_sf       = Q6_Vsf_equals_Vw(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(1), v_p));
    *(HVX_Vector *) dst_scales = hvx_vec_mul_f32_f32(v_dw_base, v_pow2_sf);

    HVX_Vector v_exp_hi = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(16), v_p);
    HVX_Vector v_exp_lo = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(24), v_p);
    bias_out[0] = Q6_Vw_vasl_VwR(v_exp_hi, 10);
    bias_out[1] = v_ib;
    bias_out[2] = Q6_Vw_vasl_VwR(v_exp_lo, 10);
    bias_out[3] = v_ib;
}

static inline void hmx_w8a8_emit_scales_and_bias_zp0(
        HVX_Vector v_max_sf,
        float scale_const,
        HVX_Vector v_l1_w,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out) {

    // Unsigned a_u8 in [0, 255] (zp = 0): |sum_k a_u8 * w_hat| <= 255 * l1_w < (l1_w << 8) <= 32768 * 2^p
    // Add half-ULP (2^(p-1) for p > 0) so truncating the low p bits rounds to nearest instead of biasing negative.
    HVX_Vector v_max_mag = Q6_Vw_vasl_VwR(v_l1_w, 8);
    HVX_Vector v_p       = Q6_Vw_vmax_VwVw(Q6_V_vzero(), Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(17), Q6_Vuw_vcl0_Vuw(v_max_mag)));
    HVX_Vector v_rnd     = Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(1), v_p), 1);
    HVX_Vector v_ib      = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(32768), v_p), v_rnd);

    HVX_Vector v_dw_base       = hvx_vec_mul_f32_f32(v_max_sf, hvx_vec_splat_f32(scale_const));
    HVX_Vector v_pow2_sf       = Q6_Vsf_equals_Vw(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(1), v_p));
    *(HVX_Vector *) dst_scales = hvx_vec_mul_f32_f32(v_dw_base, v_pow2_sf);

    HVX_Vector v_exp_hi = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(16), v_p);
    HVX_Vector v_exp_lo = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(24), v_p);
    bias_out[0] = Q6_Vw_vasl_VwR(v_exp_hi, 10);
    bias_out[1] = v_ib;
    bias_out[2] = Q6_Vw_vasl_VwR(v_exp_lo, 10);
    bias_out[3] = v_ib;
}

static inline HVX_Vector hmx_w8a8_scale_sf_from_max_f32(HVX_Vector v_max_sf, float num) {
    HVX_VectorPred q_pos  = Q6_Q_vcmp_gt_VsfVsf(v_max_sf, hvx_vec_splat_f32(1e-30f));
    HVX_Vector v_inv_raw  = hvx_vec_inverse_f32(v_max_sf);
    return Q6_V_vmux_QVV(q_pos, hvx_vec_mul_f32_f32(v_inv_raw, hvx_vec_splat_f32(num)), Q6_V_vzero());
}

static inline HVX_Vector hmx_w8a8_scale_qf_from_max_f32(HVX_Vector v_max_sf, float num) {
    return hvx_vec_f32_to_qf32(hmx_w8a8_scale_sf_from_max_f32(v_max_sf, num));
}

static inline HVX_Vector hmx_w8a8_inv127_from_max_f32(HVX_Vector v_max_sf) {
    return hmx_w8a8_scale_qf_from_max_f32(v_max_sf, 127.0f);
}

static inline void hmx_w8a8_inv127_from_max_f16(
        HVX_Vector v_max_sc,
        HVX_Vector * restrict v_max_sf_out,
        HVX_Vector * restrict v_inv127_qf_out) {
    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    HVX_Vector v_max_sf        = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_max_sc), v_one_f16)));
    *v_max_sf_out              = v_max_sf;
    *v_inv127_qf_out           = hmx_w8a8_inv127_from_max_f32(v_max_sf);
}

static inline HVX_Vector hmx_w8a8_m_b4_from_sc_qf(HVX_Vector v_sc_qf, HVX_Vector v_inv127_qf) {
    HVX_Vector v_m_u8 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_Vqf32Vqf32(v_sc_qf, v_inv127_qf));
    HVX_Vector v_m_h  = Q6_Vh_vpacke_VwVw(v_m_u8, v_m_u8);
    return Q6_V_vxor_VV(Q6_Vh_vshuff_Vh(Q6_Vb_vshuff_Vb(Q6_Vb_vpacke_VhVh(v_m_h, v_m_h))), Q6_Vb_vsplat_R(0x80));
}

#if __HVX_ARCH__ >= 79
static inline HVX_Vector hmx_w8a8_m_b4_from_sc_sf(HVX_Vector v_sc_sf, HVX_Vector v_inv127_sf) {
    HVX_Vector v_m_u8 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(v_sc_sf, v_inv127_sf));
    HVX_Vector v_m_h  = Q6_Vh_vpacke_VwVw(v_m_u8, v_m_u8);
    return Q6_V_vxor_VV(Q6_Vh_vshuff_Vh(Q6_Vb_vshuff_Vb(Q6_Vb_vpacke_VhVh(v_m_h, v_m_h))), Q6_Vb_vsplat_R(0x80));
}

static inline HVX_Vector hmx_w8a8_m_b4_from_f16_sf(HVX_Vector v_sc, HVX_Vector v_inv127_sf) {
    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    HVX_Vector v_sc_sf         = Q6_V_lo_W(Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_sc), v_one_f16));
    return hmx_w8a8_m_b4_from_sc_sf(v_sc_sf, v_inv127_sf);
}

static inline void hmx_w8a8_m_b4_pair_from_f16_sf(
        HVX_Vector v_sc,
        HVX_Vector v_inv127_sf,
        HVX_Vector * restrict v_m_b0_out,
        HVX_Vector * restrict v_m_b1_out) {
    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    HVX_VectorPair vp_sc_sf    = Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_sc), v_one_f16);
    *v_m_b0_out                = hmx_w8a8_m_b4_from_sc_sf(Q6_V_lo_W(vp_sc_sf), v_inv127_sf);
    *v_m_b1_out                = hmx_w8a8_m_b4_from_sc_sf(Q6_V_hi_W(vp_sc_sf), v_inv127_sf);
}
#endif

#if __HVX_ARCH__ >= 81
static inline bool hmx_w8a8_inv127_from_max_f16_ex(
        HVX_Vector v_max_sc,
        HVX_Vector * restrict v_max_sf_out,
        HVX_Vector * restrict v_inv127_sf_out,
        HVX_Vector * restrict v_inv127_hf_out) {
    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    HVX_Vector v_max_sf        = Q6_V_lo_W(Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_max_sc), v_one_f16));
    HVX_Vector v_inv127_sf     = hmx_w8a8_scale_sf_from_max_f32(v_max_sf, 127.0f);
    *v_max_sf_out              = v_max_sf;
    *v_inv127_sf_out           = v_inv127_sf;

    HVX_Vector v_m = Q6_Vsf_vmax_VsfVsf(v_inv127_sf, Q6_V_vror_VR(v_inv127_sf, 64));
    v_m = Q6_Vsf_vmax_VsfVsf(v_m, Q6_V_vror_VR(v_m, 32));
    v_m = Q6_Vsf_vmax_VsfVsf(v_m, Q6_V_vror_VR(v_m, 16));
    v_m = Q6_Vsf_vmax_VsfVsf(v_m, Q6_V_vror_VR(v_m, 8));
    v_m = Q6_Vsf_vmax_VsfVsf(v_m, Q6_V_vror_VR(v_m, 4));
    if ((uint32_t) Q6_R_vextract_VR(v_m, 0) <= 0x47000000u) {
        HVX_Vector v_q = hvx_vec_f32_to_qf32(v_inv127_sf);
        *v_inv127_hf_out = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(v_q, v_q)));
        return true;
    }
    *v_inv127_hf_out = Q6_V_vzero();
    return false;
}

static inline HVX_Vector hmx_w8a8_m_b4_from_f16_vhf(HVX_Vector v_sc, HVX_Vector v_inv127_hf) {
    HVX_Vector v_m_h  = Q6_Vh_equals_Vhf_rnd(Q6_Vhf_vmpy_VhfVhf(v_sc, v_inv127_hf));
    HVX_Vector v_m_b  = Q6_Vb_vpacke_VhVh(v_m_h, v_m_h);
    HVX_Vector v_m_b2 = Q6_Vb_vshuff_Vb(v_m_b);
    return Q6_V_lo_W(Q6_W_vshuff_VVR(v_m_b2, v_m_b2, -2));
}

static inline void hmx_w8a8_m_b4_pair_from_f16_vhf(
        HVX_Vector v_sc,
        HVX_Vector v_inv127_hf,
        HVX_Vector * restrict v_m_b0_out,
        HVX_Vector * restrict v_m_b1_out) {
    HVX_Vector     v_m_h  = Q6_Vh_equals_Vhf_rnd(Q6_Vhf_vmpy_VhfVhf(v_sc, v_inv127_hf));
    HVX_Vector     v_m_b  = Q6_Vb_vpacke_VhVh(v_m_h, v_m_h);
    HVX_Vector     v_m_b2 = Q6_Vb_vshuff_Vb(v_m_b);
    HVX_VectorPair vp_m4  = Q6_W_vshuff_VVR(v_m_b2, v_m_b2, -2);
    *v_m_b0_out           = Q6_V_lo_W(vp_m4);
    *v_m_b1_out           = Q6_V_hi_W(vp_m4);
}
#endif

static inline HVX_Vector hmx_w8a8_m_b4_from_f16(HVX_Vector v_sc, HVX_Vector v_inv127_qf) {
    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    HVX_Vector v_sc_qf         = Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_sc), v_one_f16));
    return hmx_w8a8_m_b4_from_sc_qf(v_sc_qf, v_inv127_qf);
}

static inline void hmx_w8a8_m_b4_pair_from_f16(
        HVX_Vector v_sc,
        HVX_Vector v_inv127_qf,
        HVX_Vector * restrict v_m_b0_out,
        HVX_Vector * restrict v_m_b1_out) {
    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    HVX_VectorPair vp_sc_qf    = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_sc), v_one_f16);
    *v_m_b0_out                = hmx_w8a8_m_b4_from_sc_qf(Q6_V_lo_W(vp_sc_qf), v_inv127_qf);
    *v_m_b1_out                = hmx_w8a8_m_b4_from_sc_qf(Q6_V_hi_W(vp_sc_qf), v_inv127_qf);
}

static inline void hmx_w8a8_store_and_accum_pair(
        HVX_Vector * restrict tile_dst,
        int pair_idx,
        HVX_Vector v_W0,
        HVX_Vector v_W1,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {

    const HVX_Vector v_ones_s8 = Q6_Vb_vsplat_R(1);
    tile_dst[2 * pair_idx + 0] = v_W0;
    tile_dst[2 * pair_idx + 1] = v_W1;

    // Non-FWHT rescaled weights are bounded in [-127, 127], so |W0| + |W1| <= 254 fits in uint8.
    HVX_Vector v_abs_sum = Q6_Vb_vadd_VbVb(Q6_Vb_vabs_Vb(v_W0), Q6_Vb_vabs_Vb(v_W1));
    *v_sum_w = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpyacc_VwVbVb(*v_sum_w, v_W0, v_ones_s8), v_W1, v_ones_s8);
    *v_l1_w  = Q6_Vw_vrmpyacc_VwVubVb(*v_l1_w, v_abs_sum, v_ones_s8);
}

static inline void hmx_w8a8_rescale_pair_wb(
        HVX_Vector v_q0,
        HVX_Vector v_q1,
        HVX_Vector v_m_b4,
        HVX_Vector * restrict tile_dst,
        int pair_idx,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {

    HVX_Vector     v_neg1_h   = Q6_Vh_vsplat_R(-1);
    HVX_VectorPair vp_tie_adj = Q6_W_vcombine_VV(v_neg1_h, v_neg1_h);
    HVX_VectorPair vp_p01     = Q6_Wh_vmpy_VbVb(v_q0, v_m_b4);
    HVX_VectorPair vp_p23     = Q6_Wh_vmpyacc_WhVbVb(vp_tie_adj, v_q1, v_m_b4);

#if __HVX_ARCH__ >= 79
    HVX_Vector v_W0 = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_V_hi_W(vp_p01), Q6_V_lo_W(vp_p01), 7);
    HVX_Vector v_W1 = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_V_hi_W(vp_p23), Q6_V_lo_W(vp_p23), 7);
#else
    HVX_Vector v_W0 = Q6_Vb_vround_VhVh_sat(Q6_Vh_vasl_VhR(Q6_V_hi_W(vp_p01), 1),
                                            Q6_Vh_vasl_VhR(Q6_V_lo_W(vp_p01), 1));
    HVX_Vector v_W1 = Q6_Vb_vround_VhVh_sat(Q6_Vh_vasl_VhR(Q6_V_hi_W(vp_p23), 1),
                                            Q6_Vh_vasl_VhR(Q6_V_lo_W(vp_p23), 1));
#endif
    hmx_w8a8_store_and_accum_pair(tile_dst, pair_idx, v_W0, v_W1, v_sum_w, v_l1_w);
}

#if __HVX_ARCH__ >= 81
static inline void pack_hf_quad_to_u8_sm_pair(
        uint8_t * restrict tile_base,
        uint32_t kt,
        uint32_t rg,
        HVX_Vector hf0,
        HVX_Vector hf1,
        HVX_Vector hf2,
        HVX_Vector hf3) {
    const HVX_Vector v_zp_u8   = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_min_u8b = Q6_Vb_vsplat_R(1);

    HVX_Vector vb02 = Q6_Vb_vshuff_Vb(Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf2), Q6_Vh_equals_Vhf_rnd(hf0)));
    HVX_Vector vb13 = Q6_Vb_vshuff_Vb(Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf3), Q6_Vh_equals_Vhf_rnd(hf1)));
    HVX_VectorPair w_u8 = Q6_W_vshuff_VVR(vb13, vb02, -1);

    ((HVX_Vector *) (tile_base + (size_t) (kt + 0) * HMX_W8A8_ACT_TILE_SIZE))[rg] =
        Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_lo_W(w_u8), v_zp_u8), v_min_u8b);
    ((HVX_Vector *) (tile_base + (size_t) (kt + 1) * HMX_W8A8_ACT_TILE_SIZE))[rg] =
        Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_hi_W(w_u8), v_zp_u8), v_min_u8b);
}

static inline void hmx_pack_hf_quad_to_u8_cm_pair(
        uint8_t * restrict tile_base,
        uint32_t kt,
        uint32_t rg,
        HVX_Vector hf0,
        HVX_Vector hf1,
        HVX_Vector hf2,
        HVX_Vector hf3) {
    const HVX_Vector v_zp_u8   = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_min_u8b = Q6_Vb_vsplat_R(1);

    HVX_Vector     vb01 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf1), Q6_Vh_equals_Vhf_rnd(hf0));
    HVX_Vector     vb23 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf3), Q6_Vh_equals_Vhf_rnd(hf2));
    HVX_VectorPair w_u8 = Q6_W_vdeal_VVR(vb23, vb01, -32);

    ((HVX_Vector *) (tile_base + (size_t) (kt + 0) * HMX_W8A8_ACT_TILE_SIZE))[rg] =
        Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_lo_W(w_u8), v_zp_u8), v_min_u8b);
    ((HVX_Vector *) (tile_base + (size_t) (kt + 1) * HMX_W8A8_ACT_TILE_SIZE))[rg] =
        Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_hi_W(w_u8), v_zp_u8), v_min_u8b);
}

// Same as hmx_pack_hf_quad_to_u8_cm_pair for interleaved Q6_Vhf_equals_Wqf32 inputs (skips 4x vdealh).
static inline void hmx_pack_hf_quad_shuff_to_u8_cm_pair(
        uint8_t * restrict tile_base,
        uint32_t kt,
        uint32_t rg,
        HVX_Vector hf0,
        HVX_Vector hf1,
        HVX_Vector hf2,
        HVX_Vector hf3) {
    const HVX_Vector v_zp_u8   = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_min_u8b = Q6_Vb_vsplat_R(1);

    HVX_Vector     vb01 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf1), Q6_Vh_equals_Vhf_rnd(hf0));
    HVX_Vector     vb23 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf3), Q6_Vh_equals_Vhf_rnd(hf2));
    HVX_VectorPair w_u8 = Q6_W_vdeal_VVR(vb23, vb01, -1);

    ((HVX_Vector *) (tile_base + (size_t) (kt + 0) * HMX_W8A8_ACT_TILE_SIZE))[rg] =
        Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_lo_W(w_u8), v_zp_u8), v_min_u8b);
    ((HVX_Vector *) (tile_base + (size_t) (kt + 1) * HMX_W8A8_ACT_TILE_SIZE))[rg] =
        Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_hi_W(w_u8), v_zp_u8), v_min_u8b);
}
#endif

// Pack 4 row max vectors into FP32 lanes 0..3 of one vector and zero lanes >= valid_rows.
static inline HVX_Vector hmx_w8a8_reduce_max_quad_f32(
        HVX_Vector vmax0,
        HVX_Vector vmax1,
        HVX_Vector vmax2,
        HVX_Vector vmax3,
        uint32_t valid_rows) {
    HVX_VectorPair d01 = Q6_W_vdeal_VVR(vmax1, vmax0, -4);
    HVX_Vector     m01 = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(d01), Q6_V_hi_W(d01));
    HVX_VectorPair d23 = Q6_W_vdeal_VVR(vmax3, vmax2, -4);
    HVX_Vector     m23 = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(d23), Q6_V_hi_W(d23));
    HVX_VectorPair d03 = Q6_W_vdeal_VVR(m23, m01, -4);
    HVX_Vector     m03 = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(d03), Q6_V_hi_W(d03));
    // Three self-deals fold all 8 chunks per row and land [r0, r1, r2, r3] in lanes 0..3.
    HVX_VectorPair r1   = Q6_W_vdeal_VVR(m03, m03, -4);
    HVX_Vector     m1   = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(r1), Q6_V_hi_W(r1));
    HVX_VectorPair r2   = Q6_W_vdeal_VVR(m1, m1, -4);
    HVX_Vector     m2   = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(r2), Q6_V_hi_W(r2));
    HVX_VectorPair r3   = Q6_W_vdeal_VVR(m2, m2, -4);
    HVX_Vector     v_m4 = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(r3), Q6_V_hi_W(r3));
    return Q6_V_vmux_QVV(Q6_Q_vsetq2_R(valid_rows * sizeof(float)), v_m4, Q6_V_vzero());
}

static inline HVX_Vector hmx_w8a8_reduce_max_quad_f16(
        HVX_Vector vmax_hf0,
        HVX_Vector vmax_hf1,
        HVX_Vector vmax_hf2,
        HVX_Vector vmax_hf3,
        HVX_Vector v_one_f16,
        uint32_t valid_rows) {
    HVX_VectorPair d01 = Q6_W_vdeal_VVR(vmax_hf1, vmax_hf0, -2);
    HVX_Vector     m01 = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(d01), Q6_V_hi_W(d01));
    HVX_VectorPair d23 = Q6_W_vdeal_VVR(vmax_hf3, vmax_hf2, -2);
    HVX_Vector     m23 = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(d23), Q6_V_hi_W(d23));
    HVX_VectorPair d03 = Q6_W_vdeal_VVR(m23, m01, -2);
    HVX_Vector     m03 = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(d03), Q6_V_hi_W(d03));
    // Four self-deals fold all 16 halfword chunks per row; vshuff orders lanes 0..3 for lo widen.
    HVX_VectorPair r1  = Q6_W_vdeal_VVR(m03, m03, -2);
    HVX_Vector     m1  = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(r1), Q6_V_hi_W(r1));
    HVX_VectorPair r2  = Q6_W_vdeal_VVR(m1, m1, -2);
    HVX_Vector     m2  = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(r2), Q6_V_hi_W(r2));
    HVX_VectorPair r3  = Q6_W_vdeal_VVR(m2, m2, -2);
    HVX_Vector     m3  = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(r3), Q6_V_hi_W(r3));
    HVX_VectorPair r4  = Q6_W_vdeal_VVR(m3, m3, -2);
    HVX_Vector     m4  = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(r4), Q6_V_hi_W(r4));
    HVX_Vector     m4s = Q6_Vh_vshuff_Vh(m4);
#if __HVX_ARCH__ >= 81
    HVX_Vector     v_m4 = Q6_V_lo_W(Q6_Wsf_vmpy_VhfVhf(m4s, v_one_f16));
#else
    HVX_Vector     v_m4 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(m4s, v_one_f16)));
#endif
    return Q6_V_vmux_QVV(Q6_Q_vsetq2_R(valid_rows * sizeof(float)), v_m4, Q6_V_vzero());
}

// Broadcast 32-bit lanes 0..3 of v4 into 4 full HVX vectors without scalar extracts.
static inline void hmx_w8a8_splat_quad_w(
        HVX_Vector v4,
        HVX_Vector * restrict v0,
        HVX_Vector * restrict v1,
        HVX_Vector * restrict v2,
        HVX_Vector * restrict v3) {
    HVX_Vector     b1  = Q6_V_lo_W(Q6_W_vshuff_VVR(v4, v4, -4));
    HVX_Vector     b2  = Q6_V_lo_W(Q6_W_vshuff_VVR(b1, b1, -8));
    HVX_Vector     b3  = Q6_V_lo_W(Q6_W_vshuff_VVR(b2, b2, -16));
    HVX_VectorPair b4  = Q6_W_vshuff_VVR(b3, b3, -32);
    HVX_VectorPair b5a = Q6_W_vshuff_VVR(Q6_V_lo_W(b4), Q6_V_lo_W(b4), -64);
    HVX_VectorPair b5b = Q6_W_vshuff_VVR(Q6_V_hi_W(b4), Q6_V_hi_W(b4), -64);
    *v0 = Q6_V_lo_W(b5a);
    *v1 = Q6_V_hi_W(b5a);
    *v2 = Q6_V_lo_W(b5b);
    *v3 = Q6_V_hi_W(b5b);
}

static inline void hmx_w8a8_f32_inv_scales_quad(
        HVX_Vector v_m4,
        float * restrict d_a_out,
        HVX_Vector * restrict v_inv0,
        HVX_Vector * restrict v_inv1,
        HVX_Vector * restrict v_inv2,
        HVX_Vector * restrict v_inv3) {
    const HVX_Vector v_inv_127 = hvx_vec_splat_f32(1.0f / 127.0f);
    const HVX_Vector v_127     = hvx_vec_splat_f32(127.0f);
    const HVX_Vector v_eps     = hvx_vec_splat_f32(1e-30f);

    hvx_vec_store_u(d_a_out, 4 * sizeof(float), hvx_vec_mul_f32_f32(v_m4, v_inv_127));

    HVX_Vector v_inv4 = Q6_V_vmux_QVV(
        Q6_Q_vcmp_gt_VsfVsf(v_m4, v_eps),
        hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(v_m4), v_127),
        Q6_V_vzero());
    hmx_w8a8_splat_quad_w(v_inv4, v_inv0, v_inv1, v_inv2, v_inv3);
}

#if __HVX_ARCH__ >= 81
static inline bool hmx_w8a8_f16_inv_scales_quad(
        HVX_Vector v_m4,
        float scale_out,
        float * restrict d_a_out,
        HVX_Vector * restrict v_inv0,
        HVX_Vector * restrict v_inv1,
        HVX_Vector * restrict v_inv2,
        HVX_Vector * restrict v_inv3) {
    const HVX_Vector v_scale_out = hvx_vec_splat_f32(scale_out);
    const HVX_Vector v_127       = hvx_vec_splat_f32(127.0f);
    const HVX_Vector v_eps       = hvx_vec_splat_f32(1e-30f);

    hvx_vec_store_u(d_a_out, 4 * sizeof(float), hvx_vec_mul_f32_f32(v_m4, v_scale_out));

    HVX_Vector v_inv4 = Q6_V_vmux_QVV(
        Q6_Q_vcmp_gt_VsfVsf(v_m4, v_eps),
        hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(v_m4), v_127),
        Q6_V_vzero());

    // Use native Vhf multiply when all 4 scales fit in FP16 normal range (<= 32768.0f).
    HVX_Vector v_inv_max = Q6_Vsf_vmax_VsfVsf(v_inv4, Q6_V_vror_VR(v_inv4, 8));
    v_inv_max = Q6_Vsf_vmax_VsfVsf(v_inv_max, Q6_V_vror_VR(v_inv_max, 4));
    if ((uint32_t) Q6_R_vextract_VR(v_inv_max, 0) <= 0x47000000u) {
        HVX_Vector v_inv4_qf = hvx_vec_f32_to_qf32(v_inv4);
        // Duplicate v_inv4_qf into lo and hi so each 32-bit lane holds {h_i, h_i}.
        HVX_Vector inv_hf    = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(v_inv4_qf, v_inv4_qf));
        hmx_w8a8_splat_quad_w(inv_hf, v_inv0, v_inv1, v_inv2, v_inv3);
        return true;
    }
    hmx_w8a8_splat_quad_w(v_inv4, v_inv0, v_inv1, v_inv2, v_inv3);
    return false;
}
#endif

#endif /* HMX_W8A8_UTILS_H */
