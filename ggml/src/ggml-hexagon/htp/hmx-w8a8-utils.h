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

static inline bool hmx_w8a8_f16_inv_scales_quad(
        HVX_Vector vmax0,
        HVX_Vector vmax1,
        HVX_Vector vmax2,
        HVX_Vector vmax3,
        float scale_out,
        float * restrict d_a_out,
        HVX_Vector * restrict v_inv0_hf,
        HVX_Vector * restrict v_inv1_hf,
        HVX_Vector * restrict v_inv2_hf,
        HVX_Vector * restrict v_inv3_hf,
        HVX_Vector * restrict v_inv0_sf,
        HVX_Vector * restrict v_inv1_sf,
        HVX_Vector * restrict v_inv2_sf,
        HVX_Vector * restrict v_inv3_sf) {
    const HVX_Vector v_scale_out = hvx_vec_splat_f32(scale_out);
    const HVX_Vector v_127       = hvx_vec_splat_f32(127.0f);
    const HVX_Vector v_eps       = hvx_vec_splat_f32(1e-30f);

    HVX_Vector v_m02 = Q6_V_lo_W(Q6_W_vshuff_VVR(vmax2, vmax0, -4));
    HVX_Vector v_m13 = Q6_V_lo_W(Q6_W_vshuff_VVR(vmax3, vmax1, -4));
    HVX_Vector v_m4  = Q6_V_lo_W(Q6_W_vshuff_VVR(v_m13, v_m02, -4));
    hvx_vec_store_u(d_a_out, 4 * sizeof(float), hvx_vec_mul_f32_f32(v_m4, v_scale_out));

    HVX_Vector v_inv4 = Q6_V_vmux_QVV(
        Q6_Q_vcmp_gt_VsfVsf(v_m4, v_eps),
        hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(v_m4), v_127),
        Q6_V_vzero());

    uint32_t u0 = (uint32_t) Q6_R_vextract_VR(v_inv4, 0);
    uint32_t u1 = (uint32_t) Q6_R_vextract_VR(v_inv4, 4);
    uint32_t u2 = (uint32_t) Q6_R_vextract_VR(v_inv4, 8);
    uint32_t u3 = (uint32_t) Q6_R_vextract_VR(v_inv4, 12);
    // Use native Vhf multiply when all 4 scales fit in FP16 normal range (<= 32768.0f).
    if ((u0 <= 0x47000000u) & (u1 <= 0x47000000u) & (u2 <= 0x47000000u) & (u3 <= 0x47000000u)) {
        HVX_Vector inv_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_V_vzero(), hvx_vec_f32_to_qf32(v_inv4)));
        *v_inv0_hf = Q6_Vh_vsplat_R((uint32_t) Q6_R_vextract_VR(inv_hf, 0)  & 0xffffu);
        *v_inv1_hf = Q6_Vh_vsplat_R((uint32_t) Q6_R_vextract_VR(inv_hf, 4)  & 0xffffu);
        *v_inv2_hf = Q6_Vh_vsplat_R((uint32_t) Q6_R_vextract_VR(inv_hf, 8)  & 0xffffu);
        *v_inv3_hf = Q6_Vh_vsplat_R((uint32_t) Q6_R_vextract_VR(inv_hf, 12) & 0xffffu);
        return true;
    }
    *v_inv0_sf = Q6_V_vsplat_R(u0);
    *v_inv1_sf = Q6_V_vsplat_R(u1);
    *v_inv2_sf = Q6_V_vsplat_R(u2);
    *v_inv3_sf = Q6_V_vsplat_R(u3);
    return false;
}
#endif

#endif /* HMX_W8A8_UTILS_H */
