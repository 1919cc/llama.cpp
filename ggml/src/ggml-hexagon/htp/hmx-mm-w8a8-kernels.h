// --- INT HMX W8A8 SM kernels ---

#include "hmx-w8a8-utils.h"

typedef void (*int_rescale_superblock_fn_t)(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride);

typedef void (*int_rescale_subblock_fn_t)(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        size_t dst_tile_stride,
        uint32_t tiles_per_group,
        uint32_t kt_lo,
        uint32_t kt_hi,
        HVX_Vector * restrict max_sf_out,
        HVX_Vector * restrict sum_w_out,
        HVX_Vector * restrict l1_w_out);

typedef struct __attribute__((aligned(128))) {
    HVX_Vector   max_sf[2];
    HVX_Vector   sum_w[2];
    HVX_Vector   l1_w[2];
    float *      dst_scales[2];
    HVX_Vector * bias_out[2];
    uint32_t     unit_idx[2];
    uint32_t     ct[2];
    uint32_t     count;
} int_weight_rescale_worker_partials_t;

typedef struct {
    int_rescale_superblock_fn_t            rescale_2k_fn;
    int_rescale_superblock_fn_t            rescale_tail_fn;
    int_rescale_subblock_fn_t              rescale_range_fn;
    float                                  scale_mul;
    uint8_t *                              dst_wt_base;
    uint8_t *                              dst_bias_base;
    float *                                dst_scales_base;
    const float *                          w_scale;
    uint32_t                               w_scale_ct_stride;
    const uint8_t *                        src_raw;
    uint32_t                               n_col_tiles;
    uint32_t                               n_k_tiles;
    uint32_t                               n_groups;
    uint32_t                               tail_tiles;
    uint32_t                               aligned_tile_size;
    uint32_t                               raw_shift;
    uint32_t                               n_tot_units;
    uint32_t                               n_units_base;
    uint32_t                               n_units_rem;
    uint32_t                               n_tasks;
    struct fastdiv_values                  n_groups_div;
    struct fastdiv_values                  n_groups_m1_div;
    int_weight_rescale_worker_partials_t * partials;
} int_weight_rescale_state_t;

static const uint8_t __attribute__((aligned(VLEN))) kvalues_mxfp4_x8_lut[128] = {
    0,    0, 8,    0, 16,   0, 24,   0, 32,   0, 48,   0, 64,   0, 96,   0,
    0,    0, 0xf8, 0, 0xf0, 0, 0xe8, 0, 0xe0, 0, 0xd0, 0, 0xc0, 0, 0xa0, 0,
};

// IQ2_XS / IQ2_S kvalues (+8, +25, +43) scaled by 127/43 into int8 [-127, 127].
static const uint8_t __attribute__((aligned(VLEN))) kvalues_iq2_w8a8_lut[128] = {
    0x18, 0, 0x4a, 0, 0x7f, 0, 0x00, 0, 0xe8, 0, 0xb6, 0, 0x81, 0, 0x00, 0,
};

// IQ1_S / IQ1_M kvalues (-9, -7, -1, 1, 7, 9) scaled by 14 into int8 [-126, 126].
static const uint8_t __attribute__((aligned(VLEN))) kvalues_iq1_w8a8_lut[128] = {
    0x82, 0, 0x9e, 0, 0xf2, 0, 0x0e, 0, 0x62, 0, 0x7e, 0, 0x00, 0, 0x00, 0,
};

// IQ3_XXS kvalues (+/-4, 12, ..., 52, 62) scaled by 2 into int8 [-124, 124].
static const uint8_t __attribute__((aligned(VLEN))) kvalues_iq3xxs_w8a8_lut[128] = {
    0x08, 0, 0x18, 0, 0x28, 0, 0x38, 0, 0x48, 0, 0x58, 0, 0x68, 0, 0x7c, 0,
    0xf8, 0, 0xe8, 0, 0xd8, 0, 0xc8, 0, 0xb8, 0, 0xa8, 0, 0x98, 0, 0x84, 0,
};

// IQ3_S kvalues (+/-1, 3, ..., 15) scaled by 8 into int8 [-120, 120].
static const uint8_t __attribute__((aligned(VLEN))) kvalues_iq3s_w8a8_lut[128] = {
    0x08, 0, 0x18, 0, 0x28, 0, 0x38, 0, 0x48, 0, 0x58, 0, 0x68, 0, 0x78, 0,
    0xf8, 0, 0xe8, 0, 0xd8, 0, 0xc8, 0, 0xb8, 0, 0xa8, 0, 0x98, 0, 0x88, 0,
};

#if __HVX_ARCH__ >= 79
// Exact /8 (Q4) and /4 (Q5) LUTs for zero-spill FWHT32.
static const uint8_t __attribute__((aligned(VLEN))) kvalues_mxfp4_x1_lut[128] = {
    0,    0, 1,    0, 2,    0, 3,    0, 4,    0, 6,    0, 8,    0, 12,   0,
    0,    0, 0xff, 0, 0xfe, 0, 0xfd, 0, 0xfc, 0, 0xfa, 0, 0xf8, 0, 0xf4, 0,
};

static const uint8_t __attribute__((aligned(VLEN))) kvalues_iq3s_div8_lut[128] = {
    0x01, 0, 0x03, 0, 0x05, 0, 0x07, 0, 0x09, 0, 0x0b, 0, 0x0d, 0, 0x0f, 0,
    0xff, 0, 0xfd, 0, 0xfb, 0, 0xf9, 0, 0xf7, 0, 0xf5, 0, 0xf3, 0, 0xf1, 0,
};

static const uint8_t __attribute__((aligned(VLEN))) kvalues_iq3xxs_div4_lut[128] = {
    0x02, 0, 0x06, 0, 0x0a, 0, 0x0e, 0, 0x12, 0, 0x16, 0, 0x1a, 0, 0x1f, 0,
    0xfe, 0, 0xfa, 0, 0xf6, 0, 0xf2, 0, 0xee, 0, 0xea, 0, 0xe6, 0, 0xe1, 0,
};

// IQ2_XS / IQ2_S kvalues (+8, +25, +43) scaled by 63/43 for exact int8 Stage-3 FWHT32 (max 63+63=126).
static const uint8_t __attribute__((aligned(VLEN))) kvalues_iq2_fwht_lut[128] = {
    12, 0, 37, 0, 63, 0, 0, 0, (uint8_t) -12, 0, (uint8_t) -37, 0, (uint8_t) -63, 0, 0, 0,
};

// IQ1_S / IQ1_M kvalues (-9, -7, -1, 1, 7, 9) scaled by 7 into [-63, 63] at 0..5, negated at 8..13 (bit 3 = RS flip).
static const uint8_t __attribute__((aligned(VLEN))) kvalues_iq1_fwht_lut[128] = {
    (uint8_t) -63, 0, (uint8_t) -49, 0, (uint8_t) -7, 0, (uint8_t)  7, 0,
    (uint8_t)  49, 0, (uint8_t)  63, 0, 0,            0, 0,            0,
    (uint8_t)  63, 0, (uint8_t)  49, 0, (uint8_t)  7, 0, (uint8_t) -7, 0,
    (uint8_t) -49, 0, (uint8_t) -63, 0, 0,            0, 0,            0,
};

// Rudin-Shapiro sign flips encoded as bit 3 per byte for 16-entry vlut32 tables (IQ1_S / IQ1_M).
static const uint32_t hmx_w8a8_fwht32_rs_bit3[8] = {
    0x08000000u, 0x00080000u, 0x08000000u, 0x08000808u,
    0x08000000u, 0x00080000u, 0x00080808u, 0x00080000u,
};

// Pre-XOR bit-3 nibble sign masks for odd/sign-bit 4-bit LUTs (RS signs + neg36 folded into one vxor).
static const uint32_t hmx_w8a8_fwht32_rs_nib8_xor[4] = {
    0x08800000u, 0x88008080u, 0x08800000u, 0x00880808u,
};
#endif

// Rudin-Shapiro-32 sign sequence (max |H_32(D)| = 8 vs 32) to prevent DC spikes on one-sided activations.
static const uint32_t hmx_w8a8_fwht32_rs_s8[8] = {
    0xff010101u, 0x01ff0101u, 0xff010101u, 0xff01ffffu,
    0xff010101u, 0x01ff0101u, 0x01ffffffu, 0x01ff0101u,
};

static const uint32_t hmx_w8a8_fwht32_rs_xor[8] = {
    0xff000000u, 0x00ff0000u, 0xff000000u, 0xff00ffffu,
    0xff000000u, 0x00ff0000u, 0x00ffffffu, 0x00ff0000u,
};

// Pre-XOR nibble sign masks and bias constants for Q4_0/Q4_1: (q^m) - c == rs * (q - 8) in 3 ops/byte.
static const uint32_t hmx_w8a8_fwht32_rs_nib_xor[4] = {
    0x0ff00000u, 0xff00f0f0u, 0x0ff00000u, 0x00ff0f0fu,
};
static const uint32_t hmx_w8a8_fwht32_rs_nib_c_lo[4] = {
    0x07080808u, 0x07080808u, 0x07080808u, 0x08070707u,
};
static const uint32_t hmx_w8a8_fwht32_rs_nib_c_hi[4] = {
    0x08070808u, 0x07080707u, 0x08070808u, 0x08070808u,
};

static const uint32_t hmx_w8a8_fwht32_rs_xor_h_even[8] = {
    0x00000000u, 0xffff0000u, 0x00000000u, 0x0000ffffu,
    0x00000000u, 0xffff0000u, 0xffffffffu, 0xffff0000u,
};

static const uint32_t hmx_w8a8_fwht32_rs_xor_h_odd[8] = {
    0xffff0000u, 0x00000000u, 0xffff0000u, 0xffffffffu,
    0xffff0000u, 0x00000000u, 0x0000ffffu, 0x00000000u,
};

static const float __attribute__((aligned(VLEN))) hmx_w8a8_fwht32_rs_f32[32] = {
     1.0f,  1.0f,  1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f,
     1.0f,  1.0f,  1.0f, -1.0f, -1.0f, -1.0f,  1.0f, -1.0f,
     1.0f,  1.0f,  1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f,
    -1.0f, -1.0f, -1.0f,  1.0f,  1.0f,  1.0f, -1.0f,  1.0f,
};

static const uint16_t __attribute__((aligned(VLEN))) hmx_w8a8_fwht32_rs_f16_quarter[64] = {
    0x3400u, 0x3400u, 0x3400u, 0xb400u, 0x3400u, 0x3400u, 0xb400u, 0x3400u,
    0x3400u, 0x3400u, 0x3400u, 0xb400u, 0xb400u, 0xb400u, 0x3400u, 0xb400u,
    0x3400u, 0x3400u, 0x3400u, 0xb400u, 0x3400u, 0x3400u, 0xb400u, 0x3400u,
    0xb400u, 0xb400u, 0xb400u, 0x3400u, 0x3400u, 0x3400u, 0xb400u, 0x3400u,
    0x3400u, 0x3400u, 0x3400u, 0xb400u, 0x3400u, 0x3400u, 0xb400u, 0x3400u,
    0x3400u, 0x3400u, 0x3400u, 0xb400u, 0xb400u, 0xb400u, 0x3400u, 0xb400u,
    0x3400u, 0x3400u, 0x3400u, 0xb400u, 0x3400u, 0x3400u, 0xb400u, 0x3400u,
    0xb400u, 0xb400u, 0xb400u, 0x3400u, 0x3400u, 0x3400u, 0xb400u, 0x3400u,
};

static __attribute__((always_inline)) inline void hmx_w8a8_fwht32_i16_butterfly_pair(HVX_Vector * a, HVX_Vector * b) {
    HVX_Vector x = *a;
    HVX_Vector y = *b;
    *a = Q6_Vh_vadd_VhVh(x, y);
    *b = Q6_Vh_vsub_VhVh(x, y);
}

static __attribute__((always_inline)) inline void hmx_w8a8_fwht32_s12_from_i16(
        HVX_Vector lo,
        HVX_Vector hi,
        HVX_Vector * restrict lo_out,
        HVX_Vector * restrict hi_out) {
    HVX_Vector s1    = Q6_Vh_vadd_VhVh(lo, hi);
    HVX_Vector d1    = Q6_Vh_vsub_VhVh(lo, hi);
    HVX_VectorPair p = Q6_W_vshuff_VVR(d1, s1, 2);
    HVX_Vector s2    = Q6_Vh_vadd_VhVh(Q6_V_lo_W(p), Q6_V_hi_W(p));
    HVX_Vector d2    = Q6_Vh_vsub_VhVh(Q6_V_lo_W(p), Q6_V_hi_W(p));
    HVX_VectorPair q = Q6_W_vshuff_VVR(d2, s2, 2);
    *lo_out          = Q6_V_lo_W(q);
    *hi_out          = Q6_V_hi_W(q);
}

static __attribute__((always_inline)) inline void hmx_w8a8_fwht32_s12_i16(
        HVX_Vector v_w8,
        HVX_Vector v_one_s8,
        HVX_Vector * restrict lo_out,
        HVX_Vector * restrict hi_out) {
    HVX_VectorPair vp = Q6_Wh_vmpy_VbVb(v_w8, v_one_s8);
    hmx_w8a8_fwht32_s12_from_i16(Q6_V_lo_W(vp), Q6_V_hi_W(vp), lo_out, hi_out);
}

static __attribute__((always_inline)) inline void hmx_w8a8_fwht8_i16_inplace(HVX_Vector v[8]) {
    #pragma unroll
    for (int p = 0; p < 8; p += 2) {
        hmx_w8a8_fwht32_i16_butterfly_pair(&v[p], &v[p + 1]);
    }
    #pragma unroll
    for (int p = 0; p < 8; p += 4) {
        hmx_w8a8_fwht32_i16_butterfly_pair(&v[p + 0], &v[p + 2]);
        hmx_w8a8_fwht32_i16_butterfly_pair(&v[p + 1], &v[p + 3]);
    }
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        hmx_w8a8_fwht32_i16_butterfly_pair(&v[p], &v[p + 4]);
    }
}

#if __HVX_ARCH__ >= 79
// Stages 1-2 in exact int8 on pair (a, b): lo_ab=[a.H0,b.H0,a.H2,b.H2], hi_ab=[a.H1,b.H1,a.H3,b.H3].
// Multiplying lo_ab/hi_ab by mb yields lo_W=fwht_lo/hi[a], hi_W=fwht_lo/hi[b] directly.
static __attribute__((always_inline)) inline void hmx_w8a8_fwht32_i8_s12_pair(
        HVX_Vector a,
        HVX_Vector b,
        HVX_Vector * restrict lo_ab,
        HVX_Vector * restrict hi_ab) {
    HVX_VectorPair p = Q6_W_vshuff_VVR(b, a, 1);
    HVX_Vector s1    = Q6_Vb_vadd_VbVb(Q6_V_lo_W(p), Q6_V_hi_W(p));
    HVX_Vector d1    = Q6_Vb_vsub_VbVb(Q6_V_lo_W(p), Q6_V_hi_W(p));
    HVX_VectorPair q = Q6_W_vshuff_VVR(d1, s1, 2);
    HVX_Vector s2    = Q6_Vb_vadd_VbVb(Q6_V_lo_W(q), Q6_V_hi_W(q));
    HVX_Vector d2    = Q6_Vb_vsub_VbVb(Q6_V_lo_W(q), Q6_V_hi_W(q));
    HVX_VectorPair r = Q6_W_vshuff_VVR(d2, s2, 2);
    *lo_ab           = Q6_V_lo_W(r);
    *hi_ab           = Q6_V_hi_W(r);
}

// Stages 1-2 in exact int8 producing lo_ab=[a.lo | b.lo], hi_ab=[a.hi | b.hi] for direct Q6_Wh_vunpack_Vb.
static __attribute__((always_inline)) inline void hmx_w8a8_fwht32_i8_s12_pair_unpack(
        HVX_Vector a,
        HVX_Vector b,
        HVX_Vector * restrict lo_ab,
        HVX_Vector * restrict hi_ab) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(b, a, -1);
    HVX_Vector s1    = Q6_Vb_vadd_VbVb(Q6_V_lo_W(p), Q6_V_hi_W(p));
    HVX_Vector d1    = Q6_Vb_vsub_VbVb(Q6_V_lo_W(p), Q6_V_hi_W(p));
    HVX_VectorPair q = Q6_W_vdeal_VVR(d1, s1, -1);
    HVX_Vector s2    = Q6_Vb_vadd_VbVb(Q6_V_lo_W(q), Q6_V_hi_W(q));
    HVX_Vector d2    = Q6_Vb_vsub_VbVb(Q6_V_lo_W(q), Q6_V_hi_W(q));
    HVX_VectorPair r = Q6_W_vshuff_VVR(d2, s2, -1);
    *lo_ab           = Q6_V_lo_W(r);
    *hi_ab           = Q6_V_hi_W(r);
}

static __attribute__((always_inline)) inline void hmx_w8a8_fwht32_s12_from_i16_div4(
        HVX_Vector lo,
        HVX_Vector hi,
        HVX_Vector * restrict lo_out,
        HVX_Vector * restrict hi_out) {
    HVX_Vector s1    = Q6_Vh_vavg_VhVh_rnd(lo, hi);
    HVX_Vector d1    = Q6_Vh_vnavg_VhVh(lo, hi);
    HVX_VectorPair p = Q6_W_vshuff_VVR(d1, s1, 2);
    HVX_Vector s2    = Q6_Vh_vavg_VhVh_rnd(Q6_V_lo_W(p), Q6_V_hi_W(p));
    HVX_Vector d2    = Q6_Vh_vnavg_VhVh(Q6_V_lo_W(p), Q6_V_hi_W(p));
    HVX_VectorPair q = Q6_W_vshuff_VVR(d2, s2, 2);
    *lo_out          = Q6_V_lo_W(q);
    *hi_out          = Q6_V_hi_W(q);
}

static __attribute__((always_inline)) inline void hmx_w8a8_fwht32_s5_store(
        HVX_Vector lo0, HVX_Vector lo1, HVX_Vector lo2, HVX_Vector lo3,
        HVX_Vector lo4, HVX_Vector lo5, HVX_Vector lo6, HVX_Vector lo7,
        HVX_Vector hi0, HVX_Vector hi1, HVX_Vector hi2, HVX_Vector hi3,
        HVX_Vector hi4, HVX_Vector hi5, HVX_Vector hi6, HVX_Vector hi7,
        HVX_Vector * restrict tile_dst,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w,
        int shift) {
    const HVX_Vector v_one_s8 = Q6_Vb_vsplat_R(1);
    const HVX_Vector v_one_h  = Q6_Vh_vsplat_R(1);
    HVX_Vector L[4]  = { lo0, lo1, lo2, lo3 };
    HVX_Vector R[4]  = { lo4, lo5, lo6, lo7 };
    HVX_Vector HL[4] = { hi0, hi1, hi2, hi3 };
    HVX_Vector HR[4] = { hi4, hi5, hi6, hi7 };
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        HVX_Vector lo_s = Q6_Vh_vadd_VhVh(L[t], R[t]);
        HVX_Vector lo_d = Q6_Vh_vsub_VhVh(L[t], R[t]);
        HVX_Vector hi_s = Q6_Vh_vadd_VhVh(HL[t], HR[t]);
        HVX_Vector hi_d = Q6_Vh_vsub_VhVh(HL[t], HR[t]);
        if (t & 1) {
            lo_s = Q6_Vh_vsub_VhVh(lo_s, v_one_h);
            hi_s = Q6_Vh_vsub_VhVh(hi_s, v_one_h);
            lo_d = Q6_Vh_vsub_VhVh(lo_d, v_one_h);
            hi_d = Q6_Vh_vsub_VhVh(hi_d, v_one_h);
        }
        HVX_Vector v_Ws = Q6_Vb_vasr_VhVhR_rnd_sat(hi_s, lo_s, shift);
        HVX_Vector v_Wd = Q6_Vb_vasr_VhVhR_rnd_sat(hi_d, lo_d, shift);
        tile_dst[t]     = v_Ws;
        tile_dst[t + 4] = v_Wd;
        *v_sum_w = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpyacc_VwVbVb(*v_sum_w, v_Ws, v_one_s8), v_Wd, v_one_s8);
        *v_l1_w  = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpyacc_VwVubVb(*v_l1_w, Q6_Vb_vabs_Vb(v_Ws), v_one_s8), Q6_Vb_vabs_Vb(v_Wd), v_one_s8);
    }
}
#endif

static __attribute__((always_inline)) inline void hmx_w8a8_fwht32_s345_store_ex(
        HVX_Vector lo[8],
        HVX_Vector hi[8],
        HVX_Vector * restrict tile_dst,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w,
        int shift,
        bool neg36) {
    const HVX_Vector v_one_s8 = Q6_Vb_vsplat_R(1);
#if __HVX_ARCH__ >= 79
    // Fuse stage 5 with pack+store so pairs become dead immediately and cut stack spills.
    if (neg36) {
        // Indices 3 and 6 carry inverted Rudin-Shapiro signs; fold negation into stage 3.
        const HVX_Vector v_zero = Q6_V_vzero();
        hmx_w8a8_fwht32_i16_butterfly_pair(&lo[0], &lo[1]);
        hmx_w8a8_fwht32_i16_butterfly_pair(&hi[0], &hi[1]);
        { HVX_Vector x = lo[2], y = lo[3]; lo[2] = Q6_Vh_vsub_VhVh(x, y); lo[3] = Q6_Vh_vadd_VhVh(x, y); }
        { HVX_Vector x = hi[2], y = hi[3]; hi[2] = Q6_Vh_vsub_VhVh(x, y); hi[3] = Q6_Vh_vadd_VhVh(x, y); }
        hmx_w8a8_fwht32_i16_butterfly_pair(&lo[4], &lo[5]);
        hmx_w8a8_fwht32_i16_butterfly_pair(&hi[4], &hi[5]);
        { HVX_Vector x = Q6_Vh_vsub_VhVh(v_zero, lo[6]), y = lo[7]; lo[6] = Q6_Vh_vadd_VhVh(x, y); lo[7] = Q6_Vh_vsub_VhVh(x, y); }
        { HVX_Vector x = Q6_Vh_vsub_VhVh(v_zero, hi[6]), y = hi[7]; hi[6] = Q6_Vh_vadd_VhVh(x, y); hi[7] = Q6_Vh_vsub_VhVh(x, y); }
    } else {
        #pragma unroll
        for (int p = 0; p < 8; p += 2) {
            hmx_w8a8_fwht32_i16_butterfly_pair(&lo[p], &lo[p + 1]);
            hmx_w8a8_fwht32_i16_butterfly_pair(&hi[p], &hi[p + 1]);
        }
    }
    #pragma unroll
    for (int p = 0; p < 8; p += 4) {
        hmx_w8a8_fwht32_i16_butterfly_pair(&lo[p + 0], &lo[p + 2]);
        hmx_w8a8_fwht32_i16_butterfly_pair(&lo[p + 1], &lo[p + 3]);
        hmx_w8a8_fwht32_i16_butterfly_pair(&hi[p + 0], &hi[p + 2]);
        hmx_w8a8_fwht32_i16_butterfly_pair(&hi[p + 1], &hi[p + 3]);
    }
    const HVX_Vector v_one_h = Q6_Vh_vsplat_R(1);
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        HVX_Vector lo_s = Q6_Vh_vadd_VhVh(lo[t], lo[t + 4]);
        HVX_Vector lo_d = Q6_Vh_vsub_VhVh(lo[t], lo[t + 4]);
        HVX_Vector hi_s = Q6_Vh_vadd_VhVh(hi[t], hi[t + 4]);
        HVX_Vector hi_d = Q6_Vh_vsub_VhVh(hi[t], hi[t + 4]);
        // Alternate half-up (even t) and half-down (odd t) ties to avoid systematic rounding bias.
        if (t & 1) {
            lo_s = Q6_Vh_vsub_VhVh(lo_s, v_one_h);
            hi_s = Q6_Vh_vsub_VhVh(hi_s, v_one_h);
            lo_d = Q6_Vh_vsub_VhVh(lo_d, v_one_h);
            hi_d = Q6_Vh_vsub_VhVh(hi_d, v_one_h);
        }
        HVX_Vector v_Ws = Q6_Vb_vasr_VhVhR_rnd_sat(hi_s, lo_s, shift);
        HVX_Vector v_Wd = Q6_Vb_vasr_VhVhR_rnd_sat(hi_d, lo_d, shift);
        tile_dst[t]     = v_Ws;
        tile_dst[t + 4] = v_Wd;
        *v_sum_w = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpyacc_VwVbVb(*v_sum_w, v_Ws, v_one_s8), v_Wd, v_one_s8);
        *v_l1_w  = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpyacc_VwVubVb(*v_l1_w, Q6_Vb_vabs_Vb(v_Ws), v_one_s8), Q6_Vb_vabs_Vb(v_Wd), v_one_s8);
    }
#else
    if (neg36) {
        const HVX_Vector v_zero = Q6_V_vzero();
        lo[3] = Q6_Vh_vsub_VhVh(v_zero, lo[3]);
        hi[3] = Q6_Vh_vsub_VhVh(v_zero, hi[3]);
        lo[6] = Q6_Vh_vsub_VhVh(v_zero, lo[6]);
        hi[6] = Q6_Vh_vsub_VhVh(v_zero, hi[6]);
    }
    hmx_w8a8_fwht8_i16_inplace(lo);
    hmx_w8a8_fwht8_i16_inplace(hi);
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        HVX_Vector v_hi = hi[t];
        HVX_Vector v_lo = lo[t];
        #pragma unroll
        for (int s = 0; s < 8 - shift; ++s) {
            v_hi = Q6_Vh_vadd_VhVh_sat(v_hi, v_hi);
            v_lo = Q6_Vh_vadd_VhVh_sat(v_lo, v_lo);
        }
        HVX_Vector v_W = Q6_Vb_vround_VhVh_sat(v_hi, v_lo);
        tile_dst[t] = v_W;
        *v_sum_w    = Q6_Vw_vrmpyacc_VwVbVb(*v_sum_w, v_W, v_one_s8);
        *v_l1_w     = Q6_Vw_vrmpyacc_VwVubVb(*v_l1_w, Q6_Vb_vabs_Vb(v_W), v_one_s8);
    }
#endif
}

static __attribute__((always_inline)) inline void hmx_w8a8_fwht32_s345_store(
        HVX_Vector lo[8],
        HVX_Vector hi[8],
        HVX_Vector * restrict tile_dst,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w,
        int shift) {
    hmx_w8a8_fwht32_s345_store_ex(lo, hi, tile_dst, v_sum_w, v_l1_w, shift, false);
}

static __attribute__((always_inline)) inline void hmx_w8a8_store_or_fwht32_pair(
        HVX_Vector * restrict tile_dst,
        int pair_idx,
        HVX_Vector v_W0,
        HVX_Vector v_W1,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w,
        HVX_Vector fwht_lo[8],
        HVX_Vector fwht_hi[8],
        bool use_fwht) {
    if (use_fwht) {
        HVX_Vector v_s0 = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_s8[2 * pair_idx + 0]);
        HVX_Vector v_s1 = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_s8[2 * pair_idx + 1]);
        hmx_w8a8_fwht32_s12_i16(v_W0, v_s0, &fwht_lo[2 * pair_idx + 0], &fwht_hi[2 * pair_idx + 0]);
        hmx_w8a8_fwht32_s12_i16(v_W1, v_s1, &fwht_lo[2 * pair_idx + 1], &fwht_hi[2 * pair_idx + 1]);
    } else {
        hmx_w8a8_store_and_accum_pair(tile_dst, pair_idx, v_W0, v_W1, v_sum_w, v_l1_w);
    }
}

static __attribute__((always_inline)) inline void hmx_w8a8_rescale_pair_wb_ex(
        HVX_Vector v_q0,
        HVX_Vector v_q1,
        HVX_Vector v_m_b4,
        HVX_Vector * restrict tile_dst,
        int pair_idx,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w,
        HVX_Vector fwht_lo[8],
        HVX_Vector fwht_hi[8],
        bool use_fwht) {
    if (!use_fwht) {
        hmx_w8a8_rescale_pair_wb(v_q0, v_q1, v_m_b4, tile_dst, pair_idx, v_sum_w, v_l1_w);
        return;
    }
    // Keep 3 fractional bits (Q3 in [-1016, +1016]) through FWHT-32 to avoid double rounding.
    HVX_Vector v_xor0 = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor[2 * pair_idx + 0]);
    HVX_Vector v_xor1 = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor[2 * pair_idx + 1]);
    HVX_Vector v_m0   = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(v_m_b4, v_xor0), v_xor0);
    HVX_Vector v_m1   = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(v_m_b4, v_xor1), v_xor1);
    HVX_Vector v_r8   = Q6_Vh_vsplat_R(8);
    HVX_Vector v_r7   = Q6_Vh_vsplat_R(7);
    HVX_VectorPair vp0 = Q6_Wh_vmpyacc_WhVbVb(Q6_W_vcombine_VV(v_r8, v_r8), v_q0, v_m0);
    HVX_VectorPair vp1 = Q6_Wh_vmpyacc_WhVbVb(Q6_W_vcombine_VV(v_r7, v_r7), v_q1, v_m1);
    hmx_w8a8_fwht32_s12_from_i16(
        Q6_Vh_vasr_VhR(Q6_V_lo_W(vp0), 4), Q6_Vh_vasr_VhR(Q6_V_hi_W(vp0), 4),
        &fwht_lo[2 * pair_idx + 0], &fwht_hi[2 * pair_idx + 0]);
    hmx_w8a8_fwht32_s12_from_i16(
        Q6_Vh_vasr_VhR(Q6_V_lo_W(vp1), 4), Q6_Vh_vasr_VhR(Q6_V_hi_W(vp1), 4),
        &fwht_lo[2 * pair_idx + 1], &fwht_hi[2 * pair_idx + 1]);
}

#if __HVX_ARCH__ >= 79
static inline void hmx_w8a8_rescale_pair_wb_shift(
        HVX_Vector v_q0,
        HVX_Vector v_q1,
        HVX_Vector v_m_b4,
        HVX_Vector * restrict tile_dst,
        int pair_idx,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w,
        int shift) {
    HVX_Vector     v_neg1_h   = Q6_Vh_vsplat_R(-1);
    HVX_VectorPair vp_tie_adj = Q6_W_vcombine_VV(v_neg1_h, v_neg1_h);
    HVX_VectorPair vp_p01     = Q6_Wh_vmpy_VbVb(v_q0, v_m_b4);
    HVX_VectorPair vp_p23     = Q6_Wh_vmpyacc_WhVbVb(vp_tie_adj, v_q1, v_m_b4);
    HVX_Vector     v_W0       = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_V_hi_W(vp_p01), Q6_V_lo_W(vp_p01), shift);
    HVX_Vector     v_W1       = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_V_hi_W(vp_p23), Q6_V_lo_W(vp_p23), shift);
    hmx_w8a8_store_and_accum_pair(tile_dst, pair_idx, v_W0, v_W1, v_sum_w, v_l1_w);
}

static __attribute__((always_inline)) inline void rescale_4bit_lut_fwht32_tile_step(
        const uint8_t * restrict tile_src,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_lut,
        HVX_Vector v_m_b0,
        HVX_Vector v_m_b1,
        int rshift,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_xa    = Q6_V_vsplat_R(0xff000000u);
    const HVX_Vector v_xb    = Q6_V_vsplat_R(0x00ff0000u);
    const HVX_Vector v_ra    = Q6_Vh_vsplat_R(1 << (rshift - 1));
    const HVX_Vector v_rb    = Q6_Vh_vsplat_R((1 << (rshift - 1)) - 1);
    HVX_Vector fwht_lo[8], fwht_hi[8];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        HVX_Vector mb  = (h == 0) ? v_m_b0 : v_m_b1;
        HVX_Vector ma  = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(mb, v_xa), v_xa);
        HVX_Vector mb_ = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(mb, v_xb), v_xb);
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int i = 2 * h + k;
            HVX_Vector vq = hvx_vmem(tile_src + i * 128);
            HVX_Vector q0 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vq, mask_0f), v_lut, 0);
            HVX_Vector q1 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vq, 4),   v_lut, 0);
            HVX_VectorPair p0 = Q6_Wh_vmpy_VbVb(q0, ma);
            HVX_VectorPair p1 = Q6_Wh_vmpy_VbVb(q1, mb_);
            HVX_Vector s20, d20, s21, d21;
            hmx_w8a8_fwht32_s12_from_i16(Q6_V_lo_W(p0), Q6_V_hi_W(p0), &s20, &d20);
            hmx_w8a8_fwht32_s12_from_i16(Q6_V_lo_W(p1), Q6_V_hi_W(p1), &s21, &d21);
            fwht_lo[2 * i + 0] = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(s20, v_ra), rshift);
            fwht_hi[2 * i + 0] = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(d20, v_ra), rshift);
            fwht_lo[2 * i + 1] = (rshift > 1) ? Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(s21, v_rb), rshift) : Q6_Vh_vasr_VhR(s21, 1);
            fwht_hi[2 * i + 1] = (rshift > 1) ? Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(d21, v_rb), rshift) : Q6_Vh_vasr_VhR(d21, 1);
        }
    }
    hmx_w8a8_fwht32_s345_store_ex(fwht_lo, fwht_hi, tile_dst, v_sum_w, v_l1_w, 6, true);
}

// IQ3_S exact int8 FWHT16: all div8 LUT values are odd {+/-1..15}, so Stage-3 vavg/vnavg is exact.
static __attribute__((always_inline)) inline void rescale_iq3_s_fwht32_tile_step(
        const uint8_t * restrict tile_src,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_lut,
        HVX_Vector v_m_b4,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector lo[8], hi[8];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        HVX_Vector vq0 = Q6_V_vxor_VV(hvx_vmem(tile_src + (2 * h + 0) * 128), Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_nib8_xor[2 * h + 0]));
        HVX_Vector vq1 = Q6_V_vxor_VV(hvx_vmem(tile_src + (2 * h + 1) * 128), Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_nib8_xor[2 * h + 1]));
        HVX_Vector q0  = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vq0, mask_0f), v_lut, 0);
        HVX_Vector q1  = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vq0, 4),   v_lut, 0);
        HVX_Vector q2  = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vq1, mask_0f), v_lut, 0);
        HVX_Vector q3  = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vq1, 4),   v_lut, 0);
        HVX_Vector t0  = Q6_Vb_vavg_VbVb(q0, q1);
        HVX_Vector t1  = Q6_Vb_vnavg_VbVb(q0, q1);
        HVX_Vector t2  = Q6_Vb_vavg_VbVb(q2, q3);
        HVX_Vector t3  = Q6_Vb_vnavg_VbVb(q2, q3);
        HVX_Vector f0  = Q6_Vb_vadd_VbVb(t0, t2);
        HVX_Vector f2  = Q6_Vb_vsub_VbVb(t0, t2);
        HVX_Vector f1  = Q6_Vb_vadd_VbVb(t1, t3);
        HVX_Vector f3  = Q6_Vb_vsub_VbVb(t1, t3);
        HVX_Vector h01_lo, h01_hi, h23_lo, h23_hi;
        hmx_w8a8_fwht32_i8_s12_pair(f0, f1, &h01_lo, &h01_hi);
        hmx_w8a8_fwht32_i8_s12_pair(f2, f3, &h23_lo, &h23_hi);
        HVX_VectorPair p01_lo = Q6_Wh_vmpy_VbVb(h01_lo, v_m_b4);
        HVX_VectorPair p01_hi = Q6_Wh_vmpy_VbVb(h01_hi, v_m_b4);
        HVX_VectorPair p23_lo = Q6_Wh_vmpy_VbVb(h23_lo, v_m_b4);
        HVX_VectorPair p23_hi = Q6_Wh_vmpy_VbVb(h23_hi, v_m_b4);
        lo[4 * h + 0] = Q6_V_lo_W(p01_lo); lo[4 * h + 1] = Q6_V_hi_W(p01_lo);
        hi[4 * h + 0] = Q6_V_lo_W(p01_hi); hi[4 * h + 1] = Q6_V_hi_W(p01_hi);
        lo[4 * h + 2] = Q6_V_lo_W(p23_lo); lo[4 * h + 3] = Q6_V_hi_W(p23_lo);
        hi[4 * h + 2] = Q6_V_lo_W(p23_hi); hi[4 * h + 3] = Q6_V_hi_W(p23_hi);
    }
    hmx_w8a8_fwht32_s5_store(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7],
                             hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7],
                             tile_dst, v_sum_w, v_l1_w, 6);
}

// IQ3_XXS exact-before-scale: int8 Stages 1-2 ([-31,+31]->[-124,+124]), then int16 Stages 3-4 /4.
static __attribute__((always_inline)) inline void rescale_iq3_xxs_fwht32_tile_step(
        const uint8_t * restrict tile_src,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_lut,
        HVX_Vector v_m_b4,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector lo[8], hi[8];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        HVX_Vector vq0 = Q6_V_vxor_VV(hvx_vmem(tile_src + (2 * h + 0) * 128), Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_nib8_xor[2 * h + 0]));
        HVX_Vector vq1 = Q6_V_vxor_VV(hvx_vmem(tile_src + (2 * h + 1) * 128), Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_nib8_xor[2 * h + 1]));
        HVX_Vector q0  = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vq0, mask_0f), v_lut, 0);
        HVX_Vector q1  = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vq0, 4),   v_lut, 0);
        HVX_Vector q2  = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vq1, mask_0f), v_lut, 0);
        HVX_Vector q3  = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vq1, 4),   v_lut, 0);
        HVX_Vector h01_lo, h01_hi, h23_lo, h23_hi;
        hmx_w8a8_fwht32_i8_s12_pair(q0, q1, &h01_lo, &h01_hi);
        hmx_w8a8_fwht32_i8_s12_pair(q2, q3, &h23_lo, &h23_hi);
        HVX_VectorPair p01_lo = Q6_Wh_vmpy_VbVb(h01_lo, v_m_b4);
        HVX_VectorPair p01_hi = Q6_Wh_vmpy_VbVb(h01_hi, v_m_b4);
        HVX_VectorPair p23_lo = Q6_Wh_vmpy_VbVb(h23_lo, v_m_b4);
        HVX_VectorPair p23_hi = Q6_Wh_vmpy_VbVb(h23_hi, v_m_b4);
        HVX_Vector s3_l0 = Q6_Vh_vavg_VhVh_rnd(Q6_V_lo_W(p01_lo), Q6_V_hi_W(p01_lo));
        HVX_Vector s3_l1 = Q6_Vh_vnavg_VhVh   (Q6_V_lo_W(p01_lo), Q6_V_hi_W(p01_lo));
        HVX_Vector s3_l2 = Q6_Vh_vavg_VhVh_rnd(Q6_V_lo_W(p23_lo), Q6_V_hi_W(p23_lo));
        HVX_Vector s3_l3 = Q6_Vh_vnavg_VhVh   (Q6_V_lo_W(p23_lo), Q6_V_hi_W(p23_lo));
        HVX_Vector s3_h0 = Q6_Vh_vavg_VhVh_rnd(Q6_V_lo_W(p01_hi), Q6_V_hi_W(p01_hi));
        HVX_Vector s3_h1 = Q6_Vh_vnavg_VhVh   (Q6_V_lo_W(p01_hi), Q6_V_hi_W(p01_hi));
        HVX_Vector s3_h2 = Q6_Vh_vavg_VhVh_rnd(Q6_V_lo_W(p23_hi), Q6_V_hi_W(p23_hi));
        HVX_Vector s3_h3 = Q6_Vh_vnavg_VhVh   (Q6_V_lo_W(p23_hi), Q6_V_hi_W(p23_hi));
        lo[4 * h + 0] = Q6_Vh_vavg_VhVh_rnd(s3_l0, s3_l2);
        lo[4 * h + 2] = Q6_Vh_vnavg_VhVh   (s3_l0, s3_l2);
        lo[4 * h + 1] = Q6_Vh_vavg_VhVh_rnd(s3_l1, s3_l3);
        lo[4 * h + 3] = Q6_Vh_vnavg_VhVh   (s3_l1, s3_l3);
        hi[4 * h + 0] = Q6_Vh_vavg_VhVh_rnd(s3_h0, s3_h2);
        hi[4 * h + 2] = Q6_Vh_vnavg_VhVh   (s3_h0, s3_h2);
        hi[4 * h + 1] = Q6_Vh_vavg_VhVh_rnd(s3_h1, s3_h3);
        hi[4 * h + 3] = Q6_Vh_vnavg_VhVh   (s3_h1, s3_h3);
    }
    hmx_w8a8_fwht32_s5_store(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7],
                             hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7],
                             tile_dst, v_sum_w, v_l1_w, 6);
}

// IQ4_NL zero-spill FWHT32: run Stages 3-4 (/4) before Stages 1-2 (/4) so only two pairs stay live.
static __attribute__((always_inline)) inline void rescale_iq4_nl_fwht32_tile_step(
        const uint8_t * restrict tile_src,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_lut,
        HVX_Vector v_m_b4,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector xa      = Q6_V_vsplat_R(0xff000000u);
    const HVX_Vector xb      = Q6_V_vsplat_R(0x00ff0000u);
    const HVX_Vector ma      = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(v_m_b4, xa), xa);
    const HVX_Vector mb      = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(v_m_b4, xb), xb);
    const HVX_Vector v_zero  = Q6_V_vzero();
    HVX_Vector lo[8], hi[8];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        HVX_Vector vq0 = hvx_vmem(tile_src + (2 * h + 0) * 128);
        HVX_Vector vq1 = hvx_vmem(tile_src + (2 * h + 1) * 128);
        HVX_VectorPair p0 = Q6_Wh_vmpy_VbVb(Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vq0, mask_0f), v_lut, 0), ma);
        HVX_VectorPair p1 = Q6_Wh_vmpy_VbVb(Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vq0, 4),   v_lut, 0), mb);
        HVX_Vector s3_0l = Q6_Vh_vavg_VhVh_rnd(Q6_V_lo_W(p0), Q6_V_lo_W(p1));
        HVX_Vector s3_0h = Q6_Vh_vavg_VhVh_rnd(Q6_V_hi_W(p0), Q6_V_hi_W(p1));
        HVX_Vector d3_0l = Q6_Vh_vnavg_VhVh   (Q6_V_lo_W(p0), Q6_V_lo_W(p1));
        HVX_Vector d3_0h = Q6_Vh_vnavg_VhVh   (Q6_V_hi_W(p0), Q6_V_hi_W(p1));

        HVX_VectorPair p2 = Q6_Wh_vmpy_VbVb(Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vq1, mask_0f), v_lut, 0), ma);
        HVX_VectorPair p3 = Q6_Wh_vmpy_VbVb(Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vq1, 4),   v_lut, 0), mb);
        HVX_Vector s3_1l, s3_1h, d3_1l, d3_1h;
        if (h == 0) {
            s3_1l = Q6_Vh_vnavg_VhVh   (Q6_V_lo_W(p2), Q6_V_lo_W(p3));
            s3_1h = Q6_Vh_vnavg_VhVh   (Q6_V_hi_W(p2), Q6_V_hi_W(p3));
            d3_1l = Q6_Vh_vavg_VhVh_rnd(Q6_V_lo_W(p2), Q6_V_lo_W(p3));
            d3_1h = Q6_Vh_vavg_VhVh_rnd(Q6_V_hi_W(p2), Q6_V_hi_W(p3));
        } else {
            s3_1l = Q6_Vh_vnavg_VhVh(Q6_V_lo_W(p3), Q6_V_lo_W(p2));
            s3_1h = Q6_Vh_vnavg_VhVh(Q6_V_hi_W(p3), Q6_V_hi_W(p2));
            d3_1l = Q6_Vh_vsub_VhVh(v_zero, Q6_Vh_vavg_VhVh_rnd(Q6_V_lo_W(p2), Q6_V_lo_W(p3)));
            d3_1h = Q6_Vh_vsub_VhVh(v_zero, Q6_Vh_vavg_VhVh_rnd(Q6_V_hi_W(p2), Q6_V_hi_W(p3)));
        }
        hmx_w8a8_fwht32_s12_from_i16_div4(Q6_Vh_vavg_VhVh_rnd(s3_0l, s3_1l), Q6_Vh_vavg_VhVh_rnd(s3_0h, s3_1h), &lo[4 * h + 0], &hi[4 * h + 0]);
        hmx_w8a8_fwht32_s12_from_i16_div4(Q6_Vh_vnavg_VhVh   (s3_0l, s3_1l), Q6_Vh_vnavg_VhVh   (s3_0h, s3_1h), &lo[4 * h + 2], &hi[4 * h + 2]);
        hmx_w8a8_fwht32_s12_from_i16_div4(Q6_Vh_vavg_VhVh_rnd(d3_0l, d3_1l), Q6_Vh_vavg_VhVh_rnd(d3_0h, d3_1h), &lo[4 * h + 1], &hi[4 * h + 1]);
        hmx_w8a8_fwht32_s12_from_i16_div4(Q6_Vh_vnavg_VhVh   (d3_0l, d3_1l), Q6_Vh_vnavg_VhVh   (d3_0h, d3_1h), &lo[4 * h + 3], &hi[4 * h + 3]);
    }
    hmx_w8a8_fwht32_s5_store(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7],
                             hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7],
                             tile_dst, v_sum_w, v_l1_w, 6);
}
#endif

static __attribute__((always_inline)) inline void hmx_w8a8_rescale_4bit_lut_step_ex(
        HVX_Vector vq,
        HVX_Vector v_lut,
        HVX_Vector v_m_b4,
        HVX_Vector * restrict tile_dst,
        int pair_idx,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w,
        HVX_Vector fwht_lo[8],
        HVX_Vector fwht_hi[8],
        bool use_fwht) {
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector v_lo          = Q6_V_vand_VV(vq, mask_0f);
    HVX_Vector v_hi          = Q6_Vub_vlsr_VubR(vq, 4);
    HVX_Vector v_q0          = Q6_Vb_vlut32_VbVbI(v_lo, v_lut, 0);
    HVX_Vector v_q1          = Q6_Vb_vlut32_VbVbI(v_hi, v_lut, 0);
    hmx_w8a8_rescale_pair_wb_ex(v_q0, v_q1, v_m_b4, tile_dst, pair_idx, v_sum_w, v_l1_w, fwht_lo, fwht_hi, use_fwht);
}

#define DEFINE_RESCALE_WEIGHT_SUPERBLOCK_BOTH_ENTRIES(NAME)                                               \
static __attribute__((noinline)) void rescale_##NAME##_weight_superblock_2k(                              \
        const uint8_t * restrict src_base,                                                                \
        uint8_t * restrict dst_wt,                                                                        \
        float * restrict dst_scales,                                                                      \
        HVX_Vector * restrict bias_out,                                                                   \
        uint32_t tiles_per_group,                                                                         \
        size_t dst_tile_stride) {                                                                         \
    (void) tiles_per_group;                                                                               \
    rescale_##NAME##_weight_superblock_impl(                                                              \
        src_base, dst_wt, dst_scales, bias_out, HTP_MM_HMX_W8A8_KGROUP_TILES, dst_tile_stride, false);    \
}                                                                                                         \
static __attribute__((noinline)) void rescale_##NAME##_weight_superblock_tail(                            \
        const uint8_t * restrict src_base,                                                                \
        uint8_t * restrict dst_wt,                                                                        \
        float * restrict dst_scales,                                                                      \
        HVX_Vector * restrict bias_out,                                                                   \
        uint32_t tiles_per_group,                                                                         \
        size_t dst_tile_stride) {                                                                         \
    rescale_##NAME##_weight_superblock_impl(                                                              \
        src_base, dst_wt, dst_scales, bias_out, tiles_per_group, dst_tile_stride, false);                 \
}                                                                                                         \
static __attribute__((noinline)) void rescale_##NAME##_fwht32_weight_superblock_2k(                       \
        const uint8_t * restrict src_base,                                                                \
        uint8_t * restrict dst_wt,                                                                        \
        float * restrict dst_scales,                                                                      \
        HVX_Vector * restrict bias_out,                                                                   \
        uint32_t tiles_per_group,                                                                         \
        size_t dst_tile_stride) {                                                                         \
    (void) tiles_per_group;                                                                               \
    rescale_##NAME##_weight_superblock_impl(                                                              \
        src_base, dst_wt, dst_scales, bias_out, HTP_MM_HMX_W8A8_KGROUP_TILES, dst_tile_stride, true);     \
}                                                                                                         \
static __attribute__((noinline)) void rescale_##NAME##_fwht32_weight_superblock_tail(                     \
        const uint8_t * restrict src_base,                                                                \
        uint8_t * restrict dst_wt,                                                                        \
        float * restrict dst_scales,                                                                      \
        HVX_Vector * restrict bias_out,                                                                   \
        uint32_t tiles_per_group,                                                                         \
        size_t dst_tile_stride) {                                                                         \
    rescale_##NAME##_weight_superblock_impl(                                                              \
        src_base, dst_wt, dst_scales, bias_out, tiles_per_group, dst_tile_stride, true);                  \
}

#define DEFINE_RESCALE_WEIGHT_SUBBLOCK_BOTH_ENTRIES(NAME)                                                 \
static __attribute__((noinline)) void rescale_##NAME##_weight_subblock_range(                             \
        const uint8_t * restrict src_base,                                                                \
        uint8_t * restrict dst_wt,                                                                        \
        size_t dst_tile_stride,                                                                           \
        uint32_t tiles_per_group,                                                                         \
        uint32_t kt_lo,                                                                                   \
        uint32_t kt_hi,                                                                                   \
        HVX_Vector * restrict max_sf_out,                                                                 \
        HVX_Vector * restrict sum_w_out,                                                                  \
        HVX_Vector * restrict l1_w_out) {                                                                 \
    rescale_##NAME##_weight_subblock_range_impl(                                                          \
        src_base, dst_wt, dst_tile_stride, tiles_per_group, kt_lo, kt_hi,                                 \
        max_sf_out, sum_w_out, l1_w_out, false);                                                          \
}                                                                                                         \
static __attribute__((noinline)) void rescale_##NAME##_fwht32_weight_subblock_range(                      \
        const uint8_t * restrict src_base,                                                                \
        uint8_t * restrict dst_wt,                                                                        \
        size_t dst_tile_stride,                                                                           \
        uint32_t tiles_per_group,                                                                         \
        uint32_t kt_lo,                                                                                   \
        uint32_t kt_hi,                                                                                   \
        HVX_Vector * restrict max_sf_out,                                                                 \
        HVX_Vector * restrict sum_w_out,                                                                  \
        HVX_Vector * restrict l1_w_out) {                                                                 \
    rescale_##NAME##_weight_subblock_range_impl(                                                          \
        src_base, dst_wt, dst_tile_stride, tiles_per_group, kt_lo, kt_hi,                                 \
        max_sf_out, sum_w_out, l1_w_out, true);                                                           \
}

#define DEFINE_RESCALE_WEIGHT_SUPERBLOCK_ENTRY(NAME)                                                      \
static __attribute__((noinline)) void rescale_##NAME##_weight_superblock_2k(                              \
        const uint8_t * restrict src_base,                                                                \
        uint8_t * restrict dst_wt,                                                                        \
        float * restrict dst_scales,                                                                      \
        HVX_Vector * restrict bias_out,                                                                   \
        uint32_t tiles_per_group,                                                                         \
        size_t dst_tile_stride) {                                                                         \
    (void) tiles_per_group;                                                                               \
    rescale_##NAME##_weight_superblock_impl(                                                              \
        src_base, dst_wt, dst_scales, bias_out, HTP_MM_HMX_W8A8_KGROUP_TILES, dst_tile_stride);           \
}                                                                                                         \
static __attribute__((noinline)) void rescale_##NAME##_weight_superblock_tail(                            \
        const uint8_t * restrict src_base,                                                                \
        uint8_t * restrict dst_wt,                                                                        \
        float * restrict dst_scales,                                                                      \
        HVX_Vector * restrict bias_out,                                                                   \
        uint32_t tiles_per_group,                                                                         \
        size_t dst_tile_stride) {                                                                         \
    rescale_##NAME##_weight_superblock_impl(                                                              \
        src_base, dst_wt, dst_scales, bias_out, tiles_per_group, dst_tile_stride);                        \
}

static inline HVX_Vector hmx_w8a8_scan_max_f16_scales(
        const uint8_t * restrict src_base,
        size_t tile_stride,
        size_t scale_offset,
        uint32_t tiles_per_group) {

    assert(tiles_per_group >= 2 && (tiles_per_group & 1) == 0);

    const HVX_Vector v_abs_mask = Q6_Vh_vsplat_R(0x7fff);
    HVX_Vector v_max0 = Q6_V_vzero();
    HVX_Vector v_max1 = Q6_V_vzero();
    const uint8_t * sc_ptr = src_base + scale_offset;
    for (uint32_t kt = 0; kt < tiles_per_group; kt += 2) {
        HVX_Vector v_sc0 = Q6_V_vand_VV(hvx_vmem(sc_ptr), v_abs_mask);
        HVX_Vector v_sc1 = Q6_V_vand_VV(hvx_vmem(sc_ptr + tile_stride), v_abs_mask);
        v_max0 = Q6_Vhf_vmax_VhfVhf(v_max0, v_sc0);
        v_max1 = Q6_Vhf_vmax_VhfVhf(v_max1, v_sc1);
        sc_ptr += 2 * tile_stride;
    }
    return Q6_Vhf_vmax_VhfVhf(v_max0, v_max1);
}

static inline void rescale_q4_0_tile_step(
        const uint8_t * restrict tile_src,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_m_b4,
        HVX_Vector mask_f0,
        HVX_Vector sign_88,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector vq_s = Q6_V_vxor_VV(hvx_vmem(tile_src + i * 128), sign_88);
        HVX_Vector v_lo = Q6_V_vand_VV(Q6_Vh_vasl_VhR(vq_s, 4), mask_f0);
        HVX_Vector v_hi = Q6_V_vand_VV(vq_s, mask_f0);
        hmx_w8a8_rescale_pair_wb(v_lo, v_hi, v_m_b4, tile_dst, i, v_sum_w, v_l1_w);
    }
}

// Rescale one (ct, g) superblock of Q4_0 tiles into int8 weight.b tiles,
// compute sum_w and exact l1_w per output channel, and write the Bias Register bank(s) and D_w_eff.
static __attribute__((always_inline)) inline void rescale_q4_0_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride) {

    assert(tiles_per_group >= 2 && (tiles_per_group & 1) == 0);

    const size_t     tile_stride     = htp_tensor_get_tile_padded_size(HTP_TYPE_Q4_0);
    const size_t     dst_stride_vecs = dst_tile_stride / sizeof(HVX_Vector);
    const HVX_Vector mask_f0         = Q6_Vb_vsplat_R(0xF0);
    const HVX_Vector sign_88         = Q6_Vb_vsplat_R(0x88);

    HVX_Vector v_max_sc = hmx_w8a8_scan_max_f16_scales(src_base, tile_stride, 512, tiles_per_group);

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();

    const uint8_t * tile_src = src_base;
    HVX_Vector    * tile_dst = (HVX_Vector *) dst_wt;
    HVX_Vector      v_max_sf;
#if __HVX_ARCH__ >= 81
    HVX_Vector v_inv127_sf, v_inv127_hf;
    if (hmx_w8a8_inv127_from_max_f16_ex(v_max_sc, &v_max_sf, &v_inv127_sf, &v_inv127_hf)) {
        HVX_Vector v_m_b4 = hmx_w8a8_m_b4_from_f16_vhf(hvx_vmem(tile_src + 512), v_inv127_hf);
        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t kt = 0; kt + 1 < tiles_per_group; ++kt) {
            HVX_Vector v_m_next = hmx_w8a8_m_b4_from_f16_vhf(hvx_vmem(tile_src + tile_stride + 512), v_inv127_hf);
            rescale_q4_0_tile_step(tile_src, tile_dst, v_m_b4, mask_f0, sign_88, &v_sum_w, &v_l1_w);
            v_m_b4    = v_m_next;
            tile_src += tile_stride;
            tile_dst += dst_stride_vecs;
        }
        rescale_q4_0_tile_step(tile_src, tile_dst, v_m_b4, mask_f0, sign_88, &v_sum_w, &v_l1_w);
    } else {
        HVX_Vector v_m_b4 = hmx_w8a8_m_b4_from_f16_sf(hvx_vmem(tile_src + 512), v_inv127_sf);
        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t kt = 0; kt + 1 < tiles_per_group; ++kt) {
            HVX_Vector v_m_next = hmx_w8a8_m_b4_from_f16_sf(hvx_vmem(tile_src + tile_stride + 512), v_inv127_sf);
            rescale_q4_0_tile_step(tile_src, tile_dst, v_m_b4, mask_f0, sign_88, &v_sum_w, &v_l1_w);
            v_m_b4    = v_m_next;
            tile_src += tile_stride;
            tile_dst += dst_stride_vecs;
        }
        rescale_q4_0_tile_step(tile_src, tile_dst, v_m_b4, mask_f0, sign_88, &v_sum_w, &v_l1_w);
    }
#else
    HVX_Vector v_inv127_qf;
    hmx_w8a8_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);
    HVX_Vector v_m_b4 = hmx_w8a8_m_b4_from_f16(hvx_vmem(tile_src + 512), v_inv127_qf);

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = 0; kt + 1 < tiles_per_group; ++kt) {
        HVX_Vector v_m_next = hmx_w8a8_m_b4_from_f16(hvx_vmem(tile_src + tile_stride + 512), v_inv127_qf);
        rescale_q4_0_tile_step(tile_src, tile_dst, v_m_b4, mask_f0, sign_88, &v_sum_w, &v_l1_w);
        v_m_b4    = v_m_next;
        tile_src += tile_stride;
        tile_dst += dst_stride_vecs;
    }
    rescale_q4_0_tile_step(tile_src, tile_dst, v_m_b4, mask_f0, sign_88, &v_sum_w, &v_l1_w);
#endif

    hmx_w8a8_emit_scales_and_bias(v_max_sf, 8.0f / 127.0f, v_sum_w, v_l1_w, dst_scales, bias_out);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_ENTRY(q4_0)

static __attribute__((noinline)) void rescale_q4_0_weight_subblock_range(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        size_t dst_tile_stride,
        uint32_t tiles_per_group,
        uint32_t kt_lo,
        uint32_t kt_hi,
        HVX_Vector * restrict max_sf_out,
        HVX_Vector * restrict sum_w_out,
        HVX_Vector * restrict l1_w_out) {

    assert(kt_lo < kt_hi && kt_hi <= tiles_per_group);

    const size_t     tile_stride     = htp_tensor_get_tile_padded_size(HTP_TYPE_Q4_0);
    const size_t     dst_stride_vecs = dst_tile_stride / sizeof(HVX_Vector);
    const HVX_Vector mask_f0         = Q6_Vb_vsplat_R(0xF0);
    const HVX_Vector sign_88         = Q6_Vb_vsplat_R(0x88);

    HVX_Vector v_max_sc = hmx_w8a8_scan_max_f16_scales(src_base, tile_stride, 512, tiles_per_group);

    HVX_Vector v_max_sf, v_inv127_qf;
    hmx_w8a8_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();

    const uint8_t * tile_src = src_base + (size_t) kt_lo * tile_stride;
    HVX_Vector    * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt_lo * dst_tile_stride);
    HVX_Vector      v_m_b4   = hmx_w8a8_m_b4_from_f16(hvx_vmem(tile_src + 512), v_inv127_qf);

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = kt_lo; kt + 1u < kt_hi; ++kt) {
        HVX_Vector v_m_next = hmx_w8a8_m_b4_from_f16(hvx_vmem(tile_src + tile_stride + 512), v_inv127_qf);
        rescale_q4_0_tile_step(tile_src, tile_dst, v_m_b4, mask_f0, sign_88, &v_sum_w, &v_l1_w);
        v_m_b4    = v_m_next;
        tile_src += tile_stride;
        tile_dst += dst_stride_vecs;
    }
    rescale_q4_0_tile_step(tile_src, tile_dst, v_m_b4, mask_f0, sign_88, &v_sum_w, &v_l1_w);

    *max_sf_out = v_max_sf;
    *sum_w_out  = v_sum_w;
    *l1_w_out   = v_l1_w;
}

static inline HVX_VectorPair hvx_fwht_i8_stage_pair(HVX_Vector v0, HVX_Vector v1, int32_t b) {
    HVX_VectorPair p = Q6_W_vshuff_VVR(v1, v0, b);
    HVX_Vector s = Q6_Vb_vadd_VbVb(Q6_V_lo_W(p), Q6_V_hi_W(p));
    HVX_Vector d = Q6_Vb_vsub_VbVb(Q6_V_lo_W(p), Q6_V_hi_W(p));
    return Q6_W_vshuff_VVR(d, s, b);
}

static inline HVX_VectorPair hvx_fwht_i8_stage_pair_sat(HVX_Vector v0, HVX_Vector v1, int32_t b) {
    HVX_VectorPair p = Q6_W_vshuff_VVR(v1, v0, b);
    HVX_Vector s     = Q6_Vb_vadd_VbVb_sat(Q6_V_lo_W(p), Q6_V_hi_W(p));
    HVX_Vector d     = Q6_Vb_vsub_VbVb_sat(Q6_V_lo_W(p), Q6_V_hi_W(p));
    return Q6_W_vshuff_VVR(d, s, b);
}

static inline void hvx_fwht32_i8_butterfly_pair(HVX_Vector * a, HVX_Vector * b) {
    HVX_Vector x = *a;
    HVX_Vector y = *b;
    *a = Q6_Vb_vadd_VbVb(x, y);
    *b = Q6_Vb_vsub_VbVb(x, y);
}

static __attribute__((always_inline)) inline void hvx_fwht32_nibbles_s14_i8(
        const uint8_t * restrict tile_src,
        HVX_Vector mask_0f,
        HVX_Vector v[8]) {
    // Stages 1-4 on sign-flipped nibbles rs * (q - 8) in [-8, +8] fit in int8 (sat at stage 4).
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i     = 2 * h + j;
            HVX_Vector vq   = Q6_V_vxor_VV(hvx_vmem(tile_src + i * 128), Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_nib_xor[i]));
            HVX_Vector v_lo = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq, mask_0f), Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_nib_c_lo[i]));
            HVX_Vector v_hi = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq, 4),   Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_nib_c_hi[i]));

            HVX_VectorPair p = hvx_fwht_i8_stage_pair(v_lo, v_hi, 1);
            p = hvx_fwht_i8_stage_pair(Q6_V_lo_W(p), Q6_V_hi_W(p), 2);
            HVX_Vector x = Q6_V_lo_W(p);
            HVX_Vector y = Q6_V_hi_W(p);
            v[2 * i + 0] = Q6_Vb_vadd_VbVb(x, y);
            v[2 * i + 1] = Q6_Vb_vsub_VbVb(x, y);
        }
        const int t = 4 * h;
        HVX_Vector a0 = v[t + 0], b0 = v[t + 2];
        v[t + 0] = Q6_Vb_vadd_VbVb_sat(a0, b0);
        v[t + 2] = Q6_Vb_vsub_VbVb_sat(a0, b0);
        HVX_Vector a1 = v[t + 1], b1 = v[t + 3];
        v[t + 1] = Q6_Vb_vadd_VbVb_sat(a1, b1);
        v[t + 3] = Q6_Vb_vsub_VbVb_sat(a1, b1);
    }
}

static inline void rescale_q4_0_tile_step_fwht32(
        const uint8_t * restrict tile_src,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_m_b4,
        HVX_Vector mask_0f,
        HVX_Vector v_i8,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {

    // Stages 1-4 on sign-flipped Q4_0 nibbles [-8, +8] fit in int8 ([-128, +127] with sat at stage 4).
    HVX_Vector v[8];

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector vq   = hvx_vmem(tile_src + i * 128);
        HVX_Vector v_lo = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq, mask_0f), v_i8);
        HVX_Vector v_hi = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq, 4), v_i8);
        HVX_Vector v_m0 = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor[2 * i + 0]);
        HVX_Vector v_m1 = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor[2 * i + 1]);
        v_lo            = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(v_lo, v_m0), v_m0);
        v_hi            = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(v_hi, v_m1), v_m1);

        HVX_VectorPair p = hvx_fwht_i8_stage_pair(v_lo, v_hi, 1);
        p = hvx_fwht_i8_stage_pair(Q6_V_lo_W(p), Q6_V_hi_W(p), 2);
        v[2 * i + 0] = Q6_V_lo_W(p);
        v[2 * i + 1] = Q6_V_hi_W(p);
    }

    #pragma unroll
    for (int t = 0; t < 8; t += 2) {
        hvx_fwht32_i8_butterfly_pair(&v[t], &v[t + 1]);
    }
    #pragma unroll
    for (int t = 0; t < 8; t += 4) {
        HVX_Vector a0 = v[t + 0], b0 = v[t + 2];
        v[t + 0] = Q6_Vb_vadd_VbVb_sat(a0, b0);
        v[t + 2] = Q6_Vb_vsub_VbVb_sat(a0, b0);
        HVX_Vector a1 = v[t + 1], b1 = v[t + 3];
        v[t + 1] = Q6_Vb_vadd_VbVb_sat(a1, b1);
        v[t + 3] = Q6_Vb_vsub_VbVb_sat(a1, b1);
    }

    // Multiply by int8 scale first ([-16256, +16256]), then run stage 5 in exact int16 ([-32512, +32512]).
    const HVX_Vector v_ones_s8 = Q6_Vb_vsplat_R(1);
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        HVX_VectorPair vp_a = Q6_Wh_vmpy_VbVb(v[t], v_m_b4);
        HVX_VectorPair vp_b = Q6_Wh_vmpy_VbVb(v[t + 4], v_m_b4);
        HVX_Vector lo_s = Q6_Vh_vadd_VhVh(Q6_V_lo_W(vp_a), Q6_V_lo_W(vp_b));
        HVX_Vector hi_s = Q6_Vh_vadd_VhVh(Q6_V_hi_W(vp_a), Q6_V_hi_W(vp_b));
        HVX_Vector lo_d = Q6_Vh_vsub_VhVh(Q6_V_lo_W(vp_a), Q6_V_lo_W(vp_b));
        HVX_Vector hi_d = Q6_Vh_vsub_VhVh(Q6_V_hi_W(vp_a), Q6_V_hi_W(vp_b));
#if __HVX_ARCH__ >= 79
        HVX_Vector v_Ws = Q6_Vb_vasr_VhVhR_rnd_sat(hi_s, lo_s, 6);
        HVX_Vector v_Wd = Q6_Vb_vasr_VhVhR_rnd_sat(hi_d, lo_d, 6);
#else
        HVX_Vector hi_s2 = Q6_Vh_vadd_VhVh_sat(hi_s, hi_s);
        HVX_Vector lo_s2 = Q6_Vh_vadd_VhVh_sat(lo_s, lo_s);
        HVX_Vector hi_d2 = Q6_Vh_vadd_VhVh_sat(hi_d, hi_d);
        HVX_Vector lo_d2 = Q6_Vh_vadd_VhVh_sat(lo_d, lo_d);
        HVX_Vector v_Ws  = Q6_Vb_vround_VhVh_sat(Q6_Vh_vadd_VhVh_sat(hi_s2, hi_s2), Q6_Vh_vadd_VhVh_sat(lo_s2, lo_s2));
        HVX_Vector v_Wd  = Q6_Vb_vround_VhVh_sat(Q6_Vh_vadd_VhVh_sat(hi_d2, hi_d2), Q6_Vh_vadd_VhVh_sat(lo_d2, lo_d2));
#endif
        tile_dst[t]     = v_Ws;
        tile_dst[t + 4] = v_Wd;
        *v_sum_w = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpyacc_VwVbVb(*v_sum_w, v_Ws, v_ones_s8), v_Wd, v_ones_s8);
        *v_l1_w  = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpyacc_VwVubVb(*v_l1_w, Q6_Vb_vabs_Vb(v_Ws), v_ones_s8), Q6_Vb_vabs_Vb(v_Wd), v_ones_s8);
    }
}

static __attribute__((always_inline)) inline void rescale_q4_0_fwht32_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride) {

    assert(tiles_per_group >= 2 && (tiles_per_group & 1) == 0);

    const size_t     tile_stride     = htp_tensor_get_tile_padded_size(HTP_TYPE_Q4_0);
    const size_t     dst_stride_vecs = dst_tile_stride / sizeof(HVX_Vector);
    const HVX_Vector mask_0f         = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_i8            = Q6_Vb_vsplat_R(8);

    HVX_Vector v_max_sc = hmx_w8a8_scan_max_f16_scales(src_base, tile_stride, 512, tiles_per_group);

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();

    const uint8_t * tile_src = src_base;
    HVX_Vector    * tile_dst = (HVX_Vector *) dst_wt;
    HVX_Vector      v_max_sf;
#if __HVX_ARCH__ >= 81
    HVX_Vector v_inv127_sf, v_inv127_hf;
    if (hmx_w8a8_inv127_from_max_f16_ex(v_max_sc, &v_max_sf, &v_inv127_sf, &v_inv127_hf)) {
        HVX_Vector v_m_b4 = hmx_w8a8_m_b4_from_f16_vhf(hvx_vmem(tile_src + 512), v_inv127_hf);
        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t kt = 0; kt + 1 < tiles_per_group; ++kt) {
            HVX_Vector v_m_next = hmx_w8a8_m_b4_from_f16_vhf(hvx_vmem(tile_src + tile_stride + 512), v_inv127_hf);
            rescale_q4_0_tile_step_fwht32(tile_src, tile_dst, v_m_b4, mask_0f, v_i8, &v_sum_w, &v_l1_w);
            v_m_b4    = v_m_next;
            tile_src += tile_stride;
            tile_dst += dst_stride_vecs;
        }
        rescale_q4_0_tile_step_fwht32(tile_src, tile_dst, v_m_b4, mask_0f, v_i8, &v_sum_w, &v_l1_w);
    } else {
        HVX_Vector v_m_b4 = hmx_w8a8_m_b4_from_f16_sf(hvx_vmem(tile_src + 512), v_inv127_sf);
        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t kt = 0; kt + 1 < tiles_per_group; ++kt) {
            HVX_Vector v_m_next = hmx_w8a8_m_b4_from_f16_sf(hvx_vmem(tile_src + tile_stride + 512), v_inv127_sf);
            rescale_q4_0_tile_step_fwht32(tile_src, tile_dst, v_m_b4, mask_0f, v_i8, &v_sum_w, &v_l1_w);
            v_m_b4    = v_m_next;
            tile_src += tile_stride;
            tile_dst += dst_stride_vecs;
        }
        rescale_q4_0_tile_step_fwht32(tile_src, tile_dst, v_m_b4, mask_0f, v_i8, &v_sum_w, &v_l1_w);
    }
#else
    HVX_Vector v_inv127_qf;
    hmx_w8a8_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);
    HVX_Vector v_m_b4 = hmx_w8a8_m_b4_from_f16(hvx_vmem(tile_src + 512), v_inv127_qf);

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = 0; kt + 1 < tiles_per_group; ++kt) {
        HVX_Vector v_m_next = hmx_w8a8_m_b4_from_f16(hvx_vmem(tile_src + tile_stride + 512), v_inv127_qf);
        rescale_q4_0_tile_step_fwht32(tile_src, tile_dst, v_m_b4, mask_0f, v_i8, &v_sum_w, &v_l1_w);
        v_m_b4    = v_m_next;
        tile_src += tile_stride;
        tile_dst += dst_stride_vecs;
    }
    rescale_q4_0_tile_step_fwht32(tile_src, tile_dst, v_m_b4, mask_0f, v_i8, &v_sum_w, &v_l1_w);
#endif

    // Unnormalized H_32 satisfies H_32 * H_32^T = 32 * I; q_rot * m >> 6 gives scale (64/32) / 127 = 2/127.
    hmx_w8a8_emit_scales_and_bias(v_max_sf, 2.0f / 127.0f, v_sum_w, v_l1_w, dst_scales, bias_out);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_ENTRY(q4_0_fwht32)

static __attribute__((noinline)) void rescale_q4_0_fwht32_weight_subblock_range(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        size_t dst_tile_stride,
        uint32_t tiles_per_group,
        uint32_t kt_lo,
        uint32_t kt_hi,
        HVX_Vector * restrict max_sf_out,
        HVX_Vector * restrict sum_w_out,
        HVX_Vector * restrict l1_w_out) {

    assert(kt_lo < kt_hi && kt_hi <= tiles_per_group);

    const size_t     tile_stride     = htp_tensor_get_tile_padded_size(HTP_TYPE_Q4_0);
    const size_t     dst_stride_vecs = dst_tile_stride / sizeof(HVX_Vector);
    const HVX_Vector mask_0f         = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_i8            = Q6_Vb_vsplat_R(8);

    HVX_Vector v_max_sc = hmx_w8a8_scan_max_f16_scales(src_base, tile_stride, 512, tiles_per_group);

    HVX_Vector v_max_sf, v_inv127_qf;
    hmx_w8a8_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();

    const uint8_t * tile_src = src_base + (size_t) kt_lo * tile_stride;
    HVX_Vector    * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt_lo * dst_tile_stride);
    HVX_Vector      v_m_b4   = hmx_w8a8_m_b4_from_f16(hvx_vmem(tile_src + 512), v_inv127_qf);

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = kt_lo; kt + 1u < kt_hi; ++kt) {
        HVX_Vector v_m_next = hmx_w8a8_m_b4_from_f16(hvx_vmem(tile_src + tile_stride + 512), v_inv127_qf);
        rescale_q4_0_tile_step_fwht32(tile_src, tile_dst, v_m_b4, mask_0f, v_i8, &v_sum_w, &v_l1_w);
        v_m_b4    = v_m_next;
        tile_src += tile_stride;
        tile_dst += dst_stride_vecs;
    }
    rescale_q4_0_tile_step_fwht32(tile_src, tile_dst, v_m_b4, mask_0f, v_i8, &v_sum_w, &v_l1_w);

    *max_sf_out = v_max_sf;
    *sum_w_out  = v_sum_w;
    *l1_w_out   = v_l1_w;
}

static __attribute__((noinline)) void rescale_q8_0_tile_step_fwht32(
        const uint8_t * restrict tile_src,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_m_b4,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {

    HVX_Vector fwht_lo[8], fwht_hi[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector vq0 = hvx_vmem(tile_src + (2 * i + 0) * 128);
        HVX_Vector vq1 = hvx_vmem(tile_src + (2 * i + 1) * 128);
        hmx_w8a8_rescale_pair_wb_ex(vq0, vq1, v_m_b4, tile_dst, i, v_sum_w, v_l1_w, fwht_lo, fwht_hi, true);
    }
    hmx_w8a8_fwht32_s345_store(fwht_lo, fwht_hi, tile_dst, v_sum_w, v_l1_w, 6);
}

static __attribute__((always_inline)) inline void rescale_q8_0_tile_step(
        const uint8_t * restrict tile_src,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_m_b4,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w,
        bool use_fwht) {

    if (!use_fwht) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            HVX_Vector vq0 = hvx_vmem(tile_src + (2 * i + 0) * 128);
            HVX_Vector vq1 = hvx_vmem(tile_src + (2 * i + 1) * 128);
            hmx_w8a8_rescale_pair_wb(vq0, vq1, v_m_b4, tile_dst, i, v_sum_w, v_l1_w);
        }
        return;
    }

#if __HVX_ARCH__ >= 79
    // Fuse stage 3+4 per half with neg36 folded into pairs (2,3) and (6,7), and >> 4 via Q15 vmpy(2048).
    const HVX_Vector v_xa  = Q6_V_vsplat_R(0xff000000u);
    const HVX_Vector v_xb  = Q6_V_vsplat_R(0x00ff0000u);
    const HVX_Vector v_ma  = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(v_m_b4, v_xa), v_xa);
    const HVX_Vector v_mb  = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(v_m_b4, v_xb), v_xb);
    const HVX_Vector v_q15 = Q6_Vh_vsplat_R(2048);

    HVX_Vector lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3;
    {
        HVX_VectorPair vp0 = Q6_Wh_vmpy_VbVb(hvx_vmem(tile_src + 0 * 128), v_ma);
        HVX_VectorPair vp1 = Q6_Wh_vmpy_VbVb(hvx_vmem(tile_src + 1 * 128), v_mb);
        hmx_w8a8_fwht32_s12_from_i16(Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_lo_W(vp0), v_q15), Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_hi_W(vp0), v_q15), &lo0, &hi0);
        hmx_w8a8_fwht32_s12_from_i16(Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_lo_W(vp1), v_q15), Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_hi_W(vp1), v_q15), &lo1, &hi1);
        hmx_w8a8_fwht32_i16_butterfly_pair(&lo0, &lo1);
        hmx_w8a8_fwht32_i16_butterfly_pair(&hi0, &hi1);
        HVX_VectorPair vp2 = Q6_Wh_vmpy_VbVb(hvx_vmem(tile_src + 2 * 128), v_ma);
        HVX_VectorPair vp3 = Q6_Wh_vmpy_VbVb(hvx_vmem(tile_src + 3 * 128), v_mb);
        hmx_w8a8_fwht32_s12_from_i16(Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_lo_W(vp2), v_q15), Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_hi_W(vp2), v_q15), &lo2, &hi2);
        hmx_w8a8_fwht32_s12_from_i16(Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_lo_W(vp3), v_q15), Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_hi_W(vp3), v_q15), &lo3, &hi3);
        { HVX_Vector x = lo2, y = lo3; lo2 = Q6_Vh_vsub_VhVh(x, y); lo3 = Q6_Vh_vadd_VhVh(x, y); }
        { HVX_Vector x = hi2, y = hi3; hi2 = Q6_Vh_vsub_VhVh(x, y); hi3 = Q6_Vh_vadd_VhVh(x, y); }
        hmx_w8a8_fwht32_i16_butterfly_pair(&lo0, &lo2);
        hmx_w8a8_fwht32_i16_butterfly_pair(&lo1, &lo3);
        hmx_w8a8_fwht32_i16_butterfly_pair(&hi0, &hi2);
        hmx_w8a8_fwht32_i16_butterfly_pair(&hi1, &hi3);
    }
    HVX_Vector lo4, lo5, lo6, lo7, hi4, hi5, hi6, hi7;
    {
        HVX_VectorPair vp4 = Q6_Wh_vmpy_VbVb(hvx_vmem(tile_src + 4 * 128), v_ma);
        HVX_VectorPair vp5 = Q6_Wh_vmpy_VbVb(hvx_vmem(tile_src + 5 * 128), v_mb);
        hmx_w8a8_fwht32_s12_from_i16(Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_lo_W(vp4), v_q15), Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_hi_W(vp4), v_q15), &lo4, &hi4);
        hmx_w8a8_fwht32_s12_from_i16(Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_lo_W(vp5), v_q15), Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_hi_W(vp5), v_q15), &lo5, &hi5);
        hmx_w8a8_fwht32_i16_butterfly_pair(&lo4, &lo5);
        hmx_w8a8_fwht32_i16_butterfly_pair(&hi4, &hi5);
        HVX_VectorPair vp6 = Q6_Wh_vmpy_VbVb(hvx_vmem(tile_src + 6 * 128), v_ma);
        HVX_VectorPair vp7 = Q6_Wh_vmpy_VbVb(hvx_vmem(tile_src + 7 * 128), v_mb);
        hmx_w8a8_fwht32_s12_from_i16(Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_lo_W(vp6), v_q15), Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_hi_W(vp6), v_q15), &lo6, &hi6);
        hmx_w8a8_fwht32_s12_from_i16(Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_lo_W(vp7), v_q15), Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_hi_W(vp7), v_q15), &lo7, &hi7);
        const HVX_Vector v_z = Q6_V_vzero();
        { HVX_Vector x = Q6_Vh_vsub_VhVh(v_z, lo6), y = lo7; lo6 = Q6_Vh_vadd_VhVh(x, y); lo7 = Q6_Vh_vsub_VhVh(x, y); }
        { HVX_Vector x = Q6_Vh_vsub_VhVh(v_z, hi6), y = hi7; hi6 = Q6_Vh_vadd_VhVh(x, y); hi7 = Q6_Vh_vsub_VhVh(x, y); }
        hmx_w8a8_fwht32_i16_butterfly_pair(&lo4, &lo6);
        hmx_w8a8_fwht32_i16_butterfly_pair(&lo5, &lo7);
        hmx_w8a8_fwht32_i16_butterfly_pair(&hi4, &hi6);
        hmx_w8a8_fwht32_i16_butterfly_pair(&hi5, &hi7);
    }
    hmx_w8a8_fwht32_s5_store(lo0, lo1, lo2, lo3, lo4, lo5, lo6, lo7, hi0, hi1, hi2, hi3, hi4, hi5, hi6, hi7, tile_dst, v_sum_w, v_l1_w, 6);
#else
    // Deduplicate Rudin-Shapiro sign masks: idx 0,2,4 share ma, idx 6=-ma, idx 1,5,7 share mb, idx 3=-mb.
    const HVX_Vector v_xa = Q6_V_vsplat_R(0xff000000u);
    const HVX_Vector v_xb = Q6_V_vsplat_R(0x00ff0000u);
    const HVX_Vector v_z  = Q6_V_vzero();
    const HVX_Vector v_ma = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(v_m_b4, v_xa), v_xa);
    const HVX_Vector v_mb = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(v_m_b4, v_xb), v_xb);
    const HVX_Vector v_r8 = Q6_Vh_vsplat_R(8);
    const HVX_Vector v_r7 = Q6_Vh_vsplat_R(7);

    HVX_Vector fwht_lo[8], fwht_hi[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector     vq0 = hvx_vmem(tile_src + (2 * i + 0) * 128);
        HVX_Vector     vq1 = hvx_vmem(tile_src + (2 * i + 1) * 128);
        HVX_Vector     m0  = (i == 3) ? Q6_Vb_vsub_VbVb(v_z, v_ma) : v_ma;
        HVX_Vector     m1  = (i == 1) ? Q6_Vb_vsub_VbVb(v_z, v_mb) : v_mb;
        HVX_VectorPair vp0 = Q6_Wh_vmpyacc_WhVbVb(Q6_W_vcombine_VV(v_r8, v_r8), vq0, m0);
        HVX_VectorPair vp1 = Q6_Wh_vmpyacc_WhVbVb(Q6_W_vcombine_VV(v_r7, v_r7), vq1, m1);
        hmx_w8a8_fwht32_s12_from_i16(
            Q6_Vh_vasr_VhR(Q6_V_lo_W(vp0), 4), Q6_Vh_vasr_VhR(Q6_V_hi_W(vp0), 4),
            &fwht_lo[2 * i + 0], &fwht_hi[2 * i + 0]);
        hmx_w8a8_fwht32_s12_from_i16(
            Q6_Vh_vasr_VhR(Q6_V_lo_W(vp1), 4), Q6_Vh_vasr_VhR(Q6_V_hi_W(vp1), 4),
            &fwht_lo[2 * i + 1], &fwht_hi[2 * i + 1]);
    }
    hmx_w8a8_fwht32_s345_store(fwht_lo, fwht_hi, tile_dst, v_sum_w, v_l1_w, 6);
#endif
}

static __attribute__((always_inline)) inline void rescale_q8_0_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride,
        bool use_fwht) {

    assert(tiles_per_group >= 2 && (tiles_per_group & 1) == 0);

    const size_t tile_stride     = htp_tensor_get_tile_padded_size(HTP_TYPE_Q8_0);
    const size_t dst_stride_vecs = dst_tile_stride / sizeof(HVX_Vector);
    HVX_Vector   v_max_sc        = hmx_w8a8_scan_max_f16_scales(src_base, tile_stride, 1024, tiles_per_group);

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();

    const uint8_t * tile_src = src_base;
    HVX_Vector    * tile_dst = (HVX_Vector *) dst_wt;
    HVX_Vector      v_max_sf;
#if __HVX_ARCH__ >= 81
    HVX_Vector v_inv127_sf, v_inv127_hf;
    if (hmx_w8a8_inv127_from_max_f16_ex(v_max_sc, &v_max_sf, &v_inv127_sf, &v_inv127_hf)) {
        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
            HVX_Vector v_m_b4 = hmx_w8a8_m_b4_from_f16_vhf(hvx_vmem(tile_src + 1024), v_inv127_hf);
            rescale_q8_0_tile_step(tile_src, tile_dst, v_m_b4, &v_sum_w, &v_l1_w, use_fwht);
            tile_src += tile_stride;
            tile_dst += dst_stride_vecs;
        }
    } else {
        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
            HVX_Vector v_m_b4 = hmx_w8a8_m_b4_from_f16_sf(hvx_vmem(tile_src + 1024), v_inv127_sf);
            rescale_q8_0_tile_step(tile_src, tile_dst, v_m_b4, &v_sum_w, &v_l1_w, use_fwht);
            tile_src += tile_stride;
            tile_dst += dst_stride_vecs;
        }
    }
#else
    HVX_Vector v_inv127_qf;
    hmx_w8a8_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);
    HVX_Vector v_m_b4 = hmx_w8a8_m_b4_from_f16(hvx_vmem(tile_src + 1024), v_inv127_qf);

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = 0; kt + 1 < tiles_per_group; ++kt) {
        HVX_Vector v_m_next = hmx_w8a8_m_b4_from_f16(hvx_vmem(tile_src + tile_stride + 1024), v_inv127_qf);
        rescale_q8_0_tile_step(tile_src, tile_dst, v_m_b4, &v_sum_w, &v_l1_w, use_fwht);
        v_m_b4    = v_m_next;
        tile_src += tile_stride;
        tile_dst += dst_stride_vecs;
    }
    rescale_q8_0_tile_step(tile_src, tile_dst, v_m_b4, &v_sum_w, &v_l1_w, use_fwht);
#endif

    hmx_w8a8_emit_scales_and_bias(v_max_sf, use_fwht ? (32.0f / 127.0f) : (128.0f / 127.0f), v_sum_w, v_l1_w, dst_scales, bias_out);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_BOTH_ENTRIES(q8_0)

static __attribute__((always_inline)) inline void rescale_q8_0_weight_subblock_range_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        size_t dst_tile_stride,
        uint32_t tiles_per_group,
        uint32_t kt_lo,
        uint32_t kt_hi,
        HVX_Vector * restrict max_sf_out,
        HVX_Vector * restrict sum_w_out,
        HVX_Vector * restrict l1_w_out,
        bool use_fwht) {

    assert(kt_lo < kt_hi && kt_hi <= tiles_per_group);

    const size_t tile_stride     = htp_tensor_get_tile_padded_size(HTP_TYPE_Q8_0);
    const size_t dst_stride_vecs = dst_tile_stride / sizeof(HVX_Vector);
    HVX_Vector   v_max_sc        = hmx_w8a8_scan_max_f16_scales(src_base, tile_stride, 1024, tiles_per_group);

    HVX_Vector v_max_sf, v_inv127_qf;
    hmx_w8a8_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();

    const uint8_t * tile_src = src_base + (size_t) kt_lo * tile_stride;
    HVX_Vector    * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt_lo * dst_tile_stride);
    if (use_fwht) {
        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t kt = kt_lo; kt < kt_hi; ++kt) {
            HVX_Vector v_m_b4 = hmx_w8a8_m_b4_from_f16(hvx_vmem(tile_src + 1024), v_inv127_qf);
            rescale_q8_0_tile_step_fwht32(tile_src, tile_dst, v_m_b4, &v_sum_w, &v_l1_w);
            tile_src += tile_stride;
            tile_dst += dst_stride_vecs;
        }
    } else {
        HVX_Vector v_m_b4 = hmx_w8a8_m_b4_from_f16(hvx_vmem(tile_src + 1024), v_inv127_qf);

        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t kt = kt_lo; kt + 1u < kt_hi; ++kt) {
            HVX_Vector v_m_next = hmx_w8a8_m_b4_from_f16(hvx_vmem(tile_src + tile_stride + 1024), v_inv127_qf);
            rescale_q8_0_tile_step(tile_src, tile_dst, v_m_b4, &v_sum_w, &v_l1_w, false);
            v_m_b4    = v_m_next;
            tile_src += tile_stride;
            tile_dst += dst_stride_vecs;
        }
        rescale_q8_0_tile_step(tile_src, tile_dst, v_m_b4, &v_sum_w, &v_l1_w, false);
    }

    *max_sf_out = v_max_sf;
    *sum_w_out  = v_sum_w;
    *l1_w_out   = v_l1_w;
}
DEFINE_RESCALE_WEIGHT_SUBBLOCK_BOTH_ENTRIES(q8_0)

static __attribute__((noinline)) void rescale_4bit_lut_tile_step_fwht32(
        const uint8_t * restrict tile_src,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_lut,
        HVX_Vector v_m_b4,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {

    HVX_Vector fwht_lo[8], fwht_hi[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        hmx_w8a8_rescale_4bit_lut_step_ex(hvx_vmem(tile_src + i * 128), v_lut, v_m_b4, tile_dst, i, v_sum_w, v_l1_w, fwht_lo, fwht_hi, true);
    }
    hmx_w8a8_fwht32_s345_store(fwht_lo, fwht_hi, tile_dst, v_sum_w, v_l1_w, 6);
}

static __attribute__((always_inline)) inline void rescale_4bit_lut_tile_step(
        const uint8_t * restrict tile_src,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_lut,
        HVX_Vector v_m_b4,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w,
        bool use_fwht) {

    HVX_Vector fwht_lo[8], fwht_hi[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        hmx_w8a8_rescale_4bit_lut_step_ex(hvx_vmem(tile_src + i * 128), v_lut, v_m_b4, tile_dst, i, v_sum_w, v_l1_w, fwht_lo, fwht_hi, use_fwht);
    }
    if (use_fwht) {
        hmx_w8a8_fwht32_s345_store(fwht_lo, fwht_hi, tile_dst, v_sum_w, v_l1_w, 6);
    }
}

static inline HVX_Vector hmx_w8a8_mxfp4_e8m0_to_f32(HVX_Vector v_raw) {
    HVX_Vector v_e_h     = Q6_V_lo_W(Q6_Wuh_vunpack_Vub(v_raw));
    HVX_Vector v_e_w     = Q6_V_lo_W(Q6_Wuw_vunpack_Vuh(v_e_h));
    HVX_VectorPred q_nan = Q6_Q_vcmp_eq_VwVw(v_e_w, Q6_V_vsplat_R(0xff));
    return Q6_V_vmux_QVV(q_nan, Q6_V_vzero(), Q6_Vw_vasl_VwR(v_e_w, 23));
}

static __attribute__((always_inline)) inline void rescale_mxfp4_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride,
        bool use_fwht) {

    assert(tiles_per_group >= 2 && (tiles_per_group & 1) == 0);

    const size_t     tile_stride = htp_tensor_get_tile_padded_size(HTP_TYPE_MXFP4);
#if __HVX_ARCH__ >= 79
    const HVX_Vector v_lut       = *(const HVX_Vector *) (use_fwht ? kvalues_mxfp4_x1_lut : kvalues_mxfp4_x8_lut);
#else
    const HVX_Vector v_lut       = *(const HVX_Vector *) kvalues_mxfp4_x8_lut;
#endif
    HVX_Vector       v_max0      = Q6_V_vzero();
    HVX_Vector       v_max1      = Q6_V_vzero();
    const uint8_t  * sc_ptr      = src_base + 512;
    for (uint32_t kt = 0; kt < tiles_per_group; kt += 2) {
        v_max0  = Q6_Vsf_vmax_VsfVsf(v_max0, hmx_w8a8_mxfp4_e8m0_to_f32(hvx_vmem(sc_ptr)));
        v_max1  = Q6_Vsf_vmax_VsfVsf(v_max1, hmx_w8a8_mxfp4_e8m0_to_f32(hvx_vmem(sc_ptr + tile_stride)));
        sc_ptr += 2 * tile_stride;
    }
    HVX_Vector v_max_sf = Q6_Vsf_vmax_VsfVsf(v_max0, v_max1);

    HVX_Vector v_inv127_qf = hmx_w8a8_inv127_from_max_f32(v_max_sf);
    HVX_Vector v_sum_w     = Q6_V_vzero();
    HVX_Vector v_l1_w      = Q6_V_vzero();

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
        const uint8_t * tile_src = src_base + (size_t) kt * tile_stride;
        HVX_Vector    * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt * dst_tile_stride);
        HVX_Vector      v_sc_qf  = hvx_vec_f32_to_qf32(hmx_w8a8_mxfp4_e8m0_to_f32(hvx_vmem(tile_src + 512)));
        HVX_Vector      v_m_b4   = hmx_w8a8_m_b4_from_sc_qf(v_sc_qf, v_inv127_qf);
#if __HVX_ARCH__ >= 79
        if (use_fwht) {
            rescale_4bit_lut_fwht32_tile_step(tile_src, tile_dst, v_lut, v_m_b4, v_m_b4, 1, &v_sum_w, &v_l1_w);
            continue;
        }
#endif
        rescale_4bit_lut_tile_step(tile_src, tile_dst, v_lut, v_m_b4, &v_sum_w, &v_l1_w, use_fwht);
    }

    hmx_w8a8_emit_scales_and_bias(v_max_sf, use_fwht ? (2.0f / 127.0f) : (8.0f / 127.0f), v_sum_w, v_l1_w, dst_scales, bias_out);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_BOTH_ENTRIES(mxfp4)

static __attribute__((always_inline)) inline void rescale_q5_0_tile_step(
        const uint8_t * restrict tile_src,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_m_b4,
        HVX_Vector mask_78,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w,
        bool use_fwht) {

    HVX_Vector v_plane = hvx_vmem(tile_src + 512);
    HVX_Vector fwht_lo[8], fwht_hi[8];
#if __HVX_ARCH__ >= 79
    (void) mask_78;
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    if (!use_fwht) {
        // Direct (q5 - 16) in [-16, +15] with vasr(..., 4) avoids << 3 and >> 1 shifts.
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            HVX_Vector vq   = hvx_vmem(tile_src + i * 128);
            HVX_Vector v_lo = hvx_q5_0_or_neg(Q6_V_vand_VV(vq, mask_0f), v_plane, 2 * i + 0);
            HVX_Vector v_hi = hvx_q5_0_or_neg(Q6_Vub_vlsr_VubR(vq, 4),   v_plane, 2 * i + 1);
            hmx_w8a8_rescale_pair_wb_shift(v_lo, v_hi, v_m_b4, tile_dst, i, v_sum_w, v_l1_w, 4);
        }
        return;
    }
    const HVX_Vector v_xa = Q6_V_vsplat_R(0xff000000u);
    const HVX_Vector v_xb = Q6_V_vsplat_R(0x00ff0000u);
    const HVX_Vector v_r1 = Q6_Vh_vsplat_R(1);
    HVX_Vector v_ma = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(v_m_b4, v_xa), v_xa);
    HVX_Vector v_mb = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(v_m_b4, v_xb), v_xb);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector vq   = hvx_vmem(tile_src + i * 128);
        HVX_Vector v_lo = hvx_q5_0_or_neg(Q6_V_vand_VV(vq, mask_0f), v_plane, 2 * i + 0);
        HVX_Vector v_hi = hvx_q5_0_or_neg(Q6_Vub_vlsr_VubR(vq, 4),   v_plane, 2 * i + 1);
        HVX_VectorPair p0 = Q6_Wh_vmpy_VbVb(v_lo, v_ma);
        HVX_VectorPair p1 = Q6_Wh_vmpy_VbVb(v_hi, v_mb);
        HVX_Vector s20, d20, s21, d21;
        hmx_w8a8_fwht32_s12_from_i16(Q6_V_lo_W(p0), Q6_V_hi_W(p0), &s20, &d20);
        hmx_w8a8_fwht32_s12_from_i16(Q6_V_lo_W(p1), Q6_V_hi_W(p1), &s21, &d21);
        fwht_lo[2 * i + 0] = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(s20, v_r1), 1);
        fwht_hi[2 * i + 0] = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(d20, v_r1), 1);
        fwht_lo[2 * i + 1] = Q6_Vh_vasr_VhR(s21, 1);
        fwht_hi[2 * i + 1] = Q6_Vh_vasr_VhR(d21, 1);
    }
    hmx_w8a8_fwht32_s345_store_ex(fwht_lo, fwht_hi, tile_dst, v_sum_w, v_l1_w, 6, true);
#else
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector vq   = hvx_vmem(tile_src + i * 128);
        HVX_Vector v_lo = Q6_V_vand_VV(Q6_Vh_vasl_VhR(vq, 3), mask_78);
        HVX_Vector v_hi = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vq, 1), mask_78);
        v_lo            = Q6_V_vandor_VQR(v_lo, Q6_Q_vand_VR(v_plane, 0x01010101u << (2 * i)),     0x80808080);
        v_hi            = Q6_V_vandor_VQR(v_hi, Q6_Q_vand_VR(v_plane, 0x01010101u << (2 * i + 1)), 0x80808080);
        hmx_w8a8_rescale_pair_wb_ex(v_lo, v_hi, v_m_b4, tile_dst, i, v_sum_w, v_l1_w, fwht_lo, fwht_hi, use_fwht);
    }
    if (use_fwht) {
        hmx_w8a8_fwht32_s345_store(fwht_lo, fwht_hi, tile_dst, v_sum_w, v_l1_w, 6);
    }
#endif
}

static __attribute__((always_inline)) inline void rescale_q5_0_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride,
        bool use_fwht) {

    assert(tiles_per_group >= 2 && (tiles_per_group & 1) == 0);

    const size_t     tile_stride     = htp_tensor_get_tile_padded_size(HTP_TYPE_Q5_0);
    const size_t     dst_stride_vecs = dst_tile_stride / sizeof(HVX_Vector);
    const HVX_Vector mask_78         = Q6_Vb_vsplat_R(0x78);
    HVX_Vector       v_max_sc        = hmx_w8a8_scan_max_f16_scales(src_base, tile_stride, 640, tiles_per_group);

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();

    const uint8_t * tile_src = src_base;
    HVX_Vector    * tile_dst = (HVX_Vector *) dst_wt;
    HVX_Vector      v_max_sf;
#if __HVX_ARCH__ >= 81
    HVX_Vector v_inv127_sf, v_inv127_hf;
    if (hmx_w8a8_inv127_from_max_f16_ex(v_max_sc, &v_max_sf, &v_inv127_sf, &v_inv127_hf)) {
        HVX_Vector v_m_b4 = hmx_w8a8_m_b4_from_f16_vhf(hvx_vmem(tile_src + 640), v_inv127_hf);
        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t kt = 0; kt + 1 < tiles_per_group; ++kt) {
            HVX_Vector v_m_next = hmx_w8a8_m_b4_from_f16_vhf(hvx_vmem(tile_src + tile_stride + 640), v_inv127_hf);
            rescale_q5_0_tile_step(tile_src, tile_dst, v_m_b4, mask_78, &v_sum_w, &v_l1_w, use_fwht);
            v_m_b4    = v_m_next;
            tile_src += tile_stride;
            tile_dst += dst_stride_vecs;
        }
        rescale_q5_0_tile_step(tile_src, tile_dst, v_m_b4, mask_78, &v_sum_w, &v_l1_w, use_fwht);
    } else {
        HVX_Vector v_m_b4 = hmx_w8a8_m_b4_from_f16_sf(hvx_vmem(tile_src + 640), v_inv127_sf);
        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t kt = 0; kt + 1 < tiles_per_group; ++kt) {
            HVX_Vector v_m_next = hmx_w8a8_m_b4_from_f16_sf(hvx_vmem(tile_src + tile_stride + 640), v_inv127_sf);
            rescale_q5_0_tile_step(tile_src, tile_dst, v_m_b4, mask_78, &v_sum_w, &v_l1_w, use_fwht);
            v_m_b4    = v_m_next;
            tile_src += tile_stride;
            tile_dst += dst_stride_vecs;
        }
        rescale_q5_0_tile_step(tile_src, tile_dst, v_m_b4, mask_78, &v_sum_w, &v_l1_w, use_fwht);
    }
#else
    HVX_Vector v_inv127_qf;
    hmx_w8a8_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);
    HVX_Vector v_m_b4 = hmx_w8a8_m_b4_from_f16(hvx_vmem(tile_src + 640), v_inv127_qf);

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = 0; kt + 1 < tiles_per_group; ++kt) {
        HVX_Vector v_m_next = hmx_w8a8_m_b4_from_f16(hvx_vmem(tile_src + tile_stride + 640), v_inv127_qf);
        rescale_q5_0_tile_step(tile_src, tile_dst, v_m_b4, mask_78, &v_sum_w, &v_l1_w, use_fwht);
        v_m_b4    = v_m_next;
        tile_src += tile_stride;
        tile_dst += dst_stride_vecs;
    }
    rescale_q5_0_tile_step(tile_src, tile_dst, v_m_b4, mask_78, &v_sum_w, &v_l1_w, use_fwht);
#endif

    hmx_w8a8_emit_scales_and_bias(v_max_sf, use_fwht ? (4.0f / 127.0f) : (16.0f / 127.0f), v_sum_w, v_l1_w, dst_scales, bias_out);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_BOTH_ENTRIES(q5_0)

static __attribute__((always_inline)) inline void rescale_4bit_lut_superblock_common_ex(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride,
        size_t tile_stride,
        const uint8_t * restrict lut_bytes,
        const uint8_t * restrict fwht_lut_bytes,
        int fwht_rshift,
        float scale_no_fwht,
        float scale_fwht,
        bool use_fwht) {

    assert(tiles_per_group >= 2 && (tiles_per_group & 1) == 0);

    const size_t     dst_stride_vecs = dst_tile_stride / sizeof(HVX_Vector);
#if __HVX_ARCH__ >= 79
    const int        fwht_mode       = use_fwht ? ((fwht_lut_bytes == NULL) ? 3 : fwht_rshift) : 0;
    const HVX_Vector v_lut           = *(const HVX_Vector *) ((use_fwht && fwht_lut_bytes != NULL) ? fwht_lut_bytes : lut_bytes);
#else
    (void) fwht_lut_bytes;
    (void) fwht_rshift;
    const HVX_Vector v_lut           = *(const HVX_Vector *) lut_bytes;
#endif
    HVX_Vector       v_max_sc        = hmx_w8a8_scan_max_f16_scales(src_base, tile_stride, 512, tiles_per_group);

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();

    const uint8_t * tile_src = src_base;
    HVX_Vector    * tile_dst = (HVX_Vector *) dst_wt;
    HVX_Vector      v_max_sf;
#if __HVX_ARCH__ >= 81
    HVX_Vector v_inv127_sf, v_inv127_hf;
    if (hmx_w8a8_inv127_from_max_f16_ex(v_max_sc, &v_max_sf, &v_inv127_sf, &v_inv127_hf)) {
        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
            HVX_Vector v_m_b4 = hmx_w8a8_m_b4_from_f16_vhf(hvx_vmem(tile_src + 512), v_inv127_hf);
            if (fwht_mode == 1) {
                rescale_iq3_s_fwht32_tile_step(tile_src, tile_dst, v_lut, v_m_b4, &v_sum_w, &v_l1_w);
            } else if (fwht_mode == 2) {
                rescale_iq3_xxs_fwht32_tile_step(tile_src, tile_dst, v_lut, v_m_b4, &v_sum_w, &v_l1_w);
            } else if (fwht_mode == 3) {
                rescale_iq4_nl_fwht32_tile_step(tile_src, tile_dst, v_lut, v_m_b4, &v_sum_w, &v_l1_w);
            } else {
                rescale_4bit_lut_tile_step(tile_src, tile_dst, v_lut, v_m_b4, &v_sum_w, &v_l1_w, use_fwht);
            }
            tile_src += tile_stride;
            tile_dst += dst_stride_vecs;
        }
    } else {
        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
            HVX_Vector v_m_b4 = hmx_w8a8_m_b4_from_f16_sf(hvx_vmem(tile_src + 512), v_inv127_sf);
            if (fwht_mode == 1) {
                rescale_iq3_s_fwht32_tile_step(tile_src, tile_dst, v_lut, v_m_b4, &v_sum_w, &v_l1_w);
            } else if (fwht_mode == 2) {
                rescale_iq3_xxs_fwht32_tile_step(tile_src, tile_dst, v_lut, v_m_b4, &v_sum_w, &v_l1_w);
            } else if (fwht_mode == 3) {
                rescale_iq4_nl_fwht32_tile_step(tile_src, tile_dst, v_lut, v_m_b4, &v_sum_w, &v_l1_w);
            } else {
                rescale_4bit_lut_tile_step(tile_src, tile_dst, v_lut, v_m_b4, &v_sum_w, &v_l1_w, use_fwht);
            }
            tile_src += tile_stride;
            tile_dst += dst_stride_vecs;
        }
    }
#else
    HVX_Vector v_inv127_qf;
    hmx_w8a8_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);
    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
        HVX_Vector v_m_b4 = hmx_w8a8_m_b4_from_f16(hvx_vmem(tile_src + 512), v_inv127_qf);
#if __HVX_ARCH__ >= 79
        if (fwht_mode == 1) {
            rescale_iq3_s_fwht32_tile_step(tile_src, tile_dst, v_lut, v_m_b4, &v_sum_w, &v_l1_w);
        } else if (fwht_mode == 2) {
            rescale_iq3_xxs_fwht32_tile_step(tile_src, tile_dst, v_lut, v_m_b4, &v_sum_w, &v_l1_w);
        } else if (fwht_mode == 3) {
            rescale_iq4_nl_fwht32_tile_step(tile_src, tile_dst, v_lut, v_m_b4, &v_sum_w, &v_l1_w);
        } else {
            rescale_4bit_lut_tile_step(tile_src, tile_dst, v_lut, v_m_b4, &v_sum_w, &v_l1_w, use_fwht);
        }
#else
        rescale_4bit_lut_tile_step(tile_src, tile_dst, v_lut, v_m_b4, &v_sum_w, &v_l1_w, use_fwht);
#endif
        tile_src += tile_stride;
        tile_dst += dst_stride_vecs;
    }
#endif

    hmx_w8a8_emit_scales_and_bias(v_max_sf, use_fwht ? scale_fwht : scale_no_fwht, v_sum_w, v_l1_w, dst_scales, bias_out);
}

static __attribute__((always_inline)) inline void rescale_iq4_nl_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride,
        bool use_fwht) {
    rescale_4bit_lut_superblock_common_ex(
        src_base, dst_wt, dst_scales, bias_out, tiles_per_group, dst_tile_stride,
        htp_tensor_get_tile_padded_size(HTP_TYPE_IQ4_NL), kvalues_iq4nl_lut, NULL, 1,
        128.0f / 127.0f, 32.0f / 127.0f, use_fwht);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_BOTH_ENTRIES(iq4_nl)

static __attribute__((always_inline)) inline void rescale_iq3_xxs_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride,
        bool use_fwht) {
    rescale_4bit_lut_superblock_common_ex(
        src_base, dst_wt, dst_scales, bias_out, tiles_per_group, dst_tile_stride,
        htp_tensor_get_tile_padded_size(HTP_TYPE_IQ3_XXS), kvalues_iq3xxs_w8a8_lut,
#if __HVX_ARCH__ >= 79
        kvalues_iq3xxs_div4_lut, 2,
#else
        NULL, 2,
#endif
        64.0f / 127.0f, 16.0f / 127.0f, use_fwht);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_BOTH_ENTRIES(iq3_xxs)

static __attribute__((always_inline)) inline void rescale_iq3_s_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride,
        bool use_fwht) {
    rescale_4bit_lut_superblock_common_ex(
        src_base, dst_wt, dst_scales, bias_out, tiles_per_group, dst_tile_stride,
        htp_tensor_get_tile_padded_size(HTP_TYPE_IQ3_S), kvalues_iq3s_w8a8_lut,
#if __HVX_ARCH__ >= 79
        kvalues_iq3s_div8_lut, 1,
#else
        NULL, 1,
#endif
        16.0f / 127.0f, 4.0f / 127.0f, use_fwht);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_BOTH_ENTRIES(iq3_s)

static __attribute__((always_inline)) inline void rescale_iq4_nl_weight_subblock_range_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        size_t dst_tile_stride,
        uint32_t tiles_per_group,
        uint32_t kt_lo,
        uint32_t kt_hi,
        HVX_Vector * restrict max_sf_out,
        HVX_Vector * restrict sum_w_out,
        HVX_Vector * restrict l1_w_out,
        bool use_fwht) {

    assert(kt_lo < kt_hi && kt_hi <= tiles_per_group);

    const size_t     tile_stride     = htp_tensor_get_tile_padded_size(HTP_TYPE_IQ4_NL);
    const size_t     dst_stride_vecs = dst_tile_stride / sizeof(HVX_Vector);
    const HVX_Vector v_lut           = *(const HVX_Vector *) kvalues_iq4nl_lut;
    HVX_Vector       v_max_sc        = hmx_w8a8_scan_max_f16_scales(src_base, tile_stride, 512, tiles_per_group);

    HVX_Vector v_max_sf, v_inv127_qf;
    hmx_w8a8_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();

    const uint8_t * tile_src = src_base + (size_t) kt_lo * tile_stride;
    HVX_Vector    * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt_lo * dst_tile_stride);

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = kt_lo; kt < kt_hi; ++kt) {
        HVX_Vector v_m_b4 = hmx_w8a8_m_b4_from_f16(hvx_vmem(tile_src + 512), v_inv127_qf);
        if (use_fwht) {
            rescale_4bit_lut_tile_step_fwht32(tile_src, tile_dst, v_lut, v_m_b4, &v_sum_w, &v_l1_w);
        } else {
            rescale_4bit_lut_tile_step(tile_src, tile_dst, v_lut, v_m_b4, &v_sum_w, &v_l1_w, false);
        }
        tile_src += tile_stride;
        tile_dst += dst_stride_vecs;
    }

    *max_sf_out = v_max_sf;
    *sum_w_out  = v_sum_w;
    *l1_w_out   = v_l1_w;
}
DEFINE_RESCALE_WEIGHT_SUBBLOCK_BOTH_ENTRIES(iq4_nl)

#if __HVX_ARCH__ >= 79
static __attribute__((always_inline)) inline void hmx_w8a8_fwht32_i8_half4_step(
        HVX_Vector q0,
        HVX_Vector q1,
        HVX_Vector q2,
        HVX_Vector q3,
        int h,
        HVX_Vector v_m_b4,
        HVX_Vector lo[8],
        HVX_Vector hi[8]) {
    const HVX_Vector x0 = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor[4 * h + 0]);
    const HVX_Vector x1 = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor[4 * h + 1]);
    const HVX_Vector x2 = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor[4 * h + 2]);
    const HVX_Vector x3 = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor[4 * h + 3]);
    q0 = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(q0, x0), x0);
    q1 = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(q1, x1), x1);
    q2 = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(q2, x2), x2);
    q3 = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(q3, x3), x3);

    const HVX_Vector t0 = Q6_Vb_vadd_VbVb(q0, q1);
    const HVX_Vector t1 = Q6_Vb_vsub_VbVb(q0, q1);
    const HVX_Vector t2 = Q6_Vb_vadd_VbVb(q2, q3);
    const HVX_Vector t3 = Q6_Vb_vsub_VbVb(q2, q3);
    const HVX_Vector f0 = Q6_Vb_vadd_VbVb(t0, t2);
    const HVX_Vector f1 = Q6_Vb_vadd_VbVb(t1, t3);
    const HVX_Vector f2 = Q6_Vb_vsub_VbVb(t0, t2);
    const HVX_Vector f3 = Q6_Vb_vsub_VbVb(t1, t3);

    HVX_Vector h01_lo, h01_hi, h23_lo, h23_hi;
    hmx_w8a8_fwht32_i8_s12_pair(f0, f1, &h01_lo, &h01_hi);
    hmx_w8a8_fwht32_i8_s12_pair(f2, f3, &h23_lo, &h23_hi);
    const HVX_VectorPair p01_lo = Q6_Wh_vmpy_VbVb(h01_lo, v_m_b4);
    const HVX_VectorPair p01_hi = Q6_Wh_vmpy_VbVb(h01_hi, v_m_b4);
    const HVX_VectorPair p23_lo = Q6_Wh_vmpy_VbVb(h23_lo, v_m_b4);
    const HVX_VectorPair p23_hi = Q6_Wh_vmpy_VbVb(h23_hi, v_m_b4);
    lo[4 * h + 0] = Q6_V_lo_W(p01_lo); lo[4 * h + 1] = Q6_V_hi_W(p01_lo);
    hi[4 * h + 0] = Q6_V_lo_W(p01_hi); hi[4 * h + 1] = Q6_V_hi_W(p01_hi);
    lo[4 * h + 2] = Q6_V_lo_W(p23_lo); lo[4 * h + 3] = Q6_V_hi_W(p23_lo);
    hi[4 * h + 2] = Q6_V_lo_W(p23_hi); hi[4 * h + 3] = Q6_V_hi_W(p23_hi);
}

static inline __attribute__((always_inline)) void rescale_q1_0_fwht32_quarter_step(
        HVX_Vector v_plane,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_m_b4,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {
    const HVX_Vector mask_02 = Q6_Vb_vsplat_R(0x02);
    const HVX_Vector v_one   = Q6_Vb_vsplat_R(1);
    HVX_Vector lo[8], hi[8];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const HVX_Vector v_src = (h == 0) ? v_plane : Q6_Vub_vlsr_VubR(v_plane, 4);
        const HVX_Vector q0    = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vb_vadd_VbVb(v_src, v_src), mask_02), v_one);
        const HVX_Vector q1    = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(v_src, mask_02), v_one);
        const HVX_Vector q2    = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_src, 1), mask_02), v_one);
        const HVX_Vector q3    = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_src, 2), mask_02), v_one);
        hmx_w8a8_fwht32_i8_half4_step(q0, q1, q2, q3, h, v_m_b4, lo, hi);
    }
    hmx_w8a8_fwht32_s5_store(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7],
                             hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7],
                             tile_dst, v_sum_w, v_l1_w, 4);
}
#endif

static __attribute__((always_inline)) inline void rescale_q1_0_quarter_emit(
        HVX_Vector v_plane,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_pos_m,
        HVX_Vector v_neg_m,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w,
        bool use_fwht) {
#if __HVX_ARCH__ >= 79
    if (use_fwht) {
        rescale_q1_0_fwht32_quarter_step(v_plane, tile_dst, v_pos_m, v_sum_w, v_l1_w);
        return;
    }
#endif
    HVX_Vector fwht_lo[8], fwht_hi[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector v_W0 = unpack_q1_0_group(v_plane, 2 * i + 0, v_neg_m, v_pos_m);
        HVX_Vector v_W1 = unpack_q1_0_group(v_plane, 2 * i + 1, v_neg_m, v_pos_m);
        hmx_w8a8_store_or_fwht32_pair(tile_dst, i, v_W0, v_W1, v_sum_w, v_l1_w, fwht_lo, fwht_hi, use_fwht);
    }
    if (use_fwht) {
        // Binary weights need H_32 / 16 (shift 4) to avoid clipping after rotation.
        hmx_w8a8_fwht32_s345_store(fwht_lo, fwht_hi, tile_dst, v_sum_w, v_l1_w, 4);
    }
}

static __attribute__((always_inline)) inline void rescale_q1_0_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride,
        bool use_fwht) {

    const size_t     tile_stride = htp_tensor_get_tile_padded_size(HTP_TYPE_Q1_0);
    const uint32_t   raw_tiles   = tiles_per_group >> 2;
    const HVX_Vector v_abs_mask  = Q6_Vh_vsplat_R(0x7fff);
    HVX_Vector v_max_sc = Q6_V_vzero();
    for (uint32_t rt = 0; rt < raw_tiles; ++rt) {
        const uint8_t * tile_src = src_base + (size_t) rt * tile_stride;
        v_max_sc = Q6_Vhf_vmax_VhfVhf(v_max_sc, Q6_V_vand_VV(hvx_vmem(tile_src + 512), v_abs_mask));
    }

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();
    HVX_Vector v_max_sf;
#if __HVX_ARCH__ >= 81
    HVX_Vector v_inv127_sf, v_inv127_hf;
    const bool use_vhf = hmx_w8a8_inv127_from_max_f16_ex(v_max_sc, &v_max_sf, &v_inv127_sf, &v_inv127_hf);
#else
    HVX_Vector v_inv127_qf;
    hmx_w8a8_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);
#endif

    for (uint32_t rt = 0; rt < raw_tiles; ++rt) {
        const uint8_t * tile_src = src_base + (size_t) rt * tile_stride;
#if __HVX_ARCH__ >= 81
        HVX_Vector      v_pos_m  = use_vhf ? hmx_w8a8_m_b4_from_f16_vhf(hvx_vmem(tile_src + 512), v_inv127_hf)
                                           : hmx_w8a8_m_b4_from_f16_sf(hvx_vmem(tile_src + 512), v_inv127_sf);
#else
        HVX_Vector      v_pos_m  = hmx_w8a8_m_b4_from_f16(hvx_vmem(tile_src + 512), v_inv127_qf);
#endif
        HVX_Vector      v_neg_m  = Q6_Vb_vsub_VbVb(Q6_V_vzero(), v_pos_m);

        #pragma clang loop unroll(disable)
        for (uint32_t q = 0; q < 4; ++q) {
            HVX_Vector   v_plane  = hvx_vmem(tile_src + q * 128);
            HVX_Vector * tile_dst = (HVX_Vector *) (dst_wt + (size_t) (4 * rt + q) * dst_tile_stride);
            rescale_q1_0_quarter_emit(v_plane, tile_dst, v_pos_m, v_neg_m, &v_sum_w, &v_l1_w, use_fwht);
        }
    }

    hmx_w8a8_emit_scales_and_bias(v_max_sf, use_fwht ? (0.5f / 127.0f) : (1.0f / 127.0f), v_sum_w, v_l1_w, dst_scales, bias_out);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_BOTH_ENTRIES(q1_0)

static __attribute__((always_inline)) inline void rescale_q1_0_weight_subblock_range_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        size_t dst_tile_stride,
        uint32_t tiles_per_group,
        uint32_t kt_lo,
        uint32_t kt_hi,
        HVX_Vector * restrict max_sf_out,
        HVX_Vector * restrict sum_w_out,
        HVX_Vector * restrict l1_w_out,
        bool use_fwht) {

    assert(kt_lo < kt_hi && kt_hi <= tiles_per_group);

    const size_t     tile_stride = htp_tensor_get_tile_padded_size(HTP_TYPE_Q1_0);
    const uint32_t   raw_tiles   = tiles_per_group >> 2;
    const HVX_Vector v_abs_mask  = Q6_Vh_vsplat_R(0x7fff);
    HVX_Vector v_max_sc = Q6_V_vzero();
    for (uint32_t rt = 0; rt < raw_tiles; ++rt) {
        const uint8_t * tile_src = src_base + (size_t) rt * tile_stride;
        v_max_sc = Q6_Vhf_vmax_VhfVhf(v_max_sc, Q6_V_vand_VV(hvx_vmem(tile_src + 512), v_abs_mask));
    }

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();
    HVX_Vector v_max_sf;
#if __HVX_ARCH__ >= 81
    HVX_Vector v_inv127_sf, v_inv127_hf;
    const bool use_vhf = hmx_w8a8_inv127_from_max_f16_ex(v_max_sc, &v_max_sf, &v_inv127_sf, &v_inv127_hf);
#else
    HVX_Vector v_inv127_qf;
    hmx_w8a8_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);
#endif

    for (uint32_t kt = kt_lo; kt < kt_hi; ++kt) {
        const uint32_t  rt       = kt >> 2;
        const uint32_t  q        = kt & 3u;
        const uint8_t * tile_src = src_base + (size_t) rt * tile_stride;
        HVX_Vector    * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt * dst_tile_stride);
#if __HVX_ARCH__ >= 81
        HVX_Vector      v_pos_m  = use_vhf ? hmx_w8a8_m_b4_from_f16_vhf(hvx_vmem(tile_src + 512), v_inv127_hf)
                                           : hmx_w8a8_m_b4_from_f16_sf(hvx_vmem(tile_src + 512), v_inv127_sf);
#else
        HVX_Vector      v_pos_m  = hmx_w8a8_m_b4_from_f16(hvx_vmem(tile_src + 512), v_inv127_qf);
#endif
        HVX_Vector      v_neg_m  = Q6_Vb_vsub_VbVb(Q6_V_vzero(), v_pos_m);
        rescale_q1_0_quarter_emit(hvx_vmem(tile_src + q * 128), tile_dst, v_pos_m, v_neg_m, &v_sum_w, &v_l1_w, use_fwht);
    }

    *max_sf_out = v_max_sf;
    *sum_w_out  = v_sum_w;
    *l1_w_out   = v_l1_w;
}
DEFINE_RESCALE_WEIGHT_SUBBLOCK_BOTH_ENTRIES(q1_0)

#if __HVX_ARCH__ >= 79

static inline __attribute__((always_inline)) void rescale_q2_0_fwht32_half_step(
        const HVX_Vector * restrict vp_h,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_m_b4,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_one   = Q6_Vb_vsplat_R(1);
    HVX_Vector lo[8], hi[8];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const HVX_Vector v_ql = vp_h[h];
        const HVX_Vector q0   = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(v_ql, mask_03), v_one);
        const HVX_Vector q1   = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_ql, 2), mask_03), v_one);
        const HVX_Vector q2   = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_ql, 4), mask_03), v_one);
        const HVX_Vector q3   = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(v_ql, 6), v_one);
        hmx_w8a8_fwht32_i8_half4_step(q0, q1, q2, q3, h, v_m_b4, lo, hi);
    }
    hmx_w8a8_fwht32_s5_store(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7],
                             hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7],
                             tile_dst, v_sum_w, v_l1_w, 4);
}
#endif

static __attribute__((always_inline)) inline void rescale_q2_0_half_step(
        const HVX_Vector * restrict vp_h,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_m_b4,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w,
        bool use_fwht) {
#if __HVX_ARCH__ >= 79
    if (use_fwht) {
        rescale_q2_0_fwht32_half_step(vp_h, tile_dst, v_m_b4, v_sum_w, v_l1_w);
        return;
    }
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_one   = Q6_Vb_vsplat_R(1);
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const HVX_Vector v_ql = vp_h[h];
        const HVX_Vector q0   = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(v_ql, mask_03), v_one);
        const HVX_Vector q1   = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_ql, 2), mask_03), v_one);
        const HVX_Vector q2   = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_ql, 4), mask_03), v_one);
        const HVX_Vector q3   = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(v_ql, 6), v_one);
        hmx_w8a8_rescale_pair_wb_shift(q0, q1, v_m_b4, tile_dst, 2 * h + 0, v_sum_w, v_l1_w, 1);
        hmx_w8a8_rescale_pair_wb_shift(q2, q3, v_m_b4, tile_dst, 2 * h + 1, v_sum_w, v_l1_w, 1);
    }
#else
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector i32     = Q6_Vb_vsplat_R(32);
    HVX_Vector       fwht_lo[8], fwht_hi[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector v_q0 = Q6_Vb_vsub_VbVb(Q6_Vh_vasl_VhR(unpack_q3_k_low2(vp_h, 2 * i + 0, mask_03), 5), i32);
        HVX_Vector v_q1 = Q6_Vb_vsub_VbVb(Q6_Vh_vasl_VhR(unpack_q3_k_low2(vp_h, 2 * i + 1, mask_03), 5), i32);
        hmx_w8a8_rescale_pair_wb_ex(v_q0, v_q1, v_m_b4, tile_dst, i, v_sum_w, v_l1_w, fwht_lo, fwht_hi, use_fwht);
    }
    if (use_fwht) {
        hmx_w8a8_fwht32_s345_store(fwht_lo, fwht_hi, tile_dst, v_sum_w, v_l1_w, 5);
    }
#endif
}

static __attribute__((always_inline)) inline void rescale_q2_0_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride,
        bool use_fwht) {

    const size_t     tile_stride = htp_tensor_get_tile_padded_size(HTP_TYPE_Q2_0);
    const uint32_t   raw_tiles   = tiles_per_group >> 1;
    const HVX_Vector v_abs_mask  = Q6_Vh_vsplat_R(0x7fff);
    HVX_Vector v_max_sc = Q6_V_vzero();
    for (uint32_t rt = 0; rt < raw_tiles; ++rt) {
        const uint8_t * tile_src = src_base + (size_t) rt * tile_stride;
        v_max_sc = Q6_Vhf_vmax_VhfVhf(v_max_sc, Q6_V_vand_VV(hvx_vmem(tile_src + 512), v_abs_mask));
    }

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();
    HVX_Vector v_max_sf;
#if __HVX_ARCH__ >= 81
    HVX_Vector v_inv127_sf, v_inv127_hf;
    const bool use_vhf = hmx_w8a8_inv127_from_max_f16_ex(v_max_sc, &v_max_sf, &v_inv127_sf, &v_inv127_hf);
#else
    HVX_Vector v_inv127_qf;
    hmx_w8a8_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);
#endif

    for (uint32_t rt = 0; rt < raw_tiles; ++rt) {
        const HVX_Vector * vptr = (const HVX_Vector *) (src_base + (size_t) rt * tile_stride);
#if __HVX_ARCH__ >= 81
        HVX_Vector v_m_b4 = use_vhf ? hmx_w8a8_m_b4_from_f16_vhf(vptr[4], v_inv127_hf)
                                    : hmx_w8a8_m_b4_from_f16_sf(vptr[4], v_inv127_sf);
#else
        HVX_Vector v_m_b4 = hmx_w8a8_m_b4_from_f16(vptr[4], v_inv127_qf);
#endif

        #pragma clang loop unroll(disable)
        for (uint32_t half = 0; half < 2; ++half) {
            HVX_Vector * tile_dst = (HVX_Vector *) (dst_wt + (size_t) (2 * rt + half) * dst_tile_stride);
            rescale_q2_0_half_step(vptr + 2 * half, tile_dst, v_m_b4, &v_sum_w, &v_l1_w, use_fwht);
        }
    }

#if __HVX_ARCH__ >= 79
    const float scale_mul = use_fwht ? (0.5f / 127.0f) : (2.0f / 127.0f);
#else
    const float scale_mul = use_fwht ? (0.5f / 127.0f) : (4.0f / 127.0f);
#endif
    hmx_w8a8_emit_scales_and_bias(v_max_sf, scale_mul, v_sum_w, v_l1_w, dst_scales, bias_out);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_BOTH_ENTRIES(q2_0)

static __attribute__((always_inline)) inline void rescale_q2_0_weight_subblock_range_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        size_t dst_tile_stride,
        uint32_t tiles_per_group,
        uint32_t kt_lo,
        uint32_t kt_hi,
        HVX_Vector * restrict max_sf_out,
        HVX_Vector * restrict sum_w_out,
        HVX_Vector * restrict l1_w_out,
        bool use_fwht) {

    assert(kt_lo < kt_hi && kt_hi <= tiles_per_group);

    const size_t     tile_stride = htp_tensor_get_tile_padded_size(HTP_TYPE_Q2_0);
    const uint32_t   raw_tiles   = tiles_per_group >> 1;
    const HVX_Vector v_abs_mask  = Q6_Vh_vsplat_R(0x7fff);
    HVX_Vector v_max_sc = Q6_V_vzero();
    for (uint32_t rt = 0; rt < raw_tiles; ++rt) {
        const uint8_t * tile_src = src_base + (size_t) rt * tile_stride;
        v_max_sc = Q6_Vhf_vmax_VhfVhf(v_max_sc, Q6_V_vand_VV(hvx_vmem(tile_src + 512), v_abs_mask));
    }

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();
    HVX_Vector v_max_sf;
#if __HVX_ARCH__ >= 81
    HVX_Vector v_inv127_sf, v_inv127_hf;
    const bool use_vhf = hmx_w8a8_inv127_from_max_f16_ex(v_max_sc, &v_max_sf, &v_inv127_sf, &v_inv127_hf);
#else
    HVX_Vector v_inv127_qf;
    hmx_w8a8_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);
#endif

    for (uint32_t kt = kt_lo; kt < kt_hi; ++kt) {
        const uint32_t     rt       = kt >> 1;
        const uint32_t     half     = kt & 1u;
        const HVX_Vector * vptr     = (const HVX_Vector *) (src_base + (size_t) rt * tile_stride);
        HVX_Vector       * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt * dst_tile_stride);
#if __HVX_ARCH__ >= 81
        HVX_Vector v_m_b4 = use_vhf ? hmx_w8a8_m_b4_from_f16_vhf(vptr[4], v_inv127_hf)
                                    : hmx_w8a8_m_b4_from_f16_sf(vptr[4], v_inv127_sf);
#else
        HVX_Vector v_m_b4 = hmx_w8a8_m_b4_from_f16(vptr[4], v_inv127_qf);
#endif
        rescale_q2_0_half_step(vptr + 2 * half, tile_dst, v_m_b4, &v_sum_w, &v_l1_w, use_fwht);
    }

    *max_sf_out = v_max_sf;
    *sum_w_out  = v_sum_w;
    *l1_w_out   = v_l1_w;
}
DEFINE_RESCALE_WEIGHT_SUBBLOCK_BOTH_ENTRIES(q2_0)

static inline __attribute__((always_inline)) HVX_Vector hmx_w8a8_ptq1_0_step(HVX_Vector * restrict q) {
    const HVX_Vector v = *q;
    const HVX_Vector u = Q6_Vub_vlsr_VubR(Q6_Vub_vavg_VubVub(v, Q6_Vub_vlsr_VubR(v, 1)), 6);
    *q = Q6_Vb_vadd_VbVb(Q6_Vb_vadd_VbVb(v, v), v);
    return u;
}

static inline __attribute__((always_inline)) HVX_Vector hmx_w8a8_ptq1_0_last(HVX_Vector q) {
    return Q6_Vub_vlsr_VubR(Q6_Vub_vavg_VubVub(q, Q6_Vub_vlsr_VubR(q, 1)), 6);
}

static inline __attribute__((always_inline)) HVX_Vector hmx_w8a8_ptq1_0_map_trit(
        HVX_Vector u,
        HVX_Vector v_pos_m,
        HVX_Vector v_neg_m) {
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_two  = Q6_Vb_vsplat_R(2);
    return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VbVb(u, v_two), v_pos_m,
                         Q6_V_vand_QV(Q6_Q_vcmp_eq_VbVb(u, v_zero), v_neg_m));
}

#if __HVX_ARCH__ >= 79
static inline __attribute__((always_inline)) void rescale_ptq1_0_fwht32_quarter_step(
        const HVX_Vector u[8],
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_m_b4,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {
    const HVX_Vector v_one = Q6_Vb_vsplat_R(1);
    HVX_Vector lo[8], hi[8];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const HVX_Vector q0 = Q6_Vb_vsub_VbVb(u[4 * h + 0], v_one);
        const HVX_Vector q1 = Q6_Vb_vsub_VbVb(u[4 * h + 1], v_one);
        const HVX_Vector q2 = Q6_Vb_vsub_VbVb(u[4 * h + 2], v_one);
        const HVX_Vector q3 = Q6_Vb_vsub_VbVb(u[4 * h + 3], v_one);
        hmx_w8a8_fwht32_i8_half4_step(q0, q1, q2, q3, h, v_m_b4, lo, hi);
    }
    hmx_w8a8_fwht32_s5_store(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7],
                             hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7],
                             tile_dst, v_sum_w, v_l1_w, 4);
}
#endif

static __attribute__((always_inline)) inline void rescale_ptq1_0_quarter_emit(
        const HVX_Vector u[8],
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_pos_m,
        HVX_Vector v_neg_m,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w,
        bool use_fwht) {
#if __HVX_ARCH__ >= 79
    if (use_fwht) {
        rescale_ptq1_0_fwht32_quarter_step(u, tile_dst, v_pos_m, v_sum_w, v_l1_w);
        return;
    }
#endif
    HVX_Vector fwht_lo[8], fwht_hi[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const HVX_Vector v_W0 = hmx_w8a8_ptq1_0_map_trit(u[2 * i + 0], v_pos_m, v_neg_m);
        const HVX_Vector v_W1 = hmx_w8a8_ptq1_0_map_trit(u[2 * i + 1], v_pos_m, v_neg_m);
        hmx_w8a8_store_or_fwht32_pair(tile_dst, i, v_W0, v_W1, v_sum_w, v_l1_w, fwht_lo, fwht_hi, use_fwht);
    }
    if (use_fwht) {
        hmx_w8a8_fwht32_s345_store(fwht_lo, fwht_hi, tile_dst, v_sum_w, v_l1_w, 4);
    }
}

static __attribute__((always_inline)) inline void rescale_ptq1_0_decode_quarter(
        const HVX_Vector * restrict vp_h,
        HVX_Vector u_tail,
        uint32_t sub,
        HVX_Vector u_out[8]) {
    if (sub == 0u) {
        HVX_Vector q = vp_h[0];
        u_out[0] = hmx_w8a8_ptq1_0_step(&q);
        u_out[1] = hmx_w8a8_ptq1_0_step(&q);
        u_out[2] = hmx_w8a8_ptq1_0_step(&q);
        u_out[3] = hmx_w8a8_ptq1_0_step(&q);
        u_out[4] = hmx_w8a8_ptq1_0_last(q);
        q        = vp_h[1];
        u_out[5] = hmx_w8a8_ptq1_0_step(&q);
        u_out[6] = hmx_w8a8_ptq1_0_step(&q);
        u_out[7] = hmx_w8a8_ptq1_0_last(q);
    } else {
        HVX_Vector q = vp_h[1];
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            q = Q6_Vb_vadd_VbVb(Q6_Vb_vadd_VbVb(q, q), q);
        }
        u_out[0] = hmx_w8a8_ptq1_0_step(&q);
        u_out[1] = hmx_w8a8_ptq1_0_last(q);
        q        = vp_h[2];
        u_out[2] = hmx_w8a8_ptq1_0_step(&q);
        u_out[3] = hmx_w8a8_ptq1_0_step(&q);
        u_out[4] = hmx_w8a8_ptq1_0_step(&q);
        u_out[5] = hmx_w8a8_ptq1_0_step(&q);
        u_out[6] = hmx_w8a8_ptq1_0_last(q);
        u_out[7] = u_tail;
    }
}

static __attribute__((always_inline)) inline void rescale_ptq1_0_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride,
        bool use_fwht) {

    const size_t         tile_stride = htp_tensor_get_tile_padded_size(HTP_TYPE_PTQ1_0);
    const uint32_t       raw_tiles   = tiles_per_group >> 2;
    const HVX_VectorPred q_lo64      = Q6_Q_vsetq_R(64);
    const HVX_Vector     v_lo_abs    = Q6_V_vand_QR(q_lo64, 0x7fff7fff);
    const HVX_Vector     mask_03     = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_max_sc = Q6_V_vzero();
    for (uint32_t rt = 0; rt < raw_tiles; ++rt) {
        const uint8_t * tile_src = src_base + (size_t) rt * tile_stride;
        v_max_sc = Q6_Vhf_vmax_VhfVhf(v_max_sc, Q6_V_vand_VV(hvx_vmem(tile_src + 768), v_lo_abs));
    }

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();
    HVX_Vector v_max_sf;
#if __HVX_ARCH__ >= 81
    HVX_Vector v_inv127_sf, v_inv127_hf;
    const bool use_vhf = hmx_w8a8_inv127_from_max_f16_ex(v_max_sc, &v_max_sf, &v_inv127_sf, &v_inv127_hf);
#else
    HVX_Vector v_inv127_qf;
    hmx_w8a8_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);
#endif

    for (uint32_t rt = 0; rt < raw_tiles; ++rt) {
        const HVX_Vector * vptr   = (const HVX_Vector *) (src_base + (size_t) rt * tile_stride);
        const HVX_Vector   v6     = vptr[6];
        const HVX_Vector   v_sc   = Q6_V_vand_QV(q_lo64, v6);
#if __HVX_ARCH__ >= 81
        const HVX_Vector   v_pos_m = use_vhf ? hmx_w8a8_m_b4_from_f16_vhf(v_sc, v_inv127_hf)
                                             : hmx_w8a8_m_b4_from_f16_sf(v_sc, v_inv127_sf);
#else
        const HVX_Vector   v_pos_m = hmx_w8a8_m_b4_from_f16(v_sc, v_inv127_qf);
#endif
        const HVX_Vector   v_neg_m = Q6_Vb_vsub_VbVb(Q6_V_vzero(), v_pos_m);
        const HVX_Vector   v_pair  = Q6_V_vmux_QVV(q_lo64, Q6_V_vror_VR(v6, 64), Q6_Vub_vlsr_VubR(v6, 4));
        #pragma clang loop unroll(disable)
        for (uint32_t h = 0; h < 2; ++h) {
            const HVX_Vector * vp_h   = vptr + 3 * h;
            const HVX_Vector   u_tail = h ? Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_pair, 2), mask_03)
                                          : Q6_V_vand_VV(v_pair, mask_03);
            #pragma clang loop unroll(disable)
            for (uint32_t sub = 0; sub < 2; ++sub) {
                HVX_Vector u[8];
                rescale_ptq1_0_decode_quarter(vp_h, u_tail, sub, u);
                rescale_ptq1_0_quarter_emit(u, (HVX_Vector *) (dst_wt + (size_t) (4 * rt + 2 * h + sub) * dst_tile_stride),
                                            v_pos_m, v_neg_m, &v_sum_w, &v_l1_w, use_fwht);
            }
        }
    }

    hmx_w8a8_emit_scales_and_bias(v_max_sf, use_fwht ? (0.5f / 127.0f) : (1.0f / 127.0f), v_sum_w, v_l1_w, dst_scales, bias_out);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_BOTH_ENTRIES(ptq1_0)

static __attribute__((always_inline)) inline void rescale_ptq1_0_weight_subblock_range_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        size_t dst_tile_stride,
        uint32_t tiles_per_group,
        uint32_t kt_lo,
        uint32_t kt_hi,
        HVX_Vector * restrict max_sf_out,
        HVX_Vector * restrict sum_w_out,
        HVX_Vector * restrict l1_w_out,
        bool use_fwht) {

    assert(kt_lo < kt_hi && kt_hi <= tiles_per_group);

    const size_t         tile_stride = htp_tensor_get_tile_padded_size(HTP_TYPE_PTQ1_0);
    const uint32_t       raw_tiles   = tiles_per_group >> 2;
    const HVX_VectorPred q_lo64      = Q6_Q_vsetq_R(64);
    const HVX_Vector     v_lo_abs    = Q6_V_vand_QR(q_lo64, 0x7fff7fff);
    const HVX_Vector     mask_03     = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_max_sc = Q6_V_vzero();
    for (uint32_t rt = 0; rt < raw_tiles; ++rt) {
        const uint8_t * tile_src = src_base + (size_t) rt * tile_stride;
        v_max_sc = Q6_Vhf_vmax_VhfVhf(v_max_sc, Q6_V_vand_VV(hvx_vmem(tile_src + 768), v_lo_abs));
    }

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();
    HVX_Vector v_max_sf;
#if __HVX_ARCH__ >= 81
    HVX_Vector v_inv127_sf, v_inv127_hf;
    const bool use_vhf = hmx_w8a8_inv127_from_max_f16_ex(v_max_sc, &v_max_sf, &v_inv127_sf, &v_inv127_hf);
#else
    HVX_Vector v_inv127_qf;
    hmx_w8a8_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);
#endif

    for (uint32_t kt = kt_lo; kt < kt_hi; ++kt) {
        const uint32_t     rt       = kt >> 2;
        const uint32_t     h        = (kt >> 1) & 1u;
        const uint32_t     sub      = kt & 1u;
        const HVX_Vector * vptr     = (const HVX_Vector *) (src_base + (size_t) rt * tile_stride);
        const HVX_Vector   v6       = vptr[6];
        const HVX_Vector   v_sc     = Q6_V_vand_QV(q_lo64, v6);
#if __HVX_ARCH__ >= 81
        const HVX_Vector   v_pos_m  = use_vhf ? hmx_w8a8_m_b4_from_f16_vhf(v_sc, v_inv127_hf)
                                              : hmx_w8a8_m_b4_from_f16_sf(v_sc, v_inv127_sf);
#else
        const HVX_Vector   v_pos_m  = hmx_w8a8_m_b4_from_f16(v_sc, v_inv127_qf);
#endif
        const HVX_Vector   v_neg_m  = Q6_Vb_vsub_VbVb(Q6_V_vzero(), v_pos_m);
        const HVX_Vector   v_pair   = Q6_V_vmux_QVV(q_lo64, Q6_V_vror_VR(v6, 64), Q6_Vub_vlsr_VubR(v6, 4));
        const HVX_Vector   u_tail   = h ? Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_pair, 2), mask_03)
                                        : Q6_V_vand_VV(v_pair, mask_03);

        HVX_Vector u[8];
        rescale_ptq1_0_decode_quarter(vptr + 3 * h, u_tail, sub, u);
        rescale_ptq1_0_quarter_emit(u, (HVX_Vector *) (dst_wt + (size_t) kt * dst_tile_stride),
                                    v_pos_m, v_neg_m, &v_sum_w, &v_l1_w, use_fwht);
    }

    *max_sf_out = v_max_sf;
    *sum_w_out  = v_sum_w;
    *l1_w_out   = v_l1_w;
}
DEFINE_RESCALE_WEIGHT_SUBBLOCK_BOTH_ENTRIES(ptq1_0)

static __attribute__((always_inline)) inline void rescale_nvfp4_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride,
        bool use_fwht) {

    const size_t     tile_stride = htp_tensor_get_tile_padded_size(HTP_TYPE_NVFP4);
#if __HVX_ARCH__ >= 79
    const HVX_Vector v_lut       = *(const HVX_Vector *) (use_fwht ? kvalues_mxfp4_x1_lut : kvalues_mxfp4_x8_lut);
#else
    const HVX_Vector v_lut       = *(const HVX_Vector *) kvalues_mxfp4_x8_lut;
#endif
    HVX_Vector v_max_sc = Q6_V_vzero();
    for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
        const uint8_t * tile_src = src_base + (size_t) kt * tile_stride;
        HVX_Vector v_sc = nvfp4_ue4m3_to_f16(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(hvx_vmem(tile_src + NVFP4_SCALE_OFF))));
        v_max_sc = Q6_Vhf_vmax_VhfVhf(v_max_sc, v_sc);
    }
    v_max_sc = Q6_Vhf_vmax_VhfVhf(v_max_sc, Q6_V_vror_VR(v_max_sc, 64));

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();
    HVX_Vector v_max_sf;
#if __HVX_ARCH__ >= 81
    HVX_Vector v_inv127_sf, v_inv127_hf;
    const bool use_vhf = hmx_w8a8_inv127_from_max_f16_ex(v_max_sc, &v_max_sf, &v_inv127_sf, &v_inv127_hf);
#else
    HVX_Vector v_inv127_qf;
    hmx_w8a8_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);
#endif

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
        const uint8_t * tile_src = src_base + (size_t) kt * tile_stride;
        HVX_Vector    * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt * dst_tile_stride);
        HVX_Vector      v_sc     = nvfp4_ue4m3_to_f16(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(hvx_vmem(tile_src + NVFP4_SCALE_OFF))));
        HVX_Vector      v_m_b0, v_m_b1;
#if __HVX_ARCH__ >= 81
        if (use_vhf) {
            hmx_w8a8_m_b4_pair_from_f16_vhf(v_sc, v_inv127_hf, &v_m_b0, &v_m_b1);
        } else {
            hmx_w8a8_m_b4_pair_from_f16_sf(v_sc, v_inv127_sf, &v_m_b0, &v_m_b1);
        }
#else
        hmx_w8a8_m_b4_pair_from_f16(v_sc, v_inv127_qf, &v_m_b0, &v_m_b1);
#endif

#if __HVX_ARCH__ >= 79
        if (use_fwht) {
            rescale_4bit_lut_fwht32_tile_step(tile_src, tile_dst, v_lut, v_m_b0, v_m_b1, 1, &v_sum_w, &v_l1_w);
            continue;
        }
#endif
        HVX_Vector fwht_lo[8], fwht_hi[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            HVX_Vector v_m_b4 = (i < 2) ? v_m_b0 : v_m_b1;
            hmx_w8a8_rescale_4bit_lut_step_ex(hvx_vmem(tile_src + i * 128), v_lut, v_m_b4, tile_dst, i, &v_sum_w, &v_l1_w, fwht_lo, fwht_hi, use_fwht);
        }
        if (use_fwht) {
            hmx_w8a8_fwht32_s345_store(fwht_lo, fwht_hi, tile_dst, &v_sum_w, &v_l1_w, 6);
        }
    }

    hmx_w8a8_emit_scales_and_bias(v_max_sf, use_fwht ? (2.0f / 127.0f) : (8.0f / 127.0f), v_sum_w, v_l1_w, dst_scales, bias_out);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_BOTH_ENTRIES(nvfp4)

static __attribute__((always_inline)) inline void hmx_w8a8_f8_e4m3_vec_to_i16_pair(
        HVX_Vector v_src,
        HVX_Vector v_inv_sf,
        HVX_Vector * restrict v_h02_out,
        HVX_Vector * restrict v_h13_out) {

    HVX_VectorPair vp_u16 = Q6_Wuh_vunpack_Vub(v_src);
    HVX_VectorPair vp_eo  = Q6_W_vdeal_VVR(Q6_V_hi_W(vp_u16), Q6_V_lo_W(vp_u16), -2);

    HVX_VectorPair vp02 = hvx_vec_f16_to_f32_shuff(f8_e4m3_to_f16(Q6_V_lo_W(vp_eo)));
    HVX_Vector     v_i0 = hvx_vec_i32_from_qf32_rnd(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vp02), v_inv_sf));
    HVX_Vector     v_i2 = hvx_vec_i32_from_qf32_rnd(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vp02), v_inv_sf));
    *v_h02_out          = Q6_Vh_vshuffe_VhVh(v_i2, v_i0);

    HVX_VectorPair vp13 = hvx_vec_f16_to_f32_shuff(f8_e4m3_to_f16(Q6_V_hi_W(vp_eo)));
    HVX_Vector     v_i1 = hvx_vec_i32_from_qf32_rnd(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vp13), v_inv_sf));
    HVX_Vector     v_i3 = hvx_vec_i32_from_qf32_rnd(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vp13), v_inv_sf));
    *v_h13_out          = Q6_Vh_vshuffe_VhVh(v_i3, v_i1);
}

static __attribute__((always_inline)) inline void rescale_f8_e4m3_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride,
        bool use_fwht) {

    const size_t     tile_stride = htp_tensor_get_tile_padded_size(HTP_TYPE_F8_E4M3);
    const HVX_Vector v_mask_7f   = Q6_Vb_vsplat_R(NVFP4_UE4M3_MASK);
    const HVX_Vector v_zero      = Q6_V_vzero();

    // F8_E4M3 magnitude is monotonic in (byte & 0x7F) once 0x7F NaN is zeroed.
    HVX_Vector v_max_u8 = v_zero;
    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
        const uint8_t * tile_src = src_base + (size_t) kt * tile_stride;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            HVX_Vector     v_abs = Q6_V_vand_VV(hvx_vmem(tile_src + i * 128), v_mask_7f);
            HVX_VectorPred q_nan = Q6_Q_vcmp_eq_VbVb(v_abs, v_mask_7f);
            v_abs    = Q6_V_vmux_QVV(q_nan, v_zero, v_abs);
            v_max_u8 = Q6_Vub_vmax_VubVub(v_max_u8, v_abs);
        }
    }
    v_max_u8 = Q6_Vub_vmax_VubVub(v_max_u8, Q6_Vuw_vlsr_VuwR(v_max_u8, 16));
    v_max_u8 = Q6_Vub_vmax_VubVub(v_max_u8, Q6_Vuw_vlsr_VuwR(v_max_u8, 8));

    HVX_Vector v_max_sf = nvfp4_ue4m3_to_f32(v_max_u8);
    HVX_Vector v_inv_sf = Q6_Vsf_equals_Vqf32(hmx_w8a8_scale_qf_from_max_f32(v_max_sf, use_fwht ? 1016.0f : 127.0f));

    HVX_Vector v_sum_w = v_zero;
    HVX_Vector v_l1_w  = v_zero;
    const HVX_Vector v_ones_s8 = Q6_Vb_vsplat_R(1);
    const HVX_Vector v_min_q   = Q6_Vh_vsplat_R(use_fwht ? -1016 : -127);
    const HVX_Vector v_max_q   = Q6_Vh_vsplat_R(use_fwht ?  1016 :  127);

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
        const uint8_t * tile_src = src_base + (size_t) kt * tile_stride;
        HVX_Vector    * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt * dst_tile_stride);
        HVX_Vector      fwht_lo[8], fwht_hi[8];

        for (int i = 0; i < 8; ++i) {
            HVX_Vector v_h02, v_h13;
            hmx_w8a8_f8_e4m3_vec_to_i16_pair(hvx_vmem(tile_src + i * 128), v_inv_sf, &v_h02, &v_h13);
            v_h02 = Q6_Vh_vmax_VhVh(v_min_q, Q6_Vh_vmin_VhVh(v_max_q, v_h02));
            v_h13 = Q6_Vh_vmax_VhVh(v_min_q, Q6_Vh_vmin_VhVh(v_max_q, v_h13));
            if (use_fwht) {
                HVX_Vector v_xe = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor_h_even[i]);
                HVX_Vector v_xo = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor_h_odd[i]);
                v_h02 = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(v_h02, v_xe), v_xe);
                v_h13 = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(v_h13, v_xo), v_xo);
                hmx_w8a8_fwht32_s12_from_i16(v_h02, v_h13, &fwht_lo[i], &fwht_hi[i]);
            } else {
                HVX_Vector v_W = Q6_Vb_vshuffe_VbVb(v_h13, v_h02);
                tile_dst[i] = v_W;
                v_sum_w = Q6_Vw_vrmpyacc_VwVbVb(v_sum_w, v_W, v_ones_s8);
                v_l1_w  = Q6_Vw_vrmpyacc_VwVubVb(v_l1_w, Q6_Vb_vabs_Vb(v_W), v_ones_s8);
            }
        }
        if (use_fwht) {
            hmx_w8a8_fwht32_s345_store(fwht_lo, fwht_hi, tile_dst, &v_sum_w, &v_l1_w, 6);
        }
    }

    hmx_w8a8_emit_scales_and_bias(v_max_sf, use_fwht ? (0.25f / 127.0f) : (1.0f / 127.0f), v_sum_w, v_l1_w, dst_scales, bias_out);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_BOTH_ENTRIES(f8_e4m3)

static inline HVX_Vector unpack_q3_k_group_shl5(const HVX_Vector * restrict vptr, int g, HVX_Vector mask_03) {
    HVX_VectorPred q_neg = Q6_Q_vand_VR(vptr[2], 0x01010101u << g);
    HVX_Vector     v_lo2 = Q6_Vh_vasl_VhR(unpack_q3_k_low2(vptr, g, mask_03), 5);
    return Q6_V_vandor_VQR(v_lo2, q_neg, 0x80808080);
}

static __attribute__((always_inline)) inline void rescale_q3_k_tile_step(
        const HVX_Vector * restrict vptr,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_m_b0,
        HVX_Vector v_m_b1,
        HVX_Vector mask_03,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w,
        bool use_fwht) {
    HVX_Vector fwht_lo[8], fwht_hi[8];
#if __HVX_ARCH__ >= 79
    if (use_fwht) {
        // Exact-before-scale int8 FWHT16 on rs * (q3 - 4) in [-4,+3] -> [-64,+64], then scale and Stage-5 shift 5.
        const HVX_Vector xa   = Q6_V_vsplat_R(0xff000000u);
        const HVX_Vector xb   = Q6_V_vsplat_R(0x00ff0000u);
        const HVX_Vector v_hm = vptr[2];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            HVX_Vector v_ql = vptr[h];
            HVX_Vector q0   = Q6_V_vandor_VQR(Q6_V_vand_VV(v_ql, mask_03),                      Q6_Q_vand_VR(v_hm, 0x01010101u << (4 * h + 0)), 0xfcfcfcfc);
            HVX_Vector q1   = Q6_V_vandor_VQR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_ql, 2), mask_03), Q6_Q_vand_VR(v_hm, 0x01010101u << (4 * h + 1)), 0xfcfcfcfc);
            HVX_Vector q2   = Q6_V_vandor_VQR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_ql, 4), mask_03), Q6_Q_vand_VR(v_hm, 0x01010101u << (4 * h + 2)), 0xfcfcfcfc);
            HVX_Vector q3   = Q6_V_vandor_VQR(Q6_Vub_vlsr_VubR(v_ql, 6),                        Q6_Q_vand_VR(v_hm, 0x01010101u << (4 * h + 3)), 0xfcfcfcfc);
            q0 = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(q0, xa), xa);
            q1 = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(q1, xb), xb);
            q2 = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(q2, xa), xa);
            q3 = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(q3, xb), xb);
            HVX_Vector t0 = Q6_Vb_vadd_VbVb(q0, q1);
            HVX_Vector t1 = Q6_Vb_vsub_VbVb(q0, q1);
            HVX_Vector t2 = (h == 0) ? Q6_Vb_vsub_VbVb(q2, q3) : Q6_Vb_vsub_VbVb(q3, q2);
            HVX_Vector t3 = (h == 0) ? Q6_Vb_vadd_VbVb(q2, q3) : Q6_Vb_vsub_VbVb(Q6_V_vzero(), Q6_Vb_vadd_VbVb(q2, q3));
            HVX_Vector f0 = Q6_Vb_vadd_VbVb(t0, t2);
            HVX_Vector f2 = Q6_Vb_vsub_VbVb(t0, t2);
            HVX_Vector f1 = Q6_Vb_vadd_VbVb(t1, t3);
            HVX_Vector f3 = Q6_Vb_vsub_VbVb(t1, t3);
            HVX_Vector h01_lo, h01_hi, h23_lo, h23_hi;
            hmx_w8a8_fwht32_i8_s12_pair(f0, f1, &h01_lo, &h01_hi);
            hmx_w8a8_fwht32_i8_s12_pair(f2, f3, &h23_lo, &h23_hi);
            HVX_Vector mb = (h == 0) ? v_m_b0 : v_m_b1;
            HVX_VectorPair p01_lo = Q6_Wh_vmpy_VbVb(h01_lo, mb);
            HVX_VectorPair p01_hi = Q6_Wh_vmpy_VbVb(h01_hi, mb);
            HVX_VectorPair p23_lo = Q6_Wh_vmpy_VbVb(h23_lo, mb);
            HVX_VectorPair p23_hi = Q6_Wh_vmpy_VbVb(h23_hi, mb);
            fwht_lo[4 * h + 0] = Q6_V_lo_W(p01_lo); fwht_lo[4 * h + 1] = Q6_V_hi_W(p01_lo);
            fwht_hi[4 * h + 0] = Q6_V_lo_W(p01_hi); fwht_hi[4 * h + 1] = Q6_V_hi_W(p01_hi);
            fwht_lo[4 * h + 2] = Q6_V_lo_W(p23_lo); fwht_lo[4 * h + 3] = Q6_V_hi_W(p23_lo);
            fwht_hi[4 * h + 2] = Q6_V_lo_W(p23_hi); fwht_hi[4 * h + 3] = Q6_V_hi_W(p23_hi);
        }
        hmx_w8a8_fwht32_s5_store(fwht_lo[0], fwht_lo[1], fwht_lo[2], fwht_lo[3], fwht_lo[4], fwht_lo[5], fwht_lo[6], fwht_lo[7],
                                 fwht_hi[0], fwht_hi[1], fwht_hi[2], fwht_hi[3], fwht_hi[4], fwht_hi[5], fwht_hi[6], fwht_hi[7],
                                 tile_dst, v_sum_w, v_l1_w, 5);
        return;
    }
    // Direct (q3 - 4) in [-4, +3] with vasr(..., 2) avoids << 5 shift.
    const HVX_Vector v_hm = vptr[2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector v_m_b4 = (i < 2) ? v_m_b0 : v_m_b1;
        HVX_Vector v_q0   = Q6_V_vandor_VQR(unpack_q3_k_low2(vptr, 2 * i + 0, mask_03), Q6_Q_vand_VR(v_hm, 0x01010101u << (2 * i + 0)), 0xfcfcfcfc);
        HVX_Vector v_q1   = Q6_V_vandor_VQR(unpack_q3_k_low2(vptr, 2 * i + 1, mask_03), Q6_Q_vand_VR(v_hm, 0x01010101u << (2 * i + 1)), 0xfcfcfcfc);
        hmx_w8a8_rescale_pair_wb_shift(v_q0, v_q1, v_m_b4, tile_dst, i, v_sum_w, v_l1_w, 2);
    }
#else
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector v_m_b4 = (i < 2) ? v_m_b0 : v_m_b1;
        HVX_Vector v_q0   = unpack_q3_k_group_shl5(vptr, 2 * i + 0, mask_03);
        HVX_Vector v_q1   = unpack_q3_k_group_shl5(vptr, 2 * i + 1, mask_03);
        hmx_w8a8_rescale_pair_wb_ex(v_q0, v_q1, v_m_b4, tile_dst, i, v_sum_w, v_l1_w, fwht_lo, fwht_hi, use_fwht);
    }
    if (use_fwht) {
        hmx_w8a8_fwht32_s345_store(fwht_lo, fwht_hi, tile_dst, v_sum_w, v_l1_w, 6);
    }
#endif
}

static __attribute__((always_inline)) inline void rescale_q3_k_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride,
        bool use_fwht) {

    const size_t     tile_stride = htp_tensor_get_tile_padded_size(HTP_TYPE_Q3_K);
    const HVX_Vector mask_03     = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_abs_mask  = Q6_Vh_vsplat_R(0x7fff);
    HVX_Vector v_max_sc = Q6_V_vzero();
    for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
        const uint8_t * tile_src = src_base + (size_t) kt * tile_stride;
        v_max_sc = Q6_Vhf_vmax_VhfVhf(v_max_sc, Q6_V_vand_VV(hvx_vmem(tile_src + 384), v_abs_mask));
    }
    v_max_sc = Q6_Vhf_vmax_VhfVhf(v_max_sc, Q6_V_vror_VR(v_max_sc, 64));

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();
    HVX_Vector v_max_sf;
#if __HVX_ARCH__ >= 81
    HVX_Vector v_inv127_sf, v_inv127_hf;
    if (hmx_w8a8_inv127_from_max_f16_ex(v_max_sc, &v_max_sf, &v_inv127_sf, &v_inv127_hf)) {
        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
            const HVX_Vector * vptr     = (const HVX_Vector *) (src_base + (size_t) kt * tile_stride);
            HVX_Vector       * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt * dst_tile_stride);
            HVX_Vector         v_m_b0, v_m_b1;
            hmx_w8a8_m_b4_pair_from_f16_vhf(vptr[3], v_inv127_hf, &v_m_b0, &v_m_b1);
            rescale_q3_k_tile_step(vptr, tile_dst, v_m_b0, v_m_b1, mask_03, &v_sum_w, &v_l1_w, use_fwht);
        }
    } else {
        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
            const HVX_Vector * vptr     = (const HVX_Vector *) (src_base + (size_t) kt * tile_stride);
            HVX_Vector       * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt * dst_tile_stride);
            HVX_Vector         v_m_b0, v_m_b1;
            hmx_w8a8_m_b4_pair_from_f16_sf(vptr[3], v_inv127_sf, &v_m_b0, &v_m_b1);
            rescale_q3_k_tile_step(vptr, tile_dst, v_m_b0, v_m_b1, mask_03, &v_sum_w, &v_l1_w, use_fwht);
        }
    }
#else
    HVX_Vector v_inv127_qf;
    hmx_w8a8_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);
    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
        const HVX_Vector * vptr     = (const HVX_Vector *) (src_base + (size_t) kt * tile_stride);
        HVX_Vector       * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt * dst_tile_stride);
        HVX_Vector         v_m_b0, v_m_b1;
        hmx_w8a8_m_b4_pair_from_f16(vptr[3], v_inv127_qf, &v_m_b0, &v_m_b1);
        rescale_q3_k_tile_step(vptr, tile_dst, v_m_b0, v_m_b1, mask_03, &v_sum_w, &v_l1_w, use_fwht);
    }
#endif

    hmx_w8a8_emit_scales_and_bias(v_max_sf, use_fwht ? (1.0f / 127.0f) : (4.0f / 127.0f), v_sum_w, v_l1_w, dst_scales, bias_out);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_BOTH_ENTRIES(q3_k)

#if __HVX_ARCH__ >= 79
// IQ2_XS / IQ2_S zero-spill FWHT32: one vxor on vptr[2] applies all 32 RS signs (bit 2 is sign bit),
// Stage 3 runs in exact int8 on {+/-12, +/-37, +/-63}, then Stage 4 (/2) before Stages 1-2 (/4).
static __attribute__((always_inline)) inline void rescale_iq2_xs_fwht32_tile_step(
        const HVX_Vector * restrict vptr,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_m_b0,
        HVX_Vector v_m_b1,
        HVX_Vector mask_03,
        HVX_Vector v_lut,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {
    const HVX_Vector v_hm = Q6_V_vxor_VV(vptr[2], Q6_V_vsplat_R(0x1de24848u));
    HVX_Vector lo[8], hi[8];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        HVX_Vector mb = (h == 0) ? v_m_b0 : v_m_b1;
        HVX_Vector q0 = Q6_Vb_vlut32_VbVbI(Q6_V_vandor_VQR(unpack_q3_k_low2(vptr, 4 * h + 0, mask_03), Q6_Q_vand_VR(v_hm, 0x01010101u << (4 * h + 0)), 0x04040404), v_lut, 0);
        HVX_Vector q1 = Q6_Vb_vlut32_VbVbI(Q6_V_vandor_VQR(unpack_q3_k_low2(vptr, 4 * h + 1, mask_03), Q6_Q_vand_VR(v_hm, 0x01010101u << (4 * h + 1)), 0x04040404), v_lut, 0);
        HVX_Vector q2 = Q6_Vb_vlut32_VbVbI(Q6_V_vandor_VQR(unpack_q3_k_low2(vptr, 4 * h + 2, mask_03), Q6_Q_vand_VR(v_hm, 0x01010101u << (4 * h + 2)), 0x04040404), v_lut, 0);
        HVX_Vector q3 = Q6_Vb_vlut32_VbVbI(Q6_V_vandor_VQR(unpack_q3_k_low2(vptr, 4 * h + 3, mask_03), Q6_Q_vand_VR(v_hm, 0x01010101u << (4 * h + 3)), 0x04040404), v_lut, 0);
        HVX_Vector a0 = Q6_Vb_vadd_VbVb(q0, q1);
        HVX_Vector a1 = Q6_Vb_vsub_VbVb(q0, q1);
        HVX_Vector a2 = Q6_Vb_vadd_VbVb(q2, q3);
        HVX_Vector a3 = Q6_Vb_vsub_VbVb(q2, q3);
        HVX_VectorPair p0 = Q6_Wh_vmpy_VbVb(a0, mb);
        HVX_VectorPair p2 = Q6_Wh_vmpy_VbVb(a2, mb);
        hmx_w8a8_fwht32_s12_from_i16_div4(Q6_Vh_vavg_VhVh_rnd(Q6_V_lo_W(p0), Q6_V_lo_W(p2)), Q6_Vh_vavg_VhVh_rnd(Q6_V_hi_W(p0), Q6_V_hi_W(p2)), &lo[4 * h + 0], &hi[4 * h + 0]);
        hmx_w8a8_fwht32_s12_from_i16_div4(Q6_Vh_vnavg_VhVh   (Q6_V_lo_W(p0), Q6_V_lo_W(p2)), Q6_Vh_vnavg_VhVh   (Q6_V_hi_W(p0), Q6_V_hi_W(p2)), &lo[4 * h + 2], &hi[4 * h + 2]);
        HVX_VectorPair p1 = Q6_Wh_vmpy_VbVb(a1, mb);
        HVX_VectorPair p3 = Q6_Wh_vmpy_VbVb(a3, mb);
        hmx_w8a8_fwht32_s12_from_i16_div4(Q6_Vh_vavg_VhVh_rnd(Q6_V_lo_W(p1), Q6_V_lo_W(p3)), Q6_Vh_vavg_VhVh_rnd(Q6_V_hi_W(p1), Q6_V_hi_W(p3)), &lo[4 * h + 1], &hi[4 * h + 1]);
        hmx_w8a8_fwht32_s12_from_i16_div4(Q6_Vh_vnavg_VhVh   (Q6_V_lo_W(p1), Q6_V_lo_W(p3)), Q6_Vh_vnavg_VhVh   (Q6_V_hi_W(p1), Q6_V_hi_W(p3)), &lo[4 * h + 3], &hi[4 * h + 3]);
    }
    hmx_w8a8_fwht32_s5_store(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7],
                             hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7],
                             tile_dst, v_sum_w, v_l1_w, 6);
}

// Stage 3 runs in exact int8 on {+/-7, +/-49, +/-63} with RS sign flip encoded in bit 3 of vlut32 index.
static __attribute__((always_inline)) inline void rescale_iq1_s_fwht32_tile_step(
        const HVX_Vector * restrict vptr,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_m_b0,
        HVX_Vector v_m_b1,
        HVX_Vector mask_03,
        HVX_Vector v_lut,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {
    const HVX_Vector v_hi = vptr[2];
    HVX_Vector lo[8], hi[8];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        HVX_Vector mb = (h == 0) ? v_m_b0 : v_m_b1;
        HVX_Vector c0 = Q6_V_vandor_VQR(unpack_q3_k_low2(vptr, 4 * h + 0, mask_03), Q6_Q_vand_VR(v_hi, 0x01010101u << (4 * h + 0)), 0x04040404);
        HVX_Vector c1 = Q6_V_vandor_VQR(unpack_q3_k_low2(vptr, 4 * h + 1, mask_03), Q6_Q_vand_VR(v_hi, 0x01010101u << (4 * h + 1)), 0x04040404);
        HVX_Vector c2 = Q6_V_vandor_VQR(unpack_q3_k_low2(vptr, 4 * h + 2, mask_03), Q6_Q_vand_VR(v_hi, 0x01010101u << (4 * h + 2)), 0x04040404);
        HVX_Vector c3 = Q6_V_vandor_VQR(unpack_q3_k_low2(vptr, 4 * h + 3, mask_03), Q6_Q_vand_VR(v_hi, 0x01010101u << (4 * h + 3)), 0x04040404);
        HVX_Vector q0 = Q6_Vb_vlut32_VbVbI(Q6_V_vor_VV(c0, Q6_V_vsplat_R((int32_t) hmx_w8a8_fwht32_rs_bit3[4 * h + 0])), v_lut, 0);
        HVX_Vector q1 = Q6_Vb_vlut32_VbVbI(Q6_V_vor_VV(c1, Q6_V_vsplat_R((int32_t) hmx_w8a8_fwht32_rs_bit3[4 * h + 1])), v_lut, 0);
        HVX_Vector q2 = Q6_Vb_vlut32_VbVbI(Q6_V_vor_VV(c2, Q6_V_vsplat_R((int32_t) hmx_w8a8_fwht32_rs_bit3[4 * h + 2])), v_lut, 0);
        HVX_Vector q3 = Q6_Vb_vlut32_VbVbI(Q6_V_vor_VV(c3, Q6_V_vsplat_R((int32_t) hmx_w8a8_fwht32_rs_bit3[4 * h + 3])), v_lut, 0);
        HVX_Vector a0 = Q6_Vb_vadd_VbVb(q0, q1);
        HVX_Vector a1 = Q6_Vb_vsub_VbVb(q0, q1);
        HVX_Vector a2 = Q6_Vb_vadd_VbVb(q2, q3);
        HVX_Vector a3 = Q6_Vb_vsub_VbVb(q2, q3);
        HVX_VectorPair p0 = Q6_Wh_vmpy_VbVb(a0, mb);
        HVX_VectorPair p2 = Q6_Wh_vmpy_VbVb(a2, mb);
        hmx_w8a8_fwht32_s12_from_i16_div4(Q6_Vh_vavg_VhVh_rnd(Q6_V_lo_W(p0), Q6_V_lo_W(p2)), Q6_Vh_vavg_VhVh_rnd(Q6_V_hi_W(p0), Q6_V_hi_W(p2)), &lo[4 * h + 0], &hi[4 * h + 0]);
        hmx_w8a8_fwht32_s12_from_i16_div4(Q6_Vh_vnavg_VhVh   (Q6_V_lo_W(p0), Q6_V_lo_W(p2)), Q6_Vh_vnavg_VhVh   (Q6_V_hi_W(p0), Q6_V_hi_W(p2)), &lo[4 * h + 2], &hi[4 * h + 2]);
        HVX_VectorPair p1 = Q6_Wh_vmpy_VbVb(a1, mb);
        HVX_VectorPair p3 = Q6_Wh_vmpy_VbVb(a3, mb);
        hmx_w8a8_fwht32_s12_from_i16_div4(Q6_Vh_vavg_VhVh_rnd(Q6_V_lo_W(p1), Q6_V_lo_W(p3)), Q6_Vh_vavg_VhVh_rnd(Q6_V_hi_W(p1), Q6_V_hi_W(p3)), &lo[4 * h + 1], &hi[4 * h + 1]);
        hmx_w8a8_fwht32_s12_from_i16_div4(Q6_Vh_vnavg_VhVh   (Q6_V_lo_W(p1), Q6_V_lo_W(p3)), Q6_Vh_vnavg_VhVh   (Q6_V_hi_W(p1), Q6_V_hi_W(p3)), &lo[4 * h + 3], &hi[4 * h + 3]);
    }
    hmx_w8a8_fwht32_s5_store(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7],
                             hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7],
                             tile_dst, v_sum_w, v_l1_w, 6);
}
#endif

static __attribute__((always_inline)) inline void rescale_lut3_tile_step(
        const HVX_Vector * restrict vptr,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_m_b0,
        HVX_Vector v_m_b1,
        HVX_Vector mask_03,
        HVX_Vector v_lut,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w,
        bool use_fwht,
        int fast_fwht_mode) {
#if __HVX_ARCH__ >= 79
    if (use_fwht && fast_fwht_mode == 1) {
        rescale_iq2_xs_fwht32_tile_step(vptr, tile_dst, v_m_b0, v_m_b1, mask_03, v_lut, v_sum_w, v_l1_w);
        return;
    }
    if (use_fwht && fast_fwht_mode == 2) {
        rescale_iq1_s_fwht32_tile_step(vptr, tile_dst, v_m_b0, v_m_b1, mask_03, v_lut, v_sum_w, v_l1_w);
        return;
    }
#else
    (void) fast_fwht_mode;
#endif
    HVX_Vector fwht_lo[8], fwht_hi[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector v_m_b4 = (i < 2) ? v_m_b0 : v_m_b1;
        HVX_Vector v_q0   = unpack_lut3_group(vptr, 2 * i + 0, mask_03, v_lut);
        HVX_Vector v_q1   = unpack_lut3_group(vptr, 2 * i + 1, mask_03, v_lut);
        hmx_w8a8_rescale_pair_wb_ex(v_q0, v_q1, v_m_b4, tile_dst, i, v_sum_w, v_l1_w, fwht_lo, fwht_hi, use_fwht);
    }
    if (use_fwht) {
        hmx_w8a8_fwht32_s345_store(fwht_lo, fwht_hi, tile_dst, v_sum_w, v_l1_w, 6);
    }
}

static __attribute__((always_inline)) inline void rescale_lut3_weight_superblock_common(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride,
        size_t tile_stride,
        const uint8_t * restrict lut_bytes,
        float scale_no_fwht,
        float scale_fwht,
        bool use_fwht,
        int fast_fwht_mode) {

    const HVX_Vector mask_03    = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_abs_mask = Q6_Vh_vsplat_R(0x7fff);
    const HVX_Vector v_lut      = *(const HVX_Vector *) lut_bytes;
    HVX_Vector v_max_sc = Q6_V_vzero();
    for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
        const uint8_t * tile_src = src_base + (size_t) kt * tile_stride;
        v_max_sc = Q6_Vhf_vmax_VhfVhf(v_max_sc, Q6_V_vand_VV(hvx_vmem(tile_src + 384), v_abs_mask));
    }
    v_max_sc = Q6_Vhf_vmax_VhfVhf(v_max_sc, Q6_V_vror_VR(v_max_sc, 64));

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();
    HVX_Vector v_max_sf;
#if __HVX_ARCH__ >= 81
    HVX_Vector v_inv127_sf, v_inv127_hf;
    if (hmx_w8a8_inv127_from_max_f16_ex(v_max_sc, &v_max_sf, &v_inv127_sf, &v_inv127_hf)) {
        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
            const HVX_Vector * vptr     = (const HVX_Vector *) (src_base + (size_t) kt * tile_stride);
            HVX_Vector       * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt * dst_tile_stride);
            HVX_Vector         v_m_b0, v_m_b1;
            hmx_w8a8_m_b4_pair_from_f16_vhf(vptr[3], v_inv127_hf, &v_m_b0, &v_m_b1);
            rescale_lut3_tile_step(vptr, tile_dst, v_m_b0, v_m_b1, mask_03, v_lut, &v_sum_w, &v_l1_w, use_fwht, fast_fwht_mode);
        }
    } else {
        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
            const HVX_Vector * vptr     = (const HVX_Vector *) (src_base + (size_t) kt * tile_stride);
            HVX_Vector       * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt * dst_tile_stride);
            HVX_Vector         v_m_b0, v_m_b1;
            hmx_w8a8_m_b4_pair_from_f16_sf(vptr[3], v_inv127_sf, &v_m_b0, &v_m_b1);
            rescale_lut3_tile_step(vptr, tile_dst, v_m_b0, v_m_b1, mask_03, v_lut, &v_sum_w, &v_l1_w, use_fwht, fast_fwht_mode);
        }
    }
#else
    HVX_Vector v_inv127_qf;
    hmx_w8a8_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);
    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
        const HVX_Vector * vptr     = (const HVX_Vector *) (src_base + (size_t) kt * tile_stride);
        HVX_Vector       * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt * dst_tile_stride);
        HVX_Vector         v_m_b0, v_m_b1;
        hmx_w8a8_m_b4_pair_from_f16(vptr[3], v_inv127_qf, &v_m_b0, &v_m_b1);
        rescale_lut3_tile_step(vptr, tile_dst, v_m_b0, v_m_b1, mask_03, v_lut, &v_sum_w, &v_l1_w, use_fwht, fast_fwht_mode);
    }
#endif

    hmx_w8a8_emit_scales_and_bias(v_max_sf, use_fwht ? scale_fwht : scale_no_fwht, v_sum_w, v_l1_w, dst_scales, bias_out);
}

static __attribute__((always_inline)) inline void rescale_iq2_xs_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride,
        bool use_fwht) {
    rescale_lut3_weight_superblock_common(
        src_base, dst_wt, dst_scales, bias_out, tiles_per_group, dst_tile_stride,
        htp_tensor_get_tile_padded_size(HTP_TYPE_IQ2_XS),
#if __HVX_ARCH__ >= 79
        use_fwht ? kvalues_iq2_fwht_lut : kvalues_iq2_w8a8_lut,
        (43.0f * 128.0f) / (127.0f * 127.0f), (43.0f * 16.0f) / (63.0f * 127.0f), use_fwht, 1);
#else
        kvalues_iq2_w8a8_lut,
        (43.0f * 128.0f) / (127.0f * 127.0f), (43.0f * 32.0f) / (127.0f * 127.0f), use_fwht, 0);
#endif
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_BOTH_ENTRIES(iq2_xs)

static __attribute__((always_inline)) inline void rescale_iq1_s_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride,
        bool use_fwht) {
    rescale_lut3_weight_superblock_common(
        src_base, dst_wt, dst_scales, bias_out, tiles_per_group, dst_tile_stride,
        htp_tensor_get_tile_padded_size(HTP_TYPE_IQ1_S),
#if __HVX_ARCH__ >= 79
        use_fwht ? kvalues_iq1_fwht_lut : kvalues_iq1_w8a8_lut,
        128.0f / (14.0f * 127.0f), 32.0f / (14.0f * 127.0f), use_fwht, 2);
#else
        kvalues_iq1_w8a8_lut,
        128.0f / (14.0f * 127.0f), 32.0f / (14.0f * 127.0f), use_fwht, 0);
#endif
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_BOTH_ENTRIES(iq1_s)

static __attribute__((always_inline)) inline void rescale_lut3_weight_subblock_range_common(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        size_t dst_tile_stride,
        size_t tile_stride,
        const uint8_t * restrict lut_bytes,
        uint32_t tiles_per_group,
        uint32_t kt_lo,
        uint32_t kt_hi,
        HVX_Vector * restrict max_sf_out,
        HVX_Vector * restrict sum_w_out,
        HVX_Vector * restrict l1_w_out,
        bool use_fwht,
        int fast_fwht_mode) {

    assert(kt_lo < kt_hi && kt_hi <= tiles_per_group);

    const HVX_Vector mask_03    = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_abs_mask = Q6_Vh_vsplat_R(0x7fff);
    const HVX_Vector v_lut      = *(const HVX_Vector *) lut_bytes;
    HVX_Vector v_max_sc = Q6_V_vzero();
    for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
        const uint8_t * tile_src = src_base + (size_t) kt * tile_stride;
        v_max_sc = Q6_Vhf_vmax_VhfVhf(v_max_sc, Q6_V_vand_VV(hvx_vmem(tile_src + 384), v_abs_mask));
    }
    v_max_sc = Q6_Vhf_vmax_VhfVhf(v_max_sc, Q6_V_vror_VR(v_max_sc, 64));

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();
    HVX_Vector v_max_sf;
#if __HVX_ARCH__ >= 81
    HVX_Vector v_inv127_sf, v_inv127_hf;
    const bool use_vhf = hmx_w8a8_inv127_from_max_f16_ex(v_max_sc, &v_max_sf, &v_inv127_sf, &v_inv127_hf);
#else
    HVX_Vector v_inv127_qf;
    hmx_w8a8_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);
#endif

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = kt_lo; kt < kt_hi; ++kt) {
        const HVX_Vector * vptr     = (const HVX_Vector *) (src_base + (size_t) kt * tile_stride);
        HVX_Vector       * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt * dst_tile_stride);
        HVX_Vector         v_m_b0, v_m_b1;
#if __HVX_ARCH__ >= 81
        if (use_vhf) {
            hmx_w8a8_m_b4_pair_from_f16_vhf(vptr[3], v_inv127_hf, &v_m_b0, &v_m_b1);
        } else {
            hmx_w8a8_m_b4_pair_from_f16_sf(vptr[3], v_inv127_sf, &v_m_b0, &v_m_b1);
        }
#else
        hmx_w8a8_m_b4_pair_from_f16(vptr[3], v_inv127_qf, &v_m_b0, &v_m_b1);
#endif
        rescale_lut3_tile_step(vptr, tile_dst, v_m_b0, v_m_b1, mask_03, v_lut, &v_sum_w, &v_l1_w, use_fwht, fast_fwht_mode);
    }

    *max_sf_out = v_max_sf;
    *sum_w_out  = v_sum_w;
    *l1_w_out   = v_l1_w;
}

static __attribute__((always_inline)) inline void rescale_iq2_xs_weight_subblock_range_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        size_t dst_tile_stride,
        uint32_t tiles_per_group,
        uint32_t kt_lo,
        uint32_t kt_hi,
        HVX_Vector * restrict max_sf_out,
        HVX_Vector * restrict sum_w_out,
        HVX_Vector * restrict l1_w_out,
        bool use_fwht) {
    rescale_lut3_weight_subblock_range_common(
        src_base, dst_wt, dst_tile_stride, htp_tensor_get_tile_padded_size(HTP_TYPE_IQ2_XS),
#if __HVX_ARCH__ >= 79
        use_fwht ? kvalues_iq2_fwht_lut : kvalues_iq2_w8a8_lut,
        tiles_per_group, kt_lo, kt_hi, max_sf_out, sum_w_out, l1_w_out, use_fwht, 1);
#else
        kvalues_iq2_w8a8_lut,
        tiles_per_group, kt_lo, kt_hi, max_sf_out, sum_w_out, l1_w_out, use_fwht, 0);
#endif
}
DEFINE_RESCALE_WEIGHT_SUBBLOCK_BOTH_ENTRIES(iq2_xs)

static __attribute__((always_inline)) inline void rescale_iq1_s_weight_subblock_range_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        size_t dst_tile_stride,
        uint32_t tiles_per_group,
        uint32_t kt_lo,
        uint32_t kt_hi,
        HVX_Vector * restrict max_sf_out,
        HVX_Vector * restrict sum_w_out,
        HVX_Vector * restrict l1_w_out,
        bool use_fwht) {
    rescale_lut3_weight_subblock_range_common(
        src_base, dst_wt, dst_tile_stride, htp_tensor_get_tile_padded_size(HTP_TYPE_IQ1_S),
#if __HVX_ARCH__ >= 79
        use_fwht ? kvalues_iq1_fwht_lut : kvalues_iq1_w8a8_lut,
        tiles_per_group, kt_lo, kt_hi, max_sf_out, sum_w_out, l1_w_out, use_fwht, 2);
#else
        kvalues_iq1_w8a8_lut,
        tiles_per_group, kt_lo, kt_hi, max_sf_out, sum_w_out, l1_w_out, use_fwht, 0);
#endif
}
DEFINE_RESCALE_WEIGHT_SUBBLOCK_BOTH_ENTRIES(iq1_s)

// Direct (q - 32) << 2 unpack for Q6_K: fuses hi-bit shift and << 2 into one shift per nibble/hi-pair.
static inline HVX_Vector unpack_q6_k_group_shl2_s8(
        const HVX_Vector * restrict vptr,
        int g,
        HVX_Vector mask_3c,
        HVX_Vector mask_c0,
        HVX_Vector sign_80) {
    HVX_Vector v_lo = (g & 1) ? Q6_V_vand_VV(Q6_Vub_vlsr_VubR(vptr[g >> 1], 2), mask_3c)
                              : Q6_V_vand_VV(Q6_Vh_vasl_VhR(vptr[g >> 1], 2), mask_3c);
    HVX_Vector v_hr = vptr[4 + (g >> 2)];
    HVX_Vector v_hi;
    switch (g & 3) {
        case 0:  v_hi = Q6_V_vand_VV(Q6_Vh_vasl_VhR(v_hr, 6), mask_c0); break;
        case 1:  v_hi = Q6_V_vand_VV(Q6_Vh_vasl_VhR(v_hr, 4), mask_c0); break;
        case 2:  v_hi = Q6_V_vand_VV(Q6_Vh_vasl_VhR(v_hr, 2), mask_c0); break;
        default: v_hi = Q6_V_vand_VV(v_hr, mask_c0); break;
    }
    return Q6_V_vor_VV(v_lo, Q6_V_vxor_VV(v_hi, sign_80));
}

static __attribute__((always_inline)) inline void rescale_q6_k_tile_step(
        const HVX_Vector * restrict vptr,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_m_b0,
        HVX_Vector v_m_b1,
        HVX_Vector mask_3c,
        HVX_Vector mask_c0,
        HVX_Vector sign_80,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w,
        bool use_fwht) {
    if (!use_fwht) {
#if __HVX_ARCH__ >= 79
        (void) mask_3c; (void) mask_c0; (void) sign_80;
        // Direct (q - 32) in [-32, +31] with vasr(..., 5) avoids << 2 and xor 0x80.
        const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
        const HVX_Vector mask_30 = Q6_Vb_vsplat_R(0x30);
        const HVX_Vector v_32    = Q6_Vb_vsplat_R(32);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            HVX_Vector v_m_b4 = (h == 0) ? v_m_b0 : v_m_b1;
            HVX_Vector v_hr   = vptr[4 + h];
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                int        i   = 2 * h + k;
                HVX_Vector vql = vptr[i];
                HVX_Vector lo0 = Q6_V_vand_VV(vql, mask_0f);
                HVX_Vector lo1 = Q6_Vub_vlsr_VubR(vql, 4);
                HVX_Vector hi0 = k ? Q6_V_vand_VV(v_hr, mask_30)                    : Q6_V_vand_VV(Q6_Vh_vasl_VhR(v_hr, 4), mask_30);
                HVX_Vector hi1 = k ? Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_hr, 2), mask_30) : Q6_V_vand_VV(Q6_Vh_vasl_VhR(v_hr, 2), mask_30);
                HVX_Vector q0  = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(lo0, hi0), v_32);
                HVX_Vector q1  = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(lo1, hi1), v_32);
                hmx_w8a8_rescale_pair_wb_shift(q0, q1, v_m_b4, tile_dst, i, v_sum_w, v_l1_w, 5);
            }
        }
#else
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            HVX_Vector v_m_b4 = (i < 2) ? v_m_b0 : v_m_b1;
            HVX_Vector v_q0   = unpack_q6_k_group_shl2_s8(vptr, 2 * i + 0, mask_3c, mask_c0, sign_80);
            HVX_Vector v_q1   = unpack_q6_k_group_shl2_s8(vptr, 2 * i + 1, mask_3c, mask_c0, sign_80);
            hmx_w8a8_rescale_pair_wb(v_q0, v_q1, v_m_b4, tile_dst, i, v_sum_w, v_l1_w);
        }
#endif
        return;
    }

#if __HVX_ARCH__ >= 79
    // Run stages 1-2 in exact int8 on rs*(q - 32) in [-32, +31], scale by v_m_b0/v_m_b1, then halve at int16 stages 3-4 via vavg/vnavg (eliminates 16 v_q15 muls with zero pre-scale bias).
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector mask_30 = Q6_Vb_vsplat_R(0x30);
    const HVX_Vector v_32    = Q6_Vb_vsplat_R(32);
    const HVX_Vector v_xa    = Q6_V_vsplat_R(0xff000000u);
    const HVX_Vector v_xb    = Q6_V_vsplat_R(0x00ff0000u);
    const HVX_Vector v_z     = Q6_V_vzero();

    HVX_Vector lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3;
    {
        HVX_Vector v_hr = vptr[4];
        {
            HVX_Vector vql = vptr[0];
            HVX_Vector q0  = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_V_vand_VV(vql, mask_0f), Q6_V_vand_VV(Q6_Vh_vasl_VhR(v_hr, 4), mask_30)), v_32);
            HVX_Vector q1  = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_Vub_vlsr_VubR(vql, 4),  Q6_V_vand_VV(Q6_Vh_vasl_VhR(v_hr, 2), mask_30)), v_32);
            q0             = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(q0, v_xa), v_xa);
            q1             = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(q1, v_xb), v_xb);
            HVX_VectorPair p  = hvx_fwht_i8_stage_pair_sat(q0, q1, 1);
            p                 = hvx_fwht_i8_stage_pair_sat(Q6_V_lo_W(p), Q6_V_hi_W(p), 2);
            HVX_VectorPair m0 = Q6_Wh_vmpy_VbVb(Q6_V_lo_W(p), v_m_b0);
            HVX_VectorPair m1 = Q6_Wh_vmpy_VbVb(Q6_V_hi_W(p), v_m_b0);
            lo0 = Q6_Vh_vavg_VhVh_rnd(Q6_V_lo_W(m0), Q6_V_lo_W(m1));
            lo1 = Q6_Vh_vnavg_VhVh(Q6_V_lo_W(m0), Q6_V_lo_W(m1));
            hi0 = Q6_Vh_vavg_VhVh_rnd(Q6_V_hi_W(m0), Q6_V_hi_W(m1));
            hi1 = Q6_Vh_vnavg_VhVh(Q6_V_hi_W(m0), Q6_V_hi_W(m1));
        }
        {
            HVX_Vector vql = vptr[1];
            HVX_Vector q0  = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_V_vand_VV(vql, mask_0f), Q6_V_vand_VV(v_hr, mask_30)), v_32);
            HVX_Vector q1  = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_Vub_vlsr_VubR(vql, 4),  Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_hr, 2), mask_30)), v_32);
            q0             = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(q0, v_xa), v_xa);
            q1             = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(q1, v_xb), v_xb);
            HVX_VectorPair p  = hvx_fwht_i8_stage_pair_sat(q0, q1, 1);
            p                 = hvx_fwht_i8_stage_pair_sat(Q6_V_lo_W(p), Q6_V_hi_W(p), 2);
            HVX_VectorPair m0 = Q6_Wh_vmpy_VbVb(Q6_V_lo_W(p), v_m_b0);
            HVX_VectorPair m1 = Q6_Wh_vmpy_VbVb(Q6_V_hi_W(p), v_m_b0);
            lo2 = Q6_Vh_vnavg_VhVh(Q6_V_lo_W(m0), Q6_V_lo_W(m1));
            lo3 = Q6_Vh_vavg_VhVh_rnd(Q6_V_lo_W(m0), Q6_V_lo_W(m1));
            hi2 = Q6_Vh_vnavg_VhVh(Q6_V_hi_W(m0), Q6_V_hi_W(m1));
            hi3 = Q6_Vh_vavg_VhVh_rnd(Q6_V_hi_W(m0), Q6_V_hi_W(m1));
        }
        { HVX_Vector x = lo0, y = lo2; lo0 = Q6_Vh_vavg_VhVh_rnd(x, y); lo2 = Q6_Vh_vnavg_VhVh(x, y); }
        { HVX_Vector x = lo1, y = lo3; lo1 = Q6_Vh_vavg_VhVh_rnd(x, y); lo3 = Q6_Vh_vnavg_VhVh(x, y); }
        { HVX_Vector x = hi0, y = hi2; hi0 = Q6_Vh_vavg_VhVh_rnd(x, y); hi2 = Q6_Vh_vnavg_VhVh(x, y); }
        { HVX_Vector x = hi1, y = hi3; hi1 = Q6_Vh_vavg_VhVh_rnd(x, y); hi3 = Q6_Vh_vnavg_VhVh(x, y); }
    }
    HVX_Vector lo4, lo5, lo6, lo7, hi4, hi5, hi6, hi7;
    {
        HVX_Vector v_hr = vptr[5];
        {
            HVX_Vector vql = vptr[2];
            HVX_Vector q0  = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_V_vand_VV(vql, mask_0f), Q6_V_vand_VV(Q6_Vh_vasl_VhR(v_hr, 4), mask_30)), v_32);
            HVX_Vector q1  = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_Vub_vlsr_VubR(vql, 4),  Q6_V_vand_VV(Q6_Vh_vasl_VhR(v_hr, 2), mask_30)), v_32);
            q0             = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(q0, v_xa), v_xa);
            q1             = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(q1, v_xb), v_xb);
            HVX_VectorPair p  = hvx_fwht_i8_stage_pair_sat(q0, q1, 1);
            p                 = hvx_fwht_i8_stage_pair_sat(Q6_V_lo_W(p), Q6_V_hi_W(p), 2);
            HVX_VectorPair m0 = Q6_Wh_vmpy_VbVb(Q6_V_lo_W(p), v_m_b1);
            HVX_VectorPair m1 = Q6_Wh_vmpy_VbVb(Q6_V_hi_W(p), v_m_b1);
            lo4 = Q6_Vh_vavg_VhVh_rnd(Q6_V_lo_W(m0), Q6_V_lo_W(m1));
            lo5 = Q6_Vh_vnavg_VhVh(Q6_V_lo_W(m0), Q6_V_lo_W(m1));
            hi4 = Q6_Vh_vavg_VhVh_rnd(Q6_V_hi_W(m0), Q6_V_hi_W(m1));
            hi5 = Q6_Vh_vnavg_VhVh(Q6_V_hi_W(m0), Q6_V_hi_W(m1));
        }
        {
            HVX_Vector vql = vptr[3];
            HVX_Vector q0  = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_V_vand_VV(vql, mask_0f), Q6_V_vand_VV(v_hr, mask_30)), v_32);
            HVX_Vector q1  = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_Vub_vlsr_VubR(vql, 4),  Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_hr, 2), mask_30)), v_32);
            q0             = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(q0, v_xa), v_xa);
            q1             = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(q1, v_xb), v_xb);
            HVX_VectorPair p  = hvx_fwht_i8_stage_pair_sat(q0, q1, 1);
            p                 = hvx_fwht_i8_stage_pair_sat(Q6_V_lo_W(p), Q6_V_hi_W(p), 2);
            HVX_VectorPair m0 = Q6_Wh_vmpy_VbVb(Q6_Vb_vsub_VbVb_sat(v_z, Q6_V_lo_W(p)), v_m_b1);
            HVX_VectorPair m1 = Q6_Wh_vmpy_VbVb(Q6_V_hi_W(p), v_m_b1);
            lo6 = Q6_Vh_vavg_VhVh_rnd(Q6_V_lo_W(m0), Q6_V_lo_W(m1));
            lo7 = Q6_Vh_vnavg_VhVh(Q6_V_lo_W(m0), Q6_V_lo_W(m1));
            hi6 = Q6_Vh_vavg_VhVh_rnd(Q6_V_hi_W(m0), Q6_V_hi_W(m1));
            hi7 = Q6_Vh_vnavg_VhVh(Q6_V_hi_W(m0), Q6_V_hi_W(m1));
        }
        { HVX_Vector x = lo4, y = lo6; lo4 = Q6_Vh_vavg_VhVh_rnd(x, y); lo6 = Q6_Vh_vnavg_VhVh(x, y); }
        { HVX_Vector x = lo5, y = lo7; lo5 = Q6_Vh_vavg_VhVh_rnd(x, y); lo7 = Q6_Vh_vnavg_VhVh(x, y); }
        { HVX_Vector x = hi4, y = hi6; hi4 = Q6_Vh_vavg_VhVh_rnd(x, y); hi6 = Q6_Vh_vnavg_VhVh(x, y); }
        { HVX_Vector x = hi5, y = hi7; hi5 = Q6_Vh_vavg_VhVh_rnd(x, y); hi7 = Q6_Vh_vnavg_VhVh(x, y); }
    }
    hmx_w8a8_fwht32_s5_store(lo0, lo1, lo2, lo3, lo4, lo5, lo6, lo7, hi0, hi1, hi2, hi3, hi4, hi5, hi6, hi7, tile_dst, v_sum_w, v_l1_w, 6);
#else
    const HVX_Vector v_xa  = Q6_V_vsplat_R(0xff000000u);
    const HVX_Vector v_xb  = Q6_V_vsplat_R(0x00ff0000u);
    const HVX_Vector v_z   = Q6_V_vzero();
    const HVX_Vector v_m0a = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(v_m_b0, v_xa), v_xa);
    const HVX_Vector v_m0b = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(v_m_b0, v_xb), v_xb);
    const HVX_Vector v_m1a = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(v_m_b1, v_xa), v_xa);
    const HVX_Vector v_m1b = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(v_m_b1, v_xb), v_xb);
    const HVX_Vector v_r8  = Q6_Vh_vsplat_R(8);
    const HVX_Vector v_r7  = Q6_Vh_vsplat_R(7);

    HVX_Vector fwht_lo[8], fwht_hi[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector     m0   = (i < 2) ? v_m0a : ((i == 2) ? v_m1a : Q6_Vb_vsub_VbVb(v_z, v_m1a));
        HVX_Vector     m1   = (i == 0) ? v_m0b : ((i == 1) ? Q6_Vb_vsub_VbVb(v_z, v_m0b) : v_m1b);
        HVX_Vector     v_q0 = unpack_q6_k_group_shl2_s8(vptr, 2 * i + 0, mask_3c, mask_c0, sign_80);
        HVX_Vector     v_q1 = unpack_q6_k_group_shl2_s8(vptr, 2 * i + 1, mask_3c, mask_c0, sign_80);
        HVX_VectorPair vp0  = Q6_Wh_vmpyacc_WhVbVb(Q6_W_vcombine_VV(v_r8, v_r8), v_q0, m0);
        HVX_VectorPair vp1  = Q6_Wh_vmpyacc_WhVbVb(Q6_W_vcombine_VV(v_r7, v_r7), v_q1, m1);
        hmx_w8a8_fwht32_s12_from_i16(
            Q6_Vh_vasr_VhR(Q6_V_lo_W(vp0), 4), Q6_Vh_vasr_VhR(Q6_V_hi_W(vp0), 4),
            &fwht_lo[2 * i + 0], &fwht_hi[2 * i + 0]);
        hmx_w8a8_fwht32_s12_from_i16(
            Q6_Vh_vasr_VhR(Q6_V_lo_W(vp1), 4), Q6_Vh_vasr_VhR(Q6_V_hi_W(vp1), 4),
            &fwht_lo[2 * i + 1], &fwht_hi[2 * i + 1]);
    }
    hmx_w8a8_fwht32_s345_store(fwht_lo, fwht_hi, tile_dst, v_sum_w, v_l1_w, 6);
#endif
}

static __attribute__((always_inline)) inline void rescale_q6_k_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride,
        bool use_fwht) {

    const size_t     tile_stride = htp_tensor_get_tile_padded_size(HTP_TYPE_Q6_K);
    const HVX_Vector mask_3c     = Q6_Vb_vsplat_R(0x3C);
    const HVX_Vector mask_c0     = Q6_Vb_vsplat_R(0xC0);
    const HVX_Vector sign_80     = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_abs_mask  = Q6_Vh_vsplat_R(0x7fff);
    HVX_Vector v_max_sc = Q6_V_vzero();
    for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
        const uint8_t * tile_src = src_base + (size_t) kt * tile_stride;
        v_max_sc = Q6_Vhf_vmax_VhfVhf(v_max_sc, Q6_V_vand_VV(hvx_vmem(tile_src + 768), v_abs_mask));
    }
    v_max_sc = Q6_Vhf_vmax_VhfVhf(v_max_sc, Q6_V_vror_VR(v_max_sc, 64));

    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();
    HVX_Vector v_max_sf;
#if __HVX_ARCH__ >= 81
    HVX_Vector v_inv127_sf, v_inv127_hf;
    if (hmx_w8a8_inv127_from_max_f16_ex(v_max_sc, &v_max_sf, &v_inv127_sf, &v_inv127_hf)) {
        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
            const HVX_Vector * vptr     = (const HVX_Vector *) (src_base + (size_t) kt * tile_stride);
            HVX_Vector       * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt * dst_tile_stride);
            HVX_Vector         v_m_b0, v_m_b1;
            hmx_w8a8_m_b4_pair_from_f16_vhf(vptr[6], v_inv127_hf, &v_m_b0, &v_m_b1);
            rescale_q6_k_tile_step(vptr, tile_dst, v_m_b0, v_m_b1, mask_3c, mask_c0, sign_80, &v_sum_w, &v_l1_w, use_fwht);
        }
    } else {
        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
            const HVX_Vector * vptr     = (const HVX_Vector *) (src_base + (size_t) kt * tile_stride);
            HVX_Vector       * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt * dst_tile_stride);
            HVX_Vector         v_m_b0, v_m_b1;
            hmx_w8a8_m_b4_pair_from_f16_sf(vptr[6], v_inv127_sf, &v_m_b0, &v_m_b1);
            rescale_q6_k_tile_step(vptr, tile_dst, v_m_b0, v_m_b1, mask_3c, mask_c0, sign_80, &v_sum_w, &v_l1_w, use_fwht);
        }
    }
#else
    HVX_Vector v_inv127_qf;
    hmx_w8a8_inv127_from_max_f16(v_max_sc, &v_max_sf, &v_inv127_qf);
    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
        const HVX_Vector * vptr     = (const HVX_Vector *) (src_base + (size_t) kt * tile_stride);
        HVX_Vector       * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt * dst_tile_stride);
        HVX_Vector         v_m_b0, v_m_b1;
        hmx_w8a8_m_b4_pair_from_f16(vptr[6], v_inv127_qf, &v_m_b0, &v_m_b1);
        rescale_q6_k_tile_step(vptr, tile_dst, v_m_b0, v_m_b1, mask_3c, mask_c0, sign_80, &v_sum_w, &v_l1_w, use_fwht);
    }
#endif

    hmx_w8a8_emit_scales_and_bias(v_max_sf, use_fwht ? (8.0f / 127.0f) : (32.0f / 127.0f), v_sum_w, v_l1_w, dst_scales, bias_out);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_BOTH_ENTRIES(q6_k)

static __attribute__((always_inline)) inline void hmx_w8a8_pack_q6_pair(
        HVX_Vector v_hi0,
        HVX_Vector v_lo0,
        HVX_Vector v_hi1,
        HVX_Vector v_lo1,
        HVX_Vector * restrict v_W0_out,
        HVX_Vector * restrict v_W1_out) {
#if __HVX_ARCH__ >= 79
    *v_W0_out = Q6_Vb_vasr_VhVhR_rnd_sat(v_hi0, v_lo0, 6);
    *v_W1_out = Q6_Vb_vasr_VhVhR_rnd_sat(v_hi1, v_lo1, 6);
#else
    *v_W0_out = Q6_Vb_vround_VhVh_sat(Q6_Vh_vasl_VhR(v_hi0, 2), Q6_Vh_vasl_VhR(v_lo0, 2));
    *v_W1_out = Q6_Vb_vround_VhVh_sat(Q6_Vh_vasl_VhR(v_hi1, 2), Q6_Vh_vasl_VhR(v_lo1, 2));
#endif
}

static __attribute__((always_inline)) inline void hmx_w8a8_store_or_fwht32_q6_pair(
        HVX_Vector v_p0_e,
        HVX_Vector v_p0_o,
        HVX_Vector v_p1_e,
        HVX_Vector v_p1_o,
        HVX_Vector * restrict tile_dst,
        int pair_idx,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w,
        HVX_Vector fwht_lo[8],
        HVX_Vector fwht_hi[8],
        bool use_fwht) {
    if (!use_fwht) {
        HVX_Vector v_W0, v_W1;
        hmx_w8a8_pack_q6_pair(v_p0_o, v_p0_e, v_p1_o, v_p1_e, &v_W0, &v_W1);
        hmx_w8a8_store_and_accum_pair(tile_dst, pair_idx, v_W0, v_W1, v_sum_w, v_l1_w);
        return;
    }
    // Keep 3 fractional bits (Q6 -> Q3 in [-1016, +1016]) through FWHT-32 to avoid double rounding.
    const HVX_Vector v_r4 = Q6_Vh_vsplat_R(4);
    const HVX_Vector v_r3 = Q6_Vh_vsplat_R(3);
    HVX_Vector v_xe0 = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor_h_even[2 * pair_idx + 0]);
    HVX_Vector v_xo0 = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor_h_odd[2 * pair_idx + 0]);
    HVX_Vector v_xe1 = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor_h_even[2 * pair_idx + 1]);
    HVX_Vector v_xo1 = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor_h_odd[2 * pair_idx + 1]);
    HVX_Vector lo0   = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(v_p0_e, v_r4), 3);
    HVX_Vector hi0   = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(v_p0_o, v_r4), 3);
    HVX_Vector lo1   = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(v_p1_e, v_r3), 3);
    HVX_Vector hi1   = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(v_p1_o, v_r3), 3);
    lo0 = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(lo0, v_xe0), v_xe0);
    hi0 = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(hi0, v_xo0), v_xo0);
    lo1 = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(lo1, v_xe1), v_xe1);
    hi1 = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(hi1, v_xo1), v_xo1);
    hmx_w8a8_fwht32_s12_from_i16(lo0, hi0, &fwht_lo[2 * pair_idx + 0], &fwht_hi[2 * pair_idx + 0]);
    hmx_w8a8_fwht32_s12_from_i16(lo1, hi1, &fwht_lo[2 * pair_idx + 1], &fwht_hi[2 * pair_idx + 1]);
}

#if __HVX_ARCH__ >= 79
static inline HVX_Vector hmx_w8a8_asym_update_wmax_sf(
        HVX_Vector v_wmax_sf,
        HVX_Vector vd_sf,
        HVX_Vector vm_sf,
        HVX_Vector v_qmax_sf) {

    const HVX_Vector v_abs_mask_sf = Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector v_end               = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vd_sf, v_qmax_sf), vm_sf));
    HVX_Vector v_ext0              = Q6_V_vand_VV(vm_sf, v_abs_mask_sf);
    HVX_Vector v_ext1              = Q6_V_vand_VV(v_end, v_abs_mask_sf);
    return Q6_Vsf_vmax_VsfVsf(v_wmax_sf, Q6_Vsf_vmax_VsfVsf(v_ext0, v_ext1));
}

static inline void hmx_w8a8_asym_alpha_beta_sf(
        HVX_Vector vd_sf,
        HVX_Vector vm_sf,
        HVX_Vector v_scale_q6_sf,
        HVX_Vector * restrict v_alpha_h_out,
        HVX_Vector * restrict v_beta_h_out) {

    HVX_Vector v_a_bias = hvx_vec_i32_from_qf32_rnd(Q6_Vqf32_vmpy_VsfVsf(vd_sf, v_scale_q6_sf));
    HVX_Vector v_b_bias = hvx_vec_i32_from_qf32_rnd(Q6_Vqf32_vmpy_VsfVsf(vm_sf, v_scale_q6_sf));
    *v_alpha_h_out      = Q6_Vh_vshuffe_VhVh(v_a_bias, v_a_bias);
    *v_beta_h_out       = Q6_Vh_vshuffe_VhVh(v_b_bias, v_b_bias);
}

// Center Q3 beta by half_qmax * (alpha_exact - round(alpha_exact)) to halve worst-case Q3 rounding error.
static inline void hmx_w8a8_asym_alpha_beta_q3_sf(
        HVX_Vector vd_sf,
        HVX_Vector vm_sf,
        HVX_Vector v_scale_q3_sf,
        HVX_Vector v_half_qmax_sf,
        HVX_Vector * restrict v_alpha_h_out,
        HVX_Vector * restrict v_beta_h_out) {

    HVX_Vector v_a_qf   = Q6_Vqf32_vmpy_VsfVsf(vd_sf, v_scale_q3_sf);
    HVX_Vector v_a_i32  = hvx_vec_i32_from_qf32_rnd(v_a_qf);
    HVX_Vector v_a_err  = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_equals_Vqf32(v_a_qf), Q6_Vsf_equals_Vw(v_a_i32));
    HVX_Vector v_b_qf   = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vm_sf, v_scale_q3_sf),
                                                   Q6_Vqf32_vmpy_VsfVsf(v_a_err, v_half_qmax_sf));
    HVX_Vector v_b_i32  = hvx_vec_i32_from_qf32_rnd(v_b_qf);
    *v_alpha_h_out      = Q6_Vh_vshuffe_VhVh(v_a_i32, v_a_i32);
    *v_beta_h_out       = Q6_Vh_vshuffe_VhVh(v_b_i32, v_b_i32);
}
#else
static inline HVX_Vector hmx_w8a8_asym_update_wmax_qf(
        HVX_Vector v_wmax_sf,
        HVX_Vector vd_qf,
        HVX_Vector vm_qf,
        HVX_Vector v_qmax_qf) {

    const HVX_Vector v_abs_mask_sf = Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector vm_sf               = Q6_Vsf_equals_Vqf32(vm_qf);
    HVX_Vector v_end               = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(vd_qf, v_qmax_qf), vm_qf));
    HVX_Vector v_ext0              = Q6_V_vand_VV(vm_sf, v_abs_mask_sf);
    HVX_Vector v_ext1              = Q6_V_vand_VV(v_end, v_abs_mask_sf);
    return Q6_Vsf_vmax_VsfVsf(v_wmax_sf, Q6_Vsf_vmax_VsfVsf(v_ext0, v_ext1));
}

static inline void hmx_w8a8_asym_alpha_beta_wb(
        HVX_Vector vd_qf,
        HVX_Vector vm_qf,
        HVX_Vector v_scale_q6_qf,
        HVX_Vector * restrict v_alpha_h_out,
        HVX_Vector * restrict v_beta_h_out) {

    HVX_Vector v_a_bias      = hvx_vec_i32_from_qf32_rnd(Q6_Vqf32_vmpy_Vqf32Vqf32(vd_qf, v_scale_q6_qf));
    HVX_Vector v_b_bias      = hvx_vec_i32_from_qf32_rnd(Q6_Vqf32_vmpy_Vqf32Vqf32(vm_qf, v_scale_q6_qf));
    *v_alpha_h_out           = Q6_Vh_vshuffe_VhVh(v_a_bias, v_a_bias);
    *v_beta_h_out            = Q6_Vh_vshuffe_VhVh(v_b_bias, v_b_bias);
}
#endif

static __attribute__((always_inline)) inline void hmx_w8a8_rescale_asym_pair_wb_ex(
        HVX_Vector v_q0,
        HVX_Vector v_q1,
        HVX_Vector v_alpha_h,
        HVX_Vector v_beta_h,
        HVX_Vector * restrict tile_dst,
        int pair_idx,
        HVX_Vector * restrict v_sum0,
        HVX_Vector * restrict v_sum1,
        HVX_Vector * restrict v_l1_0,
        HVX_Vector * restrict v_l1_1,
        HVX_Vector fwht_lo[8],
        HVX_Vector fwht_hi[8],
        bool use_fwht) {

    // v_q0, v_q1 hold unsigned byte quants (0..31); split even/odd bytes without multiply slots.
    const HVX_Vector mask_00ff = Q6_Vh_vsplat_R(0x00FF);
    HVX_Vector v_p0_e          = Q6_Vh_vmpyiacc_VhVhVh(v_beta_h, Q6_V_vand_VV(v_q0, mask_00ff), v_alpha_h);
    HVX_Vector v_p0_o          = Q6_Vh_vmpyiacc_VhVhVh(v_beta_h, Q6_Vuh_vlsr_VuhR(v_q0, 8),     v_alpha_h);
    HVX_Vector v_p1_e          = Q6_Vh_vmpyiacc_VhVhVh(v_beta_h, Q6_V_vand_VV(v_q1, mask_00ff), v_alpha_h);
    HVX_Vector v_p1_o          = Q6_Vh_vmpyiacc_VhVhVh(v_beta_h, Q6_Vuh_vlsr_VuhR(v_q1, 8),     v_alpha_h);
    if (!use_fwht) {
        const HVX_Vector v_ones_s8 = Q6_Vb_vsplat_R(1);
        (void) v_l1_1;
        HVX_Vector v_W0, v_W1;
        hmx_w8a8_pack_q6_pair(v_p0_o, v_p0_e, v_p1_o, v_p1_e, &v_W0, &v_W1);
        tile_dst[2 * pair_idx + 0] = v_W0;
        tile_dst[2 * pair_idx + 1] = v_W1;
        // Asymmetric non-FWHT weights are in [-127, 127], so |W0| + |W1| <= 254 fits in uint8.
        HVX_Vector v_abs_sum = Q6_Vb_vadd_VbVb(Q6_Vb_vabs_Vb(v_W0), Q6_Vb_vabs_Vb(v_W1));
        *v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(*v_sum0, v_W0, v_ones_s8);
        *v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(*v_sum1, v_W1, v_ones_s8);
        *v_l1_0 = Q6_Vw_vrmpyacc_VwVubVb(*v_l1_0, v_abs_sum, v_ones_s8);
        return;
    }
    hmx_w8a8_store_or_fwht32_q6_pair(v_p0_e, v_p0_o, v_p1_e, v_p1_o, tile_dst, pair_idx, v_sum0, v_l1_0, fwht_lo, fwht_hi, true);
}

static inline void hmx_w8a8_iq2xxs_decode_pair(
        HVX_Vector v_c2,
        HVX_Vector v_sgn,
        int l,
        HVX_Vector v_nib_lut,
        HVX_Vector * restrict v_w0_out,
        HVX_Vector * restrict v_w1_out) {

    const HVX_Vector v_zero     = Q6_V_vzero();
    const HVX_Vector v_one      = Q6_V_vsplat_R(1);
    const HVX_Vector v_sgn_mask = Q6_V_vsplat_R(IQ2XXS_SIGN_MASK);

    HVX_Vector v_s7     = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_sgn, IQ2XXS_SIGN_BITS * l), v_sgn_mask);
    HVX_Vector v_t      = Q6_Vh_vpopcount_Vh(v_s7);
    HVX_Vector v_s      = Q6_V_vor_VV(v_s7, Q6_Vw_vasl_VwR(Q6_V_vand_VV(v_t, v_one), IQ2XXS_PARITY_SHIFT));
    HVX_Vector v_s16    = Q6_V_vor_VV(v_s, Q6_Vw_vasl_VwR(v_s, 8));
    HVX_Vector v_rep    = Q6_V_vor_VV(v_s16, Q6_Vw_vasl_VwR(v_s16, 16));
    HVX_VectorPred q_lo = Q6_Q_vand_VR(v_rep, IQ2XXS_SIGN_PRED_LO);
    HVX_VectorPred q_hi = Q6_Q_vand_VR(v_rep, IQ2XXS_SIGN_PRED_HI);

    HVX_Vector v_d      = (l & 1) ? Q6_Vh_vshuffo_VhVh(v_c2, v_c2) : Q6_Vh_vshuffe_VhVh(v_c2, v_c2);
    HVX_Vector v_n      = Q6_V_vor_VV(Q6_V_vand_VV(v_d, Q6_V_vsplat_R(IQ2XXS_NIB_LO_MASK)),
                                      Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_d, 4), Q6_V_vsplat_R(IQ2XXS_NIB_HI_MASK)));
    HVX_VectorPair p_g  = Q6_Wh_vlut16_VbVhR(v_n, v_nib_lut, 0);
    HVX_Vector v_g0     = Q6_V_lo_W(p_g);
    HVX_Vector v_g1     = Q6_V_hi_W(p_g);

    *v_w0_out = Q6_V_vmux_QVV(q_lo, Q6_Vb_vsub_VbVb(v_zero, v_g0), v_g0);
    *v_w1_out = Q6_V_vmux_QVV(q_hi, Q6_Vb_vsub_VbVb(v_zero, v_g1), v_g1);
}

static inline HVX_Vector hmx_w8a8_iq2xxs_gather_d(const uint8_t * restrict sb) {
    const size_t tile_stride = htp_tensor_get_tile_padded_size(HTP_TYPE_IQ2_XXS);
    HVX_Vector v_dd = Q6_V_vzero();
    #pragma clang loop pipeline(disable) unroll(disable)
    for (int j = 0; j < IQ2XXS_TILES_PER_SB; j++) {
        HVX_Vector v = hvx_vmem(sb + (size_t) j * tile_stride + IQ2XXS_D_SLICE_OFF);
        v_dd = Q6_V_vmux_QVV(Q6_Q_vsetq_R(IQ2XXS_D_SLICE_BYTES * j), v_dd,
                             Q6_V_vror_VR(v, (VLEN - IQ2XXS_D_SLICE_BYTES * j) & (VLEN - 1)));
    }
    return v_dd;
}

#if __HVX_ARCH__ >= 79
// IQ2_XXS weights are in [-43, +43], so Stage 3 sums fit in exact int8 ([-86, +86]) and * alpha_h (<= 189) fits in int16.
static __attribute__((always_inline)) inline void rescale_iq2_xxs_fwht32_tile_step(
        const HVX_Vector v_c[2],
        HVX_Vector v_sgn_cur,
        HVX_Vector v_nib_lut,
        HVX_Vector v_alpha_h,
        HVX_Vector * restrict tile_dst,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w) {
    const HVX_Vector v_one_s8 = Q6_Vb_vsplat_R(1);
    HVX_Vector lo[8], hi[8];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        HVX_Vector w0, w1, w2, w3;
        hmx_w8a8_iq2xxs_decode_pair(v_c[h], v_sgn_cur, 2 * h + 0, v_nib_lut, &w0, &w1);
        hmx_w8a8_iq2xxs_decode_pair(v_c[h], v_sgn_cur, 2 * h + 1, v_nib_lut, &w2, &w3);
        const HVX_Vector x0 = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor[4 * h + 0]);
        const HVX_Vector x1 = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor[4 * h + 1]);
        const HVX_Vector x2 = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor[4 * h + 2]);
        const HVX_Vector x3 = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor[4 * h + 3]);
        const HVX_Vector q0 = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(w0, x0), x0);
        const HVX_Vector q1 = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(w1, x1), x1);
        const HVX_Vector q2 = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(w2, x2), x2);
        const HVX_Vector q3 = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(w3, x3), x3);
        const HVX_Vector a0 = Q6_Vb_vadd_VbVb(q0, q1);
        const HVX_Vector a1 = Q6_Vb_vsub_VbVb(q0, q1);
        const HVX_Vector a2 = Q6_Vb_vadd_VbVb(q2, q3);
        const HVX_Vector a3 = Q6_Vb_vsub_VbVb(q2, q3);

        HVX_VectorPair u0 = Q6_Wh_vmpy_VbVb(a0, v_one_s8);
        HVX_VectorPair u2 = Q6_Wh_vmpy_VbVb(a2, v_one_s8);
        HVX_Vector p0_e = Q6_Vh_vmpyi_VhVh(Q6_V_lo_W(u0), v_alpha_h);
        HVX_Vector p0_o = Q6_Vh_vmpyi_VhVh(Q6_V_hi_W(u0), v_alpha_h);
        HVX_Vector p2_e = Q6_Vh_vmpyi_VhVh(Q6_V_lo_W(u2), v_alpha_h);
        HVX_Vector p2_o = Q6_Vh_vmpyi_VhVh(Q6_V_hi_W(u2), v_alpha_h);
        hmx_w8a8_fwht32_s12_from_i16_div4(Q6_Vh_vavg_VhVh_rnd(p0_e, p2_e), Q6_Vh_vavg_VhVh_rnd(p0_o, p2_o), &lo[4 * h + 0], &hi[4 * h + 0]);
        hmx_w8a8_fwht32_s12_from_i16_div4(Q6_Vh_vnavg_VhVh   (p0_e, p2_e), Q6_Vh_vnavg_VhVh   (p0_o, p2_o), &lo[4 * h + 2], &hi[4 * h + 2]);

        HVX_VectorPair u1 = Q6_Wh_vmpy_VbVb(a1, v_one_s8);
        HVX_VectorPair u3 = Q6_Wh_vmpy_VbVb(a3, v_one_s8);
        HVX_Vector p1_e = Q6_Vh_vmpyi_VhVh(Q6_V_lo_W(u1), v_alpha_h);
        HVX_Vector p1_o = Q6_Vh_vmpyi_VhVh(Q6_V_hi_W(u1), v_alpha_h);
        HVX_Vector p3_e = Q6_Vh_vmpyi_VhVh(Q6_V_lo_W(u3), v_alpha_h);
        HVX_Vector p3_o = Q6_Vh_vmpyi_VhVh(Q6_V_hi_W(u3), v_alpha_h);
        hmx_w8a8_fwht32_s12_from_i16_div4(Q6_Vh_vavg_VhVh_rnd(p1_e, p3_e), Q6_Vh_vavg_VhVh_rnd(p1_o, p3_o), &lo[4 * h + 1], &hi[4 * h + 1]);
        hmx_w8a8_fwht32_s12_from_i16_div4(Q6_Vh_vnavg_VhVh   (p1_e, p3_e), Q6_Vh_vnavg_VhVh   (p1_o, p3_o), &lo[4 * h + 3], &hi[4 * h + 3]);
    }
    hmx_w8a8_fwht32_s5_store(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7],
                             hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7],
                             tile_dst, v_sum_w, v_l1_w, 6);
}
#endif

static __attribute__((always_inline)) inline void rescale_iq2_xxs_tile_emit(
        const HVX_Vector v_c[2],
        HVX_Vector v_sgn_cur,
        HVX_Vector v_nib_lut,
        HVX_Vector v_alpha_h,
        HVX_Vector * restrict tile_dst,
        HVX_Vector * restrict v_sum_w,
        HVX_Vector * restrict v_l1_w,
        bool use_fwht) {
#if __HVX_ARCH__ >= 79
    if (use_fwht) {
        rescale_iq2_xxs_fwht32_tile_step(v_c, v_sgn_cur, v_nib_lut, v_alpha_h, tile_dst, v_sum_w, v_l1_w);
        return;
    }
#endif
    const HVX_Vector v_one_s8 = Q6_Vb_vsplat_R(1);
    HVX_Vector fwht_lo[8], fwht_hi[8];
    #pragma clang loop pipeline(disable) unroll(disable)
    for (int i = 0; i < 4; ++i) {
        HVX_Vector v_w0, v_w1;
        hmx_w8a8_iq2xxs_decode_pair((i < 2) ? v_c[0] : v_c[1], v_sgn_cur, i, v_nib_lut, &v_w0, &v_w1);
        HVX_VectorPair vp0 = Q6_Wh_vmpy_VbVb(v_w0, v_one_s8);
        HVX_VectorPair vp1 = Q6_Wh_vmpy_VbVb(v_w1, v_one_s8);
        HVX_Vector v_p0_e  = Q6_Vh_vmpyi_VhVh(Q6_V_lo_W(vp0), v_alpha_h);
        HVX_Vector v_p0_o  = Q6_Vh_vmpyi_VhVh(Q6_V_hi_W(vp0), v_alpha_h);
        HVX_Vector v_p1_e  = Q6_Vh_vmpyi_VhVh(Q6_V_lo_W(vp1), v_alpha_h);
        HVX_Vector v_p1_o  = Q6_Vh_vmpyi_VhVh(Q6_V_hi_W(vp1), v_alpha_h);
        hmx_w8a8_store_or_fwht32_q6_pair(v_p0_e, v_p0_o, v_p1_e, v_p1_o, tile_dst, i, v_sum_w, v_l1_w, fwht_lo, fwht_hi, use_fwht);
    }
    if (use_fwht) {
        hmx_w8a8_fwht32_s345_store(fwht_lo, fwht_hi, tile_dst, v_sum_w, v_l1_w, 6);
    }
}

static __attribute__((always_inline)) inline void rescale_iq2_xxs_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride,
        bool use_fwht) {

    const size_t     tile_stride   = htp_tensor_get_tile_padded_size(HTP_TYPE_IQ2_XXS);
    const HVX_Vector v_abs_mask_sf = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_one_w       = Q6_V_vsplat_R(1);
    const HVX_Vector v_nib_lut     = hvx_vmem(iq2xxs_vtcm_lut);
#if __HVX_ARCH__ >= 79
    const HVX_Vector v_one_f16     = hvx_vec_splat_f16(1.0f);
#endif

    HVX_Vector v_max_sf = Q6_V_vzero();
    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t sb_kt = 0; sb_kt < tiles_per_group; sb_kt += IQ2XXS_TILES_PER_SB) {
        const uint8_t * sb      = src_base + (size_t) sb_kt * tile_stride;
#if __HVX_ARCH__ >= 79
        HVX_Vector v_d_sf       = Q6_V_lo_W(Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(hmx_w8a8_iq2xxs_gather_d(sb)), v_one_f16));
        // Stash gathered superblock scale in the last vector of tile sb_kt; read before tile sb_kt is overwritten in Pass 2.
        ((HVX_Vector *) (dst_wt + (size_t) sb_kt * dst_tile_stride))[7] = v_d_sf;
#else
        HVX_Vector v_d_sf       = Q6_V_lo_W(hvx_vec_f16_to_f32(hmx_w8a8_iq2xxs_gather_d(sb)));
#endif
        HVX_Vector v_d_abs_sf   = Q6_V_vand_VV(v_d_sf, v_abs_mask_sf);
        HVX_Vector v_max_sc_u32 = Q6_V_vzero();

        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t j = 0; j < IQ2XXS_TILES_PER_SB; ++j) {
            const uint8_t * tile_src = sb + (size_t) j * tile_stride;
            HVX_Vector v_sgn         = Q6_V_hi_W(Q6_W_vdeal_VVR(hvx_vmem(tile_src + VLEN), hvx_vmem(tile_src), -IQ2XXS_WORD_BYTES));
            v_max_sc_u32             = Q6_Vw_vmax_VwVw(v_max_sc_u32, Q6_Vuw_vlsr_VuwR(v_sgn, IQ2XXS_SCALE_SHIFT));
        }

        HVX_Vector v_max_ls = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(v_max_sc_u32, 1), v_one_w);
        v_max_sf            = Q6_Vsf_vmax_VsfVsf(v_max_sf, hvx_vec_mul_f32_f32(v_d_abs_sf, Q6_Vsf_equals_Vw(v_max_ls)));
    }

#if __HVX_ARCH__ >= 79
    HVX_Vector v_scale_q6_sf = hmx_w8a8_scale_sf_from_max_f32(v_max_sf, 8128.0f / 43.0f);
#else
    HVX_Vector v_scale_q6_qf = hmx_w8a8_scale_qf_from_max_f32(v_max_sf, 8128.0f / 43.0f);
#endif
    HVX_Vector v_sum_w       = Q6_V_vzero();
    HVX_Vector v_l1_w        = Q6_V_vzero();
    HVX_Vector v_sgn         = iq2xxs_gather_issue(src_base);

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t sb_kt = 0; sb_kt < tiles_per_group; sb_kt += IQ2XXS_TILES_PER_SB) {
        const uint8_t * sb    = src_base + (size_t) sb_kt * tile_stride;
#if __HVX_ARCH__ >= 79
        HVX_Vector v_d_sf     = ((const HVX_Vector *) (dst_wt + (size_t) sb_kt * dst_tile_stride))[7];
        HVX_Vector v_d_sc_sf  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_d_sf, v_scale_q6_sf));
#else
        HVX_Vector v_d_qf     = hvx_vec_f32_to_qf32(Q6_V_lo_W(hvx_vec_f16_to_f32(hmx_w8a8_iq2xxs_gather_d(sb))));
        HVX_Vector v_d_sc_qf  = Q6_Vqf32_vmpy_Vqf32Vqf32(v_d_qf, v_scale_q6_qf);
#endif

        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t j = 0; j < IQ2XXS_TILES_PER_SB; ++j) {
            const uint32_t  kt       = sb_kt + j;
            const uint8_t * tile_src = sb + (size_t) j * tile_stride;
            HVX_Vector    * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt * dst_tile_stride);

            HVX_Vector v_c[2];
            iq2xxs_gather_wait(tile_src, v_c);
            const HVX_Vector v_sgn_cur = v_sgn;
            if (kt + 1 < tiles_per_group) {
                v_sgn = iq2xxs_gather_issue(tile_src + tile_stride);
            }

            HVX_Vector v_ls      = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(Q6_Vuw_vlsr_VuwR(v_sgn_cur, IQ2XXS_SCALE_SHIFT), 1), v_one_w);
#if __HVX_ARCH__ >= 79
            HVX_Vector v_m_bias  = hvx_vec_i32_from_qf32_rnd(Q6_Vqf32_vmpy_VsfVsf(v_d_sc_sf, Q6_Vsf_equals_Vw(v_ls)));
#else
            HVX_Vector v_ls_qf   = hvx_vec_f32_to_qf32(Q6_Vsf_equals_Vw(v_ls));
            HVX_Vector v_m_bias  = hvx_vec_i32_from_qf32_rnd(Q6_Vqf32_vmpy_Vqf32Vqf32(v_d_sc_qf, v_ls_qf));
#endif
            HVX_Vector v_alpha_h = Q6_Vh_vshuffe_VhVh(v_m_bias, v_m_bias);
            rescale_iq2_xxs_tile_emit(v_c, v_sgn_cur, v_nib_lut, v_alpha_h, tile_dst, &v_sum_w, &v_l1_w, use_fwht);
        }
    }

    hmx_w8a8_emit_scales_and_bias(v_max_sf, use_fwht ? (0.03125f * 43.0f / 127.0f) : (0.125f * 43.0f / 127.0f), v_sum_w, v_l1_w, dst_scales, bias_out);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_BOTH_ENTRIES(iq2_xxs)

static __attribute__((always_inline)) inline void rescale_iq2_xxs_weight_subblock_range_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        size_t dst_tile_stride,
        uint32_t tiles_per_group,
        uint32_t kt_lo,
        uint32_t kt_hi,
        HVX_Vector * restrict max_sf_out,
        HVX_Vector * restrict sum_w_out,
        HVX_Vector * restrict l1_w_out,
        bool use_fwht) {

    assert(kt_lo < kt_hi && kt_hi <= tiles_per_group);

    const size_t     tile_stride   = htp_tensor_get_tile_padded_size(HTP_TYPE_IQ2_XXS);
    const HVX_Vector v_abs_mask_sf = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_one_w       = Q6_V_vsplat_R(1);
    const HVX_Vector v_nib_lut     = hvx_vmem(iq2xxs_vtcm_lut);
#if __HVX_ARCH__ >= 79
    const HVX_Vector v_one_f16     = hvx_vec_splat_f16(1.0f);
#endif

    HVX_Vector v_max_sf = Q6_V_vzero();
    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t sb_kt = 0; sb_kt < tiles_per_group; sb_kt += IQ2XXS_TILES_PER_SB) {
        const uint8_t * sb      = src_base + (size_t) sb_kt * tile_stride;
#if __HVX_ARCH__ >= 79
        HVX_Vector v_d_sf       = Q6_V_lo_W(Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(hmx_w8a8_iq2xxs_gather_d(sb)), v_one_f16));
#else
        HVX_Vector v_d_sf       = Q6_V_lo_W(hvx_vec_f16_to_f32(hmx_w8a8_iq2xxs_gather_d(sb)));
#endif
        HVX_Vector v_d_abs_sf   = Q6_V_vand_VV(v_d_sf, v_abs_mask_sf);
        HVX_Vector v_max_sc_u32 = Q6_V_vzero();

        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t j = 0; j < IQ2XXS_TILES_PER_SB; ++j) {
            const uint8_t * tile_src = sb + (size_t) j * tile_stride;
            HVX_Vector v_sgn         = Q6_V_hi_W(Q6_W_vdeal_VVR(hvx_vmem(tile_src + VLEN), hvx_vmem(tile_src), -IQ2XXS_WORD_BYTES));
            v_max_sc_u32             = Q6_Vw_vmax_VwVw(v_max_sc_u32, Q6_Vuw_vlsr_VuwR(v_sgn, IQ2XXS_SCALE_SHIFT));
        }

        HVX_Vector v_max_ls = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(v_max_sc_u32, 1), v_one_w);
        v_max_sf            = Q6_Vsf_vmax_VsfVsf(v_max_sf, hvx_vec_mul_f32_f32(v_d_abs_sf, Q6_Vsf_equals_Vw(v_max_ls)));
    }

#if __HVX_ARCH__ >= 79
    HVX_Vector v_scale_q6_sf = hmx_w8a8_scale_sf_from_max_f32(v_max_sf, 8128.0f / 43.0f);
    HVX_Vector v_d_sc_sf     = Q6_V_vzero();
#else
    HVX_Vector v_scale_q6_qf = hmx_w8a8_scale_qf_from_max_f32(v_max_sf, 8128.0f / 43.0f);
    HVX_Vector v_d_sc_qf     = Q6_V_vzero();
#endif
    HVX_Vector v_sum_w = Q6_V_vzero();
    HVX_Vector v_l1_w  = Q6_V_vzero();
    HVX_Vector v_sgn   = iq2xxs_gather_issue(src_base + (size_t) kt_lo * tile_stride);

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = kt_lo; kt < kt_hi; ++kt) {
        if (kt == kt_lo || (kt & (IQ2XXS_TILES_PER_SB - 1u)) == 0u) {
            const uint8_t * sb = src_base + (size_t) (kt & ~(IQ2XXS_TILES_PER_SB - 1u)) * tile_stride;
#if __HVX_ARCH__ >= 79
            HVX_Vector v_d_sf = Q6_V_lo_W(Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(hmx_w8a8_iq2xxs_gather_d(sb)), v_one_f16));
            v_d_sc_sf         = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_d_sf, v_scale_q6_sf));
#else
            HVX_Vector v_d_qf = hvx_vec_f32_to_qf32(Q6_V_lo_W(hvx_vec_f16_to_f32(hmx_w8a8_iq2xxs_gather_d(sb))));
            v_d_sc_qf         = Q6_Vqf32_vmpy_Vqf32Vqf32(v_d_qf, v_scale_q6_qf);
#endif
        }

        const uint8_t * tile_src = src_base + (size_t) kt * tile_stride;
        HVX_Vector    * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt * dst_tile_stride);

        HVX_Vector v_c[2];
        iq2xxs_gather_wait(tile_src, v_c);
        const HVX_Vector v_sgn_cur = v_sgn;
        if (kt + 1u < kt_hi) {
            v_sgn = iq2xxs_gather_issue(tile_src + tile_stride);
        }

        HVX_Vector v_ls      = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(Q6_Vuw_vlsr_VuwR(v_sgn_cur, IQ2XXS_SCALE_SHIFT), 1), v_one_w);
#if __HVX_ARCH__ >= 79
        HVX_Vector v_m_bias  = hvx_vec_i32_from_qf32_rnd(Q6_Vqf32_vmpy_VsfVsf(v_d_sc_sf, Q6_Vsf_equals_Vw(v_ls)));
#else
        HVX_Vector v_ls_qf   = hvx_vec_f32_to_qf32(Q6_Vsf_equals_Vw(v_ls));
        HVX_Vector v_m_bias  = hvx_vec_i32_from_qf32_rnd(Q6_Vqf32_vmpy_Vqf32Vqf32(v_d_sc_qf, v_ls_qf));
#endif
        HVX_Vector v_alpha_h = Q6_Vh_vshuffe_VhVh(v_m_bias, v_m_bias);
        rescale_iq2_xxs_tile_emit(v_c, v_sgn_cur, v_nib_lut, v_alpha_h, tile_dst, &v_sum_w, &v_l1_w, use_fwht);
    }

    *max_sf_out = v_max_sf;
    *sum_w_out  = v_sum_w;
    *l1_w_out   = v_l1_w;
}
DEFINE_RESCALE_WEIGHT_SUBBLOCK_BOTH_ENTRIES(iq2_xxs)

static inline HVX_Vector hmx_w8a8_asym_scan_wmax_f16(
        const uint8_t * restrict src_base,
        size_t tile_stride,
        uint32_t tiles_per_group,
        float qmax) {

    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    HVX_Vector v_wmax0 = Q6_V_vzero();
    HVX_Vector v_wmax1 = Q6_V_vzero();
    uint32_t kt = 0;
#if __HVX_ARCH__ >= 79
    const HVX_Vector v_qmax_sf = hvx_vec_splat_f32(qmax);
    for (; kt + 1 < tiles_per_group; kt += 2) {
        const uint8_t * s0 = src_base + (size_t) kt * tile_stride;
        HVX_VectorPair vp0 = Q6_Wsf_vmpy_VhfVhf(hvx_vmem(s0 + 512), v_one_f16);
        HVX_VectorPair vp1 = Q6_Wsf_vmpy_VhfVhf(hvx_vmem(s0 + tile_stride + 512), v_one_f16);
        v_wmax0 = hmx_w8a8_asym_update_wmax_sf(v_wmax0, Q6_V_lo_W(vp0), Q6_V_hi_W(vp0), v_qmax_sf);
        v_wmax1 = hmx_w8a8_asym_update_wmax_sf(v_wmax1, Q6_V_lo_W(vp1), Q6_V_hi_W(vp1), v_qmax_sf);
    }
    if (kt < tiles_per_group) {
        const uint8_t * s0 = src_base + (size_t) kt * tile_stride;
        HVX_VectorPair vp0 = Q6_Wsf_vmpy_VhfVhf(hvx_vmem(s0 + 512), v_one_f16);
        v_wmax0 = hmx_w8a8_asym_update_wmax_sf(v_wmax0, Q6_V_lo_W(vp0), Q6_V_hi_W(vp0), v_qmax_sf);
    }
#else
    const HVX_Vector v_qmax_qf = hvx_vec_f32_to_qf32(hvx_vec_splat_f32(qmax));
    for (; kt + 1 < tiles_per_group; kt += 2) {
        const uint8_t * s0 = src_base + (size_t) kt * tile_stride;
        HVX_VectorPair vp0 = Q6_Wqf32_vmpy_VhfVhf(hvx_vmem(s0 + 512), v_one_f16);
        HVX_VectorPair vp1 = Q6_Wqf32_vmpy_VhfVhf(hvx_vmem(s0 + tile_stride + 512), v_one_f16);
        v_wmax0 = hmx_w8a8_asym_update_wmax_qf(v_wmax0, Q6_V_lo_W(vp0), Q6_V_hi_W(vp0), v_qmax_qf);
        v_wmax1 = hmx_w8a8_asym_update_wmax_qf(v_wmax1, Q6_V_lo_W(vp1), Q6_V_hi_W(vp1), v_qmax_qf);
    }
    if (kt < tiles_per_group) {
        const uint8_t * s0 = src_base + (size_t) kt * tile_stride;
        HVX_VectorPair vp0 = Q6_Wqf32_vmpy_VhfVhf(hvx_vmem(s0 + 512), v_one_f16);
        v_wmax0 = hmx_w8a8_asym_update_wmax_qf(v_wmax0, Q6_V_lo_W(vp0), Q6_V_hi_W(vp0), v_qmax_qf);
    }
#endif
    return Q6_Vsf_vmax_VsfVsf(v_wmax0, v_wmax1);
}

static inline void hmx_w8a8_asym_alpha_beta_from_f16(
        HVX_Vector v_dm_f16,
        HVX_Vector v_one_f16,
        HVX_Vector v_scale_q6,
        HVX_Vector * restrict v_alpha_h_out,
        HVX_Vector * restrict v_beta_h_out) {
#if __HVX_ARCH__ >= 79
    HVX_VectorPair vp_dm = Q6_Wsf_vmpy_VhfVhf(v_dm_f16, v_one_f16);
    hmx_w8a8_asym_alpha_beta_sf(Q6_V_lo_W(vp_dm), Q6_V_hi_W(vp_dm), v_scale_q6, v_alpha_h_out, v_beta_h_out);
#else
    HVX_VectorPair vp_dm = Q6_Wqf32_vmpy_VhfVhf(v_dm_f16, v_one_f16);
    hmx_w8a8_asym_alpha_beta_wb(Q6_V_lo_W(vp_dm), Q6_V_hi_W(vp_dm), v_scale_q6, v_alpha_h_out, v_beta_h_out);
#endif
}

#if __HVX_ARCH__ >= 79
static inline void hmx_w8a8_asym_alpha_beta_q3_from_f16(
        HVX_Vector v_dm_f16,
        HVX_Vector v_one_f16,
        HVX_Vector v_scale_q3,
        HVX_Vector v_half_qmax_sf,
        HVX_Vector * restrict v_alpha_h_out,
        HVX_Vector * restrict v_beta_h_out) {
    HVX_VectorPair vp_dm = Q6_Wsf_vmpy_VhfVhf(v_dm_f16, v_one_f16);
    hmx_w8a8_asym_alpha_beta_q3_sf(Q6_V_lo_W(vp_dm), Q6_V_hi_W(vp_dm), v_scale_q3, v_half_qmax_sf, v_alpha_h_out, v_beta_h_out);
}
#endif

static __attribute__((always_inline)) inline void rescale_q4_1_tile_step(
        const uint8_t * restrict tile_src,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_alpha_h,
        HVX_Vector v_beta_h,
        HVX_Vector mask_000f,
        HVX_Vector * restrict v_sum0,
        HVX_Vector * restrict v_sum1,
        HVX_Vector * restrict v_l1_0,
        bool use_fwht) {

    const HVX_Vector v_ones_s8 = Q6_Vb_vsplat_R(1);
    HVX_Vector fwht_lo[8], fwht_hi[8];
#if __HVX_ARCH__ >= 79
    if (use_fwht) {
        // Run FWHT32 stages 1-4 in int8 on rs*(q-8), then scale by uint8 alpha and add analytical H_32(rs)*(beta+8*alpha).
        // H_32(rs) has only {0, +8, -8}, so the bias term takes 8 adds and zero multiplies.
        const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
        const HVX_Vector v_pm    = Q6_V_vsplat_R(0xffff0000u);
        const HVX_Vector v_one_h = Q6_Vh_vsplat_R(1);
        HVX_Vector v_alpha_b4    = Q6_Vb_vshuffe_VbVb(v_alpha_h, v_alpha_h);
        HVX_Vector g8_pp         = Q6_Vh_vasl_VhR(Q6_Vh_vadd_VhVh(v_beta_h, Q6_Vh_vasl_VhR(v_alpha_h, 3)), 3);
        HVX_Vector g8_pm         = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(g8_pp, v_pm), v_pm);

        HVX_Vector v[8];
        hvx_fwht32_nibbles_s14_i8(tile_src, mask_0f, v);

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            HVX_VectorPair vp_a = Q6_Wh_vmpy_VubVb(v_alpha_b4, v[t]);
            HVX_VectorPair vp_b = Q6_Wh_vmpy_VubVb(v_alpha_b4, v[t + 4]);
            HVX_Vector lo_s     = Q6_Vh_vadd_VhVh_sat(Q6_V_lo_W(vp_a), Q6_V_lo_W(vp_b));
            HVX_Vector hi_s     = Q6_Vh_vadd_VhVh_sat(Q6_V_hi_W(vp_a), Q6_V_hi_W(vp_b));
            HVX_Vector lo_d     = Q6_Vh_vsub_VhVh_sat(Q6_V_lo_W(vp_a), Q6_V_lo_W(vp_b));
            HVX_Vector hi_d     = Q6_Vh_vsub_VhVh_sat(Q6_V_hi_W(vp_a), Q6_V_hi_W(vp_b));
            if (t == 0) {
                lo_s = Q6_Vh_vadd_VhVh_sat(lo_s, g8_pp);
                hi_d = Q6_Vh_vadd_VhVh_sat(hi_d, g8_pm);
            } else if (t == 1) {
                hi_s = Q6_Vh_vadd_VhVh_sat(hi_s, g8_pm);
                lo_d = Q6_Vh_vadd_VhVh_sat(lo_d, g8_pp);
            } else if (t == 2) {
                lo_s = Q6_Vh_vadd_VhVh_sat(lo_s, g8_pp);
                hi_d = Q6_Vh_vsub_VhVh_sat(hi_d, g8_pm);
            } else {
                hi_s = Q6_Vh_vadd_VhVh_sat(hi_s, g8_pm);
                lo_d = Q6_Vh_vsub_VhVh_sat(lo_d, g8_pp);
            }
            if (t & 1) {
                lo_s = Q6_Vh_vsub_VhVh(lo_s, v_one_h);
                hi_s = Q6_Vh_vsub_VhVh(hi_s, v_one_h);
                lo_d = Q6_Vh_vsub_VhVh(lo_d, v_one_h);
                hi_d = Q6_Vh_vsub_VhVh(hi_d, v_one_h);
            }
            HVX_Vector v_Ws = Q6_Vb_vasr_VhVhR_rnd_sat(hi_s, lo_s, 6);
            HVX_Vector v_Wd = Q6_Vb_vasr_VhVhR_rnd_sat(hi_d, lo_d, 6);
            tile_dst[t]     = v_Ws;
            tile_dst[t + 4] = v_Wd;
            *v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpyacc_VwVbVb(*v_sum0, v_Ws, v_ones_s8), v_Wd, v_ones_s8);
            *v_l1_0 = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpyacc_VwVubVb(*v_l1_0, Q6_Vb_vabs_Vb(v_Ws), v_ones_s8), Q6_Vb_vabs_Vb(v_Wd), v_ones_s8);
        }
        return;
    }
#endif
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector vq    = hvx_vmem(tile_src + i * 128);
        HVX_Vector v_p0e = Q6_Vh_vmpyiacc_VhVhVh(v_beta_h, Q6_V_vand_VV(vq, mask_000f), v_alpha_h);
        HVX_Vector v_p0o = Q6_Vh_vmpyiacc_VhVhVh(v_beta_h, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vq, 8), mask_000f), v_alpha_h);
        HVX_Vector v_p1e = Q6_Vh_vmpyiacc_VhVhVh(v_beta_h, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vq, 4), mask_000f), v_alpha_h);
        HVX_Vector v_p1o = Q6_Vh_vmpyiacc_VhVhVh(v_beta_h, Q6_Vuh_vlsr_VuhR(vq, 12), v_alpha_h);
        if (!use_fwht) {
            HVX_Vector v_W0, v_W1;
            hmx_w8a8_pack_q6_pair(v_p0o, v_p0e, v_p1o, v_p1e, &v_W0, &v_W1);
            tile_dst[2 * i + 0] = v_W0;
            tile_dst[2 * i + 1] = v_W1;
            HVX_Vector v_abs_sum = Q6_Vb_vadd_VbVb(Q6_Vb_vabs_Vb(v_W0), Q6_Vb_vabs_Vb(v_W1));
            *v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(*v_sum0, v_W0, v_ones_s8);
            *v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(*v_sum1, v_W1, v_ones_s8);
            *v_l1_0 = Q6_Vw_vrmpyacc_VwVubVb(*v_l1_0, v_abs_sum, v_ones_s8);
        } else {
            hmx_w8a8_store_or_fwht32_q6_pair(v_p0e, v_p0o, v_p1e, v_p1o, tile_dst, i, v_sum0, v_l1_0, fwht_lo, fwht_hi, true);
        }
    }
    if (use_fwht) {
        hmx_w8a8_fwht32_s345_store(fwht_lo, fwht_hi, tile_dst, v_sum0, v_l1_0, 6);
    }
}

static __attribute__((always_inline)) inline void rescale_q4_1_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride,
        bool use_fwht) {

    const size_t     tile_stride     = htp_tensor_get_tile_padded_size(HTP_TYPE_Q4_1);
    const size_t     dst_stride_vecs = dst_tile_stride / sizeof(HVX_Vector);
    const HVX_Vector mask_000f       = Q6_Vh_vsplat_R(0x000F);
    const HVX_Vector v_one_f16       = hvx_vec_splat_f16(1.0f);

    HVX_Vector v_wmax_sf = hmx_w8a8_asym_scan_wmax_f16(src_base, tile_stride, tiles_per_group, 15.0f);
#if __HVX_ARCH__ >= 79
    HVX_Vector v_scale_q     = hmx_w8a8_scale_sf_from_max_f32(v_wmax_sf, use_fwht ? 1016.0f : 8128.0f);
    HVX_Vector v_half_qmax   = hvx_vec_splat_f32(7.5f);
#else
    HVX_Vector v_scale_q     = hmx_w8a8_scale_qf_from_max_f32(v_wmax_sf, 8128.0f);
#endif
    HVX_Vector v_sum0 = Q6_V_vzero();
    HVX_Vector v_sum1 = Q6_V_vzero();
    HVX_Vector v_l1_w = Q6_V_vzero();

    if (tiles_per_group > 0) {
        const uint8_t * tile_src = src_base;
        HVX_Vector    * tile_dst = (HVX_Vector *) dst_wt;
        HVX_Vector v_alpha_h, v_beta_h;
#if __HVX_ARCH__ >= 79
        if (use_fwht) {
            hmx_w8a8_asym_alpha_beta_q3_from_f16(hvx_vmem(tile_src + 512), v_one_f16, v_scale_q, v_half_qmax, &v_alpha_h, &v_beta_h);
        } else {
            hmx_w8a8_asym_alpha_beta_from_f16(hvx_vmem(tile_src + 512), v_one_f16, v_scale_q, &v_alpha_h, &v_beta_h);
        }
#else
        hmx_w8a8_asym_alpha_beta_from_f16(hvx_vmem(tile_src + 512), v_one_f16, v_scale_q, &v_alpha_h, &v_beta_h);
#endif

        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t kt = 0; kt + 1 < tiles_per_group; ++kt) {
            HVX_Vector v_alpha_next, v_beta_next;
#if __HVX_ARCH__ >= 79
            if (use_fwht) {
                hmx_w8a8_asym_alpha_beta_q3_from_f16(hvx_vmem(tile_src + tile_stride + 512), v_one_f16, v_scale_q, v_half_qmax, &v_alpha_next, &v_beta_next);
            } else {
                hmx_w8a8_asym_alpha_beta_from_f16(hvx_vmem(tile_src + tile_stride + 512), v_one_f16, v_scale_q, &v_alpha_next, &v_beta_next);
            }
#else
            hmx_w8a8_asym_alpha_beta_from_f16(hvx_vmem(tile_src + tile_stride + 512), v_one_f16, v_scale_q, &v_alpha_next, &v_beta_next);
#endif
            rescale_q4_1_tile_step(tile_src, tile_dst, v_alpha_h, v_beta_h, mask_000f, &v_sum0, &v_sum1, &v_l1_w, use_fwht);
            v_alpha_h  = v_alpha_next;
            v_beta_h   = v_beta_next;
            tile_src  += tile_stride;
            tile_dst  += dst_stride_vecs;
        }
        rescale_q4_1_tile_step(tile_src, tile_dst, v_alpha_h, v_beta_h, mask_000f, &v_sum0, &v_sum1, &v_l1_w, use_fwht);
    }

    HVX_Vector v_sum_w = use_fwht ? v_sum0 : Q6_Vw_vadd_VwVw(v_sum0, v_sum1);
    hmx_w8a8_emit_scales_and_bias(v_wmax_sf, use_fwht ? (0.25f / 127.0f) : (1.0f / 127.0f), v_sum_w, v_l1_w, dst_scales, bias_out);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_BOTH_ENTRIES(q4_1)

static __attribute__((always_inline)) inline void rescale_q5_k_tile_step(
        const uint8_t * restrict tile_src,
        HVX_Vector * restrict tile_dst,
        HVX_Vector v_alpha_h,
        HVX_Vector v_beta_h,
        HVX_Vector mask_0f,
        HVX_Vector * restrict v_sum0,
        HVX_Vector * restrict v_sum1,
        HVX_Vector * restrict v_l1_0,
        HVX_Vector * restrict v_l1_1,
        bool use_fwht) {

    HVX_Vector v_plane = hvx_vmem(tile_src + 640);
    HVX_Vector fwht_lo[8], fwht_hi[8];
#if __HVX_ARCH__ >= 79
    if (use_fwht) {
        // Bit-exact int8 FWHT32 stages 1-3 on rs*(q5 - 16), scale by uint8 alpha (<= 66), then fuse exact int16 stages 4-5 with analytical H_32(rs)*(beta+16*alpha).
        const HVX_Vector v_pm       = Q6_V_vsplat_R(0xffff0000u);
        const HVX_Vector v_one_s8   = Q6_Vb_vsplat_R(1);
        const HVX_Vector v_one_h    = Q6_Vh_vsplat_R(1);
        HVX_Vector       v_alpha_b4 = Q6_Vb_vshuffe_VbVb(v_alpha_h, v_alpha_h);
        HVX_Vector       g8_pp      = Q6_Vh_vasl_VhR(Q6_Vh_vadd_VhVh(v_beta_h, Q6_Vh_vasl_VhR(v_alpha_h, 4)), 3);
        HVX_Vector       g8_pm      = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(g8_pp, v_pm), v_pm);
        HVX_Vector       v[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            HVX_Vector vq    = hvx_vmem(tile_src + i * 128);
            HVX_Vector v_lo  = Q6_V_vandor_VQR(Q6_V_vand_VV(vq, mask_0f), Q6_Q_not_Q(Q6_Q_vand_VR(v_plane, 0x01010101u << (2 * i))),     0xf0f0f0f0);
            HVX_Vector v_hi  = Q6_V_vandor_VQR(Q6_Vub_vlsr_VubR(vq, 4),   Q6_Q_not_Q(Q6_Q_vand_VR(v_plane, 0x01010101u << (2 * i + 1))), 0xf0f0f0f0);
            HVX_Vector v_m0  = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor[2 * i + 0]);
            HVX_Vector v_m1  = Q6_V_vsplat_R(hmx_w8a8_fwht32_rs_xor[2 * i + 1]);
            v_lo             = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(v_lo, v_m0), v_m0);
            v_hi             = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(v_hi, v_m1), v_m1);
            HVX_VectorPair p = hvx_fwht_i8_stage_pair(v_lo, v_hi, 1);
            p                = hvx_fwht_i8_stage_pair(Q6_V_lo_W(p), Q6_V_hi_W(p), 2);
            HVX_Vector x     = Q6_V_lo_W(p);
            HVX_Vector y     = Q6_V_hi_W(p);
            v[2 * i + 0]     = Q6_Vb_vadd_VbVb_sat(x, y);
            v[2 * i + 1]     = Q6_Vb_vsub_VbVb_sat(x, y);
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            HVX_VectorPair m0 = Q6_Wh_vmpy_VubVb(v_alpha_b4, v[p + 0]);
            HVX_VectorPair m2 = Q6_Wh_vmpy_VubVb(v_alpha_b4, v[p + 2]);
            HVX_VectorPair m4 = Q6_Wh_vmpy_VubVb(v_alpha_b4, v[p + 4]);
            HVX_VectorPair m6 = Q6_Wh_vmpy_VubVb(v_alpha_b4, v[p + 6]);
            HVX_Vector lo0 = Q6_Vh_vadd_VhVh(Q6_V_lo_W(m0), Q6_V_lo_W(m2)), lo2 = Q6_Vh_vsub_VhVh(Q6_V_lo_W(m0), Q6_V_lo_W(m2));
            HVX_Vector hi0 = Q6_Vh_vadd_VhVh(Q6_V_hi_W(m0), Q6_V_hi_W(m2)), hi2 = Q6_Vh_vsub_VhVh(Q6_V_hi_W(m0), Q6_V_hi_W(m2));
            HVX_Vector lo4 = Q6_Vh_vadd_VhVh(Q6_V_lo_W(m4), Q6_V_lo_W(m6)), lo6 = Q6_Vh_vsub_VhVh(Q6_V_lo_W(m4), Q6_V_lo_W(m6));
            HVX_Vector hi4 = Q6_Vh_vadd_VhVh(Q6_V_hi_W(m4), Q6_V_hi_W(m6)), hi6 = Q6_Vh_vsub_VhVh(Q6_V_hi_W(m4), Q6_V_hi_W(m6));
            {
                HVX_Vector ls = Q6_Vh_vadd_VhVh_sat(lo0, lo4), hs = Q6_Vh_vadd_VhVh_sat(hi0, hi4);
                HVX_Vector ld = Q6_Vh_vsub_VhVh_sat(lo0, lo4), hd = Q6_Vh_vsub_VhVh_sat(hi0, hi4);
                if (p == 0) {
                    ls = Q6_Vh_vadd_VhVh_sat(ls, g8_pp);
                    hd = Q6_Vh_vadd_VhVh_sat(hd, g8_pm);
                } else {
                    hs = Q6_Vh_vadd_VhVh_sat(hs, g8_pm);
                    ld = Q6_Vh_vadd_VhVh_sat(ld, g8_pp);
                    ls = Q6_Vh_vsub_VhVh(ls, v_one_h);
                    hs = Q6_Vh_vsub_VhVh(hs, v_one_h);
                    ld = Q6_Vh_vsub_VhVh(ld, v_one_h);
                    hd = Q6_Vh_vsub_VhVh(hd, v_one_h);
                }
                HVX_Vector Ws = Q6_Vb_vasr_VhVhR_rnd_sat(hs, ls, 6);
                HVX_Vector Wd = Q6_Vb_vasr_VhVhR_rnd_sat(hd, ld, 6);
                tile_dst[p]     = Ws;
                tile_dst[p + 4] = Wd;
                *v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpyacc_VwVbVb(*v_sum0, Ws, v_one_s8), Wd, v_one_s8);
                *v_l1_0 = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpyacc_VwVubVb(*v_l1_0, Q6_Vb_vabs_Vb(Ws), v_one_s8), Q6_Vb_vabs_Vb(Wd), v_one_s8);
            }
            {
                HVX_Vector ls = Q6_Vh_vadd_VhVh_sat(lo2, lo6), hs = Q6_Vh_vadd_VhVh_sat(hi2, hi6);
                HVX_Vector ld = Q6_Vh_vsub_VhVh_sat(lo2, lo6), hd = Q6_Vh_vsub_VhVh_sat(hi2, hi6);
                if (p == 0) {
                    ls = Q6_Vh_vadd_VhVh_sat(ls, g8_pp);
                    hd = Q6_Vh_vsub_VhVh_sat(hd, g8_pm);
                } else {
                    hs = Q6_Vh_vadd_VhVh_sat(hs, g8_pm);
                    ld = Q6_Vh_vsub_VhVh_sat(ld, g8_pp);
                    ls = Q6_Vh_vsub_VhVh(ls, v_one_h);
                    hs = Q6_Vh_vsub_VhVh(hs, v_one_h);
                    ld = Q6_Vh_vsub_VhVh(ld, v_one_h);
                    hd = Q6_Vh_vsub_VhVh(hd, v_one_h);
                }
                HVX_Vector Ws = Q6_Vb_vasr_VhVhR_rnd_sat(hs, ls, 6);
                HVX_Vector Wd = Q6_Vb_vasr_VhVhR_rnd_sat(hd, ld, 6);
                tile_dst[p + 2] = Ws;
                tile_dst[p + 6] = Wd;
                *v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpyacc_VwVbVb(*v_sum0, Ws, v_one_s8), Wd, v_one_s8);
                *v_l1_0 = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpyacc_VwVubVb(*v_l1_0, Q6_Vb_vabs_Vb(Ws), v_one_s8), Q6_Vb_vabs_Vb(Wd), v_one_s8);
            }
        }
        return;
    }
#endif
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector vq   = hvx_vmem(tile_src + i * 128);
        HVX_Vector v_lo = hvx_q5k_or_hibit(Q6_V_vand_VV(vq, mask_0f), v_plane, 2 * i + 0);
        HVX_Vector v_hi = hvx_q5k_or_hibit(Q6_Vub_vlsr_VubR(vq, 4),  v_plane, 2 * i + 1);
        hmx_w8a8_rescale_asym_pair_wb_ex(v_lo, v_hi, v_alpha_h, v_beta_h, tile_dst, i,
                                         v_sum0, v_sum1, v_l1_0, v_l1_1, fwht_lo, fwht_hi, use_fwht);
    }
    if (use_fwht) {
        hmx_w8a8_fwht32_s345_store(fwht_lo, fwht_hi, tile_dst, v_sum0, v_l1_0, 6);
    }
}

static __attribute__((always_inline)) inline void rescale_q5_k_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride,
        bool use_fwht) {

    const size_t     tile_stride     = htp_tensor_get_tile_padded_size(HTP_TYPE_Q5_K);
    const size_t     dst_stride_vecs = dst_tile_stride / sizeof(HVX_Vector);
    const HVX_Vector mask_0f         = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_one_f16       = hvx_vec_splat_f16(1.0f);

    HVX_Vector v_wmax_sf = hmx_w8a8_asym_scan_wmax_f16(src_base, tile_stride, tiles_per_group, 31.0f);
#if __HVX_ARCH__ >= 79
    HVX_Vector v_scale_q   = hmx_w8a8_scale_sf_from_max_f32(v_wmax_sf, use_fwht ? 1016.0f : 8128.0f);
    HVX_Vector v_half_qmax = hvx_vec_splat_f32(15.5f);
#else
    HVX_Vector v_scale_q   = hmx_w8a8_scale_qf_from_max_f32(v_wmax_sf, 8128.0f);
#endif
    HVX_Vector v_sum0 = Q6_V_vzero();
    HVX_Vector v_sum1 = Q6_V_vzero();
    HVX_Vector v_l1_0 = Q6_V_vzero();
    HVX_Vector v_l1_1 = Q6_V_vzero();

    if (tiles_per_group > 0) {
        const uint8_t * tile_src = src_base;
        HVX_Vector    * tile_dst = (HVX_Vector *) dst_wt;
        HVX_Vector v_alpha_h, v_beta_h;
#if __HVX_ARCH__ >= 79
        if (use_fwht) {
            hmx_w8a8_asym_alpha_beta_q3_from_f16(hvx_vmem(tile_src + 512), v_one_f16, v_scale_q, v_half_qmax, &v_alpha_h, &v_beta_h);
        } else {
            hmx_w8a8_asym_alpha_beta_from_f16(hvx_vmem(tile_src + 512), v_one_f16, v_scale_q, &v_alpha_h, &v_beta_h);
        }
#else
        hmx_w8a8_asym_alpha_beta_from_f16(hvx_vmem(tile_src + 512), v_one_f16, v_scale_q, &v_alpha_h, &v_beta_h);
#endif

        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t kt = 0; kt + 1 < tiles_per_group; ++kt) {
            HVX_Vector v_alpha_next, v_beta_next;
#if __HVX_ARCH__ >= 79
            if (use_fwht) {
                hmx_w8a8_asym_alpha_beta_q3_from_f16(hvx_vmem(tile_src + tile_stride + 512), v_one_f16, v_scale_q, v_half_qmax, &v_alpha_next, &v_beta_next);
            } else {
                hmx_w8a8_asym_alpha_beta_from_f16(hvx_vmem(tile_src + tile_stride + 512), v_one_f16, v_scale_q, &v_alpha_next, &v_beta_next);
            }
#else
            hmx_w8a8_asym_alpha_beta_from_f16(hvx_vmem(tile_src + tile_stride + 512), v_one_f16, v_scale_q, &v_alpha_next, &v_beta_next);
#endif
            rescale_q5_k_tile_step(tile_src, tile_dst, v_alpha_h, v_beta_h, mask_0f, &v_sum0, &v_sum1, &v_l1_0, &v_l1_1, use_fwht);
            v_alpha_h  = v_alpha_next;
            v_beta_h   = v_beta_next;
            tile_src  += tile_stride;
            tile_dst  += dst_stride_vecs;
        }
        rescale_q5_k_tile_step(tile_src, tile_dst, v_alpha_h, v_beta_h, mask_0f, &v_sum0, &v_sum1, &v_l1_0, &v_l1_1, use_fwht);
    }

    HVX_Vector v_sum_w = use_fwht ? v_sum0 : Q6_Vw_vadd_VwVw(v_sum0, v_sum1);
    HVX_Vector v_l1_w  = use_fwht ? v_l1_0 : Q6_Vw_vadd_VwVw(v_l1_0, v_l1_1);
    hmx_w8a8_emit_scales_and_bias(v_wmax_sf, use_fwht ? (0.25f / 127.0f) : (1.0f / 127.0f), v_sum_w, v_l1_w, dst_scales, bias_out);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_BOTH_ENTRIES(q5_k)

static inline void hmx_w8a8_q2_k_load_dmin(
        const uint8_t * restrict sb,
        HVX_Vector * restrict v_d,
        HVX_Vector * restrict v_m) {

    const size_t tile_stride = htp_tensor_get_tile_padded_size(HTP_TYPE_Q2_K);
    HVX_Vector v_dd = Q6_V_vzero();
    #pragma clang loop pipeline(disable) unroll(disable)
    for (int j = 0; j < 8; j++) {
        HVX_Vector v = hvx_vmem(sb + (size_t) j * tile_stride + 256);
        v_dd = Q6_V_vmux_QVV(Q6_Q_vsetq_R(16 * j), v_dd, Q6_V_vror_VR(v, (64 - 16 * j) & 127));
    }
    HVX_VectorPred q_lo = Q6_Q_vsetq_R(64);
    HVX_Vector     v_r  = Q6_V_vror_VR(v_dd, 64);
    *v_d = Q6_V_vmux_QVV(q_lo, v_dd, v_r);
    *v_m = Q6_V_vmux_QVV(q_lo, v_r, v_dd);
}

#if __HVX_ARCH__ >= 79
static __attribute__((always_inline)) inline void hmx_w8a8_q2_k_i8_fwht16_sub(
        HVX_Vector v_ql,
        bool is_sub1,
        HVX_Vector mask_03,
        HVX_Vector xa,
        HVX_Vector xb,
        HVX_Vector * restrict h01_lo,
        HVX_Vector * restrict h01_hi,
        HVX_Vector * restrict h23_lo,
        HVX_Vector * restrict h23_hi) {
    HVX_Vector q0 = Q6_V_vand_VV(v_ql, mask_03);
    HVX_Vector q1 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_ql, 2), mask_03);
    HVX_Vector q2 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_ql, 4), mask_03);
    HVX_Vector q3 = Q6_Vub_vlsr_VubR(v_ql, 6);
    q0 = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(q0, xa), xa);
    q1 = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(q1, xb), xb);
    q2 = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(q2, xa), xa);
    q3 = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(q3, xb), xb);
    HVX_Vector t0 = Q6_Vb_vadd_VbVb(q0, q1);
    HVX_Vector t1 = Q6_Vb_vsub_VbVb(q0, q1);
    HVX_Vector t2 = !is_sub1 ? Q6_Vb_vsub_VbVb(q2, q3) : Q6_Vb_vsub_VbVb(q3, q2);
    HVX_Vector t3 = !is_sub1 ? Q6_Vb_vadd_VbVb(q2, q3) : Q6_Vb_vsub_VbVb(Q6_V_vzero(), Q6_Vb_vadd_VbVb(q2, q3));
    HVX_Vector f0 = Q6_Vb_vadd_VbVb(t0, t2);
    HVX_Vector f2 = Q6_Vb_vsub_VbVb(t0, t2);
    HVX_Vector f1 = Q6_Vb_vadd_VbVb(t1, t3);
    HVX_Vector f3 = Q6_Vb_vsub_VbVb(t1, t3);
    hmx_w8a8_fwht32_i8_s12_pair_unpack(f0, f1, h01_lo, h01_hi);
    hmx_w8a8_fwht32_i8_s12_pair_unpack(f2, f3, h23_lo, h23_hi);
}

// Convert stashed FP32 scales in tile_dst[4..7] to Q3 (alpha, 4*beta) in a separate 0-spill SW-pipelined pass.
static __attribute__((noinline)) void hmx_w8a8_q2_k_prep_ab_q3(
        uint8_t * restrict dst_wt,
        size_t dst_tile_stride,
        HVX_Vector v_scale_q_sf,
        uint32_t tiles_per_group) {
    const HVX_Vector v_half_q3 = hvx_vec_splat_f32(1.5f);
    #pragma clang loop unroll(disable)
    for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
        HVX_Vector * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt * dst_tile_stride);
        HVX_Vector a0, b0, a1, b1;
        hmx_w8a8_asym_alpha_beta_q3_sf(tile_dst[4], tile_dst[6], v_scale_q_sf, v_half_q3, &a0, &b0);
        hmx_w8a8_asym_alpha_beta_q3_sf(tile_dst[5], tile_dst[7], v_scale_q_sf, v_half_q3, &a1, &b1);
        tile_dst[4] = a0;
        tile_dst[5] = Q6_Vh_vasl_VhR(b0, 2);
        tile_dst[6] = a1;
        tile_dst[7] = Q6_Vh_vasl_VhR(b1, 2);
    }
}

static __attribute__((noinline)) void hmx_w8a8_q2_k_fwht32_pass2(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        size_t dst_tile_stride,
        uint32_t tiles_per_group,
        HVX_Vector * restrict out_sum,
        HVX_Vector * restrict out_l1) {
    const size_t tile_stride   = htp_tensor_get_tile_padded_size(HTP_TYPE_Q2_K);
    HVX_Vector v_sum0          = Q6_V_vzero();
    HVX_Vector v_l1_0          = Q6_V_vzero();
    const HVX_Vector v_ones_s8 = Q6_Vb_vsplat_R(1);
    const HVX_Vector mask_03   = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector xa        = Q6_V_vsplat_R(0xff000000u);
    const HVX_Vector xb        = Q6_V_vsplat_R(0x00ff0000u);
    const HVX_Vector v_zero    = Q6_V_vzero();
    const HVX_Vector v_pm_xor  = Q6_V_vsplat_R(0xffff0000u);
    const HVX_Vector v_one_h   = Q6_Vh_vsplat_R(1);

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
        const HVX_Vector * vptr     = (const HVX_Vector *) (src_base + (size_t) kt * tile_stride);
        HVX_Vector       * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt * dst_tile_stride);

        HVX_Vector s0_lo01, s0_hi01, s0_lo23, s0_hi23;
        HVX_Vector s1_lo01, s1_hi01, s1_lo23, s1_hi23;
        hmx_w8a8_q2_k_i8_fwht16_sub(vptr[0], false, mask_03, xa, xb, &s0_lo01, &s0_hi01, &s0_lo23, &s0_hi23);
        hmx_w8a8_q2_k_i8_fwht16_sub(vptr[1], true,  mask_03, xa, xb, &s1_lo01, &s1_hi01, &s1_lo23, &s1_hi23);

        HVX_Vector a0    = tile_dst[4];
        HVX_Vector b0_pp = tile_dst[5];
        HVX_Vector a1    = tile_dst[6];
        HVX_Vector b1_pp = tile_dst[7];
        HVX_Vector b0_pm = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(b0_pp, v_pm_xor), v_pm_xor);
        HVX_Vector b1_pm = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(b1_pp, v_pm_xor), v_pm_xor);

        {
            HVX_VectorPair u0_lo = Q6_Wh_vunpack_Vb(s0_lo01);
            HVX_VectorPair u1_lo = Q6_Wh_vunpack_Vb(s1_lo01);
            HVX_VectorPair u0_hi = Q6_Wh_vunpack_Vb(s0_hi01);
            HVX_VectorPair u1_hi = Q6_Wh_vunpack_Vb(s1_hi01);

            HVX_Vector l0  = Q6_Vh_vmpyiacc_VhVhVh(b0_pp, Q6_V_lo_W(u0_lo), a0);
            HVX_Vector l4  = Q6_Vh_vmpyiacc_VhVhVh(b1_pp, Q6_V_lo_W(u1_lo), a1);
            HVX_Vector h0  = Q6_Vh_vmpyiacc_VhVhVh(b0_pm, Q6_V_lo_W(u0_hi), a0);
            HVX_Vector h4  = Q6_Vh_vmpyiacc_VhVhVh(Q6_Vh_vsub_VhVh(v_zero, b1_pm), Q6_V_lo_W(u1_hi), a1);
            HVX_Vector ws0 = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_Vh_vadd_VhVh(h0, h4), Q6_Vh_vadd_VhVh(l0, l4), 6);
            HVX_Vector wd0 = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_Vh_vsub_VhVh(h0, h4), Q6_Vh_vsub_VhVh(l0, l4), 6);
            tile_dst[0] = ws0;
            tile_dst[4] = wd0;
            v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpyacc_VwVbVb(v_sum0, ws0, v_ones_s8), wd0, v_ones_s8);
            v_l1_0 = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpyacc_VwVubVb(v_l1_0, Q6_Vb_vabs_Vb(ws0), v_ones_s8), Q6_Vb_vabs_Vb(wd0), v_ones_s8);

            // Fold odd-t half-down tie adjustment (-1) into b0 before Stage 5 add/sub.
            HVX_Vector l1  = Q6_Vh_vmpyiacc_VhVhVh(Q6_Vh_vsub_VhVh(b0_pp, v_one_h), Q6_V_hi_W(u0_lo), a0);
            HVX_Vector l5  = Q6_Vh_vmpyiacc_VhVhVh(Q6_Vh_vsub_VhVh(v_zero, b1_pp), Q6_V_hi_W(u1_lo), a1);
            HVX_Vector h1  = Q6_Vh_vmpyiacc_VhVhVh(Q6_Vh_vsub_VhVh(b0_pm, v_one_h), Q6_V_hi_W(u0_hi), a0);
            HVX_Vector h5  = Q6_Vh_vmpyiacc_VhVhVh(b1_pm, Q6_V_hi_W(u1_hi), a1);
            HVX_Vector ws1 = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_Vh_vadd_VhVh(h1, h5), Q6_Vh_vadd_VhVh(l1, l5), 6);
            HVX_Vector wd1 = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_Vh_vsub_VhVh(h1, h5), Q6_Vh_vsub_VhVh(l1, l5), 6);
            tile_dst[1] = ws1;
            tile_dst[5] = wd1;
            v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpyacc_VwVbVb(v_sum0, ws1, v_ones_s8), wd1, v_ones_s8);
            v_l1_0 = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpyacc_VwVubVb(v_l1_0, Q6_Vb_vabs_Vb(ws1), v_ones_s8), Q6_Vb_vabs_Vb(wd1), v_ones_s8);
        }

        {
            HVX_VectorPair u0_lo = Q6_Wh_vunpack_Vb(s0_lo23);
            HVX_VectorPair u1_lo = Q6_Wh_vunpack_Vb(s1_lo23);
            HVX_VectorPair u0_hi = Q6_Wh_vunpack_Vb(s0_hi23);
            HVX_VectorPair u1_hi = Q6_Wh_vunpack_Vb(s1_hi23);

            HVX_Vector l2  = Q6_Vh_vmpyiacc_VhVhVh(b0_pp, Q6_V_lo_W(u0_lo), a0);
            HVX_Vector l6  = Q6_Vh_vmpyiacc_VhVhVh(b1_pp, Q6_V_lo_W(u1_lo), a1);
            HVX_Vector h2  = Q6_Vh_vmpyiacc_VhVhVh(Q6_Vh_vsub_VhVh(v_zero, b0_pm), Q6_V_lo_W(u0_hi), a0);
            HVX_Vector h6  = Q6_Vh_vmpyiacc_VhVhVh(b1_pm, Q6_V_lo_W(u1_hi), a1);
            HVX_Vector ws2 = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_Vh_vadd_VhVh(h2, h6), Q6_Vh_vadd_VhVh(l2, l6), 6);
            HVX_Vector wd2 = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_Vh_vsub_VhVh(h2, h6), Q6_Vh_vsub_VhVh(l2, l6), 6);
            tile_dst[2] = ws2;
            tile_dst[6] = wd2;
            v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpyacc_VwVbVb(v_sum0, ws2, v_ones_s8), wd2, v_ones_s8);
            v_l1_0 = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpyacc_VwVubVb(v_l1_0, Q6_Vb_vabs_Vb(ws2), v_ones_s8), Q6_Vb_vabs_Vb(wd2), v_ones_s8);

            HVX_Vector l3  = Q6_Vh_vmpyiacc_VhVhVh(Q6_V_vnot_V(b0_pp), Q6_V_hi_W(u0_lo), a0);
            HVX_Vector l7  = Q6_Vh_vmpyiacc_VhVhVh(b1_pp, Q6_V_hi_W(u1_lo), a1);
            HVX_Vector h3  = Q6_Vh_vmpyiacc_VhVhVh(Q6_Vh_vsub_VhVh(b0_pm, v_one_h), Q6_V_hi_W(u0_hi), a0);
            HVX_Vector h7  = Q6_Vh_vmpyiacc_VhVhVh(b1_pm, Q6_V_hi_W(u1_hi), a1);
            HVX_Vector ws3 = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_Vh_vadd_VhVh(h3, h7), Q6_Vh_vadd_VhVh(l3, l7), 6);
            HVX_Vector wd3 = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_Vh_vsub_VhVh(h3, h7), Q6_Vh_vsub_VhVh(l3, l7), 6);
            tile_dst[3] = ws3;
            tile_dst[7] = wd3;
            v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpyacc_VwVbVb(v_sum0, ws3, v_ones_s8), wd3, v_ones_s8);
            v_l1_0 = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpyacc_VwVubVb(v_l1_0, Q6_Vb_vabs_Vb(ws3), v_ones_s8), Q6_Vb_vabs_Vb(wd3), v_ones_s8);
        }
    }

    *out_sum = v_sum0;
    *out_l1  = v_l1_0;
}
#endif

static __attribute__((always_inline)) inline void rescale_q2_k_weight_superblock_impl(
        const uint8_t * restrict src_base,
        uint8_t * restrict dst_wt,
        float * restrict dst_scales,
        HVX_Vector * restrict bias_out,
        uint32_t tiles_per_group,
        size_t dst_tile_stride,
        bool use_fwht) {

    const size_t     tile_stride = htp_tensor_get_tile_padded_size(HTP_TYPE_Q2_K);
    HVX_Vector v_wmax_sf         = Q6_V_vzero();
    HVX_Vector v_sum0            = Q6_V_vzero();
    HVX_Vector v_sum1            = Q6_V_vzero();
    HVX_Vector v_l1_0            = Q6_V_vzero();
    HVX_Vector v_l1_1            = Q6_V_vzero();

#if __HVX_ARCH__ >= 79
    const HVX_Vector v_qmax_sf = hvx_vec_splat_f32(3.0f);
    const HVX_Vector mask_0f   = Q6_Vb_vsplat_R(0x0F);

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t sb_kt = 0; sb_kt < tiles_per_group; sb_kt += 8) {
        const uint8_t * sb = src_base + (size_t) sb_kt * tile_stride;
        HVX_Vector v_d, v_dm;
        hmx_w8a8_q2_k_load_dmin(sb, &v_d, &v_dm);
        HVX_Vector v_d_sh = Q6_Vh_vshuff_Vh(v_d);
        HVX_Vector v_m_sh = Q6_Vh_vshuff_Vh(v_dm);

        #pragma clang loop unroll(disable)
        for (uint32_t j = 0; j < 8; ++j) {
            const uint8_t * tile_src = sb + (size_t) j * tile_stride;
            HVX_Vector    * tile_dst = (HVX_Vector *) (dst_wt + (size_t) (sb_kt + j) * dst_tile_stride);
            HVX_Vector v_sc = hvx_vmem(tile_src + 256);
            HVX_Vector v_l  = Q6_V_lo_W(Q6_Wuh_vunpack_Vub(Q6_V_vand_VV(v_sc, mask_0f)));
            HVX_Vector v_mn = Q6_V_lo_W(Q6_Wuh_vunpack_Vub(Q6_Vub_vlsr_VubR(v_sc, 4)));
            // Direct F16xF16->F32 avoids the FP16 round-trip of q2_k_unpack_scales.
            HVX_VectorPair vp_d_sf = Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(Q6_Vhf_equals_Vh(v_l)),  v_d_sh);
            HVX_VectorPair vp_m_sf = Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(Q6_Vhf_equals_Vh(v_mn)), v_m_sh);
            HVX_Vector d0 = Q6_V_lo_W(vp_d_sf);
            HVX_Vector d1 = Q6_V_hi_W(vp_d_sf);
            HVX_Vector m0 = Q6_V_lo_W(vp_m_sf);
            HVX_Vector m1 = Q6_V_hi_W(vp_m_sf);
            // Stash unpacked FP32 scales in dst tile upper half; read before tile_dst is written in Pass 2.
            tile_dst[4] = d0;
            tile_dst[5] = d1;
            tile_dst[6] = m0;
            tile_dst[7] = m1;
            v_wmax_sf = hmx_w8a8_asym_update_wmax_sf(v_wmax_sf, d0, m0, v_qmax_sf);
            v_wmax_sf = hmx_w8a8_asym_update_wmax_sf(v_wmax_sf, d1, m1, v_qmax_sf);
        }
    }

    HVX_Vector v_scale_q_sf = hmx_w8a8_scale_sf_from_max_f32(v_wmax_sf, use_fwht ? 1016.0f : 8128.0f);

    if (!use_fwht) {
        const HVX_Vector mask_0003 = Q6_Vh_vsplat_R(0x0003);
        const HVX_Vector v_ones_s8 = Q6_Vb_vsplat_R(1);
        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t kt = 0; kt < tiles_per_group; ++kt) {
            const HVX_Vector * vptr     = (const HVX_Vector *) (src_base + (size_t) kt * tile_stride);
            HVX_Vector       * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt * dst_tile_stride);

            HVX_Vector v_alpha_h[2], v_beta_h[2];
            hmx_w8a8_asym_alpha_beta_sf(tile_dst[4], tile_dst[6], v_scale_q_sf, &v_alpha_h[0], &v_beta_h[0]);
            hmx_w8a8_asym_alpha_beta_sf(tile_dst[5], tile_dst[7], v_scale_q_sf, &v_alpha_h[1], &v_beta_h[1]);

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                HVX_Vector v   = vptr[sub];
                HVX_Vector ah  = v_alpha_h[sub];
                HVX_Vector bh  = v_beta_h[sub];
                HVX_Vector p0e = Q6_Vh_vmpyiacc_VhVhVh(bh, Q6_V_vand_VV(v, mask_0003), ah);
                HVX_Vector p0o = Q6_Vh_vmpyiacc_VhVhVh(bh, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v, 8),  mask_0003), ah);
                HVX_Vector p1e = Q6_Vh_vmpyiacc_VhVhVh(bh, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v, 2),  mask_0003), ah);
                HVX_Vector p1o = Q6_Vh_vmpyiacc_VhVhVh(bh, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v, 10), mask_0003), ah);
                HVX_Vector p2e = Q6_Vh_vmpyiacc_VhVhVh(bh, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v, 4),  mask_0003), ah);
                HVX_Vector p2o = Q6_Vh_vmpyiacc_VhVhVh(bh, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v, 12), mask_0003), ah);
                HVX_Vector p3e = Q6_Vh_vmpyiacc_VhVhVh(bh, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v, 6),  mask_0003), ah);
                HVX_Vector p3o = Q6_Vh_vmpyiacc_VhVhVh(bh, Q6_Vuh_vlsr_VuhR(v, 14), ah);
                HVX_Vector W0, W1, W2, W3;
                hmx_w8a8_pack_q6_pair(p0o, p0e, p1o, p1e, &W0, &W1);
                hmx_w8a8_pack_q6_pair(p2o, p2e, p3o, p3e, &W2, &W3);
                tile_dst[4 * sub + 0] = W0;
                tile_dst[4 * sub + 1] = W1;
                tile_dst[4 * sub + 2] = W2;
                tile_dst[4 * sub + 3] = W3;
                v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpyacc_VwVbVb(v_sum0, W0, v_ones_s8), W2, v_ones_s8);
                v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpyacc_VwVbVb(v_sum1, W1, v_ones_s8), W3, v_ones_s8);
                v_l1_0 = Q6_Vw_vrmpyacc_VwVubVb(v_l1_0, Q6_Vb_vadd_VbVb(Q6_Vb_vabs_Vb(W0), Q6_Vb_vabs_Vb(W1)), v_ones_s8);
                v_l1_1 = Q6_Vw_vrmpyacc_VwVubVb(v_l1_1, Q6_Vb_vadd_VbVb(Q6_Vb_vabs_Vb(W2), Q6_Vb_vabs_Vb(W3)), v_ones_s8);
            }
        }
    } else {
        // Exact-before-scale int8 FWHT16 on rs*q (in [-48,+48]), then fuse alpha*S + (+/-4)*beta with Stage 5.
        hmx_w8a8_q2_k_prep_ab_q3(dst_wt, dst_tile_stride, v_scale_q_sf, tiles_per_group);
        hmx_w8a8_q2_k_fwht32_pass2(src_base, dst_wt, dst_tile_stride, tiles_per_group, &v_sum0, &v_l1_0);
    }
#else
    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    const HVX_Vector v_qmax_qf = hvx_vec_f32_to_qf32(hvx_vec_splat_f32(3.0f));

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t sb_kt = 0; sb_kt < tiles_per_group; sb_kt += 8) {
        const uint8_t * sb = src_base + (size_t) sb_kt * tile_stride;
        HVX_Vector v_d, v_dm;
        hmx_w8a8_q2_k_load_dmin(sb, &v_d, &v_dm);

        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t j = 0; j < 8; ++j) {
            const uint8_t * tile_src = sb + (size_t) j * tile_stride;
            HVX_Vector v_D, v_M;
            q2_k_unpack_scales(tile_src, v_d, v_dm, &v_D, &v_M);
            HVX_VectorPair vp_d_qf = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_D), v_one_f16);
            HVX_VectorPair vp_m_qf = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_M), v_one_f16);
            v_wmax_sf = hmx_w8a8_asym_update_wmax_qf(v_wmax_sf, Q6_V_lo_W(vp_d_qf), Q6_V_lo_W(vp_m_qf), v_qmax_qf);
            v_wmax_sf = hmx_w8a8_asym_update_wmax_qf(v_wmax_sf, Q6_V_hi_W(vp_d_qf), Q6_V_hi_W(vp_m_qf), v_qmax_qf);
        }
    }

    HVX_Vector v_scale_q6_qf = hmx_w8a8_scale_qf_from_max_f32(v_wmax_sf, 8128.0f);

    #pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t sb_kt = 0; sb_kt < tiles_per_group; sb_kt += 8) {
        const uint8_t * sb = src_base + (size_t) sb_kt * tile_stride;
        HVX_Vector v_d, v_dm;
        hmx_w8a8_q2_k_load_dmin(sb, &v_d, &v_dm);

        #pragma clang loop pipeline(disable) unroll(disable)
        for (uint32_t j = 0; j < 8; ++j) {
            const uint32_t     kt       = sb_kt + j;
            const uint8_t    * tile_src = sb + (size_t) j * tile_stride;
            const HVX_Vector * vptr     = (const HVX_Vector *) tile_src;
            HVX_Vector       * tile_dst = (HVX_Vector *) (dst_wt + (size_t) kt * dst_tile_stride);

            HVX_Vector v_D, v_M;
            q2_k_unpack_scales(tile_src, v_d, v_dm, &v_D, &v_M);

            HVX_Vector fwht_lo[8], fwht_hi[8];
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                HVX_Vector v_D_sub = (sub == 0) ? v_D : Q6_V_vror_VR(v_D, 64);
                HVX_Vector v_M_sub = (sub == 0) ? v_M : Q6_V_vror_VR(v_M, 64);
                HVX_Vector v_d_qf  = Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_D_sub), v_one_f16));
                HVX_Vector v_m_qf  = Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_M_sub), v_one_f16));
                HVX_Vector v_alpha_h, v_beta_h;
                hmx_w8a8_asym_alpha_beta_wb(v_d_qf, v_m_qf, v_scale_q6_qf, &v_alpha_h, &v_beta_h);

                const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
                for (int p = 0; p < 2; ++p) {
                    const int  i    = 2 * sub + p;
                    HVX_Vector v_q0 = unpack_q3_k_low2(vptr, 2 * i + 0, mask_03);
                    HVX_Vector v_q1 = unpack_q3_k_low2(vptr, 2 * i + 1, mask_03);
                    hmx_w8a8_rescale_asym_pair_wb_ex(v_q0, v_q1, v_alpha_h, v_beta_h, tile_dst, i, &v_sum0, &v_sum1, &v_l1_0, &v_l1_1, fwht_lo, fwht_hi, use_fwht);
                }
            }
            if (use_fwht) {
                hmx_w8a8_fwht32_s345_store(fwht_lo, fwht_hi, tile_dst, &v_sum0, &v_l1_0, 6);
            }
        }
    }
#endif

    HVX_Vector v_sum_w = use_fwht ? v_sum0 : Q6_Vw_vadd_VwVw(v_sum0, v_sum1);
    HVX_Vector v_l1_w  = use_fwht ? v_l1_0 : Q6_Vw_vadd_VwVw(v_l1_0, v_l1_1);
    hmx_w8a8_emit_scales_and_bias(v_wmax_sf, use_fwht ? (0.25f / 127.0f) : (1.0f / 127.0f), v_sum_w, v_l1_w, dst_scales, bias_out);
}
DEFINE_RESCALE_WEIGHT_SUPERBLOCK_BOTH_ENTRIES(q2_k)

#define RESOLVE_RESCALE_FNS(NAME)                                                      \
    *fn_2k   = use_fwht ? rescale_##NAME##_fwht32_weight_superblock_2k                 \
                            : rescale_##NAME##_weight_superblock_2k;                   \
    *fn_tail = use_fwht ? rescale_##NAME##_fwht32_weight_superblock_tail               \
                            : rescale_##NAME##_weight_superblock_tail

static inline void resolve_int_weight_rescale_fns(
        int32_t weight_type,
        bool use_fwht,
        int_rescale_superblock_fn_t * restrict fn_2k,
        int_rescale_superblock_fn_t * restrict fn_tail,
        int_rescale_subblock_fn_t * restrict fn_range,
        float * restrict scale_mul) {
    *fn_range  = NULL;
    *scale_mul = 0.0f;
    switch (weight_type) {
        case HTP_TYPE_Q4_0:
            RESOLVE_RESCALE_FNS(q4_0);
            *fn_range  = use_fwht ? rescale_q4_0_fwht32_weight_subblock_range : rescale_q4_0_weight_subblock_range;
            *scale_mul = use_fwht ? (2.0f / 127.0f) : (8.0f / 127.0f);
            break;
        case HTP_TYPE_Q8_0:
            RESOLVE_RESCALE_FNS(q8_0);
            *fn_range  = use_fwht ? rescale_q8_0_fwht32_weight_subblock_range : rescale_q8_0_weight_subblock_range;
            *scale_mul = use_fwht ? (32.0f / 127.0f) : (128.0f / 127.0f);
            break;
        case HTP_TYPE_IQ4_NL:
        case HTP_TYPE_IQ4_XS:
            RESOLVE_RESCALE_FNS(iq4_nl);
            *fn_range  = use_fwht ? rescale_iq4_nl_fwht32_weight_subblock_range : rescale_iq4_nl_weight_subblock_range;
            *scale_mul = use_fwht ? (32.0f / 127.0f) : (128.0f / 127.0f);
            break;
        case HTP_TYPE_MXFP4:   RESOLVE_RESCALE_FNS(mxfp4);   break;
        case HTP_TYPE_Q5_0:    RESOLVE_RESCALE_FNS(q5_0);    break;
        case HTP_TYPE_Q1_0:
            RESOLVE_RESCALE_FNS(q1_0);
            *fn_range  = use_fwht ? rescale_q1_0_fwht32_weight_subblock_range : rescale_q1_0_weight_subblock_range;
            *scale_mul = use_fwht ? (0.5f / 127.0f) : (1.0f / 127.0f);
            break;
        case HTP_TYPE_Q2_0:
            RESOLVE_RESCALE_FNS(q2_0);
            *fn_range  = use_fwht ? rescale_q2_0_fwht32_weight_subblock_range : rescale_q2_0_weight_subblock_range;
#if __HVX_ARCH__ >= 79
            *scale_mul = use_fwht ? (0.5f / 127.0f) : (2.0f / 127.0f);
#else
            *scale_mul = use_fwht ? (0.5f / 127.0f) : (4.0f / 127.0f);
#endif
            break;
        case HTP_TYPE_PTQ1_0:
            RESOLVE_RESCALE_FNS(ptq1_0);
            *fn_range  = use_fwht ? rescale_ptq1_0_fwht32_weight_subblock_range : rescale_ptq1_0_weight_subblock_range;
            *scale_mul = use_fwht ? (0.5f / 127.0f) : (1.0f / 127.0f);
            break;
        case HTP_TYPE_NVFP4:   RESOLVE_RESCALE_FNS(nvfp4);   break;
        case HTP_TYPE_F8_E4M3: RESOLVE_RESCALE_FNS(f8_e4m3); break;
        case HTP_TYPE_Q3_K:    RESOLVE_RESCALE_FNS(q3_k);    break;
        case HTP_TYPE_Q6_K:    RESOLVE_RESCALE_FNS(q6_k);    break;
        case HTP_TYPE_IQ2_XXS:
            RESOLVE_RESCALE_FNS(iq2_xxs);
            *fn_range  = use_fwht ? rescale_iq2_xxs_fwht32_weight_subblock_range : rescale_iq2_xxs_weight_subblock_range;
            *scale_mul = use_fwht ? (0.03125f * 43.0f / 127.0f) : (0.125f * 43.0f / 127.0f);
            break;
        case HTP_TYPE_IQ2_XS:
            RESOLVE_RESCALE_FNS(iq2_xs);
            *fn_range  = use_fwht ? rescale_iq2_xs_fwht32_weight_subblock_range : rescale_iq2_xs_weight_subblock_range;
#if __HVX_ARCH__ >= 79
            *scale_mul = use_fwht ? ((43.0f * 16.0f) / (63.0f * 127.0f)) : ((43.0f * 128.0f) / (127.0f * 127.0f));
#else
            *scale_mul = use_fwht ? ((43.0f * 32.0f) / (127.0f * 127.0f)) : ((43.0f * 128.0f) / (127.0f * 127.0f));
#endif
            break;
        case HTP_TYPE_IQ1_S:
            RESOLVE_RESCALE_FNS(iq1_s);
            *fn_range  = use_fwht ? rescale_iq1_s_fwht32_weight_subblock_range : rescale_iq1_s_weight_subblock_range;
            *scale_mul = use_fwht ? (32.0f / (14.0f * 127.0f)) : (128.0f / (14.0f * 127.0f));
            break;
        case HTP_TYPE_IQ3_XXS: RESOLVE_RESCALE_FNS(iq3_xxs); break;
        case HTP_TYPE_IQ3_S:   RESOLVE_RESCALE_FNS(iq3_s);   break;
        case HTP_TYPE_Q4_1:
        case HTP_TYPE_Q4_K:    RESOLVE_RESCALE_FNS(q4_1);    break;
        case HTP_TYPE_Q5_1:
        case HTP_TYPE_Q5_K:    RESOLVE_RESCALE_FNS(q5_k);    break;
        case HTP_TYPE_Q2_K:    RESOLVE_RESCALE_FNS(q2_k);    break;
        default:               *fn_2k = NULL; *fn_tail = NULL; break;
    }
}
#undef RESOLVE_RESCALE_FNS

static inline void rescale_int_weight_unit(
        const int_weight_rescale_state_t * state,
        uint32_t ct,
        uint32_t g,
        uint32_t u) {

    const uint32_t                    n_k_tiles         = state->n_k_tiles;
    const uint32_t                    n_groups          = state->n_groups;
    const uint32_t                    tail_tiles        = state->tail_tiles;
    const uint32_t                    aligned_tile_size = state->aligned_tile_size;
    const uint32_t                    raw_shift         = state->raw_shift;
    const int_rescale_superblock_fn_t rescale_2k_fn     = state->rescale_2k_fn;
    const int_rescale_superblock_fn_t tail_fn           = (tail_tiles == HTP_MM_HMX_W8A8_KGROUP_TILES)
                                                        ? rescale_2k_fn
                                                        : state->rescale_tail_fn;
    const uint32_t                    n_col_paired      = state->n_col_tiles & ~1u;
    const bool                        is_full_group     = (g + 1u < n_groups);
    const size_t                      kt_group_start    = (size_t) g * HTP_MM_HMX_W8A8_KGROUP_TILES;
    const size_t                      kt_start          = (size_t) ct * n_k_tiles + kt_group_start;
    const uint32_t                    tiles_in_group    = is_full_group ? HTP_MM_HMX_W8A8_KGROUP_TILES : tail_tiles;
    const int_rescale_superblock_fn_t fn                = is_full_group ? rescale_2k_fn : tail_fn;
    const uint8_t *                   src_base          = state->src_raw + (kt_start >> raw_shift) * aligned_tile_size;
    uint8_t * dst_wt;
    size_t    dst_tile_stride;
    if (ct < n_col_paired) {
        // Interleave paired column tiles (2*jp, 2*jp+1) into 2048B K-tiles for weight.b:deep.
        dst_wt          = state->dst_wt_base
                        + ((size_t) (ct & ~1u) * n_k_tiles + kt_group_start * 2 + (ct & 1u)) * HTP_MM_HMX_WEIGHT_B_TILE_SIZE;
        dst_tile_stride = 2 * HTP_MM_HMX_WEIGHT_B_TILE_SIZE;
    } else {
        dst_wt          = state->dst_wt_base + kt_start * HTP_MM_HMX_WEIGHT_B_TILE_SIZE;
        dst_tile_stride = HTP_MM_HMX_WEIGHT_B_TILE_SIZE;
    }
    float *      dst_scales = state->dst_scales_base + (size_t) u * 32;
    HVX_Vector * bias_out   = (HVX_Vector *) (state->dst_bias_base + (size_t) u * (2 * HTP_MM_HMX_BIAS_BANK_SIZE));

    fn(src_base, dst_wt, dst_scales, bias_out, tiles_in_group, dst_tile_stride);
    if (state->w_scale) {
        HVX_Vector v_ws = hvx_vmem(state->w_scale + (size_t) ct * state->w_scale_ct_stride);
        *(HVX_Vector *) dst_scales = hvx_vec_mul_f32_f32(*(const HVX_Vector *) dst_scales, v_ws);
    }
}

static void rescale_int_weight_to_int8_task(
        const int_weight_rescale_state_t * state,
        uint32_t start_unit,
        uint32_t end_unit) {

    const uint32_t n_groups = state->n_groups;
    uint32_t       ct       = fastdiv(start_unit, &state->n_groups_div);
    uint32_t       g        = start_unit - ct * n_groups;

    for (uint32_t u = start_unit; u < end_unit; ++u) {
        rescale_int_weight_unit(state, ct, g, u);
        if (++g == n_groups) {
            g = 0;
            ++ct;
        }
    }
}

static inline void quantize_f16_quad_step_to_u8_sm(
        uint8_t * restrict tile_row_base,
        uint32_t kt,
        uint32_t rg,
        HVX_Vector vh0,
        HVX_Vector vh1,
        HVX_Vector vh2,
        HVX_Vector vh3,
        HVX_Vector v_inv0_qf,
        HVX_Vector v_inv1_qf,
        HVX_Vector v_inv2_qf,
        HVX_Vector v_inv3_qf,
        HVX_Vector v_one_f16,
        HVX_Vector v_min_u8,
        HVX_Vector v_max_u8) {

#if __HVX_ARCH__ >= 81
    (void) v_min_u8;
    (void) v_max_u8;

    // On >= v81, v_inv*_qf carries IEEE SF32 scales from hmx_w8a8_f16_inv_scales_quad.
    HVX_VectorPair vp0 = Q6_Wsf_vmpy_VhfVhf(vh0, v_one_f16);
    HVX_VectorPair vp1 = Q6_Wsf_vmpy_VhfVhf(vh1, v_one_f16);
    HVX_VectorPair vp2 = Q6_Wsf_vmpy_VhfVhf(vh2, v_one_f16);
    HVX_VectorPair vp3 = Q6_Wsf_vmpy_VhfVhf(vh3, v_one_f16);

    HVX_Vector hf0 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
        Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vp0), v_inv0_qf),
        Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vp0), v_inv0_qf)));
    HVX_Vector hf1 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
        Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vp1), v_inv1_qf),
        Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vp1), v_inv1_qf)));
    HVX_Vector hf2 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
        Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vp2), v_inv2_qf),
        Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vp2), v_inv2_qf)));
    HVX_Vector hf3 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
        Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vp3), v_inv3_qf),
        Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vp3), v_inv3_qf)));

    hmx_pack_hf_quad_to_u8_cm_pair(tile_row_base, kt, rg, hf0, hf1, hf2, hf3);
#else
    HVX_VectorPair vp0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vh0), v_one_f16);
    HVX_VectorPair vp1 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vh1), v_one_f16);
    HVX_VectorPair vp2 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vh2), v_one_f16);
    HVX_VectorPair vp3 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vh3), v_one_f16);

    {
        HVX_Vector y0 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(vp0), v_inv0_qf));
        HVX_Vector y1 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(vp1), v_inv1_qf));
        HVX_Vector y2 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(vp2), v_inv2_qf));
        HVX_Vector y3 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(vp3), v_inv3_qf));
        HVX_Vector vh01 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y1, y0), v_min_u8), v_max_u8);
        HVX_Vector vh23 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y3, y2), v_min_u8), v_max_u8);
        ((HVX_Vector *) (tile_row_base + (size_t) (kt + 0) * HTP_MM_HMX_TILE_SIZE))[rg] = Q6_Vb_vpacke_VhVh(vh23, vh01);
    }
    {
        HVX_Vector y0 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(vp0), v_inv0_qf));
        HVX_Vector y1 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(vp1), v_inv1_qf));
        HVX_Vector y2 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(vp2), v_inv2_qf));
        HVX_Vector y3 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(vp3), v_inv3_qf));
        HVX_Vector vh01 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y1, y0), v_min_u8), v_max_u8);
        HVX_Vector vh23 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y3, y2), v_min_u8), v_max_u8);
        ((HVX_Vector *) (tile_row_base + (size_t) (kt + 1) * HTP_MM_HMX_TILE_SIZE))[rg] = Q6_Vb_vpacke_VhVh(vh23, vh01);
    }
#endif
}

static __attribute__((noinline)) void quantize_act_superblock_quad_f32_to_u8_sm_2k(
        uint8_t * restrict tile_row_base,
        float * restrict d_a_out,
        const float * restrict p0,
        const float * restrict p1,
        const float * restrict p2,
        const float * restrict p3,
        uint32_t rg,
        uint32_t k_start,
        uint32_t valid_rows) {

    const float * p0_base       = p0 + k_start;
    const float * p1_base       = p1 + k_start;
    const float * p2_base       = p2 + k_start;
    const float * p3_base       = p3 + k_start;
    uint8_t     * tile_dst_base = tile_row_base + (size_t) (k_start >> 5) * HTP_MM_HMX_TILE_SIZE;

    assert(hex_is_aligned(p0_base, 128));
    assert(hex_is_aligned(p1_base, 128));
    assert(hex_is_aligned(p2_base, 128));
    assert(hex_is_aligned(p3_base, 128));

    HVX_Vector vmax0 = Q6_V_vzero();
    HVX_Vector vmax1 = Q6_V_vzero();
    HVX_Vector vmax2 = Q6_V_vzero();
    HVX_Vector vmax3 = Q6_V_vzero();

    for (uint32_t kt = 0; kt < HTP_MM_HMX_W8A8_KGROUP_TILES; ++kt) {
        const uint32_t off = kt * 32;
        HVX_Vector vx0 = hvx_vmem(p0_base + off);
        HVX_Vector vx1 = hvx_vmem(p1_base + off);
        HVX_Vector vx2 = hvx_vmem(p2_base + off);
        HVX_Vector vx3 = hvx_vmem(p3_base + off);
        vmax0 = Q6_Vsf_vmax_VsfVsf(vmax0, hvx_vec_abs_f32(vx0));
        vmax1 = Q6_Vsf_vmax_VsfVsf(vmax1, hvx_vec_abs_f32(vx1));
        vmax2 = Q6_Vsf_vmax_VsfVsf(vmax2, hvx_vec_abs_f32(vx2));
        vmax3 = Q6_Vsf_vmax_VsfVsf(vmax3, hvx_vec_abs_f32(vx3));
    }

    HVX_Vector v_m4 = hmx_w8a8_reduce_max_quad_f32(vmax0, vmax1, vmax2, vmax3, valid_rows);
    HVX_Vector v_inv0, v_inv1, v_inv2, v_inv3;
    hmx_w8a8_f32_inv_scales_quad(v_m4, d_a_out, &v_inv0, &v_inv1, &v_inv2, &v_inv3);

#if __HVX_ARCH__ >= 81
    for (uint32_t step = 0; step < HTP_MM_HMX_W8A8_KGROUP_TILES / 2; ++step) {
        const uint32_t off = step * 64;
        HVX_Vector hf0 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p0_base + off + 32), v_inv0),
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p0_base + off + 0),  v_inv0)));
        HVX_Vector hf1 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p1_base + off + 32), v_inv1),
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p1_base + off + 0),  v_inv1)));
        HVX_Vector hf2 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p2_base + off + 32), v_inv2),
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p2_base + off + 0),  v_inv2)));
        HVX_Vector hf3 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p3_base + off + 32), v_inv3),
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p3_base + off + 0),  v_inv3)));

        hmx_pack_hf_quad_shuff_to_u8_cm_pair(tile_dst_base, step * 2, rg, hf0, hf1, hf2, hf3);
    }
#else
    const HVX_Vector v_min_u8  = Q6_Vh_vsplat_R(1);
    const HVX_Vector v_max_u8  = Q6_Vh_vsplat_R(255);

    for (uint32_t kt = 0; kt < HTP_MM_HMX_W8A8_KGROUP_TILES; ++kt) {
        const uint32_t off = kt * 32;
        HVX_Vector vx0 = hvx_vmem(p0_base + off);
        HVX_Vector vx1 = hvx_vmem(p1_base + off);
        HVX_Vector vx2 = hvx_vmem(p2_base + off);
        HVX_Vector vx3 = hvx_vmem(p3_base + off);

        HVX_Vector y0 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx0, v_inv0));
        HVX_Vector y1 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx1, v_inv1));
        HVX_Vector y2 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx2, v_inv2));
        HVX_Vector y3 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx3, v_inv3));

        HVX_Vector vh01 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y1, y0), v_min_u8), v_max_u8);
        HVX_Vector vh23 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y3, y2), v_min_u8), v_max_u8);
        HVX_Vector v_u8 = Q6_Vb_vpacke_VhVh(vh23, vh01);

        ((HVX_Vector *) (tile_dst_base + (size_t) kt * HTP_MM_HMX_TILE_SIZE))[rg] = v_u8;
    }
#endif
}

// Quantize one superblock g (k_group columns, multiple of 32) of a 4-row FP32 group into W8A8 SM 64x32 tiles.
static __attribute__((noinline)) void quantize_act_superblock_quad_f32_to_u8_sm(
        uint8_t * restrict tile_row_base,
        float * restrict d_a_out,
        const float * restrict p0,
        const float * restrict p1,
        const float * restrict p2,
        const float * restrict p3,
        uint32_t rg,
        uint32_t k_start,
        uint32_t k_group,
        uint32_t k_valid,
        uint32_t valid_rows) {

    assert(hex_is_aligned(p0 + k_start, 128));
    assert(hex_is_aligned(p1 + k_start, 128));
    assert(hex_is_aligned(p2 + k_start, 128));
    assert(hex_is_aligned(p3 + k_start, 128));

    const uint32_t k_end      = k_start + k_group;
    const uint32_t c_end_full = (k_end <= k_valid) ? k_end
                              : ((k_valid > k_start) ? (k_start + ((k_valid - k_start) & ~31u)) : k_start);
    HVX_Vector vmax0 = Q6_V_vzero();
    HVX_Vector vmax1 = Q6_V_vzero();
    HVX_Vector vmax2 = Q6_V_vzero();
    HVX_Vector vmax3 = Q6_V_vzero();

    for (uint32_t c = k_start; c < c_end_full; c += 32) {
        HVX_Vector vx0 = hvx_vmem(p0 + c);
        HVX_Vector vx1 = hvx_vmem(p1 + c);
        HVX_Vector vx2 = hvx_vmem(p2 + c);
        HVX_Vector vx3 = hvx_vmem(p3 + c);
        vmax0 = Q6_Vsf_vmax_VsfVsf(vmax0, hvx_vec_abs_f32(vx0));
        vmax1 = Q6_Vsf_vmax_VsfVsf(vmax1, hvx_vec_abs_f32(vx1));
        vmax2 = Q6_Vsf_vmax_VsfVsf(vmax2, hvx_vec_abs_f32(vx2));
        vmax3 = Q6_Vsf_vmax_VsfVsf(vmax3, hvx_vec_abs_f32(vx3));
    }
    if (c_end_full < k_end && c_end_full < k_valid) {
        const uint32_t c    = c_end_full;
        const uint32_t rem  = k_valid - c;
        HVX_VectorPred mask = Q6_Q_vsetq2_R(rem * sizeof(float));
        HVX_Vector vx0 = Q6_V_vmux_QVV(mask, hvx_vmem(p0 + c), Q6_V_vzero());
        HVX_Vector vx1 = Q6_V_vmux_QVV(mask, hvx_vmem(p1 + c), Q6_V_vzero());
        HVX_Vector vx2 = Q6_V_vmux_QVV(mask, hvx_vmem(p2 + c), Q6_V_vzero());
        HVX_Vector vx3 = Q6_V_vmux_QVV(mask, hvx_vmem(p3 + c), Q6_V_vzero());
        vmax0 = Q6_Vsf_vmax_VsfVsf(vmax0, hvx_vec_abs_f32(vx0));
        vmax1 = Q6_Vsf_vmax_VsfVsf(vmax1, hvx_vec_abs_f32(vx1));
        vmax2 = Q6_Vsf_vmax_VsfVsf(vmax2, hvx_vec_abs_f32(vx2));
        vmax3 = Q6_Vsf_vmax_VsfVsf(vmax3, hvx_vec_abs_f32(vx3));
    }

    HVX_Vector v_m4 = hmx_w8a8_reduce_max_quad_f32(vmax0, vmax1, vmax2, vmax3, valid_rows);
    HVX_Vector v_inv0, v_inv1, v_inv2, v_inv3;
    hmx_w8a8_f32_inv_scales_quad(v_m4, d_a_out, &v_inv0, &v_inv1, &v_inv2, &v_inv3);

    const HVX_Vector v_min_u8  = Q6_Vh_vsplat_R(1);
    const HVX_Vector v_max_u8  = Q6_Vh_vsplat_R(255);

#if __HVX_ARCH__ >= 81
    const uint32_t c_end_full_64 = k_start + ((c_end_full - k_start) & ~63u);
    for (uint32_t c = k_start; c < c_end_full_64; c += 64) {
        HVX_Vector hf0 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p0 + c + 32), v_inv0),
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p0 + c + 0),  v_inv0)));
        HVX_Vector hf1 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p1 + c + 32), v_inv1),
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p1 + c + 0),  v_inv1)));
        HVX_Vector hf2 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p2 + c + 32), v_inv2),
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p2 + c + 0),  v_inv2)));
        HVX_Vector hf3 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p3 + c + 32), v_inv3),
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p3 + c + 0),  v_inv3)));
        hmx_pack_hf_quad_shuff_to_u8_cm_pair(tile_row_base, c >> 5, rg, hf0, hf1, hf2, hf3);
    }
#else
    const uint32_t c_end_full_64 = k_start;
#endif
    for (uint32_t c = c_end_full_64; c < c_end_full; c += 32) {
        HVX_Vector vx0 = hvx_vmem(p0 + c);
        HVX_Vector vx1 = hvx_vmem(p1 + c);
        HVX_Vector vx2 = hvx_vmem(p2 + c);
        HVX_Vector vx3 = hvx_vmem(p3 + c);

        HVX_Vector y0 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx0, v_inv0));
        HVX_Vector y1 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx1, v_inv1));
        HVX_Vector y2 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx2, v_inv2));
        HVX_Vector y3 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx3, v_inv3));

        HVX_Vector vh01 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y1, y0), v_min_u8), v_max_u8);
        HVX_Vector vh23 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y3, y2), v_min_u8), v_max_u8);
        HVX_Vector v_u8 = Q6_Vb_vpacke_VhVh(vh23, vh01);

        uint32_t kt = c >> 5;
        ((HVX_Vector *) (tile_row_base + (size_t) kt * HTP_MM_HMX_TILE_SIZE))[rg] = v_u8;
    }
    for (uint32_t c = c_end_full; c < k_end; c += 32) {
        HVX_Vector vx0 = Q6_V_vzero();
        HVX_Vector vx1 = Q6_V_vzero();
        HVX_Vector vx2 = Q6_V_vzero();
        HVX_Vector vx3 = Q6_V_vzero();
        if (c < k_valid) {
            uint32_t rem        = k_valid - c;
            HVX_VectorPred mask = Q6_Q_vsetq2_R(rem * sizeof(float));
            vx0 = Q6_V_vmux_QVV(mask, hvx_vmem(p0 + c), Q6_V_vzero());
            vx1 = Q6_V_vmux_QVV(mask, hvx_vmem(p1 + c), Q6_V_vzero());
            vx2 = Q6_V_vmux_QVV(mask, hvx_vmem(p2 + c), Q6_V_vzero());
            vx3 = Q6_V_vmux_QVV(mask, hvx_vmem(p3 + c), Q6_V_vzero());
        }
        HVX_Vector y0 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx0, v_inv0));
        HVX_Vector y1 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx1, v_inv1));
        HVX_Vector y2 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx2, v_inv2));
        HVX_Vector y3 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx3, v_inv3));

        HVX_Vector vh01 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y1, y0), v_min_u8), v_max_u8);
        HVX_Vector vh23 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y3, y2), v_min_u8), v_max_u8);
        HVX_Vector v_u8 = Q6_Vb_vpacke_VhVh(vh23, vh01);

        uint32_t kt = c >> 5;
        ((HVX_Vector *) (tile_row_base + (size_t) kt * HTP_MM_HMX_TILE_SIZE))[rg] = v_u8;
    }
}

static __attribute__((noinline)) void quantize_act_superblock_quad_f16_to_u8_sm_2k(
        uint8_t * restrict tile_row_base,
        float * restrict d_a_out,
        const __fp16 * restrict p0,
        const __fp16 * restrict p1,
        const __fp16 * restrict p2,
        const __fp16 * restrict p3,
        uint32_t rg,
        uint32_t k_start,
        uint32_t valid_rows) {

    const __fp16 * p0_base       = p0 + k_start;
    const __fp16 * p1_base       = p1 + k_start;
    const __fp16 * p2_base       = p2 + k_start;
    const __fp16 * p3_base       = p3 + k_start;
    uint8_t      * tile_dst_base = tile_row_base + (size_t) (k_start >> 5) * HTP_MM_HMX_TILE_SIZE;

    assert(hex_is_aligned(p0_base, 128));
    assert(hex_is_aligned(p1_base, 128));
    assert(hex_is_aligned(p2_base, 128));
    assert(hex_is_aligned(p3_base, 128));

    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    const HVX_Vector v_abs_f16 = Q6_Vh_vsplat_R(0x7fff);
    HVX_Vector vmax_hf0 = Q6_V_vzero();
    HVX_Vector vmax_hf1 = Q6_V_vzero();
    HVX_Vector vmax_hf2 = Q6_V_vzero();
    HVX_Vector vmax_hf3 = Q6_V_vzero();

    for (uint32_t step = 0; step < HTP_MM_HMX_W8A8_KGROUP_TILES / 2; ++step) {
        const uint32_t off = step * 64;
        HVX_Vector vh0 = hvx_vmem(p0_base + off);
        HVX_Vector vh1 = hvx_vmem(p1_base + off);
        HVX_Vector vh2 = hvx_vmem(p2_base + off);
        HVX_Vector vh3 = hvx_vmem(p3_base + off);
        vmax_hf0 = Q6_Vhf_vmax_VhfVhf(vmax_hf0, Q6_V_vand_VV(vh0, v_abs_f16));
        vmax_hf1 = Q6_Vhf_vmax_VhfVhf(vmax_hf1, Q6_V_vand_VV(vh1, v_abs_f16));
        vmax_hf2 = Q6_Vhf_vmax_VhfVhf(vmax_hf2, Q6_V_vand_VV(vh2, v_abs_f16));
        vmax_hf3 = Q6_Vhf_vmax_VhfVhf(vmax_hf3, Q6_V_vand_VV(vh3, v_abs_f16));
    }

    HVX_Vector v_m4 = hmx_w8a8_reduce_max_quad_f16(vmax_hf0, vmax_hf1, vmax_hf2, vmax_hf3, v_one_f16, valid_rows);

    const HVX_Vector v_min_u8  = Q6_Vh_vsplat_R(1);
    const HVX_Vector v_max_u8  = Q6_Vh_vsplat_R(255);

    HVX_Vector v_inv0, v_inv1, v_inv2, v_inv3;
#if __HVX_ARCH__ >= 81
    if (hmx_w8a8_f16_inv_scales_quad(v_m4, 1.0f / 127.0f, d_a_out, &v_inv0, &v_inv1, &v_inv2, &v_inv3)) {
        for (uint32_t step = 0; step < HTP_MM_HMX_W8A8_KGROUP_TILES / 2; ++step) {
            const uint32_t off = step * 64;
            HVX_Vector hf0 = Q6_Vhf_vmpy_VhfVhf(hvx_vmem(p0_base + off), v_inv0);
            HVX_Vector hf1 = Q6_Vhf_vmpy_VhfVhf(hvx_vmem(p1_base + off), v_inv1);
            HVX_Vector hf2 = Q6_Vhf_vmpy_VhfVhf(hvx_vmem(p2_base + off), v_inv2);
            HVX_Vector hf3 = Q6_Vhf_vmpy_VhfVhf(hvx_vmem(p3_base + off), v_inv3);
            hmx_pack_hf_quad_to_u8_cm_pair(tile_dst_base, step * 2, rg, hf0, hf1, hf2, hf3);
        }
        return;
    }
#else
    const HVX_Vector v_inv_127 = hvx_vec_splat_f32(1.0f / 127.0f);
    const HVX_Vector v_127     = hvx_vec_splat_f32(127.0f);
    const HVX_Vector v_eps     = hvx_vec_splat_f32(1e-30f);

    hvx_vec_store_u(d_a_out, 4 * sizeof(float), hvx_vec_mul_f32_f32(v_m4, v_inv_127));
    HVX_Vector v_inv4 = Q6_V_vmux_QVV(
        Q6_Q_vcmp_gt_VsfVsf(v_m4, v_eps),
        hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(v_m4), v_127),
        Q6_V_vzero());
    hmx_w8a8_splat_quad_w(hvx_vec_f32_to_qf32(v_inv4), &v_inv0, &v_inv1, &v_inv2, &v_inv3);
#endif

    for (uint32_t step = 0; step < HTP_MM_HMX_W8A8_KGROUP_TILES / 2; ++step) {
        const uint32_t off = step * 64;
        HVX_Vector vh0 = hvx_vmem(p0_base + off);
        HVX_Vector vh1 = hvx_vmem(p1_base + off);
        HVX_Vector vh2 = hvx_vmem(p2_base + off);
        HVX_Vector vh3 = hvx_vmem(p3_base + off);
        quantize_f16_quad_step_to_u8_sm(tile_dst_base, step * 2, rg, vh0, vh1, vh2, vh3,
                                        v_inv0, v_inv1, v_inv2, v_inv3,
                                        v_one_f16, v_min_u8, v_max_u8);
    }
}

// Quantize one superblock g (k_group columns, multiple of 128) of a 4-row FP16 group into W8A8 SM 64x32 tiles.
static __attribute__((noinline)) void quantize_act_superblock_quad_f16_to_u8_sm(
        uint8_t * restrict tile_row_base,
        float * restrict d_a_out,
        const __fp16 * restrict p0,
        const __fp16 * restrict p1,
        const __fp16 * restrict p2,
        const __fp16 * restrict p3,
        uint32_t rg,
        uint32_t k_start,
        uint32_t k_group,
        uint32_t k_valid,
        uint32_t valid_rows) {

    assert(hex_is_aligned(p0 + k_start, 128));
    assert(hex_is_aligned(p1 + k_start, 128));
    assert(hex_is_aligned(p2 + k_start, 128));
    assert(hex_is_aligned(p3 + k_start, 128));

    const uint32_t k_end      = k_start + k_group;
    const uint32_t c_end_full = (k_end <= k_valid) ? k_end
                              : ((k_valid > k_start) ? (k_start + ((k_valid - k_start) & ~63u)) : k_start);
    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    const HVX_Vector v_abs_f16 = Q6_Vh_vsplat_R(0x7fff);
    HVX_Vector vmax_hf0 = Q6_V_vzero();
    HVX_Vector vmax_hf1 = Q6_V_vzero();
    HVX_Vector vmax_hf2 = Q6_V_vzero();
    HVX_Vector vmax_hf3 = Q6_V_vzero();

    for (uint32_t c = k_start; c < c_end_full; c += 64) {
        HVX_Vector vh0 = hvx_vmem(p0 + c);
        HVX_Vector vh1 = hvx_vmem(p1 + c);
        HVX_Vector vh2 = hvx_vmem(p2 + c);
        HVX_Vector vh3 = hvx_vmem(p3 + c);
        vmax_hf0 = Q6_Vhf_vmax_VhfVhf(vmax_hf0, Q6_V_vand_VV(vh0, v_abs_f16));
        vmax_hf1 = Q6_Vhf_vmax_VhfVhf(vmax_hf1, Q6_V_vand_VV(vh1, v_abs_f16));
        vmax_hf2 = Q6_Vhf_vmax_VhfVhf(vmax_hf2, Q6_V_vand_VV(vh2, v_abs_f16));
        vmax_hf3 = Q6_Vhf_vmax_VhfVhf(vmax_hf3, Q6_V_vand_VV(vh3, v_abs_f16));
    }
    if (c_end_full < k_end && c_end_full < k_valid) {
        const uint32_t c     = c_end_full;
        const uint32_t rem_b = (k_valid - c) * sizeof(__fp16);
        HVX_VectorPred mask  = Q6_Q_vsetq2_R(rem_b);
        HVX_Vector vh0 = Q6_V_vmux_QVV(mask, hvx_vmem(p0 + c), Q6_V_vzero());
        HVX_Vector vh1 = Q6_V_vmux_QVV(mask, hvx_vmem(p1 + c), Q6_V_vzero());
        HVX_Vector vh2 = Q6_V_vmux_QVV(mask, hvx_vmem(p2 + c), Q6_V_vzero());
        HVX_Vector vh3 = Q6_V_vmux_QVV(mask, hvx_vmem(p3 + c), Q6_V_vzero());
        vmax_hf0 = Q6_Vhf_vmax_VhfVhf(vmax_hf0, Q6_V_vand_VV(vh0, v_abs_f16));
        vmax_hf1 = Q6_Vhf_vmax_VhfVhf(vmax_hf1, Q6_V_vand_VV(vh1, v_abs_f16));
        vmax_hf2 = Q6_Vhf_vmax_VhfVhf(vmax_hf2, Q6_V_vand_VV(vh2, v_abs_f16));
        vmax_hf3 = Q6_Vhf_vmax_VhfVhf(vmax_hf3, Q6_V_vand_VV(vh3, v_abs_f16));
    }

    HVX_Vector v_m4 = hmx_w8a8_reduce_max_quad_f16(vmax_hf0, vmax_hf1, vmax_hf2, vmax_hf3, v_one_f16, valid_rows);

    const HVX_Vector v_min_u8  = Q6_Vh_vsplat_R(1);
    const HVX_Vector v_max_u8  = Q6_Vh_vsplat_R(255);

    HVX_Vector v_inv0, v_inv1, v_inv2, v_inv3;
#if __HVX_ARCH__ >= 81
    if (hmx_w8a8_f16_inv_scales_quad(v_m4, 1.0f / 127.0f, d_a_out, &v_inv0, &v_inv1, &v_inv2, &v_inv3)) {
        for (uint32_t c = k_start; c < c_end_full; c += 64) {
            HVX_Vector hf0 = Q6_Vhf_vmpy_VhfVhf(hvx_vmem(p0 + c), v_inv0);
            HVX_Vector hf1 = Q6_Vhf_vmpy_VhfVhf(hvx_vmem(p1 + c), v_inv1);
            HVX_Vector hf2 = Q6_Vhf_vmpy_VhfVhf(hvx_vmem(p2 + c), v_inv2);
            HVX_Vector hf3 = Q6_Vhf_vmpy_VhfVhf(hvx_vmem(p3 + c), v_inv3);
            hmx_pack_hf_quad_to_u8_cm_pair(tile_row_base, c >> 5, rg, hf0, hf1, hf2, hf3);
        }
        for (uint32_t c = c_end_full; c < k_end; c += 64) {
            HVX_Vector vh0 = Q6_V_vzero();
            HVX_Vector vh1 = Q6_V_vzero();
            HVX_Vector vh2 = Q6_V_vzero();
            HVX_Vector vh3 = Q6_V_vzero();
            if (c < k_valid) {
                uint32_t rem_b      = (k_valid - c) * sizeof(__fp16);
                HVX_VectorPred mask = Q6_Q_vsetq2_R(rem_b);
                vh0 = Q6_V_vmux_QVV(mask, hvx_vmem(p0 + c), Q6_V_vzero());
                vh1 = Q6_V_vmux_QVV(mask, hvx_vmem(p1 + c), Q6_V_vzero());
                vh2 = Q6_V_vmux_QVV(mask, hvx_vmem(p2 + c), Q6_V_vzero());
                vh3 = Q6_V_vmux_QVV(mask, hvx_vmem(p3 + c), Q6_V_vzero());
            }
            hmx_pack_hf_quad_to_u8_cm_pair(tile_row_base, c >> 5, rg,
                Q6_Vhf_vmpy_VhfVhf(vh0, v_inv0), Q6_Vhf_vmpy_VhfVhf(vh1, v_inv1),
                Q6_Vhf_vmpy_VhfVhf(vh2, v_inv2), Q6_Vhf_vmpy_VhfVhf(vh3, v_inv3));
        }
        return;
    }
#else
    const HVX_Vector v_inv_127 = hvx_vec_splat_f32(1.0f / 127.0f);
    const HVX_Vector v_127     = hvx_vec_splat_f32(127.0f);
    const HVX_Vector v_eps     = hvx_vec_splat_f32(1e-30f);

    hvx_vec_store_u(d_a_out, 4 * sizeof(float), hvx_vec_mul_f32_f32(v_m4, v_inv_127));
    HVX_Vector v_inv4 = Q6_V_vmux_QVV(
        Q6_Q_vcmp_gt_VsfVsf(v_m4, v_eps),
        hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(v_m4), v_127),
        Q6_V_vzero());
    hmx_w8a8_splat_quad_w(hvx_vec_f32_to_qf32(v_inv4), &v_inv0, &v_inv1, &v_inv2, &v_inv3);
#endif

    for (uint32_t c = k_start; c < c_end_full; c += 64) {
        HVX_Vector vh0 = hvx_vmem(p0 + c);
        HVX_Vector vh1 = hvx_vmem(p1 + c);
        HVX_Vector vh2 = hvx_vmem(p2 + c);
        HVX_Vector vh3 = hvx_vmem(p3 + c);
        quantize_f16_quad_step_to_u8_sm(tile_row_base, c >> 5, rg, vh0, vh1, vh2, vh3, v_inv0, v_inv1, v_inv2, v_inv3, v_one_f16, v_min_u8, v_max_u8);
    }
    for (uint32_t c = c_end_full; c < k_end; c += 64) {
        HVX_Vector vh0 = Q6_V_vzero();
        HVX_Vector vh1 = Q6_V_vzero();
        HVX_Vector vh2 = Q6_V_vzero();
        HVX_Vector vh3 = Q6_V_vzero();
        if (c < k_valid) {
            uint32_t rem_b      = (k_valid - c) * sizeof(__fp16);
            HVX_VectorPred mask = Q6_Q_vsetq2_R(rem_b);
            vh0 = Q6_V_vmux_QVV(mask, hvx_vmem(p0 + c), Q6_V_vzero());
            vh1 = Q6_V_vmux_QVV(mask, hvx_vmem(p1 + c), Q6_V_vzero());
            vh2 = Q6_V_vmux_QVV(mask, hvx_vmem(p2 + c), Q6_V_vzero());
            vh3 = Q6_V_vmux_QVV(mask, hvx_vmem(p3 + c), Q6_V_vzero());
        }
        quantize_f16_quad_step_to_u8_sm(tile_row_base, c >> 5, rg, vh0, vh1, vh2, vh3, v_inv0, v_inv1, v_inv2, v_inv3, v_one_f16, v_min_u8, v_max_u8);
    }
}

// Constant-geometry FWHT32 in qf32: 5 x (vdeal(-4) + butterfly) + 1 final vdeal(-4) = 6 permutes instead of 10.
static inline HVX_VectorPair hvx_w8a8_fwht_cg_stage_pair_qf(HVX_VectorPair p) {
    HVX_VectorPair t = Q6_W_vdeal_VVR(Q6_V_hi_W(p), Q6_V_lo_W(p), -4);
    HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(t), Q6_V_hi_W(t));
    HVX_Vector d = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_lo_W(t), Q6_V_hi_W(t));
    return Q6_W_vcombine_VV(d, s);
}

static inline HVX_VectorPair hvx_w8a8_fwht32_pair_qf(HVX_Vector v0, HVX_Vector v1) {
    HVX_VectorPair p = Q6_W_vcombine_VV(v1, v0);
    p = hvx_w8a8_fwht_cg_stage_pair_qf(p);
    p = hvx_w8a8_fwht_cg_stage_pair_qf(p);
    p = hvx_w8a8_fwht_cg_stage_pair_qf(p);
    p = hvx_w8a8_fwht_cg_stage_pair_qf(p);
    p = hvx_w8a8_fwht_cg_stage_pair_qf(p);
    return Q6_W_vdeal_VVR(Q6_V_hi_W(p), Q6_V_lo_W(p), -4);
}

// Process 2 rows at a time so HVX register pressure stays low enough for SW-pipelining.
static inline void hvx_w8a8_fwht32_pass1_pair_f32(
        float * restrict r0,
        float * restrict r1,
        uint32_t n_tiles,
        HVX_Vector v_rs_f32,
        HVX_Vector * restrict vmax0,
        HVX_Vector * restrict vmax1) {
    HVX_Vector m0 = Q6_V_vzero();
    HVX_Vector m1 = Q6_V_vzero();
    for (uint32_t kt = 0; kt < n_tiles; ++kt) {
        const uint32_t off = kt * 32;
        HVX_VectorPair r01 = hvx_w8a8_fwht32_pair_qf(
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(r0 + off), v_rs_f32),
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(r1 + off), v_rs_f32));
        HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(r01));
        HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(r01));
        m0 = Q6_Vsf_vmax_VsfVsf(m0, hvx_vec_abs_f32(y0));
        m1 = Q6_Vsf_vmax_VsfVsf(m1, hvx_vec_abs_f32(y1));
        hvx_vmem(r0 + off) = y0;
        hvx_vmem(r1 + off) = y1;
    }
    *vmax0 = m0;
    *vmax1 = m1;
}

static inline HVX_Vector hvx_w8a8_fwht32_pass1_single_f32(
        float * restrict r0,
        uint32_t n_tiles,
        HVX_Vector v_rs_f32) {
    HVX_Vector m0 = Q6_V_vzero();
    for (uint32_t kt = 0; kt + 2u <= n_tiles; kt += 2u) {
        const uint32_t off = kt * 32;
        HVX_VectorPair r01 = hvx_w8a8_fwht32_pair_qf(
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(r0 + off),      v_rs_f32),
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(r0 + off + 32), v_rs_f32));
        HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(r01));
        HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(r01));
        m0 = Q6_Vsf_vmax_VsfVsf(m0, hvx_vec_abs_f32(y0));
        m0 = Q6_Vsf_vmax_VsfVsf(m0, hvx_vec_abs_f32(y1));
        hvx_vmem(r0 + off)      = y0;
        hvx_vmem(r0 + off + 32) = y1;
    }
    return m0;
}

static __attribute__((noinline)) void quantize_act_superblock_quad_f32_to_u8_sm_fwht32(
        uint8_t * restrict tile_row_base,
        float * restrict d_a_out,
        float * p0,
        float * p1,
        float * p2,
        float * p3,
        uint32_t rg,
        uint32_t k_start,
        uint32_t n_tiles,
        uint32_t valid_rows) {

    float   * p0_base       = p0 + k_start;
    float   * p1_base       = p1 + k_start;
    float   * p2_base       = p2 + k_start;
    float   * p3_base       = p3 + k_start;
    uint8_t * tile_dst_base = tile_row_base + (size_t) (k_start >> 5) * HTP_MM_HMX_TILE_SIZE;

    assert(hex_is_aligned(p0_base, 128));
    assert(hex_is_aligned(p1_base, 128));
    assert(hex_is_aligned(p2_base, 128));
    assert(hex_is_aligned(p3_base, 128));

    const HVX_Vector v_rs_f32 = *(const HVX_Vector *) hmx_w8a8_fwht32_rs_f32;
    HVX_Vector vmax0 = Q6_V_vzero();
    HVX_Vector vmax1 = Q6_V_vzero();
    HVX_Vector vmax2 = Q6_V_vzero();
    HVX_Vector vmax3 = Q6_V_vzero();

    // Fuse FWHT-32 with vmax reduction and write rotated floats back for pass 2.
    if (valid_rows == 4) {
        hvx_w8a8_fwht32_pass1_pair_f32(p0_base, p1_base, n_tiles, v_rs_f32, &vmax0, &vmax1);
        hvx_w8a8_fwht32_pass1_pair_f32(p2_base, p3_base, n_tiles, v_rs_f32, &vmax2, &vmax3);
    } else if (valid_rows == 1) {
        vmax0 = hvx_w8a8_fwht32_pass1_single_f32(p0_base, n_tiles, v_rs_f32);
    } else if (valid_rows == 2) {
        hvx_w8a8_fwht32_pass1_pair_f32(p0_base, p1_base, n_tiles, v_rs_f32, &vmax0, &vmax1);
    } else {
        hvx_w8a8_fwht32_pass1_pair_f32(p0_base, p1_base, n_tiles, v_rs_f32, &vmax0, &vmax1);
        vmax2 = hvx_w8a8_fwht32_pass1_single_f32(p2_base, n_tiles, v_rs_f32);
    }

    HVX_Vector v_m4 = hmx_w8a8_reduce_max_quad_f32(vmax0, vmax1, vmax2, vmax3, valid_rows);
    HVX_Vector v_inv0, v_inv1, v_inv2, v_inv3;
    hmx_w8a8_f32_inv_scales_quad(v_m4, d_a_out, &v_inv0, &v_inv1, &v_inv2, &v_inv3);

#if __HVX_ARCH__ >= 81
    const uint32_t n_steps = n_tiles >> 1;
    for (uint32_t step = 0; step < n_steps; ++step) {
        const uint32_t off = step * 64;
        HVX_Vector hf0 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p0_base + off + 32), v_inv0),
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p0_base + off + 0),  v_inv0)));
        HVX_Vector hf1 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p1_base + off + 32), v_inv1),
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p1_base + off + 0),  v_inv1)));
        HVX_Vector hf2 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p2_base + off + 32), v_inv2),
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p2_base + off + 0),  v_inv2)));
        HVX_Vector hf3 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p3_base + off + 32), v_inv3),
            Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p3_base + off + 0),  v_inv3)));

        hmx_pack_hf_quad_shuff_to_u8_cm_pair(tile_dst_base, step * 2, rg, hf0, hf1, hf2, hf3);
    }
#else
    const HVX_Vector v_min_u8  = Q6_Vh_vsplat_R(1);
    const HVX_Vector v_max_u8  = Q6_Vh_vsplat_R(255);

    for (uint32_t kt = 0; kt < n_tiles; ++kt) {
        const uint32_t off = kt * 32;
        HVX_Vector vx0 = hvx_vmem(p0_base + off);
        HVX_Vector vx1 = hvx_vmem(p1_base + off);
        HVX_Vector vx2 = hvx_vmem(p2_base + off);
        HVX_Vector vx3 = hvx_vmem(p3_base + off);

        HVX_Vector y0 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx0, v_inv0));
        HVX_Vector y1 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx1, v_inv1));
        HVX_Vector y2 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx2, v_inv2));
        HVX_Vector y3 = hmx_qf32_to_i32_zp128(Q6_Vqf32_vmpy_VsfVsf(vx3, v_inv3));

        HVX_Vector vh01 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y1, y0), v_min_u8), v_max_u8);
        HVX_Vector vh23 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y3, y2), v_min_u8), v_max_u8);
        HVX_Vector v_u8 = Q6_Vb_vpacke_VhVh(vh23, vh01);

        ((HVX_Vector *) (tile_dst_base + (size_t) kt * HTP_MM_HMX_TILE_SIZE))[rg] = v_u8;
    }
#endif
}

static __attribute__((noinline)) void hvx_w8a8_fwht32_rows_f32_range(
        uint8_t * restrict curr_buf,
        size_t row_bytes,
        uint32_t valid_rows,
        uint32_t k_start,
        uint32_t k_end,
        uint32_t k_valid) {
    float * p0 = (float *) curr_buf;
    float * p1 = (valid_rows > 1) ? (float *) (curr_buf + 1 * row_bytes) : p0;
    float * p2 = (valid_rows > 2) ? (float *) (curr_buf + 2 * row_bytes) : p0;
    float * p3 = (valid_rows > 3) ? (float *) (curr_buf + 3 * row_bytes) : p0;

    const HVX_Vector v_rs_f32 = *(const HVX_Vector *) hmx_w8a8_fwht32_rs_f32;
    const uint32_t c_end_full = (k_end <= k_valid) ? k_end
                              : ((k_valid > k_start) ? (k_start + ((k_valid - k_start) & ~31u)) : k_start);
    for (uint32_t c = k_start; c < c_end_full; c += 32) {
        HVX_Vector vx0 = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p0 + c), v_rs_f32);
        HVX_Vector vx1 = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p1 + c), v_rs_f32);
        HVX_VectorPair r01 = hvx_w8a8_fwht32_pair_qf(vx0, vx1);
        if (valid_rows > 2) {
            HVX_Vector vx2 = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p2 + c), v_rs_f32);
            HVX_Vector vx3 = Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(p3 + c), v_rs_f32);
            HVX_VectorPair r23 = hvx_w8a8_fwht32_pair_qf(vx2, vx3);
            hvx_vmem(p2 + c) = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(r23));
            if (valid_rows > 3) {
                hvx_vmem(p3 + c) = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(r23));
            }
        }
        hvx_vmem(p0 + c) = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(r01));
        if (valid_rows > 1) {
            hvx_vmem(p1 + c) = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(r01));
        }
    }
    for (uint32_t c = c_end_full; c < k_end; c += 32) {
        HVX_Vector vx0 = Q6_V_vzero();
        HVX_Vector vx1 = Q6_V_vzero();
        HVX_Vector vx2 = Q6_V_vzero();
        HVX_Vector vx3 = Q6_V_vzero();
        if (c < k_valid) {
            HVX_VectorPred mask = Q6_Q_vsetq2_R((k_valid - c) * sizeof(float));
            vx0 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_vmux_QVV(mask, hvx_vmem(p0 + c), Q6_V_vzero()), v_rs_f32);
            vx1 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_vmux_QVV(mask, hvx_vmem(p1 + c), Q6_V_vzero()), v_rs_f32);
            vx2 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_vmux_QVV(mask, hvx_vmem(p2 + c), Q6_V_vzero()), v_rs_f32);
            vx3 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_vmux_QVV(mask, hvx_vmem(p3 + c), Q6_V_vzero()), v_rs_f32);
        }
        HVX_VectorPair r01 = hvx_w8a8_fwht32_pair_qf(vx0, vx1);
        if (valid_rows > 2) {
            HVX_VectorPair r23 = hvx_w8a8_fwht32_pair_qf(vx2, vx3);
            hvx_vmem(p2 + c) = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(r23));
            if (valid_rows > 3) {
                hvx_vmem(p3 + c) = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(r23));
            }
        }
        hvx_vmem(p0 + c) = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(r01));
        if (valid_rows > 1) {
            hvx_vmem(p1 + c) = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(r01));
        }
    }
}

// Constant-geometry FWHT32 in qf16: 5 x (vdeal(-2) + butterfly) + 2 final vdeal(-2) = 7 permutes instead of 10.
static inline HVX_VectorPair hvx_w8a8_fwht_cg_stage_pair_qf16(HVX_VectorPair p) {
    HVX_VectorPair t = Q6_W_vdeal_VVR(Q6_V_hi_W(p), Q6_V_lo_W(p), -2);
    HVX_Vector s = Q6_Vqf16_vadd_Vqf16Vqf16(Q6_V_lo_W(t), Q6_V_hi_W(t));
    HVX_Vector d = Q6_Vqf16_vsub_Vqf16Vqf16(Q6_V_lo_W(t), Q6_V_hi_W(t));
    return Q6_W_vcombine_VV(d, s);
}

// Four independent 32-point FWHTs in qf16 across two 64-element f16 vectors, pre-scaled by v_quarter (0.25).
static inline HVX_VectorPair hvx_w8a8_fwht32_pair_qf16(HVX_Vector v0_hf, HVX_Vector v1_hf, HVX_Vector v_quarter) {
    HVX_Vector v0 = Q6_Vqf16_vmpy_VhfVhf(v0_hf, v_quarter);
    HVX_Vector v1 = Q6_Vqf16_vmpy_VhfVhf(v1_hf, v_quarter);
    HVX_VectorPair p = Q6_W_vcombine_VV(v1, v0);
    p = hvx_w8a8_fwht_cg_stage_pair_qf16(p);
    p = hvx_w8a8_fwht_cg_stage_pair_qf16(p);
    p = hvx_w8a8_fwht_cg_stage_pair_qf16(p);
    p = hvx_w8a8_fwht_cg_stage_pair_qf16(p);
    p = hvx_w8a8_fwht_cg_stage_pair_qf16(p);
    p = Q6_W_vdeal_VVR(Q6_V_hi_W(p), Q6_V_lo_W(p), -2);
    p = Q6_W_vdeal_VVR(Q6_V_hi_W(p), Q6_V_lo_W(p), -2);
    return Q6_W_vcombine_VV(Q6_Vhf_equals_Vqf16(Q6_V_hi_W(p)), Q6_Vhf_equals_Vqf16(Q6_V_lo_W(p)));
}

// Process 2 rows at a time so HVX register pressure stays low enough for SW-pipelining.
static inline void hvx_w8a8_fwht32_pass1_pair_f16(
        __fp16 * restrict r0,
        __fp16 * restrict r1,
        uint32_t n_steps,
        HVX_Vector v_quarter_f16,
        HVX_Vector v_abs_f16,
        HVX_Vector * restrict vmax0,
        HVX_Vector * restrict vmax1) {
    HVX_Vector m0 = Q6_V_vzero();
    HVX_Vector m1 = Q6_V_vzero();
    for (uint32_t step = 0; step < n_steps; ++step) {
        const uint32_t off = step * 64;
        HVX_VectorPair r01 = hvx_w8a8_fwht32_pair_qf16(
            hvx_vmem(r0 + off), hvx_vmem(r1 + off), v_quarter_f16);
        HVX_Vector y0 = Q6_V_lo_W(r01);
        HVX_Vector y1 = Q6_V_hi_W(r01);
        m0 = Q6_Vhf_vmax_VhfVhf(m0, Q6_V_vand_VV(y0, v_abs_f16));
        m1 = Q6_Vhf_vmax_VhfVhf(m1, Q6_V_vand_VV(y1, v_abs_f16));
        hvx_vmem(r0 + off) = y0;
        hvx_vmem(r1 + off) = y1;
    }
    *vmax0 = m0;
    *vmax1 = m1;
}

static inline HVX_Vector hvx_w8a8_fwht32_pass1_single_f16(
        __fp16 * restrict r0,
        uint32_t n_steps,
        HVX_Vector v_quarter_f16,
        HVX_Vector v_abs_f16) {
    HVX_Vector m0 = Q6_V_vzero();
    uint32_t step = 0;
    for (; step + 2u <= n_steps; step += 2u) {
        const uint32_t off = step * 64;
        HVX_VectorPair r01 = hvx_w8a8_fwht32_pair_qf16(
            hvx_vmem(r0 + off), hvx_vmem(r0 + off + 64), v_quarter_f16);
        HVX_Vector y0 = Q6_V_lo_W(r01);
        HVX_Vector y1 = Q6_V_hi_W(r01);
        m0 = Q6_Vhf_vmax_VhfVhf(m0, Q6_V_vand_VV(y0, v_abs_f16));
        m0 = Q6_Vhf_vmax_VhfVhf(m0, Q6_V_vand_VV(y1, v_abs_f16));
        hvx_vmem(r0 + off)      = y0;
        hvx_vmem(r0 + off + 64) = y1;
    }
    if (step < n_steps) {
        const uint32_t off = step * 64;
        HVX_Vector vh = hvx_vmem(r0 + off);
        HVX_Vector y0 = Q6_V_lo_W(hvx_w8a8_fwht32_pair_qf16(vh, vh, v_quarter_f16));
        m0 = Q6_Vhf_vmax_VhfVhf(m0, Q6_V_vand_VV(y0, v_abs_f16));
        hvx_vmem(r0 + off) = y0;
    }
    return m0;
}

static __attribute__((noinline)) void quantize_act_superblock_quad_f16_to_u8_sm_fwht32(
        uint8_t * restrict tile_row_base,
        float * restrict d_a_out,
        __fp16 * p0,
        __fp16 * p1,
        __fp16 * p2,
        __fp16 * p3,
        uint32_t rg,
        uint32_t k_start,
        uint32_t n_steps,
        uint32_t valid_rows) {

    __fp16  * p0_base       = p0 + k_start;
    __fp16  * p1_base       = p1 + k_start;
    __fp16  * p2_base       = p2 + k_start;
    __fp16  * p3_base       = p3 + k_start;
    uint8_t * tile_dst_base = tile_row_base + (size_t) (k_start >> 5) * HTP_MM_HMX_TILE_SIZE;

    assert(hex_is_aligned(p0_base, 128));
    assert(hex_is_aligned(p1_base, 128));
    assert(hex_is_aligned(p2_base, 128));
    assert(hex_is_aligned(p3_base, 128));

    const HVX_Vector v_one_f16     = hvx_vec_splat_f16(1.0f);
    const HVX_Vector v_quarter_f16 = *(const HVX_Vector *) hmx_w8a8_fwht32_rs_f16_quarter;
    const HVX_Vector v_abs_f16     = Q6_Vh_vsplat_R(0x7fff);
    HVX_Vector vmax_hf0 = Q6_V_vzero();
    HVX_Vector vmax_hf1 = Q6_V_vzero();
    HVX_Vector vmax_hf2 = Q6_V_vzero();
    HVX_Vector vmax_hf3 = Q6_V_vzero();

    if (valid_rows == 4) {
        hvx_w8a8_fwht32_pass1_pair_f16(p0_base, p1_base, n_steps, v_quarter_f16, v_abs_f16, &vmax_hf0, &vmax_hf1);
        hvx_w8a8_fwht32_pass1_pair_f16(p2_base, p3_base, n_steps, v_quarter_f16, v_abs_f16, &vmax_hf2, &vmax_hf3);
    } else if (valid_rows == 1) {
        vmax_hf0 = hvx_w8a8_fwht32_pass1_single_f16(p0_base, n_steps, v_quarter_f16, v_abs_f16);
    } else if (valid_rows == 2) {
        hvx_w8a8_fwht32_pass1_pair_f16(p0_base, p1_base, n_steps, v_quarter_f16, v_abs_f16, &vmax_hf0, &vmax_hf1);
    } else {
        hvx_w8a8_fwht32_pass1_pair_f16(p0_base, p1_base, n_steps, v_quarter_f16, v_abs_f16, &vmax_hf0, &vmax_hf1);
        vmax_hf2 = hvx_w8a8_fwht32_pass1_single_f16(p2_base, n_steps, v_quarter_f16, v_abs_f16);
    }

    HVX_Vector v_m4 = hmx_w8a8_reduce_max_quad_f16(vmax_hf0, vmax_hf1, vmax_hf2, vmax_hf3, v_one_f16, valid_rows);

    // Compensate the 0.25f pre-scale directly in d_a_out (4.0f / 127.0f).
    const HVX_Vector v_min_u8  = Q6_Vh_vsplat_R(1);
    const HVX_Vector v_max_u8  = Q6_Vh_vsplat_R(255);

    HVX_Vector v_inv0, v_inv1, v_inv2, v_inv3;
#if __HVX_ARCH__ >= 81
    if (hmx_w8a8_f16_inv_scales_quad(v_m4, 4.0f / 127.0f, d_a_out, &v_inv0, &v_inv1, &v_inv2, &v_inv3)) {
        for (uint32_t step = 0; step < n_steps; ++step) {
            const uint32_t off = step * 64;
            HVX_Vector hf0 = Q6_Vhf_vmpy_VhfVhf(hvx_vmem(p0_base + off), v_inv0);
            HVX_Vector hf1 = Q6_Vhf_vmpy_VhfVhf(hvx_vmem(p1_base + off), v_inv1);
            HVX_Vector hf2 = Q6_Vhf_vmpy_VhfVhf(hvx_vmem(p2_base + off), v_inv2);
            HVX_Vector hf3 = Q6_Vhf_vmpy_VhfVhf(hvx_vmem(p3_base + off), v_inv3);
            hmx_pack_hf_quad_to_u8_cm_pair(tile_dst_base, step * 2, rg, hf0, hf1, hf2, hf3);
        }
        return;
    }
#else
    const HVX_Vector v_scale_out = hvx_vec_splat_f32(4.0f / 127.0f);
    const HVX_Vector v_127       = hvx_vec_splat_f32(127.0f);
    const HVX_Vector v_eps       = hvx_vec_splat_f32(1e-30f);

    hvx_vec_store_u(d_a_out, 4 * sizeof(float), hvx_vec_mul_f32_f32(v_m4, v_scale_out));
    HVX_Vector v_inv4 = Q6_V_vmux_QVV(
        Q6_Q_vcmp_gt_VsfVsf(v_m4, v_eps),
        hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(v_m4), v_127),
        Q6_V_vzero());
    hmx_w8a8_splat_quad_w(hvx_vec_f32_to_qf32(v_inv4), &v_inv0, &v_inv1, &v_inv2, &v_inv3);
#endif

    for (uint32_t step = 0; step < n_steps; ++step) {
        const uint32_t off = step * 64;
        HVX_Vector vh0 = hvx_vmem(p0_base + off);
        HVX_Vector vh1 = hvx_vmem(p1_base + off);
        HVX_Vector vh2 = hvx_vmem(p2_base + off);
        HVX_Vector vh3 = hvx_vmem(p3_base + off);
        quantize_f16_quad_step_to_u8_sm(tile_dst_base, step * 2, rg, vh0, vh1, vh2, vh3,
                                        v_inv0, v_inv1, v_inv2, v_inv3,
                                        v_one_f16, v_min_u8, v_max_u8);
    }
}

static __attribute__((noinline)) void hvx_w8a8_fwht32_rows_f16_range(
        uint8_t * restrict curr_buf,
        size_t row_bytes,
        uint32_t valid_rows,
        uint32_t k_start,
        uint32_t k_end,
        uint32_t k_valid) {
    const HVX_Vector v_quarter = *(const HVX_Vector *) hmx_w8a8_fwht32_rs_f16_quarter;
    __fp16 * p0 = (__fp16 *) curr_buf;
    __fp16 * p1 = (valid_rows > 1) ? (__fp16 *) (curr_buf + 1 * row_bytes) : p0;
    __fp16 * p2 = (valid_rows > 2) ? (__fp16 *) (curr_buf + 2 * row_bytes) : p0;
    __fp16 * p3 = (valid_rows > 3) ? (__fp16 *) (curr_buf + 3 * row_bytes) : p0;

    const uint32_t c_end_full = (k_end <= k_valid) ? k_end
                              : ((k_valid > k_start) ? (k_start + ((k_valid - k_start) & ~63u)) : k_start);
    for (uint32_t c = k_start; c < c_end_full; c += 64) {
        HVX_VectorPair r01 = hvx_w8a8_fwht32_pair_qf16(hvx_vmem(p0 + c), hvx_vmem(p1 + c), v_quarter);
        if (valid_rows > 2) {
            HVX_VectorPair r23 = hvx_w8a8_fwht32_pair_qf16(hvx_vmem(p2 + c), hvx_vmem(p3 + c), v_quarter);
            hvx_vmem(p2 + c) = Q6_V_lo_W(r23);
            if (valid_rows > 3) {
                hvx_vmem(p3 + c) = Q6_V_hi_W(r23);
            }
        }
        hvx_vmem(p0 + c) = Q6_V_lo_W(r01);
        if (valid_rows > 1) {
            hvx_vmem(p1 + c) = Q6_V_hi_W(r01);
        }
    }
    for (uint32_t c = c_end_full; c < k_end; c += 64) {
        HVX_Vector vh0 = Q6_V_vzero();
        HVX_Vector vh1 = Q6_V_vzero();
        HVX_Vector vh2 = Q6_V_vzero();
        HVX_Vector vh3 = Q6_V_vzero();
        if (c < k_valid) {
            HVX_VectorPred mask = Q6_Q_vsetq2_R((k_valid - c) * sizeof(__fp16));
            vh0 = Q6_V_vmux_QVV(mask, hvx_vmem(p0 + c), Q6_V_vzero());
            vh1 = Q6_V_vmux_QVV(mask, hvx_vmem(p1 + c), Q6_V_vzero());
            vh2 = Q6_V_vmux_QVV(mask, hvx_vmem(p2 + c), Q6_V_vzero());
            vh3 = Q6_V_vmux_QVV(mask, hvx_vmem(p3 + c), Q6_V_vzero());
        }
        HVX_VectorPair r01 = hvx_w8a8_fwht32_pair_qf16(vh0, vh1, v_quarter);
        if (valid_rows > 2) {
            HVX_VectorPair r23 = hvx_w8a8_fwht32_pair_qf16(vh2, vh3, v_quarter);
            hvx_vmem(p2 + c) = Q6_V_lo_W(r23);
            if (valid_rows > 3) {
                hvx_vmem(p3 + c) = Q6_V_hi_W(r23);
            }
        }
        hvx_vmem(p0 + c) = Q6_V_lo_W(r01);
        if (valid_rows > 1) {
            hvx_vmem(p1 + c) = Q6_V_hi_W(r01);
        }
    }
}

static __attribute__((noinline)) void quantize_act_step_rows_f16_w8a8(
        uint8_t * restrict vtcm_act_dst,
        float * restrict vtcm_act_scales,
        uint8_t * restrict curr_buf,
        size_t row_bytes,
        uint32_t r,
        uint32_t valid_rows,
        uint32_t mc_pad,
        uint32_t n_k_tiles,
        uint32_t n_groups,
        uint32_t k_valid,
        bool use_fwht) {
    const uint32_t r0 = r >> 6;
    const uint32_t rg = (r & 63u) >> 2;
    uint8_t * tile_row_base = vtcm_act_dst + (size_t) r0 * n_k_tiles * HTP_MM_HMX_TILE_SIZE;
    if (valid_rows == 0) {
        const HVX_Vector v_zero = Q6_V_vzero();
        const HVX_Vector v_zp   = Q6_Vb_vsplat_R(0x80);
        for (uint32_t g = 0; g < n_groups; ++g) {
            hvx_vec_store_u(vtcm_act_scales + (size_t) g * mc_pad + r, 4 * sizeof(float), v_zero);
        }
        for (uint32_t kt = 0; kt < n_k_tiles; ++kt) {
            ((HVX_Vector *) (tile_row_base + (size_t) kt * HTP_MM_HMX_TILE_SIZE))[rg] = v_zp;
        }
    } else {
        const uint32_t k_block = n_k_tiles << 5;
        __fp16 * p0 = (__fp16 *) curr_buf;
        __fp16 * p1 = (valid_rows > 1) ? (__fp16 *) (curr_buf + 1 * row_bytes) : p0;
        __fp16 * p2 = (valid_rows > 2) ? (__fp16 *) (curr_buf + 2 * row_bytes) : p0;
        __fp16 * p3 = (valid_rows > 3) ? (__fp16 *) (curr_buf + 3 * row_bytes) : p0;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint32_t k_start = g * HTP_MM_HMX_W8A8_KGROUP;
            const uint32_t k_group = (g + 1u < n_groups) ? HTP_MM_HMX_W8A8_KGROUP : (k_block - k_start);
            float * d_a_out = vtcm_act_scales + (size_t) g * mc_pad + r;
            if (use_fwht && (k_group & 63u) == 0 && k_group > 0 && k_start + k_group <= k_valid) {
                quantize_act_superblock_quad_f16_to_u8_sm_fwht32(tile_row_base, d_a_out, p0, p1, p2, p3, rg, k_start, k_group >> 6, valid_rows);
            } else if (!use_fwht && k_group == HTP_MM_HMX_W8A8_KGROUP && k_start + HTP_MM_HMX_W8A8_KGROUP <= k_valid) {
                quantize_act_superblock_quad_f16_to_u8_sm_2k(tile_row_base, d_a_out, p0, p1, p2, p3, rg, k_start, valid_rows);
            } else {
                uint32_t k_valid_eff = k_valid;
                if (use_fwht) {
                    hvx_w8a8_fwht32_rows_f16_range(curr_buf, row_bytes, valid_rows, k_start, k_start + k_group, k_valid);
                    k_valid_eff = k_start + k_group;
                }
                quantize_act_superblock_quad_f16_to_u8_sm(tile_row_base, d_a_out, p0, p1, p2, p3, rg, k_start, k_group, k_valid_eff, valid_rows);
                if (use_fwht) {
                    for (uint32_t s = 0; s < 4; ++s) {
                        d_a_out[s] *= 4.0f;
                    }
                }
            }
        }
    }
}

static __attribute__((noinline)) void quantize_act_step_rows_f32_w8a8(
        uint8_t * restrict vtcm_act_dst,
        float * restrict vtcm_act_scales,
        uint8_t * restrict curr_buf,
        size_t row_bytes,
        uint32_t r,
        uint32_t valid_rows,
        uint32_t mc_pad,
        uint32_t n_k_tiles,
        uint32_t n_groups,
        uint32_t k_valid,
        bool use_fwht) {
    const uint32_t r0 = r >> 6;
    const uint32_t rg = (r & 63u) >> 2;
    uint8_t * tile_row_base = vtcm_act_dst + (size_t) r0 * n_k_tiles * HTP_MM_HMX_TILE_SIZE;
    if (valid_rows == 0) {
        const HVX_Vector v_zero = Q6_V_vzero();
        const HVX_Vector v_zp   = Q6_Vb_vsplat_R(0x80);
        for (uint32_t g = 0; g < n_groups; ++g) {
            hvx_vec_store_u(vtcm_act_scales + (size_t) g * mc_pad + r, 4 * sizeof(float), v_zero);
        }
        for (uint32_t kt = 0; kt < n_k_tiles; ++kt) {
            ((HVX_Vector *) (tile_row_base + (size_t) kt * HTP_MM_HMX_TILE_SIZE))[rg] = v_zp;
        }
    } else {
        const uint32_t k_block = n_k_tiles << 5;
        float * p0 = (float *) curr_buf;
        float * p1 = (valid_rows > 1) ? (float *) (curr_buf + 1 * row_bytes) : p0;
        float * p2 = (valid_rows > 2) ? (float *) (curr_buf + 2 * row_bytes) : p0;
        float * p3 = (valid_rows > 3) ? (float *) (curr_buf + 3 * row_bytes) : p0;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint32_t k_start = g * HTP_MM_HMX_W8A8_KGROUP;
            const uint32_t k_group = (g + 1u < n_groups) ? HTP_MM_HMX_W8A8_KGROUP : (k_block - k_start);
            float * d_a_out = vtcm_act_scales + (size_t) g * mc_pad + r;
            if (use_fwht && (k_group & 63u) == 0 && k_group > 0 && k_start + k_group <= k_valid) {
                quantize_act_superblock_quad_f32_to_u8_sm_fwht32(tile_row_base, d_a_out, p0, p1, p2, p3, rg, k_start, k_group >> 5, valid_rows);
            } else if (!use_fwht && k_group == HTP_MM_HMX_W8A8_KGROUP && k_start + HTP_MM_HMX_W8A8_KGROUP <= k_valid) {
                quantize_act_superblock_quad_f32_to_u8_sm_2k(tile_row_base, d_a_out, p0, p1, p2, p3, rg, k_start, valid_rows);
            } else {
                uint32_t k_valid_eff = k_valid;
                if (use_fwht) {
                    hvx_w8a8_fwht32_rows_f32_range(curr_buf, row_bytes, valid_rows, k_start, k_start + k_group, k_valid);
                    k_valid_eff = k_start + k_group;
                }
                quantize_act_superblock_quad_f32_to_u8_sm(tile_row_base, d_a_out, p0, p1, p2, p3, rg, k_start, k_group, k_valid_eff, valid_rows);
            }
        }
    }
}

// Core HMX W8A8 SM dot-product kernel over all superblocks g = 0..n_groups-1.
static void core_dot_chunk_w8a8_sm(
        uint8_t * restrict vtcm_out,
        const uint8_t * restrict vtcm_act,
        const uint8_t * restrict vtcm_weight_tiles,
        const uint8_t * restrict vtcm_weight_bias,
        uint32_t n_row_tiles_64,
        uint32_t n_col_tiles,
        uint32_t n_k_tiles,
        uint32_t n_groups) {

    assert(hex_is_aligned(vtcm_out, HTP_MM_HMX_TILE_SIZE));
    assert(hex_is_aligned(vtcm_act, HTP_MM_HMX_TILE_SIZE));
    assert(hex_is_aligned(vtcm_weight_tiles, HTP_MM_HMX_TILE_SIZE));

    const uint32_t out_cm_rng = hmx_out_cm_range();
    const uint32_t tail_tiles = n_k_tiles - (n_groups - 1u) * HTP_MM_HMX_W8A8_KGROUP_TILES;

    // Clearing convert (retain_acc = 0) clears the active accumulator and implicitly swaps primary/secondary.
#if __HVX_ARCH__ >= 79
    const uint32_t cvt_p_hi = hmx_cvt_ctrl(0, 0, 0, 1);
    const uint32_t cvt_p_lo = hmx_cvt_ctrl(1, 0, 1, 0);
    const uint32_t cvt_s_hi = hmx_cvt_ctrl(2, 0, 0, 1);
    const uint32_t cvt_s_lo = hmx_cvt_ctrl(3, 0, 1, 0);
#else
    const uint32_t cvt_p_hi = hmx_cvt_ctrl(0, 0, 0, 1);
    const uint32_t cvt_p_lo = hmx_cvt_ctrl(0, 0, 1, 0);
    const uint32_t cvt_s_hi = cvt_p_hi;
    const uint32_t cvt_s_lo = cvt_p_lo;
#endif

    for (uint32_t g = 0; g < n_groups; ++g) {
        const uint32_t kt_base        = g * HTP_MM_HMX_W8A8_KGROUP_TILES;
        const bool     is_tail        = (g + 1u == n_groups && tail_tiles < HTP_MM_HMX_W8A8_KGROUP_TILES);
        const uint32_t tiles_in_group = is_tail ? tail_tiles : HTP_MM_HMX_W8A8_KGROUP_TILES;
        const uint32_t a_rng          = hmx_act_sm_range(tiles_in_group);

        for (uint32_t j = 0; j + 1u < n_col_tiles; j += 2) {
            const uint8_t * wt_pair_base = vtcm_weight_tiles
                                         + ((size_t) (j >> 1) * n_k_tiles + kt_base) * (2 * HTP_MM_HMX_WEIGHT_B_TILE_SIZE);
            const uint8_t * bias_p_hi = vtcm_weight_bias + (((size_t) (j + 0) * n_groups + g) * 2 + 0) * HTP_MM_HMX_BIAS_BANK_SIZE;
            const uint8_t * bias_p_lo = vtcm_weight_bias + (((size_t) (j + 0) * n_groups + g) * 2 + 1) * HTP_MM_HMX_BIAS_BANK_SIZE;
            const uint8_t * bias_s_hi = vtcm_weight_bias + (((size_t) (j + 1) * n_groups + g) * 2 + 0) * HTP_MM_HMX_BIAS_BANK_SIZE;
            const uint8_t * bias_s_lo = vtcm_weight_bias + (((size_t) (j + 1) * n_groups + g) * 2 + 1) * HTP_MM_HMX_BIAS_BANK_SIZE;

#if __HVX_ARCH__ >= 79
            hmx_load_bias_bank(bias_p_hi, 0);
            hmx_load_bias_bank(bias_p_lo, 1);
            hmx_load_bias_bank(bias_s_hi, 2);
            hmx_load_bias_bank(bias_s_lo, 3);
#endif

            for (uint32_t i = 0; i < n_row_tiles_64; ++i) {
                const uint8_t * act_base = vtcm_act + ((size_t) i * n_k_tiles + kt_base) * HTP_MM_HMX_TILE_SIZE;

                const size_t out_idx  = (((size_t) g * n_row_tiles_64 + i) * n_col_tiles + j) * 2;
                uint8_t *    out_p_hi = vtcm_out + (out_idx + 0) * HTP_MM_HMX_TILE_SIZE;
                uint8_t *    out_p_lo = vtcm_out + (out_idx + 1) * HTP_MM_HMX_TILE_SIZE;
                uint8_t *    out_s_hi = vtcm_out + (out_idx + 2) * HTP_MM_HMX_TILE_SIZE;
                uint8_t *    out_s_lo = vtcm_out + (out_idx + 3) * HTP_MM_HMX_TILE_SIZE;

                asm volatile(HMX_CLRACC_INT() : : : "memory");
                // weight.b:deep processes 2048B/tile; cap each single-packet range to 32 tiles (64KB).
                for (uint32_t kt = 0; kt < tiles_in_group; kt += 32u) {
                    const uint32_t  n_kt  = hex_smin(tiles_in_group - kt, 32u);
                    const uint32_t  a_r   = hmx_act_sm_range(n_kt);
                    const uint32_t  w_r   = hmx_wt_b_range(n_kt * (2 * HTP_MM_HMX_WEIGHT_B_TILE_SIZE));
                    const uint8_t * a_ptr = act_base     + (size_t) kt * HTP_MM_HMX_TILE_SIZE;
                    const uint8_t * w_ptr = wt_pair_base + (size_t) kt * (2 * HTP_MM_HMX_WEIGHT_B_TILE_SIZE);
                    asm volatile(HMX_LOAD_MPY_DEEP_U8_S8_CM_64C("%0", "%1", "%2", "%3")
                                 : : "r"(a_ptr), "r"(a_r), "r"(w_ptr), "r"(w_r) : "memory");
                }

#if __HVX_ARCH__ >= 79
                asm volatile(
                    HMX_CVT_UB_ACC("%0")
                    HMX_STORE_CVT_CM("%4", "%8")
                    HMX_CVT_UB_ACC("%1")
                    HMX_STORE_CVT_CM("%5", "%8")
                    HMX_CVT_UB_ACC("%2")
                    HMX_STORE_CVT_CM("%6", "%8")
                    HMX_CVT_UB_ACC("%3")
                    HMX_STORE_CVT_CM("%7", "%8")
                    :
                    : "r"(cvt_p_hi), "r"(cvt_p_lo), "r"(cvt_s_hi), "r"(cvt_s_lo),
                      "r"(out_p_hi), "r"(out_p_lo), "r"(out_s_hi), "r"(out_s_lo),
                      "r"(out_cm_rng)
                    : "memory");
#else
                hmx_load_bias_bank(bias_p_hi, 0);
                asm volatile(HMX_CVT_UB_ACC("%0") HMX_STORE_CVT_CM("%1", "%2")
                             : : "r"(cvt_p_hi), "r"(out_p_hi), "r"(out_cm_rng) : "memory");
                hmx_load_bias_bank(bias_p_lo, 0);
                asm volatile(HMX_CVT_UB_ACC("%0") HMX_STORE_CVT_CM("%1", "%2")
                             : : "r"(cvt_p_lo), "r"(out_p_lo), "r"(out_cm_rng) : "memory");
                hmx_load_bias_bank(bias_s_hi, 0);
                asm volatile(HMX_CVT_UB_ACC("%0") HMX_STORE_CVT_CM("%1", "%2")
                             : : "r"(cvt_s_hi), "r"(out_s_hi), "r"(out_cm_rng) : "memory");
                hmx_load_bias_bank(bias_s_lo, 0);
                asm volatile(HMX_CVT_UB_ACC("%0") HMX_STORE_CVT_CM("%1", "%2")
                             : : "r"(cvt_s_lo), "r"(out_s_lo), "r"(out_cm_rng) : "memory");
#endif
            }
        }

        if (n_col_tiles & 1u) {
            const uint32_t  j       = n_col_tiles - 1u;
            const uint32_t  w_rng   = hmx_wt_b_range(tiles_in_group * HTP_MM_HMX_WEIGHT_B_TILE_SIZE);
            const uint8_t * wt_base = vtcm_weight_tiles + ((size_t) j * n_k_tiles + kt_base) * HTP_MM_HMX_WEIGHT_B_TILE_SIZE;
            const uint8_t * bias_hi = vtcm_weight_bias  + (((size_t) j * n_groups + g) * 2 + 0) * HTP_MM_HMX_BIAS_BANK_SIZE;
            const uint8_t * bias_lo = vtcm_weight_bias  + (((size_t) j * n_groups + g) * 2 + 1) * HTP_MM_HMX_BIAS_BANK_SIZE;

#if __HVX_ARCH__ >= 79
            hmx_load_bias_bank(bias_hi, 0);
            hmx_load_bias_bank(bias_lo, 1);
#endif

            for (uint32_t i = 0; i < n_row_tiles_64; ++i) {
                const uint8_t * act_base = vtcm_act + ((size_t) i * n_k_tiles + kt_base) * HTP_MM_HMX_TILE_SIZE;

                const size_t out_idx = (((size_t) g * n_row_tiles_64 + i) * n_col_tiles + j) * 2;
                uint8_t *    out_hi  = vtcm_out + (out_idx + 0) * HTP_MM_HMX_TILE_SIZE;
                uint8_t *    out_lo  = vtcm_out + (out_idx + 1) * HTP_MM_HMX_TILE_SIZE;

                asm volatile(HMX_CLRACC_INT() : : : "memory");
                asm volatile(HMX_LOAD_MPY_DEEP_U8_S8_CM("%0", "%1", "%2", "%3")
                             : : "r"(act_base), "r"(a_rng), "r"(wt_base), "r"(w_rng) : "memory");
#if __HVX_ARCH__ < 79
                hmx_load_bias_bank(bias_hi, 0);
#endif
                asm volatile(HMX_CVT_UB_ACC("%0") : : "r"(cvt_p_hi) : "memory");
                asm volatile(HMX_STORE_CVT_CM("%0", "%1") : : "r"(out_hi), "r"(out_cm_rng) : "memory");
#if __HVX_ARCH__ < 79
                hmx_load_bias_bank(bias_lo, 0);
#endif
                asm volatile(HMX_CVT_UB_ACC("%0") : : "r"(cvt_p_lo) : "memory");
                asm volatile(HMX_STORE_CVT_CM("%0", "%1") : : "r"(out_lo), "r"(out_cm_rng) : "memory");
            }
        }
    }
}

// Stage activation scales from VTCM to 128B-aligned L1D stack memory so scalar Rsf loads avoid VTCM stalls and SROA vextract spills.
static inline uint32_t (*stage_act_scales_to_l1d(
        uint32_t (* restrict dst)[32],
        const float * restrict vtcm_scales,
        size_t group_stride,
        uint32_t n_groups))[32] {
    asm("" : "+r"(dst));
    for (uint32_t g = 0; g < n_groups; ++g) {
        *(HVX_Vector *) dst[g] = hvx_vmem(vtcm_scales + g * group_stride);
    }
    return dst;
}

#define HMX_INT_FIN_ROW_NONE(acc_qf, row_idx, bias_base, bias_rb, c) \
    Q6_Vsf_equals_Vqf32(acc_qf)

#define HMX_INT_FIN_ROW_QF(acc_qf, row_idx, bias_base, bias_rb, c) \
    (acc_qf)

#define HMX_INT_FIN_ROW_F16(acc_qf, row_idx, bias_base, bias_rb, c) \
    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf((acc_qf), hmx_load_bias_f32_32_f16((bias_base) + (row_idx) * (bias_rb), (c))))

#define HMX_INT_FIN_ROW_F32(acc_qf, row_idx, bias_base, bias_rb, c) \
    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf((acc_qf), hmx_load_bias_f32_32_f32((bias_base) + (row_idx) * (bias_rb), (c))))

#define HMX_INT_BIAS_ROW_none(bias, off) NULL
#define HMX_INT_BIAS_ROW_f16(bias, off)  ((const uint8_t *) (bias) + (off))
#define HMX_INT_BIAS_ROW_f32(bias, off)  ((const uint8_t *) (bias) + (off))

static inline HVX_Vector hmx_qf32_to_f16_clamped_shuff(HVX_Vector q0, HVX_Vector q1) {
    const HVX_Vector max_hf = Q6_Vh_vsplat_R(0x7bff);
    const HVX_Vector min_hf = Q6_Vh_vsplat_R(0xfbff);
    HVX_Vector       vh     = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
    return Q6_Vhf_vmax_VhfVhf(min_hf, Q6_Vhf_vmin_VhfVhf(max_hf, vh));
}

static inline HVX_Vector hmx_pack_qf32_to_f16_bias_f16(
        HVX_Vector q_lo, HVX_Vector q_hi, const uint8_t * bias_row, size_t c) {
    const HVX_VectorPair vp_b = hmx_load_bias_f32_64_f16(bias_row, c);
    return hvx_vec_qf32_to_f16_clamped(
            Q6_Vqf32_vadd_Vqf32Vsf(q_lo, Q6_V_lo_W(vp_b)),
            Q6_Vqf32_vadd_Vqf32Vsf(q_hi, Q6_V_hi_W(vp_b)));
}

static inline HVX_Vector hmx_pack_qf32_to_f16_bias_f32(
        HVX_Vector q_lo, HVX_Vector q_hi, const uint8_t * bias_row, size_t c) {
    return hvx_vec_qf32_to_f16_clamped(
            Q6_Vqf32_vadd_Vqf32Vsf(q_lo, hmx_load_bias_f32_32_f32(bias_row, c)),
            Q6_Vqf32_vadd_Vqf32Vsf(q_hi, hmx_load_bias_f32_32_f32(bias_row, c + 32)));
}

// For values that cross a branch: these must be FP32, the compiler can miscompile the merge of QF32 values after a branch
static inline HVX_Vector hmx_pack_f32_to_f16_bias_f16(
        HVX_Vector v_lo, HVX_Vector v_hi, const uint8_t * bias_row, size_t c, size_t valid_c) {
    const HVX_VectorPair vp_b = hmx_load_bias_f32_64_f16(bias_row, c);
    const HVX_Vector     s0   = hvx_vec_add_f32_f32(v_lo, Q6_V_lo_W(vp_b));
    const HVX_Vector     s1   = (valid_c > 32) ? hvx_vec_add_f32_f32(v_hi, Q6_V_hi_W(vp_b)) : Q6_V_vzero();
    return hvx_vec_f32_to_f16_clamped(s0, s1);
}

static inline HVX_Vector hmx_pack_f32_to_f16_bias_f32(
        HVX_Vector v_lo, HVX_Vector v_hi, const uint8_t * bias_row, size_t c, size_t valid_c) {
    const HVX_Vector s0 = hvx_vec_add_f32_f32(v_lo, hmx_load_bias_f32_32_f32(bias_row, c));
    const HVX_Vector s1 = (valid_c > 32) ? hvx_vec_add_f32_f32(v_hi, hmx_load_bias_f32_32_f32(bias_row, c + 32)) : Q6_V_vzero();
    return hvx_vec_f32_to_f16_clamped(s0, s1);
}

#define HMX_INT_PACK_FP16_ROW_none(v_lo, v_hi, bias_base, bias_rb, row_idx, c) \
    hvx_vec_qf32_to_f16_clamped((v_lo), (v_hi))
#define HMX_INT_PACK_FP16_ROW_f16(v_lo, v_hi, bias_base, bias_rb, row_idx, c) \
    hmx_pack_qf32_to_f16_bias_f16((v_lo), (v_hi), (bias_base) + (row_idx) * (bias_rb), (c))
#define HMX_INT_PACK_FP16_ROW_f32(v_lo, v_hi, bias_base, bias_rb, row_idx, c) \
    hmx_pack_qf32_to_f16_bias_f32((v_lo), (v_hi), (bias_base) + (row_idx) * (bias_rb), (c))

#define HMX_INT_PACK_SF_FP16_TAIL_none(v_lo, v_hi, bias_base, bias_rb, row_idx, c, valid_c) \
    hvx_vec_f32_to_f16_clamped((v_lo), (v_hi))
#define HMX_INT_PACK_SF_FP16_TAIL_f16(v_lo, v_hi, bias_base, bias_rb, row_idx, c, valid_c) \
    hmx_pack_f32_to_f16_bias_f16((v_lo), (v_hi), (bias_base) + (row_idx) * (bias_rb), (c), (valid_c))
#define HMX_INT_PACK_SF_FP16_TAIL_f32(v_lo, v_hi, bias_base, bias_rb, row_idx, c, valid_c) \
    hmx_pack_f32_to_f16_bias_f32((v_lo), (v_hi), (bias_base) + (row_idx) * (bias_rb), (c), (valid_c))

#define HMX_INT_PACK_SF_FP16_ROW_none(v_lo, v_hi, bias_base, bias_rb, row_idx, c) \
    HMX_INT_PACK_SF_FP16_TAIL_none(v_lo, v_hi, bias_base, bias_rb, row_idx, c, 64)
#define HMX_INT_PACK_SF_FP16_ROW_f16(v_lo, v_hi, bias_base, bias_rb, row_idx, c) \
    HMX_INT_PACK_SF_FP16_TAIL_f16(v_lo, v_hi, bias_base, bias_rb, row_idx, c, 64)
#define HMX_INT_PACK_SF_FP16_ROW_f32(v_lo, v_hi, bias_base, bias_rb, row_idx, c) \
    HMX_INT_PACK_SF_FP16_TAIL_f32(v_lo, v_hi, bias_base, bias_rb, row_idx, c, 64)

#define DEFINE_W8A8_EVAL_TILE_QUAD(SFX, FIN_ROW)                                                                                            \
static inline void w8a8_sm_eval_tile_quad_1g_##SFX(                                                                                         \
        const uint8_t * restrict tile_base,                                                                                                 \
        const float * restrict dw_base,                                                                                                     \
        size_t c,                                                                                                                           \
        const uint32_t * restrict da,                                                                                                       \
        const uint8_t * restrict bias_row0,                                                                                                 \
        size_t bias_row_bytes,                                                                                                              \
        uint32_t n_rows,                                                                                                                    \
        size_t r,                                                                                                                           \
        bool full_quad,                                                                                                                     \
        HVX_Vector * v_out0,                                                                                                                \
        HVX_Vector * v_out1,                                                                                                                \
        HVX_Vector * v_out2,                                                                                                                \
        HVX_Vector * v_out3) {                                                                                                              \
    (void) bias_row0;                                                                                                                       \
    (void) bias_row_bytes;                                                                                                                  \
    const HVX_Vector sign_80  = Q6_Vb_vsplat_R(0x80);                                                                                       \
    const size_t     c0       = c >> 5;                                                                                                     \
    const uint8_t *  tp       = tile_base + c0 * 2 * HTP_MM_HMX_TILE_SIZE;                                                                  \
    const HVX_Vector v_hi_s8  = Q6_V_vxor_VV(*(const HVX_Vector *) tp, sign_80);                                                            \
    const HVX_Vector v_lo_u8  = *(const HVX_Vector *) (tp + HTP_MM_HMX_TILE_SIZE);                                                          \
    const HVX_Vector v_dw_qf  = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dw_base + c));                                                   \
    HVX_VectorPair vp_i16    = Q6_W_vshuff_VVR(v_hi_s8, v_lo_u8, -1);                                                                       \
    HVX_VectorPair vp_i32_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));                                                                         \
    HVX_VectorPair vp_i32_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));                                                                         \
    HVX_Vector v_f32_0   = Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_i32_01));                                                                          \
    HVX_Vector v_acc0_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(v_f32_0, da[0]), v_dw_qf);                                   \
    *v_out0 = FIN_ROW(v_acc0_qf, 0, bias_row0, bias_row_bytes, c);                                                                          \
    if (full_quad || r + 1 < n_rows) {                                                                                                      \
        HVX_Vector v_f32_1   = Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_i32_01));                                                                      \
        HVX_Vector v_acc1_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(v_f32_1, da[1]), v_dw_qf);                               \
        *v_out1 = FIN_ROW(v_acc1_qf, 1, bias_row0, bias_row_bytes, c);                                                                      \
    }                                                                                                                                       \
    if (full_quad || r + 2 < n_rows) {                                                                                                      \
        HVX_Vector v_f32_2   = Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_i32_23));                                                                      \
        HVX_Vector v_acc2_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(v_f32_2, da[2]), v_dw_qf);                               \
        *v_out2 = FIN_ROW(v_acc2_qf, 2, bias_row0, bias_row_bytes, c);                                                                      \
    }                                                                                                                                       \
    if (full_quad || r + 3 < n_rows) {                                                                                                      \
        HVX_Vector v_f32_3   = Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_i32_23));                                                                      \
        HVX_Vector v_acc3_qf = Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(v_f32_3, da[3]), v_dw_qf);                               \
        *v_out3 = FIN_ROW(v_acc3_qf, 3, bias_row0, bias_row_bytes, c);                                                                      \
    }                                                                                                                                       \
}                                                                                                                                           \
static inline void w8a8_sm_eval_tile_quad_2g_##SFX(                                                                                         \
        const uint8_t * restrict tile_base0,                                                                                                \
        const uint8_t * restrict tile_base1,                                                                                                \
        const float * restrict dw_base,                                                                                                     \
        size_t c,                                                                                                                           \
        const uint32_t * restrict da0,                                                                                                      \
        const uint32_t * restrict da1,                                                                                                      \
        const uint8_t * restrict bias_row0,                                                                                                 \
        size_t bias_row_bytes,                                                                                                              \
        uint32_t n_rows,                                                                                                                    \
        size_t r,                                                                                                                           \
        bool full_quad,                                                                                                                     \
        HVX_Vector * v_out0,                                                                                                                \
        HVX_Vector * v_out1,                                                                                                                \
        HVX_Vector * v_out2,                                                                                                                \
        HVX_Vector * v_out3) {                                                                                                              \
    (void) bias_row0;                                                                                                                       \
    (void) bias_row_bytes;                                                                                                                  \
    const HVX_Vector sign_80   = Q6_Vb_vsplat_R(0x80);                                                                                      \
    const size_t     c0        = c >> 5;                                                                                                    \
    const size_t     tile_off  = c0 * 2 * HTP_MM_HMX_TILE_SIZE;                                                                             \
    const uint8_t *  tp0       = tile_base0 + tile_off;                                                                                     \
    const uint8_t *  tp1       = tile_base1 + tile_off;                                                                                     \
    const float *    dwp       = dw_base + c0 * 64;                                                                                         \
    const HVX_Vector v_hi0_s8  = Q6_V_vxor_VV(*(const HVX_Vector *) tp0, sign_80);                                                          \
    const HVX_Vector v_lo0_u8  = *(const HVX_Vector *) (tp0 + HTP_MM_HMX_TILE_SIZE);                                                        \
    const HVX_Vector v_dw0_qf  = hvx_vec_f32_to_qf32(*(const HVX_Vector *) dwp);                                                            \
    HVX_VectorPair   vp0_i16   = Q6_W_vshuff_VVR(v_hi0_s8, v_lo0_u8, -1);                                                                   \
    HVX_VectorPair   vp0_01    = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp0_i16));                                                                      \
    HVX_VectorPair   vp0_23    = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp0_i16));                                                                      \
    const HVX_Vector v_hi1_s8  = Q6_V_vxor_VV(*(const HVX_Vector *) tp1, sign_80);                                                          \
    const HVX_Vector v_lo1_u8  = *(const HVX_Vector *) (tp1 + HTP_MM_HMX_TILE_SIZE);                                                        \
    const HVX_Vector v_dw1_qf  = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dwp + 32));                                                     \
    HVX_VectorPair   vp1_i16   = Q6_W_vshuff_VVR(v_hi1_s8, v_lo1_u8, -1);                                                                   \
    HVX_VectorPair   vp1_01    = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp1_i16));                                                                      \
    HVX_VectorPair   vp1_23    = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp1_i16));                                                                      \
    HVX_Vector v_acc0_qf = Q6_Vqf32_vadd_Vqf32Vqf32(                                                                                        \
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp0_01)), da0[0]), v_dw0_qf),                    \
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp1_01)), da1[0]), v_dw1_qf));                   \
    *v_out0 = FIN_ROW(v_acc0_qf, 0, bias_row0, bias_row_bytes, c);                                                                          \
    if (full_quad || r + 1 < n_rows) {                                                                                                      \
        HVX_Vector v_acc1_qf = Q6_Vqf32_vadd_Vqf32Vqf32(                                                                                    \
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp0_01)), da0[1]), v_dw0_qf),                \
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp1_01)), da1[1]), v_dw1_qf));               \
        *v_out1 = FIN_ROW(v_acc1_qf, 1, bias_row0, bias_row_bytes, c);                                                                      \
    }                                                                                                                                       \
    if (full_quad || r + 2 < n_rows) {                                                                                                      \
        HVX_Vector v_acc2_qf = Q6_Vqf32_vadd_Vqf32Vqf32(                                                                                    \
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp0_23)), da0[2]), v_dw0_qf),                \
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp1_23)), da1[2]), v_dw1_qf));               \
        *v_out2 = FIN_ROW(v_acc2_qf, 2, bias_row0, bias_row_bytes, c);                                                                      \
    }                                                                                                                                       \
    if (full_quad || r + 3 < n_rows) {                                                                                                      \
        HVX_Vector v_acc3_qf = Q6_Vqf32_vadd_Vqf32Vqf32(                                                                                    \
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp0_23)), da0[3]), v_dw0_qf),                \
                Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp1_23)), da1[3]), v_dw1_qf));               \
        *v_out3 = FIN_ROW(v_acc3_qf, 3, bias_row0, bias_row_bytes, c);                                                                      \
    }                                                                                                                                       \
}                                                                                                                                           \
static inline void w8a8_sm_eval_tile_quad_ng_##SFX(                                                                                         \
        const uint8_t * restrict tile_base,                                                                                                 \
        const float * restrict dw_base,                                                                                                     \
        size_t group_stride,                                                                                                                \
        uint32_t n_groups,                                                                                                                  \
        const uint32_t * restrict da_quad_base,                                                                                             \
        HVX_Vector sign_80,                                                                                                                 \
        const uint8_t * restrict bias_row_base,                                                                                             \
        size_t c,                                                                                                                           \
        size_t bias_row_bytes,                                                                                                              \
        uint32_t n_rows,                                                                                                                    \
        size_t r,                                                                                                                           \
        bool full_quad,                                                                                                                     \
        HVX_Vector * v_out0,                                                                                                                \
        HVX_Vector * v_out1,                                                                                                                \
        HVX_Vector * v_out2,                                                                                                                \
        HVX_Vector * v_out3) {                                                                                                              \
    (void) bias_row_base;                                                                                                                   \
    (void) bias_row_bytes;                                                                                                                  \
    const size_t     c0 = c >> 5;                                                                                                           \
    const uint8_t *  tp = tile_base + c0 * 2 * HTP_MM_HMX_TILE_SIZE;                                                                        \
    const float *    dw = dw_base + c0 * (size_t) n_groups * 32;                                                                            \
    const uint32_t * da = da_quad_base;                                                                                                     \
    HVX_Vector v_acc0_qf = Q6_V_vzero();                                                                                                    \
    HVX_Vector v_acc1_qf = Q6_V_vzero();                                                                                                    \
    HVX_Vector v_acc2_qf = Q6_V_vzero();                                                                                                    \
    HVX_Vector v_acc3_qf = Q6_V_vzero();                                                                                                    \
    for (uint32_t g = 0; g < n_groups; ++g) {                                                                                               \
        const HVX_Vector v_hi_s8  = Q6_V_vxor_VV(*(const HVX_Vector *) tp, sign_80);                                                        \
        const HVX_Vector v_lo_u8  = *(const HVX_Vector *) (tp + HTP_MM_HMX_TILE_SIZE);                                                      \
        const HVX_Vector v_dw_qf  = hvx_vec_f32_to_qf32(*(const HVX_Vector *) dw);                                                          \
        HVX_VectorPair vp_i16    = Q6_W_vshuff_VVR(v_hi_s8, v_lo_u8, -1);                                                                   \
        HVX_VectorPair vp_i32_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));                                                                     \
        HVX_VectorPair vp_i32_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));                                                                     \
        HVX_Vector v_f32_0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_i32_01));                                                                        \
        HVX_Vector v_f32_1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_i32_01));                                                                        \
        HVX_Vector v_f32_2 = Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_i32_23));                                                                        \
        HVX_Vector v_f32_3 = Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_i32_23));                                                                        \
        v_acc0_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc0_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(v_f32_0, da[0]), v_dw_qf));     \
        v_acc1_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc1_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(v_f32_1, da[1]), v_dw_qf));     \
        v_acc2_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc2_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(v_f32_2, da[2]), v_dw_qf));     \
        v_acc3_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc3_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(v_f32_3, da[3]), v_dw_qf));     \
        tp += group_stride;                                                                                                                 \
        dw += 32;                                                                                                                           \
        da += 32;                                                                                                                           \
    }                                                                                                                                       \
    *v_out0 = FIN_ROW(v_acc0_qf, 0, bias_row_base, bias_row_bytes, c);                                                                      \
    if (full_quad || r + 1 < n_rows) {                                                                                                      \
        *v_out1 = FIN_ROW(v_acc1_qf, 1, bias_row_base, bias_row_bytes, c);                                                                  \
    }                                                                                                                                       \
    if (full_quad || r + 2 < n_rows) {                                                                                                      \
        *v_out2 = FIN_ROW(v_acc2_qf, 2, bias_row_base, bias_row_bytes, c);                                                                  \
    }                                                                                                                                       \
    if (full_quad || r + 3 < n_rows) {                                                                                                      \
        *v_out3 = FIN_ROW(v_acc3_qf, 3, bias_row_base, bias_row_bytes, c);                                                                  \
    }                                                                                                                                       \
}                                                                                                                                           \
static inline void w8a8_sm_eval_tile_quad_chunked_##SFX(                                                                                    \
        const uint8_t * restrict tile_base,                                                                                                 \
        const float * restrict dw_base,                                                                                                     \
        const float * restrict act_scales_blk_base,                                                                                         \
        size_t group_stride,                                                                                                                \
        uint32_t mc_pad,                                                                                                                    \
        uint32_t n_groups,                                                                                                                  \
        size_t lane,                                                                                                                        \
        uint32_t (*da_ptr)[32],                                                                                                             \
        HVX_Vector sign_80,                                                                                                                 \
        const uint8_t * restrict bias_row_base,                                                                                             \
        size_t c,                                                                                                                           \
        size_t bias_row_bytes,                                                                                                              \
        uint32_t n_rows,                                                                                                                    \
        size_t r,                                                                                                                           \
        bool full_quad,                                                                                                                     \
        HVX_Vector * v_out0,                                                                                                                \
        HVX_Vector * v_out1,                                                                                                                \
        HVX_Vector * v_out2,                                                                                                                \
        HVX_Vector * v_out3) {                                                                                                              \
    (void) bias_row_base;                                                                                                                   \
    (void) bias_row_bytes;                                                                                                                  \
    const size_t    c0 = c >> 5;                                                                                                            \
    const uint8_t * tp = tile_base + c0 * 2 * HTP_MM_HMX_TILE_SIZE;                                                                         \
    const float *   dw = dw_base + c0 * (size_t) n_groups * 32;                                                                             \
    HVX_Vector v_acc0_qf = Q6_V_vzero();                                                                                                    \
    HVX_Vector v_acc1_qf = Q6_V_vzero();                                                                                                    \
    HVX_Vector v_acc2_qf = Q6_V_vzero();                                                                                                    \
    HVX_Vector v_acc3_qf = Q6_V_vzero();                                                                                                    \
    for (uint32_t g_base = 0; g_base < n_groups; g_base += 16u) {                                                                           \
        const uint32_t   g_cnt = hex_smin(n_groups - g_base, 16u);                                                                          \
        da_ptr                 = stage_act_scales_to_l1d(da_ptr, act_scales_blk_base + (size_t) g_base * mc_pad, mc_pad, g_cnt);            \
        const uint32_t * da    = &da_ptr[0][lane];                                                                                          \
        for (uint32_t gi = 0; gi < g_cnt; ++gi) {                                                                                           \
            const HVX_Vector v_hi_s8  = Q6_V_vxor_VV(*(const HVX_Vector *) tp, sign_80);                                                    \
            const HVX_Vector v_lo_u8  = *(const HVX_Vector *) (tp + HTP_MM_HMX_TILE_SIZE);                                                  \
            const HVX_Vector v_dw_qf  = hvx_vec_f32_to_qf32(*(const HVX_Vector *) dw);                                                      \
            HVX_VectorPair vp_i16    = Q6_W_vshuff_VVR(v_hi_s8, v_lo_u8, -1);                                                               \
            HVX_VectorPair vp_i32_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));                                                                 \
            HVX_VectorPair vp_i32_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));                                                                 \
            HVX_Vector v_f32_0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_i32_01));                                                                    \
            HVX_Vector v_f32_1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_i32_01));                                                                    \
            HVX_Vector v_f32_2 = Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_i32_23));                                                                    \
            HVX_Vector v_f32_3 = Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_i32_23));                                                                    \
            v_acc0_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc0_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(v_f32_0, da[0]), v_dw_qf)); \
            v_acc1_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc1_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(v_f32_1, da[1]), v_dw_qf)); \
            v_acc2_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc2_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(v_f32_2, da[2]), v_dw_qf)); \
            v_acc3_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc3_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(v_f32_3, da[3]), v_dw_qf)); \
            tp += group_stride;                                                                                                             \
            dw += 32;                                                                                                                       \
            da += 32;                                                                                                                       \
        }                                                                                                                                   \
    }                                                                                                                                       \
    *v_out0 = FIN_ROW(v_acc0_qf, 0, bias_row_base, bias_row_bytes, c);                                                                      \
    if (full_quad || r + 1 < n_rows) {                                                                                                      \
        *v_out1 = FIN_ROW(v_acc1_qf, 1, bias_row_base, bias_row_bytes, c);                                                                  \
    }                                                                                                                                       \
    if (full_quad || r + 2 < n_rows) {                                                                                                      \
        *v_out2 = FIN_ROW(v_acc2_qf, 2, bias_row_base, bias_row_bytes, c);                                                                  \
    }                                                                                                                                       \
    if (full_quad || r + 3 < n_rows) {                                                                                                      \
        *v_out3 = FIN_ROW(v_acc3_qf, 3, bias_row_base, bias_row_bytes, c);                                                                  \
    }                                                                                                                                       \
}

DEFINE_W8A8_EVAL_TILE_QUAD(none, HMX_INT_FIN_ROW_NONE)
DEFINE_W8A8_EVAL_TILE_QUAD(qf,   HMX_INT_FIN_ROW_QF)
DEFINE_W8A8_EVAL_TILE_QUAD(f16,  HMX_INT_FIN_ROW_F16)
DEFINE_W8A8_EVAL_TILE_QUAD(f32,  HMX_INT_FIN_ROW_F32)

#define HMX_INT_STORE_VEC_nt(ptr, val) hvx_vmem_store_nt((ptr), (val))
#define HMX_INT_STORE_VEC_u(ptr, val)  (hvx_vmemu((ptr)) = (val))

#define W8A8_COL_FULL_QUAD_1G_FP32(SFX, STORE_MODE)                                                      \
    for (size_t c = 0; c < limit_c_aligned; c += 32) {                                                   \
        HVX_Vector v0, v1, v2, v3;                                                                       \
        w8a8_sm_eval_tile_quad_1g_##SFX(tile_base, dw_base, c, da,                                       \
                                        bias_row0, bias_row_bytes, n_rows, r, true, &v0, &v1, &v2, &v3); \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 0 * dst_stride, v0);                               \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 1 * dst_stride, v1);                               \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 2 * dst_stride, v2);                               \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 3 * dst_stride, v3);                               \
    }

#define W8A8_COL_STEP_1G_FP32(SFX, STORE_MODE)                                                                \
    if (r + 3 < n_rows) {                                                                                     \
        W8A8_COL_FULL_QUAD_1G_FP32(SFX, STORE_MODE)                                                           \
    } else {                                                                                                  \
        for (size_t c = 0; c < limit_c_aligned; c += 32) {                                                    \
            HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                           \
            w8a8_sm_eval_tile_quad_1g_##SFX(tile_base, dw_base, c, da,                                        \
                                            bias_row0, bias_row_bytes, n_rows, r, false, &v0, &v1, &v2, &v3); \
            hvx_vmemu(out_row0 + c + 0 * dst_stride) = v0;                                                    \
            if (r + 1 < n_rows) hvx_vmemu(out_row0 + c + 1 * dst_stride) = v1;                                \
            if (r + 2 < n_rows) hvx_vmemu(out_row0 + c + 2 * dst_stride) = v2;                                \
            if (r + 3 < n_rows) hvx_vmemu(out_row0 + c + 3 * dst_stride) = v3;                                \
        }                                                                                                     \
    }                                                                                                         \
    if (limit_c_aligned < limit_c) {                                                                          \
        const size_t c           = limit_c_aligned;                                                           \
        const size_t valid_bytes = (limit_c - c) * sizeof(float);                                             \
        HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                               \
        w8a8_sm_eval_tile_quad_1g_##SFX(tile_base, dw_base, c, da,                                            \
                                        bias_row0, bias_row_bytes, n_rows, r, false, &v0, &v1, &v2, &v3);     \
        hvx_vec_store_u(out_row0 + c + 0 * dst_stride, valid_bytes, v0);                                      \
        if (r + 1 < n_rows) hvx_vec_store_u(out_row0 + c + 1 * dst_stride, valid_bytes, v1);                  \
        if (r + 2 < n_rows) hvx_vec_store_u(out_row0 + c + 2 * dst_stride, valid_bytes, v2);                  \
        if (r + 3 < n_rows) hvx_vec_store_u(out_row0 + c + 3 * dst_stride, valid_bytes, v3);                  \
    }

#define W8A8_COL_FULL_QUAD_2G_FP32(SFX, STORE_MODE)                                                        \
    for (size_t c = 0; c < limit_c_aligned; c += 32) {                                                     \
        HVX_Vector v0, v1, v2, v3;                                                                         \
        w8a8_sm_eval_tile_quad_2g_##SFX(tile_base0, tile_base1, dw_base, c, da0, da1,                      \
                                        bias_row0, bias_row_bytes, n_rows, r, true, &v0, &v1, &v2, &v3);   \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 0 * dst_stride, v0);                                 \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 1 * dst_stride, v1);                                 \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 2 * dst_stride, v2);                                 \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 3 * dst_stride, v3);                                 \
    }

#define W8A8_COL_STEP_2G_FP32(SFX, STORE_MODE)                                                                  \
    if (r + 3 < n_rows) {                                                                                       \
        W8A8_COL_FULL_QUAD_2G_FP32(SFX, STORE_MODE)                                                             \
    } else {                                                                                                    \
        for (size_t c = 0; c < limit_c_aligned; c += 32) {                                                      \
            HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                             \
            w8a8_sm_eval_tile_quad_2g_##SFX(tile_base0, tile_base1, dw_base, c, da0, da1,                       \
                                            bias_row0, bias_row_bytes, n_rows, r, false, &v0, &v1, &v2, &v3);   \
            hvx_vmemu(out_row0 + c + 0 * dst_stride) = v0;                                                      \
            if (r + 1 < n_rows) hvx_vmemu(out_row0 + c + 1 * dst_stride) = v1;                                  \
            if (r + 2 < n_rows) hvx_vmemu(out_row0 + c + 2 * dst_stride) = v2;                                  \
            if (r + 3 < n_rows) hvx_vmemu(out_row0 + c + 3 * dst_stride) = v3;                                  \
        }                                                                                                       \
    }                                                                                                           \
    if (limit_c_aligned < limit_c) {                                                                            \
        const size_t c           = limit_c_aligned;                                                             \
        const size_t valid_bytes = (limit_c - c) * sizeof(float);                                               \
        HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                                 \
        w8a8_sm_eval_tile_quad_2g_##SFX(tile_base0, tile_base1, dw_base, c, da0, da1,                           \
                                        bias_row0, bias_row_bytes, n_rows, r, false, &v0, &v1, &v2, &v3);       \
        hvx_vec_store_u(out_row0 + c + 0 * dst_stride, valid_bytes, v0);                                        \
        if (r + 1 < n_rows) hvx_vec_store_u(out_row0 + c + 1 * dst_stride, valid_bytes, v1);                    \
        if (r + 2 < n_rows) hvx_vec_store_u(out_row0 + c + 2 * dst_stride, valid_bytes, v2);                    \
        if (r + 3 < n_rows) hvx_vec_store_u(out_row0 + c + 3 * dst_stride, valid_bytes, v3);                    \
    }

#define W8A8_COL_FULL_QUAD_NG_FP32(SFX, STORE_MODE)                                                             \
    for (size_t c = 0; c < limit_c_aligned; c += 32) {                                                          \
        HVX_Vector v0, v1, v2, v3;                                                                              \
        w8a8_sm_eval_tile_quad_ng_##SFX(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,      \
                                        bias_row_base, c, bias_row_bytes, n_rows, r, true, &v0, &v1, &v2, &v3); \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 0 * dst_stride, v0);                                  \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 1 * dst_stride, v1);                                  \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 2 * dst_stride, v2);                                  \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 3 * dst_stride, v3);                                  \
    }

#define W8A8_COL_STEP_NG_FP32(SFX, STORE_MODE)                                                                        \
    if (r + 3 < n_rows) {                                                                                             \
        W8A8_COL_FULL_QUAD_NG_FP32(SFX, STORE_MODE)                                                                   \
    } else {                                                                                                          \
        for (size_t c = 0; c < limit_c_aligned; c += 32) {                                                            \
            HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                                   \
            w8a8_sm_eval_tile_quad_ng_##SFX(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,        \
                                            bias_row_base, c, bias_row_bytes, n_rows, r, false, &v0, &v1, &v2, &v3);  \
            hvx_vmemu(out_row_base + c + 0 * dst_stride) = v0;                                                        \
            if (r + 1 < n_rows) hvx_vmemu(out_row_base + c + 1 * dst_stride) = v1;                                    \
            if (r + 2 < n_rows) hvx_vmemu(out_row_base + c + 2 * dst_stride) = v2;                                    \
            if (r + 3 < n_rows) hvx_vmemu(out_row_base + c + 3 * dst_stride) = v3;                                    \
        }                                                                                                             \
    }                                                                                                                 \
    if (limit_c_aligned < limit_c) {                                                                                  \
        const size_t c           = limit_c_aligned;                                                                   \
        const size_t valid_bytes = (limit_c - c) * sizeof(float);                                                     \
        HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                                       \
        w8a8_sm_eval_tile_quad_ng_##SFX(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,            \
                                        bias_row_base, c, bias_row_bytes, n_rows, r, false, &v0, &v1, &v2, &v3);      \
        hvx_vec_store_u(out_row_base + c + 0 * dst_stride, valid_bytes, v0);                                          \
        if (r + 1 < n_rows) hvx_vec_store_u(out_row_base + c + 1 * dst_stride, valid_bytes, v1);                      \
        if (r + 2 < n_rows) hvx_vec_store_u(out_row_base + c + 2 * dst_stride, valid_bytes, v2);                      \
        if (r + 3 < n_rows) hvx_vec_store_u(out_row_base + c + 3 * dst_stride, valid_bytes, v3);                      \
    }

#define W8A8_COL_FULL_QUAD_CHUNKED_FP32(SFX, STORE_MODE)                                                             \
    for (size_t c = 0; c < limit_c_aligned; c += 32) {                                                               \
        HVX_Vector v0, v1, v2, v3;                                                                                   \
        w8a8_sm_eval_tile_quad_chunked_##SFX(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,          \
                                             n_groups, lane, da_ptr, sign_80,                                        \
                                             bias_row_base, c, bias_row_bytes, n_rows, r, true, &v0, &v1, &v2, &v3); \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 0 * dst_stride, v0);                                       \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 1 * dst_stride, v1);                                       \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 2 * dst_stride, v2);                                       \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 3 * dst_stride, v3);                                       \
    }

#define W8A8_COL_STEP_CHUNKED_FP32(SFX, STORE_MODE)                                                                       \
    if (r + 3 < n_rows) {                                                                                                 \
        W8A8_COL_FULL_QUAD_CHUNKED_FP32(SFX, STORE_MODE)                                                                  \
    } else {                                                                                                              \
        for (size_t c = 0; c < limit_c_aligned; c += 32) {                                                                \
            HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                                       \
            w8a8_sm_eval_tile_quad_chunked_##SFX(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,           \
                                                 n_groups, lane, da_ptr, sign_80,                                         \
                                                 bias_row_base, c, bias_row_bytes, n_rows, r, false, &v0, &v1, &v2, &v3); \
            hvx_vmemu(out_row_base + c + 0 * dst_stride) = v0;                                                            \
            if (r + 1 < n_rows) hvx_vmemu(out_row_base + c + 1 * dst_stride) = v1;                                        \
            if (r + 2 < n_rows) hvx_vmemu(out_row_base + c + 2 * dst_stride) = v2;                                        \
            if (r + 3 < n_rows) hvx_vmemu(out_row_base + c + 3 * dst_stride) = v3;                                        \
        }                                                                                                                 \
    }                                                                                                                     \
    if (limit_c_aligned < limit_c) {                                                                                      \
        const size_t c           = limit_c_aligned;                                                                       \
        const size_t valid_bytes = (limit_c - c) * sizeof(float);                                                         \
        HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                                           \
        w8a8_sm_eval_tile_quad_chunked_##SFX(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,               \
                                             n_groups, lane, da_ptr, sign_80,                                             \
                                             bias_row_base, c, bias_row_bytes, n_rows, r, false, &v0, &v1, &v2, &v3);     \
        hvx_vec_store_u(out_row_base + c + 0 * dst_stride, valid_bytes, v0);                                              \
        if (r + 1 < n_rows) hvx_vec_store_u(out_row_base + c + 1 * dst_stride, valid_bytes, v1);                          \
        if (r + 2 < n_rows) hvx_vec_store_u(out_row_base + c + 2 * dst_stride, valid_bytes, v2);                          \
        if (r + 3 < n_rows) hvx_vec_store_u(out_row_base + c + 3 * dst_stride, valid_bytes, v3);                          \
    }

#define W8A8_COL_FULL_QUAD_1G_FP16(SFX, STORE_MODE)                                                                 \
    for (size_t c = 0; c < limit_c_aligned; c += 64) {                                                              \
        HVX_Vector v0_lo, v1_lo, v2_lo, v3_lo;                                                                      \
        HVX_Vector v0_hi, v1_hi, v2_hi, v3_hi;                                                                      \
        w8a8_sm_eval_tile_quad_1g_qf(tile_base, dw_base, c, da, NULL, 0, n_rows, r, true,                           \
                                     &v0_lo, &v1_lo, &v2_lo, &v3_lo);                                               \
        w8a8_sm_eval_tile_quad_1g_qf(tile_base, dw_base, c + 32, da, NULL, 0, n_rows, r, true,                      \
                                     &v0_hi, &v1_hi, &v2_hi, &v3_hi);                                               \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 0 * dst_stride,                                               \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v0_lo, v0_hi, bias_row0, bias_row_bytes, 0, c)); \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 1 * dst_stride,                                               \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v1_lo, v1_hi, bias_row0, bias_row_bytes, 1, c)); \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 2 * dst_stride,                                               \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v2_lo, v2_hi, bias_row0, bias_row_bytes, 2, c)); \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 3 * dst_stride,                                               \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v3_lo, v3_hi, bias_row0, bias_row_bytes, 3, c)); \
    }

#define W8A8_COL_STEP_1G_FP16(SFX, STORE_MODE)                                                                     \
    (void) bias_row0;                                                                                              \
    (void) bias_row_bytes;                                                                                         \
    if (r + 3 < n_rows) {                                                                                          \
        W8A8_COL_FULL_QUAD_1G_FP16(SFX, STORE_MODE)                                                                \
    } else {                                                                                                       \
        for (size_t c = 0; c < limit_c_aligned; c += 64) {                                                         \
            HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                    \
            HVX_Vector v0_hi, v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();                    \
            w8a8_sm_eval_tile_quad_1g_none(tile_base, dw_base, c, da, NULL, 0, n_rows, r, false,                     \
                                         &v0_lo, &v1_lo, &v2_lo, &v3_lo);                                          \
            w8a8_sm_eval_tile_quad_1g_none(tile_base, dw_base, c + 32, da, NULL, 0, n_rows, r, false,                \
                                         &v0_hi, &v1_hi, &v2_hi, &v3_hi);                                          \
            hvx_vmemu(out_row0 + c + 0 * dst_stride) =                                                             \
                HMX_INT_PACK_SF_FP16_ROW_##SFX(v0_lo, v0_hi, bias_row0, bias_row_bytes, 0, c);                        \
            if (r + 1 < n_rows) {                                                                                  \
                hvx_vmemu(out_row0 + c + 1 * dst_stride) =                                                         \
                    HMX_INT_PACK_SF_FP16_ROW_##SFX(v1_lo, v1_hi, bias_row0, bias_row_bytes, 1, c);                    \
            }                                                                                                      \
            if (r + 2 < n_rows) {                                                                                  \
                hvx_vmemu(out_row0 + c + 2 * dst_stride) =                                                         \
                    HMX_INT_PACK_SF_FP16_ROW_##SFX(v2_lo, v2_hi, bias_row0, bias_row_bytes, 2, c);                    \
            }                                                                                                      \
            if (r + 3 < n_rows) {                                                                                  \
                hvx_vmemu(out_row0 + c + 3 * dst_stride) =                                                         \
                    HMX_INT_PACK_SF_FP16_ROW_##SFX(v3_lo, v3_hi, bias_row0, bias_row_bytes, 3, c);                    \
            }                                                                                                      \
        }                                                                                                          \
    }                                                                                                              \
    if (limit_c_aligned < limit_c) {                                                                               \
        const size_t c           = limit_c_aligned;                                                                \
        const size_t valid_c     = limit_c - c;                                                                    \
        const size_t valid_bytes = valid_c * sizeof(__fp16);                                                       \
        HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                        \
        HVX_Vector v0_hi = Q6_V_vzero(), v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();         \
        w8a8_sm_eval_tile_quad_1g_none(tile_base, dw_base, c, da, NULL, 0, n_rows, r, false,                         \
                                     &v0_lo, &v1_lo, &v2_lo, &v3_lo);                                              \
        if (valid_c > 32) {                                                                                        \
            w8a8_sm_eval_tile_quad_1g_none(tile_base, dw_base, c + 32, da, NULL, 0, n_rows, r, false,                \
                                         &v0_hi, &v1_hi, &v2_hi, &v3_hi);                                          \
        }                                                                                                          \
        hvx_vec_store_u(out_row0 + c + 0 * dst_stride, valid_bytes,                                                \
                        HMX_INT_PACK_SF_FP16_TAIL_##SFX(v0_lo, v0_hi, bias_row0, bias_row_bytes, 0, c, valid_c));     \
        if (r + 1 < n_rows) {                                                                                      \
            hvx_vec_store_u(out_row0 + c + 1 * dst_stride, valid_bytes,                                            \
                            HMX_INT_PACK_SF_FP16_TAIL_##SFX(v1_lo, v1_hi, bias_row0, bias_row_bytes, 1, c, valid_c)); \
        }                                                                                                          \
        if (r + 2 < n_rows) {                                                                                      \
            hvx_vec_store_u(out_row0 + c + 2 * dst_stride, valid_bytes,                                            \
                            HMX_INT_PACK_SF_FP16_TAIL_##SFX(v2_lo, v2_hi, bias_row0, bias_row_bytes, 2, c, valid_c)); \
        }                                                                                                          \
        if (r + 3 < n_rows) {                                                                                      \
            hvx_vec_store_u(out_row0 + c + 3 * dst_stride, valid_bytes,                                            \
                            HMX_INT_PACK_SF_FP16_TAIL_##SFX(v3_lo, v3_hi, bias_row0, bias_row_bytes, 3, c, valid_c)); \
        }                                                                                                          \
    }

#define W8A8_COL_FULL_QUAD_2G_FP16(SFX, STORE_MODE)                                                                \
    for (size_t c = 0; c < limit_c_aligned; c += 64) {                                                             \
        HVX_Vector v0_lo, v1_lo, v2_lo, v3_lo;                                                                     \
        HVX_Vector v0_hi, v1_hi, v2_hi, v3_hi;                                                                     \
        w8a8_sm_eval_tile_quad_2g_qf(tile_base0, tile_base1, dw_base, c, da0, da1, NULL, 0, n_rows, r, true,       \
                                     &v0_lo, &v1_lo, &v2_lo, &v3_lo);                                              \
        w8a8_sm_eval_tile_quad_2g_qf(tile_base0, tile_base1, dw_base, c + 32, da0, da1, NULL, 0, n_rows, r, true,  \
                                     &v0_hi, &v1_hi, &v2_hi, &v3_hi);                                              \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 0 * dst_stride,                                              \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v0_lo, v0_hi, bias_row0, bias_row_bytes, 0, c));\
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 1 * dst_stride,                                              \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v1_lo, v1_hi, bias_row0, bias_row_bytes, 1, c));\
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 2 * dst_stride,                                              \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v2_lo, v2_hi, bias_row0, bias_row_bytes, 2, c));\
        HMX_INT_STORE_VEC_##STORE_MODE(out_row0 + c + 3 * dst_stride,                                              \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v3_lo, v3_hi, bias_row0, bias_row_bytes, 3, c));\
    }

#define W8A8_COL_STEP_2G_FP16(SFX, STORE_MODE)                                                                     \
    (void) bias_row0;                                                                                              \
    (void) bias_row_bytes;                                                                                         \
    if (r + 3 < n_rows) {                                                                                          \
        W8A8_COL_FULL_QUAD_2G_FP16(SFX, STORE_MODE)                                                                \
    } else {                                                                                                       \
        for (size_t c = 0; c < limit_c_aligned; c += 64) {                                                         \
            HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                    \
            HVX_Vector v0_hi, v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();                    \
            w8a8_sm_eval_tile_quad_2g_none(tile_base0, tile_base1, dw_base, c, da0, da1, NULL, 0, n_rows, r, false,  \
                                         &v0_lo, &v1_lo, &v2_lo, &v3_lo);                                          \
            w8a8_sm_eval_tile_quad_2g_none(tile_base0, tile_base1, dw_base, c + 32, da0, da1, NULL, 0, n_rows, r,    \
                                         false, &v0_hi, &v1_hi, &v2_hi, &v3_hi);                                   \
            hvx_vmemu(out_row0 + c + 0 * dst_stride) =                                                             \
                HMX_INT_PACK_SF_FP16_ROW_##SFX(v0_lo, v0_hi, bias_row0, bias_row_bytes, 0, c);                        \
            if (r + 1 < n_rows) {                                                                                  \
                hvx_vmemu(out_row0 + c + 1 * dst_stride) =                                                         \
                    HMX_INT_PACK_SF_FP16_ROW_##SFX(v1_lo, v1_hi, bias_row0, bias_row_bytes, 1, c);                    \
            }                                                                                                      \
            if (r + 2 < n_rows) {                                                                                  \
                hvx_vmemu(out_row0 + c + 2 * dst_stride) =                                                         \
                    HMX_INT_PACK_SF_FP16_ROW_##SFX(v2_lo, v2_hi, bias_row0, bias_row_bytes, 2, c);                    \
            }                                                                                                      \
            if (r + 3 < n_rows) {                                                                                  \
                hvx_vmemu(out_row0 + c + 3 * dst_stride) =                                                         \
                    HMX_INT_PACK_SF_FP16_ROW_##SFX(v3_lo, v3_hi, bias_row0, bias_row_bytes, 3, c);                    \
            }                                                                                                      \
        }                                                                                                          \
    }                                                                                                              \
    if (limit_c_aligned < limit_c) {                                                                               \
        const size_t c           = limit_c_aligned;                                                                \
        const size_t valid_c     = limit_c - c;                                                                    \
        const size_t valid_bytes = valid_c * sizeof(__fp16);                                                       \
        HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                        \
        HVX_Vector v0_hi = Q6_V_vzero(), v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();         \
        w8a8_sm_eval_tile_quad_2g_none(tile_base0, tile_base1, dw_base, c, da0, da1, NULL, 0, n_rows, r, false,      \
                                     &v0_lo, &v1_lo, &v2_lo, &v3_lo);                                              \
        if (valid_c > 32) {                                                                                        \
            w8a8_sm_eval_tile_quad_2g_none(tile_base0, tile_base1, dw_base, c + 32, da0, da1, NULL, 0, n_rows, r,    \
                                         false, &v0_hi, &v1_hi, &v2_hi, &v3_hi);                                   \
        }                                                                                                          \
        hvx_vec_store_u(out_row0 + c + 0 * dst_stride, valid_bytes,                                                \
                        HMX_INT_PACK_SF_FP16_TAIL_##SFX(v0_lo, v0_hi, bias_row0, bias_row_bytes, 0, c, valid_c));     \
        if (r + 1 < n_rows) {                                                                                      \
            hvx_vec_store_u(out_row0 + c + 1 * dst_stride, valid_bytes,                                            \
                            HMX_INT_PACK_SF_FP16_TAIL_##SFX(v1_lo, v1_hi, bias_row0, bias_row_bytes, 1, c, valid_c)); \
        }                                                                                                          \
        if (r + 2 < n_rows) {                                                                                      \
            hvx_vec_store_u(out_row0 + c + 2 * dst_stride, valid_bytes,                                            \
                            HMX_INT_PACK_SF_FP16_TAIL_##SFX(v2_lo, v2_hi, bias_row0, bias_row_bytes, 2, c, valid_c)); \
        }                                                                                                          \
        if (r + 3 < n_rows) {                                                                                      \
            hvx_vec_store_u(out_row0 + c + 3 * dst_stride, valid_bytes,                                            \
                            HMX_INT_PACK_SF_FP16_TAIL_##SFX(v3_lo, v3_hi, bias_row0, bias_row_bytes, 3, c, valid_c)); \
        }                                                                                                          \
    }

#define W8A8_COL_FULL_QUAD_NG_FP16(SFX, STORE_MODE)                                                                    \
    for (size_t c = 0; c < limit_c_aligned; c += 64) {                                                                 \
        HVX_Vector v0_lo, v1_lo, v2_lo, v3_lo;                                                                         \
        HVX_Vector v0_hi, v1_hi, v2_hi, v3_hi;                                                                         \
        w8a8_sm_eval_tile_quad_ng_qf(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,                \
                                     NULL, c, 0, n_rows, r, true, &v0_lo, &v1_lo, &v2_lo, &v3_lo);                     \
        w8a8_sm_eval_tile_quad_ng_qf(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,                \
                                     NULL, c + 32, 0, n_rows, r, true, &v0_hi, &v1_hi, &v2_hi, &v3_hi);                \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 0 * dst_stride,                                              \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v0_lo, v0_hi, bias_row_base, bias_row_bytes, 0, c));\
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 1 * dst_stride,                                              \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v1_lo, v1_hi, bias_row_base, bias_row_bytes, 1, c));\
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 2 * dst_stride,                                              \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v2_lo, v2_hi, bias_row_base, bias_row_bytes, 2, c));\
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 3 * dst_stride,                                              \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v3_lo, v3_hi, bias_row_base, bias_row_bytes, 3, c));\
    }

#define W8A8_COL_STEP_NG_FP16(SFX, STORE_MODE)                                                                         \
    (void) bias_row_base;                                                                                              \
    (void) bias_row_bytes;                                                                                             \
    if (r + 3 < n_rows) {                                                                                              \
        W8A8_COL_FULL_QUAD_NG_FP16(SFX, STORE_MODE)                                                                    \
    } else {                                                                                                           \
        for (size_t c = 0; c < limit_c_aligned; c += 64) {                                                             \
            HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                        \
            HVX_Vector v0_hi, v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();                        \
            w8a8_sm_eval_tile_quad_ng_none(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,            \
                                         NULL, c, 0, n_rows, r, false, &v0_lo, &v1_lo, &v2_lo, &v3_lo);                \
            w8a8_sm_eval_tile_quad_ng_none(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,            \
                                         NULL, c + 32, 0, n_rows, r, false, &v0_hi, &v1_hi, &v2_hi, &v3_hi);           \
            hvx_vmemu(out_row_base + c + 0 * dst_stride) =                                                             \
                HMX_INT_PACK_SF_FP16_ROW_##SFX(v0_lo, v0_hi, bias_row_base, bias_row_bytes, 0, c);                        \
            if (r + 1 < n_rows) {                                                                                      \
                hvx_vmemu(out_row_base + c + 1 * dst_stride) =                                                         \
                    HMX_INT_PACK_SF_FP16_ROW_##SFX(v1_lo, v1_hi, bias_row_base, bias_row_bytes, 1, c);                    \
            }                                                                                                          \
            if (r + 2 < n_rows) {                                                                                      \
                hvx_vmemu(out_row_base + c + 2 * dst_stride) =                                                         \
                    HMX_INT_PACK_SF_FP16_ROW_##SFX(v2_lo, v2_hi, bias_row_base, bias_row_bytes, 2, c);                    \
            }                                                                                                          \
            if (r + 3 < n_rows) {                                                                                      \
                hvx_vmemu(out_row_base + c + 3 * dst_stride) =                                                         \
                    HMX_INT_PACK_SF_FP16_ROW_##SFX(v3_lo, v3_hi, bias_row_base, bias_row_bytes, 3, c);                    \
            }                                                                                                          \
        }                                                                                                              \
    }                                                                                                                  \
    if (limit_c_aligned < limit_c) {                                                                                   \
        const size_t c           = limit_c_aligned;                                                                    \
        const size_t valid_c     = limit_c - c;                                                                        \
        const size_t valid_bytes = valid_c * sizeof(__fp16);                                                           \
        HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                            \
        HVX_Vector v0_hi = Q6_V_vzero(), v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();             \
        w8a8_sm_eval_tile_quad_ng_none(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,                \
                                     NULL, c, 0, n_rows, r, false, &v0_lo, &v1_lo, &v2_lo, &v3_lo);                    \
        if (valid_c > 32) {                                                                                            \
            w8a8_sm_eval_tile_quad_ng_none(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,            \
                                         NULL, c + 32, 0, n_rows, r, false, &v0_hi, &v1_hi, &v2_hi, &v3_hi);           \
        }                                                                                                              \
        hvx_vec_store_u(out_row_base + c + 0 * dst_stride, valid_bytes,                                                \
                        HMX_INT_PACK_SF_FP16_TAIL_##SFX(v0_lo, v0_hi, bias_row_base, bias_row_bytes, 0, c, valid_c));     \
        if (r + 1 < n_rows) {                                                                                          \
            hvx_vec_store_u(out_row_base + c + 1 * dst_stride, valid_bytes,                                            \
                            HMX_INT_PACK_SF_FP16_TAIL_##SFX(v1_lo, v1_hi, bias_row_base, bias_row_bytes, 1, c, valid_c)); \
        }                                                                                                              \
        if (r + 2 < n_rows) {                                                                                          \
            hvx_vec_store_u(out_row_base + c + 2 * dst_stride, valid_bytes,                                            \
                            HMX_INT_PACK_SF_FP16_TAIL_##SFX(v2_lo, v2_hi, bias_row_base, bias_row_bytes, 2, c, valid_c)); \
        }                                                                                                              \
        if (r + 3 < n_rows) {                                                                                          \
            hvx_vec_store_u(out_row_base + c + 3 * dst_stride, valid_bytes,                                            \
                            HMX_INT_PACK_SF_FP16_TAIL_##SFX(v3_lo, v3_hi, bias_row_base, bias_row_bytes, 3, c, valid_c)); \
        }                                                                                                              \
    }

#define W8A8_COL_FULL_QUAD_CHUNKED_FP16(SFX, STORE_MODE)                                                               \
    for (size_t c = 0; c < limit_c_aligned; c += 64) {                                                                 \
        HVX_Vector v0_lo, v1_lo, v2_lo, v3_lo;                                                                         \
        HVX_Vector v0_hi, v1_hi, v2_hi, v3_hi;                                                                         \
        w8a8_sm_eval_tile_quad_chunked_qf(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,               \
                                          n_groups, lane, da_ptr, sign_80, NULL, c, 0, n_rows, r, true,                \
                                          &v0_lo, &v1_lo, &v2_lo, &v3_lo);                                             \
        w8a8_sm_eval_tile_quad_chunked_qf(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,               \
                                          n_groups, lane, da_ptr, sign_80, NULL, c + 32, 0, n_rows, r, true,           \
                                          &v0_hi, &v1_hi, &v2_hi, &v3_hi);                                             \
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 0 * dst_stride,                                              \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v0_lo, v0_hi, bias_row_base, bias_row_bytes, 0, c));\
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 1 * dst_stride,                                              \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v1_lo, v1_hi, bias_row_base, bias_row_bytes, 1, c));\
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 2 * dst_stride,                                              \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v2_lo, v2_hi, bias_row_base, bias_row_bytes, 2, c));\
        HMX_INT_STORE_VEC_##STORE_MODE(out_row_base + c + 3 * dst_stride,                                              \
                                       HMX_INT_PACK_FP16_ROW_##SFX(v3_lo, v3_hi, bias_row_base, bias_row_bytes, 3, c));\
    }

#define W8A8_COL_STEP_CHUNKED_FP16(SFX, STORE_MODE)                                                                    \
    (void) bias_row_base;                                                                                              \
    (void) bias_row_bytes;                                                                                             \
    if (r + 3 < n_rows) {                                                                                              \
        W8A8_COL_FULL_QUAD_CHUNKED_FP16(SFX, STORE_MODE)                                                               \
    } else {                                                                                                           \
        for (size_t c = 0; c < limit_c_aligned; c += 64) {                                                             \
            HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                        \
            HVX_Vector v0_hi, v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();                        \
            w8a8_sm_eval_tile_quad_chunked_none(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,           \
                                              n_groups, lane, da_ptr, sign_80, NULL, c, 0, n_rows, r, false,           \
                                              &v0_lo, &v1_lo, &v2_lo, &v3_lo);                                         \
            w8a8_sm_eval_tile_quad_chunked_none(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,           \
                                              n_groups, lane, da_ptr, sign_80, NULL, c + 32, 0, n_rows, r, false,      \
                                              &v0_hi, &v1_hi, &v2_hi, &v3_hi);                                         \
            hvx_vmemu(out_row_base + c + 0 * dst_stride) =                                                             \
                HMX_INT_PACK_SF_FP16_ROW_##SFX(v0_lo, v0_hi, bias_row_base, bias_row_bytes, 0, c);                        \
            if (r + 1 < n_rows) {                                                                                      \
                hvx_vmemu(out_row_base + c + 1 * dst_stride) =                                                         \
                    HMX_INT_PACK_SF_FP16_ROW_##SFX(v1_lo, v1_hi, bias_row_base, bias_row_bytes, 1, c);                    \
            }                                                                                                          \
            if (r + 2 < n_rows) {                                                                                      \
                hvx_vmemu(out_row_base + c + 2 * dst_stride) =                                                         \
                    HMX_INT_PACK_SF_FP16_ROW_##SFX(v2_lo, v2_hi, bias_row_base, bias_row_bytes, 2, c);                    \
            }                                                                                                          \
            if (r + 3 < n_rows) {                                                                                      \
                hvx_vmemu(out_row_base + c + 3 * dst_stride) =                                                         \
                    HMX_INT_PACK_SF_FP16_ROW_##SFX(v3_lo, v3_hi, bias_row_base, bias_row_bytes, 3, c);                    \
            }                                                                                                          \
        }                                                                                                              \
    }                                                                                                                  \
    if (limit_c_aligned < limit_c) {                                                                                   \
        const size_t c           = limit_c_aligned;                                                                    \
        const size_t valid_c     = limit_c - c;                                                                        \
        const size_t valid_bytes = valid_c * sizeof(__fp16);                                                           \
        HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                            \
        HVX_Vector v0_hi = Q6_V_vzero(), v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();             \
        w8a8_sm_eval_tile_quad_chunked_none(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,               \
                                          n_groups, lane, da_ptr, sign_80, NULL, c, 0, n_rows, r, false,               \
                                          &v0_lo, &v1_lo, &v2_lo, &v3_lo);                                             \
        if (valid_c > 32) {                                                                                            \
            w8a8_sm_eval_tile_quad_chunked_none(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,           \
                                              n_groups, lane, da_ptr, sign_80, NULL, c + 32, 0, n_rows, r, false,      \
                                              &v0_hi, &v1_hi, &v2_hi, &v3_hi);                                         \
        }                                                                                                              \
        hvx_vec_store_u(out_row_base + c + 0 * dst_stride, valid_bytes,                                                \
                        HMX_INT_PACK_SF_FP16_TAIL_##SFX(v0_lo, v0_hi, bias_row_base, bias_row_bytes, 0, c, valid_c));     \
        if (r + 1 < n_rows) {                                                                                          \
            hvx_vec_store_u(out_row_base + c + 1 * dst_stride, valid_bytes,                                            \
                            HMX_INT_PACK_SF_FP16_TAIL_##SFX(v1_lo, v1_hi, bias_row_base, bias_row_bytes, 1, c, valid_c)); \
        }                                                                                                              \
        if (r + 2 < n_rows) {                                                                                          \
            hvx_vec_store_u(out_row_base + c + 2 * dst_stride, valid_bytes,                                            \
                            HMX_INT_PACK_SF_FP16_TAIL_##SFX(v2_lo, v2_hi, bias_row_base, bias_row_bytes, 2, c, valid_c)); \
        }                                                                                                              \
        if (r + 3 < n_rows) {                                                                                          \
            hvx_vec_store_u(out_row_base + c + 3 * dst_stride, valid_bytes,                                            \
                            HMX_INT_PACK_SF_FP16_TAIL_##SFX(v3_lo, v3_hi, bias_row_base, bias_row_bytes, 3, c, valid_c)); \
        }                                                                                                              \
    }

// Fused 1-group pair eval + FP16 pack: eliminates lo_qf_buf roundtrips and reuses da0..3 splats.
static __attribute__((noinline)) void w8a8_sm_eval_1g_pair_pack_f16(
        const uint8_t * restrict  p_lo,
        const float * restrict    dwp,
        const uint32_t * restrict da0,
        HVX_Vector * restrict     out_f16,
        uint32_t                  n_quads) {
    const uint8_t * restrict p_hi = p_lo + 2 * HTP_MM_HMX_TILE_SIZE;
    const HVX_Vector sign_80      = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_dw_lo      = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dwp + 0u));
    const HVX_Vector v_dw_hi      = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dwp + 32u));

    #pragma clang loop unroll(disable)
    for (uint32_t q = 0u; q < n_quads; ++q) {
        const HVX_VectorPair i_lo = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p_lo, sign_80),
            *(const HVX_Vector *) (p_lo + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair i_hi = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p_hi, sign_80),
            *(const HVX_Vector *) (p_hi + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair lo_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i_lo));
        const HVX_VectorPair lo_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i_lo));
        const HVX_VectorPair hi_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i_hi));
        const HVX_VectorPair hi_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i_hi));

        const HVX_Vector v_da0 = Q6_V_vsplat_R(da0[0]);
        out_f16[0] = hmx_qf32_to_f16_clamped_shuff(
            Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo_01)), v_da0), v_dw_lo),
            Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi_01)), v_da0), v_dw_hi));

        const HVX_Vector v_da1 = Q6_V_vsplat_R(da0[1]);
        out_f16[1] = hmx_qf32_to_f16_clamped_shuff(
            Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(lo_01)), v_da1), v_dw_lo),
            Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(hi_01)), v_da1), v_dw_hi));

        const HVX_Vector v_da2 = Q6_V_vsplat_R(da0[2]);
        out_f16[2] = hmx_qf32_to_f16_clamped_shuff(
            Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(lo_23)), v_da2), v_dw_lo),
            Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(hi_23)), v_da2), v_dw_hi));

        const HVX_Vector v_da3 = Q6_V_vsplat_R(da0[3]);
        out_f16[3] = hmx_qf32_to_f16_clamped_shuff(
            Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(lo_23)), v_da3), v_dw_lo),
            Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(hi_23)), v_da3), v_dw_hi));

        p_lo    += 128u;
        p_hi    += 128u;
        da0     += 4u;
        out_f16 += 4u;
    }
}

static __attribute__((noinline)) void w8a8_sm_eval_2g_tile_qf32(
        const uint8_t * restrict  p0,
        const uint8_t * restrict  p1,
        const float * restrict    dwp,
        const uint32_t * restrict da0,
        const uint32_t * restrict da1,
        HVX_Vector * restrict     out_qf,
        uint32_t                  n_quads) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_dw0   = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dwp + 0u));
    const HVX_Vector v_dw1   = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dwp + 32u));

    #pragma clang loop unroll(disable)
    for (uint32_t q = 0u; q < n_quads; ++q) {
        const HVX_VectorPair i16_0 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p0, sign_80),
            *(const HVX_Vector *) (p0 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair i16_1 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p1, sign_80),
            *(const HVX_Vector *) (p1 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_0));
        const HVX_VectorPair p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_0));
        const HVX_VectorPair p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_1));
        const HVX_VectorPair p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_1));

        out_qf[0] = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_01)), da0[0]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_01)), da1[0]), v_dw1));
        out_qf[1] = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_01)), da0[1]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_01)), da1[1]), v_dw1));
        out_qf[2] = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_23)), da0[2]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_23)), da1[2]), v_dw1));
        out_qf[3] = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_23)), da0[3]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_23)), da1[3]), v_dw1));

        p0     += 128u;
        p1     += 128u;
        da0    += 4u;
        da1    += 4u;
        out_qf += 4u;
    }
}

static __attribute__((noinline)) void w8a8_sm_eval_2g_tile_pack_f16(
        const uint8_t * restrict    p0,
        const uint8_t * restrict    p1,
        const float * restrict      dwp,
        const uint32_t * restrict   da0,
        const uint32_t * restrict   da1,
        const HVX_Vector * restrict lo_qf,
        HVX_Vector * restrict       out_f16,
        size_t                      out_vec_stride,
        uint32_t                    n_quads) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_dw0   = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dwp + 0u));
    const HVX_Vector v_dw1   = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dwp + 32u));

    #pragma clang loop unroll(disable)
    for (uint32_t q = 0u; q < n_quads; ++q) {
        const HVX_VectorPair i16_0 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p0, sign_80),
            *(const HVX_Vector *) (p0 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair i16_1 = Q6_W_vshuff_VVR(
            Q6_V_vxor_VV(*(const HVX_Vector *) p1, sign_80),
            *(const HVX_Vector *) (p1 + HTP_MM_HMX_TILE_SIZE), -1);
        const HVX_VectorPair p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_0));
        const HVX_VectorPair p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_0));
        const HVX_VectorPair p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16_1));
        const HVX_VectorPair p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16_1));

        const HVX_Vector hi0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_01)), da0[0]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_01)), da1[0]), v_dw1));
        const HVX_Vector hi1 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_01)), da0[1]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_01)), da1[1]), v_dw1));
        const HVX_Vector hi2 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_23)), da0[2]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_23)), da1[2]), v_dw1));
        const HVX_Vector hi3 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_23)), da0[3]), v_dw0),
            Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_23)), da1[3]), v_dw1));

        out_f16[0u * out_vec_stride] = hmx_qf32_to_f16_clamped_shuff(lo_qf[0], hi0);
        out_f16[1u * out_vec_stride] = hmx_qf32_to_f16_clamped_shuff(lo_qf[1], hi1);
        out_f16[2u * out_vec_stride] = hmx_qf32_to_f16_clamped_shuff(lo_qf[2], hi2);
        out_f16[3u * out_vec_stride] = hmx_qf32_to_f16_clamped_shuff(lo_qf[3], hi3);

        p0      += 128u;
        p1      += 128u;
        da0     += 4u;
        da1     += 4u;
        lo_qf   += 4u;
        out_f16 += 4u * out_vec_stride;
    }
}

// Blocked 3-group (K = 4097..6144) FP32 helper: hoist v_dw0..2 across n_quads and avoid dynamic g loop.
#define DEFINE_W8A8_EVAL_3G_FP32(SFX, FIN_ROW, STORE_MODE)                                                          \
static __attribute__((noinline)) void w8a8_sm_eval_3g_tile_f32_##SFX##_##STORE_MODE(                                \
        const uint8_t * restrict  p0,                                                                               \
        size_t                    group_stride,                                                                     \
        const float * restrict    dwp,                                                                              \
        const uint32_t * restrict da0,                                                                              \
        const uint32_t * restrict da1,                                                                              \
        const uint32_t * restrict da2,                                                                              \
        const uint8_t * restrict  bias_row,                                                                         \
        size_t                    bias_row_bytes,                                                                   \
        size_t                    c,                                                                                \
        float * restrict          out_f32,                                                                          \
        size_t                    dst_stride,                                                                       \
        uint32_t                  n_quads) {                                                                        \
    (void) bias_row; (void) bias_row_bytes; (void) c;                                                               \
    const uint8_t * restrict p1 = p0 + group_stride;                                                                \
    const uint8_t * restrict p2 = p1 + group_stride;                                                                \
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);                                                                \
    const HVX_Vector v_dw0   = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dwp + 0u));                               \
    const HVX_Vector v_dw1   = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dwp + 32u));                              \
    const HVX_Vector v_dw2   = hvx_vec_f32_to_qf32(*(const HVX_Vector *) (dwp + 64u));                              \
    _Pragma("clang loop unroll(disable)")                                                                           \
    for (uint32_t q = 0u; q < n_quads; ++q) {                                                                       \
        const HVX_VectorPair i0 = Q6_W_vshuff_VVR(                                                                  \
            Q6_V_vxor_VV(*(const HVX_Vector *) p0, sign_80),                                                        \
            *(const HVX_Vector *) (p0 + HTP_MM_HMX_TILE_SIZE), -1);                                                 \
        const HVX_VectorPair p0_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i0));                                               \
        const HVX_VectorPair p0_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i0));                                               \
        HVX_Vector a0 = Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_01)), da0[0]), v_dw0); \
        HVX_Vector a1 = Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_01)), da0[1]), v_dw0); \
        HVX_Vector a2 = Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_23)), da0[2]), v_dw0); \
        HVX_Vector a3 = Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_23)), da0[3]), v_dw0); \
        const HVX_VectorPair i1 = Q6_W_vshuff_VVR(                                                                  \
            Q6_V_vxor_VV(*(const HVX_Vector *) p1, sign_80),                                                        \
            *(const HVX_Vector *) (p1 + HTP_MM_HMX_TILE_SIZE), -1);                                                 \
        const HVX_VectorPair p1_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i1));                                               \
        const HVX_VectorPair p1_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i1));                                               \
        a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_01)), da1[0]), v_dw1)); \
        a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_01)), da1[1]), v_dw1)); \
        a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_23)), da1[2]), v_dw1)); \
        a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_23)), da1[3]), v_dw1)); \
        const HVX_VectorPair i2 = Q6_W_vshuff_VVR(                                                                  \
            Q6_V_vxor_VV(*(const HVX_Vector *) p2, sign_80),                                                        \
            *(const HVX_Vector *) (p2 + HTP_MM_HMX_TILE_SIZE), -1);                                                 \
        const HVX_VectorPair p2_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i2));                                               \
        const HVX_VectorPair p2_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i2));                                               \
        a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p2_01)), da2[0]), v_dw2)); \
        a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p2_01)), da2[1]), v_dw2)); \
        a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_lo_W(p2_23)), da2[2]), v_dw2)); \
        a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(Q6_V_hi_W(p2_23)), da2[3]), v_dw2)); \
        HMX_INT_STORE_VEC_##STORE_MODE(out_f32 + 0u * dst_stride, FIN_ROW(a0, 0, bias_row, bias_row_bytes, c));     \
        HMX_INT_STORE_VEC_##STORE_MODE(out_f32 + 1u * dst_stride, FIN_ROW(a1, 1, bias_row, bias_row_bytes, c));     \
        HMX_INT_STORE_VEC_##STORE_MODE(out_f32 + 2u * dst_stride, FIN_ROW(a2, 2, bias_row, bias_row_bytes, c));     \
        HMX_INT_STORE_VEC_##STORE_MODE(out_f32 + 3u * dst_stride, FIN_ROW(a3, 3, bias_row, bias_row_bytes, c));     \
        p0 += 128u; p1 += 128u; p2 += 128u;                                                                         \
        da0 += 4u; da1 += 4u; da2 += 4u;                                                                            \
        out_f32 += 4u * dst_stride;                                                                                 \
        bias_row = HMX_INT_BIAS_ROW_##SFX(bias_row, 4u * bias_row_bytes);                                           \
    }                                                                                                               \
}

DEFINE_W8A8_EVAL_3G_FP32(none, HMX_INT_FIN_ROW_NONE, nt)
DEFINE_W8A8_EVAL_3G_FP32(none, HMX_INT_FIN_ROW_NONE, u)
DEFINE_W8A8_EVAL_3G_FP32(f16,  HMX_INT_FIN_ROW_F16,  nt)
DEFINE_W8A8_EVAL_3G_FP32(f16,  HMX_INT_FIN_ROW_F16,  u)
DEFINE_W8A8_EVAL_3G_FP32(f32,  HMX_INT_FIN_ROW_F32,  nt)
DEFINE_W8A8_EVAL_3G_FP32(f32,  HMX_INT_FIN_ROW_F32,  u)
#undef DEFINE_W8A8_EVAL_3G_FP32

#define DEFINE_W8A8_COL_CHUNK_3G_FP32(SFX, STORE_MODE)                                                              \
static __attribute__((noinline)) void transfer_output_chunk_w8a8_sm_to_fp32_col_chunk_3g_##SFX##_##STORE_MODE(      \
        void * restrict dst_ptr,                                                                                    \
        const void * restrict bias,                                                                                 \
        const void * restrict vtcm_src_void,                                                                        \
        const float * restrict vtcm_act_scales,                                                                     \
        const float * restrict vtcm_weight_scales,                                                                  \
        uint32_t start_row,                                                                                         \
        uint32_t n_rows,                                                                                            \
        uint32_t mc_pad,                                                                                            \
        uint32_t c_first,                                                                                           \
        uint32_t c_len,                                                                                             \
        uint32_t total_n_cols,                                                                                      \
        uint32_t n_groups,                                                                                          \
        uint32_t dst_stride,                                                                                        \
        uint32_t bias_stride,                                                                                       \
        uint32_t dst_cols,                                                                                          \
        size_t bias_elem_size) {                                                                                    \
    (void) n_groups;                                                                                                \
    float * restrict dst              = (float *) dst_ptr;                                                          \
    const uint8_t * restrict vtcm_src = (const uint8_t *) vtcm_src_void;                                            \
    const size_t total_col_tiles      = hmx_ceil_div(total_n_cols, 32);                                             \
    const size_t n_row_tiles_64       = mc_pad / 64;                                                                \
    const size_t row_tile_stride      = total_col_tiles * 2 * HTP_MM_HMX_TILE_SIZE;                                 \
    const size_t group_stride         = n_row_tiles_64 * row_tile_stride;                                           \
    const size_t c0_first             = c_first / 32;                                                               \
    const HVX_Vector sign_80          = Q6_Vb_vsplat_R(0x80);                                                       \
    const size_t limit_c              = hex_smin(c_len, dst_cols);                                                  \
    const size_t limit_c_aligned      = limit_c & ~31u;                                                             \
    const size_t bias_row_bytes       = (size_t) bias_stride * bias_elem_size;                                      \
    const float * dw_base             = vtcm_weight_scales + c0_first * 96u;                                        \
    uint32_t da_buf[3][32] __attribute__((aligned(128)));                                                           \
    for (size_t r_base = 0; r_base < n_rows; ) {                                                                    \
        const size_t r_idx_base = start_row + r_base;                                                               \
        const size_t r_blk      = r_idx_base >> 5;                                                                  \
        const size_t r0         = r_idx_base >> 6;                                                                  \
        const size_t r_step     = hex_smin((size_t) n_rows - r_base, (size_t) (32u - (r_idx_base & 31u)));          \
        const size_t r_end      = r_base + r_step;                                                                  \
        uint32_t (*da_ptr)[32]  = stage_act_scales_to_l1d(da_buf, vtcm_act_scales + (r_blk << 5), mc_pad, 3);       \
        const size_t r_full_end = r_base + (r_step & ~3u);                                                          \
        if (limit_c_aligned > 0u && r_full_end > r_base) {                                                          \
            const uint32_t n_quads    = (uint32_t) ((r_full_end - r_base) >> 2);                                    \
            const size_t   rg         = (r_idx_base & 63u) >> 2;                                                    \
            const size_t   lane       = r_idx_base & 31u;                                                           \
            const uint32_t * da0      = &da_ptr[0][lane];                                                           \
            const uint32_t * da1      = &da_ptr[1][lane];                                                           \
            const uint32_t * da2      = &da_ptr[2][lane];                                                           \
            const uint8_t * tile_base = vtcm_src + r0 * row_tile_stride + c0_first * 2 * HTP_MM_HMX_TILE_SIZE + rg * 128u; \
            float *         out_blk   = dst + r_base * dst_stride;                                                  \
            const uint8_t * bias_blk  = HMX_INT_BIAS_ROW_##SFX(bias, r_base * bias_row_bytes);                      \
            for (size_t c = 0; c < limit_c_aligned; c += 32) {                                                      \
                const size_t c0 = c >> 5;                                                                           \
                w8a8_sm_eval_3g_tile_f32_##SFX##_##STORE_MODE(                                                      \
                        tile_base + c0 * 2 * HTP_MM_HMX_TILE_SIZE, group_stride, dw_base + c0 * 96u,                \
                        da0, da1, da2, bias_blk, bias_row_bytes, c, out_blk + c, dst_stride, n_quads);              \
            }                                                                                                       \
        }                                                                                                           \
        if (r_full_end < r_end && limit_c_aligned > 0u) {                                                           \
            const size_t     r             = r_full_end;                                                            \
            const size_t     r_idx0        = start_row + r;                                                         \
            const size_t     rg            = (r_idx0 & 63u) >> 2;                                                   \
            const size_t     lane          = r_idx0 & 31u;                                                          \
            const uint8_t *  tile_base     = vtcm_src + r0 * row_tile_stride + c0_first * 2 * HTP_MM_HMX_TILE_SIZE + rg * 128u; \
            const uint32_t * da_quad_base  = &da_ptr[0][lane];                                                      \
            float *          out_row_base  = dst + r * dst_stride;                                                  \
            const uint8_t *  bias_row_base = HMX_INT_BIAS_ROW_##SFX(bias, r * bias_row_bytes);                      \
            (void) bias_row_base;                                                                                   \
            for (size_t c = 0; c < limit_c_aligned; c += 32) {                                                      \
                HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                             \
                w8a8_sm_eval_tile_quad_ng_##SFX(tile_base, dw_base, group_stride, 3, da_quad_base, sign_80,         \
                                                bias_row_base, c, bias_row_bytes, n_rows, r, false, &v0, &v1, &v2, &v3); \
                hvx_vmemu(out_row_base + c + 0 * dst_stride) = v0;                                                  \
                if (r + 1 < n_rows) hvx_vmemu(out_row_base + c + 1 * dst_stride) = v1;                              \
                if (r + 2 < n_rows) hvx_vmemu(out_row_base + c + 2 * dst_stride) = v2;                              \
            }                                                                                                       \
        }                                                                                                           \
        if (limit_c_aligned < limit_c) {                                                                            \
            const size_t c           = limit_c_aligned;                                                             \
            const size_t valid_bytes = (limit_c - c) * sizeof(float);                                               \
            for (size_t r = r_base; r < r_end; r += 4) {                                                            \
                const size_t     r_idx0        = start_row + r;                                                     \
                const size_t     rg            = (r_idx0 & 63u) >> 2;                                               \
                const size_t     lane          = r_idx0 & 31u;                                                      \
                const uint8_t *  tile_base     = vtcm_src + r0 * row_tile_stride + c0_first * 2 * HTP_MM_HMX_TILE_SIZE + rg * 128u; \
                const uint32_t * da_quad_base  = &da_ptr[0][lane];                                                  \
                float *          out_row_base  = dst + r * dst_stride;                                              \
                const uint8_t *  bias_row_base = HMX_INT_BIAS_ROW_##SFX(bias, r * bias_row_bytes);                  \
                (void) bias_row_base;                                                                               \
                HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                             \
                w8a8_sm_eval_tile_quad_ng_##SFX(tile_base, dw_base, group_stride, 3, da_quad_base, sign_80,         \
                                                bias_row_base, c, bias_row_bytes, n_rows, r, false, &v0, &v1, &v2, &v3); \
                hvx_vec_store_u(out_row_base + c + 0 * dst_stride, valid_bytes, v0);                                \
                if (r + 1 < n_rows) hvx_vec_store_u(out_row_base + c + 1 * dst_stride, valid_bytes, v1);            \
                if (r + 2 < n_rows) hvx_vec_store_u(out_row_base + c + 2 * dst_stride, valid_bytes, v2);            \
                if (r + 3 < n_rows) hvx_vec_store_u(out_row_base + c + 3 * dst_stride, valid_bytes, v3);            \
            }                                                                                                       \
        }                                                                                                           \
        r_base = r_end;                                                                                             \
    }                                                                                                               \
}

DEFINE_W8A8_COL_CHUNK_3G_FP32(none, nt)
DEFINE_W8A8_COL_CHUNK_3G_FP32(none, u)
DEFINE_W8A8_COL_CHUNK_3G_FP32(f16,  nt)
DEFINE_W8A8_COL_CHUNK_3G_FP32(f16,  u)
DEFINE_W8A8_COL_CHUNK_3G_FP32(f32,  nt)
DEFINE_W8A8_COL_CHUNK_3G_FP32(f32,  u)
#undef DEFINE_W8A8_COL_CHUNK_3G_FP32

#define DEFINE_W8A8_COL_CHUNK_MODE(DST_SFX, DST_T, ALIGN_MASK, STEP_1G, STEP_2G, STEP_NG, STEP_CHUNKED, SFX, STORE_MODE)       \
static __attribute__((noinline)) void transfer_output_chunk_w8a8_sm_to_##DST_SFX##_col_chunk_1g_##SFX##_##STORE_MODE(          \
        void * restrict dst_ptr,                                                                                               \
        const void * restrict bias,                                                                                            \
        const void * restrict vtcm_src_void,                                                                                   \
        const float * restrict vtcm_act_scales,                                                                                \
        const float * restrict vtcm_weight_scales,                                                                             \
        uint32_t start_row,                                                                                                    \
        uint32_t n_rows,                                                                                                       \
        uint32_t mc_pad,                                                                                                       \
        uint32_t c_first,                                                                                                      \
        uint32_t c_len,                                                                                                        \
        uint32_t total_n_cols,                                                                                                 \
        uint32_t n_groups,                                                                                                     \
        uint32_t dst_stride,                                                                                                   \
        uint32_t bias_stride,                                                                                                  \
        uint32_t dst_cols,                                                                                                     \
        size_t bias_elem_size) {                                                                                               \
    (void) mc_pad;                                                                                                             \
    (void) n_groups;                                                                                                           \
    DST_T * restrict dst              = (DST_T *) dst_ptr;                                                                     \
    const uint8_t * restrict vtcm_src = (const uint8_t *) vtcm_src_void;                                                       \
    const size_t total_col_tiles      = hmx_ceil_div(total_n_cols, 32);                                                        \
    const size_t row_tile_stride      = total_col_tiles * 2 * HTP_MM_HMX_TILE_SIZE;                                            \
    const size_t c0_first             = c_first / 32;                                                                          \
    const size_t limit_c              = hex_smin(c_len, dst_cols);                                                             \
    const size_t limit_c_aligned      = (limit_c & (ALIGN_MASK));                                                              \
    const size_t bias_row_bytes       = (size_t) bias_stride * bias_elem_size;                                                 \
    uint32_t da_buf[1][32] __attribute__((aligned(128)));                                                                      \
    for (size_t r_base = 0; r_base < n_rows; ) {                                                                               \
        const size_t r_idx_base = start_row + r_base;                                                                          \
        const size_t r_blk      = r_idx_base >> 5;                                                                             \
        const size_t r0         = r_idx_base >> 6;                                                                             \
        const size_t r_step     = hex_smin((size_t) n_rows - r_base, (size_t) (32u - (r_idx_base & 31u)));                     \
        const size_t r_end      = r_base + r_step;                                                                             \
        uint32_t (*da_ptr)[32]  = stage_act_scales_to_l1d(da_buf, vtcm_act_scales + (r_blk << 5), 0, 1);                       \
        for (size_t r = r_base; r < r_end; r += 4) {                                                                           \
            const size_t     r_idx0    = start_row + r;                                                                        \
            const size_t     rg        = (r_idx0 & 63u) >> 2;                                                                  \
            const size_t     lane      = r_idx0 & 31u;                                                                         \
            const uint32_t * da        = &da_ptr[0][lane];                                                                     \
            const uint8_t *  tile_base = vtcm_src + r0 * row_tile_stride + c0_first * 2 * HTP_MM_HMX_TILE_SIZE + rg * 128;     \
            const float *    dw_base   = vtcm_weight_scales + c0_first * 32;                                                   \
            DST_T *          out_row0  = dst + r * dst_stride;                                                                 \
            const uint8_t *  bias_row0 = HMX_INT_BIAS_ROW_##SFX(bias, r * bias_row_bytes);                                     \
            STEP_1G(SFX, STORE_MODE)                                                                                           \
        }                                                                                                                      \
        r_base = r_end;                                                                                                        \
    }                                                                                                                          \
}                                                                                                                              \
static __attribute__((noinline)) void transfer_output_chunk_w8a8_sm_to_##DST_SFX##_col_chunk_2g_##SFX##_##STORE_MODE(          \
        void * restrict dst_ptr,                                                                                               \
        const void * restrict bias,                                                                                            \
        const void * restrict vtcm_src_void,                                                                                   \
        const float * restrict vtcm_act_scales,                                                                                \
        const float * restrict vtcm_weight_scales,                                                                             \
        uint32_t start_row,                                                                                                    \
        uint32_t n_rows,                                                                                                       \
        uint32_t mc_pad,                                                                                                       \
        uint32_t c_first,                                                                                                      \
        uint32_t c_len,                                                                                                        \
        uint32_t total_n_cols,                                                                                                 \
        uint32_t n_groups,                                                                                                     \
        uint32_t dst_stride,                                                                                                   \
        uint32_t bias_stride,                                                                                                  \
        uint32_t dst_cols,                                                                                                     \
        size_t bias_elem_size) {                                                                                               \
    (void) n_groups;                                                                                                           \
    DST_T * restrict dst              = (DST_T *) dst_ptr;                                                                     \
    const uint8_t * restrict vtcm_src = (const uint8_t *) vtcm_src_void;                                                       \
    const size_t total_col_tiles      = hmx_ceil_div(total_n_cols, 32);                                                        \
    const size_t n_row_tiles_64       = mc_pad / 64;                                                                           \
    const size_t group_stride         = n_row_tiles_64 * total_col_tiles * 2 * HTP_MM_HMX_TILE_SIZE;                           \
    const size_t row_tile_stride      = total_col_tiles * 2 * HTP_MM_HMX_TILE_SIZE;                                            \
    const size_t c0_first             = c_first / 32;                                                                          \
    const size_t limit_c              = hex_smin(c_len, dst_cols);                                                             \
    const size_t limit_c_aligned      = (limit_c & (ALIGN_MASK));                                                              \
    const size_t bias_row_bytes       = (size_t) bias_stride * bias_elem_size;                                                 \
    uint32_t da_buf[2][32] __attribute__((aligned(128)));                                                                      \
    for (size_t r_base = 0; r_base < n_rows; ) {                                                                               \
        const size_t r_idx_base = start_row + r_base;                                                                          \
        const size_t r_blk      = r_idx_base >> 5;                                                                             \
        const size_t r0         = r_idx_base >> 6;                                                                             \
        const size_t r_step     = hex_smin((size_t) n_rows - r_base, (size_t) (32u - (r_idx_base & 31u)));                     \
        const size_t r_end      = r_base + r_step;                                                                             \
        uint32_t (*da_ptr)[32]  = stage_act_scales_to_l1d(da_buf, vtcm_act_scales + (r_blk << 5), mc_pad, 2);                  \
        for (size_t r = r_base; r < r_end; r += 4) {                                                                           \
            const size_t     r_idx0     = start_row + r;                                                                       \
            const size_t     rg         = (r_idx0 & 63u) >> 2;                                                                 \
            const size_t     lane       = r_idx0 & 31u;                                                                        \
            const uint32_t * da0        = &da_ptr[0][lane];                                                                    \
            const uint32_t * da1        = &da_ptr[1][lane];                                                                    \
            const uint8_t *  tile_base0 = vtcm_src + r0 * row_tile_stride + c0_first * 2 * HTP_MM_HMX_TILE_SIZE + rg * 128;    \
            const uint8_t *  tile_base1 = tile_base0 + group_stride;                                                           \
            const float *    dw_base    = vtcm_weight_scales + c0_first * 64;                                                  \
            DST_T *          out_row0   = dst + r * dst_stride;                                                                \
            const uint8_t *  bias_row0  = HMX_INT_BIAS_ROW_##SFX(bias, r * bias_row_bytes);                                    \
            STEP_2G(SFX, STORE_MODE)                                                                                           \
        }                                                                                                                      \
        r_base = r_end;                                                                                                        \
    }                                                                                                                          \
}                                                                                                                              \
static __attribute__((noinline)) void transfer_output_chunk_w8a8_sm_to_##DST_SFX##_col_chunk_ng_##SFX##_##STORE_MODE(          \
        void * restrict dst_ptr,                                                                                               \
        const void * restrict bias,                                                                                            \
        const void * restrict vtcm_src_void,                                                                                   \
        const float * restrict vtcm_act_scales,                                                                                \
        const float * restrict vtcm_weight_scales,                                                                             \
        uint32_t start_row,                                                                                                    \
        uint32_t n_rows,                                                                                                       \
        uint32_t mc_pad,                                                                                                       \
        uint32_t c_first,                                                                                                      \
        uint32_t c_len,                                                                                                        \
        uint32_t total_n_cols,                                                                                                 \
        uint32_t n_groups,                                                                                                     \
        uint32_t dst_stride,                                                                                                   \
        uint32_t bias_stride,                                                                                                  \
        uint32_t dst_cols,                                                                                                     \
        size_t bias_elem_size) {                                                                                               \
    DST_T * restrict dst              = (DST_T *) dst_ptr;                                                                     \
    const uint8_t * restrict vtcm_src = (const uint8_t *) vtcm_src_void;                                                       \
    const size_t total_col_tiles      = hmx_ceil_div(total_n_cols, 32);                                                        \
    const size_t n_row_tiles_64       = mc_pad / 64;                                                                           \
    const size_t group_stride         = n_row_tiles_64 * total_col_tiles * 2 * HTP_MM_HMX_TILE_SIZE;                           \
    const size_t row_tile_stride      = total_col_tiles * 2 * HTP_MM_HMX_TILE_SIZE;                                            \
    const size_t c0_first             = c_first / 32;                                                                          \
    const HVX_Vector sign_80          = Q6_Vb_vsplat_R(0x80);                                                                  \
    const size_t limit_c              = hex_smin(c_len, dst_cols);                                                             \
    const size_t limit_c_aligned      = (limit_c & (ALIGN_MASK));                                                              \
    const size_t bias_row_bytes       = (size_t) bias_stride * bias_elem_size;                                                 \
    const float * dw_base             = vtcm_weight_scales + c0_first * (size_t) n_groups * 32;                                \
    uint32_t da_buf[16][32] __attribute__((aligned(128)));                                                                     \
    for (size_t r_base = 0; r_base < n_rows; ) {                                                                               \
        const size_t r_idx_base = start_row + r_base;                                                                          \
        const size_t r_blk      = r_idx_base >> 5;                                                                             \
        const size_t r0         = r_idx_base >> 6;                                                                             \
        const size_t r_step     = hex_smin((size_t) n_rows - r_base, (size_t) (32u - (r_idx_base & 31u)));                     \
        const size_t r_end      = r_base + r_step;                                                                             \
        uint32_t (*da_ptr)[32]  = stage_act_scales_to_l1d(da_buf, vtcm_act_scales + (r_blk << 5), mc_pad, n_groups);           \
        for (size_t r = r_base; r < r_end; r += 4) {                                                                           \
            const size_t r_idx0 = start_row + r;                                                                               \
            const size_t rg     = (r_idx0 & 63u) >> 2;                                                                         \
            const size_t lane   = r_idx0 & 31u;                                                                                \
            const uint8_t *  tile_base     = vtcm_src + r0 * row_tile_stride + c0_first * 2 * HTP_MM_HMX_TILE_SIZE +           \
                                             rg * 128;                                                                         \
            const uint32_t * da_quad_base  = &da_ptr[0][lane];                                                                 \
            DST_T *          out_row_base  = dst + r * dst_stride;                                                             \
            const uint8_t *  bias_row_base = HMX_INT_BIAS_ROW_##SFX(bias, r * bias_row_bytes);                                 \
            STEP_NG(SFX, STORE_MODE)                                                                                           \
        }                                                                                                                      \
        r_base = r_end;                                                                                                        \
    }                                                                                                                          \
}                                                                                                                              \
static __attribute__((noinline)) void transfer_output_chunk_w8a8_sm_to_##DST_SFX##_col_chunk_chunked_##SFX##_##STORE_MODE(     \
        void * restrict dst_ptr,                                                                                               \
        const void * restrict bias,                                                                                            \
        const void * restrict vtcm_src_void,                                                                                   \
        const float * restrict vtcm_act_scales,                                                                                \
        const float * restrict vtcm_weight_scales,                                                                             \
        uint32_t start_row,                                                                                                    \
        uint32_t n_rows,                                                                                                       \
        uint32_t mc_pad,                                                                                                       \
        uint32_t c_first,                                                                                                      \
        uint32_t c_len,                                                                                                        \
        uint32_t total_n_cols,                                                                                                 \
        uint32_t n_groups,                                                                                                     \
        uint32_t dst_stride,                                                                                                   \
        uint32_t bias_stride,                                                                                                  \
        uint32_t dst_cols,                                                                                                     \
        size_t bias_elem_size) {                                                                                               \
    DST_T * restrict dst              = (DST_T *) dst_ptr;                                                                     \
    const uint8_t * restrict vtcm_src = (const uint8_t *) vtcm_src_void;                                                       \
    const size_t total_col_tiles      = hmx_ceil_div(total_n_cols, 32);                                                        \
    const size_t n_row_tiles_64       = mc_pad / 64;                                                                           \
    const size_t group_stride         = n_row_tiles_64 * total_col_tiles * 2 * HTP_MM_HMX_TILE_SIZE;                           \
    const size_t row_tile_stride      = total_col_tiles * 2 * HTP_MM_HMX_TILE_SIZE;                                            \
    const size_t c0_first             = c_first / 32;                                                                          \
    const HVX_Vector sign_80          = Q6_Vb_vsplat_R(0x80);                                                                  \
    const size_t limit_c              = hex_smin(c_len, dst_cols);                                                             \
    const size_t limit_c_aligned      = (limit_c & (ALIGN_MASK));                                                              \
    const size_t bias_row_bytes       = (size_t) bias_stride * bias_elem_size;                                                 \
    const float * dw_base             = vtcm_weight_scales + c0_first * (size_t) n_groups * 32;                                \
    uint32_t da_buf[16][32] __attribute__((aligned(128)));                                                                     \
    uint32_t (*da_ptr)[32] = da_buf;                                                                                           \
    for (size_t r_base = 0; r_base < n_rows; ) {                                                                               \
        const size_t r_idx_base           = start_row + r_base;                                                                \
        const size_t r_blk                = r_idx_base >> 5;                                                                   \
        const size_t r0                   = r_idx_base >> 6;                                                                   \
        const size_t r_step               = hex_smin((size_t) n_rows - r_base, (size_t) (32u - (r_idx_base & 31u)));           \
        const size_t r_end                = r_base + r_step;                                                                   \
        const float * act_scales_blk_base = vtcm_act_scales + (r_blk << 5);                                                    \
        for (size_t r = r_base; r < r_end; r += 4) {                                                                           \
            const size_t r_idx0 = start_row + r;                                                                               \
            const size_t rg     = (r_idx0 & 63u) >> 2;                                                                         \
            const size_t lane   = r_idx0 & 31u;                                                                                \
            const uint8_t * tile_base     = vtcm_src + r0 * row_tile_stride + c0_first * 2 * HTP_MM_HMX_TILE_SIZE + rg * 128;  \
            DST_T *         out_row_base  = dst + r * dst_stride;                                                              \
            const uint8_t * bias_row_base = HMX_INT_BIAS_ROW_##SFX(bias, r * bias_row_bytes);                                  \
            STEP_CHUNKED(SFX, STORE_MODE)                                                                                      \
        }                                                                                                                      \
        r_base = r_end;                                                                                                        \
    }                                                                                                                          \
}

#define DEFINE_W8A8_COL_CHUNK(DST_SFX, DST_T, ALIGN_MASK, STEP_1G, STEP_2G, STEP_NG, STEP_CHUNKED, SFX)          \
    DEFINE_W8A8_COL_CHUNK_MODE(DST_SFX, DST_T, ALIGN_MASK, STEP_1G, STEP_2G, STEP_NG, STEP_CHUNKED, SFX, nt)     \
    DEFINE_W8A8_COL_CHUNK_MODE(DST_SFX, DST_T, ALIGN_MASK, STEP_1G, STEP_2G, STEP_NG, STEP_CHUNKED, SFX, u)

DEFINE_W8A8_COL_CHUNK(fp32, float,  ~31u, W8A8_COL_STEP_1G_FP32, W8A8_COL_STEP_2G_FP32, W8A8_COL_STEP_NG_FP32, W8A8_COL_STEP_CHUNKED_FP32, none)
DEFINE_W8A8_COL_CHUNK(fp32, float,  ~31u, W8A8_COL_STEP_1G_FP32, W8A8_COL_STEP_2G_FP32, W8A8_COL_STEP_NG_FP32, W8A8_COL_STEP_CHUNKED_FP32, f16)
DEFINE_W8A8_COL_CHUNK(fp32, float,  ~31u, W8A8_COL_STEP_1G_FP32, W8A8_COL_STEP_2G_FP32, W8A8_COL_STEP_NG_FP32, W8A8_COL_STEP_CHUNKED_FP32, f32)
DEFINE_W8A8_COL_CHUNK(fp16, __fp16, ~63u, W8A8_COL_STEP_1G_FP16, W8A8_COL_STEP_2G_FP16, W8A8_COL_STEP_NG_FP16, W8A8_COL_STEP_CHUNKED_FP16, none)
DEFINE_W8A8_COL_CHUNK(fp16, __fp16, ~63u, W8A8_COL_STEP_1G_FP16, W8A8_COL_STEP_2G_FP16, W8A8_COL_STEP_NG_FP16, W8A8_COL_STEP_CHUNKED_FP16, f16)
DEFINE_W8A8_COL_CHUNK(fp16, __fp16, ~63u, W8A8_COL_STEP_1G_FP16, W8A8_COL_STEP_2G_FP16, W8A8_COL_STEP_NG_FP16, W8A8_COL_STEP_CHUNKED_FP16, f32)

#define W8A8_SCAT_STEP_1G_FP32                                                             \
    for (size_t c = 0; c < limit_c_aligned; c += 32) {                                     \
        HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();            \
        w8a8_sm_eval_tile_quad_1g_none(tile_base, dw_base, c, da,                          \
                                       NULL, 0, n_rows, r, false, &v0, &v1, &v2, &v3);     \
        hvx_vmemu(out_row0 + c) = v0;                                                      \
        if (out_row1) hvx_vmemu(out_row1 + c) = v1;                                        \
        if (out_row2) hvx_vmemu(out_row2 + c) = v2;                                        \
        if (out_row3) hvx_vmemu(out_row3 + c) = v3;                                        \
    }                                                                                      \
    if (limit_c_aligned < limit_c) {                                                       \
        const size_t c           = limit_c_aligned;                                        \
        const size_t valid_bytes = (limit_c - c) * sizeof(float);                          \
        HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();            \
        w8a8_sm_eval_tile_quad_1g_none(tile_base, dw_base, c, da,                          \
                                       NULL, 0, n_rows, r, false, &v0, &v1, &v2, &v3);     \
        hvx_vec_store_u(out_row0 + c, valid_bytes, v0);                                    \
        if (out_row1) hvx_vec_store_u(out_row1 + c, valid_bytes, v1);                      \
        if (out_row2) hvx_vec_store_u(out_row2 + c, valid_bytes, v2);                      \
        if (out_row3) hvx_vec_store_u(out_row3 + c, valid_bytes, v3);                      \
    }

#define W8A8_SCAT_STEP_2G_FP32                                                                       \
    for (size_t c = 0; c < limit_c_aligned; c += 32) {                                               \
        HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                      \
        w8a8_sm_eval_tile_quad_2g_none(tile_base0, tile_base1, dw_base, c, da0, da1,                 \
                                       NULL, 0, n_rows, r, false, &v0, &v1, &v2, &v3);               \
        hvx_vmemu(out_row0 + c) = v0;                                                                \
        if (out_row1) hvx_vmemu(out_row1 + c) = v1;                                                  \
        if (out_row2) hvx_vmemu(out_row2 + c) = v2;                                                  \
        if (out_row3) hvx_vmemu(out_row3 + c) = v3;                                                  \
    }                                                                                                \
    if (limit_c_aligned < limit_c) {                                                                 \
        const size_t c           = limit_c_aligned;                                                  \
        const size_t valid_bytes = (limit_c - c) * sizeof(float);                                    \
        HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                      \
        w8a8_sm_eval_tile_quad_2g_none(tile_base0, tile_base1, dw_base, c, da0, da1,                 \
                                       NULL, 0, n_rows, r, false, &v0, &v1, &v2, &v3);               \
        hvx_vec_store_u(out_row0 + c, valid_bytes, v0);                                              \
        if (out_row1) hvx_vec_store_u(out_row1 + c, valid_bytes, v1);                                \
        if (out_row2) hvx_vec_store_u(out_row2 + c, valid_bytes, v2);                                \
        if (out_row3) hvx_vec_store_u(out_row3 + c, valid_bytes, v3);                                \
    }

#define W8A8_SCAT_STEP_NG_FP32                                                                          \
    for (size_t c = 0; c < limit_c_aligned; c += 32) {                                                  \
        HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                         \
        w8a8_sm_eval_tile_quad_ng_none(tile_base, dw_base, group_stride, n_groups, da_quad_base,        \
                                       sign_80, NULL, c, 0, n_rows, r, false, &v0, &v1, &v2, &v3);      \
        hvx_vmemu(out_row0 + c) = v0;                                                                   \
        if (out_row1) hvx_vmemu(out_row1 + c) = v1;                                                     \
        if (out_row2) hvx_vmemu(out_row2 + c) = v2;                                                     \
        if (out_row3) hvx_vmemu(out_row3 + c) = v3;                                                     \
    }                                                                                                   \
    if (limit_c_aligned < limit_c) {                                                                    \
        const size_t c           = limit_c_aligned;                                                     \
        const size_t valid_bytes = (limit_c - c) * sizeof(float);                                       \
        HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                         \
        w8a8_sm_eval_tile_quad_ng_none(tile_base, dw_base, group_stride, n_groups, da_quad_base,        \
                                       sign_80, NULL, c, 0, n_rows, r, false, &v0, &v1, &v2, &v3);      \
        hvx_vec_store_u(out_row0 + c, valid_bytes, v0);                                                 \
        if (out_row1) hvx_vec_store_u(out_row1 + c, valid_bytes, v1);                                   \
        if (out_row2) hvx_vec_store_u(out_row2 + c, valid_bytes, v2);                                   \
        if (out_row3) hvx_vec_store_u(out_row3 + c, valid_bytes, v3);                                   \
    }

#define W8A8_SCAT_STEP_CHUNKED_FP32                                                                          \
    for (size_t c = 0; c < limit_c_aligned; c += 32) {                                                       \
        HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                              \
        w8a8_sm_eval_tile_quad_chunked_none(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,   \
                                            n_groups, lane, da_ptr, sign_80, NULL, c, 0, n_rows, r, false,   \
                                            &v0, &v1, &v2, &v3);                                             \
        hvx_vmemu(out_row0 + c) = v0;                                                                        \
        if (out_row1) hvx_vmemu(out_row1 + c) = v1;                                                          \
        if (out_row2) hvx_vmemu(out_row2 + c) = v2;                                                          \
        if (out_row3) hvx_vmemu(out_row3 + c) = v3;                                                          \
    }                                                                                                        \
    if (limit_c_aligned < limit_c) {                                                                         \
        const size_t c           = limit_c_aligned;                                                          \
        const size_t valid_bytes = (limit_c - c) * sizeof(float);                                            \
        HVX_Vector v0, v1 = Q6_V_vzero(), v2 = Q6_V_vzero(), v3 = Q6_V_vzero();                              \
        w8a8_sm_eval_tile_quad_chunked_none(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,   \
                                            n_groups, lane, da_ptr, sign_80, NULL, c, 0, n_rows, r, false,   \
                                            &v0, &v1, &v2, &v3);                                             \
        hvx_vec_store_u(out_row0 + c, valid_bytes, v0);                                                      \
        if (out_row1) hvx_vec_store_u(out_row1 + c, valid_bytes, v1);                                        \
        if (out_row2) hvx_vec_store_u(out_row2 + c, valid_bytes, v2);                                        \
        if (out_row3) hvx_vec_store_u(out_row3 + c, valid_bytes, v3);                                        \
    }

#define W8A8_SCAT_STEP_1G_FP16                                                                                \
    for (size_t c = 0; c < limit_c_aligned; c += 64) {                                                        \
        HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                   \
        HVX_Vector v0_hi, v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();                   \
        w8a8_sm_eval_tile_quad_1g_none(tile_base, dw_base, c, da,                                               \
                                     NULL, 0, n_rows, r, false, &v0_lo, &v1_lo, &v2_lo, &v3_lo);              \
        w8a8_sm_eval_tile_quad_1g_none(tile_base, dw_base, c + 32, da,                                          \
                                     NULL, 0, n_rows, r, false, &v0_hi, &v1_hi, &v2_hi, &v3_hi);              \
        hvx_vmemu(out_row0 + c) = hvx_vec_f32_to_f16_clamped(v0_lo, v0_hi);                                  \
        if (out_row1) hvx_vmemu(out_row1 + c) = hvx_vec_f32_to_f16_clamped(v1_lo, v1_hi);                    \
        if (out_row2) hvx_vmemu(out_row2 + c) = hvx_vec_f32_to_f16_clamped(v2_lo, v2_hi);                    \
        if (out_row3) hvx_vmemu(out_row3 + c) = hvx_vec_f32_to_f16_clamped(v3_lo, v3_hi);                    \
    }                                                                                                         \
    if (limit_c_aligned < limit_c) {                                                                          \
        const size_t c           = limit_c_aligned;                                                           \
        const size_t valid_c     = limit_c - c;                                                               \
        const size_t valid_bytes = valid_c * sizeof(__fp16);                                                  \
        HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                   \
        HVX_Vector v0_hi = Q6_V_vzero(), v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();    \
        w8a8_sm_eval_tile_quad_1g_none(tile_base, dw_base, c, da,                                               \
                                     NULL, 0, n_rows, r, false, &v0_lo, &v1_lo, &v2_lo, &v3_lo);              \
        if (valid_c > 32) {                                                                                   \
            w8a8_sm_eval_tile_quad_1g_none(tile_base, dw_base, c + 32, da,                                      \
                                         NULL, 0, n_rows, r, false, &v0_hi, &v1_hi, &v2_hi, &v3_hi);          \
        }                                                                                                     \
        hvx_vec_store_u(out_row0 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v0_lo, v0_hi));                \
        if (out_row1) hvx_vec_store_u(out_row1 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v1_lo, v1_hi));  \
        if (out_row2) hvx_vec_store_u(out_row2 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v2_lo, v2_hi));  \
        if (out_row3) hvx_vec_store_u(out_row3 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v3_lo, v3_hi));  \
    }

#define W8A8_SCAT_STEP_2G_FP16                                                                                \
    for (size_t c = 0; c < limit_c_aligned; c += 64) {                                                        \
        HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                   \
        HVX_Vector v0_hi, v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();                   \
        w8a8_sm_eval_tile_quad_2g_none(tile_base0, tile_base1, dw_base, c, da0, da1,                            \
                                     NULL, 0, n_rows, r, false, &v0_lo, &v1_lo, &v2_lo, &v3_lo);              \
        w8a8_sm_eval_tile_quad_2g_none(tile_base0, tile_base1, dw_base, c + 32, da0, da1,                       \
                                     NULL, 0, n_rows, r, false, &v0_hi, &v1_hi, &v2_hi, &v3_hi);              \
        hvx_vmemu(out_row0 + c) = hvx_vec_f32_to_f16_clamped(v0_lo, v0_hi);                                  \
        if (out_row1) hvx_vmemu(out_row1 + c) = hvx_vec_f32_to_f16_clamped(v1_lo, v1_hi);                    \
        if (out_row2) hvx_vmemu(out_row2 + c) = hvx_vec_f32_to_f16_clamped(v2_lo, v2_hi);                    \
        if (out_row3) hvx_vmemu(out_row3 + c) = hvx_vec_f32_to_f16_clamped(v3_lo, v3_hi);                    \
    }                                                                                                         \
    if (limit_c_aligned < limit_c) {                                                                          \
        const size_t c           = limit_c_aligned;                                                           \
        const size_t valid_c     = limit_c - c;                                                               \
        const size_t valid_bytes = valid_c * sizeof(__fp16);                                                  \
        HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                   \
        HVX_Vector v0_hi = Q6_V_vzero(), v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();    \
        w8a8_sm_eval_tile_quad_2g_none(tile_base0, tile_base1, dw_base, c, da0, da1,                            \
                                     NULL, 0, n_rows, r, false, &v0_lo, &v1_lo, &v2_lo, &v3_lo);              \
        if (valid_c > 32) {                                                                                   \
            w8a8_sm_eval_tile_quad_2g_none(tile_base0, tile_base1, dw_base, c + 32, da0, da1,                   \
                                         NULL, 0, n_rows, r, false, &v0_hi, &v1_hi, &v2_hi, &v3_hi);          \
        }                                                                                                     \
        hvx_vec_store_u(out_row0 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v0_lo, v0_hi));                \
        if (out_row1) hvx_vec_store_u(out_row1 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v1_lo, v1_hi));  \
        if (out_row2) hvx_vec_store_u(out_row2 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v2_lo, v2_hi));  \
        if (out_row3) hvx_vec_store_u(out_row3 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v3_lo, v3_hi));  \
    }

#define W8A8_SCAT_STEP_NG_FP16                                                                                 \
    for (size_t c = 0; c < limit_c_aligned; c += 64) {                                                         \
        HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                    \
        HVX_Vector v0_hi, v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();                    \
        w8a8_sm_eval_tile_quad_ng_none(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,        \
                                     NULL, c, 0, n_rows, r, false, &v0_lo, &v1_lo, &v2_lo, &v3_lo);            \
        w8a8_sm_eval_tile_quad_ng_none(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,        \
                                     NULL, c + 32, 0, n_rows, r, false, &v0_hi, &v1_hi, &v2_hi, &v3_hi);       \
        hvx_vmemu(out_row0 + c) = hvx_vec_f32_to_f16_clamped(v0_lo, v0_hi);                                   \
        if (out_row1) hvx_vmemu(out_row1 + c) = hvx_vec_f32_to_f16_clamped(v1_lo, v1_hi);                     \
        if (out_row2) hvx_vmemu(out_row2 + c) = hvx_vec_f32_to_f16_clamped(v2_lo, v2_hi);                     \
        if (out_row3) hvx_vmemu(out_row3 + c) = hvx_vec_f32_to_f16_clamped(v3_lo, v3_hi);                     \
    }                                                                                                          \
    if (limit_c_aligned < limit_c) {                                                                           \
        const size_t c           = limit_c_aligned;                                                            \
        const size_t valid_c     = limit_c - c;                                                                \
        const size_t valid_bytes = valid_c * sizeof(__fp16);                                                   \
        HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                    \
        HVX_Vector v0_hi = Q6_V_vzero(), v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();     \
        w8a8_sm_eval_tile_quad_ng_none(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,        \
                                     NULL, c, 0, n_rows, r, false, &v0_lo, &v1_lo, &v2_lo, &v3_lo);            \
        if (valid_c > 32) {                                                                                    \
            w8a8_sm_eval_tile_quad_ng_none(tile_base, dw_base, group_stride, n_groups, da_quad_base, sign_80,    \
                                         NULL, c + 32, 0, n_rows, r, false, &v0_hi, &v1_hi, &v2_hi, &v3_hi);   \
        }                                                                                                      \
        hvx_vec_store_u(out_row0 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v0_lo, v0_hi));                 \
        if (out_row1) hvx_vec_store_u(out_row1 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v1_lo, v1_hi));   \
        if (out_row2) hvx_vec_store_u(out_row2 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v2_lo, v2_hi));   \
        if (out_row3) hvx_vec_store_u(out_row3 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v3_lo, v3_hi));   \
    }

#define W8A8_SCAT_STEP_CHUNKED_FP16                                                                               \
    for (size_t c = 0; c < limit_c_aligned; c += 64) {                                                            \
        HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                       \
        HVX_Vector v0_hi, v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();                       \
        w8a8_sm_eval_tile_quad_chunked_none(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,          \
                                          n_groups, lane, da_ptr, sign_80, NULL, c, 0, n_rows, r, false,          \
                                          &v0_lo, &v1_lo, &v2_lo, &v3_lo);                                        \
        w8a8_sm_eval_tile_quad_chunked_none(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,          \
                                          n_groups, lane, da_ptr, sign_80, NULL, c + 32, 0, n_rows, r, false,     \
                                          &v0_hi, &v1_hi, &v2_hi, &v3_hi);                                        \
        hvx_vmemu(out_row0 + c) = hvx_vec_f32_to_f16_clamped(v0_lo, v0_hi);                                      \
        if (out_row1) hvx_vmemu(out_row1 + c) = hvx_vec_f32_to_f16_clamped(v1_lo, v1_hi);                        \
        if (out_row2) hvx_vmemu(out_row2 + c) = hvx_vec_f32_to_f16_clamped(v2_lo, v2_hi);                        \
        if (out_row3) hvx_vmemu(out_row3 + c) = hvx_vec_f32_to_f16_clamped(v3_lo, v3_hi);                        \
    }                                                                                                             \
    if (limit_c_aligned < limit_c) {                                                                              \
        const size_t c           = limit_c_aligned;                                                               \
        const size_t valid_c     = limit_c - c;                                                                   \
        const size_t valid_bytes = valid_c * sizeof(__fp16);                                                      \
        HVX_Vector v0_lo, v1_lo = Q6_V_vzero(), v2_lo = Q6_V_vzero(), v3_lo = Q6_V_vzero();                       \
        HVX_Vector v0_hi = Q6_V_vzero(), v1_hi = Q6_V_vzero(), v2_hi = Q6_V_vzero(), v3_hi = Q6_V_vzero();        \
        w8a8_sm_eval_tile_quad_chunked_none(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,          \
                                          n_groups, lane, da_ptr, sign_80, NULL, c, 0, n_rows, r, false,          \
                                          &v0_lo, &v1_lo, &v2_lo, &v3_lo);                                        \
        if (valid_c > 32) {                                                                                       \
            w8a8_sm_eval_tile_quad_chunked_none(tile_base, dw_base, act_scales_blk_base, group_stride, mc_pad,      \
                                              n_groups, lane, da_ptr, sign_80, NULL, c + 32, 0, n_rows, r,        \
                                              false, &v0_hi, &v1_hi, &v2_hi, &v3_hi);                             \
        }                                                                                                         \
        hvx_vec_store_u(out_row0 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v0_lo, v0_hi));                    \
        if (out_row1) hvx_vec_store_u(out_row1 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v1_lo, v1_hi));      \
        if (out_row2) hvx_vec_store_u(out_row2 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v2_lo, v2_hi));      \
        if (out_row3) hvx_vec_store_u(out_row3 + c, valid_bytes, hvx_vec_f32_to_f16_clamped(v3_lo, v3_hi));      \
    }

typedef void (*w8a8_output_col_chunk_fn_t)(
        void * restrict dst,
        const void * restrict bias,
        const void * restrict vtcm_src,
        const float * restrict vtcm_act_scales,
        const float * restrict vtcm_weight_scales,
        uint32_t start_row,
        uint32_t n_rows,
        uint32_t mc_pad,
        uint32_t c_first,
        uint32_t c_len,
        uint32_t total_n_cols,
        uint32_t n_groups,
        uint32_t dst_stride,
        uint32_t bias_stride,
        uint32_t dst_cols,
        size_t bias_elem_size);

#define HMX_SELECT_W8A8_COL_FN(DST_SFX, GRP_SFX, bias, bias_f16, dst_aligned_nt)                               \
    ((dst_aligned_nt)                                                                                          \
        ? (!(bias) ? transfer_output_chunk_w8a8_sm_to_##DST_SFX##_col_chunk_##GRP_SFX##_none_nt                \
                   : ((bias_f16) ? transfer_output_chunk_w8a8_sm_to_##DST_SFX##_col_chunk_##GRP_SFX##_f16_nt   \
                                 : transfer_output_chunk_w8a8_sm_to_##DST_SFX##_col_chunk_##GRP_SFX##_f32_nt)) \
        : (!(bias) ? transfer_output_chunk_w8a8_sm_to_##DST_SFX##_col_chunk_##GRP_SFX##_none_u                 \
                   : ((bias_f16) ? transfer_output_chunk_w8a8_sm_to_##DST_SFX##_col_chunk_##GRP_SFX##_f16_u    \
                                 : transfer_output_chunk_w8a8_sm_to_##DST_SFX##_col_chunk_##GRP_SFX##_f32_u)))

static inline w8a8_output_col_chunk_fn_t resolve_w8a8_output_col_chunk_fn(
        uint32_t n_groups,
        size_t dst_elem_size,
        const void * bias,
        size_t bias_elem_size,
        bool dst_aligned_nt) {
    const bool dst_f16  = (dst_elem_size == sizeof(__fp16));
    const bool bias_f16 = (bias_elem_size == sizeof(__fp16));
    if (dst_f16) {
        if (n_groups <= 1u) {
            return HMX_SELECT_W8A8_COL_FN(fp16, 1g, bias, bias_f16, dst_aligned_nt);
        }
        if (n_groups == 2u) {
            return HMX_SELECT_W8A8_COL_FN(fp16, 2g, bias, bias_f16, dst_aligned_nt);
        }
        if (n_groups <= 16u) {
            return HMX_SELECT_W8A8_COL_FN(fp16, ng, bias, bias_f16, dst_aligned_nt);
        }
        return HMX_SELECT_W8A8_COL_FN(fp16, chunked, bias, bias_f16, dst_aligned_nt);
    }
    if (n_groups <= 1u) {
        return HMX_SELECT_W8A8_COL_FN(fp32, 1g, bias, bias_f16, dst_aligned_nt);
    }
    if (n_groups == 2u) {
        return HMX_SELECT_W8A8_COL_FN(fp32, 2g, bias, bias_f16, dst_aligned_nt);
    }
    if (n_groups == 3u) {
        return HMX_SELECT_W8A8_COL_FN(fp32, 3g, bias, bias_f16, dst_aligned_nt);
    }
    if (n_groups <= 16u) {
        return HMX_SELECT_W8A8_COL_FN(fp32, ng, bias, bias_f16, dst_aligned_nt);
    }
    return HMX_SELECT_W8A8_COL_FN(fp32, chunked, bias, bias_f16, dst_aligned_nt);
}

// --- Fused W8A8 GLU Epilogue (paired gate/up -> f(gate) * up) ---

typedef struct {
    const float * act_scales_blk_base;
    uint32_t (*da_ptr)[32];
    size_t        group_stride;
    uint32_t      mc_pad;
    uint32_t      n_groups;
    uint32_t      lane;
} w8a8_sm_chunked_eval_args_t;

// Thin noinline wrappers around w8a8_sm_eval_tile_quad_*_none to bound live ranges in GLU loops.
static __attribute__((noinline)) void w8a8_sm_glu_eval_1g_quad(
        const uint8_t * restrict  tp,
        const float * restrict    dwp,
        const uint32_t * restrict da0,
        HVX_Vector * restrict     out) {
    w8a8_sm_eval_tile_quad_1g_none(tp, dwp, 0, da0, NULL, 0, 4, 0, true, &out[0], &out[1], &out[2], &out[3]);
}

static __attribute__((noinline)) void w8a8_sm_glu_eval_2g_quad(
        const uint8_t * restrict  tp0,
        const uint8_t * restrict  tp1,
        const float * restrict    dwp,
        const uint32_t * restrict da0,
        const uint32_t * restrict da1,
        HVX_Vector * restrict     out) {
    w8a8_sm_eval_tile_quad_2g_none(tp0, tp1, dwp, 0, da0, da1, NULL, 0, 4, 0, true, &out[0], &out[1], &out[2], &out[3]);
}

static __attribute__((noinline)) void w8a8_sm_glu_eval_ng_quad(
        const uint8_t * restrict  tp,
        const float * restrict    dw,
        size_t                    group_stride,
        uint32_t                  n_groups,
        const uint32_t * restrict da,
        HVX_Vector * restrict     out) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    w8a8_sm_eval_tile_quad_ng_none(tp, dw, group_stride, n_groups, da, sign_80, NULL, 0, 0, 4, 0, true,
                                   &out[0], &out[1], &out[2], &out[3]);
}

static __attribute__((noinline)) void w8a8_sm_glu_eval_chunked_quad(
        const uint8_t * restrict            tp,
        const float * restrict              dw,
        const w8a8_sm_chunked_eval_args_t * args,
        HVX_Vector * restrict               out) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    w8a8_sm_eval_tile_quad_chunked_none(tp, dw, args->act_scales_blk_base, args->group_stride, args->mc_pad,
                                        args->n_groups, args->lane, args->da_ptr, sign_80, NULL, 0, 0, 4, 0, true,
                                        &out[0], &out[1], &out[2], &out[3]);
}

static __attribute__((noinline)) void w8a8_sm_glu_eval_1g_quad_qf(
        const uint8_t * restrict  tp,
        const float * restrict    dwp,
        const uint32_t * restrict da0,
        HVX_Vector * restrict     out) {
    w8a8_sm_eval_tile_quad_1g_qf(tp, dwp, 0, da0, NULL, 0, 4, 0, true, &out[0], &out[1], &out[2], &out[3]);
}

static __attribute__((noinline)) void w8a8_sm_glu_eval_2g_quad_qf(
        const uint8_t * restrict  tp0,
        const uint8_t * restrict  tp1,
        const float * restrict    dwp,
        const uint32_t * restrict da0,
        const uint32_t * restrict da1,
        HVX_Vector * restrict     out) {
    w8a8_sm_eval_tile_quad_2g_qf(tp0, tp1, dwp, 0, da0, da1, NULL, 0, 4, 0, true, &out[0], &out[1], &out[2], &out[3]);
}

static __attribute__((noinline)) void w8a8_sm_glu_eval_ng_quad_qf(
        const uint8_t * restrict  tp,
        const float * restrict    dw,
        size_t                    group_stride,
        uint32_t                  n_groups,
        const uint32_t * restrict da,
        HVX_Vector * restrict     out) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    w8a8_sm_eval_tile_quad_ng_qf(tp, dw, group_stride, n_groups, da, sign_80, NULL, 0, 0, 4, 0, true,
                                 &out[0], &out[1], &out[2], &out[3]);
}

static __attribute__((noinline)) void w8a8_sm_glu_eval_chunked_quad_qf(
        const uint8_t * restrict            tp,
        const float * restrict              dw,
        const w8a8_sm_chunked_eval_args_t * args,
        HVX_Vector * restrict               out) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    w8a8_sm_eval_tile_quad_chunked_qf(tp, dw, args->act_scales_blk_base, args->group_stride, args->mc_pad,
                                      args->n_groups, args->lane, args->da_ptr, sign_80, NULL, 0, 0, 4, 0, true,
                                      &out[0], &out[1], &out[2], &out[3]);
}

static __attribute__((noinline)) void w8a8_sm_glu_pack_quad_hf(const HVX_Vector * restrict q, HVX_Vector * restrict out_hf) {
    out_hf[0] = hmx_qf32_to_f16_clamped_shuff(q[0], q[4]);
    out_hf[1] = hmx_qf32_to_f16_clamped_shuff(q[1], q[5]);
    out_hf[2] = hmx_qf32_to_f16_clamped_shuff(q[2], q[6]);
    out_hf[3] = hmx_qf32_to_f16_clamped_shuff(q[3], q[7]);
}

// g_q, u_q: qf32, as in w8a8_sm_glu_pack_quad_hf
static __attribute__((noinline)) void w8a8_sm_glu_pack_and_store_tail_fp16(
        const hmx_output_glu_state_t * st,
        __fp16 * restrict dst,
        size_t dst_stride,
        const HVX_Vector * restrict g_q,
        const HVX_Vector * restrict u_q,
        uint32_t valid_rows,
        size_t valid_c) {
    HVX_Vector g_hf[4] __attribute__((aligned(128)));
    HVX_Vector u_hf[4] __attribute__((aligned(128)));
    if (valid_c > 32) {
        g_hf[0] = hvx_vec_qf32_to_f16_clamped(g_q[0], g_q[4]);
        g_hf[1] = hvx_vec_qf32_to_f16_clamped(g_q[1], g_q[5]);
        g_hf[2] = hvx_vec_qf32_to_f16_clamped(g_q[2], g_q[6]);
        g_hf[3] = hvx_vec_qf32_to_f16_clamped(g_q[3], g_q[7]);
        u_hf[0] = hvx_vec_qf32_to_f16_clamped(u_q[0], u_q[4]);
        u_hf[1] = hvx_vec_qf32_to_f16_clamped(u_q[1], u_q[5]);
        u_hf[2] = hvx_vec_qf32_to_f16_clamped(u_q[2], u_q[6]);
        u_hf[3] = hvx_vec_qf32_to_f16_clamped(u_q[3], u_q[7]);
    } else {
        const HVX_Vector z = Q6_V_vzero();
        g_hf[0] = hvx_vec_qf32_to_f16_clamped(g_q[0], z);
        g_hf[1] = hvx_vec_qf32_to_f16_clamped(g_q[1], z);
        g_hf[2] = hvx_vec_qf32_to_f16_clamped(g_q[2], z);
        g_hf[3] = hvx_vec_qf32_to_f16_clamped(g_q[3], z);
        u_hf[0] = hvx_vec_qf32_to_f16_clamped(u_q[0], z);
        u_hf[1] = hvx_vec_qf32_to_f16_clamped(u_q[1], z);
        u_hf[2] = hvx_vec_qf32_to_f16_clamped(u_q[2], z);
        u_hf[3] = hvx_vec_qf32_to_f16_clamped(u_q[3], z);
    }
    const uint32_t valid_bytes = (uint32_t) (valid_c * sizeof(__fp16));
    st->store_tail_fn(dst, dst_stride, g_hf, u_hf, (valid_rows << 16) | valid_bytes);
}

#define W8A8_GLU_EVAL_TILE_1G(tp_g, tp_u, dw_g, dw_u, out_g, out_u)              \
    w8a8_sm_glu_eval_1g_quad((tp_g), (dw_g), da0, (out_g));                      \
    w8a8_sm_glu_eval_1g_quad((tp_u), (dw_u), da0, (out_u));

#define W8A8_GLU_EVAL_TILE_2G(tp_g, tp_u, dw_g, dw_u, out_g, out_u)                         \
    w8a8_sm_glu_eval_2g_quad((tp_g), (tp_g) + group_stride, (dw_g), da0, da1, (out_g));     \
    w8a8_sm_glu_eval_2g_quad((tp_u), (tp_u) + group_stride, (dw_u), da0, da1, (out_u));

#define W8A8_GLU_EVAL_TILE_NG(tp_g, tp_u, dw_g, dw_u, out_g, out_u)                              \
    w8a8_sm_glu_eval_ng_quad((tp_g), (dw_g), group_stride, n_groups, da_quad_base, (out_g));     \
    w8a8_sm_glu_eval_ng_quad((tp_u), (dw_u), group_stride, n_groups, da_quad_base, (out_u));

#define W8A8_GLU_EVAL_TILE_CHK(tp_g, tp_u, dw_g, dw_u, out_g, out_u)             \
    w8a8_sm_glu_eval_chunked_quad((tp_g), (dw_g), &cargs, (out_g));              \
    w8a8_sm_glu_eval_chunked_quad((tp_u), (dw_u), &cargs, (out_u));

#define W8A8_GLU_EVAL_TILE_1G_QF(tp_g, tp_u, dw_g, dw_u, out_g, out_u)           \
    w8a8_sm_glu_eval_1g_quad_qf((tp_g), (dw_g), da0, (out_g));                   \
    w8a8_sm_glu_eval_1g_quad_qf((tp_u), (dw_u), da0, (out_u));

#define W8A8_GLU_EVAL_TILE_2G_QF(tp_g, tp_u, dw_g, dw_u, out_g, out_u)                         \
    w8a8_sm_glu_eval_2g_quad_qf((tp_g), (tp_g) + group_stride, (dw_g), da0, da1, (out_g));     \
    w8a8_sm_glu_eval_2g_quad_qf((tp_u), (tp_u) + group_stride, (dw_u), da0, da1, (out_u));

#define W8A8_GLU_EVAL_TILE_NG_QF(tp_g, tp_u, dw_g, dw_u, out_g, out_u)                              \
    w8a8_sm_glu_eval_ng_quad_qf((tp_g), (dw_g), group_stride, n_groups, da_quad_base, (out_g));     \
    w8a8_sm_glu_eval_ng_quad_qf((tp_u), (dw_u), group_stride, n_groups, da_quad_base, (out_u));

#define W8A8_GLU_EVAL_TILE_CHK_QF(tp_g, tp_u, dw_g, dw_u, out_g, out_u)             \
    w8a8_sm_glu_eval_chunked_quad_qf((tp_g), (dw_g), &cargs, (out_g));              \
    w8a8_sm_glu_eval_chunked_quad_qf((tp_u), (dw_u), &cargs, (out_u));

#define W8A8_GLU_TAIL_FP16(EVAL_TILE, DW_STRIDE_ELEMS)                                                     \
    if (limit_c_aligned < limit_c) {                                                                       \
        HVX_Vector * g_q     = spad + 0u;                                                                  \
        HVX_Vector * u_q     = spad + 8u;                                                                  \
        const size_t c       = limit_c_aligned;                                                            \
        const size_t c0      = c >> 5;                                                                     \
        const size_t off0    = c0 * 2 * HTP_MM_HMX_TILE_SIZE;                                              \
        const size_t dw0     = c0 * (DW_STRIDE_ELEMS);                                                     \
        const size_t valid_c = limit_c - c;                                                                \
        EVAL_TILE(g_base + off0, u_base + off0, dw_g_base + dw0, dw_u_base + dw0, &g_q[0], &u_q[0])        \
        if (valid_c > 32) {                                                                                \
            const size_t off1 = off0 + 2 * HTP_MM_HMX_TILE_SIZE;                                           \
            const size_t dw1  = dw0 + (DW_STRIDE_ELEMS);                                                   \
            EVAL_TILE(g_base + off1, u_base + off1, dw_g_base + dw1, dw_u_base + dw1, &g_q[4], &u_q[4])    \
        }                                                                                                  \
        w8a8_sm_glu_pack_and_store_tail_fp16(st, out_row0 + c, dst_stride, g_q, u_q, valid_rows, valid_c); \
    }

#define W8A8_GLU_LOOP_FP16_GEN(EVAL_TILE, DW_STRIDE_ELEMS)                                                 \
    {                                                                                                      \
        const uint32_t valid_rows = (uint32_t) hex_smin((size_t) 4u, (size_t) n_rows - r);                 \
        HVX_Vector *   g_q        = spad + 0u;                                                             \
        HVX_Vector *   u_q        = spad + 8u;                                                             \
        HVX_Vector *   g_hf       = spad + 16u;                                                            \
        HVX_Vector *   u_hf       = spad + 20u;                                                            \
        _Pragma("clang loop unroll(disable)")                                                              \
        for (size_t c = 0; c < limit_c_aligned; c += 64) {                                                 \
            const size_t c0   = c >> 5;                                                                    \
            const size_t off0 = c0 * 2 * HTP_MM_HMX_TILE_SIZE;                                             \
            const size_t off1 = off0 + 2 * HTP_MM_HMX_TILE_SIZE;                                           \
            const size_t dw0  = c0 * (DW_STRIDE_ELEMS);                                                    \
            const size_t dw1  = dw0 + (DW_STRIDE_ELEMS);                                                   \
            EVAL_TILE(g_base + off0, u_base + off0, dw_g_base + dw0, dw_u_base + dw0, &g_q[0], &u_q[0])    \
            EVAL_TILE(g_base + off1, u_base + off1, dw_g_base + dw1, dw_u_base + dw1, &g_q[4], &u_q[4])    \
            w8a8_sm_glu_pack_quad_hf(g_q, g_hf);                                                           \
            w8a8_sm_glu_pack_quad_hf(u_q, u_hf);                                                           \
            st->store_strip_fn(out_row0 + c, dst_stride, g_hf, u_hf, g_q, valid_rows);                     \
        }                                                                                                  \
        W8A8_GLU_TAIL_FP16(EVAL_TILE, DW_STRIDE_ELEMS)                                                     \
    }

#define W8A8_GLU_LOOP_FP32(EVAL_TILE, DW_STRIDE_ELEMS)                                                     \
    {                                                                                                      \
        const uint32_t valid_rows = (uint32_t) hex_smin((size_t) 4u, (size_t) n_rows - r);                 \
        HVX_Vector *   g_q        = spad + 0u;                                                             \
        HVX_Vector *   u_q        = spad + 4u;                                                             \
        _Pragma("clang loop unroll(disable)")                                                              \
        for (size_t c = 0; c < limit_c_aligned; c += 32) {                                                 \
            const size_t c0   = c >> 5;                                                                    \
            const size_t off0 = c0 * 2 * HTP_MM_HMX_TILE_SIZE;                                             \
            const size_t dw0  = c0 * (DW_STRIDE_ELEMS);                                                    \
            EVAL_TILE(g_base + off0, u_base + off0, dw_g_base + dw0, dw_u_base + dw0, &g_q[0], &u_q[0])    \
            st->store_quad_fn(out_row0 + c, dst_stride, g_q, u_q, valid_rows);                             \
        }                                                                                                  \
        if (limit_c_aligned < limit_c) {                                                                   \
            const size_t   c           = limit_c_aligned;                                                  \
            const size_t   c0          = c >> 5;                                                           \
            const size_t   off0        = c0 * 2 * HTP_MM_HMX_TILE_SIZE;                                    \
            const size_t   dw0         = c0 * (DW_STRIDE_ELEMS);                                           \
            const uint32_t valid_bytes = (uint32_t) ((limit_c - c) * sizeof(float));                       \
            EVAL_TILE(g_base + off0, u_base + off0, dw_g_base + dw0, dw_u_base + dw0, &g_q[0], &u_q[0])    \
            st->store_tail_fn(out_row0 + c, dst_stride, g_q, u_q, (valid_rows << 16) | valid_bytes);       \
        }                                                                                                  \
    }

#define W8A8_GLU_LOOP_FP16_NG  W8A8_GLU_LOOP_FP16_GEN(W8A8_GLU_EVAL_TILE_NG_QF,   dw_tile_elems)
#define W8A8_GLU_LOOP_FP16_CHK W8A8_GLU_LOOP_FP16_GEN(W8A8_GLU_EVAL_TILE_CHK_QF,  dw_tile_elems)

#define W8A8_GLU_LOOP_FP32_1G  W8A8_GLU_LOOP_FP32(W8A8_GLU_EVAL_TILE_1G,  32)
#define W8A8_GLU_LOOP_FP32_2G  W8A8_GLU_LOOP_FP32(W8A8_GLU_EVAL_TILE_2G,  64)
#define W8A8_GLU_LOOP_FP32_NG  W8A8_GLU_LOOP_FP32(W8A8_GLU_EVAL_TILE_NG,  dw_tile_elems)
#define W8A8_GLU_LOOP_FP32_CHK W8A8_GLU_LOOP_FP32(W8A8_GLU_EVAL_TILE_CHK, dw_tile_elems)

#define DEFINE_W8A8_GLU_COL_CHUNKS_1G_2G(DST_SFX, DST_T, ALIGN_MASK, LOOP_1G, LOOP_2G)                             \
static __attribute__((noinline)) void transfer_output_chunk_w8a8_sm_glu_##DST_SFX##_1g(                            \
        const void * st_void, void * restrict dst_ptr,                                                             \
        uint32_t start_row, uint32_t n_rows, uint32_t c_first, uint32_t c_len_and_dst_cols,                        \
        HVX_Vector * restrict spad) {                                                                              \
    (void) spad;                                                                                                   \
    const hmx_output_glu_state_t * st = (const hmx_output_glu_state_t *) st_void;                                  \
    DST_T * restrict dst              = (DST_T *) dst_ptr;                                                         \
    const size_t total_col_tiles      = hmx_ceil_div(st->n_cols, 32);                                              \
    const size_t row_tile_stride      = total_col_tiles * 2 * HTP_MM_HMX_TILE_SIZE;                                \
    const size_t c0_first             = c_first >> 5;                                                              \
    const size_t limit_c              = hex_smin(c_len_and_dst_cols >> 16, c_len_and_dst_cols & 0xffffu);          \
    const size_t limit_c_aligned      = limit_c & (ALIGN_MASK);                                                    \
    const size_t dst_stride           = st->dst_stride;                                                            \
    const float * dw_g_base           = st->vtcm_wt_scales_gate + c0_first * 32;                                   \
    const float * dw_u_base           = st->vtcm_wt_scales_up + c0_first * 32;                                     \
    uint32_t da_buf[1][32] __attribute__((aligned(128)));                                                          \
    for (size_t r_base = 0; r_base < n_rows; ) {                                                                   \
        const size_t r_idx_base = start_row + r_base;                                                              \
        const size_t r_blk      = r_idx_base >> 5;                                                                 \
        const size_t r0         = r_idx_base >> 6;                                                                 \
        const size_t r_step     = hex_smin((size_t) n_rows - r_base, (size_t) (32u - (r_idx_base & 31u)));         \
        const size_t r_end      = r_base + r_step;                                                                 \
        uint32_t (*da_ptr)[32]  = stage_act_scales_to_l1d(da_buf, st->vtcm_act_scales + (r_blk << 5), 0, 1);       \
        for (size_t r = r_base; r < r_end; r += 4) {                                                               \
            const size_t     r_idx0   = start_row + r;                                                             \
            const size_t     rg       = (r_idx0 & 63u) >> 2;                                                       \
            const size_t     lane     = r_idx0 & 31u;                                                              \
            const uint32_t * da0      = &da_ptr[0][lane];                                                          \
            const size_t     tile_off = r0 * row_tile_stride + c0_first * 2 * HTP_MM_HMX_TILE_SIZE + rg * 128;     \
            const uint8_t *  g_base   = st->vtcm_gate + tile_off;                                                  \
            const uint8_t *  u_base   = st->vtcm_up + tile_off;                                                    \
            DST_T *          out_row0 = dst + r * dst_stride;                                                      \
            LOOP_1G                                                                                                \
        }                                                                                                          \
        r_base = r_end;                                                                                            \
    }                                                                                                              \
}                                                                                                                  \
static __attribute__((noinline)) void transfer_output_chunk_w8a8_sm_glu_##DST_SFX##_2g(                            \
        const void * st_void, void * restrict dst_ptr,                                                             \
        uint32_t start_row, uint32_t n_rows, uint32_t c_first, uint32_t c_len_and_dst_cols,                        \
        HVX_Vector * restrict spad) {                                                                              \
    (void) spad;                                                                                                   \
    const hmx_output_glu_state_t * st = (const hmx_output_glu_state_t *) st_void;                                  \
    DST_T * restrict dst              = (DST_T *) dst_ptr;                                                         \
    const size_t total_col_tiles      = hmx_ceil_div(st->n_cols, 32);                                              \
    const size_t n_row_tiles_64       = st->mc_pad >> 6;                                                           \
    const size_t row_tile_stride      = total_col_tiles * 2 * HTP_MM_HMX_TILE_SIZE;                                \
    const size_t group_stride         = n_row_tiles_64 * row_tile_stride;                                          \
    const size_t c0_first             = c_first >> 5;                                                              \
    const size_t limit_c              = hex_smin(c_len_and_dst_cols >> 16, c_len_and_dst_cols & 0xffffu);          \
    const size_t limit_c_aligned      = limit_c & (ALIGN_MASK);                                                    \
    const size_t dst_stride           = st->dst_stride;                                                            \
    const float * dw_g_base           = st->vtcm_wt_scales_gate + c0_first * 64;                                   \
    const float * dw_u_base           = st->vtcm_wt_scales_up + c0_first * 64;                                     \
    uint32_t da_buf[2][32] __attribute__((aligned(128)));                                                          \
    for (size_t r_base = 0; r_base < n_rows; ) {                                                                   \
        const size_t r_idx_base = start_row + r_base;                                                              \
        const size_t r_blk      = r_idx_base >> 5;                                                                 \
        const size_t r0         = r_idx_base >> 6;                                                                 \
        const size_t r_step     = hex_smin((size_t) n_rows - r_base, (size_t) (32u - (r_idx_base & 31u)));         \
        const size_t r_end      = r_base + r_step;                                                                 \
        const float * sc_base   = st->vtcm_act_scales + (r_blk << 5);                                              \
        uint32_t (*da_ptr)[32]  = stage_act_scales_to_l1d(da_buf, sc_base, st->mc_pad, 2);                         \
        for (size_t r = r_base; r < r_end; r += 4) {                                                               \
            const size_t     r_idx0   = start_row + r;                                                             \
            const size_t     rg       = (r_idx0 & 63u) >> 2;                                                       \
            const size_t     lane     = r_idx0 & 31u;                                                              \
            const uint32_t * da0      = &da_ptr[0][lane];                                                          \
            const uint32_t * da1      = &da_ptr[1][lane];                                                          \
            const size_t     tile_off = r0 * row_tile_stride + c0_first * 2 * HTP_MM_HMX_TILE_SIZE + rg * 128;     \
            const uint8_t *  g_base   = st->vtcm_gate + tile_off;                                                  \
            const uint8_t *  u_base   = st->vtcm_up + tile_off;                                                    \
            DST_T *          out_row0 = dst + r * dst_stride;                                                      \
            LOOP_2G                                                                                                \
        }                                                                                                          \
        r_base = r_end;                                                                                            \
    }                                                                                                              \
}

#define DEFINE_W8A8_GLU_COL_CHUNKS_NG_CHK(DST_SFX, DST_T, ALIGN_MASK, LOOP_NG, LOOP_CHK)                           \
static __attribute__((noinline)) void transfer_output_chunk_w8a8_sm_glu_##DST_SFX##_ng(                            \
        const void * st_void, void * restrict dst_ptr,                                                             \
        uint32_t start_row, uint32_t n_rows, uint32_t c_first, uint32_t c_len_and_dst_cols,                        \
        HVX_Vector * restrict spad) {                                                                              \
    (void) spad;                                                                                                   \
    const hmx_output_glu_state_t * st = (const hmx_output_glu_state_t *) st_void;                                  \
    DST_T * restrict dst              = (DST_T *) dst_ptr;                                                         \
    const uint32_t n_groups           = st->n_groups;                                                              \
    const size_t total_col_tiles      = hmx_ceil_div(st->n_cols, 32);                                              \
    const size_t n_row_tiles_64       = st->mc_pad >> 6;                                                           \
    const size_t row_tile_stride      = total_col_tiles * 2 * HTP_MM_HMX_TILE_SIZE;                                \
    const size_t group_stride         = n_row_tiles_64 * row_tile_stride;                                          \
    const size_t dw_tile_elems        = (size_t) n_groups * 32;                                                    \
    const size_t c0_first             = c_first >> 5;                                                              \
    const size_t limit_c              = hex_smin(c_len_and_dst_cols >> 16, c_len_and_dst_cols & 0xffffu);          \
    const size_t limit_c_aligned      = limit_c & (ALIGN_MASK);                                                    \
    const size_t dst_stride           = st->dst_stride;                                                            \
    const float * dw_g_base           = st->vtcm_wt_scales_gate + c0_first * dw_tile_elems;                        \
    const float * dw_u_base           = st->vtcm_wt_scales_up + c0_first * dw_tile_elems;                          \
    uint32_t da_buf[16][32] __attribute__((aligned(128)));                                                         \
    for (size_t r_base = 0; r_base < n_rows; ) {                                                                   \
        const size_t r_idx_base = start_row + r_base;                                                              \
        const size_t r_blk      = r_idx_base >> 5;                                                                 \
        const size_t r0         = r_idx_base >> 6;                                                                 \
        const size_t r_step     = hex_smin((size_t) n_rows - r_base, (size_t) (32u - (r_idx_base & 31u)));         \
        const size_t r_end      = r_base + r_step;                                                                 \
        const float * sc_base   = st->vtcm_act_scales + (r_blk << 5);                                              \
        uint32_t (*da_ptr)[32]  = stage_act_scales_to_l1d(da_buf, sc_base, st->mc_pad, n_groups);                  \
        for (size_t r = r_base; r < r_end; r += 4) {                                                               \
            const size_t     r_idx0       = start_row + r;                                                         \
            const size_t     rg           = (r_idx0 & 63u) >> 2;                                                   \
            const size_t     lane         = r_idx0 & 31u;                                                          \
            const uint32_t * da_quad_base = &da_ptr[0][lane];                                                      \
            const size_t     tile_off     = r0 * row_tile_stride + c0_first * 2 * HTP_MM_HMX_TILE_SIZE + rg * 128; \
            const uint8_t *  g_base       = st->vtcm_gate + tile_off;                                              \
            const uint8_t *  u_base       = st->vtcm_up + tile_off;                                                \
            DST_T *          out_row0     = dst + r * dst_stride;                                                  \
            LOOP_NG                                                                                                \
        }                                                                                                          \
        r_base = r_end;                                                                                            \
    }                                                                                                              \
}                                                                                                                  \
static __attribute__((noinline)) void transfer_output_chunk_w8a8_sm_glu_##DST_SFX##_chunked(                       \
        const void * st_void, void * restrict dst_ptr,                                                             \
        uint32_t start_row, uint32_t n_rows, uint32_t c_first, uint32_t c_len_and_dst_cols,                        \
        HVX_Vector * restrict spad) {                                                                              \
    (void) spad;                                                                                                   \
    const hmx_output_glu_state_t * st = (const hmx_output_glu_state_t *) st_void;                                  \
    DST_T * restrict dst              = (DST_T *) dst_ptr;                                                         \
    const uint32_t n_groups           = st->n_groups;                                                              \
    const size_t total_col_tiles      = hmx_ceil_div(st->n_cols, 32);                                              \
    const size_t n_row_tiles_64       = st->mc_pad >> 6;                                                           \
    const size_t row_tile_stride      = total_col_tiles * 2 * HTP_MM_HMX_TILE_SIZE;                                \
    const size_t group_stride         = n_row_tiles_64 * row_tile_stride;                                          \
    const size_t dw_tile_elems        = (size_t) n_groups * 32;                                                    \
    const size_t c0_first             = c_first >> 5;                                                              \
    const size_t limit_c              = hex_smin(c_len_and_dst_cols >> 16, c_len_and_dst_cols & 0xffffu);          \
    const size_t limit_c_aligned      = limit_c & (ALIGN_MASK);                                                    \
    const size_t dst_stride           = st->dst_stride;                                                            \
    const float * dw_g_base           = st->vtcm_wt_scales_gate + c0_first * dw_tile_elems;                        \
    const float * dw_u_base           = st->vtcm_wt_scales_up + c0_first * dw_tile_elems;                          \
    uint32_t da_buf[16][32] __attribute__((aligned(128)));                                                         \
    for (size_t r_base = 0; r_base < n_rows; ) {                                                                   \
        const size_t r_idx_base = start_row + r_base;                                                              \
        const size_t r_blk      = r_idx_base >> 5;                                                                 \
        const size_t r0         = r_idx_base >> 6;                                                                 \
        const size_t r_step     = hex_smin((size_t) n_rows - r_base, (size_t) (32u - (r_idx_base & 31u)));         \
        const size_t r_end      = r_base + r_step;                                                                 \
        w8a8_sm_chunked_eval_args_t cargs;                                                                         \
        cargs.act_scales_blk_base = st->vtcm_act_scales + (r_blk << 5);                                            \
        cargs.da_ptr              = da_buf;                                                                        \
        cargs.group_stride        = group_stride;                                                                  \
        cargs.mc_pad              = st->mc_pad;                                                                    \
        cargs.n_groups            = n_groups;                                                                      \
        for (size_t r = r_base; r < r_end; r += 4) {                                                               \
            const size_t    r_idx0   = start_row + r;                                                              \
            const size_t    rg       = (r_idx0 & 63u) >> 2;                                                        \
            cargs.lane               = (uint32_t) (r_idx0 & 31u);                                                  \
            const size_t    tile_off = r0 * row_tile_stride + c0_first * 2 * HTP_MM_HMX_TILE_SIZE + rg * 128;      \
            const uint8_t * g_base   = st->vtcm_gate + tile_off;                                                   \
            const uint8_t * u_base   = st->vtcm_up + tile_off;                                                     \
            DST_T *         out_row0 = dst + r * dst_stride;                                                       \
            LOOP_CHK                                                                                               \
        }                                                                                                          \
        r_base = r_end;                                                                                            \
    }                                                                                                              \
}

DEFINE_W8A8_GLU_COL_CHUNKS_NG_CHK(fp16, __fp16, ~63u, W8A8_GLU_LOOP_FP16_NG, W8A8_GLU_LOOP_FP16_CHK)
DEFINE_W8A8_GLU_COL_CHUNKS_1G_2G(fp32,  float,  ~31u, W8A8_GLU_LOOP_FP32_1G, W8A8_GLU_LOOP_FP32_2G)
DEFINE_W8A8_GLU_COL_CHUNKS_NG_CHK(fp32, float,  ~31u, W8A8_GLU_LOOP_FP32_NG, W8A8_GLU_LOOP_FP32_CHK)

// L1D 32x64-chunked SW-pipelined FP16 GLU paths (1g/2g)
static __attribute__((noinline)) void transfer_output_chunk_w8a8_sm_glu_fp16_blk_1g(
        const void * st_void, void * restrict dst_ptr,
        uint32_t start_row, uint32_t n_rows, uint32_t c_first, uint32_t c_len_and_dst_cols,
        HVX_Vector * restrict spad) {
    const hmx_output_glu_state_t * st = (const hmx_output_glu_state_t *) st_void;
    __fp16 * restrict dst             = (__fp16 *) dst_ptr;
    const size_t total_col_tiles      = hmx_ceil_div(st->n_cols, 32);
    const size_t row_tile_stride      = total_col_tiles * 2 * HTP_MM_HMX_TILE_SIZE;
    const size_t c0_first             = c_first >> 5;
    const size_t limit_c              = hex_smin(c_len_and_dst_cols >> 16, c_len_and_dst_cols & 0xffffu);
    const size_t limit_c_aligned      = limit_c & ~63u;
    const size_t dst_stride           = st->dst_stride;
    const float * dw_g_base           = st->vtcm_wt_scales_gate + c0_first * 32;
    const float * dw_u_base           = st->vtcm_wt_scales_up + c0_first * 32;
    uint32_t   da_buf[1][32] __attribute__((aligned(128)));
    HVX_Vector * lo_qf_buf = spad + 0u;
    HVX_Vector * g_f16_buf = spad + 32u;
    HVX_Vector * u_f16_buf = spad + 64u;

    for (size_t r_base = 0; r_base < n_rows; ) {
        const size_t r_idx_base = start_row + r_base;
        const size_t r_blk      = r_idx_base >> 5;
        const size_t r0         = r_idx_base >> 6;
        const size_t r_step     = hex_smin((size_t) n_rows - r_base, (size_t) (32u - (r_idx_base & 31u)));
        const size_t r_end      = r_base + r_step;
        uint32_t (*da_ptr)[32]  = stage_act_scales_to_l1d(da_buf, st->vtcm_act_scales + (r_blk << 5), 0, 1);

        if (limit_c_aligned > 0u) {
            const uint32_t   n_quads  = (uint32_t) ((r_step + 3u) >> 2);
            const size_t     rg       = (r_idx_base & 63u) >> 2;
            const size_t     lane     = r_idx_base & 31u;
            const uint32_t * da0      = &da_ptr[0][lane];
            const size_t     blk_off  = r0 * row_tile_stride + c0_first * 2 * HTP_MM_HMX_TILE_SIZE + rg * 128u;
            const uint8_t *  g_blk    = st->vtcm_gate + blk_off;
            const uint8_t *  u_blk    = st->vtcm_up + blk_off;
            for (size_t c = 0; c < limit_c_aligned; c += 64) {
                const size_t    off0 = (c >> 5) * 2 * HTP_MM_HMX_TILE_SIZE;
                const uint8_t * g_lo = g_blk + off0;
                const uint8_t * u_lo = u_blk + off0;
                w8a8_sm_eval_1g_pair_pack_f16(g_lo, dw_g_base + c, da0, g_f16_buf, n_quads);
                w8a8_sm_eval_1g_pair_pack_f16(u_lo, dw_u_base + c, da0, u_f16_buf, n_quads);
                st->store_strip_fn(dst + r_base * dst_stride + c, dst_stride, g_f16_buf, u_f16_buf, lo_qf_buf, (uint32_t) r_step);
            }
        }
        if (limit_c_aligned < limit_c) {
            for (size_t r = r_base; r < r_end; r += 4) {
                const uint32_t   valid_rows = (uint32_t) hex_smin((size_t) 4u, (size_t) n_rows - r);
                const size_t     r_idx0     = start_row + r;
                const size_t     rg         = (r_idx0 & 63u) >> 2;
                const size_t     lane       = r_idx0 & 31u;
                const uint32_t * da0        = &da_ptr[0][lane];
                const size_t     tile_off   = r0 * row_tile_stride + c0_first * 2 * HTP_MM_HMX_TILE_SIZE + rg * 128;
                const uint8_t *  g_base     = st->vtcm_gate + tile_off;
                const uint8_t *  u_base     = st->vtcm_up + tile_off;
                __fp16 *         out_row0   = dst + r * dst_stride;
                W8A8_GLU_TAIL_FP16(W8A8_GLU_EVAL_TILE_1G_QF, 32)
            }
        }
        r_base = r_end;
    }
}

static __attribute__((noinline)) void transfer_output_chunk_w8a8_sm_glu_fp16_blk_2g(
        const void * st_void, void * restrict dst_ptr,
        uint32_t start_row, uint32_t n_rows, uint32_t c_first, uint32_t c_len_and_dst_cols,
        HVX_Vector * restrict spad) {
    const hmx_output_glu_state_t * st = (const hmx_output_glu_state_t *) st_void;
    __fp16 * restrict dst             = (__fp16 *) dst_ptr;
    const size_t total_col_tiles      = hmx_ceil_div(st->n_cols, 32);
    const size_t n_row_tiles_64       = st->mc_pad >> 6;
    const size_t row_tile_stride      = total_col_tiles * 2 * HTP_MM_HMX_TILE_SIZE;
    const size_t group_stride         = n_row_tiles_64 * row_tile_stride;
    const size_t c0_first             = c_first >> 5;
    const size_t limit_c              = hex_smin(c_len_and_dst_cols >> 16, c_len_and_dst_cols & 0xffffu);
    const size_t limit_c_aligned      = limit_c & ~63u;
    const size_t dst_stride           = st->dst_stride;
    const float * dw_g_base           = st->vtcm_wt_scales_gate + c0_first * 64;
    const float * dw_u_base           = st->vtcm_wt_scales_up + c0_first * 64;
    uint32_t   da_buf[2][32] __attribute__((aligned(128)));
    HVX_Vector * lo_qf_buf = spad + 0u;
    HVX_Vector * g_f16_buf = spad + 32u;
    HVX_Vector * u_f16_buf = spad + 64u;

    for (size_t r_base = 0; r_base < n_rows; ) {
        const size_t r_idx_base = start_row + r_base;
        const size_t r_blk      = r_idx_base >> 5;
        const size_t r0         = r_idx_base >> 6;
        const size_t r_step     = hex_smin((size_t) n_rows - r_base, (size_t) (32u - (r_idx_base & 31u)));
        const size_t r_end      = r_base + r_step;
        uint32_t (*da_ptr)[32]  = stage_act_scales_to_l1d(da_buf, st->vtcm_act_scales + (r_blk << 5), st->mc_pad, 2);

        if (limit_c_aligned > 0u) {
            const uint32_t   n_quads  = (uint32_t) ((r_step + 3u) >> 2);
            const size_t     rg       = (r_idx_base & 63u) >> 2;
            const size_t     lane     = r_idx_base & 31u;
            const uint32_t * da0      = &da_ptr[0][lane];
            const uint32_t * da1      = &da_ptr[1][lane];
            const size_t     blk_off  = r0 * row_tile_stride + c0_first * 2 * HTP_MM_HMX_TILE_SIZE + rg * 128u;
            const uint8_t *  g_blk    = st->vtcm_gate + blk_off;
            const uint8_t *  u_blk    = st->vtcm_up + blk_off;
            for (size_t c = 0; c < limit_c_aligned; c += 64) {
                const size_t    off0 = (c >> 5) * 2 * HTP_MM_HMX_TILE_SIZE;
                const uint8_t * g_lo = g_blk + off0;
                const uint8_t * u_lo = u_blk + off0;
                const float *   dwg  = dw_g_base + (c << 1);
                const float *   dwu  = dw_u_base + (c << 1);
                w8a8_sm_eval_2g_tile_qf32(g_lo, g_lo + group_stride, dwg, da0, da1, lo_qf_buf, n_quads);
                w8a8_sm_eval_2g_tile_pack_f16(g_lo + 2 * HTP_MM_HMX_TILE_SIZE, g_lo + group_stride + 2 * HTP_MM_HMX_TILE_SIZE,
                                              dwg + 64, da0, da1, lo_qf_buf, g_f16_buf, 1, n_quads);
                w8a8_sm_eval_2g_tile_qf32(u_lo, u_lo + group_stride, dwu, da0, da1, lo_qf_buf, n_quads);
                w8a8_sm_eval_2g_tile_pack_f16(u_lo + 2 * HTP_MM_HMX_TILE_SIZE, u_lo + group_stride + 2 * HTP_MM_HMX_TILE_SIZE,
                                              dwu + 64, da0, da1, lo_qf_buf, u_f16_buf, 1, n_quads);
                st->store_strip_fn(dst + r_base * dst_stride + c, dst_stride, g_f16_buf, u_f16_buf, lo_qf_buf, (uint32_t) r_step);
            }
        }
        if (limit_c_aligned < limit_c) {
            for (size_t r = r_base; r < r_end; r += 4) {
                const uint32_t   valid_rows = (uint32_t) hex_smin((size_t) 4u, (size_t) n_rows - r);
                const size_t     r_idx0     = start_row + r;
                const size_t     rg         = (r_idx0 & 63u) >> 2;
                const size_t     lane       = r_idx0 & 31u;
                const uint32_t * da0        = &da_ptr[0][lane];
                const uint32_t * da1        = &da_ptr[1][lane];
                const size_t     tile_off   = r0 * row_tile_stride + c0_first * 2 * HTP_MM_HMX_TILE_SIZE + rg * 128;
                const uint8_t *  g_base     = st->vtcm_gate + tile_off;
                const uint8_t *  u_base     = st->vtcm_up + tile_off;
                __fp16 *         out_row0   = dst + r * dst_stride;
                W8A8_GLU_TAIL_FP16(W8A8_GLU_EVAL_TILE_2G_QF, 64)
            }
        }
        r_base = r_end;
    }
}

static inline bool resolve_w8a8_output_glu_fns(
        uint32_t n_groups,
        uint8_t glu_op,
        size_t dst_elem_size,
        hmx_output_glu_col_chunk_fn_t * col_chunk_fn,
        hmx_glu_store_quad_fn_t * store_quad_fn,
        hmx_glu_store_tail_fn_t * store_tail_fn,
        hmx_glu_store_strip_fn_t * store_strip_fn) {
    if (!resolve_hmx_glu_store_fns_ex(glu_op, dst_elem_size, dst_elem_size == sizeof(__fp16),
                                      store_quad_fn, store_tail_fn, store_strip_fn)) {
        return false;
    }
    if (dst_elem_size == sizeof(__fp16)) {
        if (n_groups <= 1u)       *col_chunk_fn = transfer_output_chunk_w8a8_sm_glu_fp16_blk_1g;
        else if (n_groups == 2u)  *col_chunk_fn = transfer_output_chunk_w8a8_sm_glu_fp16_blk_2g;
        else if (n_groups <= 16u) *col_chunk_fn = transfer_output_chunk_w8a8_sm_glu_fp16_ng;
        else                      *col_chunk_fn = transfer_output_chunk_w8a8_sm_glu_fp16_chunked;
    } else {
        if (n_groups <= 1u)       *col_chunk_fn = transfer_output_chunk_w8a8_sm_glu_fp32_1g;
        else if (n_groups == 2u)  *col_chunk_fn = transfer_output_chunk_w8a8_sm_glu_fp32_2g;
        else if (n_groups <= 16u) *col_chunk_fn = transfer_output_chunk_w8a8_sm_glu_fp32_ng;
        else                      *col_chunk_fn = transfer_output_chunk_w8a8_sm_glu_fp32_chunked;
    }
    return true;
}

