#ifndef HVX_LOG_H
#define HVX_LOG_H

#include "hvx-base.h"

// Approximates ln(x) element-wise for positive float vectors.
// Branchless range reduction to m in [2/3, 4/3) gives symmetric f = m - 1 in [-1/3, 1/3),
// evaluated with an Estrin degree-9 minimax polynomial (max abs err < 1e-8).
static inline HVX_Vector hvx_vec_log_f32(HVX_Vector x) {
    const HVX_Vector off   = Q6_V_vsplat_R(0x3F2AAAAB); // 2/3
    const HVX_Vector mmask = Q6_V_vsplat_R(0x007FFFFF);
    const HVX_Vector v_one = Q6_V_vsplat_R(0x3F800000);
    const HVX_Vector ln2   = Q6_V_vsplat_R(0x3F317218);

    HVX_Vector x_adj = Q6_Vw_vsub_VwVw(x, off);
    HVX_Vector e_flt = Q6_Vsf_equals_Vw(Q6_Vw_vasr_VwR(x_adj, 23));
    HVX_Vector m     = Q6_Vw_vadd_VwVw(Q6_V_vand_VV(x_adj, mmask), off);
    HVX_Vector f     = hvx_vec_sub_f32_f32(m, v_one);
    HVX_Vector f2    = hvx_vec_mul_f32_f32(f, f);
    HVX_Vector f4    = hvx_vec_mul_f32_f32(f2, f2);

    HVX_Vector p23 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(Q6_V_vsplat_R(0x3EAAAA39), f), Q6_V_vsplat_R(0xBEFFFFD8));
    HVX_Vector p45 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(Q6_V_vsplat_R(0x3E4D025B), f), Q6_V_vsplat_R(0xBE800E74));
    HVX_Vector p67 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(Q6_V_vsplat_R(0x3E0E003C), f), Q6_V_vsplat_R(0xBE27940C));
    HVX_Vector p89 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(Q6_V_vsplat_R(0x3E1556E7), f), Q6_V_vsplat_R(0xBE200DDC));
    HVX_Vector q0  = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(p45, f2), p23);
    HVX_Vector q1  = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(p89, f2), p67);
    HVX_Vector p   = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(q1, f4), q0), f2), f);

    return hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(e_flt, ln2), p);
}

// Approximates ln(1 + y) element-wise for y >= 0.
// 1 + y drops the low bits of a small y, so add back what the sum lost: y - ((1 + y) - 1).
static inline HVX_Vector hvx_vec_log1p_f32(HVX_Vector y) {
    const HVX_Vector     one   = Q6_V_vsplat_R(0x3F800000);
    const HVX_Vector     u     = hvx_vec_add_f32_f32(one, y);
    const HVX_Vector     lost  = hvx_vec_sub_f32_f32(y, hvx_vec_sub_f32_f32(u, one));
    const HVX_VectorPred small = Q6_Q_vcmp_gt_VsfVsf(one, y);
    return hvx_vec_add_f32_f32(hvx_vec_log_f32(u), Q6_V_vand_QV(small, lost));
}

static inline void hvx_log_f32_aa(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    assert((unsigned long) dst % 128 == 0);
    assert((unsigned long) src % 128 == 0);

    HVX_Vector * restrict vdst = (HVX_Vector *) dst;
    HVX_Vector * restrict vsrc = (HVX_Vector *) src;

    const uint32_t elem_size = sizeof(float);
    const uint32_t epv       = 128 / elem_size;
    const uint32_t nvec      = n / epv;
    const uint32_t nloe      = n % epv;

    uint32_t i = 0;

    _Pragma("unroll(4)")
    for (; i < nvec; i++) {
        vdst[i] = hvx_vec_log_f32(vsrc[i]);
    }
    if (nloe) {
        HVX_Vector v = hvx_vec_log_f32(vsrc[i]);
        hvx_vec_store_a((void *) &vdst[i], nloe * elem_size, v);
    }
}

// Compute log(x) for f16 by promoting to f32, applying hvx_vec_log_f32, and narrowing back.
static inline void hvx_log_f16_aa(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    assert((unsigned long) dst % 128 == 0);
    assert((unsigned long) src % 128 == 0);

    HVX_Vector * restrict vdst = (HVX_Vector *) dst;
    HVX_Vector * restrict vsrc = (HVX_Vector *) src;

    const uint32_t nvec = n / VLEN_FP16;
    const uint32_t nloe = n % VLEN_FP16;

    uint32_t i = 0;

    _Pragma("unroll(4)")
    for (; i < nvec; i++) {
        HVX_VectorPair p = hvx_vec_f16_to_f32_shuff(vsrc[i]);
        HVX_Vector r0 = hvx_vec_log_f32(Q6_V_lo_W(p));
        HVX_Vector r1 = hvx_vec_log_f32(Q6_V_hi_W(p));
        vdst[i] = hvx_vec_f32_to_f16_shuff(r0, r1);
    }
    if (nloe) {
        HVX_VectorPair p = hvx_vec_f16_to_f32_shuff(vsrc[i]);
        HVX_Vector r0 = hvx_vec_log_f32(Q6_V_lo_W(p));
        HVX_Vector r1 = hvx_vec_log_f32(Q6_V_hi_W(p));
        HVX_Vector v = hvx_vec_f32_to_f16_shuff(r0, r1);
        hvx_vec_store_a((void *) &vdst[i], nloe * SIZEOF_FP16, v);
    }
}

#endif /* HVX_LOG_H */
