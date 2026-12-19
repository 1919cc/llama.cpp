#ifndef HVX_ERF_H
#define HVX_ERF_H

#include "hvx-base.h"
#include "hvx-exp.h"
#include "hvx-inverse.h"

// Maximum error is about 1.5e-7 for the Abramowitz-Stegun approximation.
static inline HVX_Vector hvx_vec_erf_f32(HVX_Vector x) {
    const HVX_Vector sign_mask = Q6_V_vsplat_R(0x80000000);
    const HVX_Vector v_one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector ax        = hvx_vec_abs_f32(x);

    const HVX_Vector exp_term = hvx_vec_exp_f32(hvx_vec_neg_f32(hvx_vec_mul_f32_f32(ax, ax)));
    const HVX_Vector t        = hvx_vec_inverse_f32(hvx_vec_add_f32_f32(
        v_one, hvx_vec_mul_f32_f32(hvx_vec_splat_f32(0.3275911f), ax)));

    // Degree-4 Estrin evaluation of A&S 7.1.26 polynomial in t
    const HVX_Vector t2   = hvx_vec_mul_f32_f32(t, t);
    const HVX_Vector t4   = hvx_vec_mul_f32_f32(t2, t2);
    const HVX_Vector q01  = hvx_vec_add_f32_f32(hvx_vec_splat_f32(0.254829592f),
        hvx_vec_mul_f32_f32(hvx_vec_splat_f32(-0.284496736f), t));
    const HVX_Vector q23  = hvx_vec_add_f32_f32(hvx_vec_splat_f32(1.421413741f),
        hvx_vec_mul_f32_f32(hvx_vec_splat_f32(-1.453152027f), t));
    const HVX_Vector poly = hvx_vec_add_f32_f32(
        hvx_vec_add_f32_f32(q01, hvx_vec_mul_f32_f32(t2, q23)),
        hvx_vec_mul_f32_f32(hvx_vec_splat_f32(1.061405429f), t4));

    const HVX_Vector result = hvx_vec_sub_f32_f32(
        v_one, hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(poly, t), exp_term));
    return Q6_V_vxor_VV(result, Q6_V_vand_VV(x, sign_mask));
}

// GELU_ERF(x) = max(x, 0) - |x| * (0.5 * erfc(|x| / sqrt(2))), zeroing erfc for |x| >= 10.
// Halving the A&S 7.1.26 coefficients removes the final 0.5 multiply and one splat constant.
static inline HVX_Vector hvx_vec_gelu_erf_f32(HVX_Vector x) {
    const HVX_Vector     zero   = Q6_V_vzero();
    const HVX_Vector     max_ax = hvx_vec_splat_f32(10.0f);
    const HVX_Vector     ax_raw = hvx_vec_abs_f32(x);
    const HVX_VectorPred in_rng = Q6_Q_vcmp_gt_VsfVsf(max_ax, ax_raw);
    const HVX_Vector     ax     = Q6_Vsf_vmin_VsfVsf(max_ax, ax_raw);

    const HVX_Vector exp_term = hvx_vec_exp_f32(hvx_vec_mul_f32_f32(hvx_vec_splat_f32(-0.5f), hvx_vec_mul_f32_f32(ax, ax)));
    const HVX_Vector t        = hvx_vec_inverse_f32(hvx_vec_add_f32_f32(
        hvx_vec_splat_f32(1.0f), hvx_vec_mul_f32_f32(hvx_vec_splat_f32(0.231641888f), ax)));

    const HVX_Vector t2   = hvx_vec_mul_f32_f32(t, t);
    const HVX_Vector t4   = hvx_vec_mul_f32_f32(t2, t2);
    const HVX_Vector q01  = hvx_vec_add_f32_f32(hvx_vec_splat_f32(0.1274147960f),
        hvx_vec_mul_f32_f32(hvx_vec_splat_f32(-0.1422483680f), t));
    const HVX_Vector q23  = hvx_vec_add_f32_f32(hvx_vec_splat_f32(0.7107068705f),
        hvx_vec_mul_f32_f32(hvx_vec_splat_f32(-0.7265760135f), t));
    const HVX_Vector poly = hvx_vec_add_f32_f32(
        hvx_vec_add_f32_f32(q01, hvx_vec_mul_f32_f32(t2, q23)),
        hvx_vec_mul_f32_f32(hvx_vec_splat_f32(0.5307027145f), t4));

    const HVX_Vector half_erfc = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(poly, t), exp_term);
    const HVX_Vector h         = Q6_V_vmux_QVV(in_rng, hvx_vec_mul_f32_f32(hvx_vec_abs_f32(x), half_erfc), zero);
    return hvx_vec_sub_f32_f32(Q6_Vsf_vmax_VsfVsf(x, zero), h);
}

static inline void hvx_gelu_erf_f32_aa(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    assert((unsigned long) dst % 128 == 0);
    assert((unsigned long) src % 128 == 0);

    HVX_Vector * restrict vdst       = (HVX_Vector *) dst;
    const HVX_Vector * restrict vsrc = (const HVX_Vector *) src;

    const uint32_t elem_size = sizeof(float);
    const uint32_t epv       = 128 / elem_size;
    const uint32_t nvec      = n / epv;
    const uint32_t nloe      = n % epv;
    const uint32_t n2        = nvec >> 1;

    _Pragma("clang loop unroll(disable)")
    for (uint32_t k = 0; k < n2; k++) {
        vdst[2 * k + 0] = hvx_vec_gelu_erf_f32(vsrc[2 * k + 0]);
        vdst[2 * k + 1] = hvx_vec_gelu_erf_f32(vsrc[2 * k + 1]);
    }
    if (nvec & 1u) {
        vdst[nvec - 1] = hvx_vec_gelu_erf_f32(vsrc[nvec - 1]);
    }
    if (nloe) {
        HVX_Vector v = hvx_vec_gelu_erf_f32(vsrc[nvec]);
        hvx_vec_store_a((void *) &vdst[nvec], nloe * elem_size, v);
    }
}

#endif /* HVX_ERF_H */
