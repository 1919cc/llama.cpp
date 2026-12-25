#ifndef HVX_SIGMOID_H
#define HVX_SIGMOID_H

#include "hvx-base.h"
#include "hvx-inverse.h"
#include "hvx-exp.h"

#define FAST_SIGMOID_LOG2F      (0x3fb8aa3b)  // 1.442695022
#define FAST_SIGMOID_HALF_LOG2F (0x3f38aa3b)  // 0.5 * 1.442695022 = 0.721347511
#define FAST_SIGMOID_C1         (0x3d009076)  // 0.03138777
#define FAST_SIGMOID_C2         (0x3e8d74bd)  // 0.276281267
#define FAST_SIGMOID_C3         (0x3f000000)  // 0.5

static inline HVX_Vector hvx_vec_fast_sigmoid_f32(HVX_Vector v) {
    const HVX_Vector zero      = Q6_V_vzero();
    const HVX_Vector c_log2f   = Q6_V_vsplat_R(FAST_SIGMOID_LOG2F);
    const HVX_Vector c1_qf     = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(FAST_SIGMOID_C1), zero);
    const HVX_Vector c2_qf     = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(FAST_SIGMOID_C2), zero);
    const HVX_Vector one_sf    = hvx_vec_splat_f32(1.0f);
    const HVX_Vector inv_aprox = Q6_V_vsplat_R(0x7EEEEBB3);

    v = Q6_Vqf32_vmpy_VsfVsf(v, Q6_V_vsplat_R(FAST_SIGMOID_HALF_LOG2F));

    HVX_Vector in_int = hvx_vec_truncate_f32(Q6_Vsf_equals_Vqf32(v));
    HVX_Vector x      = Q6_Vqf32_vsub_Vqf32Vsf(v, Q6_Vsf_equals_Vw(in_int));
    HVX_Vector xx     = Q6_Vqf32_vmpy_Vqf32Vqf32(x, x);

    HVX_Vector v1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(xx, c2_qf), c_log2f);
    HVX_Vector v2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(x, c1_qf), xx), x);

    HVX_Vector v3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(v2, v1));
    v3            = Q6_Vw_vaslacc_VwVwR(v3, in_int, 24);

    HVX_Vector v4 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(v2, v1));
    HVX_Vector v5 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v3, v4));

    // Parallel Goldschmidt inverse (3 factors -> full FP32 precision)
    HVX_Vector r0 = Q6_Vw_vsub_VwVw(inv_aprox, v5);
    HVX_Vector e0 = Q6_Vqf32_vsub_VsfVsf(one_sf, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0, v5)));
    HVX_Vector e1 = Q6_Vqf32_vmpy_Vqf32Vqf32(e0, e0);
    HVX_Vector r1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r0, zero), Q6_Vqf32_vadd_Vqf32Vsf(e0, one_sf));
    HVX_Vector e2 = Q6_Vqf32_vmpy_Vqf32Vqf32(e1, e1);
    HVX_Vector r2 = Q6_Vqf32_vmpy_Vqf32Vqf32(r1, Q6_Vqf32_vadd_Vqf32Vsf(e1, one_sf));
    HVX_Vector r3 = Q6_Vqf32_vmpy_Vqf32Vqf32(r2, Q6_Vqf32_vadd_Vqf32Vsf(e2, one_sf));

    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(v3, zero), r3));
}

static inline HVX_Vector hvx_vec_fast_sigmoid_f32_guard(HVX_Vector v,
                                                         HVX_Vector one,
                                                         HVX_Vector max_exp,
                                                         HVX_Vector min_exp) {
    const HVX_VectorPred pred_max = Q6_Q_vcmp_gt_VsfVsf(max_exp, v);
    const HVX_VectorPred pred_min = Q6_Q_vcmp_gt_VsfVsf(v, min_exp);

    HVX_Vector out = hvx_vec_fast_sigmoid_f32(v);
    out            = Q6_V_vmux_QVV(pred_max, out, one);
    return Q6_V_vmux_QVV(pred_min, out, Q6_V_vzero());
}

static inline HVX_VectorPair hvx_vec_fast_sigmoid_f32_guard_pair(HVX_Vector x0,
                                                                 HVX_Vector x1,
                                                                 HVX_Vector one,
                                                                 HVX_Vector max_exp,
                                                                 HVX_Vector min_exp) {
    const HVX_Vector zero         = Q6_V_vzero();
    const HVX_Vector c_half_log2f = Q6_V_vsplat_R(FAST_SIGMOID_HALF_LOG2F);
    const HVX_Vector c_log2f      = Q6_V_vsplat_R(FAST_SIGMOID_LOG2F);
    const HVX_Vector c1_qf        = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(FAST_SIGMOID_C1), zero);
    const HVX_Vector c2_qf        = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(FAST_SIGMOID_C2), zero);
    const HVX_Vector inv_aprox    = Q6_V_vsplat_R(0x7EEEEBB3);

    HVX_Vector v0 = Q6_Vqf32_vmpy_VsfVsf(x0, c_half_log2f);
    HVX_Vector v1 = Q6_Vqf32_vmpy_VsfVsf(x1, c_half_log2f);

    HVX_Vector in_int0 = hvx_vec_truncate_f32(Q6_Vsf_equals_Vqf32(v0));
    HVX_Vector in_int1 = hvx_vec_truncate_f32(Q6_Vsf_equals_Vqf32(v1));
    HVX_Vector f0      = Q6_Vqf32_vsub_Vqf32Vsf(v0, Q6_Vsf_equals_Vw(in_int0));
    HVX_Vector f1      = Q6_Vqf32_vsub_Vqf32Vsf(v1, Q6_Vsf_equals_Vw(in_int1));
    HVX_Vector ff0     = Q6_Vqf32_vmpy_Vqf32Vqf32(f0, f0);
    HVX_Vector ff1     = Q6_Vqf32_vmpy_Vqf32Vqf32(f1, f1);

    HVX_Vector p1_0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(ff0, c2_qf), c_log2f);
    HVX_Vector p1_1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(ff1, c2_qf), c_log2f);

    HVX_Vector p2_0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(f0, c1_qf), ff0), f0);
    HVX_Vector p2_1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(f1, c1_qf), ff1), f1);

    HVX_Vector v3_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(p2_0, p1_0));
    HVX_Vector v3_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(p2_1, p1_1));
    v3_0            = Q6_Vw_vaslacc_VwVwR(v3_0, in_int0, 24);
    v3_1            = Q6_Vw_vaslacc_VwVwR(v3_1, in_int1, 24);

    HVX_Vector v4_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(p2_0, p1_0));
    HVX_Vector v4_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(p2_1, p1_1));
    HVX_Vector v5_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v3_0, v4_0));
    HVX_Vector v5_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v3_1, v4_1));

    HVX_Vector i0 = Q6_Vw_vsub_VwVw(inv_aprox, v5_0);
    HVX_Vector i1 = Q6_Vw_vsub_VwVw(inv_aprox, v5_1);

    HVX_Vector e0_0 = Q6_Vqf32_vsub_VsfVsf(one, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(i0, v5_0)));
    HVX_Vector e0_1 = Q6_Vqf32_vsub_VsfVsf(one, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(i1, v5_1)));

    HVX_Vector e1_0 = Q6_Vqf32_vmpy_Vqf32Vqf32(e0_0, e0_0);
    HVX_Vector e1_1 = Q6_Vqf32_vmpy_Vqf32Vqf32(e0_1, e0_1);
    HVX_Vector r0   = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(i0, zero), Q6_Vqf32_vadd_Vqf32Vsf(e0_0, one));
    HVX_Vector r1   = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(i1, zero), Q6_Vqf32_vadd_Vqf32Vsf(e0_1, one));

    HVX_Vector e2_0 = Q6_Vqf32_vmpy_Vqf32Vqf32(e1_0, e1_0);
    HVX_Vector e2_1 = Q6_Vqf32_vmpy_Vqf32Vqf32(e1_1, e1_1);
    r0              = Q6_Vqf32_vmpy_Vqf32Vqf32(r0, Q6_Vqf32_vadd_Vqf32Vsf(e1_0, one));
    r1              = Q6_Vqf32_vmpy_Vqf32Vqf32(r1, Q6_Vqf32_vadd_Vqf32Vsf(e1_1, one));

    r0 = Q6_Vqf32_vmpy_Vqf32Vqf32(r0, Q6_Vqf32_vadd_Vqf32Vsf(e2_0, one));
    r1 = Q6_Vqf32_vmpy_Vqf32Vqf32(r1, Q6_Vqf32_vadd_Vqf32Vsf(e2_1, one));

    HVX_Vector out0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(v3_0, zero), r0));
    HVX_Vector out1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(v3_1, zero), r1));

    const HVX_VectorPred pmax0 = Q6_Q_vcmp_gt_VsfVsf(max_exp, x0);
    const HVX_VectorPred pmin0 = Q6_Q_vcmp_gt_VsfVsf(x0, min_exp);
    const HVX_VectorPred pmax1 = Q6_Q_vcmp_gt_VsfVsf(max_exp, x1);
    const HVX_VectorPred pmin1 = Q6_Q_vcmp_gt_VsfVsf(x1, min_exp);

    out0 = Q6_V_vmux_QVV(pmin0, Q6_V_vmux_QVV(pmax0, out0, one), zero);
    out1 = Q6_V_vmux_QVV(pmin1, Q6_V_vmux_QVV(pmax1, out1, one), zero);

    return Q6_W_vcombine_VV(out1, out0);
}

// 2-iteration Newton-Raphson paired sigmoid (~4e-5 max err) for 0-spill paired F32 GLU loops
static inline HVX_VectorPair hvx_vec_fast_sigmoid_f32_guard_pair_2it(HVX_Vector x0,
                                                                     HVX_Vector x1,
                                                                     HVX_Vector one,
                                                                     HVX_Vector max_exp,
                                                                     HVX_Vector min_exp) {
    const HVX_Vector zero         = Q6_V_vzero();
    const HVX_Vector c_half_log2f = Q6_V_vsplat_R(FAST_SIGMOID_HALF_LOG2F);
    const HVX_Vector c_log2f      = Q6_V_vsplat_R(FAST_SIGMOID_LOG2F);
    const HVX_Vector c1_qf        = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(FAST_SIGMOID_C1), zero);
    const HVX_Vector c2_qf        = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(FAST_SIGMOID_C2), zero);
    const HVX_Vector inv_aprox    = Q6_V_vsplat_R(0x7EEEEBB3);

    HVX_Vector v0 = Q6_Vqf32_vmpy_VsfVsf(x0, c_half_log2f);
    HVX_Vector v1 = Q6_Vqf32_vmpy_VsfVsf(x1, c_half_log2f);

    HVX_Vector in_int0 = hvx_vec_truncate_f32(Q6_Vsf_equals_Vqf32(v0));
    HVX_Vector in_int1 = hvx_vec_truncate_f32(Q6_Vsf_equals_Vqf32(v1));
    HVX_Vector f0      = Q6_Vqf32_vsub_Vqf32Vsf(v0, Q6_Vsf_equals_Vw(in_int0));
    HVX_Vector f1      = Q6_Vqf32_vsub_Vqf32Vsf(v1, Q6_Vsf_equals_Vw(in_int1));
    HVX_Vector ff0     = Q6_Vqf32_vmpy_Vqf32Vqf32(f0, f0);
    HVX_Vector ff1     = Q6_Vqf32_vmpy_Vqf32Vqf32(f1, f1);

    HVX_Vector p1_0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(ff0, c2_qf), c_log2f);
    HVX_Vector p1_1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(ff1, c2_qf), c_log2f);

    HVX_Vector p2_0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(f0, c1_qf), ff0), f0);
    HVX_Vector p2_1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(f1, c1_qf), ff1), f1);

    HVX_Vector v3_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(p2_0, p1_0));
    HVX_Vector v3_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(p2_1, p1_1));
    v3_0            = Q6_Vw_vaslacc_VwVwR(v3_0, in_int0, 24);
    v3_1            = Q6_Vw_vaslacc_VwVwR(v3_1, in_int1, 24);

    HVX_Vector v4_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(p2_0, p1_0));
    HVX_Vector v4_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(p2_1, p1_1));
#if __HVX_ARCH__ >= 79
    HVX_Vector v5_0 = Q6_Vsf_vsub_VsfVsf(v3_0, v4_0);
    HVX_Vector v5_1 = Q6_Vsf_vsub_VsfVsf(v3_1, v4_1);
    HVX_Vector i0   = Q6_Vw_vsub_VwVw(inv_aprox, v5_0);
    HVX_Vector i1   = Q6_Vw_vsub_VwVw(inv_aprox, v5_1);
    HVX_Vector e0_0 = Q6_Vqf32_vsub_VsfVsf(one, Q6_Vsf_vmpy_VsfVsf(i0, v5_0));
    HVX_Vector e0_1 = Q6_Vqf32_vsub_VsfVsf(one, Q6_Vsf_vmpy_VsfVsf(i1, v5_1));
#else
    HVX_Vector v5_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v3_0, v4_0));
    HVX_Vector v5_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v3_1, v4_1));
    HVX_Vector i0   = Q6_Vw_vsub_VwVw(inv_aprox, v5_0);
    HVX_Vector i1   = Q6_Vw_vsub_VwVw(inv_aprox, v5_1);
    HVX_Vector e0_0 = Q6_Vqf32_vsub_VsfVsf(one, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(i0, v5_0)));
    HVX_Vector e0_1 = Q6_Vqf32_vsub_VsfVsf(one, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(i1, v5_1)));
#endif

    HVX_Vector e1_0 = Q6_Vqf32_vmpy_Vqf32Vqf32(e0_0, e0_0);
    HVX_Vector e1_1 = Q6_Vqf32_vmpy_Vqf32Vqf32(e0_1, e0_1);
    HVX_Vector r0   = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(i0, zero), Q6_Vqf32_vadd_Vqf32Vsf(e0_0, one));
    HVX_Vector r1   = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(i1, zero), Q6_Vqf32_vadd_Vqf32Vsf(e0_1, one));

    r0 = Q6_Vqf32_vmpy_Vqf32Vqf32(r0, Q6_Vqf32_vadd_Vqf32Vsf(e1_0, one));
    r1 = Q6_Vqf32_vmpy_Vqf32Vqf32(r1, Q6_Vqf32_vadd_Vqf32Vsf(e1_1, one));

    HVX_Vector out0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(v3_0, zero), r0));
    HVX_Vector out1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(v3_1, zero), r1));

    const HVX_VectorPred pmax0 = Q6_Q_vcmp_gt_VsfVsf(max_exp, x0);
    const HVX_VectorPred pmin0 = Q6_Q_vcmp_gt_VsfVsf(x0, min_exp);
    const HVX_VectorPred pmax1 = Q6_Q_vcmp_gt_VsfVsf(max_exp, x1);
    const HVX_VectorPred pmin1 = Q6_Q_vcmp_gt_VsfVsf(x1, min_exp);

    out0 = Q6_V_vmux_QVV(pmin0, Q6_V_vmux_QVV(pmax0, out0, one), zero);
    out1 = Q6_V_vmux_QVV(pmin1, Q6_V_vmux_QVV(pmax1, out1, one), zero);

    return Q6_W_vcombine_VV(out1, out0);
}

static inline HVX_Vector hvx_vec_fast_sigmoid_f32_qf_2it(HVX_Vector v_qf) {
    const HVX_Vector zero      = Q6_V_vzero();
    const HVX_Vector c_log2f   = Q6_V_vsplat_R(FAST_SIGMOID_LOG2F);
    const HVX_Vector c1_qf     = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(FAST_SIGMOID_C1), zero);
    const HVX_Vector c2_qf     = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(FAST_SIGMOID_C2), zero);
    const HVX_Vector one_sf    = hvx_vec_splat_f32(1.0f);
    const HVX_Vector inv_aprox = Q6_V_vsplat_R(0x7EEEEBB3);

    HVX_Vector in_int = hvx_vec_truncate_f32(Q6_Vsf_equals_Vqf32(v_qf));
    HVX_Vector x      = Q6_Vqf32_vsub_Vqf32Vsf(v_qf, Q6_Vsf_equals_Vw(in_int));
    HVX_Vector xx     = Q6_Vqf32_vmpy_Vqf32Vqf32(x, x);

    HVX_Vector v1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(xx, c2_qf), c_log2f);
    HVX_Vector v2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(x, c1_qf), xx), x);

    HVX_Vector v3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(v2, v1));
    v3            = Q6_Vw_vaslacc_VwVwR(v3, in_int, 24);

    HVX_Vector v4 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(v2, v1));
#if __HVX_ARCH__ >= 79
    HVX_Vector v5 = Q6_Vsf_vsub_VsfVsf(v3, v4);
    HVX_Vector r0 = Q6_Vw_vsub_VwVw(inv_aprox, v5);
    HVX_Vector e0 = Q6_Vqf32_vsub_VsfVsf(one_sf, Q6_Vsf_vmpy_VsfVsf(r0, v5));
#else
    HVX_Vector v5 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v3, v4));
    HVX_Vector r0 = Q6_Vw_vsub_VwVw(inv_aprox, v5);
    HVX_Vector e0 = Q6_Vqf32_vsub_VsfVsf(one_sf, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0, v5)));
#endif

    // Goldschmidt inverse (2 factors -> matches 2-step Newton-Raphson order)
    HVX_Vector e1 = Q6_Vqf32_vmpy_Vqf32Vqf32(e0, e0);
    HVX_Vector r1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r0, zero), Q6_Vqf32_vadd_Vqf32Vsf(e0, one_sf));
    HVX_Vector r2 = Q6_Vqf32_vmpy_Vqf32Vqf32(r1, Q6_Vqf32_vadd_Vqf32Vsf(e1, one_sf));

    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(v3, zero), r2));
}

static inline HVX_Vector hvx_vec_fast_sigmoid_f32_2it(HVX_Vector v) {
    return hvx_vec_fast_sigmoid_f32_qf_2it(Q6_Vqf32_vmpy_VsfVsf(v, Q6_V_vsplat_R(FAST_SIGMOID_HALF_LOG2F)));
}

static inline HVX_Vector hvx_vec_fast_sigmoid_f32_guard_2it(HVX_Vector v,
                                                            HVX_Vector one,
                                                            HVX_Vector max_exp,
                                                            HVX_Vector min_exp) {
    const HVX_VectorPred pred_max = Q6_Q_vcmp_gt_VsfVsf(max_exp, v);
    const HVX_VectorPred pred_min = Q6_Q_vcmp_gt_VsfVsf(v, min_exp);

    HVX_Vector out = hvx_vec_fast_sigmoid_f32_2it(v);
    out            = Q6_V_vmux_QVV(pred_max, out, one);
    return Q6_V_vmux_QVV(pred_min, out, Q6_V_vzero());
}

// Fused sigmoid(alpha * x) with v_scale_hl2 = alpha * (0.5 * log2(e)); guards on v_sf for any sign of alpha.
static inline HVX_Vector hvx_vec_fast_sigmoid_f32_scaled_guard_2it(HVX_Vector x,
                                                                   HVX_Vector v_scale_hl2,
                                                                   HVX_Vector one,
                                                                   HVX_Vector max_v,
                                                                   HVX_Vector min_v) {
    const HVX_Vector v_qf         = Q6_Vqf32_vmpy_VsfVsf(x, v_scale_hl2);
    const HVX_Vector v_sf         = Q6_Vsf_equals_Vqf32(v_qf);
    const HVX_VectorPred pred_max = Q6_Q_vcmp_gt_VsfVsf(max_v, v_sf);
    const HVX_VectorPred pred_min = Q6_Q_vcmp_gt_VsfVsf(v_sf, min_v);

    HVX_Vector out = hvx_vec_fast_sigmoid_f32_qf_2it(v_qf);
    out            = Q6_V_vmux_QVV(pred_max, out, one);
    return Q6_V_vmux_QVV(pred_min, out, Q6_V_vzero());
}

// Odd-symmetric direct tanh(x) = sign(x) * (v3 + v4) / (v3 - v4) on |x| < 10.0f.
// Using v = |x| * log2(e) skips x*2 and 2*sig-1, and v3 + v4 replaces v3 + 0 before Goldschmidt.
static inline HVX_Vector hvx_vec_tanh_f32(HVX_Vector x) {
    const HVX_Vector zero      = Q6_V_vzero();
    const HVX_Vector abs_mask  = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector c_log2f   = Q6_V_vsplat_R(FAST_SIGMOID_LOG2F);
    const HVX_Vector c1_qf     = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(FAST_SIGMOID_C1), zero);
    const HVX_Vector c2_qf     = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(FAST_SIGMOID_C2), zero);
    const HVX_Vector one_sf    = hvx_vec_splat_f32(1.0f);
    const HVX_Vector max_x     = hvx_vec_splat_f32(10.0f);
    const HVX_Vector inv_aprox = Q6_V_vsplat_R(0x7EEEEBB3);

    HVX_Vector abs_x  = Q6_V_vand_VV(x, abs_mask);
    HVX_Vector sign_x = Q6_V_vxor_VV(x, abs_x);

    HVX_Vector v      = Q6_Vqf32_vmpy_VsfVsf(abs_x, c_log2f);
    HVX_Vector in_int = hvx_vec_truncate_f32(Q6_Vsf_equals_Vqf32(v));
    HVX_Vector f      = Q6_Vqf32_vsub_Vqf32Vsf(v, Q6_Vsf_equals_Vw(in_int));
    HVX_Vector ff     = Q6_Vqf32_vmpy_Vqf32Vqf32(f, f);

    HVX_Vector v1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(ff, c2_qf), c_log2f);
    HVX_Vector v2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(f, c1_qf), ff), f);

    HVX_Vector v3     = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(v2, v1)), in_int, 24);
    HVX_Vector v4     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(v2, v1));
    HVX_Vector num_qf = Q6_Vqf32_vadd_VsfVsf(v3, v4);
#if __HVX_ARCH__ >= 79
    HVX_Vector v5 = Q6_Vsf_vsub_VsfVsf(v3, v4);
    HVX_Vector r0 = Q6_Vw_vsub_VwVw(inv_aprox, v5);
    HVX_Vector e0 = Q6_Vqf32_vsub_VsfVsf(one_sf, Q6_Vsf_vmpy_VsfVsf(r0, v5));
#else
    HVX_Vector v5 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v3, v4));
    HVX_Vector r0 = Q6_Vw_vsub_VwVw(inv_aprox, v5);
    HVX_Vector e0 = Q6_Vqf32_vsub_VsfVsf(one_sf, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0, v5)));
#endif

    HVX_Vector e1 = Q6_Vqf32_vmpy_Vqf32Vqf32(e0, e0);
    HVX_Vector r1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r0, zero), Q6_Vqf32_vadd_Vqf32Vsf(e0, one_sf));
    HVX_Vector e2 = Q6_Vqf32_vmpy_Vqf32Vqf32(e1, e1);
    HVX_Vector r2 = Q6_Vqf32_vmpy_Vqf32Vqf32(r1, Q6_Vqf32_vadd_Vqf32Vsf(e1, one_sf));
    HVX_Vector r3 = Q6_Vqf32_vmpy_Vqf32Vqf32(r2, Q6_Vqf32_vadd_Vqf32Vsf(e2, one_sf));

    HVX_Vector out = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(num_qf, r3));

    const HVX_VectorPred pred_max = Q6_Q_vcmp_gt_VsfVsf(max_x, abs_x);
    out = Q6_V_vmux_QVV(pred_max, out, one_sf);
    return Q6_V_vxor_VV(out, sign_x);
}

static inline HVX_VectorPair hvx_vec_tanh_f32_pair(HVX_Vector x0, HVX_Vector x1) {
    const HVX_Vector zero      = Q6_V_vzero();
    const HVX_Vector abs_mask  = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector c_log2f   = Q6_V_vsplat_R(FAST_SIGMOID_LOG2F);
    const HVX_Vector c1_qf     = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(FAST_SIGMOID_C1), zero);
    const HVX_Vector c2_qf     = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(FAST_SIGMOID_C2), zero);
    const HVX_Vector one_sf    = hvx_vec_splat_f32(1.0f);
    const HVX_Vector max_x     = hvx_vec_splat_f32(10.0f);
    const HVX_Vector inv_aprox = Q6_V_vsplat_R(0x7EEEEBB3);

    HVX_Vector ax0 = Q6_V_vand_VV(x0, abs_mask);
    HVX_Vector ax1 = Q6_V_vand_VV(x1, abs_mask);
    HVX_Vector sx0 = Q6_V_vxor_VV(x0, ax0);
    HVX_Vector sx1 = Q6_V_vxor_VV(x1, ax1);

    HVX_Vector v0      = Q6_Vqf32_vmpy_VsfVsf(ax0, c_log2f);
    HVX_Vector v1      = Q6_Vqf32_vmpy_VsfVsf(ax1, c_log2f);
    HVX_Vector in_int0 = hvx_vec_truncate_f32(Q6_Vsf_equals_Vqf32(v0));
    HVX_Vector in_int1 = hvx_vec_truncate_f32(Q6_Vsf_equals_Vqf32(v1));
    HVX_Vector f0      = Q6_Vqf32_vsub_Vqf32Vsf(v0, Q6_Vsf_equals_Vw(in_int0));
    HVX_Vector f1      = Q6_Vqf32_vsub_Vqf32Vsf(v1, Q6_Vsf_equals_Vw(in_int1));
    HVX_Vector ff0     = Q6_Vqf32_vmpy_Vqf32Vqf32(f0, f0);
    HVX_Vector ff1     = Q6_Vqf32_vmpy_Vqf32Vqf32(f1, f1);

    HVX_Vector p1_0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(ff0, c2_qf), c_log2f);
    HVX_Vector p1_1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(ff1, c2_qf), c_log2f);
    HVX_Vector p2_0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(f0, c1_qf), ff0), f0);
    HVX_Vector p2_1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(f1, c1_qf), ff1), f1);

    HVX_Vector v3_0 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(p2_0, p1_0)), in_int0, 24);
    HVX_Vector v3_1 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(p2_1, p1_1)), in_int1, 24);
    HVX_Vector v4_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(p2_0, p1_0));
    HVX_Vector v4_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(p2_1, p1_1));
    HVX_Vector num0 = Q6_Vqf32_vadd_VsfVsf(v3_0, v4_0);
    HVX_Vector num1 = Q6_Vqf32_vadd_VsfVsf(v3_1, v4_1);
#if __HVX_ARCH__ >= 79
    HVX_Vector v5_0 = Q6_Vsf_vsub_VsfVsf(v3_0, v4_0);
    HVX_Vector v5_1 = Q6_Vsf_vsub_VsfVsf(v3_1, v4_1);
    HVX_Vector i0   = Q6_Vw_vsub_VwVw(inv_aprox, v5_0);
    HVX_Vector i1   = Q6_Vw_vsub_VwVw(inv_aprox, v5_1);
    HVX_Vector e0_0 = Q6_Vqf32_vsub_VsfVsf(one_sf, Q6_Vsf_vmpy_VsfVsf(i0, v5_0));
    HVX_Vector e0_1 = Q6_Vqf32_vsub_VsfVsf(one_sf, Q6_Vsf_vmpy_VsfVsf(i1, v5_1));
#else
    HVX_Vector v5_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v3_0, v4_0));
    HVX_Vector v5_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v3_1, v4_1));
    HVX_Vector i0   = Q6_Vw_vsub_VwVw(inv_aprox, v5_0);
    HVX_Vector i1   = Q6_Vw_vsub_VwVw(inv_aprox, v5_1);
    HVX_Vector e0_0 = Q6_Vqf32_vsub_VsfVsf(one_sf, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(i0, v5_0)));
    HVX_Vector e0_1 = Q6_Vqf32_vsub_VsfVsf(one_sf, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(i1, v5_1)));
#endif

    HVX_Vector e1_0 = Q6_Vqf32_vmpy_Vqf32Vqf32(e0_0, e0_0);
    HVX_Vector e1_1 = Q6_Vqf32_vmpy_Vqf32Vqf32(e0_1, e0_1);
    HVX_Vector r0   = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(i0, zero), Q6_Vqf32_vadd_Vqf32Vsf(e0_0, one_sf));
    HVX_Vector r1   = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(i1, zero), Q6_Vqf32_vadd_Vqf32Vsf(e0_1, one_sf));

    HVX_Vector e2_0 = Q6_Vqf32_vmpy_Vqf32Vqf32(e1_0, e1_0);
    HVX_Vector e2_1 = Q6_Vqf32_vmpy_Vqf32Vqf32(e1_1, e1_1);
    r0              = Q6_Vqf32_vmpy_Vqf32Vqf32(r0, Q6_Vqf32_vadd_Vqf32Vsf(e1_0, one_sf));
    r1              = Q6_Vqf32_vmpy_Vqf32Vqf32(r1, Q6_Vqf32_vadd_Vqf32Vsf(e1_1, one_sf));

    r0 = Q6_Vqf32_vmpy_Vqf32Vqf32(r0, Q6_Vqf32_vadd_Vqf32Vsf(e2_0, one_sf));
    r1 = Q6_Vqf32_vmpy_Vqf32Vqf32(r1, Q6_Vqf32_vadd_Vqf32Vsf(e2_1, one_sf));

    HVX_Vector out0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(num0, r0));
    HVX_Vector out1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(num1, r1));

    const HVX_VectorPred pmax0 = Q6_Q_vcmp_gt_VsfVsf(max_x, ax0);
    const HVX_VectorPred pmax1 = Q6_Q_vcmp_gt_VsfVsf(max_x, ax1);
    out0 = Q6_V_vxor_VV(Q6_V_vmux_QVV(pmax0, out0, one_sf), sx0);
    out1 = Q6_V_vxor_VV(Q6_V_vmux_QVV(pmax1, out1, one_sf), sx1);

    return Q6_W_vcombine_VV(out1, out0);
}

static inline HVX_Vector hvx_vec_sigmoid_f32(HVX_Vector x) {
    HVX_Vector one     = hvx_vec_splat_f32(1.0f);
    HVX_Vector max_exp = hvx_vec_splat_f32(87.f);
    HVX_Vector min_exp = hvx_vec_splat_f32(-87.f);
    return hvx_vec_fast_sigmoid_f32_guard(x, one, max_exp, min_exp);
}

static inline HVX_Vector hvx_vec_silu_f32(HVX_Vector x) {
    HVX_Vector sig = hvx_vec_sigmoid_f32(x);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, sig));
}

#define hvx_sigmoid_loop_body(dst_type, src_type, vec_store)                                  \
    do {                                                                                      \
        dst_type * restrict vdst = (dst_type *) dst;                                          \
        src_type * restrict vsrc = (src_type *) src;                                          \
                                                                                              \
        const HVX_Vector one     = hvx_vec_splat_f32(1.f);                                    \
        const HVX_Vector max_exp = hvx_vec_splat_f32(87.f);                                   \
        const HVX_Vector min_exp = hvx_vec_splat_f32(-87.f);                                  \
                                                                                              \
        const uint32_t epv  = 128 / sizeof(float);                                            \
        const uint32_t nvec = n / epv;                                                        \
        const uint32_t nloe = n % epv;                                                        \
                                                                                              \
        uint32_t i = 0;                                                                       \
                                                                                              \
        _Pragma("unroll(4)")                                                                  \
        for (; i < nvec; i++) {                                                               \
             vdst[i] = hvx_vec_fast_sigmoid_f32_guard(vsrc[i], one, max_exp, min_exp);        \
        }                                                                                     \
        if (nloe) {                                                                           \
             HVX_Vector tmp = hvx_vec_fast_sigmoid_f32_guard(vsrc[i], one, max_exp, min_exp); \
             vec_store((void *) &vdst[i], nloe * sizeof(float), tmp);                         \
        }                                                                                     \
    } while(0)

#define hvx_tanh_loop_body(dst_type, src_type, vec_store)             \
    do {                                                              \
        dst_type * restrict vdst = (dst_type *) dst;                  \
        src_type * restrict vsrc = (src_type *) src;                  \
                                                                      \
        const uint32_t epv  = 128 / sizeof(float);                    \
        const uint32_t nvec = n / epv;                                \
        const uint32_t nloe = n % epv;                                \
                                                                      \
        uint32_t i = 0;                                               \
                                                                      \
        _Pragma("clang loop unroll(disable)")                         \
        for (; i < nvec; i++) {                                       \
             vdst[i] = hvx_vec_tanh_f32(vsrc[i]);                     \
        }                                                             \
        if (nloe) {                                                   \
             HVX_Vector tmp = hvx_vec_tanh_f32(vsrc[i]);              \
             vec_store((void *) &vdst[i], nloe * sizeof(float), tmp); \
        }                                                             \
    } while(0)

static inline void hvx_sigmoid_f32_aa(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    assert((unsigned long) dst % 128 == 0);
    assert((unsigned long) src % 128 == 0);
    hvx_sigmoid_loop_body(HVX_Vector, HVX_Vector, hvx_vec_store_a);
}

static inline void hvx_sigmoid_f32_au(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    assert((unsigned long) dst % 128 == 0);
    hvx_sigmoid_loop_body(HVX_Vector, HVX_UVector, hvx_vec_store_a);
}

static inline void hvx_sigmoid_f32_ua(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    assert((unsigned long) src % 128 == 0);
    hvx_sigmoid_loop_body(HVX_UVector, HVX_Vector, hvx_vec_store_u);
}

static inline void hvx_sigmoid_f32_uu(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    hvx_sigmoid_loop_body(HVX_UVector, HVX_UVector, hvx_vec_store_u);
}

static inline void hvx_tanh_f32_aa(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    assert((unsigned long) dst % 128 == 0);
    assert((unsigned long) src % 128 == 0);
    hvx_tanh_loop_body(HVX_Vector, HVX_Vector, hvx_vec_store_a);
}

#if __HVX_ARCH__ >= 81
// Centered degree-4 minimax polynomial for 1 / (1 + e) in t = e - 0.5 on [-0.5, 0.5]
#define HVX_SIGMOID_RECIP_F0 (1000)
#define HVX_SIGMOID_RECIP_F1 (-796)
#define HVX_SIGMOID_RECIP_F2 (323)
#define HVX_SIGMOID_RECIP_F2_PAIR ((int32_t) ((uint32_t) (uint16_t) HVX_SIGMOID_RECIP_F2 * 0x00010001u))

static inline HVX_Vector hvx_vec_fast_sigmoid_f16(HVX_Vector x_v) {
    // Clamp |x| at 10.398 (0x4933) so y = 15360 = 0x3C00 and 0x3C00 - t lands directly in [0, 1] without post-scaling.
    const HVX_Vector em_mask = Q6_Vh_vsplat_R(0x7FFF);
    const HVX_Vector v_base  = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector v_frac  = Q6_Vh_vsplat_R(0x03FF);
    const HVX_Vector z   = Q6_Vuh_vmin_VuhVuh(Q6_V_vand_VV(x_v, em_mask), Q6_Vh_vsplat_R(0x4933));
#if __HVX_ARCH__ >= 85
    const HVX_Vector y   = Q6_Vhf_vmpy_VhfVhf(z, Q6_Vh_vsplat_R(0x65C5));
#else
    const HVX_Vector y   = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(z, Q6_Vh_vsplat_R(0x65C5)));
#endif
    const HVX_Vector t   = Q6_Vh_equals_Vhf_rnd(y);
    const HVX_Vector rho = Q6_V_vand_VV(t, v_frac);
    const HVX_Vector r15 = Q6_Vh_vasl_VhR(rho, 5);
    HVX_Vector       rp  = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(r15, HVX_EXP2_FIXED_G2_PAIR), Q6_Vh_vsplat_R(HVX_EXP2_FIXED_G1));
    rp                   = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp, r15), Q6_Vh_vsplat_R(HVX_EXP2_FIXED_G0));
    const HVX_Vector e   = Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(v_base, t), Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp, rho));

    // Fixed-point 1/(1+e) on d in [1, 2]: (0x7800 - d) - u*(1-u)*g(u) with exact endpoints at 0.5 and 1.0.
#if __HVX_ARCH__ >= 85
    const HVX_Vector d   = Q6_Vhf_vadd_VhfVhf(v_base, e);
#else
    const HVX_Vector d   = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v_base, e));
#endif
    const HVX_Vector dr15 = Q6_Vh_vasl_VhR(Q6_V_vand_VV(d, v_frac), 5);
    const HVX_Vector q    = Q6_Vh_vmpy_VhVh_s1_rnd_sat(dr15, Q6_Vh_vsub_VhVh(em_mask, dr15));
    HVX_Vector       g    = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(dr15, HVX_SIGMOID_RECIP_F2_PAIR), Q6_Vh_vsplat_R(HVX_SIGMOID_RECIP_F1));
    g                     = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(g, dr15), Q6_Vh_vsplat_R(HVX_SIGMOID_RECIP_F0));
    const HVX_Vector r    = Q6_Vh_vsub_VhVh(Q6_Vh_vsub_VhVh(Q6_Vh_vsplat_R(0x7800), d), Q6_Vh_vmpy_VhVh_s1_rnd_sat(q, g));

#if __HVX_ARCH__ >= 85
    const HVX_Vector er   = Q6_Vhf_vmpy_VhfVhf(r, e);
#else
    const HVX_Vector er   = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(r, e));
#endif
    const HVX_VectorPred is_neg = Q6_Q_vcmp_gt_VhVh(Q6_V_vzero(), x_v);
    return Q6_V_vmux_QVV(is_neg, er, r);
}

static inline HVX_VectorPair hvx_vec_fast_sigmoid_f16_pair(HVX_Vector x0, HVX_Vector x1) {
    const HVX_Vector em_mask = Q6_Vh_vsplat_R(0x7FFF);
    const HVX_Vector v_clamp = Q6_Vh_vsplat_R(0x4933);
    const HVX_Vector v_scale = Q6_Vh_vsplat_R(0x65C5);
    const HVX_Vector v_frac  = Q6_Vh_vsplat_R(0x03FF);
    const HVX_Vector v_g1    = Q6_Vh_vsplat_R(HVX_EXP2_FIXED_G1);
    const HVX_Vector v_g0    = Q6_Vh_vsplat_R(HVX_EXP2_FIXED_G0);
    const HVX_Vector v_base  = Q6_Vh_vsplat_R(0x3C00);

    const HVX_Vector z0 = Q6_Vuh_vmin_VuhVuh(Q6_V_vand_VV(x0, em_mask), v_clamp);
    const HVX_Vector z1 = Q6_Vuh_vmin_VuhVuh(Q6_V_vand_VV(x1, em_mask), v_clamp);
#if __HVX_ARCH__ >= 85
    const HVX_Vector y0 = Q6_Vhf_vmpy_VhfVhf(z0, v_scale);
    const HVX_Vector y1 = Q6_Vhf_vmpy_VhfVhf(z1, v_scale);
#else
    const HVX_Vector y0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(z0, v_scale));
    const HVX_Vector y1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(z1, v_scale));
#endif
    const HVX_Vector t0 = Q6_Vh_equals_Vhf_rnd(y0);
    const HVX_Vector t1 = Q6_Vh_equals_Vhf_rnd(y1);
    const HVX_Vector rho0 = Q6_V_vand_VV(t0, v_frac);
    const HVX_Vector rho1 = Q6_V_vand_VV(t1, v_frac);
    const HVX_Vector r15_0 = Q6_Vh_vasl_VhR(rho0, 5);
    const HVX_Vector r15_1 = Q6_Vh_vasl_VhR(rho1, 5);

    HVX_Vector rp0 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(r15_0, HVX_EXP2_FIXED_G2_PAIR), v_g1);
    HVX_Vector rp1 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(r15_1, HVX_EXP2_FIXED_G2_PAIR), v_g1);
    rp0            = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp0, r15_0), v_g0);
    rp1            = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp1, r15_1), v_g0);

    const HVX_Vector e0 = Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(v_base, t0), Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp0, rho0));
    const HVX_Vector e1 = Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(v_base, t1), Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp1, rho1));
#if __HVX_ARCH__ >= 85
    const HVX_Vector d0 = Q6_Vhf_vadd_VhfVhf(v_base, e0);
    const HVX_Vector d1 = Q6_Vhf_vadd_VhfVhf(v_base, e1);
#else
    const HVX_Vector d0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v_base, e0));
    const HVX_Vector d1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v_base, e1));
#endif

    const HVX_Vector v_7800 = Q6_Vh_vsplat_R(0x7800);
    const HVX_Vector v_fc1  = Q6_Vh_vsplat_R(HVX_SIGMOID_RECIP_F1);
    const HVX_Vector v_fc0  = Q6_Vh_vsplat_R(HVX_SIGMOID_RECIP_F0);

    const HVX_Vector dr15_0 = Q6_Vh_vasl_VhR(Q6_V_vand_VV(d0, v_frac), 5);
    const HVX_Vector dr15_1 = Q6_Vh_vasl_VhR(Q6_V_vand_VV(d1, v_frac), 5);
    const HVX_Vector q0     = Q6_Vh_vmpy_VhVh_s1_rnd_sat(dr15_0, Q6_Vh_vsub_VhVh(em_mask, dr15_0));
    const HVX_Vector q1     = Q6_Vh_vmpy_VhVh_s1_rnd_sat(dr15_1, Q6_Vh_vsub_VhVh(em_mask, dr15_1));

    HVX_Vector g0 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(dr15_0, HVX_SIGMOID_RECIP_F2_PAIR), v_fc1);
    HVX_Vector g1 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(dr15_1, HVX_SIGMOID_RECIP_F2_PAIR), v_fc1);
    g0            = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(g0, dr15_0), v_fc0);
    g1            = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(g1, dr15_1), v_fc0);

    const HVX_Vector r0 = Q6_Vh_vsub_VhVh(Q6_Vh_vsub_VhVh(v_7800, d0), Q6_Vh_vmpy_VhVh_s1_rnd_sat(q0, g0));
    const HVX_Vector r1 = Q6_Vh_vsub_VhVh(Q6_Vh_vsub_VhVh(v_7800, d1), Q6_Vh_vmpy_VhVh_s1_rnd_sat(q1, g1));

    const HVX_Vector zero = Q6_V_vzero();
#if __HVX_ARCH__ >= 85
    const HVX_Vector er0  = Q6_Vhf_vmpy_VhfVhf(r0, e0);
    const HVX_Vector er1  = Q6_Vhf_vmpy_VhfVhf(r1, e1);
#else
    const HVX_Vector er0  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(r0, e0));
    const HVX_Vector er1  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(r1, e1));
#endif
    const HVX_Vector out0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(zero, x0), er0, r0);
    const HVX_Vector out1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(zero, x1), er1, r1);
    return Q6_W_vcombine_VV(out1, out0);
}
#else
// Clamping u >= -14.0f keeps 2^u in normal fp16 range while 1.0f + 2^-14 == 1.0f in fp16
static inline HVX_Vector hvx_vec_fast_sigmoid_f16(HVX_Vector x_v) {
    const HVX_Vector v_one       = hvx_vec_splat_f16(1.0f);
    const HVX_Vector v_neg_log2e = hvx_vec_splat_f16(-EXP_LOG2E_F);
    const HVX_Vector em_mask     = Q6_Vh_vsplat_R(0x7FFF);
    const HVX_Vector half_hf_v   = Q6_Vh_vsplat_R(0x3800);
    const HVX_Vector v_clamp_min = hvx_vec_splat_f16(-14.0f);

    HVX_Vector     abs_x  = Q6_V_vand_VV(x_v, em_mask);
    HVX_VectorPred is_neg = Q6_Q_vcmp_gt_VhVh(abs_x, x_v);
    HVX_Vector     u      = hvx_vec_mul_f16_f16(abs_x, v_neg_log2e);
    u                     = Q6_Vhf_vmax_VhfVhf(v_clamp_min, u);

    HVX_Vector x_minus_half = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(u, half_hf_v));
    HVX_Vector k_v          = Q6_Vh_equals_Vhf(x_minus_half);
    HVX_Vector f_v          = Q6_Vhf_equals_Vh(k_v);
    HVX_Vector x_qf16       = Q6_Vqf16_vsub_VhfVhf(u, f_v);

    // Degree-4 polynomial for 2^f on [-0.5, 0.5] (max error < 4.2e-5, well below fp16 0.5 ULP)
    HVX_Vector y = Q6_Vqf16_vmpy_Vqf16Vqf16(Q6_Vqf16_vadd_VhfVhf(Q6_Vh_vsplat_R(0x20ed), Q6_V_vzero()), x_qf16);
    y            = Q6_Vqf16_vadd_Vqf16Vhf(y, Q6_Vh_vsplat_R(0x2b1b));
    y            = Q6_Vqf16_vmpy_Vqf16Vqf16(y, x_qf16);
    y            = Q6_Vqf16_vadd_Vqf16Vhf(y, Q6_Vh_vsplat_R(0x33b0));
    y            = Q6_Vqf16_vmpy_Vqf16Vqf16(y, x_qf16);
    y            = Q6_Vqf16_vadd_Vqf16Vhf(y, Q6_Vh_vsplat_R(0x398c));
    y            = Q6_Vqf16_vmpy_Vqf16Vqf16(y, x_qf16);
    y            = Q6_Vqf16_vadd_Vqf16Vhf(y, v_one);

    HVX_Vector exp_val = Q6_Vh_vaslacc_VhVhR(Q6_Vhf_equals_Vqf16(y), k_v, 10);
    HVX_Vector denom   = hvx_vec_add_f16_f16(v_one, exp_val);
    HVX_Vector sig_abs = hvx_vec_inverse_pos_f16(denom);
    HVX_Vector sig_neg = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(v_one, sig_abs));
    return Q6_V_vmux_QVV(is_neg, sig_neg, sig_abs);
}

static inline HVX_VectorPair hvx_vec_fast_sigmoid_f16_pair(HVX_Vector x0, HVX_Vector x1) {
    const HVX_Vector v_one       = hvx_vec_splat_f16(1.0f);
    const HVX_Vector v_neg_log2e = hvx_vec_splat_f16(-EXP_LOG2E_F);
    const HVX_Vector em_mask     = Q6_Vh_vsplat_R(0x7FFF);
    const HVX_Vector half_hf_v   = Q6_Vh_vsplat_R(0x3800);
    const HVX_Vector v_clamp_min = hvx_vec_splat_f16(-14.0f);

    const HVX_Vector     abs0    = Q6_V_vand_VV(x0, em_mask);
    const HVX_Vector     abs1    = Q6_V_vand_VV(x1, em_mask);
    const HVX_VectorPred is_neg0 = Q6_Q_vcmp_gt_VhVh(abs0, x0);
    const HVX_VectorPred is_neg1 = Q6_Q_vcmp_gt_VhVh(abs1, x1);

    HVX_Vector u0 = Q6_Vhf_vmax_VhfVhf(v_clamp_min, hvx_vec_mul_f16_f16(abs0, v_neg_log2e));
    HVX_Vector u1 = Q6_Vhf_vmax_VhfVhf(v_clamp_min, hvx_vec_mul_f16_f16(abs1, v_neg_log2e));

    HVX_Vector k0 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(u0, half_hf_v)));
    HVX_Vector k1 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(u1, half_hf_v)));
    HVX_Vector q0 = Q6_Vqf16_vsub_VhfVhf(u0, Q6_Vhf_equals_Vh(k0));
    HVX_Vector q1 = Q6_Vqf16_vsub_VhfVhf(u1, Q6_Vhf_equals_Vh(k1));

    // Degree-4 polynomial for 2^f on [-0.5, 0.5] (max error < 4.2e-5, well below fp16 0.5 ULP)
    const HVX_Vector c3 = Q6_Vqf16_vadd_VhfVhf(Q6_Vh_vsplat_R(0x20ed), Q6_V_vzero());
    const HVX_Vector c2 = Q6_Vh_vsplat_R(0x2b1b);
    const HVX_Vector c1 = Q6_Vh_vsplat_R(0x33b0);
    const HVX_Vector c0 = Q6_Vh_vsplat_R(0x398c);

    HVX_Vector y0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(c3, q0), c2);
    HVX_Vector y1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(c3, q1), c2);
    y0            = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y0, q0), c1);
    y1            = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y1, q1), c1);
    y0            = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y0, q0), c0);
    y1            = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y1, q1), c0);
    y0            = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y0, q0), v_one);
    y1            = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y1, q1), v_one);

    HVX_Vector e0   = Q6_Vh_vaslacc_VhVhR(Q6_Vhf_equals_Vqf16(y0), k0, 10);
    HVX_Vector e1   = Q6_Vh_vaslacc_VhVhR(Q6_Vhf_equals_Vqf16(y1), k1, 10);
    HVX_Vector d0   = hvx_vec_add_f16_f16(v_one, e0);
    HVX_Vector d1   = hvx_vec_add_f16_f16(v_one, e1);
    HVX_Vector sa0  = hvx_vec_inverse_pos_f16(d0);
    HVX_Vector sa1  = hvx_vec_inverse_pos_f16(d1);
    HVX_Vector sn0  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(v_one, sa0));
    HVX_Vector sn1  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(v_one, sa1));
    HVX_Vector out0 = Q6_V_vmux_QVV(is_neg0, sn0, sa0);
    HVX_Vector out1 = Q6_V_vmux_QVV(is_neg1, sn1, sa1);
    return Q6_W_vcombine_VV(out1, out0);
}
#endif

#if __HVX_ARCH__ >= 81
// Odd-symmetric tanh(|x|) = max(2 / (1 + exp(-2|x|)) - 1, 0), restoring sign bit.
static inline HVX_Vector hvx_vec_tanh_f16(HVX_Vector x) {
    const HVX_Vector sign_mask = Q6_Vh_vsplat_R(0x8000);
    const HVX_Vector em_mask   = Q6_Vh_vsplat_R(0x7FFF);
    const HVX_Vector v_clamp   = Q6_Vh_vsplat_R(0x4533); // min(|x|, 5.199) so 2|x| <= 10.398 and 0x3C00 - t lands in [0, 1]
    const HVX_Vector v_scale   = Q6_Vh_vsplat_R(0x69C5); // 2 * log2(e) * 1024
    const HVX_Vector v_frac    = Q6_Vh_vsplat_R(0x03FF);
    const HVX_Vector v_base    = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector v_k0      = Q6_Vh_vsplat_R(-11220);

    const HVX_Vector s   = Q6_V_vand_VV(x, sign_mask);
    const HVX_Vector z   = Q6_Vuh_vmin_VuhVuh(Q6_V_vand_VV(x, em_mask), v_clamp);
#if __HVX_ARCH__ >= 85
    const HVX_Vector y   = Q6_Vhf_vmpy_VhfVhf(z, v_scale);
#else
    const HVX_Vector y   = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(z, v_scale));
#endif
    const HVX_Vector t   = Q6_Vh_equals_Vhf_rnd(y);
    const HVX_Vector rho = Q6_V_vand_VV(t, v_frac);
    const HVX_Vector rp  = Q6_Vh_vmpyiacc_VhVhRb(v_k0, rho, 0x0b0b0b0b);
    const HVX_Vector e   = Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(v_base, t), Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp, rho));
#if __HVX_ARCH__ >= 85
    const HVX_Vector d   = Q6_Vhf_vadd_VhfVhf(v_base, e);
#else
    const HVX_Vector d   = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v_base, e));
#endif

    const HVX_Vector dr15 = Q6_Vh_vasl_VhR(Q6_V_vand_VV(d, v_frac), 5);
    const HVX_Vector q    = Q6_Vh_vmpy_VhVh_s1_rnd_sat(dr15, Q6_Vh_vsub_VhVh(em_mask, dr15));
    HVX_Vector       g    = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(dr15, HVX_SIGMOID_RECIP_F2_PAIR), Q6_Vh_vsplat_R(HVX_SIGMOID_RECIP_F1));
    g                     = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(g, dr15), Q6_Vh_vsplat_R(HVX_SIGMOID_RECIP_F0));
    const HVX_Vector r    = Q6_Vh_vsub_VhVh(Q6_Vh_vsub_VhVh(Q6_Vh_vsplat_R(0x7800), d), Q6_Vh_vmpy_VhVh_s1_rnd_sat(q, g));
    const HVX_Vector zero = Q6_V_vzero();
#if __HVX_ARCH__ >= 85
    const HVX_Vector mag  = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vsub_VhfVhf(Q6_Vh_vadd_VhVh(r, Q6_Vh_vsplat_R(0x0400)), v_base), zero);
#else
    const HVX_Vector mag  = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(Q6_Vh_vadd_VhVh(r, Q6_Vh_vsplat_R(0x0400)), v_base)), zero);
#endif
    return Q6_V_vor_VV(mag, s);
}
#else
static inline HVX_Vector hvx_vec_tanh_f16(HVX_Vector x) {
    // tanh(x) = 2 * sigmoid(2x) - 1
    const HVX_Vector v_two = hvx_vec_splat_f16(2.0f);

    HVX_Vector x2 = hvx_vec_mul_f16_f16(x, v_two);
    HVX_Vector sig2x = hvx_vec_fast_sigmoid_f16(x2);

    const HVX_Vector v_neg_one = hvx_vec_splat_f16(-1.0f);
    return hvx_vec_add_f16_f16(hvx_vec_mul_f16_f16(sig2x, v_two), v_neg_one);
}
#endif

#if __HVX_ARCH__ >= 81
// Odd-symmetric tanh(|x|) = max(2 / (1 + exp(-2|x|)) - 1, 0), restoring sign bit.
static inline HVX_VectorPair hvx_vec_tanh_f16_pair(HVX_Vector x0, HVX_Vector x1) {
    const HVX_Vector sign_mask = Q6_Vh_vsplat_R(0x8000);
    const HVX_Vector em_mask   = Q6_Vh_vsplat_R(0x7FFF);
    const HVX_Vector v_clamp   = Q6_Vh_vsplat_R(0x4533); // min(|x|, 5.199) so 2|x| <= 10.398 and 0x3C00 - t lands in [0, 1]
    const HVX_Vector v_scale   = Q6_Vh_vsplat_R(0x69C5); // 2 * log2(e) * 1024
    const HVX_Vector v_frac    = Q6_Vh_vsplat_R(0x03FF);
    const HVX_Vector v_base    = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector v_k0      = Q6_Vh_vsplat_R(-11220);

    const HVX_Vector s0 = Q6_V_vand_VV(x0, sign_mask);
    const HVX_Vector s1 = Q6_V_vand_VV(x1, sign_mask);
    const HVX_Vector z0 = Q6_Vuh_vmin_VuhVuh(Q6_V_vand_VV(x0, em_mask), v_clamp);
    const HVX_Vector z1 = Q6_Vuh_vmin_VuhVuh(Q6_V_vand_VV(x1, em_mask), v_clamp);
#if __HVX_ARCH__ >= 85
    const HVX_Vector y0 = Q6_Vhf_vmpy_VhfVhf(z0, v_scale);
    const HVX_Vector y1 = Q6_Vhf_vmpy_VhfVhf(z1, v_scale);
#else
    const HVX_Vector y0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(z0, v_scale));
    const HVX_Vector y1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(z1, v_scale));
#endif
    const HVX_Vector t0 = Q6_Vh_equals_Vhf_rnd(y0);
    const HVX_Vector t1 = Q6_Vh_equals_Vhf_rnd(y1);
    const HVX_Vector rho0 = Q6_V_vand_VV(t0, v_frac);
    const HVX_Vector rho1 = Q6_V_vand_VV(t1, v_frac);

    const HVX_Vector rp0 = Q6_Vh_vmpyiacc_VhVhRb(v_k0, rho0, 0x0b0b0b0b);
    const HVX_Vector rp1 = Q6_Vh_vmpyiacc_VhVhRb(v_k0, rho1, 0x0b0b0b0b);

    const HVX_Vector e0 = Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(v_base, t0), Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp0, rho0));
    const HVX_Vector e1 = Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(v_base, t1), Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp1, rho1));
#if __HVX_ARCH__ >= 85
    const HVX_Vector d0 = Q6_Vhf_vadd_VhfVhf(v_base, e0);
    const HVX_Vector d1 = Q6_Vhf_vadd_VhfVhf(v_base, e1);
#else
    const HVX_Vector d0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v_base, e0));
    const HVX_Vector d1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v_base, e1));
#endif

    const HVX_Vector v_7800 = Q6_Vh_vsplat_R(0x7800);
    const HVX_Vector v_fc1  = Q6_Vh_vsplat_R(HVX_SIGMOID_RECIP_F1);
    const HVX_Vector v_fc0  = Q6_Vh_vsplat_R(HVX_SIGMOID_RECIP_F0);

    const HVX_Vector dr15_0 = Q6_Vh_vasl_VhR(Q6_V_vand_VV(d0, v_frac), 5);
    const HVX_Vector dr15_1 = Q6_Vh_vasl_VhR(Q6_V_vand_VV(d1, v_frac), 5);
    const HVX_Vector q0     = Q6_Vh_vmpy_VhVh_s1_rnd_sat(dr15_0, Q6_Vh_vsub_VhVh(em_mask, dr15_0));
    const HVX_Vector q1     = Q6_Vh_vmpy_VhVh_s1_rnd_sat(dr15_1, Q6_Vh_vsub_VhVh(em_mask, dr15_1));

    HVX_Vector g0 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(dr15_0, HVX_SIGMOID_RECIP_F2_PAIR), v_fc1);
    HVX_Vector g1 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(dr15_1, HVX_SIGMOID_RECIP_F2_PAIR), v_fc1);
    g0            = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(g0, dr15_0), v_fc0);
    g1            = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(g1, dr15_1), v_fc0);

    // 2*r = r + 0x0400 in fp16 exponent since r in [0.5, 1.0].
    const HVX_Vector v_exp1 = Q6_Vh_vsplat_R(0x0400);
    const HVX_Vector r0     = Q6_Vh_vsub_VhVh(Q6_Vh_vsub_VhVh(v_7800, d0), Q6_Vh_vmpy_VhVh_s1_rnd_sat(q0, g0));
    const HVX_Vector r1     = Q6_Vh_vsub_VhVh(Q6_Vh_vsub_VhVh(v_7800, d1), Q6_Vh_vmpy_VhVh_s1_rnd_sat(q1, g1));
    const HVX_Vector zero   = Q6_V_vzero();
#if __HVX_ARCH__ >= 85
    HVX_Vector mag0 = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vsub_VhfVhf(Q6_Vh_vadd_VhVh(r0, v_exp1), v_base), zero);
    HVX_Vector mag1 = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vsub_VhfVhf(Q6_Vh_vadd_VhVh(r1, v_exp1), v_base), zero);
#else
    HVX_Vector mag0 = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(Q6_Vh_vadd_VhVh(r0, v_exp1), v_base)), zero);
    HVX_Vector mag1 = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(Q6_Vh_vadd_VhVh(r1, v_exp1), v_base)), zero);
#endif

    return Q6_W_vcombine_VV(Q6_V_vor_VV(mag1, s1), Q6_V_vor_VV(mag0, s0));
}
#else
static inline HVX_VectorPair hvx_vec_tanh_f16_pair(HVX_Vector x0, HVX_Vector x1) {
    const HVX_Vector v_two     = hvx_vec_splat_f16(2.0f);
    const HVX_Vector v_neg_one = hvx_vec_splat_f16(-1.0f);
    HVX_VectorPair sig = hvx_vec_fast_sigmoid_f16_pair(hvx_vec_mul_f16_f16(x0, v_two), hvx_vec_mul_f16_f16(x1, v_two));
    HVX_Vector r0 = hvx_vec_add_f16_f16(hvx_vec_mul_f16_f16(Q6_V_lo_W(sig), v_two), v_neg_one);
    HVX_Vector r1 = hvx_vec_add_f16_f16(hvx_vec_mul_f16_f16(Q6_V_hi_W(sig), v_two), v_neg_one);
    return Q6_W_vcombine_VV(r1, r0);
}
#endif

#define hvx_sigmoid_f16_loop_body(dst_type, src_type, vec_store)         \
    do {                                                                 \
        dst_type * restrict vdst = (dst_type *) dst;                     \
        src_type * restrict vsrc = (src_type *) src;                     \
                                                                         \
        const uint32_t epv  = 128 / sizeof(_Float16);                    \
        const uint32_t nvec = n / epv;                                   \
        const uint32_t nloe = n % epv;                                   \
                                                                         \
        uint32_t i = 0;                                                  \
                                                                         \
        _Pragma("unroll(4)")                                             \
        for (; i < nvec; i++) {                                          \
             vdst[i] = hvx_vec_fast_sigmoid_f16(vsrc[i]);                \
        }                                                                \
        if (nloe) {                                                      \
             HVX_Vector tmp = hvx_vec_fast_sigmoid_f16(vsrc[i]);         \
             vec_store((void *) &vdst[i], nloe * sizeof(_Float16), tmp); \
        }                                                                \
    } while(0)

#define hvx_tanh_f16_loop_body(dst_type, src_type, vec_store)            \
    do {                                                                 \
        dst_type * restrict vdst = (dst_type *) dst;                     \
        src_type * restrict vsrc = (src_type *) src;                     \
                                                                         \
        const uint32_t epv  = 128 / sizeof(_Float16);                    \
        const uint32_t nvec = n / epv;                                   \
        const uint32_t nloe = n % epv;                                   \
                                                                         \
        uint32_t i = 0;                                                  \
                                                                         \
        _Pragma("clang loop unroll(disable)")                            \
        for (; i + 1 < nvec; i += 2) {                                   \
             HVX_VectorPair p = hvx_vec_tanh_f16_pair(vsrc[i], vsrc[i + 1]); \
             vdst[i]     = Q6_V_lo_W(p);                                 \
             vdst[i + 1] = Q6_V_hi_W(p);                                 \
        }                                                                \
        if (i < nvec) {                                                  \
             vdst[i] = hvx_vec_tanh_f16(vsrc[i]);                        \
             i++;                                                        \
        }                                                                \
        if (nloe) {                                                      \
             HVX_Vector tmp = hvx_vec_tanh_f16(vsrc[i]);                 \
             vec_store((void *) &vdst[i], nloe * sizeof(_Float16), tmp); \
        }                                                                \
    } while(0)

static inline void hvx_sigmoid_f16_aa(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    assert((unsigned long) dst % 128 == 0);
    assert((unsigned long) src % 128 == 0);
    hvx_sigmoid_f16_loop_body(HVX_Vector, HVX_Vector, hvx_vec_store_a);
}

static inline void hvx_tanh_f16_aa(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    assert((unsigned long) dst % 128 == 0);
    assert((unsigned long) src % 128 == 0);
    hvx_tanh_f16_loop_body(HVX_Vector, HVX_Vector, hvx_vec_store_a);
}

#endif /* HVX_SIGMOID_H */
