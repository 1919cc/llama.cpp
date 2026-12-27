#ifndef HVX_QUANT_H
#define HVX_QUANT_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "htp-tensor.h"
#include "hvx-arith.h"
#include "hvx-base.h"
#include "hvx-reduce.h"
#include "hvx-repl.h"
#include "hvx-utils.h"

#ifndef GGML_COMMON_DECL_C
#define GGML_COMMON_DECL_C
#endif
#include "ggml-common.h"

static inline float hvx_fp16_to_fp32(uint16_t h) {
    __fp16 f;
    memcpy(&f, &h, sizeof(f));
    return (float) f;
}

static inline HVX_Vector hvx_vec_reduce_max_32_f16(HVX_Vector v) {
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 4));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 2));
    HVX_Vector pair = Q6_V_vmux_QVV(Q6_Q_vsetq_R(2), v, Q6_V_vror_VR(v, 62));
    return hvx_vec_repl_2x_f16(pair);
}

// vdelta tables and byte masks for 4/8/16-block Q8_0/Q4_0 quantization
static const uint8_t __attribute__((aligned(128))) hvx_repl_16x4_f16_vdelta[128] = {
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
};

static const uint8_t __attribute__((aligned(128))) hvx_repl_8x8_f16_vdelta[128] = {
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
};

static const uint8_t __attribute__((aligned(128))) hvx_repl_4x16_f16_vdelta[128] = {
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
};

static const uint8_t __attribute__((aligned(128))) hvx_q8_pack_qs_vdelta[128] = {
    0x00, 0x00, 0x02, 0x02, 0x02, 0x02, 0x06, 0x06, 0x02, 0x02, 0x06, 0x06, 0x02, 0x02, 0x0e, 0x0e,
    0x02, 0x02, 0x06, 0x06, 0x02, 0x02, 0x0e, 0x0e, 0x02, 0x02, 0x06, 0x06, 0x02, 0x02, 0x1e, 0x1e,
    0x02, 0x02, 0x04, 0x04, 0x04, 0x04, 0x0c, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0c, 0x0c, 0x1c, 0x1c,
    0x04, 0x04, 0x04, 0x04, 0x0c, 0x0c, 0x0c, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x1c, 0x1c, 0x3c, 0x3c,
    0x04, 0x04, 0x04, 0x04, 0x0c, 0x0c, 0x0a, 0x0a, 0x06, 0x06, 0x0a, 0x0a, 0x1e, 0x1e, 0x1a, 0x1a,
    0x06, 0x06, 0x0a, 0x0a, 0x0e, 0x0e, 0x0a, 0x0a, 0x06, 0x06, 0x1a, 0x1a, 0x3e, 0x3e, 0x3a, 0x3a,
    0x06, 0x06, 0x0a, 0x0a, 0x0a, 0x0a, 0x08, 0x08, 0x08, 0x08, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18,
    0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x18, 0x18, 0x38, 0x38, 0x78, 0x78, 0x78, 0x78,
};

static const uint8_t __attribute__((aligned(128))) hvx_q4_pack_qs_vdelta[128] = {
    0x00, 0x00, 0x02, 0x02, 0x02, 0x02, 0x06, 0x06, 0x02, 0x02, 0x06, 0x06, 0x02, 0x02, 0x0e, 0x0e,
    0x02, 0x02, 0x04, 0x04, 0x04, 0x04, 0x0c, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0c, 0x0c, 0x1c, 0x1c,
    0x04, 0x04, 0x04, 0x04, 0x0c, 0x0c, 0x0a, 0x0a, 0x06, 0x06, 0x0a, 0x0a, 0x1e, 0x1e, 0x1a, 0x1a,
    0x06, 0x06, 0x0a, 0x0a, 0x0a, 0x0a, 0x08, 0x08, 0x08, 0x08, 0x18, 0x18, 0x38, 0x38, 0x38, 0x38,
    0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40,
};

static const uint8_t __attribute__((aligned(128))) hvx_q4_pack_d4_f32_vdelta[128] = {
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x02, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x02, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
};

static const uint8_t __attribute__((aligned(128))) hvx_q8_d_mask_bytes[128] = {
    1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
};

static const uint8_t __attribute__((aligned(128))) hvx_q4_d_mask_bytes[128] = {
    1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
};

static inline HVX_Vector hvx_vec_reduce_max_4x32_f16_raw(HVX_Vector vx01, HVX_Vector vx23) {
    const HVX_VectorPair d = Q6_W_vdeal_VVR(hvx_vec_abs_f16(vx23), hvx_vec_abs_f16(vx01), -2);
    HVX_Vector v = Q6_Vhf_vmax_VhfVhf(Q6_V_lo_W(d), Q6_V_hi_W(d));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 4));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 2));
    return v;
}

static inline HVX_Vector hvx_vec_reduce_max_4x32_f16(HVX_Vector vx01, HVX_Vector vx23, HVX_Vector c_repl4) {
    return Q6_V_vdelta_VV(hvx_vec_reduce_max_4x32_f16_raw(vx01, vx23), c_repl4);
}

static inline HVX_Vector hvx_vec_inv_signed_f32(HVX_Vector vd) {
    const HVX_Vector     sign_mask = Q6_V_vsplat_R(0x80000000);
    const HVX_Vector     avd       = Q6_V_vand_VV(vd, Q6_V_vsplat_R(0x7FFFFFFF));
    const HVX_VectorPred q_nz      = Q6_Q_vcmp_gt_VsfVsf(avd, Q6_V_vzero());
    const HVX_Vector     inv_abs   = hvx_vec_inverse_f32(avd);
    return Q6_V_vand_QV(q_nz, Q6_V_vor_VV(inv_abs, Q6_V_vand_VV(vd, sign_mask)));
}

static inline HVX_Vector hvx_vec_reduce_sgnmax_4x32_f32_raw(HVX_Vector vx0, HVX_Vector vx1, HVX_Vector vx2, HVX_Vector vx3) {
    const HVX_VectorPair d0  = Q6_W_vdeal_VVR(vx1, vx0, -4);
    const HVX_VectorPair d1  = Q6_W_vdeal_VVR(vx3, vx2, -4);
    const HVX_Vector     mx0 = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(d0), Q6_V_hi_W(d0));
    const HVX_Vector     mn0 = Q6_Vsf_vmin_VsfVsf(Q6_V_lo_W(d0), Q6_V_hi_W(d0));
    const HVX_Vector     mx1 = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(d1), Q6_V_hi_W(d1));
    const HVX_Vector     mn1 = Q6_Vsf_vmin_VsfVsf(Q6_V_lo_W(d1), Q6_V_hi_W(d1));
    const HVX_VectorPair px  = Q6_W_vdeal_VVR(mx1, mx0, -4);
    const HVX_VectorPair pn  = Q6_W_vdeal_VVR(mn1, mn0, -4);
    HVX_Vector mx = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(px), Q6_V_hi_W(px));
    HVX_Vector mn = Q6_Vsf_vmin_VsfVsf(Q6_V_lo_W(pn), Q6_V_hi_W(pn));
    mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vror_VR(mx, 16));
    mn = Q6_Vsf_vmin_VsfVsf(mn, Q6_V_vror_VR(mn, 16));
    mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vror_VR(mx, 8));
    mn = Q6_Vsf_vmin_VsfVsf(mn, Q6_V_vror_VR(mn, 8));
    mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vror_VR(mx, 4));
    mn = Q6_Vsf_vmin_VsfVsf(mn, Q6_V_vror_VR(mn, 4));
    const HVX_VectorPred q_pos = Q6_Q_vcmp_gt_VsfVsf(hvx_vec_abs_f32(mx), hvx_vec_abs_f32(mn));
    return Q6_V_vmux_QVV(q_pos, mx, mn);
}

static inline HVX_Vector hvx_vec_reduce_sgnmax_8x32_f32_raw(HVX_Vector vx0, HVX_Vector vx1, HVX_Vector vx2, HVX_Vector vx3,
                                                            HVX_Vector vx4, HVX_Vector vx5, HVX_Vector vx6, HVX_Vector vx7) {
    const HVX_VectorPair d0  = Q6_W_vdeal_VVR(vx1, vx0, -4);
    const HVX_VectorPair d1  = Q6_W_vdeal_VVR(vx3, vx2, -4);
    const HVX_VectorPair d2  = Q6_W_vdeal_VVR(vx5, vx4, -4);
    const HVX_VectorPair d3  = Q6_W_vdeal_VVR(vx7, vx6, -4);
    const HVX_Vector     mx0 = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(d0), Q6_V_hi_W(d0));
    const HVX_Vector     mn0 = Q6_Vsf_vmin_VsfVsf(Q6_V_lo_W(d0), Q6_V_hi_W(d0));
    const HVX_Vector     mx1 = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(d1), Q6_V_hi_W(d1));
    const HVX_Vector     mn1 = Q6_Vsf_vmin_VsfVsf(Q6_V_lo_W(d1), Q6_V_hi_W(d1));
    const HVX_Vector     mx2 = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(d2), Q6_V_hi_W(d2));
    const HVX_Vector     mn2 = Q6_Vsf_vmin_VsfVsf(Q6_V_lo_W(d2), Q6_V_hi_W(d2));
    const HVX_Vector     mx3 = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(d3), Q6_V_hi_W(d3));
    const HVX_Vector     mn3 = Q6_Vsf_vmin_VsfVsf(Q6_V_lo_W(d3), Q6_V_hi_W(d3));

    const HVX_VectorPair px01 = Q6_W_vdeal_VVR(mx1, mx0, -4);
    const HVX_VectorPair px23 = Q6_W_vdeal_VVR(mx3, mx2, -4);
    const HVX_Vector     mx01 = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(px01), Q6_V_hi_W(px01));
    const HVX_Vector     mx23 = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(px23), Q6_V_hi_W(px23));
    const HVX_VectorPair px8  = Q6_W_vdeal_VVR(mx23, mx01, -4);
    HVX_Vector mx = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(px8), Q6_V_hi_W(px8));
    mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vror_VR(mx, 8));
    mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vror_VR(mx, 4));

    const HVX_VectorPair pn01 = Q6_W_vdeal_VVR(mn1, mn0, -4);
    const HVX_VectorPair pn23 = Q6_W_vdeal_VVR(mn3, mn2, -4);
    const HVX_Vector     mn01 = Q6_Vsf_vmin_VsfVsf(Q6_V_lo_W(pn01), Q6_V_hi_W(pn01));
    const HVX_Vector     mn23 = Q6_Vsf_vmin_VsfVsf(Q6_V_lo_W(pn23), Q6_V_hi_W(pn23));
    const HVX_VectorPair pn8  = Q6_W_vdeal_VVR(mn23, mn01, -4);
    HVX_Vector mn = Q6_Vsf_vmin_VsfVsf(Q6_V_lo_W(pn8), Q6_V_hi_W(pn8));
    mn = Q6_Vsf_vmin_VsfVsf(mn, Q6_V_vror_VR(mn, 8));
    mn = Q6_Vsf_vmin_VsfVsf(mn, Q6_V_vror_VR(mn, 4));

    const HVX_VectorPred q_pos = Q6_Q_vcmp_gt_VsfVsf(hvx_vec_abs_f32(mx), hvx_vec_abs_f32(mn));
    return Q6_V_vmux_QVV(q_pos, mx, mn);
}

static inline HVX_Vector hvx_pack_q4_0_x4_f32(HVX_Vector vx0, HVX_Vector vx1, HVX_Vector vx2, HVX_Vector vx3,
                                              HVX_Vector vid0, HVX_Vector vid1, HVX_Vector vid2, HVX_Vector vid3,
                                              HVX_Vector v_8p5, HVX_Vector v_15, HVX_Vector zero) {
#if __HVX_ARCH__ >= 79
    const HVX_Vector vf0 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vx0, vid0), v_8p5), zero), v_15);
    const HVX_Vector vf1 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vx1, vid1), v_8p5), zero), v_15);
    const HVX_Vector vf2 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vx2, vid2), v_8p5), zero), v_15);
    const HVX_Vector vf3 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vx3, vid3), v_8p5), zero), v_15);
    const HVX_Vector q0  = Q6_Vw_equals_Vsf(vf0);
    const HVX_Vector q1  = Q6_Vw_equals_Vsf(vf1);
    const HVX_Vector q2  = Q6_Vw_equals_Vsf(vf2);
    const HVX_Vector q3  = Q6_Vw_equals_Vsf(vf3);
#else
    const HVX_Vector vf0 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vx0, vid0), v_8p5), zero), v_15);
    const HVX_Vector vf1 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vx1, vid1), v_8p5), zero), v_15);
    const HVX_Vector vf2 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vx2, vid2), v_8p5), zero), v_15);
    const HVX_Vector vf3 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vx3, vid3), v_8p5), zero), v_15);
    const HVX_Vector q0  = hvx_vec_truncate_f32(vf0);
    const HVX_Vector q1  = hvx_vec_truncate_f32(vf1);
    const HVX_Vector q2  = hvx_vec_truncate_f32(vf2);
    const HVX_Vector q3  = hvx_vec_truncate_f32(vf3);
#endif
    const HVX_Vector     q01_h = Q6_Vh_vpacke_VwVw(q1, q0);
    const HVX_Vector     q23_h = Q6_Vh_vpacke_VwVw(q3, q2);
    const HVX_Vector     q_u8  = Q6_Vb_vpacke_VhVh(q23_h, q01_h);
    const HVX_VectorPair split = Q6_W_vdeal_VVR(q_u8, q_u8, -16);
    return Q6_V_vor_VV(Q6_V_lo_W(split), Q6_Vh_vasl_VhR(Q6_V_hi_W(split), 4));
}

static inline void hvx_store_q8_0_x4(block_q8_0 * restrict dst, HVX_Vector vd_4, HVX_Vector vx_i8,
                                     HVX_Vector c_pack_qs, HVX_VectorPred q_d8) {
    hvx_vmemu(dst) = Q6_V_vmux_QVV(q_d8, vd_4, Q6_V_vdelta_VV(vx_i8, c_pack_qs));
    hvx_vec_store_u((uint8_t *) dst + 128, 8, Q6_V_vror_VR(vx_i8, 120));
}

// Coalesce 8 x 34B = 272B into 2 full 128B vector stores + 16B tail
static inline void hvx_store_q8_0_x8(block_q8_0 * restrict dst,
                                     HVX_Vector a0, HVX_Vector x0, HVX_Vector a1, HVX_Vector x1) {
    uint8_t * d = (uint8_t *) dst;
    hvx_vmemu(d + 0) = a0;
    const HVX_Vector a1_r = Q6_V_vror_VR(a1, 120);
    hvx_vmemu(d + 128) = Q6_V_vmux_QVV(Q6_Q_vsetq_R(8), Q6_V_vror_VR(x0, 120), a1_r);
    const HVX_Vector w2 = Q6_V_vmux_QVV(Q6_Q_vsetq_R(8), a1_r, Q6_V_vror_VR(x1, 112));
    hvx_vec_store_u(d + 256, 16, w2);
}

// Coalesce 16 x 34B = 544B into 4 full 128B vector stores + 32B tail
static inline void hvx_store_q8_0_x16(block_q8_0 * restrict dst,
                                      HVX_Vector a0, HVX_Vector x0, HVX_Vector a1, HVX_Vector x1,
                                      HVX_Vector a2, HVX_Vector x2, HVX_Vector a3, HVX_Vector x3) {
    uint8_t * d = (uint8_t *) dst;
    hvx_vmemu(d + 0) = a0;
    const HVX_Vector a1_r = Q6_V_vror_VR(a1, 120);
    hvx_vmemu(d + 128) = Q6_V_vmux_QVV(Q6_Q_vsetq_R(8), Q6_V_vror_VR(x0, 120), a1_r);
    const HVX_Vector m2   = Q6_V_vmux_QVV(Q6_Q_vsetq_R(8), a1_r, Q6_V_vror_VR(x1, 112));
    const HVX_Vector a2_r = Q6_V_vror_VR(a2, 112);
    hvx_vmemu(d + 256) = Q6_V_vmux_QVV(Q6_Q_vsetq_R(16), m2, a2_r);
    const HVX_Vector m3   = Q6_V_vmux_QVV(Q6_Q_vsetq_R(16), a2_r, Q6_V_vror_VR(x2, 104));
    const HVX_Vector a3_r = Q6_V_vror_VR(a3, 104);
    hvx_vmemu(d + 384) = Q6_V_vmux_QVV(Q6_Q_vsetq_R(24), m3, a3_r);
    const HVX_Vector w4   = Q6_V_vmux_QVV(Q6_Q_vsetq_R(24), a3_r, Q6_V_vror_VR(x3, 96));
    hvx_vec_store_u(d + 512, 32, w4);
}

static inline HVX_Vector hvx_fmt_q4_0_x4(HVX_Vector vd_4, HVX_Vector vq_pack,
                                         HVX_Vector c_pack_qs, HVX_Vector c_pack_d, HVX_VectorPred q_d4) {
    return Q6_V_vmux_QVV(q_d4, Q6_V_vdelta_VV(vd_4, c_pack_d), Q6_V_vdelta_VV(vq_pack, c_pack_qs));
}

static inline void hvx_store_q4_0_x4(block_q4_0 * restrict dst, HVX_Vector vd_4, HVX_Vector vq_pack,
                                     HVX_Vector c_pack_qs, HVX_Vector c_pack_d, HVX_VectorPred q_d4) {
    hvx_vec_store_u(dst, 72, hvx_fmt_q4_0_x4(vd_4, vq_pack, c_pack_qs, c_pack_d, q_d4));
}

// Coalesce 8 x 18B = 144B into 1 full 128B vector store + 16B tail
static inline void hvx_store_q4_0_x8(block_q4_0 * restrict dst, HVX_Vector o0, HVX_Vector o1) {
    uint8_t * d = (uint8_t *) dst;
    const HVX_Vector o1_r = Q6_V_vror_VR(o1, 56);
    hvx_vmemu(d + 0) = Q6_V_vmux_QVV(Q6_Q_vsetq_R(72), o0, o1_r);
    hvx_vec_store_u(d + 128, 16, o1_r);
}

// Coalesce 16 x 18B = 288B into 2 full 128B vector stores + 32B tail
static inline void hvx_store_q4_0_x16(block_q4_0 * restrict dst,
                                      HVX_Vector o0, HVX_Vector o1, HVX_Vector o2, HVX_Vector o3) {
    uint8_t * d = (uint8_t *) dst;
    const HVX_Vector o1_r  = Q6_V_vror_VR(o1, 56);
    hvx_vmemu(d + 0) = Q6_V_vmux_QVV(Q6_Q_vsetq_R(72), o0, o1_r);
    const HVX_Vector w1_01 = Q6_V_vmux_QVV(Q6_Q_vsetq_R(16), o1_r, Q6_V_vror_VR(o2, 112));
    const HVX_Vector o3_r  = Q6_V_vror_VR(o3, 40);
    hvx_vmemu(d + 128) = Q6_V_vmux_QVV(Q6_Q_vsetq_R(88), w1_01, o3_r);
    hvx_vec_store_u(d + 256, 32, o3_r);
}

static inline void hvx_store_q8_0_x2(block_q8_0 * restrict dst, HVX_Vector vd01_hf, HVX_Vector vx_i8) {
    // Pack 2 x 34B = 68B into one HVX vector and issue a single unaligned store
    const HVX_Vector b0    = Q6_V_vmux_QVV(Q6_Q_vsetq_R(2),  vd01_hf,                  Q6_V_vror_VR(vx_i8, 126));
    const HVX_Vector b1    = Q6_V_vmux_QVV(Q6_Q_vsetq_R(36), Q6_V_vror_VR(vd01_hf, 30), Q6_V_vror_VR(vx_i8, 124));
    const HVX_Vector v_out = Q6_V_vmux_QVV(Q6_Q_vsetq_R(34), b0, b1);

    hvx_vec_store_u(dst, 68, v_out);
}

static inline void hvx_store_q4_0_x2(block_q4_0 * restrict dst, HVX_Vector vd01_hf, HVX_Vector vq_pack) {
    // Pack 2 x 18B = 36B into one HVX vector and issue a single unaligned store
    const HVX_Vector b0    = Q6_V_vmux_QVV(Q6_Q_vsetq_R(2),  vd01_hf,                  Q6_V_vror_VR(vq_pack, 126));
    const HVX_Vector b1    = Q6_V_vmux_QVV(Q6_Q_vsetq_R(20), Q6_V_vror_VR(vd01_hf, 46), Q6_V_vror_VR(vq_pack, 124));
    const HVX_Vector v_out = Q6_V_vmux_QVV(Q6_Q_vsetq_R(18), b0, b1);

    hvx_vec_store_u(dst, 36, v_out);
}

static inline void hvx_quantize_q8_0_x16_store(block_q8_0 * restrict dst,
                                               HVX_Vector vx01, HVX_Vector vx23, HVX_Vector vx45, HVX_Vector vx67,
                                               HVX_Vector vx89, HVX_Vector vxab, HVX_Vector vxcd, HVX_Vector vxef,
                                               HVX_Vector inv127_hf, HVX_Vector c_repl16, HVX_Vector c_pack_qs, HVX_VectorPred q_d8) {
    const HVX_Vector vm07 = Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_vec_reduce_max_4x32_f16_raw(vx45, vx67),
                                                     hvx_vec_reduce_max_4x32_f16_raw(vx01, vx23), -16));
    const HVX_Vector vm8f = Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_vec_reduce_max_4x32_f16_raw(vxcd, vxef),
                                                     hvx_vec_reduce_max_4x32_f16_raw(vx89, vxab), -16));
    const HVX_Vector vm16  = Q6_V_lo_W(Q6_W_vdeal_VVR(vm8f, vm07, -8));
    const HVX_Vector vd16  = hvx_vec_mul_f16_f16(vm16, inv127_hf);
    const HVX_Vector vid16 = hvx_vec_inverse_even_f16(vd16, true);

    const HVX_Vector     vd16_b  = Q6_V_vdelta_VV(vd16, c_repl16);
    const HVX_Vector     vid16_b = Q6_V_vdelta_VV(vid16, c_repl16);
    const HVX_VectorPair vd8     = Q6_W_vshuff_VVR(vd16_b, vd16_b, -8);
    const HVX_VectorPair vid8    = Q6_W_vshuff_VVR(vid16_b, vid16_b, -8);

    const HVX_VectorPair vd_07  = Q6_W_vshuff_VVR(Q6_V_lo_W(vd8), Q6_V_lo_W(vd8), -16);
    const HVX_VectorPair vid_07 = Q6_W_vshuff_VVR(Q6_V_lo_W(vid8), Q6_V_lo_W(vid8), -16);
    const HVX_VectorPair vp03   = Q6_W_vshuff_VVR(Q6_V_lo_W(vid_07), Q6_V_lo_W(vid_07), -32);
    const HVX_VectorPair vp47   = Q6_W_vshuff_VVR(Q6_V_hi_W(vid_07), Q6_V_hi_W(vid_07), -32);
    const HVX_Vector x0 = Q6_Vb_vpack_VhVh_sat(
        hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vx23, Q6_V_hi_W(vp03))),
        hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vx01, Q6_V_lo_W(vp03))));
    const HVX_Vector a0 = Q6_V_vmux_QVV(q_d8, Q6_V_lo_W(vd_07), Q6_V_vdelta_VV(x0, c_pack_qs));
    const HVX_Vector x1 = Q6_Vb_vpack_VhVh_sat(
        hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vx67, Q6_V_hi_W(vp47))),
        hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vx45, Q6_V_lo_W(vp47))));
    const HVX_Vector a1 = Q6_V_vmux_QVV(q_d8, Q6_V_hi_W(vd_07), Q6_V_vdelta_VV(x1, c_pack_qs));

    const HVX_VectorPair vd_8f  = Q6_W_vshuff_VVR(Q6_V_hi_W(vd8), Q6_V_hi_W(vd8), -16);
    const HVX_VectorPair vid_8f = Q6_W_vshuff_VVR(Q6_V_hi_W(vid8), Q6_V_hi_W(vid8), -16);
    const HVX_VectorPair vp8b   = Q6_W_vshuff_VVR(Q6_V_lo_W(vid_8f), Q6_V_lo_W(vid_8f), -32);
    const HVX_VectorPair vpcf   = Q6_W_vshuff_VVR(Q6_V_hi_W(vid_8f), Q6_V_hi_W(vid_8f), -32);
    const HVX_Vector x2 = Q6_Vb_vpack_VhVh_sat(
        hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vxab, Q6_V_hi_W(vp8b))),
        hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vx89, Q6_V_lo_W(vp8b))));
    const HVX_Vector a2 = Q6_V_vmux_QVV(q_d8, Q6_V_lo_W(vd_8f), Q6_V_vdelta_VV(x2, c_pack_qs));
    const HVX_Vector x3 = Q6_Vb_vpack_VhVh_sat(
        hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vxef, Q6_V_hi_W(vpcf))),
        hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vxcd, Q6_V_lo_W(vpcf))));
    const HVX_Vector a3 = Q6_V_vmux_QVV(q_d8, Q6_V_hi_W(vd_8f), Q6_V_vdelta_VV(x3, c_pack_qs));

    hvx_store_q8_0_x16(dst, a0, x0, a1, x1, a2, x2, a3, x3);
}

static __attribute__((noinline, unused)) void hvx_quantize_row_q8_0_f32_x16(block_q8_0 * restrict dst, const float * restrict src_ptr, int nb16) {
    const HVX_Vector inv127_hf = Q6_Vh_vsplat_R(0x2008); // 1.0 / 127.0
    const HVX_Vector zero      = Q6_V_vzero();
    const HVX_Vector c_repl16  = hvx_vmem(hvx_repl_16x4_f16_vdelta);
    const HVX_Vector c_pack_qs = hvx_vmem(hvx_q8_pack_qs_vdelta);
    const HVX_VectorPred q_d8  = Q6_Q_vcmp_gt_VubVub(hvx_vmem(hvx_q8_d_mask_bytes), zero);
    for (int i = 0; i < nb16; i += 16) {
        const HVX_UVector * vx = (const HVX_UVector *) (src_ptr + i * QK8_0);
        hvx_quantize_q8_0_x16_store(&dst[i],
            hvx_vec_f32_to_f16(vx[0], vx[1]),   hvx_vec_f32_to_f16(vx[2], vx[3]),
            hvx_vec_f32_to_f16(vx[4], vx[5]),   hvx_vec_f32_to_f16(vx[6], vx[7]),
            hvx_vec_f32_to_f16(vx[8], vx[9]),   hvx_vec_f32_to_f16(vx[10], vx[11]),
            hvx_vec_f32_to_f16(vx[12], vx[13]), hvx_vec_f32_to_f16(vx[14], vx[15]),
            inv127_hf, c_repl16, c_pack_qs, q_d8);
    }
}

static __attribute__((noinline, unused)) void hvx_quantize_row_q8_0_f32_tail(block_q8_0 * restrict dst, const float * restrict src_ptr, int nb) {
    const HVX_Vector inv127_hf = Q6_Vh_vsplat_R(0x2008); // 1.0 / 127.0
    const HVX_Vector zero      = Q6_V_vzero();
    const HVX_Vector c_pack_qs = hvx_vmem(hvx_q8_pack_qs_vdelta);
    const HVX_VectorPred q_d8  = Q6_Q_vcmp_gt_VubVub(hvx_vmem(hvx_q8_d_mask_bytes), zero);

    int i = 0;
    if (i + 3 < nb) {
        const HVX_UVector * vx = (const HVX_UVector *) (src_ptr + i * QK8_0);
        const HVX_Vector vx01  = hvx_vec_f32_to_f16(vx[0], vx[1]);
        const HVX_Vector vx23  = hvx_vec_f32_to_f16(vx[2], vx[3]);
        const HVX_Vector c_repl4 = hvx_vmem(hvx_repl_4x16_f16_vdelta);
        const HVX_Vector vd_4  = hvx_vec_mul_f16_f16(hvx_vec_reduce_max_4x32_f16(vx01, vx23, c_repl4), inv127_hf);
        const HVX_Vector vid_4 = hvx_vec_inverse_f16(vd_4);
        const HVX_VectorPair vp = Q6_W_vshuff_VVR(vid_4, vid_4, -32);

        const HVX_Vector q01 = hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vx01, Q6_V_lo_W(vp)));
        const HVX_Vector q23 = hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vx23, Q6_V_hi_W(vp)));
        hvx_store_q8_0_x4(&dst[i], vd_4, Q6_Vb_vpack_VhVh_sat(q23, q01), c_pack_qs, q_d8);
        i += 4;
    }

    for (; i < nb; i++) {
        const float * block_src = src_ptr + i * QK8_0;
        HVX_Vector vx      = *(const HVX_UVector *) block_src;
        HVX_Vector vmax_sf = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx));

        HVX_Vector vmax_hf = hvx_vec_f32_to_f16(vmax_sf, zero);
        HVX_Vector vx_hf   = hvx_vec_f32_to_f16(vx, zero);

        HVX_Vector vd_hf     = hvx_vec_mul_f16_f16(vmax_hf, inv127_hf);
        HVX_Vector vd_inv_hf = hvx_vec_inverse_f16(vd_hf);
        vx_hf                = hvx_vec_mul_f16_f16(vx_hf, vd_inv_hf);

        HVX_Vector v_i16 = hvx_vec_i16_from_hf_rnd_sat(vx_hf);
        HVX_Vector v_i8  = Q6_Vb_vpack_VhVh_sat(zero, v_i16);

        hvx_vec_store_u(&dst[i].d, 2, vd_hf);
        hvx_vec_store_u(dst[i].qs, 32, v_i8);
    }
}

static inline void hvx_quantize_row_q8_0_f32(void * restrict dst_ptr, const float * restrict src_ptr, int n) {
    const int nb = n / QK8_0;
    block_q8_0 * dst = (block_q8_0 *) dst_ptr;
    int i = 0;
    if (nb >= 16) {
        const int n16 = nb & ~15;
        hvx_quantize_row_q8_0_f32_x16(dst, src_ptr, n16);
        i = n16;
        if (i == nb) {
            return;
        }
    }
    if (i + 7 < nb) {
        const HVX_Vector inv127_hf = Q6_Vh_vsplat_R(0x2008); // 1.0 / 127.0
        const HVX_Vector zero      = Q6_V_vzero();
        const HVX_Vector c_repl8   = hvx_vmem(hvx_repl_8x8_f16_vdelta);
        const HVX_Vector c_pack_qs = hvx_vmem(hvx_q8_pack_qs_vdelta);
        const HVX_VectorPred q_d8  = Q6_Q_vcmp_gt_VubVub(hvx_vmem(hvx_q8_d_mask_bytes), zero);
        const HVX_UVector * vx = (const HVX_UVector *) (src_ptr + i * QK8_0);
        const HVX_Vector vx01  = hvx_vec_f32_to_f16(vx[0], vx[1]);
        const HVX_Vector vx23  = hvx_vec_f32_to_f16(vx[2], vx[3]);
        const HVX_Vector vx45  = hvx_vec_f32_to_f16(vx[4], vx[5]);
        const HVX_Vector vx67  = hvx_vec_f32_to_f16(vx[6], vx[7]);

        const HVX_Vector vm8  = Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_vec_reduce_max_4x32_f16_raw(vx45, vx67),
                                                         hvx_vec_reduce_max_4x32_f16_raw(vx01, vx23), -16));
        const HVX_Vector vd8  = hvx_vec_mul_f16_f16(vm8, inv127_hf);
        const HVX_Vector vid8 = hvx_vec_inverse_even_f16(vd8, true);

        const HVX_Vector     vd8_b  = Q6_V_vdelta_VV(vd8, c_repl8);
        const HVX_Vector     vid8_b = Q6_V_vdelta_VV(vid8, c_repl8);
        const HVX_VectorPair vd_h   = Q6_W_vshuff_VVR(vd8_b, vd8_b, -16);
        const HVX_VectorPair vid_h  = Q6_W_vshuff_VVR(vid8_b, vid8_b, -16);
        const HVX_VectorPair vp03   = Q6_W_vshuff_VVR(Q6_V_lo_W(vid_h), Q6_V_lo_W(vid_h), -32);
        const HVX_VectorPair vp47   = Q6_W_vshuff_VVR(Q6_V_hi_W(vid_h), Q6_V_hi_W(vid_h), -32);

        const HVX_Vector q01 = hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vx01, Q6_V_lo_W(vp03)));
        const HVX_Vector q23 = hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vx23, Q6_V_hi_W(vp03)));
        const HVX_Vector x0  = Q6_Vb_vpack_VhVh_sat(q23, q01);
        const HVX_Vector a0  = Q6_V_vmux_QVV(q_d8, Q6_V_lo_W(vd_h), Q6_V_vdelta_VV(x0, c_pack_qs));

        const HVX_Vector q45 = hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vx45, Q6_V_lo_W(vp47)));
        const HVX_Vector q67 = hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vx67, Q6_V_hi_W(vp47)));
        const HVX_Vector x1  = Q6_Vb_vpack_VhVh_sat(q67, q45);
        const HVX_Vector a1  = Q6_V_vmux_QVV(q_d8, Q6_V_hi_W(vd_h), Q6_V_vdelta_VV(x1, c_pack_qs));

        hvx_store_q8_0_x8(&dst[i], a0, x0, a1, x1);
        i += 8;
    }
    if (i < nb) {
        hvx_quantize_row_q8_0_f32_tail(&dst[i], src_ptr + i * QK8_0, nb - i);
    }
}

static __attribute__((noinline, unused)) void hvx_quantize_row_q8_0_f16_x16(block_q8_0 * restrict dst, const __fp16 * restrict src_ptr, int nb16) {
    const HVX_Vector inv127_hf = Q6_Vh_vsplat_R(0x2008); // 1.0 / 127.0
    const HVX_Vector zero      = Q6_V_vzero();
    const HVX_Vector c_repl16  = hvx_vmem(hvx_repl_16x4_f16_vdelta);
    const HVX_Vector c_pack_qs = hvx_vmem(hvx_q8_pack_qs_vdelta);
    const HVX_VectorPred q_d8  = Q6_Q_vcmp_gt_VubVub(hvx_vmem(hvx_q8_d_mask_bytes), zero);
    for (int i = 0; i < nb16; i += 16) {
        const HVX_UVector * vsrc = (const HVX_UVector *) (src_ptr + i * QK8_0);
        hvx_quantize_q8_0_x16_store(&dst[i],
            vsrc[0], vsrc[1], vsrc[2], vsrc[3], vsrc[4], vsrc[5], vsrc[6], vsrc[7],
            inv127_hf, c_repl16, c_pack_qs, q_d8);
    }
}

static __attribute__((noinline, unused)) void hvx_quantize_row_q8_0_f16_tail(block_q8_0 * restrict dst, const __fp16 * restrict src_ptr, int nb) {
    const HVX_Vector inv127_hf = Q6_Vh_vsplat_R(0x2008); // 1.0 / 127.0
    const HVX_Vector zero      = Q6_V_vzero();
    const HVX_Vector c_pack_qs = hvx_vmem(hvx_q8_pack_qs_vdelta);
    const HVX_VectorPred q_d8  = Q6_Q_vcmp_gt_VubVub(hvx_vmem(hvx_q8_d_mask_bytes), zero);

    int i = 0;
    if (i + 3 < nb) {
        const HVX_UVector * vsrc = (const HVX_UVector *) (src_ptr + i * QK8_0);
        const HVX_Vector vx01 = vsrc[0];
        const HVX_Vector vx23 = vsrc[1];
        const HVX_Vector c_repl4 = hvx_vmem(hvx_repl_4x16_f16_vdelta);
        const HVX_Vector vd_4 = hvx_vec_mul_f16_f16(hvx_vec_reduce_max_4x32_f16(vx01, vx23, c_repl4), inv127_hf);
        const HVX_Vector vid_4 = hvx_vec_inverse_f16(vd_4);
        const HVX_VectorPair vp = Q6_W_vshuff_VVR(vid_4, vid_4, -32);

        const HVX_Vector q01 = hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vx01, Q6_V_lo_W(vp)));
        const HVX_Vector q23 = hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vx23, Q6_V_hi_W(vp)));
        hvx_store_q8_0_x4(&dst[i], vd_4, Q6_Vb_vpack_VhVh_sat(q23, q01), c_pack_qs, q_d8);
        i += 4;
    }

    if (i + 1 < nb) {
        HVX_Vector vx01_hf     = *(const HVX_UVector *) (src_ptr + i * QK8_0);
        HVX_Vector vmax01_hf   = hvx_vec_reduce_max_32_f16(hvx_vec_abs_f16(vx01_hf));
        HVX_Vector vd01_hf     = hvx_vec_mul_f16_f16(vmax01_hf, inv127_hf);
        HVX_Vector vd01_inv_hf = hvx_vec_inverse_f16(vd01_hf);
        vx01_hf                = hvx_vec_mul_f16_f16(vx01_hf, vd01_inv_hf);
        HVX_Vector vx01_i16    = hvx_vec_i16_from_hf_rnd_sat(vx01_hf);
        HVX_Vector vx_i8       = Q6_Vb_vpack_VhVh_sat(zero, vx01_i16);

        hvx_store_q8_0_x2(&dst[i], vd01_hf, vx_i8);
        i += 2;
    }

    for (; i < nb; i++) {
        const __fp16 * block_src = src_ptr + i * QK8_0;
        HVX_Vector vx_hf   = *(const HVX_UVector *) block_src;
        HVX_Vector vmax_hf = hvx_vec_reduce_max_32_f16(hvx_vec_abs_f16(vx_hf));

        HVX_Vector vd_hf     = hvx_vec_mul_f16_f16(vmax_hf, inv127_hf);
        HVX_Vector vd_inv_hf = hvx_vec_inverse_f16(vd_hf);
        vx_hf                = hvx_vec_mul_f16_f16(vx_hf, vd_inv_hf);

        HVX_Vector v_i16 = hvx_vec_i16_from_hf_rnd_sat(vx_hf);
        HVX_Vector v_i8  = Q6_Vb_vpack_VhVh_sat(zero, v_i16);

        hvx_vec_store_u(&dst[i].d, 2, vd_hf);
        hvx_vec_store_u(dst[i].qs, 32, v_i8);
    }
}

static inline void hvx_quantize_row_q8_0_f16(void * restrict dst_ptr, const __fp16 * restrict src_ptr, int n) {
    const int nb = n / QK8_0;
    block_q8_0 * dst = (block_q8_0 *) dst_ptr;
    int i = 0;
    if (nb >= 16) {
        const int n16 = nb & ~15;
        hvx_quantize_row_q8_0_f16_x16(dst, src_ptr, n16);
        i = n16;
        if (i == nb) {
            return;
        }
    }
    if (i + 7 < nb) {
        const HVX_Vector inv127_hf = Q6_Vh_vsplat_R(0x2008); // 1.0 / 127.0
        const HVX_Vector zero      = Q6_V_vzero();
        const HVX_Vector c_repl8   = hvx_vmem(hvx_repl_8x8_f16_vdelta);
        const HVX_Vector c_pack_qs = hvx_vmem(hvx_q8_pack_qs_vdelta);
        const HVX_VectorPred q_d8  = Q6_Q_vcmp_gt_VubVub(hvx_vmem(hvx_q8_d_mask_bytes), zero);
        const HVX_UVector * vsrc = (const HVX_UVector *) (src_ptr + i * QK8_0);
        const HVX_Vector vx01 = vsrc[0];
        const HVX_Vector vx23 = vsrc[1];
        const HVX_Vector vx45 = vsrc[2];
        const HVX_Vector vx67 = vsrc[3];

        const HVX_Vector vm8  = Q6_V_lo_W(Q6_W_vdeal_VVR(hvx_vec_reduce_max_4x32_f16_raw(vx45, vx67),
                                                         hvx_vec_reduce_max_4x32_f16_raw(vx01, vx23), -16));
        const HVX_Vector vd8  = hvx_vec_mul_f16_f16(vm8, inv127_hf);
        const HVX_Vector vid8 = hvx_vec_inverse_even_f16(vd8, true);

        const HVX_Vector     vd8_b  = Q6_V_vdelta_VV(vd8, c_repl8);
        const HVX_Vector     vid8_b = Q6_V_vdelta_VV(vid8, c_repl8);
        const HVX_VectorPair vd_h   = Q6_W_vshuff_VVR(vd8_b, vd8_b, -16);
        const HVX_VectorPair vid_h  = Q6_W_vshuff_VVR(vid8_b, vid8_b, -16);
        const HVX_VectorPair vp03   = Q6_W_vshuff_VVR(Q6_V_lo_W(vid_h), Q6_V_lo_W(vid_h), -32);
        const HVX_VectorPair vp47   = Q6_W_vshuff_VVR(Q6_V_hi_W(vid_h), Q6_V_hi_W(vid_h), -32);

        const HVX_Vector q01 = hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vx01, Q6_V_lo_W(vp03)));
        const HVX_Vector q23 = hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vx23, Q6_V_hi_W(vp03)));
        const HVX_Vector x0  = Q6_Vb_vpack_VhVh_sat(q23, q01);
        const HVX_Vector a0  = Q6_V_vmux_QVV(q_d8, Q6_V_lo_W(vd_h), Q6_V_vdelta_VV(x0, c_pack_qs));

        const HVX_Vector q45 = hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vx45, Q6_V_lo_W(vp47)));
        const HVX_Vector q67 = hvx_vec_i16_from_hf_rnd_sat(hvx_vec_mul_f16_f16(vx67, Q6_V_hi_W(vp47)));
        const HVX_Vector x1  = Q6_Vb_vpack_VhVh_sat(q67, q45);
        const HVX_Vector a1  = Q6_V_vmux_QVV(q_d8, Q6_V_hi_W(vd_h), Q6_V_vdelta_VV(x1, c_pack_qs));

        hvx_store_q8_0_x8(&dst[i], a0, x0, a1, x1);
        i += 8;
    }
    if (i < nb) {
        hvx_quantize_row_q8_0_f16_tail(&dst[i], src_ptr + i * QK8_0, nb - i);
    }
}

// vrdelta/vdelta control tables for 4-block Q8_0 (136 B) and Q4_0 (72 B) dequantization
static const uint8_t __attribute__((aligned(128))) hvx_q8_0_qs_vrdelta[128] = {
    0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x0a, 0x0a, 0x02, 0x02, 0x06, 0x06, 0x02, 0x02, 0x16, 0x16,
    0x02, 0x02, 0x06, 0x06, 0x02, 0x02, 0x0e, 0x0e, 0x02, 0x02, 0x06, 0x06, 0x02, 0x02, 0x2e, 0x2e,
    0x04, 0x04, 0x06, 0x06, 0x08, 0x08, 0x0c, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x14, 0x14, 0x1c, 0x1c,
    0x04, 0x04, 0x04, 0x04, 0x0c, 0x0c, 0x0c, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x4c, 0x4c, 0x5c, 0x5c,
    0x04, 0x04, 0x08, 0x08, 0x0e, 0x0e, 0x0c, 0x0c, 0x06, 0x06, 0x12, 0x12, 0x1e, 0x1e, 0x1a, 0x1a,
    0x06, 0x06, 0x0a, 0x0a, 0x0e, 0x0e, 0x0a, 0x0a, 0x06, 0x06, 0x2a, 0x2a, 0x3e, 0x3e, 0x3a, 0x3a,
    0x0a, 0x0a, 0x0a, 0x0a, 0x0c, 0x0c, 0x0a, 0x0a, 0x10, 0x10, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18,
    0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x18, 0x18, 0x38, 0x38, 0x38, 0x38,
};

static const uint8_t __attribute__((aligned(128))) hvx_q8_0_s01_vdelta[128] = {
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x20, 0x20, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02,
    0x02, 0x02, 0x20, 0x20, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04,
    0x02, 0x02, 0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04,
    0x02, 0x02, 0x40, 0x40, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04,
    0x02, 0x02, 0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02, 0x04, 0x04,
};

static const uint8_t __attribute__((aligned(128))) hvx_q8_0_s23_vdelta[128] = {
    0x04, 0x04, 0x02, 0x02, 0x40, 0x40, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02,
    0x04, 0x04, 0x02, 0x02, 0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02,
    0x04, 0x04, 0x02, 0x02, 0x20, 0x20, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02,
    0x04, 0x04, 0x02, 0x02, 0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08, 0x02, 0x02,
    0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x20, 0x20, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08,
    0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08,
    0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08,
    0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x10, 0x10, 0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x08, 0x08,
};

static inline void hvx_dequantize_row_flat_q8_0_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const uint32_t nb        = n / QK8_0;
    const uint8_t * src_base = (const uint8_t *) src_ptr;
    const HVX_Vector c_qs    = hvx_vmem(hvx_q8_0_qs_vrdelta);
    const HVX_Vector c_s01   = hvx_vmem(hvx_q8_0_s01_vdelta);
    const HVX_Vector c_s23   = hvx_vmem(hvx_q8_0_s23_vdelta);
    const HVX_VectorPred q120 = Q6_Q_vsetq_R(120);

    uint32_t i = 0;
    for (; i + 3 < nb; i += 4) {
        const uint8_t * s   = src_base + (size_t) i * sizeof(block_q8_0);
        const HVX_Vector v0 = *(const HVX_UVector *) s;
        const HVX_Vector v1 = *(const HVX_UVector *) (s + VLEN);
        const HVX_Vector qs = Q6_V_vmux_QVV(q120, Q6_V_vrdelta_VV(v0, c_qs), Q6_V_vror_VR(v1, 8));

        const HVX_VectorPair d01  = hvx_vec_f16_to_f32(Q6_V_vdelta_VV(v0, c_s01));
        const HVX_VectorPair d23  = hvx_vec_f16_to_f32(Q6_V_vdelta_VV(v0, c_s23));
        const HVX_VectorPair qh   = Q6_Wh_vunpack_Vb(qs);
        const HVX_VectorPair qw01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(qh));
        const HVX_VectorPair qw23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(qh));

        float * d = dst_ptr + (size_t) i * QK8_0;
        hvx_vmem(d +  0) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(qw01)), Q6_V_lo_W(d01));
        hvx_vmem(d + 32) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(qw01)), Q6_V_hi_W(d01));
        hvx_vmem(d + 64) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(qw23)), Q6_V_lo_W(d23));
        hvx_vmem(d + 96) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(qw23)), Q6_V_hi_W(d23));
    }

    const block_q8_0 * src = (const block_q8_0 *) src_ptr;
    for (; i < nb; i++) {
        HVX_Vector vd_f16 = Q6_Vh_vsplat_R(*(const int16_t *) &src[i].d);
        HVX_Vector vd     = Q6_V_lo_W(hvx_vec_f16_to_f32(vd_f16));
        HVX_Vector vq_i8  = *(const HVX_UVector *) src[i].qs;
        HVX_Vector v_i32  = Q6_V_lo_W(Q6_Ww_vunpack_Vh(Q6_V_lo_W(Q6_Wh_vunpack_Vb(vq_i8))));
        hvx_vmem(dst_ptr + i * QK8_0) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(v_i32), vd);
    }
}

static inline HVX_VectorPair hvx_dequant_q8_0_x4_f16(HVX_Vector v0, HVX_Vector v1,
                                                     HVX_Vector c_qs, HVX_Vector c_s01, HVX_Vector c_s23,
                                                     HVX_VectorPred q120) {
    const HVX_Vector     qs    = Q6_V_vmux_QVV(q120, Q6_V_vrdelta_VV(v0, c_qs), Q6_V_vror_VR(v1, 8));
    const HVX_Vector     s01   = Q6_V_vdelta_VV(v0, c_s01);
    const HVX_Vector     s23   = Q6_V_vdelta_VV(v0, c_s23);
    const HVX_VectorPair qh    = Q6_Wh_vunpack_Vb(qs);
    const HVX_Vector     res01 = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_lo_W(qh)), s01);
    const HVX_Vector     res23 = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vh(Q6_V_hi_W(qh)), s23);
    return Q6_W_vcombine_VV(res23, res01);
}

static __attribute__((noinline)) void hvx_dequantize_row_flat_q8_0_f16_u(__fp16 * dst_ptr, const void * src_ptr, int32_t nb) {
    const uint8_t * src_base = (const uint8_t *) src_ptr;
    const HVX_Vector c_qs    = hvx_vmem(hvx_q8_0_qs_vrdelta);
    const HVX_Vector c_s01   = hvx_vmem(hvx_q8_0_s01_vdelta);
    const HVX_Vector c_s23   = hvx_vmem(hvx_q8_0_s23_vdelta);
    const HVX_VectorPred q120 = Q6_Q_vsetq_R(120);

    const int32_t n_full = nb / 4;
    const int32_t rem    = nb & 3;

    if (rem > 0) {
        const uint8_t * s   = src_base + n_full * 4 * sizeof(block_q8_0);
        __fp16 *        d   = dst_ptr + n_full * 4 * QK8_0;
        const HVX_Vector v0 = *(const HVX_UVector *) s;
        const HVX_VectorPair res = hvx_dequant_q8_0_x4_f16(v0, Q6_V_vzero(), c_qs, c_s01, c_s23, q120);
        if (rem == 3) {
            hvx_vec_store_u(d + 64, 64, Q6_V_hi_W(res));
            hvx_vmemu(d + 0) = Q6_V_lo_W(res);
        } else if (rem == 2) {
            hvx_vmemu(d + 0) = Q6_V_lo_W(res);
        } else {
            hvx_vec_store_u(d + 0, 64, Q6_V_lo_W(res));
        }
    }

    for (int32_t g = n_full - 1; g >= 0; --g) {
        const uint8_t * s   = src_base + g * 4 * sizeof(block_q8_0);
        __fp16 *        d   = dst_ptr + g * 4 * QK8_0;
        const HVX_Vector v0 = *(const HVX_UVector *) s;
        const HVX_Vector v1 = *(const HVX_UVector *) (s + VLEN);
        const HVX_VectorPair res = hvx_dequant_q8_0_x4_f16(v0, v1, c_qs, c_s01, c_s23, q120);
        hvx_vmemu(d + 64) = Q6_V_hi_W(res);
        hvx_vmemu(d + 0)  = Q6_V_lo_W(res);
    }
}

// Q8_0 row to f16 (supports in-place dst_ptr == src_ptr), 4 blocks (128 values) per step backwards.
static inline void hvx_dequantize_row_flat_q8_0_f16(__fp16 * dst_ptr, const void * src_ptr, uint32_t n) {
    const int32_t nb = (int32_t) (n / QK8_0);
    if (nb <= 0) {
        return;
    }

    if (!hex_is_aligned(dst_ptr, 128)) {
        hvx_dequantize_row_flat_q8_0_f16_u(dst_ptr, src_ptr, nb);
        return;
    }

    const uint8_t * src_base = (const uint8_t *) src_ptr;
    const HVX_Vector c_qs    = hvx_vmem(hvx_q8_0_qs_vrdelta);
    const HVX_Vector c_s01   = hvx_vmem(hvx_q8_0_s01_vdelta);
    const HVX_Vector c_s23   = hvx_vmem(hvx_q8_0_s23_vdelta);
    const HVX_VectorPred q120 = Q6_Q_vsetq_R(120);
    const HVX_VectorPred q64  = Q6_Q_vsetq_R(64);

    const int32_t n_full = nb / 4;
    const int32_t rem    = nb & 3;

    if (rem > 0) {
        const uint8_t * s   = src_base + n_full * 4 * sizeof(block_q8_0);
        __fp16 *        d   = dst_ptr + n_full * 4 * QK8_0;
        const HVX_Vector v0 = *(const HVX_UVector *) s;
        const HVX_VectorPair res = hvx_dequant_q8_0_x4_f16(v0, Q6_V_vzero(), c_qs, c_s01, c_s23, q120);
        if (rem == 3) {
            Q6_vmem_QRIV(q64, (HVX_Vector *) (d + 64), Q6_V_hi_W(res));
            hvx_vmem(d + 0) = Q6_V_lo_W(res);
        } else if (rem == 2) {
            hvx_vmem(d + 0) = Q6_V_lo_W(res);
        } else {
            Q6_vmem_QRIV(q64, (HVX_Vector *) (d + 0), Q6_V_lo_W(res));
        }
    }

    for (int32_t g = n_full - 1; g >= 0; --g) {
        const uint8_t * s   = src_base + g * 4 * sizeof(block_q8_0);
        __fp16 *        d   = dst_ptr + g * 4 * QK8_0;
        const HVX_Vector v0 = *(const HVX_UVector *) s;
        const HVX_Vector v1 = *(const HVX_UVector *) (s + VLEN);
        const HVX_VectorPair res = hvx_dequant_q8_0_x4_f16(v0, v1, c_qs, c_s01, c_s23, q120);
        hvx_vmem(d + 64) = Q6_V_hi_W(res);
        hvx_vmem(d + 0)  = Q6_V_lo_W(res);
    }
}

static inline void hvx_quantize_q4_0_x8_f32_store(block_q4_0 * restrict dst,
                                                  HVX_Vector vx0, HVX_Vector vx1, HVX_Vector vx2, HVX_Vector vx3,
                                                  HVX_Vector vx4, HVX_Vector vx5, HVX_Vector vx6, HVX_Vector vx7,
                                                  HVX_Vector v_neg_inv8, HVX_Vector v_8p5, HVX_Vector v_15, HVX_Vector zero,
                                                  HVX_Vector c_pack_qs, HVX_Vector c_pack_d, HVX_VectorPred q_d4) {
    const HVX_Vector vs8    = hvx_vec_reduce_sgnmax_8x32_f32_raw(vx0, vx1, vx2, vx3, vx4, vx5, vx6, vx7);
    const HVX_Vector vd8    = hvx_vec_mul_f32_f32(vs8, v_neg_inv8);
    const HVX_Vector vid8   = hvx_vec_inv_signed_f32(vd8);
    const HVX_Vector vd8_hf = hvx_vec_f32_to_f16(vd8, zero);
    const HVX_Vector vd_sh  = Q6_V_lo_W(Q6_W_vshuff_VVR(vd8_hf, vd8_hf, -8));

    const HVX_Vector o0 = hvx_fmt_q4_0_x4(
        vd_sh,
        hvx_pack_q4_0_x4_f32(vx0, vx1, vx2, vx3,
                             Q6_V_vsplat_R(Q6_R_vextract_VR(vid8, 0)),
                             Q6_V_vsplat_R(Q6_R_vextract_VR(vid8, 16)),
                             Q6_V_vsplat_R(Q6_R_vextract_VR(vid8, 32)),
                             Q6_V_vsplat_R(Q6_R_vextract_VR(vid8, 48)),
                             v_8p5, v_15, zero),
        c_pack_qs, c_pack_d, q_d4);
    const HVX_Vector o1 = hvx_fmt_q4_0_x4(
        Q6_V_vror_VR(vd_sh, 64),
        hvx_pack_q4_0_x4_f32(vx4, vx5, vx6, vx7,
                             Q6_V_vsplat_R(Q6_R_vextract_VR(vid8, 64)),
                             Q6_V_vsplat_R(Q6_R_vextract_VR(vid8, 80)),
                             Q6_V_vsplat_R(Q6_R_vextract_VR(vid8, 96)),
                             Q6_V_vsplat_R(Q6_R_vextract_VR(vid8, 112)),
                             v_8p5, v_15, zero),
        c_pack_qs, c_pack_d, q_d4);
    hvx_store_q4_0_x8(dst, o0, o1);
}

static inline void hvx_quantize_q4_0_x4_f32_store(block_q4_0 * restrict dst,
                                                  HVX_Vector vx0, HVX_Vector vx1, HVX_Vector vx2, HVX_Vector vx3,
                                                  HVX_Vector v_neg_inv8, HVX_Vector v_8p5, HVX_Vector v_15, HVX_Vector zero,
                                                  HVX_Vector c_pack_qs, HVX_Vector c_pack_d, HVX_VectorPred q_d4) {
    const HVX_Vector vs4   = hvx_vec_reduce_sgnmax_4x32_f32_raw(vx0, vx1, vx2, vx3);
    const HVX_Vector vd4   = hvx_vec_mul_f32_f32(vs4, v_neg_inv8);
    const HVX_Vector vid4  = hvx_vec_inv_signed_f32(vd4);
    const HVX_Vector vd_hf = hvx_vec_f32_to_f16(vd4, zero);

    const HVX_Vector vq_pack = hvx_pack_q4_0_x4_f32(
        vx0, vx1, vx2, vx3,
        Q6_V_vsplat_R(Q6_R_vextract_VR(vid4, 0)),
        Q6_V_vsplat_R(Q6_R_vextract_VR(vid4, 32)),
        Q6_V_vsplat_R(Q6_R_vextract_VR(vid4, 64)),
        Q6_V_vsplat_R(Q6_R_vextract_VR(vid4, 96)),
        v_8p5, v_15, zero);
    hvx_store_q4_0_x4(dst, vd_hf, vq_pack, c_pack_qs, c_pack_d, q_d4);
}

static inline void hvx_quantize_q4_0_x1_f32_store(block_q4_0 * restrict dst, HVX_Vector vx,
                                                  HVX_Vector v_neg_inv8, HVX_Vector v_8p5, HVX_Vector v_15, HVX_Vector zero) {
    const HVX_Vector     mx    = hvx_vec_reduce_max_f32(vx);
    const HVX_Vector     mn    = hvx_vec_neg_f32(hvx_vec_reduce_max_f32(hvx_vec_neg_f32(vx)));
    const HVX_VectorPred q_pos = Q6_Q_vcmp_gt_VsfVsf(hvx_vec_abs_f32(mx), hvx_vec_abs_f32(mn));
    const HVX_Vector     vsgn  = Q6_V_vmux_QVV(q_pos, mx, mn);
    const HVX_Vector     vd    = hvx_vec_mul_f32_f32(vsgn, v_neg_inv8);
    const HVX_Vector     vid   = hvx_vec_inv_signed_f32(vd);
#if __HVX_ARCH__ >= 79
    const HVX_Vector     vf    = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vx, vid), v_8p5), zero), v_15);
    const HVX_Vector     q0    = Q6_Vw_equals_Vsf(vf);
#else
    const HVX_Vector     vf    = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vx, vid), v_8p5), zero), v_15);
    const HVX_Vector     q0    = hvx_vec_truncate_f32(vf);
#endif
    const HVX_Vector     q_h     = Q6_Vh_vpacke_VwVw(zero, q0);
    const HVX_Vector     q_u8    = Q6_Vb_vpacke_VhVh(zero, q_h);
    const HVX_Vector     vq_pack = Q6_V_vor_VV(q_u8, Q6_Vh_vasl_VhR(Q6_V_vror_VR(q_u8, 16), 4));
    const HVX_Vector     vd_hf   = hvx_vec_f32_to_f16(vd, zero);

    hvx_vec_store_u(&dst->d, 2, vd_hf);
    hvx_vec_store_u(dst->qs, 16, vq_pack);
}

static __attribute__((noinline, unused)) void hvx_quantize_row_q4_0_f32_x8(block_q4_0 * restrict dst, const float * restrict src_ptr, int nb8) {
    const HVX_Vector     zero       = Q6_V_vzero();
    const HVX_Vector     v_neg_inv8 = hvx_vec_splat_f32(-0.125f);
    const HVX_Vector     v_8p5      = hvx_vec_splat_f32(8.5f);
    const HVX_Vector     v_15       = hvx_vec_splat_f32(15.0f);
    const HVX_Vector     c_pack_qs  = hvx_vmem(hvx_q4_pack_qs_vdelta);
    const HVX_Vector     c_pack_d   = hvx_vmem(hvx_q4_pack_d4_f32_vdelta);
    const HVX_VectorPred q_d4       = Q6_Q_vcmp_gt_VubVub(hvx_vmem(hvx_q4_d_mask_bytes), zero);

    #pragma clang loop unroll(disable)
    for (int i = 0; i < nb8; i += 8) {
        const HVX_UVector * vx = (const HVX_UVector *) (src_ptr + i * QK4_0);
        hvx_quantize_q4_0_x8_f32_store(&dst[i],
            vx[0], vx[1], vx[2], vx[3], vx[4], vx[5], vx[6], vx[7],
            v_neg_inv8, v_8p5, v_15, zero, c_pack_qs, c_pack_d, q_d4);
    }
}

static __attribute__((noinline, unused)) void hvx_quantize_row_q4_0_f32_tail(block_q4_0 * restrict dst, const float * restrict src_ptr, int nb) {
    const HVX_Vector     zero       = Q6_V_vzero();
    const HVX_Vector     v_neg_inv8 = hvx_vec_splat_f32(-0.125f);
    const HVX_Vector     v_8p5      = hvx_vec_splat_f32(8.5f);
    const HVX_Vector     v_15       = hvx_vec_splat_f32(15.0f);
    const HVX_Vector     c_pack_qs  = hvx_vmem(hvx_q4_pack_qs_vdelta);
    const HVX_Vector     c_pack_d   = hvx_vmem(hvx_q4_pack_d4_f32_vdelta);
    const HVX_VectorPred q_d4       = Q6_Q_vcmp_gt_VubVub(hvx_vmem(hvx_q4_d_mask_bytes), zero);

    int i = 0;
    if (i + 3 < nb) {
        const HVX_UVector * vx = (const HVX_UVector *) (src_ptr + i * QK4_0);
        hvx_quantize_q4_0_x4_f32_store(&dst[i], vx[0], vx[1], vx[2], vx[3],
                                       v_neg_inv8, v_8p5, v_15, zero, c_pack_qs, c_pack_d, q_d4);
        i += 4;
    }
    for (; i < nb; i++) {
        hvx_quantize_q4_0_x1_f32_store(&dst[i], *(const HVX_UVector *) (src_ptr + i * QK4_0),
                                       v_neg_inv8, v_8p5, v_15, zero);
    }
}

static inline void hvx_quantize_row_q4_0_f32(void * restrict dst_ptr, const float * restrict src_ptr, int n) {
    const int nb = n / QK4_0;
    block_q4_0 * dst = (block_q4_0 *) dst_ptr;
    int i = 0;
    if (nb >= 8) {
        const int n8 = nb & ~7;
        hvx_quantize_row_q4_0_f32_x8(dst, src_ptr, n8);
        i = n8;
        if (i == nb) {
            return;
        }
    }
    hvx_quantize_row_q4_0_f32_tail(&dst[i], src_ptr + i * QK4_0, nb - i);
}

static __attribute__((noinline, unused)) void hvx_quantize_row_q4_0_f16_x8(block_q4_0 * restrict dst, const __fp16 * restrict src_ptr, int nb8) {
    const HVX_Vector     zero       = Q6_V_vzero();
    const HVX_Vector     v_neg_inv8 = hvx_vec_splat_f32(-0.125f);
    const HVX_Vector     v_8p5      = hvx_vec_splat_f32(8.5f);
    const HVX_Vector     v_15       = hvx_vec_splat_f32(15.0f);
    const HVX_Vector     c_pack_qs  = hvx_vmem(hvx_q4_pack_qs_vdelta);
    const HVX_Vector     c_pack_d   = hvx_vmem(hvx_q4_pack_d4_f32_vdelta);
    const HVX_VectorPred q_d4       = Q6_Q_vcmp_gt_VubVub(hvx_vmem(hvx_q4_d_mask_bytes), zero);

    #pragma clang loop unroll(disable)
    for (int i = 0; i < nb8; i += 8) {
        const HVX_UVector * vsrc = (const HVX_UVector *) (src_ptr + i * QK4_0);
        const HVX_VectorPair p01 = hvx_vec_f16_to_f32(vsrc[0]);
        const HVX_VectorPair p23 = hvx_vec_f16_to_f32(vsrc[1]);
        const HVX_VectorPair p45 = hvx_vec_f16_to_f32(vsrc[2]);
        const HVX_VectorPair p67 = hvx_vec_f16_to_f32(vsrc[3]);
        hvx_quantize_q4_0_x8_f32_store(&dst[i],
            Q6_V_lo_W(p01), Q6_V_hi_W(p01), Q6_V_lo_W(p23), Q6_V_hi_W(p23),
            Q6_V_lo_W(p45), Q6_V_hi_W(p45), Q6_V_lo_W(p67), Q6_V_hi_W(p67),
            v_neg_inv8, v_8p5, v_15, zero, c_pack_qs, c_pack_d, q_d4);
    }
}

static __attribute__((noinline, unused)) void hvx_quantize_row_q4_0_f16_tail(block_q4_0 * restrict dst, const __fp16 * restrict src_ptr, int nb) {
    const HVX_Vector     zero       = Q6_V_vzero();
    const HVX_Vector     v_neg_inv8 = hvx_vec_splat_f32(-0.125f);
    const HVX_Vector     v_8p5      = hvx_vec_splat_f32(8.5f);
    const HVX_Vector     v_15       = hvx_vec_splat_f32(15.0f);
    const HVX_Vector     c_pack_qs  = hvx_vmem(hvx_q4_pack_qs_vdelta);
    const HVX_Vector     c_pack_d   = hvx_vmem(hvx_q4_pack_d4_f32_vdelta);
    const HVX_VectorPred q_d4       = Q6_Q_vcmp_gt_VubVub(hvx_vmem(hvx_q4_d_mask_bytes), zero);

    int i = 0;
    if (i + 3 < nb) {
        const HVX_UVector * vsrc = (const HVX_UVector *) (src_ptr + i * QK4_0);
        const HVX_VectorPair p01 = hvx_vec_f16_to_f32(vsrc[0]);
        const HVX_VectorPair p23 = hvx_vec_f16_to_f32(vsrc[1]);
        hvx_quantize_q4_0_x4_f32_store(&dst[i],
            Q6_V_lo_W(p01), Q6_V_hi_W(p01), Q6_V_lo_W(p23), Q6_V_hi_W(p23),
            v_neg_inv8, v_8p5, v_15, zero, c_pack_qs, c_pack_d, q_d4);
        i += 4;
    }
    for (; i < nb; i++) {
        const HVX_VectorPair p = hvx_vec_f16_to_f32(*(const HVX_UVector *) (src_ptr + i * QK4_0));
        hvx_quantize_q4_0_x1_f32_store(&dst[i], Q6_V_lo_W(p), v_neg_inv8, v_8p5, v_15, zero);
    }
}

static inline void hvx_quantize_row_q4_0_f16(void * restrict dst_ptr, const __fp16 * restrict src_ptr, int n) {
    const int nb = n / QK4_0;
    block_q4_0 * dst = (block_q4_0 *) dst_ptr;
    int i = 0;
    if (nb >= 8) {
        const int n8 = nb & ~7;
        hvx_quantize_row_q4_0_f16_x8(dst, src_ptr, n8);
        i = n8;
        if (i == nb) {
            return;
        }
    }
    hvx_quantize_row_q4_0_f16_tail(&dst[i], src_ptr + i * QK4_0, nb - i);
}

static const uint8_t __attribute__((aligned(128))) hvx_q4_0_qs_vrdelta[128] = {
    0x02, 0x02, 0x04, 0x04, 0x02, 0x02, 0x0a, 0x0a, 0x02, 0x02, 0x06, 0x06, 0x02, 0x02, 0x16, 0x16,
    0x04, 0x04, 0x06, 0x06, 0x08, 0x08, 0x0c, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x24, 0x24, 0x2c, 0x2c,
    0x04, 0x04, 0x08, 0x08, 0x0e, 0x0e, 0x0c, 0x0c, 0x06, 0x06, 0x12, 0x12, 0x1e, 0x1e, 0x1a, 0x1a,
    0x0a, 0x0a, 0x0a, 0x0a, 0x0c, 0x0c, 0x0a, 0x0a, 0x40, 0x40, 0x48, 0x48, 0x58, 0x58, 0x58, 0x58,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
};

// Single-vdelta 4-block scale broadcast for vlut16 even/odd lane order:
// [d0 x16, d1 x16, d2 x16, d3 x16] from block_q4_0 offsets 0, 18, 36, 54.
static const uint8_t __attribute__((aligned(128))) hvx_q4_0_s0123_vdelta[128] = {
    0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x06, 0x06, 0x08, 0x08, 0x0a, 0x0a, 0x0c, 0x0c, 0x0e, 0x0e,
    0x10, 0x10, 0x12, 0x12, 0x14, 0x14, 0x16, 0x16, 0x18, 0x18, 0x1a, 0x1a, 0x1c, 0x1c, 0x1e, 0x1e,
    0x32, 0x32, 0x30, 0x30, 0x36, 0x36, 0x34, 0x34, 0x3a, 0x3a, 0x38, 0x38, 0x3e, 0x3e, 0x3c, 0x3c,
    0x22, 0x22, 0x20, 0x20, 0x26, 0x26, 0x24, 0x24, 0x2a, 0x2a, 0x28, 0x28, 0x2e, 0x2e, 0x2c, 0x2c,
    0x64, 0x64, 0x66, 0x66, 0x60, 0x60, 0x62, 0x62, 0x6c, 0x6c, 0x6e, 0x6e, 0x68, 0x68, 0x6a, 0x6a,
    0x74, 0x74, 0x76, 0x76, 0x70, 0x70, 0x72, 0x72, 0x7c, 0x7c, 0x7e, 0x7e, 0x78, 0x78, 0x7a, 0x7a,
    0x56, 0x56, 0x54, 0x54, 0x52, 0x52, 0x50, 0x50, 0x5e, 0x5e, 0x5c, 0x5c, 0x5a, 0x5a, 0x58, 0x58,
    0x46, 0x46, 0x44, 0x44, 0x42, 0x42, 0x40, 0x40, 0x4e, 0x4e, 0x4c, 0x4c, 0x4a, 0x4a, 0x48, 0x48,
};

static const __fp16 __attribute__((aligned(128))) hvx_q4_0_to_fp16_lut[64] = {
    -8, 0, -7, 0, -6, 0, -5, 0, -4, 0, -3, 0, -2, 0, -1, 0,
     0, 0,  1, 0,  2, 0,  3, 0,  4, 0,  5, 0,  6, 0,  7, 0,
};

static inline HVX_VectorPair hvx_dequant_q4_0_x4_f16(HVX_Vector v0,
                                                     HVX_Vector c_qs, HVX_Vector c_s0123, HVX_Vector v_lut) {
    const HVX_Vector     v0f   = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector     v_raw = Q6_V_vrdelta_VV(v0, c_qs);
    const HVX_Vector     v_lo  = Q6_V_vand_VV(v_raw, v0f);
    const HVX_Vector     v_hi  = Q6_Vub_vlsr_VubR(v_raw, 4);
    const HVX_Vector     qs    = Q6_V_lo_W(Q6_W_vshuff_VVR(v_hi, v_lo, -16));
    const HVX_Vector     s0123 = Q6_V_vdelta_VV(v0, c_s0123);
    const HVX_VectorPair fh_eo = Q6_Wh_vlut16_VbVhR(qs, v_lut, 0);
    const HVX_Vector     r_ev  = hvx_vec_mul_f16_f16(Q6_V_lo_W(fh_eo), s0123);
    const HVX_Vector     r_od  = hvx_vec_mul_f16_f16(Q6_V_hi_W(fh_eo), s0123);
    return Q6_W_vshuff_VVR(r_od, r_ev, -2);
}

// Q4_0 row to f16 (supports in-place dst_ptr == src_ptr), 4 blocks (128 values) per step backwards.
static inline void hvx_dequantize_row_flat_q4_0_f16(__fp16 * dst_ptr, const void * src_ptr, uint32_t n) {
    const int32_t nb = (int32_t) (n / QK4_0);
    if (nb <= 0) {
        return;
    }

    const uint8_t * src_base = (const uint8_t *) src_ptr;
    const HVX_Vector c_qs    = hvx_vmem(hvx_q4_0_qs_vrdelta);
    const HVX_Vector c_s0123 = hvx_vmem(hvx_q4_0_s0123_vdelta);
    const HVX_Vector v_lut   = hvx_vmem(hvx_q4_0_to_fp16_lut);
    const HVX_VectorPred q64 = Q6_Q_vsetq_R(64);
    const bool aligned       = hex_is_aligned(dst_ptr, 128);

    const int32_t n_quads = nb / 4;
    const int32_t rem     = nb & 3;
    if (rem > 0) {
        const uint8_t *      s   = src_base + n_quads * 4 * sizeof(block_q4_0);
        __fp16 *             d   = dst_ptr + n_quads * 4 * QK4_0;
        const HVX_Vector     v0  = *(const HVX_UVector *) s;
        const HVX_VectorPair res = hvx_dequant_q4_0_x4_f16(v0, c_qs, c_s0123, v_lut);
        if (rem == 3) {
            if (aligned) {
                Q6_vmem_QRIV(q64, (HVX_Vector *) (d + 64), Q6_V_hi_W(res));
                hvx_vmem(d + 0) = Q6_V_lo_W(res);
            } else {
                hvx_vec_store_u(d + 64, 64, Q6_V_hi_W(res));
                hvx_vmemu(d + 0) = Q6_V_lo_W(res);
            }
        } else if (rem == 2) {
            if (aligned) {
                hvx_vmem(d + 0) = Q6_V_lo_W(res);
            } else {
                hvx_vmemu(d + 0) = Q6_V_lo_W(res);
            }
        } else {
            if (aligned) {
                Q6_vmem_QRIV(q64, (HVX_Vector *) (d + 0), Q6_V_lo_W(res));
            } else {
                hvx_vec_store_u(d + 0, 64, Q6_V_lo_W(res));
            }
        }
    }

    for (int32_t g = n_quads - 1; g >= 0; --g) {
        const uint8_t *      s   = src_base + g * 4 * sizeof(block_q4_0);
        __fp16 *             d   = dst_ptr + g * 4 * QK4_0;
        const HVX_Vector     v0  = *(const HVX_UVector *) s;
        const HVX_VectorPair res = hvx_dequant_q4_0_x4_f16(v0, c_qs, c_s0123, v_lut);
        if (aligned) {
            hvx_vmem(d + 64) = Q6_V_hi_W(res);
            hvx_vmem(d + 0)  = Q6_V_lo_W(res);
        } else {
            hvx_vmemu(d + 64) = Q6_V_hi_W(res);
            hvx_vmemu(d + 0)  = Q6_V_lo_W(res);
        }
    }
}

static inline void hvx_dequantize_row_flat_f16_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const uint32_t nvec64 = n / VLEN_FP16;
    const uint32_t rem    = n % VLEN_FP16;
    const _Float16 * src  = (const _Float16 *) src_ptr;

    for (uint32_t i = 0; i < nvec64; i++) {
        HVX_VectorPair vp_f32 = hvx_vec_f16_to_f32(*(const HVX_UVector *) (src + i * VLEN_FP16));
        hvx_vmem(dst_ptr + i * VLEN_FP16 + 0)  = Q6_V_lo_W(vp_f32);
        hvx_vmem(dst_ptr + i * VLEN_FP16 + 32) = Q6_V_hi_W(vp_f32);
    }

    if (rem) {
        HVX_VectorPair vp_f32 = hvx_vec_f16_to_f32(*(const HVX_UVector *) (src + nvec64 * VLEN_FP16));
        float * d = dst_ptr + nvec64 * VLEN_FP16;
        if (rem >= VLEN_FP32) {
            hvx_vmem(d) = Q6_V_lo_W(vp_f32);
            if (rem > VLEN_FP32) {
                hvx_vec_store_a(d + VLEN_FP32, (rem - VLEN_FP32) * sizeof(float), Q6_V_hi_W(vp_f32));
            }
        } else {
            hvx_vec_store_a(d, rem * sizeof(float), Q6_V_lo_W(vp_f32));
        }
    }
}

static inline void hvx_dequantize_row_flat_bf16_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const uint32_t nvec64 = n / VLEN_FP16;
    const uint32_t rem    = n % VLEN_FP16;
    const uint16_t * src  = (const uint16_t *) src_ptr;

    for (uint32_t i = 0; i < nvec64; i++) {
        HVX_VectorPair p = Q6_Ww_vunpack_Vh(*(const HVX_UVector *) (src + i * VLEN_FP16));
        hvx_vmem(dst_ptr + i * VLEN_FP16 + 0)  = Q6_Vw_vasl_VwR(Q6_V_lo_W(p), 16);
        hvx_vmem(dst_ptr + i * VLEN_FP16 + 32) = Q6_Vw_vasl_VwR(Q6_V_hi_W(p), 16);
    }

    if (rem) {
        HVX_VectorPair p = Q6_Ww_vunpack_Vh(*(const HVX_UVector *) (src + nvec64 * VLEN_FP16));
        float * d = dst_ptr + nvec64 * VLEN_FP16;
        if (rem >= VLEN_FP32) {
            hvx_vmem(d) = Q6_Vw_vasl_VwR(Q6_V_lo_W(p), 16);
            if (rem > VLEN_FP32) {
                hvx_vec_store_a(d + VLEN_FP32, (rem - VLEN_FP32) * sizeof(float), Q6_Vw_vasl_VwR(Q6_V_hi_W(p), 16));
            }
        } else {
            hvx_vec_store_a(d, rem * sizeof(float), Q6_Vw_vasl_VwR(Q6_V_lo_W(p), 16));
        }
    }
}

static inline void hvx_dequantize_row_flat_q1_0_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    static const uint32_t __attribute__((aligned(128))) bit_mask[32] = {
        1u <<  0, 1u <<  1, 1u <<  2, 1u <<  3, 1u <<  4, 1u <<  5, 1u <<  6, 1u <<  7,
        1u <<  8, 1u <<  9, 1u << 10, 1u << 11, 1u << 12, 1u << 13, 1u << 14, 1u << 15,
        1u << 16, 1u << 17, 1u << 18, 1u << 19, 1u << 20, 1u << 21, 1u << 22, 1u << 23,
        1u << 24, 1u << 25, 1u << 26, 1u << 27, 1u << 28, 1u << 29, 1u << 30, 1u << 31,
    };
    const uint32_t nb        = n / QK1_0;
    const uint8_t * src_base = (const uint8_t *) src_ptr;
    const HVX_Vector c_qs    = hvx_vmem(hvx_q4_0_qs_vrdelta);
    const HVX_Vector c_s0123 = hvx_vmem(hvx_q4_0_s0123_vdelta);
    const HVX_Vector v_bit_mask = *(const HVX_Vector *) bit_mask;
    const HVX_Vector v_zero     = Q6_V_vzero();
    const HVX_Vector v_sign_bit = Q6_V_vsplat_R(0x80000000);

    uint32_t i = 0;
    for (; i + 7 < nb; i += 4) {
        const uint8_t *  s     = src_base + (size_t) i * sizeof(block_q1_0);
        const HVX_Vector v_in  = *(const HVX_UVector *) s;
        HVX_Vector       v_cur = Q6_V_vrdelta_VV(v_in, c_qs);

        const HVX_Vector     s0123 = Q6_V_vdelta_VV(v_in, c_s0123);
        const HVX_VectorPair s_lh  = Q6_W_vshuff_VVR(s0123, s0123, -32);
        const HVX_VectorPair d01   = hvx_vec_f16_to_f32(Q6_V_lo_W(s_lh));
        const HVX_VectorPair d23   = hvx_vec_f16_to_f32(Q6_V_hi_W(s_lh));

        HVX_Vector ds[4] = { Q6_V_lo_W(d01), Q6_V_hi_W(d01), Q6_V_lo_W(d23), Q6_V_hi_W(d23) };
        float * d = dst_ptr + (size_t) i * QK1_0;

        #pragma unroll
        for (int b = 0; b < 4; b++) {
            HVX_Vector vd     = ds[b];
            HVX_Vector neg_vd = Q6_V_vxor_VV(vd, v_sign_bit);
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                HVX_Vector v_bits = hvx_vec_repl_u32(v_cur);
                v_cur = Q6_V_vror_VR(v_cur, 4);
                HVX_VectorPred q_zero = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v_bits, v_bit_mask), v_zero);
                hvx_vmem(d + b * QK1_0 + q * 32) = Q6_V_vmux_QVV(q_zero, neg_vd, vd);
            }
        }
    }

    const block_q1_0 * src = (const block_q1_0 *) src_ptr;
    for (; i < nb; i++) {
        HVX_Vector vd_f16 = Q6_Vh_vsplat_R(*(const int16_t *) &src[i].d);
        HVX_Vector vd     = Q6_V_lo_W(hvx_vec_f16_to_f32(vd_f16));
        HVX_Vector neg_vd = Q6_V_vxor_VV(vd, v_sign_bit);
        HVX_Vector v_qs   = *(const HVX_UVector *) src[i].qs;

        float * block_dst = dst_ptr + (size_t) i * QK1_0;
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            HVX_Vector v_bits = hvx_vec_repl_u32(q == 0 ? v_qs : Q6_V_vror_VR(v_qs, 4 * q));
            HVX_VectorPred q_zero = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v_bits, v_bit_mask), v_zero);
            hvx_vmem(block_dst + q * 32) = Q6_V_vmux_QVV(q_zero, neg_vd, vd);
        }
    }
}

static inline void hvx_dequantize_row_flat_q2_0_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const uint32_t nb        = n / QK2_0;
    const uint8_t * src_base = (const uint8_t *) src_ptr;
    const HVX_Vector c_qs    = hvx_vmem(hvx_q4_0_qs_vrdelta);
    const HVX_Vector c_s0123 = hvx_vmem(hvx_q4_0_s0123_vdelta);
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_one   = Q6_Vb_vsplat_R(1);

    uint32_t i = 0;
    for (; i + 7 < nb; i += 4) {
        const uint8_t *  s     = src_base + (size_t) i * sizeof(block_q2_0);
        const HVX_Vector v_in  = *(const HVX_UVector *) s;
        const HVX_Vector v_raw = Q6_V_vrdelta_VV(v_in, c_qs);

        const HVX_Vector w0 = Q6_V_vand_VV(v_raw, mask_03);
        const HVX_Vector w1 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_raw, 2), mask_03);
        const HVX_Vector w2 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_raw, 4), mask_03);
        const HVX_Vector w3 = Q6_Vub_vlsr_VubR(v_raw, 6);

        const HVX_Vector     v01  = Q6_V_lo_W(Q6_W_vshuff_VVR(w1, w0, -1));
        const HVX_Vector     v23  = Q6_V_lo_W(Q6_W_vshuff_VVR(w3, w2, -1));
        const HVX_VectorPair pall = Q6_W_vshuff_VVR(v23, v01, -2);
        const HVX_Vector     q01b = Q6_Vb_vsub_VbVb(Q6_V_lo_W(pall), v_one);
        const HVX_Vector     q23b = Q6_Vb_vsub_VbVb(Q6_V_hi_W(pall), v_one);

        const HVX_Vector     s0123 = Q6_V_vdelta_VV(v_in, c_s0123);
        const HVX_VectorPair s_lh  = Q6_W_vshuff_VVR(s0123, s0123, -32);
        const HVX_VectorPair d01   = hvx_vec_f16_to_f32(Q6_V_lo_W(s_lh));
        const HVX_VectorPair d23   = hvx_vec_f16_to_f32(Q6_V_hi_W(s_lh));

        const HVX_VectorPair q01h = Q6_Wh_vunpack_Vb(q01b);
        const HVX_VectorPair q23h = Q6_Wh_vunpack_Vb(q23b);
        const HVX_VectorPair q0w  = Q6_Ww_vunpack_Vh(Q6_V_lo_W(q01h));
        const HVX_VectorPair q1w  = Q6_Ww_vunpack_Vh(Q6_V_hi_W(q01h));
        const HVX_VectorPair q2w  = Q6_Ww_vunpack_Vh(Q6_V_lo_W(q23h));
        const HVX_VectorPair q3w  = Q6_Ww_vunpack_Vh(Q6_V_hi_W(q23h));

        const HVX_Vector d0 = Q6_V_lo_W(d01);
        const HVX_Vector d1 = Q6_V_hi_W(d01);
        const HVX_Vector d2 = Q6_V_lo_W(d23);
        const HVX_Vector d3 = Q6_V_hi_W(d23);

        float * d = dst_ptr + (size_t) i * QK2_0;
        hvx_vmem(d +   0) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(q0w)), d0);
        hvx_vmem(d +  32) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(q0w)), d0);
        hvx_vmem(d +  64) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(q1w)), d1);
        hvx_vmem(d +  96) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(q1w)), d1);
        hvx_vmem(d + 128) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(q2w)), d2);
        hvx_vmem(d + 160) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(q2w)), d2);
        hvx_vmem(d + 192) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(q3w)), d3);
        hvx_vmem(d + 224) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(q3w)), d3);
    }

    const block_q2_0 * src = (const block_q2_0 *) src_ptr;
    for (; i < nb; i++) {
        HVX_Vector vd_f16 = Q6_Vh_vsplat_R(*(const int16_t *) &src[i].d);
        HVX_Vector vd     = Q6_V_lo_W(hvx_vec_f16_to_f32(vd_f16));

        HVX_Vector vq  = *(const HVX_UVector *) src[i].qs;
        HVX_Vector v0  = Q6_V_vand_VV(vq, mask_03);
        HVX_Vector v1  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(vq, 2), mask_03);
        HVX_Vector v2  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(vq, 4), mask_03);
        HVX_Vector v3  = Q6_Vub_vlsr_VubR(vq, 6);

        HVX_Vector v01 = Q6_V_lo_W(Q6_W_vshuff_VVR(v1, v0, -1));
        HVX_Vector v23 = Q6_V_lo_W(Q6_W_vshuff_VVR(v3, v2, -1));
        HVX_Vector v64 = Q6_Vb_vsub_VbVb(Q6_V_lo_W(Q6_W_vshuff_VVR(v23, v01, -2)), v_one);

        HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(v64);
        HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));

        float * block_dst = dst_ptr + (size_t) i * QK2_0;
        hvx_vmem(block_dst + 0)  = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), vd);
        hvx_vmem(block_dst + 32) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(p32)), vd);
    }
}

static inline void hvx_dequantize_row_flat_q4_0_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const uint32_t nb        = n / QK4_0;
    const uint8_t * src_base = (const uint8_t *) src_ptr;
    const HVX_Vector c_qs    = hvx_vmem(hvx_q4_0_qs_vrdelta);
    const HVX_Vector c_s0123 = hvx_vmem(hvx_q4_0_s0123_vdelta);
    const HVX_Vector v0f     = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_eight = Q6_Vb_vsplat_R(8);

    uint32_t i = 0;
    for (; i + 3 < nb; i += 4) {
        const uint8_t *  s     = src_base + (size_t) i * sizeof(block_q4_0);
        const HVX_Vector v0    = *(const HVX_UVector *) s;
        const HVX_Vector v_raw = Q6_V_vrdelta_VV(v0, c_qs);
        const HVX_Vector v_lo  = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(v_raw, v0f), v_eight);
        const HVX_Vector v_hi  = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(v_raw, 4), v_eight);
        const HVX_Vector qs    = Q6_V_lo_W(Q6_W_vshuff_VVR(v_hi, v_lo, -16));

        const HVX_Vector     s0123 = Q6_V_vdelta_VV(v0, c_s0123);
        const HVX_VectorPair s_lh  = Q6_W_vshuff_VVR(s0123, s0123, -32);
        const HVX_VectorPair d01   = hvx_vec_f16_to_f32(Q6_V_lo_W(s_lh));
        const HVX_VectorPair d23   = hvx_vec_f16_to_f32(Q6_V_hi_W(s_lh));

        const HVX_VectorPair qh   = Q6_Wh_vunpack_Vb(qs);
        const HVX_VectorPair qw01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(qh));
        const HVX_VectorPair qw23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(qh));

        float * d = dst_ptr + (size_t) i * QK4_0;
        hvx_vmem(d +  0) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(qw01)), Q6_V_lo_W(d01));
        hvx_vmem(d + 32) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(qw01)), Q6_V_hi_W(d01));
        hvx_vmem(d + 64) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(qw23)), Q6_V_lo_W(d23));
        hvx_vmem(d + 96) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(qw23)), Q6_V_hi_W(d23));
    }

    if (i < nb) {
        const block_q4_0 * src = (const block_q4_0 *) src_ptr;
        const HVX_VectorPred q16 = Q6_Q_vsetq_R(16);
        const HVX_Vector v_zero  = Q6_V_vzero();
        for (; i < nb; i++) {
            HVX_Vector vd_f16 = Q6_Vh_vsplat_R(*(const int16_t *) &src[i].d);
            HVX_Vector vd     = Q6_V_lo_W(hvx_vec_f16_to_f32(vd_f16));
            HVX_Vector vq     = *(const HVX_UVector *) src[i].qs;
            HVX_Vector v_lo   = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq, v0f), v_eight);
            HVX_Vector v_hi   = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq, 4), v_eight);
            HVX_Vector v32    = Q6_V_vmux_QVV(q16, v_lo, Q6_V_vlalign_VVR(v_hi, v_zero, 16));
            HVX_Vector v_i32  = Q6_V_lo_W(Q6_Ww_vunpack_Vh(Q6_V_lo_W(Q6_Wh_vunpack_Vb(v32))));
            hvx_vmem(dst_ptr + i * QK4_0) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(v_i32), vd);
        }
    }
}

static inline HVX_Vector hvx_dequant_k_scale_sub_f32(HVX_Vector v_i32, HVX_Vector vd, HVX_Vector vm) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_i32), vd), vm));
}

#if __HVX_ARCH__ >= 85
// Unpack 8 K-quant scales and 8 mins into 8x-replicated fp32 vector pairs in HVX (dual permute pipes on v85).
static inline void hvx_dequant_k_emit_all_f32(float * restrict y, HVX_VectorPair lo_16, HVX_VectorPair hi_16,
                                              int16_t d_h16, int16_t m_h16, const uint8_t * sc) {
    uint32_t w0, w1, w2;
    memcpy(&w0, sc + 0, 4);
    memcpy(&w1, sc + 4, 4);
    memcpy(&w2, sc + 8, 4);

    const uint32_t s03 = w0 & 0x3F3F3F3Fu;
    const uint32_t s47 = (w2 & 0x0F0F0F0Fu) | ((w0 >> 2) & 0x30303030u);
    const uint32_t m03 = w1 & 0x3F3F3F3Fu;
    const uint32_t m47 = ((w2 >> 4) & 0x0F0F0F0Fu) | ((w1 >> 2) & 0x30303030u);

    const HVX_Vector v_s8   = Q6_V_vmux_QVV(Q6_Q_vsetq_R(4),  Q6_V_vsplat_R(s03), Q6_V_vsplat_R(s47));
    const HVX_Vector v_m8   = Q6_V_vmux_QVV(Q6_Q_vsetq_R(12), Q6_V_vsplat_R(m03), Q6_V_vsplat_R(m47));
    const HVX_Vector v_sm16 = Q6_V_vmux_QVV(Q6_Q_vsetq_R(8),  v_s8, v_m8);
    const HVX_Vector v_sm_w = Q6_V_lo_W(Q6_Ww_vunpack_Vh(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(v_sm16))));

    const HVX_Vector v_ddm_hf = Q6_V_vmux_QVV(Q6_Q_vsetq_R(32), Q6_Vh_vsplat_R(d_h16), Q6_Vh_vsplat_R(m_h16));
    const HVX_Vector v_ddm_f  = Q6_V_lo_W(hvx_vec_f16_to_f32_shuff(v_ddm_hf));

    const HVX_Vector     v_sm_f = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(v_sm_w), v_ddm_f);
    const HVX_Vector     sm_x2  = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sm_f, v_sm_f, -4));
    const HVX_VectorPair sm_x4  = Q6_W_vshuff_VVR(sm_x2, sm_x2, -8);
    const HVX_VectorPair d_x8   = Q6_W_vshuff_VVR(Q6_V_lo_W(sm_x4), Q6_V_lo_W(sm_x4), -16);
    const HVX_VectorPair m_x8   = Q6_W_vshuff_VVR(Q6_V_hi_W(sm_x4), Q6_V_hi_W(sm_x4), -16);

    const HVX_VectorPair lo_01   = Q6_Ww_vunpack_Vh(Q6_V_lo_W(lo_16));
    const HVX_VectorPair hi_01   = Q6_Ww_vunpack_Vh(Q6_V_lo_W(hi_16));
    const HVX_VectorPair d03_x16 = Q6_W_vshuff_VVR(Q6_V_lo_W(d_x8), Q6_V_lo_W(d_x8), -32);
    const HVX_VectorPair m03_x16 = Q6_W_vshuff_VVR(Q6_V_lo_W(m_x8), Q6_V_lo_W(m_x8), -32);
    const HVX_VectorPair d01     = Q6_W_vshuff_VVR(Q6_V_lo_W(d03_x16), Q6_V_lo_W(d03_x16), -64);
    const HVX_VectorPair m01     = Q6_W_vshuff_VVR(Q6_V_lo_W(m03_x16), Q6_V_lo_W(m03_x16), -64);
    hvx_vmem(y +   0) = hvx_dequant_k_scale_sub_f32(Q6_V_lo_W(lo_01), Q6_V_lo_W(d01), Q6_V_lo_W(m01));
    hvx_vmem(y +  32) = hvx_dequant_k_scale_sub_f32(Q6_V_lo_W(hi_01), Q6_V_hi_W(d01), Q6_V_hi_W(m01));

    const HVX_VectorPair d23 = Q6_W_vshuff_VVR(Q6_V_hi_W(d03_x16), Q6_V_hi_W(d03_x16), -64);
    const HVX_VectorPair m23 = Q6_W_vshuff_VVR(Q6_V_hi_W(m03_x16), Q6_V_hi_W(m03_x16), -64);
    hvx_vmem(y +  64) = hvx_dequant_k_scale_sub_f32(Q6_V_hi_W(lo_01), Q6_V_lo_W(d23), Q6_V_lo_W(m23));
    hvx_vmem(y +  96) = hvx_dequant_k_scale_sub_f32(Q6_V_hi_W(hi_01), Q6_V_hi_W(d23), Q6_V_hi_W(m23));

    const HVX_VectorPair lo_23   = Q6_Ww_vunpack_Vh(Q6_V_hi_W(lo_16));
    const HVX_VectorPair hi_23   = Q6_Ww_vunpack_Vh(Q6_V_hi_W(hi_16));
    const HVX_VectorPair d47_x16 = Q6_W_vshuff_VVR(Q6_V_hi_W(d_x8), Q6_V_hi_W(d_x8), -32);
    const HVX_VectorPair m47_x16 = Q6_W_vshuff_VVR(Q6_V_hi_W(m_x8), Q6_V_hi_W(m_x8), -32);
    const HVX_VectorPair d45     = Q6_W_vshuff_VVR(Q6_V_lo_W(d47_x16), Q6_V_lo_W(d47_x16), -64);
    const HVX_VectorPair m45     = Q6_W_vshuff_VVR(Q6_V_lo_W(m47_x16), Q6_V_lo_W(m47_x16), -64);
    hvx_vmem(y + 128) = hvx_dequant_k_scale_sub_f32(Q6_V_lo_W(lo_23), Q6_V_lo_W(d45), Q6_V_lo_W(m45));
    hvx_vmem(y + 160) = hvx_dequant_k_scale_sub_f32(Q6_V_lo_W(hi_23), Q6_V_hi_W(d45), Q6_V_hi_W(m45));

    const HVX_VectorPair d67 = Q6_W_vshuff_VVR(Q6_V_hi_W(d47_x16), Q6_V_hi_W(d47_x16), -64);
    const HVX_VectorPair m67 = Q6_W_vshuff_VVR(Q6_V_hi_W(m47_x16), Q6_V_hi_W(m47_x16), -64);
    hvx_vmem(y + 192) = hvx_dequant_k_scale_sub_f32(Q6_V_hi_W(lo_23), Q6_V_lo_W(d67), Q6_V_lo_W(m67));
    hvx_vmem(y + 224) = hvx_dequant_k_scale_sub_f32(Q6_V_hi_W(hi_23), Q6_V_hi_W(d67), Q6_V_hi_W(m67));
}
#else
// Pre-v85 permute unit bottlenecks on 16 vshuffs; use inline fp16->fp32 + scalar scale splats instead.
static inline float hvx_fp16_to_fp32_inline(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t bits;
    if (__builtin_expect((e - 1u) < 30u, 1)) {
        bits = s | ((e + 112u) << 23) | (m << 13);
    } else if (e == 0u) {
        if (m == 0u) {
            bits = s;
        } else {
            const uint32_t lz = (uint32_t) __builtin_clz(m) - 21u;
            bits = s | ((113u - lz) << 23) | ((m << (lz + 13u)) & 0x007FFFFFu);
        }
    } else {
        bits = s | 0x7F800000u | (m << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline void hvx_dequant_k_emit_all_f32(float * restrict y, HVX_VectorPair lo_16, HVX_VectorPair hi_16,
                                              int16_t d_h16, int16_t m_h16, const uint8_t * sc) {
    const float d   = hvx_fp16_to_fp32_inline((uint16_t) d_h16);
    const float min = hvx_fp16_to_fp32_inline((uint16_t) m_h16);

    uint32_t w0, w1, w2;
    memcpy(&w0, sc + 0, 4);
    memcpy(&w1, sc + 4, 4);
    memcpy(&w2, sc + 8, 4);

    const uint32_t s03 = w0 & 0x3F3F3F3Fu;
    const uint32_t s47 = (w2 & 0x0F0F0F0Fu) | ((w0 >> 2) & 0x30303030u);
    const uint32_t m03 = w1 & 0x3F3F3F3Fu;
    const uint32_t m47 = ((w2 >> 4) & 0x0F0F0F0Fu) | ((w1 >> 2) & 0x30303030u);

    const HVX_VectorPair lo_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(lo_16));
    const HVX_VectorPair hi_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(hi_16));
    hvx_vmem(y +   0) = hvx_dequant_k_scale_sub_f32(Q6_V_lo_W(lo_01), hvx_vec_splat_f32(d * ((s03 >>  0) & 0xFFu)), hvx_vec_splat_f32(min * ((m03 >>  0) & 0xFFu)));
    hvx_vmem(y +  32) = hvx_dequant_k_scale_sub_f32(Q6_V_lo_W(hi_01), hvx_vec_splat_f32(d * ((s03 >>  8) & 0xFFu)), hvx_vec_splat_f32(min * ((m03 >>  8) & 0xFFu)));
    hvx_vmem(y +  64) = hvx_dequant_k_scale_sub_f32(Q6_V_hi_W(lo_01), hvx_vec_splat_f32(d * ((s03 >> 16) & 0xFFu)), hvx_vec_splat_f32(min * ((m03 >> 16) & 0xFFu)));
    hvx_vmem(y +  96) = hvx_dequant_k_scale_sub_f32(Q6_V_hi_W(hi_01), hvx_vec_splat_f32(d * ((s03 >> 24) & 0xFFu)), hvx_vec_splat_f32(min * ((m03 >> 24) & 0xFFu)));

    const HVX_VectorPair lo_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(lo_16));
    const HVX_VectorPair hi_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(hi_16));
    hvx_vmem(y + 128) = hvx_dequant_k_scale_sub_f32(Q6_V_lo_W(lo_23), hvx_vec_splat_f32(d * ((s47 >>  0) & 0xFFu)), hvx_vec_splat_f32(min * ((m47 >>  0) & 0xFFu)));
    hvx_vmem(y + 160) = hvx_dequant_k_scale_sub_f32(Q6_V_lo_W(hi_23), hvx_vec_splat_f32(d * ((s47 >>  8) & 0xFFu)), hvx_vec_splat_f32(min * ((m47 >>  8) & 0xFFu)));
    hvx_vmem(y + 192) = hvx_dequant_k_scale_sub_f32(Q6_V_hi_W(lo_23), hvx_vec_splat_f32(d * ((s47 >> 16) & 0xFFu)), hvx_vec_splat_f32(min * ((m47 >> 16) & 0xFFu)));
    hvx_vmem(y + 224) = hvx_dequant_k_scale_sub_f32(Q6_V_hi_W(hi_23), hvx_vec_splat_f32(d * ((s47 >> 24) & 0xFFu)), hvx_vec_splat_f32(min * ((m47 >> 24) & 0xFFu)));
}
#endif

static inline void hvx_dequantize_row_flat_q4_k_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const int          nb      = n / QK_K;
    const block_q4_K * src     = (const block_q4_K *) src_ptr;
    const HVX_Vector   mask_0f = Q6_Vb_vsplat_R(0x0F);

    _Pragma("clang loop unroll(disable)")
    for (int i = 0; i < nb; i++) {
        const HVX_Vector     v_qs  = *(const HVX_UVector *) src[i].qs;
        const HVX_VectorPair lo_16 = Q6_Wuh_vunpack_Vub(Q6_V_vand_VV(v_qs, mask_0f));
        const HVX_VectorPair hi_16 = Q6_Wuh_vunpack_Vub(Q6_Vub_vlsr_VubR(v_qs, 4));

        hvx_dequant_k_emit_all_f32(dst_ptr + (size_t) i * QK_K, lo_16, hi_16,
                                   *(const int16_t *) &src[i].d, *(const int16_t *) &src[i].dmin, src[i].scales);
    }
}

static inline void hvx_dequantize_row_flat_q5_k_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const int          nb      = n / QK_K;
    const block_q5_K * src     = (const block_q5_K *) src_ptr;
    const HVX_Vector   mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector   m_lo_01 = Q6_V_vmux_QVV(Q6_Q_vsetq_R(32), Q6_Vb_vsplat_R(0x01), Q6_Vb_vsplat_R(0x04));
    const HVX_Vector   m_lo_23 = Q6_V_vmux_QVV(Q6_Q_vsetq_R(96), Q6_Vb_vsplat_R(0x10), Q6_Vb_vsplat_R(0x40));
    const HVX_Vector   mask_lo = Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), m_lo_01, m_lo_23);

    _Pragma("clang loop unroll(disable)")
    for (int i = 0; i < nb; i++) {
        const HVX_Vector v_qs  = *(const HVX_UVector *) src[i].qs;
        const HVX_Vector v_qh  = *(const HVX_UVector *) src[i].qh;
        const HVX_Vector qh_x2 = Q6_V_lo_W(Q6_W_vshuff_VVR(v_qh, v_qh, -32));
        const HVX_Vector qh_x4 = Q6_V_lo_W(Q6_W_vshuff_VVR(qh_x2, qh_x2, -64));

        const HVX_VectorPred p_lo  = Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(qh_x4, mask_lo), mask_lo);
        const HVX_VectorPred p_hi  = Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh_x4, 1), mask_lo), mask_lo);
        const HVX_VectorPair lo_16 = Q6_Wuh_vunpack_Vub(Q6_V_vandor_VQR(Q6_V_vand_VV(v_qs, mask_0f), p_lo, 0x10101010));
        const HVX_VectorPair hi_16 = Q6_Wuh_vunpack_Vub(Q6_V_vandor_VQR(Q6_Vub_vlsr_VubR(v_qs, 4),   p_hi, 0x10101010));

        hvx_dequant_k_emit_all_f32(dst_ptr + (size_t) i * QK_K, lo_16, hi_16,
                                   *(const int16_t *) &src[i].d, *(const int16_t *) &src[i].dmin, src[i].scales);
    }
}

static inline void hvx_dequantize_row_flat_q6_k_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const uint32_t     nb      = n / QK_K;
    const block_q6_K * src     = (const block_q6_K *) src_ptr;
    const HVX_Vector   v32_b   = Q6_Vb_vsplat_R(32);
    const HVX_Vector   mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector   mask_30 = Q6_Vb_vsplat_R(0x30);

    _Pragma("clang loop unroll(disable)")
    for (uint32_t i = 0; i < nb; i++) {
        float * y = dst_ptr + (size_t) i * QK_K;

        // 210B block: load ql[0..127] at +0 and qh[0..63]+scales[0..15]+d at +82 without over-read.
        const HVX_Vector v_ql_all = *(const HVX_UVector *) src[i].ql;
        const HVX_Vector v_tail   = *(const HVX_UVector *) ((const uint8_t *) &src[i] + 82);
        const HVX_Vector v_qh_all = Q6_V_vror_VR(v_tail, 46);
        const HVX_Vector v_sc_raw = Q6_V_vror_VR(v_tail, 110);

        const HVX_Vector vd     = Q6_V_lo_W(hvx_vec_f16_to_f32(Q6_Vh_vsplat_R(*(const int16_t *) &src[i].d)));
        const HVX_Vector v_sc_w = Q6_V_lo_W(Q6_Ww_vunpack_Vh(Q6_V_lo_W(Q6_Wh_vunpack_Vb(v_sc_raw))));
        const HVX_Vector v_dsc  = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(v_sc_w), vd);

        const HVX_Vector     s_x2   = Q6_V_lo_W(Q6_W_vshuff_VVR(v_dsc, v_dsc, -4));
        const HVX_VectorPair s_x4   = Q6_W_vshuff_VVR(s_x2, s_x2, -8);
        const HVX_VectorPair s07_x8 = Q6_W_vshuff_VVR(Q6_V_lo_W(s_x4), Q6_V_lo_W(s_x4), -16);
        const HVX_VectorPair s8f_x8 = Q6_W_vshuff_VVR(Q6_V_hi_W(s_x4), Q6_V_hi_W(s_x4), -16);

        const HVX_Vector qh01 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vand_VV(Q6_Vh_vasl_VhR(v_qh_all, 2), mask_30),
                                                          Q6_V_vand_VV(Q6_Vh_vasl_VhR(v_qh_all, 4), mask_30), -32));
        const HVX_Vector qh23 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_qh_all, 2), mask_30),
                                                          Q6_V_vand_VV(v_qh_all, mask_30), -32));

        const HVX_Vector v_q12 = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_V_vand_VV(v_ql_all, mask_0f), qh01), v32_b);
        const HVX_Vector v_q34 = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_Vub_vlsr_VubR(v_ql_all, 4), qh23), v32_b);

        const HVX_VectorPair q12_h = Q6_Wh_vunpack_Vb(v_q12);
        const HVX_VectorPair p0_12 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(q12_h));
        const HVX_VectorPair s03   = Q6_W_vshuff_VVR(Q6_V_lo_W(s07_x8), Q6_V_lo_W(s07_x8), -32);
        hvx_vmem(y +   0) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_12)), Q6_V_lo_W(s03));
        hvx_vmem(y +  32) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_12)), Q6_V_hi_W(s03));

        const HVX_VectorPair p1_12 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(q12_h));
        const HVX_VectorPair s8b   = Q6_W_vshuff_VVR(Q6_V_lo_W(s8f_x8), Q6_V_lo_W(s8f_x8), -32);
        hvx_vmem(y + 128) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_12)), Q6_V_lo_W(s8b));
        hvx_vmem(y + 160) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_12)), Q6_V_hi_W(s8b));

        const HVX_VectorPair q34_h = Q6_Wh_vunpack_Vb(v_q34);
        const HVX_VectorPair p0_34 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(q34_h));
        const HVX_VectorPair s47   = Q6_W_vshuff_VVR(Q6_V_hi_W(s07_x8), Q6_V_hi_W(s07_x8), -32);
        hvx_vmem(y +  64) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p0_34)), Q6_V_lo_W(s47));
        hvx_vmem(y +  96) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(p0_34)), Q6_V_hi_W(s47));

        const HVX_VectorPair p1_34 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(q34_h));
        const HVX_VectorPair scf   = Q6_W_vshuff_VVR(Q6_V_hi_W(s8f_x8), Q6_V_hi_W(s8f_x8), -32);
        hvx_vmem(y + 192) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p1_34)), Q6_V_lo_W(scf));
        hvx_vmem(y + 224) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(p1_34)), Q6_V_hi_W(scf));
    }
}

// Gather 4 contiguous 4-byte lanes from 4 consecutive VLEN planes at byte offset r_byte into bytes [0..15].
static inline HVX_Vector hvx_dequantize_tiled_gather4_w(const uint8_t * p, uint32_t r_byte) {
    const HVX_Vector w0  = Q6_V_vror_VR(hvx_vmem(p + 0 * VLEN), r_byte);
    const HVX_Vector w1  = Q6_V_vror_VR(hvx_vmem(p + 1 * VLEN), r_byte);
    const HVX_Vector w01 = Q6_V_lo_W(Q6_W_vshuff_VVR(w1, w0, -4));
    const HVX_Vector w2  = Q6_V_vror_VR(hvx_vmem(p + 2 * VLEN), r_byte);
    const HVX_Vector w3  = Q6_V_vror_VR(hvx_vmem(p + 3 * VLEN), r_byte);
    const HVX_Vector w23 = Q6_V_lo_W(Q6_W_vshuff_VVR(w3, w2, -4));
    return Q6_V_lo_W(Q6_W_vshuff_VVR(w23, w01, -8));
}

static inline void hvx_dequantize_row_tiled_q8_0_f32(void * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    const uint32_t r_byte = 4 * row;

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = (float *) dst_spad + k_tile * HTP_TENSOR_TILE_N_COLS;

        const HVX_Vector g0 = hvx_dequantize_tiled_gather4_w(tile + 0 * VLEN, r_byte);
        const HVX_Vector g1 = hvx_dequantize_tiled_gather4_w(tile + 4 * VLEN, r_byte);
        const HVX_Vector vq = Q6_V_lo_W(Q6_W_vshuff_VVR(g1, g0, -16));

        const HVX_Vector scales = hvx_vmem(tile + 1024);
        const HVX_Vector scale_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 2 * row));
        const HVX_Vector scale = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_hf));
        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(vq);
        const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        HVX_Vector values = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), scale);
        *(HVX_Vector *) dst = values;
    }
}

static inline void hvx_dequantize_row_tiled_q4_0_f32(void * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector i8      = Q6_Vb_vsplat_R(8);
    const uint32_t   r_byte  = 4 * row;

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = (float *) dst_spad + k_tile * HTP_TENSOR_TILE_N_COLS;

        const HVX_Vector g  = hvx_dequantize_tiled_gather4_w(tile, r_byte);
        const HVX_Vector lo = Q6_V_vand_VV(g, mask_0f);
        const HVX_Vector hi = Q6_Vub_vlsr_VubR(g, 4);
        const HVX_Vector vq = Q6_Vb_vsub_VbVb(Q6_V_lo_W(Q6_W_vshuff_VVR(hi, lo, -4)), i8);

        const HVX_Vector scales = hvx_vmem(tile + 512);
        const HVX_Vector scale_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 2 * row));
        const HVX_Vector scale = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_hf));
        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(vq);
        const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        HVX_Vector values = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), scale);
        *(HVX_Vector *) dst = values;
    }
}

static inline void hvx_dequantize_row_tiled_q4_k_f32(void * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    const uint32_t   r_byte  = 4 * row;

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = (float *) dst_spad + k_tile * HTP_TENSOR_TILE_N_COLS;

        const HVX_Vector g  = hvx_dequantize_tiled_gather4_w(tile, r_byte);
        const HVX_Vector lo = Q6_V_vand_VV(g, mask_0f);
        const HVX_Vector hi = Q6_Vub_vlsr_VubR(g, 4);
        const HVX_Vector vq = Q6_V_lo_W(Q6_W_vshuff_VVR(hi, lo, -4));

        const HVX_Vector scales = hvx_vmem(tile + 512);
        const HVX_Vector scale_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 4 * row));
        const HVX_Vector scale = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_hf));
        const HVX_Vector offset_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 4 * row + 2));
        const HVX_Vector offset = Q6_V_lo_W(hvx_vec_f16_to_f32(offset_hf));

        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(vq);
        const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        HVX_Vector values = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), scale);
        *(HVX_Vector *) dst = hvx_vec_add_f32_f32(values, offset);
    }
}

static inline void hvx_dequantize_row_tiled_q5_k_f32(void * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    static const uint32_t __attribute__((aligned(128))) q5_bmask[32] = {
        0x01010101u, 0x02020202u, 0x04040404u, 0x08080808u,
        0x10101010u, 0x20202020u, 0x40404040u, 0x80808080u,
    };
    const HVX_Vector mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_bmask = *(const HVX_Vector *) q5_bmask;
    const HVX_Vector v_zero  = Q6_V_vzero();
    const uint32_t   r_byte  = 4 * row;

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = (float *) dst_spad + k_tile * HTP_TENSOR_TILE_N_COLS;

        const HVX_Vector g  = hvx_dequantize_tiled_gather4_w(tile, r_byte);
        const HVX_Vector lo = Q6_V_vand_VV(g, mask_0f);
        const HVX_Vector hi = Q6_Vub_vlsr_VubR(g, 4);
        HVX_Vector       vq = Q6_V_lo_W(Q6_W_vshuff_VVR(hi, lo, -4));

        const HVX_Vector p5 = Q6_V_vsplat_R(Q6_R_vextract_VR(Q6_V_vror_VR(hvx_vmem(tile + 640), r_byte), 0));
        vq = Q6_V_vandor_VQR(vq, Q6_Q_vcmp_gt_VubVub(Q6_V_vand_VV(p5, v_bmask), v_zero), 0x10101010);

        const HVX_Vector scales = hvx_vmem(tile + 512);
        const HVX_Vector scale_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 4 * row));
        const HVX_Vector scale = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_hf));
        const HVX_Vector offset_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 4 * row + 2));
        const HVX_Vector offset = Q6_V_lo_W(hvx_vec_f16_to_f32(offset_hf));

        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(vq);
        const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        HVX_Vector values = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), scale);
        *(HVX_Vector *) dst = hvx_vec_add_f32_f32(values, offset);
    }
}

static inline void hvx_dequantize_row_tiled_q6_k_f32(void * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    const HVX_VectorPred first16 = Q6_Q_vsetq_R(16 * sizeof(float));
    const HVX_Vector     mask_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector     mask_30 = Q6_Vb_vsplat_R(0x30);
    const HVX_Vector     v32     = Q6_Vb_vsplat_R(32);
    const uint32_t       r_byte  = 4 * row;

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = (float *) dst_spad + k_tile * HTP_TENSOR_TILE_N_COLS;

        const HVX_Vector lo_g  = hvx_dequantize_tiled_gather4_w(tile, r_byte);
        const HVX_Vector vq_lo = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(lo_g, 4), Q6_V_vand_VV(lo_g, mask_0f), -4));

        const HVX_Vector hi0   = Q6_V_vror_VR(hvx_vmem(tile + 512), r_byte);
        const HVX_Vector hi1   = Q6_V_vror_VR(hvx_vmem(tile + 640), r_byte);
        const HVX_Vector h01   = Q6_V_lo_W(Q6_W_vshuff_VVR(hi1, hi0, -4));
        const HVX_Vector s0    = Q6_V_vand_VV(Q6_Vh_vasl_VhR(h01, 4), mask_30);
        const HVX_Vector s1    = Q6_V_vand_VV(Q6_Vh_vasl_VhR(h01, 2), mask_30);
        const HVX_Vector s2    = Q6_V_vand_VV(h01, mask_30);
        const HVX_Vector s3    = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(h01, 2), mask_30);
        const HVX_Vector h01_a = Q6_V_lo_W(Q6_W_vshuff_VVR(s1, s0, -4));
        const HVX_Vector h01_b = Q6_V_lo_W(Q6_W_vshuff_VVR(s3, s2, -4));
        const HVX_Vector vq_hi = Q6_V_lo_W(Q6_W_vshuff_VVR(h01_b, h01_a, -8));

        const HVX_Vector vq    = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(vq_lo, vq_hi), v32);

        const HVX_Vector scales = hvx_vmem(tile + 768);
        const HVX_Vector scale_lo_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 2 * row));
        const HVX_Vector scale_hi_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 64 + 2 * row));
        const HVX_Vector scale_lo = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_lo_hf));
        const HVX_Vector scale_hi = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_hi_hf));
        const HVX_Vector scale = Q6_V_vmux_QVV(first16, scale_lo, scale_hi);
        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(vq);
        const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        *(HVX_Vector *) dst = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), scale);
    }
}

static inline HVX_Vector hvx_dequantize_tiled_f16_gather4(const uint8_t * p, uint32_t r_byte) {
    HVX_Vector w0  = Q6_V_vror_VR(hvx_vmem(p + 0 * VLEN), r_byte);
    HVX_Vector w1  = Q6_V_vror_VR(hvx_vmem(p + 1 * VLEN), r_byte);
    HVX_Vector w01 = Q6_V_lo_W(Q6_W_vshuff_VVR(w1, w0, 4));
    HVX_Vector w2  = Q6_V_vror_VR(hvx_vmem(p + 2 * VLEN), r_byte);
    HVX_Vector w3  = Q6_V_vror_VR(hvx_vmem(p + 3 * VLEN), r_byte);
    HVX_Vector w23 = Q6_V_lo_W(Q6_W_vshuff_VVR(w3, w2, 4));
    return Q6_V_lo_W(Q6_W_vshuff_VVR(w23, w01, 8));
}

static inline HVX_Vector hvx_gather_tiled_f16_row_k(const uint8_t * tile, uint32_t r_byte) {
    HVX_Vector g0  = hvx_dequantize_tiled_f16_gather4(tile +  0 * VLEN, r_byte);
    HVX_Vector g1  = hvx_dequantize_tiled_f16_gather4(tile +  4 * VLEN, r_byte);
    HVX_Vector g01 = Q6_V_lo_W(Q6_W_vshuff_VVR(g1, g0, 16));
    asm volatile("" : "+v"(g01));

    HVX_Vector g2  = hvx_dequantize_tiled_f16_gather4(tile +  8 * VLEN, r_byte);
    HVX_Vector g3  = hvx_dequantize_tiled_f16_gather4(tile + 12 * VLEN, r_byte);
    HVX_Vector g23 = Q6_V_lo_W(Q6_W_vshuff_VVR(g3, g2, 16));

    return Q6_V_lo_W(Q6_W_vshuff_VVR(g23, g01, 32));
}

static inline void hvx_dequantize_row_tiled_f16_f32(void * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    const uint32_t r_byte = 4 * row;

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = (float *) dst_spad + k_tile * HTP_TENSOR_TILE_N_COLS;

        HVX_Vector g = hvx_gather_tiled_f16_row_k(tile, r_byte);
        *(HVX_Vector *) dst = Q6_V_lo_W(hvx_vec_f16_to_f32(g));
    }
}

static inline void hvx_dequantize_row_tiled_f16_f16(void * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    HVX_Vector * vdst = (HVX_Vector *) dst_spad;
    const uint32_t r_byte = 4 * row;
    const uint32_t n_pairs = n_k_tiles / 2;

    for (uint32_t pair = 0; pair < n_pairs; ++pair) {
        const uint8_t * tile0 = src_spad + (2 * pair + 0) * tile_stride;
        const uint8_t * tile1 = src_spad + (2 * pair + 1) * tile_stride;
        HVX_Vector g0 = hvx_gather_tiled_f16_row_k(tile0, r_byte);
        asm volatile("" : "+v"(g0));
        HVX_Vector g1 = hvx_gather_tiled_f16_row_k(tile1, r_byte);
        vdst[pair] = Q6_V_lo_W(Q6_W_vshuff_VVR(g1, g0, 64));
    }

    if (n_k_tiles & 1) {
        const uint8_t * tile = src_spad + (2 * n_pairs) * tile_stride;
        HVX_Vector g = hvx_gather_tiled_f16_row_k(tile, r_byte);
        hvx_vec_store_a(&vdst[n_pairs], HTP_TENSOR_TILE_N_COLS * sizeof(__fp16), g);
    }
}

static inline void hvx_dequantize_row_tiled_q1_0_f32(void * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    static const uint32_t __attribute__((aligned(128))) bit_mask[32] = {
        1u <<  0, 1u <<  8, 1u << 16, 1u << 24,
        1u <<  1, 1u <<  9, 1u << 17, 1u << 25,
        1u <<  2, 1u << 10, 1u << 18, 1u << 26,
        1u <<  3, 1u << 11, 1u << 19, 1u << 27,
        1u <<  4, 1u << 12, 1u << 20, 1u << 28,
        1u <<  5, 1u << 13, 1u << 21, 1u << 29,
        1u <<  6, 1u << 14, 1u << 22, 1u << 30,
        1u <<  7, 1u << 15, 1u << 23, 1u << 31,
    };
    const HVX_Vector v_bit_mask = *(const HVX_Vector *) bit_mask;
    const HVX_Vector v_zero     = Q6_V_vzero();
    const HVX_Vector v_sign_bit = Q6_V_vsplat_R(0x80000000);

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = (float *) dst_spad + k_tile * HTP_TENSOR_TILE_K_Q1_0;

        const HVX_Vector scales   = hvx_vmem(tile + 512);
        const HVX_Vector scale_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 2 * row));
        const HVX_Vector vd       = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_hf));
        const HVX_Vector neg_vd   = Q6_V_vxor_VV(vd, v_sign_bit);

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const HVX_Vector v_bits = hvx_vec_repl_u32(Q6_V_vror_VR(hvx_vmem(tile + q * VLEN), 4 * row));
            const HVX_VectorPred q_zero = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v_bits, v_bit_mask), v_zero);
            hvx_vmem(dst + q * 32) = Q6_V_vmux_QVV(q_zero, neg_vd, vd);
        }
    }
}

static inline void hvx_dequantize_row_tiled_q2_0_f32(void * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_one   = Q6_Vb_vsplat_R(1);

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + k_tile * tile_stride;
        float * dst = (float *) dst_spad + k_tile * HTP_TENSOR_TILE_K_Q2_0;

        const HVX_Vector v_packed = hvx_dequantize_tiled_f16_gather4(tile, 4 * row);
        const HVX_Vector p0 = Q6_V_vand_VV(v_packed, mask_03);
        const HVX_Vector p1 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_packed, 2), mask_03);
        const HVX_Vector p2 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_packed, 4), mask_03);
        const HVX_Vector p3 = Q6_Vub_vlsr_VubR(v_packed, 6);

        const HVX_Vector p01 = Q6_V_lo_W(Q6_W_vshuff_VVR(p1, p0, -4));
        const HVX_Vector p23 = Q6_V_lo_W(Q6_W_vshuff_VVR(p3, p2, -4));
        const HVX_Vector vq  = Q6_Vb_vsub_VbVb(Q6_V_lo_W(Q6_W_vshuff_VVR(p23, p01, -8)), v_one);

        const HVX_Vector scales   = hvx_vmem(tile + 512);
        const HVX_Vector scale_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 2 * row));
        const HVX_Vector scale    = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_hf));

        const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(vq);
        const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
        hvx_vmem(dst + 0)  = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), scale);
        hvx_vmem(dst + 32) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(p32)), scale);
    }
}

static inline void hvx_dequant_emit_trits128_f32(float * restrict dst, const uint8_t * restrict trits, HVX_Vector vd) {
    const HVX_Vector     v_c = hvx_vmem(trits);
    const HVX_Vector     v_q = Q6_Vb_vsub_VbVb(v_c, Q6_Vb_vsplat_R(1));
    const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(v_q);
    const HVX_VectorPair p01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
    const HVX_VectorPair p23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p16));
    hvx_vmem(dst +  0) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p01)), vd);
    hvx_vmem(dst + 32) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(p01)), vd);
    hvx_vmem(dst + 64) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p23)), vd);
    hvx_vmem(dst + 96) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(p23)), vd);
}

static inline void hvx_dequantize_row_tiled_ptq1_0_f32(void * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    uint8_t c[128] __attribute__((aligned(128)));
    const uint32_t idx0  = 4u * (row & 15u);
    const uint32_t shift = (row >= 16u) ? 4u : 0u;

    for (uint32_t k_tile = 0; k_tile < n_k_tiles; ++k_tile) {
        const uint8_t * tile = src_spad + (size_t) k_tile * tile_stride;
        float *         dst  = (float *) dst_spad + (size_t) k_tile * HTP_TENSOR_TILE_K_PTQ1_0;

        for (int h = 0; h < 2; ++h) {
            uint8_t * ch = c + 64 * h;
            for (int v = 0; v < 3; ++v) {
                const uint8_t * src = tile + (3 * h + v) * 128 + 4u * row;
                for (int j = 0; j < 4; ++j) {
                    uint8_t q = src[j];
                    const int base = 20 * v + j;
                    for (int n = 0; n < 5; ++n) {
                        ch[base + 4 * n] = (uint8_t) (((uint16_t) q * 3u) >> 8);
                        q = (uint8_t) (q * 3u);
                    }
                }
            }
        }
        for (int j = 0; j < 4; ++j) {
            const uint8_t packed = (uint8_t) (tile[832 + idx0 + j] >> shift);
            c[60 + j]  = packed & 3u;
            c[124 + j] = (packed >> 2) & 3u;
        }

        const HVX_Vector scales   = hvx_vmem(tile + 768);
        const HVX_Vector scale_hf = hvx_vec_repl_f16(Q6_V_vror_VR(scales, 2 * row));
        const HVX_Vector vd       = Q6_V_lo_W(hvx_vec_f16_to_f32(scale_hf));
        hvx_dequant_emit_trits128_f32(dst, c, vd);
    }
}

static inline void hvx_dequantize_row_tiled_q2_k_f32(void * dst_spad, const uint8_t * src_spad, uint32_t n_k_tiles, uint32_t tile_stride, uint32_t row) {
    const HVX_VectorPred first16 = Q6_Q_vsetq_R(16 * sizeof(float));
    const HVX_Vector     mask_03 = Q6_Vb_vsplat_R(0x03);
    const uint32_t       r_byte  = 4u * row;
    const uint32_t       r_dd    = row >> 3;
    const uint32_t       r_dd_i  = row & 7u;

    for (uint32_t sb = 0; sb < n_k_tiles; sb += 8u) {
        const uint8_t * sb_base = src_spad + (size_t) sb * tile_stride;
        const int16_t d_h16     = ((const int16_t *) (sb_base + (size_t) r_dd * tile_stride + 320))[r_dd_i];
        const int16_t ndmin_h16 = ((const int16_t *) (sb_base + (size_t) (4u + r_dd) * tile_stride + 320))[r_dd_i];
        const HVX_Vector vd     = Q6_V_lo_W(hvx_vec_f16_to_f32(Q6_Vh_vsplat_R(d_h16)));
        const HVX_Vector vndmin = Q6_V_lo_W(hvx_vec_f16_to_f32(Q6_Vh_vsplat_R(ndmin_h16)));

        for (uint32_t kt = 0; kt < 8u; ++kt) {
            const uint8_t * tile = sb_base + (size_t) kt * tile_stride;
            float *         dst  = (float *) dst_spad + (size_t) (sb + kt) * HTP_TENSOR_TILE_N_COLS;

            const HVX_Vector v0       = Q6_V_vror_VR(hvx_vmem(tile + 0),   r_byte);
            const HVX_Vector v1       = Q6_V_vror_VR(hvx_vmem(tile + 128), r_byte);
            const HVX_Vector v_packed = Q6_V_lo_W(Q6_W_vshuff_VVR(v1, v0, -4));
            const HVX_Vector p0       = Q6_V_vand_VV(v_packed, mask_03);
            const HVX_Vector p1       = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_packed, 2), mask_03);
            const HVX_Vector p2       = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_packed, 4), mask_03);
            const HVX_Vector p3       = Q6_Vub_vlsr_VubR(v_packed, 6);
            const HVX_Vector p01      = Q6_V_lo_W(Q6_W_vshuff_VVR(p1, p0, -4));
            const HVX_Vector p23      = Q6_V_lo_W(Q6_W_vshuff_VVR(p3, p2, -4));
            const HVX_Vector vq       = Q6_V_lo_W(Q6_W_vshuff_VVR(p23, p01, -8));

            const uint8_t sm0 = tile[256 + row];
            const uint8_t sm1 = tile[256 + 32 + row];
            const HVX_Vector sc0 = hvx_vec_mul_f32_f32(vd,     Q6_Vsf_equals_Vw(Q6_V_vsplat_R((int32_t) (sm0 & 0x0Fu))));
            const HVX_Vector mn0 = hvx_vec_mul_f32_f32(vndmin, Q6_Vsf_equals_Vw(Q6_V_vsplat_R((int32_t) (sm0 >> 4))));
            const HVX_Vector sc1 = hvx_vec_mul_f32_f32(vd,     Q6_Vsf_equals_Vw(Q6_V_vsplat_R((int32_t) (sm1 & 0x0Fu))));
            const HVX_Vector mn1 = hvx_vec_mul_f32_f32(vndmin, Q6_Vsf_equals_Vw(Q6_V_vsplat_R((int32_t) (sm1 >> 4))));

            const HVX_Vector scale  = Q6_V_vmux_QVV(first16, sc0, sc1);
            const HVX_Vector offset = Q6_V_vmux_QVV(first16, mn0, mn1);
            const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(vq);
            const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
            *(HVX_Vector *) dst = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), scale), offset);
        }
    }
}

static inline void hvx_dequantize_row_flat_q2_k_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const uint32_t       nb      = n / QK_K;
    const block_q2_K *   src     = (const block_q2_K *) src_ptr;
    const HVX_VectorPred first16 = Q6_Q_vsetq_R(16 * sizeof(float));
    const HVX_Vector     mask_03 = Q6_Vb_vsplat_R(0x03);

    _Pragma("clang loop unroll(disable)")
    for (uint32_t i = 0; i < nb; i++) {
        float *          y    = dst_ptr + (size_t) i * QK_K;
        const HVX_Vector vd   = Q6_V_lo_W(hvx_vec_f16_to_f32(Q6_Vh_vsplat_R(*(const int16_t *) &src[i].d)));
        const HVX_Vector vmin = Q6_V_lo_W(hvx_vec_f16_to_f32(Q6_Vh_vsplat_R(*(const int16_t *) &src[i].dmin)));

        for (int c = 0; c < 2; ++c) {
            const HVX_Vector v_qs = *(const HVX_UVector *) (src[i].qs + 32 * c);
            for (int j = 0; j < 4; ++j) {
                const HVX_Vector     vq  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_qs, 2 * j), mask_03);
                const HVX_VectorPair p16 = Q6_Wuh_vunpack_Vub(vq);
                const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));

                const uint8_t sm0 = src[i].scales[8 * c + 2 * j + 0];
                const uint8_t sm1 = src[i].scales[8 * c + 2 * j + 1];
                const HVX_Vector sc0 = hvx_vec_mul_f32_f32(vd,   Q6_Vsf_equals_Vw(Q6_V_vsplat_R((int32_t) (sm0 & 0x0Fu))));
                const HVX_Vector mn0 = hvx_vec_mul_f32_f32(vmin, Q6_Vsf_equals_Vw(Q6_V_vsplat_R((int32_t) (sm0 >> 4))));
                const HVX_Vector sc1 = hvx_vec_mul_f32_f32(vd,   Q6_Vsf_equals_Vw(Q6_V_vsplat_R((int32_t) (sm1 & 0x0Fu))));
                const HVX_Vector mn1 = hvx_vec_mul_f32_f32(vmin, Q6_Vsf_equals_Vw(Q6_V_vsplat_R((int32_t) (sm1 >> 4))));

                const HVX_Vector scale = Q6_V_vmux_QVV(first16, sc0, sc1);
                const HVX_Vector min_v = Q6_V_vmux_QVV(first16, mn0, mn1);
                hvx_vmem(y + 128 * c + 32 * j) = hvx_vec_sub_f32_f32(hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), scale), min_v);
            }
        }
    }
}

static inline void hvx_dequantize_row_flat_ptq1_0_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    static const uint8_t pow3[5] = { 1, 3, 9, 27, 81 };
    static const uint32_t stages[2] = { 16, 8 };
    const uint32_t       nb  = n / QK_PTQ1_0;
    const block_ptq1_0 * src = (const block_ptq1_0 *) src_ptr;
    uint8_t c[128] __attribute__((aligned(128)));

    for (uint32_t i = 0; i < nb; ++i) {
        uint32_t j = 0;
        uint32_t o = 0;
        for (int s = 0; s < 2; ++s) {
            const uint32_t cs = stages[s];
            for (int n5 = 0; n5 < 5; ++n5) {
                for (uint32_t m = 0; m < cs; ++m) {
                    const uint8_t q = (uint8_t) (src[i].qs[j + m] * pow3[n5]);
                    c[o++] = (uint8_t) (((uint16_t) q * 3u) >> 8);
                }
            }
            j += cs;
        }
        for (int n4 = 0; n4 < 4; ++n4) {
            for (uint32_t h = 0; h < sizeof(src[i].qh); ++h) {
                const uint8_t q = (uint8_t) (src[i].qh[h] * pow3[n4]);
                c[o++] = (uint8_t) (((uint16_t) q * 3u) >> 8);
            }
        }

        const HVX_Vector vd = Q6_V_lo_W(hvx_vec_f16_to_f32(Q6_Vh_vsplat_R(*(const int16_t *) &src[i].d)));
        hvx_dequant_emit_trits128_f32(dst_ptr + (size_t) i * QK_PTQ1_0, c, vd);
    }
}

static inline void hvx_dequantize_row_flat_tq1_0_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    static const uint8_t pow3[5] = { 1, 3, 9, 27, 81 };
    const uint32_t      nb  = n / QK_K;
    const block_tq1_0 * src = (const block_tq1_0 *) src_ptr;
    uint8_t c[256] __attribute__((aligned(128)));

    for (uint32_t i = 0; i < nb; ++i) {
        uint32_t o = 0;
        for (int n5 = 0; n5 < 5; ++n5) {
            for (uint32_t m = 0; m < 32; ++m) {
                const uint8_t q = (uint8_t) (src[i].qs[m] * pow3[n5]);
                c[o++] = (uint8_t) (((uint16_t) q * 3u) >> 8);
            }
        }
        for (int n5 = 0; n5 < 5; ++n5) {
            for (uint32_t m = 0; m < 16; ++m) {
                const uint8_t q = (uint8_t) (src[i].qs[32 + m] * pow3[n5]);
                c[o++] = (uint8_t) (((uint16_t) q * 3u) >> 8);
            }
        }
        for (int n4 = 0; n4 < 4; ++n4) {
            for (uint32_t h = 0; h < sizeof(src[i].qh); ++h) {
                const uint8_t q = (uint8_t) (src[i].qh[h] * pow3[n4]);
                c[o++] = (uint8_t) (((uint16_t) q * 3u) >> 8);
            }
        }

        const HVX_Vector vd = Q6_V_lo_W(hvx_vec_f16_to_f32(Q6_Vh_vsplat_R(*(const int16_t *) &src[i].d)));
        hvx_dequant_emit_trits128_f32(dst_ptr + (size_t) i * QK_K + 0,   c + 0,   vd);
        hvx_dequant_emit_trits128_f32(dst_ptr + (size_t) i * QK_K + 128, c + 128, vd);
    }
}

static inline void hvx_dequantize_row_flat_tq2_0_f32(float * restrict dst_ptr, const void * restrict src_ptr, uint32_t n) {
    const uint32_t      nb      = n / QK_K;
    const block_tq2_0 * src     = (const block_tq2_0 *) src_ptr;
    const HVX_Vector    mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector    v_one   = Q6_Vb_vsplat_R(1);

    for (uint32_t i = 0; i < nb; ++i) {
        float *          y  = dst_ptr + (size_t) i * QK_K;
        const HVX_Vector vd = Q6_V_lo_W(hvx_vec_f16_to_f32(Q6_Vh_vsplat_R(*(const int16_t *) &src[i].d)));
        for (int c = 0; c < 2; ++c) {
            const HVX_Vector v_qs = *(const HVX_UVector *) (src[i].qs + 32 * c);
            for (int j = 0; j < 4; ++j) {
                const HVX_Vector     vq  = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_qs, 2 * j), mask_03), v_one);
                const HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(vq);
                const HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
                hvx_vmem(y + 128 * c + 32 * j) = hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), vd);
            }
        }
    }
}

#endif // HVX_QUANT_H
