#ifndef HVX_GLU_H
#define HVX_GLU_H

#include "htp-ops.h"
#include "hvx-sigmoid.h"

// Shared GLU activation helpers for matmul-ops.c and unary-ops.c.

static inline HVX_Vector hvx_glu_geglu_arg_f16(HVX_Vector x) {
    // 0.5 * x * (1 + tanh(inner)) = x * sigmoid(2 * inner)
    const HVX_Vector v_c0 = hvx_vec_splat_f16(2.0f * 0.7978845608028654f * 0.044715f);
    const HVX_Vector v_c1 = hvx_vec_splat_f16(2.0f * 0.7978845608028654f);
#if __HVX_ARCH__ >= 79
    // Fused Vqf16 chain avoids intermediate Vhf conversions; poly >= c1 > 0 cannot underflow
    const HVX_Vector x2   = Q6_Vhf_vmpy_VhfVhf(x, x);
    const HVX_Vector poly = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x2, v_c0), v_c1);
    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(poly, x));
#else
    const HVX_Vector x2   = hvx_vec_mul_f16_f16(x, x);
    const HVX_Vector poly = hvx_vec_add_f16_f16(hvx_vec_mul_f16_f16(x2, v_c0), v_c1);
    return hvx_vec_mul_f16_f16(x, poly);
#endif
}

static inline HVX_Vector hvx_glu_geglu_arg_f32(HVX_Vector x) {
    const HVX_Vector v_c0 = hvx_vec_splat_f32(2.0f * 0.7978845608028654f * 0.044715f);
    const HVX_Vector v_c1 = hvx_vec_splat_f32(2.0f * 0.7978845608028654f);
    const HVX_Vector x2   = hvx_vec_mul_f32_f32(x, x);
    const HVX_Vector poly = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(x2, v_c0), v_c1);
    return hvx_vec_mul_f32_f32(x, poly);
}

#define HVX_GLU_ARG_SWIGLU_F16(x)       (x)
#define HVX_GLU_ARG_SWIGLU_F32(x)       (x)
#define HVX_GLU_ARG_GEGLU_F16(x)        hvx_glu_geglu_arg_f16(x)
#define HVX_GLU_ARG_GEGLU_F32(x)        hvx_glu_geglu_arg_f32(x)
#define HVX_GLU_ARG_GEGLU_QUICK_F16(x)  hvx_vec_mul_f16_f16((x), hvx_vec_splat_f16(1.702f))
#define HVX_GLU_ARG_GEGLU_QUICK_F32(x)  hvx_vec_mul_f32_f32((x), hvx_vec_splat_f32(1.702f))

#endif /* HVX_GLU_H */
