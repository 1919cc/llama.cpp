#ifndef HVX_SQRT_H
#define HVX_SQRT_H

#include <stdbool.h>
#include <stdint.h>

#include "hex-utils.h"

#include "hvx-base.h"

#define RSQRT_CONST        0x5f3759df  // Constant for fast inverse square root calculation
#define RSQRT_NEG_ONE_HALF 0xbf000000  // -0.5
#define RSQRT_THREE_HALVES 0x3fc00000  // 1.5

#if __HVX_ARCH__ < 79
#define HVX_OP_MUL(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b))
#else
#define HVX_OP_MUL(a, b) Q6_Vsf_vmpy_VsfVsf(a, b)
#endif

static inline HVX_Vector hvx_vec_rsqrt_f32(HVX_Vector in_vec) {
    // 3-step Newton-Raphson in QFloat32 using (-0.5 * x) * y^2 + 1.5 to stay in Vqf32
    HVX_Vector rsqrtconst = Q6_V_vsplat_R(RSQRT_CONST);
    HVX_Vector neg_half   = Q6_V_vsplat_R(RSQRT_NEG_ONE_HALF);
    HVX_Vector threehalfs = Q6_V_vsplat_R(RSQRT_THREE_HALVES);

    HVX_Vector neg_x2 = Q6_Vqf32_vmpy_VsfVsf(in_vec, neg_half);
    HVX_Vector y0     = Q6_Vw_vsub_VwVw(rsqrtconst, Q6_Vw_vasr_VwR(in_vec, 1));

    // 1st iteration
    HVX_Vector y2 = Q6_Vqf32_vmpy_VsfVsf(y0, y0);
    HVX_Vector r  = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(neg_x2, y2), threehalfs);
    HVX_Vector y  = Q6_Vqf32_vmpy_VsfVsf(y0, Q6_Vsf_equals_Vqf32(r));

    // 2nd iteration
    y2 = Q6_Vqf32_vmpy_Vqf32Vqf32(y, y);
    r  = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(neg_x2, y2), threehalfs);
    y  = Q6_Vqf32_vmpy_Vqf32Vqf32(y, r);

    // 3rd iteration
    y2 = Q6_Vqf32_vmpy_Vqf32Vqf32(y, y);
    r  = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(neg_x2, y2), threehalfs);
    y  = Q6_Vqf32_vmpy_Vqf32Vqf32(y, r);

    return Q6_Vsf_equals_Vqf32(y);
}

// Compute sqrt(x) as x*inv_sqrt(x)
#define hvx_sqrt_f32_loop_body(dst_type, src_type, vec_store)                \
    do {                                                                     \
        dst_type * restrict vdst = (dst_type *) dst;                         \
        src_type * restrict vsrc = (src_type *) src;                         \
                                                                             \
        const uint32_t nvec = n / VLEN_FP32;                                 \
        const uint32_t nloe = n % VLEN_FP32;                                 \
                                                                             \
        uint32_t i = 0;                                                      \
                                                                             \
        _Pragma("unroll(4)")                                                 \
        for (; i < nvec; i++) {                                              \
            HVX_Vector inv_sqrt = hvx_vec_rsqrt_f32(vsrc[i]);                \
            HVX_Vector sqrt_res = HVX_OP_MUL(inv_sqrt, vsrc[i]);             \
            vdst[i] = sqrt_res;                                              \
        }                                                                    \
        if (nloe) {                                                          \
            HVX_Vector inv_sqrt = hvx_vec_rsqrt_f32(vsrc[i]);                \
            HVX_Vector sqrt_res = HVX_OP_MUL(inv_sqrt, vsrc[i]);             \
            vec_store((void *) &vdst[i], nloe * SIZEOF_FP32, sqrt_res);      \
        }                                                                    \
    } while(0)

static inline void hvx_sqrt_f32_aa(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    assert((unsigned long) dst % 128 == 0);
    assert((unsigned long) src % 128 == 0);
    hvx_sqrt_f32_loop_body(HVX_Vector, HVX_Vector, hvx_vec_store_a);
}

static inline void hvx_sqrt_f32_au(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    assert((unsigned long) dst % 128 == 0);
    hvx_sqrt_f32_loop_body(HVX_Vector, HVX_UVector, hvx_vec_store_a);
}

static inline void hvx_sqrt_f32_ua(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    assert((unsigned long) src % 128 == 0);
    hvx_sqrt_f32_loop_body(HVX_UVector, HVX_Vector, hvx_vec_store_u);
}

static inline void hvx_sqrt_f32_uu(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    hvx_sqrt_f32_loop_body(HVX_UVector, HVX_UVector, hvx_vec_store_u);
}

static inline void hvx_sqrt_f32(uint8_t * restrict dst, const uint8_t * restrict src, const int num_elems) {
    if ((unsigned long) dst % 128 == 0) {
        if ((unsigned long) src % 128 == 0) {
            hvx_sqrt_f32_aa(dst, src, num_elems);
        } else {
            hvx_sqrt_f32_au(dst, src, num_elems);
        }
    } else {
        if ((unsigned long) src % 128 == 0) {
            hvx_sqrt_f32_ua(dst, src, num_elems);
        } else {
            hvx_sqrt_f32_uu(dst, src, num_elems);
        }
    }
}

static inline HVX_Vector hvx_vec_rsqrt_f32_2it(HVX_Vector in_vec) {
    // 2-step Newton-Raphson in QFloat32 (>14 bits precision, sufficient for fp16).
    const HVX_Vector rsqrtconst = Q6_V_vsplat_R(RSQRT_CONST);
    const HVX_Vector neg_half   = Q6_V_vsplat_R(RSQRT_NEG_ONE_HALF);
    const HVX_Vector threehalfs = Q6_V_vsplat_R(RSQRT_THREE_HALVES);

    HVX_Vector neg_x2 = Q6_Vqf32_vmpy_VsfVsf(in_vec, neg_half);
    HVX_Vector y0     = Q6_Vw_vsub_VwVw(rsqrtconst, Q6_Vw_vasr_VwR(in_vec, 1));

    HVX_Vector y2 = Q6_Vqf32_vmpy_VsfVsf(y0, y0);
    HVX_Vector r  = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(neg_x2, y2), threehalfs);
    HVX_Vector y  = Q6_Vqf32_vmpy_VsfVsf(y0, Q6_Vsf_equals_Vqf32(r));

    y2 = Q6_Vqf32_vmpy_Vqf32Vqf32(y, y);
    r  = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(neg_x2, y2), threehalfs);
    y  = Q6_Vqf32_vmpy_Vqf32Vqf32(y, r);

    return Q6_Vsf_equals_Vqf32(y);
}

// Compute sqrt(x) for f16 by promoting in shuffled order, applying 2-iter rsqrt, and narrowing back.
#define hvx_sqrt_f16_loop_body(dst_type, src_type, vec_store)                                 \
    do {                                                                                      \
        dst_type * restrict vdst = (dst_type *) dst;                                          \
        src_type * restrict vsrc = (src_type *) src;                                          \
                                                                                              \
        const uint32_t nvec = n / VLEN_FP16;                                                  \
        const uint32_t nloe = n % VLEN_FP16;                                                  \
                                                                                              \
        uint32_t i = 0;                                                                       \
                                                                                              \
        _Pragma("clang loop unroll(disable)")                                                 \
        for (; i < nvec; i++) {                                                               \
            HVX_VectorPair p  = hvx_vec_f16_to_f32_shuff(vsrc[i]);                            \
            HVX_Vector     x0 = Q6_V_lo_W(p);                                                 \
            HVX_Vector     x1 = Q6_V_hi_W(p);                                                 \
            HVX_Vector     r0 = HVX_OP_MUL(hvx_vec_rsqrt_f32_2it(x0), x0);                    \
            HVX_Vector     r1 = HVX_OP_MUL(hvx_vec_rsqrt_f32_2it(x1), x1);                    \
            vdst[i] = hvx_vec_f32_to_f16_shuff(r0, r1);                                       \
        }                                                                                     \
        if (nloe) {                                                                           \
            HVX_VectorPair p  = hvx_vec_f16_to_f32_shuff(vsrc[i]);                            \
            HVX_Vector     x0 = Q6_V_lo_W(p);                                                 \
            HVX_Vector     x1 = Q6_V_hi_W(p);                                                 \
            HVX_Vector     r0 = HVX_OP_MUL(hvx_vec_rsqrt_f32_2it(x0), x0);                    \
            HVX_Vector     r1 = HVX_OP_MUL(hvx_vec_rsqrt_f32_2it(x1), x1);                    \
            HVX_Vector     v  = hvx_vec_f32_to_f16_shuff(r0, r1);                             \
            vec_store((void *) &vdst[i], nloe * SIZEOF_FP16, v);                              \
        }                                                                                     \
    } while(0)

static inline void hvx_sqrt_f16_aa(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    assert((unsigned long) dst % 128 == 0);
    assert((unsigned long) src % 128 == 0);
    hvx_sqrt_f16_loop_body(HVX_Vector, HVX_Vector, hvx_vec_store_a);
}

static inline void hvx_sqrt_f16_au(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    assert((unsigned long) dst % 128 == 0);
    hvx_sqrt_f16_loop_body(HVX_Vector, HVX_UVector, hvx_vec_store_a);
}

static inline void hvx_sqrt_f16_ua(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    assert((unsigned long) src % 128 == 0);
    hvx_sqrt_f16_loop_body(HVX_UVector, HVX_Vector, hvx_vec_store_u);
}

static inline void hvx_sqrt_f16_uu(uint8_t * restrict dst, const uint8_t * restrict src, uint32_t n) {
    hvx_sqrt_f16_loop_body(HVX_UVector, HVX_UVector, hvx_vec_store_u);
}

static inline void hvx_sqrt_f16(uint8_t * restrict dst, const uint8_t * restrict src, const int num_elems) {
    if ((unsigned long) dst % 128 == 0) {
        if ((unsigned long) src % 128 == 0) {
            hvx_sqrt_f16_aa(dst, src, num_elems);
        } else {
            hvx_sqrt_f16_au(dst, src, num_elems);
        }
    } else {
        if ((unsigned long) src % 128 == 0) {
            hvx_sqrt_f16_ua(dst, src, num_elems);
        } else {
            hvx_sqrt_f16_uu(dst, src, num_elems);
        }
    }
}

#endif /* HVX_SQRT_H */
