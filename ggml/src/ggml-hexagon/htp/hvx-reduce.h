#ifndef HVX_REDUCE_H
#define HVX_REDUCE_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <assert.h>

#include "hex-utils.h"
#include "hvx-base.h"
#include "hvx-repl.h"
#include "hvx-types.h"

static inline HVX_Vector hvx_vec_reduce_sum_n_i32(HVX_Vector in, unsigned int n) {
    unsigned int total = n * 4;  // total vec nbytes
    unsigned int width = 4;      // int32

    HVX_Vector sum = in, sum_t;
    while (width < total) {
        sum_t = Q6_V_vror_VR(sum, width);     // rotate right
        sum   = Q6_Vw_vadd_VwVw(sum_t, sum);  // elementwise sum
        width = width << 1;
    }
    return sum;
}

static inline HVX_Vector hvx_vec_reduce_sum_i32(HVX_Vector in) {
    return hvx_vec_reduce_sum_n_i32(in, 32);
}

static inline HVX_Vector hvx_vec_reduce_sum_n_qf32(HVX_Vector in, unsigned int n) {
    unsigned int total = n * 4;  // total vec nbytes
    unsigned int width = 4;      // fp32 nbytes

    HVX_Vector sum = in, sum_t;
    while (width < total) {
        sum_t = Q6_V_vror_VR(Q6_Vsf_equals_Vqf32(sum), width);  // rotate right
        sum   = Q6_Vqf32_vadd_Vqf32Vsf(sum, sum_t);             // elementwise sum
        width = width << 1;
    }
    return sum;
}

static inline HVX_Vector hvx_vec_reduce_sum_qf32(HVX_Vector in) {
    return hvx_vec_reduce_sum_n_qf32(in, 32);
}

#if __HVX_ARCH__ > 75

static inline HVX_Vector hvx_vec_reduce_sum_f32x4(HVX_Vector_x4 in) {
    HVX_VectorPair sum_p01 = Q6_W_vshuff_VVR(in.v[1], in.v[0], 4);
    HVX_VectorPair sum_p23 = Q6_W_vshuff_VVR(in.v[3], in.v[2], 4);
    HVX_Vector  sum_sf01  = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sum_p01), Q6_V_hi_W(sum_p01));
    HVX_Vector  sum_sf23  = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sum_p23), Q6_V_hi_W(sum_p23));

    HVX_VectorPair sum_p0123 = Q6_W_vshuff_VVR(sum_sf23, sum_sf01, 8);
    HVX_Vector  sum_sf       = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sum_p0123), Q6_V_hi_W(sum_p0123));

    sum_sf = Q6_Vsf_vadd_VsfVsf(sum_sf, Q6_V_vror_VR(sum_sf, VLEN / 2));
    sum_sf = Q6_Vsf_vadd_VsfVsf(sum_sf, Q6_V_vror_VR(sum_sf, VLEN / 4));
    sum_sf = Q6_Vsf_vadd_VsfVsf(sum_sf, Q6_V_vror_VR(sum_sf, VLEN / 8));
    return sum_sf;
}

static inline HVX_Vector hvx_vec_reduce_sum_f32x2(HVX_Vector in0, HVX_Vector in1) {
    HVX_VectorPair sump = Q6_W_vshuff_VVR(in1, in0, 4);
    HVX_Vector  sum_sf  = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sump), Q6_V_hi_W(sump));

    sum_sf = Q6_Vsf_vadd_VsfVsf(sum_sf, Q6_V_vror_VR(sum_sf, VLEN / 2));
    sum_sf = Q6_Vsf_vadd_VsfVsf(sum_sf, Q6_V_vror_VR(sum_sf, VLEN / 4));
    sum_sf = Q6_Vsf_vadd_VsfVsf(sum_sf, Q6_V_vror_VR(sum_sf, VLEN / 8));
    sum_sf = Q6_Vsf_vadd_VsfVsf(sum_sf, Q6_V_vror_VR(sum_sf, VLEN / 16));
    return sum_sf;
}

static inline HVX_Vector hvx_vec_reduce_sum_n_f32(HVX_Vector in, unsigned int n) {
    unsigned int total = n * 4;  // total vec nbytes
    unsigned int width = 4;      // fp32 nbytes

    HVX_Vector sum = in, sum_t;
    while (width < total) {
        sum_t = Q6_V_vror_VR(sum, width);       // rotate right
        sum   = Q6_Vsf_vadd_VsfVsf(sum, sum_t); // elementwise sum
        width = width << 1;
    }
    return sum;
}

#else

static inline HVX_Vector hvx_vec_reduce_sum_f32x4(HVX_Vector_x4 in) {
    HVX_VectorPair sum_p01  = Q6_W_vshuff_VVR(in.v[1], in.v[0], 4);
    HVX_VectorPair sum_p23  = Q6_W_vshuff_VVR(in.v[3], in.v[2], 4);
    HVX_Vector     sum_qf01 = Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(sum_p01), Q6_V_hi_W(sum_p01));
    HVX_Vector     sum_qf23 = Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(sum_p23), Q6_V_hi_W(sum_p23));

    HVX_VectorPair sum_p0123 = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(sum_qf23), Q6_Vsf_equals_Vqf32(sum_qf01), 8);
    HVX_Vector     sum_qf    = Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(sum_p0123), Q6_V_hi_W(sum_p0123));

    sum_qf = Q6_Vqf32_vadd_Vqf32Vsf(sum_qf, Q6_V_vror_VR(Q6_Vsf_equals_Vqf32(sum_qf), VLEN / 2));
    sum_qf = Q6_Vqf32_vadd_Vqf32Vsf(sum_qf, Q6_V_vror_VR(Q6_Vsf_equals_Vqf32(sum_qf), VLEN / 4));
    sum_qf = Q6_Vqf32_vadd_Vqf32Vsf(sum_qf, Q6_V_vror_VR(Q6_Vsf_equals_Vqf32(sum_qf), VLEN / 8));
    return Q6_Vsf_equals_Vqf32(sum_qf);
}

static inline HVX_Vector hvx_vec_reduce_sum_f32x2(HVX_Vector in0, HVX_Vector in1) {
    HVX_VectorPair sump = Q6_W_vshuff_VVR(in1, in0, 4);
    HVX_Vector  sum_qf  = Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(sump), Q6_V_hi_W(sump));

    sum_qf = Q6_Vqf32_vadd_Vqf32Vsf(sum_qf, Q6_V_vror_VR(Q6_Vsf_equals_Vqf32(sum_qf), VLEN / 2));
    sum_qf = Q6_Vqf32_vadd_Vqf32Vsf(sum_qf, Q6_V_vror_VR(Q6_Vsf_equals_Vqf32(sum_qf), VLEN / 4));
    sum_qf = Q6_Vqf32_vadd_Vqf32Vsf(sum_qf, Q6_V_vror_VR(Q6_Vsf_equals_Vqf32(sum_qf), VLEN / 8));
    sum_qf = Q6_Vqf32_vadd_Vqf32Vsf(sum_qf, Q6_V_vror_VR(Q6_Vsf_equals_Vqf32(sum_qf), VLEN / 16));
    return Q6_Vsf_equals_Vqf32(sum_qf);
}

static inline HVX_Vector hvx_vec_reduce_sum_n_f32(HVX_Vector in, unsigned int n) {
    unsigned int total = n * 4;  // total vec nbytes
    unsigned int width = 4;      // fp32 nbytes

    HVX_Vector sum = in, sum_t;
    while (width < total) {
        sum_t = Q6_V_vror_VR(sum, width);                               // rotate right
        sum   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sum, sum_t));  // elementwise sum
        width = width << 1;
    }
    return sum;
}

#endif

static inline HVX_Vector hvx_vec_reduce_sum_f32(HVX_Vector in) {
    return hvx_vec_reduce_sum_n_f32(in, 32);
}

static inline HVX_Vector hvx_vec_reduce_max_f16(HVX_Vector in) {
    unsigned total = 128;  // total vec nbytes
    unsigned width = 2;    // fp16 nbytes

    HVX_Vector _max = in, _max_t;
    while (width < total) {
        _max_t = Q6_V_vror_VR(_max, width);         // rotate right
        _max   = Q6_Vhf_vmax_VhfVhf(_max_t, _max);  // elementwise max
        width  = width << 1;
    }

    return _max;
}

static inline HVX_Vector hvx_vec_reduce_max2_f16(HVX_Vector in, HVX_Vector _max) {
    unsigned total = 128;  // total vec nbytes
    unsigned width = 2;    // fp32 nbytes

    HVX_Vector _max_t;

    _max = Q6_Vhf_vmax_VhfVhf(in, _max);
    while (width < total) {
        _max_t = Q6_V_vror_VR(_max, width);         // rotate right
        _max   = Q6_Vhf_vmax_VhfVhf(_max_t, _max);  // elementwise max
        width  = width << 1;
    }

    return _max;
}

static inline HVX_Vector hvx_vec_reduce_max_f32(HVX_Vector in) {
    unsigned total = 128;  // total vec nbytes
    unsigned width = 4;    // fp32 nbytes

    HVX_Vector _max = in, _max_t;
    while (width < total) {
        _max_t = Q6_V_vror_VR(_max, width);         // rotate right
        _max   = Q6_Vsf_vmax_VsfVsf(_max_t, _max);  // elementwise max
        width  = width << 1;
    }

    return _max;
}

static inline HVX_Vector hvx_vec_reduce_max2_f32(HVX_Vector in, HVX_Vector _max) {
    unsigned total = 128;  // total vec nbytes
    unsigned width = 4;    // fp32 nbytes

    HVX_Vector _max_t;

    _max = Q6_Vsf_vmax_VsfVsf(in, _max);
    while (width < total) {
        _max_t = Q6_V_vror_VR(_max, width);         // rotate right
        _max   = Q6_Vsf_vmax_VsfVsf(_max_t, _max);  // elementwise max
        width  = width << 1;
    }

    return _max;
}

#define hvx_reduce_loop_body(src_type, init_vec, pad_vec, vec_op, reduce_op, scalar_reduce) \
    do {                                                                                    \
        src_type * restrict vsrc = (src_type *) src;                                        \
        HVX_Vector acc = init_vec;                                                          \
                                                                                            \
        const uint32_t elem_size = sizeof(float);                                           \
        const uint32_t epv  = 128 / elem_size;                                              \
        const uint32_t nvec = num_elems / epv;                                              \
        const uint32_t nloe = num_elems % epv;                                              \
                                                                                            \
        uint32_t i = 0;                                                                     \
        _Pragma("unroll(4)")                                                                \
        for (; i < nvec; i++) {                                                             \
            acc = vec_op(acc, vsrc[i]);                                                     \
        }                                                                                   \
        if (nloe) {                                                                         \
            const float * srcf = (const float *) src + i * epv;                             \
            HVX_Vector in = *(HVX_UVector *) srcf;                                          \
            HVX_Vector temp = Q6_V_valign_VVR(in, pad_vec, nloe * elem_size);               \
            acc = vec_op(acc, temp);                                                        \
        }                                                                                   \
        HVX_Vector v = reduce_op(acc);                                                      \
        return scalar_reduce(v);                                                            \
    } while(0)

#define hvx_reduce_sum_f32_body(src_type)                                                   \
    do {                                                                                    \
        const src_type * restrict vsrc = (const src_type *) src;                            \
        const uint32_t nvec  = (uint32_t) num_elems / 32u;                                  \
        const uint32_t nloe  = (uint32_t) num_elems % 32u;                                  \
        const uint32_t nvec4 = nvec >> 2;                                                   \
                                                                                            \
        HVX_Vector acc0 = Q6_V_vzero();                                                     \
        HVX_Vector acc1 = Q6_V_vzero();                                                     \
        HVX_Vector acc2 = Q6_V_vzero();                                                     \
        HVX_Vector acc3 = Q6_V_vzero();                                                     \
                                                                                            \
        for (uint32_t g = 0; g < nvec4; ++g) {                                              \
            const uint32_t i = g << 2;                                                      \
            acc0 = Q6_Vqf32_vadd_Vqf32Vsf(acc0, vsrc[i + 0]);                               \
            acc1 = Q6_Vqf32_vadd_Vqf32Vsf(acc1, vsrc[i + 1]);                               \
            acc2 = Q6_Vqf32_vadd_Vqf32Vsf(acc2, vsrc[i + 2]);                               \
            acc3 = Q6_Vqf32_vadd_Vqf32Vsf(acc3, vsrc[i + 3]);                               \
        }                                                                                   \
        uint32_t i = nvec4 << 2;                                                            \
        if (nvec & 2u) {                                                                    \
            acc0 = Q6_Vqf32_vadd_Vqf32Vsf(acc0, vsrc[i + 0]);                               \
            acc1 = Q6_Vqf32_vadd_Vqf32Vsf(acc1, vsrc[i + 1]);                               \
            i += 2u;                                                                        \
        }                                                                                   \
        if (nvec & 1u) {                                                                    \
            acc2 = Q6_Vqf32_vadd_Vqf32Vsf(acc2, vsrc[i]);                                   \
        }                                                                                   \
        if (nloe) {                                                                         \
            const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * sizeof(float));                \
            acc3 = Q6_Vqf32_vadd_Vqf32Vsf(acc3, Q6_V_vand_QV(bmask, vsrc[nvec]));           \
        }                                                                                   \
        HVX_Vector acc = Q6_Vqf32_vadd_Vqf32Vqf32(                                          \
            Q6_Vqf32_vadd_Vqf32Vqf32(acc0, acc1),                                           \
            Q6_Vqf32_vadd_Vqf32Vqf32(acc2, acc3));                                          \
        return hvx_vec_get_f32(hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(acc)));           \
    } while (0)

#define hvx_sum_of_squares_f32_body(src_type)                                               \
    do {                                                                                    \
        const src_type * restrict vsrc = (const src_type *) src;                            \
        const uint32_t nvec  = (uint32_t) num_elems / 32u;                                  \
        const uint32_t nloe  = (uint32_t) num_elems % 32u;                                  \
        const uint32_t nvec4 = nvec >> 2;                                                   \
                                                                                            \
        HVX_Vector acc0 = Q6_V_vzero();                                                     \
        HVX_Vector acc1 = Q6_V_vzero();                                                     \
        HVX_Vector acc2 = Q6_V_vzero();                                                     \
        HVX_Vector acc3 = Q6_V_vzero();                                                     \
                                                                                            \
        for (uint32_t g = 0; g < nvec4; ++g) {                                              \
            const uint32_t i  = g << 2;                                                     \
            const HVX_Vector v0 = vsrc[i + 0];                                              \
            const HVX_Vector v1 = vsrc[i + 1];                                              \
            const HVX_Vector v2 = vsrc[i + 2];                                              \
            const HVX_Vector v3 = vsrc[i + 3];                                              \
            acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(v0, v0));            \
            acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(v1, v1));            \
            acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vmpy_VsfVsf(v2, v2));            \
            acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_Vqf32_vmpy_VsfVsf(v3, v3));            \
        }                                                                                   \
        uint32_t i = nvec4 << 2;                                                            \
        if (nvec & 2u) {                                                                    \
            const HVX_Vector v0 = vsrc[i + 0];                                              \
            const HVX_Vector v1 = vsrc[i + 1];                                              \
            acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(v0, v0));            \
            acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(v1, v1));            \
            i += 2u;                                                                        \
        }                                                                                   \
        if (nvec & 1u) {                                                                    \
            const HVX_Vector v = vsrc[i];                                                   \
            acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vmpy_VsfVsf(v, v));              \
        }                                                                                   \
        if (nloe) {                                                                         \
            const HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * sizeof(float));                \
            const HVX_Vector v = Q6_V_vand_QV(bmask, vsrc[nvec]);                           \
            acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_Vqf32_vmpy_VsfVsf(v, v));              \
        }                                                                                   \
        HVX_Vector acc = Q6_Vqf32_vadd_Vqf32Vqf32(                                          \
            Q6_Vqf32_vadd_Vqf32Vqf32(acc0, acc1),                                           \
            Q6_Vqf32_vadd_Vqf32Vqf32(acc2, acc3));                                          \
        return hvx_vec_get_f32(hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(acc)));           \
    } while (0)

#define HVX_REDUCE_MAX_OP(acc, val) Q6_Vsf_vmax_VsfVsf(acc, val)
#define HVX_REDUCE_MAX_SCALAR(v) hvx_vec_get_f32(v)

// Max variants

static inline float hvx_reduce_max_f32_a(const uint8_t * restrict src, const int num_elems) {
    HVX_Vector init_vec = hvx_vec_splat_f32(((const float *) src)[0]);
    assert((unsigned long) src % 128 == 0);
    hvx_reduce_loop_body(HVX_Vector, init_vec, init_vec, HVX_REDUCE_MAX_OP, hvx_vec_reduce_max_f32, HVX_REDUCE_MAX_SCALAR);
}

static inline float hvx_reduce_max_f32_u(const uint8_t * restrict src, const int num_elems) {
    HVX_Vector init_vec = hvx_vec_splat_f32(((const float *) src)[0]);
    hvx_reduce_loop_body(HVX_UVector, init_vec, init_vec, HVX_REDUCE_MAX_OP, hvx_vec_reduce_max_f32, HVX_REDUCE_MAX_SCALAR);
}

static inline float hvx_reduce_max_f32(const uint8_t * restrict src, const int num_elems) {
    if (hex_is_aligned((void *) src, 128)) {
        return hvx_reduce_max_f32_a(src, num_elems);
    } else {
        return hvx_reduce_max_f32_u(src, num_elems);
    }
}

// Sum variants

static inline float hvx_reduce_sum_f32_a(const uint8_t * restrict src, const int num_elems) {
    assert((unsigned long) src % 128 == 0);
    hvx_reduce_sum_f32_body(HVX_Vector);
}

static inline float hvx_reduce_sum_f32_u(const uint8_t * restrict src, const int num_elems) {
    hvx_reduce_sum_f32_body(HVX_UVector);
}

static inline float hvx_reduce_sum_f32(const uint8_t * restrict src, const int num_elems) {
    if (hex_is_aligned((void *) src, 128)) {
        return hvx_reduce_sum_f32_a(src, num_elems);
    } else {
        return hvx_reduce_sum_f32_u(src, num_elems);
    }
}

// Sum of squares variants

static inline float hvx_sum_of_squares_f32_a(const uint8_t * restrict src, const int num_elems) {
    assert((uintptr_t) src % 128 == 0);
    hvx_sum_of_squares_f32_body(HVX_Vector);
}

static inline float hvx_sum_of_squares_f32_u(const uint8_t * restrict src, const int num_elems) {
    hvx_sum_of_squares_f32_body(HVX_UVector);
}

static inline float hvx_sum_of_squares_f32(const uint8_t * restrict src, const int num_elems) {
    if (hex_is_aligned((void *) src, 128)) {
        return hvx_sum_of_squares_f32_a(src, num_elems);
    } else {
        return hvx_sum_of_squares_f32_u(src, num_elems);
    }
}

// Signed 32-bit Integer Max variants

static inline HVX_Vector hvx_vec_reduce_max_n_i32(HVX_Vector in, unsigned int n) {
    unsigned int total = n * 4;  // total vec nbytes
    unsigned int width = 4;      // int32 nbytes

    HVX_Vector max_val = in, max_t;
    while (width < total) {
        max_t = Q6_V_vror_VR(max_val, width);          // rotate right
        max_val = Q6_Vw_vmax_VwVw(max_t, max_val);      // elementwise signed max
        width = width << 1;
    }
    return max_val;
}

static inline HVX_Vector hvx_vec_reduce_max_i32(HVX_Vector in) {
    return hvx_vec_reduce_max_n_i32(in, 32);
}

static inline int32_t hvx_reduce_max_i32_a(const uint8_t * restrict src, const int num_elems) {
    HVX_Vector init_vec = Q6_V_vsplat_R(((const int32_t *) src)[0]);
    HVX_Vector pad_vec  = Q6_V_vsplat_R(0x80000000);
    assert((uintptr_t) src % 128 == 0);
    hvx_reduce_loop_body(HVX_Vector, init_vec, pad_vec, Q6_Vw_vmax_VwVw, hvx_vec_reduce_max_i32, hvx_vec_get_i32);
}

static inline int32_t hvx_reduce_max_i32_u(const uint8_t * restrict src, const int num_elems) {
    HVX_Vector init_vec = Q6_V_vsplat_R(((const int32_t *) src)[0]);
    HVX_Vector pad_vec  = Q6_V_vsplat_R(0x80000000);
    hvx_reduce_loop_body(HVX_UVector, init_vec, pad_vec, Q6_Vw_vmax_VwVw, hvx_vec_reduce_max_i32, hvx_vec_get_i32);
}

static inline int32_t hvx_reduce_max_i32(const uint8_t * restrict src, const int num_elems) {
    if (hex_is_aligned((void *) src, 128)) {
        return hvx_reduce_max_i32_a(src, num_elems);
    } else {
        return hvx_reduce_max_i32_u(src, num_elems);
    }
}

static inline void hvx_argmax_f32(
    const float * restrict src,
    uint32_t n,
    uint32_t offset,
    float * out_val,
    int32_t * out_idx
) {
    if (n == 0) {
        *out_val = -INFINITY;
        *out_idx = (int32_t) offset;
        return;
    }

    if (n < 32 || !hex_is_aligned((void *) src, 128)) {
        float best_val = src[0];
        int32_t best_idx = (int32_t) offset;
        for (uint32_t i = 1; i < n; i++) {
            if (src[i] > best_val) {
                best_val = src[i];
                best_idx = (int32_t) (offset + i);
            }
        }
        *out_val = best_val;
        *out_idx = best_idx;
        return;
    }

    static const int32_t c_lane_idx[32] __attribute__((aligned(128))) = {
         0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
    };

    const HVX_Vector * restrict vsrc = (const HVX_Vector *) src;
    const HVX_Vector v_step64 = Q6_V_vsplat_R(64);
    const HVX_Vector v_step32 = Q6_V_vsplat_R(32);
    const HVX_Vector v_base   = Q6_V_vsplat_R((int32_t) offset);
    HVX_Vector v_cur0 = Q6_Vw_vadd_VwVw(*(const HVX_Vector *) c_lane_idx, v_base);
    HVX_Vector v_cur1 = Q6_Vw_vadd_VwVw(v_cur0, v_step32);
    HVX_Vector vmax0  = hvx_vec_splat_f32(-INFINITY);
    HVX_Vector vmax1  = vmax0;
    HVX_Vector vidx0  = v_base;
    HVX_Vector vidx1  = v_base;

    const uint32_t nvec  = n / 32u;
    const uint32_t nvec2 = nvec >> 1;

    for (uint32_t g = 0; g < nvec2; ++g) {
        const uint32_t vi = g << 1;
        const HVX_Vector v0 = vsrc[vi + 0];
        const HVX_Vector v1 = vsrc[vi + 1];
        const HVX_VectorPred p0 = Q6_Q_vcmp_gt_VsfVsf(v0, vmax0);
        const HVX_VectorPred p1 = Q6_Q_vcmp_gt_VsfVsf(v1, vmax1);
        vmax0  = Q6_V_vmux_QVV(p0, v0, vmax0);
        vidx0  = Q6_V_vmux_QVV(p0, v_cur0, vidx0);
        vmax1  = Q6_V_vmux_QVV(p1, v1, vmax1);
        vidx1  = Q6_V_vmux_QVV(p1, v_cur1, vidx1);
        v_cur0 = Q6_Vw_vadd_VwVw(v_cur0, v_step64);
        v_cur1 = Q6_Vw_vadd_VwVw(v_cur1, v_step64);
    }

    // Tie-break on equal values by choosing the lower index (IEEE-754 exact via !lt).
    const HVX_VectorPred gt1   = Q6_Q_vcmp_gt_VsfVsf(vmax1, vmax0);
    const HVX_VectorPred lt1   = Q6_Q_vcmp_gt_VsfVsf(vmax0, vmax1);
    const HVX_VectorPred take1 = Q6_Q_or_QQ(gt1, Q6_Q_and_QQn(Q6_Q_vcmp_gt_VwVw(vidx0, vidx1), lt1));
    HVX_Vector vmax = Q6_V_vmux_QVV(take1, vmax1, vmax0);
    HVX_Vector vidx = Q6_V_vmux_QVV(take1, vidx1, vidx0);

    if (nvec & 1u) {
        const HVX_Vector v = vsrc[nvec - 1u];
        const HVX_VectorPred pred = Q6_Q_vcmp_gt_VsfVsf(v, vmax);
        vmax = Q6_V_vmux_QVV(pred, v, vmax);
        vidx = Q6_V_vmux_QVV(pred, v_cur0, vidx);
    }

    for (uint32_t shift = 64; shift >= 4; shift >>= 1) {
        const HVX_Vector v_val_r    = Q6_V_vror_VR(vmax, shift);
        const HVX_Vector v_idx_r    = Q6_V_vror_VR(vidx, shift);
        const HVX_VectorPred gt     = Q6_Q_vcmp_gt_VsfVsf(v_val_r, vmax);
        const HVX_VectorPred lt     = Q6_Q_vcmp_gt_VsfVsf(vmax, v_val_r);
        const HVX_VectorPred lt_idx = Q6_Q_vcmp_gt_VwVw(vidx, v_idx_r);
        const HVX_VectorPred take   = Q6_Q_or_QQ(gt, Q6_Q_and_QQn(lt_idx, lt));
        vmax = Q6_V_vmux_QVV(take, v_val_r, vmax);
        vidx = Q6_V_vmux_QVV(take, v_idx_r, vidx);
    }

    union { int32_t i; float f; } u_best = { .i = Q6_R_vextract_VR(vmax, 0) };
    float best_val   = u_best.f;
    int32_t best_idx = Q6_R_vextract_VR(vidx, 0);

    for (uint32_t i = nvec * 32u; i < n; i++) {
        if (src[i] > best_val) {
            best_val = src[i];
            best_idx = (int32_t) (offset + i);
        }
    }

    *out_val = best_val;
    *out_idx = best_idx;
}

// Reduce abs-max independently across low 32 and high 32 F16 lanes
static inline HVX_Vector hvx_vec_reduce_abs_max_half_f16(HVX_Vector v) {
    HVX_Vector m = hvx_vec_abs_f16(v);
    m = Q6_Vhf_vmax_VhfVhf(m, Q6_V_vror_VR(m, 2));
    m = Q6_Vhf_vmax_VhfVhf(m, Q6_V_vror_VR(m, 4));
    m = Q6_Vhf_vmax_VhfVhf(m, Q6_V_vror_VR(m, 8));
    m = Q6_Vhf_vmax_VhfVhf(m, Q6_V_vror_VR(m, 16));
    m = Q6_Vhf_vmax_VhfVhf(m, Q6_V_vror_VR(m, 32));
    HVX_Vector m_lo = hvx_vec_repl_f16(m);
    HVX_Vector m_hi = hvx_vec_repl_f16(Q6_V_vror_VR(m, 64));
    return Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), m_lo, m_hi);
}

#undef hvx_reduce_loop_body
#undef hvx_reduce_sum_f32_body
#undef hvx_sum_of_squares_f32_body
#undef HVX_REDUCE_MAX_OP
#undef HVX_REDUCE_MAX_SCALAR

#endif /* HVX_REDUCE_H */
