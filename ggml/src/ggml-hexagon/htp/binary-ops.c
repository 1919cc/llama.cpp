#include <HAP_farf.h>
#include <HAP_perf.h>

#include <math.h>
#include <string.h>

#include "dma-queue.h"
#include "dma-pipeline.h"
#include "hvx-utils.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "hex-common.h"
#include "htp-trace.h"
#include "binary-ops.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"

#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif

// Context for binary operations
struct htp_binary_context {
    struct htp_ops_context * octx;
    struct htp_binary_vtcm_layout vtcm_layout;
    uint8_t * vtcm_base;

    struct fastdiv_values src0_dim1_div; // ne01
    struct fastdiv_values src0_dim12_div;// ne03

    struct fastdiv_values src1_dim1_div; // ne11
    struct fastdiv_values src1_dim2_div; // ne12
    struct fastdiv_values src1_dim3_div; // ne13

    uint32_t block_max;
    uint32_t nrows_per_hvx;
    uint32_t total_rows;
    uint32_t row_start;
    uint32_t n_srcs;
    size_t   src0_row_size_aligned;
    size_t   src1_row_size_aligned;
    size_t   dst_row_size_aligned;
    size_t   src0_row_size;
    size_t   src1_row_size;
    size_t   dst_row_size;
    uint32_t src0_elem_size;
    uint32_t src1_elem_size;
    uint32_t dst_elem_size;
    uint32_t src1_table_elem_size;

    bool split_at_ne01;
    bool split_at_ne02;

    void * compute;
};

#define htp_binary_preamble                                         \
    const struct htp_tensor * src0 = octx->src[0];                  \
    const struct htp_tensor * src1 = octx->src[1];                  \
    const struct htp_tensor * dst  = octx->dst;                     \
                                                                    \
    const uint32_t __attribute__((unused)) ne00 = src0->ne[0];      \
    const uint32_t __attribute__((unused)) ne01 = src0->ne[1];      \
    const uint32_t __attribute__((unused)) ne02 = src0->ne[2];      \
    const uint32_t __attribute__((unused)) ne03 = src0->ne[3];      \
                                                                    \
    const uint32_t __attribute__((unused)) ne10 = src1->ne[0];      \
    const uint32_t __attribute__((unused)) ne11 = src1->ne[1];      \
    const uint32_t __attribute__((unused)) ne12 = src1->ne[2];      \
    const uint32_t __attribute__((unused)) ne13 = src1->ne[3];      \
                                                                    \
    const uint32_t __attribute__((unused)) nb01 = src0->nb[1];      \
    const uint32_t __attribute__((unused)) nb02 = src0->nb[2];      \
    const uint32_t __attribute__((unused)) nb03 = src0->nb[3];      \
                                                                    \
    const uint32_t __attribute__((unused)) nb11 = src1->nb[1];      \
    const uint32_t __attribute__((unused)) nb12 = src1->nb[2];      \
    const uint32_t __attribute__((unused)) nb13 = src1->nb[3];      \
                                                                    \
    const uint32_t __attribute__((unused)) nb1 = dst->nb[1];        \
    const uint32_t __attribute__((unused)) nb2 = dst->nb[2];        \
    const uint32_t __attribute__((unused)) nb3 = dst->nb[3];

struct binary_row_cursor {
    uint32_t ir;
    uint32_t ir_end;
    uint32_t i01;
    uint32_t i02;
    uint32_t i03;
    uint32_t rem;
    uint32_t ne01;
    uint32_t ne02;
    uint32_t plane_rows;
};

static inline void binary_cursor_init(
        struct binary_row_cursor * c, const struct htp_binary_context * bctx,
        uint32_t start_row, uint32_t end_row, uint32_t ne01, uint32_t ne02) {
    c->ir         = start_row;
    c->ir_end     = end_row;
    c->ne01       = ne01;
    c->ne02       = ne02;
    c->plane_rows = ne02 * ne01;
    c->i03        = fastdiv(start_row, &bctx->src0_dim12_div);
    c->rem        = start_row - c->i03 * c->plane_rows;
    c->i02        = fastdiv(c->rem, &bctx->src0_dim1_div);
    c->i01        = c->rem - c->i02 * ne01;
}

static inline uint32_t binary_cursor_step(
        struct binary_row_cursor * c, const struct htp_binary_context * bctx,
        uint32_t * out_i01, uint32_t * out_i02, uint32_t * out_i03) {
    uint32_t block_limit = c->ir_end - c->ir;
    if (bctx->split_at_ne01) {
        block_limit = MIN(block_limit, c->ne01 - c->i01);
    }
    if (bctx->split_at_ne02) {
        block_limit = MIN(block_limit, c->plane_rows - c->rem);
    }
    const uint32_t block_size = MIN(bctx->block_max, block_limit);
    *out_i01 = c->i01;
    *out_i02 = c->i02;
    *out_i03 = c->i03;

    c->ir  += block_size;
    c->i01 += block_size;
    c->rem += block_size;
    if (c->i01 >= c->ne01) {
        if (c->i01 < 2u * c->ne01) {
            c->i01 -= c->ne01;
            if (++c->i02 == c->ne02) {
                c->i02 = 0;
                c->rem = c->i01;
                ++c->i03;
            }
        } else {
            const uint32_t i03 = fastdiv(c->ir, &bctx->src0_dim12_div);
            const uint32_t rem = c->ir - i03 * c->plane_rows;
            const uint32_t i02 = fastdiv(rem, &bctx->src0_dim1_div);
            c->i03 = i03;
            c->i02 = i02;
            c->i01 = rem - i02 * c->ne01;
            c->rem = rem;
        }
    }
    return block_size;
}

// Out-of-line compute micro-kernels

typedef void (*compute_scalar_t)(
    uint8_t * dst, const uint8_t * src0, const void * s1_table,
    uint32_t cur_i11, uint32_t ne11, uint32_t n_rows,
    size_t dst_stride, size_t src0_stride, uint32_t ne00);

#define DEFINE_COMPUTE_SCALAR(NAME, TYPE, HVX_STMT)             \
static void compute_scalar_##NAME(                              \
    uint8_t * dst, const uint8_t * src0, const void * s1_table, \
    uint32_t cur_i11, uint32_t ne11, uint32_t n_rows,           \
    size_t dst_stride, size_t src0_stride, uint32_t ne00) {     \
    const TYPE * table = (const TYPE *) s1_table;               \
    for (uint32_t r = 0; r < n_rows; r++) {                     \
        uint8_t * r_dst = dst + r * dst_stride;                 \
        const uint8_t * r_src0 = src0 + r * src0_stride;        \
        TYPE val = table[cur_i11];                              \
        HVX_STMT;                                               \
        if (ne11 > 1 && ++cur_i11 == ne11) {                    \
            cur_i11 = 0;                                        \
        }                                                       \
    }                                                           \
}

DEFINE_COMPUTE_SCALAR(add_f32, float,    hvx_add_scalar_f32_aa(r_dst, r_src0, val, ne00))
DEFINE_COMPUTE_SCALAR(add_f16, _Float16, hvx_add_scalar_f16_aa(r_dst, r_src0, val, ne00))
DEFINE_COMPUTE_SCALAR(sub_f32, float,    hvx_sub_scalar_f32_aa(r_dst, r_src0, val, ne00))
DEFINE_COMPUTE_SCALAR(sub_f16, _Float16, hvx_sub_scalar_f16_aa(r_dst, r_src0, val, ne00))
DEFINE_COMPUTE_SCALAR(mul_f32, float,    hvx_mul_scalar_f32_aa(r_dst, r_src0, val, ne00))
DEFINE_COMPUTE_SCALAR(mul_f16, _Float16, hvx_mul_scalar_f16_aa(r_dst, r_src0, val, ne00))
DEFINE_COMPUTE_SCALAR(div_f32, float,    hvx_mul_scalar_f32_aa(r_dst, r_src0, 1.0f / (val), ne00))
DEFINE_COMPUTE_SCALAR(div_f16, _Float16, hvx_div_scalar_f16_aa(r_dst, r_src0, val, ne00))

typedef void (*compute_same_shape_t)(
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1,
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, size_t src1_stride, uint32_t ne00);

#define DEFINE_COMPUTE_SAME_SHAPE(NAME, HVX_FN)                                                  \
static void compute_same_shape_##NAME(                                                           \
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1,                                   \
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, size_t src1_stride, uint32_t ne00) { \
    for (uint32_t r = 0; r < n_rows; r++) {                                                      \
        HVX_FN(dst + r * dst_stride, src0 + r * src0_stride, src1 + r * src1_stride, ne00);      \
    }                                                                                            \
}

#define DEFINE_COMPUTE_SAME_SHAPE_FLAT(NAME, ELEM_SZ, HVX_FN)                                    \
static void compute_same_shape_##NAME(                                                           \
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1,                                   \
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, size_t src1_stride, uint32_t ne00) { \
    const size_t row_bytes = (size_t) ne00 * (ELEM_SZ);                                          \
    if (row_bytes == dst_stride && row_bytes == src0_stride && row_bytes == src1_stride) {       \
        HVX_FN(dst, src0, src1, n_rows * ne00);                                                  \
        return;                                                                                  \
    }                                                                                            \
    for (uint32_t r = 0; r < n_rows; r++) {                                                      \
        HVX_FN(dst + r * dst_stride, src0 + r * src0_stride, src1 + r * src1_stride, ne00);      \
    }                                                                                            \
}

DEFINE_COMPUTE_SAME_SHAPE_FLAT(add_f32, sizeof(float),    hvx_add_f32_aaa)
DEFINE_COMPUTE_SAME_SHAPE_FLAT(add_f16, sizeof(_Float16), hvx_add_f16_aaa)
DEFINE_COMPUTE_SAME_SHAPE_FLAT(sub_f32, sizeof(float),    hvx_sub_f32_aaa)
DEFINE_COMPUTE_SAME_SHAPE_FLAT(sub_f16, sizeof(_Float16), hvx_sub_f16_aaa)
DEFINE_COMPUTE_SAME_SHAPE_FLAT(mul_f32, sizeof(float),    hvx_mul_f32_aaa)
DEFINE_COMPUTE_SAME_SHAPE_FLAT(mul_f16, sizeof(_Float16), hvx_mul_f16_aaa)
DEFINE_COMPUTE_SAME_SHAPE_FLAT(div_f32, sizeof(float),    hvx_div_f32_aaa)
DEFINE_COMPUTE_SAME_SHAPE_FLAT(div_f16, sizeof(_Float16), hvx_div_f16_aaa)

#define DEFINE_CHUNKED_ARITH_AA(NAME, ELEM_TYPE, OP_MACRO, FALLBACK_FN)                                            \
static inline void NAME##_noalias(                                                                                 \
    uint8_t * restrict dst, const uint8_t * restrict src0, const uint8_t * restrict src1, uint32_t n) {            \
    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;                                                        \
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;                                                 \
    const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;                                                 \
    const uint32_t epv  = 128u / sizeof(ELEM_TYPE);                                                                \
    const uint32_t nvec = n / epv;                                                                                 \
    const uint32_t nloe = n % epv;                                                                                 \
    _Pragma("unroll(4)")                                                                                           \
    for (uint32_t i = 0; i < nvec; i++) {                                                                          \
        vdst[i] = OP_MACRO(vsrc0[i], vsrc1[i]);                                                                    \
    }                                                                                                              \
    if (nloe) {                                                                                                    \
        HVX_Vector v = OP_MACRO(vsrc0[nvec], vsrc1[nvec]);                                                         \
        hvx_vec_store_a((void *) &vdst[nvec], nloe * sizeof(ELEM_TYPE), v);                                        \
    }                                                                                                              \
}                                                                                                                  \
static void NAME(uint8_t * dst, const uint8_t * src0, const uint8_t * src1, uint32_t n) {                          \
    if (dst != src0 && dst != src1) {                                                                              \
        NAME##_noalias(dst, src0, src1, n);                                                                        \
        return;                                                                                                    \
    }                                                                                                              \
    FALLBACK_FN(dst, src0, src1, n);                                                                               \
}

DEFINE_CHUNKED_ARITH_AA(chunked_add_f32_aa, float,    hvx_vec_add_f32_f32, hvx_add_f32_aaa)
DEFINE_CHUNKED_ARITH_AA(chunked_sub_f32_aa, float,    hvx_vec_sub_f32_f32, hvx_sub_f32_aaa)
DEFINE_CHUNKED_ARITH_AA(chunked_mul_f32_aa, float,    hvx_vec_mul_f32_f32, hvx_mul_f32_aaa)
static void chunked_div_f32_aa(uint8_t * dst, const uint8_t * src0, const uint8_t * src1, uint32_t n) { hvx_div_f32_aaa(dst, src0, src1, n); }
DEFINE_CHUNKED_ARITH_AA(chunked_add_f16_aa, _Float16, hvx_vec_add_f16_f16, hvx_add_f16_aaa)
DEFINE_CHUNKED_ARITH_AA(chunked_sub_f16_aa, _Float16, hvx_vec_sub_f16_f16, hvx_sub_f16_aaa)
DEFINE_CHUNKED_ARITH_AA(chunked_mul_f16_aa, _Float16, hvx_vec_mul_f16_f16, hvx_mul_f16_aaa)
static void chunked_div_f16_aa(uint8_t * dst, const uint8_t * src0, const uint8_t * src1, uint32_t n) { hvx_div_f16_aaa(dst, src0, src1, n); }

static void chunked_add_scalar_f32_aa(uint8_t * dst, const uint8_t * src, float val, uint32_t n)    { hvx_add_scalar_f32_aa(dst, src, val, n); }
static void chunked_sub_scalar_f32_aa(uint8_t * dst, const uint8_t * src, float val, uint32_t n)    { hvx_sub_scalar_f32_aa(dst, src, val, n); }
static void chunked_mul_scalar_f32_aa(uint8_t * dst, const uint8_t * src, float val, uint32_t n)    { hvx_mul_scalar_f32_aa(dst, src, val, n); }
static void chunked_div_scalar_f32_aa(uint8_t * dst, const uint8_t * src, float val, uint32_t n)    { hvx_mul_scalar_f32_aa(dst, src, 1.0f / val, n); }
static void chunked_add_scalar_f16_aa(uint8_t * dst, const uint8_t * src, _Float16 val, uint32_t n) { hvx_add_scalar_f16_aa(dst, src, val, n); }
static void chunked_sub_scalar_f16_aa(uint8_t * dst, const uint8_t * src, _Float16 val, uint32_t n) { hvx_sub_scalar_f16_aa(dst, src, val, n); }
static void chunked_mul_scalar_f16_aa(uint8_t * dst, const uint8_t * src, _Float16 val, uint32_t n) { hvx_mul_scalar_f16_aa(dst, src, val, n); }
static void chunked_div_scalar_f16_aa(uint8_t * dst, const uint8_t * src, _Float16 val, uint32_t n) { hvx_div_scalar_f16_aa(dst, src, val, n); }

static __attribute__((noinline)) void hvx_add_nx_f32_aa(uint8_t * restrict dst, const uint8_t * const * srcs, uint32_t n_srcs, uint32_t ne00) {
    HVX_Vector * restrict vd = (HVX_Vector *) dst;
    const uint32_t nvec = ne00 / VLEN_FP32;
    const uint32_t nloe = ne00 % VLEN_FP32;
    const HVX_Vector * s0 = (const HVX_Vector *) srcs[0];
    const HVX_Vector * s1 = (const HVX_Vector *) srcs[1];

    if (n_srcs == 8u) {
        const HVX_Vector * s2 = (const HVX_Vector *) srcs[2];
        const HVX_Vector * s3 = (const HVX_Vector *) srcs[3];
        const HVX_Vector * s4 = (const HVX_Vector *) srcs[4];
        const HVX_Vector * s5 = (const HVX_Vector *) srcs[5];
        const HVX_Vector * s6 = (const HVX_Vector *) srcs[6];
        const HVX_Vector * s7 = (const HVX_Vector *) srcs[7];
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0; i < nvec; i++) {
            HVX_Vector a0 = Q6_Vqf32_vadd_VsfVsf(s0[i], s1[i]);
            HVX_Vector a1 = Q6_Vqf32_vadd_VsfVsf(s2[i], s3[i]);
            HVX_Vector a2 = Q6_Vqf32_vadd_VsfVsf(s4[i], s5[i]);
            HVX_Vector a3 = Q6_Vqf32_vadd_VsfVsf(s6[i], s7[i]);
            HVX_Vector b0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, a1);
            HVX_Vector b1 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, a3);
            vd[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b0, b1));
        }
        if (nloe) {
            HVX_Vector a0 = Q6_Vqf32_vadd_VsfVsf(s0[nvec], s1[nvec]);
            HVX_Vector a1 = Q6_Vqf32_vadd_VsfVsf(s2[nvec], s3[nvec]);
            HVX_Vector a2 = Q6_Vqf32_vadd_VsfVsf(s4[nvec], s5[nvec]);
            HVX_Vector a3 = Q6_Vqf32_vadd_VsfVsf(s6[nvec], s7[nvec]);
            HVX_Vector b0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, a1);
            HVX_Vector b1 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, a3);
            hvx_vec_store_a(dst + (size_t) nvec * VLEN, nloe * sizeof(float),
                            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(b0, b1)));
        }
        return;
    }

    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector acc = Q6_Vqf32_vadd_VsfVsf(s0[i], s1[i]);
        for (uint32_t s = 2; s < n_srcs; s++) {
            acc = Q6_Vqf32_vadd_Vqf32Vsf(acc, ((const HVX_Vector *) srcs[s])[i]);
        }
        vd[i] = Q6_Vsf_equals_Vqf32(acc);
    }
    if (nloe) {
        HVX_Vector acc = Q6_Vqf32_vadd_VsfVsf(s0[nvec], s1[nvec]);
        for (uint32_t s = 2; s < n_srcs; s++) {
            acc = Q6_Vqf32_vadd_Vqf32Vsf(acc, ((const HVX_Vector *) srcs[s])[nvec]);
        }
        hvx_vec_store_a(dst + (size_t) nvec * VLEN, nloe * sizeof(float), Q6_Vsf_equals_Vqf32(acc));
    }
}

static __attribute__((noinline)) void hvx_add_nx_f16_aa(uint8_t * restrict dst, const uint8_t * const * srcs, uint32_t n_srcs, uint32_t ne00) {
    HVX_Vector * restrict vd = (HVX_Vector *) dst;
    const uint32_t nvec = ne00 / VLEN_FP16;
    const uint32_t nloe = ne00 % VLEN_FP16;
    const HVX_Vector * s0 = (const HVX_Vector *) srcs[0];
    const HVX_Vector * s1 = (const HVX_Vector *) srcs[1];

    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector acc = Q6_Vqf16_vadd_VhfVhf(s0[i], s1[i]);
        for (uint32_t s = 2; s < n_srcs; s++) {
            acc = Q6_Vqf16_vadd_Vqf16Vhf(acc, ((const HVX_Vector *) srcs[s])[i]);
        }
        vd[i] = Q6_Vhf_equals_Vqf16(acc);
    }
    if (nloe) {
        HVX_Vector acc = Q6_Vqf16_vadd_VhfVhf(s0[nvec], s1[nvec]);
        for (uint32_t s = 2; s < n_srcs; s++) {
            acc = Q6_Vqf16_vadd_Vqf16Vhf(acc, ((const HVX_Vector *) srcs[s])[nvec]);
        }
        hvx_vec_store_a(dst + (size_t) nvec * VLEN, nloe * sizeof(__fp16), Q6_Vhf_equals_Vqf16(acc));
    }
}

typedef void (*compute_row_bcast_t)(
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1,
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, uint32_t ne00);

#define DEFINE_COMPUTE_ROW_BCAST(NAME, HVX_FN)                                               \
static void compute_row_bcast_##NAME(                                                        \
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1,                               \
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, uint32_t ne00) {                 \
    for (uint32_t r = 0; r < n_rows; r++) {                                                  \
        HVX_FN(dst + r * dst_stride, src0 + r * src0_stride, src1, ne00);                    \
    }                                                                                        \
}

// Fast path for single-vector aligned VTCM rows (e.g. ne00 <= 32 f32): hoist src1 and write full 128B VTCM lines.
#define DEFINE_COMPUTE_ROW_BCAST_F32(NAME, OP_MACRO, HVX_FN)                                     \
static void compute_row_bcast_##NAME(                                                            \
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1,                                   \
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, uint32_t ne00) {                     \
    if (ne00 <= 32u && dst_stride == 128u && src0_stride == 128u) {                              \
        const HVX_Vector v1               = *(const HVX_Vector *) src1;                          \
        HVX_Vector * restrict vd          = (HVX_Vector *) dst;                                  \
        const HVX_Vector * restrict vs0   = (const HVX_Vector *) src0;                           \
        _Pragma("unroll(4)")                                                                     \
        for (uint32_t r = 0; r < n_rows; r++) {                                                  \
            vd[r] = OP_MACRO(vs0[r], v1);                                                        \
        }                                                                                        \
        return;                                                                                  \
    }                                                                                            \
    for (uint32_t r = 0; r < n_rows; r++) {                                                      \
        HVX_FN(dst + r * dst_stride, src0 + r * src0_stride, src1, ne00);                        \
    }                                                                                            \
}

DEFINE_COMPUTE_ROW_BCAST_F32(add_f32, hvx_vec_add_f32_f32, hvx_add_f32_aaa)
DEFINE_COMPUTE_ROW_BCAST(add_f16, hvx_add_f16_aaa)
DEFINE_COMPUTE_ROW_BCAST_F32(sub_f32, hvx_vec_sub_f32_f32, hvx_sub_f32_aaa)
DEFINE_COMPUTE_ROW_BCAST(sub_f16, hvx_sub_f16_aaa)
DEFINE_COMPUTE_ROW_BCAST_F32(mul_f32, hvx_vec_mul_f32_f32, hvx_mul_f32_aaa)
DEFINE_COMPUTE_ROW_BCAST(mul_f16, hvx_mul_f16_aaa)
DEFINE_COMPUTE_ROW_BCAST(div_f32, hvx_div_f32_aaa)
DEFINE_COMPUTE_ROW_BCAST(div_f16, hvx_div_f16_aaa)

typedef void (*compute_complex_t)(
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1_plane,
    uint32_t i01, uint32_t ne11, const struct fastdiv_values * div11, uint32_t src1_stride,
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, uint32_t ne00);

#define DEFINE_COMPUTE_COMPLEX(NAME, HVX_FN)                                                 \
static void compute_complex_##NAME(                                                          \
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1_plane,                         \
    uint32_t i01, uint32_t ne11, const struct fastdiv_values * div11, uint32_t src1_stride,  \
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, uint32_t ne00) {                 \
    uint32_t i11 = fastmodulo(i01, ne11, div11);                                             \
    for (uint32_t r = 0; r < n_rows; r++) {                                                  \
        const uint8_t * r_src1 = src1_plane + i11 * src1_stride;                             \
        HVX_FN(dst + r * dst_stride, src0 + r * src0_stride, r_src1, ne00);                  \
        if (++i11 == ne11) {                                                                 \
            i11 = 0;                                                                         \
        }                                                                                    \
    }                                                                                        \
}

DEFINE_COMPUTE_COMPLEX(add_f32, hvx_add_f32_aau)
DEFINE_COMPUTE_COMPLEX(add_f16, hvx_add_f16_aau)
DEFINE_COMPUTE_COMPLEX(sub_f32, hvx_sub_f32_aau)
DEFINE_COMPUTE_COMPLEX(sub_f16, hvx_sub_f16_aau)
DEFINE_COMPUTE_COMPLEX(mul_f32, hvx_mul_f32_aau)
DEFINE_COMPUTE_COMPLEX(mul_f16, hvx_mul_f16_aau)
DEFINE_COMPUTE_COMPLEX(div_f32, hvx_div_f32_aau)
DEFINE_COMPUTE_COMPLEX(div_f16, hvx_div_f16_aau)

typedef void (*compute_repeat_t)(
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1_plane,
    uint32_t i01, uint32_t ne11, const struct fastdiv_values * div11, uint32_t src1_stride,
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, uint32_t ne00, uint32_t ne10);

#define DEFINE_COMPUTE_REPEAT(NAME, TYPE, HVX_FN)                                            \
static void compute_repeat_##NAME(                                                           \
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1_plane,                         \
    uint32_t i01, uint32_t ne11, const struct fastdiv_values * div11, uint32_t src1_stride,  \
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, uint32_t ne00, uint32_t ne10) {  \
    uint32_t i11 = fastmodulo(i01, ne11, div11);                                             \
    for (uint32_t r = 0; r < n_rows; r++) {                                                  \
        const uint8_t * r_src1_row = src1_plane + i11 * src1_stride;                         \
        uint8_t * r_dst = dst + r * dst_stride;                                              \
        const uint8_t * r_src0 = src0 + r * src0_stride;                                     \
        for (uint32_t c = 0; c < ne00; c += ne10) {                                          \
            uint32_t len = MIN(ne10, ne00 - c);                                              \
            HVX_FN(r_dst + c * sizeof(TYPE), r_src0 + c * sizeof(TYPE), r_src1_row, len);    \
        }                                                                                    \
        if (++i11 == ne11) {                                                                 \
            i11 = 0;                                                                         \
        }                                                                                    \
    }                                                                                        \
}

DEFINE_COMPUTE_REPEAT(add_f32, float,    hvx_add_f32_uuu)
DEFINE_COMPUTE_REPEAT(add_f16, _Float16, hvx_add_f16_uuu)
DEFINE_COMPUTE_REPEAT(sub_f32, float,    hvx_sub_f32_uuu)
DEFINE_COMPUTE_REPEAT(sub_f16, _Float16, hvx_sub_f16_uuu)
DEFINE_COMPUTE_REPEAT(mul_f32, float,    hvx_mul_f32_uuu)
DEFINE_COMPUTE_REPEAT(mul_f16, _Float16, hvx_mul_f16_uuu)
DEFINE_COMPUTE_REPEAT(div_f32, float,    hvx_div_f32_uuu)
DEFINE_COMPUTE_REPEAT(div_f16, _Float16, hvx_div_f16_uuu)

static inline HVX_Vector binary_clamp_f16_finite_vec(HVX_Vector v, HVX_Vector max_f16, HVX_Vector min_f16, HVX_Vector inf) {
    const HVX_VectorPred finite  = Q6_Q_vcmp_gt_VwVw(inf, hvx_vec_abs_f32(v));
    const HVX_Vector     clamped = Q6_Vsf_vmax_VsfVsf(min_f16, Q6_Vsf_vmin_VsfVsf(max_f16, v));
    return Q6_V_vmux_QVV(finite, clamped, v);
}

#define BINARY_OP_ADD(a, b, nan_inf_mask) ((void) (nan_inf_mask), hvx_vec_add_f32_f32(a, b))
#define BINARY_OP_SUB(a, b, nan_inf_mask) ((void) (nan_inf_mask), hvx_vec_sub_f32_f32(a, b))
#define BINARY_OP_MUL(a, b, nan_inf_mask) ((void) (nan_inf_mask), hvx_vec_mul_f32_f32(a, b))
#define BINARY_OP_DIV(a, b, nan_inf_mask) hvx_vec_mul_f32_f32(a, hvx_vec_inverse_f32_guard(b, nan_inf_mask))

#define BINARY_LOAD64_A_F16(vsrc, k, s_lo, s_hi)              \
    HVX_VectorPair p_##s_lo = hvx_vec_f16_to_f32((vsrc)[k]);  \
    HVX_Vector s_lo = Q6_V_lo_W(p_##s_lo);                    \
    HVX_Vector s_hi = Q6_V_hi_W(p_##s_lo)

#define BINARY_LOAD64_A_F32(vsrc, k, s_lo, s_hi)              \
    HVX_Vector s_lo = (vsrc)[2 * (k) + 0];                    \
    HVX_Vector s_hi = (vsrc)[2 * (k) + 1]

#define BINARY_LOAD64_U_F16(src, k, s_lo, s_hi)                                               \
    HVX_VectorPair p_##s_lo = hvx_vec_f16_to_f32(hvx_vmemu((src) + (size_t) (k) * 128));      \
    HVX_Vector s_lo = Q6_V_lo_W(p_##s_lo);                                                    \
    HVX_Vector s_hi = Q6_V_hi_W(p_##s_lo)

#define BINARY_LOAD64_U_F32(src, k, s_lo, s_hi)                                               \
    HVX_Vector s_lo = hvx_vmemu((src) + (size_t) (2 * (k) + 0) * 128);                        \
    HVX_Vector s_hi = hvx_vmemu((src) + (size_t) (2 * (k) + 1) * 128)

#define BINARY_TAIL_LO_A_F16(vsrc, nvec, s_lo, s_hi)          \
    BINARY_LOAD64_A_F16(vsrc, nvec, s_lo, s_hi)
#define BINARY_TAIL_HI_A_F16(vsrc, nvec, s_hi)                \
    ((void) (vsrc), (void) (nvec), (void) (s_hi))

#define BINARY_TAIL_LO_A_F32(vsrc, nvec, s_lo, s_hi)          \
    HVX_Vector s_lo = (vsrc)[2 * (nvec)];                     \
    HVX_Vector s_hi
#define BINARY_TAIL_HI_A_F32(vsrc, nvec, s_hi)                \
    s_hi = (vsrc)[2 * (nvec) + 1]

#define BINARY_TAIL_LO_U_F16(src, nvec, s_lo, s_hi)           \
    BINARY_LOAD64_U_F16(src, nvec, s_lo, s_hi)
#define BINARY_TAIL_HI_U_F16(src, nvec, s_hi)                 \
    ((void) (src), (void) (nvec), (void) (s_hi))

#define BINARY_TAIL_LO_U_F32(src, nvec, s_lo, s_hi)                   \
    HVX_Vector s_lo = hvx_vmemu((src) + (size_t) (2 * (nvec)) * 128); \
    HVX_Vector s_hi
#define BINARY_TAIL_HI_U_F32(src, nvec, s_hi)                 \
    s_hi = hvx_vmemu((src) + (size_t) (2 * (nvec) + 1) * 128)

#define DEFINE_BINARY_MIXED_F32(NAME, T0, T1, OP, UNROLL)                                              \
static void NAME(uint8_t * dst, const uint8_t * src0, const uint8_t * src1, uint32_t n) {              \
    const HVX_Vector nan_inf_mask = Q6_V_vsplat_R(0x7f800000);                                         \
    const uint32_t nvec = n / 64;                                                                      \
    const uint32_t nloe = n % 64;                                                                      \
    if (hex_is_aligned(dst, 128) && hex_is_aligned(src0, 128) && hex_is_aligned(src1, 128)) {          \
        const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;                                 \
        const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;                                 \
        HVX_Vector * restrict vdst        = (HVX_Vector *) dst;                                        \
        UNROLL                                                                                         \
        for (uint32_t k = 0; k < nvec; k++) {                                                          \
            BINARY_LOAD64_A_##T0(vsrc0, k, s0_0, s0_1);                                                \
            BINARY_LOAD64_A_##T1(vsrc1, k, s1_0, s1_1);                                                \
            vdst[2 * k + 0] = OP(s0_0, s1_0, nan_inf_mask);                                            \
            vdst[2 * k + 1] = OP(s0_1, s1_1, nan_inf_mask);                                            \
        }                                                                                              \
        if (nloe) {                                                                                    \
            BINARY_TAIL_LO_A_##T0(vsrc0, nvec, s0_0, s0_1);                                            \
            BINARY_TAIL_LO_A_##T1(vsrc1, nvec, s1_0, s1_1);                                            \
            HVX_Vector out0 = OP(s0_0, s1_0, nan_inf_mask);                                            \
            if (nloe <= 32) {                                                                          \
                hvx_vec_store_a(&vdst[2 * nvec], nloe * sizeof(float), out0);                          \
            } else {                                                                                   \
                vdst[2 * nvec] = out0;                                                                 \
                BINARY_TAIL_HI_A_##T0(vsrc0, nvec, s0_1);                                              \
                BINARY_TAIL_HI_A_##T1(vsrc1, nvec, s1_1);                                              \
                HVX_Vector out1 = OP(s0_1, s1_1, nan_inf_mask);                                        \
                hvx_vec_store_a(&vdst[2 * nvec + 1], (nloe - 32) * sizeof(float), out1);               \
            }                                                                                          \
        }                                                                                              \
        return;                                                                                        \
    }                                                                                                  \
    for (uint32_t k = 0; k < nvec; k++) {                                                              \
        BINARY_LOAD64_U_##T0(src0, k, s0_0, s0_1);                                                     \
        BINARY_LOAD64_U_##T1(src1, k, s1_0, s1_1);                                                     \
        *(HVX_UVector *) (dst + (size_t) (2 * k + 0) * 128) = OP(s0_0, s1_0, nan_inf_mask);            \
        *(HVX_UVector *) (dst + (size_t) (2 * k + 1) * 128) = OP(s0_1, s1_1, nan_inf_mask);            \
    }                                                                                                  \
    if (nloe) {                                                                                        \
        BINARY_TAIL_LO_U_##T0(src0, nvec, s0_0, s0_1);                                                 \
        BINARY_TAIL_LO_U_##T1(src1, nvec, s1_0, s1_1);                                                 \
        HVX_Vector out0 = OP(s0_0, s1_0, nan_inf_mask);                                                \
        if (nloe <= 32) {                                                                              \
            hvx_vec_store_u(dst + (size_t) (2 * nvec) * 128, nloe * sizeof(float), out0);              \
        } else {                                                                                       \
            *(HVX_UVector *) (dst + (size_t) (2 * nvec) * 128) = out0;                                 \
            BINARY_TAIL_HI_U_##T0(src0, nvec, s0_1);                                                   \
            BINARY_TAIL_HI_U_##T1(src1, nvec, s1_1);                                                   \
            HVX_Vector out1 = OP(s0_1, s1_1, nan_inf_mask);                                            \
            hvx_vec_store_u(dst + (size_t) (2 * nvec + 1) * 128, (nloe - 32) * sizeof(float), out1);   \
        }                                                                                              \
    }                                                                                                  \
}

#define DEFINE_BINARY_MIXED_F16(NAME, T0, T1, OP, UNROLL)                                              \
static void NAME(uint8_t * dst, const uint8_t * src0, const uint8_t * src1, uint32_t n) {              \
    const HVX_Vector nan_inf_mask = Q6_V_vsplat_R(0x7f800000);                                         \
    const HVX_Vector max_f16      = hvx_vec_splat_f32(65504.0f);                                       \
    const HVX_Vector min_f16      = hvx_vec_splat_f32(-65504.0f);                                      \
    const HVX_Vector inf          = hvx_vec_splat_f32(INFINITY);                                       \
    const uint32_t nvec = n / 64;                                                                      \
    const uint32_t nloe = n % 64;                                                                      \
    if (hex_is_aligned(dst, 128) && hex_is_aligned(src0, 128) && hex_is_aligned(src1, 128)) {          \
        const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;                                 \
        const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;                                 \
        HVX_Vector * restrict vdst        = (HVX_Vector *) dst;                                        \
        UNROLL                                                                                         \
        for (uint32_t k = 0; k < nvec; k++) {                                                          \
            BINARY_LOAD64_A_##T0(vsrc0, k, s0_0, s0_1);                                                \
            BINARY_LOAD64_A_##T1(vsrc1, k, s1_0, s1_1);                                                \
            HVX_Vector out0 = OP(s0_0, s1_0, nan_inf_mask);                                            \
            HVX_Vector out1 = OP(s0_1, s1_1, nan_inf_mask);                                            \
            out0 = binary_clamp_f16_finite_vec(out0, max_f16, min_f16, inf);                           \
            out1 = binary_clamp_f16_finite_vec(out1, max_f16, min_f16, inf);                           \
            vdst[k] = hvx_vec_f32_to_f16(out0, out1);                                                  \
        }                                                                                              \
        if (nloe) {                                                                                    \
            BINARY_TAIL_LO_A_##T0(vsrc0, nvec, s0_0, s0_1);                                            \
            BINARY_TAIL_LO_A_##T1(vsrc1, nvec, s1_0, s1_1);                                            \
            HVX_Vector out0 = OP(s0_0, s1_0, nan_inf_mask);                                            \
            out0 = binary_clamp_f16_finite_vec(out0, max_f16, min_f16, inf);                           \
            HVX_Vector out1 = Q6_V_vzero();                                                            \
            if (nloe > 32) {                                                                           \
                BINARY_TAIL_HI_A_##T0(vsrc0, nvec, s0_1);                                              \
                BINARY_TAIL_HI_A_##T1(vsrc1, nvec, s1_1);                                              \
                out1 = OP(s0_1, s1_1, nan_inf_mask);                                                   \
                out1 = binary_clamp_f16_finite_vec(out1, max_f16, min_f16, inf);                       \
            }                                                                                          \
            HVX_Vector packed = hvx_vec_f32_to_f16(out0, out1);                                        \
            hvx_vec_store_a(&vdst[nvec], nloe * sizeof(_Float16), packed);                             \
        }                                                                                              \
        return;                                                                                        \
    }                                                                                                  \
    for (uint32_t k = 0; k < nvec; k++) {                                                              \
        BINARY_LOAD64_U_##T0(src0, k, s0_0, s0_1);                                                     \
        BINARY_LOAD64_U_##T1(src1, k, s1_0, s1_1);                                                     \
        HVX_Vector out0 = OP(s0_0, s1_0, nan_inf_mask);                                                \
        HVX_Vector out1 = OP(s0_1, s1_1, nan_inf_mask);                                                \
        out0 = binary_clamp_f16_finite_vec(out0, max_f16, min_f16, inf);                               \
        out1 = binary_clamp_f16_finite_vec(out1, max_f16, min_f16, inf);                               \
        *(HVX_UVector *) (dst + (size_t) k * 128) = hvx_vec_f32_to_f16(out0, out1);                    \
    }                                                                                                  \
    if (nloe) {                                                                                        \
        BINARY_TAIL_LO_U_##T0(src0, nvec, s0_0, s0_1);                                                 \
        BINARY_TAIL_LO_U_##T1(src1, nvec, s1_0, s1_1);                                                 \
        HVX_Vector out0 = OP(s0_0, s1_0, nan_inf_mask);                                                \
        out0 = binary_clamp_f16_finite_vec(out0, max_f16, min_f16, inf);                               \
        HVX_Vector out1 = Q6_V_vzero();                                                                \
        if (nloe > 32) {                                                                               \
            BINARY_TAIL_HI_U_##T0(src0, nvec, s0_1);                                                   \
            BINARY_TAIL_HI_U_##T1(src1, nvec, s1_1);                                                   \
            out1 = OP(s0_1, s1_1, nan_inf_mask);                                                       \
            out1 = binary_clamp_f16_finite_vec(out1, max_f16, min_f16, inf);                           \
        }                                                                                              \
        HVX_Vector packed = hvx_vec_f32_to_f16(out0, out1);                                            \
        hvx_vec_store_u(dst + (size_t) nvec * 128, nloe * sizeof(_Float16), packed);                   \
    }                                                                                                  \
}

#if __HVX_ARCH__ >= 79
static inline HVX_Vector binary_f16_clamp_finite(HVX_Vector a, HVX_Vector b, HVX_Vector res, HVX_Vector max_hf, HVX_Vector min_hf, HVX_Vector exp_hf) {
    const HVX_Vector     clamped = Q6_Vhf_vmax_VhfVhf(min_hf, Q6_Vhf_vmin_VhfVhf(max_hf, res));
    const HVX_VectorPred nonfin  = Q6_Q_or_QQ(
        Q6_Q_vcmp_eq_VhVh(Q6_V_vand_VV(a, exp_hf), exp_hf),
        Q6_Q_vcmp_eq_VhVh(Q6_V_vand_VV(b, exp_hf), exp_hf));
    return Q6_V_vmux_QVV(nonfin, res, clamped);
}

#define DEFINE_BINARY_MIXED_F16_F16_F16(NAME, OP_F32, OP_F16)                                          \
static void NAME(uint8_t * dst, const uint8_t * src0, const uint8_t * src1, uint32_t n) {              \
    const HVX_Vector max_hf = Q6_Vh_vsplat_R(0x7bff);                                                  \
    const HVX_Vector min_hf = Q6_Vh_vsplat_R(0xfbff);                                                  \
    const HVX_Vector exp_hf = Q6_Vh_vsplat_R(0x7c00);                                                  \
    const uint32_t nvec = n / 64;                                                                      \
    const uint32_t nloe = n % 64;                                                                      \
    if (hex_is_aligned(dst, 128) && hex_is_aligned(src0, 128) && hex_is_aligned(src1, 128)) {          \
        const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;                                 \
        const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;                                 \
        HVX_Vector * restrict vdst        = (HVX_Vector *) dst;                                        \
        _Pragma("unroll(4)")                                                                           \
        for (uint32_t k = 0; k < nvec; k++) {                                                          \
            HVX_Vector a = vsrc0[k];                                                                   \
            HVX_Vector b = vsrc1[k];                                                                   \
            vdst[k] = binary_f16_clamp_finite(a, b, OP_F16(a, b), max_hf, min_hf, exp_hf);             \
        }                                                                                              \
        if (nloe) {                                                                                    \
            HVX_Vector a = vsrc0[nvec];                                                                \
            HVX_Vector b = vsrc1[nvec];                                                                \
            HVX_Vector out = binary_f16_clamp_finite(a, b, OP_F16(a, b), max_hf, min_hf, exp_hf);      \
            hvx_vec_store_a(&vdst[nvec], nloe * sizeof(_Float16), out);                                \
        }                                                                                              \
        return;                                                                                        \
    }                                                                                                  \
    for (uint32_t k = 0; k < nvec; k++) {                                                              \
        HVX_Vector a = hvx_vmemu(src0 + (size_t) k * 128);                                             \
        HVX_Vector b = hvx_vmemu(src1 + (size_t) k * 128);                                             \
        *(HVX_UVector *) (dst + (size_t) k * 128) = binary_f16_clamp_finite(a, b, OP_F16(a, b), max_hf, min_hf, exp_hf); \
    }                                                                                                  \
    if (nloe) {                                                                                        \
        HVX_Vector a = hvx_vmemu(src0 + (size_t) nvec * 128);                                          \
        HVX_Vector b = hvx_vmemu(src1 + (size_t) nvec * 128);                                          \
        HVX_Vector out = binary_f16_clamp_finite(a, b, OP_F16(a, b), max_hf, min_hf, exp_hf);          \
        hvx_vec_store_u(dst + (size_t) nvec * 128, nloe * sizeof(_Float16), out);                      \
    }                                                                                                  \
}
#else
#define DEFINE_BINARY_MIXED_F16_F16_F16(NAME, OP, OP_F16)                                              \
static void NAME(uint8_t * dst, const uint8_t * src0, const uint8_t * src1, uint32_t n) {              \
    const HVX_Vector nan_inf_mask = Q6_V_vsplat_R(0x7f800000);                                         \
    const HVX_Vector max_f16      = hvx_vec_splat_f32(65504.0f);                                       \
    const HVX_Vector min_f16      = hvx_vec_splat_f32(-65504.0f);                                      \
    const HVX_Vector inf          = hvx_vec_splat_f32(INFINITY);                                       \
    const uint32_t nvec = n / 64;                                                                      \
    const uint32_t nloe = n % 64;                                                                      \
    if (hex_is_aligned(dst, 128) && hex_is_aligned(src0, 128) && hex_is_aligned(src1, 128)) {          \
        const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;                                 \
        const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;                                 \
        HVX_Vector * restrict vdst        = (HVX_Vector *) dst;                                        \
        _Pragma("unroll(2)")                                                                           \
        for (uint32_t k = 0; k < nvec; k++) {                                                          \
            HVX_VectorPair p0 = hvx_vec_f16_to_f32_shuff(vsrc0[k]);                                    \
            HVX_VectorPair p1 = hvx_vec_f16_to_f32_shuff(vsrc1[k]);                                    \
            HVX_Vector out0 = OP(Q6_V_lo_W(p0), Q6_V_lo_W(p1), nan_inf_mask);                          \
            HVX_Vector out1 = OP(Q6_V_hi_W(p0), Q6_V_hi_W(p1), nan_inf_mask);                          \
            out0 = binary_clamp_f16_finite_vec(out0, max_f16, min_f16, inf);                           \
            out1 = binary_clamp_f16_finite_vec(out1, max_f16, min_f16, inf);                           \
            vdst[k] = hvx_vec_f32_to_f16_shuff(out0, out1);                                            \
        }                                                                                              \
        if (nloe) {                                                                                    \
            HVX_VectorPair p0 = hvx_vec_f16_to_f32_shuff(vsrc0[nvec]);                                 \
            HVX_VectorPair p1 = hvx_vec_f16_to_f32_shuff(vsrc1[nvec]);                                 \
            HVX_Vector out0 = OP(Q6_V_lo_W(p0), Q6_V_lo_W(p1), nan_inf_mask);                          \
            HVX_Vector out1 = OP(Q6_V_hi_W(p0), Q6_V_hi_W(p1), nan_inf_mask);                          \
            out0 = binary_clamp_f16_finite_vec(out0, max_f16, min_f16, inf);                           \
            out1 = binary_clamp_f16_finite_vec(out1, max_f16, min_f16, inf);                           \
            HVX_Vector packed = hvx_vec_f32_to_f16_shuff(out0, out1);                                  \
            hvx_vec_store_a(&vdst[nvec], nloe * sizeof(_Float16), packed);                             \
        }                                                                                              \
        return;                                                                                        \
    }                                                                                                  \
    for (uint32_t k = 0; k < nvec; k++) {                                                              \
        HVX_VectorPair p0 = hvx_vec_f16_to_f32_shuff(hvx_vmemu(src0 + (size_t) k * 128));              \
        HVX_VectorPair p1 = hvx_vec_f16_to_f32_shuff(hvx_vmemu(src1 + (size_t) k * 128));              \
        HVX_Vector out0 = OP(Q6_V_lo_W(p0), Q6_V_lo_W(p1), nan_inf_mask);                              \
        HVX_Vector out1 = OP(Q6_V_hi_W(p0), Q6_V_hi_W(p1), nan_inf_mask);                              \
        out0 = binary_clamp_f16_finite_vec(out0, max_f16, min_f16, inf);                               \
        out1 = binary_clamp_f16_finite_vec(out1, max_f16, min_f16, inf);                               \
        *(HVX_UVector *) (dst + (size_t) k * 128) = hvx_vec_f32_to_f16_shuff(out0, out1);              \
    }                                                                                                  \
    if (nloe) {                                                                                        \
        HVX_VectorPair p0 = hvx_vec_f16_to_f32_shuff(hvx_vmemu(src0 + (size_t) nvec * 128));           \
        HVX_VectorPair p1 = hvx_vec_f16_to_f32_shuff(hvx_vmemu(src1 + (size_t) nvec * 128));           \
        HVX_Vector out0 = OP(Q6_V_lo_W(p0), Q6_V_lo_W(p1), nan_inf_mask);                              \
        HVX_Vector out1 = OP(Q6_V_hi_W(p0), Q6_V_hi_W(p1), nan_inf_mask);                              \
        out0 = binary_clamp_f16_finite_vec(out0, max_f16, min_f16, inf);                               \
        out1 = binary_clamp_f16_finite_vec(out1, max_f16, min_f16, inf);                               \
        HVX_Vector packed = hvx_vec_f32_to_f16_shuff(out0, out1);                                      \
        hvx_vec_store_u(dst + (size_t) nvec * 128, nloe * sizeof(_Float16), packed);                   \
    }                                                                                                  \
}
#endif

#if __HVX_ARCH__ >= 79
#define DEFINE_BINARY_F16_F16_F32_QF32(NAME, QF_OP)                                                    \
static void NAME(uint8_t * dst, const uint8_t * src0, const uint8_t * src1, uint32_t n) {              \
    const HVX_Vector one = hvx_vec_splat_f16(1.0);                                                     \
    const uint32_t nvec  = n / 64;                                                                     \
    const uint32_t nloe  = n % 64;                                                                     \
    if (hex_is_aligned(dst, 128) && hex_is_aligned(src0, 128) && hex_is_aligned(src1, 128)) {          \
        const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;                                 \
        const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;                                 \
        HVX_Vector * restrict vdst        = (HVX_Vector *) dst;                                        \
        _Pragma("unroll(2)")                                                                           \
        for (uint32_t k = 0; k < nvec; k++) {                                                          \
            HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vsrc0[k]), one);                  \
            HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vsrc1[k]), one);                  \
            vdst[2 * k + 0] = Q6_Vsf_equals_Vqf32(QF_OP(Q6_V_lo_W(p0), Q6_V_lo_W(p1)));                \
            vdst[2 * k + 1] = Q6_Vsf_equals_Vqf32(QF_OP(Q6_V_hi_W(p0), Q6_V_hi_W(p1)));                \
        }                                                                                              \
        if (nloe) {                                                                                    \
            HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vsrc0[nvec]), one);               \
            HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(vsrc1[nvec]), one);               \
            HVX_Vector out0 = Q6_Vsf_equals_Vqf32(QF_OP(Q6_V_lo_W(p0), Q6_V_lo_W(p1)));                \
            if (nloe <= 32) {                                                                          \
                hvx_vec_store_a(&vdst[2 * nvec], nloe * sizeof(float), out0);                          \
            } else {                                                                                   \
                vdst[2 * nvec] = out0;                                                                 \
                HVX_Vector out1 = Q6_Vsf_equals_Vqf32(QF_OP(Q6_V_hi_W(p0), Q6_V_hi_W(p1)));            \
                hvx_vec_store_a(&vdst[2 * nvec + 1], (nloe - 32) * sizeof(float), out1);               \
            }                                                                                          \
        }                                                                                              \
        return;                                                                                        \
    }                                                                                                  \
    for (uint32_t k = 0; k < nvec; k++) {                                                              \
        HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(hvx_vmemu(src0 + (size_t) k * 128)), one); \
        HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(hvx_vmemu(src1 + (size_t) k * 128)), one); \
        *(HVX_UVector *) (dst + (size_t) (2 * k + 0) * 128) = Q6_Vsf_equals_Vqf32(QF_OP(Q6_V_lo_W(p0), Q6_V_lo_W(p1))); \
        *(HVX_UVector *) (dst + (size_t) (2 * k + 1) * 128) = Q6_Vsf_equals_Vqf32(QF_OP(Q6_V_hi_W(p0), Q6_V_hi_W(p1))); \
    }                                                                                                  \
    if (nloe) {                                                                                        \
        HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(hvx_vmemu(src0 + (size_t) nvec * 128)), one); \
        HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(hvx_vmemu(src1 + (size_t) nvec * 128)), one); \
        HVX_Vector out0 = Q6_Vsf_equals_Vqf32(QF_OP(Q6_V_lo_W(p0), Q6_V_lo_W(p1)));                    \
        if (nloe <= 32) {                                                                              \
            hvx_vec_store_u(dst + (size_t) (2 * nvec) * 128, nloe * sizeof(float), out0);              \
        } else {                                                                                       \
            *(HVX_UVector *) (dst + (size_t) (2 * nvec) * 128) = out0;                                 \
            HVX_Vector out1 = Q6_Vsf_equals_Vqf32(QF_OP(Q6_V_hi_W(p0), Q6_V_hi_W(p1)));                \
            hvx_vec_store_u(dst + (size_t) (2 * nvec + 1) * 128, (nloe - 32) * sizeof(float), out1);   \
        }                                                                                              \
    }                                                                                                  \
}

DEFINE_BINARY_F16_F16_F32_QF32(binary_add_f16_f16_f32, Q6_Vqf32_vadd_Vqf32Vqf32)
DEFINE_BINARY_F16_F16_F32_QF32(binary_sub_f16_f16_f32, Q6_Vqf32_vsub_Vqf32Vqf32)
#else
DEFINE_BINARY_MIXED_F32(binary_add_f16_f16_f32, F16, F16, BINARY_OP_ADD, _Pragma("unroll(2)"))
DEFINE_BINARY_MIXED_F32(binary_sub_f16_f16_f32, F16, F16, BINARY_OP_SUB, _Pragma("unroll(2)"))
#endif

static void binary_mul_f16_f16_f32(uint8_t * dst, const uint8_t * src0, const uint8_t * src1, uint32_t n) {
    const uint32_t nvec = n / 64;
    const uint32_t nloe = n % 64;
    if (hex_is_aligned(dst, 128) && hex_is_aligned(src0, 128) && hex_is_aligned(src1, 128)) {
        const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;
        const HVX_Vector * restrict vsrc1 = (const HVX_Vector *) src1;
        HVX_Vector * restrict vdst        = (HVX_Vector *) dst;
        _Pragma("unroll(2)")
        for (uint32_t k = 0; k < nvec; k++) {
            HVX_VectorPair p = hvx_vec_mul_f16_f16_to_f32_pair(vsrc0[k], vsrc1[k]);
            vdst[2 * k + 0] = Q6_V_lo_W(p);
            vdst[2 * k + 1] = Q6_V_hi_W(p);
        }
        if (nloe) {
            HVX_VectorPair p = hvx_vec_mul_f16_f16_to_f32_pair(vsrc0[nvec], vsrc1[nvec]);
            if (nloe <= 32) {
                hvx_vec_store_a(&vdst[2 * nvec], nloe * sizeof(float), Q6_V_lo_W(p));
            } else {
                vdst[2 * nvec] = Q6_V_lo_W(p);
                hvx_vec_store_a(&vdst[2 * nvec + 1], (nloe - 32) * sizeof(float), Q6_V_hi_W(p));
            }
        }
        return;
    }
    for (uint32_t k = 0; k < nvec; k++) {
        HVX_VectorPair p = hvx_vec_mul_f16_f16_to_f32_pair(hvx_vmemu(src0 + (size_t) k * 128), hvx_vmemu(src1 + (size_t) k * 128));
        *(HVX_UVector *) (dst + (size_t) (2 * k + 0) * 128) = Q6_V_lo_W(p);
        *(HVX_UVector *) (dst + (size_t) (2 * k + 1) * 128) = Q6_V_hi_W(p);
    }
    if (nloe) {
        HVX_VectorPair p = hvx_vec_mul_f16_f16_to_f32_pair(hvx_vmemu(src0 + (size_t) nvec * 128), hvx_vmemu(src1 + (size_t) nvec * 128));
        if (nloe <= 32) {
            hvx_vec_store_u(dst + (size_t) (2 * nvec) * 128, nloe * sizeof(float), Q6_V_lo_W(p));
        } else {
            *(HVX_UVector *) (dst + (size_t) (2 * nvec) * 128) = Q6_V_lo_W(p);
            hvx_vec_store_u(dst + (size_t) (2 * nvec + 1) * 128, (nloe - 32) * sizeof(float), Q6_V_hi_W(p));
        }
    }
}

#define DEFINE_BINARY_MIXED_OP_NO_F16_F16_F32(OP_NAME, OP, UNROLL)                  \
    DEFINE_BINARY_MIXED_F16(binary_##OP_NAME##_f16_f32_f16, F16, F32, OP, UNROLL)   \
    DEFINE_BINARY_MIXED_F32(binary_##OP_NAME##_f16_f32_f32, F16, F32, OP, UNROLL)   \
    DEFINE_BINARY_MIXED_F16(binary_##OP_NAME##_f32_f16_f16, F32, F16, OP, UNROLL)   \
    DEFINE_BINARY_MIXED_F32(binary_##OP_NAME##_f32_f16_f32, F32, F16, OP, UNROLL)   \
    DEFINE_BINARY_MIXED_F16(binary_##OP_NAME##_f32_f32_f16, F32, F32, OP, UNROLL)

#define DEFINE_BINARY_MIXED_OP(OP_NAME, OP, UNROLL)                                 \
    DEFINE_BINARY_MIXED_OP_NO_F16_F16_F32(OP_NAME, OP, UNROLL)                      \
    DEFINE_BINARY_MIXED_F32(binary_##OP_NAME##_f16_f16_f32, F16, F16, OP, UNROLL)

DEFINE_BINARY_MIXED_OP_NO_F16_F16_F32(add, BINARY_OP_ADD, _Pragma("unroll(2)"))
DEFINE_BINARY_MIXED_OP_NO_F16_F16_F32(sub, BINARY_OP_SUB, _Pragma("unroll(2)"))
DEFINE_BINARY_MIXED_OP_NO_F16_F16_F32(mul, BINARY_OP_MUL, _Pragma("unroll(2)"))
DEFINE_BINARY_MIXED_OP(div, BINARY_OP_DIV, )
DEFINE_BINARY_MIXED_F16_F16_F16(binary_add_f16_f16_f16, BINARY_OP_ADD, hvx_vec_add_f16_f16)
DEFINE_BINARY_MIXED_F16_F16_F16(binary_mul_f16_f16_f16, BINARY_OP_MUL, hvx_vec_mul_f16_f16)

#define DEFINE_COMPUTE_MIXED_SHAPES(OP_NAME, TYPES)                                                     \
    DEFINE_COMPUTE_SAME_SHAPE(OP_NAME##_##TYPES, binary_##OP_NAME##_##TYPES)                            \
    DEFINE_COMPUTE_ROW_BCAST(OP_NAME##_##TYPES, binary_##OP_NAME##_##TYPES)                             \
    DEFINE_COMPUTE_COMPLEX(OP_NAME##_##TYPES, binary_##OP_NAME##_##TYPES)

#define DEFINE_COMPUTE_MIXED_REPEAT(OP_NAME, TYPES, DST_TYPE, SRC0_TYPE)                               \
static void compute_repeat_##OP_NAME##_##TYPES(                                                        \
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1_plane,                                   \
    uint32_t i01, uint32_t ne11, const struct fastdiv_values * div11, uint32_t src1_stride,            \
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, uint32_t ne00, uint32_t ne10) {            \
    uint32_t i11 = fastmodulo(i01, ne11, div11);                                                       \
    for (uint32_t r = 0; r < n_rows; r++) {                                                            \
        const uint8_t * r_src1 = src1_plane + i11 * src1_stride;                                       \
        for (uint32_t c = 0; c < ne00; c += ne10) {                                                    \
            binary_##OP_NAME##_##TYPES(dst + r * dst_stride + (size_t) c * sizeof(DST_TYPE),           \
                src0 + r * src0_stride + (size_t) c * sizeof(SRC0_TYPE), r_src1, MIN(ne10, ne00 - c)); \
        }                                                                                              \
        if (++i11 == ne11) {                                                                           \
            i11 = 0;                                                                                   \
        }                                                                                              \
    }                                                                                                  \
}

#define DEFINE_COMPUTE_ROW_BCAST_F16_F32_F32(OP_NAME, OP_MACRO)                                  \
static void compute_row_bcast_##OP_NAME##_f16_f32_f32(                                           \
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1,                                   \
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, uint32_t ne00) {                     \
    if (ne00 <= 32u && dst_stride == 128u && src0_stride == 128u) {                              \
        const HVX_Vector v1               = *(const HVX_Vector *) src1;                          \
        HVX_Vector * restrict vd          = (HVX_Vector *) dst;                                  \
        const HVX_Vector * restrict vs0   = (const HVX_Vector *) src0;                           \
        _Pragma("unroll(2)")                                                                     \
        for (uint32_t r = 0; r < n_rows; r++) {                                                  \
            HVX_VectorPair p = hvx_vec_f16_to_f32(vs0[r]);                                       \
            vd[r] = OP_MACRO(Q6_V_lo_W(p), v1);                                                  \
        }                                                                                        \
        return;                                                                                  \
    }                                                                                            \
    for (uint32_t r = 0; r < n_rows; r++) {                                                      \
        binary_##OP_NAME##_f16_f32_f32(dst + r * dst_stride, src0 + r * src0_stride, src1, ne00);\
    }                                                                                            \
}

#define DEFINE_COMPUTE_MIXED_SHAPES_NO_BCAST(OP_NAME, TYPES)                                            \
    DEFINE_COMPUTE_SAME_SHAPE(OP_NAME##_##TYPES, binary_##OP_NAME##_##TYPES)                            \
    DEFINE_COMPUTE_COMPLEX(OP_NAME##_##TYPES, binary_##OP_NAME##_##TYPES)

#define DEFINE_COMPUTE_MIXED_ALL_ARITH(OP_NAME, OP_MACRO)                 \
    DEFINE_COMPUTE_MIXED_SHAPES(OP_NAME, f16_f32_f16)                     \
    DEFINE_COMPUTE_MIXED_SHAPES_NO_BCAST(OP_NAME, f16_f32_f32)            \
    DEFINE_COMPUTE_ROW_BCAST_F16_F32_F32(OP_NAME, OP_MACRO)               \
    DEFINE_COMPUTE_MIXED_SHAPES(OP_NAME, f32_f16_f16)                     \
    DEFINE_COMPUTE_MIXED_SHAPES(OP_NAME, f32_f16_f32)                     \
    DEFINE_COMPUTE_MIXED_SHAPES(OP_NAME, f16_f16_f32)                     \
    DEFINE_COMPUTE_MIXED_SHAPES(OP_NAME, f32_f32_f16)                     \
    DEFINE_COMPUTE_MIXED_REPEAT(OP_NAME, f16_f32_f16, _Float16, _Float16) \
    DEFINE_COMPUTE_MIXED_REPEAT(OP_NAME, f16_f32_f32, float, _Float16)    \
    DEFINE_COMPUTE_MIXED_REPEAT(OP_NAME, f32_f16_f16, _Float16, float)    \
    DEFINE_COMPUTE_MIXED_REPEAT(OP_NAME, f32_f16_f32, float, float)       \
    DEFINE_COMPUTE_MIXED_REPEAT(OP_NAME, f16_f16_f32, float, _Float16)    \
    DEFINE_COMPUTE_MIXED_REPEAT(OP_NAME, f32_f32_f16, _Float16, float)

#define DEFINE_COMPUTE_MIXED_ALL(OP_NAME)                                 \
    DEFINE_COMPUTE_MIXED_SHAPES(OP_NAME, f16_f32_f16)                     \
    DEFINE_COMPUTE_MIXED_SHAPES(OP_NAME, f16_f32_f32)                     \
    DEFINE_COMPUTE_MIXED_SHAPES(OP_NAME, f32_f16_f16)                     \
    DEFINE_COMPUTE_MIXED_SHAPES(OP_NAME, f32_f16_f32)                     \
    DEFINE_COMPUTE_MIXED_SHAPES(OP_NAME, f16_f16_f32)                     \
    DEFINE_COMPUTE_MIXED_SHAPES(OP_NAME, f32_f32_f16)                     \
    DEFINE_COMPUTE_MIXED_REPEAT(OP_NAME, f16_f32_f16, _Float16, _Float16) \
    DEFINE_COMPUTE_MIXED_REPEAT(OP_NAME, f16_f32_f32, float, _Float16)    \
    DEFINE_COMPUTE_MIXED_REPEAT(OP_NAME, f32_f16_f16, _Float16, float)    \
    DEFINE_COMPUTE_MIXED_REPEAT(OP_NAME, f32_f16_f32, float, float)       \
    DEFINE_COMPUTE_MIXED_REPEAT(OP_NAME, f16_f16_f32, float, _Float16)    \
    DEFINE_COMPUTE_MIXED_REPEAT(OP_NAME, f32_f32_f16, _Float16, float)

DEFINE_COMPUTE_MIXED_ALL_ARITH(add, hvx_vec_add_f32_f32)
DEFINE_COMPUTE_MIXED_ALL_ARITH(sub, hvx_vec_sub_f32_f32)
DEFINE_COMPUTE_MIXED_ALL_ARITH(mul, hvx_vec_mul_f32_f32)
DEFINE_COMPUTE_MIXED_ALL(div)

#define DEFINE_BINARY_MIXED_SCALAR_F16_F16(NAME, OP)                                  \
static void NAME(uint8_t * dst, const uint8_t * src0, float val, uint32_t n) {        \
    const HVX_Vector nan_inf_mask = Q6_V_vsplat_R(0x7f800000);                        \
    const HVX_Vector val_vec      = hvx_vec_splat_f32(val);                           \
    const HVX_Vector max_f16      = hvx_vec_splat_f32(65504.0f);                      \
    const HVX_Vector min_f16      = hvx_vec_splat_f32(-65504.0f);                     \
    const HVX_Vector inf          = hvx_vec_splat_f32(INFINITY);                      \
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;                    \
    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;                           \
    const uint32_t nvec = n / 64;                                                     \
    const uint32_t nloe = n % 64;                                                     \
    _Pragma("unroll(2)")                                                              \
    for (uint32_t k = 0; k < nvec; k++) {                                             \
        HVX_VectorPair pair = hvx_vec_f16_to_f32_shuff(vsrc0[k]);                     \
        HVX_Vector out0 = OP(Q6_V_lo_W(pair), val_vec, nan_inf_mask);                 \
        HVX_Vector out1 = OP(Q6_V_hi_W(pair), val_vec, nan_inf_mask);                 \
        out0 = binary_clamp_f16_finite_vec(out0, max_f16, min_f16, inf);              \
        out1 = binary_clamp_f16_finite_vec(out1, max_f16, min_f16, inf);              \
        vdst[k] = hvx_vec_f32_to_f16_shuff(out0, out1);                               \
    }                                                                                 \
    if (nloe) {                                                                       \
        HVX_VectorPair pair = hvx_vec_f16_to_f32_shuff(vsrc0[nvec]);                  \
        HVX_Vector out0 = OP(Q6_V_lo_W(pair), val_vec, nan_inf_mask);                 \
        HVX_Vector out1 = OP(Q6_V_hi_W(pair), val_vec, nan_inf_mask);                 \
        out0 = binary_clamp_f16_finite_vec(out0, max_f16, min_f16, inf);              \
        out1 = binary_clamp_f16_finite_vec(out1, max_f16, min_f16, inf);              \
        HVX_Vector packed = hvx_vec_f32_to_f16_shuff(out0, out1);                     \
        hvx_vec_store_a(&vdst[nvec], nloe * sizeof(_Float16), packed);                \
    }                                                                                 \
}

#define DEFINE_BINARY_MIXED_SCALAR_F16_F32(NAME, OP)                                  \
static void NAME(uint8_t * dst, const uint8_t * src0, float val, uint32_t n) {        \
    const HVX_Vector nan_inf_mask = Q6_V_vsplat_R(0x7f800000);                        \
    const HVX_Vector val_vec      = hvx_vec_splat_f32(val);                           \
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;                    \
    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;                           \
    const uint32_t nvec = n / 64;                                                     \
    const uint32_t nloe = n % 64;                                                     \
    _Pragma("unroll(2)")                                                              \
    for (uint32_t k = 0; k < nvec; k++) {                                             \
        HVX_VectorPair pair = hvx_vec_f16_to_f32(vsrc0[k]);                           \
        vdst[2 * k + 0] = OP(Q6_V_lo_W(pair), val_vec, nan_inf_mask);                 \
        vdst[2 * k + 1] = OP(Q6_V_hi_W(pair), val_vec, nan_inf_mask);                 \
    }                                                                                 \
    if (nloe) {                                                                       \
        HVX_VectorPair pair = hvx_vec_f16_to_f32(vsrc0[nvec]);                        \
        HVX_Vector out0 = OP(Q6_V_lo_W(pair), val_vec, nan_inf_mask);                 \
        if (nloe <= 32) {                                                             \
            hvx_vec_store_a(&vdst[2 * nvec], nloe * sizeof(float), out0);             \
        } else {                                                                      \
            vdst[2 * nvec] = out0;                                                    \
            HVX_Vector out1 = OP(Q6_V_hi_W(pair), val_vec, nan_inf_mask);             \
            hvx_vec_store_a(&vdst[2 * nvec + 1], (nloe - 32) * sizeof(float), out1);  \
        }                                                                             \
    }                                                                                 \
}

#define DEFINE_BINARY_MIXED_SCALAR_F32_F16(NAME, OP)                                  \
static void NAME(uint8_t * dst, const uint8_t * src0, float val, uint32_t n) {        \
    const HVX_Vector nan_inf_mask = Q6_V_vsplat_R(0x7f800000);                        \
    const HVX_Vector val_vec      = hvx_vec_splat_f32(val);                           \
    const HVX_Vector max_f16      = hvx_vec_splat_f32(65504.0f);                      \
    const HVX_Vector min_f16      = hvx_vec_splat_f32(-65504.0f);                     \
    const HVX_Vector inf          = hvx_vec_splat_f32(INFINITY);                      \
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;                    \
    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;                           \
    const uint32_t nvec = n / 64;                                                     \
    const uint32_t nloe = n % 64;                                                     \
    _Pragma("unroll(2)")                                                              \
    for (uint32_t k = 0; k < nvec; k++) {                                             \
        HVX_Vector out0 = OP(vsrc0[2 * k + 0], val_vec, nan_inf_mask);                \
        HVX_Vector out1 = OP(vsrc0[2 * k + 1], val_vec, nan_inf_mask);                \
        out0 = binary_clamp_f16_finite_vec(out0, max_f16, min_f16, inf);              \
        out1 = binary_clamp_f16_finite_vec(out1, max_f16, min_f16, inf);              \
        vdst[k] = hvx_vec_f32_to_f16(out0, out1);                                     \
    }                                                                                 \
    if (nloe) {                                                                       \
        HVX_Vector out0 = OP(vsrc0[2 * nvec], val_vec, nan_inf_mask);                 \
        out0 = binary_clamp_f16_finite_vec(out0, max_f16, min_f16, inf);              \
        HVX_Vector out1 = Q6_V_vzero();                                               \
        if (nloe > 32) {                                                              \
            out1 = OP(vsrc0[2 * nvec + 1], val_vec, nan_inf_mask);                    \
            out1 = binary_clamp_f16_finite_vec(out1, max_f16, min_f16, inf);          \
        }                                                                             \
        HVX_Vector packed = hvx_vec_f32_to_f16(out0, out1);                           \
        hvx_vec_store_a(&vdst[nvec], nloe * sizeof(_Float16), packed);                \
    }                                                                                 \
}

#define DEFINE_BINARY_MIXED_SCALAR_F32_F32(NAME, OP)                                  \
static void NAME(uint8_t * dst, const uint8_t * src0, float val, uint32_t n) {        \
    const HVX_Vector nan_inf_mask = Q6_V_vsplat_R(0x7f800000);                        \
    const HVX_Vector val_vec      = hvx_vec_splat_f32(val);                           \
    const HVX_Vector * restrict vsrc0 = (const HVX_Vector *) src0;                    \
    HVX_Vector * restrict vdst        = (HVX_Vector *) dst;                           \
    const uint32_t nvec = n / 32;                                                     \
    const uint32_t nloe = n % 32;                                                     \
    _Pragma("unroll(2)")                                                              \
    for (uint32_t k = 0; k < nvec; k++) {                                             \
        vdst[k] = OP(vsrc0[k], val_vec, nan_inf_mask);                                \
    }                                                                                 \
    if (nloe) {                                                                       \
        HVX_Vector out = OP(vsrc0[nvec], val_vec, nan_inf_mask);                      \
        hvx_vec_store_a(&vdst[nvec], nloe * sizeof(float), out);                      \
    }                                                                                 \
}

#define DEFINE_COMPUTE_MIXED_SCALAR(NAME, SRC0_TYPE, DST_TYPE, FN)                                  \
static void compute_scalar_##NAME(                                                                  \
    uint8_t * dst, const uint8_t * src0, const void * s1_table,                                     \
    uint32_t cur_i11, uint32_t ne11, uint32_t n_rows,                                               \
    size_t dst_stride, size_t src0_stride, uint32_t ne00) {                                         \
    const float * table = (const float *) s1_table;                                                 \
    for (uint32_t r = 0; r < n_rows; r++) {                                                         \
        FN(dst + r * dst_stride, src0 + r * src0_stride, table[cur_i11], ne00);                     \
        if (ne11 > 1 && ++cur_i11 == ne11) cur_i11 = 0;                                             \
    }                                                                                               \
}

#define DEFINE_COMPUTE_MIXED_SCALAR_OP(OP_NAME, OP)                                                           \
    DEFINE_BINARY_MIXED_SCALAR_F16_F16(binary_scalar_##OP_NAME##_f16_f16, OP)                                 \
    DEFINE_BINARY_MIXED_SCALAR_F16_F32(binary_scalar_##OP_NAME##_f16_f32, OP)                                 \
    DEFINE_BINARY_MIXED_SCALAR_F32_F16(binary_scalar_##OP_NAME##_f32_f16, OP)                                 \
    DEFINE_BINARY_MIXED_SCALAR_F32_F32(binary_scalar_##OP_NAME##_f32_f32, OP)                                 \
    DEFINE_COMPUTE_MIXED_SCALAR(OP_NAME##_f16_f32_f16, _Float16, _Float16, binary_scalar_##OP_NAME##_f16_f16) \
    DEFINE_COMPUTE_MIXED_SCALAR(OP_NAME##_f16_f32_f32, _Float16, float, binary_scalar_##OP_NAME##_f16_f32)    \
    DEFINE_COMPUTE_MIXED_SCALAR(OP_NAME##_f32_f16_f16, float, _Float16, binary_scalar_##OP_NAME##_f32_f16)    \
    DEFINE_COMPUTE_MIXED_SCALAR(OP_NAME##_f32_f16_f32, float, float, binary_scalar_##OP_NAME##_f32_f32)       \
    DEFINE_COMPUTE_MIXED_SCALAR(OP_NAME##_f16_f16_f32, _Float16, float, binary_scalar_##OP_NAME##_f16_f32)    \
    DEFINE_COMPUTE_MIXED_SCALAR(OP_NAME##_f32_f32_f16, float, _Float16, binary_scalar_##OP_NAME##_f32_f16)

DEFINE_COMPUTE_MIXED_SCALAR_OP(add, BINARY_OP_ADD)
DEFINE_COMPUTE_MIXED_SCALAR_OP(sub, BINARY_OP_SUB)
DEFINE_COMPUTE_MIXED_SCALAR_OP(mul, BINARY_OP_MUL)
DEFINE_COMPUTE_MIXED_SCALAR_OP(div, BINARY_OP_DIV)

typedef void (*compute_add_id_t)(
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1_data, const int32_t * src2_ids,
    uint32_t i01, uint32_t i02, uint32_t ne01, uint32_t src1_stride,
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, uint32_t ne00);

#define DEFINE_ADD_ID_COPY(NAME, STMT)                                                                  \
static __attribute__((noinline)) void add_id_copy_##NAME(uint8_t * dst, const uint8_t * src, uint32_t n) { \
    STMT;                                                                                               \
}

DEFINE_ADD_ID_COPY(f16_f16, hvx_copy_f16_aa(dst, src, n))
DEFINE_ADD_ID_COPY(f32_f32, hvx_copy_f32_aa(dst, src, n))
DEFINE_ADD_ID_COPY(f16_f32, binary_scalar_add_f16_f32(dst, src, 0.0f, n))
DEFINE_ADD_ID_COPY(f32_f16, binary_scalar_add_f32_f16(dst, src, 0.0f, n))

#define DEFINE_COMPUTE_ADD_ID(NAME, ADD_FN, COPY_FN)                                          \
static void compute_add_id_##NAME(                                                            \
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1_data, const int32_t * src2_ids, \
    uint32_t i01, uint32_t i02, uint32_t ne01, uint32_t src1_stride,                          \
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, uint32_t ne00) {                  \
    const int32_t * row_ids = src2_ids + i02 * ne01 + i01;                                    \
    int32_t neg_mask = 0;                                                                     \
    for (uint32_t r = 0; r < n_rows; r++) {                                                   \
        neg_mask |= row_ids[r];                                                               \
    }                                                                                         \
    if (__builtin_expect(neg_mask >= 0, 1)) {                                                 \
        for (uint32_t r = 0; r < n_rows; r++) {                                               \
            ADD_FN(dst + r * dst_stride, src0 + r * src0_stride,                              \
                   src1_data + row_ids[r] * src1_stride, ne00);                               \
        }                                                                                     \
        return;                                                                               \
    }                                                                                         \
    for (uint32_t r = 0; r < n_rows; r++) {                                                   \
        const int32_t idx = row_ids[r];                                                       \
        const uint8_t * r_src0 = src0 + r * src0_stride;                                      \
        uint8_t * r_dst = dst + r * dst_stride;                                               \
        if (idx < 0) {                                                                        \
            COPY_FN(r_dst, r_src0, ne00);                                                     \
            continue;                                                                         \
        }                                                                                     \
        const uint8_t * r_src1 = src1_data + idx * src1_stride;                               \
        ADD_FN(r_dst, r_src0, r_src1, ne00);                                                  \
    }                                                                                         \
}

DEFINE_COMPUTE_ADD_ID(f16_f16_f16, binary_add_f16_f16_f16,     add_id_copy_f16_f16)
DEFINE_COMPUTE_ADD_ID(f32_f32_f32, hvx_add_f32_aaa,             hvx_copy_f32_aa)
DEFINE_COMPUTE_ADD_ID(f16_f16_f32, binary_add_f16_f16_f32,     add_id_copy_f16_f32)
DEFINE_COMPUTE_ADD_ID(f16_f32_f16, binary_add_f16_f32_f16,     add_id_copy_f16_f16)
DEFINE_COMPUTE_ADD_ID(f16_f32_f32, binary_add_f16_f32_f32,     add_id_copy_f16_f32)
DEFINE_COMPUTE_ADD_ID(f32_f16_f16, binary_add_f32_f16_f16,     add_id_copy_f32_f16)
DEFINE_COMPUTE_ADD_ID(f32_f16_f32, binary_add_f32_f16_f32,     add_id_copy_f32_f32)
DEFINE_COMPUTE_ADD_ID(f32_f32_f16, binary_add_f32_f32_f16,     add_id_copy_f32_f16)

#define DEFINE_COMPUTE_MUL_ID(NAME, MUL_FN, COPY_FN)                                          \
static void compute_mul_id_##NAME(                                                            \
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1_data, const int32_t * src2_ids, \
    uint32_t i01, uint32_t i02, uint32_t ne01, uint32_t src1_stride,                          \
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, uint32_t ne00) {                  \
    const int32_t * row_ids = src2_ids + i02 * ne01 + i01;                                    \
    int32_t neg_mask = 0;                                                                     \
    for (uint32_t r = 0; r < n_rows; r++) {                                                   \
        neg_mask |= row_ids[r];                                                               \
    }                                                                                         \
    if (__builtin_expect(neg_mask >= 0, 1)) {                                                 \
        for (uint32_t r = 0; r < n_rows; r++) {                                               \
            MUL_FN(dst + r * dst_stride, src0 + r * src0_stride,                              \
                   src1_data + row_ids[r] * src1_stride, ne00);                               \
        }                                                                                     \
        return;                                                                               \
    }                                                                                         \
    for (uint32_t r = 0; r < n_rows; r++) {                                                   \
        const int32_t idx = row_ids[r];                                                       \
        const uint8_t * r_src0 = src0 + r * src0_stride;                                      \
        uint8_t * r_dst = dst + r * dst_stride;                                               \
        if (idx < 0) {                                                                        \
            COPY_FN(r_dst, r_src0, ne00);                                                     \
            continue;                                                                         \
        }                                                                                     \
        const uint8_t * r_src1 = src1_data + idx * src1_stride;                               \
        MUL_FN(r_dst, r_src0, r_src1, ne00);                                                  \
    }                                                                                         \
}

DEFINE_COMPUTE_MUL_ID(f16_f16_f16, binary_mul_f16_f16_f16, add_id_copy_f16_f16)
DEFINE_COMPUTE_MUL_ID(f32_f32_f32, hvx_mul_f32_aaa,        hvx_copy_f32_aa)
DEFINE_COMPUTE_MUL_ID(f16_f16_f32, binary_mul_f16_f16_f32, add_id_copy_f16_f32)
DEFINE_COMPUTE_MUL_ID(f16_f32_f16, binary_mul_f16_f32_f16, add_id_copy_f16_f16)
DEFINE_COMPUTE_MUL_ID(f16_f32_f32, binary_mul_f16_f32_f32, add_id_copy_f16_f32)
DEFINE_COMPUTE_MUL_ID(f32_f16_f16, binary_mul_f32_f16_f16, add_id_copy_f32_f16)
DEFINE_COMPUTE_MUL_ID(f32_f16_f32, binary_mul_f32_f16_f32, add_id_copy_f32_f32)
DEFINE_COMPUTE_MUL_ID(f32_f32_f16, binary_mul_f32_f32_f16, add_id_copy_f32_f16)

#define DEFINE_COMPUTE_MUL_ID_SCALAR(NAME, TYPE, MUL_FN, COPY_FN)                             \
static void compute_mul_id_scalar_##NAME(                                                     \
    uint8_t * dst, const uint8_t * src0, const uint8_t * src1_data, const int32_t * src2_ids, \
    uint32_t i01, uint32_t i02, uint32_t ne01, uint32_t src1_stride,                          \
    uint32_t n_rows, size_t dst_stride, size_t src0_stride, uint32_t ne00) {                  \
    (void) src1_stride;                                                                       \
    const TYPE * table = (const TYPE *) src1_data;                                            \
    const int32_t * row_ids = src2_ids + i02 * ne01 + i01;                                    \
    int32_t neg_mask = 0;                                                                     \
    for (uint32_t r = 0; r < n_rows; r++) {                                                   \
        neg_mask |= row_ids[r];                                                               \
    }                                                                                         \
    if (__builtin_expect(neg_mask >= 0, 1)) {                                                 \
        for (uint32_t r = 0; r < n_rows; r++) {                                               \
            MUL_FN(dst + r * dst_stride, src0 + r * src0_stride, table[row_ids[r]], ne00);    \
        }                                                                                     \
        return;                                                                               \
    }                                                                                         \
    for (uint32_t r = 0; r < n_rows; r++) {                                                   \
        const int32_t idx = row_ids[r];                                                       \
        const uint8_t * r_src0 = src0 + r * src0_stride;                                      \
        uint8_t * r_dst = dst + r * dst_stride;                                               \
        if (idx < 0) {                                                                        \
            COPY_FN(r_dst, r_src0, ne00);                                                     \
            continue;                                                                         \
        }                                                                                     \
        MUL_FN(r_dst, r_src0, table[idx], ne00);                                              \
    }                                                                                         \
}

DEFINE_COMPUTE_MUL_ID_SCALAR(f16_f16_f16, _Float16, hvx_mul_scalar_f16_aa,   hvx_copy_f16_aa)
DEFINE_COMPUTE_MUL_ID_SCALAR(f16_f32_f16, float,    binary_scalar_mul_f16_f16, add_id_copy_f16_f16)
DEFINE_COMPUTE_MUL_ID_SCALAR(f16_f32_f32, float,    binary_scalar_mul_f16_f32, add_id_copy_f16_f32)
DEFINE_COMPUTE_MUL_ID_SCALAR(f32_f32_f16, float,    binary_scalar_mul_f32_f16, add_id_copy_f32_f16)
DEFINE_COMPUTE_MUL_ID_SCALAR(f32_f32_f32, float,    hvx_mul_scalar_f32_aa,   hvx_copy_f32_aa)

struct binary_io_pipe_state {
    const struct htp_binary_context * bctx;
    dma_addr_t                        src0_data;
    dma_addr_t                        dst_data;
    const uint8_t *                   vtcm_src1;
    const int32_t *                   vtcm_src2;
    size_t                            s1_row_stride;
    size_t                            s1_plane_stride;
    size_t                            s1_vol_stride;
    uint32_t                          ne00, ne01, ne02;
    uint32_t                          ne10, ne11, ne12, ne13;
    uint32_t                          nb01, nb02, nb03;
    uint32_t                          nb1,  nb2,  nb3;
    uint32_t                          ir;
    uint32_t                          ir_end;
    struct binary_row_cursor          cur;
    uint32_t                          ring_i01[4];
    uint32_t                          ring_i02[4];
    uint32_t                          ring_i03[4];
    uint32_t                          slot;
};

static bool binary_io_next_task(void * ctx, struct dma_pipe_task * task) {
    struct binary_io_pipe_state * s = (struct binary_io_pipe_state *) ctx;
    if (s->cur.ir >= s->cur.ir_end) {
        return false;
    }
    const uint32_t row = s->cur.ir;
    const uint32_t idx = s->slot++ & 3u;
    const uint32_t block_size = binary_cursor_step(
        &s->cur, s->bctx, &s->ring_i01[idx], &s->ring_i02[idx], &s->ring_i03[idx]);
    task->row = row;
    task->off = 0;
    task->len = block_size;
    task->aux = idx;
    return true;
}

static void binary_io_push_in(dma_queue * dma_q, void * ctx, const struct dma_pipe_task * task, void * in_spad) {
    struct binary_io_pipe_state * s = (struct binary_io_pipe_state *) ctx;
    const struct htp_binary_context * bctx = s->bctx;
    const uint32_t idx = task->aux;
    const uint32_t i01 = s->ring_i01[idx];
    const uint32_t i02 = s->ring_i02[idx];
    const uint32_t i03 = s->ring_i03[idx];
    const dma_addr_t src0_addr = s->src0_data + (size_t) i03 * s->nb03 + (size_t) i02 * s->nb02 + (size_t) i01 * s->nb01;
    dma_queue_push(dma_q, dma_make_data(in_spad, src0_addr),
                   bctx->src0_row_size_aligned, s->nb01, bctx->src0_row_size, task->len);
}

static void binary_io_push_out(dma_queue * dma_q, void * ctx, const struct dma_pipe_task * task, void * out_spad) {
    struct binary_io_pipe_state * s = (struct binary_io_pipe_state *) ctx;
    const struct htp_binary_context * bctx = s->bctx;
    const uint32_t idx = task->aux;
    const uint32_t i01 = s->ring_i01[idx];
    const uint32_t i02 = s->ring_i02[idx];
    const uint32_t i03 = s->ring_i03[idx];
    const dma_addr_t dst_addr = s->dst_data + (size_t) i03 * s->nb3 + (size_t) i02 * s->nb2 + (size_t) i01 * s->nb1;
    dma_queue_push(dma_q, dma_make_data(dst_addr, out_spad),
                   s->nb1, bctx->dst_row_size_aligned, bctx->dst_row_size, task->len);
}

static void binary_io_run(const htp_thread_t * th, unsigned int ith, struct htp_binary_context * bctx,
                          struct binary_io_pipe_state * s, dma_pipe_compute_io_fn compute) {
    binary_cursor_init(&s->cur, bctx, s->ir, s->ir_end, s->ne01, s->ne02);
    s->slot = 0u;
    const struct htp_binary_vtcm_layout * layout = &bctx->vtcm_layout;
    uint8_t * src0_spad_base = VTCM_LAYOUT_PTR(uint8_t, bctx->vtcm_base, layout->off_src0) + (ith * layout->src0_bytes_per_hvx);
    uint8_t * dst_spad_base  = VTCM_LAYOUT_PTR(uint8_t, bctx->vtcm_base, layout->off_dst)  + (ith * layout->dst_bytes_per_hvx);
    void *    in_buf[2]      = { src0_spad_base, src0_spad_base + layout->src0_spad_half_size };
    void *    out_buf[2]     = { dst_spad_base,  dst_spad_base  + layout->dst_spad_half_size };

    dma_pipe_io_run(th->dma_q, th->trace, s, in_buf, out_buf,
                    binary_io_next_task, binary_io_push_in, compute, binary_io_push_out);
}

static void binary_scalar_compute(void * ctx, const struct dma_pipe_task * task, void * out_spad, void * in_spad) {
    struct binary_io_pipe_state * s = (struct binary_io_pipe_state *) ctx;
    const struct htp_binary_context * bctx = s->bctx;
    const uint32_t idx = task->aux;
    const uint32_t i01 = s->ring_i01[idx];
    const uint32_t i02 = s->ring_i02[idx];
    const uint32_t i03 = s->ring_i03[idx];

    const uint32_t i13 = fastmodulo(i03, s->ne13, &bctx->src1_dim3_div);
    const uint32_t i12 = fastmodulo(i02, s->ne12, &bctx->src1_dim2_div);
    const uint32_t i11 = fastmodulo(i01, s->ne11, &bctx->src1_dim1_div);
    const uint8_t * scalar_table = s->vtcm_src1 + i13 * s->s1_plane_stride + i12 * s->s1_row_stride;

    compute_scalar_t compute = (compute_scalar_t) bctx->compute;
    compute((uint8_t *) out_spad, (const uint8_t *) in_spad, scalar_table, i11, s->ne11, task->len,
            bctx->dst_row_size_aligned, bctx->src0_row_size_aligned, s->ne00);
}

// 1. Scalar src1 in VTCM via DMA (ne10 == 1)
static void binary_thread_scalar(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_binary_context * bctx = (struct htp_binary_context *) data;
    struct htp_ops_context * octx = bctx->octx;
    htp_binary_preamble;

    const uint32_t start_row = bctx->row_start + bctx->nrows_per_hvx * ith;
    const uint32_t end_row   = MIN(start_row + bctx->nrows_per_hvx, bctx->row_start + bctx->total_rows);
    if (start_row >= end_row) return;

    FARF(HIGH, "binary-scalar: %d/%d (%u:%u) row-size %u (%u)",
         ith, nth, start_row, end_row, nb01, bctx->dst_row_size_aligned);

    struct binary_io_pipe_state s = {
        .bctx            = bctx,
        .src0_data       = src0->data,
        .dst_data        = dst->data,
        .vtcm_src1       = VTCM_LAYOUT_PTR(const uint8_t, bctx->vtcm_base, bctx->vtcm_layout.off_src1),
        .s1_row_stride   = (size_t) ne11 * bctx->src1_table_elem_size,
        .s1_plane_stride = (size_t) ne12 * ne11 * bctx->src1_table_elem_size,
        .ne00 = ne00, .ne01 = ne01, .ne02 = ne02,
        .ne10 = ne10, .ne11 = ne11, .ne12 = ne12, .ne13 = ne13,
        .nb01 = nb01, .nb02 = nb02, .nb03 = nb03,
        .nb1  = nb1,  .nb2  = nb2,  .nb3  = nb3,
        .ir              = start_row,
        .ir_end          = end_row,
    };

    binary_io_run(th, ith, bctx, &s, binary_scalar_compute);
}

// 2. Vector Same Shape (ne1x == ne0x) or Simple Broadcast
static void binary_thread_vector_same_shape(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_binary_context * bctx = (struct htp_binary_context *) data;
    struct htp_ops_context * octx = bctx->octx;
    htp_binary_preamble;

    const uint32_t src0_row_size = bctx->src0_row_size;
    const uint32_t src1_row_size = bctx->src1_row_size;
    const uint32_t dst_row_size  = bctx->dst_row_size;
    const uint32_t start_row = bctx->row_start + bctx->nrows_per_hvx * ith;
    const uint32_t end_row   = MIN(start_row + bctx->nrows_per_hvx, bctx->row_start + bctx->total_rows);
    if (start_row >= end_row) return;

    FARF(HIGH, "binary-same-shape: %d/%d (%u:%u) row-size %u (%u)",
         ith, nth, start_row, end_row, nb01, bctx->dst_row_size_aligned);

    const struct htp_binary_vtcm_layout * layout = &bctx->vtcm_layout;
    uint8_t * src0_spad_base = VTCM_LAYOUT_PTR(uint8_t, bctx->vtcm_base, layout->off_src0) + (ith * layout->src0_bytes_per_hvx);
    uint8_t * src1_spad_base = VTCM_LAYOUT_PTR(uint8_t, bctx->vtcm_base, layout->off_src1) + (ith * layout->src1_bytes_per_hvx);
    uint8_t * dst_spad_base  = VTCM_LAYOUT_PTR(uint8_t, bctx->vtcm_base, layout->off_dst)  + (ith * layout->dst_bytes_per_hvx);

    size_t src0_spad_half = layout->src0_spad_half_size;
    size_t src1_spad_half = layout->src1_spad_half_size;
    size_t dst_spad_half  = layout->dst_spad_half_size;

    dma_queue * dma_q = th->dma_q;
    const uint32_t n_srcs = bctx->n_srcs;
    struct binary_row_cursor cur_p;
    struct binary_row_cursor cur_c;
    binary_cursor_init(&cur_p, bctx, start_row, end_row, ne01, ne02);
    cur_c = cur_p;
    int spad_idx = 0;

    for (int k = 0; k < 2 && cur_p.ir < cur_p.ir_end; k++) {
        uint32_t i01, i02, i03;
        uint32_t current_block_size = binary_cursor_step(&cur_p, bctx, &i01, &i02, &i03);

        dma_addr_t src0_curr = src0->data + i03 * nb03 + i02 * nb02 + i01 * nb01;
        dma_addr_t dst_curr  = dst->data  + i03 * nb3  + i02 * nb2  + i01 * nb1;

        uint8_t * s0_spad = src0_spad_base + spad_idx * src0_spad_half;
        uint8_t * s1_spad = src1_spad_base + spad_idx * src1_spad_half;
        uint8_t * d_spad  = dst_spad_base  + spad_idx * dst_spad_half;

        dma_queue_push(dma_q, dma_make_data(dst_curr, d_spad), nb1, bctx->dst_row_size_aligned, dst_row_size, 0);
        dma_queue_push(dma_q, dma_make_data(s0_spad, src0_curr), bctx->src0_row_size_aligned, nb01, src0_row_size, current_block_size);
        for (uint32_t s = 1; s < n_srcs; s++) {
            const struct htp_tensor * src_s = octx->src[s];
            uint32_t is3 = (src_s->ne[3] == 1) ? 0 : i03;
            uint32_t is2 = (src_s->ne[2] == 1) ? 0 : i02;
            uint32_t is1 = (src_s->ne[1] == 1) ? 0 : i01;
            dma_addr_t s_curr = src_s->data + is3 * src_s->nb[3] + is2 * src_s->nb[2] + is1 * src_s->nb[1];
            uint8_t * s_spad = s1_spad + (s - 1) * 2 * src1_spad_half;
            dma_queue_push(dma_q, dma_make_data(s_spad, s_curr), bctx->src1_row_size_aligned, src_s->nb[1], src1_row_size, current_block_size);
        }
        spad_idx ^= 1;
    }

    struct htp_thread_trace * tr = th->trace;
    compute_same_shape_t compute = (compute_same_shape_t) bctx->compute;

    while (cur_c.ir < cur_c.ir_end) {
        const uint32_t ir = cur_c.ir;
        uint32_t i01, i02, i03;
        uint32_t current_block_size = binary_cursor_step(&cur_c, bctx, &i01, &i02, &i03);
        uint8_t * d_spad  = (uint8_t *) dma_queue_pop(dma_q).src;
        uint8_t * s0_spad = (uint8_t *) dma_queue_pop(dma_q).dst;
        uint8_t * s1_spad = (uint8_t *) dma_queue_pop(dma_q).dst;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);
        if (n_srcs > 2 && (compute == compute_same_shape_add_f32 || compute == compute_same_shape_add_f16)) {
            const uint8_t * s_ptrs[HTP_OP_MAX_INPUTS];
            s_ptrs[0] = s0_spad;
            s_ptrs[1] = s1_spad;
            for (uint32_t s = 2; s < n_srcs; s++) {
                s_ptrs[s] = (const uint8_t *) dma_queue_pop(dma_q).dst;
            }
            const bool is_f32_nx = (compute == compute_same_shape_add_f32);
            for (uint32_t r = 0; r < current_block_size; r++) {
                const uint8_t * r_ptrs[HTP_OP_MAX_INPUTS];
                r_ptrs[0] = s_ptrs[0] + r * bctx->src0_row_size_aligned;
                for (uint32_t s = 1; s < n_srcs; s++) {
                    r_ptrs[s] = s_ptrs[s] + r * bctx->src1_row_size_aligned;
                }
                uint8_t * r_dst = d_spad + r * bctx->dst_row_size_aligned;
                if (is_f32_nx) {
                    hvx_add_nx_f32_aa(r_dst, r_ptrs, n_srcs, ne00);
                } else {
                    hvx_add_nx_f16_aa(r_dst, r_ptrs, n_srcs, ne00);
                }
            }
        } else {
            compute(d_spad, s0_spad, s1_spad, current_block_size,
                    bctx->dst_row_size_aligned, bctx->src0_row_size_aligned, bctx->src1_row_size_aligned, ne00);
            for (uint32_t s = 2; s < n_srcs; s++) {
                uint8_t * ss_spad = (uint8_t *) dma_queue_pop(dma_q).dst;
                compute(d_spad, d_spad, ss_spad, current_block_size,
                        bctx->dst_row_size_aligned, bctx->dst_row_size_aligned, bctx->src1_row_size_aligned, ne00);
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);

        dma_addr_t dst_curr = dst->data + i03 * nb3 + i02 * nb2 + i01 * nb1;
        dma_queue_push(dma_q, dma_make_data(dst_curr, d_spad), nb1, bctx->dst_row_size_aligned, dst_row_size, current_block_size);

        if (cur_p.ir < cur_p.ir_end) {
            uint32_t p01, p02, p03;
            uint32_t next_block_size = binary_cursor_step(&cur_p, bctx, &p01, &p02, &p03);

            dma_addr_t s0_next = src0->data + p03 * nb03 + p02 * nb02 + p01 * nb01;
            dma_queue_push(dma_q, dma_make_data(s0_spad, s0_next), bctx->src0_row_size_aligned, nb01, src0_row_size, next_block_size);

            for (uint32_t s = 1; s < n_srcs; s++) {
                const struct htp_tensor * src_s = octx->src[s];
                uint32_t ps3 = (src_s->ne[3] == 1) ? 0 : p03;
                uint32_t ps2 = (src_s->ne[2] == 1) ? 0 : p02;
                uint32_t ps1 = (src_s->ne[1] == 1) ? 0 : p01;
                dma_addr_t s_next = src_s->data + ps3 * src_s->nb[3] + ps2 * src_s->nb[2] + ps1 * src_s->nb[1];
                uint8_t * s_spad = s1_spad + (s - 1) * 2 * src1_spad_half;
                dma_queue_push(dma_q, dma_make_data(s_spad, s_next), bctx->src1_row_size_aligned, src_s->nb[1], src1_row_size, next_block_size);
            }
        }
    }

    dma_queue_flush(dma_q);
}

static void binary_row_bcast_compute(void * ctx, const struct dma_pipe_task * task, void * out_spad, void * in_spad) {
    struct binary_io_pipe_state * s = (struct binary_io_pipe_state *) ctx;
    const struct htp_binary_context * bctx = s->bctx;
    compute_row_bcast_t compute = (compute_row_bcast_t) bctx->compute;
    compute((uint8_t *) out_spad, (const uint8_t *) in_spad, s->vtcm_src1, task->len,
            bctx->dst_row_size_aligned, bctx->src0_row_size_aligned, s->ne00);
}

// 3. Row Broadcast (ne11 == 1, ne12 == 1, single row src1)
static void binary_thread_vector_row_broadcast(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_binary_context * bctx = (struct htp_binary_context *) data;
    struct htp_ops_context * octx = bctx->octx;
    htp_binary_preamble;

    const uint32_t start_row = bctx->row_start + bctx->nrows_per_hvx * ith;
    const uint32_t end_row   = MIN(start_row + bctx->nrows_per_hvx, bctx->row_start + bctx->total_rows);
    if (start_row >= end_row) return;

    FARF(HIGH, "binary-row-bcast: %d/%d (%u:%u) row-size %u (%u)",
         ith, nth, start_row, end_row, nb01, bctx->dst_row_size_aligned);

    struct binary_io_pipe_state s = {
        .bctx      = bctx,
        .src0_data = src0->data,
        .dst_data  = dst->data,
        .vtcm_src1 = VTCM_LAYOUT_PTR(const uint8_t, bctx->vtcm_base, bctx->vtcm_layout.off_src1),
        .ne00 = ne00, .ne01 = ne01, .ne02 = ne02,
        .nb01 = nb01, .nb02 = nb02, .nb03 = nb03,
        .nb1  = nb1,  .nb2  = nb2,  .nb3  = nb3,
        .ir        = start_row,
        .ir_end    = end_row,
    };

    binary_io_run(th, ith, bctx, &s, binary_row_bcast_compute);
}

static void binary_complex_compute(void * ctx, const struct dma_pipe_task * task, void * out_spad, void * in_spad) {
    struct binary_io_pipe_state * s = (struct binary_io_pipe_state *) ctx;
    const struct htp_binary_context * bctx = s->bctx;
    const uint32_t idx = task->aux;
    const uint32_t i01 = s->ring_i01[idx];
    const uint32_t i02 = s->ring_i02[idx];
    const uint32_t i03 = s->ring_i03[idx];

    const uint32_t i13 = fastmodulo(i03, s->ne13, &bctx->src1_dim3_div);
    const uint32_t i12 = fastmodulo(i02, s->ne12, &bctx->src1_dim2_div);
    const uint8_t * src1_plane = s->vtcm_src1 + i13 * s->s1_vol_stride + i12 * s->s1_plane_stride;

    compute_complex_t compute = (compute_complex_t) bctx->compute;
    compute((uint8_t *) out_spad, (const uint8_t *) in_spad, src1_plane, i01, s->ne11, &bctx->src1_dim1_div,
            s->s1_row_stride, task->len, bctx->dst_row_size_aligned, bctx->src0_row_size_aligned, s->ne00);
}

// 4. Vector Complex (ne10 == ne00, complex broadcast)
static void binary_thread_vector_complex(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_binary_context * bctx = (struct htp_binary_context *) data;
    struct htp_ops_context * octx = bctx->octx;
    htp_binary_preamble;

    const uint32_t start_row = bctx->row_start + bctx->nrows_per_hvx * ith;
    const uint32_t end_row   = MIN(start_row + bctx->nrows_per_hvx, bctx->row_start + bctx->total_rows);
    if (start_row >= end_row) return;

    FARF(HIGH, "binary-complex: %d/%d (%u:%u) row-size %u (%u)",
         ith, nth, start_row, end_row, nb01, bctx->dst_row_size_aligned);

    const size_t vtcm_row_stride   = (size_t) ne10 * bctx->src1_elem_size;
    const size_t vtcm_plane_stride = (size_t) ne11 * vtcm_row_stride;

    struct binary_io_pipe_state s = {
        .bctx            = bctx,
        .src0_data       = src0->data,
        .dst_data        = dst->data,
        .vtcm_src1       = VTCM_LAYOUT_PTR(const uint8_t, bctx->vtcm_base, bctx->vtcm_layout.off_src1),
        .s1_row_stride   = vtcm_row_stride,
        .s1_plane_stride = vtcm_plane_stride,
        .s1_vol_stride   = (size_t) ne12 * vtcm_plane_stride,
        .ne00 = ne00, .ne01 = ne01, .ne02 = ne02,
        .ne10 = ne10, .ne11 = ne11, .ne12 = ne12, .ne13 = ne13,
        .nb01 = nb01, .nb02 = nb02, .nb03 = nb03,
        .nb1  = nb1,  .nb2  = nb2,  .nb3  = nb3,
        .ir              = start_row,
        .ir_end          = end_row,
    };

    binary_io_run(th, ith, bctx, &s, binary_complex_compute);
}

static void binary_repeat_compute(void * ctx, const struct dma_pipe_task * task, void * out_spad, void * in_spad) {
    struct binary_io_pipe_state * s = (struct binary_io_pipe_state *) ctx;
    const struct htp_binary_context * bctx = s->bctx;
    const uint32_t idx = task->aux;
    const uint32_t i01 = s->ring_i01[idx];
    const uint32_t i02 = s->ring_i02[idx];
    const uint32_t i03 = s->ring_i03[idx];

    const uint32_t i13 = fastmodulo(i03, s->ne13, &bctx->src1_dim3_div);
    const uint32_t i12 = fastmodulo(i02, s->ne12, &bctx->src1_dim2_div);
    const uint8_t * src1_plane = s->vtcm_src1 + i13 * s->s1_vol_stride + i12 * s->s1_plane_stride;

    compute_repeat_t compute = (compute_repeat_t) bctx->compute;
    compute((uint8_t *) out_spad, (const uint8_t *) in_spad, src1_plane, i01, s->ne11, &bctx->src1_dim1_div,
            s->s1_row_stride, task->len, bctx->dst_row_size_aligned, bctx->src0_row_size_aligned, s->ne00, s->ne10);
}

// 5. Element Repeat (ne10 != ne00)
static void binary_thread_element_repeat(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_binary_context * bctx = (struct htp_binary_context *) data;
    struct htp_ops_context * octx = bctx->octx;
    htp_binary_preamble;

    const uint32_t start_row = bctx->row_start + bctx->nrows_per_hvx * ith;
    const uint32_t end_row   = MIN(start_row + bctx->nrows_per_hvx, bctx->row_start + bctx->total_rows);
    if (start_row >= end_row) return;

    FARF(HIGH, "binary-repeat: %d/%d (%u:%u) row-size %u (%u)",
         ith, nth, start_row, end_row, nb01, bctx->dst_row_size_aligned);

    const size_t vtcm_row_stride   = (size_t) ne10 * bctx->src1_elem_size;
    const size_t vtcm_plane_stride = (size_t) ne11 * vtcm_row_stride;

    struct binary_io_pipe_state s = {
        .bctx            = bctx,
        .src0_data       = src0->data,
        .dst_data        = dst->data,
        .vtcm_src1       = VTCM_LAYOUT_PTR(const uint8_t, bctx->vtcm_base, bctx->vtcm_layout.off_src1),
        .s1_row_stride   = vtcm_row_stride,
        .s1_plane_stride = vtcm_plane_stride,
        .s1_vol_stride   = (size_t) ne12 * vtcm_plane_stride,
        .ne00 = ne00, .ne01 = ne01, .ne02 = ne02,
        .ne10 = ne10, .ne11 = ne11, .ne12 = ne12, .ne13 = ne13,
        .nb01 = nb01, .nb02 = nb02, .nb03 = nb03,
        .nb1  = nb1,  .nb2  = nb2,  .nb3  = nb3,
        .ir              = start_row,
        .ir_end          = end_row,
    };

    binary_io_run(th, ith, bctx, &s, binary_repeat_compute);
}

static void binary_add_id_compute(void * ctx, const struct dma_pipe_task * task, void * out_spad, void * in_spad) {
    struct binary_io_pipe_state * s = (struct binary_io_pipe_state *) ctx;
    const struct htp_binary_context * bctx = s->bctx;
    const uint32_t idx = task->aux;
    const uint32_t i01 = s->ring_i01[idx];
    const uint32_t i02 = s->ring_i02[idx];

    compute_add_id_t compute = (compute_add_id_t) bctx->compute;
    compute((uint8_t *) out_spad, (const uint8_t *) in_spad, s->vtcm_src1, s->vtcm_src2,
            i01, i02, s->ne01, bctx->src1_row_size_aligned,
            task->len, bctx->dst_row_size_aligned, bctx->src0_row_size_aligned, s->ne00);
}

// 6. ADD_ID (src1 gathered via src2 indices)
static void binary_thread_add_id(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_binary_context * bctx = (struct htp_binary_context *) data;
    struct htp_ops_context * octx = bctx->octx;
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * dst  = octx->dst;

    const uint32_t start_row = bctx->row_start + bctx->nrows_per_hvx * ith;
    const uint32_t end_row   = MIN(start_row + bctx->nrows_per_hvx, bctx->row_start + bctx->total_rows);
    if (start_row >= end_row) return;

    struct binary_io_pipe_state s = {
        .bctx      = bctx,
        .src0_data = src0->data,
        .dst_data  = dst->data,
        .vtcm_src1 = VTCM_LAYOUT_PTR(const uint8_t, bctx->vtcm_base, bctx->vtcm_layout.off_src1),
        .vtcm_src2 = VTCM_LAYOUT_PTR(const int32_t, bctx->vtcm_base, bctx->vtcm_layout.off_src2),
        .ne00 = src0->ne[0], .ne01 = src0->ne[1], .ne02 = src0->ne[2],
        .nb01 = src0->nb[1], .nb02 = src0->nb[2], .nb03 = src0->nb[3],
        .nb1  = dst->nb[1],  .nb2  = dst->nb[2],  .nb3  = dst->nb[3],
        .ir        = start_row,
        .ir_end    = end_row,
    };

    binary_io_run(th, ith, bctx, &s, binary_add_id_compute);
}

static void binary_expand_f16_to_f32(uint8_t * data, uint32_t n) {
    uint32_t end = n;
    while (end > 0) {
        const uint32_t start = (end - 1) & ~63u;
        const uint32_t count = end - start;
        HVX_VectorPair pair = hvx_vec_f16_to_f32(hvx_vmemu(data + (size_t) start * sizeof(_Float16)));
        hvx_vec_store_u(data + (size_t) start * sizeof(float), MIN(count, 32) * sizeof(float), Q6_V_lo_W(pair));
        if (count > 32) {
            hvx_vec_store_u(data + (size_t) (start + 32) * sizeof(float), (count - 32) * sizeof(float), Q6_V_hi_W(pair));
        }
        end = start;
    }
}

#define SELECT_MIXED_COMPUTE(PREFIX, type_key, out)                                   \
    do {                                                                              \
        switch (type_key) {                                                           \
            case 1:                                                                   \
                switch (octx->op) {                                                   \
                    case HTP_OP_ADD: out = PREFIX##_add_f16_f16_f32; break;           \
                    case HTP_OP_SUB: out = PREFIX##_sub_f16_f16_f32; break;           \
                    case HTP_OP_MUL: out = PREFIX##_mul_f16_f16_f32; break;           \
                    case HTP_OP_DIV: out = PREFIX##_div_f16_f16_f32; break;           \
                    default: break;                                                   \
                }                                                                     \
                break;                                                                \
            case 2:                                                                   \
                switch (octx->op) {                                                   \
                    case HTP_OP_ADD: out = PREFIX##_add_f16_f32_f16; break;           \
                    case HTP_OP_SUB: out = PREFIX##_sub_f16_f32_f16; break;           \
                    case HTP_OP_MUL: out = PREFIX##_mul_f16_f32_f16; break;           \
                    case HTP_OP_DIV: out = PREFIX##_div_f16_f32_f16; break;           \
                    default: break;                                                   \
                }                                                                     \
                break;                                                                \
            case 3:                                                                   \
                switch (octx->op) {                                                   \
                    case HTP_OP_ADD: out = PREFIX##_add_f16_f32_f32; break;           \
                    case HTP_OP_SUB: out = PREFIX##_sub_f16_f32_f32; break;           \
                    case HTP_OP_MUL: out = PREFIX##_mul_f16_f32_f32; break;           \
                    case HTP_OP_DIV: out = PREFIX##_div_f16_f32_f32; break;           \
                    default: break;                                                   \
                }                                                                     \
                break;                                                                \
            case 4:                                                                   \
                switch (octx->op) {                                                   \
                    case HTP_OP_ADD: out = PREFIX##_add_f32_f16_f16; break;           \
                    case HTP_OP_SUB: out = PREFIX##_sub_f32_f16_f16; break;           \
                    case HTP_OP_MUL: out = PREFIX##_mul_f32_f16_f16; break;           \
                    case HTP_OP_DIV: out = PREFIX##_div_f32_f16_f16; break;           \
                    default: break;                                                   \
                }                                                                     \
                break;                                                                \
            case 5:                                                                   \
                switch (octx->op) {                                                   \
                    case HTP_OP_ADD: out = PREFIX##_add_f32_f16_f32; break;           \
                    case HTP_OP_SUB: out = PREFIX##_sub_f32_f16_f32; break;           \
                    case HTP_OP_MUL: out = PREFIX##_mul_f32_f16_f32; break;           \
                    case HTP_OP_DIV: out = PREFIX##_div_f32_f16_f32; break;           \
                    default: break;                                                   \
                }                                                                     \
                break;                                                                \
            case 6:                                                                   \
                switch (octx->op) {                                                   \
                    case HTP_OP_ADD: out = PREFIX##_add_f32_f32_f16; break;           \
                    case HTP_OP_SUB: out = PREFIX##_sub_f32_f32_f16; break;           \
                    case HTP_OP_MUL: out = PREFIX##_mul_f32_f32_f16; break;           \
                    case HTP_OP_DIV: out = PREFIX##_div_f32_f32_f16; break;           \
                    default: break;                                                   \
                }                                                                     \
                break;                                                                \
            default: break;                                                           \
        }                                                                             \
    } while (0)

typedef void (*compute_binary_chunked_t)(
    uint8_t * dst,
    const uint8_t * src0,
    const uint8_t * src1,
    const uint32_t num_elems
);

typedef void (*compute_binary_scalar_chunked_f32_t)(
    uint8_t * restrict dst,
    const uint8_t * restrict src0,
    const float val,
    const uint32_t num_elems
);

typedef void (*compute_binary_scalar_chunked_f16_t)(
    uint8_t * restrict dst,
    const uint8_t * restrict src0,
    const _Float16 val,
    const uint32_t num_elems
);

struct binary_chunked_context {
    struct htp_ops_context * octx;
    struct htp_binary_vtcm_layout vtcm_layout;
    uint8_t *                vtcm_base;
    uint32_t                 elem_start;
    uint32_t                 nelem;
    uint32_t                 chunk_size;
    uint32_t                 chunks_per_hvx;
    uint32_t                 total_chunks;
    uint32_t                 n_srcs;
    uint32_t                 src0_elem_size;
    uint32_t                 src1_elem_size;
    uint32_t                 dst_elem_size;
    bool                     is_scalar;
    float                    scalar_f32;
    _Float16                 scalar_f16;
    compute_binary_chunked_t compute;
    compute_binary_scalar_chunked_f32_t compute_scalar_f32;
    compute_binary_scalar_chunked_f16_t compute_scalar_f16;
};

// Ramp-up/ramp-down chunk sizes (chunk/4 -> chunk/2 -> chunk* -> chunk/4, chunk/4) to cut DMA fill/drain latency.
static inline uint32_t binary_chunked_next_elems(uint32_t rem, uint32_t step, uint32_t chunk_size, bool ramp) {
    if (!ramp) {
        return MIN(rem, chunk_size);
    }
    const uint32_t q_chunk = (chunk_size >> 2) & ~63u;
    const uint32_t h_chunk = (chunk_size >> 1) & ~63u;
    if (step == 0u) {
        return MIN(rem, q_chunk);
    }
    if (step == 1u) {
        return MIN(rem, h_chunk);
    }
    if (rem <= q_chunk) {
        return rem;
    }
    if (rem <= 2u * q_chunk) {
        return q_chunk;
    }
    if (rem <= chunk_size + 2u * q_chunk) {
        const uint32_t cur = (rem - 2u * q_chunk) & ~63u;
        return cur < q_chunk ? q_chunk : cur;
    }
    return chunk_size;
}

static void binary_thread_chunked(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct binary_chunked_context * ctx = (struct binary_chunked_context *) data;
    struct htp_ops_context * octx = ctx->octx;
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * dst  = octx->dst;

    const uint32_t start_chunk = ctx->chunks_per_hvx * ith;
    const uint32_t end_chunk   = MIN(start_chunk + ctx->chunks_per_hvx, ctx->total_chunks);
    if (start_chunk >= end_chunk) {
        return;
    }

    const uint32_t chunk_size = ctx->chunk_size;
    const uint32_t t_start    = ctx->elem_start + start_chunk * chunk_size;
    const uint32_t t_end      = MIN(ctx->elem_start + end_chunk * chunk_size, ctx->elem_start + ctx->nelem);
    const uint32_t t_elems    = t_end - t_start;
    const bool     ramp       = (chunk_size >= 2048u) && (t_elems >= 3u * chunk_size);

    const size_t src0_chunk_bytes = ctx->vtcm_layout.src0_spad_half_size;
    const size_t src1_chunk_bytes = ctx->vtcm_layout.src1_spad_half_size;
    const size_t dst_chunk_bytes  = ctx->vtcm_layout.dst_spad_half_size;

    FARF(HIGH, "binary-chunked: %d/%d (%u:%u) chunks %u elems %u",
         ith, nth, start_chunk, end_chunk, ctx->total_chunks, ctx->nelem);

    const struct htp_binary_vtcm_layout * layout = &ctx->vtcm_layout;
    uint8_t * src0_spad_base = VTCM_LAYOUT_PTR(uint8_t, ctx->vtcm_base, layout->off_src0) + (ith * layout->src0_bytes_per_hvx);
    uint8_t * src1_spad_base = ctx->is_scalar ? NULL : (VTCM_LAYOUT_PTR(uint8_t, ctx->vtcm_base, layout->off_src1) + (ith * layout->src1_bytes_per_hvx));
    uint8_t * dst_spad_base  = VTCM_LAYOUT_PTR(uint8_t, ctx->vtcm_base, layout->off_dst)  + (ith * layout->dst_bytes_per_hvx);

    dma_queue * dma_q = th->dma_q;
    const uint32_t n_srcs = ctx->n_srcs;
    uint32_t p_pos  = t_start;
    uint32_t p_step = 0u;
    int spad_idx = 0;

    for (int k = 0; k < 2 && p_pos < t_end; k++) {
        const uint32_t cur_elems  = binary_chunked_next_elems(t_end - p_pos, p_step, chunk_size, ramp);
        const uint32_t src0_bytes = cur_elems * ctx->src0_elem_size;
        const uint32_t src1_bytes = cur_elems * ctx->src1_elem_size;
        const uint32_t dst_bytes  = cur_elems * ctx->dst_elem_size;

        dma_addr_t s0_curr = src0->data + (size_t) p_pos * ctx->src0_elem_size;
        dma_addr_t d_curr  = dst->data  + (size_t) p_pos * ctx->dst_elem_size;

        uint8_t * s0_spad = src0_spad_base + spad_idx * src0_chunk_bytes;
        uint8_t * d_spad  = dst_spad_base  + spad_idx * dst_chunk_bytes;

        dma_queue_push(dma_q, dma_make_data(d_curr, d_spad), dst_chunk_bytes, dst_chunk_bytes, dst_bytes, 0);
        dma_queue_push(dma_q, dma_make_data(s0_spad, s0_curr), src0_chunk_bytes, src0_chunk_bytes, src0_bytes, 1);
        if (!ctx->is_scalar) {
            uint8_t * s1_spad = src1_spad_base + spad_idx * src1_chunk_bytes;
            for (uint32_t s = 1; s < n_srcs; s++) {
                dma_addr_t s_curr = octx->src[s]->data + (size_t) p_pos * ctx->src1_elem_size;
                uint8_t * s_spad  = s1_spad + (s - 1) * 2 * src1_chunk_bytes;
                dma_queue_push(dma_q, dma_make_data(s_spad, s_curr), src1_chunk_bytes, src1_chunk_bytes, src1_bytes, 1);
            }
        }

        p_pos += cur_elems;
        p_step++;
        spad_idx ^= 1;
    }

    struct htp_thread_trace * tr = th->trace;
    uint32_t c_pos  = t_start;
    uint32_t c_step = 0u;

    while (c_pos < t_end) {
        const uint32_t cur_elems = binary_chunked_next_elems(t_end - c_pos, c_step, chunk_size, ramp);
        const uint32_t dst_bytes = cur_elems * ctx->dst_elem_size;

        uint8_t * d_spad  = (uint8_t *) dma_queue_pop(dma_q).src;
        uint8_t * s0_spad = (uint8_t *) dma_queue_pop(dma_q).dst;
        uint8_t * s1_spad = ctx->is_scalar ? NULL : (uint8_t *) dma_queue_pop(dma_q).dst;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) c_step);
        if (ctx->is_scalar) {
            if (ctx->compute_scalar_f32) {
                ctx->compute_scalar_f32(d_spad, s0_spad, ctx->scalar_f32, cur_elems);
            } else {
                ctx->compute_scalar_f16(d_spad, s0_spad, ctx->scalar_f16, cur_elems);
            }
        } else if (n_srcs > 2 && (ctx->compute == chunked_add_f32_aa || ctx->compute == chunked_add_f16_aa)) {
            const uint8_t * s_ptrs[HTP_OP_MAX_INPUTS];
            s_ptrs[0] = s0_spad;
            s_ptrs[1] = s1_spad;
            for (uint32_t s = 2; s < n_srcs; s++) {
                s_ptrs[s] = (const uint8_t *) dma_queue_pop(dma_q).dst;
            }
            if (ctx->compute == chunked_add_f32_aa) {
                hvx_add_nx_f32_aa(d_spad, s_ptrs, n_srcs, cur_elems);
            } else {
                hvx_add_nx_f16_aa(d_spad, s_ptrs, n_srcs, cur_elems);
            }
        } else {
            ctx->compute(d_spad, s0_spad, s1_spad, cur_elems);
            for (uint32_t s = 2; s < n_srcs; s++) {
                uint8_t * s_spad = (uint8_t *) dma_queue_pop(dma_q).dst;
                ctx->compute(d_spad, d_spad, s_spad, cur_elems);
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) c_step);

        dma_addr_t dst_curr = dst->data + (size_t) c_pos * ctx->dst_elem_size;
        dma_queue_push(dma_q, dma_make_data(dst_curr, d_spad), dst_chunk_bytes, dst_chunk_bytes, dst_bytes, 1);

        if (p_pos < t_end) {
            const uint32_t p_elems      = binary_chunked_next_elems(t_end - p_pos, p_step, chunk_size, ramp);
            const uint32_t p_src0_bytes = p_elems * ctx->src0_elem_size;
            const uint32_t p_src1_bytes = p_elems * ctx->src1_elem_size;

            dma_addr_t s0_next = src0->data + (size_t) p_pos * ctx->src0_elem_size;
            dma_queue_push(dma_q, dma_make_data(s0_spad, s0_next), src0_chunk_bytes, src0_chunk_bytes, p_src0_bytes, 1);
            if (!ctx->is_scalar) {
                for (uint32_t s = 1; s < n_srcs; s++) {
                    dma_addr_t s_next = octx->src[s]->data + (size_t) p_pos * ctx->src1_elem_size;
                    uint8_t * s_spad  = s1_spad + (s - 1) * 2 * src1_chunk_bytes;
                    dma_queue_push(dma_q, dma_make_data(s_spad, s_next), src1_chunk_bytes, src1_chunk_bytes, p_src1_bytes, 1);
                }
            }

            p_pos += p_elems;
            p_step++;
        }

        c_pos += cur_elems;
        c_step++;
    }

    dma_queue_flush(dma_q);
}

// Stagger per-thread VTCM strides (+512B) and inter-buffer offsets (+256B/+128B) to avoid bank collisions.
static inline void binary_stagger_chunked_layout(
    struct htp_binary_vtcm_layout * L, uint32_t n_hvx, bool is_scalar, size_t vtcm_size) {
    if (n_hvx <= 1u) {
        return;
    }
    const size_t s0_stride = ((L->src0_bytes_per_hvx & 1023u) == 0u) ? (L->src0_bytes_per_hvx + 512u) : L->src0_bytes_per_hvx;
    const size_t s1_stride = (!is_scalar && (L->src1_bytes_per_hvx & 1023u) == 0u) ? (L->src1_bytes_per_hvx + 512u) : L->src1_bytes_per_hvx;
    const size_t d_stride  = ((L->dst_bytes_per_hvx & 1023u) == 0u) ? (L->dst_bytes_per_hvx + 512u) : L->dst_bytes_per_hvx;

    const size_t off_src0 = 0u;
    size_t off = n_hvx * s0_stride;
    if (!is_scalar && ((off - off_src0) & 511u) == 0u) {
        off += 256u;
    }
    const size_t off_src1 = off;
    off += is_scalar ? 128u : (n_hvx * s1_stride);
    if (((off - off_src0) & 511u) == 0u || (!is_scalar && ((off - off_src1) & 511u) == 0u)) {
        off += 128u;
    }
    const size_t off_dst = off;
    off += n_hvx * d_stride;
    if (off <= vtcm_size) {
        L->src0_bytes_per_hvx = s0_stride;
        L->src1_bytes_per_hvx = s1_stride;
        L->dst_bytes_per_hvx  = d_stride;
        L->off_src0           = off_src0;
        L->off_src1           = off_src1;
        L->off_dst            = off_dst;
        L->total_bytes        = off;
    }
}

static inline void binary_stagger_row_layout(
    struct htp_binary_vtcm_layout * L, const struct htp_binary_kernel_params * kparams, uint32_t n_hvx, size_t vtcm_size) {
    if (n_hvx <= 1u) {
        return;
    }
    const bool s1_per_hvx = (kparams->src1_size == 0u && L->src1_bytes_per_hvx > 0u);
    const size_t s0_stride = ((L->src0_bytes_per_hvx & 1023u) == 0u) ? (L->src0_bytes_per_hvx + 512u) : L->src0_bytes_per_hvx;
    const size_t s1_stride = (s1_per_hvx && (L->src1_bytes_per_hvx & 1023u) == 0u) ? (L->src1_bytes_per_hvx + 512u) : L->src1_bytes_per_hvx;
    const size_t d_stride  = ((L->dst_bytes_per_hvx & 1023u) == 0u) ? (L->dst_bytes_per_hvx + 512u) : L->dst_bytes_per_hvx;

    const size_t off_src0 = 0u;
    size_t off = n_hvx * s0_stride;
    if (s1_per_hvx && ((off - off_src0) & 511u) == 0u) {
        off += 256u;
    }
    const size_t off_src1 = off;
    off += (kparams->src1_size > 0u) ? kparams->src1_size : (n_hvx * s1_stride);
    const size_t off_src2 = off;
    off += kparams->src2_size;
    if (((off - off_src0) & 511u) == 0u || (s1_per_hvx && ((off - off_src1) & 511u) == 0u)) {
        off += 128u;
    }
    const size_t off_dst = off;
    off += n_hvx * d_stride;
    if (off <= vtcm_size) {
        L->src0_bytes_per_hvx = s0_stride;
        L->src1_bytes_per_hvx = s1_stride;
        L->dst_bytes_per_hvx  = d_stride;
        L->off_src0           = off_src0;
        L->off_src1           = off_src1;
        L->off_src2           = off_src2;
        L->off_dst            = off_dst;
        L->total_bytes        = off;
    }
}

static int execute_op_binary(struct htp_ops_context * octx) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;
    const struct htp_binary_kernel_params * kparams = (const struct htp_binary_kernel_params *) octx->kernel_params;
    const uint32_t n_srcs = kparams->n_srcs > 2 ? kparams->n_srcs : 2;

    const uint32_t src0_nrows = src0->ne[1] * src0->ne[2] * src0->ne[3];

    // Use packed row sizes for VTCM allocation and alignment
    const uint32_t src0_type = src0->type;
    const uint32_t src1_type = src1->type;
    const uint32_t dst_type  = dst->type;
    const uint32_t src0_elem_size = kparams->src0_elem_size;
    const uint32_t src1_elem_size = kparams->src1_elem_size;
    const uint32_t dst_elem_size  = kparams->dst_elem_size;
    const size_t src0_row_size = src0->ne[0] * src0_elem_size;
    const size_t src1_row_size = src1->ne[0] * src1_elem_size;
    const size_t dst_row_size  = dst->ne[0]  * dst_elem_size;
    const uint32_t type_key = (src0_type == HTP_TYPE_F32 ? 4 : 0) |
                              (src1_type == HTP_TYPE_F32 ? 2 : 0) |
                              (dst_type  == HTP_TYPE_F32 ? 1 : 0);
    const uint32_t table_type_key = type_key == 0 ? 0 : (type_key | 2);

    if (kparams->kernel_type == HTP_BINARY_KERNEL_CHUNKED) {
        const bool is_scalar = (kparams->flags & HTP_BINARY_FLAG_SCALAR) != 0;

        compute_binary_chunked_t compute = NULL;
        compute_binary_scalar_chunked_f32_t compute_scalar_f32 = NULL;
        compute_binary_scalar_chunked_f16_t compute_scalar_f16 = NULL;

        if (is_scalar) {
            if (type_key == 7) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_scalar_f32 = chunked_add_scalar_f32_aa; break;
                    case HTP_OP_SUB: compute_scalar_f32 = chunked_sub_scalar_f32_aa; break;
                    case HTP_OP_MUL: compute_scalar_f32 = chunked_mul_scalar_f32_aa; break;
                    case HTP_OP_DIV: compute_scalar_f32 = chunked_div_scalar_f32_aa; break;
                    default: break;
                }
            } else if (type_key == 0) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_scalar_f16 = chunked_add_scalar_f16_aa; break;
                    case HTP_OP_SUB: compute_scalar_f16 = chunked_sub_scalar_f16_aa; break;
                    case HTP_OP_MUL: compute_scalar_f16 = chunked_mul_scalar_f16_aa; break;
                    case HTP_OP_DIV: compute_scalar_f16 = chunked_div_scalar_f16_aa; break;
                    default: break;
                }
            } else if (src0_type == HTP_TYPE_F16 && dst_type == HTP_TYPE_F16) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_scalar_f32 = binary_scalar_add_f16_f16; break;
                    case HTP_OP_SUB: compute_scalar_f32 = binary_scalar_sub_f16_f16; break;
                    case HTP_OP_MUL: compute_scalar_f32 = binary_scalar_mul_f16_f16; break;
                    case HTP_OP_DIV: compute_scalar_f32 = binary_scalar_div_f16_f16; break;
                    default: break;
                }
            } else if (src0_type == HTP_TYPE_F16) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_scalar_f32 = binary_scalar_add_f16_f32; break;
                    case HTP_OP_SUB: compute_scalar_f32 = binary_scalar_sub_f16_f32; break;
                    case HTP_OP_MUL: compute_scalar_f32 = binary_scalar_mul_f16_f32; break;
                    case HTP_OP_DIV: compute_scalar_f32 = binary_scalar_div_f16_f32; break;
                    default: break;
                }
            } else if (dst_type == HTP_TYPE_F16) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_scalar_f32 = binary_scalar_add_f32_f16; break;
                    case HTP_OP_SUB: compute_scalar_f32 = binary_scalar_sub_f32_f16; break;
                    case HTP_OP_MUL: compute_scalar_f32 = binary_scalar_mul_f32_f16; break;
                    case HTP_OP_DIV: compute_scalar_f32 = binary_scalar_div_f32_f16; break;
                    default: break;
                }
            } else {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_scalar_f32 = binary_scalar_add_f32_f32; break;
                    case HTP_OP_SUB: compute_scalar_f32 = binary_scalar_sub_f32_f32; break;
                    case HTP_OP_MUL: compute_scalar_f32 = binary_scalar_mul_f32_f32; break;
                    case HTP_OP_DIV: compute_scalar_f32 = binary_scalar_div_f32_f32; break;
                    default: break;
                }
            }
            if (!compute_scalar_f32 && !compute_scalar_f16) {
                return HTP_STATUS_NO_SUPPORT;
            }
        } else {
            if (type_key == 7) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute = chunked_add_f32_aa; break;
                    case HTP_OP_SUB: compute = chunked_sub_f32_aa; break;
                    case HTP_OP_MUL: compute = chunked_mul_f32_aa; break;
                    case HTP_OP_DIV: compute = chunked_div_f32_aa; break;
                    default: break;
                }
            } else if (type_key == 0) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute = chunked_add_f16_aa; break;
                    case HTP_OP_SUB: compute = chunked_sub_f16_aa; break;
                    case HTP_OP_MUL: compute = chunked_mul_f16_aa; break;
                    case HTP_OP_DIV: compute = chunked_div_f16_aa; break;
                    default: break;
                }
            } else {
                SELECT_MIXED_COMPUTE(binary, type_key, compute);
            }
            if (!compute) {
                return HTP_STATUS_NO_SUPPORT;
            }
        }

        const uint32_t total_elems = (uint32_t) (src0->ne[0] * src0->ne[1] * src0->ne[2] * src0->ne[3]);
        if (total_elems == 0) {
            return HTP_STATUS_OK;
        }

        uint32_t elem_start = 0;
        uint32_t nelem      = total_elems;
        const uint32_t elems_per_line = 128 / dst_elem_size;

        if (octx->ctx->mdev.count > 1) {
            bool can_split = htp_tensor_is_contiguous(dst, dst_elem_size) &&
                             htp_tensor_is_contiguous(src0, src0_elem_size) &&
                             (is_scalar || htp_tensor_is_contiguous(src1, src1_elem_size));
            for (uint32_t s = 2; can_split && s < n_srcs; s++) {
                can_split = htp_tensor_is_contiguous(octx->src[s], src1_elem_size);
            }
            const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
                total_elems, can_split ? elems_per_line : 0,
                octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
            elem_start = range.start;
            nelem      = range.count;
        }

        if (nelem == 0) {
            return HTP_STATUS_OK;
        }

        // Single-chunk fast path: issue src1 and src0 DMAs concurrently and skip work_queue/dummy-DMA setup.
        if ((nelem <= kparams->chunk_size || (is_scalar && (size_t) nelem * MAX(src0_elem_size, dst_elem_size) <= 8192u)) && n_srcs <= 2u) {
            const uint32_t s0_bytes  = nelem * src0_elem_size;
            const uint32_t d_bytes   = nelem * dst_elem_size;
            const size_t   s0_stride = hex_round_up(s0_bytes, 128);
            const size_t   d_stride  = hex_round_up(d_bytes, 128);
            const uint32_t s1_bytes  = is_scalar ? src1_elem_size : (nelem * src1_elem_size);
            const size_t   s1_stride = is_scalar ? 128u : hex_round_up(s1_bytes, 128);
            const size_t   total_vtcm = s0_stride + d_stride + s1_stride;
            if (total_vtcm <= octx->ctx->vtcm_size) {
                uint8_t *   s0_spad = (uint8_t *) octx->ctx->vtcm_base;
                uint8_t *   d_spad  = s0_spad + s0_stride;
                uint8_t *   s1_spad = d_spad + d_stride;
                dma_queue * dma_q   = octx->ctx->dma[0];
                const dma_addr_t s0_curr = src0->data + (size_t) elem_start * src0_elem_size;
                const dma_addr_t d_curr  = dst->data  + (size_t) elem_start * dst_elem_size;

                if (is_scalar) {
                    dma_queue_push(dma_q, dma_make_data(s1_spad, src1->data), 128, 0, src1_elem_size, 1);
                    dma_queue_push(dma_q, dma_make_data(s0_spad, s0_curr), s0_stride, s0_stride, s0_bytes, 1);
                    dma_queue_pop(dma_q); // s1 arrives while s0 is in flight
                    const HVX_Vector v_src1 = hvx_vmem(s1_spad);
                    float    scalar_f32 = 0.0f;
                    _Float16 scalar_f16 = 0;
                    if (type_key != 0) {
                        const HVX_Vector v_f32 = (src1_type == HTP_TYPE_F16) ? Q6_V_lo_W(hvx_vec_f16_to_f32(v_src1)) : v_src1;
                        scalar_f32 = hvx_vec_get_f32(v_f32);
                    } else {
                        scalar_f16 = hvx_vec_get_f16(v_src1);
                    }
                    dma_queue_pop(dma_q); // s0
                    htp_trace_event_start(&octx->ctx->trace[0], HTP_TRACE_EVT_HVX_COMP, 0);
                    if (compute_scalar_f32) {
                        compute_scalar_f32(d_spad, s0_spad, scalar_f32, nelem);
                    } else {
                        compute_scalar_f16(d_spad, s0_spad, scalar_f16, nelem);
                    }
                    htp_trace_event_stop(&octx->ctx->trace[0], HTP_TRACE_EVT_HVX_COMP, 0);
                } else {
                    const dma_addr_t s1_curr = src1->data + (size_t) elem_start * src1_elem_size;
                    dma_queue_push(dma_q, dma_make_data(s0_spad, s0_curr), s0_stride, s0_stride, s0_bytes, 1);
                    dma_queue_push(dma_q, dma_make_data(s1_spad, s1_curr), s1_stride, s1_stride, s1_bytes, 1);
                    dma_queue_pop(dma_q);
                    dma_queue_pop(dma_q);
                    htp_trace_event_start(&octx->ctx->trace[0], HTP_TRACE_EVT_HVX_COMP, 0);
                    compute(d_spad, s0_spad, s1_spad, nelem);
                    htp_trace_event_stop(&octx->ctx->trace[0], HTP_TRACE_EVT_HVX_COMP, 0);
                }

                dma_queue_push(dma_q, dma_make_data(d_curr, d_spad), d_stride, d_stride, d_bytes, 1);
                dma_queue_pop(dma_q);
                return HTP_STATUS_OK;
            }
        }

        if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
            return HTP_STATUS_INVAL_PARAMS;
        }

        struct htp_binary_kernel_params kp_live = *kparams;
        // Scale chunk size up to 64 KB when live VTCM allows and enough chunks remain for DMA overlap.
        if (kp_live.chunk_size > 0 && nelem >= (uint32_t) (8u * octx->n_hvx) * (kp_live.chunk_size * 2u)) {
            const uint32_t max_es = MAX(src0_elem_size, MAX(src1_elem_size, dst_elem_size));
            const uint32_t cap    = (max_es == 4u) ? 16384u : (max_es == 2u ? 32768u : 65536u);
            const uint32_t dbl_chunk = MIN(cap, kp_live.chunk_size * 2u);
            if (dbl_chunk > kp_live.chunk_size) {
                struct htp_binary_kernel_params kp_try = kp_live;
                kp_try.chunk_size = dbl_chunk;
                struct htp_binary_vtcm_layout try_layout;
                htp_binary_vtcm_layout_build(&try_layout, &kp_try, octx->ctx->vtcm_size);
                if (try_layout.total_bytes > 0 && try_layout.total_bytes <= octx->ctx->vtcm_size) {
                    kp_live = kp_try;
                }
            }
        }

        struct htp_binary_vtcm_layout vtcm_layout;
        htp_binary_vtcm_layout_build(&vtcm_layout, &kp_live, octx->ctx->vtcm_size);
        if (vtcm_layout.total_bytes == 0 || vtcm_layout.total_bytes > octx->ctx->vtcm_size) {
            return HTP_STATUS_VTCM_TOO_SMALL;
        }

        const uint32_t chunk_size = kp_live.chunk_size;
        const uint32_t total_chunks = (nelem + chunk_size - 1) / chunk_size;
        const uint32_t n_hvx = (total_chunks >= 2) ? MIN(octx->n_hvx, total_chunks) : 1;
        const uint32_t chunks_per_hvx = (total_chunks + n_hvx - 1) / n_hvx;

        binary_stagger_chunked_layout(&vtcm_layout, n_hvx, is_scalar, octx->ctx->vtcm_size);

        float scalar_f32 = 0.0f;
        _Float16 scalar_f16 = 0;
        if (is_scalar) {
            uint8_t * vtcm_src1 = VTCM_LAYOUT_PTR(uint8_t, octx->ctx->vtcm_base, vtcm_layout.off_src1);
            dma_queue * dma_q = octx->ctx->dma[0];
            dma_queue_push(dma_q, dma_make_data(vtcm_src1, src1->data), 128, 0, src1_elem_size, 1);
            dma_queue_pop(dma_q);

            const HVX_Vector v_src1 = hvx_vmem(vtcm_src1);
            if (type_key != 0) {
                const HVX_Vector v_f32 = (src1_type == HTP_TYPE_F16) ? Q6_V_lo_W(hvx_vec_f16_to_f32(v_src1)) : v_src1;
                scalar_f32 = hvx_vec_get_f32(v_f32);
            } else {
                scalar_f16 = hvx_vec_get_f16(v_src1);
            }
        }

        struct binary_chunked_context cctx = {
            .octx                = octx,
            .vtcm_layout         = vtcm_layout,
            .vtcm_base           = (uint8_t *) octx->ctx->vtcm_base,
            .elem_start          = elem_start,
            .nelem               = nelem,
            .chunk_size          = chunk_size,
            .chunks_per_hvx      = chunks_per_hvx,
            .total_chunks        = total_chunks,
            .n_srcs              = n_srcs,
            .src0_elem_size      = src0_elem_size,
            .src1_elem_size      = src1_elem_size,
            .dst_elem_size       = dst_elem_size,
            .is_scalar           = is_scalar,
            .scalar_f32          = scalar_f32,
            .scalar_f16          = scalar_f16,
            .compute             = compute,
            .compute_scalar_f32  = compute_scalar_f32,
            .compute_scalar_f16  = compute_scalar_f16,
        };

        work_queue_run(octx->ctx->hvx_queue, binary_thread_chunked, &cctx, n_hvx);
        return HTP_STATUS_OK;
    }

    uint32_t row_start = 0;
    uint32_t nrows     = src0_nrows;

    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(src0_nrows, 1,
                                                       octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        row_start = range.start;
        nrows     = range.count;
    }

    if (nrows == 0) {
        return HTP_STATUS_OK;
    }

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t n_hvx = octx->n_hvx;
    const size_t src0_row_size_aligned = kparams->src0_row_size_aligned;
    const size_t src1_row_size_aligned = kparams->src1_row_size_aligned;
    const size_t dst_row_size_aligned  = kparams->dst_row_size_aligned;

    struct htp_binary_context bctx;
    bctx.vtcm_base = (uint8_t *) octx->ctx->vtcm_base;
    htp_binary_vtcm_layout_build(&bctx.vtcm_layout, kparams, octx->ctx->vtcm_size);

    if (bctx.vtcm_layout.rows_per_buffer == 0 || bctx.vtcm_layout.total_bytes > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    binary_stagger_row_layout(&bctx.vtcm_layout, kparams, n_hvx, octx->ctx->vtcm_size);

    work_queue_func_t worker_func = NULL;
    void * compute_func = NULL;

    switch (kparams->kernel_type) {
        case HTP_BINARY_KERNEL_SAME_SHAPE:
            worker_func = binary_thread_vector_same_shape;
            if (type_key == 7) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_func = compute_same_shape_add_f32; break;
                    case HTP_OP_SUB: compute_func = compute_same_shape_sub_f32; break;
                    case HTP_OP_MUL: compute_func = compute_same_shape_mul_f32; break;
                    case HTP_OP_DIV: compute_func = compute_same_shape_div_f32; break;
                    default: break;
                }
            } else if (type_key == 0) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_func = compute_same_shape_add_f16; break;
                    case HTP_OP_SUB: compute_func = compute_same_shape_sub_f16; break;
                    case HTP_OP_MUL: compute_func = compute_same_shape_mul_f16; break;
                    case HTP_OP_DIV: compute_func = compute_same_shape_div_f16; break;
                    default: break;
                }
            } else {
                SELECT_MIXED_COMPUTE(compute_same_shape, type_key, compute_func);
            }
            break;
        case HTP_BINARY_KERNEL_ROW_BCAST:
            worker_func = binary_thread_vector_row_broadcast;
            if (table_type_key == 7) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_func = compute_row_bcast_add_f32; break;
                    case HTP_OP_SUB: compute_func = compute_row_bcast_sub_f32; break;
                    case HTP_OP_MUL: compute_func = compute_row_bcast_mul_f32; break;
                    case HTP_OP_DIV: compute_func = compute_row_bcast_div_f32; break;
                    default: break;
                }
            } else if (type_key == 0) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_func = compute_row_bcast_add_f16; break;
                    case HTP_OP_SUB: compute_func = compute_row_bcast_sub_f16; break;
                    case HTP_OP_MUL: compute_func = compute_row_bcast_mul_f16; break;
                    case HTP_OP_DIV: compute_func = compute_row_bcast_div_f16; break;
                    default: break;
                }
            } else {
                SELECT_MIXED_COMPUTE(compute_row_bcast, table_type_key, compute_func);
            }
            break;
        case HTP_BINARY_KERNEL_SCALAR:
            worker_func = binary_thread_scalar;
            if (table_type_key == 7) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_func = compute_scalar_add_f32; break;
                    case HTP_OP_SUB: compute_func = compute_scalar_sub_f32; break;
                    case HTP_OP_MUL: compute_func = compute_scalar_mul_f32; break;
                    case HTP_OP_DIV: compute_func = compute_scalar_div_f32; break;
                    default: break;
                }
            } else if (type_key == 0) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_func = compute_scalar_add_f16; break;
                    case HTP_OP_SUB: compute_func = compute_scalar_sub_f16; break;
                    case HTP_OP_MUL: compute_func = compute_scalar_mul_f16; break;
                    case HTP_OP_DIV: compute_func = compute_scalar_div_f16; break;
                    default: break;
                }
            } else {
                SELECT_MIXED_COMPUTE(compute_scalar, table_type_key, compute_func);
            }
            break;
        case HTP_BINARY_KERNEL_COMPLEX:
            worker_func = binary_thread_vector_complex;
            if (type_key == 7) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_func = compute_complex_add_f32; break;
                    case HTP_OP_SUB: compute_func = compute_complex_sub_f32; break;
                    case HTP_OP_MUL: compute_func = compute_complex_mul_f32; break;
                    case HTP_OP_DIV: compute_func = compute_complex_div_f32; break;
                    default: break;
                }
            } else if (type_key == 0) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_func = compute_complex_add_f16; break;
                    case HTP_OP_SUB: compute_func = compute_complex_sub_f16; break;
                    case HTP_OP_MUL: compute_func = compute_complex_mul_f16; break;
                    case HTP_OP_DIV: compute_func = compute_complex_div_f16; break;
                    default: break;
                }
            } else {
                SELECT_MIXED_COMPUTE(compute_complex, type_key, compute_func);
            }
            break;
        case HTP_BINARY_KERNEL_REPEAT:
            worker_func = binary_thread_element_repeat;
            if (type_key == 7) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_func = compute_repeat_add_f32; break;
                    case HTP_OP_SUB: compute_func = compute_repeat_sub_f32; break;
                    case HTP_OP_MUL: compute_func = compute_repeat_mul_f32; break;
                    case HTP_OP_DIV: compute_func = compute_repeat_div_f32; break;
                    default: break;
                }
            } else if (type_key == 0) {
                switch (octx->op) {
                    case HTP_OP_ADD: compute_func = compute_repeat_add_f16; break;
                    case HTP_OP_SUB: compute_func = compute_repeat_sub_f16; break;
                    case HTP_OP_MUL: compute_func = compute_repeat_mul_f16; break;
                    case HTP_OP_DIV: compute_func = compute_repeat_div_f16; break;
                    default: break;
                }
            } else {
                SELECT_MIXED_COMPUTE(compute_repeat, type_key, compute_func);
            }
            break;
        case HTP_BINARY_KERNEL_ADD_ID:
            if (octx->op == HTP_OP_ADD_ID) {
                worker_func = binary_thread_add_id;
                switch (type_key) {
                    case 0: compute_func = (void *) compute_add_id_f16_f16_f16; break;
                    case 1: compute_func = (void *) compute_add_id_f16_f16_f32; break;
                    case 2: compute_func = (void *) compute_add_id_f16_f32_f16; break;
                    case 3: compute_func = (void *) compute_add_id_f16_f32_f32; break;
                    case 4: compute_func = (void *) compute_add_id_f32_f16_f16; break;
                    case 5: compute_func = (void *) compute_add_id_f32_f16_f32; break;
                    case 6: compute_func = (void *) compute_add_id_f32_f32_f16; break;
                    case 7: compute_func = (void *) compute_add_id_f32_f32_f32; break;
                    default: break;
                }
            }
            break;
        case HTP_BINARY_KERNEL_MUL_ID:
            if (octx->op == HTP_OP_MUL_ID) {
                worker_func = binary_thread_add_id;
                switch (type_key) {
                    case 0: compute_func = (void *) compute_mul_id_f16_f16_f16; break;
                    case 1: compute_func = (void *) compute_mul_id_f16_f16_f32; break;
                    case 2: compute_func = (void *) compute_mul_id_f16_f32_f16; break;
                    case 3: compute_func = (void *) compute_mul_id_f16_f32_f32; break;
                    case 4: compute_func = (void *) compute_mul_id_f32_f16_f16; break;
                    case 5: compute_func = (void *) compute_mul_id_f32_f16_f32; break;
                    case 6: compute_func = (void *) compute_mul_id_f32_f32_f16; break;
                    case 7: compute_func = (void *) compute_mul_id_f32_f32_f32; break;
                    default: break;
                }
            }
            break;
        case HTP_BINARY_KERNEL_MUL_ID_SCALAR:
            if (octx->op == HTP_OP_MUL_ID) {
                worker_func = binary_thread_add_id;
                switch (table_type_key) {
                    case 0: compute_func = (void *) compute_mul_id_scalar_f16_f16_f16; break;
                    case 2: compute_func = (void *) compute_mul_id_scalar_f16_f32_f16; break;
                    case 3: compute_func = (void *) compute_mul_id_scalar_f16_f32_f32; break;
                    case 6: compute_func = (void *) compute_mul_id_scalar_f32_f32_f16; break;
                    case 7: compute_func = (void *) compute_mul_id_scalar_f32_f32_f32; break;
                    default: break;
                }
            }
            break;
        default: break;
    }

    if (!worker_func || !compute_func) {
        return HTP_STATUS_NO_SUPPORT;
    }

    dma_queue * dma_q = octx->ctx->dma[0];
    uint8_t * vtcm_src1 = VTCM_LAYOUT_PTR(uint8_t, bctx.vtcm_base, bctx.vtcm_layout.off_src1);
    if (kparams->kernel_type == HTP_BINARY_KERNEL_ROW_BCAST) {
        if (!(kparams->flags & HTP_BINARY_FLAG_SRC1_STRIDED)) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src1, src1->data), bctx.vtcm_layout.src1_size, 0, src1->ne[0] * src1_elem_size, 1);
        } else {
            dma_queue_push(dma_q, dma_make_data(vtcm_src1, src1->data), src1_elem_size, src1->nb[0], src1_elem_size, src1->ne[0]);
        }
    } else if (kparams->kernel_type == HTP_BINARY_KERNEL_SCALAR ||
               kparams->kernel_type == HTP_BINARY_KERNEL_REPEAT ||
               kparams->kernel_type == HTP_BINARY_KERNEL_COMPLEX) {
        if (!(kparams->flags & HTP_BINARY_FLAG_SRC1_STRIDED)) {
            const size_t src1_bytes = (size_t) src1->ne[0] * src1->ne[1] * src1->ne[2] * src1->ne[3] * src1_elem_size;
            dma_queue_push(dma_q, dma_make_data(vtcm_src1, src1->data), bctx.vtcm_layout.src1_size, 0, src1_bytes, 1);
            if (kparams->kernel_type == HTP_BINARY_KERNEL_SCALAR && octx->src[2] != NULL) {
                uint8_t * vtcm_src2 = VTCM_LAYOUT_PTR(uint8_t, bctx.vtcm_base, bctx.vtcm_layout.off_src2);
                dma_queue_push(dma_q, dma_make_data(vtcm_src2, octx->src[2]->data), bctx.vtcm_layout.src2_size, 0, src1_bytes, 1);
            }
        } else {
            const uint32_t ne11 = src1->ne[1];
            const uint32_t ne12 = src1->ne[2];
            const uint32_t ne13 = src1->ne[3];
            const size_t row_bytes = src1->ne[0] * src1_elem_size;
            if (src1->nb[0] == src1_elem_size) {
                for (uint32_t i13 = 0; i13 < ne13; i13++) {
                    for (uint32_t i12 = 0; i12 < ne12; i12++) {
                        dma_addr_t src_addr = src1->data + i13 * src1->nb[3] + i12 * src1->nb[2];
                        uint8_t * dst_ptr = vtcm_src1 + (i13 * ne12 * ne11 + i12 * ne11) * row_bytes;
                        while (!dma_queue_push(dma_q, dma_make_data(dst_ptr, src_addr),
                                               row_bytes, src1->nb[1], row_bytes, ne11)) {
                            dma_queue_pop(dma_q);
                        }
                    }
                }
            } else {
                for (uint32_t i13 = 0; i13 < ne13; i13++) {
                    for (uint32_t i12 = 0; i12 < ne12; i12++) {
                        for (uint32_t i11 = 0; i11 < ne11; i11++) {
                            dma_addr_t src_addr = src1->data + i13 * src1->nb[3] + i12 * src1->nb[2] + i11 * src1->nb[1];
                            uint8_t * dst_ptr = vtcm_src1 + ((i13 * ne12 * ne11 + i12 * ne11 + i11) * src1->ne[0]) * src1_elem_size;
                            while (!dma_queue_push(dma_q, dma_make_data(dst_ptr, src_addr),
                                                   src1_elem_size, src1->nb[0], src1_elem_size, src1->ne[0])) {
                                dma_queue_pop(dma_q);
                            }
                        }
                    }
                }
            }
        }
    } else if (kparams->kernel_type == HTP_BINARY_KERNEL_ADD_ID ||
               kparams->kernel_type == HTP_BINARY_KERNEL_MUL_ID) {
        const struct htp_tensor * src2 = octx->src[2];
        uint8_t * vtcm_src2 = VTCM_LAYOUT_PTR(uint8_t, bctx.vtcm_base, bctx.vtcm_layout.off_src2);
        if (!(kparams->flags & HTP_BINARY_FLAG_SRC1_STRIDED)) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src1, src1->data),
                           kparams->src1_row_size_aligned, src1->nb[1],
                           src1->ne[0] * src1_elem_size, src1->ne[1]);
        } else {
            for (uint32_t i11 = 0; i11 < src1->ne[1]; i11++) {
                dma_addr_t src_addr = src1->data + i11 * src1->nb[1];
                uint8_t * dst_ptr = vtcm_src1 + i11 * kparams->src1_row_size_aligned;
                while (!dma_queue_push(dma_q, dma_make_data(dst_ptr, src_addr),
                                       src1_elem_size, src1->nb[0], src1_elem_size, src1->ne[0])) {
                    dma_queue_pop(dma_q);
                }
            }
        }
        const size_t src2_row_bytes = src2->ne[0] * sizeof(int32_t);
        while (!dma_queue_push(dma_q, dma_make_data(vtcm_src2, src2->data),
                               src2_row_bytes, src2->nb[1],
                               src2_row_bytes, src2->ne[1])) {
            dma_queue_pop(dma_q);
        }
    } else if (kparams->kernel_type == HTP_BINARY_KERNEL_MUL_ID_SCALAR) {
        const struct htp_tensor * src2 = octx->src[2];
        uint8_t * vtcm_src2 = VTCM_LAYOUT_PTR(uint8_t, bctx.vtcm_base, bctx.vtcm_layout.off_src2);
        if (!(kparams->flags & HTP_BINARY_FLAG_SRC1_STRIDED)) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src1, src1->data),
                           bctx.vtcm_layout.src1_size, 0,
                           src1->ne[0] * src1_elem_size, 1);
        } else {
            dma_queue_push(dma_q, dma_make_data(vtcm_src1, src1->data),
                           src1_elem_size, src1->nb[0], src1_elem_size, src1->ne[0]);
        }
        const size_t src2_row_bytes = src2->ne[0] * sizeof(int32_t);
        dma_queue_push(dma_q, dma_make_data(vtcm_src2, src2->data),
                       src2_row_bytes, src2->nb[1],
                       src2_row_bytes, src2->ne[1]);
    }

    const bool single_row_inline = (nrows == 1u) &&
                                   (kparams->kernel_type == HTP_BINARY_KERNEL_ROW_BCAST ||
                                    kparams->kernel_type == HTP_BINARY_KERNEL_SCALAR);
    uint32_t   sr_i03 = 0, sr_i02 = 0, sr_i01 = 0;
    dma_addr_t sr_dst_addr = 0;
    uint8_t *  sr_s0_spad  = NULL;
    uint8_t *  sr_d_spad   = NULL;

    if (single_row_inline) {
        sr_i03 = fastdiv(row_start, &kparams->div_ne012);
        const uint32_t rem = row_start - sr_i03 * (src0->ne[2] * src0->ne[1]);
        sr_i02 = fastdiv(rem, &kparams->div_ne01);
        sr_i01 = rem - sr_i02 * src0->ne[1];
        const dma_addr_t sr_src0_addr = src0->data + sr_i03 * src0->nb[3] + sr_i02 * src0->nb[2] + sr_i01 * src0->nb[1];
        sr_dst_addr = dst->data + sr_i03 * dst->nb[3] + sr_i02 * dst->nb[2] + sr_i01 * dst->nb[1];
        sr_s0_spad  = VTCM_LAYOUT_PTR(uint8_t, bctx.vtcm_base, bctx.vtcm_layout.off_src0);
        sr_d_spad   = VTCM_LAYOUT_PTR(uint8_t, bctx.vtcm_base, bctx.vtcm_layout.off_dst);
        // Overlap single-row src0 DMA with src1/src2 DMA on main dma_q.
        while (!dma_queue_push(dma_q, dma_make_data(sr_s0_spad, sr_src0_addr), src0_row_size_aligned, src0->nb[1], src0_row_size, 1)) {
            dma_queue_pop(dma_q);
        }
    }

    bctx.octx                  = octx;
    bctx.nrows_per_hvx         = fastdiv(nrows + n_hvx - 1, &octx->n_hvx_div);
    bctx.total_rows            = nrows;
    bctx.row_start             = row_start;
    bctx.n_srcs                = n_srcs;
    // Cap per-DMA block size so threads get >= 4 pipelined blocks when blocks exceed 16 KB.
    uint32_t block_max         = bctx.vtcm_layout.rows_per_buffer;
    const size_t max_row_bytes = MAX(src0_row_size_aligned, dst_row_size_aligned);
    if (bctx.nrows_per_hvx >= 4u && (size_t) MIN(block_max, bctx.nrows_per_hvx) * max_row_bytes > 16384u) {
        const uint32_t min_blk    = (uint32_t) MAX(1u, 16384u / max_row_bytes);
        const uint32_t target_blk = MAX(min_blk, bctx.nrows_per_hvx >> 2);
        block_max = MIN(block_max, target_blk);
    }
    bctx.block_max             = block_max;
    bctx.src0_row_size_aligned = src0_row_size_aligned;
    bctx.src1_row_size_aligned = src1_row_size_aligned;
    bctx.dst_row_size_aligned  = dst_row_size_aligned;
    bctx.src0_row_size         = src0_row_size;
    bctx.src1_row_size         = src1_row_size;
    bctx.dst_row_size          = dst_row_size;
    bctx.src0_elem_size        = src0_elem_size;
    bctx.src1_elem_size        = src1_elem_size;
    bctx.dst_elem_size         = dst_elem_size;
    bctx.src1_table_elem_size  = table_type_key == 0 ? sizeof(_Float16) : sizeof(float);

    bctx.src0_dim1_div  = kparams->div_ne01;
    bctx.src0_dim12_div = kparams->div_ne012;

    bctx.src1_dim1_div  = kparams->div_ne11;
    bctx.src1_dim2_div  = kparams->div_ne12;
    bctx.src1_dim3_div  = kparams->div_ne13;

    bctx.split_at_ne01  = (kparams->flags & HTP_BINARY_FLAG_SPLIT_NE01) != 0;
    bctx.split_at_ne02  = (kparams->flags & HTP_BINARY_FLAG_SPLIT_NE02) != 0;
    bctx.compute        = compute_func;

    if (kparams->kernel_type == HTP_BINARY_KERNEL_ROW_BCAST ||
        kparams->kernel_type == HTP_BINARY_KERNEL_SCALAR ||
        kparams->kernel_type == HTP_BINARY_KERNEL_REPEAT ||
        kparams->kernel_type == HTP_BINARY_KERNEL_COMPLEX ||
        kparams->kernel_type == HTP_BINARY_KERNEL_ADD_ID ||
        kparams->kernel_type == HTP_BINARY_KERNEL_MUL_ID ||
        kparams->kernel_type == HTP_BINARY_KERNEL_MUL_ID_SCALAR) {
        dma_queue_flush(dma_q);
        if ((kparams->kernel_type == HTP_BINARY_KERNEL_ROW_BCAST ||
             kparams->kernel_type == HTP_BINARY_KERNEL_SCALAR ||
             kparams->kernel_type == HTP_BINARY_KERNEL_MUL_ID_SCALAR) &&
            type_key != 0 && src1_type == HTP_TYPE_F16) {
            binary_expand_f16_to_f32(vtcm_src1, (uint32_t) (src1->ne[0] * src1->ne[1] * src1->ne[2] * src1->ne[3]));
        }
        if (kparams->kernel_type == HTP_BINARY_KERNEL_SCALAR && octx->src[2] != NULL && octx->op == HTP_OP_MUL) {
            uint8_t * vtcm_src2 = VTCM_LAYOUT_PTR(uint8_t, bctx.vtcm_base, bctx.vtcm_layout.off_src2);
            const uint32_t n_scalars = src1->ne[0] * src1->ne[1] * src1->ne[2] * src1->ne[3];
            if (src0_type == HTP_TYPE_F32) {
                hvx_mul_f32_aaa(vtcm_src1, vtcm_src1, vtcm_src2, n_scalars);
            } else if (src0_type == HTP_TYPE_F16) {
                hvx_mul_f16_aaa(vtcm_src1, vtcm_src1, vtcm_src2, n_scalars);
            }
        }
    }

    if (single_row_inline) {
        if (kparams->kernel_type == HTP_BINARY_KERNEL_ROW_BCAST) {
            ((compute_row_bcast_t) compute_func)(sr_d_spad, sr_s0_spad, vtcm_src1, 1u,
                                                 dst_row_size_aligned, src0_row_size_aligned, src0->ne[0]);
        } else {
            const uint32_t  i13 = fastmodulo(sr_i03, src1->ne[3], &bctx.src1_dim3_div);
            const uint32_t  i12 = fastmodulo(sr_i02, src1->ne[2], &bctx.src1_dim2_div);
            const uint32_t  i11 = fastmodulo(sr_i01, src1->ne[1], &bctx.src1_dim1_div);
            const uint8_t * scalar_table = vtcm_src1 +
                ((size_t) i13 * src1->ne[2] + i12) * (size_t) src1->ne[1] * bctx.src1_table_elem_size;
            ((compute_scalar_t) compute_func)(sr_d_spad, sr_s0_spad, scalar_table, i11, src1->ne[1], 1u,
                                              dst_row_size_aligned, src0_row_size_aligned, src0->ne[0]);
        }
        dma_queue_push(dma_q, dma_make_data(sr_dst_addr, sr_d_spad), dst->nb[1], dst_row_size_aligned, dst_row_size, 1);
        dma_queue_flush(dma_q);
        return HTP_STATUS_OK;
    }

    work_queue_run(octx->ctx->hvx_queue, worker_func, &bctx, n_hvx);

    return HTP_STATUS_OK;
}

int op_binary(struct htp_ops_context * octx) {
    const uint32_t src0_type = octx->src[0]->type;
    if ((src0_type == HTP_TYPE_F32) || (src0_type == HTP_TYPE_F16)) {
        return execute_op_binary(octx);
    }

    return HTP_STATUS_NO_SUPPORT;
}
