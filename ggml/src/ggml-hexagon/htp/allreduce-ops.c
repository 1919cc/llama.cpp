#include <HAP_farf.h>
#include <HAP_perf.h>
#include <stdatomic.h>
#include <math.h>
#include <string.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "hvx-utils.h"
#include "hvx-arith.h"
#include "hvx-quant.h"
#include "htp-tensor.h"
#include "dma-queue.h"
#include "htp-trace.h"
#include "allreduce-ops.h"
#include "htp-fence.h"

struct htp_allreduce_context {
    struct htp_ops_context * octx;
    uint32_t n_ranks;
    uint32_t n_dsts;
    uint32_t nelem;
    uint32_t ne0;
    uint32_t row_size_aligned;
    uint32_t rank_elem_start;
    uint32_t rank_nelem;
    uint32_t elems_per_hvx;
    uint32_t block_elems;
    uint32_t vtcm_size_per_hvx;
    bool     is_row_bcast;
    uint8_t * src_spad_base[HTP_ALLREDUCE_MAX_RANKS];
    uint8_t * dst_spad_base;
    uint8_t * res_spad_base;
};

static inline HVX_Vector hvx_ar_add_f16(HVX_Vector a, HVX_Vector b) {
#if __HVX_ARCH__ >= 85
    return Q6_Vhf_vadd_VhfVhf(a, b);
#else
    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a, b));
#endif
}

static inline HVX_Vector hvx_ar_add_f32(HVX_Vector a, HVX_Vector b) {
#if __HVX_ARCH__ >= 79
    return Q6_Vsf_vadd_VsfVsf(a, b);
#else
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
#endif
}

#define DEFINE_HVX_ALLREDUCE_FUSED_SUM(SUFFIX, TYPE, VLEN_ELEMS, ADD_OP, FALLBACK_FN)                           \
static __attribute__((noinline)) void hvx_allreduce_sum_##SUFFIX(                                               \
    uint8_t * restrict d,                                                                                       \
    const uint8_t * const * srcs,                                                                               \
    uint32_t n_ranks,                                                                                           \
    const uint8_t * restrict res,                                                                               \
    uint32_t n                                                                                                  \
) {                                                                                                             \
    HVX_Vector * restrict vd        = (HVX_Vector *) d;                                                         \
    const HVX_Vector * restrict vs0 = (const HVX_Vector *) srcs[0];                                             \
    const HVX_Vector * restrict vs1 = (const HVX_Vector *) srcs[1];                                             \
    const uint32_t nvec = n / (VLEN_ELEMS);                                                                     \
    const uint32_t nloe = n % (VLEN_ELEMS);                                                                     \
    if (n_ranks == 2 && !res) {                                                                                 \
        for (uint32_t i = 0; i < nvec; i++) {                                                                   \
            vd[i] = ADD_OP(vs0[i], vs1[i]);                                                                     \
        }                                                                                                       \
        if (nloe) {                                                                                             \
            hvx_vec_store_a(&vd[nvec], nloe * sizeof(TYPE), ADD_OP(vs0[nvec], vs1[nvec]));                      \
        }                                                                                                       \
        return;                                                                                                 \
    }                                                                                                           \
    if (n_ranks == 2 && res) {                                                                                  \
        const HVX_Vector * restrict vr = (const HVX_Vector *) res;                                              \
        for (uint32_t i = 0; i < nvec; i++) {                                                                   \
            vd[i] = ADD_OP(ADD_OP(vs0[i], vs1[i]), vr[i]);                                                      \
        }                                                                                                       \
        if (nloe) {                                                                                             \
            hvx_vec_store_a(&vd[nvec], nloe * sizeof(TYPE), ADD_OP(ADD_OP(vs0[nvec], vs1[nvec]), vr[nvec]));    \
        }                                                                                                       \
        return;                                                                                                 \
    }                                                                                                           \
    if (n_ranks == 3 && !res) {                                                                                 \
        const HVX_Vector * restrict vs2 = (const HVX_Vector *) srcs[2];                                         \
        for (uint32_t i = 0; i < nvec; i++) {                                                                   \
            vd[i] = ADD_OP(ADD_OP(vs0[i], vs1[i]), vs2[i]);                                                     \
        }                                                                                                       \
        if (nloe) {                                                                                             \
            hvx_vec_store_a(&vd[nvec], nloe * sizeof(TYPE), ADD_OP(ADD_OP(vs0[nvec], vs1[nvec]), vs2[nvec]));   \
        }                                                                                                       \
        return;                                                                                                 \
    }                                                                                                           \
    if (n_ranks == 3 && res) {                                                                                  \
        const HVX_Vector * restrict vs2 = (const HVX_Vector *) srcs[2];                                         \
        const HVX_Vector * restrict vr  = (const HVX_Vector *) res;                                             \
        for (uint32_t i = 0; i < nvec; i++) {                                                                   \
            HVX_Vector a = ADD_OP(vs0[i], vs1[i]);                                                              \
            HVX_Vector b = ADD_OP(vs2[i], vr[i]);                                                               \
            vd[i] = ADD_OP(a, b);                                                                               \
        }                                                                                                       \
        if (nloe) {                                                                                             \
            HVX_Vector a = ADD_OP(vs0[nvec], vs1[nvec]);                                                        \
            HVX_Vector b = ADD_OP(vs2[nvec], vr[nvec]);                                                         \
            hvx_vec_store_a(&vd[nvec], nloe * sizeof(TYPE), ADD_OP(a, b));                                      \
        }                                                                                                       \
        return;                                                                                                 \
    }                                                                                                           \
    if (n_ranks == 4 && !res) {                                                                                 \
        const HVX_Vector * restrict vs2 = (const HVX_Vector *) srcs[2];                                         \
        const HVX_Vector * restrict vs3 = (const HVX_Vector *) srcs[3];                                         \
        for (uint32_t i = 0; i < nvec; i++) {                                                                   \
            HVX_Vector a = ADD_OP(vs0[i], vs1[i]);                                                              \
            HVX_Vector b = ADD_OP(vs2[i], vs3[i]);                                                              \
            vd[i] = ADD_OP(a, b);                                                                               \
        }                                                                                                       \
        if (nloe) {                                                                                             \
            HVX_Vector a = ADD_OP(vs0[nvec], vs1[nvec]);                                                        \
            HVX_Vector b = ADD_OP(vs2[nvec], vs3[nvec]);                                                        \
            hvx_vec_store_a(&vd[nvec], nloe * sizeof(TYPE), ADD_OP(a, b));                                      \
        }                                                                                                       \
        return;                                                                                                 \
    }                                                                                                           \
    if (n_ranks == 4 && res) {                                                                                  \
        const HVX_Vector * restrict vs2 = (const HVX_Vector *) srcs[2];                                         \
        const HVX_Vector * restrict vs3 = (const HVX_Vector *) srcs[3];                                         \
        const HVX_Vector * restrict vr  = (const HVX_Vector *) res;                                             \
        for (uint32_t i = 0; i < nvec; i++) {                                                                   \
            HVX_Vector a = ADD_OP(vs0[i], vs1[i]);                                                              \
            HVX_Vector b = ADD_OP(vs2[i], vs3[i]);                                                              \
            vd[i] = ADD_OP(ADD_OP(a, b), vr[i]);                                                                \
        }                                                                                                       \
        if (nloe) {                                                                                             \
            HVX_Vector a = ADD_OP(vs0[nvec], vs1[nvec]);                                                        \
            HVX_Vector b = ADD_OP(vs2[nvec], vs3[nvec]);                                                        \
            hvx_vec_store_a(&vd[nvec], nloe * sizeof(TYPE), ADD_OP(ADD_OP(a, b), vr[nvec]));                    \
        }                                                                                                       \
        return;                                                                                                 \
    }                                                                                                           \
    FALLBACK_FN(d, srcs[0], srcs[1], n);                                                                        \
    for (uint32_t s = 2; s < n_ranks; s++) {                                                                    \
        FALLBACK_FN(d, d, srcs[s], n);                                                                          \
    }                                                                                                           \
    if (res) {                                                                                                  \
        FALLBACK_FN(d, d, res, n);                                                                              \
    }                                                                                                           \
}

DEFINE_HVX_ALLREDUCE_FUSED_SUM(f16, __fp16, VLEN_FP16, hvx_ar_add_f16, hvx_add_f16_aaa)
DEFINE_HVX_ALLREDUCE_FUSED_SUM(f32, float,  VLEN_FP32, hvx_ar_add_f32, hvx_add_f32_aaa)

static __attribute__((noinline)) void hvx_allreduce_sum_q8_f32(
    float * restrict dst,
    const uint8_t * const * srcs,
    uint32_t n_ranks,
    const float * restrict res,
    uint32_t n
) {
    const uint32_t nb        = n / QK8_0;
    const HVX_Vector c_qs    = hvx_vmem(hvx_q8_0_qs_vrdelta);
    const HVX_Vector c_s01   = hvx_vmem(hvx_q8_0_s01_vdelta);
    const HVX_Vector c_s23   = hvx_vmem(hvx_q8_0_s23_vdelta);
    const HVX_VectorPred q120 = Q6_Q_vsetq_R(120);

    uint32_t b = 0;
    for (; b + 3 < nb; b += 4) {
        HVX_Vector a0 = res ? hvx_vmem(res + (b + 0) * 32) : Q6_V_vzero();
        HVX_Vector a1 = res ? hvx_vmem(res + (b + 1) * 32) : Q6_V_vzero();
        HVX_Vector a2 = res ? hvx_vmem(res + (b + 2) * 32) : Q6_V_vzero();
        HVX_Vector a3 = res ? hvx_vmem(res + (b + 3) * 32) : Q6_V_vzero();

        for (uint32_t r = 0; r < n_ranks; r++) {
            const uint8_t *  s  = srcs[r] + (size_t) b * sizeof(block_q8_0);
            const HVX_Vector v0 = *(const HVX_UVector *) s;
            const HVX_Vector v1 = *(const HVX_UVector *) (s + VLEN);
            const HVX_Vector qs = Q6_V_vmux_QVV(q120, Q6_V_vrdelta_VV(v0, c_qs), Q6_V_vror_VR(v1, 8));

            const HVX_VectorPair d01  = hvx_vec_f16_to_f32(Q6_V_vdelta_VV(v0, c_s01));
            const HVX_VectorPair d23  = hvx_vec_f16_to_f32(Q6_V_vdelta_VV(v0, c_s23));
            const HVX_VectorPair qh   = Q6_Wh_vunpack_Vb(qs);
            const HVX_VectorPair qw01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(qh));
            const HVX_VectorPair qw23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(qh));

            a0 = hvx_ar_add_f32(a0, hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(qw01)), Q6_V_lo_W(d01)));
            a1 = hvx_ar_add_f32(a1, hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(qw01)), Q6_V_hi_W(d01)));
            a2 = hvx_ar_add_f32(a2, hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(qw23)), Q6_V_lo_W(d23)));
            a3 = hvx_ar_add_f32(a3, hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(qw23)), Q6_V_hi_W(d23)));
        }

        hvx_vmem(dst + (b + 0) * 32) = a0;
        hvx_vmem(dst + (b + 1) * 32) = a1;
        hvx_vmem(dst + (b + 2) * 32) = a2;
        hvx_vmem(dst + (b + 3) * 32) = a3;
    }

    for (; b < nb; b++) {
        HVX_Vector acc = res ? hvx_vmem(res + b * 32) : Q6_V_vzero();
        for (uint32_t r = 0; r < n_ranks; r++) {
            const block_q8_0 * blk = ((const block_q8_0 *) srcs[r]) + b;
            HVX_Vector vd_f16 = Q6_Vh_vsplat_R(*(const int16_t *) &blk->d);
            HVX_Vector vd     = Q6_V_lo_W(hvx_vec_f16_to_f32(vd_f16));
            HVX_Vector vq     = *(const HVX_UVector *) blk->qs;
            HVX_Vector v32    = Q6_V_lo_W(Q6_Ww_vunpack_Vh(Q6_V_lo_W(Q6_Wh_vunpack_Vb(vq))));
            acc = hvx_ar_add_f32(acc, hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(v32), vd));
        }
        hvx_vmem(dst + b * 32) = acc;
    }
}

#define DEFINE_ALLREDUCE_THREAD_DMA_1D_Q8(SUFFIX, HAS_ADD)                                                        \
static void allreduce_thread_dma_1d_q8_##SUFFIX(const htp_thread_t * th, unsigned int nth, unsigned int ith,      \
                                                void * data) {                                                    \
    (void) nth;                                                                                                   \
    struct htp_allreduce_context * actx = (struct htp_allreduce_context *) data;                                  \
    struct htp_ops_context * octx = actx->octx;                                                                   \
    const uint32_t n_ranks     = actx->n_ranks;                                                                   \
    const uint32_t n_dsts      = actx->n_dsts;                                                                    \
    const uint32_t block_elems = actx->block_elems;                                                               \
    const uint32_t dr  = actx->elems_per_hvx;                                                                     \
    const uint32_t ir0 = actx->rank_elem_start + dr * ith;                                                        \
    const uint32_t ir1 = MIN(ir0 + dr, actx->rank_elem_start + actx->rank_nelem);                                 \
    if (ir0 >= ir1) return;                                                                                       \
    struct htp_thread_trace * tr = th->trace;                                                                     \
    dma_queue * dma_q = th->dma_q;                                                                                \
    const size_t vtcm_hvx_offset = ith * actx->vtcm_size_per_hvx;                                                 \
    uint8_t * dst_spad_base = actx->dst_spad_base + vtcm_hvx_offset;                                              \
    uint8_t * res_spad_base = HAS_ADD ? (actx->res_spad_base + vtcm_hvx_offset) : NULL;                           \
    const size_t spad_half = actx->vtcm_size_per_hvx / 2;                                                         \
    uint32_t ir_prefetch = ir0;                                                                                   \
    int spad_idx = 0;                                                                                             \
    for (int k = 0; k < 2 && ir_prefetch < ir1; k++) {                                                            \
        uint32_t cur_elems = MIN(block_elems, ir1 - ir_prefetch);                                                 \
        size_t   dst_bytes = cur_elems * sizeof(float);                                                           \
        size_t   q8_bytes  = (cur_elems / QK8_0) * sizeof(block_q8_0);                                            \
        uint8_t * d_spad   = dst_spad_base + spad_idx * spad_half;                                                \
        for (uint32_t d = 0; d < n_dsts; d++) {                                                                   \
            dma_addr_t d_ddr = octx->dsts[d]->data + ir_prefetch * sizeof(float);                                 \
            dma_queue_push(dma_q, dma_make_data(d_ddr, d_spad), dst_bytes, dst_bytes, dst_bytes, 0);              \
        }                                                                                                         \
        for (uint32_t s = 0; s < n_ranks; s++) {                                                                  \
            uint8_t * s_spad = actx->src_spad_base[s] + vtcm_hvx_offset + spad_idx * spad_half;                   \
            const dma_addr_t s_ddr = octx->src[s]->data + (ir_prefetch / QK8_0) * sizeof(block_q8_0);             \
            dma_queue_push(dma_q, dma_make_data(s_spad, s_ddr), q8_bytes, q8_bytes, q8_bytes, 1);                 \
        }                                                                                                         \
        if (HAS_ADD) {                                                                                            \
            uint8_t * r_spad = res_spad_base + spad_idx * spad_half;                                              \
            const dma_addr_t r_ddr = octx->src[2 * n_ranks]->data + ir_prefetch * sizeof(float);                  \
            dma_queue_push(dma_q, dma_make_data(r_spad, r_ddr), dst_bytes, dst_bytes, dst_bytes, 1);              \
        }                                                                                                         \
        ir_prefetch += cur_elems;                                                                                 \
        spad_idx ^= 1;                                                                                            \
    }                                                                                                             \
    int comp_spad_idx = 0;                                                                                        \
    for (uint32_t ir = ir0; ir < ir1; ) {                                                                         \
        uint32_t cur_elems = MIN(block_elems, ir1 - ir);                                                          \
        size_t   dst_bytes = cur_elems * sizeof(float);                                                           \
        for (uint32_t d = 0; d < n_dsts; d++) { dma_queue_pop(dma_q); }                                           \
        for (uint32_t s = 0; s < n_ranks; s++) { dma_queue_pop(dma_q); }                                          \
        if (HAS_ADD) { dma_queue_pop(dma_q); }                                                                    \
        uint8_t * d_spad = dst_spad_base + comp_spad_idx * spad_half;                                             \
        const uint8_t * s_ptrs[HTP_ALLREDUCE_MAX_RANKS];                                                          \
        for (uint32_t s = 0; s < n_ranks; s++) {                                                                  \
            s_ptrs[s] = actx->src_spad_base[s] + vtcm_hvx_offset + comp_spad_idx * spad_half;                     \
        }                                                                                                         \
        const float * r_spad = HAS_ADD ? (const float *) (res_spad_base + comp_spad_idx * spad_half) : NULL;      \
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);                                         \
        hvx_allreduce_sum_q8_f32((float *) d_spad, s_ptrs, n_ranks, r_spad, cur_elems);                           \
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);                                          \
        for (uint32_t d = 0; d < n_dsts; d++) {                                                                   \
            dma_addr_t d_ddr = octx->dsts[d]->data + ir * sizeof(float);                                          \
            dma_queue_push(dma_q, dma_make_data(d_ddr, d_spad), dst_bytes, dst_bytes, dst_bytes, 1);              \
        }                                                                                                         \
        if (ir_prefetch < ir1) {                                                                                  \
            uint32_t next_elems = MIN(block_elems, ir1 - ir_prefetch);                                            \
            size_t   next_dst   = next_elems * sizeof(float);                                                     \
            size_t   next_q8    = (next_elems / QK8_0) * sizeof(block_q8_0);                                      \
            for (uint32_t s = 0; s < n_ranks; s++) {                                                              \
                uint8_t * s_spad = actx->src_spad_base[s] + vtcm_hvx_offset + comp_spad_idx * spad_half;          \
                const dma_addr_t s_next = octx->src[s]->data + (ir_prefetch / QK8_0) * sizeof(block_q8_0);        \
                dma_queue_push(dma_q, dma_make_data(s_spad, s_next), next_q8, next_q8, next_q8, 1);               \
            }                                                                                                     \
            if (HAS_ADD) {                                                                                        \
                uint8_t * r_spad_next = res_spad_base + comp_spad_idx * spad_half;                                \
                const dma_addr_t r_next = octx->src[2 * n_ranks]->data + ir_prefetch * sizeof(float);             \
                dma_queue_push(dma_q, dma_make_data(r_spad_next, r_next), next_dst, next_dst, next_dst, 1);       \
            }                                                                                                     \
            ir_prefetch += next_elems;                                                                            \
        }                                                                                                         \
        comp_spad_idx ^= 1;                                                                                       \
        ir += cur_elems;                                                                                          \
    }                                                                                                             \
    dma_queue_flush(dma_q);                                                                                       \
}

DEFINE_ALLREDUCE_THREAD_DMA_1D_Q8(f32, 0)
DEFINE_ALLREDUCE_THREAD_DMA_1D_Q8(add_f32, 1)

#define DEFINE_ALLREDUCE_THREAD_DMA_1D(SUFFIX, TYPE, HVX_ADD_FN, HAS_ADD)                                         \
static void allreduce_thread_dma_1d_##SUFFIX(const htp_thread_t * th, unsigned int nth, unsigned int ith,         \
                                             void * data) {                                                       \
    struct htp_allreduce_context * actx = (struct htp_allreduce_context *) data;                                  \
    struct htp_ops_context * octx = actx->octx;                                                                   \
                                                                                                                  \
    const uint32_t n_ranks     = actx->n_ranks;                                                                   \
    const uint32_t n_dsts      = actx->n_dsts;                                                                    \
    const uint32_t block_elems = actx->block_elems;                                                               \
                                                                                                                  \
    const uint32_t dr  = actx->elems_per_hvx;                                                                     \
    const uint32_t ir0 = actx->rank_elem_start + dr * ith;                                                        \
    const uint32_t ir1 = MIN(ir0 + dr, actx->rank_elem_start + actx->rank_nelem);                                 \
    if (ir0 >= ir1) return;                                                                                       \
                                                                                                                  \
    struct htp_thread_trace * tr = th->trace;                                                                     \
    dma_queue * dma_q = th->dma_q;                                                                                \
                                                                                                                  \
    const size_t vtcm_hvx_offset = ith * actx->vtcm_size_per_hvx;                                                 \
    uint8_t * dst_spad_base = actx->dst_spad_base + vtcm_hvx_offset;                                              \
    uint8_t * res_spad_base = HAS_ADD ? (actx->res_spad_base + vtcm_hvx_offset) : NULL;                           \
                                                                                                                  \
    const size_t spad_half = actx->vtcm_size_per_hvx / 2;                                                         \
    uint32_t ir_prefetch = ir0;                                                                                   \
    int spad_idx = 0;                                                                                             \
                                                                                                                  \
    for (int k = 0; k < 2 && ir_prefetch < ir1; k++) {                                                            \
        uint32_t cur_elems = MIN(block_elems, ir1 - ir_prefetch);                                                 \
        size_t   cur_bytes = cur_elems * sizeof(TYPE);                                                            \
        uint8_t * d_spad = dst_spad_base + spad_idx * spad_half;                                                  \
        for (uint32_t d = 0; d < n_dsts; d++) {                                                                   \
            dma_addr_t d_ddr = octx->dsts[d]->data + ir_prefetch * sizeof(TYPE);                                  \
            dma_queue_push(dma_q, dma_make_data(d_ddr, d_spad), cur_bytes, cur_bytes, cur_bytes, 0);              \
        }                                                                                                         \
        for (uint32_t s = 0; s < n_ranks; s++) {                                                                  \
            uint8_t * s_spad = actx->src_spad_base[s] + vtcm_hvx_offset + spad_idx * spad_half;                   \
            const dma_addr_t s_ddr = octx->src[s]->data + ir_prefetch * sizeof(TYPE);                             \
            dma_queue_push(dma_q, dma_make_data(s_spad, s_ddr), cur_bytes, cur_bytes, cur_bytes, 1);              \
        }                                                                                                         \
        if (HAS_ADD) {                                                                                            \
            uint8_t * r_spad = res_spad_base + spad_idx * spad_half;                                              \
            const dma_addr_t r_ddr = octx->src[2 * n_ranks]->data + ir_prefetch * sizeof(TYPE);                   \
            dma_queue_push(dma_q, dma_make_data(r_spad, r_ddr), cur_bytes, cur_bytes, cur_bytes, 1);              \
        }                                                                                                         \
        ir_prefetch += cur_elems;                                                                                 \
        spad_idx ^= 1;                                                                                            \
    }                                                                                                             \
                                                                                                                  \
    int comp_spad_idx = 0;                                                                                        \
    for (uint32_t ir = ir0; ir < ir1; ) {                                                                         \
        uint32_t cur_elems = MIN(block_elems, ir1 - ir);                                                          \
        size_t   cur_bytes = cur_elems * sizeof(TYPE);                                                            \
        for (uint32_t d = 0; d < n_dsts; d++) {                                                                   \
            dma_queue_pop(dma_q);                                                                                 \
        }                                                                                                         \
        for (uint32_t s = 0; s < n_ranks; s++) {                                                                  \
            dma_queue_pop(dma_q);                                                                                 \
        }                                                                                                         \
        if (HAS_ADD) {                                                                                            \
            dma_queue_pop(dma_q);                                                                                 \
        }                                                                                                         \
        uint8_t * d_spad = dst_spad_base + comp_spad_idx * spad_half;                                             \
        const uint8_t * s_ptrs[HTP_ALLREDUCE_MAX_RANKS];                                                          \
        for (uint32_t s = 0; s < n_ranks; s++) {                                                                  \
            s_ptrs[s] = actx->src_spad_base[s] + vtcm_hvx_offset + comp_spad_idx * spad_half;                     \
        }                                                                                                         \
        const uint8_t * r_spad = HAS_ADD ? (res_spad_base + comp_spad_idx * spad_half) : NULL;                    \
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);                                         \
        HVX_ADD_FN(d_spad, s_ptrs, n_ranks, r_spad, cur_elems);                                                   \
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);                                          \
        for (uint32_t d = 0; d < n_dsts; d++) {                                                                   \
            dma_addr_t d_ddr = octx->dsts[d]->data + ir * sizeof(TYPE);                                           \
            dma_queue_push(dma_q, dma_make_data(d_ddr, d_spad), cur_bytes, cur_bytes, cur_bytes, 1);              \
        }                                                                                                         \
        if (ir_prefetch < ir1) {                                                                                  \
            uint32_t next_elems = MIN(block_elems, ir1 - ir_prefetch);                                            \
            size_t   next_bytes = next_elems * sizeof(TYPE);                                                      \
            for (uint32_t s = 0; s < n_ranks; s++) {                                                              \
                uint8_t * s_spad = actx->src_spad_base[s] + vtcm_hvx_offset + comp_spad_idx * spad_half;          \
                const dma_addr_t s_next = octx->src[s]->data + ir_prefetch * sizeof(TYPE);                        \
                dma_queue_push(dma_q, dma_make_data(s_spad, s_next), next_bytes, next_bytes, next_bytes, 1);      \
            }                                                                                                     \
            if (HAS_ADD) {                                                                                        \
                uint8_t * r_spad_next = res_spad_base + comp_spad_idx * spad_half;                                \
                const dma_addr_t r_next = octx->src[2 * n_ranks]->data + ir_prefetch * sizeof(TYPE);              \
                dma_queue_push(dma_q, dma_make_data(r_spad_next, r_next), next_bytes, next_bytes, next_bytes, 1); \
            }                                                                                                     \
            ir_prefetch += next_elems;                                                                            \
        }                                                                                                         \
        comp_spad_idx ^= 1;                                                                                       \
        ir += cur_elems;                                                                                          \
    }                                                                                                             \
    dma_queue_flush(dma_q);                                                                                       \
}

DEFINE_ALLREDUCE_THREAD_DMA_1D(f16,     __fp16, hvx_allreduce_sum_f16, 0)
DEFINE_ALLREDUCE_THREAD_DMA_1D(f32,     float,  hvx_allreduce_sum_f32, 0)
DEFINE_ALLREDUCE_THREAD_DMA_1D(add_f16, __fp16, hvx_allreduce_sum_f16, 1)
DEFINE_ALLREDUCE_THREAD_DMA_1D(add_f32, float,  hvx_allreduce_sum_f32, 1)

#define DEFINE_ALLREDUCE_THREAD_DMA_2D(SUFFIX, TYPE, HVX_ADD_FN, HAS_ADD, IS_ROW_BCAST)                                                           \
static void allreduce_thread_dma_2d_##SUFFIX(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {                          \
    struct htp_allreduce_context * actx = (struct htp_allreduce_context *) data;                                                                  \
    struct htp_ops_context * octx = actx->octx;                                                                                                   \
                                                                                                                                                  \
    const uint32_t n_ranks          = actx->n_ranks;                                                                                              \
    const uint32_t n_dsts           = actx->n_dsts;                                                                                               \
    const uint32_t ne0              = actx->ne0;                                                                                                  \
    const uint32_t block_rows       = actx->block_elems;                                                                                          \
    const uint32_t row_size_aligned = actx->row_size_aligned;                                                                                     \
    const uint32_t row_bytes        = ne0 * sizeof(TYPE);                                                                                         \
                                                                                                                                                  \
    const uint32_t dr  = actx->elems_per_hvx;                                                                                                     \
    const uint32_t r0  = actx->rank_elem_start + dr * ith;                                                                                        \
    const uint32_t r1  = MIN(r0 + dr, actx->rank_elem_start + actx->rank_nelem);                                                                  \
    if (r0 >= r1) return;                                                                                                                         \
                                                                                                                                                  \
    struct htp_thread_trace * tr = th->trace;                                                                                                     \
    dma_queue * dma_q = th->dma_q;                                                                                                                \
                                                                                                                                                  \
    const size_t vtcm_hvx_offset = ith * actx->vtcm_size_per_hvx;                                                                                 \
    uint8_t * dst_spad_base = actx->dst_spad_base + vtcm_hvx_offset;                                                                              \
    uint8_t * res_spad_base = HAS_ADD ? (IS_ROW_BCAST ? actx->res_spad_base : (actx->res_spad_base + vtcm_hvx_offset)) : NULL;                    \
                                                                                                                                                  \
    const size_t spad_half = actx->vtcm_size_per_hvx / 2;                                                                                         \
    uint32_t r_prefetch = r0;                                                                                                                     \
    int spad_idx = 0;                                                                                                                             \
                                                                                                                                                  \
    for (int k = 0; k < 2 && r_prefetch < r1; k++) {                                                                                              \
        uint32_t cur_rows = MIN(block_rows, r1 - r_prefetch);                                                                                     \
        uint8_t * d_spad = dst_spad_base + spad_idx * spad_half;                                                                                  \
        for (uint32_t d = 0; d < n_dsts; d++) {                                                                                                   \
            dma_addr_t d_ddr = octx->dsts[d]->data + r_prefetch * octx->dsts[d]->nb[1];                                                           \
            dma_queue_push(dma_q, dma_make_data(d_ddr, d_spad), octx->dsts[d]->nb[1], row_size_aligned, row_bytes, 0);                            \
        }                                                                                                                                         \
        for (uint32_t s = 0; s < n_ranks; s++) {                                                                                                  \
            uint8_t * s_spad = actx->src_spad_base[s] + vtcm_hvx_offset + spad_idx * spad_half;                                                   \
            const dma_addr_t s_ddr = octx->src[s]->data + r_prefetch * octx->src[s]->nb[1];                                                       \
            dma_queue_push(dma_q, dma_make_data(s_spad, s_ddr), row_size_aligned, octx->src[s]->nb[1], row_bytes, cur_rows);                      \
        }                                                                                                                                         \
        if (HAS_ADD && !IS_ROW_BCAST) {                                                                                                           \
            uint8_t * r_spad = res_spad_base + spad_idx * spad_half;                                                                              \
            const dma_addr_t r_ddr = octx->src[2 * n_ranks]->data + r_prefetch * octx->src[2 * n_ranks]->nb[1];                                   \
            dma_queue_push(dma_q, dma_make_data(r_spad, r_ddr), row_size_aligned, octx->src[2 * n_ranks]->nb[1], row_bytes, cur_rows);            \
        }                                                                                                                                         \
        r_prefetch += cur_rows;                                                                                                                   \
        spad_idx ^= 1;                                                                                                                            \
    }                                                                                                                                             \
                                                                                                                                                  \
    int comp_spad_idx = 0;                                                                                                                        \
    for (uint32_t r = r0; r < r1; ) {                                                                                                             \
        uint32_t cur_rows = MIN(block_rows, r1 - r);                                                                                              \
        for (uint32_t d = 0; d < n_dsts; d++) {                                                                                                   \
            dma_queue_pop(dma_q);                                                                                                                 \
        }                                                                                                                                         \
        for (uint32_t s = 0; s < n_ranks; s++) {                                                                                                  \
            dma_queue_pop(dma_q);                                                                                                                 \
        }                                                                                                                                         \
        if (HAS_ADD && !IS_ROW_BCAST) {                                                                                                           \
            dma_queue_pop(dma_q);                                                                                                                 \
        }                                                                                                                                         \
        uint8_t * d_spad = dst_spad_base + comp_spad_idx * spad_half;                                                                             \
        uint8_t * r_spad = (HAS_ADD && !IS_ROW_BCAST) ? (res_spad_base + comp_spad_idx * spad_half) : NULL;                                       \
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) r);                                                                          \
        for (uint32_t row = 0; row < cur_rows; row++) {                                                                                           \
            uint8_t * d_row = d_spad + row * row_size_aligned;                                                                                    \
            const uint8_t * s_rows[HTP_ALLREDUCE_MAX_RANKS];                                                                                      \
            for (uint32_t s = 0; s < n_ranks; s++) {                                                                                              \
                s_rows[s] = actx->src_spad_base[s] + vtcm_hvx_offset + comp_spad_idx * spad_half + row * row_size_aligned;                        \
            }                                                                                                                                     \
            const uint8_t * res_row = HAS_ADD ? (IS_ROW_BCAST ? res_spad_base : (r_spad + row * row_size_aligned)) : NULL;                        \
            HVX_ADD_FN(d_row, s_rows, n_ranks, res_row, ne0);                                                                                     \
        }                                                                                                                                         \
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) r);                                                                           \
        for (uint32_t d = 0; d < n_dsts; d++) {                                                                                                   \
            dma_addr_t d_ddr = octx->dsts[d]->data + r * octx->dsts[d]->nb[1];                                                                    \
            dma_queue_push(dma_q, dma_make_data(d_ddr, d_spad), octx->dsts[d]->nb[1], row_size_aligned, row_bytes, cur_rows);                     \
        }                                                                                                                                         \
        if (r_prefetch < r1) {                                                                                                                    \
            uint32_t next_rows = MIN(block_rows, r1 - r_prefetch);                                                                                \
            for (uint32_t s = 0; s < n_ranks; s++) {                                                                                              \
                uint8_t * s_spad = actx->src_spad_base[s] + vtcm_hvx_offset + comp_spad_idx * spad_half;                                          \
                const dma_addr_t s_next = octx->src[s]->data + r_prefetch * octx->src[s]->nb[1];                                                  \
                dma_queue_push(dma_q, dma_make_data(s_spad, s_next), row_size_aligned, octx->src[s]->nb[1], row_bytes, next_rows);                \
            }                                                                                                                                     \
            if (HAS_ADD && !IS_ROW_BCAST) {                                                                                                       \
                uint8_t * r_spad_next = res_spad_base + comp_spad_idx * spad_half;                                                                \
                const dma_addr_t r_next = octx->src[2 * n_ranks]->data + r_prefetch * octx->src[2 * n_ranks]->nb[1];                              \
                dma_queue_push(dma_q, dma_make_data(r_spad_next, r_next), row_size_aligned, octx->src[2 * n_ranks]->nb[1], row_bytes, next_rows); \
            }                                                                                                                                     \
            r_prefetch += next_rows;                                                                                                              \
        }                                                                                                                                         \
        comp_spad_idx ^= 1;                                                                                                                       \
        r += cur_rows;                                                                                                                            \
    }                                                                                                                                             \
    dma_queue_flush(dma_q);                                                                                                                       \
}

DEFINE_ALLREDUCE_THREAD_DMA_2D(f16,           __fp16, hvx_allreduce_sum_f16, 0, 0)
DEFINE_ALLREDUCE_THREAD_DMA_2D(f32,           float,  hvx_allreduce_sum_f32, 0, 0)
DEFINE_ALLREDUCE_THREAD_DMA_2D(add_f16,       __fp16, hvx_allreduce_sum_f16, 1, 0)
DEFINE_ALLREDUCE_THREAD_DMA_2D(add_f32,       float,  hvx_allreduce_sum_f32, 1, 0)
DEFINE_ALLREDUCE_THREAD_DMA_2D(add_bcast_f16, __fp16, hvx_allreduce_sum_f16, 1, 1)
DEFINE_ALLREDUCE_THREAD_DMA_2D(add_bcast_f32, float,  hvx_allreduce_sum_f32, 1, 1)

int op_allreduce(struct htp_ops_context * octx) {
    if (octx->ctx->mdev.count > 1 && octx->ctx->mdev.idx > 0) {
        return HTP_STATUS_OK;
    }

    const struct htp_allreduce_kernel_params * kparams = (const struct htp_allreduce_kernel_params *) octx->kernel_params;
    const struct htp_tensor * dst = octx->dst;

    const uint32_t rank    = (uint32_t) kparams->rank;
    const uint32_t n_ranks = (uint32_t) kparams->n_ranks;

    const uint32_t fence_seq_entry = (uint32_t) octx->op_params[0];
    const uint32_t fence_seq_exit  = (uint32_t) octx->op_params[1];

    const struct htp_tensor * my_sync = octx->src[n_ranks + rank];
    atomic_uint * my_fence = (atomic_uint *) (uintptr_t) my_sync->data;

    if (!htp_ops_context_set_n_hvx(octx, (uint32_t) kparams->n_hvx)) {
        htp_fence_write(my_fence, fence_seq_exit, HTP_STATUS_INVAL_PARAMS);
        return HTP_STATUS_INVAL_PARAMS;
    }
    if ((size_t) kparams->vtcm_size > octx->ctx->vtcm_size) {
        htp_fence_write(my_fence, fence_seq_exit, HTP_STATUS_VTCM_TOO_SMALL);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    const bool has_add = (octx->op == HTP_OP_ALLREDUCE_ADD);
    const uint32_t nelem = dst->ne[0] * dst->ne[1] * dst->ne[2] * dst->ne[3];
    const bool sharded_fanout = (kparams->flags & HTP_ALLREDUCE_FLAG_SHARDED_FANOUT) != 0;

    // 1. Entry Barrier: Synchronize all ranks before reading
    struct htp_thread_trace * tr0 = &octx->ctx->trace[0];
    htp_trace_event_start(tr0, HTP_TRACE_EVT_FENCE, (uint16_t) fence_seq_entry);

    htp_fence_write(my_fence, fence_seq_entry, octx->status);

    for (uint32_t j = 0; j < n_ranks; j++) {
        if (j == rank) continue;
        const struct htp_tensor * peer_sync = octx->src[n_ranks + j];
        atomic_uint * peer_fence = (atomic_uint *) (uintptr_t) peer_sync->data;
        uint64_t spins = 0;
        while (1) {
            uint32_t peer_seq;
            uint32_t peer_status;
            htp_fence_read(peer_fence, &peer_seq, &peer_status);
            if ((int32_t)(peer_seq - fence_seq_entry) >= 0) {
                if (peer_status > HTP_STATUS_OK) {
                    FARF(ERROR, "ggml-hex: allreduce entry peer %u failed with status %u\n", j, peer_status);
                    htp_fence_write(my_fence, fence_seq_exit, peer_status);
                    htp_trace_event_stop(tr0, HTP_TRACE_EVT_FENCE, (uint16_t) fence_seq_entry);
                    return peer_status;
                }
                break;
            }
            if (++spins > HTP_FENCE_TIMEOUT) {
                FARF(ERROR, "ggml-hex: allreduce entry fence-wait TIMEOUT : rank %u waiting on %u fence %p seq 0x%x peer-seq 0x%x\n",
                     rank, j, peer_fence, fence_seq_entry, peer_seq);
                htp_fence_write(my_fence, fence_seq_exit, HTP_STATUS_INTERNAL_ERR);
                htp_trace_event_stop(tr0, HTP_TRACE_EVT_FENCE, (uint16_t) fence_seq_entry);
                return HTP_STATUS_INTERNAL_ERR;
            }
            hex_pause();
        }
    }
    asm volatile ("syncht" : : : "memory");

    htp_trace_event_stop(tr0, HTP_TRACE_EVT_FENCE, (uint16_t) fence_seq_entry);

    // 2. Multi-threaded Reduction across assigned rank chunk
    if (nelem > 0) {
        const uint32_t n_hvx                = (uint32_t) kparams->n_hvx;
        const uint32_t block_elems          = (uint32_t) kparams->block_elems;
        const uint32_t elems_per_hvx        = (uint32_t) kparams->elems_per_hvx;
        const uint32_t vtcm_size_per_hvx    = (uint32_t) kparams->vtcm_size_per_hvx;

        struct htp_allreduce_context actx;
        actx.octx                 = octx;
        actx.n_ranks              = n_ranks;
        actx.n_dsts               = (uint32_t) kparams->n_dsts ? (uint32_t) kparams->n_dsts : n_ranks;
        actx.nelem                = nelem;
        actx.ne0                  = (uint32_t) kparams->ne0;
        actx.row_size_aligned     = (uint32_t) kparams->row_size_aligned;
        actx.rank_elem_start      = (uint32_t) kparams->rank_elem_start;
        actx.rank_nelem           = (uint32_t) kparams->rank_nelem;
        actx.elems_per_hvx        = elems_per_hvx;
        actx.block_elems          = block_elems;
        actx.vtcm_size_per_hvx    = vtcm_size_per_hvx;
        actx.is_row_bcast         = (kparams->flags & HTP_ALLREDUCE_FLAG_ROW_BCAST) != 0;

        work_queue_func_t reduce_fun = NULL;
        const bool compressed_q8 = (kparams->flags & HTP_ALLREDUCE_FLAG_COMPRESSED_Q8) != 0;
        switch (kparams->kernel_type) {
            case HTP_ALLREDUCE_KERNEL_DMA_1D:
                if (compressed_q8 && dst->type == HTP_TYPE_F32) {
                    reduce_fun = has_add ? allreduce_thread_dma_1d_q8_add_f32 : allreduce_thread_dma_1d_q8_f32;
                } else if (has_add) {
                    reduce_fun = (dst->type == HTP_TYPE_F16) ? allreduce_thread_dma_1d_add_f16 : allreduce_thread_dma_1d_add_f32;
                } else {
                    reduce_fun = (dst->type == HTP_TYPE_F16) ? allreduce_thread_dma_1d_f16 : allreduce_thread_dma_1d_f32;
                }
                break;
            case HTP_ALLREDUCE_KERNEL_DMA_2D:
                if (has_add) {
                    if (actx.is_row_bcast) {
                        reduce_fun = (dst->type == HTP_TYPE_F16) ? allreduce_thread_dma_2d_add_bcast_f16 : allreduce_thread_dma_2d_add_bcast_f32;
                    } else {
                        reduce_fun = (dst->type == HTP_TYPE_F16) ? allreduce_thread_dma_2d_add_f16 : allreduce_thread_dma_2d_add_f32;
                    }
                } else {
                    reduce_fun = (dst->type == HTP_TYPE_F16) ? allreduce_thread_dma_2d_f16 : allreduce_thread_dma_2d_f32;
                }
                break;
            default:
                FARF(ERROR, "ggml-hex: allreduce unsupported kernel %d : rank %u\n", kparams->kernel_type, rank);
                htp_fence_write(my_fence, fence_seq_exit, HTP_STATUS_NO_SUPPORT);
                return HTP_STATUS_NO_SUPPORT;
        }

        uint8_t * vtcm_ptr = (uint8_t *) octx->ctx->vtcm_base;
        for (uint32_t s = 0; s < n_ranks; s++) {
            actx.src_spad_base[s] = vtcm_ptr;
            vtcm_ptr += n_hvx * vtcm_size_per_hvx;
        }
        actx.dst_spad_base = vtcm_ptr;
        vtcm_ptr += n_hvx * vtcm_size_per_hvx;
        if (has_add) {
            actx.res_spad_base = vtcm_ptr;
            vtcm_ptr += (actx.is_row_bcast ? 1 : n_hvx) * vtcm_size_per_hvx;
        }

        if (has_add && actx.is_row_bcast) {
            const dma_addr_t r_ddr = octx->src[2 * n_ranks]->data;
            const uint32_t row_bytes = actx.ne0 * (dst->type == HTP_TYPE_F16 ? sizeof(__fp16) : sizeof(float));
            dma_queue * dma_q = octx->ctx->dma[0];
            dma_queue_push(dma_q, dma_make_data(actx.res_spad_base, r_ddr), actx.row_size_aligned, 0, row_bytes, 1);
            dma_queue_pop(dma_q);
        }

        work_queue_run(octx->ctx->hvx_queue, reduce_fun, &actx, n_hvx);
    }

    // 4. Exit Barrier: Synchronize all ranks after writing
    htp_trace_event_start(tr0, HTP_TRACE_EVT_FENCE, (uint16_t) fence_seq_exit);

    // drain fan-out DMA writes before exit barrier
    if (sharded_fanout) {
        asm volatile ("syncht" : : : "memory");
    }

    htp_fence_write(my_fence, fence_seq_exit, octx->status);

    for (uint32_t j = 0; j < n_ranks; j++) {
        if (j == rank) continue;
        const struct htp_tensor * peer_sync = octx->src[n_ranks + j];
        atomic_uint * peer_fence = (atomic_uint *) (uintptr_t) peer_sync->data;
        uint64_t spins = 0;
        while (1) {
            uint32_t peer_seq;
            uint32_t peer_status;
            htp_fence_read(peer_fence, &peer_seq, &peer_status);
            if ((int32_t)(peer_seq - fence_seq_exit) >= 0) {
                if (peer_status > HTP_STATUS_OK) {
                    FARF(ERROR, "ggml-hex: allreduce exit peer %u failed with status %u\n", j, peer_status);
                    htp_fence_write(my_fence, fence_seq_exit, peer_status);
                    htp_trace_event_stop(tr0, HTP_TRACE_EVT_FENCE, (uint16_t) fence_seq_exit);
                    return peer_status;
                }
                break;
            }
            if (++spins > HTP_FENCE_TIMEOUT) {
                FARF(ERROR, "ggml-hex: allreduce exit fence-wait TIMEOUT : rank %u waiting on %u fence %p seq 0x%x peer-seq 0x%x\n",
                     rank, j, peer_fence, fence_seq_exit, peer_seq);
                htp_fence_write(my_fence, fence_seq_exit, HTP_STATUS_INTERNAL_ERR);
                htp_trace_event_stop(tr0, HTP_TRACE_EVT_FENCE, (uint16_t) fence_seq_exit);
                return HTP_STATUS_INTERNAL_ERR;
            }
            hex_pause();
        }
    }
    asm volatile ("syncht" : : : "memory");

    htp_trace_event_stop(tr0, HTP_TRACE_EVT_FENCE, (uint16_t) fence_seq_exit);

    return octx->status;
}
