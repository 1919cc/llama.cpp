#include "matmul-hvx.h"
#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "hvx-mm-kernels-tiled.h"
#include "hvx-mm-kernels-float.h"
#include "hvx-mm-kernels-smallk.h"

#define htp_matmul_preamble                                                          \
    struct htp_mm_context * mmctx                      = data;                       \
    struct htp_ops_context * octx                      = mmctx->octx;                \
    dma_queue * __attribute__((unused)) dma_q          = th->dma_q;                  \
    uint32_t __attribute__((unused)) src0_nrows_per_hvx = mmctx->src0_nrows_per_hvx; \
    htp_matmul_tensors_preamble;


typedef void (*hvx_tiled_vec_dot_32xn_fn_t)(const uint32_t n, uint8_t * restrict s,
     const void * restrict vx,
     const uint8_t * restrict vy, size_t vy_stride, uint32_t valid_rows,
     const void * restrict sz, hvx_tiled_store_row_fn_t store_row);

struct htp_mm_context {
    const char * type;
    struct htp_ops_context * octx;
    const struct htp_tensor * act;
    const int32_t * ids_data;

    void (*vec_dot_1x1)(const uint32_t n, void * restrict s0,
         const void * restrict vx0,
         const void * restrict vy0, hvx_flat_store_1x1_fn_t store_1x1);

    void (*vec_dot_2x1)(const uint32_t n, void * restrict s0,
         const void * restrict vx0, const void * restrict vx1,
         const void * restrict vy0, hvx_flat_store_2x1_fn_t store_2x1);

    void (*vec_dot_2x2)(const uint32_t n, void * restrict s0, void * restrict s1,
         const void * restrict vx0, const void * restrict vx1,
         const void * restrict vy0, const void * restrict vy1, hvx_flat_store_2x1_fn_t store_2x1);

    void (*vec_dot_32x1)(const uint32_t n, void * restrict s,
         const void * restrict vx,
         const void * restrict vy, uint32_t valid_rows,
         const void * restrict sz, hvx_tiled_store_row_fn_t store_row);

    void (*vec_dot_32x2)(const uint32_t n, void * restrict s0, void * restrict s1,
         const void * restrict vx,
         const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows,
         const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row);

    void (*vec_dot_32x1_nx[HTP_OP_MAX_OUTPUTS])(const uint32_t n, void * restrict s,
         const void * restrict vx,
         const void * restrict vy, uint32_t valid_rows,
         const void * restrict sz, hvx_tiled_store_row_fn_t store_row);

    void (*vec_dot_32x2_nx[HTP_OP_MAX_OUTPUTS])(const uint32_t n, void * restrict s0, void * restrict s1,
         const void * restrict vx,
         const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows,
         const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row);

    // 3 and 4 act rows per weight pass, rows vy_stride apart, dst rows 128 bytes apart (NULL if the type has none)
    hvx_tiled_vec_dot_32xn_fn_t vec_dot_32x3;
    hvx_tiled_vec_dot_32xn_fn_t vec_dot_32x4;
    hvx_tiled_vec_dot_32xn_fn_t vec_dot_32x3_nx[HTP_OP_MAX_OUTPUTS];
    hvx_tiled_vec_dot_32xn_fn_t vec_dot_32x4_nx[HTP_OP_MAX_OUTPUTS];

    hvx_tiled_store_row_fn_t store_row;
    hvx_flat_store_1x1_fn_t  flat_store_1x1;
    hvx_flat_store_2x1_fn_t  flat_store_2x1;

    // hvx_mm_2d_flat_narrow: transposed src0, ne00 vectors per 32/64 rows, and double-buffered row pairs per thread
    uint8_t * vtcm_narrow_raw;
    uint8_t * vtcm_narrow;
    uint8_t * vtcm_narrow_dst;
    size_t    narrow_dst_stride;
    bool      narrow_is_f16;

    // hvx_mm_2d_flat 4x4 F32-F32 double-buffered 4-row src0 staging (8 * src0_stride per HVX)
    uint8_t * vtcm_flat4_src0;
    size_t    vtcm_flat4_src0_per_hvx;

    // Precomputed values
    uint32_t src0_nrows_per_hvx;
    uint32_t src0_row_start;
    uint32_t src0_row_end;
    uint32_t src0_row_size_padded;
    uint32_t act_nrows;
    uint32_t cur_m_start;
    uint32_t cur_m_rows;

    struct fastdiv_values mm_div_ne12_ne1;
    struct fastdiv_values mm_div_ne1;
    struct fastdiv_values mm_div_r2;
    struct fastdiv_values mm_div_r3;
    struct fastdiv_values mm_div_ne11;

    // Precomputed block-parallel quantization values
    uint32_t          quant_ib_first[HTP_MAX_NHVX];
    uint32_t          quant_ib_last[HTP_MAX_NHVX];
    uint32_t          quant_r[HTP_MAX_NHVX];
    uint32_t          quant_c[HTP_MAX_NHVX];
    uint32_t          n_quant_tasks;
    uint32_t          n_quant_rows_per_hvx;

    // Fields for scattered mapping & HMX support in MUL_MAT_ID
    const uint32_t * matrix_row_counts;
    const struct mmid_row_mapping * matrix_rows;
    uint32_t mapping_stride;

    // Dynamic VTCM pointers allocated sequentially
    uint8_t * vtcm_src0;
    uint8_t * vtcm_act;
    uint8_t * vtcm_bias;
    float   * vtcm_scale;
    uint8_t * vtcm_dst;
    uint8_t * vtcm_act_raw;
    uint8_t * vtcm_gate_raw;

    htp_mm_act_preop_t preop;
    uint8_t * norm_act_buf;
    size_t    norm_act_stride;
    size_t    vtcm_gate_raw_stride;
    uint32_t  n_norm_rows;
    uint32_t  n_norm_rows_per_hvx;

    uint32_t scale_ct_stride;
    uint32_t scale_exp_stride;
    float  * vtcm_scales[HTP_OP_MAX_OUTPUTS];
    uint32_t scales_ct_stride[HTP_OP_MAX_OUTPUTS];
    uint32_t scales_exp_stride[HTP_OP_MAX_OUTPUTS];
    uint8_t  scales_scalar_exp[HTP_OP_MAX_OUTPUTS];

    // Cached strides
    uint32_t vtcm_src0_stride;
    uint32_t vtcm_act_stride;
    uint32_t vtcm_act_raw_stride;

    // Cached per-HVX VTCM sizes
    uint32_t vtcm_src0_size_per_hvx;
    uint32_t vtcm_act_size_per_hvx;
    uint32_t vtcm_dst_size_per_hvx;
};

static inline uint32_t hvx_mm_gcd_u32(uint32_t a, uint32_t b) {
    while (b) {
        uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a ? a : 1u;
}

static inline void hvx_mm_2d_tiled_compute_rows(
        const struct htp_mm_context * mmctx,
        bool is_f16_w,
        uint32_t ne10,
        const uint8_t * w_tile,
        const uint8_t * act_data,
        size_t act_stride,
        uint32_t m_start,
        uint32_t m_cnt,
        uint8_t * dst_buf,
        int valid_rows,
        const float * w_scale_ptr) {
    uint32_t r = 0;
    if (is_f16_w) {
        for (; r + 3 < m_cnt; r += 4) {
            const uint8_t * a0 = act_data + (size_t) (m_start + r + 0) * act_stride;
            const uint8_t * a1 = act_data + (size_t) (m_start + r + 1) * act_stride;
            const uint8_t * a2 = act_data + (size_t) (m_start + r + 2) * act_stride;
            const uint8_t * a3 = act_data + (size_t) (m_start + r + 3) * act_stride;
            tiled_vec_dot_f16_32x4(ne10,
                                   dst_buf + (size_t) (r + 0) * 128, dst_buf + (size_t) (r + 1) * 128,
                                   dst_buf + (size_t) (r + 2) * 128, dst_buf + (size_t) (r + 3) * 128,
                                   w_tile, a0, a1, a2, a3, valid_rows, w_scale_ptr, mmctx->store_row);
        }
    }
    if (mmctx->vec_dot_32x4) {
        for (; r + 3 < m_cnt; r += 4) {
            mmctx->vec_dot_32x4(ne10, dst_buf + (size_t) r * 128, w_tile, act_data + (size_t) (m_start + r) * act_stride,
                                act_stride, valid_rows, w_scale_ptr, mmctx->store_row);
        }
    }
    if (mmctx->vec_dot_32x3 && m_cnt - r == 3) {
        mmctx->vec_dot_32x3(ne10, dst_buf + (size_t) r * 128, w_tile, act_data + (size_t) (m_start + r) * act_stride,
                            act_stride, valid_rows, w_scale_ptr, mmctx->store_row);
        r += 3;
    }
    for (; r + 1 < m_cnt; r += 2) {
        const uint8_t * restrict act_col0 = act_data + (size_t) (m_start + r + 0) * act_stride;
        const uint8_t * restrict act_col1 = act_data + (size_t) (m_start + r + 1) * act_stride;
        mmctx->vec_dot_32x2(ne10, dst_buf + (size_t) (r + 0) * 128, dst_buf + (size_t) (r + 1) * 128,
                            w_tile, act_col0, act_col1, valid_rows, w_scale_ptr, w_scale_ptr, mmctx->store_row);
    }
    for (; r < m_cnt; ++r) {
        const uint8_t * restrict act_col = act_data + (size_t) (m_start + r) * act_stride;
        mmctx->vec_dot_32x1(ne10, dst_buf + (size_t) r * 128, w_tile, act_col, valid_rows, w_scale_ptr, mmctx->store_row);
    }
}

static void hvx_mm_2d_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const uint32_t act_nrows = mmctx->cur_m_rows ? mmctx->cur_m_rows : (ne11 * ne12 * ne13);
    const uint32_t cur_m_start = mmctx->cur_m_start;

    const uint32_t src0_start_row = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);

    struct htp_thread_trace * tr = th->trace;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    (void) n_prefetch;

    const size_t dst_row_size  = nb1;
    const size_t act_stride = mmctx->vtcm_act_stride;
    const uint32_t dst_elem_size  = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const bool is_f16_w = (src0->type == HTP_TYPE_F16);

    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict act_data = mmctx->vtcm_act;

    const dma_addr_t src0_row = src0->data;

    const uint32_t tile_size = kparams->tile_size;
    const uint32_t aligned_tile_size = kparams->aligned_tile_size;

    uint32_t n_k_tiles_w = ne00 / htp_tensor_get_tile_k(src0->type);
    uint32_t tile_row_stride = n_k_tiles_w * tile_size;
    uint32_t tile_row_transfer_size_aligned = n_k_tiles_w * aligned_tile_size;

    // When output tiles < HVX threads (e.g. 4 tiles on 6 HVX), split (ct, m) across all threads.
    const uint32_t ct_global_start = mmctx->src0_row_start / 32;
    const uint32_t ct_global_end   = (mmctx->src0_row_end + 31) / 32;
    const uint32_t n_ct_total      = (ct_global_end > ct_global_start) ? (ct_global_end - ct_global_start) : 0;

    if (n_ct_total > 0 && n_ct_total < nth && act_nrows >= 16) {
        uint32_t m_splits = nth / hvx_mm_gcd_u32(n_ct_total, nth);
        if (m_splits > act_nrows / 4) {
            m_splits = MAX(1u, act_nrows / 4);
        }
        const uint32_t total_tasks = n_ct_total * m_splits;
        const uint32_t t_begin     = (total_tasks * ith) / nth;
        const uint32_t t_end       = (total_tasks * (ith + 1)) / nth;
        if (t_begin >= t_end) {
            return;
        }

        uint8_t * dst_buf[2] = { vtcm_dst_ptr, vtcm_dst_ptr + 2048u };
        for (uint32_t t = t_begin; t < t_end; ) {
            const uint32_t ct = ct_global_start + t / m_splits;
            const uint32_t ms_first = t % m_splits;
            uint32_t t_next = t + 1;
            while (t_next < t_end && (ct_global_start + t_next / m_splits) == ct) {
                t_next++;
            }
            const uint32_t ms_last = (t_next - 1) % m_splits + 1;
            const uint32_t m_begin = (act_nrows * ms_first) / m_splits;
            const uint32_t m_end   = (act_nrows * ms_last)  / m_splits;

            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) ct * tile_row_stride),
                           aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
            const uint8_t * w_tile = (const uint8_t *) dma_queue_pop(dma_q).dst;

            const float * w_scale_ptr = mmctx->vtcm_scale ? (mmctx->vtcm_scale + (size_t) ct * mmctx->scale_ct_stride) : NULL;
            int valid_rows = (int) ne0 - (int) (ct * 32);
            valid_rows = MIN(32, MAX(0, valid_rows));
            const size_t ct_dst_off = (size_t) ct * 32 * dst_elem_size;
            const size_t row_bytes  = (size_t) valid_rows * dst_elem_size;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
            uint32_t dst_slot = 0;
            bool     dst_pending = false;
            for (uint32_t m0 = m_begin; m0 < m_end; m0 += 16) {
                const uint32_t m_cnt = MIN(16u, m_end - m0);
                uint8_t * cur_dst = dst_buf[dst_slot];
                hvx_mm_2d_tiled_compute_rows(mmctx, is_f16_w, ne10, w_tile, act_data, act_stride, m0, m_cnt, cur_dst, valid_rows, w_scale_ptr);
                if (dst_pending) {
                    dma_queue_pop(dma_q);
                }
                const dma_addr_t dst_addr = dst->data + (dma_addr_t) (cur_m_start + m0) * dst_row_size + ct_dst_off;
                dma_queue_push(dma_q, dma_make_data(dst_addr, cur_dst), dst_row_size, 128, row_bytes, m_cnt);
                dst_pending = true;
                dst_slot ^= 1u;
            }
            if (dst_pending) {
                dma_queue_pop(dma_q);
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);
            t = t_next;
        }
        return;
    }

    uint32_t ct_start = src0_start_row / 32;
    uint32_t ct_end   = (src0_end_row + 31) / 32;

    if (src0_start_row >= src0_end_row) {
        return;
    }

    if (act_nrows <= 32) {
        // Double-buffer weight DMA across ct while overlapping async output writeback
        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) ct_start * tile_row_stride),
                       aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
        bool store_pending = false;

        for (uint32_t ct = ct_start; ct < ct_end; ct++) {
            const uint8_t * w_tile = (const uint8_t *) dma_queue_pop(dma_q).dst;
            if (ct + 1 < ct_end) {
                uint8_t * next_slot = vtcm_src0_ptr + (size_t) ((ct + 1 - ct_start) & 1u) * tile_row_transfer_size_aligned;
                dma_queue_push(dma_q, dma_make_data(next_slot, src0_row + (dma_addr_t) (ct + 1) * tile_row_stride),
                               aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
            }
            if (store_pending) {
                dma_queue_pop(dma_q);
            }

            const float * w_scale_ptr = mmctx->vtcm_scale ? (mmctx->vtcm_scale + (size_t) ct * mmctx->scale_ct_stride) : NULL;
            int valid_rows = (int) ne0 - (int) (ct * 32);
            valid_rows = MIN(32, MAX(0, valid_rows));
            const size_t ct_dst_off = (size_t) ct * 32 * dst_elem_size;
            const size_t row_bytes  = (size_t) valid_rows * dst_elem_size;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
            hvx_mm_2d_tiled_compute_rows(mmctx, is_f16_w, ne10, w_tile, act_data, act_stride, 0, act_nrows, vtcm_dst_ptr, valid_rows, w_scale_ptr);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

            const dma_addr_t dst_addr = dst->data + (dma_addr_t) cur_m_start * dst_row_size + ct_dst_off;
            dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr), dst_row_size, 128, row_bytes, act_nrows);
            store_pending = true;
        }
        if (store_pending) {
            dma_queue_pop(dma_q);
        }
        return;
    }

    uint8_t * dst_buf[2] = { vtcm_dst_ptr, vtcm_dst_ptr + 2048u };
    const bool dbl_w = (mmctx->vtcm_src0_size_per_hvx >= 2u * tile_row_transfer_size_aligned);

    dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) ct_start * tile_row_stride),
                   aligned_tile_size, tile_size, tile_size, n_k_tiles_w);

    const uint8_t * w_next = NULL;
    for (uint32_t ct = ct_start; ct < ct_end; ct++) {
        const uint8_t * w_tile = (dbl_w && ct > ct_start) ? w_next : (const uint8_t *) dma_queue_pop(dma_q).dst;
        bool next_w_in_q = false;
        if (dbl_w && ct + 1 < ct_end) {
            uint8_t * next_slot = vtcm_src0_ptr + (size_t) ((ct + 1 - ct_start) & 1u) * tile_row_transfer_size_aligned;
            dma_queue_push(dma_q, dma_make_data(next_slot, src0_row + (dma_addr_t) (ct + 1) * tile_row_stride),
                           aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
            next_w_in_q = true;
        }

        const float * w_scale_ptr = mmctx->vtcm_scale ? (mmctx->vtcm_scale + (size_t) ct * mmctx->scale_ct_stride) : NULL;

        int valid_rows = (int)ne0 - (int)(ct * 32);
        valid_rows = MIN(32, MAX(0, valid_rows));
        const size_t ct_dst_off  = (size_t) ct * 32 * dst_elem_size;
        const size_t row_bytes   = (size_t) valid_rows * dst_elem_size;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
        uint32_t dst_slot = 0;
        bool     dst_pending = false;
        for (uint32_t m0 = 0; m0 < act_nrows; m0 += 16) {
            const uint32_t m_cnt = MIN(16u, act_nrows - m0);
            uint8_t * cur_dst = dst_buf[dst_slot];
            hvx_mm_2d_tiled_compute_rows(mmctx, is_f16_w, ne10, w_tile, act_data, act_stride, m0, m_cnt, cur_dst, valid_rows, w_scale_ptr);
            if (next_w_in_q) {
                w_next = (const uint8_t *) dma_queue_pop(dma_q).dst;
                next_w_in_q = false;
            }
            if (dst_pending) {
                dma_queue_pop(dma_q);
            }
            const dma_addr_t dst_addr = dst->data + (dma_addr_t) (cur_m_start + m0) * dst_row_size + ct_dst_off;
            dma_queue_push(dma_q, dma_make_data(dst_addr, cur_dst), dst_row_size, 128, row_bytes, m_cnt);
            dst_pending = true;
            dst_slot ^= 1u;
        }
        if (dst_pending) {
            dma_queue_pop(dma_q);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

        if (!dbl_w && ct + 1 < ct_end) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) (ct + 1) * tile_row_stride),
                           aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
        }
    }
}

static void hvx_mv_2d_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const uint32_t src0_start_row = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);

    struct htp_thread_trace * tr = th->trace;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);

    const uint32_t dst_elem_size  = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const uint32_t bias_elem_size = (bias && bias->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    uint8_t * vtcm_dst_ptr  = mmctx->vtcm_dst + mmctx->vtcm_dst_size_per_hvx * ith;
    uint8_t * vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * act_data = mmctx->vtcm_act;

    float * tmp = (float *) vtcm_dst_ptr;

    const dma_addr_t src0_row = src0->data;

    const uint8_t * restrict act_col = (const uint8_t *) act_data;

    const uint32_t tile_size = kparams->tile_size;
    const uint32_t aligned_tile_size = kparams->aligned_tile_size;

    uint32_t n_k_tiles_w = ne00 / htp_tensor_get_tile_k(src0->type);
    uint32_t tile_row_stride = n_k_tiles_w * tile_size;
    uint32_t tile_row_transfer_size_aligned = n_k_tiles_w * aligned_tile_size;

    uint32_t ct_start = src0_start_row / 32;
    uint32_t ct_end   = (src0_end_row + 31) / 32;

    uint32_t push_ct = ct_start;
    if (src0_start_row < src0_end_row) {
        if (bias) {
            uint8_t * vtcm_bias_ptr = mmctx->vtcm_bias + (size_t) src0_start_row * bias_elem_size;
            const dma_addr_t bias_addr = bias->data + (size_t) src0_start_row * bias_elem_size;
            int slice_size = (int)MIN(src0_end_row, ne0) - (int)src0_start_row;
            if (slice_size > 0) {
                const size_t slice_bytes = (size_t) slice_size * bias_elem_size;
                dma_queue_push(dma_q, dma_make_data(vtcm_bias_ptr, bias_addr),
                               slice_bytes, slice_bytes, slice_bytes, 1);
                dma_queue_pop(dma_q);
            }
        }
        for (uint32_t d = 0; d < n_prefetch && push_ct < ct_end; d++, push_ct++) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + d * tile_row_transfer_size_aligned,
                           src0_row + push_ct * tile_row_stride), aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
        }
    }

    if (src0_start_row >= src0_end_row) {
        return;
    }

    const hvx_tiled_store_row_fn_t vec_store = mmctx->vtcm_scale ? hvx_tiled_store_row_f32_scale : hvx_tiled_store_row_f32_none;

    for (uint32_t ct = ct_start; ct < ct_end; ct++) {
        const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
        const float * w_scale_ptr = mmctx->vtcm_scale ? (mmctx->vtcm_scale + (size_t) ct * mmctx->scale_ct_stride) : NULL;

        float * dst_ptr = &tmp[ct * 32 - src0_start_row];
        int valid_rows = (int)ne0 - (int)(ct * 32);
        valid_rows = MIN(32, MAX(0, valid_rows));

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
        mmctx->vec_dot_32x1(ne10, dst_ptr, w_tile, act_col, valid_rows, w_scale_ptr, vec_store);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

        if (push_ct < ct_end) {
            dma_queue_push(dma_q, dma_make_data(w_tile, src0_row + push_ct * tile_row_stride),
                           aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
            push_ct++;
        }
    }

    const uint32_t end_row = (uint32_t) MIN(src0_end_row, ne0);
    if (end_row > src0_start_row) {
        const uint32_t copy_cnt = end_row - src0_start_row;
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct_end);
        const hvx_tiled_store_row_fn_t store_row = mmctx->store_row;
        const uint8_t * bias_in = bias ? (mmctx->vtcm_bias + (size_t) src0_start_row * bias_elem_size) : NULL;
        if (bias_in) {
            for (uint32_t c = 0; c < copy_cnt; c += 32) {
                const uint32_t valid_c = MIN(32u, copy_cnt - c);
                HVX_Vector v_sum = *(const HVX_UVector *) (tmp + c);
                store_row(vtcm_dst_ptr + (size_t) c * dst_elem_size, valid_c, v_sum, bias_in + (size_t) c * bias_elem_size);
            }
        } else if (dst_elem_size != sizeof(float)) {
            for (uint32_t c = 0; c < copy_cnt; c += 32) {
                const uint32_t valid_c = MIN(32u, copy_cnt - c);
                HVX_Vector v_sum = *(const HVX_UVector *) (tmp + c);
                store_row(vtcm_dst_ptr + (size_t) c * dst_elem_size, valid_c, v_sum, NULL);
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct_end);
        dma_sync_write(dma_q, dst->data + (size_t) src0_start_row * dst_elem_size,
                       vtcm_dst_ptr, (size_t) copy_cnt * dst_elem_size);
    }
}

static void hvx_mm_nx_2d_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_mm_context * mmctx = data;
    struct htp_ops_context * octx = mmctx->octx;
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_weights = kparams->n_weights;

    const struct htp_tensor * restrict act = octx->src[n_weights]; /* x */
    const uint32_t ne10 = act->ne[0];
    const uint32_t act_nrows = act->ne[1] * act->ne[2] * act->ne[3];
    const size_t act_stride = mmctx->vtcm_act_stride;

    uint8_t * restrict vtcm_weight_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict vtcm_dst_ptr    = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    uint8_t * restrict act_data        = mmctx->vtcm_act;

    struct htp_thread_trace * tr = th->trace;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    dma_queue * dma_q = th->dma_q;
    bool prev_store_pending = false;

    for (uint32_t widx = 0; widx < n_weights; widx++) {
        const struct htp_tensor * restrict src_w = octx->src[widx];
        const struct htp_tensor * restrict dst   = octx->dsts[widx];
        if (!src_w || !dst) continue;

        const uint32_t tile_size = htp_tensor_get_tile_size(src_w->type);
        const uint32_t ne00 = src_w->ne[0];
        const uint32_t ne01 = src_w->ne[1];
        const uint32_t aligned_tile_size = htp_mm_hvx_aligned_tile_size(src_w->type, ne00);
        const size_t dst_row_size = dst->nb[1];
        const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
        const float * w_scale_base = mmctx->vtcm_scales[widx];
        const uint32_t w_scale_ct_stride = mmctx->scales_ct_stride[widx];
        const hvx_tiled_store_row_fn_t store_row = w_scale_base
            ? resolve_hvx_tiled_store_row_scaled_fn(dst_elem_size, false)
            : resolve_hvx_tiled_store_row_fn(dst_elem_size, false, sizeof(float));
        const dma_addr_t src_w_row = src_w->data;

        const uint32_t n_k_tiles_w = ne00 / htp_tensor_get_tile_k(src_w->type);
        const uint32_t tile_row_stride = n_k_tiles_w * tile_size;
        const uint32_t tile_row_transfer_size_aligned = n_k_tiles_w * aligned_tile_size;

        uint32_t src0_start_row = 0;
        uint32_t src0_end_row   = ne01;
        if (octx->ctx->mdev.count > 1) {
            const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(ne01, 32,
                                                         octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
            src0_start_row = range.start;
            src0_end_row   = range.start + range.count;
        }

        const uint32_t nrows = src0_end_row - src0_start_row;
        uint32_t src0_nrows_per_hvx = fastdiv(nrows + nth - 1, &octx->n_hvx_div);
        src0_nrows_per_hvx = hex_round_up(src0_nrows_per_hvx, 32);

        const uint32_t start_row = src0_start_row + src0_nrows_per_hvx * ith;
        const uint32_t end_row   = MIN(start_row + src0_nrows_per_hvx, src0_end_row);
        if (start_row >= end_row) continue;

        uint32_t ct_start = start_row / 32;
        uint32_t ct_end   = (end_row + 31) / 32;

        if (act_nrows == 1) {
            uint32_t push_ct = ct_start;
            for (uint32_t d = 0; d < n_prefetch && push_ct < ct_end; d++, push_ct++) {
                dma_queue_push(dma_q, dma_make_data(vtcm_weight_ptr + d * tile_row_transfer_size_aligned,
                                src_w_row + (dma_addr_t) push_ct * tile_row_stride), aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
            }
            if (prev_store_pending) {
                dma_queue_pop(dma_q);
                prev_store_pending = false;
            }

            for (uint32_t ct = ct_start; ct < ct_end; ct++) {
                const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
                const float * w_scale_ptr = w_scale_base ? (w_scale_base + (size_t) ct * w_scale_ct_stride) : NULL;
                int valid_rows = (int)dst->ne[0] - (int)(ct * 32);
                valid_rows = MIN(32, MAX(0, valid_rows));

                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
                void * dst_ptr = vtcm_dst_ptr + (size_t) (ct - ct_start) * 32 * dst_elem_size;
                mmctx->vec_dot_32x1_nx[widx](ne10, dst_ptr, w_tile, act_data, valid_rows, w_scale_ptr, store_row);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

                if (push_ct < ct_end) {
                    dma_queue_push(dma_q, dma_make_data(w_tile, src_w_row + (dma_addr_t) push_ct * tile_row_stride),
                                    aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
                    push_ct++;
                }
            }
            const size_t copy_bytes = (size_t) (MIN(end_row, dst->ne[0]) - start_row) * dst_elem_size;
            if (copy_bytes > 0) {
                dma_queue_push(dma_q, dma_make_data(dst->data + (size_t) start_row * dst_elem_size, vtcm_dst_ptr),
                               copy_bytes, copy_bytes, copy_bytes, 1);
                prev_store_pending = true;
            }
        } else if (act_nrows <= 32) {
            dma_queue_push(dma_q, dma_make_data(vtcm_weight_ptr, src_w_row + (dma_addr_t) ct_start * tile_row_stride),
                           aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
            if (prev_store_pending) {
                dma_queue_pop(dma_q);
                prev_store_pending = false;
            }
            bool store_pending = false;

            for (uint32_t ct = ct_start; ct < ct_end; ct++) {
                const uint8_t * w_tile = (const uint8_t *) dma_queue_pop(dma_q).dst;
                if (ct + 1 < ct_end) {
                    uint8_t * next_slot = vtcm_weight_ptr + (size_t) ((ct + 1 - ct_start) & 1u) * tile_row_transfer_size_aligned;
                    dma_queue_push(dma_q, dma_make_data(next_slot, src_w_row + (dma_addr_t) (ct + 1) * tile_row_stride),
                                   aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
                }
                if (store_pending) {
                    dma_queue_pop(dma_q);
                }

                const float * w_scale_ptr = w_scale_base ? (w_scale_base + (size_t) ct * w_scale_ct_stride) : NULL;
                int valid_rows = (int) dst->ne[0] - (int) (ct * 32);
                valid_rows = MIN(32, MAX(0, valid_rows));
                const size_t ct_dst_off = (size_t) ct * 32 * dst_elem_size;
                const size_t row_bytes  = (size_t) valid_rows * dst_elem_size;

                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
                uint32_t r = 0;
                if (mmctx->vec_dot_32x4_nx[widx]) {
                    for (; r + 3 < act_nrows; r += 4) {
                        mmctx->vec_dot_32x4_nx[widx](ne10, vtcm_dst_ptr + (size_t) r * 128, w_tile, act_data + (size_t) r * act_stride,
                                                     act_stride, valid_rows, w_scale_ptr, store_row);
                    }
                }
                if (mmctx->vec_dot_32x3_nx[widx] && act_nrows - r == 3) {
                    mmctx->vec_dot_32x3_nx[widx](ne10, vtcm_dst_ptr + (size_t) r * 128, w_tile, act_data + (size_t) r * act_stride,
                                                 act_stride, valid_rows, w_scale_ptr, store_row);
                    r += 3;
                }
                for (; r + 1 < act_nrows; r += 2) {
                    const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (r + 0) * act_stride);
                    const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (r + 1) * act_stride);
                    void * dst_ptr0 = vtcm_dst_ptr + (size_t) (r + 0) * 128;
                    void * dst_ptr1 = vtcm_dst_ptr + (size_t) (r + 1) * 128;
                    mmctx->vec_dot_32x2_nx[widx](ne10, dst_ptr0, dst_ptr1, w_tile, act_col0, act_col1, valid_rows, w_scale_ptr, w_scale_ptr, store_row);
                }
                for (; r < act_nrows; ++r) {
                    const uint8_t * restrict act_col = (const uint8_t *) (act_data + r * act_stride);
                    void * dst_ptr = vtcm_dst_ptr + (size_t) r * 128;
                    mmctx->vec_dot_32x1_nx[widx](ne10, dst_ptr, w_tile, act_col, valid_rows, w_scale_ptr, store_row);
                }
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

                const dma_addr_t dst_addr = dst->data + ct_dst_off;
                dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr), dst_row_size, 128, row_bytes, act_nrows);
                store_pending = true;
            }
            prev_store_pending = store_pending;
        } else {
            dma_queue_push(dma_q, dma_make_data(vtcm_weight_ptr, src_w_row + (dma_addr_t) ct_start * tile_row_stride),
                           aligned_tile_size, tile_size, tile_size, n_k_tiles_w);

            for (uint32_t ct = ct_start; ct < ct_end; ct++) {
                const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
                const float * w_scale_ptr = w_scale_base ? (w_scale_base + (size_t) ct * w_scale_ct_stride) : NULL;
                int valid_rows = (int)dst->ne[0] - (int)(ct * 32);
                valid_rows = MIN(32, MAX(0, valid_rows));
                const size_t ct_dst_off = (size_t) ct * 32 * dst_elem_size;
                const size_t row_bytes  = (size_t) valid_rows * dst_elem_size;

                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
                for (uint32_t m0 = 0; m0 < act_nrows; m0 += 32) {
                    const uint32_t m_cnt = MIN(32u, act_nrows - m0);
                    uint32_t r = 0;
                    if (mmctx->vec_dot_32x4_nx[widx]) {
                        for (; r + 3 < m_cnt; r += 4) {
                            mmctx->vec_dot_32x4_nx[widx](ne10, vtcm_dst_ptr + (size_t) r * 128, w_tile,
                                                         act_data + (size_t) (m0 + r) * act_stride, act_stride,
                                                         valid_rows, w_scale_ptr, store_row);
                        }
                    }
                    if (mmctx->vec_dot_32x3_nx[widx] && m_cnt - r == 3) {
                        mmctx->vec_dot_32x3_nx[widx](ne10, vtcm_dst_ptr + (size_t) r * 128, w_tile,
                                                     act_data + (size_t) (m0 + r) * act_stride, act_stride,
                                                     valid_rows, w_scale_ptr, store_row);
                        r += 3;
                    }
                    for (; r + 1 < m_cnt; r += 2) {
                        const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (m0 + r + 0) * act_stride);
                        const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (m0 + r + 1) * act_stride);
                        void * dst_ptr0 = vtcm_dst_ptr + (size_t) (r + 0) * 128;
                        void * dst_ptr1 = vtcm_dst_ptr + (size_t) (r + 1) * 128;
                        mmctx->vec_dot_32x2_nx[widx](ne10, dst_ptr0, dst_ptr1, w_tile, act_col0, act_col1, valid_rows, w_scale_ptr, w_scale_ptr, store_row);
                    }
                    for (; r < m_cnt; ++r) {
                        const uint8_t * restrict act_col = (const uint8_t *) (act_data + (m0 + r) * act_stride);
                        void * dst_ptr = vtcm_dst_ptr + (size_t) r * 128;
                        mmctx->vec_dot_32x1_nx[widx](ne10, dst_ptr, w_tile, act_col, valid_rows, w_scale_ptr, store_row);
                    }
                    const dma_addr_t dst_addr = dst->data + (dma_addr_t) m0 * dst_row_size + ct_dst_off;
                    dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr), dst_row_size, 128, row_bytes, m_cnt);
                    dma_queue_pop(dma_q);
                }
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

                if (ct + 1 < ct_end) {
                    dma_queue_push(dma_q, dma_make_data(vtcm_weight_ptr, src_w_row + (dma_addr_t) (ct + 1) * tile_row_stride),
                                   aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
                }
            }
        }
    }
    if (prev_store_pending) {
        dma_queue_pop(dma_q);
    }
}

static void hvx_mm_transfer_act(
    struct htp_ops_context * octx,
    const struct htp_mm_kernel_params * kparams,
    const struct htp_tensor * act,
    uint8_t * dst_base,
    size_t dst_row_size,
    uint32_t m_start,
    uint32_t m_rows
) {
    if (m_rows == 0) {
        return;
    }

    dma_queue * dma_q = octx->ctx->dma[0];
    const uint32_t ne0 = act->ne[0];
    const size_t elem_size = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const size_t row_bytes = ne0 * elem_size;
    const size_t act_nb1 = act->nb[1];
    const dma_addr_t act_base = act->data;

    const bool is_contiguous = (act->nb[2] == act->ne[1] * act_nb1) &&
                               (act->nb[3] == act->ne[2] * act->nb[2]);

    if (is_contiguous) {
        const dma_addr_t src_addr = act_base + m_start * act_nb1;
        dma_queue_push(dma_q, dma_make_data(dst_base, src_addr),
                       dst_row_size, act_nb1, row_bytes, m_rows);
        dma_queue_pop(dma_q);
    } else {
        const uint32_t ne12_ne1 = act->ne[2] * act->ne[1];
        for (uint32_t ir = 0; ir < m_rows; ++ir) {
            const uint32_t ir1 = m_start + ir;
            const uint32_t i13 = fastdiv(ir1, &kparams->div_ne12_ne1);
            const uint32_t rem = ir1 - i13 * ne12_ne1;
            const uint32_t i12 = fastdiv(rem, &kparams->div_ne1);
            const uint32_t i11 = rem - i12 * act->ne[1];
            const dma_addr_t row_src = act_base + (i11 * act->nb[1] +
                                                   i12 * act->nb[2] +
                                                   i13 * act->nb[3]);
            uint8_t * row_dst = dst_base + ir * dst_row_size;
            dma_queue_push(dma_q, dma_make_data(row_dst, row_src),
                           dst_row_size, act_nb1, row_bytes, 1);
            dma_queue_pop(dma_q);
        }
    }

    if (dst_row_size > row_bytes) {
        struct htp_thread_trace * tr = &octx->ctx->trace[0];
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) m_start);
        const uint32_t pad_elems = (dst_row_size - row_bytes) / elem_size;
        if (elem_size == sizeof(float)) {
            for (uint32_t ir = 0; ir < m_rows; ++ir) {
                hvx_splat_f32_u(dst_base + ir * dst_row_size + row_bytes, 0.0f, pad_elems);
            }
        } else {
            for (uint32_t ir = 0; ir < m_rows; ++ir) {
                hvx_splat_f16_u(dst_base + ir * dst_row_size + row_bytes, (_Float16) 0.0f, pad_elems);
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) m_start);
    }
}

static void hvx_mm_norm_rows(
    struct htp_mm_context * mmctx,
    uint8_t * act_buf,
    size_t act_row_bytes,
    uint8_t * gate_buf,
    size_t gate_row_bytes,
    uint32_t valid_rows,
    struct htp_thread_trace * tr,
    uint16_t trace_info
) {
    uint8_t *    bufs[2]    = { act_buf, gate_buf };
    const size_t strides[2] = { act_row_bytes, gate_row_bytes };
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, trace_info);
    mmctx->preop.pre_fn(&mmctx->preop, bufs, strides, valid_rows, mmctx->act->ne[0]);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, trace_info);
}

static void hvx_mm_norm_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    const uint32_t nrows = mmctx->n_norm_rows;
    const uint32_t nrows_per_hvx = mmctx->n_norm_rows_per_hvx;
    const uint32_t ir_first = nrows_per_hvx * ith;
    if (ir_first >= nrows) {
        return;
    }
    const uint32_t ir_last = MIN(ir_first + nrows_per_hvx, nrows);
    uint8_t * act_buf  = mmctx->norm_act_buf + (size_t) ir_first * mmctx->norm_act_stride;
    uint8_t * gate_buf = mmctx->vtcm_gate_raw
        ? (mmctx->vtcm_gate_raw + (size_t) ir_first * mmctx->vtcm_gate_raw_stride) : NULL;
    hvx_mm_norm_rows(mmctx, act_buf, mmctx->norm_act_stride, gate_buf, mmctx->vtcm_gate_raw_stride,
                     ir_last - ir_first, th->trace, (uint16_t) ir_first);
}

static void hvx_mm_prep_norm(
    struct htp_ops_context * octx,
    const struct htp_mm_kernel_params * kparams,
    struct htp_mm_context * mmctx,
    uint8_t * act_buf,
    size_t act_row_bytes,
    uint32_t m_start,
    uint32_t cur_m_rows
) {
    if (!mmctx->preop.pre_fn || cur_m_rows == 0) {
        return;
    }
    if (mmctx->preop.norm_gate) {
        hvx_mm_transfer_act(octx, kparams, mmctx->preop.norm_gate, mmctx->vtcm_gate_raw,
                            mmctx->vtcm_gate_raw_stride, m_start, cur_m_rows);
    }
    if (cur_m_rows == 1) {
        hvx_mm_norm_rows(mmctx, act_buf, act_row_bytes, mmctx->vtcm_gate_raw,
                         mmctx->vtcm_gate_raw_stride, 1u, &octx->ctx->trace[0], (uint16_t) m_start);
        return;
    }
    const uint32_t n_tasks = MIN(cur_m_rows, octx->n_hvx);
    mmctx->norm_act_buf        = act_buf;
    mmctx->norm_act_stride     = act_row_bytes;
    mmctx->n_norm_rows         = cur_m_rows;
    mmctx->n_norm_rows_per_hvx = (cur_m_rows <= octx->n_hvx)
        ? 1u : fastdiv(cur_m_rows + octx->n_hvx - 1u, &octx->n_hvx_div);
    work_queue_run(octx->ctx->hvx_queue, hvx_mm_norm_worker, mmctx, n_tasks);
}

#define QUANTIZE_IMPL(name, log_name, kernel_fn, dst_row_size_expr)                                        \
static void name(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {               \
    (void) nth;                                                                                            \
    struct htp_mm_context * mmctx = data;                                                                  \
    const struct htp_tensor * src = mmctx->act;                                                            \
    const uint32_t ne0 = src->ne[0];                                                                       \
    const uint32_t nrows = mmctx->cur_m_rows ? mmctx->cur_m_rows : mmctx->act_nrows;                       \
    const uint32_t nrows_per_hvx = mmctx->n_quant_rows_per_hvx;                                            \
                                                                                                           \
    const uint32_t ir_first = nrows_per_hvx * ith;                                                         \
    if (ir_first >= nrows) {                                                                               \
        return;                                                                                            \
    }                                                                                                      \
                                                                                                           \
    struct htp_thread_trace * tr = th->trace;                                                              \
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, ir_first);                                        \
                                                                                                           \
    uint8_t * restrict dst = mmctx->vtcm_act;                                                              \
    const uint32_t ir_last = MIN(ir_first + nrows_per_hvx, nrows);                                         \
    const size_t raw_row_size = mmctx->vtcm_act_raw_stride;                                                \
    const size_t dst_row_size = (dst_row_size_expr);                                                       \
                                                                                                           \
    const uint8_t * restrict src_data = (const uint8_t *) mmctx->vtcm_act_raw + (raw_row_size * ir_first); \
    uint8_t * restrict dst_data = (uint8_t *) dst + (dst_row_size * ir_first);                             \
    kernel_fn(src_data, dst_data, NULL, ne0, ir_last - ir_first, raw_row_size, dst_row_size);              \
                                                                                                           \
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, ir_first);                                         \
}

QUANTIZE_IMPL(quantize_f32_q8_0_tiled,     "quantize-f32-q8_0_tiled",     quantize_f32_q8_0_tiled_kernel,     htp_mm_q8_0_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f32_q8_1_tiled,     "quantize-f32-q8_1_tiled",     quantize_f32_q8_1_tiled_kernel,     htp_mm_q8_1_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f32_q8_1_s16_tiled, "quantize-f32-q8_1_s16_tiled", quantize_f32_q8_1_s16_tiled_kernel, htp_mm_q8_1_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f16_q8_0_tiled,     "quantize-f16-q8_0_tiled",     quantize_f16_q8_0_tiled_kernel,     htp_mm_q8_0_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f16_q8_1_tiled,     "quantize-f16-q8_1_tiled",     quantize_f16_q8_1_tiled_kernel,     htp_mm_q8_1_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f16_q8_1_s16_tiled, "quantize-f16-q8_1_s16_tiled", quantize_f16_q8_1_s16_tiled_kernel, htp_mm_q8_1_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f32_f16_tiled,      "quantize-f32-f16_tiled",      quantize_f32_f16_tiled_kernel,      htp_mm_f16_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f16_f16_tiled,      "quantize-f16-f16_tiled",      quantize_f16_f16_tiled_kernel,      htp_mm_f16_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f16_f32,            "quantize-f16-f32",            quantize_f16_f32_kernel,            mmctx->vtcm_act_stride)
QUANTIZE_IMPL(quantize_f32_f16,            "quantize-f32-f16",            quantize_f32_f16_kernel,            mmctx->vtcm_act_stride)
QUANTIZE_IMPL(quantize_f16_f16,            "quantize-f16-f16",            quantize_f16_f16_kernel,            mmctx->vtcm_act_stride)

static void quantize_f32_q8_0_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f32_q8_0_tiled_block_kernel(
        (const float *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_q8_0_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f32_q8_1_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f32_q8_1_tiled_block_kernel(
        (const float *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_q8_1_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f32_q8_1_s16_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f32_q8_1_s16_tiled_block_kernel(
        (const float *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_q8_1_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f32_f16_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f32_f16_tiled_block_kernel(
        (const float *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_f16_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f16_f16_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f16_f16_tiled_block_kernel(
        (const __fp16 *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_f16_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f16_q8_0_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f16_q8_0_tiled_block_kernel(
        (const __fp16 *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_q8_0_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f16_q8_1_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f16_q8_1_tiled_block_kernel(
        (const __fp16 *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_q8_1_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f16_q8_1_s16_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f16_q8_1_s16_tiled_block_kernel(
        (const __fp16 *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_q8_1_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static inline work_queue_func_t htp_mm_act_quant_row_func(int weight_type, int act_type) {
    const bool act_f16 = (act_type == HTP_TYPE_F16);
    switch (htp_mm_get_hvx_act_format(weight_type)) {
        case HTP_MM_HVX_ACT_F16:      return act_f16 ? quantize_f16_f16_tiled      : quantize_f32_f16_tiled;
        case HTP_MM_HVX_ACT_Q8_1_S16: return act_f16 ? quantize_f16_q8_1_s16_tiled : quantize_f32_q8_1_s16_tiled;
        case HTP_MM_HVX_ACT_Q8_1:     return act_f16 ? quantize_f16_q8_1_tiled     : quantize_f32_q8_1_tiled;
        case HTP_MM_HVX_ACT_Q8_0:     return act_f16 ? quantize_f16_q8_0_tiled     : quantize_f32_q8_0_tiled;
    }
    return act_f16 ? quantize_f16_q8_0_tiled : quantize_f32_q8_0_tiled;
}

static inline work_queue_func_t htp_mm_act_quant_block_func(int weight_type, int act_type) {
    const bool act_f16 = (act_type == HTP_TYPE_F16);
    switch (htp_mm_get_hvx_act_format(weight_type)) {
        case HTP_MM_HVX_ACT_F16:      return act_f16 ? quantize_f16_f16_tiled_block      : quantize_f32_f16_tiled_block;
        case HTP_MM_HVX_ACT_Q8_1_S16: return act_f16 ? quantize_f16_q8_1_s16_tiled_block : quantize_f32_q8_1_s16_tiled_block;
        case HTP_MM_HVX_ACT_Q8_1:     return act_f16 ? quantize_f16_q8_1_tiled_block     : quantize_f32_q8_1_tiled_block;
        case HTP_MM_HVX_ACT_Q8_0:     return act_f16 ? quantize_f16_q8_0_tiled_block     : quantize_f32_q8_0_tiled_block;
    }
    return act_f16 ? quantize_f16_q8_0_tiled_block : quantize_f32_q8_0_tiled_block;
}

static void hvx_mm_4d_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const uint32_t cur_m_rows = mmctx->cur_m_rows ? mmctx->cur_m_rows : (ne11 * ne12 * ne13);
    const uint32_t cur_m_start = mmctx->cur_m_start;

    const uint32_t src0_start_row = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);

    struct htp_thread_trace * tr = th->trace;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    (void) n_prefetch;

    const size_t dst_row_size = nb1;
    const size_t act_stride = mmctx->vtcm_act_stride;
    const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict act_data = mmctx->vtcm_act;

    const uint32_t tile_size = kparams->tile_size;
    const uint32_t aligned_tile_size = kparams->aligned_tile_size;

    const uint32_t n_k_tiles_w = ne00 / htp_tensor_get_tile_k(src0->type);
    const uint32_t tile_row_stride = n_k_tiles_w * tile_size;
    const uint32_t src0_slice_stride = ((ne01 + 31) / 32) * tile_row_stride;

    const uint32_t ct_start = src0_start_row / 32;
    const uint32_t ct_end   = (src0_end_row + 31) / 32;

    if (src0_start_row >= src0_end_row || cur_m_rows == 0) {
        return;
    }

    const uint32_t total_batches = ne12 * ne13;
    const uint32_t b_start = fastdiv(cur_m_start, &kparams->div_ne1);
    uint32_t b_end = fastdiv(cur_m_start + cur_m_rows + ne11 - 1, &kparams->div_ne1);
    b_end = MIN(b_end, total_batches);

    uint32_t b_grp_start = b_start;
    while (b_grp_start < b_end) {
        const uint32_t b3 = fastdiv(b_grp_start, &kparams->div_ne12);
        const uint32_t b2 = b_grp_start - b3 * ne12;
        const uint32_t i02 = fastdiv(b2, &kparams->div_r2);
        const uint32_t i03 = fastdiv(b3, &kparams->div_r3);

        uint32_t b_grp_end = b_grp_start + 1;
        while (b_grp_end < b_end) {
            const uint32_t cur_b3 = fastdiv(b_grp_end, &kparams->div_ne12);
            const uint32_t cur_b2 = b_grp_end - cur_b3 * ne12;
            const uint32_t cur_i02 = fastdiv(cur_b2, &kparams->div_r2);
            const uint32_t cur_i03 = fastdiv(cur_b3, &kparams->div_r3);
            if (cur_i02 != i02 || cur_i03 != i03) {
                break;
            }
            b_grp_end++;
        }

        const uint32_t slice_idx = i03 * ne02 + i02;
        const dma_addr_t src0_slice = src0->data + (dma_addr_t) slice_idx * src0_slice_stride;

        uint8_t * restrict vtcm_dst_ptr = mmctx->vtcm_dst + mmctx->vtcm_dst_size_per_hvx * ith;

        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_slice + (dma_addr_t) ct_start * tile_row_stride),
                       aligned_tile_size, tile_size, tile_size, n_k_tiles_w);

        for (uint32_t ct = ct_start; ct < ct_end; ct++) {
            const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
            const float * w_scale_ptr = mmctx->vtcm_scale ? (mmctx->vtcm_scale + (size_t) ct * mmctx->scale_ct_stride) : NULL;

            int valid_rows = (int)ne0 - (int)(ct * 32);
            valid_rows = MIN(32, MAX(0, valid_rows));
            const size_t ct_dst_off = (size_t) ct * 32 * dst_elem_size;
            const size_t row_bytes  = (size_t) valid_rows * dst_elem_size;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
            for (uint32_t b = b_grp_start; b < b_grp_end; b++) {
                const uint32_t b_m_start = b * ne11;
                const uint32_t m_first = MAX(cur_m_start, b_m_start);
                const uint32_t m_last  = MIN(cur_m_start + cur_m_rows, b_m_start + ne11);
                if (m_first >= m_last) continue;

                const uint32_t cur_b3 = fastdiv(b, &kparams->div_ne12);
                const uint32_t cur_b2 = b - cur_b3 * ne12;
                const dma_addr_t dst_batch_base = dst->data + (dma_addr_t) cur_b2 * nb2 + (dma_addr_t) cur_b3 * nb3;

                const uint32_t chunk_m_offset = m_first - cur_m_start;
                const uint32_t dst_m_offset   = m_first - b_m_start;
                const uint32_t batch_nrows    = m_last - m_first;

                for (uint32_t m0 = 0; m0 < batch_nrows; m0 += 32) {
                    const uint32_t m_cnt = MIN(32u, batch_nrows - m0);
                    uint32_t r = 0;
                    for (; r + 1 < m_cnt; r += 2) {
                        const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (chunk_m_offset + m0 + r + 0) * act_stride);
                        const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (chunk_m_offset + m0 + r + 1) * act_stride);
                        void * dst_ptr0 = vtcm_dst_ptr + (size_t) (r + 0) * 128;
                        void * dst_ptr1 = vtcm_dst_ptr + (size_t) (r + 1) * 128;
                        mmctx->vec_dot_32x2(ne10, dst_ptr0, dst_ptr1, w_tile, act_col0, act_col1, valid_rows, w_scale_ptr, w_scale_ptr, mmctx->store_row);
                    }
                    for (; r < m_cnt; ++r) {
                        const uint8_t * restrict act_col = (const uint8_t *) (act_data + (chunk_m_offset + m0 + r) * act_stride);
                        void * dst_ptr = vtcm_dst_ptr + (size_t) r * 128;
                        mmctx->vec_dot_32x1(ne10, dst_ptr, w_tile, act_col, valid_rows, w_scale_ptr, mmctx->store_row);
                    }
                    const dma_addr_t dst_addr = dst_batch_base + (dma_addr_t) (dst_m_offset + m0) * dst_row_size + ct_dst_off;
                    dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr), dst_row_size, 128, row_bytes, m_cnt);
                    dma_queue_pop(dma_q);
                }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

            if (ct + 1 < ct_end) {
                dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_slice + (dma_addr_t) (ct + 1) * tile_row_stride),
                               aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
            }
        }
        b_grp_start = b_grp_end;
    }
}

static void hvx_mm_2d_flat(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    (void) n_prefetch;

    const uint32_t act_nrows = mmctx->cur_m_rows ? mmctx->cur_m_rows : mmctx->act_nrows;
    const uint32_t cur_m_start = mmctx->cur_m_start;

    const uint32_t src0_start_row  = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row    = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);
    const uint32_t src0_end_row_x2 = src0_start_row + ((src0_end_row - src0_start_row) & ~1U);

    struct htp_thread_trace * tr = th->trace;

    const size_t dst_row_size  = nb1;
    const size_t src0_row_size = nb01;
    const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    const size_t src0_stride = mmctx->vtcm_src0_stride;
    const size_t act_stride = mmctx->vtcm_act_stride;

    // Per-HVX VTCMs for all tensors
    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict act_data      = mmctx->vtcm_act;

    const dma_addr_t src0_row = src0->data;


    if (src0_start_row >= src0_end_row) {
        return;
    }

    // Double-buffer dst staging (2 * 512B <= 4KB per HVX) and src0 when >= 4 rows fit in per-HVX VTCM.
    uint8_t * dst_buf[2] = { vtcm_dst_ptr, vtcm_dst_ptr + 512u };
    uint32_t  ir0_start  = src0_start_row;

    if (mmctx->vtcm_flat4_src0) {
        const uint32_t src0_end_row_x4 = src0_start_row + ((src0_end_row - src0_start_row) & ~3U);
        if (src0_start_row < src0_end_row_x4) {
            const bool dst_is_f16 = (dst->type == HTP_TYPE_F16);
            uint8_t * f4_base = mmctx->vtcm_flat4_src0 + mmctx->vtcm_flat4_src0_per_hvx * ith;
            uint8_t * f4_buf[2] = { f4_base, f4_base + 4u * src0_stride };

            dma_queue_push(dma_q, dma_make_data(f4_buf[0], src0_row + (dma_addr_t) src0_start_row * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 4);

            uint32_t src0_slot = 0;
            const uint8_t * ss0_next = NULL;
            for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x4; ir0 += 4) {
                const uint8_t * ss0 = (ir0 == src0_start_row) ? (const uint8_t *) dma_queue_pop(dma_q).dst : ss0_next;
                const size_t ir0_dst_off = (size_t) ir0 * dst_elem_size;

                // Prefetch next 4 weight rows before compute; popped right after m0 == 0 finishes
                bool next_load_in_q = false;
                if (ir0 + 4 < src0_end_row_x4) {
                    src0_slot ^= 1u;
                    dma_queue_push(dma_q, dma_make_data(f4_buf[src0_slot], src0_row + (dma_addr_t) (ir0 + 4) * src0_row_size),
                                   src0_stride, src0_row_size, src0_row_size, 4);
                    next_load_in_q = true;
                }

                const uint8_t * w0 = ss0;
                const uint8_t * w1 = ss0 + src0_stride;
                const uint8_t * w2 = ss0 + 2u * src0_stride;
                const uint8_t * w3 = ss0 + 3u * src0_stride;

                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
                uint32_t dst_slot    = 0;
                bool     dst_pending = false;
                for (uint32_t m0 = 0; m0 < act_nrows; m0 += 32) {
                    const uint32_t m_cnt = MIN(32u, act_nrows - m0);
                    uint8_t * cur_dst = dst_buf[dst_slot];
                    uint32_t r = 0;
                    for (; r + 3 < m_cnt; r += 4) {
                        const uint8_t * a0 = act_data + (m0 + r + 0) * act_stride;
                        const uint8_t * a1 = act_data + (m0 + r + 1) * act_stride;
                        const uint8_t * a2 = act_data + (m0 + r + 2) * act_stride;
                        const uint8_t * a3 = act_data + (m0 + r + 3) * act_stride;
                        flat_vec_dot_f32_f32_aa_4x4(ne00,
                                                    cur_dst + (size_t) (r + 0) * 16, cur_dst + (size_t) (r + 1) * 16,
                                                    cur_dst + (size_t) (r + 2) * 16, cur_dst + (size_t) (r + 3) * 16,
                                                    w0, w1, w2, w3, a0, a1, a2, a3, dst_is_f16);
                    }
                    if (r + 1 < m_cnt) {
                        const uint8_t * a0 = act_data + (m0 + r + 0) * act_stride;
                        const uint8_t * a1 = act_data + (m0 + r + 1) * act_stride;
                        flat_vec_dot_f32_f32_aa_4x2(ne00,
                                                    cur_dst + (size_t) (r + 0) * 16, cur_dst + (size_t) (r + 1) * 16,
                                                    w0, w1, w2, w3, a0, a1, dst_is_f16);
                        r += 2;
                    }
                    if (r < m_cnt) {
                        const uint8_t * a0 = act_data + (m0 + r) * act_stride;
                        flat_vec_dot_f32_f32_aa_4x1(ne00, cur_dst + (size_t) r * 16, w0, w1, w2, w3, a0, dst_is_f16);
                    }
                    if (next_load_in_q) {
                        ss0_next = (const uint8_t *) dma_queue_pop(dma_q).dst;
                        next_load_in_q = false;
                    }
                    if (dst_pending) {
                        dma_queue_pop(dma_q);
                    }
                    const dma_addr_t dst_addr = dst->data + (dma_addr_t) (cur_m_start + m0) * dst_row_size + ir0_dst_off;
                    dma_queue_push(dma_q, dma_make_data(dst_addr, cur_dst), dst_row_size, 16, 4u * dst_elem_size, m_cnt);
                    dst_pending = true;
                    dst_slot ^= 1u;
                }
                if (dst_pending) {
                    dma_queue_pop(dma_q);
                }
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
            }
            ir0_start = src0_end_row_x4;
        }
    }

    const bool dbl_src0 = (mmctx->vtcm_src0_size_per_hvx >= 4u * src0_stride);
    uint8_t * src0_buf[2] = { vtcm_src0_ptr, vtcm_src0_ptr + (dbl_src0 ? 2u * src0_stride : 0) };

    if (ir0_start < src0_end_row_x2) {
        dma_queue_push(dma_q, dma_make_data(src0_buf[0], src0_row + (dma_addr_t) ir0_start * src0_row_size),
                       src0_stride, src0_row_size, src0_row_size, 2);
    }

    // Process src0 rows
    uint32_t src0_slot = 0;
    const uint8_t * ss0_next2 = NULL;
    for (uint32_t ir0 = ir0_start; ir0 < src0_end_row_x2; ir0 += 2) {
        const uint8_t * ss0 = (dbl_src0 && ir0 > ir0_start) ? ss0_next2 : (const uint8_t *) dma_queue_pop(dma_q).dst;
        const size_t ir0_dst_off = (size_t) ir0 * dst_elem_size;

        bool next_load_in_q = false;
        if (dbl_src0 && ir0 + 2 < src0_end_row_x2) {
            src0_slot ^= 1u;
            dma_queue_push(dma_q, dma_make_data(src0_buf[src0_slot], src0_row + (dma_addr_t) (ir0 + 2) * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 2);
            next_load_in_q = true;
        }

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
        uint32_t dst_slot = 0;
        bool     dst_pending = false;
        for (uint32_t m0 = 0; m0 < act_nrows; m0 += 32) {
            const uint32_t m_cnt = MIN(32u, act_nrows - m0);
            uint8_t * cur_dst = dst_buf[dst_slot];
            uint32_t r = 0;
            for (; r + 1 < m_cnt; r += 2) {
                const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (m0 + r + 0) * act_stride);
                const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (m0 + r + 1) * act_stride);
                void * dst_ptr0 = cur_dst + (size_t) (r + 0) * 16;
                void * dst_ptr1 = cur_dst + (size_t) (r + 1) * 16;
                mmctx->vec_dot_2x2(ne00, dst_ptr0, dst_ptr1, ss0, ss0 + src0_stride, act_col0, act_col1, mmctx->flat_store_2x1);
            }
            for (; r < m_cnt; ++r) {
                const uint8_t * restrict act_col = (const uint8_t *) (act_data + (m0 + r) * act_stride);
                void * dst_ptr = cur_dst + (size_t) r * 16;
                mmctx->vec_dot_2x1(ne00, dst_ptr, ss0, ss0 + src0_stride, act_col, mmctx->flat_store_2x1);
            }
            if (next_load_in_q) {
                ss0_next2 = (const uint8_t *) dma_queue_pop(dma_q).dst;
                next_load_in_q = false;
            }
            if (dst_pending) {
                dma_queue_pop(dma_q);
            }
            const dma_addr_t dst_addr = dst->data + (dma_addr_t) (cur_m_start + m0) * dst_row_size + ir0_dst_off;
            dma_queue_push(dma_q, dma_make_data(dst_addr, cur_dst), dst_row_size, 16, 2u * dst_elem_size, m_cnt);
            dst_pending = true;
            dst_slot ^= 1u;
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);

        if (!dbl_src0 && ir0 + 2 < src0_end_row_x2) {
            dma_queue_push(dma_q, dma_make_data(src0_buf[0], src0_row + (dma_addr_t) (ir0 + 2) * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 2);
        }
        if (dst_pending) {
            dma_queue_pop(dma_q);
        }
    }

    // Process the last row (if any)
    if (src0_end_row != src0_end_row_x2) {
        const uint32_t ir0 = src0_end_row_x2;
        const size_t ir0_dst_off = (size_t) ir0 * dst_elem_size;
        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) ir0 * src0_row_size),
                       src0_stride, src0_row_size, src0_row_size, 1);
        const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
        uint32_t dst_slot = 0;
        bool     dst_pending = false;
        for (uint32_t m0 = 0; m0 < act_nrows; m0 += 32) {
            const uint32_t m_cnt = MIN(32u, act_nrows - m0);
            uint8_t * cur_dst = dst_buf[dst_slot];
            for (uint32_t r = 0; r < m_cnt; ++r) {
                const uint8_t * restrict act_col = (const uint8_t *) (act_data + (m0 + r) * act_stride);
                void * dst_ptr = cur_dst + (size_t) r * 16;
                mmctx->vec_dot_1x1(ne00, dst_ptr, ss0, act_col, mmctx->flat_store_1x1);
            }
            if (dst_pending) {
                dma_queue_pop(dma_q);
            }
            const dma_addr_t dst_addr = dst->data + (dma_addr_t) (cur_m_start + m0) * dst_row_size + ir0_dst_off;
            dma_queue_push(dma_q, dma_make_data(dst_addr, cur_dst), dst_row_size, 16, dst_elem_size, m_cnt);
            dst_pending = true;
            dst_slot ^= 1u;
        }
        if (dst_pending) {
            dma_queue_pop(dma_q);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
    }
}

static void hvx_mm_2d_flat_narrow_transpose(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) th;
    struct htp_mm_context * mmctx = (struct htp_mm_context *) data;
    const struct htp_tensor * src0 = mmctx->octx->src[0];
    const uint32_t ne00 = src0->ne[0];
    const uint32_t ne01 = src0->ne[1];
    const size_t   nb01 = src0->nb[1];

    if (mmctx->narrow_is_f16) {
        const uint32_t nblk_hf = (ne01 + 63) / 64;
        const uint32_t b_first = nblk_hf * ith / nth;
        const uint32_t b_last  = nblk_hf * (ith + 1) / nth;

        HVX_Vector rows0[32];
        HVX_Vector rows1[32];
        HVX_Vector tmp[32];
        for (uint32_t b = b_first; b < b_last; b++) {
            const uint32_t ir0 = b * 64;
            const uint32_t ir1 = ir0 + 32;
            for (uint32_t i = 0; i < 32; i++) {
                rows0[i] = ir0 + i < ne01 ? hvx_vmemu(mmctx->vtcm_narrow_raw + (size_t) (ir0 + i) * nb01) : Q6_V_vzero();
                rows1[i] = ir1 + i < ne01 ? hvx_vmemu(mmctx->vtcm_narrow_raw + (size_t) (ir1 + i) * nb01) : Q6_V_vzero();
            }
            hvx_transpose_32x32_w_shuff_inplace(rows0, tmp);
            hvx_transpose_32x32_w_shuff_inplace(rows1, tmp);
            HVX_Vector * cols = (HVX_Vector *) mmctx->vtcm_narrow + (size_t) b * ne00;
            for (uint32_t k = 0; k < ne00; k++) {
                cols[k] = hvx_vec_f32_to_f16_clamped(rows0[k], rows1[k]);
            }
        }
        return;
    }

    const uint32_t nblk    = (ne01 + 31) / 32;
    const uint32_t b_first = nblk * ith / nth;
    const uint32_t b_last  = nblk * (ith + 1) / nth;

    HVX_Vector rows[32];
    HVX_Vector tmp[32];
    for (uint32_t b = b_first; b < b_last; b++) {
        const uint32_t ir = b * 32;
        for (uint32_t i = 0; i < 32; i++) {
            rows[i] = ir + i < ne01 ? hvx_vmemu(mmctx->vtcm_narrow_raw + (size_t) (ir + i) * nb01) : Q6_V_vzero();
        }
        hvx_transpose_32x32_w_shuff_inplace(rows, tmp);
        HVX_Vector * cols = (HVX_Vector *) mmctx->vtcm_narrow + (size_t) b * ne00;
        for (uint32_t k = 0; k < ne00; k++) {
            cols[k] = rows[k];
        }
    }
}

static inline HVX_Vector hvx_narrow_qf16_clamp(HVX_Vector q, HVX_Vector hf_min, HVX_Vector hf_max) {
    return Q6_Vhf_vmin_VhfVhf(Q6_Vhf_vmax_VhfVhf(Q6_Vhf_equals_Vqf16(q), hf_min), hf_max);
}

// src0 rows of at most one vector of F32, e.g. 1025 rows of 16: the transpose of src0 fits VTCM, so each dst row is a
// weighted sum of ne00 long columns. Process 2 m-rows per pass in QFloat16 (F16->F16) or QFloat32 to halve VTCM loads.
static void hvx_mm_2d_flat_narrow(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const uint32_t act_nrows = mmctx->cur_m_rows;
    const uint32_t m_first   = act_nrows * ith / nth;
    const uint32_t m_last    = act_nrows * (ith + 1) / nth;
    if (m_first >= m_last) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;

    const bool     is_f16       = dst->type == HTP_TYPE_F16;
    const size_t   dst_row_size = (size_t) ne01 * (is_f16 ? sizeof(__fp16) : sizeof(float));
    const size_t   dst_stride   = mmctx->narrow_dst_stride;
    const HVX_Vector * restrict cols = (const HVX_Vector *) mmctx->vtcm_narrow;

    // 2 double-buffered slots of 2 rows each (4 * narrow_dst_stride per thread)
    uint8_t * buf[2];
    buf[0] = mmctx->vtcm_narrow_dst + 4u * ith * dst_stride;
    buf[1] = buf[0] + 2u * dst_stride;

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, m_first);
    uint32_t dma_in_flight = 0;
    uint32_t slot = 0;

    if (mmctx->narrow_is_f16) {
        const uint32_t   nblk_hf = (ne01 + 63) / 64;
        const HVX_Vector hf_min  = Q6_Vh_vsplat_R(0xfbff);
        const HVX_Vector hf_max  = Q6_Vh_vsplat_R(0x7bff);
        uint16_t __attribute__((aligned(128))) h01[64];

        uint32_t m = m_first;
        for (; m + 1 < m_last; m += 2) {
            if (dma_in_flight >= 2) {
                dma_queue_pop(dma_q);
                dma_in_flight--;
            }
            uint8_t * dst_pair = buf[slot];
            HVX_Vector * restrict out0 = (HVX_Vector *) dst_pair;
            HVX_Vector * restrict out1 = (HVX_Vector *) (dst_pair + dst_stride);

            const float * restrict a0 = (const float *) (mmctx->vtcm_act + (size_t) (m + 0) * mmctx->vtcm_act_stride);
            const float * restrict a1 = (const float *) (mmctx->vtcm_act + (size_t) (m + 1) * mmctx->vtcm_act_stride);
            hvx_vmem(h01) = hvx_vec_f32_to_f16_clamped(hvx_vmem(a0), hvx_vmem(a1));

#if __HVX_ARCH__ < 85
            HVX_Vector w0[32], w1[32];
            for (uint32_t k = 0; k < ne00; k++) {
                w0[k] = Q6_Vh_vsplat_R(h01[k]);
                w1[k] = Q6_Vh_vsplat_R(h01[32 + k]);
            }
#endif
            uint32_t b = 0;
            for (; b + 3 < nblk_hf; b += 4) {
                const HVX_Vector * restrict c0 = cols + (size_t) (b + 0) * ne00;
                const HVX_Vector * restrict c1 = cols + (size_t) (b + 1) * ne00;
                const HVX_Vector * restrict c2 = cols + (size_t) (b + 2) * ne00;
                const HVX_Vector * restrict c3 = cols + (size_t) (b + 3) * ne00;

                HVX_Vector v0 = c0[0], v1 = c1[0], v2 = c2[0], v3 = c3[0];
#if __HVX_ARCH__ < 85
                HVX_Vector wk0 = w0[0], wk1 = w1[0];
#else
                HVX_Vector wk0 = Q6_Vh_vsplat_R(h01[0]), wk1 = Q6_Vh_vsplat_R(h01[32]);
#endif
                HVX_Vector s00 = Q6_Vqf16_vmpy_VhfVhf(v0, wk0), s01 = Q6_Vqf16_vmpy_VhfVhf(v1, wk0);
                HVX_Vector s02 = Q6_Vqf16_vmpy_VhfVhf(v2, wk0), s03 = Q6_Vqf16_vmpy_VhfVhf(v3, wk0);
                HVX_Vector s10 = Q6_Vqf16_vmpy_VhfVhf(v0, wk1), s11 = Q6_Vqf16_vmpy_VhfVhf(v1, wk1);
                HVX_Vector s12 = Q6_Vqf16_vmpy_VhfVhf(v2, wk1), s13 = Q6_Vqf16_vmpy_VhfVhf(v3, wk1);

                #pragma clang loop unroll(disable)
                for (uint32_t k = 1; k < ne00; k++) {
                    v0 = c0[k]; v1 = c1[k]; v2 = c2[k]; v3 = c3[k];
#if __HVX_ARCH__ < 85
                    wk0 = w0[k]; wk1 = w1[k];
#else
                    wk0 = Q6_Vh_vsplat_R(h01[k]); wk1 = Q6_Vh_vsplat_R(h01[32 + k]);
#endif
                    s00 = Q6_Vqf16_vadd_Vqf16Vqf16(s00, Q6_Vqf16_vmpy_VhfVhf(v0, wk0));
                    s01 = Q6_Vqf16_vadd_Vqf16Vqf16(s01, Q6_Vqf16_vmpy_VhfVhf(v1, wk0));
                    s02 = Q6_Vqf16_vadd_Vqf16Vqf16(s02, Q6_Vqf16_vmpy_VhfVhf(v2, wk0));
                    s03 = Q6_Vqf16_vadd_Vqf16Vqf16(s03, Q6_Vqf16_vmpy_VhfVhf(v3, wk0));
                    s10 = Q6_Vqf16_vadd_Vqf16Vqf16(s10, Q6_Vqf16_vmpy_VhfVhf(v0, wk1));
                    s11 = Q6_Vqf16_vadd_Vqf16Vqf16(s11, Q6_Vqf16_vmpy_VhfVhf(v1, wk1));
                    s12 = Q6_Vqf16_vadd_Vqf16Vqf16(s12, Q6_Vqf16_vmpy_VhfVhf(v2, wk1));
                    s13 = Q6_Vqf16_vadd_Vqf16Vqf16(s13, Q6_Vqf16_vmpy_VhfVhf(v3, wk1));
                }
                out0[b + 0] = hvx_narrow_qf16_clamp(s00, hf_min, hf_max);
                out0[b + 1] = hvx_narrow_qf16_clamp(s01, hf_min, hf_max);
                out0[b + 2] = hvx_narrow_qf16_clamp(s02, hf_min, hf_max);
                out0[b + 3] = hvx_narrow_qf16_clamp(s03, hf_min, hf_max);
                out1[b + 0] = hvx_narrow_qf16_clamp(s10, hf_min, hf_max);
                out1[b + 1] = hvx_narrow_qf16_clamp(s11, hf_min, hf_max);
                out1[b + 2] = hvx_narrow_qf16_clamp(s12, hf_min, hf_max);
                out1[b + 3] = hvx_narrow_qf16_clamp(s13, hf_min, hf_max);
            }
            for (; b < nblk_hf; b++) {
                const HVX_Vector * restrict c = cols + (size_t) b * ne00;
                HVX_Vector v0 = c[0];
                HVX_Vector s0 = Q6_Vqf16_vmpy_VhfVhf(v0, Q6_Vh_vsplat_R(h01[0]));
                HVX_Vector s1 = Q6_Vqf16_vmpy_VhfVhf(v0, Q6_Vh_vsplat_R(h01[32]));
                for (uint32_t k = 1; k < ne00; k++) {
                    HVX_Vector vk = c[k];
                    s0 = Q6_Vqf16_vadd_Vqf16Vqf16(s0, Q6_Vqf16_vmpy_VhfVhf(vk, Q6_Vh_vsplat_R(h01[k])));
                    s1 = Q6_Vqf16_vadd_Vqf16Vqf16(s1, Q6_Vqf16_vmpy_VhfVhf(vk, Q6_Vh_vsplat_R(h01[32 + k])));
                }
                out0[b] = hvx_narrow_qf16_clamp(s0, hf_min, hf_max);
                out1[b] = hvx_narrow_qf16_clamp(s1, hf_min, hf_max);
            }

            dma_queue_push(dma_q, dma_make_data(dst->data + (dma_addr_t) (mmctx->cur_m_start + m) * nb1, dst_pair),
                           nb1, dst_stride, dst_row_size, 2);
            dma_in_flight++;
            slot ^= 1u;
        }
        if (m < m_last) {
            if (dma_in_flight >= 2) {
                dma_queue_pop(dma_q);
                dma_in_flight--;
            }
            uint8_t * dst_single = buf[slot];
            HVX_Vector * restrict out0 = (HVX_Vector *) dst_single;
            const float * restrict a0 = (const float *) (mmctx->vtcm_act + (size_t) m * mmctx->vtcm_act_stride);
            hvx_vmem(h01) = hvx_vec_f32_to_f16_clamped(hvx_vmem(a0), Q6_V_vzero());

            for (uint32_t b = 0; b < nblk_hf; b++) {
                const HVX_Vector * restrict c = cols + (size_t) b * ne00;
                HVX_Vector s = Q6_Vqf16_vmpy_VhfVhf(c[0], Q6_Vh_vsplat_R(h01[0]));
                for (uint32_t k = 1; k < ne00; k++) {
                    s = Q6_Vqf16_vadd_Vqf16Vqf16(s, Q6_Vqf16_vmpy_VhfVhf(c[k], Q6_Vh_vsplat_R(h01[k])));
                }
                out0[b] = hvx_narrow_qf16_clamp(s, hf_min, hf_max);
            }
            dma_queue_push(dma_q, dma_make_data(dst->data + (dma_addr_t) (mmctx->cur_m_start + m) * nb1, dst_single),
                           nb1, dst_stride, dst_row_size, 1);
            dma_in_flight++;
        }
    } else {
        const uint32_t nblk = (ne01 + 31) / 32; // 32 src0 rows each
        uint32_t m = m_first;
        for (; m + 1 < m_last; m += 2) {
            if (dma_in_flight >= 2) {
                dma_queue_pop(dma_q);
                dma_in_flight--;
            }
            uint8_t * dst_pair = buf[slot];
            HVX_Vector * restrict out0 = (HVX_Vector *) dst_pair;
            HVX_Vector * restrict out1 = (HVX_Vector *) (dst_pair + dst_stride);

            const float * restrict a0 = (const float *) (mmctx->vtcm_act + (size_t) (m + 0) * mmctx->vtcm_act_stride);
            const float * restrict a1 = (const float *) (mmctx->vtcm_act + (size_t) (m + 1) * mmctx->vtcm_act_stride);

            HVX_Vector w0[32], w1[32];
            for (uint32_t k = 0; k < ne00; k++) {
                w0[k] = hvx_vec_splat_f32(a0[k]);
                w1[k] = hvx_vec_splat_f32(a1[k]);
            }

            uint32_t b = 0;
            for (; b + 3 < nblk; b += 4) {
                const HVX_Vector * restrict c0 = cols + (size_t) (b + 0) * ne00;
                const HVX_Vector * restrict c1 = cols + (size_t) (b + 1) * ne00;
                const HVX_Vector * restrict c2 = cols + (size_t) (b + 2) * ne00;
                const HVX_Vector * restrict c3 = cols + (size_t) (b + 3) * ne00;

                HVX_Vector v0 = c0[0], v1 = c1[0], v2 = c2[0], v3 = c3[0];
                HVX_Vector wk0 = w0[0], wk1 = w1[0];
                HVX_Vector s00 = Q6_Vqf32_vmpy_VsfVsf(v0, wk0), s01 = Q6_Vqf32_vmpy_VsfVsf(v1, wk0);
                HVX_Vector s02 = Q6_Vqf32_vmpy_VsfVsf(v2, wk0), s03 = Q6_Vqf32_vmpy_VsfVsf(v3, wk0);
                HVX_Vector s10 = Q6_Vqf32_vmpy_VsfVsf(v0, wk1), s11 = Q6_Vqf32_vmpy_VsfVsf(v1, wk1);
                HVX_Vector s12 = Q6_Vqf32_vmpy_VsfVsf(v2, wk1), s13 = Q6_Vqf32_vmpy_VsfVsf(v3, wk1);

                for (uint32_t k = 1; k < ne00; k++) {
                    v0 = c0[k]; v1 = c1[k]; v2 = c2[k]; v3 = c3[k];
                    wk0 = w0[k]; wk1 = w1[k];
                    s00 = Q6_Vqf32_vadd_Vqf32Vqf32(s00, Q6_Vqf32_vmpy_VsfVsf(v0, wk0));
                    s01 = Q6_Vqf32_vadd_Vqf32Vqf32(s01, Q6_Vqf32_vmpy_VsfVsf(v1, wk0));
                    s02 = Q6_Vqf32_vadd_Vqf32Vqf32(s02, Q6_Vqf32_vmpy_VsfVsf(v2, wk0));
                    s03 = Q6_Vqf32_vadd_Vqf32Vqf32(s03, Q6_Vqf32_vmpy_VsfVsf(v3, wk0));
                    s10 = Q6_Vqf32_vadd_Vqf32Vqf32(s10, Q6_Vqf32_vmpy_VsfVsf(v0, wk1));
                    s11 = Q6_Vqf32_vadd_Vqf32Vqf32(s11, Q6_Vqf32_vmpy_VsfVsf(v1, wk1));
                    s12 = Q6_Vqf32_vadd_Vqf32Vqf32(s12, Q6_Vqf32_vmpy_VsfVsf(v2, wk1));
                    s13 = Q6_Vqf32_vadd_Vqf32Vqf32(s13, Q6_Vqf32_vmpy_VsfVsf(v3, wk1));
                }
                if (!is_f16) {
                    out0[b + 0] = Q6_Vsf_equals_Vqf32(s00); out0[b + 1] = Q6_Vsf_equals_Vqf32(s01);
                    out0[b + 2] = Q6_Vsf_equals_Vqf32(s02); out0[b + 3] = Q6_Vsf_equals_Vqf32(s03);
                    out1[b + 0] = Q6_Vsf_equals_Vqf32(s10); out1[b + 1] = Q6_Vsf_equals_Vqf32(s11);
                    out1[b + 2] = Q6_Vsf_equals_Vqf32(s12); out1[b + 3] = Q6_Vsf_equals_Vqf32(s13);
                } else {
                    out0[b / 2 + 0] = hvx_vec_qf32_to_f16_clamped(s00, s01);
                    out0[b / 2 + 1] = hvx_vec_qf32_to_f16_clamped(s02, s03);
                    out1[b / 2 + 0] = hvx_vec_qf32_to_f16_clamped(s10, s11);
                    out1[b / 2 + 1] = hvx_vec_qf32_to_f16_clamped(s12, s13);
                }
            }

            HVX_Vector prev0 = Q6_V_vzero(), prev1 = Q6_V_vzero();
            for (; b < nblk; b++) {
                const HVX_Vector * restrict c = cols + (size_t) b * ne00;
                HVX_Vector v0 = c[0];
                HVX_Vector s0 = Q6_Vqf32_vmpy_VsfVsf(v0, w0[0]);
                HVX_Vector s1 = Q6_Vqf32_vmpy_VsfVsf(v0, w1[0]);
                for (uint32_t k = 1; k < ne00; k++) {
                    HVX_Vector vk = c[k];
                    s0 = Q6_Vqf32_vadd_Vqf32Vqf32(s0, Q6_Vqf32_vmpy_VsfVsf(vk, w0[k]));
                    s1 = Q6_Vqf32_vadd_Vqf32Vqf32(s1, Q6_Vqf32_vmpy_VsfVsf(vk, w1[k]));
                }
                if (!is_f16) {
                    out0[b] = Q6_Vsf_equals_Vqf32(s0);
                    out1[b] = Q6_Vsf_equals_Vqf32(s1);
                } else if (b & 1) {
                    out0[b / 2] = hvx_vec_qf32_to_f16_clamped(prev0, s0);
                    out1[b / 2] = hvx_vec_qf32_to_f16_clamped(prev1, s1);
                } else if (b + 1 == nblk) {
                    out0[b / 2] = hvx_vec_qf32_to_f16_clamped(s0, Q6_V_vzero());
                    out1[b / 2] = hvx_vec_qf32_to_f16_clamped(s1, Q6_V_vzero());
                }
                prev0 = s0;
                prev1 = s1;
            }

            dma_queue_push(dma_q, dma_make_data(dst->data + (dma_addr_t) (mmctx->cur_m_start + m) * nb1, dst_pair),
                           nb1, dst_stride, dst_row_size, 2);
            dma_in_flight++;
            slot ^= 1u;
        }
        if (m < m_last) {
            if (dma_in_flight >= 2) {
                dma_queue_pop(dma_q);
                dma_in_flight--;
            }
            uint8_t * dst_single = buf[slot];
            HVX_Vector * restrict out = (HVX_Vector *) dst_single;
            const float * restrict a = (const float *) (mmctx->vtcm_act + (size_t) m * mmctx->vtcm_act_stride);

            HVX_Vector w[32];
            for (uint32_t k = 0; k < ne00; k++) {
                w[k] = hvx_vec_splat_f32(a[k]);
            }

            uint32_t b = 0;
            for (; b + 3 < nblk; b += 4) {
                const HVX_Vector * restrict c0 = cols + (size_t) (b + 0) * ne00;
                const HVX_Vector * restrict c1 = cols + (size_t) (b + 1) * ne00;
                const HVX_Vector * restrict c2 = cols + (size_t) (b + 2) * ne00;
                const HVX_Vector * restrict c3 = cols + (size_t) (b + 3) * ne00;
                HVX_Vector s0 = Q6_Vqf32_vmpy_VsfVsf(c0[0], w[0]);
                HVX_Vector s1 = Q6_Vqf32_vmpy_VsfVsf(c1[0], w[0]);
                HVX_Vector s2 = Q6_Vqf32_vmpy_VsfVsf(c2[0], w[0]);
                HVX_Vector s3 = Q6_Vqf32_vmpy_VsfVsf(c3[0], w[0]);
                for (uint32_t k = 1; k < ne00; k++) {
                    const HVX_Vector wk = w[k];
                    s0 = Q6_Vqf32_vadd_Vqf32Vqf32(s0, Q6_Vqf32_vmpy_VsfVsf(c0[k], wk));
                    s1 = Q6_Vqf32_vadd_Vqf32Vqf32(s1, Q6_Vqf32_vmpy_VsfVsf(c1[k], wk));
                    s2 = Q6_Vqf32_vadd_Vqf32Vqf32(s2, Q6_Vqf32_vmpy_VsfVsf(c2[k], wk));
                    s3 = Q6_Vqf32_vadd_Vqf32Vqf32(s3, Q6_Vqf32_vmpy_VsfVsf(c3[k], wk));
                }
                if (!is_f16) {
                    out[b + 0] = Q6_Vsf_equals_Vqf32(s0); out[b + 1] = Q6_Vsf_equals_Vqf32(s1);
                    out[b + 2] = Q6_Vsf_equals_Vqf32(s2); out[b + 3] = Q6_Vsf_equals_Vqf32(s3);
                } else {
                    out[b / 2 + 0] = hvx_vec_qf32_to_f16_clamped(s0, s1);
                    out[b / 2 + 1] = hvx_vec_qf32_to_f16_clamped(s2, s3);
                }
            }
            HVX_Vector prev = Q6_V_vzero();
            for (; b < nblk; b++) {
                const HVX_Vector * restrict c = cols + (size_t) b * ne00;
                HVX_Vector s = Q6_Vqf32_vmpy_VsfVsf(c[0], w[0]);
                for (uint32_t k = 1; k < ne00; k++) {
                    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_Vqf32_vmpy_VsfVsf(c[k], w[k]));
                }
                if (!is_f16) {
                    out[b] = Q6_Vsf_equals_Vqf32(s);
                } else if (b & 1) {
                    out[b / 2] = hvx_vec_qf32_to_f16_clamped(prev, s);
                } else if (b + 1 == nblk) {
                    out[b / 2] = hvx_vec_qf32_to_f16_clamped(s, Q6_V_vzero());
                }
                prev = s;
            }
            dma_queue_push(dma_q, dma_make_data(dst->data + (dma_addr_t) (mmctx->cur_m_start + m) * nb1, dst_single),
                           nb1, dst_stride, dst_row_size, 1);
            dma_in_flight++;
        }
    }

    while (dma_in_flight > 0) {
        dma_queue_pop(dma_q);
        dma_in_flight--;
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, m_first);
}

static void hvx_mv_2d_flat(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const uint32_t src0_start_row = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);

    struct htp_thread_trace * tr = th->trace;

    const size_t src0_row_size = nb01;
    const uint32_t dst_elem_size  = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const uint32_t bias_elem_size = (bias && bias->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    const size_t src0_stride = mmctx->vtcm_src0_stride;

    // Per-HVX VTCMs for all tensors
    uint8_t * vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    uint8_t * vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * act_data      = mmctx->vtcm_act;

    float * tmp = (float *) vtcm_dst_ptr;

    const dma_addr_t src0_row = src0->data;
    const uint8_t * restrict act_col = (const uint8_t *) act_data;

    const uint32_t src0_end_row_x2 = src0_start_row + ((src0_end_row - src0_start_row) & ~1U);

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    const uint32_t prefetch_mask = n_prefetch - 1;

    // Prefill vtcm with 2x src0 rows
    if (src0_start_row < src0_end_row) {
        if (bias) {
            uint8_t * vtcm_bias_ptr = mmctx->vtcm_bias + (size_t) src0_start_row * bias_elem_size;
            const dma_addr_t bias_addr = bias->data + (size_t) src0_start_row * bias_elem_size;
            int slice_size = (int)src0_end_row - (int)src0_start_row;
            if (slice_size > 0) {
                const size_t slice_bytes = (size_t) slice_size * bias_elem_size;
                dma_queue_push(dma_q, dma_make_data(vtcm_bias_ptr, bias_addr),
                               slice_bytes, slice_bytes, slice_bytes, 1);
                dma_queue_pop(dma_q);
            }
        }
        for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x2; ir0 += 2) {
            const uint32_t is0 = (ir0 - src0_start_row);
            if (is0 >= n_prefetch) {
                break;
            }
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + ir0 * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 2);
        }
    }


    if (src0_start_row >= src0_end_row) {
        return;
    }

    // Process src0 rows
    for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x2; ir0 += 2) {
        const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
        mmctx->vec_dot_2x1(ne00, &tmp[ir0 - src0_start_row], ss0, ss0 + src0_stride, act_col, hvx_flat_store_2x1_f32);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);

        // Prefetch next (n + vtcm_nrows) row
        const uint32_t pr0 = (ir0 + n_prefetch);
        const uint32_t is0 = (pr0 - src0_start_row) & prefetch_mask;
        if (pr0 < src0_end_row_x2) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + pr0 * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 2);
        }
    }

    // Process the last row (if any)
    if (src0_end_row != src0_end_row_x2) {
        const uint32_t ir0 = src0_end_row_x2;
        const uint32_t is0 = (ir0 - src0_start_row) & prefetch_mask;
        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + ir0 * src0_row_size),
                       src0_stride, src0_row_size, src0_row_size, 1);
        const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
        mmctx->vec_dot_1x1(ne00, &tmp[ir0 - src0_start_row], ss0, act_col, hvx_flat_store_1x1_f32);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
    }

    if (src0_end_row > src0_start_row) {
        const uint32_t copy_cnt = src0_end_row - src0_start_row;
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, src0_end_row);
        const hvx_tiled_store_row_fn_t store_row = mmctx->store_row;
        const uint8_t * bias_in = bias ? (mmctx->vtcm_bias + (size_t) src0_start_row * bias_elem_size) : NULL;
        if (bias_in) {
            for (uint32_t c = 0; c < copy_cnt; c += 32) {
                const uint32_t valid_c = MIN(32u, copy_cnt - c);
                HVX_Vector v_sum = *(const HVX_UVector *) (tmp + c);
                store_row(vtcm_dst_ptr + (size_t) c * dst_elem_size, valid_c, v_sum, bias_in + (size_t) c * bias_elem_size);
            }
        } else if (dst_elem_size != sizeof(float)) {
            for (uint32_t c = 0; c < copy_cnt; c += 32) {
                const uint32_t valid_c = MIN(32u, copy_cnt - c);
                HVX_Vector v_sum = *(const HVX_UVector *) (tmp + c);
                store_row(vtcm_dst_ptr + (size_t) c * dst_elem_size, valid_c, v_sum, NULL);
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, src0_end_row);
        dma_sync_write(dma_q, dst->data + (size_t) src0_start_row * dst_elem_size,
                       vtcm_dst_ptr, (size_t) copy_cnt * dst_elem_size);
    }
}

static void hvx_mm_4d_flat(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    (void) n_prefetch;

    const uint32_t cur_m_rows = mmctx->cur_m_rows ? mmctx->cur_m_rows : (ne11 * ne12 * ne13);
    const uint32_t cur_m_start = mmctx->cur_m_start;

    const uint32_t src0_start_row  = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row    = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);
    const uint32_t src0_end_row_x2 = src0_start_row + ((src0_end_row - src0_start_row) & ~1U);

    struct htp_thread_trace * tr = th->trace;

    const size_t dst_row_size  = nb1;
    const size_t src0_row_size = nb01;
    const size_t src0_stride = mmctx->vtcm_src0_stride;
    const size_t act_stride  = mmctx->vtcm_act_stride;
    const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict act_data      = mmctx->vtcm_act;

    const uint32_t total_batches = ne12 * ne13;
    const uint32_t b_start = fastdiv(cur_m_start, &kparams->div_ne1);
    uint32_t b_end = fastdiv(cur_m_start + cur_m_rows + ne11 - 1, &kparams->div_ne1);
    b_end = MIN(b_end, total_batches);

    // Parallelize across batches when ne01 is too small to saturate all HVX threads (e.g. 2304:{2,3,4}:137)
    const uint32_t nrows_total = (mmctx->src0_row_end > mmctx->src0_row_start) ? (mmctx->src0_row_end - mmctx->src0_row_start) : 0;
    const uint32_t n_batches   = (b_end > b_start) ? (b_end - b_start) : 0;
    if (cur_m_rows > 0 && nrows_total > 0 && nrows_total <= 16 && nrows_total < 2u * nth &&
        n_batches >= nth && mmctx->vtcm_src0_size_per_hvx >= (size_t) nrows_total * src0_stride) {
        const uint32_t b_thr_start = b_start + (n_batches * ith) / nth;
        const uint32_t b_thr_end   = b_start + (n_batches * (ith + 1)) / nth;
        if (b_thr_start >= b_thr_end) {
            return;
        }

        uint8_t * restrict vtcm_dst_ptr = mmctx->vtcm_dst + mmctx->vtcm_dst_size_per_hvx * ith;
        const bool dbl_src0 = (mmctx->vtcm_src0_size_per_hvx >= 2u * (size_t) nrows_total * src0_stride);
        uint8_t * src0_buf[2] = { vtcm_src0_ptr, vtcm_src0_ptr + (dbl_src0 ? (size_t) nrows_total * src0_stride : 0) };
        uint8_t * dst_buf[2]  = { vtcm_dst_ptr,  vtcm_dst_ptr + 2048u };

        const uint32_t b0_3  = fastdiv(b_thr_start, &kparams->div_ne12);
        const uint32_t b0_2  = b_thr_start - b0_3 * ne12;
        const uint32_t i02_0 = fastdiv(b0_2, &kparams->div_r2);
        const uint32_t i03_0 = fastdiv(b0_3, &kparams->div_r3);
        const dma_addr_t s0_addr = src0->data + (dma_addr_t) i02_0 * nb02 + (dma_addr_t) i03_0 * nb03 +
                                   (dma_addr_t) mmctx->src0_row_start * src0_row_size;
        dma_queue_push(dma_q, dma_make_data(src0_buf[0], s0_addr), src0_stride, src0_row_size, src0_row_size, nrows_total);

        uint32_t        src_slot   = 0;
        uint32_t        dst_slot   = 0;
        bool            store_in_q = false;
        const uint8_t * ss0_next   = NULL;

        for (uint32_t b = b_thr_start; b < b_thr_end; b++) {
            const uint8_t * ss0 = (dbl_src0 && b > b_thr_start) ? ss0_next : (const uint8_t *) dma_queue_pop(dma_q).dst;

            bool load_in_q = false;
            if (dbl_src0 && b + 1 < b_thr_end) {
                src_slot ^= 1u;
                const uint32_t bn_3  = fastdiv(b + 1, &kparams->div_ne12);
                const uint32_t bn_2  = (b + 1) - bn_3 * ne12;
                const uint32_t ni02  = fastdiv(bn_2, &kparams->div_r2);
                const uint32_t ni03  = fastdiv(bn_3, &kparams->div_r3);
                const dma_addr_t sn_addr = src0->data + (dma_addr_t) ni02 * nb02 + (dma_addr_t) ni03 * nb03 +
                                           (dma_addr_t) mmctx->src0_row_start * src0_row_size;
                dma_queue_push(dma_q, dma_make_data(src0_buf[src_slot], sn_addr), src0_stride, src0_row_size, src0_row_size, nrows_total);
                load_in_q = true;
            }

            const uint32_t b_m_start = b * ne11;
            const uint32_t m_first   = MAX(cur_m_start, b_m_start);
            const uint32_t m_last    = MIN(cur_m_start + cur_m_rows, b_m_start + ne11);
            if (m_first < m_last) {
                const uint32_t cur_b3 = fastdiv(b, &kparams->div_ne12);
                const uint32_t cur_b2 = b - cur_b3 * ne12;
                const dma_addr_t dst_batch_base = dst->data + (dma_addr_t) cur_b2 * nb2 + (dma_addr_t) cur_b3 * nb3 +
                                                  (dma_addr_t) mmctx->src0_row_start * dst_elem_size;
                const uint32_t chunk_m_offset = m_first - cur_m_start;
                const uint32_t dst_m_offset   = m_first - b_m_start;
                const uint32_t batch_nrows    = m_last - m_first;

                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, b);
                for (uint32_t m0 = 0; m0 < batch_nrows; m0 += 32) {
                    const uint32_t m_cnt   = MIN(32u, batch_nrows - m0);
                    uint8_t *      cur_dst = dst_buf[dst_slot];
                    uint32_t ir = 0;
                    for (; ir + 1 < nrows_total; ir += 2) {
                        const uint8_t * w0  = ss0 + (size_t) (ir + 0) * src0_stride;
                        const uint8_t * w1  = ss0 + (size_t) (ir + 1) * src0_stride;
                        const size_t    off = (size_t) ir * dst_elem_size;
                        uint32_t r = 0;
                        for (; r + 1 < m_cnt; r += 2) {
                            const uint8_t * a0 = act_data + (size_t) (chunk_m_offset + m0 + r + 0) * act_stride;
                            const uint8_t * a1 = act_data + (size_t) (chunk_m_offset + m0 + r + 1) * act_stride;
                            mmctx->vec_dot_2x2(ne00, cur_dst + (size_t) (r + 0) * 64 + off, cur_dst + (size_t) (r + 1) * 64 + off,
                                               w0, w1, a0, a1, mmctx->flat_store_2x1);
                        }
                        for (; r < m_cnt; ++r) {
                            const uint8_t * a0 = act_data + (size_t) (chunk_m_offset + m0 + r) * act_stride;
                            mmctx->vec_dot_2x1(ne00, cur_dst + (size_t) r * 64 + off, w0, w1, a0, mmctx->flat_store_2x1);
                        }
                    }
                    if (ir < nrows_total) {
                        const uint8_t * w0  = ss0 + (size_t) ir * src0_stride;
                        const size_t    off = (size_t) ir * dst_elem_size;
                        for (uint32_t r = 0; r < m_cnt; ++r) {
                            const uint8_t * a0 = act_data + (size_t) (chunk_m_offset + m0 + r) * act_stride;
                            mmctx->vec_dot_1x1(ne00, cur_dst + (size_t) r * 64 + off, w0, a0, mmctx->flat_store_1x1);
                        }
                    }

                    // FIFO order: older store_in_q is always ahead of newer load_in_q
                    if (store_in_q) {
                        dma_queue_pop(dma_q);
                        store_in_q = false;
                    }
                    if (load_in_q) {
                        ss0_next = (const uint8_t *) dma_queue_pop(dma_q).dst;
                        load_in_q = false;
                    }
                    const dma_addr_t dst_addr = dst_batch_base + (dma_addr_t) (dst_m_offset + m0) * dst_row_size;
                    dma_queue_push(dma_q, dma_make_data(dst_addr, cur_dst), dst_row_size, 64, (size_t) nrows_total * dst_elem_size, m_cnt);
                    store_in_q = true;
                    dst_slot ^= 1u;
                }
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, b);
            }
            if (load_in_q) {
                if (store_in_q) {
                    dma_queue_pop(dma_q);
                    store_in_q = false;
                }
                ss0_next = (const uint8_t *) dma_queue_pop(dma_q).dst;
            }
            if (!dbl_src0 && b + 1 < b_thr_end) {
                if (store_in_q) {
                    dma_queue_pop(dma_q);
                    store_in_q = false;
                }
                const uint32_t bn_3  = fastdiv(b + 1, &kparams->div_ne12);
                const uint32_t bn_2  = (b + 1) - bn_3 * ne12;
                const uint32_t ni02  = fastdiv(bn_2, &kparams->div_r2);
                const uint32_t ni03  = fastdiv(bn_3, &kparams->div_r3);
                const dma_addr_t sn_addr = src0->data + (dma_addr_t) ni02 * nb02 + (dma_addr_t) ni03 * nb03 +
                                           (dma_addr_t) mmctx->src0_row_start * src0_row_size;
                dma_queue_push(dma_q, dma_make_data(src0_buf[0], sn_addr), src0_stride, src0_row_size, src0_row_size, nrows_total);
            }
        }
        if (store_in_q) {
            dma_queue_pop(dma_q);
        }
        return;
    }

    if (src0_start_row >= src0_end_row || cur_m_rows == 0) {
        return;
    }

    uint32_t b_grp_start = b_start;
    while (b_grp_start < b_end) {
        const uint32_t b3 = fastdiv(b_grp_start, &kparams->div_ne12);
        const uint32_t b2 = b_grp_start - b3 * ne12;
        const uint32_t i02 = fastdiv(b2, &kparams->div_r2);
        const uint32_t i03 = fastdiv(b3, &kparams->div_r3);

        uint32_t b_grp_end = b_grp_start + 1;
        while (b_grp_end < b_end) {
            const uint32_t cur_b3 = fastdiv(b_grp_end, &kparams->div_ne12);
            const uint32_t cur_b2 = b_grp_end - cur_b3 * ne12;
            const uint32_t cur_i02 = fastdiv(cur_b2, &kparams->div_r2);
            const uint32_t cur_i03 = fastdiv(cur_b3, &kparams->div_r3);
            if (cur_i02 != i02 || cur_i03 != i03) {
                break;
            }
            b_grp_end++;
        }

        const dma_addr_t src0_row = src0->data + ((dma_addr_t) i02 * nb02 + (dma_addr_t) i03 * nb03);
        uint8_t * restrict vtcm_dst_ptr = mmctx->vtcm_dst + mmctx->vtcm_dst_size_per_hvx * ith;

        if (src0_start_row < src0_end_row_x2) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) src0_start_row * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 2);
        }

        for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x2; ir0 += 2) {
            const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;
            const size_t ir0_dst_off = (size_t) ir0 * dst_elem_size;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
            for (uint32_t b = b_grp_start; b < b_grp_end; b++) {
                const uint32_t b_m_start = b * ne11;
                const uint32_t m_first = MAX(cur_m_start, b_m_start);
                const uint32_t m_last  = MIN(cur_m_start + cur_m_rows, b_m_start + ne11);
                if (m_first >= m_last) continue;

                const uint32_t cur_b3 = fastdiv(b, &kparams->div_ne12);
                const uint32_t cur_b2 = b - cur_b3 * ne12;
                const dma_addr_t dst_batch_base = dst->data + (dma_addr_t) cur_b2 * nb2 + (dma_addr_t) cur_b3 * nb3;

                const uint32_t chunk_m_offset = m_first - cur_m_start;
                const uint32_t dst_m_offset   = m_first - b_m_start;
                const uint32_t batch_nrows    = m_last - m_first;

                for (uint32_t m0 = 0; m0 < batch_nrows; m0 += 32) {
                    const uint32_t m_cnt = MIN(32u, batch_nrows - m0);
                    uint32_t r = 0;
                    for (; r + 1 < m_cnt; r += 2) {
                        const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (chunk_m_offset + m0 + r + 0) * act_stride);
                        const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (chunk_m_offset + m0 + r + 1) * act_stride);
                        void * dst_ptr0 = vtcm_dst_ptr + (size_t) (r + 0) * 16;
                        void * dst_ptr1 = vtcm_dst_ptr + (size_t) (r + 1) * 16;
                        mmctx->vec_dot_2x2(ne00, dst_ptr0, dst_ptr1, ss0, ss0 + src0_stride, act_col0, act_col1, mmctx->flat_store_2x1);
                    }
                    for (; r < m_cnt; ++r) {
                        const uint8_t * restrict act_col = (const uint8_t *) (act_data + (chunk_m_offset + m0 + r) * act_stride);
                        void * dst_ptr = vtcm_dst_ptr + (size_t) r * 16;
                        mmctx->vec_dot_2x1(ne00, dst_ptr, ss0, ss0 + src0_stride, act_col, mmctx->flat_store_2x1);
                    }
                    const dma_addr_t dst_addr = dst_batch_base + (dma_addr_t) (dst_m_offset + m0) * dst_row_size + ir0_dst_off;
                    dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr), dst_row_size, 16, 2u * dst_elem_size, m_cnt);
                    dma_queue_pop(dma_q);
                }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);

            if (ir0 + 2 < src0_end_row_x2) {
                dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) (ir0 + 2) * src0_row_size),
                               src0_stride, src0_row_size, src0_row_size, 2);
            }
        }

        if (src0_end_row != src0_end_row_x2) {
            const uint32_t ir0 = src0_end_row_x2;
            const size_t ir0_dst_off = (size_t) ir0 * dst_elem_size;
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) ir0 * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 1);
            const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
            for (uint32_t b = b_grp_start; b < b_grp_end; b++) {
                const uint32_t b_m_start = b * ne11;
                const uint32_t m_first = MAX(cur_m_start, b_m_start);
                const uint32_t m_last  = MIN(cur_m_start + cur_m_rows, b_m_start + ne11);
                if (m_first >= m_last) continue;

                const uint32_t cur_b3 = fastdiv(b, &kparams->div_ne12);
                const uint32_t cur_b2 = b - cur_b3 * ne12;
                const dma_addr_t dst_batch_base = dst->data + (dma_addr_t) cur_b2 * nb2 + (dma_addr_t) cur_b3 * nb3;

                const uint32_t chunk_m_offset = m_first - cur_m_start;
                const uint32_t dst_m_offset   = m_first - b_m_start;
                const uint32_t batch_nrows    = m_last - m_first;

                for (uint32_t m0 = 0; m0 < batch_nrows; m0 += 32) {
                    const uint32_t m_cnt = MIN(32u, batch_nrows - m0);
                    for (uint32_t r = 0; r < m_cnt; ++r) {
                        const uint8_t * restrict act_col = (const uint8_t *) (act_data + (chunk_m_offset + m0 + r) * act_stride);
                        void * dst_ptr = vtcm_dst_ptr + (size_t) r * 16;
                        mmctx->vec_dot_1x1(ne00, dst_ptr, ss0, act_col, mmctx->flat_store_1x1);
                    }
                    const dma_addr_t dst_addr = dst_batch_base + (dma_addr_t) (dst_m_offset + m0) * dst_row_size + ir0_dst_off;
                    dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr), dst_row_size, 16, dst_elem_size, m_cnt);
                    dma_queue_pop(dma_q);
                }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
        }

        b_grp_start = b_grp_end;
    }
}

#define MMID_MATRIX_ROW(row_id, i1) matrix_rows[(row_id) * mmctx->mapping_stride + (i1)]

static void hvx_mm_id_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const uint32_t src0_start_row  = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row    = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);


    if (src0_start_row >= src0_end_row) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);

    const uint32_t n_as  = ne02;        // n_expert

    const uint32_t *                matrix_row_counts = mmctx->matrix_row_counts;
    const struct mmid_row_mapping * matrix_rows       = mmctx->matrix_rows;

    const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    const size_t act_stride = mmctx->vtcm_act_stride;

    // Per-HVX VTCMs for all tensors
    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    uint8_t * restrict act_data = mmctx->vtcm_act;

    for (uint32_t cur_a = 0; cur_a < n_as; ++cur_a) {
        const int32_t cne1 = matrix_row_counts[cur_a];
        if (cne1 == 0) {
            continue;
        }

        const dma_addr_t src0_row = src0->data + (dma_addr_t) cur_a * nb02;
        const float * exp_scale = mmctx->vtcm_scale ? (mmctx->vtcm_scale + (size_t) cur_a * mmctx->scale_exp_stride) : NULL;

        const uint32_t tile_size = kparams->tile_size;
        const uint32_t aligned_tile_size = kparams->aligned_tile_size;
        const uint32_t n_k_tiles_w = ne00 / htp_tensor_get_tile_k(src0->type);
        const uint32_t tile_row_stride = n_k_tiles_w * tile_size;
        const uint32_t tile_row_transfer_size_aligned = n_k_tiles_w * aligned_tile_size;

        const uint32_t ct_start = src0_start_row / 32;
        const uint32_t ct_end   = (src0_end_row + 31) / 32;

        if ((uint32_t) cne1 <= 16u) {
            const uint32_t cnt = (uint32_t) cne1;
            uint32_t w_depth = 1u;
            while ((w_depth << 1) <= n_prefetch && (w_depth << 1) * cnt <= 32u) {
                w_depth <<= 1;
            }

            uint32_t stores_before_w[HTP_MM_MAX_PREFETCH] = {0};
            uint32_t push_ct = ct_start;
            for (uint32_t d = 0; d < w_depth && push_ct < ct_end; d++, push_ct++) {
                dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + (size_t) d * tile_row_transfer_size_aligned,
                               src0_row + (dma_addr_t) push_ct * tile_row_stride),
                               aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
            }

            for (uint32_t ct = ct_start; ct < ct_end; ct++) {
                const uint32_t slot = (ct - ct_start) & (w_depth - 1u);
                for (uint32_t s = 0; s < stores_before_w[slot]; ++s) {
                    dma_queue_pop(dma_q);
                }
                stores_before_w[slot] = 0;

                const uint8_t * w_tile = (const uint8_t *) dma_queue_pop(dma_q).dst;
                const float * w_scale_ptr = exp_scale ? (exp_scale + (size_t) ct * mmctx->scale_ct_stride) : NULL;

                int valid_rows = (int) ne0 - (int) (ct * 32);
                valid_rows = MIN(32, MAX(0, valid_rows));
                const size_t ct_dst_off = (size_t) ct * 32 * dst_elem_size;
                const size_t row_bytes  = (size_t) valid_rows * dst_elem_size;
                uint8_t * dst_slot      = vtcm_dst_ptr + (size_t) (slot * cnt) * 128;

                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
                uint32_t r = 0;
                for (; r + 1 < cnt; r += 2) {
                    const struct mmid_row_mapping rm_a = MMID_MATRIX_ROW(cur_a, r + 0);
                    const struct mmid_row_mapping rm_b = MMID_MATRIX_ROW(cur_a, r + 1);
                    const uint32_t ir1_a = fastmodulo(rm_a.i1, ne11, &mmctx->mm_div_ne11);
                    const uint32_t ir1_b = fastmodulo(rm_b.i1, ne11, &mmctx->mm_div_ne11);
                    const uint8_t * restrict act_a = act_data + (size_t) (ir1_a + (uint32_t) rm_a.i2 * ne11) * act_stride;
                    const uint8_t * restrict act_b = act_data + (size_t) (ir1_b + (uint32_t) rm_b.i2 * ne11) * act_stride;
                    mmctx->vec_dot_32x2(ne10, dst_slot + (size_t) (r + 0) * 128, dst_slot + (size_t) (r + 1) * 128,
                                        w_tile, act_a, act_b, valid_rows, w_scale_ptr, w_scale_ptr, mmctx->store_row);
                }
                for (; r < cnt; ++r) {
                    const struct mmid_row_mapping rm_a = MMID_MATRIX_ROW(cur_a, r);
                    const uint32_t ir1_a = fastmodulo(rm_a.i1, ne11, &mmctx->mm_div_ne11);
                    const uint8_t * restrict act_a = act_data + (size_t) (ir1_a + (uint32_t) rm_a.i2 * ne11) * act_stride;
                    mmctx->vec_dot_32x1(ne10, dst_slot + (size_t) r * 128, w_tile, act_a, valid_rows, w_scale_ptr, mmctx->store_row);
                }
                for (uint32_t s = 0; s < cnt; ++s) {
                    const struct mmid_row_mapping rm_s = MMID_MATRIX_ROW(cur_a, s);
                    const dma_addr_t dst_addr = dst->data + (dma_addr_t) rm_s.i1 * nb1 + (dma_addr_t) rm_s.i2 * nb2 + ct_dst_off;
                    dma_queue_push(dma_q, dma_make_data(dst_addr, dst_slot + (size_t) s * 128), row_bytes, row_bytes, row_bytes, 1);
                }
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

                if (push_ct < ct_end) {
                    dma_queue_push(dma_q, dma_make_data(w_tile, src0_row + (dma_addr_t) push_ct * tile_row_stride),
                                   aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
                    stores_before_w[slot] = cnt;
                    push_ct++;
                }
            }
            dma_queue_flush(dma_q);
            continue;
        }

        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) ct_start * tile_row_stride),
                       aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
        bool next_ready = false;

        for (uint32_t ct = ct_start; ct < ct_end; ct++) {
            const uint8_t * w_tile = next_ready
                ? (vtcm_src0_ptr + (size_t) ((ct - ct_start) & 1u) * tile_row_transfer_size_aligned)
                : (const uint8_t *) dma_queue_pop(dma_q).dst;
            next_ready = false;
            if (ct + 1 < ct_end) {
                uint8_t * next_slot = vtcm_src0_ptr + (size_t) ((ct + 1 - ct_start) & 1u) * tile_row_transfer_size_aligned;
                dma_queue_push(dma_q, dma_make_data(next_slot, src0_row + (dma_addr_t) (ct + 1) * tile_row_stride),
                               aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
            }
            const float * w_scale_ptr = exp_scale ? (exp_scale + (size_t) ct * mmctx->scale_ct_stride) : NULL;

            int valid_rows = (int)ne0 - (int)(ct * 32);
            valid_rows = MIN(32, MAX(0, valid_rows));
            const size_t ct_dst_off = (size_t) ct * 32 * dst_elem_size;
            const size_t row_bytes  = (size_t) valid_rows * dst_elem_size;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
            for (uint32_t cid0 = 0; cid0 < (uint32_t) cne1; cid0 += 32) {
                const uint32_t cnt = MIN(32u, (uint32_t) cne1 - cid0);
                uint32_t r = 0;
                for (; r + 1 < cnt; r += 2) {
                    const struct mmid_row_mapping rm_a = MMID_MATRIX_ROW(cur_a, cid0 + r + 0);
                    const struct mmid_row_mapping rm_b = MMID_MATRIX_ROW(cur_a, cid0 + r + 1);
                    const uint32_t ir1_a = fastmodulo(rm_a.i1, ne11, &mmctx->mm_div_ne11);
                    const uint32_t ir1_b = fastmodulo(rm_b.i1, ne11, &mmctx->mm_div_ne11);
                    const uint8_t * restrict act_a = act_data + (size_t) (ir1_a + (uint32_t) rm_a.i2 * ne11) * act_stride;
                    const uint8_t * restrict act_b = act_data + (size_t) (ir1_b + (uint32_t) rm_b.i2 * ne11) * act_stride;
                    mmctx->vec_dot_32x2(ne10, vtcm_dst_ptr + (size_t) (r + 0) * 128, vtcm_dst_ptr + (size_t) (r + 1) * 128,
                                        w_tile, act_a, act_b, valid_rows, w_scale_ptr, w_scale_ptr, mmctx->store_row);
                }
                for (; r < cnt; ++r) {
                    struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, cid0 + r);
                    const int               rm1         = row_mapping.i1;
                    const int               rm2         = row_mapping.i2;
                    const uint32_t          ir1         = fastmodulo(rm1, ne11, &mmctx->mm_div_ne11);
                    const uint8_t * restrict act_col    = (const uint8_t *) (act_data + (ir1 + rm2 * ne11) * act_stride);
                    mmctx->vec_dot_32x1(ne10, vtcm_dst_ptr + (size_t) r * 128, w_tile, act_col, valid_rows, w_scale_ptr, mmctx->store_row);
                }
                for (uint32_t s = 0; s < cnt; ++s) {
                    struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, cid0 + s);
                    const dma_addr_t dst_addr = dst->data + (dma_addr_t) row_mapping.i1 * nb1 + (dma_addr_t) row_mapping.i2 * nb2 + ct_dst_off;
                    dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr + (size_t) s * 128), row_bytes, row_bytes, row_bytes, 1);
                }
                dma_queue_flush(dma_q);
                if (ct + 1 < ct_end) {
                    next_ready = true;
                }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);
        }
    }
}

static void hvx_mv_id_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const struct htp_tensor * restrict ids = octx->src[2];

    const uint32_t src0_start_row  = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row    = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);


    if (src0_start_row >= src0_end_row) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);

    assert(ne13 % ne03 == 0);

    const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    const uint32_t n_aids = ids->ne[0];   // num activated experts
    const uint32_t n_ids  = ne02;         // num experts
    (void) n_ids;

    // Per-HVX VTCMs for all tensors
    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    uint8_t * restrict act_data = mmctx->vtcm_act;

    const uint32_t copy_cnt = MIN(src0_end_row, ne0) - src0_start_row;
    const size_t copy_bytes = (size_t) copy_cnt * dst_elem_size;
    bool prev_store_pending = false;

    for (uint32_t ie1 = 0; ie1 < n_aids; ++ie1) {  // for each expert
        const int32_t eid = mmctx->ids_data[ie1];
        if (eid < 0) {
            continue;
        }
        assert(eid >= 0 && eid < (int32_t) n_ids);

        const dma_addr_t src0_row = src0->data + (dma_addr_t) eid * nb02;
        const float * exp_scale = mmctx->vtcm_scale ? (mmctx->vtcm_scale + (size_t) eid * mmctx->scale_exp_stride) : NULL;
        const uint8_t * restrict act_col = (const uint8_t *) act_data;
        const dma_addr_t dst_row = dst->data + (dma_addr_t) ie1 * nb1;

        const uint32_t tile_size = kparams->tile_size;
        const uint32_t aligned_tile_size = kparams->aligned_tile_size;
        const uint32_t n_k_tiles_w = ne00 / htp_tensor_get_tile_k(src0->type);
        const uint32_t tile_row_stride = n_k_tiles_w * tile_size;
        const uint32_t tile_row_transfer_size_aligned = n_k_tiles_w * aligned_tile_size;

        const uint32_t ct_start = src0_start_row / 32;
        const uint32_t ct_end   = (src0_end_row + 31) / 32;

        uint32_t push_ct = ct_start;
        for (uint32_t d = 0; d < n_prefetch && push_ct < ct_end; d++, push_ct++) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + d * tile_row_transfer_size_aligned, src0_row + (dma_addr_t) push_ct * tile_row_stride),
                           aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
        }
        if (prev_store_pending) {
            dma_queue_pop(dma_q);
            prev_store_pending = false;
        }

        for (uint32_t ct = ct_start; ct < ct_end; ct++) {
            const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
            const float * w_scale_ptr = exp_scale ? (exp_scale + (size_t) ct * mmctx->scale_ct_stride) : NULL;

            int valid_rows = (int)ne0 - (int)(ct * 32);
            valid_rows = MIN(32, MAX(0, valid_rows));

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
            mmctx->vec_dot_32x1(ne10, vtcm_dst_ptr + (size_t) (ct - ct_start) * 32 * dst_elem_size, w_tile, act_col, valid_rows, w_scale_ptr, mmctx->store_row);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

            if (push_ct < ct_end) {
                dma_queue_push(dma_q, dma_make_data(w_tile, src0_row + (dma_addr_t) push_ct * tile_row_stride),
                               aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
                push_ct++;
            }
        }
        if (copy_bytes > 0) {
            dma_queue_push(dma_q, dma_make_data(dst_row + (size_t) src0_start_row * dst_elem_size, vtcm_dst_ptr),
                           copy_bytes, copy_bytes, copy_bytes, 1);
            prev_store_pending = true;
        }
    }
    if (prev_store_pending) {
        dma_queue_pop(dma_q);
    }
}

static void hvx_mv_id_nx_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_mm_context * mmctx = (struct htp_mm_context *) data;
    struct htp_ops_context * octx = mmctx->octx;
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_weights      = kparams->n_weights;
    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = octx->src[n_weights];
    const struct htp_tensor * restrict ids  = octx->src[n_weights + 1];


    struct htp_thread_trace * tr = th->trace;

    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);

    const uint32_t n_aids = ids->ne[0];
    const uint32_t n_ids  = src0->ne[2];
    (void) n_ids;

    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    uint8_t * restrict act_data = mmctx->vtcm_act;
    dma_queue * dma_q = th->dma_q;
    bool prev_store_pending = false;

    for (uint32_t ie1 = 0; ie1 < n_aids; ++ie1) {
        const int32_t eid = mmctx->ids_data[ie1];
        if (eid < 0) continue;
        assert(eid < (int32_t) n_ids);

        for (uint32_t p = 0; p < n_weights; ++p) {
            const struct htp_tensor * restrict src_w = octx->src[p];
            const struct htp_tensor * restrict dst   = octx->dsts[p];
            if (!src_w || !dst) continue;

            const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
            const float * exp_scale = mmctx->vtcm_scales[p] ? (mmctx->vtcm_scales[p] + (size_t) eid * mmctx->scales_exp_stride[p]) : NULL;
            const uint32_t w_scale_ct_stride = mmctx->scales_ct_stride[p];
            const hvx_tiled_store_row_fn_t store_row = exp_scale
                ? resolve_hvx_tiled_store_row_scaled_fn(dst_elem_size, mmctx->scales_scalar_exp[p] != 0)
                : resolve_hvx_tiled_store_row_fn(dst_elem_size, false, sizeof(float));
            const uint32_t ne01 = src_w->ne[1];
            uint32_t start_row = 0;
            uint32_t end_row   = ne01;
            if (octx->ctx->mdev.count > 1) {
                const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(ne01, 32, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
                start_row = range.start;
                end_row   = range.start + range.count;
            }

            const uint32_t nrows = end_row - start_row;
            uint32_t src0_nrows_per_hvx = fastdiv(nrows + nth - 1, &octx->n_hvx_div);
            src0_nrows_per_hvx = hex_round_up(src0_nrows_per_hvx, 32);

            const uint32_t src0_start_row = start_row + src0_nrows_per_hvx * ith;
            const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, end_row);
            if (src0_start_row >= src0_end_row) continue;

            const dma_addr_t src0_row = src_w->data + (dma_addr_t) eid * src_w->nb[2];
            const uint8_t * restrict act_col = (const uint8_t *) act_data;
            const dma_addr_t dst_row = dst->data + (dma_addr_t) ie1 * dst->nb[1];

            const uint32_t tile_size = kparams->tile_size;
            const uint32_t aligned_tile_size = kparams->aligned_tile_size;
            const uint32_t n_k_tiles_w = src_w->ne[0] / htp_tensor_get_tile_k(src_w->type);
            const uint32_t tile_row_stride = n_k_tiles_w * tile_size;
            const uint32_t tile_row_transfer_size_aligned = n_k_tiles_w * aligned_tile_size;

            const uint32_t ct_start = src0_start_row / 32;
            const uint32_t ct_end   = (src0_end_row + 31) / 32;

            uint32_t push_ct = ct_start;
            for (uint32_t d = 0; d < n_prefetch && push_ct < ct_end; d++, push_ct++) {
                dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + d * tile_row_transfer_size_aligned, src0_row + (dma_addr_t) push_ct * tile_row_stride),
                               aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
            }
            if (prev_store_pending) {
                dma_queue_pop(dma_q);
                prev_store_pending = false;
            }

            for (uint32_t ct = ct_start; ct < ct_end; ct++) {
                const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
                const float * w_scale_ptr = exp_scale ? (exp_scale + (size_t) ct * w_scale_ct_stride) : NULL;

                int valid_rows = (int)dst->ne[0] - (int)(ct * 32);
                valid_rows = MIN(32, MAX(0, valid_rows));

                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
                mmctx->vec_dot_32x1(act->ne[0], vtcm_dst_ptr + (size_t) (ct - ct_start) * 32 * dst_elem_size, w_tile, act_col, valid_rows, w_scale_ptr, store_row);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

                if (push_ct < ct_end) {
                    dma_queue_push(dma_q, dma_make_data(w_tile, src0_row + (dma_addr_t) push_ct * tile_row_stride),
                                    aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
                    push_ct++;
                }
            }
            const size_t copy_bytes = (size_t) (MIN(src0_end_row, dst->ne[0]) - src0_start_row) * dst_elem_size;
            if (copy_bytes > 0) {
                dma_queue_push(dma_q, dma_make_data(dst_row + (size_t) src0_start_row * dst_elem_size, vtcm_dst_ptr),
                               copy_bytes, copy_bytes, copy_bytes, 1);
                prev_store_pending = true;
            }
        }
    }
    if (prev_store_pending) {
        dma_queue_pop(dma_q);
    }
}

static void hvx_mm_id_nx_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_mm_context * mmctx = (struct htp_mm_context *) data;
    struct htp_ops_context * octx = mmctx->octx;
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_weights      = kparams->n_weights;
    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = octx->src[n_weights];


    struct htp_thread_trace * tr = th->trace;

    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);

    const uint32_t n_as = src0->ne[2];

    const uint32_t * matrix_row_counts = mmctx->matrix_row_counts;
    const struct mmid_row_mapping * matrix_rows = mmctx->matrix_rows;

    const size_t act_stride = mmctx->vtcm_act_stride;

    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    uint8_t * restrict act_data = mmctx->vtcm_act;

    for (uint32_t cur_a = 0; cur_a < n_as; ++cur_a) {
        const int32_t cne1 = matrix_row_counts[cur_a];
        if (cne1 == 0) continue;

        for (uint32_t p = 0; p < n_weights; ++p) {
            const struct htp_tensor * restrict src_w = octx->src[p];
            const struct htp_tensor * restrict dst   = octx->dsts[p];
            if (!src_w || !dst) continue;
            dma_queue * dma_q = th->dma_q;

            const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
            const float * exp_scale = mmctx->vtcm_scales[p] ? (mmctx->vtcm_scales[p] + (size_t) cur_a * mmctx->scales_exp_stride[p]) : NULL;
            const uint32_t w_scale_ct_stride = mmctx->scales_ct_stride[p];
            const hvx_tiled_store_row_fn_t store_row = exp_scale
                ? resolve_hvx_tiled_store_row_scaled_fn(dst_elem_size, mmctx->scales_scalar_exp[p] != 0)
                : resolve_hvx_tiled_store_row_fn(dst_elem_size, false, sizeof(float));
            const uint32_t ne01 = src_w->ne[1];
            uint32_t start_row = 0;
            uint32_t end_row   = ne01;
            if (octx->ctx->mdev.count > 1) {
                const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(ne01, 32, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
                start_row = range.start;
                end_row   = range.start + range.count;
            }

            const uint32_t nrows = end_row - start_row;
            uint32_t src0_nrows_per_hvx = fastdiv(nrows + nth - 1, &octx->n_hvx_div);
            src0_nrows_per_hvx = hex_round_up(src0_nrows_per_hvx, 32);

            const uint32_t src0_start_row = start_row + src0_nrows_per_hvx * ith;
            const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, end_row);
            if (src0_start_row >= src0_end_row) continue;

            const dma_addr_t src0_row = src_w->data + (dma_addr_t) cur_a * src_w->nb[2];

            const uint32_t tile_size = kparams->tile_size;
            const uint32_t aligned_tile_size = kparams->aligned_tile_size;
            const uint32_t n_k_tiles_w = src_w->ne[0] / htp_tensor_get_tile_k(src_w->type);
            const uint32_t tile_row_stride = n_k_tiles_w * tile_size;
            const uint32_t tile_row_transfer_size_aligned = n_k_tiles_w * aligned_tile_size;

            const uint32_t ct_start = src0_start_row / 32;
            const uint32_t ct_end   = (src0_end_row + 31) / 32;

            if ((uint32_t) cne1 <= 16u) {
                const uint32_t cnt = (uint32_t) cne1;
                uint32_t w_depth = 1u;
                while ((w_depth << 1) <= n_prefetch && (w_depth << 1) * cnt <= 32u) {
                    w_depth <<= 1;
                }

                uint32_t stores_before_w[HTP_MM_MAX_PREFETCH] = {0};
                uint32_t push_ct = ct_start;
                for (uint32_t d = 0; d < w_depth && push_ct < ct_end; d++, push_ct++) {
                    dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + (size_t) d * tile_row_transfer_size_aligned,
                                   src0_row + (dma_addr_t) push_ct * tile_row_stride),
                                   aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
                }

                for (uint32_t ct = ct_start; ct < ct_end; ct++) {
                    const uint32_t slot = (ct - ct_start) & (w_depth - 1u);
                    for (uint32_t s = 0; s < stores_before_w[slot]; ++s) {
                        dma_queue_pop(dma_q);
                    }
                    stores_before_w[slot] = 0;

                    const uint8_t * w_tile = (const uint8_t *) dma_queue_pop(dma_q).dst;
                    const float * w_scale_ptr = exp_scale ? (exp_scale + (size_t) ct * w_scale_ct_stride) : NULL;

                    int valid_rows = (int) dst->ne[0] - (int) (ct * 32);
                    valid_rows = MIN(32, MAX(0, valid_rows));
                    const size_t ct_dst_off = (size_t) ct * 32 * dst_elem_size;
                    const size_t row_bytes  = (size_t) valid_rows * dst_elem_size;
                    uint8_t * dst_slot      = vtcm_dst_ptr + (size_t) (slot * cnt) * 128;

                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
                    uint32_t r = 0;
                    for (; r + 1 < cnt; r += 2) {
                        const struct mmid_row_mapping rm_a = MMID_MATRIX_ROW(cur_a, r + 0);
                        const struct mmid_row_mapping rm_b = MMID_MATRIX_ROW(cur_a, r + 1);
                        const uint32_t ir1_a = fastmodulo(rm_a.i1, act->ne[1], &mmctx->mm_div_ne11);
                        const uint32_t ir1_b = fastmodulo(rm_b.i1, act->ne[1], &mmctx->mm_div_ne11);
                        const uint8_t * restrict act_a = act_data + (size_t) (ir1_a + (uint32_t) rm_a.i2 * act->ne[1]) * act_stride;
                        const uint8_t * restrict act_b = act_data + (size_t) (ir1_b + (uint32_t) rm_b.i2 * act->ne[1]) * act_stride;
                        mmctx->vec_dot_32x2(act->ne[0], dst_slot + (size_t) (r + 0) * 128, dst_slot + (size_t) (r + 1) * 128,
                                            w_tile, act_a, act_b, valid_rows, w_scale_ptr, w_scale_ptr, store_row);
                    }
                    for (; r < cnt; ++r) {
                        const struct mmid_row_mapping rm_a = MMID_MATRIX_ROW(cur_a, r);
                        const uint32_t ir1_a = fastmodulo(rm_a.i1, act->ne[1], &mmctx->mm_div_ne11);
                        const uint8_t * restrict act_a = act_data + (size_t) (ir1_a + (uint32_t) rm_a.i2 * act->ne[1]) * act_stride;
                        mmctx->vec_dot_32x1(act->ne[0], dst_slot + (size_t) r * 128, w_tile, act_a, valid_rows, w_scale_ptr, store_row);
                    }
                    for (uint32_t s = 0; s < cnt; ++s) {
                        const struct mmid_row_mapping rm_s = MMID_MATRIX_ROW(cur_a, s);
                        const dma_addr_t dst_addr = dst->data + (dma_addr_t) rm_s.i1 * dst->nb[1] + (dma_addr_t) rm_s.i2 * dst->nb[2] + ct_dst_off;
                        dma_queue_push(dma_q, dma_make_data(dst_addr, dst_slot + (size_t) s * 128), row_bytes, row_bytes, row_bytes, 1);
                    }
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

                    if (push_ct < ct_end) {
                        dma_queue_push(dma_q, dma_make_data(w_tile, src0_row + (dma_addr_t) push_ct * tile_row_stride),
                                       aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
                        stores_before_w[slot] = cnt;
                        push_ct++;
                    }
                }
                dma_queue_flush(dma_q);
                continue;
            }

            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) ct_start * tile_row_stride),
                           aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
            bool next_ready = false;

            for (uint32_t ct = ct_start; ct < ct_end; ct++) {
                const uint8_t * w_tile = next_ready
                    ? (vtcm_src0_ptr + (size_t) ((ct - ct_start) & 1u) * tile_row_transfer_size_aligned)
                    : (const uint8_t *) dma_queue_pop(dma_q).dst;
                next_ready = false;
                if (ct + 1 < ct_end) {
                    uint8_t * next_slot = vtcm_src0_ptr + (size_t) ((ct + 1 - ct_start) & 1u) * tile_row_transfer_size_aligned;
                    dma_queue_push(dma_q, dma_make_data(next_slot, src0_row + (dma_addr_t) (ct + 1) * tile_row_stride),
                                   aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
                }
                const float * w_scale_ptr = exp_scale ? (exp_scale + (size_t) ct * w_scale_ct_stride) : NULL;

                int valid_rows = (int)dst->ne[0] - (int)(ct * 32);
                valid_rows = MIN(32, MAX(0, valid_rows));
                const size_t ct_dst_off = (size_t) ct * 32 * dst_elem_size;
                const size_t row_bytes  = (size_t) valid_rows * dst_elem_size;

                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
                for (uint32_t cid0 = 0; cid0 < (uint32_t) cne1; cid0 += 32) {
                    const uint32_t cnt = MIN(32u, (uint32_t) cne1 - cid0);
                    uint32_t r = 0;
                    for (; r + 1 < cnt; r += 2) {
                        const struct mmid_row_mapping rm_a = MMID_MATRIX_ROW(cur_a, cid0 + r + 0);
                        const struct mmid_row_mapping rm_b = MMID_MATRIX_ROW(cur_a, cid0 + r + 1);
                        const uint32_t ir1_a = fastmodulo(rm_a.i1, act->ne[1], &mmctx->mm_div_ne11);
                        const uint32_t ir1_b = fastmodulo(rm_b.i1, act->ne[1], &mmctx->mm_div_ne11);
                        const uint8_t * restrict act_a = act_data + (size_t) (ir1_a + (uint32_t) rm_a.i2 * act->ne[1]) * act_stride;
                        const uint8_t * restrict act_b = act_data + (size_t) (ir1_b + (uint32_t) rm_b.i2 * act->ne[1]) * act_stride;
                        mmctx->vec_dot_32x2(act->ne[0], vtcm_dst_ptr + (size_t) (r + 0) * 128, vtcm_dst_ptr + (size_t) (r + 1) * 128,
                                            w_tile, act_a, act_b, valid_rows, w_scale_ptr, w_scale_ptr, store_row);
                    }
                    for (; r < cnt; ++r) {
                        struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, cid0 + r);
                        const int rm1 = row_mapping.i1;
                        const int rm2 = row_mapping.i2;
                        const uint32_t ir1 = fastmodulo(rm1, act->ne[1], &mmctx->mm_div_ne11);
                        const uint8_t * restrict act_col = (const uint8_t *) (act_data + (ir1 + rm2 * act->ne[1]) * act_stride);
                        mmctx->vec_dot_32x1(act->ne[0], vtcm_dst_ptr + (size_t) r * 128, w_tile, act_col, valid_rows, w_scale_ptr, store_row);
                    }
                    for (uint32_t s = 0; s < cnt; ++s) {
                        struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, cid0 + s);
                        const dma_addr_t dst_addr = dst->data + (dma_addr_t) row_mapping.i1 * dst->nb[1] + (dma_addr_t) row_mapping.i2 * dst->nb[2] + ct_dst_off;
                        dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr + (size_t) s * 128), row_bytes, row_bytes, row_bytes, 1);
                    }
                    dma_queue_flush(dma_q);
                    if (ct + 1 < ct_end) {
                        next_ready = true;
                    }
                }
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);
            }
        }
    }
}

static int hvx_mm_init_tiled_vec_dot(struct htp_mm_context * mmctx, enum htp_data_type type, uint32_t ne00) {
    const bool packed = htp_mm_hvx_use_packed_tiles(type, ne00);
    mmctx->vec_dot_32x3 = NULL;
    mmctx->vec_dot_32x4 = NULL;
    switch (type) {
        case HTP_TYPE_Q4_0:
            mmctx->type         = "q4_0_tiled-f32";
            mmctx->vec_dot_32x1 = packed ? tiled_vec_dot_q4_0_32x1_packed : tiled_vec_dot_q4_0_32x1;
            mmctx->vec_dot_32x2 = packed ? tiled_vec_dot_q4_0_32x2_packed : tiled_vec_dot_q4_0_32x2;
            mmctx->vec_dot_32x3 = packed ? NULL : tiled_vec_dot_q4_0_32x3;
            mmctx->vec_dot_32x4 = packed ? NULL : tiled_vec_dot_q4_0_32x4;
            return 0;
        case HTP_TYPE_Q4_1:
        case HTP_TYPE_Q4_K:
            mmctx->type         = "q4_1_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q4_1_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q4_1_32x2;
            return 0;
        case HTP_TYPE_Q8_0:
            mmctx->type         = "q8_0_tiled-f32";
            mmctx->vec_dot_32x1 = packed ? tiled_vec_dot_q8_0_32x1_packed : tiled_vec_dot_q8_0_32x1;
            mmctx->vec_dot_32x2 = packed ? tiled_vec_dot_q8_0_32x2_packed : tiled_vec_dot_q8_0_32x2;
            return 0;
        case HTP_TYPE_Q5_0:
            mmctx->type         = "q5_0_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q5_0_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q5_0_32x2;
            return 0;
        case HTP_TYPE_Q5_1:
        case HTP_TYPE_Q5_K:
            mmctx->type         = "q5_k_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q5_k_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q5_k_32x2;
            return 0;
        case HTP_TYPE_Q6_K:
            mmctx->type         = "q6_k_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q6_k_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q6_k_32x2;
            return 0;
        case HTP_TYPE_Q3_K:
            mmctx->type         = "q3_k_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q3_k_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q3_k_32x2;
            return 0;
        case HTP_TYPE_Q2_K:
            mmctx->type         = "q2_k_tiled-f32";
            mmctx->vec_dot_32x1 = packed ? tiled_vec_dot_q2_k_32x1_packed : tiled_vec_dot_q2_k_32x1;
            mmctx->vec_dot_32x2 = packed ? tiled_vec_dot_q2_k_32x2_packed : tiled_vec_dot_q2_k_32x2;
            mmctx->vec_dot_32x3 = packed ? tiled_vec_dot_q2_k_32x3_packed : NULL;
            mmctx->vec_dot_32x4 = packed ? tiled_vec_dot_q2_k_32x4_packed : NULL;
            return 0;
        case HTP_TYPE_Q2_0:
            mmctx->type         = "q2_0_tiled-f32";
            mmctx->vec_dot_32x1 = packed ? tiled_vec_dot_q2_0_32x1_packed : tiled_vec_dot_q2_0_32x1;
            mmctx->vec_dot_32x2 = packed ? tiled_vec_dot_q2_0_32x2_packed : tiled_vec_dot_q2_0_32x2;
            mmctx->vec_dot_32x3 = packed ? tiled_vec_dot_q2_0_32x3_packed : tiled_vec_dot_q2_0_32x3;
            mmctx->vec_dot_32x4 = packed ? tiled_vec_dot_q2_0_32x4_packed : tiled_vec_dot_q2_0_32x4;
            return 0;
        case HTP_TYPE_PTQ1_0:
            mmctx->type         = "ptq1_0_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_ptq1_0_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_ptq1_0_32x2;
            mmctx->vec_dot_32x3 = tiled_vec_dot_ptq1_0_32x3;
            mmctx->vec_dot_32x4 = tiled_vec_dot_ptq1_0_32x4;
            return 0;
        case HTP_TYPE_IQ4_NL:
        case HTP_TYPE_IQ4_XS:
            mmctx->type         = "iq4nl_tiled-f32";
            mmctx->vec_dot_32x1 = packed ? tiled_vec_dot_iq4nl_32x1_packed : tiled_vec_dot_iq4nl_32x1;
            mmctx->vec_dot_32x2 = packed ? tiled_vec_dot_iq4nl_32x2_packed : tiled_vec_dot_iq4nl_32x2;
            return 0;
        case HTP_TYPE_IQ2_XS:
            mmctx->type         = "iq2_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_iq2_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_iq2_32x2;
            return 0;
        case HTP_TYPE_IQ1_S:
            mmctx->type         = "iq1_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_iq1_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_iq1_32x2;
            return 0;
        case HTP_TYPE_IQ3_XXS:
            mmctx->type         = "iq3xxs_tiled-f32";
            mmctx->vec_dot_32x1 = packed ? tiled_vec_dot_iq3xxs_32x1_packed : tiled_vec_dot_iq3xxs_32x1;
            mmctx->vec_dot_32x2 = packed ? tiled_vec_dot_iq3xxs_32x2_packed : tiled_vec_dot_iq3xxs_32x2;
            return 0;
        case HTP_TYPE_IQ3_S:
            mmctx->type         = "iq3s_tiled-f32";
            mmctx->vec_dot_32x1 = packed ? tiled_vec_dot_iq3s_32x1_packed : tiled_vec_dot_iq3s_32x1;
            mmctx->vec_dot_32x2 = packed ? tiled_vec_dot_iq3s_32x2_packed : tiled_vec_dot_iq3s_32x2;
            return 0;
        case HTP_TYPE_IQ2_XXS:
            mmctx->type         = "iq2xxs_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_iq2xxs_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_iq2xxs_32x2;
            return 0;
        case HTP_TYPE_MXFP4:
            mmctx->type         = "mxfp4_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_mxfp4_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_mxfp4_32x2;
            return 0;
        case HTP_TYPE_NVFP4:
            mmctx->type         = "nvfp4_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_nvfp4_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_nvfp4_32x2;
            return 0;
        case HTP_TYPE_F8_E4M3:
            mmctx->type         = "f8_e4m3_tiled-f16";
            mmctx->vec_dot_32x1 = tiled_vec_dot_f8_e4m3_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_f8_e4m3_32x2;
            return 0;
        case HTP_TYPE_Q1_0:
            mmctx->type         = "q1_0_tiled-f32";
            mmctx->vec_dot_32x1 = packed ? tiled_vec_dot_q1_0_32x1_packed : tiled_vec_dot_q1_0_32x1;
            mmctx->vec_dot_32x2 = packed ? tiled_vec_dot_q1_0_32x2_packed : tiled_vec_dot_q1_0_32x2;
            mmctx->vec_dot_32x3 = packed ? tiled_vec_dot_q1_0_32x3_packed : NULL;
#if __HVX_ARCH__ >= 85
            mmctx->vec_dot_32x4 = packed ? tiled_vec_dot_q1_0_32x4_packed : NULL;
#endif
            return 0;
        case HTP_TYPE_F16:
            mmctx->type         = "f16_tiled-f16";
            mmctx->vec_dot_32x1 = tiled_vec_dot_f16_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_f16_32x2;
            return 0;
        default:
            return -1;
    }
}

int hvx_mm_matmul(struct htp_ops_context * octx) {
    htp_matmul_tensors_preamble;

    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    struct htp_mm_context mmctx_struct = {0};
    struct htp_mm_context * mmctx = &mmctx_struct;
    mmctx->octx = octx;
    mmctx->act = act;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;

    const uint32_t src0_nrows = ne01;
    const uint32_t act_nrows  = ne11 * ne12 * ne13;
    mmctx->act_nrows = act_nrows;

    uint32_t src0_row_start = 0;
    uint32_t src0_row_end   = src0_nrows;

    const size_t act_elem_size  = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const size_t dst_elem_size  = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const size_t bias_elem_size = (bias && bias->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(src0_nrows, 32, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        src0_row_start = range.start;
        src0_row_end   = range.start + range.count;
    }

    if (src0_row_start >= src0_row_end) {
        return HTP_STATUS_OK;
    }

    const uint32_t nrows = src0_row_end - src0_row_start;
    mmctx->src0_row_start = src0_row_start;
    mmctx->src0_row_end   = src0_row_end;

    const bool is_tiled = htp_tensor_is_tiled(src0);

    // Compute src0_nrows_per_hvx
    mmctx->src0_nrows_per_hvx = fastdiv(nrows + octx->n_hvx - 1, &octx->n_hvx_div);
    if (is_tiled) {
        mmctx->src0_nrows_per_hvx = hex_round_up(mmctx->src0_nrows_per_hvx, 32);
    } else {
        mmctx->src0_nrows_per_hvx += (mmctx->src0_nrows_per_hvx & 1); // round up to even
    }

    const size_t src0_row_size = nb01;
    const size_t dst_row_size  = (size_t) ne0 * sizeof(float);
    const size_t act_row_size  = kparams->act_row_size;

    const size_t src0_row_size_padded = hex_round_up(src0_row_size, 128);

    work_queue_func_t quant_task_func;
    work_queue_func_t matmul_task_func;
    uint32_t n_quant_tasks = 1;
    const bool is_batched = (ne12 > 1 || ne13 > 1 || ne02 > 1 || ne03 > 1);
    if (is_batched) {
        matmul_task_func = is_tiled ? hvx_mm_4d_tiled : hvx_mm_4d_flat;
    } else if (act_nrows > 1) {
        matmul_task_func = is_tiled ? hvx_mm_2d_tiled : hvx_mm_2d_flat;
    } else {
        matmul_task_func = is_tiled ? hvx_mv_2d_tiled : hvx_mv_2d_flat;
    }

    const struct htp_tensor * scale = ((kparams->scale_mask & 1) != 0)
        ? ((octx->op == HTP_OP_MUL_MAT_ADD) ? octx->src[3] : octx->src[2])
        : NULL;
    const bool use_mv = !is_batched && act_nrows == 1;
    if (scale && !use_mv) {
        mmctx->store_row = resolve_hvx_tiled_store_row_scaled_fn(dst_elem_size, false);
    } else {
        mmctx->store_row = resolve_hvx_tiled_store_row_fn(dst_elem_size, bias != NULL && !is_batched, bias_elem_size);
    }
    mmctx->flat_store_1x1 = resolve_hvx_flat_store_1x1_fn(dst_elem_size);
    mmctx->flat_store_2x1 = resolve_hvx_flat_store_2x1_fn(dst_elem_size);

    bool need_quant = true;

    switch (kparams->kernel_type) {
        case HTP_MM_KERNEL_HVX_F16_F16_VTCM:
            quant_task_func        = (act->type == HTP_TYPE_F32) ? quantize_f32_f16 : quantize_f16_f16;
            need_quant             = (act->type == HTP_TYPE_F32);
            mmctx->type            = (act->type == HTP_TYPE_F32) ? "f32-f16" : "f16-f16";
            mmctx->vec_dot_1x1     = flat_vec_dot_f16_f16_aa_1x1;
            mmctx->vec_dot_2x1     = flat_vec_dot_f16_f16_aa_2x1;
            mmctx->vec_dot_2x2     = flat_vec_dot_f16_f16_aa_2x2;
            break;

        case HTP_MM_KERNEL_HVX_F32_F32_VTCM:
            quant_task_func        = (act->type == HTP_TYPE_F16) ? quantize_f16_f32 : NULL;
            need_quant             = (act->type == HTP_TYPE_F16);
            n_quant_tasks          = need_quant ? MIN(act_nrows, octx->n_hvx) : 1;
            mmctx->type            = "f32-f32";
            mmctx->vec_dot_1x1     = flat_vec_dot_f32_f32_aa_1x1;
            mmctx->vec_dot_2x1     = flat_vec_dot_f32_f32_aa_2x1;
            mmctx->vec_dot_2x2     = flat_vec_dot_f32_f32_aa_2x2;
            break;

        case HTP_MM_KERNEL_HVX_BF16_F32_VTCM:
            quant_task_func        = (act->type == HTP_TYPE_F16) ? quantize_f16_f32 : NULL;
            need_quant             = (act->type == HTP_TYPE_F16);
            n_quant_tasks          = need_quant ? MIN(act_nrows, octx->n_hvx) : 1;
            mmctx->type            = "bf16-f32";
            mmctx->vec_dot_1x1     = flat_vec_dot_bf16_f32_aa_1x1;
            mmctx->vec_dot_2x1     = flat_vec_dot_bf16_f32_aa_2x1;
            mmctx->vec_dot_2x2     = flat_vec_dot_bf16_f32_aa_2x2;
            break;

        case HTP_MM_KERNEL_HVX_QUANT_BLOCK:
        case HTP_MM_KERNEL_HVX_QUANT_ROW:
        default: {
            if (hvx_mm_init_tiled_vec_dot(mmctx, src0->type, ne00) != 0) {
                return HTP_STATUS_NO_SUPPORT;
            }

            if ((src0->type == HTP_TYPE_F16 || src0->type == HTP_TYPE_F8_E4M3) && act->type == HTP_TYPE_F16) {
                need_quant      = false;
                quant_task_func = NULL;
                break;
            }

            const uint32_t qk = HTP_MM_ACT_BLOCK_K;
            const uint32_t nb = (ne10 + qk - 1) / qk;
            const uint32_t total_nb = act_nrows * nb;

            if (act_nrows < octx->n_hvx && !is_batched) {
                n_quant_tasks = MIN(total_nb, octx->n_hvx);
                quant_task_func = htp_mm_act_quant_block_func(src0->type, act->type);
                for (uint32_t ith = 0; ith < n_quant_tasks; ++ith) {
                    uint32_t ib_first = (total_nb * ith) / n_quant_tasks;
                    uint32_t ib_last  = (total_nb * (ith + 1)) / n_quant_tasks;
                    mmctx->quant_ib_first[ith] = ib_first;
                    mmctx->quant_ib_last[ith]  = ib_last;
                    mmctx->quant_r[ith]        = ib_first / nb;
                    mmctx->quant_c[ith]        = ib_first % nb;
                }
            } else {
                n_quant_tasks = MIN(act_nrows, octx->n_hvx);
                quant_task_func = htp_mm_act_quant_row_func(src0->type, act->type);
            }
            break;
        }
    }

    htp_mm_act_preop_init(&mmctx->preop, octx, kparams, (uint32_t) act_elem_size, ne10, ne10, 0u);

    const uint32_t m_chunk = (kparams->m_chunk > 0 && (uint32_t) kparams->m_chunk < act_nrows)
                           ? (uint32_t) kparams->m_chunk : act_nrows;
    const uint32_t m_layout_rows = m_chunk;

    struct htp_mm_hvx_vtcm_layout L;
    htp_mm_hvx_vtcm_layout_build_ex(&L, kparams->kernel_type, src0->type, ne10, m_layout_rows, octx->n_hvx,
                                    dst_row_size, src0_row_size, act_elem_size, bias ? bias->nb[1] : 0,
                                    (size_t) kparams->vtcm_scale_size, mmctx->preop.vtcm_norm_bytes,
                                    mmctx->preop.aux_elem_size, kparams->n_prefetch, false, false);

    mmctx->vtcm_act_size_per_hvx  = L.act_bytes;
    mmctx->vtcm_src0_size_per_hvx = fastdiv(L.src0_bytes, &octx->n_hvx_div);
    mmctx->vtcm_dst_size_per_hvx  = fastdiv(L.dst_bytes, &octx->n_hvx_div);

    const size_t vtcm_size = L.total_bytes;

    FARF(HIGH, "matmul-%s : src0-vtcm-size %zu act-vtcm-size %zu dst-vtcm-size %zu (%zu)\n", mmctx->type,
         L.src0_bytes, L.act_bytes, L.dst_bytes, vtcm_size);

    FARF(HIGH, "matmul-%s : %ux%ux%ux%u * %ux%ux%ux%u-> %ux%ux%ux%u (0x%p, 0x%p, 0x%p)\n", mmctx->type, src0->ne[0],
         src0->ne[1], src0->ne[2], src0->ne[3], act->ne[0], act->ne[1], act->ne[2], act->ne[3], dst->ne[0],
         dst->ne[1], dst->ne[2], dst->ne[3], src0->data, act->data, dst->data);

    if (octx->ctx->vtcm_size < vtcm_size) {
        FARF(ERROR, "matmul-%s : current VTCM reservation %zu is too small, needed %zu\n", mmctx->type,
             octx->ctx->vtcm_size, vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    mmctx->vtcm_act      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act);
    mmctx->vtcm_src0     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    mmctx->vtcm_bias     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_bias);
    mmctx->vtcm_scale    = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_scale, scale != NULL);
    mmctx->vtcm_dst      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);
    mmctx->vtcm_act_raw  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act_raw);
    mmctx->vtcm_gate_raw = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_gate_raw, mmctx->preop.norm_gate != NULL);
    hvx_mm_iq2xxs_lut_init(base, &L);

    if (scale) {
        const uint32_t smode = htp_mm_scale_mode_get(kparams->scale_mode, 0);
        const bool per_ch = htp_mm_scale_is_per_channel(smode);
        const size_t scale_bytes = per_ch ? ((size_t) ne01 * sizeof(float)) : sizeof(float);
        mmctx->scale_ct_stride = per_ch ? 32u : 0u;
        htp_mm_load_scale(octx->ctx->dma[0], mmctx->vtcm_scale, scale->data, scale_bytes, !per_ch);
    }
    htp_mm_act_preop_load(&mmctx->preop, octx->ctx->dma[0],
                          VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_norm, mmctx->preop.norm_w != NULL),
                          mmctx->vtcm_src0);
    if (mmctx->preop.aux_elem_size != 0u) {
        mmctx->vtcm_gate_raw_stride = hex_round_up((size_t) ne10 * mmctx->preop.aux_elem_size, 128);
    }

    mmctx->vtcm_src0_stride = src0_row_size_padded;
    mmctx->vtcm_act_stride  = act_row_size;
    if (kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK || kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW) {
        mmctx->vtcm_act_raw_stride = htp_mm_act_raw_row_size(ne10, act_elem_size);
    } else if (kparams->kernel_type == HTP_MM_KERNEL_HVX_F16_F16_VTCM ||
               ((kparams->kernel_type == HTP_MM_KERNEL_HVX_F32_F32_VTCM ||
                 kparams->kernel_type == HTP_MM_KERNEL_HVX_BF16_F32_VTCM) &&
                act_elem_size == sizeof(__fp16))) {
        mmctx->vtcm_act_raw_stride = hex_round_up(ne10 * act_elem_size, 128);
    } else {
        mmctx->vtcm_act_raw_stride = 0;
    }

    if (matmul_task_func == hvx_mm_2d_flat && kparams->kernel_type == HTP_MM_KERNEL_HVX_F32_F32_VTCM && nrows == ne01 &&
        ne00 <= 32 && ne01 >= 64 && nb01 == ne00 * sizeof(float) && !bias && !scale) {
        const bool     narrow_f16 = (dst->type == HTP_TYPE_F16 && act->type == HTP_TYPE_F16);
        const uint32_t nblk       = narrow_f16 ? ((ne01 + 63) / 64) : ((ne01 + 31) / 32);
        const size_t   raw_bytes  = hex_round_up((size_t) ne01 * nb01, 128);
        const size_t   cols_bytes = (size_t) nblk * ne00 * 128;
        mmctx->narrow_dst_stride  = hex_round_up((size_t) ne01 * dst_elem_size, 128);
        mmctx->narrow_is_f16      = narrow_f16;

        const size_t off = hex_round_up(vtcm_size, 128);
        if (off + raw_bytes + 128 + cols_bytes + 4 * mmctx->narrow_dst_stride * octx->n_hvx <= octx->ctx->vtcm_size) {
            mmctx->vtcm_narrow_raw = base + off;
            mmctx->vtcm_narrow     = mmctx->vtcm_narrow_raw + raw_bytes + 128; // the last row is loaded as a whole vector
            mmctx->vtcm_narrow_dst = mmctx->vtcm_narrow + cols_bytes;

            dma_sync_read(octx->ctx->dma[0], mmctx->vtcm_narrow_raw, src0->data, (size_t) ne01 * nb01);
            work_queue_run(octx->ctx->hvx_queue, hvx_mm_2d_flat_narrow_transpose, mmctx, MIN(nblk, octx->n_hvx));
            matmul_task_func = hvx_mm_2d_flat_narrow;
        }
    }

    if (matmul_task_func == hvx_mm_2d_flat && kparams->kernel_type == HTP_MM_KERNEL_HVX_F32_F32_VTCM) {
        const size_t need_per_hvx = 8u * src0_row_size_padded;
        if (mmctx->vtcm_src0_size_per_hvx >= need_per_hvx) {
            mmctx->vtcm_flat4_src0         = mmctx->vtcm_src0;
            mmctx->vtcm_flat4_src0_per_hvx = mmctx->vtcm_src0_size_per_hvx;
        } else {
            const size_t off = hex_round_up(vtcm_size, 128);
            if (off + need_per_hvx * octx->n_hvx <= octx->ctx->vtcm_size) {
                mmctx->vtcm_flat4_src0         = base + off;
                mmctx->vtcm_flat4_src0_per_hvx = need_per_hvx;
            }
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    if (kparams->m_chunk > 0 && (uint32_t) kparams->m_chunk < act_nrows) {
        for (uint32_t m_start = 0; m_start < act_nrows; m_start += m_chunk) {
            const uint32_t cur_m_rows = MIN(act_nrows - m_start, m_chunk);
            mmctx->cur_m_start = m_start;
            mmctx->cur_m_rows  = cur_m_rows;

            if (need_quant) {
                hvx_mm_transfer_act(octx, kparams, act, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, m_start, cur_m_rows);
                hvx_mm_prep_norm(octx, kparams, mmctx, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, m_start, cur_m_rows);

                const uint32_t qk = HTP_MM_ACT_BLOCK_K;
                const uint32_t nb = (ne10 + qk - 1) / qk;
                const uint32_t total_nb = cur_m_rows * nb;
                uint32_t quant_tasks;
                work_queue_func_t q_func;
                if (cur_m_rows < octx->n_hvx && (kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK || kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW)) {
                    quant_tasks = MIN(total_nb, octx->n_hvx);
                    q_func = htp_mm_act_quant_block_func(src0->type, act->type);
                    for (uint32_t ith = 0; ith < quant_tasks; ++ith) {
                        uint32_t ib_first = (total_nb * ith) / quant_tasks;
                        uint32_t ib_last  = (total_nb * (ith + 1)) / quant_tasks;
                        mmctx->quant_ib_first[ith] = ib_first;
                        mmctx->quant_ib_last[ith]  = ib_last;
                        mmctx->quant_r[ith]        = ib_first / nb;
                        mmctx->quant_c[ith]        = ib_first % nb;
                    }
                } else {
                    quant_tasks = MIN(cur_m_rows, octx->n_hvx);
                    q_func = quant_task_func;
                    mmctx->n_quant_rows_per_hvx = (cur_m_rows + quant_tasks - 1) / quant_tasks;
                }
                mmctx->n_quant_tasks = quant_tasks;
                work_queue_run(octx->ctx->hvx_queue, q_func, mmctx, quant_tasks);
            } else {
                hvx_mm_transfer_act(octx, kparams, act, mmctx->vtcm_act, mmctx->vtcm_act_stride, m_start, cur_m_rows);
                hvx_mm_prep_norm(octx, kparams, mmctx, mmctx->vtcm_act, mmctx->vtcm_act_stride, m_start, cur_m_rows);
            }

            work_queue_run(octx->ctx->hvx_queue, matmul_task_func, mmctx, octx->n_hvx);
        }
    } else {
        mmctx->cur_m_start = 0;
        mmctx->cur_m_rows  = act_nrows;

        if (need_quant) {
            hvx_mm_transfer_act(octx, kparams, act, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, 0, act_nrows);
            hvx_mm_prep_norm(octx, kparams, mmctx, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, 0, act_nrows);
            mmctx->n_quant_rows_per_hvx = (act_nrows + n_quant_tasks - 1) / n_quant_tasks;
            mmctx->n_quant_tasks = n_quant_tasks;
            work_queue_run(octx->ctx->hvx_queue, quant_task_func, mmctx, n_quant_tasks);
        } else {
            hvx_mm_transfer_act(octx, kparams, act, mmctx->vtcm_act, mmctx->vtcm_act_stride, 0, act_nrows);
            hvx_mm_prep_norm(octx, kparams, mmctx, mmctx->vtcm_act, mmctx->vtcm_act_stride, 0, act_nrows);
        }

        work_queue_run(octx->ctx->hvx_queue, matmul_task_func, mmctx, octx->n_hvx);
    }

    return HTP_STATUS_OK;
}

static int hvx_mm_matmul_id_impl(
    struct htp_ops_context * octx,
    struct htp_mm_context * mmctx,
    work_queue_func_t hvx_mmid_task_func
) {
    htp_matmul_tensors_preamble;
    const struct htp_tensor * restrict __attribute__((unused)) ids = octx->src[2];
    const uint32_t src0_row_size_padded = mmctx->src0_row_size_padded;
    const uint32_t act_nrows            = mmctx->act_nrows;

    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const size_t src0_row_size = nb01;

    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (ne10 + qk - 1) / qk;
    const uint32_t total_nb = act_nrows * nb;

    work_queue_func_t quant_task_func;
    uint32_t n_quant_tasks = 1;
    if (act_nrows < octx->n_hvx) {
        n_quant_tasks = MIN(total_nb, octx->n_hvx);
        quant_task_func = htp_mm_act_quant_block_func(src0->type, act->type);
        for (uint32_t ith = 0; ith < n_quant_tasks; ++ith) {
            uint32_t ib_first = (total_nb * ith) / n_quant_tasks;
            uint32_t ib_last  = (total_nb * (ith + 1)) / n_quant_tasks;
            mmctx->quant_ib_first[ith] = ib_first;
            mmctx->quant_ib_last[ith]  = ib_last;
            mmctx->quant_r[ith]        = ib_first / nb;
            mmctx->quant_c[ith]        = ib_first % nb;
        }
    } else {
        n_quant_tasks = MIN(act_nrows, octx->n_hvx);
        quant_task_func = htp_mm_act_quant_row_func(src0->type, act->type);
    }
    const size_t act_row_size  = kparams->act_row_size;
    size_t act_elem_size = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    const size_t dst_row_size = (size_t) ne0 * sizeof(float);
    struct htp_mm_hvx_vtcm_layout L;
    htp_mm_hvx_vtcm_layout_build_ex(&L, kparams->kernel_type, src0->type, ne10, act_nrows, octx->n_hvx,
                                    dst_row_size, src0_row_size, act_elem_size, 0,
                                    (size_t) kparams->vtcm_scale_size, 0, 0, kparams->n_prefetch, true, false);

    const size_t vtcm_size = L.total_bytes;

    FARF(HIGH, "matmul-id-%s : src0-spad-size %zu act-spad-size %zu bias-spad-size 0 dst-spad-size %zu (%zu)\n", mmctx->type,
         L.src0_bytes, L.act_bytes, L.dst_bytes, vtcm_size);

    FARF(HIGH, "matmul-id-%s : %ux%ux%ux%u * %ux%ux%ux%u (%ux%ux%ux%u) -> %ux%ux%ux%u (0x%p, 0x%p, 0x%p)\n", mmctx->type,
         src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], act->ne[0], act->ne[1], act->ne[2], act->ne[3],
         ids->ne[0], ids->ne[1], ids->ne[2], ids->ne[3], dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3], src0->data,
         act->data, dst->data);

    // Make sure the reserved vtcm size is sufficient
    if (octx->ctx->vtcm_size < vtcm_size) {
        FARF(ERROR, "matmul-id-%s : current VTCM reservation %zu is too small, needed %zu\n", mmctx->type, octx->ctx->vtcm_size, vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    const struct htp_tensor * scale = ((kparams->scale_mask & 1) != 0) ? octx->src[3] : NULL;

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    mmctx->vtcm_act      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act);
    mmctx->vtcm_src0     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    mmctx->vtcm_bias     = NULL;
    mmctx->vtcm_scale    = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_scale, scale != NULL);
    mmctx->vtcm_dst      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);
    mmctx->vtcm_act_raw  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act_raw);
    hvx_mm_iq2xxs_lut_init(base, &L);

    if (scale) {
        const uint32_t smode = htp_mm_scale_mode_get(kparams->scale_mode, 0);
        size_t scale_bytes = sizeof(float);
        bool splat_scalar = false;
        if (smode == HTP_MM_FUSED_SCALE_PER_TENSOR) {
            scale_bytes            = sizeof(float);
            splat_scalar           = true;
            mmctx->scale_ct_stride = 0;
            mmctx->scale_exp_stride = 0;
        } else if (smode == HTP_MM_FUSED_SCALE_PER_CHANNEL) {
            scale_bytes            = (size_t) ne01 * sizeof(float);
            mmctx->scale_ct_stride = 32;
            mmctx->scale_exp_stride = 0;
        } else if (smode == HTP_MM_FUSED_SCALE_PER_EXPERT) {
            scale_bytes            = (size_t) ne02 * sizeof(float);
            mmctx->scale_ct_stride = 0;
            mmctx->scale_exp_stride = 1;
        } else {
            scale_bytes            = (size_t) ne01 * ne02 * sizeof(float);
            mmctx->scale_ct_stride = 32;
            mmctx->scale_exp_stride = ne01;
        }
        htp_mm_load_scale(octx->ctx->dma[0], mmctx->vtcm_scale, scale->data, scale_bytes, splat_scalar);
    }

    mmctx->vtcm_src0_stride    = src0_row_size_padded;
    mmctx->vtcm_act_stride     = act_row_size;
    mmctx->vtcm_act_raw_stride = htp_mm_act_raw_row_size(ne10, act_elem_size);

    mmctx->vtcm_src0_size_per_hvx = fastdiv(L.src0_bytes, &octx->n_hvx_div);
    mmctx->vtcm_act_size_per_hvx  = L.act_bytes;
    mmctx->vtcm_dst_size_per_hvx  = fastdiv(L.dst_bytes, &octx->n_hvx_div);

    mmctx->cur_m_start = 0;
    mmctx->cur_m_rows  = act_nrows;

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    hvx_mm_transfer_act(octx, kparams, act, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, 0, act_nrows);

    mmctx->n_quant_rows_per_hvx = (act_nrows + n_quant_tasks - 1) / n_quant_tasks;
    mmctx->n_quant_tasks = n_quant_tasks;
    work_queue_run(octx->ctx->hvx_queue, quant_task_func, mmctx, n_quant_tasks);

    work_queue_run(octx->ctx->hvx_queue, hvx_mmid_task_func, mmctx, octx->n_hvx);

    return HTP_STATUS_OK;
}


int hvx_mm_matmul_id(struct htp_ops_context * octx, const struct htp_mmid_mapping * map) {
    htp_matmul_tensors_preamble;
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;

    const uint32_t src0_nrows = ne01;
    const uint32_t act_nrows  = ne11 * ne12 * ne13;

    uint32_t src0_row_start = 0;
    uint32_t src0_row_end   = src0_nrows;
    const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            src0_nrows, 32, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        src0_row_start = range.start;
        src0_row_end   = range.start + range.count;
    }

    if (src0_row_start >= src0_row_end) {
        return HTP_STATUS_OK;
    }

    struct htp_mm_context mmctx_struct = {0};
    struct htp_mm_context * mmctx = &mmctx_struct;
    mmctx->octx                 = octx;
    mmctx->act                  = act;
    mmctx->ids_data             = map->ids_data;
    mmctx->matrix_row_counts    = map->matrix_row_counts;
    mmctx->matrix_rows          = map->matrix_rows;
    mmctx->mapping_stride       = map->mapping_stride;
    mmctx->mm_div_ne11          = kparams->div_ne1;
    mmctx->src0_row_size_padded = hex_round_up(nb01, 128);
    mmctx->act_nrows            = act_nrows;
    mmctx->cur_m_start          = 0;
    mmctx->cur_m_rows           = act_nrows;

    const uint32_t nrows = src0_row_end - src0_row_start;
    mmctx->src0_row_start     = src0_row_start;
    mmctx->src0_row_end       = src0_row_end;
    mmctx->src0_nrows_per_hvx = fastdiv(nrows + octx->n_hvx - 1, &octx->n_hvx_div);
    mmctx->src0_nrows_per_hvx = hex_round_up(mmctx->src0_nrows_per_hvx, 32);

    const bool has_scale  = (kparams->scale_mask & 1) != 0 && octx->src[3] != NULL;
    const bool scalar_exp = has_scale && (htp_mm_scale_mode_get(kparams->scale_mode, 0) == HTP_MM_FUSED_SCALE_PER_EXPERT);
    mmctx->store_row = has_scale
        ? resolve_hvx_tiled_store_row_scaled_fn(dst_elem_size, scalar_exp)
        : resolve_hvx_tiled_store_row_fn(dst_elem_size, false, sizeof(float));

    if (hvx_mm_init_tiled_vec_dot(mmctx, src0->type, ne00) == 0) {
        return hvx_mm_matmul_id_impl(octx, mmctx, act_nrows > 1 ? hvx_mm_id_tiled : hvx_mv_id_tiled);
    }
    return HTP_STATUS_NO_SUPPORT;
}

static int hvx_mm_matmul_id_nx_impl(
    struct htp_ops_context * octx,
    struct htp_mm_context * mmctx,
    work_queue_func_t hvx_mmid_task_func
) {
    const uint32_t act_nrows            = mmctx->act_nrows;

    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_weights = kparams->n_weights;
    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = octx->src[n_weights];
    const size_t src0_row_size = src0->nb[1];

    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (act->ne[0] + qk - 1) / qk;
    const uint32_t total_nb = act_nrows * nb;

    work_queue_func_t quant_task_func;
    uint32_t n_quant_tasks = 1;
    if (act_nrows < octx->n_hvx) {
        n_quant_tasks = MIN(total_nb, octx->n_hvx);
        quant_task_func = htp_mm_act_quant_block_func(src0->type, act->type);
        for (uint32_t ith = 0; ith < n_quant_tasks; ++ith) {
            uint32_t ib_first = (total_nb * ith) / n_quant_tasks;
            uint32_t ib_last  = (total_nb * (ith + 1)) / n_quant_tasks;
            mmctx->quant_ib_first[ith] = ib_first;
            mmctx->quant_ib_last[ith]  = ib_last;
            mmctx->quant_r[ith]        = ib_first / nb;
            mmctx->quant_c[ith]        = ib_first % nb;
        }
    } else {
        n_quant_tasks = MIN(act_nrows, octx->n_hvx);
        quant_task_func = htp_mm_act_quant_row_func(src0->type, act->type);
    }
    const size_t act_row_size  = kparams->act_row_size;
    size_t act_elem_size = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    size_t max_dst_row_size = 0;
    for (uint32_t p = 0; p < n_weights; ++p) {
        if (octx->dsts[p]) {
            const size_t sz = (size_t) octx->dsts[p]->ne[0] * sizeof(float);
            if (sz > max_dst_row_size) max_dst_row_size = sz;
        }
    }
    struct htp_mm_hvx_vtcm_layout L;
    htp_mm_hvx_vtcm_layout_build_ex(&L, kparams->kernel_type, src0->type, act->ne[0], act_nrows, octx->n_hvx,
                                    max_dst_row_size, src0_row_size, act_elem_size, 0,
                                    (size_t) kparams->vtcm_scale_size, 0, 0, kparams->n_prefetch, true, false);

    const size_t vtcm_size = L.total_bytes;

    if (octx->ctx->vtcm_size < vtcm_size) {
        FARF(ERROR, "matmul-id-nx: current VTCM reservation %zu is too small, needed %zu\n",
             octx->ctx->vtcm_size, vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    mmctx->vtcm_src0     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    mmctx->vtcm_act      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act);
    mmctx->vtcm_dst      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);
    mmctx->vtcm_act_raw  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act_raw);
    hvx_mm_iq2xxs_lut_init(base, &L);

    if (kparams->scale_mask != 0) {
        size_t scale_off = L.off_scale;
        for (uint32_t p = 0; p < n_weights; ++p) {
            if (((kparams->scale_mask >> p) & 1u) == 0) {
                continue;
            }
            const struct htp_tensor * sc = octx->src[n_weights + 2 + p];
            const struct htp_tensor * sw = octx->src[p];
            if (!sc || !sw) {
                continue;
            }
            const uint32_t smode = htp_mm_scale_mode_get(kparams->scale_mode, p);
            size_t scale_bytes = sizeof(float);
            bool splat_scalar = false;
            if (smode == HTP_MM_FUSED_SCALE_PER_TENSOR) {
                scale_bytes                = sizeof(float);
                splat_scalar               = true;
                mmctx->scales_ct_stride[p] = 0;
                mmctx->scales_exp_stride[p] = 0;
                mmctx->scales_scalar_exp[p] = 0;
            } else if (smode == HTP_MM_FUSED_SCALE_PER_CHANNEL) {
                scale_bytes                = (size_t) sw->ne[1] * sizeof(float);
                mmctx->scales_ct_stride[p] = 32;
                mmctx->scales_exp_stride[p] = 0;
                mmctx->scales_scalar_exp[p] = 0;
            } else if (smode == HTP_MM_FUSED_SCALE_PER_EXPERT) {
                scale_bytes                = (size_t) sw->ne[2] * sizeof(float);
                mmctx->scales_ct_stride[p] = 0;
                mmctx->scales_exp_stride[p] = 1;
                mmctx->scales_scalar_exp[p] = 1;
            } else {
                scale_bytes                = (size_t) sw->ne[1] * sw->ne[2] * sizeof(float);
                mmctx->scales_ct_stride[p] = 32;
                mmctx->scales_exp_stride[p] = sw->ne[1];
                mmctx->scales_scalar_exp[p] = 0;
            }
            mmctx->vtcm_scales[p] = VTCM_LAYOUT_PTR(float, base, scale_off);
            htp_mm_load_scale(octx->ctx->dma[0], mmctx->vtcm_scales[p], sc->data, scale_bytes, splat_scalar);
            scale_off += hex_round_up(scale_bytes, 128);
        }
    }

    mmctx->vtcm_src0_stride    = 0;
    mmctx->vtcm_act_stride     = act_row_size;
    mmctx->vtcm_act_raw_stride = htp_mm_act_raw_row_size(act->ne[0], act_elem_size);

    mmctx->vtcm_src0_size_per_hvx = fastdiv(L.src0_bytes, &octx->n_hvx_div);
    mmctx->vtcm_act_size_per_hvx  = L.act_bytes;
    mmctx->vtcm_dst_size_per_hvx  = fastdiv(L.dst_bytes, &octx->n_hvx_div);

    mmctx->cur_m_start = 0;
    mmctx->cur_m_rows  = act_nrows;

    FARF(HIGH, "matmul-id-nx: src0 %d:%d:%d type %s nrows %u, act %d:%d:%d nrows %u, vtcm %zu/%zu, nhvx %d\n",
         src0->ne[0], src0->ne[1], src0->ne[2], mmctx->type, src0->ne[1],
         act->ne[0], act->ne[1], act->ne[2], act_nrows,
         L.total_bytes, octx->ctx->vtcm_size, octx->n_hvx);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    hvx_mm_transfer_act(octx, kparams, act, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, 0, act_nrows);

    mmctx->n_quant_rows_per_hvx    = (act_nrows + n_quant_tasks - 1) / n_quant_tasks;
    mmctx->n_quant_tasks           = n_quant_tasks;
    work_queue_run(octx->ctx->hvx_queue, quant_task_func, mmctx, n_quant_tasks);

    work_queue_run(octx->ctx->hvx_queue, hvx_mmid_task_func, mmctx, octx->n_hvx);

    return HTP_STATUS_OK;
}


int hvx_mm_matmul_id_nx(struct htp_ops_context * octx, const struct htp_mmid_mapping * map) {
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_weights = kparams->n_weights;
    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = octx->src[n_weights];
    const uint32_t act_nrows = act->ne[1] * act->ne[2] * act->ne[3];

    struct htp_mm_context mmctx_struct = {0};
    struct htp_mm_context * mmctx = &mmctx_struct;
    mmctx->octx                 = octx;
    mmctx->act                  = act;
    mmctx->ids_data             = map->ids_data;
    mmctx->matrix_row_counts    = map->matrix_row_counts;
    mmctx->matrix_rows          = map->matrix_rows;
    mmctx->mapping_stride       = map->mapping_stride;
    mmctx->mm_div_ne11          = kparams->div_ne1;
    mmctx->src0_row_size_padded = hex_round_up(src0->nb[1], 128);
    mmctx->act_nrows            = act_nrows;
    mmctx->cur_m_start          = 0;
    mmctx->cur_m_rows           = act_nrows;

    if (hvx_mm_init_tiled_vec_dot(mmctx, src0->type, src0->ne[0]) == 0) {
        return hvx_mm_matmul_id_nx_impl(octx, mmctx, act_nrows > 1 ? hvx_mm_id_nx_tiled : hvx_mv_id_nx_tiled);
    }
    return HTP_STATUS_NO_SUPPORT;
}

int hvx_mm_matmul_nx(struct htp_ops_context * octx) {
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const uint32_t n_weights = kparams->n_weights;

    const struct htp_tensor * restrict src0 = octx->src[0]; // first weight
    const struct htp_tensor * restrict act  = octx->src[n_weights]; // activation x

    struct htp_mm_context mmctx_struct = {0};
    struct htp_mm_context * mmctx = &mmctx_struct;
    mmctx->octx = octx;
    mmctx->act  = act;

    const uint32_t act_nrows = act->ne[1] * act->ne[2] * act->ne[3];
    mmctx->act_nrows   = act_nrows;
    mmctx->cur_m_start = 0;
    mmctx->cur_m_rows  = act_nrows;

    const size_t src0_row_size = src0->nb[1];
    for (uint32_t p = 0; p < n_weights; ++p) {
        const struct htp_tensor * sw = octx->src[p];
        if (!sw) continue;
        if (hvx_mm_init_tiled_vec_dot(mmctx, sw->type, sw->ne[0]) != 0) {
            return HTP_STATUS_NO_SUPPORT;
        }
        mmctx->vec_dot_32x1_nx[p] = mmctx->vec_dot_32x1;
        mmctx->vec_dot_32x2_nx[p] = mmctx->vec_dot_32x2;
        mmctx->vec_dot_32x3_nx[p] = mmctx->vec_dot_32x3;
        mmctx->vec_dot_32x4_nx[p] = mmctx->vec_dot_32x4;
    }

    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (act->ne[0] + qk - 1) / qk;
    const uint32_t total_nb = act_nrows * nb;

    work_queue_func_t quant_task_func;
    uint32_t n_quant_tasks = 1;
    if (act_nrows < octx->n_hvx) {
        n_quant_tasks = MIN(total_nb, octx->n_hvx);
        quant_task_func = htp_mm_act_quant_block_func(src0->type, act->type);
        for (uint32_t ith = 0; ith < n_quant_tasks; ++ith) {
            uint32_t ib_first = (total_nb * ith) / n_quant_tasks;
            uint32_t ib_last  = (total_nb * (ith + 1)) / n_quant_tasks;
            mmctx->quant_ib_first[ith] = ib_first;
            mmctx->quant_ib_last[ith]  = ib_last;
            mmctx->quant_r[ith]        = ib_first / nb;
            mmctx->quant_c[ith]        = ib_first % nb;
        }
    } else {
        n_quant_tasks = MIN(act_nrows, octx->n_hvx);
        quant_task_func = htp_mm_act_quant_row_func(src0->type, act->type);
    }

    const size_t act_row_size  = kparams->act_row_size;
    const size_t act_elem_size = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    size_t max_dst_row_size = 0;
    for (uint32_t p = 0; p < n_weights; ++p) {
        if (octx->dsts[p]) {
            const size_t sz = (size_t) octx->dsts[p]->ne[0] * sizeof(float);
            if (sz > max_dst_row_size) max_dst_row_size = sz;
        }
    }
    htp_mm_act_preop_init(&mmctx->preop, octx, kparams, (uint32_t) act_elem_size, act->ne[0], act->ne[0], 0u);

    struct htp_mm_hvx_vtcm_layout L;
    htp_mm_hvx_vtcm_layout_build_ex(&L, kparams->kernel_type, (int) kparams->vtcm_wtype, act->ne[0], act_nrows, octx->n_hvx,
                                    max_dst_row_size, src0_row_size, act_elem_size, 0,
                                    (size_t) kparams->vtcm_scale_size, mmctx->preop.vtcm_norm_bytes,
                                    mmctx->preop.aux_elem_size, kparams->n_prefetch, false, true);

    const size_t vtcm_size = L.total_bytes;

    if (octx->ctx->vtcm_size < vtcm_size) {
        FARF(ERROR, "matmul-nx: current VTCM reservation %zu is too small, needed %zu\n",
             octx->ctx->vtcm_size, vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    mmctx->vtcm_src0     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    mmctx->vtcm_act      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act);
    mmctx->vtcm_dst      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);
    mmctx->vtcm_act_raw  = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_act_raw, quant_task_func != NULL);
    mmctx->vtcm_gate_raw = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_gate_raw, mmctx->preop.norm_gate != NULL);
    hvx_mm_iq2xxs_lut_init(base, &L);

    if (kparams->scale_mask != 0) {
        size_t scale_off = L.off_scale;
        for (uint32_t p = 0; p < n_weights; ++p) {
            if (((kparams->scale_mask >> p) & 1u) == 0) {
                continue;
            }
            const struct htp_tensor * sc = octx->src[n_weights + 1 + p];
            const struct htp_tensor * sw = octx->src[p];
            if (!sc || !sw) {
                continue;
            }
            const uint32_t smode = htp_mm_scale_mode_get(kparams->scale_mode, p);
            const bool per_ch = htp_mm_scale_is_per_channel(smode);
            const size_t scale_bytes = per_ch ? ((size_t) sw->ne[1] * sizeof(float)) : sizeof(float);
            mmctx->scales_ct_stride[p] = per_ch ? 32u : 0u;
            mmctx->vtcm_scales[p] = VTCM_LAYOUT_PTR(float, base, scale_off);
            htp_mm_load_scale(octx->ctx->dma[0], mmctx->vtcm_scales[p], sc->data, scale_bytes, !per_ch);
            scale_off += hex_round_up(scale_bytes, 128);
        }
    }
    htp_mm_act_preop_load(&mmctx->preop, octx->ctx->dma[0],
                          VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_norm, mmctx->preop.norm_w != NULL),
                          mmctx->vtcm_src0);
    if (mmctx->preop.aux_elem_size != 0u) {
        mmctx->vtcm_gate_raw_stride = hex_round_up((size_t) act->ne[0] * mmctx->preop.aux_elem_size, 128);
    }

    mmctx->vtcm_src0_stride    = 0;
    mmctx->vtcm_act_stride     = act_row_size;
    mmctx->vtcm_act_raw_stride = htp_mm_act_raw_row_size(act->ne[0], act_elem_size);

    mmctx->vtcm_src0_size_per_hvx = fastdiv(L.src0_bytes, &octx->n_hvx_div);
    mmctx->vtcm_act_size_per_hvx  = L.act_bytes;
    mmctx->vtcm_dst_size_per_hvx  = fastdiv(L.dst_bytes, &octx->n_hvx_div);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    if (quant_task_func) {
        hvx_mm_transfer_act(octx, kparams, act, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, 0, act_nrows);
        hvx_mm_prep_norm(octx, kparams, mmctx, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, 0, act_nrows);
        mmctx->n_quant_rows_per_hvx = (act_nrows + n_quant_tasks - 1) / n_quant_tasks;
        mmctx->n_quant_tasks = n_quant_tasks;
        work_queue_run(octx->ctx->hvx_queue, quant_task_func, mmctx, n_quant_tasks);
    } else {
        hvx_mm_transfer_act(octx, kparams, act, mmctx->vtcm_act, mmctx->vtcm_act_stride, 0, act_nrows);
        hvx_mm_prep_norm(octx, kparams, mmctx, mmctx->vtcm_act, mmctx->vtcm_act_stride, 0, act_nrows);
    }

    work_queue_run(octx->ctx->hvx_queue, hvx_mm_nx_2d_tiled, mmctx, octx->n_hvx);

    return HTP_STATUS_OK;
}

