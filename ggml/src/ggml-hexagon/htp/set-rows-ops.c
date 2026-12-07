#include <HAP_farf.h>
#include <HAP_perf.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "dma-queue.h"
#include "dma-pipeline.h"
#include "work-queue.h"
#include "hvx-utils.h"
#include "hex-utils.h"
#include "hvx-copy.h"
#include "hvx-quant.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"

#include "hex-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "htp/set-rows-ops.h"

#define set_rows_preamble                                              \
    const uint32_t __attribute__((unused)) ne00 = octx->src[0]->ne[0]; \
    const uint32_t __attribute__((unused)) ne01 = octx->src[0]->ne[1]; \
    const uint32_t __attribute__((unused)) ne02 = octx->src[0]->ne[2]; \
    const uint32_t __attribute__((unused)) ne03 = octx->src[0]->ne[3]; \
                                                                       \
    const uint32_t __attribute__((unused)) ne10 = octx->src[1]->ne[0]; \
    const uint32_t __attribute__((unused)) ne11 = octx->src[1]->ne[1]; \
    const uint32_t __attribute__((unused)) ne12 = octx->src[1]->ne[2]; \
    const uint32_t __attribute__((unused)) ne13 = octx->src[1]->ne[3]; \
                                                                       \
    const uint32_t __attribute__((unused)) nb01 = octx->src[0]->nb[1]; \
    const uint32_t __attribute__((unused)) nb02 = octx->src[0]->nb[2]; \
    const uint32_t __attribute__((unused)) nb03 = octx->src[0]->nb[3]; \
                                                                       \
    const uint32_t __attribute__((unused)) nb10 = octx->src[1]->nb[0]; \
    const uint32_t __attribute__((unused)) nb11 = octx->src[1]->nb[1]; \
    const uint32_t __attribute__((unused)) nb12 = octx->src[1]->nb[2]; \
                                                                       \
    const uint32_t __attribute__((unused)) nb1 = octx->dst->nb[1];     \
    const uint32_t __attribute__((unused)) nb2 = octx->dst->nb[2];     \
    const uint32_t __attribute__((unused)) nb3 = octx->dst->nb[3];     \
                                                                       \
    const uint32_t __attribute__((unused)) ne0 = octx->dst->ne[0];     \
    const uint32_t __attribute__((unused)) ne1 = octx->dst->ne[1];     \
    const uint32_t __attribute__((unused)) ne2 = octx->dst->ne[2];     \
    const uint32_t __attribute__((unused)) ne3 = octx->dst->ne[3];     \
                                                                       \
    const uint32_t __attribute__((unused)) nr  = ne01;

typedef void (*set_rows_compute_fn_t)(void * restrict dst, const void * restrict src, uint32_t n);

struct set_rows_context {
    struct htp_ops_context * octx;
    struct htp_set_rows_vtcm_layout vtcm_layout;
    set_rows_compute_fn_t compute;
    uint8_t * vtcm_base;
    const void * src1_data;
    size_t   zc_slot_bytes;
    size_t   in_half_bytes;
    size_t   out_half_bytes;
    uint32_t task_start;
    uint32_t tasks;
    uint32_t tasks_per_hvx;
    uint32_t max_batch;
    bool     is_i32;
    bool     zero_copy;
};

static __attribute__((noinline)) void set_rows_row_f32_f32(void * restrict dst, const void * restrict src, uint32_t n) {
    hvx_copy_f32_uu((uint8_t *) dst, (const uint8_t *) src, n);
}

static __attribute__((noinline)) void set_rows_row_f16_f32(void * restrict dst, const void * restrict src, uint32_t n) {
    hvx_copy_f16_f32_uu((uint8_t *) dst, (const uint8_t *) src, n);
}

static __attribute__((noinline)) void set_rows_row_q8_0_f32(void * restrict dst, const void * restrict src, uint32_t n) {
    hvx_quantize_row_q8_0_f32(dst, (const float *) src, n);
}

static __attribute__((noinline)) void set_rows_row_q4_0_f32(void * restrict dst, const void * restrict src, uint32_t n) {
    hvx_quantize_row_q4_0_f32(dst, (const float *) src, n);
}

static __attribute__((noinline)) void set_rows_row_f32_f16(void * restrict dst, const void * restrict src, uint32_t n) {
    hvx_copy_f32_f16_uu((uint8_t *) dst, (const uint8_t *) src, n);
}

static __attribute__((noinline)) void set_rows_row_f16_f16(void * restrict dst, const void * restrict src, uint32_t n) {
    hvx_copy_f16_uu((uint8_t *) dst, (const uint8_t *) src, n);
}

static __attribute__((noinline)) void set_rows_row_q8_0_f16(void * restrict dst, const void * restrict src, uint32_t n) {
    hvx_quantize_row_q8_0_f16(dst, (const __fp16 *) src, n);
}

static __attribute__((noinline)) void set_rows_row_q4_0_f16(void * restrict dst, const void * restrict src, uint32_t n) {
    hvx_quantize_row_q4_0_f16(dst, (const __fp16 *) src, n);
}

struct set_rows_batch {
    uint32_t row;
    uint32_t ci02;
    uint32_t ci03;
    uint32_t dst_row;
    uint32_t count;
};

struct set_rows_pipe_state {
    dma_addr_t            src0_data;
    uintptr_t             src1_data;
    dma_addr_t            dst_data;
    set_rows_compute_fn_t compute;
    uint32_t              ne00;
    uint32_t              ne02;
    uint32_t              ne1;
    uint32_t              ne11;
    uint32_t              ne12;
    uint32_t              nb01, nb02, nb03;
    uint32_t              nb10, nb11, nb12;
    uint32_t              nb1,  nb2,  nb3;
    uint32_t              src0_row_size;
    uint32_t              dst_row_size;
    size_t                src0_row_aligned;
    size_t                dst_row_aligned;
    uint32_t              ir0;
    uint32_t              nrows_per_hvx;
    uint32_t              max_batch;
    uint32_t              step;
    uint32_t              total_steps;
    uint32_t              ci_step;
    uint32_t              ci02;
    uint32_t              ci03;
    uint32_t              ci11_base;
    uint32_t              ci12_base;
    bool                  is_i32;
};

static inline uint64_t set_rows_read_idx(const struct set_rows_pipe_state * s, uint32_t i) {
    const uintptr_t addr = s->src1_data + (size_t) i * s->nb10 +
                           (size_t) s->ci11_base * s->nb11 + (size_t) s->ci12_base * s->nb12;
    return s->is_i32 ? (uint64_t) *(const int32_t *) addr : (uint64_t) *(const int64_t *) addr;
}

static inline void set_rows_advance_cursor(struct set_rows_pipe_state * s, uint32_t count) {
    s->step    += count;
    s->ci_step += count;
    if (s->ci_step == s->nrows_per_hvx) {
        s->ci_step = 0;
        s->ci02++;
        s->ci11_base++;
        if (s->ci11_base == s->ne11) {
            s->ci11_base = 0;
        }
        if (s->ci02 == s->ne02) {
            s->ci02 = 0;
            s->ci03++;
            s->ci12_base++;
            if (s->ci12_base == s->ne12) {
                s->ci12_base = 0;
            }
        }
    }
}

static bool set_rows_next_batch(struct set_rows_pipe_state * s, struct set_rows_batch * b) {
    while (s->step < s->total_steps) {
        const uint32_t i0   = s->ir0 + s->ci_step;
        const uint64_t idx0 = set_rows_read_idx(s, i0);
        if (idx0 >= (uint64_t) s->ne1) {
            set_rows_advance_cursor(s, 1);
            continue;
        }

        const uint32_t rem   = s->nrows_per_hvx - s->ci_step;
        const uint32_t limit = MIN(rem, s->max_batch);
        uint32_t       count = 1;
        while (count < limit) {
            const uint64_t idx = set_rows_read_idx(s, i0 + count);
            if (idx != idx0 + count || idx >= (uint64_t) s->ne1) {
                break;
            }
            count++;
        }

        b->row     = i0;
        b->ci02    = s->ci02;
        b->ci03    = s->ci03;
        b->dst_row = (uint32_t) idx0;
        b->count   = count;
        set_rows_advance_cursor(s, count);
        return true;
    }
    return false;
}

static inline void set_rows_zc_push_in(dma_queue * dma_q, const struct set_rows_pipe_state * s,
                                       const struct set_rows_batch * b, void * spad) {
    const dma_addr_t src0_addr = s->src0_data + (size_t) b->row * s->nb01 +
                                 (size_t) b->ci02 * s->nb02 + (size_t) b->ci03 * s->nb03;
    dma_queue_push(dma_q, dma_make_data(spad, src0_addr),
                   s->src0_row_size, s->nb01, s->src0_row_size, b->count);
}

static inline void set_rows_zc_push_out(dma_queue * dma_q, const struct set_rows_pipe_state * s,
                                        const struct set_rows_batch * b, void * spad) {
    const dma_addr_t dst_addr = s->dst_data + (size_t) b->dst_row * s->nb1 +
                                (size_t) b->ci02 * s->nb2 + (size_t) b->ci03 * s->nb3;
    dma_queue_push(dma_q, dma_make_data(dst_addr, spad),
                   s->nb1, s->src0_row_size, s->src0_row_size, b->count);
}

static inline void set_rows_conv_push_in(dma_queue * dma_q, const struct set_rows_pipe_state * s,
                                         const struct set_rows_batch * b, void * in_spad) {
    const dma_addr_t src0_addr = s->src0_data + (size_t) b->row * s->nb01 +
                                 (size_t) b->ci02 * s->nb02 + (size_t) b->ci03 * s->nb03;
    dma_queue_push(dma_q, dma_make_data(in_spad, src0_addr),
                   s->src0_row_aligned, s->nb01, s->src0_row_size, b->count);
}

static inline void set_rows_conv_push_out(dma_queue * dma_q, const struct set_rows_pipe_state * s,
                                          const struct set_rows_batch * b, void * out_spad) {
    const dma_addr_t dst_addr = s->dst_data + (size_t) b->dst_row * s->nb1 +
                                (size_t) b->ci02 * s->nb2 + (size_t) b->ci03 * s->nb3;
    dma_queue_push(dma_q, dma_make_data(dst_addr, out_spad),
                   s->nb1, s->dst_row_aligned, s->dst_row_size, b->count);
}

static void set_rows_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct set_rows_context * srctx = (struct set_rows_context *) data;
    struct htp_ops_context *  octx  = srctx->octx;
    set_rows_preamble;

    const uint32_t dr  = srctx->tasks_per_hvx;
    const uint32_t ir0 = srctx->task_start + dr * ith;
    if (ir0 >= srctx->task_start + srctx->tasks) {
        return;
    }
    const uint32_t ir1 = MIN(ir0 + dr, srctx->task_start + srctx->tasks);

    const uint32_t nrows_per_hvx = ir1 - ir0;
    const uint32_t idx_elem_size = srctx->is_i32 ? sizeof(int32_t) : sizeof(int64_t);

    struct set_rows_pipe_state s = {
        .src0_data        = octx->src[0]->data,
        .src1_data        = (uintptr_t) srctx->src1_data,
        .dst_data         = octx->dst->data,
        .compute          = srctx->compute,
        .ne00             = ne00,
        .ne02             = ne02,
        .ne1              = ne1,
        .ne11             = ne11,
        .ne12             = ne12,
        .nb01 = nb01, .nb02 = nb02, .nb03 = nb03,
        .nb10 = idx_elem_size, .nb11 = ne10 * idx_elem_size, .nb12 = ne10 * ne11 * idx_elem_size,
        .nb1  = nb1,  .nb2  = nb2,  .nb3  = nb3,
        .src0_row_size    = htp_tensor_get_row_size(octx->src[0]->type, ne00),
        .dst_row_size     = htp_tensor_get_row_size(octx->dst->type, ne00),
        .src0_row_aligned = srctx->vtcm_layout.src0_spad_half_size,
        .dst_row_aligned  = srctx->vtcm_layout.dst_spad_half_size,
        .ir0              = ir0,
        .nrows_per_hvx    = nrows_per_hvx,
        .max_batch        = srctx->max_batch,
        .step             = 0,
        .total_steps      = ne03 * ne02 * nrows_per_hvx,
        .ci_step          = 0,
        .ci02             = 0,
        .ci03             = 0,
        .ci11_base        = 0,
        .ci12_base        = 0,
        .is_i32           = srctx->is_i32,
    };

    if (srctx->zero_copy) {
        // 3-buffer ring overlaps load(k+1), store(k), and load(k+2) without VTCM copy.
        uint8_t * base   = srctx->vtcm_base + (size_t) ith * 3u * srctx->zc_slot_bytes;
        void *    buf[3] = { base, base + srctx->zc_slot_bytes, base + 2u * srctx->zc_slot_bytes };
        struct set_rows_batch t[3];
        uint32_t head = 0, tail = 0;

        for (uint32_t b = 0; b < 2; ++b) {
            if (!set_rows_next_batch(&s, &t[tail])) {
                break;
            }
            set_rows_zc_push_in(th->dma_q, &s, &t[tail], buf[tail]);
            tail++;
        }

        uint32_t head_slot = 0;
        uint32_t tail_slot = (tail == 3u) ? 0u : tail;
        while (head != tail) {
            const struct set_rows_batch cur = t[head_slot];
            void * spad = (void *) (uintptr_t) dma_queue_pop(th->dma_q).dst;
            set_rows_zc_push_out(th->dma_q, &s, &cur, spad);

            if (head > 0) {
                dma_queue_pop(th->dma_q);
            }
            head++;
            head_slot = (head_slot + 1u == 3u) ? 0u : (head_slot + 1u);

            if (set_rows_next_batch(&s, &t[tail_slot])) {
                set_rows_zc_push_in(th->dma_q, &s, &t[tail_slot], buf[tail_slot]);
                tail++;
                tail_slot = (tail_slot + 1u == 3u) ? 0u : (tail_slot + 1u);
            }
        }
        dma_queue_flush(th->dma_q);
        return;
    }

    const size_t in_per_hvx  = 2u * srctx->in_half_bytes;
    const size_t out_per_hvx = 2u * srctx->out_half_bytes;
    uint8_t * vtcm_src0 = srctx->vtcm_base + (size_t) ith * in_per_hvx;
    uint8_t * vtcm_dst  = srctx->vtcm_base + (size_t) octx->n_hvx * in_per_hvx + (size_t) ith * out_per_hvx;
    void *    in_buf[2]  = { vtcm_src0, vtcm_src0 + srctx->in_half_bytes };
    void *    out_buf[2] = { vtcm_dst,  vtcm_dst  + srctx->out_half_bytes };

    struct set_rows_batch t[2];
    uint32_t head = 0, tail = 0;
    for (uint32_t b = 0; b < 2; ++b) {
        if (!set_rows_next_batch(&s, &t[tail & 1u])) {
            break;
        }
        dma_queue_push(th->dma_q, dma_make_data(0, out_buf[b]), 0, 0, 0, 0);
        set_rows_conv_push_in(th->dma_q, &s, &t[tail & 1u], in_buf[b]);
        tail++;
    }

    while (head != tail) {
        const struct set_rows_batch cur = t[head & 1u];
        head++;

        uint8_t * out_spad = (uint8_t *) (uintptr_t) dma_queue_pop(th->dma_q).src;
        uint8_t * in_spad  = (uint8_t *) (uintptr_t) dma_queue_pop(th->dma_q).dst;

        htp_trace_event_start(th->trace, HTP_TRACE_EVT_HVX_COMP, (uint16_t) cur.row);
        for (uint32_t r = 0; r < cur.count; ++r) {
            s.compute(out_spad + (size_t) r * s.dst_row_aligned,
                      in_spad  + (size_t) r * s.src0_row_aligned, s.ne00);
        }
        htp_trace_event_stop(th->trace, HTP_TRACE_EVT_HVX_COMP, (uint16_t) cur.row);

        set_rows_conv_push_out(th->dma_q, &s, &cur, out_spad);

        if (set_rows_next_batch(&s, &t[tail & 1u])) {
            set_rows_conv_push_in(th->dma_q, &s, &t[tail & 1u], in_spad);
            tail++;
        }
    }
    dma_queue_flush(th->dma_q);
}

int op_set_rows(struct htp_ops_context * octx) {
    const struct htp_set_rows_kernel_params * kparams = (const struct htp_set_rows_kernel_params *)octx->kernel_params;
    set_rows_preamble;

    const uint32_t total_tasks    = kparams->total_tasks;

    uint32_t task_start = 0;
    uint32_t tasks      = total_tasks;

    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(total_tasks, 1, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        task_start = range.start;
        tasks      = range.count;
    }

    if (tasks == 0) {
        return HTP_STATUS_OK;
    }

    if (!htp_ops_context_set_n_hvx(octx, (uint32_t) kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t n_hvx = octx->n_hvx;

    struct set_rows_context srctx;
    srctx.octx = octx;
    srctx.task_start = task_start;
    srctx.tasks = tasks;
    srctx.tasks_per_hvx = fastdiv(tasks + n_hvx - 1, &octx->n_hvx_div);

    htp_set_rows_vtcm_layout_build(&srctx.vtcm_layout, octx->src[0]->type, octx->dst->type, ne00, n_hvx);

    const struct htp_tensor * src1 = octx->src[1];
    const size_t src1_elem_size    = (src1->type == HTP_TYPE_I32) ? sizeof(int32_t) : sizeof(int64_t);
    const size_t src1_raw_bytes    = htp_tensor_nbytes(src1);
    const size_t src1_bytes        = hex_round_up(src1_raw_bytes, 128);
    const size_t src1_reserve      = hex_round_up(src1_raw_bytes, 256);
    const size_t min_layout_bytes  = (srctx.vtcm_layout.src0_bytes_per_hvx + srctx.vtcm_layout.dst_bytes_per_hvx) * n_hvx;
    const bool   use_vtcm_src1     = (src1->type == HTP_TYPE_I32 || src1->type == HTP_TYPE_I64) &&
                                     src1_raw_bytes > 0 &&
                                     htp_tensor_is_contiguous(src1, src1_elem_size) &&
                                     src1_reserve <= 16384u &&
                                     octx->ctx->vtcm_size >= src1_reserve + min_layout_bytes;

    // Stage contiguous indices directly in VTCM to skip L2 flush and overlap DMA with setup.
    dma_queue * main_dma_q = octx->ctx->dma[0];
    void * src1_buf        = NULL;
    if (use_vtcm_src1) {
        src1_buf = (void *) octx->ctx->vtcm_base;
        dma_queue_push(main_dma_q, dma_make_data(src1_buf, src1->data), src1_reserve, 0, src1_raw_bytes, 1);
        srctx.vtcm_base = (uint8_t *) octx->ctx->vtcm_base + src1_reserve;
    } else {
        srctx.vtcm_base = (uint8_t *) octx->ctx->vtcm_base;
    }

    srctx.is_i32         = (src1->type == HTP_TYPE_I32);
    srctx.compute        = NULL;
    srctx.zero_copy      = false;
    srctx.zc_slot_bytes  = 0;
    srctx.in_half_bytes  = srctx.vtcm_layout.src0_spad_half_size;
    srctx.out_half_bytes = srctx.vtcm_layout.dst_spad_half_size;
    srctx.max_batch      = 1;

    const size_t   vtcm_avail    = octx->ctx->vtcm_size - (use_vtcm_src1 ? src1_reserve : 0);
    const uint32_t src0_row_size = htp_tensor_get_row_size(octx->src[0]->type, ne00);
    const uint32_t row_cap       = MAX(1u, srctx.tasks_per_hvx);

    if (octx->src[0]->type == octx->dst->type && src0_row_size > 0) {
        const size_t   max_slot_bytes = (vtcm_avail / (3u * (size_t) n_hvx)) & ~(size_t) 255u;
        const uint32_t zc_cap         = (row_cap >= 16u) ? MIN(64u, MAX(8u, row_cap >> 2)) : MIN(64u, row_cap);
        uint32_t       batch          = MIN(zc_cap, (uint32_t) (max_slot_bytes / src0_row_size));
        while (batch > 0 && 3u * (size_t) n_hvx * hex_round_up((size_t) batch * src0_row_size, 256) > vtcm_avail) {
            batch--;
        }
        if (batch >= 1) {
            size_t slot_bytes = hex_round_up((size_t) batch * src0_row_size, 256);
            if ((slot_bytes & 1023u) == 0u && 3u * (size_t) n_hvx * (slot_bytes + 256u) <= vtcm_avail) {
                slot_bytes += 256u;
            }
            srctx.zero_copy     = true;
            srctx.max_batch     = batch;
            srctx.zc_slot_bytes = slot_bytes;
        }
    }

    if (!srctx.zero_copy) {
        const size_t pair_row_bytes = srctx.vtcm_layout.src0_spad_half_size + srctx.vtcm_layout.dst_spad_half_size;
        const size_t avail_per_half = vtcm_avail / (2u * (size_t) n_hvx);
        uint32_t     batch          = (pair_row_bytes > 0) ? (uint32_t) (avail_per_half / pair_row_bytes) : 1u;
        batch                       = MAX(1u, MIN(32u, MIN(row_cap, batch)));
        srctx.max_batch             = batch;
        srctx.in_half_bytes         = (size_t) batch * srctx.vtcm_layout.src0_spad_half_size;
        srctx.out_half_bytes        = (size_t) batch * srctx.vtcm_layout.dst_spad_half_size;
    }

    if (octx->src[0]->type == HTP_TYPE_F32) {
        switch (octx->dst->type) {
            case HTP_TYPE_F32:  srctx.compute = set_rows_row_f32_f32;  break;
            case HTP_TYPE_F16:  srctx.compute = set_rows_row_f16_f32;  break;
            case HTP_TYPE_Q8_0: srctx.compute = set_rows_row_q8_0_f32; break;
            case HTP_TYPE_Q4_0: srctx.compute = set_rows_row_q4_0_f32; break;
            default:
                if (use_vtcm_src1) { dma_queue_pop(main_dma_q); }
                return HTP_STATUS_NO_SUPPORT;
        }
    } else if (octx->src[0]->type == HTP_TYPE_F16) {
        switch (octx->dst->type) {
            case HTP_TYPE_F32:  srctx.compute = set_rows_row_f32_f16;  break;
            case HTP_TYPE_F16:  srctx.compute = set_rows_row_f16_f16;  break;
            case HTP_TYPE_Q8_0: srctx.compute = set_rows_row_q8_0_f16; break;
            case HTP_TYPE_Q4_0: srctx.compute = set_rows_row_q4_0_f16; break;
            default:
                if (use_vtcm_src1) { dma_queue_pop(main_dma_q); }
                return HTP_STATUS_NO_SUPPORT;
        }
    } else {
        if (use_vtcm_src1) { dma_queue_pop(main_dma_q); }
        return HTP_STATUS_NO_SUPPORT;
    }

    // Single-row fast path: overlap src0 DMA with src1 index DMA on main_dma_q and skip worker wakeup.
    if (tasks == 1u && ne02 == 1u && ne03 == 1u && use_vtcm_src1 && src0_row_size > 0u) {
        const dma_addr_t src0_addr = octx->src[0]->data + (size_t) task_start * nb01;
        uint8_t *        src0_vtcm = srctx.vtcm_base;
        const size_t     in_stride = srctx.zero_copy ? (size_t) src0_row_size : srctx.in_half_bytes;
        dma_queue_push(main_dma_q, dma_make_data(src0_vtcm, src0_addr), in_stride, src0_row_size, src0_row_size, 1);
        dma_queue_pop(main_dma_q); // src1
        const uint64_t idx0 = srctx.is_i32 ? (uint64_t) ((const int32_t *) src1_buf)[task_start]
                                           : (uint64_t) ((const int64_t *) src1_buf)[task_start];
        dma_queue_pop(main_dma_q); // src0
        if (idx0 < (uint64_t) ne1) {
            const dma_addr_t dst_addr = octx->dst->data + (size_t) idx0 * nb1;
            if (srctx.zero_copy) {
                dma_queue_push(main_dma_q, dma_make_data(dst_addr, src0_vtcm),
                               src0_row_size, src0_row_size, src0_row_size, 1);
            } else {
                uint8_t *      dst_vtcm     = src0_vtcm + srctx.in_half_bytes;
                const uint32_t dst_row_size = htp_tensor_get_row_size(octx->dst->type, ne00);
                srctx.compute(dst_vtcm, src0_vtcm, ne00);
                dma_queue_push(main_dma_q, dma_make_data(dst_addr, dst_vtcm),
                               dst_row_size, srctx.out_half_bytes, dst_row_size, 1);
            }
            dma_queue_flush(main_dma_q);
        }
        return HTP_STATUS_OK;
    }

    if (use_vtcm_src1) {
        dma_queue_pop(main_dma_q);
    } else {
        src1_buf = (src1_bytes <= octx->ctx->ddr_spad_size) ? octx->ctx->ddr_spad_base : memalign(128, src1_bytes);
        if (!src1_buf) {
            return HTP_STATUS_INTERNAL_ERR;
        }
        if (htp_tensor_read(&octx->ctx->main_th, src1_buf, src1_bytes, src1) == 0) {
            if (src1_buf != octx->ctx->ddr_spad_base) {
                free(src1_buf);
            }
            return HTP_STATUS_INTERNAL_ERR;
        }
    }
    srctx.src1_data = src1_buf;

    FARF(HIGH, "set-rows: (%ux%ux%ux%u) x (%ux%ux%ux%u) -> (%ux%ux%ux%u) : src0-vtcm-size %zu dst-vtcm-size %zu n-hvx %d\n",
         octx->src[0]->ne[0], octx->src[0]->ne[1], octx->src[0]->ne[2], octx->src[0]->ne[3],
         octx->src[1]->ne[0], octx->src[1]->ne[1], octx->src[1]->ne[2], octx->src[1]->ne[3],
         octx->dst->ne[0], octx->dst->ne[1], octx->dst->ne[2], octx->dst->ne[3],
         srctx.vtcm_layout.src0_bytes_per_hvx * n_hvx,
         srctx.vtcm_layout.dst_bytes_per_hvx  * n_hvx,
         n_hvx);

    work_queue_run(octx->ctx->hvx_queue, set_rows_thread, &srctx, n_hvx);

    if (!use_vtcm_src1 && src1_buf != octx->ctx->ddr_spad_base) {
        free(src1_buf);
    }

    return HTP_STATUS_OK;
}
