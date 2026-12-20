#include <HAP_farf.h>
#include <HAP_perf.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "hex-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "htp-vtcm.h"
#include "hvx-base.h"
#include "dma-queue.h"
#include "rel-mask-ops.h"

struct htp_rel_mask_context {
    struct htp_ops_context *                  octx;
    const struct htp_rel_mask_kernel_params * kparams;
    struct htp_rel_mask_vtcm_layout           layout;
    uint8_t *                                 vtcm;
    uint32_t                                  m_es;
    uint32_t                                  s_es;
    uint32_t                                  task_start;
    uint32_t                                  task_count;
    uint32_t                                  tasks_per_hvx;
};

struct rel_mask_task {
    uint32_t t;
    uint32_t h0;
    uint32_t nh;
    uint32_t j0;
    uint32_t nj;
};

struct rel_mask_buf {
    uint8_t * m;
    uint8_t * idx;
    uint8_t * mask;
    uint8_t * tmp;
    uint8_t * out;
};

static inline struct rel_mask_task rel_mask_decode(const struct htp_rel_mask_context * rctx, uint32_t task) {
    const struct htp_rel_mask_kernel_params * kp   = rctx->kparams;
    const struct htp_tensor *                 m    = rctx->octx->src[0];
    const struct htp_tensor *                 dst  = rctx->octx->dst;

    const uint32_t q   = fastdiv(task, &kp->div_n_jc);
    const uint32_t jci = task - q * kp->n_jc;
    const uint32_t t   = fastdiv(q, &kp->div_n_hc);
    const uint32_t hci = q - t * kp->n_hc;

    struct rel_mask_task r;
    r.t  = t;
    r.h0 = hci * kp->hc;
    r.nh = MIN(kp->hc, m->ne[1] - r.h0);
    r.j0 = jci * kp->jc;
    r.nj = MIN(kp->jc, dst->ne[0] - r.j0);
    return r;
}

static inline struct rel_mask_buf rel_mask_get_buf(const struct htp_rel_mask_context * rctx, uint32_t ith, uint32_t b) {
    const struct htp_rel_mask_vtcm_layout * L = &rctx->layout;

    uint8_t * base = rctx->vtcm + L->sinks_bytes + (size_t) ith * L->per_hvx_bytes + (size_t) b * L->per_buf_bytes;

    struct rel_mask_buf r;
    r.m    = base;
    r.idx  = r.m    + L->m_bytes;
    r.mask = r.idx  + L->idx_bytes;
    r.tmp  = r.mask + L->mask_bytes;
    r.out  = r.tmp  + L->tmp_bytes;
    return r;
}

static void rel_mask_load(dma_queue * q, const struct htp_rel_mask_context * rctx, const struct rel_mask_task * tk, const struct rel_mask_buf * buf) {
    const struct htp_ops_context * octx  = rctx->octx;
    const struct htp_tensor *      m     = octx->src[0];
    const struct htp_tensor *      idx   = octx->src[2];
    const struct htp_tensor *      mask  = octx->src[3];

    const size_t m_row = (size_t) m->ne[0] * rctx->m_es;

    dma_queue_push(q, dma_make_data(buf->m, m->data + (size_t) tk->t * m->nb[2] + (size_t) tk->h0 * m->nb[1]),
                   m_row, m->nb[1], m_row, tk->nh);
    dma_queue_push(q, dma_make_data(buf->idx, idx->data + (size_t) tk->t * idx->nb[1] + (size_t) tk->j0 * sizeof(int32_t)),
                   tk->nj * sizeof(int32_t), tk->nj * sizeof(int32_t), tk->nj * sizeof(int32_t), 1);
    dma_queue_push(q, dma_make_data(buf->mask, mask->data + (size_t) tk->t * mask->nb[1] + (size_t) tk->j0 * sizeof(__fp16)),
                   tk->nj * sizeof(__fp16), tk->nj * sizeof(__fp16), tk->nj * sizeof(__fp16), 1);
}

static void rel_mask_store(dma_queue * q, const struct htp_rel_mask_context * rctx, const struct rel_mask_task * tk, const struct rel_mask_buf * buf) {
    const struct htp_tensor * dst     = rctx->octx->dst;
    const size_t              out_row = hex_round_up((size_t) rctx->kparams->jc * sizeof(__fp16), 128);

    dma_queue_push(q, dma_make_data(dst->data + (size_t) tk->t * dst->nb[1] + (size_t) tk->h0 * dst->nb[2] + (size_t) tk->j0 * sizeof(__fp16), buf->out),
                   dst->nb[2], out_row, tk->nj * sizeof(__fp16), tk->nh);
}

// 64 halfword gather offsets (bytes) for kv entries [64 v, 64 v + 64), clamped to [0, E)
static inline HVX_Vector rel_mask_offsets_h(const HVX_Vector * restrict idx, uint32_t v, HVX_Vector vmax_e) {
    const HVX_Vector vzero = Q6_V_vzero();
    HVX_Vector lo = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(idx[2 * v + 0], vmax_e), vzero);
    HVX_Vector hi = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(idx[2 * v + 1], vmax_e), vzero);
    return Q6_Vh_vasl_VhR(Q6_Vh_vpacke_VwVw(hi, lo), 1);
}

// Stage up to 64 sinks from uncached VTCM to L1D via HVX to avoid per-head PLT float/fp16 conversions.
static inline void rel_mask_stage_sinks_f16(uint16_t * restrict dst_l1d, const uint8_t * sinks, uint32_t s_es, uint32_t h0, uint32_t cnt) {
    if (s_es == sizeof(float)) {
        const float * sf = (const float *) sinks + h0;
        const HVX_Vector s0 = *(const HVX_UVector *) sf;
        const HVX_Vector s1 = (cnt > 32) ? *(const HVX_UVector *) (sf + 32) : Q6_V_vzero();
        *(HVX_Vector *) dst_l1d = hvx_vec_f32_to_f16(s0, s1);
    } else {
        *(HVX_Vector *) dst_l1d = *(const HVX_UVector *) ((const __fp16 *) sinks + h0);
    }
}

static inline void rel_mask_stage_sinks_f32(float * restrict dst_l1d, const uint8_t * sinks, uint32_t s_es, uint32_t h0, uint32_t cnt) {
    HVX_Vector * vd = (HVX_Vector *) dst_l1d;
    if (s_es == sizeof(float)) {
        const float * sf = (const float *) sinks + h0;
        vd[0] = *(const HVX_UVector *) sf;
        if (cnt > 32) {
            vd[1] = *(const HVX_UVector *) (sf + 32);
        }
    } else {
        const HVX_VectorPair p = hvx_vec_f16_to_f32(*(const HVX_UVector *) ((const __fp16 *) sinks + h0));
        vd[0] = Q6_V_lo_W(p);
        if (cnt > 32) {
            vd[1] = Q6_V_hi_W(p);
        }
    }
}

static void rel_mask_compute(const struct htp_rel_mask_context * rctx, const struct rel_mask_task * tk, const struct rel_mask_buf * buf) {
    const uint32_t  ne_e    = rctx->octx->src[0]->ne[0];
    const uint8_t * sinks   = rctx->vtcm + ((size_t) tk->t * rctx->octx->src[0]->ne[1] + tk->h0) * rctx->s_es;
    const uint32_t nvec    = (tk->nj + 63) / 64;
    const size_t   out_row = hex_round_up((size_t) rctx->kparams->jc * sizeof(__fp16), 128);

    const HVX_Vector * restrict idx    = (const HVX_Vector *) buf->idx;
    const HVX_Vector * restrict mask   = (const HVX_Vector *) buf->mask;
    const HVX_Vector            vmax_e = Q6_V_vsplat_R((int32_t) ne_e - 1);

    if (rctx->m_es == sizeof(__fp16)) {
        // all hc rows of M are packed in one region below 64 KiB: halfword offsets h * E * 2 + idx * 2
        const size_t region_size = (size_t) tk->nh * ne_e * sizeof(__fp16) - 1;
        for (uint32_t v = 0; v < nvec; ++v) {
            HVX_Vector       off  = rel_mask_offsets_h(idx, v, vmax_e);
            const HVX_Vector step = Q6_Vh_vsplat_R(ne_e * sizeof(__fp16));
            for (uint32_t h = 0; h < tk->nh; ++h) {
                Q6_vgather_ARMVh((HVX_Vector *) (buf->out + (size_t) h * out_row + (size_t) v * 128), (size_t) buf->m, region_size, off);
                off = Q6_Vh_vadd_VhVh(off, step);
            }
        }
        hvx_gather_sync(buf->out + (size_t) (tk->nh - 1) * out_row + (size_t) (nvec - 1) * 128);

        uint16_t sink_l1d[64] __attribute__((aligned(128)));
        if (nvec == 4) {
            const HVX_Vector m0 = mask[0];
            const HVX_Vector m1 = mask[1];
            const HVX_Vector m2 = mask[2];
            const HVX_Vector m3 = mask[3];
            for (uint32_t h0 = 0; h0 < tk->nh; h0 += 64) {
                const uint32_t cnt = MIN(64u, tk->nh - h0);
                rel_mask_stage_sinks_f16(sink_l1d, sinks, rctx->s_es, h0, cnt);
                for (uint32_t k = 0; k < cnt; ++k) {
                    const HVX_Vector vsink = Q6_Vh_vsplat_R(sink_l1d[k]);
                    HVX_Vector * restrict vo = (HVX_Vector *) (buf->out + (size_t) (h0 + k) * out_row);
                    vo[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vsub_VhfVhf(m0, vsink), vo[0]));
                    vo[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vsub_VhfVhf(m1, vsink), vo[1]));
                    vo[2] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vsub_VhfVhf(m2, vsink), vo[2]));
                    vo[3] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vsub_VhfVhf(m3, vsink), vo[3]));
                }
            }
        } else {
            for (uint32_t h0 = 0; h0 < tk->nh; h0 += 64) {
                const uint32_t cnt = MIN(64u, tk->nh - h0);
                rel_mask_stage_sinks_f16(sink_l1d, sinks, rctx->s_es, h0, cnt);
                for (uint32_t k = 0; k < cnt; ++k) {
                    const HVX_Vector vsink = Q6_Vh_vsplat_R(sink_l1d[k]);
                    HVX_Vector * restrict vo = (HVX_Vector *) (buf->out + (size_t) (h0 + k) * out_row);
                    for (uint32_t v = 0; v < nvec; ++v) {
                        vo[v] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vsub_VhfVhf(mask[v], vsink), vo[v]));
                    }
                }
            }
        }
    } else {
        // F32 M: pre-clamp/shift idx once in-place, then gather, subtract sink in QFloat32, and pack directly to F16.
        const size_t region_size = (size_t) tk->nh * ne_e * sizeof(float) - 1;
        HVX_Vector * restrict idx_rw = (HVX_Vector *) buf->idx;
        const HVX_Vector vzero = Q6_V_vzero();
        for (uint32_t k = 0; k < 2 * nvec; ++k) {
            idx_rw[k] = Q6_Vw_vasl_VwR(Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(idx_rw[k], vmax_e), vzero), 2);
        }
        HVX_Vector * restrict tmp = (HVX_Vector *) buf->tmp;
        float sink_l1d[64] __attribute__((aligned(128)));
        for (uint32_t h0 = 0; h0 < tk->nh; h0 += 64) {
            const uint32_t cnt = MIN(64u, tk->nh - h0);
            rel_mask_stage_sinks_f32(sink_l1d, sinks, rctx->s_es, h0, cnt);
            for (uint32_t k = 0; k < cnt; ++k) {
                const uint32_t h = h0 + k;
                const HVX_Vector vsink = hvx_vec_splat_f32(sink_l1d[k]);
                const HVX_Vector vbase = Q6_V_vsplat_R((int32_t) (h * ne_e * sizeof(float)));

                HVX_Vector * restrict vo = (HVX_Vector *) (buf->out + (size_t) h * out_row);
                for (uint32_t v = 0; v < nvec; ++v) {
                    Q6_vgather_ARMVw(&tmp[0], (size_t) buf->m, region_size, Q6_Vw_vadd_VwVw(vbase, idx_rw[2 * v + 0]));
                    Q6_vgather_ARMVw(&tmp[1], (size_t) buf->m, region_size, Q6_Vw_vadd_VwVw(vbase, idx_rw[2 * v + 1]));
                    hvx_gather_sync(&tmp[1]);
                    const HVX_Vector g = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                        Q6_Vqf32_vsub_VsfVsf(tmp[1], vsink), Q6_Vqf32_vsub_VsfVsf(tmp[0], vsink))));
                    vo[v] = hvx_vec_add_f16_f16(g, mask[v]);
                }
            }
        }
    }
}

static void rel_mask_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;

    const struct htp_rel_mask_context * rctx = (const struct htp_rel_mask_context *) data;

    const uint32_t end  = rctx->task_start + rctx->task_count;
    const uint32_t tsk0 = rctx->task_start + rctx->tasks_per_hvx * ith;
    const uint32_t tsk1 = MIN(tsk0 + rctx->tasks_per_hvx, end);
    if (tsk0 >= tsk1) {
        return;
    }

    dma_queue * q = th->dma_q;

    struct rel_mask_task tk  = rel_mask_decode(rctx, tsk0);
    struct rel_mask_buf  buf = rel_mask_get_buf(rctx, ith, 0);
    rel_mask_load(q, rctx, &tk, &buf);

    // Overlap store(task - 1) with load(task + 1) and compute(task):
    // store reads only buf[b ^ 1].out while load writes only buf[b ^ 1].{m, idx, mask}.
    for (uint32_t task = tsk0; task < tsk1; ++task) {
        const uint32_t step = task - tsk0;
        const uint32_t b    = step & 1;

        if (step >= 2) {
            dma_queue_pop(q); // store(task - 2) using buf[b].out
        }
        dma_queue_pop(q); // load(task): m
        dma_queue_pop(q); // load(task): idx
        dma_queue_pop(q); // load(task): mask

        struct rel_mask_task nt;
        if (task + 1 < tsk1) {
            nt = rel_mask_decode(rctx, task + 1);
            const struct rel_mask_buf nbuf = rel_mask_get_buf(rctx, ith, b ^ 1);
            rel_mask_load(q, rctx, &nt, &nbuf);
        }

        buf = rel_mask_get_buf(rctx, ith, b);
        rel_mask_compute(rctx, &tk, &buf);
        rel_mask_store(q, rctx, &tk, &buf);

        if (task + 1 < tsk1) {
            tk = nt;
        }
    }

    dma_queue_flush(q);
}

int op_rel_mask(struct htp_ops_context * octx) {
    const struct htp_rel_mask_kernel_params * kparams = (const struct htp_rel_mask_kernel_params *) octx->kernel_params;

    const struct htp_tensor * m     = octx->src[0];
    const struct htp_tensor * sinks = octx->src[1];
    const struct htp_tensor * idx   = octx->src[2];
    const struct htp_tensor * mask  = octx->src[3];
    const struct htp_tensor * dst   = octx->dst;

    if ((m->type != HTP_TYPE_F16 && m->type != HTP_TYPE_F32) ||
        (sinks->type != HTP_TYPE_F16 && sinks->type != HTP_TYPE_F32) ||
        idx->type != HTP_TYPE_I32 || mask->type != HTP_TYPE_F16 || dst->type != HTP_TYPE_F16) {
        return HTP_STATUS_NO_SUPPORT;
    }

    uint32_t task_start = 0;
    uint32_t n_tasks    = kparams->n_tasks;

    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(n_tasks, 1, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        task_start = range.start;
        n_tasks    = range.count;
    }

    if (n_tasks == 0) {
        return HTP_STATUS_OK;
    }

    if (!htp_ops_context_set_n_hvx(octx, MIN(kparams->n_hvx, n_tasks))) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t n_hvx = octx->n_hvx;
    const uint32_t m_es  = (m->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    struct htp_rel_mask_context rctx = {
        .octx          = octx,
        .kparams       = kparams,
        .vtcm          = (uint8_t *) octx->ctx->vtcm_base,
        .m_es          = m_es,
        .s_es          = (sinks->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float),
        .task_start    = task_start,
        .task_count    = n_tasks,
        .tasks_per_hvx = fastdiv(n_tasks + n_hvx - 1, &octx->n_hvx_div),
    };
    htp_rel_mask_vtcm_layout_build(&rctx.layout, m->ne[0], kparams->hc, kparams->jc, m_es,
                                   sinks->ne[1] * sinks->ne[2], rctx.s_es, n_hvx);

    // The output may alias the sinks buffer (it is dead in the graph once the bias is formed):
    // load every sink into VTCM before any thread writes output.
    dma_queue * q = octx->ctx->dma[0];
    dma_queue_push(q, dma_make_data(rctx.vtcm, sinks->data), sinks->ne[1] * rctx.s_es, sinks->nb[2],
                   sinks->ne[1] * rctx.s_es, sinks->ne[2]);
    dma_queue_flush(q);

    work_queue_run(octx->ctx->hvx_queue, rel_mask_thread, &rctx, n_hvx);

    return HTP_STATUS_OK;
}
