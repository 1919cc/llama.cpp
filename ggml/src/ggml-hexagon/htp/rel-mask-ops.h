#ifndef HTP_REL_MASK_OPS_H
#define HTP_REL_MASK_OPS_H

#include "hex-common.h"
#include "hex-fastdiv.h"
#include "htp-vtcm.h"
#include <stdint.h>

// Fused relative-position attention mask:
//   dst[j, t, h] = M[idx[t, j], h, t] - sinks[h, t] + mask[t, j]
// src0 = M [E, H, T], src1 = sinks [1, H, T], src2 = idx (i32) [n_kv, T], src3 = mask [n_kv, T]
// dst = [n_kv, T, H] (F16)
//
// Work is split into tasks of (t, head chunk, kv chunk). Each task loads hc rows of M,
// a kv chunk of idx/mask and writes hc rows of jc outputs; inputs/outputs are double-buffered.
// Rows of M are gathered from VTCM with vgather; for F16 M the hc rows must fit in 64 KiB.

struct htp_rel_mask_vtcm_layout {
    size_t m_bytes;
    size_t idx_bytes;
    size_t mask_bytes;
    size_t sinks_bytes;   // all sinks, preloaded once before any output is written
    size_t tmp_bytes;
    size_t out_bytes;
    size_t per_buf_bytes;
    size_t per_hvx_bytes;
    size_t total_bytes;
};

static inline void htp_rel_mask_vtcm_layout_build(
    struct htp_rel_mask_vtcm_layout * L,
    uint32_t                          ne_e,
    uint32_t                          hc,
    uint32_t                          jc,
    uint32_t                          m_es,
    uint32_t                          n_sinks,
    uint32_t                          s_es,
    uint32_t                          n_hvx
) {
    L->m_bytes       = hex_round_up((size_t) hc * ne_e * m_es, 128);
    L->idx_bytes     = hex_round_up((size_t) jc * sizeof(int32_t), 128);
    L->mask_bytes    = hex_round_up((size_t) jc * sizeof(uint16_t), 128);
    L->sinks_bytes   = hex_round_up((size_t) n_sinks * s_es, 128);
    L->tmp_bytes     = 2 * 128;
    L->out_bytes     = (size_t) hc * hex_round_up((size_t) jc * sizeof(uint16_t), 128);
    L->per_buf_bytes = L->m_bytes + L->idx_bytes + L->mask_bytes + L->tmp_bytes + L->out_bytes;
    L->per_hvx_bytes = 2 * L->per_buf_bytes;
    L->total_bytes   = L->sinks_bytes + L->per_hvx_bytes * n_hvx;
}

struct htp_rel_mask_kernel_params {
    uint32_t n_hvx;
    uint32_t vtcm_size;
    uint32_t hc;       // heads per task
    uint32_t jc;       // kv entries per task (multiple of 64)
    uint32_t n_hc;     // head chunks
    uint32_t n_jc;     // kv chunks
    uint32_t n_tasks;  // T * n_hc * n_jc

    struct fastdiv_values div_n_hc;
    struct fastdiv_values div_n_jc;
};

#if defined(__cplusplus)
static_assert(sizeof(struct htp_rel_mask_kernel_params) <= 128, "htp_rel_mask_kernel_params is too large for kernel_params blob");
#else
_Static_assert(sizeof(struct htp_rel_mask_kernel_params) <= 128, "htp_rel_mask_kernel_params is too large for kernel_params blob");
#endif

#endif // HTP_REL_MASK_OPS_H
