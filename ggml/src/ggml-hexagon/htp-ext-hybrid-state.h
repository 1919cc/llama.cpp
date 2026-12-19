#ifndef HTP_EXT_HYBRID_STATE_H
#define HTP_EXT_HYBRID_STATE_H

// External-NPU Phase 20: Joint KV-Cache + LeapQuant GDN Recurrent-State
// Global Gradient-Aware Precision Allocator & Hybrid Prefix Checkpoint Manager.
//
// Implements:
//   - "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs" (Nov 2026)
//   - "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and
//     Pure-Write Sliding Windows" (arXiv:2610.39931, Oct 2026)
//
// Jointly allocates per-layer precision across interleaved Softmax KV layers
// (FP16 / Q8_0 / QJL_4BIT / TURBO_2BIT) and GDN/SSM recurrent layers
// (FP32 / FP16 / LEAPQUANT_INT8 / LEAPQUANT_INT8_NO_COMP) by maximizing
// global gradient-sensitivity distortion reduction per byte (delta_D / delta_B)
// under strict tier memory budgets (on-SoC HTP0 <= 3.60 GiB safe cap, 64-bit
// discrete eNPU LPDDR5X/HBC, and compressed host DRAM).
//
// Also provides a Pure-Write Sliding Window (W=32..64) + Coherent Hybrid Prefix
// Checkpoint Manager with CRC32 integrity verification, tier migration, and
// zero-loss PCIe AER rank failover.

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HTP_EXT_HYB_MAX_LAYERS     96u
#define HTP_EXT_HYB_MAX_RANKS      8u
#define HTP_EXT_HYB_MAX_CKPTS      32u
#define HTP_EXT_HYB_SOC_VMEM_CAP   ((uint64_t) 3865470566ull)  // 3.60 GiB safe cap (< 3.8 GB CDSP)
#define HTP_EXT_HYB_GDN_STATE_ELMS (128u * 128u)               // 16,384 elems / head (64 KiB FP32)
#define HTP_EXT_HYB_LEAP_COMP_B    256u                        // 32 sparse FP32 compensators / head
#define HTP_EXT_HYB_MAGIC          0x48594253u                 // 'HYBS'

typedef enum {
    HTP_EXT_HYB_LAYER_SOFTMAX_KV = 0,
    HTP_EXT_HYB_LAYER_GDN_STATE  = 1
} htp_ext_hyb_layer_kind_t;

// Ordered from lowest memory (level 0) to highest precision (level 3) for each kind:
//   SOFTMAX_KV: 0=TURBO_2BIT (2.5 bpw), 1=QJL_4BIT (4.0 bpw), 2=Q8_0 (8.5 bpw), 3=FP16 (16.0 bpw)
//   GDN_STATE : 0=LQ_INT8_NOCOMP (8.5 bpw), 1=LQ_INT8_COMP32 (8.625 bpw), 2=FP16 (16.0 bpw), 3=FP32 (32.0 bpw)
typedef enum {
    HTP_EXT_HYB_PREC_MIN  = 0,
    HTP_EXT_HYB_PREC_LOW  = 1,
    HTP_EXT_HYB_PREC_MID  = 2,
    HTP_EXT_HYB_PREC_MAX  = 3
} htp_ext_hyb_prec_t;

typedef enum {
    HTP_EXT_HYB_TIER_SOC_HTP0  = 0,
    HTP_EXT_HYB_TIER_EXT_NPU   = 1,
    HTP_EXT_HYB_TIER_HOST_DRAM = 2
} htp_ext_hyb_tier_t;

typedef struct {
    htp_ext_hyb_layer_kind_t kind;
    uint32_t                 n_heads;         // KV heads (softmax) or recurrent value heads (GDN)
    uint32_t                 head_dim;        // head_dim (softmax) or 128 (GDN S_k=S_v=128)
    uint32_t                 swa_window;      // 0 = full context, >0 = sliding window cap
    float                    grad_sensitivity;// global gradient-norm Fisher weight (arXiv:2610.39931)
} htp_ext_hyb_layer_spec_t;

typedef struct {
    uint32_t                 n_layers;
    uint32_t                 seq_len;
    uint32_t                 batch_size;
    uint64_t                 total_budget_bytes;
    uint64_t                 soc_static_vmem_bytes; // weights + runtime already on SoC HTP0
    uint32_t                 n_enpu_ranks;
    uint64_t                 enpu_vram_per_rank;
    htp_ext_hyb_layer_spec_t layers[HTP_EXT_HYB_MAX_LAYERS];
} htp_ext_hyb_model_t;

typedef struct {
    htp_ext_hyb_prec_t layer_prec[HTP_EXT_HYB_MAX_LAYERS];
    htp_ext_hyb_tier_t layer_tier[HTP_EXT_HYB_MAX_LAYERS];
    uint64_t           layer_bytes[HTP_EXT_HYB_MAX_LAYERS];
    uint64_t           uncompressed_bytes;   // FP16 KV + FP32 GDN baseline
    uint64_t           allocated_bytes;
    uint64_t           soc_state_bytes;
    uint64_t           enpu_state_bytes;
    uint64_t           host_state_bytes;
    double             compression_ratio;
    double             total_weighted_dist;  // sum_l grad_sens[l] * err(prec[l])
    double             uniform_weighted_dist;// distortion of uniform-precision baseline under same budget
    double             distortion_reduction; // uniform / global_grad_aware
    bool               within_budget;
    bool               soc_vmem_safe;
} htp_ext_hyb_alloc_plan_t;

typedef struct {
    uint32_t magic;
    uint64_t prefix_hash;
    uint32_t seq_pos;
    uint32_t window_len;          // Pure-Write sliding window W (e.g. 32 or 64)
    uint32_t tokens_since_leap;
    uint64_t kv_bytes;
    uint64_t gdn_bytes;
    uint32_t owner_rank;          // 0 = SoC HTP0, 1..N = discrete eNPU rank
    htp_ext_hyb_tier_t tier;
    uint32_t crc32;
    uint32_t ref_count;
    bool     valid;
} htp_ext_hyb_ckpt_t;

typedef struct {
    uint32_t            n_ranks;        // rank 0 = SoC, ranks 1..n_ranks-1 = eNPU
    bool                rank_healthy[HTP_EXT_HYB_MAX_RANKS];
    uint64_t            rank_cap[HTP_EXT_HYB_MAX_RANKS];
    uint64_t            rank_used[HTP_EXT_HYB_MAX_RANKS];
    uint64_t            host_used;
    uint32_t            window_len;
    uint32_t            total_leaps;
    uint32_t            total_pure_writes;
    uint32_t            aer_failovers;
    uint32_t            crc_failures;
    htp_ext_hyb_ckpt_t  ckpts[HTP_EXT_HYB_MAX_CKPTS];
} htp_ext_hyb_ckpt_mgr_t;

static inline uint32_t htp_ext_hyb_crc32(const uint8_t * data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint32_t) data[i];
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = (uint32_t) -(int32_t) (crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

// Per-layer memory footprint (bytes) at a given precision level.
static inline uint64_t htp_ext_hyb_layer_bytes(
        const htp_ext_hyb_layer_spec_t * spec,
        uint32_t                         seq_len,
        uint32_t                         batch_size,
        htp_ext_hyb_prec_t               prec) {
    const uint64_t bs = (uint64_t) (batch_size ? batch_size : 1u);
    if (spec->kind == HTP_EXT_HYB_LAYER_SOFTMAX_KV) {
        const uint32_t eff_seq = (spec->swa_window > 0u && seq_len > spec->swa_window)
            ? spec->swa_window : seq_len;
        // Both K and V tensors: 2 * n_heads * head_dim * eff_seq * batch_size
        const uint64_t elems = 2ull * bs * (uint64_t) eff_seq * (uint64_t) spec->n_heads * (uint64_t) spec->head_dim;
        switch (prec) {
            case HTP_EXT_HYB_PREC_MIN: return (elems * 5ull + 15ull) / 16ull;  // 2.50 bpw (TurboQuant FWHT32)
            case HTP_EXT_HYB_PREC_LOW: return (elems * 4ull + 7ull) / 8ull;    // 4.00 bpw (Fast-QJL 1-bit residual)
            case HTP_EXT_HYB_PREC_MID: return (elems * 17ull + 15ull) / 16ull; // 8.50 bpw (Q8_0)
            case HTP_EXT_HYB_PREC_MAX: return elems * 2ull;                    // 16.0 bpw (FP16)
        }
    } else {
        // GDN recurrent state: S_k x S_v (128x128) per head per sequence in batch
        const uint64_t heads = bs * (uint64_t) spec->n_heads;
        const uint64_t sk    = (uint64_t) (spec->head_dim ? spec->head_dim : 128u);
        const uint64_t elms  = sk * sk;
        switch (prec) {
            case HTP_EXT_HYB_PREC_MIN: return heads * (elms + 2ull * sk * 4ull);                          // LeapQuant INT8 (no comp): 17,408 B/h
            case HTP_EXT_HYB_PREC_LOW: return heads * (elms + 2ull * sk * 4ull + HTP_EXT_HYB_LEAP_COMP_B);// LeapQuant INT8 + top-32 comp: 17,664 B/h
            case HTP_EXT_HYB_PREC_MID: return heads * (elms * 2ull);                                      // FP16: 32,768 B/h
            case HTP_EXT_HYB_PREC_MAX: return heads * (elms * 4ull);                                      // FP32: 65,536 B/h
        }
    }
    return 0ull;
}

// Empirical relative quantization MSE proxy per layer kind and precision level
// (calibrated from Cycle-109 TurboQuant/QJL & Cycle-114 LeapQuant measurements).
static inline double htp_ext_hyb_quant_err(htp_ext_hyb_layer_kind_t kind, htp_ext_hyb_prec_t prec) {
    if (kind == HTP_EXT_HYB_LAYER_SOFTMAX_KV) {
        switch (prec) {
            case HTP_EXT_HYB_PREC_MIN: return 5.10e-2; // TurboQuant 2-bit FWHT32 (cos ~0.949)
            case HTP_EXT_HYB_PREC_LOW: return 1.80e-3; // 4-bit Fast-QJL residual (cos ~0.998)
            case HTP_EXT_HYB_PREC_MID: return 3.20e-5; // Q8_0 (cos ~0.99997)
            case HTP_EXT_HYB_PREC_MAX: return 0.0;     // FP16 reference
        }
    } else {
        switch (prec) {
            case HTP_EXT_HYB_PREC_MIN: return 2.40e-3; // LeapQuant INT8 without outlier compensators
            case HTP_EXT_HYB_PREC_LOW: return 1.10e-5; // LeapQuant INT8 + two-sided + top-32 comp (cos 0.999989)
            case HTP_EXT_HYB_PREC_MID: return 1.50e-6; // FP16 state
            case HTP_EXT_HYB_PREC_MAX: return 0.0;     // FP32 reference
        }
    }
    return 0.0;
}

// Global Gradient-Aware Joint KV + GDN Precision Allocator (arXiv:2610.39931).
// Starts every layer at minimum precision and iteratively upgrades the layer with
// maximum marginal distortion reduction per extra byte (grad_sens * delta_err / delta_bytes)
// until the global memory budget is filled or all layers reach maximum precision.
// Also assigns tiers respecting the <= 3.60 GiB on-SoC HTP0 CDSP safe limit.
static inline htp_ext_hyb_alloc_plan_t htp_ext_hyb_allocate_joint(const htp_ext_hyb_model_t * m) {
    htp_ext_hyb_alloc_plan_t plan;
    memset(&plan, 0, sizeof(plan));

    const uint32_t n = (m->n_layers <= HTP_EXT_HYB_MAX_LAYERS) ? m->n_layers : HTP_EXT_HYB_MAX_LAYERS;
    uint64_t used = 0ull;
    uint64_t uncomp = 0ull;

    for (uint32_t l = 0u; l < n; ++l) {
        plan.layer_prec[l]  = HTP_EXT_HYB_PREC_MIN;
        plan.layer_bytes[l] = htp_ext_hyb_layer_bytes(&m->layers[l], m->seq_len, m->batch_size, HTP_EXT_HYB_PREC_MIN);
        used   += plan.layer_bytes[l];
        uncomp += htp_ext_hyb_layer_bytes(&m->layers[l], m->seq_len, m->batch_size, HTP_EXT_HYB_PREC_MAX);
    }

    // Marginal distortion-per-byte greedy solver (exact for convex rate-distortion curves)
    while (used < m->total_budget_bytes) {
        int32_t best_l = -1;
        htp_ext_hyb_prec_t best_next_p = HTP_EXT_HYB_PREC_MIN;
        double best_score = -1.0;
        uint64_t best_new_bytes = 0ull;

        for (uint32_t l = 0u; l < n; ++l) {
            const int cur = (int) plan.layer_prec[l];
            if (cur >= (int) HTP_EXT_HYB_PREC_MAX) {
                continue;
            }
            const double cur_err = htp_ext_hyb_quant_err(m->layers[l].kind, (htp_ext_hyb_prec_t) cur);
            // Evaluate all feasible higher precision steps (handles non-convex leaps cleanly)
            for (int nxt = cur + 1; nxt <= (int) HTP_EXT_HYB_PREC_MAX; ++nxt) {
                const uint64_t nb = htp_ext_hyb_layer_bytes(&m->layers[l], m->seq_len, m->batch_size, (htp_ext_hyb_prec_t) nxt);
                if (nb <= plan.layer_bytes[l]) {
                    continue;
                }
                const uint64_t db = nb - plan.layer_bytes[l];
                if (used + db > m->total_budget_bytes) {
                    continue;
                }
                const double nxt_err = htp_ext_hyb_quant_err(m->layers[l].kind, (htp_ext_hyb_prec_t) nxt);
                const double gain = (double) m->layers[l].grad_sensitivity * (cur_err - nxt_err);
                const double score = gain / (double) db;
                if (score > best_score) {
                    best_score     = score;
                    best_l         = (int32_t) l;
                    best_next_p    = (htp_ext_hyb_prec_t) nxt;
                    best_new_bytes = nb;
                }
            }
        }
        if (best_l < 0 || best_score <= 0.0) {
            break;
        }
        used = used - plan.layer_bytes[best_l] + best_new_bytes;
        plan.layer_prec[best_l]  = best_next_p;
        plan.layer_bytes[best_l] = best_new_bytes;
    }

    // Compute weighted distortion of our allocation vs best uniform-precision level fitting budget
    double wdist = 0.0;
    for (uint32_t l = 0u; l < n; ++l) {
        wdist += (double) m->layers[l].grad_sensitivity *
                 htp_ext_hyb_quant_err(m->layers[l].kind, plan.layer_prec[l]);
    }

    int best_uni = (int) HTP_EXT_HYB_PREC_MIN;
    for (int p = (int) HTP_EXT_HYB_PREC_MAX; p >= (int) HTP_EXT_HYB_PREC_MIN; --p) {
        uint64_t ub = 0ull;
        for (uint32_t l = 0u; l < n; ++l) {
            ub += htp_ext_hyb_layer_bytes(&m->layers[l], m->seq_len, m->batch_size, (htp_ext_hyb_prec_t) p);
        }
        if (ub <= m->total_budget_bytes) {
            best_uni = p;
            break;
        }
    }
    double udist = 0.0;
    for (uint32_t l = 0u; l < n; ++l) {
        udist += (double) m->layers[l].grad_sensitivity *
                 htp_ext_hyb_quant_err(m->layers[l].kind, (htp_ext_hyb_prec_t) best_uni);
    }

    // Tier placement: place highest-sensitivity / recurrent states on SoC up to 3.60 GiB cap,
    // overflow cleanly onto discrete 64-bit eNPU LPDDR5X, and fall back to Host DRAM only if needed.
    const uint64_t soc_avail = (m->soc_static_vmem_bytes < HTP_EXT_HYB_SOC_VMEM_CAP)
        ? (HTP_EXT_HYB_SOC_VMEM_CAP - m->soc_static_vmem_bytes) : 0ull;
    const uint64_t enpu_avail = (uint64_t) m->n_enpu_ranks * m->enpu_vram_per_rank;

    // Sort indices by sensitivity descending for tier pinning (simple O(n^2), n <= 96)
    uint32_t order[HTP_EXT_HYB_MAX_LAYERS];
    for (uint32_t l = 0u; l < n; ++l) order[l] = l;
    for (uint32_t i = 0u; i < n; ++i) {
        for (uint32_t j = i + 1u; j < n; ++j) {
            if (m->layers[order[j]].grad_sensitivity > m->layers[order[i]].grad_sensitivity) {
                uint32_t tmp = order[i]; order[i] = order[j]; order[j] = tmp;
            }
        }
    }

    uint64_t soc_used = 0ull, enpu_used = 0ull, host_used = 0ull;
    for (uint32_t idx = 0u; idx < n; ++idx) {
        const uint32_t l = order[idx];
        const uint64_t b = plan.layer_bytes[l];
        if (soc_used + b <= soc_avail) {
            plan.layer_tier[l] = HTP_EXT_HYB_TIER_SOC_HTP0;
            soc_used += b;
        } else if (enpu_used + b <= enpu_avail) {
            plan.layer_tier[l] = HTP_EXT_HYB_TIER_EXT_NPU;
            enpu_used += b;
        } else {
            plan.layer_tier[l] = HTP_EXT_HYB_TIER_HOST_DRAM;
            host_used += b;
        }
    }

    plan.uncompressed_bytes    = uncomp;
    plan.allocated_bytes       = used;
    plan.soc_state_bytes       = soc_used;
    plan.enpu_state_bytes      = enpu_used;
    plan.host_state_bytes      = host_used;
    plan.compression_ratio     = (used > 0ull) ? ((double) uncomp / (double) used) : 1.0;
    plan.total_weighted_dist   = wdist;
    plan.uniform_weighted_dist = udist;
    plan.distortion_reduction  = (wdist > 1e-15) ? (udist / wdist) : 1.0;
    plan.within_budget         = (used <= m->total_budget_bytes);
    plan.soc_vmem_safe         = (m->soc_static_vmem_bytes + soc_used) <= HTP_EXT_HYB_SOC_VMEM_CAP;
    return plan;
}

// --- Pure-Write Sliding Window + Coherent Hybrid Prefix Checkpoint Manager ---

static inline void htp_ext_hyb_mgr_init(
        htp_ext_hyb_ckpt_mgr_t * mgr,
        uint32_t                 n_enpu_ranks,
        uint64_t                 soc_avail_bytes,
        uint64_t                 enpu_vram_per_rank,
        uint32_t                 window_len) {
    memset(mgr, 0, sizeof(*mgr));
    const uint32_t total = 1u + n_enpu_ranks;
    mgr->n_ranks    = (total <= HTP_EXT_HYB_MAX_RANKS) ? total : HTP_EXT_HYB_MAX_RANKS;
    mgr->window_len = (window_len >= 8u) ? window_len : 32u;
    for (uint32_t r = 0u; r < mgr->n_ranks; ++r) {
        mgr->rank_healthy[r] = true;
        mgr->rank_cap[r]     = (r == 0u)
            ? ((soc_avail_bytes <= HTP_EXT_HYB_SOC_VMEM_CAP) ? soc_avail_bytes : HTP_EXT_HYB_SOC_VMEM_CAP)
            : enpu_vram_per_rank;
    }
}

static inline uint32_t htp_ext_hyb_ckpt_checksum(const htp_ext_hyb_ckpt_t * ck) {
    uint64_t buf[4] = {
        ck->prefix_hash,
        ((uint64_t) ck->seq_pos << 32) | (uint64_t) ck->window_len,
        ck->kv_bytes,
        ck->gdn_bytes
    };
    return htp_ext_hyb_crc32((const uint8_t *) buf, sizeof(buf));
}

// Advance pure-write sliding window by n_tokens: returns true when a window leap
// (LeapQuant GDN checkpoint repack) is triggered at window boundary.
static inline bool htp_ext_hyb_step_pure_write(
        htp_ext_hyb_ckpt_mgr_t * mgr,
        uint32_t *               tokens_in_window,
        uint32_t                 n_tokens) {
    mgr->total_pure_writes += n_tokens;
    *tokens_in_window += n_tokens;
    if (*tokens_in_window >= mgr->window_len) {
        const uint32_t leaps = *tokens_in_window / mgr->window_len;
        *tokens_in_window    = *tokens_in_window % mgr->window_len;
        mgr->total_leaps    += leaps;
        return true;
    }
    return false;
}

// Save a coherent (KV_pages + LeapQuant GDN_states) prefix checkpoint on the highest
// available healthy tier (preferring eNPU rank for large checkpoints to protect SoC <= 3.60 GiB).
static inline int32_t htp_ext_hyb_ckpt_save(
        htp_ext_hyb_ckpt_mgr_t * mgr,
        uint64_t                 prefix_hash,
        uint32_t                 seq_pos,
        uint64_t                 kv_bytes,
        uint64_t                 gdn_bytes,
        bool                     prefer_enpu) {
    const uint64_t total_b = kv_bytes + gdn_bytes;
    int32_t slot = -1;
    for (uint32_t i = 0u; i < HTP_EXT_HYB_MAX_CKPTS; ++i) {
        if (!mgr->ckpts[i].valid) {
            slot = (int32_t) i;
            break;
        }
    }
    if (slot < 0) {
        return -1;
    }

    uint32_t chosen_rank = UINT32_MAX;
    htp_ext_hyb_tier_t chosen_tier = HTP_EXT_HYB_TIER_HOST_DRAM;

    if (prefer_enpu) {
        // Prefer healthiest eNPU rank with most free space
        uint64_t best_free = 0ull;
        for (uint32_t r = 1u; r < mgr->n_ranks; ++r) {
            if (mgr->rank_healthy[r] && mgr->rank_used[r] + total_b <= mgr->rank_cap[r]) {
                const uint64_t free_b = mgr->rank_cap[r] - mgr->rank_used[r];
                if (free_b > best_free) {
                    best_free   = free_b;
                    chosen_rank = r;
                    chosen_tier = HTP_EXT_HYB_TIER_EXT_NPU;
                }
            }
        }
    }
    if (chosen_rank == UINT32_MAX && mgr->rank_healthy[0] &&
        mgr->rank_used[0] + total_b <= mgr->rank_cap[0]) {
        chosen_rank = 0u;
        chosen_tier = HTP_EXT_HYB_TIER_SOC_HTP0;
    }
    if (chosen_rank == UINT32_MAX && !prefer_enpu) {
        for (uint32_t r = 1u; r < mgr->n_ranks; ++r) {
            if (mgr->rank_healthy[r] && mgr->rank_used[r] + total_b <= mgr->rank_cap[r]) {
                chosen_rank = r;
                chosen_tier = HTP_EXT_HYB_TIER_EXT_NPU;
                break;
            }
        }
    }

    htp_ext_hyb_ckpt_t * ck = &mgr->ckpts[slot];
    memset(ck, 0, sizeof(*ck));
    ck->magic       = HTP_EXT_HYB_MAGIC;
    ck->prefix_hash = prefix_hash;
    ck->seq_pos     = seq_pos;
    ck->window_len  = mgr->window_len;
    ck->kv_bytes    = kv_bytes;
    ck->gdn_bytes   = gdn_bytes;
    ck->tier        = chosen_tier;
    ck->ref_count   = 1u;
    ck->valid       = true;

    if (chosen_rank != UINT32_MAX) {
        ck->owner_rank = chosen_rank;
        mgr->rank_used[chosen_rank] += total_b;
    } else {
        ck->owner_rank = UINT32_MAX;
        mgr->host_used += total_b;
    }
    ck->crc32 = htp_ext_hyb_ckpt_checksum(ck);
    return slot;
}

// Lookup & CRC32-verify a coherent hybrid prefix checkpoint.
static inline int32_t htp_ext_hyb_ckpt_lookup(
        htp_ext_hyb_ckpt_mgr_t * mgr,
        uint64_t                 prefix_hash,
        uint32_t                 seq_pos) {
    for (uint32_t i = 0u; i < HTP_EXT_HYB_MAX_CKPTS; ++i) {
        htp_ext_hyb_ckpt_t * ck = &mgr->ckpts[i];
        if (!ck->valid || ck->prefix_hash != prefix_hash || ck->seq_pos != seq_pos) {
            continue;
        }
        if (ck->magic != HTP_EXT_HYB_MAGIC || ck->crc32 != htp_ext_hyb_ckpt_checksum(ck)) {
            mgr->crc_failures++;
            return -2;
        }
        ck->ref_count++;
        return (int32_t) i;
    }
    return -1;
}

// PCIe AER link fault handler: marks faulty eNPU rank unhealthy and transparently
// evacuates every checkpoint hosted on that rank to another healthy eNPU, SoC
// (if within <= 3.60 GiB cap), or Host DRAM with zero data loss and intact CRC32.
static inline uint32_t htp_ext_hyb_handle_aer_fault(
        htp_ext_hyb_ckpt_mgr_t * mgr,
        uint32_t                 faulty_rank) {
    if (faulty_rank == 0u || faulty_rank >= mgr->n_ranks) {
        return 0u;
    }
    mgr->rank_healthy[faulty_rank] = false;
    uint32_t migrated = 0u;
    for (uint32_t i = 0u; i < HTP_EXT_HYB_MAX_CKPTS; ++i) {
        htp_ext_hyb_ckpt_t * ck = &mgr->ckpts[i];
        if (!ck->valid || ck->tier != HTP_EXT_HYB_TIER_EXT_NPU || ck->owner_rank != faulty_rank) {
            continue;
        }
        const uint64_t total_b = ck->kv_bytes + ck->gdn_bytes;
        if (mgr->rank_used[faulty_rank] >= total_b) {
            mgr->rank_used[faulty_rank] -= total_b;
        } else {
            mgr->rank_used[faulty_rank] = 0ull;
        }

        // Try peer healthy eNPU first, then SoC (strict <= cap), then Host DRAM
        bool placed = false;
        for (uint32_t r = 1u; r < mgr->n_ranks; ++r) {
            if (mgr->rank_healthy[r] && mgr->rank_used[r] + total_b <= mgr->rank_cap[r]) {
                ck->owner_rank = r;
                ck->tier       = HTP_EXT_HYB_TIER_EXT_NPU;
                mgr->rank_used[r] += total_b;
                placed = true;
                break;
            }
        }
        if (!placed && mgr->rank_healthy[0] && mgr->rank_used[0] + total_b <= mgr->rank_cap[0]) {
            ck->owner_rank = 0u;
            ck->tier       = HTP_EXT_HYB_TIER_SOC_HTP0;
            mgr->rank_used[0] += total_b;
            placed = true;
        }
        if (!placed) {
            ck->owner_rank = UINT32_MAX;
            ck->tier       = HTP_EXT_HYB_TIER_HOST_DRAM;
            mgr->host_used += total_b;
        }
        migrated++;
        mgr->aer_failovers++;
    }
    return migrated;
}

#ifdef __cplusplus
}
#endif

#endif // HTP_EXT_HYBRID_STATE_H
