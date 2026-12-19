#ifndef HTP_EXT_SPEC_MTP_H
#define HTP_EXT_SPEC_MTP_H

// External NPU Phase 18: Eagle-3 / MTP Tree Speculative Verification
// and Draft-Guided Speculative MoE Cold-Expert PCIe/MHI Prefetcher.
//
// Targets heterogeneous Qualcomm SoC (HTP0, <= 3.60 GiB safe vmem ceiling)
// paired with a discrete PCIe/MHI external Hexagon NPU (16-32 GiB LPDDR5X).
// Exploits HMX W8A8 free-compute batching (N=8..32 tree nodes verified at
// near-N=1 weight-bandwidth cost) and overlaps draft-router MoE cold-expert
// prefetches across PCIe/MHI with tree verification.

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HTP_EXT_SPEC_MAX_NODES          32u
#define HTP_EXT_SPEC_MAX_DEPTH          8u
#define HTP_EXT_SPEC_MAX_TOPK           8u
#define HTP_EXT_SPEC_MAX_EXPERTS        256u
#define HTP_EXT_SPEC_SOC_VMEM_CAP_BYTES 3865470566ull // 3.60 GiB safe SoC CDSP limit
#define HTP_EXT_SPEC_AER_RETRY_STEPS    8u
#define HTP_EXT_SPEC_BYPASS_PROBE_STEPS 4u

typedef struct {
    int32_t  token_id;
    int8_t   parent_idx;                       // -1 for root (depth 0)
    uint8_t  depth;                            // 0 for root, 1..MAX_DEPTH for drafts
    float    survival_prob;                    // cumulative branch probability in (0, 1]
    uint32_t ancestor_mask;                    // bit i set iff node i is ancestor or self
    uint16_t kv_slot;                          // assigned temporary KV slot for verify
    uint8_t  n_pred_experts;
    uint16_t pred_experts[HTP_EXT_SPEC_MAX_TOPK];
} htp_ext_spec_node_t;

typedef struct {
    uint32_t            n_nodes;
    uint32_t            max_depth;
    uint32_t            base_kv_pos;
    htp_ext_spec_node_t nodes[HTP_EXT_SPEC_MAX_NODES];
} htp_ext_spec_tree_t;

typedef struct {
    uint32_t accepted_len;                     // number of committed tokens (including bonus)
    uint32_t accepted_nodes[HTP_EXT_SPEC_MAX_DEPTH + 1u];
    int32_t  committed_tokens[HTP_EXT_SPEC_MAX_DEPTH + 1u];
    uint16_t compact_src_slots[HTP_EXT_SPEC_MAX_DEPTH + 1u];
    uint16_t compact_dst_slots[HTP_EXT_SPEC_MAX_DEPTH + 1u];
    uint32_t pruned_slots;
    int32_t  bonus_token;
} htp_ext_spec_verify_result_t;

typedef struct {
    float    soc_vmem_used_gb;
    float    soc_vmem_cap_gb;                  // <= 3.60 GiB hard ceiling
    float    enpu_vram_gb;                     // discrete LPDDR5X (e.g. 16.0 or 32.0 GiB)
    float    enpu_bw_gbps;                     // discrete LPDDR5X bandwidth
    float    pcie_bw_gbps;                     // effective PCIe/MHI payload bandwidth
    float    mhi_rtt_us;                       // MHI command doorbell round-trip
    float    weight_bytes_per_step_gb;         // active weights read per decode verify
    float    hmx_mac_us_per_tok;               // incremental HMX compute per batch token
    float    draft_us_per_depth;               // SoC draft / MTP head latency per depth
    float    act_bytes_per_tok;                // compressed activation transfer per token
} htp_ext_spec_hw_profile_t;

typedef struct {
    uint32_t tree_width;                       // branching factor (1 = linear chain, 2..4 = tree)
    uint32_t tree_depth;                       // speculative depth (1..6)
    uint32_t max_nodes;                        // <= HTP_EXT_SPEC_MAX_NODES
    float    ema_alpha;                        // smoothed single-token acceptance rate
    float    ema_decay;
    bool     aer_fault_active;
    uint32_t aer_cooldown;
    uint32_t bypass_steps;
    bool     thermal_derated;
    uint64_t total_steps;
    uint64_t total_committed_tokens;
    uint64_t total_tree_nodes_verified;
    uint64_t aer_fallbacks;
} htp_ext_spec_controller_t;

typedef struct {
    uint32_t n_experts;
    uint32_t hot_capacity;                     // experts resident in hot bank
    uint32_t max_prefetch_budget;              // max cold experts prefetched per layer
    float    expert_size_mb;                   // size of one quantized expert
    uint64_t soc_vmem_used_bytes;
    uint64_t soc_vmem_cap_bytes;
    uint8_t  hot_bitmap[HTP_EXT_SPEC_MAX_EXPERTS];
    uint8_t  prefetched_bitmap[HTP_EXT_SPEC_MAX_EXPERTS];
    uint16_t prefetch_queue[HTP_EXT_SPEC_MAX_EXPERTS];
    uint32_t prefetch_queue_len;
    // Telemetry
    uint64_t raw_cold_requests;
    uint64_t dedup_saved;
    uint64_t prefetches_issued;
    uint64_t prefetch_hits;
    uint64_t cold_misses_base;
    uint64_t cold_misses_after;
    double   stall_us_base;
    double   stall_us_after;
} htp_ext_moe_spec_prefetch_t;

static inline void htp_ext_spec_tree_init(htp_ext_spec_tree_t * tree, uint32_t base_kv_pos) {
    memset(tree, 0, sizeof(*tree));
    tree->base_kv_pos = base_kv_pos;
}

static inline int32_t htp_ext_spec_tree_add_node(
        htp_ext_spec_tree_t * tree,
        int32_t               token_id,
        int8_t                parent_idx,
        float                 step_prob,
        const uint16_t *      pred_experts,
        uint8_t               n_pred_experts) {
    if (tree->n_nodes >= HTP_EXT_SPEC_MAX_NODES) {
        return -1;
    }
    const uint32_t idx = tree->n_nodes;
    htp_ext_spec_node_t * nd = &tree->nodes[idx];
    nd->token_id   = token_id;
    nd->parent_idx = parent_idx;
    nd->kv_slot    = (uint16_t)(tree->base_kv_pos + idx);

    if (parent_idx < 0) {
        if (idx != 0u) {
            return -1; // only node 0 may be root
        }
        nd->depth         = 0u;
        nd->survival_prob = 1.0f;
        nd->ancestor_mask = 1u;
    } else {
        if ((uint32_t) parent_idx >= idx) {
            return -1; // topological order required
        }
        const htp_ext_spec_node_t * par = &tree->nodes[(uint32_t) parent_idx];
        if (par->depth + 1u > HTP_EXT_SPEC_MAX_DEPTH) {
            return -1;
        }
        nd->depth         = (uint8_t)(par->depth + 1u);
        nd->survival_prob = par->survival_prob * (step_prob > 0.0f ? (step_prob < 1.0f ? step_prob : 1.0f) : 0.0f);
        nd->ancestor_mask = par->ancestor_mask | (1u << idx);
    }

    if (nd->depth > tree->max_depth) {
        tree->max_depth = nd->depth;
    }

    uint8_t k = n_pred_experts > HTP_EXT_SPEC_MAX_TOPK ? (uint8_t) HTP_EXT_SPEC_MAX_TOPK : n_pred_experts;
    nd->n_pred_experts = k;
    for (uint8_t i = 0; i < k; ++i) {
        nd->pred_experts[i] = pred_experts[i];
    }

    tree->n_nodes = idx + 1u;
    return (int32_t) idx;
}

// Verify tree topology invariants: node 0 is root, every node's ancestor_mask
// matches exact parent chain and is strictly lower-triangular (causal).
static inline bool htp_ext_spec_tree_validate_masks(const htp_ext_spec_tree_t * tree) {
    if (tree->n_nodes == 0u || tree->n_nodes > HTP_EXT_SPEC_MAX_NODES) {
        return false;
    }
    if (tree->nodes[0].parent_idx != -1 || tree->nodes[0].depth != 0u || tree->nodes[0].ancestor_mask != 1u) {
        return false;
    }
    for (uint32_t i = 1u; i < tree->n_nodes; ++i) {
        const htp_ext_spec_node_t * nd = &tree->nodes[i];
        if (nd->parent_idx < 0 || (uint32_t) nd->parent_idx >= i) {
            return false;
        }
        uint32_t expected = 1u << i;
        int8_t cur = nd->parent_idx;
        uint32_t depth = 0u;
        while (cur >= 0) {
            expected |= (1u << (uint32_t) cur);
            cur = tree->nodes[(uint32_t) cur].parent_idx;
            depth++;
            if (depth > HTP_EXT_SPEC_MAX_DEPTH) {
                return false;
            }
        }
        if (expected != nd->ancestor_mask || depth != nd->depth) {
            return false;
        }
        // Causal check: no node may attend to a future index > i.
        if (i + 1u < 32u && (nd->ancestor_mask >> (i + 1u)) != 0u) {
            return false;
        }
    }
    return true;
}

// Greedy exact tree verification against target model predictions target_next[node_idx].
// Walks from root node 0: if target_next[cur] matches any child of cur, accept that
// child and continue; otherwise emit target_next[cur] as bonus token and stop.
// Produces contiguous KV compaction map so pruned sibling KV slots are reclaimed.
static inline void htp_ext_spec_tree_verify(
        const htp_ext_spec_tree_t *    tree,
        const int32_t *                target_next,
        htp_ext_spec_verify_result_t * res) {
    memset(res, 0, sizeof(*res));
    if (tree->n_nodes == 0u) {
        return;
    }

    uint32_t cur = 0u;
    uint32_t len = 0u;

    // Root node 0 represents the already-committed prompt tail token whose KV is kept at base_kv_pos.
    res->accepted_nodes[0]    = 0u;
    res->compact_src_slots[0] = tree->nodes[0].kv_slot;
    res->compact_dst_slots[0] = (uint16_t) tree->base_kv_pos;

    while (len < HTP_EXT_SPEC_MAX_DEPTH) {
        const int32_t want = target_next[cur];
        int32_t match = -1;
        for (uint32_t i = cur + 1u; i < tree->n_nodes; ++i) {
            if (tree->nodes[i].parent_idx == (int8_t) cur && tree->nodes[i].token_id == want) {
                match = (int32_t) i;
                break;
            }
        }
        if (match < 0) {
            res->committed_tokens[len] = want;
            res->bonus_token           = want;
            len++;
            break;
        }
        res->committed_tokens[len] = want;
        len++;
        res->accepted_nodes[len]    = (uint32_t) match;
        res->compact_src_slots[len] = tree->nodes[(uint32_t) match].kv_slot;
        res->compact_dst_slots[len] = (uint16_t)(tree->base_kv_pos + len);
        cur = (uint32_t) match;

        // Check if leaf node reached: emit leaf's target prediction as bonus token.
        bool has_child = false;
        for (uint32_t i = cur + 1u; i < tree->n_nodes; ++i) {
            if (tree->nodes[i].parent_idx == (int8_t) cur) {
                has_child = true;
                break;
            }
        }
        if (!has_child) {
            res->committed_tokens[len] = target_next[cur];
            res->bonus_token           = target_next[cur];
            len++;
            break;
        }
    }

    res->accepted_len = len;
    // Accepted KV states are root + (len - 1) draft matches = len slots total; remaining tree nodes are pruned.
    const uint32_t kept_nodes = (len <= tree->n_nodes) ? len : tree->n_nodes;
    res->pruned_slots = tree->n_nodes - kept_nodes;
}

// Compute step latency (us) for verifying N tree nodes on discrete eNPU HMX W8A8 over PCIe/MHI.
static inline double htp_ext_spec_verify_latency_us(
        const htp_ext_spec_hw_profile_t * hw,
        uint32_t                          n_nodes,
        uint32_t                          depth) {
    const double weight_us = ((double) hw->weight_bytes_per_step_gb / (double) hw->enpu_bw_gbps) * 1.0e6;
    const double hmx_us    = (double) n_nodes * (double) hw->hmx_mac_us_per_tok;
    const double wire_us   = (double) hw->mhi_rtt_us +
                             (((double) n_nodes * (double) hw->act_bytes_per_tok) /
                              ((double) hw->pcie_bw_gbps * 1.0e9)) * 1.0e6;
    const double draft_us  = (double) depth * (double) hw->draft_us_per_depth;
    // HMX verify overlaps with activation wire DMA except MHI RTT; draft runs sequentially before verify.
    const double verify_us = (weight_us + hmx_us > wire_us) ? (weight_us + hmx_us + (double) hw->mhi_rtt_us) : wire_us;
    return draft_us + verify_us;
}

// Analytical expected accepted tokens for a balanced W-ary tree of depth D
// given top-1 acceptance p1 and sibling cover boost p_sib = 1 - (1 - p1)^W (clamped <= 0.98).
static inline double htp_ext_spec_expected_accepted(uint32_t width, uint32_t depth, double p1) {
    if (depth == 0u || width == 0u) {
        return 1.0;
    }
    // Geometric decay for top-k sibling hit probability: each additional sibling captures diminishing tail mass.
    double p_step = p1;
    double rem = 1.0 - p1;
    for (uint32_t w = 1u; w < width; ++w) {
        double gain = rem * (p1 * 0.45 / (double) w);
        p_step += gain;
        rem -= gain;
    }
    if (p_step > 0.98) {
        p_step = 0.98;
    }
    double expected = 1.0; // bonus token is always guaranteed
    double cur_p = 1.0;
    for (uint32_t d = 0u; d < depth; ++d) {
        cur_p *= p_step;
        expected += cur_p;
    }
    return expected;
}

static inline void htp_ext_spec_controller_init(
        htp_ext_spec_controller_t * ctrl,
        uint32_t                    init_width,
        uint32_t                    init_depth) {
    memset(ctrl, 0, sizeof(*ctrl));
    ctrl->tree_width = init_width ? init_width : 2u;
    ctrl->tree_depth = init_depth ? init_depth : 4u;
    ctrl->max_nodes  = HTP_EXT_SPEC_MAX_NODES;
    ctrl->ema_alpha  = 0.70f;
    ctrl->ema_decay  = 0.20f;
}

// Count tree nodes for a balanced W-ary tree of depth D capped at max_nodes.
static inline uint32_t htp_ext_spec_tree_node_count(uint32_t width, uint32_t depth, uint32_t max_nodes) {
    uint32_t total = 1u;
    uint32_t level = 1u;
    for (uint32_t d = 0u; d < depth; ++d) {
        level *= width;
        if (total + level >= max_nodes) {
            return max_nodes;
        }
        total += level;
    }
    return total;
}

// Update controller after one verify step and select best (width, depth) maximizing tok/s.
static inline void htp_ext_spec_controller_update(
        htp_ext_spec_controller_t *       ctrl,
        const htp_ext_spec_hw_profile_t * hw,
        uint32_t                          accepted_len,
        uint32_t                          nodes_verified) {
    ctrl->total_steps++;
    ctrl->total_committed_tokens    += accepted_len;
    ctrl->total_tree_nodes_verified += nodes_verified;

    bool aer_just_cleared = false;
    if (ctrl->aer_fault_active) {
        if (ctrl->aer_cooldown > 0u) {
            ctrl->aer_cooldown--;
        }
        if (ctrl->aer_cooldown == 0u) {
            ctrl->aer_fault_active = false;
            aer_just_cleared       = true;
        } else {
            ctrl->tree_width = 1u;
            ctrl->tree_depth = 0u;
            return;
        }
    }

    if (ctrl->tree_depth == 0u && !aer_just_cleared) {
        ctrl->bypass_steps++;
        if (ctrl->bypass_steps >= HTP_EXT_SPEC_BYPASS_PROBE_STEPS) {
            // Periodically re-probe with a lightweight 1x2 chain to detect acceptance recovery.
            ctrl->bypass_steps = 0u;
            ctrl->tree_width   = 1u;
            ctrl->tree_depth   = 2u;
        }
        return;
    }

    ctrl->bypass_steps = 0u;
    if (!aer_just_cleared && ctrl->tree_depth > 0u) {
        const float step_rate = (float)(accepted_len > 0u ? accepted_len - 1u : 0u) / (float) ctrl->tree_depth;
        const float clamped = step_rate < 0.0f ? 0.0f : (step_rate > 1.0f ? 1.0f : step_rate);
        ctrl->ema_alpha = (1.0f - ctrl->ema_decay) * ctrl->ema_alpha + ctrl->ema_decay * clamped;
    }

    const uint32_t node_cap = ctrl->thermal_derated ? 12u : ctrl->max_nodes;
    double best_tps = 0.0;
    uint32_t best_w = 1u;
    uint32_t best_d = 0u;

    // Evaluate AR baseline (depth=0) and candidate (width, depth) trees fitting HMX N<=32.
    {
        const double ar_us = htp_ext_spec_verify_latency_us(hw, 1u, 0u);
        best_tps = 1.0e6 / ar_us;
    }
    for (uint32_t w = 1u; w <= 4u; ++w) {
        for (uint32_t d = 1u; d <= 6u; ++d) {
            const uint32_t n = htp_ext_spec_tree_node_count(w, d, node_cap);
            if (n > node_cap) {
                continue;
            }
            const double exp_acc = htp_ext_spec_expected_accepted(w, d, (double) ctrl->ema_alpha);
            const double lat_us  = htp_ext_spec_verify_latency_us(hw, n, d);
            const double tps     = (exp_acc * 1.0e6) / lat_us;
            if (tps > best_tps) {
                best_tps = tps;
                best_w   = w;
                best_d   = d;
            }
        }
    }
    ctrl->tree_width = best_w;
    ctrl->tree_depth = best_d;
}

static inline void htp_ext_spec_trigger_aer_fault(htp_ext_spec_controller_t * ctrl) {
    ctrl->aer_fault_active = true;
    ctrl->aer_cooldown     = HTP_EXT_SPEC_AER_RETRY_STEPS;
    ctrl->tree_width       = 1u;
    ctrl->tree_depth       = 0u;
    ctrl->aer_fallbacks++;
}

// ============================================================================
// Draft-Guided Speculative MoE Cold-Expert PCIe/MHI Prefetcher
// ============================================================================

static inline void htp_ext_moe_spec_prefetch_init(
        htp_ext_moe_spec_prefetch_t * pf,
        uint32_t                      n_experts,
        uint32_t                      hot_capacity,
        uint32_t                      max_prefetch_budget,
        float                         expert_size_mb,
        uint64_t                      soc_base_vmem_bytes) {
    memset(pf, 0, sizeof(*pf));
    pf->n_experts           = n_experts > HTP_EXT_SPEC_MAX_EXPERTS ? HTP_EXT_SPEC_MAX_EXPERTS : n_experts;
    pf->hot_capacity        = hot_capacity;
    pf->max_prefetch_budget = max_prefetch_budget;
    pf->expert_size_mb      = expert_size_mb;
    pf->soc_vmem_cap_bytes  = HTP_EXT_SPEC_SOC_VMEM_CAP_BYTES;
    pf->soc_vmem_used_bytes = soc_base_vmem_bytes;
    // Mark first hot_capacity experts as initially resident in hot cache.
    for (uint32_t e = 0u; e < pf->hot_capacity && e < pf->n_experts; ++e) {
        pf->hot_bitmap[e] = 1u;
    }
}

// Enforce strict <= 3.60 GiB SoC CDSP vmem ceiling before staging any cold expert locally.
static inline bool htp_ext_moe_spec_vmem_safe(const htp_ext_moe_spec_prefetch_t * pf, uint32_t extra_experts) {
    const uint64_t extra_bytes = (uint64_t)((double) extra_experts * (double) pf->expert_size_mb * 1024.0 * 1024.0);
    return (pf->soc_vmem_used_bytes + extra_bytes) <= pf->soc_vmem_cap_bytes;
}

// Plan deduplicated, probability-ranked cold-expert PCIe prefetches across all active tree nodes.
static inline uint32_t htp_ext_moe_spec_plan_prefetch(
        htp_ext_moe_spec_prefetch_t * pf,
        const htp_ext_spec_tree_t *   tree,
        bool                          aer_fault_active) {
    memset(pf->prefetched_bitmap, 0, sizeof(pf->prefetched_bitmap));
    pf->prefetch_queue_len = 0u;
    if (aer_fault_active) {
        return 0u; // abort speculative PCIe prefetches during AER fault
    }

    float score[HTP_EXT_SPEC_MAX_EXPERTS];
    uint8_t seen[HTP_EXT_SPEC_MAX_EXPERTS];
    memset(score, 0, sizeof(score));
    memset(seen, 0, sizeof(seen));

    uint32_t unique_cold = 0u;
    for (uint32_t i = 0u; i < tree->n_nodes; ++i) {
        const htp_ext_spec_node_t * nd = &tree->nodes[i];
        for (uint8_t k = 0u; k < nd->n_pred_experts; ++k) {
            const uint16_t eid = nd->pred_experts[k];
            if (eid >= pf->n_experts || pf->hot_bitmap[eid]) {
                continue;
            }
            pf->raw_cold_requests++;
            if (seen[eid]) {
                pf->dedup_saved++;
            } else {
                seen[eid] = 1u;
                unique_cold++;
            }
            score[eid] += nd->survival_prob;
        }
    }

    // Clamp prefetch budget by strict SoC vmem guardrail.
    uint32_t max_allowed = pf->max_prefetch_budget;
    while (max_allowed > 0u && !htp_ext_moe_spec_vmem_safe(pf, max_allowed)) {
        max_allowed--;
    }

    // Greedy top-budget selection by summed branch survival score.
    uint32_t issued = 0u;
    while (issued < max_allowed && issued < unique_cold) {
        int32_t best_e = -1;
        float   best_s = -1.0f;
        for (uint32_t e = 0u; e < pf->n_experts; ++e) {
            if (seen[e] && !pf->prefetched_bitmap[e] && score[e] > best_s) {
                best_s = score[e];
                best_e = (int32_t) e;
            }
        }
        if (best_e < 0) {
            break;
        }
        pf->prefetched_bitmap[(uint32_t) best_e] = 1u;
        pf->prefetch_queue[issued++]             = (uint16_t) best_e;
    }

    pf->prefetch_queue_len = issued;
    pf->prefetches_issued += issued;
    return issued;
}

// Account actual cold-expert misses & PCIe stall latency on the committed path.
static inline void htp_ext_moe_spec_record_actual(
        htp_ext_moe_spec_prefetch_t * pf,
        const uint16_t *              actual_experts,
        uint32_t                      n_actual,
        double                        pcie_bw_gbps,
        double                        overlap_fraction) {
    const double expert_gb = (double) pf->expert_size_mb / 1024.0;
    const double single_miss_us = (expert_gb / pcie_bw_gbps) * 1.0e6;
    const double hidden_miss_us = single_miss_us * (1.0 - overlap_fraction);

    for (uint32_t i = 0u; i < n_actual; ++i) {
        const uint16_t eid = actual_experts[i];
        if (eid >= pf->n_experts || pf->hot_bitmap[eid]) {
            continue;
        }
        pf->cold_misses_base++;
        pf->stall_us_base += single_miss_us;
        if (pf->prefetched_bitmap[eid]) {
            pf->prefetch_hits++;
            pf->stall_us_after += hidden_miss_us;
        } else {
            pf->cold_misses_after++;
            pf->stall_us_after += single_miss_us;
        }
    }
}

#ifdef __cplusplus
}
#endif

#endif // HTP_EXT_SPEC_MTP_H
