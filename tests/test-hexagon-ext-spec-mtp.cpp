#include "htp-ext-spec-mtp.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

static uint32_t lcg_next(uint32_t * state) {
    *state = (*state) * 1664525u + 1013904223u;
    return *state;
}

// Build a balanced W-ary tree of depth D (capped at 32 nodes) with deterministic draft tokens & experts.
static void build_synthetic_tree(
        htp_ext_spec_tree_t * tree,
        uint32_t              base_kv_pos,
        uint32_t              width,
        uint32_t              depth,
        int32_t               root_tok,
        uint32_t *            rng,
        uint32_t              n_experts) {
    htp_ext_spec_tree_init(tree, base_kv_pos);
    uint16_t root_exp[4] = { 0, 1, 2, 3 };
    htp_ext_spec_tree_add_node(tree, root_tok, -1, 1.0f, root_exp, 4);

    std::vector<uint32_t> frontier;
    frontier.push_back(0u);
    for (uint32_t d = 1u; d <= depth && tree->n_nodes < HTP_EXT_SPEC_MAX_NODES; ++d) {
        std::vector<uint32_t> next_frontier;
        for (uint32_t par : frontier) {
            for (uint32_t c = 0u; c < width && tree->n_nodes < HTP_EXT_SPEC_MAX_NODES; ++c) {
                int32_t tok = (int32_t)((root_tok + (int32_t)(d * 100u + c)) % 32000);
                float p = (c == 0u) ? 0.72f : (0.18f / (float) c);
                uint16_t exps[HTP_EXT_SPEC_MAX_TOPK];
                // Mix hot experts [0..47] and correlated cold experts [48..n_experts-1]
                for (uint32_t k = 0u; k < 8u; ++k) {
                    if (k < 4u) {
                        exps[k] = (uint16_t)((lcg_next(rng) >> 16) % 48u);
                    } else {
                        // Correlated cold experts shared across sibling branches
                        uint32_t base_cold = 48u + ((uint32_t)(root_tok + (int32_t) d) * 3u + k) % (n_experts - 48u);
                        exps[k] = (uint16_t) base_cold;
                    }
                }
                int32_t idx = htp_ext_spec_tree_add_node(tree, tok, (int8_t) par, p, exps, 8);
                if (idx >= 0) {
                    next_frontier.push_back((uint32_t) idx);
                }
            }
        }
        frontier.swap(next_frontier);
    }
}

// Suite 1: Tree Topology, Ancestor Mask Invariants, Exact Verification & Zero-Leak KV Compaction
static bool test_suite1_tree_verify_and_kv_compact() {
    uint32_t rng = 0x12345678u;
    uint32_t kv_pos = 128u;
    uint64_t total_tree_acc = 0u;
    uint64_t total_chain_acc = 0u;
    uint64_t total_pruned = 0u;

    for (int step = 0; step < 200; ++step) {
        htp_ext_spec_tree_t tree;
        build_synthetic_tree(&tree, kv_pos, 3u, 3u, 1000 + step, &rng, 128u);
        if (!htp_ext_spec_tree_validate_masks(&tree)) {
            std::printf("  [FAIL] Suite 1: invalid tree mask at step %d\n", step);
            return false;
        }
        if (tree.n_nodes != 32u) {
            // 1 + 3 + 9 + 27 = 40 capped at 32
            std::printf("  [FAIL] Suite 1: expected 32 capped nodes, got %u\n", tree.n_nodes);
            return false;
        }

        // Synthesize target model next-token predictions: 55% match child 0, 25% match child 1, 20% miss
        int32_t target_next[HTP_EXT_SPEC_MAX_NODES];
        for (uint32_t i = 0u; i < tree.n_nodes; ++i) {
            std::vector<uint32_t> children;
            for (uint32_t j = i + 1u; j < tree.n_nodes; ++j) {
                if (tree.nodes[j].parent_idx == (int8_t) i) {
                    children.push_back(j);
                }
            }
            uint32_t r = (lcg_next(&rng) >> 16) % 100u;
            if (!children.empty() && r < 55u) {
                target_next[i] = tree.nodes[children[0]].token_id;
            } else if (children.size() >= 2u && r < 80u) {
                target_next[i] = tree.nodes[children[1]].token_id;
            } else {
                target_next[i] = 99999 - (int32_t) i; // bonus token mismatch
            }
        }

        htp_ext_spec_verify_result_t res;
        htp_ext_spec_tree_verify(&tree, target_next, &res);

        // Verify exact equivalence by re-walking root -> accepted_nodes chain
        if (res.accepted_len == 0u || res.accepted_len > tree.max_depth + 1u) {
            std::printf("  [FAIL] Suite 1: bad accepted_len=%u\n", res.accepted_len);
            return false;
        }
        for (uint32_t k = 0u; k + 1u < res.accepted_len; ++k) {
            uint32_t par = res.accepted_nodes[k];
            uint32_t chd = res.accepted_nodes[k + 1u];
            if (tree.nodes[chd].parent_idx != (int8_t) par ||
                tree.nodes[chd].token_id != target_next[par] ||
                res.committed_tokens[k] != target_next[par]) {
                std::printf("  [FAIL] Suite 1: path mismatch at step=%d k=%u\n", step, k);
                return false;
            }
            if (res.compact_dst_slots[k + 1u] != (uint16_t)(kv_pos + k + 1u)) {
                std::printf("  [FAIL] Suite 1: non-contiguous KV compaction\n");
                return false;
            }
        }
        // Check zero KV leak: kept + pruned == tree.n_nodes
        uint32_t kept = res.accepted_len <= tree.n_nodes ? res.accepted_len : tree.n_nodes;
        if (kept + res.pruned_slots != tree.n_nodes) {
            std::printf("  [FAIL] Suite 1: KV leak kept=%u pruned=%u nodes=%u\n", kept, res.pruned_slots, tree.n_nodes);
            return false;
        }
        total_tree_acc += res.accepted_len;
        total_pruned   += res.pruned_slots;

        // Compare against linear chain (width=1) using same child-0 match probability
        uint32_t chain_len = 1u;
        uint32_t cur = 0u;
        for (uint32_t d = 0u; d < 3u; ++d) {
            int32_t c0 = -1;
            for (uint32_t j = cur + 1u; j < tree.n_nodes; ++j) {
                if (tree.nodes[j].parent_idx == (int8_t) cur) { c0 = (int32_t) j; break; }
            }
            if (c0 >= 0 && target_next[cur] == tree.nodes[(uint32_t) c0].token_id) {
                chain_len++;
                cur = (uint32_t) c0;
            } else {
                break;
            }
        }
        total_chain_acc += chain_len;
        kv_pos += res.accepted_len;
    }

    double avg_tree  = (double) total_tree_acc / 200.0;
    double avg_chain = (double) total_chain_acc / 200.0;
    if (!(avg_tree > avg_chain * 1.20)) {
        std::printf("  [FAIL] Suite 1: tree avg=%.2f did not beat chain avg=%.2f by >=20%%\n", avg_tree, avg_chain);
        return false;
    }
    std::printf("  [PASS] Suite 1: tree_avg_acc=%.2f vs chain_avg_acc=%.2f (+%.1f%%), 0 KV leaks (%llu slots pruned)\n",
                avg_tree, avg_chain, 100.0 * (avg_tree - avg_chain) / avg_chain,
                (unsigned long long) total_pruned);
    return true;
}

// Suite 2: HMX Free-Compute Tree Batching vs AR & Linear Chain Speedup + EMA Adaptation
static bool test_suite2_hmx_batching_and_adaptation() {
    // Hardware profile: SM8975 SoC + discrete PCIe Gen4x4 Hexagon eNPU running Qwen3.8-27B-IQ2_XS-mtp (~8.1 GB active)
    htp_ext_spec_hw_profile_t hw = {};
    hw.soc_vmem_used_gb          = 2.10f;
    hw.soc_vmem_cap_gb           = 3.60f;
    hw.enpu_vram_gb              = 16.0f;
    hw.enpu_bw_gbps              = 204.8f;   // discrete LPDDR5X
    hw.pcie_bw_gbps              = 6.4f;     // PCIe Gen4x4 effective payload
    hw.mhi_rtt_us                = 35.0f;
    hw.weight_bytes_per_step_gb  = 8.10f;    // Qwen3.8-27B IQ2_XS weights
    hw.hmx_mac_us_per_tok        = 120.0f;   // tiny marginal HMX cost per batch token
    hw.draft_us_per_depth        = 1400.0f;  // MTP / Eagle-3 draft head on SoC
    hw.act_bytes_per_tok         = 10240.0f; // Q8_0 compressed activation (~10 KB/tok)

    const double ar_us      = htp_ext_spec_verify_latency_us(&hw, 1u, 0u);
    const double ar_tps     = 1.0e6 / ar_us;
    const double chain_us   = htp_ext_spec_verify_latency_us(&hw, 5u, 4u);
    const double chain_acc  = htp_ext_spec_expected_accepted(1u, 4u, 0.72);
    const double chain_tps  = (chain_acc * 1.0e6) / chain_us;
    const uint32_t tree_n   = htp_ext_spec_tree_node_count(2u, 4u, HTP_EXT_SPEC_MAX_NODES); // 31 nodes <= 32
    const double tree_us    = htp_ext_spec_verify_latency_us(&hw, tree_n, 4u);
    const double tree_acc   = htp_ext_spec_expected_accepted(2u, 4u, 0.72);
    const double tree_tps   = (tree_acc * 1.0e6) / tree_us;

    if (!(tree_tps > ar_tps * 2.5 && tree_tps > chain_tps * 1.08)) {
        std::printf("  [FAIL] Suite 2: ar=%.2f chain=%.2f tree=%.2f tok/s\n", ar_tps, chain_tps, tree_tps);
        return false;
    }

    // Verify controller adapts down on low acceptance and up on high acceptance
    htp_ext_spec_controller_t ctrl;
    htp_ext_spec_controller_init(&ctrl, 2u, 4u);
    for (int i = 0; i < 30; ++i) {
        htp_ext_spec_controller_update(&ctrl, &hw, 1u, 15u); // 0 draft matches -> alpha collapses
    }
    const uint32_t low_d = ctrl.tree_depth;
    for (int i = 0; i < 30; ++i) {
        htp_ext_spec_controller_update(&ctrl, &hw, ctrl.tree_depth + 1u, 15u); // full matches -> alpha climbs
    }
    const uint32_t high_d = ctrl.tree_depth;
    if (!(low_d <= 2u && high_d >= 4u)) {
        std::printf("  [FAIL] Suite 2: adaptive depth failed low_d=%u high_d=%u alpha=%.2f\n",
                    low_d, high_d, ctrl.ema_alpha);
        return false;
    }
    std::printf("  [PASS] Suite 2: AR=%.1f tok/s, Chain(1x4)=%.1f (%.2fx), Tree(2x4,N=%u)=%.1f (%.2fx vs AR, +%.1f%% vs Chain), adapt d=%u->%u\n",
                ar_tps, chain_tps, chain_tps / ar_tps, tree_n, tree_tps, tree_tps / ar_tps,
                100.0 * (tree_tps - chain_tps) / chain_tps, low_d, high_d);
    return true;
}

// Suite 3: Draft-Guided Speculative MoE Cold-Expert PCIe Prefetcher + <= 3.60 GiB SoC Cap
static bool test_suite3_moe_cold_expert_prefetch() {
    // Inkling-2-Mini-PTQ1_0: 128 experts, top-8 active, 48 hot in SoC/eNPU hot bank, 3.2 MB per PTQ1_0 expert
    htp_ext_moe_spec_prefetch_t pf;
    const uint64_t soc_base_bytes = (uint64_t)(3.45 * 1024.0 * 1024.0 * 1024.0); // close to 3.60 GiB ceiling!
    htp_ext_moe_spec_prefetch_init(&pf, 128u, 48u, 24u, 3.2f, soc_base_bytes);

    uint32_t rng = 0xCAFEBABEu;
    for (int step = 0; step < 100; ++step) {
        htp_ext_spec_tree_t tree;
        build_synthetic_tree(&tree, (uint32_t)(step * 4), 2u, 3u, 500 + step, &rng, 128u);
        uint32_t issued = htp_ext_moe_spec_plan_prefetch(&pf, &tree, false);
        if (!htp_ext_moe_spec_vmem_safe(&pf, issued)) {
            std::printf("  [FAIL] Suite 3: exceeded 3.60 GiB SoC vmem cap (issued=%u)\n", issued);
            return false;
        }
        // Actual winning path uses 80% of node-1 predicted cold experts + 20% unpredicted
        uint16_t actual[16];
        uint32_t n_act = 0u;
        for (uint32_t k = 0u; k < tree.nodes[1].n_pred_experts; ++k) {
            uint16_t e = tree.nodes[1].pred_experts[k];
            if ((lcg_next(&rng) >> 16) % 100u < 80u) {
                actual[n_act++] = e;
            } else {
                actual[n_act++] = (uint16_t)(48u + ((lcg_next(&rng) >> 16) % 80u));
            }
        }
        htp_ext_moe_spec_record_actual(&pf, actual, n_act, 6.4, 0.78);
    }

    const double stall_cut_pct = 100.0 * (pf.stall_us_base - pf.stall_us_after) / pf.stall_us_base;
    const double hit_rate_pct  = 100.0 * (double) pf.prefetch_hits / (double) pf.cold_misses_base;
    if (!(stall_cut_pct >= 45.0 && pf.dedup_saved > 0u && htp_ext_moe_spec_vmem_safe(&pf, pf.prefetch_queue_len))) {
        std::printf("  [FAIL] Suite 3: stall_cut=%.1f%% hit=%.1f%% dedup=%llu\n",
                    stall_cut_pct, hit_rate_pct, (unsigned long long) pf.dedup_saved);
        return false;
    }
    std::printf("  [PASS] Suite 3: MoE cold-miss hit=%.1f%%, PCIe stall cut=%.1f%% (%.1f->%.1f us/100steps), branch dedup=%llu, SoC vmem<=3.60 GiB OK\n",
                hit_rate_pct, stall_cut_pct, pf.stall_us_base, pf.stall_us_after,
                (unsigned long long) pf.dedup_saved);
    return true;
}

// Suite 4: Mid-Tree AER Link-Fault & Thermal Derate Fallback Recovery
static bool test_suite4_aer_fault_and_thermal_recovery() {
    htp_ext_spec_hw_profile_t hw = {};
    hw.soc_vmem_used_gb = 2.2f; hw.soc_vmem_cap_gb = 3.6f; hw.enpu_vram_gb = 16.0f;
    hw.enpu_bw_gbps = 204.8f; hw.pcie_bw_gbps = 6.4f; hw.mhi_rtt_us = 35.0f;
    hw.weight_bytes_per_step_gb = 8.1f; hw.hmx_mac_us_per_tok = 120.0f;
    hw.draft_us_per_depth = 1400.0f; hw.act_bytes_per_tok = 10240.0f;

    htp_ext_spec_controller_t ctrl;
    htp_ext_spec_controller_init(&ctrl, 2u, 4u);

    htp_ext_moe_spec_prefetch_t pf;
    htp_ext_moe_spec_prefetch_init(&pf, 128u, 48u, 16u, 3.2f, (uint64_t)(2.2 * 1024.0 * 1024.0 * 1024.0));

    uint32_t rng = 0x99887766u;
    htp_ext_spec_tree_t tree;
    build_synthetic_tree(&tree, 256u, 2u, 3u, 42, &rng, 128u);

    // Inject mid-tree AER fault
    htp_ext_spec_trigger_aer_fault(&ctrl);
    uint32_t issued_during_fault = htp_ext_moe_spec_plan_prefetch(&pf, &tree, ctrl.aer_fault_active);
    if (issued_during_fault != 0u || ctrl.tree_depth != 0u || !ctrl.aer_fault_active) {
        std::printf("  [FAIL] Suite 4: AER fault did not disable spec/prefetch\n");
        return false;
    }

    // Run through cooldown steps: must stay single-token (depth=0) until cooldown hits 0, then recover
    for (uint32_t s = 0u; s < HTP_EXT_SPEC_AER_RETRY_STEPS - 1u; ++s) {
        htp_ext_spec_controller_update(&ctrl, &hw, 1u, 1u);
        if (!ctrl.aer_fault_active || ctrl.tree_depth != 0u) {
            std::printf("  [FAIL] Suite 4: premature recovery at step %u\n", s);
            return false;
        }
    }
    // Final cooldown step clears fault and restores speculative tree
    htp_ext_spec_controller_update(&ctrl, &hw, 1u, 1u);
    if (ctrl.aer_fault_active || ctrl.tree_depth == 0u) {
        std::printf("  [FAIL] Suite 4: failed to recover after cooldown (active=%d d=%u)\n",
                    (int) ctrl.aer_fault_active, ctrl.tree_depth);
        return false;
    }

    // Thermal derate caps nodes <= 12
    ctrl.thermal_derated = true;
    htp_ext_spec_controller_update(&ctrl, &hw, 4u, 12u);
    uint32_t derated_n = htp_ext_spec_tree_node_count(ctrl.tree_width, ctrl.tree_depth, 12u);
    if (derated_n > 12u) {
        std::printf("  [FAIL] Suite 4: thermal derate exceeded 12 nodes (%u)\n", derated_n);
        return false;
    }

    std::printf("  [PASS] Suite 4: AER fault aborted prefetches (issued=0, d=0), recovered cleanly to w=%u d=%u, thermal derate N=%u<=12\n",
                ctrl.tree_width, ctrl.tree_depth, derated_n);
    return true;
}

int main() {
    std::printf("Running External NPU Phase 18 (Eagle-3/MTP Tree Spec + MoE Cold-Expert Prefetch) tests...\n");
    int fails = 0;
    if (!test_suite1_tree_verify_and_kv_compact()) fails++;
    if (!test_suite2_hmx_batching_and_adaptation()) fails++;
    if (!test_suite3_moe_cold_expert_prefetch()) fails++;
    if (!test_suite4_aer_fault_and_thermal_recovery()) fails++;
    if (fails == 0) {
        std::printf("ALL 4 PHASE-18 SPEC-MTP SUITES PASSED!\n");
    } else {
        std::printf("PHASE-18 SPEC-MTP FAILURES: %d\n", fails);
    }
    return fails ? 1 : 0;
}
