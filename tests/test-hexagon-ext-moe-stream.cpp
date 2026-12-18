#include "htp-ext-moe-stream.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <random>
#include <vector>

using namespace htp_ext_moe;

// Generate correlated cross-layer expert routing trace (hot core + domain-clustered cold Markov chains).
static std::vector<uint32_t> gen_layer_experts(
        uint32_t layer,
        uint32_t batch_tokens,
        uint32_t top_k,
        uint32_t n_experts,
        const std::vector<uint32_t> & prev_layer,
        std::mt19937 & rng,
        uint32_t hot_offset) {
    std::vector<uint32_t> out((size_t) batch_tokens * top_k);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    for (uint32_t t = 0; t < batch_tokens; ++t) {
        std::vector<uint8_t> used(n_experts, 0);
        const uint32_t domain = (uint32_t) (rng() % 6u); // 6 active cold clusters (code/math/chat/etc.)
        for (uint32_t k = 0; k < top_k; ++k) {
            uint32_t e = 0;
            if (k < top_k / 2) {
                e = (hot_offset + (uint32_t) (rng() % 18u)) % n_experts;
            } else if (layer > 0 && !prev_layer.empty() && u01(rng) < 0.85) {
                const uint32_t pe = prev_layer[(size_t) t * top_k + k];
                const uint32_t cluster = (pe >= 32u) ? ((pe - 32u) / 16u) : domain;
                e = 32u + ((cluster * 16u + (k - top_k / 2) + (layer & 3u)) % (n_experts - 32u));
            } else {
                e = 32u + ((domain * 16u + (uint32_t) (rng() % 8u)) % (n_experts - 32u));
            }
            while (used[e]) e = (e + 1u) % n_experts;
            used[e] = 1;
            out[(size_t) t * top_k + k] = e;
        }
    }
    return out;
}

int main() {
    int fails = 0;
    int suites_passed = 0;

    // Suite 1: Inkling-2-Mini / Qwen4-35B-A3B 48L x 128E SoC vmem safety + APEX Markov prefetch overlap
    {
        moe_hw_config cfg{};
        cfg.n_layers            = 48;
        cfg.n_experts           = 128;
        cfg.top_k               = 8;
        cfg.hidden_dim          = 2048;
        cfg.expert_weight_bytes = 2560ull * 1024ull; // 2.5 MiB PTQ1_0/IQ2_XXS
        cfg.enpu_online         = false;             // isolate pure APEX prefetch stall hiding on SoC

        htp_ext_moe_router r_apex{}, r_nopref{};
        r_apex.init(cfg);
        r_nopref.init(cfg);

        std::mt19937 rng(10801);
        for (uint32_t step = 0; step < 30; ++step) {
            std::vector<uint32_t> prev;
            for (uint32_t l = 0; l < cfg.n_layers; ++l) {
                auto exps = gen_layer_experts(l, 1, cfg.top_k, cfg.n_experts, prev, rng, 0);
                r_apex.schedule_layer(l, 1, exps, true);
                r_nopref.schedule_layer(l, 1, exps, false);
                prev = std::move(exps);
            }
        }
        const double vmem_gib = (double) r_apex.stats.soc_vmem_used_b / (1024.0 * 1024.0 * 1024.0);
        const double saved_pct = 100.0 * (r_nopref.stats.total_stall_us - r_apex.stats.total_stall_us) /
                                 (r_nopref.stats.total_stall_us + 1e-9);
        const double pref_hit_rate = 100.0 * (double) r_apex.stats.prefetch_hits /
                                     (double) (r_apex.stats.prefetch_hits + r_apex.stats.cold_stalls + 1);
        const bool vmem_safe = r_apex.stats.soc_vmem_used_b <= SOC_SAFE_VMEM_B;
        std::printf("Suite 1 (48L/128E APEX prefetch SoC-only): hot_slots=%u/L vmem=%.2fGiB(safe=%d) pref_hit=%.1f%% stall_cut=%.1f%%\n",
                    r_apex.hot_slots_per_layer, vmem_gib, (int) vmem_safe, pref_hit_rate, saved_pct);
        if (vmem_safe && pref_hit_rate >= 30.0 && saved_pct >= 30.0) ++suites_passed; else ++fails;
    }

    // Suite 2: Heterogeneous SoC+eNPU Q8_0 compressed All-to-All dispatch & numerical MoE combine accuracy
    {
        moe_hw_config cfg{};
        cfg.n_layers            = 48;
        cfg.n_experts           = 128;
        cfg.top_k               = 8;
        cfg.hidden_dim          = 1024;
        cfg.expert_weight_bytes = 2560ull * 1024ull;
        cfg.enpu_online         = true;

        htp_ext_moe_router router{};
        router.init(cfg);

        std::mt19937 rng(10802);
        std::uniform_real_distribution<float> d_x(-2.0f, 2.0f);
        std::uniform_real_distribution<float> d_w(-1.5f, 1.5f);

        const uint32_t B = 4;
        std::vector<float> tokens_in((size_t) B * cfg.hidden_dim);
        std::vector<float> exp_scale((size_t) cfg.n_experts * cfg.hidden_dim);
        for (float & v : tokens_in) v = d_x(rng);
        for (float & v : exp_scale) v = d_w(rng);

        auto exps = gen_layer_experts(0, B, cfg.top_k, cfg.n_experts, {}, rng, 0);
        std::vector<float> gw((size_t) B * cfg.top_k, 1.0f / (float) cfg.top_k);
        auto plan = router.schedule_layer(0, B, exps, false);

        std::vector<float> out_het((size_t) B * cfg.hidden_dim, 0.0f);
        std::vector<float> out_ref((size_t) B * cfg.hidden_dim, 0.0f);
        std::vector<expert_route> all_hot(exps.size(), expert_route::SOC_HOT_HIT);

        htp_ext_moe_router::execute_moe_layer_loopback(B, cfg.hidden_dim, cfg.top_k, tokens_in.data(), exps, gw, plan.routes, exp_scale, out_het.data());
        htp_ext_moe_router::execute_moe_layer_loopback(B, cfg.hidden_dim, cfg.top_k, tokens_in.data(), exps, gw, all_hot,     exp_scale, out_ref.data());

        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        for (size_t i = 0; i < out_het.size(); ++i) {
            dot += (double) out_het[i] * (double) out_ref[i];
            n1  += (double) out_het[i] * (double) out_het[i];
            n2  += (double) out_ref[i] * (double) out_ref[i];
        }
        const double cos_sim = dot / (std::sqrt(n1 * n2) + 1e-12);
        const double wire_cut = (double) router.stats.pcie_bytes_fp32_eq / (double) (router.stats.pcie_bytes_sent + 1);
        const double traffic_vs_weight = (double) router.stats.weight_bytes_avoided / (double) (router.stats.pcie_bytes_sent + 1);
        std::printf("Suite 2 (eNPU Q8_0 All-to-All): dispatches=%llu wire_cut=%.2fx weight_vs_pcie=%.1fx cos=%.6f\n",
                    (unsigned long long) router.stats.enpu_dispatches, wire_cut, traffic_vs_weight, cos_sim);
        if (router.stats.enpu_dispatches > 0 && wire_cut >= 3.70 && traffic_vs_weight >= 50.0 && cos_sim >= 0.9995) {
            ++suites_passed;
        } else {
            ++fails;
        }
    }

    // Suite 3: Decode B=1 end-to-end SoC+eNPU+APEX speedup vs reactive SoC cold-fetch baseline
    {
        moe_hw_config cfg{};
        cfg.n_layers            = 48;
        cfg.n_experts           = 128;
        cfg.top_k               = 8;
        cfg.hidden_dim          = 2048;
        cfg.expert_weight_bytes = 2560ull * 1024ull;
        cfg.enpu_online         = true;

        htp_ext_moe_router router{};
        router.init(cfg);
        std::mt19937 rng(10803);
        for (uint32_t step = 0; step < 20; ++step) {
            std::vector<uint32_t> prev;
            for (uint32_t l = 0; l < cfg.n_layers; ++l) {
                auto exps = gen_layer_experts(l, 1, cfg.top_k, cfg.n_experts, prev, rng, 0);
                router.schedule_layer(l, 1, exps, true);
                prev = std::move(exps);
            }
        }
        const double speedup = router.stats.reactive_stall_us / (router.stats.total_stall_us + 1e-9);
        std::printf("Suite 3 (Decode B=1 SoC+eNPU+APEX): reactive=%.1f us het=%.1f us speedup=%.2fx hot=%llu pref=%llu enpu=%llu stall=%llu\n",
                    router.stats.reactive_stall_us, router.stats.total_stall_us, speedup,
                    (unsigned long long) router.stats.hot_hits,
                    (unsigned long long) router.stats.prefetch_hits,
                    (unsigned long long) router.stats.enpu_dispatches,
                    (unsigned long long) router.stats.cold_stalls);
        if (speedup >= 1.5 && router.stats.cold_stalls == 0) ++suites_passed; else ++fails;
    }

    // Suite 4: Hot-set drift ClassLRU rebalance + PCIe Gen3x1 link degradation fallback
    {
        moe_hw_config cfg{};
        cfg.n_layers            = 48;
        cfg.n_experts           = 128;
        cfg.top_k               = 8;
        cfg.hidden_dim          = 2048;
        cfg.expert_weight_bytes = 2560ull * 1024ull;
        cfg.pcie_bw_gbps        = 0.8;  // severely degraded PCIe link
        cfg.pcie_rtt_us         = 80.0;
        cfg.enpu_online         = true;

        htp_ext_moe_router router{};
        router.init(cfg);
        std::mt19937 rng(10804);
        // Shift hot experts to offset=40 (initially all cold!)
        for (uint32_t step = 0; step < 10; ++step) {
            for (uint32_t l = 0; l < cfg.n_layers; ++l) {
                auto exps = gen_layer_experts(l, 1, cfg.top_k, cfg.n_experts, {}, rng, 40);
                router.schedule_layer(l, 1, exps, true);
            }
        }
        const uint64_t hits_before = router.stats.hot_hits;
        for (uint32_t l = 0; l < cfg.n_layers; ++l) router.rebalance_hot_bank(l);
        router.stats.hot_hits = 0;
        for (uint32_t step = 0; step < 10; ++step) {
            for (uint32_t l = 0; l < cfg.n_layers; ++l) {
                auto exps = gen_layer_experts(l, 1, cfg.top_k, cfg.n_experts, {}, rng, 40);
                router.schedule_layer(l, 1, exps, true);
            }
        }
        const uint64_t hits_after = router.stats.hot_hits;
        const bool vmem_safe = router.stats.soc_vmem_used_b <= SOC_SAFE_VMEM_B;
        std::printf("Suite 4 (Drift rebalance + degraded PCIe): hot_before=%llu hot_after=%llu vmem_safe=%d\n",
                    (unsigned long long) hits_before, (unsigned long long) hits_after, (int) vmem_safe);
        if (vmem_safe && hits_after > hits_before * 4 + 100) ++suites_passed; else ++fails;
    }

    std::printf("EXT_NPU_MOE_STREAM_SUITES_PASSED=%d/4 FAILS=%d\n", suites_passed, fails);
    return fails ? 1 : 0;
}
