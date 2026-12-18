#pragma once

// External NPU Phase 13 + APEX Async Cross-Layer MoE Expert Prefetch &
// Heterogeneous SoC HTP0 / Discrete eNPU All-to-All Expert Router.
//
// Models Qualcomm SM8975 SoC HTP0 (3.6 GiB safe 32-bit CDSP vmem ceiling for
// hot experts) paired with a discrete PCIe/MHI Hexagon eNPU (64-bit LPDDR5X
// holding all cold experts resident):
//   - Hot experts execute on SoC HTP0 with 0 PCIe bytes.
//   - Cold experts either execute via Q8_0-compressed activation dispatch
//     (3.76x wire cut vs FP32) on weight-resident eNPU, or stream asynchronously
//     into SoC staging overlapped with current-layer attention (APEX prefetch).
//   - Online cross-layer Space-Saving top-4 Markov predictor learns cold expert
//     transitions without external profile files.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace htp_ext_moe {

static constexpr uint32_t MAX_EXPERTS      = 256;
static constexpr uint32_t MARKOV_TOP_K     = 8;
static constexpr uint32_t Q8_GRP           = 32;
static constexpr uint64_t SOC_SAFE_VMEM_B  = 3600ull * 1024ull * 1024ull; // 3.6 GiB safe (< 3.8 GiB CDSP limit)

enum class expert_route : uint8_t {
    SOC_HOT_HIT       = 0, // resident in SoC hot bank (0 PCIe traffic)
    SOC_PREFETCH_HIT  = 1, // streamed into SoC prefetch buffer during prev-layer attention
    ENPU_ACT_DISPATCH = 2, // send Q8_0 compressed activations to weight-resident eNPU
    SOC_COLD_STALL    = 3, // reactive weight fetch into SoC (fallback when eNPU offline)
};

struct moe_hw_config {
    uint32_t n_layers           = 48;
    uint32_t n_experts          = 128;
    uint32_t top_k              = 8;
    uint32_t hidden_dim         = 2048;
    uint64_t expert_weight_bytes = 2560ull * 1024ull; // ~2.5 MiB per expert (PTQ1_0 / IQ2_XXS)
    uint64_t soc_non_moe_vmem_b  = 1100ull * 1024ull * 1024ull; // embeddings, dense, KV, scratch
    uint64_t enpu_vram_bytes     = 32ull * 1024ull * 1024ull * 1024ull;
    double   pcie_bw_gbps        = 12.0;  // effective PCIe Gen4x4/MHI sustained GB/s
    double   pcie_rtt_us         = 14.0;  // MHI doorbell + completion round-trip us
    double   soc_ddr_bw_gbps     = 68.0;  // SM8975 LPDDR5X bandwidth GB/s
    double   enpu_dram_bw_gbps   = 120.0; // discrete eNPU LPDDR5X/HBC bandwidth GB/s
    double   attn_window_us      = 220.0; // attention compute window available for async prefetch overlap
    uint32_t prefetch_slots      = 8;     // per-layer async staging slots on SoC
    bool     enpu_online         = true;
};

struct markov_slot {
    uint16_t next_expert = 0xFFFFu;
    uint16_t count       = 0;
};

// Space-Saving top-4 online cross-layer cold transition table (l, e) -> top-4 (l+1) experts.
struct cross_layer_markov {
    uint32_t n_layers  = 0;
    uint32_t n_experts = 0;
    std::vector<std::array<markov_slot, MARKOV_TOP_K>> table;

    void init(uint32_t layers, uint32_t experts) {
        n_layers  = layers;
        n_experts = experts;
        table.assign((size_t) layers * experts, {});
    }

    void observe(uint32_t layer, uint32_t prev_e, uint32_t next_e) {
        if (layer + 1 >= n_layers || prev_e >= n_experts || next_e >= n_experts) return;
        auto & row = table[(size_t) layer * n_experts + prev_e];
        uint32_t empty_i = MARKOV_TOP_K;
        uint32_t min_i   = 0;
        uint16_t min_cnt = 0xFFFFu;

        for (uint32_t i = 0; i < MARKOV_TOP_K; ++i) {
            if (row[i].next_expert == next_e) {
                if (row[i].count >= 16384u) {
                    for (auto & s : row) s.count >>= 1;
                }
                row[i].count++;
                return;
            }
            if (row[i].next_expert == 0xFFFFu && empty_i == MARKOV_TOP_K) {
                empty_i = i;
            }
            if (row[i].count < min_cnt) {
                min_cnt = row[i].count;
                min_i   = i;
            }
        }
        const uint32_t dst = (empty_i < MARKOV_TOP_K) ? empty_i : min_i;
        row[dst].next_expert = (uint16_t) next_e;
        row[dst].count       = (empty_i < MARKOV_TOP_K) ? 1u : (uint16_t) (min_cnt + 1u);
    }

    // Collect top-K predicted cold experts for layer+1 given active experts at layer.
    void predict_cold(
            uint32_t layer,
            const std::vector<uint32_t> & cur_experts,
            const std::vector<uint8_t>  & cur_is_hot,
            const std::vector<uint8_t>  & next_is_hot,
            uint32_t max_preds,
            std::vector<uint32_t> & out_preds) const {
        out_preds.clear();
        if (layer + 1 >= n_layers || max_preds == 0) return;

        std::vector<uint32_t> scores(n_experts, 0);
        for (uint32_t pe : cur_experts) {
            if (pe >= n_experts) continue;
            const uint32_t w = cur_is_hot[pe] ? 1u : 4u; // cold->cold transitions carry stronger domain signal
            const auto & row = table[(size_t) layer * n_experts + pe];
            for (const auto & s : row) {
                if (s.next_expert < n_experts && !next_is_hot[s.next_expert]) {
                    scores[s.next_expert] += w * s.count;
                }
            }
        }

        for (uint32_t p = 0; p < max_preds; ++p) {
            uint32_t best_e = n_experts;
            uint32_t best_s = 0;
            for (uint32_t e = 0; e < n_experts; ++e) {
                if (scores[e] > best_s) {
                    best_s = scores[e];
                    best_e = e;
                }
            }
            if (best_e >= n_experts) break;
            out_preds.push_back(best_e);
            scores[best_e] = 0;
        }
    }
};

// Group-32 Q8_0 activation compression for PCIe All-to-All dispatch (34 B / 32 f32 = 3.765x cut).
struct q8_act_block {
    uint16_t d_f16;
    int8_t   qs[Q8_GRP];
};

static inline uint16_t f32_to_f16_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t) ((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) return (uint16_t) sign;
    if (exp >= 31) return (uint16_t) (sign | 0x7BFFu);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | ((mant + 0x1000u) >> 13));
}

static inline float f16_to_f32_bits(uint16_t h) {
    uint32_t sign = ((uint32_t) (h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out  = (exp == 0) ? sign : (sign | ((exp + 112u) << 23) | (mant << 13));
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

static inline void pack_act_q8(const float * src, uint32_t dim, std::vector<q8_act_block> & out) {
    const uint32_t nb = (dim + Q8_GRP - 1u) / Q8_GRP;
    out.resize(nb);
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t off = b * Q8_GRP;
        const uint32_t len = std::min(Q8_GRP, dim - off);
        float amax = 0.0f;
        for (uint32_t i = 0; i < len; ++i) {
            const float a = std::fabs(src[off + i]);
            if (a > amax) amax = a;
        }
        const float d  = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        out[b].d_f16   = f32_to_f16_bits(d);
        for (uint32_t i = 0; i < len; ++i) {
            int32_t q = (int32_t) std::lround(src[off + i] * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            out[b].qs[i] = (int8_t) q;
        }
        for (uint32_t i = len; i < Q8_GRP; ++i) out[b].qs[i] = 0;
    }
}

static inline void unpack_act_q8(const std::vector<q8_act_block> & in, uint32_t dim, float * dst) {
    const uint32_t nb = (uint32_t) in.size();
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t off = b * Q8_GRP;
        const uint32_t len = std::min(Q8_GRP, dim - off);
        const float d = f16_to_f32_bits(in[b].d_f16);
        for (uint32_t i = 0; i < len; ++i) {
            dst[off + i] = (float) in[b].qs[i] * d;
        }
    }
}

struct moe_step_stats {
    uint64_t hot_hits             = 0;
    uint64_t prefetch_hits        = 0;
    uint64_t enpu_dispatches      = 0;
    uint64_t cold_stalls          = 0;
    uint64_t pcie_bytes_sent      = 0;
    uint64_t pcie_bytes_fp32_eq   = 0;
    uint64_t weight_bytes_avoided = 0;
    double   total_stall_us       = 0.0;
    double   reactive_stall_us    = 0.0; // baseline without APEX prefetch / eNPU dispatch
    double   overlap_hidden_us    = 0.0;
    uint64_t soc_vmem_used_b      = 0;
};

struct moe_layer_plan {
    std::vector<expert_route> routes;          // per requested (token, k) entry
    std::vector<uint32_t>     prefetch_next;   // cold experts queued for layer+1 during attention
    double                    layer_stall_us   = 0.0;
    double                    reactive_us      = 0.0;
    double                    hidden_us        = 0.0;
};

struct htp_ext_moe_router {
    moe_hw_config                   cfg;
    uint32_t                        hot_slots_per_layer = 0;
    std::vector<std::vector<uint8_t>>  is_hot;       // [layer][expert]
    std::vector<std::vector<uint32_t>> hit_freq;     // [layer][expert] for ClassLRU hot promotion
    std::vector<std::vector<uint8_t>>  prefetched;   // [layer][expert] currently staged in SoC buffer
    std::vector<std::vector<uint32_t>> last_active;  // [layer] active experts from previous step
    cross_layer_markov              markov;
    moe_step_stats                  stats;

    void init(const moe_hw_config & c) {
        cfg   = c;
        stats = {};
        const uint64_t staging_b = (uint64_t) cfg.prefetch_slots * cfg.expert_weight_bytes * 2ull; // double-buffered
        const uint64_t avail_b = (SOC_SAFE_VMEM_B > cfg.soc_non_moe_vmem_b + staging_b)
            ? (SOC_SAFE_VMEM_B - cfg.soc_non_moe_vmem_b - staging_b)
            : 0ull;
        const uint64_t total_hot_experts = (cfg.expert_weight_bytes > 0) ? (avail_b / cfg.expert_weight_bytes) : 0ull;
        hot_slots_per_layer = std::min(cfg.n_experts, (uint32_t) (total_hot_experts / std::max(1u, cfg.n_layers)));

        is_hot.assign(cfg.n_layers, std::vector<uint8_t>(cfg.n_experts, 0));
        hit_freq.assign(cfg.n_layers, std::vector<uint32_t>(cfg.n_experts, 0));
        prefetched.assign(cfg.n_layers, std::vector<uint8_t>(cfg.n_experts, 0));
        last_active.assign(cfg.n_layers, {});

        // Seed initial hot bank with lowest-index experts (updated online via ClassLRU promotion)
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            for (uint32_t e = 0; e < hot_slots_per_layer; ++e) {
                is_hot[l][e] = 1;
            }
        }
        markov.init(cfg.n_layers, cfg.n_experts);
        stats.soc_vmem_used_b = cfg.soc_non_moe_vmem_b + staging_b
            + (uint64_t) cfg.n_layers * hot_slots_per_layer * cfg.expert_weight_bytes;
    }

    // Rebalance hot bank per layer periodically when workload shifts (preserves exact hot_slots_per_layer).
    void rebalance_hot_bank(uint32_t layer) {
        if (layer >= cfg.n_layers || hot_slots_per_layer == 0) return;
        std::vector<uint32_t> order(cfg.n_experts);
        for (uint32_t e = 0; e < cfg.n_experts; ++e) order[e] = e;
        std::partial_sort(order.begin(), order.begin() + hot_slots_per_layer, order.end(),
            [&](uint32_t a, uint32_t b) { return hit_freq[layer][a] > hit_freq[layer][b]; });
        std::fill(is_hot[layer].begin(), is_hot[layer].end(), 0);
        for (uint32_t i = 0; i < hot_slots_per_layer; ++i) {
            is_hot[layer][order[i]] = 1;
        }
        for (uint32_t e = 0; e < cfg.n_experts; ++e) hit_freq[layer][e] >>= 1;
    }

    // Route one layer's expert assignments for batch_tokens tokens (experts.size() == batch_tokens * top_k).
    // Decides per unique cold expert whether to use prefetched SoC staging, dispatch Q8_0 activations
    // to weight-resident eNPU (optimal for decode / small token count per expert), or fetch weight.
    moe_layer_plan schedule_layer(
            uint32_t layer,
            uint32_t batch_tokens,
            const std::vector<uint32_t> & expert_ids,
            bool enable_prefetch) {
        moe_layer_plan plan;
        plan.routes.resize(expert_ids.size(), expert_route::SOC_HOT_HIT);

        // Count unique active experts & tokens per expert
        std::vector<uint32_t> tok_cnt(cfg.n_experts, 0);
        std::vector<uint32_t> active_unique;
        for (uint32_t e : expert_ids) {
            if (e < cfg.n_experts) {
                if (tok_cnt[e] == 0) active_unique.push_back(e);
                tok_cnt[e]++;
                hit_freq[layer][e]++;
            }
        }

        // Train online cross-layer Markov table from layer-1 -> layer
        if (layer > 0) {
            for (uint32_t pe : last_active[layer - 1]) {
                for (uint32_t ce : active_unique) {
                    if (!is_hot[layer][ce]) {
                        markov.observe(layer - 1, pe, ce);
                    }
                }
            }
        }
        last_active[layer] = active_unique;

        const double weight_fetch_us = (double) cfg.expert_weight_bytes / (cfg.soc_ddr_bw_gbps * 1e3); // B / (GB/s*1e3) = us
        const uint64_t q8_vec_bytes  = (uint64_t) ((cfg.hidden_dim + Q8_GRP - 1u) / Q8_GRP) * sizeof(q8_act_block);
        const uint64_t fp32_vec_bytes = (uint64_t) cfg.hidden_dim * sizeof(float);

        // Decide route per unique expert
        std::vector<expert_route> exp_route(cfg.n_experts, expert_route::SOC_HOT_HIT);
        uint32_t n_enpu_cold_experts = 0;
        uint64_t enpu_q8_bytes = 0;
        uint64_t enpu_fp32_eq  = 0;

        for (uint32_t e : active_unique) {
            if (is_hot[layer][e]) {
                exp_route[e] = expert_route::SOC_HOT_HIT;
                stats.hot_hits++;
                continue;
            }
            // Reactive baseline would stall fetching this cold expert weight from DDR/host
            plan.reactive_us += weight_fetch_us;

            if (enable_prefetch && prefetched[layer][e]) {
                exp_route[e] = expert_route::SOC_PREFETCH_HIT;
                stats.prefetch_hits++;
                plan.hidden_us += std::min(weight_fetch_us, cfg.attn_window_us / std::max(1u, cfg.prefetch_slots));
                continue;
            }

            // Cost comparison: Q8_0 roundtrip activation dispatch to weight-resident eNPU vs weight fetch
            const uint64_t act_rt_q8 = 2ull * tok_cnt[e] * q8_vec_bytes; // H2D + D2H compressed
            const double enpu_xfer_us = (double) act_rt_q8 / (cfg.pcie_bw_gbps * 1e3);
            const double enpu_w_us    = (double) cfg.expert_weight_bytes / (cfg.enpu_dram_bw_gbps * 1e3);
            if (cfg.enpu_online && act_rt_q8 < cfg.expert_weight_bytes && (enpu_xfer_us + enpu_w_us) < weight_fetch_us) {
                exp_route[e] = expert_route::ENPU_ACT_DISPATCH;
                stats.enpu_dispatches++;
                stats.weight_bytes_avoided += cfg.expert_weight_bytes;
                n_enpu_cold_experts++;
                enpu_q8_bytes += act_rt_q8;
                enpu_fp32_eq  += 2ull * tok_cnt[e] * fp32_vec_bytes;
            } else {
                exp_route[e] = expert_route::SOC_COLD_STALL;
                stats.cold_stalls++;
                plan.layer_stall_us += weight_fetch_us;
            }
        }

        // Batched PCIe All-to-All pays one coalesced RTT per layer (mega-OPBATCH) + compressed payload
        if (n_enpu_cold_experts > 0) {
            const double pcie_us = cfg.pcie_rtt_us + (double) enpu_q8_bytes / (cfg.pcie_bw_gbps * 1e3);
            const double enpu_comp_us = (double) n_enpu_cold_experts * cfg.expert_weight_bytes / (cfg.enpu_dram_bw_gbps * 1e3);
            plan.layer_stall_us += pcie_us + enpu_comp_us;
            stats.pcie_bytes_sent    += enpu_q8_bytes;
            stats.pcie_bytes_fp32_eq += enpu_fp32_eq;
        }

        for (size_t i = 0; i < expert_ids.size(); ++i) {
            const uint32_t e = expert_ids[i];
            plan.routes[i] = (e < cfg.n_experts) ? exp_route[e] : expert_route::SOC_COLD_STALL;
        }
        (void) batch_tokens;

        // Clear consumed prefetch flags for this layer
        std::fill(prefetched[layer].begin(), prefetched[layer].end(), 0);

        // Issue APEX async prefetch for layer+1 overlapped with attention window
        if (enable_prefetch && layer + 1 < cfg.n_layers) {
            // Limit prefetch count to what fits inside attention overlap window (adapts to PCIe/DDR BW)
            const uint32_t bw_cap = std::max(1u, (uint32_t) std::floor(cfg.attn_window_us / std::max(1.0, weight_fetch_us)));
            const uint32_t budget = std::min(cfg.prefetch_slots, bw_cap);
            markov.predict_cold(layer, active_unique, is_hot[layer], is_hot[layer + 1], budget, plan.prefetch_next);
            std::fill(prefetched[layer + 1].begin(), prefetched[layer + 1].end(), 0);
            for (uint32_t pe : plan.prefetch_next) {
                prefetched[layer + 1][pe] = 1;
            }
        }

        stats.total_stall_us    += plan.layer_stall_us;
        stats.reactive_stall_us += plan.reactive_us;
        stats.overlap_hidden_us += plan.hidden_us;
        return plan;
    }

    // End-to-end numerical loopback for one MoE layer combine:
    // Hot/prefetched experts run exact FP32 on SoC; eNPU-dispatched experts compress H2D/D2H via Q8_0.
    static void execute_moe_layer_loopback(
            uint32_t batch_tokens,
            uint32_t hidden_dim,
            uint32_t top_k,
            const float * tokens_in,                 // [batch_tokens][hidden_dim]
            const std::vector<uint32_t> & expert_ids,// [batch_tokens * top_k]
            const std::vector<float>    & gate_w,    // [batch_tokens * top_k]
            const std::vector<expert_route> & routes,// [batch_tokens * top_k]
            const std::vector<float>    & expert_scale, // diagonal/scale surrogate per expert [E][hidden_dim]
            float * tokens_out) {
        std::memset(tokens_out, 0, (size_t) batch_tokens * hidden_dim * sizeof(float));
        std::vector<q8_act_block> q8_buf;
        std::vector<float> tmp_in(hidden_dim), tmp_out(hidden_dim);

        for (uint32_t t = 0; t < batch_tokens; ++t) {
            const float * x = tokens_in + (size_t) t * hidden_dim;
            float * y       = tokens_out + (size_t) t * hidden_dim;
            for (uint32_t k = 0; k < top_k; ++k) {
                const size_t idx   = (size_t) t * top_k + k;
                const uint32_t e   = expert_ids[idx];
                const float gw     = gate_w[idx];
                const float * w_e  = expert_scale.data() + (size_t) e * hidden_dim;

                if (routes[idx] == expert_route::ENPU_ACT_DISPATCH) {
                    pack_act_q8(x, hidden_dim, q8_buf);
                    unpack_act_q8(q8_buf, hidden_dim, tmp_in.data());
                    for (uint32_t d = 0; d < hidden_dim; ++d) tmp_out[d] = tmp_in[d] * w_e[d];
                    pack_act_q8(tmp_out.data(), hidden_dim, q8_buf);
                    unpack_act_q8(q8_buf, hidden_dim, tmp_out.data());
                    for (uint32_t d = 0; d < hidden_dim; ++d) y[d] += gw * tmp_out[d];
                } else {
                    for (uint32_t d = 0; d < hidden_dim; ++d) y[d] += gw * (x[d] * w_e[d]);
                }
            }
        }
    }
};

} // namespace htp_ext_moe
