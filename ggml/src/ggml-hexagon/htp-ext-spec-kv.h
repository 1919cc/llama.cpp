#ifndef HTP_EXT_SPEC_KV_H
#define HTP_EXT_SPEC_KV_H

// External NPU Phase 14: Multi-eNPU Speculative/MTP Draft-Verify + Compressed KV-Ring Co-Scheduler.
// Models Qualcomm SoC HTP0 (1.58-bit PTQ1_0 / MTP draft head) overlapped with N discrete PCIe/MHI
// Hexagon external NPUs (64-bit LPDDR5X/HBC) verifying K+1 tokens in parallel while streaming
// 2-bit/QJL KV cache pages across PCIe with atomic speculative commit/rollback and AER degrade.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace htp_ext_spec_kv {

static constexpr uint32_t MAX_ENPU_RANKS   = 4;
static constexpr uint32_t MAX_SPEC_K       = 8;
static constexpr uint32_t KV_RING_SLOTS    = 64;
static constexpr uint64_t SOC_VMEM_SAFE_B  = 3600ull * 1024ull * 1024ull; // 3.6 GiB CDSP safe ceiling

enum kv_wire_codec : uint8_t {
    KV_WIRE_FP16       = 0, // 16.0 bpw (1.00x)
    KV_WIRE_Q8_0       = 1, //  8.5 bpw (1.88x vs FP16)
    KV_WIRE_FWHT2_LLOYD = 2, //  2.5 bpw (6.40x vs FP16, Phase 11 / hvx-kv-2bit.h)
    KV_WIRE_FWHT2_QJL  = 3, //  4.0 bpw (4.00x vs FP16, unbiased QJL residual)
};

static inline double kv_codec_bpw(kv_wire_codec c) {
    switch (c) {
        case KV_WIRE_FP16:        return 16.0;
        case KV_WIRE_Q8_0:        return 8.5;
        case KV_WIRE_FWHT2_LLOYD: return 2.5;
        case KV_WIRE_FWHT2_QJL:   return 4.0;
    }
    return 16.0;
}

struct spec_cluster_hw {
    uint32_t n_enpu;               // 1..4 discrete PCIe/MHI Hexagon NPUs
    double   pcie_bw_gbs;          // effective per-eNPU PCIe/MHI Gen4/5 bandwidth (GB/s)
    double   pcie_rtt_us;          // PCIe/MHI command doorbell RTT (us)
    double   p2p_bw_gbs;           // inter-eNPU peer P2P AllReduce bandwidth (GB/s)
    double   soc_draft_tok_us;     // SoC HTP0 PTQ1_0 / MTP draft latency per token (us)
    double   enpu_verify_b1_us;    // single-eNPU target decode latency at B=1 (us)
    double   enpu_verify_slope_us; // incremental HMX verify cost per extra speculative token (us)
    uint64_t soc_draft_vmem_bytes; // SoC CDSP vmem footprint of draft model / MTP head
    uint64_t enpu_vram_bytes;      // per-eNPU 64-bit LPDDR5X/HBC VRAM capacity
};

struct spec_model_geom {
    uint32_t n_layers;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t hidden_dim;
    uint32_t context_len;
    kv_wire_codec kv_codec;
};

// Atomic speculative KV-ring slot tracking draft tokens pending target verification.
struct kv_spec_page {
    uint32_t seq_pos;
    uint32_t n_tokens;
    uint32_t wire_bytes;
    uint32_t checksum;
    bool     committed;
};

struct kv_spec_ring {
    kv_spec_page slots[KV_RING_SLOTS];
    uint32_t     commit_cursor;   // confirmed target sequence length
    uint32_t     spec_cursor;     // speculative cursor (>= commit_cursor)
    uint32_t     head_idx;
    uint32_t     tail_idx;
    uint64_t     bytes_tx_total;
    uint64_t     bytes_rolled_back;
    uint32_t     rollbacks;
    uint32_t     commits;

    void init(uint32_t initial_pos) {
        std::memset(this, 0, sizeof(*this));
        commit_cursor = initial_pos;
        spec_cursor   = initial_pos;
    }

    uint32_t in_flight() const {
        return (tail_idx - head_idx) & (KV_RING_SLOTS - 1u);
    }

    bool push_spec_token(uint32_t wire_bytes, uint32_t csum) {
        if (in_flight() + 1u >= KV_RING_SLOTS) return false;
        kv_spec_page & pg = slots[tail_idx & (KV_RING_SLOTS - 1u)];
        pg.seq_pos    = spec_cursor;
        pg.n_tokens   = 1;
        pg.wire_bytes = wire_bytes;
        pg.checksum   = csum;
        pg.committed  = false;
        tail_idx++;
        spec_cursor++;
        bytes_tx_total += wire_bytes;
        return true;
    }

    // Commit first `n_accept` speculative draft tokens (plus 1 bonus target token) and rollback remainder.
    void resolve_round(uint32_t k_draft, uint32_t n_accept, uint32_t bonus_wire_bytes) {
        const uint32_t accept_clamped = std::min(n_accept, k_draft);
        uint32_t consumed = 0;
        while (head_idx != tail_idx && consumed < k_draft) {
            kv_spec_page & pg = slots[head_idx & (KV_RING_SLOTS - 1u)];
            if (consumed < accept_clamped) {
                pg.committed = true;
                commit_cursor++;
                commits++;
            } else {
                bytes_rolled_back += pg.wire_bytes;
            }
            head_idx++;
            consumed++;
        }
        if (accept_clamped < k_draft) {
            rollbacks++;
        }
        // Append verified target bonus token directly at commit_cursor.
        commit_cursor++;
        spec_cursor = commit_cursor;
        bytes_tx_total += bonus_wire_bytes;
        commits++;
    }
};

struct spec_round_cost {
    uint32_t k_draft;
    uint32_t active_enpus;
    double   expected_tokens;
    double   draft_us;
    double   kv_xfer_us;
    double   verify_us;
    double   allreduce_us;
    double   total_round_us;
    double   tok_per_sec;
    double   speedup_vs_ar;
};

// Analytical latency model for one speculative round on SoC HTP0 + N external NPUs.
static inline spec_round_cost eval_spec_round(
        const spec_cluster_hw & hw,
        const spec_model_geom & geom,
        uint32_t active_enpus,
        uint32_t k_draft,
        double alpha) {
    spec_round_cost out;
    std::memset(&out, 0, sizeof(out));
    const uint32_t n_dev = std::max(1u, std::min(active_enpus, MAX_ENPU_RANKS));
    const double   a     = std::max(0.0, std::min(0.995, alpha));

    out.k_draft      = k_draft;
    out.active_enpus = n_dev;

    // Expected accepted tokens per round = (1 - a^(K+1)) / (1 - a) for geometric acceptance a.
    out.expected_tokens = (a > 0.999) ? (double) (k_draft + 1u)
                                      : (1.0 - std::pow(a, (double) (k_draft + 1u))) / (1.0 - a);

    // 1. SoC HTP0 drafts K tokens (overlapped with previous round's KV flush).
    out.draft_us = (double) k_draft * hw.soc_draft_tok_us;

    // 2. Compressed KV page bytes per token across all layers (K + V).
    const double kv_elems_per_tok = 2.0 * (double) geom.n_layers * (double) geom.n_kv_heads * (double) geom.head_dim;
    const double kv_bytes_per_tok = kv_elems_per_tok * (kv_codec_bpw(geom.kv_codec) / 8.0);
    const double bw_b_per_us      = std::max(0.1, hw.pcie_bw_gbs) * 1000.0; // 1 GB/s = 1000 B/us

    // Token activation + compressed KV transfer overlapped across draft steps, plus final verify launch RTT.
    const double act_bytes = (double) (k_draft + 1u) * (double) geom.hidden_dim * 1.0625; // Q8_0 wire
    const double xfer_raw  = ((double) k_draft * kv_bytes_per_tok + act_bytes) / bw_b_per_us;
    out.kv_xfer_us         = hw.pcie_rtt_us + std::max(0.0, xfer_raw - 0.65 * out.draft_us);

    // 3. Multi-eNPU tensor-parallel HMX batch-(K+1) verification: linear weight scaling across n_dev.
    const double tp_eff = (n_dev == 1) ? 1.0 : ((double) n_dev * (1.0 - 0.04 * (double) (n_dev - 1u)));
    out.verify_us = (hw.enpu_verify_b1_us + (double) k_draft * hw.enpu_verify_slope_us) / tp_eff;

    // 4. Q8_0-compressed ring AllReduce across n_dev eNPUs (2*(n-1)/n * payload * 2 per layer).
    if (n_dev > 1) {
        const double p2p_b_per_us = std::max(0.5, hw.p2p_bw_gbs) * 1000.0;
        const double ring_factor  = 2.0 * (double) (n_dev - 1u) / (double) n_dev;
        const double ar_payload   = (double) (k_draft + 1u) * (double) geom.hidden_dim * 1.0625;
        const double ar_per_layer = ring_factor * (ar_payload / p2p_b_per_us) + 1.2;
        out.allreduce_us          = (double) geom.n_layers * 2.0 * ar_per_layer;
    }

    out.total_round_us = out.draft_us + out.kv_xfer_us + out.verify_us + out.allreduce_us;
    out.tok_per_sec    = (out.expected_tokens * 1e6) / std::max(1.0, out.total_round_us);

    // Baseline autoregressive (K=0) on same active_enpus.
    const double ar_act_us = hw.pcie_rtt_us + ((double) geom.hidden_dim * 1.0625) / bw_b_per_us;
    const double ar_ver_us = hw.enpu_verify_b1_us / tp_eff;
    const double ar_col_us = (n_dev > 1)
        ? ((double) geom.n_layers * 2.0 * (2.0 * (double) (n_dev - 1u) / (double) n_dev * ((double) geom.hidden_dim * 1.0625) / (std::max(0.5, hw.p2p_bw_gbs) * 1000.0) + 1.2))
        : 0.0;
    const double ar_us     = ar_act_us + ar_ver_us + ar_col_us;
    const double ar_tps    = 1e6 / std::max(1.0, ar_us);
    out.speedup_vs_ar      = out.tok_per_sec / std::max(1e-6, ar_tps);
    return out;
}

// Closed-loop speculative + KV-ring + AER fault-tolerant coordinator.
struct htp_ext_spec_kv_coordinator {
    spec_cluster_hw hw;
    spec_model_geom geom;
    kv_spec_ring    ring;

    uint32_t healthy_mask;
    uint32_t current_k;
    double   ema_alpha;
    uint32_t rounds;
    uint32_t aer_faults;
    double   total_sim_us;
    uint32_t total_tokens;
    bool     soc_vmem_safe;

    void init(const spec_cluster_hw & h, const spec_model_geom & g, uint32_t init_pos) {
        hw            = h;
        geom          = g;
        ring.init(init_pos);
        const uint32_t n = std::max(1u, std::min(h.n_enpu, MAX_ENPU_RANKS));
        healthy_mask  = (1u << n) - 1u;
        current_k     = 4;
        ema_alpha     = 0.78;
        rounds        = 0;
        aer_faults    = 0;
        total_sim_us  = 0.0;
        total_tokens  = 0;
        soc_vmem_safe = (h.soc_draft_vmem_bytes <= SOC_VMEM_SAFE_B);
    }

    uint32_t active_enpu_count() const {
        uint32_t c = 0;
        for (uint32_t i = 0; i < MAX_ENPU_RANKS; ++i) {
            if ((healthy_mask >> i) & 1u) ++c;
        }
        return c;
    }

    // Choose optimal draft depth K in [0..MAX_SPEC_K] maximizing predicted tok/s under live EMA alpha and active eNPUs.
    uint32_t select_optimal_k() const {
        if (!soc_vmem_safe) return 0;
        const uint32_t n_act = active_enpu_count();
        if (n_act == 0) return 0;
        uint32_t best_k   = 0;
        double   best_tps = 0.0;
        for (uint32_t k = 0; k <= MAX_SPEC_K; ++k) {
            const spec_round_cost c = eval_spec_round(hw, geom, n_act, k, ema_alpha);
            if (c.tok_per_sec > best_tps) {
                best_tps = c.tok_per_sec;
                best_k   = k;
            }
        }
        return best_k;
    }

    // Inject PCIe AER link fault on eNPU rank; isolates rank and re-optimizes K without losing KV consistency.
    bool report_aer_fault(uint32_t rank_id) {
        if (rank_id >= MAX_ENPU_RANKS) return false;
        if (((healthy_mask >> rank_id) & 1u) == 0u) return false;
        healthy_mask &= ~(1u << rank_id);
        aer_faults++;
        current_k = select_optimal_k();
        return true;
    }

    // Execute one speculative draft + KV-ring push + verify + commit/rollback round.
    spec_round_cost run_round(uint32_t observed_accepts) {
        const uint32_t n_act = active_enpu_count();
        current_k            = select_optimal_k();
        const uint32_t k     = current_k;

        const double kv_elems = 2.0 * (double) geom.n_layers * (double) geom.n_kv_heads * (double) geom.head_dim;
        const uint32_t wire_b = (uint32_t) std::ceil(kv_elems * (kv_codec_bpw(geom.kv_codec) / 8.0));

        for (uint32_t i = 0; i < k; ++i) {
            ring.push_spec_token(wire_b, (rounds << 8) ^ i ^ wire_b);
        }

        const uint32_t acc = std::min(observed_accepts, k);
        ring.resolve_round(k, acc, wire_b);

        // Update EMA acceptance rate when drafting is active.
        if (k > 0) {
            const double obs_alpha = (double) acc / (double) k;
            ema_alpha = 0.75 * ema_alpha + 0.25 * obs_alpha;
        }

        const spec_round_cost rc = eval_spec_round(hw, geom, std::max(1u, n_act), k, ema_alpha);
        rounds++;
        total_tokens += (acc + 1u);
        total_sim_us += rc.total_round_us;
        return rc;
    }
};

} // namespace htp_ext_spec_kv

#endif // HTP_EXT_SPEC_KV_H
