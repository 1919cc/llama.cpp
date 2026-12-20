#pragma once

// Ext-NPU Phase 21: Multi-eNPU Elastic TP/EP Mesh & Zero-Downtime Live Shard Rebalancer.
// Coordinates 1..4 discrete PCIe/MHI external Hexagon NPUs plus on-SoC HTP0 (<= 3.60 GiB CDSP vmem cap):
//   - Capacity- and thermal-weighted elastic TP (KV-head) + EP (MoE expert) placement with hysteresis
//   - Zero-downtime live shard migration using compressed KV2 (6.40x) and LeapQuant GDN (3.71x) wire frames
//   - IEEE-802.3 CRC32 packet verification + atomic epoch fencing (fail-closed rollback on corruption)
//   - PCIe AER rank failover via pure-write checkpoint recovery + hot-plug rank recovery

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

static constexpr uint64_t HTP_ELASTIC_SOC_VMEM_CAP_B   = 3865470566ull; // 3.60 GiB safe on-SoC CDSP 32-bit vmem cap
static constexpr double   HTP_ELASTIC_KV2_COMP_RATIO   = 6.40;          // 2.50 bpw KV2 vs 16 bpw FP16
static constexpr double   HTP_ELASTIC_GDN_COMP_RATIO   = 3.71;          // 17,664 B LeapQuant vs 65,536 B FP32
static constexpr uint32_t HTP_ELASTIC_MAX_NODES        = 5u;            // HTP0 (rank 0) + up to 4 discrete eNPUs
static constexpr double   HTP_ELASTIC_THERMAL_CRIT_C   = 88.0;

enum htp_elastic_node_kind {
    HTP_ELASTIC_NODE_SOC_HTP0 = 0, // integrated SoC CDSP (3.60 GiB vmem ceiling)
    HTP_ELASTIC_NODE_EXT_NPU  = 1, // discrete PCIe/MHI eNPU (64-bit LPDDR5X / HBC VRAM)
};

enum htp_elastic_node_state {
    HTP_ELASTIC_STATE_ONLINE          = 0,
    HTP_ELASTIC_STATE_THERMAL_DERATED = 1,
    HTP_ELASTIC_STATE_AER_FAULTED     = 2,
    HTP_ELASTIC_STATE_OFFLINE         = 3,
};

enum htp_elastic_payload_kind {
    HTP_ELASTIC_PAYLOAD_KV2_HEAD  = 0,
    HTP_ELASTIC_PAYLOAD_GDN_STATE = 1,
    HTP_ELASTIC_PAYLOAD_MOE_EXP   = 2,
};

struct htp_elastic_node {
    uint32_t               rank            = 0;
    htp_elastic_node_kind  kind            = HTP_ELASTIC_NODE_EXT_NPU;
    htp_elastic_node_state state           = HTP_ELASTIC_STATE_ONLINE;
    uint64_t               vram_cap_b      = 0;
    uint64_t               vram_base_used  = 0; // replicated shared weights / runtime overhead
    uint64_t               vram_shard_used = 0; // dynamic TP KV/GDN + EP expert bytes
    double                 mem_bw_gbps     = 100.0;
    double                 compute_tflops  = 40.0;
    double                 pcie_bw_gbps    = 28.0; // effective link BW (GB/s)
    double                 link_rtt_us     = 12.0;
    double                 temp_c          = 55.0;
    double                 thermal_scale   = 1.0;  // 0.35..1.0 throttle factor
    uint32_t               p2p_mask        = 0;    // bitmask of peers reachable via direct PCIe P2P

    uint64_t effective_cap_b() const {
        if (kind == HTP_ELASTIC_NODE_SOC_HTP0) {
            return std::min(vram_cap_b, HTP_ELASTIC_SOC_VMEM_CAP_B);
        }
        return vram_cap_b;
    }

    uint64_t total_used_b() const {
        return vram_base_used + vram_shard_used;
    }

    uint64_t free_b() const {
        const uint64_t cap = effective_cap_b();
        const uint64_t used = total_used_b();
        return used < cap ? (cap - used) : 0ull;
    }

    bool is_schedulable() const {
        return state == HTP_ELASTIC_STATE_ONLINE || state == HTP_ELASTIC_STATE_THERMAL_DERATED;
    }

    double effective_score(bool is_prefill) const {
        if (!is_schedulable()) {
            return 0.0;
        }
        const double base = is_prefill ? compute_tflops : mem_bw_gbps;
        return base * std::max(0.20, std::min(1.0, thermal_scale));
    }
};

struct htp_elastic_shard_desc {
    uint32_t                 shard_id        = 0;
    htp_elastic_payload_kind kind            = HTP_ELASTIC_PAYLOAD_KV2_HEAD;
    uint32_t                 owner_rank      = 0;
    uint64_t                 raw_bytes       = 0; // uncompressed logical state size
    uint64_t                 resident_bytes  = 0; // VRAM footprint on owner
    uint64_t                 version_epoch   = 0;
    uint32_t                 ckpt_crc32      = 0; // checksum of latest pure-write checkpoint
    bool                     has_checkpoint  = true;
    std::vector<uint8_t>     payload;            // compact deterministic test/loopback payload
};

struct htp_elastic_migration_op {
    uint32_t                 shard_id      = 0;
    htp_elastic_payload_kind kind          = HTP_ELASTIC_PAYLOAD_KV2_HEAD;
    uint32_t                 src_rank      = 0;
    uint32_t                 dst_rank      = 0;
    uint64_t                 raw_bytes     = 0;
    uint64_t                 wire_bytes    = 0;
    double                   est_xfer_us   = 0.0;
    bool                     used_p2p      = false;
    bool                     from_ckpt     = false;
    uint32_t                 crc32         = 0;
};

struct htp_elastic_rebalance_result {
    bool     committed              = false;
    bool     skipped_by_hysteresis  = false;
    bool     rolled_back            = false;
    uint64_t prev_epoch             = 0;
    uint64_t new_epoch              = 0;
    uint32_t n_shards_moved         = 0;
    uint32_t n_ckpt_recovered       = 0;
    uint32_t n_crc_failures         = 0;
    uint64_t total_raw_bytes        = 0;
    uint64_t total_wire_bytes       = 0;
    double   est_stall_ms           = 0.0;
    double   before_step_ms         = 0.0;
    double   after_step_ms          = 0.0;
    double   predicted_gain_pct     = 0.0;
    std::vector<htp_elastic_migration_op> ops;
};

// Standard IEEE-802.3 CRC32 (bit-exact, no external dependency)
static inline uint32_t htp_elastic_crc32(const uint8_t * data, size_t len) {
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

class htp_ext_elastic_mesh {
public:
    explicit htp_ext_elastic_mesh(double hysteresis_min_gain_pct = 5.0)
        : hysteresis_min_gain_pct_(hysteresis_min_gain_pct) {}

    bool add_node(const htp_elastic_node & node) {
        if (nodes_.size() >= HTP_ELASTIC_MAX_NODES) {
            return false;
        }
        htp_elastic_node n = node;
        if (n.kind == HTP_ELASTIC_NODE_SOC_HTP0 && n.vram_cap_b > HTP_ELASTIC_SOC_VMEM_CAP_B) {
            n.vram_cap_b = HTP_ELASTIC_SOC_VMEM_CAP_B;
        }
        if (n.vram_base_used > n.effective_cap_b()) {
            return false;
        }
        nodes_.push_back(n);
        return true;
    }

    bool register_shard(const htp_elastic_shard_desc & shard) {
        htp_elastic_node * owner = find_node(shard.owner_rank);
        if (!owner || !owner->is_schedulable()) {
            return false;
        }
        if (owner->free_b() < shard.resident_bytes) {
            return false;
        }
        htp_elastic_shard_desc s = shard;
        s.version_epoch = epoch_;
        s.ckpt_crc32    = htp_elastic_crc32(s.payload.data(), s.payload.size());
        owner->vram_shard_used += s.resident_bytes;
        shards_.push_back(std::move(s));
        return true;
    }

    bool update_node_telemetry(uint32_t rank, double temp_c, double thermal_scale, htp_elastic_node_state state) {
        htp_elastic_node * n = find_node(rank);
        if (!n) {
            return false;
        }
        n->temp_c        = temp_c;
        n->thermal_scale = std::max(0.20, std::min(1.0, thermal_scale));
        n->state         = state;
        if (state == HTP_ELASTIC_STATE_ONLINE && temp_c >= HTP_ELASTIC_THERMAL_CRIT_C) {
            n->state = HTP_ELASTIC_STATE_THERMAL_DERATED;
        }
        return true;
    }

    // Inject deterministic AER link fault on a discrete eNPU rank
    bool inject_aer_fault(uint32_t rank) {
        htp_elastic_node * n = find_node(rank);
        if (!n || n->kind == HTP_ELASTIC_NODE_SOC_HTP0) {
            return false;
        }
        n->state         = HTP_ELASTIC_STATE_AER_FAULTED;
        n->thermal_scale = 0.0;
        return true;
    }

    // Hot-plug or recover a previously faulted/offline discrete eNPU rank
    bool recover_rank(uint32_t rank, double temp_c = 52.0, double thermal_scale = 1.0) {
        htp_elastic_node * n = find_node(rank);
        if (!n) {
            return false;
        }
        n->state           = HTP_ELASTIC_STATE_ONLINE;
        n->temp_c          = temp_c;
        n->thermal_scale   = std::max(0.20, std::min(1.0, thermal_scale));
        n->vram_shard_used = 0; // faulted rank lost volatile VRAM; shards re-populated via migration
        for (const auto & s : shards_) {
            if (s.owner_rank == rank) {
                n->vram_shard_used += s.resident_bytes;
            }
        }
        return true;
    }

    // Estimate straggler step time (ms) across active ranks for current placement
    double estimate_step_ms(const std::vector<uint32_t> & owners, bool is_prefill) const {
        std::vector<uint64_t> bytes_per_rank(nodes_.size(), 0);
        for (size_t i = 0; i < shards_.size(); ++i) {
            const int idx = find_node_index(owners[i]);
            if (idx < 0 || !nodes_[(size_t) idx].is_schedulable()) {
                return 1e9; // unserviceable faulted owner
            }
            bytes_per_rank[(size_t) idx] += shards_[i].resident_bytes;
        }
        double max_ms = 0.0;
        for (size_t i = 0; i < nodes_.size(); ++i) {
            if (bytes_per_rank[i] == 0) {
                continue;
            }
            const double bw_gbps = nodes_[i].mem_bw_gbps * std::max(0.20, nodes_[i].thermal_scale);
            const double load_ms = ((double) bytes_per_rank[i] / (bw_gbps * 1e9)) * 1e3;
            const double cmp_ms  = is_prefill ? (load_ms * 1.35) : load_ms;
            if (cmp_ms > max_ms) {
                max_ms = cmp_ms;
            }
        }
        return max_ms;
    }

    // Compute and execute zero-downtime live shard rebalance with atomic epoch fencing.
    // Set corrupt_op_idx >= 0 in tests to inject a simulated PCIe bit-flip and verify atomic rollback.
    htp_elastic_rebalance_result rebalance(bool is_prefill, int corrupt_op_idx = -1) {
        htp_elastic_rebalance_result res;
        res.prev_epoch = epoch_;
        res.new_epoch  = epoch_;

        std::vector<uint32_t> cur_owners(shards_.size());
        bool has_unhealthy_owner = false;
        for (size_t i = 0; i < shards_.size(); ++i) {
            cur_owners[i] = shards_[i].owner_rank;
            const htp_elastic_node * owner = find_node_const(cur_owners[i]);
            if (!owner || !owner->is_schedulable() || owner->total_used_b() > owner->effective_cap_b()) {
                has_unhealthy_owner = true;
            }
        }

        // Gather schedulable target nodes and total effective score
        std::vector<size_t> active_idx;
        double total_score = 0.0;
        for (size_t i = 0; i < nodes_.size(); ++i) {
            if (nodes_[i].is_schedulable()) {
                active_idx.push_back(i);
                total_score += nodes_[i].effective_score(is_prefill);
            }
        }
        if (active_idx.empty() || total_score <= 0.0) {
            res.rolled_back = true;
            return res;
        }

        // Compute target byte quotas per active node proportional to effective score
        uint64_t total_shard_bytes = 0;
        for (const auto & s : shards_) {
            total_shard_bytes += s.resident_bytes;
        }

        std::vector<uint64_t> target_bytes(nodes_.size(), 0);
        std::vector<uint64_t> proj_used(nodes_.size(), 0);
        for (size_t i = 0; i < nodes_.size(); ++i) {
            proj_used[i] = nodes_[i].vram_base_used;
            if (nodes_[i].is_schedulable()) {
                const double frac = nodes_[i].effective_score(is_prefill) / total_score;
                const uint64_t cap_avail = nodes_[i].effective_cap_b() - nodes_[i].vram_base_used;
                target_bytes[i] = std::min(cap_avail, (uint64_t) std::llround(frac * (double) total_shard_bytes));
            }
        }

        // Affinity-preserving greedy placement:
        // Pass 1: Keep shards on their current healthy owner while within target quota + 10% slack.
        // Pass 2: Place displaced/faulted/over-quota shards onto the rank with largest normalized headroom.
        std::vector<uint32_t> new_owners = cur_owners;
        std::vector<uint8_t>  assigned(shards_.size(), 0);

        for (size_t i = 0; i < shards_.size(); ++i) {
            const int oidx = find_node_index(cur_owners[i]);
            if (oidx < 0 || !nodes_[(size_t) oidx].is_schedulable()) {
                continue;
            }
            const auto & nd = nodes_[(size_t) oidx];
            const uint64_t limit = std::min(nd.effective_cap_b(),
                                            nd.vram_base_used + target_bytes[(size_t) oidx] + (target_bytes[(size_t) oidx] / 10u));
            if (proj_used[(size_t) oidx] + shards_[i].resident_bytes <= limit) {
                proj_used[(size_t) oidx] += shards_[i].resident_bytes;
                assigned[i] = 1;
            }
        }

        // Sort unassigned shards largest-first for balanced packing
        std::vector<size_t> pending_shards;
        for (size_t i = 0; i < shards_.size(); ++i) {
            if (!assigned[i]) {
                pending_shards.push_back(i);
            }
        }
        std::sort(pending_shards.begin(), pending_shards.end(), [&](size_t a, size_t b) {
            return shards_[a].resident_bytes > shards_[b].resident_bytes;
        });

        for (size_t si : pending_shards) {
            const uint64_t need = shards_[si].resident_bytes;
            int best_idx = -1;
            double best_load_ratio = 1e18;
            for (size_t idx : active_idx) {
                const auto & nd = nodes_[idx];
                if (proj_used[idx] + need > nd.effective_cap_b()) {
                    continue;
                }
                const uint64_t dynamic_after = (proj_used[idx] - nd.vram_base_used) + need;
                const double score = std::max(1e-6, nd.effective_score(is_prefill));
                const double ratio = (double) dynamic_after / score;
                if (ratio < best_load_ratio) {
                    best_load_ratio = ratio;
                    best_idx        = (int) idx;
                }
            }
            if (best_idx < 0) {
                // Insufficient aggregate VRAM across healthy nodes -> fail closed without mutating state
                res.rolled_back = true;
                return res;
            }
            new_owners[si] = nodes_[(size_t) best_idx].rank;
            proj_used[(size_t) best_idx] += need;
            assigned[si] = 1;
        }

        res.before_step_ms = estimate_step_ms(cur_owners, is_prefill);
        res.after_step_ms  = estimate_step_ms(new_owners, is_prefill);
        if (!has_unhealthy_owner && res.before_step_ms > 0.0) {
            res.predicted_gain_pct = 100.0 * (res.before_step_ms - res.after_step_ms) / res.before_step_ms;
            if (res.predicted_gain_pct < hysteresis_min_gain_pct_) {
                res.skipped_by_hysteresis = true;
                return res;
            }
        } else if (has_unhealthy_owner) {
            res.predicted_gain_pct = 100.0;
        }

        // Build compressed migration plan + verify CRC32 atomically before committing epoch
        double total_xfer_us = 0.0;
        int op_ordinal = 0;
        for (size_t i = 0; i < shards_.size(); ++i) {
            if (new_owners[i] == cur_owners[i]) {
                continue;
            }
            const auto & s = shards_[i];
            const htp_elastic_node * src_n = find_node_const(cur_owners[i]);
            const htp_elastic_node * dst_n = find_node_const(new_owners[i]);
            const bool from_ckpt = (!src_n || src_n->state == HTP_ELASTIC_STATE_AER_FAULTED ||
                                    src_n->state == HTP_ELASTIC_STATE_OFFLINE);
            if (from_ckpt && !s.has_checkpoint) {
                res.rolled_back = true;
                return res;
            }

            const bool use_p2p = !from_ckpt && src_n && dst_n &&
                                 ((src_n->p2p_mask & (1u << dst_n->rank)) != 0u);
            const uint64_t wire_b = compute_wire_bytes(s.kind, s.raw_bytes);
            const double link_bw  = dst_n ? (use_p2p ? std::min(src_n->pcie_bw_gbps, dst_n->pcie_bw_gbps)
                                                     : (dst_n->pcie_bw_gbps * 0.72)) // host bounce factor
                                          : 16.0;
            const double rtt_us   = dst_n ? (use_p2p ? dst_n->link_rtt_us : (dst_n->link_rtt_us * 1.8)) : 20.0;
            const double xfer_us  = ((double) wire_b / (link_bw * 1e9)) * 1e6 + rtt_us;

            // Simulate loopback wire transfer + CRC32 verification
            std::vector<uint8_t> rx = s.payload;
            if (corrupt_op_idx >= 0 && op_ordinal == corrupt_op_idx && !rx.empty()) {
                rx[0] ^= 0x5Au; // simulated link bit-flip
            }
            const uint32_t rx_crc = htp_elastic_crc32(rx.data(), rx.size());
            if (rx_crc != s.ckpt_crc32) {
                res.n_crc_failures++;
                res.rolled_back = true;
                return res; // fail-closed atomic rollback: zero state mutated
            }

            htp_elastic_migration_op op;
            op.shard_id    = s.shard_id;
            op.kind        = s.kind;
            op.src_rank    = cur_owners[i];
            op.dst_rank    = new_owners[i];
            op.raw_bytes   = s.raw_bytes;
            op.wire_bytes  = wire_b;
            op.est_xfer_us = xfer_us;
            op.used_p2p    = use_p2p;
            op.from_ckpt   = from_ckpt;
            op.crc32       = rx_crc;

            res.ops.push_back(op);
            res.n_shards_moved++;
            if (from_ckpt) {
                res.n_ckpt_recovered++;
            }
            res.total_raw_bytes  += op.raw_bytes;
            res.total_wire_bytes += op.wire_bytes;
            total_xfer_us        += xfer_us;
            op_ordinal++;
        }

        // Atomic epoch commit: update shard owners and VRAM accounting together
        for (auto & nd : nodes_) {
            nd.vram_shard_used = 0;
        }
        epoch_++;
        for (size_t i = 0; i < shards_.size(); ++i) {
            shards_[i].owner_rank    = new_owners[i];
            shards_[i].version_epoch = epoch_;
            htp_elastic_node * dst = find_node(new_owners[i]);
            dst->vram_shard_used  += shards_[i].resident_bytes;
        }

        // Overlap P2P/host copies across active destination channels (pipelined DMA factor ~0.65)
        const double active_links = std::max(1.0, std::min(2.0, (double) active_idx.size() - 1.0));
        res.est_stall_ms = (total_xfer_us / (active_links * 1000.0)) * 0.65;
        res.new_epoch    = epoch_;
        res.committed    = true;
        return res;
    }

    uint64_t epoch() const { return epoch_; }
    const std::vector<htp_elastic_node> & nodes() const { return nodes_; }
    const std::vector<htp_elastic_shard_desc> & shards() const { return shards_; }

    const htp_elastic_node * find_node_const(uint32_t rank) const {
        for (const auto & n : nodes_) {
            if (n.rank == rank) return &n;
        }
        return nullptr;
    }

private:
    static uint64_t compute_wire_bytes(htp_elastic_payload_kind kind, uint64_t raw_bytes) {
        switch (kind) {
            case HTP_ELASTIC_PAYLOAD_KV2_HEAD:
                return (uint64_t) std::ceil((double) raw_bytes / HTP_ELASTIC_KV2_COMP_RATIO);
            case HTP_ELASTIC_PAYLOAD_GDN_STATE:
                return (uint64_t) std::ceil((double) raw_bytes / HTP_ELASTIC_GDN_COMP_RATIO);
            case HTP_ELASTIC_PAYLOAD_MOE_EXP:
            default:
                return raw_bytes; // already compact PTQ1_0 / BITCOS weight stream
        }
    }

    int find_node_index(uint32_t rank) const {
        for (size_t i = 0; i < nodes_.size(); ++i) {
            if (nodes_[i].rank == rank) return (int) i;
        }
        return -1;
    }

    htp_elastic_node * find_node(uint32_t rank) {
        const int idx = find_node_index(rank);
        return idx >= 0 ? &nodes_[(size_t) idx] : nullptr;
    }

    double                             hysteresis_min_gain_pct_ = 5.0;
    uint64_t                           epoch_                   = 1;
    std::vector<htp_elastic_node>      nodes_;
    std::vector<htp_elastic_shard_desc> shards_;
};
