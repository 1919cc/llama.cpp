#include "ggml/src/ggml-hexagon/htp-ext-elastic-mesh.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

static std::vector<uint8_t> make_payload(uint32_t seed, size_t len) {
    std::vector<uint8_t> buf(len);
    uint32_t x = seed * 2654435761u + 0x116E21u;
    for (size_t i = 0; i < len; ++i) {
        x = x * 1664525u + 1013904223u;
        buf[i] = (uint8_t) (x >> 24);
    }
    return buf;
}

static htp_ext_elastic_mesh build_sm8975_4enpu_mesh() {
    htp_ext_elastic_mesh mesh(5.0);

    // Rank 0: on-SoC SM8975 HTP0 (strict <= 3.60 GiB CDSP 32-bit vmem ceiling)
    htp_elastic_node soc;
    soc.rank           = 0;
    soc.kind           = HTP_ELASTIC_NODE_SOC_HTP0;
    soc.vram_cap_b     = 4ULL * 1024 * 1024 * 1024; // must clamp to 3.60 GiB automatically
    soc.vram_base_used = 3200ULL * 1024 * 1024;     // ~3.125 GiB base resident weights -> ~486 MiB headroom
    soc.mem_bw_gbps    = 82.0;
    soc.compute_tflops = 45.0;
    soc.pcie_bw_gbps   = 28.0;
    soc.p2p_mask       = 0;
    mesh.add_node(soc);

    // Ranks 1..4: 4x discrete PCIe Gen5 x4 Dragonwing / companion eNPUs (16 GiB LPDDR5X each, full P2P mesh)
    const uint32_t ext_p2p = (1u << 1) | (1u << 2) | (1u << 3) | (1u << 4);
    for (uint32_t r = 1; r <= 4; ++r) {
        htp_elastic_node enpu;
        enpu.rank           = r;
        enpu.kind           = HTP_ELASTIC_NODE_EXT_NPU;
        enpu.vram_cap_b     = 16ULL * 1024 * 1024 * 1024;
        enpu.vram_base_used = 2ULL * 1024 * 1024 * 1024;
        enpu.mem_bw_gbps    = 256.0;
        enpu.compute_tflops = 120.0;
        enpu.pcie_bw_gbps   = 56.0;
        enpu.link_rtt_us    = 9.0;
        enpu.p2p_mask       = ext_p2p & ~(1u << r);
        mesh.add_node(enpu);
    }

    // Register 8 KV-head shards (32 MiB raw FP16 -> 5 MiB resident KV2 each),
    // 4 GDN recurrent-state shards (8 MiB raw FP32 -> 2.16 MiB LeapQuant each),
    // and 16 MoE cold expert shards (64 MiB PTQ1_0 each) across ranks 1..4.
    uint32_t sid = 1;
    for (uint32_t i = 0; i < 8; ++i) {
        htp_elastic_shard_desc s;
        s.shard_id       = sid++;
        s.kind           = HTP_ELASTIC_PAYLOAD_KV2_HEAD;
        s.owner_rank     = 1u + (i % 4u);
        s.raw_bytes      = 32ULL * 1024 * 1024;
        s.resident_bytes = 5ULL * 1024 * 1024;
        s.payload        = make_payload(s.shard_id, 256);
        mesh.register_shard(s);
    }
    for (uint32_t i = 0; i < 4; ++i) {
        htp_elastic_shard_desc s;
        s.shard_id       = sid++;
        s.kind           = HTP_ELASTIC_PAYLOAD_GDN_STATE;
        s.owner_rank     = 1u + (i % 4u);
        s.raw_bytes      = 8ULL * 1024 * 1024;
        s.resident_bytes = 2260000ull; // ~2.16 MiB LeapQuant
        s.payload        = make_payload(s.shard_id, 256);
        mesh.register_shard(s);
    }
    for (uint32_t i = 0; i < 16; ++i) {
        htp_elastic_shard_desc s;
        s.shard_id       = sid++;
        s.kind           = HTP_ELASTIC_PAYLOAD_MOE_EXP;
        s.owner_rank     = 1u + (i % 4u);
        s.raw_bytes      = 64ULL * 1024 * 1024;
        s.resident_bytes = 64ULL * 1024 * 1024;
        s.payload        = make_payload(s.shard_id, 256);
        mesh.register_shard(s);
    }
    return mesh;
}

// Suite 1: Thermal derate (rank 2 drops to 0.40x @ 90C) + hysteresis suppression on tiny perturbation
static int suite_1_thermal_rebalance_and_hysteresis() {
    std::printf("[Suite 1] Thermal derate live rebalance + hysteresis guard\n");
    htp_ext_elastic_mesh mesh = build_sm8975_4enpu_mesh();

    // Verify SoC HTP0 cap strictly clamped to <= 3.60 GiB
    const auto * soc = mesh.find_node_const(0);
    if (!soc || soc->effective_cap_b() != HTP_ELASTIC_SOC_VMEM_CAP_B) {
        std::printf("FAIL SoC HTP0 cap not clamped to 3.60 GiB\n");
        return 1;
    }

    // Small 2% jitter must be ignored by hysteresis
    mesh.update_node_telemetry(2, 68.0, 0.98, HTP_ELASTIC_STATE_ONLINE);
    auto r_skip = mesh.rebalance(false);
    if (!r_skip.skipped_by_hysteresis || r_skip.committed || mesh.epoch() != 1) {
        std::printf("FAIL hysteresis should skip tiny jitter (skip=%d commit=%d gain=%.2f%%)\n",
                    (int) r_skip.skipped_by_hysteresis, (int) r_skip.committed, r_skip.predicted_gain_pct);
        return 1;
    }

    // Severe thermal derate on rank 2 (90C, 0.40x throttle) -> live P2P rebalance
    mesh.update_node_telemetry(2, 90.0, 0.40, HTP_ELASTIC_STATE_THERMAL_DERATED);
    auto r_therm = mesh.rebalance(false);
    if (!r_therm.committed || r_therm.n_shards_moved == 0 || !(r_therm.after_step_ms < r_therm.before_step_ms)) {
        std::printf("FAIL thermal rebalance failed (commit=%d moved=%u before=%.3fms after=%.3fms)\n",
                    (int) r_therm.committed, r_therm.n_shards_moved, r_therm.before_step_ms, r_therm.after_step_ms);
        return 1;
    }
    if (mesh.find_node_const(0)->total_used_b() > HTP_ELASTIC_SOC_VMEM_CAP_B) {
        std::printf("FAIL SoC HTP0 exceeded 3.60 GiB cap\n");
        return 1;
    }
    const double wire_ratio = (double) r_therm.total_raw_bytes / std::max<double>(1.0, (double) r_therm.total_wire_bytes);
    std::printf("  PASS thermal derate: moved=%u step=%.3f->%.3fms (-%.1f%%) wire_comp=%.2fx stall=%.2fms epoch=%llu\n",
                r_therm.n_shards_moved, r_therm.before_step_ms, r_therm.after_step_ms,
                r_therm.predicted_gain_pct, wire_ratio, r_therm.est_stall_ms,
                (unsigned long long) r_therm.new_epoch);
    return 0;
}

// Suite 2: Mid-decode PCIe AER fault on rank 3 -> zero-loss checkpoint evacuation + hot-plug recovery
static int suite_2_aer_failover_and_hotplug() {
    std::printf("[Suite 2] PCIe AER rank-3 failover + compressed checkpoint recovery + hot-plug rejoin\n");
    htp_ext_elastic_mesh mesh = build_sm8975_4enpu_mesh();

    mesh.inject_aer_fault(3);
    auto r_aer = mesh.rebalance(false);
    if (!r_aer.committed || r_aer.n_ckpt_recovered == 0 || r_aer.n_crc_failures != 0) {
        std::printf("FAIL AER failover failed (commit=%d ckpt=%u crc_fail=%u)\n",
                    (int) r_aer.committed, r_aer.n_ckpt_recovered, r_aer.n_crc_failures);
        return 1;
    }
    for (const auto & s : mesh.shards()) {
        if (s.owner_rank == 3) {
            std::printf("FAIL shard %u still owned by faulted rank 3\n", s.shard_id);
            return 1;
        }
    }

    const double step_3rank = r_aer.after_step_ms;

    // Hot-plug rank 3 back online -> shards migrate back smoothly, cutting straggler latency
    mesh.recover_rank(3, 50.0, 1.0);
    auto r_join = mesh.rebalance(false);
    if (!r_join.committed || r_join.n_shards_moved == 0 || !(r_join.after_step_ms < step_3rank)) {
        std::printf("FAIL hot-plug rejoin did not improve step latency (3rank=%.3fms rejoin=%.3fms)\n",
                    step_3rank, r_join.after_step_ms);
        return 1;
    }
    uint32_t on_rank3 = 0;
    for (const auto & s : mesh.shards()) {
        if (s.owner_rank == 3) on_rank3++;
    }
    if (on_rank3 == 0) {
        std::printf("FAIL recovered rank 3 received 0 shards\n");
        return 1;
    }
    std::printf("  PASS AER failover: ckpt_recovered=%u (0 lost), 3-rank=%.3fms -> hot-plug 4-rank=%.3fms (-%.1f%%, rank3=%u shards)\n",
                r_aer.n_ckpt_recovered, step_3rank, r_join.after_step_ms, r_join.predicted_gain_pct, on_rank3);
    return 0;
}

// Suite 3: Simulated PCIe wire bit-flip -> CRC32 rejection & fail-closed atomic rollback
static int suite_3_crc32_atomic_rollback() {
    std::printf("[Suite 3] CRC32 wire bit-flip detection & atomic epoch rollback\n");
    htp_ext_elastic_mesh mesh = build_sm8975_4enpu_mesh();
    const uint64_t epoch_before = mesh.epoch();

    std::vector<uint32_t> owners_before;
    for (const auto & s : mesh.shards()) owners_before.push_back(s.owner_rank);

    mesh.update_node_telemetry(1, 91.0, 0.35, HTP_ELASTIC_STATE_THERMAL_DERATED);
    auto r_bad = mesh.rebalance(false, 0); // corrupt packet 0
    if (!r_bad.rolled_back || r_bad.committed || r_bad.n_crc_failures != 1 || mesh.epoch() != epoch_before) {
        std::printf("FAIL bit-flip must trigger atomic rollback (rb=%d commit=%d crc_fail=%u epoch=%llu)\n",
                    (int) r_bad.rolled_back, (int) r_bad.committed, r_bad.n_crc_failures, (unsigned long long) mesh.epoch());
        return 1;
    }
    for (size_t i = 0; i < mesh.shards().size(); ++i) {
        if (mesh.shards()[i].owner_rank != owners_before[i]) {
            std::printf("FAIL shard %zu owner mutated despite atomic rollback\n", i);
            return 1;
        }
    }
    // Retry cleanly without corruption -> succeeds and advances epoch
    auto r_ok = mesh.rebalance(false, -1);
    if (!r_ok.committed || mesh.epoch() != epoch_before + 1) {
        std::printf("FAIL clean retry after rollback did not commit\n");
        return 1;
    }
    std::printf("  PASS bit-flip rejected (crc_fail=%u, epoch unchanged=%llu), clean retry committed (epoch=%llu)\n",
                r_bad.n_crc_failures, (unsigned long long) epoch_before, (unsigned long long) mesh.epoch());
    return 0;
}

// Suite 4: Compressed KV2 (6.40x) + LeapQuant GDN (3.71x) live P2P migration wire savings & SoC cap stress
static int suite_4_wire_compression_and_soc_cap() {
    std::printf("[Suite 4] KV2 (6.40x) + LeapQuant GDN (3.71x) P2P wire savings & SoC <= 3.60 GiB cap\n");
    htp_ext_elastic_mesh mesh(1.0);

    htp_elastic_node soc;
    soc.rank           = 0;
    soc.kind           = HTP_ELASTIC_NODE_SOC_HTP0;
    soc.vram_cap_b     = 8ULL * 1024 * 1024 * 1024;
    soc.vram_base_used = 3850000000ull; // only ~15 MB headroom below 3.60 GiB!
    soc.mem_bw_gbps    = 82.0;
    soc.compute_tflops = 45.0;
    mesh.add_node(soc);

    for (uint32_t r = 1; r <= 2; ++r) {
        htp_elastic_node e;
        e.rank           = r;
        e.kind           = HTP_ELASTIC_NODE_EXT_NPU;
        e.vram_cap_b     = 32ULL * 1024 * 1024 * 1024;
        e.vram_base_used = 1ULL * 1024 * 1024 * 1024;
        e.mem_bw_gbps    = 320.0;
        e.compute_tflops = 160.0;
        e.pcie_bw_gbps   = 64.0;
        e.p2p_mask       = (r == 1) ? (1u << 2) : (1u << 1);
        mesh.add_node(e);
    }

    // Place 6 KV2 + 4 GDN shards all on rank 1
    for (uint32_t i = 0; i < 6; ++i) {
        htp_elastic_shard_desc s;
        s.shard_id       = i + 1;
        s.kind           = HTP_ELASTIC_PAYLOAD_KV2_HEAD;
        s.owner_rank     = 1;
        s.raw_bytes      = 64ULL * 1024 * 1024;
        s.resident_bytes = 10ULL * 1024 * 1024;
        s.payload        = make_payload(s.shard_id, 128);
        mesh.register_shard(s);
    }
    for (uint32_t i = 0; i < 4; ++i) {
        htp_elastic_shard_desc s;
        s.shard_id       = 100 + i;
        s.kind           = HTP_ELASTIC_PAYLOAD_GDN_STATE;
        s.owner_rank     = 1;
        s.raw_bytes      = 16ULL * 1024 * 1024;
        s.resident_bytes = 4520000ull;
        s.payload        = make_payload(s.shard_id, 128);
        mesh.register_shard(s);
    }

    auto r = mesh.rebalance(false);
    if (!r.committed || r.n_shards_moved == 0) {
        std::printf("FAIL 2-eNPU KV2+GDN rebalance failed\n");
        return 1;
    }
    const double comp = (double) r.total_raw_bytes / (double) r.total_wire_bytes;
    if (comp < 5.0 || r.est_stall_ms > 5.0) {
        std::printf("FAIL expected >=5.0x wire compression and <=5.0ms stall (got %.2fx, %.3fms)\n", comp, r.est_stall_ms);
        return 1;
    }
    if (mesh.find_node_const(0)->total_used_b() > HTP_ELASTIC_SOC_VMEM_CAP_B) {
        std::printf("FAIL SoC HTP0 breached 3.60 GiB cap\n");
        return 1;
    }
    std::printf("  PASS KV2+GDN live P2P rebalance: moved=%u raw=%.1fMB -> wire=%.1fMB (%.2fx comp) stall=%.3fms SoC=%.3fGiB<=3.60GiB\n",
                r.n_shards_moved, (double) r.total_raw_bytes / (1024.0 * 1024.0),
                (double) r.total_wire_bytes / (1024.0 * 1024.0), comp, r.est_stall_ms,
                (double) mesh.find_node_const(0)->total_used_b() / (1024.0 * 1024.0 * 1024.0));
    return 0;
}

int main() {
    int fails = 0;
    fails += suite_1_thermal_rebalance_and_hysteresis();
    fails += suite_2_aer_failover_and_hotplug();
    fails += suite_3_crc32_atomic_rollback();
    fails += suite_4_wire_compression_and_soc_cap();
    if (fails == 0) {
        std::printf("ALL 4 EXT-NPU PHASE 21 ELASTIC MESH SUITES PASSED\n");
    } else {
        std::printf("FAILED: %d errors\n", fails);
    }
    return fails == 0 ? 0 : 1;
}
