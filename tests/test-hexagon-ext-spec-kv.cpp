// Standalone verification suite for External NPU Phase 14 (htp-ext-spec-kv.h).
#include "htp-ext-spec-kv.h"

#include <cmath>
#include <cstdint>
#include <cstdio>

using namespace htp_ext_spec_kv;

static spec_cluster_hw make_default_hw() {
    spec_cluster_hw hw;
    hw.n_enpu               = 2;
    hw.pcie_bw_gbs          = 14.0;   // PCIe Gen4 x8 / MHI effective
    hw.pcie_rtt_us          = 18.0;   // MHI doorbell RTT
    hw.p2p_bw_gbs           = 24.0;   // eNPU-to-eNPU P2P fabric
    hw.soc_draft_tok_us     = 2400.0; // SoC HTP0 PTQ1_0 draft token (~416 tok/s)
    hw.enpu_verify_b1_us    = 18000.0; // 70B-class eNPU target B=1 decode
    hw.enpu_verify_slope_us = 1200.0; // HMX batch-(K+1) incremental verify cost
    hw.soc_draft_vmem_bytes = 2200ull * 1024ull * 1024ull; // 2.2 GiB <= 3.6 GiB safe ceiling
    hw.enpu_vram_bytes      = 32ull * 1024ull * 1024ull * 1024ull;
    return hw;
}

static spec_model_geom make_default_geom(kv_wire_codec codec) {
    spec_model_geom g;
    g.n_layers    = 48;
    g.n_kv_heads  = 8;
    g.head_dim    = 128;
    g.hidden_dim  = 5120;
    g.context_len = 32768;
    g.kv_codec    = codec;
    return g;
}

int main() {
    int fails = 0;

    // Suite 1: Optimal draft depth K + FWHT2_LLOYD 2-bit KV wire cut vs FP16 on 2x eNPU & MHI-constrained link
    {
        const spec_cluster_hw hw = make_default_hw();
        const spec_round_cost c_kv2  = eval_spec_round(hw, make_default_geom(KV_WIRE_FWHT2_LLOYD), 2, 4, 0.80);
        // Also evaluate MHI/MTP-constrained link (0.6 GB/s, 600 us MTP draft, 32 KV heads) where FP16 KV wire stalls.
        spec_cluster_hw mhi_hw = hw;
        mhi_hw.pcie_bw_gbs = 0.6;
        mhi_hw.soc_draft_tok_us = 600.0;
        spec_model_geom wide_fp16 = make_default_geom(KV_WIRE_FP16);
        wide_fp16.n_kv_heads = 32;
        spec_model_geom wide_kv2 = make_default_geom(KV_WIRE_FWHT2_LLOYD);
        wide_kv2.n_kv_heads = 32;
        const spec_round_cost m_fp16 = eval_spec_round(mhi_hw, wide_fp16, 2, 4, 0.80);
        const spec_round_cost m_kv2  = eval_spec_round(mhi_hw, wide_kv2,  2, 4, 0.80);
        const double wire_cut = kv_codec_bpw(KV_WIRE_FP16) / kv_codec_bpw(KV_WIRE_FWHT2_LLOYD);
        const bool ok = (wire_cut >= 6.39) && (c_kv2.speedup_vs_ar > 1.45) && (m_kv2.tok_per_sec > m_fp16.tok_per_sec * 1.15);
        if (!ok) ++fails;
        printf("Suite 1 (2x eNPU Spec+KV2): ok=%d wire_cut=%.2fx kv2_tps=%.1f speedup_vs_ar=%.2fx mhi_kv2=%.1f vs mhi_fp16=%.1f (%.2fx)\n",
               (int) ok, wire_cut, c_kv2.tok_per_sec, c_kv2.speedup_vs_ar, m_kv2.tok_per_sec, m_fp16.tok_per_sec,
               m_kv2.tok_per_sec / m_fp16.tok_per_sec);
    }

    // Suite 2: Atomic KV-ring speculative commit & rollback cursor invariant across partial/zero/full accepts
    {
        htp_ext_spec_kv_coordinator coord;
        coord.init(make_default_hw(), make_default_geom(KV_WIRE_FWHT2_LLOYD), 1024);
        const uint32_t accept_pattern[8] = { 4, 2, 0, 3, 5, 1, 4, 0 };
        uint32_t expected_pos = 1024;
        for (int r = 0; r < 8; ++r) {
            const uint32_t k_before = coord.select_optimal_k();
            const uint32_t acc      = (accept_pattern[r] < k_before) ? accept_pattern[r] : k_before;
            coord.run_round(accept_pattern[r]);
            expected_pos += acc + 1u;
        }
        const bool ok = (coord.ring.commit_cursor == expected_pos) &&
                        (coord.ring.spec_cursor == expected_pos) &&
                        (coord.ring.in_flight() == 0) &&
                        (coord.ring.rollbacks >= 3) &&
                        (coord.ring.bytes_rolled_back > 0) &&
                        (coord.soc_vmem_safe);
        if (!ok) ++fails;
        printf("Suite 2 (KV-ring commit/rollback): ok=%d pos=%u exp=%u inflight=%u rollbacks=%u rolled_KB=%.1f\n",
               (int) ok, coord.ring.commit_cursor, expected_pos, coord.ring.in_flight(),
               coord.ring.rollbacks, (double) coord.ring.bytes_rolled_back / 1024.0);
    }

    // Suite 3: Closed-loop adaptive K response to acceptance drop (alpha 0.85 -> 0.15)
    {
        htp_ext_spec_kv_coordinator coord;
        coord.init(make_default_hw(), make_default_geom(KV_WIRE_FWHT2_QJL), 0);
        coord.ema_alpha = 0.88;
        const uint32_t k_high = coord.select_optimal_k();
        for (int r = 0; r < 12; ++r) {
            coord.run_round(0); // sustained hard-domain rejection
        }
        const uint32_t k_low = coord.select_optimal_k();
        const bool ok = (k_high >= 3) && (k_low == 0) && (coord.ema_alpha < 0.35);
        if (!ok) ++fails;
        printf("Suite 3 (Adaptive K control): ok=%d k_high=%u -> k_low=%u final_alpha=%.3f\n",
               (int) ok, k_high, k_low, coord.ema_alpha);
    }

    // Suite 4: AER PCIe link-fault isolation (2 eNPU -> 1 eNPU) + SoC 3.6 GiB vmem ceiling enforcement
    {
        htp_ext_spec_kv_coordinator coord;
        coord.init(make_default_hw(), make_default_geom(KV_WIRE_FWHT2_LLOYD), 2048);
        const uint32_t pos0 = coord.ring.commit_cursor;
        coord.run_round(3);
        const bool faulted = coord.report_aer_fault(1);
        const uint32_t act_after = coord.active_enpu_count();
        coord.run_round(2);

        // Verify oversized draft model (>3.6 GiB) safely disables SoC drafting (K=0).
        spec_cluster_hw over_hw = make_default_hw();
        over_hw.soc_draft_vmem_bytes = 3900ull * 1024ull * 1024ull;
        htp_ext_spec_kv_coordinator over_coord;
        over_coord.init(over_hw, make_default_geom(KV_WIRE_FWHT2_LLOYD), 0);
        const uint32_t k_over = over_coord.select_optimal_k();

        const bool ok = faulted && (act_after == 1) && (coord.aer_faults == 1) &&
                        (coord.ring.commit_cursor > pos0) && (coord.ring.in_flight() == 0) &&
                        (!over_coord.soc_vmem_safe) && (k_over == 0);
        if (!ok) ++fails;
        printf("Suite 4 (AER degrade & vmem guard): ok=%d active=%u faults=%u pos=%u over_safe=%d k_over=%u\n",
               (int) ok, act_after, coord.aer_faults, coord.ring.commit_cursor, (int) over_coord.soc_vmem_safe, k_over);
    }

    printf("EXT_NPU_SPEC_KV_SUITES_PASSED=%d/4 FAILS=%d\n", 4 - fails, fails);
    return fails ? 1 : 0;
}
