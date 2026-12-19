#include "ggml/src/ggml-hexagon/htp-ext-hybrid-state.h"

#include <cmath>
#include <cstdio>
#include <cstring>

static htp_ext_hyb_model_t make_qwen36_27b_model(uint32_t seq_len, uint64_t budget_bytes) {
    htp_ext_hyb_model_t m;
    memset(&m, 0, sizeof(m));
    // Qwen3.6-27B style hybrid: 64 layers (48 GDN linear + 16 Softmax KV, 3:1 ratio)
    m.n_layers              = 64u;
    m.seq_len               = seq_len;
    m.batch_size            = 1u;
    m.total_budget_bytes    = budget_bytes;
    m.soc_static_vmem_bytes = 3200ull * 1024ull * 1024ull;  // 3.125 GiB weights on SoC
    m.n_enpu_ranks          = 2u;
    m.enpu_vram_per_rank    = 16ull * 1024ull * 1024ull * 1024ull;

    for (uint32_t l = 0u; l < m.n_layers; ++l) {
        const bool is_softmax = ((l & 3u) == 3u);
        m.layers[l].kind = is_softmax ? HTP_EXT_HYB_LAYER_SOFTMAX_KV : HTP_EXT_HYB_LAYER_GDN_STATE;
        if (is_softmax) {
            m.layers[l].n_heads    = 8u;
            m.layers[l].head_dim   = 128u;
            m.layers[l].swa_window = 0u;
            // First/last softmax layers carry high attention sink sensitivity
            const bool edge = (l < 8u || l >= 56u);
            m.layers[l].grad_sensitivity = edge ? 12.0f : (2.0f + 0.05f * (float) l);
        } else {
            m.layers[l].n_heads    = 32u;
            m.layers[l].head_dim   = 128u;
            m.layers[l].swa_window = 0u;
            // Early and deep recurrent bottlenecks have elevated Fisher gradient norms
            const bool hot = (l == 0u || l == 1u || l == 60u || l == 61u);
            m.layers[l].grad_sensitivity = hot ? 18.0f : (1.5f + 0.03f * (float) l);
        }
    }
    return m;
}

static int test_suite1_global_grad_allocation(void) {
    // Qwen3.6-27B at 32K context: uncompressed FP16 KV + FP32 GDN = 2.09 GiB;
    // constrain total state budget to 420 MiB (~5.0x compression).
    const uint64_t budget = 420ull * 1024ull * 1024ull;
    const htp_ext_hyb_model_t m = make_qwen36_27b_model(32768u, budget);
    const htp_ext_hyb_alloc_plan_t plan = htp_ext_hyb_allocate_joint(&m);

    if (!plan.within_budget || !plan.soc_vmem_safe || plan.compression_ratio < 4.5) {
        printf("FAIL S1: budget/vmem/ratio failed (in_bud=%d soc_safe=%d ratio=%.2fx)\n",
               (int) plan.within_budget, (int) plan.soc_vmem_safe, plan.compression_ratio);
        return 1;
    }
    // High-sensitivity edge softmax layers (l=3, 7, 59, 63) must get higher precision than mid layers
    if (plan.layer_prec[3] <= plan.layer_prec[27] || plan.layer_prec[0] < HTP_EXT_HYB_PREC_LOW) {
        printf("FAIL S1: sensitivity prioritization broken (l3=%d l27=%d l0=%d)\n",
               (int) plan.layer_prec[3], (int) plan.layer_prec[27], (int) plan.layer_prec[0]);
        return 1;
    }
    if (plan.distortion_reduction < 2.5) {
        printf("FAIL S1: expected >=2.5x distortion reduction over uniform, got %.2fx\n",
               plan.distortion_reduction);
        return 1;
    }
    printf("  [S1] Qwen3.6-27B@32K: %.1f->%.1f MiB (%.2fx comp), dist_cut=%.2fx vs uniform, soc=%.1f MiB safe=%d\n",
           (double) plan.uncompressed_bytes / (1024.0 * 1024.0),
           (double) plan.allocated_bytes / (1024.0 * 1024.0),
           plan.compression_ratio, plan.distortion_reduction,
           (double) (m.soc_static_vmem_bytes + plan.soc_state_bytes) / (1024.0 * 1024.0),
           (int) plan.soc_vmem_safe);
    return 0;
}

static int test_suite2_soc_vmem_guardrail_and_swa(void) {
    // Inkling-2-Mini hybrid SWA (window=4096) + Full attention + GDN under tight SoC vmem
    htp_ext_hyb_model_t m;
    memset(&m, 0, sizeof(m));
    m.n_layers              = 48u;
    m.seq_len               = 65536u;
    m.batch_size            = 2u;
    m.total_budget_bytes    = 900ull * 1024ull * 1024ull;
    m.soc_static_vmem_bytes = 3550ull * 1024ull * 1024ull; // only ~136 MiB left under 3.60 GiB cap
    m.n_enpu_ranks          = 2u;
    m.enpu_vram_per_rank    = 16ull * 1024ull * 1024ull * 1024ull;

    for (uint32_t l = 0u; l < m.n_layers; ++l) {
        m.layers[l].kind       = HTP_EXT_HYB_LAYER_SOFTMAX_KV;
        m.layers[l].n_heads    = 4u;
        m.layers[l].head_dim   = 128u;
        m.layers[l].swa_window = ((l % 4u) == 3u) ? 0u : 4096u; // 3:1 SWA:Full
        m.layers[l].grad_sensitivity = ((l % 4u) == 3u) ? 8.0f : 2.0f;
    }
    const htp_ext_hyb_alloc_plan_t plan = htp_ext_hyb_allocate_joint(&m);
    if (!plan.soc_vmem_safe || !plan.within_budget) {
        printf("FAIL S2: SoC vmem guardrail violated (soc_tot=%llu cap=%llu)\n",
               (unsigned long long) (m.soc_static_vmem_bytes + plan.soc_state_bytes),
               (unsigned long long) HTP_EXT_HYB_SOC_VMEM_CAP);
        return 1;
    }
    if (plan.enpu_state_bytes == 0ull) {
        printf("FAIL S2: expected overflow onto discrete eNPU ranks\n");
        return 1;
    }
    printf("  [S2] Inkling-SWA@64K(B=2): %.1f->%.1f MiB (%.2fx), SoC=%.1f MiB (<=3.60 GiB OK), eNPU=%.1f MiB\n",
           (double) plan.uncompressed_bytes / (1024.0 * 1024.0),
           (double) plan.allocated_bytes / (1024.0 * 1024.0),
           plan.compression_ratio,
           (double) (m.soc_static_vmem_bytes + plan.soc_state_bytes) / (1024.0 * 1024.0),
           (double) plan.enpu_state_bytes / (1024.0 * 1024.0));
    return 0;
}

static int test_suite3_pure_write_and_crc_checkpoints(void) {
    htp_ext_hyb_ckpt_mgr_t mgr;
    htp_ext_hyb_mgr_init(&mgr, 2u, 256ull * 1024ull * 1024ull, 4ull * 1024ull * 1024ull * 1024ull, 32u);

    uint32_t win_tok = 0u;
    uint32_t leap_hits = 0u;
    for (uint32_t t = 0u; t < 160u; ++t) {
        if (htp_ext_hyb_step_pure_write(&mgr, &win_tok, 1u)) {
            leap_hits++;
            const uint64_t ph = 0xABCDEF0000000000ull + (uint64_t) (t + 1u);
            const int32_t slot = htp_ext_hyb_ckpt_save(&mgr, ph, t + 1u,
                                                       32ull * 1024ull * 1024ull,
                                                       27ull * 1024ull * 1024ull, true);
            if (slot < 0) {
                printf("FAIL S3: ckpt save failed at t=%u\n", t);
                return 1;
            }
        }
    }
    if (leap_hits != 5u || mgr.total_leaps != 5u || mgr.total_pure_writes != 160u) {
        printf("FAIL S3: pure-write window count mismatch (leaps=%u/%u pw=%u)\n",
               leap_hits, mgr.total_leaps, mgr.total_pure_writes);
        return 1;
    }

    // Verify valid lookup succeeds and corrupted CRC32 is rejected
    const int32_t hit = htp_ext_hyb_ckpt_lookup(&mgr, 0xABCDEF0000000040ull, 64u);
    if (hit < 0) {
        printf("FAIL S3: expected valid checkpoint hit at pos=64\n");
        return 1;
    }
    mgr.ckpts[hit].gdn_bytes ^= 0x100u; // inject silent corruption
    const int32_t bad = htp_ext_hyb_ckpt_lookup(&mgr, 0xABCDEF0000000040ull, 64u);
    if (bad != -2 || mgr.crc_failures != 1u) {
        printf("FAIL S3: CRC32 corruption not detected (rc=%d crc_fail=%u)\n", bad, mgr.crc_failures);
        return 1;
    }
    mgr.ckpts[hit].gdn_bytes ^= 0x100u; // restore
    printf("  [S3] Pure-write W=32: 160 toks -> 5 leaps, prefix hit + CRC32 tamper guard OK\n");
    return 0;
}

static int test_suite4_aer_failover(void) {
    htp_ext_hyb_ckpt_mgr_t mgr;
    htp_ext_hyb_mgr_init(&mgr, 2u, 128ull * 1024ull * 1024ull, 256ull * 1024ull * 1024ull, 32u);

    // Save 6 checkpoints of 64 MiB each across 2 eNPU ranks (3 per rank)
    for (uint32_t i = 0u; i < 6u; ++i) {
        const int32_t s = htp_ext_hyb_ckpt_save(&mgr, 0x1000ull + i, (i + 1u) * 32u,
                                                40ull * 1024ull * 1024ull,
                                                24ull * 1024ull * 1024ull, true);
        if (s < 0) {
            printf("FAIL S4: initial save failed at i=%u\n", i);
            return 1;
        }
    }

    // Inject fatal PCIe AER link fault on eNPU rank 1
    const uint32_t moved = htp_ext_hyb_handle_aer_fault(&mgr, 1u);
    if (moved == 0u || mgr.rank_healthy[1] || mgr.rank_used[1] != 0ull) {
        printf("FAIL S4: AER fault did not evacuate rank 1 (moved=%u used=%llu)\n",
               moved, (unsigned long long) mgr.rank_used[1]);
        return 1;
    }
    // Every single one of the 6 checkpoints must still pass CRC32 lookup with zero loss
    for (uint32_t i = 0u; i < 6u; ++i) {
        const int32_t idx = htp_ext_hyb_ckpt_lookup(&mgr, 0x1000ull + i, (i + 1u) * 32u);
        if (idx < 0 || mgr.ckpts[idx].owner_rank == 1u) {
            printf("FAIL S4: checkpoint %u lost or still on dead rank 1\n", i);
            return 1;
        }
    }
    if (mgr.rank_used[0] > mgr.rank_cap[0]) {
        printf("FAIL S4: SoC cap exceeded during AER failover\n");
        return 1;
    }
    printf("  [S4] PCIe AER rank-1 fault: %u ckpts evacuated, 6/6 CRC32 verified (0 lost), SoC cap OK\n", moved);
    return 0;
}

int main(void) {
    int fails = 0;
    fails += test_suite1_global_grad_allocation();
    fails += test_suite2_soc_vmem_guardrail_and_swa();
    fails += test_suite3_pure_write_and_crc_checkpoints();
    fails += test_suite4_aer_failover();
    if (fails == 0) {
        printf("ALL 4 EXT-NPU PHASE-20 HYBRID STATE SUITES PASSED\n");
    }
    return fails;
}
