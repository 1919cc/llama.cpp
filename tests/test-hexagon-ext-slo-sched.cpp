#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

#include "htp-ext-slo-sched.h"

using namespace htp_ext_slo;

static std::vector<device_rank_state> make_soc_plus_2ext(uint64_t soc_mib, uint64_t ext_mib) {
    std::vector<device_rank_state> ranks;

    device_rank_state soc;
    soc.rank_id            = 0;
    soc.is_soc_htp0        = true;
    soc.online             = true;
    soc.kv_cap_bytes       = soc_mib * 1024ull * 1024ull;
    soc.temp_c             = 62.0;
    soc.prefill_tok_per_ms = 8.0;
    soc.decode_tok_per_ms  = 0.11;
    ranks.push_back(soc);

    for (uint32_t r = 1; r <= 2; ++r) {
        device_rank_state ext;
        ext.rank_id            = r;
        ext.is_soc_htp0        = false;
        ext.online             = true;
        ext.kv_cap_bytes       = ext_mib * 1024ull * 1024ull;
        ext.temp_c             = 58.0;
        ext.prefill_tok_per_ms = 14.0;
        ext.decode_tok_per_ms  = 0.16;
        ranks.push_back(ext);
    }
    return ranks;
}

static int suite1_chunked_prefill_eliminates_hol() {
    auto run_mode = [](bool enable_chunking) {
        sched_config cfg;
        cfg.enable_chunking   = enable_chunking;
        cfg.max_token_budget  = 256;
        cfg.min_prefill_chunk = 32;
        cfg.bytes_per_kv_page = 512ull * 1024ull;

        slo_batch_scheduler sched(cfg, make_soc_plus_2ext(2048, 8192));

        // 4 active interactive chat decodes
        for (uint64_t i = 0; i < 4; ++i) {
            tenant_request r;
            r.req_id         = 100 + i;
            r.tier           = priority_tier::INTERACTIVE;
            r.prompt_tokens  = 128;
            r.max_gen_tokens = 40;
            r.arrival_ms     = 0.0;
            r.ttft_slo_ms    = 300.0;
            r.itl_p99_slo_ms = 35.0;
            sched.submit(r);
        }

        // Two long 4096-tok RAG prompts arrive mid-decode
        for (uint64_t i = 0; i < 2; ++i) {
            tenant_request r;
            r.req_id         = 200 + i;
            r.tier           = priority_tier::BATCH_RAG;
            r.prompt_tokens  = 4096;
            r.max_gen_tokens = 16;
            r.arrival_ms     = 25.0 + 15.0 * static_cast<double>(i);
            r.ttft_slo_ms    = 3500.0;
            r.itl_p99_slo_ms = 60.0;
            sched.submit(r);
        }

        int guard = 0;
        while (!sched.all_completed() && guard++ < 5000) {
            sched.run_step();
        }
        return sched.finalize_metrics();
    };

    const sched_metrics unchunked = run_mode(false);
    const sched_metrics chunked   = run_mode(true);

    const double itl_cut = (unchunked.p99_itl_ms - chunked.p99_itl_ms) / unchunked.p99_itl_ms * 100.0;
    std::printf("[Suite 1] HOL Chunked Prefill: unchunked_p99=%.2fms (slo=%.1f%%) -> chunked_p99=%.2fms (slo=%.1f%%) cut=%.1f%% cksum_err=%u\n",
        unchunked.p99_itl_ms, unchunked.slo_attainment_pct,
        chunked.p99_itl_ms, chunked.slo_attainment_pct, itl_cut, chunked.checksum_errors);

    if (chunked.completed_reqs != 6) return 1;
    if (chunked.checksum_errors != 0) return 1;
    if (chunked.p99_itl_ms >= 0.50 * unchunked.p99_itl_ms) return 1;
    if (chunked.slo_attainment_pct < 99.9) return 1;
    return 0;
}

static int suite2_tier2_compressed_preemption_zero_loss() {
    sched_config cfg;
    cfg.enable_chunking   = true;
    cfg.max_token_budget  = 256;
    cfg.tier2_mode        = kv_compress_mode::KV2BIT; // 6.40x
    cfg.bytes_per_kv_page = 1024ull * 1024ull;        // 1 MiB/page

    // Tight VRAM pool: 48 MiB total across SoC + 1 eNPU so concurrent requests force preemption
    std::vector<device_rank_state> ranks;
    device_rank_state soc;
    soc.rank_id = 0; soc.is_soc_htp0 = true; soc.online = true;
    soc.kv_cap_bytes = 16ull * 1024ull * 1024ull;
    soc.prefill_tok_per_ms = 6.0; soc.decode_tok_per_ms = 0.10;
    ranks.push_back(soc);

    device_rank_state ext;
    ext.rank_id = 1; ext.is_soc_htp0 = false; ext.online = true;
    ext.kv_cap_bytes = 32ull * 1024ull * 1024ull;
    ext.prefill_tok_per_ms = 12.0; ext.decode_tok_per_ms = 0.15;
    ranks.push_back(ext);

    slo_batch_scheduler sched(cfg, ranks);

    // Fill pool with 3 long background RAG jobs (each ~16 pages = 16 MiB)
    for (uint64_t i = 0; i < 3; ++i) {
        tenant_request r;
        r.req_id         = 300 + i;
        r.tier           = priority_tier::BATCH_RAG;
        r.prompt_tokens  = 512;
        r.max_gen_tokens = 24;
        r.arrival_ms     = 0.0;
        r.ttft_slo_ms    = 4000.0;
        r.itl_p99_slo_ms = 120.0;
        sched.submit(r);
    }

    // Two high-priority interactive requests arrive while VRAM is saturated
    for (uint64_t i = 0; i < 2; ++i) {
        tenant_request r;
        r.req_id         = 400 + i;
        r.tier           = priority_tier::INTERACTIVE;
        r.prompt_tokens  = 256;
        r.max_gen_tokens = 20;
        r.arrival_ms     = 40.0 + 10.0 * static_cast<double>(i);
        r.ttft_slo_ms    = 500.0;
        r.itl_p99_slo_ms = 45.0;
        sched.submit(r);
    }

    int guard = 0;
    while (!sched.all_completed() && guard++ < 5000) {
        sched.run_step();
    }
    const sched_metrics m = sched.finalize_metrics();
    const double comp_ratio = (m.tier2_wire_bytes > 0)
        ? (static_cast<double>(m.tier2_raw_bytes) / static_cast<double>(m.tier2_wire_bytes))
        : 0.0;

    std::printf("[Suite 2] Tier-2 Preemption & Resume: completed=%u preempts=%u resumes=%u comp=%.2fx cksum_err=%u\n",
        m.completed_reqs, m.total_preemptions, m.total_resumes, comp_ratio, m.checksum_errors);

    if (m.completed_reqs != 5) return 1;
    if (m.total_preemptions < 1 || m.total_resumes != m.total_preemptions) return 1;
    if (m.checksum_errors != 0 || m.dropped_tokens != 0) return 1;
    if (comp_ratio < 6.30) return 1;
    return 0;
}

static int suite3_soc_cap_and_thermal_derate() {
    sched_config cfg;
    cfg.enable_chunking   = true;
    cfg.max_token_budget  = 256;
    cfg.thermal_warn_c    = 80.0;
    cfg.thermal_crit_c    = 88.0;

    // Pass oversized 6 GiB SoC cap to verify strict clamping <= 3.60 GiB
    auto ranks = make_soc_plus_2ext(6144, 8192);
    slo_batch_scheduler sched(cfg, ranks);

    if (sched.ranks()[0].kv_cap_bytes > kSocSafeCapBytes) {
        std::printf("[Suite 3] FAIL: SoC cap not clamped\n");
        return 1;
    }

    tenant_request r;
    r.req_id         = 501;
    r.tier           = priority_tier::AGENT_TOOL;
    r.prompt_tokens  = 1024;
    r.max_gen_tokens = 8;
    r.arrival_ms     = 0.0;
    r.ttft_slo_ms    = 2000.0;
    r.itl_p99_slo_ms = 50.0;
    sched.submit(r);

    const step_trace cool_step = sched.run_step();
    sched.set_rank_temperature(1, 88.0); // Critical thermal spike
    const step_trace hot_step  = sched.run_step();

    int guard = 0;
    while (!sched.all_completed() && guard++ < 5000) {
        sched.run_step();
    }
    const sched_metrics m = sched.finalize_metrics();

    std::printf("[Suite 3] Thermal & 3.6GiB Cap: soc_cap=%.2fGiB cool_budget=%u hot_budget=%u (scale=%.2f) peak_soc=%.2fMiB cksum_err=%u\n",
        static_cast<double>(sched.ranks()[0].kv_cap_bytes) / (1024.0 * 1024.0 * 1024.0),
        cool_step.effective_budget, hot_step.effective_budget, hot_step.thermal_scale,
        static_cast<double>(m.peak_soc_kv_bytes) / (1024.0 * 1024.0), m.checksum_errors);

    if (cool_step.effective_budget != 256) return 1;
    if (hot_step.effective_budget != 128 || std::fabs(hot_step.thermal_scale - 0.50) > 1e-6) return 1;
    if (m.peak_soc_kv_bytes > kSocSafeCapBytes) return 1;
    if (m.completed_reqs != 1 || m.checksum_errors != 0) return 1;
    return 0;
}

static int suite4_aer_rank_loss_mid_batch() {
    sched_config cfg;
    cfg.enable_chunking   = true;
    cfg.max_token_budget  = 256;
    cfg.bytes_per_kv_page = 512ull * 1024ull;

    slo_batch_scheduler sched(cfg, make_soc_plus_2ext(2048, 24)); // 24 MiB/ext rank forces SoC HTP0 spillover on rank-1 AER down

    for (uint64_t i = 0; i < 6; ++i) {
        tenant_request r;
        r.req_id         = 600 + i;
        r.tier           = (i < 3) ? priority_tier::INTERACTIVE : priority_tier::AGENT_TOOL;
        r.prompt_tokens  = 384;
        r.max_gen_tokens = 24;
        r.arrival_ms     = 0.0;
        r.ttft_slo_ms    = 1500.0;
        r.itl_p99_slo_ms = 60.0;
        sched.submit(r);
    }

    // Run 3 steps so requests are active on discrete ranks 1 & 2
    for (int s = 0; s < 3; ++s) {
        sched.run_step();
    }

    // Inject PCIe AER link-down on rank 1 mid-batch
    const uint32_t migrated = sched.handle_aer_rank_down(1);

    int guard = 0;
    while (!sched.all_completed() && guard++ < 5000) {
        sched.run_step();
    }
    const sched_metrics m = sched.finalize_metrics();

    std::printf("[Suite 4] AER Failover Mid-Batch: migrated=%u aer_events=%u completed=%u/6 lost=%u cksum_err=%u peak_soc=%.2fMiB\n",
        migrated, m.aer_failovers, m.completed_reqs, m.dropped_tokens, m.checksum_errors,
        static_cast<double>(m.peak_soc_kv_bytes) / (1024.0 * 1024.0));

    if (migrated == 0 || m.aer_failovers != migrated) return 1;
    if (m.completed_reqs != 6) return 1;
    if (m.dropped_tokens != 0 || m.checksum_errors != 0) return 1;
    if (m.peak_soc_kv_bytes > kSocSafeCapBytes) return 1;
    return 0;
}

int main() {
    int fails = 0;
    fails += suite1_chunked_prefill_eliminates_hol();
    fails += suite2_tier2_compressed_preemption_zero_loss();
    fails += suite3_soc_cap_and_thermal_derate();
    fails += suite4_aer_rank_loss_mid_batch();
    std::printf("EXT_NPU_SLO_SCHED_SUITES_PASSED=%d/4 FAILS=%d\n", 4 - fails, fails);
    return fails ? 1 : 0;
}
