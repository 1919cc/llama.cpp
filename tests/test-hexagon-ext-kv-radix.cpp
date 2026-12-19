#include "htp-ext-kv-radix.h"

#include <cmath>
#include <cstdio>
#include <vector>

static htp_ext_kv_radix_config make_default_cfg() {
    htp_ext_kv_radix_config c {};
    c.page_tokens        = 32;
    c.n_layers           = 48;   // 26B Inkling-2-Mini scale
    c.n_kv_heads         = 8;
    c.head_dim           = 128;
    c.soc_total_vmem_cap = HTP_EXT_KV_SAFE_SOC_CAP_BYTES; // 3.60 GiB
    c.soc_weights_bytes  = 3100ull * 1024ull * 1024ull;   // ~3.03 GiB SoC weights
    c.soc_kv_budget_bytes = 512ull * 1024ull * 1024ull;   // 512 MiB Tier-0 KV (85 pages @ 6 MiB)
    c.ext_npu_kv_bytes   = 16ull * 1024ull * 1024ull * 1024ull; // 16 GiB discrete eNPU LPDDR5X
    c.host_comp_kv_bytes = 8ull  * 1024ull * 1024ull * 1024ull; // 8 GiB compressed host DRAM
    c.n_ext_npus         = 2;
    c.pcie_bw_gbs        = 12.0; // Gen4 x4 effective
    c.pcie_rtt_us        = 25.0;
    c.prefill_tok_per_s  = 4000.0;
    c.prefill_power_w    = 9.5;
    c.pcie_transfer_w    = 2.5;
    c.comp_codec         = HTP_EXT_KV_CODEC_FWHT_2B;
    return c;
}

static int suite1_cow_prefix_reuse_ttft_energy() {
    auto cfg = make_default_cfg();
    htp_ext_kv_radix_cache cache(cfg);

    // 4096-token shared system + tool schema prefix (128 pages = 768 MiB FP16 -> overflows 512 MiB Tier-0 into Tier-1!)
    std::vector<uint32_t> sys_prefix(4096);
    for (uint32_t i = 0; i < 4096; ++i) sys_prefix[i] = 100u + i;
    auto pinned = cache.insert_and_pin(sys_prefix, HTP_EXT_KV_TIER_EXT_NPU, true);
    cache.unpin_pages(pinned);

    // 4 concurrent agent turns sharing the 4096-token prefix + 256 unique user tokens each
    int ok = 1;
    double avg_speedup = 0.0;
    double avg_energy_pct = 0.0;
    for (uint32_t turn = 0; turn < 4; ++turn) {
        std::vector<uint32_t> req = sys_prefix;
        for (uint32_t i = 0; i < 256; ++i) req.push_back(50000u + turn * 1000u + i);
        auto res = cache.lookup_prefix(req, false);
        if (res.hit_pages != 128u || res.miss_pages != 8u) ok = 0;
        avg_speedup += res.ttft_speedup;
        avg_energy_pct += res.energy_saved_pct;
    }
    avg_speedup /= 4.0;
    avg_energy_pct /= 4.0;

    // Verify 64-bit discrete VRAM addressing >= 4 GiB for Tier-1 pages
    const htp_ext_kv_page * p0 = cache.find_page(pinned[0]);
    if (!p0 || p0->tier != HTP_EXT_KV_TIER_EXT_NPU || p0->dev_addr < HTP_EXT_KV_DISCRETE_VA_BASE) {
        ok = 0;
    }

    std::printf("SUITE1_COW_PREFIX ok=%d hit=128/136 ttft_speedup=%.2fx energy_saved=%.1f%% dev_addr=0x%llx\n",
                ok, avg_speedup, avg_energy_pct,
                p0 ? static_cast<unsigned long long>(p0->dev_addr) : 0ull);
    return (ok && avg_speedup > 10.0 && avg_energy_pct > 90.0) ? 0 : 1;
}

static int suite2_tier_demotion_and_pin_protection() {
    auto cfg = make_default_cfg();
    // 6 MiB/page -> 60 MiB Tier-0 holds 10 pages exactly.
    cfg.soc_kv_budget_bytes = 60ull * 1024ull * 1024ull;
    htp_ext_kv_radix_cache cache(cfg);

    // Session A: 6 pinned pages (36 MiB) in Tier 0
    std::vector<uint32_t> sess_a(6 * 32);
    for (uint32_t i = 0; i < sess_a.size(); ++i) sess_a[i] = 1000u + i;
    auto h_a = cache.insert_and_pin(sess_a, HTP_EXT_KV_TIER_SOC_HTP0, true);

    // Session B: 4 unpinned pages (24 MiB) in Tier 0 -> fills Tier 0 to 60 MiB
    std::vector<uint32_t> sess_b(4 * 32);
    for (uint32_t i = 0; i < sess_b.size(); ++i) sess_b[i] = 2000u + i;
    auto h_b = cache.insert_and_pin(sess_b, HTP_EXT_KV_TIER_SOC_HTP0, true);
    cache.unpin_pages(h_b);

    // Session C: 4 new pages in Tier 0 -> must demote all 4 unpinned pages of Session B to Tier 1,
    // while keeping all 6 pinned pages of Session A intact in Tier 0 and strictly <= budget!
    std::vector<uint32_t> sess_c(4 * 32);
    for (uint32_t i = 0; i < sess_c.size(); ++i) sess_c[i] = 3000u + i;
    auto h_c = cache.insert_and_pin(sess_c, HTP_EXT_KV_TIER_SOC_HTP0, true);

    int a_in_t0 = 0, b_demoted_t1 = 0, c_in_t0 = 0;
    for (uint64_t h : h_a) {
        const auto * p = cache.find_page(h);
        if (p && p->tier == HTP_EXT_KV_TIER_SOC_HTP0 && p->pin_count == 1) a_in_t0++;
    }
    for (uint64_t h : h_b) {
        const auto * p = cache.find_page(h);
        if (p && p->tier == HTP_EXT_KV_TIER_EXT_NPU) b_demoted_t1++;
    }
    for (uint64_t h : h_c) {
        const auto * p = cache.find_page(h);
        if (p && p->tier == HTP_EXT_KV_TIER_SOC_HTP0) c_in_t0++;
    }

    const bool cap_ok = cache.soc_vmem_safe() && (cache.used_bytes(HTP_EXT_KV_TIER_SOC_HTP0) <= cfg.soc_kv_budget_bytes);
    const int ok = (a_in_t0 == 6 && b_demoted_t1 == 4 && c_in_t0 == 4 && cap_ok) ? 1 : 0;
    std::printf("SUITE2_PIN_DEMOTE ok=%d a_t0=%d/6 b_t1=%d/4 c_t0=%d/4 t0_mib=%.1f cap_ok=%d\n",
                ok, a_in_t0, b_demoted_t1, c_in_t0,
                static_cast<double>(cache.used_bytes(HTP_EXT_KV_TIER_SOC_HTP0)) / (1024.0 * 1024.0),
                cap_ok ? 1 : 0);
    return ok ? 0 : 1;
}

static int suite3_tier2_compressed_wire_cut() {
    auto cfg = make_default_cfg();
    htp_ext_kv_radix_cache cache(cfg);

    // 2048-tok cold context (64 pages) archived in Tier-2 compressed host DRAM (2-bit FWHT32)
    std::vector<uint32_t> ctx(2048);
    for (uint32_t i = 0; i < 2048; ++i) ctx[i] = 7000u + i;
    auto hashes = cache.insert_and_pin(ctx, HTP_EXT_KV_TIER_HOST_COMP, true);
    cache.unpin_pages(hashes);

    const uint64_t t2_used = cache.used_bytes(HTP_EXT_KV_TIER_HOST_COMP);
    const uint64_t fp16_total = 64ull * htp_ext_kv_page_fp16_bytes(cfg);
    const double comp_ratio = static_cast<double>(fp16_total) / static_cast<double>(t2_used);

    // Restore 2048-tok prefix + 64 new tokens onto Tier-1 eNPU
    std::vector<uint32_t> req = ctx;
    for (uint32_t i = 0; i < 64; ++i) req.push_back(99000u + i);
    auto res = cache.lookup_prefix(req, false);

    const double wire_cut = static_cast<double>(res.wire_bytes_uncomp) / static_cast<double>(res.wire_bytes_actual);
    const int ok = (res.hit_tier2 == 64u && std::fabs(comp_ratio - 6.40) < 0.01 &&
                    std::fabs(wire_cut - 6.40) < 0.01 && res.ttft_speedup > 15.0) ? 1 : 0;
    std::printf("SUITE3_TIER2_COMP ok=%d comp_ratio=%.2fx wire_cut=%.2fx ttft=%.2fms->%.2fms (%.2fx)\n",
                ok, comp_ratio, wire_cut, res.cold_ttft_ms, res.cached_ttft_ms, res.ttft_speedup);
    return ok ? 0 : 1;
}

static int suite4_aer_failover_and_vmem_guard() {
    auto cfg = make_default_cfg();
    // Attempt to configure > 3.6 GiB SoC budget; constructor must clamp strictly <= 3.6 GiB.
    cfg.soc_kv_budget_bytes = 2048ull * 1024ull * 1024ull;
    htp_ext_kv_radix_cache cache(cfg);

    // Pin 32 pages (192 MiB) across 2 eNPU ranks (16 pages on rank 0, 16 on rank 1) with Tier-2 backup
    std::vector<uint32_t> active(32 * 32);
    for (uint32_t i = 0; i < active.size(); ++i) active[i] = 42000u + i;
    auto hashes = cache.insert_and_pin(active, HTP_EXT_KV_TIER_EXT_NPU, true);

    // Fault rank 0 -> all 16 pages migrate cleanly to online peer rank 1 (0 lost)
    auto rep0 = cache.on_aer_link_fault(0);
    // Fault rank 1 as well -> all 32 pinned pages re-hydrate onto SoC Tier-0 within 3.6 GiB cap (0 lost!)
    auto rep1 = cache.on_aer_link_fault(1);

    int resident_soc = 0;
    for (uint64_t h : hashes) {
        const auto * p = cache.find_page(h);
        if (p && p->tier == HTP_EXT_KV_TIER_SOC_HTP0) resident_soc++;
    }

    const int ok = (rep0.affected_pages == 16u && rep0.migrated_to_peer == 16u && rep0.lost_pages == 0u &&
                    rep1.affected_pages == 32u && rep1.rehydrated_to_soc == 32u && rep1.lost_pages == 0u &&
                    resident_soc == 32 && rep1.vmem_safe && cache.soc_vmem_safe()) ? 1 : 0;
    std::printf("SUITE4_AER_FAILOVER ok=%d r0_peer=%u r1_soc=%u lost=%u soc_resident=%d/32 vmem_safe=%d\n",
                ok, rep0.migrated_to_peer, rep1.rehydrated_to_soc, rep0.lost_pages + rep1.lost_pages,
                resident_soc, rep1.vmem_safe ? 1 : 0);
    return ok ? 0 : 1;
}

int main() {
    int fails = 0;
    fails += suite1_cow_prefix_reuse_ttft_energy();
    fails += suite2_tier_demotion_and_pin_protection();
    fails += suite3_tier2_compressed_wire_cut();
    fails += suite4_aer_failover_and_vmem_guard();
    std::printf("EXT_NPU_KV_RADIX_SUITES_PASSED=%d/4 FAILS=%d\n", 4 - fails, fails);
    return fails ? 1 : 0;
}
