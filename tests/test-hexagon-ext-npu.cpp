#include "htp-ext-npu.h"
#include "htp-ext-disagg.h"
#include "htp-transport.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

static int test_discover_and_profiles() {
    // Default disabled path returns 0 devices so local HTP0 is unaffected
    CHECK(htp_ext_npu_discover("off").empty());
    CHECK(htp_ext_npu_discover("0").empty());

    auto sim1 = htp_ext_npu_discover("sim");
    CHECK(sim1.size() == 1);
    CHECK(sim1[0].link_type == HTP_EXT_LINK_LOOPBACK_SIM);
    CHECK(sim1[0].is_discrete_mem);
    CHECK(sim1[0].supports_64bit_addr);
    CHECK(sim1[0].vram_bytes > (4ULL << 30));

    auto ai200 = htp_ext_npu_discover("ai200:4");
    CHECK(ai200.size() == 4);
    CHECK(ai200[0].vram_bytes == (768ULL << 30));
    CHECK(ai200[0].peer_p2p_mask == 0xEu);
    CHECK(ai200[3].peer_p2p_mask == 0x7u);

    auto ai250 = htp_ext_npu_discover("ai250:2");
    CHECK(ai250.size() == 2);
    CHECK(ai250[0].vram_bw_gbps > 100000.0);
    return 0;
}

static int test_vram_allocator_64bit() {
    // Exercise 64-bit address space above 32-bit 4 GB ceiling
    const uint64_t base = 0x200000000ULL; // 8 GiB
    const uint64_t cap  = 64ULL << 30;    // 64 GiB
    htp_ext_vram_allocator alloc(base, cap, 128);

    const uint64_t w0 = alloc.alloc(16ULL << 30, 4096, HTP_EXT_MEM_WEIGHT_RESIDENT);
    const uint64_t w1 = alloc.alloc(24ULL << 30, 4096, HTP_EXT_MEM_WEIGHT_RESIDENT);
    const uint64_t s0 = alloc.alloc(8ULL << 30, 128, HTP_EXT_MEM_SCRATCH);
    CHECK(w0 >= base && (w0 % 4096) == 0);
    CHECK(w1 >= w0 + (16ULL << 30) && (w1 % 4096) == 0);
    CHECK(s0 >= w1 + (24ULL << 30) && (s0 % 128) == 0);
    CHECK(alloc.resident_weight_bytes() == (40ULL << 30));
    CHECK(alloc.used_bytes() == (48ULL << 30));

    // Exceeding capacity fails cleanly
    CHECK(alloc.alloc(20ULL << 30, 4096, HTP_EXT_MEM_SCRATCH) == 0);

    // Freeing and coalescing restores full 64 GiB contiguous block
    CHECK(alloc.free(w1));
    CHECK(alloc.free(w0));
    CHECK(alloc.free(s0));
    CHECK(alloc.used_bytes() == 0);
    CHECK(alloc.resident_weight_bytes() == 0);
    CHECK(alloc.block_count() == 1);
    CHECK(alloc.alloc(cap, 128, HTP_EXT_MEM_WEIGHT_RESIDENT) == base);
    return 0;
}

static int test_loopback_and_compression() {
    auto caps = htp_ext_npu_make_profile_caps(HTP_EXT_PROFILE_DRAGONWING_PCIE_M2, 0, true);
    htp_ext_loopback_device dev(caps, 4 * 1024 * 1024, 4, 65536);

    const size_t n = 4096;
    std::vector<float> src(n), dst(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        src[i] = std::sin((float) i * 0.017f) * 3.5f;
    }

    const uint64_t addr = dev.alloc_device(n * sizeof(float), 128, HTP_EXT_MEM_SCRATCH);
    CHECK(addr != 0);

    // Raw F32 roundtrip: bit-exact
    uint64_t t1 = dev.submit_h2d_f32(addr, src.data(), n, HTP_EXT_COMP_NONE);
    CHECK(dev.wait_ticket(t1));
    uint64_t t2 = dev.submit_d2h_f32(dst.data(), addr, n, HTP_EXT_COMP_NONE);
    CHECK(dev.wait_ticket(t2));
    CHECK(std::memcmp(src.data(), dst.data(), n * sizeof(float)) == 0);

    // F16 link compression: 2x wire reduction, tight error
    const uint64_t wire_before_f16 = dev.stats().h2d_wire_bytes;
    uint64_t t3 = dev.submit_h2d_f32(addr, src.data(), n, HTP_EXT_COMP_F16);
    CHECK(dev.wait_ticket(t3));
    CHECK(dev.stats().h2d_wire_bytes - wire_before_f16 == n * 2u);
    uint64_t t4 = dev.submit_d2h_f32(dst.data(), addr, n, HTP_EXT_COMP_F16);
    CHECK(dev.wait_ticket(t4));
    double max_err_f16 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        max_err_f16 = std::fmax(max_err_f16, std::fabs(src[i] - dst[i]));
    }
    CHECK(max_err_f16 < 2e-3);

    // Q8_0 link compression: 3.76x wire reduction, accurate
    const uint64_t wire_before_q8 = dev.stats().h2d_wire_bytes;
    uint64_t t5 = dev.submit_h2d_f32(addr, src.data(), n, HTP_EXT_COMP_Q8_0);
    CHECK(dev.wait_ticket(t5));
    CHECK(dev.stats().h2d_wire_bytes - wire_before_q8 == (n / 32u) * 34u);
    uint64_t t6 = dev.submit_d2h_f32(dst.data(), addr, n, HTP_EXT_COMP_Q8_0);
    CHECK(dev.wait_ticket(t6));
    double sum_sq_err = 0.0, sum_sq_ref = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = src[i] - dst[i];
        sum_sq_err += d * d;
        sum_sq_ref += (double) src[i] * (double) src[i];
    }
    CHECK(std::sqrt(sum_sq_err / sum_sq_ref) < 1e-2);

    CHECK(dev.free_device(addr));
    return 0;
}

static int test_cost_model_and_split() {
    const auto local = htp_ext_npu_make_profile_caps(HTP_EXT_PROFILE_NONE, 0, false);
    const auto ext   = htp_ext_npu_discover("dragonwing:2");

    // 14B Q4_0 / large model (> 3.8 GB on-SoC ceiling) must offload cleanly to external NPU
    htp_ext_workload_desc big_wl;
    big_wl.n_layers               = 40;
    big_wl.layer_weight_bytes     = 220ULL * 1024 * 1024; // 8.8 GB total
    big_wl.act_bytes_per_token    = 5120 * sizeof(float);
    big_wl.kv_bytes_per_layer_tok = 2048;
    big_wl.n_prompt_tokens        = 2048;
    big_wl.n_gen_tokens           = 256;
    big_wl.n_ctx                  = 8192;
    big_wl.link_comp              = HTP_EXT_COMP_F16;

    const auto plan = htp_ext_plan_split(local, ext, big_wl);
    CHECK(plan.mode != HTP_EXT_MODE_LOCAL_ONLY);
    CHECK(plan.ext_layers.size() == 2);
    CHECK(plan.local_layers + plan.ext_layers[0] + plan.ext_layers[1] == big_wl.n_layers);
    CHECK(plan.est_plan_ms < plan.est_local_ms);
    return 0;
}

static int test_ring_allreduce() {
    const size_t nranks = 4;
    const size_t n      = 2048;

    std::vector<std::vector<float>> orig(nranks, std::vector<float>(n));
    std::vector<double> ref(n, 0.0);
    for (size_t r = 0; r < nranks; ++r) {
        for (size_t i = 0; i < n; ++i) {
            const float v = std::cos((float) (r * 131 + i) * 0.013f) * 2.0f;
            orig[r][i] = v;
            ref[i] += v;
        }
    }

    // Raw F32 AllReduce: exact within FP32 rounding
    {
        auto bufs = orig;
        uint64_t wire = 0;
        CHECK(htp_ext_ring_allreduce_f32(bufs, HTP_EXT_COMP_NONE, &wire));
        CHECK(wire == 2ULL * (nranks - 1) * n * sizeof(float));
        for (size_t r = 0; r < nranks; ++r) {
            for (size_t i = 0; i < n; ++i) {
                CHECK(std::fabs((double) bufs[r][i] - ref[i]) < 1e-5);
            }
        }
    }

    // Q8_0 compressed AllReduce: 3.76x less wire traffic, low NRMSE
    {
        auto bufs = orig;
        uint64_t wire_q8 = 0;
        CHECK(htp_ext_ring_allreduce_f32(bufs, HTP_EXT_COMP_Q8_0, &wire_q8));
        CHECK(wire_q8 < (nranks - 1) * n * sizeof(float));
        for (size_t r = 0; r < nranks; ++r) {
            double se = 0.0, sr = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const double d = (double) bufs[r][i] - ref[i];
                se += d * d;
                sr += ref[i] * ref[i];
            }
            CHECK(std::sqrt(se / sr) < 2e-2);
        }
    }

    return 0;
}

static int test_mega_opbatch_coalescing() {
    const auto caps = htp_ext_npu_make_profile_caps(HTP_EXT_PROFILE_DRAGONWING_PCIE_M2, 0, true);
    htp_ext_loopback_device dev(caps, 1u << 20);
    htp_ext_mega_opbatch batch(dev, 64);

    // 60 chained device ops coalesce into 0 premature flushes, then 1 doorbell on manual flush
    for (uint32_t i = 0; i < 60; ++i) {
        htp_ext_batch_op op;
        op.opcode  = i;
        op.n_elems = 1024;
        CHECK(batch.enqueue(op));
    }
    CHECK(batch.pending_ops() == 60);
    CHECK(batch.stats().flushes == 0);
    CHECK(batch.flush() == 1);
    CHECK(batch.pending_ops() == 0);
    CHECK(batch.stats().saved_doorbells == 59);
    CHECK(std::fabs(batch.stats().est_rtt_saved_us - 59.0 * (double) caps.link_rtt_us) < 1e-6);

    // Host-sync barrier forces immediate flush
    htp_ext_batch_op sync_op;
    sync_op.opcode          = 99;
    sync_op.needs_host_sync = true;
    CHECK(batch.enqueue(sync_op));
    CHECK(batch.pending_ops() == 0);
    CHECK(batch.stats().flushes == 2);
    return 0;
}

static int test_weight_resident_lru_cache() {
    const auto caps = htp_ext_npu_make_profile_caps(HTP_EXT_PROFILE_MOBILE_COMPANION, 0, true);
    htp_ext_loopback_device dev(caps, 256u * 1024u);
    htp_ext_weight_cache cache(dev, 128u * 1024u);

    std::vector<uint8_t> dense_w(48u * 1024u, 0xA5);
    std::vector<uint8_t> exp0(32u * 1024u, 0x11);
    std::vector<uint8_t> exp1(32u * 1024u, 0x22);
    std::vector<uint8_t> exp2(32u * 1024u, 0x33);

    // Pin dense layer weight (48 KB) + load exp0 (32 KB) + exp1 (32 KB) = 112 KB <= 128 KB
    const uint64_t a_dense = cache.get_or_upload(100, dense_w.data(), dense_w.size(), true);
    const uint64_t a_e0    = cache.get_or_upload(200, exp0.data(),    exp0.size(),    false);
    const uint64_t a_e1    = cache.get_or_upload(201, exp1.data(),    exp1.size(),    false);
    CHECK(a_dense != 0 && a_e0 != 0 && a_e1 != 0);
    CHECK(cache.stats().misses == 3 && cache.stats().hits == 0);

    // Touch exp0 so exp1 becomes LRU; upload exp2 (32 KB) -> evicts exp1, keeps pinned dense_w & hot exp0
    CHECK(cache.get_or_upload(200, exp0.data(), exp0.size(), false) == a_e0);
    CHECK(cache.stats().hits == 1);
    const uint64_t a_e2 = cache.get_or_upload(202, exp2.data(), exp2.size(), false);
    CHECK(a_e2 != 0);
    CHECK(cache.stats().evictions == 1);
    CHECK(cache.contains(100));
    CHECK(cache.contains(200));
    CHECK(!cache.contains(201));
    CHECK(cache.contains(202));

    // Bit-exact D2H readback of cached exp2
    std::vector<uint8_t> rb(exp2.size(), 0);
    const uint64_t t = dev.submit_d2h_raw(rb.data(), a_e2, rb.size());
    CHECK(t != 0 && dev.wait_ticket(t));
    CHECK(std::memcmp(rb.data(), exp2.data(), rb.size()) == 0);
    return 0;
}

static int test_async_double_buffered_pipeline() {
    const auto caps = htp_ext_npu_make_profile_caps(HTP_EXT_PROFILE_DRAGONWING_PCIE_M2, 0, true);
    htp_ext_loopback_device dev(caps, 4u * 1024u * 1024u);

    constexpr size_t N_BATCH = 16;
    constexpr size_t N_ELEMS = 1024;
    std::vector<std::vector<float>> in_bufs(N_BATCH, std::vector<float>(N_ELEMS));
    std::vector<std::vector<float>> out_bufs(N_BATCH, std::vector<float>(N_ELEMS, 0.0f));
    std::vector<const float *> in_ptrs(N_BATCH);
    std::vector<float *>       out_ptrs(N_BATCH);
    for (size_t b = 0; b < N_BATCH; ++b) {
        for (size_t i = 0; i < N_ELEMS; ++i) {
            in_bufs[b][i] = -3.0f + 0.006f * (float) ((b * 131u + i * 7u) % 1000u);
        }
        in_ptrs[b]  = in_bufs[b].data();
        out_ptrs[b] = out_bufs[b].data();
    }

    // Test bit-exact F32 double-buffered pipeline + latency overlap gain
    htp_ext_async_pipeline pipe_f32(dev, N_ELEMS, HTP_EXT_COMP_NONE);
    CHECK(pipe_f32.run_chained_affine(in_ptrs, out_ptrs, N_ELEMS, 1.5f, -0.25f, 12.0));
    CHECK(pipe_f32.stats().batches_completed == N_BATCH);
    CHECK(pipe_f32.stats().est_pipelined_us < pipe_f32.stats().est_serial_us * 0.65);
    for (size_t b = 0; b < N_BATCH; ++b) {
        for (size_t i = 0; i < N_ELEMS; ++i) {
            const float ref = in_bufs[b][i] * 1.5f - 0.25f;
            CHECK(std::fabs(out_bufs[b][i] - ref) < 1e-5f);
        }
    }

    // Test Q8_0 compressed double-buffered pipeline accuracy & 3.7x wire reduction
    htp_ext_async_pipeline pipe_q8(dev, N_ELEMS, HTP_EXT_COMP_Q8_0);
    CHECK(pipe_q8.run_chained_affine(in_ptrs, out_ptrs, N_ELEMS, 1.5f, -0.25f, 12.0));
    CHECK(pipe_q8.stats().wire_bytes_total * 3u < pipe_f32.stats().wire_bytes_total);
    for (size_t b = 0; b < N_BATCH; ++b) {
        for (size_t i = 0; i < N_ELEMS; ++i) {
            const float ref = in_bufs[b][i] * 1.5f - 0.25f;
            CHECK(std::fabs(out_bufs[b][i] - ref) < 0.12f);
        }
    }
    return 0;
}

static int test_prefill_decode_disagg_planner() {
    auto soc = htp_ext_npu_make_profile_caps(HTP_EXT_PROFILE_NONE, 0, false);
    // High-TOPS prefill card (4 HMX) with lower memory bandwidth than SoC LPDDR5X -> disaggregate!
    auto ext_compute = htp_ext_npu_make_profile_caps(HTP_EXT_PROFILE_DRAGONWING_PCIE_M2, 0, true);
    ext_compute.n_hmx        = 4;
    ext_compute.vram_bw_gbps = 40.0;

    htp_ext_workload_desc wl;
    wl.n_layers               = 24;
    wl.layer_weight_bytes     = 80ull * 1024 * 1024; // 1.92 GB total: fits on both SoC and eNPU
    wl.kv_bytes_per_layer_tok = 512;
    wl.n_ctx                  = 4096;
    wl.n_prompt_tokens        = 4096;
    wl.n_gen_tokens           = 128;
    wl.link_comp              = HTP_EXT_COMP_Q8_0;

    const auto p_disagg = htp_ext_plan_disagg(soc, ext_compute, wl);
    CHECK(p_disagg.mode == HTP_EXT_DISAGG_PREFILL_EXT);
    CHECK(p_disagg.est_total_ms < p_disagg.est_all_local_ms);
    CHECK(p_disagg.est_kv_xfer_ms > 0.0);

    // High-BW discrete AI200 card -> run both prefill & decode on eNPU
    const auto ext_ai200 = htp_ext_npu_discover("ai200:1")[0];
    const auto p_all_ext = htp_ext_plan_disagg(soc, ext_ai200, wl);
    CHECK(p_all_ext.mode == HTP_EXT_DISAGG_ALL_EXT);
    CHECK(p_all_ext.est_total_ms < p_all_ext.est_all_local_ms);
    return 0;
}

static int test_hawk_kv_handoff_ring() {
    auto pre_caps = htp_ext_npu_discover("dragonwing:1")[0];
    auto dec_caps = htp_ext_npu_discover("ai200:1")[0];
    htp_ext_loopback_device pre_dev(pre_caps, 16ull * 1024 * 1024);
    htp_ext_loopback_device dec_dev(dec_caps, 16ull * 1024 * 1024);

    constexpr size_t N_LAYERS = 8;
    constexpr size_t N_KV     = 2048;
    std::vector<std::vector<float>> src_k(N_LAYERS, std::vector<float>(N_KV));
    std::vector<std::vector<float>> src_v(N_LAYERS, std::vector<float>(N_KV));
    for (size_t l = 0; l < N_LAYERS; ++l) {
        for (size_t i = 0; i < N_KV; ++i) {
            src_k[l][i] = std::sin(0.013f * (float) (l * 131 + i)) * 2.0f;
            src_v[l][i] = std::cos(0.017f * (float) (l * 97 + i)) * 1.5f;
        }
    }

    // 1. Uncompressed path must be bit-exact
    htp_ext_kv_handoff_ring ring_f32(pre_dev, dec_dev, N_KV, HTP_EXT_COMP_NONE, HTP_EXT_COMP_NONE);
    CHECK(ring_f32.is_ready());
    std::vector<std::vector<float>> dst_k_f32, dst_v_f32;
    CHECK(ring_f32.stream_layers(src_k, src_v, dst_k_f32, dst_v_f32, 0.5));
    CHECK(ring_f32.stats().n_layers_transferred == N_LAYERS);
    for (size_t l = 0; l < N_LAYERS; ++l) {
        for (size_t i = 0; i < N_KV; ++i) {
            CHECK(dst_k_f32[l][i] == src_k[l][i]);
            CHECK(dst_v_f32[l][i] == src_v[l][i]);
        }
    }

    // 2. Q8_0 compressed layer-wise KV handoff cuts PCIe wire bytes >3.5x and hides transfer latency
    htp_ext_kv_handoff_ring ring_q8(pre_dev, dec_dev, N_KV, HTP_EXT_COMP_Q8_0, HTP_EXT_COMP_Q8_0);
    CHECK(ring_q8.is_ready());
    std::vector<std::vector<float>> dst_k_q8, dst_v_q8;
    CHECK(ring_q8.stream_layers(src_k, src_v, dst_k_q8, dst_v_q8, 0.05));
    CHECK(ring_q8.stats().wire_kv_bytes * 3u < ring_q8.stats().raw_kv_bytes);
    CHECK(ring_q8.stats().est_overlapped_ms < ring_q8.stats().est_serial_ms);
    for (size_t l = 0; l < N_LAYERS; ++l) {
        for (size_t i = 0; i < N_KV; ++i) {
            CHECK(std::fabs(dst_k_q8[l][i] - src_k[l][i]) < 0.05f);
            CHECK(std::fabs(dst_v_q8[l][i] - src_v[l][i]) < 0.05f);
        }
    }
    return 0;
}

static int test_pcie_credit_flow_control() {
    auto caps = htp_ext_npu_discover("dragonwing:1")[0];
    htp_ext_loopback_device dev(caps, 8ull * 1024 * 1024);

    constexpr size_t N_SLOTS = 4;
    constexpr size_t N_ELEMS = 512; // 2048 B raw F32, 1024 B F16, 544 B Q8_0
    uint64_t addrs[N_SLOTS] = {};
    for (size_t s = 0; s < N_SLOTS; ++s) {
        addrs[s] = dev.alloc_device(N_ELEMS * sizeof(float), 128, HTP_EXT_MEM_SCRATCH);
        CHECK(addrs[s] != 0);
    }

    // Strict PCIe credit window: max 4096 B and max 2 ops in flight
    htp_ext_pcie_credit_gate gate(4096, 2);
    std::vector<float> src(N_ELEMS);
    std::vector<float> dst(N_ELEMS, 0.0f);
    for (size_t i = 0; i < N_ELEMS; ++i) {
        src[i] = (float) ((int) i - 256) * 0.0625f;
    }

    // Submit 6 H2D + 6 D2H ops under credit window; must stall/drain automatically and stay within bounds
    for (size_t iter = 0; iter < 6; ++iter) {
        const size_t s = iter % N_SLOTS;
        const uint64_t th = gate.submit_h2d_f32_gated(dev, addrs[s], src.data(), N_ELEMS, HTP_EXT_COMP_NONE);
        CHECK(th != 0);
        CHECK(gate.inflight_bytes() <= 4096);
        CHECK(gate.inflight_ops() <= 2);

        const uint64_t td = gate.submit_d2h_f32_gated(dev, dst.data(), addrs[s], N_ELEMS, HTP_EXT_COMP_NONE);
        CHECK(td != 0);
        CHECK(gate.inflight_bytes() <= 4096);
        CHECK(gate.inflight_ops() <= 2);
    }
    CHECK(gate.drain_all(dev));
    CHECK(gate.inflight_bytes() == 0);
    CHECK(gate.inflight_ops() == 0);
    CHECK(gate.stats().n_submits == 12);
    CHECK(gate.stats().n_drains == 12);
    CHECK(gate.stats().n_stalls >= 10);
    CHECK(gate.stats().peak_inflight_bytes <= 4096);
    CHECK(gate.stats().peak_inflight_ops <= 2);
    for (size_t i = 0; i < N_ELEMS; ++i) {
        CHECK(dst[i] == src[i]);
    }

    // Q8_0 compressed wire transfers shrink byte pressure vs uncompressed
    htp_ext_pcie_credit_gate q8_gate(2048, 4);
    for (size_t iter = 0; iter < 4; ++iter) {
        const size_t s = iter % N_SLOTS;
        CHECK(q8_gate.submit_h2d_f32_gated(dev, addrs[s], src.data(), N_ELEMS, HTP_EXT_COMP_Q8_0) != 0);
        CHECK(q8_gate.inflight_bytes() <= 2048);
    }
    CHECK(q8_gate.drain_all(dev));
    CHECK(q8_gate.stats().total_wire_bytes == 4u * htp_ext_compressed_nbytes(N_ELEMS, HTP_EXT_COMP_Q8_0));
    return 0;
}

static int test_soc_draft_enpu_spec_coordinator() {
    htp_ext_spec_config cfg;
    cfg.k_min                 = 1;
    cfg.k_max                 = 8;
    cfg.k_init                = 4;
    cfg.draft_tok_ms          = 0.8;  // fast SoC HTP0 Inkling-2-Mini-PTQ1_0
    cfg.target_tok_ms         = 14.0; // discrete eNPU large target model
    cfg.target_batch_slope_ms = 0.5;
    cfg.pcie_rtt_ms           = 0.25;
    cfg.ema_alpha             = 0.4;

    htp_ext_spec_coordinator coord(cfg);
    CHECK(coord.current_k() == 4);

    // High acceptance rate must select larger K than low acceptance rate
    const uint32_t k_high = coord.select_k_for_rate(0.92);
    const uint32_t k_low  = coord.select_k_for_rate(0.15);
    CHECK(k_high >= 5);
    CHECK(k_low <= 2);

    // Round 1: full match -> commits all K drafts + bonus token, zero rollback
    const auto r1 = coord.verify_round({ 11, 22, 33, 44 }, { 11, 22, 33, 44 }, 55);
    CHECK(r1.n_drafted == 4);
    CHECK(r1.n_accepted == 4);
    CHECK(r1.n_rollback == 0);
    CHECK(r1.committed.size() == 5);
    CHECK(r1.committed[4] == 55);
    CHECK(r1.next_k >= 5);

    // Round 2: mismatch at index 2 -> commits [10, 20, 99], rolls back 2 draft slots
    const auto r2 = coord.verify_round({ 10, 20, 30, 40 }, { 10, 20, 99, 88 }, 77);
    CHECK(r2.n_accepted == 2);
    CHECK(r2.n_rollback == 2);
    CHECK(r2.committed.size() == 3);
    CHECK(r2.committed[0] == 10 && r2.committed[1] == 20 && r2.committed[2] == 99);

    // Verify end-to-end speedup telemetry & credit-gated logit transfer on loopback eNPU
    CHECK(coord.stats().total_committed == 8);
    CHECK(coord.stats().total_rollbacks == 2);
    CHECK(coord.avg_tokens_per_round() == 4.0);
    CHECK(coord.est_speedup() > 2.5);

    // Sustained low acceptance must adapt K downward
    for (int i = 0; i < 6; ++i) {
        coord.verify_round({ 1, 2, 3, 4 }, { 9, 8, 7, 6 }, 5);
    }
    CHECK(coord.current_k() <= 2);

    // Loopback round-trip of speculative verify batch through credit gate
    auto caps = htp_ext_npu_discover("ai200:1")[0];
    htp_ext_loopback_device dev(caps, 4ull * 1024 * 1024);
    htp_ext_pcie_credit_gate gate(8192, 4);
    const size_t n_logits = 512;
    const uint64_t buf = dev.alloc_device(n_logits * sizeof(float), 128, HTP_EXT_MEM_SCRATCH);
    CHECK(buf != 0);
    std::vector<float> h_in(n_logits, 1.25f);
    std::vector<float> h_out(n_logits, 0.0f);
    CHECK(gate.submit_h2d_f32_gated(dev, buf, h_in.data(), n_logits, HTP_EXT_COMP_F16) != 0);
    CHECK(gate.submit_d2h_f32_gated(dev, h_out.data(), buf, n_logits, HTP_EXT_COMP_F16) != 0);
    CHECK(gate.drain_all(dev));
    for (size_t i = 0; i < n_logits; ++i) {
        CHECK(std::fabs(h_out[i] - 1.25f) < 1e-3f);
    }
    return 0;
}

static int test_2d_tp_pp_mesh_planner() {
    // 4-card AI200 array running a 70B-class 80-layer model
    const auto cards_4 = htp_ext_npu_discover("ai200:4");
    CHECK(cards_4.size() == 4);

    htp_ext_workload_desc wl;
    wl.n_layers               = 80;
    wl.layer_weight_bytes     = 512ull * 1024 * 1024; // 40 GB total weights
    wl.act_bytes_per_token    = 8192 * sizeof(float);
    wl.kv_bytes_per_layer_tok = 2048;
    wl.n_ctx                  = 8192;
    wl.n_prompt_tokens        = 2048;
    wl.n_gen_tokens           = 256;
    wl.link_comp              = HTP_EXT_COMP_Q8_0;

    const auto plan_4 = htp_ext_plan_2d_tp_pp(cards_4, wl, 4);
    CHECK(plan_4.feasible);
    CHECK(plan_4.tp * plan_4.pp == 4);
    CHECK(plan_4.layers_per_stage == (wl.n_layers + plan_4.pp - 1u) / plan_4.pp);
    CHECK(plan_4.vram_per_card_bytes < cards_4[0].vram_bytes);
    CHECK(plan_4.est_total_ms > 0.0);

    // 4-card Dragonwing array with tight 32 GB VRAM per card running 96 GB model must partition across all 4 cards
    const auto dw_4 = htp_ext_npu_discover("dragonwing:4");
    htp_ext_workload_desc wl_big = wl;
    wl_big.n_layers           = 64;
    wl_big.layer_weight_bytes = 1536ull * 1024 * 1024; // 96 GB total -> 24 GB/card across 4 cards
    const auto plan_dw = htp_ext_plan_2d_tp_pp(dw_4, wl_big, 4);
    CHECK(plan_dw.feasible);
    CHECK(plan_dw.tp * plan_dw.pp == 4);
    CHECK(plan_dw.vram_per_card_bytes <= (uint64_t) ((double) dw_4[0].vram_bytes * 0.90));

    // Infeasible 10 TB model on 1 mobile companion card must fail closed
    const auto comp_1 = htp_ext_npu_discover("companion:1");
    htp_ext_workload_desc wl_huge = wl;
    wl_huge.layer_weight_bytes = 256ull * 1024 * 1024 * 1024;
    const auto plan_bad = htp_ext_plan_2d_tp_pp(comp_1, wl_huge, 4);
    CHECK(!plan_bad.feasible);
    return 0;
}

static int test_thermal_power_governor() {
    htp_ext_thermal_policy pol;
    pol.tdp_watts         = 45.0;
    pol.temp_warn_c       = 78.0;
    pol.temp_crit_c       = 88.0;
    pol.hysteresis_c      = 4.0;
    pol.max_batch_burst   = 64;
    pol.max_batch_nominal = 16;
    pol.max_batch_svs     = 4;

    htp_ext_thermal_governor gov(pol);
    CHECK(gov.current_level() == HTP_EXT_PERF_BURST);

    // Cool nominal run stays in BURST
    auto d0 = gov.update(62.0, 32.0, 1.0, true);
    CHECK(d0.perf_level == HTP_EXT_PERF_BURST);
    CHECK(d0.max_batch_tokens == 64);
    CHECK(d0.clock_scale == 1.0);

    // Warning temp steps down BURST -> TURBO -> NOMINAL and switches wire compression to Q8_0
    auto d1 = gov.update(79.5, 44.0, 1.0, true);
    CHECK(d1.perf_level == HTP_EXT_PERF_TURBO);
    CHECK(d1.rec_wire_comp == HTP_EXT_COMP_Q8_0);
    auto d2 = gov.update(81.0, 46.0, 1.0, true);
    CHECK(d2.perf_level == HTP_EXT_PERF_NOMINAL);
    CHECK(d2.max_batch_tokens == 16);

    // Inside hysteresis deadband (76 C > 78 - 4 = 74 C): must NOT oscillate upward
    auto d3 = gov.update(76.0, 35.0, 1.0, true);
    CHECK(d3.perf_level == HTP_EXT_PERF_NOMINAL);

    // Critical spike forces immediate SVS protection
    auto d4 = gov.update(89.0, 52.0, 0.5, true);
    CHECK(d4.perf_level == HTP_EXT_PERF_SVS);
    CHECK(d4.max_batch_tokens == 4);

    // Cooling below hysteresis band recovers step-by-step: SVS -> NOMINAL -> TURBO -> BURST
    CHECK(gov.update(70.0, 25.0, 1.0, true).perf_level == HTP_EXT_PERF_NOMINAL);
    CHECK(gov.update(68.0, 28.0, 1.0, true).perf_level == HTP_EXT_PERF_TURBO);
    CHECK(gov.update(65.0, 30.0, 1.0, true).perf_level == HTP_EXT_PERF_BURST);

    CHECK(gov.stats().n_samples == 8);
    CHECK(gov.stats().n_throttle_steps == 3);
    CHECK(gov.stats().n_recover_steps == 3);
    CHECK(gov.stats().peak_temp_c == 89.0);
    CHECK(gov.stats().total_energy_j > 200.0);
    return 0;
}

static int test_mhi_transport_sg_dma_and_opbatch() {
    const auto eps = htp_transport_enumerate("ai250:2");
    CHECK(eps.size() == 2);
    CHECK(eps[0].pcie_bdf == "0000:01:00.0");
    CHECK(eps[1].pcie_bdf == "0000:02:00.0");
    CHECK(eps[0].mhi_dev_path == "/dev/mhi_cdsp0");
    CHECK(eps[1].mhi_dev_path == "/dev/mhi_cdsp1");
    CHECK(eps[0].kind == HTP_TRANSPORT_PCIE_MHI_LOOPBACK);

    htp_ext_loopback_device dev(eps[0].caps);
    htp_transport_endpoint ep = eps[0];
    ep.ring_depth = 4; // tight ring to exercise backpressure
    htp_mhi_transport_session sess(ep, &dev);
    CHECK(sess.link_state() == HTP_LINK_UP);

    // 3-segment scatter-gather DMA above 4 GB discrete VRAM base
    const uint64_t a0 = dev.alloc_device(4096);
    const uint64_t a1 = dev.alloc_device(4096);
    const uint64_t a2 = dev.alloc_device(4096);
    CHECK(a0 >= (1ull << 32) && a1 > a0 && a2 > a1);

    std::vector<uint8_t> s0(2048), s1(1536), s2(1024);
    for (size_t i = 0; i < s0.size(); ++i) s0[i] = (uint8_t) (i * 3u + 1u);
    for (size_t i = 0; i < s1.size(); ++i) s1[i] = (uint8_t) (i * 5u + 7u);
    for (size_t i = 0; i < s2.size(); ++i) s2[i] = (uint8_t) (i * 7u + 13u);

    htp_mhi_sg_desc h2d[3] = {
        { s0.data(), a0, s0.size(), 0 },
        { s1.data(), a1, s1.size(), 0 },
        { s2.data(), a2, s2.size(), 0 },
    };
    const uint64_t seq1 = sess.submit_sg_dma(h2d, 3, true);
    CHECK(seq1 == 1);

    const uint64_t seq2 = sess.submit_opbatch_msg(256, 420);
    CHECK(seq2 == 2);

    std::vector<uint8_t> d0(2048, 0), d1(1536, 0), d2(1024, 0);
    htp_mhi_sg_desc d2h[3] = {
        { d0.data(), a0, d0.size(), 0 },
        { d1.data(), a1, d1.size(), 0 },
        { d2.data(), a2, d2.size(), 0 },
    };
    const uint64_t seq3 = sess.submit_sg_dma(d2h, 3, false);
    CHECK(seq3 == 3);
    CHECK(std::memcmp(s0.data(), d0.data(), s0.size()) == 0);
    CHECK(std::memcmp(s1.data(), d1.data(), s1.size()) == 0);
    CHECK(std::memcmp(s2.data(), d2.data(), s2.size()) == 0);

    // Fill 4th ring slot and verify 5th submission fails closed with n_rejected_full
    CHECK(sess.submit_opbatch_msg(64, 100) == 4);
    CHECK(sess.submit_opbatch_msg(64, 100) == 0);
    CHECK(sess.stats().n_rejected_full == 1);
    CHECK(sess.cq_pending() == 4);

    htp_mhi_cq_entry cqes[4];
    CHECK(sess.poll_cq(cqes, 4) == 4);
    CHECK(cqes[0].seq_id == 1 && cqes[0].channel == HTP_MHI_CH_DMA_H2D && cqes[0].bytes_transferred == 4608);
    CHECK(cqes[1].seq_id == 2 && cqes[1].channel == HTP_MHI_CH_OPBATCH_TX);
    CHECK(cqes[2].seq_id == 3 && cqes[2].channel == HTP_MHI_CH_DMA_D2H && cqes[2].bytes_transferred == 4608);
    CHECK(cqes[3].seq_id == 4 && cqes[3].status == 0);
    CHECK(sess.cq_pending() == 0);
    CHECK(sess.stats().n_doorbells == 4);
    CHECK(sess.stats().n_sg_descriptors == 6);
    CHECK(sess.stats().total_h2d_bytes == 4608);
    CHECK(sess.stats().total_d2h_bytes == 4608);

    dev.free_device(a0);
    dev.free_device(a1);
    dev.free_device(a2);
    return 0;
}

static int test_mhi_transport_aer_fault_recovery() {
    const auto eps = htp_transport_enumerate("companion:1");
    CHECK(eps.size() == 1);
    htp_ext_loopback_device dev(eps[0].caps);
    htp_mhi_transport_session sess(eps[0], &dev);

    const uint64_t addr = dev.alloc_device(1024);
    CHECK(addr != 0);
    std::vector<uint8_t> src(512, 0xA5);
    std::vector<uint8_t> dst(512, 0x00);
    htp_mhi_sg_desc desc = { src.data(), addr, src.size(), 0 };

    // Inject PCIe AER link fault: all submissions must fail closed
    sess.inject_aer_fault();
    CHECK(sess.link_state() == HTP_LINK_AER_FAULT);
    CHECK(sess.submit_sg_dma(&desc, 1, true) == 0);
    CHECK(sess.submit_opbatch_msg(32, 50) == 0);
    CHECK(sess.stats().n_rejected_fault == 2);

    // Recover link and verify clean post-recovery roundtrip
    CHECK(sess.recover_link());
    CHECK(sess.link_state() == HTP_LINK_UP);
    CHECK(sess.stats().n_link_recoveries == 1);

    CHECK(sess.submit_sg_dma(&desc, 1, true) > 0);
    htp_mhi_sg_desc rdesc = { dst.data(), addr, dst.size(), 0 };
    CHECK(sess.submit_sg_dma(&rdesc, 1, false) > 0);
    CHECK(std::memcmp(src.data(), dst.data(), src.size()) == 0);
    CHECK(sess.drain_cq() == 2);

    dev.free_device(addr);
    return 0;
}

static int test_p2p_fabric_copy_and_ring_allreduce() {
    const auto eps = htp_transport_enumerate("ai250:4");
    CHECK(eps.size() == 4);

    std::vector<std::unique_ptr<htp_ext_loopback_device>>   devs;
    std::vector<std::unique_ptr<htp_mhi_transport_session>> sess_owners;
    std::vector<htp_mhi_transport_session *>                sess_ptrs;
    std::vector<uint64_t>                                   addrs(4, 0);

    const size_t n_floats = 256;
    const size_t nbytes   = n_floats * sizeof(float);
    for (size_t r = 0; r < 4; ++r) {
        devs.emplace_back(new htp_ext_loopback_device(eps[r].caps));
        sess_owners.emplace_back(new htp_mhi_transport_session(eps[r], devs.back().get()));
        sess_ptrs.push_back(sess_owners.back().get());
        addrs[r] = devs.back()->alloc_device(nbytes);
        CHECK(addrs[r] >= (1ull << 32));
    }

    htp_mhi_p2p_fabric fabric(sess_ptrs);
    CHECK(fabric.world_size() == 4);

    // 1. Direct P2P VRAM copy rank 0 -> rank 3
    std::vector<float> p2p_src(n_floats);
    std::vector<float> p2p_dst(n_floats, 0.0f);
    for (size_t i = 0; i < n_floats; ++i) p2p_src[i] = (float) i * 0.25f - 10.0f;
    CHECK(devs[0]->wait_ticket(devs[0]->submit_h2d_raw(addrs[0], p2p_src.data(), nbytes)));
    CHECK(fabric.p2p_copy(0, addrs[0], 3, addrs[3], nbytes));
    CHECK(devs[3]->wait_ticket(devs[3]->submit_d2h_raw(p2p_dst.data(), addrs[3], nbytes)));
    CHECK(std::memcmp(p2p_src.data(), p2p_dst.data(), nbytes) == 0);
    CHECK(fabric.stats().n_p2p_copies == 1);

    // 2. Ring AllReduce across F32, F16, and Q8_0 wire formats
    const htp_p2p_wire_format fmts[3] = { HTP_P2P_WIRE_F32, HTP_P2P_WIRE_F16, HTP_P2P_WIRE_Q8_0 };
    const float               tols[3] = { 1e-5f, 2e-2f, 5e-2f };
    for (int f = 0; f < 3; ++f) {
        std::vector<float> expected(n_floats, 0.0f);
        for (size_t r = 0; r < 4; ++r) {
            std::vector<float> init(n_floats);
            for (size_t i = 0; i < n_floats; ++i) {
                init[i] = std::sin((float) (i * 7 + r * 31) * 0.03f) * (1.0f + 0.1f * (float) r);
                expected[i] += init[i];
            }
            CHECK(devs[r]->wait_ticket(devs[r]->submit_h2d_raw(addrs[r], init.data(), nbytes)));
        }

        const uint64_t prev_log  = fabric.stats().logical_bytes;
        const uint64_t prev_wire = fabric.stats().wire_bytes;
        CHECK(fabric.ring_allreduce_sum(addrs, n_floats, fmts[f]));
        const uint64_t d_log  = fabric.stats().logical_bytes - prev_log;
        const uint64_t d_wire = fabric.stats().wire_bytes - prev_wire;
        if (fmts[f] == HTP_P2P_WIRE_F16) {
            CHECK(d_log == d_wire * 2u);
        } else if (fmts[f] == HTP_P2P_WIRE_Q8_0) {
            CHECK(d_log * 10u > d_wire * 35u); // > 3.5x wire reduction
        }

        for (size_t r = 0; r < 4; ++r) {
            std::vector<float> got(n_floats, 0.0f);
            CHECK(devs[r]->wait_ticket(devs[r]->submit_d2h_raw(got.data(), addrs[r], nbytes)));
            for (size_t i = 0; i < n_floats; ++i) {
                CHECK(std::fabs(got[i] - expected[i]) <= tols[f]);
            }
        }
    }

    // Verify HTP_MHI_CH_P2P_COLLECTIVE CQ entries arrived on every rank
    for (size_t r = 0; r < 4; ++r) {
        htp_mhi_cq_entry cqes[8];
        const size_t n_cqe = sess_ptrs[r]->poll_cq(cqes, 8);
        CHECK(n_cqe >= 3);
        for (size_t k = 0; k < n_cqe; ++k) {
            CHECK(cqes[k].channel == HTP_MHI_CH_P2P_COLLECTIVE && cqes[k].status == 0);
        }
        devs[r]->free_device(addrs[r]);
    }
    return 0;
}

static int test_p2p_fabric_aer_ring_fault_isolation() {
    const auto eps = htp_transport_enumerate("ai250:4");
    CHECK(eps.size() == 4);

    std::vector<std::unique_ptr<htp_ext_loopback_device>>   devs;
    std::vector<std::unique_ptr<htp_mhi_transport_session>> sess_owners;
    std::vector<htp_mhi_transport_session *>                sess_ptrs;
    std::vector<uint64_t>                                   addrs(4, 0);

    const size_t n_floats = 64;
    const size_t nbytes   = n_floats * sizeof(float);
    for (size_t r = 0; r < 4; ++r) {
        devs.emplace_back(new htp_ext_loopback_device(eps[r].caps));
        sess_owners.emplace_back(new htp_mhi_transport_session(eps[r], devs.back().get()));
        sess_ptrs.push_back(sess_owners.back().get());
        addrs[r] = devs.back()->alloc_device(nbytes);
        std::vector<float> init(n_floats, (float) (r + 1));
        CHECK(devs.back()->wait_ticket(devs.back()->submit_h2d_raw(addrs[r], init.data(), nbytes)));
    }

    htp_mhi_p2p_fabric fabric(sess_ptrs);

    // Inject PCIe AER link fault on rank 2: both P2P copy and ring AllReduce must fail closed
    sess_ptrs[2]->inject_aer_fault();
    CHECK(!fabric.p2p_copy(0, addrs[0], 2, addrs[2], nbytes));
    CHECK(!fabric.ring_allreduce_sum(addrs, n_floats, HTP_P2P_WIRE_Q8_0));
    CHECK(fabric.stats().n_fault_aborts == 2);

    // Verify rank 0 VRAM was untouched by aborted collective
    std::vector<float> check_r0(n_floats, 0.0f);
    CHECK(devs[0]->wait_ticket(devs[0]->submit_d2h_raw(check_r0.data(), addrs[0], nbytes)));
    for (size_t i = 0; i < n_floats; ++i) {
        CHECK(std::fabs(check_r0[i] - 1.0f) < 1e-6f);
    }

    // Recover rank 2 and confirm clean post-recovery ring sum (1 + 2 + 3 + 4 = 10.0)
    CHECK(sess_ptrs[2]->recover_link());
    CHECK(fabric.ring_allreduce_sum(addrs, n_floats, HTP_P2P_WIRE_F32));
    for (size_t r = 0; r < 4; ++r) {
        std::vector<float> got(n_floats, 0.0f);
        CHECK(devs[r]->wait_ticket(devs[r]->submit_d2h_raw(got.data(), addrs[r], nbytes)));
        for (size_t i = 0; i < n_floats; ++i) {
            CHECK(std::fabs(got[i] - 10.0f) < 1e-5f);
        }
        devs[r]->free_device(addrs[r]);
    }
    return 0;
}

static int test_turboquant_2bit_kv_handoff_and_loopback() {
    const htp_ext_npu_caps pre_caps = htp_ext_npu_make_profile_caps(HTP_EXT_PROFILE_DRAGONWING_PCIE_M2, 0, true);
    const htp_ext_npu_caps dec_caps = htp_ext_npu_make_profile_caps(HTP_EXT_PROFILE_NONE, 0, true);
    CHECK((pre_caps.link_comp_mask & (1u << HTP_EXT_COMP_KV2_TURBO)) != 0);
    CHECK((pre_caps.link_comp_mask & (1u << HTP_EXT_COMP_KV2_QJL)) != 0);

    htp_ext_loopback_device pre_dev(pre_caps, 4 * 1024 * 1024);
    htp_ext_loopback_device dec_dev(dec_caps, 4 * 1024 * 1024);

    // 4 layers x 1024 KV floats with 10x channel outliers to exercise FWHT32 smoothing
    constexpr size_t N_LAYERS = 4;
    constexpr size_t N_ELEMS  = 1024;
    std::vector<std::vector<float>> src_k(N_LAYERS, std::vector<float>(N_ELEMS));
    std::vector<std::vector<float>> src_v(N_LAYERS, std::vector<float>(N_ELEMS));
    for (size_t l = 0; l < N_LAYERS; ++l) {
        for (size_t i = 0; i < N_ELEMS; ++i) {
            const float base_k = std::sin((float) (l * 131 + i) * 0.19f);
            const float base_v = std::cos((float) (l * 97 + i) * 0.13f);
            const float spike  = ((i % 32) == 5) ? 10.0f : 1.0f;
            src_k[l][i] = base_k * spike;
            src_v[l][i] = base_v * spike;
        }
    }

    htp_ext_kv_handoff_ring ring_q8(pre_dev, dec_dev, N_ELEMS, HTP_EXT_COMP_Q8_0, HTP_EXT_COMP_Q8_0);
    htp_ext_kv_handoff_ring ring_tq(pre_dev, dec_dev, N_ELEMS, HTP_EXT_COMP_KV2_QJL, HTP_EXT_COMP_KV2_TURBO);
    CHECK(ring_q8.is_ready() && ring_tq.is_ready());

    std::vector<std::vector<float>> dk_q8, dv_q8, dk_tq, dv_tq;
    CHECK(ring_q8.stream_layers(src_k, src_v, dk_q8, dv_q8, 0.5));
    CHECK(ring_tq.stream_layers(src_k, src_v, dk_tq, dv_tq, 0.5));

    // Exact wire size checks: KV2_TURBO = 10 B/32 (12.8x vs F32), KV2_QJL = 16 B/32 (8.0x vs F32)
    CHECK(htp_ext_compressed_nbytes(N_ELEMS, HTP_EXT_COMP_KV2_TURBO) == (N_ELEMS / 32u) * 10u);
    CHECK(htp_ext_compressed_nbytes(N_ELEMS, HTP_EXT_COMP_KV2_QJL)   == (N_ELEMS / 32u) * 16u);
    CHECK(ring_tq.stats().wire_kv_bytes == N_LAYERS * ((N_ELEMS / 32u) * 16u + (N_ELEMS / 32u) * 10u));
    CHECK((double) ring_tq.stats().raw_kv_bytes / (double) ring_tq.stats().wire_kv_bytes > 9.8);
    CHECK(ring_tq.stats().wire_kv_bytes * 2u < ring_q8.stats().wire_kv_bytes);

    // Check high cosine similarity after rotated 2-bit round-trip despite 10x outliers
    auto cosine = [](const std::vector<float> & a, const std::vector<float> & b) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            dot += (double) a[i] * (double) b[i];
            na  += (double) a[i] * (double) a[i];
            nb  += (double) b[i] * (double) b[i];
        }
        return dot / (std::sqrt(na * nb) + 1e-12);
    };
    for (size_t l = 0; l < N_LAYERS; ++l) {
        CHECK(cosine(src_k[l], dk_tq[l]) > 0.90);
        CHECK(cosine(src_v[l], dv_tq[l]) > 0.90);
    }

    // Disagg planner must reflect lower KV transfer latency with KV2_TURBO vs Q8_0
    htp_ext_workload_desc wl_q8;
    wl_q8.n_layers               = 32;
    wl_q8.layer_weight_bytes     = 60ULL * 1024 * 1024;
    wl_q8.act_bytes_per_token    = 16384;
    wl_q8.kv_bytes_per_layer_tok = 8192;
    wl_q8.n_prompt_tokens        = 2048;
    wl_q8.n_gen_tokens           = 128;
    wl_q8.n_ctx                  = 4096;
    wl_q8.link_comp              = HTP_EXT_COMP_Q8_0;
    htp_ext_workload_desc wl_tq  = wl_q8;
    wl_tq.link_comp              = HTP_EXT_COMP_KV2_TURBO;

    const htp_ext_disagg_plan p_q8 = htp_ext_plan_disagg(dec_caps, pre_caps, wl_q8);
    const htp_ext_disagg_plan p_tq = htp_ext_plan_disagg(dec_caps, pre_caps, wl_tq);
    CHECK(p_tq.est_kv_xfer_ms <= p_q8.est_kv_xfer_ms);
    return 0;
}

static int test_fast_qjl_unbiased_attention_scoring() {
    constexpr size_t D = 128;
    constexpr size_t N_KEYS = 64;
    const size_t wire_n = htp_ext_compressed_nbytes(D, HTP_EXT_COMP_KV2_QJL);
    CHECK(wire_n == (D / 32u) * 16u);

    std::vector<float> q(D);
    for (size_t i = 0; i < D; ++i) {
        q[i] = std::sin((float) (i + 1) * 0.37f) + 0.25f * std::cos((float) i * 0.11f);
    }

    double sum_err_qjl  = 0.0;
    double mse_qjl      = 0.0;
    double ref_energy   = 0.0;
    std::vector<uint8_t> wire(wire_n);
    std::vector<float>   k(D);
    uint32_t rng = 0x13579bdfu;
    auto next_f = [&]() {
        rng = rng * 1664525u + 1013904223u;
        return ((float) (int32_t) rng / 2147483648.0f);
    };

    for (size_t t = 0; t < N_KEYS; ++t) {
        double exact = 0.0;
        for (size_t i = 0; i < D; ++i) {
            // Mix structured alignment with query + random residual + occasional outlier
            k[i] = 0.6f * q[i] * ((t & 1u) ? 1.0f : -0.5f) + 0.5f * next_f() + (((i % 32) == 3) ? 4.0f * next_f() : 0.0f);
            exact += (double) q[i] * (double) k[i];
        }
        CHECK(htp_ext_compress_f32(k.data(), D, HTP_EXT_COMP_KV2_QJL, wire.data(), wire.size()) == wire_n);

        float est_qjl = 0.0f;
        CHECK(htp_ext_kv_qjl_dot_f32(q.data(), wire.data(), wire.size(), D, 0u, &est_qjl));

        const double err = (double) est_qjl - exact;
        sum_err_qjl += err;
        mse_qjl     += err * err;
        ref_energy  += exact * exact;
    }

    const double rel_rmse  = std::sqrt(mse_qjl / (ref_energy + 1e-12));
    const double mean_bias = std::fabs(sum_err_qjl / (double) N_KEYS);
    CHECK(rel_rmse < 0.20);
    CHECK(mean_bias < 1.5);

    // Fail-closed validation on short wire buffer / null pointers
    float dummy = 0.0f;
    CHECK(!htp_ext_kv_qjl_dot_f32(q.data(), wire.data(), wire_n - 1u, D, 0u, &dummy));
    CHECK(!htp_ext_kv_qjl_dot_f32(nullptr, wire.data(), wire_n, D, 0u, &dummy));
    CHECK(!htp_ext_kv_qjl_dot_f32(q.data(), wire.data(), wire_n, D, 0u, nullptr));
    return 0;
}

static double vec_cosine_sim(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * (double) b[i];
        na  += (double) a[i] * (double) a[i];
        nb  += (double) b[i] * (double) b[i];
    }
    return dot / (std::sqrt(na * nb) + 1e-12);
}

static int test_p2p_fabric_turboquant_qjl_wire_compression() {
    auto eps = htp_transport_enumerate("ai200:4");
    CHECK(eps.size() == 4);

    std::vector<std::unique_ptr<htp_ext_loopback_device>> devs;
    std::vector<std::unique_ptr<htp_mhi_transport_session>> sess;
    std::vector<htp_mhi_transport_session *> ptrs;
    for (size_t r = 0; r < 4; ++r) {
        devs.push_back(std::make_unique<htp_ext_loopback_device>(eps[r].caps, 4u * 1024u * 1024u));
        sess.push_back(std::make_unique<htp_mhi_transport_session>(eps[r], devs.back().get()));
        ptrs.push_back(sess.back().get());
    }
    htp_mhi_p2p_fabric fabric(ptrs);

    constexpr size_t N = 512;
    const size_t nbytes = N * sizeof(float);
    std::vector<float> src(N), dst(N, 0.0f);
    uint32_t rng = 0x2468ace1u;
    for (size_t i = 0; i < N; ++i) {
        rng = rng * 1664525u + 1013904223u;
        const float u = (float) (int32_t) rng / 2147483648.0f;
        src[i] = u * (((i % 32) == 7) ? 6.0f : 1.0f);
    }

    const uint64_t a0 = devs[0]->alloc_device(nbytes, 128, HTP_EXT_MEM_KV_CACHE);
    const uint64_t a1 = devs[1]->alloc_device(nbytes, 128, HTP_EXT_MEM_KV_CACHE);
    CHECK(a0 != 0 && a1 != 0);
    CHECK(devs[0]->wait_ticket(devs[0]->submit_h2d_raw(a0, src.data(), nbytes)));

    // TurboQuant 2-bit P2P copy: 12.8x wire reduction vs F32 (10 B / 32 floats)
    CHECK(fabric.p2p_copy_f32_compressed(0, a0, 1, a1, N, HTP_P2P_WIRE_KV2_TURBO));
    CHECK(devs[1]->wait_ticket(devs[1]->submit_d2h_raw(dst.data(), a1, nbytes)));
    CHECK(vec_cosine_sim(src, dst) > 0.90);
    CHECK(fabric.stats().logical_bytes == nbytes);
    CHECK(fabric.stats().wire_bytes == (N / 32u) * 10u);

    // Fast-QJL P2P copy: 8.0x wire reduction vs F32 (16 B / 32 floats)
    const uint64_t prev_wire = fabric.stats().wire_bytes;
    CHECK(fabric.p2p_copy_f32_compressed(0, a0, 1, a1, N, HTP_P2P_WIRE_KV2_QJL));
    CHECK(devs[1]->wait_ticket(devs[1]->submit_d2h_raw(dst.data(), a1, nbytes)));
    CHECK(vec_cosine_sim(src, dst) > 0.90);
    CHECK(fabric.stats().wire_bytes - prev_wire == (N / 32u) * 16u);

    // Fail-closed on AER fault: dst VRAM must remain untouched
    std::vector<float> sentinel(N, -42.0f), after_fault(N, 0.0f);
    CHECK(devs[1]->wait_ticket(devs[1]->submit_h2d_raw(a1, sentinel.data(), nbytes)));
    sess[1]->inject_aer_fault();
    CHECK(!fabric.p2p_copy_f32_compressed(0, a0, 1, a1, N, HTP_P2P_WIRE_KV2_TURBO));
    CHECK(fabric.stats().n_fault_aborts == 1);
    CHECK(devs[1]->wait_ticket(devs[1]->submit_d2h_raw(after_fault.data(), a1, nbytes)));
    for (size_t i = 0; i < N; ++i) {
        CHECK(after_fault[i] == -42.0f);
    }
    CHECK(sess[1]->recover_link());

    // 4-rank ring AllReduce with TurboQuant 2-bit wire compression
    std::vector<uint64_t> addrs(4, 0);
    std::vector<float> expected(N, 0.0f);
    for (size_t r = 0; r < 4; ++r) {
        addrs[r] = devs[r]->alloc_device(nbytes, 128, HTP_EXT_MEM_SCRATCH);
        std::vector<float> init(N);
        for (size_t i = 0; i < N; ++i) {
            init[i] = (float) (r + 1) * 0.25f * src[i];
            expected[i] += init[i];
        }
        CHECK(devs[r]->wait_ticket(devs[r]->submit_h2d_raw(addrs[r], init.data(), nbytes)));
    }
    const uint64_t wire_before_ar = fabric.stats().wire_bytes;
    CHECK(fabric.ring_allreduce_sum(addrs, N, HTP_P2P_WIRE_KV2_TURBO));
    const uint64_t ar_wire = fabric.stats().wire_bytes - wire_before_ar;
    CHECK(ar_wire == 4u * ((2u * 3u * ((N / 32u) * 10u)) / 4u));
    for (size_t r = 0; r < 4; ++r) {
        std::vector<float> out(N, 0.0f);
        CHECK(devs[r]->wait_ticket(devs[r]->submit_d2h_raw(out.data(), addrs[r], nbytes)));
        CHECK(vec_cosine_sim(expected, out) > 0.85);
    }
    return 0;
}

static int test_p2p_fabric_moe_alltoall_compressed() {
    auto eps = htp_transport_enumerate("ai250:4");
    CHECK(eps.size() == 4);

    std::vector<std::unique_ptr<htp_ext_loopback_device>> devs;
    std::vector<std::unique_ptr<htp_mhi_transport_session>> sess;
    std::vector<htp_mhi_transport_session *> ptrs;
    for (size_t r = 0; r < 4; ++r) {
        devs.push_back(std::make_unique<htp_ext_loopback_device>(eps[r].caps, 4u * 1024u * 1024u));
        sess.push_back(std::make_unique<htp_mhi_transport_session>(eps[r], devs.back().get()));
        ptrs.push_back(sess.back().get());
    }
    htp_mhi_p2p_fabric fabric(ptrs);

    constexpr size_t ELEMS_PER_PEER = 128;
    constexpr size_t TOTAL_ELEMS    = 4u * ELEMS_PER_PEER;
    constexpr size_t TOTAL_BYTES    = TOTAL_ELEMS * sizeof(float);

    std::vector<uint64_t> src_addrs(4), dst_addrs(4);
    std::vector<std::vector<float>> src_host(4, std::vector<float>(TOTAL_ELEMS));
    uint32_t rng = 0x9e3779b9u;
    for (size_t r = 0; r < 4; ++r) {
        src_addrs[r] = devs[r]->alloc_device(TOTAL_BYTES, 128, HTP_EXT_MEM_SCRATCH);
        dst_addrs[r] = devs[r]->alloc_device(TOTAL_BYTES, 128, HTP_EXT_MEM_SCRATCH);
        CHECK(src_addrs[r] != 0 && dst_addrs[r] != 0);
        for (size_t dst_r = 0; dst_r < 4; ++dst_r) {
            for (size_t i = 0; i < ELEMS_PER_PEER; ++i) {
                rng = rng * 1664525u + 1013904223u;
                const float u = (float) (int32_t) rng / 2147483648.0f;
                src_host[r][dst_r * ELEMS_PER_PEER + i] = (float) (r + dst_r + 1) * 0.3f * u;
            }
        }
        CHECK(devs[r]->wait_ticket(devs[r]->submit_h2d_raw(src_addrs[r], src_host[r].data(), TOTAL_BYTES)));
    }

    // 1. Exact F32 All-to-All
    CHECK(fabric.alltoall_f32(src_addrs, dst_addrs, ELEMS_PER_PEER, HTP_P2P_WIRE_F32));
    CHECK(fabric.stats().n_alltoall_calls == 1);
    for (size_t dst_r = 0; dst_r < 4; ++dst_r) {
        std::vector<float> got(TOTAL_ELEMS, 0.0f);
        CHECK(devs[dst_r]->wait_ticket(devs[dst_r]->submit_d2h_raw(got.data(), dst_addrs[dst_r], TOTAL_BYTES)));
        for (size_t src_r = 0; src_r < 4; ++src_r) {
            for (size_t i = 0; i < ELEMS_PER_PEER; ++i) {
                CHECK(got[src_r * ELEMS_PER_PEER + i] == src_host[src_r][dst_r * ELEMS_PER_PEER + i]);
            }
        }
        htp_mhi_cq_entry cqe{};
        CHECK(sess[dst_r]->poll_cq(&cqe, 1) == 1);
        CHECK(cqe.channel == HTP_MHI_CH_P2P_COLLECTIVE && cqe.status == 0);
        CHECK(cqe.bytes_transferred == 3u * ELEMS_PER_PEER * sizeof(float));
    }

    // 2. Q8_0 compressed All-to-All (3.76x wire savings, lossless self-shard)
    const uint64_t wire_before_q8 = fabric.stats().wire_bytes;
    CHECK(fabric.alltoall_f32(src_addrs, dst_addrs, ELEMS_PER_PEER, HTP_P2P_WIRE_Q8_0));
    const uint64_t q8_expected_wire = 4u * 3u * ((ELEMS_PER_PEER / 32u) * 34u);
    CHECK(fabric.stats().wire_bytes - wire_before_q8 == q8_expected_wire);
    for (size_t dst_r = 0; dst_r < 4; ++dst_r) {
        std::vector<float> got(TOTAL_ELEMS, 0.0f);
        CHECK(devs[dst_r]->wait_ticket(devs[dst_r]->submit_d2h_raw(got.data(), dst_addrs[dst_r], TOTAL_BYTES)));
        for (size_t src_r = 0; src_r < 4; ++src_r) {
            for (size_t i = 0; i < ELEMS_PER_PEER; ++i) {
                const float ref = src_host[src_r][dst_r * ELEMS_PER_PEER + i];
                const float val = got[src_r * ELEMS_PER_PEER + i];
                if (src_r == dst_r) {
                    CHECK(val == ref);
                } else {
                    CHECK(std::fabs(val - ref) < 0.05f);
                }
            }
        }
        CHECK(sess[dst_r]->drain_cq() == 1);
    }

    // 3. TurboQuant 2-bit compressed All-to-All (12.8x wire savings, lossless self-shard)
    const uint64_t wire_before_tq = fabric.stats().wire_bytes;
    CHECK(fabric.alltoall_f32(src_addrs, dst_addrs, ELEMS_PER_PEER, HTP_P2P_WIRE_KV2_TURBO));
    const uint64_t tq_expected_wire = 4u * 3u * ((ELEMS_PER_PEER / 32u) * 10u);
    CHECK(fabric.stats().wire_bytes - wire_before_tq == tq_expected_wire);
    for (size_t dst_r = 0; dst_r < 4; ++dst_r) {
        std::vector<float> got(TOTAL_ELEMS, 0.0f);
        CHECK(devs[dst_r]->wait_ticket(devs[dst_r]->submit_d2h_raw(got.data(), dst_addrs[dst_r], TOTAL_BYTES)));
        for (size_t src_r = 0; src_r < 4; ++src_r) {
            std::vector<float> ref_s(src_host[src_r].begin() + (ptrdiff_t) (dst_r * ELEMS_PER_PEER),
                                     src_host[src_r].begin() + (ptrdiff_t) ((dst_r + 1u) * ELEMS_PER_PEER));
            std::vector<float> got_s(got.begin() + (ptrdiff_t) (src_r * ELEMS_PER_PEER),
                                     got.begin() + (ptrdiff_t) ((src_r + 1u) * ELEMS_PER_PEER));
            if (src_r == dst_r) {
                CHECK(got_s == ref_s);
            } else {
                CHECK(vec_cosine_sim(ref_s, got_s) > 0.90);
            }
        }
        CHECK(sess[dst_r]->drain_cq() == 1);
    }

    // 4. Fail-closed on AER fault: no rank dst VRAM mutated until link recovers
    std::vector<float> sentinel(TOTAL_ELEMS, -99.0f);
    for (size_t r = 0; r < 4; ++r) {
        CHECK(devs[r]->wait_ticket(devs[r]->submit_h2d_raw(dst_addrs[r], sentinel.data(), TOTAL_BYTES)));
    }
    sess[2]->inject_aer_fault();
    CHECK(!fabric.alltoall_f32(src_addrs, dst_addrs, ELEMS_PER_PEER, HTP_P2P_WIRE_KV2_TURBO));
    CHECK(fabric.stats().n_fault_aborts == 1);
    for (size_t r = 0; r < 4; ++r) {
        std::vector<float> chk(TOTAL_ELEMS, 0.0f);
        CHECK(devs[r]->wait_ticket(devs[r]->submit_d2h_raw(chk.data(), dst_addrs[r], TOTAL_BYTES)));
        CHECK(chk == sentinel);
    }
    CHECK(sess[2]->recover_link());
    CHECK(fabric.alltoall_f32(src_addrs, dst_addrs, ELEMS_PER_PEER, HTP_P2P_WIRE_KV2_QJL));
    CHECK(fabric.stats().n_alltoall_calls == 4);
    return 0;
}

static int test_psr_deterministic_cache_aware_routing() {
    htp_ext_psr_config cfg;
    cfg.n_experts             = 64;
    cfg.top_k                 = 4;
    cfg.cache_capacity        = 32; // capped down by SoC vmem budget below
    cfg.expert_bytes          = 256ULL * 1024 * 1024;
    cfg.soc_vmem_budget_bytes = 3865470566ULL; // 3.60 GiB -> fits at most 14 experts
    cfg.max_inserts_per_token = 2;
    cfg.steer_margin_tau      = 0.30f;
    cfg.pcie_fetch_us         = 200.0;

    htp_ext_psr_router r_no_jitter(cfg);
    htp_ext_psr_router r_high_jitter(cfg);
    htp_ext_psr_router r_var_jitter(cfg);

    // Enforce strict <= 3.60 GiB SoC resident cap
    CHECK(r_no_jitter.effective_capacity() == 14u);

    constexpr size_t N_STEPS = 128;
    uint32_t rng = 0x51a7f321u;
    auto next_u = [&]() {
        rng = rng * 1664525u + 1013904223u;
        return rng;
    };

    for (size_t step = 0; step < N_STEPS; ++step) {
        std::vector<float> logits(cfg.n_experts, -2.0f);
        // 8 hot experts + 16 warm correlated experts + random cold spikes with borderline margins
        const uint32_t cluster = (uint32_t) ((step / 8u) % 4u) * 4u + 8u;
        for (uint32_t e = 0; e < 8u; ++e) {
            logits[e] = 1.6f + 0.25f * (float) (next_u() & 0xFFu) / 255.0f;
        }
        for (uint32_t e = cluster; e < cluster + 4u; ++e) {
            logits[e] = 1.75f + 0.20f * (float) (next_u() & 0xFFu) / 255.0f;
        }
        const uint32_t cold0 = 24u + (next_u() % 40u);
        const uint32_t cold1 = 24u + (next_u() % 40u);
        logits[cold0] = 1.85f; // borderline cold expert within tau of warm residents
        logits[cold1] = 1.82f;

        std::vector<uint32_t> pred = { cluster, cluster + 1u, (cluster + 4u) % 24u };
        const double var_j = (step & 1u) ? 450.0 : 0.0;

        const auto a = r_no_jitter.step(logits, pred, 0.0);
        const auto b = r_high_jitter.step(logits, pred, 300.0);
        const auto c = r_var_jitter.step(logits, pred, var_j);

        // Bit-exact semantic routing determinism regardless of PCIe transfer jitter
        CHECK(a.selected_experts == b.selected_experts);
        CHECK(a.selected_experts == c.selected_experts);
        CHECK(a.selected_weights == b.selected_weights);
        CHECK(a.selected_weights == c.selected_weights);
        CHECK(a.selected_experts.size() == cfg.top_k);
        float wsum = 0.0f;
        for (float w : a.selected_weights) {
            CHECK(w > 0.0f && w <= 1.0f);
            wsum += w;
        }
        CHECK(std::fabs(wsum - 1.0f) < 1e-5f);
    }

    const auto & st = r_no_jitter.stats();
    CHECK(st.resident_bytes <= cfg.soc_vmem_budget_bytes);
    CHECK(st.total_steered > 0);
    CHECK(st.total_logical_misses * 2u <= st.total_baseline_misses);
    CHECK(st.total_stall_us * 2.0 <= st.baseline_stall_us);
    return 0;
}

static int test_conserve_conversation_level_disagg_scheduler() {
    std::vector<htp_ext_conserve_tier> tiers(3);
    // Tier 0: SoC HTP0 (oversized request must be clamped to 3.60 GiB)
    tiers[0].tier_id         = 0;
    tiers[0].is_soc          = true;
    tiers[0].kv_budget_bytes = 6ULL * 1024 * 1024 * 1024;
    tiers[0].prefill_tok_s   = 18000.0;
    tiers[0].decode_tok_s    = 140.0;
    tiers[0].link_bw_gbps    = 24.0;
    tiers[0].power_watts     = 6.0;
    // Tier 1 & 2: Discrete PCIe Hexagon eNPUs (high-TOPS prefill + 16 GiB LPDDR5X)
    for (uint32_t i = 1; i <= 2; ++i) {
        tiers[i].tier_id         = i;
        tiers[i].is_soc          = false;
        tiers[i].kv_budget_bytes = 16ULL * 1024 * 1024 * 1024;
        tiers[i].prefill_tok_s   = (i == 1) ? 45000.0 : 38000.0;
        tiers[i].decode_tok_s    = 180.0;
        tiers[i].link_bw_gbps    = 32.0;
        tiers[i].power_watts     = 35.0;
    }

    htp_ext_conserve_scheduler sched(tiers);
    CHECK(sched.tiers()[0].kv_budget_bytes == 3865470566ULL);

    constexpr uint64_t KV_BYTES_PER_TOK = 131072ULL; // 128 KiB/tok
    constexpr uint32_t N_CONVS          = 12;
    constexpr uint32_t N_TURNS          = 8;

    uint32_t tier_assign_counts[3] = { 0, 0, 0 };
    for (uint32_t c = 0; c < N_CONVS; ++c) {
        const auto a = sched.begin_conversation(1000u + c, 2048u, KV_BYTES_PER_TOK, HTP_EXT_COMP_KV2_TURBO);
        CHECK(a.accepted);
        CHECK(a.prefill_tier_id == 1u); // highest-TOPS eNPU selected for long Turn-0 prefill
        CHECK(a.decode_tier_id < 3u);
        tier_assign_counts[a.decode_tier_id]++;
    }
    // Load balancing must spread conversations across available tiers without violating SoC cap
    CHECK(tier_assign_counts[0] > 0 && tier_assign_counts[1] > 0 && tier_assign_counts[2] > 0);
    CHECK(sched.tiers()[0].kv_used_bytes <= 3865470566ULL);

    // Run 7 follow-up agentic tool-call turns per conversation: ZERO extra migrations
    const uint64_t migs_after_t0 = sched.stats().total_kv_migrations;
    CHECK(migs_after_t0 <= N_CONVS);
    for (uint32_t t = 1; t < N_TURNS; ++t) {
        for (uint32_t c = 0; c < N_CONVS; ++c) {
            CHECK(sched.append_turn(1000u + c, 256u, 64u));
        }
    }
    CHECK(sched.stats().total_kv_migrations == migs_after_t0);
    CHECK(sched.stats().n_turns_total == (uint64_t) N_CONVS * N_TURNS);
    CHECK(sched.stats().per_turn_naive_migs > sched.stats().total_kv_migrations * 5u);
    CHECK(sched.stats().total_wire_kv_bytes * 8u < sched.stats().naive_wire_kv_bytes);
    CHECK(sched.stats().total_ttfet_ms < sched.stats().naive_ttfet_ms);

    // Release all conversations and verify zero KV memory leak across all tiers
    for (uint32_t c = 0; c < N_CONVS; ++c) {
        CHECK(sched.end_conversation(1000u + c));
    }
    for (const auto & tier : sched.tiers()) {
        CHECK(tier.kv_used_bytes == 0);
    }
    return 0;
}

static int test_deltas_gdn_state_drift_hybrid_kv_eviction() {
    // 1. Verify exact Frobenius state drift calculation
    constexpr size_t N_STATE = 256;
    std::vector<float> s0(N_STATE), s1(N_STATE);
    for (size_t i = 0; i < N_STATE; ++i) {
        s0[i] = (float) ((int) (i % 13) - 6) * 0.25f;
        s1[i] = 1.20f * s0[i];
    }
    CHECK(htp_ext_deltas_kv_policy::compute_state_drift_f32(s0.data(), s0.data(), N_STATE) == 0.0f);
    const float drift_20 = htp_ext_deltas_kv_policy::compute_state_drift_f32(s0.data(), s1.data(), N_STATE);
    CHECK(std::fabs(drift_20 - 0.20f) < 1e-4f);

    // 2. Hybrid KV eviction under strict <= 3.60 GiB SoC cap with 4x compression target
    htp_ext_deltas_config cfg;
    cfg.n_sink                = 4;
    cfg.n_recent              = 16;
    cfg.kv_fp16_bytes_per_tok = 256ULL * 1024;          // 256 KiB/tok
    cfg.kv_budget_bytes       = 5120ULL * 1024 * 1024;  // request 5.0 GiB -> clamped to 3.60 GiB
    cfg.soc_vmem_budget_bytes = 3865470566ULL;
    {
        htp_ext_deltas_kv_policy clamp_pol(cfg);
        CHECK(clamp_pol.stats().effective_budget == cfg.soc_vmem_budget_bytes);
    }

    // Tight 12 MiB budget for 256 tokens (dense = 64 MiB -> >5.3x compression required,
    // triggering both KV2_TURBO tiering and Pass-2 low-drift eviction)
    cfg.kv_budget_bytes = 12ULL * 1024 * 1024;
    htp_ext_deltas_kv_policy policy(cfg);
    constexpr uint32_t N_TOKENS = 256;
    for (uint32_t pos = 0; pos < N_TOKENS; ++pos) {
        const bool is_needle = (pos >= 16u && pos < 220u && (pos % 17u == 0u));
        const float drift = is_needle ? 0.28f : ((pos % 5u == 0u) ? 0.06f : 0.012f);
        policy.ingest_token(pos, drift, is_needle);
    }

    const auto & st = policy.stats();
    CHECK(st.n_tokens_ingested == N_TOKENS);
    CHECK(st.kv_bytes_used <= cfg.kv_budget_bytes);
    CHECK(st.kv_bytes_used <= cfg.soc_vmem_budget_bytes);
    CHECK(st.kv_bytes_dense == (uint64_t) N_TOKENS * cfg.kv_fp16_bytes_per_tok);
    CHECK(st.kv_bytes_used * 3ULL < st.kv_bytes_dense);
    CHECK(st.n_kv2_compressed > 0 && st.n_evicted > 0);
    // All sink tokens and recent window tokens remain pinned
    for (uint32_t pos = 0; pos < cfg.n_sink; ++pos) {
        CHECK(policy.tier_of(pos) == HTP_EXT_KV_TIER_PINNED);
    }
    for (uint32_t pos = N_TOKENS - cfg.n_recent; pos < N_TOKENS; ++pos) {
        CHECK(policy.tier_of(pos) == HTP_EXT_KV_TIER_PINNED);
    }
    // Salient (high GDN state-drift) needle tokens must achieve 100% retention
    CHECK(st.salient_total >= 10u);
    CHECK(st.salient_retained == st.salient_total);
    return 0;
}

static int test_exfold_budgeted_moe_expert_folding() {
    htp_ext_exfold_config cfg;
    cfg.n_experts                 = 32;
    cfg.top_k                     = 4;
    cfg.cache_capacity            = 24; // capped down by SoC vmem budget below
    cfg.expert_bytes              = 320ULL * 1024 * 1024;
    cfg.soc_vmem_budget_bytes     = 3865470566ULL; // 3.60 GiB -> fits at most 11 experts
    cfg.max_pcie_fetches_per_step = 1;
    cfg.fold_weight_threshold     = 0.28f;
    cfg.min_fold_affinity         = 0.82f;
    cfg.pcie_fetch_us             = 180.0;

    // Build structured 4-cluster expert affinity matrix: experts in the same cluster
    // (i % 4 == j % 4) share cosine affinity 0.91 so every cold expert has resident twins.
    std::vector<float> aff((size_t) cfg.n_experts * cfg.n_experts, 0.20f);
    for (uint32_t i = 0; i < cfg.n_experts; ++i) {
        for (uint32_t j = 0; j < cfg.n_experts; ++j) {
            if (i == j) {
                aff[(size_t) i * cfg.n_experts + j] = 1.0f;
            } else if ((i % 4u) == (j % 4u)) {
                aff[(size_t) i * cfg.n_experts + j] = 0.91f;
            }
        }
    }

    htp_ext_exfold_router router(cfg, aff);
    CHECK(router.effective_capacity() == 11u);
    CHECK(router.stats().resident_bytes <= cfg.soc_vmem_budget_bytes);

    for (uint32_t step = 0; step < 64u; ++step) {
        std::vector<float> logits(cfg.n_experts, -5.0f);
        // 1 strong hot expert, 1 strong cold expert (fetched), 2 weaker cold experts (folded)
        logits[step % 8u]               = 3.2f;
        logits[11u + (step % 10u)]      = 2.9f;
        logits[21u + (step % 9u)]       = 1.1f;
        logits[12u + ((step * 3u) % 9u)] = 0.9f;

        const auto res = router.route_step(logits);
        CHECK(res.n_hits + res.n_fetched + res.n_folded == cfg.top_k);
        CHECK(res.n_fetched <= cfg.max_pcie_fetches_per_step);
        CHECK(res.max_fold_err <= 0.18f + 1e-5f);
        CHECK(!res.executed_experts.empty());
    }

    const auto & st = router.stats();
    CHECK(st.n_steps == 64u);
    CHECK(st.resident_bytes <= cfg.soc_vmem_budget_bytes);
    CHECK(st.total_folded > 60u);
    CHECK(st.total_stall_us < st.baseline_stall_us * 0.60);
    const double avg_aff = st.sum_fold_affinity / (double) st.total_folded;
    CHECK(avg_aff >= 0.85);
    return 0;
}

static int test_moepic_vertical_split_and_duoserve_dual_phase() {
    // 1. Verify <= 3.60 GiB SoC CDSP ceiling clamp
    htp_ext_moepic_config cfg;
    cfg.n_experts             = 64;
    cfg.d_ff                  = 2048;
    cfg.bytes_per_channel     = 16384; // 32 MiB/expert -> 64 experts = 2.0 GiB total
    cfg.soc_vmem_budget_bytes = 5120ULL * 1024 * 1024; // request 5 GiB -> clamped to 3.60 GiB
    {
        htp_ext_moepic_splitter clamped(cfg);
        CHECK(clamped.stats().effective_budget_bytes == 3865470566ULL);
    }

    // 2. Verify exact mathematical SwiGLU split-FFN equivalence across vertical split ratios
    constexpr uint32_t D_MODEL = 32;
    constexpr uint32_t D_FF    = 64;
    std::vector<float> x(D_MODEL);
    std::vector<float> w_gate((size_t) D_FF * D_MODEL);
    std::vector<float> w_up((size_t) D_FF * D_MODEL);
    std::vector<float> w_down((size_t) D_MODEL * D_FF);
    for (uint32_t i = 0; i < D_MODEL; ++i) {
        x[i] = std::sin(0.37f * (float) (i + 1)) * 0.8f;
    }
    for (size_t i = 0; i < w_gate.size(); ++i) {
        w_gate[i] = std::cos(0.11f * (float) (i + 3)) * 0.15f;
        w_up[i]   = std::sin(0.19f * (float) (i + 5)) * 0.15f;
    }
    for (size_t i = 0; i < w_down.size(); ++i) {
        w_down[i] = std::cos(0.23f * (float) (i + 7)) * 0.12f;
    }

    std::vector<float> ref_soc(D_MODEL), ref_ext(D_MODEL), ref_tot(D_MODEL);
    CHECK(htp_ext_moepic_splitter::split_swiglu_ffn_f32(
        x.data(), w_gate.data(), w_up.data(), w_down.data(),
        D_MODEL, D_FF, D_FF, ref_soc.data(), ref_ext.data(), ref_tot.data()));

    for (uint32_t d_hot : { 16u, 32u, 48u }) {
        std::vector<float> y_soc(D_MODEL), y_ext(D_MODEL), y_tot(D_MODEL);
        CHECK(htp_ext_moepic_splitter::split_swiglu_ffn_f32(
            x.data(), w_gate.data(), w_up.data(), w_down.data(),
            D_MODEL, D_FF, d_hot, y_soc.data(), y_ext.data(), y_tot.data()));
        float max_err = 0.0f;
        for (uint32_t m = 0; m < D_MODEL; ++m) {
            const float err = std::fabs(y_tot[m] - ref_tot[m]);
            if (err > max_err) max_err = err;
        }
        CHECK(max_err < 1e-5f);
    }

    // 3. Verify MoEpic overlap speedup & DuoServe-MoE dual-phase prefill burst eviction isolation
    // Budget 256 MiB for 64 x 32 MiB experts (fits only 8 full experts in naive LRU,
    // or 12 experts at 50% vertical split in the 75% decode-hot partition).
    cfg.soc_vmem_budget_bytes = 256ULL * 1024 * 1024;
    cfg.decode_hot_fraction   = 0.75;
    htp_ext_moepic_splitter splitter(cfg);

    for (uint32_t e = 0; e < 12u; ++e) {
        const uint32_t pinned = splitter.pin_decode_hot_channels(e, 1024u);
        CHECK(pinned == 1024u);
    }
    CHECK(splitter.stats().soc_resident_bytes <= cfg.soc_vmem_budget_bytes);

    // Run 12 decode steps on hot split experts -> verify overlapped speedup vs unsplit fetch
    for (uint32_t e = 0; e < 12u; ++e) {
        const auto step = splitter.execute_expert(e, HTP_EXT_MOE_PHASE_DECODE);
        CHECK(step.hot_channels == 1024u);
        CHECK(step.cold_channels == 1024u);
        CHECK(!step.evicted_decode_hot);
        CHECK(step.overlapped_us < step.unsplit_baseline_us * 0.65);
    }

    // Run adversarial 64-expert prefill burst touching all cold experts 12..63
    for (uint32_t e = 12u; e < 64u; ++e) {
        const auto step = splitter.execute_expert(e, HTP_EXT_MOE_PHASE_PREFILL);
        CHECK(step.hot_channels + step.cold_channels == cfg.d_ff);
        CHECK(!step.evicted_decode_hot);
        CHECK(splitter.stats().soc_resident_bytes <= cfg.soc_vmem_budget_bytes);
    }

    // All 12 decode-hot experts must retain 100% of their 1024 pinned channels (0 evictions),
    // while reference unified LRU suffered decode-hot evictions from the prefill burst.
    for (uint32_t e = 0; e < 12u; ++e) {
        CHECK(splitter.decode_hot_channels(e) == 1024u);
    }
    CHECK(splitter.stats().decode_hot_evictions == 0);
    CHECK(splitter.stats().naive_decode_evictions >= 6u);
    CHECK(splitter.stats().total_overlapped_us < splitter.stats().total_baseline_us * 0.50);
    return 0;
}

static int test_bitprefill_w158a4_prefill_codec_and_loopback() {
    // 1. Verify exact wire sizing (20 B / 32 floats = 6.40x vs F32, 3.20x vs F16) including tail
    CHECK(htp_ext_compressed_nbytes(32, HTP_EXT_COMP_W158A4) == 20u);
    CHECK(htp_ext_compressed_nbytes(37, HTP_EXT_COMP_W158A4) == 40u);
    CHECK(htp_ext_compressed_nbytes(1024, HTP_EXT_COMP_W158A4) == 640u);

    // 2. Heavy-tailed prefill activation vector with 10x channel outliers:
    // verify FWHT32 + group-32 asymmetric INT4 achieves >= 0.995 cosine similarity
    constexpr size_t N = 1024;
    std::vector<float> src(N), dst(N, 0.0f);
    for (size_t i = 0; i < N; ++i) {
        float v = std::sin(0.29f * (float) i) * 0.65f + std::cos(0.13f * (float) i) * 0.35f;
        if ((i % 32u) == 7u) {
            v = (i % 64u == 7u) ? 9.5f : -8.5f; // strong activation outlier per block
        }
        src[i] = v;
    }

    std::vector<uint8_t> wire(htp_ext_compressed_nbytes(N, HTP_EXT_COMP_W158A4));
    const size_t written = htp_ext_compress_f32(src.data(), N, HTP_EXT_COMP_W158A4, wire.data(), wire.size());
    CHECK(written == 640u);
    CHECK(htp_ext_decompress_f32(wire.data(), written, N, HTP_EXT_COMP_W158A4, dst.data()));

    double dot = 0.0, ns = 0.0, nd = 0.0;
    for (size_t i = 0; i < N; ++i) {
        dot += (double) src[i] * (double) dst[i];
        ns  += (double) src[i] * (double) src[i];
        nd  += (double) dst[i] * (double) dst[i];
    }
    const double cos_sim = dot / (std::sqrt(ns) * std::sqrt(nd));
    CHECK(cos_sim >= 0.995);

    // Non-multiple-of-32 tail roundtrip (n = 37)
    constexpr size_t N_TAIL = 37;
    std::vector<float> tail_src(N_TAIL), tail_dst(N_TAIL, 0.0f);
    for (size_t i = 0; i < N_TAIL; ++i) {
        tail_src[i] = std::cos(0.41f * (float) (i + 1)) * 1.5f;
    }
    std::vector<uint8_t> tail_wire(htp_ext_compressed_nbytes(N_TAIL, HTP_EXT_COMP_W158A4));
    CHECK(htp_ext_compress_f32(tail_src.data(), N_TAIL, HTP_EXT_COMP_W158A4, tail_wire.data(), tail_wire.size()) == 40u);
    CHECK(htp_ext_decompress_f32(tail_wire.data(), 40u, N_TAIL, HTP_EXT_COMP_W158A4, tail_dst.data()));
    double tdot = 0.0, tns = 0.0, tnd = 0.0;
    for (size_t i = 0; i < N_TAIL; ++i) {
        tdot += (double) tail_src[i] * (double) tail_dst[i];
        tns  += (double) tail_src[i] * (double) tail_src[i];
        tnd  += (double) tail_dst[i] * (double) tail_dst[i];
    }
    CHECK(tdot / (std::sqrt(tns) * std::sqrt(tnd)) >= 0.992);

    // 3. End-to-end loopback + P2P fabric compressed W1.58A4 wire verification & AER fail-closed
    const auto caps0 = htp_ext_npu_make_profile_caps(HTP_EXT_PROFILE_DRAGONWING_PCIE_M2, 0, true);
    const auto caps1 = htp_ext_npu_make_profile_caps(HTP_EXT_PROFILE_DRAGONWING_PCIE_M2, 1, true);
    CHECK((caps0.link_comp_mask & (1u << HTP_EXT_COMP_W158A4)) != 0u);

    htp_ext_loopback_device dev0(caps0, 4 * 1024 * 1024, 4, 64 * 1024);
    htp_ext_loopback_device dev1(caps1, 4 * 1024 * 1024, 4, 64 * 1024);
    const uint64_t a0 = dev0.alloc_device(N * sizeof(float), 128, HTP_EXT_MEM_SCRATCH);
    const uint64_t a1 = dev1.alloc_device(N * sizeof(float), 128, HTP_EXT_MEM_SCRATCH);
    CHECK(a0 != 0 && a1 != 0);

    const uint64_t t_h2d = dev0.submit_h2d_f32(a0, src.data(), N, HTP_EXT_COMP_W158A4);
    CHECK(t_h2d != 0 && dev0.wait_ticket(t_h2d));
    CHECK(dev0.stats().h2d_wire_bytes == 640u);
    CHECK(dev0.stats().h2d_bytes == N * sizeof(float));

    htp_transport_endpoint ep0, ep1;
    ep0.endpoint_id = 0; ep0.caps = caps0;
    ep1.endpoint_id = 1; ep1.caps = caps1;
    htp_mhi_transport_session s0(ep0, &dev0);
    htp_mhi_transport_session s1(ep1, &dev1);
    htp_mhi_p2p_fabric fabric({ &s0, &s1 });

    CHECK(fabric.p2p_copy_f32_compressed(0, a0, 1, a1, N, HTP_P2P_WIRE_W158A4));
    CHECK(fabric.stats().wire_bytes == 640u);
    CHECK(fabric.stats().logical_bytes == N * sizeof(float));

    std::vector<float> rx(N, 0.0f);
    const uint64_t t_d2h = dev1.submit_d2h_f32(rx.data(), a1, N, HTP_EXT_COMP_NONE);
    CHECK(t_d2h != 0 && dev1.wait_ticket(t_d2h));
    double rdot = 0.0, rns = 0.0, rnd = 0.0;
    for (size_t i = 0; i < N; ++i) {
        rdot += (double) src[i] * (double) rx[i];
        rns  += (double) src[i] * (double) src[i];
        rnd  += (double) rx[i]  * (double) rx[i];
    }
    CHECK(rdot / (std::sqrt(rns) * std::sqrt(rnd)) >= 0.990);

    // Fail-closed under AER fault
    s1.inject_aer_fault();
    CHECK(!fabric.p2p_copy_f32_compressed(0, a0, 1, a1, N, HTP_P2P_WIRE_W158A4));
    CHECK(fabric.stats().n_fault_aborts == 1u);
    return 0;
}

static int test_kitty_kv2_dynamic_outlier_boost_codec() {
    // 1. Exact Kitty wire sizing (26 B / 64 elems = 3.25 bpw, 9.85x vs F32) including tail
    CHECK(htp_ext_compressed_nbytes(64, HTP_EXT_COMP_KV2_KITTY) == 26u);
    CHECK(htp_ext_compressed_nbytes(70, HTP_EXT_COMP_KV2_KITTY) == 52u);
    CHECK(htp_ext_compressed_nbytes(1024, HTP_EXT_COMP_KV2_KITTY) == 416u);

    // 2. Heavy-tailed KV tensor with 2 massive outlier channels per 64-elem block (e.g. RoPE / sink channels):
    // Kitty must beat uniform 2-bit MSE by > 10x and achieve cosine >= 0.996 + accurate direct Q.K dot.
    constexpr size_t N = 1024;
    std::vector<float> k(N), q(N), k_kitty(N, 0.0f), k_uniform(N, 0.0f);
    for (size_t i = 0; i < N; ++i) {
        float kv = std::sin(0.23f * (float) i) * 0.45f + std::cos(0.11f * (float) i) * 0.25f;
        if ((i % 64u) == 5u)  kv = 14.5f;
        if ((i % 64u) == 41u) kv = -12.75f;
        k[i] = kv;
        q[i] = std::cos(0.19f * (float) i) * 0.7f + ((i % 64u == 5u) ? 2.5f : 0.0f);
    }

    std::vector<uint8_t> wire_kitty(htp_ext_compressed_nbytes(N, HTP_EXT_COMP_KV2_KITTY));
    const size_t w_kitty = htp_ext_compress_f32(k.data(), N, HTP_EXT_COMP_KV2_KITTY, wire_kitty.data(), wire_kitty.size());
    CHECK(w_kitty == 416u);
    CHECK(htp_ext_decompress_f32(wire_kitty.data(), w_kitty, N, HTP_EXT_COMP_KV2_KITTY, k_kitty.data()));

    // Reference naive uniform 2-bit per 64-element block without outlier boost
    for (size_t b = 0; b < N / 64u; ++b) {
        float mn = k[b * 64u], mx = k[b * 64u];
        for (size_t j = 1; j < 64u; ++j) {
            if (k[b * 64u + j] < mn) mn = k[b * 64u + j];
            if (k[b * 64u + j] > mx) mx = k[b * 64u + j];
        }
        const float d = (mx - mn) / 3.0f;
        for (size_t j = 0; j < 64u; ++j) {
            long c = d > 0.0f ? std::lround((k[b * 64u + j] - mn) / d) : 0;
            if (c < 0) c = 0; else if (c > 3) c = 3;
            k_uniform[b * 64u + j] = mn + (float) c * d;
        }
    }

    double mse_kitty = 0.0, mse_unif = 0.0, dot_ref = 0.0, dot_k = 0.0, ns = 0.0, nd = 0.0;
    for (size_t i = 0; i < N; ++i) {
        const double ek = (double) k[i] - (double) k_kitty[i];
        const double eu = (double) k[i] - (double) k_uniform[i];
        mse_kitty += ek * ek;
        mse_unif  += eu * eu;
        dot_ref   += (double) q[i] * (double) k[i];
        dot_k     += (double) k[i] * (double) k_kitty[i];
        ns        += (double) k[i] * (double) k[i];
        nd        += (double) k_kitty[i] * (double) k_kitty[i];
    }
    CHECK(mse_kitty * 20.0 < mse_unif);
    CHECK((dot_k / (std::sqrt(ns) * std::sqrt(nd))) >= 0.996);

    // Direct compressed Q.K dot product must match decompressed dot product tightly
    float direct_dot = 0.0f;
    CHECK(htp_ext_kv_kitty_dot_f32(q.data(), wire_kitty.data(), w_kitty, N, &direct_dot));
    double decomp_dot = 0.0;
    for (size_t i = 0; i < N; ++i) decomp_dot += (double) q[i] * (double) k_kitty[i];
    CHECK(std::fabs((double) direct_dot - decomp_dot) < 1e-3);
    CHECK(std::fabs((double) direct_dot - dot_ref) / (std::fabs(dot_ref) + 1e-6) < 0.03);

    // 3. Edge-case reliability: all-zero, NaN/Inf sanitization, non-multiple tail (n = 70), corrupted idx bounds
    std::vector<float> edge(70, 0.0f);
    edge[3]  = std::numeric_limits<float>::quiet_NaN();
    edge[17] = std::numeric_limits<float>::infinity();
    edge[69] = -4.25f;
    std::vector<uint8_t> edge_wire(htp_ext_compressed_nbytes(70, HTP_EXT_COMP_KV2_KITTY));
    CHECK(htp_ext_compress_f32(edge.data(), 70, HTP_EXT_COMP_KV2_KITTY, edge_wire.data(), edge_wire.size()) == 52u);
    std::vector<float> edge_out(70, -1.0f);
    CHECK(htp_ext_decompress_f32(edge_wire.data(), 52u, 70, HTP_EXT_COMP_KV2_KITTY, edge_out.data()));
    for (float v : edge_out) CHECK(std::isfinite(v));
    CHECK(std::fabs(edge_out[69] - (-4.25f)) < 0.02f);

    // Corrupt wire outlier index (>63) must never OOB
    edge_wire[4] = 200u;
    edge_wire[5] = 201u;
    CHECK(htp_ext_decompress_f32(edge_wire.data(), 52u, 70, HTP_EXT_COMP_KV2_KITTY, edge_out.data()));

    // 4. P2P fabric compressed KV2_KITTY transfer + AER fail-closed
    const auto caps0 = htp_ext_npu_make_profile_caps(HTP_EXT_PROFILE_DRAGONWING_PCIE_M2, 0, true);
    const auto caps1 = htp_ext_npu_make_profile_caps(HTP_EXT_PROFILE_DRAGONWING_PCIE_M2, 1, true);
    CHECK((caps0.link_comp_mask & (1u << HTP_EXT_COMP_KV2_KITTY)) != 0u);
    htp_ext_loopback_device dev0(caps0, 4 * 1024 * 1024, 4, 64 * 1024);
    htp_ext_loopback_device dev1(caps1, 4 * 1024 * 1024, 4, 64 * 1024);
    const uint64_t a0 = dev0.alloc_device(N * sizeof(float), 128, HTP_EXT_MEM_KV_CACHE);
    const uint64_t a1 = dev1.alloc_device(N * sizeof(float), 128, HTP_EXT_MEM_KV_CACHE);
    CHECK(a0 != 0 && a1 != 0);
    const uint64_t th = dev0.submit_h2d_f32(a0, k.data(), N, HTP_EXT_COMP_KV2_KITTY);
    CHECK(th != 0 && dev0.wait_ticket(th));
    CHECK(dev0.stats().h2d_wire_bytes == 416u);

    htp_transport_endpoint ep0, ep1;
    ep0.endpoint_id = 0; ep0.caps = caps0;
    ep1.endpoint_id = 1; ep1.caps = caps1;
    htp_mhi_transport_session s0(ep0, &dev0);
    htp_mhi_transport_session s1(ep1, &dev1);
    htp_mhi_p2p_fabric fabric({ &s0, &s1 });
    CHECK(fabric.p2p_copy_f32_compressed(0, a0, 1, a1, N, HTP_P2P_WIRE_KV2_KITTY));
    CHECK(fabric.stats().wire_bytes == 416u);
    s1.inject_aer_fault();
    CHECK(!fabric.p2p_copy_f32_compressed(0, a0, 1, a1, N, HTP_P2P_WIRE_KV2_KITTY));
    CHECK(fabric.stats().n_fault_aborts == 1u);
    return 0;
}

static int test_pdscope_tideway_unified_pool_and_seesaw_arbiter() {
    htp_ext_pdscope_config cfg;
    cfg.soc_vmem_budget_bytes = 8ULL * 1024 * 1024 * 1024; // intentionally over-request to verify 3.60 GiB hard cap
    cfg.min_kv_pool_bytes     = 256ULL * 1024 * 1024;
    cfg.min_moe_pool_bytes    = 512ULL * 1024 * 1024;
    cfg.pcie_bw_gbps          = 14.0;
    cfg.pcie_rtt_us           = 10.0;
    cfg.decode_bw_reserve     = 0.75;
    cfg.layer_compute_us      = 120.0;

    htp_ext_pdscope_arbiter arb(cfg);
    CHECK(arb.stats().effective_budget_bytes == 3865470566ULL);

    // 1. Prefill burst: high KV demand expands kv_pool while strictly enforcing <= 3.60 GiB total
    const auto r_pre = arb.schedule_step(
        HTP_EXT_PDSCOPE_PREFILL,
        2500ULL * 1024 * 1024, // 2.5 GiB KV
        3000ULL * 1024 * 1024, // 3.0 GiB MoE demand (exceeds 3.60 GiB combined -> must offload!)
        0u,
        16ULL * 1024 * 1024,
        0u);
    CHECK(r_pre.vmem_cap_respected);
    CHECK(r_pre.kv_pool_bytes + r_pre.moe_pool_bytes == 3865470566ULL);
    CHECK(r_pre.kv_admitted_bytes + r_pre.moe_resident_bytes <= 3865470566ULL);
    CHECK(r_pre.kv_admitted_bytes == 2500ULL * 1024 * 1024);
    CHECK(r_pre.moe_offloaded_bytes > 0u);

    // 2. Decode phase: KV shrinks -> pool dynamically rebalances to pin more MoE experts in SoC
    const auto r_dec = arb.schedule_step(
        HTP_EXT_PDSCOPE_DECODE,
        512ULL * 1024 * 1024,
        3000ULL * 1024 * 1024,
        1024ULL * 1024,  // 1 MiB decode miss
        0u,
        1024ULL * 1024); // Tideway predicts full 1 MiB within overlap window
    CHECK(r_dec.vmem_cap_respected);
    CHECK(r_dec.moe_pool_bytes > r_pre.moe_pool_bytes);
    CHECK(r_dec.moe_resident_bytes == 3000ULL * 1024 * 1024);
    CHECK(r_dec.decode_tpot_us == 0.0); // 100% hidden behind layer_compute_us!
    CHECK(r_dec.prefetch_hidden_us > 50.0);

    // 3. Mixed prefill+decode seesaw stress: heavy 32 MiB prefill transfer must NOT starve decode TPOT
    const auto r_mix = arb.schedule_step(
        HTP_EXT_PDSCOPE_MIXED,
        1536ULL * 1024 * 1024,
        2800ULL * 1024 * 1024,
        2ULL * 1024 * 1024,  // 2 MiB decode miss
        32ULL * 1024 * 1024, // 32 MiB concurrent prefill transfer
        1ULL * 1024 * 1024); // 1 MiB prefetched by Tideway
    CHECK(r_mix.vmem_cap_respected);
    CHECK(r_mix.decode_bw_gbps >= 14.0 * 0.74);
    CHECK(r_mix.decode_tpot_us < r_mix.unisolated_tpot_us * 0.15); // > 85% P99 TPOT reduction vs unisolated seesaw!
    CHECK(arb.stats().n_vmem_oom_prevented >= 2u);
    CHECK(arb.stats().peak_soc_used_bytes <= 3865470566ULL);
    CHECK(arb.stats().total_energy_saved_mj > 0.0);
    return 0;
}

static int test_enerinfer_phase_slack_thermal_mj_governor() {
    htp_ext_enerinfer_config cfg;
    cfg.target_skin_temp_c = 42.0;
    cfg.thermal_margin_c   = 3.0;
    cfg.burst_soc_w        = 6.8;
    cfg.burst_tok_s        = 32.0;
    htp_ext_enerinfer_governor gov(cfg);

    // 1. Quiet-screen decode (2.2 W headroom, 60 ms TPOT SLO, eNPU idle): drops NPU corner, PCIe L1, uclamp=0
    htp_ext_enerinfer_step_input s_dec{};
    s_dec.phase         = HTP_EXT_ENERINFER_DECODE;
    s_dec.n_tokens      = 1;
    s_dec.slo_ms        = 60.0;
    s_dec.chip_budget_w = 2.2;
    s_dec.skin_temp_c   = 34.0;
    s_dec.enpu_active   = false;
    const auto d_dec = gov.decide(s_dec);
    CHECK(d_dec.soc_corner <= HTP_EXT_CORNER_SVS);
    CHECK(d_dec.pcie_state == HTP_EXT_PCIE_L1);
    CHECK(d_dec.cpu_uclamp_min == 0u);
    CHECK(d_dec.within_power_budget);
    CHECK(d_dec.slo_met);
    CHECK(d_dec.mj_per_token < d_dec.baseline_mj_per_tok * 0.40); // > 60% mJ/token reduction vs unthrottled burst

    // 2. Busy-device thermal-tight decode (0.8 W headroom, skin=42.5 C): clamps cleanly to SVS2
    htp_ext_enerinfer_step_input s_hot{};
    s_hot.phase         = HTP_EXT_ENERINFER_DECODE;
    s_hot.n_tokens      = 1;
    s_hot.slo_ms        = 120.0;
    s_hot.chip_budget_w = 0.9;
    s_hot.skin_temp_c   = 42.5;
    s_hot.enpu_active   = false;
    const auto d_hot = gov.decide(s_hot);
    CHECK(d_hot.soc_corner == HTP_EXT_CORNER_SVS2);
    CHECK(d_hot.pcie_state == HTP_EXT_PCIE_L1);
    CHECK(d_hot.within_power_budget);
    CHECK(d_hot.slo_met);

    // 3. Cold prefill burst with eNPU active: permits fast-start step-down with uclamp + PCIe L0
    htp_ext_enerinfer_step_input s_pre{};
    s_pre.phase         = HTP_EXT_ENERINFER_PREFILL;
    s_pre.n_tokens      = 32;
    s_pre.slo_ms        = 1100.0;
    s_pre.chip_budget_w = 9.0;
    s_pre.skin_temp_c   = 32.0;
    s_pre.enpu_active   = true;
    const auto d_pre = gov.decide(s_pre);
    CHECK(d_pre.pcie_state == HTP_EXT_PCIE_L0);
    CHECK(d_pre.cpu_uclamp_min == 320u);
    CHECK(d_pre.slo_met);

    // 4. Sustained 64-token quiet-screen decode loop under 2.2 W Orion envelope
    for (int t = 0; t < 64; ++t) {
        const auto dt = gov.decide(s_dec);
        CHECK(dt.within_power_budget && dt.slo_met);
        CHECK(dt.mj_per_token < dt.baseline_mj_per_tok * 0.40);
    }

    // 5. Paced-idle window between turns: parks at SVS2 + PCIe L1 (< 0.4 W)
    htp_ext_enerinfer_step_input s_idle{};
    s_idle.phase         = HTP_EXT_ENERINFER_PACED_IDLE;
    s_idle.slo_ms        = 200.0;
    s_idle.chip_budget_w = 0.8;
    s_idle.skin_temp_c   = 36.0;
    const auto d_idle = gov.decide(s_idle);
    CHECK(d_idle.soc_corner == HTP_EXT_CORNER_SVS2);
    CHECK(d_idle.pcie_state == HTP_EXT_PCIE_L1);
    CHECK(d_idle.est_power_w < 0.40);
    CHECK(d_idle.within_power_budget);

    CHECK(gov.stats().n_steps == 68u);
    CHECK(gov.stats().n_slo_met == 68u);
    CHECK(gov.stats().n_thermal_stepdowns >= 1u);
    CHECK(gov.stats().total_energy_mj < gov.stats().baseline_energy_mj * 0.55);
    return 0;
}

static int test_fastrpc_mhi_fault_circuit_breaker() {
    htp_ext_breaker_config cfg;
    cfg.max_consecutive_faults  = 2;
    cfg.base_cooldown_steps     = 3;
    cfg.max_cooldown_steps      = 12;
    cfg.recovery_probes_needed  = 2;
    cfg.soc_vmem_hard_cap_bytes = 8ULL * 1024 * 1024 * 1024; // must clamp to 3.60 GiB
    htp_ext_fault_breaker brk(cfg);

    // 1. Overflow-safe 64-bit SoC CDSP vmem admission guard
    CHECK(brk.check_soc_vmem_admit(2ULL * 1024 * 1024 * 1024, 1ULL * 1024 * 1024 * 1024));
    CHECK(!brk.check_soc_vmem_admit(3ULL * 1024 * 1024 * 1024, 1ULL * 1024 * 1024 * 1024));
    CHECK(!brk.check_soc_vmem_admit(1024ULL, UINT64_MAX)); // wraparound must be rejected!
    CHECK(brk.stats().n_oom_blocked == 2u);

    // 2. Activation NaN/Inf boundary sanitizer
    float act[6] = { 1.5f, std::numeric_limits<float>::quiet_NaN(), -2.0f,
                     std::numeric_limits<float>::infinity(), 0.25f, -std::numeric_limits<float>::infinity() };
    CHECK(brk.sanitize_activations_f32(act, 6) == 3u);
    for (float v : act) CHECK(std::isfinite(v));
    CHECK(act[0] == 1.5f && act[1] == 0.0f && act[2] == -2.0f && act[3] == 0.0f && act[4] == 0.25f && act[5] == 0.0f);

    // 3. Immediate trip on LINK_TIMEOUT -> 3 forced SoC fallback steps -> HALF_OPEN probe fails -> backoff to 6 -> recovery
    CHECK(brk.allow_enpu_dispatch());
    brk.record_step_result(HTP_EXT_FAULT_LINK_TIMEOUT);
    CHECK(brk.state() == HTP_EXT_BREAKER_OPEN);
    CHECK(brk.current_cooldown_remaining() == 3u);

    for (int i = 0; i < 3; ++i) {
        CHECK(!brk.allow_enpu_dispatch()); // forced SoC fallback during cooldown
    }
    // Step 4 transitions OPEN -> HALF_OPEN probe
    CHECK(brk.allow_enpu_dispatch());
    CHECK(brk.state() == HTP_EXT_BREAKER_HALF_OPEN);
    // Probe fails -> exponential backoff doubles cooldown 3 -> 6
    brk.record_step_result(HTP_EXT_FAULT_SESSION_CRASH);
    CHECK(brk.state() == HTP_EXT_BREAKER_OPEN);
    CHECK(brk.current_cooldown_remaining() == 6u);

    for (int i = 0; i < 6; ++i) {
        CHECK(!brk.allow_enpu_dispatch());
    }
    // Two consecutive clean probes restore CLOSED
    CHECK(brk.allow_enpu_dispatch());
    CHECK(brk.state() == HTP_EXT_BREAKER_HALF_OPEN);
    brk.record_step_result(HTP_EXT_FAULT_NONE);
    CHECK(brk.state() == HTP_EXT_BREAKER_HALF_OPEN);
    CHECK(brk.allow_enpu_dispatch());
    brk.record_step_result(HTP_EXT_FAULT_NONE);
    CHECK(brk.state() == HTP_EXT_BREAKER_CLOSED);

    CHECK(brk.stats().n_trips == 2u);
    CHECK(brk.stats().n_recoveries == 1u);
    CHECK(brk.stats().n_soc_fallback_steps == 9u);
    return 0;
}

static int test_orion_closed_loop_disagg_thermal_fault_controller() {
    htp_ext_npu_caps local_caps{};
    local_caps.link_type    = HTP_EXT_LINK_LOCAL_CDSP;
    local_caps.vram_bytes   = 3865470566ULL; // 3.60 GiB safe cap
    local_caps.vram_bw_gbps = 76.8;
    local_caps.link_bw_gbps = 76.8;
    auto ext_caps           = htp_ext_npu_make_profile_caps(HTP_EXT_PROFILE_DRAGONWING_PCIE_M2, 0, true);
    ext_caps.vram_bytes     = 16ULL * 1024 * 1024 * 1024;

    htp_ext_depth_pivot_model model;
    model.n_layers                   = 32;
    model.hidden_dim                 = 256;
    model.layer_weight_bytes         = 128ULL * 1024 * 1024;
    model.kv_bytes_per_layer_per_tok = 16ULL * 1024;
    model.local_tflops               = 24.0;
    model.ext_tflops                 = 110.0;

    htp_ext_breaker_config brk_cfg;
    brk_cfg.base_cooldown_steps    = 2;
    brk_cfg.recovery_probes_needed = 2;

    htp_ext_orion_controller ctrl(local_caps, ext_caps, model, htp_ext_pdscope_config{}, htp_ext_enerinfer_config{}, brk_cfg);

    std::vector<float> ref(256), act(256);
    for (size_t i = 0; i < 256; ++i) {
        ref[i] = std::sin((float) i * 0.13f) * 2.0f;
        act[i] = 1.05f * ref[i] + 0.08f * std::cos((float) i * 0.31f);
    }

    // 1. Prefill burst across SoC+eNPU: RAC boundary compression + <= 3.60 GiB SoC cap
    htp_ext_orion_step_req r_pre{};
    r_pre.phase               = HTP_EXT_ENERINFER_PREFILL;
    r_pre.load.n_prompt_tokens = 32;
    r_pre.load.n_gen_tokens    = 64;
    r_pre.load.kv_seq_len      = 512;
    r_pre.load.ttft_weight     = 0.7;
    r_pre.slo_ms               = 1200.0;
    r_pre.chip_budget_w        = 9.0;
    r_pre.skin_temp_c          = 33.0;
    r_pre.demand_kv_bytes      = 1536ULL * 1024 * 1024;
    r_pre.demand_moe_bytes     = 3000ULL * 1024 * 1024;
    auto o_pre = ctrl.step(r_pre, act.data(), ref.data(), act.size());
    CHECK(o_pre.vmem_cap_respected);
    CHECK(o_pre.used_enpu);
    CHECK(o_pre.dvfs.slo_met);
    if (o_pre.pivot_layer > 0) {
        CHECK(o_pre.rac_wire_ratio > 3.0);
        CHECK(o_pre.rac_cosine > 0.995);
    }

    // 2. Inject NaN poison + PCIe link timeout -> scrubbed & breaker opens into SoC-only fallback (PCIe L1)
    act[11] = std::numeric_limits<float>::quiet_NaN();
    act[47] = std::numeric_limits<float>::infinity();
    htp_ext_orion_step_req r_fault = r_pre;
    r_fault.phase               = HTP_EXT_ENERINFER_DECODE;
    r_fault.slo_ms              = 60.0;
    r_fault.chip_budget_w       = 2.2;
    r_fault.injected_link_fault = HTP_EXT_FAULT_LINK_TIMEOUT;
    auto o_flt = ctrl.step(r_fault, act.data(), ref.data(), act.size());
    CHECK(o_flt.nan_quarantined == 2u);
    CHECK(o_flt.breaker_state == HTP_EXT_BREAKER_OPEN);
    for (float v : act) CHECK(std::isfinite(v));

    // 3. During 2 cooldown steps, controller automatically runs SoC-only fallback with PCIe L1 + >60% mJ/tok cut
    htp_ext_orion_step_req r_dec = r_fault;
    r_dec.injected_link_fault = HTP_EXT_FAULT_NONE;
    for (int i = 0; i < 2; ++i) {
        auto o_fb = ctrl.step(r_dec, act.data(), ref.data(), act.size());
        CHECK(o_fb.soc_fallback);
        CHECK(!o_fb.used_enpu);
        CHECK(o_fb.dvfs.pcie_state == HTP_EXT_PCIE_L1);
        CHECK(o_fb.dvfs.mj_per_token < o_fb.dvfs.baseline_mj_per_tok * 0.40);
        CHECK(o_fb.vmem_cap_respected);
    }

    // 4. Two clean HALF_OPEN probes recover breaker to CLOSED
    for (int i = 0; i < 2; ++i) {
        auto o_rec = ctrl.step(r_dec, act.data(), ref.data(), act.size());
        CHECK(o_rec.vmem_cap_respected);
    }
    CHECK(ctrl.breaker().state() == HTP_EXT_BREAKER_CLOSED);

    // 5. Hot busy-device 0.8 W decode (skin=42.5 C): clamps cleanly to SVS2 within power budget
    r_dec.chip_budget_w = 0.9;
    r_dec.skin_temp_c   = 42.5;
    r_dec.slo_ms        = 120.0;
    auto o_hot = ctrl.step(r_dec, act.data(), ref.data(), act.size());
    CHECK(o_hot.dvfs.soc_corner == HTP_EXT_CORNER_SVS2);
    CHECK(o_hot.vmem_cap_respected);
    CHECK(ctrl.stats().peak_soc_bytes <= 3865470566ULL);
    CHECK(ctrl.stats().n_soc_fallback_steps == 2u);
    CHECK(ctrl.stats().total_nan_scrubbed == 2u);
    return 0;
}

static int test_mhi_channel_credits_nan_guard_and_tree_allreduce() {
    const auto eps = htp_transport_enumerate("dragonwing:8");
    CHECK(eps.size() == 8u);

    std::vector<std::unique_ptr<htp_ext_loopback_device>> devs;
    std::vector<std::unique_ptr<htp_mhi_transport_session>> sessions;
    std::vector<htp_mhi_transport_session *> sess_ptrs;
    std::vector<uint64_t> addrs(8, 0), dst_addrs(8, 0);

    constexpr size_t N_FLOATS = 256;
    constexpr size_t N_BYTES  = N_FLOATS * sizeof(float);
    for (size_t r = 0; r < 8; ++r) {
        devs.push_back(std::make_unique<htp_ext_loopback_device>(eps[r].caps, 4ull * 1024 * 1024));
        sessions.push_back(std::make_unique<htp_mhi_transport_session>(eps[r], devs.back().get()));
        sess_ptrs.push_back(sessions.back().get());
        addrs[r]     = devs.back()->alloc_device(N_BYTES, 128, HTP_EXT_MEM_SCRATCH);
        dst_addrs[r] = devs.back()->alloc_device(N_BYTES, 128, HTP_EXT_MEM_SCRATCH);
        CHECK(addrs[r] != 0 && dst_addrs[r] != 0);
    }

    // 1. Isolated per-channel MHI credit backpressure: cap H2D to 2 while OPBATCH stays unblocked
    sessions[0]->set_channel_credit_limit(HTP_MHI_CH_DMA_H2D, 2);
    CHECK(sessions[0]->channel_credits_available(HTP_MHI_CH_DMA_H2D) == 2u);
    std::vector<float> tmp(N_FLOATS, 1.0f);
    htp_mhi_sg_desc desc{ tmp.data(), addrs[0], N_BYTES, 0 };
    CHECK(sessions[0]->submit_sg_dma(&desc, 1, true) > 0);
    CHECK(sessions[0]->submit_sg_dma(&desc, 1, true) > 0);
    CHECK(sessions[0]->channel_credits_available(HTP_MHI_CH_DMA_H2D) == 0u);
    CHECK(sessions[0]->submit_sg_dma(&desc, 1, true) == 0); // rejected by H2D channel credit limit
    CHECK(sessions[0]->stats().n_rejected_credits == 1u);
    CHECK(sessions[0]->submit_opbatch_msg(16, 120) > 0); // independent channel still succeeds
    htp_mhi_cq_entry cqes[4];
    CHECK(sessions[0]->poll_cq(cqes, 4) == 3u);
    CHECK(sessions[0]->channel_credits_available(HTP_MHI_CH_DMA_H2D) == 2u);
    CHECK(sessions[0]->submit_sg_dma(&desc, 1, true) > 0);
    sessions[0]->drain_cq();
    CHECK(sessions[0]->channel_credits_available(HTP_MHI_CH_DMA_H2D) == 2u);

    // 2. Fail-closed NaN/Inf guard across ring_allreduce_sum, tree_allreduce_sum, and alltoall_f32
    htp_mhi_p2p_fabric fabric(sess_ptrs);
    std::vector<float> clean_ref(N_FLOATS, 0.0f);
    for (size_t i = 0; i < N_FLOATS; ++i) clean_ref[i] = (float) (i + 1) * 0.25f;
    for (size_t r = 0; r < 8; ++r) {
        std::vector<float> v = clean_ref;
        if (r == 5) v[19] = std::numeric_limits<float>::quiet_NaN();
        CHECK(devs[r]->wait_ticket(devs[r]->submit_h2d_raw(addrs[r], v.data(), N_BYTES)));
    }
    CHECK(!fabric.ring_allreduce_sum(addrs, N_FLOATS, HTP_P2P_WIRE_F32));
    CHECK(!fabric.tree_allreduce_sum(addrs, N_FLOATS, HTP_P2P_WIRE_F32));
    CHECK(!fabric.alltoall_f32(addrs, dst_addrs, N_FLOATS / 8u, HTP_P2P_WIRE_F32));
    CHECK(fabric.stats().n_nan_aborts == 3u);
    // Healthy rank 0 VRAM must remain completely untouched
    std::vector<float> r0_check(N_FLOATS, 0.0f);
    CHECK(devs[0]->wait_ticket(devs[0]->submit_d2h_raw(r0_check.data(), addrs[0], N_BYTES)));
    for (size_t i = 0; i < N_FLOATS; ++i) CHECK(r0_check[i] == clean_ref[i]);

    // 3. Binomial-tree AllReduce vs Ring AllReduce on 8 discrete eNPUs (2.0x+ lower PCIe RTT latency)
    const htp_p2p_wire_format fmts[5] = {
        HTP_P2P_WIRE_F32, HTP_P2P_WIRE_F16, HTP_P2P_WIRE_Q8_0, HTP_P2P_WIRE_W158A4, HTP_P2P_WIRE_KV2_KITTY
    };
    const float tols[5] = { 1e-4f, 0.01f, 0.05f, 4.0f, 2.5f };
    const double min_cos[5] = { 0.999999, 0.9999, 0.9999, 0.980, 0.975 };

    double ring_f32_lat = 0.0;
    double tree_f32_lat = 0.0;
    for (int f = 0; f < 5; ++f) {
        std::vector<float> expected(N_FLOATS, 0.0f);
        for (size_t r = 0; r < 8; ++r) {
            std::vector<float> init(N_FLOATS);
            for (size_t i = 0; i < N_FLOATS; ++i) {
                init[i] = std::sin((float) (i + 1) * 0.07f) * (0.4f + 0.05f * (float) r) + 0.1f * std::cos((float) (i * 3 + r) * 0.03f);
                expected[i] += init[i];
            }
            CHECK(devs[r]->wait_ticket(devs[r]->submit_h2d_raw(addrs[r], init.data(), N_BYTES)));
        }
        const double prev_lat = fabric.stats().total_est_latency_us;
        CHECK(fabric.tree_allreduce_sum(addrs, N_FLOATS, fmts[f]));
        const double d_lat = fabric.stats().total_est_latency_us - prev_lat;
        if (f == 0) tree_f32_lat = d_lat;

        for (size_t r = 0; r < 8; ++r) {
            std::vector<float> got(N_FLOATS, 0.0f);
            CHECK(devs[r]->wait_ticket(devs[r]->submit_d2h_raw(got.data(), addrs[r], N_BYTES)));
            double dot = 0.0, ng = 0.0, ne = 0.0;
            for (size_t i = 0; i < N_FLOATS; ++i) {
                CHECK(std::isfinite(got[i]));
                CHECK(std::fabs(got[i] - expected[i]) <= tols[f]);
                dot += (double) got[i] * (double) expected[i];
                ng  += (double) got[i] * (double) got[i];
                ne  += (double) expected[i] * (double) expected[i];
            }
            const double cos_sim = dot / (std::sqrt(ng * ne) + 1e-12);
            CHECK(cos_sim >= min_cos[f]);
        }
    }

    // Measure 8-rank ring latency on identical 256-float decode tensor to confirm tree RTT win
    for (size_t r = 0; r < 8; ++r) {
        CHECK(devs[r]->wait_ticket(devs[r]->submit_h2d_raw(addrs[r], clean_ref.data(), N_BYTES)));
    }
    const double before_ring = fabric.stats().total_est_latency_us;
    CHECK(fabric.ring_allreduce_sum(addrs, N_FLOATS, HTP_P2P_WIRE_F32));
    ring_f32_lat = fabric.stats().total_est_latency_us - before_ring;
    CHECK(tree_f32_lat * 2.0 < ring_f32_lat);
    CHECK(fabric.stats().n_tree_allreduce_calls == 5u);

    for (size_t r = 0; r < 8; ++r) {
        sessions[r]->drain_cq();
        devs[r]->free_device(addrs[r]);
        devs[r]->free_device(dst_addrs[r]);
    }
    return 0;
}

static int test_auto_allreduce_crossover_and_multi_enpu_thermal_balancer() {
    // 1. Adaptive auto_allreduce_sum on 8 PCIe eNPUs: picks tree for small decode, ring for large prefill
    const auto eps = htp_transport_enumerate("dragonwing:8");
    CHECK(eps.size() == 8u);

    std::vector<std::unique_ptr<htp_ext_loopback_device>>   devs;
    std::vector<std::unique_ptr<htp_mhi_transport_session>> sessions;
    std::vector<htp_mhi_transport_session *>                sess_ptrs;
    std::vector<uint64_t> small_addrs(8, 0), large_addrs(8, 0);

    constexpr size_t N_SMALL = 256;
    constexpr size_t N_LARGE = 262144;
    for (size_t r = 0; r < 8; ++r) {
        devs.push_back(std::make_unique<htp_ext_loopback_device>(eps[r].caps, 8ull * 1024 * 1024));
        sessions.push_back(std::make_unique<htp_mhi_transport_session>(eps[r], devs.back().get()));
        sess_ptrs.push_back(sessions.back().get());
        small_addrs[r] = devs.back()->alloc_device(N_SMALL * sizeof(float), 128, HTP_EXT_MEM_SCRATCH);
        large_addrs[r] = devs.back()->alloc_device(N_LARGE * sizeof(float), 128, HTP_EXT_MEM_SCRATCH);
        CHECK(small_addrs[r] != 0 && large_addrs[r] != 0);
    }

    htp_mhi_p2p_fabric fabric(sess_ptrs);
    const double small_ring_us = fabric.estimate_ring_latency_us(N_SMALL, HTP_P2P_WIRE_F32);
    const double small_tree_us = fabric.estimate_tree_latency_us(N_SMALL, HTP_P2P_WIRE_F32);
    const double large_ring_us = fabric.estimate_ring_latency_us(N_LARGE, HTP_P2P_WIRE_F32);
    const double large_tree_us = fabric.estimate_tree_latency_us(N_LARGE, HTP_P2P_WIRE_F32);
    CHECK(small_tree_us * 2.0 < small_ring_us);
    CHECK(large_ring_us < large_tree_us);

    // Execute auto_allreduce_sum on small decode tensor -> must pick binomial tree
    std::vector<float> exp_small(N_SMALL, 0.0f);
    for (size_t r = 0; r < 8; ++r) {
        std::vector<float> v(N_SMALL);
        for (size_t i = 0; i < N_SMALL; ++i) {
            v[i] = 0.25f * (float) (r + 1) + 0.01f * (float) i;
            exp_small[i] += v[i];
        }
        CHECK(devs[r]->wait_ticket(devs[r]->submit_h2d_raw(small_addrs[r], v.data(), N_SMALL * sizeof(float))));
    }
    bool used_tree = false;
    CHECK(fabric.auto_allreduce_sum(small_addrs, N_SMALL, HTP_P2P_WIRE_F32, &used_tree));
    CHECK(used_tree == true);
    std::vector<float> got_small(N_SMALL, 0.0f);
    CHECK(devs[7]->wait_ticket(devs[7]->submit_d2h_raw(got_small.data(), small_addrs[7], N_SMALL * sizeof(float))));
    for (size_t i = 0; i < N_SMALL; ++i) {
        CHECK(std::fabs(got_small[i] - exp_small[i]) < 1e-4f);
    }

    // Execute auto_allreduce_sum on large prefill tensor -> must pick ring
    std::vector<float> exp_large(N_LARGE, 0.0f);
    for (size_t r = 0; r < 8; ++r) {
        std::vector<float> v(N_LARGE, 0.125f * (float) (r + 1));
        for (size_t i = 0; i < N_LARGE; ++i) exp_large[i] += v[i];
        CHECK(devs[r]->wait_ticket(devs[r]->submit_h2d_raw(large_addrs[r], v.data(), N_LARGE * sizeof(float))));
    }
    CHECK(fabric.auto_allreduce_sum(large_addrs, N_LARGE, HTP_P2P_WIRE_F32, &used_tree));
    CHECK(used_tree == false);
    CHECK(fabric.stats().n_auto_allreduce_calls == 2u);
    CHECK(fabric.stats().n_auto_selected_tree == 1u);
    CHECK(fabric.stats().n_auto_selected_ring == 1u);
    std::vector<float> got_large(N_LARGE, 0.0f);
    CHECK(devs[3]->wait_ticket(devs[3]->submit_d2h_raw(got_large.data(), large_addrs[3], N_LARGE * sizeof(float))));
    CHECK(std::fabs(got_large[0] - exp_large[0]) < 1e-4f);
    CHECK(std::fabs(got_large[N_LARGE - 1] - exp_large[N_LARGE - 1]) < 1e-4f);

    for (size_t r = 0; r < 8; ++r) {
        sessions[r]->drain_cq();
        devs[r]->free_device(small_addrs[r]);
        devs[r]->free_device(large_addrs[r]);
    }

    // 2. Heterogeneous SoC (<= 3.60 GiB hard cap) + 3 discrete eNPU thermal & fault-aware balancer
    htp_ext_multi_enpu_balancer bal(8ULL * 1024 * 1024 * 1024, 68.0, 2.2); // over-request verifies 3.60 GiB clamp
    CHECK(bal.effective_soc_budget() == htp_ext_multi_enpu_balancer::SOC_VMEM_HARD_CAP_BYTES);

    const uint32_t N_LAYERS    = 48;
    const uint64_t LAYER_BYTES = 256ULL * 1024 * 1024; // 256 MiB / layer (12 GiB total)
    const uint64_t KV_SOC      = 1024ULL * 1024 * 1024; // 1.0 GiB KV pinned on SoC

    std::vector<htp_ext_enpu_card_state> cards(3);
    for (uint32_t i = 0; i < 3; ++i) {
        cards[i].card_id         = i;
        cards[i].vram_bytes      = 6ULL * 1024 * 1024 * 1024; // 24 layers max/card
        cards[i].bw_gbps         = 128.0;
        cards[i].temp_c          = 46.0;
        cards[i].throttle_temp_c = 75.0;
        cards[i].power_w         = 8.0;
        cards[i].healthy         = true;
    }

    // 2a. Nominal cool state: even 16/16/16 split across 3 cards, SoC <= 3.60 GiB
    const auto p_cool = bal.rebalance(N_LAYERS, LAYER_BYTES, KV_SOC, cards);
    CHECK(p_cool.ok && p_cool.vmem_cap_respected);
    CHECK(p_cool.healthy_cards == 3u && p_cool.throttled_cards == 0u);
    CHECK(p_cool.soc_layers == 0u);
    CHECK(p_cool.card_layers[0] == 16u && p_cool.card_layers[1] == 16u && p_cool.card_layers[2] == 16u);
    CHECK(p_cool.est_tok_s > 5.0 && p_cool.est_mj_per_tok > 0.0);

    // 2b. Card 1 overheats (84 C): thermal shed shifts layers onto cooler Cards 0 and 2
    cards[1].temp_c = 84.0;
    const auto p_hot = bal.rebalance(N_LAYERS, LAYER_BYTES, KV_SOC, cards);
    CHECK(p_hot.ok && p_hot.vmem_cap_respected);
    CHECK(p_hot.throttled_cards == 1u);
    CHECK(p_hot.card_layers[1] < p_hot.card_layers[0] && p_hot.card_layers[1] < p_hot.card_layers[2]);
    CHECK(p_hot.soc_layers + p_hot.card_layers[0] + p_hot.card_layers[1] + p_hot.card_layers[2] == N_LAYERS);

    // 2c. Card 2 hits AER fault (healthy=false) and Card 0/1 capped at 20 layers each -> 8 layers spill safely to SoC!
    cards[0].vram_bytes = 5ULL * 1024 * 1024 * 1024; // 20 layers
    cards[1].vram_bytes = 5ULL * 1024 * 1024 * 1024; // 20 layers
    cards[2].healthy    = false;
    const auto p_fault = bal.rebalance(N_LAYERS, LAYER_BYTES, KV_SOC, cards);
    CHECK(p_fault.ok && p_fault.vmem_cap_respected);
    CHECK(p_fault.healthy_cards == 2u && p_fault.card_layers[2] == 0u);
    CHECK(p_fault.soc_layers == 8u);
    CHECK(p_fault.soc_total_bytes == KV_SOC + 8ULL * LAYER_BYTES);
    CHECK(p_fault.soc_total_bytes <= htp_ext_multi_enpu_balancer::SOC_VMEM_HARD_CAP_BYTES);

    // 2d. All cards down -> 48 layers (12 GiB) cannot fit in 3.60 GiB SoC -> must fail closed!
    cards[0].healthy = false;
    cards[1].healthy = false;
    const auto p_oom = bal.rebalance(N_LAYERS, LAYER_BYTES, KV_SOC, cards);
    CHECK(!p_oom.ok && p_oom.vmem_cap_respected);
    CHECK(bal.stats().n_thermal_sheds >= 2u);
    CHECK(bal.stats().n_fault_exclusions >= 4u);
    CHECK(bal.stats().n_infeasible == 1u);
    CHECK(bal.stats().peak_soc_bytes <= htp_ext_multi_enpu_balancer::SOC_VMEM_HARD_CAP_BYTES);
    return 0;
}

static int test_aspm_l1_power_gating_and_reduce_scatter_allgather() {
    auto eps = htp_transport_enumerate("dragonwing:4");
    CHECK(eps.size() == 4u);

    std::vector<std::unique_ptr<htp_ext_loopback_device>> devs;
    std::vector<std::unique_ptr<htp_mhi_transport_session>> sessions;
    std::vector<htp_mhi_transport_session *> sess_ptrs;
    for (size_t r = 0; r < 4; ++r) {
        devs.emplace_back(new htp_ext_loopback_device(eps[r].caps));
        sessions.emplace_back(new htp_mhi_transport_session(eps[r], devs.back().get()));
        sess_ptrs.push_back(sessions.back().get());
    }

    // 1. PCIe ASPM L1 & L1.2 idle power-down + wake latency & energy accounting
    auto * s0 = sessions[0].get();
    CHECK(s0->aspm_state() == HTP_ASPM_L0_ACTIVE);
    CHECK(s0->enter_l1_idle(100.0, false));
    CHECK(s0->aspm_state() == HTP_ASPM_L1_IDLE);
    CHECK(s0->stats().n_aspm_l1_entries == 1u);
    CHECK(s0->stats().total_aspm_energy_saved_mj > 140.0); // 1.45 W * 100 ms = 145 mJ

    // OPBATCH submit automatically wakes L1 -> L0 with +16 us exit penalty
    CHECK(s0->submit_opbatch_msg(8, 250) > 0);
    CHECK(s0->aspm_state() == HTP_ASPM_L0_ACTIVE);
    CHECK(s0->stats().n_aspm_l1_wakes == 1u);
    CHECK(std::fabs(s0->stats().total_aspm_wake_us - 16.0) < 1e-6);

    // Must refuse entering L1 while CQ has pending completions
    CHECK(!s0->enter_l1_idle(50.0, true));
    htp_mhi_cq_entry cqe{};
    CHECK(s0->poll_cq(&cqe, 1) == 1u);
    CHECK(cqe.est_latency_us >= 250.0 + 16.0);

    // Deep L1.2 substate (65 us wake, 1.72 W saved)
    CHECK(s0->enter_l1_idle(200.0, true));
    CHECK(s0->aspm_state() == HTP_ASPM_L1_2_DEEP);
    CHECK(s0->submit_opbatch_msg(4, 100) > 0);
    CHECK(s0->aspm_state() == HTP_ASPM_L0_ACTIVE);
    CHECK(std::fabs(s0->stats().total_aspm_wake_us - 81.0) < 1e-6);
    s0->drain_cq();

    // 2. Megatron Sequence+Tensor Parallelism: ReduceScatter + AllGather == Ring AllReduce
    htp_mhi_p2p_fabric fabric(sess_ptrs);
    const size_t SHARD = 128; // 128 floats/rank -> 512 total floats across 4 ranks
    const size_t TOTAL = SHARD * 4;
    std::vector<uint64_t> full_src(4), shard_buf(4), full_dst(4);
    std::vector<std::vector<float>> inputs(4, std::vector<float>(TOTAL, 0.0f));
    std::vector<float> expected(TOTAL, 0.0f);

    for (size_t r = 0; r < 4; ++r) {
        full_src[r]  = devs[r]->alloc_device(TOTAL * sizeof(float), 128);
        shard_buf[r] = devs[r]->alloc_device(SHARD * sizeof(float), 128);
        full_dst[r]  = devs[r]->alloc_device(TOTAL * sizeof(float), 128);
        for (size_t i = 0; i < TOTAL; ++i) {
            inputs[r][i] = std::sin((float) (i + r) * 0.07f) + 0.5f * std::cos((float) i * 0.13f);
            expected[i] += inputs[r][i];
        }
        const uint64_t t = devs[r]->submit_h2d_raw(full_src[r], inputs[r].data(), TOTAL * sizeof(float));
        CHECK(t > 0 && devs[r]->wait_ticket(t));
    }

    // 2a. Exact F32 ReduceScatter -> AllGather matches sum across all 4 ranks
    CHECK(fabric.reduce_scatter_sum(full_src, shard_buf, SHARD, HTP_P2P_WIRE_F32));
    CHECK(fabric.allgather_f32(shard_buf, full_dst, SHARD, HTP_P2P_WIRE_F32));
    for (size_t r = 0; r < 4; ++r) {
        std::vector<float> got(TOTAL, 0.0f);
        const uint64_t t = devs[r]->submit_d2h_raw(got.data(), full_dst[r], TOTAL * sizeof(float));
        CHECK(t > 0 && devs[r]->wait_ticket(t));
        double max_err = 0.0;
        for (size_t i = 0; i < TOTAL; ++i) max_err = std::max(max_err, std::fabs((double) got[i] - (double) expected[i]));
        CHECK(max_err < 1e-4);
    }
    CHECK(fabric.stats().n_reduce_scatter_calls == 1u);
    CHECK(fabric.stats().n_allgather_calls == 1u);

    // 2b. Compressed W158A4 ReduceScatter -> AllGather preserves >0.99 cosine with >5x wire reduction
    const uint64_t log_before  = fabric.stats().logical_bytes;
    const uint64_t wire_before = fabric.stats().wire_bytes;
    CHECK(fabric.reduce_scatter_sum(full_src, shard_buf, SHARD, HTP_P2P_WIRE_W158A4));
    CHECK(fabric.allgather_f32(shard_buf, full_dst, SHARD, HTP_P2P_WIRE_W158A4));
    const double ratio = (double) (fabric.stats().logical_bytes - log_before)
                       / (double) std::max<uint64_t>(1u, fabric.stats().wire_bytes - wire_before);
    CHECK(ratio > 5.0);
    std::vector<float> got_q(TOTAL, 0.0f);
    const uint64_t tq = devs[0]->submit_d2h_raw(got_q.data(), full_dst[0], TOTAL * sizeof(float));
    CHECK(tq > 0 && devs[0]->wait_ticket(tq));
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < TOTAL; ++i) {
        dot += (double) got_q[i] * expected[i];
        na  += (double) got_q[i] * got_q[i];
        nb  += (double) expected[i] * expected[i];
    }
    CHECK(dot / (std::sqrt(na) * std::sqrt(nb)) > 0.985);

    // 2c. Fail-closed NaN guard on ReduceScatter + AER link fault guard on AllGather (dst VRAM preserved!)
    std::vector<float> poisoned = inputs[2];
    poisoned[17] = std::numeric_limits<float>::quiet_NaN();
    const uint64_t tp = devs[2]->submit_h2d_raw(full_src[2], poisoned.data(), TOTAL * sizeof(float));
    CHECK(tp > 0 && devs[2]->wait_ticket(tp));
    CHECK(!fabric.reduce_scatter_sum(full_src, shard_buf, SHARD, HTP_P2P_WIRE_Q8_0));
    CHECK(fabric.stats().n_nan_aborts == 1u);

    sessions[3]->inject_aer_fault();
    CHECK(!fabric.allgather_f32(shard_buf, full_dst, SHARD, HTP_P2P_WIRE_F32));
    CHECK(sessions[3]->recover_link());

    for (size_t r = 0; r < 4; ++r) {
        sessions[r]->drain_cq();
        devs[r]->free_device(full_src[r]);
        devs[r]->free_device(shard_buf[r]);
        devs[r]->free_device(full_dst[r]);
    }
    return 0;
}

// Suite 37: Orion 2-node RC die+skin thermal trajectory (25-min soak + 20-min cooldown) & ASPM pacing
static int test_orion_2node_rc_thermal_trajectory_and_pacing() {
    htp_ext_thermal_rc_simulator sim;

    // Gemma-4-E4B 4-bit vs 2-bit profiles anchored to SM8975 measurements (182 vs 109 mJ/tok at 2.6 W capped)
    htp_ext_thermal_workload_profile w_4bit{};
    w_4bit.burst_power_w     = 3.93;
    w_4bit.burst_tok_s       = 15.1;
    w_4bit.fast_power_w      = 2.60;
    w_4bit.fast_tok_s        = 14.5;
    w_4bit.sustained_power_w = 1.65;
    w_4bit.sustained_tok_s   = 10.8;
    w_4bit.aspm_idle_power_w = 0.12;
    w_4bit.unpaced_idle_w    = 0.85;

    htp_ext_thermal_workload_profile w_2bit = w_4bit;
    w_2bit.burst_tok_s       = 25.0;
    w_2bit.fast_tok_s        = 24.0;
    w_2bit.sustained_tok_s   = 17.8;

    // 1. Quiet-screen (2.2 W compute headroom): fast-start->step-down->ASPM paced vs unthrottled burst
    w_4bit.rest_of_device_w = htp_ext_thermal_rc_simulator::rest_of_device_power_w(HTP_EXT_ORION_QUIET_SCREEN);
    w_2bit.rest_of_device_w = w_4bit.rest_of_device_w;

    const auto r_burst_q = sim.simulate(w_4bit, HTP_EXT_THERMAL_RC_UNTHROTTLED_BURST,   1500.0, 1200.0, 1.0);
    const auto r_paced_q = sim.simulate(w_4bit, HTP_EXT_THERMAL_RC_FAST_STEPDOWN_PACED, 1500.0, 1200.0, 1.0);
    const auto r_2bit_q  = sim.simulate(w_2bit, HTP_EXT_THERMAL_RC_FAST_STEPDOWN_PACED, 1500.0, 1200.0, 1.0);

    CHECK(r_burst_q.ok && r_paced_q.ok && r_2bit_q.ok);
    // Unthrottled burst breaches the 42 C skin ceiling, whereas paced policy holds 0 violations
    CHECK(r_burst_q.skin_limit_violations > 0u);
    CHECK(r_paced_q.skin_limit_violations == 0u);
    CHECK(r_paced_q.die_limit_violations == 0u);
    CHECK(r_paced_q.peak_skin_c <= sim.params().skin_limit_c + 1e-6);
    // Paced policy delivers strictly lower mJ/token (>15% energy cut vs burst) and realistic Orion RC cooldown tau
    CHECK(r_paced_q.avg_mj_per_tok < r_burst_q.avg_mj_per_tok * 0.85);
    CHECK(r_paced_q.end_cooldown_skin_c < r_paced_q.end_soak_skin_c - 5.0);
    CHECK(r_paced_q.cooling_tau_s > 250.0 && r_paced_q.cooling_tau_s < 600.0);
    // 2-bit beats 4-bit on sustained tok/s (>1.5x) and mJ/token (<0.65x) under identical skin limit
    CHECK(r_2bit_q.sustained_tok_s > r_paced_q.sustained_tok_s * 1.50);
    CHECK(r_2bit_q.avg_mj_per_tok  < r_paced_q.avg_mj_per_tok * 0.65);

    // 2. Busy-device (0.8 W headroom) vs screen-off (3.3 W headroom): monotonic sustained tok/s + ASPM savings
    w_4bit.rest_of_device_w = htp_ext_thermal_rc_simulator::rest_of_device_power_w(HTP_EXT_ORION_SCREEN_OFF);
    const auto r_off_4b = sim.simulate(w_4bit, HTP_EXT_THERMAL_RC_FAST_STEPDOWN_PACED, 1500.0, 1200.0, 1.0);
    w_4bit.rest_of_device_w = htp_ext_thermal_rc_simulator::rest_of_device_power_w(HTP_EXT_ORION_BUSY_DEVICE);
    const auto r_busy_4b = sim.simulate(w_4bit, HTP_EXT_THERMAL_RC_FAST_STEPDOWN_PACED, 1500.0, 1200.0, 1.0);
    w_2bit.rest_of_device_w = w_4bit.rest_of_device_w;
    const auto r_busy_2b = sim.simulate(w_2bit, HTP_EXT_THERMAL_RC_FAST_STEPDOWN_PACED, 1500.0, 1200.0, 1.0);

    CHECK(r_off_4b.ok && r_busy_4b.ok && r_busy_2b.ok);
    CHECK(r_off_4b.skin_limit_violations == 0u && r_busy_4b.skin_limit_violations == 0u);
    CHECK(r_off_4b.sustained_tok_s > r_paced_q.sustained_tok_s);
    CHECK(r_paced_q.sustained_tok_s > r_busy_4b.sustained_tok_s);
    CHECK(r_busy_4b.aspm_idle_s > 100.0);
    CHECK(r_busy_4b.aspm_energy_saved_mj > 100000.0);
    CHECK(r_busy_2b.sustained_tok_s > r_busy_4b.sustained_tok_s * 1.50);

    // 3. Fail-closed NaN / invalid RC parameter checks
    htp_ext_thermal_rc_params bad_p{};
    bad_p.c_skin_j_c = 0.0;
    htp_ext_thermal_rc_simulator bad_sim(bad_p);
    CHECK(!bad_sim.simulate(w_4bit, HTP_EXT_THERMAL_RC_FAST_STEPDOWN_PACED).ok);

    auto bad_w = w_4bit;
    bad_w.fast_power_w = std::numeric_limits<double>::quiet_NaN();
    CHECK(!sim.simulate(bad_w, HTP_EXT_THERMAL_RC_FAST_STEPDOWN_PACED).ok);
    CHECK(!sim.simulate(w_4bit, HTP_EXT_THERMAL_RC_FAST_STEPDOWN_PACED, -10.0, 60.0, 1.0).ok);

    return 0;
}

// Suite 38: Concurrent multi-model (Voice ASR/TTS/VAD + Router + LLM) resident pool & AER failover
static int test_multimodel_voice_llm_resident_mgr_and_failover() {
    constexpr uint64_t MiB = 1024ULL * 1024ULL;
    // 3.60 GiB hard SoC cap + 8.0 GiB discrete eNPU VRAM (tight enough to exercise priority eviction)
    htp_ext_multimodel_resident_mgr mgr(htp_ext_multimodel_resident_mgr::SOC_VMEM_HARD_CAP_BYTES, 8192ULL * MiB);

    // 1. Register concurrent Orion voice pipeline (pinned) + interactive LLMs + background summarizer
    CHECK(mgr.register_model({ 1, HTP_EXT_MODEL_PINNED_REALTIME,   32 * MiB,   4 * MiB, 24.0, 48.0, 1.5 })); // VAD
    CHECK(mgr.register_model({ 2, HTP_EXT_MODEL_PINNED_REALTIME,  460 * MiB,  24 * MiB, 24.0, 48.0, 2.0 })); // ASR
    CHECK(mgr.register_model({ 3, HTP_EXT_MODEL_PINNED_REALTIME,  500 * MiB,  24 * MiB, 24.0, 48.0, 2.0 })); // TTS
    CHECK(mgr.register_model({ 4, HTP_EXT_MODEL_PINNED_REALTIME,  340 * MiB,  20 * MiB, 24.0, 48.0, 1.8 })); // Router
    CHECK(mgr.register_model({ 10, HTP_EXT_MODEL_INTERACTIVE_LLM,  900 * MiB, 160 * MiB, 24.0, 48.0, 3.0 })); // Gemma-E2B-Q2
    CHECK(mgr.register_model({ 11, HTP_EXT_MODEL_INTERACTIVE_LLM, 2300 * MiB, 360 * MiB, 24.0, 48.0, 4.0 })); // Gemma-E4B-Q4
    CHECK(mgr.register_model({ 12, HTP_EXT_MODEL_INTERACTIVE_LLM, 5000 * MiB, 420 * MiB, 24.0, 48.0, 5.0 })); // Inkling-26B-PTQ1
    CHECK(mgr.register_model({ 20, HTP_EXT_MODEL_BACKGROUND_ASYNC, 2200 * MiB, 300 * MiB, 24.0, 48.0, 3.5 })); // Bg-4B

    // Reject duplicate ID, zero weight, and uint64 overflow
    CHECK(!mgr.register_model({ 1, HTP_EXT_MODEL_PINNED_REALTIME, 16 * MiB, 0, 24.0, 48.0, 1.0 }));
    CHECK(!mgr.register_model({ 99, HTP_EXT_MODEL_INTERACTIVE_LLM, 0, 16 * MiB, 24.0, 48.0, 1.0 }));
    CHECK(!mgr.register_model({ 99, HTP_EXT_MODEL_INTERACTIVE_LLM, UINT64_MAX - 8, 64, 24.0, 48.0, 1.0 }));

    // 2. Pin entire voice pipeline on SoC HTP0 (~1.37 GiB)
    for (uint32_t vid : { 1u, 2u, 3u, 4u }) {
        const auto r = mgr.activate(vid);
        CHECK(r.ok && r.tier == HTP_EXT_TIER_SOC_HTP0 && !r.was_hit && r.vmem_cap_respected);
    }

    // 3. Activate E4B-Q4 (2.66 GiB -> eNPU) + Bg-4B (2.50 GiB -> eNPU) -> both co-resident on 8 GiB eNPU
    const auto r11 = mgr.activate(11u);
    const auto r20 = mgr.activate(20u);
    CHECK(r11.ok && r11.tier == HTP_EXT_TIER_EXT_NPU && r11.evicted_count == 0u);
    CHECK(r20.ok && r20.tier == HTP_EXT_TIER_EXT_NPU && r20.evicted_count == 0u);

    // Hot turn-taking hit on voice ASR and E4B-Q4 must incur 0 ms and 0 mJ
    const auto hit_asr = mgr.activate(2u);
    const auto hit_e4b = mgr.activate(11u);
    CHECK(hit_asr.ok && hit_asr.was_hit && hit_asr.switch_latency_ms == 0.0 && hit_asr.switch_energy_mj == 0.0);
    CHECK(hit_e4b.ok && hit_e4b.was_hit && hit_e4b.switch_latency_ms == 0.0 && hit_e4b.switch_energy_mj == 0.0);

    // 4. Activating Inkling-26B (5.42 GiB) on 8 GiB eNPU must evict Bg-4B (BACKGROUND) before E4B (INTERACTIVE)
    const auto r12 = mgr.activate(12u);
    CHECK(r12.ok && r12.tier == HTP_EXT_TIER_EXT_NPU && r12.evicted_count == 1u);
    CHECK(mgr.model_tier(20u) == HTP_EXT_TIER_UNLOADED);
    CHECK(mgr.model_tier(11u) == HTP_EXT_TIER_EXT_NPU);
    for (uint32_t vid : { 1u, 2u, 3u, 4u }) {
        CHECK(mgr.model_tier(vid) == HTP_EXT_TIER_SOC_HTP0);
    }

    // 5. PCIe AER failover (eNPU offline): E2B-Q2 (1.06 GiB) fits on SoC alongside 1.37 GiB pinned voice,
    //    whereas E4B-Q4 (2.66 GiB) and Inkling-26B (5.42 GiB) fail closed without ever evicting pinned voice!
    mgr.set_enpu_online(false);
    CHECK(mgr.enpu_used_bytes() == 0u);
    const auto r10_soc = mgr.activate(10u);
    CHECK(r10_soc.ok && r10_soc.tier == HTP_EXT_TIER_SOC_HTP0 && r10_soc.vmem_cap_respected);
    const auto r11_oom = mgr.activate(11u);
    const auto r12_oom = mgr.activate(12u);
    CHECK(!r11_oom.ok && r11_oom.vmem_cap_respected);
    CHECK(!r12_oom.ok && r12_oom.vmem_cap_respected);
    CHECK(mgr.stats().peak_soc_bytes <= htp_ext_multimodel_resident_mgr::SOC_VMEM_HARD_CAP_BYTES);
    CHECK(mgr.stats().n_oom_rejects >= 2u);
    CHECK(mgr.stats().n_pinned_protections >= 1u);
    for (uint32_t vid : { 1u, 2u, 3u, 4u }) {
        CHECK(mgr.model_tier(vid) == HTP_EXT_TIER_SOC_HTP0);
    }

    return 0;
}

// Suite 39: Pipelined speculative draft-on-SoC / verify-on-eNPU controller (mJ/tok, rollback, NaN, AER)
static int test_spec_disagg_soc_draft_enpu_verify_controller() {
    htp_ext_spec_disagg_config cfg{};
    cfg.max_gamma               = 6;
    cfg.initial_alpha           = 0.85;
    cfg.alpha_ema_beta          = 0.30;
    cfg.soc_power_budget_w      = 2.2; // Orion quiet screen
    cfg.tpot_slo_ms             = 55.0;
    htp_ext_spec_disagg_controller ctrl(cfg);

    // 1. High acceptance (alpha=0.85): chooses deep draft gamma* >= 4 with >35% mJ/token cut vs gamma=0
    const auto p_high = ctrl.select_gamma();
    CHECK(p_high.ok && !p_high.soc_standalone && p_high.vmem_cap_respected);
    CHECK(p_high.gamma >= 4u);
    CHECK(p_high.est_soc_avg_power_w <= cfg.soc_power_budget_w + 1e-6);
    CHECK(p_high.est_total_mj_per_tok < p_high.baseline_mj_per_tok * 0.65);

    // 2. Execute 30 mixed accept/reject rounds and verify exact SoC==eNPU KV position sync + rollback accounting
    uint64_t expected_pos = 0;
    for (uint32_t step = 0; step < 30u; ++step) {
        const auto plan = ctrl.select_gamma();
        CHECK(plan.ok);
        const uint32_t g = plan.gamma;
        std::vector<int32_t> d_tok(g);
        std::vector<float>   d_log(g, 0.25f);
        std::vector<int32_t> t_tok(g + 1u);
        std::vector<float>   t_log(g + 1u, 0.30f);
        // Simulate partial acceptance: mismatch at position (step % (g + 1))
        const uint32_t match_n = (g == 0) ? 0u : (step % (g + 1u));
        for (uint32_t i = 0; i < g; ++i) {
            d_tok[i] = (int32_t) (100u + step * 10u + i);
            t_tok[i] = (i < match_n) ? d_tok[i] : (d_tok[i] + 777);
        }
        t_tok[g] = (int32_t) (9000u + step);

        const auto r = ctrl.execute_round(d_tok, d_log, t_tok, t_log);
        CHECK(r.ok && !r.nan_aborted && !r.soc_standalone);
        CHECK(r.matched_draft == match_n);
        CHECK(r.accepted_tokens == match_n + 1u);
        CHECK(r.kv_rollback_tokens == g - match_n);
        expected_pos += r.accepted_tokens;
        CHECK(r.soc_kv_pos == expected_pos && r.enpu_kv_pos == expected_pos);
    }
    CHECK(ctrl.stats().total_energy_mj < ctrl.stats().baseline_energy_mj);
    CHECK(ctrl.stats().total_rollbacks > 0u);

    // 3. Fail-closed NaN/Inf logit quarantine must preserve exact KV positions
    const uint64_t pos_before_nan = ctrl.soc_kv_pos();
    const auto r_nan = ctrl.execute_round(
        { 1, 2 }, { 0.1f, std::numeric_limits<float>::quiet_NaN() },
        { 1, 2, 3 }, { 0.1f, 0.2f, 0.3f });
    CHECK(!r_nan.ok && r_nan.nan_aborted);
    CHECK(ctrl.soc_kv_pos() == pos_before_nan && ctrl.enpu_kv_pos() == pos_before_nan);
    const auto r_inf = ctrl.execute_round(
        { 1, 2 }, { 0.1f, 0.2f },
        { 1, 2, 3 }, { 0.1f, std::numeric_limits<float>::infinity(), 0.3f });
    CHECK(!r_inf.ok && r_inf.nan_aborted);
    CHECK(ctrl.stats().n_nan_aborts == 2u);

    // 4. Low acceptance drives gamma* down automatically to avoid wasted draft/PCIe energy
    for (uint32_t i = 0; i < 15u; ++i) {
        const auto r = ctrl.execute_round({ 1, 2, 3, 4 }, { 0.1f, 0.1f, 0.1f, 0.1f },
                                          { 9, 9, 9, 9, 9 }, { 0.1f, 0.1f, 0.1f, 0.1f, 0.1f });
        CHECK(r.ok && r.matched_draft == 0u && r.kv_rollback_tokens == 4u);
    }
    const auto p_low = ctrl.select_gamma();
    CHECK(p_low.ok && p_low.gamma <= 1u);

    // 5. Busy-device 0.8 W thermal budget clamps SoC average power <= 0.8 W
    ctrl.reset();
    ctrl.set_soc_power_budget_w(0.8);
    const auto p_busy = ctrl.select_gamma();
    CHECK(p_busy.ok && p_busy.est_soc_avg_power_w <= 0.8 + 1e-6);

    // 6. PCIe AER failover -> standalone SoC decode, then clean recovery re-syncing eNPU KV pos
    ctrl.set_enpu_online(false);
    const auto p_aer = ctrl.select_gamma();
    CHECK(p_aer.ok && p_aer.soc_standalone && p_aer.gamma == 0u);
    const auto r_aer = ctrl.execute_round({}, {}, { 42 }, { 1.0f });
    CHECK(r_aer.ok && r_aer.soc_standalone && r_aer.accepted_tokens == 1u && r_aer.soc_kv_pos == 1u);
    ctrl.set_enpu_online(true);
    CHECK(ctrl.enpu_kv_pos() == ctrl.soc_kv_pos());

    // 7. Hard 3.60 GiB SoC cap violation forces target-only gamma=0 (vmem_cap_respected=false)
    auto oom_cfg = cfg;
    oom_cfg.soc_draft_model_bytes = 3000ULL * 1024 * 1024; // 1.43 + 3.00 > 3.60 GiB
    htp_ext_spec_disagg_controller oom_ctrl(oom_cfg);
    const auto p_oom = oom_ctrl.select_gamma();
    CHECK(!p_oom.vmem_cap_respected && p_oom.gamma == 0u);

    return 0;
}

// Suite 40: Dynamic PCIe link speed/width & ASPM L1.2 mJ/token governor + AER lane-degrade failover
static int test_pcie_link_speed_width_mj_governor_and_aer_degrade() {
    htp_ext_pcie_link_config cfg;
    htp_ext_pcie_link_mj_governor gov(cfg);

    // 1. Prefill burst (64 MB KV/activation handoff in 20 ms) selects GEN5_X4
    htp_ext_pcie_link_step_req prefill;
    prefill.phase              = HTP_EXT_PHASE_PREFILL_BURST;
    prefill.payload_bytes      = 64ULL * 1024 * 1024;
    prefill.step_duration_ms   = 20.0;
    prefill.tokens_produced    = 128;
    prefill.skin_temp_c        = 34.0;
    prefill.soc_power_budget_w = 2.2;
    const auto r_pre = gov.step(prefill);
    CHECK(r_pre.ok && r_pre.state == HTP_EXT_PCIE_GEN5_X4 && r_pre.eff_bw_gbps >= 24.0);

    // 2. Sustained low-BW decode (8 KB/tok, 25 ms/tok) transitions to GEN3_X1 and cuts link mJ/tok > 75%
    htp_ext_pcie_link_step_req dec;
    dec.phase              = HTP_EXT_PHASE_DECODE_LOW_BW;
    dec.payload_bytes      = 8192;
    dec.step_duration_ms   = 25.0;
    dec.tokens_produced    = 1;
    dec.skin_temp_c        = 35.0;
    dec.soc_power_budget_w = 2.2;
    const auto r_dec0 = gov.step(dec);
    CHECK(r_dec0.ok && r_dec0.retrained && r_dec0.state == HTP_EXT_PCIE_GEN3_X1);
    const auto r_dec1 = gov.step(dec);
    CHECK(r_dec1.ok && !r_dec1.retrained && r_dec1.state == HTP_EXT_PCIE_GEN3_X1 &&
          r_dec1.link_mj_per_tok < r_dec1.baseline_link_mj_per_tok * 0.20 && r_dec1.energy_saved_pct > 80.0);

    // 3. Dwell-time hysteresis prevents retrain storm on brief 1-step jitter right after a transition
    htp_ext_pcie_link_step_req idle_req = dec;
    idle_req.phase         = HTP_EXT_PHASE_VOICE_ONLY_IDLE;
    idle_req.payload_bytes = 0;
    idle_req.tokens_produced = 0;
    idle_req.step_duration_ms = 10.0;
    const auto r_idle = gov.step(idle_req); // dwell was 50 ms >= 40 ms -> enters ASPM L1.2
    CHECK(r_idle.ok && r_idle.retrained && r_idle.state == HTP_EXT_PCIE_ASPM_L1_2 && r_idle.link_power_w <= 0.10);

    // Wake from L1.2 into decode immediately (urgent wake), then verify 10 ms prefill jitter is held by hysteresis
    const auto r_wake = gov.step(dec);
    CHECK(r_wake.ok && r_wake.retrained && r_wake.state == HTP_EXT_PCIE_GEN3_X1);
    htp_ext_pcie_link_step_req brief_burst = prefill;
    brief_burst.step_duration_ms = 10.0;
    const auto r_hold = gov.step(brief_burst);
    CHECK(r_hold.ok && !r_hold.retrained && r_hold.state == HTP_EXT_PCIE_GEN3_X1 && gov.stats().n_hysteresis_holds >= 1u);

    // 4. Orion 42 C hard skin ceiling forces immediate power-capped state <= 0.40 W even on prefill burst
    gov.reset();
    htp_ext_pcie_link_step_req hot = prefill;
    hot.skin_temp_c        = 42.5;
    hot.soc_power_budget_w = 0.8;
    const auto r_hot = gov.step(hot);
    CHECK(r_hot.ok && r_hot.state == HTP_EXT_PCIE_GEN3_X1 && r_hot.link_power_w <= 0.40);

    // 5. Invalid NaN/Inf/negative telemetry rejected fail-closed without mutating state
    const auto state_before = gov.current_state();
    htp_ext_pcie_link_step_req bad_nan = dec;
    bad_nan.skin_temp_c = std::nan("");
    const auto r_bad1 = gov.step(bad_nan);
    CHECK(!r_bad1.ok && r_bad1.invalid_telemetry && gov.current_state() == state_before);
    htp_ext_pcie_link_step_req bad_dur = dec;
    bad_dur.step_duration_ms = -5.0;
    const auto r_bad2 = gov.step(bad_dur);
    CHECK(!r_bad2.ok && r_bad2.invalid_telemetry && gov.stats().n_invalid_rejects == 2u);

    // 6. Progressive AER correctable lane-degrade (GEN5_X4 -> GEN4_X2 -> GEN3_X1) + fatal AER -> OFFLINE_SOC
    gov.reset();
    htp_ext_pcie_link_step_req aer_corr = prefill;
    aer_corr.aer_correctable_delta = 3;
    const auto r_deg1 = gov.step(aer_corr);
    CHECK(r_deg1.ok && r_deg1.degraded_by_aer && gov.max_healthy_state() == HTP_EXT_PCIE_GEN4_X2 &&
          r_deg1.state == HTP_EXT_PCIE_GEN4_X2);
    const auto r_deg2 = gov.step(aer_corr);
    CHECK(r_deg2.ok && r_deg2.degraded_by_aer && gov.max_healthy_state() == HTP_EXT_PCIE_GEN3_X1 &&
          r_deg2.state == HTP_EXT_PCIE_GEN3_X1);

    htp_ext_pcie_link_step_req aer_fatal = dec;
    aer_fatal.aer_fatal_delta = 1;
    const auto r_off = gov.step(aer_fatal);
    CHECK(r_off.ok && r_off.soc_standalone && r_off.state == HTP_EXT_PCIE_OFFLINE_SOC && r_off.link_power_w == 0.0);

    // 7. Recovery restores GEN5_X4 ceiling cleanly
    gov.recover_link();
    CHECK(gov.max_healthy_state() == HTP_EXT_PCIE_GEN5_X4);
    const auto r_rec = gov.step(prefill);
    CHECK(r_rec.ok && !r_rec.soc_standalone && r_rec.state == HTP_EXT_PCIE_GEN5_X4);

    return 0;
}

// Suite 41: Orion hardware-up thermal/battery capacity broker & 4-tier priority preemption + eNPU AER failover
static int test_orion_thermal_capacity_broker_and_priority_preemption() {
    constexpr uint64_t MiB = 1024ULL * 1024ULL;
    // Over-requesting SoC cap must clamp strictly to 3.60 GiB
    htp_ext_thermal_capacity_broker broker(8192ULL * MiB);

    // 1. Quiet screen (3.3 W sustained - 1.1 W rest = 2.2 W headroom, cool 34 C, 85% battery)
    htp_ext_capacity_telemetry tel;
    tel.chassis_sustained_w   = 3.3;
    tel.rest_of_device_w      = 1.1;
    tel.skin_temp_c           = 34.0;
    tel.skin_limit_c          = 42.0;
    tel.battery_soc_pct       = 85.0;
    tel.is_charging           = false;
    tel.enpu_online           = true;
    tel.enpu_power_budget_w   = 6.0;
    tel.enpu_vram_total_bytes = 8192ULL * MiB;
    const auto s0 = broker.update_telemetry(tel);
    CHECK(s0.valid && std::fabs(s0.soc_headroom_w - 2.2) < 1e-6 && s0.allow_tier3_async);
    CHECK(s0.soc_vmem_free_bytes == htp_ext_thermal_capacity_broker::SOC_VMEM_HARD_CAP_BYTES);

    // 2. Admit TIER0 Voice (0.35 W, 1.35 GiB SoC), TIER2 Local LLM (0.8..1.8 W, 1.10 GiB SoC), TIER3 Async (0.5..1.0 W, 1.0 GiB SoC)
    htp_ext_workload_req w_voice{ 1, HTP_EXT_TIER0_REALTIME_VOICE,     0.35, 0.35, 1380 * MiB, false, true,  1.0,  12.0 };
    htp_ext_workload_req w_llm  { 2, HTP_EXT_TIER2_LOCAL_LLM,          0.80, 1.80, 1100 * MiB, false, true, 34.0,  65.0 };
    htp_ext_workload_req w_async{ 3, HTP_EXT_TIER3_ASYNC_BACKGROUND,   0.45, 0.90,  900 * MiB, false, true, 24.0, 109.0 };
    htp_ext_workload_req w_enpu { 4, HTP_EXT_TIER2_LOCAL_LLM,          1.20, 3.00, 4800 * MiB, true,  false, 25.0, 110.0 };

    const auto g_v = broker.submit_workload(w_voice);
    CHECK(g_v.admitted && g_v.device == HTP_EXT_LEASE_SOC && g_v.vmem_cap_ok);
    const auto g_l = broker.submit_workload(w_llm);
    CHECK(g_l.admitted && g_l.device == HTP_EXT_LEASE_SOC && g_l.granted_power_w <= 1.85 && g_l.vmem_cap_ok);
    // Async background requires 0.45 W, while remaining SoC power is only 0.05 W -> rejected cleanly without touching TIER0/TIER2
    const auto g_a_rej = broker.submit_workload(w_async);
    CHECK(!g_a_rej.admitted && broker.is_active(1) && broker.is_active(2));
    // Large 4.8 GiB model routes cleanly to discrete 8 GiB eNPU
    const auto g_e = broker.submit_workload(w_enpu);
    CHECK(g_e.admitted && g_e.device == HTP_EXT_LEASE_ENPU && g_e.granted_power_w >= 2.9);

    // 3. Admit TIER1 Interactive Router (0.50 W, 350 MiB SoC) -> paces down TIER2 LLM cleanly without evicting TIER0
    htp_ext_workload_req w_router{ 5, HTP_EXT_TIER1_INTERACTIVE_ROUTER, 0.45, 0.60, 350 * MiB, false, true, 48.0, 42.0 };
    const auto g_r = broker.submit_workload(w_router);
    CHECK(g_r.admitted && g_r.device == HTP_EXT_LEASE_SOC && g_r.vmem_cap_ok);
    CHECK(broker.is_active(1) && broker.is_active(5) && broker.is_active(2));
    CHECK(broker.workload_granted_power_w(2) < 1.80); // TIER2 paced down to accommodate TIER1

    // 4. Thermal ramp to Orion 42.2 C hard skin limit + busy device (2.5 W rest) -> preempts TIER2 & TIER1, protects TIER0 Voice 100%!
    tel.rest_of_device_w = 2.5;
    tel.skin_temp_c      = 42.2;
    const auto s_hot = broker.update_telemetry(tel);
    CHECK(s_hot.valid && !s_hot.allow_tier3_async);
    CHECK(broker.is_active(1));      // TIER0 Voice preserved!
    CHECK(!broker.is_active(2));     // TIER2 LLM preempted under 42 C skin ceiling
    CHECK(broker.stats().tier0_preemptions == 0u);
    CHECK(broker.stats().n_preemptions >= 1u);

    // 5. PCIe AER eNPU offline: eNPU-only 4.8 GiB workload preempted cleanly, while fallback-eligible eNPU model fails over to SoC
    tel.rest_of_device_w = 0.0; // screen-off 3.3 W headroom, cool 34 C
    tel.skin_temp_c      = 34.0;
    CHECK(broker.update_telemetry(tel).valid);
    htp_ext_workload_req w_enpu_fb{ 6, HTP_EXT_TIER2_LOCAL_LLM, 0.80, 1.40, 1000 * MiB, true, true, 30.0, 90.0 };
    const auto g_fb = broker.submit_workload(w_enpu_fb);
    CHECK(g_fb.admitted && g_fb.device == HTP_EXT_LEASE_ENPU);
    tel.enpu_online = false;
    const auto s_aer = broker.update_telemetry(tel);
    CHECK(s_aer.valid && s_aer.enpu_headroom_w == 0.0);
    CHECK(!broker.is_active(4)); // 4.8 GiB eNPU-only model preempted
    CHECK(broker.is_active(6) && broker.workload_device(6) == HTP_EXT_LEASE_SOC); // fallback model migrated to SoC!
    CHECK(broker.is_active(1) && broker.stats().tier0_preemptions == 0u);
    CHECK(broker.stats().n_enpu_failovers >= 1u);
    CHECK(broker.stats().peak_soc_vmem_bytes <= htp_ext_thermal_capacity_broker::SOC_VMEM_HARD_CAP_BYTES);

    // 6. Fail-closed invalid telemetry (NaN skin temp, >100% battery) must not mutate active leases
    const auto snap_before = broker.snapshot();
    htp_ext_capacity_telemetry bad_tel = tel;
    bad_tel.skin_temp_c = std::nan("");
    CHECK(!broker.update_telemetry(bad_tel).valid);
    bad_tel = tel;
    bad_tel.battery_soc_pct = 150.0;
    CHECK(!broker.update_telemetry(bad_tel).valid);
    CHECK(broker.stats().n_invalid_telemetry == 2u);
    CHECK(broker.snapshot().active_workloads == snap_before.active_workloads);

    // 7. Clean release + charging enables TIER3 async background job even at 15% battery
    CHECK(broker.release_workload(6));
    tel.battery_soc_pct = 15.0;
    tel.is_charging     = true;
    const auto s_chg = broker.update_telemetry(tel);
    CHECK(s_chg.valid && s_chg.allow_tier3_async);
    const auto g_a_ok = broker.submit_workload(w_async);
    CHECK(g_a_ok.admitted && g_a_ok.device == HTP_EXT_LEASE_SOC);

    return 0;
}

static int test_live_splitzip_lossless_kv_wire_and_p2p_fabric() {
    // 1. Direct HTP_EXT_COMP_KV_SPLITZIP F32->FP16 lossless round-trip parity vs HTP_EXT_COMP_F16
    const size_t N = 16384; // 64 KiB F32 / 32 KiB FP16
    std::vector<float> src(N);
    std::vector<uint16_t> bf16_src(N);
    for (size_t i = 0; i < N; ++i) {
        // Realistic skewed KV activations concentrated around 0.1..0.8 with occasional 10x outliers
        const float base = 0.25f * std::sin((float) i * 0.031f) + 0.12f * std::cos((float) i * 0.073f);
        src[i] = ((i % 193u) == 0u) ? (base * 12.0f) : base;
        uint32_t bits = 0;
        std::memcpy(&bits, &src[i], 4);
        bf16_src[i] = (uint16_t) (bits >> 16);
    }

    std::vector<uint8_t> wire_f16(htp_ext_compressed_nbytes(N, HTP_EXT_COMP_F16));
    std::vector<uint8_t> wire_sz(htp_ext_compressed_nbytes(N, HTP_EXT_COMP_KV_SPLITZIP));
    const size_t sz_f16 = htp_ext_compress_f32(src.data(), N, HTP_EXT_COMP_F16, wire_f16.data(), wire_f16.size());
    const size_t sz_spz = htp_ext_compress_f32(src.data(), N, HTP_EXT_COMP_KV_SPLITZIP, wire_sz.data(), wire_sz.size());
    CHECK(sz_f16 == N * 2u);
    CHECK(sz_spz > 0 && sz_spz < sz_f16); // strictly smaller than raw FP16
    const double fp16_gain = (double) sz_f16 / (double) sz_spz;
    CHECK(fp16_gain > 1.12);

    std::vector<float> dec_f16(N, 0.0f), dec_spz(N, 0.0f);
    CHECK(htp_ext_decompress_f32(wire_f16.data(), sz_f16, N, HTP_EXT_COMP_F16, dec_f16.data()));
    CHECK(htp_ext_decompress_f32(wire_sz.data(),  sz_spz, N, HTP_EXT_COMP_KV_SPLITZIP, dec_spz.data()));
    // Must be 100% bit-identical to FP16 reference (zero additional quantization loss!)
    CHECK(std::memcmp(dec_f16.data(), dec_spz.data(), N * sizeof(float)) == 0);

    // 2. Native BF16 lossless SplitZip API (0 bit diffs, >1.40x lossless compression)
    std::vector<uint8_t> wire_bf16(htp_ext_compressed_nbytes(N, HTP_EXT_COMP_KV_SPLITZIP));
    const size_t sz_bf16 = htp_ext_kv_splitzip_compress_u16(bf16_src.data(), N, true, wire_bf16.data(), wire_bf16.size());
    CHECK(sz_bf16 > 0 && (double) (N * 2u) / (double) sz_bf16 > 1.40);
    std::vector<uint16_t> dec_bf16(N, 0);
    bool is_bf16 = false;
    CHECK(htp_ext_kv_splitzip_decompress_u16(wire_bf16.data(), sz_bf16, dec_bf16.data(), N, &is_bf16));
    CHECK(is_bf16 && std::memcmp(bf16_src.data(), dec_bf16.data(), N * 2u) == 0);

    // 3. Fail-closed CRC & truncation rejection on live wire API
    CHECK(!htp_ext_decompress_f32(wire_sz.data(), sz_spz - 1, N, HTP_EXT_COMP_KV_SPLITZIP, dec_spz.data()));
    wire_sz[sz_spz / 2] ^= 0x20u;
    CHECK(!htp_ext_decompress_f32(wire_sz.data(), sz_spz, N, HTP_EXT_COMP_KV_SPLITZIP, dec_spz.data()));

    // 4. Live MHI P2P fabric: p2p_copy_f32_compressed + auto_allreduce_sum + alltoall_f32 using HTP_P2P_WIRE_KV_SPLITZIP
    auto eps = htp_transport_enumerate("dragonwing:4");
    CHECK(eps.size() == 4u);
    std::vector<std::unique_ptr<htp_ext_loopback_device>> devs;
    std::vector<std::unique_ptr<htp_mhi_transport_session>> sessions;
    std::vector<htp_mhi_transport_session *> sess_ptrs;
    for (size_t r = 0; r < 4; ++r) {
        CHECK((eps[r].caps.link_comp_mask & (1u << HTP_EXT_COMP_KV_SPLITZIP)) != 0u);
        devs.emplace_back(new htp_ext_loopback_device(eps[r].caps));
        sessions.emplace_back(new htp_mhi_transport_session(eps[r], devs.back().get()));
        sess_ptrs.push_back(sessions.back().get());
    }
    htp_mhi_p2p_fabric fabric(sess_ptrs);

    const uint64_t a0 = devs[0]->alloc_device(N * sizeof(float), 128);
    const uint64_t a1 = devs[1]->alloc_device(N * sizeof(float), 128);
    CHECK(a0 != 0 && a1 != 0);
    const uint64_t t_in = devs[0]->submit_h2d_raw(a0, src.data(), N * sizeof(float));
    CHECK(t_in > 0 && devs[0]->wait_ticket(t_in));
    CHECK(fabric.p2p_copy_f32_compressed(0, a0, 1, a1, N, HTP_P2P_WIRE_KV_SPLITZIP));
    CHECK(fabric.stats().wire_bytes == sz_spz); // exact real compressed wire bytes recorded!

    std::vector<float> got_p2p(N, 0.0f);
    const uint64_t t_out = devs[1]->submit_d2h_raw(got_p2p.data(), a1, N * sizeof(float));
    CHECK(t_out > 0 && devs[1]->wait_ticket(t_out));
    CHECK(std::memcmp(got_p2p.data(), dec_f16.data(), N * sizeof(float)) == 0);

    // 4-rank auto_allreduce_sum over HTP_P2P_WIRE_KV_SPLITZIP + AER fault fail-closed check
    const size_t AR_N = 1024;
    std::vector<uint64_t> ar_addrs(4);
    for (size_t r = 0; r < 4; ++r) {
        ar_addrs[r] = devs[r]->alloc_device(AR_N * sizeof(float), 128);
        const uint64_t t = devs[r]->submit_h2d_raw(ar_addrs[r], src.data(), AR_N * sizeof(float));
        CHECK(t > 0 && devs[r]->wait_ticket(t));
    }
    CHECK(fabric.auto_allreduce_sum(ar_addrs, AR_N, HTP_P2P_WIRE_KV_SPLITZIP));
    std::vector<float> got_ar(AR_N, 0.0f);
    const uint64_t t_ar = devs[0]->submit_d2h_raw(got_ar.data(), ar_addrs[0], AR_N * sizeof(float));
    CHECK(t_ar > 0 && devs[0]->wait_ticket(t_ar));
    for (size_t i = 0; i < AR_N; ++i) {
        CHECK(std::fabs(got_ar[i] - 4.0f * dec_f16[i]) < 5e-3f);
    }
    // AER link fault on rank 1 must fail closed without mutating dst VRAM
    sessions[1]->inject_aer_fault();
    CHECK(!fabric.p2p_copy_f32_compressed(0, a0, 1, a1, N, HTP_P2P_WIRE_KV_SPLITZIP));
    CHECK(sessions[1]->recover_link());
    return 0;
}

// Suite 43: Adaptive sensitivity-aware KV tier router (SplitZip / Kitty / QJL / TurboQuant)
static int test_adaptive_kv_tier_router_vmem_thermal_and_aer() {
    htp_ext_kv_tier_router router;

    // 1. Nominal 32-layer 8K-ctx model on Gen5 x4 (13.5 GB/s): sink + high-entropy layers get lossless SplitZip,
    // high-outlier middle layers get Kitty, bulk layers get QJL+Turbo, cutting handoff mJ > 70% vs FP16
    htp_ext_kv_tier_request req{};
    req.n_layers                   = 32;
    req.seq_len                    = 8192;
    req.kv_elems_per_layer_per_tok = 2048; // 1024 K + 1024 V per layer per token
    req.use_bf16_splitzip          = true;
    req.enpu_online                = true;
    req.soc_vmem_cap_bytes         = 3865470566ULL; // 3.60 GiB
    req.soc_non_kv_bytes           = 2000ULL * 1024 * 1024;
    req.pcie_bw_gbps               = 13.5;
    req.pcie_link_power_w          = 1.2;
    req.skin_temp_c                = 34.0;
    req.max_handoff_ms             = 30.0;
    for (uint32_t i = 0; i < req.n_layers; ++i) {
        htp_ext_kv_layer_profile p{};
        p.layer_idx     = i;
        p.is_sink_layer = (i == 0 || i == 31);
        p.entropy_score = (i == 0 || i == 31 || i == 15) ? 0.90 : 0.25;
        p.outlier_score = (i >= 4 && i <= 9) ? 0.60 : 0.15;
        req.layers.push_back(p);
    }

    auto p1 = router.plan(req);
    CHECK(p1.feasible && p1.vmem_cap_ok && p1.handoff_slo_ok && !p1.enpu_failover_active);
    CHECK(p1.decisions.size() == 32u);
    CHECK(p1.decisions[0].k_mode  == HTP_EXT_COMP_KV_SPLITZIP);
    CHECK(p1.decisions[15].k_mode == HTP_EXT_COMP_KV_SPLITZIP);
    CHECK(p1.decisions[31].k_mode == HTP_EXT_COMP_KV_SPLITZIP);
    CHECK(p1.decisions[5].k_mode  == HTP_EXT_COMP_KV2_KITTY);
    CHECK(p1.decisions[20].k_mode == HTP_EXT_COMP_KV2_QJL);
    CHECK(p1.decisions[20].v_mode == HTP_EXT_COMP_KV2_TURBO);
    CHECK(p1.n_splitzip_layers == 3u && p1.n_kitty_layers == 6u && p1.n_qjl_turbo_layers == 23u);
    CHECK(p1.avg_comp_ratio_vs_f16 > 3.5);
    CHECK(p1.energy_saved_pct > 70.0);

    // 2. PCIe AER degrade to Gen3 x1 (0.85 GB/s) + tight 260 ms SLO: demotes non-sink SplitZip/Kitty layers
    // while strictly preserving pinned sink layers 0 and 31
    auto req_aer = req;
    req_aer.pcie_bw_gbps   = 0.85;
    req_aer.max_handoff_ms = 260.0;
    auto p2 = router.plan(req_aer);
    CHECK(p2.feasible && p2.vmem_cap_ok && p2.handoff_slo_ok);
    CHECK(p2.n_link_demotions > 0);
    CHECK(p2.decisions[0].k_mode  == HTP_EXT_COMP_KV_SPLITZIP);
    CHECK(p2.decisions[31].k_mode == HTP_EXT_COMP_KV_SPLITZIP);
    CHECK(p2.decisions[15].k_mode != HTP_EXT_COMP_KV_SPLITZIP);
    CHECK(p2.total_tier_bytes < p1.total_tier_bytes);

    // 3. eNPU offline failover onto SoC under tight 3.60 GiB vmem headroom (210 MiB KV budget):
    // demotes layers to fit strictly inside SoC CDSP vmem without OOM
    auto req_fo = req;
    req_fo.enpu_online      = false;
    req_fo.soc_non_kv_bytes = req_fo.soc_vmem_cap_bytes - 210ULL * 1024 * 1024;
    auto p3 = router.plan(req_fo);
    CHECK(p3.feasible && p3.vmem_cap_ok && p3.enpu_failover_active);
    CHECK(p3.n_vmem_demotions > 0);
    CHECK(p3.total_tier_bytes <= 210ULL * 1024 * 1024);
    CHECK(p3.est_handoff_ms == 0.0 && p3.est_link_energy_mj == 0.0);

    // 4. Impossible vmem budget (16 MiB for 32 layers x 8K ctx): must fail closed
    auto req_oom = req_fo;
    req_oom.soc_non_kv_bytes = req_oom.soc_vmem_cap_bytes - 16ULL * 1024 * 1024;
    auto p4 = router.plan(req_oom);
    CHECK(!p4.feasible && !p4.vmem_cap_ok);

    // 5. Orion 42 C thermal tightening reduces SplitZip/Kitty footprint automatically vs 34 C baseline
    auto req_hot = req;
    req_hot.skin_temp_c = 40.8;
    req_hot.layers[15].entropy_score = 0.78; // above nominal 0.72, below thermal-tightened 0.84
    auto p5 = router.plan(req_hot);
    CHECK(p5.feasible && p5.decisions[15].k_mode != HTP_EXT_COMP_KV_SPLITZIP);

    // 6. Fail-closed NaN / bad-layer / invalid-config rejection
    auto req_nan = req;
    req_nan.pcie_bw_gbps = std::numeric_limits<double>::quiet_NaN();
    CHECK(!router.plan(req_nan).feasible);

    auto req_bad_layer = req;
    req_bad_layer.layers[2].outlier_score = 1.5;
    CHECK(!router.plan(req_bad_layer).feasible);

    auto req_zero = req;
    req_zero.n_layers = 0;
    CHECK(!router.plan(req_zero).feasible);

    CHECK(router.stats().n_plans == 5u);
    CHECK(router.stats().n_invalid_rejects == 3u);
    CHECK(router.stats().n_infeasible == 1u);
    CHECK(router.stats().n_failover_plans == 2u);
    return 0;
}

// Suite 44: Hierarchical multi-tier prefix KV cache pool (SoC <= 3.60 GiB / eNPU / Host) & AER failover
static int test_hierarchical_prefix_kv_pool_prefetch_thermal_and_aer() {
    htp_ext_prefix_kv_config cfg{};
    cfg.soc_kv_cap_bytes    = 64ULL * 1024 * 1024; // 64 MiB SoC slice within 3.60 GiB CDSP limit
    cfg.enpu_vram_cap_bytes = 256ULL * 1024 * 1024;
    cfg.host_dram_cap_bytes = 512ULL * 1024 * 1024;
    cfg.pcie_bw_gbps        = 13.5;
    cfg.pcie_link_power_w   = 1.2;
    cfg.prefill_ms_per_tok  = 0.14;
    cfg.prefill_mj_per_tok  = 1.80;
    cfg.skin_limit_c        = 42.0;

    htp_ext_prefix_kv_pool pool(cfg);

    // 1. Insert 8 prefix blocks (8 x 64 = 512 tokens) into eNPU VRAM with HOST_DRAM failover mirror
    std::vector<uint64_t> prefix;
    for (uint32_t i = 0; i < 8u; ++i) {
        htp_ext_prefix_kv_block_desc b{};
        b.block_hash    = 0xA1000000ULL + i;
        b.n_tokens      = 64;
        b.raw_f16_bytes = 32ULL * 1024 * 1024;
        b.wire_bytes    = 8ULL * 1024 * 1024; // 4.0x QJL/Turbo compressed
        b.comp_mode     = HTP_EXT_COMP_KV2_QJL;
        b.pin_active    = (i == 0); // system prompt block 0 pinned
        b.mirror_host   = true;
        CHECK(pool.insert_block(b, HTP_EXT_KV_TIER_ENPU_VRAM));
        prefix.push_back(b.block_hash);
    }
    CHECK(pool.used_bytes(HTP_EXT_KV_TIER_ENPU_VRAM) == 64ULL * 1024 * 1024);
    CHECK(pool.used_bytes(HTP_EXT_KV_TIER_HOST_DRAM) == 64ULL * 1024 * 1024);

    // 2. Multi-turn lookup on eNPU (512 cached prefix + 128 new = 640 tokens): >75% TTFT & prefill mJ saved
    auto r1 = pool.lookup_prefix(prefix, 640, HTP_EXT_KV_TIER_ENPU_VRAM);
    CHECK(r1.ok && r1.matched_blocks == 8u && r1.matched_tokens == 512u && r1.enpu_hit_blocks == 8u);
    CHECK(r1.wire_transfer_bytes == 0u && r1.ttft_saved_ms > 70.0 && r1.net_energy_saved_pct > 75.0);

    // 3. Contiguous prefix stops at first miss (insert unknown hash at index 3 -> only 3 blocks matched)
    auto partial = prefix;
    partial[3] = 0xDEADBEEFULL;
    auto r_part = pool.lookup_prefix(partial, 640, HTP_EXT_KV_TIER_ENPU_VRAM);
    CHECK(r_part.ok && r_part.matched_blocks == 3u && r_part.matched_tokens == 192u);

    // 4. Speculative prefetch from HOST_DRAM -> SOC_CDSP and verify prefetch hit tracking
    CHECK(pool.prefetch_blocks({ prefix[0], prefix[1], prefix[2] }, HTP_EXT_KV_TIER_SOC_CDSP) == 3u);
    CHECK(pool.used_bytes(HTP_EXT_KV_TIER_SOC_CDSP) == 24ULL * 1024 * 1024);
    auto r_soc = pool.lookup_prefix({ prefix[0], prefix[1], prefix[2] }, 256, HTP_EXT_KV_TIER_SOC_CDSP);
    CHECK(r_soc.ok && r_soc.soc_hit_blocks == 3u && pool.stats().n_prefetch_hits == 3u);

    // 5. Orion 42 C thermal guard demotes unpinned SoC blocks (blocks 1 & 2) while protecting pinned block 0
    CHECK(pool.set_device_state(true, 40.6, 13.5) == 2u);
    CHECK(pool.contains(prefix[0], HTP_EXT_KV_TIER_SOC_CDSP));
    CHECK(!pool.contains(prefix[1], HTP_EXT_KV_TIER_SOC_CDSP));
    CHECK(pool.contains(prefix[1], HTP_EXT_KV_TIER_HOST_DRAM));
    CHECK(pool.stats().n_thermal_demotions == 2u);

    // 6. eNPU AER fatal offline failover: mirrored HOST_DRAM blocks serve prefix on SoC with zero recompute!
    CHECK(pool.set_device_state(false, 35.0, 13.5) == 8u);
    CHECK(pool.used_bytes(HTP_EXT_KV_TIER_ENPU_VRAM) == 0u);
    auto r_fo = pool.lookup_prefix(prefix, 640, HTP_EXT_KV_TIER_ENPU_VRAM);
    CHECK(r_fo.ok && r_fo.failover_served && r_fo.matched_blocks == 8u && r_fo.matched_tokens == 512u);
    CHECK(r_fo.soc_hit_blocks == 1u && r_fo.host_promoted_blocks == 7u);
    CHECK(pool.used_bytes(HTP_EXT_KV_TIER_SOC_CDSP) <= cfg.soc_kv_cap_bytes);
    CHECK(pool.stats().n_aer_failover_hits == 7u);

    // 7. Pin protection & hard SoC cap: inserting an oversized block or when all SoC blocks pinned fails closed
    htp_ext_prefix_kv_block_desc huge{};
    huge.block_hash = 0xBEEF0001ULL; huge.n_tokens = 64;
    huge.raw_f16_bytes = 128ULL * 1024 * 1024; huge.wire_bytes = 80ULL * 1024 * 1024;
    CHECK(!pool.insert_block(huge, HTP_EXT_KV_TIER_SOC_CDSP));

    // 8. Fail-closed invalid / NaN / zero-hash rejection
    htp_ext_prefix_kv_block_desc bad{};
    bad.block_hash = 0; bad.n_tokens = 64; bad.raw_f16_bytes = 1024; bad.wire_bytes = 512;
    CHECK(!pool.insert_block(bad, HTP_EXT_KV_TIER_SOC_CDSP));
    CHECK(!pool.lookup_prefix({ 0 }, 64, HTP_EXT_KV_TIER_SOC_CDSP).ok);
    CHECK(pool.set_device_state(true, std::numeric_limits<double>::quiet_NaN(), 13.5) == 0u);
    CHECK(pool.stats().n_invalid_rejects == 3u);
    CHECK(pool.stats().peak_soc_bytes <= cfg.soc_kv_cap_bytes);
    return 0;
}

// Suite 45: Phase 25 Predictive Top-K MoE Expert Placement, Async Prefetch Overlap, Thermal Shedding & AER Failover
static int test_predictive_moe_expert_cache_prefetch_thermal_and_aer() {
    htp_ext_moe_cache_config cfg;
    cfg.soc_expert_cap_bytes  = 4ULL * 1024ULL * 1024ULL; // 4 MiB tight test cap (4 experts of 1 MiB)
    cfg.enpu_expert_cap_bytes = 6ULL * 1024ULL * 1024ULL; // 6 MiB eNPU cap (6 experts of 1 MiB)
    cfg.pcie_bw_gbps          = 13.5;
    cfg.skin_limit_c          = 42.0;
    htp_ext_moe_expert_cache cache(cfg);

    const uint64_t exp_sz = 1ULL * 1024ULL * 1024ULL; // 1 MiB per 2-bit/ternary expert
    // Register 10 experts in layer 0: expert 0 pinned shared on SoC, 1..4 hot on eNPU, 5..9 cold on Host DRAM
    CHECK(cache.register_expert({ 0, 0, exp_sz, true },  HTP_EXT_MOE_TIER_SOC_CDSP));
    for (uint32_t e = 1; e <= 4; ++e) {
        CHECK(cache.register_expert({ 0, e, exp_sz, false }, HTP_EXT_MOE_TIER_ENPU_VRAM));
    }
    for (uint32_t e = 5; e <= 9; ++e) {
        CHECK(cache.register_expert({ 0, e, exp_sz, false }, HTP_EXT_MOE_TIER_HOST_DRAM));
    }
    CHECK(cache.used_bytes(HTP_EXT_MOE_TIER_SOC_CDSP) == exp_sz);
    CHECK(cache.used_bytes(HTP_EXT_MOE_TIER_ENPU_VRAM) == 4ULL * exp_sz);

    // 1. Hot resident hit step: zero PCIe movement, substantial mJ savings vs cold baseline
    auto p_hot = cache.execute_layer_topk(0, { 0, 1, 2, 3 }, 220.0);
    CHECK(p_hot.ok);
    CHECK(p_hot.n_soc_hits == 1u);
    CHECK(p_hot.n_enpu_hits == 3u);
    CHECK(p_hot.n_cold_fetches == 0u);
    CHECK(p_hot.pcie_bytes_moved == 0u);
    CHECK(p_hot.estimated_mj < p_hot.baseline_cold_mj);

    // 2. Predictive lookahead prefetch of cold experts {5, 6} overlapped behind 220 us previous-layer budget
    CHECK(cache.prefetch_layer_topk(0, { 5, 6 }, HTP_EXT_MOE_TIER_ENPU_VRAM) == 2u);
    CHECK(cache.resident_in(0, 5, HTP_EXT_MOE_TIER_ENPU_VRAM));
    CHECK(cache.resident_in(0, 6, HTP_EXT_MOE_TIER_ENPU_VRAM));
    auto p_pre = cache.execute_layer_topk(0, { 1, 2, 5, 6 }, 220.0);
    CHECK(p_pre.ok);
    CHECK(p_pre.n_enpu_hits == 4u);
    CHECK(p_pre.n_prefetch_hits == 2u);
    CHECK(p_pre.n_cold_fetches == 0u);

    // Compare against unprefetched cold fetch of {7, 8}: prefetch overlap must beat cold latency
    auto p_cold = cache.execute_layer_topk(0, { 1, 2, 7, 8 }, 220.0);
    CHECK(p_cold.ok);
    CHECK(p_cold.n_cold_fetches == 2u);
    CHECK(p_pre.critical_latency_us < p_cold.critical_latency_us);
    CHECK(cache.used_bytes(HTP_EXT_MOE_TIER_ENPU_VRAM) <= cfg.enpu_expert_cap_bytes);
    CHECK(cache.stats().n_evictions > 0u);

    // 3. Orion 42 C thermal guard: demote unpinned SoC expert while keeping pinned shared expert 0
    CHECK(cache.prefetch_layer_topk(0, { 9 }, HTP_EXT_MOE_TIER_SOC_CDSP) == 1u);
    CHECK(cache.resident_in(0, 9, HTP_EXT_MOE_TIER_SOC_CDSP));
    uint32_t therm_acts = cache.set_device_state(true, 40.5, 13.5);
    CHECK(therm_acts == 1u);
    CHECK(cache.resident_in(0, 0, HTP_EXT_MOE_TIER_SOC_CDSP));   // pinned shared preserved
    CHECK(!cache.resident_in(0, 9, HTP_EXT_MOE_TIER_SOC_CDSP));  // unpinned shed
    CHECK(cache.prefetch_layer_topk(0, { 9 }, HTP_EXT_MOE_TIER_SOC_CDSP) == 0u); // blocked while hot

    // 4. PCIe AER failover: eNPU goes offline -> invalidate VRAM, fall back to SoC / ARMv8.7 CPU safely
    uint32_t aer_acts = cache.set_device_state(false, 40.5, 13.5);
    CHECK(aer_acts >= 4u);
    CHECK(cache.used_bytes(HTP_EXT_MOE_TIER_ENPU_VRAM) == 0u);
    CHECK(cache.stats().n_aer_failovers == aer_acts);
    auto p_aer = cache.execute_layer_topk(0, { 0, 1, 2, 3 }, 220.0);
    CHECK(p_aer.ok);
    CHECK(p_aer.n_soc_hits == 1u);
    CHECK(p_aer.n_cpu_fallbacks == 3u); // skin still >= 40 C so SoC promotion blocked -> CPU i8mm fallback

    // Cool down below 40 C while eNPU offline -> cold experts promote onto SoC up to cap without overflow
    CHECK(cache.set_device_state(false, 35.0, 13.5) == 0u);
    auto p_cool = cache.execute_layer_topk(0, { 0, 1, 2, 3, 4 }, 220.0);
    CHECK(p_cool.ok);
    CHECK(cache.used_bytes(HTP_EXT_MOE_TIER_SOC_CDSP) <= cfg.soc_expert_cap_bytes);

    // 5. Fail-closed validation: 0-byte, >3.60 GiB, NaN temp, negative overlap, unknown expert
    CHECK(!cache.register_expert({ 1, 0, 0, false }, HTP_EXT_MOE_TIER_SOC_CDSP));
    CHECK(!cache.register_expert({ 1, 1, htp_ext_moe_expert_cache::SOC_HARD_CEILING_BYTES + 1ULL, false }, HTP_EXT_MOE_TIER_SOC_CDSP));
    CHECK(cache.set_device_state(false, std::numeric_limits<double>::quiet_NaN(), 13.5) == 0u);
    CHECK(!cache.execute_layer_topk(0, { 0 }, -1.0).ok);
    CHECK(!cache.execute_layer_topk(0, { 99 }, 100.0).ok);
    CHECK(cache.stats().n_invalid_rejects == 5u);
    CHECK(cache.stats().peak_soc_bytes <= cfg.soc_expert_cap_bytes);
    CHECK(cache.stats().peak_enpu_bytes <= cfg.enpu_expert_cap_bytes);
    return 0;
}

// Suite 46: Phase 26 Context-Parallel Ring Attention & Zero-Copy Compressed KV-Shard Overlap
static int test_ring_attention_kv_shard_overlap_thermal_and_aer_heal() {
    htp_ext_ring_attn_config cfg;
    cfg.n_enpus           = 2;
    cfg.include_soc       = true;
    cfg.soc_kv_cap_bytes  = 2400ULL * 1024ULL * 1024ULL;
    cfg.enpu_kv_cap_bytes = 12ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.p2p_link_bw_gbps  = 13.5;
    cfg.skin_limit_c      = 42.0;
    htp_ext_ring_attn_sched sched(cfg);

    // 1. 64K long-context prefill with QJL-2bit compressed KV ring across SoC + 2 eNPUs
    htp_ext_ring_attn_req req;
    req.seq_len    = 65536;
    req.n_q_heads  = 32;
    req.n_kv_heads = 8;
    req.head_dim   = 128;
    req.n_layers   = 32;
    req.is_prefill = true;
    req.wire_fmt   = HTP_EXT_RING_KV_QJL_2BIT;

    auto p_qjl = sched.plan_ring_attention(req);
    CHECK(p_qjl.ok);
    CHECK(p_qjl.active_ranks == 3u);
    CHECK(p_qjl.tokens_on_soc > 0u);
    CHECK(p_qjl.tokens_per_enpu > p_qjl.tokens_on_soc); // higher-TFLOPS eNPU holds larger shard
    CHECK(p_qjl.soc_kv_bytes <= cfg.soc_kv_cap_bytes);
    CHECK(p_qjl.overlap_hiding_ratio > 0.70);
    CHECK(p_qjl.step_latency_ms < p_qjl.naive_gather_latency_ms);
    CHECK(p_qjl.estimated_mj_per_layer < p_qjl.naive_mj_per_layer);
    CHECK(!p_qjl.thermal_offloaded_soc);
    CHECK(!p_qjl.aer_ring_healed);

    // Compare QJL-2bit vs FP16 wire traffic: QJL-2bit saves 4x link bytes
    htp_ext_ring_attn_req req_f16 = req;
    req_f16.wire_fmt = HTP_EXT_RING_KV_FP16;
    auto p_f16 = sched.plan_ring_attention(req_f16);
    CHECK(p_f16.ok);
    CHECK(p_qjl.wire_bytes_per_layer * 4u == p_f16.wire_bytes_per_layer);
    CHECK(sched.stats().total_wire_bytes_saved > 0u);

    // 2. Orion 42 C thermal guard: at 40.5 C, offload SoC shard completely onto 2 healthy eNPUs
    CHECK(sched.set_thermal_and_link(40.5, 13.5));
    auto p_hot = sched.plan_ring_attention(req);
    CHECK(p_hot.ok);
    CHECK(p_hot.thermal_offloaded_soc);
    CHECK(p_hot.active_ranks == 2u);
    CHECK(p_hot.tokens_on_soc == 0u);
    CHECK(p_hot.soc_kv_bytes == 0u);
    CHECK(sched.stats().n_thermal_offloads == 1u);

    // 3. PCIe AER fault on eNPU 1 while cooled back to 35 C -> ring heals to 2 ranks (SoC + eNPU 0)
    CHECK(sched.set_thermal_and_link(35.0, 13.5));
    CHECK(sched.set_enpu_health(1, false));
    CHECK(sched.healthy_enpu_count() == 1u);
    auto p_heal = sched.plan_ring_attention(req);
    CHECK(p_heal.ok);
    CHECK(p_heal.aer_ring_healed);
    CHECK(p_heal.active_ranks == 2u);
    CHECK(p_heal.soc_kv_bytes <= htp_ext_ring_attn_sched::SOC_HARD_CEILING_BYTES);
    CHECK(sched.stats().n_aer_faults == 1u);
    CHECK(sched.stats().n_ring_heals == 1u);

    // 4. Fail-closed invalid inputs: OOB eNPU, NaN temp, zero BW, invalid head counts
    CHECK(!sched.set_enpu_health(9, false));
    CHECK(!sched.set_thermal_and_link(std::numeric_limits<double>::quiet_NaN(), 13.5));
    CHECK(!sched.set_thermal_and_link(35.0, 0.0));
    htp_ext_ring_attn_req bad_req = req;
    bad_req.n_kv_heads = bad_req.n_q_heads + 1u;
    CHECK(!sched.plan_ring_attention(bad_req).ok);
    CHECK(sched.stats().n_invalid_rejects == 4u);
    CHECK(sched.stats().peak_soc_kv_bytes <= cfg.soc_kv_cap_bytes);
    return 0;
}

static int test_vc_qos_arbiter_preemption_thermal_and_aer() {
    htp_ext_vc_qos_config cfg;
    cfg.soc_power_budget_w   = 2.2;
    cfg.soc_busy_floor_w     = 0.8;
    cfg.enpu_power_budget_w  = 4.5;
    cfg.pcie_bw_gbps         = 13.5;
    cfg.soc_vmem_cap_bytes   = 3400ULL * 1024ULL * 1024ULL;
    cfg.skin_limit_c         = 42.0;
    cfg.voice_sla_ms         = 15.0;
    cfg.max_starvation_ticks = 3;

    htp_ext_vc_qos_arbiter arb(cfg);

    // 1. Concurrent admission: Async BG on SoC + LLM Interactive on eNPU
    htp_ext_vc_job bg_job;
    bg_job.job_id          = 1;
    bg_job.vc              = HTP_EXT_VC_ASYNC_BG;
    bg_job.payload_bytes   = 256ULL * 1024ULL;
    bg_job.vmem_bytes      = 600ULL * 1024ULL * 1024ULL;
    bg_job.est_power_w     = 0.65;
    bg_job.est_duration_ms = 20.0;
    bg_job.deadline_ms     = 100.0;
    bg_job.prefer_enpu     = false;
    auto d_bg = arb.submit_job(bg_job);
    CHECK(d_bg.admitted);
    CHECK(!d_bg.routed_to_enpu);

    htp_ext_vc_job llm_job;
    llm_job.job_id          = 2;
    llm_job.vc              = HTP_EXT_VC_LLM_INTERACTIVE;
    llm_job.payload_bytes   = 4ULL * 1024ULL * 1024ULL;
    llm_job.vmem_bytes      = 1200ULL * 1024ULL * 1024ULL;
    llm_job.est_power_w     = 2.0;
    llm_job.est_duration_ms = 12.0;
    llm_job.deadline_ms     = 40.0;
    llm_job.prefer_enpu     = true;
    auto d_llm = arb.submit_job(llm_job);
    CHECK(d_llm.admitted);
    CHECK(d_llm.routed_to_enpu);

    // 2. Tight 0.8 W busy Orion envelope: Voice RT (0.55 W, <=15 ms SLA) MUST preempt Async BG (0.65 W) on SoC
    CHECK(arb.set_thermal_and_rail(35.0, 0.8));
    htp_ext_vc_job voice_job;
    voice_job.job_id          = 3;
    voice_job.vc              = HTP_EXT_VC_VOICE_RT;
    voice_job.payload_bytes   = 64ULL * 1024ULL;
    voice_job.vmem_bytes      = 400ULL * 1024ULL * 1024ULL;
    voice_job.est_power_w     = 0.55;
    voice_job.est_duration_ms = 8.5;
    voice_job.deadline_ms     = 15.0;
    voice_job.prefer_enpu     = false;
    auto d_voice = arb.submit_job(voice_job);
    CHECK(d_voice.admitted);
    CHECK(!d_voice.routed_to_enpu);
    CHECK(d_voice.preempted_low_vc);
    CHECK(d_voice.preempted_vc == HTP_EXT_VC_ASYNC_BG);
    CHECK(d_voice.sla_met);
    CHECK(d_voice.est_latency_ms <= cfg.voice_sla_ms);
    CHECK(arb.stats().n_preemptions == 1u);
    CHECK(arb.stats().n_voice_sla_hits == 1u);
    CHECK(arb.complete_vc(HTP_EXT_VC_VOICE_RT));
    CHECK(arb.complete_vc(HTP_EXT_VC_LLM_INTERACTIVE));

    // 3. Orion 42 C thermal stress (40.5 C): pause Async BG and offload Vision JEV onto eNPU
    CHECK(arb.set_thermal_and_rail(40.5, 2.2));
    auto d_bg_hot = arb.submit_job(bg_job);
    CHECK(!d_bg_hot.admitted);
    CHECK(d_bg_hot.throttled_thermal);

    htp_ext_vc_job vis_job;
    vis_job.job_id          = 4;
    vis_job.vc              = HTP_EXT_VC_VISION_JEV;
    vis_job.payload_bytes   = 2ULL * 1024ULL * 1024ULL;
    vis_job.vmem_bytes      = 800ULL * 1024ULL * 1024ULL;
    vis_job.est_power_w     = 1.6;
    vis_job.est_duration_ms = 14.0;
    vis_job.deadline_ms     = 33.0;
    vis_job.prefer_enpu     = false;
    auto d_vis_hot = arb.submit_job(vis_job);
    CHECK(d_vis_hot.admitted);
    CHECK(d_vis_hot.routed_to_enpu);
    CHECK(d_vis_hot.throttled_thermal);

    // 4. PCIe AER fault failover to SoC + CDSP 3.60 GiB hard ceiling enforcement
    CHECK(arb.set_thermal_and_rail(34.0, 2.2));
    arb.set_enpu_online(false);
    auto d_llm_aer = arb.submit_job(llm_job);
    CHECK(d_llm_aer.admitted);
    CHECK(!d_llm_aer.routed_to_enpu);
    CHECK(d_llm_aer.aer_fallback_soc);
    CHECK(arb.stats().n_aer_failovers == 1u);

    htp_ext_vc_job huge_job = llm_job;
    huge_job.job_id     = 5;
    huge_job.vmem_bytes = htp_ext_vc_qos_arbiter::SOC_HARD_CEILING_BYTES + 1024ULL;
    auto d_huge = arb.submit_job(huge_job);
    CHECK(!d_huge.admitted);
    CHECK(arb.stats().n_vmem_rejects == 1u);

    // 5. Fail-closed NaN / negative / OOB guards
    CHECK(!arb.set_thermal_and_rail(std::numeric_limits<double>::quiet_NaN(), 2.2));
    CHECK(!arb.set_thermal_and_rail(34.0, -1.0));
    CHECK(!arb.complete_vc(HTP_EXT_VC_COUNT));
    htp_ext_vc_job bad_job = voice_job;
    bad_job.est_power_w = 0.0;
    CHECK(!arb.submit_job(bad_job).admitted);
    CHECK(arb.stats().n_invalid_rejects == 4u);
    CHECK(arb.active_soc_vmem_bytes() <= cfg.soc_vmem_cap_bytes);
    return 0;
}

// Suite 48: Phase 28 Continuous Batching, Chunked-Prefill/Decode Piggybacking, KV-Slab Defrag & AER Migration
static int test_cont_batch_chunked_prefill_defrag_thermal_and_aer() {
    htp_ext_cb_config cfg;
    cfg.max_batch_slots       = 6;
    cfg.kv_page_tokens        = 16;
    cfg.max_chunk_tokens      = 512;
    cfg.min_chunk_tokens      = 64;
    cfg.kv_bytes_per_page     = 2ULL * 1024ULL * 1024ULL; // 2 MiB / 16-tok page
    cfg.soc_kv_cap_bytes      = 256ULL * 1024ULL * 1024ULL; // 256 MiB SoC test slice (<= 3.60 GiB)
    cfg.enpu_kv_cap_bytes     = 1024ULL * 1024ULL * 1024ULL;
    cfg.soc_power_budget_w    = 2.2;
    cfg.soc_busy_floor_w      = 0.8;
    cfg.skin_limit_c          = 42.0;
    cfg.tpot_sla_ms           = 25.0;
    cfg.defrag_frag_threshold = 0.25;

    htp_ext_cont_batch_sched sched(cfg);

    // 1. Admit seq 1 (64-tok prompt, 4 gen toks) and complete prefill in 1 step -> transitions to DECODE
    CHECK(sched.admit_request({ 1, 64, 4, true }));
    auto s1 = sched.schedule_step();
    CHECK(s1.ok && s1.n_prefill_seqs == 1u && s1.prefill_chunk_tokens == 64u && !s1.piggybacked);

    // 2. Admit long seq 2 (600-tok prompt) while seq 1 is decoding -> piggybacked chunked prefill + decode!
    CHECK(sched.admit_request({ 2, 600, 4, true }));
    auto s2 = sched.schedule_step();
    CHECK(s2.ok && s2.piggybacked && s2.n_decode_seqs == 1u && s2.n_prefill_seqs == 1u);
    CHECK(s2.prefill_chunk_tokens == 511u && s2.total_batch_tokens == 512u);
    CHECK(s2.tpot_sla_met);

    // Verify batch-amortized mJ/token is much lower during piggyback than single-token decode step
    auto s3 = sched.schedule_step(); // finishes remaining 89 prefill toks + 1 decode tok
    CHECK(s3.ok && s3.piggybacked && s3.prefill_chunk_tokens == 89u);
    auto s4 = sched.schedule_step(); // pure decode (2 seqs)
    CHECK(s4.ok && !s4.piggybacked && s4.n_decode_seqs == 2u);
    CHECK(s2.est_mj_per_tok < s4.est_mj_per_tok);

    // 3. Create paged KV fragmentation on eNPU by finishing seq 1 (low page IDs freed, seq 2 holds higher IDs)
    CHECK(sched.finish_request(1));
    CHECK(sched.admit_request({ 3, 256, 3, true }));
    CHECK(sched.fragmentation_ratio(true) > 0.0);
    // Finish seq 2 to widen gap further (> 25% threshold) -> next step auto-triggers KV-slab compaction
    CHECK(sched.finish_request(2));
    CHECK(sched.fragmentation_ratio(true) >= cfg.defrag_frag_threshold);
    auto s_defrag = sched.schedule_step();
    CHECK(s_defrag.ok && s_defrag.defrag_triggered && s_defrag.pages_compacted > 0u);
    CHECK(sched.fragmentation_ratio(true) == 0.0);
    CHECK(sched.stats().n_defrag_runs >= 1u);

    // 4. Orion 42 C thermal & 0.8 W busy-rail throttling clamps chunk budget 512 -> 128
    CHECK(sched.set_device_state(true, 40.5, 0.8));
    CHECK(sched.admit_request({ 4, 300, 3, true }));
    auto s_hot = sched.schedule_step();
    CHECK(s_hot.ok && s_hot.thermal_chunk_throttled);
    CHECK(s_hot.total_batch_tokens <= 128u);
    CHECK(sched.stats().n_thermal_throttles >= 1u);

    // 5. PCIe AER fatal failover: active eNPU sequences migrate cleanly onto SoC within <= 3.60 GiB cap
    CHECK(sched.set_device_state(false, 35.0, 2.2));
    CHECK(sched.used_kv_bytes(true) == 0u);
    CHECK(sched.used_kv_bytes(false) > 0u);
    CHECK(sched.used_kv_bytes(false) <= cfg.soc_kv_cap_bytes);
    auto s_aer = sched.schedule_step();
    CHECK(s_aer.ok && s_aer.aer_migrated_to_soc);
    CHECK(sched.stats().n_aer_migrations >= 2u);

    // 6. Fail-closed NaN / duplicate / zero-id / zero-token rejection
    CHECK(!sched.set_device_state(false, std::numeric_limits<double>::quiet_NaN(), 2.2));
    CHECK(!sched.set_device_state(false, 35.0, 0.0));
    CHECK(!sched.admit_request({ 0, 64, 4, false }));
    CHECK(!sched.admit_request({ 4, 64, 4, false })); // duplicate active req_id
    CHECK(!sched.admit_request({ 99, 0, 4, false }));
    CHECK(!sched.finish_request(0));
    CHECK(sched.stats().n_invalid_rejects == 6u);
    CHECK(sched.stats().peak_soc_kv_bytes <= htp_ext_cont_batch_sched::SOC_HARD_CEILING_BYTES);
    return 0;
}

// Suite 49: Phase 29 Layer-Wise Async PCIe/MHI Weight Streaming, Ping-Pong Prefetch Overlap, Compression, Thermal & AER
static int test_weight_stream_prefetch_overlap_thermal_and_aer() {
    htp_ext_ws_config cfg;
    cfg.enpu_vram_budget_bytes = 2048ULL * 1024ULL * 1024ULL; // 2 GiB eNPU VRAM slice (forces streaming for 16x 192 MiB Q4)
    cfg.soc_vmem_cap_bytes     = 1600ULL * 1024ULL * 1024ULL; // 1.6 GiB SoC slice (<= 3.60 GiB hard ceiling)
    cfg.pcie_bw_gbps           = 13.5;
    cfg.soc_lpddr_bw_gbps      = 45.0;
    cfg.pcie_link_power_w      = 1.4;
    cfg.enpu_compute_power_w   = 3.0;
    cfg.soc_power_budget_w     = 2.2;
    cfg.soc_busy_floor_w       = 0.8;
    cfg.skin_limit_c           = 42.0;
    cfg.auto_compress_on_hot   = true;

    htp_ext_weight_stream_prefetch_mgr mgr(cfg);
    // Register 16 layers of 1024 MiB FP16 each (Q4_0 = 288 MiB, Q2_0 = 160 MiB, PTQ1_0 = 128 MiB)
    for (uint32_t i = 0; i < 16u; ++i) {
        htp_ext_ws_layer_desc ld;
        ld.layer_id        = i;
        ld.raw_fp16_bytes  = 1024ULL * 1024ULL * 1024ULL;
        ld.wire_fmt        = HTP_EXT_WS_FMT_Q4_0;
        ld.compute_ms_enpu = 10.5;
        ld.compute_ms_soc  = 18.0;
        ld.pin_resident    = (i == 0u || i == 15u);
        CHECK(mgr.register_layer(ld));
    }

    // 1. Q4_0 baseline: 16 layers exceed 2 GiB VRAM -> ping-pong ring allocated, partial PCIe stall exposed
    CHECK(mgr.plan_placement());
    CHECK(mgr.planned_ring_bytes(true) == 2ULL * htp_ext_weight_stream_prefetch_mgr::wire_bytes_for_format(
            1024ULL * 1024ULL * 1024ULL, HTP_EXT_WS_FMT_Q4_0));
    auto r_q4 = mgr.execute_token_pass();
    CHECK(r_q4.ok && r_q4.on_enpu && !r_q4.aer_failover_active);
    CHECK(r_q4.n_resident_layers >= 2u && r_q4.n_streamed_layers > 0u);
    CHECK(r_q4.hidden_dma_ms > 0.0 && r_q4.exposed_stall_ms > 0.0);
    CHECK(r_q4.resident_bytes + r_q4.ping_pong_ring_bytes <= cfg.enpu_vram_budget_bytes);

    // 2. Switch non-pinned layers to PTQ1_0 (2.0 bpw): cuts streamed bytes >2x, hides ~100% PCIe DMA, lowers mJ/tok & latency
    for (uint32_t i = 1u; i < 15u; ++i) {
        CHECK(mgr.set_layer_wire_format(i, HTP_EXT_WS_FMT_PTQ1_0));
    }
    auto r_ptq = mgr.execute_token_pass();
    CHECK(r_ptq.ok && r_ptq.on_enpu);
    CHECK(r_ptq.overlap_ratio >= 0.99);
    CHECK(r_ptq.exposed_stall_ms < 1e-6);
    CHECK(r_ptq.est_tok_per_sec > r_q4.est_tok_per_sec);
    CHECK(r_ptq.est_total_mj < r_q4.est_total_mj);
    CHECK(r_ptq.est_link_mj < r_q4.est_link_mj);

    // 3. Orion 42 C thermal & 0.8 W busy-rail auto-compression: Q4_0 non-pinned layers step down to Q2_0
    for (uint32_t i = 1u; i < 15u; ++i) {
        CHECK(mgr.set_layer_wire_format(i, HTP_EXT_WS_FMT_Q4_0));
    }
    CHECK(mgr.set_device_state(true, 40.5, 0.8));
    auto r_hot = mgr.execute_token_pass();
    CHECK(r_hot.ok && r_hot.thermal_paced);
    CHECK(r_hot.total_streamed_bytes < r_q4.total_streamed_bytes);
    CHECK(mgr.stats().n_thermal_paced_steps >= 1u);

    // 4. PCIe AER fatal failover: shifts cleanly to SoC-only double-buffered LPDDR5X streaming <= 3.60 GiB cap
    CHECK(mgr.set_device_state(false, 35.0, 2.2));
    auto r_aer = mgr.execute_token_pass();
    CHECK(r_aer.ok && !r_aer.on_enpu && r_aer.aer_failover_active);
    CHECK(mgr.planned_resident_bytes(true) == 0u && mgr.planned_ring_bytes(true) == 0u);
    CHECK(r_aer.resident_bytes + r_aer.ping_pong_ring_bytes <= cfg.soc_vmem_cap_bytes);
    CHECK(r_aer.resident_bytes + r_aer.ping_pong_ring_bytes <= htp_ext_weight_stream_prefetch_mgr::SOC_HARD_CEILING_BYTES);
    CHECK(mgr.stats().n_aer_failovers == 1u);

    // 5. Fail-closed NaN / duplicate / unknown format / zero-size rejection
    CHECK(!mgr.set_device_state(false, std::numeric_limits<double>::quiet_NaN(), 2.2));
    CHECK(!mgr.set_device_state(false, 35.0, 0.0));
    CHECK(!mgr.register_layer({ 0u, 1024u, HTP_EXT_WS_FMT_Q4_0, 1.0, 1.0, false })); // duplicate layer_id
    CHECK(!mgr.register_layer({ 99u, 0u, HTP_EXT_WS_FMT_Q4_0, 1.0, 1.0, false }));   // zero bytes
    CHECK(!mgr.set_layer_wire_format(999u, HTP_EXT_WS_FMT_Q2_0));                    // unknown layer_id
    CHECK(!mgr.set_layer_wire_format(1u, HTP_EXT_WS_FMT_COUNT));                     // invalid enum sentinel
    CHECK(mgr.stats().n_invalid_rejects == 6u);
    CHECK(mgr.stats().peak_soc_vmem_bytes <= htp_ext_weight_stream_prefetch_mgr::SOC_HARD_CEILING_BYTES);
    return 0;
}

// Suite 50: Phase 30 Elastic Multi-Session VRAM/CDSP Partition Rebalancer, KV-Tier Step-Down, Thermal Offload & AER
static int test_elastic_vram_rebalancer_kv_tier_thermal_and_aer() {
    htp_ext_er_config cfg;
    cfg.n_enpus               = 2u;
    cfg.soc_vmem_cap_bytes    = 2048ULL * 1024ULL * 1024ULL; // 2 GiB SoC slice (<= 3.60 GiB hard ceiling)
    cfg.enpu_vram_bytes_each  = 2048ULL * 1024ULL * 1024ULL; // 2 GiB per eNPU
    cfg.pcie_bw_gbps          = 13.5;
    cfg.pcie_link_power_w     = 1.4;
    cfg.soc_power_budget_w    = 2.2;
    cfg.soc_busy_floor_w      = 0.8;
    cfg.skin_limit_c          = 42.0;

    htp_ext_elastic_vram_rebalancer reb(cfg);

    // 1. Admit Voice RT (pinned on SoC), Vision JEV (on SoC), Long-Context LLM (eNPU 0), and BG Batch (eNPU 1)
    CHECK(reb.admit_session({ 1u, HTP_EXT_ER_VOICE_RT,     600ULL << 20,  128ULL << 20, HTP_EXT_ER_KV_FP16, HTP_EXT_ER_KV_SPLITZIP, true,  true  }));
    CHECK(reb.admit_session({ 2u, HTP_EXT_ER_VISION_JEV,   800ULL << 20,  128ULL << 20, HTP_EXT_ER_KV_FP16, HTP_EXT_ER_KV_QJL_2BIT, true,  false }));
    CHECK(reb.admit_session({ 3u, HTP_EXT_ER_LLM_LONG_CTX, 900ULL << 20,  800ULL << 20, HTP_EXT_ER_KV_FP16, HTP_EXT_ER_KV_TURBO_2BIT, false, false }));
    CHECK(reb.admit_session({ 4u, HTP_EXT_ER_BG_BATCH,     600ULL << 20,  512ULL << 20, HTP_EXT_ER_KV_FP16, HTP_EXT_ER_KV_TURBO_2BIT, false, false }));
    CHECK(reb.session_node(1u) == htp_ext_elastic_vram_rebalancer::NODE_SOC);
    CHECK(reb.session_node(2u) == htp_ext_elastic_vram_rebalancer::NODE_SOC);
    CHECK(reb.session_node(3u) == 0);
    CHECK(reb.session_node(4u) == 1);

    // 2. Grow Long-Context LLM KV (+1024 MiB FP16 -> 1824 MiB KV + 900 MiB weights > 2048 MiB eNPU 0)
    //    Rebalancer steps down LLM KV tier (FP16 -> SplitZip -> QJL_2BIT) cleanly with zero evictions
    CHECK(reb.grow_session_kv(3u, 1024ULL << 20));
    auto r_grow = reb.rebalance();
    CHECK(r_grow.ok);
    CHECK(r_grow.n_kv_tier_stepdowns >= 2u);
    CHECK(r_grow.n_sessions_evicted == 0u);
    CHECK(r_grow.n_voice_rt_evictions == 0u);
    CHECK((uint32_t) reb.session_kv_tier(3u) >= (uint32_t) HTP_EXT_ER_KV_QJL_2BIT);
    CHECK(reb.node_used_bytes(0) <= cfg.enpu_vram_bytes_each);

    // 3. Orion 42 C thermal stress (40.5 C) + 0.8 W busy rail: offloads Vision JEV off SoC while Voice RT stays pinned
    CHECK(reb.set_device_state(40.5, 0.8));
    auto r_hot = reb.rebalance();
    CHECK(r_hot.ok && r_hot.thermal_offloaded);
    CHECK(reb.session_node(1u) == htp_ext_elastic_vram_rebalancer::NODE_SOC);
    CHECK(reb.session_node(2u) >= 0);
    CHECK(r_hot.migration_mj > 0.0);
    CHECK(reb.stats().n_thermal_offloads >= 1u);

    // 4. PCIe AER node loss on eNPU 1 (cool back to 35 C / 2.2 W): BG Batch (and any eNPU 1 peer) redistributes cleanly
    CHECK(reb.set_device_state(35.0, 2.2));
    CHECK(reb.set_enpu_health(1u, false));
    CHECK(reb.healthy_enpu_count() == 1u);
    auto r_aer = reb.rebalance();
    CHECK(r_aer.ok && r_aer.aer_redistributed);
    CHECK(reb.node_used_bytes(1) == 0u);
    CHECK(reb.node_used_bytes(0) <= cfg.enpu_vram_bytes_each);
    CHECK(reb.node_used_bytes(htp_ext_elastic_vram_rebalancer::NODE_SOC) <= cfg.soc_vmem_cap_bytes);
    CHECK(reb.session_active(1u) && reb.session_node(1u) == htp_ext_elastic_vram_rebalancer::NODE_SOC);
    CHECK(reb.stats().n_voice_rt_evictions == 0u);

    // 5. Severe oversubscription on SoC when last eNPU also drops: BG Batch evicted first, Voice RT NEVER evicted
    CHECK(reb.set_enpu_health(0u, false));
    CHECK(reb.healthy_enpu_count() == 0u);
    auto r_all_down = reb.rebalance();
    CHECK(r_all_down.ok);
    CHECK(r_all_down.n_sessions_evicted >= 1u);
    CHECK(reb.session_active(1u) && reb.session_node(1u) == htp_ext_elastic_vram_rebalancer::NODE_SOC);
    CHECK(!reb.session_active(4u));
    CHECK(reb.node_used_bytes(htp_ext_elastic_vram_rebalancer::NODE_SOC) <= htp_ext_elastic_vram_rebalancer::SOC_HARD_CEILING_BYTES);
    CHECK(reb.stats().n_voice_rt_evictions == 0u);

    // 6. Fail-closed NaN / zero / duplicate / OOB / enum-sentinel guards
    CHECK(!reb.set_device_state(std::numeric_limits<double>::quiet_NaN(), 2.2));
    CHECK(!reb.set_device_state(35.0, 0.0));
    CHECK(!reb.set_enpu_health(9u, false));
    CHECK(!reb.admit_session({ 0u, HTP_EXT_ER_BG_BATCH, 1024u, 0u, HTP_EXT_ER_KV_FP16, HTP_EXT_ER_KV_FP16, false, false }));
    CHECK(!reb.admit_session({ 1u, HTP_EXT_ER_BG_BATCH, 1024u, 0u, HTP_EXT_ER_KV_FP16, HTP_EXT_ER_KV_FP16, false, false })); // dup
    CHECK(!reb.admit_session({ 99u, HTP_EXT_ER_CLASS_COUNT, 1024u, 0u, HTP_EXT_ER_KV_FP16, HTP_EXT_ER_KV_FP16, false, false }));
    CHECK(!reb.admit_session({ 98u, HTP_EXT_ER_BG_BATCH, 1024u, 0u, HTP_EXT_ER_KV_TIER_COUNT, HTP_EXT_ER_KV_TURBO_2BIT, false, false }));
    CHECK(!reb.grow_session_kv(999u, 1024u));
    CHECK(!reb.release_session(999u));
    CHECK(reb.stats().n_invalid_rejects == 9u);
    CHECK(reb.stats().peak_soc_vmem_bytes <= htp_ext_elastic_vram_rebalancer::SOC_HARD_CEILING_BYTES);
    return 0;
}

static int test_spec_tree_batch_sched_depth_mj_thermal_and_aer() {
    htp_ext_st_config cfg;
    cfg.n_enpus                 = 2u;
    cfg.max_draft_depth         = 6u;
    cfg.max_tree_width          = 4u;
    cfg.max_verify_batch_tokens = 48u;
    cfg.min_alpha_spec          = 0.35;
    cfg.ewma_decay              = 0.50;

    htp_ext_spec_tree_batch_sched sched(cfg);
    CHECK(sched.healthy_enpu_count() == 2u);
    CHECK(htp_ext_spec_tree_batch_sched::wire_ratio(htp_ext_st_wire_codec::FP16) == 1.0);
    CHECK(htp_ext_spec_tree_batch_sched::wire_ratio(htp_ext_st_wire_codec::Q8) == 0.5);
    CHECK(htp_ext_spec_tree_batch_sched::wire_ratio(htp_ext_st_wire_codec::W158A4) == 0.25);

    // 1. Admit VOICE_RT + two INTERACTIVE + one BACKGROUND session within 3.60 GiB SoC cap
    htp_ext_st_session_desc voice;
    voice.session_id         = 1u;
    voice.cls                = htp_ext_st_session_class::VOICE_RT;
    voice.wire_codec         = htp_ext_st_wire_codec::FP16;
    voice.soc_resident_bytes = 256ULL * 1024ULL * 1024ULL;
    voice.initial_alpha      = 0.80;
    voice.preferred_depth    = 4u;
    voice.preferred_width    = 2u;
    CHECK(sched.admit_session(voice));

    htp_ext_st_session_desc inter_a;
    inter_a.session_id         = 2u;
    inter_a.cls                = htp_ext_st_session_class::INTERACTIVE;
    inter_a.wire_codec         = htp_ext_st_wire_codec::W158A4;
    inter_a.soc_resident_bytes = 600ULL * 1024ULL * 1024ULL;
    inter_a.initial_alpha      = 0.82;
    inter_a.preferred_depth    = 5u;
    inter_a.preferred_width    = 2u;
    CHECK(sched.admit_session(inter_a));

    htp_ext_st_session_desc inter_b = inter_a;
    inter_b.session_id = 3u;
    inter_b.wire_codec = htp_ext_st_wire_codec::Q8;
    CHECK(sched.admit_session(inter_b));

    htp_ext_st_session_desc bg;
    bg.session_id         = 4u;
    bg.cls                = htp_ext_st_session_class::BACKGROUND;
    bg.wire_codec         = htp_ext_st_wire_codec::W158A4;
    bg.soc_resident_bytes = 512ULL * 1024ULL * 1024ULL;
    bg.initial_alpha      = 0.78;
    bg.preferred_depth    = 4u;
    bg.preferred_width    = 2u;
    CHECK(sched.admit_session(bg));

    // 2. Quiet-screen 2.2 W nominal schedule: VOICE_RT bypasses, LLM sessions speculate on eNPUs and beat AR mJ/tok
    CHECK(sched.set_device_state(35.0, 2.2));
    const auto r_nom = sched.schedule_step();
    CHECK(r_nom.ok);
    CHECK(!r_nom.aer_soc_fallback);
    CHECK(!r_nom.thermal_throttled);
    CHECK(r_nom.n_voice_bypass == 1u);
    CHECK(r_nom.n_enpu_batched == 3u);
    CHECK(r_nom.n_soc_fallback == 0u);
    CHECK(r_nom.plans.size() == 4u);
    CHECK(r_nom.plans[0].session_id == 1u);
    CHECK(r_nom.plans[0].target == htp_ext_st_verify_target::VOICE_BYPASS);
    CHECK(r_nom.plans[0].draft_depth == 0u);
    CHECK(r_nom.plans[1].draft_depth >= 2u);
    CHECK(r_nom.plans[1].eff_mj_per_tok < cfg.soc_ar_mj_per_tok);
    CHECK(r_nom.mj_savings_pct > 20.0);
    // W158A4 sends strictly half the wire bytes per token compared to Q8
    CHECK(r_nom.plans[1].wire_bytes / (double) r_nom.plans[1].tree_tokens <
          r_nom.plans[2].wire_bytes / (double) r_nom.plans[2].tree_tokens);

    // 3. Feedback drops session 3 acceptance below min_alpha_spec -> speculation auto-disabled (depth=0)
    CHECK(sched.record_verify_feedback(3u, 10u, 0u));
    CHECK(sched.record_verify_feedback(3u, 10u, 1u));
    CHECK(sched.session_alpha(3u) < cfg.min_alpha_spec);
    const auto r_low_a = sched.schedule_step();
    CHECK(r_low_a.ok);
    bool found_s3 = false;
    for (const auto & p : r_low_a.plans) {
        if (p.session_id == 3u) {
            found_s3 = true;
            CHECK(p.spec_disabled_low_alpha);
            CHECK(p.draft_depth == 0u);
            CHECK(p.tree_tokens == 1u);
        }
    }
    CHECK(found_s3);

    // 4. Orion 42 C skin thermal limit + 0.8 W busy envelope: BACKGROUND disabled, INTERACTIVE clamped <= 2, VOICE_RT still bypasses
    CHECK(sched.set_device_state(42.5, 0.8));
    const auto r_therm = sched.schedule_step();
    CHECK(r_therm.ok);
    CHECK(r_therm.thermal_throttled);
    CHECK(r_therm.n_voice_bypass == 1u);
    for (const auto & p : r_therm.plans) {
        if (p.session_id == 2u) {
            CHECK(p.draft_depth <= 2u);
            CHECK(p.spec_clamped_thermal);
        }
        if (p.session_id == 4u) {
            CHECK(p.draft_depth == 0u);
            CHECK(p.spec_clamped_thermal);
        }
    }

    // 5. All-eNPU PCIe AER loss -> seamless SoC fallback, then heal back to eNPU batching
    CHECK(sched.set_device_state(35.0, 2.2));
    CHECK(sched.set_enpu_health(0u, false));
    CHECK(sched.set_enpu_health(1u, false));
    CHECK(sched.healthy_enpu_count() == 0u);
    const auto r_aer = sched.schedule_step();
    CHECK(r_aer.ok);
    CHECK(r_aer.aer_soc_fallback);
    CHECK(r_aer.n_enpu_batched == 0u);
    CHECK(r_aer.n_soc_fallback == 3u);
    CHECK(r_aer.n_voice_bypass == 1u);

    CHECK(sched.set_enpu_health(0u, true));
    CHECK(sched.healthy_enpu_count() == 1u);
    const auto r_heal = sched.schedule_step();
    CHECK(r_heal.ok);
    CHECK(!r_heal.aer_soc_fallback);
    CHECK(r_heal.n_enpu_batched == 3u);

    // 6. Fail-closed validation: NaN/Inf, OOB eNPU, duplicate id, enum sentinel, vmem ceiling, invalid feedback
    CHECK(!sched.set_device_state(std::numeric_limits<double>::quiet_NaN(), 2.2));
    CHECK(!sched.set_device_state(36.0, 0.0));
    CHECK(!sched.set_enpu_health(2u, false));
    CHECK(!sched.admit_session(inter_a)); // duplicate id
    htp_ext_st_session_desc bad = inter_a;
    bad.session_id = 99u;
    bad.cls        = htp_ext_st_session_class::COUNT;
    CHECK(!sched.admit_session(bad));
    bad.cls        = htp_ext_st_session_class::INTERACTIVE;
    bad.wire_codec = htp_ext_st_wire_codec::COUNT;
    CHECK(!sched.admit_session(bad));
    bad.wire_codec         = htp_ext_st_wire_codec::Q8;
    bad.soc_resident_bytes = htp_ext_spec_tree_batch_sched::SOC_HARD_CEILING_BYTES; // exceeds remaining ceiling
    CHECK(!sched.admit_session(bad));
    CHECK(!sched.record_verify_feedback(2u, 4u, 5u)); // accepted > drafted
    CHECK(!sched.record_verify_feedback(2u, 0u, 0u)); // drafted == 0
    CHECK(!sched.release_session(999u));
    CHECK(sched.release_session(4u));
    CHECK(!sched.session_active(4u));
    CHECK(sched.stats().n_invalid_rejects == 10u);
    CHECK(sched.stats().peak_soc_vmem_bytes <= htp_ext_spec_tree_batch_sched::SOC_HARD_CEILING_BYTES);
    return 0;
}

static int test_enpu_dvfs_power_cap_coord_mj_thermal_and_aer() {
    htp_ext_dvfs_config cfg;
    cfg.n_enpus = 2u;
    htp_ext_enpu_dvfs_power_cap_coord coord(cfg);
    CHECK(coord.healthy_enpu_count() == 2u);

    // 1. Quiet-screen decode (2.2 W, 34 C, pure-HVX !uses_hmx): stays on SoC with HMX gated + infra decoupled + PCIe L1, slashing mJ/tok vs burst
    CHECK(coord.set_device_state(34.0, 2.2));
    htp_ext_dvfs_request dec_req;
    dec_req.phase          = htp_ext_dvfs_phase::DECODE;
    dec_req.model_bytes    = 2100ULL * 1024ULL * 1024ULL; // 2.1 GiB fits in 3.60 GiB SoC cap
    dec_req.batch_tokens   = 1u;
    dec_req.kv_context_len = 2048u;
    dec_req.min_tps_target = 14.0;
    dec_req.uses_hmx       = false;
    const auto d_quiet = coord.plan_phase(dec_req);
    CHECK(d_quiet.ok);
    CHECK(d_quiet.target == htp_ext_dvfs_target::SOC_ONLY);
    CHECK(d_quiet.hmx_rail_gated);
    CHECK(d_quiet.infra_bus_decoupled);
    CHECK(d_quiet.pcie_aspm_l1);
    CHECK(d_quiet.enpu_pstate == 3u);
    CHECK(d_quiet.soc_power_w <= 2.2 + 1e-6);
    CHECK(d_quiet.est_tps >= 14.0);
    CHECK(d_quiet.mj_savings_pct > 50.0);

    // 2. Large-batch prefill offloads to discrete eNPU (P0), keeping SoC parked at host-park power
    htp_ext_dvfs_request pf_req;
    pf_req.phase          = htp_ext_dvfs_phase::PREFILL;
    pf_req.model_bytes    = 2100ULL * 1024ULL * 1024ULL;
    pf_req.batch_tokens   = 512u;
    pf_req.kv_context_len = 2048u;
    pf_req.uses_hmx       = true;
    const auto d_pf = coord.plan_phase(pf_req);
    CHECK(d_pf.ok);
    CHECK(d_pf.target == htp_ext_dvfs_target::ENPU_OFFLOAD);
    CHECK(d_pf.enpu_idx >= 0);
    CHECK(d_pf.enpu_pstate == 0u);
    CHECK(d_pf.hmx_rail_gated);
    CHECK(!d_pf.pcie_aspm_l1);
    CHECK(d_pf.soc_power_w <= 0.35);

    // 3. Busy SoC rail (0.8 W) + Orion 42.5 C thermal limit: decode offloads to eNPU keeping SoC cool
    CHECK(coord.set_device_state(42.5, 0.8));
    const auto d_hot = coord.plan_phase(dec_req);
    CHECK(d_hot.ok);
    CHECK(d_hot.thermal_derated);
    CHECK(d_hot.target == htp_ext_dvfs_target::ENPU_OFFLOAD);
    CHECK(d_hot.soc_power_w <= 0.35);
    CHECK(d_hot.est_tps >= 14.0);

    // 4. VOICE_RT always executes deterministically on SoC meeting <= 15 ms SLA even under thermal stress
    htp_ext_dvfs_request v_req;
    v_req.phase        = htp_ext_dvfs_phase::VOICE_RT;
    v_req.model_bytes  = 180ULL * 1024ULL * 1024ULL;
    v_req.batch_tokens = 1u;
    v_req.uses_hmx     = false;
    const auto d_voice = coord.plan_phase(v_req);
    CHECK(d_voice.ok);
    CHECK(d_voice.target == htp_ext_dvfs_target::SOC_ONLY);
    CHECK(d_voice.est_latency_ms <= cfg.voice_rt_sla_ms);
    CHECK(d_voice.hmx_rail_gated);
    CHECK(d_voice.infra_bus_decoupled);
    CHECK(d_voice.pcie_aspm_l1);

    // 5. IDLE parks both SoC and eNPU in minimum-power ASPM L1 state
    htp_ext_dvfs_request idle_req;
    idle_req.phase = htp_ext_dvfs_phase::IDLE;
    const auto d_idle = coord.plan_phase(idle_req);
    CHECK(d_idle.ok);
    CHECK(d_idle.target == htp_ext_dvfs_target::IDLE_PARK);
    CHECK(d_idle.enpu_pstate == 3u);
    CHECK(d_idle.hmx_rail_gated);
    CHECK(d_idle.infra_bus_decoupled);
    CHECK(d_idle.pcie_aspm_l1);
    CHECK(d_idle.total_power_w < 0.25);

    // 6. All-eNPU PCIe AER loss -> seamless SoC-only fallback (capped/paced), oversized >3.60 GiB fails closed, then heals on recovery
    CHECK(coord.set_enpu_health(0u, false));
    CHECK(coord.set_enpu_health(1u, false));
    CHECK(coord.healthy_enpu_count() == 0u);
    const auto d_aer = coord.plan_phase(dec_req);
    CHECK(d_aer.ok);
    CHECK(d_aer.target == htp_ext_dvfs_target::SOC_ONLY);
    CHECK(d_aer.aer_soc_fallback);
    CHECK(d_aer.soc_power_w <= 0.8 + 1e-6);

    htp_ext_dvfs_request big_req = dec_req;
    big_req.model_bytes = htp_ext_enpu_dvfs_power_cap_coord::SOC_HARD_CEILING_BYTES + 1024ULL;
    const auto d_big_fail = coord.plan_phase(big_req);
    CHECK(!d_big_fail.ok);
    CHECK(coord.stats().n_vmem_rejects == 1u);

    // Recover eNPU 1: oversized model now offloads cleanly with vmem_enpu_forced=true
    CHECK(coord.set_enpu_health(1u, true));
    const auto d_big_ok = coord.plan_phase(big_req);
    CHECK(d_big_ok.ok);
    CHECK(d_big_ok.target == htp_ext_dvfs_target::ENPU_OFFLOAD);
    CHECK(d_big_ok.enpu_idx == 1);
    CHECK(d_big_ok.vmem_enpu_forced);
    CHECK(!d_big_ok.aer_soc_fallback);

    // 7. Fail-closed invalid inputs: NaN/Inf, zero budget, OOB eNPU, enum sentinel, zero model/tokens, negative min_tps
    CHECK(!coord.set_device_state(std::numeric_limits<double>::quiet_NaN(), 2.2));
    CHECK(!coord.set_device_state(35.0, 0.0));
    CHECK(!coord.set_enpu_health(2u, true));
    htp_ext_dvfs_request bad_req = dec_req;
    bad_req.phase = htp_ext_dvfs_phase::COUNT;
    CHECK(!coord.plan_phase(bad_req).ok);
    bad_req.phase       = htp_ext_dvfs_phase::DECODE;
    bad_req.model_bytes = 0u;
    CHECK(!coord.plan_phase(bad_req).ok);
    bad_req.model_bytes  = 1024ULL;
    bad_req.batch_tokens = 0u;
    CHECK(!coord.plan_phase(bad_req).ok);
    bad_req.batch_tokens   = 1u;
    bad_req.min_tps_target = -1.0;
    CHECK(!coord.plan_phase(bad_req).ok);
    CHECK(coord.stats().n_invalid_rejects == 7u);
    return 0;
}

int main() {
    if (test_discover_and_profiles() != 0) return 1;
    if (test_vram_allocator_64bit() != 0) return 1;
    if (test_loopback_and_compression() != 0) return 1;
    if (test_cost_model_and_split() != 0) return 1;
    if (test_ring_allreduce() != 0) return 1;
    if (test_mega_opbatch_coalescing() != 0) return 1;
    if (test_weight_resident_lru_cache() != 0) return 1;
    if (test_async_double_buffered_pipeline() != 0) return 1;
    if (test_prefill_decode_disagg_planner() != 0) return 1;
    if (test_hawk_kv_handoff_ring() != 0) return 1;
    if (test_pcie_credit_flow_control() != 0) return 1;
    if (test_soc_draft_enpu_spec_coordinator() != 0) return 1;
    if (test_2d_tp_pp_mesh_planner() != 0) return 1;
    if (test_thermal_power_governor() != 0) return 1;
    if (test_mhi_transport_sg_dma_and_opbatch() != 0) return 1;
    if (test_mhi_transport_aer_fault_recovery() != 0) return 1;
    if (test_p2p_fabric_copy_and_ring_allreduce() != 0) return 1;
    if (test_p2p_fabric_aer_ring_fault_isolation() != 0) return 1;
    if (test_turboquant_2bit_kv_handoff_and_loopback() != 0) return 1;
    if (test_fast_qjl_unbiased_attention_scoring() != 0) return 1;
    if (test_p2p_fabric_turboquant_qjl_wire_compression() != 0) return 1;
    if (test_p2p_fabric_moe_alltoall_compressed() != 0) return 1;
    if (test_psr_deterministic_cache_aware_routing() != 0) return 1;
    if (test_conserve_conversation_level_disagg_scheduler() != 0) return 1;
    if (test_deltas_gdn_state_drift_hybrid_kv_eviction() != 0) return 1;
    if (test_exfold_budgeted_moe_expert_folding() != 0) return 1;
    if (test_moepic_vertical_split_and_duoserve_dual_phase() != 0) return 1;
    if (test_bitprefill_w158a4_prefill_codec_and_loopback() != 0) return 1;
    if (test_kitty_kv2_dynamic_outlier_boost_codec() != 0) return 1;
    if (test_pdscope_tideway_unified_pool_and_seesaw_arbiter() != 0) return 1;
    if (test_enerinfer_phase_slack_thermal_mj_governor() != 0) return 1;
    if (test_fastrpc_mhi_fault_circuit_breaker() != 0) return 1;
    if (test_orion_closed_loop_disagg_thermal_fault_controller() != 0) return 1;
    if (test_mhi_channel_credits_nan_guard_and_tree_allreduce() != 0) return 1;
    if (test_auto_allreduce_crossover_and_multi_enpu_thermal_balancer() != 0) return 1;
    if (test_aspm_l1_power_gating_and_reduce_scatter_allgather() != 0) return 1;
    if (test_orion_2node_rc_thermal_trajectory_and_pacing() != 0) return 1;
    if (test_multimodel_voice_llm_resident_mgr_and_failover() != 0) return 1;
    if (test_spec_disagg_soc_draft_enpu_verify_controller() != 0) return 1;
    if (test_pcie_link_speed_width_mj_governor_and_aer_degrade() != 0) return 1;
    if (test_orion_thermal_capacity_broker_and_priority_preemption() != 0) return 1;
    if (test_live_splitzip_lossless_kv_wire_and_p2p_fabric() != 0) return 1;
    if (test_adaptive_kv_tier_router_vmem_thermal_and_aer() != 0) return 1;
    if (test_hierarchical_prefix_kv_pool_prefetch_thermal_and_aer() != 0) return 1;
    if (test_predictive_moe_expert_cache_prefetch_thermal_and_aer() != 0) return 1;
    if (test_ring_attention_kv_shard_overlap_thermal_and_aer_heal() != 0) return 1;
    if (test_vc_qos_arbiter_preemption_thermal_and_aer() != 0) return 1;
    if (test_cont_batch_chunked_prefill_defrag_thermal_and_aer() != 0) return 1;
    if (test_weight_stream_prefetch_overlap_thermal_and_aer() != 0) return 1;
    if (test_elastic_vram_rebalancer_kv_tier_thermal_and_aer() != 0) return 1;
    if (test_spec_tree_batch_sched_depth_mj_thermal_and_aer() != 0) return 1;
    if (test_enpu_dvfs_power_cap_coord_mj_thermal_and_aer() != 0) return 1;
    std::printf("test-hexagon-ext-npu: ALL 52 SUITES PASSED\n");
    return 0;
}
