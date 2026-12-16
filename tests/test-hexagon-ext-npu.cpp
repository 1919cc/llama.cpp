#include "htp-ext-npu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

int main() {
    if (test_discover_and_profiles() != 0) return 1;
    if (test_vram_allocator_64bit() != 0) return 1;
    if (test_loopback_and_compression() != 0) return 1;
    if (test_cost_model_and_split() != 0) return 1;
    if (test_ring_allreduce() != 0) return 1;
    std::printf("test-hexagon-ext-npu: ALL 5 SUITES PASSED\n");
    return 0;
}
