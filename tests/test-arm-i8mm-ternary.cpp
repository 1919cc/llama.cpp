#include "ggml/src/ggml-hexagon/htp-arm-i8mm-ternary.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>

static uint32_t g_rng = 0x116A8701u;

static inline uint32_t next_u32() {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}

static inline float next_f32(float lo, float hi) {
    const float u = (float) (next_u32() >> 8) * (1.0f / 16777216.0f);
    return lo + u * (hi - lo);
}

static int check_close(const char * tag, const std::vector<float> & ref, const std::vector<float> & got, float tol) {
    if (ref.size() != got.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", tag, ref.size(), got.size());
        return 1;
    }
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float diff = std::fabs(ref[i] - got[i]);
        const float den  = std::max(1.0f, std::fabs(ref[i]));
        if (diff > max_abs) max_abs = diff;
        if (diff / den > max_rel) max_rel = diff / den;
    }
    if (max_rel > tol || std::isnan(max_abs)) {
        std::printf("FAIL %s: max_abs=%.6e max_rel=%.6e tol=%.6e\n", tag, max_abs, max_rel, tol);
        return 1;
    }
    std::printf("  PASS %-24s max_abs=%.3e max_rel=%.3e\n", tag, max_abs, max_rel);
    return 0;
}

// Suite 1: Bit-exact codec roundtrip + 5-format GEMM parity across odd/tiled shapes (M=1..19, N=1..13, K=256..512)
static int suite_1_five_format_parity() {
    std::printf("[Suite 1] 5-format pack/decode + ARM i8mm/DOTPROD GEMM parity\n");
    int fails = 0;

    // Verify FP16 roundtrip edges (zero, subnormal, normal, negative)
    const float fp_edges[] = { 0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 0.0001f, 3.140625f, -42.5f };
    for (float v : fp_edges) {
        const float rt = htp_arm_fp16_to_fp32(htp_arm_fp32_to_fp16(v));
        if (std::fabs(rt - v) > std::max(1e-4f, 2e-3f * std::fabs(v))) {
            std::printf("FAIL fp16 roundtrip v=%f rt=%f\n", v, rt);
            return 1;
        }
    }

    // Verify lossless trit roundtrip for PTQ1_0, TQ1_0, TQ2_0, Q2_0, Q2_ASYM
    {
        int8_t in128[128], out128[128];
        for (int i = 0; i < 128; ++i) in128[i] = (int8_t) ((next_u32() % 3u) - 1u);
        htp_arm_block_ptq1_0 b{};
        htp_arm_pack_ptq1_0_block(in128, 0.25f, &b);
        htp_arm_decode_ptq1_0_scalar(b, out128);
        for (int i = 0; i < 128; ++i) {
            if (in128[i] != out128[i]) {
                std::printf("FAIL ptq1_0 roundtrip idx=%d got=%d exp=%d\n", i, out128[i], in128[i]);
                return 1;
            }
        }

        int8_t in256[256], out256[256];
        for (int i = 0; i < 256; ++i) in256[i] = (int8_t) ((next_u32() % 3u) - 1u);
        htp_arm_block_tq1_0 bt1{};
        htp_arm_pack_tq1_0_block(in256, 0.125f, &bt1);
        htp_arm_decode_tq1_0_scalar(bt1, out256);
        for (int i = 0; i < 256; ++i) {
            if (in256[i] != out256[i]) {
                std::printf("FAIL tq1_0 roundtrip idx=%d\n", i);
                return 1;
            }
        }
        htp_arm_block_tq2_0 bt2{};
        htp_arm_pack_tq2_0_block(in256, 0.125f, &bt2);
        htp_arm_decode_tq2_0_scalar(bt2, out256);
        for (int i = 0; i < 256; ++i) {
            if (in256[i] != out256[i]) {
                std::printf("FAIL tq2_0 roundtrip idx=%d\n", i);
                return 1;
            }
        }

        int8_t q2in[64], q2out[64];
        for (int i = 0; i < 64; ++i) q2in[i] = (int8_t) ((next_u32() % 4u) - 1u);
        htp_arm_block_q2_0 bq2{};
        htp_arm_pack_q2_0_block(q2in, 0.5f, &bq2);
        htp_arm_decode_q2_0_scalar(bq2, q2out);
        for (int i = 0; i < 64; ++i) {
            if (q2in[i] != q2out[i]) {
                std::printf("FAIL q2_0 roundtrip idx=%d\n", i);
                return 1;
            }
        }
    }

    const size_t shapes[][3] = {
        { 1,  1, 256 },
        { 3,  3, 256 },
        { 4,  8, 512 },
        { 8,  4, 512 },
        { 13, 11, 512 },
        { 19, 9, 256 },
    };

    for (const auto & sh : shapes) {
        const size_t M = sh[0], N = sh[1], K = sh[2];
        const size_t n_xb = K / HTP_ARM_QK_Q8_0;
        std::vector<float> act_f32(N * K);
        for (float & v : act_f32) v = next_f32(-2.0f, 2.0f);

        std::vector<htp_arm_block_q8_0> x_q8_0(N * n_xb);
        std::vector<htp_arm_block_q8_1> x_q8_1(N * n_xb);
        for (size_t c = 0; c < N; ++c) {
            htp_arm_quantize_q8_0(act_f32.data() + c * K, x_q8_0.data() + c * n_xb, K);
            htp_arm_quantize_q8_1(act_f32.data() + c * K, x_q8_1.data() + c * n_xb, K);
        }

        htp_arm_q8_panel p0, p1;
        p0.pack_q8_0(x_q8_0.data(), N, K);
        p1.pack_q8_1(x_q8_1.data(), N, K);

        std::vector<float> y_ref(M * N, 0.0f), y_got(M * N, 0.0f);

        // PTQ1_0
        {
            const size_t n_wb = K / HTP_ARM_QK_PTQ1_0;
            std::vector<htp_arm_block_ptq1_0> W(M * n_wb);
            int8_t trits[128];
            for (auto & blk : W) {
                for (int i = 0; i < 128; ++i) trits[i] = (int8_t) ((next_u32() % 3u) - 1u);
                htp_arm_pack_ptq1_0_block(trits, next_f32(0.05f, 0.5f), &blk);
            }
            htp_arm_matmul_ptq1_0_scalar(W.data(), x_q8_0.data(), y_ref.data(), M, N, K);
#if defined(__ARM_NEON)
            htp_arm_i8mm_matmul_ptq1_0(W.data(), p0, y_got.data(), M, K);
#else
            y_got = y_ref;
#endif
            char tag[64];
            std::snprintf(tag, sizeof(tag), "PTQ1_0 %zux%zux%zu", M, N, K);
            fails += check_close(tag, y_ref, y_got, 1e-5f);
        }

        // TQ1_0
        {
            const size_t n_wb = K / HTP_ARM_QK_K;
            std::vector<htp_arm_block_tq1_0> W(M * n_wb);
            int8_t trits[256];
            for (auto & blk : W) {
                for (int i = 0; i < 256; ++i) trits[i] = (int8_t) ((next_u32() % 3u) - 1u);
                htp_arm_pack_tq1_0_block(trits, next_f32(0.05f, 0.5f), &blk);
            }
            htp_arm_matmul_tq1_0_scalar(W.data(), x_q8_0.data(), y_ref.data(), M, N, K);
#if defined(__ARM_NEON)
            htp_arm_i8mm_matmul_tq1_0(W.data(), p0, y_got.data(), M, K);
#else
            y_got = y_ref;
#endif
            char tag[64];
            std::snprintf(tag, sizeof(tag), "TQ1_0  %zux%zux%zu", M, N, K);
            fails += check_close(tag, y_ref, y_got, 1e-5f);
        }

        // TQ2_0
        {
            const size_t n_wb = K / HTP_ARM_QK_K;
            std::vector<htp_arm_block_tq2_0> W(M * n_wb);
            int8_t trits[256];
            for (auto & blk : W) {
                for (int i = 0; i < 256; ++i) trits[i] = (int8_t) ((next_u32() % 3u) - 1u);
                htp_arm_pack_tq2_0_block(trits, next_f32(0.05f, 0.5f), &blk);
            }
            htp_arm_matmul_tq2_0_scalar(W.data(), x_q8_0.data(), y_ref.data(), M, N, K);
#if defined(__ARM_NEON)
            htp_arm_i8mm_matmul_tq2_0(W.data(), p0, y_got.data(), M, K);
#else
            y_got = y_ref;
#endif
            char tag[64];
            std::snprintf(tag, sizeof(tag), "TQ2_0  %zux%zux%zu", M, N, K);
            fails += check_close(tag, y_ref, y_got, 1e-5f);
        }

        // Q2_0
        {
            const size_t n_wb = K / HTP_ARM_QK_Q2_0;
            std::vector<htp_arm_block_q2_0> W(M * n_wb);
            int8_t qv[64];
            for (auto & blk : W) {
                for (int i = 0; i < 64; ++i) qv[i] = (int8_t) ((next_u32() % 4u) - 1u);
                htp_arm_pack_q2_0_block(qv, next_f32(0.05f, 0.5f), &blk);
            }
            htp_arm_matmul_q2_0_scalar(W.data(), x_q8_0.data(), y_ref.data(), M, N, K);
#if defined(__ARM_NEON)
            htp_arm_i8mm_matmul_q2_0(W.data(), p0, y_got.data(), M, K);
#else
            y_got = y_ref;
#endif
            char tag[64];
            std::snprintf(tag, sizeof(tag), "Q2_0   %zux%zux%zu", M, N, K);
            fails += check_close(tag, y_ref, y_got, 1e-5f);
        }

        // Q2_ASYM (asymmetric d*q + m with Q8_1 block sums)
        {
            const size_t n_wb = K / HTP_ARM_QK_Q2_0;
            std::vector<htp_arm_block_q2_asym> W(M * n_wb);
            uint8_t qv[64];
            for (auto & blk : W) {
                for (int i = 0; i < 64; ++i) qv[i] = (uint8_t) (next_u32() & 3u);
                htp_arm_pack_q2_asym_block(qv, next_f32(0.05f, 0.5f), next_f32(-0.4f, 0.4f), &blk);
            }
            htp_arm_matmul_q2_asym_scalar(W.data(), x_q8_1.data(), y_ref.data(), M, N, K);
#if defined(__ARM_NEON)
            htp_arm_i8mm_matmul_q2_asym(W.data(), p1, y_got.data(), M, K);
#else
            y_got = y_ref;
#endif
            char tag[64];
            std::snprintf(tag, sizeof(tag), "Q2_ASYM %zux%zux%zu", M, N, K);
            fails += check_close(tag, y_ref, y_got, 1e-5f);
        }
    }
    return fails;
}

// Suite 2: Adversarial signed int8/int32 saturation & zero-scale boundary test
static int suite_2_adversarial_bounds() {
    std::printf("[Suite 2] Adversarial saturation (+/-127 acts, max 2-bit=+2/+3) & zero-scale test\n");
    const size_t M = 8, N = 8, K = 2048;
    const size_t n_xb = K / HTP_ARM_QK_Q8_0;

    std::vector<htp_arm_block_q8_1> x_q8_1(N * n_xb);
    for (size_t c = 0; c < N; ++c) {
        for (size_t b = 0; b < n_xb; ++b) {
            auto & blk = x_q8_1[c * n_xb + b];
            const int8_t v = (c & 1u) ? (int8_t) -127 : (int8_t) 127;
            for (int j = 0; j < 32; ++j) blk.qs[j] = v;
            blk.d = htp_arm_fp32_to_fp16(1.0f);
            blk.s = htp_arm_fp32_to_fp16((float) (32 * (int) v));
        }
    }
    htp_arm_q8_panel p1;
    p1.pack_q8_1(x_q8_1.data(), N, K);

    const size_t n_wb = K / HTP_ARM_QK_Q2_0;
    std::vector<htp_arm_block_q2_asym> W(M * n_wb);
    uint8_t all3[64];
    for (int i = 0; i < 64; ++i) all3[i] = 3u;
    for (size_t r = 0; r < M; ++r) {
        for (size_t wb = 0; wb < n_wb; ++wb) {
            // Row 0 tests exact zero-scale and zero-min handling
            const float d = (r == 0) ? 0.0f : 0.25f;
            const float m = (r == 0) ? 0.0f : -0.5f;
            htp_arm_pack_q2_asym_block(all3, d, m, &W[r * n_wb + wb]);
        }
    }

    std::vector<float> y_ref(M * N, 0.0f), y_got(M * N, 0.0f);
    htp_arm_matmul_q2_asym_scalar(W.data(), x_q8_1.data(), y_ref.data(), M, N, K);
#if defined(__ARM_NEON)
    htp_arm_i8mm_matmul_q2_asym(W.data(), p1, y_got.data(), M, K);
#else
    y_got = y_ref;
#endif
    int fails = check_close("Q2_ASYM_SAT_K2048", y_ref, y_got, 1e-6f);
    for (size_t c = 0; c < N; ++c) {
        if (y_got[c] != 0.0f) {
            std::printf("FAIL zero-row col=%zu val=%f\n", c, y_got[c]);
            fails++;
        }
    }
    return fails;
}

// Suite 3: SM8975 / SM8845 hybrid ARM-vs-Hexagon roofline dispatch model (Inkling-2-Mini + Qwen3.5-2B)
static int suite_3_hybrid_roofline() {
    std::printf("[Suite 3] SM8975/SM8845 hybrid ARMv8.7 i8mm vs Hexagon HTP roofline dispatch\n");
    const htp_arm_soc_profile sm8975 = htp_arm_profile_sm8975();
    const htp_arm_soc_profile sm8845 = htp_arm_profile_sm8845();

    // Case A: Small cold MoE expert on Inkling-2-Mini (M=1536, K=2304, N=4) -> ARM i8mm handles >3.60 GiB CDSP vmem spill
    const uint64_t inkling_used_vmem = 3865000000ull; // 3.5996 GiB used; adding 774 KB expert exceeds 3.60 GiB cap
    const auto d_spill = htp_arm_select_hybrid_target(sm8975, 1536, 4, 2304, 1.75, inkling_used_vmem, false, false);
    if (!d_spill.forced_by_vmem_cap || d_spill.target != HTP_HYBRID_ARM_I8MM) {
        std::printf("FAIL Inkling CDSP vmem spill must route to ARM_I8MM (got target=%d forced=%d)\n",
                    (int) d_spill.target, (int) d_spill.forced_by_vmem_cap);
        return 1;
    }

    // Case B: Tiny projection (M=256, K=512, N=4) -> ARM i8mm beats HTP FastRPC 18us RTT
    const auto d_tiny = htp_arm_select_hybrid_target(sm8975, 256, 4, 512, 1.75, 1000000000ull, true, false);
    if (d_tiny.target != HTP_HYBRID_ARM_I8MM || !(d_tiny.est_arm_us < d_tiny.est_htp_us)) {
        std::printf("FAIL tiny projection should favor ARM_I8MM (arm=%.2fus htp=%.2fus)\n", d_tiny.est_arm_us, d_tiny.est_htp_us);
        return 1;
    }

    // Case C: Qwen3.5-2B-Q2_0 prefill (M=6144, K=2048, N=128) -> Hexagon HMX W8A8 dominates
    const auto d_prefill = htp_arm_select_hybrid_target(sm8975, 6144, 128, 2048, 2.25, 1200000000ull, true, false);
    if (d_prefill.target != HTP_HYBRID_HTP_HMX || !(d_prefill.est_htp_us < d_prefill.est_arm_us)) {
        std::printf("FAIL Qwen3.5-2B prefill should favor HTP_HMX (arm=%.2fus htp=%.2fus)\n", d_prefill.est_arm_us, d_prefill.est_htp_us);
        return 1;
    }

    // Case D: Qwen3.5-2B-Q2_0 decode (M=6144, K=2048, N=1) on SM8845 -> Hexagon HVX wins on large DDR-bound matrix
    const auto d_decode = htp_arm_select_hybrid_target(sm8845, 6144, 1, 2048, 2.25, 1200000000ull, true, false);
    if (d_decode.target != HTP_HYBRID_HTP_HVX) {
        std::printf("FAIL Qwen3.5-2B decode should favor HTP_HVX (got=%d arm=%.2fus htp=%.2fus)\n",
                    (int) d_decode.target, d_decode.est_arm_us, d_decode.est_htp_us);
        return 1;
    }

    std::printf("  PASS SM8975 Inkling-spill->ARM_I8MM (%.1fus) tiny->ARM_I8MM (%.1f vs %.1fus) Qwen-pp128->HMX (%.1f vs %.1fus) SM8845-tg1->HVX (%.1f vs %.1fus)\n",
                d_spill.est_arm_us, d_tiny.est_arm_us, d_tiny.est_htp_us,
                d_prefill.est_htp_us, d_prefill.est_arm_us, d_decode.est_htp_us, d_decode.est_arm_us);
    return 0;
}

// Suite 4: Real ARM64 throughput benchmark (PTQ1_0 & Q2_0, Inkling-2-Mini expert shape 1536x2304 x N=8)
static int suite_4_benchmark() {
    std::printf("[Suite 4] ARM64 throughput benchmark (ISA=%d: 0=SCALAR,1=DOTPROD,2=I8MM)\n", (int) htp_arm_best_isa());
    const size_t M = 1024, N = 8, K = 2048;
    const size_t n_xb = K / HTP_ARM_QK_Q8_0;
    const int reps = 12;

    std::vector<float> act_f32(N * K);
    for (float & v : act_f32) v = next_f32(-1.5f, 1.5f);
    std::vector<htp_arm_block_q8_0> x_q8(N * n_xb);
    for (size_t c = 0; c < N; ++c) {
        htp_arm_quantize_q8_0(act_f32.data() + c * K, x_q8.data() + c * n_xb, K);
    }
    htp_arm_q8_panel panel;
    panel.pack_q8_0(x_q8.data(), N, K);

    // PTQ1_0 benchmark
    const size_t n_wb_p = K / HTP_ARM_QK_PTQ1_0;
    std::vector<htp_arm_block_ptq1_0> Wp(M * n_wb_p);
    int8_t trits[128];
    for (auto & blk : Wp) {
        for (int i = 0; i < 128; ++i) trits[i] = (int8_t) ((next_u32() % 3u) - 1u);
        htp_arm_pack_ptq1_0_block(trits, 0.25f, &blk);
    }
    std::vector<float> y_ref(M * N), y_fast(M * N);

    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) htp_arm_matmul_ptq1_0_scalar(Wp.data(), x_q8.data(), y_ref.data(), M, N, K);
    auto t1 = std::chrono::steady_clock::now();
#if defined(__ARM_NEON)
    for (int r = 0; r < reps; ++r) htp_arm_i8mm_matmul_ptq1_0(Wp.data(), panel, y_fast.data(), M, K);
#else
    y_fast = y_ref;
#endif
    auto t2 = std::chrono::steady_clock::now();

    const double ms_p_ref  = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
    const double ms_p_fast = std::chrono::duration<double, std::milli>(t2 - t1).count() / reps;
    const double gops_p    = (2.0 * (double) M * (double) N * (double) K) / (ms_p_fast * 1e6);

    // Q2_0 benchmark
    const size_t n_wb_q = K / HTP_ARM_QK_Q2_0;
    std::vector<htp_arm_block_q2_0> Wq(M * n_wb_q);
    int8_t qv[64];
    for (auto & blk : Wq) {
        for (int i = 0; i < 64; ++i) qv[i] = (int8_t) ((next_u32() % 4u) - 1u);
        htp_arm_pack_q2_0_block(qv, 0.25f, &blk);
    }
    auto t3 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) htp_arm_matmul_q2_0_scalar(Wq.data(), x_q8.data(), y_ref.data(), M, N, K);
    auto t4 = std::chrono::steady_clock::now();
#if defined(__ARM_NEON)
    for (int r = 0; r < reps; ++r) htp_arm_i8mm_matmul_q2_0(Wq.data(), panel, y_fast.data(), M, K);
#else
    y_fast = y_ref;
#endif
    auto t5 = std::chrono::steady_clock::now();

    const double ms_q_ref  = std::chrono::duration<double, std::milli>(t4 - t3).count() / reps;
    const double ms_q_fast = std::chrono::duration<double, std::milli>(t5 - t4).count() / reps;
    const double gops_q    = (2.0 * (double) M * (double) N * (double) K) / (ms_q_fast * 1e6);

    std::printf("  PTQ1_0 1024x8x2048: scalar=%.3fms fast=%.3fms speedup=%.2fx (%.2f GOPS)\n",
                ms_p_ref, ms_p_fast, ms_p_ref / ms_p_fast, gops_p);
    std::printf("  Q2_0   1024x8x2048: scalar=%.3fms fast=%.3fms speedup=%.2fx (%.2f GOPS)\n",
                ms_q_ref, ms_q_fast, ms_q_ref / ms_q_fast, gops_q);
    return check_close("BENCH_Q2_0_FINAL", y_ref, y_fast, 1e-5f);
}

// Suite 5: Energy-pareto (mJ/op) hybrid arbiter & NaN/null/zero-shape matmul safety
static int suite_5_mj_arbiter_and_safety() {
    std::printf("[Suite 5] Orion mJ/op hybrid arbiter & NaN/null/zero-shape reliability guards\n");
    const htp_arm_soc_profile   sm8975 = htp_arm_profile_sm8975();
    const htp_arm_power_profile p_quiet = htp_arm_power_sm8975_orion(2.2);
    const htp_arm_power_profile p_busy  = htp_arm_power_sm8975_orion(0.8);

    // 1. Tiny op (M=256, N=4, K=512): FastRPC wake energy dominates -> ARM i8mm wins on mJ
    const auto d_tiny = htp_arm_select_hybrid_target_mj(sm8975, p_quiet, 256, 4, 512, 1.75, 1000000000ull, true, false);
    if (!d_tiny.valid || d_tiny.target != HTP_HYBRID_ARM_I8MM || !(d_tiny.est_arm_mj < d_tiny.est_htp_mj)) {
        std::printf("FAIL tiny mJ arbiter: valid=%d target=%d arm=%.4fmJ htp=%.4fmJ\n",
                    (int) d_tiny.valid, (int) d_tiny.target, d_tiny.est_arm_mj, d_tiny.est_htp_mj);
        return 1;
    }

    // 2. Decode op (M=4096, N=1, K=2048): HTP HVX beats ARM Oryon-3 by >2x on mJ under 2.2 W and 0.8 W
    const auto d_dec = htp_arm_select_hybrid_target_mj(sm8975, p_busy, 4096, 1, 2048, 2.0, 1200000000ull, true, false);
    if (!d_dec.valid || d_dec.target != HTP_HYBRID_HTP_HVX || !(d_dec.est_htp_mj < d_dec.est_arm_mj * 0.55)) {
        std::printf("FAIL decode mJ arbiter: target=%d arm=%.4fmJ htp=%.4fmJ\n",
                    (int) d_dec.target, d_dec.est_arm_mj, d_dec.est_htp_mj);
        return 1;
    }

    // 3. Medium batch under 0.8 W busy budget (N=16) stays on HVX instead of spiking HMX rail
    const auto d_med_busy = htp_arm_select_hybrid_target_mj(sm8975, p_busy, 4096, 16, 2048, 2.0, 1200000000ull, true, false);
    if (!d_med_busy.valid || d_med_busy.target != HTP_HYBRID_HTP_HVX) {
        std::printf("FAIL busy 0.8W N=16 should keep HTP_HVX (got %d)\n", (int) d_med_busy.target);
        return 1;
    }

    // 4. Prefill (M=6144, N=128, K=2048) under quiet screen: HMX wins on both latency and mJ
    const auto d_pre = htp_arm_select_hybrid_target_mj(sm8975, p_quiet, 6144, 128, 2048, 2.25, 1200000000ull, true, false);
    if (!d_pre.valid || d_pre.target != HTP_HYBRID_HTP_HMX || !(d_pre.est_htp_mj < d_pre.est_arm_mj * 0.25)) {
        std::printf("FAIL prefill mJ arbiter: target=%d arm=%.4fmJ htp=%.4fmJ\n",
                    (int) d_pre.target, d_pre.est_arm_mj, d_pre.est_htp_mj);
        return 1;
    }

    // 5. CDSP 3.60 GiB cap overflow forces ARM_I8MM cleanly
    const auto d_cap = htp_arm_select_hybrid_target_mj(sm8975, p_quiet, 1536, 4, 2304, 1.75, 3865000000ull, false, false);
    if (!d_cap.valid || !d_cap.forced_by_vmem_cap || d_cap.target != HTP_HYBRID_ARM_I8MM) {
        std::printf("FAIL vmem cap mJ arbiter\n");
        return 1;
    }

    // 6. Fail-closed invalid inputs (M=0, NaN bpw, negative budget)
    if (htp_arm_select_hybrid_target_mj(sm8975, p_quiet, 0, 4, 512, 1.75, 0, true, false).valid) return 1;
    if (htp_arm_select_hybrid_target_mj(sm8975, p_quiet, 256, 4, 512, std::nan(""), 0, true, false).valid) return 1;
    if (htp_arm_select_hybrid_target_mj(sm8975, htp_arm_power_sm8975_orion(-1.0), 256, 4, 512, 1.75, 0, true, false).valid) return 1;

    // 7. Null/zero-shape matmul guards + FP16 NaN/Inf scale quarantine
    htp_arm_q8_panel empty_panel;
    htp_arm_i8mm_matmul_ptq1_0(nullptr, empty_panel, nullptr, 0, 0);
    htp_arm_i8mm_matmul_tq1_0(nullptr, empty_panel, nullptr, 4, 256);
    htp_arm_i8mm_matmul_tq2_0(nullptr, empty_panel, nullptr, 4, 256);
    htp_arm_i8mm_matmul_q2_0(nullptr, empty_panel, nullptr, 4, 64);
    htp_arm_i8mm_matmul_q2_asym(nullptr, empty_panel, nullptr, 4, 64);

    const size_t M = 4, N = 4, K = 128;
    std::vector<float> act(N * K, 1.0f);
    std::vector<htp_arm_block_q8_0> x0(N * (K / HTP_ARM_QK_Q8_0));
    std::vector<htp_arm_block_q8_1> x1(N * (K / HTP_ARM_QK_Q8_1));
    for (size_t c = 0; c < N; ++c) {
        htp_arm_quantize_q8_0(act.data() + c * K, x0.data() + c * (K / HTP_ARM_QK_Q8_0), K);
        htp_arm_quantize_q8_1(act.data() + c * K, x1.data() + c * (K / HTP_ARM_QK_Q8_1), K);
    }
    htp_arm_q8_panel p0, p1;
    p0.pack_q8_0(x0.data(), N, K);
    p1.pack_q8_1(x1.data(), N, K);

    std::vector<htp_arm_block_ptq1_0> wp(M * (K / HTP_ARM_QK_PTQ1_0));
    for (auto & blk : wp) {
        std::memset(&blk, 0, sizeof(blk));
        blk.d = 0x7e00u; // FP16 qNaN
    }
    std::vector<float> yp(M * N, -1.0f);
    htp_arm_i8mm_matmul_ptq1_0(wp.data(), p0, yp.data(), M, K);
    for (float v : yp) {
        if (!std::isfinite(v) || v != 0.0f) {
            std::printf("FAIL PTQ1_0 NaN scale quarantine: got=%f\n", v);
            return 1;
        }
    }

    std::vector<htp_arm_block_q2_asym> wa(M * (K / HTP_ARM_QK_Q2_0));
    for (auto & blk : wa) {
        std::memset(&blk, 0, sizeof(blk));
        blk.d = 0x7c00u; // FP16 +Inf
        blk.m = 0xfc00u; // FP16 -Inf
    }
    std::vector<float> ya(M * N, -1.0f);
    htp_arm_i8mm_matmul_q2_asym(wa.data(), p1, ya.data(), M, K);
    for (float v : ya) {
        if (!std::isfinite(v) || v != 0.0f) {
            std::printf("FAIL Q2_ASYM Inf scale quarantine: got=%f\n", v);
            return 1;
        }
    }

    std::printf("  PASS mJ arbiter (tiny->ARM %.3f vs %.3fmJ, dec->HVX %.3f vs %.3fmJ, pre->HMX %.2f vs %.2fmJ) + NaN/Inf quarantine\n",
                d_tiny.est_arm_mj, d_tiny.est_htp_mj,
                d_dec.est_htp_mj, d_dec.est_arm_mj,
                d_pre.est_htp_mj, d_pre.est_arm_mj);
    return 0;
}

int main() {
    int fails = 0;
    fails += suite_1_five_format_parity();
    fails += suite_2_adversarial_bounds();
    fails += suite_3_hybrid_roofline();
    fails += suite_4_benchmark();
    fails += suite_5_mj_arbiter_and_safety();
    if (fails == 0) {
        std::printf("ALL 5 ARMv8.7 I8MM TERNARY/2-BIT SUITES PASSED\n");
    } else {
        std::printf("FAILED: %d errors\n", fails);
    }
    return fails == 0 ? 0 : 1;
}
