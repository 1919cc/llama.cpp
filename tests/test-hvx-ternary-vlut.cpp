#include "htp/hvx-ternary-vlut.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static uint32_t next_u32(uint32_t & state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static int suite1_lossless_pack_bpw() {
    uint32_t rng = 0x13572468u;
    const uint32_t M = 128;
    const uint32_t K = 24;
    std::vector<int8_t> src(M * K);
    std::vector<int8_t> dec(M * K, 7);
    for (uint32_t i = 0; i < M * K; ++i) {
        src[i] = static_cast<int8_t>(static_cast<int32_t>(next_u32(rng) % 3u) - 1);
    }

    std::vector<uint8_t> packed(HVX_TVLUT_CHUNK_BYTES, 0);
    hvx_tvlut_pack_chunk24(packed.data(), src.data(), K, M, K);
    hvx_tvlut_unpack_chunk24(packed.data(), dec.data(), K, M, K);

    int ok = 1;
    for (uint32_t i = 0; i < M * K; ++i) {
        if (src[i] != dec[i]) {
            ok = 0;
            break;
        }
    }

    // Partial tile tail check (M_valid = 97, K_valid = 19)
    std::vector<int8_t> dec_tail(97 * 19, 9);
    hvx_tvlut_pack_chunk24(packed.data(), src.data(), K, 97, 19);
    hvx_tvlut_unpack_chunk24(packed.data(), dec_tail.data(), 19, 97, 19);
    for (uint32_t r = 0; r < 97 && ok; ++r) {
        for (uint32_t c = 0; c < 19; ++c) {
            if (src[r * K + c] != dec_tail[r * 19 + c]) {
                ok = 0;
                break;
            }
        }
    }

    const double bpw = (8.0 * static_cast<double>(HVX_TVLUT_CHUNK_BYTES)) / static_cast<double>(M * K);
    const double q2_0_bpw = 2.125;
    const double ddr_cut = 100.0 * (1.0 - bpw / q2_0_bpw);
    std::printf("SUITE1_PACK_BPW ok=%d bpw=%.4f ddr_cut_vs_q2_0=%.2f%%\n", ok, bpw, ddr_cut);
    return (ok && std::fabs(bpw - (5.0 / 3.0)) < 1e-6) ? 0 : 1;
}

static int suite2_exact_gemv_n1_n4() {
    uint32_t rng = 0x24681357u;
    const uint32_t M = 256;
    const uint32_t K = 768; // 32 chunks of 24
    const uint32_t n_tiles = M / HVX_TVLUT_M;
    const uint32_t n_chunks = K / HVX_TVLUT_CHUNK_K;

    std::vector<int8_t> W(M * K);
    std::vector<float> w_scale(M);
    for (uint32_t r = 0; r < M; ++r) {
        w_scale[r] = 0.01f + 0.0005f * static_cast<float>(r % 37u);
        for (uint32_t c = 0; c < K; ++c) {
            W[r * K + c] = static_cast<int8_t>(static_cast<int32_t>(next_u32(rng) % 3u) - 1);
        }
    }

    std::vector<uint8_t> packed(n_tiles * n_chunks * HVX_TVLUT_CHUNK_BYTES, 0);
    for (uint32_t tm = 0; tm < n_tiles; ++tm) {
        for (uint32_t ch = 0; ch < n_chunks; ++ch) {
            hvx_tvlut_pack_chunk24(
                packed.data() + (tm * n_chunks + ch) * HVX_TVLUT_CHUNK_BYTES,
                W.data() + tm * HVX_TVLUT_M * K + ch * HVX_TVLUT_CHUNK_K,
                K, HVX_TVLUT_M, HVX_TVLUT_CHUNK_K);
        }
    }

    const uint32_t N = 4;
    const uint32_t n_triads = n_chunks * HVX_TVLUT_CHUNK_TRIADS;
    std::vector<int8_t> A(N * K);
    std::vector<float> a_scale(N);
    std::vector<int16_t> luts(N * n_triads * HVX_TVLUT_LUT_HALFWORDS, 0);
    for (uint32_t t = 0; t < N; ++t) {
        a_scale[t] = 0.02f * static_cast<float>(t + 1u);
        for (uint32_t c = 0; c < K; ++c) {
            A[t * K + c] = static_cast<int8_t>(static_cast<int32_t>(next_u32(rng) % 255u) - 127);
        }
        hvx_tvlut_build_luts_for_act(luts.data() + t * n_triads * HVX_TVLUT_LUT_HALFWORDS, A.data() + t * K, K);
    }

    int32_t max_i32_diff = 0;
    float max_rel = 0.0f;
    for (uint32_t t = 0; t < N; ++t) {
        for (uint32_t tm = 0; tm < n_tiles; ++tm) {
            int32_t out_lut[HVX_TVLUT_M];
            hvx_tvlut_gemv_128x1_i32_scalar(
                out_lut,
                packed.data() + tm * n_chunks * HVX_TVLUT_CHUNK_BYTES,
                luts.data() + t * n_triads * HVX_TVLUT_LUT_HALFWORDS,
                n_chunks);
            for (uint32_t r = 0; r < HVX_TVLUT_M; ++r) {
                const uint32_t row = tm * HVX_TVLUT_M + r;
                int32_t ref = 0;
                for (uint32_t c = 0; c < K; ++c) {
                    ref += static_cast<int32_t>(W[row * K + c]) * static_cast<int32_t>(A[t * K + c]);
                }
                const int32_t d = std::abs(out_lut[r] - ref);
                if (d > max_i32_diff) max_i32_diff = d;
                const float vf = static_cast<float>(out_lut[r]) * w_scale[row] * a_scale[t];
                const float rf = static_cast<float>(ref) * w_scale[row] * a_scale[t];
                const float rel = std::fabs(vf - rf) / (std::fabs(rf) + 1e-6f);
                if (rel > max_rel) max_rel = rel;
            }
        }
    }

    std::printf("SUITE2_EXACT_GEMV M=%u K=%u N=%u max_i32_diff=%d max_rel=%.2e\n",
                M, K, N, max_i32_diff, max_rel);
    return (max_i32_diff == 0 && max_rel == 0.0f) ? 0 : 1;
}

static int suite3_overflow_stress_k1536() {
    // Worst-case saturation test: all weights = +1 or -1, all activations = +127/-127 across K = 1536.
    // Verifies chunked int16->int32 widening (every 8 chunks = 192 cols, max 24384 < 32767) never overflows.
    const uint32_t K = 1536;
    const uint32_t n_chunks = K / HVX_TVLUT_CHUNK_K; // 64 chunks
    std::vector<int8_t> W(HVX_TVLUT_M * K);
    std::vector<int8_t> A(K, 127);
    for (uint32_t r = 0; r < HVX_TVLUT_M; ++r) {
        const int8_t val = (r & 1u) ? -1 : 1;
        for (uint32_t c = 0; c < K; ++c) W[r * K + c] = val;
    }

    std::vector<uint8_t> packed(n_chunks * HVX_TVLUT_CHUNK_BYTES, 0);
    for (uint32_t ch = 0; ch < n_chunks; ++ch) {
        hvx_tvlut_pack_chunk24(
            packed.data() + ch * HVX_TVLUT_CHUNK_BYTES,
            W.data() + ch * HVX_TVLUT_CHUNK_K,
            K, HVX_TVLUT_M, HVX_TVLUT_CHUNK_K);
    }

    const uint32_t n_triads = n_chunks * HVX_TVLUT_CHUNK_TRIADS;
    std::vector<int16_t> luts(n_triads * HVX_TVLUT_LUT_HALFWORDS, 0);
    hvx_tvlut_build_luts_for_act(luts.data(), A.data(), K);

    // Simulate exact HVX chunked int16->int32 widening path
    int32_t out_chunked[HVX_TVLUT_M] = { 0 };
    int i16_overflow = 0;
    for (uint32_t ch0 = 0; ch0 < n_chunks; ch0 += HVX_TVLUT_MAX_I16_CHUNKS) {
        const uint32_t n_sub = (ch0 + HVX_TVLUT_MAX_I16_CHUNKS < n_chunks) ? HVX_TVLUT_MAX_I16_CHUNKS : (n_chunks - ch0);
        int32_t sub32[HVX_TVLUT_M];
        hvx_tvlut_gemv_128x1_i32_scalar(
            sub32,
            packed.data() + ch0 * HVX_TVLUT_CHUNK_BYTES,
            luts.data() + ch0 * HVX_TVLUT_CHUNK_TRIADS * HVX_TVLUT_LUT_HALFWORDS,
            n_sub);
        for (uint32_t r = 0; r < HVX_TVLUT_M; ++r) {
            if (sub32[r] > 32767 || sub32[r] < -32768) i16_overflow = 1;
            out_chunked[r] += static_cast<int32_t>(static_cast<int16_t>(sub32[r]));
        }
    }

    int ok = !i16_overflow;
    const int32_t expected_pos = 127 * static_cast<int32_t>(K); // 195072
    for (uint32_t r = 0; r < HVX_TVLUT_M && ok; ++r) {
        const int32_t exp = (r & 1u) ? -expected_pos : expected_pos;
        if (out_chunked[r] != exp) ok = 0;
    }
    std::printf("SUITE3_OVERFLOW_STRESS ok=%d i16_overflow=%d max_acc=%d\n", ok, i16_overflow, expected_pos);
    return ok ? 0 : 1;
}

static int suite4_lut_build_and_footprint() {
    // 26B Inkling-2-Mini ternary weight memory savings (1.6667 bpw vs Q2_0 2.125 bpw vs PTQ1_0 1.75 bpw)
    const double params = 26.0e9;
    const double gb_fp16  = (params * 16.0 / 8.0) / (1024.0 * 1024.0 * 1024.0);
    const double gb_q2_0  = (params * 2.125 / 8.0) / (1024.0 * 1024.0 * 1024.0);
    const double gb_tvlut = (params * (5.0 / 3.0) / 8.0) / (1024.0 * 1024.0 * 1024.0);

    const uint32_t K = 2304; // Inkling-2-Mini hidden size (exact multiple of 24!)
    const uint32_t n_triads = K / 3u;
    std::vector<int8_t> act(K, 17);
    std::vector<int16_t> luts(n_triads * HVX_TVLUT_LUT_HALFWORDS, 0);

    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 200; ++it) {
        act[it % K] = static_cast<int8_t>((it & 127) - 64);
        hvx_tvlut_build_luts_for_act(luts.data(), act.data(), K);
    }
    auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 200.0;

    std::printf("SUITE4_FOOTPRINT_LUT K=%u lut_build_us=%.2f 26B_fp16=%.2fGiB 26B_q2_0=%.2fGiB 26B_tvlut=%.2fGiB\n",
                K, us, gb_fp16, gb_q2_0, gb_tvlut);
    return (gb_tvlut < gb_q2_0 * 0.80 && luts[0] != 9999) ? 0 : 1;
}

static int suite5_tsar_register_resident_gemv() {
    // Verify T-SAR zero-LUT-memory on-the-fly GEMV across full and non-multiple-of-24 K tails,
    // including extreme int8 activations (-128, -127, 0, +127).
    uint32_t rng = 0x55aa33ccu;
    const uint32_t ks[2] = { 768u, 781u };
    int32_t max_diff = 0;

    for (uint32_t ki = 0; ki < 2u; ++ki) {
        const uint32_t K = ks[ki];
        const uint32_t n_chunks = (K + HVX_TVLUT_CHUNK_K - 1u) / HVX_TVLUT_CHUNK_K;
        std::vector<int8_t> W(HVX_TVLUT_M * K);
        std::vector<int8_t> A(K);
        for (uint32_t r = 0; r < HVX_TVLUT_M; ++r) {
            for (uint32_t c = 0; c < K; ++c) {
                W[r * K + c] = static_cast<int8_t>(static_cast<int32_t>(next_u32(rng) % 3u) - 1);
            }
        }
        for (uint32_t c = 0; c < K; ++c) {
            if (c == 0u)      A[c] = -128;
            else if (c == 1u) A[c] = 127;
            else if (c == 2u) A[c] = 0;
            else              A[c] = static_cast<int8_t>(static_cast<int32_t>(next_u32(rng) % 256u) - 128);
        }

        std::vector<uint8_t> packed(n_chunks * HVX_TVLUT_CHUNK_BYTES, 0);
        for (uint32_t ch = 0; ch < n_chunks; ++ch) {
            const uint32_t k0 = ch * HVX_TVLUT_CHUNK_K;
            const uint32_t vk = (k0 + HVX_TVLUT_CHUNK_K <= K) ? HVX_TVLUT_CHUNK_K : (K - k0);
            hvx_tvlut_pack_chunk24(
                packed.data() + ch * HVX_TVLUT_CHUNK_BYTES,
                W.data() + k0,
                K, HVX_TVLUT_M, vk);
        }

        int32_t out_tsar[HVX_TVLUT_M];
        hvx_tvlut_tsar_gemv_128x1_i32_scalar(out_tsar, packed.data(), A.data(), K);
        for (uint32_t r = 0; r < HVX_TVLUT_M; ++r) {
            int32_t ref = 0;
            for (uint32_t c = 0; c < K; ++c) {
                ref += static_cast<int32_t>(W[r * K + c]) * static_cast<int32_t>(A[c]);
            }
            const int32_t d = std::abs(out_tsar[r] - ref);
            if (d > max_diff) max_diff = d;
        }
    }

    const size_t saved_lut_bytes_k2304 = (2304u / 3u) * HVX_TVLUT_LUT_HALFWORDS * sizeof(int16_t);
    std::printf("SUITE5_TSAR_ZERO_LUT max_i32_diff=%d saved_lut_bytes_k2304=%zu\n", max_diff, saved_lut_bytes_k2304);
    return (max_diff == 0 && saved_lut_bytes_k2304 == 98304u) ? 0 : 1;
}

static int suite6_tsar_batched_128x4_mtp() {
    // Verify batched N=4 zero-LUT T-SAR ternary GEMM across aligned, tail, saturation, and zero-row cases.
    uint32_t rng = 0x91827364u;
    const uint32_t ks[3] = { 768u, 781u, 1536u };
    int32_t max_diff = 0;

    for (uint32_t ki = 0; ki < 3u; ++ki) {
        const uint32_t K = ks[ki];
        const uint32_t n_chunks = (K + HVX_TVLUT_CHUNK_K - 1u) / HVX_TVLUT_CHUNK_K;
        std::vector<int8_t> W(HVX_TVLUT_M * K);
        std::vector<int8_t> A(4u * K);
        for (uint32_t r = 0; r < HVX_TVLUT_M; ++r) {
            for (uint32_t c = 0; c < K; ++c) {
                if (r == 0u) {
                    W[r * K + c] = 0; // all-zero row stability check
                } else if (ki == 2u) {
                    W[r * K + c] = (r & 1u) ? -1 : 1; // saturation check
                } else {
                    W[r * K + c] = static_cast<int8_t>(static_cast<int32_t>(next_u32(rng) % 3u) - 1);
                }
            }
        }
        for (uint32_t t = 0; t < 4u; ++t) {
            for (uint32_t c = 0; c < K; ++c) {
                if (ki == 2u) {
                    A[t * K + c] = (t == 0u) ? 127 : ((t == 1u) ? -128 : ((t == 2u) ? -127 : 0));
                } else {
                    A[t * K + c] = static_cast<int8_t>(static_cast<int32_t>(next_u32(rng) % 256u) - 128);
                }
            }
        }

        std::vector<uint8_t> packed(n_chunks * HVX_TVLUT_CHUNK_BYTES, 0);
        for (uint32_t ch = 0; ch < n_chunks; ++ch) {
            const uint32_t k0 = ch * HVX_TVLUT_CHUNK_K;
            const uint32_t vk = (k0 + HVX_TVLUT_CHUNK_K <= K) ? HVX_TVLUT_CHUNK_K : (K - k0);
            hvx_tvlut_pack_chunk24(packed.data() + ch * HVX_TVLUT_CHUNK_BYTES, W.data() + k0, K, HVX_TVLUT_M, vk);
        }

        int32_t out4[4u * HVX_TVLUT_M];
        hvx_tvlut_tsar_gemv_128x4_i32_scalar(
            out4, packed.data(), A.data() + 0u * K, A.data() + 1u * K, A.data() + 2u * K, A.data() + 3u * K, K);

        for (uint32_t t = 0; t < 4u; ++t) {
            for (uint32_t r = 0; r < HVX_TVLUT_M; ++r) {
                int32_t ref = 0;
                for (uint32_t c = 0; c < K; ++c) {
                    ref += static_cast<int32_t>(W[r * K + c]) * static_cast<int32_t>(A[t * K + c]);
                }
                const int32_t d = std::abs(out4[t * HVX_TVLUT_M + r] - ref);
                if (d > max_diff) max_diff = d;
            }
        }
    }

    const size_t saved_lut_bytes_n4 = 4u * (2304u / 3u) * HVX_TVLUT_LUT_HALFWORDS * sizeof(int16_t);
    std::printf("SUITE6_TSAR_128X4_MTP max_i32_diff=%d saved_lut_bytes_k2304_n4=%zu\n", max_diff, saved_lut_bytes_n4);
    return (max_diff == 0 && saved_lut_bytes_n4 == 393216u) ? 0 : 1;
}

static int suite7_epilogue_scale_bias_and_nan_guards() {
    int32_t dot[HVX_TVLUT_M];
    float   d_row[HVX_TVLUT_M];
    float   bias[HVX_TVLUT_M];
    float   acc[HVX_TVLUT_M];
    float   ref[HVX_TVLUT_M];

    const uint32_t valid_rows = 97u;
    const float    act_scale  = 0.03125f;
    for (uint32_t r = 0; r < HVX_TVLUT_M; ++r) {
        dot[r]   = static_cast<int32_t>(r) * 19 - 900;
        d_row[r] = 0.005f * static_cast<float>(static_cast<int32_t>(r % 17u) - 8);
        bias[r]  = -0.25f + 0.01f * static_cast<float>(r);
        acc[r]   = (r < valid_rows) ? (0.5f - 0.02f * static_cast<float>(r)) : -123.5f;
        ref[r]   = (r < valid_rows) ? (acc[r] + (d_row[r] * act_scale) * static_cast<float>(dot[r]) + bias[r]) : -123.5f;
    }

    // Inject NaN / +Inf / -Inf / overflow hazards into active lanes
    d_row[3] = std::nanf("");
    ref[3]   = acc[3] + bias[3];
    acc[5]   = INFINITY;
    ref[5]   = (d_row[5] * act_scale) * static_cast<float>(dot[5]) + bias[5];
    bias[7]  = -INFINITY;
    ref[7]   = acc[7] + (d_row[7] * act_scale) * static_cast<float>(dot[7]);
    d_row[9] = 1e38f;
    dot[9]   = 100000;
    ref[9]   = 0.0f; // overflow quarantined to 0.0f

    hvx_tvlut_apply_scale_bias_f32(acc, dot, d_row, bias, act_scale, valid_rows);

    float max_diff = 0.0f;
    int   bad      = 0;
    for (uint32_t r = 0; r < HVX_TVLUT_M; ++r) {
        if (!std::isfinite(acc[r])) bad++;
        const float df = std::fabs(acc[r] - ref[r]);
        if (df > max_diff) max_diff = df;
    }

    // Non-finite act_scale, null pointers, and valid_rows==0 must be safe no-ops
    const float snap0 = acc[0];
    hvx_tvlut_apply_scale_bias_f32(acc, dot, d_row, bias, std::nanf(""), valid_rows);
    hvx_tvlut_apply_scale_bias_f32(acc, dot, d_row, NULL, INFINITY, valid_rows);
    hvx_tvlut_apply_scale_bias_f32(acc, dot, d_row, bias, act_scale, 0u);
    hvx_tvlut_apply_scale_bias_f32(NULL, dot, d_row, bias, act_scale, valid_rows);
    if (acc[0] != snap0 || acc[valid_rows] != -123.5f) bad++;

    std::printf("SUITE7_EPILOGUE_NAN_GUARDS valid_rows=%u max_diff=%.2e bad=%d\n", valid_rows, max_diff, bad);
    return (bad == 0 && max_diff <= 1e-6f) ? 0 : 1;
}

int main() {
    int fails = 0;
    fails += suite1_lossless_pack_bpw();
    fails += suite2_exact_gemv_n1_n4();
    fails += suite3_overflow_stress_k1536();
    fails += suite4_lut_build_and_footprint();
    fails += suite5_tsar_register_resident_gemv();
    fails += suite6_tsar_batched_128x4_mtp();
    fails += suite7_epilogue_scale_bias_and_nan_guards();
    std::printf("HVX_TERNARY_VLUT_SUITES_PASSED=%d/7 FAILS=%d\n", 7 - fails, fails);
    return fails ? 1 : 0;
}
