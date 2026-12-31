#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>

#include "htp/hvx-bitcos-ternary.h"

static uint16_t f32_to_f16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((u >> 23) & 0xffu) - 127;
    const uint32_t mant = u & 0x7fffffu;
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7bffu);
    if (exp < -14) return static_cast<uint16_t>(sign);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 15) << 10) | (mant >> 13));
}

static int suite1_compact_stream_bpw_and_roundtrip() {
    const double densities[4] = { 0.33, 0.50, 0.65, 0.75 };
    double measured_bpw[4] = {};
    uint32_t rng = 0x2468ACE1u;

    for (int d = 0; d < 4; ++d) {
        const uint32_t thresh = static_cast<uint32_t>(densities[d] * 1000.0);
        const uint32_t n_blocks = 256;
        std::vector<int8_t> trits(n_blocks * HVX_BITCOS_QK);
        std::vector<uint8_t> stream(n_blocks * HVX_BITCOS_MAX_COMPACT_B);
        std::vector<uint32_t> offs(n_blocks);
        std::vector<uint16_t> scales(n_blocks);

        uint32_t pos = 0;
        for (uint32_t b = 0; b < n_blocks; ++b) {
            offs[b]   = pos;
            scales[b] = f32_to_f16_bits(0.01f * static_cast<float>((b % 31u) + 1u));
            int8_t * tb = trits.data() + b * HVX_BITCOS_QK;
            for (uint32_t j = 0; j < HVX_BITCOS_QK; ++j) {
                rng = rng * 1664525u + 1013904223u;
                const uint32_t v = (rng >> 16) % 1000u;
                if (v < thresh) {
                    tb[j] = 0;
                } else {
                    tb[j] = (v & 1u) ? 1 : -1;
                }
            }
            pos += hvx_bitcos_pack_compact_block128(stream.data() + pos, tb, scales[b]);
        }
        measured_bpw[d] = (static_cast<double>(pos) * 8.0) / static_cast<double>(n_blocks * HVX_BITCOS_QK);

        // Unpack first 128 blocks via 128x128 tile unpacker and verify lossless round-trip
        std::vector<uint8_t> tiles(HVX_BITCOS_GROUPS_PER_QK * HVX_BITCOS_TILE_BYTES, 0);
        std::vector<uint16_t> out_scales(HVX_BITCOS_M, 0);
        hvx_bitcos_unpack_compact_128x128_to_tiles(tiles.data(), out_scales.data(), stream.data(), offs.data(), HVX_BITCOS_M);

        std::vector<int8_t> rec(HVX_BITCOS_M * HVX_BITCOS_QK, 0);
        for (uint32_t g = 0; g < HVX_BITCOS_GROUPS_PER_QK; ++g) {
            hvx_bitcos_unpack_tile128x8(
                tiles.data() + g * HVX_BITCOS_TILE_BYTES,
                rec.data() + g * HVX_BITCOS_GROUP_K,
                HVX_BITCOS_QK, HVX_BITCOS_M, HVX_BITCOS_GROUP_K);
        }
        if (std::memcmp(rec.data(), trits.data(), HVX_BITCOS_M * HVX_BITCOS_QK) != 0) {
            std::printf("[Suite 1] FAIL: trit mismatch at density=%.2f\n", densities[d]);
            return 1;
        }
        if (std::memcmp(out_scales.data(), scales.data(), HVX_BITCOS_M * sizeof(uint16_t)) != 0) {
            std::printf("[Suite 1] FAIL: scale mismatch at density=%.2f\n", densities[d]);
            return 1;
        }
    }

    const double ddr_cut_q2 = (1.0 - measured_bpw[2] / 2.125) * 100.0;
    std::printf("[Suite 1] Compact BITCOS bpw: z33=%.3f z50=%.3f z65=%.3f z75=%.3f (vs Q2_0 -%.1f%% at z65) lossless=1\n",
        measured_bpw[0], measured_bpw[1], measured_bpw[2], measured_bpw[3], ddr_cut_q2);

    if (measured_bpw[2] >= 1.58 || measured_bpw[3] >= 1.45) return 1;
    return 0;
}

static int suite2_exact_gemv_and_tail_padding() {
    const uint32_t valid_rows = 113;
    const uint32_t k_cols     = 512;
    const uint32_t valid_k    = 509;
    const uint32_t n_groups   = k_cols / HVX_BITCOS_GROUP_K;

    std::vector<int8_t> w(valid_rows * k_cols, 0);
    std::vector<int8_t> act(k_cols, 0);
    uint32_t rng = 0x99887766u;
    for (uint32_t r = 0; r < valid_rows; ++r) {
        for (uint32_t k = 0; k < valid_k; ++k) {
            rng = rng * 1664525u + 1013904223u;
            const uint32_t v = (rng >> 20) % 3u;
            w[r * k_cols + k] = static_cast<int8_t>(static_cast<int32_t>(v) - 1);
        }
    }
    for (uint32_t k = 0; k < k_cols; ++k) {
        rng = rng * 1664525u + 1013904223u;
        act[k] = static_cast<int8_t>(static_cast<int32_t>((rng >> 24) % 255u) - 127);
    }

    std::vector<uint8_t> tiles(n_groups * HVX_BITCOS_TILE_BYTES, 0);
    for (uint32_t g = 0; g < n_groups; ++g) {
        const uint32_t k0 = g * HVX_BITCOS_GROUP_K;
        const uint32_t vk = (k0 < valid_k) ? ((valid_k - k0 < 8u) ? (valid_k - k0) : 8u) : 0u;
        hvx_bitcos_pack_tile128x8(tiles.data() + g * HVX_BITCOS_TILE_BYTES, w.data() + k0, k_cols, valid_rows, vk);
    }

    std::vector<int16_t> luts((k_cols / 4u) * HVX_BITCOS_LUT_HALFWORDS, 0);
    hvx_bitcos_build_luts_for_act(luts.data(), act.data(), k_cols);

    int32_t out[HVX_BITCOS_M] = {};
    hvx_bitcos_gemv_128x1_i32_scalar(out, tiles.data(), luts.data(), n_groups);

    int32_t max_diff = 0;
    for (uint32_t r = 0; r < HVX_BITCOS_M; ++r) {
        int32_t ref = 0;
        if (r < valid_rows) {
            for (uint32_t k = 0; k < valid_k; ++k) {
                ref += static_cast<int32_t>(w[r * k_cols + k]) * static_cast<int32_t>(act[k]);
            }
        }
        const int32_t diff = std::abs(out[r] - ref);
        if (diff > max_diff) max_diff = diff;
    }

    std::printf("[Suite 2] GEMV Exact & Tail Padding (M=%u/%u, K=%u/%u): max_i32_diff=%d\n",
        valid_rows, HVX_BITCOS_M, valid_k, k_cols, max_diff);
    return (max_diff == 0) ? 0 : 1;
}

static int suite3_worst_case_overflow_and_allzero() {
    // K = 1536 (12 x QK=128 blocks) with all weights +1/-1 and all acts +127/-127
    const uint32_t k_cols   = 1536;
    const uint32_t n_groups = k_cols / HVX_BITCOS_GROUP_K;
    std::vector<int8_t> w(HVX_BITCOS_M * k_cols, 0);
    std::vector<int8_t> act(k_cols, 127);

    for (uint32_t r = 0; r < HVX_BITCOS_M; ++r) {
        const int8_t val = (r == 0) ? 1 : ((r == 1) ? -1 : ((r == 2) ? 0 : ((r & 1u) ? 1 : -1)));
        for (uint32_t k = 0; k < k_cols; ++k) {
            w[r * k_cols + k] = val;
        }
    }

    // Verify all-zero compact block fast path
    uint8_t zbuf[HVX_BITCOS_MAX_COMPACT_B] = {};
    const uint32_t zlen = hvx_bitcos_pack_compact_block128(zbuf, w.data() + 2 * k_cols, 0x3C00u);
    uint8_t pm[16], nm[16];
    uint16_t sc = 0;
    const uint32_t ulen = hvx_bitcos_unpack_compact_to_dual128(zbuf, pm, nm, &sc);
    if (zlen != 18u || ulen != 18u || sc != 0x3C00u) return 1;
    for (int i = 0; i < 16; ++i) {
        if (pm[i] != 0 || nm[i] != 0) return 1;
    }

    std::vector<uint8_t> tiles(n_groups * HVX_BITCOS_TILE_BYTES, 0);
    for (uint32_t g = 0; g < n_groups; ++g) {
        hvx_bitcos_pack_tile128x8(tiles.data() + g * HVX_BITCOS_TILE_BYTES, w.data() + g * 8u, k_cols, HVX_BITCOS_M, 8u);
    }
    std::vector<int16_t> luts((k_cols / 4u) * HVX_BITCOS_LUT_HALFWORDS, 0);
    hvx_bitcos_build_luts_for_act(luts.data(), act.data(), k_cols);

    int32_t out[HVX_BITCOS_M] = {};
    hvx_bitcos_gemv_128x1_i32_scalar(out, tiles.data(), luts.data(), n_groups);

    const int32_t expect_pos = static_cast<int32_t>(k_cols) * 127;
    std::printf("[Suite 3] Overflow & All-Zero Guard (K=%u): row0=%d row1=%d row2=%d expect=+/-%d zblock_bytes=%u\n",
        k_cols, out[0], out[1], out[2], expect_pos, zlen);
    if (out[0] != expect_pos || out[1] != -expect_pos || out[2] != 0) return 1;
    return 0;
}

static int suite4_lut_build_throughput() {
    const uint32_t k_cols = 2304; // Inkling-2-Mini / MiniCPM hidden_dim
    std::vector<int8_t> act(k_cols);
    for (uint32_t k = 0; k < k_cols; ++k) act[k] = static_cast<int8_t>(static_cast<int32_t>(k % 255u) - 127);
    std::vector<int16_t> luts((k_cols / 4u) * HVX_BITCOS_LUT_HALFWORDS, 0);

    const int iters = 2000;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        hvx_bitcos_build_luts_for_act(luts.data(), act.data(), k_cols);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    std::printf("[Suite 4] LUT Build (K=%u, %u nibbles): %.2f us/tok (chk=%d)\n",
        k_cols, k_cols / 4u, us, static_cast<int>(luts[30]));
    return (luts[30] == static_cast<int16_t>(act[0] + act[1] + act[2] + act[3])) ? 0 : 1;
}

static int suite5_tsar_zero_lut_gemv_and_batched() {
    const uint32_t valid_rows = 121;
    const uint32_t k_cols     = 1536;
    const uint32_t valid_k    = 1531;
    const uint32_t n_groups   = k_cols / HVX_BITCOS_GROUP_K;

    std::vector<int8_t> w(valid_rows * k_cols, 0);
    std::vector<int8_t> act0(k_cols), act1(k_cols), act2(k_cols), act3(k_cols);
    uint32_t rng = 0x55AA1234u;
    for (uint32_t r = 0; r < valid_rows; ++r) {
        for (uint32_t k = 0; k < valid_k; ++k) {
            rng = rng * 1664525u + 1013904223u;
            const uint32_t v = (rng >> 20) % 3u;
            w[r * k_cols + k] = (r == 5) ? 0 : static_cast<int8_t>(static_cast<int32_t>(v) - 1);
        }
    }
    int8_t * acts[4] = { act0.data(), act1.data(), act2.data(), act3.data() };
    for (int c = 0; c < 4; ++c) {
        for (uint32_t k = 0; k < k_cols; ++k) {
            rng = rng * 1664525u + 1013904223u;
            acts[c][k] = static_cast<int8_t>(static_cast<int32_t>((rng >> 24) % 255u) - 127);
        }
    }

    std::vector<uint8_t> tiles(n_groups * HVX_BITCOS_TILE_BYTES, 0);
    for (uint32_t g = 0; g < n_groups; ++g) {
        const uint32_t k0 = g * HVX_BITCOS_GROUP_K;
        const uint32_t vk = (k0 < valid_k) ? ((valid_k - k0 < 8u) ? (valid_k - k0) : 8u) : 0u;
        hvx_bitcos_pack_tile128x8(tiles.data() + g * HVX_BITCOS_TILE_BYTES, w.data() + k0, k_cols, valid_rows, vk);
    }

    int32_t out1[HVX_BITCOS_M] = {};
    int32_t out4[4u * HVX_BITCOS_M] = {};
    hvx_bitcos_tsar_gemv_128x1_i32_scalar(out1, tiles.data(), act0.data(), n_groups);
    hvx_bitcos_tsar_gemv_128x4_i32_scalar(out4, tiles.data(), act0.data(), act1.data(), act2.data(), act3.data(), n_groups);

    int32_t max_diff = 0;
    for (int c = 0; c < 4; ++c) {
        for (uint32_t r = 0; r < HVX_BITCOS_M; ++r) {
            int32_t ref = 0;
            if (r < valid_rows) {
                for (uint32_t k = 0; k < valid_k; ++k) {
                    ref += static_cast<int32_t>(w[r * k_cols + k]) * static_cast<int32_t>(acts[c][k]);
                }
            }
            const int32_t d4 = std::abs(out4[c * HVX_BITCOS_M + r] - ref);
            if (d4 > max_diff) max_diff = d4;
            if (c == 0) {
                const int32_t d1 = std::abs(out1[r] - ref);
                if (d1 > max_diff) max_diff = d1;
            }
        }
    }
    if (out1[5] != 0 || out4[5] != 0) max_diff += 1;

    std::printf("[Suite 5] T-SAR Zero-LUT 128x1 & 128x4 GEMV (K=%u/%u): max_diff=%d zero_row=%d\n",
        valid_k, k_cols, max_diff, out1[5]);
    return (max_diff == 0) ? 0 : 1;
}

static int suite6_fp16_scale_bias_epilogue_and_nan_guards() {
    int32_t  dot[HVX_BITCOS_M];
    uint16_t d_f16[HVX_BITCOS_M];
    float    bias[HVX_BITCOS_M];
    float    acc[HVX_BITCOS_M];
    float    ref[HVX_BITCOS_M];

    const uint32_t valid_rows = 109u;
    const float    act_scale  = 0.0625f;
    for (uint32_t r = 0; r < HVX_BITCOS_M; ++r) {
        dot[r] = static_cast<int32_t>(r) * 23 - 1100;
        const float s = (r == 2u) ? 0.0f : (0.015625f * static_cast<float>(static_cast<int32_t>(r % 19u) - 9));
        d_f16[r] = f32_to_f16_bits(s);
        bias[r]  = 0.125f - 0.005f * static_cast<float>(r);
        acc[r]   = (r < valid_rows) ? (-0.75f + 0.01f * static_cast<float>(r)) : 456.25f;
        const float df = hvx_bitcos_fp16_to_f32_safe(d_f16[r]);
        ref[r]   = (r < valid_rows) ? (acc[r] + (df * act_scale) * static_cast<float>(dot[r]) + bias[r]) : 456.25f;
    }

    // Exercise FP16 subnormal (0x0010 = 2^-20), FP16 NaN (0x7E00), FP16 +Inf (0x7C00), FP16 -Inf (0xFC00)
    d_f16[1] = 0x0010u; // subnormal = 16 * 2^-24 = 2^-20
    ref[1]   = acc[1] + (std::ldexp(1.0f, -20) * act_scale) * static_cast<float>(dot[1]) + bias[1];
    d_f16[3] = 0x7E00u; // FP16 qNaN -> 0.0f
    ref[3]   = acc[3] + bias[3];
    d_f16[4] = 0x7C00u; // FP16 +Inf -> 0.0f
    ref[4]   = acc[4] + bias[4];
    d_f16[5] = 0xFC00u; // FP16 -Inf -> 0.0f
    ref[5]   = acc[5] + bias[5];
    acc[6]   = std::nanf("");
    ref[6]   = (hvx_bitcos_fp16_to_f32_safe(d_f16[6]) * act_scale) * static_cast<float>(dot[6]) + bias[6];
    bias[7]  = INFINITY;
    ref[7]   = acc[7] + (hvx_bitcos_fp16_to_f32_safe(d_f16[7]) * act_scale) * static_cast<float>(dot[7]);

    hvx_bitcos_apply_fp16_scale_bias_f32(acc, dot, d_f16, bias, act_scale, valid_rows);

    float max_diff = 0.0f;
    int   bad      = 0;
    for (uint32_t r = 0; r < HVX_BITCOS_M; ++r) {
        if (!std::isfinite(acc[r])) bad++;
        const float df = std::fabs(acc[r] - ref[r]);
        if (df > max_diff) max_diff = df;
    }

    // Fail-safe no-op guards
    const float snap0 = acc[0];
    hvx_bitcos_apply_fp16_scale_bias_f32(acc, dot, d_f16, bias, std::nanf(""), valid_rows);
    hvx_bitcos_apply_fp16_scale_bias_f32(acc, dot, d_f16, NULL, -INFINITY, valid_rows);
    hvx_bitcos_apply_fp16_scale_bias_f32(acc, dot, d_f16, bias, act_scale, 0u);
    hvx_bitcos_apply_fp16_scale_bias_f32(NULL, dot, d_f16, bias, act_scale, valid_rows);
    if (acc[0] != snap0 || acc[valid_rows] != 456.25f) bad++;

    std::printf("[Suite 6] FP16-Scale Epilogue & NaN/Subnormal Guards (valid=%u): max_diff=%.2e bad=%d\n",
        valid_rows, max_diff, bad);
    return (bad == 0 && max_diff <= 1e-6f) ? 0 : 1;
}

int main() {
    int fails = 0;
    fails += suite1_compact_stream_bpw_and_roundtrip();
    fails += suite2_exact_gemv_and_tail_padding();
    fails += suite3_worst_case_overflow_and_allzero();
    fails += suite4_lut_build_throughput();
    fails += suite5_tsar_zero_lut_gemv_and_batched();
    fails += suite6_fp16_scale_bias_epilogue_and_nan_guards();
    std::printf("HVX_BITCOS_TERNARY_SUITES_PASSED=%d/6 FAILS=%d\n", 6 - fails, fails);
    return fails ? 1 : 0;
}
