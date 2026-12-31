#include "htp/hvx-ptq1-hmx.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <limits>
#include <vector>

static uint32_t xorshift32(uint32_t * s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

// Suite 1: Exhaustive 243-state base-3 magic-multiply decode & pack/unpack roundtrip
static bool test_suite1_exhaustive_base3() {
    for (uint32_t code = 0u; code < 243u; ++code) {
        int8_t t[5];
        hvx_ptq1_unpack5_scalar((uint8_t) code, t);

        // Compare against exact integer division / modulo 3
        uint32_t q = code;
        for (int k = 0; k < 5; ++k) {
            int8_t exp_t = (int8_t)((int32_t)(q % 3u) - 1);
            q /= 3u;
            if (t[k] != exp_t) {
                std::printf("  [FAIL] Suite 1: code=%u trit=%d got=%d exp=%d\n", code, k, (int) t[k], (int) exp_t);
                return false;
            }
        }
        uint8_t repacked = hvx_ptq1_pack5(t[0], t[1], t[2], t[3], t[4]);
        if (repacked != (uint8_t) code) {
            std::printf("  [FAIL] Suite 1: roundtrip mismatch code=%u got=%u\n", code, (unsigned) repacked);
            return false;
        }
    }

    // Verify 16-group (10,240 weights) pack + decode + fused sum_w/l1_w consistency
    const uint32_t n_groups = 16u;
    std::vector<int8_t>  trits(n_groups * HVX_PTQ1_GROUP_WEIGHTS);
    std::vector<uint8_t> packed(n_groups * HVX_PTQ1_STRIPE_LANES);
    std::vector<int8_t>  dst_i8(n_groups * HVX_PTQ1_GROUP_WEIGHTS);
    int8_t  q_scales[32];
    int32_t sum_w[32], l1_w[32];

    uint32_t rng = 0x13572468u;
    for (size_t i = 0; i < trits.size(); ++i) {
        trits[i] = (int8_t)((int32_t)(xorshift32(&rng) % 3u) - 1);
    }
    for (int c = 0; c < 32; ++c) {
        q_scales[c] = (int8_t)(c * 3 + 7);
    }

    hvx_ptq1_pack_groups128(trits.data(), packed.data(), n_groups);
    hvx_ptq1_decode_hmx_w8a8_scalar(packed.data(), q_scales, dst_i8.data(), sum_w, l1_w, n_groups);

    int32_t ref_sum[32] = {0}, ref_l1[32] = {0};
    for (uint32_t g = 0u; g < n_groups; ++g) {
        for (uint32_t s = 0u; s < 5u; ++s) {
            for (uint32_t j = 0u; j < 128u; ++j) {
                const size_t idx = (size_t) g * 640u + s * 128u + j;
                const int8_t exp_w = (int8_t)(trits[idx] * q_scales[j & 31u]);
                if (dst_i8[idx] != exp_w) {
                    std::printf("  [FAIL] Suite 1: weight mismatch idx=%zu\n", idx);
                    return false;
                }
                ref_sum[j & 31u] += (int32_t) exp_w;
                ref_l1[j & 31u]  += (int32_t)(exp_w < 0 ? -exp_w : exp_w);
            }
        }
    }
    if (std::memcmp(sum_w, ref_sum, sizeof(ref_sum)) != 0 ||
        std::memcmp(l1_w, ref_l1, sizeof(ref_l1)) != 0) {
        std::printf("  [FAIL] Suite 1: sum_w/l1_w mismatch\n");
        return false;
    }

    std::printf("  [PASS] Suite 1: all 243/243 base-3 states + 10240-weight pack/decode/sum_w/l1_w bit-exact\n");
    return true;
}

// Suite 2: 1.600 bpw Compression Ratio & Inkling-2-Mini-PTQ1_0 DDR Reduction Verification
static bool test_suite2_bpw_and_ddr_footprint() {
    const double payload_bpw = (double)(HVX_PTQ1_STRIPE_LANES * 8u) / (double) HVX_PTQ1_GROUP_WEIGHTS;
    const double tile_bpw    = (double)(HVX_PTQ1_HMX_TILE_ALIGNED_B * 8u) / (double) HVX_PTQ1_HMX_TILE_ELEMS;
    const double q2_tile_bpw = 2.000;
    const double ddr_cut_pct = 100.0 * (q2_tile_bpw - tile_bpw) / q2_tile_bpw;

    // Inkling-2-Mini 26B params (~25.7B ternary weights)
    const double q2_gib   = 6.43;
    const double ptq1_gib = q2_gib * (tile_bpw / q2_tile_bpw);

    if (std::fabs(payload_bpw - 1.600) > 1e-6 || tile_bpw >= 1.65 || ddr_cut_pct < 18.0) {
        std::printf("  [FAIL] Suite 2: payload_bpw=%.4f tile_bpw=%.4f ddr_cut=%.2f%%\n",
                    payload_bpw, tile_bpw, ddr_cut_pct);
        return false;
    }
    std::printf("  [PASS] Suite 2: payload=%.3f bpw, aligned_tile=%.3f bpw (-%.2f%% vs Q2_0), Inkling-2-Mini DDR %.2f->%.2f GiB\n",
                payload_bpw, tile_bpw, ddr_cut_pct, q2_gib, ptq1_gib);
    return true;
}

// Suite 3: Exact Integer FWHT32 Orthogonality & Inner-Product Invariance in W8A8 Space
static bool test_suite3_fwht32_exact_invariance() {
    uint32_t rng = 0xDEADBEEFu;
    int64_t max_dot_err = 0;

    for (int trial = 0; trial < 200; ++trial) {
        int32_t w[32], x[32], hw[32], hx[32];
        int64_t dot_ref = 0;
        for (int i = 0; i < 32; ++i) {
            int8_t trit = (int8_t)((int32_t)(xorshift32(&rng) % 3u) - 1);
            int8_t qs   = (int8_t)((xorshift32(&rng) % 100u) + 10u);
            w[i] = (int32_t)(trit * qs);
            x[i] = (int32_t)((int32_t)(xorshift32(&rng) % 255u) - 127);
            hw[i] = w[i];
            hx[i] = x[i];
            dot_ref += (int64_t) w[i] * (int64_t) x[i];
        }
        hvx_ptq1_fwht32_i32_inplace(hw);
        hvx_ptq1_fwht32_i32_inplace(hx);

        int64_t dot_rot = 0;
        for (int i = 0; i < 32; ++i) {
            dot_rot += (int64_t) hw[i] * (int64_t) hx[i];
        }
        if (dot_rot != dot_ref * 32LL) {
            int64_t err = dot_rot - dot_ref * 32LL;
            if (err < 0) err = -err;
            if (err > max_dot_err) max_dot_err = err;
        }
        // Double FWHT32 must return 32 * w exactly
        hvx_ptq1_fwht32_i32_inplace(hw);
        for (int i = 0; i < 32; ++i) {
            if (hw[i] != w[i] * 32) {
                std::printf("  [FAIL] Suite 3: involution mismatch at trial=%d i=%d\n", trial, i);
                return false;
            }
        }
    }
    if (max_dot_err != 0) {
        std::printf("  [FAIL] Suite 3: dot_err=%lld\n", (long long) max_dot_err);
        return false;
    }
    std::printf("  [PASS] Suite 3: 200/200 integer FWHT32 trials exact (H*H=32*I, dot_err=0)\n");
    return true;
}

// Suite 4: Multi-Block K-Group HMX W8A8 Rescaling End-to-End GEMM Accuracy
static bool test_suite4_kgroup_w8a8_gemm_accuracy() {
    // 8 PTQ1_0 blocks (K=1024) x 32 output channels, non-uniform per-block scales
    const uint32_t n_blocks = 8u;
    std::vector<float> block_d(n_blocks * 32u);
    std::vector<float> group_max_d(32u);
    std::vector<int8_t> q_scales(n_blocks * 32u);

    uint32_t rng = 0x55AA33CCu;
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        for (uint32_t c = 0u; c < 32u; ++c) {
            block_d[b * 32u + c] = 0.02f + 0.08f * (float)(xorshift32(&rng) % 100u) / 100.0f;
        }
    }
    hvx_ptq1_compute_kgroup_scales(block_d.data(), n_blocks, group_max_d.data(), q_scales.data());

    // Random activation vector a[1024] + asymmetric offset (tests sum_w compensation!)
    std::vector<float> a_f32(1024u);
    float a_min = 1e9f, a_max = -1e9f;
    for (uint32_t k = 0u; k < 1024u; ++k) {
        a_f32[k] = 0.35f + (((float)(xorshift32(&rng) % 2001u) / 1000.0f) - 1.0f);
        if (a_f32[k] < a_min) a_min = a_f32[k];
        if (a_f32[k] > a_max) a_max = a_f32[k];
    }
    const float a_scale = (a_max - a_min) / 255.0f;
    const int32_t a_zp  = (int32_t) std::lrint(-a_min / a_scale);
    std::vector<uint8_t> a_u8(1024u);
    for (uint32_t k = 0u; k < 1024u; ++k) {
        int32_t q = (int32_t) std::lrint(a_f32[k] / a_scale) + a_zp;
        if (q < 0) q = 0;
        if (q > 255) q = 255;
        a_u8[k] = (uint8_t) q;
    }

    double num = 0.0, den_r = 0.0, den_q = 0.0;
    for (uint32_t c = 0u; c < 32u; ++c) {
        double ref_y = 0.0;
        int64_t acc_u8_s8 = 0;
        int64_t sum_w_ch  = 0;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const float   d_real = block_d[b * 32u + c];
            const int8_t  qs     = q_scales[b * 32u + c];
            for (uint32_t kk = 0u; kk < 128u; ++kk) {
                const uint32_t k = b * 128u + kk;
                const int8_t trit = (int8_t)((int32_t)(xorshift32(&rng) % 3u) - 1);
                ref_y += (double) a_f32[k] * (double) d_real * (double) trit;
                const int8_t w_i8 = (int8_t)(trit * qs);
                acc_u8_s8 += (int64_t) a_u8[k] * (int64_t) w_i8;
                sum_w_ch  += (int64_t) w_i8;
            }
        }
        // HMX W8A8 asymmetric dequant: (acc_u8_s8 - a_zp * sum_w_ch) * a_scale * (group_max_d[c] / 127.0)
        const double q_y = (double)(acc_u8_s8 - (int64_t) a_zp * sum_w_ch) * (double) a_scale * ((double) group_max_d[c] / 127.0);
        num   += ref_y * q_y;
        den_r += ref_y * ref_y;
        den_q += q_y * q_y;
    }
    const double cos_sim = num / (std::sqrt(den_r) * std::sqrt(den_q));
    if (!(cos_sim > 0.9999)) {
        std::printf("  [FAIL] Suite 4: cos_sim=%.6f < 0.9999\n", cos_sim);
        return false;
    }
    std::printf("  [PASS] Suite 4: 8-block K=1024 PTQ1_0->HMX W8A8 asymmetric GEMM cos_sim=%.6f (a_zp=%d)\n",
                cos_sim, (int) a_zp);
    return true;
}

// Suite 5: Signed-scale l1_w soundness, >1024-group chunked overflow-free decode, zero-group, and NaN/Inf scale guard
static bool test_suite5_reliability_signed_scale_overflow_nan() {
    // 1. NaN/Inf poisoned block_d sanitization + negative scales in [-127, 127]
    const uint32_t n_blocks = 4u;
    std::vector<float>  block_d(n_blocks * 32u, 0.0f);
    std::vector<float>  group_max_d(32u, 0.0f);
    std::vector<int8_t> q_scales(n_blocks * 32u, 0);
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        for (uint32_t c = 0u; c < 32u; ++c) {
            block_d[b * 32u + c] = ((c & 1u) ? -1.0f : 1.0f) * (0.01f * (float)(c + 1u + b));
        }
    }
    block_d[0] = std::numeric_limits<float>::quiet_NaN();
    block_d[5] = std::numeric_limits<float>::infinity();
    block_d[9] = -std::numeric_limits<float>::infinity();
    hvx_ptq1_compute_kgroup_scales(block_d.data(), n_blocks, group_max_d.data(), q_scales.data());
    if (q_scales[0] != 0 || q_scales[5] != 0 || q_scales[9] != 0) {
        std::printf("  [FAIL] Suite 5: non-finite block_d not zeroed\n");
        return false;
    }
    for (uint32_t c = 0u; c < 32u; ++c) {
        if (!std::isfinite(group_max_d[c]) || group_max_d[c] < 0.0f) {
            std::printf("  [FAIL] Suite 5: invalid group_max_d[%u]\n", c);
            return false;
        }
    }

    // 2. Large n_groups = 1537 (> 1024 and odd) with signed q_scales in [-127, 127]
    const uint32_t n_groups = 1537u;
    std::vector<uint8_t> packed(n_groups * HVX_PTQ1_STRIPE_LANES);
    std::vector<int8_t>  dst_i8(n_groups * HVX_PTQ1_GROUP_WEIGHTS);
    int8_t  signed_qs[32];
    int32_t sum_w[32], l1_w[32];
    uint32_t rng = 0xCAFEBABEu;
    for (size_t i = 0; i < packed.size(); ++i) packed[i] = (uint8_t)(xorshift32(&rng) % 243u);
    for (int c = 0; c < 32; ++c) signed_qs[c] = (int8_t)((c & 1) ? -(c * 3 + 11) : (c * 3 + 11));

    hvx_ptq1_decode_hmx_w8a8_scalar(packed.data(), signed_qs, dst_i8.data(), sum_w, l1_w, n_groups);
    for (int c = 0; c < 32; ++c) {
        if (l1_w[c] < 0) {
            std::printf("  [FAIL] Suite 5: negative l1_w[%d]=%d for signed q_scale=%d\n", c, l1_w[c], (int) signed_qs[c]);
            return false;
        }
    }

    // 3. Zero-group empty call returns exact zeros
    int32_t z_sum[32], z_l1[32];
    hvx_ptq1_decode_hmx_w8a8_scalar(packed.data(), signed_qs, dst_i8.data(), z_sum, z_l1, 0u);
    for (int c = 0; c < 32; ++c) {
        if (z_sum[c] != 0 || z_l1[c] != 0) {
            std::printf("  [FAIL] Suite 5: zero-group stats non-zero\n");
            return false;
        }
    }

    std::printf("  [PASS] Suite 5: signed q_scales, n_groups=1537 (>1024 odd), n_groups=0, and NaN/Inf scale guard OK\n");
    return true;
}

// Suite 6: Portable dispatch wrappers, out-of-range trit clamp, null/zero guards, and subnormal/odd-block scales
static bool test_suite6_portable_wrappers_clamp_and_null_guards() {
    // 1. Out-of-range trit clamping in pack5 -> always stays in [0, 242]
    uint8_t c_lo = hvx_ptq1_pack5(-127, -5, -1, -2, -99);
    uint8_t c_hi = hvx_ptq1_pack5(127, 5, 1, 2, 99);
    if (c_lo != 0u || c_hi != 242u) {
        std::printf("  [FAIL] Suite 6: clamp pack5 lo=%u hi=%u\n", (unsigned) c_lo, (unsigned) c_hi);
        return false;
    }

    // 2. Null / zero-count fail-safe calls (must not crash or leave dirty outputs)
    int32_t sum_w[32], l1_w[32];
    float   gmax[32];
    for (int i = 0; i < 32; ++i) {
        sum_w[i] = 777;
        l1_w[i]  = 888;
        gmax[i]  = 99.0f;
    }
    htp_ptq1_pack_groups128(nullptr, nullptr, 4u);
    hvx_ptq1_decode_hmx_w8a8_scalar(nullptr, nullptr, nullptr, sum_w, l1_w, 4u);
    htp_ptq1_compute_kgroup_scales(nullptr, 4u, gmax, nullptr);
    for (int i = 0; i < 32; ++i) {
        if (sum_w[i] != 0 || l1_w[i] != 0 || gmax[i] != 0.0f) {
            std::printf("  [FAIL] Suite 6: null guard did not zero outputs at %d\n", i);
            return false;
        }
    }

    // 3. Odd n_groups=3 pack via portable wrapper + odd n_blocks=5 scales with subnormal channel
    const uint32_t n_groups = 3u;
    std::vector<int8_t>  trits(n_groups * HVX_PTQ1_GROUP_WEIGHTS, 0);
    std::vector<uint8_t> packed(n_groups * HVX_PTQ1_STRIPE_LANES, 0);
    uint32_t rng = 0x24681357u;
    for (size_t i = 0; i < trits.size(); ++i) {
        trits[i] = (int8_t)((int32_t)(xorshift32(&rng) % 5u) - 2); // intentionally includes -2 and +2 to test clamp
    }
    htp_ptq1_pack_groups128(trits.data(), packed.data(), n_groups);
    for (size_t i = 0; i < packed.size(); ++i) {
        if (packed[i] >= HVX_PTQ1_STATES_PER_BYTE) {
            std::printf("  [FAIL] Suite 6: packed[%zu]=%u >= 243\n", i, (unsigned) packed[i]);
            return false;
        }
    }

    const uint32_t n_blocks = 5u;
    std::vector<float>  block_d(n_blocks * 32u, 0.0f);
    std::vector<int8_t> qsc(n_blocks * 32u, 0);
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        for (uint32_t c = 0u; c < 32u; ++c) {
            block_d[b * 32u + c] = (c == 0u) ? 1e-42f : (0.05f * (float)(b + 1u));
        }
    }
    htp_ptq1_compute_kgroup_scales(block_d.data(), n_blocks, gmax, qsc.data());
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        if (qsc[b * 32u + 0u] != 0) {
            std::printf("  [FAIL] Suite 6: subnormal channel not zeroed at b=%u\n", b);
            return false;
        }
    }
    if (qsc[4u * 32u + 1u] != 127) {
        std::printf("  [FAIL] Suite 6: expected max block qsc=127 got=%d\n", (int) qsc[4u * 32u + 1u]);
        return false;
    }

    std::printf("  [PASS] Suite 6: portable wrappers, trit clamp, null/zero guards, odd n_blocks=5 & subnormal guard OK\n");
    return true;
}

int main() {
    std::printf("Running HVX PTQ1_0 5-Trit/Byte (1.600 bpw) -> HMX W8A8 tests...\n");
    int fails = 0;
    if (!test_suite1_exhaustive_base3()) fails++;
    if (!test_suite2_bpw_and_ddr_footprint()) fails++;
    if (!test_suite3_fwht32_exact_invariance()) fails++;
    if (!test_suite4_kgroup_w8a8_gemm_accuracy()) fails++;
    if (!test_suite5_reliability_signed_scale_overflow_nan()) fails++;
    if (!test_suite6_portable_wrappers_clamp_and_null_guards()) fails++;
    if (fails == 0) {
        std::printf("ALL 6 HVX-PTQ1-HMX SUITES PASSED!\n");
    } else {
        std::printf("HVX-PTQ1-HMX FAILURES: %d\n", fails);
    }
    return fails ? 1 : 0;
}
