#include "htp-bitcos-ternary.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace htp_bitcos;

static uint32_t xorshift32(uint32_t & s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

// Reference scalar ternary-x-q8_0 dot product
static float ref_vec_dot_ternary_q8_0(
    const int8_t * trits,
    const float *  w_scales,
    uint32_t       n_blocks,
    const int8_t * q8_acts,
    const float *  q8_scales
) {
    float total = 0.0f;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const float d_w = f16_bits_to_f32(f32_to_f16_bits(w_scales[b]));
        const int8_t * tb = trits + static_cast<size_t>(b) * kBlockSize;
        const int8_t * ab = q8_acts + static_cast<size_t>(b) * kBlockSize;
        const float *  sb = q8_scales + static_cast<size_t>(b) * 4u;
        float blk = 0.0f;
        for (uint32_t g = 0; g < 4u; ++g) {
            int32_t acc = 0;
            for (uint32_t j = 0; j < 32u; ++j) {
                acc += static_cast<int32_t>(tb[g * 32u + j]) * static_cast<int32_t>(ab[g * 32u + j]);
            }
            blk += static_cast<float>(acc) * sb[g];
        }
        total += d_w * blk;
    }
    return total;
}

// Baseline scalar PTQ1_0 base-3 unpack + dot (matches ggml_vec_dot_ptq1_0_q8_0_generic)
struct ptq1_0_block {
    uint8_t  qs[24];
    uint8_t  qh[2];
    uint16_t d_f16;
};

static void pack_ptq1_0(const int8_t * trits, const float * scales, uint32_t n_blocks, std::vector<ptq1_0_block> & out) {
    out.resize(n_blocks);
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const int8_t * x = trits + static_cast<size_t>(b) * kBlockSize;
        out[b].d_f16 = f32_to_f16_bits(scales[b]);
        for (uint32_t m = 0; m < 16u; ++m) {
            uint8_t q = 0;
            for (uint32_t n = 0; n < 5u; ++n) q = static_cast<uint8_t>(q * 3u + static_cast<uint8_t>(x[m + n * 16u] + 1));
            out[b].qs[m] = static_cast<uint8_t>((static_cast<uint16_t>(q) * 256u + 242u) / 243u);
        }
        for (uint32_t m = 0; m < 8u; ++m) {
            uint8_t q = 0;
            for (uint32_t n = 0; n < 5u; ++n) q = static_cast<uint8_t>(q * 3u + static_cast<uint8_t>(x[80u + m + n * 8u] + 1));
            out[b].qs[16u + m] = static_cast<uint8_t>((static_cast<uint16_t>(q) * 256u + 242u) / 243u);
        }
        for (uint32_t h = 0; h < 2u; ++h) {
            uint8_t q = 0;
            for (uint32_t m = 0; m < 4u; ++m) q = static_cast<uint8_t>(q * 3u + static_cast<uint8_t>(x[120u + h + m * 2u] + 1));
            q = static_cast<uint8_t>(q * 3u);
            out[b].qh[h] = static_cast<uint8_t>((static_cast<uint16_t>(q) * 256u + 242u) / 243u);
        }
    }
}

static float vec_dot_ptq1_0_scalar(
    const std::vector<ptq1_0_block> & blocks,
    const int8_t * q8_acts,
    const float *  q8_scales
) {
    static const uint8_t pow3[5] = { 1, 3, 9, 27, 81 };
    float total = 0.0f;
    for (size_t b = 0; b < blocks.size(); ++b) {
        const float d_w = f16_bits_to_f32(blocks[b].d_f16);
        int8_t trits[128];
        int8_t * p = trits;
        for (uint32_t n = 0; n < 5u; ++n)
            for (uint32_t m = 0; m < 16u; ++m)
                *p++ = static_cast<int8_t>(((static_cast<uint16_t>(static_cast<uint8_t>(blocks[b].qs[m] * pow3[n])) * 3u) >> 8) - 1);
        for (uint32_t n = 0; n < 5u; ++n)
            for (uint32_t m = 0; m < 8u; ++m)
                *p++ = static_cast<int8_t>(((static_cast<uint16_t>(static_cast<uint8_t>(blocks[b].qs[16u + m] * pow3[n])) * 3u) >> 8) - 1);
        for (uint32_t n = 0; n < 4u; ++n)
            for (uint32_t h = 0; h < 2u; ++h)
                *p++ = static_cast<int8_t>(((static_cast<uint16_t>(static_cast<uint8_t>(blocks[b].qh[h] * pow3[n])) * 3u) >> 8) - 1);

        const int8_t * ab = q8_acts + b * kBlockSize;
        const float *  sb = q8_scales + b * 4u;
        float blk = 0.0f;
        for (uint32_t g = 0; g < 4u; ++g) {
            int32_t acc = 0;
            for (uint32_t j = 0; j < 32u; ++j) acc += static_cast<int32_t>(trits[g * 32u + j]) * static_cast<int32_t>(ab[g * 32u + j]);
            blk += static_cast<float>(acc) * sb[g];
        }
        total += d_w * blk;
    }
    return total;
}

int main() {
    int passed = 0;
    int fails  = 0;

    // Suite 1: Distribution-adaptive compression across zero densities (0.33, 0.50, 0.65, 0.75)
    {
        const double z_levels[4] = { 0.33, 0.50, 0.65, 0.75 };
        const uint32_t nb = 1024;
        bool ok = true;
        double bpw[4] = {};
        uint32_t rng = 0x107b17c5u;

        for (int zi = 0; zi < 4; ++zi) {
            std::vector<int8_t> trits(nb * kBlockSize);
            std::vector<float>  scales(nb, 0.25f);
            for (size_t i = 0; i < trits.size(); ++i) {
                const double u = static_cast<double>(xorshift32(rng) & 0xffffu) / 65536.0;
                if (u < z_levels[zi]) trits[i] = 0;
                else trits[i] = (xorshift32(rng) & 1u) ? 1 : -1;
            }
            auto st = encode_compact_stream(trits.data(), scales.data(), nb);
            bpw[zi] = st.bits_per_weight();

            int8_t dec[kBlockSize];
            for (uint32_t b = 0; b < nb; ++b) {
                decode_compact_block128(st, b, dec);
                if (std::memcmp(dec, trits.data() + static_cast<size_t>(b) * kBlockSize, kBlockSize) != 0) {
                    ok = false;
                }
            }
        }
        // Must beat PTQ1_0 (1.75 bpw) at >= 50% zero density and beat 1.58 bpw at >= 65% zero density
        if (!(bpw[1] < 1.70 && bpw[2] < 1.55 && bpw[3] < 1.42)) ok = false;
        std::printf("[Suite 1] BITCOS compact bpw: z=33%%:%.3f z=50%%:%.3f z=65%%:%.3f z=75%%:%.3f (vs PTQ1_0=1.750, Q2_0=2.125) exact=%d\n",
                    bpw[0], bpw[1], bpw[2], bpw[3], (int) ok);
        if (ok) passed++; else fails++;
    }

    // Suite 2: Bit-exact dot product equivalence across reference, PTQ1_0, BITCOS compact, and BITCOS dual NEON
    {
        const uint32_t nb = 512; // 65,536 ternary weights
        uint32_t rng = 0x107d0701u;
        std::vector<int8_t> trits(nb * kBlockSize);
        std::vector<float>  w_scales(nb);
        std::vector<int8_t> q8_acts(nb * kBlockSize);
        std::vector<float>  q8_scales(nb * 4u);

        for (uint32_t b = 0; b < nb; ++b) {
            w_scales[b] = 0.05f + 0.25f * (static_cast<float>(xorshift32(rng) & 0xffu) / 255.0f);
            for (uint32_t g = 0; g < 4u; ++g) {
                q8_scales[b * 4u + g] = 0.01f + 0.08f * (static_cast<float>(xorshift32(rng) & 0xffu) / 255.0f);
            }
        }
        for (size_t i = 0; i < trits.size(); ++i) {
            const uint32_t r = xorshift32(rng) % 100u;
            trits[i] = (r < 60u) ? 0 : ((r & 1u) ? 1 : -1);
            q8_acts[i] = static_cast<int8_t>(static_cast<int32_t>(xorshift32(rng) % 251u) - 125);
        }

        auto compact = encode_compact_stream(trits.data(), w_scales.data(), nb);
        std::vector<bitcos_block128_dual> dual(nb);
        for (uint32_t b = 0; b < nb; ++b) {
            encode_block128_dual(trits.data() + static_cast<size_t>(b) * kBlockSize, w_scales[b], &dual[b]);
        }
        std::vector<ptq1_0_block> ptq;
        pack_ptq1_0(trits.data(), w_scales.data(), nb, ptq);

        const float d_ref     = ref_vec_dot_ternary_q8_0(trits.data(), w_scales.data(), nb, q8_acts.data(), q8_scales.data());
        const float d_ptq     = vec_dot_ptq1_0_scalar(ptq, q8_acts.data(), q8_scales.data());
        const float d_compact = vec_dot_bitcos_compact_q8_0(compact, q8_acts.data(), q8_scales.data());
        const float d_dual    = vec_dot_bitcos_dual_q8_0(dual.data(), nb, q8_acts.data(), q8_scales.data());

        const float err_ptq     = std::fabs(d_ref - d_ptq) / (1.0f + std::fabs(d_ref));
        const float err_compact = std::fabs(d_ref - d_compact) / (1.0f + std::fabs(d_ref));
        const float err_dual    = std::fabs(d_ref - d_dual) / (1.0f + std::fabs(d_ref));
        const bool ok = (err_ptq < 1e-6f) && (err_compact < 1e-6f) && (err_dual < 1e-6f);

        std::printf("[Suite 2] Dot accuracy (65K weights, z=60%%): ref=%.4f | rel_err: ptq=%.2e compact=%.2e dual_neon=%.2e\n",
                    d_ref, err_ptq, err_compact, err_dual);
        if (ok) passed++; else fails++;

        // Suite 3: ARM64 throughput benchmark (PTQ1_0 scalar vs BITCOS compact vs BITCOS dual multiply-free NEON)
        const int iters = 200;
        volatile float sink = 0.0f;

        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) sink += vec_dot_ptq1_0_scalar(ptq, q8_acts.data(), q8_scales.data());
        auto t1 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) sink += vec_dot_bitcos_compact_q8_0(compact, q8_acts.data(), q8_scales.data());
        auto t2 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) sink += vec_dot_bitcos_dual_q8_0(dual.data(), nb, q8_acts.data(), q8_scales.data());
        auto t3 = std::chrono::steady_clock::now();
        (void) sink;

        const double us_ptq     = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        const double us_compact = std::chrono::duration<double, std::micro>(t2 - t1).count() / iters;
        const double us_dual    = std::chrono::duration<double, std::micro>(t3 - t2).count() / iters;
        const bool perf_ok      = (us_dual < us_ptq * 0.5);

        std::printf("[Suite 3] ARM64 65K-weight dot (z=60%%): ptq1_0_scalar=%.2f us | bitcos_compact=%.2f us (%.2fx) | bitcos_dual_neon=%.2f us (%.2fx)\n",
                    us_ptq, us_compact, us_ptq / us_compact, us_dual, us_ptq / us_dual);
        if (perf_ok) passed++; else fails++;
    }

    // Suite 4: Edge cases (all-zero block, all-+1 block, all--1 block, alternating pattern)
    {
        const uint32_t nb = 4;
        std::vector<int8_t> trits(nb * kBlockSize, 0);
        std::vector<float>  scales = { 1.0f, 0.5f, 0.75f, 1.25f };
        for (uint32_t j = 0; j < kBlockSize; ++j) {
            trits[0 * kBlockSize + j] = 0;
            trits[1 * kBlockSize + j] = 1;
            trits[2 * kBlockSize + j] = -1;
            trits[3 * kBlockSize + j] = (j & 1u) ? -1 : 1;
        }
        auto compact = encode_compact_stream(trits.data(), scales.data(), nb);
        std::vector<bitcos_block128_dual> dual(nb);
        bool ok = true;
        int8_t dec[kBlockSize];
        for (uint32_t b = 0; b < nb; ++b) {
            encode_block128_dual(trits.data() + b * kBlockSize, scales[b], &dual[b]);
            decode_block128_dual(&dual[b], dec);
            if (std::memcmp(dec, trits.data() + b * kBlockSize, kBlockSize) != 0) ok = false;
            decode_compact_block128(compact, b, dec);
            if (std::memcmp(dec, trits.data() + b * kBlockSize, kBlockSize) != 0) ok = false;
        }
        // All-zero block takes strictly 18 bytes (2 B scale + 16 B zero bitmap + 0 B signs)!
        const uint32_t zero_blk_bytes = compact.block_offsets[1] - compact.block_offsets[0];
        if (zero_blk_bytes != 18u) ok = false;

        std::vector<int8_t> acts(nb * kBlockSize, 100);
        std::vector<float>  asc(nb * 4u, 0.1f);
        const float dr = ref_vec_dot_ternary_q8_0(trits.data(), scales.data(), nb, acts.data(), asc.data());
        const float dc = vec_dot_bitcos_compact_q8_0(compact, acts.data(), asc.data());
        const float dd = vec_dot_bitcos_dual_q8_0(dual.data(), nb, acts.data(), asc.data());
        if (std::fabs(dr - dc) > 1e-4f || std::fabs(dr - dd) > 1e-4f) ok = false;

        std::printf("[Suite 4] Edge cases (all-0=%u B, all-+1, all--1, alt): ref=%.2f compact=%.2f dual=%.2f ok=%d\n",
                    (unsigned) zero_blk_bytes, dr, dc, dd, (int) ok);
        if (ok) passed++; else fails++;
    }

    // Suite 5: Batched N=4 NEON dual-bitmap dot (MTP/speculative decode) + NaN/Inf/null safety
    {
        const uint32_t nb = 512;
        uint32_t rng = 0x136b17c5u;
        std::vector<int8_t> trits(nb * kBlockSize);
        std::vector<float>  w_scales(nb);
        std::vector<std::vector<int8_t>> acts(4, std::vector<int8_t>(nb * kBlockSize));
        std::vector<std::vector<float>>  sc(4, std::vector<float>(nb * 4u));

        for (uint32_t b = 0; b < nb; ++b) {
            w_scales[b] = 0.04f + 0.30f * (static_cast<float>(xorshift32(rng) & 0xffu) / 255.0f);
            for (uint32_t t = 0; t < 4u; ++t) {
                for (uint32_t g = 0; g < 4u; ++g) {
                    sc[t][b * 4u + g] = 0.01f + 0.09f * (static_cast<float>(xorshift32(rng) & 0xffu) / 255.0f);
                }
            }
        }
        for (size_t i = 0; i < trits.size(); ++i) {
            const uint32_t r = xorshift32(rng) % 100u;
            trits[i] = (r < 55u) ? 0 : ((r & 1u) ? 1 : -1);
            for (uint32_t t = 0; t < 4u; ++t) {
                acts[t][i] = static_cast<int8_t>(static_cast<int32_t>(xorshift32(rng) % 251u) - 125);
            }
        }

        std::vector<bitcos_block128_dual> dual(nb);
        for (uint32_t b = 0; b < nb; ++b) {
            encode_block128_dual(trits.data() + static_cast<size_t>(b) * kBlockSize, w_scales[b], &dual[b]);
        }

        const int8_t * act_ptrs[4] = { acts[0].data(), acts[1].data(), acts[2].data(), acts[3].data() };
        const float *  sc_ptrs[4]  = { sc[0].data(),   sc[1].data(),   sc[2].data(),   sc[3].data() };
        float out_x4[4] = {};
        vec_dot_bitcos_dual_q8_0_x4(dual.data(), nb, act_ptrs, sc_ptrs, out_x4);

        bool ok = true;
        float max_rel = 0.0f;
        for (uint32_t t = 0; t < 4u; ++t) {
            const float ref = ref_vec_dot_ternary_q8_0(trits.data(), w_scales.data(), nb, acts[t].data(), sc[t].data());
            const float rel = std::fabs(ref - out_x4[t]) / (1.0f + std::fabs(ref));
            if (rel > max_rel) max_rel = rel;
            if (rel > 1e-6f || !std::isfinite(out_x4[t])) ok = false;
        }

        // Benchmark 4x single-token vs batched x4 NEON kernel
        const int iters = 200;
        volatile float sink = 0.0f;
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            for (uint32_t t = 0; t < 4u; ++t) {
                sink += vec_dot_bitcos_dual_q8_0(dual.data(), nb, act_ptrs[t], sc_ptrs[t]);
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            float tmp[4];
            vec_dot_bitcos_dual_q8_0_x4(dual.data(), nb, act_ptrs, sc_ptrs, tmp);
            sink += tmp[0] + tmp[1] + tmp[2] + tmp[3];
        }
        auto t2 = std::chrono::steady_clock::now();
        (void) sink;

        const double us_4x1 = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        const double us_x4  = std::chrono::duration<double, std::micro>(t2 - t1).count() / iters;
        const double sp     = us_4x1 / us_x4;
#if defined(__has_feature)
#  if __has_feature(address_sanitizer)
#    define HTP_BITCOS_HAS_ASAN 1
#  endif
#endif
#if defined(__ARM_NEON) && defined(__aarch64__) && !defined(__SANITIZE_ADDRESS__) && !defined(HTP_BITCOS_HAS_ASAN)
        if (!(sp > 1.25)) ok = false;
#endif

        // Reliability: null pointers, n_blocks=0, FP16 NaN/Inf scales, FP32 NaN/Inf activation scales
        if (vec_dot_bitcos_dual_q8_0(nullptr, nb, acts[0].data(), sc[0].data()) != 0.0f) ok = false;
        if (vec_dot_bitcos_dual_q8_0(dual.data(), 0, acts[0].data(), sc[0].data()) != 0.0f) ok = false;
        float out_null[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
        vec_dot_bitcos_dual_q8_0_x4(nullptr, nb, act_ptrs, sc_ptrs, out_null);
        for (uint32_t t = 0; t < 4u; ++t) if (out_null[t] != 0.0f) ok = false;

        bitcos_block128_dual bad_blk = dual[0];
        bad_blk.d_f16 = 0x7e00u; // FP16 qNaN
        if (vec_dot_bitcos_dual_q8_0(&bad_blk, 1, acts[0].data(), sc[0].data()) != 0.0f) ok = false;
        bad_blk.d_f16 = 0x7c00u; // FP16 +Inf
        if (vec_dot_bitcos_dual_q8_0(&bad_blk, 1, acts[0].data(), sc[0].data()) != 0.0f) ok = false;

        std::vector<float> nan_sc(4, std::nanf(""));
        const float * bad_sc_ptrs[4] = { nan_sc.data(), nan_sc.data(), nan_sc.data(), nan_sc.data() };
        vec_dot_bitcos_dual_q8_0_x4(&dual[0], 1, act_ptrs, bad_sc_ptrs, out_null);
        for (uint32_t t = 0; t < 4u; ++t) if (out_null[t] != 0.0f || !std::isfinite(out_null[t])) ok = false;

        std::printf("[Suite 5] BITCOS x4 NEON + NaN/null safety: max_rel=%.2e 4x1=%.2f us x4=%.2f us (%.2fx) ok=%d\n",
                    max_rel, us_4x1, us_x4, sp, (int) ok);
        if (ok) passed++; else fails++;
    }

    std::printf("BITCOS_TERNARY_SUITES_PASSED=%d/5 FAILS=%d\n", passed, fails);
    return fails ? 1 : 0;
}
