#include "htp-ternary-reglut.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <random>
#include <tuple>
#include <vector>

using namespace htp_ternary_reglut;

static float scalar_tenet_dot_ref(const tenet_block_128 * w_blks, const reglut_act_q8_128 * a_blks, uint32_t n_kb) {
    float acc = 0.0f;
    for (uint32_t kb = 0; kb < n_kb; ++kb) {
        int8_t trits[QK_REGLUT];
        tenet_unpack_block_128(&w_blks[kb], trits);
        int32_t isum = 0;
        for (uint32_t i = 0; i < QK_REGLUT; ++i) {
            isum += (int32_t) trits[i] * (int32_t) a_blks[kb].qs[i];
        }
        acc += (float) isum * (fp16_bits_to_fp32(w_blks[kb].d_f16) * a_blks[kb].d);
    }
    return acc;
}

int main() {
    int fails = 0;
    int suites_passed = 0;

    // Suite 1: TENET 5-trit/byte & RegLUT 3-trit lossless roundtrip + compression check
    {
        std::mt19937 rng(1081);
        std::uniform_int_distribution<int> d_trit(-1, 1);
        int8_t src[REGLUT_M_TILE * QK_REGLUT];
        float  scales[REGLUT_M_TILE];
        tenet_block_128 tblks[REGLUT_M_TILE];
        int ok = 1;
        for (uint32_t m = 0; m < REGLUT_M_TILE; ++m) {
            scales[m] = 0.05f + 0.01f * (float) m;
            for (uint32_t i = 0; i < QK_REGLUT; ++i) {
                src[m * QK_REGLUT + i] = (int8_t) d_trit(rng);
            }
            tenet_pack_block_128(src + m * QK_REGLUT, scales[m], &tblks[m]);
            int8_t dec[QK_REGLUT];
            tenet_unpack_block_128(&tblks[m], dec);
            for (uint32_t i = 0; i < QK_REGLUT; ++i) {
                if (dec[i] != src[m * QK_REGLUT + i]) ok = 0;
            }
        }
        reglut_tile_16x128 t_direct{}, t_from_tenet{};
        reglut_pack_tile_16x128(src, scales, &t_direct);
        reglut_pack_from_tenet_16(tblks, &t_from_tenet);
        if (std::memcmp(&t_direct, &t_from_tenet, sizeof(t_direct)) != 0) ok = 0;

        const double tenet_bpw  = 8.0 * (double) sizeof(tenet_block_128) / (double) QK_REGLUT;
        const double chunk8_bpw = 8.0 * (double) sizeof(reglut_chunk8_16) / (double) (8 * 3 * REGLUT_M_TILE);
        const double tile_bpw   = 8.0 * (double) sizeof(reglut_tile_16x128) / (double) (REGLUT_M_TILE * QK_REGLUT);
        std::printf("Suite 1 (TENET & RegLUT roundtrip): ok=%d tenet_bpw=%.3f chunk8_bpw=%.4f tile_bpw=%.3f (Q2_0=2.125)\n",
                    ok, tenet_bpw, chunk8_bpw, tile_bpw);
        if (ok && chunk8_bpw < 1.67 && tenet_bpw <= 1.751) ++suites_passed; else ++fails;
    }

    // Suite 2: Exactness of RegLUT multiply-free GEMV/GEMM (N=1..4) vs TENET int32 ref on 256x1024
    {
        const uint32_t M = 256, K = 1024, N = 4;
        const uint32_t n_mt = M / REGLUT_M_TILE;
        const uint32_t n_kb = K / QK_REGLUT;
        std::mt19937 rng(1082);
        std::uniform_int_distribution<int> d_trit(-1, 1);
        std::uniform_real_distribution<float> d_act(-3.0f, 3.0f);
        std::uniform_real_distribution<float> d_sc(0.02f, 0.25f);

        std::vector<tenet_block_128>    w_tenet((size_t) M * n_kb);
        std::vector<reglut_tile_16x128> w_tiles((size_t) n_mt * n_kb);
        for (uint32_t mt = 0; mt < n_mt; ++mt) {
            for (uint32_t kb = 0; kb < n_kb; ++kb) {
                tenet_block_128 t16[REGLUT_M_TILE];
                for (uint32_t m = 0; m < REGLUT_M_TILE; ++m) {
                    int8_t trits[QK_REGLUT];
                    for (uint32_t i = 0; i < QK_REGLUT; ++i) trits[i] = (int8_t) d_trit(rng);
                    tenet_pack_block_128(trits, d_sc(rng), &t16[m]);
                    w_tenet[(size_t) (mt * REGLUT_M_TILE + m) * n_kb + kb] = t16[m];
                }
                reglut_pack_from_tenet_16(t16, &w_tiles[(size_t) mt * n_kb + kb]);
            }
        }

        std::vector<reglut_act_q8_128> a_q8((size_t) N * n_kb);
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t kb = 0; kb < n_kb; ++kb) {
                float xf[QK_REGLUT];
                for (uint32_t i = 0; i < QK_REGLUT; ++i) xf[i] = d_act(rng);
                reglut_quantize_act_128(xf, &a_q8[(size_t) n * n_kb + kb]);
            }
        }

        std::vector<float> out_n1(M, 0.0f), out_n4((size_t) N * M, 0.0f);
        reglut_gemm_batched(w_tiles.data(), a_q8.data(), M, K, 1, out_n1.data());
        reglut_gemm_batched(w_tiles.data(), a_q8.data(), M, K, N, out_n4.data());

        double max_rel = 0.0;
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t m = 0; m < M; ++m) {
                const float ref = scalar_tenet_dot_ref(&w_tenet[(size_t) m * n_kb], &a_q8[(size_t) n * n_kb], n_kb);
                const float got = out_n4[(size_t) n * M + m];
                const double rel = std::fabs((double) got - (double) ref) / (std::fabs((double) ref) + 1e-6);
                if (rel > max_rel) max_rel = rel;
                if (n == 0) {
                    const double r1 = std::fabs((double) out_n1[m] - (double) ref) / (std::fabs((double) ref) + 1e-6);
                    if (r1 > max_rel) max_rel = r1;
                }
            }
        }
        std::printf("Suite 2 (256x1024x4 accuracy vs int32 ref): max_rel=%.2e\n", max_rel);
        if (max_rel < 1e-5) ++suites_passed; else ++fails;
    }

    // Suite 3: Worst-case int16 accumulator saturation stress (all +1 / -1 weights * +/-127 activations)
    {
        const uint32_t M = 16, K = 128;
        int8_t trits[REGLUT_M_TILE * QK_REGLUT];
        float  scales[REGLUT_M_TILE];
        for (uint32_t m = 0; m < REGLUT_M_TILE; ++m) {
            scales[m] = 1.0f;
            const int8_t sign = (m & 1u) ? -1 : 1;
            for (uint32_t i = 0; i < QK_REGLUT; ++i) trits[m * QK_REGLUT + i] = sign;
        }
        reglut_tile_16x128 tile{};
        reglut_pack_tile_16x128(trits, scales, &tile);

        reglut_act_q8_128 act{};
        act.d = 1.0f;
        for (uint32_t i = 0; i < QK_REGLUT; ++i) act.qs[i] = 127;

        float out[REGLUT_M_TILE] = {};
        reglut_gemm_batched(&tile, &act, M, K, 1, out);
        int ok = 1;
        for (uint32_t m = 0; m < REGLUT_M_TILE; ++m) {
            const float expected = ((m & 1u) ? -1.0f : 1.0f) * (float) (128 * 127); // +/-16256
            if (std::fabs(out[m] - expected) > 1e-3f) ok = 0;
        }
        std::printf("Suite 3 (int16 non-overflow stress +/-16256): ok=%d got0=%.1f got1=%.1f\n", ok, out[0], out[1]);
        if (ok) ++suites_passed; else ++fails;
    }

    // Suite 4: Performance benchmark (512x1024x4 batched decode vs TENET base-3 scalar unpack)
    {
        const uint32_t M = 512, K = 1024, N = 4;
        const uint32_t n_mt = M / REGLUT_M_TILE;
        const uint32_t n_kb = K / QK_REGLUT;
        std::mt19937 rng(1084);
        std::uniform_int_distribution<int> d_trit(-1, 1);
        std::uniform_real_distribution<float> d_act(-2.0f, 2.0f);

        std::vector<tenet_block_128>    w_tenet((size_t) M * n_kb);
        std::vector<reglut_tile_16x128> w_tiles((size_t) n_mt * n_kb);
        for (uint32_t mt = 0; mt < n_mt; ++mt) {
            for (uint32_t kb = 0; kb < n_kb; ++kb) {
                tenet_block_128 t16[REGLUT_M_TILE];
                for (uint32_t m = 0; m < REGLUT_M_TILE; ++m) {
                    int8_t trits[QK_REGLUT];
                    for (uint32_t i = 0; i < QK_REGLUT; ++i) trits[i] = (int8_t) d_trit(rng);
                    tenet_pack_block_128(trits, 0.1f, &t16[m]);
                    w_tenet[(size_t) (mt * REGLUT_M_TILE + m) * n_kb + kb] = t16[m];
                }
                reglut_pack_from_tenet_16(t16, &w_tiles[(size_t) mt * n_kb + kb]);
            }
        }
        std::vector<reglut_act_q8_128> a_q8((size_t) N * n_kb);
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t kb = 0; kb < n_kb; ++kb) {
                float xf[QK_REGLUT];
                for (uint32_t i = 0; i < QK_REGLUT; ++i) xf[i] = d_act(rng);
                reglut_quantize_act_128(xf, &a_q8[(size_t) n * n_kb + kb]);
            }
        }

        std::vector<float> out_ref((size_t) N * M, 0.0f);
        std::vector<float> out_lut((size_t) N * M, 0.0f);

        constexpr int ITERS = 10;
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < ITERS; ++it) {
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t m = 0; m < M; ++m) {
                    out_ref[(size_t) n * M + m] = scalar_tenet_dot_ref(&w_tenet[(size_t) m * n_kb], &a_q8[(size_t) n * n_kb], n_kb);
                }
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        for (int it = 0; it < ITERS; ++it) {
            reglut_gemm_batched(w_tiles.data(), a_q8.data(), M, K, N, out_lut.data());
        }
        auto t2 = std::chrono::steady_clock::now();

        const double ref_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS;
        const double lut_us = std::chrono::duration<double, std::micro>(t2 - t1).count() / ITERS;
        const double speedup = ref_us / (lut_us + 1e-9);
        std::printf("Suite 4 (512x1024x4 NEON=%d): tenet_scalar=%.1f us reglut_n4=%.1f us speedup=%.2fx (sink=%.3f)\n",
                    HTP_REGLUT_ARM64_NEON, ref_us, lut_us, speedup, out_lut[0] + out_ref[0]);
        if (speedup > 1.5) ++suites_passed; else ++fails;
    }

    // Suite 5: T-SAR NEON in-register SIMD LUT builder exactness + zero-heap GEMV (M=48 tail & 512x1024 decode)
    {
        std::mt19937 rng(12705);
        std::uniform_int_distribution<int> d_q(-127, 127);
        std::uniform_int_distribution<int> d_trit(-1, 1);
        std::uniform_real_distribution<float> d_sc(0.02f, 0.25f);

        // 5a. Bit-exact LUT equivalence vs scalar builder across 1024 random Q8_0 blocks (incl. -128..+127 corners)
        int lut_exact = 1;
        std::vector<reglut_act_q8_128> acts(1024);
        for (uint32_t b = 0; b < 1024; ++b) {
            acts[b].d = 0.05f;
            for (uint32_t i = 0; i < QK_REGLUT; ++i) {
                acts[b].qs[i] = (b == 0) ? (int8_t) ((i & 1u) ? -128 : 127) : (int8_t) d_q(rng);
            }
            reglut_act_luts_128 l_sc{}, l_ne{};
            reglut_build_act_luts_128_scalar(&acts[b], &l_sc);
            reglut_build_act_luts_128(&acts[b], &l_ne);
            if (std::memcmp(&l_sc, &l_ne, sizeof(l_sc)) != 0) {
                lut_exact = 0;
            }
        }

        // Benchmark LUT construction speed: scalar vs NEON SIMD
        std::vector<reglut_act_luts_128> l_bench(1024);
        auto lt0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 20; ++it) {
            for (uint32_t b = 0; b < 1024; ++b) reglut_build_act_luts_128_scalar(&acts[b], &l_bench[b]);
        }
        auto lt1 = std::chrono::steady_clock::now();
        for (int it = 0; it < 20; ++it) {
            for (uint32_t b = 0; b < 1024; ++b) reglut_build_act_luts_128(&acts[b], &l_bench[b]);
        }
        auto lt2 = std::chrono::steady_clock::now();
        const double lut_sc_us = std::chrono::duration<double, std::micro>(lt1 - lt0).count() / 20.0;
        const double lut_ne_us = std::chrono::duration<double, std::micro>(lt2 - lt1).count() / 20.0;
        const double lut_speedup = lut_sc_us / (lut_ne_us + 1e-9);

        // 5b. Zero-heap L1D-tiled T-SAR GEMV accuracy on M=48 (K=1536, non-multiple of KB_TILE=8) & 512x4096 decode
        double max_rel = 0.0;
        for (const auto & shape : std::vector<std::pair<uint32_t, uint32_t>>{ { 48u, 1536u }, { 512u, 4096u } }) {
            const uint32_t M = shape.first;
            const uint32_t K = shape.second;
            const uint32_t n_mt = M / REGLUT_M_TILE;
            const uint32_t n_kb = K / QK_REGLUT;
            std::vector<reglut_tile_16x128> w_tiles((size_t) n_mt * n_kb);
            for (uint32_t mt = 0; mt < n_mt; ++mt) {
                for (uint32_t kb = 0; kb < n_kb; ++kb) {
                    int8_t trits[REGLUT_M_TILE * QK_REGLUT];
                    float scales[REGLUT_M_TILE];
                    for (uint32_t m = 0; m < REGLUT_M_TILE; ++m) {
                        scales[m] = d_sc(rng);
                        for (uint32_t i = 0; i < QK_REGLUT; ++i) trits[m * QK_REGLUT + i] = (int8_t) d_trit(rng);
                    }
                    reglut_pack_tile_16x128(trits, scales, &w_tiles[(size_t) mt * n_kb + kb]);
                }
            }
            std::vector<float> out_ref(M, 0.0f), out_tsar(M, 0.0f);
            reglut_gemm_batched(w_tiles.data(), acts.data(), M, K, 1, out_ref.data());
            reglut_tsar_gemv(w_tiles.data(), acts.data(), M, K, out_tsar.data());
            for (uint32_t m = 0; m < M; ++m) {
                const double rel = std::fabs((double) out_tsar[m] - (double) out_ref[m]) / (std::fabs((double) out_ref[m]) + 1e-6);
                if (rel > max_rel) max_rel = rel;
            }
            if (M == 512u) {
                constexpr int ITERS = 40;
                auto g0 = std::chrono::steady_clock::now();
                for (int it = 0; it < ITERS; ++it) reglut_gemm_batched(w_tiles.data(), acts.data(), M, K, 1, out_ref.data());
                auto g1 = std::chrono::steady_clock::now();
                for (int it = 0; it < ITERS; ++it) reglut_tsar_gemv(w_tiles.data(), acts.data(), M, K, out_tsar.data());
                auto g2 = std::chrono::steady_clock::now();
                const double mat_us  = std::chrono::duration<double, std::micro>(g1 - g0).count() / ITERS;
                const double tsar_us = std::chrono::duration<double, std::micro>(g2 - g1).count() / ITERS;
                std::printf("Suite 5 (T-SAR NEON LUT & L1D zero-heap GEMV 512x4096): exact=%d lut_build=%.1f->%.1f us (%.2fx) gemv_n1=%.1f->%.1f us (%.2fx) max_rel=%.2e sink=%.2f\n",
                            lut_exact, lut_sc_us, lut_ne_us, lut_speedup, mat_us, tsar_us, mat_us / (tsar_us + 1e-9), max_rel, out_tsar[0] + (float) l_bench[0].grp[0].lo[0]);
            }
        }
        const bool speed_ok = (HTP_REGLUT_ARM64_NEON ? (lut_speedup > 2.0) : true);
        if (lut_exact && max_rel < 1e-5 && speed_ok) ++suites_passed; else ++fails;
    }

    // Suite 6: T-SAR zero-heap L1D-tiled batched GEMM (N=3 tail, N=4 MTP, N=5 mixed) + benchmark vs heap GEMM
    {
        std::mt19937 rng(13006);
        std::uniform_int_distribution<int> d_q(-127, 127);
        std::uniform_int_distribution<int> d_trit(-1, 1);
        std::uniform_real_distribution<float> d_sc(0.02f, 0.25f);

        double max_rel = 0.0;
        const std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> cases = {
            { 48u, 1536u, 3u },
            { 64u, 1024u, 5u },
            { 512u, 4096u, 4u },
        };
        double bench_heap_us = 0.0;
        double bench_tsar_us = 0.0;
        double bench_t1x4_us = 0.0;
        float  sink = 0.0f;

        for (const auto & tc : cases) {
            const uint32_t M = std::get<0>(tc);
            const uint32_t K = std::get<1>(tc);
            const uint32_t N = std::get<2>(tc);
            const uint32_t n_mt = M / REGLUT_M_TILE;
            const uint32_t n_kb = K / QK_REGLUT;
            std::vector<reglut_tile_16x128> w_tiles((size_t) n_mt * n_kb);
            for (uint32_t mt = 0; mt < n_mt; ++mt) {
                for (uint32_t kb = 0; kb < n_kb; ++kb) {
                    int8_t trits[REGLUT_M_TILE * QK_REGLUT];
                    float scales[REGLUT_M_TILE];
                    for (uint32_t m = 0; m < REGLUT_M_TILE; ++m) {
                        scales[m] = (mt == 0 && m == 0) ? 0.0f : d_sc(rng); // include zero-scale row check
                        for (uint32_t i = 0; i < QK_REGLUT; ++i) trits[m * QK_REGLUT + i] = (int8_t) d_trit(rng);
                    }
                    reglut_pack_tile_16x128(trits, scales, &w_tiles[(size_t) mt * n_kb + kb]);
                }
            }
            std::vector<reglut_act_q8_128> a_q8((size_t) N * n_kb);
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t kb = 0; kb < n_kb; ++kb) {
                    a_q8[(size_t) n * n_kb + kb].d = 0.04f + 0.01f * (float) n;
                    for (uint32_t i = 0; i < QK_REGLUT; ++i) {
                        a_q8[(size_t) n * n_kb + kb].qs[i] = (int8_t) d_q(rng);
                    }
                }
            }
            std::vector<float> out_ref((size_t) N * M, 0.0f);
            std::vector<float> out_tsar((size_t) N * M, 0.0f);
            reglut_gemm_batched(w_tiles.data(), a_q8.data(), M, K, N, out_ref.data());
            reglut_tsar_gemm_batched(w_tiles.data(), a_q8.data(), M, K, N, out_tsar.data());

            for (size_t i = 0; i < (size_t) N * M; ++i) {
                const double rel = std::fabs((double) out_tsar[i] - (double) out_ref[i]) / (std::fabs((double) out_ref[i]) + 1e-6);
                if (rel > max_rel) max_rel = rel;
            }
            sink += out_tsar[0];

            if (M == 512u && K == 4096u && N == 4u) {
                constexpr int ITERS = 30;
                auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < ITERS; ++it) {
                    for (uint32_t n = 0; n < N; ++n) {
                        reglut_tsar_gemv(w_tiles.data(), a_q8.data() + (size_t) n * n_kb, M, K, out_ref.data() + (size_t) n * M);
                    }
                }
                auto t1 = std::chrono::steady_clock::now();
                for (int it = 0; it < ITERS; ++it) {
                    reglut_gemm_batched(w_tiles.data(), a_q8.data(), M, K, N, out_ref.data());
                }
                auto t2 = std::chrono::steady_clock::now();
                for (int it = 0; it < ITERS; ++it) {
                    reglut_tsar_gemm_batched(w_tiles.data(), a_q8.data(), M, K, N, out_tsar.data());
                }
                auto t3 = std::chrono::steady_clock::now();
                bench_t1x4_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS;
                bench_heap_us = std::chrono::duration<double, std::micro>(t2 - t1).count() / ITERS;
                bench_tsar_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / ITERS;
            }
        }
        std::printf("Suite 6 (T-SAR L1D batched GEMM 512x4096x4, 0B heap): max_rel=%.2e t1x4=%.1f us heap_n4=%.1f us tsar_n4=%.1f us vs_t1x4=%.2fx vs_heap=%.2fx sink=%.2f\n",
                    max_rel, bench_t1x4_us, bench_heap_us, bench_tsar_us,
                    bench_t1x4_us / (bench_tsar_us + 1e-9), bench_heap_us / (bench_tsar_us + 1e-9), sink);
        if (max_rel < 1e-5 && bench_tsar_us < bench_t1x4_us) ++suites_passed; else ++fails;
    }

    std::printf("TERNARY_REGLUT_SUITES_PASSED=%d/6 FAILS=%d\n", suites_passed, fails);
    return fails ? 1 : 0;
}
