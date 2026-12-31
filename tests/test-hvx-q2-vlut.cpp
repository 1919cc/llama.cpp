#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "ggml/src/ggml-hexagon/htp/hvx-q2-vlut.h"

static uint32_t next_rng(uint32_t & state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

static int test_q1_0_pack_and_gemv() {
    uint32_t rng = 0x13572468u;
    const uint32_t ks[3] = { 128u, 389u, 1536u };
    for (uint32_t ki = 0; ki < 3u; ++ki) {
        const uint32_t K = ks[ki];
        const uint32_t valid_rows = (ki == 1u) ? 93u : 128u;
        const uint32_t n_bytes = hvx_q1_0_n_bytes_for_k(K);
        const uint32_t n_nib   = hvx_q1_0_n_nibbles_for_k(K);

        std::vector<int8_t>  w(valid_rows * K);
        std::vector<int8_t>  w_rt(valid_rows * K, 0);
        std::vector<uint8_t> pk(n_bytes * HVX_Q2_VLUT_TILE_ROWS, 0u);
        for (size_t i = 0; i < w.size(); ++i) {
            w[i] = (next_rng(rng) & 0x1000000u) ? (int8_t) 1 : (int8_t) -1;
        }
        hvx_q1_0_pack_tile128(pk.data(), w.data(), valid_rows, K, K);
        hvx_q1_0_unpack_tile128(w_rt.data(), pk.data(), valid_rows, K, K);
        if (std::memcmp(w.data(), w_rt.data(), w.size()) != 0) {
            std::printf("FAIL suite1: Q1_0 lossless roundtrip failed K=%u\n", K);
            return 1;
        }

        std::vector<int8_t>  act[4];
        std::vector<int16_t> lut[4];
        for (int t = 0; t < 4; ++t) {
            act[t].resize(K);
            lut[t].resize(n_nib * HVX_Q2_VLUT_LUT_I16_STRIDE, 0);
            for (uint32_t k = 0; k < K; ++k) {
                act[t][k] = (int8_t) ((int32_t) ((next_rng(rng) >> 24) % 256u) - 128);
            }
            hvx_q1_0_build_lut(lut[t].data(), act[t].data(), K);
        }

        std::vector<int32_t> out4(4u * HVX_Q2_VLUT_TILE_ROWS, 0);
        hvx_vlut16_nibble_gemv_128x4_scalar(
            out4.data(), pk.data(), lut[0].data(), lut[1].data(), lut[2].data(), lut[3].data(), n_bytes);

        std::vector<float> d_row(valid_rows);
        std::vector<float> acc_f32(valid_rows, 0.25f);
        for (uint32_t r = 0; r < valid_rows; ++r) {
            d_row[r] = 0.01f * (float) (r + 1u);
        }
        for (int t = 0; t < 4; ++t) {
            for (uint32_t r = 0; r < valid_rows; ++r) {
                int32_t ref = 0;
                for (uint32_t k = 0; k < K; ++k) {
                    ref += (int32_t) w[r * K + k] * (int32_t) act[t][k];
                }
                if (out4[(size_t) t * HVX_Q2_VLUT_TILE_ROWS + r] != ref) {
                    std::printf("FAIL suite1: Q1_0 mismatch K=%u t=%d r=%u got=%d ref=%d\n",
                                K, t, r, out4[(size_t) t * HVX_Q2_VLUT_TILE_ROWS + r], ref);
                    return 1;
                }
            }
        }
        hvx_q1_0_apply_scale_f32(acc_f32.data(), out4.data(), d_row.data(), 0.5f, valid_rows);
        for (uint32_t r = 0; r < valid_rows; ++r) {
            float ref_f = 0.25f + 0.5f * d_row[r] * (float) out4[r];
            if (std::fabs(acc_f32[r] - ref_f) > 1e-4f) {
                std::printf("FAIL suite1: Q1_0 scale mismatch r=%u\n", r);
                return 1;
            }
        }
    }
    std::printf("PASS suite1: Q1_0 (1.000 bpw) pack/unpack + N=1/N=4 vlut16 exact (K=128,389,1536)\n");
    return 0;
}

static int test_q2_0_sym_and_tail() {
    uint32_t rng = 0x2468ACE0u;
    const uint32_t ks[3] = { 64u, 259u, 1536u };
    for (uint32_t ki = 0; ki < 3u; ++ki) {
        const uint32_t K = ks[ki];
        const uint32_t valid_rows = (ki == 1u) ? 77u : 128u;
        const uint32_t n_bytes = hvx_q2_n_bytes_for_k(K);
        const uint32_t n_nib   = hvx_q2_n_nibbles_for_k(K);

        std::vector<uint8_t> q(valid_rows * K);
        std::vector<uint8_t> q_rt(valid_rows * K, 0u);
        std::vector<uint8_t> pk(n_bytes * HVX_Q2_VLUT_TILE_ROWS, 0u);
        for (size_t i = 0; i < q.size(); ++i) {
            q[i] = (uint8_t) ((next_rng(rng) >> 22) & 3u);
        }
        hvx_q2_pack_codes_tile128(pk.data(), q.data(), valid_rows, K, K, 2u);
        hvx_q2_unpack_codes_tile128(q_rt.data(), pk.data(), valid_rows, K, K);
        if (std::memcmp(q.data(), q_rt.data(), q.size()) != 0) {
            std::printf("FAIL suite2: Q2_0 lossless roundtrip failed K=%u\n", K);
            return 1;
        }

        std::vector<int8_t>  act(K);
        std::vector<int16_t> lut(n_nib * HVX_Q2_VLUT_LUT_I16_STRIDE, 0);
        for (uint32_t k = 0; k < K; ++k) {
            act[k] = (int8_t) ((int32_t) ((next_rng(rng) >> 24) % 256u) - 128);
        }
        hvx_q2_0_sym_build_lut(lut.data(), act.data(), K);

        std::vector<int32_t> out(HVX_Q2_VLUT_TILE_ROWS, 0);
        hvx_vlut16_nibble_gemv_128x1_scalar(out.data(), pk.data(), lut.data(), n_bytes);
        for (uint32_t r = 0; r < HVX_Q2_VLUT_TILE_ROWS; ++r) {
            int32_t ref = 0;
            if (r < valid_rows) {
                for (uint32_t k = 0; k < K; ++k) {
                    const int32_t w = (int32_t) q[r * K + k] - 2;
                    ref += w * (int32_t) act[k];
                }
            }
            if (out[r] != ref) {
                std::printf("FAIL suite2: Q2_0 mismatch K=%u r=%u got=%d ref=%d\n", K, r, out[r], ref);
                return 1;
            }
        }
    }
    std::printf("PASS suite2: Q2_0 symmetric (2.000 bpw) pack/unpack + tail-pad exact (K=64,259,1536)\n");
    return 0;
}

static int test_q2_k_asymmetric_dequant() {
    uint32_t rng = 0xCAFEBABEu;
    const uint32_t K = 768u;
    const uint32_t valid_rows = 113u;
    const uint32_t n_bytes = hvx_q2_n_bytes_for_k(K);
    const uint32_t n_nib   = hvx_q2_n_nibbles_for_k(K);

    std::vector<uint8_t> q(valid_rows * K);
    std::vector<uint8_t> pk(n_bytes * HVX_Q2_VLUT_TILE_ROWS, 0u);
    std::vector<float>   d_row(valid_rows);
    std::vector<float>   m_row(valid_rows);
    for (uint32_t r = 0; r < valid_rows; ++r) {
        d_row[r] = 0.02f + 0.001f * (float) (r % 17u);
        m_row[r] = 0.015f + 0.0007f * (float) (r % 11u);
        for (uint32_t k = 0; k < K; ++k) {
            q[r * K + k] = (uint8_t) ((next_rng(rng) >> 24) & 3u);
        }
    }
    hvx_q2_pack_codes_tile128(pk.data(), q.data(), valid_rows, K, K, 0u);

    std::vector<int8_t>  act(K);
    std::vector<int16_t> lut(n_nib * HVX_Q2_VLUT_LUT_I16_STRIDE, 0);
    for (uint32_t k = 0; k < K; ++k) {
        act[k] = (int8_t) ((int32_t) ((next_rng(rng) >> 24) % 256u) - 128);
    }
    const int32_t act_sum = hvx_q2_k_u2_build_lut(lut.data(), act.data(), K);

    std::vector<int32_t> dot(HVX_Q2_VLUT_TILE_ROWS, 0);
    hvx_vlut16_nibble_gemv_128x1_scalar(dot.data(), pk.data(), lut.data(), n_bytes);

    std::vector<float> out_f32(valid_rows, 0.0f);
    const float a_scale = 0.03125f;
    hvx_q2_k_apply_scale_min_f32(out_f32.data(), dot.data(), d_row.data(), m_row.data(), a_scale, act_sum, valid_rows);

    double max_err = 0.0;
    for (uint32_t r = 0; r < valid_rows; ++r) {
        double ref = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
            const double w = (double) d_row[r] * (double) q[r * K + k] - (double) m_row[r];
            ref += w * (double) act[k] * (double) a_scale;
        }
        const double err = std::fabs((double) out_f32[r] - ref);
        if (err > max_err) {
            max_err = err;
        }
    }
    if (max_err > 1e-3) {
        std::printf("FAIL suite3: Q2_K asymmetric max_err=%.6g\n", max_err);
        return 1;
    }
    std::printf("PASS suite3: Q2_K asymmetric (d*q - m) dequant max_err=%.3e (act_sum=%d)\n", max_err, act_sum);
    return 0;
}

static int test_worst_case_int16_overflow_guard() {
    // Adversarial worst case: K=2304 (inkling-2-mini hidden dim), all codes=3 (max Q2_K), all act=-128.
    // Verifies 16-byte chunk accumulator stays <= 24576 < 32767 and int32 matches exact product.
    const uint32_t K = 2304u;
    const uint32_t n_bytes = hvx_q2_n_bytes_for_k(K);
    const uint32_t n_nib   = hvx_q2_n_nibbles_for_k(K);

    std::vector<uint8_t> q(HVX_Q2_VLUT_TILE_ROWS * K, 3u);
    std::vector<uint8_t> pk(n_bytes * HVX_Q2_VLUT_TILE_ROWS, 0u);
    hvx_q2_pack_codes_tile128(pk.data(), q.data(), HVX_Q2_VLUT_TILE_ROWS, K, K, 0u);

    std::vector<int8_t>  act(K, (int8_t) -128);
    std::vector<int16_t> lut(n_nib * HVX_Q2_VLUT_LUT_I16_STRIDE, 0);
    hvx_q2_k_u2_build_lut(lut.data(), act.data(), K);

    // Simulate exact 16-byte int16 chunk accumulation to prove zero signed 16-bit overflow.
    int32_t max_chunk_abs = 0;
    for (uint32_t g0 = 0; g0 < n_bytes; g0 += HVX_Q2_VLUT_ACC_CHUNK_BYTES) {
        const uint32_t g1 = (g0 + HVX_Q2_VLUT_ACC_CHUNK_BYTES < n_bytes)
            ? (g0 + HVX_Q2_VLUT_ACC_CHUNK_BYTES) : n_bytes;
        int32_t acc = 0;
        for (uint32_t g = g0; g < g1; ++g) {
            const uint8_t b = pk[g * HVX_Q2_VLUT_TILE_ROWS];
            const int16_t * l0 = lut.data() + (size_t) (2u * g + 0u) * HVX_Q2_VLUT_LUT_I16_STRIDE;
            const int16_t * l1 = lut.data() + (size_t) (2u * g + 1u) * HVX_Q2_VLUT_LUT_I16_STRIDE;
            acc += (int32_t) l0[2u * (b & 0x0Fu)] + (int32_t) l1[2u * (b >> 4)];
            const int32_t a = acc < 0 ? -acc : acc;
            if (a > max_chunk_abs) {
                max_chunk_abs = a;
            }
        }
    }
    if (max_chunk_abs > 32767) {
        std::printf("FAIL suite4: int16 chunk overflow max_chunk_abs=%d\n", max_chunk_abs);
        return 1;
    }

    std::vector<int32_t> out(HVX_Q2_VLUT_TILE_ROWS, 0);
    hvx_vlut16_nibble_gemv_128x1_scalar(out.data(), pk.data(), lut.data(), n_bytes);
    const int32_t expected = (int32_t) K * 3 * (-128);
    for (uint32_t r = 0; r < HVX_Q2_VLUT_TILE_ROWS; ++r) {
        if (out[r] != expected) {
            std::printf("FAIL suite4: worst-case dot mismatch r=%u got=%d exp=%d\n", r, out[r], expected);
            return 1;
        }
    }
    std::printf("PASS suite4: K=2304 adversarial int16 guard max_chunk_abs=%d (<=32767) dot=%d\n",
                max_chunk_abs, expected);
    return 0;
}

static int test_tsar_zero_lut_equivalence() {
    uint32_t rng = 0x55AA1285u;
    const uint32_t ks[2] = { 259u, 1536u };
    for (uint32_t ki = 0; ki < 2u; ++ki) {
        const uint32_t K = ks[ki];
        std::vector<int8_t> act(K);
        for (uint32_t k = 0; k < K; ++k) {
            act[k] = (k == 0u) ? (int8_t) -128 : (int8_t) ((int32_t) ((next_rng(rng) >> 24) % 256u) - 128);
        }

        // Q1_0 zero-LUT vs materialized LUT
        {
            const uint32_t nb = hvx_q1_0_n_bytes_for_k(K);
            const uint32_t nn = hvx_q1_0_n_nibbles_for_k(K);
            std::vector<int8_t>  w(HVX_Q2_VLUT_TILE_ROWS * K);
            std::vector<uint8_t> pk(nb * HVX_Q2_VLUT_TILE_ROWS, 0u);
            for (size_t i = 0; i < w.size(); ++i) w[i] = (next_rng(rng) & 0x1000000u) ? (int8_t) 1 : (int8_t) -1;
            hvx_q1_0_pack_tile128(pk.data(), w.data(), 109u, K, K);
            std::vector<int16_t> lut(nn * HVX_Q2_VLUT_LUT_I16_STRIDE, 0);
            hvx_q1_0_build_lut(lut.data(), act.data(), K);
            std::vector<int32_t> o_ref(HVX_Q2_VLUT_TILE_ROWS, 0), o_tsar(HVX_Q2_VLUT_TILE_ROWS, 0);
            hvx_vlut16_nibble_gemv_128x1_scalar(o_ref.data(), pk.data(), lut.data(), nb);
            hvx_q1_0_tsar_gemv_128x1_scalar(o_tsar.data(), pk.data(), act.data(), K);
            if (std::memcmp(o_ref.data(), o_tsar.data(), HVX_Q2_VLUT_TILE_ROWS * sizeof(int32_t)) != 0) {
                std::printf("FAIL suite5: Q1_0 zero-LUT mismatch K=%u\n", K);
                return 1;
            }
        }

        // Q2_0 symmetric + Q2_K unsigned zero-LUT vs materialized LUT
        {
            const uint32_t nb = hvx_q2_n_bytes_for_k(K);
            const uint32_t nn = hvx_q2_n_nibbles_for_k(K);
            std::vector<uint8_t> q(HVX_Q2_VLUT_TILE_ROWS * K);
            std::vector<uint8_t> pk(nb * HVX_Q2_VLUT_TILE_ROWS, 0u);
            for (size_t i = 0; i < q.size(); ++i) q[i] = (uint8_t) ((next_rng(rng) >> 22) & 3u);
            hvx_q2_pack_codes_tile128(pk.data(), q.data(), 115u, K, K, 2u);
            std::vector<int16_t> lut(nn * HVX_Q2_VLUT_LUT_I16_STRIDE, 0);
            hvx_q2_0_sym_build_lut(lut.data(), act.data(), K);
            std::vector<int32_t> o_ref(HVX_Q2_VLUT_TILE_ROWS, 0), o_tsar(HVX_Q2_VLUT_TILE_ROWS, 0);
            hvx_vlut16_nibble_gemv_128x1_scalar(o_ref.data(), pk.data(), lut.data(), nb);
            hvx_q2_0_tsar_gemv_128x1_scalar(o_tsar.data(), pk.data(), act.data(), K);
            if (std::memcmp(o_ref.data(), o_tsar.data(), HVX_Q2_VLUT_TILE_ROWS * sizeof(int32_t)) != 0) {
                std::printf("FAIL suite5: Q2_0 zero-LUT mismatch K=%u\n", K);
                return 1;
            }

            const int32_t sum_ref  = hvx_q2_k_u2_build_lut(lut.data(), act.data(), K);
            hvx_vlut16_nibble_gemv_128x1_scalar(o_ref.data(), pk.data(), lut.data(), nb);
            const int32_t sum_tsar = hvx_q2_k_tsar_gemv_128x1_scalar(o_tsar.data(), pk.data(), act.data(), K);
            if (sum_ref != sum_tsar || std::memcmp(o_ref.data(), o_tsar.data(), HVX_Q2_VLUT_TILE_ROWS * sizeof(int32_t)) != 0) {
                std::printf("FAIL suite5: Q2_K zero-LUT mismatch K=%u sum=%d/%d\n", K, sum_ref, sum_tsar);
                return 1;
            }
        }
    }
    std::printf("PASS suite5: T-SAR zero-LUT Q1_0 / Q2_0 / Q2_K exactness (K=259,1536, incl. -128)\n");
    return 0;
}

static int test_tsar_zero_lut_batched_128x4() {
    const uint32_t ks[2] = { 259u, 1536u };
    uint32_t rng = 0x76543210u;

    for (uint32_t ki = 0; ki < 2; ++ki) {
        const uint32_t K = ks[ki];
        std::vector<int8_t> acts[4];
        for (int c = 0; c < 4; ++c) {
            acts[c].resize(K);
            for (uint32_t k = 0; k < K; ++k) {
                rng = rng * 1664525u + 1013904223u;
                acts[c][k] = (k == 0 && c == 0) ? (int8_t) -128 : (int8_t)((int32_t)((rng >> 24) % 255u) - 127);
            }
        }

        // Q1_0 128x4
        {
            const uint32_t nb = hvx_q1_0_n_bytes_for_k(K);
            std::vector<uint8_t> pk((size_t) nb * HVX_Q2_VLUT_TILE_ROWS);
            for (size_t i = 0; i < pk.size(); ++i) {
                rng = rng * 1664525u + 1013904223u;
                pk[i] = (uint8_t) (rng >> 24);
            }
            std::vector<int32_t> o_ref(4u * HVX_Q2_VLUT_TILE_ROWS, 0), o_tsar(4u * HVX_Q2_VLUT_TILE_ROWS, 0);
            for (int c = 0; c < 4; ++c) {
                std::vector<int16_t> lut((size_t) hvx_q1_0_n_nibbles_for_k(K) * HVX_Q2_VLUT_LUT_I16_STRIDE, 0);
                hvx_q1_0_build_lut(lut.data(), acts[c].data(), K);
                hvx_vlut16_nibble_gemv_128x1_scalar(o_ref.data() + (size_t) c * HVX_Q2_VLUT_TILE_ROWS, pk.data(), lut.data(), nb);
            }
            hvx_q1_0_tsar_gemv_128x4_scalar(o_tsar.data(), pk.data(), acts[0].data(), acts[1].data(), acts[2].data(), acts[3].data(), K);
            if (std::memcmp(o_ref.data(), o_tsar.data(), o_ref.size() * sizeof(int32_t)) != 0) {
                std::printf("FAIL suite6: Q1_0 128x4 mismatch K=%u\n", K);
                return 1;
            }
        }

        // Q2_0 & Q2_K 128x4
        {
            const uint32_t nb = hvx_q2_n_bytes_for_k(K);
            std::vector<uint8_t> pk((size_t) nb * HVX_Q2_VLUT_TILE_ROWS);
            for (size_t i = 0; i < pk.size(); ++i) {
                rng = rng * 1664525u + 1013904223u;
                pk[i] = (uint8_t) (rng >> 24);
            }
            std::vector<int32_t> o_ref(4u * HVX_Q2_VLUT_TILE_ROWS, 0), o_tsar(4u * HVX_Q2_VLUT_TILE_ROWS, 0);
            for (int c = 0; c < 4; ++c) {
                std::vector<int16_t> lut((size_t) hvx_q2_n_nibbles_for_k(K) * HVX_Q2_VLUT_LUT_I16_STRIDE, 0);
                hvx_q2_0_sym_build_lut(lut.data(), acts[c].data(), K);
                hvx_vlut16_nibble_gemv_128x1_scalar(o_ref.data() + (size_t) c * HVX_Q2_VLUT_TILE_ROWS, pk.data(), lut.data(), nb);
            }
            hvx_q2_0_tsar_gemv_128x4_scalar(o_tsar.data(), pk.data(), acts[0].data(), acts[1].data(), acts[2].data(), acts[3].data(), K);
            if (std::memcmp(o_ref.data(), o_tsar.data(), o_ref.size() * sizeof(int32_t)) != 0) {
                std::printf("FAIL suite6: Q2_0 128x4 mismatch K=%u\n", K);
                return 1;
            }

            int32_t ref_sums[4] = {}, tsar_sums[4] = {};
            for (int c = 0; c < 4; ++c) {
                std::vector<int16_t> lut((size_t) hvx_q2_n_nibbles_for_k(K) * HVX_Q2_VLUT_LUT_I16_STRIDE, 0);
                ref_sums[c] = hvx_q2_k_u2_build_lut(lut.data(), acts[c].data(), K);
                hvx_vlut16_nibble_gemv_128x1_scalar(o_ref.data() + (size_t) c * HVX_Q2_VLUT_TILE_ROWS, pk.data(), lut.data(), nb);
            }
            hvx_q2_k_tsar_gemv_128x4_scalar(o_tsar.data(), tsar_sums, pk.data(), acts[0].data(), acts[1].data(), acts[2].data(), acts[3].data(), K);
            if (std::memcmp(ref_sums, tsar_sums, sizeof(ref_sums)) != 0 ||
                std::memcmp(o_ref.data(), o_tsar.data(), o_ref.size() * sizeof(int32_t)) != 0) {
                std::printf("FAIL suite6: Q2_K 128x4 mismatch K=%u\n", K);
                return 1;
            }
        }
    }
    std::printf("PASS suite6: T-SAR zero-LUT batched 128x4 Q1_0 / Q2_0 / Q2_K exactness (K=259,1536)\n");
    return 0;
}

static int test_fused_f32_epilogue_and_nan_guards() {
    const uint32_t partial_rows = 93u;
    std::vector<int32_t> dot(HVX_Q2_VLUT_TILE_ROWS);
    std::vector<float>   d_row(HVX_Q2_VLUT_TILE_ROWS);
    std::vector<float>   m_row(HVX_Q2_VLUT_TILE_ROWS);
    std::vector<float>   bias(HVX_Q2_VLUT_TILE_ROWS);
    std::vector<float>   acc_q1(HVX_Q2_VLUT_TILE_ROWS, -7.25f);
    std::vector<float>   acc_q2k(HVX_Q2_VLUT_TILE_ROWS, -7.25f);

    for (uint32_t r = 0; r < HVX_Q2_VLUT_TILE_ROWS; ++r) {
        dot[r]   = (int32_t) (r * 53u) - 3000;
        d_row[r] = 0.01f + 0.0004f * (float) r;
        m_row[r] = 0.006f + 0.0002f * (float) (r % 13u);
        bias[r]  = -0.5f + 0.015f * (float) r;
        if (r < partial_rows) {
            acc_q1[r]  = 0.25f * (float) (r % 7u);
            acc_q2k[r] = 0.25f * (float) (r % 7u);
        }
    }

    // Inject NaN / +Inf / -Inf into inputs and verify zero non-finite leakage while tail rows stay untouched.
    d_row[5]    = NAN;
    m_row[11]   = INFINITY;
    acc_q1[19]  = -INFINITY;
    acc_q2k[19] = -INFINITY;
    bias[37]    = NAN;
    d_row[71]   = 1e38f; // triggers overflow with large dot_i32 -> sanitized to 0

    const float   act_scale = 0.0625f;
    const int32_t act_sum   = -4096;
    std::vector<float> exp_q1(acc_q1);
    std::vector<float> exp_q2k(acc_q2k);

    hvx_q1_0_apply_scale_bias_f32(acc_q1.data(), dot.data(), d_row.data(), bias.data(), act_scale, partial_rows);
    hvx_q2_k_apply_scale_min_bias_f32(
        acc_q2k.data(), dot.data(), d_row.data(), m_row.data(), bias.data(), act_scale, act_sum, partial_rows);

    for (uint32_t r = 0; r < HVX_Q2_VLUT_TILE_ROWS; ++r) {
        if (r >= partial_rows) {
            if (acc_q1[r] != -7.25f || acc_q2k[r] != -7.25f) {
                std::printf("FAIL suite7: tail sentinel overwritten at r=%u\n", r);
                return 1;
            }
            continue;
        }
        if (!std::isfinite(acc_q1[r]) || !std::isfinite(acc_q2k[r])) {
            std::printf("FAIL suite7: non-finite leaked at r=%u\n", r);
            return 1;
        }
        const float a0 = std::isfinite(exp_q1[r]) ? exp_q1[r] : 0.0f;
        const float d0 = std::isfinite(d_row[r]) ? d_row[r] : 0.0f;
        const float m0 = std::isfinite(m_row[r]) ? m_row[r] : 0.0f;
        const float b0 = std::isfinite(bias[r]) ? bias[r] : 0.0f;
        float ref1 = a0 + (act_scale * d0) * (float) dot[r] + b0;
        if (!std::isfinite(ref1)) ref1 = 0.0f;
        float ref2 = a0 + ((d0 * act_scale) * (float) dot[r] + m0 * (-act_scale * (float) act_sum)) + b0;
        if (!std::isfinite(ref2)) ref2 = 0.0f;
        if (std::fabs(acc_q1[r] - ref1) > 1e-4f || std::fabs(acc_q2k[r] - ref2) > 1e-4f) {
            std::printf("FAIL suite7: epilogue mismatch r=%u q1=(%.6g vs %.6g) q2k=(%.6g vs %.6g)\n",
                        r, acc_q1[r], ref1, acc_q2k[r], ref2);
            return 1;
        }
    }

    // Fail-closed guards: non-finite act_scale, null pointers, and valid_rows=0 must be safe no-ops.
    std::vector<float> snap = acc_q2k;
    hvx_q1_0_apply_scale_bias_f32(acc_q1.data(), dot.data(), d_row.data(), bias.data(), NAN, partial_rows);
    hvx_q2_k_apply_scale_min_bias_f32(acc_q2k.data(), dot.data(), d_row.data(), m_row.data(), bias.data(), INFINITY, act_sum, partial_rows);
    hvx_q1_0_apply_scale_bias_f32(nullptr, dot.data(), d_row.data(), bias.data(), act_scale, partial_rows);
    hvx_q2_k_apply_scale_min_bias_f32(acc_q2k.data(), nullptr, d_row.data(), m_row.data(), bias.data(), act_scale, act_sum, partial_rows);
    hvx_q2_k_apply_scale_min_bias_f32(acc_q2k.data(), dot.data(), d_row.data(), m_row.data(), bias.data(), act_scale, act_sum, 0u);
    if (std::memcmp(snap.data(), acc_q2k.data(), snap.size() * sizeof(float)) != 0) {
        std::printf("FAIL suite7: fail-closed guard mutated output buffer\n");
        return 1;
    }

    std::printf("PASS suite7: Q1_0/Q2_0/Q2_K fused FP32 scale+min+bias epilogue, tail & NaN/Inf guards\n");
    return 0;
}

int main() {
    int fails = 0;
    fails += test_q1_0_pack_and_gemv();
    fails += test_q2_0_sym_and_tail();
    fails += test_q2_k_asymmetric_dequant();
    fails += test_worst_case_int16_overflow_guard();
    fails += test_tsar_zero_lut_equivalence();
    fails += test_tsar_zero_lut_batched_128x4();
    fails += test_fused_f32_epilogue_and_nan_guards();
    std::printf("HVX_Q2_VLUT_SUITES_PASSED=%d/7 FAILS=%d\n", 7 - fails, fails);
    return fails ? 1 : 0;
}
