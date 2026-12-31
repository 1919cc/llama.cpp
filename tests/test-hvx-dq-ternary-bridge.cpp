#include "ggml/src/ggml-hexagon/htp/hvx-dq-ternary-bridge.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

static uint32_t g_rng = 0xC115D901u;
static uint32_t next_u32(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}

static float next_uniform(void) {
    return (float) (next_u32() >> 8) * (1.0f / 16777216.0f);
}

static int test_suite1_lossless_transcode(void) {
    const float z_levels[] = { 0.0f, 0.33f, 0.50f, 0.65f, 0.75f, 1.0f };
    for (size_t zi = 0; zi < sizeof(z_levels) / sizeof(z_levels[0]); ++zi) {
        const float z = z_levels[zi];
        const uint32_t n_blks = 64u;
        size_t total_compact_bytes = 0u;
        for (uint32_t b = 0u; b < n_blks; ++b) {
            int8_t trits[HTP_DQ_BLOCK_ELEMS];
            for (uint32_t i = 0u; i < HTP_DQ_BLOCK_ELEMS; ++i) {
                const float r = next_uniform();
                if (r < z) {
                    trits[i] = 0;
                } else {
                    trits[i] = (next_u32() & 1u) ? (int8_t) 1 : (int8_t) -1;
                }
            }
            const float scale = 0.05f + 0.5f * next_uniform();
            htp_dq_bitcos_blk128_t blk;
            uint8_t compact_sign[HTP_DQ_BITCOS_MASK_BYTES];
            uint32_t nnz = 0u;
            total_compact_bytes += htp_dq_encode_bitcos_blk128(trits, scale, &blk, compact_sign, &nnz);

            // Verify compact sign stream expands back to identical sign_mask
            uint8_t expanded_sign[HTP_DQ_BITCOS_MASK_BYTES];
            htp_dq_expand_bitcos_compact(blk.nz_mask, compact_sign, expanded_sign);
            if (memcmp(blk.sign_mask, expanded_sign, HTP_DQ_BITCOS_MASK_BYTES) != 0) {
                printf("FAIL S1: compact BITCOS expand mismatch z=%.2f blk=%u\n", (double) z, b);
                return 1;
            }

            // Verify lossless BITCOS <-> 5-trit roundtrip
            uint8_t packed_5trit[26];
            htp_dq_bitcos_to_5trit_blk128(&blk, packed_5trit);
            htp_dq_bitcos_blk128_t blk2;
            htp_dq_5trit_to_bitcos_blk128(packed_5trit, scale, &blk2);
            if (memcmp(blk.nz_mask, blk2.nz_mask, HTP_DQ_BITCOS_MASK_BYTES) != 0 ||
                memcmp(blk.sign_mask, blk2.sign_mask, HTP_DQ_BITCOS_MASK_BYTES) != 0) {
                printf("FAIL S1: BITCOS <-> 5-trit roundtrip mismatch z=%.2f blk=%u\n", (double) z, b);
                return 1;
            }
        }
        const double bpw = (double) total_compact_bytes * 8.0 / ((double) n_blks * 128.0);
        if (z >= 0.65f && bpw > 1.56) {
            printf("FAIL S1: expected sub-1.56 bpw at z=%.2f, got %.4f\n", (double) z, bpw);
            return 1;
        }
        printf("  [S1] z=%.2f lossless BITCOS<->5-trit OK, compact_bpw=%.4f\n", (double) z, bpw);
    }
    return 0;
}

static int test_suite2_hmx_w8a8_bridge(void) {
    // Test multiple block counts crossing the 128-block int16 chunk boundary
    const uint32_t counts[] = { 1u, 7u, 128u, 135u, 260u };
    int8_t q_scales[32];
    for (uint32_t c = 0u; c < 32u; ++c) {
        q_scales[c] = (int8_t) (20u + (c * 3u));  // in [20, 113]
    }
    for (size_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ++ci) {
        const uint32_t n_blocks = counts[ci];
        std::vector<uint8_t> nz(n_blocks * 16u);
        std::vector<uint8_t> sg(n_blocks * 16u);
        std::vector<int8_t>  dst(n_blocks * 128u);
        int32_t sum_w[32], l1_w[32];

        for (uint32_t b = 0u; b < n_blocks; ++b) {
            for (uint32_t j = 0u; j < 16u; ++j) {
                uint8_t nzb = (uint8_t) (next_u32() & 0xFFu);
                uint8_t sgb = (uint8_t) (next_u32() & 0xFFu) & nzb;
                nz[b * 16u + j] = nzb;
                sg[b * 16u + j] = sgb;
            }
        }
        htp_dq_bitcos_to_hmx_w8a8_scalar(nz.data(), sg.data(), q_scales, dst.data(), sum_w, l1_w, n_blocks);

        // Cross-check every column sum_w and l1_w independently
        int32_t ref_sum[32] = { 0 };
        int32_t ref_l1[32]  = { 0 };
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            for (uint32_t i = 0u; i < 128u; ++i) {
                const int8_t w = dst[b * 128u + i];
                const uint32_t col = i & 31u;
                ref_sum[col] += (int32_t) w;
                ref_l1[col]  += (w < 0) ? -(int32_t) w : (int32_t) w;
                if (w != 0 && w != q_scales[col] && w != -q_scales[col]) {
                    printf("FAIL S2: invalid int8 weight %d at b=%u i=%u\n", (int) w, b, i);
                    return 1;
                }
            }
        }
        if (memcmp(sum_w, ref_sum, sizeof(sum_w)) != 0 || memcmp(l1_w, ref_l1, sizeof(l1_w)) != 0) {
            printf("FAIL S2: sum_w/l1_w mismatch for n_blocks=%u\n", n_blocks);
            return 1;
        }
    }
    printf("  [S2] BITCOS->HMX W8A8 int8 bridge + fused sum_w/l1_w OK (5 block counts, up to 33,280 weights)\n");
    return 0;
}

static int test_suite3_oasis_outlier_split(void) {
    const uint32_t K = 2048u;
    const uint32_t n_blks = K / HTP_DQ_BLOCK_ELEMS;
    const uint32_t M = 64u;

    // Construct activation vector with normal bulk in [-1, +1] plus 4 heavy 40x outlier channels
    std::vector<float> x(K);
    for (uint32_t k = 0u; k < K; ++k) {
        x[k] = (next_uniform() * 2.0f - 1.0f);
    }
    x[17]   =  42.5f;
    x[513]  = -38.0f;
    x[1029] =  45.0f;
    x[1991] = -41.2f;

    std::vector<int8_t> x_bulk_q8(K);
    htp_dq_oasis_split_t split;
    htp_dq_oasis_split_quantize(x.data(), K, 6.0f, 8u, x_bulk_q8.data(), &split);

    if (split.count != 4u) {
        printf("FAIL S3: expected 4 outliers detected, got %u\n", split.count);
        return 1;
    }
    const double scale_ratio = (double) split.naive_scale / (double) split.bulk_scale;
    if (scale_ratio < 30.0) {
        printf("FAIL S3: expected >30x scale tightening, got %.2fx\n", scale_ratio);
        return 1;
    }

    // Naive INT8 quantization of x (without OASIS split)
    std::vector<int8_t> x_naive_q8(K);
    const float inv_naive = 1.0f / split.naive_scale;
    for (uint32_t k = 0u; k < K; ++k) {
        const float q = x[k] * inv_naive;
        const int32_t r = (int32_t) (q >= 0.0f ? (q + 0.5f) : (q - 0.5f));
        x_naive_q8[k] = (int8_t) (r > 127 ? 127 : (r < -127 ? -127 : r));
    }

    // Evaluate M-row ternary GEMV accuracy: exact FP32 vs naive INT8 vs OASIS split
    double sq_err_naive = 0.0;
    double sq_err_oasis = 0.0;
    double sq_ref       = 0.0;
    std::vector<htp_dq_bitcos_blk128_t> row_blks(n_blks);
    std::vector<int8_t> trits(K);

    for (uint32_t m = 0u; m < M; ++m) {
        double ref_dot   = 0.0;
        double naive_dot = 0.0;
        for (uint32_t b = 0u; b < n_blks; ++b) {
            const float w_scale = 0.02f + 0.08f * next_uniform();
            for (uint32_t i = 0u; i < HTP_DQ_BLOCK_ELEMS; ++i) {
                const float r = next_uniform();
                const int8_t t = (r < 0.60f) ? 0 : ((next_u32() & 1u) ? 1 : -1);
                trits[b * HTP_DQ_BLOCK_ELEMS + i] = t;
                const uint32_t k = b * HTP_DQ_BLOCK_ELEMS + i;
                ref_dot   += (double) t * (double) w_scale * (double) x[k];
                naive_dot += (double) t * (double) w_scale * (double) x_naive_q8[k] * (double) split.naive_scale;
            }
            htp_dq_encode_bitcos_blk128(&trits[b * HTP_DQ_BLOCK_ELEMS], w_scale, &row_blks[b], NULL, NULL);
        }
        const double oasis_dot = (double) htp_dq_oasis_bitcos_dot(row_blks.data(), n_blks, x_bulk_q8.data(), &split);
        sq_err_naive += (naive_dot - ref_dot) * (naive_dot - ref_dot);
        sq_err_oasis += (oasis_dot - ref_dot) * (oasis_dot - ref_dot);
        sq_ref       += ref_dot * ref_dot;
    }

    const double rmse_naive = sqrt(sq_err_naive / (double) M);
    const double rmse_oasis = sqrt(sq_err_oasis / (double) M);
    const double err_cut    = rmse_naive / (rmse_oasis > 1e-12 ? rmse_oasis : 1e-12);
    const double rel_oasis  = sqrt(sq_err_oasis / (sq_ref > 1e-12 ? sq_ref : 1e-12));
    printf("  [S3] OASIS split: outliers=%u scale_tighten=%.1fx rmse_naive=%.4f rmse_oasis=%.5f (%.1fx cut, rel=%.4e)\n",
           split.count, scale_ratio, rmse_naive, rmse_oasis, err_cut, rel_oasis);
    if (err_cut < 25.0 || rel_oasis > 2e-3) {
        printf("FAIL S3: insufficient OASIS error reduction (%.1fx, rel=%.4e)\n", err_cut, rel_oasis);
        return 1;
    }
    return 0;
}

static int test_suite4_dq_planner(void) {
    // Model 1: Inkling-2-Mini-PTQ1_0 (26B ternary MoE, z=0.65)
    htp_dq_plan_req_t ink_prefill = {
        26000000000ull, 0.65f, 512u, true, 76.8f, 120.0f, 60.0f, 150.0f, 512ull * 1024ull * 1024ull
    };
    htp_dq_plan_req_t ink_decode = ink_prefill;
    ink_decode.seq_len    = 1u;
    ink_decode.is_prefill = false;

    const htp_dq_plan_res_t r_ip = htp_dq_plan_layout(&ink_prefill);
    const htp_dq_plan_res_t r_id = htp_dq_plan_layout(&ink_decode);

    if (r_ip.storage_fmt != HTP_DQ_FMT_BITCOS_ADAPT ||
        r_ip.compute_fmt != HTP_DQ_FMT_HMX_W8A8_TILE || !r_ip.use_vtcm_bridge ||
        r_id.compute_fmt != HTP_DQ_FMT_BITCOS_ADAPT || r_id.use_vtcm_bridge ||
        r_ip.fits_soc_vmem || r_ip.ddr_savings_pct < 28.0) {
        printf("FAIL S4: Inkling-2-Mini DQ plan unexpected (fmt=%d/%d sav=%.2f%% fits=%d)\n",
               (int) r_ip.storage_fmt, (int) r_ip.compute_fmt, r_ip.ddr_savings_pct, (int) r_ip.fits_soc_vmem);
        return 1;
    }

    // Model 2: Qwen3.5-2B-PTQ1_0 (2B ternary, z=0.45 -> 5-trit 1.625 bpw beats BITCOS 1.675 bpw)
    htp_dq_plan_req_t qw_dec = {
        2000000000ull, 0.45f, 1u, false, 76.8f, 120.0f, 60.0f, 150.0f, 512ull * 1024ull * 1024ull
    };
    const htp_dq_plan_res_t r_qd = htp_dq_plan_layout(&qw_dec);
    if (r_qd.storage_fmt != HTP_DQ_FMT_PTQ1_5TRIT || !r_qd.fits_soc_vmem || r_qd.ddr_savings_pct < 22.0) {
        printf("FAIL S4: Qwen3.5-2B DQ plan unexpected (fmt=%d sav=%.2f%% fits=%d)\n",
               (int) r_qd.storage_fmt, r_qd.ddr_savings_pct, (int) r_qd.fits_soc_vmem);
        return 1;
    }

    printf("  [S4] Inkling-26B(z=0.65): BITCOS %.3f bpw (%.2f vs %.2f GiB, -%.1f%% DDR, prefill->HMX_W8A8, decode->HVX_vlut, eNPU)\n",
           r_ip.storage_bpw,
           (double) r_ip.storage_bytes / (1024.0 * 1024.0 * 1024.0),
           (double) r_ip.q2_0_baseline_bytes / (1024.0 * 1024.0 * 1024.0),
           r_ip.ddr_savings_pct);
    printf("  [S4] Qwen3.5-2B(z=0.45): 5-trit %.3f bpw (%.2f GiB, -%.1f%% DDR, fits_soc_vmem=%d)\n",
           r_qd.storage_bpw,
           (double) r_qd.storage_bytes / (1024.0 * 1024.0 * 1024.0),
           r_qd.ddr_savings_pct, (int) r_qd.fits_soc_vmem);
    return 0;
}

static int test_suite5_signed_scales_nan_and_bounds(void) {
    // 1. Signed q_scales in [-127, 127] across 135 blocks (> 128 chunk boundary) + n_blocks=0
    const uint32_t n_blocks = 135u;
    std::vector<uint8_t> nz(n_blocks * 16u), sg(n_blocks * 16u);
    std::vector<int8_t>  dst(n_blocks * 128u);
    int8_t  signed_qs[32];
    int32_t sum_w[32], l1_w[32];
    for (uint32_t c = 0u; c < 32u; ++c) {
        signed_qs[c] = (int8_t) ((c & 1u) ? -(int) (20u + c * 3u) : (int) (20u + c * 3u));
    }
    for (size_t i = 0; i < nz.size(); ++i) {
        nz[i] = (uint8_t) (next_u32() & 0xFFu);
        sg[i] = (uint8_t) (next_u32() & 0xFFu) & nz[i];
    }
    htp_dq_bitcos_to_hmx_w8a8_scalar(nz.data(), sg.data(), signed_qs, dst.data(), sum_w, l1_w, n_blocks);
    for (uint32_t c = 0u; c < 32u; ++c) {
        if (l1_w[c] < 0) {
            printf("FAIL S5: negative l1_w[%u]=%d for signed q_scale=%d\n", c, l1_w[c], (int) signed_qs[c]);
            return 1;
        }
    }
    int32_t z_sum[32], z_l1[32];
    htp_dq_bitcos_to_hmx_w8a8_scalar(nz.data(), sg.data(), signed_qs, dst.data(), z_sum, z_l1, 0u);
    for (uint32_t c = 0u; c < 32u; ++c) {
        if (z_sum[c] != 0 || z_l1[c] != 0) {
            printf("FAIL S5: n_blocks=0 non-zero stats\n");
            return 1;
        }
    }

    // 2. OASIS NaN/Inf sanitization + out-of-range outlier index bounds check
    std::vector<float> x(256u, 0.0f);
    for (uint32_t k = 0u; k < 256u; ++k) x[k] = next_uniform() * 2.0f - 1.0f;
    x[5]   = std::numeric_limits<float>::quiet_NaN();
    x[42]  = std::numeric_limits<float>::infinity();
    x[99]  = -std::numeric_limits<float>::infinity();
    x[150] = 35.0f;
    std::vector<int8_t> q8(256u);
    htp_dq_oasis_split_t split;
    htp_dq_oasis_split_quantize(x.data(), 256u, 5.0f, 4u, q8.data(), &split);
    if (!std::isfinite(split.bulk_scale) || !std::isfinite(split.naive_scale) ||
        q8[5] != 0 || q8[42] != 0 || q8[99] != 0 || split.count != 1u || split.idx[0] != 150u) {
        printf("FAIL S5: OASIS NaN/Inf guard failed (cnt=%u idx0=%u)\n", split.count, (unsigned) split.idx[0]);
        return 1;
    }
    // Out-of-bounds outlier index must be safely ignored by htp_dq_oasis_bitcos_dot
    split.idx[1] = 9999u;
    split.val[1] = 100.0f;
    split.count  = 2u;
    htp_dq_bitcos_blk128_t blks[2];
    memset(blks, 0, sizeof(blks));
    const float d = htp_dq_oasis_bitcos_dot(blks, 2u, q8.data(), &split);
    if (!std::isfinite(d)) {
        printf("FAIL S5: OOB outlier dot returned non-finite\n");
        return 1;
    }
    printf("  [S5] Signed q_scales, n_blocks=0, OASIS NaN/Inf sanitization, and OOB outlier guard OK\n");
    return 0;
}

static int test_suite6_oasis_bitcos_dot4_and_safety(void) {
    const uint32_t blk_counts[] = { 1u, 7u, 8u, 13u, 32u };
    for (size_t ci = 0; ci < sizeof(blk_counts) / sizeof(blk_counts[0]); ++ci) {
        const uint32_t nb = blk_counts[ci];
        const uint32_t K  = nb * HTP_DQ_BLOCK_ELEMS;
        std::vector<float> x(K);
        for (uint32_t k = 0u; k < K; ++k) x[k] = next_uniform() * 2.0f - 1.0f;
        x[3] = 28.0f;
        if (K > 200u) x[197] = -31.5f;

        std::vector<int8_t> q8(K);
        htp_dq_oasis_split_t split;
        htp_dq_oasis_split_quantize(x.data(), K, 5.0f, 8u, q8.data(), &split);

        std::vector<htp_dq_bitcos_blk128_t> rows[4];
        const htp_dq_bitcos_blk128_t * ptrs[4];
        for (int r = 0; r < 4; ++r) {
            rows[r].resize(nb);
            for (uint32_t b = 0u; b < nb; ++b) {
                int8_t trits[HTP_DQ_BLOCK_ELEMS];
                for (uint32_t i = 0u; i < HTP_DQ_BLOCK_ELEMS; ++i) {
                    const float u = next_uniform();
                    trits[i] = (u < 0.25f) ? -1 : ((u < 0.50f) ? 1 : 0);
                }
                const float sc = 0.05f + 0.1f * (float) (r + 1);
                htp_dq_encode_bitcos_blk128(trits, sc, &rows[r][b], nullptr, nullptr);
            }
            ptrs[r] = rows[r].data();
        }

        float out4[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        htp_dq_oasis_bitcos_dot4(ptrs, nb, q8.data(), &split, out4);
        for (int r = 0; r < 4; ++r) {
            const float ref = htp_dq_oasis_bitcos_dot(ptrs[r], nb, q8.data(), &split);
            if (fabsf(out4[r] - ref) > 1e-5f * (1.0f + fabsf(ref))) {
                printf("FAIL S6: nb=%u r=%d out4=%g ref=%g\n", nb, r, out4[r], ref);
                return 1;
            }
        }
    }

    // Null, n_blks=0, and non-finite scale/outlier fail-closed checks
    float z4[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    htp_dq_oasis_bitcos_dot4(nullptr, 0u, nullptr, nullptr, z4);
    if (z4[0] != 0.0f || z4[1] != 0.0f || z4[2] != 0.0f || z4[3] != 0.0f) {
        printf("FAIL S6: null dot4 did not zero outputs\n");
        return 1;
    }
    htp_dq_bitcos_blk128_t bad_blk;
    memset(&bad_blk, 0, sizeof(bad_blk));
    bad_blk.nz_mask[0] = 0xFF;
    bad_blk.scale = std::numeric_limits<float>::quiet_NaN();
    int8_t q8_one[128];
    memset(q8_one, 7, sizeof(q8_one));
    htp_dq_oasis_split_t bad_sp;
    memset(&bad_sp, 0, sizeof(bad_sp));
    bad_sp.bulk_scale = std::numeric_limits<float>::infinity();
    bad_sp.count = 1u;
    bad_sp.idx[0] = 0u;
    bad_sp.val[0] = std::numeric_limits<float>::quiet_NaN();
    const float bad_d = htp_dq_oasis_bitcos_dot(&bad_blk, 1u, q8_one, &bad_sp);
    if (!std::isfinite(bad_d) || bad_d != 0.0f) {
        printf("FAIL S6: non-finite scale/outlier not sanitized (got %g)\n", bad_d);
        return 1;
    }
    printf("  [S6] OASIS+BITCOS 4-row batched dot parity (nb=1..32) and null/NaN/Inf guards OK\n");
    return 0;
}

int main(void) {
    int fails = 0;
    fails += test_suite1_lossless_transcode();
    fails += test_suite2_hmx_w8a8_bridge();
    fails += test_suite3_oasis_outlier_split();
    fails += test_suite4_dq_planner();
    fails += test_suite5_signed_scales_nan_and_bounds();
    fails += test_suite6_oasis_bitcos_dot4_and_safety();
    if (fails == 0) {
        printf("ALL 6 DQ TERNARY BRIDGE SUITES PASSED\n");
    }
    return fails;
}
