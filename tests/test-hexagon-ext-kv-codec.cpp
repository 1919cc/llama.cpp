#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "htp-ext-kv-codec.h"

static bool test_suite_1_fwht_and_rht_isometry() {
    std::mt19937 rng(1061);
    std::normal_distribution<float> dist(0.0f, 1.5f);

    double max_inv_err  = 0.0;
    double max_norm_err = 0.0;
    double max_dot_err  = 0.0;

    for (int t = 0; t < 256; ++t) {
        float x[32], y[32], x2[32], sx[32], sy[32];
        double dot_ref = 0.0, norm_ref = 0.0;
        for (int i = 0; i < 32; ++i) {
            x[i] = dist(rng);
            y[i] = dist(rng);
            x2[i] = x[i];
            dot_ref  += (double) x[i] * (double) y[i];
            norm_ref += (double) x[i] * (double) x[i];
        }
        htp_ext_fwht32_inplace(x2);
        htp_ext_fwht32_inplace(x2);
        for (int i = 0; i < 32; ++i) {
            double e = std::fabs((double) x2[i] - (double) x[i]);
            if (e > max_inv_err) max_inv_err = e;
        }

        htp_ext_qjl_project32(x, (uint32_t) t + 77u, sx);
        htp_ext_qjl_project32(y, (uint32_t) t + 77u, sy);
        double dot_p = 0.0, norm_p = 0.0;
        for (int i = 0; i < 32; ++i) {
            dot_p  += (double) sx[i] * (double) sy[i];
            norm_p += (double) sx[i] * (double) sx[i];
        }
        double ne = std::fabs(norm_p - norm_ref) / (norm_ref + 1e-9);
        double de = std::fabs(dot_p - dot_ref) / (std::fabs(dot_ref) + 1.0);
        if (ne > max_norm_err) max_norm_err = ne;
        if (de > max_dot_err) max_dot_err = de;
    }

    std::printf("[Suite 1] FWHT32 involution max_err=%.2e | RHT norm_err=%.2e dot_err=%.2e\n",
                max_inv_err, max_norm_err, max_dot_err);
    return max_inv_err < 1e-5 && max_norm_err < 1e-5 && max_dot_err < 1e-5;
}

static bool test_suite_2_outlier_kv_mse_reduction() {
    std::mt19937 rng(1062);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    double mse_plain = 0.0;
    double mse_wht   = 0.0;
    double ref_pow   = 0.0;

    // Mimic RoPE/channel KV outlier spikes (1 outlier at ~22x per 32-dim group)
    for (int b = 0; b < 512; ++b) {
        float x[32], r_plain[32], r_wht[32];
        for (int i = 0; i < 32; ++i) x[i] = dist(rng);
        x[b % 32] += (b % 2 ? 22.0f : -22.0f);

        htp_ext_kv_block_2bit b_plain, b_wht;
        htp_ext_kv_quant_2bit_block(x, &b_plain, nullptr, false);
        htp_ext_kv_dequant_2bit_block(&b_plain, r_plain, false);

        htp_ext_kv_quant_2bit_block(x, &b_wht, nullptr, true);
        htp_ext_kv_dequant_2bit_block(&b_wht, r_wht, true);

        for (int i = 0; i < 32; ++i) {
            double dp = (double) x[i] - (double) r_plain[i];
            double dw = (double) x[i] - (double) r_wht[i];
            mse_plain += dp * dp;
            mse_wht   += dw * dw;
            ref_pow   += (double) x[i] * (double) x[i];
        }
    }

    const double gain = mse_plain / (mse_wht + 1e-12);
    std::printf("[Suite 2] Outlier KV 2-bit Lloyd-Max rel_mse: plain=%.4f -> FWHT32=%.4f (%.2fx MSE cut)\n",
                mse_plain / ref_pow, mse_wht / ref_pow, gain);
    return gain > 2.5 && (mse_wht / ref_pow) < 0.25;
}

static bool test_suite_3_qjl_unbiased_inner_product() {
    std::mt19937 rng(1063);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // 256 heads x 128-dim (4 blocks of 32) Q-K attention pairs with correlated components
    const int n_pairs = 512;
    const int d_blocks = 4; // head_dim = 128

    double bias_2bit = 0.0, bias_qjl = 0.0;
    double err2_2bit = 0.0, err2_qjl = 0.0;
    double dot_pow   = 0.0;

    for (int p = 0; p < n_pairs; ++p) {
        double true_dot = 0.0, dot_2bit = 0.0, dot_qjl = 0.0;

        for (int blk = 0; blk < d_blocks; ++blk) {
            float q[32], k[32];
            for (int i = 0; i < 32; ++i) {
                float shared = dist(rng);
                q[i] = 0.7f * shared + 0.7f * dist(rng);
                k[i] = 0.7f * shared + 0.7f * dist(rng);
                true_dot += (double) q[i] * (double) k[i];
            }
            const uint32_t seed = (uint32_t) (p * 17 + blk * 31 + 1);
            htp_ext_kv_block_2bit_qjl qblk;
            htp_ext_kv_quant_2bit_qjl_block(k, seed, &qblk);

            htp_ext_kv_block_2bit base_blk;
            base_blk.rms_f16 = qblk.rms_f16;
            std::memcpy(base_blk.qs, qblk.qs, sizeof(base_blk.qs));
            float k_rec[32];
            htp_ext_kv_dequant_2bit_block(&base_blk, k_rec, true);
            for (int i = 0; i < 32; ++i) {
                dot_2bit += (double) q[i] * (double) k_rec[i];
            }
            dot_qjl += (double) htp_ext_kv_dot_2bit_qjl_block(q, &qblk, seed);
        }

        bias_2bit += (dot_2bit - true_dot);
        bias_qjl  += (dot_qjl - true_dot);
        err2_2bit += (dot_2bit - true_dot) * (dot_2bit - true_dot);
        err2_qjl  += (dot_qjl - true_dot) * (dot_qjl - true_dot);
        dot_pow   += true_dot * true_dot;
    }

    const double mean_bias_2bit = bias_2bit / n_pairs;
    const double mean_bias_qjl  = bias_qjl / n_pairs;
    const double rel_rmse_2bit  = std::sqrt(err2_2bit / dot_pow);
    const double rel_rmse_qjl   = std::sqrt(err2_qjl / dot_pow);
    std::printf("[Suite 3] 128-dim Q.K (512 pairs): 2bit_wht bias=%+.3f rel_rmse=%.4f | 2bit_qjl bias=%+.3f rel_rmse=%.4f\n",
                mean_bias_2bit, rel_rmse_2bit, mean_bias_qjl, rel_rmse_qjl);
    return rel_rmse_qjl < rel_rmse_2bit && std::fabs(mean_bias_qjl) < 1.5 && rel_rmse_qjl < 0.12;
}

static bool test_suite_4_layer_handoff_crc_and_adaptive() {
    const uint16_t n_kv_heads = 8;
    const uint32_t n_tokens   = 64;
    const uint16_t head_dim   = 128;
    const size_t n_elems = (size_t) n_kv_heads * n_tokens * head_dim;

    std::mt19937 rng(1064);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v_src(n_elems);
    for (size_t i = 0; i < n_elems; ++i) v_src[i] = dist(rng);

    // Inject 16 extreme sparse spike blocks to trigger AUTO Q4_0 fallback
    for (size_t b = 0; b < 16; ++b) {
        float * blk = v_src.data() + (b * 113u) * 32u;
        for (int j = 0; j < 32; ++j) blk[j] = 1e-4f * dist(rng);
        blk[3] = 500.0f;
    }

    // Test 2BIT_WHT (V layer)
    htp_ext_kv_layer_packet pkt_v;
    if (!htp_ext_kv_codec_pack_layer(v_src.data(), 7, n_kv_heads, n_tokens, head_dim, false, HTP_EXT_KV_MODE_2BIT_WHT, 0.08f, &pkt_v)) {
        return false;
    }
    std::vector<float> v_dec;
    if (!htp_ext_kv_codec_unpack_layer(pkt_v, &v_dec)) return false;

    // Test AUTO adaptive mode (0.20 rel MSE cap keeps normal Gaussian blocks at 2.5 bpw, escalates spike blocks)
    htp_ext_kv_layer_packet pkt_auto;
    if (!htp_ext_kv_codec_pack_layer(v_src.data(), 7, n_kv_heads, n_tokens, head_dim, false, HTP_EXT_KV_MODE_AUTO, 0.20f, &pkt_auto)) {
        return false;
    }
    std::vector<float> v_auto;
    if (!htp_ext_kv_codec_unpack_layer(pkt_auto, &v_auto)) return false;

    // Test Key 2BIT_QJL mode
    htp_ext_kv_layer_packet pkt_k;
    if (!htp_ext_kv_codec_pack_layer(v_src.data(), 7, n_kv_heads, n_tokens, head_dim, true, HTP_EXT_KV_MODE_2BIT_QJL, 0.08f, &pkt_k)) {
        return false;
    }
    std::vector<float> k_dec;
    if (!htp_ext_kv_codec_unpack_layer(pkt_k, &k_dec)) return false;

    // Verify CRC32 detects single-bit corruption
    htp_ext_kv_layer_packet corrupt = pkt_v;
    corrupt.payload[corrupt.payload.size() / 2] ^= 0x04u;
    std::vector<float> bad_out;
    if (htp_ext_kv_codec_unpack_layer(corrupt, &bad_out)) {
        std::printf("[Suite 4] FAIL: CRC32 missed payload corruption\n");
        return false;
    }

    // Cosine similarity on decoded values
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n_elems; ++i) {
        dot += (double) v_src[i] * (double) v_auto[i];
        na  += (double) v_src[i] * (double) v_src[i];
        nb  += (double) v_auto[i] * (double) v_auto[i];
    }
    const double cos_auto = dot / (std::sqrt(na * nb) + 1e-12);

    std::printf("[Suite 4] Layer handoff (%ux%ux%u): 2BIT_WHT=%.2fx | 2BIT_QJL=%.2fx | AUTO=%.2fx (fallback=%zu/%zu, cos=%.6f, crc_guard=OK)\n",
                n_kv_heads, n_tokens, head_dim,
                pkt_v.stats.compression_ratio(),
                pkt_k.stats.compression_ratio(),
                pkt_auto.stats.compression_ratio(),
                pkt_auto.stats.fallback_blocks,
                pkt_auto.stats.total_blocks,
                cos_auto);

    return pkt_v.stats.compression_ratio() > 5.7 &&
           pkt_k.stats.compression_ratio() > 3.7 &&
           pkt_auto.stats.compression_ratio() > 5.0 &&
           pkt_auto.stats.fallback_blocks >= 16 &&
           pkt_auto.stats.fallback_blocks < pkt_auto.stats.total_blocks / 4 &&
           cos_auto > 0.96;
}

static bool test_suite_5_splitzip_lossless_fp16_bf16() {
    // 1. Exhaustive bit-exact test over ALL 65,536 16-bit bit patterns (including -0.0, subnormals, +-Inf, qNaN, sNaN)
    // plus non-multiple-of-128 tail length (65536 + 37 = 65573).
    std::vector<uint16_t> all16(65573);
    for (size_t i = 0; i < 65536; ++i) all16[i] = (uint16_t) i;
    for (size_t i = 65536; i < all16.size(); ++i) all16[i] = (uint16_t) (0x3c00u + (i & 31u));

    for (int bf = 0; bf < 2; ++bf) {
        const bool is_bf16 = (bf != 0);
        std::vector<uint8_t> buf(htp_ext_kv_splitzip_max_bytes(all16.size()));
        const size_t enc_sz = htp_ext_kv_splitzip_encode_u16(all16.data(), all16.size(), is_bf16, buf.data(), buf.size());
        if (enc_sz == 0 || enc_sz > buf.size()) {
            std::printf("[Suite 5] FAIL: exhaustive encode bf16=%d sz=%zu\n", bf, enc_sz);
            return false;
        }
        std::vector<uint16_t> dec(all16.size(), 0xbeefu);
        bool dec_bf16 = !is_bf16;
        if (!htp_ext_kv_splitzip_decode_u16(buf.data(), enc_sz, dec.data(), dec.size(), &dec_bf16) || dec_bf16 != is_bf16) {
            std::printf("[Suite 5] FAIL: exhaustive decode bf16=%d\n", bf);
            return false;
        }
        if (std::memcmp(all16.data(), dec.data(), all16.size() * sizeof(uint16_t)) != 0) {
            std::printf("[Suite 5] FAIL: bit mismatch on exhaustive bf16=%d\n", bf);
            return false;
        }
    }

    // 2. Realistic skewed LLM KV cache distribution (narrow exponent concentration + occasional outliers).
    std::mt19937 rng(1375);
    std::normal_distribution<float> dist(0.0f, 0.35f);
    const size_t n_kv = 8u * 64u * 128u; // 65,536 elems = 128 KiB raw FP16/BF16
    std::vector<float>    kv_f32(n_kv);
    std::vector<uint16_t> kv_f16(n_kv), kv_bf16(n_kv);
    for (size_t i = 0; i < n_kv; ++i) {
        float v = dist(rng);
        if ((i % 257u) == 0u) v *= 16.0f; // rare channel outlier
        kv_f32[i]  = v;
        kv_f16[i]  = htp_ext_kv_detail::f32_to_f16_bits(v);
        kv_bf16[i] = htp_ext_kv_detail::f32_to_bf16_bits(v);
    }

    std::vector<uint8_t> enc_f16(htp_ext_kv_splitzip_max_bytes(n_kv));
    std::vector<uint8_t> enc_bf16(htp_ext_kv_splitzip_max_bytes(n_kv));
    const size_t sz_f16  = htp_ext_kv_splitzip_encode_u16(kv_f16.data(),  n_kv, false, enc_f16.data(),  enc_f16.size());
    const size_t sz_bf16 = htp_ext_kv_splitzip_encode_u16(kv_bf16.data(), n_kv, true,  enc_bf16.data(), enc_bf16.size());
    if (sz_f16 == 0 || sz_bf16 == 0) return false;

    std::vector<uint16_t> dec_f16(n_kv), dec_bf16(n_kv);
    if (!htp_ext_kv_splitzip_decode_u16(enc_f16.data(),  sz_f16,  dec_f16.data(),  n_kv) ||
        !htp_ext_kv_splitzip_decode_u16(enc_bf16.data(), sz_bf16, dec_bf16.data(), n_kv)) {
        return false;
    }
    if (std::memcmp(kv_f16.data(), dec_f16.data(), n_kv * 2u) != 0 ||
        std::memcmp(kv_bf16.data(), dec_bf16.data(), n_kv * 2u) != 0) {
        return false;
    }

    // 3. Layer packet integration (HTP_EXT_KV_MODE_SPLITZIP_F16 / BF16) + bit-exact F32 round-trip vs F16/BF16 ref.
    htp_ext_kv_layer_packet pkt_f16, pkt_bf16;
    if (!htp_ext_kv_codec_pack_layer(kv_f32.data(), 3, 8, 64, 128, true, HTP_EXT_KV_MODE_SPLITZIP_F16, 0.0f, &pkt_f16) ||
        !htp_ext_kv_codec_pack_layer(kv_f32.data(), 3, 8, 64, 128, false, HTP_EXT_KV_MODE_SPLITZIP_BF16, 0.0f, &pkt_bf16)) {
        return false;
    }
    std::vector<float> out_f16, out_bf16;
    if (!htp_ext_kv_codec_unpack_layer(pkt_f16, &out_f16) || !htp_ext_kv_codec_unpack_layer(pkt_bf16, &out_bf16)) {
        return false;
    }
    for (size_t i = 0; i < n_kv; ++i) {
        if (out_f16[i] != htp_ext_kv_detail::f16_bits_to_f32(kv_f16[i]) ||
            out_bf16[i] != htp_ext_kv_detail::bf16_bits_to_f32(kv_bf16[i])) {
            return false;
        }
    }

    // 4. Random incompressible payload: raw bypass must cap overhead to <= +0.5%.
    std::vector<uint16_t> rnd16(4096);
    for (size_t i = 0; i < rnd16.size(); ++i) rnd16[i] = (uint16_t) rng();
    std::vector<uint8_t> enc_rnd(htp_ext_kv_splitzip_max_bytes(rnd16.size()));
    const size_t sz_rnd = htp_ext_kv_splitzip_encode_u16(rnd16.data(), rnd16.size(), true, enc_rnd.data(), enc_rnd.size());
    if (sz_rnd == 0 || sz_rnd > rnd16.size() * 2u + 64u) return false;

    const double ratio_f16  = (double) (n_kv * 2u) / (double) sz_f16;
    const double ratio_bf16 = (double) (n_kv * 2u) / (double) sz_bf16;
    std::printf("[Suite 5] SplitZip bit-exact lossless (65536 all-patterns + 64K KV): FP16=%.2fx | BF16=%.2fx | rnd_overhead=%+zd B\n",
                ratio_f16, ratio_bf16, (ptrdiff_t) sz_rnd - (ptrdiff_t) (rnd16.size() * 2u));
    return ratio_f16 > 1.12 && ratio_bf16 > 1.38;
}

static bool test_suite_6_reliability_nan_inf_and_corrupt_guards() {
    // 1. NaN/Inf inputs in lossy 2-bit / QJL / Q4 must sanitize to finite outputs (never poison block).
    float dirty[32];
    for (int i = 0; i < 32; ++i) dirty[i] = (float) (i - 16) * 0.25f;
    dirty[5]  = std::nanf("");
    dirty[11] = INFINITY;
    dirty[23] = -INFINITY;

    htp_ext_kv_block_2bit b2;
    float r2[32];
    htp_ext_kv_quant_2bit_block(dirty, &b2, nullptr, true);
    htp_ext_kv_dequant_2bit_block(&b2, r2, true);

    htp_ext_kv_block_2bit_qjl bq;
    htp_ext_kv_quant_2bit_qjl_block(dirty, 42u, &bq);
    float qvec[32];
    for (int i = 0; i < 32; ++i) qvec[i] = 0.5f;
    const float qdot = htp_ext_kv_dot_2bit_qjl_block(qvec, &bq, 42u);

    htp_ext_kv_block_q4 b4;
    float r4[32];
    htp_ext_kv_quant_q4_block(dirty, &b4);
    htp_ext_kv_dequant_q4_block(&b4, r4);

    for (int i = 0; i < 32; ++i) {
        if (!std::isfinite(r2[i]) || !std::isfinite(r4[i])) return false;
    }
    if (!std::isfinite(qdot)) return false;

    // 2. SplitZip fail-closed guards: null args, undersized dst, truncated stream, CRC bitflip, wrong expected_elems.
    uint16_t vals[64];
    for (int i = 0; i < 64; ++i) vals[i] = 0x3c00u;
    std::vector<uint8_t> enc(htp_ext_kv_splitzip_max_bytes(64));
    const size_t sz = htp_ext_kv_splitzip_encode_u16(vals, 64, false, enc.data(), enc.size());
    if (sz == 0) return false;
    if (htp_ext_kv_splitzip_encode_u16(nullptr, 64, false, enc.data(), enc.size()) != 0) return false;
    if (htp_ext_kv_splitzip_encode_u16(vals, 64, false, enc.data(), 8) != 0) return false;

    uint16_t out[64];
    if (htp_ext_kv_splitzip_decode_u16(enc.data(), sz - 1, out, 64)) return false; // truncated
    if (htp_ext_kv_splitzip_decode_u16(enc.data(), sz, out, 63)) return false;     // elem mismatch
    enc[sz - 1] ^= 0x01u;
    if (htp_ext_kv_splitzip_decode_u16(enc.data(), sz, out, 64)) return false;     // CRC mismatch

    std::printf("[Suite 6] Reliability guards: NaN/Inf sanitized (qdot=%.3f) | SplitZip trunc/len/CRC fail-closed=OK\n", qdot);
    return true;
}

int main() {
    int fails = 0;
    if (!test_suite_1_fwht_and_rht_isometry()) { std::printf("FAIL Suite 1\n"); fails++; }
    if (!test_suite_2_outlier_kv_mse_reduction()) { std::printf("FAIL Suite 2\n"); fails++; }
    if (!test_suite_3_qjl_unbiased_inner_product()) { std::printf("FAIL Suite 3\n"); fails++; }
    if (!test_suite_4_layer_handoff_crc_and_adaptive()) { std::printf("FAIL Suite 4\n"); fails++; }
    if (!test_suite_5_splitzip_lossless_fp16_bf16()) { std::printf("FAIL Suite 5\n"); fails++; }
    if (!test_suite_6_reliability_nan_inf_and_corrupt_guards()) { std::printf("FAIL Suite 6\n"); fails++; }
    std::printf("EXT_NPU_KV_CODEC_SUITES_PASSED=%d/6 FAILS=%d\n", 6 - fails, fails);
    return fails ? 1 : 0;
}
