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

int main() {
    int fails = 0;
    if (!test_suite_1_fwht_and_rht_isometry()) { std::printf("FAIL Suite 1\n"); fails++; }
    if (!test_suite_2_outlier_kv_mse_reduction()) { std::printf("FAIL Suite 2\n"); fails++; }
    if (!test_suite_3_qjl_unbiased_inner_product()) { std::printf("FAIL Suite 3\n"); fails++; }
    if (!test_suite_4_layer_handoff_crc_and_adaptive()) { std::printf("FAIL Suite 4\n"); fails++; }
    std::printf("EXT_NPU_KV_CODEC_SUITES_PASSED=%d/4 FAILS=%d\n", 4 - fails, fails);
    return fails ? 1 : 0;
}
