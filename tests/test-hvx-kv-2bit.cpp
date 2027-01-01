// Standalone host & NDK verification suite for hvx-kv-2bit.h (TurboQuant FWHT32 + 2-bit Lloyd-Max KV).
#include "htp/hvx-kv-2bit.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

static uint32_t xorshift32(uint32_t & s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static float rand_normal(uint32_t & s) {
    float acc = 0.0f;
    for (int i = 0; i < 12; ++i) {
        acc += (float) (xorshift32(s) & 0xFFFFu) / 65536.0f;
    }
    return acc - 6.0f;
}

int main() {
    int fails = 0;
    uint32_t rng = 0x20261219u;

    // Suite 1: FWHT32 symmetry, orthogonality, and exact self-inversion (H_32^2 = I)
    {
        float x[32], y[32], z[32];
        for (int i = 0; i < 32; ++i) x[i] = rand_normal(rng) * 3.5f;
        kv2_fwht32_f32_scalar(x, y);
        kv2_fwht32_f32_scalar(y, z);
        double max_inv_err = 0.0;
        double norm_x = 0.0, norm_y = 0.0;
        for (int i = 0; i < 32; ++i) {
            max_inv_err = std::fmax(max_inv_err, std::fabs((double) x[i] - (double) z[i]));
            norm_x += (double) x[i] * x[i];
            norm_y += (double) y[i] * y[i];
        }
        const double norm_rel = std::fabs(norm_x - norm_y) / norm_x;
        const bool ok = (max_inv_err < 2e-6) && (norm_rel < 1e-6) && (sizeof(kv2_fwht32_block) == 10);
        if (!ok) ++fails;
        printf("Suite 1 (FWHT32 self-inverse & 10B/32=2.50bpw): ok=%d inv_err=%.2e norm_rel=%.2e bytes=%zu ratio_vs_fp16=%.2fx\n",
               (int) ok, max_inv_err, norm_rel, sizeof(kv2_fwht32_block), 64.0 / (double) sizeof(kv2_fwht32_block));
    }

    // Suite 2: Outlier MSE reduction vs unrotated plain 2-bit quantization (heavy channel outlier)
    {
        constexpr uint32_t N_BLKS = 256;
        double mse_plain = 0.0;
        double mse_fwht  = 0.0;
        for (uint32_t b = 0; b < N_BLKS; ++b) {
            float x[32];
            for (int i = 0; i < 32; ++i) x[i] = rand_normal(rng);
            // Inject typical LLM KV outlier channel (15x magnitude in 1 channel)
            x[b & 31] = (b & 1 ? 15.0f : -15.0f);

            // Plain unrotated 2-bit minimax quant
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[i]));
            const float step = amax / 1.5f;
            for (int i = 0; i < 32; ++i) {
                float q = std::round(x[i] / step - 0.5f) + 0.5f;
                if (q > 1.5f) q = 1.5f;
                if (q < -1.5f) q = -1.5f;
                const double e = (double) (q * step) - (double) x[i];
                mse_plain += e * e;
            }

            // FWHT32 + 2-bit Lloyd-Max quant
            kv2_fwht32_block blk;
            float rec[32];
            kv2_quantize_block_f32_scalar(x, &blk);
            kv2_dequantize_block_f32_scalar(&blk, rec);
            for (int i = 0; i < 32; ++i) {
                const double e = (double) rec[i] - (double) x[i];
                mse_fwht += e * e;
            }
        }
        const double mse_cut = mse_plain / mse_fwht;
        const bool ok = (mse_cut > 3.5);
        if (!ok) ++fails;
        printf("Suite 2 (Outlier MSE vs plain 2-bit): ok=%d plain_mse=%.4f fwht_mse=%.4f mse_cut=%.2fx\n",
               (int) ok, mse_plain / (N_BLKS * 32), mse_fwht / (N_BLKS * 32), mse_cut);
    }

    // Suite 3: End-to-end rotated FlashAttention (D=128, T=256 tokens, zero per-token inverse FWHT!)
    {
        constexpr uint32_t D = 128;
        constexpr uint32_t NB = D / 32;
        constexpr uint32_t T = 256;
        std::vector<float> Q(D), Q_rot(D);
        std::vector<float> K(T * D), V(T * D);
        std::vector<kv2_fwht32_block> K2(T * NB), V2(T * NB);

        for (uint32_t i = 0; i < D; ++i) Q[i] = rand_normal(rng) * 0.4f;
        for (uint32_t nb = 0; nb < NB; ++nb) kv2_fwht32_f32_scalar(&Q[nb * 32], &Q_rot[nb * 32]);

        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t i = 0; i < D; ++i) {
                K[t * D + i] = rand_normal(rng) * 0.5f;
                V[t * D + i] = rand_normal(rng) * 0.5f;
            }
            // Plant a strong needle key at t=73 to verify sharp softmax retrieval
            if (t == 73) {
                for (uint32_t i = 0; i < D; ++i) K[t * D + i] = Q[i] * 2.5f;
            }
            for (uint32_t nb = 0; nb < NB; ++nb) {
                kv2_quantize_block_f32_scalar(&K[t * D + nb * 32], &K2[t * NB + nb]);
                kv2_quantize_block_f32_scalar(&V[t * D + nb * 32], &V2[t * NB + nb]);
            }
        }

        const float scale = 1.0f / std::sqrt((float) D);
        std::vector<float> sc_ref(T), sc_q2(T);
        float m_ref = -1e30f, m_q2 = -1e30f;
        for (uint32_t t = 0; t < T; ++t) {
            float dot = 0.0f;
            for (uint32_t i = 0; i < D; ++i) dot += Q[i] * K[t * D + i];
            sc_ref[t] = dot * scale;
            sc_q2[t]  = kv2_dot_qrot_k2_scalar(Q_rot.data(), &K2[t * NB], NB) * scale;
            m_ref = std::fmax(m_ref, sc_ref[t]);
            m_q2  = std::fmax(m_q2,  sc_q2[t]);
        }

        std::vector<float> o_ref(D, 0.0f), o_rot(D, 0.0f), o_q2(D, 0.0f);
        float z_ref = 0.0f, z_q2 = 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            const float p_ref = std::exp(sc_ref[t] - m_ref);
            const float p_q2  = std::exp(sc_q2[t]  - m_q2);
            z_ref += p_ref;
            z_q2  += p_q2;
            for (uint32_t i = 0; i < D; ++i) o_ref[i] += p_ref * V[t * D + i];
            kv2_accum_pv_rot_scalar(p_q2, &V2[t * NB], NB, o_rot.data());
        }
        for (uint32_t nb = 0; nb < NB; ++nb) kv2_fwht32_f32_scalar(&o_rot[nb * 32], &o_q2[nb * 32]);
        for (uint32_t i = 0; i < D; ++i) {
            o_ref[i] /= z_ref;
            o_q2[i]  /= z_q2;
        }

        double dot_o = 0.0, n_ref = 0.0, n_q2 = 0.0;
        for (uint32_t i = 0; i < D; ++i) {
            dot_o += (double) o_ref[i] * o_q2[i];
            n_ref += (double) o_ref[i] * o_ref[i];
            n_q2  += (double) o_q2[i]  * o_q2[i];
        }
        uint32_t argmax_ref = 0, argmax_q2 = 0;
        for (uint32_t t = 0; t < T; ++t) {
            if (sc_ref[t] == m_ref) argmax_ref = t;
            if (sc_q2[t]  == m_q2)  argmax_q2  = t;
        }
        const double cos_sim = dot_o / (std::sqrt(n_ref) * std::sqrt(n_q2));
        // Theoretical Gaussian 2-bit Lloyd-Max cosine bound for a single vector is sqrt(1 - 0.1175) = 0.9394.
        const bool ok = (argmax_ref == 73) && (argmax_q2 == 73) && (cos_sim > 0.935);
        if (!ok) ++fails;
        printf("Suite 3 (Rotated FA D=128 T=256 needle retrieval): ok=%d argmax_ref=%u argmax_q2=%u cos_sim=%.6f\n",
               (int) ok, argmax_ref, argmax_q2, cos_sim);
    }

    // Suite 4: 32K context KV cache footprint for 26B Inkling-2-Mini / 48L 8 KV heads D=128
    {
        const double fp16_mb = (double) 48 * 2 * 8 * 32768 * 128 * 2.0 / (1024.0 * 1024.0);
        const double q8_mb   = (double) 48 * 2 * 8 * 32768 * (128 / 32) * 34.0 / (1024.0 * 1024.0);
        const double kv2_mb  = (double) 48 * 2 * 8 * 32768 * (128 / 32) * (double) sizeof(kv2_fwht32_block) / (1024.0 * 1024.0);
        const bool ok = (kv2_mb < 1024.0) && (fp16_mb / kv2_mb > 6.39);
        if (!ok) ++fails;
        printf("Suite 4 (32K 48L/8H/D128 KV footprint): ok=%d fp16=%.1fMB q8_0=%.1fMB kv2=%.1fMB cut_vs_fp16=%.2fx cut_vs_q8=%.2fx\n",
               (int) ok, fp16_mb, q8_mb, kv2_mb, fp16_mb / kv2_mb, q8_mb / kv2_mb);
    }

    // Suite 5: NaN/Inf/zero-block reliability guards + 4-token batched dot4/accum4 exactness
    {
        float zeros[32] = {0.0f};
        float poison[32];
        for (int i = 0; i < 32; ++i) poison[i] = (i % 4 == 0) ? std::numeric_limits<float>::quiet_NaN()
                                               : ((i % 4 == 1) ? std::numeric_limits<float>::infinity() : rand_normal(rng));
        kv2_fwht32_block b_zero, b_poison, b_bad_d;
        kv2_quantize_block_f32_scalar(zeros, &b_zero);
        kv2_quantize_block_f32_scalar(poison, &b_poison);
        b_bad_d.d_f16 = 0x7E00u; // fp16 NaN
        for (int i = 0; i < 8; ++i) b_bad_d.qs[i] = 0xAAu;

        float rec_zero[32], rec_poison[32], rec_bad[32];
        kv2_dequantize_block_f32_scalar(&b_zero, rec_zero);
        kv2_dequantize_block_f32_scalar(&b_poison, rec_poison);
        kv2_dequantize_block_f32_scalar(&b_bad_d, rec_bad);

        bool safe_ok = (b_zero.d_f16 == 0u);
        for (int i = 0; i < 32; ++i) {
            if (rec_zero[i] != 0.0f || rec_bad[i] != 0.0f || !std::isfinite(rec_poison[i])) {
                safe_ok = false;
            }
        }

        // 4-token batched dot4 and accum4 vs 4x single-token exactness (D=128 -> NB=4)
        constexpr uint32_t NB = 4;
        float q_rot[NB * 32];
        kv2_fwht32_block ks[4][NB], vs[4][NB];
        for (uint32_t i = 0; i < NB * 32; ++i) q_rot[i] = rand_normal(rng);
        for (int t = 0; t < 4; ++t) {
            for (uint32_t nb = 0; nb < NB; ++nb) {
                float tmp[32];
                for (int i = 0; i < 32; ++i) tmp[i] = rand_normal(rng);
                kv2_quantize_block_f32_scalar(tmp, &ks[t][nb]);
                for (int i = 0; i < 32; ++i) tmp[i] = rand_normal(rng);
                kv2_quantize_block_f32_scalar(tmp, &vs[t][nb]);
            }
        }
        float dots4[4] = {0};
        kv2_dot4_qrot_k2_scalar(q_rot, ks[0], ks[1], ks[2], ks[3], NB, dots4);
        double max_dot_err = 0.0;
        for (int t = 0; t < 4; ++t) {
            const float ref = kv2_dot_qrot_k2_scalar(q_rot, ks[t], NB);
            max_dot_err = std::fmax(max_dot_err, std::fabs((double) dots4[t] - (double) ref));
        }

        const float w[4] = { 0.42f, 0.31f, 0.18f, 0.09f };
        float acc_ref[NB * 32] = {0}, acc_4[NB * 32] = {0};
        for (int t = 0; t < 4; ++t) kv2_accum_pv_rot_scalar(w[t], vs[t], NB, acc_ref);
        kv2_accum4_pv_rot_scalar(w, vs[0], vs[1], vs[2], vs[3], NB, acc_4);
        double max_pv_err = 0.0;
        for (uint32_t i = 0; i < NB * 32; ++i) {
            max_pv_err = std::fmax(max_pv_err, std::fabs((double) acc_4[i] - (double) acc_ref[i]));
        }

        const bool ok = safe_ok && (max_dot_err == 0.0) && (max_pv_err == 0.0);
        if (!ok) ++fails;
        printf("Suite 5 (NaN/zero guard + 4-tok batched dot4/accum4): ok=%d safe=%d dot_err=%.2e pv_err=%.2e\n",
               (int) ok, (int) safe_ok, max_dot_err, max_pv_err);
    }

    // Suite 6: End-to-end online-softmax rotated FA decode (unmasked, softcap=50.0, masked tail, all-masked/NaN guards)
    {
        constexpr uint32_t D  = 128;
        constexpr uint32_t NB = D / 32;
        constexpr uint32_t T  = 131; // non-multiple of 4 (exercises 4-token main loop + 3-token tail)
        std::vector<float> Q(D), K(T * D), V(T * D), mask(T, 0.0f);
        std::vector<kv2_fwht32_block> K2(T * NB), V2(T * NB);

        for (uint32_t i = 0; i < D; ++i) Q[i] = rand_normal(rng) * 0.45f;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t i = 0; i < D; ++i) {
                K[t * D + i] = rand_normal(rng) * 0.5f;
                V[t * D + i] = rand_normal(rng) * 0.5f;
            }
            if (t == 67) {
                for (uint32_t i = 0; i < D; ++i) K[t * D + i] = Q[i] * 3.0f;
            }
            if (t >= 115) mask[t] = -std::numeric_limits<float>::infinity(); // causal/window mask
            for (uint32_t nb = 0; nb < NB; ++nb) {
                kv2_quantize_block_f32_scalar(&K[t * D + nb * 32], &K2[t * NB + nb]);
                kv2_quantize_block_f32_scalar(&V[t * D + nb * 32], &V2[t * NB + nb]);
            }
        }

        const float scale = 1.0f / std::sqrt((float) D);
        std::vector<float> out_online(D, 0.0f), out_two_pass(D, 0.0f);
        const int rc = kv2_fa_decode_seq_f32_scalar(
                Q.data(), K2.data(), V2.data(), NB, T, scale, 50.0f, mask.data(), out_online.data());

        // Independent two-pass reference on exact same K2/V2 + softcap + mask
        std::vector<float> Q_rot(D);
        for (uint32_t nb = 0; nb < NB; ++nb) kv2_fwht32_f32_scalar(&Q[nb * 32], &Q_rot[nb * 32]);
        std::vector<float> scores(T, -1e30f);
        float smax = -1e30f;
        for (uint32_t t = 0; t < T; ++t) {
            if (!std::isfinite(mask[t]) || mask[t] <= -1e9f) continue;
            float s = kv2_dot_qrot_k2_scalar(Q_rot.data(), &K2[t * NB], NB) * scale;
            s = 50.0f * std::tanh(s / 50.0f) + mask[t];
            scores[t] = s;
            if (s > smax) smax = s;
        }
        std::vector<float> acc_rot(D, 0.0f);
        float z = 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            if (!std::isfinite(mask[t]) || mask[t] <= -1e9f) continue;
            const float p = std::exp(scores[t] - smax);
            z += p;
            kv2_accum_pv_rot_scalar(p, &V2[t * NB], NB, acc_rot.data());
        }
        for (uint32_t i = 0; i < D; ++i) acc_rot[i] /= z;
        for (uint32_t nb = 0; nb < NB; ++nb) kv2_fwht32_f32_scalar(&acc_rot[nb * 32], &out_two_pass[nb * 32]);

        double max_diff = 0.0;
        for (uint32_t i = 0; i < D; ++i) {
            max_diff = std::fmax(max_diff, std::fabs((double) out_online[i] - (double) out_two_pass[i]));
        }

        // Edge cases: all-masked -> clean zero output; NaN in Q -> finite output; invalid args -> fail-closed 0
        std::vector<float> all_mask(T, -std::numeric_limits<float>::infinity());
        std::vector<float> out_zero(D, 1.0f), out_nan(D, 1.0f);
        const int rc_z = kv2_fa_decode_seq_f32_scalar(Q.data(), K2.data(), V2.data(), NB, T, scale, 0.0f, all_mask.data(), out_zero.data());
        std::vector<float> Q_nan = Q;
        Q_nan[3] = std::numeric_limits<float>::quiet_NaN();
        Q_nan[17] = std::numeric_limits<float>::infinity();
        const int rc_n = kv2_fa_decode_seq_f32_scalar(Q_nan.data(), K2.data(), V2.data(), NB, T, scale, 50.0f, nullptr, out_nan.data());
        const int rc_bad = kv2_fa_decode_seq_f32_scalar(Q.data(), K2.data(), V2.data(), NB, T, scale, -1.0f, nullptr, out_zero.data());

        bool edge_ok = (rc == 1 && rc_z == 1 && rc_n == 1 && rc_bad == 0);
        for (uint32_t i = 0; i < D; ++i) {
            if (out_zero[i] != 0.0f || !std::isfinite(out_nan[i])) edge_ok = false;
        }
        const bool ok = edge_ok && (max_diff < 1e-5);
        if (!ok) ++fails;
        printf("Suite 6 (Online-softmax rotated FA T=131 softcap+mask+NaN): ok=%d max_diff=%.2e edge_ok=%d\n",
               (int) ok, max_diff, (int) edge_ok);
    }

    // Suite 7: Unbiased 1-bit Fast-QJL residual 2-bit KV (4.0 bpw, 16 B/blk) accuracy, FA decode & NaN/edge guards
    {
        static_assert(sizeof(kv2_qjl32_block) == 16u, "kv2_qjl32_block must be 16 bytes");
        constexpr uint32_t D  = 128;
        constexpr uint32_t NB = D / 32;
        constexpr uint32_t T  = 128;

        // 1. Measure inner-product RMSE and bias vs pure 2-bit KV across 128 heavy-tailed keys
        std::vector<float> Q(D), K(T * D), V(T * D), mask(T, 0.0f);
        std::vector<kv2_fwht32_block> K2(T * NB), V2(T * NB);
        std::vector<kv2_qjl32_block>  KQ(T * NB);

        for (uint32_t i = 0; i < D; ++i) Q[i] = rand_normal(rng) * 0.5f;
        Q[5] = 4.5f; Q[71] = -3.8f; // heavy outlier query channels

        double mse_2b = 0.0, mse_qjl = 0.0;
        double sum_err_2b = 0.0, sum_err_qjl = 0.0;
        std::vector<float> Q_rot(D), Q_qjl(D);
        for (uint32_t nb = 0; nb < NB; ++nb) {
            kv2_fwht32_f32_scalar(&Q[nb * 32], &Q_rot[nb * 32]);
            kv2_qjl_project_rot_f32_scalar(&Q_rot[nb * 32], &Q_qjl[nb * 32]);
        }

        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t i = 0; i < D; ++i) {
                K[t * D + i] = rand_normal(rng) * 0.5f + ((i == 5 || i == 71) ? Q[i] * 0.6f : 0.0f);
                V[t * D + i] = rand_normal(rng) * 0.5f;
            }
            if (t >= 110) mask[t] = -std::numeric_limits<float>::infinity();
            for (uint32_t nb = 0; nb < NB; ++nb) {
                kv2_quantize_block_f32_scalar(&K[t * D + nb * 32], &K2[t * NB + nb]);
                kv2_qjl_quantize_block_f32_scalar(&K[t * D + nb * 32], &KQ[t * NB + nb]);
                kv2_quantize_block_f32_scalar(&V[t * D + nb * 32], &V2[t * NB + nb]);
            }
            double exact_dot = 0.0;
            for (uint32_t i = 0; i < D; ++i) exact_dot += (double) Q[i] * (double) K[t * D + i];
            const double d2b  = (double) kv2_dot_qrot_k2_scalar(Q_rot.data(), &K2[t * NB], NB);
            const double dqjl = (double) kv2_qjl_dot_qrot_k_scalar(Q_rot.data(), Q_qjl.data(), &KQ[t * NB], NB);
            const double e2b  = d2b - exact_dot;
            const double eqjl = dqjl - exact_dot;
            mse_2b      += e2b * e2b;
            mse_qjl     += eqjl * eqjl;
            sum_err_2b  += e2b;
            sum_err_qjl += eqjl;
        }
        const double rmse_2b  = std::sqrt(mse_2b / T);
        const double rmse_qjl = std::sqrt(mse_qjl / T);
        const double bias_2b  = std::fabs(sum_err_2b / T);
        const double bias_qjl = std::fabs(sum_err_qjl / T);

        // 2. Online-softmax FA decode with QJL keys + softcap + mask + NaN/zero/all-masked safety
        const float scale = 1.0f / std::sqrt((float) D);
        std::vector<float> out_qjl(D, 0.0f), out_ref(D, 0.0f);
        const int rc = kv2_qjl_fa_decode_seq_f32_scalar(
                Q.data(), KQ.data(), V2.data(), NB, T, scale, 50.0f, mask.data(), out_qjl.data());

        std::vector<float> scores(T, -1e30f);
        float smax = -1e30f;
        for (uint32_t t = 0; t < T; ++t) {
            if (!std::isfinite(mask[t]) || mask[t] <= -1e9f) continue;
            float s = kv2_qjl_dot_qrot_k_scalar(Q_rot.data(), Q_qjl.data(), &KQ[t * NB], NB) * scale;
            s = 50.0f * std::tanh(s / 50.0f) + mask[t];
            scores[t] = s;
            if (s > smax) smax = s;
        }
        std::vector<float> acc_rot(D, 0.0f);
        float z = 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            if (!std::isfinite(mask[t]) || mask[t] <= -1e9f) continue;
            const float p = std::exp(scores[t] - smax);
            z += p;
            kv2_accum_pv_rot_scalar(p, &V2[t * NB], NB, acc_rot.data());
        }
        for (uint32_t i = 0; i < D; ++i) acc_rot[i] /= z;
        for (uint32_t nb = 0; nb < NB; ++nb) kv2_fwht32_f32_scalar(&acc_rot[nb * 32], &out_ref[nb * 32]);

        double max_diff = 0.0;
        for (uint32_t i = 0; i < D; ++i) {
            max_diff = std::fmax(max_diff, std::fabs((double) out_qjl[i] - (double) out_ref[i]));
        }

        // Zero / NaN / all-masked / invalid guards
        float bad_k[32];
        for (uint32_t i = 0; i < 32u; ++i) bad_k[i] = (i & 1) ? std::numeric_limits<float>::quiet_NaN() : 0.0f;
        kv2_qjl32_block b_zero{};
        kv2_qjl_quantize_block_f32_scalar(bad_k, &b_zero);
        std::vector<float> all_mask(T, -std::numeric_limits<float>::infinity());
        std::vector<float> out_z(D, 1.0f);
        const int rc_z   = kv2_qjl_fa_decode_seq_f32_scalar(Q.data(), KQ.data(), V2.data(), NB, T, scale, 0.0f, all_mask.data(), out_z.data());
        const int rc_bad = kv2_qjl_fa_decode_seq_f32_scalar(Q.data(), KQ.data(), V2.data(), NB, T, scale, -1.0f, nullptr, out_z.data());
        bool edge_ok = (rc == 1 && rc_z == 1 && rc_bad == 0 && b_zero.base.d_f16 == 0u && b_zero.r_norm_f16 == 0u);
        for (uint32_t i = 0; i < D; ++i) if (out_z[i] != 0.0f) edge_ok = false;

        const bool ok = edge_ok && (rmse_qjl < rmse_2b) && (max_diff < 1e-5);
        if (!ok) ++fails;
        printf("Suite 7 (Fast-QJL 1-bit residual KV2 FA): ok=%d rmse_2b=%.3f rmse_qjl=%.3f bias_2b=%.3f bias_qjl=%.3f fa_diff=%.2e edge=%d\n",
               (int) ok, rmse_2b, rmse_qjl, bias_2b, bias_qjl, max_diff, (int) edge_ok);
    }

    // Suite 8: GQA-4 shared-KV 2-bit & Fast-QJL-2-bit FlashAttention decode parity + NaN/mask/invalid guards
    {
        constexpr uint32_t G  = 4;
        constexpr uint32_t D  = 128;
        constexpr uint32_t NB = D / 32;
        constexpr uint32_t T  = 97; // non-multiple-of-4 to cover both tiled + tail paths
        const float scale     = 1.0f / std::sqrt((float) D);

        std::vector<float> Q(G * D), K(T * D), V(T * D), mask(T, 0.0f);
        std::vector<kv2_fwht32_block> K2(T * NB), V2(T * NB);
        std::vector<kv2_qjl32_block>  KQ(T * NB);

        for (uint32_t i = 0; i < G * D; ++i) Q[i] = rand_normal(rng) * 0.6f;
        Q[13] = std::numeric_limits<float>::quiet_NaN();          // NaN lane sanitized to 0
        Q[D + 47] = std::numeric_limits<float>::infinity();       // Inf lane sanitized to 0
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t i = 0; i < D; ++i) {
                K[t * D + i] = rand_normal(rng) * 0.5f;
                V[t * D + i] = rand_normal(rng) * 0.5f;
            }
            if (t >= 85) mask[t] = -std::numeric_limits<float>::infinity();
            for (uint32_t nb = 0; nb < NB; ++nb) {
                kv2_quantize_block_f32_scalar(&K[t * D + nb * 32], &K2[t * NB + nb]);
                kv2_qjl_quantize_block_f32_scalar(&K[t * D + nb * 32], &KQ[t * NB + nb]);
                kv2_quantize_block_f32_scalar(&V[t * D + nb * 32], &V2[t * NB + nb]);
            }
        }

        std::vector<float> out_g2(G * D, 0.0f), ref_g2(G * D, 0.0f);
        std::vector<float> out_gq(G * D, 0.0f), ref_gq(G * D, 0.0f);
        const int rc2 = kv2_gqa4_fa_decode_seq_f32_scalar(Q.data(), G, K2.data(), V2.data(), NB, T, scale, 30.0f, mask.data(), out_g2.data());
        const int rcq = kv2_qjl_gqa4_fa_decode_seq_f32_scalar(Q.data(), G, KQ.data(), V2.data(), NB, T, scale, 30.0f, mask.data(), out_gq.data());
        for (uint32_t h = 0; h < G; ++h) {
            kv2_fa_decode_seq_f32_scalar(&Q[h * D], K2.data(), V2.data(), NB, T, scale, 30.0f, mask.data(), &ref_g2[h * D]);
            kv2_qjl_fa_decode_seq_f32_scalar(&Q[h * D], KQ.data(), V2.data(), NB, T, scale, 30.0f, mask.data(), &ref_gq[h * D]);
        }

        double diff_2b = 0.0, diff_qjl = 0.0;
        for (uint32_t i = 0; i < G * D; ++i) {
            diff_2b  = std::fmax(diff_2b,  std::fabs((double) out_g2[i] - (double) ref_g2[i]));
            diff_qjl = std::fmax(diff_qjl, std::fabs((double) out_gq[i] - (double) ref_gq[i]));
        }

        // All-masked + invalid n_q_heads / softcap / null guards
        std::vector<float> all_mask(T, -std::numeric_limits<float>::infinity());
        std::vector<float> out_z(G * D, 1.0f);
        const int rc_z2  = kv2_gqa4_fa_decode_seq_f32_scalar(Q.data(), G, K2.data(), V2.data(), NB, T, scale, 0.0f, all_mask.data(), out_z.data());
        const int rc_zq  = kv2_qjl_gqa4_fa_decode_seq_f32_scalar(Q.data(), G, KQ.data(), V2.data(), NB, T, scale, 0.0f, all_mask.data(), out_z.data());
        const int rc_b0  = kv2_gqa4_fa_decode_seq_f32_scalar(Q.data(), 0, K2.data(), V2.data(), NB, T, scale, 0.0f, nullptr, out_z.data());
        const int rc_b5  = kv2_qjl_gqa4_fa_decode_seq_f32_scalar(Q.data(), 5, KQ.data(), V2.data(), NB, T, scale, 0.0f, nullptr, out_z.data());
        const int rc_bn  = kv2_gqa4_fa_decode_seq_f32_scalar(Q.data(), G, K2.data(), V2.data(), NB, T, std::numeric_limits<float>::quiet_NaN(), 0.0f, nullptr, out_z.data());
        bool edge_ok = (rc2 == 1 && rcq == 1 && rc_z2 == 1 && rc_zq == 1 && rc_b0 == 0 && rc_b5 == 0 && rc_bn == 0);
        for (uint32_t i = 0; i < G * D; ++i) {
            if (out_z[i] != 0.0f || !std::isfinite(out_g2[i]) || !std::isfinite(out_gq[i])) edge_ok = false;
        }

        const bool ok = edge_ok && (diff_2b < 1e-5) && (diff_qjl < 1e-5);
        if (!ok) ++fails;
        printf("Suite 8 (GQA-4 shared-KV 2-bit & Fast-QJL FA): ok=%d diff_2b=%.2e diff_qjl=%.2e edge=%d\n",
               (int) ok, diff_2b, diff_qjl, (int) edge_ok);
    }

    printf("HVX_KV_2BIT_SUITES_PASSED=%d/8 FAILS=%d\n", 8 - fails, fails);
    return fails ? 1 : 0;
}
