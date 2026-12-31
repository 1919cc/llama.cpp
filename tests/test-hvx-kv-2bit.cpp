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

    printf("HVX_KV_2BIT_SUITES_PASSED=%d/5 FAILS=%d\n", 5 - fails, fails);
    return fails ? 1 : 0;
}
