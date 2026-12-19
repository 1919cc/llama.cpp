// Standalone host & NDK verification suite for hvx-kv-2bit.h (TurboQuant FWHT32 + 2-bit Lloyd-Max KV).
#include "htp/hvx-kv-2bit.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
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

    printf("HVX_KV_2BIT_SUITES_PASSED=%d/4 FAILS=%d\n", 4 - fails, fails);
    return fails ? 1 : 0;
}
