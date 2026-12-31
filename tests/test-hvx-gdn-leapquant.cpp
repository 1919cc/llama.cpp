#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "ggml/src/ggml-hexagon/htp/hvx-gdn-leapquant.h"

static uint32_t g_rng = 0x9e3779b9u;
static float rand_sym(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return ((float) (int32_t) (g_rng & 0xffffu) / 32768.0f) - 1.0f;
}

static double cosine_sim(const float * a, const float * b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double) a[i] * (double) b[i];
        na  += (double) a[i] * (double) a[i];
        nb  += (double) b[i] * (double) b[i];
    }
    if (na < 1e-30 || nb < 1e-30) {
        return 1.0;
    }
    return dot / (sqrt(na) * sqrt(nb));
}

static double rel_rmse(const float * ref, const float * test, size_t n) {
    double err = 0.0, norm = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double) ref[i] - (double) test[i];
        err  += d * d;
        norm += (double) ref[i] * (double) ref[i];
    }
    return (norm > 1e-30) ? sqrt(err / norm) : sqrt(err);
}

// Naive per-tensor symmetric INT8 baseline (no smoothing, no compensators, every step).
static void naive_int8_roundtrip(float * state_f32) {
    float amax = 0.0f;
    for (size_t i = 0; i < HTP_GDN_LQ_SK * HTP_GDN_LQ_SV; ++i) {
        float a = fabsf(state_f32[i]);
        if (a > amax) amax = a;
    }
    const float d = amax / 127.0f;
    const float inv = (d > 1e-30f) ? (1.0f / d) : 0.0f;
    for (size_t i = 0; i < HTP_GDN_LQ_SK * HTP_GDN_LQ_SV; ++i) {
        int8_t q = htp_gdn_lq_round_clamp_s8(state_f32[i] * inv);
        state_f32[i] = (float) q * d;
    }
}

static bool test_suite_1_footprint_and_outliers(void) {
    const size_t fp32_bytes = HTP_GDN_LQ_SK * HTP_GDN_LQ_SV * sizeof(float);
    const size_t lq_bytes   = htp_gdn_lq_payload_bytes();
    const double ratio      = (double) fp32_bytes / (double) lq_bytes;
    if (ratio < 3.70) {
        std::printf("  [FAIL] Suite 1 compression ratio=%.2fx < 3.70x\n", ratio);
        return false;
    }

    std::vector<float> state(HTP_GDN_LQ_SK * HTP_GDN_LQ_SV, 0.0f);
    for (uint32_t r = 0; r < HTP_GDN_LQ_SK; ++r) {
        const float ch_scale = (r % 17u == 0u) ? 8.0f : 0.35f;
        for (uint32_t c = 0; c < HTP_GDN_LQ_SV; ++c) {
            state[(size_t) r * HTP_GDN_LQ_SV + c] = rand_sym() * ch_scale;
        }
    }
    // Inject 16 extreme single-entry state spikes (typical GDN key-channel outliers)
    for (uint32_t i = 0; i < 16u; ++i) {
        state[(size_t) (i * 7u) * HTP_GDN_LQ_SV + (i * 11u) % HTP_GDN_LQ_SV] = (i & 1u ? -42.0f : 48.0f);
    }

    std::vector<float> naive = state;
    naive_int8_roundtrip(naive.data());
    const double rmse_naive = rel_rmse(state.data(), naive.data(), state.size());

    htp_gdn_lq_state_t lq_st;
    std::memset(&lq_st, 0, sizeof(lq_st));
    htp_gdn_lq_quant_state_scalar(state.data(), &lq_st, HTP_GDN_LQ_MAX_COMP);
    std::vector<float> recon(state.size(), 0.0f);
    htp_gdn_lq_dequant_state_scalar(&lq_st, recon.data());
    const double rmse_lq = rel_rmse(state.data(), recon.data(), state.size());
    const double cos_lq  = cosine_sim(state.data(), recon.data(), state.size());
    const double rmse_cut = rmse_naive / (rmse_lq > 1e-12 ? rmse_lq : 1e-12);

    std::printf("  [Suite 1] footprint=%zu vs %zu B (%.2fx) | naive_rmse=%.5f lq_rmse=%.5f (%.1fx cut) cos=%.6f n_comp=%u\n",
                lq_bytes, fp32_bytes, ratio, rmse_naive, rmse_lq, rmse_cut, cos_lq, (unsigned) lq_st.n_comp);
    return (rmse_cut >= 15.0 && cos_lq >= 0.9999 && lq_st.n_comp <= HTP_GDN_LQ_MAX_COMP);
}

static bool test_suite_2_matvec_and_ftz_safety(void) {
    std::vector<float> state(HTP_GDN_LQ_SK * HTP_GDN_LQ_SV, 0.0f);
    for (size_t i = 0; i < state.size(); ++i) {
        state[i] = rand_sym() * 0.5f;
    }
    // Inject extreme tiny subnormal/underflow entries (must be FTZ-zeroed) and spikes
    state[0] = 1e-39f;
    state[1] = -1e-20f;
    state[3 * HTP_GDN_LQ_SV + 7] = 35.0f;
    state[99 * HTP_GDN_LQ_SV + 120] = -29.0f;

    htp_gdn_lq_state_t lq_st;
    std::memset(&lq_st, 0, sizeof(lq_st));
    htp_gdn_lq_quant_state_scalar(state.data(), &lq_st, HTP_GDN_LQ_MAX_COMP);

    if (htp_gdn_lq_ftz_f32(1e-39f) != 0.0f || htp_gdn_lq_ftz_f32(-1e-20f) != 0.0f || htp_gdn_lq_ftz_f32(1e-10f) == 0.0f) {
        std::printf("  [FAIL] Suite 2 FTZ guard failed\n");
        return false;
    }

    float k[HTP_GDN_LQ_SK], q[HTP_GDN_LQ_SK];
    for (uint32_t r = 0; r < HTP_GDN_LQ_SK; ++r) {
        k[r] = rand_sym() * 0.2f;
        q[r] = rand_sym() * 0.2f;
    }

    float mem_lq[HTP_GDN_LQ_SV], out_lq[HTP_GDN_LQ_SV];
    float mem_ref[HTP_GDN_LQ_SV], out_ref[HTP_GDN_LQ_SV];
    htp_gdn_lq_matvec_pair_scalar(&lq_st, k, q, mem_lq, out_lq);

    std::vector<float> deq(state.size(), 0.0f);
    htp_gdn_lq_dequant_state_scalar(&lq_st, deq.data());
    std::memset(mem_ref, 0, sizeof(mem_ref));
    std::memset(out_ref, 0, sizeof(out_ref));
    for (uint32_t r = 0; r < HTP_GDN_LQ_SK; ++r) {
        for (uint32_t c = 0; c < HTP_GDN_LQ_SV; ++c) {
            mem_ref[c] += deq[(size_t) r * HTP_GDN_LQ_SV + c] * k[r];
            out_ref[c] += deq[(size_t) r * HTP_GDN_LQ_SV + c] * q[r];
        }
    }

    double max_diff = 0.0;
    for (uint32_t c = 0; c < HTP_GDN_LQ_SV; ++c) {
        double d1 = fabs((double) mem_lq[c] - (double) mem_ref[c]);
        double d2 = fabs((double) out_lq[c] - (double) out_ref[c]);
        if (d1 > max_diff) max_diff = d1;
        if (d2 > max_diff) max_diff = d2;
    }
    std::printf("  [Suite 2] fused matvec vs dequant max_diff=%.3e (FTZ guard PASS)\n", max_diff);
    return (max_diff < 1e-4);
}

static bool test_suite_3_per_window_leaping_vs_naive(void) {
    // Run 128 autoregressive GDN steps comparing FP32 ref vs Naive per-step INT8 vs LeapQuant W=32.
    std::vector<float> ref_state(HTP_GDN_LQ_SK * HTP_GDN_LQ_SV, 0.0f);
    std::vector<float> naive_state(HTP_GDN_LQ_SK * HTP_GDN_LQ_SV, 0.0f);

    htp_gdn_lq_window_t win;
    htp_gdn_lq_state_t  ckpt;
    std::memset(&ckpt, 0, sizeof(ckpt));
    htp_gdn_lq_window_init(&win, nullptr, 32u);

    double sum_cos_lq = 0.0, sum_cos_naive = 0.0;
    double sum_rmse_lq = 0.0, sum_rmse_naive = 0.0;
    const uint32_t n_steps = 128u;

    for (uint32_t step = 0; step < n_steps; ++step) {
        float q[HTP_GDN_LQ_SK], k[HTP_GDN_LQ_SK], v[HTP_GDN_LQ_SV];
        double k_sq = 0.0, q_sq = 0.0;
        for (uint32_t i = 0; i < HTP_GDN_LQ_SK; ++i) {
            float kv = rand_sym() * ((i == 5u || i == 71u) ? 6.0f : 1.0f);
            float qv = rand_sym();
            k[i] = kv;
            q[i] = qv;
            k_sq += (double) kv * (double) kv;
            q_sq += (double) qv * (double) qv;
        }
        const float inv_kn = 1.0f / (float) sqrt(k_sq + 1e-6);
        const float inv_qn = 1.0f / (float) sqrt(q_sq + 1e-6);
        for (uint32_t i = 0; i < HTP_GDN_LQ_SK; ++i) {
            k[i] *= inv_kn;
            q[i] *= inv_qn;
            v[i]  = rand_sym() * ((i == 13u) ? 14.0f : 1.0f);
        }
        const float gate_g = 0.96f;
        const float beta   = 0.35f;

        float out_ref[HTP_GDN_LQ_SV], out_naive[HTP_GDN_LQ_SV], out_lq[HTP_GDN_LQ_SV];
        htp_gdn_lq_step_f32_scalar(ref_state.data(), q, k, v, gate_g, beta, out_ref);

        htp_gdn_lq_step_f32_scalar(naive_state.data(), q, k, v, gate_g, beta, out_naive);
        naive_int8_roundtrip(naive_state.data());

        htp_gdn_lq_window_step(&win, &ckpt, q, k, v, gate_g, beta, HTP_GDN_LQ_MAX_COMP, out_lq);

        sum_cos_lq    += cosine_sim(out_ref, out_lq, HTP_GDN_LQ_SV);
        sum_cos_naive += cosine_sim(out_ref, out_naive, HTP_GDN_LQ_SV);
        sum_rmse_lq    += rel_rmse(out_ref, out_lq, HTP_GDN_LQ_SV);
        sum_rmse_naive += rel_rmse(out_ref, out_naive, HTP_GDN_LQ_SV);
    }

    const double avg_cos_lq    = sum_cos_lq / (double) n_steps;
    const double avg_cos_naive = sum_cos_naive / (double) n_steps;
    const double avg_rmse_lq   = sum_rmse_lq / (double) n_steps;
    const double avg_rmse_nv   = sum_rmse_naive / (double) n_steps;
    const double state_cos     = cosine_sim(ref_state.data(), win.state_f32, ref_state.size());
    const double err_cut       = avg_rmse_nv / (avg_rmse_lq > 1e-12 ? avg_rmse_lq : 1e-12);

    std::printf("  [Suite 3] 128-step recurrence (leaps=%u): naive cos=%.5f rmse=%.5f | LeapQuant cos=%.6f rmse=%.5f (%.1fx cut) state_cos=%.6f\n",
                (unsigned) win.n_leaps, avg_cos_naive, avg_rmse_nv, avg_cos_lq, avg_rmse_lq, err_cut, state_cos);
    return (win.n_leaps == 4u && avg_cos_lq >= 0.9995 && state_cos >= 0.999 && err_cut >= 10.0);
}

static bool test_suite_4_prefix_checkpoint_resume(void) {
    // Verify prefix checkpoint save/restore across 64 prefix tokens + 32 continuation tokens.
    std::vector<float> ref_state(HTP_GDN_LQ_SK * HTP_GDN_LQ_SV, 0.0f);
    htp_gdn_lq_window_t win_a;
    htp_gdn_lq_state_t  ckpt;
    std::memset(&ckpt, 0, sizeof(ckpt));
    htp_gdn_lq_window_init(&win_a, nullptr, 32u);

    auto run_tok = [&](uint32_t idx, float * q, float * k, float * v) {
        uint32_t s = 0x12345678u + idx * 7919u;
        double kn = 0.0, qn = 0.0;
        for (uint32_t i = 0; i < HTP_GDN_LQ_SK; ++i) {
            s = s * 1664525u + 1013904223u;
            k[i] = ((float) ((int32_t) (s >> 16) - 32768)) / 32768.0f;
            s = s * 1664525u + 1013904223u;
            q[i] = ((float) ((int32_t) (s >> 16) - 32768)) / 32768.0f;
            s = s * 1664525u + 1013904223u;
            v[i] = ((float) ((int32_t) (s >> 16) - 32768)) / 32768.0f;
            kn += (double) k[i] * k[i];
            qn += (double) q[i] * q[i];
        }
        for (uint32_t i = 0; i < HTP_GDN_LQ_SK; ++i) {
            k[i] /= (float) sqrt(kn + 1e-6);
            q[i] /= (float) sqrt(qn + 1e-6);
        }
    };

    float q[HTP_GDN_LQ_SK], k[HTP_GDN_LQ_SK], v[HTP_GDN_LQ_SV];
    float out_ref[HTP_GDN_LQ_SV], out_a[HTP_GDN_LQ_SV], out_b[HTP_GDN_LQ_SV];

    for (uint32_t t = 0; t < 64u; ++t) {
        run_tok(t, q, k, v);
        htp_gdn_lq_step_f32_scalar(ref_state.data(), q, k, v, 0.95f, 0.4f, out_ref);
        htp_gdn_lq_window_step(&win_a, &ckpt, q, k, v, 0.95f, 0.4f, HTP_GDN_LQ_MAX_COMP, out_a);
    }

    // Resume a fresh worker directly from the 17.15 KiB compressed checkpoint
    htp_gdn_lq_window_t win_b;
    htp_gdn_lq_window_init(&win_b, &ckpt, 32u);
    double min_cos_vs_ref = 1.0;
    double max_resume_diff = 0.0;
    for (uint32_t t = 64u; t < 96u; ++t) {
        run_tok(t, q, k, v);
        htp_gdn_lq_step_f32_scalar(ref_state.data(), q, k, v, 0.95f, 0.4f, out_ref);
        htp_gdn_lq_window_step(&win_a, &ckpt, q, k, v, 0.95f, 0.4f, HTP_GDN_LQ_MAX_COMP, out_a);
        htp_gdn_lq_state_t ckpt_b;
        htp_gdn_lq_window_step(&win_b, &ckpt_b, q, k, v, 0.95f, 0.4f, HTP_GDN_LQ_MAX_COMP, out_b);

        double c = cosine_sim(out_ref, out_b, HTP_GDN_LQ_SV);
        if (c < min_cos_vs_ref) min_cos_vs_ref = c;
        for (uint32_t i = 0; i < HTP_GDN_LQ_SV; ++i) {
            double d = fabs((double) out_a[i] - (double) out_b[i]);
            if (d > max_resume_diff) max_resume_diff = d;
        }
    }

    std::printf("  [Suite 4] prefix checkpoint resume: exact_resume_diff=%.3e min_cos_vs_f32=%.6f\n",
                max_resume_diff, min_cos_vs_ref);
    return (max_resume_diff == 0.0 && min_cos_vs_ref >= 0.9995);
}

static bool test_suite_5_deltas_state_drift() {
    const uint32_t n = HTP_GDN_LQ_SK * HTP_GDN_LQ_SV;
    std::vector<float> s_base(n), s_scaled(n), s_bg(n), s_needle(n);
    for (uint32_t i = 0; i < n; ++i) {
        s_base[i]   = 0.5f * rand_sym();
        s_scaled[i] = 1.25f * s_base[i];
        s_bg[i]     = 0.99f * s_base[i];
        s_needle[i] = s_base[i] + ((i % 7u == 0u) ? 0.8f : 0.0f);
    }

    const float d_zero   = htp_gdn_deltas_drift_f32(s_base.data(), s_base.data(), n);
    const float d_scale  = htp_gdn_deltas_drift_f32(s_base.data(), s_scaled.data(), n);
    const float d_bg     = htp_gdn_deltas_drift_f32(s_base.data(), s_bg.data(), n);
    const float d_needle = htp_gdn_deltas_drift_f32(s_base.data(), s_needle.data(), n);

    // Non-multiple-of-32 tail verification
    const float d_tail = htp_gdn_deltas_drift_f32(s_base.data(), s_scaled.data(), 1003u);

    std::printf("  [Suite 5] DeltaS Frobenius drift: zero=%.3e scale25=%.6f bg=%.6f needle=%.6f tail=%.6f\n",
                d_zero, d_scale, d_bg, d_needle, d_tail);
    return (d_zero == 0.0f &&
            fabs(d_scale - 0.25) < 1e-4 &&
            fabs(d_tail - 0.25) < 1e-4 &&
            d_needle > d_bg * 3.0f);
}

static bool test_suite_6_gdn2_decoupled_gates_and_ftz(void) {
    // 1. Exact equivalence to GDN-1 when b_erase[r] == beta and w_write[c] == beta
    std::vector<float> s1(HTP_GDN_LQ_SK * HTP_GDN_LQ_SV, 0.0f);
    std::vector<float> s2(HTP_GDN_LQ_SK * HTP_GDN_LQ_SV, 0.0f);
    float q[HTP_GDN_LQ_SK], k[HTP_GDN_LQ_SK], v[HTP_GDN_LQ_SV];
    float b_eq[HTP_GDN_LQ_SK], w_eq[HTP_GDN_LQ_SV];
    float out1[HTP_GDN_LQ_SV], out2[HTP_GDN_LQ_SV];

    const float alpha = 0.94f;
    const float beta  = 0.37f;
    for (uint32_t i = 0; i < HTP_GDN_LQ_SK; ++i) {
        b_eq[i] = beta;
        w_eq[i] = beta;
    }

    double max_eq_diff = 0.0;
    for (uint32_t step = 0; step < 32u; ++step) {
        double kn = 0.0, qn = 0.0;
        for (uint32_t i = 0; i < HTP_GDN_LQ_SK; ++i) {
            k[i] = rand_sym();
            q[i] = rand_sym();
            v[i] = rand_sym() * 2.0f;
            kn += (double) k[i] * k[i];
            qn += (double) q[i] * q[i];
        }
        for (uint32_t i = 0; i < HTP_GDN_LQ_SK; ++i) {
            k[i] /= (float) sqrt(kn + 1e-6);
            q[i] /= (float) sqrt(qn + 1e-6);
        }
        htp_gdn_lq_step_f32_scalar(s1.data(), q, k, v, alpha, beta, out1);
        htp_gdn2_step_f32(s2.data(), q, k, v, alpha, b_eq, w_eq, out2);
        for (uint32_t c = 0; c < HTP_GDN_LQ_SV; ++c) {
            double d = fabs((double) out1[c] - (double) out2[c]);
            if (d > max_eq_diff) max_eq_diff = d;
        }
    }

    // 2. Decoupled channel-wise erase=0 / write=0 isolation + LeapQuant W=32 + FTZ/NaN guard
    htp_gdn_lq_window_t win;
    htp_gdn_lq_state_t  ckpt;
    std::memset(&ckpt, 0, sizeof(ckpt));
    htp_gdn_lq_window_init(&win, nullptr, 32u);
    std::vector<float> ref_dec(HTP_GDN_LQ_SK * HTP_GDN_LQ_SV, 0.0f);

    float b_dec[HTP_GDN_LQ_SK], w_dec[HTP_GDN_LQ_SV];
    for (uint32_t i = 0; i < HTP_GDN_LQ_SK; ++i) {
        b_dec[i] = (i < 16u) ? 0.0f : (0.15f + 0.5f * ((float) (i & 7u) / 7.0f));
        w_dec[i] = (i >= 112u) ? 0.0f : (0.20f + 0.6f * ((float) (i & 3u) / 3.0f));
    }

    double sum_cos = 0.0;
    for (uint32_t step = 0; step < 64u; ++step) {
        double kn = 0.0, qn = 0.0;
        for (uint32_t i = 0; i < HTP_GDN_LQ_SK; ++i) {
            k[i] = rand_sym();
            q[i] = rand_sym();
            v[i] = rand_sym();
            kn += (double) k[i] * k[i];
            qn += (double) q[i] * q[i];
        }
        for (uint32_t i = 0; i < HTP_GDN_LQ_SK; ++i) {
            k[i] /= (float) sqrt(kn + 1e-6);
            q[i] /= (float) sqrt(qn + 1e-6);
        }
        htp_gdn2_step_f32(ref_dec.data(), q, k, v, 0.95f, b_dec, w_dec, out1);
        htp_gdn2_window_step(&win, &ckpt, q, k, v, 0.95f, b_dec, w_dec, HTP_GDN_LQ_MAX_COMP, out2);
        sum_cos += cosine_sim(out1, out2, HTP_GDN_LQ_SV);
    }

    // Columns c >= 112 had w_write[c] == 0 from zero init -> must stay exactly 0
    bool write_zero_ok = true;
    for (uint32_t r = 0; r < HTP_GDN_LQ_SK && write_zero_ok; ++r) {
        for (uint32_t c = 112u; c < HTP_GDN_LQ_SV; ++c) {
            if (ref_dec[(size_t) r * HTP_GDN_LQ_SV + c] != 0.0f) {
                write_zero_ok = false;
                break;
            }
        }
    }

    // FTZ / NaN / subnormal sanitization check
    std::vector<float> s_nan(HTP_GDN_LQ_SK * HTP_GDN_LQ_SV, 1e-38f);
    k[0] = NAN;
    b_dec[0] = INFINITY;
    w_dec[0] = -INFINITY;
    v[0] = 1e-39f;
    htp_gdn2_step_f32(s_nan.data(), q, k, v, 0.95f, b_dec, w_dec, out1);
    bool finite_ok = true;
    for (uint32_t c = 0; c < HTP_GDN_LQ_SV; ++c) {
        if (!std::isfinite(out1[c])) finite_ok = false;
    }
    for (size_t i = 0; i < s_nan.size(); ++i) {
        if (!std::isfinite(s_nan[i])) {
            finite_ok = false;
            break;
        }
    }

    const double avg_cos = sum_cos / 64.0;
    std::printf("  [Suite 6] GDN-2 decoupled gates: gdn1_eq_diff=%.3e lq_cos=%.6f leaps=%u write_zero=%d finite_ftz=%d\n",
                max_eq_diff, avg_cos, (unsigned) win.n_leaps, (int) write_zero_ok, (int) finite_ok);
    return (max_eq_diff < 1e-5 && avg_cos >= 0.9995 && win.n_leaps == 2u && write_zero_ok && finite_ok);
}

static bool test_suite_7_nan_inf_and_overflow_sanitization(void) {
    // 1. Extreme values / NaN / Inf in round_clamp_s8 and ftz_f32 must never trigger UB or non-finite output
    if (htp_gdn_lq_round_clamp_s8(NAN) != 0 ||
        htp_gdn_lq_round_clamp_s8(INFINITY) != 0 ||
        htp_gdn_lq_round_clamp_s8(-INFINITY) != 0 ||
        htp_gdn_lq_round_clamp_s8(1e30f) != 127 ||
        htp_gdn_lq_round_clamp_s8(-1e30f) != -127 ||
        htp_gdn_lq_ftz_f32(NAN) != 0.0f ||
        htp_gdn_lq_ftz_f32(INFINITY) != 0.0f ||
        htp_gdn_lq_ftz_f32(-INFINITY) != 0.0f) {
        return false;
    }

    // 2. Quantize & dequantize state poisoned with NaN/Inf/subnormals -> 100% finite output
    const uint32_t n = HTP_GDN_LQ_SK * HTP_GDN_LQ_SV;
    std::vector<float> s_bad(n, 0.25f);
    std::vector<float> s_out(n, 0.0f);
    s_bad[0]    = NAN;
    s_bad[37]   = INFINITY;
    s_bad[1024] = -INFINITY;
    s_bad[2048] = 1e-39f;

    htp_gdn_lq_state_t st;
    std::memset(&st, 0, sizeof(st));
    htp_gdn_lq_quant_state_scalar(s_bad.data(), &st, HTP_GDN_LQ_MAX_COMP);
    htp_gdn_lq_dequant_state_scalar(&st, s_out.data());
    for (uint32_t i = 0; i < n; ++i) {
        if (!std::isfinite(s_out[i])) {
            return false;
        }
    }

    // 3. DeltaS Frobenius drift with NaN/Inf inputs stays finite and bounded
    std::vector<float> s_after = s_bad;
    s_after[512] = 1.0f;
    const float drift = htp_gdn_deltas_drift_f32(s_bad.data(), s_after.data(), n);
    if (!std::isfinite(drift) || drift <= 0.0f) {
        return false;
    }

    std::printf("  [Suite 7] NaN/Inf/1e30 clamp, FTZ, quant/dequant & DeltaS sanitization OK (drift=%.5f)\n", drift);
    return true;
}

static bool test_suite_8_dispatch_null_and_oob_guards(void) {
    // 1. Null-pointer and zero-length fail-closed guards must never crash under ASan/UBSan
    htp_gdn_lq_compute_col_scale(nullptr, nullptr);
    htp_gdn_lq_quant_state(nullptr, nullptr, HTP_GDN_LQ_MAX_COMP);
    htp_gdn_lq_dequant_state(nullptr, nullptr);
    htp_gdn_lq_matvec_pair(nullptr, nullptr, nullptr, nullptr, nullptr);
    htp_gdn_lq_step_f32_scalar(nullptr, nullptr, nullptr, nullptr, 0.9f, 0.2f, nullptr);
    htp_gdn_lq_window_init(nullptr, nullptr, 0u);
    htp_gdn_lq_window_step(nullptr, nullptr, nullptr, nullptr, nullptr, 0.9f, 0.2f, 8u, nullptr);
    htp_gdn2_step_f32(nullptr, nullptr, nullptr, nullptr, 0.9f, nullptr, nullptr, nullptr);
    htp_gdn2_window_step(nullptr, nullptr, nullptr, nullptr, nullptr, 0.9f, nullptr, nullptr, 8u, nullptr);
    if (htp_gdn_deltas_drift_f32(nullptr, nullptr, 128u) != 0.0f) {
        return false;
    }

    // 2. Unified dispatch quant/dequant/matvec exact parity with scalar + corrupted n_comp clamp
    alignas(128) float state[HTP_GDN_LQ_SK * HTP_GDN_LQ_SV];
    alignas(128) float recon_a[HTP_GDN_LQ_SK * HTP_GDN_LQ_SV];
    alignas(128) float recon_b[HTP_GDN_LQ_SK * HTP_GDN_LQ_SV];
    for (uint32_t r = 0; r < HTP_GDN_LQ_SK; ++r) {
        for (uint32_t c = 0; c < HTP_GDN_LQ_SV; ++c) {
            state[(size_t) r * HTP_GDN_LQ_SV + c] = rand_sym() * ((r % 13u == 0u) ? 5.0f : 0.4f);
        }
    }
    state[5u * HTP_GDN_LQ_SV + 9u]   = 41.0f;
    state[72u * HTP_GDN_LQ_SV + 44u] = -33.0f;

    htp_gdn_lq_state_t st_disp, st_ref;
    std::memset(&st_disp, 0, sizeof(st_disp));
    std::memset(&st_ref, 0, sizeof(st_ref));
    htp_gdn_lq_quant_state(state, &st_disp, HTP_GDN_LQ_MAX_COMP);
    htp_gdn_lq_quant_state_scalar(state, &st_ref, HTP_GDN_LQ_MAX_COMP);
    htp_gdn_lq_dequant_state(&st_disp, recon_a);
    htp_gdn_lq_dequant_state_scalar(&st_ref, recon_b);
    const double cos_d = cosine_sim(recon_a, recon_b, HTP_GDN_LQ_SK * HTP_GDN_LQ_SV);

    // Corrupted n_comp > HTP_GDN_LQ_MAX_COMP must clamp safely without OOB read
    st_disp.n_comp = 9999u;
    htp_gdn_lq_dequant_state(&st_disp, recon_a);
    alignas(128) float k[HTP_GDN_LQ_SK], q[HTP_GDN_LQ_SK], mem_a[HTP_GDN_LQ_SV], out_a[HTP_GDN_LQ_SV];
    for (uint32_t i = 0; i < HTP_GDN_LQ_SK; ++i) {
        k[i] = 0.05f;
        q[i] = -0.05f;
    }
    htp_gdn_lq_matvec_pair(&st_disp, k, q, mem_a, out_a);
    bool finite_ok = true;
    for (uint32_t i = 0; i < HTP_GDN_LQ_SV; ++i) {
        if (!std::isfinite(mem_a[i]) || !std::isfinite(out_a[i])) {
            finite_ok = false;
        }
    }

    // Zero window_len fallback in window_step
    htp_gdn_lq_window_t win;
    std::memset(&win, 0, sizeof(win));
    htp_gdn_lq_state_t ckpt;
    std::memset(&ckpt, 0, sizeof(ckpt));
    htp_gdn_lq_window_step(&win, &ckpt, q, k, mem_a, 0.95f, 0.25f, 8u, out_a);
    const bool win_ok = (win.window_len == HTP_GDN_LQ_DEFAULT_WIN && win.step_in_window == 1u);

    std::printf("  [Suite 8] dispatch parity cos=%.6f + null/n_comp-OOB/zero-window guards OK\n", cos_d);
    return (cos_d >= 0.999999 && finite_ok && win_ok);
}

int main(void) {
    std::printf("=== HVX-GDN-LeapQuant Unit & Recurrence Verification ===\n");
    const bool s1 = test_suite_1_footprint_and_outliers();
    const bool s2 = test_suite_2_matvec_and_ftz_safety();
    const bool s3 = test_suite_3_per_window_leaping_vs_naive();
    const bool s4 = test_suite_4_prefix_checkpoint_resume();
    const bool s5 = test_suite_5_deltas_state_drift();
    const bool s6 = test_suite_6_gdn2_decoupled_gates_and_ftz();
    const bool s7 = test_suite_7_nan_inf_and_overflow_sanitization();
    const bool s8 = test_suite_8_dispatch_null_and_oob_guards();
    if (s1 && s2 && s3 && s4 && s5 && s6 && s7 && s8) {
        std::printf("ALL 8 HVX-GDN-LEAPQUANT SUITES PASSED\n");
        return 0;
    }
    std::printf("FAIL: s1=%d s2=%d s3=%d s4=%d s5=%d s6=%d s7=%d s8=%d\n",
                (int) s1, (int) s2, (int) s3, (int) s4, (int) s5, (int) s6, (int) s7, (int) s8);
    return 1;
}
