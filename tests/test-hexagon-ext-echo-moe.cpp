#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "ggml/src/ggml-hexagon/htp-ext-echo-moe.h"

static uint32_t g_rng = 0x243f6a88u;
static float rand_norm_approx(void) {
    float s = 0.0f;
    for (int i = 0; i < 6; ++i) {
        g_rng = g_rng * 1664525u + 1013904223u;
        s += ((float) ((g_rng >> 8) & 0xFFFFu) / 32768.0f) - 1.0f;
    }
    return s * 0.70710678f;
}

static double cosine_sim(const float * a, const float * b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double) a[i] * (double) b[i];
        na  += (double) a[i] * (double) a[i];
        nb  += (double) b[i] * (double) b[i];
    }
    return (na > 1e-30 && nb > 1e-30) ? (dot / (sqrt(na) * sqrt(nb))) : 1.0;
}

// Suite 1: All 4 codec modes (RAW_FP16, Q8, Q4, Q2) + divergence fallback + CRC32 tamper detection.
static bool test_suite_1_codec_and_crc(void) {
    const uint16_t dim = 2304u;  // Inkling-2-Mini d_model
    htp_ext_echo_cfg_t cfg = htp_ext_echo_default_cfg();

    std::vector<float> h_ref(dim), h_corr(dim), h_div(dim), h_out(dim);
    for (uint16_t i = 0; i < dim; ++i) {
        h_ref[i]  = rand_norm_approx() * ((i % 64u == 0u) ? 4.5f : 1.0f);
        h_corr[i] = 0.94f * h_ref[i] + 0.22f * rand_norm_approx();
        h_div[i]  = rand_norm_approx() * 2.5f;  // uncorrelated
    }

    std::vector<uint8_t> pkt(htp_ext_echo_max_packet_bytes(dim));
    const htp_ext_echo_mode_t modes[4] = {
        HTP_EXT_ECHO_MODE_RAW_FP16,
        HTP_EXT_ECHO_MODE_Q8,
        HTP_EXT_ECHO_MODE_Q4,
        HTP_EXT_ECHO_MODE_Q2
    };
    const double min_cos[4] = { 0.99999, 0.99998, 0.9994, 0.9940 };
    double ratios[4] = { 0 };
    double coss[4]   = { 0 };

    for (int m = 0; m < 4; ++m) {
        const size_t n = htp_ext_echo_encode(&cfg, h_corr.data(), h_ref.data(), nullptr,
                                             dim, 0.2f, modes[m], 7u, 11u, 3u, pkt.data(), pkt.size());
        htp_ext_echo_hdr_t hdr;
        if (n == 0u || !htp_ext_echo_decode(pkt.data(), n, h_ref.data(), h_out.data(), dim, &hdr)) {
            std::printf("  [FAIL] Suite 1 decode mode=%d\n", m);
            return false;
        }
        coss[m]   = cosine_sim(h_corr.data(), h_out.data(), dim);
        ratios[m] = (double) (dim * sizeof(float)) / (double) n;
        if (coss[m] < min_cos[m]) {
            std::printf("  [FAIL] Suite 1 mode=%d cos=%.6f < %.6f\n", m, coss[m], min_cos[m]);
            return false;
        }
    }

    // Verify CRC32 detects single-bit payload corruption
    const size_t n_q4 = htp_ext_echo_encode(&cfg, h_corr.data(), h_ref.data(), nullptr,
                                            dim, 0.12f, HTP_EXT_ECHO_MODE_Q4, 0u, 0u, 0u, pkt.data(), pkt.size());
    pkt[sizeof(htp_ext_echo_hdr_t) + 7u] ^= 0x04u;
    if (htp_ext_echo_decode(pkt.data(), n_q4, h_ref.data(), h_out.data(), dim, nullptr)) {
        std::printf("  [FAIL] Suite 1 CRC32 missed bit flip\n");
        return false;
    }

    // Verify divergence fallback triggers RAW_FP16 on adversarial orthogonal signal when ratio=0.80
    htp_ext_echo_cfg_t strict_cfg = cfg;
    strict_cfg.divergence_ratio = 0.80f;
    const size_t n_fb = htp_ext_echo_encode(&strict_cfg, h_div.data(), h_ref.data(), nullptr,
                                            dim, 0.05f, HTP_EXT_ECHO_MODE_Q2, 1u, 2u, 3u, pkt.data(), pkt.size());
    htp_ext_echo_hdr_t hdr_fb;
    if (!htp_ext_echo_decode(pkt.data(), n_fb, h_ref.data(), h_out.data(), dim, &hdr_fb) ||
        hdr_fb.mode != HTP_EXT_ECHO_MODE_RAW_FP16) {
        std::printf("  [FAIL] Suite 1 divergence fallback did not trigger RAW_FP16 (mode=%u)\n", (unsigned) hdr_fb.mode);
        return false;
    }

    std::printf("  [Suite 1] F32 wire ratio: Q8=%.2fx(cos=%.6f) Q4=%.2fx(cos=%.6f) Q2=%.2fx(cos=%.5f) | CRC+fallback PASS\n",
                ratios[1], coss[1], ratios[2], coss[2], ratios[3], coss[3]);
    return true;
}

// Suite 2: Multi-layer MoE residual stream with error feedback (24 layers, Inkling-2-Mini d=2304).
static bool test_suite_2_multilayer_error_feedback(void) {
    const uint16_t dim      = 2304u;
    const uint32_t n_layers = 24u;
    htp_ext_echo_cfg_t cfg_ef   = htp_ext_echo_default_cfg();
    htp_ext_echo_cfg_t cfg_noef = htp_ext_echo_default_cfg();
    cfg_noef.enable_error_feedback = false;

    std::vector<float> h_true(dim), h_anchor(dim), h_ef(dim, 0.0f), h_dec_ef(dim), h_dec_noef(dim);
    std::vector<float> sum_true(dim, 0.0f), sum_ef(dim, 0.0f), sum_noef(dim, 0.0f);
    for (uint16_t i = 0; i < dim; ++i) {
        h_anchor[i] = rand_norm_approx();
        h_true[i]   = h_anchor[i];
    }

    std::vector<uint8_t> pkt(htp_ext_echo_max_packet_bytes(dim));
    for (uint32_t l = 0; l < n_layers; ++l) {
        for (uint16_t i = 0; i < dim; ++i) {
            h_true[i] = 0.96f * h_anchor[i] + 0.18f * rand_norm_approx();
        }
        const size_t n1 = htp_ext_echo_encode(&cfg_ef, h_true.data(), h_anchor.data(), h_ef.data(),
                                              dim, 0.10f, HTP_EXT_ECHO_MODE_Q4, 0u, 0u, (uint16_t) l, pkt.data(), pkt.size());
        htp_ext_echo_decode(pkt.data(), n1, h_anchor.data(), h_dec_ef.data(), dim, nullptr);

        const size_t n2 = htp_ext_echo_encode(&cfg_noef, h_true.data(), h_anchor.data(), nullptr,
                                              dim, 0.10f, HTP_EXT_ECHO_MODE_Q4, 0u, 0u, (uint16_t) l, pkt.data(), pkt.size());
        htp_ext_echo_decode(pkt.data(), n2, h_anchor.data(), h_dec_noef.data(), dim, nullptr);

        for (uint16_t i = 0; i < dim; ++i) {
            sum_true[i] += h_true[i];
            sum_ef[i]   += h_dec_ef[i];
            sum_noef[i] += h_dec_noef[i];
            h_anchor[i]  = h_true[i];
        }
    }

    const double cos_ef   = cosine_sim(sum_true.data(), sum_ef.data(), dim);
    const double cos_noef = cosine_sim(sum_true.data(), sum_noef.data(), dim);
    std::printf("  [Suite 2] 24-layer cumulative MoE stream: cos_ef=%.6f vs cos_noef=%.6f\n", cos_ef, cos_noef);
    return (cos_ef >= 0.9999 && cos_ef >= cos_noef - 1e-5);
}

// Suite 3: End-to-end 4-rank (SoC HTP0 + 3 eNPUs) Inkling-2-Mini 128-expert top-8 All-to-All loopback.
static bool test_suite_3_inkling_alltoall_loopback(void) {
    htp_ext_echo_fabric_t fab;
    std::memset(&fab, 0, sizeof(fab));
    fab.n_ranks       = 4u;
    fab.soc_rank      = 0u;
    fab.n_experts     = 128u;
    fab.top_k         = 8u;
    fab.d_model       = 2304u;
    fab.pcie_bw_gbps  = 12.0f;
    fab.pcie_rtt_us   = 6.0f;
    fab.soc_vmem_used = (uint64_t) (3.42 * 1024.0 * 1024.0 * 1024.0);  // 3.42 GiB hot bank on SoC
    for (uint32_t r = 0; r < fab.n_ranks; ++r) {
        fab.rank_healthy[r] = true;
    }
    // Hot 24 experts pinned on SoC rank 0; cold 104 experts sharded across 3 discrete eNPUs.
    for (uint32_t e = 0; e < fab.n_experts; ++e) {
        fab.expert_owner[e] = (e < 24u) ? 0u : (uint16_t) (1u + (e - 24u) % 3u);
    }

    htp_ext_echo_cfg_t cfg = htp_ext_echo_default_cfg();
    htp_ext_echo_stats_t st;
    std::memset(&st, 0, sizeof(st));
    st.soc_vmem_safe = true;

    const uint32_t n_tokens = 32u;
    const uint16_t dim      = (uint16_t) fab.d_model;
    const float    gates[8] = { 0.30f, 0.21f, 0.15f, 0.11f, 0.08f, 0.06f, 0.05f, 0.04f };
    std::vector<uint8_t> pkt(htp_ext_echo_max_packet_bytes(dim));
    std::vector<float>   h_ref(dim), h_in(dim), h_dec(dim), y_ref(dim), y_echo(dim), e_out(dim);

    double cos_sum = 0.0;
    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint16_t i = 0; i < dim; ++i) {
            h_ref[i] = rand_norm_approx();
            h_in[i]  = 0.93f * h_ref[i] + 0.24f * rand_norm_approx();
            y_ref[i] = 0.0f;
            y_echo[i] = 0.0f;
        }

        for (uint32_t k = 0; k < fab.top_k; ++k) {
            const uint16_t eid  = (uint16_t) ((t * 19u + k * 17u) % fab.n_experts);
            bool rerouted = false;
            const uint32_t rank = htp_ext_echo_resolve_rank(&fab, eid, &rerouted);
            const float    g    = gates[k];

            // Simulated expert linear-nonlinear response: scale + small deterministic channel mix
            const float s_exp = 0.85f + 0.01f * (float) (eid & 15u);
            if (rank == fab.soc_rank) {
                for (uint16_t i = 0; i < dim; ++i) {
                    const float ex = s_exp * h_in[i] + 0.08f * h_in[(i + 1u) % dim];
                    y_ref[i]  += g * ex;
                    y_echo[i] += g * ex;
                }
                continue;
            }

            // Remote eNPU dispatch + combine over PCIe/MHI with EchoMoE compression
            const size_t disp_bytes = htp_ext_echo_encode(&cfg, h_in.data(), h_ref.data(), nullptr,
                                                          dim, g, HTP_EXT_ECHO_MODE_AUTO, (uint16_t) t, eid, 0u,
                                                          pkt.data(), pkt.size());
            htp_ext_echo_hdr_t hdr_d;
            if (!htp_ext_echo_decode(pkt.data(), disp_bytes, h_ref.data(), h_dec.data(), dim, &hdr_d)) {
                st.cnt_crc_errors++;
                return false;
            }

            for (uint16_t i = 0; i < dim; ++i) {
                const float ex_ref = s_exp * h_in[i] + 0.08f * h_in[(i + 1u) % dim];
                const float ex_rem = s_exp * h_dec[i] + 0.08f * h_dec[(i + 1u) % dim];
                y_ref[i] += g * ex_ref;
                e_out[i]  = ex_rem;
            }

            // Combine transfer back to SoC relative to h_ref
            const size_t comb_bytes = htp_ext_echo_encode(&cfg, e_out.data(), h_ref.data(), nullptr,
                                                          dim, g, HTP_EXT_ECHO_MODE_AUTO, (uint16_t) t, eid, 0u,
                                                          pkt.data(), pkt.size());
            htp_ext_echo_hdr_t hdr_c;
            if (!htp_ext_echo_decode(pkt.data(), comb_bytes, h_ref.data(), h_dec.data(), dim, &hdr_c)) {
                st.cnt_crc_errors++;
                return false;
            }
            for (uint16_t i = 0; i < dim; ++i) {
                y_echo[i] += g * h_dec[i];
            }

            const uint64_t f32_b = 2ull * (uint64_t) dim * sizeof(float);
            const uint64_t f16_b = 2ull * (uint64_t) dim * sizeof(uint16_t);
            st.raw_fp32_bytes  += f32_b;
            st.raw_fp16_bytes  += f16_b;
            st.echo_wire_bytes += (uint64_t) (disp_bytes + comb_bytes);
            if (hdr_d.mode == HTP_EXT_ECHO_MODE_Q8) st.cnt_q8++;
            else if (hdr_d.mode == HTP_EXT_ECHO_MODE_Q4) st.cnt_q4++;
            else if (hdr_d.mode == HTP_EXT_ECHO_MODE_Q2) st.cnt_q2++;
            else st.cnt_raw_fp16++;

            st.baseline_fp16_pcie_us += (double) f16_b / ((double) fab.pcie_bw_gbps * 1e3);
            st.echo_pcie_us          += (double) (disp_bytes + comb_bytes) / ((double) fab.pcie_bw_gbps * 1e3);
            if (!htp_ext_echo_soc_vmem_ok(&fab, disp_bytes + comb_bytes)) {
                st.soc_vmem_safe = false;
            }
        }
        cos_sum += cosine_sim(y_ref.data(), y_echo.data(), dim);
    }

    const double avg_cos     = cos_sum / (double) n_tokens;
    const double cut_vs_f32  = (double) st.raw_fp32_bytes / (double) st.echo_wire_bytes;
    const double cut_vs_f16  = (double) st.raw_fp16_bytes / (double) st.echo_wire_bytes;
    const double pcie_cut    = 100.0 * (1.0 - st.echo_pcie_us / st.baseline_fp16_pcie_us);

    std::printf("  [Suite 3] Inkling-2-Mini 4-rank All-to-All: wire=%.2fx vs F32 / %.2fx vs F16 (-%.1f%% PCIe) | avg_cos=%.6f | q8/q4/q2=%u/%u/%u | vmem_safe=%d\n",
                cut_vs_f32, cut_vs_f16, pcie_cut, avg_cos,
                (unsigned) st.cnt_q8, (unsigned) st.cnt_q4, (unsigned) st.cnt_q2, (int) st.soc_vmem_safe);
    return (avg_cos >= 0.9994 && cut_vs_f32 >= 5.5 && cut_vs_f16 >= 2.75 && st.soc_vmem_safe && st.cnt_crc_errors == 0u);
}

// Suite 4: PCIe AER rank fault isolation & SoC 3.60 GiB vmem guardrail enforcement.
static bool test_suite_4_aer_failover_and_vmem_guard(void) {
    htp_ext_echo_fabric_t fab;
    std::memset(&fab, 0, sizeof(fab));
    fab.n_ranks       = 4u;
    fab.soc_rank      = 0u;
    fab.n_experts     = 128u;
    fab.soc_vmem_used = HTP_EXT_ECHO_SOC_VMEM_CAP - 4096u;
    for (uint32_t r = 0; r < fab.n_ranks; ++r) fab.rank_healthy[r] = true;
    for (uint32_t e = 0; e < 128u; ++e) fab.expert_owner[e] = (e < 24u) ? 0u : (uint16_t) (1u + (e - 24u) % 3u);

    // Fault eNPU rank 2 (AER fatal link error)
    fab.rank_healthy[2] = false;
    uint32_t rerouted_cnt = 0u;
    for (uint32_t e = 24u; e < 128u; ++e) {
        bool rr = false;
        const uint32_t dst = htp_ext_echo_resolve_rank(&fab, (uint16_t) e, &rr);
        if (dst == 2u) {
            std::printf("  [FAIL] Suite 4 routed to faulted rank 2\n");
            return false;
        }
        if (rr) {
            rerouted_cnt++;
            if (dst == fab.soc_rank) {
                std::printf("  [FAIL] Suite 4 spilled onto SoC when peer eNPUs 1/3 were healthy\n");
                return false;
            }
        }
    }

    // Check 3.60 GiB SoC CDSP vmem ceiling rejection vs acceptance
    const bool small_ok = htp_ext_echo_soc_vmem_ok(&fab, 2048u);
    const bool over_ok  = htp_ext_echo_soc_vmem_ok(&fab, 8192u);

    // Fault all discrete eNPUs -> graceful fallback to SoC rank 0
    fab.rank_healthy[1] = false;
    fab.rank_healthy[3] = false;
    bool all_rr = false;
    const uint32_t fb_rank = htp_ext_echo_resolve_rank(&fab, 50u, &all_rr);

    std::printf("  [Suite 4] AER failover: rerouted=%u to healthy eNPU peers | all-eNPU fallback=%u | vmem_guard=%d/%d\n",
                (unsigned) rerouted_cnt, (unsigned) fb_rank, (int) small_ok, (int) !over_ok);
    return (rerouted_cnt > 30u && fb_rank == 0u && all_rr && small_ok && !over_ok);
}

int main(void) {
    std::printf("=== Ext-NPU Phase 19 EchoMoE Differential All-to-All Verification ===\n");
    const bool s1 = test_suite_1_codec_and_crc();
    const bool s2 = test_suite_2_multilayer_error_feedback();
    const bool s3 = test_suite_3_inkling_alltoall_loopback();
    const bool s4 = test_suite_4_aer_failover_and_vmem_guard();
    if (s1 && s2 && s3 && s4) {
        std::printf("ALL 4 PHASE-19 ECHO-MOE SUITES PASSED\n");
        return 0;
    }
    std::printf("FAIL: s1=%d s2=%d s3=%d s4=%d\n", (int) s1, (int) s2, (int) s3, (int) s4);
    return 1;
}
