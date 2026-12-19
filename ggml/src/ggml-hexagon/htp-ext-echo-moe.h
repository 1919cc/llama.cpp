#ifndef HTP_EXT_ECHO_MOE_H
#define HTP_EXT_ECHO_MOE_H

// External-NPU Phase 19: EchoMoE (arXiv:2611.22215) Differential Residual
// Activation Compression for Heterogeneous SoC + Discrete PCIe/MHI MoE All-to-All.
//
// Transmits router-gate-weighted (g_i) adaptive Q8/Q4/Q2 residual deltas relative
// to a synchronized per-token residual anchor h_ref:
//   delta = (h + beta_ef * ef) - alpha_g * h_ref
// with closed-form optimal group-32 projection alpha_g, automatic divergence
// fallback to raw FP16, CRC32 framing, <= 3.60 GiB SoC CDSP vmem guardrail,
// and PCIe AER rank-failover isolation.

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HTP_EXT_ECHO_GROUP_SIZE    32u
#define HTP_EXT_ECHO_MAGIC         0x4543484Fu  // 'ECHO'
#define HTP_EXT_ECHO_MAX_RANKS     8u
#define HTP_EXT_ECHO_MAX_TOPK      16u
#define HTP_EXT_ECHO_SOC_VMEM_CAP  ((uint64_t) 3865470566ull)  // 3.60 GiB safe cap (< 3.8 GB CDSP limit)

typedef enum {
    HTP_EXT_ECHO_MODE_RAW_FP16 = 0,
    HTP_EXT_ECHO_MODE_Q8       = 1,
    HTP_EXT_ECHO_MODE_Q4       = 2,
    HTP_EXT_ECHO_MODE_Q2       = 3,
    HTP_EXT_ECHO_MODE_AUTO     = 4
} htp_ext_echo_mode_t;

typedef struct {
    uint32_t magic;
    uint16_t dim;
    uint16_t n_groups;
    uint8_t  mode;        // resolved mode: RAW_FP16, Q8, Q4, Q2
    uint8_t  flags;       // bit 0: anchor_used
    uint16_t token_id;
    uint16_t expert_id;
    uint16_t layer_id;
    uint32_t payload_bytes;
    uint32_t crc32;
} htp_ext_echo_hdr_t;

typedef struct {
    float thr_q8;             // router gate >= thr_q8 -> Q8 (default 0.22)
    float thr_q4;             // router gate >= thr_q4 -> Q4, else Q2 (default 0.08)
    float divergence_ratio;   // fallback to raw FP16 if ||delta||^2 > ratio * ||h||^2
    float ef_beta;            // error-feedback damping in [0, 1]
    bool  enable_anchor;
    bool  enable_error_feedback;
} htp_ext_echo_cfg_t;

typedef struct {
    uint32_t n_ranks;
    uint32_t soc_rank;        // rank 0 = on-SoC HTP0 (<= 3.60 GiB cap)
    uint32_t n_experts;
    uint32_t top_k;
    uint32_t d_model;
    float    pcie_bw_gbps;    // per-direction PCIe/MHI effective BW (e.g. 12.0 GB/s)
    float    pcie_rtt_us;     // MHI doorbell + RTT overhead (e.g. 6.0 us)
    uint64_t soc_vmem_used;
    bool     rank_healthy[HTP_EXT_ECHO_MAX_RANKS];
    uint16_t expert_owner[256];
} htp_ext_echo_fabric_t;

typedef struct {
    uint64_t raw_fp32_bytes;
    uint64_t raw_fp16_bytes;
    uint64_t echo_wire_bytes;
    uint32_t cnt_raw_fp16;
    uint32_t cnt_q8;
    uint32_t cnt_q4;
    uint32_t cnt_q2;
    uint32_t cnt_aer_reroutes;
    uint32_t cnt_crc_errors;
    double   baseline_fp16_pcie_us;
    double   echo_pcie_us;
    bool     soc_vmem_safe;
} htp_ext_echo_stats_t;

static inline uint32_t htp_ext_echo_crc32(const uint8_t * data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint32_t) data[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = (uint32_t) -(int32_t) (crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

// IEEE-754 F32 <-> F16 helpers (portable, zero-dependency, finite-clamped).
static inline uint16_t htp_ext_echo_f32_to_f16(float f) {
    if (f > 65504.0f) {
        f = 65504.0f;
    } else if (f < -65504.0f) {
        f = -65504.0f;
    }
    uint32_t x = 0;
    memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t        exp  = (int32_t) ((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t       mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) {
            return (uint16_t) sign;
        }
        mant = (mant | 0x00800000u) >> (uint32_t) (1 - exp);
        return (uint16_t) (sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        return (uint16_t) (sign | 0x7BFFu);
    }
    uint32_t h = ((uint32_t) exp << 10) + ((mant + 0x00001000u) >> 13);
    if (h >= 0x7C00u) {
        h = 0x7BFFu;
    }
    return (uint16_t) (sign | h);
}

static inline float htp_ext_echo_f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t) h & 0x8000u) << 16;
    uint32_t       exp  = ((uint32_t) h >> 10) & 0x1Fu;
    uint32_t       mant = (uint32_t) h & 0x03FFu;
    uint32_t       out  = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            exp = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &out, sizeof(f));
    return f;
}

static inline htp_ext_echo_cfg_t htp_ext_echo_default_cfg(void) {
    htp_ext_echo_cfg_t cfg;
    cfg.thr_q8                = 0.22f;
    cfg.thr_q4                = 0.08f;
    cfg.divergence_ratio      = 1.15f;
    cfg.ef_beta               = 0.50f;
    cfg.enable_anchor         = true;
    cfg.enable_error_feedback = true;
    return cfg;
}

static inline htp_ext_echo_mode_t htp_ext_echo_select_mode(
        const htp_ext_echo_cfg_t * cfg,
        float                      router_gate,
        htp_ext_echo_mode_t        requested_mode) {
    if (requested_mode != HTP_EXT_ECHO_MODE_AUTO) {
        return requested_mode;
    }
    if (router_gate >= cfg->thr_q8) {
        return HTP_EXT_ECHO_MODE_Q8;
    }
    if (router_gate >= cfg->thr_q4) {
        return HTP_EXT_ECHO_MODE_Q4;
    }
    return HTP_EXT_ECHO_MODE_Q2;
}

static inline size_t htp_ext_echo_group_payload_bytes(htp_ext_echo_mode_t mode) {
    // Per group of 32: alpha_f16 (2 B) + scale_f16 (2 B) + quantized codes
    switch (mode) {
        case HTP_EXT_ECHO_MODE_RAW_FP16: return HTP_EXT_ECHO_GROUP_SIZE * 2u;       // 64 B
        case HTP_EXT_ECHO_MODE_Q8:       return 4u + HTP_EXT_ECHO_GROUP_SIZE;      // 36 B (3.56x vs F32)
        case HTP_EXT_ECHO_MODE_Q4:       return 4u + HTP_EXT_ECHO_GROUP_SIZE / 2u; // 20 B (6.40x vs F32)
        case HTP_EXT_ECHO_MODE_Q2:       return 4u + HTP_EXT_ECHO_GROUP_SIZE / 4u; // 12 B (10.67x vs F32)
        default:                         return HTP_EXT_ECHO_GROUP_SIZE * 2u;
    }
}

static inline size_t htp_ext_echo_max_packet_bytes(uint16_t dim) {
    const size_t ng = ((size_t) dim + HTP_EXT_ECHO_GROUP_SIZE - 1u) / HTP_EXT_ECHO_GROUP_SIZE;
    return sizeof(htp_ext_echo_hdr_t) + ng * HTP_EXT_ECHO_GROUP_SIZE * 2u;
}

static inline int32_t htp_ext_echo_round_clamp(float x, int32_t lo, int32_t hi) {
    float   r = (x >= 0.0f) ? (x + 0.5f) : (x - 0.5f);
    int32_t v = (int32_t) r;
    if (v < lo) v = lo;
    if (v > hi) v = hi;
    return v;
}

// Symmetric 2-bit Lloyd-Max centroids for unit-variance Gaussian residuals: +/-0.4528, +/-1.5104.
// Code mapping: 0 -> -1.5104, 1 -> -0.4528, 2 -> +0.4528, 3 -> +1.5104 (threshold at 0.0 and +/-0.9816).
static inline uint8_t htp_ext_echo_q2_encode(float v_norm) {
    if (v_norm < -0.9816f) return 0u;
    if (v_norm <  0.0000f) return 1u;
    if (v_norm <  0.9816f) return 2u;
    return 3u;
}

static inline float htp_ext_echo_q2_decode(uint8_t code) {
    static const float lut[4] = { -1.5104f, -0.4528f, 0.4528f, 1.5104f };
    return lut[code & 3u];
}

// Encode one token activation vector relative to synchronized anchor h_ref.
// If ef_io != NULL and cfg->enable_error_feedback is true, applies error feedback
// and writes updated quantization residual back to ef_io.
static inline size_t htp_ext_echo_encode(
        const htp_ext_echo_cfg_t * cfg,
        const float *              h,
        const float *              h_ref,
        float *                    ef_io,
        uint16_t                   dim,
        float                      router_gate,
        htp_ext_echo_mode_t        requested_mode,
        uint16_t                   token_id,
        uint16_t                   expert_id,
        uint16_t                   layer_id,
        uint8_t *                  out_buf,
        size_t                     out_cap) {
    if (!cfg || !h || !out_buf || dim == 0u || (dim % HTP_EXT_ECHO_GROUP_SIZE) != 0u) {
        return 0u;
    }
    const uint16_t n_groups = (uint16_t) (dim / HTP_EXT_ECHO_GROUP_SIZE);
    htp_ext_echo_mode_t mode = htp_ext_echo_select_mode(cfg, router_gate, requested_mode);
    const bool use_anchor = cfg->enable_anchor && (h_ref != NULL);

    // Pre-check anchor correlation; fall back to raw FP16 if residual energy exceeds divergence_ratio.
    if (use_anchor && mode != HTP_EXT_ECHO_MODE_RAW_FP16) {
        double e_h = 0.0, e_res = 0.0;
        for (uint16_t g = 0; g < n_groups; ++g) {
            const float * hg = h + (size_t) g * HTP_EXT_ECHO_GROUP_SIZE;
            const float * rg = h_ref + (size_t) g * HTP_EXT_ECHO_GROUP_SIZE;
            double dot = 0.0, nr = 0.0;
            for (uint32_t i = 0; i < HTP_EXT_ECHO_GROUP_SIZE; ++i) {
                double hi = (double) hg[i];
                if (ef_io && cfg->enable_error_feedback) {
                    hi += (double) cfg->ef_beta * (double) ef_io[(size_t) g * HTP_EXT_ECHO_GROUP_SIZE + i];
                }
                dot += hi * (double) rg[i];
                nr  += (double) rg[i] * (double) rg[i];
                e_h += hi * hi;
            }
            double alpha = (nr > 1e-12) ? (dot / nr) : 0.0;
            if (alpha > 4.0) alpha = 4.0;
            if (alpha < -4.0) alpha = -4.0;
            for (uint32_t i = 0; i < HTP_EXT_ECHO_GROUP_SIZE; ++i) {
                double hi = (double) hg[i];
                if (ef_io && cfg->enable_error_feedback) {
                    hi += (double) cfg->ef_beta * (double) ef_io[(size_t) g * HTP_EXT_ECHO_GROUP_SIZE + i];
                }
                double d = hi - alpha * (double) rg[i];
                e_res += d * d;
            }
        }
        if (e_h > 1e-12 && e_res > (double) cfg->divergence_ratio * e_h) {
            mode = HTP_EXT_ECHO_MODE_RAW_FP16;
        }
    }

    const size_t gbytes  = htp_ext_echo_group_payload_bytes(mode);
    const size_t pbytes  = (size_t) n_groups * gbytes;
    const size_t tbytes  = sizeof(htp_ext_echo_hdr_t) + pbytes;
    if (out_cap < tbytes) {
        return 0u;
    }

    uint8_t * payload = out_buf + sizeof(htp_ext_echo_hdr_t);

    if (mode == HTP_EXT_ECHO_MODE_RAW_FP16) {
        uint16_t * dst16 = (uint16_t *) payload;
        for (uint16_t i = 0; i < dim; ++i) {
            float hi = h[i];
            if (ef_io && cfg->enable_error_feedback) {
                hi += cfg->ef_beta * ef_io[i];
            }
            uint16_t h16 = htp_ext_echo_f32_to_f16(hi);
            dst16[i] = h16;
            if (ef_io && cfg->enable_error_feedback) {
                ef_io[i] = hi - htp_ext_echo_f16_to_f32(h16);
            }
        }
    } else {
        for (uint16_t g = 0; g < n_groups; ++g) {
            const size_t base = (size_t) g * HTP_EXT_ECHO_GROUP_SIZE;
            float h_eff[HTP_EXT_ECHO_GROUP_SIZE];
            float delta[HTP_EXT_ECHO_GROUP_SIZE];

            double dot = 0.0, nr = 0.0;
            for (uint32_t i = 0; i < HTP_EXT_ECHO_GROUP_SIZE; ++i) {
                float hi = h[base + i];
                if (ef_io && cfg->enable_error_feedback) {
                    hi += cfg->ef_beta * ef_io[base + i];
                }
                h_eff[i] = hi;
                if (use_anchor) {
                    const double ri = (double) h_ref[base + i];
                    dot += (double) hi * ri;
                    nr  += ri * ri;
                }
            }

            float alpha = 0.0f;
            if (use_anchor && nr > 1e-12) {
                double a = dot / nr;
                if (a > 4.0) a = 4.0;
                if (a < -4.0) a = -4.0;
                alpha = (float) a;
            }
            const uint16_t alpha_h16 = htp_ext_echo_f32_to_f16(alpha);
            const float    alpha_q   = htp_ext_echo_f16_to_f32(alpha_h16);

            float amax = 0.0f;
            double sq_sum = 0.0;
            for (uint32_t i = 0; i < HTP_EXT_ECHO_GROUP_SIZE; ++i) {
                const float r = use_anchor ? h_ref[base + i] : 0.0f;
                const float d = h_eff[i] - alpha_q * r;
                delta[i] = d;
                const float ad = fabsf(d);
                if (ad > amax) amax = ad;
                sq_sum += (double) d * (double) d;
            }

            uint8_t * gp = payload + (size_t) g * gbytes;
            memcpy(gp + 0, &alpha_h16, sizeof(uint16_t));

            if (mode == HTP_EXT_ECHO_MODE_Q8) {
                const float    sc_raw = amax / 127.0f;
                const uint16_t sc_h16 = htp_ext_echo_f32_to_f16(sc_raw);
                const float    sc_q   = htp_ext_echo_f16_to_f32(sc_h16);
                const float    inv_sc = (sc_q > 1e-30f) ? (1.0f / sc_q) : 0.0f;
                memcpy(gp + 2, &sc_h16, sizeof(uint16_t));
                int8_t * qs = (int8_t *) (gp + 4);
                for (uint32_t i = 0; i < HTP_EXT_ECHO_GROUP_SIZE; ++i) {
                    const int8_t q = (int8_t) htp_ext_echo_round_clamp(delta[i] * inv_sc, -127, 127);
                    qs[i] = q;
                    if (ef_io && cfg->enable_error_feedback) {
                        const float r = use_anchor ? h_ref[base + i] : 0.0f;
                        ef_io[base + i] = h_eff[i] - (alpha_q * r + (float) q * sc_q);
                    }
                }
            } else if (mode == HTP_EXT_ECHO_MODE_Q4) {
                // Symmetric 4-bit [-7, +7] stored as unsigned nibble q + 8 in [1..15]
                const float    sc_raw = amax / 7.0f;
                const uint16_t sc_h16 = htp_ext_echo_f32_to_f16(sc_raw);
                const float    sc_q   = htp_ext_echo_f16_to_f32(sc_h16);
                const float    inv_sc = (sc_q > 1e-30f) ? (1.0f / sc_q) : 0.0f;
                memcpy(gp + 2, &sc_h16, sizeof(uint16_t));
                uint8_t * qs = gp + 4;
                for (uint32_t i = 0; i < HTP_EXT_ECHO_GROUP_SIZE; i += 2u) {
                    const int32_t q0 = htp_ext_echo_round_clamp(delta[i + 0u] * inv_sc, -7, 7);
                    const int32_t q1 = htp_ext_echo_round_clamp(delta[i + 1u] * inv_sc, -7, 7);
                    qs[i >> 1] = (uint8_t) (((uint32_t) (q0 + 8) & 0x0Fu) | (((uint32_t) (q1 + 8) & 0x0Fu) << 4));
                    if (ef_io && cfg->enable_error_feedback) {
                        const float r0 = use_anchor ? h_ref[base + i + 0u] : 0.0f;
                        const float r1 = use_anchor ? h_ref[base + i + 1u] : 0.0f;
                        ef_io[base + i + 0u] = h_eff[i + 0u] - (alpha_q * r0 + (float) q0 * sc_q);
                        ef_io[base + i + 1u] = h_eff[i + 1u] - (alpha_q * r1 + (float) q1 * sc_q);
                    }
                }
            } else {
                // Q2 Lloyd-Max scaled by group RMS sigma
                const float    sigma  = (float) sqrt(sq_sum / (double) HTP_EXT_ECHO_GROUP_SIZE);
                const uint16_t sc_h16 = htp_ext_echo_f32_to_f16(sigma);
                const float    sc_q   = htp_ext_echo_f16_to_f32(sc_h16);
                const float    inv_sc = (sc_q > 1e-30f) ? (1.0f / sc_q) : 0.0f;
                memcpy(gp + 2, &sc_h16, sizeof(uint16_t));
                uint8_t * qs = gp + 4;
                for (uint32_t i = 0; i < HTP_EXT_ECHO_GROUP_SIZE; i += 4u) {
                    uint8_t pack = 0u;
                    for (uint32_t b = 0; b < 4u; ++b) {
                        const uint8_t code = htp_ext_echo_q2_encode(delta[i + b] * inv_sc);
                        pack |= (uint8_t) (code << (b * 2u));
                        if (ef_io && cfg->enable_error_feedback) {
                            const float r = use_anchor ? h_ref[base + i + b] : 0.0f;
                            ef_io[base + i + b] = h_eff[i + b] - (alpha_q * r + htp_ext_echo_q2_decode(code) * sc_q);
                        }
                    }
                    qs[i >> 2] = pack;
                }
            }
        }
    }

    htp_ext_echo_hdr_t hdr;
    hdr.magic         = HTP_EXT_ECHO_MAGIC;
    hdr.dim           = dim;
    hdr.n_groups      = n_groups;
    hdr.mode          = (uint8_t) mode;
    hdr.flags         = use_anchor ? 1u : 0u;
    hdr.token_id      = token_id;
    hdr.expert_id     = expert_id;
    hdr.layer_id      = layer_id;
    hdr.payload_bytes = (uint32_t) pbytes;
    hdr.crc32         = htp_ext_echo_crc32(payload, pbytes);
    memcpy(out_buf, &hdr, sizeof(hdr));
    return tbytes;
}

static inline bool htp_ext_echo_decode(
        const uint8_t * in_buf,
        size_t          in_len,
        const float *   h_ref,
        float *         h_out,
        uint16_t        expected_dim,
        htp_ext_echo_hdr_t * hdr_out) {
    if (!in_buf || !h_out || in_len < sizeof(htp_ext_echo_hdr_t)) {
        return false;
    }
    htp_ext_echo_hdr_t hdr;
    memcpy(&hdr, in_buf, sizeof(hdr));
    if (hdr.magic != HTP_EXT_ECHO_MAGIC || hdr.dim != expected_dim ||
        sizeof(htp_ext_echo_hdr_t) + (size_t) hdr.payload_bytes > in_len) {
        return false;
    }
    const uint8_t * payload = in_buf + sizeof(htp_ext_echo_hdr_t);
    const uint32_t  crc     = htp_ext_echo_crc32(payload, hdr.payload_bytes);
    if (crc != hdr.crc32) {
        return false;
    }
    const htp_ext_echo_mode_t mode = (htp_ext_echo_mode_t) hdr.mode;
    const size_t gbytes = htp_ext_echo_group_payload_bytes(mode);
    if ((size_t) hdr.n_groups * gbytes != (size_t) hdr.payload_bytes) {
        return false;
    }
    const bool use_anchor = ((hdr.flags & 1u) != 0u) && (h_ref != NULL);

    if (mode == HTP_EXT_ECHO_MODE_RAW_FP16) {
        const uint16_t * src16 = (const uint16_t *) payload;
        for (uint16_t i = 0; i < hdr.dim; ++i) {
            h_out[i] = htp_ext_echo_f16_to_f32(src16[i]);
        }
    } else {
        for (uint16_t g = 0; g < hdr.n_groups; ++g) {
            const size_t    base = (size_t) g * HTP_EXT_ECHO_GROUP_SIZE;
            const uint8_t * gp   = payload + (size_t) g * gbytes;
            uint16_t alpha_h16 = 0, sc_h16 = 0;
            memcpy(&alpha_h16, gp + 0, sizeof(uint16_t));
            memcpy(&sc_h16,    gp + 2, sizeof(uint16_t));
            const float alpha_q = htp_ext_echo_f16_to_f32(alpha_h16);
            const float sc_q    = htp_ext_echo_f16_to_f32(sc_h16);

            if (mode == HTP_EXT_ECHO_MODE_Q8) {
                const int8_t * qs = (const int8_t *) (gp + 4);
                for (uint32_t i = 0; i < HTP_EXT_ECHO_GROUP_SIZE; ++i) {
                    const float r = use_anchor ? h_ref[base + i] : 0.0f;
                    h_out[base + i] = alpha_q * r + (float) qs[i] * sc_q;
                }
            } else if (mode == HTP_EXT_ECHO_MODE_Q4) {
                const uint8_t * qs = gp + 4;
                for (uint32_t i = 0; i < HTP_EXT_ECHO_GROUP_SIZE; i += 2u) {
                    const uint8_t pk = qs[i >> 1];
                    const int32_t q0 = (int32_t) (pk & 0x0Fu) - 8;
                    const int32_t q1 = (int32_t) ((pk >> 4) & 0x0Fu) - 8;
                    const float   r0 = use_anchor ? h_ref[base + i + 0u] : 0.0f;
                    const float   r1 = use_anchor ? h_ref[base + i + 1u] : 0.0f;
                    h_out[base + i + 0u] = alpha_q * r0 + (float) q0 * sc_q;
                    h_out[base + i + 1u] = alpha_q * r1 + (float) q1 * sc_q;
                }
            } else {
                const uint8_t * qs = gp + 4;
                for (uint32_t i = 0; i < HTP_EXT_ECHO_GROUP_SIZE; i += 4u) {
                    const uint8_t pk = qs[i >> 2];
                    for (uint32_t b = 0; b < 4u; ++b) {
                        const uint8_t code = (pk >> (b * 2u)) & 3u;
                        const float   r    = use_anchor ? h_ref[base + i + b] : 0.0f;
                        h_out[base + i + b] = alpha_q * r + htp_ext_echo_q2_decode(code) * sc_q;
                    }
                }
            }
        }
    }

    if (hdr_out) {
        *hdr_out = hdr;
    }
    return true;
}

// Resolve owning rank with AER failover: if target eNPU rank is faulted, route
// to next healthy eNPU peer (or SoC fallback if within <= 3.60 GiB vmem guardrail).
static inline uint32_t htp_ext_echo_resolve_rank(
        const htp_ext_echo_fabric_t * fab,
        uint16_t                      expert_id,
        bool *                        rerouted_out) {
    if (rerouted_out) {
        *rerouted_out = false;
    }
    const uint32_t primary = (expert_id < 256u) ? (uint32_t) fab->expert_owner[expert_id] : fab->soc_rank;
    if (primary < fab->n_ranks && fab->rank_healthy[primary]) {
        return primary;
    }
    if (rerouted_out) {
        *rerouted_out = true;
    }
    // Prefer healthy discrete eNPU peer first to avoid pressuring SoC 3.60 GiB vmem cap.
    for (uint32_t r = 0; r < fab->n_ranks; ++r) {
        if (r != fab->soc_rank && fab->rank_healthy[r]) {
            return r;
        }
    }
    return fab->soc_rank;
}

static inline bool htp_ext_echo_soc_vmem_ok(const htp_ext_echo_fabric_t * fab, uint64_t staging_bytes) {
    return (fab->soc_vmem_used + staging_bytes) <= HTP_EXT_ECHO_SOC_VMEM_CAP;
}

#ifdef __cplusplus
}
#endif

#endif // HTP_EXT_ECHO_MOE_H
