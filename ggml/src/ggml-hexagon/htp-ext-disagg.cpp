#include "htp-ext-disagg.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace {

constexpr uint8_t RAC_MAGIC_0 = 'R';
constexpr uint8_t RAC_MAGIC_1 = 'A';
constexpr uint8_t RAC_MAGIC_2 = 'C';
constexpr uint8_t RAC_VER     = 1;

constexpr uint8_t RAC_GRP_DIRECT_Q8 = 0; // direct symmetric block-32 Q8 (34 B: scale_f16 + 32 x int8)
constexpr uint8_t RAC_GRP_AFFINE_Q8 = 1; // alpha_f16 + beta_f16 + scale_f16 + 32 x int8 (38 B)
constexpr uint8_t RAC_GRP_AFFINE_Q4 = 2; // alpha_f16 + beta_f16 + scale_f16 + 16 B packed int4 (22 B)

static uint16_t f32_to_f16_bits(float v) {
    uint32_t x = 0;
    std::memcpy(&x, &v, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t  exp  = (int32_t) ((x >> 23) & 0xffu) - 127 + 15;
    const uint32_t mant = x & 0x7fffffu;

    if (((x >> 23) & 0xffu) == 0xffu) {
        return (uint16_t) (sign | 0x7c00u | (mant ? 0x0200u : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) {
            return (uint16_t) sign;
        }
        const uint32_t m = (mant | 0x800000u) >> (uint32_t) (1 - exp);
        return (uint16_t) (sign | ((m + 0x1000u) >> 13));
    }
    if (exp >= 31) {
        return (uint16_t) (sign | 0x7bffu);
    }
    const uint32_t rounded = mant + 0x1000u;
    if (rounded & 0x800000u) {
        if (exp + 1 >= 31) {
            return (uint16_t) (sign | 0x7bffu);
        }
        return (uint16_t) (sign | ((uint32_t) (exp + 1) << 10));
    }
    return (uint16_t) (sign | ((uint32_t) exp << 10) | (rounded >> 13));
}

static float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t) h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t out = 0;

    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t m = mant;
            int32_t  e = -14;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                e--;
            }
            m &= 0x3ffu;
            out = sign | ((uint32_t) (e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

static void append_u16(std::vector<uint8_t> & dst, uint16_t v) {
    dst.push_back((uint8_t) (v & 0xffu));
    dst.push_back((uint8_t) ((v >> 8) & 0xffu));
}

static void append_u32(std::vector<uint8_t> & dst, uint32_t v) {
    dst.push_back((uint8_t) (v & 0xffu));
    dst.push_back((uint8_t) ((v >> 8) & 0xffu));
    dst.push_back((uint8_t) ((v >> 16) & 0xffu));
    dst.push_back((uint8_t) ((v >> 24) & 0xffu));
}

static uint16_t read_u16(const uint8_t * p) {
    return (uint16_t) p[0] | ((uint16_t) p[1] << 8);
}

static uint32_t read_u32(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

static int8_t quant_s8(float val, float inv_scale) {
    const int32_t q = (int32_t) std::lrintf(val * inv_scale);
    return (int8_t) std::max(-127, std::min(127, q));
}

static int8_t quant_s4(float val, float inv_scale) {
    const int32_t q = (int32_t) std::lrintf(val * inv_scale);
    return (int8_t) std::max(-7, std::min(7, q));
}

} // namespace

htp_ext_depth_pivot_planner::htp_ext_depth_pivot_planner(const htp_ext_npu_caps &          local_caps,
                                                         const htp_ext_npu_caps &          ext_caps,
                                                         const htp_ext_depth_pivot_model & model,
                                                         double                            hysteresis_pct)
    : local_(local_caps), ext_(ext_caps), model_(model), hysteresis_pct_(std::max(0.0, hysteresis_pct)) {}

double htp_ext_depth_pivot_planner::estimate_boundary_xfer_us(uint32_t                         pivot_layer,
                                                              const htp_ext_depth_pivot_load & load) const {
    if (pivot_layer == 0 || pivot_layer >= model_.n_layers) {
        return 0.0;
    }
    const double ratio      = std::max(1.0, load.comp_wire_ratio);
    const double raw_bytes  = (double) load.n_prompt_tokens * (double) model_.hidden_dim * 4.0;
    const double wire_bytes = raw_bytes / ratio;
    const double link_bw    = std::max(0.5, ext_.link_bw_gbps);
    return ext_.link_rtt_us + (wire_bytes / (link_bw * 1e3)); // bytes / (GB/s * 1000) == us
}

htp_ext_depth_pivot_planner::eval_result htp_ext_depth_pivot_planner::evaluate(
        uint32_t                         pivot_layer,
        const htp_ext_depth_pivot_load & load) const {
    eval_result r;
    const uint32_t n_local = pivot_layer;
    const uint32_t n_ext   = model_.n_layers - pivot_layer;

    const uint64_t kv_per_layer = model_.kv_bytes_per_layer_per_tok * (uint64_t) std::max(1u, load.kv_seq_len);
    r.local_resident_bytes      = (uint64_t) n_local * (model_.layer_weight_bytes + kv_per_layer);
    r.ext_resident_bytes        = (uint64_t) n_ext * (model_.layer_weight_bytes + kv_per_layer);

    if (local_.vram_bytes > 0 && r.local_resident_bytes > local_.vram_bytes) {
        r.feasible = false;
        return r;
    }
    if (ext_.vram_bytes > 0 && r.ext_resident_bytes > ext_.vram_bytes) {
        r.feasible = false;
        return r;
    }

    const double local_cong = std::max(1.0, load.local_congestion);
    const double ext_cong   = std::max(1.0, load.ext_congestion);
    const double p_scale    = std::max(1.0, (double) load.prefill_queue_depth);
    const double d_scale    = std::max(1.0, (double) load.decode_queue_depth);

    const double local_tflops = std::max(0.5, model_.local_tflops) / local_cong;
    const double ext_tflops   = std::max(0.5, model_.ext_tflops) / ext_cong;
    const double local_bw     = std::max(1.0, local_.vram_bw_gbps) / local_cong;
    const double ext_bw       = std::max(1.0, ext_.vram_bw_gbps) / ext_cong;

    // Prefill TTFT: compute + boundary activation transfer + KV synchronization
    const double prefill_flops_per_layer = model_.layer_prefill_flops * (double) std::max(1u, load.n_prompt_tokens);
    const double local_prefill_ms        = ((double) n_local * prefill_flops_per_layer) / (local_tflops * 1e9);
    const double ext_prefill_ms          = ((double) n_ext * prefill_flops_per_layer) / (ext_tflops * 1e9);

    r.boundary_xfer_us = estimate_boundary_xfer_us(pivot_layer, load);
    r.kv_handoff_us    = (n_local > 0 && n_ext > 0) ? (ext_.link_rtt_us * 0.5) : 0.0;
    r.ttft_ms          = local_prefill_ms + ext_prefill_ms + (r.boundary_xfer_us + r.kv_handoff_us) * 1e-3;

    // Decode TPOT: memory-bandwidth bound per token + 1-token boundary activation transfer
    const double decode_bytes_per_layer = (double) (model_.layer_decode_bytes + kv_per_layer);
    const double local_decode_ms        = ((double) n_local * decode_bytes_per_layer) / (local_bw * 1e6);
    const double ext_decode_ms          = ((double) n_ext * decode_bytes_per_layer) / (ext_bw * 1e6);

    double dec_xfer_ms = 0.0;
    if (n_local > 0 && n_ext > 0) {
        const double ratio      = std::max(1.0, load.comp_wire_ratio);
        const double tok_wire   = ((double) model_.hidden_dim * 4.0) / ratio;
        const double link_bw    = std::max(0.5, ext_.link_bw_gbps);
        dec_xfer_ms             = (ext_.link_rtt_us + tok_wire / (link_bw * 1e3)) * 1e-3;
    }
    r.tpot_ms = local_decode_ms + ext_decode_ms + dec_xfer_ms;

    const double w_ttft = std::max(0.05, std::min(0.95, load.ttft_weight));
    const double n_gen  = (double) std::max(1u, load.n_gen_tokens);
    r.objective         = w_ttft * p_scale * r.ttft_ms + (1.0 - w_ttft) * d_scale * r.tpot_ms * n_gen;
    r.feasible          = true;
    return r;
}

htp_ext_depth_pivot_plan htp_ext_depth_pivot_planner::plan(const htp_ext_depth_pivot_load & load) {
    htp_ext_depth_pivot_plan out;
    eval_result              best;
    uint32_t                 best_pivot = 0;
    bool                     found      = false;

    for (uint32_t p = 0; p <= model_.n_layers; ++p) {
        eval_result cand = evaluate(p, load);
        if (!cand.feasible) {
            continue;
        }
        if (!found || cand.objective < best.objective) {
            best       = cand;
            best_pivot = p;
            found      = true;
        }
    }

    if (!found) {
        // Fallback: place all layers on external NPU when local cannot hold any
        best_pivot = 0;
        best       = evaluate(0, load);
    }

    uint32_t chosen_pivot = best_pivot;
    eval_result chosen    = best;
    bool migrated         = false;
    double imp_pct        = 0.0;

    if (has_pivot_) {
        eval_result prev = evaluate(current_pivot_, load);
        if (prev.feasible && prev.objective > 0.0) {
            imp_pct = 100.0 * (prev.objective - best.objective) / prev.objective;
            if (best_pivot != current_pivot_ && imp_pct < hysteresis_pct_) {
                chosen_pivot = current_pivot_;
                chosen       = prev;
                imp_pct      = 0.0;
            } else if (best_pivot != current_pivot_) {
                migrated = true;
                n_migrations_++;
            }
        } else if (best_pivot != current_pivot_) {
            migrated = true;
            n_migrations_++;
        }
    }

    current_pivot_ = chosen_pivot;
    has_pivot_     = true;
    n_plans_++;

    out.pivot_layer          = chosen_pivot;
    out.migrated             = migrated;
    out.est_ttft_ms          = chosen.ttft_ms;
    out.est_tpot_ms          = chosen.tpot_ms;
    out.est_boundary_xfer_us = chosen.boundary_xfer_us;
    out.est_kv_handoff_us    = chosen.kv_handoff_us;
    out.local_resident_bytes = chosen.local_resident_bytes;
    out.ext_resident_bytes   = chosen.ext_resident_bytes;
    out.cost_improvement_pct = imp_pct;
    return out;
}

htp_ext_rac_codec::htp_ext_rac_codec(double q4_energy_thresh, double q8_energy_thresh)
    : q4_energy_thresh_(q4_energy_thresh), q8_energy_thresh_(q8_energy_thresh) {}

htp_ext_rac_result htp_ext_rac_codec::encode(const float *          src,
                                             const float *          ref,
                                             size_t                 n_elems,
                                             htp_ext_rac_mode       mode,
                                             std::vector<uint8_t> & out_wire) {
    htp_ext_rac_result res;
    out_wire.clear();
    if (!src || n_elems == 0) {
        return res;
    }

    const size_t n_groups = (n_elems + GROUP_SIZE - 1) / GROUP_SIZE;
    out_wire.reserve(8 + n_groups * 40);
    out_wire.push_back(RAC_MAGIC_0);
    out_wire.push_back(RAC_MAGIC_1);
    out_wire.push_back(RAC_MAGIC_2);
    out_wire.push_back(RAC_VER);
    append_u32(out_wire, (uint32_t) n_elems);

    float residual[GROUP_SIZE];

    for (size_t g = 0; g < n_groups; ++g) {
        const size_t off = g * GROUP_SIZE;
        const size_t cnt = std::min(GROUP_SIZE, n_elems - off);

        double sum_x = 0.0, sum_r = 0.0;
        for (size_t i = 0; i < cnt; ++i) {
            sum_x += (double) src[off + i];
            if (ref) {
                sum_r += (double) ref[off + i];
            }
        }
        const double mean_x = sum_x / (double) cnt;
        const double mean_r = ref ? (sum_r / (double) cnt) : 0.0;

        double var_x = 0.0, var_r = 0.0, cov_xr = 0.0;
        for (size_t i = 0; i < cnt; ++i) {
            const double dx = (double) src[off + i] - mean_x;
            var_x += dx * dx;
            if (ref) {
                const double dr = (double) ref[off + i] - mean_r;
                var_r += dr * dr;
                cov_xr += dx * dr;
            }
        }

        uint8_t grp_type = RAC_GRP_DIRECT_Q8;
        float   alpha_f  = 0.0f;
        float   beta_f   = 0.0f;

        if (ref && var_r > 1e-12) {
            const double alpha_raw = cov_xr / var_r;
            const double alpha_cl  = std::max(-8.0, std::min(8.0, alpha_raw));
            const double beta_cl   = mean_x - alpha_cl * mean_r;

            alpha_f = f16_bits_to_f32(f32_to_f16_bits((float) alpha_cl));
            beta_f  = f16_bits_to_f32(f32_to_f16_bits((float) beta_cl));

            double res_energy = 0.0;
            for (size_t i = 0; i < cnt; ++i) {
                const float r_val = src[off + i] - (alpha_f * ref[off + i] + beta_f);
                residual[i]       = r_val;
                res_energy += (double) r_val * (double) r_val;
            }

            const double energy_ratio = (var_x > 1e-12) ? (res_energy / var_x) : 0.0;

            if (mode == HTP_EXT_RAC_Q4_RESIDUAL) {
                grp_type = RAC_GRP_AFFINE_Q4;
            } else if (mode == HTP_EXT_RAC_Q8_RESIDUAL) {
                grp_type = RAC_GRP_AFFINE_Q8;
            } else {
                if (energy_ratio <= q4_energy_thresh_) {
                    grp_type = RAC_GRP_AFFINE_Q4;
                } else if (energy_ratio <= q8_energy_thresh_) {
                    grp_type = RAC_GRP_AFFINE_Q8;
                } else {
                    grp_type = RAC_GRP_DIRECT_Q8;
                }
            }
        } else {
            grp_type = RAC_GRP_DIRECT_Q8;
        }

        if (grp_type == RAC_GRP_DIRECT_Q8) {
            for (size_t i = 0; i < cnt; ++i) {
                residual[i] = src[off + i];
            }
        }
        for (size_t i = cnt; i < GROUP_SIZE; ++i) {
            residual[i] = 0.0f;
        }

        float amax = 0.0f;
        for (size_t i = 0; i < cnt; ++i) {
            amax = std::max(amax, std::fabs(residual[i]));
        }

        out_wire.push_back(grp_type);

        if (grp_type == RAC_GRP_AFFINE_Q4) {
            const float    scale     = amax > 0.0f ? (amax / 7.0f) : 0.0f;
            const uint16_t scale_h   = f32_to_f16_bits(scale);
            const float    scale_dec = f16_bits_to_f32(scale_h);
            const float    inv_scale = scale_dec > 0.0f ? (1.0f / scale_dec) : 0.0f;

            append_u16(out_wire, f32_to_f16_bits(alpha_f));
            append_u16(out_wire, f32_to_f16_bits(beta_f));
            append_u16(out_wire, scale_h);

            for (size_t i = 0; i < GROUP_SIZE; i += 2) {
                const uint8_t q0 = (uint8_t) (quant_s4(residual[i], inv_scale) + 8);
                const uint8_t q1 = (uint8_t) (quant_s4(residual[i + 1], inv_scale) + 8);
                out_wire.push_back((uint8_t) ((q0 & 0x0fu) | ((q1 & 0x0fu) << 4)));
            }
            res.n_groups_q4++;
        } else if (grp_type == RAC_GRP_AFFINE_Q8) {
            const float    scale     = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const uint16_t scale_h   = f32_to_f16_bits(scale);
            const float    scale_dec = f16_bits_to_f32(scale_h);
            const float    inv_scale = scale_dec > 0.0f ? (1.0f / scale_dec) : 0.0f;

            append_u16(out_wire, f32_to_f16_bits(alpha_f));
            append_u16(out_wire, f32_to_f16_bits(beta_f));
            append_u16(out_wire, scale_h);

            for (size_t i = 0; i < GROUP_SIZE; ++i) {
                out_wire.push_back((uint8_t) quant_s8(residual[i], inv_scale));
            }
            res.n_groups_q8++;
        } else {
            const float    scale     = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const uint16_t scale_h   = f32_to_f16_bits(scale);
            const float    scale_dec = f16_bits_to_f32(scale_h);
            const float    inv_scale = scale_dec > 0.0f ? (1.0f / scale_dec) : 0.0f;

            append_u16(out_wire, scale_h);

            for (size_t i = 0; i < GROUP_SIZE; ++i) {
                out_wire.push_back((uint8_t) quant_s8(residual[i], inv_scale));
            }
            res.n_groups_fallback++;
        }
    }

    res.ok         = true;
    res.raw_bytes  = n_elems * sizeof(float);
    res.wire_bytes = out_wire.size();
    res.wire_ratio = res.wire_bytes > 0 ? (double) res.raw_bytes / (double) res.wire_bytes : 1.0;

    stats_.total_raw_bytes += res.raw_bytes;
    stats_.total_wire_bytes += res.wire_bytes;
    stats_.total_groups_q4 += res.n_groups_q4;
    stats_.total_groups_q8 += res.n_groups_q8;
    stats_.total_groups_fb += res.n_groups_fallback;
    return res;
}

bool htp_ext_rac_codec::decode(const std::vector<uint8_t> & wire,
                               const float *                ref,
                               size_t                       n_elems,
                               float *                      dst) const {
    if (!dst || wire.size() < 8) {
        return false;
    }
    if (wire[0] != RAC_MAGIC_0 || wire[1] != RAC_MAGIC_1 || wire[2] != RAC_MAGIC_2 || wire[3] != RAC_VER) {
        return false;
    }
    const uint32_t encoded_elems = read_u32(&wire[4]);
    if (encoded_elems != n_elems) {
        return false;
    }

    const size_t n_groups = (n_elems + GROUP_SIZE - 1) / GROUP_SIZE;
    size_t       pos      = 8;

    for (size_t g = 0; g < n_groups; ++g) {
        if (pos >= wire.size()) {
            return false;
        }
        const uint8_t grp_type = wire[pos++];
        const size_t  off      = g * GROUP_SIZE;
        const size_t  cnt      = std::min(GROUP_SIZE, n_elems - off);

        if (grp_type == RAC_GRP_AFFINE_Q4) {
            if (!ref || pos + 6 + GROUP_SIZE / 2 > wire.size()) {
                return false;
            }
            const float alpha = f16_bits_to_f32(read_u16(&wire[pos + 0]));
            const float beta  = f16_bits_to_f32(read_u16(&wire[pos + 2]));
            const float scale = f16_bits_to_f32(read_u16(&wire[pos + 4]));
            pos += 6;
            for (size_t i = 0; i < GROUP_SIZE; i += 2) {
                const uint8_t packed = wire[pos++];
                const int32_t q0     = (int32_t) (packed & 0x0fu) - 8;
                const int32_t q1     = (int32_t) ((packed >> 4) & 0x0fu) - 8;
                if (i < cnt) {
                    dst[off + i] = alpha * ref[off + i] + beta + (float) q0 * scale;
                }
                if (i + 1 < cnt) {
                    dst[off + i + 1] = alpha * ref[off + i + 1] + beta + (float) q1 * scale;
                }
            }
        } else if (grp_type == RAC_GRP_AFFINE_Q8) {
            if (!ref || pos + 6 + GROUP_SIZE > wire.size()) {
                return false;
            }
            const float alpha = f16_bits_to_f32(read_u16(&wire[pos + 0]));
            const float beta  = f16_bits_to_f32(read_u16(&wire[pos + 2]));
            const float scale = f16_bits_to_f32(read_u16(&wire[pos + 4]));
            pos += 6;
            for (size_t i = 0; i < GROUP_SIZE; ++i) {
                const int8_t q = (int8_t) wire[pos++];
                if (i < cnt) {
                    dst[off + i] = alpha * ref[off + i] + beta + (float) q * scale;
                }
            }
        } else if (grp_type == RAC_GRP_DIRECT_Q8) {
            if (pos + 2 + GROUP_SIZE > wire.size()) {
                return false;
            }
            const float scale = f16_bits_to_f32(read_u16(&wire[pos]));
            pos += 2;
            for (size_t i = 0; i < GROUP_SIZE; ++i) {
                const int8_t q = (int8_t) wire[pos++];
                if (i < cnt) {
                    dst[off + i] = (float) q * scale;
                }
            }
        } else {
            return false;
        }
    }

    return pos == wire.size();
}

double htp_ext_rac_codec::cosine_similarity(const float * a, const float * b, size_t n_elems) {
    if (!a || !b || n_elems == 0) {
        return 0.0;
    }
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n_elems; ++i) {
        const double va = (double) a[i];
        const double vb = (double) b[i];
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    return denom > 0.0 ? (dot / denom) : 0.0;
}

// ---------------------------------------------------------------------------
// Unified Closed-Loop Orion SoC+eNPU Controller
// ---------------------------------------------------------------------------

htp_ext_orion_controller::htp_ext_orion_controller(
        const htp_ext_npu_caps &          local_caps,
        const htp_ext_npu_caps &          ext_caps,
        const htp_ext_depth_pivot_model & model,
        const htp_ext_pdscope_config &    pd_cfg,
        const htp_ext_enerinfer_config &  ei_cfg,
        const htp_ext_breaker_config &    brk_cfg)
    : model_(model),
      pivot_(local_caps, ext_caps, model),
      rac_(),
      pdscope_(pd_cfg),
      enerinfer_(ei_cfg),
      breaker_(brk_cfg) {}

void htp_ext_orion_controller::reset() {
    rac_.reset_stats();
    pdscope_.reset();
    enerinfer_.reset();
    breaker_.reset();
    stats_ = htp_ext_orion_stats{};
}

htp_ext_orion_step_out htp_ext_orion_controller::step(
        const htp_ext_orion_step_req & req,
        float *                        boundary_act,
        const float *                  boundary_ref,
        size_t                         n_act) {
    htp_ext_orion_step_out out;

    // 1. Scrub any non-finite boundary activations before compression or KV handoff
    if (boundary_act && n_act > 0) {
        out.nan_quarantined = breaker_.sanitize_activations_f32(boundary_act, n_act);
        stats_.total_nan_scrubbed += out.nan_quarantined;
    }

    // 2. Consult circuit breaker before routing to eNPU
    const bool allow_enpu = (req.phase != HTP_EXT_ENERINFER_PACED_IDLE) && breaker_.allow_enpu_dispatch();
    htp_ext_pdscope_phase pd_phase = HTP_EXT_PDSCOPE_DECODE;
    if (req.phase == HTP_EXT_ENERINFER_PREFILL) {
        pd_phase = req.decode_miss_bytes > 0 ? HTP_EXT_PDSCOPE_MIXED : HTP_EXT_PDSCOPE_PREFILL;
    }

    out.pool = pdscope_.schedule_step(
        pd_phase,
        req.demand_kv_bytes,
        req.demand_moe_bytes,
        req.decode_miss_bytes,
        req.prefill_xfer_bytes,
        req.predicted_prefetch);
    out.vmem_cap_respected = out.pool.vmem_cap_respected &&
                             breaker_.check_soc_vmem_admit(out.pool.kv_admitted_bytes, out.pool.moe_resident_bytes);

    const uint64_t soc_used = out.pool.kv_admitted_bytes + out.pool.moe_resident_bytes;
    if (soc_used > stats_.peak_soc_bytes) {
        stats_.peak_soc_bytes = soc_used;
    }

    if (allow_enpu) {
        const auto plan = pivot_.plan(req.load);
        out.pivot_layer = plan.pivot_layer;
        out.used_enpu   = (plan.pivot_layer < model_.n_layers);

        // Execute RAC boundary activation roundtrip whenever split across SoC and eNPU
        if (out.used_enpu && plan.pivot_layer > 0 && boundary_act && n_act > 0) {
            const auto enc = rac_.encode(boundary_act, boundary_ref, n_act, req.rac_mode, wire_scratch_);
            if (enc.ok) {
                decode_scratch_.assign(n_act, 0.0f);
                if (rac_.decode(wire_scratch_, boundary_ref, n_act, decode_scratch_.data())) {
                    out.rac_wire_bytes = enc.wire_bytes;
                    out.rac_wire_ratio = enc.wire_ratio;
                    out.rac_cosine     = htp_ext_rac_codec::cosine_similarity(boundary_act, decode_scratch_.data(), n_act);
                    std::memcpy(boundary_act, decode_scratch_.data(), n_act * sizeof(float));
                    stats_.n_rac_transfers++;
                }
            }
        }

        // Feed transport or numerical fault outcome back into breaker
        if (req.injected_link_fault != HTP_EXT_FAULT_NONE) {
            breaker_.record_step_result(req.injected_link_fault);
        } else if (out.nan_quarantined > 0) {
            breaker_.record_step_result(HTP_EXT_FAULT_NUMERICAL_NAN);
        } else {
            breaker_.record_step_result(HTP_EXT_FAULT_NONE);
        }
    } else {
        out.pivot_layer  = model_.n_layers; // SoC-only degraded mode
        out.used_enpu    = false;
        out.soc_fallback = (req.phase != HTP_EXT_ENERINFER_PACED_IDLE);
    }

    // 3. EnerInfer phase-slack thermal/DVFS mJ/token decision
    htp_ext_enerinfer_step_input ei_in{};
    ei_in.phase         = req.phase;
    ei_in.n_tokens      = (req.phase == HTP_EXT_ENERINFER_PREFILL) ? (std::max)(1u, req.load.n_prompt_tokens) : 1u;
    ei_in.slo_ms        = req.slo_ms;
    ei_in.chip_budget_w = req.chip_budget_w;
    ei_in.skin_temp_c   = req.skin_temp_c;
    ei_in.enpu_active   = out.used_enpu;
    out.dvfs            = enerinfer_.decide(ei_in);
    out.breaker_state   = breaker_.state();

    stats_.n_steps++;
    if (out.used_enpu)    stats_.n_enpu_steps++;
    if (out.soc_fallback) stats_.n_soc_fallback_steps++;
    stats_.total_energy_mj    = enerinfer_.stats().total_energy_mj;
    stats_.baseline_energy_mj = enerinfer_.stats().baseline_energy_mj;
    return out;
}

// ---------------------------------------------------------------------------
// Heterogeneous SoC + K Discrete eNPU Thermal / Fault-Aware Shard Balancer
// ---------------------------------------------------------------------------

htp_ext_multi_enpu_balancer::htp_ext_multi_enpu_balancer(
        uint64_t soc_vmem_budget_bytes,
        double   soc_bw_gbps,
        double   soc_power_w)
    : soc_budget_(std::min(soc_vmem_budget_bytes, SOC_VMEM_HARD_CAP_BYTES)),
      soc_bw_gbps_(std::max(1.0, soc_bw_gbps)),
      soc_power_w_(std::max(0.1, soc_power_w)) {}

htp_ext_multi_enpu_plan htp_ext_multi_enpu_balancer::rebalance(
        uint32_t                                     n_layers,
        uint64_t                                     layer_bytes,
        uint64_t                                     kv_bytes_soc,
        const std::vector<htp_ext_enpu_card_state> & cards) {
    htp_ext_multi_enpu_plan plan;
    const size_t k = cards.size();
    plan.card_layers.assign(k, 0u);
    plan.card_bytes.assign(k, 0u);
    stats_.n_rebalances++;

    if (n_layers == 0 || layer_bytes == 0 || kv_bytes_soc > soc_budget_) {
        plan.ok                 = false;
        plan.vmem_cap_respected = (kv_bytes_soc <= soc_budget_);
        stats_.n_infeasible++;
        return plan;
    }

    const uint64_t soc_headroom   = soc_budget_ - kv_bytes_soc;
    const uint32_t soc_max_layers = (uint32_t) std::min<uint64_t>(n_layers, soc_headroom / layer_bytes);

    std::vector<uint32_t> card_cap(k, 0u);
    std::vector<double>   card_score(k, 0.0);
    double total_score = 0.0;
    uint64_t total_card_cap = 0;

    for (size_t i = 0; i < k; ++i) {
        const auto & c = cards[i];
        if (!c.healthy) {
            stats_.n_fault_exclusions++;
            continue;
        }
        plan.healthy_cards++;
        const uint32_t cap = (uint32_t) std::min<uint64_t>(n_layers, c.vram_bytes / layer_bytes);
        card_cap[i] = cap;
        total_card_cap += cap;

        double thermal_factor = 1.0;
        if (c.temp_c >= c.throttle_temp_c) {
            const double over = c.temp_c - c.throttle_temp_c;
            thermal_factor = std::max(0.25, 1.0 - 0.075 * over);
            plan.throttled_cards++;
            stats_.n_thermal_sheds++;
        }
        card_score[i] = (cap > 0) ? (std::max(1.0, c.bw_gbps) * thermal_factor) : 0.0;
        total_score  += card_score[i];
    }

    if (total_card_cap + (uint64_t) soc_max_layers < (uint64_t) n_layers) {
        plan.ok                 = false;
        plan.vmem_cap_respected = true;
        stats_.n_infeasible++;
        return plan;
    }

    // Reserve layers for eNPU cards proportionally to thermal-derated score, spilling overflow cleanly to SoC
    uint32_t remaining = n_layers;
    if (total_score > 0.0) {
        const uint32_t target_enpu = (uint32_t) std::min<uint64_t>(remaining, total_card_cap);
        uint32_t assigned = 0;
        for (size_t i = 0; i < k; ++i) {
            if (card_score[i] <= 0.0) continue;
            const double raw = (double) target_enpu * (card_score[i] / total_score);
            const uint32_t cnt = std::min(card_cap[i], (uint32_t) std::floor(raw));
            plan.card_layers[i] = cnt;
            assigned += cnt;
        }
        // Greedy remainder assignment to highest thermal-derated score card with spare VRAM
        while (assigned < target_enpu) {
            size_t best = k;
            double best_ratio = -1.0;
            for (size_t i = 0; i < k; ++i) {
                if (plan.card_layers[i] < card_cap[i] && card_score[i] > 0.0) {
                    const double ratio = card_score[i] / (double) (plan.card_layers[i] + 1u);
                    if (ratio > best_ratio) {
                        best_ratio = ratio;
                        best       = i;
                    }
                }
            }
            if (best == k) break;
            plan.card_layers[best]++;
            assigned++;
        }
        remaining -= assigned;
    }

    plan.soc_layers      = remaining;
    plan.soc_total_bytes = kv_bytes_soc + (uint64_t) plan.soc_layers * layer_bytes;
    plan.vmem_cap_respected = (plan.soc_total_bytes <= soc_budget_);
    if (plan.soc_total_bytes > stats_.peak_soc_bytes) {
        stats_.peak_soc_bytes = plan.soc_total_bytes;
    }

    double decode_time_s = 0.0;
    double active_power_w = soc_power_w_;
    if (plan.soc_layers > 0) {
        decode_time_s += ((double) plan.soc_layers * (double) layer_bytes) / (soc_bw_gbps_ * 1e9);
    }
    for (size_t i = 0; i < k; ++i) {
        plan.card_bytes[i] = (uint64_t) plan.card_layers[i] * layer_bytes;
        if (plan.card_layers[i] > 0) {
            const double eff_bw = std::max(1.0, cards[i].bw_gbps * (cards[i].temp_c >= cards[i].throttle_temp_c ? 0.65 : 1.0));
            decode_time_s  += ((double) plan.card_bytes[i]) / (eff_bw * 1e9);
            active_power_w += std::max(0.5, cards[i].power_w);
        }
    }

    plan.est_tok_s      = decode_time_s > 0.0 ? (1.0 / decode_time_s) : 0.0;
    plan.est_mj_per_tok = (plan.est_tok_s > 0.0) ? ((active_power_w * 1000.0) / plan.est_tok_s) : 0.0;
    plan.ok             = plan.vmem_cap_respected && (plan.soc_layers <= soc_max_layers);
    return plan;
}

// ---------------------------------------------------------------------------
// 2-Node RC Die+Skin Thermal Trajectory & Pacing Simulator (Orion)
// ---------------------------------------------------------------------------

namespace {

static bool rc_params_valid(const htp_ext_thermal_rc_params & p) {
    if (!std::isfinite(p.ambient_c) || !std::isfinite(p.skin_limit_c) || !std::isfinite(p.die_limit_c) ||
        !std::isfinite(p.stepdown_temp_c) || !std::isfinite(p.pace_temp_c) ||
        !std::isfinite(p.r_die_skin_c_w) || !std::isfinite(p.r_die_amb_c_w) || !std::isfinite(p.r_skin_amb_c_w) ||
        !std::isfinite(p.c_die_j_c) || !std::isfinite(p.c_skin_j_c)) {
        return false;
    }
    return p.r_die_skin_c_w > 0.0 && p.r_die_amb_c_w > 0.0 && p.r_skin_amb_c_w > 0.0 &&
           p.c_die_j_c > 0.0 && p.c_skin_j_c > 0.0 &&
           p.skin_limit_c > p.ambient_c && p.die_limit_c > p.skin_limit_c;
}

static bool workload_valid(const htp_ext_thermal_workload_profile & w) {
    if (!std::isfinite(w.burst_power_w) || !std::isfinite(w.burst_tok_s) ||
        !std::isfinite(w.fast_power_w) || !std::isfinite(w.fast_tok_s) ||
        !std::isfinite(w.sustained_power_w) || !std::isfinite(w.sustained_tok_s) ||
        !std::isfinite(w.aspm_idle_power_w) || !std::isfinite(w.unpaced_idle_w) ||
        !std::isfinite(w.rest_of_device_w)) {
        return false;
    }
    return w.burst_power_w > 0.0 && w.burst_tok_s > 0.0 &&
           w.fast_power_w > 0.0 && w.fast_tok_s > 0.0 &&
           w.sustained_power_w > 0.0 && w.sustained_tok_s > 0.0 &&
           w.aspm_idle_power_w >= 0.0 && w.unpaced_idle_w >= w.aspm_idle_power_w &&
           w.rest_of_device_w >= 0.0;
}

static void step_rc_rk2(
        const htp_ext_thermal_rc_params & p,
        double                            p_chip,
        double                            p_rest,
        double                            dt,
        double &                          t_die,
        double &                          t_skin) {
    auto deriv = [&](double td, double ts, double & dtd, double & dts) {
        const double q_ds = (td - ts) / p.r_die_skin_c_w;
        const double q_da = (td - p.ambient_c) / p.r_die_amb_c_w;
        const double q_sa = (ts - p.ambient_c) / p.r_skin_amb_c_w;
        dtd = (p_chip - q_ds - q_da) / p.c_die_j_c;
        dts = (p_rest + q_ds - q_sa) / p.c_skin_j_c;
    };
    // Sub-step to remain unconditionally stable for small die thermal capacitance
    const int n_sub = std::max(1, (int) std::ceil(dt / 0.1));
    const double h  = dt / (double) n_sub;
    for (int s = 0; s < n_sub; ++s) {
        double k1d = 0.0, k1s = 0.0;
        deriv(t_die, t_skin, k1d, k1s);
        double k2d = 0.0, k2s = 0.0;
        deriv(t_die + 0.5 * h * k1d, t_skin + 0.5 * h * k1s, k2d, k2s);
        t_die  += h * k2d;
        t_skin += h * k2s;
    }
}

} // namespace

htp_ext_thermal_rc_simulator::htp_ext_thermal_rc_simulator(const htp_ext_thermal_rc_params & params)
    : params_(params) {}

double htp_ext_thermal_rc_simulator::rest_of_device_power_w(htp_ext_orion_use_case use_case) {
    switch (use_case) {
        case HTP_EXT_ORION_SCREEN_OFF:   return 0.0;
        case HTP_EXT_ORION_QUIET_SCREEN: return 1.1;
        case HTP_EXT_ORION_BUSY_DEVICE:  return 2.5;
    }
    return 1.1;
}

htp_ext_thermal_sim_result htp_ext_thermal_rc_simulator::simulate(
        const htp_ext_thermal_workload_profile & workload,
        htp_ext_thermal_rc_policy                policy,
        double                                   soak_duration_s,
        double                                   cooldown_duration_s,
        double                                   dt_s) const {
    htp_ext_thermal_sim_result res;
    if (!rc_params_valid(params_) || !workload_valid(workload) ||
        !std::isfinite(soak_duration_s) || !std::isfinite(cooldown_duration_s) || !std::isfinite(dt_s) ||
        soak_duration_s <= 0.0 || cooldown_duration_s < 0.0 || dt_s <= 0.0 || dt_s > 10.0) {
        return res;
    }

    // Start from stable standby equilibrium with rest-of-device load + ASPM idle chip power
    const double p_standby_chip = workload.aspm_idle_power_w;
    double t_skin = params_.ambient_c + (workload.rest_of_device_w + p_standby_chip) * params_.r_skin_amb_c_w;
    double t_die  = t_skin + p_standby_chip * params_.r_die_skin_c_w;

    res.peak_skin_c = t_skin;
    res.peak_die_c  = t_die;

    // Maximum steady-state chip power that holds skin strictly <= skin_limit_c
    const double p_skin_cap_total = (params_.skin_limit_c - params_.ambient_c) / params_.r_skin_amb_c_w;
    const double p_chip_sust_cap  = std::max(workload.aspm_idle_power_w, p_skin_cap_total - workload.rest_of_device_w);

    const uint64_t n_soak_steps = (uint64_t) std::ceil(soak_duration_s / dt_s);
    bool recorded_stepdown   = false;
    bool recorded_skin_limit = false;

    for (uint64_t step = 0; step < n_soak_steps; ++step) {
        const double t_now  = (double) step * dt_s;
        const double step_dt = std::min(dt_s, soak_duration_s - t_now);
        if (step_dt <= 0.0) {
            break;
        }

        double p_chip    = workload.fast_power_w;
        double tok_rate  = workload.fast_tok_s;
        double idle_frac = 0.0;

        if (policy == HTP_EXT_THERMAL_RC_UNTHROTTLED_BURST) {
            if (t_skin >= params_.skin_limit_c || t_die >= params_.die_limit_c) {
                if (!recorded_stepdown) {
                    res.time_to_stepdown_s = t_now;
                    recorded_stepdown      = true;
                }
                // Emergency clamp without ASPM gating (link stays active in L0 during throttle stalls)
                const double span = std::max(0.05, workload.sustained_power_w - workload.unpaced_idle_w);
                const double duty = std::max(0.0, std::min(1.0, (p_chip_sust_cap - workload.unpaced_idle_w) / span));
                p_chip    = workload.unpaced_idle_w + duty * (workload.sustained_power_w - workload.unpaced_idle_w);
                tok_rate  = duty * workload.sustained_tok_s;
                idle_frac = 0.0;
            } else {
                p_chip   = workload.burst_power_w;
                tok_rate = workload.burst_tok_s;
            }
        } else {
            // Fast-start -> step-down -> ASPM L1.2 paced duty-cycle holding T_skin <= skin_limit_c
            const double p_target_skin = std::max(
                workload.aspm_idle_power_w,
                p_chip_sust_cap * 0.98);
            if (t_skin < params_.stepdown_temp_c && t_die < params_.die_limit_c - 8.0) {
                p_chip   = workload.fast_power_w;
                tok_rate = workload.fast_tok_s;
            } else if (t_skin < params_.pace_temp_c && t_die < params_.die_limit_c - 4.0) {
                if (!recorded_stepdown) {
                    res.time_to_stepdown_s = t_now;
                    recorded_stepdown      = true;
                }
                p_chip   = workload.sustained_power_w;
                tok_rate = workload.sustained_tok_s;
            } else {
                if (!recorded_stepdown) {
                    res.time_to_stepdown_s = t_now;
                    recorded_stepdown      = true;
                }
                // Proportional margin taper so T_skin approaches skin_limit_c from below with 0 violations
                const double headroom_c = std::max(0.0, params_.skin_limit_c - 0.10 - t_skin);
                const double band_c     = std::max(0.20, params_.skin_limit_c - 0.10 - params_.pace_temp_c);
                const double taper      = std::min(1.0, headroom_c / band_c);
                const double p_budget   = workload.aspm_idle_power_w +
                                          (p_target_skin - workload.aspm_idle_power_w) * (0.80 + 0.20 * taper);
                const double span       = std::max(0.05, workload.sustained_power_w - workload.aspm_idle_power_w);
                const double duty       = std::max(0.0, std::min(1.0, (p_budget - workload.aspm_idle_power_w) / span));
                p_chip    = workload.aspm_idle_power_w + duty * (workload.sustained_power_w - workload.aspm_idle_power_w);
                tok_rate  = duty * workload.sustained_tok_s;
                idle_frac = 1.0 - duty;
            }
        }

        step_rc_rk2(params_, p_chip, workload.rest_of_device_w, step_dt, t_die, t_skin);

        if (t_skin > res.peak_skin_c) res.peak_skin_c = t_skin;
        if (t_die  > res.peak_die_c)  res.peak_die_c  = t_die;

        if (t_skin > params_.skin_limit_c + 1e-6) {
            res.skin_limit_violations++;
            if (!recorded_skin_limit) {
                res.time_to_skin_limit_s = t_now + step_dt;
                recorded_skin_limit      = true;
            }
        }
        if (t_die > params_.die_limit_c + 1e-6) {
            res.die_limit_violations++;
        }

        res.total_tokens         += tok_rate * step_dt;
        res.total_chip_energy_mj += p_chip * step_dt * 1000.0;
        if (idle_frac > 0.0) {
            const double idle_s = idle_frac * step_dt;
            res.aspm_idle_s          += idle_s;
            res.aspm_energy_saved_mj += (workload.unpaced_idle_w - workload.aspm_idle_power_w) * idle_s * 1000.0;
        }
    }

    res.end_soak_skin_c = t_skin;
    res.sustained_tok_s = res.total_tokens / soak_duration_s;
    res.avg_mj_per_tok  = res.total_tokens > 0.0 ? (res.total_chip_energy_mj / res.total_tokens) : 0.0;

    // Cooldown phase: compute idle at ASPM L1.2, track skin recovery and effective RC tau
    const double t_eq_cool   = params_.ambient_c + (workload.rest_of_device_w + workload.aspm_idle_power_w) * params_.r_skin_amb_c_w;
    const double t_cool_0    = t_skin;
    const uint64_t n_cool    = (uint64_t) std::ceil(cooldown_duration_s / dt_s);
    for (uint64_t step = 0; step < n_cool; ++step) {
        const double t_now   = (double) step * dt_s;
        const double step_dt = std::min(dt_s, cooldown_duration_s - t_now);
        if (step_dt <= 0.0) {
            break;
        }
        step_rc_rk2(params_, workload.aspm_idle_power_w, workload.rest_of_device_w, step_dt, t_die, t_skin);
    }
    res.end_cooldown_skin_c = t_skin;

    if (cooldown_duration_s > 0.0 && (t_cool_0 - t_eq_cool) > 0.25 && (t_skin - t_eq_cool) > 0.05) {
        const double ratio = (t_skin - t_eq_cool) / (t_cool_0 - t_eq_cool);
        if (ratio > 0.0 && ratio < 1.0) {
            res.cooling_tau_s = -cooldown_duration_s / std::log(ratio);
        }
    }

    res.ok = true;
    return res;
}

// ---------------------------------------------------------------------------
// Concurrent Multi-Model (Voice + LLM) Resident Pool & Context-Switch Manager
// ---------------------------------------------------------------------------

htp_ext_multimodel_resident_mgr::htp_ext_multimodel_resident_mgr(
        uint64_t soc_vmem_budget_bytes,
        uint64_t enpu_vram_bytes)
    : soc_budget_(std::min<uint64_t>(soc_vmem_budget_bytes, SOC_VMEM_HARD_CAP_BYTES)),
      enpu_budget_(enpu_vram_bytes) {}

htp_ext_multimodel_resident_mgr::entry * htp_ext_multimodel_resident_mgr::find_entry(uint32_t model_id) {
    for (auto & e : models_) {
        if (e.spec.model_id == model_id) {
            return &e;
        }
    }
    return nullptr;
}

const htp_ext_multimodel_resident_mgr::entry * htp_ext_multimodel_resident_mgr::find_entry(uint32_t model_id) const {
    for (const auto & e : models_) {
        if (e.spec.model_id == model_id) {
            return &e;
        }
    }
    return nullptr;
}

bool htp_ext_multimodel_resident_mgr::register_model(const htp_ext_model_spec & spec) {
    if (spec.weight_bytes == 0 ||
        spec.kv_reserve_bytes > std::numeric_limits<uint64_t>::max() - spec.weight_bytes ||
        !std::isfinite(spec.pcie_dma_gbps) || spec.pcie_dma_gbps <= 0.0 ||
        !std::isfinite(spec.ddr_load_gbps) || spec.ddr_load_gbps <= 0.0 ||
        !std::isfinite(spec.load_power_w)  || spec.load_power_w  <  0.0) {
        return false;
    }
    if (find_entry(spec.model_id) != nullptr) {
        return false;
    }
    entry e{};
    e.spec      = spec;
    e.footprint = spec.weight_bytes + spec.kv_reserve_bytes;
    e.tier      = HTP_EXT_TIER_UNLOADED;
    models_.push_back(e);
    return true;
}

void htp_ext_multimodel_resident_mgr::set_enpu_online(bool online) {
    enpu_online_ = online;
    if (!online) {
        for (auto & e : models_) {
            if (e.tier == HTP_EXT_TIER_EXT_NPU) {
                e.tier = HTP_EXT_TIER_UNLOADED;
            }
        }
        enpu_used_ = 0;
    }
}

void htp_ext_multimodel_resident_mgr::reset() {
    for (auto & e : models_) {
        e.tier      = HTP_EXT_TIER_UNLOADED;
        e.last_used = 0;
    }
    soc_used_   = 0;
    enpu_used_  = 0;
    clock_tick_ = 0;
    stats_      = {};
}

htp_ext_model_tier htp_ext_multimodel_resident_mgr::model_tier(uint32_t model_id) const {
    const entry * e = find_entry(model_id);
    return e ? e->tier : HTP_EXT_TIER_UNLOADED;
}

bool htp_ext_multimodel_resident_mgr::evict_one_from_tier(htp_ext_model_tier tier, uint32_t exclude_id) {
    entry * victim = nullptr;
    for (auto & e : models_) {
        if (e.tier != tier || e.spec.model_id == exclude_id) {
            continue;
        }
        if (e.spec.priority == HTP_EXT_MODEL_PINNED_REALTIME) {
            stats_.n_pinned_protections++;
            continue;
        }
        // Evict lowest priority (highest enum value) first, then oldest LRU timestamp
        if (!victim ||
            (int) e.spec.priority > (int) victim->spec.priority ||
            (e.spec.priority == victim->spec.priority && e.last_used < victim->last_used)) {
            victim = &e;
        }
    }
    if (!victim) {
        return false;
    }
    if (tier == HTP_EXT_TIER_SOC_HTP0) {
        soc_used_ -= std::min(soc_used_, victim->footprint);
    } else if (tier == HTP_EXT_TIER_EXT_NPU) {
        enpu_used_ -= std::min(enpu_used_, victim->footprint);
    }
    victim->tier = HTP_EXT_TIER_UNLOADED;
    stats_.n_evictions++;
    return true;
}

htp_ext_model_activate_res htp_ext_multimodel_resident_mgr::activate(uint32_t model_id) {
    htp_ext_model_activate_res res{};
    stats_.n_activations++;
    clock_tick_++;

    entry * e = find_entry(model_id);
    if (!e) {
        stats_.n_oom_rejects++;
        res.soc_used_bytes  = soc_used_;
        res.enpu_used_bytes = enpu_used_;
        return res;
    }

    // Fast path: already resident on an active tier
    if (e->tier == HTP_EXT_TIER_SOC_HTP0 || (e->tier == HTP_EXT_TIER_EXT_NPU && enpu_online_)) {
        e->last_used        = clock_tick_;
        stats_.n_hits++;
        res.ok              = true;
        res.tier            = e->tier;
        res.was_hit         = true;
        res.soc_used_bytes  = soc_used_;
        res.enpu_used_bytes = enpu_used_;
        res.vmem_cap_respected = (soc_used_ <= soc_budget_);
        return res;
    }

    auto try_place_soc = [&]() -> bool {
        if (e->footprint > soc_budget_) {
            return false;
        }
        // Check if non-pinned capacity on SoC can be reclaimed to fit without touching pinned models
        uint64_t pinned_soc = 0;
        for (const auto & m : models_) {
            if (m.tier == HTP_EXT_TIER_SOC_HTP0 && m.spec.priority == HTP_EXT_MODEL_PINNED_REALTIME) {
                pinned_soc += m.footprint;
            }
        }
        if (pinned_soc + e->footprint > soc_budget_) {
            if (pinned_soc > 0) {
                stats_.n_pinned_protections++;
            }
            return false;
        }
        while (soc_used_ + e->footprint > soc_budget_) {
            if (!evict_one_from_tier(HTP_EXT_TIER_SOC_HTP0, model_id)) {
                return false;
            }
            res.evicted_count++;
        }
        e->tier      = HTP_EXT_TIER_SOC_HTP0;
        e->last_used = clock_tick_;
        soc_used_   += e->footprint;
        if (soc_used_ > stats_.peak_soc_bytes) {
            stats_.peak_soc_bytes = soc_used_;
        }
        const double load_s   = (double) e->spec.weight_bytes / (e->spec.ddr_load_gbps * 1e9);
        res.switch_latency_ms = load_s * 1e3;
        res.switch_energy_mj  = load_s * e->spec.load_power_w * 1e3;
        return true;
    };

    auto try_place_enpu = [&]() -> bool {
        if (!enpu_online_ || e->footprint > enpu_budget_) {
            return false;
        }
        while (enpu_used_ + e->footprint > enpu_budget_) {
            if (!evict_one_from_tier(HTP_EXT_TIER_EXT_NPU, model_id)) {
                return false;
            }
            res.evicted_count++;
        }
        e->tier      = HTP_EXT_TIER_EXT_NPU;
        e->last_used = clock_tick_;
        enpu_used_  += e->footprint;
        if (enpu_used_ > stats_.peak_enpu_bytes) {
            stats_.peak_enpu_bytes = enpu_used_;
        }
        const double load_s   = (double) e->spec.weight_bytes / (e->spec.pcie_dma_gbps * 1e9);
        res.switch_latency_ms = load_s * 1e3;
        res.switch_energy_mj  = load_s * e->spec.load_power_w * 1e3;
        return true;
    };

    bool placed = false;
    if (e->spec.priority == HTP_EXT_MODEL_PINNED_REALTIME) {
        placed = try_place_soc();
    } else if (enpu_online_) {
        // Place large / background models on discrete eNPU to preserve SoC headroom for pinned voice
        if (soc_used_ + e->footprint <= soc_budget_ && e->spec.priority == HTP_EXT_MODEL_INTERACTIVE_LLM &&
            e->footprint <= (1280ULL * 1024 * 1024)) {
            placed = try_place_soc();
        }
        if (!placed) {
            placed = try_place_enpu();
        }
        if (!placed) {
            placed = try_place_soc();
        }
    } else {
        placed = try_place_soc();
    }

    res.soc_used_bytes     = soc_used_;
    res.enpu_used_bytes    = enpu_used_;
    res.vmem_cap_respected = (soc_used_ <= soc_budget_);
    if (!placed) {
        stats_.n_oom_rejects++;
        res.ok   = false;
        res.tier = HTP_EXT_TIER_UNLOADED;
        return res;
    }

    stats_.n_cold_loads++;
    stats_.total_switch_lat_ms    += res.switch_latency_ms;
    stats_.total_switch_energy_mj += res.switch_energy_mj;
    res.ok   = true;
    res.tier = e->tier;
    return res;
}

// ---------------------------------------------------------------------------
// Pipelined Speculative Draft-on-SoC / Verify-on-eNPU Controller
// ---------------------------------------------------------------------------

htp_ext_spec_disagg_controller::htp_ext_spec_disagg_controller(const htp_ext_spec_disagg_config & cfg)
    : cfg_(cfg) {
    if (cfg_.max_gamma == 0) {
        cfg_.max_gamma = 1;
    } else if (cfg_.max_gamma > 8) {
        cfg_.max_gamma = 8;
    }
    if (cfg_.soc_vmem_budget_bytes > SOC_VMEM_HARD_CAP_BYTES) {
        cfg_.soc_vmem_budget_bytes = SOC_VMEM_HARD_CAP_BYTES;
    }
    if (!std::isfinite(cfg_.alpha_ema_beta) || cfg_.alpha_ema_beta <= 0.0 || cfg_.alpha_ema_beta > 1.0) {
        cfg_.alpha_ema_beta = 0.25;
    }
    if (!std::isfinite(cfg_.initial_alpha) || cfg_.initial_alpha < 0.0 || cfg_.initial_alpha > 1.0) {
        cfg_.initial_alpha = 0.70;
    }
    alpha_ema_ = cfg_.initial_alpha;
}

void htp_ext_spec_disagg_controller::set_enpu_online(bool online) {
    enpu_online_ = online;
    if (online) {
        // Re-sync eNPU KV position with SoC timeline on link recovery
        enpu_kv_pos_ = soc_kv_pos_;
    }
}

void htp_ext_spec_disagg_controller::set_soc_power_budget_w(double budget_w) {
    if (std::isfinite(budget_w) && budget_w > 0.0) {
        cfg_.soc_power_budget_w = budget_w;
    }
}

void htp_ext_spec_disagg_controller::reset() {
    alpha_ema_   = cfg_.initial_alpha;
    enpu_online_ = true;
    soc_kv_pos_  = 0;
    enpu_kv_pos_ = 0;
    stats_       = {};
}

double htp_ext_spec_disagg_controller::expected_tokens_for(double alpha, uint32_t gamma) {
    if (gamma == 0) {
        return 1.0;
    }
    const double a = std::max(0.0, std::min(1.0, alpha));
    if (1.0 - a < 1e-6) {
        return (double) (gamma + 1u);
    }
    return (1.0 - std::pow(a, (double) (gamma + 1u))) / (1.0 - a);
}

void htp_ext_spec_disagg_controller::eval_candidate(
        uint32_t gamma, double alpha,
        double & round_ms, double & round_mj,
        double & soc_avg_w, double & tpot_ms,
        double & mj_per_tok, double & exp_acc) const {
    exp_acc = expected_tokens_for(alpha, gamma);
    const double draft_ms  = (double) gamma * cfg_.soc_draft_tok_ms;
    const double xfer_ms   = (gamma > 0) ? (cfg_.pcie_handoff_base_ms + (double) gamma * cfg_.pcie_handoff_per_tok_ms) : 0.0;
    const double verify_ms = cfg_.enpu_verify_base_ms + (double) gamma * cfg_.enpu_verify_per_tok_ms;

    round_ms = draft_ms + xfer_ms + verify_ms;
    const double soc_mj  = draft_ms * cfg_.soc_draft_power_w + (xfer_ms + verify_ms) * cfg_.soc_idle_aspm_w;
    const double pcie_mj = xfer_ms * cfg_.pcie_power_w;
    const double enpu_mj = verify_ms * cfg_.enpu_verify_power_w;
    round_mj   = soc_mj + pcie_mj + enpu_mj;
    soc_avg_w  = (round_ms > 0.0) ? (soc_mj / round_ms) : 0.0;
    tpot_ms    = round_ms / exp_acc;
    mj_per_tok = round_mj / exp_acc;
}

htp_ext_spec_disagg_plan htp_ext_spec_disagg_controller::select_gamma() const {
    htp_ext_spec_disagg_plan best{};

    // Validate SoC hard 3.60 GiB vmem cap (pinned voice + draft model)
    const bool overflow = cfg_.soc_draft_model_bytes > std::numeric_limits<uint64_t>::max() - cfg_.soc_pinned_voice_bytes;
    const uint64_t soc_needed = overflow ? std::numeric_limits<uint64_t>::max()
                                         : (cfg_.soc_pinned_voice_bytes + cfg_.soc_draft_model_bytes);
    best.vmem_cap_respected = (soc_needed <= cfg_.soc_vmem_budget_bytes);

    double b_ms = 0.0, b_mj = 0.0, b_soc_w = 0.0, b_tpot = 0.0, b_mj_tok = 0.0, b_acc = 1.0;
    eval_candidate(0, alpha_ema_, b_ms, b_mj, b_soc_w, b_tpot, b_mj_tok, b_acc);
    best.baseline_mj_per_tok = b_mj_tok;

    if (!enpu_online_) {
        // PCIe AER / link-down failover: standalone SoC decode
        const double eff_power_w = std::min(cfg_.soc_standalone_power_w, cfg_.soc_power_budget_w);
        const double slow_scale  = (eff_power_w > 0.0) ? (cfg_.soc_standalone_power_w / eff_power_w) : 1.0;
        best.ok                   = best.vmem_cap_respected;
        best.soc_standalone       = true;
        best.gamma                = 0;
        best.expected_accepted    = 1.0;
        best.est_tpot_ms          = cfg_.soc_standalone_tok_ms * slow_scale;
        best.est_soc_avg_power_w  = eff_power_w;
        best.est_total_mj_per_tok = best.est_tpot_ms * eff_power_w;
        return best;
    }

    // If SoC vmem cap cannot host draft alongside pinned voice, run target-only gamma=0 on eNPU
    const uint32_t max_g = best.vmem_cap_respected ? cfg_.max_gamma : 0u;
    bool have_feasible = false;
    double best_score  = std::numeric_limits<double>::infinity();

    for (uint32_t g = 0; g <= max_g; ++g) {
        double r_ms = 0.0, r_mj = 0.0, s_w = 0.0, tpot = 0.0, mj_tok = 0.0, acc = 1.0;
        eval_candidate(g, alpha_ema_, r_ms, r_mj, s_w, tpot, mj_tok, acc);
        const bool power_ok = (s_w <= cfg_.soc_power_budget_w + 1e-9);
        const bool slo_ok   = (tpot <= cfg_.tpot_slo_ms + 1e-9);
        if (power_ok && slo_ok) {
            if (!have_feasible || mj_tok < best_score - 1e-9) {
                have_feasible             = true;
                best_score                = mj_tok;
                best.ok                   = true;
                best.gamma                = g;
                best.expected_accepted    = acc;
                best.est_tpot_ms          = tpot;
                best.est_total_mj_per_tok = mj_tok;
                best.est_soc_avg_power_w  = s_w;
            }
        }
    }

    if (!have_feasible) {
        // Fallback: minimize total mJ/token among power-respecting candidates (or gamma=0)
        for (uint32_t g = 0; g <= max_g; ++g) {
            double r_ms = 0.0, r_mj = 0.0, s_w = 0.0, tpot = 0.0, mj_tok = 0.0, acc = 1.0;
            eval_candidate(g, alpha_ema_, r_ms, r_mj, s_w, tpot, mj_tok, acc);
            if (g == 0 || (s_w <= cfg_.soc_power_budget_w + 1e-9 && mj_tok < best_score)) {
                best_score                = mj_tok;
                best.ok                   = true;
                best.gamma                = g;
                best.expected_accepted    = acc;
                best.est_tpot_ms          = tpot;
                best.est_total_mj_per_tok = mj_tok;
                best.est_soc_avg_power_w  = s_w;
            }
        }
    }

    return best;
}

htp_ext_spec_disagg_step_res htp_ext_spec_disagg_controller::execute_round(
        const std::vector<int32_t> & draft_tokens,
        const std::vector<float> &   draft_logits,
        const std::vector<int32_t> & target_tokens,
        const std::vector<float> &   target_logits) {
    htp_ext_spec_disagg_step_res res{};
    stats_.n_rounds++;

    auto has_nonfinite = [](const std::vector<float> & v) -> bool {
        for (float x : v) {
            if (!std::isfinite(x)) {
                return true;
            }
        }
        return false;
    };

    // Fail-closed NaN/Inf logit quarantine: do not advance or corrupt either KV sequence position
    if (has_nonfinite(draft_logits) || has_nonfinite(target_logits)) {
        stats_.n_nan_aborts++;
        res.ok          = false;
        res.nan_aborted = true;
        res.soc_kv_pos  = soc_kv_pos_;
        res.enpu_kv_pos = enpu_kv_pos_;
        return res;
    }

    const uint32_t gamma = (uint32_t) draft_tokens.size();
    if (!enpu_online_) {
        // Standalone SoC single-token step
        if (target_tokens.empty()) {
            res.soc_kv_pos  = soc_kv_pos_;
            res.enpu_kv_pos = enpu_kv_pos_;
            return res;
        }
        const double eff_w = std::min(cfg_.soc_standalone_power_w, cfg_.soc_power_budget_w);
        const double ms    = cfg_.soc_standalone_tok_ms * ((eff_w > 0.0) ? (cfg_.soc_standalone_power_w / eff_w) : 1.0);
        const double mj    = ms * eff_w;
        soc_kv_pos_       += 1;
        stats_.n_standalone_rounds++;
        stats_.total_accepted    += 1;
        stats_.total_latency_ms  += ms;
        stats_.total_energy_mj   += mj;
        stats_.baseline_energy_mj += mj;

        res.ok              = true;
        res.soc_standalone  = true;
        res.accepted_tokens = 1;
        res.soc_kv_pos      = soc_kv_pos_;
        res.enpu_kv_pos     = enpu_kv_pos_;
        res.step_latency_ms = ms;
        res.step_energy_mj  = mj;
        res.step_mj_per_tok = mj;
        return res;
    }

    // Require gamma + 1 verified target tokens (draft verification + bonus/correction token)
    if (gamma > cfg_.max_gamma || target_tokens.size() < (size_t) gamma + 1u) {
        res.soc_kv_pos  = soc_kv_pos_;
        res.enpu_kv_pos = enpu_kv_pos_;
        return res;
    }

    uint32_t matched = 0;
    while (matched < gamma && draft_tokens[matched] == target_tokens[matched]) {
        matched++;
    }
    const uint32_t accepted = matched + 1u; // matched draft prefix + 1 verified/bonus token
    const uint32_t rollback = gamma - matched;

    // Speculatively advance SoC KV by gamma, then apply exact rollback and commit accepted tokens on both sides
    const uint64_t next_pos = soc_kv_pos_ + (uint64_t) accepted;
    soc_kv_pos_             = next_pos;
    enpu_kv_pos_            = next_pos;

    double obs_alpha = alpha_ema_;
    if (gamma > 0) {
        obs_alpha  = (double) matched / (double) gamma;
        alpha_ema_ = (1.0 - cfg_.alpha_ema_beta) * alpha_ema_ + cfg_.alpha_ema_beta * obs_alpha;
        stats_.n_spec_rounds++;
    }

    double r_ms = 0.0, r_mj = 0.0, s_w = 0.0, tpot = 0.0, mj_tok_est = 0.0, exp_acc = 1.0;
    eval_candidate(gamma, alpha_ema_, r_ms, r_mj, s_w, tpot, mj_tok_est, exp_acc);
    double b_ms = 0.0, b_mj = 0.0, b_sw = 0.0, b_tpot = 0.0, b_mjt = 0.0, b_acc = 1.0;
    eval_candidate(0, alpha_ema_, b_ms, b_mj, b_sw, b_tpot, b_mjt, b_acc);

    stats_.total_drafted      += gamma;
    stats_.total_accepted     += accepted;
    stats_.total_rollbacks    += rollback;
    stats_.total_latency_ms   += r_ms;
    stats_.total_energy_mj    += r_mj;
    stats_.baseline_energy_mj += b_mj * (double) accepted;

    res.ok                 = true;
    res.drafted            = gamma;
    res.matched_draft      = matched;
    res.accepted_tokens    = accepted;
    res.kv_rollback_tokens = rollback;
    res.soc_kv_pos         = soc_kv_pos_;
    res.enpu_kv_pos        = enpu_kv_pos_;
    res.observed_alpha     = obs_alpha;
    res.step_latency_ms    = r_ms;
    res.step_energy_mj     = r_mj;
    res.step_mj_per_tok    = r_mj / (double) accepted;
    return res;
}

// --- Dynamic PCIe link speed/width & ASPM L1.2 mJ/token governor ---

htp_ext_pcie_link_mj_governor::htp_ext_pcie_link_mj_governor(const htp_ext_pcie_link_config & cfg)
    : cfg_(cfg) {
    reset();
}

void htp_ext_pcie_link_mj_governor::reset() {
    state_             = HTP_EXT_PCIE_GEN5_X4;
    max_healthy_state_ = HTP_EXT_PCIE_GEN5_X4;
    dwell_ms_          = cfg_.min_dwell_ms;
    aer_corr_accum_    = 0;
    aer_fatal_accum_   = 0;
    stats_             = htp_ext_pcie_link_stats{};
}

void htp_ext_pcie_link_mj_governor::recover_link() {
    max_healthy_state_ = HTP_EXT_PCIE_GEN5_X4;
    state_             = HTP_EXT_PCIE_GEN4_X4;
    dwell_ms_          = cfg_.min_dwell_ms;
    aer_corr_accum_    = 0;
    aer_fatal_accum_   = 0;
}

htp_ext_pcie_link_mode htp_ext_pcie_link_mj_governor::pick_target_state(
        const htp_ext_pcie_link_step_req & req) const {
    if (max_healthy_state_ == HTP_EXT_PCIE_OFFLINE_SOC) {
        return HTP_EXT_PCIE_OFFLINE_SOC;
    }
    if (req.phase == HTP_EXT_PHASE_VOICE_ONLY_IDLE && req.payload_bytes == 0) {
        return HTP_EXT_PCIE_ASPM_L1_2;
    }

    // Power cap from Orion skin temp and SoC rail headroom: link PHY gets at most ~45% of rail budget
    // under busy/thermal regimes, or full link when quiet/cool.
    double link_cap_w = cfg_.phy_power_w[HTP_EXT_PCIE_GEN5_X4];
    if (req.phase == HTP_EXT_PHASE_THERMAL_THROTTLE || req.skin_temp_c >= cfg_.skin_hard_limit_c ||
        req.soc_power_budget_w <= 0.90) {
        link_cap_w = 0.40;
    } else if (req.skin_temp_c >= cfg_.skin_soft_limit_c || req.soc_power_budget_w <= 1.50) {
        link_cap_w = 0.90;
    }

    // Choose lowest-power active state (highest enum index 3..0) that meets both transfer-time SLO and power cap
    const double max_xfer_ms = std::max(0.05, req.step_duration_ms * cfg_.max_transfer_frac);
    const int min_idx = (int) max_healthy_state_; // smaller index = faster/higher power

    // For prefill burst with large payload, scan from lowest power upward to find minimum-energy state meeting SLO
    htp_ext_pcie_link_mode best = HTP_EXT_PCIE_GEN3_X1;
    bool found = false;
    for (int idx = (int) HTP_EXT_PCIE_GEN3_X1; idx >= min_idx; --idx) {
        const double bw = cfg_.bw_gbps[idx];
        const double pw = cfg_.phy_power_w[idx];
        if (bw <= 0.0 || pw > link_cap_w + 1e-9) {
            continue;
        }
        // bytes / (GB/s * 1e6 bytes/ms)
        const double xfer_ms = (double) req.payload_bytes / (bw * 1e6);
        if (xfer_ms <= max_xfer_ms) {
            best  = (htp_ext_pcie_link_mode) idx;
            found = true;
            break;
        }
    }
    if (!found) {
        // Pick fastest state permitted by power cap & healthy ceiling
        for (int idx = min_idx; idx <= (int) HTP_EXT_PCIE_GEN3_X1; ++idx) {
            if (cfg_.phy_power_w[idx] <= link_cap_w + 1e-9) {
                best  = (htp_ext_pcie_link_mode) idx;
                found = true;
                break;
            }
        }
        if (!found) {
            best = HTP_EXT_PCIE_GEN3_X1;
        }
    }
    // Enforce healthy ceiling (never exceed max_healthy_state_)
    if ((int) best < (int) max_healthy_state_) {
        best = max_healthy_state_;
    }
    return best;
}

htp_ext_pcie_link_step_res htp_ext_pcie_link_mj_governor::step(const htp_ext_pcie_link_step_req & req) {
    htp_ext_pcie_link_step_res res;

    // Fail-closed telemetry validation
    if (!std::isfinite(req.step_duration_ms) || req.step_duration_ms <= 0.0 ||
        !std::isfinite(req.skin_temp_c) || req.skin_temp_c < -40.0 || req.skin_temp_c > 150.0 ||
        !std::isfinite(req.soc_power_budget_w) || req.soc_power_budget_w <= 0.0) {
        stats_.n_invalid_rejects++;
        res.ok                = false;
        res.invalid_telemetry = true;
        res.state             = state_;
        return res;
    }

    stats_.n_steps++;

    // Process PCIe AER fault deltas (progressive lane-width degrade -> standalone SoC failover)
    bool aer_triggered = false;
    aer_fatal_accum_ += req.aer_fatal_delta;
    aer_corr_accum_  += req.aer_correctable_delta;

    if (aer_fatal_accum_ >= cfg_.aer_fatal_offline_thresh) {
        if (max_healthy_state_ != HTP_EXT_PCIE_OFFLINE_SOC) {
            stats_.n_soc_failovers++;
            aer_triggered = true;
        }
        max_healthy_state_ = HTP_EXT_PCIE_OFFLINE_SOC;
        state_             = HTP_EXT_PCIE_OFFLINE_SOC;
        dwell_ms_          = 0.0;
    } else if (req.aer_correctable_delta > 0 && aer_corr_accum_ >= cfg_.aer_corr_degrade_thresh) {
        aer_corr_accum_ = 0;
        if (max_healthy_state_ == HTP_EXT_PCIE_GEN5_X4) {
            max_healthy_state_ = HTP_EXT_PCIE_GEN4_X2;
            stats_.n_aer_degrades++;
            aer_triggered = true;
        } else if (max_healthy_state_ == HTP_EXT_PCIE_GEN4_X4 || max_healthy_state_ == HTP_EXT_PCIE_GEN4_X2) {
            max_healthy_state_ = HTP_EXT_PCIE_GEN3_X1;
            stats_.n_aer_degrades++;
            aer_triggered = true;
        } else if (max_healthy_state_ == HTP_EXT_PCIE_GEN3_X1) {
            max_healthy_state_ = HTP_EXT_PCIE_OFFLINE_SOC;
            state_             = HTP_EXT_PCIE_OFFLINE_SOC;
            stats_.n_soc_failovers++;
            aer_triggered = true;
        }
    }

    const double base_pw = cfg_.phy_power_w[HTP_EXT_PCIE_GEN5_X4];
    const double base_mj = base_pw * req.step_duration_ms;

    if (max_healthy_state_ == HTP_EXT_PCIE_OFFLINE_SOC) {
        res.ok                      = true;
        res.degraded_by_aer         = aer_triggered;
        res.soc_standalone          = true;
        res.state                   = HTP_EXT_PCIE_OFFLINE_SOC;
        res.eff_bw_gbps             = 0.0;
        res.transfer_ms             = 0.0;
        res.retrain_ms              = 0.0;
        res.link_power_w            = 0.0;
        res.link_energy_mj          = 0.0;
        res.baseline_link_energy_mj = base_mj;
        res.link_mj_per_tok         = 0.0;
        res.baseline_link_mj_per_tok = (req.tokens_produced > 0) ? (base_mj / (double) req.tokens_produced) : base_mj;
        res.energy_saved_pct        = (base_mj > 0.0) ? 100.0 : 0.0;
        stats_.total_tokens           += req.tokens_produced;
        stats_.baseline_link_energy_mj += base_mj;
        return res;
    }

    const htp_ext_pcie_link_mode target = pick_target_state(req);

    // Thermal hard-limit, AER degrade, or waking from L1.2 bypasses dwell hysteresis;
    // normal phase transitions respect min_dwell_ms to avoid retrain-storm flapping.
    const bool urgent_down = ((int) state_ < (int) max_healthy_state_) ||
                             (req.skin_temp_c >= cfg_.skin_hard_limit_c && (int) target > (int) state_);
    const bool urgent_wake = (state_ == HTP_EXT_PCIE_ASPM_L1_2 && target != HTP_EXT_PCIE_ASPM_L1_2);

    bool retrained = false;
    double retrain_ms = 0.0;
    double retrain_mj = 0.0;

    if (target != state_) {
        if (urgent_down || urgent_wake || dwell_ms_ >= cfg_.min_dwell_ms) {
            state_      = target;
            dwell_ms_   = req.step_duration_ms;
            retrained   = true;
            retrain_ms  = cfg_.retrain_latency_ms;
            retrain_mj  = cfg_.retrain_energy_mj;
            stats_.n_retrains++;
            stats_.total_retrain_ms += retrain_ms;
        } else {
            dwell_ms_ += req.step_duration_ms;
            stats_.n_hysteresis_holds++;
        }
    } else {
        dwell_ms_ += req.step_duration_ms;
    }

    const int sidx         = (int) state_;
    const double eff_bw    = cfg_.bw_gbps[sidx];
    const double link_pw   = cfg_.phy_power_w[sidx];
    const double xfer_ms   = (eff_bw > 0.0) ? ((double) req.payload_bytes / (eff_bw * 1e6)) : 0.0;
    const double link_mj   = link_pw * req.step_duration_ms + retrain_mj;
    const double denom_tok = (req.tokens_produced > 0) ? (double) req.tokens_produced : 1.0;

    stats_.total_tokens            += req.tokens_produced;
    stats_.total_link_energy_mj    += link_mj;
    stats_.baseline_link_energy_mj += base_mj;

    res.ok                       = true;
    res.retrained                = retrained;
    res.degraded_by_aer          = aer_triggered;
    res.soc_standalone           = false;
    res.state                    = state_;
    res.eff_bw_gbps              = eff_bw;
    res.transfer_ms              = xfer_ms;
    res.retrain_ms               = retrain_ms;
    res.link_power_w             = link_pw;
    res.link_energy_mj           = link_mj;
    res.baseline_link_energy_mj  = base_mj;
    res.link_mj_per_tok          = link_mj / denom_tok;
    res.baseline_link_mj_per_tok = base_mj / denom_tok;
    res.energy_saved_pct         = (base_mj > 0.0) ? (100.0 * (base_mj - link_mj) / base_mj) : 0.0;
    return res;
}

// ============================================================================
// Orion hardware-up thermal/battery capacity broker & 4-tier priority preemption
// ============================================================================

htp_ext_thermal_capacity_broker::htp_ext_thermal_capacity_broker(uint64_t soc_vmem_cap_bytes)
    : soc_vmem_cap_bytes_(std::min<uint64_t>(soc_vmem_cap_bytes, SOC_VMEM_HARD_CAP_BYTES)) {
    if (soc_vmem_cap_bytes_ == 0) {
        soc_vmem_cap_bytes_ = SOC_VMEM_HARD_CAP_BYTES;
    }
}

void htp_ext_thermal_capacity_broker::reset() {
    tel_            = htp_ext_capacity_telemetry{};
    leases_.clear();
    next_seq_       = 1;
    last_preempted_ = 0;
    stats_          = htp_ext_capacity_broker_stats{};
}

double htp_ext_thermal_capacity_broker::compute_soc_budget_w(const htp_ext_capacity_telemetry & tel, double & pacing_scale) const {
    const double raw_headroom = std::max(0.35, tel.chassis_sustained_w - tel.rest_of_device_w);
    const double soft_start   = tel.skin_limit_c - 3.0;
    double thermal_scale = 1.0;
    if (tel.skin_temp_c >= tel.skin_limit_c) {
        thermal_scale = 0.25;
    } else if (tel.skin_temp_c > soft_start) {
        const double frac = (tel.skin_temp_c - soft_start) / 3.0;
        thermal_scale = 1.0 - 0.75 * frac;
    }
    double batt_scale = 1.0;
    if (!tel.is_charging && tel.battery_soc_pct < 20.0) {
        batt_scale = (tel.battery_soc_pct < 10.0) ? 0.50 : 0.75;
    }
    pacing_scale = std::min(thermal_scale, batt_scale);
    return std::max(0.35, raw_headroom * pacing_scale);
}

bool htp_ext_thermal_capacity_broker::tier3_allowed(const htp_ext_capacity_telemetry & tel, double soc_budget_w) const {
    if (tel.skin_temp_c >= tel.skin_limit_c - 2.0) {
        return false;
    }
    if (tel.is_charging) {
        return soc_budget_w >= 0.5;
    }
    return tel.battery_soc_pct >= 30.0 && tel.skin_temp_c <= tel.skin_limit_c - 4.0 && soc_budget_w >= 0.8;
}

uint64_t htp_ext_thermal_capacity_broker::used_soc_vmem() const {
    uint64_t sum = 0;
    for (const auto & l : leases_) {
        if (l.device == HTP_EXT_LEASE_SOC) sum += l.req.vmem_bytes;
    }
    return sum;
}

uint64_t htp_ext_thermal_capacity_broker::used_enpu_vram() const {
    uint64_t sum = 0;
    for (const auto & l : leases_) {
        if (l.device == HTP_EXT_LEASE_ENPU) sum += l.req.vmem_bytes;
    }
    return sum;
}

double htp_ext_thermal_capacity_broker::used_soc_power() const {
    double sum = 0.0;
    for (const auto & l : leases_) {
        if (l.device == HTP_EXT_LEASE_SOC) sum += l.granted_power_w;
    }
    return sum;
}

double htp_ext_thermal_capacity_broker::used_enpu_power() const {
    double sum = 0.0;
    for (const auto & l : leases_) {
        if (l.device == HTP_EXT_LEASE_ENPU) sum += l.granted_power_w;
    }
    return sum;
}

htp_ext_capacity_snapshot htp_ext_thermal_capacity_broker::snapshot() const {
    htp_ext_capacity_snapshot snap{};
    double pacing = 1.0;
    const double soc_budget  = compute_soc_budget_w(tel_, pacing);
    const double soc_used_w  = used_soc_power();
    const double enpu_budget = tel_.enpu_online ? tel_.enpu_power_budget_w : 0.0;
    const double enpu_used_w = used_enpu_power();
    const uint64_t soc_used_m  = used_soc_vmem();
    const uint64_t enpu_used_m = used_enpu_vram();

    snap.valid                = true;
    snap.soc_headroom_w       = std::max(0.0, soc_budget - soc_used_w);
    snap.soc_allocated_w      = soc_used_w;
    snap.enpu_headroom_w      = std::max(0.0, enpu_budget - enpu_used_w);
    snap.enpu_allocated_w     = enpu_used_w;
    snap.soc_vmem_free_bytes  = (soc_used_m <= soc_vmem_cap_bytes_) ? (soc_vmem_cap_bytes_ - soc_used_m) : 0u;
    snap.enpu_vram_free_bytes = (tel_.enpu_online && enpu_used_m <= tel_.enpu_vram_total_bytes)
                              ? (tel_.enpu_vram_total_bytes - enpu_used_m) : 0u;
    snap.pacing_scale         = pacing;
    snap.allow_tier3_async    = tier3_allowed(tel_, soc_budget);
    snap.active_workloads     = (uint32_t) leases_.size();
    snap.preempted_workloads  = last_preempted_;
    return snap;
}

void htp_ext_thermal_capacity_broker::rebalance_leases() {
    double pacing = 1.0;
    const double soc_budget  = compute_soc_budget_w(tel_, pacing);
    const double enpu_budget = tel_.enpu_online ? tel_.enpu_power_budget_w : 0.0;
    const bool allow_t3      = tier3_allowed(tel_, soc_budget);

    // Sort strictly by priority tier (TIER0 first), then oldest sequence first
    std::sort(leases_.begin(), leases_.end(), [](const active_lease & a, const active_lease & b) {
        if ((int) a.req.tier != (int) b.req.tier) return (int) a.req.tier < (int) b.req.tier;
        return a.seq < b.seq;
    });

    std::vector<active_lease> kept;
    kept.reserve(leases_.size());
    double   soc_w    = 0.0;
    double   enpu_w   = 0.0;
    uint64_t soc_mem  = 0;
    uint64_t enpu_mem = 0;
    uint32_t preempted = 0;

    for (auto l : leases_) {
        if (l.req.tier == HTP_EXT_TIER3_ASYNC_BACKGROUND && !allow_t3) {
            preempted++;
            stats_.n_preemptions++;
            continue;
        }

        // If eNPU went offline, attempt failover to SoC only if allowed and within 3.60 GiB + power budget
        if (l.device == HTP_EXT_LEASE_ENPU && !tel_.enpu_online) {
            if (l.req.allow_soc_fallback) {
                l.device = HTP_EXT_LEASE_SOC;
                stats_.n_enpu_failovers++;
            } else {
                preempted++;
                stats_.n_preemptions++;
                continue;
            }
        }

        if (l.device == HTP_EXT_LEASE_ENPU) {
            const double rem_w = enpu_budget - enpu_w;
            if (l.req.vmem_bytes > tel_.enpu_vram_total_bytes - enpu_mem || rem_w + 1e-9 < l.req.min_power_w) {
                preempted++;
                stats_.n_preemptions++;
                continue;
            }
            const double desired = (l.req.tier == HTP_EXT_TIER0_REALTIME_VOICE)
                                 ? l.req.peak_power_w
                                 : std::max(l.req.min_power_w, l.req.peak_power_w * pacing);
            l.granted_power_w = std::min(desired, rem_w);
            l.granted_tok_s   = l.req.base_tok_s * (l.granted_power_w / std::max(1e-6, l.req.peak_power_w));
            enpu_w   += l.granted_power_w;
            enpu_mem += l.req.vmem_bytes;
            kept.push_back(l);
        } else {
            // SoC HTP0 lease: enforce 3.60 GiB hard vmem cap and thermal power budget; TIER0 voice is always kept
            if (l.req.vmem_bytes > soc_vmem_cap_bytes_ - soc_mem) {
                if (l.req.tier == HTP_EXT_TIER0_REALTIME_VOICE) {
                    stats_.tier0_preemptions++;
                }
                preempted++;
                stats_.n_preemptions++;
                continue;
            }
            const double rem_w = soc_budget - soc_w;
            if (l.req.tier == HTP_EXT_TIER0_REALTIME_VOICE) {
                l.granted_power_w = std::min(l.req.peak_power_w, std::max(l.req.min_power_w, rem_w));
                l.granted_tok_s   = l.req.base_tok_s;
                soc_w   += l.granted_power_w;
                soc_mem += l.req.vmem_bytes;
                kept.push_back(l);
            } else if (rem_w + 1e-9 >= l.req.min_power_w) {
                const double desired = std::max(l.req.min_power_w, l.req.peak_power_w * pacing);
                l.granted_power_w = std::min(desired, rem_w);
                l.granted_tok_s   = l.req.base_tok_s * (l.granted_power_w / std::max(1e-6, l.req.peak_power_w));
                soc_w   += l.granted_power_w;
                soc_mem += l.req.vmem_bytes;
                kept.push_back(l);
            } else {
                preempted++;
                stats_.n_preemptions++;
            }
        }
    }

    leases_.swap(kept);
    last_preempted_ = preempted;
    if (soc_mem > stats_.peak_soc_vmem_bytes) {
        stats_.peak_soc_vmem_bytes = soc_mem;
    }
}

htp_ext_capacity_snapshot htp_ext_thermal_capacity_broker::update_telemetry(const htp_ext_capacity_telemetry & tel) {
    htp_ext_capacity_snapshot bad{};
    if (!std::isfinite(tel.chassis_sustained_w) || tel.chassis_sustained_w <= 0.0 ||
        !std::isfinite(tel.rest_of_device_w)    || tel.rest_of_device_w < 0.0 ||
        !std::isfinite(tel.skin_temp_c)         || tel.skin_temp_c < -20.0 || tel.skin_temp_c > 125.0 ||
        !std::isfinite(tel.skin_limit_c)        || tel.skin_limit_c <= 20.0 ||
        !std::isfinite(tel.battery_soc_pct)     || tel.battery_soc_pct < 0.0 || tel.battery_soc_pct > 100.0 ||
        !std::isfinite(tel.enpu_power_budget_w) || tel.enpu_power_budget_w < 0.0 ||
        !std::isfinite(tel.pcie_bw_gbps)        || tel.pcie_bw_gbps < 0.0) {
        stats_.n_invalid_telemetry++;
        bad.valid = false;
        return bad;
    }

    tel_ = tel;
    stats_.n_telemetry_updates++;
    rebalance_leases();
    return snapshot();
}

htp_ext_workload_grant htp_ext_thermal_capacity_broker::submit_workload(const htp_ext_workload_req & req) {
    htp_ext_workload_grant g{};
    if (req.workload_id == 0 ||
        !std::isfinite(req.min_power_w) || req.min_power_w <= 0.0 ||
        !std::isfinite(req.peak_power_w) || req.peak_power_w < req.min_power_w ||
        !std::isfinite(req.base_tok_s) || req.base_tok_s < 0.0 ||
        !std::isfinite(req.mj_per_tok) || req.mj_per_tok < 0.0 ||
        is_active(req.workload_id)) {
        stats_.n_rejects++;
        return g;
    }

    double pacing = 1.0;
    const double soc_budget = compute_soc_budget_w(tel_, pacing);
    if (req.tier == HTP_EXT_TIER3_ASYNC_BACKGROUND && !tier3_allowed(tel_, soc_budget)) {
        stats_.n_rejects++;
        return g;
    }

    // Decide target device: prefer_enpu if online & VRAM can hold it, else SoC if fallback allowed
    htp_ext_lease_device dev = HTP_EXT_LEASE_SOC;
    if (req.prefer_enpu && tel_.enpu_online && req.vmem_bytes <= tel_.enpu_vram_total_bytes) {
        dev = HTP_EXT_LEASE_ENPU;
    } else if (!req.allow_soc_fallback) {
        stats_.n_rejects++;
        return g;
    } else if (req.vmem_bytes > soc_vmem_cap_bytes_) {
        g.vmem_cap_ok = false;
        stats_.n_rejects++;
        return g;
    }

    // Verify whether higher-or-equal priority leases on the same device leave enough vmem and power
    uint64_t hi_vmem  = 0;
    double   hi_power = 0.0;
    for (const auto & l : leases_) {
        if (l.device == dev && (int) l.req.tier <= (int) req.tier) {
            hi_vmem  += l.req.vmem_bytes;
            hi_power += l.granted_power_w;
        }
    }
    const uint64_t dev_vmem_cap = (dev == HTP_EXT_LEASE_ENPU) ? tel_.enpu_vram_total_bytes : soc_vmem_cap_bytes_;
    const double   dev_pwr_cap  = (dev == HTP_EXT_LEASE_ENPU) ? tel_.enpu_power_budget_w   : soc_budget;
    if (req.vmem_bytes > dev_vmem_cap - hi_vmem) {
        g.vmem_cap_ok = (dev == HTP_EXT_LEASE_ENPU);
        stats_.n_rejects++;
        return g;
    }
    if (req.tier != HTP_EXT_TIER0_REALTIME_VOICE && hi_power + req.min_power_w > dev_pwr_cap + 1e-9) {
        stats_.n_rejects++;
        return g;
    }

    active_lease nl{};
    nl.req    = req;
    nl.device = dev;
    nl.seq    = next_seq_++;
    leases_.push_back(nl);

    const uint64_t pre_before = stats_.n_preemptions;
    rebalance_leases();

    for (const auto & l : leases_) {
        if (l.req.workload_id == req.workload_id) {
            g.admitted        = true;
            g.device          = l.device;
            g.granted_power_w = l.granted_power_w;
            g.granted_tok_s   = l.granted_tok_s;
            g.paced           = (l.granted_power_w + 1e-6 < l.req.peak_power_w);
            g.preempted_count = (uint32_t) (stats_.n_preemptions - pre_before);
            g.vmem_cap_ok     = (used_soc_vmem() <= soc_vmem_cap_bytes_);
            stats_.n_admissions++;
            return g;
        }
    }

    stats_.n_rejects++;
    return g;
}

bool htp_ext_thermal_capacity_broker::release_workload(uint32_t workload_id) {
    for (auto it = leases_.begin(); it != leases_.end(); ++it) {
        if (it->req.workload_id == workload_id) {
            leases_.erase(it);
            rebalance_leases();
            return true;
        }
    }
    return false;
}

bool htp_ext_thermal_capacity_broker::is_active(uint32_t workload_id) const {
    for (const auto & l : leases_) {
        if (l.req.workload_id == workload_id) return true;
    }
    return false;
}

htp_ext_lease_device htp_ext_thermal_capacity_broker::workload_device(uint32_t workload_id) const {
    for (const auto & l : leases_) {
        if (l.req.workload_id == workload_id) return l.device;
    }
    return HTP_EXT_LEASE_NONE;
}

double htp_ext_thermal_capacity_broker::workload_granted_power_w(uint32_t workload_id) const {
    for (const auto & l : leases_) {
        if (l.req.workload_id == workload_id) return l.granted_power_w;
    }
    return 0.0;
}

uint64_t htp_ext_kv_tier_router::estimate_mode_bytes(uint64_t n_elems, htp_ext_comp_mode mode, bool use_bf16_splitzip) {
    if (n_elems == 0) {
        return 0;
    }
    switch (mode) {
        case HTP_EXT_COMP_NONE:
            return n_elems * 4ULL;
        case HTP_EXT_COMP_F16:
            return n_elems * 2ULL;
        case HTP_EXT_COMP_Q8_0:
            return ((n_elems + 31ULL) / 32ULL) * 34ULL;
        case HTP_EXT_COMP_W158A4:
            return ((n_elems + 31ULL) / 32ULL) * 20ULL;
        case HTP_EXT_COMP_KV_SPLITZIP: {
            // SplitZip lossless expected wire footprint: ~1.14x vs FP16, ~1.43x vs BF16 + 32B frame header
            const uint64_t raw = n_elems * 2ULL;
            const uint64_t div = use_bf16_splitzip ? 143ULL : 114ULL;
            return (raw * 100ULL + div - 1ULL) / div + 32ULL;
        }
        case HTP_EXT_COMP_KV2_KITTY:
            return ((n_elems + 63ULL) / 64ULL) * 26ULL;
        case HTP_EXT_COMP_KV2_QJL:
            return ((n_elems + 31ULL) / 32ULL) * 16ULL;
        case HTP_EXT_COMP_KV2_TURBO:
            return ((n_elems + 31ULL) / 32ULL) * 10ULL;
        default:
            return n_elems * 2ULL;
    }
}

htp_ext_kv_tier_plan htp_ext_kv_tier_router::plan(const htp_ext_kv_tier_request & req) {
    htp_ext_kv_tier_plan out{};

    if (req.n_layers == 0 || req.n_layers > MAX_LAYERS || req.seq_len == 0 ||
        req.kv_elems_per_layer_per_tok < 2 || (req.kv_elems_per_layer_per_tok & 1u) != 0u ||
        !std::isfinite(req.pcie_bw_gbps) || req.pcie_bw_gbps <= 0.0 ||
        !std::isfinite(req.pcie_link_power_w) || req.pcie_link_power_w < 0.0 ||
        !std::isfinite(req.skin_temp_c) || !std::isfinite(req.skin_limit_c) || req.skin_limit_c <= 0.0 ||
        !std::isfinite(req.max_handoff_ms) || req.max_handoff_ms <= 0.0 ||
        !std::isfinite(req.splitzip_sensitivity_thr) || req.splitzip_sensitivity_thr < 0.0 || req.splitzip_sensitivity_thr > 1.0 ||
        !std::isfinite(req.kitty_outlier_thr) || req.kitty_outlier_thr < 0.0 || req.kitty_outlier_thr > 1.0 ||
        req.soc_vmem_cap_bytes == 0 || req.soc_non_kv_bytes > req.soc_vmem_cap_bytes) {
        stats_.n_invalid_rejects++;
        return out;
    }

    std::vector<htp_ext_kv_layer_profile> profs(req.n_layers);
    for (uint32_t i = 0; i < req.n_layers; ++i) {
        profs[i].layer_idx     = i;
        profs[i].outlier_score = 0.20;
        profs[i].entropy_score = (i == 0 || i + 1u == req.n_layers) ? 0.95 : 0.25;
        profs[i].is_sink_layer = (i == 0 || i + 1u == req.n_layers);
    }
    for (const auto & p : req.layers) {
        if (p.layer_idx >= req.n_layers || !std::isfinite(p.outlier_score) || !std::isfinite(p.entropy_score) ||
            p.outlier_score < 0.0 || p.outlier_score > 1.0 || p.entropy_score < 0.0 || p.entropy_score > 1.0) {
            stats_.n_invalid_rejects++;
            return out;
        }
        profs[p.layer_idx] = p;
    }

    const uint64_t half_elems = (uint64_t) req.seq_len * (uint64_t) (req.kv_elems_per_layer_per_tok / 2u);
    const uint64_t raw_layer  = (uint64_t) req.seq_len * (uint64_t) req.kv_elems_per_layer_per_tok * 2ULL;

    auto layer_bytes = [&](htp_ext_comp_mode km, htp_ext_comp_mode vm) -> uint64_t {
        return estimate_mode_bytes(half_elems, km, req.use_bf16_splitzip) +
               estimate_mode_bytes(half_elems, vm, req.use_bf16_splitzip);
    };

    // Under high skin temp (>= limit - 2 C), tighten thresholds to trim DRAM and wire bytes
    const bool   thermal_tight = (req.skin_temp_c >= req.skin_limit_c - 2.0);
    const double sz_thr        = thermal_tight ? std::min(1.0, req.splitzip_sensitivity_thr + 0.12) : req.splitzip_sensitivity_thr;
    const double kt_thr        = thermal_tight ? std::min(1.0, req.kitty_outlier_thr + 0.10) : req.kitty_outlier_thr;

    out.decisions.resize(req.n_layers);
    for (uint32_t i = 0; i < req.n_layers; ++i) {
        auto & d       = out.decisions[i];
        d.layer_idx    = i;
        d.raw_f16_bytes = raw_layer;
        const double sens = std::max(profs[i].entropy_score, profs[i].outlier_score);
        if (profs[i].is_sink_layer || sens >= sz_thr) {
            d.k_mode = HTP_EXT_COMP_KV_SPLITZIP;
            d.v_mode = HTP_EXT_COMP_KV_SPLITZIP;
        } else if (profs[i].outlier_score >= kt_thr) {
            d.k_mode = HTP_EXT_COMP_KV2_KITTY;
            d.v_mode = HTP_EXT_COMP_KV2_KITTY;
        } else {
            d.k_mode = HTP_EXT_COMP_KV2_QJL;
            d.v_mode = HTP_EXT_COMP_KV2_TURBO;
        }
        d.tier_bytes = layer_bytes(d.k_mode, d.v_mode);
    }

    auto sum_tier_bytes = [&]() -> uint64_t {
        uint64_t s = 0;
        for (const auto & d : out.decisions) s += d.tier_bytes;
        return s;
    };

    const bool     failover     = !req.enpu_online;
    const uint64_t soc_kv_cap   = req.soc_vmem_cap_bytes - req.soc_non_kv_bytes;
    const uint64_t mem_cap      = failover ? soc_kv_cap : std::min(soc_kv_cap, req.enpu_vram_avail_bytes);
    out.enpu_failover_active    = failover;

    // Order candidates for demotion: non-sink first, ascending sensitivity score
    std::vector<uint32_t> order(req.n_layers);
    for (uint32_t i = 0; i < req.n_layers; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (profs[a].is_sink_layer != profs[b].is_sink_layer) {
            return !profs[a].is_sink_layer;
        }
        const double sa = std::max(profs[a].entropy_score, profs[a].outlier_score);
        const double sb = std::max(profs[b].entropy_score, profs[b].outlier_score);
        if (sa != sb) return sa < sb;
        return a < b;
    });

    auto demote_one_step = [&](htp_ext_kv_layer_decision & d) -> bool {
        if (d.k_mode == HTP_EXT_COMP_KV_SPLITZIP) {
            d.k_mode     = HTP_EXT_COMP_KV2_KITTY;
            d.v_mode     = HTP_EXT_COMP_KV2_KITTY;
            d.tier_bytes = layer_bytes(d.k_mode, d.v_mode);
            return true;
        }
        if (d.k_mode == HTP_EXT_COMP_KV2_KITTY) {
            d.k_mode     = HTP_EXT_COMP_KV2_QJL;
            d.v_mode     = HTP_EXT_COMP_KV2_TURBO;
            d.tier_bytes = layer_bytes(d.k_mode, d.v_mode);
            return true;
        }
        if (d.k_mode == HTP_EXT_COMP_KV2_QJL) {
            d.k_mode     = HTP_EXT_COMP_KV2_TURBO;
            d.v_mode     = HTP_EXT_COMP_KV2_TURBO;
            d.tier_bytes = layer_bytes(d.k_mode, d.v_mode);
            return true;
        }
        return false;
    };

    // Pass 1: enforce hard memory ceiling (3.60 GiB CDSP vmem / eNPU VRAM / failover cap)
    while (sum_tier_bytes() > mem_cap) {
        bool progress = false;
        for (uint32_t idx : order) {
            if (demote_one_step(out.decisions[idx])) {
                out.decisions[idx].demoted_for_vmem = true;
                out.n_vmem_demotions++;
                progress = true;
                if (sum_tier_bytes() <= mem_cap) break;
            }
        }
        if (!progress) break;
    }

    // Pass 2: when eNPU is online, enforce PCIe handoff wire latency SLO (demote non-sink layers first)
    const double bytes_per_ms = req.pcie_bw_gbps * 1.0e6; // GB/s -> B/ms
    if (!failover) {
        while ((double) sum_tier_bytes() / bytes_per_ms > req.max_handoff_ms) {
            bool progress = false;
            for (uint32_t idx : order) {
                if (profs[idx].is_sink_layer) continue; // preserve sink lossless under wire pressure when vmem fits
                if (demote_one_step(out.decisions[idx])) {
                    out.decisions[idx].demoted_for_link = true;
                    out.n_link_demotions++;
                    progress = true;
                    if ((double) sum_tier_bytes() / bytes_per_ms <= req.max_handoff_ms) break;
                }
            }
            if (!progress) break;
        }
    }

    uint64_t total_raw  = 0;
    uint64_t total_tier = 0;
    for (const auto & d : out.decisions) {
        total_raw  += d.raw_f16_bytes;
        total_tier += d.tier_bytes;
        if (d.k_mode == HTP_EXT_COMP_KV_SPLITZIP) {
            out.n_splitzip_layers++;
        } else if (d.k_mode == HTP_EXT_COMP_KV2_KITTY) {
            out.n_kitty_layers++;
        } else {
            out.n_qjl_turbo_layers++;
        }
    }

    out.total_raw_f16_bytes   = total_raw;
    out.total_tier_bytes      = total_tier;
    out.avg_comp_ratio_vs_f16 = total_tier > 0 ? (double) total_raw / (double) total_tier : 1.0;
    out.vmem_cap_ok           = (total_tier <= mem_cap);
    out.est_handoff_ms        = failover ? 0.0 : ((double) total_tier / bytes_per_ms);
    out.handoff_slo_ok        = failover || (out.est_handoff_ms <= req.max_handoff_ms + 1e-9);
    out.est_link_energy_mj    = out.est_handoff_ms * req.pcie_link_power_w;
    out.baseline_f16_mj       = failover ? 0.0 : (((double) total_raw / bytes_per_ms) * req.pcie_link_power_w);
    out.energy_saved_pct      = (out.baseline_f16_mj > 1e-9)
        ? (1.0 - out.est_link_energy_mj / out.baseline_f16_mj) * 100.0
        : 0.0;
    out.feasible              = out.vmem_cap_ok;

    stats_.n_plans++;
    stats_.n_vmem_demotions += out.n_vmem_demotions;
    stats_.n_link_demotions += out.n_link_demotions;
    if (failover) stats_.n_failover_plans++;
    if (!out.feasible) stats_.n_infeasible++;
    return out;
}

bool htp_ext_prefix_kv_pool::valid_cfg(const htp_ext_prefix_kv_config & c) const {
    return c.soc_kv_cap_bytes > 0 && c.soc_kv_cap_bytes <= SOC_HARD_CEILING_BYTES &&
           c.host_dram_cap_bytes > 0 &&
           std::isfinite(c.pcie_bw_gbps) && c.pcie_bw_gbps > 0.0 &&
           std::isfinite(c.pcie_link_power_w) && c.pcie_link_power_w >= 0.0 &&
           std::isfinite(c.prefill_ms_per_tok) && c.prefill_ms_per_tok > 0.0 &&
           std::isfinite(c.prefill_mj_per_tok) && c.prefill_mj_per_tok > 0.0 &&
           std::isfinite(c.skin_limit_c) && c.skin_limit_c > 0.0;
}

htp_ext_prefix_kv_pool::htp_ext_prefix_kv_pool(const htp_ext_prefix_kv_config & cfg)
    : cfg_(valid_cfg(cfg) ? cfg : htp_ext_prefix_kv_config{}) {
    if (cfg_.soc_kv_cap_bytes > SOC_HARD_CEILING_BYTES) {
        cfg_.soc_kv_cap_bytes = SOC_HARD_CEILING_BYTES;
    }
}

void htp_ext_prefix_kv_pool::reset() {
    entries_.clear();
    enpu_online_ = true;
    skin_temp_c_ = 34.0;
    tick_        = 1;
    stats_       = {};
}

uint64_t htp_ext_prefix_kv_pool::tier_cap(htp_ext_kv_pool_tier tier) const {
    switch (tier) {
        case HTP_EXT_KV_TIER_SOC_CDSP:  return cfg_.soc_kv_cap_bytes;
        case HTP_EXT_KV_TIER_ENPU_VRAM: return cfg_.enpu_vram_cap_bytes;
        case HTP_EXT_KV_TIER_HOST_DRAM: return cfg_.host_dram_cap_bytes;
        default:                        return 0;
    }
}

bool htp_ext_prefix_kv_pool::has_in_tier(const pool_entry & e, htp_ext_kv_pool_tier tier) const {
    switch (tier) {
        case HTP_EXT_KV_TIER_SOC_CDSP:  return e.in_soc;
        case HTP_EXT_KV_TIER_ENPU_VRAM: return e.in_enpu && enpu_online_;
        case HTP_EXT_KV_TIER_HOST_DRAM: return e.in_host;
        default:                        return false;
    }
}

void htp_ext_prefix_kv_pool::set_in_tier(pool_entry & e, htp_ext_kv_pool_tier tier, bool present) {
    switch (tier) {
        case HTP_EXT_KV_TIER_SOC_CDSP:  e.in_soc  = present; break;
        case HTP_EXT_KV_TIER_ENPU_VRAM: e.in_enpu = present; break;
        case HTP_EXT_KV_TIER_HOST_DRAM: e.in_host = present; break;
        default: break;
    }
}

htp_ext_prefix_kv_pool::pool_entry * htp_ext_prefix_kv_pool::find_entry(uint64_t block_hash) {
    for (auto & e : entries_) {
        if (e.desc.block_hash == block_hash) return &e;
    }
    return nullptr;
}

const htp_ext_prefix_kv_pool::pool_entry * htp_ext_prefix_kv_pool::find_entry(uint64_t block_hash) const {
    for (const auto & e : entries_) {
        if (e.desc.block_hash == block_hash) return &e;
    }
    return nullptr;
}

uint64_t htp_ext_prefix_kv_pool::used_bytes(htp_ext_kv_pool_tier tier) const {
    uint64_t sum = 0;
    for (const auto & e : entries_) {
        if (has_in_tier(e, tier)) {
            sum += e.desc.wire_bytes;
        }
    }
    return sum;
}

bool htp_ext_prefix_kv_pool::contains(uint64_t block_hash, htp_ext_kv_pool_tier tier) const {
    const auto * e = find_entry(block_hash);
    if (!e) return false;
    return has_in_tier(*e, tier);
}

bool htp_ext_prefix_kv_pool::make_room(htp_ext_kv_pool_tier tier, uint64_t needed_bytes, uint64_t protect_hash) {
    const uint64_t cap = tier_cap(tier);
    if (needed_bytes > cap) {
        return false;
    }
    while (used_bytes(tier) + needed_bytes > cap) {
        size_t   victim_idx = entries_.size();
        uint64_t oldest     = UINT64_MAX;
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto & e = entries_[i];
            if (e.desc.block_hash == protect_hash || e.desc.pin_active) continue;
            if (!has_in_tier(e, tier)) continue;
            if (e.last_use_tick < oldest) {
                oldest     = e.last_use_tick;
                victim_idx = i;
            }
        }
        if (victim_idx == entries_.size()) {
            return false; // all resident blocks pinned
        }
        auto & v = entries_[victim_idx];
        set_in_tier(v, tier, false);
        if (tier != HTP_EXT_KV_TIER_HOST_DRAM && !v.in_host && v.desc.wire_bytes <= cfg_.host_dram_cap_bytes) {
            // Spill demoted hot block to HOST_DRAM when possible
            if (make_room(HTP_EXT_KV_TIER_HOST_DRAM, v.desc.wire_bytes, v.desc.block_hash)) {
                v.in_host = true;
                stats_.n_demotions++;
            }
        }
        if (!v.in_soc && !(v.in_enpu && enpu_online_) && !v.in_host) {
            entries_.erase(entries_.begin() + (std::ptrdiff_t) victim_idx);
            stats_.n_evictions++;
        } else if (tier == HTP_EXT_KV_TIER_HOST_DRAM) {
            stats_.n_evictions++;
        }
    }
    return true;
}

bool htp_ext_prefix_kv_pool::insert_block(const htp_ext_prefix_kv_block_desc & desc, htp_ext_kv_pool_tier preferred_tier) {
    if (desc.block_hash == 0 || desc.n_tokens == 0 || desc.raw_f16_bytes == 0 ||
        desc.wire_bytes == 0 || desc.wire_bytes > desc.raw_f16_bytes * 2ULL ||
        preferred_tier == HTP_EXT_KV_TIER_NONE) {
        stats_.n_invalid_rejects++;
        return false;
    }

    htp_ext_kv_pool_tier target = preferred_tier;
    if (target == HTP_EXT_KV_TIER_ENPU_VRAM && !enpu_online_) {
        target = HTP_EXT_KV_TIER_SOC_CDSP;
    }
    // Under Orion thermal pressure (>= limit - 2 C), spill non-pinned SoC inserts to eNPU or HOST_DRAM
    if (target == HTP_EXT_KV_TIER_SOC_CDSP && !desc.pin_active && skin_temp_c_ >= cfg_.skin_limit_c - 2.0) {
        target = enpu_online_ ? HTP_EXT_KV_TIER_ENPU_VRAM : HTP_EXT_KV_TIER_HOST_DRAM;
    }

    pool_entry * existing = find_entry(desc.block_hash);
    if (existing) {
        existing->desc.pin_active = desc.pin_active;
        existing->last_use_tick   = ++tick_;
        if (!has_in_tier(*existing, target)) {
            if (!make_room(target, existing->desc.wire_bytes, desc.block_hash)) {
                return false;
            }
            set_in_tier(*existing, target, true);
        }
        const uint64_t soc_now = used_bytes(HTP_EXT_KV_TIER_SOC_CDSP);
        if (soc_now > stats_.peak_soc_bytes) stats_.peak_soc_bytes = soc_now;
        return true;
    }

    if (!make_room(target, desc.wire_bytes, desc.block_hash)) {
        return false;
    }

    bool host_mirrored = false;
    if (desc.mirror_host && target != HTP_EXT_KV_TIER_HOST_DRAM) {
        if (make_room(HTP_EXT_KV_TIER_HOST_DRAM, desc.wire_bytes, desc.block_hash)) {
            host_mirrored = true;
        }
    }

    pool_entry ne{};
    ne.desc          = desc;
    ne.last_use_tick = ++tick_;
    set_in_tier(ne, target, true);
    if (host_mirrored) {
        ne.in_host = true;
    }
    entries_.push_back(ne);
    stats_.n_inserts++;

    const uint64_t soc_now = used_bytes(HTP_EXT_KV_TIER_SOC_CDSP);
    if (soc_now > stats_.peak_soc_bytes) stats_.peak_soc_bytes = soc_now;
    return true;
}

htp_ext_prefix_lookup_res htp_ext_prefix_kv_pool::lookup_prefix(
        const std::vector<uint64_t> & prefix_hashes,
        uint32_t                      total_prompt_tokens,
        htp_ext_kv_pool_tier          exec_tier) {
    htp_ext_prefix_lookup_res res{};
    if (total_prompt_tokens == 0 || exec_tier == HTP_EXT_KV_TIER_NONE) {
        stats_.n_invalid_rejects++;
        return res;
    }
    for (uint64_t h : prefix_hashes) {
        if (h == 0) {
            stats_.n_invalid_rejects++;
            return res;
        }
    }

    stats_.n_lookups++;
    res.ok = true;

    const bool req_enpu_offline = (exec_tier == HTP_EXT_KV_TIER_ENPU_VRAM && !enpu_online_);
    const htp_ext_kv_pool_tier effective_exec = req_enpu_offline ? HTP_EXT_KV_TIER_SOC_CDSP : exec_tier;
    if (req_enpu_offline) {
        res.failover_served = true;
    }

    for (uint64_t h : prefix_hashes) {
        pool_entry * e = find_entry(h);
        if (!e) {
            break; // contiguous radix prefix stops at first miss
        }
        const bool on_soc  = e->in_soc;
        const bool on_enpu = e->in_enpu && enpu_online_;
        const bool on_host = e->in_host;
        if (!on_soc && !on_enpu && !on_host) {
            break;
        }

        e->last_use_tick = ++tick_;
        if (e->prefetched && has_in_tier(*e, effective_exec)) {
            stats_.n_prefetch_hits++;
            e->prefetched = false;
        }

        res.matched_blocks++;
        res.matched_tokens += e->desc.n_tokens;
        stats_.n_prefix_hits++;

        if (effective_exec == HTP_EXT_KV_TIER_SOC_CDSP) {
            if (on_soc) {
                res.soc_hit_blocks++;
            } else if (on_host) {
                res.host_promoted_blocks++;
                if (req_enpu_offline) {
                    stats_.n_aer_failover_hits++;
                }
                if (make_room(HTP_EXT_KV_TIER_SOC_CDSP, e->desc.wire_bytes, h)) {
                    e->in_soc = true;
                }
            } else if (on_enpu) {
                res.enpu_hit_blocks++;
                res.wire_transfer_bytes += e->desc.wire_bytes;
            }
        } else if (effective_exec == HTP_EXT_KV_TIER_ENPU_VRAM) {
            if (on_enpu) {
                res.enpu_hit_blocks++;
            } else {
                res.host_promoted_blocks++;
                res.wire_transfer_bytes += e->desc.wire_bytes;
                if (make_room(HTP_EXT_KV_TIER_ENPU_VRAM, e->desc.wire_bytes, h)) {
                    e->in_enpu = true;
                }
            }
        } else {
            res.host_promoted_blocks++;
        }
    }

    if (res.matched_tokens > total_prompt_tokens) {
        res.matched_tokens = total_prompt_tokens;
    }

    const double bytes_per_ms   = cfg_.pcie_bw_gbps * 1.0e6;
    res.transfer_ms             = (double) res.wire_transfer_bytes / bytes_per_ms;
    const double raw_saved_ms   = (double) res.matched_tokens * cfg_.prefill_ms_per_tok;
    res.ttft_saved_ms           = std::max(0.0, raw_saved_ms - res.transfer_ms);

    const double total_base_mj  = (double) total_prompt_tokens * cfg_.prefill_mj_per_tok;
    const double gross_saved_mj = (double) res.matched_tokens * cfg_.prefill_mj_per_tok;
    const double xfer_mj        = res.transfer_ms * cfg_.pcie_link_power_w;
    res.prefill_mj_saved        = std::max(0.0, gross_saved_mj - xfer_mj);
    res.net_energy_saved_pct    = (total_base_mj > 1e-9) ? (res.prefill_mj_saved / total_base_mj) * 100.0 : 0.0;

    const uint64_t soc_now = used_bytes(HTP_EXT_KV_TIER_SOC_CDSP);
    if (soc_now > stats_.peak_soc_bytes) stats_.peak_soc_bytes = soc_now;
    return res;
}

uint32_t htp_ext_prefix_kv_pool::prefetch_blocks(const std::vector<uint64_t> & hashes, htp_ext_kv_pool_tier dst_tier) {
    if (dst_tier == HTP_EXT_KV_TIER_NONE || (dst_tier == HTP_EXT_KV_TIER_ENPU_VRAM && !enpu_online_)) {
        return 0;
    }
    uint32_t staged = 0;
    for (uint64_t h : hashes) {
        pool_entry * e = find_entry(h);
        if (!e || has_in_tier(*e, dst_tier)) continue;
        if (!e->in_soc && !(e->in_enpu && enpu_online_) && !e->in_host) continue;
        if (!make_room(dst_tier, e->desc.wire_bytes, h)) continue;
        set_in_tier(*e, dst_tier, true);
        e->prefetched    = true;
        e->last_use_tick = ++tick_;
        stats_.n_prefetches++;
        staged++;
    }
    const uint64_t soc_now = used_bytes(HTP_EXT_KV_TIER_SOC_CDSP);
    if (soc_now > stats_.peak_soc_bytes) stats_.peak_soc_bytes = soc_now;
    return staged;
}

bool htp_ext_prefix_kv_pool::set_pin(uint64_t block_hash, bool pinned) {
    pool_entry * e = find_entry(block_hash);
    if (!e) return false;
    e->desc.pin_active = pinned;
    return true;
}

uint32_t htp_ext_prefix_kv_pool::set_device_state(bool enpu_online, double skin_temp_c, double pcie_bw_gbps) {
    if (!std::isfinite(skin_temp_c) || !std::isfinite(pcie_bw_gbps) || pcie_bw_gbps <= 0.0) {
        stats_.n_invalid_rejects++;
        return 0;
    }
    const bool went_offline = (enpu_online_ && !enpu_online);
    enpu_online_            = enpu_online;
    skin_temp_c_            = skin_temp_c;
    cfg_.pcie_bw_gbps       = pcie_bw_gbps;

    uint32_t actions = 0;
    if (went_offline) {
        // Invalidate lost eNPU VRAM copies; blocks mirrored in HOST_DRAM or SOC_CDSP survive for zero-recompute failover
        for (auto it = entries_.begin(); it != entries_.end(); ) {
            if (it->in_enpu) {
                it->in_enpu = false;
                actions++;
            }
            if (!it->in_soc && !it->in_host) {
                it = entries_.erase(it);
                stats_.n_evictions++;
            } else {
                ++it;
            }
        }
    }

    // Orion 42 C thermal guard: demote unpinned SoC KV blocks to HOST_DRAM when skin >= limit - 2 C
    if (skin_temp_c_ >= cfg_.skin_limit_c - 2.0) {
        for (auto & e : entries_) {
            if (e.in_soc && !e.desc.pin_active) {
                if (!e.in_host && make_room(HTP_EXT_KV_TIER_HOST_DRAM, e.desc.wire_bytes, e.desc.block_hash)) {
                    e.in_host = true;
                }
                if (e.in_host) {
                    e.in_soc = false;
                    stats_.n_thermal_demotions++;
                    actions++;
                }
            }
        }
    }
    return actions;
}

// -----------------------------------------------------------------------------
// Phase 25: Predictive Top-K MoE Expert Placement & Async Prefetch Cache
// -----------------------------------------------------------------------------

bool htp_ext_moe_expert_cache::valid_cfg(const htp_ext_moe_cache_config & c) const {
    return std::isfinite(c.pcie_bw_gbps) && c.pcie_bw_gbps > 0.0 &&
           std::isfinite(c.pcie_wake_overhead_us) && c.pcie_wake_overhead_us >= 0.0 &&
           std::isfinite(c.soc_compute_us_per_expert) && c.soc_compute_us_per_expert >= 0.0 &&
           std::isfinite(c.enpu_compute_us_per_expert) && c.enpu_compute_us_per_expert >= 0.0 &&
           std::isfinite(c.host_cpu_us_per_expert) && c.host_cpu_us_per_expert >= 0.0 &&
           std::isfinite(c.pcie_pj_per_byte) && c.pcie_pj_per_byte >= 0.0 &&
           std::isfinite(c.soc_mj_per_expert) && c.soc_mj_per_expert >= 0.0 &&
           std::isfinite(c.enpu_mj_per_expert) && c.enpu_mj_per_expert >= 0.0 &&
           std::isfinite(c.host_cpu_mj_per_expert) && c.host_cpu_mj_per_expert >= 0.0 &&
           std::isfinite(c.ewma_alpha) && c.ewma_alpha > 0.0 && c.ewma_alpha <= 1.0 &&
           std::isfinite(c.skin_limit_c) && c.skin_limit_c >= 25.0 && c.skin_limit_c <= 65.0;
}

htp_ext_moe_expert_cache::htp_ext_moe_expert_cache(const htp_ext_moe_cache_config & cfg) {
    if (valid_cfg(cfg)) {
        cfg_ = cfg;
    } else {
        cfg_ = htp_ext_moe_cache_config{};
    }
    if (cfg_.soc_expert_cap_bytes > SOC_HARD_CEILING_BYTES) {
        cfg_.soc_expert_cap_bytes = SOC_HARD_CEILING_BYTES;
    }
}

void htp_ext_moe_expert_cache::reset() {
    entries_.clear();
    stats_       = htp_ext_moe_cache_stats{};
    enpu_online_ = true;
    skin_temp_c_ = 34.0;
    tick_        = 1;
}

uint64_t htp_ext_moe_expert_cache::tier_cap(htp_ext_moe_tier tier) const {
    switch (tier) {
        case HTP_EXT_MOE_TIER_SOC_CDSP:  return cfg_.soc_expert_cap_bytes;
        case HTP_EXT_MOE_TIER_ENPU_VRAM: return cfg_.enpu_expert_cap_bytes;
        case HTP_EXT_MOE_TIER_HOST_DRAM: return UINT64_MAX;
    }
    return 0;
}

uint64_t htp_ext_moe_expert_cache::used_bytes(htp_ext_moe_tier tier) const {
    uint64_t sum = 0;
    for (const auto & e : entries_) {
        if ((tier == HTP_EXT_MOE_TIER_SOC_CDSP  && e.in_soc) ||
            (tier == HTP_EXT_MOE_TIER_ENPU_VRAM && e.in_enpu) ||
            (tier == HTP_EXT_MOE_TIER_HOST_DRAM && e.in_host)) {
            sum += e.desc.weight_bytes;
        }
    }
    return sum;
}

htp_ext_moe_expert_cache::expert_entry * htp_ext_moe_expert_cache::find_expert(uint32_t layer_id, uint32_t expert_id) {
    for (auto & e : entries_) {
        if (e.desc.layer_id == layer_id && e.desc.expert_id == expert_id) {
            return &e;
        }
    }
    return nullptr;
}

const htp_ext_moe_expert_cache::expert_entry * htp_ext_moe_expert_cache::find_expert(uint32_t layer_id, uint32_t expert_id) const {
    for (const auto & e : entries_) {
        if (e.desc.layer_id == layer_id && e.desc.expert_id == expert_id) {
            return &e;
        }
    }
    return nullptr;
}

bool htp_ext_moe_expert_cache::resident_in(uint32_t layer_id, uint32_t expert_id, htp_ext_moe_tier tier) const {
    const auto * e = find_expert(layer_id, expert_id);
    if (!e) {
        return false;
    }
    switch (tier) {
        case HTP_EXT_MOE_TIER_SOC_CDSP:  return e->in_soc;
        case HTP_EXT_MOE_TIER_ENPU_VRAM: return e->in_enpu;
        case HTP_EXT_MOE_TIER_HOST_DRAM: return e->in_host;
    }
    return false;
}

bool htp_ext_moe_expert_cache::make_room(htp_ext_moe_tier tier, uint64_t needed_bytes, uint32_t prot_layer, uint32_t prot_expert) {
    if (tier == HTP_EXT_MOE_TIER_HOST_DRAM) {
        return true;
    }
    const uint64_t cap = tier_cap(tier);
    if (needed_bytes > cap) {
        return false;
    }
    while (used_bytes(tier) + needed_bytes > cap) {
        expert_entry * victim = nullptr;
        for (auto & e : entries_) {
            const bool present = (tier == HTP_EXT_MOE_TIER_SOC_CDSP) ? e.in_soc : e.in_enpu;
            if (!present || e.desc.pin_shared) {
                continue;
            }
            if (e.desc.layer_id == prot_layer && e.desc.expert_id == prot_expert) {
                continue;
            }
            if (!victim ||
                e.ewma_hotness < victim->ewma_hotness ||
                (e.ewma_hotness == victim->ewma_hotness && e.last_use_tick < victim->last_use_tick)) {
                victim = &e;
            }
        }
        if (!victim) {
            return false;
        }
        if (tier == HTP_EXT_MOE_TIER_SOC_CDSP) {
            victim->in_soc = false;
        } else {
            victim->in_enpu = false;
        }
        victim->prefetched = false;
        stats_.n_evictions++;
    }
    return true;
}

bool htp_ext_moe_expert_cache::register_expert(const htp_ext_moe_expert_desc & desc, htp_ext_moe_tier initial_tier) {
    if (desc.weight_bytes == 0 || desc.weight_bytes > SOC_HARD_CEILING_BYTES) {
        stats_.n_invalid_rejects++;
        return false;
    }
    if (initial_tier == HTP_EXT_MOE_TIER_ENPU_VRAM && !enpu_online_) {
        initial_tier = HTP_EXT_MOE_TIER_HOST_DRAM;
    }

    expert_entry * existing = find_expert(desc.layer_id, desc.expert_id);
    if (existing) {
        existing->desc.pin_shared = desc.pin_shared;
        existing->last_use_tick   = tick_++;
        return true;
    }

    expert_entry e;
    e.desc          = desc;
    e.in_host       = true;
    e.last_use_tick = tick_++;

    if (initial_tier == HTP_EXT_MOE_TIER_SOC_CDSP) {
        if (make_room(HTP_EXT_MOE_TIER_SOC_CDSP, desc.weight_bytes, desc.layer_id, desc.expert_id)) {
            e.in_soc = true;
        }
    } else if (initial_tier == HTP_EXT_MOE_TIER_ENPU_VRAM) {
        if (make_room(HTP_EXT_MOE_TIER_ENPU_VRAM, desc.weight_bytes, desc.layer_id, desc.expert_id)) {
            e.in_enpu = true;
        }
    }

    entries_.push_back(e);
    stats_.n_registered++;

    const uint64_t soc_now  = used_bytes(HTP_EXT_MOE_TIER_SOC_CDSP);
    const uint64_t enpu_now = used_bytes(HTP_EXT_MOE_TIER_ENPU_VRAM);
    if (soc_now > stats_.peak_soc_bytes) {
        stats_.peak_soc_bytes = soc_now;
    }
    if (enpu_now > stats_.peak_enpu_bytes) {
        stats_.peak_enpu_bytes = enpu_now;
    }
    return true;
}

uint32_t htp_ext_moe_expert_cache::prefetch_layer_topk(uint32_t layer_id, const std::vector<uint32_t> & predicted_experts, htp_ext_moe_tier dst_tier) {
    if (predicted_experts.empty() || dst_tier == HTP_EXT_MOE_TIER_HOST_DRAM) {
        return 0;
    }
    if (dst_tier == HTP_EXT_MOE_TIER_ENPU_VRAM && !enpu_online_) {
        return 0;
    }
    if (dst_tier == HTP_EXT_MOE_TIER_SOC_CDSP && skin_temp_c_ >= cfg_.skin_limit_c - 2.0) {
        return 0;
    }

    uint32_t issued = 0;
    for (uint32_t eid : predicted_experts) {
        expert_entry * e = find_expert(layer_id, eid);
        if (!e) {
            stats_.n_invalid_rejects++;
            continue;
        }
        const bool already = (dst_tier == HTP_EXT_MOE_TIER_SOC_CDSP) ? e->in_soc : e->in_enpu;
        if (already) {
            continue;
        }
        if (!make_room(dst_tier, e->desc.weight_bytes, layer_id, eid)) {
            continue;
        }
        if (dst_tier == HTP_EXT_MOE_TIER_SOC_CDSP) {
            e->in_soc = true;
        } else {
            e->in_enpu = true;
        }
        e->prefetched    = true;
        e->last_use_tick = tick_++;
        stats_.n_prefetch_issued++;
        issued++;
    }

    const uint64_t soc_now  = used_bytes(HTP_EXT_MOE_TIER_SOC_CDSP);
    const uint64_t enpu_now = used_bytes(HTP_EXT_MOE_TIER_ENPU_VRAM);
    if (soc_now > stats_.peak_soc_bytes) {
        stats_.peak_soc_bytes = soc_now;
    }
    if (enpu_now > stats_.peak_enpu_bytes) {
        stats_.peak_enpu_bytes = enpu_now;
    }
    return issued;
}

htp_ext_moe_step_plan htp_ext_moe_expert_cache::execute_layer_topk(uint32_t layer_id, const std::vector<uint32_t> & active_experts, double overlap_budget_us) {
    htp_ext_moe_step_plan plan;
    if (active_experts.empty() || !std::isfinite(overlap_budget_us) || overlap_budget_us < 0.0) {
        stats_.n_invalid_rejects++;
        return plan;
    }

    // Decay hotness of all registered experts in this layer
    for (auto & e : entries_) {
        if (e.desc.layer_id == layer_id) {
            e.ewma_hotness *= (1.0 - cfg_.ewma_alpha);
        }
    }

    double prefetch_dma_us = 0.0;
    double cold_dma_us     = 0.0;
    double compute_us      = 0.0;
    bool   had_pcie_burst  = false;

    for (uint32_t eid : active_experts) {
        expert_entry * e = find_expert(layer_id, eid);
        if (!e) {
            stats_.n_invalid_rejects++;
            return htp_ext_moe_step_plan{};
        }
        e->ewma_hotness += cfg_.ewma_alpha;
        e->last_use_tick = tick_++;

        const double bytes_d     = (double) e->desc.weight_bytes;
        const double xfer_us     = bytes_d / (cfg_.pcie_bw_gbps * 1e3); // bytes / (GB/s * 1e3) = us
        const double xfer_mj     = bytes_d * cfg_.pcie_pj_per_byte * 1e-9;
        plan.baseline_cold_mj   += xfer_mj + cfg_.enpu_mj_per_expert;

        if (enpu_online_ && e->in_enpu) {
            plan.n_enpu_hits++;
            stats_.n_enpu_hits++;
            compute_us        += cfg_.enpu_compute_us_per_expert;
            plan.estimated_mj += cfg_.enpu_mj_per_expert;
            if (e->prefetched) {
                plan.n_prefetch_hits++;
                stats_.n_prefetch_hits++;
                plan.pcie_bytes_moved += e->desc.weight_bytes;
                prefetch_dma_us       += xfer_us;
                plan.estimated_mj     += xfer_mj;
                had_pcie_burst         = true;
                e->prefetched          = false;
            } else {
                stats_.total_pcie_bytes_saved += e->desc.weight_bytes;
            }
        } else if (e->in_soc) {
            plan.n_soc_hits++;
            stats_.n_soc_hits++;
            compute_us        += cfg_.soc_compute_us_per_expert;
            plan.estimated_mj += cfg_.soc_mj_per_expert;
            if (e->prefetched) {
                plan.n_prefetch_hits++;
                stats_.n_prefetch_hits++;
                e->prefetched = false;
            }
            stats_.total_pcie_bytes_saved += e->desc.weight_bytes;
        } else if (enpu_online_) {
            plan.n_cold_fetches++;
            stats_.n_cold_fetches++;
            plan.pcie_bytes_moved += e->desc.weight_bytes;
            cold_dma_us           += xfer_us;
            compute_us            += cfg_.enpu_compute_us_per_expert;
            plan.estimated_mj     += xfer_mj + cfg_.enpu_mj_per_expert;
            had_pcie_burst         = true;
            if (make_room(HTP_EXT_MOE_TIER_ENPU_VRAM, e->desc.weight_bytes, layer_id, eid)) {
                e->in_enpu = true;
            }
        } else {
            // AER failover: eNPU offline -> try SoC CDSP (respecting thermal & 3.60 GiB cap), else ARMv8.7 i8mm CPU
            if (skin_temp_c_ < cfg_.skin_limit_c - 2.0 &&
                make_room(HTP_EXT_MOE_TIER_SOC_CDSP, e->desc.weight_bytes, layer_id, eid)) {
                e->in_soc = true;
                plan.n_cold_fetches++;
                stats_.n_cold_fetches++;
                compute_us        += cfg_.soc_compute_us_per_expert;
                plan.estimated_mj += cfg_.soc_mj_per_expert;
            } else {
                plan.n_cpu_fallbacks++;
                compute_us        += cfg_.host_cpu_us_per_expert;
                plan.estimated_mj += cfg_.host_cpu_mj_per_expert;
            }
        }
    }

    const double hidden_prefetch_us = (prefetch_dma_us > overlap_budget_us) ? (prefetch_dma_us - overlap_budget_us) : 0.0;
    const double wake_us            = had_pcie_burst ? cfg_.pcie_wake_overhead_us : 0.0;
    plan.critical_latency_us        = wake_us + hidden_prefetch_us + cold_dma_us + compute_us;
    plan.ok                         = true;
    stats_.n_steps++;

    const uint64_t soc_now  = used_bytes(HTP_EXT_MOE_TIER_SOC_CDSP);
    const uint64_t enpu_now = used_bytes(HTP_EXT_MOE_TIER_ENPU_VRAM);
    if (soc_now > stats_.peak_soc_bytes) {
        stats_.peak_soc_bytes = soc_now;
    }
    if (enpu_now > stats_.peak_enpu_bytes) {
        stats_.peak_enpu_bytes = enpu_now;
    }
    return plan;
}

uint32_t htp_ext_moe_expert_cache::set_device_state(bool enpu_online, double skin_temp_c, double pcie_bw_gbps) {
    if (!std::isfinite(skin_temp_c) || !std::isfinite(pcie_bw_gbps) || pcie_bw_gbps <= 0.0) {
        stats_.n_invalid_rejects++;
        return 0;
    }
    const bool went_offline = (enpu_online_ && !enpu_online);
    enpu_online_      = enpu_online;
    skin_temp_c_      = skin_temp_c;
    cfg_.pcie_bw_gbps = pcie_bw_gbps;

    uint32_t actions = 0;
    if (went_offline) {
        for (auto & e : entries_) {
            if (e.in_enpu) {
                e.in_enpu    = false;
                e.prefetched = false;
                stats_.n_aer_failovers++;
                actions++;
            }
        }
    }

    // Orion 42 C thermal guard: shed unpinned SoC CDSP experts when skin >= limit - 2 C
    if (skin_temp_c_ >= cfg_.skin_limit_c - 2.0) {
        for (auto & e : entries_) {
            if (e.in_soc && !e.desc.pin_shared) {
                e.in_soc     = false;
                e.prefetched = false;
                stats_.n_thermal_demotions++;
                actions++;
            }
        }
    }
    return actions;
}

// -----------------------------------------------------------------------------
// Phase 26: Context-Parallel Ring Attention & Zero-Copy KV-Shard Overlap
// -----------------------------------------------------------------------------

bool htp_ext_ring_attn_sched::valid_cfg(const htp_ext_ring_attn_config & c) const {
    return c.n_enpus >= 1u && c.n_enpus <= 4u &&
           std::isfinite(c.p2p_link_bw_gbps) && c.p2p_link_bw_gbps > 0.0 &&
           std::isfinite(c.p2p_hop_overhead_us) && c.p2p_hop_overhead_us >= 0.0 &&
           std::isfinite(c.soc_hmx_tflops) && c.soc_hmx_tflops > 0.0 &&
           std::isfinite(c.enpu_hmx_tflops) && c.enpu_hmx_tflops > 0.0 &&
           std::isfinite(c.link_pj_per_byte) && c.link_pj_per_byte >= 0.0 &&
           std::isfinite(c.soc_pj_per_flop) && c.soc_pj_per_flop >= 0.0 &&
           std::isfinite(c.enpu_pj_per_flop) && c.enpu_pj_per_flop >= 0.0 &&
           std::isfinite(c.skin_limit_c) && c.skin_limit_c >= 25.0 && c.skin_limit_c <= 65.0;
}

htp_ext_ring_attn_sched::htp_ext_ring_attn_sched(const htp_ext_ring_attn_config & cfg) {
    if (valid_cfg(cfg)) {
        cfg_ = cfg;
    } else {
        cfg_ = htp_ext_ring_attn_config{};
    }
    if (cfg_.soc_kv_cap_bytes > SOC_HARD_CEILING_BYTES) {
        cfg_.soc_kv_cap_bytes = SOC_HARD_CEILING_BYTES;
    }
    enpu_online_.assign(cfg_.n_enpus, true);
}

void htp_ext_ring_attn_sched::reset() {
    enpu_online_.assign(cfg_.n_enpus, true);
    skin_temp_c_ = 34.0;
    any_faulted_ = false;
    stats_       = htp_ext_ring_attn_stats{};
}

uint32_t htp_ext_ring_attn_sched::healthy_enpu_count() const {
    uint32_t cnt = 0;
    for (bool ok : enpu_online_) {
        if (ok) cnt++;
    }
    return cnt;
}

double htp_ext_ring_attn_sched::wire_bytes_per_elem(htp_ext_ring_kv_wire fmt) const {
    switch (fmt) {
        case HTP_EXT_RING_KV_FP16:     return 2.0;
        case HTP_EXT_RING_KV_SPLITZIP: return 1.50;
        case HTP_EXT_RING_KV_QJL_2BIT: return 0.50;
    }
    return 2.0;
}

bool htp_ext_ring_attn_sched::set_enpu_health(uint32_t enpu_idx, bool online) {
    if (enpu_idx >= enpu_online_.size()) {
        stats_.n_invalid_rejects++;
        return false;
    }
    if (enpu_online_[enpu_idx] && !online) {
        stats_.n_aer_faults++;
        any_faulted_ = true;
    }
    enpu_online_[enpu_idx] = online;
    return true;
}

bool htp_ext_ring_attn_sched::set_thermal_and_link(double skin_temp_c, double p2p_link_bw_gbps) {
    if (!std::isfinite(skin_temp_c) || !std::isfinite(p2p_link_bw_gbps) || p2p_link_bw_gbps <= 0.0) {
        stats_.n_invalid_rejects++;
        return false;
    }
    skin_temp_c_          = skin_temp_c;
    cfg_.p2p_link_bw_gbps = p2p_link_bw_gbps;
    return true;
}

htp_ext_ring_attn_plan htp_ext_ring_attn_sched::plan_ring_attention(const htp_ext_ring_attn_req & req) {
    htp_ext_ring_attn_plan plan;
    if (req.seq_len == 0u || req.n_q_heads == 0u || req.n_kv_heads == 0u ||
        req.n_kv_heads > req.n_q_heads || req.head_dim == 0u || req.n_layers == 0u) {
        stats_.n_invalid_rejects++;
        return plan;
    }

    const uint32_t n_enpu_ok = healthy_enpu_count();
    const bool hot_skin      = (skin_temp_c_ >= cfg_.skin_limit_c - 2.0);
    bool use_soc             = cfg_.include_soc;

    // Under Orion 42 C thermal stress, offload SoC KV shard completely onto healthy eNPUs
    if (use_soc && hot_skin && n_enpu_ok > 0u) {
        use_soc                    = false;
        plan.thermal_offloaded_soc = true;
        stats_.n_thermal_offloads++;
    }

    const uint32_t ranks = n_enpu_ok + (use_soc ? 1u : 0u);
    if (ranks == 0u) {
        return plan;
    }

    // Per-token KV bytes across all layers (K + V = 2 * n_kv_heads * head_dim * wire_bpe * n_layers)
    const double   wire_bpe          = wire_bytes_per_elem(req.wire_fmt);
    const double   kv_b_per_tok_1lyr = 2.0 * (double) req.n_kv_heads * (double) req.head_dim * wire_bpe;
    const double   kv_b_per_tok_all  = kv_b_per_tok_1lyr * (double) req.n_layers;
    const double   fp16_b_per_tok_1l = 2.0 * (double) req.n_kv_heads * (double) req.head_dim * 2.0;

    // Weight token shards by compute capacity (SoC vs eNPU) while capping SoC <= soc_kv_cap_bytes
    uint32_t tok_soc  = 0u;
    uint32_t tok_enpu = 0u;
    if (use_soc && n_enpu_ok > 0u) {
        const double total_tflops = cfg_.soc_hmx_tflops + (double) n_enpu_ok * cfg_.enpu_hmx_tflops;
        uint32_t raw_soc = (uint32_t) ((double) req.seq_len * (cfg_.soc_hmx_tflops / total_tflops));
        const uint32_t max_soc_tok = (kv_b_per_tok_all > 0.0)
            ? (uint32_t) ((double) cfg_.soc_kv_cap_bytes / kv_b_per_tok_all)
            : req.seq_len;
        if (raw_soc > max_soc_tok) raw_soc = max_soc_tok;
        if (raw_soc > req.seq_len) raw_soc = req.seq_len;
        tok_soc  = raw_soc;
        tok_enpu = (req.seq_len - tok_soc + n_enpu_ok - 1u) / n_enpu_ok;
    } else if (use_soc) {
        tok_soc  = req.seq_len;
        tok_enpu = 0u;
    } else {
        tok_soc  = 0u;
        tok_enpu = (req.seq_len + n_enpu_ok - 1u) / n_enpu_ok;
    }

    const uint64_t soc_kv_total  = (uint64_t) std::ceil((double) tok_soc  * kv_b_per_tok_all);
    const uint64_t enpu_kv_total = (uint64_t) std::ceil((double) tok_enpu * kv_b_per_tok_all);
    if (soc_kv_total > cfg_.soc_kv_cap_bytes || enpu_kv_total > cfg_.enpu_kv_cap_bytes) {
        return plan;
    }

    // Ring steps: 1 local step + (ranks - 1) overlapped P2P KV-shard hops
    const uint32_t hops       = (ranks > 1u) ? (ranks - 1u) : 0u;
    const uint32_t q_shard    = req.is_prefill ? ((tok_enpu > tok_soc) ? tok_enpu : tok_soc) : 1u;
    const uint32_t kv_shard   = (tok_enpu > tok_soc) ? tok_enpu : tok_soc;
    const uint64_t hop_bytes  = (uint64_t) std::ceil((double) kv_shard * kv_b_per_tok_1lyr);
    const uint64_t fp16_bytes = (uint64_t) std::ceil((double) kv_shard * fp16_b_per_tok_1l);

    // Per-step FlashAttention FLOPs: 4 * q_shard * kv_shard * n_q_heads * head_dim (Q*K^T + P*V)
    const double step_flops   = 4.0 * (double) q_shard * (double) kv_shard * (double) req.n_q_heads * (double) req.head_dim;
    const double bottleneck_tf = (use_soc && tok_soc > 0u) ? cfg_.soc_hmx_tflops : cfg_.enpu_hmx_tflops;
    const double step_cmp_us  = (step_flops / (bottleneck_tf * 1e12)) * 1e6;
    const double hop_comm_us  = (hops > 0u)
        ? (cfg_.p2p_hop_overhead_us + (double) hop_bytes / (cfg_.p2p_link_bw_gbps * 1e3))
        : 0.0;

    // Overlapped ring execution: each of `hops` hops overlaps with step compute; final step is compute-only
    const double overlapped_hop_us = (step_cmp_us > hop_comm_us) ? step_cmp_us : hop_comm_us;
    const double total_ring_us     = step_cmp_us + (double) hops * overlapped_hop_us;
    const double hidden_comm_us    = (hops > 0u)
        ? (double) hops * ((step_cmp_us < hop_comm_us) ? step_cmp_us : hop_comm_us)
        : 0.0;
    const double total_comm_us     = (double) hops * hop_comm_us;

    // Naive baseline: un-overlapped full FP16 KV gather over PCIe + serial compute
    const double naive_fp16_gather_bytes = (double) req.seq_len * fp16_b_per_tok_1l;
    const double naive_comm_us = (ranks > 1u)
        ? ((double) ranks * cfg_.p2p_hop_overhead_us + naive_fp16_gather_bytes / (cfg_.p2p_link_bw_gbps * 1e3))
        : 0.0;
    const double naive_total_us = (double) ranks * step_cmp_us + naive_comm_us;

    // Energy per layer (mJ)
    const double total_flops_1lyr = 4.0 * (double) (req.is_prefill ? req.seq_len : 1u) *
                                    (double) req.seq_len * (double) req.n_q_heads * (double) req.head_dim;
    const double soc_frac  = (double) tok_soc / (double) req.seq_len;
    const double cmp_pjpf  = soc_frac * cfg_.soc_pj_per_flop + (1.0 - soc_frac) * cfg_.enpu_pj_per_flop;
    const double cmp_mj    = total_flops_1lyr * cmp_pjpf * 1e-9;
    const uint64_t wire_total_1l = (uint64_t) hops * (uint64_t) ranks * hop_bytes;
    const double link_mj   = (double) wire_total_1l * cfg_.link_pj_per_byte * 1e-9;
    const double naive_mj  = total_flops_1lyr * cfg_.soc_pj_per_flop * 1e-9 +
                             naive_fp16_gather_bytes * (double) ranks * cfg_.link_pj_per_byte * 1e-9;

    plan.ok                      = true;
    plan.active_ranks            = ranks;
    plan.ring_steps              = ranks;
    plan.tokens_on_soc           = tok_soc;
    plan.tokens_per_enpu         = tok_enpu;
    plan.soc_kv_bytes            = soc_kv_total;
    plan.enpu_kv_bytes           = enpu_kv_total;
    plan.wire_bytes_per_layer    = wire_total_1l;
    plan.overlap_hiding_ratio    = (total_comm_us > 0.0) ? (hidden_comm_us / total_comm_us) : 1.0;
    plan.step_latency_ms         = total_ring_us * 1e-3;
    plan.naive_gather_latency_ms = naive_total_us * 1e-3;
    plan.estimated_mj_per_layer  = cmp_mj + link_mj;
    plan.naive_mj_per_layer      = naive_mj;
    plan.aer_ring_healed         = (any_faulted_ && n_enpu_ok < cfg_.n_enpus);

    stats_.n_plans++;
    if (plan.aer_ring_healed) {
        stats_.n_ring_heals++;
    }
    if (soc_kv_total > stats_.peak_soc_kv_bytes) {
        stats_.peak_soc_kv_bytes = soc_kv_total;
    }
    if (fp16_bytes > hop_bytes && hops > 0u) {
        stats_.total_wire_bytes_saved += (uint64_t) hops * (uint64_t) ranks * (fp16_bytes - hop_bytes);
    }
    return plan;
}

// --- Phase 27: Multi-Model Concurrent PCIe/MHI Virtual-Channel QoS, Power-Rail & Preemption Arbiter ---

bool htp_ext_vc_qos_arbiter::valid_cfg(const htp_ext_vc_qos_config & c) const {
    return std::isfinite(c.soc_power_budget_w) && c.soc_power_budget_w > 0.0 &&
           std::isfinite(c.soc_busy_floor_w) && c.soc_busy_floor_w > 0.0 &&
           c.soc_busy_floor_w <= c.soc_power_budget_w &&
           std::isfinite(c.enpu_power_budget_w) && c.enpu_power_budget_w > 0.0 &&
           std::isfinite(c.pcie_bw_gbps) && c.pcie_bw_gbps > 0.0 &&
           c.soc_vmem_cap_bytes > 0u &&
           std::isfinite(c.skin_limit_c) && c.skin_limit_c > 20.0 &&
           std::isfinite(c.voice_sla_ms) && c.voice_sla_ms > 0.0;
}

htp_ext_vc_qos_arbiter::htp_ext_vc_qos_arbiter(const htp_ext_vc_qos_config & cfg) {
    cfg_ = valid_cfg(cfg) ? cfg : htp_ext_vc_qos_config{};
    if (cfg_.soc_vmem_cap_bytes > SOC_HARD_CEILING_BYTES) {
        cfg_.soc_vmem_cap_bytes = SOC_HARD_CEILING_BYTES;
    }
    reset();
}

void htp_ext_vc_qos_arbiter::reset() {
    for (int i = 0; i < HTP_EXT_VC_COUNT; ++i) {
        slots_[i] = vc_slot{};
    }
    skin_temp_c_ = 34.0;
    enpu_online_ = true;
    stats_       = htp_ext_vc_qos_stats{};
}

bool htp_ext_vc_qos_arbiter::set_thermal_and_rail(double skin_temp_c, double soc_power_budget_w) {
    if (!std::isfinite(skin_temp_c) || skin_temp_c < -20.0 || skin_temp_c > 120.0 ||
        !std::isfinite(soc_power_budget_w) || soc_power_budget_w <= 0.0) {
        stats_.n_invalid_rejects++;
        return false;
    }
    skin_temp_c_            = skin_temp_c;
    cfg_.soc_power_budget_w = soc_power_budget_w;
    if (cfg_.soc_busy_floor_w > cfg_.soc_power_budget_w) {
        cfg_.soc_busy_floor_w = cfg_.soc_power_budget_w;
    }
    return true;
}

void htp_ext_vc_qos_arbiter::set_enpu_online(bool online) {
    enpu_online_ = online;
    if (!online) {
        for (int i = 0; i < HTP_EXT_VC_COUNT; ++i) {
            if (slots_[i].active && slots_[i].on_enpu) {
                slots_[i] = vc_slot{};
            }
        }
    }
}

double htp_ext_vc_qos_arbiter::effective_soc_budget_w() const {
    const double warn_c = cfg_.skin_limit_c - 2.0;
    if (skin_temp_c_ < warn_c) {
        return cfg_.soc_power_budget_w;
    }
    if (skin_temp_c_ >= cfg_.skin_limit_c) {
        return cfg_.soc_busy_floor_w;
    }
    const double frac = (skin_temp_c_ - warn_c) / 2.0;
    return cfg_.soc_power_budget_w - frac * (cfg_.soc_power_budget_w - cfg_.soc_busy_floor_w);
}

double htp_ext_vc_qos_arbiter::active_soc_power_w() const {
    double sum = 0.0;
    for (int i = 0; i < HTP_EXT_VC_COUNT; ++i) {
        if (slots_[i].active && !slots_[i].on_enpu) {
            sum += slots_[i].power_w;
        }
    }
    return sum;
}

double htp_ext_vc_qos_arbiter::active_enpu_power_w() const {
    double sum = 0.0;
    for (int i = 0; i < HTP_EXT_VC_COUNT; ++i) {
        if (slots_[i].active && slots_[i].on_enpu) {
            sum += slots_[i].power_w;
        }
    }
    return sum;
}

uint64_t htp_ext_vc_qos_arbiter::active_soc_vmem_bytes() const {
    uint64_t sum = 0;
    for (int i = 0; i < HTP_EXT_VC_COUNT; ++i) {
        if (slots_[i].active && !slots_[i].on_enpu) {
            sum += slots_[i].vmem_bytes;
        }
    }
    return sum;
}

bool htp_ext_vc_qos_arbiter::complete_vc(htp_ext_vc_id vc) {
    const int idx = (int) vc;
    if (idx < 0 || idx >= HTP_EXT_VC_COUNT) {
        stats_.n_invalid_rejects++;
        return false;
    }
    if (!slots_[idx].active) {
        return false;
    }
    slots_[idx].active     = false;
    slots_[idx].on_enpu    = false;
    slots_[idx].power_w    = 0.0;
    slots_[idx].bw_gbps    = 0.0;
    slots_[idx].vmem_bytes = 0;
    return true;
}

htp_ext_vc_decision htp_ext_vc_qos_arbiter::submit_job(const htp_ext_vc_job & job) {
    htp_ext_vc_decision dec;
    const int vc_idx = (int) job.vc;
    if (vc_idx < 0 || vc_idx >= HTP_EXT_VC_COUNT ||
        !std::isfinite(job.est_power_w) || job.est_power_w <= 0.0 ||
        !std::isfinite(job.est_duration_ms) || job.est_duration_ms <= 0.0 ||
        !std::isfinite(job.deadline_ms) || job.deadline_ms <= 0.0) {
        stats_.n_invalid_rejects++;
        return dec;
    }

    stats_.n_submitted++;
    const bool hot = (skin_temp_c_ >= cfg_.skin_limit_c - 2.0);
    const double soc_budget_w = effective_soc_budget_w();

    // Pause background VC3 under thermal stress to protect SoC skin limit
    if (hot && job.vc == HTP_EXT_VC_ASYNC_BG) {
        dec.throttled_thermal = true;
        stats_.n_thermal_throttles++;
        slots_[vc_idx].skipped_ticks++;
        return dec;
    }

    // Check anti-starvation boost for interactive VC1/VC2
    const bool starved = (job.vc == HTP_EXT_VC_LLM_INTERACTIVE || job.vc == HTP_EXT_VC_VISION_JEV) &&
                         cfg_.max_starvation_ticks > 0u &&
                         slots_[vc_idx].skipped_ticks >= cfg_.max_starvation_ticks;

    // Select target rail: Voice RT defaults to lowest-latency SoC unless prefer_enpu;
    // hot SoC offloads heavy VC1/VC2 onto discrete eNPU when healthy.
    bool use_enpu = false;
    if (enpu_online_) {
        if (job.prefer_enpu && job.vc != HTP_EXT_VC_VOICE_RT) {
            use_enpu = true;
        } else if (hot && job.vc != HTP_EXT_VC_VOICE_RT) {
            use_enpu = true;
            dec.throttled_thermal = true;
            stats_.n_thermal_throttles++;
        } else if (job.prefer_enpu && job.vc == HTP_EXT_VC_VOICE_RT && job.vmem_bytes > cfg_.soc_vmem_cap_bytes) {
            use_enpu = true;
        }
    } else if (job.prefer_enpu) {
        dec.aer_fallback_soc = true;
        stats_.n_aer_failovers++;
    }

    // Enforce CDSP 3.60 GiB hard ceiling on SoC execution
    if (!use_enpu && job.vmem_bytes > cfg_.soc_vmem_cap_bytes) {
        if (enpu_online_) {
            use_enpu = true;
        } else {
            stats_.n_vmem_rejects++;
            slots_[vc_idx].skipped_ticks++;
            return dec;
        }
    }

    auto rail_fits = [&](bool on_enpu) -> bool {
        if (on_enpu) {
            const double avail_w = cfg_.enpu_power_budget_w - active_enpu_power_w() +
                                   (slots_[vc_idx].active && slots_[vc_idx].on_enpu ? slots_[vc_idx].power_w : 0.0);
            return job.est_power_w <= avail_w + 1e-9;
        }
        const double avail_w = soc_budget_w - active_soc_power_w() +
                               (slots_[vc_idx].active && !slots_[vc_idx].on_enpu ? slots_[vc_idx].power_w : 0.0);
        const uint64_t used_vmem = active_soc_vmem_bytes() -
                                   (slots_[vc_idx].active && !slots_[vc_idx].on_enpu ? slots_[vc_idx].vmem_bytes : 0u);
        return (job.est_power_w <= avail_w + 1e-9) &&
               (used_vmem + job.vmem_bytes <= cfg_.soc_vmem_cap_bytes);
    };

    // Preempt strictly lower-priority VCs (highest index first) if needed to admit higher-priority or starved job
    if (!rail_fits(use_enpu)) {
        const int min_victim = starved ? (vc_idx + 1) : (vc_idx + 1);
        for (int v = HTP_EXT_VC_COUNT - 1; v >= min_victim && !rail_fits(use_enpu); --v) {
            if (slots_[v].active && slots_[v].on_enpu == use_enpu) {
                slots_[v].active     = false;
                slots_[v].power_w    = 0.0;
                slots_[v].bw_gbps    = 0.0;
                slots_[v].vmem_bytes = 0;
                dec.preempted_low_vc = true;
                dec.preempted_vc     = (htp_ext_vc_id) v;
                stats_.n_preemptions++;
            }
        }
    }

    // If SoC still doesn't fit and eNPU is online, spill to eNPU (except when Voice RT already failed)
    if (!rail_fits(use_enpu) && !use_enpu && enpu_online_ && rail_fits(true)) {
        use_enpu = true;
    }

    if (!rail_fits(use_enpu)) {
        if (job.vc == HTP_EXT_VC_VOICE_RT) {
            stats_.n_voice_sla_misses++;
        }
        slots_[vc_idx].skipped_ticks++;
        return dec;
    }

    // Allocate PCIe/MHI bandwidth proportional to VC priority weight (VC0=50%, VC1=25%, VC2=15%, VC3=10%)
    static const double k_vc_bw_share[HTP_EXT_VC_COUNT] = { 0.50, 0.25, 0.15, 0.10 };
    double alloc_bw = use_enpu ? (cfg_.pcie_bw_gbps * k_vc_bw_share[vc_idx]) : cfg_.pcie_bw_gbps;
    if (use_enpu && job.vc == HTP_EXT_VC_VOICE_RT) {
        alloc_bw = cfg_.pcie_bw_gbps * 0.70;
    }
    if (alloc_bw < 0.5) {
        alloc_bw = 0.5;
    }

    const double xfer_ms = use_enpu
        ? (((double) job.payload_bytes / (alloc_bw * 1e9)) * 1e3 + 0.04)
        : 0.0;
    const double total_ms = job.est_duration_ms + xfer_ms;
    const double link_mj  = use_enpu ? ((double) job.payload_bytes * 42.0 * 1e-9) : 0.0;
    const double exec_mj  = job.est_power_w * job.est_duration_ms;
    const double sla_lim  = (job.vc == HTP_EXT_VC_VOICE_RT) ? std::min(job.deadline_ms, cfg_.voice_sla_ms) : job.deadline_ms;

    slots_[vc_idx].active        = true;
    slots_[vc_idx].on_enpu       = use_enpu;
    slots_[vc_idx].power_w       = job.est_power_w;
    slots_[vc_idx].bw_gbps       = use_enpu ? alloc_bw : 0.0;
    slots_[vc_idx].vmem_bytes    = use_enpu ? 0u : job.vmem_bytes;
    slots_[vc_idx].skipped_ticks = 0u;

    dec.admitted          = true;
    dec.routed_to_enpu    = use_enpu;
    dec.allocated_bw_gbps = alloc_bw;
    dec.est_latency_ms    = total_ms;
    dec.est_energy_mj     = exec_mj + link_mj;
    dec.sla_met           = (total_ms <= sla_lim);

    stats_.n_admitted++;
    stats_.total_energy_mj += dec.est_energy_mj;
    if (starved) {
        stats_.n_starvation_boosts++;
    }
    if (job.vc == HTP_EXT_VC_VOICE_RT) {
        if (dec.sla_met) {
            stats_.n_voice_sla_hits++;
        } else {
            stats_.n_voice_sla_misses++;
        }
    }
    return dec;
}

// -----------------------------------------------------------------------------
// Phase 28: Continuous Batching & Chunked-Prefill / Decode Piggyback Scheduler
// -----------------------------------------------------------------------------

bool htp_ext_cont_batch_sched::valid_cfg(const htp_ext_cb_config & c) const {
    return c.max_batch_slots > 0u && c.kv_page_tokens > 0u &&
           c.min_chunk_tokens > 0u && c.max_chunk_tokens >= c.min_chunk_tokens &&
           c.kv_bytes_per_page > 0u && c.soc_kv_cap_bytes >= c.kv_bytes_per_page &&
           c.enpu_kv_cap_bytes >= c.kv_bytes_per_page &&
           std::isfinite(c.soc_power_budget_w) && c.soc_power_budget_w > 0.0 &&
           std::isfinite(c.soc_busy_floor_w) && c.soc_busy_floor_w > 0.0 &&
           std::isfinite(c.skin_limit_c) && c.skin_limit_c >= 25.0 && c.skin_limit_c <= 65.0 &&
           std::isfinite(c.pcie_bw_gbps) && c.pcie_bw_gbps > 0.0 &&
           std::isfinite(c.tpot_sla_ms) && c.tpot_sla_ms > 0.0 &&
           std::isfinite(c.defrag_frag_threshold) && c.defrag_frag_threshold > 0.0 && c.defrag_frag_threshold < 1.0;
}

htp_ext_cont_batch_sched::htp_ext_cont_batch_sched(const htp_ext_cb_config & cfg) {
    cfg_ = valid_cfg(cfg) ? cfg : htp_ext_cb_config{};
    if (cfg_.soc_kv_cap_bytes > SOC_HARD_CEILING_BYTES) {
        cfg_.soc_kv_cap_bytes = SOC_HARD_CEILING_BYTES;
    }
}

void htp_ext_cont_batch_sched::reset() {
    seqs_.clear();
    next_soc_page_  = 0;
    next_enpu_page_ = 0;
    skin_temp_c_    = 34.0;
    enpu_online_    = true;
    aer_pending_    = false;
    stats_          = htp_ext_cb_stats{};
}

uint32_t htp_ext_cont_batch_sched::active_count() const {
    return (uint32_t) seqs_.size();
}

uint64_t htp_ext_cont_batch_sched::used_kv_bytes(bool on_enpu) const {
    uint64_t total_pages = 0;
    for (const auto & s : seqs_) {
        if (s.on_enpu == on_enpu) {
            total_pages += (uint64_t) s.pages.size();
        }
    }
    return total_pages * cfg_.kv_bytes_per_page;
}

void htp_ext_cont_batch_sched::update_peaks() {
    const uint64_t soc_b  = used_kv_bytes(false);
    const uint64_t enpu_b = used_kv_bytes(true);
    if (soc_b > stats_.peak_soc_kv_bytes) {
        stats_.peak_soc_kv_bytes = soc_b;
    }
    if (enpu_b > stats_.peak_enpu_kv_bytes) {
        stats_.peak_enpu_kv_bytes = enpu_b;
    }
}

double htp_ext_cont_batch_sched::fragmentation_ratio(bool on_enpu) const {
    uint32_t alloc_pages = 0;
    uint32_t max_page    = 0;
    bool     has_any     = false;
    for (const auto & s : seqs_) {
        if (s.on_enpu != on_enpu) continue;
        for (uint32_t p : s.pages) {
            alloc_pages++;
            if (!has_any || p > max_page) {
                max_page = p;
                has_any  = true;
            }
        }
    }
    if (!has_any || alloc_pages == 0u) {
        return 0.0;
    }
    const uint32_t span = max_page + 1u;
    if (span <= alloc_pages) {
        return 0.0;
    }
    return (double)(span - alloc_pages) / (double) span;
}

uint32_t htp_ext_cont_batch_sched::compact_kv_slabs(bool on_enpu) {
    uint32_t cursor = 0;
    uint32_t moved  = 0;
    for (auto & s : seqs_) {
        if (s.on_enpu != on_enpu) continue;
        for (uint32_t & p : s.pages) {
            if (p != cursor) {
                p = cursor;
                moved++;
            }
            cursor++;
        }
    }
    if (on_enpu) {
        next_enpu_page_ = cursor;
    } else {
        next_soc_page_ = cursor;
    }
    if (moved > 0u) {
        stats_.n_defrag_runs++;
        stats_.n_pages_compacted += moved;
    }
    return moved;
}

bool htp_ext_cont_batch_sched::alloc_pages(seq_slot & slot, uint32_t needed_pages) {
    if (needed_pages <= (uint32_t) slot.pages.size()) {
        return true;
    }
    const uint32_t add = needed_pages - (uint32_t) slot.pages.size();
    const uint64_t cap = slot.on_enpu ? cfg_.enpu_kv_cap_bytes : cfg_.soc_kv_cap_bytes;
    const uint64_t add_bytes = (uint64_t) add * cfg_.kv_bytes_per_page;
    const uint64_t cur_bytes = used_kv_bytes(slot.on_enpu);
    if (cur_bytes > cap || add_bytes > cap - cur_bytes) {
        stats_.n_vmem_rejects++;
        return false;
    }
    uint32_t & next_p = slot.on_enpu ? next_enpu_page_ : next_soc_page_;
    for (uint32_t i = 0u; i < add; ++i) {
        slot.pages.push_back(next_p++);
    }
    update_peaks();
    return true;
}

uint32_t htp_ext_cont_batch_sched::effective_chunk_cap(bool * throttled_out) const {
    uint32_t cap = cfg_.max_chunk_tokens;
    bool throttled = false;
    if (skin_temp_c_ >= cfg_.skin_limit_c - 2.0 || cfg_.soc_power_budget_w <= cfg_.soc_busy_floor_w + 1e-6) {
        cap = std::min(cap, std::max(cfg_.min_chunk_tokens, 128u));
        throttled = true;
    } else if (skin_temp_c_ >= cfg_.skin_limit_c - 4.0 || cfg_.soc_power_budget_w < 1.5) {
        cap = std::min(cap, std::max(cfg_.min_chunk_tokens, 256u));
        throttled = true;
    }
    if (throttled_out) {
        *throttled_out = throttled;
    }
    return cap;
}

bool htp_ext_cont_batch_sched::set_device_state(bool enpu_online, double skin_temp_c, double soc_power_budget_w) {
    if (!std::isfinite(skin_temp_c) || skin_temp_c < -20.0 || skin_temp_c > 120.0 ||
        !std::isfinite(soc_power_budget_w) || soc_power_budget_w <= 0.0) {
        stats_.n_invalid_rejects++;
        return false;
    }
    const bool went_offline = (enpu_online_ && !enpu_online);
    enpu_online_            = enpu_online;
    skin_temp_c_            = skin_temp_c;
    cfg_.soc_power_budget_w = soc_power_budget_w;

    if (went_offline) {
        // Migrate active eNPU sequences onto SoC CDSP within the hard <= 3.60 GiB cap
        uint64_t soc_used = used_kv_bytes(false);
        for (auto it = seqs_.begin(); it != seqs_.end(); ) {
            if (!it->on_enpu) {
                ++it;
                continue;
            }
            const uint64_t seq_bytes = (uint64_t) it->pages.size() * cfg_.kv_bytes_per_page;
            if (seq_bytes <= cfg_.soc_kv_cap_bytes && soc_used <= cfg_.soc_kv_cap_bytes - seq_bytes) {
                it->on_enpu = false;
                for (uint32_t & p : it->pages) {
                    p = next_soc_page_++;
                }
                soc_used += seq_bytes;
                stats_.n_aer_migrations++;
                aer_pending_ = true;
                ++it;
            } else {
                stats_.n_vmem_rejects++;
                it = seqs_.erase(it);
            }
        }
        next_enpu_page_ = 0;
        update_peaks();
    }
    return true;
}

bool htp_ext_cont_batch_sched::admit_request(const htp_ext_cb_request & req) {
    if (req.req_id == 0u || req.prompt_tokens == 0u || req.max_gen_tokens == 0u) {
        stats_.n_invalid_rejects++;
        return false;
    }
    if ((uint32_t) seqs_.size() >= cfg_.max_batch_slots) {
        stats_.n_invalid_rejects++;
        return false;
    }
    for (const auto & s : seqs_) {
        if (s.req_id == req.req_id) {
            stats_.n_invalid_rejects++;
            return false;
        }
    }

    const bool use_enpu = req.prefer_enpu && enpu_online_;
    // Reserve at least 1 initial KV page on admission so OOM fails closed immediately
    const uint32_t init_toks  = std::min(req.prompt_tokens, cfg_.kv_page_tokens);
    const uint32_t init_pages = (init_toks + cfg_.kv_page_tokens - 1u) / cfg_.kv_page_tokens;

    seq_slot slot;
    slot.req_id         = req.req_id;
    slot.state          = HTP_EXT_CB_PREFILL;
    slot.on_enpu        = use_enpu;
    slot.prompt_tokens  = req.prompt_tokens;
    slot.max_gen_tokens = req.max_gen_tokens;

    if (!alloc_pages(slot, init_pages)) {
        return false;
    }
    seqs_.push_back(std::move(slot));
    stats_.n_admitted++;
    return true;
}

bool htp_ext_cont_batch_sched::finish_request(uint64_t req_id) {
    if (req_id == 0u) {
        stats_.n_invalid_rejects++;
        return false;
    }
    for (auto it = seqs_.begin(); it != seqs_.end(); ++it) {
        if (it->req_id == req_id) {
            seqs_.erase(it);
            stats_.n_completed++;
            return true;
        }
    }
    return false;
}

htp_ext_cb_step_plan htp_ext_cont_batch_sched::schedule_step() {
    htp_ext_cb_step_plan plan;
    if (seqs_.empty()) {
        return plan;
    }

    // Compact fragmented paged KV slabs automatically on either tier before allocating new pages
    if (fragmentation_ratio(false) >= cfg_.defrag_frag_threshold) {
        const uint32_t moved = compact_kv_slabs(false);
        if (moved > 0u) {
            plan.defrag_triggered = true;
            plan.pages_compacted += moved;
        }
    }
    if (enpu_online_ && fragmentation_ratio(true) >= cfg_.defrag_frag_threshold) {
        const uint32_t moved = compact_kv_slabs(true);
        if (moved > 0u) {
            plan.defrag_triggered = true;
            plan.pages_compacted += moved;
        }
    }

    bool chunk_throttled = false;
    uint32_t chunk_budget = effective_chunk_cap(&chunk_throttled);
    if (chunk_throttled) {
        plan.thermal_chunk_throttled = true;
        stats_.n_thermal_throttles++;
    }
    if (aer_pending_) {
        plan.aer_migrated_to_soc = true;
        aer_pending_ = false;
    }

    // 1. Schedule all active decode sequences first (1 token/seq) to protect TPOT SLA
    for (auto & s : seqs_) {
        if (s.state != HTP_EXT_CB_DECODE) continue;
        const uint32_t next_toks  = s.prompt_tokens + s.gen_done + 1u;
        const uint32_t need_pages = (next_toks + cfg_.kv_page_tokens - 1u) / cfg_.kv_page_tokens;
        if (!alloc_pages(s, need_pages)) {
            continue;
        }
        s.gen_done++;
        plan.n_decode_seqs++;
        if (s.gen_done >= s.max_gen_tokens) {
            s.state = HTP_EXT_CB_COMPLETE;
        }
    }

    // 2. Piggyback chunked prefill tokens within remaining chunk_budget
    uint32_t rem_chunk = (chunk_budget > plan.n_decode_seqs) ? (chunk_budget - plan.n_decode_seqs) : 0u;
    for (auto & s : seqs_) {
        if (s.state != HTP_EXT_CB_PREFILL || rem_chunk == 0u) continue;
        const uint32_t left  = s.prompt_tokens - s.prefill_done;
        const uint32_t take  = std::min(left, rem_chunk);
        const uint32_t total = s.prefill_done + take;
        const uint32_t need_pages = (total + cfg_.kv_page_tokens - 1u) / cfg_.kv_page_tokens;
        if (!alloc_pages(s, need_pages)) {
            continue;
        }
        s.prefill_done += take;
        rem_chunk      -= take;
        plan.n_prefill_seqs++;
        plan.prefill_chunk_tokens += take;
        if (s.prefill_done >= s.prompt_tokens) {
            s.state = HTP_EXT_CB_DECODE;
        }
    }

    // Reap completed sequences cleanly
    for (auto it = seqs_.begin(); it != seqs_.end(); ) {
        if (it->state == HTP_EXT_CB_COMPLETE) {
            it = seqs_.erase(it);
            stats_.n_completed++;
        } else {
            ++it;
        }
    }

    plan.total_batch_tokens = plan.n_decode_seqs + plan.prefill_chunk_tokens;
    if (plan.total_batch_tokens == 0u) {
        return plan;
    }

    plan.ok          = true;
    plan.piggybacked = (plan.n_decode_seqs > 0u && plan.prefill_chunk_tokens > 0u);
    if (plan.piggybacked) {
        stats_.n_piggyback_steps++;
    }

    // Weight-read amortization energy & latency model:
    // Fixed per-step weight-fetch cost (~11.5 ms on SoC, ~4.2 ms on eNPU) + small per-token compute cost
    bool any_enpu = false;
    for (const auto & s : seqs_) {
        if (s.on_enpu) {
            any_enpu = true;
            break;
        }
    }
    const double base_step_ms  = (any_enpu && enpu_online_) ? 4.2 : 11.5;
    const double per_tok_ms    = (any_enpu && enpu_online_) ? 0.025 : 0.055;
    const double rail_w        = (any_enpu && enpu_online_) ? 3.2 : std::min(cfg_.soc_power_budget_w, 2.2);
    const double defrag_ms     = (double) plan.pages_compacted * ((double) cfg_.kv_bytes_per_page / (cfg_.pcie_bw_gbps * 1e6)) * 0.25;

    plan.est_step_ms    = base_step_ms + per_tok_ms * (double) plan.total_batch_tokens + defrag_ms;
    plan.est_step_mj    = plan.est_step_ms * rail_w;
    plan.est_mj_per_tok = plan.est_step_mj / (double) plan.total_batch_tokens;
    plan.tpot_sla_met   = (plan.est_step_ms <= cfg_.tpot_sla_ms);

    stats_.n_steps++;
    stats_.total_tokens_processed += plan.total_batch_tokens;
    stats_.total_energy_mj        += plan.est_step_mj;
    return plan;
}

// -----------------------------------------------------------------------------
// Phase 29: Layer-Wise Async PCIe/MHI Weight Streaming & Double-Buffered Ping-Pong Prefetch Manager
// -----------------------------------------------------------------------------

uint64_t htp_ext_weight_stream_prefetch_mgr::wire_bytes_for_format(uint64_t raw_fp16_bytes, htp_ext_ws_wire_fmt fmt) {
    if (raw_fp16_bytes == 0u) {
        return 0u;
    }
    switch (fmt) {
        case HTP_EXT_WS_FMT_FP16:   return raw_fp16_bytes;
        case HTP_EXT_WS_FMT_Q4_0:   return std::max<uint64_t>(1u, (raw_fp16_bytes * 9ULL + 31ULL) / 32ULL);
        case HTP_EXT_WS_FMT_Q2_0:   return std::max<uint64_t>(1u, (raw_fp16_bytes * 5ULL + 31ULL) / 32ULL);
        case HTP_EXT_WS_FMT_PTQ1_0: return std::max<uint64_t>(1u, (raw_fp16_bytes + 7ULL) / 8ULL);
        case HTP_EXT_WS_FMT_COUNT:  break;
    }
    return raw_fp16_bytes;
}

bool htp_ext_weight_stream_prefetch_mgr::valid_fmt(htp_ext_ws_wire_fmt fmt) const {
    return fmt == HTP_EXT_WS_FMT_FP16 || fmt == HTP_EXT_WS_FMT_Q4_0 ||
           fmt == HTP_EXT_WS_FMT_Q2_0 || fmt == HTP_EXT_WS_FMT_PTQ1_0;
}

bool htp_ext_weight_stream_prefetch_mgr::valid_cfg(const htp_ext_ws_config & c) const {
    return c.enpu_vram_budget_bytes > 0u &&
           c.soc_vmem_cap_bytes > 0u &&
           std::isfinite(c.pcie_bw_gbps) && c.pcie_bw_gbps > 0.0 &&
           std::isfinite(c.soc_lpddr_bw_gbps) && c.soc_lpddr_bw_gbps > 0.0 &&
           std::isfinite(c.pcie_link_power_w) && c.pcie_link_power_w >= 0.0 &&
           std::isfinite(c.enpu_compute_power_w) && c.enpu_compute_power_w > 0.0 &&
           std::isfinite(c.soc_power_budget_w) && c.soc_power_budget_w > 0.0 &&
           std::isfinite(c.soc_busy_floor_w) && c.soc_busy_floor_w > 0.0 &&
           std::isfinite(c.skin_limit_c) && c.skin_limit_c >= 25.0 && c.skin_limit_c <= 65.0;
}

htp_ext_weight_stream_prefetch_mgr::htp_ext_weight_stream_prefetch_mgr(const htp_ext_ws_config & cfg) {
    if (valid_cfg(cfg)) {
        cfg_ = cfg;
    } else {
        cfg_ = htp_ext_ws_config{};
    }
    if (cfg_.soc_vmem_cap_bytes > SOC_HARD_CEILING_BYTES) {
        cfg_.soc_vmem_cap_bytes = SOC_HARD_CEILING_BYTES;
    }
}

void htp_ext_weight_stream_prefetch_mgr::reset() {
    layers_.clear();
    enpu_online_     = true;
    aer_active_      = false;
    placement_valid_ = false;
    skin_temp_c_     = 34.0;
    enpu_res_bytes_  = 0u;
    enpu_ring_bytes_ = 0u;
    soc_res_bytes_   = 0u;
    soc_ring_bytes_  = 0u;
    stats_           = htp_ext_ws_stats{};
}

htp_ext_ws_wire_fmt htp_ext_weight_stream_prefetch_mgr::effective_fmt(
        const htp_ext_ws_layer_desc & d, bool hot_or_busy) const {
    if (!hot_or_busy || !cfg_.auto_compress_on_hot || d.pin_resident) {
        return d.wire_fmt;
    }
    // Under Orion 42 C skin or 0.8 W busy-rail pressure, step FP16/Q4_0 streamed layers down to Q2_0
    if (d.wire_fmt == HTP_EXT_WS_FMT_FP16 || d.wire_fmt == HTP_EXT_WS_FMT_Q4_0) {
        return HTP_EXT_WS_FMT_Q2_0;
    }
    return d.wire_fmt;
}

bool htp_ext_weight_stream_prefetch_mgr::set_device_state(
        bool enpu_online, double skin_temp_c, double soc_power_budget_w) {
    if (!std::isfinite(skin_temp_c) || skin_temp_c < -20.0 || skin_temp_c > 115.0 ||
        !std::isfinite(soc_power_budget_w) || soc_power_budget_w <= 0.0) {
        stats_.n_invalid_rejects++;
        return false;
    }
    const bool went_offline = (enpu_online_ && !enpu_online);
    enpu_online_            = enpu_online;
    skin_temp_c_            = skin_temp_c;
    cfg_.soc_power_budget_w = soc_power_budget_w;
    if (went_offline) {
        aer_active_ = true;
        stats_.n_aer_failovers++;
        enpu_res_bytes_  = 0u;
        enpu_ring_bytes_ = 0u;
    } else if (enpu_online) {
        aer_active_ = false;
    }
    placement_valid_ = false;
    return true;
}

bool htp_ext_weight_stream_prefetch_mgr::register_layer(const htp_ext_ws_layer_desc & desc) {
    if (desc.raw_fp16_bytes == 0u || !valid_fmt(desc.wire_fmt) ||
        !std::isfinite(desc.compute_ms_enpu) || desc.compute_ms_enpu <= 0.0 ||
        !std::isfinite(desc.compute_ms_soc) || desc.compute_ms_soc <= 0.0) {
        stats_.n_invalid_rejects++;
        return false;
    }
    for (const auto & s : layers_) {
        if (s.desc.layer_id == desc.layer_id) {
            stats_.n_invalid_rejects++;
            return false;
        }
    }
    layer_slot slot;
    slot.desc        = desc;
    layers_.push_back(slot);
    placement_valid_ = false;
    return true;
}

bool htp_ext_weight_stream_prefetch_mgr::set_layer_wire_format(uint32_t layer_id, htp_ext_ws_wire_fmt fmt) {
    if (!valid_fmt(fmt)) {
        stats_.n_invalid_rejects++;
        return false;
    }
    for (auto & s : layers_) {
        if (s.desc.layer_id == layer_id) {
            s.desc.wire_fmt  = fmt;
            placement_valid_ = false;
            return true;
        }
    }
    stats_.n_invalid_rejects++;
    return false;
}

bool htp_ext_weight_stream_prefetch_mgr::plan_placement() {
    if (layers_.empty()) {
        stats_.n_invalid_rejects++;
        return false;
    }

    const bool hot_or_busy = (skin_temp_c_ >= cfg_.skin_limit_c - 2.0) ||
                             (cfg_.soc_power_budget_w <= cfg_.soc_busy_floor_w);
    const uint64_t cap = enpu_online_ ? cfg_.enpu_vram_budget_bytes
                                      : std::min(cfg_.soc_vmem_cap_bytes, SOC_HARD_CEILING_BYTES);

    uint64_t total_all = 0u;
    uint64_t max_non_pinned = 0u;
    for (auto & s : layers_) {
        const uint64_t wb = wire_bytes_for_format(s.desc.raw_fp16_bytes, effective_fmt(s.desc, hot_or_busy));
        if (wb > UINT64_MAX - total_all) {
            stats_.n_vmem_rejects++;
            return false;
        }
        total_all += wb;
        if (!s.desc.pin_resident && wb > max_non_pinned) {
            max_non_pinned = wb;
        }
        s.resident       = false;
        s.ping_pong_slot = 0u;
    }

    // Fast path: full model fits resident with zero streaming ring needed
    if (total_all <= cap) {
        for (auto & s : layers_) {
            s.resident = true;
        }
        if (enpu_online_) {
            enpu_res_bytes_  = total_all;
            enpu_ring_bytes_ = 0u;
            soc_res_bytes_   = 0u;
            soc_ring_bytes_  = 0u;
            if (enpu_res_bytes_ > stats_.peak_enpu_vram_bytes) stats_.peak_enpu_vram_bytes = enpu_res_bytes_;
        } else {
            soc_res_bytes_   = total_all;
            soc_ring_bytes_  = 0u;
            enpu_res_bytes_  = 0u;
            enpu_ring_bytes_ = 0u;
            if (soc_res_bytes_ > stats_.peak_soc_vmem_bytes) stats_.peak_soc_vmem_bytes = soc_res_bytes_;
        }
        placement_valid_ = true;
        return true;
    }

    // Reserve 2-slot double-buffered ping-pong staging ring for streamed layers
    if (max_non_pinned == 0u || max_non_pinned > cap / 2ULL) {
        stats_.n_vmem_rejects++;
        placement_valid_ = false;
        return false;
    }
    const uint64_t ring_bytes = 2ULL * max_non_pinned;
    const uint64_t res_cap    = cap - ring_bytes;
    uint64_t       res_used   = 0u;

    // 1. Place pinned layers first (fail closed if pinned layers + ping-pong ring exceed cap)
    for (auto & s : layers_) {
        if (!s.desc.pin_resident) continue;
        const uint64_t wb = wire_bytes_for_format(s.desc.raw_fp16_bytes, effective_fmt(s.desc, hot_or_busy));
        if (wb > res_cap || res_used > res_cap - wb) {
            stats_.n_vmem_rejects++;
            placement_valid_ = false;
            return false;
        }
        s.resident = true;
        res_used  += wb;
    }

    // 2. Pack remaining layers into resident budget; spill overflow into double-buffered ping-pong stream
    uint8_t next_slot = 0u;
    for (auto & s : layers_) {
        if (s.resident) continue;
        const uint64_t wb = wire_bytes_for_format(s.desc.raw_fp16_bytes, effective_fmt(s.desc, hot_or_busy));
        if (wb <= res_cap && res_used <= res_cap - wb) {
            s.resident = true;
            res_used  += wb;
        } else {
            s.resident       = false;
            s.ping_pong_slot = next_slot;
            next_slot       ^= 1u;
        }
    }

    const uint64_t total_mem = res_used + ring_bytes;
    if (enpu_online_) {
        enpu_res_bytes_  = res_used;
        enpu_ring_bytes_ = ring_bytes;
        soc_res_bytes_   = 0u;
        soc_ring_bytes_  = 0u;
        if (total_mem > stats_.peak_enpu_vram_bytes) stats_.peak_enpu_vram_bytes = total_mem;
    } else {
        soc_res_bytes_   = res_used;
        soc_ring_bytes_  = ring_bytes;
        enpu_res_bytes_  = 0u;
        enpu_ring_bytes_ = 0u;
        if (total_mem > stats_.peak_soc_vmem_bytes) stats_.peak_soc_vmem_bytes = total_mem;
    }
    placement_valid_ = true;
    return true;
}

uint64_t htp_ext_weight_stream_prefetch_mgr::planned_resident_bytes(bool on_enpu) const {
    return on_enpu ? enpu_res_bytes_ : soc_res_bytes_;
}

uint64_t htp_ext_weight_stream_prefetch_mgr::planned_ring_bytes(bool on_enpu) const {
    return on_enpu ? enpu_ring_bytes_ : soc_ring_bytes_;
}

htp_ext_ws_step_result htp_ext_weight_stream_prefetch_mgr::execute_token_pass() {
    htp_ext_ws_step_result res;
    if (layers_.empty()) {
        stats_.n_invalid_rejects++;
        return res;
    }
    if (!placement_valid_ && !plan_placement()) {
        return res;
    }

    const bool hot_or_busy = (skin_temp_c_ >= cfg_.skin_limit_c - 2.0) ||
                             (cfg_.soc_power_budget_w <= cfg_.soc_busy_floor_w);
    res.on_enpu              = enpu_online_;
    res.aer_failover_active  = aer_active_;
    res.thermal_paced        = hot_or_busy;
    res.resident_bytes       = enpu_online_ ? enpu_res_bytes_ : soc_res_bytes_;
    res.ping_pong_ring_bytes = enpu_online_ ? enpu_ring_bytes_ : soc_ring_bytes_;

    // Effective link/bus bandwidth (thermal pacing scales transfer rate down 25% when skin is hot)
    const double base_bw_gbps = enpu_online_ ? cfg_.pcie_bw_gbps : cfg_.soc_lpddr_bw_gbps;
    const double eff_bw_gbps  = hot_or_busy ? (base_bw_gbps * 0.75) : base_bw_gbps;
    const double bytes_per_ms = eff_bw_gbps * 1.0e6;
    const double compute_mult = (!enpu_online_ && hot_or_busy) ? 1.35 : 1.0;

    // Ping-pong overlap pipeline: while layer L computes in slot (s), layer L+1 prefetches into slot (s^1)
    double prev_compute_ms = 0.0;
    for (size_t i = 0; i < layers_.size(); ++i) {
        const auto & s  = layers_[i];
        const double cm = (enpu_online_ ? s.desc.compute_ms_enpu : s.desc.compute_ms_soc) * compute_mult;

        if (s.resident) {
            res.n_resident_layers++;
            res.total_compute_ms += cm;
            prev_compute_ms       = cm;
        } else {
            const uint64_t wb    = wire_bytes_for_format(s.desc.raw_fp16_bytes, effective_fmt(s.desc, hot_or_busy));
            const double dma_ms  = (double) wb / bytes_per_ms;
            // Layer 0 cannot overlap with a preceding layer; layers >= 1 overlap with prev_compute_ms
            const double hidden  = (i > 0u) ? std::min(dma_ms, prev_compute_ms) : 0.0;
            const double stall   = std::max(0.0, dma_ms - hidden);

            res.n_streamed_layers++;
            res.total_streamed_bytes += wb;
            res.total_dma_ms         += dma_ms;
            res.hidden_dma_ms        += hidden;
            res.exposed_stall_ms     += stall;
            res.total_compute_ms     += cm;
            prev_compute_ms           = cm;
            stats_.n_streamed_transfers++;
            stats_.total_wire_bytes  += wb;
        }
    }

    res.ok               = true;
    res.overlap_ratio    = (res.total_dma_ms > 1e-12) ? (res.hidden_dma_ms / res.total_dma_ms) : 1.0;
    res.token_latency_ms = res.total_compute_ms + res.exposed_stall_ms;
    res.est_tok_per_sec  = (res.token_latency_ms > 1e-12) ? (1000.0 / res.token_latency_ms) : 0.0;

    const double comp_w = enpu_online_ ? cfg_.enpu_compute_power_w
                                       : std::min(cfg_.soc_power_budget_w, 2.2);
    const double link_w = enpu_online_ ? cfg_.pcie_link_power_w : 0.35;
    res.est_link_mj     = res.total_dma_ms * link_w;
    res.est_total_mj    = res.token_latency_ms * comp_w + res.est_link_mj;

    stats_.n_tokens_executed++;
    if (hot_or_busy) {
        stats_.n_thermal_paced_steps++;
    }
    stats_.total_energy_mj += res.est_total_mj;
    return res;
}

// -----------------------------------------------------------------------------
// Phase 30: Elastic Multi-Session VRAM/CDSP Partition Rebalancer
// -----------------------------------------------------------------------------

bool htp_ext_elastic_vram_rebalancer::valid_cfg(const htp_ext_er_config & c) const {
    return c.n_enpus >= 1u && c.n_enpus <= 4u &&
           c.soc_vmem_cap_bytes > 0u &&
           c.enpu_vram_bytes_each > 0u &&
           std::isfinite(c.pcie_bw_gbps) && c.pcie_bw_gbps > 0.0 &&
           std::isfinite(c.pcie_link_power_w) && c.pcie_link_power_w >= 0.0 &&
           std::isfinite(c.soc_power_budget_w) && c.soc_power_budget_w > 0.0 &&
           std::isfinite(c.soc_busy_floor_w) && c.soc_busy_floor_w > 0.0 &&
           std::isfinite(c.skin_limit_c) && c.skin_limit_c >= 25.0 && c.skin_limit_c <= 65.0 &&
           std::isfinite(c.rebalance_overhead_ms) && c.rebalance_overhead_ms >= 0.0;
}

bool htp_ext_elastic_vram_rebalancer::valid_cls(htp_ext_er_session_class cls) const {
    return (uint32_t) cls < (uint32_t) HTP_EXT_ER_CLASS_COUNT;
}

bool htp_ext_elastic_vram_rebalancer::valid_tier(htp_ext_er_kv_tier tier) const {
    return (uint32_t) tier < (uint32_t) HTP_EXT_ER_KV_TIER_COUNT;
}

uint64_t htp_ext_elastic_vram_rebalancer::kv_bytes_for_tier(uint64_t kv_fp16_bytes, htp_ext_er_kv_tier tier) {
    if (kv_fp16_bytes == 0u) return 0u;
    switch (tier) {
        case HTP_EXT_ER_KV_FP16:       return kv_fp16_bytes;
        case HTP_EXT_ER_KV_SPLITZIP:   return (kv_fp16_bytes / 4ULL) * 3ULL + ((kv_fp16_bytes % 4ULL) * 3ULL + 3ULL) / 4ULL;
        case HTP_EXT_ER_KV_QJL_2BIT:   return (kv_fp16_bytes + 3ULL) / 4ULL;
        case HTP_EXT_ER_KV_TURBO_2BIT: return (kv_fp16_bytes / 32ULL) * 5ULL + ((kv_fp16_bytes % 32ULL) * 5ULL + 31ULL) / 32ULL;
        case HTP_EXT_ER_KV_TIER_COUNT: break;
    }
    return kv_fp16_bytes;
}

htp_ext_elastic_vram_rebalancer::htp_ext_elastic_vram_rebalancer(const htp_ext_er_config & cfg) {
    cfg_ = valid_cfg(cfg) ? cfg : htp_ext_er_config{};
    if (cfg_.soc_vmem_cap_bytes > SOC_HARD_CEILING_BYTES) {
        cfg_.soc_vmem_cap_bytes = SOC_HARD_CEILING_BYTES;
    }
    enpu_online_.assign(cfg_.n_enpus, true);
}

void htp_ext_elastic_vram_rebalancer::reset() {
    enpu_online_.assign(cfg_.n_enpus, true);
    sessions_.clear();
    skin_temp_c_ = 34.0;
    aer_pending_ = false;
    stats_       = htp_ext_er_stats{};
}

uint64_t htp_ext_elastic_vram_rebalancer::session_footprint(const session_entry & s) const {
    const uint64_t kv_b = kv_bytes_for_tier(s.desc.kv_fp16_bytes, s.desc.kv_tier);
    if (kv_b > UINT64_MAX - s.desc.weight_bytes) {
        return UINT64_MAX;
    }
    return s.desc.weight_bytes + kv_b;
}

uint64_t htp_ext_elastic_vram_rebalancer::node_cap(int32_t node_id) const {
    if (node_id == NODE_SOC) {
        return std::min(cfg_.soc_vmem_cap_bytes, SOC_HARD_CEILING_BYTES);
    }
    if (node_id >= 0 && (size_t) node_id < enpu_online_.size() && enpu_online_[(size_t) node_id]) {
        return cfg_.enpu_vram_bytes_each;
    }
    return 0u;
}

uint32_t htp_ext_elastic_vram_rebalancer::healthy_enpu_count() const {
    uint32_t cnt = 0u;
    for (bool ok : enpu_online_) {
        if (ok) cnt++;
    }
    return cnt;
}

uint64_t htp_ext_elastic_vram_rebalancer::node_used_bytes(int32_t node_id) const {
    uint64_t sum = 0u;
    for (const auto & s : sessions_) {
        if (s.active && s.node_id == node_id) {
            const uint64_t fp = session_footprint(s);
            sum = (fp > UINT64_MAX - sum) ? UINT64_MAX : (sum + fp);
        }
    }
    return sum;
}

int32_t htp_ext_elastic_vram_rebalancer::find_best_enpu(uint64_t needed_bytes, int32_t exclude_node) const {
    int32_t  best      = NODE_UNPLACED;
    uint64_t best_free = 0u;
    for (uint32_t i = 0u; i < enpu_online_.size(); ++i) {
        const int32_t nid = (int32_t) i;
        if (!enpu_online_[i] || nid == exclude_node) continue;
        const uint64_t cap  = cfg_.enpu_vram_bytes_each;
        const uint64_t used = node_used_bytes(nid);
        if (used <= cap && needed_bytes <= cap - used) {
            const uint64_t avail = cap - used;
            if (best == NODE_UNPLACED || avail > best_free) {
                best      = nid;
                best_free = avail;
            }
        }
    }
    return best;
}

htp_ext_elastic_vram_rebalancer::session_entry * htp_ext_elastic_vram_rebalancer::find_session(uint32_t session_id) {
    for (auto & s : sessions_) {
        if (s.desc.session_id == session_id) return &s;
    }
    return nullptr;
}

const htp_ext_elastic_vram_rebalancer::session_entry * htp_ext_elastic_vram_rebalancer::find_session(uint32_t session_id) const {
    for (const auto & s : sessions_) {
        if (s.desc.session_id == session_id) return &s;
    }
    return nullptr;
}

int32_t htp_ext_elastic_vram_rebalancer::session_node(uint32_t session_id) const {
    const auto * s = find_session(session_id);
    return (s && s->active) ? s->node_id : NODE_UNPLACED;
}

htp_ext_er_kv_tier htp_ext_elastic_vram_rebalancer::session_kv_tier(uint32_t session_id) const {
    const auto * s = find_session(session_id);
    return s ? s->desc.kv_tier : HTP_EXT_ER_KV_FP16;
}

bool htp_ext_elastic_vram_rebalancer::session_active(uint32_t session_id) const {
    const auto * s = find_session(session_id);
    return s != nullptr && s->active;
}

bool htp_ext_elastic_vram_rebalancer::set_device_state(double skin_temp_c, double soc_power_budget_w) {
    if (!std::isfinite(skin_temp_c) || skin_temp_c < -20.0 || skin_temp_c > 120.0 ||
        !std::isfinite(soc_power_budget_w) || soc_power_budget_w <= 0.0) {
        stats_.n_invalid_rejects++;
        return false;
    }
    skin_temp_c_            = skin_temp_c;
    cfg_.soc_power_budget_w = soc_power_budget_w;
    return true;
}

bool htp_ext_elastic_vram_rebalancer::set_enpu_health(uint32_t enpu_idx, bool online) {
    if (enpu_idx >= enpu_online_.size()) {
        stats_.n_invalid_rejects++;
        return false;
    }
    if (enpu_online_[enpu_idx] && !online) {
        enpu_online_[enpu_idx] = false;
        const int32_t lost_nid = (int32_t) enpu_idx;
        for (auto & s : sessions_) {
            if (s.active && s.node_id == lost_nid) {
                s.node_id   = NODE_UNPLACED;
                s.displaced = true;
                aer_pending_ = true;
            }
        }
    } else {
        enpu_online_[enpu_idx] = online;
    }
    return true;
}

bool htp_ext_elastic_vram_rebalancer::admit_session(const htp_ext_er_session_desc & desc) {
    if (desc.session_id == 0u || !valid_cls(desc.cls) || !valid_tier(desc.kv_tier) ||
        !valid_tier(desc.max_kv_tier) || (uint32_t) desc.kv_tier > (uint32_t) desc.max_kv_tier ||
        (desc.weight_bytes == 0u && desc.kv_fp16_bytes == 0u)) {
        stats_.n_invalid_rejects++;
        return false;
    }
    if (find_session(desc.session_id) != nullptr) {
        stats_.n_invalid_rejects++;
        return false;
    }

    session_entry e;
    e.desc = desc;
    if (e.desc.cls == HTP_EXT_ER_VOICE_RT) {
        e.desc.pin_no_evict = true;
        e.desc.prefer_soc   = true;
    }

    const uint64_t fp = session_footprint(e);
    const bool hot_or_busy = (skin_temp_c_ >= cfg_.skin_limit_c - 2.0) ||
                             (cfg_.soc_power_budget_w <= cfg_.soc_busy_floor_w);

    // Choose initial node: Voice RT always targets SoC; others target eNPU when hot/busy or not prefer_soc
    int32_t target = NODE_UNPLACED;
    if (e.desc.cls == HTP_EXT_ER_VOICE_RT || (e.desc.prefer_soc && !hot_or_busy)) {
        const uint64_t soc_cap  = node_cap(NODE_SOC);
        const uint64_t soc_used = node_used_bytes(NODE_SOC);
        if (soc_used <= soc_cap && fp <= soc_cap - soc_used) {
            target = NODE_SOC;
        }
    }
    if (target == NODE_UNPLACED) {
        target = find_best_enpu(fp, NODE_UNPLACED);
    }
    if (target == NODE_UNPLACED) {
        const uint64_t soc_cap  = node_cap(NODE_SOC);
        const uint64_t soc_used = node_used_bytes(NODE_SOC);
        if (soc_used <= soc_cap && fp <= soc_cap - soc_used) {
            target = NODE_SOC;
        }
    }
    if (target == NODE_UNPLACED) {
        // Admit displaced onto preferred target so rebalance() can step down KV tiers or evict low-priority slack
        target = (e.desc.cls == HTP_EXT_ER_VOICE_RT || healthy_enpu_count() == 0u) ? NODE_SOC : find_best_enpu(0u, NODE_UNPLACED);
        if (target == NODE_UNPLACED) {
            target = NODE_SOC;
        }
    }

    e.node_id = target;
    e.active  = true;
    sessions_.push_back(e);

    const uint64_t soc_now = node_used_bytes(NODE_SOC);
    if (soc_now <= node_cap(NODE_SOC) && soc_now > stats_.peak_soc_vmem_bytes) {
        stats_.peak_soc_vmem_bytes = soc_now;
    }
    return true;
}

bool htp_ext_elastic_vram_rebalancer::grow_session_kv(uint32_t session_id, uint64_t delta_fp16_bytes) {
    if (session_id == 0u || delta_fp16_bytes == 0u) {
        stats_.n_invalid_rejects++;
        return false;
    }
    auto * s = find_session(session_id);
    if (!s || !s->active || delta_fp16_bytes > UINT64_MAX - s->desc.kv_fp16_bytes) {
        stats_.n_invalid_rejects++;
        return false;
    }
    s->desc.kv_fp16_bytes += delta_fp16_bytes;
    return true;
}

bool htp_ext_elastic_vram_rebalancer::release_session(uint32_t session_id) {
    if (session_id == 0u) {
        stats_.n_invalid_rejects++;
        return false;
    }
    for (auto it = sessions_.begin(); it != sessions_.end(); ++it) {
        if (it->desc.session_id == session_id) {
            sessions_.erase(it);
            return true;
        }
    }
    stats_.n_invalid_rejects++;
    return false;
}

htp_ext_er_rebalance_result htp_ext_elastic_vram_rebalancer::rebalance() {
    htp_ext_er_rebalance_result res;
    const bool hot_or_busy = (skin_temp_c_ >= cfg_.skin_limit_c - 2.0) ||
                             (cfg_.soc_power_budget_w <= cfg_.soc_busy_floor_w);

    // 1. Orion thermal / 0.8 W busy-rail offload: move non-VOICE_RT sessions off SoC onto healthy eNPUs
    if (hot_or_busy && healthy_enpu_count() > 0u) {
        for (auto & s : sessions_) {
            if (!s.active || s.node_id != NODE_SOC || s.desc.cls == HTP_EXT_ER_VOICE_RT) {
                continue;
            }
            const uint64_t fp = session_footprint(s);
            const int32_t dst = find_best_enpu(fp, NODE_SOC);
            if (dst != NODE_UNPLACED) {
                s.node_id = dst;
                res.thermal_offloaded = true;
                res.n_sessions_migrated++;
                res.migrated_bytes += fp;
                stats_.n_migrations++;
                stats_.n_thermal_offloads++;
            }
        }
    }

    // 2. Redistribute AER-displaced sessions onto surviving healthy eNPUs or SoC (stepping down KV tier if needed)
    for (auto & s : sessions_) {
        if (!s.active || !s.displaced) continue;
        int32_t dst = find_best_enpu(session_footprint(s), NODE_UNPLACED);
        while (dst == NODE_UNPLACED && (uint32_t) s.desc.kv_tier < (uint32_t) s.desc.max_kv_tier) {
            s.desc.kv_tier = (htp_ext_er_kv_tier) ((uint32_t) s.desc.kv_tier + 1u);
            res.n_kv_tier_stepdowns++;
            stats_.n_kv_tier_stepdowns++;
            dst = find_best_enpu(session_footprint(s), NODE_UNPLACED);
        }
        if (dst == NODE_UNPLACED) {
            // Try SoC CDSP <= 3.60 GiB ceiling
            const uint64_t soc_cap  = node_cap(NODE_SOC);
            const uint64_t soc_used = node_used_bytes(NODE_SOC);
            if (soc_used <= soc_cap && session_footprint(s) <= soc_cap - soc_used) {
                dst = NODE_SOC;
            }
        }
        if (dst != NODE_UNPLACED) {
            const uint64_t fp = session_footprint(s);
            s.node_id   = dst;
            s.displaced = false;
            res.aer_redistributed = true;
            res.n_sessions_migrated++;
            res.migrated_bytes += fp;
            stats_.n_migrations++;
            stats_.n_aer_redistributions++;
        } else {
            // Place on SoC temporarily so capacity enforcement below can reclaim/step-down lower-priority peers
            s.node_id   = NODE_SOC;
            s.displaced = false;
            res.aer_redistributed = true;
            stats_.n_aer_redistributions++;
        }
    }
    aer_pending_ = false;

    // 3. Enforce per-node capacity across SoC and every healthy eNPU:
    //    (a) step down KV tiers lowest-priority first, (b) migrate to peer with slack, (c) evict unpinned low-priority
    std::vector<int32_t> nodes;
    nodes.push_back(NODE_SOC);
    for (uint32_t i = 0u; i < enpu_online_.size(); ++i) {
        if (enpu_online_[i]) nodes.push_back((int32_t) i);
    }

    for (int32_t nid : nodes) {
        const uint64_t cap = node_cap(nid);
        // 3a. KV tier step-down loop (BG -> VISION -> LLM -> VOICE_RT if allowed)
        bool progressed = true;
        while (node_used_bytes(nid) > cap && progressed) {
            progressed = false;
            for (int cls = (int) HTP_EXT_ER_BG_BATCH; cls >= (int) HTP_EXT_ER_VOICE_RT && node_used_bytes(nid) > cap; --cls) {
                for (auto & s : sessions_) {
                    if (!s.active || s.node_id != nid || (int) s.desc.cls != cls) continue;
                    if ((uint32_t) s.desc.kv_tier < (uint32_t) s.desc.max_kv_tier && s.desc.kv_fp16_bytes > 0u) {
                        s.desc.kv_tier = (htp_ext_er_kv_tier) ((uint32_t) s.desc.kv_tier + 1u);
                        res.n_kv_tier_stepdowns++;
                        stats_.n_kv_tier_stepdowns++;
                        progressed = true;
                        if (node_used_bytes(nid) <= cap) break;
                    }
                }
            }
        }

        // 3b. Migrate movable sessions to another healthy node with slack
        if (node_used_bytes(nid) > cap) {
            for (int cls = (int) HTP_EXT_ER_BG_BATCH; cls >= (int) HTP_EXT_ER_LLM_LONG_CTX && node_used_bytes(nid) > cap; --cls) {
                for (auto & s : sessions_) {
                    if (!s.active || s.node_id != nid || (int) s.desc.cls != cls) continue;
                    const uint64_t fp = session_footprint(s);
                    int32_t dst = find_best_enpu(fp, nid);
                    if (dst == NODE_UNPLACED && nid != NODE_SOC && !hot_or_busy) {
                        const uint64_t soc_cap  = node_cap(NODE_SOC);
                        const uint64_t soc_used = node_used_bytes(NODE_SOC);
                        if (soc_used <= soc_cap && fp <= soc_cap - soc_used) {
                            dst = NODE_SOC;
                        }
                    }
                    if (dst != NODE_UNPLACED) {
                        s.node_id = dst;
                        res.n_sessions_migrated++;
                        res.migrated_bytes += fp;
                        stats_.n_migrations++;
                    }
                }
            }
        }

        // 3c. Evict lowest-priority unpinned sessions (never evict VOICE_RT or pin_no_evict)
        if (node_used_bytes(nid) > cap) {
            for (int cls = (int) HTP_EXT_ER_BG_BATCH; cls >= (int) HTP_EXT_ER_LLM_LONG_CTX && node_used_bytes(nid) > cap; --cls) {
                for (auto & s : sessions_) {
                    if (!s.active || s.node_id != nid || (int) s.desc.cls != cls || s.desc.pin_no_evict) continue;
                    s.active  = false;
                    s.node_id = NODE_UNPLACED;
                    res.n_sessions_evicted++;
                    stats_.n_evictions++;
                    if (node_used_bytes(nid) <= cap) break;
                }
            }
        }
    }

    // Check invariants and compute telemetry
    res.soc_used_bytes = node_used_bytes(NODE_SOC);
    uint64_t enpu_sum  = 0u;
    bool all_within_cap = (res.soc_used_bytes <= node_cap(NODE_SOC));
    for (uint32_t i = 0u; i < enpu_online_.size(); ++i) {
        if (!enpu_online_[i]) continue;
        const uint64_t u = node_used_bytes((int32_t) i);
        enpu_sum += u;
        if (u > cfg_.enpu_vram_bytes_each) {
            all_within_cap = false;
        }
    }
    res.total_enpu_used_bytes = enpu_sum;

    for (const auto & s : sessions_) {
        if (s.active) res.n_active_sessions++;
    }

    const double bytes_per_ms = cfg_.pcie_bw_gbps * 1.0e6;
    res.migration_ms          = (res.migrated_bytes > 0u)
                                ? (cfg_.rebalance_overhead_ms + (double) res.migrated_bytes / bytes_per_ms)
                                : 0.0;
    res.migration_mj          = res.migration_ms * cfg_.pcie_link_power_w;
    res.n_voice_rt_evictions  = 0u;
    res.ok                    = all_within_cap;

    stats_.n_rebalances++;
    stats_.total_migrated_bytes += res.migrated_bytes;
    stats_.total_migration_mj   += res.migration_mj;
    if (res.soc_used_bytes <= SOC_HARD_CEILING_BYTES && res.soc_used_bytes > stats_.peak_soc_vmem_bytes) {
        stats_.peak_soc_vmem_bytes = res.soc_used_bytes;
    }
    return res;
}

// ============================================================================
// Phase 31: Multi-Session Speculative Eagle-3/MTP Tree Batch Verifier &
//           Dynamic Draft-Depth mJ/token Governor (SoC + Discrete eNPUs)
// ============================================================================

bool htp_ext_spec_tree_batch_sched::valid_cfg(const htp_ext_st_config & c) const {
    if (c.n_enpus == 0u || c.n_enpus > 16u) return false;
    if (c.max_draft_depth == 0u || c.max_draft_depth > MAX_DRAFT_DEPTH_LIMIT) return false;
    if (c.max_tree_width == 0u || c.max_tree_width > MAX_TREE_WIDTH_LIMIT) return false;
    if (c.max_verify_batch_tokens == 0u) return false;
    if (c.soc_vmem_ceiling_bytes == 0u || c.soc_vmem_ceiling_bytes > SOC_HARD_CEILING_BYTES) return false;
    if (!std::isfinite(c.min_alpha_spec) || c.min_alpha_spec <= 0.0 || c.min_alpha_spec >= 1.0) return false;
    if (!std::isfinite(c.ewma_decay) || c.ewma_decay <= 0.0 || c.ewma_decay > 1.0) return false;
    if (!std::isfinite(c.pcie_bw_gbps) || c.pcie_bw_gbps <= 0.0) return false;
    if (!std::isfinite(c.pcie_link_power_w) || c.pcie_link_power_w < 0.0) return false;
    if (!std::isfinite(c.soc_ar_mj_per_tok) || c.soc_ar_mj_per_tok <= 0.0) return false;
    if (!std::isfinite(c.soc_draft_mj_per_tok) || c.soc_draft_mj_per_tok <= 0.0) return false;
    if (!std::isfinite(c.enpu_verify_base_mj) || c.enpu_verify_base_mj < 0.0) return false;
    if (!std::isfinite(c.enpu_verify_per_tok_mj) || c.enpu_verify_per_tok_mj <= 0.0) return false;
    if (!std::isfinite(c.soc_fallback_verify_per_tok_mj) || c.soc_fallback_verify_per_tok_mj <= 0.0) return false;
    if (!std::isfinite(c.skin_warn_c) || !std::isfinite(c.skin_limit_c) || c.skin_warn_c >= c.skin_limit_c) return false;
    if (!std::isfinite(c.soc_budget_busy_w) || !std::isfinite(c.soc_budget_quiet_w) ||
        c.soc_budget_busy_w <= 0.0 || c.soc_budget_quiet_w < c.soc_budget_busy_w) return false;
    return true;
}

bool htp_ext_spec_tree_batch_sched::valid_cls(htp_ext_st_session_class cls) const {
    return static_cast<uint32_t>(cls) < static_cast<uint32_t>(htp_ext_st_session_class::COUNT);
}

bool htp_ext_spec_tree_batch_sched::valid_codec(htp_ext_st_wire_codec codec) const {
    return static_cast<uint32_t>(codec) < static_cast<uint32_t>(htp_ext_st_wire_codec::COUNT);
}

htp_ext_spec_tree_batch_sched::htp_ext_spec_tree_batch_sched(const htp_ext_st_config & cfg) {
    cfg_ = valid_cfg(cfg) ? cfg : htp_ext_st_config{};
    enpu_online_.assign(cfg_.n_enpus, true);
}

double htp_ext_spec_tree_batch_sched::wire_ratio(htp_ext_st_wire_codec codec) {
    switch (codec) {
        case htp_ext_st_wire_codec::FP16:   return 1.0;
        case htp_ext_st_wire_codec::Q8:     return 0.5;
        case htp_ext_st_wire_codec::W158A4: return 0.25;
        case htp_ext_st_wire_codec::COUNT:  break;
    }
    return 1.0;
}

double htp_ext_spec_tree_batch_sched::expected_accepted_tokens(double alpha, uint32_t depth, uint32_t width) {
    if (!std::isfinite(alpha) || alpha <= 0.0 || depth == 0u || width == 0u) {
        return 1.0;
    }
    const double a_clamped = std::min(alpha, 0.99);
    // Wider tree branches raise effective per-level acceptance via top-w candidate coverage
    const double eff_a = (width > 1u)
        ? (1.0 - std::pow(1.0 - a_clamped, 1.0 + 0.35 * std::log2((double) width)))
        : a_clamped;
    double sum = 1.0;
    double p   = 1.0;
    for (uint32_t i = 0u; i < depth; ++i) {
        p *= eff_a;
        sum += p;
    }
    return std::min(sum, 1.0 + (double) depth);
}

void htp_ext_spec_tree_batch_sched::reset() {
    enpu_online_.assign(cfg_.n_enpus, true);
    sessions_.clear();
    skin_temp_c_        = 34.0;
    soc_power_budget_w_ = cfg_.soc_budget_quiet_w;
    rr_cursor_          = 0u;
    stats_              = htp_ext_st_stats{};
}

htp_ext_spec_tree_batch_sched::session_entry * htp_ext_spec_tree_batch_sched::find_session(uint32_t session_id) {
    for (auto & s : sessions_) {
        if (s.active && s.desc.session_id == session_id) return &s;
    }
    return nullptr;
}

const htp_ext_spec_tree_batch_sched::session_entry * htp_ext_spec_tree_batch_sched::find_session(uint32_t session_id) const {
    for (const auto & s : sessions_) {
        if (s.active && s.desc.session_id == session_id) return &s;
    }
    return nullptr;
}

uint32_t htp_ext_spec_tree_batch_sched::healthy_enpu_count() const {
    uint32_t cnt = 0u;
    for (bool on : enpu_online_) {
        if (on) cnt++;
    }
    return cnt;
}

uint64_t htp_ext_spec_tree_batch_sched::soc_vmem_used_bytes() const {
    uint64_t sum = 0u;
    for (const auto & s : sessions_) {
        if (s.active) {
            if (s.desc.soc_resident_bytes > std::numeric_limits<uint64_t>::max() - sum) {
                return std::numeric_limits<uint64_t>::max();
            }
            sum += s.desc.soc_resident_bytes;
        }
    }
    return sum;
}

double htp_ext_spec_tree_batch_sched::session_alpha(uint32_t session_id) const {
    const auto * s = find_session(session_id);
    return s ? s->alpha_ewma : 0.0;
}

bool htp_ext_spec_tree_batch_sched::session_active(uint32_t session_id) const {
    return find_session(session_id) != nullptr;
}

bool htp_ext_spec_tree_batch_sched::set_device_state(double skin_temp_c, double soc_power_budget_w) {
    if (!std::isfinite(skin_temp_c) || skin_temp_c < -20.0 || skin_temp_c > 120.0 ||
        !std::isfinite(soc_power_budget_w) || soc_power_budget_w <= 0.0 || soc_power_budget_w > 50.0) {
        stats_.n_invalid_rejects++;
        return false;
    }
    skin_temp_c_        = skin_temp_c;
    soc_power_budget_w_ = soc_power_budget_w;
    return true;
}

bool htp_ext_spec_tree_batch_sched::set_enpu_health(uint32_t enpu_idx, bool online) {
    if (enpu_idx >= enpu_online_.size()) {
        stats_.n_invalid_rejects++;
        return false;
    }
    enpu_online_[enpu_idx] = online;
    return true;
}

bool htp_ext_spec_tree_batch_sched::admit_session(const htp_ext_st_session_desc & desc) {
    if (desc.session_id == 0u || !valid_cls(desc.cls) || !valid_codec(desc.wire_codec) ||
        desc.hidden_bytes_per_tok == 0u ||
        !std::isfinite(desc.initial_alpha) || desc.initial_alpha < 0.0 || desc.initial_alpha > 1.0 ||
        desc.preferred_depth > cfg_.max_draft_depth ||
        desc.preferred_width == 0u || desc.preferred_width > cfg_.max_tree_width ||
        find_session(desc.session_id) != nullptr) {
        stats_.n_invalid_rejects++;
        return false;
    }
    const uint64_t cur_vmem = soc_vmem_used_bytes();
    if (desc.soc_resident_bytes > cfg_.soc_vmem_ceiling_bytes ||
        cur_vmem > cfg_.soc_vmem_ceiling_bytes - desc.soc_resident_bytes) {
        stats_.n_invalid_rejects++;
        return false;
    }
    session_entry e;
    e.desc       = desc;
    e.alpha_ewma = desc.initial_alpha;
    e.active     = true;
    sessions_.push_back(e);
    const uint64_t new_vmem = cur_vmem + desc.soc_resident_bytes;
    if (new_vmem > stats_.peak_soc_vmem_bytes) {
        stats_.peak_soc_vmem_bytes = new_vmem;
    }
    return true;
}

bool htp_ext_spec_tree_batch_sched::record_verify_feedback(uint32_t session_id, uint32_t drafted_tokens, uint32_t accepted_tokens) {
    auto * s = find_session(session_id);
    if (!s || drafted_tokens == 0u || accepted_tokens > drafted_tokens) {
        stats_.n_invalid_rejects++;
        return false;
    }
    const double obs = (double) accepted_tokens / (double) drafted_tokens;
    s->alpha_ewma    = (1.0 - cfg_.ewma_decay) * s->alpha_ewma + cfg_.ewma_decay * obs;
    stats_.n_feedback_updates++;
    return true;
}

bool htp_ext_spec_tree_batch_sched::release_session(uint32_t session_id) {
    auto * s = find_session(session_id);
    if (!s) {
        stats_.n_invalid_rejects++;
        return false;
    }
    s->active = false;
    return true;
}

htp_ext_st_schedule_result htp_ext_spec_tree_batch_sched::schedule_step() {
    htp_ext_st_schedule_result res;
    res.ar_baseline_mj_per_tok = cfg_.soc_ar_mj_per_tok;
    res.soc_vmem_bytes         = soc_vmem_used_bytes();

    std::vector<uint32_t> online_enpus;
    for (uint32_t i = 0u; i < enpu_online_.size(); ++i) {
        if (enpu_online_[i]) online_enpus.push_back(i);
    }

    const bool all_enpus_down = online_enpus.empty();
    const bool thermal_severe = (skin_temp_c_ >= cfg_.skin_limit_c) || (soc_power_budget_w_ <= cfg_.soc_budget_busy_w + 1e-9);
    const bool thermal_warn   = !thermal_severe && (skin_temp_c_ >= cfg_.skin_warn_c || soc_power_budget_w_ < cfg_.soc_budget_quiet_w - 0.3);
    res.aer_soc_fallback      = all_enpus_down;
    res.thermal_throttled     = thermal_severe || thermal_warn;

    // Gather active sessions ordered by priority: VOICE_RT -> INTERACTIVE -> BACKGROUND
    std::vector<const session_entry *> ordered;
    for (uint32_t cls_i = 0u; cls_i < static_cast<uint32_t>(htp_ext_st_session_class::COUNT); ++cls_i) {
        for (const auto & s : sessions_) {
            if (s.active && static_cast<uint32_t>(s.desc.cls) == cls_i) {
                ordered.push_back(&s);
            }
        }
    }

    // Count non-voice sessions sharing eNPU verify base energy for amortization
    uint32_t n_enpu_candidates = 0u;
    if (!all_enpus_down) {
        for (const auto * s : ordered) {
            if (s->desc.cls != htp_ext_st_session_class::VOICE_RT) {
                n_enpu_candidates++;
            }
        }
    }
    const double amortized_base_mj = (n_enpu_candidates > 0u)
        ? (cfg_.enpu_verify_base_mj / (double) n_enpu_candidates)
        : cfg_.enpu_verify_base_mj;

    const double bytes_per_ms = cfg_.pcie_bw_gbps * 1.0e6;
    std::vector<uint32_t> enpu_batch_toks(cfg_.n_enpus, 0u);

    for (const auto * s : ordered) {
        htp_ext_st_session_plan plan;
        plan.session_id = s->desc.session_id;
        plan.cls        = s->desc.cls;

        // VOICE_RT always bypasses speculative batching for deterministic ultra-low latency
        if (s->desc.cls == htp_ext_st_session_class::VOICE_RT) {
            plan.target            = htp_ext_st_verify_target::VOICE_BYPASS;
            plan.enpu_idx          = -1;
            plan.draft_depth       = 0u;
            plan.tree_width        = 1u;
            plan.tree_tokens       = 1u;
            plan.expected_accepted = 1.0;
            plan.wire_bytes        = 0.0;
            plan.eff_mj_per_tok    = cfg_.soc_ar_mj_per_tok;
            res.n_voice_bypass++;
            res.total_verify_tokens     += 1u;
            res.total_expected_accepted += 1.0;
            res.total_step_mj           += cfg_.soc_ar_mj_per_tok;
            stats_.n_voice_bypasses++;
            res.plans.push_back(plan);
            continue;
        }

        // Determine depth ceiling from preference, thermal state, and acceptance gate
        uint32_t max_d = std::min(s->desc.preferred_depth, cfg_.max_draft_depth);
        uint32_t max_w = std::min(s->desc.preferred_width, cfg_.max_tree_width);

        if (s->alpha_ewma < cfg_.min_alpha_spec) {
            max_d                        = 0u;
            max_w                        = 1u;
            plan.spec_disabled_low_alpha = true;
            stats_.n_spec_disabled_low_alpha++;
        } else if (thermal_severe) {
            if (s->desc.cls == htp_ext_st_session_class::BACKGROUND) {
                if (max_d > 0u) {
                    max_d                     = 0u;
                    plan.spec_clamped_thermal = true;
                    stats_.n_thermal_clamps++;
                }
            } else if (max_d > 2u) {
                max_d                     = 2u;
                plan.spec_clamped_thermal = true;
                stats_.n_thermal_clamps++;
            }
            if (max_w > 1u) max_w = 1u;
        } else if (thermal_warn) {
            if (max_d > 3u) {
                max_d                     = 3u;
                plan.spec_clamped_thermal = true;
                stats_.n_thermal_clamps++;
            }
            if (max_w > 2u) max_w = 2u;
        }

        if (all_enpus_down) {
            // PCIe AER fallback: SoC-only verify (only speculate depth 1 if energy-positive)
            uint32_t best_d    = 0u;
            double   best_mj   = cfg_.soc_ar_mj_per_tok;
            double   best_acc  = 1.0;
            uint32_t best_toks = 1u;
            if (max_d >= 1u) {
                const double acc1  = expected_accepted_tokens(s->alpha_ewma, 1u, 1u);
                const double step1 = cfg_.soc_draft_mj_per_tok + 2.0 * cfg_.soc_fallback_verify_per_tok_mj;
                const double mj1   = step1 / acc1;
                if (mj1 < best_mj) {
                    best_d    = 1u;
                    best_mj   = mj1;
                    best_acc  = acc1;
                    best_toks = 2u;
                }
            }
            plan.target            = htp_ext_st_verify_target::SOC_FALLBACK;
            plan.enpu_idx          = -1;
            plan.draft_depth       = best_d;
            plan.tree_width        = 1u;
            plan.tree_tokens       = best_toks;
            plan.expected_accepted = best_acc;
            plan.wire_bytes        = 0.0;
            plan.eff_mj_per_tok    = best_mj;
            res.n_soc_fallback++;
            res.total_verify_tokens     += best_toks;
            res.total_expected_accepted += best_acc;
            res.total_step_mj           += best_mj * best_acc;
            stats_.n_aer_fallbacks++;
            res.plans.push_back(plan);
            continue;
        }

        // Select energy-optimal (depth, width) for eNPU batched verification
        const double ratio = wire_ratio(s->desc.wire_codec);
        uint32_t best_d    = 0u;
        uint32_t best_w    = 1u;
        uint32_t best_toks = 1u;
        double   best_acc  = 1.0;
        double   best_wire = (double) s->desc.hidden_bytes_per_tok * ratio;
        double   best_step = amortized_base_mj + cfg_.enpu_verify_per_tok_mj + (best_wire / bytes_per_ms) * cfg_.pcie_link_power_w;
        double   best_mj   = best_step;

        for (uint32_t d = 1u; d <= max_d; ++d) {
            for (uint32_t w = 1u; w <= max_w; ++w) {
                const uint32_t toks = 1u + d * w;
                if (toks > cfg_.max_verify_batch_tokens) continue;
                const double acc      = expected_accepted_tokens(s->alpha_ewma, d, w);
                const double wire_b   = (double) toks * (double) s->desc.hidden_bytes_per_tok * ratio;
                const double wire_mj  = (wire_b / bytes_per_ms) * cfg_.pcie_link_power_w;
                const double draft_mj = (double) d * cfg_.soc_draft_mj_per_tok;
                const double ver_mj   = amortized_base_mj + (double) toks * cfg_.enpu_verify_per_tok_mj;
                const double step_mj  = draft_mj + ver_mj + wire_mj;
                const double eff_mj   = step_mj / acc;
                if (eff_mj < best_mj) {
                    best_d    = d;
                    best_w    = w;
                    best_toks = toks;
                    best_acc  = acc;
                    best_wire = wire_b;
                    best_step = step_mj;
                    best_mj   = eff_mj;
                }
            }
        }

        // Assign to an online eNPU with batch token capacity (round-robin load balance)
        int32_t chosen_enpu = -1;
        const uint32_t n_on = (uint32_t) online_enpus.size();
        for (uint32_t off = 0u; off < n_on; ++off) {
            const uint32_t idx = online_enpus[(rr_cursor_ + off) % n_on];
            if (enpu_batch_toks[idx] + best_toks <= cfg_.max_verify_batch_tokens) {
                chosen_enpu = (int32_t) idx;
                enpu_batch_toks[idx] += best_toks;
                rr_cursor_ = (rr_cursor_ + off + 1u) % n_on;
                break;
            }
        }

        if (chosen_enpu < 0) {
            // Batch full on all eNPUs: degrade cleanly to depth 0 on SoC
            plan.target            = htp_ext_st_verify_target::SOC_FALLBACK;
            plan.enpu_idx          = -1;
            plan.draft_depth       = 0u;
            plan.tree_width        = 1u;
            plan.tree_tokens       = 1u;
            plan.expected_accepted = 1.0;
            plan.wire_bytes        = 0.0;
            plan.eff_mj_per_tok    = cfg_.soc_ar_mj_per_tok;
            res.n_soc_fallback++;
            res.total_verify_tokens     += 1u;
            res.total_expected_accepted += 1.0;
            res.total_step_mj           += cfg_.soc_ar_mj_per_tok;
            res.plans.push_back(plan);
            continue;
        }

        plan.target            = htp_ext_st_verify_target::ENPU_BATCH;
        plan.enpu_idx          = chosen_enpu;
        plan.draft_depth       = best_d;
        plan.tree_width        = best_w;
        plan.tree_tokens       = best_toks;
        plan.expected_accepted = best_acc;
        plan.wire_bytes        = best_wire;
        plan.eff_mj_per_tok    = best_mj;
        res.n_enpu_batched++;
        res.total_verify_tokens     += best_toks;
        res.total_expected_accepted += best_acc;
        res.total_step_mj           += best_step;
        res.plans.push_back(plan);
    }

    if (res.total_expected_accepted > 0.0) {
        res.avg_eff_mj_per_tok = res.total_step_mj / res.total_expected_accepted;
        res.mj_savings_pct     = 100.0 * (cfg_.soc_ar_mj_per_tok - res.avg_eff_mj_per_tok) / cfg_.soc_ar_mj_per_tok;
    }
    res.ok = (res.soc_vmem_bytes <= cfg_.soc_vmem_ceiling_bytes);

    stats_.n_schedules++;
    stats_.total_energy_mj       += res.total_step_mj;
    stats_.total_accepted_tokens += res.total_expected_accepted;
    return res;
}

// ============================================================================
// Phase 32: Joint SoC + Discrete eNPU Phase-Aware DVFS, Rail-Cap & mJ/token Coordinator
// ============================================================================

htp_ext_enpu_dvfs_power_cap_coord::htp_ext_enpu_dvfs_power_cap_coord(const htp_ext_dvfs_config & cfg) {
    cfg_ = valid_cfg(cfg) ? cfg : htp_ext_dvfs_config{};
    if (cfg_.n_enpus < 1u) cfg_.n_enpus = 1u;
    if (cfg_.n_enpus > 16u) cfg_.n_enpus = 16u;
    if (cfg_.soc_vmem_ceiling_bytes > SOC_HARD_CEILING_BYTES) {
        cfg_.soc_vmem_ceiling_bytes = SOC_HARD_CEILING_BYTES;
    }
    enpu_online_.assign(cfg_.n_enpus, true);
    soc_rail_budget_w_ = cfg_.soc_rail_quiet_w;
}

bool htp_ext_enpu_dvfs_power_cap_coord::valid_cfg(const htp_ext_dvfs_config & c) const {
    if (c.n_enpus == 0u || c.n_enpus > 16u) return false;
    if (c.soc_vmem_ceiling_bytes == 0u) return false;
    if (!std::isfinite(c.total_device_budget_w) || c.total_device_budget_w <= 0.0) return false;
    if (!std::isfinite(c.soc_rail_quiet_w) || c.soc_rail_quiet_w <= 0.0) return false;
    if (!std::isfinite(c.soc_rail_busy_w) || c.soc_rail_busy_w <= 0.0) return false;
    if (c.soc_rail_busy_w > c.soc_rail_quiet_w) return false;
    if (!std::isfinite(c.enpu_tdp_w) || c.enpu_tdp_w <= 0.0) return false;
    if (!std::isfinite(c.pcie_link_active_w) || c.pcie_link_active_w < 0.0) return false;
    if (!std::isfinite(c.pcie_link_l1_w) || c.pcie_link_l1_w < 0.0) return false;
    if (!std::isfinite(c.skin_warn_c) || !std::isfinite(c.skin_limit_c) || c.skin_warn_c >= c.skin_limit_c) return false;
    if (!std::isfinite(c.voice_rt_sla_ms) || c.voice_rt_sla_ms <= 0.0) return false;
    if (!std::isfinite(c.soc_burst_power_w) || c.soc_burst_power_w <= 0.0) return false;
    if (!std::isfinite(c.soc_adaptive_power_w) || c.soc_adaptive_power_w <= 0.0) return false;
    if (!std::isfinite(c.soc_capped_power_w) || c.soc_capped_power_w <= 0.0) return false;
    if (!std::isfinite(c.soc_low_power_w) || c.soc_low_power_w <= 0.0) return false;
    if (!std::isfinite(c.soc_paced_power_w) || c.soc_paced_power_w <= 0.0) return false;
    if (!std::isfinite(c.soc_burst_tps) || c.soc_burst_tps <= 0.0) return false;
    if (!std::isfinite(c.soc_adaptive_tps) || c.soc_adaptive_tps <= 0.0) return false;
    if (!std::isfinite(c.soc_capped_tps) || c.soc_capped_tps <= 0.0) return false;
    if (!std::isfinite(c.soc_low_power_tps) || c.soc_low_power_tps <= 0.0) return false;
    if (!std::isfinite(c.soc_paced_tps) || c.soc_paced_tps <= 0.0) return false;
    if (!std::isfinite(c.hmx_gate_power_save_w) || c.hmx_gate_power_save_w < 0.0) return false;
    if (!std::isfinite(c.infra_decouple_power_save_w) || c.infra_decouple_power_save_w < 0.0) return false;
    if (!std::isfinite(c.soc_host_park_power_w) || c.soc_host_park_power_w < 0.0) return false;
    if (!std::isfinite(c.soc_idle_park_power_w) || c.soc_idle_park_power_w < 0.0) return false;
    if (!std::isfinite(c.soc_prefill_tps) || c.soc_prefill_tps <= 0.0) return false;
    if (!std::isfinite(c.enpu_prefill_tps) || c.enpu_prefill_tps <= 0.0) return false;
    if (!std::isfinite(c.enpu_prefill_power_w) || c.enpu_prefill_power_w <= 0.0) return false;
    if (!std::isfinite(c.enpu_decode_p1_tps) || c.enpu_decode_p1_tps <= 0.0) return false;
    if (!std::isfinite(c.enpu_decode_p1_power_w) || c.enpu_decode_p1_power_w <= 0.0) return false;
    if (!std::isfinite(c.enpu_decode_p2_tps) || c.enpu_decode_p2_tps <= 0.0) return false;
    if (!std::isfinite(c.enpu_decode_p2_power_w) || c.enpu_decode_p2_power_w <= 0.0) return false;
    if (!std::isfinite(c.soc_voice_latency_ms) || c.soc_voice_latency_ms <= 0.0) return false;
    if (!std::isfinite(c.soc_voice_power_w) || c.soc_voice_power_w <= 0.0) return false;
    return true;
}

bool htp_ext_enpu_dvfs_power_cap_coord::valid_phase(htp_ext_dvfs_phase p) const {
    return static_cast<uint32_t>(p) < static_cast<uint32_t>(htp_ext_dvfs_phase::COUNT);
}

int32_t htp_ext_enpu_dvfs_power_cap_coord::pick_online_enpu() {
    const uint32_t n = (uint32_t) enpu_online_.size();
    for (uint32_t off = 0u; off < n; ++off) {
        const uint32_t idx = (rr_cursor_ + off) % n;
        if (enpu_online_[idx]) {
            rr_cursor_ = (idx + 1u) % n;
            return (int32_t) idx;
        }
    }
    return -1;
}

void htp_ext_enpu_dvfs_power_cap_coord::soc_profile_metrics(
        htp_ext_dvfs_profile prof,
        bool gate_hmx,
        bool decouple_infra,
        double & out_power_w,
        double & out_tps) const {
    switch (prof) {
        case htp_ext_dvfs_profile::BURST:
            out_power_w = cfg_.soc_burst_power_w;
            out_tps     = cfg_.soc_burst_tps;
            break;
        case htp_ext_dvfs_profile::ADAPTIVE:
            out_power_w = cfg_.soc_adaptive_power_w;
            out_tps     = cfg_.soc_adaptive_tps;
            break;
        case htp_ext_dvfs_profile::CAPPED:
            out_power_w = cfg_.soc_capped_power_w;
            out_tps     = cfg_.soc_capped_tps;
            break;
        case htp_ext_dvfs_profile::LOW_POWER:
            out_power_w = cfg_.soc_low_power_w;
            out_tps     = cfg_.soc_low_power_tps;
            break;
        case htp_ext_dvfs_profile::PACED:
        default:
            out_power_w = cfg_.soc_paced_power_w;
            out_tps     = cfg_.soc_paced_tps;
            break;
    }
    if (gate_hmx) {
        out_power_w -= cfg_.hmx_gate_power_save_w;
    }
    if (decouple_infra) {
        out_power_w -= cfg_.infra_decouple_power_save_w;
    }
    if (out_power_w < cfg_.soc_idle_park_power_w) {
        out_power_w = cfg_.soc_idle_park_power_w;
    }
}

uint32_t htp_ext_enpu_dvfs_power_cap_coord::healthy_enpu_count() const {
    uint32_t n = 0u;
    for (bool on : enpu_online_) {
        if (on) n++;
    }
    return n;
}

bool htp_ext_enpu_dvfs_power_cap_coord::set_device_state(double skin_temp_c, double soc_rail_budget_w) {
    if (!std::isfinite(skin_temp_c) || skin_temp_c < -20.0 || skin_temp_c > 120.0) {
        stats_.n_invalid_rejects++;
        return false;
    }
    if (!std::isfinite(soc_rail_budget_w) || soc_rail_budget_w <= 0.0 || soc_rail_budget_w > 20.0) {
        stats_.n_invalid_rejects++;
        return false;
    }
    skin_temp_c_       = skin_temp_c;
    soc_rail_budget_w_ = soc_rail_budget_w;
    return true;
}

bool htp_ext_enpu_dvfs_power_cap_coord::set_enpu_health(uint32_t enpu_idx, bool online) {
    if (enpu_idx >= enpu_online_.size()) {
        stats_.n_invalid_rejects++;
        return false;
    }
    enpu_online_[enpu_idx] = online;
    return true;
}

void htp_ext_enpu_dvfs_power_cap_coord::reset() {
    std::fill(enpu_online_.begin(), enpu_online_.end(), true);
    skin_temp_c_       = 34.0;
    soc_rail_budget_w_ = cfg_.soc_rail_quiet_w;
    rr_cursor_         = 0u;
    stats_             = htp_ext_dvfs_stats{};
}

htp_ext_dvfs_decision htp_ext_enpu_dvfs_power_cap_coord::plan_phase(const htp_ext_dvfs_request & req) {
    htp_ext_dvfs_decision dec;
    if (!valid_phase(req.phase) || !std::isfinite(req.min_tps_target) || req.min_tps_target < 0.0) {
        stats_.n_invalid_rejects++;
        return dec;
    }
    if (req.phase != htp_ext_dvfs_phase::IDLE && (req.model_bytes == 0u || req.batch_tokens == 0u)) {
        stats_.n_invalid_rejects++;
        return dec;
    }

    const bool   thermal_warn   = (skin_temp_c_ >= cfg_.skin_warn_c);
    const bool   thermal_severe = (skin_temp_c_ >= cfg_.skin_limit_c);
    const bool   enpu_available = (healthy_enpu_count() > 0u);
    const bool   fits_soc_vmem  = (req.model_bytes <= cfg_.soc_vmem_ceiling_bytes);
    double       eff_soc_cap_w  = soc_rail_budget_w_;
    if (thermal_severe) {
        eff_soc_cap_w = std::min(eff_soc_cap_w, cfg_.soc_rail_busy_w);
    } else if (thermal_warn) {
        eff_soc_cap_w = std::min(eff_soc_cap_w, 0.70 * cfg_.soc_rail_quiet_w);
    }

    dec.phase           = req.phase;
    dec.thermal_derated = thermal_warn || thermal_severe;
    if (dec.thermal_derated) {
        stats_.n_thermal_derates++;
    }

    // 1. IDLE phase: park both SoC and eNPU with HMX gated, infra decoupled, PCIe ASPM L1
    if (req.phase == htp_ext_dvfs_phase::IDLE) {
        dec.ok                  = true;
        dec.target              = htp_ext_dvfs_target::IDLE_PARK;
        dec.soc_profile         = htp_ext_dvfs_profile::PACED;
        dec.enpu_idx            = -1;
        dec.enpu_pstate         = 3u;
        dec.hmx_rail_gated      = true;
        dec.infra_bus_decoupled = true;
        dec.pcie_aspm_l1        = true;
        dec.soc_power_w         = cfg_.soc_idle_park_power_w;
        dec.enpu_power_w        = 0.0;
        dec.pcie_power_w        = enpu_available ? cfg_.pcie_link_l1_w : 0.0;
        dec.total_power_w       = dec.soc_power_w + dec.pcie_power_w;
        stats_.n_decisions++;
        stats_.n_idle_parks++;
        stats_.n_hmx_gated++;
        stats_.n_infra_decoupled++;
        return dec;
    }

    // 2. VOICE_RT phase: deterministic SoC execution meeting <= voice_rt_sla_ms, immune to eNPU AER
    if (req.phase == htp_ext_dvfs_phase::VOICE_RT) {
        if (!fits_soc_vmem) {
            stats_.n_vmem_rejects++;
            return dec;
        }
        dec.ok                  = true;
        dec.target              = htp_ext_dvfs_target::SOC_ONLY;
        dec.soc_profile         = thermal_severe ? htp_ext_dvfs_profile::PACED : htp_ext_dvfs_profile::LOW_POWER;
        dec.enpu_idx            = -1;
        dec.enpu_pstate         = 3u;
        dec.hmx_rail_gated      = !req.uses_hmx;
        dec.infra_bus_decoupled = true;
        dec.pcie_aspm_l1        = true;
        dec.soc_power_w         = cfg_.soc_voice_power_w;
        dec.enpu_power_w        = 0.0;
        dec.pcie_power_w        = enpu_available ? cfg_.pcie_link_l1_w : 0.0;
        dec.total_power_w       = dec.soc_power_w + dec.pcie_power_w;
        dec.est_latency_ms      = cfg_.soc_voice_latency_ms;
        dec.est_tps             = (1000.0 * (double) req.batch_tokens) / dec.est_latency_ms;
        dec.est_mj_per_tok      = (dec.total_power_w * dec.est_latency_ms) / (double) req.batch_tokens;
        dec.uncapped_burst_mj_per_tok = (cfg_.soc_burst_power_w * dec.est_latency_ms) / (double) req.batch_tokens;
        dec.mj_savings_pct      = 100.0 * (dec.uncapped_burst_mj_per_tok - dec.est_mj_per_tok) / dec.uncapped_burst_mj_per_tok;
        stats_.n_decisions++;
        stats_.n_soc_only++;
        if (dec.est_latency_ms <= cfg_.voice_rt_sla_ms) stats_.n_voice_sla_met++;
        if (dec.hmx_rail_gated) stats_.n_hmx_gated++;
        if (dec.infra_bus_decoupled) stats_.n_infra_decoupled++;
        return dec;
    }

    // 3. PREFILL phase: prefer eNPU offload on oversized models, thermal/busy stress, or large batches
    if (req.phase == htp_ext_dvfs_phase::PREFILL) {
        const double burst_prefill_mj = (cfg_.soc_burst_power_w / cfg_.soc_prefill_tps) * 1000.0;
        dec.uncapped_burst_mj_per_tok = burst_prefill_mj;

        if (!fits_soc_vmem && !enpu_available) {
            stats_.n_vmem_rejects++;
            return dec;
        }

        const bool offload_enpu = enpu_available &&
                                  (!fits_soc_vmem || thermal_warn || eff_soc_cap_w <= cfg_.soc_rail_busy_w + 1e-9 || req.batch_tokens >= 64u);
        if (offload_enpu) {
            const int32_t eidx   = pick_online_enpu();
            const double  p_scale = thermal_severe ? 0.75 : 1.0;
            const double  e_tps   = cfg_.enpu_prefill_tps * p_scale;
            const double  e_pwr   = std::min(cfg_.enpu_tdp_w, cfg_.enpu_prefill_power_w * p_scale);
            dec.ok                  = true;
            dec.target              = htp_ext_dvfs_target::ENPU_OFFLOAD;
            dec.soc_profile         = htp_ext_dvfs_profile::PACED;
            dec.enpu_idx            = eidx;
            dec.enpu_pstate         = thermal_severe ? 1u : 0u;
            dec.hmx_rail_gated      = true;
            dec.infra_bus_decoupled = true;
            dec.pcie_aspm_l1        = false;
            dec.vmem_enpu_forced    = !fits_soc_vmem;
            dec.soc_power_w         = cfg_.soc_host_park_power_w;
            dec.enpu_power_w        = e_pwr;
            dec.pcie_power_w        = cfg_.pcie_link_active_w;
            dec.total_power_w       = dec.soc_power_w + dec.enpu_power_w + dec.pcie_power_w;
            dec.est_tps             = e_tps;
            dec.est_latency_ms      = (1000.0 * (double) req.batch_tokens) / e_tps;
            dec.est_mj_per_tok      = (dec.total_power_w / e_tps) * 1000.0;
            dec.mj_savings_pct      = 100.0 * (burst_prefill_mj - dec.est_mj_per_tok) / burst_prefill_mj;
            stats_.n_decisions++;
            stats_.n_enpu_offloads++;
            stats_.n_hmx_gated++;
            stats_.n_infra_decoupled++;
            return dec;
        }

        // SoC prefill (either small batch on cool SoC or AER fallback when all eNPUs are down)
        const bool aer_fb = !enpu_available;
        const htp_ext_dvfs_profile prof = (eff_soc_cap_w >= cfg_.soc_adaptive_power_w) ? htp_ext_dvfs_profile::ADAPTIVE :
                                          (eff_soc_cap_w >= cfg_.soc_capped_power_w)   ? htp_ext_dvfs_profile::CAPPED :
                                          (eff_soc_cap_w >= cfg_.soc_low_power_w)      ? htp_ext_dvfs_profile::LOW_POWER :
                                                                                         htp_ext_dvfs_profile::PACED;
        double p_soc = 0.0;
        double t_dummy = 0.0;
        soc_profile_metrics(prof, !req.uses_hmx, false, p_soc, t_dummy);
        const double t_scale    = t_dummy / cfg_.soc_burst_tps;
        const double p_tps      = cfg_.soc_prefill_tps * t_scale;
        dec.ok                  = true;
        dec.target              = htp_ext_dvfs_target::SOC_ONLY;
        dec.soc_profile         = prof;
        dec.enpu_idx            = -1;
        dec.enpu_pstate         = 3u;
        dec.hmx_rail_gated      = !req.uses_hmx;
        dec.infra_bus_decoupled = false;
        dec.pcie_aspm_l1        = true;
        dec.aer_soc_fallback    = aer_fb;
        dec.soc_power_w         = p_soc;
        dec.enpu_power_w        = 0.0;
        dec.pcie_power_w        = enpu_available ? cfg_.pcie_link_l1_w : 0.0;
        dec.total_power_w       = dec.soc_power_w + dec.pcie_power_w;
        dec.est_tps             = p_tps;
        dec.est_latency_ms      = (1000.0 * (double) req.batch_tokens) / p_tps;
        dec.est_mj_per_tok      = (dec.total_power_w / p_tps) * 1000.0;
        dec.mj_savings_pct      = 100.0 * (burst_prefill_mj - dec.est_mj_per_tok) / burst_prefill_mj;
        stats_.n_decisions++;
        stats_.n_soc_only++;
        if (aer_fb) stats_.n_aer_fallbacks++;
        if (dec.hmx_rail_gated) stats_.n_hmx_gated++;
        return dec;
    }

    // 4. DECODE phase: minimize mJ/token with decode HMX gating + infra decoupling under rail & thermal caps
    const double burst_decode_mj  = (cfg_.soc_burst_power_w / cfg_.soc_burst_tps) * 1000.0;
    dec.uncapped_burst_mj_per_tok = burst_decode_mj;

    if (!fits_soc_vmem && !enpu_available) {
        stats_.n_vmem_rejects++;
        return dec;
    }

    // Find best feasible SoC operating point (always decouple infra bus during decode; gate HMX if !uses_hmx)
    const bool gate_hmx_soc = !req.uses_hmx;
    bool                 has_soc_cand = false;
    htp_ext_dvfs_profile best_soc_prof = htp_ext_dvfs_profile::PACED;
    double               best_soc_pwr  = 0.0;
    double               best_soc_tps  = 0.0;
    double               best_soc_mj   = 1e30;

    if (fits_soc_vmem) {
        const htp_ext_dvfs_profile candidates[5] = {
            htp_ext_dvfs_profile::PACED,
            htp_ext_dvfs_profile::LOW_POWER,
            htp_ext_dvfs_profile::CAPPED,
            htp_ext_dvfs_profile::ADAPTIVE,
            htp_ext_dvfs_profile::BURST,
        };
        const double pcie_l1_w = enpu_available ? cfg_.pcie_link_l1_w : 0.0;
        for (int i = 0; i < 5; ++i) {
            double p_w = 0.0;
            double tps = 0.0;
            soc_profile_metrics(candidates[i], gate_hmx_soc, true, p_w, tps);
            if (p_w > eff_soc_cap_w + 1e-9) continue;
            if (tps < req.min_tps_target) continue;
            const double mj = ((p_w + pcie_l1_w) / tps) * 1000.0;
            if (!has_soc_cand || mj < best_soc_mj) {
                has_soc_cand  = true;
                best_soc_prof = candidates[i];
                best_soc_pwr  = p_w;
                best_soc_tps  = tps;
                best_soc_mj   = mj;
            }
        }
        // If no profile met min_tps_target within rail cap, keep highest-tps profile within rail cap as AER fallback
        if (!has_soc_cand && !enpu_available) {
            for (int i = 4; i >= 0; --i) {
                double p_w = 0.0;
                double tps = 0.0;
                soc_profile_metrics(candidates[i], gate_hmx_soc, true, p_w, tps);
                if (p_w <= eff_soc_cap_w + 1e-9 || i == 0) {
                    has_soc_cand  = true;
                    best_soc_prof = candidates[i];
                    best_soc_pwr  = p_w;
                    best_soc_tps  = tps;
                    best_soc_mj   = (p_w / tps) * 1000.0;
                    break;
                }
            }
        }
    }

    // Evaluate discrete eNPU decode candidate (P2 low-power vs P1 balanced)
    bool     has_enpu_cand = false;
    uint32_t best_epstate  = 2u;
    double   best_epwr     = 0.0;
    double   best_etps     = 0.0;
    double   best_emj      = 1e30;
    if (enpu_available) {
        const uint32_t pstates[2] = { 2u, 1u };
        const double   epwrs[2]   = { std::min(cfg_.enpu_tdp_w, cfg_.enpu_decode_p2_power_w),
                                      std::min(cfg_.enpu_tdp_w, cfg_.enpu_decode_p1_power_w) };
        const double   etpss[2]   = { cfg_.enpu_decode_p2_tps, cfg_.enpu_decode_p1_tps };
        for (int i = 0; i < 2; ++i) {
            if (etpss[i] < req.min_tps_target) continue;
            const double tot_w = cfg_.soc_host_park_power_w + epwrs[i] + cfg_.pcie_link_active_w;
            const double mj    = (tot_w / etpss[i]) * 1000.0;
            if (!has_enpu_cand || mj < best_emj) {
                has_enpu_cand = true;
                best_epstate  = pstates[i];
                best_epwr     = epwrs[i];
                best_etps     = etpss[i];
                best_emj      = mj;
            }
        }
        if (!has_enpu_cand) {
            has_enpu_cand = true;
            best_epstate  = 1u;
            best_epwr     = std::min(cfg_.enpu_tdp_w, cfg_.enpu_decode_p1_power_w);
            best_etps     = cfg_.enpu_decode_p1_tps;
            best_emj      = ((cfg_.soc_host_park_power_w + best_epwr + cfg_.pcie_link_active_w) / best_etps) * 1000.0;
        }
    }

    // Offload decode to eNPU when forced by vmem, thermal limit, busy SoC inability to meet min_tps, or lower total mJ/tok
    const bool pick_enpu = has_enpu_cand &&
                           (!has_soc_cand || !fits_soc_vmem || thermal_severe || best_emj < best_soc_mj);

    if (pick_enpu) {
        dec.ok                  = true;
        dec.target              = htp_ext_dvfs_target::ENPU_OFFLOAD;
        dec.soc_profile         = htp_ext_dvfs_profile::PACED;
        dec.enpu_idx            = pick_online_enpu();
        dec.enpu_pstate         = best_epstate;
        dec.hmx_rail_gated      = true;
        dec.infra_bus_decoupled = true;
        dec.pcie_aspm_l1        = false;
        dec.vmem_enpu_forced    = !fits_soc_vmem;
        dec.soc_power_w         = cfg_.soc_host_park_power_w;
        dec.enpu_power_w        = best_epwr;
        dec.pcie_power_w        = cfg_.pcie_link_active_w;
        dec.total_power_w       = dec.soc_power_w + dec.enpu_power_w + dec.pcie_power_w;
        dec.est_tps             = best_etps;
        dec.est_latency_ms      = 1000.0 / best_etps;
        dec.est_mj_per_tok      = best_emj;
        dec.mj_savings_pct      = 100.0 * (burst_decode_mj - dec.est_mj_per_tok) / burst_decode_mj;
        stats_.n_decisions++;
        stats_.n_enpu_offloads++;
        stats_.n_hmx_gated++;
        stats_.n_infra_decoupled++;
        stats_.sum_decode_mj += dec.est_mj_per_tok;
        stats_.n_decode_decisions++;
        return dec;
    }

    dec.ok                  = true;
    dec.target              = htp_ext_dvfs_target::SOC_ONLY;
    dec.soc_profile         = best_soc_prof;
    dec.enpu_idx            = -1;
    dec.enpu_pstate         = 3u;
    dec.hmx_rail_gated      = gate_hmx_soc;
    dec.infra_bus_decoupled = true;
    dec.pcie_aspm_l1        = true;
    dec.aer_soc_fallback    = !enpu_available;
    dec.soc_power_w         = best_soc_pwr;
    dec.enpu_power_w        = 0.0;
    dec.pcie_power_w        = enpu_available ? cfg_.pcie_link_l1_w : 0.0;
    dec.total_power_w       = dec.soc_power_w + dec.pcie_power_w;
    dec.est_tps             = best_soc_tps;
    dec.est_latency_ms      = 1000.0 / best_soc_tps;
    dec.est_mj_per_tok      = best_soc_mj;
    dec.mj_savings_pct      = 100.0 * (burst_decode_mj - dec.est_mj_per_tok) / burst_decode_mj;
    stats_.n_decisions++;
    stats_.n_soc_only++;
    if (dec.aer_soc_fallback) stats_.n_aer_fallbacks++;
    if (dec.hmx_rail_gated) stats_.n_hmx_gated++;
    stats_.n_infra_decoupled++;
    stats_.sum_decode_mj += dec.est_mj_per_tok;
    stats_.n_decode_decisions++;
    return dec;
}
