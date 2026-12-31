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
