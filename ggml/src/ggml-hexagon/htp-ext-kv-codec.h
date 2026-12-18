#pragma once

// Discrete/External Hexagon NPU Phase 11: KVLinC & TurboQuant-inspired
// FWHT32 + 2-bit KV cache codec with 1-bit Fast-QJL unbiased inner-product
// residual sketch for PCIe/MHI prefill-decode KV handoff.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

enum htp_ext_kv_codec_mode : uint8_t {
    HTP_EXT_KV_MODE_F16      = 0, // raw FP16 (16.0 bpw, 1.00x)
    HTP_EXT_KV_MODE_Q4_0     = 1, // 4-bit symmetric group-32 (4.5 bpw, 3.56x vs FP16)
    HTP_EXT_KV_MODE_2BIT_WHT = 2, // FWHT32 + 2-bit asymmetric group-32 (3.0 bpw, 5.33x vs FP16)
    HTP_EXT_KV_MODE_2BIT_QJL = 3, // FWHT32 + 2-bit + 1-bit Fast-QJL sketch (4.5 bpw, 3.56x vs FP16)
    HTP_EXT_KV_MODE_AUTO     = 4, // MSE-guarded adaptive mode
};

// TurboQuant-optimal 2-bit Lloyd-Max Gaussian centroids (unit-variance rotated coords)
// 10 bytes / 32 elems = 2.50 bpw (6.40x vs FP16)
struct htp_ext_kv_block_2bit {
    uint16_t rms_f16; // RMS(rotated block) in IEEE FP16
    uint8_t  qs[8];   // 32 x 2-bit Lloyd-Max codes packed 4 per byte
};
static_assert(sizeof(htp_ext_kv_block_2bit) == 10, "2-bit block must be 10 bytes (2.5 bpw)");

// 16 bytes / 32 elems = 4.00 bpw (4.00x vs FP16), naturally 16-byte aligned
struct htp_ext_kv_block_2bit_qjl {
    uint16_t rms_f16;
    uint16_t res_norm_f16; // ||r||_2 in IEEE FP16
    uint8_t  qs[8];        // 32 x 2-bit Lloyd-Max codes
    uint32_t qjl_signs;    // 32-bit sign(S * r)
};
static_assert(sizeof(htp_ext_kv_block_2bit_qjl) == 16, "2-bit QJL block must be 16 bytes (4.0 bpw)");

struct htp_ext_kv_block_q4 {
    uint16_t scale_f16; // amax / 7.0 in IEEE FP16
    uint8_t  qs[16];    // 32 x 4-bit offset-binary codes packed 2 per byte
};
static_assert(sizeof(htp_ext_kv_block_q4) == 18, "q4 block must be 18 bytes");

struct htp_ext_kv_layer_stats {
    size_t raw_f16_bytes   = 0;
    size_t wire_bytes      = 0;
    size_t total_blocks    = 0;
    size_t fallback_blocks = 0;
    double compression_ratio() const {
        return wire_bytes > 0 ? (double) raw_f16_bytes / (double) wire_bytes : 0.0;
    }
};

struct htp_ext_kv_layer_packet {
    static constexpr uint32_t kMagic = 0x4B56514Au; // 'KVQJ'
    uint32_t              magic         = kMagic;
    uint16_t              layer_idx     = 0;
    uint16_t              n_kv_heads    = 0;
    uint32_t              n_tokens      = 0;
    uint16_t              head_dim      = 0;
    uint8_t               is_key        = 0; // 1 = K (prefers 2BIT_QJL), 0 = V (prefers 2BIT_WHT)
    uint8_t               req_mode      = HTP_EXT_KV_MODE_AUTO;
    uint32_t              crc32         = 0;
    std::vector<uint8_t>  block_modes;
    std::vector<uint8_t>  payload;
    htp_ext_kv_layer_stats stats;
};

namespace htp_ext_kv_detail {

static inline uint16_t f32_to_f16_bits(float v) {
    uint32_t x;
    std::memcpy(&x, &v, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t mag  = x & 0x7fffffffu;
    if (mag >= 0x47800000u) {
        if (mag > 0x7f800000u) return (uint16_t) (sign | 0x7e00u);
        return (uint16_t) (sign | 0x7bffu); // clamp finite overflow to +-65504
    }
    if (mag < 0x38800000u) {
        if (mag < 0x33000000u) return (uint16_t) sign;
        const uint32_t exp   = mag >> 23;
        const uint32_t mant  = (mag & 0x007fffffu) | 0x00800000u;
        const uint32_t shift = 126u - exp;
        const uint32_t half  = (mant + (1u << (shift - 1u))) >> shift;
        return (uint16_t) (sign | half);
    }
    const uint32_t rounded = mag + 0x00000fffu + ((mag >> 13) & 1u);
    if (rounded >= 0x47800000u) {
        return (uint16_t) (sign | 0x7bffu);
    }
    const uint32_t exp  = ((rounded >> 23) - 112u) << 10;
    const uint32_t mant = (rounded >> 13) & 0x03ffu;
    return (uint16_t) (sign | exp | mant);
}

static inline float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t) h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t m = mant;
            int32_t  e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                e--;
            }
            m &= 0x03ffu;
            out = sign | ((uint32_t) (e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

static inline uint32_t splitmix32(uint32_t x) {
    x += 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x85ebca6bu;
    x = (x ^ (x >> 13)) * 0xc2b2ae35u;
    return x ^ (x >> 16);
}

static inline uint32_t crc32_bytes(const uint8_t * data, size_t n, uint32_t seed = 0) {
    uint32_t crc = ~seed;
    for (size_t i = 0; i < n; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0xedb88320u & (uint32_t) (-(int32_t) (crc & 1u)));
        }
    }
    return ~crc;
}

} // namespace htp_ext_kv_detail

// Exact normalized 32-point Walsh-Hadamard transform (involution: H^T = H, H*H = I).
static inline void htp_ext_fwht32_inplace(float x[32]) {
    for (int len = 1; len < 32; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < 32; i += step) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j]       = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    // 1 / sqrt(32)
    constexpr float kInvSqrt32 = 0.17677669529663688f;
    for (int i = 0; i < 32; ++i) {
        x[i] *= kInvSqrt32;
    }
}

// Deterministic orthogonal Fast-JL projection S = H_32 * D_seed (exact isometry).
static inline void htp_ext_qjl_project32(const float in[32], uint32_t seed, float out[32]) {
    const uint32_t signs = htp_ext_kv_detail::splitmix32(seed);
    for (int i = 0; i < 32; ++i) {
        out[i] = ((signs >> i) & 1u) ? -in[i] : in[i];
    }
    htp_ext_fwht32_inplace(out);
}

static constexpr float kLloydMax2BitCentroids[4] = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};
static constexpr float kLloydMax2BitMid = 0.9815988f; // (0.45278 + 1.51042) / 2

static inline void htp_ext_kv_quant_2bit_block(const float in[32], htp_ext_kv_block_2bit * out, float recon_rot[32], bool apply_wht) {
    float buf[32];
    std::memcpy(buf, in, sizeof(buf));
    if (apply_wht) {
        htp_ext_fwht32_inplace(buf);
    }

    double sum2 = 0.0;
    for (int i = 0; i < 32; ++i) {
        sum2 += (double) buf[i] * (double) buf[i];
    }
    const float rms = (float) std::sqrt(sum2 * (1.0 / 32.0));
    out->rms_f16    = htp_ext_kv_detail::f32_to_f16_bits(rms);

    const float q_rms = htp_ext_kv_detail::f16_bits_to_f32(out->rms_f16);
    const float inv_r = q_rms > 0.0f ? (1.0f / q_rms) : 0.0f;

    std::memset(out->qs, 0, sizeof(out->qs));
    for (int i = 0; i < 32; ++i) {
        const float z = buf[i] * inv_r;
        uint8_t q;
        if (z < 0.0f) {
            q = (z < -kLloydMax2BitMid) ? 0u : 1u;
        } else {
            q = (z >  kLloydMax2BitMid) ? 3u : 2u;
        }
        out->qs[i >> 2] |= (uint8_t) (q << ((i & 3) * 2));
        if (recon_rot) {
            recon_rot[i] = kLloydMax2BitCentroids[q] * q_rms;
        }
    }
}

static inline void htp_ext_kv_dequant_2bit_block(const htp_ext_kv_block_2bit * blk, float out[32], bool apply_inv_wht) {
    const float q_rms = htp_ext_kv_detail::f16_bits_to_f32(blk->rms_f16);
    for (int i = 0; i < 32; ++i) {
        const uint8_t q = (blk->qs[i >> 2] >> ((i & 3) * 2)) & 3u;
        out[i] = kLloydMax2BitCentroids[q] * q_rms;
    }
    if (apply_inv_wht) {
        htp_ext_fwht32_inplace(out);
    }
}

// TurboQuant-style FWHT32 + 2-bit Lloyd-Max base + 1-bit Fast-QJL residual sketch.
static inline void htp_ext_kv_quant_2bit_qjl_block(const float in[32], uint32_t seed, htp_ext_kv_block_2bit_qjl * out) {
    float rot[32];
    std::memcpy(rot, in, sizeof(rot));
    htp_ext_fwht32_inplace(rot);

    htp_ext_kv_block_2bit base;
    float recon_rot[32];
    htp_ext_kv_quant_2bit_block(rot, &base, recon_rot, false);
    out->rms_f16 = base.rms_f16;
    std::memcpy(out->qs, base.qs, sizeof(out->qs));

    float res[32];
    double norm2 = 0.0;
    for (int i = 0; i < 32; ++i) {
        res[i] = rot[i] - recon_rot[i];
        norm2 += (double) res[i] * (double) res[i];
    }
    out->res_norm_f16 = htp_ext_kv_detail::f32_to_f16_bits((float) std::sqrt(norm2));

    float proj[32];
    htp_ext_qjl_project32(res, seed, proj);
    uint32_t sbits = 0;
    for (int i = 0; i < 32; ++i) {
        if (proj[i] >= 0.0f) {
            sbits |= (1u << i);
        }
    }
    out->qjl_signs = sbits;
}

// Unbiased attention inner-product estimator <q, k> directly in rotated domain.
static inline float htp_ext_kv_dot_2bit_qjl_block(const float q_in[32], const htp_ext_kv_block_2bit_qjl * blk, uint32_t seed) {
    float q_rot[32];
    std::memcpy(q_rot, q_in, sizeof(q_rot));
    htp_ext_fwht32_inplace(q_rot);

    htp_ext_kv_block_2bit base;
    base.rms_f16 = blk->rms_f16;
    std::memcpy(base.qs, blk->qs, sizeof(base.qs));
    float k_rot[32];
    htp_ext_kv_dequant_2bit_block(&base, k_rot, false);

    double base_dot = 0.0;
    for (int i = 0; i < 32; ++i) {
        base_dot += (double) q_rot[i] * (double) k_rot[i];
    }

    const float res_norm = htp_ext_kv_detail::f16_bits_to_f32(blk->res_norm_f16);
    if (res_norm == 0.0f) {
        return (float) base_dot;
    }

    float q_proj[32];
    htp_ext_qjl_project32(q_rot, seed, q_proj);
    double sign_dot = 0.0;
    const uint32_t sbits = blk->qjl_signs;
    for (int i = 0; i < 32; ++i) {
        sign_dot += ((sbits >> i) & 1u) ? (double) q_proj[i] : -(double) q_proj[i];
    }

    // sqrt(pi / 2) / sqrt(32): exact unbiased scaling for 32-dim orthogonal RHT 1-bit sign sketch
    constexpr double kQjlScale = 1.2533141373155001 / 5.6568542494923806;
    return (float) (base_dot + kQjlScale * (double) res_norm * sign_dot);
}

static inline void htp_ext_kv_quant_q4_block(const float in[32], htp_ext_kv_block_q4 * out) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = std::fabs(in[i]);
        if (a > amax) amax = a;
    }
    const float scale = amax / 7.0f;
    out->scale_f16 = htp_ext_kv_detail::f32_to_f16_bits(scale);
    const float q_scale = htp_ext_kv_detail::f16_bits_to_f32(out->scale_f16);
    const float inv_s   = q_scale > 0.0f ? (1.0f / q_scale) : 0.0f;

    for (int i = 0; i < 16; ++i) {
        int q0 = (int) std::lroundf(in[2 * i + 0] * inv_s) + 8;
        int q1 = (int) std::lroundf(in[2 * i + 1] * inv_s) + 8;
        if (q0 < 1) q0 = 1; else if (q0 > 15) q0 = 15;
        if (q1 < 1) q1 = 1; else if (q1 > 15) q1 = 15;
        out->qs[i] = (uint8_t) ((q0 & 0x0f) | ((q1 & 0x0f) << 4));
    }
}

static inline void htp_ext_kv_dequant_q4_block(const htp_ext_kv_block_q4 * blk, float out[32]) {
    const float q_scale = htp_ext_kv_detail::f16_bits_to_f32(blk->scale_f16);
    for (int i = 0; i < 16; ++i) {
        const int q0 = (int) (blk->qs[i] & 0x0fu) - 8;
        const int q1 = (int) (blk->qs[i] >> 4) - 8;
        out[2 * i + 0] = (float) q0 * q_scale;
        out[2 * i + 1] = (float) q1 * q_scale;
    }
}

static inline bool htp_ext_kv_codec_pack_layer(
    const float *           src_f32,
    uint16_t                layer_idx,
    uint16_t                n_kv_heads,
    uint32_t                n_tokens,
    uint16_t                head_dim,
    bool                    is_key,
    htp_ext_kv_codec_mode   mode,
    float                   auto_max_rel_mse,
    htp_ext_kv_layer_packet * pkt
) {
    if (!src_f32 || !pkt || head_dim == 0 || (head_dim % 32u) != 0 || n_kv_heads == 0 || n_tokens == 0) {
        return false;
    }

    const size_t n_elems  = (size_t) n_kv_heads * (size_t) n_tokens * (size_t) head_dim;
    const size_t n_blocks = n_elems / 32u;

    pkt->magic      = htp_ext_kv_layer_packet::kMagic;
    pkt->layer_idx  = layer_idx;
    pkt->n_kv_heads = n_kv_heads;
    pkt->n_tokens   = n_tokens;
    pkt->head_dim   = head_dim;
    pkt->is_key     = is_key ? 1u : 0u;
    pkt->req_mode   = (uint8_t) mode;
    pkt->block_modes.resize(n_blocks);
    pkt->payload.clear();
    pkt->payload.reserve(n_blocks * 18u);

    size_t fallback_cnt = 0;
    auto append_bytes = [&](const void * ptr, size_t len) {
        const uint8_t * b = (const uint8_t *) ptr;
        pkt->payload.insert(pkt->payload.end(), b, b + len);
    };

    for (size_t bi = 0; bi < n_blocks; ++bi) {
        const float * x = src_f32 + bi * 32u;
        const uint32_t seed = ((uint32_t) layer_idx << 20) ^ (uint32_t) bi ^ (is_key ? 0x55aa55aau : 0xaa55aa55u);
        htp_ext_kv_codec_mode chosen = mode;

        if (mode == HTP_EXT_KV_MODE_AUTO) {
            chosen = is_key ? HTP_EXT_KV_MODE_2BIT_QJL : HTP_EXT_KV_MODE_2BIT_WHT;
            // Measure rotated 2-bit relative MSE; escalate extreme blocks to Q4_0
            float rot[32];
            std::memcpy(rot, x, sizeof(rot));
            htp_ext_fwht32_inplace(rot);
            htp_ext_kv_block_2bit probe;
            float recon[32];
            htp_ext_kv_quant_2bit_block(rot, &probe, recon, false);
            double err2 = 0.0, ref2 = 0.0;
            for (int j = 0; j < 32; ++j) {
                const double d = (double) rot[j] - (double) recon[j];
                err2 += d * d;
                ref2 += (double) rot[j] * (double) rot[j];
            }
            if (ref2 > 1e-12 && (err2 / ref2) > (double) auto_max_rel_mse) {
                chosen = HTP_EXT_KV_MODE_Q4_0;
                fallback_cnt++;
            }
        }

        pkt->block_modes[bi] = (uint8_t) chosen;
        if (chosen == HTP_EXT_KV_MODE_2BIT_WHT) {
            htp_ext_kv_block_2bit blk;
            htp_ext_kv_quant_2bit_block(x, &blk, nullptr, true);
            append_bytes(&blk, sizeof(blk));
        } else if (chosen == HTP_EXT_KV_MODE_2BIT_QJL) {
            htp_ext_kv_block_2bit_qjl blk;
            htp_ext_kv_quant_2bit_qjl_block(x, seed, &blk);
            append_bytes(&blk, sizeof(blk));
        } else if (chosen == HTP_EXT_KV_MODE_Q4_0) {
            htp_ext_kv_block_q4 blk;
            htp_ext_kv_quant_q4_block(x, &blk);
            append_bytes(&blk, sizeof(blk));
        } else {
            uint16_t raw[32];
            for (int j = 0; j < 32; ++j) {
                raw[j] = htp_ext_kv_detail::f32_to_f16_bits(x[j]);
            }
            append_bytes(raw, sizeof(raw));
        }
    }

    uint32_t crc = htp_ext_kv_detail::crc32_bytes(pkt->block_modes.data(), pkt->block_modes.size(), 0);
    crc = htp_ext_kv_detail::crc32_bytes(pkt->payload.data(), pkt->payload.size(), crc);
    pkt->crc32 = crc;

    pkt->stats.raw_f16_bytes   = n_elems * sizeof(uint16_t);
    pkt->stats.wire_bytes      = 24u + pkt->block_modes.size() + pkt->payload.size();
    pkt->stats.total_blocks    = n_blocks;
    pkt->stats.fallback_blocks = fallback_cnt;
    return true;
}

static inline bool htp_ext_kv_codec_unpack_layer(const htp_ext_kv_layer_packet & pkt, std::vector<float> * dst_f32) {
    if (!dst_f32 || pkt.magic != htp_ext_kv_layer_packet::kMagic) {
        return false;
    }
    uint32_t crc = htp_ext_kv_detail::crc32_bytes(pkt.block_modes.data(), pkt.block_modes.size(), 0);
    crc = htp_ext_kv_detail::crc32_bytes(pkt.payload.data(), pkt.payload.size(), crc);
    if (crc != pkt.crc32) {
        return false;
    }

    const size_t n_elems  = (size_t) pkt.n_kv_heads * (size_t) pkt.n_tokens * (size_t) pkt.head_dim;
    const size_t n_blocks = n_elems / 32u;
    if (pkt.block_modes.size() != n_blocks) {
        return false;
    }

    dst_f32->resize(n_elems);
    size_t off = 0;
    for (size_t bi = 0; bi < n_blocks; ++bi) {
        float * out = dst_f32->data() + bi * 32u;
        const uint8_t m = pkt.block_modes[bi];
        if (m == HTP_EXT_KV_MODE_2BIT_WHT) {
            if (off + sizeof(htp_ext_kv_block_2bit) > pkt.payload.size()) return false;
            htp_ext_kv_block_2bit blk;
            std::memcpy(&blk, pkt.payload.data() + off, sizeof(blk));
            off += sizeof(blk);
            htp_ext_kv_dequant_2bit_block(&blk, out, true);
        } else if (m == HTP_EXT_KV_MODE_2BIT_QJL) {
            if (off + sizeof(htp_ext_kv_block_2bit_qjl) > pkt.payload.size()) return false;
            htp_ext_kv_block_2bit_qjl qblk;
            std::memcpy(&qblk, pkt.payload.data() + off, sizeof(qblk));
            off += sizeof(qblk);
            htp_ext_kv_block_2bit blk;
            blk.rms_f16 = qblk.rms_f16;
            std::memcpy(blk.qs, qblk.qs, sizeof(blk.qs));
            htp_ext_kv_dequant_2bit_block(&blk, out, true);
        } else if (m == HTP_EXT_KV_MODE_Q4_0) {
            if (off + sizeof(htp_ext_kv_block_q4) > pkt.payload.size()) return false;
            htp_ext_kv_block_q4 blk;
            std::memcpy(&blk, pkt.payload.data() + off, sizeof(blk));
            off += sizeof(blk);
            htp_ext_kv_dequant_q4_block(&blk, out);
        } else if (m == HTP_EXT_KV_MODE_F16) {
            if (off + 64u > pkt.payload.size()) return false;
            uint16_t raw[32];
            std::memcpy(raw, pkt.payload.data() + off, 64u);
            off += 64u;
            for (int j = 0; j < 32; ++j) {
                out[j] = htp_ext_kv_detail::f16_bits_to_f32(raw[j]);
            }
        } else {
            return false;
        }
    }
    return off == pkt.payload.size();
}
