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
    HTP_EXT_KV_MODE_F16           = 0, // raw FP16 (16.0 bpw, 1.00x)
    HTP_EXT_KV_MODE_Q4_0          = 1, // 4-bit symmetric group-32 (4.5 bpw, 3.56x vs FP16)
    HTP_EXT_KV_MODE_2BIT_WHT      = 2, // FWHT32 + 2-bit asymmetric group-32 (3.0 bpw, 5.33x vs FP16)
    HTP_EXT_KV_MODE_2BIT_QJL      = 3, // FWHT32 + 2-bit + 1-bit Fast-QJL sketch (4.5 bpw, 3.56x vs FP16)
    HTP_EXT_KV_MODE_AUTO          = 4, // MSE-guarded adaptive mode
    HTP_EXT_KV_MODE_SPLITZIP_F16  = 5, // SplitZip lossless exponent-split FP16 (0 bit diffs)
    HTP_EXT_KV_MODE_SPLITZIP_BF16 = 6, // SplitZip lossless exponent-split BF16 (0 bit diffs)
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

static inline float sanitize_finite(float v) {
    return std::isfinite(v) ? v : 0.0f;
}

static inline uint16_t f32_to_bf16_bits(float v) {
    uint32_t x;
    std::memcpy(&x, &v, sizeof(x));
    if ((x & 0x7fffffffu) > 0x7f800000u) {
        return (uint16_t) ((x >> 16) | 0x0040u); // quiet NaN
    }
    const uint32_t lsb = (x >> 16) & 1u;
    const uint32_t rounding_bias = 0x7fffu + lsb;
    return (uint16_t) ((x + rounding_bias) >> 16);
}

static inline float bf16_bits_to_f32(uint16_t b) {
    const uint32_t x = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &x, sizeof(f));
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
    for (int i = 0; i < 32; ++i) {
        buf[i] = htp_ext_kv_detail::sanitize_finite(in[i]);
    }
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
    for (int i = 0; i < 32; ++i) {
        rot[i] = htp_ext_kv_detail::sanitize_finite(in[i]);
    }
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
    float clean[32];
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        clean[i] = htp_ext_kv_detail::sanitize_finite(in[i]);
        const float a = std::fabs(clean[i]);
        if (a > amax) amax = a;
    }
    const float scale = amax / 7.0f;
    out->scale_f16 = htp_ext_kv_detail::f32_to_f16_bits(scale);
    const float q_scale = htp_ext_kv_detail::f16_bits_to_f32(out->scale_f16);
    const float inv_s   = q_scale > 0.0f ? (1.0f / q_scale) : 0.0f;

    for (int i = 0; i < 16; ++i) {
        int q0 = (int) std::lroundf(clean[2 * i + 0] * inv_s) + 8;
        int q1 = (int) std::lroundf(clean[2 * i + 1] * inv_s) + 8;
        if (q0 < 1) q0 = 1; else if (q0 > 15) q0 = 15;
        if (q1 < 1) q1 = 1; else if (q1 > 15) q1 = 15;
        out->qs[i] = (uint8_t) ((q0 & 0x0f) | ((q1 & 0x0f) << 4));
    }
}

// SplitZip (arXiv 2025/2026) bit-exact lossless exponent-split wire codec for FP16/BF16 KV tensors.
// Splits each 16-bit element into an entropy-concentrated exponent stream (encoded per 128-elem tile
// using the smallest of 1-bit top-1 dict, 2-bit top-3 dict, or raw bypass) plus a bit-tight sign+mantissa plane.
static constexpr uint32_t kSplitZipMagic      = 0x53505A50u; // 'SPZP'
static constexpr size_t   kSplitZipHeaderSize = 16u;
static constexpr size_t   kSplitZipTileElems  = 256u; // c[0] >= 1 guarantees n_esc <= 255 fits in uint8_t

enum htp_ext_splitzip_tile_mode : uint8_t {
    HTP_SPLITZIP_TILE_RAW   = 0,
    HTP_SPLITZIP_TILE_DICT1 = 1,
    HTP_SPLITZIP_TILE_DICT3 = 2,
    HTP_SPLITZIP_TILE_HUFF6 = 3, // 2-bit top-3 (00/01/10) + 4-bit next-3 (1100/1101/1110) + 1111 escape
};

static inline size_t htp_ext_kv_splitzip_max_bytes(size_t n_elems) {
    const size_t n_tiles = (n_elems + kSplitZipTileElems - 1u) / kSplitZipTileElems;
    return kSplitZipHeaderSize + n_tiles + n_elems * sizeof(uint16_t);
}

static inline size_t htp_ext_kv_splitzip_encode_u16(
    const uint16_t * src,
    size_t           n_elems,
    bool             is_bf16,
    uint8_t *        dst,
    size_t           dst_cap
) {
    if (!dst || (!src && n_elems > 0) || n_elems > UINT32_MAX || dst_cap < kSplitZipHeaderSize) {
        return 0;
    }

    const uint32_t magic = kSplitZipMagic;
    const uint32_t ne32  = (uint32_t) n_elems;
    const uint8_t  bf16_b = is_bf16 ? 1u : 0u;
    const uint8_t  zero8  = 0u;
    const uint16_t zero16 = 0u;
    std::memcpy(dst + 0, &magic, 4);
    std::memcpy(dst + 4, &ne32, 4);
    dst[8] = bf16_b;
    dst[9] = zero8;
    std::memcpy(dst + 10, &zero16, 2);

    size_t off = kSplitZipHeaderSize;
    const uint32_t exp_bits = is_bf16 ? 8u : 5u;
    const uint32_t n_bins   = is_bf16 ? 256u : 32u;

    for (size_t base = 0; base < n_elems; base += kSplitZipTileElems) {
        const size_t n = (n_elems - base < kSplitZipTileElems) ? (n_elems - base) : kSplitZipTileElems;
        uint8_t  exps[kSplitZipTileElems];
        uint16_t sms[kSplitZipTileElems];
        uint16_t hist[256] = {};

        for (size_t i = 0; i < n; ++i) {
            const uint16_t u = src[base + i];
            uint8_t  e;
            uint16_t sm;
            if (is_bf16) {
                e  = (uint8_t) ((u >> 7) & 0xffu);
                sm = (uint16_t) (((u & 0x8000u) >> 8) | (u & 0x007fu));
            } else {
                e  = (uint8_t) ((u >> 10) & 0x1fu);
                sm = (uint16_t) (((u & 0x8000u) >> 5) | (u & 0x03ffu));
            }
            exps[i] = e;
            sms[i]  = sm;
            hist[e]++;
        }

        // Top-6 frequent exponents (deterministic tie-break by lower bin index).
        uint8_t  d[6] = { 0, 1, 2, 3, 4, 5 };
        uint16_t c[6] = { 0, 0, 0, 0, 0, 0 };
        for (uint32_t b = 0; b < n_bins; ++b) {
            const uint16_t cnt = hist[b];
            for (int k = 0; k < 6; ++k) {
                if (cnt > c[k]) {
                    for (int m = 5; m > k; --m) {
                        c[m] = c[m - 1];
                        d[m] = d[m - 1];
                    }
                    c[k] = cnt;
                    d[k] = (uint8_t) b;
                    break;
                }
            }
        }
        // Keep dictionary entries distinct when fewer than 6 unique exponents appear.
        for (int k = 1; k < 6; ++k) {
            bool dup = false;
            for (int j = 0; j < k; ++j) {
                if (d[k] == d[j]) { dup = true; break; }
            }
            if (dup) {
                for (uint32_t cand = 0; cand < n_bins; ++cand) {
                    bool used = false;
                    for (int j = 0; j < k; ++j) {
                        if ((uint8_t) cand == d[j]) { used = true; break; }
                    }
                    if (!used) {
                        d[k] = (uint8_t) cand;
                        break;
                    }
                }
            }
        }

        const size_t raw_sz    = n * 2u;
        const size_t mant_sz   = is_bf16 ? n : ((n * 11u + 7u) / 8u);
        const size_t esc1      = n - (size_t) c[0];
        const size_t dict1_sz  = 2u + ((n + 7u) / 8u) + ((esc1 * exp_bits + 7u) / 8u) + mant_sz;
        const size_t top3_cnt  = (size_t) c[0] + (size_t) c[1] + (size_t) c[2];
        const size_t esc3      = n - top3_cnt;
        const size_t dict3_sz  = 4u + ((n * 2u + 7u) / 8u) + ((esc3 * exp_bits + 7u) / 8u) + mant_sz;
        const size_t mid3_cnt  = (size_t) c[3] + (size_t) c[4] + (size_t) c[5];
        const size_t esc6      = n - top3_cnt - mid3_cnt;
        const size_t huff_bits = top3_cnt * 2u + (mid3_cnt + esc6) * 4u;
        const size_t huff6_sz  = 7u + ((huff_bits + 7u) / 8u) + ((esc6 * exp_bits + 7u) / 8u) + mant_sz;

        uint8_t mode    = HTP_SPLITZIP_TILE_RAW;
        size_t  best_sz = raw_sz;
        if (dict1_sz < best_sz) {
            mode    = HTP_SPLITZIP_TILE_DICT1;
            best_sz = dict1_sz;
        }
        if (dict3_sz < best_sz) {
            mode    = HTP_SPLITZIP_TILE_DICT3;
            best_sz = dict3_sz;
        }
        if (huff6_sz < best_sz) {
            mode    = HTP_SPLITZIP_TILE_HUFF6;
            best_sz = huff6_sz;
        }

        if (off + 1u + best_sz > dst_cap) {
            return 0;
        }

        dst[off++] = mode;
        if (mode == HTP_SPLITZIP_TILE_RAW) {
            std::memcpy(dst + off, src + base, raw_sz);
            off += raw_sz;
            continue;
        }

        uint8_t escapes[kSplitZipTileElems];
        size_t  n_esc = 0;

        if (mode == HTP_SPLITZIP_TILE_DICT1) {
            dst[off++] = d[0];
            dst[off++] = (uint8_t) esc1;
            const size_t tag_bytes = (n + 7u) / 8u;
            std::memset(dst + off, 0, tag_bytes);
            for (size_t i = 0; i < n; ++i) {
                if (exps[i] != d[0]) {
                    dst[off + (i >> 3)] |= (uint8_t) (1u << (i & 7u));
                    escapes[n_esc++] = exps[i];
                }
            }
            off += tag_bytes;
        } else if (mode == HTP_SPLITZIP_TILE_DICT3) {
            dst[off++] = d[0];
            dst[off++] = d[1];
            dst[off++] = d[2];
            dst[off++] = (uint8_t) esc3;
            const size_t tag_bytes = (n * 2u + 7u) / 8u;
            std::memset(dst + off, 0, tag_bytes);
            for (size_t i = 0; i < n; ++i) {
                uint8_t tag = 3u;
                if (exps[i] == d[0])      tag = 0u;
                else if (exps[i] == d[1]) tag = 1u;
                else if (exps[i] == d[2]) tag = 2u;
                else                      escapes[n_esc++] = exps[i];
                dst[off + (i >> 2)] |= (uint8_t) (tag << ((i & 3u) * 2u));
            }
            off += tag_bytes;
        } else {
            for (int k = 0; k < 6; ++k) dst[off++] = d[k];
            dst[off++] = (uint8_t) esc6;
            const size_t tag_bytes = (huff_bits + 7u) / 8u;
            std::memset(dst + off, 0, tag_bytes);
            uint32_t acc = 0, bits = 0;
            size_t   out_i = 0;
            for (size_t i = 0; i < n; ++i) {
                uint32_t code = 0x0fu; // 1111 = escape (LSB-first: low 2 bits = 3, next 2 bits = 3)
                uint32_t clen = 4u;
                if (exps[i] == d[0])      { code = 0u; clen = 2u; }
                else if (exps[i] == d[1]) { code = 1u; clen = 2u; }
                else if (exps[i] == d[2]) { code = 2u; clen = 2u; }
                else if (exps[i] == d[3]) { code = 0x03u | (0u << 2); clen = 4u; }
                else if (exps[i] == d[4]) { code = 0x03u | (1u << 2); clen = 4u; }
                else if (exps[i] == d[5]) { code = 0x03u | (2u << 2); clen = 4u; }
                else                      { escapes[n_esc++] = exps[i]; }
                acc |= (code << bits);
                bits += clen;
                while (bits >= 8u) {
                    dst[off + out_i++] = (uint8_t) (acc & 0xffu);
                    acc >>= 8;
                    bits -= 8u;
                }
            }
            if (bits > 0) {
                dst[off + out_i++] = (uint8_t) (acc & 0xffu);
            }
            off += tag_bytes;
        }

        // Pack escape exponents (8 bits/esc for BF16, bit-tight 5 bits/esc for FP16).
        const size_t esc_bytes = (n_esc * exp_bits + 7u) / 8u;
        if (is_bf16) {
            if (n_esc > 0) {
                std::memcpy(dst + off, escapes, n_esc);
            }
        } else {
            std::memset(dst + off, 0, esc_bytes);
            uint32_t acc = 0;
            uint32_t bits = 0;
            size_t   out_i = 0;
            for (size_t i = 0; i < n_esc; ++i) {
                acc |= ((uint32_t) (escapes[i] & 0x1fu)) << bits;
                bits += 5u;
                while (bits >= 8u) {
                    dst[off + out_i++] = (uint8_t) (acc & 0xffu);
                    acc >>= 8;
                    bits -= 8u;
                }
            }
            if (bits > 0) {
                dst[off + out_i++] = (uint8_t) (acc & 0xffu);
            }
        }
        off += esc_bytes;

        // Pack sign+mantissa plane (8 bits/elem for BF16, bit-tight 11 bits/elem for FP16).
        if (is_bf16) {
            for (size_t i = 0; i < n; ++i) {
                dst[off + i] = (uint8_t) sms[i];
            }
        } else {
            std::memset(dst + off, 0, mant_sz);
            uint32_t acc = 0;
            uint32_t bits = 0;
            size_t   out_i = 0;
            for (size_t i = 0; i < n; ++i) {
                acc |= ((uint32_t) (sms[i] & 0x07ffu)) << bits;
                bits += 11u;
                while (bits >= 8u) {
                    dst[off + out_i++] = (uint8_t) (acc & 0xffu);
                    acc >>= 8;
                    bits -= 8u;
                }
            }
            if (bits > 0) {
                dst[off + out_i++] = (uint8_t) (acc & 0xffu);
            }
        }
        off += mant_sz;
    }

    uint32_t crc = htp_ext_kv_detail::crc32_bytes(dst, 12u, 0);
    crc = htp_ext_kv_detail::crc32_bytes(dst + kSplitZipHeaderSize, off - kSplitZipHeaderSize, crc);
    std::memcpy(dst + 12, &crc, 4);
    return off;
}

static inline bool htp_ext_kv_splitzip_decode_u16(
    const uint8_t * src,
    size_t          src_bytes,
    uint16_t *      dst,
    size_t          expected_elems,
    bool *          is_bf16_out = nullptr
) {
    if (!src || src_bytes < kSplitZipHeaderSize || (!dst && expected_elems > 0)) {
        return false;
    }

    uint32_t magic = 0, ne32 = 0, stored_crc = 0;
    uint16_t reserved = 0;
    std::memcpy(&magic, src + 0, 4);
    std::memcpy(&ne32, src + 4, 4);
    const uint8_t bf16_b = src[8];
    const uint8_t flags  = src[9];
    std::memcpy(&reserved, src + 10, 2);
    std::memcpy(&stored_crc, src + 12, 4);

    if (magic != kSplitZipMagic || (size_t) ne32 != expected_elems || bf16_b > 1u || flags != 0u || reserved != 0u) {
        return false;
    }

    uint32_t crc = htp_ext_kv_detail::crc32_bytes(src, 12u, 0);
    crc = htp_ext_kv_detail::crc32_bytes(src + kSplitZipHeaderSize, src_bytes - kSplitZipHeaderSize, crc);
    if (crc != stored_crc) {
        return false;
    }

    const bool     is_bf16  = (bf16_b != 0u);
    const uint32_t exp_bits = is_bf16 ? 8u : 5u;
    if (is_bf16_out) {
        *is_bf16_out = is_bf16;
    }

    size_t off = kSplitZipHeaderSize;
    for (size_t base = 0; base < expected_elems; base += kSplitZipTileElems) {
        if (off >= src_bytes) {
            return false;
        }
        const size_t  n    = (expected_elems - base < kSplitZipTileElems) ? (expected_elems - base) : kSplitZipTileElems;
        const uint8_t mode = src[off++];

        if (mode == HTP_SPLITZIP_TILE_RAW) {
            const size_t raw_sz = n * 2u;
            if (off + raw_sz > src_bytes) {
                return false;
            }
            std::memcpy(dst + base, src + off, raw_sz);
            off += raw_sz;
            continue;
        }

        if (mode != HTP_SPLITZIP_TILE_DICT1 && mode != HTP_SPLITZIP_TILE_DICT3 && mode != HTP_SPLITZIP_TILE_HUFF6) {
            return false;
        }

        uint8_t d[6] = { 0, 0, 0, 0, 0, 0 };
        size_t  n_esc = 0;
        if (mode == HTP_SPLITZIP_TILE_DICT1) {
            if (off + 2u > src_bytes) return false;
            d[0]  = src[off++];
            n_esc = src[off++];
        } else if (mode == HTP_SPLITZIP_TILE_DICT3) {
            if (off + 4u > src_bytes) return false;
            d[0]  = src[off++];
            d[1]  = src[off++];
            d[2]  = src[off++];
            n_esc = src[off++];
        } else {
            if (off + 7u > src_bytes) return false;
            for (int k = 0; k < 6; ++k) d[k] = src[off++];
            n_esc = src[off++];
        }
        if (n_esc > n) {
            return false;
        }

        const size_t esc_bytes = (n_esc * exp_bits + 7u) / 8u;
        const size_t mant_sz   = is_bf16 ? n : ((n * 11u + 7u) / 8u);

        uint8_t exps[kSplitZipTileElems];
        uint8_t esc_pos[kSplitZipTileElems];
        size_t  esc_i = 0;

        if (mode == HTP_SPLITZIP_TILE_DICT1) {
            const size_t tag_bytes = (n + 7u) / 8u;
            if (off + tag_bytes + esc_bytes + mant_sz > src_bytes) return false;
            const uint8_t * tags_ptr = src + off;
            off += tag_bytes;
            for (size_t i = 0; i < n; ++i) {
                const uint8_t t = (tags_ptr[i >> 3] >> (i & 7u)) & 1u;
                if (t == 0u) {
                    exps[i] = d[0];
                } else {
                    if (esc_i >= n_esc) return false;
                    esc_pos[esc_i++] = (uint8_t) i;
                }
            }
        } else if (mode == HTP_SPLITZIP_TILE_DICT3) {
            const size_t tag_bytes = (n * 2u + 7u) / 8u;
            if (off + tag_bytes + esc_bytes + mant_sz > src_bytes) return false;
            const uint8_t * tags_ptr = src + off;
            off += tag_bytes;
            for (size_t i = 0; i < n; ++i) {
                const uint8_t t = (tags_ptr[i >> 2] >> ((i & 3u) * 2u)) & 3u;
                if (t < 3u) {
                    exps[i] = d[t];
                } else {
                    if (esc_i >= n_esc) return false;
                    esc_pos[esc_i++] = (uint8_t) i;
                }
            }
        } else {
            // Decode variable-length HUFF6 bit stream first to know exact tag_bytes.
            uint32_t acc = 0, bits = 0;
            size_t   in_i = 0;
            const size_t avail_tags = src_bytes - off;
            if (avail_tags < esc_bytes + mant_sz) return false;
            const size_t max_tag_bytes = avail_tags - esc_bytes - mant_sz;
            for (size_t i = 0; i < n; ++i) {
                if (bits < 2u) {
                    if (in_i >= max_tag_bytes) return false;
                    acc |= ((uint32_t) src[off + in_i++]) << bits;
                    bits += 8u;
                }
                const uint32_t t0 = acc & 3u;
                acc >>= 2;
                bits -= 2u;
                if (t0 < 3u) {
                    exps[i] = d[t0];
                } else {
                    if (bits < 2u) {
                        if (in_i >= max_tag_bytes) return false;
                        acc |= ((uint32_t) src[off + in_i++]) << bits;
                        bits += 8u;
                    }
                    const uint32_t t1 = acc & 3u;
                    acc >>= 2;
                    bits -= 2u;
                    if (t1 < 3u) {
                        exps[i] = d[3u + t1];
                    } else {
                        if (esc_i >= n_esc) return false;
                        esc_pos[esc_i++] = (uint8_t) i;
                    }
                }
            }
            off += in_i;
        }
        if (esc_i != n_esc) {
            return false;
        }

        if (off + esc_bytes + mant_sz > src_bytes) {
            return false;
        }
        const uint8_t * esc_ptr  = src + off;
        off += esc_bytes;
        const uint8_t * mant_ptr = src + off;
        off += mant_sz;

        if (is_bf16) {
            for (size_t i = 0; i < n_esc; ++i) {
                exps[esc_pos[i]] = esc_ptr[i];
            }
        } else {
            uint32_t acc = 0, bits = 0;
            size_t   in_i = 0;
            for (size_t i = 0; i < n_esc; ++i) {
                while (bits < 5u && in_i < esc_bytes) {
                    acc |= ((uint32_t) esc_ptr[in_i++]) << bits;
                    bits += 8u;
                }
                exps[esc_pos[i]] = (uint8_t) (acc & 0x1fu);
                acc >>= 5;
                bits -= 5u;
            }
        }

        if (is_bf16) {
            for (size_t i = 0; i < n; ++i) {
                const uint16_t sm = mant_ptr[i];
                dst[base + i] = (uint16_t) (((sm & 0x0080u) << 8) | ((uint16_t) exps[i] << 7) | (sm & 0x007fu));
            }
        } else {
            uint32_t acc = 0, bits = 0;
            size_t   in_i = 0;
            for (size_t i = 0; i < n; ++i) {
                while (bits < 11u && in_i < mant_sz) {
                    acc |= ((uint32_t) mant_ptr[in_i++]) << bits;
                    bits += 8u;
                }
                const uint16_t sm = (uint16_t) (acc & 0x07ffu);
                acc >>= 11;
                bits -= 11u;
                dst[base + i] = (uint16_t) (((sm & 0x0400u) << 5) | ((uint16_t) (exps[i] & 0x1fu) << 10) | (sm & 0x03ffu));
            }
        }
    }

    return off == src_bytes;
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

    const uint64_t ht = (uint64_t) n_kv_heads * (uint64_t) n_tokens;
    if (ht > (uint64_t) (SIZE_MAX / head_dim)) {
        return false;
    }
    const size_t n_elems  = (size_t) (ht * (uint64_t) head_dim);
    const size_t n_blocks = n_elems / 32u;

    pkt->magic      = htp_ext_kv_layer_packet::kMagic;
    pkt->layer_idx  = layer_idx;
    pkt->n_kv_heads = n_kv_heads;
    pkt->n_tokens   = n_tokens;
    pkt->head_dim   = head_dim;
    pkt->is_key     = is_key ? 1u : 0u;
    pkt->req_mode   = (uint8_t) mode;
    pkt->block_modes.clear();
    pkt->payload.clear();

    if (mode == HTP_EXT_KV_MODE_SPLITZIP_F16 || mode == HTP_EXT_KV_MODE_SPLITZIP_BF16) {
        const bool is_bf16 = (mode == HTP_EXT_KV_MODE_SPLITZIP_BF16);
        std::vector<uint16_t> raw16(n_elems);
        for (size_t i = 0; i < n_elems; ++i) {
            raw16[i] = is_bf16 ? htp_ext_kv_detail::f32_to_bf16_bits(src_f32[i])
                               : htp_ext_kv_detail::f32_to_f16_bits(src_f32[i]);
        }
        pkt->payload.resize(htp_ext_kv_splitzip_max_bytes(n_elems));
        const size_t sz = htp_ext_kv_splitzip_encode_u16(raw16.data(), n_elems, is_bf16, pkt->payload.data(), pkt->payload.size());
        if (sz == 0) {
            pkt->payload.clear();
            return false;
        }
        pkt->payload.resize(sz);
        pkt->block_modes.assign(1u, (uint8_t) mode);
        uint32_t crc = htp_ext_kv_detail::crc32_bytes(pkt->block_modes.data(), pkt->block_modes.size(), 0);
        crc = htp_ext_kv_detail::crc32_bytes(pkt->payload.data(), pkt->payload.size(), crc);
        pkt->crc32 = crc;
        pkt->stats.raw_f16_bytes   = n_elems * sizeof(uint16_t);
        pkt->stats.wire_bytes      = 24u + pkt->block_modes.size() + pkt->payload.size();
        pkt->stats.total_blocks    = n_blocks;
        pkt->stats.fallback_blocks = 0;
        return true;
    }

    pkt->block_modes.resize(n_blocks);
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
    if (!dst_f32 || pkt.magic != htp_ext_kv_layer_packet::kMagic ||
        pkt.head_dim == 0 || (pkt.head_dim % 32u) != 0 || pkt.n_kv_heads == 0 || pkt.n_tokens == 0) {
        return false;
    }
    uint32_t crc = htp_ext_kv_detail::crc32_bytes(pkt.block_modes.data(), pkt.block_modes.size(), 0);
    crc = htp_ext_kv_detail::crc32_bytes(pkt.payload.data(), pkt.payload.size(), crc);
    if (crc != pkt.crc32) {
        return false;
    }

    const uint64_t ht = (uint64_t) pkt.n_kv_heads * (uint64_t) pkt.n_tokens;
    if (ht > (uint64_t) (SIZE_MAX / pkt.head_dim)) {
        return false;
    }
    const size_t n_elems  = (size_t) (ht * (uint64_t) pkt.head_dim);
    const size_t n_blocks = n_elems / 32u;

    if (pkt.req_mode == HTP_EXT_KV_MODE_SPLITZIP_F16 || pkt.req_mode == HTP_EXT_KV_MODE_SPLITZIP_BF16) {
        if (pkt.block_modes.size() != 1u || pkt.block_modes[0] != pkt.req_mode) {
            return false;
        }
        std::vector<uint16_t> raw16(n_elems);
        bool is_bf16 = false;
        if (!htp_ext_kv_splitzip_decode_u16(pkt.payload.data(), pkt.payload.size(), raw16.data(), n_elems, &is_bf16)) {
            return false;
        }
        if (is_bf16 != (pkt.req_mode == HTP_EXT_KV_MODE_SPLITZIP_BF16)) {
            return false;
        }
        dst_f32->resize(n_elems);
        for (size_t i = 0; i < n_elems; ++i) {
            (*dst_f32)[i] = is_bf16 ? htp_ext_kv_detail::bf16_bits_to_f32(raw16[i])
                                    : htp_ext_kv_detail::f16_bits_to_f32(raw16[i]);
        }
        return true;
    }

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
