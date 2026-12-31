#pragma once

// ARMv8.7 i8mm (SMMLA) + DOTPROD 4x8 / 8x4 microkernels for 2-bit and ternary weights:
//   - PTQ1_0  (QK=128, 28 B/blk, 1.7500 bpw, 5-trit/byte base-3)
//   - TQ1_0   (QK=256, 54 B/blk, 1.6875 bpw, 5-trit/byte base-3)
//   - TQ2_0   (QK=256, 66 B/blk, 2.0625 bpw, 2-bit ternary)
//   - Q2_0    (QK=64,  18 B/blk, 2.2500 bpw, 2-bit {-1, 0, +1, +2})
//   - Q2_ASYM (QK=64,  20 B/blk, 2.5000 bpw, asymmetric d*q + m via Q8_1 block sums)
// Also includes an SM8975/SM8845 ARM-vs-Hexagon roofline dispatch selector for hybrid CPU+HTP execution.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

// ---- Portable IEEE-754 FP16 <-> FP32 conversion ----

static inline float htp_arm_fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                e--;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline float htp_arm_fp16_to_fp32_safe(uint16_t h) {
    if (((h >> 10) & 0x1Fu) == 31u) {
        return 0.0f;
    }
    return htp_arm_fp16_to_fp32(h);
}

static inline uint16_t htp_arm_fp32_to_fp16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp  = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 255u) {
        return (uint16_t) (sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    int32_t e = (int32_t) exp - 127 + 15;
    if (e >= 31) {
        return (uint16_t) (sign | 0x7C00u);
    }
    if (e <= 0) {
        if (e < -10) {
            return (uint16_t) sign;
        }
        const uint32_t m = (mant | 0x00800000u) >> (uint32_t) (1 - e);
        return (uint16_t) (sign | ((m + 0x00001000u) >> 13));
    }
    const uint32_t m_round = mant + 0x00001000u;
    if (m_round & 0x00800000u) {
        e++;
        if (e >= 31) {
            return (uint16_t) (sign | 0x7C00u);
        }
        return (uint16_t) (sign | ((uint32_t) e << 10));
    }
    return (uint16_t) (sign | ((uint32_t) e << 10) | (m_round >> 13));
}

// ---- Wire-compatible ggml block layouts ----

#define HTP_ARM_QK_Q8_0   32
#define HTP_ARM_QK_Q8_1   32
#define HTP_ARM_QK_Q2_0   64
#define HTP_ARM_QK_PTQ1_0 128
#define HTP_ARM_QK_K      256

struct htp_arm_block_q8_0 {
    uint16_t d;
    int8_t   qs[HTP_ARM_QK_Q8_0];
};
static_assert(sizeof(htp_arm_block_q8_0) == 34, "q8_0 block size mismatch");

struct htp_arm_block_q8_1 {
    uint16_t d;
    uint16_t s; // d * sum(qs[i])
    int8_t   qs[HTP_ARM_QK_Q8_1];
};
static_assert(sizeof(htp_arm_block_q8_1) == 36, "q8_1 block size mismatch");

struct htp_arm_block_ptq1_0 {
    uint8_t  qs[24]; // 5 trits/byte: 16*5 + 8*5 = 120 trits
    uint8_t  qh[2];  // 4 trits/byte: 8 trits
    uint16_t d;
};
static_assert(sizeof(htp_arm_block_ptq1_0) == 28, "ptq1_0 block size mismatch");

struct htp_arm_block_tq1_0 {
    uint8_t  qs[48]; // 5 trits/byte: 32*5 + 16*5 = 240 trits
    uint8_t  qh[4];  // 4 trits/byte: 16 trits
    uint16_t d;
};
static_assert(sizeof(htp_arm_block_tq1_0) == 54, "tq1_0 block size mismatch");

struct htp_arm_block_tq2_0 {
    uint8_t  qs[64]; // 2 bits/trit: 2 halves x 4 stripes x 32 elems
    uint16_t d;
};
static_assert(sizeof(htp_arm_block_tq2_0) == 66, "tq2_0 block size mismatch");

struct htp_arm_block_q2_0 {
    uint16_t d;
    uint8_t  qs[16]; // 4 elements/byte, value = (q - 1) * d
};
static_assert(sizeof(htp_arm_block_q2_0) == 18, "q2_0 block size mismatch");

struct htp_arm_block_q2_asym {
    uint16_t d;
    uint16_t m;      // additive offset: w = d * q + m, q in {0, 1, 2, 3}
    uint8_t  qs[16]; // 4 elements/byte
};
static_assert(sizeof(htp_arm_block_q2_asym) == 20, "q2_asym block size mismatch");

enum htp_arm_kernel_isa {
    HTP_ARM_ISA_SCALAR  = 0,
    HTP_ARM_ISA_DOTPROD = 1,
    HTP_ARM_ISA_I8MM    = 2,
};

static inline htp_arm_kernel_isa htp_arm_best_isa() {
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_MATMUL_INT8)
    return HTP_ARM_ISA_I8MM;
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    return HTP_ARM_ISA_DOTPROD;
#else
    return HTP_ARM_ISA_SCALAR;
#endif
}

// ---- Exact scalar pack / unpack helpers (matches ggml-quants.c bit layout) ----

static inline void htp_arm_quantize_q8_0(const float * src, htp_arm_block_q8_0 * dst, size_t k) {
    const size_t nb = k / HTP_ARM_QK_Q8_0;
    for (size_t i = 0; i < nb; ++i) {
        float amax = 0.0f;
        for (size_t j = 0; j < HTP_ARM_QK_Q8_0; ++j) {
            const float a = std::fabs(src[i * HTP_ARM_QK_Q8_0 + j]);
            if (a > amax) {
                amax = a;
            }
        }
        const float d  = amax / 127.0f;
        const float id = d > 0.0f ? (1.0f / d) : 0.0f;
        dst[i].d = htp_arm_fp32_to_fp16(d);
        for (size_t j = 0; j < HTP_ARM_QK_Q8_0; ++j) {
            int32_t v = (int32_t) std::lround(src[i * HTP_ARM_QK_Q8_0 + j] * id);
            v = std::max(-127, std::min(127, v));
            dst[i].qs[j] = (int8_t) v;
        }
    }
}

static inline void htp_arm_quantize_q8_1(const float * src, htp_arm_block_q8_1 * dst, size_t k) {
    const size_t nb = k / HTP_ARM_QK_Q8_1;
    for (size_t i = 0; i < nb; ++i) {
        float amax = 0.0f;
        for (size_t j = 0; j < HTP_ARM_QK_Q8_1; ++j) {
            const float a = std::fabs(src[i * HTP_ARM_QK_Q8_1 + j]);
            if (a > amax) {
                amax = a;
            }
        }
        const float d  = amax / 127.0f;
        const float id = d > 0.0f ? (1.0f / d) : 0.0f;
        int32_t sumq = 0;
        for (size_t j = 0; j < HTP_ARM_QK_Q8_1; ++j) {
            int32_t v = (int32_t) std::lround(src[i * HTP_ARM_QK_Q8_1 + j] * id);
            v = std::max(-127, std::min(127, v));
            dst[i].qs[j] = (int8_t) v;
            sumq += v;
        }
        const uint16_t d16 = htp_arm_fp32_to_fp16(d);
        dst[i].d = d16;
        dst[i].s = htp_arm_fp32_to_fp16(htp_arm_fp16_to_fp32(d16) * (float) sumq);
    }
}

static inline void htp_arm_pack_ptq1_0_block(const int8_t trits[128], float scale, htp_arm_block_ptq1_0 * out) {
    out->d = htp_arm_fp32_to_fp16(scale);
    size_t idx = 0;
    const size_t stages[2] = { 16, 8 };
    size_t j = 0;
    for (size_t s = 0; s < 2; ++s) {
        const size_t c = stages[s];
        for (size_t m = 0; m < c; ++m) {
            uint16_t q = 0;
            for (size_t n = 0; n < 5; ++n) {
                const int t = (int) trits[idx + n * c + m] + 1;
                q = (uint16_t) (q * 3u + (uint16_t) std::max(0, std::min(2, t)));
            }
            out->qs[j + m] = (uint8_t) (((uint32_t) q * 256u + 242u) / 243u);
        }
        j   += c;
        idx += 5u * c;
    }
    for (size_t h = 0; h < 2; ++h) {
        uint16_t q = 0;
        for (size_t n = 0; n < 4; ++n) {
            const int t = (int) trits[idx + n * 2u + h] + 1;
            q = (uint16_t) (q * 3u + (uint16_t) std::max(0, std::min(2, t)));
        }
        q = (uint16_t) (q * 3u); // shift 4 trits into top 4 base-3 digits (3^5 = 243)
        out->qh[h] = (uint8_t) (((uint32_t) q * 256u + 242u) / 243u);
    }
}

static inline void htp_arm_pack_tq1_0_block(const int8_t trits[256], float scale, htp_arm_block_tq1_0 * out) {
    out->d = htp_arm_fp32_to_fp16(scale);
    size_t idx = 0;
    const size_t stages[2] = { 32, 16 };
    size_t j = 0;
    for (size_t s = 0; s < 2; ++s) {
        const size_t c = stages[s];
        for (size_t m = 0; m < c; ++m) {
            uint16_t q = 0;
            for (size_t n = 0; n < 5; ++n) {
                const int t = (int) trits[idx + n * c + m] + 1;
                q = (uint16_t) (q * 3u + (uint16_t) std::max(0, std::min(2, t)));
            }
            out->qs[j + m] = (uint8_t) (((uint32_t) q * 256u + 242u) / 243u);
        }
        j   += c;
        idx += 5u * c;
    }
    for (size_t h = 0; h < 4; ++h) {
        uint16_t q = 0;
        for (size_t n = 0; n < 4; ++n) {
            const int t = (int) trits[idx + n * 4u + h] + 1;
            q = (uint16_t) (q * 3u + (uint16_t) std::max(0, std::min(2, t)));
        }
        q = (uint16_t) (q * 3u);
        out->qh[h] = (uint8_t) (((uint32_t) q * 256u + 242u) / 243u);
    }
}

static inline void htp_arm_pack_tq2_0_block(const int8_t trits[256], float scale, htp_arm_block_tq2_0 * out) {
    out->d = htp_arm_fp32_to_fp16(scale);
    size_t idx = 0;
    for (size_t j = 0; j < 64; j += 32) {
        for (size_t m = 0; m < 32; ++m) {
            uint8_t packed = 0;
            for (size_t l = 0; l < 4; ++l) {
                const uint8_t q = (uint8_t) std::max(0, std::min(2, (int) trits[idx + l * 32u + m] + 1));
                packed |= (uint8_t) (q << (l * 2u));
            }
            out->qs[j + m] = packed;
        }
        idx += 128;
    }
}

static inline void htp_arm_pack_q2_0_block(const int8_t qvals[64], float scale, htp_arm_block_q2_0 * out) {
    out->d = htp_arm_fp32_to_fp16(scale);
    for (size_t b = 0; b < 16; ++b) {
        uint8_t packed = 0;
        for (size_t s = 0; s < 4; ++s) {
            const uint8_t q = (uint8_t) std::max(0, std::min(3, (int) qvals[b * 4u + s] + 1));
            packed |= (uint8_t) (q << (s * 2u));
        }
        out->qs[b] = packed;
    }
}

static inline void htp_arm_pack_q2_asym_block(const uint8_t qvals[64], float scale, float min_val, htp_arm_block_q2_asym * out) {
    out->d = htp_arm_fp32_to_fp16(scale);
    out->m = htp_arm_fp32_to_fp16(min_val);
    for (size_t b = 0; b < 16; ++b) {
        uint8_t packed = 0;
        for (size_t s = 0; s < 4; ++s) {
            packed |= (uint8_t) ((qvals[b * 4u + s] & 3u) << (s * 2u));
        }
        out->qs[b] = packed;
    }
}

static inline void htp_arm_decode_ptq1_0_scalar(const htp_arm_block_ptq1_0 & blk, int8_t out[128]) {
    static const uint8_t pow3[5] = { 1, 3, 9, 27, 81 };
    size_t pos = 0;
    const size_t stages[2] = { 16, 8 };
    size_t j = 0;
    for (size_t s = 0; s < 2; ++s) {
        const size_t c = stages[s];
        for (size_t n = 0; n < 5; ++n) {
            for (size_t m = 0; m < c; ++m) {
                const uint8_t q  = (uint8_t) (blk.qs[j + m] * pow3[n]);
                const int16_t xi = (int16_t) (((uint16_t) q * 3u) >> 8);
                out[pos++] = (int8_t) (xi - 1);
            }
        }
        j += c;
    }
    for (size_t n = 0; n < 4; ++n) {
        for (size_t h = 0; h < 2; ++h) {
            const uint8_t q  = (uint8_t) (blk.qh[h] * pow3[n]);
            const int16_t xi = (int16_t) (((uint16_t) q * 3u) >> 8);
            out[pos++] = (int8_t) (xi - 1);
        }
    }
}

static inline void htp_arm_decode_tq1_0_scalar(const htp_arm_block_tq1_0 & blk, int8_t out[256]) {
    static const uint8_t pow3[5] = { 1, 3, 9, 27, 81 };
    size_t pos = 0;
    const size_t stages[2] = { 32, 16 };
    size_t j = 0;
    for (size_t s = 0; s < 2; ++s) {
        const size_t c = stages[s];
        for (size_t n = 0; n < 5; ++n) {
            for (size_t m = 0; m < c; ++m) {
                const uint8_t q  = (uint8_t) (blk.qs[j + m] * pow3[n]);
                const int16_t xi = (int16_t) (((uint16_t) q * 3u) >> 8);
                out[pos++] = (int8_t) (xi - 1);
            }
        }
        j += c;
    }
    for (size_t n = 0; n < 4; ++n) {
        for (size_t h = 0; h < 4; ++h) {
            const uint8_t q  = (uint8_t) (blk.qh[h] * pow3[n]);
            const int16_t xi = (int16_t) (((uint16_t) q * 3u) >> 8);
            out[pos++] = (int8_t) (xi - 1);
        }
    }
}

static inline void htp_arm_decode_tq2_0_scalar(const htp_arm_block_tq2_0 & blk, int8_t out[256]) {
    size_t pos = 0;
    for (size_t j = 0; j < 64; j += 32) {
        for (size_t l = 0; l < 4; ++l) {
            for (size_t m = 0; m < 32; ++m) {
                const int8_t q = (int8_t) ((blk.qs[j + m] >> (l * 2u)) & 3u);
                out[pos++] = (int8_t) (q - 1);
            }
        }
    }
}

static inline void htp_arm_decode_q2_0_scalar(const htp_arm_block_q2_0 & blk, int8_t out[64]) {
    for (size_t j = 0; j < 64; ++j) {
        const uint8_t q = (uint8_t) ((blk.qs[j >> 2] >> ((j & 3u) << 1)) & 3u);
        out[j] = (int8_t) ((int) q - 1);
    }
}

static inline void htp_arm_decode_q2_asym_scalar(const htp_arm_block_q2_asym & blk, int8_t out[64]) {
    for (size_t j = 0; j < 64; ++j) {
        out[j] = (int8_t) ((blk.qs[j >> 2] >> ((j & 3u) << 1)) & 3u);
    }
}

// ---- Pre-packed 2-column SMMLA activation panel ----
// For each pair of activation columns (c0, c1) and each 32-element Q8 block b:
//   q_pairs holds 4 x 16B tiles: tile t in [0..3] = [c0[8t..8t+7], c1[8t..8t+7]] (2x8 for vmmlaq_s32).
//   d_pairs holds [d(c0, b), d(c1, b)] as FP32.
//   s_pairs holds [s(c0, b), s(c1, b)] as FP32 (for Q8_1 asymmetric offsets).

struct htp_arm_q8_panel {
    size_t n_cols    = 0;
    size_t n_pairs   = 0;
    size_t n_blocks  = 0; // K / 32
    std::vector<int8_t> q_pairs; // n_pairs * n_blocks * 64 bytes (4 x 16B per 32-elem block)
    std::vector<float>  d_pairs; // n_pairs * n_blocks * 2 floats
    std::vector<float>  s_pairs; // n_pairs * n_blocks * 2 floats (zero for Q8_0)

    void pack_q8_0(const htp_arm_block_q8_0 * acts, size_t cols, size_t k) {
        n_cols   = cols;
        n_blocks = k / HTP_ARM_QK_Q8_0;
        n_pairs  = (cols + 1u) / 2u;
        q_pairs.assign(n_pairs * n_blocks * 64u, 0);
        d_pairs.assign(n_pairs * n_blocks * 2u, 0.0f);
        s_pairs.clear();

        for (size_t p = 0; p < n_pairs; ++p) {
            const size_t c0 = p * 2u;
            const size_t c1 = c0 + 1u;
            const bool has_c1 = c1 < cols;
            for (size_t b = 0; b < n_blocks; ++b) {
                const htp_arm_block_q8_0 & b0 = acts[c0 * n_blocks + b];
                float * dp = &d_pairs[(p * n_blocks + b) * 2u];
                dp[0] = htp_arm_fp16_to_fp32(b0.d);
                dp[1] = has_c1 ? htp_arm_fp16_to_fp32(acts[c1 * n_blocks + b].d) : 0.0f;

                int8_t * qp = &q_pairs[(p * n_blocks + b) * 64u];
                for (size_t t = 0; t < 4; ++t) {
                    std::memcpy(qp + t * 16u + 0u, b0.qs + t * 8u, 8u);
                    if (has_c1) {
                        std::memcpy(qp + t * 16u + 8u, acts[c1 * n_blocks + b].qs + t * 8u, 8u);
                    }
                }
            }
        }
    }

    void pack_q8_1(const htp_arm_block_q8_1 * acts, size_t cols, size_t k) {
        n_cols   = cols;
        n_blocks = k / HTP_ARM_QK_Q8_1;
        n_pairs  = (cols + 1u) / 2u;
        q_pairs.assign(n_pairs * n_blocks * 64u, 0);
        d_pairs.assign(n_pairs * n_blocks * 2u, 0.0f);
        s_pairs.assign(n_pairs * n_blocks * 2u, 0.0f);

        for (size_t p = 0; p < n_pairs; ++p) {
            const size_t c0 = p * 2u;
            const size_t c1 = c0 + 1u;
            const bool has_c1 = c1 < cols;
            for (size_t b = 0; b < n_blocks; ++b) {
                const htp_arm_block_q8_1 & b0 = acts[c0 * n_blocks + b];
                float * dp = &d_pairs[(p * n_blocks + b) * 2u];
                float * sp = &s_pairs[(p * n_blocks + b) * 2u];
                dp[0] = htp_arm_fp16_to_fp32(b0.d);
                sp[0] = htp_arm_fp16_to_fp32(b0.s);
                if (has_c1) {
                    const htp_arm_block_q8_1 & b1 = acts[c1 * n_blocks + b];
                    dp[1] = htp_arm_fp16_to_fp32(b1.d);
                    sp[1] = htp_arm_fp16_to_fp32(b1.s);
                }

                int8_t * qp = &q_pairs[(p * n_blocks + b) * 64u];
                for (size_t t = 0; t < 4; ++t) {
                    std::memcpy(qp + t * 16u + 0u, b0.qs + t * 8u, 8u);
                    if (has_c1) {
                        std::memcpy(qp + t * 16u + 8u, acts[c1 * n_blocks + b].qs + t * 8u, 8u);
                    }
                }
            }
        }
    }
};

// ---- NEON decode & SMMLA / DOTPROD primitives ----

#if defined(__ARM_NEON)

static inline int8x16_t htp_arm_neon_trit_s8(uint8x16_t q, int8x16_t ones) {
    // ((uint16_t) q * 3) >> 8 equals vhaddq_u8(q, q >> 1) >> 6 for all 0..255
    const uint8x16_t t = vshrq_n_u8(vhaddq_u8(q, vshrq_n_u8(q, 1)), 6);
    return vsubq_s8(vreinterpretq_s8_u8(t), ones);
}

static inline void htp_arm_neon_decode_ptq1_0(const htp_arm_block_ptq1_0 & blk, int8x16_t out[8]) {
    const int8x16_t  ones  = vdupq_n_s8(1);
    const uint8x16_t c3    = vdupq_n_u8(3);
    const uint8x16_t c9    = vdupq_n_u8(9);
    const uint8x16_t c27   = vdupq_n_u8(27);
    const uint8x16_t c81   = vdupq_n_u8(81);
    const uint8x8_t  c3_8  = vdup_n_u8(3);
    const uint8x8_t  c9_8  = vdup_n_u8(9);
    const uint8x8_t  c27_8 = vdup_n_u8(27);
    const uint8x8_t  c81_8 = vdup_n_u8(81);
    static const uint8_t k_hmul[8] = { 1, 1, 3, 3, 9, 9, 27, 27 };
    const uint8x8_t  h_mul = vld1_u8(k_hmul);

    const uint8x16_t a0 = vld1q_u8(blk.qs + 0);
    const uint8x8_t  b0 = vld1_u8(blk.qs + 16);
    uint16_t h16 = 0;
    std::memcpy(&h16, blk.qh, sizeof(h16));
    const uint8x8_t h_raw = vmul_u8(vreinterpret_u8_u16(vdup_n_u16(h16)), h_mul);

    out[0] = htp_arm_neon_trit_s8(a0, ones);
    out[1] = htp_arm_neon_trit_s8(vmulq_u8(a0, c3), ones);
    out[2] = htp_arm_neon_trit_s8(vmulq_u8(a0, c9), ones);
    out[3] = htp_arm_neon_trit_s8(vmulq_u8(a0, c27), ones);
    out[4] = htp_arm_neon_trit_s8(vmulq_u8(a0, c81), ones);
    out[5] = htp_arm_neon_trit_s8(vcombine_u8(b0, vmul_u8(b0, c3_8)), ones);
    out[6] = htp_arm_neon_trit_s8(vcombine_u8(vmul_u8(b0, c9_8), vmul_u8(b0, c27_8)), ones);
    out[7] = htp_arm_neon_trit_s8(vcombine_u8(vmul_u8(b0, c81_8), h_raw), ones);
}

static inline void htp_arm_neon_decode_tq1_0(const htp_arm_block_tq1_0 & blk, int8x16_t out[16]) {
    const int8x16_t  ones = vdupq_n_s8(1);
    const uint8x16_t c3   = vdupq_n_u8(3);
    const uint8x16_t c9   = vdupq_n_u8(9);
    const uint8x16_t c27  = vdupq_n_u8(27);
    const uint8x16_t c81  = vdupq_n_u8(81);
    static const uint8_t k_hmul[16] = { 1, 1, 1, 1, 3, 3, 3, 3, 9, 9, 9, 9, 27, 27, 27, 27 };
    const uint8x16_t h_mul = vld1q_u8(k_hmul);

    const uint8x16_t a0 = vld1q_u8(blk.qs + 0);
    const uint8x16_t a1 = vld1q_u8(blk.qs + 16);
    const uint8x16_t b0 = vld1q_u8(blk.qs + 32);

    uint32_t h32 = 0;
    std::memcpy(&h32, blk.qh, sizeof(h32));
    const uint8x16_t h_raw = vmulq_u8(vreinterpretq_u8_u32(vdupq_n_u32(h32)), h_mul);

    // Stage 0 (32 bytes x 5): interleave a0, a1 pairs
    out[0] = htp_arm_neon_trit_s8(a0, ones);
    out[1] = htp_arm_neon_trit_s8(a1, ones);
    out[2] = htp_arm_neon_trit_s8(vmulq_u8(a0, c3), ones);
    out[3] = htp_arm_neon_trit_s8(vmulq_u8(a1, c3), ones);
    out[4] = htp_arm_neon_trit_s8(vmulq_u8(a0, c9), ones);
    out[5] = htp_arm_neon_trit_s8(vmulq_u8(a1, c9), ones);
    out[6] = htp_arm_neon_trit_s8(vmulq_u8(a0, c27), ones);
    out[7] = htp_arm_neon_trit_s8(vmulq_u8(a1, c27), ones);
    out[8] = htp_arm_neon_trit_s8(vmulq_u8(a0, c81), ones);
    out[9] = htp_arm_neon_trit_s8(vmulq_u8(a1, c81), ones);
    // Stage 1 (16 bytes x 5)
    out[10] = htp_arm_neon_trit_s8(b0, ones);
    out[11] = htp_arm_neon_trit_s8(vmulq_u8(b0, c3), ones);
    out[12] = htp_arm_neon_trit_s8(vmulq_u8(b0, c9), ones);
    out[13] = htp_arm_neon_trit_s8(vmulq_u8(b0, c27), ones);
    out[14] = htp_arm_neon_trit_s8(vmulq_u8(b0, c81), ones);
    // Tail qh (4 bytes x 4)
    out[15] = htp_arm_neon_trit_s8(h_raw, ones);
}

static inline void htp_arm_neon_decode_tq2_0(const htp_arm_block_tq2_0 & blk, int8x16_t out[16]) {
    const uint8x16_t mask2 = vdupq_n_u8(0x03);
    const int8x16_t  ones  = vdupq_n_s8(1);
    for (int h = 0; h < 2; ++h) {
        const uint8x16_t r0 = vld1q_u8(blk.qs + h * 32 + 0);
        const uint8x16_t r1 = vld1q_u8(blk.qs + h * 32 + 16);
        out[h * 8 + 0] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r0, mask2)), ones);
        out[h * 8 + 1] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r1, mask2)), ones);
        out[h * 8 + 2] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 2), mask2)), ones);
        out[h * 8 + 3] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 2), mask2)), ones);
        out[h * 8 + 4] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 4), mask2)), ones);
        out[h * 8 + 5] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 4), mask2)), ones);
        out[h * 8 + 6] = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r0, 6)), ones);
        out[h * 8 + 7] = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r1, 6)), ones);
    }
}

static inline void htp_arm_neon_decode_q2_raw(const uint8_t qs[16], int8x16_t out[4], bool sub_one) {
    static const uint8_t k_idx0[16] = {  0,  0,  0,  0,  1,  1,  1,  1,  2,  2,  2,  2,  3,  3,  3,  3 };
    static const uint8_t k_idx1[16] = {  4,  4,  4,  4,  5,  5,  5,  5,  6,  6,  6,  6,  7,  7,  7,  7 };
    static const uint8_t k_idx2[16] = {  8,  8,  8,  8,  9,  9,  9,  9, 10, 10, 10, 10, 11, 11, 11, 11 };
    static const uint8_t k_idx3[16] = { 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15 };
    static const int8_t  k_sh[16]   = { 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6 };

    const uint8x16_t raw   = vld1q_u8(qs);
    const int8x16_t  sh    = vld1q_s8(k_sh);
    const uint8x16_t mask2 = vdupq_n_u8(0x03);
    const int8x16_t  bias  = vdupq_n_s8(sub_one ? 1 : 0);

    out[0] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshlq_u8(vqtbl1q_u8(raw, vld1q_u8(k_idx0)), sh), mask2)), bias);
    out[1] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshlq_u8(vqtbl1q_u8(raw, vld1q_u8(k_idx1)), sh), mask2)), bias);
    out[2] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshlq_u8(vqtbl1q_u8(raw, vld1q_u8(k_idx2)), sh), mask2)), bias);
    out[3] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshlq_u8(vqtbl1q_u8(raw, vld1q_u8(k_idx3)), sh), mask2)), bias);
}

// 2x2 int32 block-32 dot using ARMv8.7 SMMLA (vmmlaq_s32) or DOTPROD fallback.
// w_r0[0..1], w_r1[0..1]: 32 decoded int8 weights for row 0 and row 1.
// qp: 4 x 16B pre-packed [col0[8t..8t+7], col1[8t..8t+7]] tiles from htp_arm_q8_panel.
static inline int32x4_t htp_arm_dot_2x2_blk32(
    int8x16_t w_r0_0, int8x16_t w_r0_1,
    int8x16_t w_r1_0, int8x16_t w_r1_1,
    const int8_t * qp
) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
    const int8x16_t wp0 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w_r0_0), vreinterpretq_s64_s8(w_r1_0)));
    const int8x16_t wp1 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w_r0_0), vreinterpretq_s64_s8(w_r1_0)));
    const int8x16_t wp2 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w_r0_1), vreinterpretq_s64_s8(w_r1_1)));
    const int8x16_t wp3 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w_r0_1), vreinterpretq_s64_s8(w_r1_1)));

    int32x4_t acc = vdupq_n_s32(0);
    acc = vmmlaq_s32(acc, wp0, vld1q_s8(qp +  0));
    acc = vmmlaq_s32(acc, wp1, vld1q_s8(qp + 16));
    acc = vmmlaq_s32(acc, wp2, vld1q_s8(qp + 32));
    acc = vmmlaq_s32(acc, wp3, vld1q_s8(qp + 48));
    return acc;
#elif defined(__ARM_FEATURE_DOTPROD)
    const int8x16_t a0 = vld1q_s8(qp +  0);
    const int8x16_t a1 = vld1q_s8(qp + 16);
    const int8x16_t a2 = vld1q_s8(qp + 32);
    const int8x16_t a3 = vld1q_s8(qp + 48);

    const int8x16_t c0_0 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a0), vreinterpretq_s64_s8(a1)));
    const int8x16_t c1_0 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a0), vreinterpretq_s64_s8(a1)));
    const int8x16_t c0_1 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a2), vreinterpretq_s64_s8(a3)));
    const int8x16_t c1_1 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a2), vreinterpretq_s64_s8(a3)));

    const int32x4_t p00 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w_r0_0, c0_0), w_r0_1, c0_1);
    const int32x4_t p01 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w_r0_0, c1_0), w_r0_1, c1_1);
    const int32x4_t p10 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w_r1_0, c0_0), w_r1_1, c0_1);
    const int32x4_t p11 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w_r1_0, c1_0), w_r1_1, c1_1);

    return vpaddq_s32(vpaddq_s32(p00, p01), vpaddq_s32(p10, p11));
#else
    int8_t r0[32], r1[32];
    vst1q_s8(r0, w_r0_0);
    vst1q_s8(r0 + 16, w_r0_1);
    vst1q_s8(r1, w_r1_0);
    vst1q_s8(r1 + 16, w_r1_1);
    int32_t acc[4] = { 0, 0, 0, 0 };
    for (int t = 0; t < 4; ++t) {
        for (int j = 0; j < 8; ++j) {
            const int8_t x0 = r0[t * 8 + j];
            const int8_t x1 = r1[t * 8 + j];
            const int8_t y0 = qp[t * 16 + j];
            const int8_t y1 = qp[t * 16 + 8 + j];
            acc[0] += (int32_t) x0 * (int32_t) y0;
            acc[1] += (int32_t) x0 * (int32_t) y1;
            acc[2] += (int32_t) x1 * (int32_t) y0;
            acc[3] += (int32_t) x1 * (int32_t) y1;
        }
    }
    return vld1q_s32(acc);
#endif
}

// Accumulate scaled 2x2 int32 block-32 dot into 2x2 float32x4_t tile [r0c0, r0c1, r1c0, r1c1].
static inline float32x4_t htp_arm_fma_2x2(
    float32x4_t acc, int32x4_t dot2x2, float dw0, float dw1, const float dp[2]
) {
    const float sc[4] = { dw0 * dp[0], dw0 * dp[1], dw1 * dp[0], dw1 * dp[1] };
    return vmlaq_f32(acc, vcvtq_f32_s32(dot2x2), vld1q_f32(sc));
}

// Generic 4x8 / 8x4 tile driver over decoded 16-byte weight chunks per block.
// Each block spans SUB_BLOCKS * 32 elements (SUB_BLOCKS = 2 for Q2_0/Q2_ASYM, 4 for PTQ1_0, 8 for TQ1_0/TQ2_0).
template <int MR, int NC_PAIRS, int SUB_BLOCKS, typename DecodeFn>
static inline void htp_arm_neon_gemm_tile(
    size_t n_wblocks,
    const htp_arm_q8_panel & panel,
    size_t col_pair_base,
    bool has_asym_offset,
    DecodeFn && decode_row,
    float * dst_tile, // MR x (NC_PAIRS * 2), row-major stride = NC_PAIRS * 2
    size_t dst_stride
) {
    static_assert(MR == 2 || MR == 4 || MR == 8, "MR must be 2, 4, or 8");
    static_assert(NC_PAIRS == 1 || NC_PAIRS == 2 || NC_PAIRS == 4, "NC_PAIRS must be 1, 2, or 4");

    constexpr int ROW_PAIRS = MR / 2;
    float32x4_t acc[ROW_PAIRS][NC_PAIRS];
    for (int rp = 0; rp < ROW_PAIRS; ++rp) {
        for (int cp = 0; cp < NC_PAIRS; ++cp) {
            acc[rp][cp] = vdupq_n_f32(0.0f);
        }
    }

    int8x16_t w_buf[2][SUB_BLOCKS * 2];
    const size_t n_q8_blocks = panel.n_blocks;

    for (size_t wb = 0; wb < n_wblocks; ++wb) {
        for (int rp = 0; rp < ROW_PAIRS; ++rp) {
            float dw0 = 0.0f, mw0 = 0.0f;
            float dw1 = 0.0f, mw1 = 0.0f;
            decode_row(rp * 2 + 0, wb, w_buf[0], &dw0, &mw0);
            decode_row(rp * 2 + 1, wb, w_buf[1], &dw1, &mw1);

            for (int sb = 0; sb < SUB_BLOCKS; ++sb) {
                const size_t q8_b = wb * (size_t) SUB_BLOCKS + (size_t) sb;
                const int8x16_t r0_0 = w_buf[0][sb * 2 + 0];
                const int8x16_t r0_1 = w_buf[0][sb * 2 + 1];
                const int8x16_t r1_0 = w_buf[1][sb * 2 + 0];
                const int8x16_t r1_1 = w_buf[1][sb * 2 + 1];

                for (int cp = 0; cp < NC_PAIRS; ++cp) {
                    const size_t p_idx = col_pair_base + (size_t) cp;
                    const int8_t * qp = &panel.q_pairs[(p_idx * n_q8_blocks + q8_b) * 64u];
                    const float *  dp = &panel.d_pairs[(p_idx * n_q8_blocks + q8_b) * 2u];

                    const int32x4_t dot2x2 = htp_arm_dot_2x2_blk32(r0_0, r0_1, r1_0, r1_1, qp);
                    acc[rp][cp] = htp_arm_fma_2x2(acc[rp][cp], dot2x2, dw0, dw1, dp);

                    if (has_asym_offset) {
                        const float * sp = &panel.s_pairs[(p_idx * n_q8_blocks + q8_b) * 2u];
                        const float off[4] = { mw0 * sp[0], mw0 * sp[1], mw1 * sp[0], mw1 * sp[1] };
                        acc[rp][cp] = vaddq_f32(acc[rp][cp], vld1q_f32(off));
                    }
                }
            }
        }
    }

    for (int rp = 0; rp < ROW_PAIRS; ++rp) {
        for (int cp = 0; cp < NC_PAIRS; ++cp) {
            float tmp[4];
            vst1q_f32(tmp, acc[rp][cp]);
            dst_tile[(size_t) (rp * 2 + 0) * dst_stride + (size_t) (cp * 2 + 0)] = tmp[0];
            dst_tile[(size_t) (rp * 2 + 0) * dst_stride + (size_t) (cp * 2 + 1)] = tmp[1];
            dst_tile[(size_t) (rp * 2 + 1) * dst_stride + (size_t) (cp * 2 + 0)] = tmp[2];
            dst_tile[(size_t) (rp * 2 + 1) * dst_stride + (size_t) (cp * 2 + 1)] = tmp[3];
        }
    }
}

#endif // __ARM_NEON

// ---- Scalar reference GEMM (always available for exact bit-level verification) ----

static inline void htp_arm_matmul_ptq1_0_scalar(
    const htp_arm_block_ptq1_0 * W,
    const htp_arm_block_q8_0 *   X,
    float *                      Y,
    size_t M, size_t N, size_t K
) {
    const size_t n_wb = K / HTP_ARM_QK_PTQ1_0;
    const size_t n_xb = K / HTP_ARM_QK_Q8_0;
    int8_t trits[128];
    for (size_t r = 0; r < M; ++r) {
        for (size_t c = 0; c < N; ++c) {
            float sum = 0.0f;
            for (size_t wb = 0; wb < n_wb; ++wb) {
                const htp_arm_block_ptq1_0 & b = W[r * n_wb + wb];
                htp_arm_decode_ptq1_0_scalar(b, trits);
                const float dw = htp_arm_fp16_to_fp32(b.d);
                for (size_t sb = 0; sb < 4; ++sb) {
                    const htp_arm_block_q8_0 & xb = X[c * n_xb + wb * 4u + sb];
                    int32_t dot = 0;
                    for (size_t j = 0; j < 32; ++j) {
                        dot += (int32_t) trits[sb * 32u + j] * (int32_t) xb.qs[j];
                    }
                    sum += (float) dot * (dw * htp_arm_fp16_to_fp32(xb.d));
                }
            }
            Y[r * N + c] = sum;
        }
    }
}

static inline void htp_arm_matmul_tq1_0_scalar(
    const htp_arm_block_tq1_0 * W,
    const htp_arm_block_q8_0 *  X,
    float *                     Y,
    size_t M, size_t N, size_t K
) {
    const size_t n_wb = K / HTP_ARM_QK_K;
    const size_t n_xb = K / HTP_ARM_QK_Q8_0;
    int8_t trits[256];
    for (size_t r = 0; r < M; ++r) {
        for (size_t c = 0; c < N; ++c) {
            float sum = 0.0f;
            for (size_t wb = 0; wb < n_wb; ++wb) {
                const htp_arm_block_tq1_0 & b = W[r * n_wb + wb];
                htp_arm_decode_tq1_0_scalar(b, trits);
                const float dw = htp_arm_fp16_to_fp32(b.d);
                for (size_t sb = 0; sb < 8; ++sb) {
                    const htp_arm_block_q8_0 & xb = X[c * n_xb + wb * 8u + sb];
                    int32_t dot = 0;
                    for (size_t j = 0; j < 32; ++j) {
                        dot += (int32_t) trits[sb * 32u + j] * (int32_t) xb.qs[j];
                    }
                    sum += (float) dot * (dw * htp_arm_fp16_to_fp32(xb.d));
                }
            }
            Y[r * N + c] = sum;
        }
    }
}

static inline void htp_arm_matmul_tq2_0_scalar(
    const htp_arm_block_tq2_0 * W,
    const htp_arm_block_q8_0 *  X,
    float *                     Y,
    size_t M, size_t N, size_t K
) {
    const size_t n_wb = K / HTP_ARM_QK_K;
    const size_t n_xb = K / HTP_ARM_QK_Q8_0;
    int8_t trits[256];
    for (size_t r = 0; r < M; ++r) {
        for (size_t c = 0; c < N; ++c) {
            float sum = 0.0f;
            for (size_t wb = 0; wb < n_wb; ++wb) {
                const htp_arm_block_tq2_0 & b = W[r * n_wb + wb];
                htp_arm_decode_tq2_0_scalar(b, trits);
                const float dw = htp_arm_fp16_to_fp32(b.d);
                for (size_t sb = 0; sb < 8; ++sb) {
                    const htp_arm_block_q8_0 & xb = X[c * n_xb + wb * 8u + sb];
                    int32_t dot = 0;
                    for (size_t j = 0; j < 32; ++j) {
                        dot += (int32_t) trits[sb * 32u + j] * (int32_t) xb.qs[j];
                    }
                    sum += (float) dot * (dw * htp_arm_fp16_to_fp32(xb.d));
                }
            }
            Y[r * N + c] = sum;
        }
    }
}

static inline void htp_arm_matmul_q2_0_scalar(
    const htp_arm_block_q2_0 * W,
    const htp_arm_block_q8_0 * X,
    float *                    Y,
    size_t M, size_t N, size_t K
) {
    const size_t n_wb = K / HTP_ARM_QK_Q2_0;
    const size_t n_xb = K / HTP_ARM_QK_Q8_0;
    int8_t qv[64];
    for (size_t r = 0; r < M; ++r) {
        for (size_t c = 0; c < N; ++c) {
            float sum = 0.0f;
            for (size_t wb = 0; wb < n_wb; ++wb) {
                const htp_arm_block_q2_0 & b = W[r * n_wb + wb];
                htp_arm_decode_q2_0_scalar(b, qv);
                const float dw = htp_arm_fp16_to_fp32(b.d);
                for (size_t sb = 0; sb < 2; ++sb) {
                    const htp_arm_block_q8_0 & xb = X[c * n_xb + wb * 2u + sb];
                    int32_t dot = 0;
                    for (size_t j = 0; j < 32; ++j) {
                        dot += (int32_t) qv[sb * 32u + j] * (int32_t) xb.qs[j];
                    }
                    sum += (float) dot * (dw * htp_arm_fp16_to_fp32(xb.d));
                }
            }
            Y[r * N + c] = sum;
        }
    }
}

static inline void htp_arm_matmul_q2_asym_scalar(
    const htp_arm_block_q2_asym * W,
    const htp_arm_block_q8_1 *    X,
    float *                       Y,
    size_t M, size_t N, size_t K
) {
    const size_t n_wb = K / HTP_ARM_QK_Q2_0;
    const size_t n_xb = K / HTP_ARM_QK_Q8_1;
    int8_t qv[64];
    for (size_t r = 0; r < M; ++r) {
        for (size_t c = 0; c < N; ++c) {
            float sum = 0.0f;
            for (size_t wb = 0; wb < n_wb; ++wb) {
                const htp_arm_block_q2_asym & b = W[r * n_wb + wb];
                htp_arm_decode_q2_asym_scalar(b, qv);
                const float dw = htp_arm_fp16_to_fp32(b.d);
                const float mw = htp_arm_fp16_to_fp32(b.m);
                for (size_t sb = 0; sb < 2; ++sb) {
                    const htp_arm_block_q8_1 & xb = X[c * n_xb + wb * 2u + sb];
                    int32_t dot = 0;
                    for (size_t j = 0; j < 32; ++j) {
                        dot += (int32_t) qv[sb * 32u + j] * (int32_t) xb.qs[j];
                    }
                    sum += (float) dot * (dw * htp_arm_fp16_to_fp32(xb.d)) + mw * htp_arm_fp16_to_fp32(xb.s);
                }
            }
            Y[r * N + c] = sum;
        }
    }
}

// ---- Tiled ARMv8.7 i8mm / DOTPROD GEMM entry points (4x8 + 8x4 + 2x2 tails) ----

#if defined(__ARM_NEON)
template <int SUB_BLOCKS, typename DecodeAtRowFn>
static inline void htp_arm_dispatch_tiled_gemm(
    size_t M, size_t N, size_t n_wblocks,
    const htp_arm_q8_panel & panel,
    bool has_asym_offset,
    DecodeAtRowFn && decode_at_row,
    float * Y
) {
    float tile_buf[8 * 8];
    auto store_tile = [&](size_t r0, size_t mr, size_t c0, size_t nc_valid, size_t nc_stride) {
        const size_t r_lim = std::min(mr, M - r0);
        const size_t c_lim = std::min(nc_valid, N - c0);
        for (size_t r = 0; r < r_lim; ++r) {
            std::memcpy(Y + (r0 + r) * N + c0, tile_buf + r * nc_stride, c_lim * sizeof(float));
        }
    };

    // Choose 4x8 for N >= 8 (8x weight decode reuse), 8x4 for N >= 4 (4x reuse + 8x act reuse).
    size_t r = 0;
    while (r < M) {
        const size_t rem_r = M - r;
        const bool use_8x4 = (rem_r >= 8u && panel.n_pairs < 4u);
        const size_t mr = use_8x4 ? 8u : (rem_r >= 4u ? 4u : 2u);

        auto decode_local = [&](int local_r, size_t wb, int8x16_t * out, float * dw, float * mw) {
            const size_t rr = std::min(r + (size_t) local_r, M - 1u);
            decode_at_row(rr, wb, out, dw, mw);
        };

        size_t cp = 0;
        while (cp < panel.n_pairs) {
            const size_t rem_p = panel.n_pairs - cp;
            if (mr == 8u) {
                if (rem_p >= 2u) {
                    htp_arm_neon_gemm_tile<8, 2, SUB_BLOCKS>(n_wblocks, panel, cp, has_asym_offset, decode_local, tile_buf, 4u);
                    store_tile(r, 8u, cp * 2u, 4u, 4u);
                    cp += 2u;
                } else {
                    htp_arm_neon_gemm_tile<8, 1, SUB_BLOCKS>(n_wblocks, panel, cp, has_asym_offset, decode_local, tile_buf, 2u);
                    store_tile(r, 8u, cp * 2u, 2u, 2u);
                    cp += 1u;
                }
            } else if (mr == 4u) {
                if (rem_p >= 4u) {
                    htp_arm_neon_gemm_tile<4, 4, SUB_BLOCKS>(n_wblocks, panel, cp, has_asym_offset, decode_local, tile_buf, 8u);
                    store_tile(r, 4u, cp * 2u, 8u, 8u);
                    cp += 4u;
                } else if (rem_p >= 2u) {
                    htp_arm_neon_gemm_tile<4, 2, SUB_BLOCKS>(n_wblocks, panel, cp, has_asym_offset, decode_local, tile_buf, 4u);
                    store_tile(r, 4u, cp * 2u, 4u, 4u);
                    cp += 2u;
                } else {
                    htp_arm_neon_gemm_tile<4, 1, SUB_BLOCKS>(n_wblocks, panel, cp, has_asym_offset, decode_local, tile_buf, 2u);
                    store_tile(r, 4u, cp * 2u, 2u, 2u);
                    cp += 1u;
                }
            } else {
                if (rem_p >= 4u) {
                    htp_arm_neon_gemm_tile<2, 4, SUB_BLOCKS>(n_wblocks, panel, cp, has_asym_offset, decode_local, tile_buf, 8u);
                    store_tile(r, 2u, cp * 2u, 8u, 8u);
                    cp += 4u;
                } else if (rem_p >= 2u) {
                    htp_arm_neon_gemm_tile<2, 2, SUB_BLOCKS>(n_wblocks, panel, cp, has_asym_offset, decode_local, tile_buf, 4u);
                    store_tile(r, 2u, cp * 2u, 4u, 4u);
                    cp += 2u;
                } else {
                    htp_arm_neon_gemm_tile<2, 1, SUB_BLOCKS>(n_wblocks, panel, cp, has_asym_offset, decode_local, tile_buf, 2u);
                    store_tile(r, 2u, cp * 2u, 2u, 2u);
                    cp += 1u;
                }
            }
        }
        r += mr;
    }
}
#endif

static inline void htp_arm_i8mm_matmul_ptq1_0(
    const htp_arm_block_ptq1_0 * W,
    const htp_arm_q8_panel &     panel,
    float *                      Y,
    size_t M, size_t K
) {
    if (!W || !Y || M == 0 || panel.n_cols == 0 || K < HTP_ARM_QK_PTQ1_0) return;
#if defined(__ARM_NEON)
    const size_t n_wb = K / HTP_ARM_QK_PTQ1_0;
    htp_arm_dispatch_tiled_gemm<4>(
        M, panel.n_cols, n_wb, panel, false,
        [&](size_t r, size_t wb, int8x16_t * out, float * dw, float * mw) {
            const htp_arm_block_ptq1_0 & blk = W[r * n_wb + wb];
            htp_arm_neon_decode_ptq1_0(blk, out);
            *dw = htp_arm_fp16_to_fp32_safe(blk.d);
            *mw = 0.0f;
        },
        Y
    );
#else
    (void) W; (void) panel; (void) Y; (void) M; (void) K;
#endif
}

static inline void htp_arm_i8mm_matmul_tq1_0(
    const htp_arm_block_tq1_0 * W,
    const htp_arm_q8_panel &    panel,
    float *                     Y,
    size_t M, size_t K
) {
    if (!W || !Y || M == 0 || panel.n_cols == 0 || K < HTP_ARM_QK_K) return;
#if defined(__ARM_NEON)
    const size_t n_wb = K / HTP_ARM_QK_K;
    htp_arm_dispatch_tiled_gemm<8>(
        M, panel.n_cols, n_wb, panel, false,
        [&](size_t r, size_t wb, int8x16_t * out, float * dw, float * mw) {
            const htp_arm_block_tq1_0 & blk = W[r * n_wb + wb];
            htp_arm_neon_decode_tq1_0(blk, out);
            *dw = htp_arm_fp16_to_fp32_safe(blk.d);
            *mw = 0.0f;
        },
        Y
    );
#else
    (void) W; (void) panel; (void) Y; (void) M; (void) K;
#endif
}

static inline void htp_arm_i8mm_matmul_tq2_0(
    const htp_arm_block_tq2_0 * W,
    const htp_arm_q8_panel &    panel,
    float *                     Y,
    size_t M, size_t K
) {
    if (!W || !Y || M == 0 || panel.n_cols == 0 || K < HTP_ARM_QK_K) return;
#if defined(__ARM_NEON)
    const size_t n_wb = K / HTP_ARM_QK_K;
    htp_arm_dispatch_tiled_gemm<8>(
        M, panel.n_cols, n_wb, panel, false,
        [&](size_t r, size_t wb, int8x16_t * out, float * dw, float * mw) {
            const htp_arm_block_tq2_0 & blk = W[r * n_wb + wb];
            htp_arm_neon_decode_tq2_0(blk, out);
            *dw = htp_arm_fp16_to_fp32_safe(blk.d);
            *mw = 0.0f;
        },
        Y
    );
#else
    (void) W; (void) panel; (void) Y; (void) M; (void) K;
#endif
}

static inline void htp_arm_i8mm_matmul_q2_0(
    const htp_arm_block_q2_0 * W,
    const htp_arm_q8_panel &   panel,
    float *                    Y,
    size_t M, size_t K
) {
    if (!W || !Y || M == 0 || panel.n_cols == 0 || K < HTP_ARM_QK_Q2_0) return;
#if defined(__ARM_NEON)
    const size_t n_wb = K / HTP_ARM_QK_Q2_0;
    htp_arm_dispatch_tiled_gemm<2>(
        M, panel.n_cols, n_wb, panel, false,
        [&](size_t r, size_t wb, int8x16_t * out, float * dw, float * mw) {
            const htp_arm_block_q2_0 & blk = W[r * n_wb + wb];
            htp_arm_neon_decode_q2_raw(blk.qs, out, true);
            *dw = htp_arm_fp16_to_fp32_safe(blk.d);
            *mw = 0.0f;
        },
        Y
    );
#else
    (void) W; (void) panel; (void) Y; (void) M; (void) K;
#endif
}

static inline void htp_arm_i8mm_matmul_q2_asym(
    const htp_arm_block_q2_asym * W,
    const htp_arm_q8_panel &      panel,
    float *                       Y,
    size_t M, size_t K
) {
    if (!W || !Y || M == 0 || panel.n_cols == 0 || K < HTP_ARM_QK_Q2_0) return;
#if defined(__ARM_NEON)
    const size_t n_wb = K / HTP_ARM_QK_Q2_0;
    htp_arm_dispatch_tiled_gemm<2>(
        M, panel.n_cols, n_wb, panel, true,
        [&](size_t r, size_t wb, int8x16_t * out, float * dw, float * mw) {
            const htp_arm_block_q2_asym & blk = W[r * n_wb + wb];
            htp_arm_neon_decode_q2_raw(blk.qs, out, false);
            *dw = htp_arm_fp16_to_fp32_safe(blk.d);
            *mw = htp_arm_fp16_to_fp32_safe(blk.m);
        },
        Y
    );
#else
    (void) W; (void) panel; (void) Y; (void) M; (void) K;
#endif
}

// ---- SM8975 / SM8845 Hybrid ARMv8.7 i8mm vs Hexagon HTP Roofline Arbiter ----

enum htp_arm_hybrid_target {
    HTP_HYBRID_ARM_DOTPROD = 0, // ARM CPU single-token or small-M fallback
    HTP_HYBRID_ARM_I8MM    = 1, // ARMv8.7 SMMLA 4x8/8x4 (cold MoE experts, small-M, or >3.6 GiB CDSP overflow)
    HTP_HYBRID_HTP_HVX     = 2, // Hexagon HVX packed 1D GEMV (decode N=1..4 resident in CDSP vmem)
    HTP_HYBRID_HTP_HMX     = 3, // Hexagon HMX W8A8 2D GEMM (prefill/batch N>=8 resident in CDSP vmem)
};

struct htp_arm_soc_profile {
    uint32_t soc_id;            // 8975 or 8845
    double   arm_ddr_gbps;      // effective ARM multi-core LPDDR5X bandwidth
    double   arm_i8mm_gops;     // effective ARMv8.7 SMMLA int8 throughput (with base-3/2-bit unpack)
    double   htp_ddr_gbps;      // effective Hexagon CDSP DDR bandwidth
    double   htp_hvx_gops;      // effective HVX int8 throughput
    double   htp_hmx_gops;      // effective HMX W8A8 throughput
    double   fastrpc_rtt_us;    // per-op dispatch + barrier overhead when splitting off HTP
    uint64_t cdsp_vmem_cap_b;   // safe on-SoC CDSP 32-bit vmem ceiling (3.60 GiB)
};

static inline htp_arm_soc_profile htp_arm_profile_sm8975() {
    // SM8975: Oryon-3 ARMv8.7 i8mm + Hexagon v85 (8 HVX, 8 MB VTCM, HMX W8A8)
    return { 8975u, 68.0, 420.0, 82.0, 960.0, 22000.0, 18.0, 3865470566ull };
}

static inline htp_arm_soc_profile htp_arm_profile_sm8845() {
    // SM8845: Oryon-2 ARMv8.7 i8mm + Hexagon v81 (6 HVX, 8 MB VTCM, HMX W8A8)
    return { 8845u, 52.0, 290.0, 62.0, 520.0, 11000.0, 22.0, 3865470566ull };
}

struct htp_arm_dispatch_decision {
    htp_arm_hybrid_target target;
    double                est_arm_us;
    double                est_htp_us;
    bool                  forced_by_vmem_cap;
};

static inline htp_arm_dispatch_decision htp_arm_select_hybrid_target(
    const htp_arm_soc_profile & soc,
    size_t M, size_t N, size_t K,
    double bpw,
    uint64_t active_cdsp_vmem_bytes,
    bool weight_resident_on_htp,
    bool has_ext_npu
) {
    const double weight_bytes = (double) M * (double) K * (bpw / 8.0);
    const double ops          = 2.0 * (double) M * (double) N * (double) K;

    const double arm_mem_us  = (weight_bytes / (soc.arm_ddr_gbps * 1e9)) * 1e6;
    const double arm_cmp_us  = (ops / (soc.arm_i8mm_gops * 1e9)) * 1e6;
    const double est_arm_us  = std::max(arm_mem_us, arm_cmp_us) + 1.5;

    const bool use_hmx = (N >= 8u);
    const double htp_mem_us = (weight_bytes / (soc.htp_ddr_gbps * 1e9)) * 1e6;
    const double htp_cmp_us = (ops / ((use_hmx ? soc.htp_hmx_gops : soc.htp_hvx_gops) * 1e9)) * 1e6;
    const double est_htp_us = std::max(htp_mem_us, htp_cmp_us) + soc.fastrpc_rtt_us;

    // On-SoC CDSP 32-bit vmem guardrail (3.60 GiB) when no external 64-bit eNPU is attached.
    if (!has_ext_npu && !weight_resident_on_htp &&
        active_cdsp_vmem_bytes + (uint64_t) weight_bytes > soc.cdsp_vmem_cap_b) {
        return { N >= 2u ? HTP_HYBRID_ARM_I8MM : HTP_HYBRID_ARM_DOTPROD, est_arm_us, est_htp_us, true };
    }

    if (est_arm_us < est_htp_us) {
        return { N >= 2u ? HTP_HYBRID_ARM_I8MM : HTP_HYBRID_ARM_DOTPROD, est_arm_us, est_htp_us, false };
    }
    return { use_hmx ? HTP_HYBRID_HTP_HMX : HTP_HYBRID_HTP_HVX, est_arm_us, est_htp_us, false };
}

// Energy-pareto (mJ/op) hybrid ARMv8.7 vs Hexagon HTP arbiter anchored to Orion 3.3 W / 2.2 W / 0.8 W power envelopes.
struct htp_arm_power_profile {
    double arm_active_w;     // active Oryon-3/2 multi-core + DDR power during ARM GEMM
    double htp_hvx_active_w; // active Hexagon HVX + DDR power during memory-bound decode
    double htp_hmx_active_w; // active Hexagon HMX + DDR power during compute-bound prefill
    double fastrpc_wake_mj;  // host-to-CDSP wake + queue handoff energy per isolated op
    double power_budget_w;   // sustained compute rail budget (e.g. 3.3 W screen-off, 2.2 W quiet, 0.8 W busy)
};

static inline htp_arm_power_profile htp_arm_power_sm8975_orion(double power_budget_w) {
    // Anchored to SM8975 real-silicon measurements (ARM big-core burst ~6.2 W vs HVX capped ~2.1 W vs HMX ~3.8 W)
    return { 6.2, 2.1, 3.8, 0.045, power_budget_w };
}

static inline htp_arm_power_profile htp_arm_power_sm8845(double power_budget_w) {
    return { 5.4, 2.2, 3.6, 0.055, power_budget_w };
}

struct htp_arm_mj_dispatch_decision {
    bool                  valid;
    htp_arm_hybrid_target target;
    double                est_arm_us;
    double                est_htp_us;
    double                est_arm_mj;
    double                est_htp_mj;
    double                est_arm_power_w;
    double                est_htp_power_w;
    bool                  forced_by_vmem_cap;
    bool                  forced_by_power_budget;
};

static inline htp_arm_mj_dispatch_decision htp_arm_select_hybrid_target_mj(
    const htp_arm_soc_profile &   soc,
    const htp_arm_power_profile & pwr,
    size_t M, size_t N, size_t K,
    double bpw,
    uint64_t active_cdsp_vmem_bytes,
    bool weight_resident_on_htp,
    bool has_ext_npu
) {
    htp_arm_mj_dispatch_decision d{};
    if (M == 0 || N == 0 || K == 0 ||
        !std::isfinite(bpw) || bpw <= 0.0 ||
        !std::isfinite(soc.arm_ddr_gbps) || soc.arm_ddr_gbps <= 0.0 ||
        !std::isfinite(soc.arm_i8mm_gops) || soc.arm_i8mm_gops <= 0.0 ||
        !std::isfinite(soc.htp_ddr_gbps) || soc.htp_ddr_gbps <= 0.0 ||
        !std::isfinite(soc.htp_hvx_gops) || soc.htp_hvx_gops <= 0.0 ||
        !std::isfinite(soc.htp_hmx_gops) || soc.htp_hmx_gops <= 0.0 ||
        !std::isfinite(pwr.arm_active_w) || pwr.arm_active_w <= 0.0 ||
        !std::isfinite(pwr.htp_hvx_active_w) || pwr.htp_hvx_active_w <= 0.0 ||
        !std::isfinite(pwr.htp_hmx_active_w) || pwr.htp_hmx_active_w <= 0.0 ||
        !std::isfinite(pwr.fastrpc_wake_mj) || pwr.fastrpc_wake_mj < 0.0 ||
        !std::isfinite(pwr.power_budget_w) || pwr.power_budget_w <= 0.0) {
        d.valid = false;
        return d;
    }

    const double weight_bytes = (double) M * (double) K * (bpw / 8.0);
    const double ops          = 2.0 * (double) M * (double) N * (double) K;

    const double arm_mem_us  = (weight_bytes / (soc.arm_ddr_gbps * 1e9)) * 1e6;
    const double arm_cmp_us  = (ops / (soc.arm_i8mm_gops * 1e9)) * 1e6;
    const double est_arm_us  = std::max(arm_mem_us, arm_cmp_us) + 1.5;

    // Under tight Orion thermal budgets (< 1.5 W), prefer HVX over HMX for small/medium batches to avoid NSP rail spike
    const bool use_hmx = (N >= 8u) && !(pwr.power_budget_w < 1.5 && N < 32u);
    const double htp_mem_us = (weight_bytes / (soc.htp_ddr_gbps * 1e9)) * 1e6;
    const double htp_cmp_us = (ops / ((use_hmx ? soc.htp_hmx_gops : soc.htp_hvx_gops) * 1e9)) * 1e6;
    const double est_htp_us = std::max(htp_mem_us, htp_cmp_us) + soc.fastrpc_rtt_us;

    const double htp_w      = use_hmx ? pwr.htp_hmx_active_w : pwr.htp_hvx_active_w;
    const double est_arm_mj = pwr.arm_active_w * est_arm_us * 1e-3;
    const double est_htp_mj = htp_w * est_htp_us * 1e-3 + pwr.fastrpc_wake_mj;

    d.valid           = true;
    d.est_arm_us      = est_arm_us;
    d.est_htp_us      = est_htp_us;
    d.est_arm_mj      = est_arm_mj;
    d.est_htp_mj      = est_htp_mj;
    d.est_arm_power_w = pwr.arm_active_w;
    d.est_htp_power_w = htp_w;

    const htp_arm_hybrid_target arm_tgt = (N >= 2u) ? HTP_HYBRID_ARM_I8MM : HTP_HYBRID_ARM_DOTPROD;
    const htp_arm_hybrid_target htp_tgt = use_hmx ? HTP_HYBRID_HTP_HMX : HTP_HYBRID_HTP_HVX;

    if (!has_ext_npu && !weight_resident_on_htp &&
        active_cdsp_vmem_bytes + (uint64_t) weight_bytes > soc.cdsp_vmem_cap_b) {
        d.target             = arm_tgt;
        d.forced_by_vmem_cap = true;
        return d;
    }

    // If ARM active power exceeds budget while HTP stays closer/within budget, enforce HTP unless tiny wake dominates
    const bool arm_over_budget = (pwr.arm_active_w > pwr.power_budget_w);
    const bool htp_lower_power = (htp_w < pwr.arm_active_w);
    if (arm_over_budget && htp_lower_power && est_htp_mj <= est_arm_mj * 1.15) {
        d.target                 = htp_tgt;
        d.forced_by_power_budget = (est_arm_us < est_htp_us);
        return d;
    }

    d.target = (est_arm_mj < est_htp_mj) ? arm_tgt : htp_tgt;
    return d;
}
