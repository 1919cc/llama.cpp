#pragma once

// TENET 1.6-bit (5-trits/byte) & RegLUT/T-MAC 3-trit (27-state, 1.667 bpw)
// multiply-free register-blocked ternary quantization & batched GEMV/GEMM.
//
// Targets:
//   - ARMv8.7 NEON: vqtbl2q_u8 / vqtbl2q_s8 (single-instruction 32-entry LUT)
//   - Hexagon HVX:  Q6_V_vlut32_VbVbR (identical 27 <= 32 entry table layout)
//
// Block size QK_REGLUT = 128 matches QK_PTQ1_0 (Inkling-2-Mini / MiniCPM5).
// 43 3-trit groups cover 128 weights (group 42 has trit2 = 0); 43 * 381 = 16383
// fits safely in signed int16_t without overflow across a full 128-weight block.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define HTP_REGLUT_ARM64_NEON 1
#else
#define HTP_REGLUT_ARM64_NEON 0
#endif

namespace htp_ternary_reglut {

static constexpr uint32_t QK_REGLUT       = 128;
static constexpr uint32_t REGLUT_GROUPS   = 43;   // ceil(128 / 3)
static constexpr uint32_t REGLUT_PAD_GRP  = 48;   // multiple of 8 groups (6 x 8-group chunks)
static constexpr uint32_t REGLUT_M_TILE   = 16;   // 16 output rows per SIMD tile
static constexpr uint32_t REGLUT_N_MAX    = 4;    // register-blocked batch columns (n = 1..4)
static constexpr uint32_t TENET_BLK_BYTES = 26;   // ceil(128 / 5) bytes for 5-trit/byte TENET

static inline uint16_t fp32_to_fp16_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t) ((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t) (sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) {
        return (uint16_t) (sign | 0x7BFFu);
    }
    return (uint16_t) (sign | ((uint32_t) exp << 10) | ((mant + 0x1000u) >> 13));
}

static inline float fp16_bits_to_fp32(uint16_t h) {
    uint32_t sign = ((uint32_t) (h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out  = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03FFu;
            out = sign | ((uint32_t) (e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

// --- 1. TENET 5-trits/byte compact block (26 B data + 2 B fp16 scale = 28 B / 128 = 1.750 bpw) ---
struct tenet_block_128 {
    uint16_t d_f16;
    uint8_t  qs[TENET_BLK_BYTES]; // 5 trits/byte in base-3 (t+1 in {0,1,2}); last byte holds 3 trits
};

static inline void tenet_pack_block_128(const int8_t trits[QK_REGLUT], float scale, tenet_block_128 * out) {
    out->d_f16 = fp32_to_fp16_bits(scale);
    for (uint32_t b = 0; b < TENET_BLK_BYTES; ++b) {
        uint32_t code = 0;
        uint32_t mult = 1;
        for (uint32_t j = 0; j < 5; ++j) {
            const uint32_t idx = b * 5 + j;
            const int8_t   t   = (idx < QK_REGLUT) ? trits[idx] : 0;
            const uint32_t dig = (uint32_t) (t + 1); // -1->0, 0->1, +1->2
            code += dig * mult;
            mult *= 3u;
        }
        out->qs[b] = (uint8_t) code;
    }
}

static inline void tenet_unpack_block_128(const tenet_block_128 * blk, int8_t trits[QK_REGLUT]) {
    for (uint32_t b = 0; b < TENET_BLK_BYTES; ++b) {
        uint32_t code = blk->qs[b];
        for (uint32_t j = 0; j < 5; ++j) {
            const uint32_t idx = b * 5 + j;
            if (idx < QK_REGLUT) {
                const uint32_t q = code / 3u;
                const uint32_t r = code - q * 3u;
                trits[idx] = (int8_t) ((int32_t) r - 1);
                code = q;
            }
        }
    }
}

// --- 2. RegLUT 3-trit (27-state, 5-bit) M=16 tile layout ---
// Each 8-group chunk (24 input channels x 16 output rows = 384 ternary weights) is packed into
// 80 bytes = 1.6667 bpw:
//   - lo_nib[4][16] (64 B): low 4 bits of codes for groups (2p, 2p+1) in low/high nibbles
//   - hi_bit[16]    (16 B): bit g (g=0..7) holds bit 4 (value 16) of group g's 5-bit code (0..26)
// For a 128-weight block (43 active groups):
//   - 5 full 8-group chunks (40 groups = 120 weights, 5 * 80 = 400 B)
//   - 1 tail 3-group chunk  (3 groups = 8 weights, 24 B lo + 16 B hi = 40 B; or 80 B padded)
// Compact per-tile payload = 5 * 80 + 3 * 16 = 448 B / (16 * 128) = 1.750 bpw (or 1.667 bpw
// when K is a multiple of 24 across blocks!).
struct reglut_chunk8_16 {
    uint8_t lo_nib[4][REGLUT_M_TILE]; // byte[m] = (code[2p] & 0xF) | ((code[2p+1] & 0xF) << 4)
    uint8_t hi_bit[REGLUT_M_TILE];    // bit g of hi_bit[m] = (code[g] >> 4) & 1
};

struct reglut_tail3_16 {
    uint8_t lo_nib[2][REGLUT_M_TILE]; // p=0: (g0, g1); p=1: (g2, 0)
    uint8_t hi_bit[REGLUT_M_TILE];    // bits 0..2 = bit 4 of g0..g2
};

struct reglut_tile_16x128 {
    uint16_t        d_f16[REGLUT_M_TILE]; // per-row fp16 block scales (32 B)
    reglut_chunk8_16 chunks[5];            // groups 0..39 (120 weights x 16 rows, 400 B)
    reglut_tail3_16  tail;                 // groups 40..42 (8 weights x 16 rows, 48 B)
};

// Total weight-only bytes per 16x128 tile = 448 B -> 1.750 bpw (excl. scale) / 1.875 bpw (incl. scale).
// Across K-contiguous multi-block tensors (e.g. K=2048 -> 683 groups = 85.375 chunks), 5 bits / 3 trits = 1.667 bpw.

static inline uint8_t reglut_encode_3trits(int8_t t0, int8_t t1, int8_t t2) {
    // Map (-1, 0, +1) -> (0, 1, 2) -> base-3 code in [0, 26]
    return (uint8_t) ((t0 + 1) + 3 * (t1 + 1) + 9 * (t2 + 1));
}

static inline void reglut_decode_3trits(uint8_t code, int8_t & t0, int8_t & t1, int8_t & t2) {
    const int32_t c0 = code % 3;
    const int32_t q0 = code / 3;
    const int32_t c1 = q0 % 3;
    const int32_t c2 = q0 / 3;
    t0 = (int8_t) (c0 - 1);
    t1 = (int8_t) (c1 - 1);
    t2 = (int8_t) (c2 - 1);
}

// Pack 16 rows x 128 ternary weights ([-1,0,+1]) into one reglut_tile_16x128.
static inline void reglut_pack_tile_16x128(
        const int8_t * trits_16x128,
        const float  * scales_16,
        reglut_tile_16x128 * out) {
    std::memset(out, 0, sizeof(*out));
    for (uint32_t m = 0; m < REGLUT_M_TILE; ++m) {
        out->d_f16[m] = fp32_to_fp16_bits(scales_16[m]);
        const int8_t * row = trits_16x128 + m * QK_REGLUT;
        for (uint32_t c = 0; c < 5; ++c) {
            uint8_t hb = 0;
            uint8_t codes[8];
            for (uint32_t g = 0; g < 8; ++g) {
                const uint32_t k0 = (c * 8 + g) * 3;
                codes[g] = reglut_encode_3trits(row[k0], row[k0 + 1], row[k0 + 2]);
                hb |= (uint8_t) (((codes[g] >> 4) & 1u) << g);
            }
            for (uint32_t p = 0; p < 4; ++p) {
                out->chunks[c].lo_nib[p][m] = (uint8_t) ((codes[2 * p] & 0x0Fu) | ((codes[2 * p + 1] & 0x0Fu) << 4));
            }
            out->chunks[c].hi_bit[m] = hb;
        }
        // Tail groups 40, 41, 42 (k = 120..127; k=128 padded with 0)
        uint8_t tc[3];
        tc[0] = reglut_encode_3trits(row[120], row[121], row[122]);
        tc[1] = reglut_encode_3trits(row[123], row[124], row[125]);
        tc[2] = reglut_encode_3trits(row[126], row[127], 0);
        out->tail.lo_nib[0][m] = (uint8_t) ((tc[0] & 0x0Fu) | ((tc[1] & 0x0Fu) << 4));
        out->tail.lo_nib[1][m] = (uint8_t) (tc[2] & 0x0Fu);
        out->tail.hi_bit[m]    = (uint8_t) (((tc[0] >> 4) & 1u) | (((tc[1] >> 4) & 1u) << 1) | (((tc[2] >> 4) & 1u) << 2));
    }
}

// Convert directly from 16 TENET 5-trits/byte blocks into one reglut_tile_16x128 (lossless bridge).
static inline void reglut_pack_from_tenet_16(const tenet_block_128 blks[REGLUT_M_TILE], reglut_tile_16x128 * out) {
    int8_t trits[REGLUT_M_TILE * QK_REGLUT];
    float  scales[REGLUT_M_TILE];
    for (uint32_t m = 0; m < REGLUT_M_TILE; ++m) {
        scales[m] = fp16_bits_to_fp32(blks[m].d_f16);
        tenet_unpack_block_128(&blks[m], trits + m * QK_REGLUT);
    }
    reglut_pack_tile_16x128(trits, scales, out);
}

// --- 3. Activation Q8_0 block (128 elements) + Exact 27-entry Split-Byte LUT ---
struct reglut_act_q8_128 {
    float  d;
    int8_t qs[QK_REGLUT];
};

static inline void reglut_quantize_act_128(const float * x, reglut_act_q8_128 * out) {
    float amax = 0.0f;
    for (uint32_t i = 0; i < QK_REGLUT; ++i) {
        const float a = std::fabs(x[i]);
        if (a > amax) amax = a;
    }
    const float d  = amax / 127.0f;
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    out->d = d;
    for (uint32_t i = 0; i < QK_REGLUT; ++i) {
        int32_t q = (int32_t) std::lround(x[i] * id);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        out->qs[i] = (int8_t) q;
    }
}

// Precomputed 32-entry split-byte LUT for one 3-element activation group (a0, a1, a2).
// Exact int16 sum = (int16_t)(((uint16_t)(uint8_t)hi << 8) | lo) in [-381, +381].
// Direct hardware match for ARM64 vqtbl2q_{u8,s8} and Hexagon Q6_V_vlut32_VbVbR.
struct alignas(16) reglut_lut32_pair {
    uint8_t lo[32];
    int8_t  hi[32];
};

static inline void reglut_build_lut32_scalar(int32_t a0, int32_t a1, int32_t a2, reglut_lut32_pair * out) {
    // Unrolled additive gray/step construction (zero multiplications!)
    const int32_t v0[3] = { -a0, 0, a0 };
    const int32_t v1[3] = { -a1, 0, a1 };
    const int32_t v2[3] = { -a2, 0, a2 };
    uint32_t idx = 0;
    for (int i2 = 0; i2 < 3; ++i2) {
        for (int i1 = 0; i1 < 3; ++i1) {
            const int32_t s12 = v1[i1] + v2[i2];
            for (int i0 = 0; i0 < 3; ++i0) {
                const int16_t s = (int16_t) (s12 + v0[i0]);
                out->lo[idx] = (uint8_t) ((uint16_t) s & 0xFFu);
                out->hi[idx] = (int8_t) (s >> 8);
                ++idx;
            }
        }
    }
    for (; idx < 32; ++idx) {
        out->lo[idx] = 0;
        out->hi[idx] = 0;
    }
}

#if HTP_REGLUT_ARM64_NEON
// T-SAR in-register 3-trit basis tables for 32-entry split-byte LUT construction (idx 27..31 = 0)
alignas(16) static constexpr int8_t REGLUT_BASIS_T0[32] = {
    -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1,
     0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1,  0, 0, 0, 0,  0
};
alignas(16) static constexpr int8_t REGLUT_BASIS_T1[32] = {
    -1, -1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1,
     1,  1, -1, -1, -1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0
};
alignas(16) static constexpr int8_t REGLUT_BASIS_T2[32] = {
    -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0,
     0,  0,  1,  1,  1,  1,  1,  1,  1, 1, 1, 0, 0, 0, 0, 0
};

// Build split-byte 32-entry LUT directly into NEON registers (12 vmull/vmlal + 4 vuzp, 0 memory traffic)
static inline void reglut_build_lut32_neon_regs(
        int8_t a0, int8_t a1, int8_t a2,
        int8x16_t b0_lo, int8x16_t b0_hi,
        int8x16_t b1_lo, int8x16_t b1_hi,
        int8x16_t b2_lo, int8x16_t b2_hi,
        uint8x16x2_t & t_lo,
        int8x16x2_t  & t_hi) {
    const int8x16_t va0 = vdupq_n_s8(a0);
    const int8x16_t va1 = vdupq_n_s8(a1);
    const int8x16_t va2 = vdupq_n_s8(a2);

    const int16x8_t s0 = vmlal_s8(vmlal_s8(vmull_s8(vget_low_s8(va0), vget_low_s8(b0_lo)),
                                           vget_low_s8(va1), vget_low_s8(b1_lo)),
                                  vget_low_s8(va2), vget_low_s8(b2_lo));
    const int16x8_t s1 = vmlal_high_s8(vmlal_high_s8(vmull_high_s8(va0, b0_lo), va1, b1_lo), va2, b2_lo);
    const int16x8_t s2 = vmlal_s8(vmlal_s8(vmull_s8(vget_low_s8(va0), vget_low_s8(b0_hi)),
                                           vget_low_s8(va1), vget_low_s8(b1_hi)),
                                  vget_low_s8(va2), vget_low_s8(b2_hi));
    const int16x8_t s3 = vmlal_high_s8(vmlal_high_s8(vmull_high_s8(va0, b0_hi), va1, b1_hi), va2, b2_hi);

    t_lo.val[0] = vuzp1q_u8(vreinterpretq_u8_s16(s0), vreinterpretq_u8_s16(s1));
    t_hi.val[0] = vuzp2q_s8(vreinterpretq_s8_s16(s0), vreinterpretq_s8_s16(s1));
    t_lo.val[1] = vuzp1q_u8(vreinterpretq_u8_s16(s2), vreinterpretq_u8_s16(s3));
    t_hi.val[1] = vuzp2q_s8(vreinterpretq_s8_s16(s2), vreinterpretq_s8_s16(s3));
}

static inline void reglut_build_lut32_neon(int8_t a0, int8_t a1, int8_t a2, reglut_lut32_pair * out) {
    const int8x16_t b0_lo = vld1q_s8(REGLUT_BASIS_T0);
    const int8x16_t b0_hi = vld1q_s8(REGLUT_BASIS_T0 + 16);
    const int8x16_t b1_lo = vld1q_s8(REGLUT_BASIS_T1);
    const int8x16_t b1_hi = vld1q_s8(REGLUT_BASIS_T1 + 16);
    const int8x16_t b2_lo = vld1q_s8(REGLUT_BASIS_T2);
    const int8x16_t b2_hi = vld1q_s8(REGLUT_BASIS_T2 + 16);
    uint8x16x2_t t_lo;
    int8x16x2_t  t_hi;
    reglut_build_lut32_neon_regs(a0, a1, a2, b0_lo, b0_hi, b1_lo, b1_hi, b2_lo, b2_hi, t_lo, t_hi);
    vst1q_u8(out->lo,      t_lo.val[0]);
    vst1q_u8(out->lo + 16, t_lo.val[1]);
    vst1q_s8(out->hi,      t_hi.val[0]);
    vst1q_s8(out->hi + 16, t_hi.val[1]);
}
#endif

static inline void reglut_build_lut32(int32_t a0, int32_t a1, int32_t a2, reglut_lut32_pair * out) {
#if HTP_REGLUT_ARM64_NEON
    if (a0 >= -128 && a0 <= 127 && a1 >= -128 && a1 <= 127 && a2 >= -128 && a2 <= 127) {
        reglut_build_lut32_neon((int8_t) a0, (int8_t) a1, (int8_t) a2, out);
        return;
    }
#endif
    reglut_build_lut32_scalar(a0, a1, a2, out);
}

struct reglut_act_luts_128 {
    float             d;
    reglut_lut32_pair grp[REGLUT_GROUPS];
};

static inline void reglut_build_act_luts_128_scalar(const reglut_act_q8_128 * act, reglut_act_luts_128 * out) {
    out->d = act->d;
    for (uint32_t g = 0; g < 42; ++g) {
        reglut_build_lut32_scalar(act->qs[3 * g], act->qs[3 * g + 1], act->qs[3 * g + 2], &out->grp[g]);
    }
    reglut_build_lut32_scalar(act->qs[126], act->qs[127], 0, &out->grp[42]);
}

static inline void reglut_build_act_luts_128(const reglut_act_q8_128 * act, reglut_act_luts_128 * out) {
#if HTP_REGLUT_ARM64_NEON
    out->d = act->d;
    const int8x16_t b0_lo = vld1q_s8(REGLUT_BASIS_T0);
    const int8x16_t b0_hi = vld1q_s8(REGLUT_BASIS_T0 + 16);
    const int8x16_t b1_lo = vld1q_s8(REGLUT_BASIS_T1);
    const int8x16_t b1_hi = vld1q_s8(REGLUT_BASIS_T1 + 16);
    const int8x16_t b2_lo = vld1q_s8(REGLUT_BASIS_T2);
    const int8x16_t b2_hi = vld1q_s8(REGLUT_BASIS_T2 + 16);
    for (uint32_t g = 0; g < 42; ++g) {
        uint8x16x2_t t_lo;
        int8x16x2_t  t_hi;
        reglut_build_lut32_neon_regs(
            act->qs[3 * g], act->qs[3 * g + 1], act->qs[3 * g + 2],
            b0_lo, b0_hi, b1_lo, b1_hi, b2_lo, b2_hi, t_lo, t_hi);
        vst1q_u8(out->grp[g].lo,      t_lo.val[0]);
        vst1q_u8(out->grp[g].lo + 16, t_lo.val[1]);
        vst1q_s8(out->grp[g].hi,      t_hi.val[0]);
        vst1q_s8(out->grp[g].hi + 16, t_hi.val[1]);
    }
    {
        uint8x16x2_t t_lo;
        int8x16x2_t  t_hi;
        reglut_build_lut32_neon_regs(
            act->qs[126], act->qs[127], 0,
            b0_lo, b0_hi, b1_lo, b1_hi, b2_lo, b2_hi, t_lo, t_hi);
        vst1q_u8(out->grp[42].lo,      t_lo.val[0]);
        vst1q_u8(out->grp[42].lo + 16, t_lo.val[1]);
        vst1q_s8(out->grp[42].hi,      t_hi.val[0]);
        vst1q_s8(out->grp[42].hi + 16, t_hi.val[1]);
    }
#else
    reglut_build_act_luts_128_scalar(act, out);
#endif
}

// --- 4. Multiply-Free Register-Blocked Batched GEMV/GEMM (n = 1..4) ---
#if HTP_REGLUT_ARM64_NEON
static inline void reglut_accum_group_neon(
        uint8x16_t idx,
        const reglut_lut32_pair * lut,
        int16x8_t & acc_lo,
        int16x8_t & acc_hi) {
    const uint8x16x2_t t_lo = { { vld1q_u8(lut->lo), vld1q_u8(lut->lo + 16) } };
    const int8x16x2_t  t_hi = { { vld1q_s8(lut->hi), vld1q_s8(lut->hi + 16) } };
    const uint8x16_t   v_lo = vqtbl2q_u8(t_lo, idx);
    const uint8x16_t   v_hi = vreinterpretq_u8_s8(vqtbl2q_s8(t_hi, idx));
    const int16x8_t    s_lo = vreinterpretq_s16_u8(vzip1q_u8(v_lo, v_hi));
    const int16x8_t    s_hi = vreinterpretq_s16_u8(vzip2q_u8(v_lo, v_hi));
    acc_lo = vaddq_s16(acc_lo, s_lo);
    acc_hi = vaddq_s16(acc_hi, s_hi);
}
#endif

// Multiply-free batched dot over K (multiple of 128) for one 16-row tile and N_BATCH in [1, 4].
// Output dst[n * M_stride + m] for n in [0, n_batch), m in [0, 16).
// When ACCUM is true, accumulates into existing dst_cols[n][0..15] without a temporary buffer.
// Keep out-of-line under Clang LTO to avoid AArch64 SelectionDAG blowup across N_BATCH instantiations.
template <uint32_t N_BATCH, bool ACCUM = false>
#if defined(__clang__) || defined(__GNUC__)
__attribute__((noinline))
#endif
static void reglut_tile_gemm_16xN(
        const reglut_tile_16x128 * w_blocks,      // n_kb blocks along K
        const reglut_act_luts_128 * const a_luts[N_BATCH], // each points to n_kb blocks
        uint32_t n_kb,
        float * dst_cols[N_BATCH]) {
    static_assert(N_BATCH >= 1 && N_BATCH <= REGLUT_N_MAX, "N_BATCH must be 1..4");

#if HTP_REGLUT_ARM64_NEON
    float32x4_t f_acc[N_BATCH][4];
    for (uint32_t n = 0; n < N_BATCH; ++n) {
        if constexpr (ACCUM) {
            f_acc[n][0] = vld1q_f32(dst_cols[n] + 0);
            f_acc[n][1] = vld1q_f32(dst_cols[n] + 4);
            f_acc[n][2] = vld1q_f32(dst_cols[n] + 8);
            f_acc[n][3] = vld1q_f32(dst_cols[n] + 12);
        } else {
            f_acc[n][0] = vdupq_n_f32(0.0f);
            f_acc[n][1] = vdupq_n_f32(0.0f);
            f_acc[n][2] = vdupq_n_f32(0.0f);
            f_acc[n][3] = vdupq_n_f32(0.0f);
        }
    }

    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const uint8x16_t bit4    = vdupq_n_u8(0x10u);

    for (uint32_t kb = 0; kb < n_kb; ++kb) {
        const reglut_tile_16x128 & wt = w_blocks[kb];

        int16x8_t acc_lo[N_BATCH];
        int16x8_t acc_hi[N_BATCH];
        for (uint32_t n = 0; n < N_BATCH; ++n) {
            acc_lo[n] = vdupq_n_s16(0);
            acc_hi[n] = vdupq_n_s16(0);
        }

        // 5 full 8-group chunks (40 groups = 120 weights)
#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (uint32_t c = 0; c < 5; ++c) {
            uint8x16_t hb = vld1q_u8(wt.chunks[c].hi_bit);
            const uint32_t base_g = c * 8;
#if defined(__clang__)
            #pragma clang loop unroll(disable)
#endif
            for (uint32_t p = 0; p < 4; ++p) {
                const uint8x16_t packed = vld1q_u8(wt.chunks[c].lo_nib[p]);
                const uint8x16_t h0     = vandq_u8(vshlq_n_u8(hb, 4), bit4);
                const uint8x16_t h1     = vandq_u8(vshlq_n_u8(hb, 3), bit4);
                hb = vshrq_n_u8(hb, 2);

                const uint8x16_t idx0 = vorrq_u8(vandq_u8(packed, mask_lo), h0);
                const uint8x16_t idx1 = vorrq_u8(vshrq_n_u8(packed, 4), h1);
                const uint32_t   g0   = base_g + 2 * p;

                for (uint32_t n = 0; n < N_BATCH; ++n) {
                    reglut_accum_group_neon(idx0, &a_luts[n][kb].grp[g0],     acc_lo[n], acc_hi[n]);
                    reglut_accum_group_neon(idx1, &a_luts[n][kb].grp[g0 + 1], acc_lo[n], acc_hi[n]);
                }
            }
        }

        // Tail 3 groups (groups 40, 41, 42)
        {
            const uint8x16_t hb = vld1q_u8(wt.tail.hi_bit);
            const uint8x16_t p0 = vld1q_u8(wt.tail.lo_nib[0]);
            const uint8x16_t p1 = vld1q_u8(wt.tail.lo_nib[1]);
            const uint8x16_t idx40 = vorrq_u8(vandq_u8(p0, mask_lo), vandq_u8(vshlq_n_u8(hb, 4), bit4));
            const uint8x16_t idx41 = vorrq_u8(vshrq_n_u8(p0, 4),     vandq_u8(vshlq_n_u8(hb, 3), bit4));
            const uint8x16_t idx42 = vorrq_u8(vandq_u8(p1, mask_lo), vandq_u8(vshlq_n_u8(hb, 2), bit4));
            for (uint32_t n = 0; n < N_BATCH; ++n) {
                reglut_accum_group_neon(idx40, &a_luts[n][kb].grp[40], acc_lo[n], acc_hi[n]);
                reglut_accum_group_neon(idx41, &a_luts[n][kb].grp[41], acc_lo[n], acc_hi[n]);
                reglut_accum_group_neon(idx42, &a_luts[n][kb].grp[42], acc_lo[n], acc_hi[n]);
            }
        }

        // Scale once per 128-element block (shared weight scales across all N_BATCH columns!)
        float dw[REGLUT_M_TILE];
        for (uint32_t m = 0; m < REGLUT_M_TILE; ++m) {
            dw[m] = fp16_bits_to_fp32(wt.d_f16[m]);
        }
        const float32x4_t w0 = vld1q_f32(dw + 0);
        const float32x4_t w1 = vld1q_f32(dw + 4);
        const float32x4_t w2 = vld1q_f32(dw + 8);
        const float32x4_t w3 = vld1q_f32(dw + 12);

        for (uint32_t n = 0; n < N_BATCH; ++n) {
            const float32x4_t da = vdupq_n_f32(a_luts[n][kb].d);
            const float32x4_t s0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(acc_lo[n])));
            const float32x4_t s1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(acc_lo[n])));
            const float32x4_t s2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(acc_hi[n])));
            const float32x4_t s3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(acc_hi[n])));
            f_acc[n][0] = vfmaq_f32(f_acc[n][0], s0, vmulq_f32(w0, da));
            f_acc[n][1] = vfmaq_f32(f_acc[n][1], s1, vmulq_f32(w1, da));
            f_acc[n][2] = vfmaq_f32(f_acc[n][2], s2, vmulq_f32(w2, da));
            f_acc[n][3] = vfmaq_f32(f_acc[n][3], s3, vmulq_f32(w3, da));
        }
    }

    for (uint32_t n = 0; n < N_BATCH; ++n) {
        vst1q_f32(dst_cols[n] + 0,  f_acc[n][0]);
        vst1q_f32(dst_cols[n] + 4,  f_acc[n][1]);
        vst1q_f32(dst_cols[n] + 8,  f_acc[n][2]);
        vst1q_f32(dst_cols[n] + 12, f_acc[n][3]);
    }
#else
    float f_acc[N_BATCH][REGLUT_M_TILE];
    if constexpr (ACCUM) {
        for (uint32_t n = 0; n < N_BATCH; ++n) {
            std::memcpy(f_acc[n], dst_cols[n], REGLUT_M_TILE * sizeof(float));
        }
    } else {
        std::memset(f_acc, 0, sizeof(f_acc));
    }
    for (uint32_t kb = 0; kb < n_kb; ++kb) {
        const reglut_tile_16x128 & wt = w_blocks[kb];
        int16_t acc[N_BATCH][REGLUT_M_TILE];
        std::memset(acc, 0, sizeof(acc));
        for (uint32_t c = 0; c < 5; ++c) {
            const uint32_t base_g = c * 8;
            for (uint32_t m = 0; m < REGLUT_M_TILE; ++m) {
                const uint8_t hb = wt.chunks[c].hi_bit[m];
                for (uint32_t p = 0; p < 4; ++p) {
                    const uint8_t pk = wt.chunks[c].lo_nib[p][m];
                    const uint8_t i0 = (uint8_t) ((pk & 0x0Fu) | (((hb >> (2 * p)) & 1u) << 4));
                    const uint8_t i1 = (uint8_t) ((pk >> 4)     | (((hb >> (2 * p + 1)) & 1u) << 4));
                    for (uint32_t n = 0; n < N_BATCH; ++n) {
                        const auto & l0 = a_luts[n][kb].grp[base_g + 2 * p];
                        const auto & l1 = a_luts[n][kb].grp[base_g + 2 * p + 1];
                        const int16_t s0 = (int16_t) (((uint16_t) (uint8_t) l0.hi[i0] << 8) | l0.lo[i0]);
                        const int16_t s1 = (int16_t) (((uint16_t) (uint8_t) l1.hi[i1] << 8) | l1.lo[i1]);
                        acc[n][m] = (int16_t) (acc[n][m] + s0 + s1);
                    }
                }
            }
        }
        for (uint32_t m = 0; m < REGLUT_M_TILE; ++m) {
            const uint8_t hb = wt.tail.hi_bit[m];
            const uint8_t p0 = wt.tail.lo_nib[0][m];
            const uint8_t p1 = wt.tail.lo_nib[1][m];
            const uint8_t idxs[3] = {
                (uint8_t) ((p0 & 0x0Fu) | ((hb & 1u) << 4)),
                (uint8_t) ((p0 >> 4)    | (((hb >> 1) & 1u) << 4)),
                (uint8_t) ((p1 & 0x0Fu) | (((hb >> 2) & 1u) << 4)),
            };
            for (uint32_t n = 0; n < N_BATCH; ++n) {
                for (uint32_t t = 0; t < 3; ++t) {
                    const auto & lt = a_luts[n][kb].grp[40 + t];
                    const int16_t s = (int16_t) (((uint16_t) (uint8_t) lt.hi[idxs[t]] << 8) | lt.lo[idxs[t]]);
                    acc[n][m] = (int16_t) (acc[n][m] + s);
                }
            }
        }
        for (uint32_t m = 0; m < REGLUT_M_TILE; ++m) {
            const float dw = fp16_bits_to_fp32(wt.d_f16[m]);
            for (uint32_t n = 0; n < N_BATCH; ++n) {
                f_acc[n][m] += (float) acc[n][m] * (dw * a_luts[n][kb].d);
            }
        }
    }
    for (uint32_t n = 0; n < N_BATCH; ++n) {
        std::memcpy(dst_cols[n], f_acc[n], REGLUT_M_TILE * sizeof(float));
    }
#endif
}

// T-SAR zero-heap L1D-tiled NEON GEMV (N = 1): builds NEON split-byte LUTs into a
// fixed 22 KiB L1D-resident stack tile (KB_TILE = 8 blocks = 1024 weights) once per
// K-tile, eliminating heap allocation and L1D thrashing for arbitrary K while keeping
// weight reads contiguous and register pressure spill-free.
static inline void reglut_tsar_gemv(
        const reglut_tile_16x128 * w_tiles, // [M/16][K/128]
        const reglut_act_q8_128  * a_q8,    // [K/128]
        uint32_t M,
        uint32_t K,
        float * dst) {                      // [M]
    static constexpr uint32_t KB_TILE = 8;
    const uint32_t n_mt = M / REGLUT_M_TILE;
    const uint32_t n_kb = K / QK_REGLUT;
    reglut_act_luts_128 l1_luts[KB_TILE];

    for (uint32_t kb0 = 0; kb0 < n_kb; kb0 += KB_TILE) {
        const uint32_t kb_cnt = (kb0 + KB_TILE <= n_kb) ? KB_TILE : (n_kb - kb0);
        for (uint32_t j = 0; j < kb_cnt; ++j) {
            reglut_build_act_luts_128(&a_q8[kb0 + j], &l1_luts[j]);
        }
        const reglut_act_luts_128 * al[1] = { l1_luts };

        for (uint32_t mt = 0; mt < n_mt; ++mt) {
            const reglut_tile_16x128 * wt = w_tiles + (size_t) mt * n_kb + kb0;
            float * dc[1] = { dst + (size_t) mt * REGLUT_M_TILE };
            if (kb0 == 0) {
                reglut_tile_gemm_16xN<1, false>(wt, al, kb_cnt, dc);
            } else {
                reglut_tile_gemm_16xN<1, true>(wt, al, kb_cnt, dc);
            }
        }
    }
}

// T-SAR zero-heap L1D-tiled batched NEON GEMM (arbitrary N >= 1, grouped in N=4 MTP batches):
// builds split-byte LUTs into a fixed 44 KiB L1D-resident stack tile (4 x KB_TILE=4 blocks)
// per K-tile, eliminating heap allocation and amortizing 3-trit weight reads 4x across tokens.
static inline void reglut_tsar_gemm_batched(
        const reglut_tile_16x128 * w_tiles, // [M/16][K/128]
        const reglut_act_q8_128  * a_q8,    // [N][K/128]
        uint32_t M,
        uint32_t K,
        uint32_t N,
        float * dst) {                      // [N][M]
    static constexpr uint32_t KB_TILE = 4;
    const uint32_t n_mt = M / REGLUT_M_TILE;
    const uint32_t n_kb = K / QK_REGLUT;
    reglut_act_luts_128 l1_luts[4][KB_TILE];

    uint32_t n0 = 0;
    while (n0 + 4 <= N) {
        const reglut_act_luts_128 * al[4] = { l1_luts[0], l1_luts[1], l1_luts[2], l1_luts[3] };
        for (uint32_t kb0 = 0; kb0 < n_kb; kb0 += KB_TILE) {
            const uint32_t kb_cnt = (kb0 + KB_TILE <= n_kb) ? KB_TILE : (n_kb - kb0);
            for (uint32_t t = 0; t < 4u; ++t) {
                for (uint32_t j = 0; j < kb_cnt; ++j) {
                    reglut_build_act_luts_128(&a_q8[(size_t) (n0 + t) * n_kb + kb0 + j], &l1_luts[t][j]);
                }
            }
            for (uint32_t mt = 0; mt < n_mt; ++mt) {
                const reglut_tile_16x128 * wt = w_tiles + (size_t) mt * n_kb + kb0;
                float * dc[4] = {
                    dst + (size_t) (n0 + 0) * M + mt * REGLUT_M_TILE,
                    dst + (size_t) (n0 + 1) * M + mt * REGLUT_M_TILE,
                    dst + (size_t) (n0 + 2) * M + mt * REGLUT_M_TILE,
                    dst + (size_t) (n0 + 3) * M + mt * REGLUT_M_TILE,
                };
                if (kb0 == 0) {
                    reglut_tile_gemm_16xN<4, false>(wt, al, kb_cnt, dc);
                } else {
                    reglut_tile_gemm_16xN<4, true>(wt, al, kb_cnt, dc);
                }
            }
        }
        n0 += 4;
    }

    while (n0 < N) {
        reglut_tsar_gemv(w_tiles, a_q8 + (size_t) n0 * n_kb, M, K, dst + (size_t) n0 * M);
        ++n0;
    }
}

// Matrix-level wrapper: M must be a multiple of 16, K a multiple of 128, N in [1, 4].
static inline void reglut_gemm_batched(
        const reglut_tile_16x128 * w_tiles, // [M/16][K/128]
        const reglut_act_q8_128  * a_q8,    // [N][K/128]
        uint32_t M,
        uint32_t K,
        uint32_t N,
        float * dst) {                      // [N][M]
    const uint32_t n_mt = M / REGLUT_M_TILE;
    const uint32_t n_kb = K / QK_REGLUT;
    std::vector<reglut_act_luts_128> lut_buf((size_t) N * n_kb);
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t kb = 0; kb < n_kb; ++kb) {
            reglut_build_act_luts_128(&a_q8[(size_t) n * n_kb + kb], &lut_buf[(size_t) n * n_kb + kb]);
        }
    }

    for (uint32_t mt = 0; mt < n_mt; ++mt) {
        const reglut_tile_16x128 * wt = w_tiles + (size_t) mt * n_kb;
        uint32_t n = 0;
        while (n + 4 <= N) {
            const reglut_act_luts_128 * al[4] = {
                &lut_buf[(size_t) (n + 0) * n_kb],
                &lut_buf[(size_t) (n + 1) * n_kb],
                &lut_buf[(size_t) (n + 2) * n_kb],
                &lut_buf[(size_t) (n + 3) * n_kb],
            };
            float * dc[4] = {
                dst + (size_t) (n + 0) * M + mt * REGLUT_M_TILE,
                dst + (size_t) (n + 1) * M + mt * REGLUT_M_TILE,
                dst + (size_t) (n + 2) * M + mt * REGLUT_M_TILE,
                dst + (size_t) (n + 3) * M + mt * REGLUT_M_TILE,
            };
            reglut_tile_gemm_16xN<4>(wt, al, n_kb, dc);
            n += 4;
        }
        while (n < N) {
            const reglut_act_luts_128 * al[1] = { &lut_buf[(size_t) n * n_kb] };
            float * dc[1] = { dst + (size_t) n * M + mt * REGLUT_M_TILE };
            reglut_tile_gemm_16xN<1>(wt, al, n_kb, dc);
            ++n;
        }
    }
}

} // namespace htp_ternary_reglut
