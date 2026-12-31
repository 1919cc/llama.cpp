#pragma once

// BITCOS (arXiv:2609.16338) inspired distribution-adaptive sub-1.58-bit
// bitmap+sign ternary representation and multiply-free ARM64 NEON kernels.
//
// Block size matches QK_PTQ1_0 = 128 for lossless 1:1 interop with PTQ1_0
// ternary weights (e.g., Inkling-2-Mini-PTQ1_0, MiniCPM5-1B-PTQ1_0).
//
// Two complementary layouts:
//   1. Compact BITCOS stream: 16 B non-zero bitmap + ceil(nnz/8) B compacted
//      sign bits + 2 B fp16 scale -> (2 - z) + 0.125 bpw (e.g. 1.50 bpw at
//      65% zero density vs 1.75 bpw PTQ1_0 and 2.125 bpw Q2_0).
//   2. Dual-bitmap SIMD layout: 16 B pos_mask + 16 B neg_mask + 2 B fp16 scale
//      for 100% multiply-free ARM64 NEON ternary-x-int8 dot products.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace htp_bitcos {

static constexpr uint32_t kBlockSize = 128;
static constexpr uint32_t kMaskBytes = kBlockSize / 8; // 16 bytes

inline uint16_t f32_to_f16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((u >> 23) & 0xffu) - 127;
    const uint32_t mant = u & 0x7fffffu;
    if (exp == 128) return static_cast<uint16_t>(sign | 0x7c00u | (mant ? 1u : 0u));
    if (exp > 15)   return static_cast<uint16_t>(sign | 0x7bffu);
    if (exp < -14) {
        if (exp < -24) return static_cast<uint16_t>(sign);
        const uint32_t full = mant | 0x800000u;
        const uint32_t sh   = static_cast<uint32_t>(-14 - exp);
        return static_cast<uint16_t>(sign | ((full >> (13 + sh)) & 0x3ffu));
    }
    const uint32_t h_exp  = static_cast<uint32_t>(exp + 15);
    const uint32_t h_mant = (mant + 0x00001000u) >> 13;
    if (h_mant >= 0x400u) {
        return static_cast<uint16_t>(sign | ((h_exp + 1u) << 10));
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
}

inline float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            float val = std::ldexp(static_cast<float>(mant), -24);
            return (h & 0x8000u) ? -val : val;
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

inline float f16_bits_to_f32_safe(uint16_t h) {
    if (((h >> 10) & 0x1fu) == 31u) {
        return 0.0f;
    }
    return f16_bits_to_f32(h);
}

inline float sanitize_f32(float v) {
    return std::isfinite(v) ? v : 0.0f;
}

// Fixed-size dual-bitmap SIMD block (34 bytes per 128 ternary weights)
struct bitcos_block128_dual {
    uint8_t  pos_mask[kMaskBytes]; // bit j == 1 iff w[j] == +1
    uint8_t  neg_mask[kMaskBytes]; // bit j == 1 iff w[j] == -1
    uint16_t d_f16;
};

// Compact variable-length BITCOS row stream (16 B nz_mask + ceil(nnz/8) B sign_bits + 2 B scale per block)
struct bitcos_compact_stream {
    uint32_t              n_blocks = 0;
    std::vector<uint32_t> block_offsets; // byte offset of each block in data (size = n_blocks + 1)
    std::vector<uint8_t>  data;

    double bits_per_weight() const {
        if (n_blocks == 0) return 0.0;
        return (static_cast<double>(data.size()) * 8.0) / (static_cast<double>(n_blocks) * kBlockSize);
    }
};

// Encode 128 ternary trits {-1, 0, +1} into dual-bitmap SIMD layout
inline void encode_block128_dual(const int8_t * trits, float scale, bitcos_block128_dual * dst) {
    if (!trits || !dst) return;
    std::memset(dst->pos_mask, 0, kMaskBytes);
    std::memset(dst->neg_mask, 0, kMaskBytes);
    dst->d_f16 = f32_to_f16_bits(sanitize_f32(scale));
    for (uint32_t j = 0; j < kBlockSize; ++j) {
        const uint32_t byte_i = j >> 3;
        const uint8_t  bit    = static_cast<uint8_t>(1u << (j & 7u));
        if (trits[j] > 0) {
            dst->pos_mask[byte_i] |= bit;
        } else if (trits[j] < 0) {
            dst->neg_mask[byte_i] |= bit;
        }
    }
}

// Decode dual-bitmap SIMD block back to 128 exact ternary trits {-1, 0, +1}
inline void decode_block128_dual(const bitcos_block128_dual * src, int8_t * trits) {
    if (!src || !trits) return;
    for (uint32_t j = 0; j < kBlockSize; ++j) {
        const uint32_t byte_i = j >> 3;
        const uint8_t  bit    = static_cast<uint8_t>(1u << (j & 7u));
        const int8_t   p      = (src->pos_mask[byte_i] & bit) ? 1 : 0;
        const int8_t   n      = (src->neg_mask[byte_i] & bit) ? 1 : 0;
        trits[j] = static_cast<int8_t>(p - n);
    }
}

// Encode n_blocks * 128 trits into a distribution-adaptive compact BITCOS stream
inline bitcos_compact_stream encode_compact_stream(
    const int8_t * trits,
    const float *  scales,
    uint32_t       n_blocks
) {
    bitcos_compact_stream st;
    st.n_blocks = n_blocks;
    st.block_offsets.resize(n_blocks + 1);
    st.data.reserve(static_cast<size_t>(n_blocks) * 26u);

    for (uint32_t b = 0; b < n_blocks; ++b) {
        st.block_offsets[b] = static_cast<uint32_t>(st.data.size());
        const int8_t * tb = trits + static_cast<size_t>(b) * kBlockSize;

        uint8_t nz_mask[kMaskBytes]   = {};
        uint8_t sign_bits[kMaskBytes] = {};
        uint32_t nnz = 0;

        for (uint32_t j = 0; j < kBlockSize; ++j) {
            if (tb[j] != 0) {
                nz_mask[j >> 3] |= static_cast<uint8_t>(1u << (j & 7u));
                if (tb[j] < 0) {
                    sign_bits[nnz >> 3] |= static_cast<uint8_t>(1u << (nnz & 7u));
                }
                nnz++;
            }
        }

        const uint16_t d16        = f32_to_f16_bits(scales[b]);
        const uint32_t sign_bytes = (nnz + 7u) >> 3;

        const size_t cur = st.data.size();
        st.data.resize(cur + 2u + kMaskBytes + sign_bytes);
        std::memcpy(st.data.data() + cur, &d16, 2u);
        std::memcpy(st.data.data() + cur + 2u, nz_mask, kMaskBytes);
        if (sign_bytes > 0) {
            std::memcpy(st.data.data() + cur + 2u + kMaskBytes, sign_bits, sign_bytes);
        }
    }
    st.block_offsets[n_blocks] = static_cast<uint32_t>(st.data.size());
    return st;
}

// Decode a single block from compact BITCOS stream back to exact trits {-1, 0, +1}
inline float decode_compact_block128(const bitcos_compact_stream & st, uint32_t b, int8_t * trits) {
    const uint8_t * p = st.data.data() + st.block_offsets[b];
    uint16_t d16 = 0;
    std::memcpy(&d16, p, 2u);
    const uint8_t * nz_mask   = p + 2u;
    const uint8_t * sign_bits = p + 2u + kMaskBytes;

    std::memset(trits, 0, kBlockSize);
    uint64_t m0 = 0, m1 = 0;
    std::memcpy(&m0, nz_mask + 0, 8u);
    std::memcpy(&m1, nz_mask + 8, 8u);

    uint32_t nnz = 0;
    while (m0) {
        const uint32_t pos = static_cast<uint32_t>(__builtin_ctzll(m0));
        m0 &= (m0 - 1u);
        const uint8_t is_neg = (sign_bits[nnz >> 3] >> (nnz & 7u)) & 1u;
        trits[pos] = is_neg ? -1 : 1;
        nnz++;
    }
    while (m1) {
        const uint32_t pos = static_cast<uint32_t>(__builtin_ctzll(m1));
        m1 &= (m1 - 1u);
        const uint8_t is_neg = (sign_bits[nnz >> 3] >> (nnz & 7u)) & 1u;
        trits[64u + pos] = is_neg ? -1 : 1;
        nnz++;
    }
    return f16_bits_to_f32(d16);
}

// Branchless, multiply-free sparse dot product directly on compact BITCOS stream
// (q8_acts holds n_blocks * 128 int8 activations with per-block-32 scales q8_scales[n_blocks * 4])
inline float vec_dot_bitcos_compact_q8_0(
    const bitcos_compact_stream & st,
    const int8_t *                q8_acts,
    const float *                 q8_scales
) {
    if (st.n_blocks == 0 || !q8_acts || !q8_scales || st.block_offsets.size() <= st.n_blocks) {
        return 0.0f;
    }
    float total = 0.0f;
    for (uint32_t b = 0; b < st.n_blocks; ++b) {
        const uint8_t * p = st.data.data() + st.block_offsets[b];
        uint16_t d16 = 0;
        std::memcpy(&d16, p, 2u);
        const float d_w = f16_bits_to_f32_safe(d16);

        const uint8_t * nz_mask   = p + 2u;
        const uint8_t * sign_bits = p + 2u + kMaskBytes;
        const int8_t *  act_b     = q8_acts + static_cast<size_t>(b) * kBlockSize;
        const float *   sc_b      = q8_scales + static_cast<size_t>(b) * 4u;

        uint32_t m32[4] = {};
        std::memcpy(m32, nz_mask, 16u);

        uint32_t nnz = 0;
        float blk_sum = 0.0f;
        for (uint32_t g = 0; g < 4u; ++g) {
            uint32_t m = m32[g];
            const int8_t * ag = act_b + g * 32u;
            int32_t acc = 0;
            while (m) {
                const uint32_t pos = static_cast<uint32_t>(__builtin_ctz(m));
                m &= (m - 1u);
                const int32_t neg = -static_cast<int32_t>((sign_bits[nnz >> 3] >> (nnz & 7u)) & 1u);
                const int32_t v   = static_cast<int32_t>(ag[pos]);
                acc += (v ^ neg) - neg; // branchless +v or -v, zero multiplies
                nnz++;
            }
            blk_sum += static_cast<float>(acc) * sanitize_f32(sc_b[g]);
        }
        total += d_w * blk_sum;
    }
    return total;
}

#if defined(__ARM_NEON) && defined(__aarch64__)
// Branchless NEON NaN/Inf flush: finite iff (v - v) == 0.0f
static inline float32x4_t neon_sanitize_f32x4(float32x4_t v) {
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const uint32x4_t  is_fin = vceqq_f32(vsubq_f32(v, v), vzero);
    return vbslq_f32(is_fin, v, vzero);
}

// Reduce four int16x8 sub-block difference vectors into one int32x4 [sum0, sum1, sum2, sum3] without scalar spills
static inline int32x4_t neon_hsum4_s16x8(int16x8_t d0, int16x8_t d1, int16x8_t d2, int16x8_t d3) {
    const int32x4_t s01 = vpaddq_s32(vpaddlq_s16(d0), vpaddlq_s16(d1));
    const int32x4_t s23 = vpaddq_s32(vpaddlq_s16(d2), vpaddlq_s16(d3));
    return vpaddq_s32(s01, s23);
}
#endif

// Multiply-free ARM64 NEON dot product on dual-bitmap BITCOS layout (4x Q8_0 sub-blocks per 128-weight block)
inline float vec_dot_bitcos_dual_q8_0(
    const bitcos_block128_dual * blocks,
    uint32_t                     n_blocks,
    const int8_t *               q8_acts,
    const float *                q8_scales
) {
    if (!blocks || n_blocks == 0 || !q8_acts || !q8_scales) {
        return 0.0f;
    }
#if defined(__ARM_NEON) && defined(__aarch64__)
    static const uint8_t kSh[8][16] = {
        {  0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1 },
        {  2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3 },
        {  4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5 },
        {  6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7 },
        {  8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9 },
        { 10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11 },
        { 12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13 },
        { 14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15 },
    };
    static const uint8_t kBit[16] = { 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128 };

    const uint8x16_t sh0  = vld1q_u8(kSh[0]), sh1 = vld1q_u8(kSh[1]);
    const uint8x16_t sh2  = vld1q_u8(kSh[2]), sh3 = vld1q_u8(kSh[3]);
    const uint8x16_t sh4  = vld1q_u8(kSh[4]), sh5 = vld1q_u8(kSh[5]);
    const uint8x16_t sh6  = vld1q_u8(kSh[6]), sh7 = vld1q_u8(kSh[7]);
    const uint8x16_t vbit = vld1q_u8(kBit);

    float32x4_t vtot = vdupq_n_f32(0.0f);
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const float32x4_t vd_w = vdupq_n_f32(f16_bits_to_f32_safe(blocks[b].d_f16));
        const uint8x16_t  vpm  = vld1q_u8(blocks[b].pos_mask);
        const uint8x16_t  vnm  = vld1q_u8(blocks[b].neg_mask);
        const int8_t * act_b   = q8_acts + static_cast<size_t>(b) * kBlockSize;
        const float *  sc_b    = q8_scales + static_cast<size_t>(b) * 4u;

        auto sub32 = [&](uint8x16_t s_lo, uint8x16_t s_hi, const int8_t * a) -> int16x8_t {
            const int8x16_t pm0 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(vpm, s_lo), vbit));
            const int8x16_t nm0 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(vnm, s_lo), vbit));
            const int8x16_t pm1 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(vpm, s_hi), vbit));
            const int8x16_t nm1 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(vnm, s_hi), vbit));
            const int8x16_t a0  = vld1q_s8(a +  0u);
            const int8x16_t a1  = vld1q_s8(a + 16u);
            const int16x8_t ps  = vpadalq_s8(vpaddlq_s8(vandq_s8(a0, pm0)), vandq_s8(a1, pm1));
            const int16x8_t ns  = vpadalq_s8(vpaddlq_s8(vandq_s8(a0, nm0)), vandq_s8(a1, nm1));
            return vsubq_s16(ps, ns);
        };

        const int16x8_t d0 = sub32(sh0, sh1, act_b +  0u);
        const int16x8_t d1 = sub32(sh2, sh3, act_b + 32u);
        const int16x8_t d2 = sub32(sh4, sh5, act_b + 64u);
        const int16x8_t d3 = sub32(sh6, sh7, act_b + 96u);

        const float32x4_t vf = vcvtq_f32_s32(neon_hsum4_s16x8(d0, d1, d2, d3));
        const float32x4_t vs = neon_sanitize_f32x4(vld1q_f32(sc_b));
        vtot = vfmaq_f32(vtot, vmulq_f32(vf, vs), vd_w);
    }
    return vaddvq_f32(vtot);
#else
    float total = 0.0f;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const float d_w = f16_bits_to_f32_safe(blocks[b].d_f16);
        const int8_t * act_b = q8_acts + static_cast<size_t>(b) * kBlockSize;
        const float *  sc_b  = q8_scales + static_cast<size_t>(b) * 4u;
        float blk_sum = 0.0f;
        for (uint32_t g = 0; g < 4u; ++g) {
            int32_t acc = 0;
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint32_t idx = g * 32u + j;
                const uint8_t  bit = static_cast<uint8_t>(1u << (idx & 7u));
                if (blocks[b].pos_mask[idx >> 3] & bit) acc += act_b[idx];
                if (blocks[b].neg_mask[idx >> 3] & bit) acc -= act_b[idx];
            }
            blk_sum += static_cast<float>(acc) * sanitize_f32(sc_b[g]);
        }
        total += d_w * blk_sum;
    }
    return total;
#endif
}

// Batched N=4 multiply-free ARM64 NEON BITCOS dual-bitmap dot product:
// expands pos/neg weight bitmaps once per sub-block and reuses them across 4 tokens (MTP/speculative batch)
// using register-only vpaddq_s32 reductions and 4 live float32x4_t accumulators (zero stack spills).
inline void vec_dot_bitcos_dual_q8_0_x4(
    const bitcos_block128_dual * blocks,
    uint32_t                     n_blocks,
    const int8_t * const         q8_acts[4],
    const float * const          q8_scales[4],
    float                        out[4]
) {
    if (!out) return;
    out[0] = out[1] = out[2] = out[3] = 0.0f;
    if (!blocks || n_blocks == 0 || !q8_acts || !q8_scales) {
        return;
    }
    for (uint32_t t = 0; t < 4u; ++t) {
        if (!q8_acts[t] || !q8_scales[t]) {
            return;
        }
    }

#if defined(__ARM_NEON) && defined(__aarch64__)
    static const uint8_t kIdx0[16] = { 0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1 };
    static const uint8_t kIdx1[16] = { 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3 };
    static const uint8_t kBit[16]  = { 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128 };

    const uint8x16_t vidx0 = vld1q_u8(kIdx0);
    const uint8x16_t vidx1 = vld1q_u8(kIdx1);
    const uint8x16_t vstep = vdupq_n_u8(4);
    const uint8x16_t vbit  = vld1q_u8(kBit);

    const int8_t * a0p = q8_acts[0];
    const int8_t * a1p = q8_acts[1];
    const int8_t * a2p = q8_acts[2];
    const int8_t * a3p = q8_acts[3];
    const float *  s0p = q8_scales[0];
    const float *  s1p = q8_scales[1];
    const float *  s2p = q8_scales[2];
    const float *  s3p = q8_scales[3];

    // Lane t holds token t's running sum (4 tokens in 1 float32x4_t -> ~15 live NEON regs, zero spills)
    float32x4_t vtot = vdupq_n_f32(0.0f);

    for (uint32_t b = 0; b < n_blocks; ++b) {
        const float32x4_t vd_w = vdupq_n_f32(f16_bits_to_f32_safe(blocks[b].d_f16));
        const uint8x16_t  vpm  = vld1q_u8(blocks[b].pos_mask);
        const uint8x16_t  vnm  = vld1q_u8(blocks[b].neg_mask);
        const size_t act_off   = static_cast<size_t>(b) * kBlockSize;
        const size_t sc_off    = static_cast<size_t>(b) * 4u;

        // Transpose the 4x4 activation scales once per block (4 tokens x 4 sub-blocks -> 4 vectors by g)
        const float32x4_t sc_t0 = neon_sanitize_f32x4(vld1q_f32(s0p + sc_off));
        const float32x4_t sc_t1 = neon_sanitize_f32x4(vld1q_f32(s1p + sc_off));
        const float32x4_t sc_t2 = neon_sanitize_f32x4(vld1q_f32(s2p + sc_off));
        const float32x4_t sc_t3 = neon_sanitize_f32x4(vld1q_f32(s3p + sc_off));
        const float32x4_t tr01_lo = vtrn1q_f32(sc_t0, sc_t1);
        const float32x4_t tr01_hi = vtrn2q_f32(sc_t0, sc_t1);
        const float32x4_t tr23_lo = vtrn1q_f32(sc_t2, sc_t3);
        const float32x4_t tr23_hi = vtrn2q_f32(sc_t2, sc_t3);
        const float32x4_t sc_g[4] = {
            vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(tr01_lo), vreinterpretq_f64_f32(tr23_lo))),
            vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(tr01_hi), vreinterpretq_f64_f32(tr23_hi))),
            vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(tr01_lo), vreinterpretq_f64_f32(tr23_lo))),
            vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(tr01_hi), vreinterpretq_f64_f32(tr23_hi))),
        };

        float32x4_t blk_acc = vdupq_n_f32(0.0f);
        uint8x16_t  sh0     = vidx0;
        uint8x16_t  sh1     = vidx1;

        for (uint32_t g = 0; g < 4u; ++g) {
            const int8x16_t pm0 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(vpm, sh0), vbit));
            const int8x16_t nm0 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(vnm, sh0), vbit));
            const int8x16_t pm1 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(vpm, sh1), vbit));
            const int8x16_t nm1 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(vnm, sh1), vbit));
            sh0 = vaddq_u8(sh0, vstep);
            sh1 = vaddq_u8(sh1, vstep);

            const size_t o = act_off + g * 32u;
            auto apply_tok = [&](const int8_t * ap) -> int16x8_t {
                const int8x16_t x0 = vld1q_s8(ap + o +  0u);
                const int8x16_t x1 = vld1q_s8(ap + o + 16u);
                const int16x8_t ps = vpadalq_s8(vpaddlq_s8(vandq_s8(x0, pm0)), vandq_s8(x1, pm1));
                const int16x8_t ns = vpadalq_s8(vpaddlq_s8(vandq_s8(x0, nm0)), vandq_s8(x1, nm1));
                return vsubq_s16(ps, ns);
            };
            const int16x8_t d0 = apply_tok(a0p);
            const int16x8_t d1 = apply_tok(a1p);
            const int16x8_t d2 = apply_tok(a2p);
            const int16x8_t d3 = apply_tok(a3p);

            // Reduce across tokens [t0, t1, t2, t3] in one 3-op NEON tree and FMA with transposed scales
            const float32x4_t vf = vcvtq_f32_s32(neon_hsum4_s16x8(d0, d1, d2, d3));
            blk_acc = vfmaq_f32(blk_acc, vf, sc_g[g]);
        }
        vtot = vfmaq_f32(vtot, blk_acc, vd_w);
    }
    vst1q_f32(out, vtot);
#else
    for (uint32_t t = 0; t < 4u; ++t) {
        out[t] = vec_dot_bitcos_dual_q8_0(blocks, n_blocks, q8_acts[t], q8_scales[t]);
    }
#endif
}

} // namespace htp_bitcos
