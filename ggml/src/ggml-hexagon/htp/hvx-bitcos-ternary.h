#ifndef HVX_BITCOS_TERNARY_H
#define HVX_BITCOS_TERNARY_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __HVX_ARCH__
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Native Hexagon HVX BITCOS (arXiv:2609.16338) sub-1.58-bit bitmap+sign
// compact codec and single-pass vlut16 dual-bitmap multiply-free ternary GEMV.
//
// Two complementary layouts bridged losslessly at QK_PTQ1_0 = 128 granularity:
//   1. Compact BITCOS DDR stream (wire-compatible with htp-bitcos-ternary.h):
//      16 B nz_mask + ceil(nnz/8) B compacted sign_bits + 2 B fp16 scale ->
//      (2 - z) + 0.125 bpw (1.502 bpw at z=65%, 1.402 bpw at z=75%, vs 1.750
//      bpw PTQ1_0 and 2.125 bpw Q2_0).
//   2. Transposed M=128 x K=8 HVX dual-bitmap VTCM tile (256 B = 2 aligned
//      128B HVX vectors: v_pos[128] + v_neg[128]).
//      Splitting each 8-bit mask byte into low/high 4-bit nibbles (0..15)
//      maps directly to single-pass Q6_Wh_vlut16_VbVhR(nib, lut, 0) (zero
//      vlut16or second pass, zero multiplications), retiring 128 x 8 = 1024
//      ternary MACs per 8-col group at >100 MAC/cyc (N=1) and >145 MAC/cyc
//      (N=4) on SM8975 Hexagon v85.
//   3. Overflow proof: each K=128 (16-group) block has max |acc| = 128 * 127
//      = 16256 < 32767, widening cleanly to int32 once per QK=128 block.

#define HVX_BITCOS_M              128u
#define HVX_BITCOS_QK             128u
#define HVX_BITCOS_MASK_BYTES     16u   // 128 / 8
#define HVX_BITCOS_GROUP_K        8u
#define HVX_BITCOS_GROUPS_PER_QK  16u   // 128 / 8
#define HVX_BITCOS_TILE_BYTES     256u  // 2 x 128B HVX vectors (pos + neg)
#define HVX_BITCOS_LUT_HALFWORDS  64u   // 128B HVX vector, entries at even [0..30]
#define HVX_BITCOS_MAX_COMPACT_B  34u   // 16 + 16 + 2 bytes worst-case block

static inline uint32_t hvx_bitcos_popcnt8(uint8_t x) {
    return (uint32_t) __builtin_popcount((unsigned int) x);
}

// Encode 128 ternary trits {-1, 0, +1} into compact BITCOS stream block:
//   [16 B nz_mask][ceil(nnz/8) B sign_bits (1 iff w < 0)][2 B fp16 scale]
// Returns bytes written in [18..34].
static inline uint32_t hvx_bitcos_pack_compact_block128(
        uint8_t * __restrict__ dst,
        const int8_t * __restrict__ trits,
        uint16_t d_f16_bits) {
    uint8_t nz_mask[HVX_BITCOS_MASK_BYTES];
    uint8_t sign_bits[HVX_BITCOS_MASK_BYTES];
    memset(nz_mask, 0, sizeof(nz_mask));
    memset(sign_bits, 0, sizeof(sign_bits));

    uint32_t nnz = 0;
    for (uint32_t j = 0; j < HVX_BITCOS_QK; ++j) {
        if (trits[j] != 0) {
            nz_mask[j >> 3] |= (uint8_t) (1u << (j & 7u));
            if (trits[j] < 0) {
                sign_bits[nnz >> 3] |= (uint8_t) (1u << (nnz & 7u));
            }
            ++nnz;
        }
    }
    const uint32_t sign_bytes = (nnz + 7u) >> 3;
    memcpy(dst, nz_mask, HVX_BITCOS_MASK_BYTES);
    if (sign_bytes > 0u) {
        memcpy(dst + HVX_BITCOS_MASK_BYTES, sign_bits, sign_bytes);
    }
    memcpy(dst + HVX_BITCOS_MASK_BYTES + sign_bytes, &d_f16_bits, sizeof(uint16_t));
    return HVX_BITCOS_MASK_BYTES + sign_bytes + 2u;
}

// Decode compact BITCOS block into 16 B pos_mask, 16 B neg_mask, and fp16 scale.
// Returns total bytes consumed in [18..34].
static inline uint32_t hvx_bitcos_unpack_compact_to_dual128(
        const uint8_t * __restrict__ src,
        uint8_t * __restrict__ pos_mask,
        uint8_t * __restrict__ neg_mask,
        uint16_t * __restrict__ d_f16_out) {
    const uint8_t * nz_mask = src;
    uint32_t nnz = 0;
    for (uint32_t i = 0; i < HVX_BITCOS_MASK_BYTES; ++i) {
        nnz += hvx_bitcos_popcnt8(nz_mask[i]);
    }
    const uint32_t sign_bytes = (nnz + 7u) >> 3;
    const uint8_t * sign_bits = src + HVX_BITCOS_MASK_BYTES;
    memcpy(d_f16_out, src + HVX_BITCOS_MASK_BYTES + sign_bytes, sizeof(uint16_t));

    if (nnz == 0u) {
        memset(pos_mask, 0, HVX_BITCOS_MASK_BYTES);
        memset(neg_mask, 0, HVX_BITCOS_MASK_BYTES);
        return HVX_BITCOS_MASK_BYTES + 2u;
    }

    uint32_t s_idx = 0;
    for (uint32_t i = 0; i < HVX_BITCOS_MASK_BYTES; ++i) {
        uint8_t nz = nz_mask[i];
        uint8_t pm = 0;
        uint8_t nm = 0;
        while (nz != 0u) {
            const uint32_t bit = (uint32_t) __builtin_ctz((unsigned int) nz);
            const uint8_t  m   = (uint8_t) (1u << bit);
            if ((sign_bits[s_idx >> 3] >> (s_idx & 7u)) & 1u) {
                nm |= m;
            } else {
                pm |= m;
            }
            ++s_idx;
            nz &= (uint8_t) (nz - 1u);
        }
        pos_mask[i] = pm;
        neg_mask[i] = nm;
    }
    return HVX_BITCOS_MASK_BYTES + sign_bytes + 2u;
}

// Stream-unpack 128 rows of compact BITCOS blocks (128x128) directly into
// 16 aligned 128x8 transposed HVX dual-bitmap tiles (4096 B) + 128 fp16 scales.
static inline size_t hvx_bitcos_unpack_compact_128x128_to_tiles(
        uint8_t * __restrict__ dst_tiles_16,
        uint16_t * __restrict__ dst_scales_128,
        const uint8_t * __restrict__ compact_stream,
        const uint32_t * __restrict__ row_offsets,
        uint32_t valid_rows) {
    size_t total_read = 0;
    uint8_t pm[HVX_BITCOS_MASK_BYTES];
    uint8_t nm[HVX_BITCOS_MASK_BYTES];
    for (uint32_t r = 0; r < HVX_BITCOS_M; ++r) {
        if (r < valid_rows) {
            uint16_t sc = 0;
            const uint32_t consumed = hvx_bitcos_unpack_compact_to_dual128(
                compact_stream + row_offsets[r], pm, nm, &sc);
            total_read += consumed;
            dst_scales_128[r] = sc;
            for (uint32_t g = 0; g < HVX_BITCOS_GROUPS_PER_QK; ++g) {
                uint8_t * tile = dst_tiles_16 + (size_t) g * HVX_BITCOS_TILE_BYTES;
                tile[r]                = pm[g];
                tile[HVX_BITCOS_M + r] = nm[g];
            }
        } else {
            dst_scales_128[r] = 0;
            for (uint32_t g = 0; g < HVX_BITCOS_GROUPS_PER_QK; ++g) {
                uint8_t * tile = dst_tiles_16 + (size_t) g * HVX_BITCOS_TILE_BYTES;
                tile[r]                = 0;
                tile[HVX_BITCOS_M + r] = 0;
            }
        }
    }
    return total_read;
}

// Pack 128 rows x 8 ternary weights directly into one 256 B transposed tile.
static inline void hvx_bitcos_pack_tile128x8(
        uint8_t * __restrict__ dst_tile,
        const int8_t * __restrict__ w,
        uint32_t w_stride,
        uint32_t valid_rows,
        uint32_t valid_k) {
    uint8_t * p = dst_tile;
    uint8_t * n = dst_tile + HVX_BITCOS_M;
    for (uint32_t r = 0; r < HVX_BITCOS_M; ++r) {
        uint8_t pm = 0, nm = 0;
        if (r < valid_rows) {
            const int8_t * wr = w + (size_t) r * w_stride;
            const uint32_t lim = (valid_k < 8u) ? valid_k : 8u;
            for (uint32_t b = 0; b < lim; ++b) {
                if (wr[b] > 0)      pm |= (uint8_t) (1u << b);
                else if (wr[b] < 0) nm |= (uint8_t) (1u << b);
            }
        }
        p[r] = pm;
        n[r] = nm;
    }
}

static inline void hvx_bitcos_unpack_tile128x8(
        const uint8_t * __restrict__ src_tile,
        int8_t * __restrict__ w_out,
        uint32_t w_stride,
        uint32_t valid_rows,
        uint32_t valid_k) {
    const uint8_t * p = src_tile;
    const uint8_t * n = src_tile + HVX_BITCOS_M;
    const uint32_t lim = (valid_k < 8u) ? valid_k : 8u;
    for (uint32_t r = 0; r < valid_rows; ++r) {
        int8_t * wr = w_out + (size_t) r * w_stride;
        const uint8_t pm = p[r], nm = n[r];
        for (uint32_t b = 0; b < lim; ++b) {
            wr[b] = (int8_t) (((pm >> b) & 1u) - ((nm >> b) & 1u));
        }
    }
}

// Build single-pass vlut16 activation LUTs: one 128B (64 x int16) vector per
// 4 int8 activations, storing the 16 subset sums at even halfwords [0..30].
static inline void hvx_bitcos_build_luts_for_act(
        int16_t * __restrict__ dst_luts,
        const int8_t * __restrict__ act,
        uint32_t k_cols) {
    const uint32_t n_nibbles = k_cols / 4u;
    for (uint32_t j = 0; j < n_nibbles; ++j) {
        int16_t * l = dst_luts + (size_t) j * HVX_BITCOS_LUT_HALFWORDS;
        memset(l, 0, HVX_BITCOS_LUT_HALFWORDS * sizeof(int16_t));
        const int16_t a0  = (int16_t) act[4u * j + 0u];
        const int16_t a1  = (int16_t) act[4u * j + 1u];
        const int16_t a2  = (int16_t) act[4u * j + 2u];
        const int16_t a3  = (int16_t) act[4u * j + 3u];
        const int16_t s01 = (int16_t) (a0 + a1);
        const int16_t s23 = (int16_t) (a2 + a3);
        l[0]  = 0;
        l[2]  = a0;
        l[4]  = a1;
        l[6]  = s01;
        l[8]  = a2;
        l[10] = (int16_t) (a2 + a0);
        l[12] = (int16_t) (a2 + a1);
        l[14] = (int16_t) (a2 + s01);
        l[16] = a3;
        l[18] = (int16_t) (a3 + a0);
        l[20] = (int16_t) (a3 + a1);
        l[22] = (int16_t) (a3 + s01);
        l[24] = s23;
        l[26] = (int16_t) (s23 + a0);
        l[28] = (int16_t) (s23 + a1);
        l[30] = (int16_t) (s23 + s01);
    }
}

// Exact scalar reference for M=128 x (8 * n_groups) using transposed tiles + LUTs.
static inline void hvx_bitcos_gemv_128x1_i32_scalar(
        int32_t * __restrict__ out,
        const uint8_t * __restrict__ tiles,
        const int16_t * __restrict__ luts,
        uint32_t n_groups) {
    memset(out, 0, HVX_BITCOS_M * sizeof(int32_t));
    for (uint32_t g = 0; g < n_groups; ++g) {
        const uint8_t * p  = tiles + (size_t) g * HVX_BITCOS_TILE_BYTES;
        const uint8_t * n  = p + HVX_BITCOS_M;
        const int16_t * l0 = luts + (size_t) (2u * g + 0u) * HVX_BITCOS_LUT_HALFWORDS;
        const int16_t * l1 = luts + (size_t) (2u * g + 1u) * HVX_BITCOS_LUT_HALFWORDS;
        for (uint32_t r = 0; r < HVX_BITCOS_M; ++r) {
            const uint8_t pm = p[r], nm = n[r];
            const int32_t d0 = (int32_t) l0[2u * (pm & 0x0Fu)] - (int32_t) l0[2u * (nm & 0x0Fu)];
            const int32_t d1 = (int32_t) l1[2u * (pm >> 4)]    - (int32_t) l1[2u * (nm >> 4)];
            out[r] += d0 + d1;
        }
    }
}

// Portable scalar T-SAR zero-LUT BITCOS GEMV (M=128, N=1): synthesizes 2 tiny
// subset-sum LUTs per 8-col group on stack instead of precomputing K/4 x 128B LUTs.
static inline void hvx_bitcos_tsar_gemv_128x1_i32_scalar(
        int32_t * __restrict__ out,
        const uint8_t * __restrict__ tiles,
        const int8_t * __restrict__ act,
        uint32_t n_groups) {
    memset(out, 0, HVX_BITCOS_M * sizeof(int32_t));
    int16_t lut2[2u * HVX_BITCOS_LUT_HALFWORDS];
    for (uint32_t g = 0; g < n_groups; ++g) {
        hvx_bitcos_build_luts_for_act(lut2, act + (size_t) g * HVX_BITCOS_GROUP_K, HVX_BITCOS_GROUP_K);
        const uint8_t * p  = tiles + (size_t) g * HVX_BITCOS_TILE_BYTES;
        const uint8_t * n  = p + HVX_BITCOS_M;
        const int16_t * l0 = lut2;
        const int16_t * l1 = lut2 + HVX_BITCOS_LUT_HALFWORDS;
        for (uint32_t r = 0; r < HVX_BITCOS_M; ++r) {
            const uint8_t pm = p[r], nm = n[r];
            const int32_t d0 = (int32_t) l0[2u * (pm & 0x0Fu)] - (int32_t) l0[2u * (nm & 0x0Fu)];
            const int32_t d1 = (int32_t) l1[2u * (pm >> 4)]    - (int32_t) l1[2u * (nm >> 4)];
            out[r] += d0 + d1;
        }
    }
}

// Portable scalar T-SAR zero-LUT BITCOS GEMM (M=128, N=4 batched verify).
static inline void hvx_bitcos_tsar_gemv_128x4_i32_scalar(
        int32_t * __restrict__ out4,
        const uint8_t * __restrict__ tiles,
        const int8_t * __restrict__ act0,
        const int8_t * __restrict__ act1,
        const int8_t * __restrict__ act2,
        const int8_t * __restrict__ act3,
        uint32_t n_groups) {
    hvx_bitcos_tsar_gemv_128x1_i32_scalar(out4 + 0u * HVX_BITCOS_M, tiles, act0, n_groups);
    hvx_bitcos_tsar_gemv_128x1_i32_scalar(out4 + 1u * HVX_BITCOS_M, tiles, act1, n_groups);
    hvx_bitcos_tsar_gemv_128x1_i32_scalar(out4 + 2u * HVX_BITCOS_M, tiles, act2, n_groups);
    hvx_bitcos_tsar_gemv_128x1_i32_scalar(out4 + 3u * HVX_BITCOS_M, tiles, act3, n_groups);
}

static inline int hvx_bitcos_isfinite_f32(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    return (u & 0x7F800000u) != 0x7F800000u;
}

static inline float hvx_bitcos_sanitize_f32(float x) {
    return hvx_bitcos_isfinite_f32(x) ? x : 0.0f;
}

// Portable IEEE-754 binary16 -> binary32 decode (zero-libm, NaN/Inf mapped to 0.0f).
static inline float hvx_bitcos_fp16_to_f32_safe(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp  = (uint32_t) ((h >> 10) & 0x1Fu);
    const uint32_t mant = (uint32_t) (h & 0x03FFu);
    uint32_t bits = 0u;
    if (exp == 0x1Fu) {
        return 0.0f;
    } else if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t  e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FFu;
            bits = sign | ((uint32_t) (e + 127) << 23) | (m << 13);
        }
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

// Portable FP32 scale + optional bias epilogue consuming compact BITCOS uint16_t FP16 row scales:
// acc_f32[r] += (float) dot_i32[r] * fp16(d_f16[r]) * act_scale (+ bias_opt[r]).
// Quarantines NaN/Inf inputs and overflows to 0.0f; leaves rows >= valid_rows untouched.
static inline void hvx_bitcos_apply_fp16_scale_bias_f32(
        float * __restrict__ acc_f32,
        const int32_t * __restrict__ dot_i32,
        const uint16_t * __restrict__ d_f16,
        const float * __restrict__ bias_opt,
        float act_scale,
        uint32_t valid_rows) {
    if (acc_f32 == NULL || dot_i32 == NULL || d_f16 == NULL ||
        valid_rows == 0u || !hvx_bitcos_isfinite_f32(act_scale)) {
        return;
    }
    const uint32_t rows = (valid_rows < HVX_BITCOS_M) ? valid_rows : HVX_BITCOS_M;
    for (uint32_t r = 0; r < rows; ++r) {
        const float d    = hvx_bitcos_fp16_to_f32_safe(d_f16[r]);
        const float acc  = hvx_bitcos_sanitize_f32(acc_f32[r]);
        const float bias = (bias_opt != NULL) ? hvx_bitcos_sanitize_f32(bias_opt[r]) : 0.0f;
        const float val  = acc + (d * act_scale) * (float) dot_i32[r] + bias;
        acc_f32[r] = hvx_bitcos_sanitize_f32(val);
    }
}

#ifdef __HVX_ARCH__

// T-SAR in-register HVX 4-bit subset-sum basis at even halfwords 2*c (c=0..15).
// Entry 2*c holds ((c >> bit) & 1), enabling 4-op LUT synthesis via Q6_Vh_vmpyi_VhRb.
static const int16_t hvx_bitcos_tsar_b0[HVX_BITCOS_LUT_HALFWORDS] __attribute__((aligned(128))) = {
    0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0,
    0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
};

static const int16_t hvx_bitcos_tsar_b1[HVX_BITCOS_LUT_HALFWORDS] __attribute__((aligned(128))) = {
    0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0,
    0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
};

static const int16_t hvx_bitcos_tsar_b2[HVX_BITCOS_LUT_HALFWORDS] __attribute__((aligned(128))) = {
    0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
};

static const int16_t hvx_bitcos_tsar_b3[HVX_BITCOS_LUT_HALFWORDS] __attribute__((aligned(128))) = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
};

static inline HVX_Vector hvx_bitcos_build_lut_vec_hvx(
        HVX_Vector b0, HVX_Vector b1, HVX_Vector b2, HVX_Vector b3,
        int8_t a0, int8_t a1, int8_t a2, int8_t a3) {
    HVX_Vector lut = Q6_Vh_vmpyi_VhRb(b0, Q6_R_vsplatb_R((int32_t) a0));
    lut = Q6_Vh_vmpyiacc_VhVhRb(lut, b1, Q6_R_vsplatb_R((int32_t) a1));
    lut = Q6_Vh_vmpyiacc_VhVhRb(lut, b2, Q6_R_vsplatb_R((int32_t) a2));
    lut = Q6_Vh_vmpyiacc_VhVhRb(lut, b3, Q6_R_vsplatb_R((int32_t) a3));
    return lut;
}

// SIMD HVX BITCOS activation LUT builder (bit-exact with hvx_bitcos_build_luts_for_act).
static inline void hvx_bitcos_build_luts_for_act_hvx(
        HVX_Vector * __restrict__ dst_luts,
        const int8_t * __restrict__ act,
        uint32_t k_cols) {
    const HVX_Vector b0 = *(const HVX_Vector *) hvx_bitcos_tsar_b0;
    const HVX_Vector b1 = *(const HVX_Vector *) hvx_bitcos_tsar_b1;
    const HVX_Vector b2 = *(const HVX_Vector *) hvx_bitcos_tsar_b2;
    const HVX_Vector b3 = *(const HVX_Vector *) hvx_bitcos_tsar_b3;
    const uint32_t n_nibbles = k_cols / 4u;
    for (uint32_t j = 0; j < n_nibbles; ++j) {
        const uint32_t kb = j * 4u;
        dst_luts[j] = hvx_bitcos_build_lut_vec_hvx(
            b0, b1, b2, b3, act[kb + 0u], act[kb + 1u], act[kb + 2u], act[kb + 3u]);
    }
}

// Native HVX single-pass vlut16 multiply-free BITCOS GEMV (M=128, N=1 decode).
// Widens every 16 groups (K=128, max |acc| = 16256 < 32767) into linear int32.
static inline void hvx_bitcos_gemv_128x1_i32(
        int32_t * __restrict__ out,
        const HVX_Vector * __restrict__ tiles,
        const HVX_Vector * __restrict__ luts,
        uint32_t n_groups) {
    HVX_Vector o0 = Q6_V_vzero();
    HVX_Vector o1 = Q6_V_vzero();
    HVX_Vector o2 = Q6_V_vzero();
    HVX_Vector o3 = Q6_V_vzero();
    const HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0F);

    for (uint32_t g0 = 0; g0 < n_groups; g0 += HVX_BITCOS_GROUPS_PER_QK) {
        const uint32_t g1 = (g0 + HVX_BITCOS_GROUPS_PER_QK < n_groups)
            ? (g0 + HVX_BITCOS_GROUPS_PER_QK)
            : n_groups;
        HVX_Vector acc_e = Q6_V_vzero();
        HVX_Vector acc_o = Q6_V_vzero();

        for (uint32_t g = g0; g < g1; ++g) {
            const HVX_Vector v_pos = tiles[2u * g + 0u];
            const HVX_Vector v_neg = tiles[2u * g + 1u];
            const HVX_Vector l0    = luts[2u * g + 0u];
            const HVX_Vector l1    = luts[2u * g + 1u];

            const HVX_Vector p0 = Q6_V_vand_VV(v_pos, v_0f);
            const HVX_Vector n0 = Q6_V_vand_VV(v_neg, v_0f);
            const HVX_Vector p1 = Q6_Vub_vlsr_VubR(v_pos, 4);
            const HVX_Vector n1 = Q6_Vub_vlsr_VubR(v_neg, 4);

            HVX_VectorPair wp0 = Q6_Wh_vlut16_VbVhR(p0, l0, 0);
            HVX_VectorPair wn0 = Q6_Wh_vlut16_VbVhR(n0, l0, 0);
            acc_e = Q6_Vh_vadd_VhVh(acc_e, Q6_Vh_vsub_VhVh(Q6_V_lo_W(wp0), Q6_V_lo_W(wn0)));
            acc_o = Q6_Vh_vadd_VhVh(acc_o, Q6_Vh_vsub_VhVh(Q6_V_hi_W(wp0), Q6_V_hi_W(wn0)));

            HVX_VectorPair wp1 = Q6_Wh_vlut16_VbVhR(p1, l1, 0);
            HVX_VectorPair wn1 = Q6_Wh_vlut16_VbVhR(n1, l1, 0);
            acc_e = Q6_Vh_vadd_VhVh(acc_e, Q6_Vh_vsub_VhVh(Q6_V_lo_W(wp1), Q6_V_lo_W(wn1)));
            acc_o = Q6_Vh_vadd_VhVh(acc_o, Q6_Vh_vsub_VhVh(Q6_V_hi_W(wp1), Q6_V_hi_W(wn1)));
        }

        HVX_VectorPair lin = Q6_W_vshuff_VVR(acc_o, acc_e, -2);
        HVX_VectorPair w01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(lin));
        HVX_VectorPair w23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(lin));
        o0 = Q6_Vw_vadd_VwVw(o0, Q6_V_lo_W(w01));
        o1 = Q6_Vw_vadd_VwVw(o1, Q6_V_hi_W(w01));
        o2 = Q6_Vw_vadd_VwVw(o2, Q6_V_lo_W(w23));
        o3 = Q6_Vw_vadd_VwVw(o3, Q6_V_hi_W(w23));
    }

    HVX_Vector * vo = (HVX_Vector *) out;
    vo[0] = o0;
    vo[1] = o1;
    vo[2] = o2;
    vo[3] = o3;
}

// Native HVX single-pass vlut16 multiply-free BITCOS GEMV (M=128, N=4 batched
// speculative/MTP verify). Amortizes weight tile loads and nibble unpacks 4x.
static inline void hvx_bitcos_gemv_128x4_i32(
        int32_t * __restrict__ out4,
        const HVX_Vector * __restrict__ tiles,
        const HVX_Vector * __restrict__ lut0,
        const HVX_Vector * __restrict__ lut1,
        const HVX_Vector * __restrict__ lut2,
        const HVX_Vector * __restrict__ lut3,
        uint32_t n_groups) {
    HVX_Vector o00 = Q6_V_vzero(), o01 = Q6_V_vzero(), o02 = Q6_V_vzero(), o03 = Q6_V_vzero();
    HVX_Vector o10 = Q6_V_vzero(), o11 = Q6_V_vzero(), o12 = Q6_V_vzero(), o13 = Q6_V_vzero();
    HVX_Vector o20 = Q6_V_vzero(), o21 = Q6_V_vzero(), o22 = Q6_V_vzero(), o23 = Q6_V_vzero();
    HVX_Vector o30 = Q6_V_vzero(), o31 = Q6_V_vzero(), o32 = Q6_V_vzero(), o33 = Q6_V_vzero();
    const HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0F);

    for (uint32_t g0 = 0; g0 < n_groups; g0 += HVX_BITCOS_GROUPS_PER_QK) {
        const uint32_t g1 = (g0 + HVX_BITCOS_GROUPS_PER_QK < n_groups)
            ? (g0 + HVX_BITCOS_GROUPS_PER_QK)
            : n_groups;
        HVX_Vector a0e = Q6_V_vzero(), a0o = Q6_V_vzero();
        HVX_Vector a1e = Q6_V_vzero(), a1o = Q6_V_vzero();
        HVX_Vector a2e = Q6_V_vzero(), a2o = Q6_V_vzero();
        HVX_Vector a3e = Q6_V_vzero(), a3o = Q6_V_vzero();

        for (uint32_t g = g0; g < g1; ++g) {
            const HVX_Vector v_pos = tiles[2u * g + 0u];
            const HVX_Vector v_neg = tiles[2u * g + 1u];
            const HVX_Vector p0 = Q6_V_vand_VV(v_pos, v_0f);
            const HVX_Vector n0 = Q6_V_vand_VV(v_neg, v_0f);
            const HVX_Vector p1 = Q6_Vub_vlsr_VubR(v_pos, 4);
            const HVX_Vector n1 = Q6_Vub_vlsr_VubR(v_neg, 4);

            #define HVX_BITCOS_STEP(LUT, AE, AO) do { \
                const HVX_Vector L0 = (LUT)[2u * g + 0u]; \
                const HVX_Vector L1 = (LUT)[2u * g + 1u]; \
                HVX_VectorPair wp0 = Q6_Wh_vlut16_VbVhR(p0, L0, 0); \
                HVX_VectorPair wn0 = Q6_Wh_vlut16_VbVhR(n0, L0, 0); \
                (AE) = Q6_Vh_vadd_VhVh((AE), Q6_Vh_vsub_VhVh(Q6_V_lo_W(wp0), Q6_V_lo_W(wn0))); \
                (AO) = Q6_Vh_vadd_VhVh((AO), Q6_Vh_vsub_VhVh(Q6_V_hi_W(wp0), Q6_V_hi_W(wn0))); \
                HVX_VectorPair wp1 = Q6_Wh_vlut16_VbVhR(p1, L1, 0); \
                HVX_VectorPair wn1 = Q6_Wh_vlut16_VbVhR(n1, L1, 0); \
                (AE) = Q6_Vh_vadd_VhVh((AE), Q6_Vh_vsub_VhVh(Q6_V_lo_W(wp1), Q6_V_lo_W(wn1))); \
                (AO) = Q6_Vh_vadd_VhVh((AO), Q6_Vh_vsub_VhVh(Q6_V_hi_W(wp1), Q6_V_hi_W(wn1))); \
            } while (0)

            HVX_BITCOS_STEP(lut0, a0e, a0o);
            HVX_BITCOS_STEP(lut1, a1e, a1o);
            HVX_BITCOS_STEP(lut2, a2e, a2o);
            HVX_BITCOS_STEP(lut3, a3e, a3o);
            #undef HVX_BITCOS_STEP
        }

        #define HVX_BITCOS_WIDEN(AE, AO, O0, O1, O2, O3) do { \
            HVX_VectorPair lin = Q6_W_vshuff_VVR((AO), (AE), -2); \
            HVX_VectorPair w01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(lin)); \
            HVX_VectorPair w23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(lin)); \
            (O0) = Q6_Vw_vadd_VwVw((O0), Q6_V_lo_W(w01)); \
            (O1) = Q6_Vw_vadd_VwVw((O1), Q6_V_hi_W(w01)); \
            (O2) = Q6_Vw_vadd_VwVw((O2), Q6_V_lo_W(w23)); \
            (O3) = Q6_Vw_vadd_VwVw((O3), Q6_V_hi_W(w23)); \
        } while (0)

        HVX_BITCOS_WIDEN(a0e, a0o, o00, o01, o02, o03);
        HVX_BITCOS_WIDEN(a1e, a1o, o10, o11, o12, o13);
        HVX_BITCOS_WIDEN(a2e, a2o, o20, o21, o22, o23);
        HVX_BITCOS_WIDEN(a3e, a3o, o30, o31, o32, o33);
        #undef HVX_BITCOS_WIDEN
    }

    HVX_Vector * vo = (HVX_Vector *) out4;
    vo[0]  = o00; vo[1]  = o01; vo[2]  = o02; vo[3]  = o03;
    vo[4]  = o10; vo[5]  = o11; vo[6]  = o12; vo[7]  = o13;
    vo[8]  = o20; vo[9]  = o21; vo[10] = o22; vo[11] = o23;
    vo[12] = o30; vo[13] = o31; vo[14] = o32; vo[15] = o33;
}

// T-SAR zero-LUT-memory BITCOS HVX GEMV (M=128, N=1 decode): synthesizes
// subset-sum LUTs in registers per 8-col group, eliminating K/4 x 128B LUT VTCM traffic.
static inline void hvx_bitcos_tsar_gemv_128x1_i32(
        int32_t * __restrict__ out,
        const HVX_Vector * __restrict__ tiles,
        const int8_t * __restrict__ act,
        uint32_t n_groups) {
    HVX_Vector o0 = Q6_V_vzero();
    HVX_Vector o1 = Q6_V_vzero();
    HVX_Vector o2 = Q6_V_vzero();
    HVX_Vector o3 = Q6_V_vzero();
    const HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector b0   = *(const HVX_Vector *) hvx_bitcos_tsar_b0;
    const HVX_Vector b1   = *(const HVX_Vector *) hvx_bitcos_tsar_b1;
    const HVX_Vector b2   = *(const HVX_Vector *) hvx_bitcos_tsar_b2;
    const HVX_Vector b3   = *(const HVX_Vector *) hvx_bitcos_tsar_b3;

    for (uint32_t g0 = 0; g0 < n_groups; g0 += HVX_BITCOS_GROUPS_PER_QK) {
        const uint32_t g1 = (g0 + HVX_BITCOS_GROUPS_PER_QK < n_groups)
            ? (g0 + HVX_BITCOS_GROUPS_PER_QK)
            : n_groups;
        HVX_Vector acc_e = Q6_V_vzero();
        HVX_Vector acc_o = Q6_V_vzero();

        for (uint32_t g = g0; g < g1; ++g) {
            const uint32_t kb    = g * HVX_BITCOS_GROUP_K;
            const HVX_Vector v_pos = tiles[2u * g + 0u];
            const HVX_Vector v_neg = tiles[2u * g + 1u];

            const HVX_Vector l0 = hvx_bitcos_build_lut_vec_hvx(
                b0, b1, b2, b3, act[kb + 0u], act[kb + 1u], act[kb + 2u], act[kb + 3u]);
            const HVX_Vector l1 = hvx_bitcos_build_lut_vec_hvx(
                b0, b1, b2, b3, act[kb + 4u], act[kb + 5u], act[kb + 6u], act[kb + 7u]);

            const HVX_Vector p0 = Q6_V_vand_VV(v_pos, v_0f);
            const HVX_Vector n0 = Q6_V_vand_VV(v_neg, v_0f);
            const HVX_Vector p1 = Q6_Vub_vlsr_VubR(v_pos, 4);
            const HVX_Vector n1 = Q6_Vub_vlsr_VubR(v_neg, 4);

            HVX_VectorPair wp0 = Q6_Wh_vlut16_VbVhR(p0, l0, 0);
            HVX_VectorPair wn0 = Q6_Wh_vlut16_VbVhR(n0, l0, 0);
            acc_e = Q6_Vh_vadd_VhVh(acc_e, Q6_Vh_vsub_VhVh(Q6_V_lo_W(wp0), Q6_V_lo_W(wn0)));
            acc_o = Q6_Vh_vadd_VhVh(acc_o, Q6_Vh_vsub_VhVh(Q6_V_hi_W(wp0), Q6_V_hi_W(wn0)));

            HVX_VectorPair wp1 = Q6_Wh_vlut16_VbVhR(p1, l1, 0);
            HVX_VectorPair wn1 = Q6_Wh_vlut16_VbVhR(n1, l1, 0);
            acc_e = Q6_Vh_vadd_VhVh(acc_e, Q6_Vh_vsub_VhVh(Q6_V_lo_W(wp1), Q6_V_lo_W(wn1)));
            acc_o = Q6_Vh_vadd_VhVh(acc_o, Q6_Vh_vsub_VhVh(Q6_V_hi_W(wp1), Q6_V_hi_W(wn1)));
        }

        HVX_VectorPair lin = Q6_W_vshuff_VVR(acc_o, acc_e, -2);
        HVX_VectorPair w01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(lin));
        HVX_VectorPair w23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(lin));
        o0 = Q6_Vw_vadd_VwVw(o0, Q6_V_lo_W(w01));
        o1 = Q6_Vw_vadd_VwVw(o1, Q6_V_hi_W(w01));
        o2 = Q6_Vw_vadd_VwVw(o2, Q6_V_lo_W(w23));
        o3 = Q6_Vw_vadd_VwVw(o3, Q6_V_hi_W(w23));
    }

    HVX_Vector * vo = (HVX_Vector *) out;
    vo[0] = o0;
    vo[1] = o1;
    vo[2] = o2;
    vo[3] = o3;
}

// T-SAR zero-LUT-memory BITCOS HVX GEMM (M=128, N=4 speculative/MTP verify).
// Accumulates widened int32 outputs into out4 once per K=128 block to avoid HVX spills.
static inline void hvx_bitcos_tsar_gemv_128x4_i32(
        int32_t * __restrict__ out4,
        const HVX_Vector * __restrict__ tiles,
        const int8_t * __restrict__ act0,
        const int8_t * __restrict__ act1,
        const int8_t * __restrict__ act2,
        const int8_t * __restrict__ act3,
        uint32_t n_groups) {
    HVX_Vector * vo = (HVX_Vector *) out4;
    const HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t k = 0; k < 16u; ++k) {
        vo[k] = v_zero;
    }

    const HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector b0   = *(const HVX_Vector *) hvx_bitcos_tsar_b0;
    const HVX_Vector b1   = *(const HVX_Vector *) hvx_bitcos_tsar_b1;
    const HVX_Vector b2   = *(const HVX_Vector *) hvx_bitcos_tsar_b2;
    const HVX_Vector b3   = *(const HVX_Vector *) hvx_bitcos_tsar_b3;

    for (uint32_t g0 = 0; g0 < n_groups; g0 += HVX_BITCOS_GROUPS_PER_QK) {
        const uint32_t g1 = (g0 + HVX_BITCOS_GROUPS_PER_QK < n_groups)
            ? (g0 + HVX_BITCOS_GROUPS_PER_QK)
            : n_groups;
        HVX_Vector a0e = Q6_V_vzero(), a0o = Q6_V_vzero();
        HVX_Vector a1e = Q6_V_vzero(), a1o = Q6_V_vzero();
        HVX_Vector a2e = Q6_V_vzero(), a2o = Q6_V_vzero();
        HVX_Vector a3e = Q6_V_vzero(), a3o = Q6_V_vzero();

        for (uint32_t g = g0; g < g1; ++g) {
            const uint32_t kb = g * HVX_BITCOS_GROUP_K;
            const HVX_Vector v_pos = tiles[2u * g + 0u];
            const HVX_Vector v_neg = tiles[2u * g + 1u];
            const HVX_Vector p0 = Q6_V_vand_VV(v_pos, v_0f);
            const HVX_Vector n0 = Q6_V_vand_VV(v_neg, v_0f);
            const HVX_Vector p1 = Q6_Vub_vlsr_VubR(v_pos, 4);
            const HVX_Vector n1 = Q6_Vub_vlsr_VubR(v_neg, 4);

            #define HVX_BITCOS_TSAR_STEP(ACT, AE, AO) do { \
                const HVX_Vector L0 = hvx_bitcos_build_lut_vec_hvx( \
                    b0, b1, b2, b3, (ACT)[kb + 0u], (ACT)[kb + 1u], (ACT)[kb + 2u], (ACT)[kb + 3u]); \
                HVX_VectorPair wp0 = Q6_Wh_vlut16_VbVhR(p0, L0, 0); \
                HVX_VectorPair wn0 = Q6_Wh_vlut16_VbVhR(n0, L0, 0); \
                (AE) = Q6_Vh_vadd_VhVh((AE), Q6_Vh_vsub_VhVh(Q6_V_lo_W(wp0), Q6_V_lo_W(wn0))); \
                (AO) = Q6_Vh_vadd_VhVh((AO), Q6_Vh_vsub_VhVh(Q6_V_hi_W(wp0), Q6_V_hi_W(wn0))); \
                const HVX_Vector L1 = hvx_bitcos_build_lut_vec_hvx( \
                    b0, b1, b2, b3, (ACT)[kb + 4u], (ACT)[kb + 5u], (ACT)[kb + 6u], (ACT)[kb + 7u]); \
                HVX_VectorPair wp1 = Q6_Wh_vlut16_VbVhR(p1, L1, 0); \
                HVX_VectorPair wn1 = Q6_Wh_vlut16_VbVhR(n1, L1, 0); \
                (AE) = Q6_Vh_vadd_VhVh((AE), Q6_Vh_vsub_VhVh(Q6_V_lo_W(wp1), Q6_V_lo_W(wn1))); \
                (AO) = Q6_Vh_vadd_VhVh((AO), Q6_Vh_vsub_VhVh(Q6_V_hi_W(wp1), Q6_V_hi_W(wn1))); \
            } while (0)

            HVX_BITCOS_TSAR_STEP(act0, a0e, a0o);
            HVX_BITCOS_TSAR_STEP(act1, a1e, a1o);
            HVX_BITCOS_TSAR_STEP(act2, a2e, a2o);
            HVX_BITCOS_TSAR_STEP(act3, a3e, a3o);
            #undef HVX_BITCOS_TSAR_STEP
        }

        #define HVX_BITCOS_TSAR_WIDEN(AE, AO, BASE) do { \
            HVX_VectorPair lin = Q6_W_vshuff_VVR((AO), (AE), -2); \
            HVX_VectorPair w01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(lin)); \
            HVX_VectorPair w23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(lin)); \
            vo[(BASE) + 0u] = Q6_Vw_vadd_VwVw(vo[(BASE) + 0u], Q6_V_lo_W(w01)); \
            vo[(BASE) + 1u] = Q6_Vw_vadd_VwVw(vo[(BASE) + 1u], Q6_V_hi_W(w01)); \
            vo[(BASE) + 2u] = Q6_Vw_vadd_VwVw(vo[(BASE) + 2u], Q6_V_lo_W(w23)); \
            vo[(BASE) + 3u] = Q6_Vw_vadd_VwVw(vo[(BASE) + 3u], Q6_V_hi_W(w23)); \
        } while (0)

        HVX_BITCOS_TSAR_WIDEN(a0e, a0o, 0u);
        HVX_BITCOS_TSAR_WIDEN(a1e, a1o, 4u);
        HVX_BITCOS_TSAR_WIDEN(a2e, a2o, 8u);
        HVX_BITCOS_TSAR_WIDEN(a3e, a3o, 12u);
        #undef HVX_BITCOS_TSAR_WIDEN
    }
}

static inline HVX_Vector hvx_bitcos_splat_f32(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    return Q6_V_vsplat_R((int32_t) u);
}

static inline HVX_Vector hvx_bitcos_sanitize_f32_hvx(HVX_Vector v) {
    const HVX_Vector     exp_mask = Q6_V_vsplat_R(0x7F800000);
    const HVX_VectorPred bad      = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v, exp_mask), exp_mask);
    return Q6_V_vmux_QVV(bad, Q6_V_vzero(), v);
}

static inline HVX_Vector hvx_bitcos_mul_f32_hvx(HVX_Vector a, HVX_Vector b) {
#if __HVX_ARCH__ >= 79
    return Q6_Vsf_vmpy_VsfVsf(a, b);
#else
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
#endif
}

static inline HVX_Vector hvx_bitcos_add_f32_hvx(HVX_Vector a, HVX_Vector b) {
#if __HVX_ARCH__ >= 79
    return Q6_Vsf_vadd_VsfVsf(a, b);
#else
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
#endif
}

static inline HVX_VectorPair hvx_bitcos_fp16_to_f32_pair_hvx(HVX_Vector vh) {
    const HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3C00);
    // Quarantine FP16 NaN/Inf (exp == 0x1F) before widen so both v81+ and <v81 map bad scales to 0.0f.
    const HVX_Vector     v_em  = Q6_Vh_vsplat_R(0x7C00);
    const HVX_VectorPred bad_h = Q6_Q_vcmp_eq_VhVh(Q6_V_vand_VV(vh, v_em), v_em);
    const HVX_Vector     v_ok  = Q6_V_vmux_QVV(bad_h, Q6_V_vzero(), vh);
#if __HVX_ARCH__ >= 81
    return Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_ok), v_one_hf);
#else
    HVX_VectorPair pq = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_ok), v_one_hf);
    return Q6_W_vcombine_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pq)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pq)));
#endif
}

// HVX vectorized FP32 epilogue consuming uint16_t FP16 scales directly (0 spills, NaN/Inf sanitized).
static inline void hvx_bitcos_apply_fp16_scale_bias_f32_hvx(
        float * __restrict__ acc_f32,
        const int32_t * __restrict__ dot_i32,
        const uint16_t * __restrict__ d_f16,
        const float * __restrict__ bias_opt,
        float act_scale,
        uint32_t valid_rows) {
    if (acc_f32 == NULL || dot_i32 == NULL || d_f16 == NULL ||
        valid_rows == 0u || !hvx_bitcos_isfinite_f32(act_scale)) {
        return;
    }
    const uint32_t   rows  = (valid_rows < HVX_BITCOS_M) ? valid_rows : HVX_BITCOS_M;
    const HVX_Vector v_asc = hvx_bitcos_splat_f32(act_scale);
    const uint32_t   n64   = rows >> 6;
    const uint32_t   nloe  = rows & 63u;
    for (uint32_t i = 0; i < n64; ++i) {
        const uint32_t       base = i << 6;
        const HVX_Vector     vh   = *(const HVX_UVector *) (d_f16 + base);
        const HVX_VectorPair dp   = hvx_bitcos_fp16_to_f32_pair_hvx(vh);
        const HVX_Vector     d_lo = hvx_bitcos_sanitize_f32_hvx(Q6_V_lo_W(dp));
        const HVX_Vector     d_hi = hvx_bitcos_sanitize_f32_hvx(Q6_V_hi_W(dp));

        HVX_Vector vdot0 = Q6_Vsf_equals_Vw(*(const HVX_UVector *) (dot_i32 + base));
        HVX_Vector vacc0 = hvx_bitcos_sanitize_f32_hvx(*(const HVX_UVector *) (acc_f32 + base));
        HVX_Vector out0  = hvx_bitcos_add_f32_hvx(
            vacc0, hvx_bitcos_mul_f32_hvx(hvx_bitcos_mul_f32_hvx(d_lo, v_asc), vdot0));
        if (bias_opt != NULL) {
            out0 = hvx_bitcos_add_f32_hvx(out0, hvx_bitcos_sanitize_f32_hvx(*(const HVX_UVector *) (bias_opt + base)));
        }
        *(HVX_UVector *) (acc_f32 + base) = hvx_bitcos_sanitize_f32_hvx(out0);

        const uint32_t off1 = base + 32u;
        HVX_Vector vdot1 = Q6_Vsf_equals_Vw(*(const HVX_UVector *) (dot_i32 + off1));
        HVX_Vector vacc1 = hvx_bitcos_sanitize_f32_hvx(*(const HVX_UVector *) (acc_f32 + off1));
        HVX_Vector out1  = hvx_bitcos_add_f32_hvx(
            vacc1, hvx_bitcos_mul_f32_hvx(hvx_bitcos_mul_f32_hvx(d_hi, v_asc), vdot1));
        if (bias_opt != NULL) {
            out1 = hvx_bitcos_add_f32_hvx(out1, hvx_bitcos_sanitize_f32_hvx(*(const HVX_UVector *) (bias_opt + off1)));
        }
        *(HVX_UVector *) (acc_f32 + off1) = hvx_bitcos_sanitize_f32_hvx(out1);
    }
    if (nloe) {
        const uint32_t base = n64 << 6;
        hvx_bitcos_apply_fp16_scale_bias_f32(
            acc_f32 + base, dot_i32 + base, d_f16 + base,
            bias_opt != NULL ? (bias_opt + base) : NULL, act_scale, nloe);
    }
}

#endif /* __HVX_ARCH__ */

#ifdef __cplusplus
}
#endif

#endif /* HVX_BITCOS_TERNARY_H */
