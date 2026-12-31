#ifndef HVX_Q2_VLUT_H
#define HVX_Q2_VLUT_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __HEXAGON_ARCH__
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Unified single-pass Q6_Wh_vlut16_VbVhR(..., 0) multiply-free GEMV for ultra-low-bit formats:
// - Q1_0 (1.000 bpw): 8 signed 1-bit weights {-1, +1} per byte = 4 weights/nibble = 1024 MACs per 128B load.
// - Q2_0 (2.000 bpw): 4 symmetric 2-bit weights {-2, -1, 0, +1} per byte = 2 weights/nibble = 512 MACs per 128B load.
// - Q2_K (2.000 bpw): 4 unsigned 2-bit codes {0, 1, 2, 3} per byte = 2 codes/nibble; dequant = d * dot - m * sum(x).
// All three formats use identical 128-row interleaved nibble storage and 16-byte int16 chunk widening:
// max |int16_acc| <= 32 * 6 * 128 = 24576 <= 32767 for all int8 activations in [-128, 127].

#define HVX_Q2_VLUT_TILE_ROWS       128u
#define HVX_Q2_VLUT_LUT_I16_STRIDE  64u
#define HVX_Q2_VLUT_ACC_CHUNK_BYTES 16u

static inline uint32_t hvx_q1_0_n_bytes_for_k(uint32_t k_cols) {
    return (k_cols + 7u) >> 3;
}

static inline uint32_t hvx_q2_n_bytes_for_k(uint32_t k_cols) {
    return (k_cols + 3u) >> 2;
}

static inline uint32_t hvx_q1_0_n_nibbles_for_k(uint32_t k_cols) {
    return hvx_q1_0_n_bytes_for_k(k_cols) * 2u;
}

static inline uint32_t hvx_q2_n_nibbles_for_k(uint32_t k_cols) {
    return hvx_q2_n_bytes_for_k(k_cols) * 2u;
}

// Pack 128 rows x k_cols of 1-bit weights {-1, +1} into [k_bytes][128] nibble-interleaved bytes.
// Bit j (0..7) in byte pk[g * 128 + r] is 1 if w[r, 8*g + j] > 0 else 0.
static inline void hvx_q1_0_pack_tile128(
        uint8_t * __restrict__ dst_pk,
        const int8_t * __restrict__ src_w,
        uint32_t valid_rows,
        uint32_t k_cols,
        uint32_t row_stride) {
    const uint32_t n_bytes = hvx_q1_0_n_bytes_for_k(k_cols);
    const uint32_t rows    = (valid_rows < HVX_Q2_VLUT_TILE_ROWS) ? valid_rows : HVX_Q2_VLUT_TILE_ROWS;
    for (uint32_t g = 0; g < n_bytes; ++g) {
        uint8_t * out_g = dst_pk + (size_t) g * HVX_Q2_VLUT_TILE_ROWS;
        const uint32_t k_base = g * 8u;
        for (uint32_t r = 0; r < rows; ++r) {
            const int8_t * wr = src_w + (size_t) r * row_stride;
            uint8_t b = 0u;
            for (uint32_t j = 0; j < 8u; ++j) {
                const uint32_t k = k_base + j;
                if (k < k_cols && wr[k] > 0) {
                    b |= (uint8_t) (1u << j);
                }
            }
            out_g[r] = b;
        }
        for (uint32_t r = rows; r < HVX_Q2_VLUT_TILE_ROWS; ++r) {
            out_g[r] = 0u;
        }
    }
}

static inline void hvx_q1_0_unpack_tile128(
        int8_t * __restrict__ dst_w,
        const uint8_t * __restrict__ src_pk,
        uint32_t valid_rows,
        uint32_t k_cols,
        uint32_t row_stride) {
    const uint32_t n_bytes = hvx_q1_0_n_bytes_for_k(k_cols);
    const uint32_t rows    = (valid_rows < HVX_Q2_VLUT_TILE_ROWS) ? valid_rows : HVX_Q2_VLUT_TILE_ROWS;
    for (uint32_t g = 0; g < n_bytes; ++g) {
        const uint8_t * in_g = src_pk + (size_t) g * HVX_Q2_VLUT_TILE_ROWS;
        const uint32_t k_base = g * 8u;
        for (uint32_t r = 0; r < rows; ++r) {
            int8_t * wr = dst_w + (size_t) r * row_stride;
            const uint8_t b = in_g[r];
            for (uint32_t j = 0; j < 8u; ++j) {
                const uint32_t k = k_base + j;
                if (k < k_cols) {
                    wr[k] = ((b >> j) & 1u) ? (int8_t) 1 : (int8_t) -1;
                }
            }
        }
    }
}

// Pack 128 rows x k_cols of 2-bit codes q in {0, 1, 2, 3} into [k_bytes][128] bytes.
// Low nibble holds (q0 | (q1 << 2)), high nibble holds (q2 | (q3 << 2)).
// For symmetric Q2_0 weights w in {-2, -1, 0, +1}, pass code q = w + 2.
// For unsigned Q2_K codes q in {0, 1, 2, 3}, pass q directly.
static inline void hvx_q2_pack_codes_tile128(
        uint8_t * __restrict__ dst_pk,
        const uint8_t * __restrict__ src_q,
        uint32_t valid_rows,
        uint32_t k_cols,
        uint32_t row_stride,
        uint8_t pad_code) {
    const uint32_t n_bytes = hvx_q2_n_bytes_for_k(k_cols);
    const uint32_t rows    = (valid_rows < HVX_Q2_VLUT_TILE_ROWS) ? valid_rows : HVX_Q2_VLUT_TILE_ROWS;
    const uint8_t  pc      = (uint8_t) (pad_code & 3u);
    const uint8_t  pad_byte = (uint8_t) (pc | (pc << 2) | (pc << 4) | (pc << 6));
    for (uint32_t g = 0; g < n_bytes; ++g) {
        uint8_t * out_g = dst_pk + (size_t) g * HVX_Q2_VLUT_TILE_ROWS;
        const uint32_t k_base = g * 4u;
        for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t * qr = src_q + (size_t) r * row_stride;
            uint8_t b = 0u;
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint32_t k = k_base + j;
                const uint8_t q  = (k < k_cols) ? (uint8_t) (qr[k] & 3u) : pc;
                b |= (uint8_t) (q << (2u * j));
            }
            out_g[r] = b;
        }
        for (uint32_t r = rows; r < HVX_Q2_VLUT_TILE_ROWS; ++r) {
            out_g[r] = pad_byte;
        }
    }
}

static inline void hvx_q2_unpack_codes_tile128(
        uint8_t * __restrict__ dst_q,
        const uint8_t * __restrict__ src_pk,
        uint32_t valid_rows,
        uint32_t k_cols,
        uint32_t row_stride) {
    const uint32_t n_bytes = hvx_q2_n_bytes_for_k(k_cols);
    const uint32_t rows    = (valid_rows < HVX_Q2_VLUT_TILE_ROWS) ? valid_rows : HVX_Q2_VLUT_TILE_ROWS;
    for (uint32_t g = 0; g < n_bytes; ++g) {
        const uint8_t * in_g = src_pk + (size_t) g * HVX_Q2_VLUT_TILE_ROWS;
        const uint32_t k_base = g * 4u;
        for (uint32_t r = 0; r < rows; ++r) {
            uint8_t * qr = dst_q + (size_t) r * row_stride;
            const uint8_t b = in_g[r];
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint32_t k = k_base + j;
                if (k < k_cols) {
                    qr[k] = (uint8_t) ((b >> (2u * j)) & 3u);
                }
            }
        }
    }
}

// Build 128-byte vlut16 halfword LUTs for Q1_0 (4 columns per nibble).
// Entries sit at even halfword indices 2*c (c in 0..15) so Q6_Wh_vlut16_VbVhR(..., 0)
// indexes directly into a single HVX vector with bank=0.
static inline void hvx_q1_0_build_lut(
        int16_t * __restrict__ dst_luts,
        const int8_t * __restrict__ act,
        uint32_t k_cols) {
    const uint32_t n_nibbles = hvx_q1_0_n_nibbles_for_k(k_cols);
    for (uint32_t j = 0; j < n_nibbles; ++j) {
        int16_t * l = dst_luts + (size_t) j * HVX_Q2_VLUT_LUT_I16_STRIDE;
        memset(l, 0, HVX_Q2_VLUT_LUT_I16_STRIDE * sizeof(int16_t));
        const uint32_t kb = j * 4u;
        const int16_t a0 = (kb + 0u < k_cols) ? (int16_t) act[kb + 0u] : 0;
        const int16_t a1 = (kb + 1u < k_cols) ? (int16_t) act[kb + 1u] : 0;
        const int16_t a2 = (kb + 2u < k_cols) ? (int16_t) act[kb + 2u] : 0;
        const int16_t a3 = (kb + 3u < k_cols) ? (int16_t) act[kb + 3u] : 0;
        const int16_t p00 = (int16_t) (-a0 - a1);
        const int16_t p01 = (int16_t) ( a0 - a1);
        const int16_t p10 = (int16_t) (-a0 + a1);
        const int16_t p11 = (int16_t) ( a0 + a1);
        const int16_t h00 = (int16_t) (-a2 - a3);
        const int16_t h01 = (int16_t) ( a2 - a3);
        const int16_t h10 = (int16_t) (-a2 + a3);
        const int16_t h11 = (int16_t) ( a2 + a3);
        l[ 0] = (int16_t) (p00 + h00); l[ 2] = (int16_t) (p01 + h00);
        l[ 4] = (int16_t) (p10 + h00); l[ 6] = (int16_t) (p11 + h00);
        l[ 8] = (int16_t) (p00 + h01); l[10] = (int16_t) (p01 + h01);
        l[12] = (int16_t) (p10 + h01); l[14] = (int16_t) (p11 + h01);
        l[16] = (int16_t) (p00 + h10); l[18] = (int16_t) (p01 + h10);
        l[20] = (int16_t) (p10 + h10); l[22] = (int16_t) (p11 + h10);
        l[24] = (int16_t) (p00 + h11); l[26] = (int16_t) (p01 + h11);
        l[28] = (int16_t) (p10 + h11); l[30] = (int16_t) (p11 + h11);
    }
}

// Build 128-byte vlut16 halfword LUTs for symmetric Q2_0 (q in {0,1,2,3} -> w = q - 2 in {-2,-1,0,+1}).
static inline void hvx_q2_0_sym_build_lut(
        int16_t * __restrict__ dst_luts,
        const int8_t * __restrict__ act,
        uint32_t k_cols) {
    const uint32_t n_nibbles = hvx_q2_n_nibbles_for_k(k_cols);
    for (uint32_t j = 0; j < n_nibbles; ++j) {
        int16_t * l = dst_luts + (size_t) j * HVX_Q2_VLUT_LUT_I16_STRIDE;
        memset(l, 0, HVX_Q2_VLUT_LUT_I16_STRIDE * sizeof(int16_t));
        const uint32_t kb = j * 2u;
        const int16_t a0 = (kb + 0u < k_cols) ? (int16_t) act[kb + 0u] : 0;
        const int16_t a1 = (kb + 1u < k_cols) ? (int16_t) act[kb + 1u] : 0;
        const int16_t t0[4] = { (int16_t) (-2 * a0), (int16_t) (-a0), 0, a0 };
        const int16_t t1[4] = { (int16_t) (-2 * a1), (int16_t) (-a1), 0, a1 };
        for (uint32_t q1 = 0; q1 < 4u; ++q1) {
            const int16_t v1 = t1[q1];
            const uint32_t base = q1 << 2;
            l[2u * (base + 0u)] = (int16_t) (t0[0] + v1);
            l[2u * (base + 1u)] = (int16_t) (t0[1] + v1);
            l[2u * (base + 2u)] = (int16_t) (t0[2] + v1);
            l[2u * (base + 3u)] = (int16_t) (t0[3] + v1);
        }
    }
}

// Build 128-byte vlut16 halfword LUTs for unsigned Q2_K codes q in {0, 1, 2, 3}.
// Also returns exact sum_k act[k] so callers apply: out[r] += a_scale * (d[r] * dot[r] - m[r] * a_sum).
static inline int32_t hvx_q2_k_u2_build_lut(
        int16_t * __restrict__ dst_luts,
        const int8_t * __restrict__ act,
        uint32_t k_cols) {
    const uint32_t n_nibbles = hvx_q2_n_nibbles_for_k(k_cols);
    int32_t act_sum = 0;
    for (uint32_t j = 0; j < n_nibbles; ++j) {
        int16_t * l = dst_luts + (size_t) j * HVX_Q2_VLUT_LUT_I16_STRIDE;
        memset(l, 0, HVX_Q2_VLUT_LUT_I16_STRIDE * sizeof(int16_t));
        const uint32_t kb = j * 2u;
        const int16_t a0 = (kb + 0u < k_cols) ? (int16_t) act[kb + 0u] : 0;
        const int16_t a1 = (kb + 1u < k_cols) ? (int16_t) act[kb + 1u] : 0;
        act_sum += (int32_t) a0 + (int32_t) a1;
        const int16_t t0[4] = { 0, a0, (int16_t) (2 * a0), (int16_t) (3 * a0) };
        const int16_t t1[4] = { 0, a1, (int16_t) (2 * a1), (int16_t) (3 * a1) };
        for (uint32_t q1 = 0; q1 < 4u; ++q1) {
            const int16_t v1 = t1[q1];
            const uint32_t base = q1 << 2;
            l[2u * (base + 0u)] = (int16_t) (t0[0] + v1);
            l[2u * (base + 1u)] = (int16_t) (t0[1] + v1);
            l[2u * (base + 2u)] = (int16_t) (t0[2] + v1);
            l[2u * (base + 3u)] = (int16_t) (t0[3] + v1);
        }
    }
    return act_sum;
}

// Portable scalar reference for the unified nibble-vlut16 128x1 GEMV (host tests & fallback).
static inline void hvx_vlut16_nibble_gemv_128x1_scalar(
        int32_t * __restrict__ out,
        const uint8_t * __restrict__ pk,
        const int16_t * __restrict__ luts,
        uint32_t n_bytes) {
    memset(out, 0, HVX_Q2_VLUT_TILE_ROWS * sizeof(int32_t));
    for (uint32_t g = 0; g < n_bytes; ++g) {
        const uint8_t * pg = pk + (size_t) g * HVX_Q2_VLUT_TILE_ROWS;
        const int16_t * l0 = luts + (size_t) (2u * g + 0u) * HVX_Q2_VLUT_LUT_I16_STRIDE;
        const int16_t * l1 = luts + (size_t) (2u * g + 1u) * HVX_Q2_VLUT_LUT_I16_STRIDE;
        for (uint32_t r = 0; r < HVX_Q2_VLUT_TILE_ROWS; ++r) {
            const uint8_t b = pg[r];
            out[r] += (int32_t) l0[2u * (b & 0x0Fu)] + (int32_t) l1[2u * (b >> 4)];
        }
    }
}

static inline void hvx_vlut16_nibble_gemv_128x4_scalar(
        int32_t * __restrict__ out4,
        const uint8_t * __restrict__ pk,
        const int16_t * __restrict__ luts0,
        const int16_t * __restrict__ luts1,
        const int16_t * __restrict__ luts2,
        const int16_t * __restrict__ luts3,
        uint32_t n_bytes) {
    hvx_vlut16_nibble_gemv_128x1_scalar(out4 + 0u * HVX_Q2_VLUT_TILE_ROWS, pk, luts0, n_bytes);
    hvx_vlut16_nibble_gemv_128x1_scalar(out4 + 1u * HVX_Q2_VLUT_TILE_ROWS, pk, luts1, n_bytes);
    hvx_vlut16_nibble_gemv_128x1_scalar(out4 + 2u * HVX_Q2_VLUT_TILE_ROWS, pk, luts2, n_bytes);
    hvx_vlut16_nibble_gemv_128x1_scalar(out4 + 3u * HVX_Q2_VLUT_TILE_ROWS, pk, luts3, n_bytes);
}

static inline int hvx_q2_vlut_isfinite_f32(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    return (u & 0x7F800000u) != 0x7F800000u;
}

static inline float hvx_q2_vlut_sanitize_scalar_f32(float x) {
    return hvx_q2_vlut_isfinite_f32(x) ? x : 0.0f;
}

static inline void hvx_q1_0_apply_scale_bias_f32(
        float * __restrict__ acc_f32,
        const int32_t * __restrict__ dot_i32,
        const float * __restrict__ d_row,
        const float * __restrict__ bias_opt,
        float act_scale,
        uint32_t valid_rows) {
    if (acc_f32 == NULL || dot_i32 == NULL || d_row == NULL || valid_rows == 0u || !hvx_q2_vlut_isfinite_f32(act_scale)) {
        return;
    }
    const uint32_t rows = (valid_rows < HVX_Q2_VLUT_TILE_ROWS) ? valid_rows : HVX_Q2_VLUT_TILE_ROWS;
    for (uint32_t r = 0; r < rows; ++r) {
        const float a   = hvx_q2_vlut_sanitize_scalar_f32(acc_f32[r]);
        const float d   = hvx_q2_vlut_sanitize_scalar_f32(d_row[r]);
        const float b   = (bias_opt != NULL) ? hvx_q2_vlut_sanitize_scalar_f32(bias_opt[r]) : 0.0f;
        const float res = a + (act_scale * d) * (float) dot_i32[r] + b;
        acc_f32[r]      = hvx_q2_vlut_sanitize_scalar_f32(res);
    }
}

static inline void hvx_q1_0_apply_scale_f32(
        float * __restrict__ acc_f32,
        const int32_t * __restrict__ dot_i32,
        const float * __restrict__ d_row,
        float act_scale,
        uint32_t valid_rows) {
    hvx_q1_0_apply_scale_bias_f32(acc_f32, dot_i32, d_row, NULL, act_scale, valid_rows);
}

static inline void hvx_q2_k_apply_scale_min_bias_f32(
        float * __restrict__ acc_f32,
        const int32_t * __restrict__ dot_i32,
        const float * __restrict__ d_row,
        const float * __restrict__ m_row,
        const float * __restrict__ bias_opt,
        float act_scale,
        int32_t act_sum,
        uint32_t valid_rows) {
    if (acc_f32 == NULL || dot_i32 == NULL || d_row == NULL || m_row == NULL ||
        valid_rows == 0u || !hvx_q2_vlut_isfinite_f32(act_scale)) {
        return;
    }
    const uint32_t rows = (valid_rows < HVX_Q2_VLUT_TILE_ROWS) ? valid_rows : HVX_Q2_VLUT_TILE_ROWS;
    const float f_sum   = (float) act_sum;
    const float neg_as  = -act_scale * f_sum;
    for (uint32_t r = 0; r < rows; ++r) {
        const float a   = hvx_q2_vlut_sanitize_scalar_f32(acc_f32[r]);
        const float d   = hvx_q2_vlut_sanitize_scalar_f32(d_row[r]);
        const float m   = hvx_q2_vlut_sanitize_scalar_f32(m_row[r]);
        const float b   = (bias_opt != NULL) ? hvx_q2_vlut_sanitize_scalar_f32(bias_opt[r]) : 0.0f;
        const float res = a + ((d * act_scale) * (float) dot_i32[r] + m * neg_as) + b;
        acc_f32[r]      = hvx_q2_vlut_sanitize_scalar_f32(res);
    }
}

static inline void hvx_q2_k_apply_scale_min_f32(
        float * __restrict__ acc_f32,
        const int32_t * __restrict__ dot_i32,
        const float * __restrict__ d_row,
        const float * __restrict__ m_row,
        float act_scale,
        int32_t act_sum,
        uint32_t valid_rows) {
    hvx_q2_k_apply_scale_min_bias_f32(acc_f32, dot_i32, d_row, m_row, NULL, act_scale, act_sum, valid_rows);
}

// Portable zero-LUT scalar T-SAR equivalents (host tests & non-Hexagon fallback).
static inline void hvx_q1_0_tsar_gemv_128x1_scalar(
        int32_t * __restrict__ out,
        const uint8_t * __restrict__ pk,
        const int8_t * __restrict__ act,
        uint32_t k_cols) {
    memset(out, 0, HVX_Q2_VLUT_TILE_ROWS * sizeof(int32_t));
    const uint32_t n_bytes = hvx_q1_0_n_bytes_for_k(k_cols);
    int16_t lut2[2u * HVX_Q2_VLUT_LUT_I16_STRIDE];
    for (uint32_t g = 0; g < n_bytes; ++g) {
        const uint32_t kb = g * 8u;
        const uint32_t rem = (kb < k_cols) ? ((k_cols - kb > 8u) ? 8u : (k_cols - kb)) : 0u;
        int8_t blk_act[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (uint32_t j = 0; j < rem; ++j) blk_act[j] = act[kb + j];
        hvx_q1_0_build_lut(lut2, blk_act, 8u);
        const uint8_t * pg = pk + (size_t) g * HVX_Q2_VLUT_TILE_ROWS;
        const int16_t * l0 = lut2;
        const int16_t * l1 = lut2 + HVX_Q2_VLUT_LUT_I16_STRIDE;
        for (uint32_t r = 0; r < HVX_Q2_VLUT_TILE_ROWS; ++r) {
            const uint8_t b = pg[r];
            out[r] += (int32_t) l0[2u * (b & 0x0Fu)] + (int32_t) l1[2u * (b >> 4)];
        }
    }
}

static inline void hvx_q2_0_tsar_gemv_128x1_scalar(
        int32_t * __restrict__ out,
        const uint8_t * __restrict__ pk,
        const int8_t * __restrict__ act,
        uint32_t k_cols) {
    memset(out, 0, HVX_Q2_VLUT_TILE_ROWS * sizeof(int32_t));
    const uint32_t n_bytes = hvx_q2_n_bytes_for_k(k_cols);
    int16_t lut2[2u * HVX_Q2_VLUT_LUT_I16_STRIDE];
    for (uint32_t g = 0; g < n_bytes; ++g) {
        const uint32_t kb = g * 4u;
        const uint32_t rem = (kb < k_cols) ? ((k_cols - kb > 4u) ? 4u : (k_cols - kb)) : 0u;
        int8_t blk_act[4] = { 0, 0, 0, 0 };
        for (uint32_t j = 0; j < rem; ++j) blk_act[j] = act[kb + j];
        hvx_q2_0_sym_build_lut(lut2, blk_act, 4u);
        const uint8_t * pg = pk + (size_t) g * HVX_Q2_VLUT_TILE_ROWS;
        const int16_t * l0 = lut2;
        const int16_t * l1 = lut2 + HVX_Q2_VLUT_LUT_I16_STRIDE;
        for (uint32_t r = 0; r < HVX_Q2_VLUT_TILE_ROWS; ++r) {
            const uint8_t b = pg[r];
            out[r] += (int32_t) l0[2u * (b & 0x0Fu)] + (int32_t) l1[2u * (b >> 4)];
        }
    }
}

static inline int32_t hvx_q2_k_tsar_gemv_128x1_scalar(
        int32_t * __restrict__ out,
        const uint8_t * __restrict__ pk,
        const int8_t * __restrict__ act,
        uint32_t k_cols) {
    memset(out, 0, HVX_Q2_VLUT_TILE_ROWS * sizeof(int32_t));
    const uint32_t n_bytes = hvx_q2_n_bytes_for_k(k_cols);
    int16_t lut2[2u * HVX_Q2_VLUT_LUT_I16_STRIDE];
    int32_t act_sum = 0;
    for (uint32_t g = 0; g < n_bytes; ++g) {
        const uint32_t kb = g * 4u;
        const uint32_t rem = (kb < k_cols) ? ((k_cols - kb > 4u) ? 4u : (k_cols - kb)) : 0u;
        int8_t blk_act[4] = { 0, 0, 0, 0 };
        for (uint32_t j = 0; j < rem; ++j) blk_act[j] = act[kb + j];
        act_sum += hvx_q2_k_u2_build_lut(lut2, blk_act, 4u);
        const uint8_t * pg = pk + (size_t) g * HVX_Q2_VLUT_TILE_ROWS;
        const int16_t * l0 = lut2;
        const int16_t * l1 = lut2 + HVX_Q2_VLUT_LUT_I16_STRIDE;
        for (uint32_t r = 0; r < HVX_Q2_VLUT_TILE_ROWS; ++r) {
            const uint8_t b = pg[r];
            out[r] += (int32_t) l0[2u * (b & 0x0Fu)] + (int32_t) l1[2u * (b >> 4)];
        }
    }
    return act_sum;
}

static inline void hvx_q1_0_tsar_gemv_128x4_scalar(
        int32_t * __restrict__ out4,
        const uint8_t * __restrict__ pk,
        const int8_t * __restrict__ act0,
        const int8_t * __restrict__ act1,
        const int8_t * __restrict__ act2,
        const int8_t * __restrict__ act3,
        uint32_t k_cols) {
    hvx_q1_0_tsar_gemv_128x1_scalar(out4 + 0u * HVX_Q2_VLUT_TILE_ROWS, pk, act0, k_cols);
    hvx_q1_0_tsar_gemv_128x1_scalar(out4 + 1u * HVX_Q2_VLUT_TILE_ROWS, pk, act1, k_cols);
    hvx_q1_0_tsar_gemv_128x1_scalar(out4 + 2u * HVX_Q2_VLUT_TILE_ROWS, pk, act2, k_cols);
    hvx_q1_0_tsar_gemv_128x1_scalar(out4 + 3u * HVX_Q2_VLUT_TILE_ROWS, pk, act3, k_cols);
}

static inline void hvx_q2_0_tsar_gemv_128x4_scalar(
        int32_t * __restrict__ out4,
        const uint8_t * __restrict__ pk,
        const int8_t * __restrict__ act0,
        const int8_t * __restrict__ act1,
        const int8_t * __restrict__ act2,
        const int8_t * __restrict__ act3,
        uint32_t k_cols) {
    hvx_q2_0_tsar_gemv_128x1_scalar(out4 + 0u * HVX_Q2_VLUT_TILE_ROWS, pk, act0, k_cols);
    hvx_q2_0_tsar_gemv_128x1_scalar(out4 + 1u * HVX_Q2_VLUT_TILE_ROWS, pk, act1, k_cols);
    hvx_q2_0_tsar_gemv_128x1_scalar(out4 + 2u * HVX_Q2_VLUT_TILE_ROWS, pk, act2, k_cols);
    hvx_q2_0_tsar_gemv_128x1_scalar(out4 + 3u * HVX_Q2_VLUT_TILE_ROWS, pk, act3, k_cols);
}

static inline void hvx_q2_k_tsar_gemv_128x4_scalar(
        int32_t * __restrict__ out4,
        int32_t * __restrict__ act_sums4,
        const uint8_t * __restrict__ pk,
        const int8_t * __restrict__ act0,
        const int8_t * __restrict__ act1,
        const int8_t * __restrict__ act2,
        const int8_t * __restrict__ act3,
        uint32_t k_cols) {
    const int32_t s0 = hvx_q2_k_tsar_gemv_128x1_scalar(out4 + 0u * HVX_Q2_VLUT_TILE_ROWS, pk, act0, k_cols);
    const int32_t s1 = hvx_q2_k_tsar_gemv_128x1_scalar(out4 + 1u * HVX_Q2_VLUT_TILE_ROWS, pk, act1, k_cols);
    const int32_t s2 = hvx_q2_k_tsar_gemv_128x1_scalar(out4 + 2u * HVX_Q2_VLUT_TILE_ROWS, pk, act2, k_cols);
    const int32_t s3 = hvx_q2_k_tsar_gemv_128x1_scalar(out4 + 3u * HVX_Q2_VLUT_TILE_ROWS, pk, act3, k_cols);
    if (act_sums4 != NULL) {
        act_sums4[0] = s0;
        act_sums4[1] = s1;
        act_sums4[2] = s2;
        act_sums4[3] = s3;
    }
}

#ifdef __HEXAGON_ARCH__

// T-SAR in-register HVX basis tables at even halfwords 2*c (c=0..15) for single-pass
// Q6_Wh_vlut16_VbVhR(..., 0) LUT synthesis (4 ops for Q1_0, 2 ops for Q2_0 / Q2_K).
static const int16_t hvx_q1_0_tsar_b0[HVX_Q2_VLUT_LUT_I16_STRIDE] __attribute__((aligned(128))) = {
    -1, 0,  1, 0, -1, 0,  1, 0, -1, 0,  1, 0, -1, 0,  1, 0,
    -1, 0,  1, 0, -1, 0,  1, 0, -1, 0,  1, 0, -1, 0,  1, 0,
     0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,
     0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,
};

static const int16_t hvx_q1_0_tsar_b1[HVX_Q2_VLUT_LUT_I16_STRIDE] __attribute__((aligned(128))) = {
    -1, 0, -1, 0,  1, 0,  1, 0, -1, 0, -1, 0,  1, 0,  1, 0,
    -1, 0, -1, 0,  1, 0,  1, 0, -1, 0, -1, 0,  1, 0,  1, 0,
     0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,
     0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,
};

static const int16_t hvx_q1_0_tsar_b2[HVX_Q2_VLUT_LUT_I16_STRIDE] __attribute__((aligned(128))) = {
    -1, 0, -1, 0, -1, 0, -1, 0,  1, 0,  1, 0,  1, 0,  1, 0,
    -1, 0, -1, 0, -1, 0, -1, 0,  1, 0,  1, 0,  1, 0,  1, 0,
     0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,
     0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,
};

static const int16_t hvx_q1_0_tsar_b3[HVX_Q2_VLUT_LUT_I16_STRIDE] __attribute__((aligned(128))) = {
    -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0,
     1, 0,  1, 0,  1, 0,  1, 0,  1, 0,  1, 0,  1, 0,  1, 0,
     0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,
     0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,
};

static const int16_t hvx_q2_0_sym_tsar_b0[HVX_Q2_VLUT_LUT_I16_STRIDE] __attribute__((aligned(128))) = {
    -2, 0, -1, 0,  0, 0,  1, 0, -2, 0, -1, 0,  0, 0,  1, 0,
    -2, 0, -1, 0,  0, 0,  1, 0, -2, 0, -1, 0,  0, 0,  1, 0,
     0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,
     0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,
};

static const int16_t hvx_q2_0_sym_tsar_b1[HVX_Q2_VLUT_LUT_I16_STRIDE] __attribute__((aligned(128))) = {
    -2, 0, -2, 0, -2, 0, -2, 0, -1, 0, -1, 0, -1, 0, -1, 0,
     0, 0,  0, 0,  0, 0,  0, 0,  1, 0,  1, 0,  1, 0,  1, 0,
     0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,
     0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,
};

static const int16_t hvx_q2_k_u2_tsar_b0[HVX_Q2_VLUT_LUT_I16_STRIDE] __attribute__((aligned(128))) = {
     0, 0,  1, 0,  2, 0,  3, 0,  0, 0,  1, 0,  2, 0,  3, 0,
     0, 0,  1, 0,  2, 0,  3, 0,  0, 0,  1, 0,  2, 0,  3, 0,
     0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,
     0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,
};

static const int16_t hvx_q2_k_u2_tsar_b1[HVX_Q2_VLUT_LUT_I16_STRIDE] __attribute__((aligned(128))) = {
     0, 0,  0, 0,  0, 0,  0, 0,  1, 0,  1, 0,  1, 0,  1, 0,
     2, 0,  2, 0,  2, 0,  2, 0,  3, 0,  3, 0,  3, 0,  3, 0,
     0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,
     0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,
};

static inline HVX_Vector hvx_q1_0_build_lut_vec_hvx(
        HVX_Vector b0, HVX_Vector b1, HVX_Vector b2, HVX_Vector b3,
        int8_t a0, int8_t a1, int8_t a2, int8_t a3) {
    HVX_Vector lut = Q6_Vh_vmpyi_VhRb(b0, Q6_R_vsplatb_R((int32_t) a0));
    lut = Q6_Vh_vmpyiacc_VhVhRb(lut, b1, Q6_R_vsplatb_R((int32_t) a1));
    lut = Q6_Vh_vmpyiacc_VhVhRb(lut, b2, Q6_R_vsplatb_R((int32_t) a2));
    lut = Q6_Vh_vmpyiacc_VhVhRb(lut, b3, Q6_R_vsplatb_R((int32_t) a3));
    return lut;
}

static inline HVX_Vector hvx_q2_build_lut_vec_hvx(
        HVX_Vector b0, HVX_Vector b1,
        int8_t a0, int8_t a1) {
    HVX_Vector lut = Q6_Vh_vmpyi_VhRb(b0, Q6_R_vsplatb_R((int32_t) a0));
    lut = Q6_Vh_vmpyiacc_VhVhRb(lut, b1, Q6_R_vsplatb_R((int32_t) a1));
    return lut;
}

// SIMD HVX LUT builders (bit-exact with scalar builders, zero memset).
static inline void hvx_q1_0_build_lut_hvx(
        HVX_Vector * __restrict__ dst_luts,
        const int8_t * __restrict__ act,
        uint32_t k_cols) {
    const HVX_Vector b0 = *(const HVX_Vector *) hvx_q1_0_tsar_b0;
    const HVX_Vector b1 = *(const HVX_Vector *) hvx_q1_0_tsar_b1;
    const HVX_Vector b2 = *(const HVX_Vector *) hvx_q1_0_tsar_b2;
    const HVX_Vector b3 = *(const HVX_Vector *) hvx_q1_0_tsar_b3;
    const uint32_t n_nibbles = hvx_q1_0_n_nibbles_for_k(k_cols);
    const uint32_t full_nib  = k_cols >> 2;
    for (uint32_t j = 0; j < full_nib; ++j) {
        const uint32_t kb = j << 2;
        dst_luts[j] = hvx_q1_0_build_lut_vec_hvx(b0, b1, b2, b3, act[kb], act[kb + 1u], act[kb + 2u], act[kb + 3u]);
    }
    for (uint32_t j = full_nib; j < n_nibbles; ++j) {
        const uint32_t kb = j << 2;
        const int8_t a0 = (kb + 0u < k_cols) ? act[kb + 0u] : 0;
        const int8_t a1 = (kb + 1u < k_cols) ? act[kb + 1u] : 0;
        const int8_t a2 = (kb + 2u < k_cols) ? act[kb + 2u] : 0;
        const int8_t a3 = (kb + 3u < k_cols) ? act[kb + 3u] : 0;
        dst_luts[j] = hvx_q1_0_build_lut_vec_hvx(b0, b1, b2, b3, a0, a1, a2, a3);
    }
}

static inline void hvx_q2_0_sym_build_lut_hvx(
        HVX_Vector * __restrict__ dst_luts,
        const int8_t * __restrict__ act,
        uint32_t k_cols) {
    const HVX_Vector b0 = *(const HVX_Vector *) hvx_q2_0_sym_tsar_b0;
    const HVX_Vector b1 = *(const HVX_Vector *) hvx_q2_0_sym_tsar_b1;
    const uint32_t n_nibbles = hvx_q2_n_nibbles_for_k(k_cols);
    const uint32_t full_nib  = k_cols >> 1;
    for (uint32_t j = 0; j < full_nib; ++j) {
        const uint32_t kb = j << 1;
        dst_luts[j] = hvx_q2_build_lut_vec_hvx(b0, b1, act[kb], act[kb + 1u]);
    }
    for (uint32_t j = full_nib; j < n_nibbles; ++j) {
        const uint32_t kb = j << 1;
        const int8_t a0 = (kb + 0u < k_cols) ? act[kb + 0u] : 0;
        const int8_t a1 = (kb + 1u < k_cols) ? act[kb + 1u] : 0;
        dst_luts[j] = hvx_q2_build_lut_vec_hvx(b0, b1, a0, a1);
    }
}

static inline int32_t hvx_q2_k_u2_build_lut_hvx(
        HVX_Vector * __restrict__ dst_luts,
        const int8_t * __restrict__ act,
        uint32_t k_cols) {
    const HVX_Vector b0 = *(const HVX_Vector *) hvx_q2_k_u2_tsar_b0;
    const HVX_Vector b1 = *(const HVX_Vector *) hvx_q2_k_u2_tsar_b1;
    const uint32_t n_nibbles = hvx_q2_n_nibbles_for_k(k_cols);
    const uint32_t full_nib  = k_cols >> 1;
    int32_t act_sum = 0;
    for (uint32_t j = 0; j < full_nib; ++j) {
        const uint32_t kb = j << 1;
        const int8_t a0 = act[kb];
        const int8_t a1 = act[kb + 1u];
        act_sum += (int32_t) a0 + (int32_t) a1;
        dst_luts[j] = hvx_q2_build_lut_vec_hvx(b0, b1, a0, a1);
    }
    for (uint32_t j = full_nib; j < n_nibbles; ++j) {
        const uint32_t kb = j << 1;
        const int8_t a0 = (kb + 0u < k_cols) ? act[kb + 0u] : 0;
        const int8_t a1 = (kb + 1u < k_cols) ? act[kb + 1u] : 0;
        act_sum += (int32_t) a0 + (int32_t) a1;
        dst_luts[j] = hvx_q2_build_lut_vec_hvx(b0, b1, a0, a1);
    }
    return act_sum;
}

// T-SAR zero-LUT-memory HVX 128x1 GEMV for Q1_0 (1.000 bpw, 8 weights/byte).
static inline void hvx_q1_0_tsar_gemv_128x1(
        int32_t * __restrict__ out,
        const HVX_Vector * __restrict__ pk,
        const int8_t * __restrict__ act,
        uint32_t k_cols) {
    const HVX_Vector b0   = *(const HVX_Vector *) hvx_q1_0_tsar_b0;
    const HVX_Vector b1   = *(const HVX_Vector *) hvx_q1_0_tsar_b1;
    const HVX_Vector b2   = *(const HVX_Vector *) hvx_q1_0_tsar_b2;
    const HVX_Vector b3   = *(const HVX_Vector *) hvx_q1_0_tsar_b3;
    const HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0F);
    const uint32_t n_bytes    = hvx_q1_0_n_bytes_for_k(k_cols);
    const uint32_t full_bytes = k_cols >> 3;

    HVX_Vector o0 = Q6_V_vzero(), o1 = Q6_V_vzero(), o2 = Q6_V_vzero(), o3 = Q6_V_vzero();
    for (uint32_t g0 = 0; g0 < n_bytes; g0 += HVX_Q2_VLUT_ACC_CHUNK_BYTES) {
        const uint32_t g1 = (g0 + HVX_Q2_VLUT_ACC_CHUNK_BYTES < n_bytes)
            ? (g0 + HVX_Q2_VLUT_ACC_CHUNK_BYTES) : n_bytes;
        HVX_Vector ae = Q6_V_vzero(), ao = Q6_V_vzero();
        for (uint32_t g = g0; g < g1; ++g) {
            const HVX_Vector v  = pk[g];
            const HVX_Vector c0 = Q6_V_vand_VV(v, v_0f);
            const HVX_Vector c1 = Q6_Vub_vlsr_VubR(v, 4);
            HVX_Vector l0, l1;
            if (g < full_bytes) {
                const int8_t * a = act + (g << 3);
                l0 = hvx_q1_0_build_lut_vec_hvx(b0, b1, b2, b3, a[0], a[1], a[2], a[3]);
                l1 = hvx_q1_0_build_lut_vec_hvx(b0, b1, b2, b3, a[4], a[5], a[6], a[7]);
            } else {
                const uint32_t kb = g << 3;
                l0 = hvx_q1_0_build_lut_vec_hvx(b0, b1, b2, b3,
                    (kb + 0u < k_cols) ? act[kb + 0u] : 0, (kb + 1u < k_cols) ? act[kb + 1u] : 0,
                    (kb + 2u < k_cols) ? act[kb + 2u] : 0, (kb + 3u < k_cols) ? act[kb + 3u] : 0);
                l1 = hvx_q1_0_build_lut_vec_hvx(b0, b1, b2, b3,
                    (kb + 4u < k_cols) ? act[kb + 4u] : 0, (kb + 5u < k_cols) ? act[kb + 5u] : 0,
                    (kb + 6u < k_cols) ? act[kb + 6u] : 0, (kb + 7u < k_cols) ? act[kb + 7u] : 0);
            }
            HVX_VectorPair w0 = Q6_Wh_vlut16_VbVhR(c0, l0, 0);
            ae = Q6_Vh_vadd_VhVh(ae, Q6_V_lo_W(w0));
            ao = Q6_Vh_vadd_VhVh(ao, Q6_V_hi_W(w0));
            HVX_VectorPair w1 = Q6_Wh_vlut16_VbVhR(c1, l1, 0);
            ae = Q6_Vh_vadd_VhVh(ae, Q6_V_lo_W(w1));
            ao = Q6_Vh_vadd_VhVh(ao, Q6_V_hi_W(w1));
        }
        HVX_VectorPair lin = Q6_W_vshuff_VVR(ao, ae, -2);
        HVX_VectorPair w01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(lin));
        HVX_VectorPair w23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(lin));
        o0 = Q6_Vw_vadd_VwVw(o0, Q6_V_lo_W(w01));
        o1 = Q6_Vw_vadd_VwVw(o1, Q6_V_hi_W(w01));
        o2 = Q6_Vw_vadd_VwVw(o2, Q6_V_lo_W(w23));
        o3 = Q6_Vw_vadd_VwVw(o3, Q6_V_hi_W(w23));
    }
    HVX_Vector * vo = (HVX_Vector *) out;
    vo[0] = o0; vo[1] = o1; vo[2] = o2; vo[3] = o3;
}

// T-SAR zero-LUT-memory HVX 128x1 GEMV for symmetric Q2_0 (2.000 bpw, 4 weights/byte).
static inline void hvx_q2_0_tsar_gemv_128x1(
        int32_t * __restrict__ out,
        const HVX_Vector * __restrict__ pk,
        const int8_t * __restrict__ act,
        uint32_t k_cols) {
    const HVX_Vector b0   = *(const HVX_Vector *) hvx_q2_0_sym_tsar_b0;
    const HVX_Vector b1   = *(const HVX_Vector *) hvx_q2_0_sym_tsar_b1;
    const HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0F);
    const uint32_t n_bytes    = hvx_q2_n_bytes_for_k(k_cols);
    const uint32_t full_bytes = k_cols >> 2;

    HVX_Vector o0 = Q6_V_vzero(), o1 = Q6_V_vzero(), o2 = Q6_V_vzero(), o3 = Q6_V_vzero();
    for (uint32_t g0 = 0; g0 < n_bytes; g0 += HVX_Q2_VLUT_ACC_CHUNK_BYTES) {
        const uint32_t g1 = (g0 + HVX_Q2_VLUT_ACC_CHUNK_BYTES < n_bytes)
            ? (g0 + HVX_Q2_VLUT_ACC_CHUNK_BYTES) : n_bytes;
        HVX_Vector ae = Q6_V_vzero(), ao = Q6_V_vzero();
        for (uint32_t g = g0; g < g1; ++g) {
            const HVX_Vector v  = pk[g];
            const HVX_Vector c0 = Q6_V_vand_VV(v, v_0f);
            const HVX_Vector c1 = Q6_Vub_vlsr_VubR(v, 4);
            HVX_Vector l0, l1;
            if (g < full_bytes) {
                const int8_t * a = act + (g << 2);
                l0 = hvx_q2_build_lut_vec_hvx(b0, b1, a[0], a[1]);
                l1 = hvx_q2_build_lut_vec_hvx(b0, b1, a[2], a[3]);
            } else {
                const uint32_t kb = g << 2;
                l0 = hvx_q2_build_lut_vec_hvx(b0, b1,
                    (kb + 0u < k_cols) ? act[kb + 0u] : 0, (kb + 1u < k_cols) ? act[kb + 1u] : 0);
                l1 = hvx_q2_build_lut_vec_hvx(b0, b1,
                    (kb + 2u < k_cols) ? act[kb + 2u] : 0, (kb + 3u < k_cols) ? act[kb + 3u] : 0);
            }
            HVX_VectorPair w0 = Q6_Wh_vlut16_VbVhR(c0, l0, 0);
            ae = Q6_Vh_vadd_VhVh(ae, Q6_V_lo_W(w0));
            ao = Q6_Vh_vadd_VhVh(ao, Q6_V_hi_W(w0));
            HVX_VectorPair w1 = Q6_Wh_vlut16_VbVhR(c1, l1, 0);
            ae = Q6_Vh_vadd_VhVh(ae, Q6_V_lo_W(w1));
            ao = Q6_Vh_vadd_VhVh(ao, Q6_V_hi_W(w1));
        }
        HVX_VectorPair lin = Q6_W_vshuff_VVR(ao, ae, -2);
        HVX_VectorPair w01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(lin));
        HVX_VectorPair w23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(lin));
        o0 = Q6_Vw_vadd_VwVw(o0, Q6_V_lo_W(w01));
        o1 = Q6_Vw_vadd_VwVw(o1, Q6_V_hi_W(w01));
        o2 = Q6_Vw_vadd_VwVw(o2, Q6_V_lo_W(w23));
        o3 = Q6_Vw_vadd_VwVw(o3, Q6_V_hi_W(w23));
    }
    HVX_Vector * vo = (HVX_Vector *) out;
    vo[0] = o0; vo[1] = o1; vo[2] = o2; vo[3] = o3;
}

// T-SAR zero-LUT-memory HVX 128x1 GEMV for unsigned Q2_K (returns exact act_sum for -m*sum(x)).
static inline int32_t hvx_q2_k_tsar_gemv_128x1(
        int32_t * __restrict__ out,
        const HVX_Vector * __restrict__ pk,
        const int8_t * __restrict__ act,
        uint32_t k_cols) {
    const HVX_Vector b0   = *(const HVX_Vector *) hvx_q2_k_u2_tsar_b0;
    const HVX_Vector b1   = *(const HVX_Vector *) hvx_q2_k_u2_tsar_b1;
    const HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0F);
    const uint32_t n_bytes    = hvx_q2_n_bytes_for_k(k_cols);
    const uint32_t full_bytes = k_cols >> 2;
    int32_t act_sum = 0;

    HVX_Vector o0 = Q6_V_vzero(), o1 = Q6_V_vzero(), o2 = Q6_V_vzero(), o3 = Q6_V_vzero();
    for (uint32_t g0 = 0; g0 < n_bytes; g0 += HVX_Q2_VLUT_ACC_CHUNK_BYTES) {
        const uint32_t g1 = (g0 + HVX_Q2_VLUT_ACC_CHUNK_BYTES < n_bytes)
            ? (g0 + HVX_Q2_VLUT_ACC_CHUNK_BYTES) : n_bytes;
        HVX_Vector ae = Q6_V_vzero(), ao = Q6_V_vzero();
        for (uint32_t g = g0; g < g1; ++g) {
            const HVX_Vector v  = pk[g];
            const HVX_Vector c0 = Q6_V_vand_VV(v, v_0f);
            const HVX_Vector c1 = Q6_Vub_vlsr_VubR(v, 4);
            HVX_Vector l0, l1;
            if (g < full_bytes) {
                const int8_t * a = act + (g << 2);
                act_sum += (int32_t) a[0] + (int32_t) a[1] + (int32_t) a[2] + (int32_t) a[3];
                l0 = hvx_q2_build_lut_vec_hvx(b0, b1, a[0], a[1]);
                l1 = hvx_q2_build_lut_vec_hvx(b0, b1, a[2], a[3]);
            } else {
                const uint32_t kb = g << 2;
                const int8_t a0 = (kb + 0u < k_cols) ? act[kb + 0u] : 0;
                const int8_t a1 = (kb + 1u < k_cols) ? act[kb + 1u] : 0;
                const int8_t a2 = (kb + 2u < k_cols) ? act[kb + 2u] : 0;
                const int8_t a3 = (kb + 3u < k_cols) ? act[kb + 3u] : 0;
                act_sum += (int32_t) a0 + (int32_t) a1 + (int32_t) a2 + (int32_t) a3;
                l0 = hvx_q2_build_lut_vec_hvx(b0, b1, a0, a1);
                l1 = hvx_q2_build_lut_vec_hvx(b0, b1, a2, a3);
            }
            HVX_VectorPair w0 = Q6_Wh_vlut16_VbVhR(c0, l0, 0);
            ae = Q6_Vh_vadd_VhVh(ae, Q6_V_lo_W(w0));
            ao = Q6_Vh_vadd_VhVh(ao, Q6_V_hi_W(w0));
            HVX_VectorPair w1 = Q6_Wh_vlut16_VbVhR(c1, l1, 0);
            ae = Q6_Vh_vadd_VhVh(ae, Q6_V_lo_W(w1));
            ao = Q6_Vh_vadd_VhVh(ao, Q6_V_hi_W(w1));
        }
        HVX_VectorPair lin = Q6_W_vshuff_VVR(ao, ae, -2);
        HVX_VectorPair w01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(lin));
        HVX_VectorPair w23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(lin));
        o0 = Q6_Vw_vadd_VwVw(o0, Q6_V_lo_W(w01));
        o1 = Q6_Vw_vadd_VwVw(o1, Q6_V_hi_W(w01));
        o2 = Q6_Vw_vadd_VwVw(o2, Q6_V_lo_W(w23));
        o3 = Q6_Vw_vadd_VwVw(o3, Q6_V_hi_W(w23));
    }
    HVX_Vector * vo = (HVX_Vector *) out;
    vo[0] = o0; vo[1] = o1; vo[2] = o2; vo[3] = o3;
    return act_sum;
}

// Unified HVX single-pass vlut16 GEMV (128 rows x 1 token) for Q1_0 / Q2_0 / Q2_K.
// pk:   [n_bytes] aligned HVX vectors (each byte = 2 nibbles = 8 Q1_0 or 4 Q2_0/Q2_K weights).
// luts: [2 * n_bytes] aligned HVX halfword LUT vectors (bank=0, entries at even halfword lanes).
// out:  128-byte aligned int32[128] output buffer.
static inline void hvx_vlut16_nibble_gemv_128x1(
        int32_t * __restrict__ out,
        const HVX_Vector * __restrict__ pk,
        const HVX_Vector * __restrict__ luts,
        uint32_t n_bytes) {
    HVX_Vector o0 = Q6_V_vzero();
    HVX_Vector o1 = Q6_V_vzero();
    HVX_Vector o2 = Q6_V_vzero();
    HVX_Vector o3 = Q6_V_vzero();
    const HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0F);

    for (uint32_t g0 = 0; g0 < n_bytes; g0 += HVX_Q2_VLUT_ACC_CHUNK_BYTES) {
        const uint32_t g1 = (g0 + HVX_Q2_VLUT_ACC_CHUNK_BYTES < n_bytes)
            ? (g0 + HVX_Q2_VLUT_ACC_CHUNK_BYTES) : n_bytes;
        HVX_Vector ae = Q6_V_vzero();
        HVX_Vector ao = Q6_V_vzero();
        for (uint32_t g = g0; g < g1; ++g) {
            const HVX_Vector v  = pk[g];
            const HVX_Vector c0 = Q6_V_vand_VV(v, v_0f);
            const HVX_Vector c1 = Q6_Vub_vlsr_VubR(v, 4);

            HVX_VectorPair w0 = Q6_Wh_vlut16_VbVhR(c0, luts[2u * g + 0u], 0);
            ae = Q6_Vh_vadd_VhVh(ae, Q6_V_lo_W(w0));
            ao = Q6_Vh_vadd_VhVh(ao, Q6_V_hi_W(w0));

            HVX_VectorPair w1 = Q6_Wh_vlut16_VbVhR(c1, luts[2u * g + 1u], 0);
            ae = Q6_Vh_vadd_VhVh(ae, Q6_V_lo_W(w1));
            ao = Q6_Vh_vadd_VhVh(ao, Q6_V_hi_W(w1));
        }
        HVX_VectorPair lin = Q6_W_vshuff_VVR(ao, ae, -2);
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

// Unified HVX single-pass vlut16 GEMM (128 rows x 4 tokens) amortizing weight load & nibble decode 4x.
static inline void hvx_vlut16_nibble_gemv_128x4(
        int32_t * __restrict__ out4,
        const HVX_Vector * __restrict__ pk,
        const HVX_Vector * __restrict__ luts0,
        const HVX_Vector * __restrict__ luts1,
        const HVX_Vector * __restrict__ luts2,
        const HVX_Vector * __restrict__ luts3,
        uint32_t n_bytes) {
    HVX_Vector o00 = Q6_V_vzero(), o01 = Q6_V_vzero(), o02 = Q6_V_vzero(), o03 = Q6_V_vzero();
    HVX_Vector o10 = Q6_V_vzero(), o11 = Q6_V_vzero(), o12 = Q6_V_vzero(), o13 = Q6_V_vzero();
    HVX_Vector o20 = Q6_V_vzero(), o21 = Q6_V_vzero(), o22 = Q6_V_vzero(), o23 = Q6_V_vzero();
    HVX_Vector o30 = Q6_V_vzero(), o31 = Q6_V_vzero(), o32 = Q6_V_vzero(), o33 = Q6_V_vzero();
    const HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0F);

    for (uint32_t g0 = 0; g0 < n_bytes; g0 += HVX_Q2_VLUT_ACC_CHUNK_BYTES) {
        const uint32_t g1 = (g0 + HVX_Q2_VLUT_ACC_CHUNK_BYTES < n_bytes)
            ? (g0 + HVX_Q2_VLUT_ACC_CHUNK_BYTES) : n_bytes;
        HVX_Vector a0e = Q6_V_vzero(), a0o = Q6_V_vzero();
        HVX_Vector a1e = Q6_V_vzero(), a1o = Q6_V_vzero();
        HVX_Vector a2e = Q6_V_vzero(), a2o = Q6_V_vzero();
        HVX_Vector a3e = Q6_V_vzero(), a3o = Q6_V_vzero();

        for (uint32_t g = g0; g < g1; ++g) {
            const HVX_Vector v  = pk[g];
            const HVX_Vector c0 = Q6_V_vand_VV(v, v_0f);
            const HVX_Vector c1 = Q6_Vub_vlsr_VubR(v, 4);

            #define HVX_Q2_VLUT_STEP(L, AE, AO)                                      \
                do {                                                                 \
                    HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(c0, (L)[2u * g + 0u], 0); \
                    (AE) = Q6_Vh_vadd_VhVh((AE), Q6_V_lo_W(p0));                     \
                    (AO) = Q6_Vh_vadd_VhVh((AO), Q6_V_hi_W(p0));                     \
                    HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhR(c1, (L)[2u * g + 1u], 0); \
                    (AE) = Q6_Vh_vadd_VhVh((AE), Q6_V_lo_W(p1));                     \
                    (AO) = Q6_Vh_vadd_VhVh((AO), Q6_V_hi_W(p1));                     \
                } while (0)

            HVX_Q2_VLUT_STEP(luts0, a0e, a0o);
            HVX_Q2_VLUT_STEP(luts1, a1e, a1o);
            HVX_Q2_VLUT_STEP(luts2, a2e, a2o);
            HVX_Q2_VLUT_STEP(luts3, a3e, a3o);
            #undef HVX_Q2_VLUT_STEP
        }

        #define HVX_Q2_VLUT_WIDEN(AE, AO, O0, O1, O2, O3)               \
            do {                                                        \
                HVX_VectorPair lin = Q6_W_vshuff_VVR((AO), (AE), -2);   \
                HVX_VectorPair w01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(lin));  \
                HVX_VectorPair w23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(lin));  \
                (O0) = Q6_Vw_vadd_VwVw((O0), Q6_V_lo_W(w01));           \
                (O1) = Q6_Vw_vadd_VwVw((O1), Q6_V_hi_W(w01));           \
                (O2) = Q6_Vw_vadd_VwVw((O2), Q6_V_lo_W(w23));           \
                (O3) = Q6_Vw_vadd_VwVw((O3), Q6_V_hi_W(w23));           \
            } while (0)

        HVX_Q2_VLUT_WIDEN(a0e, a0o, o00, o01, o02, o03);
        HVX_Q2_VLUT_WIDEN(a1e, a1o, o10, o11, o12, o13);
        HVX_Q2_VLUT_WIDEN(a2e, a2o, o20, o21, o22, o23);
        HVX_Q2_VLUT_WIDEN(a3e, a3o, o30, o31, o32, o33);
        #undef HVX_Q2_VLUT_WIDEN
    }

    HVX_Vector * vo = (HVX_Vector *) out4;
    vo[ 0] = o00; vo[ 1] = o01; vo[ 2] = o02; vo[ 3] = o03;
    vo[ 4] = o10; vo[ 5] = o11; vo[ 6] = o12; vo[ 7] = o13;
    vo[ 8] = o20; vo[ 9] = o21; vo[10] = o22; vo[11] = o23;
    vo[12] = o30; vo[13] = o31; vo[14] = o32; vo[15] = o33;
}

// T-SAR zero-LUT-memory batched 128x4 HVX GEMM for Q1_0 (1.000 bpw, MTP/speculative n=4).
// Accumulates widened int32 outputs directly into out4 per chunk to minimize HVX register pressure.
static inline void hvx_q1_0_tsar_gemv_128x4(
        int32_t * __restrict__ out4,
        const HVX_Vector * __restrict__ pk,
        const int8_t * __restrict__ act0,
        const int8_t * __restrict__ act1,
        const int8_t * __restrict__ act2,
        const int8_t * __restrict__ act3,
        uint32_t k_cols) {
    HVX_Vector * vo = (HVX_Vector *) out4;
    const HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t k = 0; k < 16u; ++k) {
        vo[k] = v_zero;
    }

    const HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector b0   = *(const HVX_Vector *) hvx_q1_0_tsar_b0;
    const HVX_Vector b1   = *(const HVX_Vector *) hvx_q1_0_tsar_b1;
    const HVX_Vector b2   = *(const HVX_Vector *) hvx_q1_0_tsar_b2;
    const HVX_Vector b3   = *(const HVX_Vector *) hvx_q1_0_tsar_b3;
    const uint32_t n_bytes    = hvx_q1_0_n_bytes_for_k(k_cols);
    const uint32_t full_bytes = k_cols >> 3;

    for (uint32_t g0 = 0; g0 < n_bytes; g0 += HVX_Q2_VLUT_ACC_CHUNK_BYTES) {
        const uint32_t g1 = (g0 + HVX_Q2_VLUT_ACC_CHUNK_BYTES < n_bytes)
            ? (g0 + HVX_Q2_VLUT_ACC_CHUNK_BYTES) : n_bytes;
        HVX_Vector a0e = Q6_V_vzero(), a0o = Q6_V_vzero();
        HVX_Vector a1e = Q6_V_vzero(), a1o = Q6_V_vzero();
        HVX_Vector a2e = Q6_V_vzero(), a2o = Q6_V_vzero();
        HVX_Vector a3e = Q6_V_vzero(), a3o = Q6_V_vzero();

        for (uint32_t g = g0; g < g1; ++g) {
            const HVX_Vector v  = pk[g];
            const HVX_Vector c0 = Q6_V_vand_VV(v, v_0f);
            const HVX_Vector c1 = Q6_Vub_vlsr_VubR(v, 4);
            const uint32_t kb   = g << 3;

            #define HVX_Q1_TSAR4_STEP(ACT, AE, AO) do { \
                HVX_Vector l0, l1; \
                if (g < full_bytes) { \
                    l0 = hvx_q1_0_build_lut_vec_hvx(b0, b1, b2, b3, (ACT)[kb + 0u], (ACT)[kb + 1u], (ACT)[kb + 2u], (ACT)[kb + 3u]); \
                    l1 = hvx_q1_0_build_lut_vec_hvx(b0, b1, b2, b3, (ACT)[kb + 4u], (ACT)[kb + 5u], (ACT)[kb + 6u], (ACT)[kb + 7u]); \
                } else { \
                    l0 = hvx_q1_0_build_lut_vec_hvx(b0, b1, b2, b3, \
                        (kb + 0u < k_cols) ? (ACT)[kb + 0u] : 0, (kb + 1u < k_cols) ? (ACT)[kb + 1u] : 0, \
                        (kb + 2u < k_cols) ? (ACT)[kb + 2u] : 0, (kb + 3u < k_cols) ? (ACT)[kb + 3u] : 0); \
                    l1 = hvx_q1_0_build_lut_vec_hvx(b0, b1, b2, b3, \
                        (kb + 4u < k_cols) ? (ACT)[kb + 4u] : 0, (kb + 5u < k_cols) ? (ACT)[kb + 5u] : 0, \
                        (kb + 6u < k_cols) ? (ACT)[kb + 6u] : 0, (kb + 7u < k_cols) ? (ACT)[kb + 7u] : 0); \
                } \
                HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(c0, l0, 0); \
                (AE) = Q6_Vh_vadd_VhVh((AE), Q6_V_lo_W(p0)); \
                (AO) = Q6_Vh_vadd_VhVh((AO), Q6_V_hi_W(p0)); \
                HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhR(c1, l1, 0); \
                (AE) = Q6_Vh_vadd_VhVh((AE), Q6_V_lo_W(p1)); \
                (AO) = Q6_Vh_vadd_VhVh((AO), Q6_V_hi_W(p1)); \
            } while (0)

            HVX_Q1_TSAR4_STEP(act0, a0e, a0o);
            HVX_Q1_TSAR4_STEP(act1, a1e, a1o);
            HVX_Q1_TSAR4_STEP(act2, a2e, a2o);
            HVX_Q1_TSAR4_STEP(act3, a3e, a3o);
            #undef HVX_Q1_TSAR4_STEP
        }

        #define HVX_Q2_TSAR4_WIDEN(AE, AO, BASE) do { \
            HVX_VectorPair lin = Q6_W_vshuff_VVR((AO), (AE), -2); \
            HVX_VectorPair w01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(lin)); \
            HVX_VectorPair w23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(lin)); \
            vo[(BASE) + 0u] = Q6_Vw_vadd_VwVw(vo[(BASE) + 0u], Q6_V_lo_W(w01)); \
            vo[(BASE) + 1u] = Q6_Vw_vadd_VwVw(vo[(BASE) + 1u], Q6_V_hi_W(w01)); \
            vo[(BASE) + 2u] = Q6_Vw_vadd_VwVw(vo[(BASE) + 2u], Q6_V_lo_W(w23)); \
            vo[(BASE) + 3u] = Q6_Vw_vadd_VwVw(vo[(BASE) + 3u], Q6_V_hi_W(w23)); \
        } while (0)

        HVX_Q2_TSAR4_WIDEN(a0e, a0o, 0u);
        HVX_Q2_TSAR4_WIDEN(a1e, a1o, 4u);
        HVX_Q2_TSAR4_WIDEN(a2e, a2o, 8u);
        HVX_Q2_TSAR4_WIDEN(a3e, a3o, 12u);
        #undef HVX_Q2_TSAR4_WIDEN
    }
}

// T-SAR zero-LUT-memory batched 128x4 HVX GEMM for symmetric Q2_0 (2.000 bpw, 2-op LUT synthesis).
static inline void hvx_q2_0_tsar_gemv_128x4(
        int32_t * __restrict__ out4,
        const HVX_Vector * __restrict__ pk,
        const int8_t * __restrict__ act0,
        const int8_t * __restrict__ act1,
        const int8_t * __restrict__ act2,
        const int8_t * __restrict__ act3,
        uint32_t k_cols) {
    HVX_Vector * vo = (HVX_Vector *) out4;
    const HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t k = 0; k < 16u; ++k) {
        vo[k] = v_zero;
    }

    const HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector b0   = *(const HVX_Vector *) hvx_q2_0_sym_tsar_b0;
    const HVX_Vector b1   = *(const HVX_Vector *) hvx_q2_0_sym_tsar_b1;
    const uint32_t n_bytes    = hvx_q2_n_bytes_for_k(k_cols);
    const uint32_t full_bytes = k_cols >> 2;

    for (uint32_t g0 = 0; g0 < n_bytes; g0 += HVX_Q2_VLUT_ACC_CHUNK_BYTES) {
        const uint32_t g1 = (g0 + HVX_Q2_VLUT_ACC_CHUNK_BYTES < n_bytes)
            ? (g0 + HVX_Q2_VLUT_ACC_CHUNK_BYTES) : n_bytes;
        HVX_Vector a0e = Q6_V_vzero(), a0o = Q6_V_vzero();
        HVX_Vector a1e = Q6_V_vzero(), a1o = Q6_V_vzero();
        HVX_Vector a2e = Q6_V_vzero(), a2o = Q6_V_vzero();
        HVX_Vector a3e = Q6_V_vzero(), a3o = Q6_V_vzero();

        for (uint32_t g = g0; g < g1; ++g) {
            const HVX_Vector v  = pk[g];
            const HVX_Vector c0 = Q6_V_vand_VV(v, v_0f);
            const HVX_Vector c1 = Q6_Vub_vlsr_VubR(v, 4);
            const uint32_t kb   = g << 2;

            #define HVX_Q2S_TSAR4_STEP(ACT, AE, AO) do { \
                HVX_Vector l0, l1; \
                if (g < full_bytes) { \
                    l0 = hvx_q2_build_lut_vec_hvx(b0, b1, (ACT)[kb + 0u], (ACT)[kb + 1u]); \
                    l1 = hvx_q2_build_lut_vec_hvx(b0, b1, (ACT)[kb + 2u], (ACT)[kb + 3u]); \
                } else { \
                    l0 = hvx_q2_build_lut_vec_hvx(b0, b1, \
                        (kb + 0u < k_cols) ? (ACT)[kb + 0u] : 0, (kb + 1u < k_cols) ? (ACT)[kb + 1u] : 0); \
                    l1 = hvx_q2_build_lut_vec_hvx(b0, b1, \
                        (kb + 2u < k_cols) ? (ACT)[kb + 2u] : 0, (kb + 3u < k_cols) ? (ACT)[kb + 3u] : 0); \
                } \
                HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(c0, l0, 0); \
                (AE) = Q6_Vh_vadd_VhVh((AE), Q6_V_lo_W(p0)); \
                (AO) = Q6_Vh_vadd_VhVh((AO), Q6_V_hi_W(p0)); \
                HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhR(c1, l1, 0); \
                (AE) = Q6_Vh_vadd_VhVh((AE), Q6_V_lo_W(p1)); \
                (AO) = Q6_Vh_vadd_VhVh((AO), Q6_V_hi_W(p1)); \
            } while (0)

            HVX_Q2S_TSAR4_STEP(act0, a0e, a0o);
            HVX_Q2S_TSAR4_STEP(act1, a1e, a1o);
            HVX_Q2S_TSAR4_STEP(act2, a2e, a2o);
            HVX_Q2S_TSAR4_STEP(act3, a3e, a3o);
            #undef HVX_Q2S_TSAR4_STEP
        }

        #define HVX_Q2_TSAR4_WIDEN(AE, AO, BASE) do { \
            HVX_VectorPair lin = Q6_W_vshuff_VVR((AO), (AE), -2); \
            HVX_VectorPair w01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(lin)); \
            HVX_VectorPair w23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(lin)); \
            vo[(BASE) + 0u] = Q6_Vw_vadd_VwVw(vo[(BASE) + 0u], Q6_V_lo_W(w01)); \
            vo[(BASE) + 1u] = Q6_Vw_vadd_VwVw(vo[(BASE) + 1u], Q6_V_hi_W(w01)); \
            vo[(BASE) + 2u] = Q6_Vw_vadd_VwVw(vo[(BASE) + 2u], Q6_V_lo_W(w23)); \
            vo[(BASE) + 3u] = Q6_Vw_vadd_VwVw(vo[(BASE) + 3u], Q6_V_hi_W(w23)); \
        } while (0)

        HVX_Q2_TSAR4_WIDEN(a0e, a0o, 0u);
        HVX_Q2_TSAR4_WIDEN(a1e, a1o, 4u);
        HVX_Q2_TSAR4_WIDEN(a2e, a2o, 8u);
        HVX_Q2_TSAR4_WIDEN(a3e, a3o, 12u);
        #undef HVX_Q2_TSAR4_WIDEN
    }
}

// T-SAR zero-LUT-memory batched 128x4 HVX GEMM for unsigned Q2_K (2.000 bpw, 2-op LUT synthesis).
// Also populates act_sums4[0..3] for asymmetric -m * sum(x) correction.
static inline void hvx_q2_k_tsar_gemv_128x4(
        int32_t * __restrict__ out4,
        int32_t * __restrict__ act_sums4,
        const HVX_Vector * __restrict__ pk,
        const int8_t * __restrict__ act0,
        const int8_t * __restrict__ act1,
        const int8_t * __restrict__ act2,
        const int8_t * __restrict__ act3,
        uint32_t k_cols) {
    HVX_Vector * vo = (HVX_Vector *) out4;
    const HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t k = 0; k < 16u; ++k) {
        vo[k] = v_zero;
    }

    const HVX_Vector v_0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector b0   = *(const HVX_Vector *) hvx_q2_k_u2_tsar_b0;
    const HVX_Vector b1   = *(const HVX_Vector *) hvx_q2_k_u2_tsar_b1;
    const uint32_t n_bytes    = hvx_q2_n_bytes_for_k(k_cols);
    const uint32_t full_bytes = k_cols >> 2;
    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;

    for (uint32_t g0 = 0; g0 < n_bytes; g0 += HVX_Q2_VLUT_ACC_CHUNK_BYTES) {
        const uint32_t g1 = (g0 + HVX_Q2_VLUT_ACC_CHUNK_BYTES < n_bytes)
            ? (g0 + HVX_Q2_VLUT_ACC_CHUNK_BYTES) : n_bytes;
        HVX_Vector a0e = Q6_V_vzero(), a0o = Q6_V_vzero();
        HVX_Vector a1e = Q6_V_vzero(), a1o = Q6_V_vzero();
        HVX_Vector a2e = Q6_V_vzero(), a2o = Q6_V_vzero();
        HVX_Vector a3e = Q6_V_vzero(), a3o = Q6_V_vzero();

        for (uint32_t g = g0; g < g1; ++g) {
            const HVX_Vector v  = pk[g];
            const HVX_Vector c0 = Q6_V_vand_VV(v, v_0f);
            const HVX_Vector c1 = Q6_Vub_vlsr_VubR(v, 4);
            const uint32_t kb   = g << 2;

            #define HVX_Q2K_TSAR4_STEP(ACT, AE, AO, SUM) do { \
                int8_t t0, t1, t2, t3; \
                if (g < full_bytes) { \
                    t0 = (ACT)[kb + 0u]; t1 = (ACT)[kb + 1u]; \
                    t2 = (ACT)[kb + 2u]; t3 = (ACT)[kb + 3u]; \
                } else { \
                    t0 = (kb + 0u < k_cols) ? (ACT)[kb + 0u] : 0; \
                    t1 = (kb + 1u < k_cols) ? (ACT)[kb + 1u] : 0; \
                    t2 = (kb + 2u < k_cols) ? (ACT)[kb + 2u] : 0; \
                    t3 = (kb + 3u < k_cols) ? (ACT)[kb + 3u] : 0; \
                } \
                (SUM) += (int32_t) t0 + (int32_t) t1 + (int32_t) t2 + (int32_t) t3; \
                HVX_Vector l0 = hvx_q2_build_lut_vec_hvx(b0, b1, t0, t1); \
                HVX_Vector l1 = hvx_q2_build_lut_vec_hvx(b0, b1, t2, t3); \
                HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(c0, l0, 0); \
                (AE) = Q6_Vh_vadd_VhVh((AE), Q6_V_lo_W(p0)); \
                (AO) = Q6_Vh_vadd_VhVh((AO), Q6_V_hi_W(p0)); \
                HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhR(c1, l1, 0); \
                (AE) = Q6_Vh_vadd_VhVh((AE), Q6_V_lo_W(p1)); \
                (AO) = Q6_Vh_vadd_VhVh((AO), Q6_V_hi_W(p1)); \
            } while (0)

            HVX_Q2K_TSAR4_STEP(act0, a0e, a0o, s0);
            HVX_Q2K_TSAR4_STEP(act1, a1e, a1o, s1);
            HVX_Q2K_TSAR4_STEP(act2, a2e, a2o, s2);
            HVX_Q2K_TSAR4_STEP(act3, a3e, a3o, s3);
            #undef HVX_Q2K_TSAR4_STEP
        }

        #define HVX_Q2_TSAR4_WIDEN(AE, AO, BASE) do { \
            HVX_VectorPair lin = Q6_W_vshuff_VVR((AO), (AE), -2); \
            HVX_VectorPair w01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(lin)); \
            HVX_VectorPair w23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(lin)); \
            vo[(BASE) + 0u] = Q6_Vw_vadd_VwVw(vo[(BASE) + 0u], Q6_V_lo_W(w01)); \
            vo[(BASE) + 1u] = Q6_Vw_vadd_VwVw(vo[(BASE) + 1u], Q6_V_hi_W(w01)); \
            vo[(BASE) + 2u] = Q6_Vw_vadd_VwVw(vo[(BASE) + 2u], Q6_V_lo_W(w23)); \
            vo[(BASE) + 3u] = Q6_Vw_vadd_VwVw(vo[(BASE) + 3u], Q6_V_hi_W(w23)); \
        } while (0)

        HVX_Q2_TSAR4_WIDEN(a0e, a0o, 0u);
        HVX_Q2_TSAR4_WIDEN(a1e, a1o, 4u);
        HVX_Q2_TSAR4_WIDEN(a2e, a2o, 8u);
        HVX_Q2_TSAR4_WIDEN(a3e, a3o, 12u);
        #undef HVX_Q2_TSAR4_WIDEN
    }
    if (act_sums4 != NULL) {
        act_sums4[0] = s0;
        act_sums4[1] = s1;
        act_sums4[2] = s2;
        act_sums4[3] = s3;
    }
}

static inline HVX_Vector hvx_q2_vlut_splat_f32(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    return Q6_V_vsplat_R((int32_t) u);
}

static inline HVX_Vector hvx_q2_vlut_sanitize_f32_hvx(HVX_Vector v) {
    const HVX_Vector     exp_mask = Q6_V_vsplat_R(0x7F800000);
    const HVX_VectorPred bad      = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v, exp_mask), exp_mask);
    return Q6_V_vmux_QVV(bad, Q6_V_vzero(), v);
}

static inline HVX_Vector hvx_q2_vlut_mul_f32_hvx(HVX_Vector a, HVX_Vector b) {
#if __HVX_ARCH__ >= 79
    return Q6_Vsf_vmpy_VsfVsf(a, b);
#else
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
#endif
}

static inline HVX_Vector hvx_q2_vlut_add_f32_hvx(HVX_Vector a, HVX_Vector b) {
#if __HVX_ARCH__ >= 79
    return Q6_Vsf_vadd_VsfVsf(a, b);
#else
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
#endif
}

// HVX vectorized FP32 scale + optional bias epilogue for Q1_0 / Q2_0 (0 spills, NaN/Inf sanitized).
static inline void hvx_q1_0_apply_scale_bias_f32_hvx(
        float * __restrict__ acc_f32,
        const int32_t * __restrict__ dot_i32,
        const float * __restrict__ d_row,
        const float * __restrict__ bias_opt,
        float act_scale,
        uint32_t valid_rows) {
    if (acc_f32 == NULL || dot_i32 == NULL || d_row == NULL || valid_rows == 0u || !hvx_q2_vlut_isfinite_f32(act_scale)) {
        return;
    }
    const uint32_t   rows  = (valid_rows < HVX_Q2_VLUT_TILE_ROWS) ? valid_rows : HVX_Q2_VLUT_TILE_ROWS;
    const HVX_Vector v_asc = hvx_q2_vlut_splat_f32(act_scale);
    const uint32_t   nvec  = rows >> 5;
    const uint32_t   nloe  = rows & 31u;
    for (uint32_t i = 0; i < nvec; ++i) {
        const uint32_t off = i << 5;
        HVX_Vector vdot = Q6_Vsf_equals_Vw(*(const HVX_UVector *) (dot_i32 + off));
        HVX_Vector vd   = hvx_q2_vlut_sanitize_f32_hvx(*(const HVX_UVector *) (d_row + off));
        HVX_Vector vacc = hvx_q2_vlut_sanitize_f32_hvx(*(const HVX_UVector *) (acc_f32 + off));
        HVX_Vector term = hvx_q2_vlut_mul_f32_hvx(hvx_q2_vlut_mul_f32_hvx(vd, v_asc), vdot);
        HVX_Vector out  = hvx_q2_vlut_add_f32_hvx(vacc, term);
        if (bias_opt != NULL) {
            out = hvx_q2_vlut_add_f32_hvx(out, hvx_q2_vlut_sanitize_f32_hvx(*(const HVX_UVector *) (bias_opt + off)));
        }
        *(HVX_UVector *) (acc_f32 + off) = hvx_q2_vlut_sanitize_f32_hvx(out);
    }
    if (nloe) {
        const uint32_t base = nvec << 5;
        hvx_q1_0_apply_scale_bias_f32(
            acc_f32 + base, dot_i32 + base, d_row + base,
            bias_opt != NULL ? (bias_opt + base) : NULL, act_scale, nloe);
    }
}

// HVX vectorized FP32 asymmetric scale/min + optional bias epilogue for Q2_K (0 spills, NaN/Inf sanitized).
static inline void hvx_q2_k_apply_scale_min_bias_f32_hvx(
        float * __restrict__ acc_f32,
        const int32_t * __restrict__ dot_i32,
        const float * __restrict__ d_row,
        const float * __restrict__ m_row,
        const float * __restrict__ bias_opt,
        float act_scale,
        int32_t act_sum,
        uint32_t valid_rows) {
    if (acc_f32 == NULL || dot_i32 == NULL || d_row == NULL || m_row == NULL ||
        valid_rows == 0u || !hvx_q2_vlut_isfinite_f32(act_scale)) {
        return;
    }
    const uint32_t   rows   = (valid_rows < HVX_Q2_VLUT_TILE_ROWS) ? valid_rows : HVX_Q2_VLUT_TILE_ROWS;
    const HVX_Vector v_asc  = hvx_q2_vlut_splat_f32(act_scale);
    const HVX_Vector v_asum = hvx_q2_vlut_splat_f32(-act_scale * (float) act_sum);
    const uint32_t   nvec   = rows >> 5;
    const uint32_t   nloe   = rows & 31u;
    for (uint32_t i = 0; i < nvec; ++i) {
        const uint32_t off = i << 5;
        HVX_Vector vdot   = Q6_Vsf_equals_Vw(*(const HVX_UVector *) (dot_i32 + off));
        HVX_Vector vd     = hvx_q2_vlut_sanitize_f32_hvx(*(const HVX_UVector *) (d_row + off));
        HVX_Vector vm     = hvx_q2_vlut_sanitize_f32_hvx(*(const HVX_UVector *) (m_row + off));
        HVX_Vector vacc   = hvx_q2_vlut_sanitize_f32_hvx(*(const HVX_UVector *) (acc_f32 + off));
        HVX_Vector term_d = hvx_q2_vlut_mul_f32_hvx(hvx_q2_vlut_mul_f32_hvx(vd, v_asc), vdot);
        HVX_Vector term_m = hvx_q2_vlut_mul_f32_hvx(vm, v_asum);
        HVX_Vector out    = hvx_q2_vlut_add_f32_hvx(vacc, hvx_q2_vlut_add_f32_hvx(term_d, term_m));
        if (bias_opt != NULL) {
            out = hvx_q2_vlut_add_f32_hvx(out, hvx_q2_vlut_sanitize_f32_hvx(*(const HVX_UVector *) (bias_opt + off)));
        }
        *(HVX_UVector *) (acc_f32 + off) = hvx_q2_vlut_sanitize_f32_hvx(out);
    }
    if (nloe) {
        const uint32_t base = nvec << 5;
        hvx_q2_k_apply_scale_min_bias_f32(
            acc_f32 + base, dot_i32 + base, d_row + base, m_row + base,
            bias_opt != NULL ? (bias_opt + base) : NULL, act_scale, act_sum, nloe);
    }
}

#endif /* __HEXAGON_ARCH__ */

#ifdef __cplusplus
}
#endif

#endif /* HVX_Q2_VLUT_H */
