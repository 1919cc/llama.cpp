#ifndef HVX_TERNARY_VLUT_H
#define HVX_TERNARY_VLUT_H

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

// Native Hexagon HVX 3-trit (1.6667 bpw) multiply-free ternary LUT GEMV.
//
// Packing format:
//   - 3 ternary weights (w0, w1, w2) in {-1, 0, +1} encode to a 5-bit code:
//     code = (w0 + 1) + 3 * (w1 + 1) + 9 * (w2 + 1) in [0..26].
//   - 8 triads (24 weights) pack into 5 bytes (40 bits = 1.6667 bpw, -21.6% vs Q2_0).
//   - Transposed tile layout: M = 128 output rows share 5 contiguous 128B HVX vectors
//     (640 B per 128x24 super-chunk), enabling direct aligned HVX loads.
//
// HVX lookup layout (Q6_Wh_vlut16_VbVhR + Q6_Wh_vlut16or_WhVbVhR):
//   - A single 128B HVX vector (64 int16 halfwords) holds all 27 LUT entries at even
//     halfwords lut[2 * k] for k in [0..26]:
//       r = 0 matches codes  0..15 from halfwords  0, 2, ..., 30;
//       r = 1 matches codes 16..26 from halfwords 32, 34, ..., 52.
//   - Two vlut16 ops + two Vh_vadd ops compute 128x3 = 384 ternary MACs with zero muls.
//   - Max |sum| per triad is 3 * 127 = 381; widening every <= 8 chunks (64 triads,
//     192 cols, max 24384 < 32767) guarantees zero int16 overflow.

#define HVX_TVLUT_M                128u
#define HVX_TVLUT_CHUNK_TRIADS     8u
#define HVX_TVLUT_CHUNK_K          24u
#define HVX_TVLUT_CHUNK_BYTES      (5u * HVX_TVLUT_M) // 640 B = 5 HVX vectors
#define HVX_TVLUT_MAX_I16_CHUNKS   8u                 // 8 * 24 = 192 cols (max |acc| = 24384)
#define HVX_TVLUT_LUT_HALFWORDS    64u

static inline uint8_t hvx_tvlut_encode_triad(int8_t w0, int8_t w1, int8_t w2) {
    return (uint8_t) ((w0 + 1) + 3 * (w1 + 1) + 9 * (w2 + 1));
}

static inline void hvx_tvlut_decode_triad(uint8_t code, int8_t * w0, int8_t * w1, int8_t * w2) {
    uint32_t c = code;
    *w0 = (int8_t) ((int32_t) (c % 3u) - 1); c /= 3u;
    *w1 = (int8_t) ((int32_t) (c % 3u) - 1); c /= 3u;
    *w2 = (int8_t) ((int32_t) c - 1);
}

// Pack 128 rows x 24 ternary weights (row-major w[r * w_stride + k], k in 0..23)
// into 5 x 128B transposed bitplanes (640 B). Columns >= valid_k are padded with 0.
static inline void hvx_tvlut_pack_chunk24(
        uint8_t * __restrict__ dst_chunk,
        const int8_t * __restrict__ w,
        uint32_t w_stride,
        uint32_t valid_rows,
        uint32_t valid_k) {
    uint8_t * p0 = dst_chunk + 0u * HVX_TVLUT_M;
    uint8_t * p1 = dst_chunk + 1u * HVX_TVLUT_M;
    uint8_t * p2 = dst_chunk + 2u * HVX_TVLUT_M;
    uint8_t * p3 = dst_chunk + 3u * HVX_TVLUT_M;
    uint8_t * p4 = dst_chunk + 4u * HVX_TVLUT_M;

    for (uint32_t r = 0; r < HVX_TVLUT_M; ++r) {
        uint8_t c[8];
        if (r < valid_rows) {
            const int8_t * wr = w + (size_t) r * w_stride;
            for (uint32_t g = 0; g < 8u; ++g) {
                const uint32_t k0 = 3u * g;
                const int8_t t0 = (k0 + 0u < valid_k) ? wr[k0 + 0u] : 0;
                const int8_t t1 = (k0 + 1u < valid_k) ? wr[k0 + 1u] : 0;
                const int8_t t2 = (k0 + 2u < valid_k) ? wr[k0 + 2u] : 0;
                c[g] = hvx_tvlut_encode_triad(t0, t1, t2);
            }
        } else {
            for (uint32_t g = 0; g < 8u; ++g) {
                c[g] = 13u; // (0, 0, 0)
            }
        }
        p0[r] = (uint8_t) (c[0] | (uint8_t) (c[1] << 5));
        p1[r] = (uint8_t) ((c[1] >> 3) | (uint8_t) (c[2] << 2) | (uint8_t) (c[3] << 7));
        p2[r] = (uint8_t) ((c[3] >> 1) | (uint8_t) (c[4] << 4));
        p3[r] = (uint8_t) ((c[4] >> 4) | (uint8_t) (c[5] << 1) | (uint8_t) (c[6] << 6));
        p4[r] = (uint8_t) ((c[6] >> 2) | (uint8_t) (c[7] << 3));
    }
}

static inline void hvx_tvlut_unpack_chunk24(
        const uint8_t * __restrict__ src_chunk,
        int8_t * __restrict__ w_out,
        uint32_t w_stride,
        uint32_t valid_rows,
        uint32_t valid_k) {
    const uint8_t * p0 = src_chunk + 0u * HVX_TVLUT_M;
    const uint8_t * p1 = src_chunk + 1u * HVX_TVLUT_M;
    const uint8_t * p2 = src_chunk + 2u * HVX_TVLUT_M;
    const uint8_t * p3 = src_chunk + 3u * HVX_TVLUT_M;
    const uint8_t * p4 = src_chunk + 4u * HVX_TVLUT_M;

    for (uint32_t r = 0; r < valid_rows; ++r) {
        const uint8_t b0 = p0[r], b1 = p1[r], b2 = p2[r], b3 = p3[r], b4 = p4[r];
        const uint8_t c[8] = {
            (uint8_t) (b0 & 31u),
            (uint8_t) ((b0 >> 5) | ((b1 & 3u) << 3)),
            (uint8_t) ((b1 >> 2) & 31u),
            (uint8_t) ((b1 >> 7) | ((b2 & 15u) << 1)),
            (uint8_t) ((b2 >> 4) | ((b3 & 1u) << 4)),
            (uint8_t) ((b3 >> 1) & 31u),
            (uint8_t) ((b3 >> 6) | ((b4 & 7u) << 2)),
            (uint8_t) (b4 >> 3),
        };
        int8_t * wr = w_out + (size_t) r * w_stride;
        for (uint32_t g = 0; g < 8u; ++g) {
            int8_t t0, t1, t2;
            hvx_tvlut_decode_triad(c[g], &t0, &t1, &t2);
            const uint32_t k0 = 3u * g;
            if (k0 + 0u < valid_k) wr[k0 + 0u] = t0;
            if (k0 + 1u < valid_k) wr[k0 + 1u] = t1;
            if (k0 + 2u < valid_k) wr[k0 + 2u] = t2;
        }
    }
}

// Multiply-free 27-entry int16 LUT builder formatted for HVX Q6_Wh_vlut16_VbVhR (r=0,1).
// Entry k (0..26) is stored at even halfword lut[2 * k]; odd halfwords and 27..31 are 0.
static inline void hvx_tvlut_build_lut16(int16_t lut[HVX_TVLUT_LUT_HALFWORDS], int8_t a0, int8_t a1, int8_t a2) {
    const int16_t x0 = (int16_t) a0;
    const int16_t x1 = (int16_t) a1;
    const int16_t x2 = (int16_t) a2;

    const int16_t w0v[3] = { (int16_t) -x0, 0, x0 };
    const int16_t w1v[3] = { (int16_t) -x1, 0, x1 };
    const int16_t w2v[3] = { (int16_t) -x2, 0, x2 };

    memset(lut, 0, HVX_TVLUT_LUT_HALFWORDS * sizeof(int16_t));
    uint32_t idx = 0;
    for (uint32_t d2 = 0; d2 < 3u; ++d2) {
        const int16_t s2 = w2v[d2];
        for (uint32_t d1 = 0; d1 < 3u; ++d1) {
            const int16_t s12 = (int16_t) (s2 + w1v[d1]);
            lut[2u * (idx + 0u)] = (int16_t) (s12 + w0v[0]);
            lut[2u * (idx + 1u)] = (int16_t) (s12 + w0v[1]);
            lut[2u * (idx + 2u)] = (int16_t) (s12 + w0v[2]);
            idx += 3u;
        }
    }
}

static inline void hvx_tvlut_build_luts_for_act(
        int16_t * __restrict__ luts,
        const int8_t * __restrict__ act,
        uint32_t K) {
    const uint32_t n_chunks = (K + HVX_TVLUT_CHUNK_K - 1u) / HVX_TVLUT_CHUNK_K;
    const uint32_t n_triads = n_chunks * HVX_TVLUT_CHUNK_TRIADS;
    for (uint32_t t = 0; t < n_triads; ++t) {
        const uint32_t k0 = 3u * t;
        const int8_t a0 = (k0 + 0u < K) ? act[k0 + 0u] : 0;
        const int8_t a1 = (k0 + 1u < K) ? act[k0 + 1u] : 0;
        const int8_t a2 = (k0 + 2u < K) ? act[k0 + 2u] : 0;
        hvx_tvlut_build_lut16(luts + (size_t) t * HVX_TVLUT_LUT_HALFWORDS, a0, a1, a2);
    }
}

// Portable reference multiply-free LUT GEMV (128 rows x n_chunks*24 cols -> int32).
static inline void hvx_tvlut_gemv_128x1_i32_scalar(
        int32_t * __restrict__ out32,
        const uint8_t * __restrict__ packed,
        const int16_t * __restrict__ luts,
        uint32_t n_chunks) {
    for (uint32_t r = 0; r < HVX_TVLUT_M; ++r) {
        int32_t acc = 0;
        for (uint32_t ch = 0; ch < n_chunks; ++ch) {
            const uint8_t * pk = packed + (size_t) ch * HVX_TVLUT_CHUNK_BYTES;
            const uint8_t b0 = pk[0u * HVX_TVLUT_M + r];
            const uint8_t b1 = pk[1u * HVX_TVLUT_M + r];
            const uint8_t b2 = pk[2u * HVX_TVLUT_M + r];
            const uint8_t b3 = pk[3u * HVX_TVLUT_M + r];
            const uint8_t b4 = pk[4u * HVX_TVLUT_M + r];
            const uint8_t c[8] = {
                (uint8_t) (b0 & 31u),
                (uint8_t) ((b0 >> 5) | ((b1 & 3u) << 3)),
                (uint8_t) ((b1 >> 2) & 31u),
                (uint8_t) ((b1 >> 7) | ((b2 & 15u) << 1)),
                (uint8_t) ((b2 >> 4) | ((b3 & 1u) << 4)),
                (uint8_t) ((b3 >> 1) & 31u),
                (uint8_t) ((b3 >> 6) | ((b4 & 7u) << 2)),
                (uint8_t) (b4 >> 3),
            };
            const int16_t * lt = luts + (size_t) ch * HVX_TVLUT_CHUNK_TRIADS * HVX_TVLUT_LUT_HALFWORDS;
            for (uint32_t g = 0; g < 8u; ++g) {
                acc += (int32_t) lt[(size_t) g * HVX_TVLUT_LUT_HALFWORDS + 2u * c[g]];
            }
        }
        out32[r] = acc;
    }
}

// Portable T-SAR register-resident multiply-free ternary GEMV (zero LUT buffer footprint).
// Constructs each triad sum on the fly from act[0..K-1] without writing a LUT table to memory.
static inline void hvx_tvlut_tsar_gemv_128x1_i32_scalar(
        int32_t * __restrict__ out32,
        const uint8_t * __restrict__ packed,
        const int8_t * __restrict__ act,
        uint32_t K) {
    const uint32_t n_chunks = (K + HVX_TVLUT_CHUNK_K - 1u) / HVX_TVLUT_CHUNK_K;
    for (uint32_t r = 0; r < HVX_TVLUT_M; ++r) {
        out32[r] = 0;
    }
    for (uint32_t ch = 0; ch < n_chunks; ++ch) {
        int16_t ch_luts[HVX_TVLUT_CHUNK_TRIADS][HVX_TVLUT_LUT_HALFWORDS];
        const uint32_t base_k = ch * HVX_TVLUT_CHUNK_K;
        for (uint32_t g = 0; g < HVX_TVLUT_CHUNK_TRIADS; ++g) {
            const uint32_t k0 = base_k + 3u * g;
            const int8_t a0 = (k0 + 0u < K) ? act[k0 + 0u] : 0;
            const int8_t a1 = (k0 + 1u < K) ? act[k0 + 1u] : 0;
            const int8_t a2 = (k0 + 2u < K) ? act[k0 + 2u] : 0;
            hvx_tvlut_build_lut16(ch_luts[g], a0, a1, a2);
        }
        const uint8_t * pk = packed + (size_t) ch * HVX_TVLUT_CHUNK_BYTES;
        for (uint32_t r = 0; r < HVX_TVLUT_M; ++r) {
            const uint8_t b0 = pk[0u * HVX_TVLUT_M + r];
            const uint8_t b1 = pk[1u * HVX_TVLUT_M + r];
            const uint8_t b2 = pk[2u * HVX_TVLUT_M + r];
            const uint8_t b3 = pk[3u * HVX_TVLUT_M + r];
            const uint8_t b4 = pk[4u * HVX_TVLUT_M + r];
            const uint8_t c[8] = {
                (uint8_t) (b0 & 31u),
                (uint8_t) ((b0 >> 5) | ((b1 & 3u) << 3)),
                (uint8_t) ((b1 >> 2) & 31u),
                (uint8_t) ((b1 >> 7) | ((b2 & 15u) << 1)),
                (uint8_t) ((b2 >> 4) | ((b3 & 1u) << 4)),
                (uint8_t) ((b3 >> 1) & 31u),
                (uint8_t) ((b3 >> 6) | ((b4 & 7u) << 2)),
                (uint8_t) (b4 >> 3),
            };
            int32_t acc = out32[r];
            for (uint32_t g = 0; g < 8u; ++g) {
                acc += (int32_t) ch_luts[g][2u * c[g]];
            }
            out32[r] = acc;
        }
    }
}

// Portable T-SAR zero-LUT-memory batched N=4 ternary GEMV (int32[4][128]).
static inline void hvx_tvlut_tsar_gemv_128x4_i32_scalar(
        int32_t * __restrict__ out32,
        const uint8_t * __restrict__ packed,
        const int8_t * __restrict__ act0,
        const int8_t * __restrict__ act1,
        const int8_t * __restrict__ act2,
        const int8_t * __restrict__ act3,
        uint32_t K) {
    const int8_t * acts[4] = { act0, act1, act2, act3 };
    const uint32_t n_chunks = (K + HVX_TVLUT_CHUNK_K - 1u) / HVX_TVLUT_CHUNK_K;
    for (uint32_t i = 0; i < 4u * HVX_TVLUT_M; ++i) {
        out32[i] = 0;
    }
    for (uint32_t ch = 0; ch < n_chunks; ++ch) {
        int16_t ch_luts[4][HVX_TVLUT_CHUNK_TRIADS][HVX_TVLUT_LUT_HALFWORDS];
        const uint32_t base_k = ch * HVX_TVLUT_CHUNK_K;
        for (uint32_t t = 0; t < 4u; ++t) {
            const int8_t * a = acts[t];
            for (uint32_t g = 0; g < HVX_TVLUT_CHUNK_TRIADS; ++g) {
                const uint32_t k0 = base_k + 3u * g;
                const int8_t a0 = (k0 + 0u < K) ? a[k0 + 0u] : 0;
                const int8_t a1 = (k0 + 1u < K) ? a[k0 + 1u] : 0;
                const int8_t a2 = (k0 + 2u < K) ? a[k0 + 2u] : 0;
                hvx_tvlut_build_lut16(ch_luts[t][g], a0, a1, a2);
            }
        }
        const uint8_t * pk = packed + (size_t) ch * HVX_TVLUT_CHUNK_BYTES;
        for (uint32_t r = 0; r < HVX_TVLUT_M; ++r) {
            const uint8_t b0 = pk[0u * HVX_TVLUT_M + r];
            const uint8_t b1 = pk[1u * HVX_TVLUT_M + r];
            const uint8_t b2 = pk[2u * HVX_TVLUT_M + r];
            const uint8_t b3 = pk[3u * HVX_TVLUT_M + r];
            const uint8_t b4 = pk[4u * HVX_TVLUT_M + r];
            const uint8_t c[8] = {
                (uint8_t) (b0 & 31u),
                (uint8_t) ((b0 >> 5) | ((b1 & 3u) << 3)),
                (uint8_t) ((b1 >> 2) & 31u),
                (uint8_t) ((b1 >> 7) | ((b2 & 15u) << 1)),
                (uint8_t) ((b2 >> 4) | ((b3 & 1u) << 4)),
                (uint8_t) ((b3 >> 1) & 31u),
                (uint8_t) ((b3 >> 6) | ((b4 & 7u) << 2)),
                (uint8_t) (b4 >> 3),
            };
            for (uint32_t t = 0; t < 4u; ++t) {
                int32_t acc = out32[t * HVX_TVLUT_M + r];
                for (uint32_t g = 0; g < 8u; ++g) {
                    acc += (int32_t) ch_luts[t][g][2u * c[g]];
                }
                out32[t * HVX_TVLUT_M + r] = acc;
            }
        }
    }
}

static inline int hvx_tvlut_isfinite_f32(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    return (u & 0x7F800000u) != 0x7F800000u;
}

static inline float hvx_tvlut_sanitize_f32(float x) {
    return hvx_tvlut_isfinite_f32(x) ? x : 0.0f;
}

// Portable FP32 scale + optional bias epilogue for 1.67-bpw ternary GEMV tiles:
// acc_f32[r] += (float) dot_i32[r] * d_row[r] * act_scale (+ bias_opt[r]).
// Quarantines NaN/Inf inputs and overflows to 0.0f; leaves rows >= valid_rows untouched.
static inline void hvx_tvlut_apply_scale_bias_f32(
        float * __restrict__ acc_f32,
        const int32_t * __restrict__ dot_i32,
        const float * __restrict__ d_row,
        const float * __restrict__ bias_opt,
        float act_scale,
        uint32_t valid_rows) {
    if (acc_f32 == NULL || dot_i32 == NULL || d_row == NULL ||
        valid_rows == 0u || !hvx_tvlut_isfinite_f32(act_scale)) {
        return;
    }
    const uint32_t rows = (valid_rows < HVX_TVLUT_M) ? valid_rows : HVX_TVLUT_M;
    for (uint32_t r = 0; r < rows; ++r) {
        const float d    = hvx_tvlut_sanitize_f32(d_row[r]);
        const float acc  = hvx_tvlut_sanitize_f32(acc_f32[r]);
        const float bias = (bias_opt != NULL) ? hvx_tvlut_sanitize_f32(bias_opt[r]) : 0.0f;
        const float val  = acc + (d * act_scale) * (float) dot_i32[r] + bias;
        acc_f32[r] = hvx_tvlut_sanitize_f32(val);
    }
}

#ifdef __HVX_ARCH__

// T-SAR (arXiv:2511.13676) triad basis vectors at even halfwords 2*k (k=0..26) for
// 3-instruction in-register HVX LUT construction via Q6_Vh_vmpyi_VhRb / vmpyiacc.
static const int16_t hvx_tvlut_tsar_c0[HVX_TVLUT_LUT_HALFWORDS] __attribute__((aligned(128))) = {
    -1, 0,  0, 0,  1, 0, -1, 0,  0, 0,  1, 0, -1, 0,  0, 0,
     1, 0, -1, 0,  0, 0,  1, 0, -1, 0,  0, 0,  1, 0, -1, 0,
     0, 0,  1, 0, -1, 0,  0, 0,  1, 0, -1, 0,  0, 0,  1, 0,
    -1, 0,  0, 0,  1, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,
};

static const int16_t hvx_tvlut_tsar_c1[HVX_TVLUT_LUT_HALFWORDS] __attribute__((aligned(128))) = {
    -1, 0, -1, 0, -1, 0,  0, 0,  0, 0,  0, 0,  1, 0,  1, 0,
     1, 0, -1, 0, -1, 0, -1, 0,  0, 0,  0, 0,  0, 0,  1, 0,
     1, 0,  1, 0, -1, 0, -1, 0, -1, 0,  0, 0,  0, 0,  0, 0,
     1, 0,  1, 0,  1, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,
};

static const int16_t hvx_tvlut_tsar_c2[HVX_TVLUT_LUT_HALFWORDS] __attribute__((aligned(128))) = {
    -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0,
    -1, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,
     0, 0,  0, 0,  1, 0,  1, 0,  1, 0,  1, 0,  1, 0,  1, 0,
     1, 0,  1, 0,  1, 0,  0, 0,  0, 0,  0, 0,  0, 0,  0, 0,
};

static inline HVX_Vector hvx_tvlut_build_lut16_hvx_basis(
        HVX_Vector c0, HVX_Vector c1, HVX_Vector c2,
        int8_t a0, int8_t a1, int8_t a2) {
    // V6_vmpyihb multiplies halfword lane i by byte (i & 3) of Rt, so splat each byte to all 4 lanes.
    const int32_t s0 = Q6_R_vsplatb_R((int32_t) a0);
    const int32_t s1 = Q6_R_vsplatb_R((int32_t) a1);
    const int32_t s2 = Q6_R_vsplatb_R((int32_t) a2);
    HVX_Vector lut = Q6_Vh_vmpyi_VhRb(c0, s0);
    lut = Q6_Vh_vmpyiacc_VhVhRb(lut, c1, s1);
    lut = Q6_Vh_vmpyiacc_VhVhRb(lut, c2, s2);
    return lut;
}

static inline HVX_Vector hvx_tvlut_build_lut16_hvx(int8_t a0, int8_t a1, int8_t a2) {
    const HVX_Vector c0 = *(const HVX_Vector *) hvx_tvlut_tsar_c0;
    const HVX_Vector c1 = *(const HVX_Vector *) hvx_tvlut_tsar_c1;
    const HVX_Vector c2 = *(const HVX_Vector *) hvx_tvlut_tsar_c2;
    return hvx_tvlut_build_lut16_hvx_basis(c0, c1, c2, a0, a1, a2);
}

// SIMD HVX LUT table builder: constructs all n_triads 128B vlut16 tables using 3 CVI_VX ops/triad.
static inline void hvx_tvlut_build_luts_for_act_hvx(
        HVX_Vector * __restrict__ luts,
        const int8_t * __restrict__ act,
        uint32_t K) {
    const HVX_Vector c0 = *(const HVX_Vector *) hvx_tvlut_tsar_c0;
    const HVX_Vector c1 = *(const HVX_Vector *) hvx_tvlut_tsar_c1;
    const HVX_Vector c2 = *(const HVX_Vector *) hvx_tvlut_tsar_c2;
    const uint32_t n_chunks    = (K + HVX_TVLUT_CHUNK_K - 1u) / HVX_TVLUT_CHUNK_K;
    const uint32_t n_triads    = n_chunks * HVX_TVLUT_CHUNK_TRIADS;
    const uint32_t full_triads = K / 3u;
    for (uint32_t t = 0; t < full_triads; ++t) {
        const uint32_t k0 = 3u * t;
        luts[t] = hvx_tvlut_build_lut16_hvx_basis(c0, c1, c2, act[k0 + 0u], act[k0 + 1u], act[k0 + 2u]);
    }
    for (uint32_t t = full_triads; t < n_triads; ++t) {
        const uint32_t k0 = 3u * t;
        const int8_t a0 = (k0 + 0u < K) ? act[k0 + 0u] : 0;
        const int8_t a1 = (k0 + 1u < K) ? act[k0 + 1u] : 0;
        const int8_t a2 = (k0 + 2u < K) ? act[k0 + 2u] : 0;
        luts[t] = hvx_tvlut_build_lut16_hvx_basis(c0, c1, c2, a0, a1, a2);
    }
}

static inline void hvx_tvlut_unpack_8triads(
        const HVX_Vector * __restrict__ pk,
        HVX_Vector * __restrict__ c,
        HVX_Vector m1f, HVX_Vector m0f, HVX_Vector m07, HVX_Vector m03, HVX_Vector m01) {
    const HVX_Vector b0 = pk[0];
    const HVX_Vector b1 = pk[1];
    const HVX_Vector b2 = pk[2];
    const HVX_Vector b3 = pk[3];
    const HVX_Vector b4 = pk[4];

    c[0] = Q6_V_vand_VV(b0, m1f);
    c[1] = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(b0, 5), Q6_Vh_vasl_VhR(Q6_V_vand_VV(b1, m03), 3));
    c[2] = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(b1, 2), m1f);
    c[3] = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(b1, 7), Q6_Vh_vasl_VhR(Q6_V_vand_VV(b2, m0f), 1));
    c[4] = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(b2, 4), Q6_Vh_vasl_VhR(Q6_V_vand_VV(b3, m01), 4));
    c[5] = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(b3, 1), m1f);
    c[6] = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(b3, 6), Q6_Vh_vasl_VhR(Q6_V_vand_VV(b4, m07), 2));
    c[7] = Q6_Vub_vlsr_VubR(b4, 3);
}

// Widen even/odd int16 accumulators (128 rows) and add into 4 ordered int32 HVX vectors.
static inline void hvx_tvlut_widen_acc_i16_to_i32(
        HVX_Vector acc_e, HVX_Vector acc_o,
        HVX_Vector * w0, HVX_Vector * w1, HVX_Vector * w2, HVX_Vector * w3) {
    // vshuff(-2) interleaves even/odd halfwords back into sequential row order 0..127.
    const HVX_VectorPair ord = Q6_W_vshuff_VVR(acc_o, acc_e, -2);
    const HVX_VectorPair p01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(ord));
    const HVX_VectorPair p23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(ord));
    *w0 = Q6_Vw_vadd_VwVw(*w0, Q6_V_lo_W(p01));
    *w1 = Q6_Vw_vadd_VwVw(*w1, Q6_V_hi_W(p01));
    *w2 = Q6_Vw_vadd_VwVw(*w2, Q6_V_lo_W(p23));
    *w3 = Q6_Vw_vadd_VwVw(*w3, Q6_V_hi_W(p23));
}

// Overflow-proof HVX vlut16 multiply-free GEMV: 128 output rows x (n_chunks * 24) cols -> int32[128].
static inline void hvx_tvlut_gemv_128x1_i32(
        int32_t * __restrict__ out32,
        const HVX_Vector * __restrict__ packed,
        const HVX_Vector * __restrict__ luts,
        uint32_t n_chunks) {
    const HVX_Vector m1f = Q6_Vb_vsplat_R(0x1F);
    const HVX_Vector m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector m07 = Q6_Vb_vsplat_R(0x07);
    const HVX_Vector m03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector m01 = Q6_Vb_vsplat_R(0x01);

    HVX_Vector w0 = Q6_V_vzero(), w1 = Q6_V_vzero(), w2 = Q6_V_vzero(), w3 = Q6_V_vzero();

    for (uint32_t ch0 = 0; ch0 < n_chunks; ch0 += HVX_TVLUT_MAX_I16_CHUNKS) {
        const uint32_t ch1 = (ch0 + HVX_TVLUT_MAX_I16_CHUNKS < n_chunks) ? (ch0 + HVX_TVLUT_MAX_I16_CHUNKS) : n_chunks;
        HVX_Vector acc_e = Q6_V_vzero();
        HVX_Vector acc_o = Q6_V_vzero();
        for (uint32_t ch = ch0; ch < ch1; ++ch) {
            HVX_Vector c[8];
            hvx_tvlut_unpack_8triads(packed + ch * 5u, c, m1f, m0f, m07, m03, m01);
            const HVX_Vector * lt = luts + ch * 8u;
            #pragma unroll(8)
            for (uint32_t g = 0; g < 8u; ++g) {
                HVX_VectorPair d = Q6_Wh_vlut16_VbVhR(c[g], lt[g], 0);
                d = Q6_Wh_vlut16or_WhVbVhR(d, c[g], lt[g], 1);
                acc_e = Q6_Vh_vadd_VhVh(acc_e, Q6_V_lo_W(d));
                acc_o = Q6_Vh_vadd_VhVh(acc_o, Q6_V_hi_W(d));
            }
        }
        hvx_tvlut_widen_acc_i16_to_i32(acc_e, acc_o, &w0, &w1, &w2, &w3);
    }

    HVX_Vector * ov = (HVX_Vector *) out32;
    ov[0] = w0;
    ov[1] = w1;
    ov[2] = w2;
    ov[3] = w3;
}

// T-SAR register-resident HVX GEMV: builds each 27-entry vlut16 in HVX registers on the fly
// (zero LUT memory footprint in VTCM/L1D) with overflow-proof chunked int16->int32 accumulation.
static inline void hvx_tvlut_tsar_gemv_128x1_i32(
        int32_t * __restrict__ out32,
        const HVX_Vector * __restrict__ packed,
        const int8_t * __restrict__ act,
        uint32_t K) {
    const HVX_Vector m1f = Q6_Vb_vsplat_R(0x1F);
    const HVX_Vector m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector m07 = Q6_Vb_vsplat_R(0x07);
    const HVX_Vector m03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector m01 = Q6_Vb_vsplat_R(0x01);

    const HVX_Vector c0 = *(const HVX_Vector *) hvx_tvlut_tsar_c0;
    const HVX_Vector c1 = *(const HVX_Vector *) hvx_tvlut_tsar_c1;
    const HVX_Vector c2 = *(const HVX_Vector *) hvx_tvlut_tsar_c2;

    const uint32_t n_chunks      = (K + HVX_TVLUT_CHUNK_K - 1u) / HVX_TVLUT_CHUNK_K;
    const uint32_t n_full_chunks = K / HVX_TVLUT_CHUNK_K;

    HVX_Vector w0 = Q6_V_vzero(), w1 = Q6_V_vzero(), w2 = Q6_V_vzero(), w3 = Q6_V_vzero();

    for (uint32_t ch0 = 0; ch0 < n_chunks; ch0 += HVX_TVLUT_MAX_I16_CHUNKS) {
        const uint32_t ch1 = (ch0 + HVX_TVLUT_MAX_I16_CHUNKS < n_chunks) ? (ch0 + HVX_TVLUT_MAX_I16_CHUNKS) : n_chunks;
        HVX_Vector acc_e = Q6_V_vzero();
        HVX_Vector acc_o = Q6_V_vzero();
        for (uint32_t ch = ch0; ch < ch1; ++ch) {
            HVX_Vector codes[8];
            hvx_tvlut_unpack_8triads(packed + ch * 5u, codes, m1f, m0f, m07, m03, m01);
            const uint32_t base_k = ch * HVX_TVLUT_CHUNK_K;
            if (ch < n_full_chunks) {
                const int8_t * a = act + base_k;
                #pragma unroll(8)
                for (uint32_t g = 0; g < 8u; ++g) {
                    const HVX_Vector lut = hvx_tvlut_build_lut16_hvx_basis(c0, c1, c2, a[3u * g + 0u], a[3u * g + 1u], a[3u * g + 2u]);
                    HVX_VectorPair d = Q6_Wh_vlut16_VbVhR(codes[g], lut, 0);
                    d = Q6_Wh_vlut16or_WhVbVhR(d, codes[g], lut, 1);
                    acc_e = Q6_Vh_vadd_VhVh(acc_e, Q6_V_lo_W(d));
                    acc_o = Q6_Vh_vadd_VhVh(acc_o, Q6_V_hi_W(d));
                }
            } else {
                for (uint32_t g = 0; g < 8u; ++g) {
                    const uint32_t k0 = base_k + 3u * g;
                    const int8_t a0 = (k0 + 0u < K) ? act[k0 + 0u] : 0;
                    const int8_t a1 = (k0 + 1u < K) ? act[k0 + 1u] : 0;
                    const int8_t a2 = (k0 + 2u < K) ? act[k0 + 2u] : 0;
                    const HVX_Vector lut = hvx_tvlut_build_lut16_hvx_basis(c0, c1, c2, a0, a1, a2);
                    HVX_VectorPair d = Q6_Wh_vlut16_VbVhR(codes[g], lut, 0);
                    d = Q6_Wh_vlut16or_WhVbVhR(d, codes[g], lut, 1);
                    acc_e = Q6_Vh_vadd_VhVh(acc_e, Q6_V_lo_W(d));
                    acc_o = Q6_Vh_vadd_VhVh(acc_o, Q6_V_hi_W(d));
                }
            }
        }
        hvx_tvlut_widen_acc_i16_to_i32(acc_e, acc_o, &w0, &w1, &w2, &w3);
    }

    HVX_Vector * ov = (HVX_Vector *) out32;
    ov[0] = w0;
    ov[1] = w1;
    ov[2] = w2;
    ov[3] = w3;
}

// Overflow-proof batched N=4 HVX vlut16 multiply-free GEMV (speculative/MTP/micro-batch):
// amortizes weight tile loads and 5-bit unpacks across 4 tokens simultaneously -> int32[4][128].
static inline void hvx_tvlut_gemv_128x4_i32(
        int32_t * __restrict__ out32,
        const HVX_Vector * __restrict__ packed,
        const HVX_Vector * __restrict__ luts0,
        const HVX_Vector * __restrict__ luts1,
        const HVX_Vector * __restrict__ luts2,
        const HVX_Vector * __restrict__ luts3,
        uint32_t n_chunks) {
    const HVX_Vector m1f = Q6_Vb_vsplat_R(0x1F);
    const HVX_Vector m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector m07 = Q6_Vb_vsplat_R(0x07);
    const HVX_Vector m03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector m01 = Q6_Vb_vsplat_R(0x01);

    HVX_Vector w[4][4];
    for (int t = 0; t < 4; ++t) {
        w[t][0] = Q6_V_vzero(); w[t][1] = Q6_V_vzero();
        w[t][2] = Q6_V_vzero(); w[t][3] = Q6_V_vzero();
    }

    for (uint32_t ch0 = 0; ch0 < n_chunks; ch0 += HVX_TVLUT_MAX_I16_CHUNKS) {
        const uint32_t ch1 = (ch0 + HVX_TVLUT_MAX_I16_CHUNKS < n_chunks) ? (ch0 + HVX_TVLUT_MAX_I16_CHUNKS) : n_chunks;
        HVX_Vector e0 = Q6_V_vzero(), o0 = Q6_V_vzero();
        HVX_Vector e1 = Q6_V_vzero(), o1 = Q6_V_vzero();
        HVX_Vector e2 = Q6_V_vzero(), o2 = Q6_V_vzero();
        HVX_Vector e3 = Q6_V_vzero(), o3 = Q6_V_vzero();
        for (uint32_t ch = ch0; ch < ch1; ++ch) {
            HVX_Vector c[8];
            hvx_tvlut_unpack_8triads(packed + ch * 5u, c, m1f, m0f, m07, m03, m01);
            const uint32_t off = ch * 8u;
            for (uint32_t g = 0; g < 8u; ++g) {
                const HVX_Vector cg = c[g];
                HVX_VectorPair d0 = Q6_Wh_vlut16or_WhVbVhR(Q6_Wh_vlut16_VbVhR(cg, luts0[off + g], 0), cg, luts0[off + g], 1);
                e0 = Q6_Vh_vadd_VhVh(e0, Q6_V_lo_W(d0));
                o0 = Q6_Vh_vadd_VhVh(o0, Q6_V_hi_W(d0));
                HVX_VectorPair d1 = Q6_Wh_vlut16or_WhVbVhR(Q6_Wh_vlut16_VbVhR(cg, luts1[off + g], 0), cg, luts1[off + g], 1);
                e1 = Q6_Vh_vadd_VhVh(e1, Q6_V_lo_W(d1));
                o1 = Q6_Vh_vadd_VhVh(o1, Q6_V_hi_W(d1));
                HVX_VectorPair d2 = Q6_Wh_vlut16or_WhVbVhR(Q6_Wh_vlut16_VbVhR(cg, luts2[off + g], 0), cg, luts2[off + g], 1);
                e2 = Q6_Vh_vadd_VhVh(e2, Q6_V_lo_W(d2));
                o2 = Q6_Vh_vadd_VhVh(o2, Q6_V_hi_W(d2));
                HVX_VectorPair d3 = Q6_Wh_vlut16or_WhVbVhR(Q6_Wh_vlut16_VbVhR(cg, luts3[off + g], 0), cg, luts3[off + g], 1);
                e3 = Q6_Vh_vadd_VhVh(e3, Q6_V_lo_W(d3));
                o3 = Q6_Vh_vadd_VhVh(o3, Q6_V_hi_W(d3));
            }
        }
        hvx_tvlut_widen_acc_i16_to_i32(e0, o0, &w[0][0], &w[0][1], &w[0][2], &w[0][3]);
        hvx_tvlut_widen_acc_i16_to_i32(e1, o1, &w[1][0], &w[1][1], &w[1][2], &w[1][3]);
        hvx_tvlut_widen_acc_i16_to_i32(e2, o2, &w[2][0], &w[2][1], &w[2][2], &w[2][3]);
        hvx_tvlut_widen_acc_i16_to_i32(e3, o3, &w[3][0], &w[3][1], &w[3][2], &w[3][3]);
    }

    HVX_Vector * ov = (HVX_Vector *) out32;
    for (int t = 0; t < 4; ++t) {
        ov[4 * t + 0] = w[t][0];
        ov[4 * t + 1] = w[t][1];
        ov[4 * t + 2] = w[t][2];
        ov[4 * t + 3] = w[t][3];
    }
}

static inline void hvx_tvlut_widen_acc_i16_to_mem(
        HVX_Vector acc_e, HVX_Vector acc_o,
        HVX_Vector * __restrict__ dst4,
        int accumulate) {
    const HVX_VectorPair ord = Q6_W_vshuff_VVR(acc_o, acc_e, -2);
    const HVX_VectorPair p01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(ord));
    const HVX_VectorPair p23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(ord));
    if (accumulate) {
        dst4[0] = Q6_Vw_vadd_VwVw(dst4[0], Q6_V_lo_W(p01));
        dst4[1] = Q6_Vw_vadd_VwVw(dst4[1], Q6_V_hi_W(p01));
        dst4[2] = Q6_Vw_vadd_VwVw(dst4[2], Q6_V_lo_W(p23));
        dst4[3] = Q6_Vw_vadd_VwVw(dst4[3], Q6_V_hi_W(p23));
    } else {
        dst4[0] = Q6_V_lo_W(p01);
        dst4[1] = Q6_V_hi_W(p01);
        dst4[2] = Q6_V_lo_W(p23);
        dst4[3] = Q6_V_hi_W(p23);
    }
}

// T-SAR zero-LUT batched N=4 HVX GEMM (speculative/MTP decode): amortizes 5-vector weight loads
// and 8-triad 5-bit unpacks across 4 tokens while building 27-entry vlut16 tables in HVX registers
// (0 B LUT footprint in VTCM/L1D) and flushing int32 accumulators directly to out32 per 192-col block.
static inline void hvx_tvlut_tsar_gemv_128x4_i32(
        int32_t * __restrict__ out32,
        const HVX_Vector * __restrict__ packed,
        const int8_t * __restrict__ act0,
        const int8_t * __restrict__ act1,
        const int8_t * __restrict__ act2,
        const int8_t * __restrict__ act3,
        uint32_t K) {
    const HVX_Vector m1f = Q6_Vb_vsplat_R(0x1F);
    const HVX_Vector m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector m07 = Q6_Vb_vsplat_R(0x07);
    const HVX_Vector m03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector m01 = Q6_Vb_vsplat_R(0x01);

    const HVX_Vector c0 = *(const HVX_Vector *) hvx_tvlut_tsar_c0;
    const HVX_Vector c1 = *(const HVX_Vector *) hvx_tvlut_tsar_c1;
    const HVX_Vector c2 = *(const HVX_Vector *) hvx_tvlut_tsar_c2;

    const uint32_t n_chunks      = (K + HVX_TVLUT_CHUNK_K - 1u) / HVX_TVLUT_CHUNK_K;
    const uint32_t n_full_chunks = K / HVX_TVLUT_CHUNK_K;
    HVX_Vector * ov = (HVX_Vector *) out32;

    if (n_chunks == 0u) {
        const HVX_Vector z = Q6_V_vzero();
        for (uint32_t i = 0; i < 16u; ++i) {
            ov[i] = z;
        }
        return;
    }

    for (uint32_t ch0 = 0; ch0 < n_chunks; ch0 += HVX_TVLUT_MAX_I16_CHUNKS) {
        const uint32_t ch1 = (ch0 + HVX_TVLUT_MAX_I16_CHUNKS < n_chunks) ? (ch0 + HVX_TVLUT_MAX_I16_CHUNKS) : n_chunks;
        HVX_Vector e0 = Q6_V_vzero(), o0 = Q6_V_vzero();
        HVX_Vector e1 = Q6_V_vzero(), o1 = Q6_V_vzero();
        HVX_Vector e2 = Q6_V_vzero(), o2 = Q6_V_vzero();
        HVX_Vector e3 = Q6_V_vzero(), o3 = Q6_V_vzero();

        for (uint32_t ch = ch0; ch < ch1; ++ch) {
            HVX_Vector codes[8];
            hvx_tvlut_unpack_8triads(packed + ch * 5u, codes, m1f, m0f, m07, m03, m01);
            const uint32_t base_k = ch * HVX_TVLUT_CHUNK_K;
            if (ch < n_full_chunks) {
                const int8_t * a0p = act0 + base_k;
                const int8_t * a1p = act1 + base_k;
                const int8_t * a2p = act2 + base_k;
                const int8_t * a3p = act3 + base_k;
                #pragma unroll(8)
                for (uint32_t g = 0; g < 8u; ++g) {
                    const HVX_Vector cg = codes[g];
                    const uint32_t off = 3u * g;
                    {
                        const HVX_Vector lt = hvx_tvlut_build_lut16_hvx_basis(c0, c1, c2, a0p[off + 0u], a0p[off + 1u], a0p[off + 2u]);
                        HVX_VectorPair d = Q6_Wh_vlut16or_WhVbVhR(Q6_Wh_vlut16_VbVhR(cg, lt, 0), cg, lt, 1);
                        e0 = Q6_Vh_vadd_VhVh(e0, Q6_V_lo_W(d));
                        o0 = Q6_Vh_vadd_VhVh(o0, Q6_V_hi_W(d));
                    }
                    {
                        const HVX_Vector lt = hvx_tvlut_build_lut16_hvx_basis(c0, c1, c2, a1p[off + 0u], a1p[off + 1u], a1p[off + 2u]);
                        HVX_VectorPair d = Q6_Wh_vlut16or_WhVbVhR(Q6_Wh_vlut16_VbVhR(cg, lt, 0), cg, lt, 1);
                        e1 = Q6_Vh_vadd_VhVh(e1, Q6_V_lo_W(d));
                        o1 = Q6_Vh_vadd_VhVh(o1, Q6_V_hi_W(d));
                    }
                    {
                        const HVX_Vector lt = hvx_tvlut_build_lut16_hvx_basis(c0, c1, c2, a2p[off + 0u], a2p[off + 1u], a2p[off + 2u]);
                        HVX_VectorPair d = Q6_Wh_vlut16or_WhVbVhR(Q6_Wh_vlut16_VbVhR(cg, lt, 0), cg, lt, 1);
                        e2 = Q6_Vh_vadd_VhVh(e2, Q6_V_lo_W(d));
                        o2 = Q6_Vh_vadd_VhVh(o2, Q6_V_hi_W(d));
                    }
                    {
                        const HVX_Vector lt = hvx_tvlut_build_lut16_hvx_basis(c0, c1, c2, a3p[off + 0u], a3p[off + 1u], a3p[off + 2u]);
                        HVX_VectorPair d = Q6_Wh_vlut16or_WhVbVhR(Q6_Wh_vlut16_VbVhR(cg, lt, 0), cg, lt, 1);
                        e3 = Q6_Vh_vadd_VhVh(e3, Q6_V_lo_W(d));
                        o3 = Q6_Vh_vadd_VhVh(o3, Q6_V_hi_W(d));
                    }
                }
            } else {
                for (uint32_t g = 0; g < 8u; ++g) {
                    const HVX_Vector cg = codes[g];
                    const uint32_t k0 = base_k + 3u * g;
                    {
                        const int8_t x0 = (k0 + 0u < K) ? act0[k0 + 0u] : 0;
                        const int8_t x1 = (k0 + 1u < K) ? act0[k0 + 1u] : 0;
                        const int8_t x2 = (k0 + 2u < K) ? act0[k0 + 2u] : 0;
                        const HVX_Vector lt = hvx_tvlut_build_lut16_hvx_basis(c0, c1, c2, x0, x1, x2);
                        HVX_VectorPair d = Q6_Wh_vlut16or_WhVbVhR(Q6_Wh_vlut16_VbVhR(cg, lt, 0), cg, lt, 1);
                        e0 = Q6_Vh_vadd_VhVh(e0, Q6_V_lo_W(d));
                        o0 = Q6_Vh_vadd_VhVh(o0, Q6_V_hi_W(d));
                    }
                    {
                        const int8_t x0 = (k0 + 0u < K) ? act1[k0 + 0u] : 0;
                        const int8_t x1 = (k0 + 1u < K) ? act1[k0 + 1u] : 0;
                        const int8_t x2 = (k0 + 2u < K) ? act1[k0 + 2u] : 0;
                        const HVX_Vector lt = hvx_tvlut_build_lut16_hvx_basis(c0, c1, c2, x0, x1, x2);
                        HVX_VectorPair d = Q6_Wh_vlut16or_WhVbVhR(Q6_Wh_vlut16_VbVhR(cg, lt, 0), cg, lt, 1);
                        e1 = Q6_Vh_vadd_VhVh(e1, Q6_V_lo_W(d));
                        o1 = Q6_Vh_vadd_VhVh(o1, Q6_V_hi_W(d));
                    }
                    {
                        const int8_t x0 = (k0 + 0u < K) ? act2[k0 + 0u] : 0;
                        const int8_t x1 = (k0 + 1u < K) ? act2[k0 + 1u] : 0;
                        const int8_t x2 = (k0 + 2u < K) ? act2[k0 + 2u] : 0;
                        const HVX_Vector lt = hvx_tvlut_build_lut16_hvx_basis(c0, c1, c2, x0, x1, x2);
                        HVX_VectorPair d = Q6_Wh_vlut16or_WhVbVhR(Q6_Wh_vlut16_VbVhR(cg, lt, 0), cg, lt, 1);
                        e2 = Q6_Vh_vadd_VhVh(e2, Q6_V_lo_W(d));
                        o2 = Q6_Vh_vadd_VhVh(o2, Q6_V_hi_W(d));
                    }
                    {
                        const int8_t x0 = (k0 + 0u < K) ? act3[k0 + 0u] : 0;
                        const int8_t x1 = (k0 + 1u < K) ? act3[k0 + 1u] : 0;
                        const int8_t x2 = (k0 + 2u < K) ? act3[k0 + 2u] : 0;
                        const HVX_Vector lt = hvx_tvlut_build_lut16_hvx_basis(c0, c1, c2, x0, x1, x2);
                        HVX_VectorPair d = Q6_Wh_vlut16or_WhVbVhR(Q6_Wh_vlut16_VbVhR(cg, lt, 0), cg, lt, 1);
                        e3 = Q6_Vh_vadd_VhVh(e3, Q6_V_lo_W(d));
                        o3 = Q6_Vh_vadd_VhVh(o3, Q6_V_hi_W(d));
                    }
                }
            }
        }
        const int acc = (ch0 != 0u);
        hvx_tvlut_widen_acc_i16_to_mem(e0, o0, ov + 0,  acc);
        hvx_tvlut_widen_acc_i16_to_mem(e1, o1, ov + 4,  acc);
        hvx_tvlut_widen_acc_i16_to_mem(e2, o2, ov + 8,  acc);
        hvx_tvlut_widen_acc_i16_to_mem(e3, o3, ov + 12, acc);
    }
}

static inline HVX_Vector hvx_tvlut_splat_f32(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    return Q6_V_vsplat_R((int32_t) u);
}

static inline HVX_Vector hvx_tvlut_sanitize_f32_hvx(HVX_Vector v) {
    const HVX_Vector     exp_mask = Q6_V_vsplat_R(0x7F800000);
    const HVX_VectorPred bad      = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v, exp_mask), exp_mask);
    return Q6_V_vmux_QVV(bad, Q6_V_vzero(), v);
}

static inline HVX_Vector hvx_tvlut_mul_f32_hvx(HVX_Vector a, HVX_Vector b) {
#if __HVX_ARCH__ >= 79
    return Q6_Vsf_vmpy_VsfVsf(a, b);
#else
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
#endif
}

static inline HVX_Vector hvx_tvlut_add_f32_hvx(HVX_Vector a, HVX_Vector b) {
#if __HVX_ARCH__ >= 79
    return Q6_Vsf_vadd_VsfVsf(a, b);
#else
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
#endif
}

// HVX vectorized FP32 scale + optional bias epilogue for 1.67-bpw ternary tiles (0 spills, NaN/Inf sanitized).
static inline void hvx_tvlut_apply_scale_bias_f32_hvx(
        float * __restrict__ acc_f32,
        const int32_t * __restrict__ dot_i32,
        const float * __restrict__ d_row,
        const float * __restrict__ bias_opt,
        float act_scale,
        uint32_t valid_rows) {
    if (acc_f32 == NULL || dot_i32 == NULL || d_row == NULL ||
        valid_rows == 0u || !hvx_tvlut_isfinite_f32(act_scale)) {
        return;
    }
    const uint32_t   rows  = (valid_rows < HVX_TVLUT_M) ? valid_rows : HVX_TVLUT_M;
    const HVX_Vector v_asc = hvx_tvlut_splat_f32(act_scale);
    const uint32_t   nvec  = rows >> 5;
    const uint32_t   nloe  = rows & 31u;
    for (uint32_t i = 0; i < nvec; ++i) {
        const uint32_t off = i << 5;
        HVX_Vector vdot = Q6_Vsf_equals_Vw(*(const HVX_UVector *) (dot_i32 + off));
        HVX_Vector vd   = hvx_tvlut_sanitize_f32_hvx(*(const HVX_UVector *) (d_row + off));
        HVX_Vector vacc = hvx_tvlut_sanitize_f32_hvx(*(const HVX_UVector *) (acc_f32 + off));
        HVX_Vector term = hvx_tvlut_mul_f32_hvx(hvx_tvlut_mul_f32_hvx(vd, v_asc), vdot);
        HVX_Vector out  = hvx_tvlut_add_f32_hvx(vacc, term);
        if (bias_opt != NULL) {
            out = hvx_tvlut_add_f32_hvx(out, hvx_tvlut_sanitize_f32_hvx(*(const HVX_UVector *) (bias_opt + off)));
        }
        *(HVX_UVector *) (acc_f32 + off) = hvx_tvlut_sanitize_f32_hvx(out);
    }
    if (nloe) {
        const uint32_t base = nvec << 5;
        hvx_tvlut_apply_scale_bias_f32(
            acc_f32 + base, dot_i32 + base, d_row + base,
            bias_opt != NULL ? (bias_opt + base) : NULL, act_scale, nloe);
    }
}

#endif // __HVX_ARCH__

#ifdef __cplusplus
}
#endif

#endif // HVX_TERNARY_VLUT_H
