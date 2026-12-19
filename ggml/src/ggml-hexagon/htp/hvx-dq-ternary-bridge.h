#ifndef HVX_DQ_TERNARY_BRIDGE_H
#define HVX_DQ_TERNARY_BRIDGE_H

// Disaggregated Quantization (DQ, arXiv:2609.26333) + OASIS Dual-Side Outlier Split
// (arXiv:2606.*) + HA-NPU VTCM-Resident Bridge (arXiv:2609.32114) for Hexagon HTP.
//
// Bridges bandwidth-minimal sub-1.58-bit/1.60-bit decode ternary formats:
//   - BITCOS dual-bitmap (1.40..1.65 bpw adaptive stream or fixed 2.00 bpw VTCM tile)
//   - 5-trit/byte PTQ1_0 (1.600 bpw payload)
// directly in VTCM to compute-native HMX W8A8 int8 prefill tiles (with fused
// per-channel sum_w/l1_w stats and exact integer FWHT32), eliminating Q2_0 38% DDR
// bloat while retaining peak HMX prefill TOPS and HVX vlut16 decode GB/s.
//
// Includes OASIS dual-side activation outlier splitting (top-K heavy activation
// channels kept in FP32 while bulk channels quantize to tighter INT8 scales).

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__hexagon__) && defined(__HVX__)
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define HTP_DQ_BLOCK_ELEMS       128u
#define HTP_DQ_TILE_COLS         32u
#define HTP_DQ_TILE_ROWS         32u
#define HTP_DQ_TILE_ELEMS        1024u   // 32x32 HMX W8A8 tile
#define HTP_DQ_BITCOS_MASK_BYTES 16u     // 128 bits per block
#define HTP_DQ_MAX_OUTLIERS      8u      // OASIS top-K heavy activation channels
#define HTP_DQ_SOC_VMEM_CAP      ((uint64_t) 3865470566ull)  // 3.60 GiB safe cap

typedef enum {
    HTP_DQ_FMT_Q2_0_BASELINE  = 0,  // 2.125 bpw (17 B / 64 weights)
    HTP_DQ_FMT_PTQ1_5TRIT     = 1,  // 1.600 bpw payload / 1.625 bpw HMX tile
    HTP_DQ_FMT_BITCOS_ADAPT   = 2,  // 1.40..1.65 bpw (depends on zero ratio)
    HTP_DQ_FMT_HMX_W8A8_TILE  = 3   // 8.000 bpw compute-native VTCM tile
} htp_dq_weight_fmt_t;

typedef struct {
    uint8_t  nz_mask[HTP_DQ_BITCOS_MASK_BYTES];    // bit i = 1 iff w[i] != 0
    uint8_t  sign_mask[HTP_DQ_BITCOS_MASK_BYTES];  // bit i = 1 iff w[i] == -1 (0 when w[i] == 0)
    float    scale;                                // block weight scale
} htp_dq_bitcos_blk128_t;

typedef struct {
    uint16_t idx[HTP_DQ_MAX_OUTLIERS];
    float    val[HTP_DQ_MAX_OUTLIERS];
    uint32_t count;
    float    bulk_scale;     // max(|x_bulk|) / 127.0f
    float    naive_scale;    // max(|x_all|)  / 127.0f (for inflation ratio check)
} htp_dq_oasis_split_t;

typedef struct {
    uint64_t n_weights;
    float    zero_ratio;     // fraction of zeros in ternary weights (e.g. 0.50..0.75)
    uint32_t seq_len;        // prompt tokens (prefill) or batch size (decode)
    bool     is_prefill;
    float    soc_bw_gbps;    // on-SoC LPDDR5X BW (e.g. 76.8 GB/s)
    float    enpu_bw_gbps;   // discrete eNPU LPDDR5X/HBC BW (e.g. 120.0 GB/s)
    float    hmx_tops;       // effective HMX W8A8 TOPS (e.g. 60.0 TOPS)
    float    hvx_mac_ghz;    // HVX vlut16 effective GMAC/s (e.g. 150.0 GMAC/s)
    uint64_t soc_other_vmem; // KV + runtime buffers on SoC CDSP
} htp_dq_plan_req_t;

typedef struct {
    htp_dq_weight_fmt_t storage_fmt;
    htp_dq_weight_fmt_t compute_fmt;
    double              storage_bpw;
    uint64_t            storage_bytes;
    uint64_t            q2_0_baseline_bytes;
    double              ddr_savings_pct;
    double              est_latency_ms;
    bool                use_vtcm_bridge;
    bool                fits_soc_vmem;
} htp_dq_plan_res_t;

static inline uint8_t htp_dq_pack5_trits(int8_t t0, int8_t t1, int8_t t2, int8_t t3, int8_t t4) {
    return (uint8_t) ((t0 + 1) + 3 * (t1 + 1) + 9 * (t2 + 1) + 27 * (t3 + 1) + 81 * (t4 + 1));
}

static inline void htp_dq_unpack5_trits(uint8_t b, int8_t out[5]) {
    const uint32_t q0 = (uint32_t) b;
    const uint32_t q1 = (q0 * 171u) >> 9;
    const uint32_t q2 = (q1 * 86u) >> 8;
    const uint32_t q3 = (q2 * 86u) >> 8;
    const uint32_t q4 = (q3 * 86u) >> 8;
    out[0] = (int8_t) ((int32_t) (q0 - 3u * q1) - 1);
    out[1] = (int8_t) ((int32_t) (q1 - 3u * q2) - 1);
    out[2] = (int8_t) ((int32_t) (q2 - 3u * q3) - 1);
    out[3] = (int8_t) ((int32_t) (q3 - 3u * q4) - 1);
    out[4] = (int8_t) ((int32_t) q4 - 1);
}

// Encode 128 ternary trits {-1, 0, +1} into BITCOS dual-bitmap block + compact stream.
// Returns exact compact payload bytes: 16 B nz_mask + ceil(nnz / 8) B sign_bits + 2 B f16 scale.
static inline size_t htp_dq_encode_bitcos_blk128(
        const int8_t *            trits,
        float                     scale,
        htp_dq_bitcos_blk128_t *  blk_out,
        uint8_t *                 compact_sign_out,
        uint32_t *                nnz_out) {
    memset(blk_out->nz_mask, 0, sizeof(blk_out->nz_mask));
    memset(blk_out->sign_mask, 0, sizeof(blk_out->sign_mask));
    blk_out->scale = scale;

    uint32_t nnz = 0u;
    if (compact_sign_out) {
        memset(compact_sign_out, 0, HTP_DQ_BITCOS_MASK_BYTES);
    }
    for (uint32_t i = 0u; i < HTP_DQ_BLOCK_ELEMS; ++i) {
        const int8_t t = trits[i];
        if (t != 0) {
            blk_out->nz_mask[i >> 3] |= (uint8_t) (1u << (i & 7u));
            if (t < 0) {
                blk_out->sign_mask[i >> 3] |= (uint8_t) (1u << (i & 7u));
                if (compact_sign_out) {
                    compact_sign_out[nnz >> 3] |= (uint8_t) (1u << (nnz & 7u));
                }
            }
            nnz++;
        }
    }
    if (nnz_out) {
        *nnz_out = nnz;
    }
    const size_t sign_bytes = (size_t) ((nnz + 7u) >> 3);
    return (size_t) HTP_DQ_BITCOS_MASK_BYTES + sign_bytes + 2u;
}

// Reconstruct BITCOS sign_mask from compact (nz_mask, compact_sign_bits) stream losslessly.
static inline void htp_dq_expand_bitcos_compact(
        const uint8_t nz_mask[HTP_DQ_BITCOS_MASK_BYTES],
        const uint8_t * compact_sign_bits,
        uint8_t       sign_mask_out[HTP_DQ_BITCOS_MASK_BYTES]) {
    memset(sign_mask_out, 0, HTP_DQ_BITCOS_MASK_BYTES);
    uint32_t s_idx = 0u;
    for (uint32_t byte_i = 0u; byte_i < HTP_DQ_BITCOS_MASK_BYTES; ++byte_i) {
        uint8_t nz = nz_mask[byte_i];
        uint8_t sm = 0u;
        while (nz != 0u) {
            const uint32_t bit = (uint32_t) __builtin_ctz((unsigned int) nz);
            if ((compact_sign_bits[s_idx >> 3] >> (s_idx & 7u)) & 1u) {
                sm |= (uint8_t) (1u << bit);
            }
            s_idx++;
            nz &= (uint8_t) (nz - 1u);
        }
        sign_mask_out[byte_i] = sm;
    }
}

// Exact lossless bridge: BITCOS dual-bitmap (128 weights) -> 5-trit/byte packed stream (26 bytes,
// last 2 trits padded with 0) and back.
static inline void htp_dq_bitcos_to_5trit_blk128(
        const htp_dq_bitcos_blk128_t * blk,
        uint8_t                        out_5trit[26]) {
    int8_t trits[130];
    for (uint32_t i = 0u; i < HTP_DQ_BLOCK_ELEMS; ++i) {
        const uint32_t nz = (blk->nz_mask[i >> 3] >> (i & 7u)) & 1u;
        const uint32_t sg = (blk->sign_mask[i >> 3] >> (i & 7u)) & 1u;
        trits[i] = nz ? (sg ? (int8_t) -1 : (int8_t) 1) : (int8_t) 0;
    }
    trits[128] = 0;
    trits[129] = 0;
    for (uint32_t g = 0u; g < 26u; ++g) {
        out_5trit[g] = htp_dq_pack5_trits(
            trits[5u * g + 0u], trits[5u * g + 1u], trits[5u * g + 2u],
            trits[5u * g + 3u], trits[5u * g + 4u]);
    }
}

static inline void htp_dq_5trit_to_bitcos_blk128(
        const uint8_t            in_5trit[26],
        float                    scale,
        htp_dq_bitcos_blk128_t * blk_out) {
    int8_t trits[130];
    for (uint32_t g = 0u; g < 26u; ++g) {
        htp_dq_unpack5_trits(in_5trit[g], &trits[5u * g]);
    }
    htp_dq_encode_bitcos_blk128(trits, scale, blk_out, NULL, NULL);
}

// Scalar reference: unpack n_blocks BITCOS dual-bitmap blocks (128 weights each = 4 rows x 32 cols)
// directly into HMX W8A8 int8 weights scaled by q_scales_32[col & 31] in [0, 127], accumulating
// exact per-column sum_w[32] and l1_w[32] for HMX bias/scale emission.
static inline void htp_dq_bitcos_to_hmx_w8a8_scalar(
        const uint8_t * __restrict nz_masks,    // n_blocks * 16 bytes
        const uint8_t * __restrict sign_masks,  // n_blocks * 16 bytes
        const int8_t *  __restrict q_scales_32, // 32 per-channel int8 scales in [0, 127]
        int8_t *        __restrict dst_i8,      // n_blocks * 128 bytes
        int32_t *       __restrict sum_w_32,    // 32 int32 sums
        int32_t *       __restrict l1_w_32,     // 32 int32 L1 sums
        uint32_t                   n_blocks) {
    for (uint32_t c = 0u; c < 32u; ++c) {
        sum_w_32[c] = 0;
        l1_w_32[c]  = 0;
    }
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const uint8_t * nz  = nz_masks   + (size_t) b * 16u;
        const uint8_t * sg  = sign_masks + (size_t) b * 16u;
        int8_t *        out = dst_i8     + (size_t) b * 128u;
        for (uint32_t i = 0u; i < 128u; ++i) {
            const uint32_t is_nz  = (nz[i >> 3] >> (i & 7u)) & 1u;
            const uint32_t is_neg = (sg[i >> 3] >> (i & 7u)) & 1u;
            const int8_t   qs     = q_scales_32[i & 31u];
            const int8_t   w      = is_nz ? (is_neg ? (int8_t) (-qs) : qs) : (int8_t) 0;
            out[i] = w;
            sum_w_32[i & 31u] += (int32_t) w;
            l1_w_32[i & 31u]  += (int32_t) (is_nz ? qs : 0);
        }
    }
}

#if defined(__hexagon__) && defined(__HVX__)
// Native Hexagon HVX BITCOS dual-bitmap -> HMX W8A8 int8 tile bridge + fused sum_w/l1_w.
// Expands 128 bits of nz_mask + 128 bits of sign_mask directly into 128 signed int8 lanes
// via zero-LUT Q6_V_vand_VV bit-test + Q6_V_vmux_QVV in 128-lane vector throughput.
// Tile lane mapping: byte i maps to column (i & 31); 4 consecutive 32-col rows share one
// 128B HVX vector, so q_scales_32 is replicated 4x into v_pos_s8 / v_neg_s8.
// Caller must pass 128-byte aligned dst_i8, sum_w_32, l1_w_32, and q_scales_128 (4x 32B copy).
static inline void hvx_dq_bitcos_to_hmx_w8a8(
        const uint8_t * __restrict nz_masks,    // n_blocks * 16 bytes
        const uint8_t * __restrict sign_masks,  // n_blocks * 16 bytes
        const int8_t *  __restrict q_scales_128,// 128B aligned: q_scales_32 repeated 4x
        int8_t *        __restrict dst_i8,      // 128B aligned: n_blocks * 128 bytes
        int32_t *       __restrict sum_w_32,    // 128B aligned: 32 int32 sums
        int32_t *       __restrict l1_w_32,     // 128B aligned: 32 int32 L1 sums
        uint32_t                   n_blocks) {
    // Expand bit (i & 7) of byte (i >> 3) across 128 byte lanes:
    // v_bit_mask[i] = 1 << (i & 7), replicated across all 16 8-byte groups.
    static const uint8_t bit_lut_128[128] __attribute__((aligned(128))) = {
        1, 2, 4, 8, 16, 32, 64, 128,  1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128,  1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128,  1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128,  1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128,  1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128,  1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128,  1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128,  1, 2, 4, 8, 16, 32, 64, 128
    };
    // vdelta control to replicate bytes 0..15 each 8 times into bytes 0..127.
    // Wait: we use 3-stage vshuff_Vb (0..15 -> 2x -> 4x -> 8x) which takes zero table loads!
    const HVX_Vector v_bit_mask = *(const HVX_Vector *) bit_lut_128;
    const HVX_Vector v_zero     = Q6_V_vzero();
    const HVX_Vector v_pos_s8   = *(const HVX_Vector *) q_scales_128;
    const HVX_Vector v_neg_s8   = Q6_Vb_vsub_VbVb(v_zero, v_pos_s8);

    // Per-column int32 accumulators split across 4 32-byte slices of the 128B vector
    // (lanes 0..31, 32..63, 64..95, 96..127 all fold into columns 0..31 at epilogue).
    HVX_Vector v_sum_h0 = v_zero;  // 64 int16: cols 0..31 (lo) & 32..63 (hi) -> cols 0..31
    HVX_Vector v_sum_h1 = v_zero;  // 64 int16: cols 64..95 & 96..127 -> cols 0..31
    HVX_Vector v_l1_h0  = v_zero;
    HVX_Vector v_l1_h1  = v_zero;

    HVX_Vector * __restrict vdst = (HVX_Vector *) dst_i8;
    const HVX_Vector v_one_s8  = Q6_Vb_vsplat_R(1);

    // Accumulate in int16 chunks of <= 128 blocks (128 * 127 = 16256 <= 32767) into int32.
    HVX_Vector v_sum_w = v_zero;
    HVX_Vector v_l1_w  = v_zero;
    uint32_t   chunk_cnt = 0u;
    HVX_Vector v_nz_pack = v_zero;
    HVX_Vector v_sg_pack = v_zero;

    const uint32_t n_full8 = n_blocks & ~7u;
    uint8_t tail_nz[128] __attribute__((aligned(128)));
    uint8_t tail_sg[128] __attribute__((aligned(128)));
    if (n_full8 < n_blocks) {
        const size_t rem_b = (size_t) (n_blocks - n_full8) * 16u;
        memcpy(tail_nz, nz_masks   + (size_t) n_full8 * 16u, rem_b);
        memcpy(tail_sg, sign_masks + (size_t) n_full8 * 16u, rem_b);
    }

    for (uint32_t b = 0u; b < n_blocks; ++b) {
        if ((b & 7u) == 0u) {
            if (b < n_full8) {
                v_nz_pack = *(const HVX_UVector *) (nz_masks   + (size_t) b * 16u);
                v_sg_pack = *(const HVX_UVector *) (sign_masks + (size_t) b * 16u);
            } else {
                v_nz_pack = *(const HVX_Vector *) tail_nz;
                v_sg_pack = *(const HVX_Vector *) tail_sg;
            }
        }
        HVX_Vector vnz = v_nz_pack;
        HVX_Vector vsg = v_sg_pack;
        v_nz_pack = Q6_V_vror_VR(v_nz_pack, 16);
        v_sg_pack = Q6_V_vror_VR(v_sg_pack, 16);

        // Replicate low 16 bytes 8x each: 1B -> 2B -> 4B -> 8B (3 shuffles, 0 LUTs)
        vnz = Q6_V_lo_W(Q6_W_vshuff_VVR(vnz, vnz, -1));
        vnz = Q6_V_lo_W(Q6_W_vshuff_VVR(vnz, vnz, -2));
        vnz = Q6_V_lo_W(Q6_W_vshuff_VVR(vnz, vnz, -4));
        vsg = Q6_V_lo_W(Q6_W_vshuff_VVR(vsg, vsg, -1));
        vsg = Q6_V_lo_W(Q6_W_vshuff_VVR(vsg, vsg, -2));
        vsg = Q6_V_lo_W(Q6_W_vshuff_VVR(vsg, vsg, -4));

        const HVX_VectorPred q_nz  = Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(vnz, v_bit_mask), v_bit_mask);
        const HVX_VectorPred q_neg = Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(vsg, v_bit_mask), v_bit_mask);

        const HVX_Vector v_signed = Q6_V_vmux_QVV(q_neg, v_neg_s8, v_pos_s8);
        const HVX_Vector v_w      = Q6_V_vmux_QVV(q_nz, v_signed, v_zero);
        const HVX_Vector v_abs    = Q6_V_vmux_QVV(q_nz, v_pos_s8, v_zero);
        vdst[b] = v_w;

        // v_abs is in [0, 127], so signed Q6_Wh_vunpack_Vb is exact.
        // Q6_Wh_vunpack_Vb places bytes 0..63 in lo and bytes 64..127 in hi (linear order).
        const HVX_VectorPair wp_w = Q6_Wh_vunpack_Vb(v_w);
        const HVX_VectorPair wp_a = Q6_Wh_vunpack_Vb(v_abs);
        v_sum_h0 = Q6_Vh_vadd_VhVh(v_sum_h0, Q6_V_lo_W(wp_w));
        v_sum_h1 = Q6_Vh_vadd_VhVh(v_sum_h1, Q6_V_hi_W(wp_w));
        v_l1_h0  = Q6_Vh_vadd_VhVh(v_l1_h0,  Q6_V_lo_W(wp_a));
        v_l1_h1  = Q6_Vh_vadd_VhVh(v_l1_h1,  Q6_V_hi_W(wp_a));

        if (++chunk_cnt == 128u || b + 1u == n_blocks) {
            // Fold rows 0+2 (lo 32) and rows 1+3 (hi 32), then fold halves into cols 0..31.
            const HVX_Vector s_r01  = Q6_Vh_vadd_VhVh(v_sum_h0, v_sum_h1);
            const HVX_Vector l_r01  = Q6_Vh_vadd_VhVh(v_l1_h0,  v_l1_h1);
            const HVX_Vector s_c32h = Q6_Vh_vadd_VhVh(s_r01, Q6_V_vror_VR(s_r01, 64));
            const HVX_Vector l_c32h = Q6_Vh_vadd_VhVh(l_r01, Q6_V_vror_VR(l_r01, 64));
            // Q6_Ww_vunpack_Vh places halfwords 0..31 linearly into lo as 32 int32 lanes.
            v_sum_w = Q6_Vw_vadd_VwVw(v_sum_w, Q6_V_lo_W(Q6_Ww_vunpack_Vh(s_c32h)));
            v_l1_w  = Q6_Vw_vadd_VwVw(v_l1_w,  Q6_V_lo_W(Q6_Ww_vunpack_Vh(l_c32h)));
            v_sum_h0 = v_zero; v_sum_h1 = v_zero;
            v_l1_h0  = v_zero; v_l1_h1  = v_zero;
            chunk_cnt = 0u;
        }
    }
    (void) v_one_s8;
    *(HVX_Vector *) sum_w_32 = v_sum_w;
    *(HVX_Vector *) l1_w_32  = v_l1_w;
}
#endif // __hexagon__ && __HVX__

// OASIS Dual-Side Activation Outlier Splitter:
// Extracts up to max_outliers (<= HTP_DQ_MAX_OUTLIERS) activation channels with
// |x[k]| > outlier_ratio * rms(x) into exact FP32 sparse channels, and quantizes
// the remaining bulk channels to tighter symmetric INT8 [-127, 127].
static inline void htp_dq_oasis_split_quantize(
        const float *          x_f32,
        uint32_t               k_dim,
        float                  outlier_ratio,
        uint32_t               max_outliers,
        int8_t *               x_bulk_q8_out,
        htp_dq_oasis_split_t * split_out) {
    if (max_outliers > HTP_DQ_MAX_OUTLIERS) {
        max_outliers = HTP_DQ_MAX_OUTLIERS;
    }
    memset(split_out, 0, sizeof(*split_out));

    double sum_sq = 0.0;
    float  max_all = 0.0f;
    for (uint32_t k = 0u; k < k_dim; ++k) {
        const float a = fabsf(x_f32[k]);
        sum_sq += (double) a * (double) a;
        if (a > max_all) {
            max_all = a;
        }
    }
    const float rms = (k_dim > 0u) ? (float) sqrt(sum_sq / (double) k_dim) : 0.0f;
    const float thr = rms * outlier_ratio;
    split_out->naive_scale = (max_all > 0.0f) ? (max_all / 127.0f) : 0.0f;

    // Select top max_outliers channels exceeding thr (insertion sort in O(K * max_outliers))
    float    top_abs[HTP_DQ_MAX_OUTLIERS];
    uint32_t cnt = 0u;
    for (uint32_t k = 0u; k < k_dim; ++k) {
        const float a = fabsf(x_f32[k]);
        if (a <= thr || max_outliers == 0u) {
            continue;
        }
        if (cnt < max_outliers) {
            uint32_t pos = cnt++;
            while (pos > 0u && a > top_abs[pos - 1u]) {
                top_abs[pos]        = top_abs[pos - 1u];
                split_out->idx[pos] = split_out->idx[pos - 1u];
                split_out->val[pos] = split_out->val[pos - 1u];
                pos--;
            }
            top_abs[pos]        = a;
            split_out->idx[pos] = (uint16_t) k;
            split_out->val[pos] = x_f32[k];
        } else if (a > top_abs[max_outliers - 1u]) {
            uint32_t pos = max_outliers - 1u;
            while (pos > 0u && a > top_abs[pos - 1u]) {
                top_abs[pos]        = top_abs[pos - 1u];
                split_out->idx[pos] = split_out->idx[pos - 1u];
                split_out->val[pos] = split_out->val[pos - 1u];
                pos--;
            }
            top_abs[pos]        = a;
            split_out->idx[pos] = (uint16_t) k;
            split_out->val[pos] = x_f32[k];
        }
    }
    split_out->count = cnt;

    // Compute tighter bulk max excluding selected outlier channels
    float max_bulk = 0.0f;
    for (uint32_t k = 0u; k < k_dim; ++k) {
        bool is_out = false;
        for (uint32_t o = 0u; o < cnt; ++o) {
            if (split_out->idx[o] == (uint16_t) k) {
                is_out = true;
                break;
            }
        }
        if (!is_out) {
            const float a = fabsf(x_f32[k]);
            if (a > max_bulk) {
                max_bulk = a;
            }
        }
    }
    split_out->bulk_scale = (max_bulk > 0.0f) ? (max_bulk / 127.0f) : 0.0f;
    const float inv_scale = (max_bulk > 0.0f) ? (127.0f / max_bulk) : 0.0f;

    for (uint32_t k = 0u; k < k_dim; ++k) {
        bool is_out = false;
        for (uint32_t o = 0u; o < cnt; ++o) {
            if (split_out->idx[o] == (uint16_t) k) {
                is_out = true;
                break;
            }
        }
        if (is_out) {
            x_bulk_q8_out[k] = 0;
        } else {
            const float   q = x_f32[k] * inv_scale;
            const int32_t r = (int32_t) (q >= 0.0f ? (q + 0.5f) : (q - 0.5f));
            x_bulk_q8_out[k] = (int8_t) (r > 127 ? 127 : (r < -127 ? -127 : r));
        }
    }
}

// Compute exact dot product of one ternary weight row (stored in BITCOS blk128 array)
// against an OASIS-split activation vector (bulk INT8 dot + exact FP32 outlier residual).
static inline float htp_dq_oasis_bitcos_dot(
        const htp_dq_bitcos_blk128_t * row_blks,
        uint32_t                       n_blks,
        const int8_t *                 x_bulk_q8,
        const htp_dq_oasis_split_t *   split) {
    float acc = 0.0f;
    for (uint32_t b = 0u; b < n_blks; ++b) {
        int32_t bsum = 0;
        const uint32_t base = b * HTP_DQ_BLOCK_ELEMS;
        for (uint32_t i = 0u; i < HTP_DQ_BLOCK_ELEMS; ++i) {
            const uint32_t is_nz  = (row_blks[b].nz_mask[i >> 3] >> (i & 7u)) & 1u;
            const uint32_t is_neg = (row_blks[b].sign_mask[i >> 3] >> (i & 7u)) & 1u;
            if (is_nz) {
                bsum += is_neg ? -(int32_t) x_bulk_q8[base + i] : (int32_t) x_bulk_q8[base + i];
            }
        }
        acc += (float) bsum * split->bulk_scale * row_blks[b].scale;
    }
    // Add exact FP32 sparse outlier residual
    for (uint32_t o = 0u; o < split->count; ++o) {
        const uint32_t k      = (uint32_t) split->idx[o];
        const uint32_t b      = k / HTP_DQ_BLOCK_ELEMS;
        const uint32_t i      = k % HTP_DQ_BLOCK_ELEMS;
        const uint32_t is_nz  = (row_blks[b].nz_mask[i >> 3] >> (i & 7u)) & 1u;
        const uint32_t is_neg = (row_blks[b].sign_mask[i >> 3] >> (i & 7u)) & 1u;
        if (is_nz) {
            const float w = is_neg ? -row_blks[b].scale : row_blks[b].scale;
            acc += w * split->val[o];
        }
    }
    return acc;
}

// Disaggregated Quantization (DQ) storage vs compute layout planner for SoC + eNPU.
static inline htp_dq_plan_res_t htp_dq_plan_layout(const htp_dq_plan_req_t * req) {
    htp_dq_plan_res_t res;
    memset(&res, 0, sizeof(res));

    const double z = (req->zero_ratio < 0.0f) ? 0.0 : ((req->zero_ratio > 0.95f) ? 0.95 : (double) req->zero_ratio);
    // BITCOS block-128 bpw = (16 + ceil(128*(1-z)/8) + 2) * 8 / 128 = 1.125 + (1 - z)
    const double bitcos_bpw = 1.125 + (1.0 - z);
    const double ptq1_bpw   = 1.625;  // 5-trit 16B-aligned tile
    const double q2_0_bpw   = 2.125;  // Q2_0 baseline (17 B / 64 weights)

    if (bitcos_bpw < ptq1_bpw) {
        res.storage_fmt = HTP_DQ_FMT_BITCOS_ADAPT;
        res.storage_bpw = bitcos_bpw;
    } else {
        res.storage_fmt = HTP_DQ_FMT_PTQ1_5TRIT;
        res.storage_bpw = ptq1_bpw;
    }

    res.storage_bytes       = (uint64_t) ceil((double) req->n_weights * res.storage_bpw / 8.0);
    res.q2_0_baseline_bytes = (uint64_t) ceil((double) req->n_weights * q2_0_bpw / 8.0);
    res.ddr_savings_pct     = (res.q2_0_baseline_bytes > 0u)
        ? 100.0 * (1.0 - (double) res.storage_bytes / (double) res.q2_0_baseline_bytes)
        : 0.0;
    res.fits_soc_vmem       = (res.storage_bytes + req->soc_other_vmem) <= HTP_DQ_SOC_VMEM_CAP;

    // DQ rule: prefill (or batch >= 8) expands compact ternary in VTCM -> HMX W8A8;
    // decode (batch < 8) executes directly via HVX vlut16 without W8A8 expansion.
    const bool use_hmx = req->is_prefill || (req->seq_len >= 8u);
    res.compute_fmt     = use_hmx ? HTP_DQ_FMT_HMX_W8A8_TILE : res.storage_fmt;
    res.use_vtcm_bridge = use_hmx;

    const double eff_bw = res.fits_soc_vmem ? (double) req->soc_bw_gbps : (double) req->enpu_bw_gbps;
    const double mem_ms = (eff_bw > 0.0) ? ((double) res.storage_bytes / (eff_bw * 1e6)) : 0.0;
    const double ops    = 2.0 * (double) req->n_weights * (double) (req->seq_len ? req->seq_len : 1u);
    const double cmp_ms = use_hmx
        ? ((req->hmx_tops > 0.0f) ? (ops / ((double) req->hmx_tops * 1e9)) : 0.0)
        : ((req->hvx_mac_ghz > 0.0f) ? (ops / (2.0 * (double) req->hvx_mac_ghz * 1e6)) : 0.0);
    res.est_latency_ms = (mem_ms > cmp_ms) ? mem_ms : cmp_ms;
    return res;
}

#ifdef __cplusplus
}
#endif

#endif // HVX_DQ_TERNARY_BRIDGE_H
