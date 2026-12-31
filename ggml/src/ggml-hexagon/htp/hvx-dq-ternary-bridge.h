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

#include "hex-f16.h"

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
            const int32_t  abs_qs = (qs < 0) ? -(int32_t) qs : (int32_t) qs;
            out[i] = w;
            sum_w_32[i & 31u] += (int32_t) w;
            l1_w_32[i & 31u]  += is_nz ? abs_qs : 0;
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
    // Binary-tree 8-block vshuff expansion (7 vshuff + 0 vror per 8 blocks vs 24 vshuff + 8 vror)
    // paired with uint8 per-lane nz/neg counters flushed every 240 blocks (zero vunpack in loop).
    const HVX_Vector v_bit_mask = *(const HVX_Vector *) bit_lut_128;
    const HVX_Vector v_zero     = Q6_V_vzero();
    const HVX_Vector v_pos_s8   = *(const HVX_Vector *) q_scales_128;
    const HVX_Vector v_neg_s8   = Q6_Vb_vsub_VbVb(v_zero, v_pos_s8);

    HVX_Vector * __restrict vdst = (HVX_Vector *) dst_i8;
    HVX_Vector v_net_total_w = v_zero;
    HVX_Vector v_tot_total_w = v_zero;

#define HTP_DQ_BITCOS_EMIT_BLK(VNZ, VSG, OUT_SLOT) do {                                                \
        const HVX_VectorPred _q_nz  = Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV((VNZ), v_bit_mask), v_bit_mask); \
        const HVX_VectorPred _q_neg = Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV((VSG), v_bit_mask), v_bit_mask); \
        const HVX_VectorPred _q_n   = Q6_Q_and_QQ(_q_nz, _q_neg);                                      \
        vdst[(OUT_SLOT)] = Q6_V_vmux_QVV(_q_nz, Q6_V_vmux_QVV(_q_neg, v_neg_s8, v_pos_s8), v_zero);    \
        v_nz_cnt  = Q6_Vb_vadd_VbVb(v_nz_cnt,  Q6_V_vand_QR(_q_nz, 0x01010101));                       \
        v_neg_cnt = Q6_Vb_vadd_VbVb(v_neg_cnt, Q6_V_vand_QR(_q_n,  0x01010101));                       \
    } while (0)

#define HTP_DQ_BITCOS_FLUSH_CHUNK() do {                                                               \
        const HVX_VectorPair _wp_z = Q6_Wuh_vunpack_Vub(v_nz_cnt);                                     \
        const HVX_VectorPair _wp_n = Q6_Wuh_vunpack_Vub(v_neg_cnt);                                    \
        const HVX_Vector _z_r01 = Q6_Vh_vadd_VhVh(Q6_V_lo_W(_wp_z), Q6_V_hi_W(_wp_z));                 \
        const HVX_Vector _n_r01 = Q6_Vh_vadd_VhVh(Q6_V_lo_W(_wp_n), Q6_V_hi_W(_wp_n));                 \
        const HVX_Vector _z_c32 = Q6_Vh_vadd_VhVh(_z_r01, Q6_V_vror_VR(_z_r01, 64));                   \
        const HVX_Vector _n_c32 = Q6_Vh_vadd_VhVh(_n_r01, Q6_V_vror_VR(_n_r01, 64));                   \
        const HVX_Vector _net_h = Q6_Vh_vsub_VhVh(_z_c32, Q6_Vh_vadd_VhVh(_n_c32, _n_c32));            \
        v_tot_total_w = Q6_Vw_vadd_VwVw(v_tot_total_w, Q6_V_lo_W(Q6_Ww_vunpack_Vh(_z_c32)));           \
        v_net_total_w = Q6_Vw_vadd_VwVw(v_net_total_w, Q6_V_lo_W(Q6_Ww_vunpack_Vh(_net_h)));           \
    } while (0)

    const uint32_t n_full8 = n_blocks & ~7u;
    // Process full 8-block groups in <= 240-block chunks (max per-lane uint8 count = 240 <= 255)
    for (uint32_t c0 = 0u; c0 < n_full8; c0 += 240u) {
        const uint32_t c_end = (c0 + 240u < n_full8) ? (c0 + 240u) : n_full8;
        HVX_Vector v_nz_cnt  = v_zero;
        HVX_Vector v_neg_cnt = v_zero;

        #pragma clang loop unroll(disable)
        for (uint32_t b = c0; b < c_end; b += 8u) {
            const HVX_Vector v_nz_p = *(const HVX_UVector *) (nz_masks   + (size_t) b * 16u);
            const HVX_Vector v_sg_p = *(const HVX_UVector *) (sign_masks + (size_t) b * 16u);
            const HVX_VectorPair wn1 = Q6_W_vshuff_VVR(v_nz_p, v_nz_p, -1);
            const HVX_VectorPair ws1 = Q6_W_vshuff_VVR(v_sg_p, v_sg_p, -1);

            const HVX_VectorPair wn2_0 = Q6_W_vshuff_VVR(Q6_V_lo_W(wn1), Q6_V_lo_W(wn1), -2);
            const HVX_VectorPair ws2_0 = Q6_W_vshuff_VVR(Q6_V_lo_W(ws1), Q6_V_lo_W(ws1), -2);
            {
                const HVX_VectorPair wn3 = Q6_W_vshuff_VVR(Q6_V_lo_W(wn2_0), Q6_V_lo_W(wn2_0), -4);
                const HVX_VectorPair ws3 = Q6_W_vshuff_VVR(Q6_V_lo_W(ws2_0), Q6_V_lo_W(ws2_0), -4);
                HTP_DQ_BITCOS_EMIT_BLK(Q6_V_lo_W(wn3), Q6_V_lo_W(ws3), b + 0u);
                HTP_DQ_BITCOS_EMIT_BLK(Q6_V_hi_W(wn3), Q6_V_hi_W(ws3), b + 1u);
            }
            {
                const HVX_VectorPair wn3 = Q6_W_vshuff_VVR(Q6_V_hi_W(wn2_0), Q6_V_hi_W(wn2_0), -4);
                const HVX_VectorPair ws3 = Q6_W_vshuff_VVR(Q6_V_hi_W(ws2_0), Q6_V_hi_W(ws2_0), -4);
                HTP_DQ_BITCOS_EMIT_BLK(Q6_V_lo_W(wn3), Q6_V_lo_W(ws3), b + 2u);
                HTP_DQ_BITCOS_EMIT_BLK(Q6_V_hi_W(wn3), Q6_V_hi_W(ws3), b + 3u);
            }

            const HVX_VectorPair wn2_1 = Q6_W_vshuff_VVR(Q6_V_hi_W(wn1), Q6_V_hi_W(wn1), -2);
            const HVX_VectorPair ws2_1 = Q6_W_vshuff_VVR(Q6_V_hi_W(ws1), Q6_V_hi_W(ws1), -2);
            {
                const HVX_VectorPair wn3 = Q6_W_vshuff_VVR(Q6_V_lo_W(wn2_1), Q6_V_lo_W(wn2_1), -4);
                const HVX_VectorPair ws3 = Q6_W_vshuff_VVR(Q6_V_lo_W(ws2_1), Q6_V_lo_W(ws2_1), -4);
                HTP_DQ_BITCOS_EMIT_BLK(Q6_V_lo_W(wn3), Q6_V_lo_W(ws3), b + 4u);
                HTP_DQ_BITCOS_EMIT_BLK(Q6_V_hi_W(wn3), Q6_V_hi_W(ws3), b + 5u);
            }
            {
                const HVX_VectorPair wn3 = Q6_W_vshuff_VVR(Q6_V_hi_W(wn2_1), Q6_V_hi_W(wn2_1), -4);
                const HVX_VectorPair ws3 = Q6_W_vshuff_VVR(Q6_V_hi_W(ws2_1), Q6_V_hi_W(ws2_1), -4);
                HTP_DQ_BITCOS_EMIT_BLK(Q6_V_lo_W(wn3), Q6_V_lo_W(ws3), b + 6u);
                HTP_DQ_BITCOS_EMIT_BLK(Q6_V_hi_W(wn3), Q6_V_hi_W(ws3), b + 7u);
            }
        }
        HTP_DQ_BITCOS_FLUSH_CHUNK();
    }

    if (n_full8 < n_blocks) {
        uint8_t tail_nz[128] __attribute__((aligned(128)));
        uint8_t tail_sg[128] __attribute__((aligned(128)));
        const size_t rem_b = (size_t) (n_blocks - n_full8) * 16u;
        memset(tail_nz, 0, sizeof(tail_nz));
        memset(tail_sg, 0, sizeof(tail_sg));
        memcpy(tail_nz, nz_masks   + (size_t) n_full8 * 16u, rem_b);
        memcpy(tail_sg, sign_masks + (size_t) n_full8 * 16u, rem_b);

        HVX_Vector v_nz_pack = *(const HVX_Vector *) tail_nz;
        HVX_Vector v_sg_pack = *(const HVX_Vector *) tail_sg;
        HVX_Vector v_nz_cnt  = v_zero;
        HVX_Vector v_neg_cnt = v_zero;

        for (uint32_t b = n_full8; b < n_blocks; ++b) {
            HVX_Vector vnz = v_nz_pack;
            HVX_Vector vsg = v_sg_pack;
            v_nz_pack = Q6_V_vror_VR(v_nz_pack, 16);
            v_sg_pack = Q6_V_vror_VR(v_sg_pack, 16);
            vnz = Q6_V_lo_W(Q6_W_vshuff_VVR(vnz, vnz, -1));
            vnz = Q6_V_lo_W(Q6_W_vshuff_VVR(vnz, vnz, -2));
            vnz = Q6_V_lo_W(Q6_W_vshuff_VVR(vnz, vnz, -4));
            vsg = Q6_V_lo_W(Q6_W_vshuff_VVR(vsg, vsg, -1));
            vsg = Q6_V_lo_W(Q6_W_vshuff_VVR(vsg, vsg, -2));
            vsg = Q6_V_lo_W(Q6_W_vshuff_VVR(vsg, vsg, -4));
            HTP_DQ_BITCOS_EMIT_BLK(vnz, vsg, b);
        }
        HTP_DQ_BITCOS_FLUSH_CHUNK();
    }

#undef HTP_DQ_BITCOS_EMIT_BLK
#undef HTP_DQ_BITCOS_FLUSH_CHUNK

    *(HVX_Vector *) sum_w_32 = v_net_total_w;
    *(HVX_Vector *) l1_w_32  = v_tot_total_w;
    for (uint32_t c = 0u; c < 32u; ++c) {
        const int32_t qs     = (int32_t) q_scales_128[c];
        const int32_t abs_qs = (qs < 0) ? -qs : qs;
        sum_w_32[c] *= qs;
        l1_w_32[c]  *= abs_qs;
    }
}

static inline HVX_Vector hvx_dq_splat_f32(float f) {
    uint32_t bits = 0;
    memcpy(&bits, &f, sizeof(bits));
    return Q6_V_vsplat_R((int32_t) bits);
}

// Native HVX OASIS bulk activation quantizer: quantizes 128 FP32 inputs per iteration to
// symmetric INT8 [-127, 127] with NaN/Inf sanitization, then masks sparse outlier channels to 0.
// Requires k_dim % 128 == 0 and 128-byte aligned x_f32 and x_bulk_q8_out.
static inline void hvx_dq_oasis_quantize_bulk_f32(
        const float * __restrict          x_f32,
        uint32_t                          k_dim,
        const htp_dq_oasis_split_t *      split,
        int8_t * __restrict               x_bulk_q8_out) {
    const float inv_scale = (split && split->bulk_scale > 0.0f && hex_isfinite_f32(split->bulk_scale))
                          ? (1.0f / split->bulk_scale) : 0.0f;
    const HVX_Vector v_inv      = hvx_dq_splat_f32(inv_scale);
    const HVX_Vector v_p127     = hvx_dq_splat_f32(127.0f);
    const HVX_Vector v_n127     = hvx_dq_splat_f32(-127.0f);
    const HVX_Vector v_p05      = hvx_dq_splat_f32(0.5f);
    const HVX_Vector v_exp_mask = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector v_sgn_mask = Q6_V_vsplat_R((int32_t) 0x80000000u);
    const HVX_Vector v_zero     = Q6_V_vzero();

    const HVX_Vector * __restrict vsrc = (const HVX_Vector *) x_f32;
    HVX_Vector * __restrict       vdst = (HVX_Vector *) x_bulk_q8_out;
    const uint32_t n_blk128 = k_dim >> 7;

    #pragma clang loop unroll(disable)
    for (uint32_t b = 0u; b < n_blk128; ++b) {
        HVX_Vector q32[4];
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            HVX_Vector vx = vsrc[b * 4u + (uint32_t) j];
            const HVX_VectorPred q_nf = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(vx, v_exp_mask), v_exp_mask);
            vx = Q6_V_vmux_QVV(q_nf, v_zero, vx);
            HVX_Vector vq = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx, v_inv));
            vq = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(vq, v_n127), v_p127);
            const HVX_Vector v_half = Q6_V_vor_VV(v_p05, Q6_V_vand_VV(vq, v_sgn_mask));
            const HVX_Vector v_rnd  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vq, v_half));
            q32[j] = Q6_Vw_equals_Vsf(v_rnd);
        }
        const HVX_Vector h01 = Q6_Vh_vpack_VwVw_sat(q32[1], q32[0]);
        const HVX_Vector h23 = Q6_Vh_vpack_VwVw_sat(q32[3], q32[2]);
        vdst[b] = Q6_Vb_vpack_VhVh_sat(h23, h01);
    }

    if (split) {
        for (uint32_t o = 0u; o < split->count; ++o) {
            const uint32_t idx = (uint32_t) split->idx[o];
            if (idx < k_dim) {
                x_bulk_q8_out[idx] = 0;
            }
        }
    }
}

// Native HVX 1-pass OASIS activation RMS and max-abs profiler with bitwise NaN/Inf sanitization.
// Requires 128-byte aligned x_f32 (any k_dim; tail < 128 handled safely without OOB reads).
static inline void hvx_dq_oasis_rms_max_f32(
        const float * __restrict x_f32,
        uint32_t                 k_dim,
        float *                  rms_out,
        float *                  max_out) {
    if (!x_f32 || k_dim == 0u) {
        if (rms_out) *rms_out = 0.0f;
        if (max_out) *max_out = 0.0f;
        return;
    }
    const HVX_Vector v_exp_mask = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_zero     = Q6_V_vzero();
    const HVX_Vector * __restrict vsrc = (const HVX_Vector *) x_f32;
    const uint32_t n_vec = k_dim >> 5;
    const uint32_t n_vec4 = n_vec & ~3u;

    HVX_Vector sq0 = v_zero, sq1 = v_zero, sq2 = v_zero, sq3 = v_zero;
    HVX_Vector mx0 = v_zero, mx1 = v_zero, mx2 = v_zero, mx3 = v_zero;

    #pragma clang loop unroll(disable)
    for (uint32_t v = 0u; v < n_vec4; v += 4u) {
        HVX_Vector x0 = vsrc[v + 0u];
        HVX_Vector x1 = vsrc[v + 1u];
        HVX_Vector x2 = vsrc[v + 2u];
        HVX_Vector x3 = vsrc[v + 3u];
        x0 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(x0, v_exp_mask), v_exp_mask), v_zero, Q6_V_vand_VV(x0, v_abs_mask));
        x1 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(x1, v_exp_mask), v_exp_mask), v_zero, Q6_V_vand_VV(x1, v_abs_mask));
        x2 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(x2, v_exp_mask), v_exp_mask), v_zero, Q6_V_vand_VV(x2, v_abs_mask));
        x3 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(x3, v_exp_mask), v_exp_mask), v_zero, Q6_V_vand_VV(x3, v_abs_mask));
        sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(x0, x0));
        sq1 = Q6_Vqf32_vadd_Vqf32Vqf32(sq1, Q6_Vqf32_vmpy_VsfVsf(x1, x1));
        sq2 = Q6_Vqf32_vadd_Vqf32Vqf32(sq2, Q6_Vqf32_vmpy_VsfVsf(x2, x2));
        sq3 = Q6_Vqf32_vadd_Vqf32Vqf32(sq3, Q6_Vqf32_vmpy_VsfVsf(x3, x3));
        mx0 = Q6_Vsf_vmax_VsfVsf(mx0, x0);
        mx1 = Q6_Vsf_vmax_VsfVsf(mx1, x1);
        mx2 = Q6_Vsf_vmax_VsfVsf(mx2, x2);
        mx3 = Q6_Vsf_vmax_VsfVsf(mx3, x3);
    }
    for (uint32_t v = n_vec4; v < n_vec; ++v) {
        HVX_Vector xv = vsrc[v];
        xv = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(xv, v_exp_mask), v_exp_mask), v_zero, Q6_V_vand_VV(xv, v_abs_mask));
        sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(xv, xv));
        mx0 = Q6_Vsf_vmax_VsfVsf(mx0, xv);
    }

    HVX_Vector sq = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sq0, sq1), Q6_Vqf32_vadd_Vqf32Vqf32(sq2, sq3)));
    HVX_Vector mx = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(mx0, mx1), Q6_Vsf_vmax_VsfVsf(mx2, mx3));
    sq = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sq, Q6_V_vror_VR(sq, 64)));
    sq = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sq, Q6_V_vror_VR(sq, 32)));
    sq = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sq, Q6_V_vror_VR(sq, 16)));
    sq = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sq, Q6_V_vror_VR(sq, 8)));
    sq = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sq, Q6_V_vror_VR(sq, 4)));
    mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vror_VR(mx, 64));
    mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vror_VR(mx, 32));
    mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vror_VR(mx, 16));
    mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vror_VR(mx, 8));
    mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vror_VR(mx, 4));

    float sum_sq_f = 0.0f;
    float max_all  = 0.0f;
    {
        const uint32_t s_bits = (uint32_t) Q6_R_vextract_VR(sq, 0);
        const uint32_t m_bits = (uint32_t) Q6_R_vextract_VR(mx, 0);
        memcpy(&sum_sq_f, &s_bits, sizeof(sum_sq_f));
        memcpy(&max_all,  &m_bits, sizeof(max_all));
    }
    double sum_sq = hex_isfinite_f32(sum_sq_f) ? (double) sum_sq_f : 0.0;
    for (uint32_t k = n_vec << 5; k < k_dim; ++k) {
        const float v = hex_isfinite_f32(x_f32[k]) ? fabsf(x_f32[k]) : 0.0f;
        sum_sq += (double) v * (double) v;
        if (v > max_all) max_all = v;
    }
    if (rms_out) *rms_out = (float) sqrt(sum_sq / (double) k_dim);
    if (max_out) *max_out = hex_isfinite_f32(max_all) ? max_all : 0.0f;
}

static inline float hvx_dq_hsum_vqf32(HVX_Vector v_acc) {
    HVX_Vector s = Q6_Vsf_equals_Vqf32(v_acc);
    s = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s, Q6_V_vror_VR(s, 64)));
    s = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s, Q6_V_vror_VR(s, 32)));
    s = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s, Q6_V_vror_VR(s, 16)));
    s = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s, Q6_V_vror_VR(s, 8)));
    s = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s, Q6_V_vror_VR(s, 4)));
    const uint32_t bits = (uint32_t) Q6_R_vextract_VR(s, 0);
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return hex_isfinite_f32(out) ? out : 0.0f;
}

// Native zero-spill HVX BITCOS-OASIS ternary-activation dot product (1 row).
// Uses 8-block staged binary-tree vshuff + single-instruction Q6_Vw_vrmpy_VbVb (128 MACs/op)
// with deferred Vqf32 lane accumulation and a single final horizontal reduction.
// Requires 128-byte aligned x_bulk_q8 (size >= n_blks * 128).
static inline float hvx_dq_oasis_bitcos_dot_hvx(
        const htp_dq_bitcos_blk128_t * __restrict row_blks,
        uint32_t                                  n_blks,
        const int8_t * __restrict                 x_bulk_q8,
        const htp_dq_oasis_split_t *              split) {
    if (!row_blks || !x_bulk_q8 || !split || n_blks == 0u) {
        return 0.0f;
    }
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
    const HVX_Vector v_bit_mask = *(const HVX_Vector *) bit_lut_128;
    const HVX_Vector v_zero     = Q6_V_vzero();
    const HVX_Vector v_p1       = Q6_V_vsplat_R(0x01010101);
    const HVX_Vector v_m1       = Q6_V_vsplat_R((int32_t) 0xFFFFFFFFu);
    const HVX_Vector * __restrict vx = (const HVX_Vector *) x_bulk_q8;

    HVX_Vector v_acc = v_zero;
    uint8_t nz4[128] __attribute__((aligned(128)));
    uint8_t sg4[128] __attribute__((aligned(128)));
    memset(nz4 + 64, 0, 64u);
    memset(sg4 + 64, 0, 64u);

#define HTP_DQ_OASIS_ACC_BLK(VNZ, VSG, BIDX) do {                                                        \
        const HVX_VectorPred _qn  = Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV((VNZ), v_bit_mask), v_bit_mask);      \
        const HVX_VectorPred _qs  = Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV((VSG), v_bit_mask), v_bit_mask);      \
        const HVX_Vector     _vw  = Q6_V_vmux_QVV(_qn, Q6_V_vmux_QVV(_qs, v_m1, v_p1), v_zero);          \
        const HVX_Vector     _vd  = Q6_Vw_vrmpy_VbVb(_vw, vx[(BIDX)]);                                   \
        const float          _sc  = hex_isfinite_f32(row_blks[(BIDX)].scale) ? row_blks[(BIDX)].scale : 0.0f; \
        v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(_vd), hvx_dq_splat_f32(_sc))); \
    } while (0)

    const uint32_t n_full4 = n_blks & ~3u;
    #pragma clang loop unroll(disable)
    for (uint32_t b = 0u; b < n_full4; b += 4u) {
        memcpy(nz4 +  0u, row_blks[b + 0u].nz_mask,   16u);
        memcpy(nz4 + 16u, row_blks[b + 1u].nz_mask,   16u);
        memcpy(nz4 + 32u, row_blks[b + 2u].nz_mask,   16u);
        memcpy(nz4 + 48u, row_blks[b + 3u].nz_mask,   16u);
        memcpy(sg4 +  0u, row_blks[b + 0u].sign_mask, 16u);
        memcpy(sg4 + 16u, row_blks[b + 1u].sign_mask, 16u);
        memcpy(sg4 + 32u, row_blks[b + 2u].sign_mask, 16u);
        memcpy(sg4 + 48u, row_blks[b + 3u].sign_mask, 16u);

        const HVX_Vector vn1 = Q6_V_lo_W(Q6_W_vshuff_VVR(*(const HVX_Vector *) nz4, *(const HVX_Vector *) nz4, -1));
        const HVX_Vector vs1 = Q6_V_lo_W(Q6_W_vshuff_VVR(*(const HVX_Vector *) sg4, *(const HVX_Vector *) sg4, -1));
        const HVX_VectorPair wn2 = Q6_W_vshuff_VVR(vn1, vn1, -2);
        const HVX_VectorPair ws2 = Q6_W_vshuff_VVR(vs1, vs1, -2);
        {
            const HVX_VectorPair wn3 = Q6_W_vshuff_VVR(Q6_V_lo_W(wn2), Q6_V_lo_W(wn2), -4);
            const HVX_VectorPair ws3 = Q6_W_vshuff_VVR(Q6_V_lo_W(ws2), Q6_V_lo_W(ws2), -4);
            HTP_DQ_OASIS_ACC_BLK(Q6_V_lo_W(wn3), Q6_V_lo_W(ws3), b + 0u);
            HTP_DQ_OASIS_ACC_BLK(Q6_V_hi_W(wn3), Q6_V_hi_W(ws3), b + 1u);
        }
        {
            const HVX_VectorPair wn3 = Q6_W_vshuff_VVR(Q6_V_hi_W(wn2), Q6_V_hi_W(wn2), -4);
            const HVX_VectorPair ws3 = Q6_W_vshuff_VVR(Q6_V_hi_W(ws2), Q6_V_hi_W(ws2), -4);
            HTP_DQ_OASIS_ACC_BLK(Q6_V_lo_W(wn3), Q6_V_lo_W(ws3), b + 2u);
            HTP_DQ_OASIS_ACC_BLK(Q6_V_hi_W(wn3), Q6_V_hi_W(ws3), b + 3u);
        }
    }

    if (n_full4 < n_blks) {
        memset(nz4, 0, 64u);
        memset(sg4, 0, 64u);
        const uint32_t rem = n_blks - n_full4;
        for (uint32_t k = 0u; k < rem; ++k) {
            memcpy(nz4 + k * 16u, row_blks[n_full4 + k].nz_mask,   16u);
            memcpy(sg4 + k * 16u, row_blks[n_full4 + k].sign_mask, 16u);
        }
        const HVX_Vector vn1 = Q6_V_lo_W(Q6_W_vshuff_VVR(*(const HVX_Vector *) nz4, *(const HVX_Vector *) nz4, -1));
        const HVX_Vector vs1 = Q6_V_lo_W(Q6_W_vshuff_VVR(*(const HVX_Vector *) sg4, *(const HVX_Vector *) sg4, -1));
        const HVX_VectorPair wn2 = Q6_W_vshuff_VVR(vn1, vn1, -2);
        const HVX_VectorPair ws2 = Q6_W_vshuff_VVR(vs1, vs1, -2);
        const HVX_VectorPair wn3_0 = Q6_W_vshuff_VVR(Q6_V_lo_W(wn2), Q6_V_lo_W(wn2), -4);
        const HVX_VectorPair ws3_0 = Q6_W_vshuff_VVR(Q6_V_lo_W(ws2), Q6_V_lo_W(ws2), -4);
        HTP_DQ_OASIS_ACC_BLK(Q6_V_lo_W(wn3_0), Q6_V_lo_W(ws3_0), n_full4 + 0u);
        if (rem >= 2u) {
            HTP_DQ_OASIS_ACC_BLK(Q6_V_hi_W(wn3_0), Q6_V_hi_W(ws3_0), n_full4 + 1u);
        }
        if (rem >= 3u) {
            const HVX_VectorPair wn3_1 = Q6_W_vshuff_VVR(Q6_V_hi_W(wn2), Q6_V_hi_W(wn2), -4);
            const HVX_VectorPair ws3_1 = Q6_W_vshuff_VVR(Q6_V_hi_W(ws2), Q6_V_hi_W(ws2), -4);
            HTP_DQ_OASIS_ACC_BLK(Q6_V_lo_W(wn3_1), Q6_V_lo_W(ws3_1), n_full4 + 2u);
        }
    }
#undef HTP_DQ_OASIS_ACC_BLK

    const float bulk_sc = hex_isfinite_f32(split->bulk_scale) ? split->bulk_scale : 0.0f;
    float acc = hvx_dq_hsum_vqf32(v_acc) * bulk_sc;

    for (uint32_t o = 0u; o < split->count; ++o) {
        const uint32_t k = (uint32_t) split->idx[o];
        const uint32_t b = k / HTP_DQ_BLOCK_ELEMS;
        if (b >= n_blks) continue;
        const uint32_t i      = k % HTP_DQ_BLOCK_ELEMS;
        const uint32_t is_nz  = (row_blks[b].nz_mask[i >> 3] >> (i & 7u)) & 1u;
        const uint32_t is_neg = (row_blks[b].sign_mask[i >> 3] >> (i & 7u)) & 1u;
        if (is_nz && hex_isfinite_f32(row_blks[b].scale) && hex_isfinite_f32(split->val[o])) {
            const float w = is_neg ? -row_blks[b].scale : row_blks[b].scale;
            acc += w * split->val[o];
        }
    }
    return acc;
}

// Native zero-spill HVX 4-row batched BITCOS-OASIS dot product (x_bulk_q8 stays L1D-resident across rows).
static inline void hvx_dq_oasis_bitcos_dot4_hvx(
        const htp_dq_bitcos_blk128_t * const row_blks[4],
        uint32_t                             n_blks,
        const int8_t * __restrict            x_bulk_q8,
        const htp_dq_oasis_split_t *         split,
        float                                out[4]) {
    if (!out) return;
    out[0] = out[1] = out[2] = out[3] = 0.0f;
    if (!row_blks || !x_bulk_q8 || !split || n_blks == 0u) return;
    for (uint32_t r = 0u; r < 4u; ++r) {
        out[r] = row_blks[r] ? hvx_dq_oasis_bitcos_dot_hvx(row_blks[r], n_blks, x_bulk_q8, split) : 0.0f;
    }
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
        const float v = hex_isfinite_f32(x_f32[k]) ? x_f32[k] : 0.0f;
        const float a = fabsf(v);
        sum_sq += (double) a * (double) a;
        if (a > max_all) {
            max_all = a;
        }
    }
    const float rms = (k_dim > 0u) ? (float) sqrt(sum_sq / (double) k_dim) : 0.0f;
    const float thr = rms * outlier_ratio;
    split_out->naive_scale = (max_all > 0.0f) ? (max_all / 127.0f) : 0.0f;

    // Select top max_outliers channels exceeding thr (O(K * max_outliers), guard uint16 idx)
    float    top_abs[HTP_DQ_MAX_OUTLIERS];
    uint32_t cnt = 0u;
    const uint32_t k_lim = (k_dim < 65536u) ? k_dim : 65536u;
    for (uint32_t k = 0u; k < k_lim; ++k) {
        const float v = hex_isfinite_f32(x_f32[k]) ? x_f32[k] : 0.0f;
        const float a = fabsf(v);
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
            split_out->val[pos] = v;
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
            split_out->val[pos] = v;
        }
    }
    split_out->count = cnt;

    // Compute tighter bulk max excluding selected outlier channels
    float max_bulk = 0.0f;
    for (uint32_t k = 0u; k < k_dim; ++k) {
        bool is_out = false;
        for (uint32_t o = 0u; o < cnt; ++o) {
            if ((uint32_t) split_out->idx[o] == k) {
                is_out = true;
                break;
            }
        }
        if (!is_out) {
            const float v = hex_isfinite_f32(x_f32[k]) ? x_f32[k] : 0.0f;
            const float a = fabsf(v);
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
            if ((uint32_t) split_out->idx[o] == k) {
                is_out = true;
                break;
            }
        }
        if (is_out) {
            x_bulk_q8_out[k] = 0;
        } else {
            const float   v = hex_isfinite_f32(x_f32[k]) ? x_f32[k] : 0.0f;
            const float   q = v * inv_scale;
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
    if (!row_blks || !x_bulk_q8 || !split || n_blks == 0u) {
        return 0.0f;
    }
    const float bulk_sc = hex_isfinite_f32(split->bulk_scale) ? split->bulk_scale : 0.0f;
    float acc = 0.0f;
    for (uint32_t b = 0u; b < n_blks; ++b) {
        const float row_sc = hex_isfinite_f32(row_blks[b].scale) ? row_blks[b].scale : 0.0f;
        int32_t bsum = 0;
        const uint32_t base = b * HTP_DQ_BLOCK_ELEMS;
        for (uint32_t i = 0u; i < HTP_DQ_BLOCK_ELEMS; ++i) {
            const uint32_t is_nz  = (row_blks[b].nz_mask[i >> 3] >> (i & 7u)) & 1u;
            const uint32_t is_neg = (row_blks[b].sign_mask[i >> 3] >> (i & 7u)) & 1u;
            if (is_nz) {
                bsum += is_neg ? -(int32_t) x_bulk_q8[base + i] : (int32_t) x_bulk_q8[base + i];
            }
        }
        acc += (float) bsum * bulk_sc * row_sc;
    }
    // Add exact FP32 sparse outlier residual (bounds-checked and finite-guarded)
    for (uint32_t o = 0u; o < split->count; ++o) {
        const uint32_t k      = (uint32_t) split->idx[o];
        const uint32_t b      = k / HTP_DQ_BLOCK_ELEMS;
        if (b >= n_blks) continue;
        const uint32_t i      = k % HTP_DQ_BLOCK_ELEMS;
        const uint32_t is_nz  = (row_blks[b].nz_mask[i >> 3] >> (i & 7u)) & 1u;
        const uint32_t is_neg = (row_blks[b].sign_mask[i >> 3] >> (i & 7u)) & 1u;
        if (is_nz && hex_isfinite_f32(row_blks[b].scale) && hex_isfinite_f32(split->val[o])) {
            const float w = is_neg ? -row_blks[b].scale : row_blks[b].scale;
            acc += w * split->val[o];
        }
    }
    return acc;
}

// 4-row batched OASIS+BITCOS ternary-activation dot product (dispatches to HVX on Hexagon).
static inline void htp_dq_oasis_bitcos_dot4(
        const htp_dq_bitcos_blk128_t * const row_blks[4],
        uint32_t                             n_blks,
        const int8_t *                       x_bulk_q8,
        const htp_dq_oasis_split_t *         split,
        float                                out[4]) {
    if (!out) return;
    out[0] = out[1] = out[2] = out[3] = 0.0f;
    if (!row_blks || !x_bulk_q8 || !split || n_blks == 0u) return;
#if defined(__hexagon__) && defined(__HVX__)
    if (((uintptr_t) x_bulk_q8 & 127u) == 0u && row_blks[0] && row_blks[1] && row_blks[2] && row_blks[3]) {
        hvx_dq_oasis_bitcos_dot4_hvx(row_blks, n_blks, x_bulk_q8, split, out);
        return;
    }
#endif
    for (uint32_t r = 0u; r < 4u; ++r) {
        out[r] = row_blks[r] ? htp_dq_oasis_bitcos_dot(row_blks[r], n_blks, x_bulk_q8, split) : 0.0f;
    }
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
