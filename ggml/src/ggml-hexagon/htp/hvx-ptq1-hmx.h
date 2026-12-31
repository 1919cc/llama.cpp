#ifndef HVX_PTQ1_HMX_H
#define HVX_PTQ1_HMX_H

// Native 5-trit/byte (1.600 bpw) PTQ1_0 / TQ1_0 -> Direct HMX W8A8 int8 Tile
// Dequantizer with Fused sum_w/l1_w Statistics and Inline FWHT32 Support.
//
// Packs 5 ternary weights t0..t4 in {-1, 0, +1} per byte (3^5 = 243 <= 256):
//   u_k = t_k + 1 in {0, 1, 2}
//   b   = u0 + 3*u1 + 9*u2 + 27*u3 + 81*u4  in [0, 242]
//
// Compared to expanding PTQ1_0 into 2-bit Q2_0 tiles (256 B / 32x32 tile),
// 5-trit/byte stores 1024 trits in 205 B (208 B 16B-aligned, 1.625 bpw tile;
// 1.600 bpw payload), reducing Inkling-2-Mini-PTQ1_0 HMX DDR traffic by ~20%.
//
// On Hexagon HVX, base-3 decoding uses 100% 128-lane byte throughput with
// zero LUTs and zero int16 unpacking:
//   q1 = ((b  * 171) >> 8) >> 1   via Q6_Wuh_vmpy_VubRub + vshuffo + vavg(0)
//   q2 =  (q1 *  86) >> 8         via Q6_Wuh_vmpy_VubRub + vshuffo
//   q3 =  (q2 *  86) >> 8         (exact for all q in [0, 127])
//   q4 =  (q3 *  86) >> 8

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>

#include "hex-f16.h"

#if defined(__HVX__)
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define HVX_PTQ1_TRITS_PER_BYTE     5u
#define HVX_PTQ1_STATES_PER_BYTE    243u
#define HVX_PTQ1_STRIPE_LANES       128u
#define HVX_PTQ1_GROUP_WEIGHTS      640u   // 128 bytes * 5 trits/byte = 640 weights
#define HVX_PTQ1_HMX_TILE_ELEMS     1024u  // 32x32 HMX W8A8 tile
#define HVX_PTQ1_HMX_TILE_PAYLOAD_B 205u   // ceil(1024 / 5) = 205 bytes (1.6016 bpw)
#define HVX_PTQ1_HMX_TILE_ALIGNED_B 208u   // 16-byte aligned tile bytes (1.625 bpw)

static inline int8_t hvx_ptq1_clamp_trit(int8_t t) {
    return t < -1 ? (int8_t) -1 : (t > 1 ? (int8_t) 1 : t);
}

static inline uint8_t hvx_ptq1_pack5(int8_t t0, int8_t t1, int8_t t2, int8_t t3, int8_t t4) {
    const int32_t u0 = (int32_t) hvx_ptq1_clamp_trit(t0) + 1;
    const int32_t u1 = (int32_t) hvx_ptq1_clamp_trit(t1) + 1;
    const int32_t u2 = (int32_t) hvx_ptq1_clamp_trit(t2) + 1;
    const int32_t u3 = (int32_t) hvx_ptq1_clamp_trit(t3) + 1;
    const int32_t u4 = (int32_t) hvx_ptq1_clamp_trit(t4) + 1;
    return (uint8_t)(u0 + 3 * u1 + 9 * u2 + 27 * u3 + 81 * u4);
}

static inline void hvx_ptq1_unpack5_scalar(uint8_t b, int8_t out[5]) {
    const uint32_t q0 = (uint32_t) b;
    const uint32_t q1 = (q0 * 171u) >> 9;
    const uint32_t q2 = (q1 * 86u) >> 8;
    const uint32_t q3 = (q2 * 86u) >> 8;
    const uint32_t q4 = (q3 * 86u) >> 8;
    out[0] = (int8_t)((int32_t)(q0 - 3u * q1) - 1);
    out[1] = (int8_t)((int32_t)(q1 - 3u * q2) - 1);
    out[2] = (int8_t)((int32_t)(q2 - 3u * q3) - 1);
    out[3] = (int8_t)((int32_t)(q3 - 3u * q4) - 1);
    out[4] = (int8_t)((int32_t) q4 - 1);
}

// Pack n_groups128 * 640 ternary weights (each in {-1, 0, +1}) laid out as 5 stripes
// of 128 lanes per group into n_groups128 * 128 packed bytes (exact 1.600 bpw).
static inline void hvx_ptq1_pack_groups128(
        const int8_t * trits,
        uint8_t *      packed,
        uint32_t       n_groups128) {
    if (!trits || !packed || n_groups128 == 0u) {
        return;
    }
    for (uint32_t g = 0u; g < n_groups128; ++g) {
        const int8_t * src = trits + (size_t) g * HVX_PTQ1_GROUP_WEIGHTS;
        uint8_t *      dst = packed + (size_t) g * HVX_PTQ1_STRIPE_LANES;
        for (uint32_t j = 0u; j < HVX_PTQ1_STRIPE_LANES; ++j) {
            dst[j] = hvx_ptq1_pack5(
                src[0u * 128u + j],
                src[1u * 128u + j],
                src[2u * 128u + j],
                src[3u * 128u + j],
                src[4u * 128u + j]);
        }
    }
}

// Scalar reference decode: 1.600 bpw packed groups -> int8 HMX W8A8 weights scaled by
// q_scales[j & 31] in [0, 127], plus fused per-channel sum_w[32] and l1_w[32].
static inline void hvx_ptq1_decode_hmx_w8a8_scalar(
        const uint8_t * packed,
        const int8_t *  q_scales_32,
        int8_t *        dst_i8,
        int32_t *       sum_w_32,
        int32_t *       l1_w_32,
        uint32_t        n_groups128) {
    if (sum_w_32) {
        for (uint32_t c = 0u; c < 32u; ++c) {
            sum_w_32[c] = 0;
        }
    }
    if (l1_w_32) {
        for (uint32_t c = 0u; c < 32u; ++c) {
            l1_w_32[c] = 0;
        }
    }
    if (!packed || !q_scales_32 || !dst_i8 || !sum_w_32 || !l1_w_32 || n_groups128 == 0u) {
        return;
    }
    for (uint32_t g = 0u; g < n_groups128; ++g) {
        const uint8_t * pb  = packed + (size_t) g * 128u;
        int8_t *        out = dst_i8 + (size_t) g * 640u;
        for (uint32_t j = 0u; j < 128u; ++j) {
            int8_t ts[5];
            hvx_ptq1_unpack5_scalar(pb[j], ts);
            const int8_t qs = q_scales_32[j & 31u];
            const uint32_t ch = j & 31u;
            for (uint32_t s = 0u; s < 5u; ++s) {
                const int8_t w = (int8_t)(ts[s] * qs);
                out[s * 128u + j] = w;
                sum_w_32[ch] += (int32_t) w;
                l1_w_32[ch]  += (int32_t)(w < 0 ? -w : w);
            }
        }
    }
}

#if defined(__HVX__)
// Native HVX 2x-pipelined 5-trit/byte packer (128-lane Horner byte adds, [-1, +1] clamped, zero spills).
static inline void hvx_ptq1_pack_groups128_hvx(
        const int8_t * restrict trits,
        uint8_t * restrict      packed,
        uint32_t                n_groups128) {
    if (!trits || !packed || n_groups128 == 0u) {
        return;
    }
    const HVX_Vector * restrict vsrc = (const HVX_Vector *) trits;
    HVX_Vector * restrict       vdst = (HVX_Vector *) packed;

    const HVX_Vector v_one  = Q6_Vb_vsplat_R(1);
    const HVX_Vector v_neg1 = Q6_Vb_vsplat_R(-1);

    uint32_t g = 0u;
    #pragma clang loop unroll(disable)
    for (; g + 1u < n_groups128; g += 2u) {
        const uint32_t base0 = (g + 0u) * 5u;
        const uint32_t base1 = (g + 1u) * 5u;

        HVX_Vector a = Q6_Vb_vadd_VbVb(Q6_Vb_vmin_VbVb(Q6_Vb_vmax_VbVb(vsrc[base0 + 4u], v_neg1), v_one), v_one);
        HVX_Vector b = Q6_Vb_vadd_VbVb(Q6_Vb_vmin_VbVb(Q6_Vb_vmax_VbVb(vsrc[base1 + 4u], v_neg1), v_one), v_one);

        #pragma clang loop unroll(full)
        for (int s = 3; s >= 0; --s) {
            const HVX_Vector ua = Q6_Vb_vadd_VbVb(Q6_Vb_vmin_VbVb(Q6_Vb_vmax_VbVb(vsrc[base0 + (uint32_t) s], v_neg1), v_one), v_one);
            const HVX_Vector ub = Q6_Vb_vadd_VbVb(Q6_Vb_vmin_VbVb(Q6_Vb_vmax_VbVb(vsrc[base1 + (uint32_t) s], v_neg1), v_one), v_one);
            a = Q6_Vb_vadd_VbVb(Q6_Vb_vadd_VbVb(Q6_Vb_vadd_VbVb(a, a), a), ua);
            b = Q6_Vb_vadd_VbVb(Q6_Vb_vadd_VbVb(Q6_Vb_vadd_VbVb(b, b), b), ub);
        }
        vdst[g + 0u] = a;
        vdst[g + 1u] = b;
    }

    if (g < n_groups128) {
        const uint32_t base0 = g * 5u;
        HVX_Vector a = Q6_Vb_vadd_VbVb(Q6_Vb_vmin_VbVb(Q6_Vb_vmax_VbVb(vsrc[base0 + 4u], v_neg1), v_one), v_one);
        #pragma clang loop unroll(full)
        for (int s = 3; s >= 0; --s) {
            const HVX_Vector ua = Q6_Vb_vadd_VbVb(Q6_Vb_vmin_VbVb(Q6_Vb_vmax_VbVb(vsrc[base0 + (uint32_t) s], v_neg1), v_one), v_one);
            a = Q6_Vb_vadd_VbVb(Q6_Vb_vadd_VbVb(Q6_Vb_vadd_VbVb(a, a), a), ua);
        }
        vdst[g] = a;
    }
}

// Native HVX 2x-pipelined 5-trit/byte -> HMX W8A8 int8 tile dequantizer + fused sum_w/l1_w stats.
// Uses exact base-3 trit-sum identity sum(u_k) = b - 2*(q1+q2+q3+q4) mod 256 and parity zero-count (u_k & 1).
// Requirements:
// - packed, q_scales_128 (4x replicated q_scales[0..31] in [-127, 127]), dst_i8, sum_w_32, l1_w_32 are 128B aligned.
// - Supports arbitrary n_groups128 by chunking int16 trit accumulators every 1024 groups into int32.
static inline void hvx_ptq1_decode_hmx_w8a8_hvx(
        const uint8_t * restrict packed,
        const int8_t * restrict  q_scales_128,
        int8_t * restrict        dst_i8,
        int32_t * restrict       sum_w_32,
        int32_t * restrict       l1_w_32,
        uint32_t                 n_groups128) {
    const HVX_Vector v_zero = Q6_V_vzero();
    if (!packed || !q_scales_128 || !dst_i8 || !sum_w_32 || !l1_w_32 || n_groups128 == 0u) {
        if (sum_w_32) *(HVX_Vector *) sum_w_32 = v_zero;
        if (l1_w_32)  *(HVX_Vector *) l1_w_32  = v_zero;
        return;
    }

    const HVX_Vector * restrict vsrc = (const HVX_Vector *) packed;
    HVX_Vector * restrict       vdst = (HVX_Vector *) dst_i8;

    const HVX_Vector v_qs        = *(const HVX_Vector *) q_scales_128;
    const HVX_Vector v_neg_qs    = Q6_Vb_vsub_VbVb(v_zero, v_qs);
    const HVX_Vector v_two       = Q6_Vb_vsplat_R(2);
    const HVX_Vector v_one       = Q6_Vb_vsplat_R(1);
    const HVX_Vector v_five      = Q6_Vb_vsplat_R(5);
    const HVX_Vector v_ten       = Q6_Vb_vsplat_R(10);
    const int32_t    c171        = (int32_t) 0xABABABABu;
    const int32_t    c86         = (int32_t) 0x56565656u;
    const HVX_Vector v_qs_lo     = Q6_V_lo_W(Q6_Wh_vunpack_Vb(v_qs));
    const HVX_Vector v_abs_qs_lo = Q6_Vh_vabs_Vh(v_qs_lo);

    HVX_Vector v_total_sum = v_zero;
    HVX_Vector v_total_l1  = v_zero;

    for (uint32_t base = 0u; base < n_groups128; base += 1024u) {
        const uint32_t end = (base + 1024u < n_groups128) ? (base + 1024u) : n_groups128;
        HVX_Vector v_acc_sum_h0 = v_zero;
        HVX_Vector v_acc_sum_h1 = v_zero;
        HVX_Vector v_acc_nnz_h0 = v_zero;
        HVX_Vector v_acc_nnz_h1 = v_zero;

        uint32_t g = base;
        #pragma clang loop unroll(disable)
        for (; g + 1u < end; g += 2u) {
            // Interleave 2 independent base-3 chains to hide multiply -> vshuffo latency
            const HVX_Vector vb0  = vsrc[g + 0u];
            const HVX_Vector vb1  = vsrc[g + 1u];

            const HVX_VectorPair p0a = Q6_Wuh_vmpy_VubRub(vb0, c171);
            const HVX_VectorPair p0b = Q6_Wuh_vmpy_VubRub(vb1, c171);
            const HVX_Vector     q1a = Q6_Vub_vavg_VubVub(Q6_Vb_vshuffo_VbVb(Q6_V_hi_W(p0a), Q6_V_lo_W(p0a)), v_zero);
            const HVX_Vector     q1b = Q6_Vub_vavg_VubVub(Q6_Vb_vshuffo_VbVb(Q6_V_hi_W(p0b), Q6_V_lo_W(p0b)), v_zero);

            const HVX_VectorPair p1a = Q6_Wuh_vmpy_VubRub(q1a, c86);
            const HVX_VectorPair p1b = Q6_Wuh_vmpy_VubRub(q1b, c86);
            const HVX_Vector     q2a = Q6_Vb_vshuffo_VbVb(Q6_V_hi_W(p1a), Q6_V_lo_W(p1a));
            const HVX_Vector     q2b = Q6_Vb_vshuffo_VbVb(Q6_V_hi_W(p1b), Q6_V_lo_W(p1b));

            const HVX_VectorPair p2a = Q6_Wuh_vmpy_VubRub(q2a, c86);
            const HVX_VectorPair p2b = Q6_Wuh_vmpy_VubRub(q2b, c86);
            const HVX_Vector     q3a = Q6_Vb_vshuffo_VbVb(Q6_V_hi_W(p2a), Q6_V_lo_W(p2a));
            const HVX_Vector     q3b = Q6_Vb_vshuffo_VbVb(Q6_V_hi_W(p2b), Q6_V_lo_W(p2b));

            const HVX_VectorPair p3a = Q6_Wuh_vmpy_VubRub(q3a, c86);
            const HVX_VectorPair p3b = Q6_Wuh_vmpy_VubRub(q3b, c86);
            const HVX_Vector     q4a = Q6_Vb_vshuffo_VbVb(Q6_V_hi_W(p3a), Q6_V_lo_W(p3a));
            const HVX_Vector     q4b = Q6_Vb_vshuffo_VbVb(Q6_V_hi_W(p3b), Q6_V_lo_W(p3b));

            // Algebraic trit-sum: sum(u_a + u_b) - 10 == (vb0 + vb1) - 2*sum(q1..q4) - 10 (exact mod 256)
            const HVX_Vector qa_sum  = Q6_Vb_vadd_VbVb(Q6_Vb_vadd_VbVb(q1a, q2a), Q6_Vb_vadd_VbVb(q3a, q4a));
            const HVX_Vector qb_sum  = Q6_Vb_vadd_VbVb(Q6_Vb_vadd_VbVb(q1b, q2b), Q6_Vb_vadd_VbVb(q3b, q4b));
            const HVX_Vector q_all   = Q6_Vb_vadd_VbVb(qa_sum, qb_sum);
            const HVX_Vector v_sum_b = Q6_Vb_vsub_VbVb(
                Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(vb0, vb1), Q6_Vb_vadd_VbVb(q_all, q_all)),
                v_ten);

            HVX_Vector v_z0 = v_zero;
            HVX_Vector v_z1 = v_zero;
            {
                const HVX_Vector us[5] = {
                    Q6_Vb_vsub_VbVb(vb0, Q6_Vb_vadd_VbVb(q1a, Q6_Vb_vadd_VbVb(q1a, q1a))),
                    Q6_Vb_vsub_VbVb(q1a, Q6_Vb_vadd_VbVb(q2a, Q6_Vb_vadd_VbVb(q2a, q2a))),
                    Q6_Vb_vsub_VbVb(q2a, Q6_Vb_vadd_VbVb(q3a, Q6_Vb_vadd_VbVb(q3a, q3a))),
                    Q6_Vb_vsub_VbVb(q3a, Q6_Vb_vadd_VbVb(q4a, Q6_Vb_vadd_VbVb(q4a, q4a))),
                    q4a,
                };
                #pragma clang loop unroll(full)
                for (int s = 0; s < 5; ++s) {
                    const HVX_Vector     uk    = us[s];
                    const HVX_VectorPred q_pos = Q6_Q_vcmp_eq_VbVb(uk, v_two);
                    const HVX_VectorPred q_neg = Q6_Q_vcmp_eq_VbVb(uk, v_zero);
                    vdst[g * 5u + (uint32_t) s] = Q6_V_vmux_QVV(q_pos, v_qs, Q6_V_vand_QV(q_neg, v_neg_qs));
                    v_z0 = Q6_Vb_vadd_VbVb(v_z0, Q6_V_vand_VV(uk, v_one));
                }
            }
            {
                const HVX_Vector us[5] = {
                    Q6_Vb_vsub_VbVb(vb1, Q6_Vb_vadd_VbVb(q1b, Q6_Vb_vadd_VbVb(q1b, q1b))),
                    Q6_Vb_vsub_VbVb(q1b, Q6_Vb_vadd_VbVb(q2b, Q6_Vb_vadd_VbVb(q2b, q2b))),
                    Q6_Vb_vsub_VbVb(q2b, Q6_Vb_vadd_VbVb(q3b, Q6_Vb_vadd_VbVb(q3b, q3b))),
                    Q6_Vb_vsub_VbVb(q3b, Q6_Vb_vadd_VbVb(q4b, Q6_Vb_vadd_VbVb(q4b, q4b))),
                    q4b,
                };
                #pragma clang loop unroll(full)
                for (int s = 0; s < 5; ++s) {
                    const HVX_Vector     uk    = us[s];
                    const HVX_VectorPred q_pos = Q6_Q_vcmp_eq_VbVb(uk, v_two);
                    const HVX_VectorPred q_neg = Q6_Q_vcmp_eq_VbVb(uk, v_zero);
                    vdst[(g + 1u) * 5u + (uint32_t) s] = Q6_V_vmux_QVV(q_pos, v_qs, Q6_V_vand_QV(q_neg, v_neg_qs));
                    v_z1 = Q6_Vb_vadd_VbVb(v_z1, Q6_V_vand_VV(uk, v_one));
                }
            }
            // For uk in {0, 1, 2}, (uk & 1) == 1 iff trit is zero; nnz = 10 - (v_z0 + v_z1)
            const HVX_Vector v_nnz_b = Q6_Vb_vsub_VbVb(v_ten, Q6_Vb_vadd_VbVb(v_z0, v_z1));

            // Combined int8 sum in [-10, +10] and nnz in [0, 10] unpack once per pair
            const HVX_VectorPair ws = Q6_Wh_vunpack_Vb(v_sum_b);
            const HVX_VectorPair wn = Q6_Wh_vunpack_Vb(v_nnz_b);
            v_acc_sum_h0 = Q6_Vh_vadd_VhVh(v_acc_sum_h0, Q6_V_lo_W(ws));
            v_acc_sum_h1 = Q6_Vh_vadd_VhVh(v_acc_sum_h1, Q6_V_hi_W(ws));
            v_acc_nnz_h0 = Q6_Vh_vadd_VhVh(v_acc_nnz_h0, Q6_V_lo_W(wn));
            v_acc_nnz_h1 = Q6_Vh_vadd_VhVh(v_acc_nnz_h1, Q6_V_hi_W(wn));
        }

        if (g < end) {
            const HVX_Vector vb = vsrc[g];

            const HVX_VectorPair p0   = Q6_Wuh_vmpy_VubRub(vb, c171);
            const HVX_Vector     v_q1 = Q6_Vub_vavg_VubVub(Q6_Vb_vshuffo_VbVb(Q6_V_hi_W(p0), Q6_V_lo_W(p0)), v_zero);

            const HVX_VectorPair p1   = Q6_Wuh_vmpy_VubRub(v_q1, c86);
            const HVX_Vector     v_q2 = Q6_Vb_vshuffo_VbVb(Q6_V_hi_W(p1), Q6_V_lo_W(p1));

            const HVX_VectorPair p2   = Q6_Wuh_vmpy_VubRub(v_q2, c86);
            const HVX_Vector     v_q3 = Q6_Vb_vshuffo_VbVb(Q6_V_hi_W(p2), Q6_V_lo_W(p2));

            const HVX_VectorPair p3   = Q6_Wuh_vmpy_VubRub(v_q3, c86);
            const HVX_Vector     v_q4 = Q6_Vb_vshuffo_VbVb(Q6_V_hi_W(p3), Q6_V_lo_W(p3));

            const HVX_Vector qa_sum  = Q6_Vb_vadd_VbVb(Q6_Vb_vadd_VbVb(v_q1, v_q2), Q6_Vb_vadd_VbVb(v_q3, v_q4));
            const HVX_Vector v_sum_b = Q6_Vb_vsub_VbVb(Q6_Vb_vsub_VbVb(vb, Q6_Vb_vadd_VbVb(qa_sum, qa_sum)), v_five);

            const HVX_Vector us[5] = {
                Q6_Vb_vsub_VbVb(vb,   Q6_Vb_vadd_VbVb(v_q1, Q6_Vb_vadd_VbVb(v_q1, v_q1))),
                Q6_Vb_vsub_VbVb(v_q1, Q6_Vb_vadd_VbVb(v_q2, Q6_Vb_vadd_VbVb(v_q2, v_q2))),
                Q6_Vb_vsub_VbVb(v_q2, Q6_Vb_vadd_VbVb(v_q3, Q6_Vb_vadd_VbVb(v_q3, v_q3))),
                Q6_Vb_vsub_VbVb(v_q3, Q6_Vb_vadd_VbVb(v_q4, Q6_Vb_vadd_VbVb(v_q4, v_q4))),
                v_q4,
            };
            HVX_Vector v_z0 = v_zero;

            #pragma clang loop unroll(full)
            for (int s = 0; s < 5; ++s) {
                const HVX_Vector     uk    = us[s];
                const HVX_VectorPred q_pos = Q6_Q_vcmp_eq_VbVb(uk, v_two);
                const HVX_VectorPred q_neg = Q6_Q_vcmp_eq_VbVb(uk, v_zero);
                vdst[g * 5u + (uint32_t) s] = Q6_V_vmux_QVV(q_pos, v_qs, Q6_V_vand_QV(q_neg, v_neg_qs));
                v_z0 = Q6_Vb_vadd_VbVb(v_z0, Q6_V_vand_VV(uk, v_one));
            }
            const HVX_Vector v_nnz_b = Q6_Vb_vsub_VbVb(v_five, v_z0);

            const HVX_VectorPair ws = Q6_Wh_vunpack_Vb(v_sum_b);
            const HVX_VectorPair wn = Q6_Wh_vunpack_Vb(v_nnz_b);
            v_acc_sum_h0 = Q6_Vh_vadd_VhVh(v_acc_sum_h0, Q6_V_lo_W(ws));
            v_acc_sum_h1 = Q6_Vh_vadd_VhVh(v_acc_sum_h1, Q6_V_hi_W(ws));
            v_acc_nnz_h0 = Q6_Vh_vadd_VhVh(v_acc_nnz_h0, Q6_V_lo_W(wn));
            v_acc_nnz_h1 = Q6_Vh_vadd_VhVh(v_acc_nnz_h1, Q6_V_hi_W(wn));
        }

        // Q6_Wh_vunpack_Vb preserves linear lane order (lo = 0..63, hi = 64..127).
        HVX_Vector sum64 = Q6_Vh_vadd_VhVh(v_acc_sum_h0, v_acc_sum_h1);
        HVX_Vector nnz64 = Q6_Vh_vadd_VhVh(v_acc_nnz_h0, v_acc_nnz_h1);
        sum64 = Q6_Vh_vadd_VhVh(sum64, Q6_V_vror_VR(sum64, 64));
        nnz64 = Q6_Vh_vadd_VhVh(nnz64, Q6_V_vror_VR(nnz64, 64));

        const HVX_VectorPair prod_sum     = Q6_Ww_vmpy_VhVh(sum64, v_qs_lo);
        const HVX_VectorPair prod_nnz     = Q6_Ww_vmpy_VhVh(nnz64, v_abs_qs_lo);
        const HVX_VectorPair prod_sum_lin = Q6_W_vshuff_VVR(Q6_V_hi_W(prod_sum), Q6_V_lo_W(prod_sum), -4);
        const HVX_VectorPair prod_nnz_lin = Q6_W_vshuff_VVR(Q6_V_hi_W(prod_nnz), Q6_V_lo_W(prod_nnz), -4);

        v_total_sum = Q6_Vw_vadd_VwVw(v_total_sum, Q6_V_lo_W(prod_sum_lin));
        v_total_l1  = Q6_Vw_vadd_VwVw(v_total_l1,  Q6_V_lo_W(prod_nnz_lin));
    }

    *(HVX_Vector *) sum_w_32 = v_total_sum;
    *(HVX_Vector *) l1_w_32  = v_total_l1;
}

// Native HVX 32-channel K-group scale quantizer (zero spills, bitwise NaN/Inf sanitization, 3-step NR reciprocal).
// Requirements: block_d, group_max_d_32, and q_scales_out are 128B aligned.
static inline HVX_Vector hvx_ptq1_quant_scale_block_hvx(
        HVX_Vector v_raw,
        HVX_Vector v_inv,
        HVX_Vector v_abs_mask,
        HVX_Vector v_inf_bits,
        HVX_Vector v_magic_rnd,
        HVX_Vector v_min_i8,
        HVX_Vector v_max_i8) {
    const HVX_Vector     v_abs   = Q6_V_vand_VV(v_raw, v_abs_mask);
    const HVX_VectorPred q_fin   = Q6_Q_vcmp_gt_VuwVuw(v_inf_bits, v_abs);
    const HVX_Vector     v_clean = Q6_V_vand_QV(q_fin, v_raw);
    const HVX_Vector     v_sc_qf = Q6_Vqf32_vmpy_VsfVsf(v_clean, v_inv);
    const HVX_Vector     v_bias  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_sc_qf, v_magic_rnd));
    const HVX_Vector     v_q     = Q6_Vw_vsub_VwVw(v_bias, v_magic_rnd);
    return Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(v_q, v_min_i8), v_max_i8);
}

static inline void hvx_ptq1_compute_kgroup_scales_hvx(
        const float * restrict block_d,
        uint32_t               n_blocks,
        float * restrict       group_max_d_32,
        int8_t * restrict      q_scales_out) {
    const HVX_Vector v_zero = Q6_V_vzero();
    if (!block_d || !group_max_d_32 || !q_scales_out || n_blocks == 0u) {
        if (group_max_d_32) *(HVX_Vector *) group_max_d_32 = v_zero;
        return;
    }

    const HVX_Vector * restrict vsrc = (const HVX_Vector *) block_d;
    const HVX_Vector v_abs_mask      = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_inf_bits      = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector v_min_norm_m1   = Q6_V_vsplat_R(0x007FFFFF); // FLT_MIN - 1 ulp
    const HVX_Vector v_one_f         = Q6_V_vsplat_R(0x3F800000); // 1.0f
    const HVX_Vector v_two_f         = Q6_V_vsplat_R(0x40000000); // 2.0f
    const HVX_Vector v_127_f         = Q6_V_vsplat_R(0x42FE0000); // 127.0f
    const HVX_Vector v_magic_rcp     = Q6_V_vsplat_R(0x7EEEEBB3);
    const HVX_Vector v_magic_rnd     = Q6_V_vsplat_R(0x4B400000); // 1.5 * 2^23
    const HVX_Vector v_min_i8        = Q6_V_vsplat_R(-127);
    const HVX_Vector v_max_i8        = Q6_V_vsplat_R(127);

    // Pass 1: exact bitwise max-abs across all blocks (NaN/Inf lanes zeroed)
    HVX_Vector v_mx = v_zero;
    #pragma clang loop unroll(disable)
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const HVX_Vector     v_abs   = Q6_V_vand_VV(vsrc[b], v_abs_mask);
        const HVX_VectorPred q_fin   = Q6_Q_vcmp_gt_VuwVuw(v_inf_bits, v_abs);
        const HVX_Vector     v_clean = Q6_V_vand_QV(q_fin, v_abs);
        v_mx = Q6_Vw_vmax_VwVw(v_mx, v_clean);
    }
    *(HVX_Vector *) group_max_d_32 = v_mx;

    // 32-lane HVX reciprocal 127.0f / mx (3 NR steps -> full FP32 precision; zero/subnormal masked to 0)
    const HVX_VectorPred q_pos    = Q6_Q_vcmp_gt_VwVw(v_mx, v_min_norm_m1);
    const HVX_Vector     v_m_safe = Q6_V_vmux_QVV(q_pos, v_mx, v_one_f);
    HVX_Vector v_y = Q6_Vw_vsub_VwVw(v_magic_rcp, v_m_safe);
    #pragma clang loop unroll(full)
    for (int it = 0; it < 3; ++it) {
        const HVX_Vector v_prod = Q6_Vqf32_vmpy_VsfVsf(v_m_safe, v_y);
        const HVX_Vector v_err  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v_two_f, Q6_Vsf_equals_Vqf32(v_prod)));
        v_y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_y, v_err));
    }
    const HVX_Vector v_inv = Q6_V_vand_QV(q_pos, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_y, v_127_f)));

    // Pass 2: quantize 4 blocks (128 channels) per HVX store
    uint32_t b = 0u;
    HVX_Vector * restrict vdst = (HVX_Vector *) q_scales_out;
    #pragma clang loop unroll(disable)
    for (; b + 3u < n_blocks; b += 4u) {
        const HVX_Vector y0   = hvx_ptq1_quant_scale_block_hvx(vsrc[b + 0u], v_inv, v_abs_mask, v_inf_bits, v_magic_rnd, v_min_i8, v_max_i8);
        const HVX_Vector y1   = hvx_ptq1_quant_scale_block_hvx(vsrc[b + 1u], v_inv, v_abs_mask, v_inf_bits, v_magic_rnd, v_min_i8, v_max_i8);
        const HVX_Vector y2   = hvx_ptq1_quant_scale_block_hvx(vsrc[b + 2u], v_inv, v_abs_mask, v_inf_bits, v_magic_rnd, v_min_i8, v_max_i8);
        const HVX_Vector y3   = hvx_ptq1_quant_scale_block_hvx(vsrc[b + 3u], v_inv, v_abs_mask, v_inf_bits, v_magic_rnd, v_min_i8, v_max_i8);
        const HVX_Vector vh01 = Q6_Vh_vpacke_VwVw(y1, y0);
        const HVX_Vector vh23 = Q6_Vh_vpacke_VwVw(y3, y2);
        vdst[b >> 2] = Q6_Vb_vpacke_VhVh(vh23, vh01);
    }

    const uint32_t rem = n_blocks - b;
    if (rem > 0u) {
        const HVX_Vector y0 = hvx_ptq1_quant_scale_block_hvx(vsrc[b + 0u], v_inv, v_abs_mask, v_inf_bits, v_magic_rnd, v_min_i8, v_max_i8);
        const HVX_Vector y1 = (rem > 1u) ? hvx_ptq1_quant_scale_block_hvx(vsrc[b + 1u], v_inv, v_abs_mask, v_inf_bits, v_magic_rnd, v_min_i8, v_max_i8) : v_zero;
        const HVX_Vector y2 = (rem > 2u) ? hvx_ptq1_quant_scale_block_hvx(vsrc[b + 2u], v_inv, v_abs_mask, v_inf_bits, v_magic_rnd, v_min_i8, v_max_i8) : v_zero;
        const HVX_Vector vh01   = Q6_Vh_vpacke_VwVw(y1, y0);
        const HVX_Vector vh23   = Q6_Vh_vpacke_VwVw(v_zero, y2);
        const HVX_Vector v_tail = Q6_Vb_vpacke_VhVh(vh23, vh01);
        Q6_vmem_QRIV(Q6_Q_vsetq_R(rem * 32u), (HVX_Vector *)(q_scales_out + (size_t) b * 32u), v_tail);
    }
}

// Native HVX exact 5-stage unnormalized integer FWHT32 (H32 * H32 = 32 * I, 32 int32 lanes, zero spills).
static inline HVX_Vector hvx_ptq1_fwht32_i32_hvx(HVX_Vector v) {
    {
        const HVX_VectorPair d = Q6_W_vdeal_VVR(v, v, -4);
        const HVX_Vector     s = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
        const HVX_Vector     m = Q6_Vw_vsub_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
        v = Q6_V_lo_W(Q6_W_vshuff_VVR(m, s, -4));
    }
    {
        const HVX_VectorPair d = Q6_W_vdeal_VVR(v, v, -8);
        const HVX_Vector     s = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
        const HVX_Vector     m = Q6_Vw_vsub_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
        v = Q6_V_lo_W(Q6_W_vshuff_VVR(m, s, -8));
    }
    {
        const HVX_VectorPair d = Q6_W_vdeal_VVR(v, v, -16);
        const HVX_Vector     s = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
        const HVX_Vector     m = Q6_Vw_vsub_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
        v = Q6_V_lo_W(Q6_W_vshuff_VVR(m, s, -16));
    }
    {
        const HVX_VectorPair d = Q6_W_vdeal_VVR(v, v, -32);
        const HVX_Vector     s = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
        const HVX_Vector     m = Q6_Vw_vsub_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
        v = Q6_V_lo_W(Q6_W_vshuff_VVR(m, s, -32));
    }
    {
        const HVX_Vector hi = Q6_V_vror_VR(v, 64);
        const HVX_Vector s  = Q6_Vw_vadd_VwVw(v, hi);
        const HVX_Vector m  = Q6_Vw_vsub_VwVw(v, hi);
        v = Q6_V_lo_W(Q6_W_vshuff_VVR(m, s, -64));
    }
    return v;
}
#endif // __HVX__

// Exact integer 5-stage unnormalized FWHT32 (H32 * H32 = 32 * I) on 32-element row
// (used for Hadamard-rotated HMX W8A8 ternary tiles; exact dot-product invariance).
static inline void hvx_ptq1_fwht32_i32_inplace(int32_t x[32]) {
    for (uint32_t stride = 1u; stride < 32u; stride <<= 1) {
        for (uint32_t base = 0u; base < 32u; base += (stride << 1)) {
            for (uint32_t i = 0u; i < stride; ++i) {
                const int32_t a = x[base + i];
                const int32_t b = x[base + i + stride];
                x[base + i]          = a + b;
                x[base + i + stride] = a - b;
            }
        }
    }
}

// Compute per-channel int8 rescaled multipliers q_scale[32] in [-127, 127] for a K-group
// of n_blocks PTQ1_0 blocks given fp32 block scales block_d[b][32] (sanitizes non-finite inputs).
static inline void hvx_ptq1_compute_kgroup_scales(
        const float * block_d,
        uint32_t      n_blocks,
        float *       group_max_d_32,
        int8_t *      q_scales_out) {
    if (group_max_d_32) {
        for (uint32_t c = 0u; c < 32u; ++c) {
            group_max_d_32[c] = 0.0f;
        }
    }
    if (!block_d || !group_max_d_32 || !q_scales_out || n_blocks == 0u) {
        return;
    }
    for (uint32_t c = 0u; c < 32u; ++c) {
        float mx = 0.0f;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            float v = block_d[b * 32u + c];
            if (!hex_isfinite_f32(v)) continue;
            if (v < 0.0f) v = -v;
            if (v > mx) mx = v;
        }
        group_max_d_32[c] = mx;
        const float inv = (mx >= 1.17549435e-38f) ? (127.0f / mx) : 0.0f;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            float v = block_d[b * 32u + c];
            if (!hex_isfinite_f32(v)) v = 0.0f;
            int32_t q = (int32_t)(v * inv + (v >= 0.0f ? 0.5f : -0.5f));
            if (q > 127)  q = 127;
            if (q < -127) q = -127;
            q_scales_out[b * 32u + c] = (int8_t) q;
        }
    }
}

// Portable dispatch wrappers: use 128B-aligned HVX fast paths on Hexagon, scalar fallback otherwise.
static inline void htp_ptq1_pack_groups128(
        const int8_t * trits,
        uint8_t *      packed,
        uint32_t       n_groups128) {
#if defined(__HVX__)
    if ((((uintptr_t) trits | (uintptr_t) packed) & 127u) == 0u) {
        hvx_ptq1_pack_groups128_hvx(trits, packed, n_groups128);
        return;
    }
#endif
    hvx_ptq1_pack_groups128(trits, packed, n_groups128);
}

static inline void htp_ptq1_compute_kgroup_scales(
        const float * block_d,
        uint32_t      n_blocks,
        float *       group_max_d_32,
        int8_t *      q_scales_out) {
#if defined(__HVX__)
    if ((((uintptr_t) block_d | (uintptr_t) group_max_d_32 | (uintptr_t) q_scales_out) & 127u) == 0u) {
        hvx_ptq1_compute_kgroup_scales_hvx(block_d, n_blocks, group_max_d_32, q_scales_out);
        return;
    }
#endif
    hvx_ptq1_compute_kgroup_scales(block_d, n_blocks, group_max_d_32, q_scales_out);
}

#ifdef __cplusplus
}
#endif

#endif // HVX_PTQ1_HMX_H
