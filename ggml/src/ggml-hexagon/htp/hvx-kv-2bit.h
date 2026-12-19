#ifndef HVX_KV_2BIT_H
#define HVX_KV_2BIT_H

// TurboQuant / PolarQuant-inspired FWHT32 + 2-bit Lloyd-Max KV cache codec & attention kernels.
// Block-32 layout: 2-byte fp16 RMS scale + 8-byte sign-magnitude 2-bit codes = 10 B/32 elems (2.50 bpw, 6.40x vs FP16).
// Encoding per 2-bit lane: bit 0 = magnitude (0 -> 0.4527800, 1 -> 1.5104176), bit 1 = sign (0 -> +, 1 -> -).
// Because H_32 is symmetric orthogonal (H_32^T = H_32, H_32^2 = I), Q.K and P.V run directly in rotated space.

#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef __HVX_ARCH__
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#include "hvx-base.h"
#endif

#define QK_KV2_FWHT32        32u
#define KV2_LLOYD_C_LO       0.45278004f
#define KV2_LLOYD_C_HI       1.51041760f
#define KV2_LLOYD_THRESH     0.98159882f
#define KV2_INV_SQRT32       0.176776695f

typedef struct {
    uint16_t d_f16;
    uint8_t  qs[8];
} kv2_fwht32_block;

static inline uint16_t kv2_fp32_to_fp16_bits(float f) {
    uint32_t x = 0;
    memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t        exp  = (int32_t) ((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t       mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t) (sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) return (uint16_t) (sign | 0x7BFFu);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | ((mant + 0x00001000u) >> 13));
}

static inline float kv2_fp16_bits_to_fp32(uint16_t h) {
    const uint32_t sign = ((uint32_t) h & 0x8000u) << 16;
    uint32_t       exp  = (h >> 10) & 0x1Fu;
    uint32_t       mant = h & 0x03FFu;
    uint32_t       out  = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &out, sizeof(f));
    return f;
}

// Symmetric normalized 32-point Walsh-Hadamard transform (H_32^T = H_32, H_32 * H_32 = I).
static inline void kv2_fwht32_f32_scalar(const float * in, float * out) {
    float buf[32];
    memcpy(buf, in, sizeof(buf));
    for (uint32_t len = 1; len < 32; len <<= 1) {
        for (uint32_t i = 0; i < 32; i += (len << 1)) {
            for (uint32_t j = 0; j < len; ++j) {
                const float a = buf[i + j];
                const float b = buf[i + j + len];
                buf[i + j]       = a + b;
                buf[i + j + len] = a - b;
            }
        }
    }
    for (uint32_t i = 0; i < 32; ++i) {
        out[i] = buf[i] * KV2_INV_SQRT32;
    }
}

static inline void kv2_quantize_block_f32_scalar(const float * x, kv2_fwht32_block * out) {
    float r[32];
    kv2_fwht32_f32_scalar(x, r);
    float ss = 0.0f;
    for (uint32_t i = 0; i < 32; ++i) {
        ss += r[i] * r[i];
    }
    const float rms = sqrtf(ss * (1.0f / 32.0f));
    out->d_f16 = kv2_fp32_to_fp16_bits(rms);
    const float d = kv2_fp16_bits_to_fp32(out->d_f16);
    const float inv_d = (d > 1e-12f) ? (1.0f / d) : 0.0f;
    for (uint32_t b = 0; b < 8; ++b) {
        uint8_t packed = 0;
        for (uint32_t j = 0; j < 4; ++j) {
            const float   v    = r[b * 4 + j] * inv_d;
            const uint8_t sign = (v < 0.0f) ? 2u : 0u;
            const uint8_t mag  = (fabsf(v) >= KV2_LLOYD_THRESH) ? 1u : 0u;
            packed |= (uint8_t) ((sign | mag) << (2u * j));
        }
        out->qs[b] = packed;
    }
}

static inline void kv2_dequantize_rot_block_f32_scalar(const kv2_fwht32_block * blk, float * out_rot) {
    const float d  = kv2_fp16_bits_to_fp32(blk->d_f16);
    const float lut[4] = {
         d * KV2_LLOYD_C_LO,
         d * KV2_LLOYD_C_HI,
        -d * KV2_LLOYD_C_LO,
        -d * KV2_LLOYD_C_HI,
    };
    for (uint32_t b = 0; b < 8; ++b) {
        const uint8_t pk = blk->qs[b];
        out_rot[b * 4 + 0] = lut[(pk >> 0) & 3u];
        out_rot[b * 4 + 1] = lut[(pk >> 2) & 3u];
        out_rot[b * 4 + 2] = lut[(pk >> 4) & 3u];
        out_rot[b * 4 + 3] = lut[(pk >> 6) & 3u];
    }
}

static inline void kv2_dequantize_block_f32_scalar(const kv2_fwht32_block * blk, float * out) {
    float rot[32];
    kv2_dequantize_rot_block_f32_scalar(blk, rot);
    kv2_fwht32_f32_scalar(rot, out);
}

// Compute dot(Q, K) directly in rotated space: caller pre-rotates Q once via kv2_fwht32_f32_scalar.
static inline float kv2_dot_qrot_k2_scalar(const float * q_rot, const kv2_fwht32_block * k_blks, uint32_t n_blocks) {
    float sum = 0.0f;
    for (uint32_t nb = 0; nb < n_blocks; ++nb) {
        float kr[32];
        kv2_dequantize_rot_block_f32_scalar(&k_blks[nb], kr);
        const float * qb = q_rot + nb * 32;
        for (uint32_t i = 0; i < 32; ++i) {
            sum += qb[i] * kr[i];
        }
    }
    return sum;
}

// Accumulate P * V_rot directly in rotated space; apply single inverse FWHT32 after full sequence.
static inline void kv2_accum_pv_rot_scalar(float weight, const kv2_fwht32_block * v_blks, uint32_t n_blocks, float * acc_rot) {
    for (uint32_t nb = 0; nb < n_blocks; ++nb) {
        float vr[32];
        kv2_dequantize_rot_block_f32_scalar(&v_blks[nb], vr);
        float * ab = acc_rot + nb * 32;
        for (uint32_t i = 0; i < 32; ++i) {
            ab[i] += weight * vr[i];
        }
    }
}

#ifdef __HVX_ARCH__

// Symmetric 5-stage normalized FWHT32 on one HVX FP32 vector (32 lanes, zero tables, zero spills).
static inline HVX_Vector hvx_kv2_fwht32_f32(HVX_Vector v) {
    // Stage 0 (dist 1 = 4B), Stage 1 (dist 2 = 8B), Stage 2 (dist 4 = 16B), Stage 3 (dist 8 = 32B)
    {
        const HVX_VectorPair d = Q6_W_vdeal_VVR(v, v, -4);
        const HVX_Vector     s = hvx_vec_add_f32_f32(Q6_V_lo_W(d), Q6_V_hi_W(d));
        const HVX_Vector     m = hvx_vec_sub_f32_f32(Q6_V_lo_W(d), Q6_V_hi_W(d));
        v = Q6_V_lo_W(Q6_W_vshuff_VVR(m, s, -4));
    }
    {
        const HVX_VectorPair d = Q6_W_vdeal_VVR(v, v, -8);
        const HVX_Vector     s = hvx_vec_add_f32_f32(Q6_V_lo_W(d), Q6_V_hi_W(d));
        const HVX_Vector     m = hvx_vec_sub_f32_f32(Q6_V_lo_W(d), Q6_V_hi_W(d));
        v = Q6_V_lo_W(Q6_W_vshuff_VVR(m, s, -8));
    }
    {
        const HVX_VectorPair d = Q6_W_vdeal_VVR(v, v, -16);
        const HVX_Vector     s = hvx_vec_add_f32_f32(Q6_V_lo_W(d), Q6_V_hi_W(d));
        const HVX_Vector     m = hvx_vec_sub_f32_f32(Q6_V_lo_W(d), Q6_V_hi_W(d));
        v = Q6_V_lo_W(Q6_W_vshuff_VVR(m, s, -16));
    }
    {
        const HVX_VectorPair d = Q6_W_vdeal_VVR(v, v, -32);
        const HVX_Vector     s = hvx_vec_add_f32_f32(Q6_V_lo_W(d), Q6_V_hi_W(d));
        const HVX_Vector     m = hvx_vec_sub_f32_f32(Q6_V_lo_W(d), Q6_V_hi_W(d));
        v = Q6_V_lo_W(Q6_W_vshuff_VVR(m, s, -32));
    }
    // Stage 4 (dist 16 = 64B): low 64B = lo + hi, high 64B = lo - hi
    {
        const HVX_Vector hi = Q6_V_vror_VR(v, 64);
        const HVX_Vector s  = hvx_vec_add_f32_f32(v, hi);
        const HVX_Vector m  = hvx_vec_sub_f32_f32(v, hi);
        v = Q6_V_lo_W(Q6_W_vshuff_VVR(m, s, -64));
    }
    return hvx_vec_mul_f32_f32(v, hvx_vec_splat_f32(KV2_INV_SQRT32));
}

// Sign-magnitude 2-bit KV dequant for one block-32 (8 bytes qs -> 32 FP32 rotated lanes).
// Uses zero LUT loads: bit 0 selects d*c_lo vs d*c_hi via vmux; bit 1 injects IEEE sign bit.
static inline HVX_Vector hvx_kv2_dequant_rot_blk32_f32(const kv2_fwht32_block * blk) {
    uint32_t w0 = 0;
    uint32_t w1 = 0;
    memcpy(&w0, blk->qs + 0, 4);
    memcpy(&w1, blk->qs + 4, 4);

    // Build 32-lane bit shifts: lanes 0..15 hold w0, lanes 16..31 hold w1; lane k extracts bits [2*(k&15) .. +1].
    static const uint32_t __attribute__((aligned(128))) shift_tab[32] = {
        0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
        0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
    };
    const HVX_Vector     vw0    = Q6_V_vsplat_R((int32_t) w0);
    const HVX_Vector     vw1    = Q6_V_vsplat_R((int32_t) w1);
    const HVX_Vector     vpack  = Q6_V_lo_W(Q6_W_vshuff_VVR(vw1, vw0, -64));
    const HVX_Vector     vsh    = *(const HVX_Vector *) shift_tab;
    // Arithmetic right shift by 2*(k&15) preserves exact bits [1:0] for all lanes including k=15,31.
    const HVX_Vector     vcodes = Q6_Vw_vasr_VwVw(vpack, vsh);

    const float          d     = kv2_fp16_bits_to_fp32(blk->d_f16);
    const HVX_Vector     vc_lo = hvx_vec_splat_f32(d * KV2_LLOYD_C_LO);
    const HVX_Vector     vc_hi = hvx_vec_splat_f32(d * KV2_LLOYD_C_HI);
    const HVX_VectorPred q_hi  = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(vcodes, Q6_V_vsplat_R(1)), Q6_V_vsplat_R(1));
    const HVX_Vector     vmag  = Q6_V_vmux_QVV(q_hi, vc_hi, vc_lo);
    const HVX_Vector     vsign = Q6_V_vand_VV(Q6_Vw_vasl_VwR(vcodes, 30), Q6_V_vsplat_R((int32_t) 0x80000000u));
    return Q6_V_vor_VV(vmag, vsign);
}

// Batched 4-block (128-element head) rotated Q.K dot product in Vqf32 (zero inverse FWHT!).
static inline float hvx_kv2_dot_qrot_k2_f32(
        const HVX_Vector * restrict q_rot,
        const kv2_fwht32_block * restrict k_blks,
        uint32_t n_blocks) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    uint32_t nb = 0;
    for (; nb + 1 < n_blocks; nb += 2) {
        const HVX_Vector k0 = hvx_kv2_dequant_rot_blk32_f32(&k_blks[nb + 0]);
        const HVX_Vector k1 = hvx_kv2_dequant_rot_blk32_f32(&k_blks[nb + 1]);
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(q_rot[nb + 0], k0));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(q_rot[nb + 1], k1));
    }
    if (nb < n_blocks) {
        const HVX_Vector k0 = hvx_kv2_dequant_rot_blk32_f32(&k_blks[nb]);
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(q_rot[nb], k0));
    }
    HVX_Vector s = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(acc0, acc1));
    s = hvx_vec_add_f32_f32(s, Q6_V_vror_VR(s, 64));
    s = hvx_vec_add_f32_f32(s, Q6_V_vror_VR(s, 32));
    s = hvx_vec_add_f32_f32(s, Q6_V_vror_VR(s, 16));
    s = hvx_vec_add_f32_f32(s, Q6_V_vror_VR(s, 8));
    s = hvx_vec_add_f32_f32(s, Q6_V_vror_VR(s, 4));
    union { int32_t i; float f; } u = { .i = Q6_R_vextract_VR(s, 0) };
    return u.f;
}

// Batched rotated P.V weighted accumulation in Vqf32 (caller applies single hvx_kv2_fwht32_f32 at end).
static inline void hvx_kv2_accum_pv_rot_f32(
        float weight,
        const kv2_fwht32_block * restrict v_blks,
        uint32_t n_blocks,
        HVX_Vector * restrict acc_qf) {
    const HVX_Vector vw = hvx_vec_splat_f32(weight);
    for (uint32_t nb = 0; nb < n_blocks; ++nb) {
        const HVX_Vector vr = hvx_kv2_dequant_rot_blk32_f32(&v_blks[nb]);
        acc_qf[nb] = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qf[nb], Q6_Vqf32_vmpy_VsfVsf(vw, vr));
    }
}

#endif // __HVX_ARCH__

#endif // HVX_KV_2BIT_H
