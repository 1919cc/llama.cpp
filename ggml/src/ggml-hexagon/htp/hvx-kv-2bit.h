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
#if defined(__GNUC__) || defined(__clang__)
            const uint32_t shift = (uint32_t) __builtin_clz(mant) - 21u;
            out = sign | ((113u - shift) << 23) | (((mant << shift) & 0x03FFu) << 13);
#else
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | (exp << 23) | (mant << 13);
#endif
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
    float clean[32];
    for (uint32_t i = 0; i < 32; ++i) {
        clean[i] = isfinite(x[i]) ? x[i] : 0.0f;
    }
    float r[32];
    kv2_fwht32_f32_scalar(clean, r);
    float ss = 0.0f;
    for (uint32_t i = 0; i < 32; ++i) {
        ss += r[i] * r[i];
    }
    const float rms = sqrtf(ss * (1.0f / 32.0f));
    if (!(rms > 1e-12f) || !isfinite(rms)) {
        out->d_f16 = 0;
        memset(out->qs, 0, sizeof(out->qs));
        return;
    }
    out->d_f16 = kv2_fp32_to_fp16_bits(rms);
    const float d = kv2_fp16_bits_to_fp32(out->d_f16);
    if (!(d > 1e-12f)) {
        out->d_f16 = 0;
        memset(out->qs, 0, sizeof(out->qs));
        return;
    }
    const float inv_d = 1.0f / d;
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
    if ((blk->d_f16 & 0x7FFFu) == 0u || (blk->d_f16 & 0x7C00u) == 0x7C00u) {
        memset(out_rot, 0, 32u * sizeof(float));
        return;
    }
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

// 4-token batched rotated Q.K dot product (scalar reference).
static inline void kv2_dot4_qrot_k2_scalar(
        const float *            q_rot,
        const kv2_fwht32_block * k0,
        const kv2_fwht32_block * k1,
        const kv2_fwht32_block * k2,
        const kv2_fwht32_block * k3,
        uint32_t                 n_blocks,
        float                    out_dots[4]) {
    out_dots[0] = kv2_dot_qrot_k2_scalar(q_rot, k0, n_blocks);
    out_dots[1] = kv2_dot_qrot_k2_scalar(q_rot, k1, n_blocks);
    out_dots[2] = kv2_dot_qrot_k2_scalar(q_rot, k2, n_blocks);
    out_dots[3] = kv2_dot_qrot_k2_scalar(q_rot, k3, n_blocks);
}

// 4-token batched rotated P.V weighted accumulation (scalar reference).
static inline void kv2_accum4_pv_rot_scalar(
        const float              w[4],
        const kv2_fwht32_block * v0,
        const kv2_fwht32_block * v1,
        const kv2_fwht32_block * v2,
        const kv2_fwht32_block * v3,
        uint32_t                 n_blocks,
        float *                  acc_rot) {
    kv2_accum_pv_rot_scalar(w[0], v0, n_blocks, acc_rot);
    kv2_accum_pv_rot_scalar(w[1], v1, n_blocks, acc_rot);
    kv2_accum_pv_rot_scalar(w[2], v2, n_blocks, acc_rot);
    kv2_accum_pv_rot_scalar(w[3], v3, n_blocks, acc_rot);
}

#ifdef __HVX_ARCH__

static inline HVX_Vector hvx_kv2_splat_f32(float f) {
    uint32_t bits = 0;
    memcpy(&bits, &f, sizeof(bits));
    return Q6_V_vsplat_R((int32_t) bits);
}

static const uint32_t __attribute__((aligned(128))) hvx_kv2_shift_tab[32] = {
    0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
    0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
};

static inline float kv2_sqrtf_inline(float x) {
    if (!(x > 0.0f) || !isfinite(x)) {
        return 0.0f;
    }
    // Division-free rsqrt + 4 Newton steps avoids __hexagon_divsf3 libcall and eliminates HVX spills
    uint32_t bits = 0;
    memcpy(&bits, &x, sizeof(bits));
    bits = 0x5F375A86u - (bits >> 1);
    float y = 0.0f;
    memcpy(&y, &bits, sizeof(y));
    const float hx = 0.5f * x;
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    return x * y;
}

static inline HVX_Vector hvx_kv2_add_f32(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
}

static inline HVX_Vector hvx_kv2_sub_f32(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b));
}

static inline HVX_Vector hvx_kv2_mul_f32(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
}

// Symmetric 5-stage normalized FWHT32 on one HVX FP32 vector (normalized per stage, zero spills).
static inline HVX_Vector hvx_kv2_fwht32_f32(HVX_Vector v) {
    {
        const HVX_VectorPair d = Q6_W_vdeal_VVR(v, v, -4);
        const HVX_Vector     s = hvx_kv2_add_f32(Q6_V_lo_W(d), Q6_V_hi_W(d));
        const HVX_Vector     m = hvx_kv2_sub_f32(Q6_V_lo_W(d), Q6_V_hi_W(d));
        v = Q6_V_lo_W(Q6_W_vshuff_VVR(m, s, -4));
    }
    {
        const HVX_VectorPair d = Q6_W_vdeal_VVR(v, v, -8);
        const HVX_Vector     s = hvx_kv2_add_f32(Q6_V_lo_W(d), Q6_V_hi_W(d));
        const HVX_Vector     m = hvx_kv2_sub_f32(Q6_V_lo_W(d), Q6_V_hi_W(d));
        v = Q6_V_lo_W(Q6_W_vshuff_VVR(m, s, -8));
    }
    {
        const HVX_VectorPair d = Q6_W_vdeal_VVR(v, v, -16);
        const HVX_Vector     s = hvx_kv2_add_f32(Q6_V_lo_W(d), Q6_V_hi_W(d));
        const HVX_Vector     m = hvx_kv2_sub_f32(Q6_V_lo_W(d), Q6_V_hi_W(d));
        v = Q6_V_lo_W(Q6_W_vshuff_VVR(m, s, -16));
    }
    {
        const HVX_VectorPair d = Q6_W_vdeal_VVR(v, v, -32);
        const HVX_Vector     s = hvx_kv2_add_f32(Q6_V_lo_W(d), Q6_V_hi_W(d));
        const HVX_Vector     m = hvx_kv2_sub_f32(Q6_V_lo_W(d), Q6_V_hi_W(d));
        v = Q6_V_lo_W(Q6_W_vshuff_VVR(m, s, -32));
    }
    {
        const HVX_Vector hi = Q6_V_vror_VR(v, 64);
        const HVX_Vector s  = hvx_kv2_add_f32(v, hi);
        const HVX_Vector m  = hvx_kv2_sub_f32(v, hi);
        v = Q6_V_lo_W(Q6_W_vshuff_VVR(m, s, -64));
    }
    return hvx_kv2_mul_f32(v, hvx_kv2_splat_f32(KV2_INV_SQRT32));
}

static inline void hvx_kv2_zero_block(kv2_fwht32_block * out) {
    out->d_f16 = 0;
    for (uint32_t i = 0; i < 8; ++i) {
        out->qs[i] = 0;
    }
}

// Full-HVX FWHT32 + 2-bit Lloyd-Max block quantizer with NaN/Inf and zero-block guards (zero libcall spills).
static inline void hvx_kv2_quantize_blk32_f32(HVX_Vector vx, kv2_fwht32_block * out) {
    const HVX_Vector     vexp_mask = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector     vzero     = Q6_V_vzero();
    const HVX_VectorPred q_nonfin  = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(vx, vexp_mask), vexp_mask);
    vx = Q6_V_vmux_QVV(q_nonfin, vzero, vx);

    const HVX_Vector vr = hvx_kv2_fwht32_f32(vx);

    // Convert to Vsf before vror tree reduction to avoid Vqf32/Vsf alias issues across vror
    HVX_Vector vss = hvx_kv2_mul_f32(vr, vr);
    vss = hvx_kv2_add_f32(vss, Q6_V_vror_VR(vss, 64));
    vss = hvx_kv2_add_f32(vss, Q6_V_vror_VR(vss, 32));
    vss = hvx_kv2_add_f32(vss, Q6_V_vror_VR(vss, 16));
    vss = hvx_kv2_add_f32(vss, Q6_V_vror_VR(vss, 8));
    vss = hvx_kv2_add_f32(vss, Q6_V_vror_VR(vss, 4));
    union { int32_t i; float f; } uss = { .i = Q6_R_vextract_VR(vss, 0) };

    const float rms = kv2_sqrtf_inline(uss.f * (1.0f / 32.0f));
    if (!(rms > 1e-12f) || !isfinite(rms)) {
        hvx_kv2_zero_block(out);
        return;
    }
    out->d_f16 = kv2_fp32_to_fp16_bits(rms);
    const float d = kv2_fp16_bits_to_fp32(out->d_f16);
    if (!(d > 1e-12f)) {
        hvx_kv2_zero_block(out);
        return;
    }

    const float thresh = d * KV2_LLOYD_THRESH;
    uint32_t thresh_bits = 0;
    memcpy(&thresh_bits, &thresh, sizeof(thresh_bits));

    const HVX_Vector     vabs   = Q6_V_vand_VV(vr, Q6_V_vsplat_R(0x7FFFFFFF));
    const HVX_Vector     vth    = Q6_V_vsplat_R((int32_t) thresh_bits);
    const HVX_VectorPred q_lo   = Q6_Q_vcmp_gt_VwVw(vth, vabs);
    const HVX_Vector     vmag   = Q6_V_vmux_QVV(q_lo, vzero, Q6_V_vsplat_R(1));
    const HVX_VectorPred q_nz   = Q6_Q_vcmp_gt_VwVw(vabs, vzero);
    const HVX_VectorPred q_neg  = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(vzero, vr), q_nz);
    const HVX_Vector     vcodes = Q6_V_vor_VV(vmag, Q6_V_vand_QV(q_neg, Q6_V_vsplat_R(2)));

    const HVX_Vector vsh = *(const HVX_Vector *) hvx_kv2_shift_tab;
    HVX_Vector vpack = Q6_Vw_vasl_VwVw(vcodes, vsh);
    vpack = Q6_V_vor_VV(vpack, Q6_V_vror_VR(vpack, 32));
    vpack = Q6_V_vor_VV(vpack, Q6_V_vror_VR(vpack, 16));
    vpack = Q6_V_vor_VV(vpack, Q6_V_vror_VR(vpack, 8));
    vpack = Q6_V_vor_VV(vpack, Q6_V_vror_VR(vpack, 4));
    const uint32_t w0 = (uint32_t) Q6_R_vextract_VR(vpack, 0);
    const uint32_t w1 = (uint32_t) Q6_R_vextract_VR(vpack, 64);
    memcpy(out->qs + 0, &w0, 4);
    memcpy(out->qs + 4, &w1, 4);
}

// Branchless sign-magnitude 2-bit KV dequant with fused scalar scale (eliminates vector vmpy in P.V).
static inline HVX_Vector hvx_kv2_dequant_rot_blk32_scaled_f32(
        const kv2_fwht32_block * blk,
        float                    scale,
        HVX_Vector               vsh,
        HVX_Vector               v1,
        HVX_Vector               vsign_mask) {
    uint32_t w0 = 0;
    uint32_t w1 = 0;
    memcpy(&w0, blk->qs + 0, 4);
    memcpy(&w1, blk->qs + 4, 4);

    const uint16_t h    = blk->d_f16;
    const int      bad  = ((h & 0x7FFFu) == 0u) || ((h & 0x7C00u) == 0x7C00u);
    const float    d    = bad ? 0.0f : kv2_fp16_bits_to_fp32(h);
    const float    sd   = d * scale;
    uint32_t       sbits = 0;
    memcpy(&sbits, &sd, sizeof(sbits));
    const uint32_t sign_flip = sbits & 0x80000000u;
    const uint32_t abits     = sbits & 0x7FFFFFFFu;
    float          asd       = 0.0f;
    memcpy(&asd, &abits, sizeof(asd));

    const HVX_Vector     vw0    = Q6_V_vsplat_R((int32_t) w0);
    const HVX_Vector     vw1    = Q6_V_vsplat_R((int32_t) w1);
    const HVX_Vector     vpack  = Q6_V_lo_W(Q6_W_vshuff_VVR(vw1, vw0, -64));
    const HVX_Vector     vcodes = Q6_Vw_vasr_VwVw(vpack, vsh);

    const HVX_Vector     vc_lo = hvx_kv2_splat_f32(asd * KV2_LLOYD_C_LO);
    const HVX_Vector     vc_hi = hvx_kv2_splat_f32(asd * KV2_LLOYD_C_HI);
    const HVX_VectorPred q_hi  = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(vcodes, v1), v1);
    const HVX_Vector     vmag  = Q6_V_vmux_QVV(q_hi, vc_hi, vc_lo);
    const HVX_Vector     vsign = Q6_V_vxor_VV(
        Q6_V_vand_VV(Q6_Vw_vasl_VwR(vcodes, 30), vsign_mask),
        Q6_V_vsplat_R((int32_t) sign_flip));
    return Q6_V_vor_VV(vmag, vsign);
}

static inline HVX_Vector hvx_kv2_dequant_rot_blk32_const_f32(
        const kv2_fwht32_block * blk,
        HVX_Vector               vsh,
        HVX_Vector               v1,
        HVX_Vector               vsign_mask) {
    uint32_t w0 = 0;
    uint32_t w1 = 0;
    memcpy(&w0, blk->qs + 0, 4);
    memcpy(&w1, blk->qs + 4, 4);

    const uint16_t h   = blk->d_f16;
    const int      bad = ((h & 0x7FFFu) == 0u) || ((h & 0x7C00u) == 0x7C00u);
    const float    d   = bad ? 0.0f : kv2_fp16_bits_to_fp32(h);

    const HVX_Vector     vw0    = Q6_V_vsplat_R((int32_t) w0);
    const HVX_Vector     vw1    = Q6_V_vsplat_R((int32_t) w1);
    const HVX_Vector     vpack  = Q6_V_lo_W(Q6_W_vshuff_VVR(vw1, vw0, -64));
    const HVX_Vector     vcodes = Q6_Vw_vasr_VwVw(vpack, vsh);

    const HVX_Vector     vc_lo = hvx_kv2_splat_f32(d * KV2_LLOYD_C_LO);
    const HVX_Vector     vc_hi = hvx_kv2_splat_f32(d * KV2_LLOYD_C_HI);
    const HVX_VectorPred q_hi  = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(vcodes, v1), v1);
    const HVX_Vector     vmag  = Q6_V_vmux_QVV(q_hi, vc_hi, vc_lo);
    const HVX_Vector     vsign = Q6_V_vand_VV(Q6_Vw_vasl_VwR(vcodes, 30), vsign_mask);
    return Q6_V_vor_VV(vmag, vsign);
}

// Sign-magnitude 2-bit KV dequant for one block-32 (8 bytes qs -> 32 FP32 rotated lanes).
static inline HVX_Vector hvx_kv2_dequant_rot_blk32_f32(const kv2_fwht32_block * blk) {
    const HVX_Vector vsh        = *(const HVX_Vector *) hvx_kv2_shift_tab;
    const HVX_Vector v1         = Q6_V_vsplat_R(1);
    const HVX_Vector vsign_mask = Q6_V_vsplat_R((int32_t) 0x80000000u);
    return hvx_kv2_dequant_rot_blk32_const_f32(blk, vsh, v1, vsign_mask);
}

static inline float hvx_kv2_hsum_vqf32(HVX_Vector acc) {
    HVX_Vector s = Q6_Vsf_equals_Vqf32(acc);
    s = hvx_kv2_add_f32(s, Q6_V_vror_VR(s, 64));
    s = hvx_kv2_add_f32(s, Q6_V_vror_VR(s, 32));
    s = hvx_kv2_add_f32(s, Q6_V_vror_VR(s, 16));
    s = hvx_kv2_add_f32(s, Q6_V_vror_VR(s, 8));
    s = hvx_kv2_add_f32(s, Q6_V_vror_VR(s, 4));
    union { int32_t i; float f; } u = { .i = Q6_R_vextract_VR(s, 0) };
    return u.f;
}

static inline float hvx_kv2_dot_qrot_k2_const_f32(
        const HVX_Vector * restrict       q_rot,
        const kv2_fwht32_block * restrict k_blks,
        uint32_t                          n_blocks,
        HVX_Vector                        vsh,
        HVX_Vector                        v1,
        HVX_Vector                        vsign_mask) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    uint32_t nb = 0;
    for (; nb + 1 < n_blocks; nb += 2) {
        const HVX_Vector k0 = hvx_kv2_dequant_rot_blk32_const_f32(&k_blks[nb + 0], vsh, v1, vsign_mask);
        const HVX_Vector k1 = hvx_kv2_dequant_rot_blk32_const_f32(&k_blks[nb + 1], vsh, v1, vsign_mask);
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(q_rot[nb + 0], k0));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(q_rot[nb + 1], k1));
    }
    if (nb < n_blocks) {
        const HVX_Vector k0 = hvx_kv2_dequant_rot_blk32_const_f32(&k_blks[nb], vsh, v1, vsign_mask);
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(q_rot[nb], k0));
    }
    return hvx_kv2_hsum_vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(acc0, acc1));
}

// Batched head rotated Q.K dot product in Vqf32 with hoisted constants (zero inverse FWHT).
static inline float hvx_kv2_dot_qrot_k2_f32(
        const HVX_Vector * restrict q_rot,
        const kv2_fwht32_block * restrict k_blks,
        uint32_t n_blocks) {
    const HVX_Vector vsh        = *(const HVX_Vector *) hvx_kv2_shift_tab;
    const HVX_Vector v1         = Q6_V_vsplat_R(1);
    const HVX_Vector vsign_mask = Q6_V_vsplat_R((int32_t) 0x80000000u);
    return hvx_kv2_dot_qrot_k2_const_f32(q_rot, k_blks, n_blocks, vsh, v1, vsign_mask);
}

// 4-token batched rotated Q.K dot product: hoists HVX constants once across all 4 tokens (0 spills).
static inline void hvx_kv2_dot4_qrot_k2_f32(
        const HVX_Vector * restrict       q_rot,
        const kv2_fwht32_block * restrict k0,
        const kv2_fwht32_block * restrict k1,
        const kv2_fwht32_block * restrict k2,
        const kv2_fwht32_block * restrict k3,
        uint32_t                          n_blocks,
        float                             out_dots[4]) {
    const HVX_Vector vsh        = *(const HVX_Vector *) hvx_kv2_shift_tab;
    const HVX_Vector v1         = Q6_V_vsplat_R(1);
    const HVX_Vector vsign_mask = Q6_V_vsplat_R((int32_t) 0x80000000u);
    out_dots[0] = hvx_kv2_dot_qrot_k2_const_f32(q_rot, k0, n_blocks, vsh, v1, vsign_mask);
    out_dots[1] = hvx_kv2_dot_qrot_k2_const_f32(q_rot, k1, n_blocks, vsh, v1, vsign_mask);
    out_dots[2] = hvx_kv2_dot_qrot_k2_const_f32(q_rot, k2, n_blocks, vsh, v1, vsign_mask);
    out_dots[3] = hvx_kv2_dot_qrot_k2_const_f32(q_rot, k3, n_blocks, vsh, v1, vsign_mask);
}

static inline void hvx_kv2_accum_pv_rot_const_f32(
        float                             weight,
        const kv2_fwht32_block * restrict v_blks,
        uint32_t                          n_blocks,
        HVX_Vector * restrict             acc_qf,
        HVX_Vector                        vsh,
        HVX_Vector                        v1,
        HVX_Vector                        vsign_mask) {
    for (uint32_t nb = 0; nb < n_blocks; ++nb) {
        const HVX_Vector vr = hvx_kv2_dequant_rot_blk32_scaled_f32(&v_blks[nb], weight, vsh, v1, vsign_mask);
        acc_qf[nb] = Q6_Vqf32_vadd_Vqf32Vsf(acc_qf[nb], vr);
    }
}

// Batched rotated P.V weighted accumulation in Vqf32 with scalar-folded weight (zero vector vmpy).
static inline void hvx_kv2_accum_pv_rot_f32(
        float weight,
        const kv2_fwht32_block * restrict v_blks,
        uint32_t n_blocks,
        HVX_Vector * restrict acc_qf) {
    const HVX_Vector vsh        = *(const HVX_Vector *) hvx_kv2_shift_tab;
    const HVX_Vector v1         = Q6_V_vsplat_R(1);
    const HVX_Vector vsign_mask = Q6_V_vsplat_R((int32_t) 0x80000000u);
    hvx_kv2_accum_pv_rot_const_f32(weight, v_blks, n_blocks, acc_qf, vsh, v1, vsign_mask);
}

// 4-token batched rotated P.V weighted accumulation: hoists HVX constants + scalar-folded weights (0 spills).
static inline void hvx_kv2_accum4_pv_rot_f32(
        const float                       w[4],
        const kv2_fwht32_block * restrict v0,
        const kv2_fwht32_block * restrict v1,
        const kv2_fwht32_block * restrict v2,
        const kv2_fwht32_block * restrict v3,
        uint32_t                          n_blocks,
        HVX_Vector * restrict             acc_qf) {
    const HVX_Vector vsh        = *(const HVX_Vector *) hvx_kv2_shift_tab;
    const HVX_Vector v1_mask    = Q6_V_vsplat_R(1);
    const HVX_Vector vsign_mask = Q6_V_vsplat_R((int32_t) 0x80000000u);
    hvx_kv2_accum_pv_rot_const_f32(w[0], v0, n_blocks, acc_qf, vsh, v1_mask, vsign_mask);
    hvx_kv2_accum_pv_rot_const_f32(w[1], v1, n_blocks, acc_qf, vsh, v1_mask, vsign_mask);
    hvx_kv2_accum_pv_rot_const_f32(w[2], v2, n_blocks, acc_qf, vsh, v1_mask, vsign_mask);
    hvx_kv2_accum_pv_rot_const_f32(w[3], v3, n_blocks, acc_qf, vsh, v1_mask, vsign_mask);
}

#endif // __HVX_ARCH__

#endif // HVX_KV_2BIT_H
