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
// Fast-QJL unbiased scale for orthonormal P = H_32 * D_sign (d=32): sqrt(pi / (2 * 32))
#define KV2_QJL_SCALE        0.221556731f
// Balanced 16-of-32 deterministic Rademacher sign mask for P = H_32 * D_sign
#define KV2_QJL_RADEMACHER   0x69A5C35Au

typedef struct {
    uint16_t d_f16;
    uint8_t  qs[8];
} kv2_fwht32_block;

// 16 B / 32 elems (4.0 bpw, 4.0x vs FP16): 2-bit Lloyd-Max base + 1-bit Fast-QJL unbiased residual sketch
typedef struct {
    kv2_fwht32_block base;
    uint16_t         r_norm_f16;
    uint32_t         qjl_bits;
} kv2_qjl32_block;

static inline int kv2_isfinite(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    return (u & 0x7F800000u) != 0x7F800000u;
}

#if defined(__GNUC__) || defined(__clang__)
#define KV2_ALWAYS_INLINE static inline __attribute__((always_inline))
#else
#define KV2_ALWAYS_INLINE static inline
#endif

KV2_ALWAYS_INLINE uint16_t kv2_fp32_to_fp16_bits(float f) {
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
        clean[i] = kv2_isfinite(x[i]) ? x[i] : 0.0f;
    }
    float r[32];
    kv2_fwht32_f32_scalar(clean, r);
    float ss = 0.0f;
    for (uint32_t i = 0; i < 32; ++i) {
        ss += r[i] * r[i];
    }
    const float rms = sqrtf(ss * (1.0f / 32.0f));
    if (!(rms > 1e-12f) || !kv2_isfinite(rms)) {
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

#define KV2_FA_MAX_BLOCKS 16u // supports head_dim up to 512 (16 * 32)

// Zero-libm Cody-Waite degree-5 expf (max rel err < 2e-7 for x <= 0, safe underflow flush to 0).
static inline float kv2_expf_inline(float x) {
    if (!(x > -87.3f)) {
        return 0.0f;
    }
    if (x > 88.0f) {
        x = 88.0f;
    }
    const float    kf = x * 1.4426950408889634f;
    const int32_t  k  = (int32_t) (kf >= 0.0f ? (kf + 0.5f) : (kf - 0.5f));
    const float    fk = (float) k;
    const float    r  = (x - fk * 0.693145751953125f) - fk * 1.428606765330187e-6f;
    const float    p  = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
    const uint32_t eb = (uint32_t) (k + 127) << 23;
    float          sc = 0.0f;
    memcpy(&sc, &eb, sizeof(sc));
    return p * sc;
}

static inline float kv2_tanhf_inline(float x) {
    if (!kv2_isfinite(x)) {
        return 0.0f;
    }
    const float ax = x < 0.0f ? -x : x;
    if (ax >= 9.0f) {
        return x < 0.0f ? -1.0f : 1.0f;
    }
    const float e = kv2_expf_inline(-2.0f * ax);
    const float t = (1.0f - e) / (1.0f + e);
    return x < 0.0f ? -t : t;
}

static inline float kv2_fa_apply_score(float dot, float scale, float logit_softcap, float mask_val) {
    float s = dot * scale;
    if (logit_softcap > 0.0f) {
        s = logit_softcap * kv2_tanhf_inline(s / logit_softcap);
    }
    s += mask_val;
    return kv2_isfinite(s) ? s : -1e30f;
}

// End-to-end scalar reference: online-softmax rotated-space 2-bit KV FlashAttention decode.
// Rotates Q once and inverse-rotates O once (zero per-token FWHT); supports optional softcap & additive mask.
static inline int kv2_fa_decode_seq_f32_scalar(
        const float *            q_in,
        const kv2_fwht32_block * k_cache,
        const kv2_fwht32_block * v_cache,
        uint32_t                 n_blocks,
        uint32_t                 n_kv,
        float                    scale,
        float                    logit_softcap,
        const float *            mask,
        float *                  out) {
    if (!out || n_blocks == 0 || n_blocks > KV2_FA_MAX_BLOCKS) {
        return 0;
    }
    const uint32_t head_dim = n_blocks * QK_KV2_FWHT32;
    if (!q_in || !k_cache || !v_cache || n_kv == 0 || !kv2_isfinite(scale) ||
        !kv2_isfinite(logit_softcap) || logit_softcap < 0.0f) {
        memset(out, 0, head_dim * sizeof(float));
        return 0;
    }

    float q_rot[KV2_FA_MAX_BLOCKS * QK_KV2_FWHT32];
    float acc_rot[KV2_FA_MAX_BLOCKS * QK_KV2_FWHT32];
    memset(acc_rot, 0, head_dim * sizeof(float));
    for (uint32_t nb = 0; nb < n_blocks; ++nb) {
        float q_clean[32];
        for (uint32_t i = 0; i < 32u; ++i) {
            const float v = q_in[nb * 32u + i];
            q_clean[i] = kv2_isfinite(v) ? v : 0.0f;
        }
        kv2_fwht32_f32_scalar(q_clean, &q_rot[nb * 32u]);
    }

    float m = -1e30f;
    float l = 0.0f;
    for (uint32_t t = 0; t < n_kv; ++t) {
        const float mv = mask ? mask[t] : 0.0f;
        if (!kv2_isfinite(mv) || mv <= -1e9f) {
            continue;
        }
        const float dot   = kv2_dot_qrot_k2_scalar(q_rot, &k_cache[t * n_blocks], n_blocks);
        const float s     = kv2_fa_apply_score(dot, scale, logit_softcap, mv);
        const float m_new = (s > m) ? s : m;
        const float alpha = (l > 0.0f) ? kv2_expf_inline(m - m_new) : 0.0f;
        const float p     = kv2_expf_inline(s - m_new);
        if (l > 0.0f && alpha != 1.0f) {
            for (uint32_t i = 0; i < head_dim; ++i) {
                acc_rot[i] *= alpha;
            }
        }
        kv2_accum_pv_rot_scalar(p, &v_cache[t * n_blocks], n_blocks, acc_rot);
        l = l * alpha + p;
        m = m_new;
    }

    if (!(l > 0.0f) || !kv2_isfinite(l)) {
        memset(out, 0, head_dim * sizeof(float));
        return 1;
    }
    const float inv_l = 1.0f / l;
    for (uint32_t i = 0; i < head_dim; ++i) {
        acc_rot[i] *= inv_l;
    }
    for (uint32_t nb = 0; nb < n_blocks; ++nb) {
        kv2_fwht32_f32_scalar(&acc_rot[nb * 32u], &out[nb * 32u]);
    }
    return 1;
}

// Fast-QJL projection P(x_rot) = H_32 * (D_sign * x_rot) for unbiased 1-bit residual inner products.
static inline void kv2_qjl_project_rot_f32_scalar(const float * x_rot, float * out_proj) {
    float flipped[32];
    for (uint32_t i = 0; i < 32u; ++i) {
        const float v = kv2_isfinite(x_rot[i]) ? x_rot[i] : 0.0f;
        flipped[i] = ((KV2_QJL_RADEMACHER >> i) & 1u) ? -v : v;
    }
    kv2_fwht32_f32_scalar(flipped, out_proj);
}

static inline void kv2_qjl_quantize_block_f32_scalar(const float * x, kv2_qjl32_block * out) {
    float clean[32];
    for (uint32_t i = 0; i < 32u; ++i) {
        clean[i] = kv2_isfinite(x[i]) ? x[i] : 0.0f;
    }
    kv2_quantize_block_f32_scalar(clean, &out->base);
    if ((out->base.d_f16 & 0x7FFFu) == 0u) {
        out->r_norm_f16 = 0u;
        out->qjl_bits   = 0u;
        return;
    }
    float k_rot[32], k_hat[32], res[32], r_proj[32];
    kv2_fwht32_f32_scalar(clean, k_rot);
    kv2_dequantize_rot_block_f32_scalar(&out->base, k_hat);
    float ss = 0.0f;
    for (uint32_t i = 0; i < 32u; ++i) {
        res[i] = k_rot[i] - k_hat[i];
        ss += res[i] * res[i];
    }
    const float r_norm = sqrtf(ss);
    if (!(r_norm > 1e-12f) || !kv2_isfinite(r_norm)) {
        out->r_norm_f16 = 0u;
        out->qjl_bits   = 0u;
        return;
    }
    out->r_norm_f16 = kv2_fp32_to_fp16_bits(r_norm);
    kv2_qjl_project_rot_f32_scalar(res, r_proj);
    uint32_t bits = 0u;
    for (uint32_t i = 0; i < 32u; ++i) {
        if (r_proj[i] < 0.0f) {
            bits |= (1u << i);
        }
    }
    out->qjl_bits = bits;
}

static inline float kv2_qjl_dot_qrot_k_scalar(
        const float *           q_rot,
        const float *           q_qjl,
        const kv2_qjl32_block * k_blks,
        uint32_t                n_blocks) {
    float sum = 0.0f;
    for (uint32_t nb = 0; nb < n_blocks; ++nb) {
        float kr[32];
        kv2_dequantize_rot_block_f32_scalar(&k_blks[nb].base, kr);
        const float * qb = q_rot + nb * 32u;
        for (uint32_t i = 0; i < 32u; ++i) {
            sum += qb[i] * kr[i];
        }
        const uint16_t rh = k_blks[nb].r_norm_f16;
        if ((rh & 0x7FFFu) != 0u && (rh & 0x7C00u) != 0x7C00u) {
            const float    r_scale = kv2_fp16_bits_to_fp32(rh) * KV2_QJL_SCALE;
            const uint32_t bits    = k_blks[nb].qjl_bits;
            const float *  qp      = q_qjl + nb * 32u;
            float          rsum    = 0.0f;
            for (uint32_t i = 0; i < 32u; ++i) {
                rsum += ((bits >> i) & 1u) ? -qp[i] : qp[i];
            }
            sum += r_scale * rsum;
        }
    }
    return sum;
}

// Scalar reference for unbiased QJL-Key + 2-bit-Value online-softmax FlashAttention decode.
static inline int kv2_qjl_fa_decode_seq_f32_scalar(
        const float *            q_in,
        const kv2_qjl32_block *  k_cache,
        const kv2_fwht32_block * v_cache,
        uint32_t                 n_blocks,
        uint32_t                 n_kv,
        float                    scale,
        float                    logit_softcap,
        const float *            mask,
        float *                  out) {
    if (!out || n_blocks == 0 || n_blocks > KV2_FA_MAX_BLOCKS) {
        return 0;
    }
    const uint32_t head_dim = n_blocks * QK_KV2_FWHT32;
    if (!q_in || !k_cache || !v_cache || n_kv == 0 || !kv2_isfinite(scale) ||
        !kv2_isfinite(logit_softcap) || logit_softcap < 0.0f) {
        memset(out, 0, head_dim * sizeof(float));
        return 0;
    }

    float q_rot[KV2_FA_MAX_BLOCKS * QK_KV2_FWHT32];
    float q_qjl[KV2_FA_MAX_BLOCKS * QK_KV2_FWHT32];
    float acc_rot[KV2_FA_MAX_BLOCKS * QK_KV2_FWHT32];
    for (uint32_t nb = 0; nb < n_blocks; ++nb) {
        float qc[32];
        for (uint32_t i = 0; i < 32u; ++i) {
            const float v = q_in[nb * 32u + i];
            qc[i] = kv2_isfinite(v) ? v : 0.0f;
        }
        kv2_fwht32_f32_scalar(qc, &q_rot[nb * 32u]);
        kv2_qjl_project_rot_f32_scalar(&q_rot[nb * 32u], &q_qjl[nb * 32u]);
    }
    memset(acc_rot, 0, head_dim * sizeof(float));

    float m = -1e30f;
    float l = 0.0f;
    for (uint32_t t = 0; t < n_kv; ++t) {
        const float mv = mask ? mask[t] : 0.0f;
        if (!kv2_isfinite(mv) || mv <= -1e9f) {
            continue;
        }
        const float dot   = kv2_qjl_dot_qrot_k_scalar(q_rot, q_qjl, &k_cache[t * n_blocks], n_blocks);
        const float s     = kv2_fa_apply_score(dot, scale, logit_softcap, mv);
        const float m_new = (s > m) ? s : m;
        const float alpha = (l > 0.0f) ? kv2_expf_inline(m - m_new) : 0.0f;
        const float p     = kv2_expf_inline(s - m_new);
        if (l > 0.0f && alpha != 1.0f) {
            for (uint32_t i = 0; i < head_dim; ++i) {
                acc_rot[i] *= alpha;
            }
        }
        kv2_accum_pv_rot_scalar(p, &v_cache[t * n_blocks], n_blocks, acc_rot);
        l = l * alpha + p;
        m = m_new;
    }

    if (!(l > 0.0f) || !kv2_isfinite(l)) {
        memset(out, 0, head_dim * sizeof(float));
        return 1;
    }
    const float inv_l = 1.0f / l;
    for (uint32_t i = 0; i < head_dim; ++i) {
        acc_rot[i] *= inv_l;
    }
    for (uint32_t nb = 0; nb < n_blocks; ++nb) {
        kv2_fwht32_f32_scalar(&acc_rot[nb * 32u], &out[nb * 32u]);
    }
    return 1;
}

#define KV2_GQA_MAX_HEADS 4u

// Scalar reference for GQA (1..4 Q heads sharing 1 KV head) online-softmax rotated 2-bit FA decode.
static inline int kv2_gqa4_fa_decode_seq_f32_scalar(
        const float *            q_in,
        uint32_t                 n_q_heads,
        const kv2_fwht32_block * k_cache,
        const kv2_fwht32_block * v_cache,
        uint32_t                 n_blocks,
        uint32_t                 n_kv,
        float                    scale,
        float                    logit_softcap,
        const float *            mask,
        float *                  out) {
    if (!out || n_q_heads == 0 || n_q_heads > KV2_GQA_MAX_HEADS ||
        n_blocks == 0 || n_blocks > KV2_FA_MAX_BLOCKS) {
        return 0;
    }
    const uint32_t head_dim = n_blocks * QK_KV2_FWHT32;
    if (!q_in || !k_cache || !v_cache || n_kv == 0 || !kv2_isfinite(scale) ||
        !kv2_isfinite(logit_softcap) || logit_softcap < 0.0f) {
        memset(out, 0, (size_t) n_q_heads * head_dim * sizeof(float));
        return 0;
    }

    float q_rot[KV2_GQA_MAX_HEADS][KV2_FA_MAX_BLOCKS * QK_KV2_FWHT32];
    float acc_rot[KV2_GQA_MAX_HEADS][KV2_FA_MAX_BLOCKS * QK_KV2_FWHT32];
    float m[KV2_GQA_MAX_HEADS];
    float l[KV2_GQA_MAX_HEADS];

    for (uint32_t h = 0; h < n_q_heads; ++h) {
        const float * qh = q_in + (size_t) h * head_dim;
        for (uint32_t nb = 0; nb < n_blocks; ++nb) {
            float qc[32];
            for (uint32_t i = 0; i < 32u; ++i) {
                const float v = qh[nb * 32u + i];
                qc[i] = kv2_isfinite(v) ? v : 0.0f;
            }
            kv2_fwht32_f32_scalar(qc, &q_rot[h][nb * 32u]);
        }
        memset(acc_rot[h], 0, head_dim * sizeof(float));
        m[h] = -1e30f;
        l[h] = 0.0f;
    }

    for (uint32_t t = 0; t < n_kv; ++t) {
        const float mv = mask ? mask[t] : 0.0f;
        if (!kv2_isfinite(mv) || mv <= -1e9f) {
            continue;
        }
        const kv2_fwht32_block * kt = &k_cache[t * n_blocks];
        const kv2_fwht32_block * vt = &v_cache[t * n_blocks];

        // Dequantize shared K and V once for all Q heads in the GQA group
        float k_dec[KV2_FA_MAX_BLOCKS * QK_KV2_FWHT32];
        float v_dec[KV2_FA_MAX_BLOCKS * QK_KV2_FWHT32];
        for (uint32_t nb = 0; nb < n_blocks; ++nb) {
            kv2_dequantize_rot_block_f32_scalar(&kt[nb], &k_dec[nb * 32u]);
            kv2_dequantize_rot_block_f32_scalar(&vt[nb], &v_dec[nb * 32u]);
        }

        for (uint32_t h = 0; h < n_q_heads; ++h) {
            float dot = 0.0f;
            for (uint32_t i = 0; i < head_dim; ++i) {
                dot += q_rot[h][i] * k_dec[i];
            }
            const float s     = kv2_fa_apply_score(dot, scale, logit_softcap, mv);
            const float m_new = (s > m[h]) ? s : m[h];
            const float alpha = (l[h] > 0.0f) ? kv2_expf_inline(m[h] - m_new) : 0.0f;
            const float p     = kv2_expf_inline(s - m_new);
            if (l[h] > 0.0f && alpha != 1.0f) {
                for (uint32_t i = 0; i < head_dim; ++i) {
                    acc_rot[h][i] *= alpha;
                }
            }
            for (uint32_t i = 0; i < head_dim; ++i) {
                acc_rot[h][i] += p * v_dec[i];
            }
            l[h] = l[h] * alpha + p;
            m[h] = m_new;
        }
    }

    for (uint32_t h = 0; h < n_q_heads; ++h) {
        float * oh = out + (size_t) h * head_dim;
        if (!(l[h] > 0.0f) || !kv2_isfinite(l[h])) {
            memset(oh, 0, head_dim * sizeof(float));
            continue;
        }
        const float inv_l = 1.0f / l[h];
        for (uint32_t i = 0; i < head_dim; ++i) {
            acc_rot[h][i] *= inv_l;
        }
        for (uint32_t nb = 0; nb < n_blocks; ++nb) {
            kv2_fwht32_f32_scalar(&acc_rot[h][nb * 32u], &oh[nb * 32u]);
        }
    }
    return 1;
}

// Scalar reference for GQA (1..4 Q heads sharing 1 KV head) Fast-QJL-Key + 2-bit-Value FA decode.
static inline int kv2_qjl_gqa4_fa_decode_seq_f32_scalar(
        const float *            q_in,
        uint32_t                 n_q_heads,
        const kv2_qjl32_block *  k_cache,
        const kv2_fwht32_block * v_cache,
        uint32_t                 n_blocks,
        uint32_t                 n_kv,
        float                    scale,
        float                    logit_softcap,
        const float *            mask,
        float *                  out) {
    if (!out || n_q_heads == 0 || n_q_heads > KV2_GQA_MAX_HEADS ||
        n_blocks == 0 || n_blocks > KV2_FA_MAX_BLOCKS) {
        return 0;
    }
    const uint32_t head_dim = n_blocks * QK_KV2_FWHT32;
    if (!q_in || !k_cache || !v_cache || n_kv == 0 || !kv2_isfinite(scale) ||
        !kv2_isfinite(logit_softcap) || logit_softcap < 0.0f) {
        memset(out, 0, (size_t) n_q_heads * head_dim * sizeof(float));
        return 0;
    }

    float q_rot[KV2_GQA_MAX_HEADS][KV2_FA_MAX_BLOCKS * QK_KV2_FWHT32];
    float q_qjl[KV2_GQA_MAX_HEADS][KV2_FA_MAX_BLOCKS * QK_KV2_FWHT32];
    float acc_rot[KV2_GQA_MAX_HEADS][KV2_FA_MAX_BLOCKS * QK_KV2_FWHT32];
    float m[KV2_GQA_MAX_HEADS];
    float l[KV2_GQA_MAX_HEADS];

    for (uint32_t h = 0; h < n_q_heads; ++h) {
        const float * qh = q_in + (size_t) h * head_dim;
        for (uint32_t nb = 0; nb < n_blocks; ++nb) {
            float qc[32];
            for (uint32_t i = 0; i < 32u; ++i) {
                const float v = qh[nb * 32u + i];
                qc[i] = kv2_isfinite(v) ? v : 0.0f;
            }
            kv2_fwht32_f32_scalar(qc, &q_rot[h][nb * 32u]);
            kv2_qjl_project_rot_f32_scalar(&q_rot[h][nb * 32u], &q_qjl[h][nb * 32u]);
        }
        memset(acc_rot[h], 0, head_dim * sizeof(float));
        m[h] = -1e30f;
        l[h] = 0.0f;
    }

    for (uint32_t t = 0; t < n_kv; ++t) {
        const float mv = mask ? mask[t] : 0.0f;
        if (!kv2_isfinite(mv) || mv <= -1e9f) {
            continue;
        }
        const kv2_qjl32_block *  kt = &k_cache[t * n_blocks];
        const kv2_fwht32_block * vt = &v_cache[t * n_blocks];

        float k_dec[KV2_FA_MAX_BLOCKS * QK_KV2_FWHT32];
        float r_dec[KV2_FA_MAX_BLOCKS * QK_KV2_FWHT32];
        float v_dec[KV2_FA_MAX_BLOCKS * QK_KV2_FWHT32];
        for (uint32_t nb = 0; nb < n_blocks; ++nb) {
            kv2_dequantize_rot_block_f32_scalar(&kt[nb].base, &k_dec[nb * 32u]);
            const uint16_t rh   = kt[nb].r_norm_f16;
            const int      rbad = ((rh & 0x7FFFu) == 0u) || ((rh & 0x7C00u) == 0x7C00u);
            const float    rs   = rbad ? 0.0f : (kv2_fp16_bits_to_fp32(rh) * KV2_QJL_SCALE);
            const uint32_t bits = kt[nb].qjl_bits;
            for (uint32_t i = 0; i < 32u; ++i) {
                r_dec[nb * 32u + i] = ((bits >> i) & 1u) ? -rs : rs;
            }
            kv2_dequantize_rot_block_f32_scalar(&vt[nb], &v_dec[nb * 32u]);
        }

        for (uint32_t h = 0; h < n_q_heads; ++h) {
            float dot = 0.0f;
            for (uint32_t i = 0; i < head_dim; ++i) {
                dot += q_rot[h][i] * k_dec[i] + q_qjl[h][i] * r_dec[i];
            }
            const float s     = kv2_fa_apply_score(dot, scale, logit_softcap, mv);
            const float m_new = (s > m[h]) ? s : m[h];
            const float alpha = (l[h] > 0.0f) ? kv2_expf_inline(m[h] - m_new) : 0.0f;
            const float p     = kv2_expf_inline(s - m_new);
            if (l[h] > 0.0f && alpha != 1.0f) {
                for (uint32_t i = 0; i < head_dim; ++i) {
                    acc_rot[h][i] *= alpha;
                }
            }
            for (uint32_t i = 0; i < head_dim; ++i) {
                acc_rot[h][i] += p * v_dec[i];
            }
            l[h] = l[h] * alpha + p;
            m[h] = m_new;
        }
    }

    for (uint32_t h = 0; h < n_q_heads; ++h) {
        float * oh = out + (size_t) h * head_dim;
        if (!(l[h] > 0.0f) || !kv2_isfinite(l[h])) {
            memset(oh, 0, head_dim * sizeof(float));
            continue;
        }
        const float inv_l = 1.0f / l[h];
        for (uint32_t i = 0; i < head_dim; ++i) {
            acc_rot[h][i] *= inv_l;
        }
        for (uint32_t nb = 0; nb < n_blocks; ++nb) {
            kv2_fwht32_f32_scalar(&acc_rot[h][nb * 32u], &oh[nb * 32u]);
        }
    }
    return 1;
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
    if (!(x > 0.0f) || !kv2_isfinite(x)) {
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
    // Rematerialize 1/sqrt(32) locally so outer FA loops never spill it across the sequence loop
    uint32_t inv_bits = 0x3E3504F3u;
    __asm__ volatile("" : "+r"(inv_bits));
    return hvx_kv2_mul_f32(v, Q6_V_vsplat_R((int32_t) inv_bits));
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
    if (!(rms > 1e-12f) || !kv2_isfinite(rms)) {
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

static inline void hvx_kv2_accum_pv_rot_sf_const_f32(
        float                             weight,
        const kv2_fwht32_block * restrict v_blks,
        uint32_t                          n_blocks,
        HVX_Vector * restrict             acc_sf,
        HVX_Vector                        vsh,
        HVX_Vector                        v1,
        HVX_Vector                        vsign_mask) {
    if (weight == 0.0f) {
        return;
    }
    for (uint32_t nb = 0; nb < n_blocks; ++nb) {
        const HVX_Vector vr = hvx_kv2_dequant_rot_blk32_scaled_f32(&v_blks[nb], weight, vsh, v1, vsign_mask);
        acc_sf[nb] = hvx_kv2_add_f32(acc_sf[nb], vr);
    }
}

// End-to-end HVX 4-token tiled online-softmax FlashAttention decode in rotated 2-bit KV space.
// Keeps accumulators in IEEE Vsf (zero Vqf32 stack-spill risk) and hoists HVX constants across the full sequence.
static inline int hvx_kv2_fa_decode_seq_f32(
        const float * restrict            q_in,
        const kv2_fwht32_block * restrict k_cache,
        const kv2_fwht32_block * restrict v_cache,
        uint32_t                          n_blocks,
        uint32_t                          n_kv,
        float                             scale,
        float                             logit_softcap,
        const float * restrict            mask,
        float * restrict                  out) {
    if (!out || n_blocks == 0 || n_blocks > KV2_FA_MAX_BLOCKS) {
        return 0;
    }
    const uint32_t head_dim = n_blocks * QK_KV2_FWHT32;
    if (!q_in || !k_cache || !v_cache || n_kv == 0 || !kv2_isfinite(scale) ||
        !kv2_isfinite(logit_softcap) || logit_softcap < 0.0f) {
        memset(out, 0, head_dim * sizeof(float));
        return 0;
    }

    HVX_Vector q_rot[KV2_FA_MAX_BLOCKS];
    HVX_Vector acc_sf[KV2_FA_MAX_BLOCKS];
    const HVX_Vector v_exp_mask = Q6_V_vsplat_R((int32_t) 0x7F800000u);
    const HVX_Vector v_zero     = Q6_V_vzero();
    for (uint32_t nb = 0; nb < n_blocks; ++nb) {
        HVX_Vector vq;
        memcpy(&vq, q_in + nb * 32u, sizeof(HVX_Vector));
        // Sanitize NaN/Inf lanes in Q to 0.0f before forward FWHT32
        const HVX_VectorPred q_bad = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(vq, v_exp_mask), v_exp_mask);
        vq = Q6_V_vmux_QVV(q_bad, v_zero, vq);
        q_rot[nb]  = hvx_kv2_fwht32_f32(vq);
        acc_sf[nb] = v_zero;
    }

    const HVX_Vector vsh        = *(const HVX_Vector *) hvx_kv2_shift_tab;
    const HVX_Vector v1_mask    = Q6_V_vsplat_R(1);
    const HVX_Vector vsign_mask = Q6_V_vsplat_R((int32_t) 0x80000000u);

    float m = -1e30f;
    float l = 0.0f;
    uint32_t t = 0;

    for (; t + 4u <= n_kv; t += 4u) {
        float s[4];
        int   active = 0;
        float m_tile = -1e30f;

        for (uint32_t j = 0; j < 4u; ++j) {
            const float mv = mask ? mask[t + j] : 0.0f;
            if (!kv2_isfinite(mv) || mv <= -1e9f) {
                s[j] = -1e30f;
            } else {
                const float dot = hvx_kv2_dot_qrot_k2_const_f32(
                        q_rot, &k_cache[(t + j) * n_blocks], n_blocks, vsh, v1_mask, vsign_mask);
                s[j] = kv2_fa_apply_score(dot, scale, logit_softcap, mv);
                if (s[j] > m_tile) {
                    m_tile = s[j];
                }
                active |= (1 << j);
            }
        }
        if (active == 0) {
            continue;
        }

        const float m_new = (m_tile > m) ? m_tile : m;
        const float alpha = (l > 0.0f) ? kv2_expf_inline(m - m_new) : 0.0f;
        if (l > 0.0f && alpha != 1.0f) {
            const HVX_Vector valpha = hvx_kv2_splat_f32(alpha);
            for (uint32_t nb = 0; nb < n_blocks; ++nb) {
                acc_sf[nb] = hvx_kv2_mul_f32(acc_sf[nb], valpha);
            }
        }

        float tile_sum = 0.0f;
        for (uint32_t j = 0; j < 4u; ++j) {
            if (active & (1 << j)) {
                const float pj = kv2_expf_inline(s[j] - m_new);
                tile_sum += pj;
                hvx_kv2_accum_pv_rot_sf_const_f32(
                        pj, &v_cache[(t + j) * n_blocks], n_blocks, acc_sf, vsh, v1_mask, vsign_mask);
            }
        }
        l = l * alpha + tile_sum;
        m = m_new;
    }

    for (; t < n_kv; ++t) {
        const float mv = mask ? mask[t] : 0.0f;
        if (!kv2_isfinite(mv) || mv <= -1e9f) {
            continue;
        }
        const float dot   = hvx_kv2_dot_qrot_k2_const_f32(
                q_rot, &k_cache[t * n_blocks], n_blocks, vsh, v1_mask, vsign_mask);
        const float s     = kv2_fa_apply_score(dot, scale, logit_softcap, mv);
        const float m_new = (s > m) ? s : m;
        const float alpha = (l > 0.0f) ? kv2_expf_inline(m - m_new) : 0.0f;
        const float pj    = kv2_expf_inline(s - m_new);
        if (l > 0.0f && alpha != 1.0f) {
            const HVX_Vector valpha = hvx_kv2_splat_f32(alpha);
            for (uint32_t nb = 0; nb < n_blocks; ++nb) {
                acc_sf[nb] = hvx_kv2_mul_f32(acc_sf[nb], valpha);
            }
        }
        hvx_kv2_accum_pv_rot_sf_const_f32(
                pj, &v_cache[t * n_blocks], n_blocks, acc_sf, vsh, v1_mask, vsign_mask);
        l = l * alpha + pj;
        m = m_new;
    }

    if (!(l > 0.0f) || !kv2_isfinite(l)) {
        memset(out, 0, head_dim * sizeof(float));
        return 1;
    }
    const HVX_Vector v_inv_l = hvx_kv2_splat_f32(1.0f / l);
    for (uint32_t nb = 0; nb < n_blocks; ++nb) {
        const HVX_Vector vo = hvx_kv2_fwht32_f32(hvx_kv2_mul_f32(acc_sf[nb], v_inv_l));
        memcpy(out + nb * 32u, &vo, sizeof(HVX_Vector));
    }
    return 1;
}

static const uint32_t hvx_kv2_bitmask_tab[32] __attribute__((aligned(128))) = {
    1u <<  0, 1u <<  1, 1u <<  2, 1u <<  3, 1u <<  4, 1u <<  5, 1u <<  6, 1u <<  7,
    1u <<  8, 1u <<  9, 1u << 10, 1u << 11, 1u << 12, 1u << 13, 1u << 14, 1u << 15,
    1u << 16, 1u << 17, 1u << 18, 1u << 19, 1u << 20, 1u << 21, 1u << 22, 1u << 23,
    1u << 24, 1u << 25, 1u << 26, 1u << 27, 1u << 28, 1u << 29, 1u << 30, 1u << 31,
};

KV2_ALWAYS_INLINE HVX_Vector hvx_kv2_qjl_rademacher_sign_vec(HVX_Vector vbit_mask, HVX_Vector vsign_mask) {
    const HVX_Vector     vm   = Q6_V_vsplat_R((int32_t) KV2_QJL_RADEMACHER);
    const HVX_VectorPred qneg = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(vm, vbit_mask), vbit_mask);
    return Q6_V_vand_QV(qneg, vsign_mask);
}

KV2_ALWAYS_INLINE HVX_Vector hvx_kv2_qjl_project_rot_f32(HVX_Vector vx_rot, HVX_Vector vrad_sign) {
    return hvx_kv2_fwht32_f32(Q6_V_vxor_VV(vx_rot, vrad_sign));
}

// Full-HVX 2-bit Lloyd-Max + 1-bit Fast-QJL residual block quantizer (0 spills, NaN/Inf safe).
static inline void hvx_kv2_qjl_quantize_blk32_f32(HVX_Vector vx, kv2_qjl32_block * out) {
    const HVX_Vector     vzero      = Q6_V_vzero();
    const HVX_Vector     vexp_mask  = Q6_V_vsplat_R((int32_t) 0x7F800000u);
    const HVX_VectorPred q_bad      = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(vx, vexp_mask), vexp_mask);
    vx = Q6_V_vmux_QVV(q_bad, vzero, vx);

    const HVX_Vector vr = hvx_kv2_fwht32_f32(vx);

    HVX_Vector vss = hvx_kv2_mul_f32(vr, vr);
    vss = hvx_kv2_add_f32(vss, Q6_V_vror_VR(vss, 64));
    vss = hvx_kv2_add_f32(vss, Q6_V_vror_VR(vss, 32));
    vss = hvx_kv2_add_f32(vss, Q6_V_vror_VR(vss, 16));
    vss = hvx_kv2_add_f32(vss, Q6_V_vror_VR(vss, 8));
    vss = hvx_kv2_add_f32(vss, Q6_V_vror_VR(vss, 4));
    union { int32_t i; float f; } uss = { .i = Q6_R_vextract_VR(vss, 0) };

    const float rms = kv2_sqrtf_inline(uss.f * (1.0f / 32.0f));
    if (!(rms > 1e-12f) || !kv2_isfinite(rms)) {
        hvx_kv2_zero_block(&out->base);
        out->r_norm_f16 = 0u;
        out->qjl_bits   = 0u;
        return;
    }
    out->base.d_f16 = kv2_fp32_to_fp16_bits(rms);
    const float d = kv2_fp16_bits_to_fp32(out->base.d_f16);
    if (!(d > 1e-12f)) {
        hvx_kv2_zero_block(&out->base);
        out->r_norm_f16 = 0u;
        out->qjl_bits   = 0u;
        return;
    }

    const float thresh = d * KV2_LLOYD_THRESH;
    uint32_t thresh_bits = 0;
    memcpy(&thresh_bits, &thresh, sizeof(thresh_bits));

    const HVX_Vector     vsign_mask = Q6_V_vsplat_R((int32_t) 0x80000000u);
    const HVX_Vector     vabs       = Q6_V_vand_VV(vr, Q6_V_vsplat_R(0x7FFFFFFF));
    const HVX_Vector     vth        = Q6_V_vsplat_R((int32_t) thresh_bits);
    const HVX_VectorPred q_lo       = Q6_Q_vcmp_gt_VwVw(vth, vabs);
    const HVX_VectorPred q_nz       = Q6_Q_vcmp_gt_VwVw(vabs, vzero);
    const HVX_VectorPred q_neg      = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(vzero, vr), q_nz);

    // Compute residual vres before packing codes so vr/q_lo/q_neg die early (0 HVX register spills)
    const HVX_Vector vc_lo  = hvx_kv2_splat_f32(d * KV2_LLOYD_C_LO);
    const HVX_Vector vc_hi  = hvx_kv2_splat_f32(d * KV2_LLOYD_C_HI);
    const HVX_Vector vk_hat = Q6_V_vor_VV(Q6_V_vmux_QVV(q_lo, vc_lo, vc_hi), Q6_V_vand_QV(q_neg, vsign_mask));
    const HVX_Vector vres   = hvx_kv2_sub_f32(vr, vk_hat);

    const HVX_Vector vmag_code = Q6_V_vmux_QVV(q_lo, vzero, Q6_V_vsplat_R(1));
    const HVX_Vector vcodes    = Q6_V_vor_VV(vmag_code, Q6_V_vand_QV(q_neg, Q6_V_vsplat_R(2)));

    const HVX_Vector vsh = *(const HVX_Vector *) hvx_kv2_shift_tab;
    HVX_Vector vpack = Q6_Vw_vasl_VwVw(vcodes, vsh);
    vpack = Q6_V_vor_VV(vpack, Q6_V_vror_VR(vpack, 32));
    vpack = Q6_V_vor_VV(vpack, Q6_V_vror_VR(vpack, 16));
    vpack = Q6_V_vor_VV(vpack, Q6_V_vror_VR(vpack, 8));
    vpack = Q6_V_vor_VV(vpack, Q6_V_vror_VR(vpack, 4));
    const uint32_t w0 = (uint32_t) Q6_R_vextract_VR(vpack, 0);
    const uint32_t w1 = (uint32_t) Q6_R_vextract_VR(vpack, 64);
    memcpy(out->base.qs + 0, &w0, 4);
    memcpy(out->base.qs + 4, &w1, 4);

    HVX_Vector vrss = hvx_kv2_mul_f32(vres, vres);
    vrss = hvx_kv2_add_f32(vrss, Q6_V_vror_VR(vrss, 64));
    vrss = hvx_kv2_add_f32(vrss, Q6_V_vror_VR(vrss, 32));
    vrss = hvx_kv2_add_f32(vrss, Q6_V_vror_VR(vrss, 16));
    vrss = hvx_kv2_add_f32(vrss, Q6_V_vror_VR(vrss, 8));
    vrss = hvx_kv2_add_f32(vrss, Q6_V_vror_VR(vrss, 4));
    union { int32_t i; float f; } urss = { .i = Q6_R_vextract_VR(vrss, 0) };

    const float r_norm = kv2_sqrtf_inline(urss.f);
    if (!(r_norm > 1e-12f) || !kv2_isfinite(r_norm)) {
        out->r_norm_f16 = 0u;
        out->qjl_bits   = 0u;
        return;
    }
    out->r_norm_f16 = kv2_fp32_to_fp16_bits(r_norm);

    const HVX_Vector     vbit_mask = *(const HVX_Vector *) hvx_kv2_bitmask_tab;
    const HVX_Vector     vrad_sign = hvx_kv2_qjl_rademacher_sign_vec(vbit_mask, vsign_mask);
    const HVX_Vector     vr_proj   = hvx_kv2_qjl_project_rot_f32(vres, vrad_sign);
    const HVX_Vector     vr_abs    = Q6_V_vand_VV(vr_proj, Q6_V_vsplat_R(0x7FFFFFFF));
    const HVX_VectorPred qr_neg    = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(vzero, vr_proj), Q6_Q_vcmp_gt_VwVw(vr_abs, vzero));

    HVX_Vector vqbits = Q6_V_vand_QV(qr_neg, vbit_mask);
    vqbits = Q6_V_vor_VV(vqbits, Q6_V_vror_VR(vqbits, 64));
    vqbits = Q6_V_vor_VV(vqbits, Q6_V_vror_VR(vqbits, 32));
    vqbits = Q6_V_vor_VV(vqbits, Q6_V_vror_VR(vqbits, 16));
    vqbits = Q6_V_vor_VV(vqbits, Q6_V_vror_VR(vqbits, 8));
    vqbits = Q6_V_vor_VV(vqbits, Q6_V_vror_VR(vqbits, 4));
    out->qjl_bits = (uint32_t) Q6_R_vextract_VR(vqbits, 0);
}

// Unbiased HVX Q.K dot product combining 2-bit Lloyd-Max base + 1-bit Fast-QJL residual in Vqf32 (0 spills).
static inline float hvx_kv2_qjl_dot_qrot_k_const_f32(
        const HVX_Vector * restrict      q_rot,
        const HVX_Vector * restrict      q_qjl,
        const kv2_qjl32_block * restrict k_blks,
        uint32_t                         n_blocks,
        HVX_Vector                       vsh,
        HVX_Vector                       v1,
        HVX_Vector                       vsign_mask,
        HVX_Vector                       vbit_mask) {
    HVX_Vector acc_base = Q6_V_vzero();
    HVX_Vector acc_qjl  = Q6_V_vzero();
    for (uint32_t nb = 0; nb < n_blocks; ++nb) {
        const HVX_Vector kb = hvx_kv2_dequant_rot_blk32_const_f32(&k_blks[nb].base, vsh, v1, vsign_mask);
        acc_base = Q6_Vqf32_vadd_Vqf32Vqf32(acc_base, Q6_Vqf32_vmpy_VsfVsf(q_rot[nb], kb));

        const uint16_t rh   = k_blks[nb].r_norm_f16;
        const int      rbad = ((rh & 0x7FFFu) == 0u) || ((rh & 0x7C00u) == 0x7C00u);
        const float    rs   = rbad ? 0.0f : (kv2_fp16_bits_to_fp32(rh) * KV2_QJL_SCALE);
        const HVX_Vector     vb    = Q6_V_vsplat_R((int32_t) k_blks[nb].qjl_bits);
        const HVX_VectorPred qneg  = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(vb, vbit_mask), vbit_mask);
        const HVX_Vector     vrs   = Q6_V_vor_VV(hvx_kv2_splat_f32(rs), Q6_V_vand_QV(qneg, vsign_mask));
        acc_qjl = Q6_Vqf32_vadd_Vqf32Vqf32(acc_qjl, Q6_Vqf32_vmpy_VsfVsf(q_qjl[nb], vrs));
    }
    return hvx_kv2_hsum_vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(acc_base, acc_qjl));
}

// End-to-end HVX 4-token tiled unbiased Fast-QJL-Key + 2-bit-Value online-softmax FlashAttention decode.
// Zero extra FWHTs inside the sequence loop, Vsf output accumulators (0 Vqf32 spill risk), NaN/mask safe.
static inline int hvx_kv2_qjl_fa_decode_seq_f32(
        const float * restrict            q_in,
        const kv2_qjl32_block * restrict  k_cache,
        const kv2_fwht32_block * restrict v_cache,
        uint32_t                          n_blocks,
        uint32_t                          n_kv,
        float                             scale,
        float                             logit_softcap,
        const float * restrict            mask,
        float * restrict                  out) {
    if (!out || n_blocks == 0 || n_blocks > KV2_FA_MAX_BLOCKS) {
        return 0;
    }
    const uint32_t head_dim = n_blocks * QK_KV2_FWHT32;
    if (!q_in || !k_cache || !v_cache || n_kv == 0 || !kv2_isfinite(scale) ||
        !kv2_isfinite(logit_softcap) || logit_softcap < 0.0f) {
        memset(out, 0, head_dim * sizeof(float));
        return 0;
    }

    HVX_Vector q_rot[KV2_FA_MAX_BLOCKS];
    HVX_Vector q_qjl[KV2_FA_MAX_BLOCKS];
    HVX_Vector acc_sf[KV2_FA_MAX_BLOCKS];

    const HVX_Vector v_exp_mask = Q6_V_vsplat_R((int32_t) 0x7F800000u);
    const HVX_Vector v_zero     = Q6_V_vzero();
    const HVX_Vector vsh        = *(const HVX_Vector *) hvx_kv2_shift_tab;
    const HVX_Vector v1_mask    = Q6_V_vsplat_R(1);
    const HVX_Vector vsign_mask = Q6_V_vsplat_R((int32_t) 0x80000000u);
    const HVX_Vector vbit_mask  = *(const HVX_Vector *) hvx_kv2_bitmask_tab;
    const HVX_Vector vrad_sign  = hvx_kv2_qjl_rademacher_sign_vec(vbit_mask, vsign_mask);

    for (uint32_t nb = 0; nb < n_blocks; ++nb) {
        HVX_Vector vq;
        memcpy(&vq, q_in + nb * 32u, sizeof(HVX_Vector));
        const HVX_VectorPred q_bad = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(vq, v_exp_mask), v_exp_mask);
        vq         = Q6_V_vmux_QVV(q_bad, v_zero, vq);
        q_rot[nb]  = hvx_kv2_fwht32_f32(vq);
        q_qjl[nb]  = hvx_kv2_qjl_project_rot_f32(q_rot[nb], vrad_sign);
        acc_sf[nb] = v_zero;
    }

    float    m = -1e30f;
    float    l = 0.0f;
    uint32_t t = 0;

    for (; t + 4u <= n_kv; t += 4u) {
        float s[4];
        int   active = 0;
        float m_tile = -1e30f;

        for (uint32_t j = 0; j < 4u; ++j) {
            const float mv = mask ? mask[t + j] : 0.0f;
            if (!kv2_isfinite(mv) || mv <= -1e9f) {
                s[j] = -1e30f;
            } else {
                const float dot = hvx_kv2_qjl_dot_qrot_k_const_f32(
                        q_rot, q_qjl, &k_cache[(t + j) * n_blocks], n_blocks, vsh, v1_mask, vsign_mask, vbit_mask);
                s[j] = kv2_fa_apply_score(dot, scale, logit_softcap, mv);
                if (s[j] > m_tile) {
                    m_tile = s[j];
                }
                active |= (1 << j);
            }
        }
        if (active == 0) {
            continue;
        }

        const float m_new = (m_tile > m) ? m_tile : m;
        const float alpha = (l > 0.0f) ? kv2_expf_inline(m - m_new) : 0.0f;
        if (l > 0.0f && alpha != 1.0f) {
            const HVX_Vector valpha = hvx_kv2_splat_f32(alpha);
            for (uint32_t nb = 0; nb < n_blocks; ++nb) {
                acc_sf[nb] = hvx_kv2_mul_f32(acc_sf[nb], valpha);
            }
        }

        float tile_sum = 0.0f;
        for (uint32_t j = 0; j < 4u; ++j) {
            if (active & (1 << j)) {
                const float pj = kv2_expf_inline(s[j] - m_new);
                tile_sum += pj;
                hvx_kv2_accum_pv_rot_sf_const_f32(
                        pj, &v_cache[(t + j) * n_blocks], n_blocks, acc_sf, vsh, v1_mask, vsign_mask);
            }
        }
        l = l * alpha + tile_sum;
        m = m_new;
    }

    for (; t < n_kv; ++t) {
        const float mv = mask ? mask[t] : 0.0f;
        if (!kv2_isfinite(mv) || mv <= -1e9f) {
            continue;
        }
        const float dot = hvx_kv2_qjl_dot_qrot_k_const_f32(
                q_rot, q_qjl, &k_cache[t * n_blocks], n_blocks, vsh, v1_mask, vsign_mask, vbit_mask);
        const float s     = kv2_fa_apply_score(dot, scale, logit_softcap, mv);
        const float m_new = (s > m) ? s : m;
        const float alpha = (l > 0.0f) ? kv2_expf_inline(m - m_new) : 0.0f;
        const float pj    = kv2_expf_inline(s - m_new);
        if (l > 0.0f && alpha != 1.0f) {
            const HVX_Vector valpha = hvx_kv2_splat_f32(alpha);
            for (uint32_t nb = 0; nb < n_blocks; ++nb) {
                acc_sf[nb] = hvx_kv2_mul_f32(acc_sf[nb], valpha);
            }
        }
        hvx_kv2_accum_pv_rot_sf_const_f32(
                pj, &v_cache[t * n_blocks], n_blocks, acc_sf, vsh, v1_mask, vsign_mask);
        l = l * alpha + pj;
        m = m_new;
    }

    if (!(l > 0.0f) || !kv2_isfinite(l)) {
        memset(out, 0, head_dim * sizeof(float));
        return 1;
    }
    const HVX_Vector v_inv_l = hvx_kv2_splat_f32(1.0f / l);
    for (uint32_t nb = 0; nb < n_blocks; ++nb) {
        const HVX_Vector vo = hvx_kv2_fwht32_f32(hvx_kv2_mul_f32(acc_sf[nb], v_inv_l));
        memcpy(out + nb * 32u, &vo, sizeof(HVX_Vector));
    }
    return 1;
}

// Shared-KV GQA (1..4 Q heads) rotated 2-bit Q.K dot product: dequantizes each K block once (0 spills).
static inline void hvx_kv2_gqa4_dot_k2_const_f32(
        const HVX_Vector * restrict       q_rot,
        uint32_t                          q_stride,
        uint32_t                          n_q_heads,
        const kv2_fwht32_block * restrict k_blks,
        uint32_t                          n_blocks,
        HVX_Vector                        vsh,
        HVX_Vector                        v1,
        HVX_Vector                        vsign_mask,
        float * restrict                  dots_out) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();

    if (n_q_heads == 4u) {
        const HVX_Vector * restrict q0 = q_rot;
        const HVX_Vector * restrict q1 = q_rot + q_stride;
        const HVX_Vector * restrict q2 = q_rot + 2u * q_stride;
        const HVX_Vector * restrict q3 = q_rot + 3u * q_stride;
        for (uint32_t nb = 0; nb < n_blocks; ++nb) {
            const HVX_Vector kb = hvx_kv2_dequant_rot_blk32_const_f32(&k_blks[nb], vsh, v1, vsign_mask);
            acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(q0[nb], kb));
            acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(q1[nb], kb));
            acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vmpy_VsfVsf(q2[nb], kb));
            acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_Vqf32_vmpy_VsfVsf(q3[nb], kb));
        }
        dots_out[0] = hvx_kv2_hsum_vqf32(acc0);
        dots_out[1] = hvx_kv2_hsum_vqf32(acc1);
        dots_out[2] = hvx_kv2_hsum_vqf32(acc2);
        dots_out[3] = hvx_kv2_hsum_vqf32(acc3);
        return;
    }

    for (uint32_t nb = 0; nb < n_blocks; ++nb) {
        const HVX_Vector kb = hvx_kv2_dequant_rot_blk32_const_f32(&k_blks[nb], vsh, v1, vsign_mask);
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(q_rot[nb], kb));
        if (n_q_heads > 1u) acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(q_rot[q_stride + nb], kb));
        if (n_q_heads > 2u) acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vmpy_VsfVsf(q_rot[2u * q_stride + nb], kb));
    }
    dots_out[0] = hvx_kv2_hsum_vqf32(acc0);
    if (n_q_heads > 1u) dots_out[1] = hvx_kv2_hsum_vqf32(acc1);
    if (n_q_heads > 2u) dots_out[2] = hvx_kv2_hsum_vqf32(acc2);
}

// Shared-KV GQA (1..4 Q heads) rotated 2-bit P.V accumulation: dequantizes each V block once (0 spills).
static inline void hvx_kv2_gqa4_accum_pv_sf_const_f32(
        const float * restrict            weights,
        uint32_t                          n_q_heads,
        const kv2_fwht32_block * restrict v_blks,
        uint32_t                          n_blocks,
        HVX_Vector * restrict             acc_sf,
        uint32_t                          acc_stride,
        HVX_Vector                        vsh,
        HVX_Vector                        v1,
        HVX_Vector                        vsign_mask) {
    if (n_q_heads == 4u) {
        const HVX_Vector vp0 = hvx_kv2_splat_f32(weights[0]);
        const HVX_Vector vp1 = hvx_kv2_splat_f32(weights[1]);
        const HVX_Vector vp2 = hvx_kv2_splat_f32(weights[2]);
        const HVX_Vector vp3 = hvx_kv2_splat_f32(weights[3]);
        HVX_Vector * restrict a0 = acc_sf;
        HVX_Vector * restrict a1 = acc_sf + acc_stride;
        HVX_Vector * restrict a2 = acc_sf + 2u * acc_stride;
        HVX_Vector * restrict a3 = acc_sf + 3u * acc_stride;
        for (uint32_t nb = 0; nb < n_blocks; ++nb) {
            const HVX_Vector vb = hvx_kv2_dequant_rot_blk32_const_f32(&v_blks[nb], vsh, v1, vsign_mask);
            a0[nb] = hvx_kv2_add_f32(a0[nb], hvx_kv2_mul_f32(vp0, vb));
            a1[nb] = hvx_kv2_add_f32(a1[nb], hvx_kv2_mul_f32(vp1, vb));
            a2[nb] = hvx_kv2_add_f32(a2[nb], hvx_kv2_mul_f32(vp2, vb));
            a3[nb] = hvx_kv2_add_f32(a3[nb], hvx_kv2_mul_f32(vp3, vb));
        }
        return;
    }

    const HVX_Vector vp0 = hvx_kv2_splat_f32(weights[0]);
    const HVX_Vector vp1 = (n_q_heads > 1u) ? hvx_kv2_splat_f32(weights[1]) : Q6_V_vzero();
    const HVX_Vector vp2 = (n_q_heads > 2u) ? hvx_kv2_splat_f32(weights[2]) : Q6_V_vzero();
    for (uint32_t nb = 0; nb < n_blocks; ++nb) {
        const HVX_Vector vb = hvx_kv2_dequant_rot_blk32_const_f32(&v_blks[nb], vsh, v1, vsign_mask);
        acc_sf[nb] = hvx_kv2_add_f32(acc_sf[nb], hvx_kv2_mul_f32(vp0, vb));
        if (n_q_heads > 1u) {
            acc_sf[acc_stride + nb] = hvx_kv2_add_f32(acc_sf[acc_stride + nb], hvx_kv2_mul_f32(vp1, vb));
        }
        if (n_q_heads > 2u) {
            acc_sf[2u * acc_stride + nb] = hvx_kv2_add_f32(acc_sf[2u * acc_stride + nb], hvx_kv2_mul_f32(vp2, vb));
        }
    }
}

// Shared-KV GQA (1..4 Q heads) Fast-QJL-Key dot product: unpacks 2-bit base + 1-bit residual once (0 spills).
static inline void hvx_kv2_qjl_gqa4_dot_k_const_f32(
        const HVX_Vector * restrict      q_rot,
        const HVX_Vector * restrict      q_qjl,
        uint32_t                         q_stride,
        uint32_t                         n_q_heads,
        const kv2_qjl32_block * restrict k_blks,
        uint32_t                         n_blocks,
        HVX_Vector                       vsh,
        HVX_Vector                       v1,
        HVX_Vector                       vsign_mask,
        HVX_Vector                       vbit_mask,
        float * restrict                 dots_out) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();

    if (n_q_heads == 4u) {
        const HVX_Vector * restrict qr0 = q_rot;
        const HVX_Vector * restrict qr1 = q_rot + q_stride;
        const HVX_Vector * restrict qr2 = q_rot + 2u * q_stride;
        const HVX_Vector * restrict qr3 = q_rot + 3u * q_stride;
        const HVX_Vector * restrict qq0 = q_qjl;
        const HVX_Vector * restrict qq1 = q_qjl + q_stride;
        const HVX_Vector * restrict qq2 = q_qjl + 2u * q_stride;
        const HVX_Vector * restrict qq3 = q_qjl + 3u * q_stride;
        for (uint32_t nb = 0; nb < n_blocks; ++nb) {
            const HVX_Vector kb = hvx_kv2_dequant_rot_blk32_const_f32(&k_blks[nb].base, vsh, v1, vsign_mask);
            acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(qr0[nb], kb));
            acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(qr1[nb], kb));
            acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vmpy_VsfVsf(qr2[nb], kb));
            acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_Vqf32_vmpy_VsfVsf(qr3[nb], kb));

            const uint16_t rh   = k_blks[nb].r_norm_f16;
            const int      rbad = ((rh & 0x7FFFu) == 0u) || ((rh & 0x7C00u) == 0x7C00u);
            const float    rs   = rbad ? 0.0f : (kv2_fp16_bits_to_fp32(rh) * KV2_QJL_SCALE);
            const HVX_Vector     vb   = Q6_V_vsplat_R((int32_t) k_blks[nb].qjl_bits);
            const HVX_VectorPred qneg = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(vb, vbit_mask), vbit_mask);
            const HVX_Vector     vrs  = Q6_V_vor_VV(hvx_kv2_splat_f32(rs), Q6_V_vand_QV(qneg, vsign_mask));
            acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(qq0[nb], vrs));
            acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(qq1[nb], vrs));
            acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vmpy_VsfVsf(qq2[nb], vrs));
            acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_Vqf32_vmpy_VsfVsf(qq3[nb], vrs));
        }
        dots_out[0] = hvx_kv2_hsum_vqf32(acc0);
        dots_out[1] = hvx_kv2_hsum_vqf32(acc1);
        dots_out[2] = hvx_kv2_hsum_vqf32(acc2);
        dots_out[3] = hvx_kv2_hsum_vqf32(acc3);
        return;
    }

    for (uint32_t nb = 0; nb < n_blocks; ++nb) {
        const HVX_Vector kb = hvx_kv2_dequant_rot_blk32_const_f32(&k_blks[nb].base, vsh, v1, vsign_mask);
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(q_rot[nb], kb));
        if (n_q_heads > 1u) acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(q_rot[q_stride + nb], kb));
        if (n_q_heads > 2u) acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vmpy_VsfVsf(q_rot[2u * q_stride + nb], kb));

        const uint16_t rh   = k_blks[nb].r_norm_f16;
        const int      rbad = ((rh & 0x7FFFu) == 0u) || ((rh & 0x7C00u) == 0x7C00u);
        const float    rs   = rbad ? 0.0f : (kv2_fp16_bits_to_fp32(rh) * KV2_QJL_SCALE);
        const HVX_Vector     vb   = Q6_V_vsplat_R((int32_t) k_blks[nb].qjl_bits);
        const HVX_VectorPred qneg = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(vb, vbit_mask), vbit_mask);
        const HVX_Vector     vrs  = Q6_V_vor_VV(hvx_kv2_splat_f32(rs), Q6_V_vand_QV(qneg, vsign_mask));
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(q_qjl[nb], vrs));
        if (n_q_heads > 1u) acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(q_qjl[q_stride + nb], vrs));
        if (n_q_heads > 2u) acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vmpy_VsfVsf(q_qjl[2u * q_stride + nb], vrs));
    }
    dots_out[0] = hvx_kv2_hsum_vqf32(acc0);
    if (n_q_heads > 1u) dots_out[1] = hvx_kv2_hsum_vqf32(acc1);
    if (n_q_heads > 2u) dots_out[2] = hvx_kv2_hsum_vqf32(acc2);
}

// End-to-end VTCM-backed HVX GQA (1..4 Q heads) 2-bit KV FlashAttention decode (0 HVX stack spills).
// vtcm_scratch must provide at least 2 * n_q_heads * n_blocks HVX_Vectors (128-byte aligned).
static inline int hvx_kv2_gqa4_fa_decode_seq_vtcm_f32(
        const float * restrict            q_in,
        uint32_t                          n_q_heads,
        const kv2_fwht32_block * restrict k_cache,
        const kv2_fwht32_block * restrict v_cache,
        uint32_t                          n_blocks,
        uint32_t                          n_kv,
        float                             scale,
        float                             logit_softcap,
        const float * restrict            mask,
        HVX_Vector * restrict             vtcm_scratch,
        float * restrict                  out) {
    if (!out || !vtcm_scratch || n_q_heads == 0 || n_q_heads > KV2_GQA_MAX_HEADS ||
        n_blocks == 0 || n_blocks > KV2_FA_MAX_BLOCKS) {
        return 0;
    }
    const uint32_t head_dim = n_blocks * QK_KV2_FWHT32;
    if (!q_in || !k_cache || !v_cache || n_kv == 0 || !kv2_isfinite(scale) ||
        !kv2_isfinite(logit_softcap) || logit_softcap < 0.0f) {
        memset(out, 0, (size_t) n_q_heads * head_dim * sizeof(float));
        return 0;
    }

    HVX_Vector * restrict q_rot  = vtcm_scratch;
    HVX_Vector * restrict acc_sf = vtcm_scratch + n_q_heads * n_blocks;
    float m[KV2_GQA_MAX_HEADS];
    float l[KV2_GQA_MAX_HEADS];

#pragma clang loop unroll(disable)
    for (uint32_t h = 0; h < n_q_heads; ++h) {
        const float * qh = q_in + (size_t) h * head_dim;
        const HVX_Vector v_exp_mask = Q6_V_vsplat_R((int32_t) 0x7F800000u);
        const HVX_Vector v_zero     = Q6_V_vzero();
        for (uint32_t nb = 0; nb < n_blocks; ++nb) {
            HVX_Vector vq;
            memcpy(&vq, qh + nb * 32u, sizeof(HVX_Vector));
            const HVX_VectorPred q_bad = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(vq, v_exp_mask), v_exp_mask);
            vq = Q6_V_vmux_QVV(q_bad, v_zero, vq);
            q_rot[h * n_blocks + nb]  = hvx_kv2_fwht32_f32(vq);
            acc_sf[h * n_blocks + nb] = v_zero;
        }
        m[h] = -1e30f;
        l[h] = 0.0f;
    }

    const HVX_Vector vsh        = *(const HVX_Vector *) hvx_kv2_shift_tab;
    const HVX_Vector v1_mask    = Q6_V_vsplat_R(1);
    const HVX_Vector vsign_mask = Q6_V_vsplat_R((int32_t) 0x80000000u);

    uint32_t t = 0;
    for (; t + 4u <= n_kv; t += 4u) {
        float s[KV2_GQA_MAX_HEADS][4];
        float m_tile[KV2_GQA_MAX_HEADS];
        int   active = 0;
        for (uint32_t h = 0; h < n_q_heads; ++h) {
            m_tile[h] = -1e30f;
        }

        for (uint32_t j = 0; j < 4u; ++j) {
            const float mv = mask ? mask[t + j] : 0.0f;
            if (!kv2_isfinite(mv) || mv <= -1e9f) {
                for (uint32_t h = 0; h < n_q_heads; ++h) {
                    s[h][j] = -1e30f;
                }
            } else {
                float dots[KV2_GQA_MAX_HEADS];
                hvx_kv2_gqa4_dot_k2_const_f32(
                        q_rot, n_blocks, n_q_heads, &k_cache[(t + j) * n_blocks], n_blocks,
                        vsh, v1_mask, vsign_mask, dots);
                for (uint32_t h = 0; h < n_q_heads; ++h) {
                    s[h][j] = kv2_fa_apply_score(dots[h], scale, logit_softcap, mv);
                    if (s[h][j] > m_tile[h]) {
                        m_tile[h] = s[h][j];
                    }
                }
                active |= (1 << j);
            }
        }
        if (active == 0) {
            continue;
        }

        float m_new[KV2_GQA_MAX_HEADS];
        float alpha[KV2_GQA_MAX_HEADS];
        float tile_sum[KV2_GQA_MAX_HEADS];
        for (uint32_t h = 0; h < n_q_heads; ++h) {
            m_new[h]    = (m_tile[h] > m[h]) ? m_tile[h] : m[h];
            alpha[h]    = (l[h] > 0.0f) ? kv2_expf_inline(m[h] - m_new[h]) : 0.0f;
            tile_sum[h] = 0.0f;
            if (l[h] > 0.0f && alpha[h] != 1.0f) {
                const HVX_Vector valpha = hvx_kv2_splat_f32(alpha[h]);
                HVX_Vector * restrict ah = acc_sf + h * n_blocks;
                for (uint32_t nb = 0; nb < n_blocks; ++nb) {
                    ah[nb] = hvx_kv2_mul_f32(ah[nb], valpha);
                }
            }
        }

        for (uint32_t j = 0; j < 4u; ++j) {
            if (active & (1 << j)) {
                float p[KV2_GQA_MAX_HEADS];
                for (uint32_t h = 0; h < n_q_heads; ++h) {
                    p[h] = kv2_expf_inline(s[h][j] - m_new[h]);
                    tile_sum[h] += p[h];
                }
                hvx_kv2_gqa4_accum_pv_sf_const_f32(
                        p, n_q_heads, &v_cache[(t + j) * n_blocks], n_blocks,
                        acc_sf, n_blocks, vsh, v1_mask, vsign_mask);
            }
        }
        for (uint32_t h = 0; h < n_q_heads; ++h) {
            l[h] = l[h] * alpha[h] + tile_sum[h];
            m[h] = m_new[h];
        }
    }

    for (; t < n_kv; ++t) {
        const float mv = mask ? mask[t] : 0.0f;
        if (!kv2_isfinite(mv) || mv <= -1e9f) {
            continue;
        }
        float dots[KV2_GQA_MAX_HEADS];
        float p[KV2_GQA_MAX_HEADS];
        hvx_kv2_gqa4_dot_k2_const_f32(
                q_rot, n_blocks, n_q_heads, &k_cache[t * n_blocks], n_blocks,
                vsh, v1_mask, vsign_mask, dots);
        for (uint32_t h = 0; h < n_q_heads; ++h) {
            const float sh    = kv2_fa_apply_score(dots[h], scale, logit_softcap, mv);
            const float m_new = (sh > m[h]) ? sh : m[h];
            const float alpha = (l[h] > 0.0f) ? kv2_expf_inline(m[h] - m_new) : 0.0f;
            p[h]              = kv2_expf_inline(sh - m_new);
            if (l[h] > 0.0f && alpha != 1.0f) {
                const HVX_Vector valpha = hvx_kv2_splat_f32(alpha);
                HVX_Vector * restrict ah = acc_sf + h * n_blocks;
                for (uint32_t nb = 0; nb < n_blocks; ++nb) {
                    ah[nb] = hvx_kv2_mul_f32(ah[nb], valpha);
                }
            }
            l[h] = l[h] * alpha + p[h];
            m[h] = m_new;
        }
        hvx_kv2_gqa4_accum_pv_sf_const_f32(
                p, n_q_heads, &v_cache[t * n_blocks], n_blocks,
                acc_sf, n_blocks, vsh, v1_mask, vsign_mask);
    }

#pragma clang loop unroll(disable)
    for (uint32_t h = 0; h < n_q_heads; ++h) {
        float * oh = out + (size_t) h * head_dim;
        if (!(l[h] > 0.0f) || !kv2_isfinite(l[h])) {
            memset(oh, 0, head_dim * sizeof(float));
            continue;
        }
        const HVX_Vector v_inv_l = hvx_kv2_splat_f32(1.0f / l[h]);
        const HVX_Vector * restrict ah = acc_sf + h * n_blocks;
        for (uint32_t nb = 0; nb < n_blocks; ++nb) {
            const HVX_Vector vo = hvx_kv2_fwht32_f32(hvx_kv2_mul_f32(ah[nb], v_inv_l));
            memcpy(oh + nb * 32u, &vo, sizeof(HVX_Vector));
        }
    }
    return 1;
}

// End-to-end VTCM-backed HVX GQA (1..4 Q heads) Fast-QJL-Key + 2-bit-Value FA decode (0 HVX stack spills).
// vtcm_scratch must provide at least 3 * n_q_heads * n_blocks HVX_Vectors (128-byte aligned).
static inline int hvx_kv2_qjl_gqa4_fa_decode_seq_vtcm_f32(
        const float * restrict            q_in,
        uint32_t                          n_q_heads,
        const kv2_qjl32_block * restrict  k_cache,
        const kv2_fwht32_block * restrict v_cache,
        uint32_t                          n_blocks,
        uint32_t                          n_kv,
        float                             scale,
        float                             logit_softcap,
        const float * restrict            mask,
        HVX_Vector * restrict             vtcm_scratch,
        float * restrict                  out) {
    if (!out || !vtcm_scratch || n_q_heads == 0 || n_q_heads > KV2_GQA_MAX_HEADS ||
        n_blocks == 0 || n_blocks > KV2_FA_MAX_BLOCKS) {
        return 0;
    }
    const uint32_t head_dim = n_blocks * QK_KV2_FWHT32;
    if (!q_in || !k_cache || !v_cache || n_kv == 0 || !kv2_isfinite(scale) ||
        !kv2_isfinite(logit_softcap) || logit_softcap < 0.0f) {
        memset(out, 0, (size_t) n_q_heads * head_dim * sizeof(float));
        return 0;
    }

    HVX_Vector * restrict q_rot  = vtcm_scratch;
    HVX_Vector * restrict q_qjl  = vtcm_scratch + n_q_heads * n_blocks;
    HVX_Vector * restrict acc_sf = vtcm_scratch + 2u * n_q_heads * n_blocks;

    const HVX_Vector vsign_mask = Q6_V_vsplat_R((int32_t) 0x80000000u);
    const HVX_Vector vbit_mask  = *(const HVX_Vector *) hvx_kv2_bitmask_tab;
    const HVX_Vector vrad_sign  = hvx_kv2_qjl_rademacher_sign_vec(vbit_mask, vsign_mask);

    float m[KV2_GQA_MAX_HEADS];
    float l[KV2_GQA_MAX_HEADS];

#pragma clang loop unroll(disable)
    for (uint32_t h = 0; h < n_q_heads; ++h) {
        const float * qh = q_in + (size_t) h * head_dim;
        const HVX_Vector v_exp_mask = Q6_V_vsplat_R((int32_t) 0x7F800000u);
        const HVX_Vector v_zero     = Q6_V_vzero();
        for (uint32_t nb = 0; nb < n_blocks; ++nb) {
            HVX_Vector vq;
            memcpy(&vq, qh + nb * 32u, sizeof(HVX_Vector));
            const HVX_VectorPred q_bad = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(vq, v_exp_mask), v_exp_mask);
            vq = Q6_V_vmux_QVV(q_bad, v_zero, vq);
            const HVX_Vector vr       = hvx_kv2_fwht32_f32(vq);
            q_rot[h * n_blocks + nb]  = vr;
            q_qjl[h * n_blocks + nb]  = hvx_kv2_qjl_project_rot_f32(vr, vrad_sign);
            acc_sf[h * n_blocks + nb] = v_zero;
        }
        m[h] = -1e30f;
        l[h] = 0.0f;
    }

    const HVX_Vector vsh     = *(const HVX_Vector *) hvx_kv2_shift_tab;
    const HVX_Vector v1_mask = Q6_V_vsplat_R(1);

    uint32_t t = 0;
    for (; t + 4u <= n_kv; t += 4u) {
        float s[KV2_GQA_MAX_HEADS][4];
        float m_tile[KV2_GQA_MAX_HEADS];
        int   active = 0;
        for (uint32_t h = 0; h < n_q_heads; ++h) {
            m_tile[h] = -1e30f;
        }

        for (uint32_t j = 0; j < 4u; ++j) {
            const float mv = mask ? mask[t + j] : 0.0f;
            if (!kv2_isfinite(mv) || mv <= -1e9f) {
                for (uint32_t h = 0; h < n_q_heads; ++h) {
                    s[h][j] = -1e30f;
                }
            } else {
                float dots[KV2_GQA_MAX_HEADS];
                hvx_kv2_qjl_gqa4_dot_k_const_f32(
                        q_rot, q_qjl, n_blocks, n_q_heads, &k_cache[(t + j) * n_blocks], n_blocks,
                        vsh, v1_mask, vsign_mask, vbit_mask, dots);
                for (uint32_t h = 0; h < n_q_heads; ++h) {
                    s[h][j] = kv2_fa_apply_score(dots[h], scale, logit_softcap, mv);
                    if (s[h][j] > m_tile[h]) {
                        m_tile[h] = s[h][j];
                    }
                }
                active |= (1 << j);
            }
        }
        if (active == 0) {
            continue;
        }

        float m_new[KV2_GQA_MAX_HEADS];
        float alpha[KV2_GQA_MAX_HEADS];
        float tile_sum[KV2_GQA_MAX_HEADS];
        for (uint32_t h = 0; h < n_q_heads; ++h) {
            m_new[h]    = (m_tile[h] > m[h]) ? m_tile[h] : m[h];
            alpha[h]    = (l[h] > 0.0f) ? kv2_expf_inline(m[h] - m_new[h]) : 0.0f;
            tile_sum[h] = 0.0f;
            if (l[h] > 0.0f && alpha[h] != 1.0f) {
                const HVX_Vector valpha = hvx_kv2_splat_f32(alpha[h]);
                HVX_Vector * restrict ah = acc_sf + h * n_blocks;
                for (uint32_t nb = 0; nb < n_blocks; ++nb) {
                    ah[nb] = hvx_kv2_mul_f32(ah[nb], valpha);
                }
            }
        }

        for (uint32_t j = 0; j < 4u; ++j) {
            if (active & (1 << j)) {
                float p[KV2_GQA_MAX_HEADS];
                for (uint32_t h = 0; h < n_q_heads; ++h) {
                    p[h] = kv2_expf_inline(s[h][j] - m_new[h]);
                    tile_sum[h] += p[h];
                }
                hvx_kv2_gqa4_accum_pv_sf_const_f32(
                        p, n_q_heads, &v_cache[(t + j) * n_blocks], n_blocks,
                        acc_sf, n_blocks, vsh, v1_mask, vsign_mask);
            }
        }
        for (uint32_t h = 0; h < n_q_heads; ++h) {
            l[h] = l[h] * alpha[h] + tile_sum[h];
            m[h] = m_new[h];
        }
    }

    for (; t < n_kv; ++t) {
        const float mv = mask ? mask[t] : 0.0f;
        if (!kv2_isfinite(mv) || mv <= -1e9f) {
            continue;
        }
        float dots[KV2_GQA_MAX_HEADS];
        float p[KV2_GQA_MAX_HEADS];
        hvx_kv2_qjl_gqa4_dot_k_const_f32(
                q_rot, q_qjl, n_blocks, n_q_heads, &k_cache[t * n_blocks], n_blocks,
                vsh, v1_mask, vsign_mask, vbit_mask, dots);
        for (uint32_t h = 0; h < n_q_heads; ++h) {
            const float sh    = kv2_fa_apply_score(dots[h], scale, logit_softcap, mv);
            const float m_new = (sh > m[h]) ? sh : m[h];
            const float alpha = (l[h] > 0.0f) ? kv2_expf_inline(m[h] - m_new) : 0.0f;
            p[h]              = kv2_expf_inline(sh - m_new);
            if (l[h] > 0.0f && alpha != 1.0f) {
                const HVX_Vector valpha = hvx_kv2_splat_f32(alpha);
                HVX_Vector * restrict ah = acc_sf + h * n_blocks;
                for (uint32_t nb = 0; nb < n_blocks; ++nb) {
                    ah[nb] = hvx_kv2_mul_f32(ah[nb], valpha);
                }
            }
            l[h] = l[h] * alpha + p[h];
            m[h] = m_new;
        }
        hvx_kv2_gqa4_accum_pv_sf_const_f32(
                p, n_q_heads, &v_cache[t * n_blocks], n_blocks,
                acc_sf, n_blocks, vsh, v1_mask, vsign_mask);
    }

#pragma clang loop unroll(disable)
    for (uint32_t h = 0; h < n_q_heads; ++h) {
        float * oh = out + (size_t) h * head_dim;
        if (!(l[h] > 0.0f) || !kv2_isfinite(l[h])) {
            memset(oh, 0, head_dim * sizeof(float));
            continue;
        }
        const HVX_Vector v_inv_l = hvx_kv2_splat_f32(1.0f / l[h]);
        const HVX_Vector * restrict ah = acc_sf + h * n_blocks;
        for (uint32_t nb = 0; nb < n_blocks; ++nb) {
            const HVX_Vector vo = hvx_kv2_fwht32_f32(hvx_kv2_mul_f32(ah[nb], v_inv_l));
            memcpy(oh + nb * 32u, &vo, sizeof(HVX_Vector));
        }
    }
    return 1;
}

#endif // __HVX_ARCH__

#endif // HVX_KV_2BIT_H
