#include <HAP_farf.h>
#include <HAP_perf.h>

#include <math.h>
#include <string.h>
#include <stdlib.h>

#include "dma-queue.h"
#include "hvx-utils.h"
#include "hex-fastdiv.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "rope-ops.h"

// Redefined the rope type constants as we can't include ggml.h
#define HTP_ROPE_TYPE_NORMAL 0
#define HTP_ROPE_TYPE_NEOX   2
#define HTP_ROPE_TYPE_MROPE  8
#define HTP_ROPE_TYPE_VISION 24
#define HTP_ROPE_TYPE_IMROPE 40

#define htp_rope_preamble              \
    const uint32_t ne1 = dst->ne[1];   \
    const uint32_t ne2 = dst->ne[2];   \
    const uint32_t ne3 = dst->ne[3];   \
                                       \
    const uint32_t nb01 = src0->nb[1]; \
    const uint32_t nb02 = src0->nb[2]; \
    const uint32_t nb03 = src0->nb[3]; \
                                       \
    const uint32_t nb1 = dst->nb[1];   \
    const uint32_t nb2 = dst->nb[2];   \
    const uint32_t nb3 = dst->nb[3];

struct htp_rope_context;

typedef void (*rope_compute_fn_t)(const struct htp_rope_context * rctx, uint8_t * src, uint32_t nr, const float * restrict theta_cache);

struct htp_rope_context {
    int32_t  n_dims;
    int32_t  n_offs;
    int32_t  mode;
    int32_t  sections[4];
    uint32_t ne_rot;

    rope_compute_fn_t compute_block;

    float freq_scale;
    float ext_factor;
    float attn_factor;
    float theta_scale;
    float theta_scale_32;
    float corr_dims[2];
    const float * theta_powers;
    const float * precomp_freq;
    const float * step_cs;
    bool          has_precomp_freq;
    bool          can_fuse_rec_neox;
    bool          can_fuse_rec_basic;

    uint32_t src0_nrows_per_hvx;

    struct htp_ops_context * octx;

    uint8_t * vtcm_base;
    size_t    spad_per_hvx;
    size_t    theta_cache_offset;
    uint32_t  spad_block;

    size_t   src0_row_size;
    size_t   src0_row_stride;
    size_t   dst_row_size;
    size_t   dst_row_stride;
    size_t   src0_row_size_aligned;
    uint32_t row_start;
    uint32_t nrows;

    struct fastdiv_values div_ne2_ne1;
    struct fastdiv_values div_ne1;

    const float *   freq_factors;
    const int32_t * pos_data;
};

static float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / MAX(0.001f, high - low);

    return (1 - MIN(1, MAX(0, y)));
}

// Compute one (cos, sin) pair into cache[i0], cache[i0+1] applying YaRN scaling.
static inline void rope_yarn_one(float theta, float freq_scale, float * corr_dims,
                                 uint32_t i0, float ext_factor, float mscale,
                                 float * cache) {
    float theta_extrap = theta;

    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta_final  = theta_interp;
    float mscale_final = mscale;

    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims[0], corr_dims[1], i0) * ext_factor;
        theta_final    = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale_final  *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }

    const uint32_t b = i0 / 64;
    const uint32_t k = (i0 % 64) / 2;
    cache[b * 64 + k]      = cosf(theta_final) * mscale_final;
    cache[b * 64 + 32 + k] = sinf(theta_final) * mscale_final;
}

// 32 thetas -> 32 deinterleaved pairs [cos[32] | sin[32]] at cache[i0].
static __attribute__((noinline)) void rope_cache_hvx_32(float * cache, uint32_t i0,
                                     HVX_Vector v_theta,
                                     const float * freq_factors,
                                     HVX_Vector v_freq_scale,
                                     HVX_Vector v_mscale) {
    if (freq_factors) {
        HVX_Vector v_ff = hvx_vmemu(freq_factors + i0 / 2);
        v_theta = hvx_vec_mul_f32_f32(v_theta, hvx_vec_inverse_f32(v_ff));
    }

    HVX_Vector v_theta_final = hvx_vec_mul_f32_f32(v_theta, v_freq_scale);
    HVX_Vector vcos;
    HVX_Vector vsin;
    hvx_vec_sincos_f32(v_theta_final, &vcos, &vsin);
    vcos = hvx_vec_mul_f32_f32(vcos, v_mscale);
    vsin = hvx_vec_mul_f32_f32(vsin, v_mscale);

    assert(((uintptr_t) (cache + i0)) % 128 == 0);
    hvx_vmem(cache + i0 + 0)  = vcos;
    hvx_vmem(cache + i0 + 32) = vsin;
}

static __attribute__((noinline)) void rope_cache_step_recurrence(float * restrict cache,
                                                                 const float * restrict step_cs,
                                                                 const uint32_t n_blocks) {
    HVX_Vector * restrict vc       = (HVX_Vector *) cache;
    const HVX_Vector * restrict vs = (const HVX_Vector *) step_cs;
    #pragma clang loop unroll(disable)
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const HVX_Vector c  = vc[2u * b + 0u];
        const HVX_Vector s  = vc[2u * b + 1u];
        const HVX_Vector dc = vs[2u * b + 0u];
        const HVX_Vector ds = vs[2u * b + 1u];
        const HVX_Vector c_next = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(c, dc), Q6_Vqf32_vmpy_VsfVsf(s, ds)));
        const HVX_Vector s_next = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(s, dc), Q6_Vqf32_vmpy_VsfVsf(c, ds)));
        vc[2u * b + 0u] = c_next;
        vc[2u * b + 1u] = s_next;
    }
}

static __attribute__((noinline)) void rope_cache_init_precomp(const float pos,
                                                              const float * restrict precomp_freq,
                                                              const uint32_t n_blocks,
                                                              const float mscale,
                                                              float * restrict cache) {
    const HVX_Vector v_pos = hvx_vec_splat_f32(pos);
    const HVX_Vector * restrict vf = (const HVX_Vector *) precomp_freq;
    const uint32_t n2 = n_blocks >> 1;

    if (mscale == 1.0f) {
        for (uint32_t k = 0; k < n2; ++k) {
            const uint32_t b  = 2u * k;
            const uint32_t i0 = b * 64u;
            HVX_Vector vt0 = hvx_vec_mul_f32_f32(v_pos, vf[b + 0]);
            HVX_Vector vt1 = hvx_vec_mul_f32_f32(v_pos, vf[b + 1]);
            HVX_Vector vc0, vs0, vc1, vs1;
            hvx_vec_sincos_f32_pair(vt0, vt1, &vc0, &vs0, &vc1, &vs1);
            hvx_vmem(cache + i0 + 0)  = vc0;
            hvx_vmem(cache + i0 + 32) = vs0;
            hvx_vmem(cache + i0 + 64) = vc1;
            hvx_vmem(cache + i0 + 96) = vs1;
        }
        if (n_blocks & 1u) {
            const uint32_t b  = n_blocks - 1u;
            const uint32_t i0 = b * 64u;
            HVX_Vector vc0, vs0;
            hvx_vec_sincos_f32(hvx_vec_mul_f32_f32(v_pos, vf[b]), &vc0, &vs0);
            hvx_vmem(cache + i0 + 0)  = vc0;
            hvx_vmem(cache + i0 + 32) = vs0;
        }
    } else {
        const HVX_Vector v_mscale = hvx_vec_splat_f32(mscale);
        for (uint32_t k = 0; k < n2; ++k) {
            const uint32_t b  = 2u * k;
            const uint32_t i0 = b * 64u;
            HVX_Vector vt0 = hvx_vec_mul_f32_f32(v_pos, vf[b + 0]);
            HVX_Vector vt1 = hvx_vec_mul_f32_f32(v_pos, vf[b + 1]);
            HVX_Vector vc0, vs0, vc1, vs1;
            hvx_vec_sincos_f32_pair(vt0, vt1, &vc0, &vs0, &vc1, &vs1);
            hvx_vmem(cache + i0 + 0)  = hvx_vec_mul_f32_f32(vc0, v_mscale);
            hvx_vmem(cache + i0 + 32) = hvx_vec_mul_f32_f32(vs0, v_mscale);
            hvx_vmem(cache + i0 + 64) = hvx_vec_mul_f32_f32(vc1, v_mscale);
            hvx_vmem(cache + i0 + 96) = hvx_vec_mul_f32_f32(vs1, v_mscale);
        }
        if (n_blocks & 1u) {
            const uint32_t b  = n_blocks - 1u;
            const uint32_t i0 = b * 64u;
            HVX_Vector vc0, vs0;
            hvx_vec_sincos_f32(hvx_vec_mul_f32_f32(v_pos, vf[b]), &vc0, &vs0);
            hvx_vmem(cache + i0 + 0)  = hvx_vec_mul_f32_f32(vc0, v_mscale);
            hvx_vmem(cache + i0 + 32) = hvx_vec_mul_f32_f32(vs0, v_mscale);
        }
    }
}

static __attribute__((noinline)) void rope_cache_init(const float    theta_base,
                            const float    freq_scale,
                            const float *  freq_factors,
                            float *        corr_dims,
                            const uint32_t n_cache,
                            const float    ext_factor,
                            const float    mscale,
                            float *        cache,
                            const float    theta_scale,
                            const float *  theta_powers,
                            const float    theta_scale_32) {
    // ref: https://github.com/jquesnelle/yarn/blob/master/scaled_rope/LlamaYaRNScaledRotaryEmbedding.py
    if (ext_factor == 0.0f) {
        // Fast path: fully vectorized
        // We process 32 pairs (64 elements) per iteration.
        const uint32_t n_blocks = n_cache / 64;

        HVX_Vector v_theta_powers = hvx_vmemu(theta_powers);
        float theta_block = theta_base;

        if (!freq_factors && freq_scale == 1.0f && mscale == 1.0f) {
            const uint32_t n2 = n_blocks >> 1;
            for (uint32_t k = 0; k < n2; k++) {
                const uint32_t i0 = k * 128u;
                HVX_Vector vt0 = hvx_vec_mul_f32_f32(hvx_vec_splat_f32(theta_block), v_theta_powers);
                theta_block *= theta_scale_32;
                HVX_Vector vt1 = hvx_vec_mul_f32_f32(hvx_vec_splat_f32(theta_block), v_theta_powers);
                theta_block *= theta_scale_32;
                HVX_Vector vc0, vs0, vc1, vs1;
                hvx_vec_sincos_f32_pair(vt0, vt1, &vc0, &vs0, &vc1, &vs1);
                hvx_vmem(cache + i0 + 0)  = vc0;
                hvx_vmem(cache + i0 + 32) = vs0;
                hvx_vmem(cache + i0 + 64) = vc1;
                hvx_vmem(cache + i0 + 96) = vs1;
            }
            if (n_blocks & 1u) {
                const uint32_t i0 = (n_blocks - 1u) * 64u;
                HVX_Vector v_theta = hvx_vec_mul_f32_f32(hvx_vec_splat_f32(theta_block), v_theta_powers);
                HVX_Vector vcos, vsin;
                hvx_vec_sincos_f32(v_theta, &vcos, &vsin);
                hvx_vmem(cache + i0 + 0)  = vcos;
                hvx_vmem(cache + i0 + 32) = vsin;
                theta_block *= theta_scale_32;
            }
        } else {
            HVX_Vector v_freq_scale = hvx_vec_splat_f32(freq_scale);
            HVX_Vector v_mscale = hvx_vec_splat_f32(mscale);

            for (uint32_t b = 0; b < n_blocks; b++) {
                uint32_t i0 = b * 64;
                HVX_Vector v_theta_base = hvx_vec_splat_f32(theta_block);
                HVX_Vector v_theta = hvx_vec_mul_f32_f32(v_theta_base, v_theta_powers);
                rope_cache_hvx_32(cache, i0, v_theta, freq_factors, v_freq_scale, v_mscale);
                theta_block *= theta_scale_32;
            }
        }

        // Leftovers
        float theta = theta_block;
        for (uint32_t i0 = n_blocks * 64; i0 < n_cache; i0 += 2) {
            const float ff = freq_factors ? freq_factors[i0 / 2] : 1.0f;
            rope_yarn_one(theta / ff, freq_scale, corr_dims, i0, ext_factor, mscale, cache);
            theta *= theta_scale;
        }
    } else {
        float theta = theta_base;
        for (uint32_t i0 = 0; i0 < n_cache; i0 += 2) {
            const float ff = freq_factors ? freq_factors[i0 / 2] : 1.0f;
            rope_yarn_one(theta / ff, freq_scale, corr_dims, i0, ext_factor, mscale, cache);
            theta *= theta_scale;
        }
    }
}

static inline float mrope_pick_theta(float theta_t, float theta_h, float theta_w, float theta_e,
                                     int sector, const int32_t sections[4], int sec_w, int sec_e,
                                     bool is_imrope) {
    if (is_imrope) {
        if      (sector % 3 == 0 && sector < 3 * sections[0]) { return theta_t; }
        else if (sector % 3 == 1 && sector < 3 * sections[1]) { return theta_h; }
        else if (sector % 3 == 2 && sector < 3 * sections[2]) { return theta_w; }
        else                                                   { return theta_e; }
    }
    if      (sector < sections[0]) { return theta_t; }
    else if (sector < sec_w)       { return theta_h; }
    else if (sector < sec_e)       { return theta_w; }
    else                           { return theta_e; }
}

// lane j is 1 when (j % 3) == rem
static const float __attribute__((aligned(128))) mrope_mod3_eq0[32] = {
    1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0
};
static const float __attribute__((aligned(128))) mrope_mod3_eq1[32] = {
    0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1
};
static const float __attribute__((aligned(128))) mrope_mod3_eq2[32] = {
    0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0
};

static const float __attribute__((aligned(128))) mrope_k_ramp[32] = {
    0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
    16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
};

static inline HVX_VectorPred mrope_mask_eq1(const float * m) {
    return Q6_Q_vcmp_gt_VsfVsf(hvx_vmemu(m), Q6_V_vzero());
}

// IMROPE without wrap: theta[k] = pos[k % 3] * scale^k
static inline HVX_Vector mrope_thetas_imrope_mod3(float pos_t, float pos_h, float pos_w,
                                                  uint32_t k0, HVX_Vector v_powers, float scale_block) {
    const int r = (int) (k0 % 3);
    const float * mt = (r == 0) ? mrope_mod3_eq0 : (r == 1) ? mrope_mod3_eq2 : mrope_mod3_eq1;
    const float * mh = (r == 0) ? mrope_mod3_eq1 : (r == 1) ? mrope_mod3_eq0 : mrope_mod3_eq2;

    HVX_Vector v = hvx_vec_splat_f32(pos_w);
    v = Q6_V_vmux_QVV(mrope_mask_eq1(mh), hvx_vec_splat_f32(pos_h), v);
    v = Q6_V_vmux_QVV(mrope_mask_eq1(mt), hvx_vec_splat_f32(pos_t), v);
    v = hvx_vec_mul_f32_f32(v, v_powers);
    return hvx_vec_mul_f32_f32(v, hvx_vec_splat_f32(scale_block));
}

// Contiguous MROPE without wrap: theta[k] = pos[section(k)] * scale^k
static inline HVX_Vector mrope_thetas_contig(float pos_t, float pos_h, float pos_w, float pos_e,
                                             uint32_t k0, int s0, int sec_w, int sec_e,
                                             HVX_Vector v_powers, float scale_block) {
    HVX_Vector v_k = hvx_vec_add_f32_f32(hvx_vec_splat_f32((float) k0), hvx_vmemu(mrope_k_ramp));
    HVX_VectorPred lt_s0 = Q6_Q_vcmp_gt_VsfVsf(hvx_vec_splat_f32((float) s0), v_k);
    HVX_VectorPred lt_sw = Q6_Q_vcmp_gt_VsfVsf(hvx_vec_splat_f32((float) sec_w), v_k);
    HVX_VectorPred lt_se = Q6_Q_vcmp_gt_VsfVsf(hvx_vec_splat_f32((float) sec_e), v_k);

    HVX_Vector v = hvx_vec_splat_f32(pos_e);
    v = Q6_V_vmux_QVV(lt_se, hvx_vec_splat_f32(pos_w), v);
    v = Q6_V_vmux_QVV(lt_sw, hvx_vec_splat_f32(pos_h), v);
    v = Q6_V_vmux_QVV(lt_s0, hvx_vec_splat_f32(pos_t), v);
    v = hvx_vec_mul_f32_f32(v, v_powers);
    return hvx_vec_mul_f32_f32(v, hvx_vec_splat_f32(scale_block));
}

// pos_t/h/w/e: the four position ids for this sequence step (t=time, h=height, w=width, e=extra).
// sections[4]: number of head dims assigned to each position component.
static __attribute__((noinline)) void mrope_cache_init(const float    pos_t,
                             const float    pos_h,
                             const float    pos_w,
                             const float    pos_e,
                             const int32_t  sections[4],
                             const bool     is_imrope,
                             const bool     indep_sects,
                             const float    freq_scale,
                             const float *  freq_factors,
                             float *        corr_dims,
                             const uint32_t n_cache,
                             const float    ext_factor,
                             const float    mscale,
                             float *        cache,
                             const float    theta_scale,
                             const float *  theta_powers,
                             const float    theta_scale_32) {
    const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    const int sec_w     = sections[0] + sections[1];
    const int sec_e     = sec_w + sections[2];
    const uint32_t n_pairs = n_cache / 2;

    const bool no_wrap = (sect_dims > 0) && (n_pairs <= (uint32_t) sect_dims);
    const bool imrope_mod3 = is_imrope && !indep_sects && no_wrap
        && sections[0] > 0 && sections[1] > 0 && sections[2] > 0
        && n_pairs <= (uint32_t) (3 * sections[0])
        && n_pairs <= (uint32_t) (3 * sections[1] + 1)
        && n_pairs <= (uint32_t) (3 * sections[2] + 2);
    const bool contig = !is_imrope && !indep_sects && no_wrap;

    // Skip section multiplexing when all active position streams are equal (e is unused if covered by t/h/w).
    if (!indep_sects && pos_t == pos_h && pos_t == pos_w &&
        (pos_t == pos_e || imrope_mod3 || (contig && n_pairs <= (uint32_t) sec_e))) {
        rope_cache_init(pos_t, freq_scale, freq_factors, corr_dims, n_cache, ext_factor, mscale, cache, theta_scale, theta_powers, theta_scale_32);
        return;
    }

    if (ext_factor == 0.0f && (imrope_mod3 || contig)) {
        HVX_Vector v_powers     = hvx_vmemu(theta_powers);
        HVX_Vector v_freq_scale = hvx_vec_splat_f32(freq_scale);
        HVX_Vector v_mscale     = hvx_vec_splat_f32(mscale);
        float scale_block = 1.0f;
        const uint32_t n_blocks = n_cache / 64;

        for (uint32_t b = 0; b < n_blocks; b++) {
            const uint32_t i0 = b * 64;
            const uint32_t k0 = b * 32;
            HVX_Vector v_theta = imrope_mod3
                ? mrope_thetas_imrope_mod3(pos_t, pos_h, pos_w, k0, v_powers, scale_block)
                : mrope_thetas_contig(pos_t, pos_h, pos_w, pos_e, k0, sections[0], sec_w, sec_e,
                                      v_powers, scale_block);
            rope_cache_hvx_32(cache, i0, v_theta, freq_factors, v_freq_scale, v_mscale);
            scale_block *= theta_scale_32;
        }

        float theta_k = scale_block;
        for (uint32_t k = n_blocks * 32; k < n_pairs; k++) {
            const uint32_t i0 = 2 * k;
            const float pos = mrope_pick_theta(pos_t, pos_h, pos_w, pos_e,
                                               (int) k, sections, sec_w, sec_e, is_imrope);
            const float ff = freq_factors ? freq_factors[k] : 1.0f;
            rope_yarn_one(pos * theta_k / ff, freq_scale, corr_dims, i0, ext_factor, mscale, cache);
            theta_k *= theta_scale;
        }
        return;
    }

    float theta_t = pos_t;
    float theta_h = pos_h;
    float theta_w = pos_w;
    float theta_e = pos_e;

    const bool use_hvx = (ext_factor == 0.0f);
    float __attribute__((aligned(128))) thetas[32];
    uint32_t n_thetas = 0;
    uint32_t block_i0 = 0;

    HVX_Vector v_freq_scale = hvx_vec_splat_f32(freq_scale);
    HVX_Vector v_mscale     = hvx_vec_splat_f32(mscale);

    for (uint32_t i0 = 0; i0 < n_cache; i0 += 2) {
        const int sector = (i0 / 2) % sect_dims;

        if (indep_sects) {
            // Reset theta when crossing into a new section.
            if      (sector == 0)           { theta_t = pos_t; }
            else if (sector == sections[0]) { theta_h = pos_h; }
            else if (sector == sec_w)       { theta_w = pos_w; }
            else if (sector == sec_e)       { theta_e = pos_e; }
        }

        const float theta = mrope_pick_theta(theta_t, theta_h, theta_w, theta_e,
                                             sector, sections, sec_w, sec_e, is_imrope);

        if (use_hvx) {
            if (n_thetas == 0) {
                block_i0 = i0;
            }
            thetas[n_thetas++] = theta;
            if (n_thetas == 32) {
                rope_cache_hvx_32(cache, block_i0, hvx_vmemu(thetas), freq_factors, v_freq_scale, v_mscale);
                n_thetas = 0;
            }
        } else {
            const float ff = freq_factors ? freq_factors[i0 / 2] : 1.0f;
            rope_yarn_one(theta / ff, freq_scale, corr_dims, i0, ext_factor, mscale, cache);
        }

        theta_t *= theta_scale;
        theta_h *= theta_scale;
        theta_w *= theta_scale;
        theta_e *= theta_scale;
    }

    for (uint32_t k = 0; k < n_thetas; k++) {
        const uint32_t i0 = block_i0 + 2 * k;
        const float ff = freq_factors ? freq_factors[i0 / 2] : 1.0f;
        rope_yarn_one(thetas[k] / ff, freq_scale, corr_dims, i0, ext_factor, mscale, cache);
    }
}

#define M_PI 3.1415926535897932384626433

static inline void hvx_rope_neox_mul_q(HVX_Vector v0, HVX_Vector v1, HVX_Vector vcos, HVX_Vector vsin,
                                       HVX_Vector * q0, HVX_Vector * q1) {
    HVX_Vector vx0_c = Q6_Vqf32_vmpy_VsfVsf(v0, vcos);
    HVX_Vector vx0_s = Q6_Vqf32_vmpy_VsfVsf(v0, vsin);
    HVX_Vector vx1_c = Q6_Vqf32_vmpy_VsfVsf(v1, vcos);
    HVX_Vector vx1_s = Q6_Vqf32_vmpy_VsfVsf(v1, vsin);
    *q0 = Q6_Vqf32_vsub_Vqf32Vqf32(vx0_c, vx1_s);
    *q1 = Q6_Vqf32_vadd_Vqf32Vqf32(vx0_s, vx1_c);
}

static inline void hvx_rope_neox_mul(HVX_Vector v0, HVX_Vector v1, HVX_Vector vcos, HVX_Vector vsin,
                                     HVX_Vector * o0, HVX_Vector * o1) {
    HVX_Vector q0, q1;
    hvx_rope_neox_mul_q(v0, v1, vcos, vsin, &q0, &q1);
    *o0 = Q6_Vsf_equals_Vqf32(q0);
    *o1 = Q6_Vsf_equals_Vqf32(q1);
}

static inline __attribute__((unused)) void hvx_rope_neox_mul_qf32_q(HVX_Vector v0_qf, HVX_Vector v1_qf, HVX_Vector vcos_qf, HVX_Vector vsin_qf,
                                            HVX_Vector * q0, HVX_Vector * q1) {
    HVX_Vector vx0_c = Q6_Vqf32_vmpy_Vqf32Vqf32(v0_qf, vcos_qf);
    HVX_Vector vx0_s = Q6_Vqf32_vmpy_Vqf32Vqf32(v0_qf, vsin_qf);
    HVX_Vector vx1_c = Q6_Vqf32_vmpy_Vqf32Vqf32(v1_qf, vcos_qf);
    HVX_Vector vx1_s = Q6_Vqf32_vmpy_Vqf32Vqf32(v1_qf, vsin_qf);
    *q0 = Q6_Vqf32_vsub_Vqf32Vqf32(vx0_c, vx1_s);
    *q1 = Q6_Vqf32_vadd_Vqf32Vqf32(vx0_s, vx1_c);
}

// theta_cache full 32-pair blocks are deinterleaved [cos | sin].
static inline void hvx_rope_neox_f32_aa(float * restrict dst, const float * restrict src0, uint32_t ne, const float * restrict theta_cache) {
    const uint32_t he = ne / 2;
    const uint32_t nvec = he / 32;
    const uint32_t nloe = he % 32;

    if (nloe == 0) {
        const HVX_Vector * vs = (const HVX_Vector *) src0;
        const HVX_Vector * vt = (const HVX_Vector *) theta_cache;
        HVX_Vector * vd = (HVX_Vector *) dst;
        for (uint32_t i = 0; i < nvec; i++) {
            HVX_Vector o0, o1;
            hvx_rope_neox_mul(vs[i], vs[nvec + i], vt[i * 2 + 0], vt[i * 2 + 1], &o0, &o1);
            vd[i] = o0;
            vd[nvec + i] = o1;
        }
        return;
    }

    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector o0, o1;
        hvx_rope_neox_mul(((const HVX_Vector *) src0)[i],
                          hvx_vmemu(src0 + he + i * 32),
                          ((const HVX_Vector *) theta_cache)[i * 2 + 0],
                          ((const HVX_Vector *) theta_cache)[i * 2 + 1],
                          &o0, &o1);
        ((HVX_Vector *) dst)[i] = o0;
        hvx_vmemu(dst + he + i * 32) = o1;
    }

    HVX_Vector v0 = hvx_vmemu(src0 + nvec * 32);
    HVX_Vector v1 = hvx_vmemu(src0 + he + nvec * 32);
    HVX_Vector vcos = hvx_vmemu(theta_cache + nvec * 64);
    HVX_Vector vsin = hvx_vmemu(theta_cache + nvec * 64 + 32);
    HVX_Vector o0, o1;
    hvx_rope_neox_mul(v0, v1, vcos, vsin, &o0, &o1);
    hvx_vec_store_u(dst + nvec * 32, nloe * sizeof(float), o0);
    hvx_vec_store_u(dst + he + nvec * 32, nloe * sizeof(float), o1);
}

static inline void hvx_rope_f32_aa(float * restrict dst, const float * restrict src0, uint32_t ne, const float * restrict theta_cache) {
    const uint32_t nvec = ne / 64;
    const uint32_t nloe = ne % 64;

    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector v0 = ((const HVX_Vector *) src0)[i * 2 + 0];
        HVX_Vector v1 = ((const HVX_Vector *) src0)[i * 2 + 1];

        HVX_Vector vcos = ((const HVX_Vector *) theta_cache)[i * 2 + 0];
        HVX_Vector vsin = ((const HVX_Vector *) theta_cache)[i * 2 + 1];

        HVX_VectorPair vx0_x1 = Q6_W_vdeal_VVR(v1, v0, -4);

        HVX_Vector vx0_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vcos);
        HVX_Vector vx0_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vsin);
        HVX_Vector vx1_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vcos);
        HVX_Vector vx1_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vsin);

        HVX_Vector v4 = Q6_Vqf32_vsub_Vqf32Vqf32(vx0_c, vx1_s);
        HVX_Vector v5 = Q6_Vqf32_vadd_Vqf32Vqf32(vx0_s, vx1_c);

        HVX_VectorPair vstore = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(v5), Q6_Vsf_equals_Vqf32(v4), -4);

        ((HVX_Vector *) dst)[i * 2 + 0] = Q6_V_lo_W(vstore);
        ((HVX_Vector *) dst)[i * 2 + 1] = Q6_V_hi_W(vstore);
    }

    if (nloe > 0) {
        if (nloe <= 32) {
            HVX_Vector v0 = hvx_vmemu(src0 + nvec * 64);
            HVX_Vector vcos = hvx_vmemu(theta_cache + nvec * 64);
            HVX_Vector vsin = hvx_vmemu(theta_cache + nvec * 64 + 32);

            HVX_VectorPair vx0_x1 = Q6_W_vdeal_VVR(Q6_V_vzero(), v0, -4);

            HVX_Vector vx0_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vcos);
            HVX_Vector vx0_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vsin);
            HVX_Vector vx1_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vcos);
            HVX_Vector vx1_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vsin);

            HVX_Vector v4 = Q6_Vqf32_vsub_Vqf32Vqf32(vx0_c, vx1_s);
            HVX_Vector v5 = Q6_Vqf32_vadd_Vqf32Vqf32(vx0_s, vx1_c);

            HVX_VectorPair vstore = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(v5), Q6_Vsf_equals_Vqf32(v4), -4);

            hvx_vec_store_u(dst + nvec * 64, nloe * sizeof(float), Q6_V_lo_W(vstore));
        } else {
            HVX_Vector v0 = hvx_vmemu(src0 + nvec * 64);
            HVX_Vector v1 = hvx_vmemu(src0 + nvec * 64 + 32);

            HVX_Vector vcos = hvx_vmemu(theta_cache + nvec * 64);
            HVX_Vector vsin = hvx_vmemu(theta_cache + nvec * 64 + 32);

            HVX_VectorPair vx0_x1 = Q6_W_vdeal_VVR(v1, v0, -4);

            HVX_Vector vx0_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vcos);
            HVX_Vector vx0_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vsin);
            HVX_Vector vx1_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vcos);
            HVX_Vector vx1_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vsin);

            HVX_Vector v4 = Q6_Vqf32_vsub_Vqf32Vqf32(vx0_c, vx1_s);
            HVX_Vector v5 = Q6_Vqf32_vadd_Vqf32Vqf32(vx0_s, vx1_c);

            HVX_VectorPair vstore = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(v5), Q6_Vsf_equals_Vqf32(v4), -4);

            ((HVX_Vector *) dst)[nvec * 2 + 0] = Q6_V_lo_W(vstore);
            hvx_vec_store_u(dst + nvec * 64 + 32, (nloe - 32) * sizeof(float), Q6_V_hi_W(vstore));
        }
    }
}

static __attribute__((noinline)) void rope_basic_f32_inplace(const struct htp_rope_context * rctx, uint8_t * src,
                   uint32_t nr, const float * restrict theta_cache) {
    const uint32_t n_offs = rctx->n_offs;
    const uint32_t ne     = (uint32_t) rctx->n_dims;
    const size_t   stride = rctx->src0_row_size_aligned;

    if ((n_offs & 31u) == 0u && (ne & 63u) == 0u && ne > 0u) {
        const HVX_Vector * restrict vt = (const HVX_Vector *) theta_cache;
        const uint32_t nvec            = ne >> 6;
        const size_t   off_b           = (size_t) n_offs * sizeof(float);

        for (uint32_t b = 0; b < nvec; b++) {
            const HVX_Vector vcos = vt[b * 2u + 0u];
            const HVX_Vector vsin = vt[b * 2u + 1u];
            uint8_t * p           = src + off_b + (size_t) b * 256u;
            uint32_t  i           = 0;

            for (; i + 1u < nr; i += 2u) {
                HVX_Vector * restrict pa = (HVX_Vector *) p;
                HVX_Vector * restrict pb = (HVX_Vector *) (p + stride);
                HVX_VectorPair va = Q6_W_vdeal_VVR(pa[1], pa[0], -4);
                HVX_VectorPair vb = Q6_W_vdeal_VVR(pb[1], pb[0], -4);
                HVX_Vector qa0, qa1, qb0, qb1;
                hvx_rope_neox_mul_q(Q6_V_lo_W(va), Q6_V_hi_W(va), vcos, vsin, &qa0, &qa1);
                hvx_rope_neox_mul_q(Q6_V_lo_W(vb), Q6_V_hi_W(vb), vcos, vsin, &qb0, &qb1);
                HVX_VectorPair sa = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(qa1), Q6_Vsf_equals_Vqf32(qa0), -4);
                HVX_VectorPair sb = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(qb1), Q6_Vsf_equals_Vqf32(qb0), -4);
                pa[0] = Q6_V_lo_W(sa);
                pa[1] = Q6_V_hi_W(sa);
                pb[0] = Q6_V_lo_W(sb);
                pb[1] = Q6_V_hi_W(sb);
                p += 2u * stride;
            }
            if (i < nr) {
                HVX_Vector * restrict pa = (HVX_Vector *) p;
                HVX_VectorPair va = Q6_W_vdeal_VVR(pa[1], pa[0], -4);
                HVX_Vector qa0, qa1;
                hvx_rope_neox_mul_q(Q6_V_lo_W(va), Q6_V_hi_W(va), vcos, vsin, &qa0, &qa1);
                HVX_VectorPair sa = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(qa1), Q6_Vsf_equals_Vqf32(qa0), -4);
                pa[0] = Q6_V_lo_W(sa);
                pa[1] = Q6_V_hi_W(sa);
            }
        }
        return;
    }

    #pragma unroll(4)
    for (uint32_t i = 0; i < nr; i++) {
        float * s = (float *) (src + i * stride);
        hvx_rope_f32_aa(s + n_offs, s + n_offs, ne, theta_cache);
    }
}

static __attribute__((noinline)) void rope_neox_f32_inplace(const struct htp_rope_context * rctx, uint8_t * src,
                   uint32_t nr, const float * restrict theta_cache) {
    const uint32_t n_offs = rctx->n_offs;
    const uint32_t ne     = rctx->ne_rot;
    const size_t   stride = rctx->src0_row_size_aligned;

    if ((n_offs & 31u) == 0u) {
        const HVX_Vector * restrict vt = (const HVX_Vector *) theta_cache;
        const size_t off_b             = (size_t) n_offs * sizeof(float);

        if (ne == 128u) {
            const HVX_Vector vcos0 = vt[0];
            const HVX_Vector vsin0 = vt[1];
            const HVX_Vector vcos1 = vt[2];
            const HVX_Vector vsin1 = vt[3];
            uint32_t i = 0;

            for (; i + 1u < nr; i += 2u) {
                HVX_Vector * restrict vp_a = (HVX_Vector *) (src + (size_t) i * stride + off_b);
                HVX_Vector * restrict vp_b = (HVX_Vector *) (src + (size_t) (i + 1u) * stride + off_b);
                HVX_Vector oa0, oa1, oa2, oa3, ob0, ob1, ob2, ob3;
                hvx_rope_neox_mul(vp_a[0], vp_a[2], vcos0, vsin0, &oa0, &oa2);
                hvx_rope_neox_mul(vp_b[0], vp_b[2], vcos0, vsin0, &ob0, &ob2);
                hvx_rope_neox_mul(vp_a[1], vp_a[3], vcos1, vsin1, &oa1, &oa3);
                hvx_rope_neox_mul(vp_b[1], vp_b[3], vcos1, vsin1, &ob1, &ob3);
                vp_a[0] = oa0;
                vp_a[2] = oa2;
                vp_a[1] = oa1;
                vp_a[3] = oa3;
                vp_b[0] = ob0;
                vp_b[2] = ob2;
                vp_b[1] = ob1;
                vp_b[3] = ob3;
            }
            if (i < nr) {
                HVX_Vector * restrict vp = (HVX_Vector *) (src + (size_t) i * stride + off_b);
                HVX_Vector o0, o1, o2, o3;
                hvx_rope_neox_mul(vp[0], vp[2], vcos0, vsin0, &o0, &o2);
                hvx_rope_neox_mul(vp[1], vp[3], vcos1, vsin1, &o1, &o3);
                vp[0] = o0;
                vp[2] = o2;
                vp[1] = o1;
                vp[3] = o3;
            }
            return;
        }

        if ((ne & 63u) == 0u && ne > 0u) {
            const uint32_t nvec     = ne >> 6;
            const size_t   half_off = (size_t) nvec * 128u;

            for (uint32_t b = 0; b < nvec; b++) {
                const HVX_Vector vcos = vt[b * 2u + 0u];
                const HVX_Vector vsin = vt[b * 2u + 1u];
                uint8_t * p0          = src + off_b + (size_t) b * 128u;
                uint8_t * p1          = p0 + half_off;
                uint32_t  i           = 0;

                for (; i + 1u < nr; i += 2u) {
                    HVX_Vector oa0, oa1, ob0, ob1;
                    hvx_rope_neox_mul(*(const HVX_Vector *) p0, *(const HVX_Vector *) p1, vcos, vsin, &oa0, &oa1);
                    hvx_rope_neox_mul(*(const HVX_Vector *) (p0 + stride), *(const HVX_Vector *) (p1 + stride), vcos, vsin, &ob0, &ob1);
                    *(HVX_Vector *) p0            = oa0;
                    *(HVX_Vector *) p1            = oa1;
                    *(HVX_Vector *) (p0 + stride) = ob0;
                    *(HVX_Vector *) (p1 + stride) = ob1;
                    p0 += 2u * stride;
                    p1 += 2u * stride;
                }
                if (i < nr) {
                    HVX_Vector o0, o1;
                    hvx_rope_neox_mul(*(const HVX_Vector *) p0, *(const HVX_Vector *) p1, vcos, vsin, &o0, &o1);
                    *(HVX_Vector *) p0 = o0;
                    *(HVX_Vector *) p1 = o1;
                }
            }
            return;
        }
    }

    #pragma unroll(4)
    for (uint32_t i = 0; i < nr; i++) {
        float * s = (float *) (src + i * stride);
        hvx_rope_neox_f32_aa(s + n_offs, s + n_offs, ne, theta_cache);
    }
}

static inline HVX_Vector rope_clamp_pack_qf32_shuff(HVX_Vector q0, HVX_Vector q1, HVX_Vector hf_min, HVX_Vector hf_max) {
    HVX_Vector vh = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
    return Q6_Vhf_vmax_VhfVhf(hf_min, Q6_Vhf_vmin_VhfVhf(hf_max, vh));
}

static inline HVX_Vector rope_clamp_pack_qf32(HVX_Vector q0, HVX_Vector q1, HVX_Vector hf_min, HVX_Vector hf_max) {
    return Q6_Vh_vdeal_Vh(rope_clamp_pack_qf32_shuff(q0, q1, hf_min, hf_max));
}

static __attribute__((noinline)) void hvx_rope_neox_f16_aa(_Float16 * restrict dst, const _Float16 * restrict src0, uint32_t ne, const float * restrict theta_cache) {
    const uint32_t he   = ne / 2;
    const uint32_t nvec = he / 64;
    const uint32_t nloe = he % 64;

    const HVX_Vector * vt = (const HVX_Vector *) theta_cache;

    const HVX_Vector hf_max = Q6_Vh_vsplat_R(0x7bff);
    const HVX_Vector hf_min = Q6_Vh_vsplat_R(0xfbff);
#if __HVX_ARCH__ < 79
    const HVX_Vector one_hf = hvx_vec_splat_f16(1.0f);
    const HVX_Vector zero   = Q6_V_vzero();
#endif

    if (nloe == 0) {
        const HVX_Vector * vs = (const HVX_Vector *) src0;
        HVX_Vector * vd       = (HVX_Vector *) dst;
        for (uint32_t i = 0; i < nvec; i++) {
            HVX_Vector v0 = vs[i];
            HVX_Vector v1 = vs[nvec + i];
            HVX_Vector q0_lo, q1_lo, q0_hi, q1_hi;
#if __HVX_ARCH__ < 79
            HVX_VectorPair vp0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v0), one_hf);
            HVX_VectorPair vp1 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v1), one_hf);

            HVX_Vector vcos0_qf = Q6_Vqf32_vadd_VsfVsf(vt[i * 4 + 0], zero);
            HVX_Vector vsin0_qf = Q6_Vqf32_vadd_VsfVsf(vt[i * 4 + 1], zero);
            HVX_Vector vcos1_qf = Q6_Vqf32_vadd_VsfVsf(vt[i * 4 + 2], zero);
            HVX_Vector vsin1_qf = Q6_Vqf32_vadd_VsfVsf(vt[i * 4 + 3], zero);

            hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(vp0), Q6_V_lo_W(vp1), vcos0_qf, vsin0_qf, &q0_lo, &q1_lo);
            hvx_rope_neox_mul_qf32_q(Q6_V_hi_W(vp0), Q6_V_hi_W(vp1), vcos1_qf, vsin1_qf, &q0_hi, &q1_hi);
#else
            HVX_VectorPair vp0 = hvx_vec_f16_to_f32(v0);
            HVX_VectorPair vp1 = hvx_vec_f16_to_f32(v1);

            hvx_rope_neox_mul_q(Q6_V_lo_W(vp0), Q6_V_lo_W(vp1), vt[i * 4 + 0], vt[i * 4 + 1], &q0_lo, &q1_lo);
            hvx_rope_neox_mul_q(Q6_V_hi_W(vp0), Q6_V_hi_W(vp1), vt[i * 4 + 2], vt[i * 4 + 3], &q0_hi, &q1_hi);
#endif
            vd[i]        = rope_clamp_pack_qf32(q0_lo, q0_hi, hf_min, hf_max);
            vd[nvec + i] = rope_clamp_pack_qf32(q1_lo, q1_hi, hf_min, hf_max);
        }
        return;
    }

    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector v0 = ((const HVX_Vector *) src0)[i];
        HVX_Vector v1 = hvx_vmemu(src0 + he + i * 64);
        HVX_Vector q0_lo, q1_lo, q0_hi, q1_hi;
#if __HVX_ARCH__ < 79
        HVX_VectorPair vp0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v0), one_hf);
        HVX_VectorPair vp1 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v1), one_hf);

        HVX_Vector vcos0_qf = Q6_Vqf32_vadd_VsfVsf(vt[i * 4 + 0], zero);
        HVX_Vector vsin0_qf = Q6_Vqf32_vadd_VsfVsf(vt[i * 4 + 1], zero);
        HVX_Vector vcos1_qf = Q6_Vqf32_vadd_VsfVsf(vt[i * 4 + 2], zero);
        HVX_Vector vsin1_qf = Q6_Vqf32_vadd_VsfVsf(vt[i * 4 + 3], zero);

        hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(vp0), Q6_V_lo_W(vp1), vcos0_qf, vsin0_qf, &q0_lo, &q1_lo);
        hvx_rope_neox_mul_qf32_q(Q6_V_hi_W(vp0), Q6_V_hi_W(vp1), vcos1_qf, vsin1_qf, &q0_hi, &q1_hi);
#else
        HVX_VectorPair vp0 = hvx_vec_f16_to_f32(v0);
        HVX_VectorPair vp1 = hvx_vec_f16_to_f32(v1);

        hvx_rope_neox_mul_q(Q6_V_lo_W(vp0), Q6_V_lo_W(vp1), vt[i * 4 + 0], vt[i * 4 + 1], &q0_lo, &q1_lo);
        hvx_rope_neox_mul_q(Q6_V_hi_W(vp0), Q6_V_hi_W(vp1), vt[i * 4 + 2], vt[i * 4 + 3], &q0_hi, &q1_hi);
#endif
        ((HVX_Vector *) dst)[i]      = rope_clamp_pack_qf32(q0_lo, q0_hi, hf_min, hf_max);
        hvx_vmemu(dst + he + i * 64) = rope_clamp_pack_qf32(q1_lo, q1_hi, hf_min, hf_max);
    }

    if (nloe > 0) {
        HVX_Vector v0 = ((const HVX_Vector *) src0)[nvec];
        HVX_Vector v1 = hvx_vmemu(src0 + he + nvec * 64);
        HVX_Vector q0_lo, q1_lo, q0_hi, q1_hi;
#if __HVX_ARCH__ < 79
        HVX_VectorPair vp0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v0), one_hf);
        HVX_VectorPair vp1 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v1), one_hf);

        HVX_Vector vcos0_qf = Q6_Vqf32_vadd_VsfVsf(vt[nvec * 4 + 0], zero);
        HVX_Vector vsin0_qf = Q6_Vqf32_vadd_VsfVsf(vt[nvec * 4 + 1], zero);

        hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(vp0), Q6_V_lo_W(vp1), vcos0_qf, vsin0_qf, &q0_lo, &q1_lo);
        q0_hi = q0_lo;
        q1_hi = q1_lo;
        if (nloe > 32) {
            HVX_Vector vcos1_qf = Q6_Vqf32_vadd_VsfVsf(vt[nvec * 4 + 2], zero);
            HVX_Vector vsin1_qf = Q6_Vqf32_vadd_VsfVsf(vt[nvec * 4 + 3], zero);
            hvx_rope_neox_mul_qf32_q(Q6_V_hi_W(vp0), Q6_V_hi_W(vp1), vcos1_qf, vsin1_qf, &q0_hi, &q1_hi);
        }
#else
        HVX_VectorPair vp0 = hvx_vec_f16_to_f32(v0);
        HVX_VectorPair vp1 = hvx_vec_f16_to_f32(v1);

        hvx_rope_neox_mul_q(Q6_V_lo_W(vp0), Q6_V_lo_W(vp1), vt[nvec * 4 + 0], vt[nvec * 4 + 1], &q0_lo, &q1_lo);
        q0_hi = q0_lo;
        q1_hi = q1_lo;
        if (nloe > 32) {
            hvx_rope_neox_mul_q(Q6_V_hi_W(vp0), Q6_V_hi_W(vp1), vt[nvec * 4 + 2], vt[nvec * 4 + 3], &q0_hi, &q1_hi);
        }
#endif
        HVX_Vector vout0 = rope_clamp_pack_qf32(q0_lo, q0_hi, hf_min, hf_max);
        HVX_Vector vout1 = rope_clamp_pack_qf32(q1_lo, q1_hi, hf_min, hf_max);

        hvx_vec_store_a(dst + nvec * 64,      nloe * sizeof(_Float16), vout0);
        hvx_vec_store_u(dst + he + nvec * 64, nloe * sizeof(_Float16), vout1);
    }
}

static __attribute__((noinline)) void hvx_rope_f16_aa(_Float16 * restrict dst, const _Float16 * restrict src0, uint32_t ne, const float * restrict theta_cache) {
    const uint32_t nvec = ne / 64;
    const uint32_t nloe = ne % 64;

    const HVX_Vector * vs = (const HVX_Vector *) src0;
    HVX_Vector * vd       = (HVX_Vector *) dst;
    const HVX_Vector * vt = (const HVX_Vector *) theta_cache;

    const HVX_Vector hf_max = Q6_Vh_vsplat_R(0x7bff);
    const HVX_Vector hf_min = Q6_Vh_vsplat_R(0xfbff);
#if __HVX_ARCH__ < 79
    const HVX_Vector one_hf = hvx_vec_splat_f16(1.0f);
    const HVX_Vector zero   = Q6_V_vzero();
#endif

    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector q0, q1;
#if __HVX_ARCH__ < 79
        HVX_VectorPair vx0_x1 = Q6_Wqf32_vmpy_VhfVhf(vs[i], one_hf);
        HVX_Vector vcos_qf = Q6_Vqf32_vadd_VsfVsf(vt[i * 2 + 0], zero);
        HVX_Vector vsin_qf = Q6_Vqf32_vadd_VsfVsf(vt[i * 2 + 1], zero);
        hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(vx0_x1), Q6_V_hi_W(vx0_x1), vcos_qf, vsin_qf, &q0, &q1);
#else
        HVX_VectorPair vx0_x1 = hvx_vec_f16_to_f32_shuff(vs[i]);
        hvx_rope_neox_mul_q(Q6_V_lo_W(vx0_x1), Q6_V_hi_W(vx0_x1), vt[i * 2 + 0], vt[i * 2 + 1], &q0, &q1);
#endif
        vd[i] = rope_clamp_pack_qf32_shuff(q0, q1, hf_min, hf_max);
    }

    if (nloe > 0) {
        HVX_Vector q0, q1;
#if __HVX_ARCH__ < 79
        HVX_VectorPair vx0_x1 = Q6_Wqf32_vmpy_VhfVhf(vs[nvec], one_hf);
        HVX_Vector vcos_qf = Q6_Vqf32_vadd_VsfVsf(vt[nvec * 2 + 0], zero);
        HVX_Vector vsin_qf = Q6_Vqf32_vadd_VsfVsf(vt[nvec * 2 + 1], zero);
        hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(vx0_x1), Q6_V_hi_W(vx0_x1), vcos_qf, vsin_qf, &q0, &q1);
#else
        HVX_VectorPair vx0_x1 = hvx_vec_f16_to_f32_shuff(vs[nvec]);
        hvx_rope_neox_mul_q(Q6_V_lo_W(vx0_x1), Q6_V_hi_W(vx0_x1), vt[nvec * 2 + 0], vt[nvec * 2 + 1], &q0, &q1);
#endif
        HVX_Vector vout = rope_clamp_pack_qf32_shuff(q0, q1, hf_min, hf_max);
        hvx_vec_store_a(dst + nvec * 64, nloe * sizeof(_Float16), vout);
    }
}

static __attribute__((noinline)) void hvx_rope_neox_f16(_Float16 * restrict dst, const _Float16 * restrict src0, uint32_t ne, const float * restrict theta_cache) {
    const uint32_t he   = ne / 2;
    const uint32_t nvec = he / 64;
    const uint32_t nloe = he % 64;

    const HVX_Vector * vt = (const HVX_Vector *) theta_cache;

    const HVX_Vector hf_max = Q6_Vh_vsplat_R(0x7bff);
    const HVX_Vector hf_min = Q6_Vh_vsplat_R(0xfbff);

    for (uint32_t i = 0; i < nvec; i++) {
        HVX_VectorPair vp0 = hvx_vec_f16_to_f32(hvx_vmemu(src0 + i * 64));
        HVX_VectorPair vp1 = hvx_vec_f16_to_f32(hvx_vmemu(src0 + he + i * 64));

        HVX_Vector q0_lo, q1_lo, q0_hi, q1_hi;
        hvx_rope_neox_mul_q(Q6_V_lo_W(vp0), Q6_V_lo_W(vp1), vt[i * 4 + 0], vt[i * 4 + 1], &q0_lo, &q1_lo);
        hvx_rope_neox_mul_q(Q6_V_hi_W(vp0), Q6_V_hi_W(vp1), vt[i * 4 + 2], vt[i * 4 + 3], &q0_hi, &q1_hi);

        hvx_vmemu(dst + i * 64)      = rope_clamp_pack_qf32(q0_lo, q0_hi, hf_min, hf_max);
        hvx_vmemu(dst + he + i * 64) = rope_clamp_pack_qf32(q1_lo, q1_hi, hf_min, hf_max);
    }

    if (nloe > 0) {
        HVX_VectorPair vp0 = hvx_vec_f16_to_f32(hvx_vmemu(src0 + nvec * 64));
        HVX_VectorPair vp1 = hvx_vec_f16_to_f32(hvx_vmemu(src0 + he + nvec * 64));

        HVX_Vector q0_lo, q1_lo;
        hvx_rope_neox_mul_q(Q6_V_lo_W(vp0), Q6_V_lo_W(vp1), vt[nvec * 4 + 0], vt[nvec * 4 + 1], &q0_lo, &q1_lo);

        HVX_Vector q0_hi = q0_lo;
        HVX_Vector q1_hi = q1_lo;
        if (nloe > 32) {
            hvx_rope_neox_mul_q(Q6_V_hi_W(vp0), Q6_V_hi_W(vp1), vt[nvec * 4 + 2], vt[nvec * 4 + 3], &q0_hi, &q1_hi);
        }

        HVX_Vector vout0 = rope_clamp_pack_qf32(q0_lo, q0_hi, hf_min, hf_max);
        HVX_Vector vout1 = rope_clamp_pack_qf32(q1_lo, q1_hi, hf_min, hf_max);

        hvx_vec_store_u(dst + nvec * 64,      nloe * sizeof(_Float16), vout0);
        hvx_vec_store_u(dst + he + nvec * 64, nloe * sizeof(_Float16), vout1);
    }
}

static __attribute__((noinline)) void hvx_rope_f16(_Float16 * restrict dst, const _Float16 * restrict src0, uint32_t ne, const float * restrict theta_cache) {
    const uint32_t nvec = ne / 64;
    const uint32_t nloe = ne % 64;

    const HVX_Vector * vt = (const HVX_Vector *) theta_cache;

    const HVX_Vector hf_max = Q6_Vh_vsplat_R(0x7bff);
    const HVX_Vector hf_min = Q6_Vh_vsplat_R(0xfbff);

    for (uint32_t i = 0; i < nvec; i++) {
        HVX_VectorPair vx0_x1 = hvx_vec_f16_to_f32_shuff(hvx_vmemu(src0 + i * 64));

        HVX_Vector q0, q1;
        hvx_rope_neox_mul_q(Q6_V_lo_W(vx0_x1), Q6_V_hi_W(vx0_x1), vt[i * 2 + 0], vt[i * 2 + 1], &q0, &q1);

        hvx_vmemu(dst + i * 64) = rope_clamp_pack_qf32_shuff(q0, q1, hf_min, hf_max);
    }

    if (nloe > 0) {
        HVX_VectorPair vx0_x1 = hvx_vec_f16_to_f32_shuff(hvx_vmemu(src0 + nvec * 64));

        HVX_Vector q0, q1;
        hvx_rope_neox_mul_q(Q6_V_lo_W(vx0_x1), Q6_V_hi_W(vx0_x1), vt[nvec * 2 + 0], vt[nvec * 2 + 1], &q0, &q1);

        HVX_Vector vout = rope_clamp_pack_qf32_shuff(q0, q1, hf_min, hf_max);
        hvx_vec_store_u(dst + nvec * 64, nloe * sizeof(_Float16), vout);
    }
}

static __attribute__((noinline)) void rope_basic_f16_aa_inplace(const struct htp_rope_context * rctx, uint8_t * src,
                   uint32_t nr, const float * restrict theta_cache) {
    const uint32_t n_offs = rctx->n_offs;
    const uint32_t ne     = (uint32_t) rctx->n_dims;
    const size_t   stride = rctx->src0_row_size_aligned;
    const HVX_Vector * vt = (const HVX_Vector *) theta_cache;

    // Hoist cos/sin across all heads in the block to avoid per-head calls and VTCM reloads
    if (ne == 128) {
        const HVX_Vector hf_max = Q6_Vh_vsplat_R(0x7bff);
        const HVX_Vector hf_min = Q6_Vh_vsplat_R(0xfbff);
        const HVX_Vector one_hf = Q6_Vh_vsplat_R(0x3c00);
        const HVX_Vector vcos0  = hvx_vec_f32_to_qf32(vt[0]);
        const HVX_Vector vsin0  = hvx_vec_f32_to_qf32(vt[1]);
        const HVX_Vector vcos1  = hvx_vec_f32_to_qf32(vt[2]);
        const HVX_Vector vsin1  = hvx_vec_f32_to_qf32(vt[3]);
        uint32_t i = 0;
        for (; i + 1u < nr; i += 2u) {
            HVX_Vector * vp_a = (HVX_Vector *) ((_Float16 *) (src + i * stride) + n_offs);
            HVX_Vector * vp_b = (HVX_Vector *) ((_Float16 *) (src + (i + 1u) * stride) + n_offs);
            HVX_VectorPair va0 = Q6_Wqf32_vmpy_VhfVhf(vp_a[0], one_hf);
            HVX_VectorPair va1 = Q6_Wqf32_vmpy_VhfVhf(vp_a[1], one_hf);
            HVX_VectorPair vb0 = Q6_Wqf32_vmpy_VhfVhf(vp_b[0], one_hf);
            HVX_VectorPair vb1 = Q6_Wqf32_vmpy_VhfVhf(vp_b[1], one_hf);
            HVX_Vector qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3;
            hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(va0), Q6_V_hi_W(va0), vcos0, vsin0, &qa0, &qa1);
            hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(vb0), Q6_V_hi_W(vb0), vcos0, vsin0, &qb0, &qb1);
            hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(va1), Q6_V_hi_W(va1), vcos1, vsin1, &qa2, &qa3);
            hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(vb1), Q6_V_hi_W(vb1), vcos1, vsin1, &qb2, &qb3);
            vp_a[0] = rope_clamp_pack_qf32_shuff(qa0, qa1, hf_min, hf_max);
            vp_a[1] = rope_clamp_pack_qf32_shuff(qa2, qa3, hf_min, hf_max);
            vp_b[0] = rope_clamp_pack_qf32_shuff(qb0, qb1, hf_min, hf_max);
            vp_b[1] = rope_clamp_pack_qf32_shuff(qb2, qb3, hf_min, hf_max);
        }
        if (i < nr) {
            HVX_Vector * vp = (HVX_Vector *) ((_Float16 *) (src + i * stride) + n_offs);
            HVX_VectorPair vx0 = Q6_Wqf32_vmpy_VhfVhf(vp[0], one_hf);
            HVX_VectorPair vx1 = Q6_Wqf32_vmpy_VhfVhf(vp[1], one_hf);
            HVX_Vector q0, q1, q2, q3;
            hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(vx0), Q6_V_hi_W(vx0), vcos0, vsin0, &q0, &q1);
            hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(vx1), Q6_V_hi_W(vx1), vcos1, vsin1, &q2, &q3);
            vp[0] = rope_clamp_pack_qf32_shuff(q0, q1, hf_min, hf_max);
            vp[1] = rope_clamp_pack_qf32_shuff(q2, q3, hf_min, hf_max);
        }
        return;
    }

    if ((ne & 63u) == 0 && ne > 0) {
        const uint32_t nvec     = ne / 64;
        const HVX_Vector hf_max = Q6_Vh_vsplat_R(0x7bff);
        const HVX_Vector hf_min = Q6_Vh_vsplat_R(0xfbff);
        const HVX_Vector one_hf = Q6_Vh_vsplat_R(0x3c00);

        for (uint32_t b = 0; b < nvec; b++) {
            const HVX_Vector vcos = hvx_vec_f32_to_qf32(vt[b * 2 + 0]);
            const HVX_Vector vsin = hvx_vec_f32_to_qf32(vt[b * 2 + 1]);
            for (uint32_t i = 0; i < nr; i++) {
                HVX_Vector * vp = (HVX_Vector *) ((_Float16 *) (src + i * stride) + n_offs) + b;
                HVX_VectorPair vx = Q6_Wqf32_vmpy_VhfVhf(*vp, one_hf);
                HVX_Vector q0, q1;
                hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(vx), Q6_V_hi_W(vx), vcos, vsin, &q0, &q1);
                *vp = rope_clamp_pack_qf32_shuff(q0, q1, hf_min, hf_max);
            }
        }
        return;
    }

    #pragma unroll(4)
    for (uint32_t i = 0; i < nr; i++) {
        _Float16 * s = (_Float16 *) (src + i * stride);
        hvx_rope_f16_aa(s + n_offs, s + n_offs, ne, theta_cache);
    }
}

static __attribute__((noinline)) void rope_basic_f16_ua_inplace(const struct htp_rope_context * rctx, uint8_t * src,
                   uint32_t nr, const float * restrict theta_cache) {
    const uint32_t n_offs = rctx->n_offs;
    for (uint32_t i = 0; i < nr; i++) {
        _Float16 * s = (_Float16 *) (src + i * rctx->src0_row_size_aligned);
        hvx_rope_f16(s + n_offs, s + n_offs, rctx->n_dims, theta_cache);
    }
}

static __attribute__((noinline)) void rope_neox_f16_aa_inplace(const struct htp_rope_context * rctx, uint8_t * src,
                   uint32_t nr, const float * restrict theta_cache) {
    const uint32_t n_offs = rctx->n_offs;
    const uint32_t ne     = rctx->ne_rot;
    const size_t   stride = rctx->src0_row_size_aligned;
    const HVX_Vector * vt = (const HVX_Vector *) theta_cache;

    if (ne == 128) {
        const HVX_Vector hf_max = Q6_Vh_vsplat_R(0x7bff);
        const HVX_Vector hf_min = Q6_Vh_vsplat_R(0xfbff);
        const HVX_Vector one_hf = Q6_Vh_vsplat_R(0x3c00);
        // Pre-deinterleave cos/sin to match raw Wqf32_vmpy even/odd lanes and skip per-head vshuff/vdeal.
        const HVX_VectorPair vcos_eo = Q6_W_vdeal_VVR(vt[2], vt[0], -4);
        const HVX_VectorPair vsin_eo = Q6_W_vdeal_VVR(vt[3], vt[1], -4);
        const HVX_Vector vcos_e = hvx_vec_f32_to_qf32(Q6_V_lo_W(vcos_eo));
        const HVX_Vector vcos_o = hvx_vec_f32_to_qf32(Q6_V_hi_W(vcos_eo));
        const HVX_Vector vsin_e = hvx_vec_f32_to_qf32(Q6_V_lo_W(vsin_eo));
        const HVX_Vector vsin_o = hvx_vec_f32_to_qf32(Q6_V_hi_W(vsin_eo));
        uint32_t i = 0;
        for (; i + 1u < nr; i += 2u) {
            HVX_Vector * vp_a = (HVX_Vector *) ((_Float16 *) (src + i * stride) + n_offs);
            HVX_Vector * vp_b = (HVX_Vector *) ((_Float16 *) (src + (i + 1u) * stride) + n_offs);
            HVX_Vector a0 = vp_a[0], a1 = vp_a[1];
            HVX_Vector b0 = vp_b[0], b1 = vp_b[1];
            HVX_VectorPair va0 = Q6_Wqf32_vmpy_VhfVhf(a0, one_hf);
            HVX_VectorPair va1 = Q6_Wqf32_vmpy_VhfVhf(a1, one_hf);
            HVX_VectorPair vb0 = Q6_Wqf32_vmpy_VhfVhf(b0, one_hf);
            HVX_VectorPair vb1 = Q6_Wqf32_vmpy_VhfVhf(b1, one_hf);
            HVX_Vector qa0_e, qa1_e, qa0_o, qa1_o;
            HVX_Vector qb0_e, qb1_e, qb0_o, qb1_o;
            hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(va0), Q6_V_lo_W(va1), vcos_e, vsin_e, &qa0_e, &qa1_e);
            hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(vb0), Q6_V_lo_W(vb1), vcos_e, vsin_e, &qb0_e, &qb1_e);
            hvx_rope_neox_mul_qf32_q(Q6_V_hi_W(va0), Q6_V_hi_W(va1), vcos_o, vsin_o, &qa0_o, &qa1_o);
            hvx_rope_neox_mul_qf32_q(Q6_V_hi_W(vb0), Q6_V_hi_W(vb1), vcos_o, vsin_o, &qb0_o, &qb1_o);
            vp_a[0] = rope_clamp_pack_qf32_shuff(qa0_e, qa0_o, hf_min, hf_max);
            vp_a[1] = rope_clamp_pack_qf32_shuff(qa1_e, qa1_o, hf_min, hf_max);
            vp_b[0] = rope_clamp_pack_qf32_shuff(qb0_e, qb0_o, hf_min, hf_max);
            vp_b[1] = rope_clamp_pack_qf32_shuff(qb1_e, qb1_o, hf_min, hf_max);
        }
        if (i < nr) {
            HVX_Vector * vp = (HVX_Vector *) ((_Float16 *) (src + i * stride) + n_offs);
            HVX_VectorPair vp0 = Q6_Wqf32_vmpy_VhfVhf(vp[0], one_hf);
            HVX_VectorPair vp1 = Q6_Wqf32_vmpy_VhfVhf(vp[1], one_hf);
            HVX_Vector q0_e, q1_e, q0_o, q1_o;
            hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(vp0), Q6_V_lo_W(vp1), vcos_e, vsin_e, &q0_e, &q1_e);
            hvx_rope_neox_mul_qf32_q(Q6_V_hi_W(vp0), Q6_V_hi_W(vp1), vcos_o, vsin_o, &q0_o, &q1_o);
            vp[0] = rope_clamp_pack_qf32_shuff(q0_e, q0_o, hf_min, hf_max);
            vp[1] = rope_clamp_pack_qf32_shuff(q1_e, q1_o, hf_min, hf_max);
        }
        return;
    }

    if (ne == 64) {
        const HVX_Vector hf_max = Q6_Vh_vsplat_R(0x7bff);
        const HVX_Vector hf_min = Q6_Vh_vsplat_R(0xfbff);
        const HVX_Vector one_hf = Q6_Vh_vsplat_R(0x3c00);
        const HVX_Vector vcos0  = hvx_vec_f32_to_qf32(vt[0]);
        const HVX_Vector vsin0  = hvx_vec_f32_to_qf32(vt[1]);
#if __HVX_ARCH__ < 85
        uint32_t i = 0;
        for (; i + 1u < nr; i += 2u) {
            HVX_Vector * vp_a = (HVX_Vector *) ((_Float16 *) (src + i * stride) + n_offs);
            HVX_Vector * vp_b = (HVX_Vector *) ((_Float16 *) (src + (i + 1u) * stride) + n_offs);
            HVX_VectorPair va = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(*vp_a), one_hf);
            HVX_VectorPair vb = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(*vp_b), one_hf);
            HVX_Vector qa0, qa1, qb0, qb1;
            hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(va), Q6_V_hi_W(va), vcos0, vsin0, &qa0, &qa1);
            hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(vb), Q6_V_hi_W(vb), vcos0, vsin0, &qb0, &qb1);
            *vp_a = rope_clamp_pack_qf32(qa0, qa1, hf_min, hf_max);
            *vp_b = rope_clamp_pack_qf32(qb0, qb1, hf_min, hf_max);
        }
        if (i < nr) {
            HVX_Vector * vp = (HVX_Vector *) ((_Float16 *) (src + i * stride) + n_offs);
            HVX_VectorPair vp0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(*vp), one_hf);
            HVX_Vector q0, q1;
            hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(vp0), Q6_V_hi_W(vp0), vcos0, vsin0, &q0, &q1);
            *vp = rope_clamp_pack_qf32(q0, q1, hf_min, hf_max);
        }
#else
        for (uint32_t i = 0; i < nr; i++) {
            HVX_Vector * vp = (HVX_Vector *) ((_Float16 *) (src + i * stride) + n_offs);
            HVX_VectorPair vp0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(*vp), one_hf);
            HVX_Vector q0, q1;
            hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(vp0), Q6_V_hi_W(vp0), vcos0, vsin0, &q0, &q1);
            *vp = rope_clamp_pack_qf32(q0, q1, hf_min, hf_max);
        }
#endif
        return;
    }

    if ((ne & 127u) == 0 && ne > 0) {
        if (nr == 0) {
            return;
        }
        const uint32_t nvec     = ne / 128;
        const size_t   half_off = (size_t) nvec * 128u;
        const size_t   off_b    = (size_t) n_offs * sizeof(_Float16);
        const HVX_Vector hf_max = Q6_Vh_vsplat_R(0x7bff);
        const HVX_Vector hf_min = Q6_Vh_vsplat_R(0xfbff);
        const HVX_Vector one_hf = Q6_Vh_vsplat_R(0x3c00);

        for (uint32_t b = 0; b < nvec; b++) {
            const HVX_VectorPair vcos_eo = Q6_W_vdeal_VVR(vt[b * 4 + 2], vt[b * 4 + 0], -4);
            const HVX_VectorPair vsin_eo = Q6_W_vdeal_VVR(vt[b * 4 + 3], vt[b * 4 + 1], -4);
            const HVX_Vector vcos_e = hvx_vec_f32_to_qf32(Q6_V_lo_W(vcos_eo));
            const HVX_Vector vcos_o = hvx_vec_f32_to_qf32(Q6_V_hi_W(vcos_eo));
            const HVX_Vector vsin_e = hvx_vec_f32_to_qf32(Q6_V_lo_W(vsin_eo));
            const HVX_Vector vsin_o = hvx_vec_f32_to_qf32(Q6_V_hi_W(vsin_eo));
            uint8_t * p0 = src + off_b + (size_t) b * 128u;
            uint8_t * p1 = p0 + half_off;
            HVX_Vector a0 = *(const HVX_Vector *) p0;
            HVX_Vector a1 = *(const HVX_Vector *) p1;
            for (uint32_t i = 0; i + 1u < nr; i++) {
                HVX_Vector n0 = *(const HVX_Vector *) (p0 + stride);
                HVX_Vector n1 = *(const HVX_Vector *) (p1 + stride);
                HVX_VectorPair vp0 = Q6_Wqf32_vmpy_VhfVhf(a0, one_hf);
                HVX_VectorPair vp1 = Q6_Wqf32_vmpy_VhfVhf(a1, one_hf);
                HVX_Vector q0_e, q1_e, q0_o, q1_o;
                hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(vp0), Q6_V_lo_W(vp1), vcos_e, vsin_e, &q0_e, &q1_e);
                hvx_rope_neox_mul_qf32_q(Q6_V_hi_W(vp0), Q6_V_hi_W(vp1), vcos_o, vsin_o, &q0_o, &q1_o);
                *(HVX_Vector *) p0 = rope_clamp_pack_qf32_shuff(q0_e, q0_o, hf_min, hf_max);
                *(HVX_Vector *) p1 = rope_clamp_pack_qf32_shuff(q1_e, q1_o, hf_min, hf_max);
                p0 += stride;
                p1 += stride;
                a0 = n0;
                a1 = n1;
            }
            HVX_VectorPair vp0 = Q6_Wqf32_vmpy_VhfVhf(a0, one_hf);
            HVX_VectorPair vp1 = Q6_Wqf32_vmpy_VhfVhf(a1, one_hf);
            HVX_Vector q0_e, q1_e, q0_o, q1_o;
            hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(vp0), Q6_V_lo_W(vp1), vcos_e, vsin_e, &q0_e, &q1_e);
            hvx_rope_neox_mul_qf32_q(Q6_V_hi_W(vp0), Q6_V_hi_W(vp1), vcos_o, vsin_o, &q0_o, &q1_o);
            *(HVX_Vector *) p0 = rope_clamp_pack_qf32_shuff(q0_e, q0_o, hf_min, hf_max);
            *(HVX_Vector *) p1 = rope_clamp_pack_qf32_shuff(q1_e, q1_o, hf_min, hf_max);
        }
        return;
    }

    #pragma unroll(4)
    for (uint32_t i = 0; i < nr; i++) {
        _Float16 * s = (_Float16 *) (src + i * stride);
        hvx_rope_neox_f16_aa(s + n_offs, s + n_offs, ne, theta_cache);
    }
}

static __attribute__((noinline)) void rope_neox_f16_ua_inplace(const struct htp_rope_context * rctx, uint8_t * src,
                   uint32_t nr, const float * restrict theta_cache) {
    const uint32_t n_offs = rctx->n_offs;
    const uint32_t ne     = rctx->ne_rot;
    for (uint32_t i = 0; i < nr; i++) {
        _Float16 * s = (_Float16 *) (src + i * rctx->src0_row_size_aligned);
        hvx_rope_neox_f16(s + n_offs, s + n_offs, ne, theta_cache);
    }
}

// Fuse register-resident trig recurrence across consecutive tokens for low-head-count F16 NEOX (e.g. GQA K).
static __attribute__((noinline)) void rope_neox_f16_aa_run_rec(const struct htp_rope_context * rctx, uint8_t * restrict src,
                                                               uint32_t ntok, uint32_t ne1, float * restrict theta_cache) {
    const uint32_t     ne     = rctx->ne_rot;
    const size_t       stride = rctx->src0_row_size_aligned;
    const size_t       tstep  = (size_t) ne1 * stride;
    HVX_Vector *       vt     = (HVX_Vector *) theta_cache;
    const HVX_Vector * vs     = (const HVX_Vector *) rctx->step_cs;
    const HVX_Vector   hf_max = Q6_Vh_vsplat_R(0x7bff);
    const HVX_Vector   hf_min = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector   one_hf = Q6_Vh_vsplat_R(0x3c00);

    if (ne == 64u) {
        HVX_Vector       c_sf  = vt[0];
        HVX_Vector       s_sf  = vt[1];
        const HVX_Vector dc_sf = vs[0];
        const HVX_Vector ds_sf = vs[1];
        uint8_t * row_p = src;
        for (uint32_t t = 0; t < ntok; t++) {
            const HVX_Vector vc   = hvx_vec_f32_to_qf32(c_sf);
            const HVX_Vector vs_v = hvx_vec_f32_to_qf32(s_sf);
            if (ne1 == 2u) {
                HVX_Vector * vp_a = (HVX_Vector *) row_p;
                HVX_Vector * vp_b = (HVX_Vector *) (row_p + stride);
                HVX_VectorPair va = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(*vp_a), one_hf);
                HVX_VectorPair vb = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(*vp_b), one_hf);
                HVX_Vector qa0, qa1, qb0, qb1;
                hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(va), Q6_V_hi_W(va), vc, vs_v, &qa0, &qa1);
                hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(vb), Q6_V_hi_W(vb), vc, vs_v, &qb0, &qb1);
                *vp_a = rope_clamp_pack_qf32(qa0, qa1, hf_min, hf_max);
                *vp_b = rope_clamp_pack_qf32(qb0, qb1, hf_min, hf_max);
            } else {
                for (uint32_t h = 0; h < ne1; h++) {
                    HVX_Vector * vp = (HVX_Vector *) (row_p + h * stride);
                    HVX_VectorPair vp0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(*vp), one_hf);
                    HVX_Vector q0, q1;
                    hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(vp0), Q6_V_hi_W(vp0), vc, vs_v, &q0, &q1);
                    *vp = rope_clamp_pack_qf32(q0, q1, hf_min, hf_max);
                }
            }
            row_p += tstep;
            if (t + 1u < ntok) {
                HVX_Vector nc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(c_sf, dc_sf), Q6_Vqf32_vmpy_VsfVsf(s_sf, ds_sf)));
                HVX_Vector ns = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(s_sf, dc_sf), Q6_Vqf32_vmpy_VsfVsf(c_sf, ds_sf)));
                c_sf = nc;
                s_sf = ns;
            }
        }
        vt[0] = c_sf;
        vt[1] = s_sf;
        return;
    }

    const uint32_t nvec     = ne / 128u;
    const size_t   half_off = (size_t) nvec * 128u;
    for (uint32_t b = 0; b < nvec; b++) {
        HVX_VectorPair c_eo  = Q6_W_vdeal_VVR(vt[b * 4 + 2], vt[b * 4 + 0], -4);
        HVX_VectorPair s_eo  = Q6_W_vdeal_VVR(vt[b * 4 + 3], vt[b * 4 + 1], -4);
        HVX_VectorPair dc_eo = Q6_W_vdeal_VVR(vs[b * 4 + 2], vs[b * 4 + 0], -4);
        HVX_VectorPair ds_eo = Q6_W_vdeal_VVR(vs[b * 4 + 3], vs[b * 4 + 1], -4);
        HVX_Vector c_e = Q6_V_lo_W(c_eo);
        HVX_Vector c_o = Q6_V_hi_W(c_eo);
        HVX_Vector s_e = Q6_V_lo_W(s_eo);
        HVX_Vector s_o = Q6_V_hi_W(s_eo);
        const HVX_Vector dc_e = Q6_V_lo_W(dc_eo);
        const HVX_Vector dc_o = Q6_V_hi_W(dc_eo);
        const HVX_Vector ds_e = Q6_V_lo_W(ds_eo);
        const HVX_Vector ds_o = Q6_V_hi_W(ds_eo);
        uint8_t * p0 = src + (size_t) b * 128u;
        uint8_t * p1 = p0 + half_off;
        for (uint32_t t = 0; t < ntok; t++) {
            const HVX_Vector vc_e = hvx_vec_f32_to_qf32(c_e);
            const HVX_Vector vc_o = hvx_vec_f32_to_qf32(c_o);
            const HVX_Vector vs_e = hvx_vec_f32_to_qf32(s_e);
            const HVX_Vector vs_o = hvx_vec_f32_to_qf32(s_o);
            if (ne1 == 2u) {
                HVX_VectorPair va0 = Q6_Wqf32_vmpy_VhfVhf(*(const HVX_Vector *) p0, one_hf);
                HVX_VectorPair va1 = Q6_Wqf32_vmpy_VhfVhf(*(const HVX_Vector *) p1, one_hf);
                HVX_VectorPair vb0 = Q6_Wqf32_vmpy_VhfVhf(*(const HVX_Vector *) (p0 + stride), one_hf);
                HVX_VectorPair vb1 = Q6_Wqf32_vmpy_VhfVhf(*(const HVX_Vector *) (p1 + stride), one_hf);
                HVX_Vector qa0_e, qa1_e, qa0_o, qa1_o;
                HVX_Vector qb0_e, qb1_e, qb0_o, qb1_o;
                hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(va0), Q6_V_lo_W(va1), vc_e, vs_e, &qa0_e, &qa1_e);
                hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(vb0), Q6_V_lo_W(vb1), vc_e, vs_e, &qb0_e, &qb1_e);
                hvx_rope_neox_mul_qf32_q(Q6_V_hi_W(va0), Q6_V_hi_W(va1), vc_o, vs_o, &qa0_o, &qa1_o);
                hvx_rope_neox_mul_qf32_q(Q6_V_hi_W(vb0), Q6_V_hi_W(vb1), vc_o, vs_o, &qb0_o, &qb1_o);
                *(HVX_Vector *) p0            = rope_clamp_pack_qf32_shuff(qa0_e, qa0_o, hf_min, hf_max);
                *(HVX_Vector *) p1            = rope_clamp_pack_qf32_shuff(qa1_e, qa1_o, hf_min, hf_max);
                *(HVX_Vector *) (p0 + stride) = rope_clamp_pack_qf32_shuff(qb0_e, qb0_o, hf_min, hf_max);
                *(HVX_Vector *) (p1 + stride) = rope_clamp_pack_qf32_shuff(qb1_e, qb1_o, hf_min, hf_max);
            } else {
                for (uint32_t h = 0; h < ne1; h++) {
                    HVX_VectorPair vp0 = Q6_Wqf32_vmpy_VhfVhf(*(const HVX_Vector *) (p0 + h * stride), one_hf);
                    HVX_VectorPair vp1 = Q6_Wqf32_vmpy_VhfVhf(*(const HVX_Vector *) (p1 + h * stride), one_hf);
                    HVX_Vector q0_e, q1_e, q0_o, q1_o;
                    hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(vp0), Q6_V_lo_W(vp1), vc_e, vs_e, &q0_e, &q1_e);
                    hvx_rope_neox_mul_qf32_q(Q6_V_hi_W(vp0), Q6_V_hi_W(vp1), vc_o, vs_o, &q0_o, &q1_o);
                    *(HVX_Vector *) (p0 + h * stride) = rope_clamp_pack_qf32_shuff(q0_e, q0_o, hf_min, hf_max);
                    *(HVX_Vector *) (p1 + h * stride) = rope_clamp_pack_qf32_shuff(q1_e, q1_o, hf_min, hf_max);
                }
            }
            p0 += tstep;
            p1 += tstep;
            if (t + 1u < ntok) {
                HVX_Vector nc_e = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(c_e, dc_e), Q6_Vqf32_vmpy_VsfVsf(s_e, ds_e)));
                HVX_Vector ns_e = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(s_e, dc_e), Q6_Vqf32_vmpy_VsfVsf(c_e, ds_e)));
                HVX_Vector nc_o = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(c_o, dc_o), Q6_Vqf32_vmpy_VsfVsf(s_o, ds_o)));
                HVX_Vector ns_o = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(s_o, dc_o), Q6_Vqf32_vmpy_VsfVsf(c_o, ds_o)));
                c_e = nc_e;
                s_e = ns_e;
                c_o = nc_o;
                s_o = ns_o;
            }
        }
        HVX_VectorPair c_out = Q6_W_vshuff_VVR(c_o, c_e, -4);
        HVX_VectorPair s_out = Q6_W_vshuff_VVR(s_o, s_e, -4);
        vt[b * 4 + 0] = Q6_V_lo_W(c_out);
        vt[b * 4 + 2] = Q6_V_hi_W(c_out);
        vt[b * 4 + 1] = Q6_V_lo_W(s_out);
        vt[b * 4 + 3] = Q6_V_hi_W(s_out);
    }
}

// Fuse register-resident trig recurrence across consecutive tokens for low-head-count F16 NORMAL (ne=128).
static __attribute__((noinline)) void rope_basic_f16_aa_run_rec_128(const struct htp_rope_context * rctx, uint8_t * restrict src,
                                                                    uint32_t ntok, uint32_t ne1, float * restrict theta_cache) {
    const size_t       stride = rctx->src0_row_size_aligned;
    const size_t       tstep  = (size_t) ne1 * stride;
    HVX_Vector *       vt     = (HVX_Vector *) theta_cache;
    const HVX_Vector * vs     = (const HVX_Vector *) rctx->step_cs;
    const HVX_Vector   hf_max = Q6_Vh_vsplat_R(0x7bff);
    const HVX_Vector   hf_min = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector   one_hf = Q6_Vh_vsplat_R(0x3c00);

    HVX_Vector       c0 = vt[0], s0 = vt[1], c1 = vt[2], s1 = vt[3];
    const HVX_Vector dc0 = vs[0], ds0 = vs[1], dc1 = vs[2], ds1 = vs[3];
    uint8_t * row_p = src;
    for (uint32_t t = 0; t < ntok; t++) {
        const HVX_Vector vc0 = hvx_vec_f32_to_qf32(c0);
        const HVX_Vector vs0 = hvx_vec_f32_to_qf32(s0);
        const HVX_Vector vc1 = hvx_vec_f32_to_qf32(c1);
        const HVX_Vector vs1 = hvx_vec_f32_to_qf32(s1);
        if (ne1 == 2u) {
            HVX_Vector * vp_a = (HVX_Vector *) row_p;
            HVX_Vector * vp_b = (HVX_Vector *) (row_p + stride);
            HVX_VectorPair va0 = Q6_Wqf32_vmpy_VhfVhf(vp_a[0], one_hf);
            HVX_VectorPair va1 = Q6_Wqf32_vmpy_VhfVhf(vp_a[1], one_hf);
            HVX_VectorPair vb0 = Q6_Wqf32_vmpy_VhfVhf(vp_b[0], one_hf);
            HVX_VectorPair vb1 = Q6_Wqf32_vmpy_VhfVhf(vp_b[1], one_hf);
            HVX_Vector qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3;
            hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(va0), Q6_V_hi_W(va0), vc0, vs0, &qa0, &qa1);
            hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(vb0), Q6_V_hi_W(vb0), vc0, vs0, &qb0, &qb1);
            hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(va1), Q6_V_hi_W(va1), vc1, vs1, &qa2, &qa3);
            hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(vb1), Q6_V_hi_W(vb1), vc1, vs1, &qb2, &qb3);
            vp_a[0] = rope_clamp_pack_qf32_shuff(qa0, qa1, hf_min, hf_max);
            vp_a[1] = rope_clamp_pack_qf32_shuff(qa2, qa3, hf_min, hf_max);
            vp_b[0] = rope_clamp_pack_qf32_shuff(qb0, qb1, hf_min, hf_max);
            vp_b[1] = rope_clamp_pack_qf32_shuff(qb2, qb3, hf_min, hf_max);
        } else {
            HVX_Vector * vp = (HVX_Vector *) row_p;
            HVX_VectorPair vx0 = Q6_Wqf32_vmpy_VhfVhf(vp[0], one_hf);
            HVX_VectorPair vx1 = Q6_Wqf32_vmpy_VhfVhf(vp[1], one_hf);
            HVX_Vector q0, q1, q2, q3;
            hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(vx0), Q6_V_hi_W(vx0), vc0, vs0, &q0, &q1);
            hvx_rope_neox_mul_qf32_q(Q6_V_lo_W(vx1), Q6_V_hi_W(vx1), vc1, vs1, &q2, &q3);
            vp[0] = rope_clamp_pack_qf32_shuff(q0, q1, hf_min, hf_max);
            vp[1] = rope_clamp_pack_qf32_shuff(q2, q3, hf_min, hf_max);
        }
        row_p += tstep;
        if (t + 1u < ntok) {
            HVX_Vector nc0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(c0, dc0), Q6_Vqf32_vmpy_VsfVsf(s0, ds0)));
            HVX_Vector ns0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(s0, dc0), Q6_Vqf32_vmpy_VsfVsf(c0, ds0)));
            HVX_Vector nc1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(c1, dc1), Q6_Vqf32_vmpy_VsfVsf(s1, ds1)));
            HVX_Vector ns1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(s1, dc1), Q6_Vqf32_vmpy_VsfVsf(c1, ds1)));
            c0 = nc0; s0 = ns0; c1 = nc1; s1 = ns1;
        }
    }
    vt[0] = c0; vt[1] = s0; vt[2] = c1; vt[3] = s1;
}

static inline bool rope_pos_matches_uniform(const struct htp_rope_context * rctx, uint32_t i2, int32_t expected_pos) {
    const int32_t * pos = rctx->pos_data;
    if ((rctx->mode & HTP_ROPE_TYPE_MROPE) == 0) {
        return pos[i2] == expected_pos;
    }
    const uint32_t ne2    = rctx->octx->dst->ne[2];
    const int32_t  ipos_t = pos[i2];
    if (ipos_t != expected_pos || ipos_t != pos[i2 + ne2] || ipos_t != pos[i2 + ne2 * 2]) {
        return false;
    }
    const int32_t ipos_e    = pos[i2 + ne2 * 3];
    const bool    is_imrope = (rctx->mode == HTP_ROPE_TYPE_IMROPE);
    const int32_t sec_e     = rctx->sections[0] + rctx->sections[1] + rctx->sections[2];
    return (ipos_t == ipos_e) ||
           (rctx->sections[3] == 0 && (uint32_t) sec_e >= (rctx->ne_rot >> 1) &&
            (!is_imrope || (rctx->sections[0] > 0 && rctx->sections[1] > 0 && rctx->sections[2] > 0 &&
                            (rctx->ne_rot >> 1) <= (uint32_t) (3 * rctx->sections[0]) &&
                            (rctx->ne_rot >> 1) <= (uint32_t) (3 * rctx->sections[1] + 1) &&
                            (rctx->ne_rot >> 1) <= (uint32_t) (3 * rctx->sections[2] + 2))));
}

static inline uint32_t rope_contig_next_blk(uint32_t row, uint32_t nrows, uint32_t max_blk) {
    const uint32_t rem = nrows - row;
    if (max_blk < 32u || nrows <= 2u * max_blk) {
        return MIN(rem, max_blk);
    }
    if (row == 0u) {
        return 16u;
    }
    if (row == 16u && max_blk >= 48u && rem > 48u) {
        return 32u;
    }
    if (rem <= 16u) {
        return rem;
    }
    if (rem <= max_blk + 16u) {
        return rem - 16u;
    }
    return max_blk;
}

struct rope_cache_state {
    int32_t  prev_pos;
    uint32_t rec_steps;
    bool     prev_uniform;
};

static inline void rope_init_token_cache(const struct htp_rope_context * rctx, uint32_t i2,
                                         struct rope_cache_state * st, float * cache) {
    const struct htp_tensor * dst = rctx->octx->dst;
    const uint32_t  ne2           = dst->ne[2];
    const int32_t * pos           = rctx->pos_data;
    const bool      is_mrope      = (rctx->mode & HTP_ROPE_TYPE_MROPE) != 0;
    const bool      is_vision     = (rctx->mode == HTP_ROPE_TYPE_VISION);

    if (is_mrope) {
        // src1 holds four position arrays stacked along ne0: pos[i2 + k*ne2]
        const bool is_imrope = (rctx->mode == HTP_ROPE_TYPE_IMROPE);
        const int32_t ipos_t = pos[i2];
        const int32_t ipos_h = pos[i2 + ne2];
        const int32_t ipos_w = pos[i2 + ne2 * 2];
        const int32_t ipos_e = pos[i2 + ne2 * 3];
        const int32_t sec_e  = rctx->sections[0] + rctx->sections[1] + rctx->sections[2];
        const bool e_unused  = (ipos_t == ipos_e) ||
            (rctx->sections[3] == 0 && (uint32_t) sec_e >= (rctx->ne_rot >> 1) &&
             (!is_imrope || (rctx->sections[0] > 0 && rctx->sections[1] > 0 && rctx->sections[2] > 0 &&
                             (rctx->ne_rot >> 1) <= (uint32_t) (3 * rctx->sections[0]) &&
                             (rctx->ne_rot >> 1) <= (uint32_t) (3 * rctx->sections[1] + 1) &&
                             (rctx->ne_rot >> 1) <= (uint32_t) (3 * rctx->sections[2] + 2))));
        if (rctx->has_precomp_freq && !is_vision && ipos_t == ipos_h && ipos_t == ipos_w && e_unused) {
            if (st->prev_uniform && ipos_t == st->prev_pos) {
                return;
            }
            if (st->prev_uniform && st->rec_steps < 32u && ipos_t == st->prev_pos + 1) {
                rope_cache_step_recurrence(cache, rctx->step_cs, rctx->ne_rot >> 6);
                st->prev_pos = ipos_t;
                st->rec_steps++;
                return;
            }
            rope_cache_init_precomp((float) ipos_t, rctx->precomp_freq, rctx->ne_rot >> 6, rctx->attn_factor, cache);
            st->prev_pos     = ipos_t;
            st->rec_steps    = 0;
            st->prev_uniform = true;
            return;
        }
        st->prev_uniform = false;
        st->rec_steps    = 0;
        mrope_cache_init(
            (float) ipos_t, (float) ipos_h, (float) ipos_w, (float) ipos_e,
            rctx->sections, is_imrope, is_vision,
            rctx->freq_scale, rctx->freq_factors, (float *) rctx->corr_dims,
            rctx->ne_rot, rctx->ext_factor, rctx->attn_factor,
            cache, rctx->theta_scale, rctx->theta_powers, rctx->theta_scale_32);
    } else if (rctx->has_precomp_freq) {
        const int32_t p = pos[i2];
        if (st->prev_uniform && p == st->prev_pos) {
            return;
        }
        if (st->prev_uniform && st->rec_steps < 32u && p == st->prev_pos + 1) {
            rope_cache_step_recurrence(cache, rctx->step_cs, rctx->ne_rot >> 6);
            st->prev_pos = p;
            st->rec_steps++;
            return;
        }
        rope_cache_init_precomp((float) p, rctx->precomp_freq, rctx->ne_rot >> 6, rctx->attn_factor, cache);
        st->prev_pos     = p;
        st->rec_steps    = 0;
        st->prev_uniform = true;
    } else {
        st->prev_uniform = false;
        st->rec_steps    = 0;
        rope_cache_init(
            (float) pos[i2], rctx->freq_scale, rctx->freq_factors, (float *) rctx->corr_dims,
            rctx->ne_rot, rctx->ext_factor, rctx->attn_factor,
            cache, rctx->theta_scale, rctx->theta_powers, rctx->theta_scale_32);
    }
}

static inline uint8_t * rope_spad_slot_n(uint8_t * base, uint32_t slot, uint32_t spad_block, size_t row_size_aligned) {
    return base + (size_t) slot * spad_block * row_size_aligned;
}

// Single-pass burst DMA across contiguous (ne1, ne2) rows; computes per-token cos/sin inline.
static void rope_task_contig(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct htp_rope_context * rctx = (const struct htp_rope_context *) data;
    struct htp_ops_context * octx        = rctx->octx;

    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * dst  = octx->dst;

    const uint32_t ne1  = dst->ne[1];
    const uint32_t ne2  = dst->ne[2];
    const uint32_t ne3  = dst->ne[3];
    const uint32_t nb01 = src0->nb[1];
    const uint32_t nb03 = src0->nb[3];
    const uint32_t nb1  = dst->nb[1];
    const uint32_t nb3  = dst->nb[3];

    const uint32_t src0_nrows         = rctx->nrows;
    const uint32_t src0_nrows_per_hvx = rctx->src0_nrows_per_hvx;

    const uint32_t src0_start_row = rctx->row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, rctx->row_start + src0_nrows);

    if (src0_start_row >= src0_end_row) {
        return;
    }

    uint8_t * th_vtcm        = rctx->vtcm_base + (size_t) ith * rctx->spad_per_hvx;
    float *   theta_cache    = (float *) th_vtcm;
    uint8_t * src0_spad_base = th_vtcm + rctx->theta_cache_offset;
    const uint32_t spad_block = rctx->spad_block;
    dma_queue * dma_q        = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    const uint32_t ne2_ne1  = ne2 * ne1;
    const uint32_t i3_start = fastdiv(src0_start_row, &rctx->div_ne2_ne1);
    const uint32_t rem      = fastmodulo(src0_start_row, ne2_ne1, &rctx->div_ne2_ne1);
    const uint32_t i2_start = fastdiv(rem, &rctx->div_ne1);
    const uint32_t i1_start = fastmodulo(rem, ne1, &rctx->div_ne1);

    uint32_t ir       = src0_start_row;
    uint32_t prev_i2  = (uint32_t) -1;
    uint32_t cur_slot = 0;
    struct rope_cache_state cst = { 0, 0, false };

    for (uint32_t i3 = i3_start; i3 < ne3 && ir < src0_end_row; i3++) {
        uint32_t cur_i2       = (i3 == i3_start) ? i2_start : 0;
        uint32_t cur_i1       = (i3 == i3_start) ? i1_start : 0;
        const uint32_t b_row0 = cur_i2 * ne1 + cur_i1;
        const uint32_t nrows  = MIN(src0_end_row - ir, ne2_ne1 - b_row0);

        const dma_addr_t src0_b_base = src0->data + (size_t) i3 * nb03;
        const dma_addr_t dst_b_base  = dst->data  + (size_t) i3 * nb3;
        const uint32_t   dma_depth   = dma_queue_depth(dma_q);

        uint32_t p_row  = 0;
        uint32_t p_slot = cur_slot;
        for (int k = 0; k < 2 && p_row < nrows; k++) {
            const uint32_t   pnr       = rope_contig_next_blk(p_row, nrows, spad_block);
            uint8_t *        spad_slot = rope_spad_slot_n(src0_spad_base, p_slot, spad_block, rctx->src0_row_size_aligned);
            const dma_addr_t src0_data = src0_b_base + (size_t) (b_row0 + p_row) * nb01;

            dma_queue_push(dma_q, dma_make_data(dst->data, spad_slot), 0, 0, 0, 0);
            dma_queue_push(dma_q, dma_make_data(spad_slot, src0_data),
                rctx->src0_row_size_aligned, rctx->src0_row_stride, rctx->src0_row_size, pnr);
            p_row += pnr;
            p_slot = (p_slot + 1u) % HTP_ROPE_SPAD_NSLOTS;
        }

        if (rctx->ne_rot > 0 && cur_i2 != prev_i2) {
            prev_i2 = cur_i2;
            rope_init_token_cache(rctx, cur_i2, &cst, theta_cache);
        }

        for (uint32_t d = 0; d < dma_depth; d++) { dma_queue_pop_nowait(dma_q); }

        for (uint32_t cr = 0; cr < nrows; ) {
            const uint32_t cnr = rope_contig_next_blk(cr, nrows, spad_block);

            dma_queue_pop(dma_q);
            uint8_t * cur_spad = (uint8_t *) dma_queue_pop(dma_q).dst;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir + cr);
            uint32_t  rem_c = cnr;
            uint8_t * p     = cur_spad;
            while (rem_c > 0) {
                if ((rctx->can_fuse_rec_neox || rctx->can_fuse_rec_basic) && cur_i1 == 0 && rem_c >= 2u * ne1) {
                    if (cur_i2 != prev_i2) {
                        prev_i2 = cur_i2;
                        rope_init_token_cache(rctx, cur_i2, &cst, theta_cache);
                    }
                    if (cst.prev_uniform && cst.rec_steps < 32u) {
                        const uint32_t max_tok = MIN(rem_c / ne1, 33u - cst.rec_steps);
                        uint32_t       ntok    = 1u;
                        while (ntok < max_tok && rope_pos_matches_uniform(rctx, cur_i2 + ntok, cst.prev_pos + (int32_t) ntok)) {
                            ntok++;
                        }
                        if (ntok >= 2u) {
                            if (rctx->can_fuse_rec_neox) {
                                rope_neox_f16_aa_run_rec(rctx, p, ntok, ne1, theta_cache);
                            } else {
                                rope_basic_f16_aa_run_rec_128(rctx, p, ntok, ne1, theta_cache);
                            }
                            const uint32_t rows_done = ntok * ne1;
                            cst.prev_pos  += (int32_t) (ntok - 1u);
                            cst.rec_steps += (ntok - 1u);
                            prev_i2        = cur_i2 + ntok - 1u;
                            cur_i2        += ntok;
                            p             += rows_done * rctx->src0_row_size_aligned;
                            rem_c         -= rows_done;
                            continue;
                        }
                    }
                }
                const uint32_t run = MIN(rem_c, ne1 - cur_i1);
                if (rctx->ne_rot > 0 && cur_i2 != prev_i2) {
                    prev_i2 = cur_i2;
                    rope_init_token_cache(rctx, cur_i2, &cst, theta_cache);
                }
                rctx->compute_block(rctx, p, run, theta_cache);
                p      += run * rctx->src0_row_size_aligned;
                rem_c  -= run;
                cur_i1 += run;
                if (cur_i1 == ne1) {
                    cur_i1 = 0;
                    cur_i2++;
                }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir + cr);

            const dma_addr_t dst_data = dst_b_base + (size_t) (b_row0 + cr) * nb1;
            dma_queue_push(dma_q, dma_make_data(dst_data, cur_spad),
                rctx->dst_row_stride, rctx->src0_row_size_aligned, rctx->dst_row_size, cnr);

            if (p_row < nrows) {
                const uint32_t   pnr         = rope_contig_next_blk(p_row, nrows, spad_block);
                uint8_t *        p_spad      = rope_spad_slot_n(src0_spad_base, p_slot, spad_block, rctx->src0_row_size_aligned);
                const dma_addr_t p_src0_data = src0_b_base + (size_t) (b_row0 + p_row) * nb01;

                dma_queue_push(dma_q, dma_make_data(p_spad, p_src0_data),
                    rctx->src0_row_size_aligned, rctx->src0_row_stride, rctx->src0_row_size, pnr);
                p_row += pnr;
                p_slot = (p_slot + 1u) % HTP_ROPE_SPAD_NSLOTS;
            }
            cr += cnr;
        }

        cur_slot = p_slot;
        ir += nrows;
    }

    dma_queue_flush(dma_q);

    FARF(HIGH, "rope-contig: %d/%d: (%u:%u) blk=%u\n", ith, nth, src0_start_row, src0_end_row, spad_block);
}

static void rope_task(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_rope_context * rctx = (struct htp_rope_context *) data;
    struct htp_ops_context * octx = rctx->octx;

    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * dst  = octx->dst;

    htp_rope_preamble;

    const uint32_t src0_nrows = rctx->nrows;
    const uint32_t src0_nrows_per_hvx = rctx->src0_nrows_per_hvx;

    const uint32_t src0_start_row = rctx->row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, rctx->row_start + src0_nrows);

    // no work for this thread
    if (src0_start_row >= src0_end_row) {
        return;
    }

    // VTCM setup
    uint8_t * src0_spad_base = rctx->vtcm_base + (size_t) ith * rctx->spad_per_hvx;
    float *   theta_cache    = (float *) (src0_spad_base);
              src0_spad_base = src0_spad_base + rctx->theta_cache_offset;
    const uint32_t spad_block = rctx->spad_block;

    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    const uint32_t i3_start = fastdiv(src0_start_row, &rctx->div_ne2_ne1);
    const uint32_t rem      = fastmodulo(src0_start_row, ne2 * ne1, &rctx->div_ne2_ne1);
    const uint32_t i2_start = fastdiv(rem, &rctx->div_ne1);
    const uint32_t i1_start = fastmodulo(rem, ne1, &rctx->div_ne1);

    uint32_t ir = src0_start_row;
    uint32_t prev_i2 = (uint32_t) -1;
    uint32_t cur_slot = 0;
    struct rope_cache_state cst = { 0, 0, false };

    for (uint32_t i3 = i3_start; i3 < ne3; i3++) { // batch
        const uint32_t i2_init = (i3 == i3_start) ? i2_start : 0;
        for (uint32_t i2 = i2_init; i2 < ne2; i2++) { // seq-len
            const uint32_t i1_init = (i3 == i3_start && i2 == i2_start) ? i1_start : 0;
            for (uint32_t i1 = i1_init; i1 < ne1; ) { // attn-heads
                if (ir >= src0_end_row) goto done;

                // Rows in this block
                const uint32_t nrows = MIN(src0_end_row - ir, ne1 - i1);

                // Depth before prefetch
                const uint32_t dma_depth = dma_queue_depth(dma_q);

                // Prefetch up to 2 blocks
                const uint32_t p_nrows = MIN(nrows, 2 * spad_block);
                for (uint32_t pr = 0; pr < p_nrows; pr += spad_block) {
                    const uint32_t pnr = MIN(nrows - pr, spad_block);
                    const uint32_t slot = (cur_slot + pr / spad_block) % HTP_ROPE_SPAD_NSLOTS;
                    uint8_t * spad_slot = rope_spad_slot_n(src0_spad_base, slot, spad_block, rctx->src0_row_size_aligned);
                    const dma_addr_t src0_data = src0->data + i3 * nb03 + i2 * nb02 + (i1 + pr) * nb01;

                    // Dummy DMA transaction for sequencing (interleaving wr, rd, wr, rd, ...)
                    dma_queue_push(dma_q, dma_make_data(dst->data, spad_slot), 0, 0, 0, 0);

                    dma_queue_push(dma_q, dma_make_data(spad_slot, src0_data),
                        rctx->src0_row_size_aligned, rctx->src0_row_stride, rctx->src0_row_size, pnr);
                }

                if (i2 != prev_i2) {
                    prev_i2 = i2;
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, i2);
                    rope_init_token_cache(rctx, i2, &cst, theta_cache);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, i2);
                }

                // Skip output DMA transactions from prev block (if any)
                for (uint32_t d = 0; d < dma_depth; d++) { dma_queue_pop_nowait(dma_q); }

                // Compute loop
                const uint32_t base_i1 = i1;
                const uint32_t base_ir = ir;

                for (uint32_t cnr = 0, cr = 0; cr < nrows; cr += cnr) {
                    cnr = MIN(nrows - cr, spad_block);
                    const uint32_t cur_ir   = base_ir + cr;
                    const uint32_t cur_i1   = base_i1 + cr;

                    dma_queue_pop(dma_q);
                    uint8_t * cur_spad = (uint8_t *) dma_queue_pop(dma_q).dst;

                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, cur_ir);
                    rctx->compute_block(rctx, cur_spad, cnr, theta_cache);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, cur_ir);

                    const dma_addr_t dst_data = dst->data + i3 * nb3 + i2 * nb2 + cur_i1 * nb1;
                    dma_queue_push(dma_q, dma_make_data(dst_data, cur_spad),
                        rctx->dst_row_stride, rctx->src0_row_size_aligned, rctx->dst_row_size, cnr);

                    // Prefetch 2 blocks ahead into the slot just freed
                    if ((cr + 2 * spad_block) < nrows) {
                        const uint32_t p_cr   = cr + 2 * spad_block;
                        const uint32_t pnr    = MIN(nrows - p_cr, spad_block);
                        const uint32_t p_slot = (cur_slot + p_cr / spad_block) % HTP_ROPE_SPAD_NSLOTS;
                        uint8_t * p_spad      = rope_spad_slot_n(src0_spad_base, p_slot, spad_block, rctx->src0_row_size_aligned);
                        const dma_addr_t p_src0_data = src0->data + i3 * nb03 + i2 * nb02 + (base_i1 + p_cr) * nb01;

                        dma_queue_push(dma_q, dma_make_data(p_spad, p_src0_data),
                            rctx->src0_row_size_aligned, rctx->src0_row_stride, rctx->src0_row_size, pnr);
                    }
                }

                const uint32_t n_chunks = (nrows + spad_block - 1) / spad_block;
                cur_slot = (cur_slot + n_chunks) % HTP_ROPE_SPAD_NSLOTS;

                ir += nrows;
                i1 += nrows;
            }
        }
    }

done:
    dma_queue_flush(dma_q);

    FARF(HIGH, "rope: %d/%d: (%u:%u)\n", ith, nth, src0_start_row, src0_end_row);
}

static inline void hvx_rope_init_theta_powers(float * dst, float theta_scale) {
    static const int32_t lane_idx[32] __attribute__((aligned(128))) = {
         0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    };
    const HVX_Vector v_idx = *(const HVX_Vector *) lane_idx;
    HVX_Vector v = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(1.0f), Q6_V_vzero());
    HVX_Vector p = Q6_Vqf32_vadd_VsfVsf(hvx_vec_splat_f32(theta_scale), Q6_V_vzero());

    #pragma clang loop unroll(full)
    for (int bit = 0; bit < 5; ++bit) {
        const HVX_Vector     mask = Q6_V_vsplat_R(1 << bit);
        const HVX_VectorPred q    = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(v_idx, mask), mask);
        v = Q6_V_vmux_QVV(q, Q6_Vqf32_vmpy_Vqf32Vqf32(v, p), v);
        if (bit < 4) {
            p = Q6_Vqf32_vmpy_Vqf32Vqf32(p, p);
        }
    }

    hvx_vmemu(dst) = Q6_Vsf_equals_Vqf32(v);
}

static int execute_op_rope(struct htp_ops_context * octx) {
    int err = HTP_STATUS_OK;

    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * src2 = octx->src[2];
    const struct htp_tensor * dst  = octx->dst;

    const struct htp_rope_kernel_params * kparams = (const struct htp_rope_kernel_params *) octx->kernel_params;
    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    assert(octx->ctx->vtcm_size >= kparams->vtcm_size);

    const bool is_f16      = (src0->type == HTP_TYPE_F16);
    const size_t elem_size = is_f16 ? sizeof(_Float16) : sizeof(float);

    const uint32_t total_rows = src0->ne[1] * src0->ne[2] * src0->ne[3];

    uint32_t row_start = 0;
    uint32_t nrows     = total_rows;

    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            total_rows, 1, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        row_start = range.start;
        nrows     = range.count;
    }

    if (nrows == 0) {
        return HTP_STATUS_OK;
    }

    const uint32_t n_hvx = octx->n_hvx;

    const uint32_t ne0 = dst->ne[0];
    const size_t src0_row_size   = src0->ne[0] * elem_size;
    const size_t src0_row_stride = src0->nb[1];
    const size_t dst_row_size    = dst->ne[0] * elem_size;
    const size_t dst_row_stride  = dst->nb[1];

    struct htp_rope_vtcm_layout layout;
    htp_rope_vtcm_layout_build(&layout, src0->ne[0], elem_size, kparams->n_hvx, src2 ? src2->ne[0] : 0);

    struct htp_rope_context rctx;
    memset(&rctx, 0, sizeof(struct htp_rope_context));

    const uint32_t src0_nrows_per_hvx = fastdiv(nrows + n_hvx - 1, &octx->n_hvx_div);
    const size_t   pos_raw_bytes      = htp_tensor_nbytes(src1);
    const size_t   pos_bytes          = hex_round_up(pos_raw_bytes, 128);
    const size_t   pos_reserve        = hex_round_up(pos_raw_bytes, 256);
    const size_t   ff_reserve         = src2 ? layout.freq_factors_size_aligned : 0;
    const size_t   tables_reserve     = 3328u; // 128B theta_powers + 1024B precomp_freq + 2048B step_cs (256B aligned)
    const size_t   min_spad_bytes     = layout.bytes_per_hvx * n_hvx;
    const bool     use_vtcm_pos       = (src1->type == HTP_TYPE_I32) &&
                                        htp_tensor_is_contiguous(src1, sizeof(int32_t)) &&
                                        pos_reserve <= 16384u &&
                                        octx->ctx->vtcm_size >= pos_reserve + ff_reserve + min_spad_bytes;
    const size_t   pos_ff_reserve     = (use_vtcm_pos ? pos_reserve : 0) + ff_reserve;
    const bool     use_vtcm_tables    = octx->ctx->vtcm_size >= pos_ff_reserve + tables_reserve + min_spad_bytes;

    dma_queue * main_dma_q = octx->ctx->dma[0];
    void * pos_buf         = NULL;
    size_t off_ff          = layout.off_freq_factors;
    size_t off_tables      = 0;
    size_t off_spad        = layout.off_spad;
    uint32_t spad_block    = HTP_ROPE_SPAD_BLOCK;
    size_t spad_per_hvx    = layout.bytes_per_hvx;

    // Stage contiguous pos and precomputed trig tables in VTCM to avoid L1D/L2 traffic and overlap DMA with setup.
    const size_t fixed_reserve = pos_ff_reserve + (use_vtcm_tables ? tables_reserve : 0);
    if (use_vtcm_pos) {
        pos_buf    = VTCM_LAYOUT_PTR(void, octx->ctx->vtcm_base, 0);
        off_ff     = pos_reserve;
        off_tables = pos_ff_reserve;
        off_spad   = fixed_reserve;
        dma_queue_push(main_dma_q, dma_make_data(pos_buf, src1->data), pos_reserve, 0, pos_raw_bytes, 1);
    } else {
        if (use_vtcm_tables) {
            off_ff     = 0;
            off_tables = ff_reserve;
            off_spad   = fixed_reserve;
        }
        pos_buf = (pos_bytes <= octx->ctx->ddr_spad_size) ? octx->ctx->ddr_spad_base : memalign(128, pos_bytes);
        if (!pos_buf) {
            return HTP_STATUS_INTERNAL_ERR;
        }
        if (htp_tensor_read(&octx->ctx->main_th, pos_buf, pos_bytes, src1) == 0) {
            if (pos_buf != octx->ctx->ddr_spad_base) {
                free(pos_buf);
            }
            return HTP_STATUS_INTERNAL_ERR;
        }
    }

    // Scale DMA block size up to 64 rows while preserving >= 4 blocks/thread for DMA overlap.
    if (octx->ctx->vtcm_size > fixed_reserve) {
        const size_t avail_per_hvx = (octx->ctx->vtcm_size - fixed_reserve) / n_hvx;
        if (avail_per_hvx > layout.theta_cache_size_aligned) {
            const size_t slot_row_bytes = (size_t) HTP_ROPE_SPAD_NSLOTS * layout.src0_row_size_aligned;
            uint32_t blk_cap = 64u;
            if (src0_nrows_per_hvx >= 4u * HTP_ROPE_SPAD_BLOCK) {
                const uint32_t target_blk = ((src0_nrows_per_hvx >> 2) / HTP_ROPE_SPAD_BLOCK) * HTP_ROPE_SPAD_BLOCK;
                blk_cap = MIN(blk_cap, MAX(target_blk, (uint32_t) HTP_ROPE_SPAD_BLOCK));
            } else {
                blk_cap = HTP_ROPE_SPAD_BLOCK;
            }
            uint32_t max_blk = (uint32_t) ((avail_per_hvx - layout.theta_cache_size_aligned) / slot_row_bytes);
            max_blk = (MIN(max_blk, blk_cap) / HTP_ROPE_SPAD_BLOCK) * HTP_ROPE_SPAD_BLOCK;
            if (max_blk > HTP_ROPE_SPAD_BLOCK) {
                spad_block   = max_blk;
                off_ff       = use_vtcm_pos ? pos_reserve : 0;
                off_tables   = pos_ff_reserve;
                off_spad     = fixed_reserve;
                spad_per_hvx = layout.theta_cache_size_aligned + (size_t) spad_block * slot_row_bytes;
            }
        }
    }

    // Stagger per-thread VTCM strides to an odd multiple of 512 B (4 banks) to eliminate multi-thread bank collisions.
    if (n_hvx > 1u && ((spad_per_hvx & 1023u) == 0u) &&
        octx->ctx->vtcm_size >= off_spad + (size_t) n_hvx * (spad_per_hvx + 512u)) {
        spad_per_hvx += 512u;
    }

    rctx.octx                  = octx;
    rctx.vtcm_base             = VTCM_LAYOUT_PTR(uint8_t, octx->ctx->vtcm_base, off_spad);
    rctx.spad_per_hvx          = spad_per_hvx;
    rctx.theta_cache_offset    = layout.theta_cache_size_aligned;
    rctx.spad_block            = spad_block;
    rctx.pos_data              = (const int32_t *) pos_buf;

    const uint32_t ne1       = dst->ne[1];
    const bool     is_contig = (src0->nb[2] == ne1 * src0->nb[1]) &&
                               (dst->nb[2] == ne1 * dst->nb[1]);
    const bool     single_tok_inline = (dst->ne[2] == 1u) && (dst->ne[3] == 1u) &&
                                       (nrows <= HTP_ROPE_SPAD_NROWS) && (nrows * src0_row_size <= 8192u) &&
                                       use_vtcm_pos && is_contig;
    uint8_t *      st_spad   = rctx.vtcm_base + rctx.theta_cache_offset;

    if (src2) {
        const size_t ff_size = src2->ne[0] * sizeof(float);
        float * vtcm_freq_factors = VTCM_LAYOUT_PTR(float, octx->ctx->vtcm_base, off_ff);
        dma_queue_push(main_dma_q, dma_make_data(vtcm_freq_factors, src2->data),
                       layout.freq_factors_size_aligned, 0, ff_size, 1);
        rctx.freq_factors = vtcm_freq_factors;
    }
    if (single_tok_inline) {
        // Overlap all single-token head rows with pos/freq_factors DMA and table init.
        const dma_addr_t st_src0 = src0->data + (size_t) row_start * src0_row_stride;
        dma_queue_push(main_dma_q, dma_make_data(st_spad, st_src0),
                       layout.src0_row_size_aligned, src0_row_stride, src0_row_size, nrows);
    }

    const int32_t * op_params = &octx->op_params[0];
    rctx.n_dims = ((const int32_t *) op_params)[1];
    rctx.mode   = ((const int32_t *) op_params)[2];
    rctx.n_offs = ((const int32_t *) op_params)[15];

    memcpy(&rctx.freq_scale,  (int32_t *) op_params + 6,  sizeof(float));
    memcpy(&rctx.ext_factor,  (int32_t *) op_params + 7,  sizeof(float));
    memcpy(&rctx.attn_factor, (int32_t *) op_params + 8,  sizeof(float));
    memcpy(&rctx.sections,    (int32_t *) op_params + 11, sizeof(int) * 4);

    rctx.theta_scale    = kparams->theta_scale;
    rctx.theta_scale_32 = kparams->theta_scale_32;
    float theta_powers_fb[32];
    float * vtcm_precomp_freq = NULL;
    float * vtcm_step_cs      = NULL;
    if (use_vtcm_tables) {
        float * vtcm_tp   = VTCM_LAYOUT_PTR(float, octx->ctx->vtcm_base, off_tables);
        vtcm_precomp_freq = VTCM_LAYOUT_PTR(float, octx->ctx->vtcm_base, off_tables + 128u);
        vtcm_step_cs      = VTCM_LAYOUT_PTR(float, octx->ctx->vtcm_base, off_tables + 1152u);
        hvx_rope_init_theta_powers(vtcm_tp, rctx.theta_scale);
        rctx.theta_powers = vtcm_tp;
        rctx.precomp_freq = vtcm_precomp_freq;
        rctx.step_cs      = vtcm_step_cs;
    } else {
        float tp = 1.0f;
        for (int k = 0; k < 32; ++k) {
            theta_powers_fb[k] = tp;
            tp *= rctx.theta_scale;
        }
        rctx.theta_powers = theta_powers_fb;
    }
    rctx.corr_dims[0]   = kparams->corr_dims[0];
    rctx.corr_dims[1]   = kparams->corr_dims[1];

    rctx.src0_row_size         = src0_row_size;
    rctx.src0_row_stride       = src0_row_stride;
    rctx.dst_row_size          = dst_row_size;
    rctx.dst_row_stride        = dst_row_stride;
    rctx.src0_row_size_aligned = layout.src0_row_size_aligned;

    rctx.nrows                 = nrows;
    rctx.row_start             = row_start;
    rctx.src0_nrows_per_hvx    = src0_nrows_per_hvx;
    rctx.div_ne2_ne1           = kparams->div_ne2_ne1;
    rctx.div_ne1               = kparams->div_ne1;

    // MROPE, IMROPE and VISION use NEOX-style pairing for the rotation; VISION rotates full ne0
    const bool is_neox   = (rctx.mode & HTP_ROPE_TYPE_NEOX) || (rctx.mode & HTP_ROPE_TYPE_MROPE);
    const bool is_vision = (rctx.mode == HTP_ROPE_TYPE_VISION);
    const bool f16_aa    = (rctx.n_offs & 63) == 0;

    rctx.ne_rot = is_vision ? ne0 : (uint32_t) rctx.n_dims;

    // Retire src2 (and src1 if queued ahead) before reading rctx.freq_factors.
    if (src2) {
        if (use_vtcm_pos) {
            dma_queue_pop(main_dma_q);
        }
        dma_queue_pop(main_dma_q);
    }

    // Precompute per-dim frequency table and unit rotation step (or single-token cos/sin on decode) once per op in VTCM.
    if (use_vtcm_tables && rctx.ext_factor == 0.0f && rctx.ne_rot >= 64u && rctx.ne_rot <= 512u && (rctx.ne_rot & 63u) == 0u) {
        const uint32_t   nb   = rctx.ne_rot >> 6;
        const HVX_Vector v_tp = hvx_vmem(rctx.theta_powers);
        const HVX_Vector v_fs = hvx_vec_splat_f32(rctx.freq_scale);
        float            tb   = 1.0f;
        for (uint32_t b = 0; b < nb; ++b) {
            HVX_Vector vf = hvx_vec_mul_f32_f32(hvx_vec_splat_f32(tb), v_tp);
            if (rctx.freq_factors) {
                vf = hvx_vec_mul_f32_f32(vf, hvx_vec_inverse_f32(hvx_vmemu(rctx.freq_factors + b * 32u)));
            }
            if (rctx.freq_scale != 1.0f) {
                vf = hvx_vec_mul_f32_f32(vf, v_fs);
            }
            hvx_vmem(vtcm_precomp_freq + b * 32u) = vf;
            tb *= rctx.theta_scale_32;
        }
        if (dst->ne[2] > 1u) {
            rope_cache_init_precomp(1.0f, vtcm_precomp_freq, nb, 1.0f, vtcm_step_cs);
        }
        rctx.has_precomp_freq = true;
    }

    if (use_vtcm_pos && !src2) {
        dma_queue_pop(main_dma_q);
    }

    const bool fuse_base = rctx.has_precomp_freq && dst->ne[2] > 1u &&
                           is_f16 && !is_vision && rctx.n_offs == 0 && ne1 <= 2u;
    rctx.can_fuse_rec_neox  = fuse_base && is_neox && (rctx.ne_rot == 64u || (rctx.ne_rot & 127u) == 0u);
    rctx.can_fuse_rec_basic = fuse_base && !is_neox && rctx.ne_rot == 128u;

    if (is_f16) {
        if (is_neox || is_vision) {
            rctx.compute_block = f16_aa ? rope_neox_f16_aa_inplace : rope_neox_f16_ua_inplace;
        } else {
            rctx.compute_block = f16_aa ? rope_basic_f16_aa_inplace : rope_basic_f16_ua_inplace;
        }
    } else {
        rctx.compute_block = (is_neox || is_vision) ? rope_neox_f32_inplace : rope_basic_f32_inplace;
    }

    if (single_tok_inline) {
        float * theta_cache = (float *) rctx.vtcm_base;
        if (rctx.ne_rot > 0u) {
            struct rope_cache_state cst = { 0, 0, false };
            rope_init_token_cache(&rctx, 0u, &cst, theta_cache);
        }
        dma_queue_pop(main_dma_q); // st_spad
        rctx.compute_block(&rctx, st_spad, nrows, theta_cache);
        const dma_addr_t st_dst = dst->data + (size_t) row_start * dst_row_stride;
        dma_queue_push(main_dma_q, dma_make_data(st_dst, st_spad),
                       dst_row_stride, rctx.src0_row_size_aligned, dst_row_size, nrows);
        dma_queue_flush(main_dma_q);
        return err;
    }

    FARF(HIGH, "rope-%s n-rows %u n-dims %d ne0 %u ext-factor %.6f theta-scale %.6f attn-factor %.6f\n",
         is_f16 ? "f16" : "f32", rctx.nrows, rctx.n_dims, ne0,
         rctx.ext_factor, rctx.theta_scale, rctx.attn_factor);

    work_queue_run(octx->ctx->hvx_queue, is_contig ? rope_task_contig : rope_task, &rctx, n_hvx);

    if (!use_vtcm_pos && pos_buf != octx->ctx->ddr_spad_base) {
        free(pos_buf);
    }

    return err;
}

int op_rope(struct htp_ops_context * octx) {
    if (octx->src[0]->type != octx->dst->type) {
        return HTP_STATUS_NO_SUPPORT;
    }

    switch (octx->src[0]->type) {
        case HTP_TYPE_F32:
        case HTP_TYPE_F16:
            return execute_op_rope(octx);

        default:
            return HTP_STATUS_NO_SUPPORT;
    }
}
