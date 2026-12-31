#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <HAP_farf.h>

#include "hvx-base.h"
#include "hex-f16.h"
#include "hvx-copy.h"
#include "hvx-reduce.h"
#include "hvx-exp.h"
#include "hvx-repl.h"
#include "dma-queue.h"
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-tensor.h"
#include "htp-vtcm.h"
#include "hmx-utils.h"
#include "hmx-fa-fp16-kernels.h"
#include "hmx-queue.h"
#include "gated-delta-net-ops.h"

struct htp_gdn_context;

typedef void (*gdn_load_vec_fn_t)(HVX_Vector * restrict dst, const void * restrict src, uint32_t n);
typedef void (*gdn_store_vec_fn_t)(void * restrict dst, const HVX_Vector * restrict src, uint32_t n);
typedef void (*gdn_step_fn_t)(
    const struct htp_gdn_context * gctx,
    float * restrict s_work,
    void * restrict attn_out,
    const void * restrict q_t,
    const void * restrict k_t,
    const void * restrict v_t,
    const float * restrict g_t,
    const float * restrict beta_t,
    HVX_Vector * restrict vtcm_scratch,
    float scale,
    uint32_t S_k,
    uint32_t S_v,
    const void * restrict k_next,
    bool has_memory
);

struct htp_gdn_context {
    struct htp_ops_context * octx;
    const struct htp_gdn_kernel_params * kparams;
    struct htp_gdn_vtcm_layout layout;
    uint8_t * vtcm_base;
    const void * ids_data;
    const int32_t * n_rep_data;
    uint32_t ids_type;
    uint32_t n_pend;
    bool replay;
    bool keep;
    uint32_t row_start;
    uint32_t nrows;
    gdn_load_vec_fn_t     load_q;
    gdn_load_vec_fn_t     load_k;
    gdn_load_vec_fn_t     load_v;
    gdn_store_vec_fn_t    store_out;
    gdn_step_fn_t         step_fn;
};

// Flush tiny FP32 magnitudes (|x| <= 2^-45) to zero so HVX QFloat32 products never underflow
// below FLT_MIN (whose 8-bit biased exponent wraps mod 256 to ~1e38 / inf on silicon).
#define GDN_FTZ_MIN_SH1 0x52000000

static inline HVX_Vector gdn_splat_nosink(int32_t bits) {
    // prevent LICM from hoisting 1-cycle splats across noinline calls into 128B stack spills
    __asm__ volatile("" : "+r"(bits));
    return Q6_V_vsplat_R(bits);
}

static inline HVX_Vector gdn_ftz_f32_v(HVX_Vector v, HVX_Vector v_ftz) {
    return Q6_V_vand_QV(Q6_Q_vcmp_gt_VuwVuw(Q6_Vw_vasl_VwR(v, 1), v_ftz), v);
}

static inline HVX_Vector gdn_ftz_f32(HVX_Vector v) {
    return gdn_ftz_f32_v(v, Q6_V_vsplat_R(GDN_FTZ_MIN_SH1));
}

static inline HVX_Vector gdn_ftz_f32_nosink(HVX_Vector v) {
    return gdn_ftz_f32_v(v, gdn_splat_nosink(GDN_FTZ_MIN_SH1));
}

static __attribute__((noinline)) HVX_Vector gdn_mul_dot_f32(float * restrict dst, const HVX_Vector * restrict mul, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc = Q6_V_vzero();
    const HVX_Vector v_ftz = Q6_V_vsplat_R(GDN_FTZ_MIN_SH1);
    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vd   = hvx_vmemu(dst + i * epv);
        HVX_Vector vm   = mul[i];
        HVX_Vector vdot = dot[i];
        HVX_Vector out  = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(vd, vm), v_ftz);
        hvx_vmemu(dst + i * epv) = out;
        acc = Q6_Vqf32_vadd_Vqf32Vsf(acc, hvx_vec_mul_f32_f32(out, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vm = mul[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst + off), vm), v_ftz);
        hvx_vec_store_u(dst + off, nloe * sizeof(float), out);
        acc = Q6_Vqf32_vadd_Vqf32Vsf(acc, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out, vdot), zero));
    }

    return hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(acc));
}

static __attribute__((noinline)) HVX_Vector gdn_mul_scalar_dot_f32(float * restrict dst, HVX_Vector vmul, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc = Q6_V_vzero();
    const HVX_Vector v_ftz = Q6_V_vsplat_R(GDN_FTZ_MIN_SH1);
    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vd   = hvx_vmemu(dst + i * epv);
        HVX_Vector vdot = dot[i];
        HVX_Vector out  = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(vd, vmul), v_ftz);
        hvx_vmemu(dst + i * epv) = out;
        acc = Q6_Vqf32_vadd_Vqf32Vsf(acc, hvx_vec_mul_f32_f32(out, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst + off), vmul), v_ftz);
        hvx_vec_store_u(dst + off, nloe * sizeof(float), out);
        acc = Q6_Vqf32_vadd_Vqf32Vsf(acc, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out, vdot), zero));
    }

    return hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(acc));
}

static __attribute__((noinline)) HVX_Vector gdn_add_scaled_dot_f32(float * restrict dst, const HVX_Vector * restrict src,
        HVX_Vector vscale, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc = Q6_V_vzero();
    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vd   = hvx_vmemu(dst + i * epv);
        HVX_Vector vs   = src[i];
        HVX_Vector vdot = dot[i];
        HVX_Vector out  = hvx_vec_add_f32_f32(vd, hvx_vec_mul_f32_f32(vs, vscale));
        hvx_vmemu(dst + i * epv) = gdn_ftz_f32(out);
        acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(out, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vs   = src[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out = hvx_vec_add_f32_f32(hvx_vmemu(dst + off), hvx_vec_mul_f32_f32(vs, vscale));
        hvx_vec_store_u(dst + off, nloe * sizeof(float), gdn_ftz_f32(out));
        acc = hvx_vec_add_f32_f32(acc, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out, vdot), zero));
    }

    return hvx_vec_reduce_sum_f32(acc);
}

static __attribute__((noinline)) HVX_Vector gdn_mul_dot4_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3,
        const HVX_Vector * restrict mul, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    const HVX_Vector v_ftz = Q6_V_vsplat_R(GDN_FTZ_MIN_SH1);

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vm   = mul[i];
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + i * epv), vm), v_ftz);
        HVX_Vector out1 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + i * epv), vm), v_ftz);
        HVX_Vector out2 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + i * epv), vm), v_ftz);
        HVX_Vector out3 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + i * epv), vm), v_ftz);

        hvx_vmemu(dst0 + i * epv) = out0;
        hvx_vmemu(dst1 + i * epv) = out1;
        hvx_vmemu(dst2 + i * epv) = out2;
        hvx_vmemu(dst3 + i * epv) = out3;

        acc0 = Q6_Vqf32_vadd_Vqf32Vsf(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = Q6_Vqf32_vadd_Vqf32Vsf(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = Q6_Vqf32_vadd_Vqf32Vsf(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = Q6_Vqf32_vadd_Vqf32Vsf(acc3, hvx_vec_mul_f32_f32(out3, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vm = mul[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + off), vm), v_ftz);
        HVX_Vector out1 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + off), vm), v_ftz);
        HVX_Vector out2 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + off), vm), v_ftz);
        HVX_Vector out3 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + off), vm), v_ftz);

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), out0);
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), out1);
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), out2);
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), out3);

        acc0 = Q6_Vqf32_vadd_Vqf32Vsf(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = Q6_Vqf32_vadd_Vqf32Vsf(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = Q6_Vqf32_vadd_Vqf32Vsf(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = Q6_Vqf32_vadd_Vqf32Vsf(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));
    }

    HVX_Vector_x4 acc = { .v = {
        Q6_Vsf_equals_Vqf32(acc0), Q6_Vsf_equals_Vqf32(acc1),
        Q6_Vsf_equals_Vqf32(acc2), Q6_Vsf_equals_Vqf32(acc3)
    } };
    return hvx_vec_reduce_sum_f32x4(acc);
}

static __attribute__((noinline)) HVX_Vector gdn_mul_scalar_dot4_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3,
        HVX_Vector vmul, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    const HVX_Vector v_ftz = Q6_V_vsplat_R(GDN_FTZ_MIN_SH1);

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + i * epv), vmul), v_ftz);
        HVX_Vector out1 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + i * epv), vmul), v_ftz);
        HVX_Vector out2 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + i * epv), vmul), v_ftz);
        HVX_Vector out3 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + i * epv), vmul), v_ftz);

        hvx_vmemu(dst0 + i * epv) = out0;
        hvx_vmemu(dst1 + i * epv) = out1;
        hvx_vmemu(dst2 + i * epv) = out2;
        hvx_vmemu(dst3 + i * epv) = out3;

        acc0 = Q6_Vqf32_vadd_Vqf32Vsf(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = Q6_Vqf32_vadd_Vqf32Vsf(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = Q6_Vqf32_vadd_Vqf32Vsf(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = Q6_Vqf32_vadd_Vqf32Vsf(acc3, hvx_vec_mul_f32_f32(out3, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + off), vmul), v_ftz);
        HVX_Vector out1 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + off), vmul), v_ftz);
        HVX_Vector out2 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + off), vmul), v_ftz);
        HVX_Vector out3 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + off), vmul), v_ftz);

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), out0);
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), out1);
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), out2);
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), out3);

        acc0 = Q6_Vqf32_vadd_Vqf32Vsf(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = Q6_Vqf32_vadd_Vqf32Vsf(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = Q6_Vqf32_vadd_Vqf32Vsf(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = Q6_Vqf32_vadd_Vqf32Vsf(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));
    }

    HVX_Vector_x4 acc = { .v = {
        Q6_Vsf_equals_Vqf32(acc0), Q6_Vsf_equals_Vqf32(acc1),
        Q6_Vsf_equals_Vqf32(acc2), Q6_Vsf_equals_Vqf32(acc3)
    } };
    return hvx_vec_reduce_sum_f32x4(acc);
}

static __attribute__((noinline)) HVX_Vector gdn_add_scaled_dot4_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3,
        const HVX_Vector * restrict src, HVX_Vector vscale,
        const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    const HVX_Vector scale0 = hvx_vec_repl_f32(vscale);
    const HVX_Vector scale1 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 1 * sizeof(float)));
    const HVX_Vector scale2 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 2 * sizeof(float)));
    const HVX_Vector scale3 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 3 * sizeof(float)));

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vs   = src[i];
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = hvx_vec_add_f32_f32(hvx_vmemu(dst0 + i * epv), hvx_vec_mul_f32_f32(vs, scale0));
        HVX_Vector out1 = hvx_vec_add_f32_f32(hvx_vmemu(dst1 + i * epv), hvx_vec_mul_f32_f32(vs, scale1));
        HVX_Vector out2 = hvx_vec_add_f32_f32(hvx_vmemu(dst2 + i * epv), hvx_vec_mul_f32_f32(vs, scale2));
        HVX_Vector out3 = hvx_vec_add_f32_f32(hvx_vmemu(dst3 + i * epv), hvx_vec_mul_f32_f32(vs, scale3));

        hvx_vmemu(dst0 + i * epv) = gdn_ftz_f32(out0);
        hvx_vmemu(dst1 + i * epv) = gdn_ftz_f32(out1);
        hvx_vmemu(dst2 + i * epv) = gdn_ftz_f32(out2);
        hvx_vmemu(dst3 + i * epv) = gdn_ftz_f32(out3);

        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(out3, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vs   = src[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = hvx_vec_add_f32_f32(hvx_vmemu(dst0 + off), hvx_vec_mul_f32_f32(vs, scale0));
        HVX_Vector out1 = hvx_vec_add_f32_f32(hvx_vmemu(dst1 + off), hvx_vec_mul_f32_f32(vs, scale1));
        HVX_Vector out2 = hvx_vec_add_f32_f32(hvx_vmemu(dst2 + off), hvx_vec_mul_f32_f32(vs, scale2));
        HVX_Vector out3 = hvx_vec_add_f32_f32(hvx_vmemu(dst3 + off), hvx_vec_mul_f32_f32(vs, scale3));

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), gdn_ftz_f32(out0));
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), gdn_ftz_f32(out1));
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), gdn_ftz_f32(out2));
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), gdn_ftz_f32(out3));

        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));
    }

    HVX_Vector_x4 acc = { .v = { acc0, acc1, acc2, acc3 } };
    return hvx_vec_reduce_sum_f32x4(acc);
}

static __attribute__((noinline)) HVX_Vector gdn_mul_dot8_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3, float * restrict dst4,
        float * restrict dst5, float * restrict dst6, float * restrict dst7,
        const HVX_Vector * restrict mul, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    HVX_Vector acc4 = Q6_V_vzero();
    HVX_Vector acc5 = Q6_V_vzero();
    HVX_Vector acc6 = Q6_V_vzero();
    HVX_Vector acc7 = Q6_V_vzero();
    const HVX_Vector v_ftz = Q6_V_vsplat_R(GDN_FTZ_MIN_SH1);

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vm   = mul[i];
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + i * epv), vm), v_ftz);
        HVX_Vector out1 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + i * epv), vm), v_ftz);
        HVX_Vector out2 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + i * epv), vm), v_ftz);
        HVX_Vector out3 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + i * epv), vm), v_ftz);
        HVX_Vector out4 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst4 + i * epv), vm), v_ftz);
        HVX_Vector out5 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst5 + i * epv), vm), v_ftz);
        HVX_Vector out6 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst6 + i * epv), vm), v_ftz);
        HVX_Vector out7 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst7 + i * epv), vm), v_ftz);

        hvx_vmemu(dst0 + i * epv) = out0;
        hvx_vmemu(dst1 + i * epv) = out1;
        hvx_vmemu(dst2 + i * epv) = out2;
        hvx_vmemu(dst3 + i * epv) = out3;
        hvx_vmemu(dst4 + i * epv) = out4;
        hvx_vmemu(dst5 + i * epv) = out5;
        hvx_vmemu(dst6 + i * epv) = out6;
        hvx_vmemu(dst7 + i * epv) = out7;

        acc0 = Q6_Vqf32_vadd_Vqf32Vsf(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = Q6_Vqf32_vadd_Vqf32Vsf(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = Q6_Vqf32_vadd_Vqf32Vsf(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = Q6_Vqf32_vadd_Vqf32Vsf(acc3, hvx_vec_mul_f32_f32(out3, vdot));
        acc4 = Q6_Vqf32_vadd_Vqf32Vsf(acc4, hvx_vec_mul_f32_f32(out4, vdot));
        acc5 = Q6_Vqf32_vadd_Vqf32Vsf(acc5, hvx_vec_mul_f32_f32(out5, vdot));
        acc6 = Q6_Vqf32_vadd_Vqf32Vsf(acc6, hvx_vec_mul_f32_f32(out6, vdot));
        acc7 = Q6_Vqf32_vadd_Vqf32Vsf(acc7, hvx_vec_mul_f32_f32(out7, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vm = mul[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + off), vm), v_ftz);
        HVX_Vector out1 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + off), vm), v_ftz);
        HVX_Vector out2 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + off), vm), v_ftz);
        HVX_Vector out3 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + off), vm), v_ftz);
        HVX_Vector out4 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst4 + off), vm), v_ftz);
        HVX_Vector out5 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst5 + off), vm), v_ftz);
        HVX_Vector out6 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst6 + off), vm), v_ftz);
        HVX_Vector out7 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst7 + off), vm), v_ftz);

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), out0);
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), out1);
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), out2);
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), out3);
        hvx_vec_store_u(dst4 + off, nloe * sizeof(float), out4);
        hvx_vec_store_u(dst5 + off, nloe * sizeof(float), out5);
        hvx_vec_store_u(dst6 + off, nloe * sizeof(float), out6);
        hvx_vec_store_u(dst7 + off, nloe * sizeof(float), out7);

        acc0 = Q6_Vqf32_vadd_Vqf32Vsf(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = Q6_Vqf32_vadd_Vqf32Vsf(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = Q6_Vqf32_vadd_Vqf32Vsf(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = Q6_Vqf32_vadd_Vqf32Vsf(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));
        acc4 = Q6_Vqf32_vadd_Vqf32Vsf(acc4, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out4, vdot), zero));
        acc5 = Q6_Vqf32_vadd_Vqf32Vsf(acc5, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out5, vdot), zero));
        acc6 = Q6_Vqf32_vadd_Vqf32Vsf(acc6, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out6, vdot), zero));
        acc7 = Q6_Vqf32_vadd_Vqf32Vsf(acc7, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out7, vdot), zero));
    }

    HVX_Vector_x4 accA = { .v = {
        Q6_Vsf_equals_Vqf32(acc0), Q6_Vsf_equals_Vqf32(acc1),
        Q6_Vsf_equals_Vqf32(acc2), Q6_Vsf_equals_Vqf32(acc3)
    } };
    HVX_Vector_x4 accB = { .v = {
        Q6_Vsf_equals_Vqf32(acc4), Q6_Vsf_equals_Vqf32(acc5),
        Q6_Vsf_equals_Vqf32(acc6), Q6_Vsf_equals_Vqf32(acc7)
    } };
    HVX_Vector rA = hvx_vec_reduce_sum_f32x4(accA);
    HVX_Vector rB = hvx_vec_reduce_sum_f32x4(accB);
    HVX_VectorPred q16 = Q6_Q_vsetq2_R(16);
    return Q6_V_vmux_QVV(q16, rA, Q6_V_vror_VR(rB, 128 - 16));
}

static __attribute__((noinline)) HVX_Vector gdn_mul_scalar_dot8_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3, float * restrict dst4,
        float * restrict dst5, float * restrict dst6, float * restrict dst7,
        HVX_Vector vmul, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    HVX_Vector acc4 = Q6_V_vzero();
    HVX_Vector acc5 = Q6_V_vzero();
    HVX_Vector acc6 = Q6_V_vzero();
    HVX_Vector acc7 = Q6_V_vzero();
    const HVX_Vector v_ftz = Q6_V_vsplat_R(GDN_FTZ_MIN_SH1);

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + i * epv), vmul), v_ftz);
        HVX_Vector out1 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + i * epv), vmul), v_ftz);
        HVX_Vector out2 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + i * epv), vmul), v_ftz);
        HVX_Vector out3 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + i * epv), vmul), v_ftz);

        hvx_vmemu(dst0 + i * epv) = out0;
        hvx_vmemu(dst1 + i * epv) = out1;
        hvx_vmemu(dst2 + i * epv) = out2;
        hvx_vmemu(dst3 + i * epv) = out3;

        acc0 = Q6_Vqf32_vadd_Vqf32Vsf(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = Q6_Vqf32_vadd_Vqf32Vsf(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = Q6_Vqf32_vadd_Vqf32Vsf(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = Q6_Vqf32_vadd_Vqf32Vsf(acc3, hvx_vec_mul_f32_f32(out3, vdot));

        HVX_Vector out4 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst4 + i * epv), vmul), v_ftz);
        HVX_Vector out5 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst5 + i * epv), vmul), v_ftz);
        HVX_Vector out6 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst6 + i * epv), vmul), v_ftz);
        HVX_Vector out7 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst7 + i * epv), vmul), v_ftz);

        hvx_vmemu(dst4 + i * epv) = out4;
        hvx_vmemu(dst5 + i * epv) = out5;
        hvx_vmemu(dst6 + i * epv) = out6;
        hvx_vmemu(dst7 + i * epv) = out7;

        acc4 = Q6_Vqf32_vadd_Vqf32Vsf(acc4, hvx_vec_mul_f32_f32(out4, vdot));
        acc5 = Q6_Vqf32_vadd_Vqf32Vsf(acc5, hvx_vec_mul_f32_f32(out5, vdot));
        acc6 = Q6_Vqf32_vadd_Vqf32Vsf(acc6, hvx_vec_mul_f32_f32(out6, vdot));
        acc7 = Q6_Vqf32_vadd_Vqf32Vsf(acc7, hvx_vec_mul_f32_f32(out7, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + off), vmul), v_ftz);
        HVX_Vector out1 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + off), vmul), v_ftz);
        HVX_Vector out2 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + off), vmul), v_ftz);
        HVX_Vector out3 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + off), vmul), v_ftz);

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), out0);
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), out1);
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), out2);
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), out3);

        acc0 = Q6_Vqf32_vadd_Vqf32Vsf(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = Q6_Vqf32_vadd_Vqf32Vsf(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = Q6_Vqf32_vadd_Vqf32Vsf(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = Q6_Vqf32_vadd_Vqf32Vsf(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));

        HVX_Vector out4 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst4 + off), vmul), v_ftz);
        HVX_Vector out5 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst5 + off), vmul), v_ftz);
        HVX_Vector out6 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst6 + off), vmul), v_ftz);
        HVX_Vector out7 = gdn_ftz_f32_v(hvx_vec_mul_f32_f32(hvx_vmemu(dst7 + off), vmul), v_ftz);

        hvx_vec_store_u(dst4 + off, nloe * sizeof(float), out4);
        hvx_vec_store_u(dst5 + off, nloe * sizeof(float), out5);
        hvx_vec_store_u(dst6 + off, nloe * sizeof(float), out6);
        hvx_vec_store_u(dst7 + off, nloe * sizeof(float), out7);

        acc4 = Q6_Vqf32_vadd_Vqf32Vsf(acc4, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out4, vdot), zero));
        acc5 = Q6_Vqf32_vadd_Vqf32Vsf(acc5, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out5, vdot), zero));
        acc6 = Q6_Vqf32_vadd_Vqf32Vsf(acc6, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out6, vdot), zero));
        acc7 = Q6_Vqf32_vadd_Vqf32Vsf(acc7, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out7, vdot), zero));
    }

    HVX_Vector_x4 accA = { .v = {
        Q6_Vsf_equals_Vqf32(acc0), Q6_Vsf_equals_Vqf32(acc1),
        Q6_Vsf_equals_Vqf32(acc2), Q6_Vsf_equals_Vqf32(acc3)
    } };
    HVX_Vector_x4 accB = { .v = {
        Q6_Vsf_equals_Vqf32(acc4), Q6_Vsf_equals_Vqf32(acc5),
        Q6_Vsf_equals_Vqf32(acc6), Q6_Vsf_equals_Vqf32(acc7)
    } };
    HVX_Vector rA = hvx_vec_reduce_sum_f32x4(accA);
    HVX_Vector rB = hvx_vec_reduce_sum_f32x4(accB);
    HVX_VectorPred q16 = Q6_Q_vsetq2_R(16);
    return Q6_V_vmux_QVV(q16, rA, Q6_V_vror_VR(rB, 128 - 16));
}

static __attribute__((noinline)) HVX_Vector gdn_add_scaled_dot8_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3, float * restrict dst4,
        float * restrict dst5, float * restrict dst6, float * restrict dst7,
        const HVX_Vector * restrict src, HVX_Vector vscale,
        const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    HVX_Vector acc4 = Q6_V_vzero();
    HVX_Vector acc5 = Q6_V_vzero();
    HVX_Vector acc6 = Q6_V_vzero();
    HVX_Vector acc7 = Q6_V_vzero();
    const HVX_Vector scale0 = hvx_vec_repl_f32(vscale);
    const HVX_Vector scale1 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 1 * sizeof(float)));
    const HVX_Vector scale2 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 2 * sizeof(float)));
    const HVX_Vector scale3 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 3 * sizeof(float)));
    const HVX_Vector scale4 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 4 * sizeof(float)));
    const HVX_Vector scale5 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 5 * sizeof(float)));
    const HVX_Vector scale6 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 6 * sizeof(float)));
    const HVX_Vector scale7 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 7 * sizeof(float)));

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vs   = src[i];
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = hvx_vec_add_f32_f32(hvx_vmemu(dst0 + i * epv), hvx_vec_mul_f32_f32(vs, scale0));
        HVX_Vector out1 = hvx_vec_add_f32_f32(hvx_vmemu(dst1 + i * epv), hvx_vec_mul_f32_f32(vs, scale1));
        HVX_Vector out2 = hvx_vec_add_f32_f32(hvx_vmemu(dst2 + i * epv), hvx_vec_mul_f32_f32(vs, scale2));
        HVX_Vector out3 = hvx_vec_add_f32_f32(hvx_vmemu(dst3 + i * epv), hvx_vec_mul_f32_f32(vs, scale3));
        HVX_Vector out4 = hvx_vec_add_f32_f32(hvx_vmemu(dst4 + i * epv), hvx_vec_mul_f32_f32(vs, scale4));
        HVX_Vector out5 = hvx_vec_add_f32_f32(hvx_vmemu(dst5 + i * epv), hvx_vec_mul_f32_f32(vs, scale5));
        HVX_Vector out6 = hvx_vec_add_f32_f32(hvx_vmemu(dst6 + i * epv), hvx_vec_mul_f32_f32(vs, scale6));
        HVX_Vector out7 = hvx_vec_add_f32_f32(hvx_vmemu(dst7 + i * epv), hvx_vec_mul_f32_f32(vs, scale7));

        hvx_vmemu(dst0 + i * epv) = gdn_ftz_f32(out0);
        hvx_vmemu(dst1 + i * epv) = gdn_ftz_f32(out1);
        hvx_vmemu(dst2 + i * epv) = gdn_ftz_f32(out2);
        hvx_vmemu(dst3 + i * epv) = gdn_ftz_f32(out3);
        hvx_vmemu(dst4 + i * epv) = gdn_ftz_f32(out4);
        hvx_vmemu(dst5 + i * epv) = gdn_ftz_f32(out5);
        hvx_vmemu(dst6 + i * epv) = gdn_ftz_f32(out6);
        hvx_vmemu(dst7 + i * epv) = gdn_ftz_f32(out7);

        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(out3, vdot));
        acc4 = hvx_vec_add_f32_f32(acc4, hvx_vec_mul_f32_f32(out4, vdot));
        acc5 = hvx_vec_add_f32_f32(acc5, hvx_vec_mul_f32_f32(out5, vdot));
        acc6 = hvx_vec_add_f32_f32(acc6, hvx_vec_mul_f32_f32(out6, vdot));
        acc7 = hvx_vec_add_f32_f32(acc7, hvx_vec_mul_f32_f32(out7, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vs   = src[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = hvx_vec_add_f32_f32(hvx_vmemu(dst0 + off), hvx_vec_mul_f32_f32(vs, scale0));
        HVX_Vector out1 = hvx_vec_add_f32_f32(hvx_vmemu(dst1 + off), hvx_vec_mul_f32_f32(vs, scale1));
        HVX_Vector out2 = hvx_vec_add_f32_f32(hvx_vmemu(dst2 + off), hvx_vec_mul_f32_f32(vs, scale2));
        HVX_Vector out3 = hvx_vec_add_f32_f32(hvx_vmemu(dst3 + off), hvx_vec_mul_f32_f32(vs, scale3));
        HVX_Vector out4 = hvx_vec_add_f32_f32(hvx_vmemu(dst4 + off), hvx_vec_mul_f32_f32(vs, scale4));
        HVX_Vector out5 = hvx_vec_add_f32_f32(hvx_vmemu(dst5 + off), hvx_vec_mul_f32_f32(vs, scale5));
        HVX_Vector out6 = hvx_vec_add_f32_f32(hvx_vmemu(dst6 + off), hvx_vec_mul_f32_f32(vs, scale6));
        HVX_Vector out7 = hvx_vec_add_f32_f32(hvx_vmemu(dst7 + off), hvx_vec_mul_f32_f32(vs, scale7));

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), gdn_ftz_f32(out0));
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), gdn_ftz_f32(out1));
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), gdn_ftz_f32(out2));
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), gdn_ftz_f32(out3));
        hvx_vec_store_u(dst4 + off, nloe * sizeof(float), gdn_ftz_f32(out4));
        hvx_vec_store_u(dst5 + off, nloe * sizeof(float), gdn_ftz_f32(out5));
        hvx_vec_store_u(dst6 + off, nloe * sizeof(float), gdn_ftz_f32(out6));
        hvx_vec_store_u(dst7 + off, nloe * sizeof(float), gdn_ftz_f32(out7));

        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));
        acc4 = hvx_vec_add_f32_f32(acc4, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out4, vdot), zero));
        acc5 = hvx_vec_add_f32_f32(acc5, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out5, vdot), zero));
        acc6 = hvx_vec_add_f32_f32(acc6, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out6, vdot), zero));
        acc7 = hvx_vec_add_f32_f32(acc7, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out7, vdot), zero));
    }

    HVX_Vector_x4 accA = { .v = { acc0, acc1, acc2, acc3 } };
    HVX_Vector_x4 accB = { .v = { acc4, acc5, acc6, acc7 } };
    HVX_Vector rA = hvx_vec_reduce_sum_f32x4(accA);
    HVX_Vector rB = hvx_vec_reduce_sum_f32x4(accB);
    HVX_VectorPred q16 = Q6_Q_vsetq2_R(16);
    return Q6_V_vmux_QVV(q16, rA, Q6_V_vror_VR(rB, 128 - 16));
}

static __attribute__((noinline)) void gdn_add_scaled_f32(float * restrict dst,
        const HVX_Vector * restrict src, HVX_Vector vscale, uint32_t n) {
    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vd  = hvx_vmemu(dst + i * epv);
        HVX_Vector out = gdn_ftz_f32(hvx_vec_add_f32_f32(vd, hvx_vec_mul_f32_f32(src[i], vscale)));
        hvx_vmemu(dst + i * epv) = out;
    }
    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector out = gdn_ftz_f32(hvx_vec_add_f32_f32(hvx_vmemu(dst + off), hvx_vec_mul_f32_f32(src[nvec], vscale)));
        hvx_vec_store_u(dst + off, nloe * sizeof(float), out);
    }
}

static __attribute__((noinline)) void gdn_add_scaled4_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3,
        const HVX_Vector * restrict src, HVX_Vector vscale, uint32_t n) {
    const HVX_Vector scale0 = hvx_vec_repl_f32(vscale);
    const HVX_Vector scale1 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 1 * sizeof(float)));
    const HVX_Vector scale2 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 2 * sizeof(float)));
    const HVX_Vector scale3 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 3 * sizeof(float)));

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vs = src[i];
        hvx_vmemu(dst0 + i * epv) = gdn_ftz_f32(hvx_vec_add_f32_f32(hvx_vmemu(dst0 + i * epv), hvx_vec_mul_f32_f32(vs, scale0)));
        hvx_vmemu(dst1 + i * epv) = gdn_ftz_f32(hvx_vec_add_f32_f32(hvx_vmemu(dst1 + i * epv), hvx_vec_mul_f32_f32(vs, scale1)));
        hvx_vmemu(dst2 + i * epv) = gdn_ftz_f32(hvx_vec_add_f32_f32(hvx_vmemu(dst2 + i * epv), hvx_vec_mul_f32_f32(vs, scale2)));
        hvx_vmemu(dst3 + i * epv) = gdn_ftz_f32(hvx_vec_add_f32_f32(hvx_vmemu(dst3 + i * epv), hvx_vec_mul_f32_f32(vs, scale3)));
    }
    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vs = src[nvec];
        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), gdn_ftz_f32(hvx_vec_add_f32_f32(hvx_vmemu(dst0 + off), hvx_vec_mul_f32_f32(vs, scale0))));
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), gdn_ftz_f32(hvx_vec_add_f32_f32(hvx_vmemu(dst1 + off), hvx_vec_mul_f32_f32(vs, scale1))));
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), gdn_ftz_f32(hvx_vec_add_f32_f32(hvx_vmemu(dst2 + off), hvx_vec_mul_f32_f32(vs, scale2))));
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), gdn_ftz_f32(hvx_vec_add_f32_f32(hvx_vmemu(dst3 + off), hvx_vec_mul_f32_f32(vs, scale3))));
    }
}

static __attribute__((noinline)) void gdn_add_scaled8_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3, float * restrict dst4,
        float * restrict dst5, float * restrict dst6, float * restrict dst7,
        const HVX_Vector * restrict src, HVX_Vector vscale, uint32_t n) {
    const HVX_Vector scale0 = hvx_vec_repl_f32(vscale);
    const HVX_Vector scale1 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 1 * sizeof(float)));
    const HVX_Vector scale2 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 2 * sizeof(float)));
    const HVX_Vector scale3 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 3 * sizeof(float)));
    const HVX_Vector scale4 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 4 * sizeof(float)));
    const HVX_Vector scale5 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 5 * sizeof(float)));
    const HVX_Vector scale6 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 6 * sizeof(float)));
    const HVX_Vector scale7 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 7 * sizeof(float)));

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vs = src[i];
        hvx_vmemu(dst0 + i * epv) = gdn_ftz_f32(hvx_vec_add_f32_f32(hvx_vmemu(dst0 + i * epv), hvx_vec_mul_f32_f32(vs, scale0)));
        hvx_vmemu(dst1 + i * epv) = gdn_ftz_f32(hvx_vec_add_f32_f32(hvx_vmemu(dst1 + i * epv), hvx_vec_mul_f32_f32(vs, scale1)));
        hvx_vmemu(dst2 + i * epv) = gdn_ftz_f32(hvx_vec_add_f32_f32(hvx_vmemu(dst2 + i * epv), hvx_vec_mul_f32_f32(vs, scale2)));
        hvx_vmemu(dst3 + i * epv) = gdn_ftz_f32(hvx_vec_add_f32_f32(hvx_vmemu(dst3 + i * epv), hvx_vec_mul_f32_f32(vs, scale3)));
        hvx_vmemu(dst4 + i * epv) = gdn_ftz_f32(hvx_vec_add_f32_f32(hvx_vmemu(dst4 + i * epv), hvx_vec_mul_f32_f32(vs, scale4)));
        hvx_vmemu(dst5 + i * epv) = gdn_ftz_f32(hvx_vec_add_f32_f32(hvx_vmemu(dst5 + i * epv), hvx_vec_mul_f32_f32(vs, scale5)));
        hvx_vmemu(dst6 + i * epv) = gdn_ftz_f32(hvx_vec_add_f32_f32(hvx_vmemu(dst6 + i * epv), hvx_vec_mul_f32_f32(vs, scale6)));
        hvx_vmemu(dst7 + i * epv) = gdn_ftz_f32(hvx_vec_add_f32_f32(hvx_vmemu(dst7 + i * epv), hvx_vec_mul_f32_f32(vs, scale7)));
    }
    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vs = src[nvec];
        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), gdn_ftz_f32(hvx_vec_add_f32_f32(hvx_vmemu(dst0 + off), hvx_vec_mul_f32_f32(vs, scale0))));
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), gdn_ftz_f32(hvx_vec_add_f32_f32(hvx_vmemu(dst1 + off), hvx_vec_mul_f32_f32(vs, scale1))));
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), gdn_ftz_f32(hvx_vec_add_f32_f32(hvx_vmemu(dst2 + off), hvx_vec_mul_f32_f32(vs, scale2))));
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), gdn_ftz_f32(hvx_vec_add_f32_f32(hvx_vmemu(dst3 + off), hvx_vec_mul_f32_f32(vs, scale3))));
        hvx_vec_store_u(dst4 + off, nloe * sizeof(float), gdn_ftz_f32(hvx_vec_add_f32_f32(hvx_vmemu(dst4 + off), hvx_vec_mul_f32_f32(vs, scale4))));
        hvx_vec_store_u(dst5 + off, nloe * sizeof(float), gdn_ftz_f32(hvx_vec_add_f32_f32(hvx_vmemu(dst5 + off), hvx_vec_mul_f32_f32(vs, scale5))));
        hvx_vec_store_u(dst6 + off, nloe * sizeof(float), gdn_ftz_f32(hvx_vec_add_f32_f32(hvx_vmemu(dst6 + off), hvx_vec_mul_f32_f32(vs, scale6))));
        hvx_vec_store_u(dst7 + off, nloe * sizeof(float), gdn_ftz_f32(hvx_vec_add_f32_f32(hvx_vmemu(dst7 + off), hvx_vec_mul_f32_f32(vs, scale7))));
    }
}

static __attribute__((noinline)) HVX_Vector gdn_dot_f32(const float * restrict src,
        const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc = Q6_V_vzero();
    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(hvx_vmemu(src + i * epv), dot[i]));
    }
    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();
        acc = hvx_vec_add_f32_f32(acc, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src + off), dot[nvec]), zero));
    }
    return hvx_vec_reduce_sum_f32(acc);
}

static __attribute__((noinline)) HVX_Vector gdn_dot4_f32(const float * restrict src0, const float * restrict src1,
        const float * restrict src2, const float * restrict src3,
        const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vdot = dot[i];
        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(hvx_vmemu(src0 + i * epv), vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(hvx_vmemu(src1 + i * epv), vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(hvx_vmemu(src2 + i * epv), vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(hvx_vmemu(src3 + i * epv), vdot));
    }
    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();
        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src0 + off), vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src1 + off), vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src2 + off), vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src3 + off), vdot), zero));
    }

    HVX_Vector_x4 acc = { .v = { acc0, acc1, acc2, acc3 } };
    return hvx_vec_reduce_sum_f32x4(acc);
}

static __attribute__((noinline)) HVX_Vector gdn_dot8_f32(const float * restrict src0, const float * restrict src1,
        const float * restrict src2, const float * restrict src3, const float * restrict src4,
        const float * restrict src5, const float * restrict src6, const float * restrict src7,
        const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    HVX_Vector acc4 = Q6_V_vzero();
    HVX_Vector acc5 = Q6_V_vzero();
    HVX_Vector acc6 = Q6_V_vzero();
    HVX_Vector acc7 = Q6_V_vzero();

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vdot = dot[i];
        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(hvx_vmemu(src0 + i * epv), vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(hvx_vmemu(src1 + i * epv), vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(hvx_vmemu(src2 + i * epv), vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(hvx_vmemu(src3 + i * epv), vdot));
        acc4 = hvx_vec_add_f32_f32(acc4, hvx_vec_mul_f32_f32(hvx_vmemu(src4 + i * epv), vdot));
        acc5 = hvx_vec_add_f32_f32(acc5, hvx_vec_mul_f32_f32(hvx_vmemu(src5 + i * epv), vdot));
        acc6 = hvx_vec_add_f32_f32(acc6, hvx_vec_mul_f32_f32(hvx_vmemu(src6 + i * epv), vdot));
        acc7 = hvx_vec_add_f32_f32(acc7, hvx_vec_mul_f32_f32(hvx_vmemu(src7 + i * epv), vdot));
    }
    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();
        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src0 + off), vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src1 + off), vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src2 + off), vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src3 + off), vdot), zero));
        acc4 = hvx_vec_add_f32_f32(acc4, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src4 + off), vdot), zero));
        acc5 = hvx_vec_add_f32_f32(acc5, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src5 + off), vdot), zero));
        acc6 = hvx_vec_add_f32_f32(acc6, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src6 + off), vdot), zero));
        acc7 = hvx_vec_add_f32_f32(acc7, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(hvx_vmemu(src7 + off), vdot), zero));
    }

    HVX_Vector_x4 accA = { .v = { acc0, acc1, acc2, acc3 } };
    HVX_Vector_x4 accB = { .v = { acc4, acc5, acc6, acc7 } };
    HVX_Vector rA = hvx_vec_reduce_sum_f32x4(accA);
    HVX_Vector rB = hvx_vec_reduce_sum_f32x4(accB);
    HVX_VectorPred q16 = Q6_Q_vsetq2_R(16);
    return Q6_V_vmux_QVV(q16, rA, Q6_V_vror_VR(rB, 128 - 16));
}

static __attribute__((noinline)) HVX_Vector gdn_scale_add_dot_f32(float * restrict dst, HVX_Vector vgate,
        const HVX_Vector * restrict src, HVX_Vector vscale,
        const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc = Q6_V_vzero();
    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vd   = hvx_vec_mul_f32_f32(hvx_vmemu(dst + i * epv), vgate);
        HVX_Vector out  = hvx_vec_add_f32_f32(vd, hvx_vec_mul_f32_f32(src[i], vscale));
        hvx_vmemu(dst + i * epv) = gdn_ftz_f32(out);
        acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(out, dot[i]));
    }
    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();
        HVX_Vector vd   = hvx_vec_mul_f32_f32(hvx_vmemu(dst + off), vgate);
        HVX_Vector out  = hvx_vec_add_f32_f32(vd, hvx_vec_mul_f32_f32(src[nvec], vscale));
        hvx_vec_store_u(dst + off, nloe * sizeof(float), gdn_ftz_f32(out));
        acc = hvx_vec_add_f32_f32(acc, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out, dot[nvec]), zero));
    }
    return hvx_vec_reduce_sum_f32(acc);
}

static __attribute__((noinline)) HVX_Vector gdn_scale_add_dot4_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3, HVX_Vector vgate,
        const HVX_Vector * restrict src, HVX_Vector vscale,
        const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    const HVX_Vector scale0 = hvx_vec_repl_f32(vscale);
    const HVX_Vector scale1 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 1 * sizeof(float)));
    const HVX_Vector scale2 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 2 * sizeof(float)));
    const HVX_Vector scale3 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 3 * sizeof(float)));

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vs   = src[i];
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + i * epv), vgate), hvx_vec_mul_f32_f32(vs, scale0));
        HVX_Vector out1 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + i * epv), vgate), hvx_vec_mul_f32_f32(vs, scale1));
        HVX_Vector out2 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + i * epv), vgate), hvx_vec_mul_f32_f32(vs, scale2));
        HVX_Vector out3 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + i * epv), vgate), hvx_vec_mul_f32_f32(vs, scale3));

        hvx_vmemu(dst0 + i * epv) = gdn_ftz_f32(out0);
        hvx_vmemu(dst1 + i * epv) = gdn_ftz_f32(out1);
        hvx_vmemu(dst2 + i * epv) = gdn_ftz_f32(out2);
        hvx_vmemu(dst3 + i * epv) = gdn_ftz_f32(out3);

        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(out3, vdot));
    }
    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vs   = src[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + off), vgate), hvx_vec_mul_f32_f32(vs, scale0));
        HVX_Vector out1 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + off), vgate), hvx_vec_mul_f32_f32(vs, scale1));
        HVX_Vector out2 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + off), vgate), hvx_vec_mul_f32_f32(vs, scale2));
        HVX_Vector out3 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + off), vgate), hvx_vec_mul_f32_f32(vs, scale3));

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), gdn_ftz_f32(out0));
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), gdn_ftz_f32(out1));
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), gdn_ftz_f32(out2));
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), gdn_ftz_f32(out3));

        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));
    }

    HVX_Vector_x4 acc = { .v = { acc0, acc1, acc2, acc3 } };
    return hvx_vec_reduce_sum_f32x4(acc);
}

static __attribute__((noinline)) HVX_VectorPair gdn_scale_add_dual_dot_f32(float * restrict dst, HVX_Vector vgate,
        const HVX_Vector * restrict src, HVX_Vector vscale,
        const HVX_Vector * restrict dot_q, const HVX_Vector * restrict dot_k, uint32_t n) {
    HVX_Vector acc_q = Q6_V_vzero();
    HVX_Vector acc_k = Q6_V_vzero();
    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vd  = hvx_vec_mul_f32_f32(hvx_vmemu(dst + i * epv), vgate);
        HVX_Vector out = hvx_vec_add_f32_f32(vd, hvx_vec_mul_f32_f32(src[i], vscale));
        hvx_vmemu(dst + i * epv) = gdn_ftz_f32(out);
        acc_q = hvx_vec_add_f32_f32(acc_q, hvx_vec_mul_f32_f32(out, dot_q[i]));
        acc_k = hvx_vec_add_f32_f32(acc_k, hvx_vec_mul_f32_f32(out, dot_k[i]));
    }
    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();
        HVX_Vector vd  = hvx_vec_mul_f32_f32(hvx_vmemu(dst + off), vgate);
        HVX_Vector out = hvx_vec_add_f32_f32(vd, hvx_vec_mul_f32_f32(src[nvec], vscale));
        hvx_vec_store_u(dst + off, nloe * sizeof(float), gdn_ftz_f32(out));
        acc_q = hvx_vec_add_f32_f32(acc_q, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out, dot_q[nvec]), zero));
        acc_k = hvx_vec_add_f32_f32(acc_k, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out, dot_k[nvec]), zero));
    }
    return Q6_W_vcombine_VV(hvx_vec_reduce_sum_f32(acc_k), hvx_vec_reduce_sum_f32(acc_q));
}

static __attribute__((noinline)) HVX_VectorPair gdn_scale_add_dual_dot4_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3, HVX_Vector vgate,
        const HVX_Vector * restrict src, HVX_Vector vscale,
        const HVX_Vector * restrict dot_q, const HVX_Vector * restrict dot_k, uint32_t n) {
    HVX_Vector aq0 = Q6_V_vzero();
    HVX_Vector aq1 = Q6_V_vzero();
    HVX_Vector aq2 = Q6_V_vzero();
    HVX_Vector aq3 = Q6_V_vzero();
    HVX_Vector ak0 = Q6_V_vzero();
    HVX_Vector ak1 = Q6_V_vzero();
    HVX_Vector ak2 = Q6_V_vzero();
    HVX_Vector ak3 = Q6_V_vzero();
    const HVX_Vector scale0 = hvx_vec_repl_f32(vscale);
    const HVX_Vector scale1 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 1 * sizeof(float)));
    const HVX_Vector scale2 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 2 * sizeof(float)));
    const HVX_Vector scale3 = hvx_vec_repl_f32(Q6_V_vror_VR(vscale, 3 * sizeof(float)));

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vs = src[i];
        HVX_Vector vq = dot_q[i];
        HVX_Vector vk = dot_k[i];

        HVX_Vector out0 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + i * epv), vgate), hvx_vec_mul_f32_f32(vs, scale0));
        HVX_Vector out1 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + i * epv), vgate), hvx_vec_mul_f32_f32(vs, scale1));
        HVX_Vector out2 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + i * epv), vgate), hvx_vec_mul_f32_f32(vs, scale2));
        HVX_Vector out3 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + i * epv), vgate), hvx_vec_mul_f32_f32(vs, scale3));

        hvx_vmemu(dst0 + i * epv) = gdn_ftz_f32(out0);
        hvx_vmemu(dst1 + i * epv) = gdn_ftz_f32(out1);
        hvx_vmemu(dst2 + i * epv) = gdn_ftz_f32(out2);
        hvx_vmemu(dst3 + i * epv) = gdn_ftz_f32(out3);

        aq0 = hvx_vec_add_f32_f32(aq0, hvx_vec_mul_f32_f32(out0, vq));
        aq1 = hvx_vec_add_f32_f32(aq1, hvx_vec_mul_f32_f32(out1, vq));
        aq2 = hvx_vec_add_f32_f32(aq2, hvx_vec_mul_f32_f32(out2, vq));
        aq3 = hvx_vec_add_f32_f32(aq3, hvx_vec_mul_f32_f32(out3, vq));

        ak0 = hvx_vec_add_f32_f32(ak0, hvx_vec_mul_f32_f32(out0, vk));
        ak1 = hvx_vec_add_f32_f32(ak1, hvx_vec_mul_f32_f32(out1, vk));
        ak2 = hvx_vec_add_f32_f32(ak2, hvx_vec_mul_f32_f32(out2, vk));
        ak3 = hvx_vec_add_f32_f32(ak3, hvx_vec_mul_f32_f32(out3, vk));
    }
    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vs = src[nvec];
        HVX_Vector vq = dot_q[nvec];
        HVX_Vector vk = dot_k[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + off), vgate), hvx_vec_mul_f32_f32(vs, scale0));
        HVX_Vector out1 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + off), vgate), hvx_vec_mul_f32_f32(vs, scale1));
        HVX_Vector out2 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + off), vgate), hvx_vec_mul_f32_f32(vs, scale2));
        HVX_Vector out3 = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + off), vgate), hvx_vec_mul_f32_f32(vs, scale3));

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), gdn_ftz_f32(out0));
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), gdn_ftz_f32(out1));
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), gdn_ftz_f32(out2));
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), gdn_ftz_f32(out3));

        aq0 = hvx_vec_add_f32_f32(aq0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vq), zero));
        aq1 = hvx_vec_add_f32_f32(aq1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vq), zero));
        aq2 = hvx_vec_add_f32_f32(aq2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vq), zero));
        aq3 = hvx_vec_add_f32_f32(aq3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vq), zero));

        ak0 = hvx_vec_add_f32_f32(ak0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vk), zero));
        ak1 = hvx_vec_add_f32_f32(ak1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vk), zero));
        ak2 = hvx_vec_add_f32_f32(ak2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vk), zero));
        ak3 = hvx_vec_add_f32_f32(ak3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vk), zero));
    }

    HVX_Vector_x4 acc_q = { .v = { aq0, aq1, aq2, aq3 } };
    HVX_Vector_x4 acc_k = { .v = { ak0, ak1, ak2, ak3 } };
    return Q6_W_vcombine_VV(hvx_vec_reduce_sum_f32x4(acc_k), hvx_vec_reduce_sum_f32x4(acc_q));
}

static inline HVX_Vector gdn_clamp_f16_range_f32(HVX_Vector v, HVX_Vector v_min, HVX_Vector v_max) {
    HVX_VectorPred p_gt = Q6_Q_vcmp_gt_VsfVsf(v, v_max);
    v = Q6_V_vmux_QVV(p_gt, v_max, v);
    HVX_VectorPred p_lt = Q6_Q_vcmp_gt_VsfVsf(v_min, v);
    return Q6_V_vmux_QVV(p_lt, v_min, v);
}

static inline HVX_Vector hvx_vec_load_u(const void * restrict src, uint32_t n) {
    const HVX_Vector * restrict vsrc = (const HVX_Vector *) ((uintptr_t) src & ~(uintptr_t) 127);
    const uint32_t left_off  = (uint32_t) ((uintptr_t) src & 127);
    const uint32_t right_off = left_off + n;
    HVX_Vector v = (right_off > 128) ? Q6_V_valign_VVR(vsrc[1], vsrc[0], left_off) : Q6_V_vror_VR(vsrc[0], left_off);
    return Q6_V_vand_QV(Q6_Q_vsetq2_R(n), v);
}

static __attribute__((noinline)) void gdn_load_vec_f16_to_f32(HVX_Vector * restrict dst, const void * restrict src, uint32_t n) {
    const __fp16 * restrict s16 = (const __fp16 *) src;
    const uint32_t n64 = n / 64;
    const uint32_t rem = n % 64;
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0; i < n64; ++i) {
        HVX_VectorPair p = hvx_vec_f16_to_f32(hvx_vmemu(s16 + i * 64));
        dst[2 * i + 0] = Q6_V_lo_W(p);
        dst[2 * i + 1] = Q6_V_hi_W(p);
    }
    if (rem) {
        HVX_VectorPair p = hvx_vec_f16_to_f32(hvx_vec_load_u(s16 + n64 * 64, rem * sizeof(__fp16)));
        dst[2 * n64 + 0] = Q6_V_lo_W(p);
        dst[2 * n64 + 1] = Q6_V_hi_W(p);
    }
}

static __attribute__((noinline)) void gdn_load_vec_f32(HVX_Vector * restrict dst, const void * restrict src, uint32_t n) {
    const float * restrict s32 = (const float *) src;
    const uint32_t n32 = n / 32;
    const uint32_t rem = n % 32;
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0; i < n32; ++i) {
        dst[i] = gdn_ftz_f32(hvx_vmemu(s32 + i * 32));
    }
    if (rem) {
        dst[n32] = gdn_ftz_f32(hvx_vec_load_u(s32 + n32 * 32, rem * sizeof(float)));
    }
}

static __attribute__((noinline)) void gdn_store_vec_f16(void * restrict dst, const HVX_Vector * restrict src, uint32_t n) {
    __fp16 * restrict d16 = (__fp16 *) dst;
    const HVX_Vector v_min = hvx_vec_splat_f32(-65504.0f);
    const HVX_Vector v_max = hvx_vec_splat_f32(65504.0f);
    const uint32_t n64 = n / 64;
    const uint32_t rem = n % 64;
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0; i < n64; ++i) {
        HVX_Vector v0 = gdn_clamp_f16_range_f32(src[2 * i + 0], v_min, v_max);
        HVX_Vector v1 = gdn_clamp_f16_range_f32(src[2 * i + 1], v_min, v_max);
        hvx_vmemu(d16 + i * 64) = hvx_vec_f32_to_f16(v0, v1);
    }
    if (rem) {
        HVX_Vector v0 = gdn_clamp_f16_range_f32(src[2 * n64 + 0], v_min, v_max);
        HVX_Vector v1 = (rem > 32) ? gdn_clamp_f16_range_f32(src[2 * n64 + 1], v_min, v_max) : Q6_V_vzero();
        hvx_vec_store_u(d16 + n64 * 64, rem * sizeof(__fp16), hvx_vec_f32_to_f16(v0, v1));
    }
}

static __attribute__((noinline)) void gdn_store_vec_f32(void * restrict dst, const HVX_Vector * restrict src, uint32_t n) {
    float * restrict d32 = (float *) dst;
    const uint32_t n32 = n / 32;
    const uint32_t rem = n % 32;
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0; i < n32; ++i) {
        hvx_vmemu(d32 + i * 32) = src[i];
    }
    if (rem) {
        hvx_vec_store_u(d32 + n32 * 32, rem * sizeof(float), src[n32]);
    }
}

static __attribute__((noinline)) HVX_Vector gdn_vec_exp_f32(HVX_Vector v) {
    return gdn_ftz_f32(hvx_vec_exp_f32(v));
}

static __attribute__((noinline)) void gdn_step_kda_f32(
    const struct htp_gdn_context * gctx,
    float * restrict s_work,
    void * restrict attn_out,
    const void * restrict q_t,
    const void * restrict k_t,
    const void * restrict v_t,
    const float * restrict g_t,
    const float * restrict beta_t,
    HVX_Vector * restrict vtcm_scratch,
    float scale,
    uint32_t S_k,
    uint32_t S_v,
    const void * restrict k_next,
    bool has_memory
) {
    (void) k_next;
    (void) has_memory;
    const uint32_t epv  = 128 / sizeof(float);
    const uint32_t nvec = S_k / epv;
    const uint32_t nloe = S_k % epv;

    HVX_Vector * restrict vq  = vtcm_scratch + 0;
    HVX_Vector * restrict vk  = vtcm_scratch + 4;
    HVX_Vector * restrict vg  = vtcm_scratch + 8;
    float * restrict v_buf    = (float *) (vtcm_scratch + 12);
    float * restrict out_buf  = (float *) (vtcm_scratch + 16);

    gctx->load_q(vq, q_t, S_k);
    gctx->load_k(vk, k_t, S_k);
    gctx->load_v((HVX_Vector *) v_buf, v_t, S_v);

    for (uint32_t i = 0; i < nvec; ++i) {
        vg[i] = gdn_vec_exp_f32(hvx_vmemu(g_t + i * epv));
    }
    if (nloe) {
        vg[nvec] = gdn_vec_exp_f32(hvx_vec_load_u(g_t + nvec * epv, nloe * sizeof(float)));
    }

    int32_t beta_bits  = Q6_R_vextract_VR(gdn_ftz_f32(hvx_vec_repl_f32(hvx_vmemu(beta_t))), 0);
    int32_t scale_bits = 0;
    memcpy(&scale_bits, &scale, sizeof(scale_bits));

    uint32_t j = 0;
    for (; j + 8 <= S_v; j += 8) {
        float * row0 = s_work + (j + 0) * S_k;
        float * row1 = s_work + (j + 1) * S_k;
        float * row2 = s_work + (j + 2) * S_k;
        float * row3 = s_work + (j + 3) * S_k;
        float * row4 = s_work + (j + 4) * S_k;
        float * row5 = s_work + (j + 5) * S_k;
        float * row6 = s_work + (j + 6) * S_k;
        float * row7 = s_work + (j + 7) * S_k;

        HVX_Vector vsums = gdn_mul_dot8_f32(row0, row1, row2, row3, row4, row5, row6, row7,
                                            vg, vk, S_k);

        HVX_Vector vv_t   = hvx_vmemu(v_buf + j);
        HVX_Vector diff   = hvx_vec_sub_f32_f32(vv_t, vsums);
        HVX_Vector vdelta = gdn_ftz_f32_nosink(hvx_vec_mul_f32_f32(diff, gdn_splat_nosink(beta_bits)));

        HVX_Vector vattn = gdn_add_scaled_dot8_f32(row0, row1, row2, row3, row4, row5, row6, row7,
                                                   vk, vdelta, vq, S_k);

        HVX_Vector res_attn = hvx_vec_mul_f32_f32(vattn, gdn_splat_nosink(scale_bits));
        hvx_vec_store_u(out_buf + j, 8 * sizeof(float), res_attn);
    }
    for (; j + 4 <= S_v; j += 4) {
        float * row0 = s_work + (j + 0) * S_k;
        float * row1 = s_work + (j + 1) * S_k;
        float * row2 = s_work + (j + 2) * S_k;
        float * row3 = s_work + (j + 3) * S_k;

        HVX_Vector vsums = gdn_mul_dot4_f32(row0, row1, row2, row3, vg, vk, S_k);

        HVX_Vector vv_t   = hvx_vmemu(v_buf + j);
        HVX_Vector diff   = hvx_vec_sub_f32_f32(vv_t, vsums);
        HVX_Vector vdelta = gdn_ftz_f32_nosink(hvx_vec_mul_f32_f32(diff, gdn_splat_nosink(beta_bits)));

        HVX_Vector vattn = gdn_add_scaled_dot4_f32(row0, row1, row2, row3, vk, vdelta, vq, S_k);

        HVX_Vector res_attn = hvx_vec_mul_f32_f32(vattn, gdn_splat_nosink(scale_bits));
        hvx_vec_store_u(out_buf + j, 4 * sizeof(float), res_attn);
    }
    for (; j < S_v; ++j) {
        float * row = s_work + j * S_k;
        HVX_Vector vsum = gdn_mul_dot_f32(row, vg, vk, S_k);
        HVX_Vector vv_t = hvx_vec_repl_f32(hvx_vmemu(v_buf + j));
        HVX_Vector vdj  = gdn_ftz_f32_nosink(hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, vsum), gdn_splat_nosink(beta_bits)));
        HVX_Vector vres = gdn_add_scaled_dot_f32(row, vk, vdj, vq, S_k);
        hvx_vec_store_u(out_buf + j, sizeof(float), hvx_vec_mul_f32_f32(vres, gdn_splat_nosink(scale_bits)));
    }

    gctx->store_out(attn_out, (const HVX_Vector *) out_buf, S_v);
}

static inline HVX_Vector gdn_reduce_sum_qf32x4(HVX_Vector v0, HVX_Vector v1, HVX_Vector v2, HVX_Vector v3) {
    HVX_VectorPair p01 = Q6_W_vshuff_VVR(v1, v0, 4);
    HVX_VectorPair p23 = Q6_W_vshuff_VVR(v3, v2, 4);
    HVX_Vector s01     = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p01), Q6_V_hi_W(p01));
    HVX_Vector s23     = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p23), Q6_V_hi_W(p23));
    HVX_VectorPair p   = Q6_W_vshuff_VVR(s23, s01, 8);
    HVX_Vector s       = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
    s                  = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 16));
    s                  = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 32));
    s                  = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 64));
    return Q6_Vsf_equals_Vqf32(s);
}

static inline HVX_Vector gdn_reduce_sum_qf32x2(HVX_Vector v0, HVX_Vector v1) {
    HVX_VectorPair p01 = Q6_W_vshuff_VVR(v1, v0, 4);
    HVX_Vector s       = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p01), Q6_V_hi_W(p01));
    s                  = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 8));
    s                  = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 16));
    s                  = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 32));
    s                  = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 64));
    return Q6_Vsf_equals_Vqf32(s);
}

static inline HVX_Vector gdn_reduce_sum_qf32x1(HVX_Vector s) {
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 4));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 8));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 16));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 32));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 64));
    return Q6_Vsf_equals_Vqf32(s);
}

// Specialized aligned S_v == 128 single-token scalar-gate GDN step
// Decouples dot(S, q) from S_new update via dot(g*S + d*k, q) = g*dot(S, q) + d*dot(k, q)
static __attribute__((noinline)) void gdn_step_scalar_f32_128(
    float * restrict s_work,
    float * restrict out_buf,
    const HVX_Vector * restrict vk,
    const HVX_Vector * restrict vq,
    const float * restrict v_buf,
    HVX_Vector vgate,
    HVX_Vector vbeta,
    HVX_Vector vscale
) {
    uint32_t delta_buf[128] __attribute__((aligned(128)));
    const HVX_Vector v_ftz = Q6_V_vsplat_R(GDN_FTZ_MIN_SH1);

    // Pass 1: dot(S, k) -> delta_buf[0..127] with only k0..k3 pinned.
    {
        const HVX_Vector k0 = vk[0], k1 = vk[1], k2 = vk[2], k3 = vk[3];
        for (uint32_t jb = 0; jb < 128; jb += 32) {
            HVX_Vector vmem_chunk = Q6_V_vzero();
            #pragma clang loop unroll(disable)
            for (uint32_t off = 0; off < 32; off += 4) {
                const uint32_t j = jb + off;
                const HVX_Vector * restrict r0 = (const HVX_Vector *) (s_work + (j + 0) * 128);
                const HVX_Vector * restrict r1 = (const HVX_Vector *) (s_work + (j + 1) * 128);
                const HVX_Vector * restrict r2 = (const HVX_Vector *) (s_work + (j + 2) * 128);
                const HVX_Vector * restrict r3 = (const HVX_Vector *) (s_work + (j + 3) * 128);

                HVX_Vector m0 = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0[0], k0), Q6_Vqf32_vmpy_VsfVsf(r0[1], k1)),
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0[2], k2), Q6_Vqf32_vmpy_VsfVsf(r0[3], k3)));
                HVX_Vector m1 = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1[0], k0), Q6_Vqf32_vmpy_VsfVsf(r1[1], k1)),
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1[2], k2), Q6_Vqf32_vmpy_VsfVsf(r1[3], k3)));
                HVX_Vector m2 = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r2[0], k0), Q6_Vqf32_vmpy_VsfVsf(r2[1], k1)),
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r2[2], k2), Q6_Vqf32_vmpy_VsfVsf(r2[3], k3)));
                HVX_Vector m3 = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r3[0], k0), Q6_Vqf32_vmpy_VsfVsf(r3[1], k1)),
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r3[2], k2), Q6_Vqf32_vmpy_VsfVsf(r3[3], k3)));

                vmem_chunk = Q6_V_vmux_QVV(Q6_Q_vsetq_R(off * sizeof(float)), vmem_chunk, gdn_reduce_sum_qf32x4(m0, m1, m2, m3));
            }
            HVX_Vector vv = hvx_vmem(v_buf + jb);
            HVX_Vector vd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVqf32(vv, Q6_Vqf32_vmpy_VsfVsf(vmem_chunk, vgate))), vbeta));
            hvx_vmem(delta_buf + jb) = gdn_ftz_f32_v(vd, v_ftz);
        }
    }

    // Pass 2: compute dot(S, q) in parallel with S update, then combine with delta * dot(k, q).
    {
        const HVX_Vector k0 = vk[0], k1 = vk[1], k2 = vk[2], k3 = vk[3];
        const HVX_Vector q0 = vq[0], q1 = vq[1], q2 = vq[2], q3 = vq[3];
        const uint32_t gate_u = (uint32_t) Q6_R_vextract_VR(vgate, 0);
        const HVX_Vector vkq = gdn_ftz_f32_v(gdn_reduce_sum_qf32x1(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(k0, q0), Q6_Vqf32_vmpy_VsfVsf(k1, q1)),
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(k2, q2), Q6_Vqf32_vmpy_VsfVsf(k3, q3)))), v_ftz);
        for (uint32_t jb = 0; jb < 128; jb += 32) {
            HVX_Vector vsq = Q6_V_vzero();
            #pragma clang loop unroll(disable)
            for (uint32_t off = 0; off < 32; off += 4) {
                const uint32_t j = jb + off;
                HVX_Vector a[4];
                for (uint32_t t = 0; t < 4; ++t) {
                    HVX_Vector * restrict r = (HVX_Vector *) (s_work + (j + t) * 128);
                    const uint32_t dj = delta_buf[j + t];
                    const HVX_Vector s0 = r[0], s1 = r[1], s2 = r[2], s3 = r[3];
                    a[t] = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, q0), Q6_Vqf32_vmpy_VsfVsf(s1, q1)),
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s2, q2), Q6_Vqf32_vmpy_VsfVsf(s3, q3)));
                    HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(s0, gate_u), hvx_vec_qf32_mul_sf_scalar(k0, dj)));
                    HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(s1, gate_u), hvx_vec_qf32_mul_sf_scalar(k1, dj)));
                    HVX_Vector o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(s2, gate_u), hvx_vec_qf32_mul_sf_scalar(k2, dj)));
                    HVX_Vector o3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(s3, gate_u), hvx_vec_qf32_mul_sf_scalar(k3, dj)));
                    r[0] = gdn_ftz_f32_v(o0, v_ftz);
                    r[1] = gdn_ftz_f32_v(o1, v_ftz);
                    r[2] = gdn_ftz_f32_v(o2, v_ftz);
                    r[3] = gdn_ftz_f32_v(o3, v_ftz);
                }
                vsq = Q6_V_vmux_QVV(Q6_Q_vsetq_R(off * sizeof(float)), vsq, gdn_reduce_sum_qf32x4(a[0], a[1], a[2], a[3]));
            }
            const HVX_Vector vd = hvx_vmem(delta_buf + jb);
            const HVX_Vector vout = gdn_ftz_f32_v(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(gdn_ftz_f32_v(vsq, v_ftz), vgate), Q6_Vqf32_vmpy_VsfVsf(vd, vkq))), v_ftz);
            hvx_vmem(out_buf + jb) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vout, vscale));
        }
    }
}

// Specialized aligned S_v == 128 Pass 1 (read-only dot to seed mem_buf for multi-token tile)
static __attribute__((noinline)) void gdn_dot_f32_128(
    const float * restrict s_work,
    float * restrict mem_buf,
    const HVX_Vector * restrict vk
) {
    const HVX_Vector k0 = vk[0], k1 = vk[1], k2 = vk[2], k3 = vk[3];

    for (uint32_t jb = 0; jb < 128; jb += 32) {
        HVX_Vector vmem_chunk = Q6_V_vzero();
        #pragma clang loop unroll(disable)
        for (uint32_t off = 0; off < 32; off += 4) {
            const uint32_t j = jb + off;
            const HVX_Vector * restrict r0 = (const HVX_Vector *) (s_work + (j + 0) * 128);
            const HVX_Vector * restrict r1 = (const HVX_Vector *) (s_work + (j + 1) * 128);
            const HVX_Vector * restrict r2 = (const HVX_Vector *) (s_work + (j + 2) * 128);
            const HVX_Vector * restrict r3 = (const HVX_Vector *) (s_work + (j + 3) * 128);

            HVX_Vector m0 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0[0], k0), Q6_Vqf32_vmpy_VsfVsf(r0[1], k1)),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0[2], k2), Q6_Vqf32_vmpy_VsfVsf(r0[3], k3)));
            HVX_Vector m1 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1[0], k0), Q6_Vqf32_vmpy_VsfVsf(r1[1], k1)),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1[2], k2), Q6_Vqf32_vmpy_VsfVsf(r1[3], k3)));
            HVX_Vector m2 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r2[0], k0), Q6_Vqf32_vmpy_VsfVsf(r2[1], k1)),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r2[2], k2), Q6_Vqf32_vmpy_VsfVsf(r2[3], k3)));
            HVX_Vector m3 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r3[0], k0), Q6_Vqf32_vmpy_VsfVsf(r3[1], k1)),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r3[2], k2), Q6_Vqf32_vmpy_VsfVsf(r3[3], k3)));

            vmem_chunk = Q6_V_vmux_QVV(Q6_Q_vsetq_R(off * sizeof(float)), vmem_chunk, gdn_reduce_sum_qf32x4(m0, m1, m2, m3));
        }
        hvx_vmem(mem_buf + jb) = vmem_chunk;
    }
}

// Specialized aligned S_v == 128 multi-token dual-dot step
// Processes 2 rows per iteration to keep stack frame small while overlapping dot(S, q)/dot(S, k_next) with S update
static __attribute__((noinline)) void gdn_step_scalar_dual_f32_128(
    float * restrict s_work,
    float * restrict out_buf,
    float * restrict mem_buf,
    const HVX_Vector * restrict vk,
    const HVX_Vector * restrict vq,
    const HVX_Vector * restrict vk_next,
    const float * restrict v_buf,
    HVX_Vector vgate,
    HVX_Vector vbeta,
    HVX_Vector vscale
) {
    const HVX_Vector v_ftz = Q6_V_vsplat_R(GDN_FTZ_MIN_SH1);
    const uint32_t gate_u = (uint32_t) Q6_R_vextract_VR(vgate, 0);
    const HVX_Vector vkq = gdn_ftz_f32_v(gdn_reduce_sum_qf32x1(Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vk[0], vq[0]), Q6_Vqf32_vmpy_VsfVsf(vk[1], vq[1])),
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vk[2], vq[2]), Q6_Vqf32_vmpy_VsfVsf(vk[3], vq[3])))), v_ftz);
    const HVX_Vector vkkn = gdn_ftz_f32_v(gdn_reduce_sum_qf32x1(Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vk[0], vk_next[0]), Q6_Vqf32_vmpy_VsfVsf(vk[1], vk_next[1])),
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vk[2], vk_next[2]), Q6_Vqf32_vmpy_VsfVsf(vk[3], vk_next[3])))), v_ftz);
    uint32_t delta_chunk[32] __attribute__((aligned(128)));

    for (uint32_t jb = 0; jb < 128; jb += 32) {
        HVX_Vector vsq = Q6_V_vzero();
        HVX_Vector vsn = Q6_V_vzero();
        const HVX_Vector vd = gdn_ftz_f32_v(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVqf32(hvx_vmem(v_buf + jb), Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(mem_buf + jb), vgate))), vbeta)), v_ftz);
        hvx_vmem(delta_chunk) = vd;

        #pragma clang loop unroll(disable)
        for (uint32_t off = 0; off < 32; off += 2) {
            const uint32_t j = jb + off;
            HVX_Vector * restrict r0 = (HVX_Vector *) (s_work + (j + 0) * 128);
            HVX_Vector * restrict r1 = (HVX_Vector *) (s_work + (j + 1) * 128);
            const uint32_t d0 = delta_chunk[off + 0];
            const uint32_t d1 = delta_chunk[off + 1];

            const HVX_Vector s00 = r0[0], s01 = r0[1], s02 = r0[2], s03 = r0[3];
            HVX_Vector aq0 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s00, vq[0]), Q6_Vqf32_vmpy_VsfVsf(s01, vq[1])),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s02, vq[2]), Q6_Vqf32_vmpy_VsfVsf(s03, vq[3])));
            HVX_Vector ak0 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s00, vk_next[0]), Q6_Vqf32_vmpy_VsfVsf(s01, vk_next[1])),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s02, vk_next[2]), Q6_Vqf32_vmpy_VsfVsf(s03, vk_next[3])));
            HVX_Vector o00 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(s00, gate_u), hvx_vec_qf32_mul_sf_scalar(vk[0], d0)));
            HVX_Vector o01 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(s01, gate_u), hvx_vec_qf32_mul_sf_scalar(vk[1], d0)));
            HVX_Vector o02 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(s02, gate_u), hvx_vec_qf32_mul_sf_scalar(vk[2], d0)));
            HVX_Vector o03 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(s03, gate_u), hvx_vec_qf32_mul_sf_scalar(vk[3], d0)));
            r0[0] = gdn_ftz_f32_v(o00, v_ftz);
            r0[1] = gdn_ftz_f32_v(o01, v_ftz);
            r0[2] = gdn_ftz_f32_v(o02, v_ftz);
            r0[3] = gdn_ftz_f32_v(o03, v_ftz);

            const HVX_Vector s10 = r1[0], s11 = r1[1], s12 = r1[2], s13 = r1[3];
            HVX_Vector aq1 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s10, vq[0]), Q6_Vqf32_vmpy_VsfVsf(s11, vq[1])),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s12, vq[2]), Q6_Vqf32_vmpy_VsfVsf(s13, vq[3])));
            HVX_Vector ak1 = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s10, vk_next[0]), Q6_Vqf32_vmpy_VsfVsf(s11, vk_next[1])),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s12, vk_next[2]), Q6_Vqf32_vmpy_VsfVsf(s13, vk_next[3])));
            HVX_Vector o10 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(s10, gate_u), hvx_vec_qf32_mul_sf_scalar(vk[0], d1)));
            HVX_Vector o11 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(s11, gate_u), hvx_vec_qf32_mul_sf_scalar(vk[1], d1)));
            HVX_Vector o12 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(s12, gate_u), hvx_vec_qf32_mul_sf_scalar(vk[2], d1)));
            HVX_Vector o13 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(s13, gate_u), hvx_vec_qf32_mul_sf_scalar(vk[3], d1)));
            r1[0] = gdn_ftz_f32_v(o10, v_ftz);
            r1[1] = gdn_ftz_f32_v(o11, v_ftz);
            r1[2] = gdn_ftz_f32_v(o12, v_ftz);
            r1[3] = gdn_ftz_f32_v(o13, v_ftz);

            HVX_VectorPred q_off = Q6_Q_vsetq_R(off * sizeof(float));
            vsq = Q6_V_vmux_QVV(q_off, vsq, gdn_reduce_sum_qf32x2(aq0, aq1));
            vsn = Q6_V_vmux_QVV(q_off, vsn, gdn_reduce_sum_qf32x2(ak0, ak1));
        }

        const HVX_Vector vout = gdn_ftz_f32_v(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(gdn_ftz_f32_v(vsq, v_ftz), vgate), Q6_Vqf32_vmpy_VsfVsf(vd, vkq))), v_ftz);
        hvx_vmem(out_buf + jb) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vout, vscale));
        hvx_vmem(mem_buf + jb) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(gdn_ftz_f32_v(vsn, v_ftz), vgate), Q6_Vqf32_vmpy_VsfVsf(vd, vkkn)));
    }
}

// Specialized aligned S_v == 128 final token step (has_memory && !k_next)
static __attribute__((noinline)) void gdn_step_scalar_final_f32_128(
    float * restrict s_work,
    float * restrict out_buf,
    const float * restrict mem_buf,
    const HVX_Vector * restrict vk,
    const HVX_Vector * restrict vq,
    const float * restrict v_buf,
    HVX_Vector vgate,
    HVX_Vector vbeta,
    HVX_Vector vscale
) {
    const HVX_Vector k0 = vk[0], k1 = vk[1], k2 = vk[2], k3 = vk[3];
    const HVX_Vector q0 = vq[0], q1 = vq[1], q2 = vq[2], q3 = vq[3];
    const HVX_Vector v_ftz = Q6_V_vsplat_R(GDN_FTZ_MIN_SH1);
    const HVX_Vector vkq = gdn_ftz_f32_v(gdn_reduce_sum_qf32x1(Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(k0, q0), Q6_Vqf32_vmpy_VsfVsf(k1, q1)),
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(k2, q2), Q6_Vqf32_vmpy_VsfVsf(k3, q3)))), v_ftz);
    uint32_t delta_chunk[32] __attribute__((aligned(128)));

    for (uint32_t jb = 0; jb < 128; jb += 32) {
        HVX_Vector vsq = Q6_V_vzero();
        const HVX_Vector vmem_in  = hvx_vmem(mem_buf + jb);
        const HVX_Vector vv_chunk = hvx_vmem(v_buf + jb);
        const HVX_Vector vd = gdn_ftz_f32_v(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVqf32(vv_chunk, Q6_Vqf32_vmpy_VsfVsf(vmem_in, vgate))), vbeta)), v_ftz);
        hvx_vmem(delta_chunk) = vd;

        #pragma clang loop unroll(disable)
        for (uint32_t off = 0; off < 32; off += 4) {
            const uint32_t j = jb + off;
            HVX_Vector a[4];
            for (uint32_t t = 0; t < 4; ++t) {
                HVX_Vector * restrict r = (HVX_Vector *) (s_work + (j + t) * 128);
                const uint32_t dj = delta_chunk[off + t];
                const HVX_Vector s0 = r[0], s1 = r[1], s2 = r[2], s3 = r[3];
                a[t] = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, q0), Q6_Vqf32_vmpy_VsfVsf(s1, q1)),
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s2, q2), Q6_Vqf32_vmpy_VsfVsf(s3, q3)));
                HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, vgate), hvx_vec_qf32_mul_sf_scalar(k0, dj)));
                HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1, vgate), hvx_vec_qf32_mul_sf_scalar(k1, dj)));
                HVX_Vector o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s2, vgate), hvx_vec_qf32_mul_sf_scalar(k2, dj)));
                HVX_Vector o3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s3, vgate), hvx_vec_qf32_mul_sf_scalar(k3, dj)));
                r[0] = gdn_ftz_f32_v(o0, v_ftz);
                r[1] = gdn_ftz_f32_v(o1, v_ftz);
                r[2] = gdn_ftz_f32_v(o2, v_ftz);
                r[3] = gdn_ftz_f32_v(o3, v_ftz);
            }
            vsq = Q6_V_vmux_QVV(Q6_Q_vsetq_R(off * sizeof(float)), vsq, gdn_reduce_sum_qf32x4(a[0], a[1], a[2], a[3]));
        }

        const HVX_Vector vout = gdn_ftz_f32_v(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(gdn_ftz_f32_v(vsq, v_ftz), vgate), Q6_Vqf32_vmpy_VsfVsf(vd, vkq))), v_ftz);
        hvx_vmem(out_buf + jb) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vout, vscale));
    }
}

// Specialized aligned S_k == 64, S_v == 32 single-token scalar-gate GDN step
static __attribute__((noinline)) void gdn_step_scalar_f32_64x32(
    float * restrict s_work,
    float * restrict out_buf,
    const HVX_Vector * restrict vk,
    const HVX_Vector * restrict vq,
    const float * restrict v_buf,
    HVX_Vector vgate,
    HVX_Vector vbeta,
    HVX_Vector vscale
) {
    uint32_t delta_buf[32] __attribute__((aligned(128)));
    const HVX_Vector v_ftz = Q6_V_vsplat_R(GDN_FTZ_MIN_SH1);
    const HVX_Vector k0 = vk[0], k1 = vk[1];
    const HVX_Vector q0 = vq[0], q1 = vq[1];
    const uint32_t gate_u = (uint32_t) Q6_R_vextract_VR(vgate, 0);

    // Pass 1: dot(S, k) for all 32 rows (1 HVX vector total)
    HVX_Vector vmem = Q6_V_vzero();
    #pragma clang loop unroll(disable)
    for (uint32_t off = 0; off < 32; off += 4) {
        const HVX_Vector * restrict r0 = (const HVX_Vector *) (s_work + (off + 0) * 64);
        const HVX_Vector * restrict r1 = (const HVX_Vector *) (s_work + (off + 1) * 64);
        const HVX_Vector * restrict r2 = (const HVX_Vector *) (s_work + (off + 2) * 64);
        const HVX_Vector * restrict r3 = (const HVX_Vector *) (s_work + (off + 3) * 64);

        HVX_Vector m0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0[0], k0), Q6_Vqf32_vmpy_VsfVsf(r0[1], k1));
        HVX_Vector m1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1[0], k0), Q6_Vqf32_vmpy_VsfVsf(r1[1], k1));
        HVX_Vector m2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r2[0], k0), Q6_Vqf32_vmpy_VsfVsf(r2[1], k1));
        HVX_Vector m3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r3[0], k0), Q6_Vqf32_vmpy_VsfVsf(r3[1], k1));

        vmem = Q6_V_vmux_QVV(Q6_Q_vsetq_R(off * sizeof(float)), vmem, gdn_reduce_sum_qf32x4(m0, m1, m2, m3));
    }
    const HVX_Vector vv = hvx_vmem(v_buf);
    const HVX_Vector vd = gdn_ftz_f32_v(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVqf32(vv, Q6_Vqf32_vmpy_VsfVsf(vmem, vgate))), vbeta)), v_ftz);
    hvx_vmem(delta_buf) = vd;

    // Pass 2: dot(S, q) overlapped with S_new = g*S + delta*k
    const HVX_Vector vkq = gdn_ftz_f32_v(gdn_reduce_sum_qf32x1(Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(k0, q0), Q6_Vqf32_vmpy_VsfVsf(k1, q1))), v_ftz);
    HVX_Vector vsq = Q6_V_vzero();
    #pragma clang loop unroll(disable)
    for (uint32_t off = 0; off < 32; off += 4) {
        HVX_Vector a[4];
        for (uint32_t t = 0; t < 4; ++t) {
            HVX_Vector * restrict r = (HVX_Vector *) (s_work + (off + t) * 64);
            const uint32_t dj = delta_buf[off + t];
            const HVX_Vector s0 = r[0], s1 = r[1];
            a[t] = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, q0), Q6_Vqf32_vmpy_VsfVsf(s1, q1));
            HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(s0, gate_u), hvx_vec_qf32_mul_sf_scalar(k0, dj)));
            HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(s1, gate_u), hvx_vec_qf32_mul_sf_scalar(k1, dj)));
            r[0] = gdn_ftz_f32_v(o0, v_ftz);
            r[1] = gdn_ftz_f32_v(o1, v_ftz);
        }
        vsq = Q6_V_vmux_QVV(Q6_Q_vsetq_R(off * sizeof(float)), vsq, gdn_reduce_sum_qf32x4(a[0], a[1], a[2], a[3]));
    }
    const HVX_Vector vout = gdn_ftz_f32_v(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(gdn_ftz_f32_v(vsq, v_ftz), vgate), Q6_Vqf32_vmpy_VsfVsf(vd, vkq))), v_ftz);
    hvx_vmem(out_buf) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vout, vscale));
}

// Specialized aligned S_k == 64, S_v == 32 Pass 1 seed dot
static __attribute__((noinline)) void gdn_dot_f32_64x32(
    const float * restrict s_work,
    float * restrict mem_buf,
    const HVX_Vector * restrict vk
) {
    const HVX_Vector k0 = vk[0], k1 = vk[1];
    HVX_Vector vmem = Q6_V_vzero();
    #pragma clang loop unroll(disable)
    for (uint32_t off = 0; off < 32; off += 4) {
        const HVX_Vector * restrict r0 = (const HVX_Vector *) (s_work + (off + 0) * 64);
        const HVX_Vector * restrict r1 = (const HVX_Vector *) (s_work + (off + 1) * 64);
        const HVX_Vector * restrict r2 = (const HVX_Vector *) (s_work + (off + 2) * 64);
        const HVX_Vector * restrict r3 = (const HVX_Vector *) (s_work + (off + 3) * 64);

        HVX_Vector m0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0[0], k0), Q6_Vqf32_vmpy_VsfVsf(r0[1], k1));
        HVX_Vector m1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1[0], k0), Q6_Vqf32_vmpy_VsfVsf(r1[1], k1));
        HVX_Vector m2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r2[0], k0), Q6_Vqf32_vmpy_VsfVsf(r2[1], k1));
        HVX_Vector m3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r3[0], k0), Q6_Vqf32_vmpy_VsfVsf(r3[1], k1));

        vmem = Q6_V_vmux_QVV(Q6_Q_vsetq_R(off * sizeof(float)), vmem, gdn_reduce_sum_qf32x4(m0, m1, m2, m3));
    }
    hvx_vmem(mem_buf) = vmem;
}

// Specialized aligned S_k == 64, S_v == 32 multi-token dual-dot step (all k, q, k_next pinned in HVX regs)
static __attribute__((noinline)) void gdn_step_scalar_dual_f32_64x32(
    float * restrict s_work,
    float * restrict out_buf,
    float * restrict mem_buf,
    const HVX_Vector * restrict vk,
    const HVX_Vector * restrict vq,
    const HVX_Vector * restrict vk_next,
    const float * restrict v_buf,
    HVX_Vector vgate,
    HVX_Vector vbeta,
    HVX_Vector vscale
) {
    const HVX_Vector v_ftz = Q6_V_vsplat_R(GDN_FTZ_MIN_SH1);
    const HVX_Vector k0 = vk[0], k1 = vk[1];
    const HVX_Vector q0 = vq[0], q1 = vq[1];
    const HVX_Vector kn0 = vk_next[0], kn1 = vk_next[1];
    const uint32_t gate_u = (uint32_t) Q6_R_vextract_VR(vgate, 0);

    const HVX_Vector vkq = gdn_ftz_f32_v(gdn_reduce_sum_qf32x1(Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(k0, q0), Q6_Vqf32_vmpy_VsfVsf(k1, q1))), v_ftz);
    const HVX_Vector vkkn = gdn_ftz_f32_v(gdn_reduce_sum_qf32x1(Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(k0, kn0), Q6_Vqf32_vmpy_VsfVsf(k1, kn1))), v_ftz);

    uint32_t delta_chunk[32] __attribute__((aligned(128)));
    const HVX_Vector vd = gdn_ftz_f32_v(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVqf32(hvx_vmem(v_buf), Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(mem_buf), vgate))), vbeta)), v_ftz);
    hvx_vmem(delta_chunk) = vd;

    HVX_Vector vsq = Q6_V_vzero();
    HVX_Vector vsn = Q6_V_vzero();
    #pragma clang loop unroll(disable)
    for (uint32_t off = 0; off < 32; off += 4) {
        HVX_Vector aq[4], ak[4];
        for (uint32_t t = 0; t < 4; ++t) {
            HVX_Vector * restrict r = (HVX_Vector *) (s_work + (off + t) * 64);
            const uint32_t dj = delta_chunk[off + t];
            const HVX_Vector s0 = r[0], s1 = r[1];
            aq[t] = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, q0), Q6_Vqf32_vmpy_VsfVsf(s1, q1));
            ak[t] = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, kn0), Q6_Vqf32_vmpy_VsfVsf(s1, kn1));
            HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(s0, gate_u), hvx_vec_qf32_mul_sf_scalar(k0, dj)));
            HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(s1, gate_u), hvx_vec_qf32_mul_sf_scalar(k1, dj)));
            r[0] = gdn_ftz_f32_v(o0, v_ftz);
            r[1] = gdn_ftz_f32_v(o1, v_ftz);
        }
        HVX_VectorPred q_off = Q6_Q_vsetq_R(off * sizeof(float));
        vsq = Q6_V_vmux_QVV(q_off, vsq, gdn_reduce_sum_qf32x4(aq[0], aq[1], aq[2], aq[3]));
        vsn = Q6_V_vmux_QVV(q_off, vsn, gdn_reduce_sum_qf32x4(ak[0], ak[1], ak[2], ak[3]));
    }

    const HVX_Vector vout = gdn_ftz_f32_v(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(gdn_ftz_f32_v(vsq, v_ftz), vgate), Q6_Vqf32_vmpy_VsfVsf(vd, vkq))), v_ftz);
    hvx_vmem(out_buf) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vout, vscale));
    hvx_vmem(mem_buf) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(gdn_ftz_f32_v(vsn, v_ftz), vgate), Q6_Vqf32_vmpy_VsfVsf(vd, vkkn)));
}

// Specialized aligned S_k == 64, S_v == 32 final token step (has_memory && !k_next)
static __attribute__((noinline)) void gdn_step_scalar_final_f32_64x32(
    float * restrict s_work,
    float * restrict out_buf,
    const float * restrict mem_buf,
    const HVX_Vector * restrict vk,
    const HVX_Vector * restrict vq,
    const float * restrict v_buf,
    HVX_Vector vgate,
    HVX_Vector vbeta,
    HVX_Vector vscale
) {
    const HVX_Vector v_ftz = Q6_V_vsplat_R(GDN_FTZ_MIN_SH1);
    const HVX_Vector k0 = vk[0], k1 = vk[1];
    const HVX_Vector q0 = vq[0], q1 = vq[1];
    const uint32_t gate_u = (uint32_t) Q6_R_vextract_VR(vgate, 0);

    const HVX_Vector vkq = gdn_ftz_f32_v(gdn_reduce_sum_qf32x1(Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(k0, q0), Q6_Vqf32_vmpy_VsfVsf(k1, q1))), v_ftz);

    uint32_t delta_chunk[32] __attribute__((aligned(128)));
    const HVX_Vector vd = gdn_ftz_f32_v(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVqf32(hvx_vmem(v_buf), Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(mem_buf), vgate))), vbeta)), v_ftz);
    hvx_vmem(delta_chunk) = vd;

    HVX_Vector vsq = Q6_V_vzero();
    #pragma clang loop unroll(disable)
    for (uint32_t off = 0; off < 32; off += 4) {
        HVX_Vector a[4];
        for (uint32_t t = 0; t < 4; ++t) {
            HVX_Vector * restrict r = (HVX_Vector *) (s_work + (off + t) * 64);
            const uint32_t dj = delta_chunk[off + t];
            const HVX_Vector s0 = r[0], s1 = r[1];
            a[t] = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, q0), Q6_Vqf32_vmpy_VsfVsf(s1, q1));
            HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(s0, gate_u), hvx_vec_qf32_mul_sf_scalar(k0, dj)));
            HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(hvx_vec_qf32_mul_sf_scalar(s1, gate_u), hvx_vec_qf32_mul_sf_scalar(k1, dj)));
            r[0] = gdn_ftz_f32_v(o0, v_ftz);
            r[1] = gdn_ftz_f32_v(o1, v_ftz);
        }
        vsq = Q6_V_vmux_QVV(Q6_Q_vsetq_R(off * sizeof(float)), vsq, gdn_reduce_sum_qf32x4(a[0], a[1], a[2], a[3]));
    }

    const HVX_Vector vout = gdn_ftz_f32_v(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(gdn_ftz_f32_v(vsq, v_ftz), vgate), Q6_Vqf32_vmpy_VsfVsf(vd, vkq))), v_ftz);
    hvx_vmem(out_buf) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vout, vscale));
}

static __attribute__((noinline)) void gdn_step_scalar_f32_generic(
    const struct htp_gdn_context * gctx,
    float * restrict s_work,
    void * restrict attn_out,
    const void * restrict q_t,
    const void * restrict k_t,
    const void * restrict v_t,
    const float * restrict g_t,
    const float * restrict beta_t,
    HVX_Vector * restrict vtcm_scratch,
    float scale,
    uint32_t S_k,
    uint32_t S_v,
    const void * restrict k_next,
    bool has_memory
) {
    HVX_Vector * restrict vq      = vtcm_scratch + 0;
    HVX_Vector * restrict vk      = vtcm_scratch + 4;
    HVX_Vector * restrict vk_next = vtcm_scratch + 8;
    float * restrict v_buf        = (float *) (vtcm_scratch + 12);
    float * restrict out_buf      = (float *) (vtcm_scratch + 16);
    float * restrict mem_buf      = (float *) (vtcm_scratch + 20);

    gctx->load_q(vq, q_t, S_k);
    gctx->load_k(vk, k_t, S_k);
    gctx->load_v((HVX_Vector *) v_buf, v_t, S_v);

    // keep scalar bits in GPRs so noinline dot/update calls do not spill HVX splats
    const int32_t gate_bits = Q6_R_vextract_VR(gdn_vec_exp_f32(hvx_vec_repl_f32(hvx_vmemu(g_t))), 0);
    const int32_t beta_bits = Q6_R_vextract_VR(gdn_ftz_f32(hvx_vec_repl_f32(hvx_vmemu(beta_t))), 0);
    int32_t       scale_bits = 0;
    memcpy(&scale_bits, &scale, sizeof(scale_bits));

    if (!has_memory) {
        if (!k_next) {
            uint32_t j = 0;
            for (; j + 8 <= S_v; j += 8) {
                float * row0 = s_work + (j + 0) * S_k;
                float * row1 = s_work + (j + 1) * S_k;
                float * row2 = s_work + (j + 2) * S_k;
                float * row3 = s_work + (j + 3) * S_k;
                float * row4 = s_work + (j + 4) * S_k;
                float * row5 = s_work + (j + 5) * S_k;
                float * row6 = s_work + (j + 6) * S_k;
                float * row7 = s_work + (j + 7) * S_k;

                HVX_Vector vmem   = gdn_dot8_f32(row0, row1, row2, row3, row4, row5, row6, row7, vk, S_k);
                HVX_Vector vv_t   = hvx_vmemu(v_buf + j);
                HVX_Vector vgate  = gdn_splat_nosink(gate_bits);
                HVX_Vector vdelta = gdn_ftz_f32_nosink(hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, hvx_vec_mul_f32_f32(vmem, vgate)), gdn_splat_nosink(beta_bits)));
                *(HVX_Vector *) mem_buf = Q6_V_vror_VR(vdelta, 4 * sizeof(float));

                HVX_Vector vattn0 = gdn_scale_add_dot4_f32(row0, row1, row2, row3, vgate, vk, vdelta, vq, S_k);
                hvx_vec_store_u(out_buf + j + 0, 4 * sizeof(float), hvx_vec_mul_f32_f32(vattn0, gdn_splat_nosink(scale_bits)));

                HVX_Vector vdelta1 = *(const HVX_Vector *) mem_buf;
                HVX_Vector vattn1  = gdn_scale_add_dot4_f32(row4, row5, row6, row7, gdn_splat_nosink(gate_bits), vk, vdelta1, vq, S_k);
                hvx_vec_store_u(out_buf + j + 4, 4 * sizeof(float), hvx_vec_mul_f32_f32(vattn1, gdn_splat_nosink(scale_bits)));
            }
            for (; j + 4 <= S_v; j += 4) {
                float * row0 = s_work + (j + 0) * S_k;
                float * row1 = s_work + (j + 1) * S_k;
                float * row2 = s_work + (j + 2) * S_k;
                float * row3 = s_work + (j + 3) * S_k;

                HVX_Vector vmem   = gdn_dot4_f32(row0, row1, row2, row3, vk, S_k);
                HVX_Vector vv_t   = hvx_vmemu(v_buf + j);
                HVX_Vector vgate  = gdn_splat_nosink(gate_bits);
                HVX_Vector vdelta = gdn_ftz_f32_nosink(hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, hvx_vec_mul_f32_f32(vmem, vgate)), gdn_splat_nosink(beta_bits)));

                HVX_Vector vattn = gdn_scale_add_dot4_f32(row0, row1, row2, row3, vgate, vk, vdelta, vq, S_k);
                hvx_vec_store_u(out_buf + j, 4 * sizeof(float), hvx_vec_mul_f32_f32(vattn, gdn_splat_nosink(scale_bits)));
            }
            for (; j < S_v; ++j) {
                float * row      = s_work + j * S_k;
                HVX_Vector vmem  = gdn_dot_f32(row, vk, S_k);
                HVX_Vector vv_t  = hvx_vec_repl_f32(hvx_vmemu(v_buf + j));
                HVX_Vector vgate = gdn_splat_nosink(gate_bits);
                HVX_Vector vdj   = gdn_ftz_f32_nosink(hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, hvx_vec_mul_f32_f32(vmem, vgate)), gdn_splat_nosink(beta_bits)));
                HVX_Vector vres  = gdn_scale_add_dot_f32(row, vgate, vk, vdj, vq, S_k);
                hvx_vec_store_u(out_buf + j, sizeof(float), hvx_vec_mul_f32_f32(vres, gdn_splat_nosink(scale_bits)));
            }
            gctx->store_out(attn_out, (const HVX_Vector *) out_buf, S_v);
            return;
        }

        uint32_t j = 0;
        for (; j + 8 <= S_v; j += 8) {
            float * row0 = s_work + (j + 0) * S_k;
            float * row1 = s_work + (j + 1) * S_k;
            float * row2 = s_work + (j + 2) * S_k;
            float * row3 = s_work + (j + 3) * S_k;
            float * row4 = s_work + (j + 4) * S_k;
            float * row5 = s_work + (j + 5) * S_k;
            float * row6 = s_work + (j + 6) * S_k;
            float * row7 = s_work + (j + 7) * S_k;

            HVX_Vector vmem = gdn_dot8_f32(row0, row1, row2, row3, row4, row5, row6, row7, vk, S_k);
            hvx_vec_store_u(mem_buf + j, 8 * sizeof(float), vmem);
        }
        for (; j + 4 <= S_v; j += 4) {
            float * row0 = s_work + (j + 0) * S_k;
            float * row1 = s_work + (j + 1) * S_k;
            float * row2 = s_work + (j + 2) * S_k;
            float * row3 = s_work + (j + 3) * S_k;

            HVX_Vector vmem = gdn_dot4_f32(row0, row1, row2, row3, vk, S_k);
            hvx_vec_store_u(mem_buf + j, 4 * sizeof(float), vmem);
        }
        for (; j < S_v; ++j) {
            HVX_Vector vmem = gdn_dot_f32(s_work + j * S_k, vk, S_k);
            hvx_vec_store_u(mem_buf + j, sizeof(float), vmem);
        }
    }

    if (k_next) {
        gctx->load_k(vk_next, k_next, S_k);

        uint32_t j = 0;
        for (; j + 4 <= S_v; j += 4) {
            float * row0 = s_work + (j + 0) * S_k;
            float * row1 = s_work + (j + 1) * S_k;
            float * row2 = s_work + (j + 2) * S_k;
            float * row3 = s_work + (j + 3) * S_k;

            HVX_Vector vmem   = hvx_vmemu(mem_buf + j);
            HVX_Vector vv_t   = hvx_vmemu(v_buf + j);
            HVX_Vector vgate  = gdn_splat_nosink(gate_bits);
            HVX_Vector vdelta = gdn_ftz_f32_nosink(hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, hvx_vec_mul_f32_f32(vmem, vgate)), gdn_splat_nosink(beta_bits)));

            HVX_VectorPair vp = gdn_scale_add_dual_dot4_f32(row0, row1, row2, row3,
                                                            vgate, vk, vdelta, vq, vk_next, S_k);
            hvx_vec_store_u(out_buf + j, 4 * sizeof(float), hvx_vec_mul_f32_f32(Q6_V_lo_W(vp), gdn_splat_nosink(scale_bits)));
            hvx_vec_store_u(mem_buf + j, 4 * sizeof(float), Q6_V_hi_W(vp));
        }
        for (; j < S_v; ++j) {
            float * row       = s_work + j * S_k;
            HVX_Vector vmem   = hvx_vec_repl_f32(hvx_vmemu(mem_buf + j));
            HVX_Vector vv_t   = hvx_vec_repl_f32(hvx_vmemu(v_buf + j));
            HVX_Vector vgate  = gdn_splat_nosink(gate_bits);
            HVX_Vector vdj    = gdn_ftz_f32_nosink(hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, hvx_vec_mul_f32_f32(vmem, vgate)), gdn_splat_nosink(beta_bits)));
            HVX_VectorPair vp = gdn_scale_add_dual_dot_f32(row, vgate, vk, vdj, vq, vk_next, S_k);
            hvx_vec_store_u(out_buf + j, sizeof(float), hvx_vec_mul_f32_f32(Q6_V_lo_W(vp), gdn_splat_nosink(scale_bits)));
            hvx_vec_store_u(mem_buf + j, sizeof(float), Q6_V_hi_W(vp));
        }
    } else {
        uint32_t j = 0;
        for (; j + 4 <= S_v; j += 4) {
            float * row0 = s_work + (j + 0) * S_k;
            float * row1 = s_work + (j + 1) * S_k;
            float * row2 = s_work + (j + 2) * S_k;
            float * row3 = s_work + (j + 3) * S_k;

            HVX_Vector vmem   = hvx_vmemu(mem_buf + j);
            HVX_Vector vv_t   = hvx_vmemu(v_buf + j);
            HVX_Vector vgate  = gdn_splat_nosink(gate_bits);
            HVX_Vector vdelta = gdn_ftz_f32_nosink(hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, hvx_vec_mul_f32_f32(vmem, vgate)), gdn_splat_nosink(beta_bits)));

            HVX_Vector vattn = gdn_scale_add_dot4_f32(row0, row1, row2, row3, vgate, vk, vdelta, vq, S_k);
            hvx_vec_store_u(out_buf + j, 4 * sizeof(float), hvx_vec_mul_f32_f32(vattn, gdn_splat_nosink(scale_bits)));
        }
        for (; j < S_v; ++j) {
            float * row      = s_work + j * S_k;
            HVX_Vector vmem  = hvx_vec_repl_f32(hvx_vmemu(mem_buf + j));
            HVX_Vector vv_t  = hvx_vec_repl_f32(hvx_vmemu(v_buf + j));
            HVX_Vector vgate = gdn_splat_nosink(gate_bits);
            HVX_Vector vdj   = gdn_ftz_f32_nosink(hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, hvx_vec_mul_f32_f32(vmem, vgate)), gdn_splat_nosink(beta_bits)));
            HVX_Vector vres  = gdn_scale_add_dot_f32(row, vgate, vk, vdj, vq, S_k);
            hvx_vec_store_u(out_buf + j, sizeof(float), hvx_vec_mul_f32_f32(vres, gdn_splat_nosink(scale_bits)));
        }
    }

    gctx->store_out(attn_out, (const HVX_Vector *) out_buf, S_v);
}

static __attribute__((noinline)) void gdn_step_scalar_f32(
    const struct htp_gdn_context * gctx,
    float * restrict s_work,
    void * restrict attn_out,
    const void * restrict q_t,
    const void * restrict k_t,
    const void * restrict v_t,
    const float * restrict g_t,
    const float * restrict beta_t,
    HVX_Vector * restrict vtcm_scratch,
    float scale,
    uint32_t S_k,
    uint32_t S_v,
    const void * restrict k_next,
    bool has_memory
) {
    if (S_k == 64 && S_v == 32 && hex_is_aligned(s_work, 128)) {
        HVX_Vector * restrict vq      = vtcm_scratch + 0;
        HVX_Vector * restrict vk      = vtcm_scratch + 4;
        HVX_Vector * restrict vk_next = vtcm_scratch + 8;
        float * restrict v_buf        = (float *) (vtcm_scratch + 12);
        float * restrict out_buf      = (float *) (vtcm_scratch + 16);
        float * restrict mem_buf      = (float *) (vtcm_scratch + 20);

        gctx->load_q(vq, q_t, 64);
        gctx->load_k(vk, k_t, 64);
        gctx->load_v((HVX_Vector *) v_buf, v_t, 32);

        if (!has_memory) {
            if (!k_next) {
                const HVX_Vector vgate  = gdn_vec_exp_f32(hvx_vec_repl_f32(hvx_vmemu(g_t)));
                const HVX_Vector vbeta  = gdn_ftz_f32(hvx_vec_repl_f32(hvx_vmemu(beta_t)));
                const HVX_Vector vscale = hvx_vec_splat_f32(scale);
                gdn_step_scalar_f32_64x32(s_work, out_buf, vk, vq, v_buf, vgate, vbeta, vscale);
                gctx->store_out(attn_out, (const HVX_Vector *) out_buf, 32);
                return;
            }
            gdn_dot_f32_64x32(s_work, mem_buf, vk);
        }

        if (k_next) {
            gctx->load_k(vk_next, k_next, 64);
            const HVX_Vector vgate  = gdn_vec_exp_f32(hvx_vec_repl_f32(hvx_vmemu(g_t)));
            const HVX_Vector vbeta  = gdn_ftz_f32(hvx_vec_repl_f32(hvx_vmemu(beta_t)));
            const HVX_Vector vscale = hvx_vec_splat_f32(scale);
            gdn_step_scalar_dual_f32_64x32(s_work, out_buf, mem_buf, vk, vq, vk_next, v_buf, vgate, vbeta, vscale);
        } else {
            const HVX_Vector vgate  = gdn_vec_exp_f32(hvx_vec_repl_f32(hvx_vmemu(g_t)));
            const HVX_Vector vbeta  = gdn_ftz_f32(hvx_vec_repl_f32(hvx_vmemu(beta_t)));
            const HVX_Vector vscale = hvx_vec_splat_f32(scale);
            gdn_step_scalar_final_f32_64x32(s_work, out_buf, mem_buf, vk, vq, v_buf, vgate, vbeta, vscale);
        }

        gctx->store_out(attn_out, (const HVX_Vector *) out_buf, 32);
        return;
    }

    // Outline S_k != 128 || S_v != 128 loops so aligned 128x128 decode avoids HVX prologue/epilogue spills.
    if (S_k != 128 || S_v != 128 || !hex_is_aligned(s_work, 128)) {
        gdn_step_scalar_f32_generic(gctx, s_work, attn_out, q_t, k_t, v_t, g_t, beta_t, vtcm_scratch, scale, S_k, S_v, k_next, has_memory);
        return;
    }

    HVX_Vector * restrict vq      = vtcm_scratch + 0;
    HVX_Vector * restrict vk      = vtcm_scratch + 4;
    HVX_Vector * restrict vk_next = vtcm_scratch + 8;
    float * restrict v_buf        = (float *) (vtcm_scratch + 12);
    float * restrict out_buf      = (float *) (vtcm_scratch + 16);
    float * restrict mem_buf      = (float *) (vtcm_scratch + 20);

    gctx->load_q(vq, q_t, 128);
    gctx->load_k(vk, k_t, 128);
    gctx->load_v((HVX_Vector *) v_buf, v_t, 128);

    if (!has_memory) {
        if (!k_next) {
            const HVX_Vector vgate  = gdn_vec_exp_f32(hvx_vec_repl_f32(hvx_vmemu(g_t)));
            const HVX_Vector vbeta  = gdn_ftz_f32(hvx_vec_repl_f32(hvx_vmemu(beta_t)));
            const HVX_Vector vscale = hvx_vec_splat_f32(scale);
            gdn_step_scalar_f32_128(s_work, out_buf, vk, vq, v_buf, vgate, vbeta, vscale);
            gctx->store_out(attn_out, (const HVX_Vector *) out_buf, 128);
            return;
        }
        gdn_dot_f32_128(s_work, mem_buf, vk);
    }

    if (k_next) {
        gctx->load_k(vk_next, k_next, 128);
        const HVX_Vector vgate  = gdn_vec_exp_f32(hvx_vec_repl_f32(hvx_vmemu(g_t)));
        const HVX_Vector vbeta  = gdn_ftz_f32(hvx_vec_repl_f32(hvx_vmemu(beta_t)));
        const HVX_Vector vscale = hvx_vec_splat_f32(scale);
        gdn_step_scalar_dual_f32_128(s_work, out_buf, mem_buf, vk, vq, vk_next, v_buf, vgate, vbeta, vscale);
    } else {
        const HVX_Vector vgate  = gdn_vec_exp_f32(hvx_vec_repl_f32(hvx_vmemu(g_t)));
        const HVX_Vector vbeta  = gdn_ftz_f32(hvx_vec_repl_f32(hvx_vmemu(beta_t)));
        const HVX_Vector vscale = hvx_vec_splat_f32(scale);
        gdn_step_scalar_final_f32_128(s_work, out_buf, mem_buf, vk, vq, v_buf, vgate, vbeta, vscale);
    }

    gctx->store_out(attn_out, (const HVX_Vector *) out_buf, 128);
}

static inline uint32_t gdn_read_seq_idx(const void * ids_data, uint32_t ids_type, uint32_t iv3) {
    if (!ids_data) {
        return iv3;
    }
    return (ids_type == HTP_TYPE_I64)
        ? (uint32_t) (((const int64_t *) ids_data)[iv3])
        : (uint32_t) (((const int32_t *) ids_data)[iv3]);
}

static inline bool gdn_has_replay(const struct htp_ops_context * octx) {
    return octx->src[6] != NULL && octx->src[7] != NULL;
}

static inline int gdn_prepare_aux_data(
    struct htp_ops_context * octx,
    const struct htp_tensor * t,
    void ** out_buf
) {
    if (!t) {
        *out_buf = NULL;
        return HTP_STATUS_OK;
    }
    const size_t nbytes = hex_round_up(htp_tensor_nbytes(t), 128);
    void * buf = (nbytes <= octx->ctx->ddr_spad_size) ? octx->ctx->ddr_spad_base : memalign(128, nbytes);
    if (!buf) {
        return HTP_STATUS_INTERNAL_ERR;
    }
    if (htp_tensor_read(&octx->ctx->main_th, buf, nbytes, t) == 0) {
        if (buf != octx->ctx->ddr_spad_base) {
            free(buf);
        }
        return HTP_STATUS_INTERNAL_ERR;
    }
    *out_buf = buf;
    return HTP_STATUS_OK;
}

static inline void gdn_dma_push_tile_inputs(
    dma_queue * dma_q,
    void * vtcm_q,
    void * vtcm_k,
    void * vtcm_v,
    void * vtcm_g,
    void * vtcm_b,
    const struct htp_tensor * q,
    const struct htp_tensor * k,
    const struct htp_tensor * v,
    const struct htp_tensor * g,
    const struct htp_tensor * beta,
    uint32_t iq3, uint32_t iq1,
    uint32_t ik3, uint32_t ik1,
    uint32_t iv3, uint32_t iv1,
    uint32_t t_base,
    uint32_t tile_tokens,
    uint32_t q_row_bytes,
    uint32_t k_row_bytes,
    uint32_t v_row_bytes,
    uint32_t g_row_bytes
) {
    const dma_addr_t q_dma = q->data + ((size_t) iq3 * q->nb[3] + (size_t) t_base * q->nb[2] + (size_t) iq1 * q->nb[1]);
    const dma_addr_t k_dma = k->data + ((size_t) ik3 * k->nb[3] + (size_t) t_base * k->nb[2] + (size_t) ik1 * k->nb[1]);
    const dma_addr_t v_dma = v->data + ((size_t) iv3 * v->nb[3] + (size_t) t_base * v->nb[2] + (size_t) iv1 * v->nb[1]);
    const dma_addr_t g_dma = g->data + ((size_t) iv3 * g->nb[3] + (size_t) t_base * g->nb[2] + (size_t) iv1 * g->nb[1]);
    const dma_addr_t b_dma = beta->data + ((size_t) iv3 * beta->nb[3] + (size_t) t_base * beta->nb[2] + (size_t) iv1 * beta->nb[1]);

    dma_queue_push(dma_q, dma_make_data(vtcm_q, q_dma), q_row_bytes, q->nb[2], q_row_bytes, tile_tokens);
    dma_queue_push(dma_q, dma_make_data(vtcm_k, k_dma), k_row_bytes, k->nb[2], k_row_bytes, tile_tokens);
    dma_queue_push(dma_q, dma_make_data(vtcm_v, v_dma), v_row_bytes, v->nb[2], v_row_bytes, tile_tokens);
    dma_queue_push(dma_q, dma_make_data(vtcm_g, g_dma), g_row_bytes, g->nb[2], g_row_bytes, tile_tokens);
    dma_queue_push(dma_q, dma_make_data(vtcm_b, b_dma), sizeof(float), beta->nb[2], sizeof(float), tile_tokens);
}

static __attribute__((noinline)) void gdn_replay_step_f32(
    float * restrict s_work,
    const float * restrict k_t,
    const float * restrict v_t,
    const float * restrict g_t,
    const float * restrict beta_t,
    HVX_Vector * restrict vtcm_scratch,
    bool kda,
    uint32_t S_k,
    uint32_t S_v
) {
    const uint32_t epv  = 128 / sizeof(float);
    const uint32_t nvec = S_k / epv;
    const uint32_t nloe = S_k % epv;

    HVX_Vector * restrict vk = vtcm_scratch + 0;
    HVX_Vector * restrict vg = vtcm_scratch + 4;
    float * restrict v_buf   = (float *) (vtcm_scratch + 8);

    gdn_load_vec_f32(vk, k_t, S_k);
    gdn_load_vec_f32((HVX_Vector *) v_buf, v_t, S_v);

    int32_t gate_bits = 0;
    if (kda) {
        for (uint32_t i = 0; i < nvec; ++i) {
            vg[i] = gdn_vec_exp_f32(hvx_vmemu(g_t + i * epv));
        }
        if (nloe) {
            vg[nvec] = gdn_vec_exp_f32(hvx_vec_load_u(g_t + nvec * epv, nloe * sizeof(float)));
        }
    } else {
        gate_bits = Q6_R_vextract_VR(gdn_vec_exp_f32(hvx_vec_repl_f32(hvx_vmemu(g_t))), 0);
    }

    const int32_t beta_bits = Q6_R_vextract_VR(gdn_ftz_f32(hvx_vec_repl_f32(hvx_vmemu(beta_t))), 0);

    uint32_t j = 0;
    for (; j + 8 <= S_v; j += 8) {
        float * row0 = s_work + (j + 0) * S_k;
        float * row1 = s_work + (j + 1) * S_k;
        float * row2 = s_work + (j + 2) * S_k;
        float * row3 = s_work + (j + 3) * S_k;
        float * row4 = s_work + (j + 4) * S_k;
        float * row5 = s_work + (j + 5) * S_k;
        float * row6 = s_work + (j + 6) * S_k;
        float * row7 = s_work + (j + 7) * S_k;

        HVX_Vector vsums = kda
            ? gdn_mul_dot8_f32(row0, row1, row2, row3, row4, row5, row6, row7, vg, vk, S_k)
            : gdn_mul_scalar_dot8_f32(row0, row1, row2, row3, row4, row5, row6, row7, gdn_splat_nosink(gate_bits), vk, S_k);

        HVX_Vector vv_t   = hvx_vmemu(v_buf + j);
        HVX_Vector vdelta = gdn_ftz_f32_nosink(hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, vsums), gdn_splat_nosink(beta_bits)));

        gdn_add_scaled8_f32(row0, row1, row2, row3, row4, row5, row6, row7, vk, vdelta, S_k);
    }
    for (; j + 4 <= S_v; j += 4) {
        float * row0 = s_work + (j + 0) * S_k;
        float * row1 = s_work + (j + 1) * S_k;
        float * row2 = s_work + (j + 2) * S_k;
        float * row3 = s_work + (j + 3) * S_k;

        HVX_Vector vsums = kda
            ? gdn_mul_dot4_f32(row0, row1, row2, row3, vg, vk, S_k)
            : gdn_mul_scalar_dot4_f32(row0, row1, row2, row3, gdn_splat_nosink(gate_bits), vk, S_k);

        HVX_Vector vv_t   = hvx_vmemu(v_buf + j);
        HVX_Vector vdelta = gdn_ftz_f32_nosink(hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, vsums), gdn_splat_nosink(beta_bits)));

        gdn_add_scaled4_f32(row0, row1, row2, row3, vk, vdelta, S_k);
    }
    for (; j < S_v; ++j) {
        float * row = s_work + j * S_k;
        HVX_Vector vsum = kda
            ? gdn_mul_dot_f32(row, vg, vk, S_k)
            : gdn_mul_scalar_dot_f32(row, gdn_splat_nosink(gate_bits), vk, S_k);
        HVX_Vector vv_t = hvx_vec_repl_f32(hvx_vmemu(v_buf + j));
        HVX_Vector vdj  = gdn_ftz_f32_nosink(hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, vsum), gdn_splat_nosink(beta_bits)));
        gdn_add_scaled_f32(row, vk, vdj, S_k);
    }
}

static void gdn_replay_f32(
    const struct htp_ops_context * octx,
    dma_queue * dma_q,
    float * restrict s_work,
    float * restrict k_buf,
    float * restrict v_buf,
    float * restrict g_buf,
    float * restrict b_buf,
    HVX_Vector * restrict vtcm_scratch,
    uint32_t tile_cap,
    uint32_t ik1,
    uint32_t iv1,
    uint32_t iv3,
    uint32_t n_steps,
    uint32_t n_pend,
    bool kda,
    uint32_t S_k,
    uint32_t S_v
) {
    const struct htp_tensor * pend_k  = octx->src[6];
    const struct htp_tensor * pend_v  = octx->src[7];
    const struct htp_tensor * pend_gb = octx->src[8];

    const uint32_t k_bytes = S_k * sizeof(float);
    const uint32_t v_bytes = S_v * sizeof(float);
    const uint32_t g_elems = kda ? S_k : 1;
    const uint32_t g_bytes = g_elems * sizeof(float);

    const dma_addr_t pk_base  = pend_k->data  + (size_t) iv3 * pend_k->nb[3]  + (size_t) ik1 * pend_k->nb[1];
    const dma_addr_t pv_base  = pend_v->data  + (size_t) iv3 * pend_v->nb[3]  + (size_t) iv1 * pend_v->nb[1];
    const dma_addr_t pgb_base = pend_gb->data + (size_t) iv3 * pend_gb->nb[3] + (size_t) iv1 * pend_gb->nb[1];

    for (uint32_t t_base = 0; t_base < n_steps; t_base += tile_cap) {
        const uint32_t tile_tokens = hex_smin(tile_cap, n_steps - t_base);

        const dma_addr_t pk_dma = pk_base  + (size_t) t_base * pend_k->nb[2];
        const dma_addr_t pv_dma = pv_base  + (size_t) t_base * pend_v->nb[2];
        const dma_addr_t pg_dma = pgb_base + (size_t) t_base * pend_gb->nb[2];
        const dma_addr_t pb_dma = pgb_base + (size_t) (n_pend + t_base) * pend_gb->nb[2];

        dma_queue_push(dma_q, dma_make_data(k_buf, pk_dma), k_bytes, pend_k->nb[2], k_bytes, tile_tokens);
        dma_queue_push(dma_q, dma_make_data(v_buf, pv_dma), v_bytes, pend_v->nb[2], v_bytes, tile_tokens);
        dma_queue_push(dma_q, dma_make_data(g_buf, pg_dma), g_bytes, pend_gb->nb[2], g_bytes, tile_tokens);
        dma_queue_push(dma_q, dma_make_data(b_buf, pb_dma), sizeof(float), pend_gb->nb[2], sizeof(float), tile_tokens);
        for (int d = 0; d < 4; ++d) {
            dma_queue_pop(dma_q);
        }

        for (uint32_t t_local = 0; t_local < tile_tokens; ++t_local) {
            gdn_replay_step_f32(
                s_work,
                k_buf + (size_t) t_local * S_k,
                v_buf + (size_t) t_local * S_v,
                g_buf + (size_t) t_local * g_elems,
                b_buf + t_local,
                vtcm_scratch, kda, S_k, S_v);
        }
    }
}

static void gated_delta_net_f32_pp_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_gdn_context * gctx = (struct htp_gdn_context *) data;
    struct htp_ops_context * octx = gctx->octx;
    const struct htp_gdn_kernel_params * kparams = gctx->kparams;

    const struct htp_tensor * q     = octx->src[0];
    const struct htp_tensor * k     = octx->src[1];
    const struct htp_tensor * v     = octx->src[2];
    const struct htp_tensor * g     = octx->src[3];
    const struct htp_tensor * beta  = octx->src[4];
    const struct htp_tensor * state = octx->src[5];
    const struct htp_tensor * dst   = octx->dst;

    const uint32_t S_k      = kparams->S_k;
    const uint32_t S_v      = kparams->S_v;
    const uint32_t H        = kparams->H;
    const uint32_t n_tokens = kparams->n_tokens;
    const uint32_t n_seqs   = kparams->n_seqs;
    const uint32_t K        = kparams->K;
    const uint32_t row_end  = gctx->row_start + gctx->nrows;

    if (ith >= gctx->nrows) {
        return;
    }

    const struct htp_tensor * dst_cache = octx->dsts[1];
    const float scale = kparams->scale;

    const uint32_t q_row_bytes    = S_k * ((q->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));
    const uint32_t k_row_bytes    = S_k * ((k->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));
    const uint32_t v_row_bytes    = S_v * ((v->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));
    const uint32_t g_row_bytes    = (kparams->kda ? S_k : 1) * sizeof(float);
    const uint32_t out_row_bytes  = S_v * ((dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));
    const uint32_t dst_row_stride = H * out_row_bytes;

    dma_queue * dma_q = th->dma_q;
    const struct htp_gdn_vtcm_layout * layout = &gctx->layout;
    uint8_t * th_vtcm = gctx->vtcm_base + layout->bytes_per_hvx * ith;
    float * s_work_curr = (float *) th_vtcm;
    HVX_Vector * vtcm_scratch = (HVX_Vector *) (th_vtcm + layout->off_scratch);

    uint8_t * q_spad[2];
    uint8_t * k_spad[2];
    uint8_t * v_spad[2];
    uint8_t * g_spad[2];
    uint8_t * o_spad[2];
    float *   beta_spad[2];
    for (int b = 0; b < 2; ++b) {
        uint8_t * spad = th_vtcm + layout->off_spad + (size_t) b * layout->spad_stride;
        q_spad[b]    = spad + 0 * layout->tile_vec_bytes;
        k_spad[b]    = spad + 1 * layout->tile_vec_bytes;
        v_spad[b]    = spad + 2 * layout->tile_vec_bytes;
        g_spad[b]    = spad + 3 * layout->tile_vec_bytes;
        o_spad[b]    = spad + 4 * layout->tile_vec_bytes;
        beta_spad[b] = (float *) (spad + 5 * layout->tile_vec_bytes);
    }

    const struct fastdiv_values * fd_H   = &kparams->div_H;
    const struct fastdiv_values * fd_q1  = &kparams->div_q1;
    const struct fastdiv_values * fd_k1  = &kparams->div_k1;
    const struct fastdiv_values * fd_rq3 = &kparams->div_rq3;
    const struct fastdiv_values * fd_rk3 = &kparams->div_rk3;

    const uint32_t state_seq_stride    = kparams->state_seq_stride;
    const uint32_t state_size_per_snap = kparams->state_size_per_snap;
    const dma_addr_t state_out_dma_base = dst_cache ? dst_cache->data : (dst->data + (size_t) S_v * H * n_tokens * n_seqs * sizeof(float));
    const bool replay = gctx->replay;
    const bool keep   = gctx->keep;

    struct htp_thread_trace * tr = th->trace;
    const gdn_step_fn_t step_fn  = gctx->step_fn;
    const uint32_t n_tiles       = (n_tokens + HTP_GDN_TOKEN_TILE - 1) / HTP_GDN_TOKEN_TILE;

    for (uint32_t ir = gctx->row_start + ith; ir < row_end; ir += nth) {
        const uint32_t iv1 = fastmodulo(ir, H, fd_H);
        const uint32_t iv3 = fastdiv(ir, fd_H);

        const uint32_t iq1 = fastmodulo(iv1, q->ne[1], fd_q1);
        const uint32_t ik1 = fastmodulo(iv1, k->ne[1], fd_k1);
        const uint32_t iq3 = fastdiv(iv3, fd_rq3);
        const uint32_t ik3 = fastdiv(iv3, fd_rk3);
        const uint32_t is3 = gdn_read_seq_idx(gctx->ids_data, gctx->ids_type, iv3);

        const dma_addr_t s_in  = state->data + ((size_t) is3 * state_seq_stride + (size_t) iv1 * S_k * S_v) * sizeof(float);
        const dma_addr_t s_out = state_out_dma_base + ((size_t) iv3 * H + iv1) * S_k * S_v * sizeof(float);

        dma_queue_push(dma_q, dma_make_data(s_work_curr, s_in),
                       S_k * sizeof(float), S_k * sizeof(float),
                       S_k * sizeof(float), S_v);
        dma_queue_pop(dma_q);

        if (replay) {
            const int32_t raw_n_rep = gctx->n_rep_data[iv3];
            const uint32_t n_steps = raw_n_rep <= 0 ? 0 : hex_smin((uint32_t) raw_n_rep, gctx->n_pend);
            if (n_steps > 0) {
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);
                gdn_replay_f32(octx, dma_q, s_work_curr,
                               (float *) k_spad[0], (float *) v_spad[0], (float *) g_spad[0], beta_spad[0],
                               vtcm_scratch, HTP_GDN_TOKEN_TILE,
                               ik1, iv1, iv3, n_steps, gctx->n_pend,
                               kparams->kda != 0, S_k, S_v);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);
            }
            if (keep) {
                dma_queue_push(dma_q, dma_make_data(s_out, s_work_curr),
                               S_k * sizeof(float), S_k * sizeof(float),
                               S_k * sizeof(float), S_v);
                dma_queue_pop(dma_q);
            }
        }

        const uint32_t first_tokens = hex_smin(HTP_GDN_TOKEN_TILE, n_tokens);
        gdn_dma_push_tile_inputs(dma_q, q_spad[0], k_spad[0], v_spad[0], g_spad[0], beta_spad[0],
                                 q, k, v, g, beta, iq3, iq1, ik3, ik1, iv3, iv1,
                                 0, first_tokens, q_row_bytes, k_row_bytes, v_row_bytes, g_row_bytes);

        for (uint32_t tile_idx = 0; tile_idx < n_tiles; ++tile_idx) {
            const uint32_t curr_buf    = tile_idx & 1;
            const uint32_t next_buf    = curr_buf ^ 1;
            const uint32_t t_base      = tile_idx * HTP_GDN_TOKEN_TILE;
            const uint32_t tile_tokens = hex_smin(HTP_GDN_TOKEN_TILE, n_tokens - t_base);

            for (int d = 0; d < 5; ++d) {
                dma_queue_pop(dma_q);
            }
            if (tile_idx > 0) {
                dma_queue_pop(dma_q);
            }

            if (K <= 1 && tile_idx + 1 < n_tiles) {
                const uint32_t next_t_base = (tile_idx + 1) * HTP_GDN_TOKEN_TILE;
                const uint32_t next_tokens = hex_smin(HTP_GDN_TOKEN_TILE, n_tokens - next_t_base);
                gdn_dma_push_tile_inputs(dma_q, q_spad[next_buf], k_spad[next_buf], v_spad[next_buf], g_spad[next_buf], beta_spad[next_buf],
                                         q, k, v, g, beta, iq3, iq1, ik3, ik1, iv3, iv1,
                                         next_t_base, next_tokens, q_row_bytes, k_row_bytes, v_row_bytes, g_row_bytes);
            }

            const uint8_t * q_curr = q_spad[curr_buf];
            const uint8_t * k_curr = k_spad[curr_buf];
            const uint8_t * v_curr = v_spad[curr_buf];
            const uint8_t * g_curr = g_spad[curr_buf];
            const float *   b_curr = beta_spad[curr_buf];
            uint8_t *       o_curr = o_spad[curr_buf];

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);
            for (uint32_t t_local = 0; t_local < tile_tokens; ++t_local) {
                const void * k_next = (t_local + 1 < tile_tokens) ? (k_curr + (t_local + 1) * k_row_bytes) : NULL;
                step_fn(gctx, s_work_curr,
                        o_curr + t_local * out_row_bytes,
                        q_curr + t_local * q_row_bytes,
                        k_curr + t_local * k_row_bytes,
                        v_curr + t_local * v_row_bytes,
                        (const float *) (g_curr + t_local * g_row_bytes),
                        b_curr + t_local,
                        vtcm_scratch, scale, S_k, S_v, k_next, t_local > 0);

                if (K > 1) {
                    const uint32_t t = t_base + t_local;
                    const int32_t target_slot = (int32_t) n_tokens - 1 - (int32_t) t;
                    if (target_slot > 0 && target_slot < (int32_t) K) {
                        const dma_addr_t snap_dma = state_out_dma_base +
                            ((size_t) target_slot * state_size_per_snap + ((size_t) iv3 * H + iv1) * S_k * S_v) * sizeof(float);
                        dma_queue_push(dma_q, dma_make_data(snap_dma, s_work_curr),
                                       S_k * sizeof(float), S_k * sizeof(float),
                                       S_k * sizeof(float), S_v);
                        dma_queue_pop(dma_q);
                    }
                }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);

            if (K > 1 && tile_idx + 1 < n_tiles) {
                const uint32_t next_t_base = (tile_idx + 1) * HTP_GDN_TOKEN_TILE;
                const uint32_t next_tokens = hex_smin(HTP_GDN_TOKEN_TILE, n_tokens - next_t_base);
                gdn_dma_push_tile_inputs(dma_q, q_spad[next_buf], k_spad[next_buf], v_spad[next_buf], g_spad[next_buf], beta_spad[next_buf],
                                         q, k, v, g, beta, iq3, iq1, ik3, ik1, iv3, iv1,
                                         next_t_base, next_tokens, q_row_bytes, k_row_bytes, v_row_bytes, g_row_bytes);
            }

            const dma_addr_t attn_out_dma = dst->data +
                ((size_t) (iv3 * n_tokens + t_base) * H + iv1) * out_row_bytes;
            dma_queue_push(dma_q, dma_make_data(attn_out_dma, o_curr),
                           dst_row_stride, out_row_bytes, out_row_bytes, tile_tokens);
        }

        dma_queue_pop(dma_q);

        if (!keep) {
            dma_queue_push(dma_q, dma_make_data(s_out, s_work_curr),
                           S_k * sizeof(float), S_k * sizeof(float),
                           S_k * sizeof(float), S_v);
            dma_queue_pop(dma_q);
        }
    }
    dma_queue_flush(dma_q);
}

static void gated_delta_net_f32_tg_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_gdn_context * gctx = (struct htp_gdn_context *) data;
    struct htp_ops_context * octx = gctx->octx;
    const struct htp_gdn_kernel_params * kparams = gctx->kparams;

    const struct htp_tensor * q     = octx->src[0];
    const struct htp_tensor * k     = octx->src[1];
    const struct htp_tensor * v     = octx->src[2];
    const struct htp_tensor * g     = octx->src[3];
    const struct htp_tensor * beta  = octx->src[4];
    const struct htp_tensor * state = octx->src[5];
    const struct htp_tensor * dst   = octx->dst;

    const uint32_t S_k      = kparams->S_k;
    const uint32_t S_v      = kparams->S_v;
    const uint32_t H        = kparams->H;
    const uint32_t n_seqs   = kparams->n_seqs;
    const uint32_t row_end  = gctx->row_start + gctx->nrows;

    if (ith >= gctx->nrows) {
        return;
    }

    const struct htp_tensor * dst_cache = octx->dsts[1];
    const float scale = kparams->scale;

    const uint32_t q_row_bytes   = S_k * ((q->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));
    const uint32_t k_row_bytes   = S_k * ((k->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));
    const uint32_t v_row_bytes   = S_v * ((v->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));
    const uint32_t g_row_bytes   = (kparams->kda ? S_k : 1) * sizeof(float);
    const uint32_t out_row_bytes = S_v * ((dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));

    dma_queue * dma_q = th->dma_q;
    const struct htp_gdn_vtcm_layout * layout = &gctx->layout;
    uint8_t * th_vtcm = gctx->vtcm_base + layout->bytes_per_hvx * ith;
    float * s_work[2];
    s_work[0] = (float *) th_vtcm;
    s_work[1] = (float *) (th_vtcm + layout->state_aligned);
    HVX_Vector * vtcm_scratch = (HVX_Vector *) (th_vtcm + layout->off_scratch);

    uint8_t * q_spad[2];
    uint8_t * k_spad[2];
    uint8_t * v_spad[2];
    uint8_t * g_spad[2];
    uint8_t * o_spad[2];
    float *   beta_spad[2];
    for (int b = 0; b < 2; ++b) {
        uint8_t * spad = th_vtcm + layout->off_spad + (size_t) b * layout->spad_stride;
        q_spad[b]    = spad + 0 * layout->tile_vec_bytes;
        k_spad[b]    = spad + 1 * layout->tile_vec_bytes;
        v_spad[b]    = spad + 2 * layout->tile_vec_bytes;
        g_spad[b]    = spad + 3 * layout->tile_vec_bytes;
        o_spad[b]    = spad + 4 * layout->tile_vec_bytes;
        beta_spad[b] = (float *) (spad + 5 * layout->tile_vec_bytes);
    }

    const struct fastdiv_values * fd_H   = &kparams->div_H;
    const struct fastdiv_values * fd_q1  = &kparams->div_q1;
    const struct fastdiv_values * fd_k1  = &kparams->div_k1;
    const struct fastdiv_values * fd_rq3 = &kparams->div_rq3;
    const struct fastdiv_values * fd_rk3 = &kparams->div_rk3;

    const uint32_t state_seq_stride = kparams->state_seq_stride;
    const dma_addr_t state_out_dma_base = dst_cache ? dst_cache->data : (dst->data + (size_t) S_v * H * n_seqs * sizeof(float));

    uint32_t ir_prefetch = gctx->row_start + ith;
    int spad_idx = 0;

    // Prefetch preamble (up to 2 steps)
    for (int step = 0; step < 2 && ir_prefetch < row_end; step++) {
        const uint32_t piv1 = fastmodulo(ir_prefetch, H, fd_H);
        const uint32_t piv3 = fastdiv(ir_prefetch, fd_H);
        const uint32_t piq1 = fastmodulo(piv1, q->ne[1], fd_q1);
        const uint32_t pik1 = fastmodulo(piv1, k->ne[1], fd_k1);
        const uint32_t piq3 = fastdiv(piv3, fd_rq3);
        const uint32_t pik3 = fastdiv(piv3, fd_rk3);
        const uint32_t pis3 = gdn_read_seq_idx(gctx->ids_data, gctx->ids_type, piv3);

        const dma_addr_t ps_in  = state->data + ((size_t) pis3 * state_seq_stride + (size_t) piv1 * S_k * S_v) * sizeof(float);
        const dma_addr_t ps_out = state_out_dma_base + ((size_t) piv3 * H + piv1) * S_k * S_v * sizeof(float);
        const dma_addr_t po_out = dst->data + ((size_t) piv3 * H + piv1) * out_row_bytes;

        dma_queue_push(dma_q, dma_make_data(ps_out, s_work[spad_idx]),
                       S_k * sizeof(float), S_k * sizeof(float),
                       S_k * sizeof(float), 0);
        dma_queue_push(dma_q, dma_make_data(po_out, o_spad[spad_idx]),
                       out_row_bytes, out_row_bytes, out_row_bytes, 0);

        dma_queue_push(dma_q, dma_make_data(s_work[spad_idx], ps_in),
                       S_k * sizeof(float), S_k * sizeof(float),
                       S_k * sizeof(float), S_v);
        gdn_dma_push_tile_inputs(dma_q, q_spad[spad_idx], k_spad[spad_idx], v_spad[spad_idx], g_spad[spad_idx], beta_spad[spad_idx],
                                 q, k, v, g, beta, piq3, piq1, pik3, pik1, piv3, piv1,
                                 0, 1, q_row_bytes, k_row_bytes, v_row_bytes, g_row_bytes);

        ir_prefetch += nth;
        spad_idx ^= 1;
    }

    struct htp_thread_trace * tr = th->trace;
    const gdn_step_fn_t step_fn  = gctx->step_fn;

    int curr_spad_idx = 0;
    for (uint32_t ir = gctx->row_start + ith; ir < row_end; ir += nth) {
        for (int d = 0; d < 8; ++d) {
            dma_queue_pop(dma_q);
        }

        const uint32_t iv1 = fastmodulo(ir, H, fd_H);
        const uint32_t iv3 = fastdiv(ir, fd_H);

        const dma_addr_t s_out  = state_out_dma_base + ((size_t) iv3 * H + iv1) * S_k * S_v * sizeof(float);
        const dma_addr_t po_out = dst->data + ((size_t) iv3 * H + iv1) * out_row_bytes;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);
        step_fn(gctx, s_work[curr_spad_idx], o_spad[curr_spad_idx],
                q_spad[curr_spad_idx], k_spad[curr_spad_idx], v_spad[curr_spad_idx],
                (const float *) g_spad[curr_spad_idx], beta_spad[curr_spad_idx],
                vtcm_scratch, scale, S_k, S_v, NULL, false);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);

        dma_queue_push(dma_q, dma_make_data(s_out, s_work[curr_spad_idx]),
                       S_k * sizeof(float), S_k * sizeof(float),
                       S_k * sizeof(float), S_v);
        dma_queue_push(dma_q, dma_make_data(po_out, o_spad[curr_spad_idx]),
                       out_row_bytes, out_row_bytes, out_row_bytes, 1);

        if (ir_prefetch < row_end) {
            const uint32_t piv1 = fastmodulo(ir_prefetch, H, fd_H);
            const uint32_t piv3 = fastdiv(ir_prefetch, fd_H);
            const uint32_t piq1 = fastmodulo(piv1, q->ne[1], fd_q1);
            const uint32_t pik1 = fastmodulo(piv1, k->ne[1], fd_k1);
            const uint32_t piq3 = fastdiv(piv3, fd_rq3);
            const uint32_t pik3 = fastdiv(piv3, fd_rk3);
            const uint32_t pis3 = gdn_read_seq_idx(gctx->ids_data, gctx->ids_type, piv3);

            const dma_addr_t ps_in = state->data + ((size_t) pis3 * state_seq_stride + (size_t) piv1 * S_k * S_v) * sizeof(float);

            dma_queue_push(dma_q, dma_make_data(s_work[spad_idx], ps_in),
                           S_k * sizeof(float), S_k * sizeof(float),
                           S_k * sizeof(float), S_v);
            gdn_dma_push_tile_inputs(dma_q, q_spad[spad_idx], k_spad[spad_idx], v_spad[spad_idx], g_spad[spad_idx], beta_spad[spad_idx],
                                     q, k, v, g, beta, piq3, piq1, pik3, pik1, piv3, piv1,
                                     0, 1, q_row_bytes, k_row_bytes, v_row_bytes, g_row_bytes);

            ir_prefetch += nth;
            spad_idx ^= 1;
        }

        curr_spad_idx ^= 1;
    }
    dma_queue_flush(dma_q);
}

struct htp_gdn_head_ptrs {
    float *  s_state;
    __fp16 * s_col_tiles;
    __fp16 * s_update_tiles;

    float * q_f32[2];
    float * k_f32[2];
    float * v_f32[2];
    float * g_f32[2];
    float * b_f32[2];
    float * o_f32[2];

    __fp16 * k_f16;

    __fp16 * q_row_tiles;
    __fp16 * q_prime_row_tiles;
    __fp16 * k_row_tiles;
    __fp16 * k_col_tiles;
    __fp16 * k_prime_row_tiles;
    __fp16 * k_col_tiles_64x128[2];
    __fp16 * kk_tiles;
    __fp16 * qk_tiles;
    __fp16 * v_inter_tiles;
    __fp16 * o_inter_tiles;
    __fp16 * inv_row_tiles;
    __fp16 * a_row_tiles;
    __fp16 * v_prime_col_tiles;
    __fp16 * delta_tiles;
    __fp16 * o_intra_tiles;
    __fp16 * d_row_tiles;

    __fp16 * gamma;
    float *  lambda_init[2];
    __fp16 * lambda_init_f16;
    __fp16 * decay_m;
    __fp16 * decay_a;

    HVX_Vector * rows_kk;
    HVX_Vector * rows_qk;
    HVX_Vector * rows_inv;
    HVX_Vector * rows_a;

    HVX_Vector * vtcm_m;
    HVX_Vector * vtcm_tmp;

    uint32_t iv1;
    uint32_t iv3;
    uint32_t iq1;
    uint32_t ik1;
    uint32_t iq3;
    uint32_t ik3;
    dma_addr_t state_in_dma;
    dma_addr_t state_out_dma;
};

struct htp_gdn_batch_context {
    struct htp_gdn_head_ptrs *           heads;
    float *                              vtcm_g_raw[2];
    float *                              vtcm_b_raw[2];
    uint8_t *                            hmx_scales;
    const int32_t *                      n_rep_data;
    uint32_t                             n_pend;
    bool                                 replay;
    bool                                 keep;
    uint32_t                             head_in_seq;
    uint32_t                             iv3;
    uint32_t                             curr_buf;
    uint32_t                             kk_buf;
    uint32_t                             s_update_buf;
    uint32_t                             c;
    uint32_t                             n_batch;
    uint32_t                             prev_n_batch;
    uint32_t                             prev_tail_pops;
    bool                                 merge_state_out;
    bool                                 defer_qv0;
    uint32_t                             S_v;
    float                                scale;
    struct htp_ops_context *             octx;
    const struct htp_gdn_kernel_params * kparams;
};

static inline void gdn_hmx_run_gemm_pipe(
    const __fp16 * row_tiles,
    const __fp16 * col_tiles,
    __fp16 *       out_tiles,
    uint32_t       n_row_tiles,
    uint32_t       n_col_tiles,
    uint32_t       n_dot_tiles,
    __fp16 **      prev_out
) {
    const size_t dot_stride = (size_t) n_dot_tiles * HMX_FP16_TILE_N_ELMS;
    for (uint32_t r = 0; r < n_row_tiles; ++r) {
        const __fp16 * r_tiles = row_tiles + r * dot_stride;
        const __fp16 * c_tiles = col_tiles;
        __fp16 *       o_tile  = out_tiles + r * n_col_tiles * HMX_FP16_TILE_N_ELMS;

        for (uint32_t c = 0; c < n_col_tiles; ++c) {
            hmx_fa_qk_dot_tile_pipe(r_tiles, c_tiles, o_tile, n_dot_tiles, prev_out);
            c_tiles += dot_stride;
            o_tile  += HMX_FP16_TILE_N_ELMS;
        }
    }
}

// HMX FP16 dot where row_tiles are laid out col-major [d][r] (tile stride 2 along dot dim).
static inline void gdn_hmx_dot_row_stride2_tile_pipe(
    const __fp16 * row_tiles,
    const __fp16 * col_tiles,
    __fp16 *       out_tile,
    size_t         n_dot_tiles,
    __fp16 **      prev_out
) {
    if (n_dot_tiles == 4u) {
        asm volatile(
            HMX_LOAD_MPY_F16("%1", "%2", "%0")
            HMX_LOAD_MPY_F16("%3", "%4", "%0")
            HMX_LOAD_MPY_F16("%5", "%6", "%0")
            HMX_LOAD_MPY_F16("%7", "%8", "%0")
            :
            : "r"(2047),
              "r"(row_tiles + 0u * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 0u * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 2u * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 1u * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 4u * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 2u * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 6u * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 3u * HMX_FP16_TILE_N_ELMS)
        );
    } else if (n_dot_tiles == 2u) {
        asm volatile(
            HMX_LOAD_MPY_F16("%1", "%2", "%0")
            HMX_LOAD_MPY_F16("%3", "%4", "%0")
            :
            : "r"(2047),
              "r"(row_tiles + 0u * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 0u * HMX_FP16_TILE_N_ELMS),
              "r"(row_tiles + 2u * HMX_FP16_TILE_N_ELMS), "r"(col_tiles + 1u * HMX_FP16_TILE_N_ELMS)
        );
    } else {
        for (size_t d = 0; d < n_dot_tiles; ++d) {
            asm volatile(
                HMX_LOAD_MPY_F16("%1", "%2", "%0")
                :
                : "r"(2047),
                  "r"(row_tiles + (2u * d) * HMX_FP16_TILE_N_ELMS),
                  "r"(col_tiles + d * HMX_FP16_TILE_N_ELMS)
            );
        }
    }
    hmx_fa_pipe_commit(out_tile, prev_out);
}

static void gdn_hmx_kk_worker(const htp_thread_t * th, void * data) {
    (void) th;
    const struct htp_gdn_batch_context * bctx = (const struct htp_gdn_batch_context *) data;
    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int) bctx->hmx_scales));
    hmx_fa_pipe_init();
    __fp16 * prev_out = NULL;
    const uint32_t n_sv_tiles = bctx->S_v >> 5;
    const size_t   dot_stride = (size_t) n_sv_tiles * HMX_FP16_TILE_N_ELMS;
    const uint32_t buf_idx    = bctx->kk_buf;
    // Skip upper-right tile (0,1): decay_m[0..31, 32..63] is strictly zero.
    for (uint32_t h = 0; h < bctx->n_batch; ++h) {
        const __fp16 * k_row0 = bctx->heads[h].k_col_tiles_64x128[buf_idx] + 0u * HMX_FP16_TILE_N_ELMS;
        const __fp16 * k_row1 = bctx->heads[h].k_col_tiles_64x128[buf_idx] + 1u * HMX_FP16_TILE_N_ELMS;
        const __fp16 * k_col0 = bctx->heads[h].k_col_tiles + 0u * dot_stride;
        const __fp16 * k_col1 = bctx->heads[h].k_col_tiles + 1u * dot_stride;
        __fp16 *       kk     = bctx->heads[h].kk_tiles;
        gdn_hmx_dot_row_stride2_tile_pipe(k_row0, k_col0, kk + 0u * HMX_FP16_TILE_N_ELMS, n_sv_tiles, &prev_out);
        gdn_hmx_dot_row_stride2_tile_pipe(k_row1, k_col0, kk + 2u * HMX_FP16_TILE_N_ELMS, n_sv_tiles, &prev_out);
        gdn_hmx_dot_row_stride2_tile_pipe(k_row1, k_col1, kk + 3u * HMX_FP16_TILE_N_ELMS, n_sv_tiles, &prev_out);
    }
    hmx_fa_pipe_flush(prev_out);
}

static void gdn_hmx_qk_worker(const htp_thread_t * th, void * data) {
    (void) th;
    const struct htp_gdn_batch_context * bctx = (const struct htp_gdn_batch_context *) data;
    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int) bctx->hmx_scales));
    hmx_fa_pipe_init();
    __fp16 * prev_out = NULL;
    const uint32_t n_sv_tiles = bctx->S_v >> 5;
    const size_t   dot_stride = (size_t) n_sv_tiles * HMX_FP16_TILE_N_ELMS;
    // Skip upper-right tile (0,1): decay_a[0..31, 32..63] is strictly zero.
    for (uint32_t h = 0; h < bctx->n_batch; ++h) {
        const __fp16 * q_row0 = bctx->heads[h].q_row_tiles + 0u * dot_stride;
        const __fp16 * q_row1 = bctx->heads[h].q_row_tiles + 1u * dot_stride;
        const __fp16 * k_col0 = bctx->heads[h].k_col_tiles + 0u * dot_stride;
        const __fp16 * k_col1 = bctx->heads[h].k_col_tiles + 1u * dot_stride;
        __fp16 *       qk     = bctx->heads[h].qk_tiles;
        hmx_fa_qk_dot_tile_pipe(q_row0, k_col0, qk + 0u * HMX_FP16_TILE_N_ELMS, n_sv_tiles, &prev_out);
        hmx_fa_qk_dot_tile_pipe(q_row1, k_col0, qk + 2u * HMX_FP16_TILE_N_ELMS, n_sv_tiles, &prev_out);
        hmx_fa_qk_dot_tile_pipe(q_row1, k_col1, qk + 3u * HMX_FP16_TILE_N_ELMS, n_sv_tiles, &prev_out);
    }
    hmx_fa_pipe_flush(prev_out);
}

static void gdn_hmx_ks_worker(const htp_thread_t * th, void * data) {
    (void) th;
    const struct htp_gdn_batch_context * bctx = (const struct htp_gdn_batch_context *) data;
    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int) bctx->hmx_scales));
    hmx_fa_pipe_init();
    __fp16 * prev_out = NULL;
    const uint32_t n_sv_tiles = bctx->S_v >> 5;
    for (uint32_t h = 0; h < bctx->n_batch; ++h) {
        gdn_hmx_run_gemm_pipe(bctx->heads[h].k_prime_row_tiles, bctx->heads[h].s_col_tiles, bctx->heads[h].v_inter_tiles, 2u, n_sv_tiles, n_sv_tiles, &prev_out);
    }
    hmx_fa_pipe_flush(prev_out);
}

static void gdn_hmx_qs_worker(const htp_thread_t * th, void * data) {
    (void) th;
    const struct htp_gdn_batch_context * bctx = (const struct htp_gdn_batch_context *) data;
    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int) bctx->hmx_scales));
    hmx_fa_pipe_init();
    __fp16 * prev_out = NULL;
    const uint32_t n_sv_tiles = bctx->S_v >> 5;
    for (uint32_t h = 0; h < bctx->n_batch; ++h) {
        gdn_hmx_run_gemm_pipe(bctx->heads[h].q_prime_row_tiles, bctx->heads[h].s_col_tiles, bctx->heads[h].o_inter_tiles, 2u, n_sv_tiles, n_sv_tiles, &prev_out);
    }
    hmx_fa_pipe_flush(prev_out);
}

static void gdn_hmx_inv10_worker(const htp_thread_t * th, void * data) {
    (void) th;
    const struct htp_gdn_batch_context * bctx = (const struct htp_gdn_batch_context *) data;
    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int) bctx->hmx_scales));
    for (uint32_t h = 0; h < bctx->n_batch; ++h) {
        const struct htp_gdn_head_ptrs * head = &bctx->heads[h];
        hmx_fa_qk_dot_tile(
            (const __fp16 *) head->vtcm_m,
            head->inv_row_tiles + 0 * HMX_FP16_TILE_N_ELMS,
            (__fp16 *) head->vtcm_tmp,
            1u
        );
        hmx_fa_qk_dot_tile(
            (const __fp16 *) head->vtcm_m + HMX_FP16_TILE_N_ELMS,
            (const __fp16 *) head->vtcm_tmp,
            head->inv_row_tiles + 2 * HMX_FP16_TILE_N_ELMS,
            1u
        );
    }
}

static void gdn_hmx_delta_worker(const htp_thread_t * th, void * data) {
    (void) th;
    const struct htp_gdn_batch_context * bctx = (const struct htp_gdn_batch_context *) data;
    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int) bctx->hmx_scales));
    hmx_fa_pipe_init();
    __fp16 * prev_out = NULL;
    const uint32_t n_sv_tiles = bctx->S_v >> 5;
    const size_t   dot_stride = 2u * HMX_FP16_TILE_N_ELMS;
    // Write delta_tiles in col-major order [c][r] so O_INTRA reads in place.
    // inv_row_tiles[0,1] is strictly zero (lower-triangular), so r == 0 only needs dot tile 0.
    for (uint32_t h = 0; h < bctx->n_batch; ++h) {
        const struct htp_gdn_head_ptrs * head = &bctx->heads[h];
        const __fp16 * inv_r0 = head->inv_row_tiles + 0u * dot_stride;
        const __fp16 * inv_r1 = head->inv_row_tiles + 1u * dot_stride;
        const __fp16 * c_tiles = head->v_prime_col_tiles;
        for (uint32_t c = 0; c < n_sv_tiles; ++c) {
            __fp16 * o_tile = head->delta_tiles + (c * 2u) * HMX_FP16_TILE_N_ELMS;
            hmx_fa_qk_dot_tile_pipe(inv_r0, c_tiles, o_tile + 0u * HMX_FP16_TILE_N_ELMS, 1u, &prev_out);
            hmx_fa_qk_dot_tile_pipe(inv_r1, c_tiles, o_tile + 1u * HMX_FP16_TILE_N_ELMS, 2u, &prev_out);
            c_tiles += dot_stride;
        }
    }
    hmx_fa_pipe_flush(prev_out);
}

static void gdn_hmx_o_intra_worker(const htp_thread_t * th, void * data) {
    (void) th;
    const struct htp_gdn_batch_context * bctx = (const struct htp_gdn_batch_context *) data;
    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int) bctx->hmx_scales));
    hmx_fa_pipe_init();
    __fp16 * prev_out = NULL;
    const uint32_t n_sv_tiles = bctx->S_v >> 5;
    const size_t   dot_stride = 2u * HMX_FP16_TILE_N_ELMS;
    // a_row_tiles[0,1] is strictly zero, so row tile 0 only needs dot tile 0.
    for (uint32_t h = 0; h < bctx->n_batch; ++h) {
        const __fp16 * a_r0 = bctx->heads[h].a_row_tiles + 0u * dot_stride;
        const __fp16 * a_r1 = bctx->heads[h].a_row_tiles + 1u * dot_stride;
        const __fp16 * d_c  = bctx->heads[h].delta_tiles;
        __fp16 *       o_r0 = bctx->heads[h].o_intra_tiles;
        __fp16 *       o_r1 = bctx->heads[h].o_intra_tiles + n_sv_tiles * HMX_FP16_TILE_N_ELMS;
        for (uint32_t c = 0; c < n_sv_tiles; ++c) {
            hmx_fa_qk_dot_tile_pipe(a_r0, d_c, o_r0 + c * HMX_FP16_TILE_N_ELMS, 1u, &prev_out);
            hmx_fa_qk_dot_tile_pipe(a_r1, d_c, o_r1 + c * HMX_FP16_TILE_N_ELMS, 2u, &prev_out);
            d_c += dot_stride;
        }
    }
    hmx_fa_pipe_flush(prev_out);
}

static void gdn_hmx_s_update_worker(const htp_thread_t * th, void * data) {
    (void) th;
    const struct htp_gdn_batch_context * bctx = (const struct htp_gdn_batch_context *) data;
    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int) bctx->hmx_scales));
    hmx_fa_pipe_init();
    __fp16 * prev_out = NULL;
    const uint32_t n_sv_tiles = bctx->S_v >> 5;
    const uint32_t buf_idx    = bctx->s_update_buf;
    for (uint32_t h = 0; h < bctx->n_batch; ++h) {
        gdn_hmx_run_gemm_pipe(bctx->heads[h].d_row_tiles, bctx->heads[h].k_col_tiles_64x128[buf_idx], bctx->heads[h].s_update_tiles, n_sv_tiles, n_sv_tiles, 2u, &prev_out);
    }
    hmx_fa_pipe_flush(prev_out);
}

static inline float gdn_vtcm_load_f32(const float * vtcm_arr, uint32_t idx) {
    const HVX_Vector v = hvx_vmem(&vtcm_arr[idx & ~31u]);
    union {
        int32_t i;
        float   f;
    } u;
    u.i = Q6_R_vextract_VR(v, (idx & 31u) * 4u);
    return u.f;
}

static inline void gdn_f32_to_hmx_row_tiles_and_f16(
    __fp16 * restrict dst_tiles,
    __fp16 * restrict dst_prime_tiles,
    __fp16 * restrict dst_f16,
    const float * restrict src,
    const __fp16 * restrict scale_per_row,
    uint32_t n_rows,
    uint32_t n_cols,
    const bool write_f16,
    const bool dst_col_major_tiles
) {
    const uint32_t   n_col_tiles = n_cols >> 5;
    const HVX_Vector v_scale_f16 = hvx_vmem(scale_per_row);

    for (uint32_t r = 0; r < n_rows; r += 2) {
        uint32_t r0 = r >> 5;
        uint32_t r1 = (r & 31u) >> 1;
        const float * p0 = src + (r + 0) * n_cols;
        const float * p1 = src + (r + 1) * n_cols;

        const uint32_t pair = (uint32_t) Q6_R_vextract_VR(v_scale_f16, r * 2u);
        HVX_Vector v_scale = Q6_V_vsplat_R(pair);

        for (uint32_t c = 0; c < n_col_tiles; c += 2) {
            HVX_Vector v0_0 = hvx_vmem(p0 + (c + 0) * 32);
            HVX_Vector v1_0 = hvx_vmem(p1 + (c + 0) * 32);
            HVX_Vector v0_1 = hvx_vmem(p0 + (c + 1) * 32);
            HVX_Vector v1_1 = hvx_vmem(p1 + (c + 1) * 32);

            HVX_Vector vh0 = hvx_vec_f32_to_f16_shuff(v0_0, v1_0);
            HVX_Vector vh1 = hvx_vec_f32_to_f16_shuff(v0_1, v1_1);
            const size_t t0_idx = dst_col_major_tiles ? ((size_t) (c + 0) * 2u + r0) : ((size_t) r0 * n_col_tiles + c + 0);
            const size_t t1_idx = dst_col_major_tiles ? ((size_t) (c + 1) * 2u + r0) : ((size_t) r0 * n_col_tiles + c + 1);
            __fp16 * tile0 = dst_tiles + t0_idx * HMX_FP16_TILE_N_ELMS;
            __fp16 * tile1 = dst_tiles + t1_idx * HMX_FP16_TILE_N_ELMS;
            ((HVX_Vector *) tile0)[r1] = vh0;
            ((HVX_Vector *) tile1)[r1] = vh1;

            HVX_Vector vh0_s = hvx_vec_mul_f16_f16(vh0, v_scale);
            HVX_Vector vh1_s = hvx_vec_mul_f16_f16(vh1, v_scale);
            __fp16 * tile0_s = dst_prime_tiles + (r0 * n_col_tiles + c + 0) * HMX_FP16_TILE_N_ELMS;
            __fp16 * tile1_s = dst_prime_tiles + (r0 * n_col_tiles + c + 1) * HMX_FP16_TILE_N_ELMS;
            ((HVX_Vector *) tile0_s)[r1] = vh0_s;
            ((HVX_Vector *) tile1_s)[r1] = vh1_s;

            if (write_f16) {
                HVX_VectorPair vp01 = Q6_W_vdeal_VVR(vh1, vh0, -2);
                hvx_vmem(dst_f16 + (r + 0) * n_cols + c * 32) = Q6_V_lo_W(vp01);
                hvx_vmem(dst_f16 + (r + 1) * n_cols + c * 32) = Q6_V_hi_W(vp01);
            }
        }
    }
}

static __attribute__((noinline)) void gdn_f16_to_hmx_row_tiles(
    __fp16 * restrict dst_tiles,
    __fp16 * restrict dst_prime_tiles,
    const __fp16 * restrict src,
    const __fp16 * restrict scale_per_row,
    uint32_t n_rows,
    uint32_t n_cols,
    const bool dst_col_major_tiles
) {
    const uint32_t n_col_tiles     = n_cols >> 5;
    const uint32_t n_row_tiles     = n_rows >> 5;
    const size_t   row_stride2     = (size_t) n_cols * 2u;
    uint32_t scale_w[32] __attribute__((aligned(128)));
    *(HVX_Vector *) scale_w = hvx_vmem(scale_per_row);

    for (uint32_t r0 = 0; r0 < n_row_tiles; ++r0) {
        const uint32_t * restrict sw = scale_w + (r0 << 4);
        const __fp16 * restrict src_r0 = src + (size_t) (r0 << 5) * n_cols;

        for (uint32_t c = 0; c < n_col_tiles; c += 2u) {
            const size_t t0_idx = dst_col_major_tiles ? ((size_t) (c + 0u) * 2u + r0) : ((size_t) r0 * n_col_tiles + c + 0u);
            const size_t t1_idx = dst_col_major_tiles ? ((size_t) (c + 1u) * 2u + r0) : ((size_t) r0 * n_col_tiles + c + 1u);
            HVX_Vector * restrict tile0   = (HVX_Vector *) (dst_tiles + t0_idx * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * restrict tile1   = (HVX_Vector *) (dst_tiles + t1_idx * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * restrict tile0_s = (HVX_Vector *) (dst_prime_tiles + ((size_t) r0 * n_col_tiles + c + 0u) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * restrict tile1_s = (HVX_Vector *) (dst_prime_tiles + ((size_t) r0 * n_col_tiles + c + 1u) * HMX_FP16_TILE_N_ELMS);
            const __fp16 * restrict p     = src_r0 + (size_t) c * 32u;

            for (uint32_t r1 = 0; r1 < 16u; ++r1) {
                const HVX_Vector     vr0     = hvx_vmem(p);
                const HVX_Vector     vr1     = hvx_vmem(p + n_cols);
                const HVX_Vector     v_scale = Q6_V_vsplat_R(sw[r1]);
                const HVX_VectorPair vp      = Q6_W_vshuff_VVR(vr1, vr0, -2);
                const HVX_Vector     vh0     = Q6_V_lo_W(vp);
                const HVX_Vector     vh1     = Q6_V_hi_W(vp);
                p += row_stride2;

                tile0[r1]   = vh0;
                tile1[r1]   = vh1;
                tile0_s[r1] = hvx_vec_mul_f16_f16(vh0, v_scale);
                tile1_s[r1] = hvx_vec_mul_f16_f16(vh1, v_scale);
            }
        }
    }
}

static __attribute__((noinline)) void gdn_phase1a_pack_k_f16_tile(
    __fp16 * restrict dst_cm_tiles,
    __fp16 * restrict dst_prime_tiles,
    __fp16 * restrict dst_kt_tiles,
    const __fp16 * restrict src,
    const uint32_t * restrict scale_w,
    uint32_t n_cols,
    uint32_t ct,
    uint32_t i
) {
    const uint32_t n_col_tiles     = n_cols >> 5;
    const size_t   row_byte_stride = (size_t) n_cols * sizeof(__fp16);
    const uint32_t c               = i * 2u;
    HVX_Vector * restrict cm0 = (HVX_Vector *) (dst_cm_tiles + ((size_t) (c + 0u) * 2u + ct) * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict cm1 = (HVX_Vector *) (dst_cm_tiles + ((size_t) (c + 1u) * 2u + ct) * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict pr0 = (HVX_Vector *) (dst_prime_tiles + ((size_t) ct * n_col_tiles + c + 0u) * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict pr1 = (HVX_Vector *) (dst_prime_tiles + ((size_t) ct * n_col_tiles + c + 1u) * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict t0  = (HVX_Vector *) (dst_kt_tiles + ((size_t) ct * n_col_tiles + c) * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict t1  = t0 + 16;

    #pragma clang loop unroll(disable)
    for (uint32_t g = 0; g < 4u; ++g) {
        const uint32_t rb = ct * 32u + 8u * g;
        const uint8_t * p = (const uint8_t *) (src + (size_t) rb * n_cols + (size_t) i * 64u);
        HVX_Vector rv[8];

        #pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            const HVX_Vector vr0 = hvx_vmem(p + (size_t) (2u * k + 0u) * row_byte_stride);
            const HVX_Vector vr1 = hvx_vmem(p + (size_t) (2u * k + 1u) * row_byte_stride);
            rv[2u * k + 0u] = vr0;
            rv[2u * k + 1u] = vr1;

            const HVX_VectorPair vp      = Q6_W_vshuff_VVR(vr1, vr0, -2);
            const HVX_Vector     vh0     = Q6_V_lo_W(vp);
            const HVX_Vector     vh1     = Q6_V_hi_W(vp);
            const HVX_Vector     v_scale = Q6_V_vsplat_R(scale_w[(rb >> 1) + k]);
            const uint32_t       r1      = 4u * g + k;
            cm0[r1] = vh0;
            cm1[r1] = vh1;
            pr0[r1] = hvx_vec_mul_f16_f16(vh0, v_scale);
            pr1[r1] = hvx_vec_mul_f16_f16(vh1, v_scale);
        }

        const HVX_VectorPair p01 = Q6_W_vshuff_VVR(rv[1], rv[0], -4);
        const HVX_VectorPair p23 = Q6_W_vshuff_VVR(rv[3], rv[2], -4);
        const HVX_VectorPair p45 = Q6_W_vshuff_VVR(rv[5], rv[4], -4);
        const HVX_VectorPair p67 = Q6_W_vshuff_VVR(rv[7], rv[6], -4);
        HVX_Vector r0 = Q6_V_lo_W(p01), r1 = Q6_V_hi_W(p01);
        HVX_Vector r2 = Q6_V_lo_W(p23), r3 = Q6_V_hi_W(p23);
        HVX_Vector r4 = Q6_V_lo_W(p45), r5 = Q6_V_hi_W(p45);
        HVX_Vector r6 = Q6_V_lo_W(p67), r7 = Q6_V_hi_W(p67);

        const HVX_VectorPair p02 = Q6_W_vshuff_VVR(r2, r0, -8);
        const HVX_VectorPair p13 = Q6_W_vshuff_VVR(r3, r1, -8);
        const HVX_VectorPair p46 = Q6_W_vshuff_VVR(r6, r4, -8);
        const HVX_VectorPair p57 = Q6_W_vshuff_VVR(r7, r5, -8);
        r0 = Q6_V_lo_W(p02); r2 = Q6_V_hi_W(p02);
        r1 = Q6_V_lo_W(p13); r3 = Q6_V_hi_W(p13);
        r4 = Q6_V_lo_W(p46); r6 = Q6_V_hi_W(p46);
        r5 = Q6_V_lo_W(p57); r7 = Q6_V_hi_W(p57);

        const HVX_VectorPair p04 = Q6_W_vshuff_VVR(r4, r0, -16);
        const HVX_VectorPair p15 = Q6_W_vshuff_VVR(r5, r1, -16);
        const HVX_VectorPair p26 = Q6_W_vshuff_VVR(r6, r2, -16);
        const HVX_VectorPair p37 = Q6_W_vshuff_VVR(r7, r3, -16);
        t0[ 0 + g] = Q6_V_lo_W(p04); t0[ 4 + g] = Q6_V_hi_W(p04);
        t1[ 0 + g] = Q6_V_lo_W(p15); t1[ 4 + g] = Q6_V_hi_W(p15);
        t0[ 8 + g] = Q6_V_lo_W(p26); t0[12 + g] = Q6_V_hi_W(p26);
        t1[ 8 + g] = Q6_V_lo_W(p37); t1[12 + g] = Q6_V_hi_W(p37);
    }

    #pragma unroll
    for (uint32_t p0 = 0; p0 < 16u; p0 += 4u) {
        const HVX_VectorPair pab = Q6_W_vshuff_VVR(t0[p0 + 1], t0[p0 + 0], -32);
        const HVX_VectorPair pcd = Q6_W_vshuff_VVR(t0[p0 + 3], t0[p0 + 2], -32);
        const HVX_VectorPair o0  = Q6_W_vshuff_VVR(Q6_V_lo_W(pcd), Q6_V_lo_W(pab), -64);
        const HVX_VectorPair o1  = Q6_W_vshuff_VVR(Q6_V_hi_W(pcd), Q6_V_hi_W(pab), -64);
        t0[p0 + 0] = Q6_V_lo_W(o0);
        t0[p0 + 1] = Q6_V_hi_W(o0);
        t0[p0 + 2] = Q6_V_lo_W(o1);
        t0[p0 + 3] = Q6_V_hi_W(o1);
    }

    #pragma unroll
    for (uint32_t p0 = 0; p0 < 16u; p0 += 4u) {
        const HVX_VectorPair pab = Q6_W_vshuff_VVR(t1[p0 + 1], t1[p0 + 0], -32);
        const HVX_VectorPair pcd = Q6_W_vshuff_VVR(t1[p0 + 3], t1[p0 + 2], -32);
        const HVX_VectorPair o0  = Q6_W_vshuff_VVR(Q6_V_lo_W(pcd), Q6_V_lo_W(pab), -64);
        const HVX_VectorPair o1  = Q6_W_vshuff_VVR(Q6_V_hi_W(pcd), Q6_V_hi_W(pab), -64);
        t1[p0 + 0] = Q6_V_lo_W(o0);
        t1[p0 + 1] = Q6_V_hi_W(o0);
        t1[p0 + 2] = Q6_V_lo_W(o1);
        t1[p0 + 3] = Q6_V_hi_W(o1);
    }
}

// Single-pass pack of [64][n_cols] FP16 k into col-major row tiles, scaled prime row tiles, and transposed col tiles.
static __attribute__((noinline)) void gdn_phase1a_pack_k_f16(
    __fp16 * restrict dst_cm_tiles,
    __fp16 * restrict dst_prime_tiles,
    __fp16 * restrict dst_kt_tiles,
    const __fp16 * restrict src,
    const __fp16 * restrict scale_per_row,
    uint32_t n_cols
) {
    const uint32_t n_col_tiles     = n_cols >> 5;
    const uint32_t n_c_iters       = n_col_tiles >> 1;
    const size_t   row_byte_stride = (size_t) n_cols * sizeof(__fp16);
    uint32_t scale_w[32] __attribute__((aligned(128)));
    *(HVX_Vector *) scale_w = hvx_vmem(scale_per_row);

    for (uint32_t ct = 0; ct < 2u; ++ct) {
        for (uint32_t i = 0; i < n_c_iters; ++i) {
            const uint32_t c = i * 2u;
            HVX_Vector * restrict cm0 = (HVX_Vector *) (dst_cm_tiles + ((size_t) (c + 0u) * 2u + ct) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * restrict cm1 = (HVX_Vector *) (dst_cm_tiles + ((size_t) (c + 1u) * 2u + ct) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * restrict pr0 = (HVX_Vector *) (dst_prime_tiles + ((size_t) ct * n_col_tiles + c + 0u) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * restrict pr1 = (HVX_Vector *) (dst_prime_tiles + ((size_t) ct * n_col_tiles + c + 1u) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * restrict t0  = (HVX_Vector *) (dst_kt_tiles + ((size_t) ct * n_col_tiles + c) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * restrict t1  = t0 + 16;

            #pragma clang loop unroll(disable)
            for (uint32_t g = 0; g < 4u; ++g) {
                const uint32_t rb = ct * 32u + 8u * g;
                const uint8_t * p = (const uint8_t *) (src + (size_t) rb * n_cols + (size_t) i * 64u);
                HVX_Vector rv[8];

                #pragma unroll
                for (uint32_t k = 0; k < 4u; ++k) {
                    const HVX_Vector vr0 = hvx_vmem(p + (size_t) (2u * k + 0u) * row_byte_stride);
                    const HVX_Vector vr1 = hvx_vmem(p + (size_t) (2u * k + 1u) * row_byte_stride);
                    rv[2u * k + 0u] = vr0;
                    rv[2u * k + 1u] = vr1;

                    const HVX_VectorPair vp      = Q6_W_vshuff_VVR(vr1, vr0, -2);
                    const HVX_Vector     vh0     = Q6_V_lo_W(vp);
                    const HVX_Vector     vh1     = Q6_V_hi_W(vp);
                    const HVX_Vector     v_scale = Q6_V_vsplat_R(scale_w[(rb >> 1) + k]);
                    const uint32_t       r1      = 4u * g + k;
                    cm0[r1] = vh0;
                    cm1[r1] = vh1;
                    pr0[r1] = hvx_vec_mul_f16_f16(vh0, v_scale);
                    pr1[r1] = hvx_vec_mul_f16_f16(vh1, v_scale);
                }

                const HVX_VectorPair p01 = Q6_W_vshuff_VVR(rv[1], rv[0], -4);
                const HVX_VectorPair p23 = Q6_W_vshuff_VVR(rv[3], rv[2], -4);
                const HVX_VectorPair p45 = Q6_W_vshuff_VVR(rv[5], rv[4], -4);
                const HVX_VectorPair p67 = Q6_W_vshuff_VVR(rv[7], rv[6], -4);
                HVX_Vector r0 = Q6_V_lo_W(p01), r1 = Q6_V_hi_W(p01);
                HVX_Vector r2 = Q6_V_lo_W(p23), r3 = Q6_V_hi_W(p23);
                HVX_Vector r4 = Q6_V_lo_W(p45), r5 = Q6_V_hi_W(p45);
                HVX_Vector r6 = Q6_V_lo_W(p67), r7 = Q6_V_hi_W(p67);

                const HVX_VectorPair p02 = Q6_W_vshuff_VVR(r2, r0, -8);
                const HVX_VectorPair p13 = Q6_W_vshuff_VVR(r3, r1, -8);
                const HVX_VectorPair p46 = Q6_W_vshuff_VVR(r6, r4, -8);
                const HVX_VectorPair p57 = Q6_W_vshuff_VVR(r7, r5, -8);
                r0 = Q6_V_lo_W(p02); r2 = Q6_V_hi_W(p02);
                r1 = Q6_V_lo_W(p13); r3 = Q6_V_hi_W(p13);
                r4 = Q6_V_lo_W(p46); r6 = Q6_V_hi_W(p46);
                r5 = Q6_V_lo_W(p57); r7 = Q6_V_hi_W(p57);

                const HVX_VectorPair p04 = Q6_W_vshuff_VVR(r4, r0, -16);
                const HVX_VectorPair p15 = Q6_W_vshuff_VVR(r5, r1, -16);
                const HVX_VectorPair p26 = Q6_W_vshuff_VVR(r6, r2, -16);
                const HVX_VectorPair p37 = Q6_W_vshuff_VVR(r7, r3, -16);
                t0[ 0 + g] = Q6_V_lo_W(p04); t0[ 4 + g] = Q6_V_hi_W(p04);
                t1[ 0 + g] = Q6_V_lo_W(p15); t1[ 4 + g] = Q6_V_hi_W(p15);
                t0[ 8 + g] = Q6_V_lo_W(p26); t0[12 + g] = Q6_V_hi_W(p26);
                t1[ 8 + g] = Q6_V_lo_W(p37); t1[12 + g] = Q6_V_hi_W(p37);
            }

            #pragma unroll
            for (uint32_t p0 = 0; p0 < 16u; p0 += 4u) {
                const HVX_VectorPair pab = Q6_W_vshuff_VVR(t0[p0 + 1], t0[p0 + 0], -32);
                const HVX_VectorPair pcd = Q6_W_vshuff_VVR(t0[p0 + 3], t0[p0 + 2], -32);
                const HVX_VectorPair o0  = Q6_W_vshuff_VVR(Q6_V_lo_W(pcd), Q6_V_lo_W(pab), -64);
                const HVX_VectorPair o1  = Q6_W_vshuff_VVR(Q6_V_hi_W(pcd), Q6_V_hi_W(pab), -64);
                t0[p0 + 0] = Q6_V_lo_W(o0);
                t0[p0 + 1] = Q6_V_hi_W(o0);
                t0[p0 + 2] = Q6_V_lo_W(o1);
                t0[p0 + 3] = Q6_V_hi_W(o1);
            }

            #pragma unroll
            for (uint32_t p0 = 0; p0 < 16u; p0 += 4u) {
                const HVX_VectorPair pab = Q6_W_vshuff_VVR(t1[p0 + 1], t1[p0 + 0], -32);
                const HVX_VectorPair pcd = Q6_W_vshuff_VVR(t1[p0 + 3], t1[p0 + 2], -32);
                const HVX_VectorPair o0  = Q6_W_vshuff_VVR(Q6_V_lo_W(pcd), Q6_V_lo_W(pab), -64);
                const HVX_VectorPair o1  = Q6_W_vshuff_VVR(Q6_V_hi_W(pcd), Q6_V_hi_W(pab), -64);
                t1[p0 + 0] = Q6_V_lo_W(o0);
                t1[p0 + 1] = Q6_V_hi_W(o0);
                t1[p0 + 2] = Q6_V_lo_W(o1);
                t1[p0 + 3] = Q6_V_hi_W(o1);
            }
        }
    }
}

// Solve (I + L00) * A00 = I and (I + L11) * A11 = I simultaneously in one 128B HVX pass.
// 4-row blocked solve loads a_pair[k] once per 4 rows and resolves the 4x4 diagonal block in registers.
static __attribute__((noinline)) void gdn_invert_lower_32x32_x2(
    HVX_Vector * restrict a_pair,
    const uint32_t * restrict l_pair
) {
    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);

    #pragma clang loop unroll(disable)
    for (uint32_t t = 0; t < 32u; t += 4u) {
        const uint32_t * restrict r0 = l_pair + (t + 0u) * 32u;
        const uint32_t * restrict r1 = l_pair + (t + 1u) * 32u;
        const uint32_t * restrict r2 = l_pair + (t + 2u) * 32u;
        const uint32_t * restrict r3 = l_pair + (t + 3u) * 32u;

        HVX_Vector v0 = Q6_V_vzero();
        HVX_Vector v1 = Q6_V_vzero();
        HVX_Vector v2 = Q6_V_vzero();
        HVX_Vector v3 = Q6_V_vzero();

        #pragma clang loop unroll(disable)
        for (uint32_t k = 0; k < t; k += 2u) {
            const HVX_Vector ak0 = a_pair[k + 0u];
            const HVX_Vector ak1 = a_pair[k + 1u];
            v0 = Q6_Vqf16_vsub_Vqf16Vqf16(v0, Q6_Vqf16_vmpy_VhfVhf(Q6_V_vsplat_R(r0[k]), ak0));
            v1 = Q6_Vqf16_vsub_Vqf16Vqf16(v1, Q6_Vqf16_vmpy_VhfVhf(Q6_V_vsplat_R(r1[k]), ak0));
            v2 = Q6_Vqf16_vsub_Vqf16Vqf16(v2, Q6_Vqf16_vmpy_VhfVhf(Q6_V_vsplat_R(r2[k]), ak0));
            v3 = Q6_Vqf16_vsub_Vqf16Vqf16(v3, Q6_Vqf16_vmpy_VhfVhf(Q6_V_vsplat_R(r3[k]), ak0));
            v0 = Q6_Vqf16_vsub_Vqf16Vqf16(v0, Q6_Vqf16_vmpy_VhfVhf(Q6_V_vsplat_R(r0[k + 1u]), ak1));
            v1 = Q6_Vqf16_vsub_Vqf16Vqf16(v1, Q6_Vqf16_vmpy_VhfVhf(Q6_V_vsplat_R(r1[k + 1u]), ak1));
            v2 = Q6_Vqf16_vsub_Vqf16Vqf16(v2, Q6_Vqf16_vmpy_VhfVhf(Q6_V_vsplat_R(r2[k + 1u]), ak1));
            v3 = Q6_Vqf16_vsub_Vqf16Vqf16(v3, Q6_Vqf16_vmpy_VhfVhf(Q6_V_vsplat_R(r3[k + 1u]), ak1));
        }

        const HVX_VectorPred q_le0 = Q6_Q_vsetq2_R(4u * (t + 1u));
        const HVX_VectorPred q_d0  = (t == 0u) ? q_le0 : Q6_Q_and_QQn(q_le0, Q6_Q_vsetq2_R(4u * t));
        const HVX_Vector     a0    = Q6_V_vand_QV(q_le0, Q6_V_vmux_QVV(q_d0, v_one_f16, Q6_Vhf_equals_Vqf16(v0)));
        a_pair[t + 0u] = a0;

        v1 = Q6_Vqf16_vsub_Vqf16Vqf16(v1, Q6_Vqf16_vmpy_VhfVhf(Q6_V_vsplat_R(r1[t + 0u]), a0));
        v2 = Q6_Vqf16_vsub_Vqf16Vqf16(v2, Q6_Vqf16_vmpy_VhfVhf(Q6_V_vsplat_R(r2[t + 0u]), a0));
        v3 = Q6_Vqf16_vsub_Vqf16Vqf16(v3, Q6_Vqf16_vmpy_VhfVhf(Q6_V_vsplat_R(r3[t + 0u]), a0));

        const HVX_VectorPred q_le1 = Q6_Q_vsetq2_R(4u * (t + 2u));
        const HVX_VectorPred q_d1  = Q6_Q_and_QQn(q_le1, q_le0);
        const HVX_Vector     a1    = Q6_V_vand_QV(q_le1, Q6_V_vmux_QVV(q_d1, v_one_f16, Q6_Vhf_equals_Vqf16(v1)));
        a_pair[t + 1u] = a1;

        v2 = Q6_Vqf16_vsub_Vqf16Vqf16(v2, Q6_Vqf16_vmpy_VhfVhf(Q6_V_vsplat_R(r2[t + 1u]), a1));
        v3 = Q6_Vqf16_vsub_Vqf16Vqf16(v3, Q6_Vqf16_vmpy_VhfVhf(Q6_V_vsplat_R(r3[t + 1u]), a1));

        const HVX_VectorPred q_le2 = Q6_Q_vsetq2_R(4u * (t + 3u));
        const HVX_VectorPred q_d2  = Q6_Q_and_QQn(q_le2, q_le1);
        const HVX_Vector     a2    = Q6_V_vand_QV(q_le2, Q6_V_vmux_QVV(q_d2, v_one_f16, Q6_Vhf_equals_Vqf16(v2)));
        a_pair[t + 2u] = a2;

        v3 = Q6_Vqf16_vsub_Vqf16Vqf16(v3, Q6_Vqf16_vmpy_VhfVhf(Q6_V_vsplat_R(r3[t + 2u]), a2));

        const HVX_VectorPred q_le3 = Q6_Q_vsetq2_R(4u * (t + 4u));
        const HVX_VectorPred q_d3  = Q6_Q_and_QQn(q_le3, q_le2);
        const HVX_Vector     a3    = Q6_V_vand_QV(q_le3, Q6_V_vmux_QVV(q_d3, v_one_f16, Q6_Vhf_equals_Vqf16(v3)));
        a_pair[t + 3u] = a3;
    }
}

static __attribute__((noinline)) void gdn_build_inv_l_blocks(
    __fp16 * restrict inv_row_tiles,
    const __fp16 * restrict kk_tiles,
    const __fp16 * restrict decay_m,
    const float * restrict beta,
    __fp16 * restrict l10_tile,
    __fp16 * restrict neg_a11_tile,
    HVX_Vector * restrict a_rows_vtcm,
    bool use_vtcm_a
) {
    // Keep scalar-read l_pair_buf + beta_u16 in L1D; place a_pair in VTCM when > 4 threads to avoid 32KB L1D thrash.
    uint32_t     l_pair_buf[1024 + 32] __attribute__((aligned(128)));
    HVX_Vector   a_pair_l1[32]         __attribute__((aligned(128)));
    HVX_Vector * a_pair = use_vtcm_a ? a_rows_vtcm : a_pair_l1;

    HVX_Vector * restrict p_lpair    = (HVX_Vector *) l_pair_buf;
    uint16_t * restrict   beta_u16   = (uint16_t *) (l_pair_buf + 1024);
    HVX_Vector * restrict p_l10_tile = (HVX_Vector *) l10_tile;

    HVX_Vector * restrict tile00    = (HVX_Vector *) (inv_row_tiles + 0 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict tile11    = (HVX_Vector *) (inv_row_tiles + 3 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict p_neg_a11 = (HVX_Vector *) neg_a11_tile;

    const HVX_Vector * restrict kk00 = (const HVX_Vector *) (kk_tiles + 0 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * restrict kk10 = (const HVX_Vector *) (kk_tiles + 2 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * restrict kk11 = (const HVX_Vector *) (kk_tiles + 3 * HMX_FP16_TILE_N_ELMS);

    hvx_vmem(beta_u16) = hvx_vec_f32_to_f16(hvx_vmem(beta + 0), hvx_vmem(beta + 32));

    {
        const uint32_t * restrict   beta_u32 = (const uint32_t *) beta_u16;
        const HVX_Vector * restrict dm00     = (const HVX_Vector *) (decay_m + 0 * 64);
        const HVX_Vector * restrict dm10     = (const HVX_Vector *) (decay_m + 16 * 64);
        const HVX_Vector * restrict dm11     = (const HVX_Vector *) (decay_m + 32 * 64);

        for (uint32_t r = 0; r < 16; ++r) {
            const uint32_t   t0  = 2u * r;
            const uint32_t   t1  = t0 + 1u;
            const HVX_Vector vb0 = Q6_V_vsplat_R(beta_u32[r]);
            const HVX_Vector vb1 = Q6_V_vsplat_R(beta_u32[16u + r]);

#if __HVX_ARCH__ >= 85
            const HVX_Vector m00 = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vmpy_VhfVhf(kk00[r], dm00[r]), vb0);
            const HVX_Vector m10 = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vmpy_VhfVhf(kk10[r], dm10[r]), vb1);
            const HVX_Vector m11 = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vmpy_VhfVhf(kk11[r], dm11[r]), vb1);
#else
            const HVX_Vector m00 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(kk00[r], dm00[r]), vb0));
            const HVX_Vector m10 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(kk10[r], dm10[r]), vb1));
            const HVX_Vector m11 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(kk11[r], dm11[r]), vb1));
#endif
            p_l10_tile[r] = m10;
            const HVX_VectorPair vp = Q6_W_vdeal_VVR(m11, m00, -2);
            p_lpair[t0]   = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
            p_lpair[t1]   = Q6_Vh_vshuff_Vh(Q6_V_hi_W(vp));
        }
    }

    gdn_invert_lower_32x32_x2(a_pair, l_pair_buf);

    const HVX_Vector v_sign = Q6_Vh_vsplat_R(0x8000);
    for (uint32_t r = 0; r < 16; ++r) {
        HVX_VectorPair vd = Q6_W_vdeal_VVR(a_pair[2u * r + 1u], a_pair[2u * r + 0u], -2);
        tile00[r]         = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vd));
        HVX_Vector t11    = Q6_Vh_vshuff_Vh(Q6_V_hi_W(vd));
        tile11[r]         = t11;
        p_neg_a11[r]      = Q6_V_vxor_VV(t11, v_sign);
    }
}

static inline void gdn_dma_push_chunk_inputs(
    dma_queue * dma_q,
    float * vtcm_q,
    float * vtcm_k,
    float * vtcm_v,
    const struct htp_tensor * q,
    const struct htp_tensor * k,
    const struct htp_tensor * v,
    uint32_t iq3, uint32_t iq1,
    uint32_t ik3, uint32_t ik1,
    uint32_t iv3, uint32_t iv1,
    uint32_t t_chunk,
    uint32_t chunk_size,
    uint32_t S_v
) {
    const dma_addr_t q_dma = q->data + (iq3 * q->nb[3] + t_chunk * q->nb[2] + iq1 * q->nb[1]);
    const dma_addr_t k_dma = k->data + (ik3 * k->nb[3] + t_chunk * k->nb[2] + ik1 * k->nb[1]);
    const dma_addr_t v_dma = v->data + (iv3 * v->nb[3] + t_chunk * v->nb[2] + iv1 * v->nb[1]);

    const uint32_t q_row_bytes = S_v * ((q->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));
    const uint32_t k_row_bytes = S_v * ((k->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));
    const uint32_t v_row_bytes = S_v * ((v->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));

    dma_queue_push(dma_q, dma_make_data(vtcm_q, q_dma), q_row_bytes, q->nb[2], q_row_bytes, chunk_size);
    dma_queue_push(dma_q, dma_make_data(vtcm_k, k_dma), k_row_bytes, k->nb[2], k_row_bytes, chunk_size);
    dma_queue_push(dma_q, dma_make_data(vtcm_v, v_dma), v_row_bytes, v->nb[2], v_row_bytes, chunk_size);
}

static inline void gdn_dma_push_chunk_gb(
    dma_queue * dma_q,
    float * vtcm_g_raw,
    float * vtcm_b_raw,
    const struct htp_tensor * g,
    const struct htp_tensor * beta,
    uint32_t iv3,
    uint32_t iv1,
    uint32_t t_chunk,
    uint32_t chunk_size,
    uint32_t n_batch
) {
    const dma_addr_t g_dma    = g->data + (iv3 * g->nb[3] + t_chunk * g->nb[2] + iv1 * g->nb[1]);
    const dma_addr_t beta_dma = beta->data + (iv3 * beta->nb[3] + t_chunk * beta->nb[2] + iv1 * beta->nb[1]);
    const uint32_t row_bytes  = n_batch * sizeof(float);
    const uint32_t dst_stride = (n_batch > 1) ? row_bytes + sizeof(float) : row_bytes;

    dma_queue_push(dma_q, dma_make_data(vtcm_g_raw, g_dma), dst_stride, g->nb[2], row_bytes, chunk_size);
    dma_queue_push(dma_q, dma_make_data(vtcm_b_raw, beta_dma), dst_stride, beta->nb[2], row_bytes, chunk_size);
}

// In-place stages 1-3 (-4, -8, -16) of 5-stage 32x64 FP16 tile-pair transpose.
static inline void gdn_transpose_8rows_stage123(
    HVX_Vector * restrict dst_tile0,
    HVX_Vector * restrict dst_tile1,
    const HVX_Vector      rv[8],
    uint32_t              g
) {
    const HVX_VectorPair p01 = Q6_W_vshuff_VVR(rv[1], rv[0], -4);
    const HVX_VectorPair p23 = Q6_W_vshuff_VVR(rv[3], rv[2], -4);
    const HVX_VectorPair p45 = Q6_W_vshuff_VVR(rv[5], rv[4], -4);
    const HVX_VectorPair p67 = Q6_W_vshuff_VVR(rv[7], rv[6], -4);
    HVX_Vector r0 = Q6_V_lo_W(p01), r1 = Q6_V_hi_W(p01);
    HVX_Vector r2 = Q6_V_lo_W(p23), r3 = Q6_V_hi_W(p23);
    HVX_Vector r4 = Q6_V_lo_W(p45), r5 = Q6_V_hi_W(p45);
    HVX_Vector r6 = Q6_V_lo_W(p67), r7 = Q6_V_hi_W(p67);

    const HVX_VectorPair p02 = Q6_W_vshuff_VVR(r2, r0, -8);
    const HVX_VectorPair p13 = Q6_W_vshuff_VVR(r3, r1, -8);
    const HVX_VectorPair p46 = Q6_W_vshuff_VVR(r6, r4, -8);
    const HVX_VectorPair p57 = Q6_W_vshuff_VVR(r7, r5, -8);
    r0 = Q6_V_lo_W(p02); r2 = Q6_V_hi_W(p02);
    r1 = Q6_V_lo_W(p13); r3 = Q6_V_hi_W(p13);
    r4 = Q6_V_lo_W(p46); r6 = Q6_V_hi_W(p46);
    r5 = Q6_V_lo_W(p57); r7 = Q6_V_hi_W(p57);

    const HVX_VectorPair p04 = Q6_W_vshuff_VVR(r4, r0, -16);
    const HVX_VectorPair p15 = Q6_W_vshuff_VVR(r5, r1, -16);
    const HVX_VectorPair p26 = Q6_W_vshuff_VVR(r6, r2, -16);
    const HVX_VectorPair p37 = Q6_W_vshuff_VVR(r7, r3, -16);

    dst_tile0[ 0 + g] = Q6_V_lo_W(p04); dst_tile0[ 4 + g] = Q6_V_hi_W(p04);
    dst_tile1[ 0 + g] = Q6_V_lo_W(p15); dst_tile1[ 4 + g] = Q6_V_hi_W(p15);
    dst_tile0[ 8 + g] = Q6_V_lo_W(p26); dst_tile0[12 + g] = Q6_V_hi_W(p26);
    dst_tile1[ 8 + g] = Q6_V_lo_W(p37); dst_tile1[12 + g] = Q6_V_hi_W(p37);
}

static inline void gdn_transpose_4pairs_stage123(
    HVX_Vector * restrict dst,
    HVX_Vector            v0,
    HVX_Vector            v1,
    HVX_Vector            v2,
    HVX_Vector            v3,
    uint32_t              g
) {
    // Each v[k] packs [row(2k) cols 0..31, row(2k+1) cols 0..31] from Q6_W_vdeal_VVR(..., -2).
    const HVX_VectorPair p0 = Q6_W_vshuff_VVR(v1, v0, -4);
    const HVX_VectorPair p1 = Q6_W_vshuff_VVR(v3, v2, -4);
    const HVX_VectorPair q0 = Q6_W_vshuff_VVR(Q6_V_hi_W(p0), Q6_V_lo_W(p0), -4);
    const HVX_VectorPair q1 = Q6_W_vshuff_VVR(Q6_V_hi_W(p1), Q6_V_lo_W(p1), -4);
    const HVX_VectorPair s0 = Q6_W_vshuff_VVR(Q6_V_lo_W(q1), Q6_V_lo_W(q0), -16);
    const HVX_VectorPair s1 = Q6_W_vshuff_VVR(Q6_V_hi_W(q1), Q6_V_hi_W(q0), -16);

    dst[ 0 + g] = Q6_V_lo_W(s0);
    dst[ 4 + g] = Q6_V_hi_W(s0);
    dst[ 8 + g] = Q6_V_lo_W(s1);
    dst[12 + g] = Q6_V_hi_W(s1);
}

static inline void gdn_transpose_pair_stage45(
    HVX_Vector * restrict dst_tile0,
    HVX_Vector * restrict dst_tile1
) {
    for (uint32_t t = 0; t < 2; ++t) {
        HVX_Vector * dst = t ? dst_tile1 : dst_tile0;
        for (uint32_t p0 = 0; p0 < 16; p0 += 4) {
            const HVX_Vector     a    = dst[p0 + 0];
            const HVX_Vector     b    = dst[p0 + 1];
            const HVX_Vector     c    = dst[p0 + 2];
            const HVX_Vector     d    = dst[p0 + 3];
            const HVX_VectorPair pab  = Q6_W_vshuff_VVR(b, a, -32);
            const HVX_VectorPair pcd  = Q6_W_vshuff_VVR(d, c, -32);
            const HVX_VectorPair out0 = Q6_W_vshuff_VVR(Q6_V_lo_W(pcd), Q6_V_lo_W(pab), -64);
            const HVX_VectorPair out1 = Q6_W_vshuff_VVR(Q6_V_hi_W(pcd), Q6_V_hi_W(pab), -64);
            dst[p0 + 0] = Q6_V_lo_W(out0);
            dst[p0 + 1] = Q6_V_hi_W(out0);
            dst[p0 + 2] = Q6_V_lo_W(out1);
            dst[p0 + 3] = Q6_V_hi_W(out1);
        }
    }
}

static inline void gdn_pack_s_col_tiles(
    __fp16 * restrict vtcm_s_col_tiles,
    const float * restrict vtcm_s_state,
    uint32_t S_v
) {
    const uint32_t n_k_tiles = S_v >> 5;

    for (uint32_t ct = 0; ct < n_k_tiles; ++ct) {
        for (uint32_t d = 0; d < (S_v >> 6); ++d) {
            HVX_Vector * dst_tile0 = (HVX_Vector *) (vtcm_s_col_tiles + (size_t) (ct * n_k_tiles + 2 * d + 0) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * dst_tile1 = (HVX_Vector *) (vtcm_s_col_tiles + (size_t) (ct * n_k_tiles + 2 * d + 1) * HMX_FP16_TILE_N_ELMS);

            for (uint32_t g = 0; g < 4; ++g) {
                HVX_Vector rv[8];
                #pragma clang loop unroll(full)
                for (uint32_t k = 0; k < 8; ++k) {
                    const float * s = vtcm_s_state + (size_t) (ct * 32u + g * 8u + k) * S_v + d * 64u;
                    rv[k] = hvx_vec_f32_to_f16(hvx_vmem(s + 0), hvx_vmem(s + 32));
                }
                gdn_transpose_8rows_stage123(dst_tile0, dst_tile1, rv, g);
            }
            gdn_transpose_pair_stage45(dst_tile0, dst_tile1);
        }
    }
}

// Device-side VTCM layout with per-head bank staggering (+512B HVX, +2048B HMX) and optional
// double-buffered s_state to overlap batch-boundary writebacks with next-batch prefetch.
static bool gdn_hmx_vtcm_layout_build_staggered(
    struct htp_gdn_hmx_vtcm_layout * L,
    uint32_t S_v,
    uint32_t chunk_size,
    uint32_t n_heads_batch,
    uint32_t n_hvx,
    size_t   vtcm_size,
    size_t * off_s_state_alt_out,
    size_t * decay_stride_out,
    size_t * row_vecs_stride_out,
    size_t * hvx_scratch_stride_out
) {
    if (n_heads_batch <= 1u) {
        return false;
    }

    memset(L, 0, sizeof(*L));
    L->n_heads_batch = n_heads_batch;
    L->n_hvx         = n_hvx;

    const size_t bh  = (size_t) n_heads_batch;
    const size_t nth = (size_t) (n_hvx > 0 ? n_hvx : 1);

    const size_t state_f32_sz   = hex_round_up(S_v * S_v * sizeof(float), 2048) + 512u;
    const size_t n_sv_tiles     = S_v / 32;
    const size_t state_tiles_sz = n_sv_tiles * n_sv_tiles * 2048 + 2048u;
    const size_t dma_chunk_sz   = hex_round_up(chunk_size * S_v * sizeof(float), 2048) + 512u;
    const size_t dma_scalar_sz  = hex_round_up(chunk_size * sizeof(float), 128);
    const size_t act_f16_sz     = hex_round_up(chunk_size * S_v * sizeof(__fp16), 2048) + 512u;
    const size_t tile_64xSv_sz  = 2 * n_sv_tiles * 2048 + 2048u;
    const size_t tile_64x64_sz  = 4 * 2048 + 2048u;
    const size_t decay_sz       = 64 * 64 * sizeof(__fp16) + 512u;
    const size_t row_vecs_sz    = 64 * 128 + 512u;
    const size_t hvx_scratch_sz = 64 * 128 + 2048u; // vtcm_m/vtcm_tmp are used by HMX inv10 (2048B aligned)

    L->state_f32_bytes   = state_f32_sz;
    L->state_tiles_bytes = state_tiles_sz;
    L->dma_chunk_bytes   = dma_chunk_sz;
    L->act_f16_bytes     = act_f16_sz;
    L->tile_64xSv_bytes  = tile_64xSv_sz;
    L->tile_64x64_bytes  = tile_64x64_sz;

    size_t off = 0;

    VTCM_LAYOUT_ALLOC(off, off_s_state, bh * state_f32_sz);
    off = hex_align_up(off, HMX_FP16_TILE_SIZE);
    VTCM_LAYOUT_ALLOC(off, off_s_col_tiles,    bh * state_tiles_sz);
    VTCM_LAYOUT_ALLOC(off, off_s_update_tiles, bh * state_tiles_sz);

    VTCM_LAYOUT_ALLOC(off, off_q_f32[0], bh * dma_chunk_sz);
    VTCM_LAYOUT_ALLOC(off, off_q_f32[1], bh * dma_chunk_sz);
    VTCM_LAYOUT_ALLOC(off, off_k_f32[0], bh * dma_chunk_sz);
    VTCM_LAYOUT_ALLOC(off, off_k_f32[1], bh * dma_chunk_sz);
    VTCM_LAYOUT_ALLOC(off, off_v_f32[0], bh * dma_chunk_sz);
    VTCM_LAYOUT_ALLOC(off, off_v_f32[1], bh * dma_chunk_sz);
    VTCM_LAYOUT_ALLOC(off, off_g_f32[0], bh * dma_scalar_sz);
    VTCM_LAYOUT_ALLOC(off, off_g_f32[1], bh * dma_scalar_sz);
    VTCM_LAYOUT_ALLOC(off, off_b_f32[0], bh * dma_scalar_sz);
    VTCM_LAYOUT_ALLOC(off, off_b_f32[1], bh * dma_scalar_sz);
    const size_t raw_gb_sz = hex_round_up((bh + 1) * chunk_size * sizeof(float), 128);
    VTCM_LAYOUT_ALLOC(off, off_g_raw[0], raw_gb_sz);
    VTCM_LAYOUT_ALLOC(off, off_g_raw[1], raw_gb_sz);
    VTCM_LAYOUT_ALLOC(off, off_b_raw[0], raw_gb_sz);
    VTCM_LAYOUT_ALLOC(off, off_b_raw[1], raw_gb_sz);
    VTCM_LAYOUT_ALLOC(off, off_o_f32[0], bh * dma_chunk_sz);
    VTCM_LAYOUT_ALLOC(off, off_o_f32[1], bh * dma_chunk_sz);

    VTCM_LAYOUT_ALLOC(off, off_k_f16, bh * act_f16_sz);

    off = hex_align_up(off, HMX_FP16_TILE_SIZE);
    VTCM_LAYOUT_ALLOC(off, off_q_row_tiles,           bh * tile_64xSv_sz);
    VTCM_LAYOUT_ALLOC(off, off_q_prime_row_tiles,     bh * tile_64xSv_sz);
    VTCM_LAYOUT_ALLOC(off, off_k_row_tiles,           bh * tile_64xSv_sz);
    VTCM_LAYOUT_ALLOC(off, off_k_col_tiles,           bh * tile_64xSv_sz);
    VTCM_LAYOUT_ALLOC(off, off_k_prime_row_tiles,     bh * tile_64xSv_sz);
    VTCM_LAYOUT_ALLOC(off, off_k_col_tiles_64x128[0], bh * tile_64xSv_sz);
    VTCM_LAYOUT_ALLOC(off, off_k_col_tiles_64x128[1], bh * tile_64xSv_sz);
    VTCM_LAYOUT_ALLOC(off, off_kk_tiles,              bh * tile_64x64_sz);
    VTCM_LAYOUT_ALLOC(off, off_qk_tiles,              bh * tile_64x64_sz);
    VTCM_LAYOUT_ALLOC(off, off_v_inter_tiles,         bh * tile_64xSv_sz);
    VTCM_LAYOUT_ALLOC(off, off_o_inter_tiles,         bh * tile_64xSv_sz);
    VTCM_LAYOUT_ALLOC(off, off_inv_row_tiles,         bh * tile_64x64_sz);
    VTCM_LAYOUT_ALLOC(off, off_a_row_tiles,           bh * tile_64x64_sz);
    VTCM_LAYOUT_ALLOC(off, off_v_prime_col_tiles,     bh * tile_64xSv_sz);
    VTCM_LAYOUT_ALLOC(off, off_delta_tiles,           bh * tile_64xSv_sz);
    VTCM_LAYOUT_ALLOC(off, off_o_intra_tiles,         bh * tile_64xSv_sz);
    VTCM_LAYOUT_ALLOC(off, off_d_row_tiles,           bh * tile_64xSv_sz);

    VTCM_LAYOUT_ALLOC(off, off_gamma,          bh * dma_scalar_sz);
    VTCM_LAYOUT_ALLOC(off, off_lambda_init[0], bh * dma_scalar_sz);
    VTCM_LAYOUT_ALLOC(off, off_lambda_init[1], bh * dma_scalar_sz);
    VTCM_LAYOUT_ALLOC(off, off_decay_m,        bh * decay_sz);
    VTCM_LAYOUT_ALLOC(off, off_decay_a,        bh * decay_sz);
    VTCM_LAYOUT_ALLOC(off, off_rows_kk,        bh * row_vecs_sz);
    VTCM_LAYOUT_ALLOC(off, off_rows_qk,        bh * row_vecs_sz);
    VTCM_LAYOUT_ALLOC(off, off_rows_inv,       bh * row_vecs_sz);
    VTCM_LAYOUT_ALLOC(off, off_rows_a,         bh * row_vecs_sz);

    off = hex_align_up(off, HMX_FP16_TILE_SIZE);
    VTCM_LAYOUT_ALLOC(off, off_hvx_scratch, nth * hvx_scratch_sz);
    off = hex_align_up(off, HMX_FP16_TILE_SIZE);
    VTCM_LAYOUT_ALLOC(off, off_scales_1, HMX_FP16_TILE_SIZE);

    if (off > vtcm_size) {
        return false;
    }

    size_t off_alt = 0;
    const size_t alt_start = hex_align_up(off, 128);
    if (alt_start + bh * state_f32_sz <= vtcm_size) {
        off_alt = alt_start;
        off     = alt_start + bh * state_f32_sz;
    }

    L->total_bytes          = off;
    *off_s_state_alt_out    = off_alt;
    *decay_stride_out       = decay_sz;
    *row_vecs_stride_out    = row_vecs_sz;
    *hvx_scratch_stride_out = hvx_scratch_sz;
    return true;
}

static inline void gdn_init_head_ptrs(
    struct htp_gdn_head_ptrs * head,
    const struct htp_gdn_hmx_vtcm_layout * L,
    uint8_t * vtcm_base,
    size_t off_s_state_cur,
    size_t decay_sz,
    size_t row_vecs_sz,
    size_t hvx_scratch_sz,
    uint32_t h,
    uint32_t base_iv1,
    uint32_t iv3,
    uint32_t is3,
    const struct htp_tensor * q,
    const struct htp_tensor * k,
    const struct htp_tensor * v,
    const struct htp_tensor * state,
    const struct htp_tensor * dst,
    const struct htp_tensor * dst_cache,
    const struct htp_gdn_kernel_params * kparams,
    uint32_t S_v,
    uint32_t H,
    uint32_t n_tokens,
    uint32_t chunk_size
) {
    (void) v;
    const size_t dma_scalar_sz = hex_round_up(chunk_size * sizeof(float), 128);

    head->s_state        = VTCM_LAYOUT_PTR(float, vtcm_base, off_s_state_cur + h * L->state_f32_bytes);
    head->s_col_tiles    = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_s_col_tiles + h * L->state_tiles_bytes);
    head->s_update_tiles = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_s_update_tiles + h * L->state_tiles_bytes);

    head->q_f32[0] = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_q_f32[0] + h * L->dma_chunk_bytes);
    head->q_f32[1] = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_q_f32[1] + h * L->dma_chunk_bytes);
    head->k_f32[0] = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_k_f32[0] + h * L->dma_chunk_bytes);
    head->k_f32[1] = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_k_f32[1] + h * L->dma_chunk_bytes);
    head->v_f32[0] = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_v_f32[0] + h * L->dma_chunk_bytes);
    head->v_f32[1] = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_v_f32[1] + h * L->dma_chunk_bytes);
    head->g_f32[0] = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_g_f32[0] + h * dma_scalar_sz);
    head->g_f32[1] = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_g_f32[1] + h * dma_scalar_sz);
    head->b_f32[0] = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_b_f32[0] + h * dma_scalar_sz);
    head->b_f32[1] = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_b_f32[1] + h * dma_scalar_sz);
    head->o_f32[0] = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_o_f32[0] + h * L->dma_chunk_bytes);
    head->o_f32[1] = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_o_f32[1] + h * L->dma_chunk_bytes);

    head->k_f16 = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_f16 + h * L->act_f16_bytes);

    head->q_row_tiles           = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_q_row_tiles + h * L->tile_64xSv_bytes);
    head->q_prime_row_tiles     = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_q_prime_row_tiles + h * L->tile_64xSv_bytes);
    head->k_row_tiles           = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_row_tiles + h * L->tile_64xSv_bytes);
    head->k_col_tiles           = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_col_tiles + h * L->tile_64xSv_bytes);
    head->k_prime_row_tiles     = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_prime_row_tiles + h * L->tile_64xSv_bytes);
    head->k_col_tiles_64x128[0] = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_col_tiles_64x128[0] + h * L->tile_64xSv_bytes);
    head->k_col_tiles_64x128[1] = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_col_tiles_64x128[1] + h * L->tile_64xSv_bytes);
    head->kk_tiles              = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_kk_tiles + h * L->tile_64x64_bytes);
    head->qk_tiles              = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_qk_tiles + h * L->tile_64x64_bytes);
    head->v_inter_tiles         = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_v_inter_tiles + h * L->tile_64xSv_bytes);
    head->o_inter_tiles         = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_o_inter_tiles + h * L->tile_64xSv_bytes);
    head->inv_row_tiles         = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_inv_row_tiles + h * L->tile_64x64_bytes);
    head->a_row_tiles           = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_a_row_tiles + h * L->tile_64x64_bytes);
    head->v_prime_col_tiles     = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_v_prime_col_tiles + h * L->tile_64xSv_bytes);
    head->delta_tiles           = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_delta_tiles + h * L->tile_64xSv_bytes);
    head->o_intra_tiles         = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_o_intra_tiles + h * L->tile_64xSv_bytes);
    head->d_row_tiles           = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_d_row_tiles + h * L->tile_64xSv_bytes);

    head->gamma           = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_gamma + h * dma_scalar_sz);
    head->lambda_init_f16 = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_gamma + h * dma_scalar_sz + 128);
    head->lambda_init[0]  = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_lambda_init[0] + h * dma_scalar_sz);
    head->lambda_init[1]  = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_lambda_init[1] + h * dma_scalar_sz);
    head->decay_m         = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_decay_m + h * decay_sz);
    head->decay_a         = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_decay_a + h * decay_sz);

    head->rows_kk  = VTCM_LAYOUT_PTR(HVX_Vector, vtcm_base, L->off_rows_kk + h * row_vecs_sz);
    head->rows_qk  = VTCM_LAYOUT_PTR(HVX_Vector, vtcm_base, L->off_rows_qk + h * row_vecs_sz);
    head->rows_inv = VTCM_LAYOUT_PTR(HVX_Vector, vtcm_base, L->off_rows_inv + h * row_vecs_sz);
    head->rows_a   = VTCM_LAYOUT_PTR(HVX_Vector, vtcm_base, L->off_rows_a + h * row_vecs_sz);

    head->vtcm_m   = VTCM_LAYOUT_PTR(HVX_Vector, vtcm_base, L->off_hvx_scratch + h * hvx_scratch_sz);
    head->vtcm_tmp = head->vtcm_m + 32;

    head->iv1 = base_iv1 + h;
    head->iv3 = iv3;
    head->iq1 = fastmodulo(head->iv1, q->ne[1], &kparams->div_q1);
    head->ik1 = fastmodulo(head->iv1, k->ne[1], &kparams->div_k1);
    head->iq3 = fastdiv(head->iv3, &kparams->div_rq3);
    head->ik3 = fastdiv(head->iv3, &kparams->div_rk3);

    head->state_in_dma = state->data +
        ((size_t) is3 * kparams->state_seq_stride + (size_t) head->iv1 * S_v * S_v) * sizeof(float);

    head->state_out_dma = dst_cache ?
        (dst_cache->data + (head->iv3 * H + head->iv1) * S_v * S_v * sizeof(float)) :
        (dst->data + (S_v * H * n_tokens * kparams->n_seqs + (head->iv3 * H + head->iv1) * S_v * S_v) * sizeof(float));
}

static void gdn_hvx_prologue_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context *       bctx    = (struct htp_gdn_batch_context *) data;
    dma_queue *                          dma_q   = th->dma_q;

    if (i >= bctx->n_batch) {
        dma_queue_flush(dma_q);
        return;
    }

    struct htp_ops_context *             octx    = bctx->octx;
    const struct htp_gdn_kernel_params * kparams = bctx->kparams;
    struct htp_thread_trace *            tr      = th->trace;
    struct htp_gdn_head_ptrs *           head    = &bctx->heads[i];

    const struct htp_tensor * q    = octx->src[0];
    const struct htp_tensor * k    = octx->src[1];
    const struct htp_tensor * v    = octx->src[2];
    const struct htp_tensor * g    = octx->src[3];
    const struct htp_tensor * beta = octx->src[4];

    const uint32_t S_v        = bctx->S_v;
    const uint32_t chunk_size = kparams->chunk_size;
    const uint32_t n_tokens   = kparams->n_tokens;
    const uint32_t n_chunks   = kparams->n_chunks;

    dma_queue_push(dma_q, dma_make_data(head->s_state, head->state_in_dma),
                   S_v * sizeof(float), S_v * sizeof(float), S_v * sizeof(float), S_v);

    if (bctx->replay) {
        dma_queue_pop(dma_q);
        const int32_t  raw_n_rep = bctx->n_rep_data[head->iv3];
        const uint32_t n_steps   = raw_n_rep <= 0 ? 0 : hex_smin((uint32_t) raw_n_rep, bctx->n_pend);
        if (n_steps > 0) {
            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, 0);
            gdn_replay_f32(octx, dma_q, head->s_state,
                           head->k_f32[0], head->v_f32[0], head->g_f32[0], head->b_f32[0],
                           head->vtcm_m, chunk_size,
                           head->ik1, head->iv1, head->iv3, n_steps, bctx->n_pend,
                           kparams->kda != 0, S_v, S_v);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, 0);
        }
        if (bctx->keep) {
            dma_queue_push(dma_q, dma_make_data(head->state_out_dma, head->s_state),
                           S_v * sizeof(float), S_v * sizeof(float), S_v * sizeof(float), S_v);
            dma_queue_pop(dma_q);
        }
    }

    const uint32_t chunk0_tokens = hex_smin(chunk_size, n_tokens);
    if (bctx->defer_qv0) {
        // Push K(0)+g(0)+b(0) ahead of Q(0)+V(0) so phase1a starts before Q(0)/V(0) arrive.
        const dma_addr_t k_dma       = k->data + (head->ik3 * k->nb[3] + head->ik1 * k->nb[1]);
        const uint32_t   k_row_bytes = S_v * ((k->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));
        dma_queue_push(dma_q, dma_make_data(head->k_f32[0], k_dma), k_row_bytes, k->nb[2], k_row_bytes, chunk0_tokens);
        if (i == 0u) {
            gdn_dma_push_chunk_gb(dma_q, bctx->vtcm_g_raw[0], bctx->vtcm_b_raw[0],
                                  g, beta, bctx->iv3, bctx->head_in_seq, 0u, chunk0_tokens, bctx->n_batch);
        }
        const dma_addr_t q_dma       = q->data + (head->iq3 * q->nb[3] + head->iq1 * q->nb[1]);
        const dma_addr_t v_dma       = v->data + (head->iv3 * v->nb[3] + head->iv1 * v->nb[1]);
        const uint32_t   q_row_bytes = S_v * ((q->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));
        const uint32_t   v_row_bytes = S_v * ((v->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));
        dma_queue_push(dma_q, dma_make_data(head->q_f32[0], q_dma), q_row_bytes, q->nb[2], q_row_bytes, chunk0_tokens);
        dma_queue_push(dma_q, dma_make_data(head->v_f32[0], v_dma), v_row_bytes, v->nb[2], v_row_bytes, chunk0_tokens);
    } else {
        gdn_dma_push_chunk_inputs(dma_q, head->q_f32[0], head->k_f32[0], head->v_f32[0],
                                  q, k, v, head->iq3, head->iq1, head->ik3, head->ik1,
                                  head->iv3, head->iv1, 0u, chunk0_tokens, S_v);
        if (i == 0u) {
            gdn_dma_push_chunk_gb(dma_q, bctx->vtcm_g_raw[0], bctx->vtcm_b_raw[0],
                                  g, beta, bctx->iv3, bctx->head_in_seq, 0u, chunk0_tokens, bctx->n_batch);
        }
    }

    // Retire previous batch's O(last_c) + state_out writebacks now that next-batch reads are chained in HW.
    if (i < bctx->prev_n_batch) {
        for (uint32_t p = 0u; p < bctx->prev_tail_pops; ++p) {
            dma_queue_pop(dma_q);
        }
    }

    if (!bctx->replay) {
        dma_queue_pop(dma_q); // state_in
    }
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, 0);
    gdn_pack_s_col_tiles(head->s_col_tiles, head->s_state, S_v);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, 0);

    if (bctx->defer_qv0) {
        dma_queue_pop(dma_q); // K(0)
        if (i == 0u) {
            dma_queue_pop(dma_q); // g(0)
            dma_queue_pop(dma_q); // b(0)
        }
    } else {
        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);
        if (i == 0u) {
            dma_queue_pop(dma_q);
            dma_queue_pop(dma_q);
        }
    }

    if (n_chunks > 1u) {
        const uint32_t c1_tokens = hex_smin(chunk_size, n_tokens - chunk_size);
        gdn_dma_push_chunk_inputs(dma_q, head->q_f32[1], head->k_f32[1], head->v_f32[1],
                                  q, k, v, head->iq3, head->iq1, head->ik3, head->ik1,
                                  head->iv3, head->iv1, chunk_size, c1_tokens, S_v);
        if (i == 0u) {
            gdn_dma_push_chunk_gb(dma_q, bctx->vtcm_g_raw[1], bctx->vtcm_b_raw[1],
                                  g, beta, bctx->iv3, bctx->head_in_seq, chunk_size, c1_tokens, bctx->n_batch);
        }
    }
}

static inline __attribute__((unused)) HVX_Vector hvx_clamp_neg20_0(HVX_Vector v, HVX_Vector v_zero, HVX_Vector v_neg20) {
    HVX_VectorPred p_gt = Q6_Q_vcmp_gt_VsfVsf(v, v_zero);
    v = Q6_V_vmux_QVV(p_gt, v_zero, v);
    HVX_VectorPred p_lt = Q6_Q_vcmp_gt_VsfVsf(v_neg20, v);
    return Q6_V_vmux_QVV(p_lt, v_neg20, v);
}

static inline HVX_Vector hvx_prefix_scan_f32(HVX_Vector v, HVX_Vector carry_in) {
    const HVX_Vector zero = Q6_V_vzero();

    v = hvx_vec_add_f32_f32(v, Q6_V_vlalign_VVR(v, zero,  4));
    v = hvx_vec_add_f32_f32(v, Q6_V_vlalign_VVR(v, zero,  8));
    v = hvx_vec_add_f32_f32(v, Q6_V_vlalign_VVR(v, zero, 16));
    v = hvx_vec_add_f32_f32(v, Q6_V_vlalign_VVR(v, zero, 32));
    v = hvx_vec_add_f32_f32(v, Q6_V_vlalign_VVR(v, zero, 64));
    v = hvx_vec_add_f32_f32(v, carry_in);

    return v;
}

static inline HVX_Vector hvx_splat_last_f32(HVX_Vector v) {
    return hvx_vec_repl4(Q6_V_vror_VR(v, 124));
}

static void gdn_hvx_phase1a_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace * tr = th->trace;
    const uint16_t info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_PREP, info);

    struct htp_gdn_head_ptrs * head = &bctx->heads[i];
    const uint32_t curr_buf = bctx->curr_buf;
    const uint32_t S_v = bctx->S_v;
    const uint32_t n_batch = bctx->n_batch;
    const float *  vtcm_g_raw = bctx->vtcm_g_raw[curr_buf];
    const float *  vtcm_b_raw = bctx->vtcm_b_raw[curr_buf];

    if (n_batch == 1) {
        hvx_vmem(head->g_f32[curr_buf] + 0)  = hvx_vmem(vtcm_g_raw + 0);
        hvx_vmem(head->g_f32[curr_buf] + 32) = hvx_vmem(vtcm_g_raw + 32);
        hvx_vmem(head->b_f32[curr_buf] + 0)  = hvx_vmem(vtcm_b_raw + 0);
        hvx_vmem(head->b_f32[curr_buf] + 32) = hvx_vmem(vtcm_b_raw + 32);
    } else {
        const uint32_t vtcm_stride = (n_batch + 1) * sizeof(float);
        const HVX_Vector vv = hvx_vec_gather_offsets_w(vtcm_stride);
        const size_t rt_g = (size_t) ((const uint8_t *) vtcm_g_raw + i * sizeof(float));
        const size_t rt_b = (size_t) ((const uint8_t *) vtcm_b_raw + i * sizeof(float));
        const size_t mu   = 32 * vtcm_stride - 1;

        Q6_vgather_ARMVw((HVX_Vector *) (head->g_f32[curr_buf] + 0),  rt_g, mu, vv);
        Q6_vgather_ARMVw((HVX_Vector *) (head->g_f32[curr_buf] + 32), rt_g + 32 * vtcm_stride, mu, vv);
        Q6_vgather_ARMVw((HVX_Vector *) (head->b_f32[curr_buf] + 0),  rt_b, mu, vv);
        Q6_vgather_ARMVw((HVX_Vector *) (head->b_f32[curr_buf] + 32), rt_b + 32 * vtcm_stride, mu, vv);
        hvx_gather_sync(head->b_f32[curr_buf] + 32);
    }

    const uint32_t t_chunk = bctx->c * 64;
    const uint32_t valid_tokens = hex_smin(64, bctx->kparams->n_tokens - t_chunk);
    if (valid_tokens < 64) {
        const HVX_Vector vzero = Q6_V_vzero();
        if (valid_tokens <= 32) {
            const HVX_VectorPred mask = Q6_Q_vsetq2_R(valid_tokens * sizeof(float));
            hvx_vmem(head->g_f32[curr_buf] + 0)  = Q6_V_vand_QV(mask, hvx_vmem(head->g_f32[curr_buf] + 0));
            hvx_vmem(head->b_f32[curr_buf] + 0)  = Q6_V_vand_QV(mask, hvx_vmem(head->b_f32[curr_buf] + 0));
            hvx_vmem(head->g_f32[curr_buf] + 32) = vzero;
            hvx_vmem(head->b_f32[curr_buf] + 32) = vzero;
        } else {
            const HVX_VectorPred mask = Q6_Q_vsetq2_R((valid_tokens - 32) * sizeof(float));
            hvx_vmem(head->g_f32[curr_buf] + 32) = Q6_V_vand_QV(mask, hvx_vmem(head->g_f32[curr_buf] + 32));
            hvx_vmem(head->b_f32[curr_buf] + 32) = Q6_V_vand_QV(mask, hvx_vmem(head->b_f32[curr_buf] + 32));
        }
        const uint32_t q_words = (bctx->octx->src[0]->type == HTP_TYPE_F16) ? (S_v / 2) : S_v;
        const uint32_t k_words = (bctx->octx->src[1]->type == HTP_TYPE_F16) ? (S_v / 2) : S_v;
        const uint32_t v_words = (bctx->octx->src[2]->type == HTP_TYPE_F16) ? (S_v / 2) : S_v;
        for (uint32_t t = valid_tokens; t < 64; ++t) {
            for (uint32_t j = 0; j < q_words; j += 32) {
                hvx_vmem(head->q_f32[curr_buf] + t * q_words + j) = vzero;
            }
            for (uint32_t j = 0; j < k_words; j += 32) {
                hvx_vmem(head->k_f32[curr_buf] + t * k_words + j) = vzero;
            }
            for (uint32_t j = 0; j < v_words; j += 32) {
                hvx_vmem(head->v_f32[curr_buf] + t * v_words + j) = vzero;
            }
        }
    }

    const HVX_Vector v_g0 = hvx_vmem(head->g_f32[curr_buf] + 0);
    const HVX_Vector v_g1 = hvx_vmem(head->g_f32[curr_buf] + 32);

    HVX_Vector v_gamma0 = hvx_prefix_scan_f32(v_g0, Q6_V_vzero());
    HVX_Vector v_carry  = hvx_splat_last_f32(v_gamma0);
    HVX_Vector v_gamma1 = hvx_prefix_scan_f32(v_g1, v_carry);

    const HVX_Vector v_zero      = Q6_V_vzero();
    const HVX_Vector v_neg20     = hvx_vec_splat_f32(-20.0f);
    const HVX_Vector v_log2e_f32 = hvx_vec_splat_f32(1.4426950408889634f);

    // Keep gamma * log2(e) in FP32 in g_f32[curr_buf] to avoid FP16 cancellation in decay diffs.
    hvx_vmem(head->g_f32[curr_buf] + 0)  = hvx_vec_mul_f32_f32(v_gamma0, v_log2e_f32);
    hvx_vmem(head->g_f32[curr_buf] + 32) = hvx_vec_mul_f32_f32(v_gamma1, v_log2e_f32);

    HVX_Vector v_l0 = hvx_vec_exp_f32(hvx_clamp_neg20_0(v_gamma0, v_zero, v_neg20));
    HVX_Vector v_l1 = hvx_vec_exp_f32(hvx_clamp_neg20_0(v_gamma1, v_zero, v_neg20));

    hvx_vmem(head->lambda_init[curr_buf] + 0)  = v_l0;
    hvx_vmem(head->lambda_init[curr_buf] + 32) = v_l1;
    hvx_vmem(head->lambda_init_f16)            = hvx_vec_f32_to_f16(v_l0, v_l1);

    if (bctx->octx->src[1]->type == HTP_TYPE_F16) {
        const __fp16 * k_f16 = (const __fp16 *) head->k_f32[curr_buf];
        if ((S_v & 63u) == 0u && hex_is_aligned(k_f16, 128)) {
            gdn_phase1a_pack_k_f16(head->k_col_tiles_64x128[curr_buf], head->k_prime_row_tiles,
                                   head->k_col_tiles, k_f16, head->lambda_init_f16, S_v);
        } else {
            gdn_f16_to_hmx_row_tiles(head->k_col_tiles_64x128[curr_buf], head->k_prime_row_tiles,
                                     k_f16, head->lambda_init_f16, 64, S_v, true);
            hmx_interleave_rows_to_tiles(head->k_col_tiles, k_f16, 64, S_v, S_v, 0, 64);
        }
    } else {
        gdn_f32_to_hmx_row_tiles_and_f16(head->k_col_tiles_64x128[curr_buf], head->k_prime_row_tiles, head->k_f16,
                                         head->k_f32[curr_buf], head->lambda_init_f16, 64, S_v, true, true);
        hmx_interleave_rows_to_tiles(head->k_col_tiles, head->k_f16, 64, S_v, S_v, 0, 64);
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_PREP, info);
}

static inline HVX_Vector gdn_phase1a_compute_lambda_f16_ro(
    const float * vtcm_g_raw,
    uint32_t n_batch,
    uint32_t h
) {
    HVX_Vector v_g0, v_g1;
    if (n_batch == 1u) {
        v_g0 = hvx_vmem(vtcm_g_raw + 0);
        v_g1 = hvx_vmem(vtcm_g_raw + 32);
    } else {
        float g_tmp[64] __attribute__((aligned(128)));
        const uint32_t   vtcm_stride = (n_batch + 1u) * sizeof(float);
        const HVX_Vector vv          = hvx_vec_gather_offsets_w(vtcm_stride);
        const size_t     rt_g        = (size_t) ((const uint8_t *) vtcm_g_raw + h * sizeof(float));
        const size_t     mu          = 32u * vtcm_stride - 1u;
        Q6_vgather_ARMVw((HVX_Vector *) (g_tmp + 0),  rt_g, mu, vv);
        Q6_vgather_ARMVw((HVX_Vector *) (g_tmp + 32), rt_g + 32u * vtcm_stride, mu, vv);
        hvx_gather_sync(g_tmp + 32);
        v_g0 = hvx_vmem(g_tmp + 0);
        v_g1 = hvx_vmem(g_tmp + 32);
    }
    const HVX_Vector v_gamma0 = hvx_prefix_scan_f32(v_g0, Q6_V_vzero());
    const HVX_Vector v_gamma1 = hvx_prefix_scan_f32(v_g1, hvx_splat_last_f32(v_gamma0));
    const HVX_Vector v_zero   = Q6_V_vzero();
    const HVX_Vector v_neg20  = hvx_vec_splat_f32(-20.0f);
    const HVX_Vector v_l0     = hvx_vec_exp_f32(hvx_clamp_neg20_0(v_gamma0, v_zero, v_neg20));
    const HVX_Vector v_l1     = hvx_vec_exp_f32(hvx_clamp_neg20_0(v_gamma1, v_zero, v_neg20));
    return hvx_vec_f32_to_f16(v_l0, v_l1);
}

static void gdn_hvx_phase1a_coop_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace * tr = th->trace;
    const uint16_t info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_PREP, info);

    const uint32_t curr_buf   = bctx->curr_buf;
    const uint32_t S_v        = bctx->S_v;
    const uint32_t n_batch    = bctx->n_batch;
    const uint32_t n_c_iters  = S_v >> 6;
    const uint32_t tph        = 2u * n_c_iters;
    const uint32_t n_extra    = (uint32_t) n - n_batch;
    const uint32_t n_steal    = (n_extra >= n_batch) ? hex_smin(tph - 1u, n_extra / n_batch) : 1u;
    const uint32_t own_tiles  = tph - n_steal;
    const float *  vtcm_g_raw = bctx->vtcm_g_raw[curr_buf];
    const float *  vtcm_b_raw = bctx->vtcm_b_raw[curr_buf];

    uint32_t scale_w[32] __attribute__((aligned(128)));

    if (i < n_batch) {
        struct htp_gdn_head_ptrs * head = &bctx->heads[i];
        if (n_batch == 1u) {
            hvx_vmem(head->g_f32[curr_buf] + 0)  = hvx_vmem(vtcm_g_raw + 0);
            hvx_vmem(head->g_f32[curr_buf] + 32) = hvx_vmem(vtcm_g_raw + 32);
            hvx_vmem(head->b_f32[curr_buf] + 0)  = hvx_vmem(vtcm_b_raw + 0);
            hvx_vmem(head->b_f32[curr_buf] + 32) = hvx_vmem(vtcm_b_raw + 32);
        } else {
            const uint32_t   vtcm_stride = (n_batch + 1u) * sizeof(float);
            const HVX_Vector vv          = hvx_vec_gather_offsets_w(vtcm_stride);
            const size_t     rt_g        = (size_t) ((const uint8_t *) vtcm_g_raw + i * sizeof(float));
            const size_t     rt_b        = (size_t) ((const uint8_t *) vtcm_b_raw + i * sizeof(float));
            const size_t     mu          = 32u * vtcm_stride - 1u;

            Q6_vgather_ARMVw((HVX_Vector *) (head->g_f32[curr_buf] + 0),  rt_g, mu, vv);
            Q6_vgather_ARMVw((HVX_Vector *) (head->g_f32[curr_buf] + 32), rt_g + 32u * vtcm_stride, mu, vv);
            Q6_vgather_ARMVw((HVX_Vector *) (head->b_f32[curr_buf] + 0),  rt_b, mu, vv);
            Q6_vgather_ARMVw((HVX_Vector *) (head->b_f32[curr_buf] + 32), rt_b + 32u * vtcm_stride, mu, vv);
            hvx_gather_sync(head->b_f32[curr_buf] + 32);
        }

        const HVX_Vector v_g0     = hvx_vmem(head->g_f32[curr_buf] + 0);
        const HVX_Vector v_g1     = hvx_vmem(head->g_f32[curr_buf] + 32);
        const HVX_Vector v_gamma0 = hvx_prefix_scan_f32(v_g0, Q6_V_vzero());
        const HVX_Vector v_gamma1 = hvx_prefix_scan_f32(v_g1, hvx_splat_last_f32(v_gamma0));
        const HVX_Vector v_zero      = Q6_V_vzero();
        const HVX_Vector v_neg20     = hvx_vec_splat_f32(-20.0f);
        const HVX_Vector v_log2e_f32 = hvx_vec_splat_f32(1.4426950408889634f);

        hvx_vmem(head->g_f32[curr_buf] + 0)  = hvx_vec_mul_f32_f32(v_gamma0, v_log2e_f32);
        hvx_vmem(head->g_f32[curr_buf] + 32) = hvx_vec_mul_f32_f32(v_gamma1, v_log2e_f32);
        const HVX_Vector v_l0   = hvx_vec_exp_f32(hvx_clamp_neg20_0(v_gamma0, v_zero, v_neg20));
        const HVX_Vector v_l1   = hvx_vec_exp_f32(hvx_clamp_neg20_0(v_gamma1, v_zero, v_neg20));
        const HVX_Vector v_lf16 = hvx_vec_f32_to_f16(v_l0, v_l1);

        hvx_vmem(head->lambda_init[curr_buf] + 0)  = v_l0;
        hvx_vmem(head->lambda_init[curr_buf] + 32) = v_l1;
        hvx_vmem(head->lambda_init_f16)            = v_lf16;
        *(HVX_Vector *) scale_w                    = v_lf16;

        const __fp16 * k_f16 = (const __fp16 *) head->k_f32[curr_buf];
        for (uint32_t t = 0u; t < own_tiles; ++t) {
            gdn_phase1a_pack_k_f16_tile(head->k_col_tiles_64x128[curr_buf], head->k_prime_row_tiles,
                                        head->k_col_tiles, k_f16, scale_w, S_v, t / n_c_iters, t % n_c_iters);
        }
    } else {
        const uint32_t k_ext = (uint32_t) i - n_batch;
        const uint32_t total = n_batch * n_steal;
        const uint32_t base  = total / n_extra;
        const uint32_t rem   = total % n_extra;
        const uint32_t start = k_ext * base + hex_smin(k_ext, rem);
        const uint32_t end   = start + base + (k_ext < rem ? 1u : 0u);
        uint32_t cached_h = ~0u;

        for (uint32_t idx = start; idx < end; ++idx) {
            const uint32_t h = idx / n_steal;
            const uint32_t t = own_tiles + (idx % n_steal);
            struct htp_gdn_head_ptrs * head = &bctx->heads[h];
            if (cached_h != h) {
                *(HVX_Vector *) scale_w = gdn_phase1a_compute_lambda_f16_ro(vtcm_g_raw, n_batch, h);
                cached_h = h;
            }
            gdn_phase1a_pack_k_f16_tile(head->k_col_tiles_64x128[curr_buf], head->k_prime_row_tiles,
                                        head->k_col_tiles, (const __fp16 *) head->k_f32[curr_buf],
                                        scale_w, S_v, t / n_c_iters, t % n_c_iters);
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_PREP, info);
}

#if __HVX_ARCH__ >= 81
static inline HVX_Vector gdn_exp2_pos_f16(HVX_Vector d_pos) {
    // d_pos >= +0.0 (including -0.0): clamp at 15.0 (0x4B80); degree-2 minimax in fp16 bits (monotonic, 1.0 at 0, 0.0 at 15).
    const HVX_Vector z   = Q6_Vhf_vmin_VhfVhf(d_pos, Q6_Vh_vsplat_R(0x4B80));
    const HVX_Vector t   = Q6_Vh_equals_Vhf_rnd(Q6_Vh_vadd_VhVh(z, Q6_Vh_vsplat_R(0x2800)));
    const HVX_Vector rho = Q6_V_vand_VV(t, Q6_Vh_vsplat_R(0x03FF));
    const HVX_Vector r   = Q6_Vh_vmpyiacc_VhVhRb(Q6_Vh_vsplat_R(-11220), rho, 0x0b0b0b0b);
    return Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(Q6_Vh_vsplat_R(0x3C00), t), Q6_Vh_vmpy_VhVh_s1_rnd_sat(r, rho));
}
#else
static inline HVX_Vector gdn_exp2_pos_f16(HVX_Vector d_pos) {
    return hvx_vec_exp2_neg_f16(Q6_V_vxor_VV(d_pos, Q6_Vh_vsplat_R(0x8000)));
}
#endif

static inline HVX_Vector gdn_decay_row_exp2_f32(HVX_Vector v_gl2_0, HVX_Vector v_gl2_1,
                                                float gt, HVX_Vector v_zero_f32, HVX_Vector v_15_f32) {
    const HVX_Vector v_gt = hvx_vec_splat_f32(gt);
    const HVX_Vector d0   = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(v_zero_f32, hvx_vec_sub_f32_f32(v_gl2_0, v_gt)), v_15_f32);
    const HVX_Vector d1   = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(v_zero_f32, hvx_vec_sub_f32_f32(v_gl2_1, v_gt)), v_15_f32);
    return gdn_exp2_pos_f16(hvx_vec_f32_to_f16(d0, d1));
}

static inline HVX_Vector gdn_decay_pair_lo32_exp2_f32(HVX_Vector v_gl2_0, float gt0, float gt1,
                                                      HVX_Vector v_zero_f32, HVX_Vector v_15_f32) {
    const HVX_Vector d0 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(v_zero_f32, hvx_vec_sub_f32_f32(v_gl2_0, hvx_vec_splat_f32(gt0))), v_15_f32);
    const HVX_Vector d1 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(v_zero_f32, hvx_vec_sub_f32_f32(v_gl2_0, hvx_vec_splat_f32(gt1))), v_15_f32);
    return gdn_exp2_pos_f16(hvx_vec_f32_to_f16(d0, d1));
}

static __attribute__((noinline)) void gdn_phase1b_decay(struct htp_gdn_head_ptrs * head, uint32_t curr_buf) {
    const HVX_Vector v_gl2_0    = hvx_vmem(head->g_f32[curr_buf] + 0);
    const HVX_Vector v_gl2_1    = hvx_vmem(head->g_f32[curr_buf] + 32);
    const HVX_Vector v_zero_f32 = Q6_V_vzero();
    const HVX_Vector v_15_f32   = hvx_vec_splat_f32(15.0f);
    const HVX_Vector v_zero_f16 = Q6_V_vzero();
    const HVX_Vector v_one_f16  = hvx_vec_splat_f16(1.0f);
    float gl2_f[64] __attribute__((aligned(128)));
    *(HVX_Vector *) (gl2_f + 0)  = v_gl2_0;
    *(HVX_Vector *) (gl2_f + 32) = v_gl2_1;

    // Store decay_a and decay_m directly in HMX tile layout (0..15, 16..31, 32..47) plus flat row 63 of decay_a for phase4.
    // Diagonal lane j == t has diff == 0 -> gdn_exp2_pos_f16(0) == 1.0 exactly, so vand(mask_le, v_exp) sets diagonal without vmux.
    HVX_Vector * restrict da00 = (HVX_Vector *) (head->decay_a + 0 * 64);
    HVX_Vector * restrict da10 = (HVX_Vector *) (head->decay_a + 16 * 64);
    HVX_Vector * restrict da11 = (HVX_Vector *) (head->decay_a + 32 * 64);
    HVX_Vector * restrict dm00 = (HVX_Vector *) (head->decay_m + 0 * 64);
    HVX_Vector * restrict dm10 = (HVX_Vector *) (head->decay_m + 16 * 64);
    HVX_Vector * restrict dm11 = (HVX_Vector *) (head->decay_m + 32 * 64);

    const HVX_VectorPred q_lo64 = Q6_Q_vsetq2_R(64);

    // Pack rows 1 and 32 into one exp2 call (both only use j < 32), plus row 0 and row 33.
    {
        const HVX_Vector v_exp = gdn_decay_pair_lo32_exp2_f32(v_gl2_0, gl2_f[1], gl2_f[32], v_zero_f32, v_15_f32);
        const HVX_Vector v_m1  = Q6_V_vand_QV(Q6_Q_vsetq2_R(2), v_exp);
        const HVX_Vector v_a0  = Q6_V_vand_QV(Q6_Q_vsetq2_R(2), v_one_f16);
        const HVX_Vector v_a1  = Q6_V_vand_QV(Q6_Q_vsetq2_R(4), v_exp);
        dm00[0] = Q6_V_lo_W(Q6_W_vshuff_VVR(v_m1, v_zero_f16, -2));
        da00[0] = Q6_V_lo_W(Q6_W_vshuff_VVR(v_a1, v_a0, -2));

        const HVX_Vector v_m32 = Q6_V_vand_QV(q_lo64, Q6_V_vror_VR(v_exp, 64));
        const HVX_Vector v_a32 = Q6_V_vmux_QVV(Q6_Q_and_QQn(Q6_Q_vsetq2_R(66), q_lo64), v_one_f16, v_m32);

        const HVX_Vector     v_exp33 = gdn_decay_row_exp2_f32(v_gl2_0, v_gl2_1, gl2_f[33], v_zero_f32, v_15_f32);
        const HVX_Vector     v_m33   = Q6_V_vand_QV(Q6_Q_vsetq2_R(66), v_exp33);
        const HVX_Vector     v_a33   = Q6_V_vand_QV(Q6_Q_vsetq2_R(68), v_exp33);
        const HVX_VectorPair vp_m32  = Q6_W_vshuff_VVR(v_m33, v_m32, -2);
        dm10[0] = Q6_V_lo_W(vp_m32);
        dm11[0] = Q6_V_hi_W(vp_m32);
        const HVX_VectorPair vp32 = Q6_W_vshuff_VVR(v_a33, v_a32, -2);
        da10[0] = Q6_V_lo_W(vp32);
        da11[0] = Q6_V_hi_W(vp32);
    }

    // Rows t = 2..31 only use j < 32 for exp; pack two rows per vector to halve exp2 calls.
    for (uint32_t r = 1u; r < 16u; ++r) {
        const uint32_t t0 = 2u * r;
        const uint32_t t1 = t0 + 1u;

        const HVX_Vector v_exp = gdn_decay_pair_lo32_exp2_f32(v_gl2_0, gl2_f[t0], gl2_f[t1], v_zero_f32, v_15_f32);
        const HVX_Vector v_hi  = Q6_V_vror_VR(v_exp, 64);

        const HVX_Vector v_m0  = Q6_V_vand_QV(Q6_Q_vsetq2_R(2u * t0), v_exp);
        const HVX_Vector v_a0  = Q6_V_vand_QV(Q6_Q_vsetq2_R(2u * (t0 + 1u)), v_exp);
        const HVX_Vector v_m1  = Q6_V_vand_QV(Q6_Q_vsetq2_R(2u * t1), v_hi);
        const HVX_Vector v_a1  = Q6_V_vand_QV(Q6_Q_vsetq2_R(2u * (t1 + 1u)), v_hi);

        dm00[r] = Q6_V_lo_W(Q6_W_vshuff_VVR(v_m1, v_m0, -2));
        da00[r] = Q6_V_lo_W(Q6_W_vshuff_VVR(v_a1, v_a0, -2));
    }

    for (uint32_t r = 1u; r < 15u; ++r) {
        const uint32_t t0 = 32u + 2u * r;
        const uint32_t t1 = t0 + 1u;

        const HVX_Vector v_exp0 = gdn_decay_row_exp2_f32(v_gl2_0, v_gl2_1, gl2_f[t0], v_zero_f32, v_15_f32);
        const HVX_Vector v_exp1 = gdn_decay_row_exp2_f32(v_gl2_0, v_gl2_1, gl2_f[t1], v_zero_f32, v_15_f32);

        const HVX_Vector v_m0 = Q6_V_vand_QV(Q6_Q_vsetq2_R(2u * t0), v_exp0);
        const HVX_Vector v_m1 = Q6_V_vand_QV(Q6_Q_vsetq2_R(2u * t1), v_exp1);
        const HVX_Vector v_a0 = Q6_V_vand_QV(Q6_Q_vsetq2_R(2u * (t0 + 1u)), v_exp0);
        const HVX_Vector v_a1 = Q6_V_vand_QV(Q6_Q_vsetq2_R(2u * (t1 + 1u)), v_exp1);

        const HVX_VectorPair vp_m = Q6_W_vshuff_VVR(v_m1, v_m0, -2);
        dm10[r] = Q6_V_lo_W(vp_m);
        dm11[r] = Q6_V_hi_W(vp_m);

        const HVX_VectorPair vp_a = Q6_W_vshuff_VVR(v_a1, v_a0, -2);
        da10[r] = Q6_V_lo_W(vp_a);
        da11[r] = Q6_V_hi_W(vp_a);
    }

    // Peel r = 15 (t0 = 62, t1 = 63): row 63 has all 64 lanes active so v_a1 == v_exp1 directly.
    {
        const HVX_Vector v_exp0 = gdn_decay_row_exp2_f32(v_gl2_0, v_gl2_1, gl2_f[62], v_zero_f32, v_15_f32);
        const HVX_Vector v_exp1 = gdn_decay_row_exp2_f32(v_gl2_0, v_gl2_1, gl2_f[63], v_zero_f32, v_15_f32);
        const HVX_Vector v_m0   = Q6_V_vand_QV(Q6_Q_vsetq2_R(124u), v_exp0);
        const HVX_Vector v_m1   = Q6_V_vand_QV(Q6_Q_vsetq2_R(126u), v_exp1);
        const HVX_Vector v_a0   = Q6_V_vand_QV(Q6_Q_vsetq2_R(126u), v_exp0);
        const HVX_VectorPair vp_m = Q6_W_vshuff_VVR(v_m1, v_m0, -2);
        dm10[15] = Q6_V_lo_W(vp_m);
        dm11[15] = Q6_V_hi_W(vp_m);
        const HVX_VectorPair vp_a = Q6_W_vshuff_VVR(v_exp1, v_a0, -2);
        da10[15] = Q6_V_lo_W(vp_a);
        da11[15] = Q6_V_hi_W(vp_a);
        hvx_vmem(head->decay_a + 63 * 64) = v_exp1;
    }
}

static void gdn_hvx_phase1b_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace * tr = th->trace;
    const uint16_t info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_PREP, info);

    struct htp_gdn_head_ptrs * head = &bctx->heads[i];
    const uint32_t curr_buf = bctx->curr_buf;
    const uint32_t S_v = bctx->S_v;

    if (bctx->defer_qv0 && bctx->c == 0u) {
        dma_queue_pop(th->dma_q); // Q(0)
    }

    if (bctx->octx->src[0]->type == HTP_TYPE_F16) {
        gdn_f16_to_hmx_row_tiles(head->q_row_tiles, head->q_prime_row_tiles,
                                 (const __fp16 *) head->q_f32[curr_buf], head->lambda_init_f16, 64, S_v, false);
    } else {
        gdn_f32_to_hmx_row_tiles_and_f16(head->q_row_tiles, head->q_prime_row_tiles, NULL,
                                         head->q_f32[curr_buf], head->lambda_init_f16, 64, S_v, false, false);
    }

    gdn_phase1b_decay(head, curr_buf);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_PREP, info);
}

static void gdn_hvx_phase1b_coop_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace * tr = th->trace;
    const uint16_t info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_PREP, info);

    const uint32_t n_batch  = bctx->n_batch;
    const uint32_t curr_buf = bctx->curr_buf;
    const uint32_t S_v      = bctx->S_v;

    if (i < n_batch) {
        gdn_phase1b_decay(&bctx->heads[i], curr_buf);
    } else {
        const uint32_t n_extra = (uint32_t) n - n_batch;
        for (uint32_t h = (uint32_t) i - n_batch; h < n_batch; h += n_extra) {
            struct htp_gdn_head_ptrs * head = &bctx->heads[h];
            gdn_f16_to_hmx_row_tiles(head->q_row_tiles, head->q_prime_row_tiles,
                                     (const __fp16 *) head->q_f32[curr_buf], head->lambda_init_f16, 64, S_v, false);
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_PREP, info);
}

static void gdn_hvx_phase2_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace * tr = th->trace;
    const uint16_t info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_SOLVE, info);

    struct htp_gdn_head_ptrs * head = &bctx->heads[i];
    const uint32_t curr_buf = bctx->curr_buf;

    gdn_build_inv_l_blocks(
        head->inv_row_tiles,
        head->kk_tiles,
        head->decay_m,
        head->b_f32[curr_buf],
        (__fp16 *) head->vtcm_m,
        (__fp16 *) head->vtcm_m + HMX_FP16_TILE_N_ELMS,
        head->rows_inv,
        bctx->n_batch > 4u
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_SOLVE, info);
}

static inline __attribute__((always_inline)) void gdn_phase3_v_tile_f16(
    struct htp_gdn_head_ptrs * head,
    uint32_t curr_buf,
    uint32_t S_v,
    uint32_t r0,
    uint32_t d,
    uint32_t r1_rot,
    const uint32_t * restrict beta_w
) {
    const uint32_t n_col_tiles        = S_v >> 5;
    const uint32_t c0                 = 2u * d;
    const uint32_t * restrict bw      = beta_w + (r0 << 4);
    const __fp16 * restrict vbase     = (const __fp16 *) head->v_f32[curr_buf] + (size_t) (r0 << 5) * S_v + d * 64u;
    const size_t stride2              = (size_t) S_v * 2u;
    const HVX_Vector * restrict t_vi0 = (const HVX_Vector *) (head->v_inter_tiles + (r0 * n_col_tiles + c0 + 0u) * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * restrict t_vi1 = (const HVX_Vector *) (head->v_inter_tiles + (r0 * n_col_tiles + c0 + 1u) * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict t_vp0       = (HVX_Vector *) (head->v_prime_col_tiles + ((c0 + 0u) * 2u + r0) * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict t_vp1       = (HVX_Vector *) (head->v_prime_col_tiles + ((c0 + 1u) * 2u + r0) * HMX_FP16_TILE_N_ELMS);

    for (uint32_t step = 0; step < 16u; ++step) {
        const uint32_t          r1      = (step + r1_rot) & 15u;
        const HVX_Vector        v_bpair = Q6_V_vsplat_R(bw[r1]);
        const __fp16 * restrict vp      = vbase + (size_t) r1 * stride2;

        const HVX_VectorPair vp_vv = Q6_W_vshuff_VVR(
            hvx_vmem(vp + S_v),
            hvx_vmem(vp), -2);
#if __HVX_ARCH__ >= 85
        t_vp0[r1] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vsub_VhfVhf(Q6_V_lo_W(vp_vv), t_vi0[r1]), v_bpair);
        t_vp1[r1] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vsub_VhfVhf(Q6_V_hi_W(vp_vv), t_vi1[r1]), v_bpair);
#else
        t_vp0[r1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vsub_VhfVhf(Q6_V_lo_W(vp_vv), t_vi0[r1]), v_bpair));
        t_vp1[r1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vsub_VhfVhf(Q6_V_hi_W(vp_vv), t_vi1[r1]), v_bpair));
#endif
    }
}

static inline __attribute__((always_inline)) void gdn_phase3_a_tiles(struct htp_gdn_head_ptrs * head) {
    const HVX_Vector * restrict t00  = (const HVX_Vector *) (head->qk_tiles + 0 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * restrict t10  = (const HVX_Vector *) (head->qk_tiles + 2 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * restrict t11  = (const HVX_Vector *) (head->qk_tiles + 3 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * restrict da00 = (const HVX_Vector *) (head->decay_a + 0 * 64);
    const HVX_Vector * restrict da10 = (const HVX_Vector *) (head->decay_a + 16 * 64);
    const HVX_Vector * restrict da11 = (const HVX_Vector *) (head->decay_a + 32 * 64);
    HVX_Vector * restrict a00        = (HVX_Vector *) (head->a_row_tiles + 0 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict a10        = (HVX_Vector *) (head->a_row_tiles + 2 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict a11        = (HVX_Vector *) (head->a_row_tiles + 3 * HMX_FP16_TILE_N_ELMS);

    for (uint32_t r = 0; r < 16; ++r) {
        a00[r] = hvx_vec_mul_f16_f16(t00[r], da00[r]);
        a10[r] = hvx_vec_mul_f16_f16(t10[r], da10[r]);
        a11[r] = hvx_vec_mul_f16_f16(t11[r], da11[r]);
    }
}

static void gdn_hvx_phase3_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context *       bctx    = (struct htp_gdn_batch_context *) data;
    struct htp_ops_context *             octx    = bctx->octx;
    const struct htp_gdn_kernel_params * kparams = bctx->kparams;
    struct htp_thread_trace *            tr      = th->trace;
    const uint32_t                       c       = bctx->c;
    const uint16_t                       info    = (uint16_t) c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_V_PREP, info);

    struct htp_gdn_head_ptrs * head = &bctx->heads[i];
    const uint32_t   curr_buf    = bctx->curr_buf;
    const uint32_t   S_v         = bctx->S_v;
    const uint32_t   n_col_tiles = S_v >> 5;
    const HVX_Vector v_b_lo      = hvx_vmem(head->b_f32[curr_buf] + 0);
    const HVX_Vector v_b_hi      = hvx_vmem(head->b_f32[curr_buf] + 32);
    const HVX_Vector one_hf      = Q6_Vh_vsplat_R(0x3c00);

    if (bctx->defer_qv0 && c == 0u) {
        dma_queue_pop(th->dma_q); // V(0)
    }

    const uint32_t r1_rot = ((i >> 1) * 4u) & 15u;
    if (octx->src[2]->type == HTP_TYPE_F16) {
        uint32_t beta_w[32] __attribute__((aligned(128)));
        *(HVX_Vector *) beta_w = hvx_vec_f32_to_f16(v_b_lo, v_b_hi);
        for (uint32_t r0 = 0; r0 < 2u; ++r0) {
            for (uint32_t d = 0; d < (S_v >> 6); ++d) {
                gdn_phase3_v_tile_f16(head, curr_buf, S_v, r0, d, r1_rot, beta_w);
            }
        }
    } else {
        const float * v_f32 = head->v_f32[curr_buf];
        for (uint32_t r = 0; r < 64; r += 2) {
            const uint32_t   r0     = r >> 5;
            const uint32_t   r1     = (r & 31u) >> 1;
            const HVX_Vector v_b    = r0 ? v_b_hi : v_b_lo;
            const HVX_Vector vb0_qf = hvx_vec_f32_to_qf32(Q6_V_vsplat_R(Q6_R_vextract_VR(v_b, ((r + 0u) & 31u) * 4u)));
            const HVX_Vector vb1_qf = hvx_vec_f32_to_qf32(Q6_V_vsplat_R(Q6_R_vextract_VR(v_b, ((r + 1u) & 31u) * 4u)));

            for (uint32_t d = 0; d < (S_v >> 6); ++d) {
                const uint32_t c0 = 2 * d;
                const HVX_Vector * t_vi0 = (const HVX_Vector *) (head->v_inter_tiles + (r0 * n_col_tiles + c0 + 0) * HMX_FP16_TILE_N_ELMS);
                const HVX_Vector * t_vi1 = (const HVX_Vector *) (head->v_inter_tiles + (r0 * n_col_tiles + c0 + 1) * HMX_FP16_TILE_N_ELMS);

                const HVX_VectorPair p_vi_c0 = Q6_Wqf32_vmpy_VhfVhf(t_vi0[r1], one_hf);
                const HVX_VectorPair p_vi_c1 = Q6_Wqf32_vmpy_VhfVhf(t_vi1[r1], one_hf);

                const HVX_Vector vv0_lo = hvx_vec_f32_to_qf32(hvx_vmem(v_f32 + (r + 0) * S_v + d * 64 + 0));
                const HVX_Vector vv0_hi = hvx_vec_f32_to_qf32(hvx_vmem(v_f32 + (r + 0) * S_v + d * 64 + 32));
                const HVX_Vector vv1_lo = hvx_vec_f32_to_qf32(hvx_vmem(v_f32 + (r + 1) * S_v + d * 64 + 0));
                const HVX_Vector vv1_hi = hvx_vec_f32_to_qf32(hvx_vmem(v_f32 + (r + 1) * S_v + d * 64 + 32));

                const HVX_Vector q0_lo = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(vv0_lo, Q6_V_lo_W(p_vi_c0)), vb0_qf);
                const HVX_Vector q0_hi = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(vv0_hi, Q6_V_lo_W(p_vi_c1)), vb0_qf);
                const HVX_Vector q1_lo = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(vv1_lo, Q6_V_hi_W(p_vi_c0)), vb1_qf);
                const HVX_Vector q1_hi = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(vv1_hi, Q6_V_hi_W(p_vi_c1)), vb1_qf);

                HVX_Vector * t_vp0 = (HVX_Vector *) (head->v_prime_col_tiles + ((c0 + 0) * 2 + r0) * HMX_FP16_TILE_N_ELMS);
                HVX_Vector * t_vp1 = (HVX_Vector *) (head->v_prime_col_tiles + ((c0 + 1) * 2 + r0) * HMX_FP16_TILE_N_ELMS);
                t_vp0[r1] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1_lo, q0_lo));
                t_vp1[r1] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1_hi, q0_hi));
            }
        }
    }

    gdn_phase3_a_tiles(head);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_V_PREP, info);

    dma_queue * dma_q = th->dma_q;
    const uint32_t n_chunks = kparams->n_chunks;
    if (c + 1u < n_chunks) {
        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);
        if (i == 0u) {
            dma_queue_pop(dma_q);
            dma_queue_pop(dma_q);
        }
    }
}

static void gdn_hvx_phase3_coop_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    struct htp_gdn_batch_context *       bctx    = (struct htp_gdn_batch_context *) data;
    const struct htp_gdn_kernel_params * kparams = bctx->kparams;
    struct htp_thread_trace *            tr      = th->trace;
    const uint32_t                       c       = bctx->c;
    const uint16_t                       info    = (uint16_t) c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_V_PREP, info);

    const uint32_t curr_buf = bctx->curr_buf;
    const uint32_t S_v      = bctx->S_v;
    const uint32_t n_batch  = bctx->n_batch;
    const uint32_t r1_rot   = ((i >> 1) * 4u) & 15u;

    const uint32_t n_d   = S_v >> 6;
    const uint32_t tph   = 2u * n_d;
    const uint32_t total = n_batch * tph;
    const uint32_t base  = total / n;
    const uint32_t rem   = total % n;
    const uint32_t start = i * base + hex_smin((uint32_t) i, rem);
    const uint32_t end   = start + base + (i < rem ? 1u : 0u);
    uint32_t h  = start / tph;
    uint32_t lt = start % tph;
    uint32_t r0 = lt / n_d;
    uint32_t d  = lt % n_d;
    uint32_t cached_h = ~0u;
    uint32_t beta_w[32] __attribute__((aligned(128)));

    for (uint32_t idx = start; idx < end; ++idx) {
        struct htp_gdn_head_ptrs * head = &bctx->heads[h];
        if (cached_h != h) {
            *(HVX_Vector *) beta_w = hvx_vec_f32_to_f16(
                hvx_vmem(head->b_f32[curr_buf] + 0), hvx_vmem(head->b_f32[curr_buf] + 32));
            cached_h = h;
        }
        gdn_phase3_v_tile_f16(head, curr_buf, S_v, r0, d, r1_rot, beta_w);
        if (++d == n_d) {
            d = 0;
            if (++r0 == 2u) {
                r0 = 0;
                ++h;
            }
        }
    }

    // Helper threads (n_batch..n-1) have fewer v_prime tiles, so give them a_row_tiles.
    if (i >= n_batch) {
        const uint32_t n_extra = n - n_batch;
        for (uint32_t h = i - n_batch; h < n_batch; h += n_extra) {
            gdn_phase3_a_tiles(&bctx->heads[h]);
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_V_PREP, info);

    if (i < n_batch && c + 1u < kparams->n_chunks) {
        dma_queue * dma_q = th->dma_q;
        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);
        if (i == 0u) {
            dma_queue_pop(dma_q);
            dma_queue_pop(dma_q);
        }
    }
}

// Scale + 5-stage transpose one (col_half, c0) tile-pair; write dst1 stages 1-3 directly into dst1 (no shared vtcm_m).
static inline __attribute__((always_inline)) void gdn_phase4_tile_pair(
    HVX_Vector * restrict dst0,
    HVX_Vector * restrict dst1,
    const HVX_Vector * restrict src0,
    const HVX_Vector * restrict src1,
    const uint32_t * restrict dw,
    HVX_Vector vzero
) {
    HVX_Vector t0[16];
    #pragma clang loop unroll(full)
    for (uint32_t gi = 0; gi < 4u; ++gi) {
        const uint32_t g = gi * 8u;
        HVX_Vector s[8];
        #pragma clang loop unroll(full)
        for (uint32_t k = 0; k < 4u; ++k) {
            const uint32_t       r      = (g >> 1) + k;
            const HVX_Vector     vp_sc  = Q6_V_vsplat_R(dw[r]);
            const HVX_VectorPred q_zero = Q6_Q_vcmp_eq_VhVh(vp_sc, vzero);
            const HVX_Vector     m0     = Q6_V_vmux_QVV(q_zero, vzero, hvx_vec_mul_f16_f16(src0[r], vp_sc));
            const HVX_Vector     m1     = Q6_V_vmux_QVV(q_zero, vzero, hvx_vec_mul_f16_f16(src1[r], vp_sc));
            const HVX_VectorPair vp     = Q6_W_vdeal_VVR(m1, m0, -2);
            s[2 * k + 0] = Q6_V_lo_W(vp);
            s[2 * k + 1] = Q6_V_hi_W(vp);
        }

        const HVX_VectorPair a0 = Q6_W_vshuff_VVR(s[1], s[0], -4);
        const HVX_VectorPair a1 = Q6_W_vshuff_VVR(s[3], s[2], -4);
        const HVX_VectorPair a2 = Q6_W_vshuff_VVR(s[5], s[4], -4);
        const HVX_VectorPair a3 = Q6_W_vshuff_VVR(s[7], s[6], -4);

        const HVX_VectorPair b0 = Q6_W_vshuff_VVR(Q6_V_lo_W(a1), Q6_V_lo_W(a0), -8);
        const HVX_VectorPair b1 = Q6_W_vshuff_VVR(Q6_V_hi_W(a1), Q6_V_hi_W(a0), -8);
        const HVX_VectorPair b2 = Q6_W_vshuff_VVR(Q6_V_lo_W(a3), Q6_V_lo_W(a2), -8);
        const HVX_VectorPair b3 = Q6_W_vshuff_VVR(Q6_V_hi_W(a3), Q6_V_hi_W(a2), -8);

        const HVX_VectorPair c0p = Q6_W_vshuff_VVR(Q6_V_lo_W(b2), Q6_V_lo_W(b0), -16);
        const HVX_VectorPair c1p = Q6_W_vshuff_VVR(Q6_V_hi_W(b2), Q6_V_hi_W(b0), -16);
        const HVX_VectorPair c2p = Q6_W_vshuff_VVR(Q6_V_lo_W(b3), Q6_V_lo_W(b1), -16);
        const HVX_VectorPair c3p = Q6_W_vshuff_VVR(Q6_V_hi_W(b3), Q6_V_hi_W(b1), -16);

        t0[gi * 4 + 0] = Q6_V_lo_W(c0p); t0[gi * 4 + 1] = Q6_V_hi_W(c0p);
        t0[gi * 4 + 2] = Q6_V_lo_W(c1p); t0[gi * 4 + 3] = Q6_V_hi_W(c1p);
        dst1[gi + 0]   = Q6_V_lo_W(c2p); dst1[gi + 4]   = Q6_V_hi_W(c2p);
        dst1[gi + 8]   = Q6_V_lo_W(c3p); dst1[gi + 12]  = Q6_V_hi_W(c3p);
    }

    #pragma clang loop unroll(full)
    for (uint32_t k = 0; k < 4u; ++k) {
        const HVX_VectorPair d0 = Q6_W_vshuff_VVR(t0[k + 4],  t0[k + 0], -32);
        const HVX_VectorPair d1 = Q6_W_vshuff_VVR(t0[k + 12], t0[k + 8], -32);
        const HVX_VectorPair e0 = Q6_W_vshuff_VVR(Q6_V_lo_W(d1), Q6_V_lo_W(d0), -64);
        const HVX_VectorPair e1 = Q6_W_vshuff_VVR(Q6_V_hi_W(d1), Q6_V_hi_W(d0), -64);
        dst0[4 * k + 0] = Q6_V_lo_W(e0);
        dst0[4 * k + 1] = Q6_V_hi_W(e0);
        dst0[4 * k + 2] = Q6_V_lo_W(e1);
        dst0[4 * k + 3] = Q6_V_hi_W(e1);
    }
    #pragma clang loop unroll(full)
    for (uint32_t k = 0; k < 4u; ++k) {
        const HVX_VectorPair d0 = Q6_W_vshuff_VVR(dst1[4 * k + 1], dst1[4 * k + 0], -32);
        const HVX_VectorPair d1 = Q6_W_vshuff_VVR(dst1[4 * k + 3], dst1[4 * k + 2], -32);
        const HVX_VectorPair e0 = Q6_W_vshuff_VVR(Q6_V_lo_W(d1), Q6_V_lo_W(d0), -64);
        const HVX_VectorPair e1 = Q6_W_vshuff_VVR(Q6_V_hi_W(d1), Q6_V_hi_W(d0), -64);
        dst1[4 * k + 0] = Q6_V_lo_W(e0);
        dst1[4 * k + 1] = Q6_V_hi_W(e0);
        dst1[4 * k + 2] = Q6_V_lo_W(e1);
        dst1[4 * k + 3] = Q6_V_hi_W(e1);
    }
}

static inline void gdn_phase4_tail_dma(const htp_thread_t * th, struct htp_gdn_batch_context * bctx, uint32_t i) {
    struct htp_gdn_head_ptrs *           head     = &bctx->heads[i];
    const struct htp_gdn_kernel_params * kparams  = bctx->kparams;
    const struct htp_ops_context *       octx     = bctx->octx;
    dma_queue *                          dma_q    = th->dma_q;
    const uint32_t                       c        = bctx->c;
    const uint32_t                       curr_buf = bctx->curr_buf;
    const uint32_t                       S_v      = bctx->S_v;
    const uint32_t                       n_chunks = kparams->n_chunks;
    if (c > 0u) {
        dma_queue_pop(dma_q);
    }
    if (c + 2u < n_chunks) {
        const uint32_t chunk_size = kparams->chunk_size;
        const uint32_t t_c2       = (c + 2u) * chunk_size;
        const uint32_t c2_tokens  = hex_smin(chunk_size, kparams->n_tokens - t_c2);
        gdn_dma_push_chunk_inputs(dma_q, head->q_f32[curr_buf], head->k_f32[curr_buf], head->v_f32[curr_buf],
                                  octx->src[0], octx->src[1], octx->src[2],
                                  head->iq3, head->iq1, head->ik3, head->ik1,
                                  head->iv3, head->iv1, t_c2, c2_tokens, S_v);
        if (i == 0u) {
            gdn_dma_push_chunk_gb(dma_q, bctx->vtcm_g_raw[curr_buf], bctx->vtcm_b_raw[curr_buf],
                                  octx->src[3], octx->src[4], bctx->iv3, bctx->head_in_seq,
                                  t_c2, c2_tokens, bctx->n_batch);
        }
    }
}

static void gdn_hvx_phase4_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace * tr = th->trace;
    const uint16_t info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_D_PREP, info);

    struct htp_gdn_head_ptrs * head = &bctx->heads[i];
    const uint32_t S_v = bctx->S_v;
    const HVX_Vector vzero = Q6_V_vzero();
    uint32_t decay_w[32] __attribute__((aligned(128)));
    *(HVX_Vector *) decay_w = hvx_vmem(head->decay_a + 63 * 64);

    for (uint32_t col_half = 0; col_half < (S_v >> 6); ++col_half) {
        const uint32_t r0_base = col_half * 2;
        for (uint32_t c0 = 0; c0 < 2; ++c0) {
            const HVX_Vector * src0 = (const HVX_Vector *) (head->delta_tiles + ((2 * col_half + 0) * 2 + c0) * HMX_FP16_TILE_N_ELMS);
            const HVX_Vector * src1 = (const HVX_Vector *) (head->delta_tiles + ((2 * col_half + 1) * 2 + c0) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * dst0 = (HVX_Vector *) (head->d_row_tiles + ((r0_base + 0) * 2 + c0) * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * dst1 = (HVX_Vector *) (head->d_row_tiles + ((r0_base + 1) * 2 + c0) * HMX_FP16_TILE_N_ELMS);
            gdn_phase4_tile_pair(dst0, dst1, src0, src1, decay_w + c0 * 16u, vzero);
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_D_PREP, info);
    gdn_phase4_tail_dma(th, bctx, i);
}

static void gdn_hvx_phase4_coop_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace * tr = th->trace;
    const uint16_t info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_D_PREP, info);

    const uint32_t S_v     = bctx->S_v;
    const uint32_t n_batch = bctx->n_batch;
    const uint32_t tph     = (S_v >> 6) * 2u;
    const uint32_t total   = n_batch * tph;
    const uint32_t base    = total / n;
    const uint32_t rem     = total % n;
    const uint32_t start   = i * base + hex_smin((uint32_t) i, rem);
    const uint32_t end     = start + base + (i < rem ? 1u : 0u);
    uint32_t       h        = start / tph;
    uint32_t       lt       = start % tph;
    const HVX_Vector vzero = Q6_V_vzero();
    uint32_t       cached_h = ~0u;
    uint32_t       decay_w[32] __attribute__((aligned(128)));

    for (uint32_t idx = start; idx < end; ++idx) {
        const uint32_t col_half = lt >> 1;
        const uint32_t c0       = lt & 1u;
        const uint32_t r0_base  = col_half * 2u;
        struct htp_gdn_head_ptrs * head = &bctx->heads[h];
        if (cached_h != h) {
            *(HVX_Vector *) decay_w = hvx_vmem(head->decay_a + 63 * 64);
            cached_h = h;
        }
        const HVX_Vector * src0 = (const HVX_Vector *) (head->delta_tiles + ((2 * col_half + 0) * 2 + c0) * HMX_FP16_TILE_N_ELMS);
        const HVX_Vector * src1 = (const HVX_Vector *) (head->delta_tiles + ((2 * col_half + 1) * 2 + c0) * HMX_FP16_TILE_N_ELMS);
        HVX_Vector * dst0 = (HVX_Vector *) (head->d_row_tiles + ((r0_base + 0) * 2 + c0) * HMX_FP16_TILE_N_ELMS);
        HVX_Vector * dst1 = (HVX_Vector *) (head->d_row_tiles + ((r0_base + 1) * 2 + c0) * HMX_FP16_TILE_N_ELMS);
        gdn_phase4_tile_pair(dst0, dst1, src0, src1, decay_w + c0 * 16u, vzero);
        if (++lt == tph) {
            lt = 0;
            ++h;
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_D_PREP, info);
    if (i < n_batch) {
        gdn_phase4_tail_dma(th, bctx, i);
    }
}

static inline __attribute__((always_inline)) void gdn_phase5_out_tile_f16(
    struct htp_gdn_head_ptrs * head,
    uint32_t curr_buf,
    uint32_t S_v,
    uint32_t r0,
    uint32_t d,
    uint32_t r_rot,
    HVX_Vector vscale_hf,
    HVX_Vector hf_min,
    HVX_Vector hf_max
) {
    const uint32_t n_col_tiles = S_v >> 5;
    __fp16 * restrict o_f16    = (__fp16 *) head->o_f32[curr_buf];
    const HVX_Vector * restrict ti0 = (const HVX_Vector *) (head->o_inter_tiles + (r0 * n_col_tiles + 2 * d + 0) * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * restrict ti1 = (const HVX_Vector *) (head->o_inter_tiles + (r0 * n_col_tiles + 2 * d + 1) * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * restrict ta0 = (const HVX_Vector *) (head->o_intra_tiles + (r0 * n_col_tiles + 2 * d + 0) * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * restrict ta1 = (const HVX_Vector *) (head->o_intra_tiles + (r0 * n_col_tiles + 2 * d + 1) * HMX_FP16_TILE_N_ELMS);

    for (uint32_t ri = 0; ri < 16u; ++ri) {
        const uint32_t r = (ri + r_rot) & 15u;
        HVX_Vector y0 = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_Vqf16Vhf(Q6_Vqf16_vadd_VhfVhf(ti0[r], ta0[r]), vscale_hf));
        HVX_Vector y1 = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_Vqf16Vhf(Q6_Vqf16_vadd_VhfVhf(ti1[r], ta1[r]), vscale_hf));
        y0 = Q6_Vhf_vmax_VhfVhf(hf_min, Q6_Vhf_vmin_VhfVhf(hf_max, y0));
        y1 = Q6_Vhf_vmax_VhfVhf(hf_min, Q6_Vhf_vmin_VhfVhf(hf_max, y1));

        const HVX_VectorPair vp_o = Q6_W_vdeal_VVR(y1, y0, -2);
        __fp16 * out0 = o_f16 + (r0 * 32u + 2u * r + 0u) * S_v + d * 64u;
        __fp16 * out1 = o_f16 + (r0 * 32u + 2u * r + 1u) * S_v + d * 64u;
        hvx_vmem(out0) = Q6_V_lo_W(vp_o);
        hvx_vmem(out1) = Q6_V_hi_W(vp_o);
    }
}

static __attribute__((noinline)) void gdn_phase5_out_tile_f16_coop(
    struct htp_gdn_head_ptrs * head,
    uint32_t curr_buf,
    uint32_t S_v,
    uint32_t r0,
    uint32_t d,
    uint32_t r_rot,
    float scale
) {
    gdn_phase5_out_tile_f16(head, curr_buf, S_v, r0, d, r_rot,
                            hex_vec_splat_f16_from_f32(scale), Q6_Vh_vsplat_R(0xfbff), Q6_Vh_vsplat_R(0x7bff));
}

static inline void gdn_push_o_chunk_dma(const htp_thread_t * th, const struct htp_gdn_batch_context * bctx, uint32_t i) {
    const struct htp_gdn_kernel_params * kparams = bctx->kparams;
    const struct htp_tensor *            dst     = bctx->octx->dst;
    const struct htp_gdn_head_ptrs *     head    = &bctx->heads[i];
    const uint32_t   S_v            = bctx->S_v;
    const uint32_t   chunk_size     = kparams->chunk_size;
    const uint32_t   t_chunk        = bctx->c * chunk_size;
    const uint32_t   valid_tokens   = hex_smin(chunk_size, kparams->n_tokens - t_chunk);
    const uint32_t   row_out_bytes  = S_v * ((dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float));
    const dma_addr_t attn_chunk_dma = dst->data +
        ((size_t) head->iv3 * kparams->n_tokens * kparams->H + (size_t) t_chunk * kparams->H + head->iv1) * row_out_bytes;
    dma_queue_push(th->dma_q, dma_make_data(attn_chunk_dma, head->o_f32[bctx->curr_buf]),
                   dst->nb[1], row_out_bytes, row_out_bytes, valid_tokens);
}

static void gdn_hvx_phase5_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    const struct htp_tensor *      dst  = bctx->octx->dst;
    struct htp_thread_trace *      tr   = th->trace;
    const uint16_t                 info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_OUT, info);

    struct htp_gdn_head_ptrs * head = &bctx->heads[i];
    const uint32_t curr_buf    = bctx->curr_buf;
    const uint32_t S_v         = bctx->S_v;
    const uint32_t n_col_tiles = S_v >> 5;
    const uint32_t r_rot       = ((i >> 1) * 4u) & 15u;

    if (dst->type == HTP_TYPE_F16) {
        const HVX_Vector vscale_hf = hex_vec_splat_f16_from_f32(bctx->scale);
        const HVX_Vector hf_min    = Q6_Vh_vsplat_R(0xfbff);
        const HVX_Vector hf_max    = Q6_Vh_vsplat_R(0x7bff);
        for (uint32_t r0 = 0; r0 < 2u; ++r0) {
            for (uint32_t d = 0; d < (S_v >> 6); ++d) {
                gdn_phase5_out_tile_f16(head, curr_buf, S_v, r0, d, r_rot, vscale_hf, hf_min, hf_max);
            }
        }
    } else {
        const HVX_Vector vscale_qf = hvx_vec_f32_to_qf32(hvx_vec_splat_f32(bctx->scale));
        const HVX_Vector one_hf    = Q6_Vh_vsplat_R(0x3c00);
        float * o_f32 = head->o_f32[curr_buf];

        for (uint32_t r0 = 0; r0 < 2; ++r0) {
            for (uint32_t d = 0; d < (S_v >> 6); ++d) {
                const HVX_Vector * ti0 = (const HVX_Vector *) (head->o_inter_tiles + (r0 * n_col_tiles + 2 * d + 0) * HMX_FP16_TILE_N_ELMS);
                const HVX_Vector * ti1 = (const HVX_Vector *) (head->o_inter_tiles + (r0 * n_col_tiles + 2 * d + 1) * HMX_FP16_TILE_N_ELMS);
                const HVX_Vector * ta0 = (const HVX_Vector *) (head->o_intra_tiles + (r0 * n_col_tiles + 2 * d + 0) * HMX_FP16_TILE_N_ELMS);
                const HVX_Vector * ta1 = (const HVX_Vector *) (head->o_intra_tiles + (r0 * n_col_tiles + 2 * d + 1) * HMX_FP16_TILE_N_ELMS);

                for (uint32_t r = 0; r < 16; ++r) {
                    const HVX_VectorPair pi_c0 = Q6_Wqf32_vmpy_VhfVhf(ti0[r], one_hf);
                    const HVX_VectorPair pa_c0 = Q6_Wqf32_vmpy_VhfVhf(ta0[r], one_hf);
                    const HVX_VectorPair pi_c1 = Q6_Wqf32_vmpy_VhfVhf(ti1[r], one_hf);
                    const HVX_VectorPair pa_c1 = Q6_Wqf32_vmpy_VhfVhf(ta1[r], one_hf);

                    float * out0 = o_f32 + (r0 * 32 + 2 * r + 0) * S_v + d * 64;
                    float * out1 = o_f32 + (r0 * 32 + 2 * r + 1) * S_v + d * 64;

                    hvx_vmem(out0 + 0)  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(pi_c0), Q6_V_lo_W(pa_c0)), vscale_qf));
                    hvx_vmem(out0 + 32) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(pi_c1), Q6_V_lo_W(pa_c1)), vscale_qf));
                    hvx_vmem(out1 + 0)  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(pi_c0), Q6_V_hi_W(pa_c0)), vscale_qf));
                    hvx_vmem(out1 + 32) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(pi_c1), Q6_V_hi_W(pa_c1)), vscale_qf));
                }
            }
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_OUT, info);
    gdn_push_o_chunk_dma(th, bctx, i);
}

static void gdn_hvx_phase5_coop_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace *      tr   = th->trace;
    const uint16_t                 info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_OUT, info);

    const uint32_t   curr_buf  = bctx->curr_buf;
    const uint32_t   S_v       = bctx->S_v;
    const uint32_t   n_batch   = bctx->n_batch;
    const uint32_t   r_rot     = ((i >> 1) * 4u) & 15u;

    const uint32_t n_d   = S_v >> 6;
    const uint32_t tph   = 2u * n_d;
    const uint32_t total = n_batch * tph;
    const uint32_t base  = total / n;
    const uint32_t rem   = total % n;
    const uint32_t start = i * base + hex_smin((uint32_t) i, rem);
    const uint32_t end   = start + base + (i < rem ? 1u : 0u);

    uint32_t h  = start / tph;
    uint32_t lt = start % tph;
    uint32_t r0 = lt / n_d;
    uint32_t d  = lt % n_d;
    const float scale = bctx->scale;

    for (uint32_t idx = start; idx < end; ++idx) {
        gdn_phase5_out_tile_f16_coop(&bctx->heads[h], curr_buf, S_v, r0, d, r_rot, scale);
        if (++d == n_d) {
            d = 0;
            if (++r0 == 2u) {
                r0 = 0;
                ++h;
            }
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_OUT, info);
}

static inline __attribute__((always_inline)) void gdn_phase6_tile_pair(
    float * restrict s_state,
    HVX_Vector * restrict dst_tile0,
    HVX_Vector * restrict dst_tile1,
    const HVX_Vector * restrict t0,
    const HVX_Vector * restrict t1,
    HVX_Vector v_l_final,
    HVX_Vector one_hf,
    HVX_Vector v_ftz,
    uint32_t r0,
    uint32_t d,
    uint32_t S_v,
    uint32_t g_rot
) {
    for (uint32_t gi = 0; gi < 4u; ++gi) {
        const uint32_t g = (gi + g_rot) & 3u;
        HVX_Vector lo[4], hi[4];
        #pragma clang loop unroll(full)
        for (uint32_t k = 0; k < 4u; ++k) {
            const uint32_t r = 4u * g + k;
            const HVX_VectorPair p_c0 = Q6_Wqf32_vmpy_VhfVhf(t0[r], one_hf);
            const HVX_VectorPair p_c1 = Q6_Wqf32_vmpy_VhfVhf(t1[r], one_hf);

            HVX_Vector * restrict s0 = (HVX_Vector *) (s_state + (r0 * 32u + 2u * r + 0u) * S_v + d * 64u);
            HVX_Vector * restrict s1 = (HVX_Vector *) (s_state + (r0 * 32u + 2u * r + 1u) * S_v + d * 64u);

            const HVX_Vector q0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0[0], v_l_final), Q6_V_lo_W(p_c0));
            const HVX_Vector q0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0[1], v_l_final), Q6_V_lo_W(p_c1));
            const HVX_Vector q1_lo = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1[0], v_l_final), Q6_V_hi_W(p_c0));
            const HVX_Vector q1_hi = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1[1], v_l_final), Q6_V_hi_W(p_c1));

            s0[0] = gdn_ftz_f32_v(Q6_Vsf_equals_Vqf32(q0_lo), v_ftz);
            s0[1] = gdn_ftz_f32_v(Q6_Vsf_equals_Vqf32(q0_hi), v_ftz);
            s1[0] = gdn_ftz_f32_v(Q6_Vsf_equals_Vqf32(q1_lo), v_ftz);
            s1[1] = gdn_ftz_f32_v(Q6_Vsf_equals_Vqf32(q1_hi), v_ftz);

            const HVX_Vector     raw0 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q0_hi, q0_lo));
            const HVX_Vector     raw1 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1_hi, q1_lo));
            const HVX_VectorPair d01  = Q6_W_vdeal_VVR(raw1, raw0, -2);
            lo[k] = Q6_V_lo_W(d01);
            hi[k] = Q6_V_hi_W(d01);
        }
        gdn_transpose_4pairs_stage123(dst_tile0, lo[0], lo[1], lo[2], lo[3], g);
        gdn_transpose_4pairs_stage123(dst_tile1, hi[0], hi[1], hi[2], hi[3], g);
    }
    gdn_transpose_pair_stage45(dst_tile0, dst_tile1);
}

static void gdn_hvx_phase6_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace * tr = th->trace;
    const uint16_t info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_STATE, info);

    struct htp_gdn_head_ptrs * head = &bctx->heads[i];
    const uint32_t curr_buf  = bctx->curr_buf;
    const uint32_t S_v       = bctx->S_v;
    const uint32_t c         = bctx->c;
    const uint32_t n_chunks  = bctx->kparams->n_chunks;
    const uint32_t n_tiles   = S_v >> 5;
    const HVX_Vector v_ftz   = Q6_V_vsplat_R(GDN_FTZ_MIN_SH1);
    const HVX_Vector v_l_final = gdn_ftz_f32_v(hvx_vec_splat_f32(gdn_vtcm_load_f32(head->lambda_init[curr_buf], 63)), v_ftz);
    const HVX_Vector one_hf  = Q6_Vh_vsplat_R(0x3c00);
    const bool pack_next     = (c + 1u < n_chunks);
    const uint32_t g_rot     = (i >> 1) & 3u;

    if (pack_next) {
        for (uint32_t r0 = 0; r0 < n_tiles; ++r0) {
            for (uint32_t d = 0; d < (S_v >> 6); ++d) {
                const HVX_Vector * t0        = (const HVX_Vector *) (head->s_update_tiles + (r0 * n_tiles + 2 * d + 0) * HMX_FP16_TILE_N_ELMS);
                const HVX_Vector * t1        = (const HVX_Vector *) (head->s_update_tiles + (r0 * n_tiles + 2 * d + 1) * HMX_FP16_TILE_N_ELMS);
                HVX_Vector *       dst_tile0 = (HVX_Vector *) (head->s_col_tiles + (size_t) (r0 * n_tiles + 2 * d + 0) * HMX_FP16_TILE_N_ELMS);
                HVX_Vector *       dst_tile1 = (HVX_Vector *) (head->s_col_tiles + (size_t) (r0 * n_tiles + 2 * d + 1) * HMX_FP16_TILE_N_ELMS);
                gdn_phase6_tile_pair(head->s_state, dst_tile0, dst_tile1, t0, t1, v_l_final, one_hf, v_ftz, r0, d, S_v, g_rot);
            }
        }
    } else {
        for (uint32_t r0 = 0; r0 < n_tiles; ++r0) {
            for (uint32_t d = 0; d < (S_v >> 6); ++d) {
                const HVX_Vector * restrict t0 = (const HVX_Vector *) (head->s_update_tiles + (r0 * n_tiles + 2 * d + 0) * HMX_FP16_TILE_N_ELMS);
                const HVX_Vector * restrict t1 = (const HVX_Vector *) (head->s_update_tiles + (r0 * n_tiles + 2 * d + 1) * HMX_FP16_TILE_N_ELMS);

                for (uint32_t r = 0; r < 16; ++r) {
                    const HVX_VectorPair p_c0 = Q6_Wqf32_vmpy_VhfVhf(t0[r], one_hf);
                    const HVX_VectorPair p_c1 = Q6_Wqf32_vmpy_VhfVhf(t1[r], one_hf);

                    HVX_Vector * restrict s0 = (HVX_Vector *) (head->s_state + (r0 * 32 + 2 * r + 0) * S_v + d * 64);
                    HVX_Vector * restrict s1 = (HVX_Vector *) (head->s_state + (r0 * 32 + 2 * r + 1) * S_v + d * 64);

                    s0[0] = gdn_ftz_f32_v(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0[0], v_l_final), Q6_V_lo_W(p_c0))), v_ftz);
                    s0[1] = gdn_ftz_f32_v(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0[1], v_l_final), Q6_V_lo_W(p_c1))), v_ftz);
                    s1[0] = gdn_ftz_f32_v(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1[0], v_l_final), Q6_V_hi_W(p_c0))), v_ftz);
                    s1[1] = gdn_ftz_f32_v(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1[1], v_l_final), Q6_V_hi_W(p_c1))), v_ftz);
                }
            }
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_STATE, info);

    if (!pack_next && bctx->merge_state_out && !bctx->keep) {
        dma_queue_push(th->dma_q, dma_make_data(head->state_out_dma, head->s_state),
                       S_v * sizeof(float), S_v * sizeof(float), S_v * sizeof(float), S_v);
    }
}

static __attribute__((noinline)) void gdn_phase6_tile_pair_coop(
    float * restrict s_state,
    HVX_Vector * restrict dst_tile0,
    HVX_Vector * restrict dst_tile1,
    const HVX_Vector * restrict t0,
    const HVX_Vector * restrict t1,
    float l_final,
    uint32_t r0,
    uint32_t d,
    uint32_t S_v,
    uint32_t g_rot
) {
    const HVX_Vector v_ftz     = Q6_V_vsplat_R(GDN_FTZ_MIN_SH1);
    const HVX_Vector v_l_final = gdn_ftz_f32_v(hvx_vec_splat_f32(l_final), v_ftz);
    const HVX_Vector one_hf    = Q6_Vh_vsplat_R(0x3c00);
    gdn_phase6_tile_pair(s_state, dst_tile0, dst_tile1, t0, t1, v_l_final, one_hf, v_ftz, r0, d, S_v, g_rot);
}

static __attribute__((noinline)) void gdn_phase6_coop_body(
    struct htp_gdn_batch_context * bctx,
    unsigned int n,
    unsigned int i
) {
    const uint32_t curr_buf = bctx->curr_buf;
    const uint32_t S_v      = bctx->S_v;
    const uint32_t n_batch  = bctx->n_batch;
    const uint32_t n_tiles  = S_v >> 5;
    const uint32_t n_d      = S_v >> 6;
    const uint32_t tph      = n_tiles * n_d;
    const uint32_t total    = n_batch * tph;
    const uint32_t base     = total / n;
    const uint32_t rem      = total % n;
    const uint32_t start    = i * base + hex_smin((uint32_t) i, rem);
    const uint32_t end      = start + base + (i < rem ? 1u : 0u);
    uint32_t       h        = start / tph;
    uint32_t       lt       = start % tph;
    uint32_t       r0       = lt / n_d;
    uint32_t       d        = lt % n_d;
    const uint32_t g_rot    = (i >> 1) & 3u;
    uint32_t       cached_h = ~0u;
    float          l_final  = 0.0f;

    for (uint32_t idx = start; idx < end; ++idx) {
        struct htp_gdn_head_ptrs * head = &bctx->heads[h];
        if (cached_h != h) {
            l_final  = gdn_vtcm_load_f32(head->lambda_init[curr_buf], 63);
            cached_h = h;
        }
        const HVX_Vector * t0        = (const HVX_Vector *) (head->s_update_tiles + (r0 * n_tiles + 2 * d + 0) * HMX_FP16_TILE_N_ELMS);
        const HVX_Vector * t1        = (const HVX_Vector *) (head->s_update_tiles + (r0 * n_tiles + 2 * d + 1) * HMX_FP16_TILE_N_ELMS);
        HVX_Vector *       dst_tile0 = (HVX_Vector *) (head->s_col_tiles + (size_t) (r0 * n_tiles + 2 * d + 0) * HMX_FP16_TILE_N_ELMS);
        HVX_Vector *       dst_tile1 = (HVX_Vector *) (head->s_col_tiles + (size_t) (r0 * n_tiles + 2 * d + 1) * HMX_FP16_TILE_N_ELMS);
        gdn_phase6_tile_pair_coop(head->s_state, dst_tile0, dst_tile1, t0, t1, l_final, r0, d, S_v, g_rot);
        if (++d == n_d) {
            d = 0;
            if (++r0 == n_tiles) {
                r0 = 0;
                ++h;
            }
        }
    }
}

static void gdn_hvx_phase6_coop_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    if (bctx->octx->dst->type == HTP_TYPE_F16 && i < bctx->n_batch) {
        gdn_push_o_chunk_dma(th, bctx, i);
    }
    struct htp_thread_trace * tr = th->trace;
    const uint16_t info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_STATE, info);
    gdn_phase6_coop_body(bctx, n, i);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_STATE, info);
}

static void gdn_hvx_flush_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    (void) i;
    (void) data;
    dma_queue_flush(th->dma_q);
}

static void gdn_hvx_epilogue_worker(const htp_thread_t * th, unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context * bctx  = (struct htp_gdn_batch_context *) data;
    struct htp_gdn_head_ptrs *     head  = &bctx->heads[i];
    dma_queue *                    dma_q = th->dma_q;
    const uint32_t                 S_v   = bctx->S_v;

    dma_queue_pop(dma_q);
    if (!bctx->keep) {
        dma_queue_push(dma_q, dma_make_data(head->state_out_dma, head->s_state),
                       S_v * sizeof(float), S_v * sizeof(float), S_v * sizeof(float), S_v);
    }
    dma_queue_flush(dma_q);
}

static int gated_delta_net_f32_hmx_chunked(
    struct htp_ops_context * octx,
    const struct htp_gdn_kernel_params * kparams,
    uint32_t row_start,
    uint32_t nrows
) {
    if (kparams->n_chunks == 0) {
        return HTP_STATUS_OK;
    }

    const struct htp_tensor * q         = octx->src[0];
    const struct htp_tensor * k         = octx->src[1];
    const struct htp_tensor * v         = octx->src[2];
    const struct htp_tensor * state     = octx->src[5];
    const bool replay                   = gdn_has_replay(octx);
    const struct htp_tensor * ids       = replay ? NULL : octx->src[6];
    const struct htp_tensor * n_rep     = replay ? octx->src[9] : NULL;
    const struct htp_tensor * dst       = octx->dst;
    const struct htp_tensor * dst_cache = octx->dsts[1];

    const uint32_t S_v        = kparams->S_v;
    const uint32_t H          = kparams->H;
    const uint32_t n_tokens   = kparams->n_tokens;
    const float    scale      = kparams->scale;
    const uint32_t chunk_size = kparams->chunk_size;
    const uint32_t n_chunks   = kparams->n_chunks;
    const uint32_t n_pend     = replay ? (uint32_t) octx->op_params[1] : 0;
    const bool     keep       = replay && octx->op_params[2] != 0;

    struct htp_gdn_hmx_vtcm_layout L;
    size_t off_s_state_alt = 0;
    size_t decay_stride    = 64 * 64 * sizeof(__fp16);
    size_t row_vecs_stride = 64 * 128;
    size_t hvx_scratch_sz  = 64 * 128;
    if (!gdn_hmx_vtcm_layout_build_staggered(&L, S_v, chunk_size, kparams->n_heads_batch, kparams->n_hvx,
                                             octx->ctx->vtcm_size, &off_s_state_alt,
                                             &decay_stride, &row_vecs_stride, &hvx_scratch_sz)) {
        htp_gdn_hmx_vtcm_layout_build(&L, S_v, chunk_size, kparams->n_heads_batch, kparams->n_hvx);
        if (L.total_bytes > octx->ctx->vtcm_size) {
            return HTP_STATUS_VTCM_TOO_SMALL;
        }
    }
    const bool has_double_state = (!replay && off_s_state_alt != 0);

    uint8_t * const vtcm_base = (uint8_t *) octx->ctx->vtcm_base;
    void *          aux_buf   = NULL;
    const int       aux_err   = gdn_prepare_aux_data(octx, replay ? n_rep : ids, &aux_buf);
    if (aux_err != HTP_STATUS_OK) {
        return aux_err;
    }
    const void *    ids_buf   = replay ? NULL : aux_buf;
    const int32_t * n_rep_buf = replay ? (const int32_t *) aux_buf : NULL;
    const uint32_t  ids_type  = ids ? ids->type : 0;

    uint8_t * vtcm_scales_1 = VTCM_LAYOUT_PTR(uint8_t, vtcm_base, L.off_scales_1);
    hmx_init_column_scales(vtcm_scales_1, Q6_V_vsplat_R(0x3c00));

    hmx_queue_t  hmx_q = octx->ctx->hmx_queue;
    work_queue_t wp    = octx->ctx->hvx_queue;

    struct htp_gdn_head_ptrs heads[8];

    struct htp_gdn_batch_context bctx;
    bctx.heads         = heads;
    bctx.vtcm_g_raw[0] = VTCM_LAYOUT_PTR(float, vtcm_base, L.off_g_raw[0]);
    bctx.vtcm_g_raw[1] = VTCM_LAYOUT_PTR(float, vtcm_base, L.off_g_raw[1]);
    bctx.vtcm_b_raw[0] = VTCM_LAYOUT_PTR(float, vtcm_base, L.off_b_raw[0]);
    bctx.vtcm_b_raw[1] = VTCM_LAYOUT_PTR(float, vtcm_base, L.off_b_raw[1]);
    bctx.hmx_scales    = vtcm_scales_1;
    bctx.n_rep_data    = n_rep_buf;
    bctx.n_pend        = n_pend;
    bctx.replay        = replay;
    bctx.keep          = keep;
    bctx.S_v           = S_v;
    bctx.scale         = scale;
    bctx.octx            = octx;
    bctx.kparams         = kparams;
    bctx.prev_n_batch    = 0u;
    bctx.prev_tail_pops  = keep ? 1u : 2u;
    bctx.merge_state_out = has_double_state;
    bctx.defer_qv0       = (!replay && n_tokens >= chunk_size);

    const uint32_t n_hvx_max = (kparams->n_hvx > 0u) ? hex_smin((uint32_t) kparams->n_hvx, octx->n_hvx) : octx->n_hvx;
    const bool     can_coop  = ((S_v & 63u) == 0u);

    uint32_t n_batch   = 1;
    uint32_t batch_idx = 0;
    for (uint32_t r = row_start; r < row_start + nrows; r += n_batch, ++batch_idx) {
        const uint32_t head_in_seq         = fastmodulo(r, H, &kparams->div_H);
        const uint32_t iv3                 = fastdiv(r, &kparams->div_H);
        const uint32_t is3                 = gdn_read_seq_idx(ids_buf, ids_type, iv3);
        const uint32_t heads_left_in_seq   = H - head_in_seq;
        const uint32_t heads_left_in_range = (row_start + nrows) - r;
        n_batch = hex_smin((uint32_t) kparams->n_heads_batch, hex_smin(heads_left_in_seq, heads_left_in_range));
        const bool     use_coop     = can_coop && (n_batch < n_hvx_max);
        const uint32_t n_work       = use_coop ? n_hvx_max : n_batch;
        const bool     can_p1_coop  = use_coop && ((n_work - n_batch) * 2u >= n_batch);
        const bool     can_p1a_coop = can_p1_coop && (k->type == HTP_TYPE_F16);
        const bool     can_p1b_coop = can_p1_coop && (q->type == HTP_TYPE_F16);

        const size_t off_s_state_cur = (has_double_state && (batch_idx & 1u)) ? off_s_state_alt : L.off_s_state;
        for (uint32_t h = 0; h < n_batch; ++h) {
            gdn_init_head_ptrs(&heads[h], &L, vtcm_base, off_s_state_cur,
                               decay_stride, row_vecs_stride, hvx_scratch_sz,
                               h, head_in_seq, iv3, is3,
                               q, k, v, state, dst, dst_cache, kparams, S_v, H, n_tokens, chunk_size);
        }

        bctx.head_in_seq = head_in_seq;
        bctx.iv3         = iv3;
        bctx.n_batch     = n_batch;

        const uint32_t n_prologue = (bctx.prev_n_batch > n_batch) ? bctx.prev_n_batch : n_batch;
        work_queue_run(wp, gdn_hvx_prologue_worker, &bctx, n_prologue);

        // Prologue: prepare chunk 0 (phase1a, KK, phase1b, QK + KS in-flight)
        bctx.c        = 0u;
        bctx.curr_buf = 0u;
        bctx.kk_buf   = 0u;
        if (can_p1a_coop && n_tokens >= chunk_size) {
            work_queue_run(wp, gdn_hvx_phase1a_coop_worker, &bctx, n_work);
        } else {
            work_queue_run(wp, gdn_hvx_phase1a_worker, &bctx, n_batch);
        }
        hmx_queue_push(hmx_q, hmx_queue_make_desc(gdn_hmx_kk_worker, &bctx));

        if (can_p1b_coop && !bctx.defer_qv0) {
            work_queue_run(wp, gdn_hvx_phase1b_coop_worker, &bctx, n_work);
        } else {
            work_queue_run(wp, gdn_hvx_phase1b_worker, &bctx, n_batch);
        }
        hmx_queue_pop(hmx_q);
        hmx_queue_push(hmx_q, hmx_queue_make_desc(gdn_hmx_qk_worker, &bctx));
        hmx_queue_push(hmx_q, hmx_queue_make_desc(gdn_hmx_ks_worker, &bctx));

        // Pipelined chunk loop: overlap chunk c tail with chunk c+1 prep
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            const uint32_t curr_buf = c & 1u;
            const uint32_t next_buf = (c + 1u) & 1u;
            const bool     has_next = (c + 1u < n_chunks);

            // Step 1: HMX QK(c) + KS(c) || HVX phase2(c)
            bctx.c        = c;
            bctx.curr_buf = curr_buf;
            work_queue_run(wp, gdn_hvx_phase2_worker, &bctx, n_batch);
            hmx_queue_push(hmx_q, hmx_queue_make_desc(gdn_hmx_inv10_worker, &bctx));
            hmx_queue_push(hmx_q, hmx_queue_make_desc(gdn_hmx_qs_worker,    &bctx));
            hmx_queue_pop(hmx_q); // QK(c)
            hmx_queue_pop(hmx_q); // KS(c)

            // Step 2: HMX INV_10(c) + QS(c) || HVX phase3(c) + DMA pop(c+1)/push(c+2)
            if (use_coop && v->type == HTP_TYPE_F16 && (c > 0u || !bctx.defer_qv0)) {
                work_queue_run(wp, gdn_hvx_phase3_coop_worker, &bctx, n_work);
            } else {
                work_queue_run(wp, gdn_hvx_phase3_worker, &bctx, n_batch);
            }
            hmx_queue_pop(hmx_q); // INV_10(c)
            hmx_queue_push(hmx_q, hmx_queue_make_desc(gdn_hmx_delta_worker, &bctx));

            // Step 3: HMX QS(c) tail + DELTA(c) || HVX phase1a(c+1)
            if (has_next) {
                bctx.c        = c + 1u;
                bctx.curr_buf = next_buf;
                if (can_p1a_coop && (c + 2u) * chunk_size <= n_tokens) {
                    work_queue_run(wp, gdn_hvx_phase1a_coop_worker, &bctx, n_work);
                } else {
                    work_queue_run(wp, gdn_hvx_phase1a_worker, &bctx, n_batch);
                }
            }
            hmx_queue_pop(hmx_q); // QS(c)
            hmx_queue_pop(hmx_q); // DELTA(c)
            if (has_next) {
                bctx.kk_buf = next_buf;
                hmx_queue_push(hmx_q, hmx_queue_make_desc(gdn_hmx_kk_worker, &bctx));
            }

            // Step 4: HMX KK(c+1) || HVX phase4(c)
            bctx.c            = c;
            bctx.curr_buf     = curr_buf;
            bctx.s_update_buf = curr_buf;
            if (use_coop) {
                work_queue_run(wp, gdn_hvx_phase4_coop_worker, &bctx, n_work);
            } else {
                work_queue_run(wp, gdn_hvx_phase4_worker, &bctx, n_batch);
            }
            hmx_queue_push(hmx_q, hmx_queue_make_desc(gdn_hmx_o_intra_worker,  &bctx));
            hmx_queue_push(hmx_q, hmx_queue_make_desc(gdn_hmx_s_update_worker, &bctx));

            // Step 5: HMX O_INTRA(c) + S_UPDATE(c) || HVX phase1b(c+1)
            if (has_next) {
                bctx.c        = c + 1u;
                bctx.curr_buf = next_buf;
                if (can_p1b_coop) {
                    work_queue_run(wp, gdn_hvx_phase1b_coop_worker, &bctx, n_work);
                } else {
                    work_queue_run(wp, gdn_hvx_phase1b_worker, &bctx, n_batch);
                }
                hmx_queue_push(hmx_q, hmx_queue_make_desc(gdn_hmx_qk_worker, &bctx));
                hmx_queue_pop(hmx_q); // KK(c+1)
            }
            hmx_queue_pop(hmx_q); // O_INTRA(c)

            // Step 6: HMX S_UPDATE(c) tail + QK(c+1) || HVX phase5(c) + DMA store O(c)
            bctx.c        = c;
            bctx.curr_buf = curr_buf;
            if (use_coop && has_next && dst->type == HTP_TYPE_F16) {
                work_queue_run(wp, gdn_hvx_phase5_coop_worker, &bctx, n_work);
            } else {
                work_queue_run(wp, gdn_hvx_phase5_worker, &bctx, n_batch);
            }
            hmx_queue_pop(hmx_q); // S_UPDATE(c)

            // Step 7: HMX QK(c+1) tail || HVX phase6(c)
            if (use_coop && has_next) {
                work_queue_run(wp, gdn_hvx_phase6_coop_worker, &bctx, n_work);
            } else {
                work_queue_run(wp, gdn_hvx_phase6_worker, &bctx, n_batch);
            }
            if (has_next) {
                hmx_queue_push(hmx_q, hmx_queue_make_desc(gdn_hmx_ks_worker, &bctx));
            }
        }

        if (has_double_state) {
            bctx.prev_n_batch = n_batch;
        } else {
            work_queue_run(wp, gdn_hvx_epilogue_worker, &bctx, n_batch);
        }
    }

    if (has_double_state && bctx.prev_n_batch > 0u) {
        work_queue_run(wp, gdn_hvx_flush_worker, &bctx, bctx.prev_n_batch);
    }

    if (aux_buf && aux_buf != octx->ctx->ddr_spad_base) {
        free(aux_buf);
    }
    return HTP_STATUS_OK;
}

int op_gated_delta_net(struct htp_ops_context * octx) {
    const struct htp_tensor * dst       = octx->dst;
    const struct htp_tensor * dst_cache = octx->dsts[1];

    for (int i = 0; i < 3; i++) {
        if (octx->src[i]->type != HTP_TYPE_F32 && octx->src[i]->type != HTP_TYPE_F16) {
            return HTP_STATUS_NO_SUPPORT;
        }
    }
    for (int i = 3; i < 6; i++) {
        if (octx->src[i]->type != HTP_TYPE_F32) {
            return HTP_STATUS_NO_SUPPORT;
        }
    }
    const bool replay = gdn_has_replay(octx);
    const struct htp_tensor * ids   = replay ? NULL : octx->src[6];
    const struct htp_tensor * n_rep = replay ? octx->src[9] : NULL;
    if (replay) {
        if (!octx->src[8] || !octx->src[9] ||
            octx->src[6]->type != HTP_TYPE_F32 ||
            octx->src[7]->type != HTP_TYPE_F32 ||
            octx->src[8]->type != HTP_TYPE_F32 ||
            octx->src[9]->type != HTP_TYPE_I32) {
            return HTP_STATUS_NO_SUPPORT;
        }
    } else {
        if (octx->src[7] || octx->src[8] || octx->src[9]) {
            return HTP_STATUS_NO_SUPPORT;
        }
        if (ids && ids->type != HTP_TYPE_I32 && ids->type != HTP_TYPE_I64) {
            return HTP_STATUS_NO_SUPPORT;
        }
    }
    if (dst_cache) {
        if (dst_cache->type != HTP_TYPE_F32) {
            return HTP_STATUS_NO_SUPPORT;
        }
        if (dst->type != HTP_TYPE_F32 && dst->type != HTP_TYPE_F16) {
            return HTP_STATUS_NO_SUPPORT;
        }
    } else if (dst->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const struct htp_gdn_kernel_params * kparams = (const struct htp_gdn_kernel_params *) octx->kernel_params;
    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t S_k        = kparams->S_k;
    const uint32_t S_v        = kparams->S_v;
    const uint32_t n_tokens   = kparams->n_tokens;
    const uint32_t total_rows = kparams->total_rows;
    uint32_t row_start = 0;
    uint32_t nrows     = total_rows;

    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            total_rows,
            1,
            octx->ctx->mdev.idx,
            octx->ctx->mdev.count,
            &octx->ctx->mdev.count_div
        );
        row_start = range.start;
        nrows     = range.count;
    }

    if (nrows == 0) {
        return HTP_STATUS_OK;
    }

    if (kparams->kernel_type == HTP_GDN_KERNEL_HMX_CHUNKED) {
        return gated_delta_net_f32_hmx_chunked(octx, kparams, row_start, nrows);
    }

    const uint32_t n_hvx = (nrows < octx->n_hvx) ? nrows : octx->n_hvx;

    struct htp_gdn_context gctx;
    gctx.octx      = octx;
    gctx.kparams   = kparams;
    gctx.row_start = row_start;
    gctx.nrows     = nrows;
    gctx.load_q    = (octx->src[0]->type == HTP_TYPE_F16) ? gdn_load_vec_f16_to_f32 : gdn_load_vec_f32;
    gctx.load_k    = (octx->src[1]->type == HTP_TYPE_F16) ? gdn_load_vec_f16_to_f32 : gdn_load_vec_f32;
    gctx.load_v    = (octx->src[2]->type == HTP_TYPE_F16) ? gdn_load_vec_f16_to_f32 : gdn_load_vec_f32;
    gctx.store_out = (dst->type == HTP_TYPE_F16) ? gdn_store_vec_f16 : gdn_store_vec_f32;
    gctx.step_fn   = kparams->kda ? gdn_step_kda_f32 : gdn_step_scalar_f32;

    htp_gdn_vtcm_layout_build(&gctx.layout, S_k, S_v, n_hvx);
    gctx.vtcm_base = VTCM_LAYOUT_PTR(uint8_t, octx->ctx->vtcm_base, gctx.layout.off_state);

    if (gctx.layout.total_bytes > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    void * aux_buf = NULL;
    const int aux_err = gdn_prepare_aux_data(octx, replay ? n_rep : ids, &aux_buf);
    if (aux_err != HTP_STATUS_OK) {
        return aux_err;
    }
    gctx.ids_type   = ids ? ids->type : 0;
    gctx.ids_data   = replay ? NULL : aux_buf;
    gctx.n_rep_data = replay ? (const int32_t *) aux_buf : NULL;
    gctx.n_pend     = replay ? (uint32_t) octx->op_params[1] : 0;
    gctx.replay     = replay;
    gctx.keep       = replay && octx->op_params[2] != 0;

    FARF(HIGH, "gated-delta-net-f32: q(%ux%ux%ux%u) k(%ux%ux%ux%u) v(%ux%ux%ux%u) state(%ux%ux%ux%u) -> (%ux%ux%ux%u) : "
         "vtcm-size %zu n_hvx %u\n",
         octx->src[0]->ne[0], octx->src[0]->ne[1], octx->src[0]->ne[2], octx->src[0]->ne[3],
         octx->src[1]->ne[0], octx->src[1]->ne[1], octx->src[1]->ne[2], octx->src[1]->ne[3],
         octx->src[2]->ne[0], octx->src[2]->ne[1], octx->src[2]->ne[2], octx->src[2]->ne[3],
         octx->src[5]->ne[0], octx->src[5]->ne[1], octx->src[5]->ne[2], octx->src[5]->ne[3],
         dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
         gctx.layout.total_bytes, n_hvx);

    bool has_replay_work = gctx.keep;
    if (replay && !has_replay_work) {
        for (uint32_t s = 0; s < kparams->n_seqs; ++s) {
            if (gctx.n_rep_data[s] > 0) {
                has_replay_work = true;
                break;
            }
        }
    }

    if (n_tokens == 1 && !has_replay_work) {
        work_queue_run(octx->ctx->hvx_queue, gated_delta_net_f32_tg_thread, &gctx, n_hvx);
    } else {
        work_queue_run(octx->ctx->hvx_queue, gated_delta_net_f32_pp_thread, &gctx, n_hvx);
    }

    if (aux_buf && aux_buf != octx->ctx->ddr_spad_base) {
        free(aux_buf);
    }

    return HTP_STATUS_OK;
}
