#include <HAP_farf.h>
#include <string.h>

#include "dma-queue.h"
#include "hex-common.h"
#include "htp-trace.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "htp-vtcm.h"
#include "hvx-types.h"
#include "hvx-utils.h"
#include "solve-tri-ops.h"

struct htp_solve_tri_context {
    struct htp_ops_context *                   octx;
    const struct htp_solve_tri_kernel_params * kparams;
    uint8_t *                                  vtcm_a;
    uint8_t *                                  vtcm_bx;
    size_t                                     a_row_aligned;
    size_t                                     a_bytes_per_hvx;
    size_t                                     bx_bytes_per_hvx;
    uint32_t                                   jobs_per_hvx;
    uint32_t                                   total_jobs;
    uint32_t                                   job_start;
    uint32_t                                   k_chunks;
    uint32_t                                   col_block;
    uint32_t                                   a_full;
    uint8_t                                    a_f16;
    uint8_t                                    b_f16;
    uint8_t                                    x_f16;
    uint8_t                                    bx_double_buf;
    uint8_t                                    a_double_buf;
};

static inline HVX_Vector solve_tri_splat_u32_ptr(const uint32_t * p) {
    return Q6_V_vsplat_R((int32_t) (*p));
}

static inline HVX_Vector solve_tri_vec_inv_f32(HVX_Vector v_sf) {
    const HVX_Vector sign_mask = Q6_V_vsplat_R((int32_t) 0x80000000u);
    const HVX_Vector abs_mask  = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector sign      = Q6_V_vand_VV(v_sf, sign_mask);
    const HVX_Vector av        = Q6_V_vand_VV(v_sf, abs_mask);
    const HVX_Vector inv_av    = hvx_vec_inverse_f32(av);
    return Q6_V_vor_VV(inv_av, sign);
}

static inline HVX_Vector solve_tri_sub_qf(HVX_Vector b_v, HVX_Vector sum_qf) {
    const HVX_Vector sign_mask = Q6_V_vsplat_R((int32_t) 0x80000000u);
    return Q6_V_vxor_VV(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vsf(sum_qf, b_v)), sign_mask);
}

static inline HVX_Vector solve_tri_sub_scale_qf(HVX_Vector b_v, HVX_Vector sum_qf, const uint32_t * inv_ptr) {
    const HVX_Vector neg_diff = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vsf(sum_qf, b_v));
    const HVX_Vector neg_inv  = Q6_V_vsplat_R((int32_t) ((*inv_ptr) ^ 0x80000000u));
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(neg_diff, neg_inv));
}

static void __attribute__((noinline)) solve_tri_widen_bx_f16(HVX_Vector * restrict bx, uint32_t n) {
    const uint32_t n2 = n >> 1;
    for (uint32_t i = 0; i < n2; ++i) {
        const uint32_t r = i << 1;
        bx[r + 0] = Q6_V_lo_W(hvx_vec_f16_to_f32(bx[r + 0]));
        bx[r + 1] = Q6_V_lo_W(hvx_vec_f16_to_f32(bx[r + 1]));
    }
    if (n & 1u) {
        bx[n - 1] = Q6_V_lo_W(hvx_vec_f16_to_f32(bx[n - 1]));
    }
}

static void __attribute__((noinline)) solve_tri_pack_bx_f16(HVX_Vector * restrict bx, uint32_t n) {
    const HVX_Vector zero = Q6_V_vzero();
    const uint32_t   n2   = n >> 1;
    for (uint32_t i = 0; i < n2; ++i) {
        const uint32_t   r = i << 1;
        // Pack two 32-element rows into one 64-halfword vector; DMA only reads low 64 B per row.
        const HVX_Vector p = hvx_vec_qf32_to_f16_clamped(hvx_vec_f32_to_qf32(bx[r + 0]),
                                                         hvx_vec_f32_to_qf32(bx[r + 1]));
        bx[r + 0] = p;
        bx[r + 1] = Q6_V_vror_VR(p, 64);
    }
    if (n & 1u) {
        bx[n - 1] = hvx_vec_qf32_to_f16_clamped(hvx_vec_f32_to_qf32(bx[n - 1]), zero);
    }
}

static void __attribute__((noinline)) solve_tri_widen_a_row_f16(uint8_t * restrict row_buf, uint32_t len) {
    HVX_Vector * restrict vecs = (HVX_Vector *) row_buf;
    const uint32_t nvec_f32    = (len + VLEN_FP32 - 1) >> 5;
    const uint32_t nvec_f16    = (len + VLEN_FP16 - 1) >> 6;
    for (int32_t vi = (int32_t) nvec_f16 - 1; vi >= 0; --vi) {
        const HVX_VectorPair p = hvx_vec_f16_to_f32(vecs[vi]);
        if ((uint32_t) (2 * vi + 1) < nvec_f32) {
            vecs[2 * vi + 1] = Q6_V_hi_W(p);
        }
        vecs[2 * vi] = Q6_V_lo_W(p);
    }
}

static void __attribute__((noinline)) solve_tri_widen_a_full_f16(uint8_t * restrict vtcm_a, size_t a_row_aligned, uint32_t n) {
    for (uint32_t row = 0; row < n; ++row) {
        solve_tri_widen_a_row_f16(vtcm_a + (size_t) row * a_row_aligned, row + 1);
    }
}

static inline HVX_Vector solve_tri_dot_row_qf4(
    const uint32_t * restrict a_u32,
    const HVX_Vector * restrict bx,
    uint32_t                  row
) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();

    const uint32_t n4 = row >> 2;
#if __HVX_ARCH__ >= 85
    // v85 dual-issues vsplat from 64-bit memd pairs, halving scalar VTCM loads
    const uint64_t * restrict a_u64 = (const uint64_t *) a_u32;
    for (uint32_t g = 0; g < n4; ++g) {
        const uint32_t j  = g << 2;
        const uint64_t p0 = a_u64[2u * g + 0u];
        const uint64_t p1 = a_u64[2u * g + 1u];
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(bx[j + 0], Q6_V_vsplat_R((int32_t) (uint32_t) p0)));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(bx[j + 1], Q6_V_vsplat_R((int32_t) (uint32_t) (p0 >> 32))));
        acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vmpy_VsfVsf(bx[j + 2], Q6_V_vsplat_R((int32_t) (uint32_t) p1)));
        acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_Vqf32_vmpy_VsfVsf(bx[j + 3], Q6_V_vsplat_R((int32_t) (uint32_t) (p1 >> 32))));
    }
#else
    for (uint32_t g = 0; g < n4; ++g) {
        const uint32_t j = g << 2;
        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(bx[j + 0], solve_tri_splat_u32_ptr(a_u32 + j + 0)));
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(bx[j + 1], solve_tri_splat_u32_ptr(a_u32 + j + 1)));
        acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vmpy_VsfVsf(bx[j + 2], solve_tri_splat_u32_ptr(a_u32 + j + 2)));
        acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_Vqf32_vmpy_VsfVsf(bx[j + 3], solve_tri_splat_u32_ptr(a_u32 + j + 3)));
    }
#endif

    HVX_Vector sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vadd_Vqf32Vqf32(acc0, acc1),
        Q6_Vqf32_vadd_Vqf32Vqf32(acc2, acc3));

    for (uint32_t j = n4 << 2; j < row; ++j) {
        sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(sum_qf, Q6_Vqf32_vmpy_VsfVsf(bx[j], solve_tri_splat_u32_ptr(a_u32 + j)));
    }

    return sum_qf;
}

static void __attribute__((noinline)) solve_tri_blk4_unit_f32(
    const uint8_t * restrict vtcm_a,
    HVX_Vector * restrict    vtcm_bx,
    size_t                   a_row_aligned,
    uint32_t                 rbase,
    uint32_t                 rlim
) {
    uint32_t row = rbase;
    for (; row + 4u <= rlim; row += 4u) {
        const uint32_t * restrict a0 = (const uint32_t *) (vtcm_a + (size_t) (row + 0u) * a_row_aligned);
        const uint32_t * restrict a1 = (const uint32_t *) (vtcm_a + (size_t) (row + 1u) * a_row_aligned);
        const uint32_t * restrict a2 = (const uint32_t *) (vtcm_a + (size_t) (row + 2u) * a_row_aligned);
        const uint32_t * restrict a3 = (const uint32_t *) (vtcm_a + (size_t) (row + 3u) * a_row_aligned);

        HVX_Vector acc0 = Q6_V_vzero();
        HVX_Vector acc1 = Q6_V_vzero();
        HVX_Vector acc2 = Q6_V_vzero();
        HVX_Vector acc3 = Q6_V_vzero();

        // row is a multiple of 4, so j pairs cover [0, row) exactly
        const uint32_t n2 = row >> 1;
#if __HVX_ARCH__ >= 85
        const uint64_t * restrict a0_64 = (const uint64_t *) a0;
        const uint64_t * restrict a1_64 = (const uint64_t *) a1;
        const uint64_t * restrict a2_64 = (const uint64_t *) a2;
        const uint64_t * restrict a3_64 = (const uint64_t *) a3;
        for (uint32_t g = 0; g < n2; ++g) {
            const uint32_t   j  = g << 1;
            const HVX_Vector x0 = vtcm_bx[j + 0];
            const HVX_Vector x1 = vtcm_bx[j + 1];
            const uint64_t   p0 = a0_64[g];
            const uint64_t   p1 = a1_64[g];
            const uint64_t   p2 = a2_64[g];
            const uint64_t   p3 = a3_64[g];
            acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(x0, Q6_V_vsplat_R((int32_t) (uint32_t) p0)),
                Q6_Vqf32_vmpy_VsfVsf(x1, Q6_V_vsplat_R((int32_t) (uint32_t) (p0 >> 32)))));
            acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(x0, Q6_V_vsplat_R((int32_t) (uint32_t) p1)),
                Q6_Vqf32_vmpy_VsfVsf(x1, Q6_V_vsplat_R((int32_t) (uint32_t) (p1 >> 32)))));
            acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(x0, Q6_V_vsplat_R((int32_t) (uint32_t) p2)),
                Q6_Vqf32_vmpy_VsfVsf(x1, Q6_V_vsplat_R((int32_t) (uint32_t) (p2 >> 32)))));
            acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(x0, Q6_V_vsplat_R((int32_t) (uint32_t) p3)),
                Q6_Vqf32_vmpy_VsfVsf(x1, Q6_V_vsplat_R((int32_t) (uint32_t) (p3 >> 32)))));
        }
#else
        for (uint32_t g = 0; g < n2; ++g) {
            const uint32_t   j  = g << 1;
            const HVX_Vector x0 = vtcm_bx[j + 0];
            const HVX_Vector x1 = vtcm_bx[j + 1];
            acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(x0, solve_tri_splat_u32_ptr(a0 + j + 0)),
                Q6_Vqf32_vmpy_VsfVsf(x1, solve_tri_splat_u32_ptr(a0 + j + 1))));
            acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(x0, solve_tri_splat_u32_ptr(a1 + j + 0)),
                Q6_Vqf32_vmpy_VsfVsf(x1, solve_tri_splat_u32_ptr(a1 + j + 1))));
            acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(x0, solve_tri_splat_u32_ptr(a2 + j + 0)),
                Q6_Vqf32_vmpy_VsfVsf(x1, solve_tri_splat_u32_ptr(a2 + j + 1))));
            acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(x0, solve_tri_splat_u32_ptr(a3 + j + 0)),
                Q6_Vqf32_vmpy_VsfVsf(x1, solve_tri_splat_u32_ptr(a3 + j + 1))));
        }
#endif

        const HVX_Vector x0 = solve_tri_sub_qf(vtcm_bx[row + 0u], acc0);
        vtcm_bx[row + 0u]   = x0;
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(x0, solve_tri_splat_u32_ptr(a1 + row + 0u)));
        acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vmpy_VsfVsf(x0, solve_tri_splat_u32_ptr(a2 + row + 0u)));
        acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_Vqf32_vmpy_VsfVsf(x0, solve_tri_splat_u32_ptr(a3 + row + 0u)));

        const HVX_Vector x1 = solve_tri_sub_qf(vtcm_bx[row + 1u], acc1);
        vtcm_bx[row + 1u]   = x1;
        acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vmpy_VsfVsf(x1, solve_tri_splat_u32_ptr(a2 + row + 1u)));
        acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_Vqf32_vmpy_VsfVsf(x1, solve_tri_splat_u32_ptr(a3 + row + 1u)));

        const HVX_Vector x2 = solve_tri_sub_qf(vtcm_bx[row + 2u], acc2);
        vtcm_bx[row + 2u]   = x2;
        acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_Vqf32_vmpy_VsfVsf(x2, solve_tri_splat_u32_ptr(a3 + row + 2u)));

        vtcm_bx[row + 3u] = solve_tri_sub_qf(vtcm_bx[row + 3u], acc3);
    }

    for (; row < rlim; ++row) {
        const uint32_t * a_u32 = (const uint32_t *) (vtcm_a + (size_t) row * a_row_aligned);
        const HVX_Vector sum_qf = solve_tri_dot_row_qf4(a_u32, vtcm_bx, row);
        vtcm_bx[row] = solve_tri_sub_qf(vtcm_bx[row], sum_qf);
    }
}

static void __attribute__((noinline)) solve_tri_blk4_inv_f32(
    const uint8_t * restrict  vtcm_a,
    HVX_Vector * restrict     vtcm_bx,
    const uint32_t * restrict inv_bits,
    size_t                    a_row_aligned,
    uint32_t                  rbase,
    uint32_t                  rlim
) {
    uint32_t row = rbase;
    for (; row + 4u <= rlim; row += 4u) {
        const uint32_t   k0 = row - rbase;
        const uint32_t * restrict a0 = (const uint32_t *) (vtcm_a + (size_t) (row + 0u) * a_row_aligned);
        const uint32_t * restrict a1 = (const uint32_t *) (vtcm_a + (size_t) (row + 1u) * a_row_aligned);
        const uint32_t * restrict a2 = (const uint32_t *) (vtcm_a + (size_t) (row + 2u) * a_row_aligned);
        const uint32_t * restrict a3 = (const uint32_t *) (vtcm_a + (size_t) (row + 3u) * a_row_aligned);

        HVX_Vector acc0 = Q6_V_vzero();
        HVX_Vector acc1 = Q6_V_vzero();
        HVX_Vector acc2 = Q6_V_vzero();
        HVX_Vector acc3 = Q6_V_vzero();

        const uint32_t n2 = row >> 1;
#if __HVX_ARCH__ >= 85
        const uint64_t * restrict a0_64 = (const uint64_t *) a0;
        const uint64_t * restrict a1_64 = (const uint64_t *) a1;
        const uint64_t * restrict a2_64 = (const uint64_t *) a2;
        const uint64_t * restrict a3_64 = (const uint64_t *) a3;
        for (uint32_t g = 0; g < n2; ++g) {
            const uint32_t   j  = g << 1;
            const HVX_Vector x0 = vtcm_bx[j + 0];
            const HVX_Vector x1 = vtcm_bx[j + 1];
            const uint64_t   p0 = a0_64[g];
            const uint64_t   p1 = a1_64[g];
            const uint64_t   p2 = a2_64[g];
            const uint64_t   p3 = a3_64[g];
            acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(x0, Q6_V_vsplat_R((int32_t) (uint32_t) p0)),
                Q6_Vqf32_vmpy_VsfVsf(x1, Q6_V_vsplat_R((int32_t) (uint32_t) (p0 >> 32)))));
            acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(x0, Q6_V_vsplat_R((int32_t) (uint32_t) p1)),
                Q6_Vqf32_vmpy_VsfVsf(x1, Q6_V_vsplat_R((int32_t) (uint32_t) (p1 >> 32)))));
            acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(x0, Q6_V_vsplat_R((int32_t) (uint32_t) p2)),
                Q6_Vqf32_vmpy_VsfVsf(x1, Q6_V_vsplat_R((int32_t) (uint32_t) (p2 >> 32)))));
            acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(x0, Q6_V_vsplat_R((int32_t) (uint32_t) p3)),
                Q6_Vqf32_vmpy_VsfVsf(x1, Q6_V_vsplat_R((int32_t) (uint32_t) (p3 >> 32)))));
        }
#else
        for (uint32_t g = 0; g < n2; ++g) {
            const uint32_t   j  = g << 1;
            const HVX_Vector x0 = vtcm_bx[j + 0];
            const HVX_Vector x1 = vtcm_bx[j + 1];
            acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(x0, solve_tri_splat_u32_ptr(a0 + j + 0)),
                Q6_Vqf32_vmpy_VsfVsf(x1, solve_tri_splat_u32_ptr(a0 + j + 1))));
            acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(x0, solve_tri_splat_u32_ptr(a1 + j + 0)),
                Q6_Vqf32_vmpy_VsfVsf(x1, solve_tri_splat_u32_ptr(a1 + j + 1))));
            acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(x0, solve_tri_splat_u32_ptr(a2 + j + 0)),
                Q6_Vqf32_vmpy_VsfVsf(x1, solve_tri_splat_u32_ptr(a2 + j + 1))));
            acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(x0, solve_tri_splat_u32_ptr(a3 + j + 0)),
                Q6_Vqf32_vmpy_VsfVsf(x1, solve_tri_splat_u32_ptr(a3 + j + 1))));
        }
#endif

        const HVX_Vector x0 = solve_tri_sub_scale_qf(vtcm_bx[row + 0u], acc0, inv_bits + k0 + 0u);
        vtcm_bx[row + 0u]   = x0;
        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(x0, solve_tri_splat_u32_ptr(a1 + row + 0u)));
        acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vmpy_VsfVsf(x0, solve_tri_splat_u32_ptr(a2 + row + 0u)));
        acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_Vqf32_vmpy_VsfVsf(x0, solve_tri_splat_u32_ptr(a3 + row + 0u)));

        const HVX_Vector x1 = solve_tri_sub_scale_qf(vtcm_bx[row + 1u], acc1, inv_bits + k0 + 1u);
        vtcm_bx[row + 1u]   = x1;
        acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vmpy_VsfVsf(x1, solve_tri_splat_u32_ptr(a2 + row + 1u)));
        acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_Vqf32_vmpy_VsfVsf(x1, solve_tri_splat_u32_ptr(a3 + row + 1u)));

        const HVX_Vector x2 = solve_tri_sub_scale_qf(vtcm_bx[row + 2u], acc2, inv_bits + k0 + 2u);
        vtcm_bx[row + 2u]   = x2;
        acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_Vqf32_vmpy_VsfVsf(x2, solve_tri_splat_u32_ptr(a3 + row + 2u)));

        vtcm_bx[row + 3u] = solve_tri_sub_scale_qf(vtcm_bx[row + 3u], acc3, inv_bits + k0 + 3u);
    }

    for (; row < rlim; ++row) {
        const uint32_t * a_u32  = (const uint32_t *) (vtcm_a + (size_t) row * a_row_aligned);
        const HVX_Vector sum_qf = solve_tri_dot_row_qf4(a_u32, vtcm_bx, row);
        vtcm_bx[row] = solve_tri_sub_scale_qf(vtcm_bx[row], sum_qf, inv_bits + (row - rbase));
    }
}

static void __attribute__((noinline)) solve_tri_solve_full_f32(
    const uint8_t * restrict vtcm_a,
    HVX_Vector * restrict    vtcm_bx,
    size_t                   a_row_aligned,
    uint32_t                 n
) {
    uint32_t __attribute__((aligned(128))) diag_bits[32];
    uint32_t __attribute__((aligned(128))) inv_bits[32];

    for (uint32_t rbase = 0; rbase < n; rbase += 32u) {
        const uint32_t rcount   = MIN(32u, n - rbase);
        const uint32_t rlim     = rbase + rcount;
        uint32_t       non_unit = 0;
        uint32_t       extreme  = 0;

        #pragma clang loop vectorize(disable)
        for (uint32_t k = 0; k < rcount; ++k) {
            const uint32_t r   = rbase + k;
            const uint32_t d   = ((const uint32_t *) (vtcm_a + (size_t) r * a_row_aligned))[r];
            const uint32_t exp = (d >> 23) & 0xffu;
            diag_bits[k]       = d;
            non_unit          |= (d ^ 0x3f800000u);
            extreme           |= (exp < 8u) | (exp > 247u);
        }

        if (non_unit == 0u) {
            solve_tri_blk4_unit_f32(vtcm_a, vtcm_bx, a_row_aligned, rbase, rlim);
        } else {
            if (!extreme) {
                #pragma clang loop vectorize(disable)
                for (uint32_t k = rcount; k < 32u; ++k) {
                    diag_bits[k] = 0x3f800000u;
                }
                hvx_vmem(inv_bits) = solve_tri_vec_inv_f32(hvx_vmem(diag_bits));
            } else {
                #pragma clang loop vectorize(disable)
                for (uint32_t k = 0; k < rcount; ++k) {
                    float d;
                    float inv;
                    memcpy(&d, &diag_bits[k], sizeof(float));
                    inv = 1.0f / d;
                    memcpy(&inv_bits[k], &inv, sizeof(float));
                }
            }
            solve_tri_blk4_inv_f32(vtcm_a, vtcm_bx, inv_bits, a_row_aligned, rbase, rlim);
        }
    }
}

static void __attribute__((noinline)) solve_tri_solve_row_f32(
    const HVX_Vector * restrict a_row_vecs,
    HVX_Vector * restrict       vtcm_bx,
    uint32_t                    row
) {
    const uint32_t * restrict a_u32  = (const uint32_t *) a_row_vecs;
    const HVX_Vector          sum_qf = solve_tri_dot_row_qf4(a_u32, vtcm_bx, row);
    const uint32_t            d      = a_u32[row];

    if (d == 0x3f800000u) {
        vtcm_bx[row] = solve_tri_sub_qf(vtcm_bx[row], sum_qf);
        return;
    }

    float diag;
    memcpy(&diag, &d, sizeof(float));
    const float      neg_inv_diag = -1.0f / diag;
    const HVX_Vector neg_diff     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vsf(sum_qf, vtcm_bx[row]));
    vtcm_bx[row] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(neg_diff, hvx_vec_splat_f32(neg_inv_diag)));
}

static void solve_tri_col_chunk_a_full(
    dma_queue *               dma_q,
    struct htp_thread_trace * tr,
    const uint8_t *           vtcm_a,
    HVX_Vector *              vtcm_bx,
    dma_addr_t                B_batch,
    dma_addr_t                X_batch,
    uint32_t                  nb11,
    uint32_t                  dst_nb1,
    size_t                    a_row_aligned,
    uint32_t                  n,
    uint32_t                  col0,
    uint32_t                  coln,
    uint8_t                   b_f16,
    uint8_t                   x_f16,
    uint16_t                  trace_id
) {
    const size_t b_elem_size = b_f16 ? sizeof(__fp16) : sizeof(float);
    const size_t x_elem_size = x_f16 ? sizeof(__fp16) : sizeof(float);

    dma_queue_push(dma_q, dma_make_data(vtcm_bx, B_batch + (size_t) col0 * b_elem_size), VLEN, nb11, (size_t) coln * b_elem_size, n);
    dma_queue_pop(dma_q);

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, trace_id);
    if (b_f16) {
        solve_tri_widen_bx_f16(vtcm_bx, n);
    }
    solve_tri_solve_full_f32(vtcm_a, vtcm_bx, a_row_aligned, n);
    if (x_f16) {
        solve_tri_pack_bx_f16(vtcm_bx, n);
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, trace_id);

    dma_queue_push(dma_q, dma_make_data(X_batch + (size_t) col0 * x_elem_size, vtcm_bx), dst_nb1, VLEN, (size_t) coln * x_elem_size, n);
    dma_queue_pop(dma_q);
}

static void solve_tri_col_chunk_a_stream(
    dma_queue *               dma_q,
    struct htp_thread_trace * tr,
    uint8_t *                 vtcm_a_row,
    size_t                    a_row_aligned,
    uint8_t                   a_double_buf,
    HVX_Vector *              vtcm_bx,
    dma_addr_t                A_batch,
    dma_addr_t                B_batch,
    dma_addr_t                X_batch,
    uint32_t                  nb01,
    uint32_t                  nb11,
    uint32_t                  dst_nb1,
    uint32_t                  n,
    uint32_t                  col0,
    uint32_t                  coln,
    uint8_t                   a_f16,
    uint8_t                   b_f16,
    uint8_t                   x_f16,
    uint16_t                  trace_id
) {
    const size_t a_elem_size = a_f16 ? sizeof(__fp16) : sizeof(float);
    const size_t b_elem_size = b_f16 ? sizeof(__fp16) : sizeof(float);
    const size_t x_elem_size = x_f16 ? sizeof(__fp16) : sizeof(float);

    dma_queue_push(dma_q, dma_make_data(vtcm_bx, B_batch + (size_t) col0 * b_elem_size), VLEN, nb11, (size_t) coln * b_elem_size, n);
    dma_queue_pop(dma_q);

    if (b_f16) {
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, trace_id);
        solve_tri_widen_bx_f16(vtcm_bx, n);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, trace_id);
    }

    if (a_double_buf && n > 1u) {
        uint8_t * a_slots[2] = { vtcm_a_row, vtcm_a_row + a_row_aligned };
        dma_queue_push(dma_q, dma_make_data(a_slots[0], A_batch), a_elem_size, a_elem_size, a_elem_size, 1);

        for (uint32_t row = 0; row < n; ++row) {
            uint8_t * cur_a = a_slots[row & 1u];
            dma_queue_pop(dma_q);

            if (row + 1u < n) {
                const size_t next_bytes = (size_t) (row + 2u) * a_elem_size;
                dma_queue_push(dma_q, dma_make_data(a_slots[(row + 1u) & 1u], A_batch + (size_t) (row + 1u) * nb01),
                               next_bytes, next_bytes, next_bytes, 1);
            }

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, trace_id);
            if (a_f16) {
                solve_tri_widen_a_row_f16(cur_a, row + 1u);
            }
            solve_tri_solve_row_f32((const HVX_Vector *) cur_a, vtcm_bx, row);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, trace_id);
        }
    } else {
        for (uint32_t row = 0; row < n; ++row) {
            const size_t a_bytes = (size_t) (row + 1) * a_elem_size;
            dma_sync_read(dma_q, vtcm_a_row, A_batch + (size_t) row * nb01, a_bytes);

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, trace_id);
            if (a_f16) {
                solve_tri_widen_a_row_f16(vtcm_a_row, row + 1);
            }
            solve_tri_solve_row_f32((const HVX_Vector *) vtcm_a_row, vtcm_bx, row);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, trace_id);
        }
    }

    if (x_f16) {
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, trace_id);
        solve_tri_pack_bx_f16(vtcm_bx, n);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, trace_id);
    }

    dma_queue_push(dma_q, dma_make_data(X_batch + (size_t) col0 * x_elem_size, vtcm_bx), dst_nb1, VLEN, (size_t) coln * x_elem_size, n);
    dma_queue_pop(dma_q);
}

// Batch-level thread: each job is one full batch.
static void solve_tri_batch_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_solve_tri_context *             sctx    = (struct htp_solve_tri_context *) data;
    struct htp_ops_context *                   octx    = sctx->octx;
    const struct htp_solve_tri_kernel_params * kparams = sctx->kparams;

    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    const uint32_t n    = src0->ne[0];
    const uint32_t k    = src1->ne[0];
    const uint32_t ne02 = src0->ne[2];

    const uint32_t start_batch = sctx->job_start + sctx->jobs_per_hvx * ith;
    const uint32_t end_batch   = MIN(start_batch + sctx->jobs_per_hvx, sctx->job_start + sctx->total_jobs);
    if (start_batch >= end_batch) {
        return;
    }

    uint8_t *     vtcm_a        = sctx->vtcm_a + ith * sctx->a_bytes_per_hvx;
    HVX_Vector *  vtcm_bx       = (HVX_Vector *) (sctx->vtcm_bx + ith * sctx->bx_bytes_per_hvx);
    const size_t  a_row_aligned = sctx->a_row_aligned;
    const uint8_t a_f16         = sctx->a_f16;
    const uint8_t b_f16         = sctx->b_f16;
    const uint8_t x_f16         = sctx->x_f16;
    const size_t  a_row_bytes   = (size_t) n * (a_f16 ? sizeof(__fp16) : sizeof(float));

    dma_queue *               dma_q = th->dma_q;
    struct htp_thread_trace * tr    = th->trace;

    uint32_t i03 = fastdiv(start_batch, &kparams->div_ne02);
    uint32_t i02 = start_batch - i03 * ne02;

    for (uint32_t batch = start_batch; batch < end_batch; ++batch) {
        const dma_addr_t A_batch = src0->data + (size_t) i02 * src0->nb[2] + (size_t) i03 * src0->nb[3];
        const dma_addr_t B_batch = src1->data + (size_t) i02 * src1->nb[2] + (size_t) i03 * src1->nb[3];
        const dma_addr_t X_batch = dst->data  + (size_t) i02 * dst->nb[2]  + (size_t) i03 * dst->nb[3];

        if (sctx->a_full) {
            dma_queue_push(dma_q, dma_make_data(vtcm_a, A_batch), a_row_aligned, src0->nb[1], a_row_bytes, n);
            dma_queue_pop(dma_q);
            if (a_f16) {
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) batch);
                solve_tri_widen_a_full_f16(vtcm_a, a_row_aligned, n);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) batch);
            }

            if (sctx->bx_double_buf && k > VLEN_FP32) {
                const size_t   b_elem_size = b_f16 ? sizeof(__fp16) : sizeof(float);
                const size_t   x_elem_size = x_f16 ? sizeof(__fp16) : sizeof(float);
                const uint32_t n_chunks    = (k + VLEN_FP32 - 1u) / VLEN_FP32;
                HVX_Vector *   bx_slots[2] = { vtcm_bx, vtcm_bx + n };

                dma_queue_push(dma_q, dma_make_data(bx_slots[0], B_batch), VLEN, src1->nb[1], (size_t) VLEN_FP32 * b_elem_size, n);

                for (uint32_t c = 0; c < n_chunks; ++c) {
                    const uint32_t col0 = c * VLEN_FP32;
                    const uint32_t coln = MIN(VLEN_FP32, k - col0);
                    HVX_Vector *   cur  = bx_slots[c & 1u];

                    dma_queue_pop(dma_q);
                    if (c == 0u && n_chunks > 1u) {
                        const uint32_t n1 = MIN(VLEN_FP32, k - VLEN_FP32);
                        dma_queue_push(dma_q, dma_make_data(bx_slots[1], B_batch + (size_t) VLEN_FP32 * b_elem_size),
                                       VLEN, src1->nb[1], (size_t) n1 * b_elem_size, n);
                    }

                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) batch);
                    if (b_f16) {
                        solve_tri_widen_bx_f16(cur, n);
                    }
                    solve_tri_solve_full_f32(vtcm_a, cur, a_row_aligned, n);
                    if (x_f16) {
                        solve_tri_pack_bx_f16(cur, n);
                    }
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) batch);

                    if (c > 0u) {
                        dma_queue_pop(dma_q);
                        if (c + 1u < n_chunks) {
                            const uint32_t nc0 = (c + 1u) * VLEN_FP32;
                            const uint32_t ncn = MIN(VLEN_FP32, k - nc0);
                            dma_queue_push(dma_q, dma_make_data(bx_slots[(c + 1u) & 1u], B_batch + (size_t) nc0 * b_elem_size),
                                           VLEN, src1->nb[1], (size_t) ncn * b_elem_size, n);
                        }
                    }

                    dma_queue_push(dma_q, dma_make_data(X_batch + (size_t) col0 * x_elem_size, cur),
                                   dst->nb[1], VLEN, (size_t) coln * x_elem_size, n);
                }

                dma_queue_pop(dma_q);
            } else {
                for (uint32_t col0 = 0; col0 < k; col0 += VLEN_FP32) {
                    const uint32_t coln = MIN(VLEN_FP32, k - col0);
                    solve_tri_col_chunk_a_full(dma_q, tr, vtcm_a, vtcm_bx, B_batch, X_batch,
                                               src1->nb[1], dst->nb[1], a_row_aligned, n, col0, coln, b_f16, x_f16, (uint16_t) batch);
                }
            }
        } else {
            for (uint32_t col0 = 0; col0 < k; col0 += VLEN_FP32) {
                const uint32_t coln = MIN(VLEN_FP32, k - col0);
                solve_tri_col_chunk_a_stream(dma_q, tr, vtcm_a, a_row_aligned, sctx->a_double_buf, vtcm_bx, A_batch, B_batch, X_batch,
                                             src0->nb[1], src1->nb[1], dst->nb[1], n, col0, coln, a_f16, b_f16, x_f16, (uint16_t) batch);
            }
        }
        if (++i02 == ne02) {
            i02 = 0;
            ++i03;
        }
    }

    FARF(HIGH, "solve-tri-batch %d/%d: A=(%ux%u) B=(%ux%u) batch %u:%u\n",
         ith, nth, n, n, k, n, start_batch, end_batch);
}

// Chunk-level thread: each job is one (batch, col_chunk) pair.
static void solve_tri_chunk_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_solve_tri_context *             sctx    = (struct htp_solve_tri_context *) data;
    struct htp_ops_context *                   octx    = sctx->octx;
    const struct htp_solve_tri_kernel_params * kparams = sctx->kparams;

    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    const uint32_t n    = src0->ne[0];
    const uint32_t k    = src1->ne[0];
    const uint32_t ne02 = src0->ne[2];

    const uint32_t start_job = sctx->job_start + sctx->jobs_per_hvx * ith;
    const uint32_t end_job   = MIN(start_job + sctx->jobs_per_hvx, sctx->job_start + sctx->total_jobs);
    if (start_job >= end_job) {
        return;
    }

    uint8_t *     vtcm_a        = sctx->vtcm_a + ith * sctx->a_bytes_per_hvx;
    HVX_Vector *  vtcm_bx       = (HVX_Vector *) (sctx->vtcm_bx + ith * sctx->bx_bytes_per_hvx);
    const size_t  a_row_aligned = sctx->a_row_aligned;
    const uint8_t a_f16         = sctx->a_f16;
    const uint8_t b_f16         = sctx->b_f16;
    const uint8_t x_f16         = sctx->x_f16;
    const size_t  a_row_bytes   = (size_t) n * (a_f16 ? sizeof(__fp16) : sizeof(float));

    dma_queue *               dma_q      = th->dma_q;
    struct htp_thread_trace * tr         = th->trace;
    uint32_t                  last_batch = UINT32_MAX;

    uint32_t batch = fastdiv(start_job, &kparams->div_k_chunks);
    uint32_t chunk = start_job - batch * sctx->k_chunks;
    uint32_t i03   = fastdiv(batch, &kparams->div_ne02);
    uint32_t i02   = batch - i03 * ne02;

    for (uint32_t job = start_job; job < end_job; ++job) {
        const dma_addr_t A_batch = src0->data + (size_t) i02 * src0->nb[2] + (size_t) i03 * src0->nb[3];
        const dma_addr_t B_batch = src1->data + (size_t) i02 * src1->nb[2] + (size_t) i03 * src1->nb[3];
        const dma_addr_t X_batch = dst->data  + (size_t) i02 * dst->nb[2]  + (size_t) i03 * dst->nb[3];

        const uint32_t col0 = chunk * sctx->col_block;
        const uint32_t coln = MIN(sctx->col_block, k - col0);

        if (sctx->a_full) {
            if (batch != last_batch) {
                dma_queue_push(dma_q, dma_make_data(vtcm_a, A_batch), a_row_aligned, src0->nb[1], a_row_bytes, n);
                dma_queue_pop(dma_q);
                if (a_f16) {
                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) job);
                    solve_tri_widen_a_full_f16(vtcm_a, a_row_aligned, n);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) job);
                }
                last_batch = batch;
            }
            solve_tri_col_chunk_a_full(dma_q, tr, vtcm_a, vtcm_bx, B_batch, X_batch,
                                       src1->nb[1], dst->nb[1], a_row_aligned, n, col0, coln, b_f16, x_f16, (uint16_t) job);
        } else {
            solve_tri_col_chunk_a_stream(dma_q, tr, vtcm_a, a_row_aligned, sctx->a_double_buf, vtcm_bx, A_batch, B_batch, X_batch,
                                         src0->nb[1], src1->nb[1], dst->nb[1], n, col0, coln, a_f16, b_f16, x_f16, (uint16_t) job);
        }

        if (++chunk == sctx->k_chunks) {
            chunk = 0;
            ++batch;
            if (++i02 == ne02) {
                i02 = 0;
                ++i03;
            }
        }
    }

    FARF(HIGH, "solve-tri-chunk %d/%d: A=(%ux%u) B=(%ux%u) jobs %u:%u\n",
         ith, nth, n, n, k, n, start_job, end_job);
}

int op_solve_tri(struct htp_ops_context * octx) {
    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * dst  = octx->dst;

    const struct htp_solve_tri_kernel_params * kparams =
        (const struct htp_solve_tri_kernel_params *) octx->kernel_params;

    const uint32_t col_block     = kparams->col_block;
    const uint32_t k_chunks      = kparams->k_chunks;
    const uint32_t total_batches = kparams->total_batches;
    const bool     batched       = (kparams->flags & HTP_SOLVE_TRI_FLAG_BATCHED) != 0;
    const uint32_t a_full        = (kparams->flags & HTP_SOLVE_TRI_FLAG_A_FULL) ? 1 : 0;
    const uint8_t  a_f16         = (src0->type == HTP_TYPE_F16) ? 1 : 0;
    const uint8_t  b_f16         = (src1->type == HTP_TYPE_F16) ? 1 : 0;
    const uint8_t  x_f16         = (dst->type  == HTP_TYPE_F16) ? 1 : 0;

    FARF(HIGH, "solve-tri: (%ux%ux%ux%u) x (%ux%ux%ux%u) -> (%ux%ux%ux%u) : batched %d\n",
         src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
         src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
         dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3], batched);

    uint32_t job_start = 0;
    uint32_t njobs     = batched ? total_batches : kparams->total_jobs;

    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            njobs, 1,
            octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        job_start = range.start;
        njobs     = range.count;
    }

    if (njobs == 0) {
        return HTP_STATUS_OK;
    }

    if (!htp_ops_context_set_n_hvx(octx, MIN(kparams->n_hvx, njobs))) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t n_hvx = octx->n_hvx;

    struct htp_solve_tri_vtcm_layout layout;
    htp_solve_tri_vtcm_layout_build(&layout, src0->ne[0], a_full, n_hvx);
    if (octx->ctx->vtcm_size < layout.total_bytes) {
        FARF(ERROR, "solve-tri: VTCM size %zu is too small, needed %zu\n", octx->ctx->vtcm_size, layout.total_bytes);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * vtcm_base        = octx->ctx->vtcm_base;
    size_t    a_bytes_per_hvx  = layout.a_bytes_per_hvx;
    size_t    bx_bytes_per_hvx = layout.bx_bytes_per_hvx;
    size_t    off_bx           = layout.off_bx;
    uint8_t   bx_double_buf    = 0;
    uint8_t   a_double_buf     = 0;

    if (a_full && batched && src1->ne[0] > VLEN_FP32) {
        const size_t extra_bx = (size_t) n_hvx * layout.bx_bytes_per_hvx;
        if (octx->ctx->vtcm_size >= layout.total_bytes + extra_bx) {
            bx_bytes_per_hvx = 2u * layout.bx_bytes_per_hvx;
            bx_double_buf    = 1;
        }
    } else if (!a_full) {
        const size_t extra_a = (size_t) n_hvx * layout.a_row_aligned;
        if (octx->ctx->vtcm_size >= layout.total_bytes + extra_a) {
            a_bytes_per_hvx = 2u * layout.a_row_aligned;
            off_bx          = hex_round_up(layout.off_a + (size_t) n_hvx * a_bytes_per_hvx, 128);
            if (off_bx + (size_t) n_hvx * bx_bytes_per_hvx <= octx->ctx->vtcm_size) {
                a_double_buf = 1;
            } else {
                a_bytes_per_hvx = layout.a_bytes_per_hvx;
                off_bx          = layout.off_bx;
            }
        }
    }

    struct htp_solve_tri_context sctx = {
        .octx             = octx,
        .kparams          = kparams,
        .vtcm_a           = VTCM_LAYOUT_PTR(uint8_t, vtcm_base, layout.off_a),
        .vtcm_bx          = VTCM_LAYOUT_PTR(uint8_t, vtcm_base, off_bx),
        .a_row_aligned    = layout.a_row_aligned,
        .a_bytes_per_hvx  = a_bytes_per_hvx,
        .bx_bytes_per_hvx = bx_bytes_per_hvx,
        .jobs_per_hvx     = fastdiv(njobs + n_hvx - 1, &octx->n_hvx_div),
        .total_jobs       = njobs,
        .job_start        = job_start,
        .k_chunks         = k_chunks,
        .col_block        = col_block,
        .a_full           = a_full,
        .a_f16            = a_f16,
        .b_f16            = b_f16,
        .x_f16            = x_f16,
        .bx_double_buf    = bx_double_buf,
        .a_double_buf     = a_double_buf,
    };

    work_queue_func_t worker = batched ? solve_tri_batch_thread : solve_tri_chunk_thread;
    work_queue_run(octx->ctx->hvx_queue, worker, &sctx, n_hvx);

    return HTP_STATUS_OK;
}
