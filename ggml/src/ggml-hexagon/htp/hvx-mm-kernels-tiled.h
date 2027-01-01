// Compact 64-byte tiled activation per 32-element K-tile (2 tiles = 128B HVX vector).
// Q8_0: scale_pair = (d_a << 16) | d_a, aux0 = -8 * sum(a), aux1 = -32 * sum(a[0..15]), aux2 = -32 * sum(a[16..31]).
// Q8_1: scale_pair = (sum(a) << 16) | 1.0 (FP16, interleaved for single Wsf_vmpy with [scale_w, offset_w]), aux0 = d_a (FP32), aux1 = -sum(a) (int32).
// Q8_1_s16 (Q2_K): scale_pair = (sum_hi16 << 16) | sum_lo16, aux0 = (d_a << 16) | d_a.
typedef struct {
    uint32_t a[8];
    uint32_t scale_pair;
    int32_t  aux0;
    int32_t  aux1;
    int32_t  aux2;
    uint32_t pad[4];
} __attribute__((aligned(64))) hvx_tiled_q8_tile_t;

#define HTP_MM_TILED_Q8_CHUNK 32u

static const uint32_t __attribute__((aligned(128))) hvx_q8_meta_lane_id[32] = {
    0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7,
    0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7,
};

static inline void hvx_tiled_q8_stage_l1d(hvx_tiled_q8_tile_t * restrict l1d, const uint8_t * restrict vy, uint32_t k0, uint32_t cnt) {
    const uint32_t n_vecs = (cnt + 1u) >> 1;
    HVX_Vector * restrict dst = (HVX_Vector *) l1d;
    const HVX_Vector * restrict src = ((const HVX_Vector *) vy) + (k0 >> 1);
    for (uint32_t v = 0; v < n_vecs; ++v) {
        dst[v] = src[v];
    }
}

static inline void hvx_tiled_q8_stage_l1d_compact(hvx_tiled_q8_tile_t * restrict l1d, const uint8_t * restrict vy, uint32_t k0, uint32_t cnt) {
    const uint32_t n_vecs = (cnt + 1u) >> 1;
    HVX_Vector * restrict dst = (HVX_Vector *) l1d;
    const HVX_Vector * restrict src = ((const HVX_Vector *) vy) + (k0 >> 1);
    #pragma clang loop unroll(disable)
    for (uint32_t v = 0; v < n_vecs; ++v) {
        dst[v] = src[v];
    }
}

static inline HVX_Vector hvx_tiled_f16_to_qf32_lo(HVX_Vector v_hf, HVX_Vector v_one_hf) {
    return Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_hf), v_one_hf));
}

static inline HVX_Vector hvx_tiled_f16_shuff_to_f32_lo(HVX_Vector v_hf, HVX_Vector v_one_hf) {
#if __HVX_ARCH__ >= 79
    return Q6_V_lo_W(Q6_Wsf_vmpy_VhfVhf(v_hf, v_one_hf));
#else
    (void) v_one_hf;
    return Q6_V_lo_W(hvx_vec_f16_to_f32_shuff(v_hf));
#endif
}

static inline void hvx_tiled_q8_0_pack_4tiles(uint8_t * restrict y_block, HVX_Vector vx_i8, HVX_Vector vd01_hf, HVX_Vector vd23_hf) {
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector ones = Q6_Vb_vsplat_R(1);
    const HVX_Vector v_id = *(const HVX_Vector *) hvx_q8_meta_lane_id;

    HVX_Vector vs16 = Q6_Vw_vrmpy_VbVb(vx_i8, ones);
    vs16 = Q6_Vw_vadd_VwVw(vs16, Q6_V_vror_VR(vs16, 4));
    vs16 = Q6_Vw_vadd_VwVw(vs16, Q6_V_vror_VR(vs16, 8));
    HVX_Vector vs32   = Q6_Vw_vadd_VwVw(vs16, Q6_V_vror_VR(vs16, 16));
    HVX_Vector vneg8  = Q6_Vw_vsub_VwVw(zero, Q6_Vw_vasl_VwR(vs32, 3));
    HVX_Vector vneg32 = Q6_Vw_vsub_VwVw(zero, Q6_Vw_vasl_VwR(vs16, 5));

    HVX_Vector v_m = Q6_V_lo_W(Q6_W_vdeal_VVR(vd23_hf, vd01_hf, -32));
    v_m = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(v_id, Q6_V_vsplat_R(1)), Q6_V_vror_VR(vneg8, 124), v_m);
    v_m = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(v_id, Q6_V_vsplat_R(2)), Q6_V_vror_VR(vneg32, 120), v_m);
    v_m = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(v_id, Q6_V_vsplat_R(3)), Q6_V_vror_VR(vneg32, 4), v_m);

    HVX_VectorPair p = Q6_W_vshuff_VVR(v_m, vx_i8, -32);
    HVX_Vector * restrict dst = (HVX_Vector *) y_block;
    dst[0] = Q6_V_lo_W(p);
    dst[1] = Q6_V_hi_W(p);
}

// word0, word1, word2: words 8b of the meta data (scale_pair, aux0, aux1) of tile b
static inline void hvx_tiled_q8_1_pack_4tiles_ex(uint8_t * restrict y_block, HVX_Vector vx_i8, HVX_Vector v_word0, HVX_Vector v_word1, HVX_Vector v_word2) {
    const HVX_Vector v_id = *(const HVX_Vector *) hvx_q8_meta_lane_id;
    HVX_Vector v_m = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(v_id, Q6_V_vzero()), v_word0, Q6_V_vror_VR(v_word1, 124));
    v_m = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(v_id, Q6_V_vsplat_R(2)), Q6_V_vror_VR(v_word2, 120), v_m);

    HVX_VectorPair p = Q6_W_vshuff_VVR(v_m, vx_i8, -32);
    HVX_Vector * restrict dst = (HVX_Vector *) y_block;
    dst[0] = Q6_V_lo_W(p);
    dst[1] = Q6_V_hi_W(p);
}

// word0 and word1: words 8b of the meta data (scale_pair and aux0) of tile b
static inline void hvx_tiled_q8_1_pack_4tiles(uint8_t * restrict y_block, HVX_Vector vx_i8, HVX_Vector v_word0, HVX_Vector v_word1) {
    const HVX_Vector v_id = *(const HVX_Vector *) hvx_q8_meta_lane_id;
    const HVX_Vector v_m  = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(v_id, Q6_V_vzero()), v_word0, Q6_V_vror_VR(v_word1, 124));

    HVX_VectorPair p = Q6_W_vshuff_VVR(v_m, vx_i8, -32);
    HVX_Vector * restrict dst = (HVX_Vector *) y_block;
    dst[0] = Q6_V_lo_W(p);
    dst[1] = Q6_V_hi_W(p);
}

// Multiply interleaved [even_i, odd_i] FP16 pairs into F32: lo[i] = a[2i]*b[2i], hi[i] = a[2i+1]*b[2i+1]
static inline HVX_VectorPair hvx_tiled_mul_f16_pair_to_f32(HVX_Vector a, HVX_Vector b) {
#if __HVX_ARCH__ >= 79
    return Q6_Wsf_vmpy_VhfVhf(a, b);
#else
    HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(a, b);
    return Q6_W_vcombine_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p)));
#endif
}

// Dynamic quantizers that produce tiled activations

// Quantize 4 blocks of 32 F32 values with the scales d = vmax / 127 and return them packed.
// The scales are computed in F32: in FP16 a block above 65504 overflows and one below 127 * 2^-16 loses its scale.
static inline HVX_Vector hvx_tiled_q8_quantize_4x32(const HVX_Vector vx[4], const HVX_Vector vmax[4], HVX_Vector vd[4]) {
    const HVX_Vector v_inv127 = hvx_vec_splat_f32(1.0f / 127.0f);
    const HVX_Vector v_127    = hvx_vec_splat_f32(127.0f);
    const HVX_Vector v_tiny   = hvx_vec_splat_f32(1e-30f); // all-zero blocks

    // one inverse for the 4 maxima: words { max0, max1, max2, max3 }
    const HVX_Vector vm01 = Q6_V_lo_W(Q6_W_vshuff_VVR(vmax[1], vmax[0], -4));
    const HVX_Vector vm23 = Q6_V_lo_W(Q6_W_vshuff_VVR(vmax[3], vmax[2], -4));
    const HVX_Vector vm   = Q6_V_lo_W(Q6_W_vshuff_VVR(vm23, vm01, -8));
    const HVX_Vector vinv = hvx_vec_mul_f32_f32(hvx_vec_inverse_f32(Q6_Vsf_vmax_VsfVsf(vm, v_tiny)), v_127);

    const HVX_Vector vq0 = Q6_Vqf32_vmpy_VsfVsf(vx[0], hvx_vec_repl4(vinv));
    const HVX_Vector vq1 = Q6_Vqf32_vmpy_VsfVsf(vx[1], hvx_vec_repl4(Q6_V_vror_VR(vinv, 4)));
    const HVX_Vector vq2 = Q6_Vqf32_vmpy_VsfVsf(vx[2], hvx_vec_repl4(Q6_V_vror_VR(vinv, 8)));
    const HVX_Vector vq3 = Q6_Vqf32_vmpy_VsfVsf(vx[3], hvx_vec_repl4(Q6_V_vror_VR(vinv, 12)));

    const HVX_Vector vq01_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vq1, vq0)));
    const HVX_Vector vq23_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vq3, vq2)));

    vd[0] = hvx_vec_mul_f32_f32(vmax[0], v_inv127);
    vd[1] = hvx_vec_mul_f32_f32(vmax[1], v_inv127);
    vd[2] = hvx_vec_mul_f32_f32(vmax[2], v_inv127);
    vd[3] = hvx_vec_mul_f32_f32(vmax[3], v_inv127);

    return Q6_Vb_vpack_VhVh_sat(hvx_vec_i16_from_hf_rnd_sat(vq23_hf), hvx_vec_i16_from_hf_rnd_sat(vq01_hf));
}

static inline void hvx_tiled_q8_block_max(const HVX_Vector vx[4], HVX_Vector vmax[4]) {
    vmax[0] = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[0]));
    vmax[1] = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[1]));
    vmax[2] = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[2]));
    vmax[3] = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[3]));
}

static inline void hvx_tiled_q8_0_quantize_block(const HVX_Vector vx[4], uint8_t * restrict y_block) {
    HVX_Vector vmax[4], vd[4];
    hvx_tiled_q8_block_max(vx, vmax);
    const HVX_Vector vx_i8 = hvx_tiled_q8_quantize_4x32(vx, vmax, vd);

    hvx_tiled_q8_0_pack_4tiles(y_block, vx_i8, hvx_vec_f32_to_f16_clamped(vd[0], vd[1]), hvx_vec_f32_to_f16_clamped(vd[2], vd[3]));
}

static inline void hvx_tiled_q8_1_quantize_block(const HVX_Vector vx[4], uint8_t * restrict y_block) {
    HVX_Vector vmax[4], vd[4];
    hvx_tiled_q8_block_max(vx, vmax);
    const HVX_Vector vx_i8 = hvx_tiled_q8_quantize_4x32(vx, vmax, vd);

    HVX_Vector v_sums = Q6_Vw_vrmpy_VbVb(vx_i8, Q6_Vb_vsplat_R(1));
    v_sums = Q6_Vw_vadd_VwVw(v_sums, Q6_V_vror_VR(v_sums, 4));
    v_sums = Q6_Vw_vadd_VwVw(v_sums, Q6_V_vror_VR(v_sums, 8));
    v_sums = Q6_Vw_vadd_VwVw(v_sums, Q6_V_vror_VR(v_sums, 16)); // word 8b: sum of block b

    // FP16 pairs { 1.0, sum }
    const HVX_Vector v_sums_sf = Q6_Vsf_equals_Vw(v_sums);
    const HVX_Vector v_word0   = hvx_vec_f32_to_f16_shuff(hvx_vec_splat_f32(1.0f), v_sums_sf);

    const HVX_Vector v_d01     = Q6_V_lo_W(Q6_W_vshuff_VVR(vd[1], vd[0], -32));
    const HVX_Vector v_d23     = Q6_V_lo_W(Q6_W_vshuff_VVR(vd[3], vd[2], -32));
    const HVX_Vector v_word1   = Q6_V_lo_W(Q6_W_vshuff_VVR(v_d23, v_d01, -64)); // word 8b: d of block b
    const HVX_Vector v_neg_sum = Q6_Vw_vsub_VwVw(Q6_V_vzero(), v_sums);         // word 8b: -sum(a) for exact int32 Q2_0 offset

    hvx_tiled_q8_1_pack_4tiles_ex(y_block, vx_i8, v_word0, v_word1, v_neg_sum);
}

// v_max: abs max of the 256-element super-block
static inline void hvx_tiled_q8_1_s16_quantize_block(const HVX_Vector vx[4], HVX_Vector v_max, uint8_t * restrict y_block) {
    const HVX_Vector vmax[4] = { v_max, v_max, v_max, v_max };
    HVX_Vector vd[4];
    const HVX_Vector vx_i8 = hvx_tiled_q8_quantize_4x32(vx, vmax, vd);

    HVX_Vector v_sums = Q6_Vw_vrmpy_VbVb(vx_i8, Q6_Vb_vsplat_R(1));
    v_sums = Q6_Vw_vadd_VwVw(v_sums, Q6_V_vror_VR(v_sums, 4));
    v_sums = Q6_Vw_vadd_VwVw(v_sums, Q6_V_vror_VR(v_sums, 8));

    // word 8b: sums of k 0..15 and k 16..31 of block b
    const HVX_Vector v_s16 = Q6_Vh_vshuffe_VhVh(Q6_V_vror_VR(v_sums, 16), v_sums);
    hvx_tiled_q8_1_pack_4tiles(y_block, vx_i8, v_s16, hvx_vec_f32_to_f16_clamped(vd[0], vd[0]));
}

static inline void quantize_block_f32_q8_1_tiled(const float * restrict x, uint8_t * restrict y_block) {
    assert((unsigned long) x % 128 == 0);
    assert((unsigned long) y_block % 128 == 0);

    hvx_tiled_q8_1_quantize_block((const HVX_Vector *) x, y_block);
}

static inline void quantize_block_f32_q8_1_s16_tiled(const float * restrict x, uint8_t * restrict y_block, const float * restrict x_sb) {
    assert((unsigned long) x % 128 == 0);
    assert((unsigned long) y_block % 128 == 0);

    const HVX_Vector * vsb = (const HVX_Vector *) x_sb;
    HVX_Vector vm = hvx_vec_abs_f32(vsb[0]);
    for (int i = 1; i < 8; i++) {
        vm = Q6_Vsf_vmax_VsfVsf(vm, hvx_vec_abs_f32(vsb[i]));
    }
    hvx_tiled_q8_1_s16_quantize_block((const HVX_Vector *) x, hvx_vec_reduce_max_f32(vm), y_block);
}

static inline void quantize_block_f32_q8_0_tiled(const float * restrict x, uint8_t * restrict y_block) {
    assert((unsigned long) x % 128 == 0);
    assert((unsigned long) y_block % 128 == 0);

    hvx_tiled_q8_0_quantize_block((const HVX_Vector *) x, y_block);
}

static void quantize_row_f32_q8_0_tiled(float * restrict x, uint8_t * restrict y, uint32_t k) {
    assert(k % 32 == 0);
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (k + qk - 1) / qk;

    for (uint32_t i = 0; i < nb; i++) {
        uint8_t * restrict y_block = y + i * 4 * HTP_MM_ACT_TILE_SIZE_Q8_0;
        quantize_block_f32_q8_0_tiled(x + i * qk, y_block);
    }
}

static void quantize_row_f32_q8_1_tiled(float * restrict x, uint8_t * restrict y, uint32_t k) {
    assert(k % 32 == 0);
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (k + qk - 1) / qk;

    for (uint32_t i = 0; i < nb; i++) {
        uint8_t * restrict y_block = y + i * 4 * HTP_MM_ACT_TILE_SIZE_Q8_1;
        quantize_block_f32_q8_1_tiled(x + i * qk, y_block);
    }
}

static void quantize_row_f32_q8_1_s16_tiled(float * restrict x, uint8_t * restrict y, uint32_t k) {
    assert(k % 32 == 0);
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (k + qk - 1) / qk;

    for (uint32_t i = 0; i < nb; i++) {
        uint8_t * restrict y_block = y + i * 4 * HTP_MM_ACT_TILE_SIZE_Q8_1;
        quantize_block_f32_q8_1_s16_tiled(x + i * qk, y_block, x + (i & ~1u) * qk);  // k % 256 == 0 for Q2_K
    }
}

static inline void hvx_tiled_widen_block_f16(const __fp16 * restrict x, HVX_Vector vx[4]) {
    assert((unsigned long) x % 128 == 0);

    const HVX_VectorPair p01 = hvx_vec_f16_to_f32(((const HVX_Vector *) x)[0]);
    const HVX_VectorPair p23 = hvx_vec_f16_to_f32(((const HVX_Vector *) x)[1]);
    vx[0] = Q6_V_lo_W(p01);
    vx[1] = Q6_V_hi_W(p01);
    vx[2] = Q6_V_lo_W(p23);
    vx[3] = Q6_V_hi_W(p23);
}

static inline void quantize_block_f16_q8_1_tiled(const __fp16 * restrict x, uint8_t * restrict y_block) {
    assert((unsigned long) y_block % 128 == 0);

    HVX_Vector vx[4];
    hvx_tiled_widen_block_f16(x, vx);
    hvx_tiled_q8_1_quantize_block(vx, y_block);
}

static inline void quantize_block_f16_q8_1_s16_tiled(const __fp16 * restrict x, uint8_t * restrict y_block, const __fp16 * restrict x_sb) {
    assert((unsigned long) y_block % 128 == 0);

    const HVX_Vector * vsb = (const HVX_Vector *) x_sb;
    HVX_Vector vm = hvx_vec_abs_f16(vsb[0]);
    for (int i = 1; i < 4; i++) {
        vm = Q6_Vhf_vmax_VhfVhf(vm, hvx_vec_abs_f16(vsb[i]));
    }

    HVX_Vector vx[4];
    hvx_tiled_widen_block_f16(x, vx);
    hvx_tiled_q8_1_s16_quantize_block(vx, Q6_V_lo_W(hvx_vec_f16_to_f32(hvx_vec_reduce_max_f16(vm))), y_block);
}

static inline void quantize_block_f16_q8_0_tiled(const __fp16 * restrict x, uint8_t * restrict y_block) {
    assert((unsigned long) y_block % 128 == 0);

    HVX_Vector vx[4];
    hvx_tiled_widen_block_f16(x, vx);
    hvx_tiled_q8_0_quantize_block(vx, y_block);
}

static void quantize_row_f16_q8_0_tiled(const __fp16 * restrict x, uint8_t * restrict y, uint32_t k) {
    assert(k % 32 == 0);
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (k + qk - 1) / qk;

    for (uint32_t i = 0; i < nb; i++) {
        uint8_t * restrict y_block = y + i * 4 * HTP_MM_ACT_TILE_SIZE_Q8_0;
        quantize_block_f16_q8_0_tiled(x + i * qk, y_block);
    }
}

static void quantize_row_f16_q8_1_tiled(const __fp16 * restrict x, uint8_t * restrict y, uint32_t k) {
    assert(k % 32 == 0);
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (k + qk - 1) / qk;

    for (uint32_t i = 0; i < nb; i++) {
        uint8_t * restrict y_block = y + i * 4 * HTP_MM_ACT_TILE_SIZE_Q8_1;
        quantize_block_f16_q8_1_tiled(x + i * qk, y_block);
    }
}

static void quantize_row_f16_q8_1_s16_tiled(const __fp16 * restrict x, uint8_t * restrict y, uint32_t k) {
    assert(k % 32 == 0);
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (k + qk - 1) / qk;

    for (uint32_t i = 0; i < nb; i++) {
        uint8_t * restrict y_block = y + i * 4 * HTP_MM_ACT_TILE_SIZE_Q8_1;
        quantize_block_f16_q8_1_s16_tiled(x + i * qk, y_block, x + (i & ~1u) * qk);  // k % 256 == 0 for Q2_K
    }
}

static inline void quantize_block_f32_f16_tiled(const float * restrict x, uint8_t * restrict y_block) {
    assert((unsigned long) x % 128 == 0);
    assert((unsigned long) y_block % 128 == 0);

    const HVX_Vector * vx = (const HVX_Vector *) x;
    HVX_Vector * restrict dst = (HVX_Vector *) y_block;

    dst[0] = hvx_vec_f32_to_f16(vx[0], vx[1]);
    dst[1] = hvx_vec_f32_to_f16(vx[2], vx[3]);
}

static inline void quantize_block_f16_f16_tiled(const __fp16 * restrict x, uint8_t * restrict y_block) {
    assert((unsigned long) x % 128 == 0);
    assert((unsigned long) y_block % 128 == 0);

    const HVX_Vector * vx = (const HVX_Vector *) x;
    HVX_Vector * restrict dst = (HVX_Vector *) y_block;

    dst[0] = vx[0];
    dst[1] = vx[1];
}

static void quantize_row_f32_f16_tiled(const float * restrict x, uint8_t * restrict y, uint32_t k) {
    assert(k % 32 == 0);
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (k + qk - 1) / qk;

    for (uint32_t i = 0; i < nb; i++) {
        uint8_t * restrict y_block = y + i * 4 * HTP_MM_ACT_TILE_SIZE_F16;
        quantize_block_f32_f16_tiled(x + i * qk, y_block);
    }
}

static void quantize_row_f16_f16_tiled(const __fp16 * restrict x, uint8_t * restrict y, uint32_t k) {
    assert(k % 32 == 0);
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (k + qk - 1) / qk;

    for (uint32_t i = 0; i < nb; i++) {
        uint8_t * restrict y_block = y + i * 4 * HTP_MM_ACT_TILE_SIZE_F16;
        quantize_block_f16_f16_tiled(x + i * qk, y_block);
    }
}

// Dot kernels & helpers that consume compact L1D-staged tiled activations

static inline void unpack_q6_k_tile_u6(
    const HVX_Vector * restrict vptr,
    HVX_Vector mask_0f,
    HVX_Vector mask_30,
    HVX_Vector w[8]
) {
    HVX_Vector ql0 = vptr[0], ql1 = vptr[1], ql2 = vptr[2], ql3 = vptr[3];
    HVX_Vector qh0 = vptr[4], qh1 = vptr[5];
    w[0] = Q6_V_vor_VV(Q6_V_vand_VV(ql0, mask_0f), Q6_V_vand_VV(Q6_Vh_vasl_VhR(qh0, 4), mask_30));
    w[1] = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(ql0, 4),   Q6_V_vand_VV(Q6_Vh_vasl_VhR(qh0, 2), mask_30));
    w[2] = Q6_V_vor_VV(Q6_V_vand_VV(ql1, mask_0f), Q6_V_vand_VV(qh0, mask_30));
    w[3] = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(ql1, 4),   Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh0, 2), mask_30));
    w[4] = Q6_V_vor_VV(Q6_V_vand_VV(ql2, mask_0f), Q6_V_vand_VV(Q6_Vh_vasl_VhR(qh1, 4), mask_30));
    w[5] = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(ql2, 4),   Q6_V_vand_VV(Q6_Vh_vasl_VhR(qh1, 2), mask_30));
    w[6] = Q6_V_vor_VV(Q6_V_vand_VV(ql3, mask_0f), Q6_V_vand_VV(qh1, mask_30));
    w[7] = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(ql3, 4),   Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh1, 2), mask_30));
}

// Zero-predicate 2-bucket binary dot: even bit planes have weight 1 (<< 1 at end), odd bit planes have weight 2.
static inline HVX_Vector accum_q1_0_32x1(
    HVX_Vector v_plane,
    const uint32_t * restrict act,
    int32_t neg_sum_a,
    HVX_Vector mask_01,
    HVX_Vector mask_02
) {
    HVX_Vector v_sum_e = Q6_V_vzero();
    HVX_Vector v_sum_o = Q6_V_vsplat_R(neg_sum_a);

    const HVX_Vector p0 = v_plane;
    const HVX_Vector p1 = Q6_Vub_vlsr_VubR(v_plane, 2);
    const HVX_Vector p2 = Q6_Vub_vlsr_VubR(v_plane, 4);
    const HVX_Vector p3 = Q6_Vub_vlsr_VubR(v_plane, 6);

    v_sum_e = Q6_Vw_vrmpyacc_VwVubRb(v_sum_e, Q6_V_vand_VV(p0, mask_01), (int32_t) act[0]);
    v_sum_o = Q6_Vw_vrmpyacc_VwVubRb(v_sum_o, Q6_V_vand_VV(p0, mask_02), (int32_t) act[1]);
    v_sum_e = Q6_Vw_vrmpyacc_VwVubRb(v_sum_e, Q6_V_vand_VV(p1, mask_01), (int32_t) act[2]);
    v_sum_o = Q6_Vw_vrmpyacc_VwVubRb(v_sum_o, Q6_V_vand_VV(p1, mask_02), (int32_t) act[3]);
    v_sum_e = Q6_Vw_vrmpyacc_VwVubRb(v_sum_e, Q6_V_vand_VV(p2, mask_01), (int32_t) act[4]);
    v_sum_o = Q6_Vw_vrmpyacc_VwVubRb(v_sum_o, Q6_V_vand_VV(p2, mask_02), (int32_t) act[5]);
    v_sum_e = Q6_Vw_vrmpyacc_VwVubRb(v_sum_e, Q6_V_vand_VV(p3, mask_01), (int32_t) act[6]);
    v_sum_o = Q6_Vw_vrmpyacc_VwVubRb(v_sum_o, Q6_V_vand_VV(p3, mask_02), (int32_t) act[7]);

    return Q6_Vw_vadd_VwVw(v_sum_o, Q6_Vw_vasl_VwR(v_sum_e, 1));
}

static inline HVX_Vector accum_4bit_u4_32x1(
    const HVX_Vector * restrict vptr,
    const uint32_t * restrict act,
    HVX_Vector v_init
) {
    HVX_Vector v_sum0 = v_init;
    HVX_Vector v_sum1 = Q6_V_vzero();
    HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);

    #pragma unroll
    for (int i = 0; i < 4; i++) {
        HVX_Vector v_src = vptr[i];
        HVX_Vector v_W0  = Q6_V_vand_VV(v_src, mask_h4);
        HVX_Vector v_W1  = Q6_Vub_vlsr_VubR(v_src, 4);
        v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, v_W0, (int32_t) act[i * 2 + 0]);
        v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, v_W1, (int32_t) act[i * 2 + 1]);
    }

    return Q6_Vw_vadd_VwVw(v_sum0, v_sum1);
}

static inline HVX_Vector accum_4bit_32x1_lut(
    const HVX_Vector * restrict vptr,
    const uint32_t * restrict act,
    HVX_Vector mask_h4,
    HVX_Vector lut
) {
    HVX_Vector v_sum0 = Q6_V_vzero();
    HVX_Vector v_sum1 = Q6_V_vzero();

    #pragma unroll
    for (int i = 0; i < 4; i++) {
        HVX_Vector v_src = vptr[i];
        HVX_Vector v_W0  = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v_src, mask_h4), lut, 0);
        HVX_Vector v_W1  = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v_src, 4), lut, 0);
        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_W0, Q6_V_vsplat_R((int32_t) act[i * 2 + 0]));
        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_W1, Q6_V_vsplat_R((int32_t) act[i * 2 + 1]));
    }

    return Q6_Vw_vadd_VwVw(v_sum0, v_sum1);
}

static inline HVX_VectorPair accum_q1_0_32x2(
    HVX_Vector v_plane,
    const uint32_t * restrict act0,
    const uint32_t * restrict act1,
    int32_t neg_sum_a0,
    int32_t neg_sum_a1,
    HVX_Vector mask_01,
    HVX_Vector mask_02
) {
    HVX_Vector v_sum0_e = Q6_V_vzero();
    HVX_Vector v_sum0_o = Q6_V_vsplat_R(neg_sum_a0);
    HVX_Vector v_sum1_e = Q6_V_vzero();
    HVX_Vector v_sum1_o = Q6_V_vsplat_R(neg_sum_a1);

    const HVX_Vector p[4] = {
        v_plane,
        Q6_Vub_vlsr_VubR(v_plane, 2),
        Q6_Vub_vlsr_VubR(v_plane, 4),
        Q6_Vub_vlsr_VubR(v_plane, 6),
    };

    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const HVX_Vector v_we = Q6_V_vand_VV(p[i], mask_01);
        const HVX_Vector v_wo = Q6_V_vand_VV(p[i], mask_02);
        v_sum0_e = Q6_Vw_vrmpyacc_VwVubRb(v_sum0_e, v_we, (int32_t) act0[2 * i + 0]);
        v_sum1_e = Q6_Vw_vrmpyacc_VwVubRb(v_sum1_e, v_we, (int32_t) act1[2 * i + 0]);
        v_sum0_o = Q6_Vw_vrmpyacc_VwVubRb(v_sum0_o, v_wo, (int32_t) act0[2 * i + 1]);
        v_sum1_o = Q6_Vw_vrmpyacc_VwVubRb(v_sum1_o, v_wo, (int32_t) act1[2 * i + 1]);
    }

    return Q6_W_vcombine_VV(
        Q6_Vw_vadd_VwVw(v_sum1_o, Q6_Vw_vasl_VwR(v_sum1_e, 1)),
        Q6_Vw_vadd_VwVw(v_sum0_o, Q6_Vw_vasl_VwR(v_sum0_e, 1)));
}

static inline HVX_VectorPair accum_4bit_u4_32x2(
    const HVX_Vector * restrict vptr,
    const uint32_t * restrict act0,
    const uint32_t * restrict act1,
    HVX_Vector v_init0,
    HVX_Vector v_init1
) {
    HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
#if __HVX_ARCH__ >= 85
    HVX_Vector v_sum0a = v_init0, v_sum0b = Q6_V_vzero();
    HVX_Vector v_sum1a = v_init1, v_sum1b = Q6_V_vzero();
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        HVX_Vector v_src = vptr[i];
        HVX_Vector v_W0  = Q6_V_vand_VV(v_src, mask_h4);
        HVX_Vector v_W1  = Q6_Vub_vlsr_VubR(v_src, 4);
        v_sum0a = Q6_Vw_vrmpyacc_VwVbVb(v_sum0a, v_W0, Q6_V_vsplat_R((int32_t) act0[i * 2 + 0]));
        v_sum1a = Q6_Vw_vrmpyacc_VwVbVb(v_sum1a, v_W0, Q6_V_vsplat_R((int32_t) act1[i * 2 + 0]));
        v_sum0b = Q6_Vw_vrmpyacc_VwVbVb(v_sum0b, v_W1, Q6_V_vsplat_R((int32_t) act0[i * 2 + 1]));
        v_sum1b = Q6_Vw_vrmpyacc_VwVbVb(v_sum1b, v_W1, Q6_V_vsplat_R((int32_t) act1[i * 2 + 1]));
    }
    return Q6_W_vcombine_VV(Q6_Vw_vadd_VwVw(v_sum1a, v_sum1b), Q6_Vw_vadd_VwVw(v_sum0a, v_sum0b));
#else
    HVX_Vector v_sum0 = v_init0;
    HVX_Vector v_sum1 = v_init1;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        HVX_Vector v_src = vptr[i];
        HVX_Vector v_W0  = Q6_V_vand_VV(v_src, mask_h4);
        HVX_Vector v_W1  = Q6_Vub_vlsr_VubR(v_src, 4);
        v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, v_W0, (int32_t) act0[i * 2 + 0]);
        v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, v_W0, (int32_t) act1[i * 2 + 0]);
        v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, v_W1, (int32_t) act0[i * 2 + 1]);
        v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, v_W1, (int32_t) act1[i * 2 + 1]);
    }
    return Q6_W_vcombine_VV(v_sum1, v_sum0);
#endif
}

static inline HVX_VectorPair accum_4bit_32x2_lut(
    const HVX_Vector * restrict vptr,
    const uint32_t * restrict act0,
    const uint32_t * restrict act1,
    HVX_Vector mask_h4,
    HVX_Vector lut
) {
    HVX_Vector v_sum0 = Q6_V_vzero();
    HVX_Vector v_sum1 = Q6_V_vzero();

    #pragma unroll
    for (int i = 0; i < 4; i++) {
        HVX_Vector v_src = vptr[i];
        HVX_Vector v_W0  = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v_src, mask_h4), lut, 0);
        HVX_Vector v_W1  = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v_src, 4), lut, 0);

        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_W0, Q6_V_vsplat_R((int32_t) act0[i * 2 + 0]));
        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_W1, Q6_V_vsplat_R((int32_t) act0[i * 2 + 1]));

        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_W0, Q6_V_vsplat_R((int32_t) act1[i * 2 + 0]));
        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_W1, Q6_V_vsplat_R((int32_t) act1[i * 2 + 1]));
    }

    return Q6_W_vcombine_VV(v_sum1, v_sum0);
}

static inline HVX_Vector accum_q8_0_32x1(
    const HVX_Vector * restrict vptr,
    const uint32_t * restrict act
) {
    HVX_Vector v_sum0 = Q6_V_vzero();
    HVX_Vector v_sum1 = Q6_V_vzero();
    #pragma unroll
    for (int g = 0; g < 8; g += 2) {
        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, vptr[g + 0], Q6_V_vsplat_R((int32_t) act[g + 0]));
        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, vptr[g + 1], Q6_V_vsplat_R((int32_t) act[g + 1]));
    }
    return Q6_Vw_vadd_VwVw(v_sum0, v_sum1);
}

static inline HVX_VectorPair accum_q8_0_32x2(
    const HVX_Vector * restrict vptr,
    const uint32_t * restrict act0,
    const uint32_t * restrict act1
) {
    HVX_Vector v_sum0 = Q6_V_vzero();
    HVX_Vector v_sum1 = Q6_V_vzero();
    #pragma unroll
    for (int g = 0; g < 8; g++) {
        HVX_Vector v_W = vptr[g];
        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_W, Q6_V_vsplat_R((int32_t) act0[g]));
        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_W, Q6_V_vsplat_R((int32_t) act1[g]));
    }
    return Q6_W_vcombine_VV(v_sum1, v_sum0);
}

static inline HVX_Vector accum_5bit_32x1(
    const HVX_Vector * restrict vptr,
    const uint32_t * restrict act
) {
    HVX_Vector v_sum0 = Q6_V_vzero();
    HVX_Vector v_sum1 = Q6_V_vzero();
    HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector v_plane = vptr[5];

    #pragma unroll
    for (int i = 0; i < 4; i++) {
        HVX_Vector v_src = vptr[i];
        HVX_Vector v_W0  = hvx_q5k_or_hibit(Q6_V_vand_VV(v_src, mask_h4), v_plane, 2 * i + 0);
        HVX_Vector v_W1  = hvx_q5k_or_hibit(Q6_Vub_vlsr_VubR(v_src, 4),   v_plane, 2 * i + 1);
        v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, v_W0, (int32_t) act[i * 2 + 0]);
        v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, v_W1, (int32_t) act[i * 2 + 1]);
    }

    return Q6_Vw_vadd_VwVw(v_sum0, v_sum1);
}

static inline HVX_VectorPair accum_5bit_32x2(
    const HVX_Vector * restrict vptr,
    const uint32_t * restrict act0,
    const uint32_t * restrict act1
) {
    HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector v_plane = vptr[5];
#if __HVX_ARCH__ >= 85
    HVX_Vector v_sum0a = Q6_V_vzero(), v_sum0b = Q6_V_vzero();
    HVX_Vector v_sum1a = Q6_V_vzero(), v_sum1b = Q6_V_vzero();
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        HVX_Vector v_src = vptr[i];
        HVX_Vector v_W0  = hvx_q5k_or_hibit(Q6_V_vand_VV(v_src, mask_h4), v_plane, 2 * i + 0);
        HVX_Vector v_W1  = hvx_q5k_or_hibit(Q6_Vub_vlsr_VubR(v_src, 4),   v_plane, 2 * i + 1);
        v_sum0a = Q6_Vw_vrmpyacc_VwVbVb(v_sum0a, v_W0, Q6_V_vsplat_R((int32_t) act0[i * 2 + 0]));
        v_sum1a = Q6_Vw_vrmpyacc_VwVbVb(v_sum1a, v_W0, Q6_V_vsplat_R((int32_t) act1[i * 2 + 0]));
        v_sum0b = Q6_Vw_vrmpyacc_VwVbVb(v_sum0b, v_W1, Q6_V_vsplat_R((int32_t) act0[i * 2 + 1]));
        v_sum1b = Q6_Vw_vrmpyacc_VwVbVb(v_sum1b, v_W1, Q6_V_vsplat_R((int32_t) act1[i * 2 + 1]));
    }
    return Q6_W_vcombine_VV(Q6_Vw_vadd_VwVw(v_sum1a, v_sum1b), Q6_Vw_vadd_VwVw(v_sum0a, v_sum0b));
#else
    HVX_Vector v_sum0 = Q6_V_vzero();
    HVX_Vector v_sum1 = Q6_V_vzero();
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        HVX_Vector v_src = vptr[i];
        HVX_Vector v_W0  = hvx_q5k_or_hibit(Q6_V_vand_VV(v_src, mask_h4), v_plane, 2 * i + 0);
        HVX_Vector v_W1  = hvx_q5k_or_hibit(Q6_Vub_vlsr_VubR(v_src, 4),   v_plane, 2 * i + 1);
        v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, v_W0, (int32_t) act0[i * 2 + 0]);
        v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, v_W0, (int32_t) act1[i * 2 + 0]);
        v_sum0 = Q6_Vw_vrmpyacc_VwVubRb(v_sum0, v_W1, (int32_t) act0[i * 2 + 1]);
        v_sum1 = Q6_Vw_vrmpyacc_VwVubRb(v_sum1, v_W1, (int32_t) act1[i * 2 + 1]);
    }
    return Q6_W_vcombine_VV(v_sum1, v_sum0);
#endif
}

static inline HVX_Vector accum_q5_0_32x1(
    const HVX_Vector * restrict vptr,
    const uint32_t * restrict act
) {
    HVX_Vector v_sum0 = Q6_V_vzero();
    HVX_Vector v_sum1 = Q6_V_vzero();
    HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector v_plane = vptr[4];

    #pragma unroll
    for (int i = 0; i < 4; i++) {
        HVX_Vector v_src = vptr[i];
        HVX_Vector v_W0  = hvx_q5_0_or_neg(Q6_V_vand_VV(v_src, mask_h4), v_plane, 2 * i + 0);
        HVX_Vector v_W1  = hvx_q5_0_or_neg(Q6_Vub_vlsr_VubR(v_src, 4),   v_plane, 2 * i + 1);
        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_W0, Q6_V_vsplat_R((int32_t) act[i * 2 + 0]));
        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_W1, Q6_V_vsplat_R((int32_t) act[i * 2 + 1]));
    }

    return Q6_Vw_vadd_VwVw(v_sum0, v_sum1);
}

static inline HVX_VectorPair accum_q5_0_32x2(
    const HVX_Vector * restrict vptr,
    const uint32_t * restrict act0,
    const uint32_t * restrict act1
) {
    HVX_Vector v_sum0 = Q6_V_vzero();
    HVX_Vector v_sum1 = Q6_V_vzero();
    HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector v_plane = vptr[4];

    #pragma unroll
    for (int i = 0; i < 4; i++) {
        HVX_Vector v_src = vptr[i];
        HVX_Vector v_W0  = hvx_q5_0_or_neg(Q6_V_vand_VV(v_src, mask_h4), v_plane, 2 * i + 0);
        HVX_Vector v_W1  = hvx_q5_0_or_neg(Q6_Vub_vlsr_VubR(v_src, 4),   v_plane, 2 * i + 1);

        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_W0, Q6_V_vsplat_R((int32_t) act0[i * 2 + 0]));
        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_W1, Q6_V_vsplat_R((int32_t) act0[i * 2 + 1]));

        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_W0, Q6_V_vsplat_R((int32_t) act1[i * 2 + 0]));
        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_W1, Q6_V_vsplat_R((int32_t) act1[i * 2 + 1]));
    }

    return Q6_W_vcombine_VV(v_sum1, v_sum0);
}

// k 0..15 and k 16..31 of a Q6_K tile have different scales: lo half sums k 0..15, hi half sums k 16..31.
// Uses unsigned 0..63 weights with precomputed -32 * sum(a) bias in v_init_lo / v_init_hi.
static inline HVX_VectorPair accum_q6_k_32x1(
    const HVX_Vector * restrict vptr,
    const uint32_t * restrict act,
    HVX_Vector v_init_lo,
    HVX_Vector v_init_hi
) {
    HVX_Vector v_sum_lo = v_init_lo;
    HVX_Vector v_sum_hi = v_init_hi;
    HVX_Vector w[8];
    unpack_q6_k_tile_u6(vptr, Q6_Vb_vsplat_R(0x0F), Q6_Vb_vsplat_R(0x30), w);

    #pragma unroll
    for (int g = 0; g < 4; g++) {
#if __HVX_ARCH__ >= 85
        v_sum_lo = Q6_Vw_vrmpyacc_VwVbVb(v_sum_lo, w[g],     Q6_V_vsplat_R((int32_t) act[g]));
        v_sum_hi = Q6_Vw_vrmpyacc_VwVbVb(v_sum_hi, w[g + 4], Q6_V_vsplat_R((int32_t) act[g + 4]));
#else
        v_sum_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum_lo, w[g],     (int32_t) act[g]);
        v_sum_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum_hi, w[g + 4], (int32_t) act[g + 4]);
#endif
    }

    return Q6_W_vcombine_VV(v_sum_hi, v_sum_lo);
}

static inline void accum_q6_k_32x2(
    const HVX_Vector * restrict vptr,
    const uint32_t * restrict act0,
    const uint32_t * restrict act1,
    HVX_Vector v_init0_lo,
    HVX_Vector v_init0_hi,
    HVX_Vector v_init1_lo,
    HVX_Vector v_init1_hi,
    HVX_VectorPair * v_sums0,
    HVX_VectorPair * v_sums1
) {
    HVX_Vector v_sum0_lo = v_init0_lo;
    HVX_Vector v_sum0_hi = v_init0_hi;
    HVX_Vector v_sum1_lo = v_init1_lo;
    HVX_Vector v_sum1_hi = v_init1_hi;
    HVX_Vector w[8];
    unpack_q6_k_tile_u6(vptr, Q6_Vb_vsplat_R(0x0F), Q6_Vb_vsplat_R(0x30), w);

    #pragma unroll
    for (int g = 0; g < 4; g++) {
#if __HVX_ARCH__ >= 85
        v_sum0_lo = Q6_Vw_vrmpyacc_VwVbVb(v_sum0_lo, w[g],     Q6_V_vsplat_R((int32_t) act0[g]));
        v_sum1_lo = Q6_Vw_vrmpyacc_VwVbVb(v_sum1_lo, w[g],     Q6_V_vsplat_R((int32_t) act1[g]));
        v_sum0_hi = Q6_Vw_vrmpyacc_VwVbVb(v_sum0_hi, w[g + 4], Q6_V_vsplat_R((int32_t) act0[g + 4]));
        v_sum1_hi = Q6_Vw_vrmpyacc_VwVbVb(v_sum1_hi, w[g + 4], Q6_V_vsplat_R((int32_t) act1[g + 4]));
#else
        v_sum0_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum0_lo, w[g],     (int32_t) act0[g]);
        v_sum1_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum1_lo, w[g],     (int32_t) act1[g]);
        v_sum0_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum0_hi, w[g + 4], (int32_t) act0[g + 4]);
        v_sum1_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum1_hi, w[g + 4], (int32_t) act1[g + 4]);
#endif
    }

    *v_sums0 = Q6_W_vcombine_VV(v_sum0_hi, v_sum0_lo);
    *v_sums1 = Q6_W_vcombine_VV(v_sum1_hi, v_sum1_lo);
}

// scale the two half sums with the per-row tile scales (v_scale_w = vptr[6]) and the activation scale
static inline HVX_Vector scale_q6_k_32x1_qf(HVX_VectorPair v_sums, HVX_Vector v_scale_w, HVX_Vector v_scale_a) {
    HVX_VectorPair v_scale = hvx_vec_mul_f16_f16_to_f32_pair(v_scale_w, v_scale_a);
    return Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(v_sums)), Q6_V_lo_W(v_scale)),
        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(v_sums)), Q6_V_hi_W(v_scale)));
}

static inline HVX_Vector scale_q6_k_32x1(HVX_VectorPair v_sums, HVX_Vector v_scale_w, HVX_Vector v_scale_a) {
    return Q6_Vsf_equals_Vqf32(scale_q6_k_32x1_qf(v_sums, v_scale_w, v_scale_a));
}

// same half split as accum_q6_k_32x1
static inline HVX_VectorPair accum_lut3_32x1(
    const HVX_Vector * restrict vptr,
    const uint32_t * restrict act,
    HVX_Vector lut
) {
    HVX_Vector v_sum_lo = Q6_V_vzero();
    HVX_Vector v_sum_hi = Q6_V_vzero();
    HVX_Vector mask_03  = Q6_Vb_vsplat_R(0x03);

    #pragma unroll
    for (int g = 0; g < 4; g++) {
        HVX_Vector v_W_lo = unpack_lut3_group(vptr, g,     mask_03, lut);
        HVX_Vector v_W_hi = unpack_lut3_group(vptr, g + 4, mask_03, lut);
        v_sum_lo = Q6_Vw_vrmpyacc_VwVbVb(v_sum_lo, v_W_lo, Q6_V_vsplat_R((int32_t) act[g]));
        v_sum_hi = Q6_Vw_vrmpyacc_VwVbVb(v_sum_hi, v_W_hi, Q6_V_vsplat_R((int32_t) act[g + 4]));
    }

    return Q6_W_vcombine_VV(v_sum_hi, v_sum_lo);
}

static inline void accum_lut3_32x2(
    const HVX_Vector * restrict vptr,
    const uint32_t * restrict act0,
    const uint32_t * restrict act1,
    HVX_Vector lut,
    HVX_VectorPair * v_sums0,
    HVX_VectorPair * v_sums1
) {
    HVX_Vector v_sum0_lo = Q6_V_vzero();
    HVX_Vector v_sum0_hi = Q6_V_vzero();
    HVX_Vector v_sum1_lo = Q6_V_vzero();
    HVX_Vector v_sum1_hi = Q6_V_vzero();
    HVX_Vector mask_03   = Q6_Vb_vsplat_R(0x03);

    #pragma unroll
    for (int g = 0; g < 4; g++) {
        HVX_Vector v_W_lo = unpack_lut3_group(vptr, g,     mask_03, lut);
        HVX_Vector v_W_hi = unpack_lut3_group(vptr, g + 4, mask_03, lut);
        v_sum0_lo = Q6_Vw_vrmpyacc_VwVbVb(v_sum0_lo, v_W_lo, Q6_V_vsplat_R((int32_t) act0[g]));
        v_sum0_hi = Q6_Vw_vrmpyacc_VwVbVb(v_sum0_hi, v_W_hi, Q6_V_vsplat_R((int32_t) act0[g + 4]));
        v_sum1_lo = Q6_Vw_vrmpyacc_VwVbVb(v_sum1_lo, v_W_lo, Q6_V_vsplat_R((int32_t) act1[g]));
        v_sum1_hi = Q6_Vw_vrmpyacc_VwVbVb(v_sum1_hi, v_W_hi, Q6_V_vsplat_R((int32_t) act1[g + 4]));
    }

    *v_sums0 = Q6_W_vcombine_VV(v_sum0_hi, v_sum0_lo);
    *v_sums1 = Q6_W_vcombine_VV(v_sum1_hi, v_sum1_lo);
}

// Unpack 8 Q3_K groups as unsigned 0..7 bytes (q_u3 = low2 | ((~hm_bit) << 2) = w + 4).
static inline void unpack_q3_k_tile_u3(
    const HVX_Vector * restrict vptr,
    HVX_Vector mask_03,
    HVX_Vector mask_04,
    HVX_Vector w[8]
) {
    HVX_Vector v0   = vptr[0];
    HVX_Vector v1   = vptr[1];
    HVX_Vector v_hm = Q6_V_vnot_V(vptr[2]);
    w[0] = Q6_V_vor_VV(Q6_V_vand_VV(v0, mask_03),                      Q6_V_vand_VV(Q6_Vh_vasl_VhR(v_hm, 2), mask_04));
    w[1] = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v0, 2), mask_03), Q6_V_vand_VV(Q6_Vh_vasl_VhR(v_hm, 1), mask_04));
    w[2] = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v0, 4), mask_03), Q6_V_vand_VV(v_hm, mask_04));
    w[3] = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(v0, 6),                        Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_hm, 1), mask_04));
    w[4] = Q6_V_vor_VV(Q6_V_vand_VV(v1, mask_03),                      Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_hm, 2), mask_04));
    w[5] = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v1, 2), mask_03), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_hm, 3), mask_04));
    w[6] = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v1, 4), mask_03), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_hm, 4), mask_04));
    w[7] = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(v1, 6),                        Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_hm, 5), mask_04));
}

// same half split as accum_q6_k_32x1; unsigned 0..7 weights with precomputed -4 * sum(a) bias
static inline HVX_VectorPair accum_q3_k_32x1(
    const HVX_Vector * restrict vptr,
    const uint32_t * restrict act,
    HVX_Vector v_init_lo,
    HVX_Vector v_init_hi
) {
    HVX_Vector v_sum_lo = v_init_lo;
    HVX_Vector v_sum_hi = v_init_hi;
    HVX_Vector w[8];
    unpack_q3_k_tile_u3(vptr, Q6_Vb_vsplat_R(0x03), Q6_Vb_vsplat_R(0x04), w);

    #pragma unroll
    for (int g = 0; g < 4; g++) {
        v_sum_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum_lo, w[g],     (int32_t) act[g]);
        v_sum_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum_hi, w[g + 4], (int32_t) act[g + 4]);
    }

    return Q6_W_vcombine_VV(v_sum_hi, v_sum_lo);
}

static inline void accum_q3_k_32x2(
    const HVX_Vector * restrict vptr,
    const uint32_t * restrict act0,
    const uint32_t * restrict act1,
    HVX_Vector v_init0_lo,
    HVX_Vector v_init0_hi,
    HVX_Vector v_init1_lo,
    HVX_Vector v_init1_hi,
    HVX_VectorPair * v_sums0,
    HVX_VectorPair * v_sums1
) {
    HVX_Vector v_sum0_lo = v_init0_lo;
    HVX_Vector v_sum0_hi = v_init0_hi;
    HVX_Vector v_sum1_lo = v_init1_lo;
    HVX_Vector v_sum1_hi = v_init1_hi;
    HVX_Vector w[8];
    unpack_q3_k_tile_u3(vptr, Q6_Vb_vsplat_R(0x03), Q6_Vb_vsplat_R(0x04), w);

    #pragma unroll
    for (int g = 0; g < 4; g++) {
        v_sum0_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum0_lo, w[g],     (int32_t) act0[g]);
        v_sum1_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum1_lo, w[g],     (int32_t) act1[g]);
        v_sum0_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum0_hi, w[g + 4], (int32_t) act0[g + 4]);
        v_sum1_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum1_hi, w[g + 4], (int32_t) act1[g + 4]);
    }

    *v_sums0 = Q6_W_vcombine_VV(v_sum0_hi, v_sum0_lo);
    *v_sums1 = Q6_W_vcombine_VV(v_sum1_hi, v_sum1_lo);
}

// Q2_K: the Q3_K dot products without the -4 flags, scales and mins are applied in q2_k_int_accum
static inline HVX_VectorPair accum_q2_k_32x1_vecs(
    HVX_Vector v0,
    HVX_Vector v1,
    const uint32_t * restrict act,
    HVX_Vector mask_03
) {
    HVX_Vector v_sum_lo = Q6_V_vzero();
    HVX_Vector v_sum_hi = Q6_V_vzero();

    v_sum_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum_lo, Q6_V_vand_VV(v0, mask_03),                      (int32_t) act[0]);
    v_sum_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum_hi, Q6_V_vand_VV(v1, mask_03),                      (int32_t) act[4]);
    v_sum_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum_lo, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v0, 2), mask_03), (int32_t) act[1]);
    v_sum_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum_hi, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v1, 2), mask_03), (int32_t) act[5]);
    v_sum_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum_lo, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v0, 4), mask_03), (int32_t) act[2]);
    v_sum_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum_hi, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v1, 4), mask_03), (int32_t) act[6]);
    v_sum_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum_lo, Q6_Vub_vlsr_VubR(v0, 6),                        (int32_t) act[3]);
    v_sum_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum_hi, Q6_Vub_vlsr_VubR(v1, 6),                        (int32_t) act[7]);

    return Q6_W_vcombine_VV(v_sum_hi, v_sum_lo);
}

static inline HVX_VectorPair accum_q2_k_32x1(
    const HVX_Vector * restrict vptr,
    const uint32_t * restrict act
) {
    return accum_q2_k_32x1_vecs(vptr[0], vptr[1], act, Q6_Vb_vsplat_R(0x03));
}

static inline void accum_q2_k_32x2_vecs(
    HVX_Vector v0,
    HVX_Vector v1,
    const uint32_t * restrict act0,
    const uint32_t * restrict act1,
    HVX_Vector mask_03,
    HVX_VectorPair * v_sums0,
    HVX_VectorPair * v_sums1
) {
    HVX_Vector v_sum0_lo = Q6_V_vzero();
    HVX_Vector v_sum0_hi = Q6_V_vzero();
    HVX_Vector v_sum1_lo = Q6_V_vzero();
    HVX_Vector v_sum1_hi = Q6_V_vzero();

    HVX_Vector w = Q6_V_vand_VV(v0, mask_03);
    v_sum0_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum0_lo, w, (int32_t) act0[0]);
    v_sum1_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum1_lo, w, (int32_t) act1[0]);
    w = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v0, 2), mask_03);
    v_sum0_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum0_lo, w, (int32_t) act0[1]);
    v_sum1_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum1_lo, w, (int32_t) act1[1]);
    w = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v0, 4), mask_03);
    v_sum0_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum0_lo, w, (int32_t) act0[2]);
    v_sum1_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum1_lo, w, (int32_t) act1[2]);
    w = Q6_Vub_vlsr_VubR(v0, 6);
    v_sum0_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum0_lo, w, (int32_t) act0[3]);
    v_sum1_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum1_lo, w, (int32_t) act1[3]);

    w = Q6_V_vand_VV(v1, mask_03);
    v_sum0_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum0_hi, w, (int32_t) act0[4]);
    v_sum1_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum1_hi, w, (int32_t) act1[4]);
    w = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v1, 2), mask_03);
    v_sum0_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum0_hi, w, (int32_t) act0[5]);
    v_sum1_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum1_hi, w, (int32_t) act1[5]);
    w = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v1, 4), mask_03);
    v_sum0_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum0_hi, w, (int32_t) act0[6]);
    v_sum1_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum1_hi, w, (int32_t) act1[6]);
    w = Q6_Vub_vlsr_VubR(v1, 6);
    v_sum0_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum0_hi, w, (int32_t) act0[7]);
    v_sum1_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum1_hi, w, (int32_t) act1[7]);

    *v_sums0 = Q6_W_vcombine_VV(v_sum0_hi, v_sum0_lo);
    *v_sums1 = Q6_W_vcombine_VV(v_sum1_hi, v_sum1_lo);
}

static inline void accum_q2_k_32x2(
    const HVX_Vector * restrict vptr,
    const uint32_t * restrict act0,
    const uint32_t * restrict act1,
    HVX_VectorPair * v_sums0,
    HVX_VectorPair * v_sums1
) {
    accum_q2_k_32x2_vecs(vptr[0], vptr[1], act0, act1, Q6_Vb_vsplat_R(0x03), v_sums0, v_sums1);
}

// Q2_0: unsigned codes 0..3; fold -1 * sum(a) in int32 via v_init (= -sum(a))
static inline HVX_Vector accum_q2_0_32x1_vecs(
    HVX_Vector v0,
    HVX_Vector v1,
    const uint32_t * restrict act,
    HVX_Vector v_init,
    HVX_Vector mask_03
) {
    HVX_Vector v_sum_lo = v_init;
    HVX_Vector v_sum_hi = Q6_V_vzero();

    v_sum_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum_lo, Q6_V_vand_VV(v0, mask_03),                      (int32_t) act[0]);
    v_sum_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum_hi, Q6_V_vand_VV(v1, mask_03),                      (int32_t) act[4]);
    v_sum_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum_lo, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v0, 2), mask_03), (int32_t) act[1]);
    v_sum_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum_hi, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v1, 2), mask_03), (int32_t) act[5]);
    v_sum_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum_lo, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v0, 4), mask_03), (int32_t) act[2]);
    v_sum_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum_hi, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v1, 4), mask_03), (int32_t) act[6]);
    v_sum_lo = Q6_Vw_vrmpyacc_VwVubRb(v_sum_lo, Q6_Vub_vlsr_VubR(v0, 6),                        (int32_t) act[3]);
    v_sum_hi = Q6_Vw_vrmpyacc_VwVubRb(v_sum_hi, Q6_Vub_vlsr_VubR(v1, 6),                        (int32_t) act[7]);

    return Q6_Vw_vadd_VwVw(v_sum_lo, v_sum_hi);
}

static inline HVX_Vector accum_q2_0_32x1(
    const HVX_Vector * restrict vptr,
    const uint32_t * restrict act,
    HVX_Vector v_init
) {
    return accum_q2_0_32x1_vecs(vptr[0], vptr[1], act, v_init, Q6_Vb_vsplat_R(0x03));
}

static inline void accum_q2_0_32x2(
    const HVX_Vector * restrict vptr,
    const uint32_t * restrict act0,
    const uint32_t * restrict act1,
    HVX_Vector v_init0,
    HVX_Vector v_init1,
    HVX_Vector * v_sum0,
    HVX_Vector * v_sum1
) {
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_s0 = v_init0;
    HVX_Vector v_s1 = v_init1;
    const HVX_Vector v_srcs[2] = { vptr[0], vptr[1] };
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        const HVX_Vector v_src = v_srcs[i];
        const HVX_Vector v_w0  = Q6_V_vand_VV(v_src, mask_03);
        v_s0 = Q6_Vw_vrmpyacc_VwVubRb(v_s0, v_w0, (int32_t) act0[i * 4 + 0]);
        v_s1 = Q6_Vw_vrmpyacc_VwVubRb(v_s1, v_w0, (int32_t) act1[i * 4 + 0]);
        const HVX_Vector v_w1  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_src, 2), mask_03);
        v_s0 = Q6_Vw_vrmpyacc_VwVubRb(v_s0, v_w1, (int32_t) act0[i * 4 + 1]);
        v_s1 = Q6_Vw_vrmpyacc_VwVubRb(v_s1, v_w1, (int32_t) act1[i * 4 + 1]);
        const HVX_Vector v_w2  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_src, 4), mask_03);
        v_s0 = Q6_Vw_vrmpyacc_VwVubRb(v_s0, v_w2, (int32_t) act0[i * 4 + 2]);
        v_s1 = Q6_Vw_vrmpyacc_VwVubRb(v_s1, v_w2, (int32_t) act1[i * 4 + 2]);
        const HVX_Vector v_w3  = Q6_Vub_vlsr_VubR(v_src, 6);
        v_s0 = Q6_Vw_vrmpyacc_VwVubRb(v_s0, v_w3, (int32_t) act0[i * 4 + 3]);
        v_s1 = Q6_Vw_vrmpyacc_VwVubRb(v_s1, v_w3, (int32_t) act1[i * 4 + 3]);
    }
    *v_sum0 = v_s0;
    *v_sum1 = v_s1;
}

// Q2_K scale and min nibbles of a tile as halfword pairs: word r = sub-block 1 << 16 | sub-block 0 of row r
static inline void q2_k_scale_pairs_vec(HVX_Vector v_raw, HVX_Vector * restrict v_sc2, HVX_Vector * restrict v_mn2) {
    HVX_Vector v_h = Q6_Vh_vshuff_Vh(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(v_raw)));
    *v_sc2 = Q6_V_vand_VV(v_h, Q6_Vh_vsplat_R(0x000F));
    *v_mn2 = Q6_Vuh_vlsr_VuhR(v_h, 4);
}

// Q2_K with q8_1_s16 activations, one tile: isum += scale * (q . a), msum += min * sum(a), per row, in int32.
// |sum of 16 q * a| <= 3 * 128 * 16 fits a halfword, so both sub-blocks go through one vdmpyacc (no saturation)
static inline void q2_k_int_accum(HVX_VectorPair v_sums, HVX_Vector v_sc2, HVX_Vector v_mn2, HVX_Vector v_bsum,
                                  HVX_Vector * restrict v_isum, HVX_Vector * restrict v_msum) {
    HVX_Vector v_s2 = Q6_Vh_vshuffe_VhVh(Q6_V_hi_W(v_sums), Q6_V_lo_W(v_sums));
    *v_isum = Q6_Vw_vdmpyacc_VwVhVh_sat(*v_isum, v_s2, v_sc2);
    *v_msum = Q6_Vw_vdmpyacc_VwVhVh_sat(*v_msum, v_mn2, v_bsum);
}

// Q2_K super-block result in qf32: (d * d_a) * isum + (-dmin * d_a) * msum from pre-shuffled [d, -dmin] pairs.
static inline HVX_Vector q2_k_int_scale_shuff_qf(HVX_Vector v_isum, HVX_Vector v_msum, HVX_Vector v_dd_shuff, HVX_Vector v_act8) {
#if __HVX_ARCH__ >= 79
    HVX_VectorPair dm_da = Q6_Wsf_vmpy_VhfVhf(v_dd_shuff, v_act8);
    HVX_Vector     v_d32 = Q6_V_lo_W(dm_da);
    HVX_Vector     v_m32 = Q6_V_hi_W(dm_da);
#else
    HVX_VectorPair dm_da = Q6_Wqf32_vmpy_VhfVhf(v_dd_shuff, v_act8);
    HVX_Vector     v_d32 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(dm_da));
    HVX_Vector     v_m32 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(dm_da));
#endif
    return Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_d32, Q6_Vsf_equals_Vw(v_isum)),
                                   Q6_Vqf32_vmpy_VsfVsf(v_m32, Q6_Vsf_equals_Vw(v_msum)));
}

// Accumulators that live across iterations or calls must be FP32 if the compiler can put them on the stack:
// the memory format of qf32 has a smaller exponent range than the register, so the sum of an all-zero row becomes 2^106
static inline HVX_Vector hvx_tiled_acc_f32(HVX_Vector v_acc_sf, HVX_Vector v_qf) {
    return hvx_vec_add_f32_f32(v_acc_sf, Q6_Vsf_equals_Vqf32(v_qf));
}

typedef void (*hvx_tiled_store_row_fn_t)(void * restrict s, uint32_t valid_rows, HVX_Vector v_sum, const void * restrict sz);

static __attribute__((noinline)) void hvx_tiled_store_row_f32_none(void * restrict s, uint32_t valid_rows, HVX_Vector v_sum, const void * restrict sz) {
    (void) sz;
    hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum);
}

static __attribute__((noinline)) void hvx_tiled_store_row_f32_f32(void * restrict s, uint32_t valid_rows, HVX_Vector v_sum, const void * restrict sz) {
    v_sum = hvx_vec_add_f32_f32(v_sum, hvx_vmemu(sz));
    hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum);
}

static __attribute__((noinline)) void hvx_tiled_store_row_f32_f16(void * restrict s, uint32_t valid_rows, HVX_Vector v_sum, const void * restrict sz) {
    HVX_Vector v_sz = Q6_V_lo_W(hvx_vec_f16_to_f32(hvx_vmemu(sz)));
    v_sum = hvx_vec_add_f32_f32(v_sum, v_sz);
    hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum);
}

static __attribute__((noinline)) void hvx_tiled_store_row_f16_none(void * restrict s, uint32_t valid_rows, HVX_Vector v_sum, const void * restrict sz) {
    (void) sz;
    const HVX_Vector max_f16 = hvx_vec_splat_f32(65504.0f);
    const HVX_Vector min_f16 = hvx_vec_splat_f32(-65504.0f);
    v_sum = Q6_Vsf_vmax_VsfVsf(min_f16, Q6_Vsf_vmin_VsfVsf(max_f16, v_sum));
    hvx_vec_store_u(s, valid_rows * sizeof(__fp16), hvx_vec_f32_to_f16(v_sum, Q6_V_vzero()));
}

static __attribute__((noinline)) void hvx_tiled_store_row_f16_f32(void * restrict s, uint32_t valid_rows, HVX_Vector v_sum, const void * restrict sz) {
    v_sum = hvx_vec_add_f32_f32(v_sum, hvx_vmemu(sz));
    const HVX_Vector max_f16 = hvx_vec_splat_f32(65504.0f);
    const HVX_Vector min_f16 = hvx_vec_splat_f32(-65504.0f);
    v_sum = Q6_Vsf_vmax_VsfVsf(min_f16, Q6_Vsf_vmin_VsfVsf(max_f16, v_sum));
    hvx_vec_store_u(s, valid_rows * sizeof(__fp16), hvx_vec_f32_to_f16(v_sum, Q6_V_vzero()));
}

static __attribute__((noinline)) void hvx_tiled_store_row_f16_f16(void * restrict s, uint32_t valid_rows, HVX_Vector v_sum, const void * restrict sz) {
    HVX_Vector v_sz = Q6_V_lo_W(hvx_vec_f16_to_f32(hvx_vmemu(sz)));
    v_sum = hvx_vec_add_f32_f32(v_sum, v_sz);
    const HVX_Vector max_f16 = hvx_vec_splat_f32(65504.0f);
    const HVX_Vector min_f16 = hvx_vec_splat_f32(-65504.0f);
    v_sum = Q6_Vsf_vmax_VsfVsf(min_f16, Q6_Vsf_vmin_VsfVsf(max_f16, v_sum));
    hvx_vec_store_u(s, valid_rows * sizeof(__fp16), hvx_vec_f32_to_f16(v_sum, Q6_V_vzero()));
}

static __attribute__((noinline)) void hvx_tiled_store_row_f32_scale(void * restrict s, uint32_t valid_rows, HVX_Vector v_sum, const void * restrict sz) {
    v_sum = hvx_vec_mul_f32_f32_ieee(v_sum, hvx_vmemu(sz));
    hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum);
}

static __attribute__((noinline)) void hvx_tiled_store_row_f16_scale(void * restrict s, uint32_t valid_rows, HVX_Vector v_sum, const void * restrict sz) {
    v_sum = hvx_vec_mul_f32_f32_ieee(v_sum, hvx_vmemu(sz));
    const HVX_Vector max_f16 = hvx_vec_splat_f32(65504.0f);
    const HVX_Vector min_f16 = hvx_vec_splat_f32(-65504.0f);
    v_sum = Q6_Vsf_vmax_VsfVsf(min_f16, Q6_Vsf_vmin_VsfVsf(max_f16, v_sum));
    hvx_vec_store_u(s, valid_rows * sizeof(__fp16), hvx_vec_f32_to_f16(v_sum, Q6_V_vzero()));
}

static __attribute__((noinline)) void hvx_tiled_store_row_f32_scale_scalar(void * restrict s, uint32_t valid_rows, HVX_Vector v_sum, const void * restrict sz) {
    v_sum = hvx_vec_mul_f32_f32_ieee(v_sum, hvx_vec_repl4(hvx_vmemu(sz)));
    hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum);
}

static __attribute__((noinline)) void hvx_tiled_store_row_f16_scale_scalar(void * restrict s, uint32_t valid_rows, HVX_Vector v_sum, const void * restrict sz) {
    v_sum = hvx_vec_mul_f32_f32_ieee(v_sum, hvx_vec_repl4(hvx_vmemu(sz)));
    const HVX_Vector max_f16 = hvx_vec_splat_f32(65504.0f);
    const HVX_Vector min_f16 = hvx_vec_splat_f32(-65504.0f);
    v_sum = Q6_Vsf_vmax_VsfVsf(min_f16, Q6_Vsf_vmin_VsfVsf(max_f16, v_sum));
    hvx_vec_store_u(s, valid_rows * sizeof(__fp16), hvx_vec_f32_to_f16(v_sum, Q6_V_vzero()));
}

static inline hvx_tiled_store_row_fn_t resolve_hvx_tiled_store_row_scaled_fn(uint32_t dst_elem_size, bool scalar_scale) {
    const bool dst_f16 = (dst_elem_size == sizeof(__fp16));
    if (dst_f16) {
        return scalar_scale ? hvx_tiled_store_row_f16_scale_scalar : hvx_tiled_store_row_f16_scale;
    }
    return scalar_scale ? hvx_tiled_store_row_f32_scale_scalar : hvx_tiled_store_row_f32_scale;
}

static inline hvx_tiled_store_row_fn_t resolve_hvx_tiled_store_row_fn(uint32_t dst_elem_size, bool has_bias, uint32_t bias_elem_size) {
    const bool dst_f16  = (dst_elem_size == sizeof(__fp16));
    const bool bias_f16 = (bias_elem_size == sizeof(__fp16));
    if (dst_f16) {
        return !has_bias ? hvx_tiled_store_row_f16_none
                         : (bias_f16 ? hvx_tiled_store_row_f16_f16
                                     : hvx_tiled_store_row_f16_f32);
    }
    return !has_bias ? hvx_tiled_store_row_f32_none
                     : (bias_f16 ? hvx_tiled_store_row_f32_f16
                                 : hvx_tiled_store_row_f32_f32);
}

static void tiled_vec_dot_q1_0_32x1(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;

    HVX_Vector v_acc_sf = Q6_V_vzero();
    const HVX_Vector v_one_hf = hvx_vec_splat_f16(1.0f);
    const HVX_Vector mask_01  = Q6_Vb_vsplat_R(0x01);
    const HVX_Vector mask_02  = Q6_Vb_vsplat_R(0x02);

    const uint32_t n_k_tiles = n / HTP_TENSOR_TILE_K_Q1_0;
    const uint32_t tile_stride = htp_tensor_get_tile_padded_size(HTP_TYPE_Q1_0);
    hvx_tiled_q8_tile_t l1d[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += 8u) {
        const uint32_t cnt = (k0 + 8u <= n_k_tiles) ? 8u : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d, y_q, k0 * 4u, cnt * 4u);

        HVX_Vector v_chunk_qf = Q6_V_vzero();
        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (k0 + kt) * tile_stride);
            HVX_Vector v_tile_qf = Q6_V_vzero();

            #pragma clang loop unroll(disable)
            for (int quarter = 0; quarter < 4; quarter++) {
                const hvx_tiled_q8_tile_t * restrict t = &l1d[kt * 4u + (uint32_t) quarter];
                HVX_Vector v_sum_sf = Q6_Vsf_equals_Vw(accum_q1_0_32x1(vptr[quarter], t->a, t->aux0 >> 3, mask_01, mask_02));
                HVX_Vector v_da_sf  = hvx_tiled_f16_shuff_to_f32_lo(Q6_V_vsplat_R((int32_t) t->scale_pair), v_one_hf);
                v_tile_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_tile_qf, Q6_Vqf32_vmpy_VsfVsf(v_sum_sf, v_da_sf));
            }

            HVX_Vector v_dw_qf = hvx_tiled_f16_to_qf32_lo(vptr[4], v_one_hf);
            v_chunk_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(v_tile_qf, v_dw_qf));
        }
        v_acc_sf = hvx_tiled_acc_f32(v_acc_sf, v_chunk_qf);
    }

    store_row(s, valid_rows, v_acc_sf, sz);
}

static void tiled_vec_dot_q1_0_32x2(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q = vy0;
    const uint8_t * restrict y1_q = vy1;

    HVX_Vector v_acc_sf_c0 = Q6_V_vzero();
    HVX_Vector v_acc_sf_c1 = Q6_V_vzero();
    const HVX_Vector v_one_hf = hvx_vec_splat_f16(1.0f);
    const HVX_Vector mask_01  = Q6_Vb_vsplat_R(0x01);
    const HVX_Vector mask_02  = Q6_Vb_vsplat_R(0x02);

    const uint32_t n_k_tiles = n / HTP_TENSOR_TILE_K_Q1_0;
    const uint32_t tile_stride = htp_tensor_get_tile_padded_size(HTP_TYPE_Q1_0);
    hvx_tiled_q8_tile_t l1d0[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));
    hvx_tiled_q8_tile_t l1d1[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += 8u) {
        const uint32_t cnt = (k0 + 8u <= n_k_tiles) ? 8u : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d0, y0_q, k0 * 4u, cnt * 4u);
        hvx_tiled_q8_stage_l1d(l1d1, y1_q, k0 * 4u, cnt * 4u);

        HVX_Vector v_chunk_qf_c0 = Q6_V_vzero();
        HVX_Vector v_chunk_qf_c1 = Q6_V_vzero();
        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (k0 + kt) * tile_stride);
            HVX_Vector v_tile_qf_c0 = Q6_V_vzero();
            HVX_Vector v_tile_qf_c1 = Q6_V_vzero();

            #pragma clang loop unroll(disable)
            for (int quarter = 0; quarter < 4; quarter++) {
                const hvx_tiled_q8_tile_t * restrict t0 = &l1d0[kt * 4u + (uint32_t) quarter];
                const hvx_tiled_q8_tile_t * restrict t1 = &l1d1[kt * 4u + (uint32_t) quarter];
                HVX_VectorPair v_sums = accum_q1_0_32x2(vptr[quarter], t0->a, t1->a, t0->aux0 >> 3, t1->aux0 >> 3, mask_01, mask_02);
                HVX_Vector v_da_sf_c0 = hvx_tiled_f16_shuff_to_f32_lo(Q6_V_vsplat_R((int32_t) t0->scale_pair), v_one_hf);
                HVX_Vector v_da_sf_c1 = hvx_tiled_f16_shuff_to_f32_lo(Q6_V_vsplat_R((int32_t) t1->scale_pair), v_one_hf);
                v_tile_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_tile_qf_c0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(v_sums)), v_da_sf_c0));
                v_tile_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_tile_qf_c1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(v_sums)), v_da_sf_c1));
            }

            HVX_Vector v_dw_qf = hvx_tiled_f16_to_qf32_lo(vptr[4], v_one_hf);
            v_chunk_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf_c0, Q6_Vqf32_vmpy_Vqf32Vqf32(v_tile_qf_c0, v_dw_qf));
            v_chunk_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf_c1, Q6_Vqf32_vmpy_Vqf32Vqf32(v_tile_qf_c1, v_dw_qf));
        }
        v_acc_sf_c0 = hvx_tiled_acc_f32(v_acc_sf_c0, v_chunk_qf_c0);
        v_acc_sf_c1 = hvx_tiled_acc_f32(v_acc_sf_c1, v_chunk_qf_c1);
    }

    store_row(s0, valid_rows, v_acc_sf_c0, sz0);
    store_row(s1, valid_rows, v_acc_sf_c1, sz1);
}

// 2 packed Q1_0 weight tiles = 2 * 576 = 1152 B = 9 aligned HVX vectors (1D burst DMA)
static void tiled_vec_dot_q1_0_32x1_packed(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q      = vy;

    HVX_Vector v_acc_sf = Q6_V_vzero();
    const HVX_Vector v_one_hf = hvx_vec_splat_f16(1.0f);
    const HVX_Vector mask_01  = Q6_Vb_vsplat_R(0x01);
    const HVX_Vector mask_02  = Q6_Vb_vsplat_R(0x02);
    hvx_tiled_q8_tile_t l1d[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / HTP_TENSOR_TILE_K_Q1_0;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += 8u) {
        const uint32_t cnt = (k0 + 8u <= n_k_tiles) ? 8u : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d, y_q, k0 * 4u, cnt * 4u);

        HVX_Vector v_chunk_qf = Q6_V_vzero();
        #pragma clang loop unroll(disable)
        for (uint32_t kt = 0; kt < cnt; kt += 2u) {
            const HVX_Vector * restrict vp = (const HVX_Vector *) (tile_ptr + ((k0 + kt) >> 1) * 1152u);

            HVX_Vector v_tile0_qf = Q6_V_vzero();
            #pragma clang loop unroll(disable)
            for (int q = 0; q < 4; q++) {
                const hvx_tiled_q8_tile_t * restrict t = &l1d[kt * 4u + (uint32_t) q];
                HVX_Vector v_sum_sf = Q6_Vsf_equals_Vw(accum_q1_0_32x1(vp[q], t->a, t->aux0 >> 3, mask_01, mask_02));
                HVX_Vector v_da_sf  = hvx_tiled_f16_shuff_to_f32_lo(Q6_V_vsplat_R((int32_t) t->scale_pair), v_one_hf);
                v_tile0_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_tile0_qf, Q6_Vqf32_vmpy_VsfVsf(v_sum_sf, v_da_sf));
            }
            const HVX_Vector v4       = vp[4];
            const HVX_Vector v_dw0_qf = hvx_tiled_f16_to_qf32_lo(v4, v_one_hf);
            v_chunk_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(v_tile0_qf, v_dw0_qf));

            HVX_Vector v_prev     = v4;
            HVX_Vector v_tile1_qf = Q6_V_vzero();
            #pragma clang loop unroll(disable)
            for (int q = 0; q < 4; q++) {
                const HVX_Vector v_next  = vp[5 + q];
                const HVX_Vector v_plane = Q6_V_valign_VVR(v_next, v_prev, 64);
                v_prev = v_next;

                const hvx_tiled_q8_tile_t * restrict t = &l1d[(kt + 1u) * 4u + (uint32_t) q];
                HVX_Vector v_sum_sf = Q6_Vsf_equals_Vw(accum_q1_0_32x1(v_plane, t->a, t->aux0 >> 3, mask_01, mask_02));
                HVX_Vector v_da_sf  = hvx_tiled_f16_shuff_to_f32_lo(Q6_V_vsplat_R((int32_t) t->scale_pair), v_one_hf);
                v_tile1_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_tile1_qf, Q6_Vqf32_vmpy_VsfVsf(v_sum_sf, v_da_sf));
            }
            const HVX_Vector v_dw1_qf = hvx_tiled_f16_to_qf32_lo(Q6_V_vror_VR(v_prev, 64), v_one_hf);
            v_chunk_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(v_tile1_qf, v_dw1_qf));
        }
        v_acc_sf = hvx_tiled_acc_f32(v_acc_sf, v_chunk_qf);
    }

    store_row(s, valid_rows, v_acc_sf, sz);
}

static void tiled_vec_dot_q1_0_32x2_packed(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q     = vy0;
    const uint8_t * restrict y1_q     = vy1;

    HVX_Vector v_acc_sf_c0 = Q6_V_vzero();
    HVX_Vector v_acc_sf_c1 = Q6_V_vzero();
    const HVX_Vector v_one_hf = hvx_vec_splat_f16(1.0f);
    const HVX_Vector mask_01  = Q6_Vb_vsplat_R(0x01);
    const HVX_Vector mask_02  = Q6_Vb_vsplat_R(0x02);
    hvx_tiled_q8_tile_t l1d0[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));
    hvx_tiled_q8_tile_t l1d1[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / HTP_TENSOR_TILE_K_Q1_0;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += 8u) {
        const uint32_t cnt = (k0 + 8u <= n_k_tiles) ? 8u : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d0, y0_q, k0 * 4u, cnt * 4u);
        hvx_tiled_q8_stage_l1d(l1d1, y1_q, k0 * 4u, cnt * 4u);

        HVX_Vector v_chunk_qf_c0 = Q6_V_vzero();
        HVX_Vector v_chunk_qf_c1 = Q6_V_vzero();
        #pragma clang loop unroll(disable)
        for (uint32_t kt = 0; kt < cnt; kt += 2u) {
            const HVX_Vector * restrict vp = (const HVX_Vector *) (tile_ptr + ((k0 + kt) >> 1) * 1152u);

            HVX_Vector v_tile_qf_c0 = Q6_V_vzero();
            HVX_Vector v_tile_qf_c1 = Q6_V_vzero();
            #pragma clang loop unroll(disable)
            for (int q = 0; q < 4; q++) {
                const hvx_tiled_q8_tile_t * restrict t0 = &l1d0[kt * 4u + (uint32_t) q];
                const hvx_tiled_q8_tile_t * restrict t1 = &l1d1[kt * 4u + (uint32_t) q];
                HVX_VectorPair v_sums  = accum_q1_0_32x2(vp[q], t0->a, t1->a, t0->aux0 >> 3, t1->aux0 >> 3, mask_01, mask_02);
                HVX_Vector v_da_sf_c0  = hvx_tiled_f16_shuff_to_f32_lo(Q6_V_vsplat_R((int32_t) t0->scale_pair), v_one_hf);
                HVX_Vector v_da_sf_c1  = hvx_tiled_f16_shuff_to_f32_lo(Q6_V_vsplat_R((int32_t) t1->scale_pair), v_one_hf);
                v_tile_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_tile_qf_c0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(v_sums)), v_da_sf_c0));
                v_tile_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_tile_qf_c1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(v_sums)), v_da_sf_c1));
            }
            const HVX_Vector v4       = vp[4];
            const HVX_Vector v_dw0_qf = hvx_tiled_f16_to_qf32_lo(v4, v_one_hf);
            v_chunk_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf_c0, Q6_Vqf32_vmpy_Vqf32Vqf32(v_tile_qf_c0, v_dw0_qf));
            v_chunk_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf_c1, Q6_Vqf32_vmpy_Vqf32Vqf32(v_tile_qf_c1, v_dw0_qf));

            HVX_Vector v_prev = v4;
            v_tile_qf_c0 = Q6_V_vzero();
            v_tile_qf_c1 = Q6_V_vzero();
            #pragma clang loop unroll(disable)
            for (int q = 0; q < 4; q++) {
                const HVX_Vector v_next  = vp[5 + q];
                const HVX_Vector v_plane = Q6_V_valign_VVR(v_next, v_prev, 64);
                v_prev = v_next;

                const hvx_tiled_q8_tile_t * restrict t0 = &l1d0[(kt + 1u) * 4u + (uint32_t) q];
                const hvx_tiled_q8_tile_t * restrict t1 = &l1d1[(kt + 1u) * 4u + (uint32_t) q];
                HVX_VectorPair v_sums  = accum_q1_0_32x2(v_plane, t0->a, t1->a, t0->aux0 >> 3, t1->aux0 >> 3, mask_01, mask_02);
                HVX_Vector v_da_sf_c0  = hvx_tiled_f16_shuff_to_f32_lo(Q6_V_vsplat_R((int32_t) t0->scale_pair), v_one_hf);
                HVX_Vector v_da_sf_c1  = hvx_tiled_f16_shuff_to_f32_lo(Q6_V_vsplat_R((int32_t) t1->scale_pair), v_one_hf);
                v_tile_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_tile_qf_c0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(v_sums)), v_da_sf_c0));
                v_tile_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_tile_qf_c1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(v_sums)), v_da_sf_c1));
            }
            const HVX_Vector v_dw1_qf = hvx_tiled_f16_to_qf32_lo(Q6_V_vror_VR(v_prev, 64), v_one_hf);
            v_chunk_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf_c0, Q6_Vqf32_vmpy_Vqf32Vqf32(v_tile_qf_c0, v_dw1_qf));
            v_chunk_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf_c1, Q6_Vqf32_vmpy_Vqf32Vqf32(v_tile_qf_c1, v_dw1_qf));
        }
        v_acc_sf_c0 = hvx_tiled_acc_f32(v_acc_sf_c0, v_chunk_qf_c0);
        v_acc_sf_c1 = hvx_tiled_acc_f32(v_acc_sf_c1, v_chunk_qf_c1);
    }

    store_row(s0, valid_rows, v_acc_sf_c0, sz0);
    store_row(s1, valid_rows, v_acc_sf_c1, sz1);
}

static inline __attribute__((always_inline)) void q1_0_32xn_quarter_acc(
    uint32_t n_cols,
    HVX_Vector v_plane,
    const hvx_tiled_q8_tile_t l1d[4][16],
    uint32_t act_idx,
    HVX_Vector v_one_hf,
    HVX_Vector v_tile_qf[4]
) {
    HVX_Vector v_sum[4];
    #pragma unroll
    for (uint32_t c = 0; c < n_cols; c++) {
        v_sum[c] = Q6_V_vsplat_R(l1d[c][act_idx].aux0 >> 3);
    }

    #pragma unroll
    for (int g = 0; g < 8; g++) {
        const HVX_Vector v_w = Q6_V_vand_QR(Q6_Q_vand_VR(v_plane, 0x01010101u << g), 0x02020202);
        #pragma unroll
        for (uint32_t c = 0; c < n_cols; c++) {
            v_sum[c] = Q6_Vw_vrmpyacc_VwVubRb(v_sum[c], v_w, (int32_t) l1d[c][act_idx].a[g]);
        }
    }

    #pragma unroll
    for (uint32_t c = 0; c < n_cols; c++) {
        const HVX_Vector v_da_sf = hvx_tiled_f16_shuff_to_f32_lo(Q6_V_vsplat_R((int32_t) l1d[c][act_idx].scale_pair), v_one_hf);
        v_tile_qf[c] = Q6_Vqf32_vadd_Vqf32Vqf32(v_tile_qf[c], Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_sum[c]), v_da_sf));
    }
}

static inline __attribute__((always_inline)) void tiled_vec_dot_q1_0_32xn_packed_impl(
    uint32_t n_cols,
    const uint32_t n,
    uint8_t * restrict s,
    const void * restrict vx,
    const uint8_t * restrict vy,
    size_t vy_stride,
    uint32_t valid_rows,
    const void * restrict sz,
    hvx_tiled_store_row_fn_t store_row
) {
    const uint8_t * restrict tile_ptr = vx;

    HVX_Vector v_acc[4];
    #pragma unroll
    for (uint32_t c = 0; c < n_cols; c++) {
        v_acc[c] = Q6_V_vzero();
    }
    const HVX_Vector v_one_hf = hvx_vec_splat_f16(1.0f);
    hvx_tiled_q8_tile_t l1d[4][16] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / HTP_TENSOR_TILE_K_Q1_0;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += 4u) {
        const uint32_t cnt = (k0 + 4u <= n_k_tiles) ? 4u : (n_k_tiles - k0);
        #pragma clang loop unroll(disable)
        for (uint32_t c = 0; c < n_cols; c++) {
            hvx_tiled_q8_stage_l1d_compact(l1d[c], vy + c * vy_stride, k0 * 4u, cnt * 4u);
        }

        #pragma clang loop unroll(disable)
        for (uint32_t kt = 0; kt < cnt; kt += 2u) {
            const HVX_Vector * restrict vp = (const HVX_Vector *) (tile_ptr + ((k0 + kt) >> 1) * 1152u);

            HVX_Vector v_tile_qf[4];
            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) {
                v_tile_qf[c] = Q6_V_vzero();
            }
            #pragma clang loop unroll(disable)
            for (int q = 0; q < 4; q++) {
                q1_0_32xn_quarter_acc(n_cols, vp[q], l1d, kt * 4u + (uint32_t) q, v_one_hf, v_tile_qf);
            }
            const HVX_Vector v4       = vp[4];
            const HVX_Vector v_dw0_qf = hvx_tiled_f16_to_qf32_lo(v4, v_one_hf);
            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) {
                v_acc[c] = hvx_tiled_acc_f32(v_acc[c], Q6_Vqf32_vmpy_Vqf32Vqf32(v_tile_qf[c], v_dw0_qf));
            }

            HVX_Vector v_prev = v4;
            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) {
                v_tile_qf[c] = Q6_V_vzero();
            }
            #pragma clang loop unroll(disable)
            for (int q = 0; q < 4; q++) {
                const HVX_Vector v_next  = vp[5 + q];
                const HVX_Vector v_plane = Q6_V_valign_VVR(v_next, v_prev, 64);
                v_prev = v_next;
                q1_0_32xn_quarter_acc(n_cols, v_plane, l1d, (kt + 1u) * 4u + (uint32_t) q, v_one_hf, v_tile_qf);
            }
            const HVX_Vector v_dw1_qf = hvx_tiled_f16_to_qf32_lo(Q6_V_vror_VR(v_prev, 64), v_one_hf);
            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) {
                v_acc[c] = hvx_tiled_acc_f32(v_acc[c], Q6_Vqf32_vmpy_Vqf32Vqf32(v_tile_qf[c], v_dw1_qf));
            }
        }
    }

    for (uint32_t c = 0; c < n_cols; c++) {
        store_row(s + c * 128, valid_rows, v_acc[c], sz);
    }
}

static void tiled_vec_dot_q1_0_32x3_packed(const uint32_t n, uint8_t * restrict s, const void * restrict vx, const uint8_t * restrict vy, size_t vy_stride, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_q1_0_32xn_packed_impl(3, n, s, vx, vy, vy_stride, valid_rows, sz, store_row);
}

#if __HVX_ARCH__ >= 85
static void tiled_vec_dot_q1_0_32x4_packed(const uint32_t n, uint8_t * restrict s, const void * restrict vx, const uint8_t * restrict vy, size_t vy_stride, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_q1_0_32xn_packed_impl(4, n, s, vx, vy, vy_stride, valid_rows, sz, store_row);
}
#endif

static void tiled_vec_dot_q4_0_32x1(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;

    HVX_Vector v_sum_qf = Q6_V_vzero();
    hvx_tiled_q8_tile_t l1d[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d, y_q, k0, cnt);

        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (k0 + kt) * 640);
            const hvx_tiled_q8_tile_t * restrict t = &l1d[kt];

            HVX_Vector v_sum = accum_4bit_u4_32x1(vptr, t->a, Q6_V_vsplat_R(t->aux0));
            HVX_Vector v_sum_sf = Q6_Vsf_equals_Vw(v_sum);

            HVX_Vector v_scale_comb = hvx_vec_mul_f16_f16_to_f32_lower32(vptr[4], Q6_V_vsplat_R((int32_t) t->scale_pair));
            v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, Q6_Vqf32_vmpy_VsfVsf(v_sum_sf, v_scale_comb));
        }
    }

    store_row(s, valid_rows, Q6_Vsf_equals_Vqf32(v_sum_qf), sz);
}

static void tiled_vec_dot_q4_0_32x2(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q = vy0;
    const uint8_t * restrict y1_q = vy1;

    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    hvx_tiled_q8_tile_t l1d0[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));
    hvx_tiled_q8_tile_t l1d1[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d0, y0_q, k0, cnt);
        hvx_tiled_q8_stage_l1d(l1d1, y1_q, k0, cnt);

        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (k0 + kt) * 640);
            const hvx_tiled_q8_tile_t * restrict t0 = &l1d0[kt];
            const hvx_tiled_q8_tile_t * restrict t1 = &l1d1[kt];

            HVX_VectorPair v_sums = accum_4bit_u4_32x2(vptr, t0->a, t1->a, Q6_V_vsplat_R(t0->aux0), Q6_V_vsplat_R(t1->aux0));
            HVX_Vector v_sum_sf_c0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(v_sums));
            HVX_Vector v_sum_sf_c1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(v_sums));

            HVX_Vector v_scale_w = vptr[4];
            HVX_Vector v_scale_comb_c0 = hvx_vec_mul_f16_f16_to_f32_lower32(v_scale_w, Q6_V_vsplat_R((int32_t) t0->scale_pair));
            HVX_Vector v_scale_comb_c1 = hvx_vec_mul_f16_f16_to_f32_lower32(v_scale_w, Q6_V_vsplat_R((int32_t) t1->scale_pair));

            v_sum_float_c0 = hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vec_mul_f32_f32(v_sum_sf_c0, v_scale_comb_c0));
            v_sum_float_c1 = hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vec_mul_f32_f32(v_sum_sf_c1, v_scale_comb_c1));
        }
    }

    store_row(s0, valid_rows, v_sum_float_c0, sz0);
    store_row(s1, valid_rows, v_sum_float_c1, sz1);
}

// One weight pass for n_cols act rows: the tiles are unpacked once, the arithmetic per row matches 32x2.
static inline __attribute__((always_inline)) void tiled_vec_dot_q4_0_32xn_impl(const uint32_t n_cols, const uint32_t n, uint8_t * restrict s, const void * restrict vx, const uint8_t * restrict vy, size_t vy_stride, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);

    HVX_Vector v_acc[4];
    #pragma unroll
    for (uint32_t c = 0; c < n_cols; c++) {
        v_acc[c] = Q6_V_vzero();
    }
    hvx_tiled_q8_tile_t l1d[4][HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        for (uint32_t c = 0; c < n_cols; c++) {
            hvx_tiled_q8_stage_l1d(l1d[c], vy + c * vy_stride, k0, cnt);
        }

        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (k0 + kt) * 640);

            HVX_Vector v_sum[4];
            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) {
                v_sum[c] = Q6_V_vsplat_R(l1d[c][kt].aux0);
            }

            #pragma unroll
            for (uint32_t i = 0; i < 4; i++) {
                const HVX_Vector v_src = vptr[i];
                const HVX_Vector v_W0  = Q6_V_vand_VV(v_src, mask_h4);
                const HVX_Vector v_W1  = Q6_Vub_vlsr_VubR(v_src, 4);
                #pragma unroll
                for (uint32_t c = 0; c < n_cols; c++) {
                    v_sum[c] = Q6_Vw_vrmpyacc_VwVubRb(v_sum[c], v_W0, (int32_t) l1d[c][kt].a[i * 2 + 0]);
                }
                #pragma unroll
                for (uint32_t c = 0; c < n_cols; c++) {
                    v_sum[c] = Q6_Vw_vrmpyacc_VwVubRb(v_sum[c], v_W1, (int32_t) l1d[c][kt].a[i * 2 + 1]);
                }
            }

            const HVX_Vector v_scale_w = vptr[4];
            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) {
                const HVX_Vector v_scale = hvx_vec_mul_f16_f16_to_f32_lower32(v_scale_w, Q6_V_vsplat_R((int32_t) l1d[c][kt].scale_pair));
                v_acc[c] = hvx_vec_add_f32_f32(v_acc[c], hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(v_sum[c]), v_scale));
            }
        }
    }

    for (uint32_t c = 0; c < n_cols; c++) {
        store_row(s + c * 128, valid_rows, v_acc[c], sz);
    }
}

static void tiled_vec_dot_q4_0_32x3(const uint32_t n, uint8_t * restrict s, const void * restrict vx, const uint8_t * restrict vy, size_t vy_stride, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_q4_0_32xn_impl(3, n, s, vx, vy, vy_stride, valid_rows, sz, store_row);
}

static void tiled_vec_dot_q4_0_32x4(const uint32_t n, uint8_t * restrict s, const void * restrict vx, const uint8_t * restrict vy, size_t vy_stride, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_q4_0_32xn_impl(4, n, s, vx, vy, vy_stride, valid_rows, sz, store_row);
}

static void tiled_vec_dot_q4_0_32x1_packed(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q      = vy;

    HVX_Vector       v_sum_qf = Q6_V_vzero();
    const HVX_Vector mask_h4  = Q6_Vb_vsplat_R(0x0F);
    hvx_tiled_q8_tile_t l1d[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    // 2 packed Q4_0 k-tiles = 2 * 576 = 1152 B = 9 aligned HVX vectors
    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d, y_q, k0, cnt);

        for (uint32_t kt = 0; kt < cnt; kt += 2) {
            const HVX_Vector * restrict vp = (const HVX_Vector *) (tile_ptr + ((k0 + kt) >> 1) * 1152u);
            const hvx_tiled_q8_tile_t * restrict t0 = &l1d[kt + 0];
            const hvx_tiled_q8_tile_t * restrict t1 = &l1d[kt + 1];

            const HVX_Vector v_sum0        = accum_4bit_u4_32x1(vp, t0->a, Q6_V_vsplat_R(t0->aux0));
            const HVX_Vector v4            = vp[4];
            const HVX_Vector v_scale_comb0 = hvx_vec_mul_f16_f16_to_f32_lower32(v4, Q6_V_vsplat_R((int32_t) t0->scale_pair));
            v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_sum0), v_scale_comb0));

            HVX_Vector v_s0   = Q6_V_vsplat_R(t1->aux0);
            HVX_Vector v_s1   = Q6_V_vzero();
            HVX_Vector v_prev = v4;
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const HVX_Vector v_next = vp[5 + i];
                const HVX_Vector v_src  = Q6_V_valign_VVR(v_next, v_prev, 64);
                v_prev = v_next;
                const HVX_Vector v_W0 = Q6_V_vand_VV(v_src, mask_h4);
                const HVX_Vector v_W1 = Q6_Vub_vlsr_VubR(v_src, 4);
                v_s0 = Q6_Vw_vrmpyacc_VwVubRb(v_s0, v_W0, (int32_t) t1->a[i * 2 + 0]);
                v_s1 = Q6_Vw_vrmpyacc_VwVubRb(v_s1, v_W1, (int32_t) t1->a[i * 2 + 1]);
            }
            const HVX_Vector v_sum1        = Q6_Vw_vadd_VwVw(v_s0, v_s1);
            const HVX_Vector v_scale_w1    = Q6_V_vror_VR(v_prev, 64);
            const HVX_Vector v_scale_comb1 = hvx_vec_mul_f16_f16_to_f32_lower32(v_scale_w1, Q6_V_vsplat_R((int32_t) t1->scale_pair));
            v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_sum1), v_scale_comb1));
        }
    }

    store_row(s, valid_rows, Q6_Vsf_equals_Vqf32(v_sum_qf), sz);
}

static void tiled_vec_dot_q4_0_32x2_packed(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q     = vy0;
    const uint8_t * restrict y1_q     = vy1;

    // Keep outer accumulators in IEEE FP32 across hvx_tiled_q8_stage_l1d to prevent QF32 stack-spill zero-row corruption
    HVX_Vector v_acc_sf_c0 = Q6_V_vzero();
    HVX_Vector v_acc_sf_c1 = Q6_V_vzero();
    hvx_tiled_q8_tile_t l1d0[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));
    hvx_tiled_q8_tile_t l1d1[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d0, y0_q, k0, cnt);
        hvx_tiled_q8_stage_l1d(l1d1, y1_q, k0, cnt);

        const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
        HVX_Vector v_chunk_qf_c0 = Q6_V_vzero();
        HVX_Vector v_chunk_qf_c1 = Q6_V_vzero();
        for (uint32_t kt = 0; kt < cnt; kt += 2) {
            const HVX_Vector * restrict vp = (const HVX_Vector *) (tile_ptr + ((k0 + kt) >> 1) * 1152u);
            const hvx_tiled_q8_tile_t * restrict t00 = &l1d0[kt + 0];
            const hvx_tiled_q8_tile_t * restrict t10 = &l1d1[kt + 0];
            const hvx_tiled_q8_tile_t * restrict t01 = &l1d0[kt + 1];
            const hvx_tiled_q8_tile_t * restrict t11 = &l1d1[kt + 1];

            const HVX_VectorPair v_sums0 = accum_4bit_u4_32x2(vp, t00->a, t10->a, Q6_V_vsplat_R(t00->aux0), Q6_V_vsplat_R(t10->aux0));
            const HVX_Vector     v4      = vp[4];
            const HVX_Vector     v_sc0_0 = hvx_vec_mul_f16_f16_to_f32_lower32(v4, Q6_V_vsplat_R((int32_t) t00->scale_pair));
            const HVX_Vector     v_sc1_0 = hvx_vec_mul_f16_f16_to_f32_lower32(v4, Q6_V_vsplat_R((int32_t) t10->scale_pair));
            v_chunk_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf_c0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(v_sums0)), v_sc0_0));
            v_chunk_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf_c1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(v_sums0)), v_sc1_0));

            HVX_Vector v_s0   = Q6_V_vsplat_R(t01->aux0);
            HVX_Vector v_s1   = Q6_V_vsplat_R(t11->aux0);
            HVX_Vector v_prev = v4;
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const HVX_Vector v_next = vp[5 + i];
                const HVX_Vector v_src  = Q6_V_valign_VVR(v_next, v_prev, 64);
                v_prev = v_next;
                const HVX_Vector v_W0 = Q6_V_vand_VV(v_src, mask_h4);
                const HVX_Vector v_W1 = Q6_Vub_vlsr_VubR(v_src, 4);
                v_s0 = Q6_Vw_vrmpyacc_VwVubRb(v_s0, v_W0, (int32_t) t01->a[i * 2 + 0]);
                v_s0 = Q6_Vw_vrmpyacc_VwVubRb(v_s0, v_W1, (int32_t) t01->a[i * 2 + 1]);
                v_s1 = Q6_Vw_vrmpyacc_VwVubRb(v_s1, v_W0, (int32_t) t11->a[i * 2 + 0]);
                v_s1 = Q6_Vw_vrmpyacc_VwVubRb(v_s1, v_W1, (int32_t) t11->a[i * 2 + 1]);
            }
            const HVX_Vector v_scale_w1 = Q6_V_vror_VR(v_prev, 64);
            const HVX_Vector v_sc0_1    = hvx_vec_mul_f16_f16_to_f32_lower32(v_scale_w1, Q6_V_vsplat_R((int32_t) t01->scale_pair));
            const HVX_Vector v_sc1_1    = hvx_vec_mul_f16_f16_to_f32_lower32(v_scale_w1, Q6_V_vsplat_R((int32_t) t11->scale_pair));
            v_chunk_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf_c0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_s0), v_sc0_1));
            v_chunk_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf_c1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_s1), v_sc1_1));
        }
        v_acc_sf_c0 = hvx_tiled_acc_f32(v_acc_sf_c0, v_chunk_qf_c0);
        v_acc_sf_c1 = hvx_tiled_acc_f32(v_acc_sf_c1, v_chunk_qf_c1);
    }

    store_row(s0, valid_rows, v_acc_sf_c0, sz0);
    store_row(s1, valid_rows, v_acc_sf_c1, sz1);
}

static void tiled_vec_dot_q4_1_32x1(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;

    HVX_Vector v_sum_float = Q6_V_vzero();
    hvx_tiled_q8_tile_t l1d[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d, y_q, k0, cnt);

        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (k0 + kt) * 640);
            const hvx_tiled_q8_tile_t * restrict t = &l1d[kt];

            HVX_Vector v_sum_sf = Q6_Vsf_equals_Vw(accum_4bit_u4_32x1(vptr, t->a, Q6_V_vzero()));
            HVX_VectorPair p_so = hvx_tiled_mul_f16_pair_to_f32(vptr[4], Q6_V_vsplat_R((int32_t) t->scale_pair));
            HVX_Vector v_tile   = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(v_sum_sf, Q6_V_lo_W(p_so)), Q6_V_hi_W(p_so));
            v_sum_float = hvx_vec_add_f32_f32(v_sum_float, hvx_vec_mul_f32_f32(v_tile, Q6_V_vsplat_R(t->aux0)));
        }
    }

    store_row(s, valid_rows, v_sum_float, sz);
}

static void tiled_vec_dot_q4_1_32x2(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q = vy0;
    const uint8_t * restrict y1_q = vy1;

    HVX_Vector v_acc_sf_c0 = Q6_V_vzero();
    HVX_Vector v_acc_sf_c1 = Q6_V_vzero();
    hvx_tiled_q8_tile_t l1d0[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));
    hvx_tiled_q8_tile_t l1d1[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d0, y0_q, k0, cnt);
        hvx_tiled_q8_stage_l1d(l1d1, y1_q, k0, cnt);

        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (k0 + kt) * 640);
            const hvx_tiled_q8_tile_t * restrict t0 = &l1d0[kt];
            const hvx_tiled_q8_tile_t * restrict t1 = &l1d1[kt];

            HVX_VectorPair v_sums = accum_4bit_u4_32x2(vptr, t0->a, t1->a, Q6_V_vzero(), Q6_V_vzero());
            HVX_Vector v_sum_sf_c0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(v_sums));
            HVX_Vector v_sum_sf_c1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(v_sums));

            HVX_Vector v_so = vptr[4];
            HVX_VectorPair p_so0 = hvx_tiled_mul_f16_pair_to_f32(v_so, Q6_V_vsplat_R((int32_t) t0->scale_pair));
            HVX_VectorPair p_so1 = hvx_tiled_mul_f16_pair_to_f32(v_so, Q6_V_vsplat_R((int32_t) t1->scale_pair));

            HVX_Vector q_tile0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_sum_sf_c0, Q6_V_lo_W(p_so0)), Q6_V_hi_W(p_so0));
            HVX_Vector q_tile1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_sum_sf_c1, Q6_V_lo_W(p_so1)), Q6_V_hi_W(p_so1));
            v_acc_sf_c0 = hvx_tiled_acc_f32(v_acc_sf_c0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(q_tile0), Q6_V_vsplat_R(t0->aux0)));
            v_acc_sf_c1 = hvx_tiled_acc_f32(v_acc_sf_c1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(q_tile1), Q6_V_vsplat_R(t1->aux0)));
        }
    }

    store_row(s0, valid_rows, v_acc_sf_c0, sz0);
    store_row(s1, valid_rows, v_acc_sf_c1, sz1);
}

static void tiled_vec_dot_q8_0_32x1(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;

    HVX_Vector v_sum_qf = Q6_V_vzero();
    hvx_tiled_q8_tile_t l1d[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d, y_q, k0, cnt);

        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (k0 + kt) * 1152);
            const hvx_tiled_q8_tile_t * restrict t = &l1d[kt];

            HVX_Vector v_sum_sf = Q6_Vsf_equals_Vw(accum_q8_0_32x1(vptr, t->a));
            HVX_Vector v_scale_comb = hvx_vec_mul_f16_f16_to_f32_lower32(vptr[8], Q6_V_vsplat_R((int32_t) t->scale_pair));
            v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, Q6_Vqf32_vmpy_VsfVsf(v_sum_sf, v_scale_comb));
        }
    }

    store_row(s, valid_rows, Q6_Vsf_equals_Vqf32(v_sum_qf), sz);
}

static void tiled_vec_dot_q8_0_32x2(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q = vy0;
    const uint8_t * restrict y1_q = vy1;

    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    hvx_tiled_q8_tile_t l1d0[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));
    hvx_tiled_q8_tile_t l1d1[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d0, y0_q, k0, cnt);
        hvx_tiled_q8_stage_l1d(l1d1, y1_q, k0, cnt);

        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (k0 + kt) * 1152);
            const hvx_tiled_q8_tile_t * restrict t0 = &l1d0[kt];
            const hvx_tiled_q8_tile_t * restrict t1 = &l1d1[kt];

            HVX_VectorPair v_sums = accum_q8_0_32x2(vptr, t0->a, t1->a);
            HVX_Vector v_sum_sf_c0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(v_sums));
            HVX_Vector v_sum_sf_c1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(v_sums));

            HVX_Vector v_scale_w = vptr[8];
            HVX_Vector v_scale_comb_c0 = hvx_vec_mul_f16_f16_to_f32_lower32(v_scale_w, Q6_V_vsplat_R((int32_t) t0->scale_pair));
            HVX_Vector v_scale_comb_c1 = hvx_vec_mul_f16_f16_to_f32_lower32(v_scale_w, Q6_V_vsplat_R((int32_t) t1->scale_pair));

            v_sum_float_c0 = hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vec_mul_f32_f32(v_sum_sf_c0, v_scale_comb_c0));
            v_sum_float_c1 = hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vec_mul_f32_f32(v_sum_sf_c1, v_scale_comb_c1));
        }
    }

    store_row(s0, valid_rows, v_sum_float_c0, sz0);
    store_row(s1, valid_rows, v_sum_float_c1, sz1);
}

static void tiled_vec_dot_q8_0_32x1_packed(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q      = vy;

    HVX_Vector v_sum_qf = Q6_V_vzero();
    hvx_tiled_q8_tile_t l1d[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    // 2 packed Q8_0 k-tiles = 2 * 1088 = 2176 B = 17 aligned HVX vectors
    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d, y_q, k0, cnt);

        for (uint32_t kt = 0; kt < cnt; kt += 2) {
            const HVX_Vector * restrict vp = (const HVX_Vector *) (tile_ptr + ((k0 + kt) >> 1) * 2176u);
            const hvx_tiled_q8_tile_t * restrict t0 = &l1d[kt + 0];
            const hvx_tiled_q8_tile_t * restrict t1 = &l1d[kt + 1];

            const HVX_Vector v_sum0        = accum_q8_0_32x1(vp, t0->a);
            const HVX_Vector v8            = vp[8];
            const HVX_Vector v_scale_comb0 = hvx_vec_mul_f16_f16_to_f32_lower32(v8, Q6_V_vsplat_R((int32_t) t0->scale_pair));
            v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_sum0), v_scale_comb0));

            HVX_Vector v_sum1 = Q6_V_vzero();
            HVX_Vector v_prev = v8;
            #pragma unroll
            for (int g = 0; g < 8; g++) {
                const HVX_Vector v_next = vp[9 + g];
                const HVX_Vector v_w    = Q6_V_valign_VVR(v_next, v_prev, 64);
                v_prev = v_next;
                v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_w, Q6_V_vsplat_R((int32_t) t1->a[g]));
            }
            const HVX_Vector v_scale_w1    = Q6_V_vror_VR(v_prev, 64);
            const HVX_Vector v_scale_comb1 = hvx_vec_mul_f16_f16_to_f32_lower32(v_scale_w1, Q6_V_vsplat_R((int32_t) t1->scale_pair));
            v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_sum1), v_scale_comb1));
        }
    }

    store_row(s, valid_rows, Q6_Vsf_equals_Vqf32(v_sum_qf), sz);
}

static void tiled_vec_dot_q8_0_32x2_packed(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q     = vy0;
    const uint8_t * restrict y1_q     = vy1;

    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    hvx_tiled_q8_tile_t l1d0[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));
    hvx_tiled_q8_tile_t l1d1[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d0, y0_q, k0, cnt);
        hvx_tiled_q8_stage_l1d(l1d1, y1_q, k0, cnt);

        for (uint32_t kt = 0; kt < cnt; kt += 2) {
            const HVX_Vector * restrict vp = (const HVX_Vector *) (tile_ptr + ((k0 + kt) >> 1) * 2176u);
            const hvx_tiled_q8_tile_t * restrict t00 = &l1d0[kt + 0];
            const hvx_tiled_q8_tile_t * restrict t10 = &l1d1[kt + 0];
            const hvx_tiled_q8_tile_t * restrict t01 = &l1d0[kt + 1];
            const hvx_tiled_q8_tile_t * restrict t11 = &l1d1[kt + 1];

            const HVX_VectorPair v_sums0 = accum_q8_0_32x2(vp, t00->a, t10->a);
            const HVX_Vector     v8      = vp[8];
            const HVX_Vector     v_sc0_0 = hvx_vec_mul_f16_f16_to_f32_lower32(v8, Q6_V_vsplat_R((int32_t) t00->scale_pair));
            const HVX_Vector     v_sc1_0 = hvx_vec_mul_f16_f16_to_f32_lower32(v8, Q6_V_vsplat_R((int32_t) t10->scale_pair));
            v_sum_float_c0 = hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_lo_W(v_sums0)), v_sc0_0));
            v_sum_float_c1 = hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(Q6_V_hi_W(v_sums0)), v_sc1_0));

            HVX_Vector v_s0   = Q6_V_vzero();
            HVX_Vector v_s1   = Q6_V_vzero();
            HVX_Vector v_prev = v8;
            #pragma unroll
            for (int g = 0; g < 8; g++) {
                const HVX_Vector v_next = vp[9 + g];
                const HVX_Vector v_w    = Q6_V_valign_VVR(v_next, v_prev, 64);
                v_prev = v_next;
                v_s0 = Q6_Vw_vrmpyacc_VwVbVb(v_s0, v_w, Q6_V_vsplat_R((int32_t) t01->a[g]));
                v_s1 = Q6_Vw_vrmpyacc_VwVbVb(v_s1, v_w, Q6_V_vsplat_R((int32_t) t11->a[g]));
            }
            const HVX_Vector v_scale_w1 = Q6_V_vror_VR(v_prev, 64);
            const HVX_Vector v_sc0_1    = hvx_vec_mul_f16_f16_to_f32_lower32(v_scale_w1, Q6_V_vsplat_R((int32_t) t01->scale_pair));
            const HVX_Vector v_sc1_1    = hvx_vec_mul_f16_f16_to_f32_lower32(v_scale_w1, Q6_V_vsplat_R((int32_t) t11->scale_pair));
            v_sum_float_c0 = hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(v_s0), v_sc0_1));
            v_sum_float_c1 = hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(v_s1), v_sc1_1));
        }
    }

    store_row(s0, valid_rows, v_sum_float_c0, sz0);
    store_row(s1, valid_rows, v_sum_float_c1, sz1);
}

static void tiled_vec_dot_q5_0_32x1(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;

    HVX_Vector v_sum_qf = Q6_V_vzero();
    hvx_tiled_q8_tile_t l1d[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d, y_q, k0, cnt);

        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (k0 + kt) * 768);
            const hvx_tiled_q8_tile_t * restrict t = &l1d[kt];

            HVX_Vector v_sum_sf = Q6_Vsf_equals_Vw(accum_q5_0_32x1(vptr, t->a));
            HVX_Vector v_scale_comb = hvx_vec_mul_f16_f16_to_f32_lower32(vptr[5], Q6_V_vsplat_R((int32_t) t->scale_pair));
            v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, Q6_Vqf32_vmpy_VsfVsf(v_sum_sf, v_scale_comb));
        }
    }

    store_row(s, valid_rows, Q6_Vsf_equals_Vqf32(v_sum_qf), sz);
}

static void tiled_vec_dot_q5_0_32x2(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q = vy0;
    const uint8_t * restrict y1_q = vy1;

    HVX_Vector v_acc_sf_c0 = Q6_V_vzero();
    HVX_Vector v_acc_sf_c1 = Q6_V_vzero();
    hvx_tiled_q8_tile_t l1d0[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));
    hvx_tiled_q8_tile_t l1d1[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d0, y0_q, k0, cnt);
        hvx_tiled_q8_stage_l1d(l1d1, y1_q, k0, cnt);

        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (k0 + kt) * 768);
            const hvx_tiled_q8_tile_t * restrict t0 = &l1d0[kt];
            const hvx_tiled_q8_tile_t * restrict t1 = &l1d1[kt];

            HVX_VectorPair v_sums = accum_q5_0_32x2(vptr, t0->a, t1->a);
            HVX_Vector v_sum_sf_c0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(v_sums));
            HVX_Vector v_sum_sf_c1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(v_sums));

            HVX_Vector v_scale_w = vptr[5];
            HVX_Vector v_scale_comb_c0 = hvx_vec_mul_f16_f16_to_f32_lower32(v_scale_w, Q6_V_vsplat_R((int32_t) t0->scale_pair));
            HVX_Vector v_scale_comb_c1 = hvx_vec_mul_f16_f16_to_f32_lower32(v_scale_w, Q6_V_vsplat_R((int32_t) t1->scale_pair));

            v_acc_sf_c0 = hvx_tiled_acc_f32(v_acc_sf_c0, Q6_Vqf32_vmpy_VsfVsf(v_sum_sf_c0, v_scale_comb_c0));
            v_acc_sf_c1 = hvx_tiled_acc_f32(v_acc_sf_c1, Q6_Vqf32_vmpy_VsfVsf(v_sum_sf_c1, v_scale_comb_c1));
        }
    }

    store_row(s0, valid_rows, v_acc_sf_c0, sz0);
    store_row(s1, valid_rows, v_acc_sf_c1, sz1);
}

static void tiled_vec_dot_q5_k_32x1(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;

    HVX_Vector v_sum_qf = Q6_V_vzero();
    hvx_tiled_q8_tile_t l1d[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d, y_q, k0, cnt);

        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (k0 + kt) * 768);
            const hvx_tiled_q8_tile_t * restrict t = &l1d[kt];

            HVX_Vector v_sum_sf = Q6_Vsf_equals_Vw(accum_5bit_32x1(vptr, t->a));
            HVX_VectorPair p_so = hvx_tiled_mul_f16_pair_to_f32(vptr[4], Q6_V_vsplat_R((int32_t) t->scale_pair));
            HVX_Vector q_tile   = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_sum_sf, Q6_V_lo_W(p_so)), Q6_V_hi_W(p_so));
            v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(q_tile), Q6_V_vsplat_R(t->aux0)));
        }
    }

    store_row(s, valid_rows, Q6_Vsf_equals_Vqf32(v_sum_qf), sz);
}

static void tiled_vec_dot_q5_k_32x2(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q = vy0;
    const uint8_t * restrict y1_q = vy1;

    HVX_Vector v_acc_sf_c0 = Q6_V_vzero();
    HVX_Vector v_acc_sf_c1 = Q6_V_vzero();
    hvx_tiled_q8_tile_t l1d0[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));
    hvx_tiled_q8_tile_t l1d1[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d0, y0_q, k0, cnt);
        hvx_tiled_q8_stage_l1d(l1d1, y1_q, k0, cnt);

        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (k0 + kt) * 768);
            const hvx_tiled_q8_tile_t * restrict t0 = &l1d0[kt];
            const hvx_tiled_q8_tile_t * restrict t1 = &l1d1[kt];

            HVX_VectorPair v_sums = accum_5bit_32x2(vptr, t0->a, t1->a);
            HVX_Vector v_sum_sf_c0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(v_sums));
            HVX_Vector v_sum_sf_c1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(v_sums));

            HVX_Vector v_so = vptr[4];
            HVX_VectorPair p_so0 = hvx_tiled_mul_f16_pair_to_f32(v_so, Q6_V_vsplat_R((int32_t) t0->scale_pair));
            HVX_VectorPair p_so1 = hvx_tiled_mul_f16_pair_to_f32(v_so, Q6_V_vsplat_R((int32_t) t1->scale_pair));

            HVX_Vector q_tile0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_sum_sf_c0, Q6_V_lo_W(p_so0)), Q6_V_hi_W(p_so0));
            HVX_Vector q_tile1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_sum_sf_c1, Q6_V_lo_W(p_so1)), Q6_V_hi_W(p_so1));
            v_acc_sf_c0 = hvx_tiled_acc_f32(v_acc_sf_c0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(q_tile0), Q6_V_vsplat_R(t0->aux0)));
            v_acc_sf_c1 = hvx_tiled_acc_f32(v_acc_sf_c1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(q_tile1), Q6_V_vsplat_R(t1->aux0)));
        }
    }

    store_row(s0, valid_rows, v_acc_sf_c0, sz0);
    store_row(s1, valid_rows, v_acc_sf_c1, sz1);
}

static void tiled_vec_dot_q6_k_32x1(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;

    HVX_Vector v_acc_sf = Q6_V_vzero();
    hvx_tiled_q8_tile_t l1d[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d, y_q, k0, cnt);

        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (k0 + kt) * 896);
            const hvx_tiled_q8_tile_t * restrict t = &l1d[kt];

            HVX_VectorPair v_sums  = accum_q6_k_32x1(vptr, t->a, Q6_V_vsplat_R(t->aux1), Q6_V_vsplat_R(t->aux2));
            HVX_VectorPair v_scale = hvx_vec_mul_f16_f16_to_f32_pair(vptr[6], Q6_V_vsplat_R((int32_t) t->scale_pair));
            HVX_Vector     q_tile  = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(v_sums)), Q6_V_lo_W(v_scale)),
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(v_sums)), Q6_V_hi_W(v_scale)));
            v_acc_sf = hvx_tiled_acc_f32(v_acc_sf, q_tile);
        }
    }

    store_row(s, valid_rows, v_acc_sf, sz);
}

static void tiled_vec_dot_q6_k_32x2(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q = vy0;
    const uint8_t * restrict y1_q = vy1;

    HVX_Vector v_acc_sf_c0 = Q6_V_vzero();
    HVX_Vector v_acc_sf_c1 = Q6_V_vzero();
    hvx_tiled_q8_tile_t l1d0[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));
    hvx_tiled_q8_tile_t l1d1[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d0, y0_q, k0, cnt);
        hvx_tiled_q8_stage_l1d(l1d1, y1_q, k0, cnt);

        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (k0 + kt) * 896);
            const hvx_tiled_q8_tile_t * restrict t0 = &l1d0[kt];
            const hvx_tiled_q8_tile_t * restrict t1 = &l1d1[kt];

            HVX_VectorPair v_sums0, v_sums1;
            accum_q6_k_32x2(vptr, t0->a, t1->a,
                            Q6_V_vsplat_R(t0->aux1), Q6_V_vsplat_R(t0->aux2),
                            Q6_V_vsplat_R(t1->aux1), Q6_V_vsplat_R(t1->aux2),
                            &v_sums0, &v_sums1);

            HVX_Vector v_sw = vptr[6];
            v_acc_sf_c0 = hvx_tiled_acc_f32(v_acc_sf_c0, scale_q6_k_32x1_qf(v_sums0, v_sw, Q6_V_vsplat_R((int32_t) t0->scale_pair)));
            v_acc_sf_c1 = hvx_tiled_acc_f32(v_acc_sf_c1, scale_q6_k_32x1_qf(v_sums1, v_sw, Q6_V_vsplat_R((int32_t) t1->scale_pair)));
        }
    }

    store_row(s0, valid_rows, v_acc_sf_c0, sz0);
    store_row(s1, valid_rows, v_acc_sf_c1, sz1);
}

static void tiled_vec_dot_q3_k_32x1(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;

    HVX_Vector v_sum_qf = Q6_V_vzero();
    hvx_tiled_q8_tile_t l1d[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d, y_q, k0, cnt);

        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (k0 + kt) * 512);
            const hvx_tiled_q8_tile_t * restrict t = &l1d[kt];

            HVX_VectorPair v_sums = accum_q3_k_32x1(vptr, t->a, Q6_V_vsplat_R(t->aux1 >> 3), Q6_V_vsplat_R(t->aux2 >> 3));
            v_sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf, scale_q6_k_32x1_qf(v_sums, vptr[3], Q6_V_vsplat_R((int32_t) t->scale_pair)));
        }
    }

    store_row(s, valid_rows, Q6_Vsf_equals_Vqf32(v_sum_qf), sz);
}

static void tiled_vec_dot_q3_k_32x2(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q = vy0;
    const uint8_t * restrict y1_q = vy1;

    HVX_Vector v_acc_sf_c0 = Q6_V_vzero();
    HVX_Vector v_acc_sf_c1 = Q6_V_vzero();
    hvx_tiled_q8_tile_t l1d0[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));
    hvx_tiled_q8_tile_t l1d1[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d0, y0_q, k0, cnt);
        hvx_tiled_q8_stage_l1d(l1d1, y1_q, k0, cnt);

        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (k0 + kt) * 512);
            const hvx_tiled_q8_tile_t * restrict t0 = &l1d0[kt];
            const hvx_tiled_q8_tile_t * restrict t1 = &l1d1[kt];

            HVX_VectorPair v_sums0, v_sums1;
            accum_q3_k_32x2(vptr, t0->a, t1->a,
                            Q6_V_vsplat_R(t0->aux1 >> 3), Q6_V_vsplat_R(t0->aux2 >> 3),
                            Q6_V_vsplat_R(t1->aux1 >> 3), Q6_V_vsplat_R(t1->aux2 >> 3),
                            &v_sums0, &v_sums1);

            HVX_Vector v_sw = vptr[3];
            v_acc_sf_c0 = hvx_tiled_acc_f32(v_acc_sf_c0, scale_q6_k_32x1_qf(v_sums0, v_sw, Q6_V_vsplat_R((int32_t) t0->scale_pair)));
            v_acc_sf_c1 = hvx_tiled_acc_f32(v_acc_sf_c1, scale_q6_k_32x1_qf(v_sums1, v_sw, Q6_V_vsplat_R((int32_t) t1->scale_pair)));
        }
    }

    store_row(s0, valid_rows, v_acc_sf_c0, sz0);
    store_row(s1, valid_rows, v_acc_sf_c1, sz1);
}

// IQ2_XS / IQ1_S tiles: the Q3_K kernels with the code mapped through lut
static inline void tiled_vec_dot_lut3_32x1(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row, const uint8_t * restrict lut_bytes) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;

    HVX_Vector v_sum_float = Q6_V_vzero();
    HVX_Vector lut = *(const HVX_Vector *) lut_bytes;
    hvx_tiled_q8_tile_t l1d[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d, y_q, k0, cnt);

        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (k0 + kt) * 512);
            const hvx_tiled_q8_tile_t * restrict t = &l1d[kt];

            HVX_VectorPair v_sums = accum_lut3_32x1(vptr, t->a, lut);
            v_sum_float = hvx_vec_add_f32_f32(v_sum_float, scale_q6_k_32x1(v_sums, vptr[3], Q6_V_vsplat_R((int32_t) t->scale_pair)));
        }
    }

    store_row(s, valid_rows, v_sum_float, sz);
}

static inline void tiled_vec_dot_lut3_32x2(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row, const uint8_t * restrict lut_bytes) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q = vy0;
    const uint8_t * restrict y1_q = vy1;

    HVX_Vector v_acc_sf_c0 = Q6_V_vzero();
    HVX_Vector v_acc_sf_c1 = Q6_V_vzero();
    HVX_Vector lut = *(const HVX_Vector *) lut_bytes;
    hvx_tiled_q8_tile_t l1d0[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));
    hvx_tiled_q8_tile_t l1d1[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d0, y0_q, k0, cnt);
        hvx_tiled_q8_stage_l1d(l1d1, y1_q, k0, cnt);

        HVX_Vector v_chunk_qf_c0 = Q6_V_vzero();
        HVX_Vector v_chunk_qf_c1 = Q6_V_vzero();
        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (k0 + kt) * 512);
            const hvx_tiled_q8_tile_t * restrict t0 = &l1d0[kt];
            const hvx_tiled_q8_tile_t * restrict t1 = &l1d1[kt];

            HVX_VectorPair v_sums0, v_sums1;
            accum_lut3_32x2(vptr, t0->a, t1->a, lut, &v_sums0, &v_sums1);

            HVX_Vector v_sw = vptr[3];
            v_chunk_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf_c0, scale_q6_k_32x1_qf(v_sums0, v_sw, Q6_V_vsplat_R((int32_t) t0->scale_pair)));
            v_chunk_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf_c1, scale_q6_k_32x1_qf(v_sums1, v_sw, Q6_V_vsplat_R((int32_t) t1->scale_pair)));
        }
        v_acc_sf_c0 = hvx_tiled_acc_f32(v_acc_sf_c0, v_chunk_qf_c0);
        v_acc_sf_c1 = hvx_tiled_acc_f32(v_acc_sf_c1, v_chunk_qf_c1);
    }

    store_row(s0, valid_rows, v_acc_sf_c0, sz0);
    store_row(s1, valid_rows, v_acc_sf_c1, sz1);
}

static void tiled_vec_dot_iq2_32x1(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_lut3_32x1(n, s, vx, vy, valid_rows, sz, store_row, kvalues_iq2_lut);
}

static void tiled_vec_dot_iq2_32x2(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_lut3_32x2(n, s0, s1, vx, vy0, vy1, valid_rows, sz0, sz1, store_row, kvalues_iq2_lut);
}

static void tiled_vec_dot_iq1_32x1(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_lut3_32x1(n, s, vx, vy, valid_rows, sz, store_row, kvalues_iq1_lut);
}

static void tiled_vec_dot_iq1_32x2(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_lut3_32x2(n, s0, s1, vx, vy0, vy1, valid_rows, sz0, sz1, store_row, kvalues_iq1_lut);
}

static void tiled_vec_dot_q2_k_32x1(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;

    HVX_Vector v_acc_sf = Q6_V_vzero();
    hvx_tiled_q8_tile_t l1d[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d, y_q, k0, cnt);

        HVX_Vector v_chunk_qf = Q6_V_vzero();
        for (uint32_t sb = 0; sb < cnt; sb += 8) {
            HVX_Vector v_isum = Q6_V_vzero();
            HVX_Vector v_msum = Q6_V_vzero();
            HVX_Vector v_dd   = Q6_V_vzero();
            const uint8_t * restrict sb_ptr = tile_ptr + (k0 + sb) * 384;

            for (uint32_t kt = 0; kt < 8; kt++) {
                const HVX_Vector * restrict vptr = (const HVX_Vector *) (sb_ptr + kt * 384);
                const hvx_tiled_q8_tile_t * restrict t = &l1d[sb + kt];
                HVX_Vector v_raw = vptr[2];

                // bytes 64..79 of v_raw hold this tile's 16B [d, -dmin] slice; stream into v_dd in 1 pass
                v_dd = Q6_V_valign_VVR(Q6_V_vror_VR(v_raw, 64), v_dd, 16);

                HVX_Vector v_sc2, v_mn2;
                q2_k_scale_pairs_vec(v_raw, &v_sc2, &v_mn2);
                q2_k_int_accum(accum_q2_k_32x1(vptr, t->a), v_sc2, v_mn2,
                               Q6_V_vsplat_R((int32_t) t->scale_pair), &v_isum, &v_msum);
            }
            v_chunk_qf = Q6_Vqf32_vadd_Vqf32Vqf32(
                v_chunk_qf,
                q2_k_int_scale_shuff_qf(v_isum, v_msum, Q6_Vh_vshuff_Vh(v_dd), Q6_V_vsplat_R(l1d[sb].aux0)));
        }
        v_acc_sf = hvx_tiled_acc_f32(v_acc_sf, v_chunk_qf);
    }

    store_row(s, valid_rows, v_acc_sf, sz);
}

static void tiled_vec_dot_q2_k_32x2(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q = vy0;
    const uint8_t * restrict y1_q = vy1;

    HVX_Vector v_acc_sf_c0 = Q6_V_vzero();
    HVX_Vector v_acc_sf_c1 = Q6_V_vzero();
    hvx_tiled_q8_tile_t l1d0[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));
    hvx_tiled_q8_tile_t l1d1[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d0, y0_q, k0, cnt);
        hvx_tiled_q8_stage_l1d(l1d1, y1_q, k0, cnt);

        HVX_Vector v_chunk_qf0 = Q6_V_vzero();
        HVX_Vector v_chunk_qf1 = Q6_V_vzero();
        for (uint32_t sb = 0; sb < cnt; sb += 8) {
            HVX_Vector v_isum0 = Q6_V_vzero();
            HVX_Vector v_msum0 = Q6_V_vzero();
            HVX_Vector v_isum1 = Q6_V_vzero();
            HVX_Vector v_msum1 = Q6_V_vzero();
            HVX_Vector v_dd    = Q6_V_vzero();
            const uint8_t * restrict sb_ptr = tile_ptr + (k0 + sb) * 384;

            for (uint32_t kt = 0; kt < 8; kt++) {
                const HVX_Vector * restrict vptr = (const HVX_Vector *) (sb_ptr + kt * 384);
                const hvx_tiled_q8_tile_t * restrict t0 = &l1d0[sb + kt];
                const hvx_tiled_q8_tile_t * restrict t1 = &l1d1[sb + kt];
                HVX_Vector v_raw = vptr[2];

                v_dd = Q6_V_valign_VVR(Q6_V_vror_VR(v_raw, 64), v_dd, 16);

                HVX_Vector v_sc2, v_mn2;
                q2_k_scale_pairs_vec(v_raw, &v_sc2, &v_mn2);

                HVX_VectorPair v_sums0, v_sums1;
                accum_q2_k_32x2(vptr, t0->a, t1->a, &v_sums0, &v_sums1);
                q2_k_int_accum(v_sums0, v_sc2, v_mn2, Q6_V_vsplat_R((int32_t) t0->scale_pair), &v_isum0, &v_msum0);
                q2_k_int_accum(v_sums1, v_sc2, v_mn2, Q6_V_vsplat_R((int32_t) t1->scale_pair), &v_isum1, &v_msum1);
            }
            HVX_Vector v_dd_shuff = Q6_Vh_vshuff_Vh(v_dd);
            v_chunk_qf0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf0, q2_k_int_scale_shuff_qf(v_isum0, v_msum0, v_dd_shuff, Q6_V_vsplat_R(l1d0[sb].aux0)));
            v_chunk_qf1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf1, q2_k_int_scale_shuff_qf(v_isum1, v_msum1, v_dd_shuff, Q6_V_vsplat_R(l1d1[sb].aux0)));
        }
        v_acc_sf_c0 = hvx_tiled_acc_f32(v_acc_sf_c0, v_chunk_qf0);
        v_acc_sf_c1 = hvx_tiled_acc_f32(v_acc_sf_c1, v_chunk_qf1);
    }

    store_row(s0, valid_rows, v_acc_sf_c0, sz0);
    store_row(s1, valid_rows, v_acc_sf_c1, sz1);
}

// 8 packed Q2_K tiles = 8 * 336 = 2688 B = 21 aligned HVX vectors (1D burst DMA)
static inline __attribute__((always_inline)) void q2_k_load_packed_tile(
    const HVX_Vector * restrict vp,
    uint32_t kt,
    HVX_Vector * restrict v0,
    HVX_Vector * restrict v1,
    HVX_Vector * restrict v_raw
) {
    const uint32_t   vi  = (kt * 21u) >> 3;
    const uint32_t   off = ((kt * 5u) & 7u) << 4;
    const HVX_Vector a   = vp[vi + 0u];
    const HVX_Vector b   = vp[vi + 1u];
    const HVX_Vector c   = vp[vi + 2u];
    *v0    = (off == 0u) ? a : Q6_V_valign_VVR(b, a, off);
    *v1    = (off == 0u) ? b : Q6_V_valign_VVR(c, b, off);
    *v_raw = (off == 0u) ? c : ((off <= 48u) ? Q6_V_vror_VR(c, off) : Q6_V_valign_VVR(vp[vi + 3u], c, off));
}

static void tiled_vec_dot_q2_k_32x1_packed(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q      = vy;

    HVX_Vector v_acc_sf = Q6_V_vzero();
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    hvx_tiled_q8_tile_t l1d[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d, y_q, k0, cnt);

        HVX_Vector v_chunk_qf = Q6_V_vzero();
        for (uint32_t sb = 0; sb < cnt; sb += 8) {
            HVX_Vector v_isum = Q6_V_vzero();
            HVX_Vector v_msum = Q6_V_vzero();
            HVX_Vector v_dd   = Q6_V_vzero();
            const HVX_Vector * restrict vp = (const HVX_Vector *) (tile_ptr + ((k0 + sb) >> 3) * 2688u);

            #pragma unroll
            for (uint32_t kt = 0; kt < 8; kt++) {
                HVX_Vector v0, v1, v_raw;
                q2_k_load_packed_tile(vp, kt, &v0, &v1, &v_raw);
                const hvx_tiled_q8_tile_t * restrict t = &l1d[sb + kt];

                v_dd = Q6_V_valign_VVR(Q6_V_vror_VR(v_raw, 64), v_dd, 16);

                HVX_Vector v_sc2, v_mn2;
                q2_k_scale_pairs_vec(v_raw, &v_sc2, &v_mn2);
                q2_k_int_accum(accum_q2_k_32x1_vecs(v0, v1, t->a, mask_03), v_sc2, v_mn2,
                               Q6_V_vsplat_R((int32_t) t->scale_pair), &v_isum, &v_msum);
                asm volatile("" : "+v"(v_isum), "+v"(v_msum), "+v"(v_dd));
            }
            v_chunk_qf = Q6_Vqf32_vadd_Vqf32Vqf32(
                v_chunk_qf,
                q2_k_int_scale_shuff_qf(v_isum, v_msum, Q6_Vh_vshuff_Vh(v_dd), Q6_V_vsplat_R(l1d[sb].aux0)));
        }
        v_acc_sf = hvx_tiled_acc_f32(v_acc_sf, v_chunk_qf);
    }

    store_row(s, valid_rows, v_acc_sf, sz);
}

static void tiled_vec_dot_q2_k_32x2_packed(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q     = vy0;
    const uint8_t * restrict y1_q     = vy1;

    HVX_Vector v_acc_sf_c0 = Q6_V_vzero();
    HVX_Vector v_acc_sf_c1 = Q6_V_vzero();
    const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
    hvx_tiled_q8_tile_t l1d0[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));
    hvx_tiled_q8_tile_t l1d1[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d0, y0_q, k0, cnt);
        hvx_tiled_q8_stage_l1d(l1d1, y1_q, k0, cnt);

        HVX_Vector v_chunk_qf0 = Q6_V_vzero();
        HVX_Vector v_chunk_qf1 = Q6_V_vzero();
        for (uint32_t sb = 0; sb < cnt; sb += 8) {
            HVX_Vector v_isum0 = Q6_V_vzero();
            HVX_Vector v_msum0 = Q6_V_vzero();
            HVX_Vector v_isum1 = Q6_V_vzero();
            HVX_Vector v_msum1 = Q6_V_vzero();
            HVX_Vector v_dd    = Q6_V_vzero();
            const HVX_Vector * restrict vp = (const HVX_Vector *) (tile_ptr + ((k0 + sb) >> 3) * 2688u);

            #pragma unroll
            for (uint32_t kt = 0; kt < 8; kt++) {
                HVX_Vector v0, v1, v_raw;
                q2_k_load_packed_tile(vp, kt, &v0, &v1, &v_raw);
                const hvx_tiled_q8_tile_t * restrict t0 = &l1d0[sb + kt];
                const hvx_tiled_q8_tile_t * restrict t1 = &l1d1[sb + kt];

                v_dd = Q6_V_valign_VVR(Q6_V_vror_VR(v_raw, 64), v_dd, 16);

                HVX_Vector v_sc2, v_mn2;
                q2_k_scale_pairs_vec(v_raw, &v_sc2, &v_mn2);

                HVX_VectorPair v_sums0, v_sums1;
                accum_q2_k_32x2_vecs(v0, v1, t0->a, t1->a, mask_03, &v_sums0, &v_sums1);
                q2_k_int_accum(v_sums0, v_sc2, v_mn2, Q6_V_vsplat_R((int32_t) t0->scale_pair), &v_isum0, &v_msum0);
                q2_k_int_accum(v_sums1, v_sc2, v_mn2, Q6_V_vsplat_R((int32_t) t1->scale_pair), &v_isum1, &v_msum1);
                asm volatile("" : "+v"(v_isum0), "+v"(v_msum0), "+v"(v_isum1), "+v"(v_msum1), "+v"(v_dd));
            }
            const HVX_Vector v_dd_shuff = Q6_Vh_vshuff_Vh(v_dd);
            v_chunk_qf0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf0, q2_k_int_scale_shuff_qf(v_isum0, v_msum0, v_dd_shuff, Q6_V_vsplat_R(l1d0[sb].aux0)));
            v_chunk_qf1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf1, q2_k_int_scale_shuff_qf(v_isum1, v_msum1, v_dd_shuff, Q6_V_vsplat_R(l1d1[sb].aux0)));
        }
        v_acc_sf_c0 = hvx_tiled_acc_f32(v_acc_sf_c0, v_chunk_qf0);
        v_acc_sf_c1 = hvx_tiled_acc_f32(v_acc_sf_c1, v_chunk_qf1);
    }

    store_row(s0, valid_rows, v_acc_sf_c0, sz0);
    store_row(s1, valid_rows, v_acc_sf_c1, sz1);
}

static inline __attribute__((always_inline)) void tiled_vec_dot_q2_k_32xn_packed_impl(
    uint32_t n_cols,
    const uint32_t n,
    uint8_t * restrict s,
    const void * restrict vx,
    const uint8_t * restrict vy,
    size_t vy_stride,
    uint32_t valid_rows,
    const void * restrict sz,
    hvx_tiled_store_row_fn_t store_row
) {
    const uint8_t * restrict tile_ptr = vx;
    HVX_Vector v_acc[4];
    #pragma unroll
    for (uint32_t c = 0; c < n_cols; c++) {
        v_acc[c] = Q6_V_vzero();
    }
    hvx_tiled_q8_tile_t l1d[4][8] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += 8u) {
        #pragma clang loop unroll(disable)
        for (uint32_t c = 0; c < n_cols; c++) {
            hvx_tiled_q8_stage_l1d_compact(l1d[c], vy + c * vy_stride, k0, 8u);
        }

        const HVX_Vector mask_03 = Q6_Vb_vsplat_R(0x03);
        const HVX_Vector * restrict vp = (const HVX_Vector *) (tile_ptr + (k0 >> 3) * 2688u);
        HVX_Vector v_isum[4], v_msum[4];
        #pragma unroll
        for (uint32_t c = 0; c < n_cols; c++) {
            v_isum[c] = Q6_V_vzero();
            v_msum[c] = Q6_V_vzero();
        }
        HVX_Vector v_dd = Q6_V_vzero();

        #pragma clang loop unroll(disable)
        for (uint32_t kt = 0; kt < 8u; kt++) {
            HVX_Vector v0, v1, v_raw;
            q2_k_load_packed_tile(vp, kt, &v0, &v1, &v_raw);
            v_dd = Q6_V_valign_VVR(Q6_V_vror_VR(v_raw, 64), v_dd, 16);

            HVX_Vector v_sc2, v_mn2;
            q2_k_scale_pairs_vec(v_raw, &v_sc2, &v_mn2);

            HVX_Vector v_slo[4], v_shi[4];
            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) {
                v_slo[c] = Q6_V_vzero();
                v_shi[c] = Q6_V_vzero();
            }

            HVX_Vector w = Q6_V_vand_VV(v0, mask_03);
            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) v_slo[c] = Q6_Vw_vrmpyacc_VwVubRb(v_slo[c], w, (int32_t) l1d[c][kt].a[0]);
            w = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v0, 2), mask_03);
            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) v_slo[c] = Q6_Vw_vrmpyacc_VwVubRb(v_slo[c], w, (int32_t) l1d[c][kt].a[1]);
            w = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v0, 4), mask_03);
            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) v_slo[c] = Q6_Vw_vrmpyacc_VwVubRb(v_slo[c], w, (int32_t) l1d[c][kt].a[2]);
            w = Q6_Vub_vlsr_VubR(v0, 6);
            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) v_slo[c] = Q6_Vw_vrmpyacc_VwVubRb(v_slo[c], w, (int32_t) l1d[c][kt].a[3]);

            w = Q6_V_vand_VV(v1, mask_03);
            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) v_shi[c] = Q6_Vw_vrmpyacc_VwVubRb(v_shi[c], w, (int32_t) l1d[c][kt].a[4]);
            w = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v1, 2), mask_03);
            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) v_shi[c] = Q6_Vw_vrmpyacc_VwVubRb(v_shi[c], w, (int32_t) l1d[c][kt].a[5]);
            w = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v1, 4), mask_03);
            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) v_shi[c] = Q6_Vw_vrmpyacc_VwVubRb(v_shi[c], w, (int32_t) l1d[c][kt].a[6]);
            w = Q6_Vub_vlsr_VubR(v1, 6);
            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) v_shi[c] = Q6_Vw_vrmpyacc_VwVubRb(v_shi[c], w, (int32_t) l1d[c][kt].a[7]);

            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) {
                const HVX_Vector v_s2 = Q6_Vh_vshuffe_VhVh(v_shi[c], v_slo[c]);
                v_isum[c] = Q6_Vw_vdmpyacc_VwVhVh_sat(v_isum[c], v_s2, v_sc2);
                v_msum[c] = Q6_Vw_vdmpyacc_VwVhVh_sat(v_msum[c], v_mn2, Q6_V_vsplat_R((int32_t) l1d[c][kt].scale_pair));
            }
        }

        const HVX_Vector v_dd_shuff = Q6_Vh_vshuff_Vh(v_dd);
        #pragma unroll
        for (uint32_t c = 0; c < n_cols; c++) {
            v_acc[c] = hvx_tiled_acc_f32(v_acc[c], q2_k_int_scale_shuff_qf(v_isum[c], v_msum[c], v_dd_shuff, Q6_V_vsplat_R(l1d[c][0].aux0)));
        }
    }

    for (uint32_t c = 0; c < n_cols; c++) {
        store_row(s + c * 128, valid_rows, v_acc[c], sz);
    }
}

static void tiled_vec_dot_q2_k_32x3_packed(const uint32_t n, uint8_t * restrict s, const void * restrict vx, const uint8_t * restrict vy, size_t vy_stride, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_q2_k_32xn_packed_impl(3, n, s, vx, vy, vy_stride, valid_rows, sz, store_row);
}

static void tiled_vec_dot_q2_k_32x4_packed(const uint32_t n, uint8_t * restrict s, const void * restrict vx, const uint8_t * restrict vy, size_t vy_stride, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_q2_k_32xn_packed_impl(4, n, s, vx, vy, vy_stride, valid_rows, sz, store_row);
}

// One Q2_0 weight tile covers 64 k: act tiles 2 * kt and 2 * kt + 1, each 32 k wide (Q8_1)
static void tiled_vec_dot_q2_0_32x1(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;

    // Keep outer accumulator in IEEE FP32 across hvx_tiled_q8_stage_l1d to prevent QF32 stack-spill zero-row corruption
    HVX_Vector v_acc_sf = Q6_V_vzero();
    const HVX_Vector v_one_hf = hvx_vec_splat_f16(1.0);
    hvx_tiled_q8_tile_t l1d[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_weight_tiles = n / HTP_MM_WEIGHT_TILE_K_Q2_0;
    for (uint32_t k0 = 0; k0 < n_weight_tiles; k0 += 16u) {
        const uint32_t cnt = (k0 + 16u <= n_weight_tiles) ? 16u : (n_weight_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d, y_q, k0 * 2u, cnt * 2u);

        HVX_Vector v_chunk_qf = Q6_V_vzero();
        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (k0 + kt) * HTP_MM_WEIGHT_ALIGNED_TILE_SIZE_Q2_0);
            const hvx_tiled_q8_tile_t * restrict t0 = &l1d[kt * 2u + 0u];
            const hvx_tiled_q8_tile_t * restrict t1 = &l1d[kt * 2u + 1u];

            HVX_Vector v_sum0 = accum_q2_0_32x1(vptr + 0, t0->a, Q6_V_vsplat_R(t0->aux1));
            HVX_Vector v_t_qf = hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(v_sum0), (uint32_t) t0->aux0);
            HVX_Vector v_sum1 = accum_q2_0_32x1(vptr + 2, t1->a, Q6_V_vsplat_R(t1->aux1));
            v_t_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_t_qf, hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(v_sum1), (uint32_t) t1->aux0));

            v_chunk_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(v_t_qf, hvx_tiled_f16_to_qf32_lo(vptr[4], v_one_hf)));
        }
        v_acc_sf = hvx_tiled_acc_f32(v_acc_sf, v_chunk_qf);
    }

    store_row(s, valid_rows, v_acc_sf, sz);
}

static void tiled_vec_dot_q2_0_32x2(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q = vy0;
    const uint8_t * restrict y1_q = vy1;

    HVX_Vector v_acc_sf_c0 = Q6_V_vzero();
    HVX_Vector v_acc_sf_c1 = Q6_V_vzero();
    const HVX_Vector v_one_hf = hvx_vec_splat_f16(1.0);
    hvx_tiled_q8_tile_t l1d0[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));
    hvx_tiled_q8_tile_t l1d1[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_weight_tiles = n / HTP_MM_WEIGHT_TILE_K_Q2_0;
    for (uint32_t k0 = 0; k0 < n_weight_tiles; k0 += 16u) {
        const uint32_t cnt = (k0 + 16u <= n_weight_tiles) ? 16u : (n_weight_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d0, y0_q, k0 * 2u, cnt * 2u);
        hvx_tiled_q8_stage_l1d(l1d1, y1_q, k0 * 2u, cnt * 2u);

        HVX_Vector v_chunk_qf0 = Q6_V_vzero();
        HVX_Vector v_chunk_qf1 = Q6_V_vzero();
        #pragma clang loop unroll(disable)
        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (k0 + kt) * HTP_MM_WEIGHT_ALIGNED_TILE_SIZE_Q2_0);
            HVX_Vector v_t0_qf, v_t1_qf;
            {
                const hvx_tiled_q8_tile_t * restrict t0 = &l1d0[kt * 2u + 0u];
                const hvx_tiled_q8_tile_t * restrict t1 = &l1d1[kt * 2u + 0u];
                HVX_Vector v_sum_c0, v_sum_c1;
                accum_q2_0_32x2(vptr + 0, t0->a, t1->a, Q6_V_vsplat_R(t0->aux1), Q6_V_vsplat_R(t1->aux1), &v_sum_c0, &v_sum_c1);
                v_t0_qf = hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(v_sum_c0), (uint32_t) t0->aux0);
                v_t1_qf = hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(v_sum_c1), (uint32_t) t1->aux0);
            }
            {
                const hvx_tiled_q8_tile_t * restrict t0 = &l1d0[kt * 2u + 1u];
                const hvx_tiled_q8_tile_t * restrict t1 = &l1d1[kt * 2u + 1u];
                HVX_Vector v_sum_c0, v_sum_c1;
                accum_q2_0_32x2(vptr + 2, t0->a, t1->a, Q6_V_vsplat_R(t0->aux1), Q6_V_vsplat_R(t1->aux1), &v_sum_c0, &v_sum_c1);
                v_t0_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_t0_qf, hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(v_sum_c0), (uint32_t) t0->aux0));
                v_t1_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_t1_qf, hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(v_sum_c1), (uint32_t) t1->aux0));
            }
            const HVX_Vector v_dw_qf = hvx_tiled_f16_to_qf32_lo(vptr[4], v_one_hf);
            v_chunk_qf0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf0, Q6_Vqf32_vmpy_Vqf32Vqf32(v_t0_qf, v_dw_qf));
            v_chunk_qf1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf1, Q6_Vqf32_vmpy_Vqf32Vqf32(v_t1_qf, v_dw_qf));
        }
        v_acc_sf_c0 = hvx_tiled_acc_f32(v_acc_sf_c0, v_chunk_qf0);
        v_acc_sf_c1 = hvx_tiled_acc_f32(v_acc_sf_c1, v_chunk_qf1);
    }

    store_row(s0, valid_rows, v_acc_sf_c0, sz0);
    store_row(s1, valid_rows, v_acc_sf_c1, sz1);
}

// 2 packed Q2_0 weight tiles = 2 * 576 = 1152 B = 9 aligned HVX vectors (1D burst DMA)
static void tiled_vec_dot_q2_0_32x1_packed(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q      = vy;

    HVX_Vector v_acc_sf = Q6_V_vzero();
    const HVX_Vector mask_03  = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_one_hf = hvx_vec_splat_f16(1.0);
    hvx_tiled_q8_tile_t l1d[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_weight_tiles = n / HTP_MM_WEIGHT_TILE_K_Q2_0;
    for (uint32_t k0 = 0; k0 < n_weight_tiles; k0 += 16u) {
        const uint32_t cnt = (k0 + 16u <= n_weight_tiles) ? 16u : (n_weight_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d, y_q, k0 * 2u, cnt * 2u);

        HVX_Vector v_chunk_qf = Q6_V_vzero();
        for (uint32_t kt = 0; kt < cnt; kt += 2u) {
            const HVX_Vector * restrict vp = (const HVX_Vector *) (tile_ptr + ((k0 + kt) >> 1) * 1152u);
            const HVX_Vector v4 = vp[4];
            {
                const hvx_tiled_q8_tile_t * restrict t00 = &l1d[kt * 2u + 0u];
                const hvx_tiled_q8_tile_t * restrict t01 = &l1d[kt * 2u + 1u];
                const HVX_Vector v_sum00 = accum_q2_0_32x1_vecs(vp[0], vp[1], t00->a, Q6_V_vsplat_R(t00->aux1), mask_03);
                const HVX_Vector v_sum01 = accum_q2_0_32x1_vecs(vp[2], vp[3], t01->a, Q6_V_vsplat_R(t01->aux1), mask_03);
                const HVX_Vector v_t0_qf = Q6_Vqf32_vadd_Vqf32Vqf32(
                    hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(v_sum00), (uint32_t) t00->aux0),
                    hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(v_sum01), (uint32_t) t01->aux0));
                v_chunk_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(v_t0_qf, hvx_tiled_f16_to_qf32_lo(v4, v_one_hf)));
                asm volatile("" : "+v"(v_chunk_qf));
            }
            {
                const hvx_tiled_q8_tile_t * restrict t10 = &l1d[(kt + 1u) * 2u + 0u];
                const hvx_tiled_q8_tile_t * restrict t11 = &l1d[(kt + 1u) * 2u + 1u];
                const HVX_Vector v5 = vp[5];
                const HVX_Vector v6 = vp[6];
                const HVX_Vector v7 = vp[7];
                const HVX_Vector v8 = vp[8];
                const HVX_Vector v_sum10 = accum_q2_0_32x1_vecs(Q6_V_valign_VVR(v5, v4, 64), Q6_V_valign_VVR(v6, v5, 64), t10->a, Q6_V_vsplat_R(t10->aux1), mask_03);
                const HVX_Vector v_sum11 = accum_q2_0_32x1_vecs(Q6_V_valign_VVR(v7, v6, 64), Q6_V_valign_VVR(v8, v7, 64), t11->a, Q6_V_vsplat_R(t11->aux1), mask_03);
                const HVX_Vector v_t1_qf = Q6_Vqf32_vadd_Vqf32Vqf32(
                    hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(v_sum10), (uint32_t) t10->aux0),
                    hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(v_sum11), (uint32_t) t11->aux0));
                v_chunk_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf, Q6_Vqf32_vmpy_Vqf32Vqf32(v_t1_qf, hvx_tiled_f16_to_qf32_lo(Q6_V_vror_VR(v8, 64), v_one_hf)));
            }
        }
        v_acc_sf = hvx_tiled_acc_f32(v_acc_sf, v_chunk_qf);
    }

    store_row(s, valid_rows, v_acc_sf, sz);
}

static inline __attribute__((always_inline)) void q2_0_32x2_half_acc_packed(
    HVX_Vector v_src0,
    HVX_Vector v_src1,
    const hvx_tiled_q8_tile_t * restrict t0,
    const hvx_tiled_q8_tile_t * restrict t1,
    HVX_Vector mask_2,
    HVX_Vector * v_tile_qf_c0,
    HVX_Vector * v_tile_qf_c1,
    int first_half
) {
    HVX_Vector v_s0 = Q6_V_vsplat_R(t0->aux1);
    HVX_Vector v_s1 = Q6_V_vsplat_R(t1->aux1);
    const HVX_Vector v_srcs[2] = { v_src0, v_src1 };
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        const HVX_Vector v_src = v_srcs[i];
        const HVX_Vector v_w0  = Q6_V_vand_VV(v_src, mask_2);
        v_s0 = Q6_Vw_vrmpyacc_VwVubRb(v_s0, v_w0, (int32_t) t0->a[i * 4 + 0]);
        v_s1 = Q6_Vw_vrmpyacc_VwVubRb(v_s1, v_w0, (int32_t) t1->a[i * 4 + 0]);
        const HVX_Vector v_w1  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_src, 2), mask_2);
        v_s0 = Q6_Vw_vrmpyacc_VwVubRb(v_s0, v_w1, (int32_t) t0->a[i * 4 + 1]);
        v_s1 = Q6_Vw_vrmpyacc_VwVubRb(v_s1, v_w1, (int32_t) t1->a[i * 4 + 1]);
        const HVX_Vector v_w2  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_src, 4), mask_2);
        v_s0 = Q6_Vw_vrmpyacc_VwVubRb(v_s0, v_w2, (int32_t) t0->a[i * 4 + 2]);
        v_s1 = Q6_Vw_vrmpyacc_VwVubRb(v_s1, v_w2, (int32_t) t1->a[i * 4 + 2]);
        const HVX_Vector v_w3  = Q6_Vub_vlsr_VubR(v_src, 6);
        v_s0 = Q6_Vw_vrmpyacc_VwVubRb(v_s0, v_w3, (int32_t) t0->a[i * 4 + 3]);
        v_s1 = Q6_Vw_vrmpyacc_VwVubRb(v_s1, v_w3, (int32_t) t1->a[i * 4 + 3]);
    }
    const HVX_Vector v_hq0 = hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(v_s0), (uint32_t) t0->aux0);
    const HVX_Vector v_hq1 = hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(v_s1), (uint32_t) t1->aux0);
    *v_tile_qf_c0 = first_half ? v_hq0 : Q6_Vqf32_vadd_Vqf32Vqf32(*v_tile_qf_c0, v_hq0);
    *v_tile_qf_c1 = first_half ? v_hq1 : Q6_Vqf32_vadd_Vqf32Vqf32(*v_tile_qf_c1, v_hq1);
}

static void tiled_vec_dot_q2_0_32x2_packed(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q     = vy0;
    const uint8_t * restrict y1_q     = vy1;

    HVX_Vector v_acc_sf_c0 = Q6_V_vzero();
    HVX_Vector v_acc_sf_c1 = Q6_V_vzero();
    const HVX_Vector mask_2   = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector v_one_hf = hvx_vec_splat_f16(1.0);
    hvx_tiled_q8_tile_t l1d0[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));
    hvx_tiled_q8_tile_t l1d1[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_weight_tiles = n / HTP_MM_WEIGHT_TILE_K_Q2_0;
    for (uint32_t k0 = 0; k0 < n_weight_tiles; k0 += 16u) {
        const uint32_t cnt = (k0 + 16u <= n_weight_tiles) ? 16u : (n_weight_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d0, y0_q, k0 * 2u, cnt * 2u);
        hvx_tiled_q8_stage_l1d(l1d1, y1_q, k0 * 2u, cnt * 2u);

        HVX_Vector v_chunk_qf0 = Q6_V_vzero();
        HVX_Vector v_chunk_qf1 = Q6_V_vzero();
        #pragma clang loop unroll(disable)
        for (uint32_t kt = 0; kt < cnt; kt += 2u) {
            const HVX_Vector * restrict vp = (const HVX_Vector *) (tile_ptr + ((k0 + kt) >> 1) * 1152u);

            HVX_Vector v_tile_qf_c0, v_tile_qf_c1;
            q2_0_32x2_half_acc_packed(vp[0], vp[1], &l1d0[kt * 2u + 0u], &l1d1[kt * 2u + 0u], mask_2, &v_tile_qf_c0, &v_tile_qf_c1, 1);
            q2_0_32x2_half_acc_packed(vp[2], vp[3], &l1d0[kt * 2u + 1u], &l1d1[kt * 2u + 1u], mask_2, &v_tile_qf_c0, &v_tile_qf_c1, 0);
            const HVX_Vector v4      = vp[4];
            const HVX_Vector v_dw0   = hvx_tiled_f16_to_qf32_lo(v4, v_one_hf);
            v_chunk_qf0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf0, Q6_Vqf32_vmpy_Vqf32Vqf32(v_tile_qf_c0, v_dw0));
            v_chunk_qf1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf1, Q6_Vqf32_vmpy_Vqf32Vqf32(v_tile_qf_c1, v_dw0));

            const HVX_Vector v5 = vp[5];
            const HVX_Vector v6 = vp[6];
            q2_0_32x2_half_acc_packed(Q6_V_valign_VVR(v5, v4, 64), Q6_V_valign_VVR(v6, v5, 64), &l1d0[(kt + 1u) * 2u + 0u], &l1d1[(kt + 1u) * 2u + 0u], mask_2, &v_tile_qf_c0, &v_tile_qf_c1, 1);
            const HVX_Vector v7 = vp[7];
            const HVX_Vector v8 = vp[8];
            q2_0_32x2_half_acc_packed(Q6_V_valign_VVR(v7, v6, 64), Q6_V_valign_VVR(v8, v7, 64), &l1d0[(kt + 1u) * 2u + 1u], &l1d1[(kt + 1u) * 2u + 1u], mask_2, &v_tile_qf_c0, &v_tile_qf_c1, 0);
            const HVX_Vector v_dw1 = hvx_tiled_f16_to_qf32_lo(Q6_V_vror_VR(v8, 64), v_one_hf);
            v_chunk_qf0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf0, Q6_Vqf32_vmpy_Vqf32Vqf32(v_tile_qf_c0, v_dw1));
            v_chunk_qf1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_chunk_qf1, Q6_Vqf32_vmpy_Vqf32Vqf32(v_tile_qf_c1, v_dw1));
        }
        v_acc_sf_c0 = hvx_tiled_acc_f32(v_acc_sf_c0, v_chunk_qf0);
        v_acc_sf_c1 = hvx_tiled_acc_f32(v_acc_sf_c1, v_chunk_qf1);
    }

    store_row(s0, valid_rows, v_acc_sf_c0, sz0);
    store_row(s1, valid_rows, v_acc_sf_c1, sz1);
}

static inline __attribute__((always_inline)) void q2_0_32xn_half_acc(
    uint32_t n_cols,
    HVX_Vector v_src0,
    HVX_Vector v_src1,
    const hvx_tiled_q8_tile_t l1d[4][16],
    uint32_t act_idx,
    HVX_Vector mask_2,
    HVX_Vector v_tile_qf[4],
    int first_half
) {
    HVX_Vector v_sum[4];
    #pragma unroll
    for (uint32_t c = 0; c < n_cols; c++) {
        v_sum[c] = Q6_V_vsplat_R(l1d[c][act_idx].aux1);
    }

    const HVX_Vector v_srcs[2] = { v_src0, v_src1 };
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        const HVX_Vector v_src = v_srcs[i];
        const HVX_Vector v_w0  = Q6_V_vand_VV(v_src, mask_2);
        #pragma unroll
        for (uint32_t c = 0; c < n_cols; c++) {
            v_sum[c] = Q6_Vw_vrmpyacc_VwVubRb(v_sum[c], v_w0, (int32_t) l1d[c][act_idx].a[i * 4 + 0]);
        }
        const HVX_Vector v_w1 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_src, 2), mask_2);
        #pragma unroll
        for (uint32_t c = 0; c < n_cols; c++) {
            v_sum[c] = Q6_Vw_vrmpyacc_VwVubRb(v_sum[c], v_w1, (int32_t) l1d[c][act_idx].a[i * 4 + 1]);
        }
        const HVX_Vector v_w2 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_src, 4), mask_2);
        #pragma unroll
        for (uint32_t c = 0; c < n_cols; c++) {
            v_sum[c] = Q6_Vw_vrmpyacc_VwVubRb(v_sum[c], v_w2, (int32_t) l1d[c][act_idx].a[i * 4 + 2]);
        }
        const HVX_Vector v_w3 = Q6_Vub_vlsr_VubR(v_src, 6);
        #pragma unroll
        for (uint32_t c = 0; c < n_cols; c++) {
            v_sum[c] = Q6_Vw_vrmpyacc_VwVubRb(v_sum[c], v_w3, (int32_t) l1d[c][act_idx].a[i * 4 + 3]);
        }
    }

    #pragma unroll
    for (uint32_t c = 0; c < n_cols; c++) {
        const hvx_tiled_q8_tile_t * restrict t = &l1d[c][act_idx];
        const HVX_Vector v_hqf = hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(v_sum[c]), (uint32_t) t->aux0);
        v_tile_qf[c] = first_half ? v_hqf : Q6_Vqf32_vadd_Vqf32Vqf32(v_tile_qf[c], v_hqf);
    }
}

static inline __attribute__((always_inline)) void tiled_vec_dot_q2_0_32xn_impl(
    uint32_t n_cols,
    const uint32_t n,
    uint8_t * restrict s,
    const void * restrict vx,
    const uint8_t * restrict vy,
    size_t vy_stride,
    uint32_t valid_rows,
    const void * restrict sz,
    hvx_tiled_store_row_fn_t store_row
) {
    const uint8_t * restrict tile_ptr = vx;
    HVX_Vector v_acc[4];
    #pragma unroll
    for (uint32_t c = 0; c < n_cols; c++) {
        v_acc[c] = Q6_V_vzero();
    }
    hvx_tiled_q8_tile_t l1d[4][16] __attribute__((aligned(128)));
    const HVX_Vector v_one_hf = hvx_vec_splat_f16(1.0);

    const uint32_t n_weight_tiles = n / HTP_MM_WEIGHT_TILE_K_Q2_0;
    for (uint32_t k0 = 0; k0 < n_weight_tiles; k0 += 8u) {
        const uint32_t cnt = (k0 + 8u <= n_weight_tiles) ? 8u : (n_weight_tiles - k0);
        #pragma clang loop unroll(disable)
        for (uint32_t c = 0; c < n_cols; c++) {
            hvx_tiled_q8_stage_l1d_compact(l1d[c], vy + c * vy_stride, k0 * 2u, cnt * 2u);
        }

        const HVX_Vector mask_2 = Q6_Vb_vsplat_R(0x03);
        #pragma clang loop unroll(disable)
        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vp = (const HVX_Vector *) (tile_ptr + (k0 + kt) * HTP_MM_WEIGHT_ALIGNED_TILE_SIZE_Q2_0);
            HVX_Vector v_tile_qf[4];
            q2_0_32xn_half_acc(n_cols, vp[0], vp[1], l1d, kt * 2u + 0u, mask_2, v_tile_qf, 1);
            q2_0_32xn_half_acc(n_cols, vp[2], vp[3], l1d, kt * 2u + 1u, mask_2, v_tile_qf, 0);
            const HVX_Vector v_dw_qf = hvx_tiled_f16_to_qf32_lo(vp[4], v_one_hf);
            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) {
                v_acc[c] = hvx_tiled_acc_f32(v_acc[c], Q6_Vqf32_vmpy_Vqf32Vqf32(v_tile_qf[c], v_dw_qf));
            }
        }
    }

    for (uint32_t c = 0; c < n_cols; c++) {
        store_row(s + c * 128, valid_rows, v_acc[c], sz);
    }
}

static void tiled_vec_dot_q2_0_32x3(const uint32_t n, uint8_t * restrict s, const void * restrict vx, const uint8_t * restrict vy, size_t vy_stride, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_q2_0_32xn_impl(3, n, s, vx, vy, vy_stride, valid_rows, sz, store_row);
}

static void tiled_vec_dot_q2_0_32x4(const uint32_t n, uint8_t * restrict s, const void * restrict vx, const uint8_t * restrict vy, size_t vy_stride, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_q2_0_32xn_impl(4, n, s, vx, vy, vy_stride, valid_rows, sz, store_row);
}

static inline __attribute__((always_inline)) void tiled_vec_dot_q2_0_32xn_packed_impl(
    uint32_t n_cols,
    const uint32_t n,
    uint8_t * restrict s,
    const void * restrict vx,
    const uint8_t * restrict vy,
    size_t vy_stride,
    uint32_t valid_rows,
    const void * restrict sz,
    hvx_tiled_store_row_fn_t store_row
) {
    const uint8_t * restrict tile_ptr = vx;

    HVX_Vector v_acc[4];
    #pragma unroll
    for (uint32_t c = 0; c < n_cols; c++) {
        v_acc[c] = Q6_V_vzero();
    }
    hvx_tiled_q8_tile_t l1d[4][16] __attribute__((aligned(128)));
    const HVX_Vector v_one_hf = hvx_vec_splat_f16(1.0);

    const uint32_t n_weight_tiles = n / HTP_MM_WEIGHT_TILE_K_Q2_0;
    for (uint32_t k0 = 0; k0 < n_weight_tiles; k0 += 8u) {
        const uint32_t cnt = (k0 + 8u <= n_weight_tiles) ? 8u : (n_weight_tiles - k0);
        #pragma clang loop unroll(disable)
        for (uint32_t c = 0; c < n_cols; c++) {
            hvx_tiled_q8_stage_l1d_compact(l1d[c], vy + c * vy_stride, k0 * 2u, cnt * 2u);
        }

        const HVX_Vector mask_2 = Q6_Vb_vsplat_R(0x03);
        #pragma clang loop unroll(disable)
        for (uint32_t kt = 0; kt < cnt; kt += 2u) {
            const HVX_Vector * restrict vp = (const HVX_Vector *) (tile_ptr + ((k0 + kt) >> 1) * 1152u);
            HVX_Vector v_tile_qf[4], v_p[4];

            q2_0_32xn_half_acc(n_cols, vp[0], vp[1], l1d, kt * 2u + 0u, mask_2, v_tile_qf, 1);
            q2_0_32xn_half_acc(n_cols, vp[2], vp[3], l1d, kt * 2u + 1u, mask_2, v_tile_qf, 0);
            const HVX_Vector v4      = vp[4];
            const HVX_Vector v_dw0   = hvx_tiled_f16_to_qf32_lo(v4, v_one_hf);
            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) {
                v_p[c] = Q6_Vqf32_vmpy_Vqf32Vqf32(v_tile_qf[c], v_dw0);
            }

            const HVX_Vector v5 = vp[5];
            const HVX_Vector v6 = vp[6];
            q2_0_32xn_half_acc(n_cols, Q6_V_valign_VVR(v5, v4, 64), Q6_V_valign_VVR(v6, v5, 64), l1d, (kt + 1u) * 2u + 0u, mask_2, v_tile_qf, 1);
            const HVX_Vector v7 = vp[7];
            const HVX_Vector v8 = vp[8];
            q2_0_32xn_half_acc(n_cols, Q6_V_valign_VVR(v7, v6, 64), Q6_V_valign_VVR(v8, v7, 64), l1d, (kt + 1u) * 2u + 1u, mask_2, v_tile_qf, 0);
            const HVX_Vector v_dw1 = hvx_tiled_f16_to_qf32_lo(Q6_V_vror_VR(v8, 64), v_one_hf);
            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) {
                v_acc[c] = hvx_tiled_acc_f32(v_acc[c], Q6_Vqf32_vadd_Vqf32Vqf32(v_p[c], Q6_Vqf32_vmpy_Vqf32Vqf32(v_tile_qf[c], v_dw1)));
            }
        }
    }

    for (uint32_t c = 0; c < n_cols; c++) {
        store_row(s + c * 128, valid_rows, v_acc[c], sz);
    }
}

static void tiled_vec_dot_q2_0_32x3_packed(const uint32_t n, uint8_t * restrict s, const void * restrict vx, const uint8_t * restrict vy, size_t vy_stride, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_q2_0_32xn_packed_impl(3, n, s, vx, vy, vy_stride, valid_rows, sz, store_row);
}

static void tiled_vec_dot_q2_0_32x4_packed(const uint32_t n, uint8_t * restrict s, const void * restrict vx, const uint8_t * restrict vy, size_t vy_stride, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_q2_0_32xn_packed_impl(4, n, s, vx, vy, vy_stride, valid_rows, sz, store_row);
}

// Native 1.75-bpw PTQ1_0 tile (896 B = 7 aligned HVX vectors covering 32 rows x 128 cols).
// Co-issues base-3 extraction across VA/VS ((q + (q >> 1)) >> 7) and VX/VP ((3 * q) >> 8) pipes.
static inline __attribute__((always_inline)) HVX_Vector hvx_ptq1_0_step(HVX_Vector * restrict q) {
    const HVX_Vector v = *q;
    const HVX_Vector u = Q6_Vub_vlsr_VubR(Q6_Vub_vavg_VubVub(v, Q6_Vub_vlsr_VubR(v, 1)), 6);
    *q = Q6_Vb_vadd_VbVb(Q6_Vb_vadd_VbVb(v, v), v);
    return u;
}

static inline __attribute__((always_inline)) HVX_Vector hvx_ptq1_0_last(HVX_Vector q) {
    return Q6_Vub_vlsr_VubR(Q6_Vub_vavg_VubVub(q, Q6_Vub_vlsr_VubR(q, 1)), 6);
}

static inline __attribute__((always_inline)) HVX_Vector hvx_ptq1_0_step_vx(HVX_Vector * restrict q) {
    const HVX_VectorPair p = Q6_Wuh_vmpy_VubRub(*q, 0x03030303);
    *q = Q6_Vb_vshuffe_VbVb(Q6_V_hi_W(p), Q6_V_lo_W(p));
    return Q6_Vb_vshuffo_VbVb(Q6_V_hi_W(p), Q6_V_lo_W(p));
}

static inline __attribute__((always_inline)) HVX_Vector hvx_ptq1_0_last_vx(HVX_Vector q) {
    const HVX_VectorPair p = Q6_Wuh_vmpy_VubRub(q, 0x03030303);
    return Q6_Vb_vshuffo_VbVb(Q6_V_hi_W(p), Q6_V_lo_W(p));
}

static inline __attribute__((always_inline)) HVX_Vector ptq1_0_32x1_half_acc(
    const HVX_Vector * restrict vp_h,
    HVX_Vector u_tail,
    const hvx_tiled_q8_tile_t * restrict ta,
    const hvx_tiled_q8_tile_t * restrict tb
) {
    HVX_Vector v_sa = Q6_V_vsplat_R(ta->aux1);
    HVX_Vector v_sb = Q6_V_vsplat_R(tb->aux1);
    HVX_Vector q0   = vp_h[0];
    HVX_Vector q1   = vp_h[1];
    HVX_Vector q2   = vp_h[2];

    #pragma unroll
    for (int i = 0; i < 3; i++) {
        const HVX_Vector u0 = hvx_ptq1_0_step(&q0);
        const HVX_Vector u1 = hvx_ptq1_0_step_vx(&q1);
        const HVX_Vector u2 = hvx_ptq1_0_step_vx(&q2);
        v_sa = Q6_Vw_vrmpyacc_VwVubRb(v_sa, u0, (int32_t) ta->a[i]);
        v_sa = Q6_Vw_vrmpyacc_VwVubRb(v_sa, u1, (int32_t) ta->a[5 + i]);
        v_sb = Q6_Vw_vrmpyacc_VwVubRb(v_sb, u2, (int32_t) tb->a[2 + i]);
    }
    {
        const HVX_Vector u0 = hvx_ptq1_0_step(&q0);
        const HVX_Vector u1 = hvx_ptq1_0_step_vx(&q1);
        const HVX_Vector u2 = hvx_ptq1_0_step_vx(&q2);
        v_sa = Q6_Vw_vrmpyacc_VwVubRb(v_sa, u0, (int32_t) ta->a[3]);
        v_sb = Q6_Vw_vrmpyacc_VwVubRb(v_sb, u1, (int32_t) tb->a[0]);
        v_sb = Q6_Vw_vrmpyacc_VwVubRb(v_sb, u2, (int32_t) tb->a[5]);
    }
    {
        const HVX_Vector u0 = hvx_ptq1_0_last(q0);
        const HVX_Vector u1 = hvx_ptq1_0_last_vx(q1);
        const HVX_Vector u2 = hvx_ptq1_0_last_vx(q2);
        v_sa = Q6_Vw_vrmpyacc_VwVubRb(v_sa, u0, (int32_t) ta->a[4]);
        v_sb = Q6_Vw_vrmpyacc_VwVubRb(v_sb, u1, (int32_t) tb->a[1]);
        v_sb = Q6_Vw_vrmpyacc_VwVubRb(v_sb, u2, (int32_t) tb->a[6]);
    }
    v_sb = Q6_Vw_vrmpyacc_VwVubRb(v_sb, u_tail, (int32_t) tb->a[7]);

    return Q6_Vqf32_vadd_Vqf32Vqf32(
        hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(v_sa), (uint32_t) ta->aux0),
        hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(v_sb), (uint32_t) tb->aux0));
}

static void tiled_vec_dot_ptq1_0_32x1(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q      = vy;

    HVX_Vector           v_acc_sf = Q6_V_vzero();
    const HVX_VectorPred q_lo64   = Q6_Q_vsetq_R(64);
    const HVX_Vector     mask_03  = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector     v_one_hf = hvx_vec_splat_f16(1.0);
    hvx_tiled_q8_tile_t  l1d[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_weight_tiles = n / HTP_TENSOR_TILE_K_PTQ1_0;
    for (uint32_t k0 = 0; k0 < n_weight_tiles; k0 += 8u) {
        const uint32_t cnt = (k0 + 8u <= n_weight_tiles) ? 8u : (n_weight_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d, y_q, k0 * 4u, cnt * 4u);

        HVX_Vector v_chunk_qf = Q6_V_vzero();
        #pragma clang loop unroll(disable)
        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vp = (const HVX_Vector *) (tile_ptr + (k0 + kt) * HTP_TENSOR_TILE_SIZE_PTQ1_0);
            const HVX_Vector v6      = vp[6];
            const HVX_Vector v_pair  = Q6_V_vmux_QVV(q_lo64, Q6_V_vror_VR(v6, 64), Q6_Vub_vlsr_VubR(v6, 4));
            const HVX_Vector u_tail0 = Q6_V_vand_VV(v_pair, mask_03);
            const HVX_Vector u_tail1 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_pair, 2), mask_03);

            const HVX_Vector v_h0    = ptq1_0_32x1_half_acc(vp + 0, u_tail0, &l1d[kt * 4u + 0u], &l1d[kt * 4u + 1u]);
            const HVX_Vector v_h1    = ptq1_0_32x1_half_acc(vp + 3, u_tail1, &l1d[kt * 4u + 2u], &l1d[kt * 4u + 3u]);
            const HVX_Vector v_dw_qf = hvx_tiled_f16_to_qf32_lo(v6, v_one_hf);
            v_chunk_qf = Q6_Vqf32_vadd_Vqf32Vqf32(
                v_chunk_qf,
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(v_h0, v_h1), v_dw_qf));
        }
        v_acc_sf = hvx_tiled_acc_f32(v_acc_sf, v_chunk_qf);
    }

    store_row(s, valid_rows, v_acc_sf, sz);
}

static inline __attribute__((always_inline)) void ptq1_0_32x2_half_acc(
    const HVX_Vector * restrict vp_h,
    HVX_Vector u_tail,
    const hvx_tiled_q8_tile_t * restrict ta0,
    const hvx_tiled_q8_tile_t * restrict tb0,
    const hvx_tiled_q8_tile_t * restrict ta1,
    const hvx_tiled_q8_tile_t * restrict tb1,
    HVX_Vector * restrict v_tile_qf0,
    HVX_Vector * restrict v_tile_qf1,
    int first_half
) {
    HVX_Vector v_sa0 = Q6_V_vsplat_R(ta0->aux1);
    HVX_Vector v_sa1 = Q6_V_vsplat_R(ta1->aux1);
    HVX_Vector v_sb0 = Q6_V_vsplat_R(tb0->aux1);
    HVX_Vector v_sb1 = Q6_V_vsplat_R(tb1->aux1);
    HVX_Vector q0    = vp_h[0];
    HVX_Vector q1    = vp_h[1];
    HVX_Vector q2    = vp_h[2];

    #pragma unroll
    for (int i = 0; i < 3; i++) {
        const HVX_Vector u0 = hvx_ptq1_0_step(&q0);
        const HVX_Vector u1 = hvx_ptq1_0_step(&q1);
        const HVX_Vector u2 = hvx_ptq1_0_step_vx(&q2);
        v_sa0 = Q6_Vw_vrmpyacc_VwVubRb(v_sa0, u0, (int32_t) ta0->a[i]);
        v_sa1 = Q6_Vw_vrmpyacc_VwVubRb(v_sa1, u0, (int32_t) ta1->a[i]);
        v_sa0 = Q6_Vw_vrmpyacc_VwVubRb(v_sa0, u1, (int32_t) ta0->a[5 + i]);
        v_sa1 = Q6_Vw_vrmpyacc_VwVubRb(v_sa1, u1, (int32_t) ta1->a[5 + i]);
        v_sb0 = Q6_Vw_vrmpyacc_VwVubRb(v_sb0, u2, (int32_t) tb0->a[2 + i]);
        v_sb1 = Q6_Vw_vrmpyacc_VwVubRb(v_sb1, u2, (int32_t) tb1->a[2 + i]);
    }
    {
        const HVX_Vector u0 = hvx_ptq1_0_step(&q0);
        const HVX_Vector u1 = hvx_ptq1_0_step(&q1);
        const HVX_Vector u2 = hvx_ptq1_0_step_vx(&q2);
        v_sa0 = Q6_Vw_vrmpyacc_VwVubRb(v_sa0, u0, (int32_t) ta0->a[3]);
        v_sa1 = Q6_Vw_vrmpyacc_VwVubRb(v_sa1, u0, (int32_t) ta1->a[3]);
        v_sb0 = Q6_Vw_vrmpyacc_VwVubRb(v_sb0, u1, (int32_t) tb0->a[0]);
        v_sb1 = Q6_Vw_vrmpyacc_VwVubRb(v_sb1, u1, (int32_t) tb1->a[0]);
        v_sb0 = Q6_Vw_vrmpyacc_VwVubRb(v_sb0, u2, (int32_t) tb0->a[5]);
        v_sb1 = Q6_Vw_vrmpyacc_VwVubRb(v_sb1, u2, (int32_t) tb1->a[5]);
    }
    {
        const HVX_Vector u0 = hvx_ptq1_0_last(q0);
        const HVX_Vector u1 = hvx_ptq1_0_last(q1);
        const HVX_Vector u2 = hvx_ptq1_0_last_vx(q2);
        v_sa0 = Q6_Vw_vrmpyacc_VwVubRb(v_sa0, u0, (int32_t) ta0->a[4]);
        v_sa1 = Q6_Vw_vrmpyacc_VwVubRb(v_sa1, u0, (int32_t) ta1->a[4]);
        v_sb0 = Q6_Vw_vrmpyacc_VwVubRb(v_sb0, u1, (int32_t) tb0->a[1]);
        v_sb1 = Q6_Vw_vrmpyacc_VwVubRb(v_sb1, u1, (int32_t) tb1->a[1]);
        v_sb0 = Q6_Vw_vrmpyacc_VwVubRb(v_sb0, u2, (int32_t) tb0->a[6]);
        v_sb1 = Q6_Vw_vrmpyacc_VwVubRb(v_sb1, u2, (int32_t) tb1->a[6]);
    }
    v_sb0 = Q6_Vw_vrmpyacc_VwVubRb(v_sb0, u_tail, (int32_t) tb0->a[7]);
    v_sb1 = Q6_Vw_vrmpyacc_VwVubRb(v_sb1, u_tail, (int32_t) tb1->a[7]);

    const HVX_Vector v_h0 = Q6_Vqf32_vadd_Vqf32Vqf32(
        hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(v_sa0), (uint32_t) ta0->aux0),
        hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(v_sb0), (uint32_t) tb0->aux0));
    const HVX_Vector v_h1 = Q6_Vqf32_vadd_Vqf32Vqf32(
        hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(v_sa1), (uint32_t) ta1->aux0),
        hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(v_sb1), (uint32_t) tb1->aux0));
    *v_tile_qf0 = first_half ? v_h0 : Q6_Vqf32_vadd_Vqf32Vqf32(*v_tile_qf0, v_h0);
    *v_tile_qf1 = first_half ? v_h1 : Q6_Vqf32_vadd_Vqf32Vqf32(*v_tile_qf1, v_h1);
}

static void tiled_vec_dot_ptq1_0_32x2(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q     = vy0;
    const uint8_t * restrict y1_q     = vy1;

    HVX_Vector           v_acc_sf_c0 = Q6_V_vzero();
    HVX_Vector           v_acc_sf_c1 = Q6_V_vzero();
    const HVX_VectorPred q_lo64      = Q6_Q_vsetq_R(64);
    const HVX_Vector     mask_03     = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector     v_one_hf    = hvx_vec_splat_f16(1.0);
    hvx_tiled_q8_tile_t  l1d0[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));
    hvx_tiled_q8_tile_t  l1d1[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_weight_tiles = n / HTP_TENSOR_TILE_K_PTQ1_0;
    for (uint32_t k0 = 0; k0 < n_weight_tiles; k0 += 8u) {
        const uint32_t cnt = (k0 + 8u <= n_weight_tiles) ? 8u : (n_weight_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d0, y0_q, k0 * 4u, cnt * 4u);
        hvx_tiled_q8_stage_l1d(l1d1, y1_q, k0 * 4u, cnt * 4u);

        #pragma clang loop unroll(disable)
        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vp = (const HVX_Vector *) (tile_ptr + (k0 + kt) * HTP_TENSOR_TILE_SIZE_PTQ1_0);
            const HVX_Vector v6      = vp[6];
            const HVX_Vector v_pair  = Q6_V_vmux_QVV(q_lo64, Q6_V_vror_VR(v6, 64), Q6_Vub_vlsr_VubR(v6, 4));
            const HVX_Vector u_tail0 = Q6_V_vand_VV(v_pair, mask_03);
            const HVX_Vector u_tail1 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_pair, 2), mask_03);
            HVX_Vector       v_tile_qf0, v_tile_qf1;

            ptq1_0_32x2_half_acc(vp + 0, u_tail0, &l1d0[kt * 4u + 0u], &l1d0[kt * 4u + 1u], &l1d1[kt * 4u + 0u], &l1d1[kt * 4u + 0u + 1u], &v_tile_qf0, &v_tile_qf1, 1);
            ptq1_0_32x2_half_acc(vp + 3, u_tail1, &l1d0[kt * 4u + 2u], &l1d0[kt * 4u + 3u], &l1d1[kt * 4u + 2u], &l1d1[kt * 4u + 3u], &v_tile_qf0, &v_tile_qf1, 0);

            const HVX_Vector v_dw_qf = hvx_tiled_f16_to_qf32_lo(v6, v_one_hf);
            v_acc_sf_c0 = hvx_tiled_acc_f32(v_acc_sf_c0, Q6_Vqf32_vmpy_Vqf32Vqf32(v_tile_qf0, v_dw_qf));
            v_acc_sf_c1 = hvx_tiled_acc_f32(v_acc_sf_c1, Q6_Vqf32_vmpy_Vqf32Vqf32(v_tile_qf1, v_dw_qf));
        }
    }

    store_row(s0, valid_rows, v_acc_sf_c0, sz0);
    store_row(s1, valid_rows, v_acc_sf_c1, sz1);
}

// Split v_sa and v_sb lifetimes and co-issue base-3 unpack across VA (q0/q2) and VX (q1) pipes
// to cut HVX register pressure and pcycles on 32x3 (-11.3% v85 / -6.1% v81) and 32x4 (-7.3% v85 / -7.3% v81).
static inline __attribute__((always_inline)) void ptq1_0_32xn_half_acc(
    uint32_t n_cols,
    const HVX_Vector * restrict vp_h,
    HVX_Vector u_tail,
    const hvx_tiled_q8_tile_t l1d[4][16],
    uint32_t idx_a,
    uint32_t idx_b,
    HVX_Vector v_tile_qf[4],
    int first_half
) {
    HVX_Vector q0 = vp_h[0];
    HVX_Vector q1 = vp_h[1];

    {
        HVX_Vector v_sa[4];
        #pragma unroll
        for (uint32_t c = 0; c < n_cols; c++) {
            v_sa[c] = Q6_V_vsplat_R(l1d[c][idx_a].aux1);
        }
        #pragma unroll
        for (int i = 0; i < 3; i++) {
            const HVX_Vector u0 = hvx_ptq1_0_step(&q0);
            const HVX_Vector u1 = hvx_ptq1_0_step_vx(&q1);
            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) {
                v_sa[c] = Q6_Vw_vrmpyacc_VwVubRb(v_sa[c], u0, (int32_t) l1d[c][idx_a].a[i]);
                v_sa[c] = Q6_Vw_vrmpyacc_VwVubRb(v_sa[c], u1, (int32_t) l1d[c][idx_a].a[5 + i]);
            }
        }
        {
            const HVX_Vector u0      = hvx_ptq1_0_step(&q0);
            const HVX_Vector u0_last = hvx_ptq1_0_last(q0);
            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) {
                v_sa[c] = Q6_Vw_vrmpyacc_VwVubRb(v_sa[c], u0,      (int32_t) l1d[c][idx_a].a[3]);
                v_sa[c] = Q6_Vw_vrmpyacc_VwVubRb(v_sa[c], u0_last, (int32_t) l1d[c][idx_a].a[4]);
            }
        }
        #pragma unroll
        for (uint32_t c = 0; c < n_cols; c++) {
            const HVX_Vector v_aqf = hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(v_sa[c]), (uint32_t) l1d[c][idx_a].aux0);
            v_tile_qf[c] = first_half ? v_aqf : Q6_Vqf32_vadd_Vqf32Vqf32(v_tile_qf[c], v_aqf);
        }
    }

    {
        HVX_Vector q2 = vp_h[2];
        HVX_Vector v_sb[4];
        #pragma unroll
        for (uint32_t c = 0; c < n_cols; c++) {
            v_sb[c] = Q6_V_vsplat_R(l1d[c][idx_b].aux1);
        }
        {
            const HVX_Vector u1 = hvx_ptq1_0_step_vx(&q1);
            const HVX_Vector u2 = hvx_ptq1_0_step(&q2);
            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) {
                v_sb[c] = Q6_Vw_vrmpyacc_VwVubRb(v_sb[c], u1, (int32_t) l1d[c][idx_b].a[0]);
                v_sb[c] = Q6_Vw_vrmpyacc_VwVubRb(v_sb[c], u2, (int32_t) l1d[c][idx_b].a[2]);
            }
        }
        {
            const HVX_Vector u1 = hvx_ptq1_0_last_vx(q1);
            const HVX_Vector u2 = hvx_ptq1_0_step(&q2);
            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) {
                v_sb[c] = Q6_Vw_vrmpyacc_VwVubRb(v_sb[c], u1, (int32_t) l1d[c][idx_b].a[1]);
                v_sb[c] = Q6_Vw_vrmpyacc_VwVubRb(v_sb[c], u2, (int32_t) l1d[c][idx_b].a[3]);
            }
        }
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            const HVX_Vector u2 = hvx_ptq1_0_step(&q2);
            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) {
                v_sb[c] = Q6_Vw_vrmpyacc_VwVubRb(v_sb[c], u2, (int32_t) l1d[c][idx_b].a[4 + i]);
            }
        }
        {
            const HVX_Vector u2 = hvx_ptq1_0_last(q2);
            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) {
                v_sb[c] = Q6_Vw_vrmpyacc_VwVubRb(v_sb[c], u2,     (int32_t) l1d[c][idx_b].a[6]);
                v_sb[c] = Q6_Vw_vrmpyacc_VwVubRb(v_sb[c], u_tail, (int32_t) l1d[c][idx_b].a[7]);
                const HVX_Vector v_bqf = hvx_vec_qf32_mul_sf_scalar(Q6_Vsf_equals_Vw(v_sb[c]), (uint32_t) l1d[c][idx_b].aux0);
                v_tile_qf[c] = Q6_Vqf32_vadd_Vqf32Vqf32(v_tile_qf[c], v_bqf);
            }
        }
    }
}

static inline __attribute__((always_inline)) void tiled_vec_dot_ptq1_0_32xn_impl(
    uint32_t n_cols,
    const uint32_t n,
    uint8_t * restrict s,
    const void * restrict vx,
    const uint8_t * restrict vy,
    size_t vy_stride,
    uint32_t valid_rows,
    const void * restrict sz,
    hvx_tiled_store_row_fn_t store_row
) {
    const uint8_t * restrict tile_ptr = vx;
    HVX_Vector v_acc[4];
    #pragma unroll
    for (uint32_t c = 0; c < n_cols; c++) {
        v_acc[c] = Q6_V_vzero();
    }
    hvx_tiled_q8_tile_t l1d[4][16] __attribute__((aligned(128)));

    const HVX_VectorPred q_lo64   = Q6_Q_vsetq_R(64);
    const HVX_Vector     mask_03  = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector     v_one_hf = hvx_vec_splat_f16(1.0);
    const uint32_t n_weight_tiles = n / HTP_TENSOR_TILE_K_PTQ1_0;
    for (uint32_t k0 = 0; k0 < n_weight_tiles; k0 += 4u) {
        const uint32_t cnt = (k0 + 4u <= n_weight_tiles) ? 4u : (n_weight_tiles - k0);
        #pragma clang loop unroll(disable)
        for (uint32_t c = 0; c < n_cols; c++) {
            hvx_tiled_q8_stage_l1d_compact(l1d[c], vy + c * vy_stride, k0 * 4u, cnt * 4u);
        }

        #pragma clang loop unroll(disable)
        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vp = (const HVX_Vector *) (tile_ptr + (k0 + kt) * HTP_TENSOR_TILE_SIZE_PTQ1_0);
            const HVX_Vector v6      = vp[6];
            const HVX_Vector v_pair  = Q6_V_vmux_QVV(q_lo64, Q6_V_vror_VR(v6, 64), Q6_Vub_vlsr_VubR(v6, 4));
            const HVX_Vector u_tail0 = Q6_V_vand_VV(v_pair, mask_03);
            const HVX_Vector u_tail1 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(v_pair, 2), mask_03);
            HVX_Vector v_tile_qf[4];

            ptq1_0_32xn_half_acc(n_cols, vp + 0, u_tail0, l1d, kt * 4u + 0u, kt * 4u + 1u, v_tile_qf, 1);
            ptq1_0_32xn_half_acc(n_cols, vp + 3, u_tail1, l1d, kt * 4u + 2u, kt * 4u + 3u, v_tile_qf, 0);

            const HVX_Vector v_dw_qf = hvx_tiled_f16_to_qf32_lo(v6, v_one_hf);
            #pragma unroll
            for (uint32_t c = 0; c < n_cols; c++) {
                v_acc[c] = hvx_tiled_acc_f32(v_acc[c], Q6_Vqf32_vmpy_Vqf32Vqf32(v_tile_qf[c], v_dw_qf));
            }
        }
    }

    for (uint32_t c = 0; c < n_cols; c++) {
        store_row(s + c * 128, valid_rows, v_acc[c], sz);
    }
}

static void tiled_vec_dot_ptq1_0_32x3(const uint32_t n, uint8_t * restrict s, const void * restrict vx, const uint8_t * restrict vy, size_t vy_stride, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_ptq1_0_32xn_impl(3, n, s, vx, vy, vy_stride, valid_rows, sz, store_row);
}

static void tiled_vec_dot_ptq1_0_32x4(const uint32_t n, uint8_t * restrict s, const void * restrict vx, const uint8_t * restrict vy, size_t vy_stride, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_ptq1_0_32xn_impl(4, n, s, vx, vy, vy_stride, valid_rows, sz, store_row);
}

// IQ4_NL tiles and the IQ3 tiles that share their layout: 4-bit codes mapped through lut
static inline void tiled_vec_dot_lut4_32x1(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row, const uint8_t * restrict lut_bytes) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;

    HVX_Vector v_sum_float = Q6_V_vzero();
    HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector lut = *(const HVX_Vector *) lut_bytes;
    hvx_tiled_q8_tile_t l1d[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d, y_q, k0, cnt);

        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (k0 + kt) * 640);
            const hvx_tiled_q8_tile_t * restrict t = &l1d[kt];

            HVX_Vector v_sum_sf = Q6_Vsf_equals_Vw(accum_4bit_32x1_lut(vptr, t->a, mask_h4, lut));
            HVX_Vector v_scale_comb = hvx_vec_mul_f16_f16_to_f32_lower32(vptr[4], Q6_V_vsplat_R((int32_t) t->scale_pair));
            v_sum_float = hvx_vec_add_f32_f32(v_sum_float, hvx_vec_mul_f32_f32(v_sum_sf, v_scale_comb));
        }
    }

    store_row(s, valid_rows, v_sum_float, sz);
}

static inline void tiled_vec_dot_lut4_32x2(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row, const uint8_t * restrict lut_bytes) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q = vy0;
    const uint8_t * restrict y1_q = vy1;

    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector lut = *(const HVX_Vector *) lut_bytes;
    hvx_tiled_q8_tile_t l1d0[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));
    hvx_tiled_q8_tile_t l1d1[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d0, y0_q, k0, cnt);
        hvx_tiled_q8_stage_l1d(l1d1, y1_q, k0, cnt);

        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (k0 + kt) * 640);
            const hvx_tiled_q8_tile_t * restrict t0 = &l1d0[kt];
            const hvx_tiled_q8_tile_t * restrict t1 = &l1d1[kt];

            HVX_VectorPair v_sums = accum_4bit_32x2_lut(vptr, t0->a, t1->a, mask_h4, lut);
            HVX_Vector v_sum_sf_c0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(v_sums));
            HVX_Vector v_sum_sf_c1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(v_sums));

            HVX_Vector v_scale_w = vptr[4];
            HVX_Vector v_scale_comb_c0 = hvx_vec_mul_f16_f16_to_f32_lower32(v_scale_w, Q6_V_vsplat_R((int32_t) t0->scale_pair));
            HVX_Vector v_scale_comb_c1 = hvx_vec_mul_f16_f16_to_f32_lower32(v_scale_w, Q6_V_vsplat_R((int32_t) t1->scale_pair));

            v_sum_float_c0 = hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vec_mul_f32_f32(v_sum_sf_c0, v_scale_comb_c0));
            v_sum_float_c1 = hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vec_mul_f32_f32(v_sum_sf_c1, v_scale_comb_c1));
        }
    }

    store_row(s0, valid_rows, v_sum_float_c0, sz0);
    store_row(s1, valid_rows, v_sum_float_c1, sz1);
}

static void tiled_vec_dot_iq4nl_32x1(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_lut4_32x1(n, s, vx, vy, valid_rows, sz, store_row, kvalues_iq4nl_lut);
}

static void tiled_vec_dot_iq4nl_32x2(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_lut4_32x2(n, s0, s1, vx, vy0, vy1, valid_rows, sz0, sz1, store_row, kvalues_iq4nl_lut);
}

static void tiled_vec_dot_iq3xxs_32x1(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_lut4_32x1(n, s, vx, vy, valid_rows, sz, store_row, kvalues_iq3xxs_lut);
}

static void tiled_vec_dot_iq3xxs_32x2(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_lut4_32x2(n, s0, s1, vx, vy0, vy1, valid_rows, sz0, sz1, store_row, kvalues_iq3xxs_lut);
}

static void tiled_vec_dot_iq3s_32x1(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_lut4_32x1(n, s, vx, vy, valid_rows, sz, store_row, kvalues_iq3s_lut);
}

static void tiled_vec_dot_iq3s_32x2(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_lut4_32x2(n, s0, s1, vx, vy0, vy1, valid_rows, sz0, sz1, store_row, kvalues_iq3s_lut);
}

static inline void tiled_vec_dot_lut4_32x1_packed(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row, const uint8_t * restrict lut_bytes) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q      = vy;

    HVX_Vector       v_acc_sf = Q6_V_vzero();
    const HVX_Vector mask_h4  = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector lut      = *(const HVX_Vector *) lut_bytes;
    hvx_tiled_q8_tile_t l1d[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    // 2 packed 4-bit LUT k-tiles = 2 * 576 = 1152 B = 9 aligned HVX vectors
    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d, y_q, k0, cnt);

        for (uint32_t kt = 0; kt < cnt; kt += 2) {
            const HVX_Vector * restrict vp = (const HVX_Vector *) (tile_ptr + ((k0 + kt) >> 1) * 1152u);
            const hvx_tiled_q8_tile_t * restrict t0 = &l1d[kt + 0];
            const hvx_tiled_q8_tile_t * restrict t1 = &l1d[kt + 1];

            const HVX_Vector v_sum0        = accum_4bit_32x1_lut(vp, t0->a, mask_h4, lut);
            const HVX_Vector v4            = vp[4];
            const HVX_Vector v_scale_comb0 = hvx_vec_mul_f16_f16_to_f32_lower32(v4, Q6_V_vsplat_R((int32_t) t0->scale_pair));
            v_acc_sf = hvx_tiled_acc_f32(v_acc_sf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_sum0), v_scale_comb0));

            HVX_Vector v_s0   = Q6_V_vzero();
            HVX_Vector v_s1   = Q6_V_vzero();
            HVX_Vector v_prev = v4;
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const HVX_Vector v_next = vp[5 + i];
                const HVX_Vector v_src  = Q6_V_valign_VVR(v_next, v_prev, 64);
                v_prev = v_next;
                const HVX_Vector v_W0 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v_src, mask_h4), lut, 0);
                const HVX_Vector v_W1 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v_src, 4), lut, 0);
                v_s0 = Q6_Vw_vrmpyacc_VwVbVb(v_s0, v_W0, Q6_V_vsplat_R((int32_t) t1->a[i * 2 + 0]));
                v_s1 = Q6_Vw_vrmpyacc_VwVbVb(v_s1, v_W1, Q6_V_vsplat_R((int32_t) t1->a[i * 2 + 1]));
            }
            const HVX_Vector v_sum1        = Q6_Vw_vadd_VwVw(v_s0, v_s1);
            const HVX_Vector v_scale_w1    = Q6_V_vror_VR(v_prev, 64);
            const HVX_Vector v_scale_comb1 = hvx_vec_mul_f16_f16_to_f32_lower32(v_scale_w1, Q6_V_vsplat_R((int32_t) t1->scale_pair));
            v_acc_sf = hvx_tiled_acc_f32(v_acc_sf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_sum1), v_scale_comb1));
        }
    }

    store_row(s, valid_rows, v_acc_sf, sz);
}

static inline void tiled_vec_dot_lut4_32x2_packed(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row, const uint8_t * restrict lut_bytes) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q     = vy0;
    const uint8_t * restrict y1_q     = vy1;

    HVX_Vector       v_acc_sf_c0 = Q6_V_vzero();
    HVX_Vector       v_acc_sf_c1 = Q6_V_vzero();
    const HVX_Vector mask_h4     = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector lut         = *(const HVX_Vector *) lut_bytes;
    hvx_tiled_q8_tile_t l1d0[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));
    hvx_tiled_q8_tile_t l1d1[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d0, y0_q, k0, cnt);
        hvx_tiled_q8_stage_l1d(l1d1, y1_q, k0, cnt);

        const HVX_Vector vzero = Q6_V_vzero();
        HVX_Vector v_sum_qf_c0 = Q6_Vqf32_vadd_VsfVsf(vzero, vzero);
        HVX_Vector v_sum_qf_c1 = Q6_Vqf32_vadd_VsfVsf(vzero, vzero);

        for (uint32_t kt = 0; kt < cnt; kt += 2) {
            const HVX_Vector * restrict vp = (const HVX_Vector *) (tile_ptr + ((k0 + kt) >> 1) * 1152u);
            const hvx_tiled_q8_tile_t * restrict t00 = &l1d0[kt + 0];
            const hvx_tiled_q8_tile_t * restrict t10 = &l1d1[kt + 0];
            const hvx_tiled_q8_tile_t * restrict t01 = &l1d0[kt + 1];
            const hvx_tiled_q8_tile_t * restrict t11 = &l1d1[kt + 1];

            const HVX_VectorPair v_sums0 = accum_4bit_32x2_lut(vp, t00->a, t10->a, mask_h4, lut);
            const HVX_Vector     v4      = vp[4];
            const HVX_Vector     v_sc0_0 = hvx_vec_mul_f16_f16_to_f32_lower32(v4, Q6_V_vsplat_R((int32_t) t00->scale_pair));
            const HVX_Vector     v_sc1_0 = hvx_vec_mul_f16_f16_to_f32_lower32(v4, Q6_V_vsplat_R((int32_t) t10->scale_pair));
            v_sum_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(v_sums0)), v_sc0_0));
            v_sum_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(v_sums0)), v_sc1_0));

            HVX_Vector v_s0   = Q6_V_vzero();
            HVX_Vector v_s1   = Q6_V_vzero();
            HVX_Vector v_prev = v4;
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const HVX_Vector v_next = vp[5 + i];
                const HVX_Vector v_src  = Q6_V_valign_VVR(v_next, v_prev, 64);
                v_prev = v_next;
                const HVX_Vector v_W0 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v_src, mask_h4), lut, 0);
                const HVX_Vector v_W1 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v_src, 4), lut, 0);
                v_s0 = Q6_Vw_vrmpyacc_VwVbVb(v_s0, v_W0, Q6_V_vsplat_R((int32_t) t01->a[i * 2 + 0]));
                v_s0 = Q6_Vw_vrmpyacc_VwVbVb(v_s0, v_W1, Q6_V_vsplat_R((int32_t) t01->a[i * 2 + 1]));
                v_s1 = Q6_Vw_vrmpyacc_VwVbVb(v_s1, v_W0, Q6_V_vsplat_R((int32_t) t11->a[i * 2 + 0]));
                v_s1 = Q6_Vw_vrmpyacc_VwVbVb(v_s1, v_W1, Q6_V_vsplat_R((int32_t) t11->a[i * 2 + 1]));
            }
            const HVX_Vector v_scale_w1 = Q6_V_vror_VR(v_prev, 64);
            const HVX_Vector v_sc0_1    = hvx_vec_mul_f16_f16_to_f32_lower32(v_scale_w1, Q6_V_vsplat_R((int32_t) t01->scale_pair));
            const HVX_Vector v_sc1_1    = hvx_vec_mul_f16_f16_to_f32_lower32(v_scale_w1, Q6_V_vsplat_R((int32_t) t11->scale_pair));
            v_sum_qf_c0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_s0), v_sc0_1));
            v_sum_qf_c1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum_qf_c1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_s1), v_sc1_1));
        }

        v_acc_sf_c0 = hvx_tiled_acc_f32(v_acc_sf_c0, v_sum_qf_c0);
        v_acc_sf_c1 = hvx_tiled_acc_f32(v_acc_sf_c1, v_sum_qf_c1);
    }

    store_row(s0, valid_rows, v_acc_sf_c0, sz0);
    store_row(s1, valid_rows, v_acc_sf_c1, sz1);
}

static void tiled_vec_dot_iq4nl_32x1_packed(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_lut4_32x1_packed(n, s, vx, vy, valid_rows, sz, store_row, kvalues_iq4nl_lut);
}

static void tiled_vec_dot_iq4nl_32x2_packed(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_lut4_32x2_packed(n, s0, s1, vx, vy0, vy1, valid_rows, sz0, sz1, store_row, kvalues_iq4nl_lut);
}

static void tiled_vec_dot_iq3xxs_32x1_packed(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_lut4_32x1_packed(n, s, vx, vy, valid_rows, sz, store_row, kvalues_iq3xxs_lut);
}

static void tiled_vec_dot_iq3xxs_32x2_packed(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_lut4_32x2_packed(n, s0, s1, vx, vy0, vy1, valid_rows, sz0, sz1, store_row, kvalues_iq3xxs_lut);
}

static void tiled_vec_dot_iq3s_32x1_packed(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_lut4_32x1_packed(n, s, vx, vy, valid_rows, sz, store_row, kvalues_iq3s_lut);
}

static void tiled_vec_dot_iq3s_32x2_packed(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    tiled_vec_dot_lut4_32x2_packed(n, s0, s1, vx, vy0, vy1, valid_rows, sz0, sz1, store_row, kvalues_iq3s_lut);
}

// IQ2_XXS: qf32 d / 8 of the 32 rows of a super-block (8 tiles) in lanes 0..31
static inline HVX_Vector iq2xxs_load_d_qf(const uint8_t * restrict sb, HVX_Vector v_d_scale_hf) {
    // db = d * (0.5 + scale) * 0.25 = d * (2 * scale + 1) / 8 (0.125 is exact in FP16)
    return hvx_tiled_f16_to_qf32_lo(iq2xxs_gather_d(sb), v_d_scale_hf);
}

static void tiled_vec_dot_iq2xxs_32x1(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;
    const uint32_t padded = htp_tensor_get_tile_padded_size(HTP_TYPE_IQ2_XXS);

    HVX_Vector v_sum_float = Q6_V_vzero();
    const HVX_Vector v_one_hf     = hvx_vec_splat_f16(1.0f);
    const HVX_Vector v_d_scale_hf = hvx_vec_splat_f16(IQ2XXS_D_SCALE);
    hvx_tiled_q8_tile_t l1d[IQ2XXS_TILES_PER_SB] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    HVX_Vector v_sgn = iq2xxs_gather_issue(tile_ptr);
    for (uint32_t kb = 0; kb < n_k_tiles; kb += IQ2XXS_TILES_PER_SB) {
        hvx_tiled_q8_stage_l1d(l1d, y_q, kb, IQ2XXS_TILES_PER_SB);

        HVX_Vector v_sb_qf = Q6_V_vzero();
        for (uint32_t kt = kb; kt < kb + IQ2XXS_TILES_PER_SB; kt++) {
            const hvx_tiled_q8_tile_t * restrict t = &l1d[kt - kb];

            HVX_Vector v_c[2], v_w[8], v_ls;
            iq2xxs_gather_wait(tile_ptr + kt * padded, v_c);
            HVX_Vector v_sgn_cur = v_sgn;
            if (kt + 1 < n_k_tiles) {
                v_sgn = iq2xxs_gather_issue(tile_ptr + (kt + 1) * padded);
            }
            iq2xxs_decode_expand(v_c, v_sgn_cur, v_w, &v_ls);

            HVX_Vector v_sum0 = Q6_V_vzero();
            HVX_Vector v_sum1 = Q6_V_vzero();
            #pragma unroll
            for (int g = 0; g < 8; g += 2) {
                v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_w[g + 0], Q6_V_vsplat_R((int32_t) t->a[g + 0]));
                v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_w[g + 1], Q6_V_vsplat_R((int32_t) t->a[g + 1]));
            }
            const HVX_Vector v_prod = Q6_Vw_vmpyie_VwVuh(Q6_Vw_vadd_VwVw(v_sum0, v_sum1), v_ls);
            const HVX_Vector v_da   = hvx_tiled_f16_shuff_to_f32_lo(Q6_V_vsplat_R((int32_t) t->scale_pair), v_one_hf);
            v_sb_qf = Q6_Vqf32_vadd_Vqf32Vqf32(v_sb_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_prod), v_da));
        }

        const HVX_Vector v_d_qf = iq2xxs_load_d_qf(tile_ptr + kb * padded, v_d_scale_hf);
        v_sum_float = hvx_tiled_acc_f32(v_sum_float, Q6_Vqf32_vmpy_Vqf32Vqf32(v_sb_qf, v_d_qf));
    }

    store_row(s, valid_rows, v_sum_float, sz);
}

static void tiled_vec_dot_iq2xxs_32x2(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q = vy0;
    const uint8_t * restrict y1_q = vy1;
    const uint32_t padded = htp_tensor_get_tile_padded_size(HTP_TYPE_IQ2_XXS);

    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    const HVX_Vector v_one_hf     = hvx_vec_splat_f16(1.0f);
    const HVX_Vector v_d_scale_hf = hvx_vec_splat_f16(IQ2XXS_D_SCALE);
    hvx_tiled_q8_tile_t l1d0[IQ2XXS_TILES_PER_SB] __attribute__((aligned(128)));
    hvx_tiled_q8_tile_t l1d1[IQ2XXS_TILES_PER_SB] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    HVX_Vector v_sgn = iq2xxs_gather_issue(tile_ptr);
    for (uint32_t kb = 0; kb < n_k_tiles; kb += IQ2XXS_TILES_PER_SB) {
        hvx_tiled_q8_stage_l1d(l1d0, y0_q, kb, IQ2XXS_TILES_PER_SB);
        hvx_tiled_q8_stage_l1d(l1d1, y1_q, kb, IQ2XXS_TILES_PER_SB);

        HVX_Vector v_sb_qf0 = Q6_V_vzero();
        HVX_Vector v_sb_qf1 = Q6_V_vzero();
        for (uint32_t kt = kb; kt < kb + IQ2XXS_TILES_PER_SB; kt++) {
            const hvx_tiled_q8_tile_t * restrict t0 = &l1d0[kt - kb];
            const hvx_tiled_q8_tile_t * restrict t1 = &l1d1[kt - kb];

            HVX_Vector v_c[2], v_w[8], v_ls;
            iq2xxs_gather_wait(tile_ptr + kt * padded, v_c);
            HVX_Vector v_sgn_cur = v_sgn;
            if (kt + 1 < n_k_tiles) {
                v_sgn = iq2xxs_gather_issue(tile_ptr + (kt + 1) * padded);
            }
            iq2xxs_decode_expand(v_c, v_sgn_cur, v_w, &v_ls);

            HVX_Vector v_sum0 = Q6_V_vzero();
            HVX_Vector v_sum1 = Q6_V_vzero();
            #pragma unroll
            for (int g = 0; g < 8; g++) {
                v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_w[g], Q6_V_vsplat_R((int32_t) t0->a[g]));
                v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_w[g], Q6_V_vsplat_R((int32_t) t1->a[g]));
            }

            const HVX_Vector v_prod0 = Q6_Vw_vmpyie_VwVuh(v_sum0, v_ls);
            const HVX_Vector v_prod1 = Q6_Vw_vmpyie_VwVuh(v_sum1, v_ls);
            const HVX_Vector v_da0   = hvx_tiled_f16_shuff_to_f32_lo(Q6_V_vsplat_R((int32_t) t0->scale_pair), v_one_hf);
            const HVX_Vector v_da1   = hvx_tiled_f16_shuff_to_f32_lo(Q6_V_vsplat_R((int32_t) t1->scale_pair), v_one_hf);
            v_sb_qf0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sb_qf0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_prod0), v_da0));
            v_sb_qf1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sb_qf1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_prod1), v_da1));
        }

        const HVX_Vector v_d_qf = iq2xxs_load_d_qf(tile_ptr + kb * padded, v_d_scale_hf);
        v_sum_float_c0 = hvx_tiled_acc_f32(v_sum_float_c0, Q6_Vqf32_vmpy_Vqf32Vqf32(v_sb_qf0, v_d_qf));
        v_sum_float_c1 = hvx_tiled_acc_f32(v_sum_float_c1, Q6_Vqf32_vmpy_Vqf32Vqf32(v_sb_qf1, v_d_qf));
    }

    store_row(s0, valid_rows, v_sum_float_c0, sz0);
    store_row(s1, valid_rows, v_sum_float_c1, sz1);
}

static void tiled_vec_dot_mxfp4_32x1(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;

    HVX_Vector v_sum_float = Q6_V_vzero();
    HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector lut = *(const HVX_Vector *) kvalues_mxfp4_lut;
    HVX_Vector expand = *(const HVX_Vector *) expand_x32_e8m0;
    HVX_Vector e8m0_mask = Q6_V_vsplat_R(0x000000ff);
    hvx_tiled_q8_tile_t l1d[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d, y_q, k0, cnt);

        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (k0 + kt) * 640);
            const hvx_tiled_q8_tile_t * restrict t = &l1d[kt];

            HVX_Vector v_sum_sf = Q6_Vsf_equals_Vw(accum_4bit_32x1_lut(vptr, t->a, mask_h4, lut));

            HVX_Vector v_scale_w = hvx_vmem(tile_ptr + (k0 + kt) * 640 + 512);
            HVX_Vector r0_d = Q6_V_vdelta_VV(v_scale_w, expand);
            r0_d = Q6_V_vand_VV(r0_d, e8m0_mask);
            HVX_Vector v_scale_w_f32 = Q6_Vw_vasl_VwR(r0_d, 23);

            HVX_Vector v_scale_a = Q6_V_lo_W(hvx_vec_f16_to_f32_shuff(Q6_V_vsplat_R((int32_t) t->scale_pair)));
            HVX_Vector v_scale_comb = hvx_vec_mul_f32_f32(v_scale_w_f32, v_scale_a);
            v_sum_float = hvx_vec_add_f32_f32(v_sum_float, hvx_vec_mul_f32_f32(v_sum_sf, v_scale_comb));
        }
    }

    v_sum_float = hvx_vec_mul_f32_f32(v_sum_float, hvx_vec_splat_f32(0.5f));

    store_row(s, valid_rows, v_sum_float, sz);
}

static void tiled_vec_dot_mxfp4_32x2(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q = vy0;
    const uint8_t * restrict y1_q = vy1;

    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector lut = *(const HVX_Vector *) kvalues_mxfp4_lut;
    HVX_Vector expand = *(const HVX_Vector *) expand_x32_e8m0;
    HVX_Vector e8m0_mask = Q6_V_vsplat_R(0x000000ff);
    hvx_tiled_q8_tile_t l1d0[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));
    hvx_tiled_q8_tile_t l1d1[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d0, y0_q, k0, cnt);
        hvx_tiled_q8_stage_l1d(l1d1, y1_q, k0, cnt);

        for (uint32_t kt = 0; kt < cnt; kt++) {
            const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + (k0 + kt) * 640);
            const hvx_tiled_q8_tile_t * restrict t0 = &l1d0[kt];
            const hvx_tiled_q8_tile_t * restrict t1 = &l1d1[kt];

            HVX_VectorPair v_sums = accum_4bit_32x2_lut(vptr, t0->a, t1->a, mask_h4, lut);
            HVX_Vector v_sum_sf_c0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(v_sums));
            HVX_Vector v_sum_sf_c1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(v_sums));

            HVX_Vector v_scale_w = hvx_vmem(tile_ptr + (k0 + kt) * 640 + 512);
            HVX_Vector r0_d = Q6_V_vdelta_VV(v_scale_w, expand);
            r0_d = Q6_V_vand_VV(r0_d, e8m0_mask);
            HVX_Vector v_scale_w_f32 = Q6_Vw_vasl_VwR(r0_d, 23);

            HVX_Vector v_scale_a_c0 = Q6_V_lo_W(hvx_vec_f16_to_f32_shuff(Q6_V_vsplat_R((int32_t) t0->scale_pair)));
            HVX_Vector v_scale_a_c1 = Q6_V_lo_W(hvx_vec_f16_to_f32_shuff(Q6_V_vsplat_R((int32_t) t1->scale_pair)));

            HVX_Vector v_scale_comb_c0 = hvx_vec_mul_f32_f32(v_scale_w_f32, v_scale_a_c0);
            HVX_Vector v_scale_comb_c1 = hvx_vec_mul_f32_f32(v_scale_w_f32, v_scale_a_c1);

            v_sum_float_c0 = hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vec_mul_f32_f32(v_sum_sf_c0, v_scale_comb_c0));
            v_sum_float_c1 = hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vec_mul_f32_f32(v_sum_sf_c1, v_scale_comb_c1));
        }
    }

    v_sum_float_c0 = hvx_vec_mul_f32_f32(v_sum_float_c0, hvx_vec_splat_f32(0.5f));
    v_sum_float_c1 = hvx_vec_mul_f32_f32(v_sum_float_c1, hvx_vec_splat_f32(0.5f));

    store_row(s0, valid_rows, v_sum_float_c0, sz0);
    store_row(s1, valid_rows, v_sum_float_c1, sz1);
}

// fp32 scales of the two 16-element sub-blocks of a tile, one lane per row
static inline void nvfp4_load_scales(const uint8_t * restrict tile, HVX_Vector * restrict v_d0, HVX_Vector * restrict v_d1) {
    HVX_VectorPair v_code = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(hvx_vmem(tile + NVFP4_SCALE_OFF))));

    *v_d0 = nvfp4_ue4m3_to_f32(Q6_V_lo_W(v_code));
    *v_d1 = nvfp4_ue4m3_to_f32(Q6_V_hi_W(v_code));
}

// int8 dot of one 16-element scale group (2 quant vectors, 4 activation words)
static inline HVX_Vector accum_nvfp4_group_32x1(const HVX_Vector * restrict vptr, const uint32_t * restrict act, HVX_Vector mask_h4, HVX_Vector lut) {
    HVX_Vector v_sum0 = Q6_V_vzero();
    HVX_Vector v_sum1 = Q6_V_vzero();

    #pragma unroll
    for (int i = 0; i < NVFP4_VECS_PER_GROUP; i++) {
        HVX_Vector v_src = vptr[i];
        HVX_Vector v_W0  = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v_src, mask_h4), lut, 0);
        HVX_Vector v_W1  = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v_src, 4), lut, 0);
        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_W0, Q6_V_vsplat_R((int32_t) act[i * 2 + 0]));
        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_W1, Q6_V_vsplat_R((int32_t) act[i * 2 + 1]));
    }

    return Q6_Vw_vadd_VwVw(v_sum0, v_sum1);
}

static inline HVX_VectorPair accum_nvfp4_group_32x2(const HVX_Vector * restrict vptr, const uint32_t * restrict act0, const uint32_t * restrict act1, HVX_Vector mask_h4, HVX_Vector lut) {
    HVX_Vector v_sum0 = Q6_V_vzero();
    HVX_Vector v_sum1 = Q6_V_vzero();

    #pragma unroll
    for (int i = 0; i < NVFP4_VECS_PER_GROUP; i++) {
        HVX_Vector v_src = vptr[i];
        HVX_Vector v_W0  = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v_src, mask_h4), lut, 0);
        HVX_Vector v_W1  = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v_src, 4), lut, 0);

        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_W0, Q6_V_vsplat_R((int32_t) act0[i * 2 + 0]));
        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, v_W1, Q6_V_vsplat_R((int32_t) act0[i * 2 + 1]));

        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_W0, Q6_V_vsplat_R((int32_t) act1[i * 2 + 0]));
        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, v_W1, Q6_V_vsplat_R((int32_t) act1[i * 2 + 1]));
    }

    return Q6_W_vcombine_VV(v_sum1, v_sum0);
}

static void tiled_vec_dot_nvfp4_32x1(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;
    const uint32_t padded = htp_tensor_get_tile_padded_size(HTP_TYPE_NVFP4);

    // Keep accumulator in IEEE FP32 across hvx_tiled_q8_stage_l1d to prevent QF32 stack-spill zero-row corruption
    HVX_Vector v_acc_sf = Q6_V_vzero();
    hvx_tiled_q8_tile_t l1d[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d, y_q, k0, cnt);

        const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
        const HVX_Vector lut     = *(const HVX_Vector *) kvalues_mxfp4_lut;
        for (uint32_t kt = 0; kt < cnt; kt++) {
            const uint8_t * restrict tile = tile_ptr + (k0 + kt) * padded;
            const HVX_Vector * restrict vptr = (const HVX_Vector *) tile;
            const hvx_tiled_q8_tile_t * restrict t = &l1d[kt];

            HVX_Vector v_sum0 = accum_nvfp4_group_32x1(vptr, t->a, mask_h4, lut);
            HVX_Vector v_sum1 = accum_nvfp4_group_32x1(vptr + NVFP4_VECS_PER_GROUP, t->a + NVFP4_ACT_PER_GROUP, mask_h4, lut);

            HVX_Vector v_d0, v_d1;
            nvfp4_load_scales(tile, &v_d0, &v_d1);

            HVX_Vector v_scale_a = Q6_V_lo_W(hvx_vec_f16_to_f32_shuff(Q6_V_vsplat_R((int32_t) t->scale_pair)));

            HVX_Vector v_t_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_sum0), v_d0),
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_sum1), v_d1)));

            v_acc_sf = hvx_tiled_acc_f32(v_acc_sf, Q6_Vqf32_vmpy_VsfVsf(v_t_sf, v_scale_a));
        }
    }

    HVX_Vector v_sum_float = hvx_vec_mul_f32_f32(v_acc_sf, hvx_vec_splat_f32(0.5f));

    store_row(s, valid_rows, v_sum_float, sz);
}

static void tiled_vec_dot_nvfp4_32x2(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q = vy0;
    const uint8_t * restrict y1_q = vy1;
    const uint32_t padded = htp_tensor_get_tile_padded_size(HTP_TYPE_NVFP4);

    HVX_Vector v_acc_sf_c0 = Q6_V_vzero();
    HVX_Vector v_acc_sf_c1 = Q6_V_vzero();
    HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector lut = *(const HVX_Vector *) kvalues_mxfp4_lut;
    hvx_tiled_q8_tile_t l1d0[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));
    hvx_tiled_q8_tile_t l1d1[HTP_MM_TILED_Q8_CHUNK] __attribute__((aligned(128)));

    const uint32_t n_k_tiles = n / 32;
    for (uint32_t k0 = 0; k0 < n_k_tiles; k0 += HTP_MM_TILED_Q8_CHUNK) {
        const uint32_t cnt = (k0 + HTP_MM_TILED_Q8_CHUNK <= n_k_tiles) ? HTP_MM_TILED_Q8_CHUNK : (n_k_tiles - k0);
        hvx_tiled_q8_stage_l1d(l1d0, y0_q, k0, cnt);
        hvx_tiled_q8_stage_l1d(l1d1, y1_q, k0, cnt);

        for (uint32_t kt = 0; kt < cnt; kt++) {
            const uint8_t * restrict tile = tile_ptr + (k0 + kt) * padded;
            const HVX_Vector * restrict vptr = (const HVX_Vector *) tile;
            const hvx_tiled_q8_tile_t * restrict t0 = &l1d0[kt];
            const hvx_tiled_q8_tile_t * restrict t1 = &l1d1[kt];

            HVX_Vector v_d0, v_d1;
            nvfp4_load_scales(tile, &v_d0, &v_d1);

            HVX_VectorPair v_g0 = accum_nvfp4_group_32x2(vptr, t0->a, t1->a, mask_h4, lut);
            HVX_Vector v_t0_qf = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(v_g0)), v_d0);
            HVX_Vector v_t1_qf = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(v_g0)), v_d0);

            HVX_VectorPair v_g1 = accum_nvfp4_group_32x2(vptr + NVFP4_VECS_PER_GROUP, t0->a + NVFP4_ACT_PER_GROUP, t1->a + NVFP4_ACT_PER_GROUP, mask_h4, lut);
            HVX_Vector v_t0_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(v_t0_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(v_g1)), v_d1)));
            HVX_Vector v_t1_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(v_t1_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(v_g1)), v_d1)));

            HVX_Vector v_scale_a_c0 = Q6_V_lo_W(hvx_vec_f16_to_f32_shuff(Q6_V_vsplat_R((int32_t) t0->scale_pair)));
            HVX_Vector v_scale_a_c1 = Q6_V_lo_W(hvx_vec_f16_to_f32_shuff(Q6_V_vsplat_R((int32_t) t1->scale_pair)));

            v_acc_sf_c0 = hvx_tiled_acc_f32(v_acc_sf_c0, Q6_Vqf32_vmpy_VsfVsf(v_t0_sf, v_scale_a_c0));
            v_acc_sf_c1 = hvx_tiled_acc_f32(v_acc_sf_c1, Q6_Vqf32_vmpy_VsfVsf(v_t1_sf, v_scale_a_c1));
        }
    }

    HVX_Vector v_sum_float_c0 = hvx_vec_mul_f32_f32(v_acc_sf_c0, hvx_vec_splat_f32(0.5f));
    HVX_Vector v_sum_float_c1 = hvx_vec_mul_f32_f32(v_acc_sf_c1, hvx_vec_splat_f32(0.5f));

    store_row(s0, valid_rows, v_sum_float_c0, sz0);
    store_row(s1, valid_rows, v_sum_float_c1, sz1);
}

static void tiled_vec_dot_f8_e4m3_32x1(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    const HVX_Vector * restrict vptr  = (const HVX_Vector *) vx;
    const HVX_Vector * restrict v_act = (const HVX_Vector *) vy;
    const uint32_t n_vecs   = ((n + 31) / 32) * 8;
    const uint32_t n_chunks = n_vecs / 16;
    const uint32_t rem      = n_vecs % 16;

    // Stage compact f16 activations from uncached VTCM into cached L1D stack via HVX vmem
    uint32_t l1d_buf[2][32] __attribute__((aligned(128)));
    HVX_VectorPair acc = Q6_W_vzero();

    if (n_chunks > 0) {
        *(HVX_Vector *) l1d_buf[0] = v_act[0];
    }
    for (uint32_t k = 0; k < n_chunks; k++) {
        const uint32_t cur = k & 1u;
        if (k + 1 < n_chunks) {
            *(HVX_Vector *) l1d_buf[cur ^ 1u] = v_act[k + 1];
        }
        const uint32_t * restrict   b  = l1d_buf[cur];
        const HVX_Vector * restrict wp = vptr + k * 16;
        for (uint32_t cp = 0; cp < 16; cp++) {
            HVX_VectorPair vp_u16 = Q6_Wuh_vunpack_Vub(wp[cp]);
            HVX_VectorPair vp_k   = Q6_W_vdeal_VVR(Q6_V_hi_W(vp_u16), Q6_V_lo_W(vp_u16), -4);
            HVX_Vector     v_w0   = f8_e4m3_to_f16(Q6_V_lo_W(vp_k));
            HVX_Vector     v_w1   = f8_e4m3_to_f16(Q6_V_hi_W(vp_k));
            acc = hvx_vec_mpyacc_f32_f16(acc, v_w0, Q6_V_vsplat_R(b[2 * cp + 0]));
            acc = hvx_vec_mpyacc_f32_f16(acc, v_w1, Q6_V_vsplat_R(b[2 * cp + 1]));
        }
    }
    if (rem) {
        *(HVX_Vector *) l1d_buf[0] = v_act[n_chunks];
        const uint32_t * restrict   b  = l1d_buf[0];
        const HVX_Vector * restrict wp = vptr + n_chunks * 16;
        for (uint32_t cp = 0; cp < rem; cp++) {
            HVX_VectorPair vp_u16 = Q6_Wuh_vunpack_Vub(wp[cp]);
            HVX_VectorPair vp_k   = Q6_W_vdeal_VVR(Q6_V_hi_W(vp_u16), Q6_V_lo_W(vp_u16), -4);
            HVX_Vector     v_w0   = f8_e4m3_to_f16(Q6_V_lo_W(vp_k));
            HVX_Vector     v_w1   = f8_e4m3_to_f16(Q6_V_hi_W(vp_k));
            acc = hvx_vec_mpyacc_f32_f16(acc, v_w0, Q6_V_vsplat_R(b[2 * cp + 0]));
            acc = hvx_vec_mpyacc_f32_f16(acc, v_w1, Q6_V_vsplat_R(b[2 * cp + 1]));
        }
    }

    HVX_Vector v_sum = hvx_vec_add_f32_f32(Q6_V_lo_W(acc), Q6_V_hi_W(acc));

    store_row(s, valid_rows, v_sum, sz);
}

static void tiled_vec_dot_f8_e4m3_32x2(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    const HVX_Vector * restrict vptr   = (const HVX_Vector *) vx;
    const HVX_Vector * restrict v_act0 = (const HVX_Vector *) vy0;
    const HVX_Vector * restrict v_act1 = (const HVX_Vector *) vy1;
    const uint32_t n_vecs   = ((n + 31) / 32) * 8;
    const uint32_t n_chunks = n_vecs / 16;
    const uint32_t rem      = n_vecs % 16;

    uint32_t l1d_buf[2][2][32] __attribute__((aligned(128)));
    HVX_VectorPair acc0 = Q6_W_vzero();
    HVX_VectorPair acc1 = Q6_W_vzero();

    if (n_chunks > 0) {
        *(HVX_Vector *) l1d_buf[0][0] = v_act0[0];
        *(HVX_Vector *) l1d_buf[0][1] = v_act1[0];
    }
    for (uint32_t k = 0; k < n_chunks; k++) {
        const uint32_t cur = k & 1u;
        if (k + 1 < n_chunks) {
            const uint32_t nxt = cur ^ 1u;
            *(HVX_Vector *) l1d_buf[nxt][0] = v_act0[k + 1];
            *(HVX_Vector *) l1d_buf[nxt][1] = v_act1[k + 1];
        }
        const uint32_t * restrict   b0 = l1d_buf[cur][0];
        const uint32_t * restrict   b1 = l1d_buf[cur][1];
        const HVX_Vector * restrict wp = vptr + k * 16;
        for (uint32_t cp = 0; cp < 16; cp++) {
            HVX_VectorPair vp_u16 = Q6_Wuh_vunpack_Vub(wp[cp]);
            HVX_VectorPair vp_k   = Q6_W_vdeal_VVR(Q6_V_hi_W(vp_u16), Q6_V_lo_W(vp_u16), -4);
            HVX_Vector     v_w0   = f8_e4m3_to_f16(Q6_V_lo_W(vp_k));
            HVX_Vector     v_w1   = f8_e4m3_to_f16(Q6_V_hi_W(vp_k));
            acc0 = hvx_vec_mpyacc_f32_f16(acc0, v_w0, Q6_V_vsplat_R(b0[2 * cp + 0]));
            acc1 = hvx_vec_mpyacc_f32_f16(acc1, v_w0, Q6_V_vsplat_R(b1[2 * cp + 0]));
            acc0 = hvx_vec_mpyacc_f32_f16(acc0, v_w1, Q6_V_vsplat_R(b0[2 * cp + 1]));
            acc1 = hvx_vec_mpyacc_f32_f16(acc1, v_w1, Q6_V_vsplat_R(b1[2 * cp + 1]));
        }
    }
    if (rem) {
        *(HVX_Vector *) l1d_buf[0][0] = v_act0[n_chunks];
        *(HVX_Vector *) l1d_buf[0][1] = v_act1[n_chunks];
        const uint32_t * restrict   b0 = l1d_buf[0][0];
        const uint32_t * restrict   b1 = l1d_buf[0][1];
        const HVX_Vector * restrict wp = vptr + n_chunks * 16;
        for (uint32_t cp = 0; cp < rem; cp++) {
            HVX_VectorPair vp_u16 = Q6_Wuh_vunpack_Vub(wp[cp]);
            HVX_VectorPair vp_k   = Q6_W_vdeal_VVR(Q6_V_hi_W(vp_u16), Q6_V_lo_W(vp_u16), -4);
            HVX_Vector     v_w0   = f8_e4m3_to_f16(Q6_V_lo_W(vp_k));
            HVX_Vector     v_w1   = f8_e4m3_to_f16(Q6_V_hi_W(vp_k));
            acc0 = hvx_vec_mpyacc_f32_f16(acc0, v_w0, Q6_V_vsplat_R(b0[2 * cp + 0]));
            acc1 = hvx_vec_mpyacc_f32_f16(acc1, v_w0, Q6_V_vsplat_R(b1[2 * cp + 0]));
            acc0 = hvx_vec_mpyacc_f32_f16(acc0, v_w1, Q6_V_vsplat_R(b0[2 * cp + 1]));
            acc1 = hvx_vec_mpyacc_f32_f16(acc1, v_w1, Q6_V_vsplat_R(b1[2 * cp + 1]));
        }
    }

    HVX_Vector v_sum0 = hvx_vec_add_f32_f32(Q6_V_lo_W(acc0), Q6_V_hi_W(acc0));
    HVX_Vector v_sum1 = hvx_vec_add_f32_f32(Q6_V_lo_W(acc1), Q6_V_hi_W(acc1));

    store_row(s0, valid_rows, v_sum0, sz0);
    store_row(s1, valid_rows, v_sum1, sz1);
}

static void tiled_vec_dot_f16_32x1(const uint32_t n, void * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    const HVX_Vector * restrict vptr  = (const HVX_Vector *) vx;
    const HVX_Vector * restrict v_act = (const HVX_Vector *) vy;
    const uint32_t n_vecs   = ((n + 31) / 32) * 16;
    const uint32_t n_chunks = n_vecs / 32;
    const uint32_t rem      = n_vecs % 32;

    uint32_t l1d_buf[2][32] __attribute__((aligned(128)));
    HVX_VectorPair acc = Q6_W_vzero();

    if (n_chunks > 0) {
        *(HVX_Vector *) l1d_buf[0] = v_act[0];
    }
    for (uint32_t k = 0; k < n_chunks; k++) {
        const uint32_t cur = k & 1u;
        if (k + 1 < n_chunks) {
            *(HVX_Vector *) l1d_buf[cur ^ 1u] = v_act[k + 1];
        }
        const uint32_t * restrict   b  = l1d_buf[cur];
        const HVX_Vector * restrict wp = vptr + k * 32;
        #pragma unroll(4)
        for (uint32_t cp = 0; cp < 32; cp++) {
            acc = hvx_vec_mpyacc_f32_f16(acc, wp[cp], Q6_V_vsplat_R(b[cp]));
        }
    }
    if (rem) {
        *(HVX_Vector *) l1d_buf[0] = v_act[n_chunks];
        const uint32_t * restrict   b  = l1d_buf[0];
        const HVX_Vector * restrict wp = vptr + n_chunks * 32;
        #pragma unroll(4)
        for (uint32_t cp = 0; cp < rem; cp++) {
            acc = hvx_vec_mpyacc_f32_f16(acc, wp[cp], Q6_V_vsplat_R(b[cp]));
        }
    }

    HVX_Vector v_sum = hvx_vec_add_f32_f32(Q6_V_lo_W(acc), Q6_V_hi_W(acc));

    store_row(s, valid_rows, v_sum, sz);
}

static void tiled_vec_dot_f16_32x2(const uint32_t n, void * restrict s0, void * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row) {
    const HVX_Vector * restrict vptr   = (const HVX_Vector *) vx;
    const HVX_Vector * restrict v_act0 = (const HVX_Vector *) vy0;
    const HVX_Vector * restrict v_act1 = (const HVX_Vector *) vy1;
    const uint32_t n_vecs   = ((n + 31) / 32) * 16;
    const uint32_t n_chunks = n_vecs / 32;
    const uint32_t rem      = n_vecs % 32;

    uint32_t l1d_buf[2][2][32] __attribute__((aligned(128)));
    HVX_VectorPair acc0 = Q6_W_vzero();
    HVX_VectorPair acc1 = Q6_W_vzero();

    if (n_chunks > 0) {
        *(HVX_Vector *) l1d_buf[0][0] = v_act0[0];
        *(HVX_Vector *) l1d_buf[0][1] = v_act1[0];
    }
    for (uint32_t k = 0; k < n_chunks; k++) {
        const uint32_t cur = k & 1u;
        if (k + 1 < n_chunks) {
            const uint32_t nxt = cur ^ 1u;
            *(HVX_Vector *) l1d_buf[nxt][0] = v_act0[k + 1];
            *(HVX_Vector *) l1d_buf[nxt][1] = v_act1[k + 1];
        }
        const uint32_t * restrict   b0 = l1d_buf[cur][0];
        const uint32_t * restrict   b1 = l1d_buf[cur][1];
        const HVX_Vector * restrict wp = vptr + k * 32;
        #pragma unroll(4)
        for (uint32_t cp = 0; cp < 32; cp++) {
            HVX_Vector v_w = wp[cp];
            acc0 = hvx_vec_mpyacc_f32_f16(acc0, v_w, Q6_V_vsplat_R(b0[cp]));
            acc1 = hvx_vec_mpyacc_f32_f16(acc1, v_w, Q6_V_vsplat_R(b1[cp]));
        }
    }
    if (rem) {
        *(HVX_Vector *) l1d_buf[0][0] = v_act0[n_chunks];
        *(HVX_Vector *) l1d_buf[0][1] = v_act1[n_chunks];
        const uint32_t * restrict   b0 = l1d_buf[0][0];
        const uint32_t * restrict   b1 = l1d_buf[0][1];
        const HVX_Vector * restrict wp = vptr + n_chunks * 32;
        #pragma unroll(4)
        for (uint32_t cp = 0; cp < rem; cp++) {
            HVX_Vector v_w = wp[cp];
            acc0 = hvx_vec_mpyacc_f32_f16(acc0, v_w, Q6_V_vsplat_R(b0[cp]));
            acc1 = hvx_vec_mpyacc_f32_f16(acc1, v_w, Q6_V_vsplat_R(b1[cp]));
        }
    }

    HVX_Vector v_sum0 = hvx_vec_add_f32_f32(Q6_V_lo_W(acc0), Q6_V_hi_W(acc0));
    HVX_Vector v_sum1 = hvx_vec_add_f32_f32(Q6_V_lo_W(acc1), Q6_V_hi_W(acc1));

    store_row(s0, valid_rows, v_sum0, sz0);
    store_row(s1, valid_rows, v_sum1, sz1);
}

static __attribute__((noinline)) void tiled_vec_dot_f16_32x4(
        const uint32_t n,
        void * restrict s0, void * restrict s1, void * restrict s2, void * restrict s3,
        const void * restrict vx,
        const void * restrict vy0, const void * restrict vy1, const void * restrict vy2, const void * restrict vy3,
        uint32_t valid_rows, const void * restrict sz, hvx_tiled_store_row_fn_t store_row) {
    const HVX_Vector * restrict vptr   = (const HVX_Vector *) vx;
    const HVX_Vector * restrict v_act0 = (const HVX_Vector *) vy0;
    const HVX_Vector * restrict v_act1 = (const HVX_Vector *) vy1;
    const HVX_Vector * restrict v_act2 = (const HVX_Vector *) vy2;
    const HVX_Vector * restrict v_act3 = (const HVX_Vector *) vy3;
    const uint32_t n_vecs   = ((n + 31) / 32) * 16;
    const uint32_t n_chunks = n_vecs / 32;
    const uint32_t rem      = n_vecs % 32;

    uint64_t l1d_buf[2][4][16] __attribute__((aligned(128)));
    HVX_VectorPair acc0 = Q6_W_vzero();
    HVX_VectorPair acc1 = Q6_W_vzero();
    HVX_VectorPair acc2 = Q6_W_vzero();
    HVX_VectorPair acc3 = Q6_W_vzero();

    if (n_chunks > 0) {
        *(HVX_Vector *) l1d_buf[0][0] = v_act0[0];
        *(HVX_Vector *) l1d_buf[0][1] = v_act1[0];
        *(HVX_Vector *) l1d_buf[0][2] = v_act2[0];
        *(HVX_Vector *) l1d_buf[0][3] = v_act3[0];
    }
    for (uint32_t k = 0; k < n_chunks; k++) {
        const uint32_t cur = k & 1u;
        if (k + 1 < n_chunks) {
            const uint32_t nxt = cur ^ 1u;
            *(HVX_Vector *) l1d_buf[nxt][0] = v_act0[k + 1];
            *(HVX_Vector *) l1d_buf[nxt][1] = v_act1[k + 1];
            *(HVX_Vector *) l1d_buf[nxt][2] = v_act2[k + 1];
            *(HVX_Vector *) l1d_buf[nxt][3] = v_act3[k + 1];
        }
        const uint64_t * restrict   b0 = l1d_buf[cur][0];
        const uint64_t * restrict   b1 = l1d_buf[cur][1];
        const uint64_t * restrict   b2 = l1d_buf[cur][2];
        const uint64_t * restrict   b3 = l1d_buf[cur][3];
        const HVX_Vector * restrict wp = vptr + k * 32;
        #pragma clang loop unroll(disable)
        for (uint32_t cp = 0; cp < 16; cp++) {
            const uint64_t p0 = b0[cp], p1 = b1[cp], p2 = b2[cp], p3 = b3[cp];
            const HVX_Vector w0 = wp[2 * cp + 0];
            const HVX_Vector w1 = wp[2 * cp + 1];
            acc0 = hvx_vec_mpyacc_f32_f16(acc0, w0, Q6_V_vsplat_R((uint32_t) p0));
            acc1 = hvx_vec_mpyacc_f32_f16(acc1, w0, Q6_V_vsplat_R((uint32_t) p1));
            acc2 = hvx_vec_mpyacc_f32_f16(acc2, w0, Q6_V_vsplat_R((uint32_t) p2));
            acc3 = hvx_vec_mpyacc_f32_f16(acc3, w0, Q6_V_vsplat_R((uint32_t) p3));
            acc0 = hvx_vec_mpyacc_f32_f16(acc0, w1, Q6_V_vsplat_R((uint32_t) (p0 >> 32)));
            acc1 = hvx_vec_mpyacc_f32_f16(acc1, w1, Q6_V_vsplat_R((uint32_t) (p1 >> 32)));
            acc2 = hvx_vec_mpyacc_f32_f16(acc2, w1, Q6_V_vsplat_R((uint32_t) (p2 >> 32)));
            acc3 = hvx_vec_mpyacc_f32_f16(acc3, w1, Q6_V_vsplat_R((uint32_t) (p3 >> 32)));
        }
    }
    if (rem) {
        *(HVX_Vector *) l1d_buf[0][0] = v_act0[n_chunks];
        *(HVX_Vector *) l1d_buf[0][1] = v_act1[n_chunks];
        *(HVX_Vector *) l1d_buf[0][2] = v_act2[n_chunks];
        *(HVX_Vector *) l1d_buf[0][3] = v_act3[n_chunks];
        const uint32_t * restrict   b0 = (const uint32_t *) l1d_buf[0][0];
        const uint32_t * restrict   b1 = (const uint32_t *) l1d_buf[0][1];
        const uint32_t * restrict   b2 = (const uint32_t *) l1d_buf[0][2];
        const uint32_t * restrict   b3 = (const uint32_t *) l1d_buf[0][3];
        const HVX_Vector * restrict wp = vptr + n_chunks * 32;
        #pragma clang loop unroll(disable)
        for (uint32_t cp = 0; cp < rem; cp++) {
            HVX_Vector v_w = wp[cp];
            acc0 = hvx_vec_mpyacc_f32_f16(acc0, v_w, Q6_V_vsplat_R(b0[cp]));
            acc1 = hvx_vec_mpyacc_f32_f16(acc1, v_w, Q6_V_vsplat_R(b1[cp]));
            acc2 = hvx_vec_mpyacc_f32_f16(acc2, v_w, Q6_V_vsplat_R(b2[cp]));
            acc3 = hvx_vec_mpyacc_f32_f16(acc3, v_w, Q6_V_vsplat_R(b3[cp]));
        }
    }

    store_row(s0, valid_rows, hvx_vec_add_f32_f32(Q6_V_lo_W(acc0), Q6_V_hi_W(acc0)), sz);
    store_row(s1, valid_rows, hvx_vec_add_f32_f32(Q6_V_lo_W(acc1), Q6_V_hi_W(acc1)), sz);
    store_row(s2, valid_rows, hvx_vec_add_f32_f32(Q6_V_lo_W(acc2), Q6_V_hi_W(acc2)), sz);
    store_row(s3, valid_rows, hvx_vec_add_f32_f32(Q6_V_lo_W(acc3), Q6_V_hi_W(acc3)), sz);
}


static inline void quantize_f32_q8_0_tiled_kernel(
    const uint8_t * restrict src_data,
    uint8_t * restrict dst_data,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t nrows,
    size_t src_row_size,
    size_t dst_row_size
) {
    (void) tmp_data;
    for (uint32_t i = 0; i < nrows; ++i) {
        quantize_row_f32_q8_0_tiled((float *) src_data, dst_data, ne0);
        dst_data += dst_row_size;
        src_data += src_row_size;
    }
}

static inline void quantize_f16_q8_0_tiled_kernel(
    const uint8_t * restrict src_data,
    uint8_t * restrict dst_data,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t nrows,
    size_t src_row_size,
    size_t dst_row_size
) {
    (void) tmp_data;
    for (uint32_t i = 0; i < nrows; ++i) {
        quantize_row_f16_q8_0_tiled((const __fp16 *) src_data, dst_data, ne0);
        dst_data += dst_row_size;
        src_data += src_row_size;
    }
}

static inline void quantize_f32_q8_1_tiled_kernel(
    const uint8_t * restrict src_data,
    uint8_t * restrict dst_data,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t nrows,
    size_t src_row_size,
    size_t dst_row_size
) {
    (void) tmp_data;
    for (uint32_t i = 0; i < nrows; ++i) {
        quantize_row_f32_q8_1_tiled((float *) src_data, dst_data, ne0);
        dst_data += dst_row_size;
        src_data += src_row_size;
    }
}

static inline void quantize_f16_q8_1_tiled_kernel(
    const uint8_t * restrict src_data,
    uint8_t * restrict dst_data,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t nrows,
    size_t src_row_size,
    size_t dst_row_size
) {
    (void) tmp_data;
    for (uint32_t i = 0; i < nrows; ++i) {
        quantize_row_f16_q8_1_tiled((const __fp16 *) src_data, dst_data, ne0);
        dst_data += dst_row_size;
        src_data += src_row_size;
    }
}

static inline void quantize_f32_q8_1_s16_tiled_kernel(
    const uint8_t * restrict src_data,
    uint8_t * restrict dst_data,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t nrows,
    size_t src_row_size,
    size_t dst_row_size
) {
    (void) tmp_data;
    for (uint32_t i = 0; i < nrows; ++i) {
        quantize_row_f32_q8_1_s16_tiled((float *) src_data, dst_data, ne0);
        dst_data += dst_row_size;
        src_data += src_row_size;
    }
}

static inline void quantize_f16_q8_1_s16_tiled_kernel(
    const uint8_t * restrict src_data,
    uint8_t * restrict dst_data,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t nrows,
    size_t src_row_size,
    size_t dst_row_size
) {
    (void) tmp_data;
    for (uint32_t i = 0; i < nrows; ++i) {
        quantize_row_f16_q8_1_s16_tiled((const __fp16 *) src_data, dst_data, ne0);
        dst_data += dst_row_size;
        src_data += src_row_size;
    }
}

static inline void quantize_f32_f16_tiled_kernel(
    const uint8_t * restrict src_data,
    uint8_t * restrict dst_data,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t nrows,
    size_t src_row_size,
    size_t dst_row_size
) {
    (void) tmp_data;
    for (uint32_t i = 0; i < nrows; ++i) {
        quantize_row_f32_f16_tiled((const float *) src_data, dst_data, ne0);
        dst_data += dst_row_size;
        src_data += src_row_size;
    }
}

static inline void quantize_f16_f16_tiled_kernel(
    const uint8_t * restrict src_data,
    uint8_t * restrict dst_data,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t nrows,
    size_t src_row_size,
    size_t dst_row_size
) {
    (void) tmp_data;
    for (uint32_t i = 0; i < nrows; ++i) {
        quantize_row_f16_f16_tiled((const __fp16 *) src_data, dst_data, ne0);
        dst_data += dst_row_size;
        src_data += src_row_size;
    }
}

static inline void quantize_f32_q8_0_tiled_block_kernel(
    const float * restrict src,
    uint8_t * restrict dst,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t ib_first,
    uint32_t ib_last,
    size_t src_row_size,
    size_t dst_row_size,
    uint32_t r,
    uint32_t c
) {
    (void) tmp_data;
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (ne0 + qk - 1) / qk;

    for (uint32_t ib = ib_first; ib < ib_last; ++ib) {
        const float * restrict src_ptr = (const float *) ((const uint8_t *) src + r * src_row_size + c * qk * sizeof(float));
        uint8_t * restrict dst_ptr = dst + r * dst_row_size + c * 4 * HTP_MM_ACT_TILE_SIZE_Q8_0;

        quantize_block_f32_q8_0_tiled((float *) src_ptr, dst_ptr);

        c++;
        if (c == nb) {
            c = 0;
            r++;
        }
    }
}

static inline void quantize_f16_q8_0_tiled_block_kernel(
    const __fp16 * restrict src,
    uint8_t * restrict dst,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t ib_first,
    uint32_t ib_last,
    size_t src_row_size,
    size_t dst_row_size,
    uint32_t r,
    uint32_t c
) {
    (void) tmp_data;
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (ne0 + qk - 1) / qk;

    for (uint32_t ib = ib_first; ib < ib_last; ++ib) {
        const __fp16 * restrict src_ptr = (const __fp16 *) ((const uint8_t *) src + r * src_row_size + c * qk * sizeof(__fp16));
        uint8_t * restrict dst_ptr = dst + r * dst_row_size + c * 4 * HTP_MM_ACT_TILE_SIZE_Q8_0;

        quantize_block_f16_q8_0_tiled(src_ptr, dst_ptr);

        c++;
        if (c == nb) {
            c = 0;
            r++;
        }
    }
}

static inline void quantize_f32_q8_1_tiled_block_kernel(
    const float * restrict src,
    uint8_t * restrict dst,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t ib_first,
    uint32_t ib_last,
    size_t src_row_size,
    size_t dst_row_size,
    uint32_t r,
    uint32_t c
) {
    (void) tmp_data;
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (ne0 + qk - 1) / qk;

    for (uint32_t ib = ib_first; ib < ib_last; ++ib) {
        const float * restrict src_ptr = (const float *) ((const uint8_t *) src + r * src_row_size + c * qk * sizeof(float));
        uint8_t * restrict dst_ptr = dst + r * dst_row_size + c * 4 * HTP_MM_ACT_TILE_SIZE_Q8_1;

        quantize_block_f32_q8_1_tiled((float *) src_ptr, dst_ptr);

        c++;
        if (c == nb) {
            c = 0;
            r++;
        }
    }
}

static inline void quantize_f16_q8_1_tiled_block_kernel(
    const __fp16 * restrict src,
    uint8_t * restrict dst,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t ib_first,
    uint32_t ib_last,
    size_t src_row_size,
    size_t dst_row_size,
    uint32_t r,
    uint32_t c
) {
    (void) tmp_data;
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (ne0 + qk - 1) / qk;

    for (uint32_t ib = ib_first; ib < ib_last; ++ib) {
        const __fp16 * restrict src_ptr = (const __fp16 *) ((const uint8_t *) src + r * src_row_size + c * qk * sizeof(__fp16));
        uint8_t * restrict dst_ptr = dst + r * dst_row_size + c * 4 * HTP_MM_ACT_TILE_SIZE_Q8_1;

        quantize_block_f16_q8_1_tiled(src_ptr, dst_ptr);

        c++;
        if (c == nb) {
            c = 0;
            r++;
        }
    }
}

static inline void quantize_f32_q8_1_s16_tiled_block_kernel(
    const float * restrict src,
    uint8_t * restrict dst,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t ib_first,
    uint32_t ib_last,
    size_t src_row_size,
    size_t dst_row_size,
    uint32_t r,
    uint32_t c
) {
    (void) tmp_data;
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (ne0 + qk - 1) / qk;

    for (uint32_t ib = ib_first; ib < ib_last; ++ib) {
        const float * restrict src_ptr = (const float *) ((const uint8_t *) src + r * src_row_size + c * qk * sizeof(float));
        uint8_t * restrict dst_ptr = dst + r * dst_row_size + c * 4 * HTP_MM_ACT_TILE_SIZE_Q8_1;

        quantize_block_f32_q8_1_s16_tiled((float *) src_ptr, dst_ptr, src_ptr - (c & 1) * qk);  // super-block of 256 k

        c++;
        if (c == nb) {
            c = 0;
            r++;
        }
    }
}

static inline void quantize_f16_q8_1_s16_tiled_block_kernel(
    const __fp16 * restrict src,
    uint8_t * restrict dst,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t ib_first,
    uint32_t ib_last,
    size_t src_row_size,
    size_t dst_row_size,
    uint32_t r,
    uint32_t c
) {
    (void) tmp_data;
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (ne0 + qk - 1) / qk;

    for (uint32_t ib = ib_first; ib < ib_last; ++ib) {
        const __fp16 * restrict src_ptr = (const __fp16 *) ((const uint8_t *) src + r * src_row_size + c * qk * sizeof(__fp16));
        uint8_t * restrict dst_ptr = dst + r * dst_row_size + c * 4 * HTP_MM_ACT_TILE_SIZE_Q8_1;

        quantize_block_f16_q8_1_s16_tiled(src_ptr, dst_ptr, src_ptr - (c & 1) * qk);  // super-block of 256 k

        c++;
        if (c == nb) {
            c = 0;
            r++;
        }
    }
}

static inline void quantize_f32_f16_tiled_block_kernel(
    const float * restrict src,
    uint8_t * restrict dst,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t ib_first,
    uint32_t ib_last,
    size_t src_row_size,
    size_t dst_row_size,
    uint32_t r,
    uint32_t c
) {
    (void) tmp_data;
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (ne0 + qk - 1) / qk;

    for (uint32_t ib = ib_first; ib < ib_last; ++ib) {
        const float * restrict src_ptr = (const float *) ((const uint8_t *) src + r * src_row_size + c * qk * sizeof(float));
        uint8_t * restrict dst_ptr = dst + r * dst_row_size + c * 4 * HTP_MM_ACT_TILE_SIZE_F16;

        quantize_block_f32_f16_tiled(src_ptr, dst_ptr);

        c++;
        if (c == nb) {
            c = 0;
            r++;
        }
    }
}

static inline void quantize_f16_f16_tiled_block_kernel(
    const __fp16 * restrict src,
    uint8_t * restrict dst,
    uint8_t * restrict tmp_data,
    uint32_t ne0,
    uint32_t ib_first,
    uint32_t ib_last,
    size_t src_row_size,
    size_t dst_row_size,
    uint32_t r,
    uint32_t c
) {
    (void) tmp_data;
    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (ne0 + qk - 1) / qk;

    for (uint32_t ib = ib_first; ib < ib_last; ++ib) {
        const __fp16 * restrict src_ptr = (const __fp16 *) ((const uint8_t *) src + r * src_row_size + c * qk * sizeof(__fp16));
        uint8_t * restrict dst_ptr = dst + r * dst_row_size + c * 4 * HTP_MM_ACT_TILE_SIZE_F16;

        quantize_block_f16_f16_tiled(src_ptr, dst_ptr);

        c++;
        if (c == nb) {
            c = 0;
            r++;
        }
    }
}
