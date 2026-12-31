#ifndef HTP_MATMUL_OPS_H
#define HTP_MATMUL_OPS_H

#include <stdint.h>
#include <stddef.h>
#include "htp-ops.h"
#include "htp-tensor.h"
#include "hex-fastdiv.h"
#include "hex-common.h"
#include "htp-vtcm.h"

#ifdef __cplusplus
extern "C" {
#endif

// --- HMX Tile Constraints ---
#define HTP_MM_HMX_TILE_N_COLS        32
#define HTP_MM_HMX_TILE_N_ROWS        32
#define HTP_MM_HMX_TILE_SIZE          (32 * 32 * sizeof(__fp16)) // 2048 bytes
#define HTP_MM_HMX_TILE_N_ELMS        1024
#define HTP_MM_HMX_MIN_NROWS          4
#define HTP_MM_HMX_WEIGHT_B_TILE_SIZE 1024
#define HTP_MM_HMX_BIAS_BANK_SIZE     256
#define HTP_MM_HMX_W8A8_KGROUP        2048u
#define HTP_MM_HMX_W8A8_KGROUP_TILES  64u

#define HTP_MM_WEIGHT_TILE_K_Q2_0             64
#define HTP_MM_WEIGHT_TILE_SIZE_Q2_0          HTP_TENSOR_TILE_SIZE_Q2_0
#define HTP_MM_WEIGHT_ALIGNED_TILE_SIZE_Q2_0  640

// --- Activation Tiled Block Sizes (including padding) ---
#define HTP_MM_ACT_BLOCK_K             128
#define HTP_MM_ACT_TILE_SIZE_Q8_0      64
#define HTP_MM_ACT_TILE_SIZE_Q8_1      64
#define HTP_MM_ACT_TILE_SIZE_F16       64

#define HTP_MM_MAX_PREFETCH 16

// --- Solver Cost Model Penalty Weights (HMX-specific) ---
#define HTP_MM_HMX_COST_W_DEQUANT 3 // cost penalty for quantized weight loading/dequantization
#define HTP_MM_HMX_COST_A_CONVERT 2 // cost penalty for activation loading/conversion

// --- DMA Activation Transfer Configuration ---
#define HTP_MM_DMA_ACT_ROWS_PER_STEP 2
#define HTP_MM_DMA_ACT_MULTIPLIER    (2 * HTP_MM_DMA_ACT_ROWS_PER_STEP)

enum htp_mm_kernel_type {
    HTP_MM_KERNEL_UNSUPPORTED = 0,

    // HMX paths
    HTP_MM_KERNEL_HMX_F16_2D,
    HTP_MM_KERNEL_HMX_F16_BATCHED,
    HTP_MM_KERNEL_HMX_W8A8_2D,
    HTP_MM_KERNEL_HMX_W8A8_BATCHED,

    // HVX floating-point paths
    HTP_MM_KERNEL_HVX_F16_F16_VTCM,
    HTP_MM_KERNEL_HVX_F32_F32_VTCM,
    HTP_MM_KERNEL_HVX_BF16_F32_VTCM,

    // HVX quantized paths
    HTP_MM_KERNEL_HVX_QUANT_ROW,      // standard row-wise parallel quantization
    HTP_MM_KERNEL_HVX_QUANT_BLOCK,    // parallel block-wise quantization

    // HVX tiny-K batched path
    HTP_MM_KERNEL_HVX_SMALLK,
};

static inline bool htp_mm_kernel_is_hmx_w8a8(int32_t kt) {
    return kt == HTP_MM_KERNEL_HMX_W8A8_2D || kt == HTP_MM_KERNEL_HMX_W8A8_BATCHED;
}

static inline bool htp_mm_kernel_is_hmx_f16(int32_t kt) {
    return kt == HTP_MM_KERNEL_HMX_F16_2D || kt == HTP_MM_KERNEL_HMX_F16_BATCHED;
}

static inline bool htp_mm_kernel_is_hmx_2d(int32_t kt) {
    return kt == HTP_MM_KERNEL_HMX_F16_2D || kt == HTP_MM_KERNEL_HMX_W8A8_2D;
}

static inline bool htp_mm_kernel_is_hmx_batched(int32_t kt) {
    return kt == HTP_MM_KERNEL_HMX_F16_BATCHED || kt == HTP_MM_KERNEL_HMX_W8A8_BATCHED;
}

static inline bool htp_is_hmx_w8a8_weight_type(int wtype) {
    return wtype == HTP_TYPE_Q4_0    || wtype == HTP_TYPE_Q8_0    ||
           wtype == HTP_TYPE_IQ4_NL  || wtype == HTP_TYPE_MXFP4   ||
           wtype == HTP_TYPE_Q5_0    || wtype == HTP_TYPE_Q1_0    ||
           wtype == HTP_TYPE_Q2_0    || wtype == HTP_TYPE_NVFP4   ||
           wtype == HTP_TYPE_Q3_K    || wtype == HTP_TYPE_Q6_K    ||
           wtype == HTP_TYPE_IQ2_XXS || wtype == HTP_TYPE_IQ2_XS  ||
           wtype == HTP_TYPE_IQ1_S   || wtype == HTP_TYPE_IQ3_XXS ||
           wtype == HTP_TYPE_IQ3_S   || wtype == HTP_TYPE_Q4_1    ||
           wtype == HTP_TYPE_Q4_K    || wtype == HTP_TYPE_Q5_1    ||
           wtype == HTP_TYPE_Q5_K    || wtype == HTP_TYPE_Q2_K    ||
           wtype == HTP_TYPE_F8_E4M3 || wtype == HTP_TYPE_IQ4_XS  ||
           wtype == HTP_TYPE_PTQ1_0;
}

static inline uint32_t htp_hmx_w8a8_min_k(int wtype) {
    switch (wtype) {
        case HTP_TYPE_IQ2_XXS:
        case HTP_TYPE_IQ2_XS:
        case HTP_TYPE_IQ1_S:
        case HTP_TYPE_IQ3_XXS:
        case HTP_TYPE_IQ3_S:
        case HTP_TYPE_Q2_K:
        case HTP_TYPE_Q3_K:
        case HTP_TYPE_Q4_K:
        case HTP_TYPE_Q5_K:
        case HTP_TYPE_Q6_K:
            return 256u;
        case HTP_TYPE_Q1_0:
        case HTP_TYPE_PTQ1_0:
            return 128u;
        default:
            return 64u;
    }
}

enum htp_mm_fused_scale_mode {
    HTP_MM_FUSED_SCALE_PER_TENSOR         = 0,
    HTP_MM_FUSED_SCALE_PER_CHANNEL        = 1,
    HTP_MM_FUSED_SCALE_PER_EXPERT         = 2,
    HTP_MM_FUSED_SCALE_PER_CHANNEL_EXPERT = 3,
};

static inline uint32_t htp_mm_scale_mode_get(uint16_t packed_mode, uint32_t w_idx) {
    return (packed_mode >> (2u * w_idx)) & 3u;
}

static inline bool htp_mm_scale_is_per_channel(uint32_t mode) {
    return mode == HTP_MM_FUSED_SCALE_PER_CHANNEL || mode == HTP_MM_FUSED_SCALE_PER_CHANNEL_EXPERT;
}

static inline size_t htp_mm_fused_scale_vtcm_bytes(uint32_t ne01, uint32_t ne02, uint32_t smode, bool for_hmx) {
    size_t raw = 0, aligned = 0;
    switch (smode) {
        case HTP_MM_FUSED_SCALE_PER_TENSOR:
            return 128;
        case HTP_MM_FUSED_SCALE_PER_CHANNEL:
            if (hex_mul_overflow((size_t) ne01, sizeof(float), &raw) ||
                hex_align_up_overflow(raw, 128, &aligned)) {
                return SIZE_MAX;
            }
            return aligned;
        case HTP_MM_FUSED_SCALE_PER_EXPERT:
            if (for_hmx) {
                return 128;
            }
            if (hex_mul_overflow((size_t) ne02, sizeof(float), &raw) ||
                hex_align_up_overflow(raw, 128, &aligned)) {
                return SIZE_MAX;
            }
            return aligned;
        case HTP_MM_FUSED_SCALE_PER_CHANNEL_EXPERT:
            if (for_hmx) {
                if (hex_mul_overflow((size_t) ne01, sizeof(float), &raw) ||
                    hex_align_up_overflow(raw, 128, &aligned)) {
                    return SIZE_MAX;
                }
                return aligned;
            }
            if (hex_mul3_overflow((size_t) ne01, (size_t) ne02, sizeof(float), &raw) ||
                hex_align_up_overflow(raw, 128, &aligned)) {
                return SIZE_MAX;
            }
            return aligned;
        default:
            return 0;
    }
}

static inline size_t htp_mm_fused_norm_vtcm_bytes(uint32_t k) {
    size_t raw = 0, aligned = 0;
    if (hex_mul_overflow((size_t) k, sizeof(float), &raw) ||
        hex_align_up_overflow(raw, 128, &aligned)) {
        return SIZE_MAX;
    }
    return aligned;
}

enum htp_mm_flags {
    HTP_MM_FLAG_PIPELINE = (1u << 0), // Pipelined execution
    HTP_MM_FLAG_FWHT     = (1u << 1), // Online block-32 FWHT rotation along K
    HTP_MM_FLAG_GROUPED  = (1u << 2), // Grouped batched HMX-F16 layout
    HTP_MM_FLAG_SWAP     = (1u << 3), // Swap small-K operands (short = src1)
    HTP_MM_FLAG_PAD_K    = (1u << 4), // Zero-pad flat weight K to 32 in VTCM
};

// Op-specific struct for precomputed matmul params
struct htp_mm_kernel_params {
    // Kernel selection and mode variants
    uint8_t  kernel_type;        // enum htp_mm_kernel_type
    uint8_t  flags;              // bitmask of enum htp_mm_flags
    uint8_t  glu_op;             // HTP_OP_GLU_* for fused MUL_MAT_NX_GLU (0 if none)
    uint8_t  norm_w_idx;         // Input index of norm weight in octx->src[] (0 if none)

    // Execution resources and fusion counts
    uint8_t  n_hmx;              // 1 = use HMX, 0 = use HVX
    uint8_t  n_hvx;              // Number of HVX threads
    uint8_t  n_act_hvx;          // Number of HVX threads for activation preparation
    uint8_t  n_prefetch;         // Prefetch lookahead buffers/rows in VTCM
    uint8_t  n_weights;          // Number of weights for fused NX
    uint8_t  scale_mask;         // Bitmask of weights 0..n_weights-1 with fused scale
    uint16_t scale_mode;         // Packed 2-bit mode per weight (enum htp_mm_fused_scale_mode)

    // Tiling and VTCM layout
    uint32_t m_chunk;            // Row chunk size (M chunk)
    uint32_t n_chunk;            // Col chunk size (N chunk)
    uint32_t tile_size;          // Weight tile size
    uint32_t aligned_tile_size;  // Aligned weight tile size (padded to 128)
    uint32_t act_row_size;       // Row size for activation scratchpad
    uint32_t vtcm_size;          // Total required scratchpad size in VTCM
    uint32_t vtcm_bias_size;     // Bias scratchpad size in VTCM (fused only)
    uint32_t vtcm_scale_size;    // Weight scale scratchpad size in VTCM (fused only)
    uint32_t hmx_n_groups;       // Number of K superblocks for W8A8 HMX kernels (1 for FP16)

    // Precomputed division values
    struct fastdiv_values div_ne12_ne1;
    struct fastdiv_values div_ne1;
    struct fastdiv_values div_r2;
    struct fastdiv_values div_r3;
    struct fastdiv_values div_ne12;
    struct fastdiv_values div_n_act_hvx;
    struct fastdiv_values div_ne00_padded;
    struct fastdiv_values div_hmx_n_groups;
    struct fastdiv_values div_n_k_tiles;

    // Fused RMS_NORM_MUL[_GLU] -> activation prep
    float    norm_eps;           // RMSNorm epsilon
    uint8_t  vtcm_wtype;         // Worst-case weight type used for VTCM sizing (enum htp_data_type)
    uint8_t  norm_glu_op;        // HTP_OP_GLU_* for fused RMS_NORM_MUL_GLU (0 if none; gate at norm_w_idx + 1)
};

#if defined(__cplusplus)
static_assert(sizeof(struct htp_mm_kernel_params) <= 128, "htp_matmul_kernel_params is too large for kernel_params blob");
static_assert(HTP_OP_MAX_OUTPUTS <= 8, "HTP_OP_MAX_OUTPUTS exceeds scale_mask (8 bits) and scale_mode (8 x 2 bits)");
#else
_Static_assert(sizeof(struct htp_mm_kernel_params) <= 128, "htp_matmul_kernel_params is too large for kernel_params blob");
_Static_assert(HTP_OP_MAX_OUTPUTS <= 8, "HTP_OP_MAX_OUTPUTS exceeds scale_mask (8 bits) and scale_mode (8 x 2 bits)");
#endif

struct mmid_row_mapping {
    uint32_t i1;
    uint32_t i2;
};

// Search for optimal (mc, nc) chunk sizes within VTCM budget.
static inline int htp_mm_hmx_compute_chunks(size_t   vtcm_total,
                              size_t   overhead,
                              size_t   per_n_cost,
                              size_t   per_m_cost,
                              size_t   per_mn_cost,
                              size_t   m,
                              size_t   n,
                              size_t   m_align,
                              size_t   m_block_cost,
                              size_t   n_block_cost,
                              size_t * m_chunk_out,
                              size_t * n_chunk_out,
                              size_t * total_out) {
    if (!m_chunk_out || !n_chunk_out || !total_out) return -1;
    if (m == 0 || n == 0 || m_align == 0) return -1;
    if (vtcm_total <= overhead) return -1;
    if (per_n_cost == 0 || per_m_cost == 0 || per_mn_cost == 0) return -1;

    const size_t usable = vtcm_total - overhead;

    size_t best_cost = SIZE_MAX;
    size_t best_tail_waste = SIZE_MAX;
    size_t best_mn   = 0;
    size_t best_m = 0, best_n = 0;

    const size_t max_nc_n  = (usable - 1u) / per_n_cost;
    const size_t max_nc_mn = (SIZE_MAX - per_m_cost) / per_mn_cost;
    const size_t nc_cap    = hex_smin(hex_smin(n, max_nc_n), max_nc_mn);
    const size_t n_max     = hex_align_down(nc_cap, HTP_MM_HMX_TILE_N_COLS);

    if (n_max >= HTP_MM_HMX_TILE_N_COLS) {
        size_t n_fixed  = n_max * per_n_cost;
        size_t mc_denom = per_m_cost + n_max * per_mn_cost;
        const size_t step_n  = HTP_MM_HMX_TILE_N_COLS * per_n_cost;
        const size_t step_mn = HTP_MM_HMX_TILE_N_COLS * per_mn_cost;

        for (size_t nc = n_max; ; nc -= HTP_MM_HMX_TILE_N_COLS) {
            const size_t remain = usable - n_fixed;
            size_t mc = hex_align_down(remain / mc_denom, m_align);
            if (mc > m) {
                mc = m;
            }
            if (mc != 0) {
                const size_t mblocks = (m + mc - 1u) / mc;
                const size_t nblocks = (n + nc - 1u) / nc;
                size_t cm = 0, cn = 0, cost = 0, mn = 0;
                if (!hex_mul_overflow(mblocks, m_block_cost, &cm) &&
                    !hex_mul_overflow(nblocks, n_block_cost, &cn) &&
                    !hex_add_overflow(cm, cn, &cost) &&
                    !hex_mul_overflow(mc, nc, &mn) &&
                    cost <= best_cost) {
                    const size_t rem        = n - (nblocks - 1u) * nc;
                    const size_t tail_waste = nc - rem;
                    if (cost < best_cost ||
                        tail_waste < best_tail_waste ||
                        (tail_waste == best_tail_waste && mn > best_mn)) {
                        best_cost       = cost;
                        best_tail_waste = tail_waste;
                        best_mn         = mn;
                        best_m          = mc;
                        best_n          = nc;
                    }
                }
            }
            if (nc == HTP_MM_HMX_TILE_N_COLS) {
                break;
            }
            n_fixed  -= step_n;
            mc_denom -= step_mn;
        }
    }

    if (best_m == 0 || best_n == 0) return -1;

    // Compute exact total (with overflow checks)
    size_t t0 = 0, t1 = 0, t2 = 0, mn = 0, total = 0;
    if (hex_mul_overflow(best_n, per_n_cost, &t0)) return -1;
    if (hex_mul_overflow(best_m, per_m_cost, &t1)) return -1;
    if (hex_mul_overflow(best_m, best_n, &mn))     return -1;
    if (hex_mul_overflow(mn, per_mn_cost, &t2))    return -1;
    if (hex_add_overflow(t0, t1, &total))          return -1;
    if (hex_add_overflow(total, t2, &total))       return -1;
    if (hex_add_overflow(total, overhead, &total)) return -1;

    *m_chunk_out = best_m;
    *n_chunk_out = best_n;
    *total_out   = total;
    return 0;
}

// weight types whose tiles carry a per-block offset (x = d * q + m): the activations need block sums (q8_1)
// (Q2_K: per-16 k sums, q8_1_s16)
static inline bool htp_mm_weight_has_offset(int weight_type) {
    return weight_type == HTP_TYPE_Q4_1 || weight_type == HTP_TYPE_Q4_K || weight_type == HTP_TYPE_Q5_K ||
           weight_type == HTP_TYPE_Q2_K || weight_type == HTP_TYPE_Q2_0 || weight_type == HTP_TYPE_Q5_1 ||
           weight_type == HTP_TYPE_PTQ1_0;
}

enum htp_mm_hvx_act_format {
    HTP_MM_HVX_ACT_F16      = 0,
    HTP_MM_HVX_ACT_Q8_1_S16 = 1,
    HTP_MM_HVX_ACT_Q8_1     = 2,
    HTP_MM_HVX_ACT_Q8_0     = 3,
};

static inline int htp_mm_tiled_weight_type(int wtype) {
    return (wtype == HTP_TYPE_F32 || wtype == HTP_TYPE_BF16) ? HTP_TYPE_F16 : wtype;
}

static inline enum htp_mm_hvx_act_format htp_mm_get_hvx_act_format(int weight_type) {
    weight_type = htp_mm_tiled_weight_type(weight_type);
    if (weight_type == HTP_TYPE_F16 || weight_type == HTP_TYPE_F8_E4M3) return HTP_MM_HVX_ACT_F16;
    if (weight_type == HTP_TYPE_Q2_K)                                  return HTP_MM_HVX_ACT_Q8_1_S16;
    if (htp_mm_weight_has_offset(weight_type))                         return HTP_MM_HVX_ACT_Q8_1;
    return HTP_MM_HVX_ACT_Q8_0;
}

static inline bool htp_mm_hvx_is_packed_tile_type(int wtype) {
    return wtype == HTP_TYPE_Q4_0    ||
           wtype == HTP_TYPE_IQ4_NL  ||
           wtype == HTP_TYPE_IQ4_XS  ||
           wtype == HTP_TYPE_IQ3_XXS ||
           wtype == HTP_TYPE_IQ3_S   ||
           wtype == HTP_TYPE_Q8_0    ||
           wtype == HTP_TYPE_Q2_0    ||
           wtype == HTP_TYPE_Q1_0    ||
           wtype == HTP_TYPE_PTQ1_0  ||
           wtype == HTP_TYPE_Q2_K;
}

static inline bool htp_mm_hvx_use_packed_tiles(int wtype, uint32_t k) {
    if (!htp_mm_hvx_is_packed_tile_type(wtype)) {
        return false;
    }
    if (wtype == HTP_TYPE_PTQ1_0) {
        return (k & 127u) == 0u;
    }
    if (wtype == HTP_TYPE_Q2_K) {
        return (k & 255u) == 0u;
    }
    const uint32_t tk = htp_tensor_get_tile_k(wtype);
    return (k & (2u * tk - 1u)) == 0u;
}

static inline uint32_t htp_mm_hvx_aligned_tile_size(int wtype, uint32_t k) {
    return htp_mm_hvx_use_packed_tiles(wtype, k)
        ? htp_tensor_get_tile_size(wtype)
        : htp_tensor_get_tile_padded_size(wtype);
}

static inline size_t htp_mm_tiled_raw_bytes_per_col_tile(int wtype, uint32_t k) {
    wtype = htp_mm_tiled_weight_type(wtype);
    const uint32_t tk = htp_tensor_get_tile_k(wtype);
    return tk ? ((size_t) ((k + tk - 1u) / tk) * htp_tensor_get_tile_padded_size(wtype)) : 0;
}

static inline size_t htp_mm_hvx_tiled_raw_bytes_per_col_tile(int wtype, uint32_t k) {
    wtype = htp_mm_tiled_weight_type(wtype);
    const uint32_t tk = htp_tensor_get_tile_k(wtype);
    return tk ? ((size_t) ((k + tk - 1u) / tk) * htp_mm_hvx_aligned_tile_size(wtype, k)) : 0;
}

// --- Activation/Row Size Helpers ---
static inline size_t htp_mm_q8_0_tiled_row_size(uint32_t ne) {
    const uint32_t ne_padded = hex_round_up(ne, HTP_MM_ACT_BLOCK_K);
    const uint32_t nb_32 = ne_padded / 32;
    return nb_32 * HTP_MM_ACT_TILE_SIZE_Q8_0;
}

static inline size_t htp_mm_q8_1_tiled_row_size(uint32_t ne) {
    const uint32_t ne_padded = hex_round_up(ne, HTP_MM_ACT_BLOCK_K);
    const uint32_t nb_32 = ne_padded / 32;
    return nb_32 * HTP_MM_ACT_TILE_SIZE_Q8_1;
}

static inline size_t htp_mm_f16_tiled_row_size(uint32_t ne) {
    const uint32_t ne_padded = hex_round_up(ne, HTP_MM_ACT_BLOCK_K);
    const uint32_t nb_32 = ne_padded / 32;
    return nb_32 * HTP_MM_ACT_TILE_SIZE_F16;
}

static inline size_t htp_mm_tiled_act_row_size(int weight_type, uint32_t ne) {
    switch (htp_mm_get_hvx_act_format(weight_type)) {
        case HTP_MM_HVX_ACT_F16:      return htp_mm_f16_tiled_row_size(ne);
        case HTP_MM_HVX_ACT_Q8_1_S16:
        case HTP_MM_HVX_ACT_Q8_1:     return htp_mm_q8_1_tiled_row_size(ne);
        case HTP_MM_HVX_ACT_Q8_0:     return htp_mm_q8_0_tiled_row_size(ne);
    }
    return htp_mm_q8_0_tiled_row_size(ne);
}

static inline size_t htp_mm_act_raw_row_size(uint32_t ne, size_t act_elem_size) {
    return hex_round_up(ne, HTP_MM_ACT_BLOCK_K) * act_elem_size;
}

static inline size_t htp_mm_round_up(size_t n, size_t m) {
    return ((n + m - 1) / m) * m;
}

// Overlap the weight DMA with the HMX compute of the previous chunk. Without the pipeline the
// weights of a short batch are fetched and computed in turn, which is the larger part of the
// time of a short prompt: pipeline every batch big enough for HMX.
static inline bool htp_mm_hmx_pipeline(uint32_t m) {
    return m > HTP_MM_HMX_MIN_NROWS;
}

static inline void htp_mm_hmx_get_2d_chunk_costs_ex(
    int kernel_type, int wtype, uint32_t k, bool pipeline, uint32_t aligned_tile_size,
    size_t * size_per_n_out, size_t * size_per_m_out, size_t * size_per_mn_out
) {
    if (!size_per_n_out || !size_per_m_out || !size_per_mn_out) {
        return;
    }
    const bool is_quant = (wtype != HTP_TYPE_F16 && wtype != HTP_TYPE_F32 && wtype != HTP_TYPE_BF16);
    const uint32_t tile_k = htp_tensor_get_tile_k(wtype);
    if (k == 0 || (is_quant && tile_k == 0)) {
        *size_per_n_out  = 0;
        *size_per_m_out  = 0;
        *size_per_mn_out = 0;
        return;
    }
    const size_t row_stride = htp_tensor_get_row_size(wtype, k);
    const uint32_t n_weight_tiles = k / tile_k;
    const size_t qweight_row_stride = is_quant ? ((size_t) n_weight_tiles * (size_t) aligned_tile_size) / 32u : 0;

    if (htp_mm_kernel_is_hmx_w8a8(kernel_type)) {
        const size_t n_groups = (k + HTP_MM_HMX_W8A8_KGROUP - 1u) / HTP_MM_HMX_W8A8_KGROUP;
        const size_t w_unpacked_per_n = (size_t) k * sizeof(uint8_t) + n_groups * 20;

        *size_per_n_out  = (pipeline ? 2 : 1) * ((is_quant ? qweight_row_stride : row_stride) + w_unpacked_per_n);
        *size_per_m_out  = (size_t) k * sizeof(uint8_t) + n_groups * sizeof(float);
        *size_per_mn_out = (pipeline ? 2 : 1) * n_groups * sizeof(uint16_t);
        return;
    }

    const size_t vec_dot_size = k * sizeof(uint16_t);
    *size_per_n_out = (pipeline ? 2 : 1) * (is_quant ? qweight_row_stride : row_stride) +
                      (pipeline ? 2 * vec_dot_size : vec_dot_size);
    *size_per_m_out = vec_dot_size;
    *size_per_mn_out = (pipeline ? 2 : 1) * sizeof(uint16_t);
}

static inline void htp_mm_hmx_get_2d_chunk_costs(
    int wtype, uint32_t k, bool pipeline, uint32_t aligned_tile_size,
    size_t * size_per_n_out, size_t * size_per_m_out, size_t * size_per_mn_out
) {
    htp_mm_hmx_get_2d_chunk_costs_ex(HTP_MM_KERNEL_HMX_F16_2D, wtype, k, pipeline, aligned_tile_size,
                                     size_per_n_out, size_per_m_out, size_per_mn_out);
}

static inline void htp_mm_hmx_get_batched_chunk_costs(
    uint32_t k, uint32_t group_size,
    size_t * size_per_n_out, size_t * size_per_m_out, size_t * size_per_mn_out
) {
    const size_t vec_dot_size = k * sizeof(uint16_t);
    *size_per_n_out = 3 * vec_dot_size;
    *size_per_m_out = group_size * vec_dot_size;
    *size_per_mn_out = sizeof(uint16_t);
}

static inline size_t htp_mm_hmx_lut_bytes(int wtype) {
    return (wtype == HTP_TYPE_IQ2_XXS) ? hex_align_up(HTP_IQ2XXS_LUT_BYTES, HTP_MM_HMX_TILE_SIZE) : 0;
}

static inline size_t htp_mm_hmx_get_2d_overhead(int wtype, bool pipeline, bool is_matmul_id) {
    size_t num_regions = pipeline ? 8 : (is_matmul_id ? 4 : 6);
    return num_regions * HTP_MM_HMX_TILE_SIZE + 256 + htp_mm_hmx_lut_bytes(wtype);
}

static inline size_t htp_mm_hmx_get_batched_overhead(void) {
    return 5 * HTP_MM_HMX_TILE_SIZE + 256;
}

struct htp_mm_hmx_vtcm_layout {
    // Byte offsets from vtcm_base for each region
    size_t off_weight[2];     // [1] is only used when pipelined
    size_t off_act;
    size_t off_act_scales;    // INT HMX activation group scales d_a
    size_t off_act_f32;       // fp32 activation conversion scratch
    size_t off_dst[2];        // [1] is only used when pipelined
    size_t off_dst_up[2];     // double-buffered up HMX output for fused GLU ([1] when pipelined)
    size_t off_wt_scales_gate[2]; // per-chunk gate weight scales for fused GLU
    size_t off_wt_scales_up[2];   // per-chunk up weight scales for fused GLU ([1] when pipelined)
    size_t off_res_in[2];     // double-buffered 2D residual/bias input slice (pipelined 2D MUL_MAT_ADD)
    size_t off_res_out[2];    // double-buffered output DMA writeback slice (pipelined HMX 2D)
    size_t off_scratch[2];    // dequantization scratch pads
    size_t off_scales;        // HMX scales (256 bytes)
    size_t off_bias;          // bias in VTCM
    size_t off_scale;         // weight scale in VTCM
    size_t off_norm;          // fused RMSNorm weight in VTCM (F32)
    size_t off_lut;           // IQ2_XXS grid + sign tables (2D only)

    // Cached sizes of regions for HMX kernel use
    size_t weight_area_bytes;
    size_t act_area_bytes;
    size_t act_scales_bytes;
    size_t act_f32_bytes;
    size_t output_area_bytes;
    size_t wt_scales_bytes;
    size_t res_in_bytes;
    size_t res_out_bytes;
    size_t scratch_bytes[2];
    size_t weight_tiles_bytes;
    size_t weight_bias_offset;
    size_t weight_scales_offset;
    size_t act_head_stride;
    size_t bias_bytes;
    size_t scale_bytes;
    size_t norm_bytes;
    size_t lut_bytes;

    size_t total_bytes;
    bool   can_preissue_weight;
};

struct htp_mm_hvx_vtcm_layout {
    // Byte offsets from vtcm_base for each region
    size_t off_act;           // vtcm_act (activation)
    size_t off_src0;          // vtcm_src0 (weight/Wk)
    size_t off_bias;          // vtcm_bias (bias / fused add only)
    size_t off_scale;         // vtcm_scale (fused weight scale)
    size_t off_norm;          // vtcm_norm (fused RMSNorm weight in F32)
    size_t off_dst;           // vtcm_dst (output scratch)
    size_t off_act_raw;       // vtcm_act_raw (raw activation DMA staging)
    size_t off_gate_raw;      // vtcm_gate_raw (raw gate DMA staging for norm-glu)
    size_t off_lut;           // vtcm_lut (IQ2_XXS grid + sign tables)

    // Cached sizes
    size_t src0_bytes;
    size_t act_bytes;
    size_t bias_bytes;
    size_t scale_bytes;
    size_t norm_bytes;
    size_t dst_bytes;
    size_t act_raw_bytes;
    size_t gate_raw_bytes;
    size_t lut_bytes;

    size_t total_bytes;
};

static inline void htp_mm_hmx_vtcm_layout_build_core(
    struct htp_mm_hmx_vtcm_layout * L,
    int kernel_type,
    int wtype,
    uint32_t k,
    size_t mc,
    size_t nc,
    uint32_t group_size,
    bool pipeline,
    uint32_t act_hvx,
    uint32_t aligned_tile_size,
    size_t bias_size,
    size_t res_in_elem_size,
    size_t res_out_elem_size,
    bool is_glu,
    size_t scale_size,
    size_t norm_size
) {
    if (!L) {
        return;
    }
    size_t off = 0;
    L->lut_bytes             = 0;
    L->off_lut               = 0;
    L->off_scale             = 0;
    L->scale_bytes           = 0;
    L->off_norm              = 0;
    L->norm_bytes            = 0;
    L->off_act_scales        = 0;
    L->can_preissue_weight   = false;
    L->act_scales_bytes      = 0;
    L->off_dst_up[0]         = 0;
    L->off_dst_up[1]         = 0;
    L->off_wt_scales_gate[0] = 0;
    L->off_wt_scales_gate[1] = 0;
    L->off_wt_scales_up[0]   = 0;
    L->off_wt_scales_up[1]   = 0;
    L->wt_scales_bytes       = 0;
    L->off_res_in[0]         = 0;
    L->off_res_in[1]         = 0;
    L->off_res_out[0]        = 0;
    L->off_res_out[1]        = 0;
    L->res_in_bytes          = 0;
    L->res_out_bytes         = 0;
    L->weight_tiles_bytes    = 0;
    L->weight_bias_offset    = 0;
    L->weight_scales_offset  = 0;

    if (k == 0 || mc == 0 || nc == 0 || act_hvx == 0) {
        L->total_bytes = SIZE_MAX;
        return;
    }

    size_t tmp = 0, tmp2 = 0;
    if (kernel_type == HTP_MM_KERNEL_HMX_F16_BATCHED) {
        if (group_size == 0) {
            L->total_bytes = SIZE_MAX;
            return;
        }
        size_t vec_dot_size = 0, act_head_stride = 0, weight_area_size = 0;
        size_t activation_area_size = 0, output_area_size = 0, scratch_area_size = 0;
        size_t res_out_size = 0, min_f32_size = 0, bias_aligned = 0;
        if (hex_mul_overflow((size_t) k, sizeof(uint16_t), &vec_dot_size) ||
            hex_mul_overflow(mc, (size_t) k, &act_head_stride) ||
            hex_mul_overflow(nc, vec_dot_size, &tmp) || hex_align_up_overflow(tmp, HTP_MM_HMX_TILE_SIZE, &weight_area_size) ||
            hex_mul3_overflow((size_t) group_size, act_head_stride, sizeof(uint16_t), &tmp) ||
            hex_align_up_overflow(tmp, HTP_MM_HMX_TILE_SIZE, &activation_area_size) ||
            hex_mul3_overflow((size_t) group_size, mc, nc, &tmp) ||
            hex_mul_overflow(tmp, sizeof(uint16_t), &tmp2) ||
            hex_align_up_overflow(tmp2, HTP_MM_HMX_TILE_SIZE, &output_area_size)) {
            L->total_bytes = SIZE_MAX;
            return;
        }
        scratch_area_size = weight_area_size;
        if (res_out_elem_size > 0) {
            if (hex_mul_overflow(nc, res_out_elem_size, &tmp) || hex_align_up_overflow(tmp, 128, &tmp) ||
                hex_mul_overflow(mc, tmp, &tmp2) || hex_align_up_overflow(tmp2, HTP_MM_HMX_TILE_SIZE, &res_out_size)) {
                L->total_bytes = SIZE_MAX;
                return;
            }
        }
        if (hex_mul3_overflow((size_t) act_hvx, HTP_MM_DMA_ACT_MULTIPLIER, (size_t) k, &tmp) ||
            hex_mul_overflow(tmp, sizeof(float), &tmp2) || hex_align_up_overflow(tmp2, 128, &min_f32_size) ||
            (bias_size > 0 && hex_align_up_overflow(bias_size, HTP_MM_HMX_TILE_SIZE, &bias_aligned))) {
            L->total_bytes = SIZE_MAX;
            return;
        }

        // Group A: Permanent activation tiles and scales
        size_t off_group_a = 0;
        VTCM_LAYOUT_ALLOC_CHK(off_group_a, off_act, activation_area_size, total_bytes);
        VTCM_LAYOUT_ALLOC_CHK(off_group_a, off_scales, HTP_MM_HMX_TILE_SIZE, total_bytes);
        VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_a, off_bias, bias_aligned, bias_size > 0, total_bytes);

        // Group B: Compute-only buffers (starts at off_group_a)
        size_t off_group_b = off_group_a;
        VTCM_LAYOUT_ALLOC_CHK(off_group_b, off_weight[0], weight_area_size, total_bytes);
        VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_b, off_weight[1], weight_area_size, false, total_bytes);
        VTCM_LAYOUT_ALLOC_CHK(off_group_b, off_dst[0], output_area_size, total_bytes);
        VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_b, off_dst[1], output_area_size, false, total_bytes);
        VTCM_LAYOUT_ALLOC_CHK(off_group_b, off_scratch[0], scratch_area_size, total_bytes);
        VTCM_LAYOUT_ALLOC_CHK(off_group_b, off_scratch[1], scratch_area_size, total_bytes);
        VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_b, off_res_out[0], res_out_size, res_out_size > 0, total_bytes);

        const size_t group_b_size = off_group_b - off_group_a;

        // Group C: Activation prep temporary buffer (overlaps Group B, starting at off_group_a)
        size_t max_f32_size = SIZE_MAX;
        if (!hex_mul3_overflow((size_t) act_hvx, 64u, (size_t) k, &tmp) &&
            !hex_mul_overflow(tmp, sizeof(float), &tmp2)) {
            max_f32_size = tmp2;
        }
        size_t act_f32_size = 0;
        if (hex_align_up_overflow(hex_smin(max_f32_size, hex_smax(min_f32_size, group_b_size)), 128, &act_f32_size)) {
            L->total_bytes = SIZE_MAX;
            return;
        }
        size_t off_group_c = off_group_a;
        VTCM_LAYOUT_ALLOC_CHK(off_group_c, off_act_f32, act_f32_size, total_bytes);

        const size_t group_c_size = off_group_c - off_group_a;

        L->weight_area_bytes = weight_area_size;
        L->act_area_bytes    = activation_area_size;
        L->act_f32_bytes     = act_f32_size;
        L->output_area_bytes = output_area_size;
        L->res_out_bytes     = res_out_size;
        L->scratch_bytes[0]  = scratch_area_size;
        L->scratch_bytes[1]  = scratch_area_size;
        L->act_head_stride   = act_head_stride;
        L->bias_bytes        = bias_size;

        if (hex_add_overflow(off_group_a, hex_smax(group_b_size, group_c_size), &off)) {
            L->total_bytes = SIZE_MAX;
            return;
        }
    } else {
        // HTP_MM_KERNEL_HMX_F16_2D / W8A8
        const bool is_w8a8 = htp_mm_kernel_is_hmx_w8a8(kernel_type);
        const bool is_quant = (wtype != HTP_TYPE_F16 && wtype != HTP_TYPE_F32 && wtype != HTP_TYPE_BF16);
        const uint32_t tile_k = htp_tensor_get_tile_k(wtype);
        if (is_quant && tile_k == 0) {
            L->total_bytes = SIZE_MAX;
            return;
        }
        const size_t row_stride = htp_tensor_get_row_size(wtype, k);
        const uint32_t n_weight_tiles = is_quant ? (k / tile_k) : 0u;

        const uint32_t dma_act_mult = is_w8a8 ? 8u : HTP_MM_DMA_ACT_MULTIPLIER;
        size_t min_f32_size = 0, weight_area_size = 0;
        if (hex_mul3_overflow((size_t) act_hvx, (size_t) dma_act_mult, (size_t) k, &tmp) ||
            hex_mul_overflow(tmp, sizeof(float), &tmp2) ||
            hex_align_up_overflow(tmp2, 128, &min_f32_size)) {
            L->total_bytes = SIZE_MAX;
            return;
        }
        if (is_quant) {
            if (hex_mul3_overflow(nc / 32u, (size_t) n_weight_tiles, (size_t) aligned_tile_size, &tmp) ||
                hex_align_up_overflow(tmp, HTP_MM_HMX_TILE_SIZE, &weight_area_size)) {
                L->total_bytes = SIZE_MAX;
                return;
            }
        } else {
            if (hex_mul_overflow(nc, row_stride, &tmp) ||
                hex_align_up_overflow(tmp, HTP_MM_HMX_TILE_SIZE, &weight_area_size)) {
                L->total_bytes = SIZE_MAX;
                return;
            }
        }

        size_t act_area_size    = 0;
        size_t act_scales_size  = 0;
        size_t output_area_size = 0;
        size_t scratch0_size    = 0;

        if (is_w8a8) {
            const size_t n_groups = ((size_t) k + HTP_MM_HMX_W8A8_KGROUP - 1u) / HTP_MM_HMX_W8A8_KGROUP;
            size_t mc_pad = 0, nc_pad = 0;
            size_t w_tiles_bytes = 0, w_bias_bytes = 0, w_scales_bytes = 0, s0_raw = 0;
            size_t w_scales_off = 0, wt_scales_bytes = 0;
            if (hex_align_up_overflow(mc, 64, &mc_pad) || hex_align_up_overflow(nc, 32, &nc_pad) ||
                hex_mul_overflow(mc_pad, (size_t) k, &tmp) || hex_align_up_overflow(tmp, HTP_MM_HMX_TILE_SIZE, &act_area_size) ||
                hex_mul3_overflow(n_groups, mc_pad, sizeof(float), &tmp) || hex_align_up_overflow(tmp, HTP_MM_HMX_TILE_SIZE, &act_scales_size) ||
                hex_mul3_overflow(n_groups, mc_pad, nc_pad, &tmp) ||
                hex_mul_overflow(tmp, sizeof(uint16_t), &tmp2) ||
                hex_align_up_overflow(tmp2, HTP_MM_HMX_TILE_SIZE, &output_area_size) ||
                hex_mul_overflow(nc_pad, (size_t) k, &tmp) || hex_align_up_overflow(tmp, 256, &w_tiles_bytes) ||
                hex_mul3_overflow(nc_pad / 32u, n_groups, 512u, &tmp) || hex_align_up_overflow(tmp, 256, &w_bias_bytes) ||
                hex_mul3_overflow(nc_pad, n_groups, sizeof(float), &tmp) || hex_align_up_overflow(tmp, 256, &w_scales_bytes) ||
                hex_add_overflow(w_tiles_bytes, w_bias_bytes, &w_scales_off)) {
                L->total_bytes = SIZE_MAX;
                return;
            }
            if (is_glu) {
                if (hex_align_up_overflow(w_scales_bytes, HTP_MM_HMX_TILE_SIZE, &wt_scales_bytes)) {
                    L->total_bytes = SIZE_MAX;
                    return;
                }
                s0_raw = w_scales_off;
            } else {
                if (hex_add_overflow(w_scales_off, w_scales_bytes, &s0_raw)) {
                    L->total_bytes = SIZE_MAX;
                    return;
                }
            }
            if (hex_align_up_overflow(s0_raw, HTP_MM_HMX_TILE_SIZE, &scratch0_size)) {
                L->total_bytes = SIZE_MAX;
                return;
            }

            L->weight_tiles_bytes   = w_tiles_bytes;
            L->weight_bias_offset   = w_tiles_bytes;
            L->weight_scales_offset = w_scales_off;
            L->wt_scales_bytes      = wt_scales_bytes;
        } else {
            size_t vec_dot_size = 0;
            if (hex_mul_overflow((size_t) k, sizeof(uint16_t), &vec_dot_size) ||
                hex_mul_overflow(mc, vec_dot_size, &tmp) || hex_align_up_overflow(tmp, HTP_MM_HMX_TILE_SIZE, &act_area_size) ||
                hex_mul3_overflow(mc, nc, sizeof(__fp16), &tmp) || hex_align_up_overflow(tmp, HTP_MM_HMX_TILE_SIZE, &output_area_size) ||
                hex_mul_overflow(nc, vec_dot_size, &tmp) || hex_align_up_overflow(tmp, HTP_MM_HMX_TILE_SIZE, &scratch0_size)) {
                L->total_bytes = SIZE_MAX;
                return;
            }
        }

        const size_t scratch1_size = pipeline ? scratch0_size : 0;
        size_t res_in_size = 0, res_out_size = 0;
        if (pipeline && res_in_elem_size > 0) {
            if (hex_mul_overflow(nc, res_in_elem_size, &tmp) || hex_align_up_overflow(tmp, 128, &tmp) ||
                hex_mul_overflow(mc, tmp, &tmp2) || hex_align_up_overflow(tmp2, HTP_MM_HMX_TILE_SIZE, &res_in_size)) {
                L->total_bytes = SIZE_MAX;
                return;
            }
        }
        if (res_out_elem_size > 0) {
            if (hex_mul_overflow(nc, res_out_elem_size, &tmp) || hex_align_up_overflow(tmp, 128, &tmp) ||
                hex_mul_overflow(mc, tmp, &tmp2) || hex_align_up_overflow(tmp2, HTP_MM_HMX_TILE_SIZE, &res_out_size)) {
                L->total_bytes = SIZE_MAX;
                return;
            }
        }
        size_t bias_aligned = 0, scale_aligned = 0, norm_aligned = 0;
        if ((bias_size > 0 && hex_align_up_overflow(bias_size, HTP_MM_HMX_TILE_SIZE, &bias_aligned)) ||
            (scale_size > 0 && hex_align_up_overflow(scale_size, HTP_MM_HMX_TILE_SIZE, &scale_aligned)) ||
            (norm_size > 0 && hex_align_up_overflow(norm_size, HTP_MM_HMX_TILE_SIZE, &norm_aligned))) {
            L->total_bytes = SIZE_MAX;
            return;
        }

        // Group A: Scales and activation tiles (must not overlap with Group B or C)
        size_t off_group_a = 0;
        VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_a, off_scales, HTP_MM_HMX_TILE_SIZE, !is_w8a8, total_bytes);
        VTCM_LAYOUT_ALLOC_CHK(off_group_a, off_act, act_area_size, total_bytes);
        VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_a, off_act_scales, act_scales_size, act_scales_size > 0, total_bytes);
        VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_a, off_bias, bias_aligned, bias_size > 0, total_bytes);
        VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_a, off_scale, scale_aligned, scale_size > 0, total_bytes);
        VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_a, off_norm, norm_aligned, norm_size > 0, total_bytes);

        // Group B: Compute-only buffers (starts at off_group_a)
        size_t off_group_b = off_group_a;
        VTCM_LAYOUT_ALLOC_CHK(off_group_b, off_weight[0], weight_area_size, total_bytes);
        VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_b, off_weight[1], weight_area_size, pipeline, total_bytes);
        const size_t off_after_weights = off_group_b;
        VTCM_LAYOUT_ALLOC_CHK(off_group_b, off_dst[0], output_area_size, total_bytes);
        VTCM_LAYOUT_ALLOC_CHK(off_group_b, off_scratch[0], scratch0_size, total_bytes);
        VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_b, off_scratch[1], scratch0_size, pipeline, total_bytes);
        VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_b, off_dst[1], output_area_size, pipeline, total_bytes);
        VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_b, off_dst_up[0], output_area_size, is_glu, total_bytes);
        VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_b, off_dst_up[1], output_area_size, is_glu && pipeline, total_bytes);
        VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_b, off_wt_scales_gate[0], L->wt_scales_bytes, is_glu, total_bytes);
        VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_b, off_wt_scales_gate[1], L->wt_scales_bytes, is_glu && pipeline, total_bytes);
        VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_b, off_wt_scales_up[0], L->wt_scales_bytes, is_glu, total_bytes);
        VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_b, off_wt_scales_up[1], L->wt_scales_bytes, is_glu && pipeline, total_bytes);
        VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_b, off_res_in[0], res_in_size, res_in_size > 0, total_bytes);
        VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_b, off_res_in[1], res_in_size, res_in_size > 0, total_bytes);
        VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_b, off_res_out[0], res_out_size, res_out_size > 0, total_bytes);
        VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_b, off_res_out[1], res_out_size, pipeline && res_out_size > 0, total_bytes);

        const size_t group_b_size = off_group_b - off_group_a;

        // Group C: Activation prep temporary buffer (overlaps Group B).
        // Place after weight staging when space permits so chunk-0 weight DMA overlaps activation quant.
        size_t max_f32_size = SIZE_MAX;
        if (!hex_mul3_overflow((size_t) act_hvx, 64u, (size_t) k, &tmp) &&
            !hex_mul_overflow(tmp, sizeof(float), &tmp2)) {
            max_f32_size = tmp2;
        }
        const size_t avail_after_w = off_group_b - off_after_weights;
        size_t act_f32_size = 0;
        size_t group_c_size = 0;
        if (is_w8a8 && avail_after_w >= min_f32_size) {
            act_f32_size           = hex_align_down(hex_smin(max_f32_size, avail_after_w), 128);
            L->off_act_f32         = off_after_weights;
            group_c_size           = group_b_size;
            L->can_preissue_weight = true;
        } else {
            if (hex_align_up_overflow(hex_smin(max_f32_size, hex_smax(min_f32_size, group_b_size)), 128, &act_f32_size)) {
                L->total_bytes = SIZE_MAX;
                return;
            }
            size_t off_group_c     = off_group_a;
            VTCM_LAYOUT_ALLOC_CHK(off_group_c, off_act_f32, act_f32_size, total_bytes);
            group_c_size           = off_group_c - off_group_a;
        }

        L->weight_area_bytes = weight_area_size;
        L->act_area_bytes    = act_area_size;
        L->act_scales_bytes  = act_scales_size;
        L->act_f32_bytes     = act_f32_size;
        L->output_area_bytes = output_area_size;
        L->res_in_bytes      = res_in_size;
        L->res_out_bytes     = res_out_size;
        L->scratch_bytes[0]  = scratch0_size;
        L->scratch_bytes[1]  = scratch1_size;
        L->act_head_stride   = 0;
        L->bias_bytes        = bias_size;
        L->scale_bytes       = scale_size;
        L->norm_bytes        = norm_size;

        if (hex_add_overflow(off_group_a, hex_smax(group_b_size, group_c_size), &off)) {
            L->total_bytes = SIZE_MAX;
            return;
        }

        L->lut_bytes = htp_mm_hmx_lut_bytes(wtype);
        VTCM_LAYOUT_ALLOC_OPT_CHK(off, off_lut, L->lut_bytes, L->lut_bytes > 0, total_bytes);
    }

    L->total_bytes = off;
}

static inline void htp_mm_hmx_vtcm_layout_build_ex_scaled(
    struct htp_mm_hmx_vtcm_layout * L,
    int kernel_type,
    int wtype,
    uint32_t k,
    size_t mc,
    size_t nc,
    uint32_t group_size,
    bool pipeline,
    uint32_t act_hvx,
    uint32_t aligned_tile_size,
    size_t bias_size,
    size_t scale_size,
    size_t res_in_elem_size,
    size_t res_out_elem_size,
    size_t norm_size
) {
    htp_mm_hmx_vtcm_layout_build_core(L, kernel_type, wtype, k, mc, nc, group_size, pipeline, act_hvx, aligned_tile_size, bias_size, res_in_elem_size, res_out_elem_size, false, scale_size, norm_size);
}

static inline void htp_mm_hmx_vtcm_layout_build_ex(
    struct htp_mm_hmx_vtcm_layout * L,
    int kernel_type,
    int wtype,
    uint32_t k,
    size_t mc,
    size_t nc,
    uint32_t group_size,
    bool pipeline,
    uint32_t act_hvx,
    uint32_t aligned_tile_size,
    size_t bias_size,
    size_t res_in_elem_size,
    size_t res_out_elem_size
) {
    htp_mm_hmx_vtcm_layout_build_core(L, kernel_type, wtype, k, mc, nc, group_size, pipeline, act_hvx, aligned_tile_size, bias_size, res_in_elem_size, res_out_elem_size, false, 0, 0);
}

static inline void htp_mm_hmx_vtcm_layout_build_glu(
    struct htp_mm_hmx_vtcm_layout * L,
    int kernel_type,
    int wtype,
    uint32_t k,
    size_t mc,
    size_t nc,
    bool pipeline,
    uint32_t act_hvx,
    uint32_t aligned_tile_size,
    size_t res_out_elem_size,
    size_t scale_size,
    size_t norm_size
) {
    htp_mm_hmx_vtcm_layout_build_core(L, kernel_type, wtype, k, mc, nc, 1, pipeline, act_hvx, aligned_tile_size, 0, 0, res_out_elem_size, true, scale_size, norm_size);
}

static inline void htp_mm_hmx_vtcm_layout_build(
    struct htp_mm_hmx_vtcm_layout * L,
    int kernel_type,
    int wtype,
    uint32_t k,
    size_t mc,
    size_t nc,
    uint32_t group_size,
    bool pipeline,
    uint32_t act_hvx,
    uint32_t aligned_tile_size,
    size_t bias_size
) {
    htp_mm_hmx_vtcm_layout_build_ex(L, kernel_type, wtype, k, mc, nc, group_size, pipeline, act_hvx, aligned_tile_size, bias_size, 0, 0);
}

static inline void htp_mm_hvx_vtcm_layout_build_ex(
    struct htp_mm_hvx_vtcm_layout * L,
    int kernel_type,
    int wtype,
    uint32_t ne10,       // k
    uint32_t act_nrows,  // m_total
    uint32_t n_hvx,
    size_t dst_row_size,
    size_t src0_row_size,
    size_t act_elem_size,
    size_t bias_row_size,
    size_t scale_size,
    size_t norm_size,
    size_t gate_elem_size,
    uint32_t n_prefetch,
    bool is_matmul_id,
    bool is_fused_nx
) {
    if (!L) {
        return;
    }
    if (ne10 == 0 || act_nrows == 0 || n_hvx == 0) {
        L->total_bytes = SIZE_MAX;
        return;
    }
    const size_t raw_elem_size = (act_elem_size == sizeof(__fp16)) ? sizeof(__fp16) : sizeof(float);
    const size_t hvx_dst_stage_bytes = 32u * 128u; // 4KB per HVX for DMA output staging
    size_t src0_sz    = 0;
    size_t act_sz     = 0;
    size_t bias_sz    = 0;
    size_t scale_sz   = 0;
    size_t norm_sz    = 0;
    size_t gate_row_sz = 0;
    size_t gate_raw_sz = 0;
    size_t dst_sz     = 0;
    size_t act_raw_sz = 0;
    const size_t lut_sz = (wtype == HTP_TYPE_IQ2_XXS) ? HTP_IQ2XXS_LUT_BYTES : 0;
    size_t tmp = 0, tmp2 = 0;

    if ((bias_row_size > 0 && hex_align_up_overflow(bias_row_size, 128, &bias_sz)) ||
        (scale_size > 0 && hex_align_up_overflow(scale_size, 128, &scale_sz)) ||
        (norm_size > 0 && hex_align_up_overflow(norm_size, 128, &norm_sz))) {
        L->total_bytes = SIZE_MAX;
        return;
    }
    if (gate_elem_size > 0) {
        if (hex_mul_overflow((size_t) ne10, gate_elem_size, &tmp) || hex_align_up_overflow(tmp, 128, &gate_row_sz) ||
            hex_mul_overflow(gate_row_sz, (size_t) act_nrows, &tmp) || hex_align_up_overflow(tmp, 128, &gate_raw_sz)) {
            L->total_bytes = SIZE_MAX;
            return;
        }
    }

    if (is_fused_nx) {
        const uint32_t tk = htp_tensor_get_tile_k(wtype);
        if (tk == 0) { L->total_bytes = SIZE_MAX; return; }
        const uint32_t aligned_tile_size = htp_mm_hvx_aligned_tile_size(wtype, ne10);
        const size_t   n_k_tiles = ((size_t) ne10 + tk - 1u) / tk;
        size_t tile_row_size = 0, weight_sz_per_hvx = 0;
        if (hex_mul_overflow(n_k_tiles, (size_t) aligned_tile_size, &tile_row_size) ||
            hex_mul_overflow((size_t) n_prefetch, tile_row_size, &tmp) ||
            hex_align_up_overflow(tmp, 128, &weight_sz_per_hvx)) { L->total_bytes = SIZE_MAX; return; }

        const size_t tiled_act_row_size = htp_mm_tiled_act_row_size(wtype, ne10);
        size_t q_act_sz = 0;
        if (hex_mul_overflow(tiled_act_row_size, (size_t) act_nrows, &tmp) || hex_align_up_overflow(tmp, 128, &q_act_sz)) { L->total_bytes = SIZE_MAX; return; }
        const size_t raw_row_size = htp_mm_act_raw_row_size(ne10, raw_elem_size);

        size_t dst_per_hvx = hvx_dst_stage_bytes;
        if (act_nrows == 1) {
            const size_t per_hvx_raw = (dst_row_size / n_hvx) + ((dst_row_size % n_hvx) ? 1u : 0u);
            if (hex_align_up_overflow(per_hvx_raw, 128, &tmp)) { L->total_bytes = SIZE_MAX; return; }
            dst_per_hvx = hex_smax(tmp, hvx_dst_stage_bytes);
        }

        if (hex_mul_overflow(weight_sz_per_hvx, (size_t) n_hvx, &src0_sz) ||
            hex_mul_overflow(dst_per_hvx, (size_t) n_hvx, &dst_sz) ||
            hex_mul_overflow(raw_row_size, (size_t) act_nrows, &tmp) || hex_align_up_overflow(tmp, 128, &act_raw_sz)) {
            L->total_bytes = SIZE_MAX;
            return;
        }
        act_sz  = q_act_sz;
        bias_sz = 0;
    } else if (is_matmul_id) {
        const uint32_t tk = htp_tensor_get_tile_k(wtype);
        if (tk == 0) { L->total_bytes = SIZE_MAX; return; }
        const size_t   act_row_size_tiled = htp_mm_tiled_act_row_size(wtype, ne10);
        const uint32_t aligned_tile_size  = htp_mm_hvx_aligned_tile_size(wtype, ne10);
        const size_t   n_k_tiles          = ((size_t) ne10 + tk - 1u) / tk;
        size_t tile_row_size = 0, src0_sz_per_hvx = 0;
        if (hex_mul_overflow(n_k_tiles, (size_t) aligned_tile_size, &tile_row_size) ||
            hex_mul_overflow((size_t) n_prefetch, tile_row_size, &tmp) ||
            hex_align_up_overflow(tmp, 256, &src0_sz_per_hvx) ||
            hex_mul_overflow(act_row_size_tiled, (size_t) act_nrows, &tmp) || hex_align_up_overflow(tmp, 256, &act_sz)) {
            L->total_bytes = SIZE_MAX;
            return;
        }

        const size_t raw_row_size = htp_mm_act_raw_row_size(ne10, raw_elem_size);
        size_t dst_per_hvx = hvx_dst_stage_bytes;
        if (act_nrows == 1) {
            const size_t per_hvx_raw = (dst_row_size / n_hvx) + ((dst_row_size % n_hvx) ? 1u : 0u);
            if (hex_align_up_overflow(per_hvx_raw, 128, &tmp)) { L->total_bytes = SIZE_MAX; return; }
            dst_per_hvx = hex_smax(tmp, hvx_dst_stage_bytes);
        }

        if (hex_mul_overflow(src0_sz_per_hvx, (size_t) n_hvx, &src0_sz) ||
            hex_mul_overflow(dst_per_hvx, (size_t) n_hvx, &dst_sz) ||
            hex_mul_overflow(raw_row_size, (size_t) act_nrows, &tmp) || hex_align_up_overflow(tmp, 128, &act_raw_sz)) {
            L->total_bytes = SIZE_MAX;
            return;
        }
        bias_sz = 0;
    } else {
        size_t src0_row_size_padded = 0;
        if (hex_align_up_overflow(src0_row_size, 128, &src0_row_size_padded)) { L->total_bytes = SIZE_MAX; return; }

        switch (kernel_type) {
            case HTP_MM_KERNEL_HVX_F16_F16_VTCM: {
                size_t f16_act_row_size = 0, dst_per_hvx = hvx_dst_stage_bytes;
                if (hex_mul_overflow((size_t) ne10, 2u, &tmp) || hex_align_up_overflow(tmp, 128, &f16_act_row_size) ||
                    hex_mul_overflow(f16_act_row_size, (size_t) act_nrows, &tmp) || hex_align_up_overflow(tmp, 256, &act_sz) ||
                    hex_mul_overflow((size_t) n_prefetch, src0_row_size_padded, &tmp) ||
                    hex_align_up_overflow(tmp, 256, &tmp2) ||
                    hex_mul_overflow(tmp2, (size_t) n_hvx, &src0_sz)) { L->total_bytes = SIZE_MAX; return; }
                if (act_nrows == 1) {
                    if (hex_align_up_overflow(dst_row_size, 128, &tmp)) { L->total_bytes = SIZE_MAX; return; }
                    dst_per_hvx = hex_smax(tmp, hvx_dst_stage_bytes);
                }
                if (hex_mul_overflow(dst_per_hvx, (size_t) n_hvx, &dst_sz) ||
                    hex_mul_overflow((size_t) ne10, raw_elem_size, &tmp) || hex_align_up_overflow(tmp, 128, &tmp) ||
                    hex_mul_overflow(tmp, (size_t) act_nrows, &tmp2) || hex_align_up_overflow(tmp2, 128, &act_raw_sz)) {
                    L->total_bytes = SIZE_MAX;
                    return;
                }
                break;
            }
            case HTP_MM_KERNEL_HVX_F32_F32_VTCM:
            case HTP_MM_KERNEL_HVX_BF16_F32_VTCM: {
                size_t f32_act_row_size = 0, dst_per_hvx = hvx_dst_stage_bytes;
                if (hex_mul_overflow((size_t) ne10, 4u, &tmp) || hex_align_up_overflow(tmp, 128, &f32_act_row_size) ||
                    hex_mul_overflow(f32_act_row_size, (size_t) act_nrows, &tmp) || hex_align_up_overflow(tmp, 256, &act_sz) ||
                    hex_mul_overflow((size_t) n_prefetch, src0_row_size_padded, &tmp) ||
                    hex_align_up_overflow(tmp, 256, &tmp2) ||
                    hex_mul_overflow(tmp2, (size_t) n_hvx, &src0_sz)) { L->total_bytes = SIZE_MAX; return; }
                if (act_nrows == 1) {
                    if (hex_align_up_overflow(dst_row_size, 128, &tmp)) { L->total_bytes = SIZE_MAX; return; }
                    dst_per_hvx = hex_smax(tmp, hvx_dst_stage_bytes);
                }
                if (hex_mul_overflow(dst_per_hvx, (size_t) n_hvx, &dst_sz)) { L->total_bytes = SIZE_MAX; return; }
                if (raw_elem_size == sizeof(__fp16)) {
                    if (hex_mul_overflow((size_t) ne10, sizeof(__fp16), &tmp) || hex_align_up_overflow(tmp, 128, &tmp) ||
                        hex_mul_overflow(tmp, (size_t) act_nrows, &tmp2) || hex_align_up_overflow(tmp2, 128, &act_raw_sz)) {
                        L->total_bytes = SIZE_MAX;
                        return;
                    }
                }
                break;
            }
            case HTP_MM_KERNEL_HVX_QUANT_BLOCK:
            case HTP_MM_KERNEL_HVX_QUANT_ROW: {
                const uint32_t tk = htp_tensor_get_tile_k(wtype);
                if (tk == 0) { L->total_bytes = SIZE_MAX; return; }
                const size_t   q_act_row_size    = htp_mm_tiled_act_row_size(wtype, ne10);
                const uint32_t aligned_tile_size = htp_mm_hvx_aligned_tile_size(wtype, ne10);
                const size_t   n_weight_tiles    = ((size_t) ne10 + tk - 1u) / tk;
                size_t tile_row_size = 0, tiled_vtcm_size = 0;
                if (hex_mul_overflow(n_weight_tiles, (size_t) aligned_tile_size, &tile_row_size) ||
                    hex_mul_overflow((size_t) n_prefetch, tile_row_size, &tmp) ||
                    hex_align_up_overflow(tmp, 256, &tiled_vtcm_size) ||
                    hex_mul_overflow(tiled_vtcm_size, (size_t) n_hvx, &src0_sz) ||
                    hex_mul_overflow(q_act_row_size, (size_t) act_nrows, &tmp) || hex_align_up_overflow(tmp, 256, &act_sz)) {
                    L->total_bytes = SIZE_MAX;
                    return;
                }

                size_t dst_per_hvx = hvx_dst_stage_bytes;
                if (act_nrows == 1) {
                    const size_t per_hvx_raw = (dst_row_size / n_hvx) + ((dst_row_size % n_hvx) ? 1u : 0u);
                    if (hex_align_up_overflow(per_hvx_raw, 128, &tmp)) { L->total_bytes = SIZE_MAX; return; }
                    dst_per_hvx = hex_smax(tmp, hvx_dst_stage_bytes);
                }
                const size_t raw_row_size = htp_mm_act_raw_row_size(ne10, raw_elem_size);
                if (hex_mul_overflow(dst_per_hvx, (size_t) n_hvx, &dst_sz) ||
                    hex_mul_overflow(raw_row_size, (size_t) act_nrows, &tmp) || hex_align_up_overflow(tmp, 128, &act_raw_sz)) {
                    L->total_bytes = SIZE_MAX;
                    return;
                }
                break;
            }
            default:
                break;
        }
    }

    // Group A: Persistent buffers across chunk compute
    size_t off_group_a = 0;
    VTCM_LAYOUT_ALLOC_CHK(off_group_a, off_act, act_sz, total_bytes);
    VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_a, off_bias, bias_sz, bias_sz > 0, total_bytes);
    VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_a, off_scale, scale_sz, scale_sz > 0, total_bytes);
    VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_a, off_norm, norm_sz, norm_sz > 0, total_bytes);
    VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_a, off_lut, lut_sz, lut_sz > 0, total_bytes);

    // Group B: Compute-only buffers (starts at off_group_a)
    size_t off_group_b = off_group_a;
    VTCM_LAYOUT_ALLOC_CHK(off_group_b, off_src0, src0_sz, total_bytes);
    VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_b, off_dst, dst_sz, dst_sz > 0, total_bytes);
    const size_t group_b_size = off_group_b - off_group_a;

    // Group C: Raw activation staging buffer (overlaps Group B, starts at off_group_a)
    size_t off_group_c = off_group_a;
    VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_c, off_act_raw, act_raw_sz, act_raw_sz > 0, total_bytes);
    VTCM_LAYOUT_ALLOC_OPT_CHK(off_group_c, off_gate_raw, gate_raw_sz, gate_raw_sz > 0, total_bytes);
    const size_t group_c_size = off_group_c - off_group_a;

    size_t total = 0;
    if (hex_add_overflow(off_group_a, hex_smax(group_b_size, group_c_size), &total)) {
        L->total_bytes = SIZE_MAX;
        return;
    }

    L->src0_bytes     = src0_sz;
    L->act_bytes      = act_sz;
    L->bias_bytes     = bias_sz;
    L->scale_bytes    = scale_sz;
    L->norm_bytes     = norm_sz;
    L->dst_bytes      = dst_sz;
    L->act_raw_bytes  = act_raw_sz;
    L->gate_raw_bytes = gate_raw_sz;
    L->lut_bytes      = lut_sz;
    L->total_bytes    = total;
}

static inline void htp_mm_hvx_vtcm_layout_build(
    struct htp_mm_hvx_vtcm_layout * L,
    int kernel_type,
    int wtype,
    uint32_t ne10,       // k
    uint32_t act_nrows,  // m_total
    uint32_t n_hvx,
    size_t dst_row_size,
    size_t src0_row_size,
    size_t act_elem_size,
    size_t bias_row_size,
    uint32_t n_prefetch,
    bool is_matmul_id,
    bool is_fused_nx
) {
    htp_mm_hvx_vtcm_layout_build_ex(
        L, kernel_type, wtype, ne10, act_nrows, n_hvx,
        dst_row_size, src0_row_size, act_elem_size, bias_row_size, 0, 0, 0, n_prefetch, is_matmul_id, is_fused_nx
    );
}

static inline bool htp_mm_hvx_solve_vtcm_params_ex(
    int kernel_type,
    int wtype,
    uint32_t ne10,
    uint32_t act_nrows,
    uint32_t n_hvx,
    size_t dst_row_size,
    size_t src0_row_size,
    size_t act_elem_size,
    size_t bias_row_size,
    size_t scale_size,
    size_t norm_size,
    size_t gate_elem_size,
    uint32_t n_prefetch,
    size_t vtcm_budget,
    struct htp_mm_hvx_vtcm_layout * L_out,
    uint32_t * m_chunk_out
) {
    if (!L_out || !m_chunk_out || ne10 == 0 || act_nrows == 0 || n_hvx == 0 ||
        vtcm_budget == 0 || vtcm_budget == SIZE_MAX) {
        return false;
    }
    const size_t raw_elem_size = (act_elem_size == sizeof(__fp16)) ? sizeof(__fp16) : sizeof(float);
    struct htp_mm_hvx_vtcm_layout L;
    htp_mm_hvx_vtcm_layout_build_ex(
        &L, kernel_type, wtype, ne10, act_nrows, n_hvx,
        dst_row_size, src0_row_size, raw_elem_size, bias_row_size, scale_size, norm_size, gate_elem_size, n_prefetch, false, false
    );

    if (L.total_bytes != SIZE_MAX && L.total_bytes <= vtcm_budget) {
        *L_out = L;
        *m_chunk_out = act_nrows;
        return true;
    }
    if (L.total_bytes == SIZE_MAX) {
        // Re-evaluate fixed footprint at m_chunk=1 so huge act_nrows overflow still allows chunking
        htp_mm_hvx_vtcm_layout_build_ex(
            &L, kernel_type, wtype, ne10, 1u, n_hvx,
            dst_row_size, src0_row_size, raw_elem_size, bias_row_size, scale_size, norm_size, gate_elem_size, n_prefetch, false, false
        );
        if (L.total_bytes == SIZE_MAX || L.total_bytes > vtcm_budget) {
            return false;
        }
    }

    const size_t fixed_bytes = L.src0_bytes + L.bias_bytes + L.scale_bytes + L.norm_bytes + L.dst_bytes + L.lut_bytes;
    if (vtcm_budget <= fixed_bytes) {
        return false;
    }

    const size_t avail_act = vtcm_budget - fixed_bytes;
    size_t row_size = 0;
    if (kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW || kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK) {
        row_size = htp_mm_tiled_act_row_size(wtype, ne10);
    } else if (kernel_type == HTP_MM_KERNEL_HVX_F16_F16_VTCM) {
        row_size = hex_round_up(ne10 * 2, 128);
    } else {
        row_size = hex_round_up(ne10 * 4, 128);
    }
    if (row_size == 0) {
        return false;
    }

    size_t eff_row_size = row_size;
    if (kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW || kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK) {
        eff_row_size += htp_mm_act_raw_row_size(ne10, raw_elem_size);
    }
    if (gate_elem_size > 0) {
        eff_row_size += hex_round_up((size_t) ne10 * gate_elem_size, 128);
    }

    uint32_t m_chunk = (uint32_t) (avail_act / eff_row_size);
    if (m_chunk > 1) {
        m_chunk &= ~1U;
    }
    if (m_chunk > act_nrows) {
        m_chunk = act_nrows;
    }
    if (m_chunk < 1) {
        return false;
    }

    htp_mm_hvx_vtcm_layout_build_ex(
        &L, kernel_type, wtype, ne10, m_chunk, n_hvx,
        dst_row_size, src0_row_size, raw_elem_size, bias_row_size, scale_size, norm_size, gate_elem_size, n_prefetch, false, false
    );

    if (m_chunk > 2 && L.total_bytes > vtcm_budget) {
        // Layout size is non-decreasing for m_chunk >= 2; binary search matching parity.
        const uint32_t parity = m_chunk & 1U;
        uint32_t lo = 1u;
        uint32_t hi = (m_chunk - parity) / 2u - 1u;
        uint32_t best_m = 0;
        struct htp_mm_hvx_vtcm_layout best_L = L;
        while (lo <= hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1);
            const uint32_t cand_m = mid * 2u + parity;
            struct htp_mm_hvx_vtcm_layout cand_L;
            htp_mm_hvx_vtcm_layout_build_ex(
                &cand_L, kernel_type, wtype, ne10, cand_m, n_hvx,
                dst_row_size, src0_row_size, raw_elem_size, bias_row_size, scale_size, norm_size, gate_elem_size, n_prefetch, false, false
            );
            if (cand_L.total_bytes <= vtcm_budget) {
                best_m = cand_m;
                best_L = cand_L;
                lo = mid + 1u;
            } else {
                if (mid == 0u) break;
                hi = mid - 1u;
            }
        }
        if (best_m != 0u) {
            m_chunk = best_m;
            L = best_L;
        } else {
            m_chunk = 2u + parity;
        }
    }

    if (m_chunk > 1 && L.total_bytes > vtcm_budget) {
        m_chunk = 1;
        htp_mm_hvx_vtcm_layout_build_ex(
            &L, kernel_type, wtype, ne10, m_chunk, n_hvx,
            dst_row_size, src0_row_size, raw_elem_size, bias_row_size, scale_size, norm_size, gate_elem_size, n_prefetch, false, false
        );
    }

    if (L.total_bytes <= vtcm_budget) {
        *L_out = L;
        *m_chunk_out = m_chunk;
        return true;
    }

    return false;
}

static inline bool htp_mm_hvx_solve_vtcm_params(
    int kernel_type,
    int wtype,
    uint32_t ne10,
    uint32_t act_nrows,
    uint32_t n_hvx,
    size_t dst_row_size,
    size_t src0_row_size,
    size_t act_elem_size,
    size_t bias_row_size,
    uint32_t n_prefetch,
    size_t vtcm_budget,
    struct htp_mm_hvx_vtcm_layout * L_out,
    uint32_t * m_chunk_out
) {
    return htp_mm_hvx_solve_vtcm_params_ex(
        kernel_type, wtype, ne10, act_nrows, n_hvx,
        dst_row_size, src0_row_size, act_elem_size, bias_row_size, 0, 0, 0, n_prefetch, vtcm_budget,
        L_out, m_chunk_out
    );
}

static inline size_t htp_mm_hmx_get_2d_vtcm_size_core(
    int kernel_type, int wtype, uint32_t k, size_t mc, size_t nc, bool pipeline, uint32_t act_hvx, uint32_t aligned_tile_size, size_t bias_size,
    size_t res_in_elem_size, size_t res_out_elem_size, bool is_glu, size_t scale_size, size_t norm_size
) {
    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build_core(&L, kernel_type, wtype, k, mc, nc, 1, pipeline, act_hvx, aligned_tile_size, bias_size, res_in_elem_size, res_out_elem_size, is_glu, scale_size, norm_size);
    return L.total_bytes;
}

static inline size_t htp_mm_hmx_get_2d_vtcm_size_ex(
    int kernel_type, int wtype, uint32_t k, size_t mc, size_t nc, bool pipeline, uint32_t act_hvx, uint32_t aligned_tile_size, size_t bias_size,
    size_t res_in_elem_size, size_t res_out_elem_size
) {
    return htp_mm_hmx_get_2d_vtcm_size_core(kernel_type, wtype, k, mc, nc, pipeline, act_hvx, aligned_tile_size, bias_size, res_in_elem_size, res_out_elem_size, false, 0, 0);
}

static inline size_t htp_mm_hmx_get_2d_vtcm_size(
    int wtype, uint32_t k, size_t mc, size_t nc, bool pipeline, uint32_t act_hvx, uint32_t aligned_tile_size, size_t bias_size
) {
    return htp_mm_hmx_get_2d_vtcm_size_ex(HTP_MM_KERNEL_HMX_F16_2D, wtype, k, mc, nc, pipeline, act_hvx, aligned_tile_size, bias_size, 0, 0);
}

static inline size_t htp_mm_hmx_get_batched_vtcm_size(
    int wtype, uint32_t k, size_t mc, size_t nc, uint32_t group_size, bool pipeline, uint32_t act_hvx, size_t bias_size, size_t res_out_elem_size) {
    (void)pipeline;
    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build_ex(&L, HTP_MM_KERNEL_HMX_F16_BATCHED, wtype, k, mc, nc, group_size, false, act_hvx, 0, bias_size, 0, res_out_elem_size);
    return L.total_bytes;
}

static inline size_t htp_mm_hmx_get_2d_vtcm_size_core_with_c(
    int kernel_type, int wtype, uint32_t k, size_t mc, size_t nc, bool pipeline, uint32_t act_hvx, uint32_t aligned_tile_size, size_t bias_size,
    size_t res_in_elem_size, size_t res_out_elem_size, bool is_glu, size_t scale_size, size_t norm_size, bool * c_limited
) {
    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build_core(&L, kernel_type, wtype, k, mc, nc, 1, pipeline, act_hvx, aligned_tile_size, bias_size, res_in_elem_size, res_out_elem_size, is_glu, scale_size, norm_size);
    if (!L.can_preissue_weight) {
        const size_t min_f32_size = hex_align_up((size_t) act_hvx * (htp_mm_kernel_is_hmx_w8a8(kernel_type) ? 8u : HTP_MM_DMA_ACT_MULTIPLIER) * k * sizeof(float), 128);
        if (L.act_f32_bytes == min_f32_size) {
            *c_limited = true;
        }
    }
    return L.total_bytes;
}

static inline bool htp_mm_hmx_solve_batched_params(
    int wtype,
    uint32_t k,
    uint32_t ne01_padded,
    uint32_t ne11,
    uint32_t group_size,
    int n_hvx,
    bool pipeline,
    size_t bias_size,
    size_t res_out_elem_size,
    size_t vtcm_budget,
    size_t * m_chunk_out,
    size_t * n_chunk_out,
    int * act_hvx_out,
    size_t * vtcm_size_out
) {
    if (!m_chunk_out || !n_chunk_out || !act_hvx_out || !vtcm_size_out ||
        k == 0 || ne01_padded == 0 || ne11 == 0 || group_size == 0 || n_hvx < 1 ||
        vtcm_budget == 0 || vtcm_budget == SIZE_MAX) {
        return false;
    }
    size_t bias_aligned = 0, group_overhead = 0;
    if (bias_size > 0 && hex_align_up_overflow(bias_size, HTP_MM_HMX_TILE_SIZE, &bias_aligned)) {
        return false;
    }
    if (hex_add_overflow(htp_mm_hmx_get_batched_overhead(), bias_aligned, &group_overhead)) {
        return false;
    }
    size_t group_size_per_n, group_size_per_m, group_size_per_mn;
    htp_mm_hmx_get_batched_chunk_costs(k, group_size, &group_size_per_n, &group_size_per_m, &group_size_per_mn);
    if (hex_add_overflow(group_size_per_mn, res_out_elem_size, &group_size_per_mn)) {
        return false;
    }

    size_t m_chunk_candidate = 0;
    size_t n_chunk_candidate = 0;
    size_t vtcm_size_candidate = 0;
    if (htp_mm_hmx_compute_chunks(vtcm_budget, group_overhead, group_size_per_n, group_size_per_m, group_size_per_mn, hex_align_up(ne11, 32), ne01_padded, HTP_MM_HMX_TILE_N_ROWS,
                                  (size_t) ne01_padded * HTP_MM_HMX_COST_W_DEQUANT, (size_t) ne11 * HTP_MM_HMX_COST_A_CONVERT,
                                  &m_chunk_candidate, &n_chunk_candidate, &vtcm_size_candidate) != 0) {
        return false;
    }

    // m_chunk_candidate is independent of act_hvx, so the largest feasible act_hvx is optimal.
    for (int act_hvx = n_hvx; act_hvx >= 1; act_hvx = (act_hvx == 1) ? 0 : (act_hvx / 2)) {
        const size_t exact_size = htp_mm_hmx_get_batched_vtcm_size(wtype, k, m_chunk_candidate, n_chunk_candidate, group_size, pipeline, act_hvx, bias_size, res_out_elem_size);
        if (exact_size <= vtcm_budget) {
            *m_chunk_out   = m_chunk_candidate;
            *n_chunk_out   = n_chunk_candidate;
            *vtcm_size_out = exact_size;
            *act_hvx_out   = act_hvx;
            return true;
        }
    }
    return false;
}

static inline bool htp_mm_hmx_solve_2d_params_core(
    int kernel_type,
    int wtype,
    uint32_t k,
    uint32_t m_id_rows,
    uint32_t ne01_padded,
    uint32_t ne11_padded,
    uint32_t m_for_cost,
    int n_hvx,
    bool pipeline,
    bool is_matmul_id,
    uint32_t aligned_tile_size,
    size_t bias_size,
    size_t scale_size,
    size_t norm_size,
    size_t res_in_elem_size,
    size_t res_out_elem_size,
    bool is_glu,
    size_t vtcm_budget,
    size_t * m_chunk_out,
    size_t * n_chunk_out,
    int * act_hvx_out,
    size_t * vtcm_size_out
) {
    if (!m_chunk_out || !n_chunk_out || !act_hvx_out || !vtcm_size_out ||
        k == 0 || n_hvx < 1 || vtcm_budget == 0 || vtcm_budget == SIZE_MAX) {
        return false;
    }
    const bool   is_w8a8    = htp_mm_kernel_is_hmx_w8a8(kernel_type);
    const size_t m_align    = is_w8a8 ? 64u : HTP_MM_HMX_TILE_N_ROWS;
    size_t n_total = 0, m_target = 0;
    if (hex_align_up_overflow((size_t) ne01_padded, HTP_MM_HMX_TILE_N_COLS, &n_total) ||
        hex_align_up_overflow(is_matmul_id ? (size_t) m_id_rows : (size_t) ne11_padded, m_align, &m_target)) {
        return false;
    }
    const size_t m_rows     = (m_for_cost > 0) ? (size_t) m_for_cost : m_target;
    if (m_target == 0 || n_total == 0) {
        return false;
    }

    size_t per_n_approx = 0, per_m_approx = 0, per_mn_approx = 0;
    htp_mm_hmx_get_2d_chunk_costs_ex(kernel_type, wtype, k, pipeline, aligned_tile_size,
                                     &per_n_approx, &per_m_approx, &per_mn_approx);
    if (is_glu) {
        const size_t n_groups = ((size_t) k + HTP_MM_HMX_W8A8_KGROUP - 1u) / HTP_MM_HMX_W8A8_KGROUP;
        size_t glu_extra = 0;
        if (hex_mul_overflow(pipeline ? 2u : 1u, is_w8a8 ? (n_groups * sizeof(uint16_t)) : sizeof(__fp16), &glu_extra) ||
            hex_add_overflow(per_mn_approx, glu_extra, &per_mn_approx)) {
            return false;
        }
    }
    {
        size_t res_out_extra = 0, res_in_extra = 0;
        if (hex_mul_overflow(pipeline ? 2u : 1u, res_out_elem_size, &res_out_extra) ||
            hex_mul_overflow(pipeline ? 2u : 0u, res_in_elem_size, &res_in_extra) ||
            hex_add_overflow(per_mn_approx, res_out_extra, &per_mn_approx) ||
            hex_add_overflow(per_mn_approx, res_in_extra, &per_mn_approx)) {
            return false;
        }
    }
    size_t base_overhead = htp_mm_hmx_get_2d_overhead(wtype, pipeline, is_matmul_id);
    size_t extra_ov = 0;
    if (is_w8a8 && hex_add_overflow(base_overhead, HTP_MM_HMX_TILE_SIZE + (pipeline ? 2u : 1u) * 768u, &base_overhead)) return false;
    if (is_glu && is_w8a8 && hex_add_overflow(base_overhead, (pipeline ? 4u : 2u) * HTP_MM_HMX_TILE_SIZE, &base_overhead)) return false;
    if (bias_size > 0 && (hex_align_up_overflow(bias_size, HTP_MM_HMX_TILE_SIZE, &extra_ov) || hex_add_overflow(base_overhead, extra_ov, &base_overhead))) return false;
    if (scale_size > 0 && (hex_align_up_overflow(scale_size, HTP_MM_HMX_TILE_SIZE, &extra_ov) || hex_add_overflow(base_overhead, extra_ov, &base_overhead))) return false;
    if (norm_size > 0 && (hex_align_up_overflow(norm_size, HTP_MM_HMX_TILE_SIZE, &extra_ov) || hex_add_overflow(base_overhead, extra_ov, &base_overhead))) return false;
    if (vtcm_budget <= base_overhead || per_n_approx == 0 || per_m_approx == 0 || per_mn_approx == 0) {
        return false;
    }
    const size_t usable = vtcm_budget - base_overhead;

    const size_t min_par_nc = (size_t) (n_hvx > 0 ? n_hvx : 1) * HTP_MM_HMX_TILE_N_COLS;
    size_t nc_cap = n_total;
    if (pipeline) {
        if (n_total >= 4u * min_par_nc) {
            nc_cap = hex_align_down(n_total / 4u, HTP_MM_HMX_TILE_N_COLS);
        } else if (n_total >= 2u * min_par_nc) {
            nc_cap = hex_align_down(n_total / 2u, HTP_MM_HMX_TILE_N_COLS);
        }
        if (nc_cap > 512u && min_par_nc <= 512u) {
            nc_cap = 512u;
        }
    }
    const size_t max_nc_n  = (usable - 1u) / per_n_approx;
    const size_t max_nc_mn = (SIZE_MAX - per_m_approx) / per_mn_approx;
    const size_t nc_hi     = hex_align_down(hex_smin(hex_smin(nc_cap, max_nc_n), max_nc_mn), HTP_MM_HMX_TILE_N_COLS);
    if (nc_hi < HTP_MM_HMX_TILE_N_COLS) {
        return false;
    }
    // Avoid 1-tile (64B fp16) column chunks when >=2 tiles fit, preventing partial-cacheline RFO stores in O-PROC
    const size_t min_nc_pref = (n_total >= 2u * HTP_MM_HMX_TILE_N_COLS && nc_hi >= 2u * HTP_MM_HMX_TILE_N_COLS)
        ? (2u * HTP_MM_HMX_TILE_N_COLS)
        : HTP_MM_HMX_TILE_N_COLS;

    const size_t hvx_cnt = (n_hvx > 0) ? (size_t) n_hvx : 1u;
    const size_t step_n  = HTP_MM_HMX_TILE_N_COLS * per_n_approx;
    const size_t step_mn = HTP_MM_HMX_TILE_N_COLS * per_mn_approx;

    size_t best_mblocks   = SIZE_MAX;
    size_t best_ncost     = SIZE_MAX;
    int    best_act_hvx   = 0;
    size_t best_mc        = 0;
    size_t best_nc        = 0;
    size_t best_vtcm_size = 0;

    for (int act_hvx = n_hvx; act_hvx >= 1; act_hvx = (act_hvx == 1) ? 0 : (act_hvx / 2)) {
        const uint32_t layout_act_hvx = (uint32_t) act_hvx;
        bool any_c_limited = false;
        size_t n_fixed  = nc_hi * per_n_approx;
        size_t mc_denom = per_m_approx + nc_hi * per_mn_approx;

        for (size_t nc = nc_hi; ; nc -= HTP_MM_HMX_TILE_N_COLS) {
            if (nc < min_nc_pref && best_act_hvx > 0) {
                break;
            }
            size_t mc_init = hex_align_down((usable - n_fixed) / mc_denom, m_align);
            if (mc_init > m_target) {
                mc_init = m_target;
            }
            if (mc_init >= m_align) {
                size_t mc    = mc_init;
                size_t exact = htp_mm_hmx_get_2d_vtcm_size_core_with_c(
                    kernel_type, wtype, k, mc, nc, pipeline, layout_act_hvx, aligned_tile_size, bias_size, res_in_elem_size, res_out_elem_size, is_glu, scale_size, norm_size, &any_c_limited);
                if (exact > vtcm_budget) {
                    size_t lo = 1u;
                    size_t hi = (mc_init / m_align) - 1u;
                    mc = 0;
                    while (lo <= hi) {
                        const size_t mid = lo + ((hi - lo) >> 1);
                        const size_t cand_mc = mid * m_align;
                        const size_t cand_sz = htp_mm_hmx_get_2d_vtcm_size_core_with_c(
                            kernel_type, wtype, k, cand_mc, nc, pipeline, layout_act_hvx, aligned_tile_size, bias_size, res_in_elem_size, res_out_elem_size, is_glu, scale_size, norm_size, &any_c_limited);
                        if (cand_sz <= vtcm_budget) {
                            mc    = cand_mc;
                            exact = cand_sz;
                            lo    = mid + 1u;
                        } else {
                            if (mid == 0u) break;
                            hi = mid - 1u;
                        }
                    }
                }
                if (mc >= m_align) {
                    const size_t mblocks = (m_rows + mc - 1u) / mc;
                    if (mblocks <= best_mblocks) {
                        size_t mc_tight = (mblocks > 1u)
                            ? hex_smin(mc, hex_align_up((m_rows + mblocks - 1u) / mblocks, m_align))
                            : mc;
                        if (mc_tight != mc) {
                            const size_t exact_tight = htp_mm_hmx_get_2d_vtcm_size_core_with_c(
                                kernel_type, wtype, k, mc_tight, nc, pipeline, layout_act_hvx, aligned_tile_size, bias_size, res_in_elem_size, res_out_elem_size, is_glu, scale_size, norm_size, &any_c_limited);
                            if (exact_tight <= vtcm_budget) {
                                mc    = mc_tight;
                                exact = exact_tight;
                            }
                        }

                        const size_t nblocks   = (n_total + nc - 1u) / nc;
                        const size_t col_tiles = nc / HTP_MM_HMX_TILE_N_COLS;
                        const size_t eff_nc    = (col_tiles >= hvx_cnt)
                            ? (((col_tiles + hvx_cnt - 1u) / hvx_cnt) * hvx_cnt * HTP_MM_HMX_TILE_N_COLS)
                            : nc;
                        const size_t pipe_tail = pipeline ? ((nblocks == 1u) ? (2u * eff_nc) : eff_nc) : 0u;
                        const size_t ncost     = nblocks * eff_nc + pipe_tail + nblocks * HTP_MM_HMX_TILE_N_COLS;

                        const bool better =
                            (mblocks < best_mblocks) ||
                            (ncost < best_ncost) ||
                            (ncost == best_ncost && act_hvx > best_act_hvx) ||
                            (ncost == best_ncost && act_hvx == best_act_hvx && nc < best_nc);

                        if (better) {
                            best_mblocks   = mblocks;
                            best_ncost     = ncost;
                            best_act_hvx   = act_hvx;
                            best_mc        = mc;
                            best_nc        = nc;
                            best_vtcm_size = exact;
                        }
                    }
                }
            }

            if ((best_mblocks == 1u && best_nc >= n_total) || nc == HTP_MM_HMX_TILE_N_COLS) break;
            n_fixed  -= step_n;
            mc_denom -= step_mn;
        }
        if ((best_mblocks == 1u && (best_nc >= n_total || best_nc >= 128u)) || !any_c_limited) break;
    }

    if (best_act_hvx > 0) {
        *m_chunk_out   = best_mc;
        *n_chunk_out   = best_nc;
        *act_hvx_out   = best_act_hvx;
        *vtcm_size_out = best_vtcm_size;
        return true;
    }
    return false;
}

static inline bool htp_mm_hmx_solve_2d_params_ex_scaled(
    int kernel_type,
    int wtype,
    uint32_t k,
    uint32_t m_id_rows,
    uint32_t ne01_padded,
    uint32_t ne11_padded,
    uint32_t m_for_cost,
    int n_hvx,
    bool pipeline,
    bool is_matmul_id,
    uint32_t aligned_tile_size,
    size_t bias_size,
    size_t scale_size,
    size_t norm_size,
    size_t res_in_elem_size,
    size_t res_out_elem_size,
    size_t vtcm_budget,
    size_t * m_chunk_out,
    size_t * n_chunk_out,
    int * act_hvx_out,
    size_t * vtcm_size_out
) {
    return htp_mm_hmx_solve_2d_params_core(kernel_type, wtype, k, m_id_rows, ne01_padded, ne11_padded, m_for_cost,
                                           n_hvx, pipeline, is_matmul_id, aligned_tile_size, bias_size, scale_size, norm_size, res_in_elem_size,
                                           res_out_elem_size, false, vtcm_budget, m_chunk_out, n_chunk_out, act_hvx_out, vtcm_size_out);
}

static inline bool htp_mm_hmx_solve_2d_params_ex(
    int kernel_type,
    int wtype,
    uint32_t k,
    uint32_t m_id_rows,
    uint32_t ne01_padded,
    uint32_t ne11_padded,
    uint32_t m_for_cost,
    int n_hvx,
    bool pipeline,
    bool is_matmul_id,
    uint32_t aligned_tile_size,
    size_t bias_size,
    size_t res_in_elem_size,
    size_t res_out_elem_size,
    size_t vtcm_budget,
    size_t * m_chunk_out,
    size_t * n_chunk_out,
    int * act_hvx_out,
    size_t * vtcm_size_out
) {
    return htp_mm_hmx_solve_2d_params_core(kernel_type, wtype, k, m_id_rows, ne01_padded, ne11_padded, m_for_cost,
                                           n_hvx, pipeline, is_matmul_id, aligned_tile_size, bias_size, 0, 0, res_in_elem_size,
                                           res_out_elem_size, false, vtcm_budget, m_chunk_out, n_chunk_out, act_hvx_out, vtcm_size_out);
}

static inline bool htp_mm_hmx_solve_2d_params_glu(
    int kernel_type,
    int wtype,
    uint32_t k,
    uint32_t ne01_padded,
    uint32_t ne11_padded,
    uint32_t m_for_cost,
    int n_hvx,
    bool pipeline,
    uint32_t aligned_tile_size,
    size_t res_out_elem_size,
    size_t scale_size,
    size_t norm_size,
    size_t vtcm_budget,
    size_t * m_chunk_out,
    size_t * n_chunk_out,
    int * act_hvx_out,
    size_t * vtcm_size_out
) {
    return htp_mm_hmx_solve_2d_params_core(kernel_type, wtype, k, 0, ne01_padded, ne11_padded, m_for_cost,
                                           n_hvx, pipeline, false, aligned_tile_size, 0, scale_size, norm_size, 0,
                                           res_out_elem_size, true, vtcm_budget, m_chunk_out, n_chunk_out, act_hvx_out, vtcm_size_out);
}

static inline bool htp_mm_hmx_solve_2d_params(
    int wtype,
    uint32_t k,
    uint32_t m_id_rows,
    uint32_t ne01_padded,
    uint32_t ne11_padded,
    uint32_t m_for_cost,
    int n_hvx,
    bool pipeline,
    bool is_matmul_id,
    uint32_t aligned_tile_size,
    size_t bias_size,
    size_t res_out_elem_size,
    size_t vtcm_budget,
    size_t * m_chunk_out,
    size_t * n_chunk_out,
    int * act_hvx_out,
    size_t * vtcm_size_out
) {
    return htp_mm_hmx_solve_2d_params_ex(HTP_MM_KERNEL_HMX_F16_2D, wtype, k, m_id_rows, ne01_padded, ne11_padded, m_for_cost,
                                         n_hvx, pipeline, is_matmul_id, aligned_tile_size, bias_size, 0, res_out_elem_size, vtcm_budget,
                                         m_chunk_out, n_chunk_out, act_hvx_out, vtcm_size_out);
}

// --- Tiny-K batched MUL_MAT (HVX): dst[q,n] = sum_{k<K} S[k,q] * L[k,n] ---
// S is the short operand (Q <= 4 columns of K values), L the long one (N columns of K values, K contiguous).
// Both are F32 or F16.
// A work unit is one batch x one block of CB columns of L.

#define HTP_MM_SMALLK_MAX_K    8
#define HTP_MM_SMALLK_MAX_Q    4
#define HTP_MM_SMALLK_MAX_CB   512   // columns per unit, multiple of 64
#define HTP_MM_SMALLK_MIN_N    32    // smaller L operands stay on the generic kernels

struct htp_mm_smallk_vtcm_layout {
    size_t x_bytes;     // L tile as read from DDR (K-contiguous columns), per buffer
    size_t s_bytes;     // S slice, per buffer
    size_t bc_bytes;    // S values broadcast to full vectors (Q*K vectors)
    size_t xh_bytes;    // F16 L tile transposed to one row of CB halfwords per k (F16 L only)
    size_t soa_bytes;   // L tile as F32, one row of CB values per k
    size_t acc_bytes;   // F32 results, one row of CB values per q
    size_t h16_bytes;   // F16 copy of the results (F16 dst with interleaved output only)
    size_t out_bytes;   // output tile, per buffer (sized for F32 so the layout does not depend on the dst type)

    size_t off_x;
    size_t off_s;
    size_t off_bc;
    size_t off_xh;
    size_t off_soa;
    size_t off_acc;
    size_t off_h16;
    size_t off_out;
    size_t total;
};

// Per-thread buffers are stored as arrays over threads: all sources first, then scratch, then destinations.
static inline void htp_mm_smallk_vtcm_layout_build(
    struct htp_mm_smallk_vtcm_layout * L,
    uint32_t K,
    uint32_t Q,
    uint32_t CB,
    uint32_t n_hvx
) {
    if (!L) {
        return;
    }
    if (K == 0 || Q == 0 || CB == 0 || n_hvx == 0) {
        L->total = SIZE_MAX;
        return;
    }
    size_t tmp = 0, x_b = 0, bc_b = 0, xh_b = 0, soa_b = 0, acc_b = 0, h16_b = 0, out_b = 0;
    if (hex_mul3_overflow((size_t) CB, (size_t) K, sizeof(float), &tmp) || hex_align_up_overflow(tmp, 128, &x_b) ||
        hex_mul3_overflow((size_t) Q,  (size_t) K, 128u, &bc_b) ||
        hex_mul3_overflow((size_t) K,  (size_t) CB, 2u, &xh_b) ||
        hex_mul3_overflow((size_t) K,  (size_t) CB, sizeof(float), &soa_b) ||
        hex_mul3_overflow((size_t) Q,  (size_t) CB, sizeof(float), &acc_b) ||
        hex_mul3_overflow((size_t) Q,  (size_t) CB, 2u, &h16_b)) {
        L->total = SIZE_MAX;
        return;
    }
    out_b = acc_b;

    L->x_bytes   = x_b;
    L->s_bytes   = 128;
    L->bc_bytes  = bc_b;
    L->xh_bytes  = xh_b;
    L->soa_bytes = soa_b;
    L->acc_bytes = acc_b;
    L->h16_bytes = h16_b;
    L->out_bytes = out_b;

    size_t off = 0, step = 0;
    if (hex_mul3_overflow((size_t) n_hvx, 2u, x_b, &step)) { L->total = SIZE_MAX; return; }
    VTCM_LAYOUT_ALLOC_CHK(off, off_x, step, total);
    if (hex_mul3_overflow((size_t) n_hvx, 2u, L->s_bytes, &step)) { L->total = SIZE_MAX; return; }
    VTCM_LAYOUT_ALLOC_CHK(off, off_s, step, total);
    if (hex_mul_overflow((size_t) n_hvx, bc_b, &step)) { L->total = SIZE_MAX; return; }
    VTCM_LAYOUT_ALLOC_CHK(off, off_bc, step, total);
    if (hex_mul_overflow((size_t) n_hvx, xh_b, &step)) { L->total = SIZE_MAX; return; }
    VTCM_LAYOUT_ALLOC_CHK(off, off_xh, step, total);
    if (hex_mul_overflow((size_t) n_hvx, soa_b, &step)) { L->total = SIZE_MAX; return; }
    VTCM_LAYOUT_ALLOC_CHK(off, off_soa, step, total);
    if (hex_mul_overflow((size_t) n_hvx, acc_b, &step)) { L->total = SIZE_MAX; return; }
    VTCM_LAYOUT_ALLOC_CHK(off, off_acc, step, total);
    if (hex_mul_overflow((size_t) n_hvx, h16_b, &step)) { L->total = SIZE_MAX; return; }
    VTCM_LAYOUT_ALLOC_CHK(off, off_h16, step, total);
    if (hex_mul3_overflow((size_t) n_hvx, 2u, out_b, &step)) { L->total = SIZE_MAX; return; }
    VTCM_LAYOUT_ALLOC_CHK(off, off_out, step, total);
    L->total = off;
}

// Pick the largest block of columns that fits the VTCM budget and still gives every thread at least two units.
static inline bool htp_mm_smallk_solve(
    uint32_t K,
    uint32_t Q,
    uint32_t N,
    uint32_t n_batch,
    uint32_t n_hvx,
    size_t   vtcm_budget,
    struct htp_mm_smallk_vtcm_layout * L_out,
    uint32_t * cb_out
) {
    if (!L_out || !cb_out || K == 0 || Q == 0 || N == 0 || n_hvx == 0 ||
        vtcm_budget == 0 || vtcm_budget == SIZE_MAX) {
        return false;
    }
    const uint32_t n_round = (N > UINT32_MAX - 63u) ? HTP_MM_SMALLK_MAX_CB : (((N + 63u) / 64u) * 64u);
    const uint32_t cb_cap  = n_round < HTP_MM_SMALLK_MAX_CB ? n_round : HTP_MM_SMALLK_MAX_CB;

    uint32_t best = 0;
    for (uint32_t cb = cb_cap; cb >= 64; cb -= 64) {
        struct htp_mm_smallk_vtcm_layout L;
        htp_mm_smallk_vtcm_layout_build(&L, K, Q, cb, n_hvx);
        if (L.total == SIZE_MAX || L.total > vtcm_budget) {
            continue;
        }
        best = cb;
        const uint32_t ncb = (N / cb) + ((N % cb) ? 1u : 0u);
        if ((uint64_t) n_batch * ncb >= 2ull * n_hvx) {
            break;
        }
    }
    if (best == 0) {
        return false;
    }

    htp_mm_smallk_vtcm_layout_build(L_out, K, Q, best, n_hvx);
    *cb_out = best;
    return true;
}

#ifdef __cplusplus
}
#endif

#endif // HTP_MATMUL_OPS_H
