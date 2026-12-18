#ifndef HMX_FA_KERNELS_H
#define HMX_FA_KERNELS_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include "hvx-utils.h"
#include "hmx-utils.h"
#include "hex-fastdiv.h"

// HMX-specific parameters, offsets and inner kernels for Flash Attention

// Scatter offsets for diagonal tile: entry[2i] = i*136, entry[2i+1] = i*136+6
// 136 = 4 * 32 + 8 = byte offset to diagonal in a 32x32 fp16 interleaved tile
static const int16_t d_tile_scatter_offsets[64] __attribute__((aligned(128))) = {
    0 * 136,  0 * 136 + 6,
    1 * 136,  1 * 136 + 6,
    2 * 136,  2 * 136 + 6,
    3 * 136,  3 * 136 + 6,
    4 * 136,  4 * 136 + 6,
    5 * 136,  5 * 136 + 6,
    6 * 136,  6 * 136 + 6,
    7 * 136,  7 * 136 + 6,
    8 * 136,  8 * 136 + 6,
    9 * 136,  9 * 136 + 6,
    10 * 136, 10 * 136 + 6,
    11 * 136, 11 * 136 + 6,
    12 * 136, 12 * 136 + 6,
    13 * 136, 13 * 136 + 6,
    14 * 136, 14 * 136 + 6,
    15 * 136, 15 * 136 + 6,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
    0,        0,
};
// Inner HMX tile computation kernels

// On v73+, cvt.hf converts acc -> cvt, clears acc, and swaps acc banks, so storing
// prev_out from cvt can overlap with the next tile's HMX multiply.
#if __HVX_ARCH__ >= 73
static inline void hmx_fa_pipe_init(void) {
    asm volatile(
        HMX_CLRACC_F16()
        HMX_SWAPACC_HF()
        HMX_CLRACC_F16()
        : : : "memory"
    );
}

static inline void hmx_fa_pipe_commit(__fp16 * out_tile, __fp16 ** prev_out) {
    if (*prev_out) {
        asm volatile(
            HMX_STORE_CVT_SM("%0", "%1")
            : : "r"(*prev_out), "r"(0) : "memory"
        );
    }
    asm volatile(
        HMX_CVT_HF_ACC("%0")
        : : "r"(2u) : "memory"
    );
    *prev_out = out_tile;
}

static inline void hmx_fa_pipe_flush(__fp16 * prev_out) {
    if (prev_out) {
        asm volatile(
            HMX_STORE_CVT_SM("%0", "%1")
            : : "r"(prev_out), "r"(0) : "memory"
        );
    }
}
#else
static inline void hmx_fa_pipe_init(void) {}

static inline void hmx_fa_pipe_commit(__fp16 * out_tile, __fp16 ** prev_out) {
    (void) prev_out;
    asm volatile(
        HMX_STORE_AFTER_F16("%0", "%1")
        : : "r"(out_tile), "r"(0) : "memory"
    );
}

static inline void hmx_fa_pipe_flush(__fp16 * prev_out) {
    (void) prev_out;
}
#endif

static inline void hmx_fa_qk_dot_tile_pipe(
    const __fp16 * row_tiles,
    const __fp16 * col_tiles,
    __fp16 *       out_tile,
    size_t         n_dot_tiles,
    __fp16 **      prev_out
) {
    if (n_dot_tiles == 1) {
        asm volatile(
            HMX_LOAD_MPY_F16("%1", "%2", "%0")
            :
            : "r"(2047), "r"(row_tiles), "r"(col_tiles)
            : "memory"
        );
    } else if (n_dot_tiles <= 32) {
        const uint32_t range = (uint32_t) (n_dot_tiles * HMX_FP16_TILE_SIZE - 1u);
        asm volatile(
            HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0")
            :
            : "r"(range), "r"(row_tiles), "r"(col_tiles)
            : "memory"
        );
    } else {
        for (size_t k = 0; k < n_dot_tiles; ++k) {
            asm volatile(
                HMX_LOAD_MPY_F16("%1", "%2", "%0")
                :
                : "r"(2047), "r"(row_tiles), "r"(col_tiles)
            );
            row_tiles += HMX_FP16_TILE_N_ELMS;
            col_tiles += HMX_FP16_TILE_N_ELMS;
        }
    }
    hmx_fa_pipe_commit(out_tile, prev_out);
}

static inline void hmx_fa_qk_dot_tile(
    const __fp16 * row_tiles,
    const __fp16 * col_tiles,
    __fp16 *       out_tile,
    size_t         n_dot_tiles
) {
    if (n_dot_tiles == 1) {
        asm volatile(
            HMX_LOAD_MPY_F16("%1", "%2", "%0")
            HMX_STORE_AFTER_F16("%3", "%4")
            :
            : "r"(2047), "r"(row_tiles), "r"(col_tiles), "r"(out_tile), "r"(0)
            : "memory"
        );
        return;
    }
    if (n_dot_tiles <= 32) {
        const uint32_t range = (uint32_t) (n_dot_tiles * HMX_FP16_TILE_SIZE - 1u);
        asm volatile(
            HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0")
            HMX_STORE_AFTER_F16("%3", "%4")
            :
            : "r"(range), "r"(row_tiles), "r"(col_tiles), "r"(out_tile), "r"(0)
            : "memory"
        );
        return;
    }
    for (size_t k = 0; k < n_dot_tiles; ++k) {
        asm volatile(
            HMX_LOAD_MPY_F16("%1", "%2", "%0")
            :
            : "r"(2047), "r"(row_tiles), "r"(col_tiles)
        );
        row_tiles += HMX_FP16_TILE_N_ELMS;
        col_tiles += HMX_FP16_TILE_N_ELMS;
    }
    asm volatile(
        HMX_STORE_AFTER_F16("%0", "%1")
        :
        : "r"(out_tile), "r"(0)
        : "memory"
    );
}

static inline void hmx_fa_o_update_tile(
    const __fp16 * d_diag,
    const __fp16 * o_rc,
    const __fp16 * p_tile_in,
    const __fp16 * v_tile_in,
    __fp16 *       o_tile_out,
    size_t         n_col_tiles
) {
    asm volatile(
        HMX_LOAD_MPY_F16("%1", "%2", "%0")
        :
        : "r"(2047), "r"(d_diag), "r"(o_rc)
    );
    if (n_col_tiles == 2) {
        asm volatile(
            HMX_LOAD_MPY_F16("%1", "%2", "%0")
            HMX_LOAD_MPY_F16("%3", "%4", "%0")
            :
            : "r"(2047),
              "r"(p_tile_in + 0 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 0 * HMX_FP16_TILE_N_ELMS),
              "r"(p_tile_in + 1 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 1 * HMX_FP16_TILE_N_ELMS)
        );
    } else if (n_col_tiles == 4) {
        asm volatile(
            HMX_LOAD_MPY_F16("%1", "%2", "%0")
            HMX_LOAD_MPY_F16("%3", "%4", "%0")
            HMX_LOAD_MPY_F16("%5", "%6", "%0")
            HMX_LOAD_MPY_F16("%7", "%8", "%0")
            :
            : "r"(2047),
              "r"(p_tile_in + 0 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 0 * HMX_FP16_TILE_N_ELMS),
              "r"(p_tile_in + 1 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 1 * HMX_FP16_TILE_N_ELMS),
              "r"(p_tile_in + 2 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 2 * HMX_FP16_TILE_N_ELMS),
              "r"(p_tile_in + 3 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 3 * HMX_FP16_TILE_N_ELMS)
        );
    } else if (n_col_tiles == 8) {
        asm volatile(
            HMX_LOAD_MPY_F16("%1", "%2", "%0")
            HMX_LOAD_MPY_F16("%3", "%4", "%0")
            HMX_LOAD_MPY_F16("%5", "%6", "%0")
            HMX_LOAD_MPY_F16("%7", "%8", "%0")
            HMX_LOAD_MPY_F16("%9", "%10", "%0")
            HMX_LOAD_MPY_F16("%11", "%12", "%0")
            HMX_LOAD_MPY_F16("%13", "%14", "%0")
            HMX_LOAD_MPY_F16("%15", "%16", "%0")
            :
            : "r"(2047),
              "r"(p_tile_in + 0 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 0 * HMX_FP16_TILE_N_ELMS),
              "r"(p_tile_in + 1 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 1 * HMX_FP16_TILE_N_ELMS),
              "r"(p_tile_in + 2 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 2 * HMX_FP16_TILE_N_ELMS),
              "r"(p_tile_in + 3 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 3 * HMX_FP16_TILE_N_ELMS),
              "r"(p_tile_in + 4 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 4 * HMX_FP16_TILE_N_ELMS),
              "r"(p_tile_in + 5 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 5 * HMX_FP16_TILE_N_ELMS),
              "r"(p_tile_in + 6 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 6 * HMX_FP16_TILE_N_ELMS),
              "r"(p_tile_in + 7 * HMX_FP16_TILE_N_ELMS), "r"(v_tile_in + 7 * HMX_FP16_TILE_N_ELMS)
        );
    } else {
        for (size_t k = 0; k < n_col_tiles; ++k) {
            asm volatile(
                HMX_LOAD_MPY_F16("%1", "%2", "%0")
                :
                : "r"(2047), "r"(p_tile_in), "r"(v_tile_in)
            );
            p_tile_in += HMX_FP16_TILE_N_ELMS;
            v_tile_in += HMX_FP16_TILE_N_ELMS;
        }
    }
    asm volatile(
        HMX_STORE_AFTER_F16("%0", "%1")
        :
        : "r"(o_tile_out), "r"(0)
        : "memory"
    );
}

static inline void hmx_fa_o_update_tile_deep(
    const __fp16 * d_diag,
    const __fp16 * o_rc,
    const __fp16 * p_tile_in,
    const __fp16 * v_tile_in,
    __fp16 *       o_tile_out,
    uint32_t       pv_range
) {
    asm volatile(
        HMX_LOAD_MPY_F16("%1", "%2", "%0")
        HMX_LOAD_MPY_DEEP_F16("%4", "%5", "%3")
        HMX_STORE_AFTER_F16("%6", "%7")
        :
        : "r"(2047), "r"(d_diag), "r"(o_rc),
          "r"(pv_range), "r"(p_tile_in), "r"(v_tile_in),
          "r"(o_tile_out), "r"(0)
        : "memory"
    );
}

static inline void hmx_fa_o_update_tile_masked(
    const __fp16 * d_diag,
    const __fp16 * o_rc,
    const __fp16 * p_tile_in,
    const __fp16 * v_tile_in,
    __fp16 *       o_tile_out,
    size_t         n_col_tiles,
    uint32_t       cmask
) {
    // Fast path for any contiguous run of set bits (causal prefix or SWA window).
    const uint32_t c_lo    = (uint32_t) __builtin_ctz(cmask);
    const uint32_t shifted = cmask >> c_lo;
    if ((shifted & (shifted + 1u)) == 0u) {
        const uint32_t n_run = 32u - (uint32_t) __builtin_clz(shifted);
        hmx_fa_o_update_tile_deep(
            d_diag, o_rc,
            p_tile_in + (size_t) c_lo * HMX_FP16_TILE_N_ELMS,
            v_tile_in + (size_t) c_lo * HMX_FP16_TILE_N_ELMS,
            o_tile_out, n_run * HMX_FP16_TILE_SIZE - 1u);
        return;
    }
    asm volatile(
        HMX_LOAD_MPY_F16("%1", "%2", "%0")
        :
        : "r"(2047), "r"(d_diag), "r"(o_rc)
    );
    for (size_t k = 0; k < n_col_tiles; ++k) {
        if (cmask & (1u << k)) {
            asm volatile(
                HMX_LOAD_MPY_F16("%1", "%2", "%0")
                :
                : "r"(2047), "r"(p_tile_in), "r"(v_tile_in)
            );
        }
        p_tile_in += HMX_FP16_TILE_N_ELMS;
        v_tile_in += HMX_FP16_TILE_N_ELMS;
    }
    asm volatile(
        HMX_STORE_AFTER_F16("%0", "%1")
        :
        : "r"(o_tile_out), "r"(0)
        : "memory"
    );
}

static inline void hmx_fa_o_update_tile_first_deep(
    const __fp16 * p_tile_in,
    const __fp16 * v_tile_in,
    __fp16 *       o_tile_out,
    uint32_t       pv_range
) {
    asm volatile(
        HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0")
        HMX_STORE_AFTER_F16("%3", "%4")
        :
        : "r"(pv_range), "r"(p_tile_in), "r"(v_tile_in),
          "r"(o_tile_out), "r"(0)
        : "memory"
    );
}

static inline void hmx_fa_o_update_tile_first(
    const __fp16 * p_tile_in,
    const __fp16 * v_tile_in,
    __fp16 *       o_tile_out,
    size_t         n_col_tiles
) {
    for (size_t k = 0; k < n_col_tiles; ++k) {
        asm volatile(
            HMX_LOAD_MPY_F16("%1", "%2", "%0")
            :
            : "r"(2047), "r"(p_tile_in), "r"(v_tile_in)
        );
        p_tile_in += HMX_FP16_TILE_N_ELMS;
        v_tile_in += HMX_FP16_TILE_N_ELMS;
    }
    asm volatile(
        HMX_STORE_AFTER_F16("%0", "%1")
        :
        : "r"(o_tile_out), "r"(0)
        : "memory"
    );
}

static inline void hmx_fa_o_update_tile_first_masked(
    const __fp16 * p_tile_in,
    const __fp16 * v_tile_in,
    __fp16 *       o_tile_out,
    size_t         n_col_tiles,
    uint32_t       cmask
) {
    const uint32_t c_lo    = (uint32_t) __builtin_ctz(cmask);
    const uint32_t shifted = cmask >> c_lo;
    if ((shifted & (shifted + 1u)) == 0u) {
        const uint32_t n_run = 32u - (uint32_t) __builtin_clz(shifted);
        hmx_fa_o_update_tile_first_deep(
            p_tile_in + (size_t) c_lo * HMX_FP16_TILE_N_ELMS,
            v_tile_in + (size_t) c_lo * HMX_FP16_TILE_N_ELMS,
            o_tile_out, n_run * HMX_FP16_TILE_SIZE - 1u);
        return;
    }
    for (size_t k = 0; k < n_col_tiles; ++k) {
        if (cmask & (1u << k)) {
            asm volatile(
                HMX_LOAD_MPY_F16("%1", "%2", "%0")
                :
                : "r"(2047), "r"(p_tile_in), "r"(v_tile_in)
            );
        }
        p_tile_in += HMX_FP16_TILE_N_ELMS;
        v_tile_in += HMX_FP16_TILE_N_ELMS;
    }
    asm volatile(
        HMX_STORE_AFTER_F16("%0", "%1")
        :
        : "r"(o_tile_out), "r"(0)
        : "memory"
    );
}

static inline void hmx_fa_o_update_tile_pipe(
    const __fp16 * d_diag,
    const __fp16 * o_rc,
    const __fp16 * p_tile_in,
    const __fp16 * v_tile_in,
    __fp16 *       o_tile_out,
    size_t         n_col_tiles,
    __fp16 **      prev_out
) {
    asm volatile(
        HMX_LOAD_MPY_F16("%1", "%2", "%0")
        :
        : "r"(2047), "r"(d_diag), "r"(o_rc)
    );
    for (size_t k = 0; k < n_col_tiles; ++k) {
        asm volatile(
            HMX_LOAD_MPY_F16("%1", "%2", "%0")
            :
            : "r"(2047), "r"(p_tile_in), "r"(v_tile_in)
        );
        p_tile_in += HMX_FP16_TILE_N_ELMS;
        v_tile_in += HMX_FP16_TILE_N_ELMS;
    }
    hmx_fa_pipe_commit(o_tile_out, prev_out);
}

static inline void hmx_fa_o_update_tile_pipe_deep(
    const __fp16 * d_diag,
    const __fp16 * o_rc,
    const __fp16 * p_tile_in,
    const __fp16 * v_tile_in,
    __fp16 *       o_tile_out,
    uint32_t       pv_range,
    __fp16 **      prev_out
) {
#if __HVX_ARCH__ >= 73
    if (*prev_out) {
        asm volatile(
            HMX_LOAD_MPY_F16("%1", "%2", "%0")
            HMX_STORE_CVT_SM("%6", "%7")
            HMX_LOAD_MPY_DEEP_F16("%4", "%5", "%3")
            HMX_CVT_HF_ACC("%8")
            :
            : "r"(2047), "r"(d_diag), "r"(o_rc),
              "r"(pv_range), "r"(p_tile_in), "r"(v_tile_in),
              "r"(*prev_out), "r"(0), "r"(2u)
            : "memory"
        );
    } else {
        asm volatile(
            HMX_LOAD_MPY_F16("%1", "%2", "%0")
            HMX_LOAD_MPY_DEEP_F16("%4", "%5", "%3")
            HMX_CVT_HF_ACC("%6")
            :
            : "r"(2047), "r"(d_diag), "r"(o_rc),
              "r"(pv_range), "r"(p_tile_in), "r"(v_tile_in),
              "r"(2u)
            : "memory"
        );
    }
    *prev_out = o_tile_out;
#else
    (void) prev_out;
    hmx_fa_o_update_tile_deep(d_diag, o_rc, p_tile_in, v_tile_in, o_tile_out, pv_range);
#endif
}

static inline void hmx_fa_o_update_tile_pipe_masked(
    const __fp16 * d_diag,
    const __fp16 * o_rc,
    const __fp16 * p_tile_in,
    const __fp16 * v_tile_in,
    __fp16 *       o_tile_out,
    size_t         n_col_tiles,
    uint32_t       cmask,
    __fp16 **      prev_out
) {
    const uint32_t c_lo    = (uint32_t) __builtin_ctz(cmask);
    const uint32_t shifted = cmask >> c_lo;
    if ((shifted & (shifted + 1u)) == 0u) {
        const uint32_t n_run = 32u - (uint32_t) __builtin_clz(shifted);
        hmx_fa_o_update_tile_pipe_deep(
            d_diag, o_rc,
            p_tile_in + (size_t) c_lo * HMX_FP16_TILE_N_ELMS,
            v_tile_in + (size_t) c_lo * HMX_FP16_TILE_N_ELMS,
            o_tile_out, n_run * HMX_FP16_TILE_SIZE - 1u, prev_out);
        return;
    }
    asm volatile(
        HMX_LOAD_MPY_F16("%1", "%2", "%0")
        :
        : "r"(2047), "r"(d_diag), "r"(o_rc)
    );
    for (size_t k = 0; k < n_col_tiles; ++k) {
        if (cmask & (1u << k)) {
            asm volatile(
                HMX_LOAD_MPY_F16("%1", "%2", "%0")
                :
                : "r"(2047), "r"(p_tile_in), "r"(v_tile_in)
            );
        }
        p_tile_in += HMX_FP16_TILE_N_ELMS;
        v_tile_in += HMX_FP16_TILE_N_ELMS;
    }
    hmx_fa_pipe_commit(o_tile_out, prev_out);
}

static inline void hmx_fa_o_update_tile_first_pipe_deep(
    const __fp16 * p_tile_in,
    const __fp16 * v_tile_in,
    __fp16 *       o_tile_out,
    uint32_t       pv_range,
    __fp16 **      prev_out
) {
#if __HVX_ARCH__ >= 73
    if (*prev_out) {
        asm volatile(
            HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0")
            HMX_STORE_CVT_SM("%3", "%4")
            HMX_CVT_HF_ACC("%5")
            :
            : "r"(pv_range), "r"(p_tile_in), "r"(v_tile_in),
              "r"(*prev_out), "r"(0), "r"(2u)
            : "memory"
        );
    } else {
        asm volatile(
            HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0")
            HMX_CVT_HF_ACC("%3")
            :
            : "r"(pv_range), "r"(p_tile_in), "r"(v_tile_in),
              "r"(2u)
            : "memory"
        );
    }
    *prev_out = o_tile_out;
#else
    (void) prev_out;
    hmx_fa_o_update_tile_first_deep(p_tile_in, v_tile_in, o_tile_out, pv_range);
#endif
}

static inline void hmx_fa_o_update_tile_first_pipe(
    const __fp16 * p_tile_in,
    const __fp16 * v_tile_in,
    __fp16 *       o_tile_out,
    size_t         n_col_tiles,
    __fp16 **      prev_out
) {
    for (size_t k = 0; k < n_col_tiles; ++k) {
        asm volatile(
            HMX_LOAD_MPY_F16("%1", "%2", "%0")
            :
            : "r"(2047), "r"(p_tile_in), "r"(v_tile_in)
        );
        p_tile_in += HMX_FP16_TILE_N_ELMS;
        v_tile_in += HMX_FP16_TILE_N_ELMS;
    }
    hmx_fa_pipe_commit(o_tile_out, prev_out);
}

static inline void hmx_fa_o_update_tile_first_pipe_masked(
    const __fp16 * p_tile_in,
    const __fp16 * v_tile_in,
    __fp16 *       o_tile_out,
    size_t         n_col_tiles,
    uint32_t       cmask,
    __fp16 **      prev_out
) {
    const uint32_t c_lo    = (uint32_t) __builtin_ctz(cmask);
    const uint32_t shifted = cmask >> c_lo;
    if ((shifted & (shifted + 1u)) == 0u) {
        const uint32_t n_run = 32u - (uint32_t) __builtin_clz(shifted);
        hmx_fa_o_update_tile_first_pipe_deep(
            p_tile_in + (size_t) c_lo * HMX_FP16_TILE_N_ELMS,
            v_tile_in + (size_t) c_lo * HMX_FP16_TILE_N_ELMS,
            o_tile_out, n_run * HMX_FP16_TILE_SIZE - 1u, prev_out);
        return;
    }
    for (size_t k = 0; k < n_col_tiles; ++k) {
        if (cmask & (1u << k)) {
            asm volatile(
                HMX_LOAD_MPY_F16("%1", "%2", "%0")
                :
                : "r"(2047), "r"(p_tile_in), "r"(v_tile_in)
            );
        }
        p_tile_in += HMX_FP16_TILE_N_ELMS;
        v_tile_in += HMX_FP16_TILE_N_ELMS;
    }
    hmx_fa_pipe_commit(o_tile_out, prev_out);
}

static inline void hmx_fa_o_norm_tile(
    const __fp16 * d_diag,
    const __fp16 * o_rc,
    __fp16 *       o_out
) {
    asm volatile(
        HMX_LOAD_MPY_F16("%1", "%2", "%0")
        :
        : "r"(2047), "r"(d_diag), "r"(o_rc)
    );
    asm volatile(
        HMX_STORE_AFTER_F16("%0", "%1")
        :
        : "r"(o_out), "r"(0)
        : "memory"
    );
}

// Split Q-prep row loops into full pairs, optional odd tail, and zero pad; avoid per-row fastdiv.
static inline size_t hmx_fa_q_prep_full_end(size_t start, size_t end, size_t g_rows_end) {
    const size_t valid_end = (g_rows_end < end) ? g_rows_end : end;
    if (valid_end <= start) {
        return start;
    }
    return start + ((valid_end - start) & ~(size_t) 1u);
}

static inline void hmx_fa_q_prep_fp32_d2(
    __fp16 * restrict vtcm_q_tiles, const uint8_t * restrict temp_q_vtcm,
    size_t start, size_t end, size_t g_rows_end,
    size_t DK, size_t G, size_t n_rows_q,
    const struct fastdiv_values * div_G, bool q_transposed
) {
    const size_t row_bytes = DK * sizeof(float);
    const size_t full_end  = hmx_fa_q_prep_full_end(start, end, g_rows_end);
    size_t       r         = start;

    if (!q_transposed) {
        const uint8_t * restrict p_in = temp_q_vtcm + r * row_bytes;
        for (; r < full_end; r += 2) {
            const size_t       r0       = r / HMX_FP16_TILE_N_ROWS;
            const size_t       r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
            __fp16 *           out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;
            const HVX_Vector * pv_in0   = (const HVX_Vector *) p_in;
            const HVX_Vector * pv_in1   = (const HVX_Vector *) (p_in + row_bytes);
            p_in += 2 * row_bytes;

            ((HVX_Vector *) (out_base + 0 * HMX_FP16_TILE_N_ELMS))[r1_half] = hvx_vec_f32_to_f16_shuff(pv_in0[0], pv_in1[0]);
            ((HVX_Vector *) (out_base + 1 * HMX_FP16_TILE_N_ELMS))[r1_half] = hvx_vec_f32_to_f16_shuff(pv_in0[1], pv_in1[1]);
        }
        if (r < end && r < g_rows_end) {
            const size_t       r0       = r / HMX_FP16_TILE_N_ROWS;
            const size_t       r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
            __fp16 *           out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;
            const HVX_Vector * pv_in0   = (const HVX_Vector *) p_in;
            const HVX_Vector * pv_in1   = (r + 1 < g_rows_end) ? (const HVX_Vector *) (p_in + row_bytes) : NULL;
            const HVX_Vector   zero     = Q6_V_vzero();

            ((HVX_Vector *) (out_base + 0 * HMX_FP16_TILE_N_ELMS))[r1_half] = hvx_vec_f32_to_f16_shuff(pv_in0[0], pv_in1 ? pv_in1[0] : zero);
            ((HVX_Vector *) (out_base + 1 * HMX_FP16_TILE_N_ELMS))[r1_half] = hvx_vec_f32_to_f16_shuff(pv_in0[1], pv_in1 ? pv_in1[1] : zero);
            r += 2;
        }
    } else {
        size_t q_idx = (r < g_rows_end) ? fastdiv(r, div_G) : 0;
        size_t h_idx = (r < g_rows_end) ? (r - q_idx * G) : 0;
        for (; r < full_end; r += 2) {
            const size_t r0       = r / HMX_FP16_TILE_N_ROWS;
            const size_t r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
            __fp16 *     out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;

            const size_t offset0 = h_idx * n_rows_q + q_idx;
            if (++h_idx == G) { h_idx = 0; ++q_idx; }
            const size_t offset1 = h_idx * n_rows_q + q_idx;
            if (++h_idx == G) { h_idx = 0; ++q_idx; }

            const HVX_Vector * pv_in0 = (const HVX_Vector *) (temp_q_vtcm + offset0 * row_bytes);
            const HVX_Vector * pv_in1 = (const HVX_Vector *) (temp_q_vtcm + offset1 * row_bytes);

            ((HVX_Vector *) (out_base + 0 * HMX_FP16_TILE_N_ELMS))[r1_half] = hvx_vec_f32_to_f16_shuff(pv_in0[0], pv_in1[0]);
            ((HVX_Vector *) (out_base + 1 * HMX_FP16_TILE_N_ELMS))[r1_half] = hvx_vec_f32_to_f16_shuff(pv_in0[1], pv_in1[1]);
        }
        if (r < end && r < g_rows_end) {
            const size_t r0       = r / HMX_FP16_TILE_N_ROWS;
            const size_t r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
            __fp16 *     out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;

            const size_t offset0 = h_idx * n_rows_q + q_idx;
            if (++h_idx == G) { h_idx = 0; ++q_idx; }
            const size_t offset1 = h_idx * n_rows_q + q_idx;

            const HVX_Vector * pv_in0 = (const HVX_Vector *) (temp_q_vtcm + offset0 * row_bytes);
            const HVX_Vector * pv_in1 = (r + 1 < g_rows_end) ? (const HVX_Vector *) (temp_q_vtcm + offset1 * row_bytes) : NULL;
            const HVX_Vector   zero   = Q6_V_vzero();

            ((HVX_Vector *) (out_base + 0 * HMX_FP16_TILE_N_ELMS))[r1_half] = hvx_vec_f32_to_f16_shuff(pv_in0[0], pv_in1 ? pv_in1[0] : zero);
            ((HVX_Vector *) (out_base + 1 * HMX_FP16_TILE_N_ELMS))[r1_half] = hvx_vec_f32_to_f16_shuff(pv_in0[1], pv_in1 ? pv_in1[1] : zero);
            r += 2;
        }
    }

    const HVX_Vector zero = Q6_V_vzero();
    for (; r < end; r += 2) {
        const size_t r0       = r / HMX_FP16_TILE_N_ROWS;
        const size_t r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
        __fp16 *     out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;
        ((HVX_Vector *) (out_base + 0 * HMX_FP16_TILE_N_ELMS))[r1_half] = zero;
        ((HVX_Vector *) (out_base + 1 * HMX_FP16_TILE_N_ELMS))[r1_half] = zero;
    }
}

static inline void hmx_fa_q_prep_fp32_d4(
    __fp16 * restrict vtcm_q_tiles, const uint8_t * restrict temp_q_vtcm,
    size_t start, size_t end, size_t g_rows_end,
    size_t DK, size_t G, size_t n_rows_q,
    const struct fastdiv_values * div_G, bool q_transposed
) {
    const size_t row_bytes = DK * sizeof(float);
    const size_t full_end  = hmx_fa_q_prep_full_end(start, end, g_rows_end);
    size_t       r         = start;

    if (!q_transposed) {
        const uint8_t * restrict p_in = temp_q_vtcm + r * row_bytes;
        for (; r < full_end; r += 2) {
            const size_t       r0       = r / HMX_FP16_TILE_N_ROWS;
            const size_t       r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
            __fp16 *           out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;
            const HVX_Vector * pv_in0   = (const HVX_Vector *) p_in;
            const HVX_Vector * pv_in1   = (const HVX_Vector *) (p_in + row_bytes);
            p_in += 2 * row_bytes;

            ((HVX_Vector *) (out_base + 0 * HMX_FP16_TILE_N_ELMS))[r1_half] = hvx_vec_f32_to_f16_shuff(pv_in0[0], pv_in1[0]);
            ((HVX_Vector *) (out_base + 1 * HMX_FP16_TILE_N_ELMS))[r1_half] = hvx_vec_f32_to_f16_shuff(pv_in0[1], pv_in1[1]);
            ((HVX_Vector *) (out_base + 2 * HMX_FP16_TILE_N_ELMS))[r1_half] = hvx_vec_f32_to_f16_shuff(pv_in0[2], pv_in1[2]);
            ((HVX_Vector *) (out_base + 3 * HMX_FP16_TILE_N_ELMS))[r1_half] = hvx_vec_f32_to_f16_shuff(pv_in0[3], pv_in1[3]);
        }
        if (r < end && r < g_rows_end) {
            const size_t       r0       = r / HMX_FP16_TILE_N_ROWS;
            const size_t       r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
            __fp16 *           out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;
            const HVX_Vector * pv_in0   = (const HVX_Vector *) p_in;
            const HVX_Vector * pv_in1   = (r + 1 < g_rows_end) ? (const HVX_Vector *) (p_in + row_bytes) : NULL;
            const HVX_Vector   zero     = Q6_V_vzero();
            for (uint32_t d = 0; d < 4; ++d) {
                ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS))[r1_half] = hvx_vec_f32_to_f16_shuff(pv_in0[d], pv_in1 ? pv_in1[d] : zero);
            }
            r += 2;
        }
    } else {
        size_t q_idx = (r < g_rows_end) ? fastdiv(r, div_G) : 0;
        size_t h_idx = (r < g_rows_end) ? (r - q_idx * G) : 0;
        for (; r < full_end; r += 2) {
            const size_t r0       = r / HMX_FP16_TILE_N_ROWS;
            const size_t r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
            __fp16 *     out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;

            const size_t offset0 = h_idx * n_rows_q + q_idx;
            if (++h_idx == G) { h_idx = 0; ++q_idx; }
            const size_t offset1 = h_idx * n_rows_q + q_idx;
            if (++h_idx == G) { h_idx = 0; ++q_idx; }

            const HVX_Vector * pv_in0 = (const HVX_Vector *) (temp_q_vtcm + offset0 * row_bytes);
            const HVX_Vector * pv_in1 = (const HVX_Vector *) (temp_q_vtcm + offset1 * row_bytes);

            ((HVX_Vector *) (out_base + 0 * HMX_FP16_TILE_N_ELMS))[r1_half] = hvx_vec_f32_to_f16_shuff(pv_in0[0], pv_in1[0]);
            ((HVX_Vector *) (out_base + 1 * HMX_FP16_TILE_N_ELMS))[r1_half] = hvx_vec_f32_to_f16_shuff(pv_in0[1], pv_in1[1]);
            ((HVX_Vector *) (out_base + 2 * HMX_FP16_TILE_N_ELMS))[r1_half] = hvx_vec_f32_to_f16_shuff(pv_in0[2], pv_in1[2]);
            ((HVX_Vector *) (out_base + 3 * HMX_FP16_TILE_N_ELMS))[r1_half] = hvx_vec_f32_to_f16_shuff(pv_in0[3], pv_in1[3]);
        }
        if (r < end && r < g_rows_end) {
            const size_t r0       = r / HMX_FP16_TILE_N_ROWS;
            const size_t r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
            __fp16 *     out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;

            const size_t offset0 = h_idx * n_rows_q + q_idx;
            if (++h_idx == G) { h_idx = 0; ++q_idx; }
            const size_t offset1 = h_idx * n_rows_q + q_idx;

            const HVX_Vector * pv_in0 = (const HVX_Vector *) (temp_q_vtcm + offset0 * row_bytes);
            const HVX_Vector * pv_in1 = (r + 1 < g_rows_end) ? (const HVX_Vector *) (temp_q_vtcm + offset1 * row_bytes) : NULL;
            const HVX_Vector   zero   = Q6_V_vzero();
            for (uint32_t d = 0; d < 4; ++d) {
                ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS))[r1_half] = hvx_vec_f32_to_f16_shuff(pv_in0[d], pv_in1 ? pv_in1[d] : zero);
            }
            r += 2;
        }
    }

    const HVX_Vector zero = Q6_V_vzero();
    for (; r < end; r += 2) {
        const size_t r0       = r / HMX_FP16_TILE_N_ROWS;
        const size_t r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
        __fp16 *     out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;
        for (uint32_t d = 0; d < 4; ++d) {
            ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS))[r1_half] = zero;
        }
    }
}

static inline void hmx_fa_q_prep_fp32(
    __fp16 * restrict vtcm_q_tiles, const uint8_t * restrict temp_q_vtcm,
    size_t start, size_t end, size_t g_rows_end,
    size_t DK, size_t G, size_t n_rows_q,
    const struct fastdiv_values * div_G, uint32_t d_limit, bool q_transposed
) {
    const size_t row_bytes = DK * sizeof(float);
    const size_t full_end  = hmx_fa_q_prep_full_end(start, end, g_rows_end);
    size_t       r         = start;

    if (!q_transposed) {
        const uint8_t * restrict p_in = temp_q_vtcm + r * row_bytes;
        for (; r < full_end; r += 2) {
            const size_t       r0       = r / HMX_FP16_TILE_N_ROWS;
            const size_t       r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
            __fp16 *           out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;
            const HVX_Vector * pv_in0   = (const HVX_Vector *) p_in;
            const HVX_Vector * pv_in1   = (const HVX_Vector *) (p_in + row_bytes);
            p_in += 2 * row_bytes;

            for (uint32_t d = 0; d < d_limit; ++d) {
                ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS))[r1_half] = hvx_vec_f32_to_f16_shuff(pv_in0[d], pv_in1[d]);
            }
        }
        if (r < end && r < g_rows_end) {
            const size_t       r0       = r / HMX_FP16_TILE_N_ROWS;
            const size_t       r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
            __fp16 *           out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;
            const HVX_Vector * pv_in0   = (const HVX_Vector *) p_in;
            const HVX_Vector * pv_in1   = (r + 1 < g_rows_end) ? (const HVX_Vector *) (p_in + row_bytes) : NULL;
            const HVX_Vector   zero     = Q6_V_vzero();
            for (uint32_t d = 0; d < d_limit; ++d) {
                ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS))[r1_half] = hvx_vec_f32_to_f16_shuff(pv_in0[d], pv_in1 ? pv_in1[d] : zero);
            }
            r += 2;
        }
    } else {
        size_t q_idx = (r < g_rows_end) ? fastdiv(r, div_G) : 0;
        size_t h_idx = (r < g_rows_end) ? (r - q_idx * G) : 0;
        for (; r < full_end; r += 2) {
            const size_t r0       = r / HMX_FP16_TILE_N_ROWS;
            const size_t r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
            __fp16 *     out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;

            const size_t offset0 = h_idx * n_rows_q + q_idx;
            if (++h_idx == G) { h_idx = 0; ++q_idx; }
            const size_t offset1 = h_idx * n_rows_q + q_idx;
            if (++h_idx == G) { h_idx = 0; ++q_idx; }

            const HVX_Vector * pv_in0 = (const HVX_Vector *) (temp_q_vtcm + offset0 * row_bytes);
            const HVX_Vector * pv_in1 = (const HVX_Vector *) (temp_q_vtcm + offset1 * row_bytes);

            for (uint32_t d = 0; d < d_limit; ++d) {
                ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS))[r1_half] = hvx_vec_f32_to_f16_shuff(pv_in0[d], pv_in1[d]);
            }
        }
        if (r < end && r < g_rows_end) {
            const size_t r0       = r / HMX_FP16_TILE_N_ROWS;
            const size_t r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
            __fp16 *     out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;

            const size_t offset0 = h_idx * n_rows_q + q_idx;
            if (++h_idx == G) { h_idx = 0; ++q_idx; }
            const size_t offset1 = h_idx * n_rows_q + q_idx;

            const HVX_Vector * pv_in0 = (const HVX_Vector *) (temp_q_vtcm + offset0 * row_bytes);
            const HVX_Vector * pv_in1 = (r + 1 < g_rows_end) ? (const HVX_Vector *) (temp_q_vtcm + offset1 * row_bytes) : NULL;
            const HVX_Vector   zero   = Q6_V_vzero();
            for (uint32_t d = 0; d < d_limit; ++d) {
                ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS))[r1_half] = hvx_vec_f32_to_f16_shuff(pv_in0[d], pv_in1 ? pv_in1[d] : zero);
            }
            r += 2;
        }
    }

    const HVX_Vector zero = Q6_V_vzero();
    for (; r < end; r += 2) {
        const size_t r0       = r / HMX_FP16_TILE_N_ROWS;
        const size_t r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
        __fp16 *     out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;
        for (uint32_t d = 0; d < d_limit; ++d) {
            ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS))[r1_half] = zero;
        }
    }
}

static inline void hmx_fa_q_prep_fp16_d1(
    __fp16 * restrict vtcm_q_tiles, const uint8_t * restrict temp_q_vtcm,
    size_t start, size_t end, size_t g_rows_end,
    size_t DK, size_t G, size_t n_rows_q,
    const struct fastdiv_values * div_G, bool q_transposed
) {
    const size_t row_bytes = DK * sizeof(__fp16);
    const size_t full_end  = hmx_fa_q_prep_full_end(start, end, g_rows_end);
    size_t       r         = start;

    if (!q_transposed) {
        const uint8_t * restrict p_in = temp_q_vtcm + r * row_bytes;
        for (; r < full_end; r += 2) {
            const size_t       r0       = r / HMX_FP16_TILE_N_ROWS;
            const size_t       r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
            __fp16 *           out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;
            const HVX_Vector * pv_in0   = (const HVX_Vector *) p_in;
            const HVX_Vector * pv_in1   = (const HVX_Vector *) (p_in + row_bytes);
            p_in += 2 * row_bytes;

            HVX_VectorPair vp = Q6_W_vshuff_VVR(pv_in1[0], pv_in0[0], -2);
            HVX_Vector *   o0 = ((HVX_Vector *) out_base) + r1_half;
            o0[0]  = Q6_V_lo_W(vp);
            o0[16] = Q6_V_hi_W(vp);
        }
        if (r < end && r < g_rows_end) {
            const size_t       r0       = r / HMX_FP16_TILE_N_ROWS;
            const size_t       r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
            __fp16 *           out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;
            const HVX_Vector * pv_in0   = (const HVX_Vector *) p_in;
            const HVX_Vector * pv_in1   = (r + 1 < g_rows_end) ? (const HVX_Vector *) (p_in + row_bytes) : NULL;
            HVX_VectorPair     vp       = Q6_W_vshuff_VVR(pv_in1 ? pv_in1[0] : Q6_V_vzero(), pv_in0[0], -2);
            HVX_Vector *       o0       = ((HVX_Vector *) out_base) + r1_half;
            o0[0]  = Q6_V_lo_W(vp);
            o0[16] = Q6_V_hi_W(vp);
            r += 2;
        }
    } else {
        size_t q_idx = (r < g_rows_end) ? fastdiv(r, div_G) : 0;
        size_t h_idx = (r < g_rows_end) ? (r - q_idx * G) : 0;
        for (; r < full_end; r += 2) {
            const size_t r0       = r / HMX_FP16_TILE_N_ROWS;
            const size_t r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
            __fp16 *     out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;

            const size_t offset0 = h_idx * n_rows_q + q_idx;
            if (++h_idx == G) { h_idx = 0; ++q_idx; }
            const size_t offset1 = h_idx * n_rows_q + q_idx;
            if (++h_idx == G) { h_idx = 0; ++q_idx; }

            const HVX_Vector * pv_in0 = (const HVX_Vector *) (temp_q_vtcm + offset0 * row_bytes);
            const HVX_Vector * pv_in1 = (const HVX_Vector *) (temp_q_vtcm + offset1 * row_bytes);

            HVX_VectorPair vp = Q6_W_vshuff_VVR(pv_in1[0], pv_in0[0], -2);
            HVX_Vector *   o0 = ((HVX_Vector *) out_base) + r1_half;
            o0[0]  = Q6_V_lo_W(vp);
            o0[16] = Q6_V_hi_W(vp);
        }
        if (r < end && r < g_rows_end) {
            const size_t r0       = r / HMX_FP16_TILE_N_ROWS;
            const size_t r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
            __fp16 *     out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;

            const size_t offset0 = h_idx * n_rows_q + q_idx;
            if (++h_idx == G) { h_idx = 0; ++q_idx; }
            const size_t offset1 = h_idx * n_rows_q + q_idx;

            const HVX_Vector * pv_in0 = (const HVX_Vector *) (temp_q_vtcm + offset0 * row_bytes);
            const HVX_Vector * pv_in1 = (r + 1 < g_rows_end) ? (const HVX_Vector *) (temp_q_vtcm + offset1 * row_bytes) : NULL;
            HVX_VectorPair     vp     = Q6_W_vshuff_VVR(pv_in1 ? pv_in1[0] : Q6_V_vzero(), pv_in0[0], -2);
            HVX_Vector *       o0     = ((HVX_Vector *) out_base) + r1_half;
            o0[0]  = Q6_V_lo_W(vp);
            o0[16] = Q6_V_hi_W(vp);
            r += 2;
        }
    }

    const HVX_Vector zero = Q6_V_vzero();
    for (; r < end; r += 2) {
        const size_t r0       = r / HMX_FP16_TILE_N_ROWS;
        const size_t r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
        __fp16 *     out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;
        HVX_Vector * o0       = ((HVX_Vector *) out_base) + r1_half;
        o0[0]  = zero;
        o0[16] = zero;
    }
}

static inline void hmx_fa_q_prep_fp16_d2(
    __fp16 * restrict vtcm_q_tiles, const uint8_t * restrict temp_q_vtcm,
    size_t start, size_t end, size_t g_rows_end,
    size_t DK, size_t G, size_t n_rows_q,
    const struct fastdiv_values * div_G, bool q_transposed
) {
    const size_t row_bytes = DK * sizeof(__fp16);
    const size_t full_end  = hmx_fa_q_prep_full_end(start, end, g_rows_end);
    size_t       r         = start;

    if (!q_transposed) {
        const uint8_t * restrict p_in = temp_q_vtcm + r * row_bytes;
        for (; r < full_end; r += 2) {
            const size_t       r0       = r / HMX_FP16_TILE_N_ROWS;
            const size_t       r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
            __fp16 *           out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;
            const HVX_Vector * pv_in0   = (const HVX_Vector *) p_in;
            const HVX_Vector * pv_in1   = (const HVX_Vector *) (p_in + row_bytes);
            p_in += 2 * row_bytes;

            HVX_VectorPair vp0 = Q6_W_vshuff_VVR(pv_in1[0], pv_in0[0], -2);
            HVX_Vector *   o0  = ((HVX_Vector *) (out_base + 0 * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
            o0[0]  = Q6_V_lo_W(vp0);
            o0[16] = Q6_V_hi_W(vp0);

            HVX_VectorPair vp1 = Q6_W_vshuff_VVR(pv_in1[1], pv_in0[1], -2);
            HVX_Vector *   o1  = ((HVX_Vector *) (out_base + 1 * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
            o1[0]  = Q6_V_lo_W(vp1);
            o1[16] = Q6_V_hi_W(vp1);
        }
        if (r < end && r < g_rows_end) {
            const size_t       r0       = r / HMX_FP16_TILE_N_ROWS;
            const size_t       r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
            __fp16 *           out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;
            const HVX_Vector * pv_in0   = (const HVX_Vector *) p_in;
            const HVX_Vector * pv_in1   = (r + 1 < g_rows_end) ? (const HVX_Vector *) (p_in + row_bytes) : NULL;
            const HVX_Vector   zero     = Q6_V_vzero();
            for (uint32_t d = 0; d < 2; ++d) {
                HVX_VectorPair vp = Q6_W_vshuff_VVR(pv_in1 ? pv_in1[d] : zero, pv_in0[d], -2);
                HVX_Vector *   o  = ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
                o[0]  = Q6_V_lo_W(vp);
                o[16] = Q6_V_hi_W(vp);
            }
            r += 2;
        }
    } else {
        size_t q_idx = (r < g_rows_end) ? fastdiv(r, div_G) : 0;
        size_t h_idx = (r < g_rows_end) ? (r - q_idx * G) : 0;
        for (; r < full_end; r += 2) {
            const size_t r0       = r / HMX_FP16_TILE_N_ROWS;
            const size_t r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
            __fp16 *     out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;

            const size_t offset0 = h_idx * n_rows_q + q_idx;
            if (++h_idx == G) { h_idx = 0; ++q_idx; }
            const size_t offset1 = h_idx * n_rows_q + q_idx;
            if (++h_idx == G) { h_idx = 0; ++q_idx; }

            const HVX_Vector * pv_in0 = (const HVX_Vector *) (temp_q_vtcm + offset0 * row_bytes);
            const HVX_Vector * pv_in1 = (const HVX_Vector *) (temp_q_vtcm + offset1 * row_bytes);

            HVX_VectorPair vp0 = Q6_W_vshuff_VVR(pv_in1[0], pv_in0[0], -2);
            HVX_Vector *   o0  = ((HVX_Vector *) (out_base + 0 * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
            o0[0]  = Q6_V_lo_W(vp0);
            o0[16] = Q6_V_hi_W(vp0);

            HVX_VectorPair vp1 = Q6_W_vshuff_VVR(pv_in1[1], pv_in0[1], -2);
            HVX_Vector *   o1  = ((HVX_Vector *) (out_base + 1 * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
            o1[0]  = Q6_V_lo_W(vp1);
            o1[16] = Q6_V_hi_W(vp1);
        }
        if (r < end && r < g_rows_end) {
            const size_t r0       = r / HMX_FP16_TILE_N_ROWS;
            const size_t r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
            __fp16 *     out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;

            const size_t offset0 = h_idx * n_rows_q + q_idx;
            if (++h_idx == G) { h_idx = 0; ++q_idx; }
            const size_t offset1 = h_idx * n_rows_q + q_idx;

            const HVX_Vector * pv_in0 = (const HVX_Vector *) (temp_q_vtcm + offset0 * row_bytes);
            const HVX_Vector * pv_in1 = (r + 1 < g_rows_end) ? (const HVX_Vector *) (temp_q_vtcm + offset1 * row_bytes) : NULL;
            const HVX_Vector   zero   = Q6_V_vzero();
            for (uint32_t d = 0; d < 2; ++d) {
                HVX_VectorPair vp = Q6_W_vshuff_VVR(pv_in1 ? pv_in1[d] : zero, pv_in0[d], -2);
                HVX_Vector *   o  = ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
                o[0]  = Q6_V_lo_W(vp);
                o[16] = Q6_V_hi_W(vp);
            }
            r += 2;
        }
    }

    const HVX_Vector zero = Q6_V_vzero();
    for (; r < end; r += 2) {
        const size_t r0       = r / HMX_FP16_TILE_N_ROWS;
        const size_t r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
        __fp16 *     out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;
        for (uint32_t d = 0; d < 2; ++d) {
            HVX_Vector * o = ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
            o[0]  = zero;
            o[16] = zero;
        }
    }
}

static inline void hmx_fa_q_prep_fp16(
    __fp16 * restrict vtcm_q_tiles, const uint8_t * restrict temp_q_vtcm,
    size_t start, size_t end, size_t g_rows_end,
    size_t DK, size_t G, size_t n_rows_q,
    const struct fastdiv_values * div_G, uint32_t d_limit, bool q_transposed
) {
    const size_t row_bytes = DK * sizeof(__fp16);
    const size_t full_end  = hmx_fa_q_prep_full_end(start, end, g_rows_end);
    size_t       r         = start;

    if (!q_transposed) {
        const uint8_t * restrict p_in = temp_q_vtcm + r * row_bytes;
        for (; r < full_end; r += 2) {
            const size_t       r0       = r / HMX_FP16_TILE_N_ROWS;
            const size_t       r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
            __fp16 *           out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;
            const HVX_Vector * pv_in0   = (const HVX_Vector *) p_in;
            const HVX_Vector * pv_in1   = (const HVX_Vector *) (p_in + row_bytes);
            p_in += 2 * row_bytes;

            for (uint32_t d = 0; d < d_limit; ++d) {
                HVX_VectorPair vp = Q6_W_vshuff_VVR(pv_in1[d], pv_in0[d], -2);
                HVX_Vector *   o  = ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
                o[0]  = Q6_V_lo_W(vp);
                o[16] = Q6_V_hi_W(vp);
            }
        }
        if (r < end && r < g_rows_end) {
            const size_t       r0       = r / HMX_FP16_TILE_N_ROWS;
            const size_t       r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
            __fp16 *           out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;
            const HVX_Vector * pv_in0   = (const HVX_Vector *) p_in;
            const HVX_Vector * pv_in1   = (r + 1 < g_rows_end) ? (const HVX_Vector *) (p_in + row_bytes) : NULL;
            const HVX_Vector   zero     = Q6_V_vzero();
            for (uint32_t d = 0; d < d_limit; ++d) {
                HVX_VectorPair vp = Q6_W_vshuff_VVR(pv_in1 ? pv_in1[d] : zero, pv_in0[d], -2);
                HVX_Vector *   o  = ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
                o[0]  = Q6_V_lo_W(vp);
                o[16] = Q6_V_hi_W(vp);
            }
            r += 2;
        }
    } else {
        size_t q_idx = (r < g_rows_end) ? fastdiv(r, div_G) : 0;
        size_t h_idx = (r < g_rows_end) ? (r - q_idx * G) : 0;
        for (; r < full_end; r += 2) {
            const size_t r0       = r / HMX_FP16_TILE_N_ROWS;
            const size_t r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
            __fp16 *     out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;

            const size_t offset0 = h_idx * n_rows_q + q_idx;
            if (++h_idx == G) { h_idx = 0; ++q_idx; }
            const size_t offset1 = h_idx * n_rows_q + q_idx;
            if (++h_idx == G) { h_idx = 0; ++q_idx; }

            const HVX_Vector * pv_in0 = (const HVX_Vector *) (temp_q_vtcm + offset0 * row_bytes);
            const HVX_Vector * pv_in1 = (const HVX_Vector *) (temp_q_vtcm + offset1 * row_bytes);

            for (uint32_t d = 0; d < d_limit; ++d) {
                HVX_VectorPair vp = Q6_W_vshuff_VVR(pv_in1[d], pv_in0[d], -2);
                HVX_Vector *   o  = ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
                o[0]  = Q6_V_lo_W(vp);
                o[16] = Q6_V_hi_W(vp);
            }
        }
        if (r < end && r < g_rows_end) {
            const size_t r0       = r / HMX_FP16_TILE_N_ROWS;
            const size_t r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
            __fp16 *     out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;

            const size_t offset0 = h_idx * n_rows_q + q_idx;
            if (++h_idx == G) { h_idx = 0; ++q_idx; }
            const size_t offset1 = h_idx * n_rows_q + q_idx;

            const HVX_Vector * pv_in0 = (const HVX_Vector *) (temp_q_vtcm + offset0 * row_bytes);
            const HVX_Vector * pv_in1 = (r + 1 < g_rows_end) ? (const HVX_Vector *) (temp_q_vtcm + offset1 * row_bytes) : NULL;
            const HVX_Vector   zero   = Q6_V_vzero();
            for (uint32_t d = 0; d < d_limit; ++d) {
                HVX_VectorPair vp = Q6_W_vshuff_VVR(pv_in1 ? pv_in1[d] : zero, pv_in0[d], -2);
                HVX_Vector *   o  = ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
                o[0]  = Q6_V_lo_W(vp);
                o[16] = Q6_V_hi_W(vp);
            }
            r += 2;
        }
    }

    const HVX_Vector zero = Q6_V_vzero();
    for (; r < end; r += 2) {
        const size_t r0       = r / HMX_FP16_TILE_N_ROWS;
        const size_t r1_half  = (r % HMX_FP16_TILE_N_ROWS) / 2;
        __fp16 *     out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * DK;
        for (uint32_t d = 0; d < d_limit; ++d) {
            HVX_Vector * o = ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS * 2)) + r1_half;
            o[0]  = zero;
            o[16] = zero;
        }
    }
}


// Head-dim-padded Q-prep (f32). Used when DK is not a multiple of 64.
static inline void hmx_fa_q_prep_fp32_pad(__fp16 *                      vtcm_q_tiles,
                                          const uint8_t *               temp_q_vtcm,
                                          size_t                        start,
                                          size_t                        end,
                                          size_t                        g_rows_end,
                                          size_t                        dk_in,
                                          size_t                        dk_out,
                                          size_t                        G,
                                          size_t                        n_rows_q,
                                          const struct fastdiv_values * div_G,
                                          bool                          q_transposed) {
    const uint32_t n_out_tiles = (uint32_t) (dk_out / 32);
    for (size_t r = start; r < end; r += 2) {
        size_t   r0       = r / HMX_FP16_TILE_N_ROWS;
        size_t   r1       = r % HMX_FP16_TILE_N_ROWS;
        __fp16 * out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * dk_out;

        if (r >= g_rows_end) {
            for (uint32_t d = 0; d < n_out_tiles; ++d) {
                ((HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS))[r1 / 2] = Q6_V_vzero();
            }
            continue;
        }

        const size_t q_idx0 = fastdiv(r + 0, div_G);
        const size_t h_idx0 = fastmodulo(r + 0, G, div_G);
        const size_t q_idx1 = fastdiv(r + 1, div_G);
        const size_t h_idx1 = fastmodulo(r + 1, G, div_G);

        const size_t offset0 = q_transposed ? (h_idx0 * n_rows_q + q_idx0) : (q_idx0 * G + h_idx0);
        const size_t offset1 = q_transposed ? (h_idx1 * n_rows_q + q_idx1) : (q_idx1 * G + h_idx1);

        const HVX_UVector * pv_in0 = (const HVX_UVector *) (temp_q_vtcm + offset0 * dk_in * sizeof(float));
        const HVX_UVector * pv_in1 = (r + 1 < g_rows_end) ? (const HVX_UVector *) (temp_q_vtcm + offset1 * dk_in * sizeof(float)) : NULL;

        for (uint32_t d = 0; d < n_out_tiles; ++d) {
            HVX_Vector * out_tile   = (HVX_Vector *) (out_base + d * HMX_FP16_TILE_N_ELMS);
            const size_t base_lane  = (size_t) d * 32;
            const size_t real_lanes = (base_lane < dk_in) ? hex_smin(32, dk_in - base_lane) : 0;

            if (real_lanes == 0) {
                out_tile[r1 / 2] = Q6_V_vzero();
                continue;
            }

            HVX_Vector v0 = pv_in0[d];
            HVX_Vector v1 = pv_in1 ? pv_in1[d] : Q6_V_vzero();
            if (real_lanes < 32) {
                // Straddle tile: keep the first real_lanes floats, zero the padded tail so
                // the packed f16 lanes beyond DK are zero.
                const HVX_VectorPred keep = Q6_Q_vsetq_R((uint32_t) (real_lanes * sizeof(float)));
                v0                        = Q6_V_vmux_QVV(keep, v0, Q6_V_vzero());
                v1                        = Q6_V_vmux_QVV(keep, v1, Q6_V_vzero());
            }
            out_tile[r1 / 2] = hvx_vec_f32_to_f16_shuff(v0, v1);
        }
    }
}

// Head-dim-padded Q-prep (f16). Used when DK is not a multiple of 64.
static inline void hmx_fa_q_prep_fp16_pad(__fp16 *                      vtcm_q_tiles,
                                          const uint8_t *               temp_q_vtcm,
                                          size_t                        start,
                                          size_t                        end,
                                          size_t                        g_rows_end,
                                          size_t                        dk_in,
                                          size_t                        dk_out,
                                          size_t                        G,
                                          size_t                        n_rows_q,
                                          const struct fastdiv_values * div_G,
                                          bool                          q_transposed) {
    const uint32_t n_out_pairs = (uint32_t) (dk_out / 64);
    for (size_t r = start; r < end; r += 2) {
        size_t   r0       = r / HMX_FP16_TILE_N_ROWS;
        size_t   r1       = r % HMX_FP16_TILE_N_ROWS;
        __fp16 * out_base = vtcm_q_tiles + r0 * HMX_FP16_TILE_N_ROWS * dk_out;

        if (r >= g_rows_end) {
            for (uint32_t d = 0; d < n_out_pairs; ++d) {
                __fp16 *     out_dtile = out_base + d * HMX_FP16_TILE_N_ELMS * 2;
                HVX_Vector * pv_out0   = ((HVX_Vector *) out_dtile) + r1 / 2;
                HVX_Vector * pv_out1   = pv_out0 + 16;
                *pv_out0               = Q6_V_vzero();
                *pv_out1               = Q6_V_vzero();
            }
            continue;
        }

        const size_t q_idx0 = fastdiv(r + 0, div_G);
        const size_t h_idx0 = fastmodulo(r + 0, G, div_G);
        const size_t q_idx1 = fastdiv(r + 1, div_G);
        const size_t h_idx1 = fastmodulo(r + 1, G, div_G);

        const size_t offset0 = q_transposed ? (h_idx0 * n_rows_q + q_idx0) : (q_idx0 * G + h_idx0);
        const size_t offset1 = q_transposed ? (h_idx1 * n_rows_q + q_idx1) : (q_idx1 * G + h_idx1);

        const HVX_UVector * pv_in0 = (const HVX_UVector *) (temp_q_vtcm + offset0 * dk_in * sizeof(__fp16));
        const HVX_UVector * pv_in1 = (r + 1 < g_rows_end) ? (const HVX_UVector *) (temp_q_vtcm + offset1 * dk_in * sizeof(__fp16)) : NULL;

        for (uint32_t d = 0; d < n_out_pairs; ++d) {
            __fp16 *     out_dtile = out_base + d * HMX_FP16_TILE_N_ELMS * 2;
            HVX_Vector * pv_out0   = ((HVX_Vector *) out_dtile) + r1 / 2;
            HVX_Vector * pv_out1   = pv_out0 + 16;

            const size_t base_lane  = (size_t) d * 64;
            const size_t real_lanes = (base_lane < dk_in) ? hex_smin(64, dk_in - base_lane) : 0;

            if (real_lanes == 0) {
                *pv_out0 = Q6_V_vzero();
                *pv_out1 = Q6_V_vzero();
                continue;
            }

            HVX_Vector v0 = pv_in0[d];
            HVX_Vector v1 = pv_in1 ? pv_in1[d] : Q6_V_vzero();
            if (real_lanes < 64) {
                const HVX_VectorPred keep = Q6_Q_vsetq_R((uint32_t) (real_lanes * sizeof(__fp16)));
                v0                        = Q6_V_vmux_QVV(keep, v0, Q6_V_vzero());
                v1                        = Q6_V_vmux_QVV(keep, v1, Q6_V_vzero());
            }
            HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);
            *pv_out0          = Q6_V_lo_W(vp);
            *pv_out1          = Q6_V_hi_W(vp);
        }
    }
}

#endif /* HMX_FA_KERNELS_H */
