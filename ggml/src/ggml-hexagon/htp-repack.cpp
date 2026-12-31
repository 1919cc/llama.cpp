#include "htp-repack.h"

#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ggml-impl.h"
#include "ggml-quants.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#    include <arm_neon.h>
#endif

// 5th-bit plane of one row (qh bit k = quant k), 4-K-grouped layout matching wb planes
static inline void pack_q5_plane(uint8_t * plane, int row, uint32_t qh) {
    for (int j = 0; j < 4; j++) {
        uint32_t v = 0;
        for (int g = 0; g < 8; g++) {
            v |= ((qh >> (4 * g + j)) & 1u) << g;
        }
        plane[row * 4 + j] = (uint8_t) v;
    }
}

static inline uint32_t unpack_q5_plane(const uint8_t * plane, int row) {
    uint32_t qh = 0;
    for (int j = 0; j < 4; j++) {
        const uint32_t v = plane[row * 4 + j];
        for (int g = 0; g < 8; g++) {
            qh |= ((v >> g) & 1u) << (4 * g + j);
        }
    }
    return qh;
}

#if defined(__ARM_NEON) || defined(__aarch64__)
static inline void repack_store_u32(uint8_t * dst, uint32_t v) {
    memcpy(dst, &v, sizeof(v));
}

static inline void repack_neon_4bit_wb_row(const uint8_t * qs, uint8_t * tile_dst, int row) {
    const uint32x4_t   w    = vreinterpretq_u32_u8(vld1q_u8(qs));
    const uint32x2x2_t u    = vuzp_u32(vget_low_u32(w), vget_high_u32(w));
    const uint8x8_t    even = vreinterpret_u8_u32(u.val[0]);
    const uint8x8_t    odd  = vreinterpret_u8_u32(u.val[1]);
    const uint32x2_t   lo   = vreinterpret_u32_u8(vorr_u8(vand_u8(even, vdup_n_u8(0x0F)), vshl_n_u8(odd, 4)));
    const uint32x2_t   hi   = vreinterpret_u32_u8(vorr_u8(vshr_n_u8(even, 4), vand_u8(odd, vdup_n_u8(0xF0))));
    repack_store_u32(tile_dst + 0 * 128 + row * 4, vget_lane_u32(lo, 0));
    repack_store_u32(tile_dst + 1 * 128 + row * 4, vget_lane_u32(lo, 1));
    repack_store_u32(tile_dst + 2 * 128 + row * 4, vget_lane_u32(hi, 0));
    repack_store_u32(tile_dst + 3 * 128 + row * 4, vget_lane_u32(hi, 1));
}

static inline void repack_neon_k4_wb_row(const uint8_t * qs_sub, uint8_t * tile_dst, int row, bool high) {
    const uint32x4_t   w0    = vreinterpretq_u32_u8(vld1q_u8(qs_sub));
    const uint32x4_t   w1    = vreinterpretq_u32_u8(vld1q_u8(qs_sub + 16));
    const uint32x2x2_t u0    = vuzp_u32(vget_low_u32(w0), vget_high_u32(w0));
    const uint32x2x2_t u1    = vuzp_u32(vget_low_u32(w1), vget_high_u32(w1));
    const uint8x8_t    even0 = vreinterpret_u8_u32(u0.val[0]);
    const uint8x8_t    odd0  = vreinterpret_u8_u32(u0.val[1]);
    const uint8x8_t    even1 = vreinterpret_u8_u32(u1.val[0]);
    const uint8x8_t    odd1  = vreinterpret_u8_u32(u1.val[1]);
    const uint32x2_t   p01   = vreinterpret_u32_u8(high
        ? vorr_u8(vshr_n_u8(even0, 4), vand_u8(odd0, vdup_n_u8(0xF0)))
        : vorr_u8(vand_u8(even0, vdup_n_u8(0x0F)), vshl_n_u8(odd0, 4)));
    const uint32x2_t   p23   = vreinterpret_u32_u8(high
        ? vorr_u8(vshr_n_u8(even1, 4), vand_u8(odd1, vdup_n_u8(0xF0)))
        : vorr_u8(vand_u8(even1, vdup_n_u8(0x0F)), vshl_n_u8(odd1, 4)));
    repack_store_u32(tile_dst + 0 * 128 + row * 4, vget_lane_u32(p01, 0));
    repack_store_u32(tile_dst + 1 * 128 + row * 4, vget_lane_u32(p01, 1));
    repack_store_u32(tile_dst + 2 * 128 + row * 4, vget_lane_u32(p23, 0));
    repack_store_u32(tile_dst + 3 * 128 + row * 4, vget_lane_u32(p23, 1));
}

static inline uint32x4_t repack_neon_transpose_2bit_4x4(uint32x4_t w) {
    uint32x4_t t = vandq_u32(veorq_u32(w, vshrq_n_u32(w, 6)), vdupq_n_u32(0x00CC00CCu));
    w = veorq_u32(w, veorq_u32(t, vshlq_n_u32(t, 6)));
    t = vandq_u32(veorq_u32(w, vshrq_n_u32(w, 12)), vdupq_n_u32(0x0000F0F0u));
    return veorq_u32(w, veorq_u32(t, vshlq_n_u32(t, 12)));
}

static inline void repack_neon_q2_0_block(const uint8_t * qs, uint8_t * tile, int row) {
    const uint32x4_t w = repack_neon_transpose_2bit_4x4(vreinterpretq_u32_u8(vld1q_u8(qs)));
    repack_store_u32(tile + 0 * 128 + 4 * row, vgetq_lane_u32(w, 0));
    repack_store_u32(tile + 1 * 128 + 4 * row, vgetq_lane_u32(w, 1));
    repack_store_u32(tile + 2 * 128 + 4 * row, vgetq_lane_u32(w, 2));
    repack_store_u32(tile + 3 * 128 + 4 * row, vgetq_lane_u32(w, 3));
}

static inline void repack_neon_q1_0_block(const uint8_t * qs, uint8_t * tile, int row) {
    uint32x4_t w = vreinterpretq_u32_u8(vld1q_u8(qs));
    uint32x4_t t = vandq_u32(veorq_u32(w, vshrq_n_u32(w, 1)), vdupq_n_u32(0x22222222u));
    w = veorq_u32(w, veorq_u32(t, vshlq_n_u32(t, 1)));
    t = vandq_u32(veorq_u32(w, vshrq_n_u32(w, 3)), vdupq_n_u32(0x0A0A0A0Au));
    w = veorq_u32(w, veorq_u32(t, vshlq_n_u32(t, 3)));
    w = repack_neon_transpose_2bit_4x4(w);
    repack_store_u32(tile + 0 * 128 + 4 * row, vgetq_lane_u32(w, 0));
    repack_store_u32(tile + 1 * 128 + 4 * row, vgetq_lane_u32(w, 1));
    repack_store_u32(tile + 2 * 128 + 4 * row, vgetq_lane_u32(w, 2));
    repack_store_u32(tile + 3 * 128 + 4 * row, vgetq_lane_u32(w, 3));
}

static inline void repack_neon_pack_2bit_plane(uint8x16_t v0, uint8x16_t v1, uint8_t * dst, int row) {
    const uint32x4x2_t z   = vuzpq_u32(vreinterpretq_u32_u8(v0), vreinterpretq_u32_u8(v1));
    const uint32x4_t   p01 = vorrq_u32(z.val[0], vshlq_n_u32(z.val[1], 2));
    const uint32x2x2_t u   = vuzp_u32(vget_low_u32(p01), vget_high_u32(p01));
    const uint32x2_t   out = vorr_u32(u.val[0], vshl_n_u32(u.val[1], 4));
    repack_store_u32(dst + 0 * 128 + row * 4, vget_lane_u32(out, 0));
    repack_store_u32(dst + 1 * 128 + row * 4, vget_lane_u32(out, 1));
}

static inline void repack_neon_q2_3_k_low2(const uint8_t * qs, int kt_local, uint8_t * lo_pl, int row) {
    const uint8_t *  qs_sub = qs + (kt_local / 4) * 32;
    const int8x16_t  shift  = vdupq_n_s8(-2 * (kt_local % 4));
    const uint8x16_t mask   = vdupq_n_u8(0x03);
    const uint8x16_t v0     = vandq_u8(vshlq_u8(vld1q_u8(qs_sub +  0), shift), mask);
    const uint8x16_t v1     = vandq_u8(vshlq_u8(vld1q_u8(qs_sub + 16), shift), mask);
    repack_neon_pack_2bit_plane(v0, v1, lo_pl, row);
}

static inline void repack_neon_q3_k_hmask(const uint8_t * hmask, int kt_local, uint8_t * neg_pl, int row) {
    static const uint32_t mask_words[4] = { 0x01010101u, 0x02020202u, 0x04040404u, 0x08080808u };
    const uint8x16_t m0   = vreinterpretq_u8_u32(vld1q_u32(mask_words));
    const uint8x16_t m1   = vshlq_n_u8(m0, 4);
    const uint8x16_t hbit = vdupq_n_u8((uint8_t) (1u << kt_local));
    const uint8x16_t b0   = vbicq_u8(m0, vtstq_u8(vld1q_u8(hmask +  0), hbit));
    const uint8x16_t b1   = vbicq_u8(m1, vtstq_u8(vld1q_u8(hmask + 16), hbit));
    const uint32x4_t b01  = vreinterpretq_u32_u8(vorrq_u8(b0, b1));
    const uint32x2_t f0   = vorr_u32(vget_low_u32(b01), vget_high_u32(b01));
    const uint32x2_t f1   = vpadd_u32(f0, f0);
    repack_store_u32(neg_pl + row * 4, vget_lane_u32(f1, 0));
}

static inline void repack_neon_q6_k(const block_q6_K * b, int kt_local, uint8_t * lo_pl, uint8_t * hi_pl, int row) {
    const int        c      = kt_local / 4;
    const int        g_sb   = kt_local % 4;
    const uint8_t *  ql     = b->ql + c * 64 + (g_sb & 1) * 32;
    const uint8_t *  qh     = b->qh + c * 32;
    const int8x16_t  lshift = vdupq_n_s8((g_sb >= 2) ? -4 : 0);
    const int8x16_t  hshift = vdupq_n_s8(-2 * g_sb);
    const uint8x16_t mask4  = vdupq_n_u8(0x0F);
    const uint8x16_t mask2  = vdupq_n_u8(0x03);

    const uint8x16_t lo0  = vandq_u8(vshlq_u8(vld1q_u8(ql +  0), lshift), mask4);
    const uint8x16_t lo1  = vandq_u8(vshlq_u8(vld1q_u8(ql + 16), lshift), mask4);
    const uint32x4x2_t lz = vuzpq_u32(vreinterpretq_u32_u8(lo0), vreinterpretq_u32_u8(lo1));
    const uint32x4_t lout = vorrq_u32(lz.val[0], vshlq_n_u32(lz.val[1], 4));
    repack_store_u32(lo_pl + 0 * 128 + row * 4, vgetq_lane_u32(lout, 0));
    repack_store_u32(lo_pl + 1 * 128 + row * 4, vgetq_lane_u32(lout, 1));
    repack_store_u32(lo_pl + 2 * 128 + row * 4, vgetq_lane_u32(lout, 2));
    repack_store_u32(lo_pl + 3 * 128 + row * 4, vgetq_lane_u32(lout, 3));

    const uint8x16_t hi0 = vandq_u8(vshlq_u8(vld1q_u8(qh +  0), hshift), mask2);
    const uint8x16_t hi1 = vandq_u8(vshlq_u8(vld1q_u8(qh + 16), hshift), mask2);
    repack_neon_pack_2bit_plane(hi0, hi1, hi_pl, row);
}

static inline void repack_neon_q5_k_qh(const uint8_t * qh, uint8_t hbit, uint8_t * plane, int row) {
    static const uint32_t mask_words[4] = { 0x01010101u, 0x02020202u, 0x04040404u, 0x08080808u };
    const uint8x16_t m0   = vreinterpretq_u8_u32(vld1q_u32(mask_words));
    const uint8x16_t m1   = vshlq_n_u8(m0, 4);
    const uint8x16_t vbit = vdupq_n_u8(hbit);
    const uint8x16_t b0   = vandq_u8(vtstq_u8(vld1q_u8(qh +  0), vbit), m0);
    const uint8x16_t b1   = vandq_u8(vtstq_u8(vld1q_u8(qh + 16), vbit), m1);
    const uint32x4_t b01  = vreinterpretq_u32_u8(vorrq_u8(b0, b1));
    const uint32x2_t f0   = vorr_u32(vget_low_u32(b01), vget_high_u32(b01));
    const uint32x2_t f1   = vpadd_u32(f0, f0);
    repack_store_u32(plane + row * 4, vget_lane_u32(f1, 0));
}

static inline uint16x8_t repack_neon_load_f16x8(const uint16_t * src) {
    return vld1q_u16(src);
}

#if defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE)
static inline uint16x8_t repack_neon_load_f16x8(const float * src) {
    const float16x4_t lo = vcvt_f16_f32(vld1q_f32(src));
    const float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + 4));
    return vreinterpretq_u16_f16(vcombine_f16(lo, hi));
}

static inline uint16x8_t repack_neon_load_f16x8(const ggml_bf16_t * src) {
    const uint16x8_t  bf   = vld1q_u16((const uint16_t *) src);
    const float32x4_t f_lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bf), 16));
    const float32x4_t f_hi = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(bf), 16));
    const float16x4_t lo   = vcvt_f16_f32(f_lo);
    const float16x4_t hi   = vcvt_f16_f32(f_hi);
    return vreinterpretq_u16_f16(vcombine_f16(lo, hi));
}
#else
static inline uint16x8_t repack_neon_load_f16x8(const float * src) {
    uint16_t tmp[8];
    for (int i = 0; i < 8; ++i) {
        tmp[i] = GGML_FP32_TO_FP16(src[i]);
    }
    return vld1q_u16(tmp);
}

static inline uint16x8_t repack_neon_load_f16x8(const ggml_bf16_t * src) {
    uint16_t tmp[8];
    for (int i = 0; i < 8; ++i) {
        tmp[i] = GGML_FP32_TO_FP16(GGML_BF16_TO_FP32(src[i]));
    }
    return vld1q_u16(tmp);
}
#endif

template <typename SrcT>
static void repack_neon_f16_tile(uint16_t * tile_dst, const SrcT * src_slice, int64_t row_stride, int ct, int kt) {
    for (int row0 = 0; row0 < 32; row0 += 4) {
        const SrcT * r0 = src_slice + (int64_t) (ct * 32 + row0 + 0) * row_stride + kt * 32;
        const SrcT * r1 = src_slice + (int64_t) (ct * 32 + row0 + 1) * row_stride + kt * 32;
        const SrcT * r2 = src_slice + (int64_t) (ct * 32 + row0 + 2) * row_stride + kt * 32;
        const SrcT * r3 = src_slice + (int64_t) (ct * 32 + row0 + 3) * row_stride + kt * 32;
        for (int cp = 0; cp < 16; cp += 4) {
            const uint32x4_t v0 = vreinterpretq_u32_u16(repack_neon_load_f16x8(r0 + 2 * cp));
            const uint32x4_t v1 = vreinterpretq_u32_u16(repack_neon_load_f16x8(r1 + 2 * cp));
            const uint32x4_t v2 = vreinterpretq_u32_u16(repack_neon_load_f16x8(r2 + 2 * cp));
            const uint32x4_t v3 = vreinterpretq_u32_u16(repack_neon_load_f16x8(r3 + 2 * cp));

            const uint32x2x2_t t0 = vtrn_u32(vget_low_u32(v0),  vget_low_u32(v1));
            const uint32x2x2_t t1 = vtrn_u32(vget_high_u32(v0), vget_high_u32(v1));
            const uint32x2x2_t t2 = vtrn_u32(vget_low_u32(v2),  vget_low_u32(v3));
            const uint32x2x2_t t3 = vtrn_u32(vget_high_u32(v2), vget_high_u32(v3));

            vst1q_u16(tile_dst + (cp + 0) * 64 + row0 * 2, vreinterpretq_u16_u32(vcombine_u32(t0.val[0], t2.val[0])));
            vst1q_u16(tile_dst + (cp + 1) * 64 + row0 * 2, vreinterpretq_u16_u32(vcombine_u32(t0.val[1], t2.val[1])));
            vst1q_u16(tile_dst + (cp + 2) * 64 + row0 * 2, vreinterpretq_u16_u32(vcombine_u32(t1.val[0], t3.val[0])));
            vst1q_u16(tile_dst + (cp + 3) * 64 + row0 * 2, vreinterpretq_u16_u32(vcombine_u32(t1.val[1], t3.val[1])));
        }
    }
}
#endif

// --- Generic 32x32 tile grid walkers for block-32 and float types ---

// Persistent worker pool avoids per-tensor OS thread spawn/join during model load.
class repack_thread_pool {
public:
    static repack_thread_pool & instance() {
        static repack_thread_pool pool;
        return pool;
    }

    int max_threads() const { return max_threads_; }

    template <typename Fn>
    void run(int n_threads, int n_col_tiles, Fn && fn) {
        if (n_col_tiles <= 0) {
            return;
        }
        n_threads = (std::min)({ n_threads, max_threads_, n_col_tiles });
        if (n_threads <= 1) {
            fn(0, n_col_tiles);
            return;
        }

        std::unique_lock<std::mutex> run_lk(run_mtx_);
        ensure_workers_locked(n_threads - 1);

        using FnT = typename std::remove_reference<Fn>::type;
        auto thunk = [](void * ctx, int tid, int nt, int nct) {
            const int ct0 = (tid * nct) / nt;
            const int ct1 = ((tid + 1) * nct) / nt;
            (*static_cast<FnT *>(ctx))(ct0, ct1);
        };

        {
            std::lock_guard<std::mutex> ql(mtx_);
            job_fn_  = thunk;
            job_ctx_ = &fn;
            job_nt_  = n_threads;
            job_nct_ = n_col_tiles;
            remaining_.store(n_threads - 1, std::memory_order_release);
            ++gen_;
        }
        cv_start_.notify_all();

        const int main_ct0 = ((n_threads - 1) * n_col_tiles) / n_threads;
        fn(main_ct0, n_col_tiles);

        if (remaining_.load(std::memory_order_acquire) != 0) {
            std::unique_lock<std::mutex> dl(mtx_);
            cv_done_.wait(dl, [this]() { return remaining_.load(std::memory_order_acquire) == 0; });
        }
    }

private:
    repack_thread_pool() {
        const int n_cores = (int) std::thread::hardware_concurrency();
        max_threads_ = (std::max)(1, (std::min)(n_cores, 8));
    }

    ~repack_thread_pool() {
        {
            std::lock_guard<std::mutex> ql(mtx_);
            stop_ = true;
            ++gen_;
        }
        cv_start_.notify_all();
        for (auto & w : workers_) {
            if (w.joinable()) {
                w.join();
            }
        }
    }

    void ensure_workers_locked(int needed) {
        const uint64_t init_gen = gen_;
        while ((int) workers_.size() < needed) {
            const int tid = (int) workers_.size();
            workers_.emplace_back([this, tid, init_gen]() { worker_loop(tid, init_gen); });
        }
    }

    void worker_loop(int tid, uint64_t seen_gen) {
        for (;;) {
            void (*fn)(void *, int, int, int) = nullptr;
            void * ctx = nullptr;
            int nt  = 0;
            int nct = 0;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_start_.wait(lk, [this, seen_gen]() { return gen_ != seen_gen; });
                if (stop_) {
                    return;
                }
                seen_gen = gen_;
                if (tid >= job_nt_ - 1) {
                    continue;
                }
                fn  = job_fn_;
                ctx = job_ctx_;
                nt  = job_nt_;
                nct = job_nct_;
            }
            fn(ctx, tid, nt, nct);
            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> dl(mtx_);
                cv_done_.notify_one();
            }
        }
    }

    int max_threads_ = 1;
    std::mutex run_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
    uint64_t gen_ = 0;
    bool stop_ = false;
    std::atomic<int> remaining_{0};
    void (*job_fn_)(void *, int, int, int) = nullptr;
    void * job_ctx_ = nullptr;
    int job_nt_  = 0;
    int job_nct_ = 0;
};

// set while the caller runs repacks on its own threads
static thread_local bool repack_on_caller = false;

template <typename Fn>
static void repack_parallel_for_ct(size_t slice_bytes, int n_col_tiles, Fn && fn) {
    if (slice_bytes <= 128 * 1024 || n_col_tiles <= 1 || repack_on_caller) {
        fn(0, n_col_tiles);
        return;
    }

    auto & pool = repack_thread_pool::instance();
    const int n_threads = (slice_bytes >= (2u << 20)) ? pool.max_threads() : (std::min)(4, pool.max_threads());
    pool.run(n_threads, n_col_tiles, fn);
}

template <typename SrcElemT, int ELEMS_PER_KTILE, typename PackTileFn>
static void repack_to_tiled_grid_32(ggml_tensor * t, const void * data, size_t offset, size_t size,
                                    size_t tile_size, PackTileFn && pack_tile) {
    const SrcElemT * src_matrix = (const SrcElemT *) data;
    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const int64_t ne2 = t->ne[2];
    const int64_t ne3 = t->ne[3];
    const int n_col_tiles = hex_round_up(ne1, 32) / 32;
    const int n_k_tiles   = hex_round_up(ne0, 32) / 32;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;

    const size_t slice_size = (size_t) ne1 * ggml_row_size(t->type, ne0);
    const int64_t start_slice = offset / slice_size;
    int64_t end_slice = (offset + size + slice_size - 1) / slice_size;
    if (end_slice > ne2 * ne3) {
        end_slice = ne2 * ne3;
    }

    const int64_t row_stride = (ne0 / (32 / ELEMS_PER_KTILE));

    for (int64_t slice_idx = start_slice; slice_idx < end_slice; slice_idx++) {
        const SrcElemT * src_slice = src_matrix + (slice_idx - start_slice) * (ne1 * row_stride);
        uint8_t * matrix_dst = (uint8_t *) t->data + slice_idx * matrix_size;

        repack_parallel_for_ct(matrix_size, n_col_tiles, [&](int ct0, int ct1) {
            for (int ct = ct0; ct < ct1; ct++) {
                for (int kt = 0; kt < n_k_tiles; kt++) {
                    uint8_t * tile_dst = matrix_dst + ((size_t) ct * n_k_tiles + kt) * tile_size;
                    pack_tile(tile_dst, src_slice, ne0, ne1, row_stride, ct, kt);
                }
            }
        });
    }
}

template <typename DstElemT, int ELEMS_PER_KTILE, typename UnpackTileFn>
static void unpack_from_tiled_grid_32(void * data, const ggml_tensor * t, size_t offset, size_t size,
                                      size_t tile_size, UnpackTileFn && unpack_tile) {
    GGML_ASSERT(offset + size <= ggml_nbytes(t));
    if (size == 0) {
        return;
    }

    uint8_t * dst_bytes = (uint8_t *) data;
    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const int64_t ne2 = t->ne[2];
    const int64_t ne3 = t->ne[3];
    const int n_col_tiles = hex_round_up(ne1, 32) / 32;
    const int n_k_tiles   = hex_round_up(ne0, 32) / 32;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;

    const size_t row_size_bytes = ggml_row_size(t->type, ne0);
    const size_t slice_size     = (size_t) ne1 * row_size_bytes;
    const int64_t start_slice   = offset / slice_size;
    int64_t end_slice           = (offset + size + slice_size - 1) / slice_size;
    if (end_slice > ne2 * ne3) {
        end_slice = ne2 * ne3;
    }

    const int64_t row_stride = (ne0 / (32 / ELEMS_PER_KTILE));
    std::vector<DstElemT> band_buf;

    for (int64_t slice_idx = start_slice; slice_idx < end_slice; slice_idx++) {
        const size_t cur_start_byte     = (std::max)(offset, (size_t) slice_idx * slice_size);
        const size_t cur_end_byte       = (std::min)(offset + size, (size_t) (slice_idx + 1) * slice_size);
        const size_t slice_offset_start = cur_start_byte - (size_t) slice_idx * slice_size;
        const size_t slice_offset_end   = cur_end_byte - (size_t) slice_idx * slice_size;

        const int64_t start_row = slice_offset_start / row_size_bytes;
        const int64_t end_row   = (std::min)((int64_t) ((slice_offset_end + row_size_bytes - 1) / row_size_bytes), ne1);

        const int start_ct = (int) (start_row / 32);
        const int end_ct   = (std::min)((int) ((end_row + 31) / 32), n_col_tiles);

        uint8_t * dst_slice_bytes  = dst_bytes + (cur_start_byte - offset);
        const uint8_t * matrix_src = (const uint8_t *) t->data + slice_idx * matrix_size;

        const bool whole_rows = (slice_offset_start % row_size_bytes == 0) && (slice_offset_end % row_size_bytes == 0);
        const bool aligned    = ((uintptr_t) dst_slice_bytes % alignof(DstElemT)) == 0;
        if (whole_rows && aligned) {
            DstElemT * dst_slice = (DstElemT *) dst_slice_bytes;
            for (int ct = start_ct; ct < end_ct; ct++) {
                for (int kt = 0; kt < n_k_tiles; kt++) {
                    const uint8_t * tile_src = matrix_src + ((size_t) ct * n_k_tiles + kt) * tile_size;
                    unpack_tile(dst_slice, tile_src, ne0, start_row, end_row, row_stride, ct, kt);
                }
            }
            continue;
        }

        // Streaming partial/unaligned path: stage at most one 32-row tile band at a time
        for (int ct = start_ct; ct < end_ct; ct++) {
            const int64_t band_start_row = (std::max)(start_row, (int64_t) ct * 32);
            const int64_t band_end_row   = (std::min)(end_row,   (int64_t) (ct + 1) * 32);
            const size_t  band_elems     = (size_t) (band_end_row - band_start_row) * (size_t) row_stride;
            if (band_buf.size() < band_elems) {
                band_buf.resize(band_elems);
            }
            for (int kt = 0; kt < n_k_tiles; kt++) {
                const uint8_t * tile_src = matrix_src + ((size_t) ct * n_k_tiles + kt) * tile_size;
                unpack_tile(band_buf.data(), tile_src, ne0, band_start_row, band_end_row, row_stride, ct, kt);
            }

            const size_t band_byte_begin = (size_t) band_start_row * row_size_bytes;
            const size_t band_byte_end   = (size_t) band_end_row * row_size_bytes;
            const size_t copy_begin      = (std::max)(band_byte_begin, slice_offset_start);
            const size_t copy_end        = (std::min)(band_byte_end,   slice_offset_end);
            memcpy(dst_slice_bytes + (copy_begin - slice_offset_start),
                   (const uint8_t *) band_buf.data() + (copy_begin - band_byte_begin),
                   copy_end - copy_begin);
        }
    }
}

// --- Block-32 Quantized Types (Q4_0, IQ4_NL, Q4_1, Q5_0, Q5_1, Q8_0, MXFP4) ---

static inline void repack_4bit_wb_row(const uint8_t * qs, uint8_t * tile_dst, int row) {
#if defined(__ARM_NEON) || defined(__aarch64__)
    repack_neon_4bit_wb_row(qs, tile_dst, row);
#else
    for (int j = 0; j < 4; ++j) {
        tile_dst[0 * 128 + row * 4 + j] = (uint8_t) (((qs[4 + j] & 0x0F) << 4) | (qs[0 + j] & 0x0F));
        tile_dst[1 * 128 + row * 4 + j] = (uint8_t) (((qs[12 + j] & 0x0F) << 4) | (qs[8 + j] & 0x0F));
        tile_dst[2 * 128 + row * 4 + j] = (uint8_t) ((qs[4 + j] & 0xF0) | (qs[0 + j] >> 4));
        tile_dst[3 * 128 + row * 4 + j] = (uint8_t) ((qs[12 + j] & 0xF0) | (qs[8 + j] >> 4));
    }
#endif
}

static inline void unpack_4bit_wb_row(uint8_t * qs, const uint8_t * tile_src, int row) {
    for (int j = 0; j < 4; ++j) {
        const uint8_t p0 = tile_src[0 * 128 + row * 4 + j];
        const uint8_t p1 = tile_src[1 * 128 + row * 4 + j];
        const uint8_t p2 = tile_src[2 * 128 + row * 4 + j];
        const uint8_t p3 = tile_src[3 * 128 + row * 4 + j];
        qs[0 + j]  = (uint8_t) ((p0 & 0x0F) | ((p2 & 0x0F) << 4));
        qs[4 + j]  = (uint8_t) ((p0 >> 4)   | (p2 & 0xF0));
        qs[8 + j]  = (uint8_t) ((p1 & 0x0F) | ((p3 & 0x0F) << 4));
        qs[12 + j] = (uint8_t) ((p1 >> 4)   | (p3 & 0xF0));
    }
}

static void repack_q4_0_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_to_tiled_grid_32<block_q4_0, 1>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q4_0,
        [](uint8_t * tile_dst, const block_q4_0 * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            ggml_half * scale_dst = (ggml_half *) (tile_dst + 512);
            const bool  valid_kt  = kt < ne0 / 32;
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r < ne1 && valid_kt) {
                    const block_q4_0 & b = src_slice[r * row_stride + kt];
                    repack_4bit_wb_row(b.qs, tile_dst, row);
                    scale_dst[row] = b.d;
                } else {
                    for (int i = 0; i < 4; ++i) {
                        memset(tile_dst + i * 128 + row * 4, 0x88, 4);
                    }
                    scale_dst[row] = 0;
                }
            }
        });
}

static void repack_tiled_q4_0(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_from_tiled_grid_32<block_q4_0, 1>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q4_0,
        [](block_q4_0 * dst_slice, const uint8_t * tile_src, int64_t ne0, int64_t start_row, int64_t end_row, int64_t row_stride, int ct, int kt) {
            const ggml_half * scale_src = (const ggml_half *) (tile_src + 512);
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r >= start_row && r < end_row && kt < ne0 / 32) {
                    block_q4_0 & b = dst_slice[(r - start_row) * row_stride + kt];
                    unpack_4bit_wb_row(b.qs, tile_src, row);
                    b.d = scale_src[row];
                }
            }
        });
}

static void repack_q4_1_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_to_tiled_grid_32<block_q4_1, 1>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q4_1,
        [](uint8_t * tile_dst, const block_q4_1 * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            ggml_half * scale_dst = (ggml_half *) (tile_dst + 512);
            const bool  valid_kt  = kt < ne0 / 32;
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r < ne1 && valid_kt) {
                    const block_q4_1 & b = src_slice[r * row_stride + kt];
                    repack_4bit_wb_row(b.qs, tile_dst, row);
                    scale_dst[2 * row + 0] = b.d;
                    scale_dst[2 * row + 1] = b.m;
                } else {
                    for (int i = 0; i < 4; ++i) {
                        memset(tile_dst + i * 128 + row * 4, 0, 4);
                    }
                    scale_dst[2 * row + 0] = 0;
                    scale_dst[2 * row + 1] = 0;
                }
            }
        });
}

static void repack_tiled_q4_1(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_from_tiled_grid_32<block_q4_1, 1>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q4_1,
        [](block_q4_1 * dst_slice, const uint8_t * tile_src, int64_t ne0, int64_t start_row, int64_t end_row, int64_t row_stride, int ct, int kt) {
            const ggml_half * scale_src = (const ggml_half *) (tile_src + 512);
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r >= start_row && r < end_row && kt < ne0 / 32) {
                    block_q4_1 & b = dst_slice[(r - start_row) * row_stride + kt];
                    unpack_4bit_wb_row(b.qs, tile_src, row);
                    b.d = scale_src[2 * row + 0];
                    b.m = scale_src[2 * row + 1];
                }
            }
        });
}

static void repack_q5_0_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_to_tiled_grid_32<block_q5_0, 1>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q5_0,
        [](uint8_t * tile_dst, const block_q5_0 * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            uint8_t *   plane_dst = tile_dst + 512;
            ggml_half * scale_dst = (ggml_half *) (tile_dst + 640);
            const bool  valid_kt  = kt < ne0 / 32;
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r < ne1 && valid_kt) {
                    const block_q5_0 & b = src_slice[r * row_stride + kt];
                    repack_4bit_wb_row(b.qs, tile_dst, row);
                    uint32_t qh;
                    memcpy(&qh, b.qh, sizeof(qh));
                    pack_q5_plane(plane_dst, row, ~qh);
                    scale_dst[row] = b.d;
                } else {
                    for (int i = 0; i < 4; ++i) {
                        memset(tile_dst + i * 128 + row * 4, 0, 4);
                    }
                    memset(plane_dst + row * 4, 0, 4);
                    scale_dst[row] = 0;
                }
            }
        });
}

static void repack_tiled_q5_0(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_from_tiled_grid_32<block_q5_0, 1>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q5_0,
        [](block_q5_0 * dst_slice, const uint8_t * tile_src, int64_t ne0, int64_t start_row, int64_t end_row, int64_t row_stride, int ct, int kt) {
            const uint8_t *   plane_src = tile_src + 512;
            const ggml_half * scale_src = (const ggml_half *) (tile_src + 640);
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r >= start_row && r < end_row && kt < ne0 / 32) {
                    block_q5_0 & b = dst_slice[(r - start_row) * row_stride + kt];
                    unpack_4bit_wb_row(b.qs, tile_src, row);
                    const uint32_t qh = ~unpack_q5_plane(plane_src, row);
                    memcpy(b.qh, &qh, sizeof(qh));
                    b.d = scale_src[row];
                }
            }
        });
}

// Q5_1 uses the Q5_K tile layout
static void repack_q5_1_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_to_tiled_grid_32<block_q5_1, 1>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q5_1,
        [](uint8_t * tile_dst, const block_q5_1 * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            ggml_half * scale_dst = (ggml_half *) (tile_dst + 512);
            uint8_t *   plane_dst = tile_dst + 640;
            const bool  valid_kt  = kt < ne0 / 32;
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r < ne1 && valid_kt) {
                    const block_q5_1 & b = src_slice[r * row_stride + kt];
                    repack_4bit_wb_row(b.qs, tile_dst, row);
                    uint32_t qh;
                    memcpy(&qh, b.qh, sizeof(qh));
                    pack_q5_plane(plane_dst, row, qh);
                    scale_dst[2 * row + 0] = b.d;
                    scale_dst[2 * row + 1] = b.m;
                } else {
                    for (int i = 0; i < 4; ++i) {
                        memset(tile_dst + i * 128 + row * 4, 0, 4);
                    }
                    memset(plane_dst + row * 4, 0, 4);
                    scale_dst[2 * row + 0] = 0;
                    scale_dst[2 * row + 1] = 0;
                }
            }
        });
}

static void repack_tiled_q5_1(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_from_tiled_grid_32<block_q5_1, 1>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q5_1,
        [](block_q5_1 * dst_slice, const uint8_t * tile_src, int64_t ne0, int64_t start_row, int64_t end_row, int64_t row_stride, int ct, int kt) {
            const ggml_half * scale_src = (const ggml_half *) (tile_src + 512);
            const uint8_t *   plane_src = tile_src + 640;
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r >= start_row && r < end_row && kt < ne0 / 32) {
                    block_q5_1 & b = dst_slice[(r - start_row) * row_stride + kt];
                    unpack_4bit_wb_row(b.qs, tile_src, row);
                    const uint32_t qh = unpack_q5_plane(plane_src, row);
                    memcpy(b.qh, &qh, sizeof(qh));
                    b.d = scale_src[2 * row + 0];
                    b.m = scale_src[2 * row + 1];
                }
            }
        });
}

static void repack_mxfp4_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_to_tiled_grid_32<block_mxfp4, 1>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_MXFP4,
        [](uint8_t * tile_dst, const block_mxfp4 * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            uint8_t *  scale_dst = tile_dst + 512;
            const bool valid_kt  = kt < ne0 / 32;
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r < ne1 && valid_kt) {
                    const block_mxfp4 & b = src_slice[r * row_stride + kt];
                    repack_4bit_wb_row(b.qs, tile_dst, row);
                    scale_dst[row] = b.e;
                } else {
                    for (int i = 0; i < 4; ++i) {
                        memset(tile_dst + i * 128 + row * 4, 0, 4);
                    }
                    scale_dst[row] = 0;
                }
            }
        });
}

static void repack_tiled_mxfp4(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_from_tiled_grid_32<block_mxfp4, 1>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_MXFP4,
        [](block_mxfp4 * dst_slice, const uint8_t * tile_src, int64_t ne0, int64_t start_row, int64_t end_row, int64_t row_stride, int ct, int kt) {
            const uint8_t * scale_src = tile_src + 512;
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r >= start_row && r < end_row && kt < ne0 / 32) {
                    block_mxfp4 & b = dst_slice[(r - start_row) * row_stride + kt];
                    unpack_4bit_wb_row(b.qs, tile_src, row);
                    b.e = scale_src[row];
                }
            }
        });
}

static void repack_q8_0_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_to_tiled_grid_32<block_q8_0, 1>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q8_0,
        [](uint8_t * tile_dst, const block_q8_0 * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            ggml_half * scale_dst = (ggml_half *) (tile_dst + 1024);
            const bool  valid_kt  = kt < ne0 / 32;
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r < ne1 && valid_kt) {
                    const block_q8_0 & b = src_slice[r * row_stride + kt];
                    for (int p = 0; p < 8; ++p) {
                        memcpy(tile_dst + p * 128 + row * 4, b.qs + p * 4, 4);
                    }
                    scale_dst[row] = b.d;
                } else {
                    for (int p = 0; p < 8; ++p) {
                        memset(tile_dst + p * 128 + row * 4, 0, 4);
                    }
                    scale_dst[row] = 0;
                }
            }
        });
}

static void repack_tiled_q8_0(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_from_tiled_grid_32<block_q8_0, 1>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q8_0,
        [](block_q8_0 * dst_slice, const uint8_t * tile_src, int64_t ne0, int64_t start_row, int64_t end_row, int64_t row_stride, int ct, int kt) {
            const ggml_half * scale_src = (const ggml_half *) (tile_src + 1024);
            for (int row = 0; row < 32; row++) {
                const int64_t r = ct * 32 + row;
                if (r >= start_row && r < end_row && kt < ne0 / 32) {
                    block_q8_0 & b = dst_slice[(r - start_row) * row_stride + kt];
                    for (int p = 0; p < 8; ++p) {
                        memcpy(b.qs + p * 4, tile_src + p * 128 + row * 4, 4);
                    }
                    b.d = scale_src[row];
                }
            }
        });
}

// --- Float Types (F16, F32, BF16 -> f16_tiled HMX layout) ---

static void repack_q2_0_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(t->ne[0] % 64 == 0);
    GGML_ASSERT(size == ggml_nbytes(t));

    const block_q2_0 * src = (const block_q2_0 *) data;
    const int64_t blocks_per_row = t->ne[0] / 64;
    const int64_t n_col_tiles = hex_round_up(t->ne[1], 32) / 32;
    const int64_t n_weight_tiles = blocks_per_row;
    const size_t matrix_size = (size_t) n_col_tiles * n_weight_tiles * HTP_TENSOR_TILE_SIZE_Q2_0;

    for (int64_t slice = 0; slice < t->ne[2] * t->ne[3]; ++slice) {
        const block_q2_0 * src_slice = src + slice * t->ne[1] * blocks_per_row;
        uint8_t * dst_slice = (uint8_t *) t->data + slice * matrix_size;
        const size_t ct_bytes = (size_t) n_weight_tiles * HTP_TENSOR_TILE_SIZE_Q2_0;

        repack_parallel_for_ct(matrix_size, (int) n_col_tiles, [&](int ct0, int ct1) {
            for (int ct = ct0; ct < ct1; ++ct) {
                const int64_t r0 = (int64_t) ct * 32;
                const int rows_in_ct = (int) (std::min)((int64_t) 32, t->ne[1] - r0);
                uint8_t * ct_dst = dst_slice + (size_t) ct * ct_bytes;

                for (int64_t kt = 0; kt < n_weight_tiles; ++kt) {
                    uint8_t * tile = ct_dst + (size_t) kt * HTP_TENSOR_TILE_SIZE_Q2_0;
                    memset(tile, 0, HTP_TENSOR_TILE_SIZE_Q2_0);
                    for (int row = 0; row < rows_in_ct; ++row) {
                        const block_q2_0 * block = src_slice + (r0 + row) * blocks_per_row + kt;
#if defined(__ARM_NEON) || defined(__aarch64__)
                        repack_neon_q2_0_block(block->qs, tile, row);
#else
                        for (int group = 0; group < 16; ++group) {
                            for (int byte = 0; byte < 4; ++byte) {
                                const int k = 4 * group + byte;
                                const uint8_t code = (block->qs[k / 4] >> (2 * (k % 4))) & 3;
                                tile[(group >> 2) * 128 + 4 * row + byte] |= code << (2 * (group & 3));
                            }
                        }
#endif
                        memcpy(tile + 512 + 2 * row, &block->d, sizeof(block->d));
                    }
                }
            }
        });
    }
}

static void repack_tiled_q2_0(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    GGML_ASSERT(t->ne[0] % 64 == 0);
    GGML_ASSERT(offset + size <= ggml_nbytes(t));
    if (size == 0) {
        return;
    }

    const size_t first_block = offset / sizeof(block_q2_0);
    const size_t end_block = (offset + size + sizeof(block_q2_0) - 1) / sizeof(block_q2_0);
    const size_t blocks_per_row = t->ne[0] / 64;
    const size_t blocks_per_slice = t->ne[1] * blocks_per_row;
    const size_t n_weight_tiles = blocks_per_row;
    const size_t n_col_tiles = hex_round_up(t->ne[1], 32) / 32;
    const size_t matrix_size = n_col_tiles * n_weight_tiles * HTP_TENSOR_TILE_SIZE_Q2_0;

    for (size_t block_index = first_block; block_index < end_block; ++block_index) {
        const size_t slice = block_index / blocks_per_slice;
        const size_t in_slice = block_index % blocks_per_slice;
        const size_t row_index = in_slice / blocks_per_row;
        const size_t kt = in_slice % blocks_per_row;
        const size_t ct = row_index / 32;
        const size_t row = row_index % 32;
        const uint8_t * tile = (const uint8_t *) t->data + slice * matrix_size +
            (ct * n_weight_tiles + kt) * HTP_TENSOR_TILE_SIZE_Q2_0;

        block_q2_0 block = {};
        memcpy(&block.d, tile + 512 + 2 * row, sizeof(block.d));
        for (int group = 0; group < 16; ++group) {
            for (int byte = 0; byte < 4; ++byte) {
                const uint8_t packed = tile[(group >> 2) * 128 + 4 * row + byte];
                const uint8_t code = (packed >> (2 * (group & 3))) & 3;
                block.qs[group] |= code << (2 * byte);
            }
        }

        const size_t block_begin = block_index * sizeof(block_q2_0);
        const size_t copy_begin = (std::max)(block_begin, offset);
        const size_t copy_end = (std::min)(block_begin + sizeof(block_q2_0), offset + size);
        memcpy((uint8_t *) data + (copy_begin - offset),
               (const uint8_t *) &block + (copy_begin - block_begin),
               copy_end - copy_begin);
    }
}

template <typename SrcT, typename ToFp16Fn>
static void repack_float_to_f16_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size, ToFp16Fn && to_fp16) {
    repack_to_tiled_grid_32<SrcT, 32>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_F16,
        [&](uint8_t * tile_bytes, const SrcT * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            uint16_t * tile_dst = (uint16_t *) tile_bytes;
#if defined(__ARM_NEON) || defined(__aarch64__)
            if (ct * 32 + 32 <= ne1 && kt * 32 + 32 <= ne0) {
                repack_neon_f16_tile(tile_dst, src_slice, row_stride, ct, kt);
                return;
            }
#endif
            for (int cp = 0; cp < 16; cp++) {
                const int64_t c0 = kt * 32 + cp * 2;
                const int64_t c1 = c0 + 1;
                for (int row = 0; row < 32; row++) {
                    const int64_t r = ct * 32 + row;
                    const SrcT * r_ptr = (r < ne1) ? &src_slice[r * row_stride] : nullptr;
                    tile_dst[cp * 64 + row * 2 + 0] = (r_ptr && c0 < ne0) ? to_fp16(r_ptr[c0]) : 0;
                    tile_dst[cp * 64 + row * 2 + 1] = (r_ptr && c1 < ne0) ? to_fp16(r_ptr[c1]) : 0;
                }
            }
        });
}

template <typename DstT, typename FromFp16Fn>
static void unpack_f16_tiled_to_float(void * data, const ggml_tensor * t, size_t offset, size_t size, FromFp16Fn && from_fp16) {
    unpack_from_tiled_grid_32<DstT, 32>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_F16,
        [&](DstT * dst_slice, const uint8_t * tile_bytes, int64_t ne0, int64_t start_row, int64_t end_row, int64_t row_stride, int ct, int kt) {
            const uint16_t * tile_src = (const uint16_t *) tile_bytes;
            for (int cp = 0; cp < 16; cp++) {
                const int64_t c0 = kt * 32 + cp * 2;
                const int64_t c1 = c0 + 1;
                for (int row = 0; row < 32; row++) {
                    const int64_t r = ct * 32 + row;
                    if (r >= start_row && r < end_row) {
                        DstT * r_ptr = dst_slice + (r - start_row) * row_stride;
                        if (c0 < ne0) r_ptr[c0] = from_fp16(tile_src[cp * 64 + row * 2 + 0]);
                        if (c1 < ne0) r_ptr[c1] = from_fp16(tile_src[cp * 64 + row * 2 + 1]);
                    }
                }
            }
        });
}

// --- Generic K-Quant (super-block 256) grid walkers ---

template <typename BlockT, typename PackKtFn>
static void repack_kquant_to_tiled_grid(ggml_tensor * t, const void * data, size_t offset, size_t size,
                                        size_t tile_size, PackKtFn && pack_kt) {
    GGML_ASSERT(offset == 0);
    GGML_UNUSED(size);

    const BlockT * src_matrix = (const BlockT *) data;
    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const int64_t ne2 = t->ne[2];
    const int64_t ne3 = t->ne[3];
    GGML_ASSERT(ne0 % QK_K == 0);

    const int n_col_tiles    = hex_round_up(ne1, 32) / 32;
    const int n_k_tiles      = hex_round_up(ne0, 32) / 32;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;
    const int64_t sb_per_row = ne0 / QK_K;

    for (int64_t slice_idx = 0; slice_idx < ne2 * ne3; slice_idx++) {
        const BlockT * src_slice = src_matrix + slice_idx * (ne1 * sb_per_row);
        uint8_t * matrix_dst     = (uint8_t *) t->data + slice_idx * matrix_size;
        const size_t ct_bytes    = (size_t) n_k_tiles * tile_size;

        repack_parallel_for_ct(matrix_size, n_col_tiles, [&](int ct0, int ct1) {
            for (int ct = ct0; ct < ct1; ct++) {
                const int64_t r0 = (int64_t) ct * 32;
                const int rows_in_ct = (int) (std::min)((int64_t) 32, ne1 - r0);
                uint8_t * ct_dst = matrix_dst + (size_t) ct * ct_bytes;

                for (int64_t sb = 0; sb < sb_per_row; sb++) {
                    uint8_t * sb_tiles = ct_dst + (size_t) (sb * 8) * tile_size;
                    // Zero one superblock (8 tiles) in L1D right before filling all rows
                    memset(sb_tiles, 0, 8 * tile_size);

                    for (int row = 0; row < rows_in_ct; row++) {
                        const BlockT * b = &src_slice[(r0 + row) * sb_per_row + sb];
                        for (int kt_local = 0; kt_local < 8; kt_local++) {
                            pack_kt(sb_tiles + (size_t) kt_local * tile_size, b, row, kt_local);
                        }
                    }
                }
            }
        });
    }
}

template <typename BlockT, typename UnpackSbFn>
static void unpack_kquant_from_tiled_grid(void * data, const ggml_tensor * t, size_t offset, size_t size,
                                          size_t tile_size, UnpackSbFn && unpack_sb) {
    GGML_ASSERT(t->ne[0] % QK_K == 0);
    GGML_ASSERT(offset + size <= ggml_nbytes(t));
    if (size == 0) {
        return;
    }

    uint8_t *    dst_bytes    = (uint8_t *) data;
    const size_t sb_per_row   = (size_t) (t->ne[0] / QK_K);
    const size_t sb_per_slice = (size_t) t->ne[1] * sb_per_row;
    const size_t n_col_tiles  = (size_t) (hex_round_up(t->ne[1], 32) / 32);
    const size_t n_k_tiles    = (size_t) (hex_round_up(t->ne[0], 32) / 32);
    const size_t matrix_size  = n_col_tiles * n_k_tiles * tile_size;

    const size_t ib0 = offset / sizeof(BlockT);
    const size_t ib1 = (offset + size + sizeof(BlockT) - 1) / sizeof(BlockT);

    for (size_t ib = ib0; ib < ib1; ++ib) {
        const size_t slice    = ib / sb_per_slice;
        const size_t in_slice = ib % sb_per_slice;
        const size_t r        = in_slice / sb_per_row;
        const size_t sb       = in_slice % sb_per_row;
        const size_t ct       = r / 32;
        const size_t row      = r % 32;

        const uint8_t * sb_tiles = (const uint8_t *) t->data + slice * matrix_size +
                                   (ct * n_k_tiles + sb * 8) * tile_size;

        BlockT blk;
        memset(&blk, 0, sizeof(BlockT));
        unpack_sb(&blk, sb_tiles, tile_size, (int) row);

        const size_t blk_begin  = ib * sizeof(BlockT);
        const size_t copy_begin = (std::max)(blk_begin, offset);
        const size_t copy_end   = (std::min)(blk_begin + sizeof(BlockT), offset + size);
        memcpy(dst_bytes + (copy_begin - offset),
               (const uint8_t *) &blk + (copy_begin - blk_begin),
               copy_end - copy_begin);
    }
}

// --- K-Quant Helpers & Per-Type Implementations (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K) ---

#if !defined(__ARM_NEON) && !defined(__aarch64__)
// unsigned 6-bit value (0..63) of element e of a Q6_K block, same bit layout as dequantize_row_q6_K
static inline uint8_t q6_K_get_quant(const block_q6_K * b, int e) {
    const int c = e / 128;
    const int w = e % 128;
    const int g = w / 32;
    const int l = w % 32;
    const uint8_t * ql = b->ql + c * 64;
    const uint8_t * qh = b->qh + c * 32;
    uint8_t lo, hi;
    switch (g) {
        case 0:  lo = ql[l]      & 0xF; hi = (qh[l] >> 0) & 3; break;
        case 1:  lo = ql[l + 32] & 0xF; hi = (qh[l] >> 2) & 3; break;
        case 2:  lo = ql[l]      >> 4;  hi = (qh[l] >> 4) & 3; break;
        default: lo = ql[l + 32] >> 4;  hi = (qh[l] >> 6) & 3; break;
    }
    return (uint8_t) (lo | (hi << 4));
}
#endif

static void repack_q6_K_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_kquant_to_tiled_grid<block_q6_K>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q6_K,
        [](uint8_t * tile, const block_q6_K * b, int row, int kt_local) {
            const float d     = GGML_FP16_TO_FP32(b->d);
            uint8_t * lo_pl   = tile;
            uint8_t * hi_pl   = tile + 512;
            ggml_half * sc_pl = (ggml_half *) (tile + 768);

#if defined(__ARM_NEON) || defined(__aarch64__)
            repack_neon_q6_k(b, kt_local, lo_pl, hi_pl, row);
#else
            for (int lk = 0; lk < 32; lk++) {
                const uint8_t q6 = q6_K_get_quant(b, kt_local * 32 + lk);
                const int g   = lk >> 2;
                const int pos = row * 4 + (lk & 3);
                lo_pl[(g >> 1) * 128 + pos] |= (uint8_t) ((q6 & 0xF) << ((g & 1) * 4));
                hi_pl[(g >> 2) * 128 + pos] |= (uint8_t) ((q6 >> 4) << ((g & 3) * 2));
            }
#endif
            for (int sub = 0; sub < 2; sub++) {
                sc_pl[sub * 32 + row] = GGML_FP32_TO_FP16(d * (float) b->scales[kt_local * 2 + sub]);
            }
        });
}

static void repack_tiled_q6_K(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_kquant_from_tiled_grid<block_q6_K>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q6_K,
        [](block_q6_K * b, const uint8_t * sb_tiles, size_t tile_size, int row) {
            float sub_scales[16];
            for (int kt_local = 0; kt_local < 8; kt_local++) {
                const uint8_t *   tile  = sb_tiles + kt_local * tile_size;
                const uint8_t *   lo_pl = tile;
                const uint8_t *   hi_pl = tile + 512;
                const ggml_half * sc_pl = (const ggml_half *) (tile + 768);

                const int c  = kt_local / 4;
                const int g  = kt_local % 4;
                uint8_t * ql = b->ql + c * 64;
                uint8_t * qh = b->qh + c * 32;

                for (int lk = 0; lk < 32; lk++) {
                    const int g_tile = lk >> 2;
                    const int pos    = row * 4 + (lk & 3);
                    const uint8_t lo = (lo_pl[(g_tile >> 1) * 128 + pos] >> ((g_tile & 1) * 4)) & 0xF;
                    const uint8_t hi = (hi_pl[(g_tile >> 2) * 128 + pos] >> ((g_tile & 3) * 2)) & 3;

                    switch (g) {
                        case 0:  ql[lk]      |= lo;        qh[lk] |= (hi << 0); break;
                        case 1:  ql[lk + 32] |= lo;        qh[lk] |= (hi << 2); break;
                        case 2:  ql[lk]      |= (lo << 4); qh[lk] |= (hi << 4); break;
                        default: ql[lk + 32] |= (lo << 4); qh[lk] |= (hi << 6); break;
                    }
                }

                for (int sub = 0; sub < 2; sub++) {
                    sub_scales[kt_local * 2 + sub] = GGML_FP16_TO_FP32(sc_pl[sub * 32 + row]);
                }
            }

            float max_abs_scale = 0.0f;
            for (int s = 0; s < 16; s++) {
                max_abs_scale = (std::max)(max_abs_scale, fabsf(sub_scales[s]));
            }

            if (max_abs_scale == 0.0f) {
                b->d = GGML_FP32_TO_FP16(0.0f);
            } else {
                b->d = GGML_FP32_TO_FP16(max_abs_scale / 127.0f);
                const float d_actual = GGML_FP16_TO_FP32(b->d);
                const float inv_d    = (d_actual != 0.0f) ? (1.0f / d_actual) : 0.0f;
                for (int s = 0; s < 16; s++) {
                    const int sc = (int) roundf(sub_scales[s] * inv_d);
                    b->scales[s] = (int8_t) (std::max)(-128, (std::min)(127, sc));
                }
            }
        });
}

#if !defined(__ARM_NEON) && !defined(__aarch64__)
// low 2 bits (0..3) of element e of a Q2_K or Q3_K block, same bit layout as dequantize_row_q2_K / q3_K
static inline uint8_t q2_3_K_get_low2(const uint8_t * qs, int e) {
    const int c = e / 128;
    const int j = (e % 128) / 32;
    const int l = e % 32;
    return (qs[c * 32 + l] >> (2 * j)) & 3;
}

// hmask bit of element e of a Q3_K block, same bit layout as dequantize_row_q3_K
static inline bool q3_K_get_hbit(const block_q3_K * b, int e) {
    const int c = e / 128;
    const int j = (e % 128) / 32;
    const int l = e % 32;
    return (b->hmask[l] >> (c * 4 + j)) & 1;
}
#endif

// signed 6-bit scale j (-32..31) of a Q3_K block, same packing as quantize_row_q3_K_ref
static inline int q3_K_get_scale(const uint8_t * scales, int j) {
    const int lo = (j < 8) ? (scales[j] & 0xF) : (scales[j - 8] >> 4);
    const int hi = (scales[8 + j % 4] >> (2 * (j / 4))) & 3;
    return (lo | (hi << 4)) - 32;
}

// read-back: find fp16 d and l[j] in [lmin, lmax] with fp16(d * l[j]) == prod[j] for all j, false if none
static bool hexagon_recover_k_scales(const ggml_half * prod, int n, int lmin, int lmax, ggml_half * d_out, int * l_out) {
    int jmax = 0;
    for (int j = 1; j < n; j++) {
        if (fabsf(GGML_FP16_TO_FP32(prod[j])) > fabsf(GGML_FP16_TO_FP32(prod[jmax]))) {
            jmax = j;
        }
    }
    const float pmax = GGML_FP16_TO_FP32(prod[jmax]);
    if (pmax == 0.0f) {
        *d_out = GGML_FP32_TO_FP16(0.0f);
        for (int j = 0; j < n; j++) {
            l_out[j] = 0;
        }
        return true;
    }

    // the quantizers put the largest scale at or near the range end, so try large |l| first
    const int lext = (std::max)(-lmin, lmax);
    for (int a = lext; a >= 1; a--) {
        for (int sign : { 1, -1 }) {
            const int lj = sign * a;
            if (lj < lmin || lj > lmax) {
                continue;
            }
            const ggml_half d0 = GGML_FP32_TO_FP16(pmax / (float) lj);
            for (int ulp : { 0, -1, 1 }) {
                ggml_half d = d0;
                uint16_t bits;
                memcpy(&bits, &d, sizeof(bits));
                bits = (uint16_t) (bits + ulp);
                memcpy(&d, &bits, sizeof(bits));

                const float df = GGML_FP16_TO_FP32(d);
                if (!std::isfinite(df) || df == 0.0f) {
                    continue;
                }
                bool ok = true;
                for (int j = 0; j < n && ok; j++) {
                    const int l = (int) roundf(GGML_FP16_TO_FP32(prod[j]) / df);
                    const ggml_half p = GGML_FP32_TO_FP16(df * (float) l);
                    ok = l >= lmin && l <= lmax && memcmp(&p, &prod[j], sizeof(p)) == 0;
                    l_out[j] = l;
                }
                if (ok) {
                    *d_out = d;
                    return true;
                }
            }
        }
    }
    return false;
}

static void repack_q3_K_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_kquant_to_tiled_grid<block_q3_K>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q3_K,
        [](uint8_t * tile, const block_q3_K * b, int row, int kt_local) {
            const float d     = GGML_FP16_TO_FP32(b->d);
            uint8_t * lo_pl   = tile;
            uint8_t * neg_pl  = tile + 256;
            ggml_half * sc_pl = (ggml_half *) (tile + 384);

#if defined(__ARM_NEON) || defined(__aarch64__)
            repack_neon_q2_3_k_low2(b->qs, kt_local, lo_pl, row);
            repack_neon_q3_k_hmask(b->hmask, kt_local, neg_pl, row);
#else
            for (int lk = 0; lk < 32; lk++) {
                const int e   = kt_local * 32 + lk;
                const int g   = lk >> 2;
                const int pos = row * 4 + (lk & 3);
                lo_pl[(g >> 2) * 128 + pos] |= (uint8_t) (q2_3_K_get_low2(b->qs, e) << ((g & 3) * 2));
                if (!q3_K_get_hbit(b, e)) {
                    neg_pl[pos] |= (uint8_t) (1 << g);
                }
            }
#endif
            for (int sub = 0; sub < 2; sub++) {
                sc_pl[sub * 32 + row] = GGML_FP32_TO_FP16(d * (float) q3_K_get_scale(b->scales, kt_local * 2 + sub));
            }
        });
}

static void repack_tiled_q3_K(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_kquant_from_tiled_grid<block_q3_K>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q3_K,
        [](block_q3_K * b, const uint8_t * sb_tiles, size_t tile_size, int row) {
            ggml_half sub_scales[16];
            for (int kt_local = 0; kt_local < 8; kt_local++) {
                const uint8_t *   tile   = sb_tiles + kt_local * tile_size;
                const uint8_t *   lo_pl  = tile;
                const uint8_t *   neg_pl = tile + 256;
                const ggml_half * sc_pl  = (const ggml_half *) (tile + 384);

                for (int lk = 0; lk < 32; lk++) {
                    const int e   = kt_local * 32 + lk;
                    const int g   = lk >> 2;
                    const int pos = row * 4 + (lk & 3);
                    const uint8_t lo = (lo_pl[(g >> 2) * 128 + pos] >> ((g & 3) * 2)) & 3;

                    const int c = e / 128;
                    const int j = (e % 128) / 32;
                    const int l = e % 32;
                    b->qs[c * 32 + l] |= (uint8_t) (lo << (2 * j));
                    if (!((neg_pl[pos] >> g) & 1)) {
                        b->hmask[l] |= (uint8_t) (1 << (c * 4 + j));
                    }
                }

                for (int sub = 0; sub < 2; sub++) {
                    sub_scales[kt_local * 2 + sub] = sc_pl[sub * 32 + row];
                }
            }

            int ls[16];
            if (!hexagon_recover_k_scales(sub_scales, 16, -32, 31, &b->d, ls)) {
                float max_scale = 0.0f;
                for (int s = 0; s < 16; s++) {
                    if (fabsf(GGML_FP16_TO_FP32(sub_scales[s])) > fabsf(max_scale)) {
                        max_scale = GGML_FP16_TO_FP32(sub_scales[s]);
                    }
                }
                b->d = GGML_FP32_TO_FP16(-max_scale / 32.0f);
                const float d_actual = GGML_FP16_TO_FP32(b->d);
                const float inv_d    = (d_actual != 0.0f) ? (1.0f / d_actual) : 0.0f;
                for (int s = 0; s < 16; s++) {
                    ls[s] = (std::max)(-32, (std::min)(31, (int) roundf(GGML_FP16_TO_FP32(sub_scales[s]) * inv_d)));
                }
            }

            for (int s = 0; s < 16; s++) {
                const int l = ls[s] + 32;
                if (s < 8) {
                    b->scales[s] = l & 0xF;
                } else {
                    b->scales[s - 8] |= (uint8_t) ((l & 0xF) << 4);
                }
                b->scales[s % 4 + 8] |= (uint8_t) ((l >> 4) << (2 * (s / 4)));
            }
        });
}

static void repack_q2_K_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_kquant_to_tiled_grid<block_q2_K>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q2_K,
        [](uint8_t * tile, const block_q2_K * b, int row, int kt_local) {
            uint8_t * lo_pl   = tile;
            uint8_t * sc_pl   = tile + 256;
            ggml_half * dd_pl = (ggml_half *) (tile + 320);

#if defined(__ARM_NEON) || defined(__aarch64__)
            repack_neon_q2_3_k_low2(b->qs, kt_local, lo_pl, row);
#else
            for (int lk = 0; lk < 32; lk++) {
                const int g   = lk >> 2;
                const int pos = row * 4 + (lk & 3);
                lo_pl[(g >> 2) * 128 + pos] |= (uint8_t) (q2_3_K_get_low2(b->qs, kt_local * 32 + lk) << ((g & 3) * 2));
            }
#endif
            for (int sub = 0; sub < 2; sub++) {
                sc_pl[sub * 32 + row] = b->scales[kt_local * 2 + sub];
            }
            if (row / 8 == kt_local % 4) {
                dd_pl[row % 8] = kt_local < 4 ? b->d : (ggml_half) (b->dmin ^ 0x8000);
            }
        });
}

static void repack_tiled_q2_K(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_kquant_from_tiled_grid<block_q2_K>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q2_K,
        [](block_q2_K * b, const uint8_t * sb_tiles, size_t tile_size, int row) {
            for (int kt_local = 0; kt_local < 8; kt_local++) {
                const uint8_t *   tile  = sb_tiles + kt_local * tile_size;
                const uint8_t *   lo_pl = tile;
                const uint8_t *   sc_pl = tile + 256;
                const ggml_half * dd_pl = (const ggml_half *) (tile + 320);

                for (int lk = 0; lk < 32; lk++) {
                    const int e   = kt_local * 32 + lk;
                    const int g   = lk >> 2;
                    const int pos = row * 4 + (lk & 3);
                    const uint8_t lo = (lo_pl[(g >> 2) * 128 + pos] >> ((g & 3) * 2)) & 3;
                    b->qs[(e / 128) * 32 + e % 32] |= (uint8_t) (lo << (2 * ((e % 128) / 32)));
                }

                for (int sub = 0; sub < 2; sub++) {
                    b->scales[kt_local * 2 + sub] = sc_pl[sub * 32 + row];
                }
                if (row / 8 == kt_local % 4) {
                    if (kt_local < 4) {
                        b->d = dd_pl[row % 8];
                    } else {
                        b->dmin = (ggml_half) (dd_pl[row % 8] ^ 0x8000);
                    }
                }
            }
        });
}

static inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

static inline void pack_k4_scales_mins(uint8_t * scales, ggml_half * d, ggml_half * dmin,
                                       const float * sub_scales, const float * sub_mins) {
    float max_scale = 0.0f;
    float max_min   = 0.0f;
    for (int j = 0; j < 8; j++) {
        if (sub_scales[j] > max_scale) max_scale = sub_scales[j];
        if (sub_mins[j]   > max_min)   max_min   = sub_mins[j];
    }

    float inv_scale = 0.0f;
    if (max_scale > 0.0f) {
        *d = GGML_FP32_TO_FP16(max_scale / 63.0f);
        const float d_actual = GGML_FP16_TO_FP32(*d);
        inv_scale = (d_actual > 0.0f) ? (1.0f / d_actual) : 0.0f;
    } else {
        *d = GGML_FP32_TO_FP16(0.0f);
    }

    float inv_min = 0.0f;
    if (max_min > 0.0f) {
        *dmin = GGML_FP32_TO_FP16(max_min / 63.0f);
        const float dmin_actual = GGML_FP16_TO_FP32(*dmin);
        inv_min = (dmin_actual > 0.0f) ? (1.0f / dmin_actual) : 0.0f;
    } else {
        *dmin = GGML_FP32_TO_FP16(0.0f);
    }

    for (int j = 0; j < 8; j++) {
        uint8_t ls = (std::min)((uint8_t) 63, (uint8_t) roundf(inv_scale * sub_scales[j]));
        uint8_t lm = (std::min)((uint8_t) 63, (uint8_t) roundf(inv_min * sub_mins[j]));
        if (j < 4) {
            scales[j]     = ls;
            scales[j + 4] = lm;
        } else {
            scales[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
            scales[j - 4] |= ((ls >> 4) << 6);
            scales[j - 0] |= ((lm >> 4) << 6);
        }
    }
}

static inline void repack_k4_wb_row(const uint8_t * qs_sub, uint8_t * tile_dst, int row, bool high) {
#if defined(__ARM_NEON) || defined(__aarch64__)
    repack_neon_k4_wb_row(qs_sub, tile_dst, row, high);
#else
    const int shift = high ? 4 : 0;
    for (int p = 0; p < 4; ++p) {
        for (int j = 0; j < 4; ++j) {
            const uint8_t lo = (qs_sub[p * 8 + j]     >> shift) & 0x0F;
            const uint8_t hi = (qs_sub[p * 8 + 4 + j] >> shift) & 0x0F;
            tile_dst[p * 128 + row * 4 + j] = (uint8_t) ((hi << 4) | lo);
        }
    }
#endif
}

static inline void unpack_k4_wb_row(uint8_t * qs_sub, const uint8_t * tile_src, int row, bool high) {
    const int shift = high ? 4 : 0;
    for (int p = 0; p < 4; ++p) {
        for (int j = 0; j < 4; ++j) {
            const uint8_t val = tile_src[p * 128 + row * 4 + j];
            qs_sub[p * 8 + j]     |= (uint8_t) ((val & 0x0F) << shift);
            qs_sub[p * 8 + 4 + j] |= (uint8_t) ((val >> 4)   << shift);
        }
    }
}

static void repack_q4_K_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_kquant_to_tiled_grid<block_q4_K>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q4_K,
        [](uint8_t * tile_dst, const block_q4_K * b, int row, int kt_local) {
            const float d    = GGML_FP16_TO_FP32(b->d);
            const float dmin = GGML_FP16_TO_FP32(b->dmin);

            uint8_t sc, m;
            get_scale_min_k4(kt_local, b->scales, &sc, &m);

            repack_k4_wb_row(b->qs + (kt_local / 2) * 32, tile_dst, row, (kt_local & 1) != 0);

            ggml_half * scale_dst = (ggml_half *) (tile_dst + 512);
            scale_dst[2 * row + 0] = GGML_FP32_TO_FP16(d * (float) sc);
            scale_dst[2 * row + 1] = GGML_FP32_TO_FP16(-dmin * (float) m);
        });
}

static void repack_tiled_q4_K(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_kquant_from_tiled_grid<block_q4_K>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q4_K,
        [](block_q4_K * b, const uint8_t * sb_tiles, size_t tile_size, int row) {
            float sub_scales[8];
            float sub_mins[8];

            for (int kt_local = 0; kt_local < 8; kt_local++) {
                const uint8_t *   tile_src  = sb_tiles + kt_local * tile_size;
                const ggml_half * scale_src = (const ggml_half *) (tile_src + 512);

                unpack_k4_wb_row(b->qs + (kt_local / 2) * 32, tile_src, row, (kt_local & 1) != 0);

                const float D = GGML_FP16_TO_FP32(scale_src[2 * row + 0]);
                const float M = GGML_FP16_TO_FP32(scale_src[2 * row + 1]);
                sub_scales[kt_local] = (D > 0.0f) ? D : 0.0f;
                sub_mins[kt_local]   = (-M > 0.0f) ? -M : 0.0f;
            }

            pack_k4_scales_mins(b->scales, &b->d, &b->dmin, sub_scales, sub_mins);
        });
}

static void repack_q5_K_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_kquant_to_tiled_grid<block_q5_K>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_Q5_K,
        [](uint8_t * tile_dst, const block_q5_K * b, int row, int kt_local) {
            const float d     = GGML_FP16_TO_FP32(b->d);
            const float dmin  = GGML_FP16_TO_FP32(b->dmin);
            uint8_t * plane   = tile_dst + 640;

            uint8_t sc, m;
            get_scale_min_k4(kt_local, b->scales, &sc, &m);

            repack_k4_wb_row(b->qs + (kt_local / 2) * 32, tile_dst, row, (kt_local & 1) != 0);

            const uint8_t hbit = (uint8_t) (1 << kt_local);
#if defined(__ARM_NEON) || defined(__aarch64__)
            repack_neon_q5_k_qh(b->qh, hbit, plane, row);
#else
            for (int j = 0; j < 4; ++j) {
                uint8_t v = 0;
                for (int g = 0; g < 8; ++g) {
                    if (b->qh[4 * g + j] & hbit) {
                        v |= (uint8_t) (1u << g);
                    }
                }
                plane[row * 4 + j] = v;
            }
#endif

            ggml_half * scale_dst = (ggml_half *) (tile_dst + 512);
            scale_dst[2 * row + 0] = GGML_FP32_TO_FP16(d * (float) sc);
            scale_dst[2 * row + 1] = GGML_FP32_TO_FP16(-dmin * (float) m);
        });
}

static void repack_tiled_q5_K(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_kquant_from_tiled_grid<block_q5_K>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_Q5_K,
        [](block_q5_K * b, const uint8_t * sb_tiles, size_t tile_size, int row) {
            float sub_scales[8];
            float sub_mins[8];

            for (int kt_local = 0; kt_local < 8; kt_local++) {
                const uint8_t *   tile_src  = sb_tiles + kt_local * tile_size;
                const uint8_t *   plane     = tile_src + 640;
                const ggml_half * scale_src = (const ggml_half *) (tile_src + 512);

                unpack_k4_wb_row(b->qs + (kt_local / 2) * 32, tile_src, row, (kt_local & 1) != 0);

                const uint8_t hbit = (uint8_t) (1 << kt_local);
                for (int j = 0; j < 4; ++j) {
                    const uint8_t v = plane[row * 4 + j];
                    for (int g = 0; g < 8; ++g) {
                        if (v & (1u << g)) {
                            b->qh[4 * g + j] |= hbit;
                        }
                    }
                }

                const float D = GGML_FP16_TO_FP32(scale_src[2 * row + 0]);
                const float M = GGML_FP16_TO_FP32(scale_src[2 * row + 1]);
                sub_scales[kt_local] = (D > 0.0f) ? D : 0.0f;
                sub_mins[kt_local]   = (-M > 0.0f) ? -M : 0.0f;
            }

            pack_k4_scales_mins(b->scales, &b->d, &b->dmin, sub_scales, sub_mins);
        });
}

static inline void q1_0_tiled_bit_location(int k, int row, int & byte_offset, int & bit) {
    const int quarter = k / 32;
    const int kq      = k % 32;

    byte_offset = quarter * 128 + 4 * row + (kq % 4);
    bit         = kq / 4;
}

static void repack_q1_0_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    const block_q1_0 * src_matrix = (const block_q1_0 *) data;
    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const int64_t ne2 = t->ne[2];
    const int64_t ne3 = t->ne[3];
    const int n_col_tiles = hex_round_up(ne1, 32) / 32;
    const int n_k_tiles = ne0 / QK1_0;
    const size_t tile_size = HTP_TENSOR_TILE_SIZE_Q1_0;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;
    const size_t slice_size = ne1 * ggml_row_size(t->type, ne0);
    const int64_t start_slice = offset / slice_size;
    const int64_t end_slice = (std::min)((int64_t) ((offset + size + slice_size - 1) / slice_size), ne2 * ne3);

    GGML_ASSERT(ne0 % QK1_0 == 0);

    for (int64_t slice_idx = start_slice; slice_idx < end_slice; slice_idx++) {
        const block_q1_0 * src_slice = src_matrix + (slice_idx - start_slice) * ne1 * n_k_tiles;
        uint8_t * matrix_dst = (uint8_t *) t->data + slice_idx * matrix_size;

        repack_parallel_for_ct(matrix_size, n_col_tiles, [&](int ct0, int ct1) {
            for (int ct = ct0; ct < ct1; ct++) {
                for (int kt = 0; kt < n_k_tiles; kt++) {
                    uint8_t * tile_dst = matrix_dst + ((size_t) ct * n_k_tiles + kt) * tile_size;
                    ggml_half * scale_dst = (ggml_half *) (tile_dst + 512);
                    memset(tile_dst, 0, tile_size);

                    for (int row = 0; row < 32; row++) {
                        const int64_t r = ct * 32 + row;
                        if (r >= ne1) {
                            continue;
                        }

                        const block_q1_0 & block = src_slice[r * n_k_tiles + kt];
                        scale_dst[row] = block.d;
#if defined(__ARM_NEON) || defined(__aarch64__)
                        repack_neon_q1_0_block(block.qs, tile_dst, row);
#else
                        for (int k = 0; k < QK1_0; k++) {
                            int byte_offset;
                            int bit;
                            q1_0_tiled_bit_location(k, row, byte_offset, bit);
                            if (block.qs[k / 8] & (1u << (k % 8))) {
                                tile_dst[byte_offset] |= (uint8_t) (1u << bit);
                            }
                        }
#endif
                    }
                }
            }
        });
    }
}

static void repack_tiled_q1_0(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    GGML_ASSERT(t->ne[0] % QK1_0 == 0);
    GGML_ASSERT(offset + size <= ggml_nbytes(t));
    if (size == 0) {
        return;
    }

    const size_t blocks_per_row   = (size_t) (t->ne[0] / QK1_0);
    const size_t blocks_per_slice = (size_t) t->ne[1] * blocks_per_row;
    const size_t n_col_tiles      = (size_t) (hex_round_up(t->ne[1], 32) / 32);
    const size_t n_k_tiles        = blocks_per_row;
    const size_t tile_size        = HTP_TENSOR_TILE_SIZE_Q1_0;
    const size_t matrix_size      = n_col_tiles * n_k_tiles * tile_size;

    const size_t first_block = offset / sizeof(block_q1_0);
    const size_t end_block   = (offset + size + sizeof(block_q1_0) - 1) / sizeof(block_q1_0);

    for (size_t block_index = first_block; block_index < end_block; ++block_index) {
        const size_t slice    = block_index / blocks_per_slice;
        const size_t in_slice = block_index % blocks_per_slice;
        const size_t r        = in_slice / blocks_per_row;
        const size_t kt       = in_slice % blocks_per_row;
        const size_t ct       = r / 32;
        const int    row      = (int) (r % 32);

        const uint8_t *   tile_src  = (const uint8_t *) t->data + slice * matrix_size + (ct * n_k_tiles + kt) * tile_size;
        const ggml_half * scale_src = (const ggml_half *) (tile_src + 512);

        block_q1_0 block = {};
        block.d = scale_src[row];
        for (int k = 0; k < QK1_0; k++) {
            int byte_offset;
            int bit;
            q1_0_tiled_bit_location(k, row, byte_offset, bit);
            if (tile_src[byte_offset] & (1u << bit)) {
                block.qs[k / 8] |= (uint8_t) (1u << (k % 8));
            }
        }

        const size_t block_begin = block_index * sizeof(block_q1_0);
        const size_t copy_begin  = (std::max)(block_begin, offset);
        const size_t copy_end    = (std::min)(block_begin + sizeof(block_q1_0), offset + size);
        memcpy((uint8_t *) data + (copy_begin - offset),
               (const uint8_t *) &block + (copy_begin - block_begin),
               copy_end - copy_begin);
    }
}

// --- Ternary types (TQ2_0, TQ1_0): the codes and values of Q2_0, (code - 1) * d, with one scale per 256 weights ---

static void tq_block_decode(const block_tq2_0 & x, uint8_t * codes) {
    for (int i = 0; i < QK_K; i++) {
        codes[i] = (x.qs[(i / 128) * 32 + i % 32] >> (2 * ((i / 32) % 4))) & 3;
    }
}

static void tq_block_encode(const uint8_t * codes, block_tq2_0 & y) {
    memset(y.qs, 0, sizeof(y.qs));
    for (int i = 0; i < QK_K; i++) {
        y.qs[(i / 128) * 32 + i % 32] |= codes[i] << (2 * ((i / 32) % 4));
    }
}

// byte and digit of weight i of a TQ1_0 block: 5 x 32, 5 x 16 and 4 x 4 weights, see dequantize_row_tq1_0
static inline int tq1_0_digit(int i, int & digit) {
    if (i < 160) {
        digit = i / 32;
        return i % 32;
    }
    if (i < 240) {
        digit = (i - 160) / 16;
        return 32 + (i - 160) % 16;
    }
    digit = (i - 240) / 4;
    return 48 + (i - 240) % 4;
}

static const uint8_t tq1_0_pow3[5] = { 1, 3, 9, 27, 81 };

static void tq_block_decode(const block_tq1_0 & x, uint8_t * codes) {
    for (int i = 0; i < QK_K; i++) {
        int digit;
        const int     ib = tq1_0_digit(i, digit);
        const uint8_t q  = (uint8_t) ((ib < 48 ? x.qs[ib] : x.qh[ib - 48]) * tq1_0_pow3[digit]);
        codes[i] = (uint8_t) (((uint16_t) q * 3) >> 8);
    }
}

static void tq_block_encode(const uint8_t * codes, block_tq1_0 & y) {
    uint8_t sum[52] = {};
    for (int i = 0; i < QK_K; i++) {
        int digit;
        const int ib = tq1_0_digit(i, digit);
        sum[ib] += codes[i] * tq1_0_pow3[4 - digit];
    }
    for (int ib = 0; ib < 52; ib++) {
        // ceiling division, as in quantize_row_tq1_0_ref
        const uint8_t q = (uint8_t) (((uint16_t) sum[ib] * 256 + (243 - 1)) / 243);
        (ib < 48 ? y.qs[ib] : y.qh[ib - 48]) = q;
    }
}

static void tq_block_decode(const block_ptq1_0 & x, uint8_t * codes) {
    static const size_t stages[3] = { 32, 16, 8 };
    size_t j = 0;
    size_t o = 0;
    for (size_t s = 0; s < 3; ++s) {
        const size_t c = stages[s];
        for (; j + c <= sizeof(x.qs); j += c) {
            for (size_t n = 0; n < 5; ++n) {
                for (size_t m = 0; m < c; ++m) {
                    const uint8_t q = (uint8_t) (x.qs[j + m] * tq1_0_pow3[n]);
                    codes[o++] = (uint8_t) (((uint16_t) q * 3) >> 8);
                }
            }
        }
    }
    for (size_t n = 0; n < 4; ++n) {
        for (size_t h = 0; h < sizeof(x.qh); ++h) {
            const uint8_t q = (uint8_t) (x.qh[h] * tq1_0_pow3[n]);
            codes[o++] = (uint8_t) (((uint16_t) q * 3) >> 8);
        }
    }
    GGML_ASSERT(o == QK_PTQ1_0);
}

static void tq_block_encode(const uint8_t * codes, block_ptq1_0 & y) {
    static const size_t stages[3] = { 32, 16, 8 };
    size_t j = 0;
    const uint8_t * c_ptr = codes;
    for (size_t s = 0; s < 3; ++s) {
        const size_t c = stages[s];
        for (; j + c <= sizeof(y.qs); j += c) {
            for (size_t m = 0; m < c; ++m) {
                uint8_t q = 0;
                for (size_t n = 0; n < 5; ++n) {
                    q = (uint8_t) (q * 3 + c_ptr[m + n * c]);
                }
                y.qs[j + m] = (uint8_t) (((uint16_t) q * 256 + (243 - 1)) / 243);
            }
            c_ptr += 5 * c;
        }
    }
    for (size_t h = 0; h < sizeof(y.qh); ++h) {
        uint8_t q = 0;
        for (size_t m = 0; m < 4; ++m) {
            q = (uint8_t) (q * 3 + c_ptr[h + m * sizeof(y.qh)]);
        }
        q = (uint8_t) (q * 3);
        y.qh[h] = (uint8_t) (((uint16_t) q * 256 + (243 - 1)) / 243);
    }
}

static inline void repack_ptq_codes_to_tile(const uint8_t * c, ggml_fp16_t d, uint8_t * tile, int row) {
    for (int h = 0; h < 2; ++h) {
        const uint8_t * ch = c + 64 * h;
        for (int v = 0; v < 3; ++v) {
            uint8_t * dst = tile + (3 * h + v) * 128 + 4 * row;
            for (int j = 0; j < 4; ++j) {
                const int base = 20 * v + j;
                uint8_t q = ch[base + 0];
                q = (uint8_t) (q * 3 + ch[base + 4]);
                q = (uint8_t) (q * 3 + ch[base + 8]);
                q = (uint8_t) (q * 3 + ch[base + 12]);
                q = (uint8_t) (q * 3 + ch[base + 16]);
                dst[j] = (uint8_t) (((uint16_t) q * 256 + 242) / 243);
            }
        }
    }

    memcpy(tile + 768 + 2 * row, &d, sizeof(d));

    const int idx0  = 4 * (row & 15);
    const int shift = (row >= 16) ? 4 : 0;
    uint32_t w15, w31, cur;
    memcpy(&w15, c + 60, sizeof(w15));
    memcpy(&w31, c + 124, sizeof(w31));
    memcpy(&cur, tile + 832 + idx0, sizeof(cur));
    cur |= ((w15 & 0x03030303u) << shift) | ((w31 & 0x03030303u) << (shift + 2));
    memcpy(tile + 832 + idx0, &cur, sizeof(cur));
}

static inline void unpack_ptq_codes_from_tile(const uint8_t * tile, int row, uint8_t * c) {
    for (int h = 0; h < 2; ++h) {
        uint8_t * ch = c + 64 * h;
        for (int v = 0; v < 3; ++v) {
            const uint8_t * src = tile + (3 * h + v) * 128 + 4 * row;
            for (int j = 0; j < 4; ++j) {
                uint8_t q = src[j];
                const int base = 20 * v + j;
                for (int n = 0; n < 5; ++n) {
                    ch[base + 4 * n] = (uint8_t) (((uint16_t) q * 3) >> 8);
                    q = (uint8_t) (q * 3);
                }
            }
        }
    }

    const int idx0  = 4 * (row & 15);
    const int shift = (row >= 16) ? 4 : 0;
    for (int j = 0; j < 4; ++j) {
        const uint8_t packed = (uint8_t) (tile[832 + idx0 + j] >> shift);
        c[60 + j]  = packed & 3;
        c[124 + j] = (packed >> 2) & 3;
    }
}

template <typename BlockT, int QkBlock>
static void repack_ptq_tiled(ggml_tensor * t, const void * data, size_t size) {
    GGML_ASSERT(t->ne[0] % QkBlock == 0);
    GGML_ASSERT(size == ggml_nbytes(t));

    const int      n_sub             = QkBlock / HTP_TENSOR_TILE_K_PTQ1_0;
    const int64_t  tq_blocks_per_row = t->ne[0] / QkBlock;
    const int64_t  n_weight_tiles    = tq_blocks_per_row * n_sub;
    const int64_t  n_col_tiles       = hex_round_up(t->ne[1], 32) / 32;
    const size_t   matrix_size       = (size_t) n_col_tiles * n_weight_tiles * HTP_TENSOR_TILE_SIZE_PTQ1_0;
    const size_t   ct_bytes          = (size_t) n_weight_tiles * HTP_TENSOR_TILE_SIZE_PTQ1_0;
    const BlockT * src               = (const BlockT *) data;

    for (int64_t slice = 0; slice < t->ne[2] * t->ne[3]; ++slice) {
        const BlockT * src_slice = src + slice * t->ne[1] * tq_blocks_per_row;
        uint8_t *      dst_slice = (uint8_t *) t->data + slice * matrix_size;

        repack_parallel_for_ct(matrix_size, (int) n_col_tiles, [&](int ct0, int ct1) {
            uint8_t codes[QkBlock];
            for (int ct = ct0; ct < ct1; ++ct) {
                const int64_t r0         = (int64_t) ct * 32;
                const int     rows_in_ct = (int) (std::min)((int64_t) 32, t->ne[1] - r0);
                uint8_t *     ct_dst     = dst_slice + (size_t) ct * ct_bytes;

                for (int64_t bk = 0; bk < tq_blocks_per_row; ++bk) {
                    uint8_t * tile_base = ct_dst + (size_t) bk * n_sub * HTP_TENSOR_TILE_SIZE_PTQ1_0;
                    memset(tile_base, 0, (size_t) n_sub * HTP_TENSOR_TILE_SIZE_PTQ1_0);
                    for (int row = 0; row < rows_in_ct; ++row) {
                        const BlockT & blk = src_slice[(r0 + row) * tq_blocks_per_row + bk];
                        tq_block_decode(blk, codes);
                        for (int is = 0; is < n_sub; ++is) {
                            repack_ptq_codes_to_tile(codes + is * HTP_TENSOR_TILE_K_PTQ1_0, blk.d,
                                                     tile_base + (size_t) is * HTP_TENSOR_TILE_SIZE_PTQ1_0, row);
                        }
                    }
                }
            }
        });
    }
}

template <typename BlockT, int QkBlock>
static void repack_tiled_ptq(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    GGML_ASSERT(t->ne[0] % QkBlock == 0);
    GGML_ASSERT(offset + size <= ggml_nbytes(t));
    if (size == 0) {
        return;
    }

    const int    n_sub            = QkBlock / HTP_TENSOR_TILE_K_PTQ1_0;
    const size_t blocks_per_row   = (size_t) (t->ne[0] / QkBlock);
    const size_t blocks_per_slice = (size_t) t->ne[1] * blocks_per_row;
    const size_t n_weight_tiles   = blocks_per_row * n_sub;
    const size_t n_col_tiles      = (size_t) (hex_round_up(t->ne[1], 32) / 32);
    const size_t matrix_size      = n_col_tiles * n_weight_tiles * HTP_TENSOR_TILE_SIZE_PTQ1_0;

    const size_t ib0 = offset / sizeof(BlockT);
    const size_t ib1 = (offset + size + sizeof(BlockT) - 1) / sizeof(BlockT);

    for (size_t ib = ib0; ib < ib1; ++ib) {
        const size_t slice    = ib / blocks_per_slice;
        const size_t in_slice = ib % blocks_per_slice;
        const size_t r        = in_slice / blocks_per_row;
        const size_t bk       = in_slice % blocks_per_row;
        const size_t ct       = r / 32;
        const size_t row      = r % 32;

        const uint8_t * tile_base = (const uint8_t *) t->data + slice * matrix_size +
                                    (ct * n_weight_tiles + bk * n_sub) * HTP_TENSOR_TILE_SIZE_PTQ1_0;

        uint8_t codes[QkBlock];
        for (int is = 0; is < n_sub; ++is) {
            unpack_ptq_codes_from_tile(tile_base + (size_t) is * HTP_TENSOR_TILE_SIZE_PTQ1_0, (int) row,
                                       codes + is * HTP_TENSOR_TILE_K_PTQ1_0);
        }

        BlockT blk;
        tq_block_encode(codes, blk);
        memcpy(&blk.d, tile_base + 768 + 2 * row, sizeof(blk.d));

        const size_t blk_begin  = ib * sizeof(BlockT);
        const size_t copy_begin = (std::max)(blk_begin, offset);
        const size_t copy_end   = (std::min)(blk_begin + sizeof(BlockT), offset + size);
        memcpy((uint8_t *) data + (copy_begin - offset),
               (const uint8_t *) &blk + (copy_begin - blk_begin),
               copy_end - copy_begin);
    }
}

static inline void repack_tq_codes_to_tile(const uint8_t * c, ggml_fp16_t d, uint8_t * tile, int row) {
    // Pack 64 unpacked 2-bit codes (0..2) directly into 4 x 128B HVX tile planes without intermediate Q2_0 staging.
    for (int p = 0; p < 4; ++p) {
        uint32_t w0, w1, w2, w3;
        memcpy(&w0, c + 16 * p +  0, sizeof(w0));
        memcpy(&w1, c + 16 * p +  4, sizeof(w1));
        memcpy(&w2, c + 16 * p +  8, sizeof(w2));
        memcpy(&w3, c + 16 * p + 12, sizeof(w3));
        const uint32_t packed = w0 | (w1 << 2) | (w2 << 4) | (w3 << 6);
        memcpy(tile + p * 128 + 4 * row, &packed, sizeof(packed));
    }
    memcpy(tile + 512 + 2 * row, &d, sizeof(d));
}

template <typename BlockT, int QkBlock = QK_K>
static void repack_tq_tiled(ggml_tensor * t, const void * data, size_t size) {
    GGML_ASSERT(t->ne[0] % QkBlock == 0);
    GGML_ASSERT(size == ggml_nbytes(t));

    const int      n_sub             = QkBlock / QK2_0;
    const int64_t  tq_blocks_per_row = t->ne[0] / QkBlock;
    const int64_t  n_weight_tiles    = tq_blocks_per_row * n_sub;
    const int64_t  n_col_tiles       = hex_round_up(t->ne[1], 32) / 32;
    const size_t   matrix_size       = (size_t) n_col_tiles * n_weight_tiles * HTP_TENSOR_TILE_SIZE_Q2_0;
    const size_t   ct_bytes          = (size_t) n_weight_tiles * HTP_TENSOR_TILE_SIZE_Q2_0;
    const BlockT * src               = (const BlockT *) data;

    for (int64_t slice = 0; slice < t->ne[2] * t->ne[3]; ++slice) {
        const BlockT * src_slice = src + slice * t->ne[1] * tq_blocks_per_row;
        uint8_t *      dst_slice = (uint8_t *) t->data + slice * matrix_size;

        repack_parallel_for_ct(matrix_size, (int) n_col_tiles, [&](int ct0, int ct1) {
            uint8_t codes[QkBlock];
            for (int ct = ct0; ct < ct1; ++ct) {
                const int64_t r0         = (int64_t) ct * 32;
                const int     rows_in_ct = (int) (std::min)((int64_t) 32, t->ne[1] - r0);
                uint8_t *     ct_dst     = dst_slice + (size_t) ct * ct_bytes;

                if (rows_in_ct < 32 || HTP_TENSOR_TILE_SIZE_Q2_0 != 576) {
                    memset(ct_dst, 0, ct_bytes);
                }

                for (int64_t bk = 0; bk < tq_blocks_per_row; ++bk) {
                    uint8_t * tile_base = ct_dst + (size_t) bk * n_sub * HTP_TENSOR_TILE_SIZE_Q2_0;
                    for (int row = 0; row < rows_in_ct; ++row) {
                        const BlockT & blk = src_slice[(r0 + row) * tq_blocks_per_row + bk];
                        tq_block_decode(blk, codes);
                        for (int is = 0; is < n_sub; ++is) {
                            repack_tq_codes_to_tile(codes + is * QK2_0, blk.d,
                                                    tile_base + (size_t) is * HTP_TENSOR_TILE_SIZE_Q2_0, row);
                        }
                    }
                }
            }
        });
    }
}

template <typename BlockT, int QkBlock = QK_K>
static void repack_tiled_tq(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    GGML_ASSERT(t->ne[0] % QkBlock == 0);
    GGML_ASSERT(offset + size <= ggml_nbytes(t));
    if (size == 0) {
        return;
    }

    const int    n_sub            = QkBlock / QK2_0;
    const size_t blocks_per_row   = (size_t) (t->ne[0] / QkBlock);
    const size_t blocks_per_slice = (size_t) t->ne[1] * blocks_per_row;
    const size_t n_weight_tiles   = blocks_per_row * n_sub;
    const size_t n_col_tiles      = (size_t) (hex_round_up(t->ne[1], 32) / 32);
    const size_t matrix_size      = n_col_tiles * n_weight_tiles * HTP_TENSOR_TILE_SIZE_Q2_0;

    const size_t ib0 = offset / sizeof(BlockT);
    const size_t ib1 = (offset + size + sizeof(BlockT) - 1) / sizeof(BlockT);

    for (size_t ib = ib0; ib < ib1; ++ib) {
        const size_t slice    = ib / blocks_per_slice;
        const size_t in_slice = ib % blocks_per_slice;
        const size_t r        = in_slice / blocks_per_row;
        const size_t bk       = in_slice % blocks_per_row;
        const size_t ct       = r / 32;
        const size_t row      = r % 32;

        const uint8_t * tile_base = (const uint8_t *) t->data + slice * matrix_size +
                                    (ct * n_weight_tiles + bk * n_sub) * HTP_TENSOR_TILE_SIZE_Q2_0;

        uint8_t codes[QkBlock];
        for (int is = 0; is < n_sub; ++is) {
            const uint8_t * tile = tile_base + (size_t) is * HTP_TENSOR_TILE_SIZE_Q2_0;
            for (int group = 0; group < 16; ++group) {
                for (int byte = 0; byte < 4; ++byte) {
                    const uint8_t packed = tile[(group >> 2) * 128 + 4 * row + byte];
                    codes[is * QK2_0 + 4 * group + byte] = (packed >> (2 * (group & 3))) & 3;
                }
            }
        }

        BlockT blk;
        tq_block_encode(codes, blk);
        memcpy(&blk.d, tile_base + 512 + 2 * row, sizeof(blk.d));

        const size_t blk_begin  = ib * sizeof(BlockT);
        const size_t copy_begin = (std::max)(blk_begin, offset);
        const size_t copy_end   = (std::min)(blk_begin + sizeof(BlockT), offset + size);
        memcpy((uint8_t *) data + (copy_begin - offset),
               (const uint8_t *) &blk + (copy_begin - blk_begin),
               copy_end - copy_begin);
    }
}

// --- Codebook i-quants (IQ4_XS, IQ3, IQ2, IQ1) ---

// IQ4_XS -> IQ4_NL: both use the kvalues_iq4nl codebook and the same nibble order per 32 values, so every
// sub-block keeps its nibbles and gets d * (ls - 32) as its fp16 scale (same as dequantize_row_iq4_xs).
static void iq4_xs_to_iq4_nl(const block_iq4_xs * x, block_iq4_nl * y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++) {
        const float d = GGML_FP16_TO_FP32(x[i].d);
        for (int ib = 0; ib < QK_K / QK4_NL; ib++) {
            const int ls = ((x[i].scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((x[i].scales_h >> 2 * ib) & 3) << 4);
            block_iq4_nl * b = &y[i * (QK_K / QK4_NL) + ib];
            b->d = GGML_FP32_TO_FP16(d * (ls - 32));
            memcpy(b->qs, x[i].qs + ib * (QK4_NL / 2), QK4_NL / 2);
        }
    }
}

// IQ4_NL -> IQ4_XS for get_tensor. The super-block scale is the sub-block scale of largest magnitude over -32
// (the quantizer puts that sub-block at ls = 0), the others are rounded to it: this gives the original
// IQ4_XS bytes back for data that came from iq4_xs_to_iq4_nl.
static void iq4_nl_to_iq4_xs(const block_iq4_nl * x, block_iq4_xs * y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++) {
        const block_iq4_nl * xb = &x[i * (QK_K / QK4_NL)];

        float s[QK_K / QK4_NL];
        float smax = 0.0f;
        for (int ib = 0; ib < QK_K / QK4_NL; ib++) {
            s[ib] = GGML_FP16_TO_FP32(xb[ib].d);
            if (fabsf(s[ib]) > fabsf(smax)) {
                smax = s[ib];
            }
        }

        y[i].d = GGML_FP32_TO_FP16(smax / -32.0f);
        const float d  = GGML_FP16_TO_FP32(y[i].d);
        const float id = d != 0.0f ? 1.0f / d : 0.0f;

        y[i].scales_h = 0;
        memset(y[i].scales_l, 0, sizeof(y[i].scales_l));
        for (int ib = 0; ib < QK_K / QK4_NL; ib++) {
            const int ls = (std::min)(63, (std::max)(0, (int) lroundf(id * s[ib]) + 32));
            y[i].scales_l[ib / 2] |= (ls & 0xf) << 4 * (ib % 2);
            y[i].scales_h         |= (ls >> 4) << 2 * ib;
            memcpy(y[i].qs + ib * (QK4_NL / 2), xb[ib].qs, QK4_NL / 2);
        }
    }
}

// Direct single-pass repack of 256-weight superblocks (IQ4_XS, IQ3_XXS, IQ3_S) into Q4_0/IQ4_NL tiles
// without allocating a full-tensor intermediate block_iq4_nl buffer.
template <typename DecodeFn>
static void repack_superblocks_to_q4_0_tiled(ggml_tensor * t, const void * data, size_t size, DecodeFn && decode_sb) {
    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const int64_t ne2 = t->ne[2];
    const int64_t ne3 = t->ne[3];
    GGML_ASSERT(ne0 % QK_K == 0);
    GGML_ASSERT(size >= ggml_nbytes(t));

    const int64_t sb_per_row  = ne0 / QK_K;
    const int64_t n_k_tiles   = ne0 / 32;
    const int     n_col_tiles = hex_round_up(ne1, 32) / 32;
    const size_t  tile_size   = HTP_TENSOR_TILE_SIZE_Q4_0;
    const size_t  matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;
    const size_t  ct_bytes    = (size_t) n_k_tiles * tile_size;
    const size_t  sb_bytes    = ggml_row_size(t->type, QK_K);
    const size_t  row_bytes   = (size_t) sb_per_row * sb_bytes;
    const uint8_t * src_base  = (const uint8_t *) data;

    for (int64_t slice = 0; slice < ne2 * ne3; ++slice) {
        const uint8_t * src_slice = src_base + (size_t) slice * ne1 * row_bytes;
        uint8_t *       dst_slice = (uint8_t *) t->data + (size_t) slice * matrix_size;

        repack_parallel_for_ct(matrix_size, n_col_tiles, [&](int ct0, int ct1) {
            block_iq4_nl sub[QK_K / QK4_NL];
            for (int ct = ct0; ct < ct1; ++ct) {
                const int64_t r0         = (int64_t) ct * 32;
                const int     rows_in_ct = (int) (std::min)((int64_t) 32, ne1 - r0);
                uint8_t *     ct_dst     = dst_slice + (size_t) ct * ct_bytes;

                for (int64_t bk = 0; bk < sb_per_row; ++bk) {
                    uint8_t * tile_base = ct_dst + (size_t) bk * (QK_K / QK4_NL) * tile_size;
                    for (int row = 0; row < rows_in_ct; ++row) {
                        const uint8_t * sb_ptr = src_slice + (size_t) (r0 + row) * row_bytes + (size_t) bk * sb_bytes;
                        decode_sb(sb_ptr, sub);
                        for (int ib = 0; ib < QK_K / QK4_NL; ++ib) {
                            uint8_t *   tile_dst  = tile_base + (size_t) ib * tile_size;
                            ggml_half * scale_dst = (ggml_half *) (tile_dst + 512);
                            repack_4bit_wb_row(sub[ib].qs, tile_dst, row);
                            scale_dst[row] = sub[ib].d;
                        }
                    }
                    for (int row = rows_in_ct; row < 32; ++row) {
                        for (int ib = 0; ib < QK_K / QK4_NL; ++ib) {
                            uint8_t *   tile_dst  = tile_base + (size_t) ib * tile_size;
                            ggml_half * scale_dst = (ggml_half *) (tile_dst + 512);
                            for (int i = 0; i < 4; ++i) {
                                memset(tile_dst + i * 128 + row * 4, 0x88, 4);
                            }
                            scale_dst[row] = 0;
                        }
                    }
                }
            }
        });
    }
}

// repack iq4_xs data into the iq4_nl tiled layout (see htp_tiled_type)
static void repack_iq4_xs_tiled(ggml_tensor * t, const void * data, size_t size) {
    repack_superblocks_to_q4_0_tiled(t, data, size, [](const uint8_t * sb_ptr, block_iq4_nl * sub) {
        iq4_xs_to_iq4_nl((const block_iq4_xs *) sb_ptr, sub, 1);
    });
}

// Unpack one 256-weight superblock from Q4_0/IQ4_NL tiles into 8 stack block_iq4_nl blocks
static inline void unpack_q4_0_superblock_nl(const ggml_tensor * t, size_t ib, block_iq4_nl nl[QK_K / QK4_NL]) {
    const size_t sb_per_row   = (size_t) (t->ne[0] / QK_K);
    const size_t sb_per_slice = (size_t) t->ne[1] * sb_per_row;
    const size_t n_k_tiles    = sb_per_row * (QK_K / QK4_NL);
    const size_t n_col_tiles  = (size_t) (hex_round_up(t->ne[1], 32) / 32);
    const size_t matrix_size  = n_col_tiles * n_k_tiles * HTP_TENSOR_TILE_SIZE_Q4_0;

    const size_t slice    = ib / sb_per_slice;
    const size_t in_slice = ib % sb_per_slice;
    const size_t r        = in_slice / sb_per_row;
    const size_t bk       = in_slice % sb_per_row;
    const size_t ct       = r / 32;
    const size_t row      = r % 32;

    const uint8_t * tile_base = (const uint8_t *) t->data + slice * matrix_size +
                                (ct * n_k_tiles + bk * (QK_K / QK4_NL)) * HTP_TENSOR_TILE_SIZE_Q4_0;
    for (int sub = 0; sub < QK_K / QK4_NL; ++sub) {
        const uint8_t * tile_src = tile_base + (size_t) sub * HTP_TENSOR_TILE_SIZE_Q4_0;
        unpack_4bit_wb_row(nl[sub].qs, tile_src, (int) row);
        nl[sub].d = ((const ggml_half *) (tile_src + 512))[row];
    }
}

// Stream iq4_nl tiles of an iq4_xs tensor into iq4_xs blocks over [offset, offset + size)
static void repack_tiled_iq4_xs(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    GGML_ASSERT(t->ne[0] % QK_K == 0);
    GGML_ASSERT(offset + size <= ggml_nbytes(t));
    if (size == 0) {
        return;
    }

    const size_t ib0 = offset / sizeof(block_iq4_xs);
    const size_t ib1 = (offset + size + sizeof(block_iq4_xs) - 1) / sizeof(block_iq4_xs);

    for (size_t ib = ib0; ib < ib1; ++ib) {
        block_iq4_nl nl[QK_K / QK4_NL];
        unpack_q4_0_superblock_nl(t, ib, nl);

        block_iq4_xs xs;
        iq4_nl_to_iq4_xs(nl, &xs, 1);

        const size_t blk_begin  = ib * sizeof(block_iq4_xs);
        const size_t copy_begin = (std::max)(blk_begin, offset);
        const size_t copy_end   = (std::min)(blk_begin + sizeof(block_iq4_xs), offset + size);
        memcpy((uint8_t *) data + (copy_begin - offset),
               (const uint8_t *) &xs + (copy_begin - blk_begin),
               copy_end - copy_begin);
    }
}

// Codebook i-quants. Their grids only hold a few magnitudes, so every weight is a small integer code that the
// DSP maps to int8 through a per-type LUT (see HTP_TENSOR_TILE_SIZE_IQ2_XS / _IQ3_XXS in htp/htp-tensor.h):
//   IQ2_XXS / IQ2_XS / IQ2_S: magnitude index of 8, 25, 43 | sign << 2, one scale per 16
//   IQ1_S / IQ1_M:            2 * (grid + 1) + (delta > 0), the value 8 * (grid + delta), one scale per 16
//   IQ3_XXS / IQ3_S:          magnitude index | sign << 3, one scale per 32 (stored as IQ4_NL blocks)
// The codes and scales give the values of the dequantize_row_* functions (up to the fp16 rounding of the scales).

static inline uint8_t iq2_code(uint8_t grid, bool neg) {
    return (grid == 8 ? 0 : grid == 25 ? 1 : 2) | (neg ? 4 : 0);
}

static inline uint8_t iq1_code(int8_t grid, bool delta_neg) {
    return (uint8_t) (2 * (grid + 1) + (delta_neg ? 0 : 1));
}

static inline uint8_t iq3_xxs_code(uint8_t grid, bool neg) {
    return (grid == 62 ? 7 : (grid - 4) / 8) | (neg ? 8 : 0);
}

static inline uint8_t iq3_s_code(uint8_t grid, bool neg) {
    return ((grid - 1) / 2) | (neg ? 8 : 0);
}

// the codes of the grid entries, one code per byte, and the sign bits of the codes of 8 values
struct iq_code_tables {
    uint64_t iq2xxs[256];
    uint64_t iq2xs[512];
    uint64_t iq2s[1024];
    uint64_t iq1s[2048];
    uint32_t iq3xxs[256];
    uint32_t iq3s[512];
    uint64_t sign[256]; // 1 in byte j if bit j is set

    iq_code_tables() {
        fill(iq2xxs, iq2xxs_grid, [](uint8_t v) { return iq2_code(v, false); });
        fill(iq2xs,  iq2xs_grid,  [](uint8_t v) { return iq2_code(v, false); });
        fill(iq2s,   iq2s_grid,   [](uint8_t v) { return iq2_code(v, false); });
        fill(iq1s,   iq1s_grid,   [](uint8_t v) { return iq1_code((int8_t) v, true); });
        fill(iq3xxs, iq3xxs_grid, [](uint8_t v) { return iq3_xxs_code(v, false); });
        fill(iq3s,   iq3s_grid,   [](uint8_t v) { return iq3_s_code(v, false); });
        for (int i = 0; i < 256; i++) {
            uint8_t b[8];
            for (int j = 0; j < 8; j++) {
                b[j] = (i >> j) & 1;
            }
            memcpy(&sign[i], b, sizeof(b));
        }
    }

    template <typename T, int N, typename G, typename F>
    static void fill(T (&codes)[N], const G * grid, F && code_of) {
        static_assert(sizeof(T) == sizeof(G), "one code per grid value");
        for (int i = 0; i < N; i++) {
            uint8_t b[sizeof(T)];
            memcpy(b, grid + i, sizeof(b));
            for (uint8_t & v : b) {
                v = code_of(v);
            }
            memcpy(&codes[i], b, sizeof(b));
        }
    }

    static const iq_code_tables & get() {
        static const iq_code_tables tables;
        return tables;
    }
};

// one super-block of an IQ2 / IQ1 tensor: QK_K codes and QK_K / 16 scales
static inline void iq_lut3_decode_block(enum ggml_type type, const iq_code_tables & tab, const void * block, uint8_t * c, float * sc) {
    switch (type) {
        case GGML_TYPE_IQ2_XXS: {
            const block_iq2_xxs * x = (const block_iq2_xxs *) block;
            const float d = GGML_FP16_TO_FP32(x->d);
            for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
                uint32_t aux32[2];
                memcpy(aux32, x->qs + 4 * ib32, sizeof(aux32));
                const uint8_t * aux8 = (const uint8_t *) aux32;
                sc[2 * ib32 + 0] = sc[2 * ib32 + 1] = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
                for (int l = 0; l < 4; l++) {
                    const uint64_t v = tab.iq2xxs[aux8[l]] | (tab.sign[ksigns_iq2xs[(aux32[1] >> 7 * l) & 127]] << 2);
                    memcpy(c + 32 * ib32 + 8 * l, &v, sizeof(v));
                }
            }
        } break;

        case GGML_TYPE_IQ2_XS: {
            const block_iq2_xs * x = (const block_iq2_xs *) block;
            const float d = GGML_FP16_TO_FP32(x->d);
            for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
                sc[2 * ib32 + 0] = d * (0.5f + (x->scales[ib32] & 0xf)) * 0.25f;
                sc[2 * ib32 + 1] = d * (0.5f + (x->scales[ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; l++) {
                    const uint64_t v = tab.iq2xs[x->qs[4 * ib32 + l] & 511] | (tab.sign[ksigns_iq2xs[x->qs[4 * ib32 + l] >> 9]] << 2);
                    memcpy(c + 32 * ib32 + 8 * l, &v, sizeof(v));
                }
            }
        } break;

        case GGML_TYPE_IQ2_S: {
            const block_iq2_s * x = (const block_iq2_s *) block;
            const float d = GGML_FP16_TO_FP32(x->d);
            const uint8_t * qs    = x->qs;
            const uint8_t * signs = x->qs + QK_K / 8;
            for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
                sc[2 * ib32 + 0] = d * (0.5f + (x->scales[ib32] & 0xf)) * 0.25f;
                sc[2 * ib32 + 1] = d * (0.5f + (x->scales[ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; l++) {
                    const uint64_t v = tab.iq2s[qs[l] | (x->qh[ib32] << (8 - 2 * l) & 0x300)] | (tab.sign[signs[l]] << 2);
                    memcpy(c + 32 * ib32 + 8 * l, &v, sizeof(v));
                }
                qs    += 4;
                signs += 4;
            }
        } break;

        case GGML_TYPE_IQ1_S: {
            const block_iq1_s * x = (const block_iq1_s *) block;
            const float d = GGML_FP16_TO_FP32(x->d);
            for (int ib = 0; ib < QK_K / 32; ib++) {
                const uint16_t qh = x->qh[ib];
                sc[2 * ib + 0] = sc[2 * ib + 1] = d * (2 * ((qh >> 12) & 7) + 1) / 8;
                for (int l = 0; l < 4; l++) {
                    const uint64_t v = tab.iq1s[x->qs[4 * ib + l] | (((qh >> 3 * l) & 7) << 8)] | (qh & 0x8000 ? 0 : tab.sign[0xff]);
                    memcpy(c + 32 * ib + 8 * l, &v, sizeof(v));
                }
            }
        } break;

        case GGML_TYPE_IQ1_M: {
            const block_iq1_m * x = (const block_iq1_m *) block;
            const uint16_t * sc16 = (const uint16_t *) x->scales;
            iq1m_scale_t scale;
            scale.u16 = (sc16[0] >> 12) | ((sc16[1] >> 8) & 0x00f0) | ((sc16[2] >> 4) & 0x0f00) | (sc16[3] & 0xf000);
            const float d = GGML_FP16_TO_FP32(scale.f16);
            const uint8_t * qs = x->qs;
            const uint8_t * qh = x->qh;
            for (int ib = 0; ib < QK_K / 32; ib++) {
                sc[2 * ib + 0] = d * (2 * ((sc16[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1) / 8;
                sc[2 * ib + 1] = d * (2 * ((sc16[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1) / 8;
                const uint16_t idx[4] = {
                    (uint16_t) (qs[0] | ((qh[0] << 8) & 0x700)), (uint16_t) (qs[1] | ((qh[0] << 4) & 0x700)),
                    (uint16_t) (qs[2] | ((qh[1] << 8) & 0x700)), (uint16_t) (qs[3] | ((qh[1] << 4) & 0x700)),
                };
                const bool delta_neg[4] = { (qh[0] & 0x08) != 0, (qh[0] & 0x80) != 0, (qh[1] & 0x08) != 0, (qh[1] & 0x80) != 0 };
                for (int l = 0; l < 4; l++) {
                    const uint64_t v = tab.iq1s[idx[l]] | (delta_neg[l] ? 0 : tab.sign[0xff]);
                    memcpy(c + 32 * ib + 8 * l, &v, sizeof(v));
                }
                qs += 4;
                qh += 2;
            }
        } break;

        default:
            GGML_ABORT("ggml-hex: %s is not a 3-bit codebook type", ggml_type_name(type));
    }
}

// IQ2_XS / IQ2_S / IQ1 data into the Q3_K tile layout with a 3-bit code (see HTP_TENSOR_TILE_SIZE_IQ2_XS)
static void repack_iq_lut3_tiled(ggml_tensor * t, const void * data, size_t size) {
    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const int64_t ne2 = t->ne[2];
    const int64_t ne3 = t->ne[3];

    GGML_ASSERT(ne0 % QK_K == 0);
    GGML_ASSERT(size >= ggml_nbytes(t));

    const int    n_col_tiles = hex_round_up(ne1, 32) / 32;
    const int    n_k_tiles   = ne0 / 32;
    const int    n_sb        = (int) (ne0 / QK_K);
    const size_t tile_size   = HTP_TENSOR_TILE_SIZE_IQ2_XS;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;
    const size_t ct_bytes    = (size_t) n_k_tiles * tile_size;
    const size_t row_size    = ggml_row_size(t->type, ne0);
    const size_t block_size  = ggml_type_size(t->type);
    const iq_code_tables & tab = iq_code_tables::get();

    for (int64_t i23 = 0; i23 < ne2 * ne3; i23++) {
        uint8_t * matrix_dst = (uint8_t *) t->data + i23 * matrix_size;

        repack_parallel_for_ct(matrix_size, n_col_tiles, [&](int ct0, int ct1) {
            uint8_t codes[QK_K];
            float   scales[QK_K / 16];

            for (int ct = ct0; ct < ct1; ct++) {
                const int64_t r0 = (int64_t) ct * 32;
                const int rows_in_ct = (int) (std::min)((int64_t) 32, ne1 - r0);
                uint8_t * ct_dst = matrix_dst + (size_t) ct * ct_bytes;
                if (rows_in_ct < 32) {
                    // the padding rows are zero
                    memset(ct_dst, 0, ct_bytes);
                }

                for (int sb = 0; sb < n_sb; sb++) {
                    uint8_t * sb_dst = ct_dst + (size_t) sb * 8 * tile_size;
                    for (int row = 0; row < rows_in_ct; row++) {
                        const uint8_t * blk = (const uint8_t *) data + (i23 * ne1 + r0 + row) * row_size + (size_t) sb * block_size;
                        iq_lut3_decode_block(t->type, tab, blk, codes, scales);

                        for (int lk = 0; lk < 8; lk++) {
                            uint8_t   * tile  = sb_dst + (size_t) lk * tile_size;
                            uint8_t   * lo_pl = tile;
                            uint8_t   * hi_pl = tile + 256;
                            ggml_half * sc_pl = (ggml_half *) (tile + 384);

                            // 4 codes at a time, one per byte
                            uint32_t w[8];
                            memcpy(w, &codes[lk * 32], sizeof(w));
                            uint32_t lo[2] = { 0, 0 };
                            uint32_t hi    = 0;
                            for (int g = 0; g < 8; g++) {
                                lo[g >> 2] |= (w[g] & 0x03030303u) << ((g & 3) * 2);
                                hi         |= ((w[g] >> 2) & 0x01010101u) << g;
                            }
                            memcpy(lo_pl + row * 4,       &lo[0], sizeof(uint32_t));
                            memcpy(lo_pl + row * 4 + 128, &lo[1], sizeof(uint32_t));
                            memcpy(hi_pl + row * 4,       &hi,    sizeof(uint32_t));
                            sc_pl[row]      = GGML_FP32_TO_FP16(scales[lk * 2 + 0]);
                            sc_pl[32 + row] = GGML_FP32_TO_FP16(scales[lk * 2 + 1]);
                        }
                    }
                }
            }
        });
    }
}

// --- IQ2_XXS (lossless 264 B tile: 32 rows x 8 B of qs + 4 FP16 d for rows 4*kt_local..4*kt_local+3) ---

#define IQ2_XXS_QS_PER_KT   4
#define IQ2_XXS_QS_PL_BYTES 256
#define IQ2_XXS_D_PER_KT    4

static void repack_iq2_xxs_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_kquant_to_tiled_grid<block_iq2_xxs>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_IQ2_XXS,
        [](uint8_t * tile, const block_iq2_xxs * b, int row, int kt_local) {
            ggml_half * dd_pl = (ggml_half *) (tile + IQ2_XXS_QS_PL_BYTES);
            memcpy(tile + row * sizeof(uint16_t) * IQ2_XXS_QS_PER_KT, &b->qs[kt_local * IQ2_XXS_QS_PER_KT],
                   sizeof(uint16_t) * IQ2_XXS_QS_PER_KT);
            if (row / IQ2_XXS_D_PER_KT == kt_local) {
                dd_pl[row % IQ2_XXS_D_PER_KT] = b->d;
            }
        });
}

static void repack_tiled_iq2_xxs(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_kquant_from_tiled_grid<block_iq2_xxs>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_IQ2_XXS,
        [](block_iq2_xxs * b, const uint8_t * sb_tiles, size_t tile_size, int row) {
            for (int kt_local = 0; kt_local < QK_K / 32; kt_local++) {
                const uint8_t *   tile  = sb_tiles + kt_local * tile_size;
                const ggml_half * dd_pl = (const ggml_half *) (tile + IQ2_XXS_QS_PL_BYTES);
                memcpy(&b->qs[kt_local * IQ2_XXS_QS_PER_KT], tile + row * sizeof(uint16_t) * IQ2_XXS_QS_PER_KT,
                       sizeof(uint16_t) * IQ2_XXS_QS_PER_KT);
                if (row / IQ2_XXS_D_PER_KT == kt_local) {
                    b->d = dd_pl[row % IQ2_XXS_D_PER_KT];
                }
            }
        });
}

// --- NVFP4 (576 B tile: 4-K-grouped wb nibbles + 2 UE4M3 scales per row, one block-64 = 2 k-tiles) ---

#define NVFP4_TILE_NIBBLE_BYTES 512
#define NVFP4_KT_PER_BLOCK      (QK_NVFP4 / 32)
#define NVFP4_SUB_PER_KT        (32 / QK_NVFP4_SUB)

static inline void repack_nvfp4_wb_row(const uint8_t * qs, uint8_t * tile_dst, int row) {
    for (int u = 0; u < NVFP4_SUB_PER_KT; ++u) {
        const uint8_t * qs_sub = qs + u * (QK_NVFP4_SUB / 2);
        for (int j = 0; j < 4; ++j) {
            tile_dst[(2 * u + 0) * 128 + row * 4 + j] = (uint8_t) (((qs_sub[4 + j] & 0x0F) << 4) | (qs_sub[j] & 0x0F));
            tile_dst[(2 * u + 1) * 128 + row * 4 + j] = (uint8_t) ((qs_sub[4 + j] & 0xF0) | (qs_sub[j] >> 4));
        }
    }
}

static inline void unpack_nvfp4_wb_row(uint8_t * qs, const uint8_t * tile_src, int row) {
    for (int u = 0; u < NVFP4_SUB_PER_KT; ++u) {
        uint8_t * qs_sub = qs + u * (QK_NVFP4_SUB / 2);
        for (int j = 0; j < 4; ++j) {
            const uint8_t p0 = tile_src[(2 * u + 0) * 128 + row * 4 + j];
            const uint8_t p1 = tile_src[(2 * u + 1) * 128 + row * 4 + j];
            qs_sub[j]     = (uint8_t) ((p0 & 0x0F) | ((p1 & 0x0F) << 4));
            qs_sub[4 + j] = (uint8_t) ((p0 >> 4)   | (p1 & 0xF0));
        }
    }
}

static void repack_nvfp4_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(t->ne[0] % QK_NVFP4 == 0);
    GGML_UNUSED(size);

    const block_nvfp4 * src = (const block_nvfp4 *) data;
    const int64_t blocks_per_row = t->ne[0] / QK_NVFP4;
    const int64_t n_k_tiles      = blocks_per_row * NVFP4_KT_PER_BLOCK;
    const int64_t n_col_tiles    = hex_round_up(t->ne[1], 32) / 32;
    const size_t  matrix_size    = (size_t) n_col_tiles * n_k_tiles * HTP_TENSOR_TILE_SIZE_NVFP4;
    const size_t  ct_bytes       = (size_t) n_k_tiles * HTP_TENSOR_TILE_SIZE_NVFP4;

    for (int64_t slice = 0; slice < t->ne[2] * t->ne[3]; ++slice) {
        const block_nvfp4 * src_slice = src + slice * t->ne[1] * blocks_per_row;
        uint8_t * dst_slice = (uint8_t *) t->data + slice * matrix_size;

        repack_parallel_for_ct(matrix_size, (int) n_col_tiles, [&](int ct0, int ct1) {
            for (int ct = ct0; ct < ct1; ++ct) {
                const int64_t r0 = (int64_t) ct * 32;
                const int rows_in_ct = (int) (std::min)((int64_t) 32, t->ne[1] - r0);
                uint8_t * ct_dst = dst_slice + (size_t) ct * ct_bytes;

                for (int64_t blk = 0; blk < blocks_per_row; ++blk) {
                    uint8_t * blk_tiles = ct_dst + (size_t) (blk * NVFP4_KT_PER_BLOCK) * HTP_TENSOR_TILE_SIZE_NVFP4;
                    memset(blk_tiles, 0, (size_t) NVFP4_KT_PER_BLOCK * HTP_TENSOR_TILE_SIZE_NVFP4);
                    for (int row = 0; row < rows_in_ct; ++row) {
                        const block_nvfp4 & b = src_slice[(r0 + row) * blocks_per_row + blk];
                        for (int h = 0; h < NVFP4_KT_PER_BLOCK; ++h) {
                            uint8_t * tile = blk_tiles + (size_t) h * HTP_TENSOR_TILE_SIZE_NVFP4;
                            repack_nvfp4_wb_row(b.qs + h * 16, tile, row);
                            for (int u = 0; u < NVFP4_SUB_PER_KT; ++u) {
                                tile[NVFP4_TILE_NIBBLE_BYTES + u * 32 + row] = b.d[h * NVFP4_SUB_PER_KT + u];
                            }
                        }
                    }
                }
            }
        });
    }
}

// IQ3_XXS / IQ3_S data as IQ4_NL blocks of 4-bit codes, one block per 32 values
static void iq_lut4_to_iq4_nl(enum ggml_type type, const void * data, int64_t nb, block_iq4_nl * y) {
    const iq_code_tables & tab = iq_code_tables::get();

    for (int64_t i = 0; i < nb; i++) {
        uint64_t c[QK_K / 8];
        float    db[QK_K / 32];

        if (type == GGML_TYPE_IQ3_XXS) {
            const block_iq3_xxs * x = (const block_iq3_xxs *) data + i;
            const float d = GGML_FP16_TO_FP32(x->d);
            const uint8_t * qs = x->qs;
            const uint8_t * scales_and_signs = x->qs + QK_K / 4;
            for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
                uint32_t aux32;
                memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(aux32));
                db[ib32] = d * (0.5f + (aux32 >> 28)) * 0.5f;
                for (int l = 0; l < 4; l++) {
                    c[4 * ib32 + l] = tab.iq3xxs[qs[2 * l + 0]] | ((uint64_t) tab.iq3xxs[qs[2 * l + 1]] << 32) |
                        (tab.sign[ksigns_iq2xs[(aux32 >> 7 * l) & 127]] << 3);
                }
                qs += 8;
            }
        } else {
            GGML_ASSERT(type == GGML_TYPE_IQ3_S);
            const block_iq3_s * x = (const block_iq3_s *) data + i;
            const float d = GGML_FP16_TO_FP32(x->d);
            const uint8_t * qs    = x->qs;
            const uint8_t * qh    = x->qh;
            const uint8_t * signs = x->signs;
            for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
                db[ib32] = d * (1 + 2 * ((x->scales[ib32 / 2] >> 4 * (ib32 % 2)) & 0xf));
                for (int l = 0; l < 4; l++) {
                    const uint32_t g1 = tab.iq3s[qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)];
                    const uint32_t g2 = tab.iq3s[qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)];
                    c[4 * ib32 + l] = g1 | ((uint64_t) g2 << 32) | (tab.sign[signs[l]] << 3);
                }
                qh    += 1;
                qs    += 8;
                signs += 4;
            }
        }

        for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
            block_iq4_nl * b = &y[i * (QK_K / 32) + ib32];
            b->d = GGML_FP32_TO_FP16(db[ib32]);
            const uint64_t q[2] = { c[4 * ib32 + 0] | (c[4 * ib32 + 2] << 4), c[4 * ib32 + 1] | (c[4 * ib32 + 3] << 4) };
            memcpy(b->qs, q, sizeof(q));
        }
    }
}

// IQ3 data into the IQ4_NL tile layout with 4-bit codes (see HTP_TENSOR_TILE_SIZE_IQ3_XXS)
static void repack_iq_lut4_tiled(ggml_tensor * t, const void * data, size_t size) {
    const enum ggml_type type = t->type;
    repack_superblocks_to_q4_0_tiled(t, data, size, [type](const uint8_t * sb_ptr, block_iq4_nl * sub) {
        iq_lut4_to_iq4_nl(type, sb_ptr, 1, sub);
    });
}

// --- read-back of the codebook tiles ---
// The grid indices are found again from the codes (every code pattern of a valid block is a grid entry), the
// signs from their 7-bit parity index, and the scales as in the quantizers: the largest sub-block scale at the
// largest ls. The blocks dequantize to the tile values up to the fp16 rounding of the tile scales.

// grid entry -> index, keyed by bits_per_value-bit codes of its n_values values
struct iq_grid_index {
    std::vector<int16_t> idx;

    template <typename T, typename F>
    iq_grid_index(const T * grid, int n_entries, int n_values, int bits_per_value, F code_of) :
        idx((size_t) 1 << (n_values * bits_per_value), -1) {
        for (int i = 0; i < n_entries; i++) {
            const uint8_t * v = (const uint8_t *) (grid + i);
            uint32_t key = 0;
            for (int j = 0; j < n_values; j++) {
                key |= (uint32_t) code_of(v[j]) << (j * bits_per_value);
            }
            idx[key] = (int16_t) i;
        }
    }

    int find(const uint8_t * codes, int n_values, int bits_per_value) const {
        uint32_t key = 0;
        for (int j = 0; j < n_values; j++) {
            key |= (uint32_t) codes[j] << (j * bits_per_value);
        }
        const int i = idx[key];
        GGML_ASSERT(i >= 0 && "ggml-hex: code pattern is not a grid entry");
        return i;
    }
};

static uint8_t iq2_mag_code(uint8_t v)  { return iq2_code(v, false); }
static uint8_t iq1_grid_code(uint8_t v) { return (uint8_t) ((int8_t) v + 1); }
static uint8_t iq3_xxs_mag_code(uint8_t v) { return iq3_xxs_code(v, false); }
static uint8_t iq3_s_mag_code(uint8_t v)   { return iq3_s_code(v, false); }

// 8 sign bits (bit j set: value j negative) -> the 7-bit ksigns_iq2xs index
static int iq_sign_index(uint8_t signs) {
    static const std::vector<int8_t> index = [] {
        std::vector<int8_t> r(256, -1);
        for (int i = 0; i < 128; i++) {
            r[ksigns_iq2xs[i]] = (int8_t) i;
        }
        return r;
    }();
    GGML_ASSERT(index[signs] >= 0 && "ggml-hex: sign pattern has odd parity");
    return index[signs];
}

// scales s[j] = d * (2 * ls[j] + 1) * mult with ls in [0, ls_max]
static void iq_recover_odd_scales(const float * s, int n, int ls_max, float mult, ggml_half * d_out, int * ls) {
    float smax = 0.0f;
    for (int j = 0; j < n; j++) {
        smax = (std::max)(smax, s[j]);
    }
    *d_out = GGML_FP32_TO_FP16(smax / ((2 * ls_max + 1) * mult));
    const float d = GGML_FP16_TO_FP32(*d_out);
    for (int j = 0; j < n; j++) {
        const int l = d > 0.0f ? (int) lroundf((s[j] / (d * mult) - 1.0f) / 2.0f) : 0;
        ls[j] = (std::min)(ls_max, (std::max)(0, l));
    }
}

// one row of codes (ne0) and per-16 scales back into IQ2 / IQ1 blocks
static void iq_lut3_encode_row(enum ggml_type type, const uint8_t * codes, const float * scales, int64_t ne0, void * row) {
    static const iq_grid_index iq2xxs_index(iq2xxs_grid, 256,  8, 2, iq2_mag_code);
    static const iq_grid_index iq2xs_index (iq2xs_grid,  512,  8, 2, iq2_mag_code);
    static const iq_grid_index iq2s_index  (iq2s_grid,   1024, 8, 2, iq2_mag_code);
    static const iq_grid_index iq1s_index  (iq1s_grid,   2048, 8, 2, iq1_grid_code);

    for (int64_t i = 0; i < ne0 / QK_K; i++) {
        const uint8_t * c  = codes  + i * QK_K;
        const float   * sc = scales + i * (QK_K / 16);

        // magnitude / grid codes and sign bits of the 8 values starting at e
        auto grid_codes = [&](int e, uint8_t * g8, uint8_t * signs) {
            *signs = 0;
            for (int j = 0; j < 8; j++) {
                if (type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M) {
                    g8[j] = c[e + j] >> 1;  // grid + 1
                } else {
                    g8[j] = c[e + j] & 3;
                    *signs |= (uint8_t) (((c[e + j] >> 2) & 1) << j);
                }
            }
        };

        switch (type) {
            case GGML_TYPE_IQ2_XXS: {
                block_iq2_xxs * x = (block_iq2_xxs *) row + i;
                float s32[QK_K / 32];
                int   ls[QK_K / 32];
                for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
                    s32[ib32] = sc[2 * ib32];
                }
                iq_recover_odd_scales(s32, QK_K / 32, 15, 0.125f, &x->d, ls);
                for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
                    uint32_t aux32[2] = { 0, (uint32_t) ls[ib32] << 28 };
                    uint8_t * aux8 = (uint8_t *) aux32;
                    for (int l = 0; l < 4; l++) {
                        uint8_t g8[8], signs;
                        grid_codes(32 * ib32 + 8 * l, g8, &signs);
                        aux8[l] = (uint8_t) iq2xxs_index.find(g8, 8, 2);
                        aux32[1] |= (uint32_t) iq_sign_index(signs) << (7 * l);
                    }
                    memcpy(x->qs + 4 * ib32, aux32, sizeof(aux32));
                }
            } break;

            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ2_S: {
                int ls[QK_K / 16];
                ggml_half d;
                iq_recover_odd_scales(sc, QK_K / 16, 15, 0.125f, &d, ls);
                if (type == GGML_TYPE_IQ2_XS) {
                    block_iq2_xs * x = (block_iq2_xs *) row + i;
                    x->d = d;
                    for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
                        x->scales[ib32] = (uint8_t) (ls[2 * ib32] | (ls[2 * ib32 + 1] << 4));
                        for (int l = 0; l < 4; l++) {
                            uint8_t g8[8], signs;
                            grid_codes(32 * ib32 + 8 * l, g8, &signs);
                            x->qs[4 * ib32 + l] = (uint16_t) (iq2xs_index.find(g8, 8, 2) | (iq_sign_index(signs) << 9));
                        }
                    }
                } else {
                    block_iq2_s * x = (block_iq2_s *) row + i;
                    x->d = d;
                    memset(x->qh, 0, sizeof(x->qh));
                    uint8_t * signs_out = x->qs + QK_K / 8;
                    for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
                        x->scales[ib32] = (uint8_t) (ls[2 * ib32] | (ls[2 * ib32 + 1] << 4));
                        for (int l = 0; l < 4; l++) {
                            uint8_t g8[8], signs;
                            grid_codes(32 * ib32 + 8 * l, g8, &signs);
                            const int gi = iq2s_index.find(g8, 8, 2);
                            x->qs[4 * ib32 + l]      = (uint8_t) (gi & 0xff);
                            x->qh[ib32]             |= (uint8_t) ((gi >> 8) << (2 * l));
                            signs_out[4 * ib32 + l]  = signs;
                        }
                    }
                }
            } break;

            case GGML_TYPE_IQ1_S: {
                block_iq1_s * x = (block_iq1_s *) row + i;
                float s32[QK_K / 32];
                int   ls[QK_K / 32];
                for (int ib = 0; ib < QK_K / 32; ib++) {
                    s32[ib] = sc[2 * ib];
                }
                iq_recover_odd_scales(s32, QK_K / 32, 7, 0.125f, &x->d, ls);
                for (int ib = 0; ib < QK_K / 32; ib++) {
                    // the delta sign is shared by the 32 values: bit 0 of the code
                    uint16_t qh = (uint16_t) ((ls[ib] << 12) | ((c[32 * ib] & 1) ? 0 : 0x8000));
                    for (int l = 0; l < 4; l++) {
                        uint8_t g8[8], unused;
                        grid_codes(32 * ib + 8 * l, g8, &unused);
                        const int gi = iq1s_index.find(g8, 8, 2);
                        x->qs[4 * ib + l] = (uint8_t) (gi & 0xff);
                        qh |= (uint16_t) ((gi >> 8) << (3 * l));
                    }
                    x->qh[ib] = qh;
                }
            } break;

            case GGML_TYPE_IQ1_M: {
                block_iq1_m * x = (block_iq1_m *) row + i;
                int ls[QK_K / 16];
                iq1m_scale_t scale;
                iq_recover_odd_scales(sc, QK_K / 16, 7, 0.125f, &scale.f16, ls);
                uint16_t * sc16 = (uint16_t *) x->scales;
                memset(x->scales, 0, sizeof(x->scales));
                memset(x->qh, 0, sizeof(x->qh));
                for (int ib = 0; ib < QK_K / 32; ib++) {
                    sc16[ib / 2] |= (uint16_t) ((ls[2 * ib] | (ls[2 * ib + 1] << 3)) << (6 * (ib % 2)));
                    for (int l = 0; l < 4; l++) {
                        uint8_t g8[8], unused;
                        grid_codes(32 * ib + 8 * l, g8, &unused);
                        const int gi = iq1s_index.find(g8, 8, 2);
                        const bool delta_neg = (c[32 * ib + 8 * l] & 1) == 0;
                        x->qs[4 * ib + l] = (uint8_t) (gi & 0xff);
                        x->qh[2 * ib + l / 2] |= (uint8_t) (((gi >> 8) | (delta_neg ? 0x08 : 0)) << (4 * (l % 2)));
                    }
                }
                for (int j = 0; j < 4; j++) {
                    sc16[j] |= (uint16_t) (((scale.u16 >> (4 * j)) & 0xf) << 12);
                }
            } break;

            default:
                GGML_ABORT("ggml-hex: %s is not a 3-bit codebook type", ggml_type_name(type));
        }
    }
}

// IQ4_NL blocks of 4-bit codes back into IQ3_XXS / IQ3_S blocks
static void iq_lut4_from_iq4_nl(enum ggml_type type, const block_iq4_nl * y, int64_t nb, void * data) {
    static const iq_grid_index iq3xxs_index(iq3xxs_grid, 256, 4, 3, iq3_xxs_mag_code);
    static const iq_grid_index iq3s_index  (iq3s_grid,   512, 4, 3, iq3_s_mag_code);

    for (int64_t i = 0; i < nb; i++) {
        uint8_t c[QK_K];
        float   db[QK_K / 32];
        int     ls[QK_K / 32];
        for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
            const block_iq4_nl * b = &y[i * (QK_K / 32) + ib32];
            db[ib32] = GGML_FP16_TO_FP32(b->d);
            for (int j = 0; j < 16; j++) {
                c[32 * ib32 + j]      = b->qs[j] & 0xf;
                c[32 * ib32 + j + 16] = b->qs[j] >> 4;
            }
        }

        // magnitudes and sign bits of the 8 values starting at e
        auto split = [&](int e, uint8_t * m8, uint8_t * signs) {
            *signs = 0;
            for (int j = 0; j < 8; j++) {
                m8[j]   = c[e + j] & 7;
                *signs |= (uint8_t) (((c[e + j] >> 3) & 1) << j);
            }
        };

        if (type == GGML_TYPE_IQ3_XXS) {
            block_iq3_xxs * x = (block_iq3_xxs *) data + i;
            iq_recover_odd_scales(db, QK_K / 32, 15, 0.25f, &x->d, ls);
            uint8_t * qs = x->qs;
            uint8_t * scales_and_signs = x->qs + QK_K / 4;
            for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
                uint32_t aux32 = (uint32_t) ls[ib32] << 28;
                for (int l = 0; l < 4; l++) {
                    uint8_t m8[8], signs;
                    split(32 * ib32 + 8 * l, m8, &signs);
                    qs[2 * l + 0] = (uint8_t) iq3xxs_index.find(m8 + 0, 4, 3);
                    qs[2 * l + 1] = (uint8_t) iq3xxs_index.find(m8 + 4, 4, 3);
                    aux32 |= (uint32_t) iq_sign_index(signs) << (7 * l);
                }
                memcpy(scales_and_signs + 4 * ib32, &aux32, sizeof(aux32));
                qs += 8;
            }
        } else {
            GGML_ASSERT(type == GGML_TYPE_IQ3_S);
            block_iq3_s * x = (block_iq3_s *) data + i;
            iq_recover_odd_scales(db, QK_K / 32, 15, 1.0f, &x->d, ls);
            memset(x->qh, 0, sizeof(x->qh));
            memset(x->scales, 0, sizeof(x->scales));
            for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
                x->scales[ib32 / 2] |= (uint8_t) (ls[ib32] << (4 * (ib32 % 2)));
                for (int l = 0; l < 4; l++) {
                    uint8_t m8[8], signs;
                    split(32 * ib32 + 8 * l, m8, &signs);
                    const int g1 = iq3s_index.find(m8 + 0, 4, 3);
                    const int g2 = iq3s_index.find(m8 + 4, 4, 3);
                    x->qs[8 * ib32 + 2 * l + 0] = (uint8_t) (g1 & 0xff);
                    x->qs[8 * ib32 + 2 * l + 1] = (uint8_t) (g2 & 0xff);
                    x->qh[ib32] |= (uint8_t) (((g1 >> 8) << (2 * l)) | ((g2 >> 8) << (2 * l + 1)));
                    x->signs[4 * ib32 + l] = signs;
                }
            }
        }
    }
}

// Stream tiles of an IQ2 / IQ1 / IQ3 tensor into blocks over [offset, offset + size)
static void repack_tiled_iq_codebook(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    GGML_ASSERT(t->ne[0] % QK_K == 0);
    GGML_ASSERT(offset + size <= ggml_nbytes(t));
    if (size == 0) {
        return;
    }

    const size_t sb_bytes = ggml_type_size(t->type);
    GGML_ASSERT(sb_bytes <= 128u);
    const size_t ib0 = offset / sb_bytes;
    const size_t ib1 = (offset + size + sb_bytes - 1) / sb_bytes;

    alignas(8) uint8_t sb_buf[128];

    if (t->type == GGML_TYPE_IQ3_XXS || t->type == GGML_TYPE_IQ3_S) {
        for (size_t ib = ib0; ib < ib1; ++ib) {
            block_iq4_nl nl[QK_K / QK4_NL];
            unpack_q4_0_superblock_nl(t, ib, nl);
            iq_lut4_from_iq4_nl(t->type, nl, 1, sb_buf);

            const size_t blk_begin  = ib * sb_bytes;
            const size_t copy_begin = (std::max)(blk_begin, offset);
            const size_t copy_end   = (std::min)(blk_begin + sb_bytes, offset + size);
            memcpy((uint8_t *) data + (copy_begin - offset),
                   sb_buf + (copy_begin - blk_begin),
                   copy_end - copy_begin);
        }
    } else {
        const size_t sb_per_row   = (size_t) (t->ne[0] / QK_K);
        const size_t sb_per_slice = (size_t) t->ne[1] * sb_per_row;
        const size_t n_k_tiles    = (size_t) (t->ne[0] / 32);
        const size_t n_col_tiles  = (size_t) (hex_round_up(t->ne[1], 32) / 32);
        const size_t tile_size    = HTP_TENSOR_TILE_SIZE_IQ2_XS;
        const size_t matrix_size  = n_col_tiles * n_k_tiles * tile_size;

        uint8_t codes[QK_K];
        float   scales[QK_K / 16];

        for (size_t ib = ib0; ib < ib1; ++ib) {
            const size_t slice    = ib / sb_per_slice;
            const size_t in_slice = ib % sb_per_slice;
            const size_t r        = in_slice / sb_per_row;
            const size_t bk       = in_slice % sb_per_row;
            const size_t ct       = r / 32;
            const size_t row      = r % 32;

            const uint8_t * tile_base = (const uint8_t *) t->data + slice * matrix_size +
                                        (ct * n_k_tiles + bk * 8) * tile_size;
            for (int sub_kt = 0; sub_kt < 8; ++sub_kt) {
                const uint8_t   * tile  = tile_base + (size_t) sub_kt * tile_size;
                const uint8_t   * lo_pl = tile;
                const uint8_t   * hi_pl = tile + 256;
                const ggml_half * sc_pl = (const ggml_half *) (tile + 384);
                for (int lk = 0; lk < 32; ++lk) {
                    const int g   = lk >> 2;
                    const int pos = (int) row * 4 + (lk & 3);
                    codes[sub_kt * 32 + lk] = (uint8_t) (((lo_pl[(g >> 2) * 128 + pos] >> ((g & 3) * 2)) & 3) |
                                                         (((hi_pl[pos] >> g) & 1) << 2));
                }
                for (int sub = 0; sub < 2; ++sub) {
                    scales[sub_kt * 2 + sub] = GGML_FP16_TO_FP32(sc_pl[sub * 32 + row]);
                }
            }
            iq_lut3_encode_row(t->type, codes, scales, QK_K, sb_buf);

            const size_t blk_begin  = ib * sb_bytes;
            const size_t copy_begin = (std::max)(blk_begin, offset);
            const size_t copy_end   = (std::min)(blk_begin + sb_bytes, offset + size);
            memcpy((uint8_t *) data + (copy_begin - offset),
                   sb_buf + (copy_begin - blk_begin),
                   copy_end - copy_begin);
        }
    }
}

static void repack_tiled_nvfp4(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    GGML_ASSERT(t->ne[0] % QK_NVFP4 == 0);
    GGML_ASSERT(offset + size <= ggml_nbytes(t));
    if (size == 0) {
        return;
    }

    const size_t blocks_per_row   = t->ne[0] / QK_NVFP4;
    const size_t blocks_per_slice = t->ne[1] * blocks_per_row;
    const size_t n_k_tiles        = blocks_per_row * NVFP4_KT_PER_BLOCK;
    const size_t n_col_tiles      = hex_round_up(t->ne[1], 32) / 32;
    const size_t matrix_size      = n_col_tiles * n_k_tiles * HTP_TENSOR_TILE_SIZE_NVFP4;

    const size_t first_block = offset / sizeof(block_nvfp4);
    const size_t end_block   = (offset + size + sizeof(block_nvfp4) - 1) / sizeof(block_nvfp4);

    for (size_t block_index = first_block; block_index < end_block; ++block_index) {
        const size_t slice    = block_index / blocks_per_slice;
        const size_t in_slice = block_index % blocks_per_slice;
        const size_t r        = in_slice / blocks_per_row;
        const size_t blk      = in_slice % blocks_per_row;
        const size_t ct       = r / 32;
        const int    row      = (int) (r % 32);

        block_nvfp4 b = {};
        for (int h = 0; h < NVFP4_KT_PER_BLOCK; ++h) {
            const uint8_t * tile = (const uint8_t *) t->data + slice * matrix_size +
                (ct * n_k_tiles + blk * NVFP4_KT_PER_BLOCK + h) * HTP_TENSOR_TILE_SIZE_NVFP4;
            unpack_nvfp4_wb_row(b.qs + h * 16, tile, row);
            for (int u = 0; u < NVFP4_SUB_PER_KT; ++u) {
                b.d[h * NVFP4_SUB_PER_KT + u] = tile[NVFP4_TILE_NIBBLE_BYTES + u * 32 + row];
            }
        }

        const size_t block_begin = block_index * sizeof(block_nvfp4);
        const size_t copy_begin  = (std::max)(block_begin, offset);
        const size_t copy_end    = (std::min)(block_begin + sizeof(block_nvfp4), offset + size);
        memcpy((uint8_t *) data + (copy_begin - offset),
               (const uint8_t *) &b + (copy_begin - block_begin),
               copy_end - copy_begin);
    }
}

// --- F8_E4M3 (1024 B tile: 32x32 in 4-K-grouped vrmpy byte order, lossless) ---

static void repack_f8_e4m3_to_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    repack_to_tiled_grid_32<uint8_t, 32>(t, data, offset, size, HTP_TENSOR_TILE_SIZE_F8_E4M3,
        [](uint8_t * tile_dst, const uint8_t * src_slice, int64_t ne0, int64_t ne1, int64_t row_stride, int ct, int kt) {
            for (int p = 0; p < 8; p++) {
                const int64_t c_base = (int64_t) kt * 32 + p * 4;
                for (int row = 0; row < 32; row++) {
                    const int64_t r = (int64_t) ct * 32 + row;
                    const uint8_t * r_ptr = (r < ne1) ? &src_slice[r * row_stride] : nullptr;
                    uint8_t * dst = tile_dst + p * 128 + row * 4;
                    if (r_ptr && c_base + 4 <= ne0) {
                        memcpy(dst, r_ptr + c_base, 4);
                    } else {
                        for (int j = 0; j < 4; j++) {
                            dst[j] = (r_ptr && c_base + j < ne0) ? r_ptr[c_base + j] : 0;
                        }
                    }
                }
            }
        });
}

static void unpack_f8_e4m3_from_tiled(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    unpack_from_tiled_grid_32<uint8_t, 32>(data, t, offset, size, HTP_TENSOR_TILE_SIZE_F8_E4M3,
        [](uint8_t * dst_slice, const uint8_t * tile_src, int64_t ne0, int64_t start_row, int64_t end_row, int64_t row_stride, int ct, int kt) {
            for (int p = 0; p < 8; p++) {
                const int64_t c_base = (int64_t) kt * 32 + p * 4;
                for (int row = 0; row < 32; row++) {
                    const int64_t r = (int64_t) ct * 32 + row;
                    if (r >= start_row && r < end_row) {
                        uint8_t * r_ptr = dst_slice + (r - start_row) * row_stride;
                        const uint8_t * src = tile_src + p * 128 + row * 4;
                        if (c_base + 4 <= ne0) {
                            memcpy(r_ptr + c_base, src, 4);
                        } else {
                            for (int j = 0; j < 4; j++) {
                                if (c_base + j < ne0) {
                                    r_ptr[c_base + j] = src[j];
                                }
                            }
                        }
                    }
                }
            }
        });
}

// --- Top-level Repack / Unpack Dispatchers ---

void htp_repack_tensor_tiled(ggml_tensor * tensor, const void * data, size_t size) {
    if (!tensor || !tensor->data || size == 0 || !data || tensor->ne[0] <= 0 || tensor->ne[1] <= 0) {
        return;
    }
    switch (tensor->type) {
        case GGML_TYPE_Q1_0:
            repack_q1_0_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_IQ4_NL:
            repack_q4_0_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q4_1:
            repack_q4_1_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q5_0:
            repack_q5_0_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q5_1:
            repack_q5_1_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q8_0:
            repack_q8_0_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_MXFP4:
            repack_mxfp4_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_NVFP4:
            repack_nvfp4_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_F8_E4M3:
            repack_f8_e4m3_to_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_IQ2_XXS:
            repack_iq2_xxs_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q2_0:
            repack_q2_0_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_TQ2_0:
            repack_tq_tiled<block_tq2_0>(tensor, data, size);
            break;
        case GGML_TYPE_TQ1_0:
            repack_ptq_tiled<block_tq1_0, QK_K>(tensor, data, size);
            break;
        case GGML_TYPE_PTQ1_0:
            repack_ptq_tiled<block_ptq1_0, QK_PTQ1_0>(tensor, data, size);
            break;
        case GGML_TYPE_Q2_K:
            repack_q2_K_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q3_K:
            repack_q3_K_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q4_K:
            repack_q4_K_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q5_K:
            repack_q5_K_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_Q6_K:
            repack_q6_K_tiled(tensor, data, 0, size);
            break;
        case GGML_TYPE_IQ4_XS:
            repack_iq4_xs_tiled(tensor, data, size);
            break;
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
            repack_iq_lut3_tiled(tensor, data, size);
            break;
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
            repack_iq_lut4_tiled(tensor, data, size);
            break;
        case GGML_TYPE_F16:
            repack_float_to_f16_tiled<uint16_t>(tensor, data, 0, size,
                [](uint16_t v) { return v; });
            break;
        case GGML_TYPE_F32:
            repack_float_to_f16_tiled<float>(tensor, data, 0, size,
                [](float v) { return (uint16_t) GGML_FP32_TO_FP16(v); });
            break;
        case GGML_TYPE_BF16:
            repack_float_to_f16_tiled<ggml_bf16_t>(tensor, data, 0, size,
                [](ggml_bf16_t v) { return (uint16_t) GGML_FP32_TO_FP16(GGML_BF16_TO_FP32(v)); });
            break;
        default:
            break;
    }
}

// repacks whole matrices [offset, offset + size) of a tiled tensor, offset and size in source bytes (an expert of a
// MUL_MAT_ID weight is one matrix); false for partial matrices
bool htp_repack_tensor_tiled_range(ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    if (!tensor || !tensor->data || (!data && size > 0) || tensor->ne[0] <= 0 || tensor->ne[1] <= 0) {
        return false;
    }
    const size_t row = ggml_row_size(tensor->type, tensor->ne[0]);
    if (row == 0 || (size_t) tensor->ne[1] > SIZE_MAX / row) {
        return false;
    }
    const size_t matrix = (size_t) tensor->ne[1] * row;
    if (matrix == 0 || offset % matrix != 0 || size % matrix != 0) {
        return false;
    }
    const size_t total = ggml_nbytes(tensor);
    if (offset > total || size > total - offset) {
        return false;
    }

    // every matrix has its own tiles, so the range is a tensor of fewer matrices
    const size_t tiled_row = htp_tiled_row_size(tensor->type, tensor->ne[0]);
    const size_t ne1_pad   = (size_t) hex_round_up(tensor->ne[1], 32);
    if (tiled_row == 0 || ne1_pad < (size_t) tensor->ne[1] || tiled_row > SIZE_MAX / ne1_pad) {
        return false;
    }
    const size_t tiled_matrix = tiled_row * ne1_pad;
    const size_t mat_idx      = offset / matrix;
    if (mat_idx > SIZE_MAX / tiled_matrix) {
        return false;
    }
    ggml_tensor range = *tensor;
    range.data  = (uint8_t *) tensor->data + mat_idx * tiled_matrix;
    range.ne[2] = size / matrix;
    range.ne[3] = 1;
    if (size > 0) {
        htp_repack_tensor_tiled(&range, data, size);
    }
    return true;
}

bool htp_repack_tensor_tiled_rows(ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    if (!tensor || !tensor->data || (!data && size > 0) || tensor->ne[0] <= 0 || tensor->ne[1] <= 0) {
        return false;
    }
    const size_t row = ggml_row_size(tensor->type, tensor->ne[0]);
    if (row == 0 || (size_t) tensor->ne[1] > SIZE_MAX / row) {
        return false;
    }
    const size_t total = ggml_nbytes(tensor);
    if (offset > total || size > total - offset) {
        return false;
    }
    const size_t  matrix = (size_t) tensor->ne[1] * row;
    const int64_t i0     = (int64_t) ((offset % matrix) / row);
    const int64_t n      = (int64_t) (size / row);
    if (offset % row != 0 || size % row != 0 || i0 % 32 != 0 || n < 0 || n > tensor->ne[1] - i0 || (n % 32 != 0 && i0 + n != tensor->ne[1])) {
        return false;
    }

    const size_t tiled_row = htp_tiled_row_size(tensor->type, tensor->ne[0]);
    const size_t ne1_pad   = (size_t) hex_round_up(tensor->ne[1], 32);
    const size_t mat_idx   = offset / matrix;
    if (tiled_row == 0 || ne1_pad < (size_t) tensor->ne[1] || mat_idx > SIZE_MAX / ne1_pad) {
        return false;
    }
    const size_t row_off = mat_idx * ne1_pad + (size_t) i0;
    if (row_off > SIZE_MAX / tiled_row) {
        return false;
    }

    // the tiles of 32 rows are contiguous, so the range is a matrix of fewer rows
    ggml_tensor range = *tensor;
    range.data  = (uint8_t *) tensor->data + row_off * tiled_row;
    range.ne[1] = n;
    range.ne[2] = 1;
    range.ne[3] = 1;
    if (size > 0) {
        const bool prev_on_caller = repack_on_caller;
        repack_on_caller = true;
        htp_repack_tensor_tiled(&range, data, size);
        repack_on_caller = prev_on_caller;
    }
    return true;
}

void htp_unpack_tensor_tiled(void * data, const ggml_tensor * tensor, size_t offset, size_t size) {
    GGML_ASSERT(tensor != nullptr);
    if (size == 0) {
        return;
    }
    GGML_ASSERT(data != nullptr);
    GGML_ASSERT(tensor->data != nullptr);
    const size_t total = ggml_nbytes(tensor);
    GGML_ASSERT(offset <= total && size <= total - offset);

    switch (tensor->type) {
        case GGML_TYPE_Q1_0:
            repack_tiled_q1_0(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_IQ4_NL:
            repack_tiled_q4_0(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q4_1:
            repack_tiled_q4_1(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q5_0:
            repack_tiled_q5_0(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q5_1:
            repack_tiled_q5_1(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q8_0:
            repack_tiled_q8_0(data, tensor, offset, size);
            break;
        case GGML_TYPE_MXFP4:
            repack_tiled_mxfp4(data, tensor, offset, size);
            break;
        case GGML_TYPE_NVFP4:
            repack_tiled_nvfp4(data, tensor, offset, size);
            break;
        case GGML_TYPE_F8_E4M3:
            unpack_f8_e4m3_from_tiled(data, tensor, offset, size);
            break;
        case GGML_TYPE_IQ2_XXS:
            repack_tiled_iq2_xxs(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q2_0:
            repack_tiled_q2_0(data, tensor, offset, size);
            break;
        case GGML_TYPE_TQ2_0:
            repack_tiled_tq<block_tq2_0>(data, tensor, offset, size);
            break;
        case GGML_TYPE_TQ1_0:
            repack_tiled_ptq<block_tq1_0, QK_K>(data, tensor, offset, size);
            break;
        case GGML_TYPE_PTQ1_0:
            repack_tiled_ptq<block_ptq1_0, QK_PTQ1_0>(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q2_K:
            repack_tiled_q2_K(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q3_K:
            repack_tiled_q3_K(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q4_K:
            repack_tiled_q4_K(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q5_K:
            repack_tiled_q5_K(data, tensor, offset, size);
            break;
        case GGML_TYPE_Q6_K:
            repack_tiled_q6_K(data, tensor, offset, size);
            break;
        case GGML_TYPE_IQ4_XS:
            repack_tiled_iq4_xs(data, tensor, offset, size);
            break;
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
            repack_tiled_iq_codebook(data, tensor, offset, size);
            break;
        case GGML_TYPE_F16:
            unpack_f16_tiled_to_float<uint16_t>(data, tensor, offset, size,
                [](uint16_t v) { return v; });
            break;
        case GGML_TYPE_F32:
            unpack_f16_tiled_to_float<float>(data, tensor, offset, size,
                [](uint16_t v) { return ggml_fp16_to_fp32((ggml_fp16_t) v); });
            break;
        case GGML_TYPE_BF16:
            unpack_f16_tiled_to_float<ggml_bf16_t>(data, tensor, offset, size,
                [](uint16_t v) { return ggml_fp32_to_bf16(ggml_fp16_to_fp32((ggml_fp16_t) v)); });
            break;
        default:
            memcpy(data, (const char *) tensor->data + offset, size);
            break;
    }
}
