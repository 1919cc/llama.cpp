#ifndef HEX_COMMON_H
#define HEX_COMMON_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifndef SIZE_MAX
#define SIZE_MAX ((size_t)-1)
#endif

#ifndef MAX
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#endif

#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif

#ifndef HEX_L2_LINE_SIZE
#define HEX_L2_LINE_SIZE 128
#endif

static inline uint32_t hex_ceil_pow2(uint32_t x) {
    if (x <= 1u) { return 1u; }
#if defined(__GNUC__) || defined(__clang__)
    if (x > 0x80000000u) { return 0u; }
    return 1u << (32 - __builtin_clz(x - 1u));
#else
    int p = 2;
    x--;
    while (x >>= 1) { p <<= 1; }
    return p;
#endif
}

static inline size_t hmx_ceil_div(size_t num, size_t den) {
    return (num + den - 1) / den;
}

static inline int32_t hex_is_aligned(const void * addr, uint32_t align) {
    return ((size_t) addr & (align - 1)) == 0;
}

static inline size_t hex_align_up(size_t v, size_t align) {
    return hmx_ceil_div(v, align) * align;
}

static inline size_t hex_align_down(size_t v, size_t align) {
    return (v / align) * align;
}

static inline int32_t hex_is_one_chunk(void * addr, uint32_t n, uint32_t chunk_size) {
    uint32_t left_off  = (size_t) addr & (chunk_size - 1);
    uint32_t right_off = left_off + n;
    return right_off <= chunk_size;
}

static inline uint32_t hex_round_up(uint32_t n, uint32_t m) {
    return m * ((n + m - 1) / m);
}

static inline size_t hex_smin(size_t a, size_t b) {
    return a < b ? a : b;
}

static inline size_t hex_smax(size_t a, size_t b) {
    return a > b ? a : b;
}

static inline void hex_swap_ptr(void ** p1, void ** p2) {
    void * t = *p1;
    *p1      = *p2;
    *p2      = t;
}

static inline bool hex_mul_overflow(size_t a, size_t b, size_t *out) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_mul_overflow(a, b, out);
#else
    if (a != 0 && b > SIZE_MAX / a) return true;
    *out = a * b;
    return false;
#endif
}

static inline bool hex_add_overflow(size_t a, size_t b, size_t *out) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_add_overflow(a, b, out);
#else
    if (a > SIZE_MAX - b) return true;
    *out = a + b;
    return false;
#endif
}

static inline bool hex_mul3_overflow(size_t a, size_t b, size_t c, size_t * out) {
    size_t ab = 0;
    return hex_mul_overflow(a, b, &ab) || hex_mul_overflow(ab, c, out);
}

static inline bool hex_align_up_overflow(size_t v, size_t align, size_t * out) {
    if (align == 0) {
        return true;
    }
    size_t tmp = 0;
    if (hex_add_overflow(v, align - 1u, &tmp)) {
        return true;
    }
    *out = (tmp / align) * align;
    return false;
}

static inline uint32_t hex_gcd_u32(uint32_t a, uint32_t b) {
#if defined(__GNUC__) || defined(__clang__)
    if (a == 0u) return b;
    if (b == 0u) return a;
    const unsigned int az = (unsigned int) __builtin_ctz(a);
    const unsigned int bz = (unsigned int) __builtin_ctz(b);
    const unsigned int shift = az < bz ? az : bz;
    a >>= az;
    b >>= bz;
    while (a != b) {
        if (a > b) {
            a -= b;
            a >>= __builtin_ctz(a);
        } else {
            b -= a;
            b >>= __builtin_ctz(b);
        }
    }
    return a << shift;
#else
    while (b != 0) {
        uint32_t t = b;
        b = a % b;
        a = t;
    }
    return a;
#endif
}

#endif // HEX_COMMON_H
