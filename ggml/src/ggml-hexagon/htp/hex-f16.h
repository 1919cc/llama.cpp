#ifndef HEX_F16_H
#define HEX_F16_H

// Inline IEEE-754 RNE scalar FP32->FP16 and float-classification helpers for Hexagon DSP.
// Avoids libgcc __truncsfhf2@plt and Dinkumware _FDclass@plt calls that clobber HVX registers.

#include <stdint.h>
#include <string.h>

#ifdef __HVX_ARCH__
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#endif

static inline int hex_isfinite_f32(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    return (u & 0x7F800000u) != 0x7F800000u;
}

static inline int hex_isnan_f32(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    return (u & 0x7FFFFFFFu) > 0x7F800000u;
}

// IEEE-754 round-to-nearest-even FP32 -> FP16 bit conversion (bit-exact vs __truncsfhf2).
static inline uint16_t hex_f32_to_f16_bits(float f) {
    uint32_t x = 0;
    memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7FFFFFFFu;

    if (absx >= 0x7F800000u) {
        if (absx == 0x7F800000u) {
            return (uint16_t) (sign | 0x7C00u);
        }
        const uint32_t nan_m = (absx & 0x007FFFFFu) >> 13;
        return (uint16_t) (sign | 0x7E00u | (nan_m ? nan_m : 1u));
    }
    if (absx >= 0x477FF000u) {
        return (uint16_t) (sign | 0x7C00u);
    }
    if (absx < 0x38800000u) {
        if (absx < 0x33000000u) {
            return (uint16_t) sign;
        }
        const uint32_t exp   = absx >> 23;
        const uint32_t shift = 126u - exp;
        const uint32_t mant  = (absx & 0x007FFFFFu) | 0x00800000u;
        const uint32_t half  = 1u << (shift - 1u);
        const uint32_t rem   = mant & ((1u << shift) - 1u);
        uint32_t       res   = mant >> shift;
        if (rem > half || (rem == half && (res & 1u))) {
            ++res;
        }
        return (uint16_t) (sign | res);
    }

    const uint32_t exp  = ((absx >> 23) - 112u) << 10;
    const uint32_t mant = absx & 0x007FFFFFu;
    const uint32_t lsb  = (mant >> 13) & 1u;
    const uint32_t rnd  = mant + 0x00000FFFu + lsb;
    return (uint16_t) (sign | (exp + (rnd >> 13)));
}

#ifdef __HVX_ARCH__
static inline _Float16 hex_f32_to_f16(float f) {
    union { uint16_t i; _Float16 h; } u = { .i = hex_f32_to_f16_bits(f) };
    return u.h;
}

static inline HVX_Vector hex_vec_splat_f16_from_f32(float f) {
    return Q6_Vh_vsplat_R(hex_f32_to_f16_bits(f));
}
#endif

#endif // HEX_F16_H
