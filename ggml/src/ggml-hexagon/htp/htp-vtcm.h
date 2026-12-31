#ifndef HTP_VTCM_H
#define HTP_VTCM_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include "hex-common.h"

// Reserve one HVX vector at the end of physical VTCM so tail hvx_vmemu loads cannot fault past the page end
#define HTP_VTCM_GUARD_SIZE 128

static inline size_t htp_vtcm_usable_size(size_t raw_size) {
    if (raw_size <= HTP_VTCM_GUARD_SIZE) {
        return 0;
    }
    return (raw_size - HTP_VTCM_GUARD_SIZE) & ~(size_t) 127;
}

static inline uint8_t *vtcm_seq_alloc(uint8_t **vtcm_ptr, size_t size) {
    uint8_t *p = *vtcm_ptr;
    *vtcm_ptr += size;
    return p;
}

#define VTCM_LAYOUT_ALLOC(off, field, sz) do { (L)->field = (off); (off) += (sz); } while (0)
#define VTCM_LAYOUT_ALLOC_OPTIONAL(off, field, sz, cond) do { if (cond) { VTCM_LAYOUT_ALLOC(off, field, sz); } else { (L)->field = 0; } } while (0)

static inline bool htp_vtcm_alloc_checked(size_t * off, size_t * field, size_t sz, bool cond) {
    if (!cond) {
        *field = 0;
        return true;
    }
    size_t next = 0;
    if (hex_add_overflow(*off, sz, &next)) {
        return false;
    }
    *field = *off;
    *off   = next;
    return true;
}

#define VTCM_LAYOUT_ALLOC_CHK(off, field, sz, total_field) \
    do { if (!htp_vtcm_alloc_checked(&(off), &(L)->field, (sz), true)) { (L)->total_field = SIZE_MAX; return; } } while (0)
#define VTCM_LAYOUT_ALLOC_OPT_CHK(off, field, sz, cond, total_field) \
    do { if (!htp_vtcm_alloc_checked(&(off), &(L)->field, (sz), (cond))) { (L)->total_field = SIZE_MAX; return; } } while (0)

#define VTCM_LAYOUT_PTR(type, base, offset) ((type *)((uint8_t *)(base) + (offset)))
#define VTCM_LAYOUT_PTR_OPTIONAL(type, base, offset, cond) ((cond) ? VTCM_LAYOUT_PTR(type, base, offset) : NULL)

#endif // HTP_VTCM_H
