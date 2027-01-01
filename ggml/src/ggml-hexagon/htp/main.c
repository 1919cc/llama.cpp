#include <HAP_farf.h>
#include <HAP_perf.h>
#include <AEEStdErr.h>
#include <dspqueue.h>
#include <HAP_compute_res.h>
#include <HAP_etm_config.h>
#include <HAP_mem.h>
#include <HAP_power.h>
#include <HAP_ps.h>
#include <HAP_dcvs.h>
#include <qurt.h>
#include <qurt_thread.h>
#include <qurt_memory.h>
#include <remote.h>
#include <string.h>
#include <stdatomic.h>

#include "htp-thread.h"
#include "hex-utils.h"
#include "dma-proxy.h"
#include "dma-queue.h"
#include "hmx-queue.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "hex-bitmap.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-vtcm.h"
#include "htp_iface.h"
#include "work-queue.h"
#include "htp-trace.h"
#include "allreduce-ops.h"
#include "dsv4-hc-ops.h"
#include "htp-fence.h"

#define DMA_PROXY_CAPACITY     64
#define DMA_PROXY_STACK_SIZE   16384
#define HMX_QUEUE_CAPACITY     128
#define HMX_QUEUE_STACK_SIZE   16384
#define WORK_QUEUE_STACK_SIZE  16384
#define MAIN_THREAD_STACK_SIZE 32768

atomic_uint htp_thread_count = 0;

struct htp_handle {
    struct htp_context * ctx;
};

static inline uint64_t htp_mmap(uint32_t fd, uint64_t size, uint32_t flags) {
    if (size == 0) {
        FARF(ERROR, "mmap failed : zero size for fd %u", fd);
        return 0;
    }

#if __HVX_ARCH__ > 79
    if (flags & HTP_BUF_EXTENDED) {
        HAP_mem_req_payload_t payload;
        memset(&payload, 0, sizeof(payload));
        payload.request_id = HAP_MEM_MAP;
        payload.mmap.len   = size;
        payload.mmap.prot  = HAP_MEM_CACHE_NON_SHARED | HAP_PROT_READ;
        payload.mmap.flags = HAP_MEM_FLAGS_EXTENDED_MAP;
        payload.mmap.fd    = fd;

        if (HAP_mem_request(&payload) != 0) {
            FARF(ERROR, "extended mmap failed : fd %u size %llu", fd, (unsigned long long) size);
            return 0;
        }

        return payload.mmap.dsp_va;
    }
#else
    if (flags & HTP_BUF_EXTENDED) {
        FARF(ERROR, "extended mmap is unsupported on v%d", __HVX_ARCH__);
        return 0;
    }
#endif

    if (size > UINT32_MAX) {
        FARF(ERROR, "mmap failed : size %llu exceeds 32-bit limit", (unsigned long long) size);
        return 0;
    }

    void * va = (void *)-1;
    for (int retry = 0; retry < 2; retry++) {
#if __HVX_ARCH__ > 73
        va = HAP_mmap2(NULL, (size_t) size, HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
#else
        if (size > HTP_MMAP_MAX_VMEM) {
            FARF(ERROR, "mmap failed : size %llu exceeds 2GB limit for HAP_mmap", (unsigned long long) size);
            return 0;
        }
        va = HAP_mmap(NULL, (int) size, HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
#endif
        if (va != (void *)-1 && va != NULL) {
            return (uint64_t) (uintptr_t) va;
        }
        if (retry == 0) {
            FARF(HIGH, "mmap failed first try (va %p fd %u size %llu), retrying...", va, fd, (unsigned long long) size);
        }
    }
    return 0;
}

static inline void htp_munmap(uint64_t va, uint64_t size, uint32_t flags) {
#if __HVX_ARCH__ > 79
    if (flags & HTP_BUF_EXTENDED) {
        HAP_mem_req_payload_t payload;
        memset(&payload, 0, sizeof(payload));
        payload.request_id   = HAP_MEM_UNMAP;
        payload.munmap.dsp_va = va;
        payload.munmap.len    = size;
        HAP_mem_request(&payload);
        return;
    }
#endif

#if __HVX_ARCH__ > 73
    HAP_munmap2((void *) (uintptr_t) va, (size_t) size);
#else
    HAP_munmap((void *) (uintptr_t) va, (int) size);
#endif
}

AEEResult htp_iface_open(const char * uri, remote_handle64 * handle) {
    (void) uri;
    struct htp_handle * h = calloc(1, sizeof(*h));
    if (h == NULL) {
        return AEE_ENOMEMORY;
    }

    *handle = (remote_handle64) h;
    return AEE_SUCCESS;
}

AEEResult htp_iface_etm(remote_handle64 handle, uint32_t enable) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h) {
        return AEE_EBADPARM;
    }

    int err = enable ? HAP_user_etm_enable() : HAP_user_etm_disable();
    if (err) {
        if (err == AEE_EVERSIONNOTSUPPORT) {
            FARF(ERROR, "API HAP_user_etm_enable/disable is not supported\n");
        } else {
            FARF(ERROR, "Error executing HAP_user_etm_enable/disable with error code : 0x%x\n", err);
        }
    } else if (h->ctx) {
        h->ctx->etm = (enable != 0);
    }
    return err;
}

AEEResult htp_iface_profiler(remote_handle64 handle, uint32_t mode, const htp_iface_pmu_conf* pmu_conf) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h || !h->ctx) {
        return AEE_EBADPARM;
    }
    if (mode > HTP_PROF_TRACE) {
        return AEE_EBADPARM;
    }
    struct htp_context * ctx = h->ctx;

    if (mode == HTP_PROF_PMU) {
        if (!pmu_conf) {
            return AEE_EBADPARM;
        }
        const uint32_t* events = pmu_conf->events;

        // Pack 4 event IDs (low 8 bits) into each 32-bit config register
        uint32_t evtcfg = 0, evtcfg1 = 0, cfg = 0, i = 0;
        for (; i < HEX_NUM_PMU_COUNTERS/2; i++) {
            evtcfg  |= ((events[i + 0] & 0xFF) << (i * 8));
            evtcfg1 |= ((events[i + 4] & 0xFF) << (i * 8));
        }

        // For events >255 pack high 2 bits of all 8 event IDs into cfg register
        // 2 bits per counter: bits [1:0] for counter 0, [3:2] for counter 1, etc.
        for (i = 0; i < HEX_NUM_PMU_COUNTERS; i++) {
            cfg |= (((events[i] >> 8) & 3) << (i * 2));
        }

        FARF(ALWAYS, "Configuring PMU registers: evtcfg = 0x%x, evtcfg1 = 0x%x, pmucfg = 0x%x", evtcfg, evtcfg1, cfg);

        // Configure PMU registers
        qurt_pmu_set(QURT_PMUCFG,     cfg);
        qurt_pmu_set(QURT_PMUEVTCFG,  evtcfg);
        qurt_pmu_set(QURT_PMUEVTCFG1, evtcfg1);
        qurt_pmu_enable(1);
    } else if (ctx->profiler == HTP_PROF_PMU) {
        qurt_pmu_enable(0);
    }

    ctx->profiler = mode;

    return AEE_SUCCESS;
}

AEEResult htp_iface_close(remote_handle64 handle) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h) {
        return AEE_EBADPARM;
    }

    struct htp_context * ctx = h->ctx;
    if (ctx) {
        if (ctx->dsp_queue) {
            FARF(ERROR, "Closing handle with queue still open");
            return AEE_EITEMBUSY;
        }

        // release the mmaps (if any)
        for (uint32_t i=0; i<HTP_MAX_MMAPS; i++) {
            if (ctx->mmap[i].size) {
                htp_munmap(ctx->mmap[i].base, ctx->mmap[i].size, ctx->mmap[i].flags);
                ctx->mmap[i].size = 0;
                ctx->mmap[i].base = 0;
                ctx->mmap[i].fd   = (uint32_t) -1;
                ctx->mmap[i].flags = 0;
            }
        }

        if (ctx->profiler) {
            qurt_pmu_enable(0);
            ctx->profiler = 0;
        }

        if (ctx->etm) {
            HAP_user_etm_disable();
            ctx->etm = false;
        }

        // Free the unified block (ctx is the base address of the block)
        free(ctx);
        h->ctx = NULL;
    }

    free(h);
    return AEE_SUCCESS;
}

AEEResult htp_iface_mmap(remote_handle64 handle, uint32_t fd, uint64_t size) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h || !h->ctx || size == 0) {
        return AEE_EBADPARM;
    }
    struct htp_context * ctx = h->ctx;

    // Reuse existing mapping only if its mapped length covers the requested size
    for (uint32_t i=0; i<HTP_MAX_MMAPS; i++) {
        struct htp_mmap *m = &ctx->mmap[i];
        if (m->size && m->fd == fd && m->flags == 0) {
            if (m->size >= size) {
                return AEE_SUCCESS;
            }
            htp_munmap(m->base, m->size, m->flags);
            m->size  = 0;
            m->base  = 0;
            m->fd    = (uint32_t) -1;
            m->flags = 0;
        }
    }

    // Add new mapping
    for (uint32_t i=0; i<HTP_MAX_MMAPS; i++) {
        struct htp_mmap *m = &ctx->mmap[i];
        if (!m->size) {
            FARF(HIGH, "mmap : fd %u size %llu", fd, (unsigned long long) size);
            uint64_t va = htp_mmap(fd, size, 0);
            if (va == 0) {
                FARF(ERROR, "mmap failed : fd %u size %llu", fd, (unsigned long long) size);
                return AEE_EFAILED;
            }

            m->base   = va;
            m->fd     = fd;
            m->size   = size;
            m->flags  = 0;

            return AEE_SUCCESS;
        }
    }

    return AEE_ENOMEMORY;
}

AEEResult htp_iface_munmap(remote_handle64 handle, uint32 fd) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h || !h->ctx) {
        return AEE_EBADPARM;
    }
    struct htp_context * ctx = h->ctx;

    for (uint32_t i=0; i<HTP_MAX_MMAPS; i++) {
        struct htp_mmap *m = &ctx->mmap[i];
        if (m->size && (fd == (uint32) -1 || m->fd == fd)) {
            FARF(HIGH, "unmmap : base 0x%llx fd %u size %llu", (unsigned long long) m->base, m->fd, (unsigned long long) m->size);
            htp_munmap(m->base, m->size, m->flags);
            m->size   = 0;
            m->base   = 0;
            m->fd     = (uint32_t) -1;
            m->flags  = 0;
        }
    }

    return AEE_SUCCESS;
}

static int vtcm_acquire(struct htp_context * ctx) {
    if (!ctx->vtcm_rctx) {
        return AEE_EBADSTATE;
    }
    if (!atomic_load(&ctx->vtcm_valid)) {
        int err = HAP_compute_res_acquire_cached(ctx->vtcm_rctx, 10000000u);
        if (err != 0) {
            FARF(ERROR, "ggml-hex: failed to acquire VTCM: 0x%08x", (unsigned)err);
            return err;
        }

        atomic_store(&ctx->vtcm_needs_release, false);
        atomic_store(&ctx->vtcm_valid, true);

        // Drop the priority to make sure we get the release callback from other GGML-HTP and QNN-HTP sessions
        HAP_compute_res_update_priority(ctx->vtcm_rctx, ctx->thread_prio + 10);
    }
    return AEE_SUCCESS;
}

static void vtcm_release(struct htp_context * ctx) {
    if (atomic_load(&ctx->vtcm_valid)) {
        atomic_store(&ctx->vtcm_valid, false);
        atomic_store(&ctx->vtcm_needs_release, false);
        HAP_compute_res_release_cached(ctx->vtcm_rctx);
    }
}

static int vtcm_release_callback(unsigned int rctx, void * state) {
    struct htp_context * ctx = (struct htp_context *) state;
    atomic_store(&ctx->vtcm_needs_release, true);
    return 0;
}

static unsigned int vtcm_query_size(void) {
    unsigned int vtcm_size = 8 * 1024 * 1024;  // 8MB default
    unsigned int vtcm_avail;
    compute_res_vtcm_page_t total_layout, avail_layout;
    // some images (e.g. FuSa cDSP) fail the query when the layout out-params are NULL
    HAP_compute_res_query_VTCM(0, &vtcm_size, &total_layout, &vtcm_avail, &avail_layout);
    return vtcm_size;
}

static int vtcm_alloc(struct htp_context * ctx, uint64_t size_override) {
    unsigned int vtcm_size = vtcm_query_size();
    if (size_override) {
        if (size_override > UINT32_MAX) {
            FARF(ERROR, "vtcm override %llu exceeds 32-bit limit\n", (unsigned long long) size_override);
            return AEE_EBADPARM;
        }
        vtcm_size = (unsigned int) size_override;
    }
    if (vtcm_size < 2 * HTP_VTCM_GUARD_SIZE) {
        FARF(ERROR, "vtcm size %u below guard minimum\n", vtcm_size);
        return AEE_ENOMEMORY;
    }

    compute_res_attr_t attr;
    HAP_compute_res_attr_init(&attr);
    HAP_compute_res_attr_set_serialize(&attr, 0);
    HAP_compute_res_attr_set_cache_mode(&attr, 1);
    HAP_compute_res_attr_set_vtcm_param_v2(&attr, vtcm_size, vtcm_size, vtcm_size); // single page
    HAP_compute_res_attr_set_release_callback(&attr, vtcm_release_callback, (void *) ctx);
    HAP_compute_res_attr_set_hmx_param(&attr, 1);

    // Allocate VTCM for scratch pads
    uint32_t rctx = HAP_compute_res_acquire(&attr, 1000000 /* timeout */);
    if (!rctx) {
        FARF(ERROR, "failed to allocate %u bytes VTCM\n", vtcm_size);
        return AEE_ENOMEMORY;
    }

    void * vtcm_ptr;
    if (HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &vtcm_ptr, &vtcm_size) != 0 || vtcm_size < 2 * HTP_VTCM_GUARD_SIZE) {
        HAP_compute_res_release(rctx);
        FARF(ERROR, "failed to allocate %u bytes VTCM (new)\n", vtcm_size);
        return AEE_ENOMEMORY;
    }

    ctx->vtcm_base          = (uint8_t *) vtcm_ptr;
    ctx->vtcm_size          = htp_vtcm_usable_size(vtcm_size);
    ctx->vtcm_rctx          = rctx;
    atomic_store(&ctx->vtcm_valid, false);
    atomic_store(&ctx->vtcm_needs_release, false);

    return 0;
}

static void vtcm_free(struct htp_context * ctx) {
    if (ctx->vtcm_rctx) {
        HAP_compute_res_release(ctx->vtcm_rctx);
        ctx->vtcm_base = 0;
        ctx->vtcm_rctx = 0;
    }
}

static void htp_main_thread(void * context);
static void htp_packet_callback(dspqueue_t queue, int error, void * context);
static void htp_error_callback(dspqueue_t queue, int error, void * context);

// Verify portable HTP_VCORNER_* IDs in htp-ops.h match HAP_dcvs_voltage_corner_t
_Static_assert(HTP_VCORNER_SVS2       == HAP_DCVS_VCORNER_SVS2,       "vcorner mismatch");
_Static_assert(HTP_VCORNER_SVS        == HAP_DCVS_VCORNER_SVS,        "vcorner mismatch");
_Static_assert(HTP_VCORNER_SVS_PLUS   == HAP_DCVS_VCORNER_SVS_PLUS,   "vcorner mismatch");
_Static_assert(HTP_VCORNER_NOM        == HAP_DCVS_VCORNER_NOM,        "vcorner mismatch");
_Static_assert(HTP_VCORNER_NOM_PLUS   == HAP_DCVS_VCORNER_NOM_PLUS,   "vcorner mismatch");
_Static_assert(HTP_VCORNER_TURBO      == HAP_DCVS_VCORNER_TURBO,      "vcorner mismatch");
_Static_assert(HTP_VCORNER_TURBO_PLUS == HAP_DCVS_VCORNER_TURBO_PLUS, "vcorner mismatch");
_Static_assert(HTP_VCORNER_TURBO_L2   == HAP_DCVS_VCORNER_TURBO_L2,   "vcorner mismatch");
_Static_assert(HTP_VCORNER_TURBO_L3   == HAP_DCVS_VCORNER_TURBO_L3,   "vcorner mismatch");
_Static_assert(HTP_VCORNER_TURBO_L4   == HAP_DCVS_VCORNER_TURBO_L4,   "vcorner mismatch");
_Static_assert(HTP_VCORNER_TURBO_L5   == HAP_DCVS_VCORNER_TURBO_L5,   "vcorner mismatch");
_Static_assert(HTP_VCORNER_MAX        == HAP_DCVS_VCORNER_MAX,        "vcorner mismatch");

// BURST, ADAPTIVE, CAPPED and BURST_PINNED pin corners and disable DCVS.
// Other modes leave DCVS enabled. All modes decouple compute-bound prefill vs memory-bound decode.
struct htp_power_profile {
    boolean  dcvs_enable;
    uint32_t bus_min_corner;
    uint32_t bus_max_corner;
    uint32_t bus_target_corner;
    uint32_t core_min_corner;
    uint32_t core_max_corner;
    uint32_t core_target_corner;
    uint8_t  sleep_disable;     // HAP_DCVS_LPM_LEVEL1..3 or ENABLE_ALL
    uint8_t  protected_bus;     // 1 allows bus corners above TURBO_PLUS
    uint8_t  ddr_perf;          // 1 enables HAP_set_ddr_perf_mode
    uint32_t hmx_min_corner;    // only used when __HVX_ARCH__ >= 75
    uint32_t hmx_max_corner;
    uint32_t hmx_target_corner;
    uint32_t hmx_perf_mode;
};

#define HTP_POWER_PROFILE_ENTRY(bus_min, bus_max, core_min, core_max, hmx_c) \
    { \
        .dcvs_enable        = TRUE, \
        .bus_min_corner     = (bus_min), \
        .bus_max_corner     = (bus_max), \
        .bus_target_corner  = (bus_max), \
        .core_min_corner    = (core_min), \
        .core_max_corner    = (core_max), \
        .core_target_corner = (core_max), \
        .sleep_disable      = HAP_DCVS_LPM_LEVEL1, \
        .protected_bus      = 0, \
        .ddr_perf           = 0, \
        .hmx_min_corner     = (hmx_c), \
        .hmx_max_corner     = (hmx_c), \
        .hmx_target_corner  = (hmx_c), \
        .hmx_perf_mode      = HAP_CLK_PERF_HIGH, \
    }

#define HTP_POWER_PROFILE_FIXED(bus_c, core_c, hmx_c, prot, dperf) \
    { \
        .dcvs_enable        = FALSE, \
        .bus_min_corner     = (bus_c), \
        .bus_max_corner     = (bus_c), \
        .bus_target_corner  = (bus_c), \
        .core_min_corner    = (core_c), \
        .core_max_corner    = (core_c), \
        .core_target_corner = (core_c), \
        .sleep_disable      = HAP_DCVS_LPM_LEVEL1, \
        .protected_bus      = (prot), \
        .ddr_perf           = (dperf), \
        .hmx_min_corner     = (hmx_c), \
        .hmx_max_corner     = (hmx_c), \
        .hmx_target_corner  = (hmx_c), \
        .hmx_perf_mode      = HAP_CLK_PERF_HIGH, \
    }

static const struct htp_power_profile htp_power_profiles[HTP_POWER_MODE_COUNT] = {
    [HTP_POWER_MODE_LOW_POWER_SAVER] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_SVS2, HAP_DCVS_VCORNER_SVS2, HAP_DCVS_VCORNER_SVS2, HAP_DCVS_VCORNER_SVS2, HAP_DCVS_EXP_VCORNER_MIN_SVS),
    [HTP_POWER_MODE_POWER_SAVER] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_SVS, HAP_DCVS_VCORNER_SVS_PLUS, HAP_DCVS_VCORNER_SVS, HAP_DCVS_VCORNER_SVS_PLUS, HAP_DCVS_EXP_VCORNER_SVS),
    [HTP_POWER_MODE_HIGH_POWER_SAVER] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_SVS_PLUS, HAP_DCVS_VCORNER_NOM, HAP_DCVS_VCORNER_SVS_PLUS, HAP_DCVS_VCORNER_NOM, HAP_DCVS_EXP_VCORNER_SVS_L2),
    [HTP_POWER_MODE_LOW_BALANCED] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_NOM, HAP_DCVS_VCORNER_NOM_PLUS, HAP_DCVS_VCORNER_NOM, HAP_DCVS_VCORNER_NOM_PLUS, HAP_DCVS_EXP_VCORNER_NOM),
    [HTP_POWER_MODE_BALANCED] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_NOM_PLUS, HAP_DCVS_VCORNER_TURBO, HAP_DCVS_VCORNER_NOM_PLUS, HAP_DCVS_VCORNER_TURBO, HAP_DCVS_EXP_VCORNER_NOM_L1),
    [HTP_POWER_MODE_HIGH_PERFORMANCE] =
        HTP_POWER_PROFILE_FIXED(HAP_DCVS_VCORNER_MAX, HAP_DCVS_VCORNER_MAX, HAP_DCVS_EXP_VCORNER_MAX, 1, 1),
    [HTP_POWER_MODE_SUSTAINED_HIGH_PERFORMANCE] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_NOM_PLUS, HAP_DCVS_VCORNER_TURBO, HAP_DCVS_VCORNER_NOM_PLUS, HAP_DCVS_VCORNER_TURBO_PLUS, HAP_DCVS_EXP_VCORNER_TUR_L2),
    // Prefill keeps MAX bus/core/HMX with ddr_perf=1 for peak TTFT and lowest prefill mJ/token
    [HTP_POWER_MODE_BURST] =
        HTP_POWER_PROFILE_FIXED(HAP_DCVS_VCORNER_MAX, HAP_DCVS_VCORNER_MAX, HAP_DCVS_EXP_VCORNER_MAX, 1, 1),
    [HTP_POWER_MODE_ADAPTIVE] =
        HTP_POWER_PROFILE_FIXED(HAP_DCVS_VCORNER_MAX, HAP_DCVS_VCORNER_MAX, HAP_DCVS_EXP_VCORNER_MAX, 1, 1),
    [HTP_POWER_MODE_CAPPED] =
        HTP_POWER_PROFILE_FIXED(HAP_DCVS_VCORNER_NOM, HAP_DCVS_VCORNER_SVS, HAP_DCVS_EXP_VCORNER_SVS, 0, 0),
    [HTP_POWER_MODE_CAPPED_LOW] =
        HTP_POWER_PROFILE_FIXED(HAP_DCVS_VCORNER_SVS, HAP_DCVS_VCORNER_SVS2, HAP_DCVS_EXP_VCORNER_LOW_SVS, 0, 0),
    [HTP_POWER_MODE_BURST_PINNED] =
        HTP_POWER_PROFILE_FIXED(HAP_DCVS_VCORNER_MAX, HAP_DCVS_VCORNER_MAX, HAP_DCVS_EXP_VCORNER_MAX, 1, 1),
};

#undef HTP_POWER_PROFILE_ENTRY
#undef HTP_POWER_PROFILE_FIXED

struct htp_clocks {
    uint32_t bus;
    uint32_t core;
    uint32_t hmx;
    uint8_t  protected_bus;
    uint8_t  ddr_perf;
    uint8_t  hmx_gate; // 1 allows powering off HMX on pure-HVX batches
};

// Memory-bound decode clocks: drop core/HMX corners to avoid NSP rail pinning while preserving mode bus target.
// BURST_PINNED has core == 0 and keeps MAX clocks in all phases.
static const struct htp_clocks htp_mem_bound_clocks[HTP_POWER_MODE_COUNT] = {
    [HTP_POWER_MODE_LOW_POWER_SAVER]            = { HAP_DCVS_VCORNER_SVS2,       HAP_DCVS_VCORNER_SVS2,     HAP_DCVS_EXP_VCORNER_MIN_SVS, 0, 0, 1 },
    [HTP_POWER_MODE_POWER_SAVER]                = { HAP_DCVS_VCORNER_SVS_PLUS,   HAP_DCVS_VCORNER_SVS2,     HAP_DCVS_EXP_VCORNER_MIN_SVS, 0, 0, 1 },
    [HTP_POWER_MODE_HIGH_POWER_SAVER]           = { HAP_DCVS_VCORNER_NOM,        HAP_DCVS_VCORNER_SVS2,     HAP_DCVS_EXP_VCORNER_MIN_SVS, 0, 0, 1 },
    [HTP_POWER_MODE_LOW_BALANCED]               = { HAP_DCVS_VCORNER_NOM_PLUS,   HAP_DCVS_VCORNER_SVS2,     HAP_DCVS_EXP_VCORNER_MIN_SVS, 0, 0, 1 },
    [HTP_POWER_MODE_BALANCED]                   = { HAP_DCVS_VCORNER_TURBO,      HAP_DCVS_VCORNER_SVS2,     HAP_DCVS_EXP_VCORNER_MIN_SVS, 0, 0, 1 },
    [HTP_POWER_MODE_HIGH_PERFORMANCE]           = { HAP_DCVS_VCORNER_MAX,        HAP_DCVS_VCORNER_NOM,      HAP_DCVS_EXP_VCORNER_MIN_SVS, 1, 1, 1 },
    [HTP_POWER_MODE_SUSTAINED_HIGH_PERFORMANCE] = { HAP_DCVS_VCORNER_TURBO_PLUS, HAP_DCVS_VCORNER_SVS,      HAP_DCVS_EXP_VCORNER_MIN_SVS, 0, 1, 1 },
    [HTP_POWER_MODE_BURST]                      = { HAP_DCVS_VCORNER_MAX,        HAP_DCVS_VCORNER_NOM_PLUS, HAP_DCVS_EXP_VCORNER_MIN_SVS, 1, 1, 1 },
    [HTP_POWER_MODE_ADAPTIVE]                   = { HAP_DCVS_VCORNER_TURBO_PLUS, HAP_DCVS_VCORNER_SVS2,     HAP_DCVS_EXP_VCORNER_MIN_SVS, 0, 1, 1 },
    [HTP_POWER_MODE_CAPPED]                     = { HAP_DCVS_VCORNER_TURBO,      HAP_DCVS_VCORNER_SVS,      HAP_DCVS_EXP_VCORNER_MIN_SVS, 0, 0, 1 },
    [HTP_POWER_MODE_CAPPED_LOW]                 = { HAP_DCVS_VCORNER_NOM,        HAP_DCVS_VCORNER_SVS2,     HAP_DCVS_EXP_VCORNER_MIN_SVS, 0, 0, 1 },
};

// Smooth thermal-guard step-down for sustained long prefill (HTP_OPBATCH_CAPPED)
static const struct htp_clocks htp_prefill_cap_clocks = {
    .bus           = HAP_DCVS_VCORNER_TURBO,
    .core          = HAP_DCVS_VCORNER_NOM_PLUS,
    .hmx           = HAP_DCVS_EXP_VCORNER_NOM_L1,
    .protected_bus = 0,
    .ddr_perf      = 0,
    .hmx_gate      = 0,
};

static inline uint8_t htp_mode_lpm_level(uint32_t power_mode, bool use_mb) {
    if (power_mode == HTP_POWER_MODE_LOW_POWER_SAVER || power_mode == HTP_POWER_MODE_CAPPED_LOW) {
        return HAP_DCVS_LPM_ENABLE_ALL;
    }
    if (power_mode == HTP_POWER_MODE_POWER_SAVER || power_mode == HTP_POWER_MODE_HIGH_POWER_SAVER ||
        power_mode == HTP_POWER_MODE_CAPPED ||
        (use_mb && (power_mode == HTP_POWER_MODE_ADAPTIVE || power_mode == HTP_POWER_MODE_BALANCED ||
                    power_mode == HTP_POWER_MODE_LOW_BALANCED ||
                    power_mode == HTP_POWER_MODE_SUSTAINED_HIGH_PERFORMANCE))) {
        return HAP_DCVS_LPM_LEVEL2;
    }
    return htp_power_profiles[power_mode].sleep_disable;
}

static inline uint32_t htp_mode_core_perf(uint32_t power_mode, bool use_mb, bool use_cap, bool no_hmx) {
    const bool low_power_no_hmx = no_hmx && (
        use_cap ||
        power_mode == HTP_POWER_MODE_POWER_SAVER ||
        power_mode == HTP_POWER_MODE_HIGH_POWER_SAVER ||
        power_mode == HTP_POWER_MODE_CAPPED);
    const bool low_core =
        (use_mb && power_mode != HTP_POWER_MODE_BURST && power_mode != HTP_POWER_MODE_HIGH_PERFORMANCE) ||
        low_power_no_hmx ||
        power_mode == HTP_POWER_MODE_LOW_POWER_SAVER ||
        power_mode == HTP_POWER_MODE_CAPPED_LOW;
    return low_core ? HAP_DCVS_CLK_PERF_LOW : HAP_DCVS_CLK_PERF_HIGH;
}

static inline uint32_t htp_mode_bus_perf(uint32_t power_mode, bool use_mb) {
    const bool low_bus =
        power_mode == HTP_POWER_MODE_LOW_POWER_SAVER ||
        power_mode == HTP_POWER_MODE_CAPPED_LOW ||
        (use_mb && (power_mode == HTP_POWER_MODE_POWER_SAVER ||
                    power_mode == HTP_POWER_MODE_HIGH_POWER_SAVER));
    return low_bus ? HAP_DCVS_CLK_PERF_LOW : HAP_DCVS_CLK_PERF_HIGH;
}

static void power_down(struct htp_context * ctx);

// Vote for the clocks of the power mode, and power on HVX and HMX
static int power_up(struct htp_context * ctx, uint32_t power_mode) {
    if (!ctx || power_mode >= HTP_POWER_MODE_COUNT) {
        return AEE_EBADPARM;
    }
    const struct htp_power_profile * pwr = &htp_power_profiles[power_mode];
    const uint8_t  sleep_dis = htp_mode_lpm_level(power_mode, false);
    const uint32_t core_perf = htp_mode_core_perf(power_mode, false, false, false);
    const uint32_t bus_perf  = htp_mode_bus_perf(power_mode, false);
    const uint32_t hmx_perf  = (pwr->hmx_target_corner == HAP_DCVS_EXP_VCORNER_MIN_SVS) ? HAP_CLK_PERF_LOW : pwr->hmx_perf_mode;

    HAP_power_request_t request;
    int err;

    memset(&request, 0, sizeof(request));
    request.type                              = HAP_power_set_DCVS_v3;
    request.dcvs_v3.set_dcvs_enable           = TRUE;
    request.dcvs_v3.dcvs_enable               = pwr->dcvs_enable;
    request.dcvs_v3.set_bus_params            = TRUE;
    request.dcvs_v3.bus_params.min_corner     = pwr->bus_min_corner;
    request.dcvs_v3.bus_params.max_corner     = pwr->bus_max_corner;
    request.dcvs_v3.bus_params.target_corner  = pwr->bus_target_corner;
    request.dcvs_v3.set_core_params           = TRUE;
    request.dcvs_v3.core_params.min_corner    = pwr->core_min_corner;
    request.dcvs_v3.core_params.max_corner    = pwr->core_max_corner;
    request.dcvs_v3.core_params.target_corner = pwr->core_target_corner;
    request.dcvs_v3.set_sleep_disable         = TRUE;
    request.dcvs_v3.sleep_disable             = sleep_dis;
#if (__HEXAGON_ARCH__ >= 79)
    HAP_set_dcvs_v3_protected_bus_corners(&request, pwr->protected_bus);
    HAP_set_ddr_perf_mode(&request, pwr->ddr_perf);
    if (bus_perf != HAP_DCVS_CLK_PERF_HIGH) {
        HAP_set_dcvs_v3_bus_perf_mode(&request, (HAP_dcvs_clk_perf_mode_t) bus_perf);
    }
    if (core_perf != HAP_DCVS_CLK_PERF_HIGH) {
        HAP_set_dcvs_v3_core_perf_mode(&request, (HAP_dcvs_clk_perf_mode_t) core_perf);
    }
#endif
    if ((err = HAP_power_set((void *) ctx, &request)) != 0) {
        FARF(ERROR, "failed to set the clocks : 0x%08x", (unsigned) err);
        return err;
    }

    ctx->power_mode    = power_mode;
    ctx->clk_valid     = true;
    ctx->clk_core_min  = pwr->core_min_corner;
    ctx->clk_core_max  = pwr->core_max_corner;
    ctx->clk_core_tgt  = pwr->core_target_corner;
    ctx->clk_bus_min   = pwr->bus_min_corner;
    ctx->clk_bus_max   = pwr->bus_max_corner;
    ctx->clk_bus_tgt   = pwr->bus_target_corner;
    ctx->clk_bus_perf  = bus_perf;
    ctx->clk_core_perf = core_perf;
    ctx->clk_prot_bus  = pwr->protected_bus;
    ctx->clk_ddr_perf  = pwr->ddr_perf;
    ctx->clk_sleep_dis = sleep_dis;

    memset(&request, 0, sizeof(request));
    request.type         = HAP_power_set_HVX;
    request.hvx.power_up = TRUE;
    if ((err = HAP_power_set((void *) ctx, &request)) != 0) {
        FARF(ERROR, "failed to power on HVX : 0x%08x", (unsigned) err);
        power_down(ctx);
        return err;
    }
    ctx->hvx_powered = true;

    // Defer HMX power-on to set_batch_clocks() outside BURST_PINNED so pure-HVX sessions never wake HMX
    ctx->hmx_powered  = false;
    ctx->clk_hmx_min  = HAP_DCVS_EXP_VCORNER_MIN_SVS;
    ctx->clk_hmx_max  = HAP_DCVS_EXP_VCORNER_MIN_SVS;
    ctx->clk_hmx_tgt  = HAP_DCVS_EXP_VCORNER_MIN_SVS;
    ctx->clk_hmx_perf = HAP_CLK_PERF_LOW;

    if (ctx->hmx_enabled && power_mode == HTP_POWER_MODE_BURST_PINNED) {
        memset(&request, 0, sizeof(request));
#if __HVX_ARCH__ >= 75
        request.type                 = HAP_power_set_HMX_v2;
        request.hmx_v2.set_power     = TRUE;
        request.hmx_v2.power_up      = TRUE;
        request.hmx_v2.set_clock     = TRUE;
        request.hmx_v2.target_corner = pwr->hmx_target_corner;
        request.hmx_v2.min_corner    = pwr->hmx_min_corner;
        request.hmx_v2.max_corner    = pwr->hmx_max_corner;
        request.hmx_v2.perf_mode     = hmx_perf;
#else
        request.type         = HAP_power_set_HMX;
        request.hmx.power_up = TRUE;
#endif
        if ((err = HAP_power_set((void *) ctx, &request)) != 0) {
            FARF(ERROR, "failed to power on HMX : 0x%08x", (unsigned) err);
            power_down(ctx);
            return err;
        }

        ctx->hmx_powered  = true;
        ctx->clk_hmx_min  = pwr->hmx_min_corner;
        ctx->clk_hmx_max  = pwr->hmx_max_corner;
        ctx->clk_hmx_tgt  = pwr->hmx_target_corner;
        ctx->clk_hmx_perf = hmx_perf;
    }
    return AEE_SUCCESS;
}

// Drop all votes of an idle session so HTP and bus can sleep; no thread may use HVX or HMX here
static void power_down(struct htp_context * ctx) {
    HAP_power_request_t request;
    int err;

#if __HVX_ARCH__ >= 75
    const bool drop_hmx_clk =
        ctx->clk_hmx_min != HAP_DCVS_EXP_VCORNER_MIN_SVS ||
        ctx->clk_hmx_max != HAP_DCVS_EXP_VCORNER_MIN_SVS ||
        ctx->clk_hmx_tgt != HAP_DCVS_EXP_VCORNER_MIN_SVS ||
        ctx->clk_hmx_perf != HAP_CLK_PERF_LOW;
    if (ctx->hmx_powered || drop_hmx_clk) {
        memset(&request, 0, sizeof(request));
        request.type = HAP_power_set_HMX_v2;
        if (ctx->hmx_powered) {
            request.hmx_v2.set_power = TRUE;
            request.hmx_v2.power_up  = FALSE;
        }
        if (drop_hmx_clk) {
            request.hmx_v2.set_clock     = TRUE;
            request.hmx_v2.target_corner = HAP_DCVS_EXP_VCORNER_MIN_SVS;
            request.hmx_v2.min_corner    = HAP_DCVS_EXP_VCORNER_MIN_SVS;
            request.hmx_v2.max_corner    = HAP_DCVS_EXP_VCORNER_MIN_SVS;
            request.hmx_v2.perf_mode     = HAP_CLK_PERF_LOW;
        }
        if ((err = HAP_power_set((void *) ctx, &request)) != 0) {
            FARF(ERROR, "failed to power off HMX : 0x%08x", (unsigned) err);
        }
        ctx->hmx_powered  = false;
        ctx->clk_hmx_min  = HAP_DCVS_EXP_VCORNER_MIN_SVS;
        ctx->clk_hmx_max  = HAP_DCVS_EXP_VCORNER_MIN_SVS;
        ctx->clk_hmx_tgt  = HAP_DCVS_EXP_VCORNER_MIN_SVS;
        ctx->clk_hmx_perf = HAP_CLK_PERF_LOW;
    }
#else
    if (ctx->hmx_powered) {
        memset(&request, 0, sizeof(request));
        request.type         = HAP_power_set_HMX;
        request.hmx.power_up = FALSE;
        if ((err = HAP_power_set((void *) ctx, &request)) != 0) {
            FARF(ERROR, "failed to power off HMX : 0x%08x", (unsigned) err);
        }
        ctx->hmx_powered = false;
    }
#endif

    if (ctx->hvx_powered) {
        memset(&request, 0, sizeof(request));
        request.type         = HAP_power_set_HVX;
        request.hvx.power_up = FALSE;
        if ((err = HAP_power_set((void *) ctx, &request)) != 0) {
            FARF(ERROR, "failed to power off HVX : 0x%08x", (unsigned) err);
        }
        ctx->hvx_powered = false;
    }

    HAP_power_set_dcvs_v3_init(&request);
#if (__HEXAGON_ARCH__ >= 79)
    HAP_set_dcvs_v3_protected_bus_corners(&request, 0);
    HAP_set_ddr_perf_mode(&request, 0);
    HAP_set_dcvs_v3_bus_perf_mode(&request, HAP_DCVS_CLK_PERF_LOW);
    HAP_set_dcvs_v3_core_perf_mode(&request, HAP_DCVS_CLK_PERF_LOW);
#endif
    if ((err = HAP_power_set((void *) ctx, &request)) != 0) {
        FARF(ERROR, "failed to drop the clock votes : 0x%08x", (unsigned) err);
    }
    ctx->clk_core_min  = 0;
    ctx->clk_core_max  = 0;
    ctx->clk_core_tgt  = 0;
    ctx->clk_bus_min   = 0;
    ctx->clk_bus_max   = 0;
    ctx->clk_bus_tgt   = 0;
    ctx->clk_bus_perf  = HAP_DCVS_CLK_PERF_LOW;
    ctx->clk_core_perf = HAP_DCVS_CLK_PERF_LOW;
    ctx->clk_prot_bus  = 0;
    ctx->clk_ddr_perf  = 0;
    ctx->clk_sleep_dis = HAP_DCVS_LPM_ENABLE_ALL;
    ctx->clk_valid     = false;
}

// Power on HVX only when waking from idle; set_batch_clocks votes the exact phase clocks and HMX state
static int power_wake_hvx(struct htp_context * ctx) {
    HAP_power_request_t request;
    int err;

    memset(&request, 0, sizeof(request));
    request.type         = HAP_power_set_HVX;
    request.hvx.power_up = TRUE;
    if ((err = HAP_power_set((void *) ctx, &request)) != 0) {
        FARF(ERROR, "failed to power on HVX : 0x%08x", (unsigned) err);
        return err;
    }
    ctx->hvx_powered = true;
    ctx->clk_valid = false;
    return AEE_SUCCESS;
}

static void set_batch_clocks(struct htp_context * ctx, uint32_t req_flags, uint32_t clk_ovr) {
    if (!ctx || ctx->power_mode >= HTP_POWER_MODE_COUNT) {
        return;
    }
    const struct htp_power_profile * pwr = &htp_power_profiles[ctx->power_mode];
    const struct htp_clocks        * mbc = &htp_mem_bound_clocks[ctx->power_mode];

    const bool mem_bound   = (req_flags & HTP_OPBATCH_MEM_BOUND) != 0;
    const bool cap_compute = (req_flags & HTP_OPBATCH_CAPPED) != 0;
    const bool no_hmx      = (req_flags & HTP_OPBATCH_NO_HMX) != 0;
    const bool has_ovr     = (req_flags & HTP_OPBATCH_CLK_OVR) != 0;

    const bool use_cap = cap_compute && !mem_bound &&
                         (ctx->power_mode == HTP_POWER_MODE_BURST || ctx->power_mode == HTP_POWER_MODE_ADAPTIVE ||
                          ctx->power_mode == HTP_POWER_MODE_BURST_PINNED ||
                          ctx->power_mode == HTP_POWER_MODE_HIGH_PERFORMANCE ||
                          ctx->power_mode == HTP_POWER_MODE_SUSTAINED_HIGH_PERFORMANCE);
    const bool use_mb  = mem_bound && (mbc->core != 0);

    uint32_t core_min = use_cap ? htp_prefill_cap_clocks.core : (use_mb ? mbc->core : pwr->core_min_corner);
    uint32_t core_max = use_cap ? htp_prefill_cap_clocks.core : (use_mb ? mbc->core : pwr->core_max_corner);
    uint32_t core_tgt = use_cap ? htp_prefill_cap_clocks.core : (use_mb ? mbc->core : pwr->core_target_corner);
    uint32_t bus_min  = use_cap ? htp_prefill_cap_clocks.bus  : (use_mb ? mbc->bus  : pwr->bus_min_corner);
    uint32_t bus_max  = use_cap ? htp_prefill_cap_clocks.bus  : (use_mb ? mbc->bus  : pwr->bus_max_corner);
    uint32_t bus_tgt  = use_cap ? htp_prefill_cap_clocks.bus  : (use_mb ? mbc->bus  : pwr->bus_target_corner);
    uint32_t hmx_min  = use_cap ? htp_prefill_cap_clocks.hmx  : (use_mb ? mbc->hmx  : pwr->hmx_min_corner);
    uint32_t hmx_max  = use_cap ? htp_prefill_cap_clocks.hmx  : (use_mb ? mbc->hmx  : pwr->hmx_max_corner);
    uint32_t hmx_tgt  = use_cap ? htp_prefill_cap_clocks.hmx  : (use_mb ? mbc->hmx  : pwr->hmx_target_corner);
    const bool low_power_mode =
        ctx->power_mode == HTP_POWER_MODE_LOW_POWER_SAVER ||
        ctx->power_mode == HTP_POWER_MODE_POWER_SAVER ||
        ctx->power_mode == HTP_POWER_MODE_HIGH_POWER_SAVER ||
        ctx->power_mode == HTP_POWER_MODE_CAPPED ||
        ctx->power_mode == HTP_POWER_MODE_CAPPED_LOW;
    uint32_t hmx_perf = (hmx_tgt == HAP_DCVS_EXP_VCORNER_MIN_SVS) ? HAP_CLK_PERF_LOW : pwr->hmx_perf_mode;
    uint8_t  prot_bus = use_cap ? htp_prefill_cap_clocks.protected_bus : (use_mb ? mbc->protected_bus : pwr->protected_bus);
    uint8_t  ddr_perf = use_cap ? htp_prefill_cap_clocks.ddr_perf      : (use_mb ? mbc->ddr_perf      : pwr->ddr_perf);
    const bool balanced_mode =
        ctx->power_mode == HTP_POWER_MODE_LOW_BALANCED ||
        ctx->power_mode == HTP_POWER_MODE_BALANCED;
    const bool gate_no_hmx = no_hmx &&
                             (use_cap || low_power_mode || balanced_mode ||
                              ctx->power_mode == HTP_POWER_MODE_ADAPTIVE ||
                              ctx->power_mode == HTP_POWER_MODE_SUSTAINED_HIGH_PERFORMANCE);
    uint8_t  hmx_gate  = (use_mb || gate_no_hmx) ? mbc->hmx_gate : 0;
    uint32_t bus_perf  = htp_mode_bus_perf(ctx->power_mode, use_mb);
    uint32_t core_perf = htp_mode_core_perf(ctx->power_mode, use_mb, use_cap, no_hmx);
    uint8_t  sleep_dis = htp_mode_lpm_level(ctx->power_mode, use_mb);
    if (use_cap && sleep_dis == HAP_DCVS_LPM_LEVEL1) {
        sleep_dis = HAP_DCVS_LPM_LEVEL2;
    }

    if (has_ovr) {
        const uint32_t ov_core  = HTP_CLK_OVR_CORE(clk_ovr);
        const uint32_t ov_bus   = HTP_CLK_OVR_BUS(clk_ovr);
        const uint32_t ov_prot  = HTP_CLK_OVR_PROT(clk_ovr);
        const uint32_t ov_ddr   = HTP_CLK_OVR_DDR_PERF(clk_ovr);
        const uint32_t ov_hgate = HTP_CLK_OVR_HMX_GATE(clk_ovr);
        const uint32_t ov_bperf = HTP_CLK_OVR_BUS_PERF(clk_ovr);
        const uint32_t ov_cperf = HTP_CLK_OVR_CORE_PERF(clk_ovr);
        const uint32_t ov_lpm   = HTP_CLK_OVR_LPM(clk_ovr);

        if (ov_core != HTP_VCORNER_DEFAULT) {
            core_min = core_max = core_tgt = ov_core;
        }
        if (ov_bus != HTP_VCORNER_DEFAULT) {
            bus_min = bus_max = bus_tgt = ov_bus;
            prot_bus = (ov_bus > HAP_DCVS_VCORNER_TURBO_PLUS) ? 1 : 0;
            if (!mem_bound) {
                ddr_perf = prot_bus;
            }
        }
        if (ov_prot == 1) prot_bus = 0;
        else if (ov_prot == 2) prot_bus = 1;

        if (ov_ddr == 1) ddr_perf = 0;
        else if (ov_ddr == 2) ddr_perf = 1;

        if (ov_hgate == 1) hmx_gate = 0;
        else if (ov_hgate == 2) hmx_gate = 1;

        if (ov_bperf == 1) bus_perf = HAP_DCVS_CLK_PERF_LOW;
        else if (ov_bperf == 2) bus_perf = HAP_DCVS_CLK_PERF_HIGH_D1;
        else if (ov_bperf == 3) bus_perf = HAP_DCVS_CLK_PERF_HIGH_D2;

        if (ov_cperf == 1) core_perf = HAP_DCVS_CLK_PERF_LOW;

        if (ov_lpm == 1) sleep_dis = HAP_DCVS_LPM_LEVEL2;
        else if (ov_lpm == 2) sleep_dis = HAP_DCVS_LPM_ENABLE_ALL;
    }

    const bool want_hmx_power = ctx->hmx_enabled && !(no_hmx && hmx_gate != 0);
    // Drop HMX clock to MIN_SVS on pure-HVX batches (except BURST_PINNED) to avoid pinning the shared NSP rail
    if (!want_hmx_power || (no_hmx && ctx->power_mode != HTP_POWER_MODE_BURST_PINNED)) {
        hmx_min = hmx_max = hmx_tgt = HAP_DCVS_EXP_VCORNER_MIN_SVS;
        hmx_perf = HAP_CLK_PERF_LOW;
    }

    const bool dcvs_changed =
        !ctx->clk_valid ||
        ctx->clk_core_min  != core_min  || ctx->clk_core_max  != core_max  || ctx->clk_core_tgt  != core_tgt  ||
        ctx->clk_bus_min   != bus_min   || ctx->clk_bus_max   != bus_max   || ctx->clk_bus_tgt   != bus_tgt   ||
        ctx->clk_prot_bus  != prot_bus  || ctx->clk_ddr_perf  != ddr_perf  ||
        ctx->clk_bus_perf  != bus_perf  || ctx->clk_core_perf != core_perf ||
        ctx->clk_sleep_dis != sleep_dis;

    const bool hmx_pwr_changed = (ctx->hmx_powered != want_hmx_power);
    const bool hmx_clk_changed =
        ctx->clk_hmx_min != hmx_min || ctx->clk_hmx_max != hmx_max ||
        ctx->clk_hmx_tgt != hmx_tgt || ctx->clk_hmx_perf != hmx_perf;

    if (!dcvs_changed && !hmx_pwr_changed && !hmx_clk_changed) {
        return;
    }

    HAP_power_request_t request;
    int err;

    if (dcvs_changed) {
        memset(&request, 0, sizeof(request));
        request.type                              = HAP_power_set_DCVS_v3;
        if (!ctx->clk_valid) {
            request.dcvs_v3.set_dcvs_enable = TRUE;
            request.dcvs_v3.dcvs_enable     = pwr->dcvs_enable;
        }
        request.dcvs_v3.set_core_params           = TRUE;
        request.dcvs_v3.core_params.min_corner    = core_min;
        request.dcvs_v3.core_params.max_corner    = core_max;
        request.dcvs_v3.core_params.target_corner = core_tgt;
        request.dcvs_v3.set_bus_params            = TRUE;
        request.dcvs_v3.bus_params.min_corner     = bus_min;
        request.dcvs_v3.bus_params.max_corner     = bus_max;
        request.dcvs_v3.bus_params.target_corner  = bus_tgt;
        if (!ctx->clk_valid || ctx->clk_sleep_dis != sleep_dis) {
            request.dcvs_v3.set_sleep_disable = TRUE;
            request.dcvs_v3.sleep_disable     = sleep_dis;
        }
#if (__HEXAGON_ARCH__ >= 79)
        HAP_set_dcvs_v3_protected_bus_corners(&request, prot_bus);
        HAP_set_ddr_perf_mode(&request, ddr_perf);
        if (!ctx->clk_valid || bus_perf != ctx->clk_bus_perf) {
            HAP_set_dcvs_v3_bus_perf_mode(&request, (HAP_dcvs_clk_perf_mode_t) bus_perf);
        }
        if (!ctx->clk_valid || core_perf != ctx->clk_core_perf) {
            HAP_set_dcvs_v3_core_perf_mode(&request, (HAP_dcvs_clk_perf_mode_t) core_perf);
        }
#endif
        if ((err = HAP_power_set((void *) ctx, &request)) != 0) {
            FARF(ERROR, "failed to set the core and bus clocks : 0x%08x", (unsigned) err);
        } else {
            ctx->clk_valid     = true;
            ctx->clk_core_min  = core_min;
            ctx->clk_core_max  = core_max;
            ctx->clk_core_tgt  = core_tgt;
            ctx->clk_bus_min   = bus_min;
            ctx->clk_bus_max   = bus_max;
            ctx->clk_bus_tgt   = bus_tgt;
            ctx->clk_prot_bus  = prot_bus;
            ctx->clk_ddr_perf  = ddr_perf;
            ctx->clk_bus_perf  = bus_perf;
            ctx->clk_core_perf = core_perf;
            ctx->clk_sleep_dis = sleep_dis;
        }
    }

#if __HVX_ARCH__ >= 75
    if (hmx_pwr_changed || hmx_clk_changed) {
        memset(&request, 0, sizeof(request));
        request.type = HAP_power_set_HMX_v2;
        if (hmx_pwr_changed) {
            request.hmx_v2.set_power = TRUE;
            request.hmx_v2.power_up  = want_hmx_power ? TRUE : FALSE;
        }
        // Always drop the HMX clock vote too so an earlier MAX/SVS_L1 vote does not pin the shared NSP rail
        if (hmx_clk_changed || (want_hmx_power && hmx_pwr_changed)) {
            request.hmx_v2.set_clock     = TRUE;
            request.hmx_v2.target_corner = hmx_tgt;
            request.hmx_v2.min_corner    = hmx_min;
            request.hmx_v2.max_corner    = hmx_max;
            request.hmx_v2.perf_mode     = hmx_perf;
        }
        if ((err = HAP_power_set((void *) ctx, &request)) != 0) {
            FARF(ERROR, "failed to update HMX power/clock : 0x%08x", (unsigned) err);
        } else {
            ctx->hmx_powered  = want_hmx_power;
            ctx->clk_hmx_min  = hmx_min;
            ctx->clk_hmx_max  = hmx_max;
            ctx->clk_hmx_tgt  = hmx_tgt;
            ctx->clk_hmx_perf = hmx_perf;
        }
    }
#else
    if (hmx_pwr_changed) {
        memset(&request, 0, sizeof(request));
        request.type         = HAP_power_set_HMX;
        request.hmx.power_up = want_hmx_power ? TRUE : FALSE;
        if ((err = HAP_power_set((void *) ctx, &request)) != 0) {
            FARF(ERROR, "failed to update HMX power : 0x%08x", (unsigned) err);
        } else {
            ctx->hmx_powered = want_hmx_power;
        }
    }
#endif
}

AEEResult htp_iface_start(remote_handle64 handle, uint32_t sess_id, uint64_t dsp_queue_id, uint32_t n_hvx, uint32_t n_hmx, uint64_t vtcm_size, uint64_t max_vmem, uint32_t power_mode) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h) {
        return AEE_EBADPARM;
    }

    if (power_mode >= HTP_POWER_MODE_COUNT) {
        FARF(ERROR, "invalid power-mode %u, falling back to burst", (unsigned) power_mode);
        power_mode = HTP_POWER_MODE_BURST;
    }
    const struct htp_power_profile * pwr = &htp_power_profiles[power_mode];
    FARF(ALWAYS, "power-mode %u : dcvs-enable %d bus[%u,%u,%u] core[%u,%u,%u] sleep-disable %d hmx[%u,%u,%u]",
         (unsigned) power_mode, (int) pwr->dcvs_enable,
         (unsigned) pwr->bus_min_corner, (unsigned) pwr->bus_max_corner, (unsigned) pwr->bus_target_corner,
         (unsigned) pwr->core_min_corner, (unsigned) pwr->core_max_corner, (unsigned) pwr->core_target_corner,
         (int) pwr->sleep_disable,
         (unsigned) pwr->hmx_min_corner, (unsigned) pwr->hmx_max_corner, (unsigned) pwr->hmx_target_corner);

    if (h->ctx) {
        FARF(ERROR, "Queue already open");
        return AEE_EITEMBUSY;
    }

    // Cache the original FastRPC thread priority, then calculate compute priority
    int fastrpc_tid  = qurt_thread_get_id();
    int fastrpc_prio = qurt_thread_get_priority(fastrpc_tid);
    int main_prio    = fastrpc_prio - 10;
    if (main_prio < 1) main_prio = 1;

    dspqueue_t dsp_queue = NULL;
    bool use_callbacks = false;

    // Import queue with NULL callbacks to avoid starting dspueue internal threads
    int err = dspqueue_import(dsp_queue_id, NULL, NULL, (void *) h, &dsp_queue);
    if (err == AEE_EBADPARM) {
        // Fallback for devices that don't support NULL callbacks
        FARF(HIGH, "dspqueue import with NULL callbacks failed, trying with callbacks");
        use_callbacks = true;
        err = dspqueue_import(dsp_queue_id, htp_packet_callback, htp_error_callback, (void *) h, &dsp_queue);
    }

    if (err) {
        FARF(ERROR, "Queue import failed with 0x%08x", (unsigned) err);
        return err;
    }

    qurt_sysenv_max_hthreads_t hw_threads = { 0 };
    if (qurt_sysenv_get_max_hw_threads(&hw_threads) != QURT_EOK) {
        hw_threads.max_hthreads = 1;
    }
    uint32_t hw_nhvx = (qurt_hvx_get_units() >> 8) & 0xFF;
    uint32_t hw_nth  = hw_threads.max_hthreads;
    if (hw_nth == 0) {
        hw_nth = 1;
    } else if (hw_nth > HTP_MAX_NTHREADS) {
        hw_nth = HTP_MAX_NTHREADS;
    }

    if (n_hvx == 0) {
        n_hvx = hw_nhvx > 0 ? hw_nhvx : 1;
    }
    if (n_hvx > HTP_MAX_NHVX) {
        n_hvx = HTP_MAX_NHVX;
    }
    const uint32_t max_hvx = hw_nth > 2 ? hw_nth - 2 : 1;
    if (n_hvx > max_hvx) {
        n_hvx = max_hvx;
    }

    uint32_t n_threads = hw_nth;

    // layout segments of our contiguous block

    // 1. htp_context : sits at the base (block is 4K-aligned via memalign below)
    size_t offset = sizeof(struct htp_context);

    // 2. main_stack
    size_t offset_main_stack = 0;
    size_t size_main_stack   = 0;
    if (!use_callbacks) {
        offset_main_stack = hex_align_up(offset, 4096);
        size_main_stack   = MAIN_THREAD_STACK_SIZE;
        offset = offset_main_stack + size_main_stack;
    }

    // 3. work_queue
    size_t wq_align  = work_queue_alignof();
    size_t offset_wq = hex_align_up(offset, wq_align);
    size_t size_wq   = work_queue_sizeof(n_hvx, WORK_QUEUE_STACK_SIZE);
    offset           = offset_wq + size_wq;

    // 4. dma_queue
    size_t dma_align = dma_queue_alignof();
    size_t offset_dma = hex_align_up(offset, dma_align);
    size_t size_dma = 0;
    for (uint32_t i = 0; i < n_threads; i++) {
        size_dma  = hex_align_up(size_dma, dma_queue_alignof());
        size_dma += dma_queue_sizeof(256);
    }
    offset = offset_dma + size_dma;

    // 5. hmx_queue
    size_t offset_hmx = 0;
    size_t size_hmx = 0;
    if (n_hmx) {
        size_t hmx_align = hmx_queue_alignof();
        offset_hmx = hex_align_up(offset, hmx_align);
        size_hmx   = hmx_queue_sizeof(HMX_QUEUE_CAPACITY, HMX_QUEUE_STACK_SIZE);
        offset = offset_hmx + size_hmx;
    }

    // 6. dma_proxy
    size_t dp_align         = dma_proxy_alignof();
    size_t offset_dma_proxy = hex_align_up(offset, dp_align);
    size_t size_dma_proxy   = dma_proxy_sizeof(DMA_PROXY_CAPACITY, DMA_PROXY_STACK_SIZE);
    offset                  = offset_dma_proxy + size_dma_proxy;

    size_t footprint = hex_align_up(offset, 128);
    if (size_wq == 0 || size_dma == 0 || size_dma_proxy == 0 || (n_hmx && size_hmx == 0) ||
        footprint < offset || footprint > (64u * 1024u * 1024u)) {
        FARF(ERROR, "Invalid unified context layout footprint %zu\n", footprint);
        dspqueue_close(dsp_queue);
        return AEE_EBADPARM;
    }

    void * block = memalign(4096, footprint);
    if (!block) {
        FARF(ERROR, "Unable to allocate unified block of size %zu\n", footprint);
        dspqueue_close(dsp_queue);
        return AEE_ENOMEMORY;
    }
    memset(block, 0, footprint);

    h->ctx = (struct htp_context *) block;
    struct htp_context * ctx = h->ctx;
    ctx->footprint = footprint;
    ctx->shm.fd    = (uint32_t) -1;
    for (uint32_t i = 0; i < HTP_MAX_MMAPS; i++) {
        ctx->mmap[i].fd = (uint32_t) -1;
    }

    ctx->thread_id   = fastrpc_tid;
    ctx->thread_prio = main_prio;
    ctx->max_vmem    = max_vmem;
    ctx->dsp_queue   = dsp_queue;

    err = vtcm_alloc(ctx, vtcm_size);
    if (err != AEE_SUCCESS) {
        FARF(ERROR, "Unable to allocate VTCM");
        htp_iface_stop(handle);
        return AEE_ENOMEMORY;
    }

    HAP_setFARFRuntimeLoggingParams(0xffff, NULL, 0);

    // Set client class
    {
        HAP_power_request_t request;
        memset(&request, 0, sizeof(HAP_power_request_t));
        request.type    = HAP_power_set_apptype;
        request.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;

        if ((err = HAP_power_set((void *) ctx, &request)) != 0) {
            htp_iface_stop(handle);
            return err;
        }
    }

    ctx->hmx_enabled = (n_hmx != 0);
    if ((err = power_up(ctx, power_mode)) != AEE_SUCCESS) {
        htp_iface_stop(handle);
        return err;
    }

    ctx->n_threads = n_threads;
    ctx->n_hvx     = n_hvx;
    ctx->n_hvx_div = init_fastdiv_values(ctx->n_hvx);

    // Initialize DMA queues
    uint8_t * dma_ptr_curr = (uint8_t *) ((uintptr_t) block + offset_dma);
    size_t size_dma_q = dma_queue_sizeof(256);

    for (int i = 0; i < ctx->n_threads; i++) {
        dma_ptr_curr = (uint8_t *) hex_align_up((uintptr_t) dma_ptr_curr, dma_queue_alignof());
        ctx->dma[i] = dma_queue_init(dma_ptr_curr, 256, &ctx->trace[i]);
        if (!ctx->dma[i]) {
            FARF(ERROR, "Unable to initialize DMA queue %d\n", i);
            htp_iface_stop(handle);
            return AEE_ENOMEMORY;
        }
        dma_ptr_curr += size_dma_q;
    }

    ctx->main_th = (htp_thread_t) { 0, ctx->dma[0], &ctx->trace[0] };

    ctx->ddr_spad_size = HTP_DDR_SPAD_SIZE;
    ctx->ddr_spad_base = memalign(128, ctx->ddr_spad_size);
    if (!ctx->ddr_spad_base) {
        FARF(ERROR, "Unable to allocate %zu bytes DDR scratchpad\n", ctx->ddr_spad_size);
        htp_iface_stop(handle);
        return AEE_ENOMEMORY;
    }

    htp_thread_reset();

    void * wq_ptr = (void *) ((uintptr_t) block + offset_wq);
    ctx->hvx_queue = work_queue_init(wq_ptr, n_hvx, WORK_QUEUE_STACK_SIZE, ctx->dma, ctx->trace);
    if (!ctx->hvx_queue) {
        FARF(ERROR, "Unable to initialize HVX work queue\n");
        htp_iface_stop(handle);
        return AEE_ENOMEMORY;
    }

    ctx->hmx_queue   = NULL;
    if (n_hmx) {
        void * hmx_ptr = (void *) ((uintptr_t) block + offset_hmx);
        ctx->hmx_queue = hmx_queue_init(hmx_ptr, HMX_QUEUE_CAPACITY, HMX_QUEUE_STACK_SIZE, ctx->vtcm_rctx, ctx->dma, ctx->trace);
        if (!ctx->hmx_queue) {
            FARF(ERROR, "Unable to initialize HMX work queue\n");
            htp_iface_stop(handle);
            return AEE_ENOMEMORY;
        }
    }
    FARF(HIGH, "HMX %s (n_hmx=%d)", ctx->hmx_enabled ? "enabled" : "disabled", n_hmx);

    void * dp_ptr  = (void *) ((uintptr_t) block + offset_dma_proxy);
    ctx->dma_proxy = dma_proxy_init(dp_ptr, DMA_PROXY_CAPACITY, DMA_PROXY_STACK_SIZE, ctx->dma, ctx->trace);
    if (!ctx->dma_proxy) {
        FARF(ERROR, "Unable to initialize DMA proxy\n");
        htp_iface_stop(handle);
        return AEE_ENOMEMORY;
    }

    ctx->main_stack = NULL;
    ctx->main_thread = 0;
    atomic_store(&ctx->killed, false);

    if (!use_callbacks) {
        // Start main compute thread
        ctx->main_stack = (void *) ((uintptr_t) block + offset_main_stack);

        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_stack_addr(&attr, ctx->main_stack);
        qurt_thread_attr_set_stack_size(&attr, size_main_stack);
        qurt_thread_attr_set_priority(&attr, main_prio);
        qurt_thread_attr_set_name(&attr, "htp-main");

        int err_thread = qurt_thread_create(&ctx->main_thread, &attr, htp_main_thread, ctx);
        if (err_thread) {
            FARF(ERROR, "Unable to create htp main thread: %d", err_thread);
            htp_iface_stop(handle);
            return AEE_ENOMEMORY;
        }
    }

    FARF(HIGH, "session %u started: n-hvx %u vtcm-size %zu vtcm-rctx %u n-threads %u thread-id %d thread-prio %d \n",
         sess_id, ctx->n_hvx, ctx->vtcm_size, ctx->vtcm_rctx, ctx->n_threads, ctx->thread_id, ctx->thread_prio);

    return AEE_SUCCESS;
}

AEEResult htp_iface_stop(remote_handle64 handle) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h || !h->ctx) {
        return AEE_EBADPARM;
    }
    struct htp_context * ctx = h->ctx;

    // Signal termination before closing the queue so callback-mode process_ops stops too
    atomic_store(&ctx->killed, true);
    if (ctx->main_thread) {
        int status;
        (void) qurt_thread_join(ctx->main_thread, &status);
        ctx->main_thread = 0;
    }

    int close_err = AEE_SUCCESS;
    if (ctx->dsp_queue) {
        close_err = dspqueue_close(ctx->dsp_queue);
        ctx->dsp_queue = NULL;
        if (close_err != 0) {
            FARF(ERROR, "Queue close failed with 0x%08x", (unsigned) close_err);
        }
    }

    if (ctx->hvx_queue) {
        work_queue_free(ctx->hvx_queue);
        ctx->hvx_queue = NULL;
    }

    if (ctx->hmx_queue) {
        hmx_queue_free(ctx->hmx_queue);
        ctx->hmx_queue = NULL;
    }
    ctx->hmx_enabled = false;

    if (ctx->dma_proxy) {
        dma_proxy_free(ctx->dma_proxy);
        ctx->dma_proxy = NULL;
    }

    for (uint32_t i = 0; i < ctx->n_threads; i++) {
        if (ctx->dma[i]) {
            dma_queue_free(ctx->dma[i]);
            ctx->dma[i] = NULL;
        }
    }

    // Release active buffer mappings before freeing ctx so CDSP 32-bit vmem never leaks across restarts
    for (uint32_t i = 0; i < HTP_MAX_MMAPS; i++) {
        if (ctx->mmap[i].size) {
            htp_munmap(ctx->mmap[i].base, ctx->mmap[i].size, ctx->mmap[i].flags);
            ctx->mmap[i].size  = 0;
            ctx->mmap[i].base  = 0;
            ctx->mmap[i].fd    = (uint32_t) -1;
            ctx->mmap[i].flags = 0;
        }
    }

    vtcm_free(ctx);

    if (ctx->ddr_spad_base) {
        free(ctx->ddr_spad_base);
        ctx->ddr_spad_base = NULL;
        ctx->ddr_spad_size = 0;
    }

    if (ctx->profiler) {
        qurt_pmu_enable(0);
        ctx->profiler = 0;
    }

    if (ctx->etm) {
        HAP_user_etm_disable();
        ctx->etm = false;
    }

    if (ctx->hvx_powered || ctx->hmx_powered || ctx->clk_valid) {
        power_down(ctx);
    }

    free(ctx);
    h->ctx = NULL;

    return close_err;
}

AEEResult htp_iface_hwinfo(remote_handle64 handle, uint32_t * n_threads, uint32_t * n_hvx, uint32_t * n_hmx, uint64_t * vtcm_size) {
    (void)handle;
    if (!n_threads || !n_hvx || !n_hmx || !vtcm_size) {
        return AEE_EBADPARM;
    }

    qurt_sysenv_max_hthreads_t hw_threads = { 0 };
    if (qurt_sysenv_get_max_hw_threads(&hw_threads) != QURT_EOK) {
        hw_threads.max_hthreads = 1;
    }
    uint32_t hw_nhvx = (qurt_hvx_get_units() >> 8) & 0xFF;

    uint32_t n_threads_val = hw_threads.max_hthreads;
    if (n_threads_val == 0) {
        n_threads_val = 1;
    } else if (n_threads_val > HTP_MAX_NTHREADS) {
        n_threads_val = HTP_MAX_NTHREADS;
    }

    uint32_t n_hvx_val = hw_nhvx;
    if (n_hvx_val > HTP_MAX_NHVX) {
        n_hvx_val = HTP_MAX_NHVX;
    }
    const uint32_t max_hvx_val = n_threads_val > 2 ? n_threads_val - 2 : 1;
    if (n_hvx_val > max_hvx_val) {
        n_hvx_val = max_hvx_val;
    }

    *n_threads = n_threads_val;
    *n_hvx     = n_hvx_val;
    *n_hmx     = 1;

    *vtcm_size = vtcm_query_size();

    return AEE_SUCCESS;
}

static void htp_error_callback(dspqueue_t queue, int error, void * context) {
    // No errors expected on the DSP.
    FARF(ERROR, "Error callback: 0x%08x", (unsigned) error);
}

struct profile_data {
    uint64_t usecs;
    uint64_t cycles_start;
    uint64_t cycles_stop;
    uint32_t pmu_counters[HEX_NUM_PMU_COUNTERS];
};

static inline void profile_start(uint32_t mode, struct profile_data * d) {
    switch (mode) {
        case HTP_PROF_PMU:
            hex_get_pmu(d->pmu_counters);
            // fallthrough
        case HTP_PROF_BASIC:
        case HTP_PROF_TRACE:
            d->usecs  = HAP_perf_get_qtimer_count();
            d->cycles_start = hex_get_cycles();
            break;
        default:
            break;
    }
}

static inline void profile_stop(uint32_t mode, struct profile_data * d) {
    uint32_t pmu_counters[HEX_NUM_PMU_COUNTERS];
    switch (mode) {
        case HTP_PROF_PMU:
            hex_get_pmu(pmu_counters);
            for (int i = 0; i < HEX_NUM_PMU_COUNTERS; i++) {
                d->pmu_counters[i] = pmu_counters[i] - d->pmu_counters[i];
            }
            // fallthrough
        case HTP_PROF_BASIC:
        case HTP_PROF_TRACE:
            d->usecs  = HAP_perf_qtimer_count_to_us(HAP_perf_get_qtimer_count() - d->usecs);
            d->cycles_stop = hex_get_cycles();
            break;
        default:
            break;
    }
}

static int op_fence(struct htp_ops_context * octx) {
    struct htp_context *ctx = octx->ctx;
    struct htp_thread_trace * tr = &ctx->trace[0];
    const uint32_t seq  = (uint32_t) octx->op_params[0];
    const uint32_t mode = (uint32_t) octx->op_params[1];

    htp_trace_event_start(tr, HTP_TRACE_EVT_FENCE, (uint16_t) seq);

    const struct htp_tensor * sync = octx->src[0];
    if (!sync || !sync->data) {
        FARF(ERROR, "ggml-hex: op_fence missing sync tensor\n");
        htp_trace_event_stop(tr, HTP_TRACE_EVT_FENCE, (uint16_t) seq);
        return HTP_STATUS_INVAL_PARAMS;
    }
    atomic_uint * sync_fence = (atomic_uint *) (uintptr_t) sync->data;

    if (mode == 1) {
        htp_mdev_group_barrier(octx);

        if (ctx->mdev.idx == 0) {
            htp_fence_write(sync_fence, seq, octx->status);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_FENCE, (uint16_t) seq);
        FARF(HIGH, "ggml-hex: sync-signal : fence %p seq 0x%x status %d\n", sync_fence, seq, octx->status);
        return octx->status;
    }

    int status = HTP_STATUS_OK;
    uint64_t spins = 0;
    while (1) {
        uint32_t sync_seq;
        uint32_t sync_status;
        htp_fence_read(sync_fence, &sync_seq, &sync_status);
        if ((int32_t)(sync_seq - seq) >= 0) {
            if (sync_status > HTP_STATUS_OK) {
                FARF(ERROR, "ggml-hex: sync-wait peer failed with status %u : fence %p seq 0x%x\n", sync_status, sync_fence, seq);
                status = sync_status;
            }
            break;
        }
        if (++spins > HTP_FENCE_TIMEOUT) {
            FARF(ERROR, "ggml-hex: sync-wait TIMEOUT : fence %p spins %llu seq 0x%x\n", sync_fence, spins, seq);
            status = HTP_STATUS_INTERNAL_ERR;
            break;
        }
        hex_pause();
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_FENCE, (uint16_t) seq);

    FARF(HIGH, "ggml-hex: sync-done : fence %p spins %llu seq 0x%x\n", sync_fence, spins, seq);
    return status;
}

static int op_mdev_group(struct htp_ops_context * octx) {
    struct htp_context * ctx = octx->ctx;
    const struct htp_tensor * sync = octx->src[0];
    if (!sync || (sync->ne[1] > 1 && !sync->data)) {
        FARF(ERROR, "ggml-hex: op_mdev_group invalid sync tensor\n");
        return HTP_STATUS_INVAL_PARAMS;
    }
    ctx->mdev.idx   = (uint16_t) octx->op_params[0];
    ctx->mdev.count = (uint16_t) sync->ne[1];
    if (ctx->mdev.count > 1) {
        ctx->mdev.count_div = init_fastdiv_values(ctx->mdev.count);
        ctx->mdev.fence_base = (uint8_t *) (uintptr_t) sync->data;
    } else {
        ctx->mdev.fence_base = NULL;
    }
    return HTP_STATUS_OK;
}

static int execute_op(struct htp_ops_context * octx) {
    switch (octx->op) {
        case HTP_OP_MDEV_GROUP:
            return op_mdev_group(octx);

        case HTP_OP_FENCE:
            return op_fence(octx);

        case HTP_OP_ALLREDUCE:
        case HTP_OP_ALLREDUCE_ADD:
            return op_allreduce(octx);

        case HTP_OP_MUL_MAT:
        case HTP_OP_MUL_MAT_ADD:
            return op_matmul(octx);

        case HTP_OP_MUL_MAT_ID:
            return op_matmul_id(octx);

        case HTP_OP_MUL_MAT_ID_NX:
            return op_matmul_id_nx(octx);

        case HTP_OP_MUL_MAT_NX:
        case HTP_OP_MUL_MAT_NX_GLU:
            return op_matmul_nx(octx);

        case HTP_OP_MUL:
        case HTP_OP_ADD:
        case HTP_OP_SUB:
        case HTP_OP_DIV:
        case HTP_OP_ADD_ID:
        case HTP_OP_MUL_ID:
            return op_binary(octx);

        case HTP_OP_NORM:
        case HTP_OP_RMS_NORM:
        case HTP_OP_RMS_NORM_MUL:
        case HTP_OP_RMS_NORM_MUL_ADD:
        case HTP_OP_RMS_NORM_MUL_GLU:
        case HTP_OP_SCALE:
        case HTP_OP_CLAMP:
        case HTP_OP_LEAKY_RELU:
        case HTP_OP_SQR:
        case HTP_OP_SQRT:
        case HTP_OP_UNARY_SOFTPLUS:
        case HTP_OP_UNARY_SIGMOID:
        case HTP_OP_UNARY_SILU:
        case HTP_OP_UNARY_GELU:
        case HTP_OP_UNARY_GELU_QUICK:
        case HTP_OP_UNARY_GELU_ERF:
        case HTP_OP_UNARY_NEG:
        case HTP_OP_UNARY_EXP:
        case HTP_OP_UNARY_TANH:
        case HTP_OP_UNARY_ABS:
        case HTP_OP_UNARY_LOG:
        case HTP_OP_UNARY_RELU:
        case HTP_OP_UNARY_STEP:
        case HTP_OP_UNARY_CEIL:
        case HTP_OP_UNARY_SGN:
        case HTP_OP_L2_NORM:
        case HTP_OP_HADAMARD:
            return op_unary(octx);

        case HTP_OP_GLU_SWIGLU:
        case HTP_OP_GLU_SWIGLU_OAI:
        case HTP_OP_GLU_SWIGLU_CLAMP:
        case HTP_OP_GLU_GEGLU:
        case HTP_OP_GLU_GEGLU_QUICK:
        case HTP_OP_GLU_GEGLU_ERF:
        case HTP_OP_GLU_REGLU:
        case HTP_OP_GLU_SIGMOID:
            return op_glu(octx);

        case HTP_OP_SOFTMAX:
            return op_softmax(octx);

        case HTP_OP_ROPE:
            return op_rope(octx);

        case HTP_OP_FLASH_ATTN_EXT:
            return op_flash_attn_ext(octx);

        case HTP_OP_SET_ROWS:
            return op_set_rows(octx);

        case HTP_OP_GET_ROWS:
            return op_get_rows(octx);

        case HTP_OP_SUM:
            return op_sum(octx);

        case HTP_OP_SUM_ROWS:
            return op_sum_rows(octx);

        case HTP_OP_CPY:
        case HTP_OP_CPY_FENCE:
            return op_cpy(octx);

        case HTP_OP_REPEAT:
            return op_repeat(octx);

        case HTP_OP_ARGSORT:
            return op_argsort(octx);

        case HTP_OP_TOP_K:
            return op_top_k(octx);

        case HTP_OP_ARGMAX:
            return op_argmax(octx);

        case HTP_OP_SSM_CONV:
            return op_ssm_conv(octx);

        case HTP_OP_SSM_SCAN:
            return op_ssm_scan(octx);

        case HTP_OP_CUMSUM:
            return op_cumsum(octx);

        case HTP_OP_TOP_K_MASK:
            return op_top_k_mask(octx);

        case HTP_OP_FILL:
            return op_fill(octx);

        case HTP_OP_DIAG:
            return op_diag(octx);

        case HTP_OP_REL_MASK:
            return op_rel_mask(octx);

        case HTP_OP_SOLVE_TRI:
            return op_solve_tri(octx);

        case HTP_OP_PAD:
            return op_pad(octx);

        case HTP_OP_IM2COL:
            return op_im2col(octx);

        case HTP_OP_IM2COL_3D:
            return op_im2col_3d(octx);

        case HTP_OP_CONV_2D:
        case HTP_OP_CONV_3D:
            return op_conv_2d(octx);

        case HTP_OP_CONV_2D_DW:
            return op_conv_2d_dw(octx);

        case HTP_OP_ROLL:
            return op_roll(octx);

        case HTP_OP_TIMESTEP_EMBEDDING:
            return op_timestep_embedding(octx);

        case HTP_OP_POOL_2D:
            return op_pool_2d(octx);

        case HTP_OP_POOL_1D:
            return op_pool_1d(octx);

        case HTP_OP_DSV4_HC_PRE:
            return op_dsv4_hc_pre(octx);

        case HTP_OP_DSV4_HC_POST:
            return op_dsv4_hc_post(octx);

        case HTP_OP_DSV4_HC_COMB:
            return op_dsv4_hc_comb(octx);

        case HTP_OP_CONCAT:
            return op_concat(octx);

        case HTP_OP_GATED_DELTA_NET:
            return op_gated_delta_net(octx);

        case HTP_OP_LIGHTNING_INDEXER:
            return op_lightning_indexer(octx);

        case HTP_OP_TRI:
            return op_unary(octx);

        case HTP_OP_UPSCALE:
            return op_upscale(octx);

        case HTP_OP_INVALID:
            break;
    }

    FARF(ERROR, "Unknown Op %u", octx->op);
    return HTP_STATUS_NO_SUPPORT;
}

_Static_assert(HTP_MAX_MMAPS <= 64, "HTP_MAX_MMAPS exceeds uint64_t reuse mask");

static inline void drop_mmap(struct htp_context *ctx, struct htp_mmap *m) {
    if (m->size) {
        FARF(ALWAYS, "unmap : fd %u base 0x%llx size %llu", m->fd, (unsigned long long) m->base, (unsigned long long) m->size);
        htp_munmap(m->base, m->size, m->flags);
        m->size = 0;
        m->base = 0;
        m->fd   = -1;
        m->flags = 0;
    }
}

static inline bool reuse_buf(struct htp_context *ctx, uint64_t *m_reuse, struct htp_buf_desc *b) {
    if (b->fd == ctx->shm.fd) {
        b->base = ctx->shm.base;
        return true;
    }

    b->base = 0;

    for (uint32_t i=0; i<HTP_MAX_MMAPS; i++) {
        struct htp_mmap *m = ctx->mmap + i;
        if (m->size && m->fd == b->fd && m->flags == b->flags) {
            if (m->size >= b->size) {
                b->base   = m->base;
                *m_reuse |= (UINT64_C(1) << i);
                return true;
            }
            drop_mmap(ctx, m);
        }
    }

    return false;
}

static inline bool mmap_buf(struct htp_context *ctx, struct htp_buf_desc *b) {
    if (b->base) return true; // already mapped

    // Reuse an already-mapped slot if the same fd appears multiple times in one batch
    for (uint32_t i = 0; i < HTP_MAX_MMAPS; i++) {
        struct htp_mmap *m = &ctx->mmap[i];
        if (m->size >= b->size && m->fd == b->fd && m->flags == b->flags) {
            b->base = m->base;
            return true;
        }
    }

    // find unused mapping
    for (uint32_t i=0; i < HTP_MAX_MMAPS; i++) {
        struct htp_mmap *m = &ctx->mmap[i];
        if (!m->size) {
            uint64_t va = htp_mmap(b->fd, b->size, b->flags);
            if (va == 0) {
                FARF(HIGH, "mmap failed (will attempt defrag) : fd %u size %llu", b->fd, (unsigned long long) b->size);
                return false;
            }

            m->base   = b->base = va;
            m->fd     = b->fd;
            m->size   = b->size;
            m->flags  = b->flags;

            FARF(ALWAYS, "mmap : fd %u base 0x%llx size %llu flags 0x%x", m->fd, (unsigned long long) m->base, (unsigned long long) m->size, m->flags);
            return true;
        }
    }

    FARF(ERROR, "mmap failed : exceeded mapping capacity limit of %u", HTP_MAX_MMAPS);
    return false;
}

static bool prep_op_bufs(struct htp_context *ctx, struct htp_buf_desc *bufs, uint32_t n_bufs) {
    uint64_t m_reuse = 0; // mmap reuse mask (index from ctx->mmap array)
    uint32_t b_reuse = 0; // buf reuse count

    uint64_t m_vmem  = 0; // mapped vmem
    uint64_t e_vmem  = 0; // extra  vmem

    // See what we can reuse
    for (uint32_t i=0; i < n_bufs; i++) {
        struct htp_buf_desc *b = bufs + i;
        if (reuse_buf(ctx, &m_reuse, b)) {
            b_reuse++;
        } else if (!(b->flags & HTP_BUF_EXTENDED)) {
            e_vmem = (b->size > UINT64_MAX - e_vmem) ? UINT64_MAX : (e_vmem + b->size);
        }
        FARF(HIGH, "prep-buf #%u : pass0 fd %u base 0x%llx size %llu flags 0x%x", i, b->fd, (unsigned long long) b->base, (unsigned long long) b->size, b->flags);
    }

    if (b_reuse == n_bufs) return true; // all bufs reuse existing mappings

    // See how much vmem we have mmaped right now
    for (uint32_t i=0; i<HTP_MAX_MMAPS; i++) {
        if (!(ctx->mmap[i].flags & HTP_BUF_EXTENDED)) {
            m_vmem += ctx->mmap[i].size;
        }
    }

    FARF(HIGH, "prep-bufs : pass1 mmap-vmem %zu extra-vmem %zu max-vmem %zu : n-bufs %u b-reuse %u",
            (size_t) m_vmem, (size_t) e_vmem, (size_t) ctx->max_vmem, n_bufs, b_reuse);

    if (m_vmem > ctx->max_vmem || e_vmem > (ctx->max_vmem - m_vmem)) {
        // Drop unused mappings
        for (uint32_t i=0; i < HTP_MAX_MMAPS; i++) {
            const bool used = (m_reuse & (UINT64_C(1) << i)) != 0;
            if (!used && !(ctx->mmap[i].flags & HTP_BUF_EXTENDED)) {
                drop_mmap(ctx, ctx->mmap + i);
            }
        }
    }

    // Create missing mappings (pass 1)
    bool mmap_ok = true;
    for (uint32_t i=0; i < n_bufs; i++) {
        struct htp_buf_desc *b = bufs + i;
        if (!mmap_buf(ctx, b)) {
            mmap_ok = false;
            break;
        }
        FARF(HIGH, "prep-buf #%u : pass1 fd %u base 0x%llx size %llu flags 0x%x", i, b->fd, (unsigned long long) b->base, (unsigned long long) b->size, b->flags);
    }

    if (!mmap_ok) {
        // Attempt defragmentation: drop all 32-bit mappings and unused extended mappings to free slots (pass 2)
        FARF(HIGH, "prep-bufs : dropping 32-bit and unused extended mappings to defragment address space");
        for (uint32_t i=0; i < HTP_MAX_MMAPS; i++) {
            const bool used = (m_reuse & (UINT64_C(1) << i)) != 0;
            if (!(ctx->mmap[i].flags & HTP_BUF_EXTENDED) || !used) {
                drop_mmap(ctx, ctx->mmap + i);
            }
        }

        for (uint32_t i=0; i < n_bufs; i++) {
            struct htp_buf_desc *b = bufs + i;
            if (!(b->flags & HTP_BUF_EXTENDED) && b->fd != ctx->shm.fd) {
                b->base = 0;
            }
            if (!mmap_buf(ctx, b)) {
                FARF(ERROR, "prep-bufs : mmap failed after defragmentation (fd %u size %llu)", b->fd, (unsigned long long) b->size);
                return false;
            }
            FARF(HIGH, "prep-buf #%u : pass2 fd %u base 0x%llx size %llu flags 0x%x", i, b->fd, (unsigned long long) b->base, (unsigned long long) b->size, b->flags);
        }
    }

    return true;
}

static bool prep_tensor(struct htp_context *ctx, struct htp_buf_desc *bufs, uint32_t n_bufs, struct htp_tensor *tens, uint32_t idx, struct htp_tensor *t) {
    (void) ctx;
    (void) tens;
    uint64_t offset = t->data;
    uint32_t bi     = t->bi;

    if (bi >= n_bufs || bufs[bi].base == 0 || offset > bufs[bi].size || (uint64_t) t->size > bufs[bi].size - offset) {
        FARF(ERROR, "prep-tensor #%u: invalid buffer index %u (n-bufs %u) or range [%llu +%u] (buf size %llu)",
             idx, bi, n_bufs, (unsigned long long) offset, t->size, bi < n_bufs ? (unsigned long long) bufs[bi].size : 0ULL);
        return false;
    }

    t->data  = bufs[bi].base + offset;  // update data to the actual pointer

    FARF(HIGH, "prep-tensor #%u: bi %u offset %llu size %u data 0x%llx : %u:%u:%u:%u", idx, t->bi, (unsigned long long) offset, t->size, (unsigned long long) t->data,
        t->ne[0], t->ne[1], t->ne[2], t->ne[3]);
    return true;
}

static bool prep_tensors(struct htp_context *ctx, struct htp_buf_desc *bufs, uint32_t n_bufs, struct htp_tensor *tens, uint32_t n_tens) {
    for (uint32_t i=0; i < n_tens; i++) {
        if (!prep_tensor(ctx, bufs, n_bufs, tens, i, tens + i)) {
            return false;
        }
    }
    return true;
}

static void mdev_group_init(struct htp_context * ctx, const struct htp_opbatch_req * req) {
    memset(&ctx->mdev, 0, sizeof(ctx->mdev));
    ctx->mdev.fence_seq = (uint32_t)((req->seq & 0xfffff) << 12);
}

static int proc_op_req(struct htp_ops_context * octx, struct htp_buf_desc * bufs, uint32_t n_bufs,
                       struct htp_tensor * tens, uint32_t n_tens, uint32_t idx, struct htp_op_desc * op) {
    (void) bufs;
    (void) n_bufs;
    memcpy(octx->op_params,     op->params, sizeof(octx->op_params));
    memcpy(octx->kernel_params, op->kernel_params, sizeof(octx->kernel_params));
    octx->flags     = op->flags;
    octx->op        = op->opcode;
    octx->n_hvx     = octx->ctx->n_hvx;
    octx->n_hvx_div = octx->ctx->n_hvx_div;

    FARF(HIGH, "proc-op #%u: opcode %u flags 0x%x", idx, octx->op, octx->flags);

    // Prep input tensors
    for (uint32_t i=0; i<HTP_OP_MAX_INPUTS; i++) {
        uint16_t src_idx = op->src[i];
        if (src_idx == 0xffff) {
            octx->src[i]     = NULL;
            continue;
        }
        if (src_idx >= n_tens) {
            FARF(ERROR, "proc-op #%u: invalid src[%u] index %u (n-tensors %u)", idx, i, src_idx, n_tens);
            return HTP_STATUS_INVAL_PARAMS;
        }

        struct htp_tensor *src = tens + src_idx;
        octx->src[i]     = src;

        FARF(HIGH, "prep-src #%u: data 0x%llx size %u : %u:%u:%u:%u", op->src[i], (unsigned long long) src->data, src->size,
            src->ne[0], src->ne[1], src->ne[2], src->ne[3]);
    }

    // Prep output tensors
    for (uint32_t i = 0; i < HTP_OP_MAX_OUTPUTS; i++) {
        uint16_t dst_idx = op->dst[i];
        if (dst_idx == 0xffff) {
            octx->dsts[i]    = NULL;
            continue;
        }
        if (dst_idx >= n_tens) {
            FARF(ERROR, "proc-op #%u: invalid dst[%u] index %u (n-tensors %u)", idx, i, dst_idx, n_tens);
            return HTP_STATUS_INVAL_PARAMS;
        }
        struct htp_tensor *dst = tens + dst_idx;
        octx->dsts[i]    = dst;

        FARF(HIGH, "prep-dst[%u] #%u: data 0x%llx size %u : %u:%u:%u:%u", i, dst_idx, (unsigned long long) dst->data, dst->size,
            dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3]);
    }

    htp_mdev_group_barrier(octx);

    int status = execute_op(octx);

    htp_ops_context_set_status(octx, status);


    return octx->status;
}

static void send_opbatch_rsp(struct htp_context * ctx, const struct htp_opbatch_req * req,
                             const struct dspqueue_buffer * dbuf, uint32_t status,
                             const struct profile_data * batch_prof) {
    struct htp_opbatch_rsp rsp;
    memset(&rsp, 0, sizeof(rsp));
    rsp.seq       = req->seq;
    rsp.status    = status;
    rsp.n_bufs    = req->n_bufs;
    rsp.n_tensors = req->n_tensors;
    rsp.n_ops     = req->n_ops;
    if (batch_prof) {
        rsp.usecs        = batch_prof->usecs;
        rsp.cycles_start = batch_prof->cycles_start;
        rsp.cycles_stop  = batch_prof->cycles_stop;
    }

    if (ctx->profiler == HTP_PROF_TRACE) {
        for (uint32_t t = 0; t < ctx->n_threads; t++) {
            rsp.n_traces[t] = ctx->trace[t].count;
        }
    }

    struct dspqueue_buffer write_dbuf = *dbuf;
    write_dbuf.flags = DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER | DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT;

    int err = dspqueue_write(ctx->dsp_queue, 0, 1, &write_dbuf, sizeof(rsp), (const uint8_t *) &rsp, DSPQUEUE_TIMEOUT_NONE);
    if (err != 0) {
        FARF(ERROR, "dspqueue_write failed: 0x%08x", (unsigned) err);
    }
}

static void process_opbatch(struct htp_context * ctx, const struct htp_opbatch_req * req, const struct dspqueue_buffer * dbuf) {
    const uint32_t n_bufs = req->n_bufs;
    const uint32_t n_tens = req->n_tensors;
    const uint32_t n_ops  = req->n_ops;

    const uint64_t b_size  = (uint64_t) sizeof(struct htp_buf_desc)  * n_bufs;
    const uint64_t t_size  = (uint64_t) sizeof(struct htp_tensor)    * n_tens;
    const uint64_t o_size  = (uint64_t) sizeof(struct htp_op_desc)   * n_ops;
    const uint64_t p_size  = (uint64_t) sizeof(struct htp_prof_desc) * n_ops;
    const uint64_t tr_elems = (uint64_t) ctx->n_threads * (uint64_t) req->n_traces;
    const bool     tr_ovf   = tr_elems > (UINT64_MAX / sizeof(struct htp_trace_desc));
    const uint64_t tr_size  = tr_ovf ? UINT64_MAX : tr_elems * sizeof(struct htp_trace_desc);
    const uint64_t hdr_size = b_size + t_size + o_size + p_size;
    const bool     sz_ovf   = tr_ovf || (hdr_size < b_size) || (tr_size > UINT64_MAX - hdr_size);
    const uint64_t total_size = sz_ovf ? UINT64_MAX : (hdr_size + tr_size);

    if (!dbuf->ptr || (uintptr_t) dbuf->ptr < dbuf->offset ||
        n_bufs > HTP_OP_MAX_BUFS || n_tens > HTP_OP_MAX_TENSORS ||
        sz_ovf || (uint64_t) dbuf->size < total_size) {
        FARF(ERROR, "invalid opbatch request ptr %p size %u (req %llu) bufs %u tens %u",
             dbuf->ptr, dbuf->size, (unsigned long long) total_size, n_bufs, n_tens);
        send_opbatch_rsp(ctx, req, dbuf, HTP_STATUS_INVAL_PARAMS, NULL);
        return;
    }

    if (n_ops == 0) {
        send_opbatch_rsp(ctx, req, dbuf, HTP_STATUS_OK, NULL);
        return;
    }

    FARF(HIGH, "processing opbatch #%llu: n-bufs %u n-tensors %u n-ops %u n-traces %u : m-size %u b-size %llu t-size %llu o-size %llu", (unsigned long long) req->seq,
            n_bufs, n_tens, n_ops, req->n_traces, dbuf->size, (unsigned long long) b_size, (unsigned long long) t_size, (unsigned long long) o_size);

    set_batch_clocks(ctx, req->flags, req->clk_override);

    // Setup descriptor pointers
    ctx->shm.fd   = dbuf->fd;
    ctx->shm.base = (uintptr_t) dbuf->ptr - dbuf->offset;

    uint8_t * m_ptr = dbuf->ptr;
    struct htp_buf_desc* bufs = (struct htp_buf_desc*)  m_ptr; m_ptr += b_size;
    struct htp_tensor*   tens = (struct htp_tensor*)    m_ptr; m_ptr += t_size;
    struct htp_op_desc*   ops = (struct htp_op_desc*)   m_ptr; m_ptr += o_size;
    struct htp_prof_desc* pds = (struct htp_prof_desc*) m_ptr;

    struct profile_data batch_prof;
    profile_start(HTP_PROF_BASIC, &batch_prof);

    memset(ctx->trace, 0, sizeof(ctx->trace));
    if (ctx->profiler == HTP_PROF_TRACE) {
        struct htp_trace_desc * trace_events = (struct htp_trace_desc *) (m_ptr + p_size);
        for (uint32_t t = 0; t < ctx->n_threads; t++) {
            ctx->trace[t].events     = &trace_events[(size_t) t * (size_t) req->n_traces];
            ctx->trace[t].max_events = req->n_traces;
        }
    }

    // Clean cache at the start of the batch
    htp_trace_event_start(&ctx->trace[0], HTP_TRACE_EVT_L2FLUSH, 0);
    qurt_mem_cache_clean((qurt_addr_t) 0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
    hex_l2fetch_block(ctx, ctx->footprint);
    htp_trace_event_stop(&ctx->trace[0], HTP_TRACE_EVT_L2FLUSH, 0);

    htp_trace_event_start(&ctx->trace[0], HTP_TRACE_EVT_BUFF, 0);
    const bool bufs_ok = prep_op_bufs(ctx, bufs, n_bufs);
    htp_trace_event_stop(&ctx->trace[0], HTP_TRACE_EVT_BUFF, 0);
    if (!bufs_ok) {
        profile_stop(HTP_PROF_BASIC, &batch_prof);
        send_opbatch_rsp(ctx, req, dbuf, HTP_STATUS_INTERNAL_ERR, &batch_prof);
        return;
    }

    if (!prep_tensors(ctx, bufs, n_bufs, tens, n_tens)) {
        profile_stop(HTP_PROF_BASIC, &batch_prof);
        send_opbatch_rsp(ctx, req, dbuf, HTP_STATUS_INVAL_PARAMS, &batch_prof);
        return;
    }

    struct htp_ops_context *octx = &ctx->octx;
    htp_ops_context_reset(octx, ctx);

    mdev_group_init(ctx, req);

    // Defer HVX worker wakeup until work_queue_run sees n > 1, and defer HMX lock until an op pushes to hmx_queue.
    const uint32_t hmx_iw0 = ctx->hmx_queue ? hmx_queue_write_idx(ctx->hmx_queue) : 0;

    int op_status = HTP_STATUS_OK;
    octx->status  = HTP_STATUS_OK;
    for (uint32_t i = 0; i < n_ops; i++) {
        struct profile_data prof;

        profile_start(ctx->profiler, &prof);

        op_status = proc_op_req(octx, bufs, n_bufs, tens, n_tens, i, &ops[i]);

        profile_stop(ctx->profiler, &prof);

        htp_ops_context_set_status(octx, op_status);

        if (ctx->profiler) {
            pds[i].opcode = ops[i].opcode;
            pds[i].usecs  = prof.usecs;
            pds[i].cycles_start = prof.cycles_start;
            pds[i].cycles_stop = prof.cycles_stop;
            for (int j = 0; j < HEX_NUM_PMU_COUNTERS; j++) {
                pds[i].pmu[j] = prof.pmu_counters[j];
            }
        }
    }

    dma_proxy_flush(ctx->dma_proxy);
    if (ctx->hmx_queue && hmx_queue_write_idx(ctx->hmx_queue) != hmx_iw0) {
        hmx_queue_suspend(ctx->hmx_queue);
        hmx_queue_flush(ctx->hmx_queue);
    }
    work_queue_suspend(ctx->hvx_queue);

    // Flush remaining dirty tensors at the end of the batch
    htp_trace_event_start(&ctx->trace[0], HTP_TRACE_EVT_L2FLUSH, 0);
    qurt_mem_cache_clean((qurt_addr_t) 0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
    htp_trace_event_stop(&ctx->trace[0], HTP_TRACE_EVT_L2FLUSH, 0);

    htp_mdev_group_barrier(octx);

    profile_stop(HTP_PROF_BASIC, &batch_prof);

    send_opbatch_rsp(ctx, req, dbuf, octx->status, &batch_prof);
}

#define DSPQUEUE_READ_TIMEOUT_USEC 5000
#define DSPQUEUE_POLL_TIMEOUT_USEC 100
#define DSPQUEUE_POLL_COUNT        100
#define DSPQUEUE_SPIN_COUNT        2000
#define DSPQUEUE_IDLE_PEEK_USEC    50000

// Scale inter-batch busy-spin, poll window, and idle power-down timeout by power mode
// to eliminate active-clock polling burn in adaptive/capped/power-saver modes without hurting burst latency.
static inline void htp_get_idle_tuning(uint32_t power_mode,
                                       uint32_t * spin_max, uint32_t * poll_max,
                                       uint32_t * poll_us,  uint32_t * peek_us) {
    uint32_t spin = 64, poll = 5, pus = 200, pkus = 5000;
    switch (power_mode) {
        case HTP_POWER_MODE_BURST:
        case HTP_POWER_MODE_BURST_PINNED:
        case HTP_POWER_MODE_HIGH_PERFORMANCE:
            spin = DSPQUEUE_SPIN_COUNT;
            poll = DSPQUEUE_POLL_COUNT;
            pus  = DSPQUEUE_POLL_TIMEOUT_USEC;
            pkus = DSPQUEUE_IDLE_PEEK_USEC;
            break;
        case HTP_POWER_MODE_ADAPTIVE:
        case HTP_POWER_MODE_BALANCED:
        case HTP_POWER_MODE_LOW_BALANCED:
        case HTP_POWER_MODE_SUSTAINED_HIGH_PERFORMANCE:
            spin = 256;
            poll = 20;
            pus  = 150;
            pkus = 25000;
            break;
        default:
            break;
    }
    if (spin_max) *spin_max = spin;
    if (poll_max) *poll_max = poll;
    if (poll_us)  *poll_us  = pus;
    if (peek_us)  *peek_us  = pkus;
}

static void process_ops(struct htp_context * ctx) {
    dspqueue_t queue = ctx->dsp_queue;
    int err;

    uint32_t spin_max, poll_max, poll_us;
    htp_get_idle_tuning(ctx->power_mode, &spin_max, &poll_max, &poll_us, NULL);
    uint32_t poll_count = poll_max;
    uint32_t spin_count = spin_max;

    if (vtcm_acquire(ctx) != AEE_SUCCESS) {
        // Drain one queued batch with an error response so the host never hangs on VTCM contention
        struct htp_opbatch_req req;
        uint32_t r_size = sizeof(req);
        struct dspqueue_buffer dbuf;
        uint32_t n_dbufs = 1;
        uint32_t flags   = 0;
        if (dspqueue_read_noblock(queue, &flags, n_dbufs, &n_dbufs, &dbuf, r_size, &r_size, (uint8_t *) &req) == 0 &&
            r_size >= sizeof(req) && n_dbufs == 1) {
            send_opbatch_rsp(ctx, &req, &dbuf, HTP_STATUS_INTERNAL_ERR, NULL);
        }
        qurt_sleep(1000);
        return;
    }

    while (!atomic_load(&ctx->vtcm_needs_release) && !atomic_load(&ctx->killed)) {
        struct htp_opbatch_req req;
        uint32_t r_size = sizeof(req);

        struct dspqueue_buffer dbuf;
        uint32_t n_dbufs = 1;
        uint32_t flags   = 0;

        err = dspqueue_read_noblock(queue, &flags, n_dbufs, &n_dbufs, &dbuf, r_size, &r_size, (uint8_t *) &req);
        if (err == AEE_EWOULDBLOCK) {
            if (spin_count) {
                --spin_count;
                hex_pause();
                continue;
            }
            if (--poll_count) {
                qurt_sleep(poll_us);
                continue;
            }
            break;
        }

        if (err != 0) {
            FARF(ERROR, "dspqueue_read_noblock failed: 0x%08x", (unsigned) err);
            break;
        }

        if (r_size < sizeof(req) || n_dbufs != 1) {
            FARF(ERROR, "invalid request : size %u n-dbufs %u", r_size, n_dbufs);
            continue;
        }

        // Reset spin and poll counts for valid requests
        spin_count = spin_max;
        poll_count = poll_max;

        process_opbatch(ctx, &req, &dbuf);
    }

    vtcm_release(ctx);
}

static void htp_packet_callback(dspqueue_t queue, int error, void * context) {
    (void) queue;
    (void) error;
    struct htp_handle * h = (struct htp_handle *) context;
    if (h && h->ctx) {
        process_ops(h->ctx);
    }
}

static void htp_main_thread(void * context) {
    struct htp_context * ctx = (struct htp_context *) context;

    FARF(HIGH, "htp-main-thread: started");

    bool     idle  = false;
    unsigned n_err = 0;

    while (!atomic_load(&ctx->killed)) {
        uint32_t flags = 0;
        uint32_t num_buffers = 0;
        uint32_t message_length = 0;
        uint32_t peek_us;
        htp_get_idle_tuning(ctx->power_mode, NULL, NULL, NULL, &peek_us);

        int err = dspqueue_peek(ctx->dsp_queue, &flags, &num_buffers, &message_length, idle ? DSPQUEUE_IDLE_PEEK_USEC : peek_us);
        if (err == 0) {
            if (idle) {
                if (power_wake_hvx(ctx) != AEE_SUCCESS) {
                    ++n_err;
                    // Drain one queued batch with an error response so the host never hangs on HVX wake failure
                    struct htp_opbatch_req req;
                    uint32_t r_size = sizeof(req);
                    struct dspqueue_buffer dbuf;
                    uint32_t n_dbufs = 1;
                    uint32_t r_flags = 0;
                    if (dspqueue_read_noblock(ctx->dsp_queue, &r_flags, n_dbufs, &n_dbufs, &dbuf, r_size, &r_size, (uint8_t *) &req) == 0 &&
                        r_size >= sizeof(req) && n_dbufs == 1) {
                        send_opbatch_rsp(ctx, &req, &dbuf, HTP_STATUS_INTERNAL_ERR, NULL);
                    }
                    if (n_err > 100) {
                        FARF(ERROR, "power_wake_hvx failed %u times in a row, exiting", n_err);
                        break;
                    }
                    qurt_sleep(1000);
                    continue;
                }
                idle = false;
            }
            n_err = 0;
            process_ops(ctx);
        } else if (err == AEE_EWOULDBLOCK || err == AEE_EEXPIRED || err == QURT_ETIMEDOUT) {
            n_err = 0;
            if (!idle) {
                qurt_hvx_unlock();
                power_down(ctx);
                idle = true;
            }
        } else {
            ++n_err;
            if (err == AEE_EBADSTATE || err == AEE_EBADITEM || err == AEE_EBADPARM || n_err > 1000) {
                FARF(ERROR, "dspqueue_peek failed: 0x%08x (%u in a row), exiting", (unsigned) err, n_err);
                break;
            }
            // Retry transient dspqueue_peek errors so the host queue stays drained
            if (n_err <= 8 || (n_err % 100) == 0) {
                FARF(ERROR, "dspqueue_peek failed: 0x%08x (%u in a row), retrying", (unsigned) err, n_err);
            }
            qurt_sleep(1000);
        }
    }

    FARF(HIGH, "htp-main-thread: stopped");
}
