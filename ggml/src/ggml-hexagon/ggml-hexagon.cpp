#define _USE_MATH_DEFINES

#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <atomic>
#include <memory>
#include <chrono>
#include <mutex>
#include <thread>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <sstream>
#include <iomanip>
#include <unordered_set>
#include <unordered_map>
#include <regex>
#include <queue>
#include <deque>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>

#ifdef _WIN32
#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#       define NOMINMAX
#    endif
#    include <windows.h>
#    include <sal.h>
#else
#    include <fcntl.h>
#    include <semaphore.h>
#    include <unistd.h>
#    if defined(__linux__)
#        include <sched.h>
#        include <sys/syscall.h>
#    endif
#endif

#pragma clang diagnostic ignored "-Wnested-anon-types"
#pragma clang diagnostic ignored "-Wlanguage-extension-token"
#pragma clang diagnostic ignored "-Wgnu-anonymous-struct"
#pragma clang diagnostic ignored "-Wmicrosoft-enum-value"

#include <AEEStdErr.h>
#include <dspqueue.h>
#include <rpcmem.h>

#define GGML_COMMON_IMPL_CPP
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-common.h"
#include "ggml-hexagon.h"
#include "ggml-impl.h"
#include "ggml-quants.h"
#include "htp-opnode.h"
#include "htp/htp-ops.h"
#include "htp/htp-vtcm.h"
#include "htp_iface.h"
#include "htp-drv.h"
#include "htp-repack.h"
#include "htp-common.h"
#include "htp-kparams.h"
#include "htp-fusion.h"
#include "htp-lower.h"

using intvec  = std::vector<int>;
using uintvec = std::vector<unsigned int>;
using u32vec  = std::vector<uint32_t>;

#define GGML_HEXAGON_MAX_SESSIONS          16

struct ggml_hexagon_device_config {
    int         physical_idx = 0;
    int         virtual_idx  = 0;
    int         domain_id    = 0;
    std::string domain_name;
    std::string name;

    std::vector<ggml_hexagon_device_config> mdev_group;
};

static ggml_hexagon_device_config opt_device_configs[GGML_HEXAGON_MAX_SESSIONS];

int    opt_arch       = 0; // autodetect
size_t opt_ndev       = 1;
size_t opt_nhvx       = 0; // use all
int    opt_nhmx       = 1; // when set, enable HMX; when 0, use HVX only
size_t opt_vtcm_size  = 0; // VTCM size override in bytes; 0 = auto-detect
size_t opt_vmem       = HTP_OP_MAX_VMEM_DEFAULT;  // max available va space for buffer mappings
int    opt_etm        = 0;
int    opt_verbose    = 0;
int    opt_profile    = 0; // profiling mode (0-disabled, 1-basic, 2-pmu)
// hui: host buffers (CPU-assigned weights such as per_layer_token_embd pinned in rpcmem) speed up prefill
// but are unpageable memory: on by default only with enough memory free (see ggml_hexagon_init)
bool   opt_hostbuf    = false;
bool   opt_dma64      = false;
int    opt_power_mode = HTP_POWER_MODE_BURST; // DCVS/HMX power profile requested at session start

// matmuls whose weights stay in host memory (layers not offloaded with -ngl) run on the NPU when they have at least
// this many tokens: the scheduler copies the weight into a compute buffer, where it is repacked at runtime
// (GGML_HEXAGON_OFFLOAD, 0 = off). Small batches stay on the CPU, where reading the weight once is cheaper.
static int opt_offload_batch = 32;

static const std::pair<const char *, int> htp_power_mode_names[] = {
    { "low_power_saver",            HTP_POWER_MODE_LOW_POWER_SAVER },
    { "power_saver",                HTP_POWER_MODE_POWER_SAVER },
    { "high_power_saver",           HTP_POWER_MODE_HIGH_POWER_SAVER },
    { "low_balanced",               HTP_POWER_MODE_LOW_BALANCED },
    { "balanced",                   HTP_POWER_MODE_BALANCED },
    { "high_performance",           HTP_POWER_MODE_HIGH_PERFORMANCE },
    { "sustained_high_performance", HTP_POWER_MODE_SUSTAINED_HIGH_PERFORMANCE },
    { "burst",                      HTP_POWER_MODE_BURST },
    { "adaptive",                   HTP_POWER_MODE_ADAPTIVE },
    { "capped",                     HTP_POWER_MODE_CAPPED },
    { "capped_low",                 HTP_POWER_MODE_CAPPED_LOW },
    { "burst_pinned",               HTP_POWER_MODE_BURST_PINNED },
    { "default",                    HTP_POWER_MODE_BURST },
};

static int htp_power_mode_from_str(const char * s) {
    for (auto & e : htp_power_mode_names) {
#if defined(_MSC_VER)
        if (_stricmp(s, e.first) == 0) {
#else
        if (strcasecmp(s, e.first) == 0) {
#endif
            return e.second;
        }
    }
    return -1;
}

static const char * htp_power_mode_to_str(int mode) {
    for (auto & e : htp_power_mode_names) {
        if (e.second == mode) {
            return e.first;
        }
    }
    return "unknown";
}

static bool htp_power_mode_uses_block_wait(int mode) {
    return mode != HTP_POWER_MODE_BURST &&
           mode != HTP_POWER_MODE_HIGH_PERFORMANCE &&
           mode != HTP_POWER_MODE_BURST_PINNED;
}

static uint32_t htp_vcorner_from_str(const char * s) {
    if (!s || !s[0]) return HTP_VCORNER_DEFAULT;
    static const std::pair<const char *, uint32_t> corners[] = {
        { "svs2",       HTP_VCORNER_SVS2       },
        { "svs",        HTP_VCORNER_SVS        },
        { "svs_plus",   HTP_VCORNER_SVS_PLUS   },
        { "nom",        HTP_VCORNER_NOM        },
        { "nom_plus",   HTP_VCORNER_NOM_PLUS   },
        { "turbo",      HTP_VCORNER_TURBO      },
        { "turbo_plus", HTP_VCORNER_TURBO_PLUS },
        { "turbo_l1",   HTP_VCORNER_TURBO_PLUS },
        { "turbo_l2",   HTP_VCORNER_TURBO_L2   },
        { "turbo_l3",   HTP_VCORNER_TURBO_L3   },
        { "turbo_l4",   HTP_VCORNER_TURBO_L4   },
        { "turbo_l5",   HTP_VCORNER_TURBO_L5   },
        { "max",        HTP_VCORNER_MAX        },
    };
    for (const auto & e : corners) {
#if defined(_MSC_VER)
        if (_stricmp(s, e.first) == 0) return e.second;
#else
        if (strcasecmp(s, e.first) == 0) return e.second;
#endif
    }
    return HTP_VCORNER_DEFAULT;
}

static uint32_t opt_decode_core          = HTP_VCORNER_DEFAULT;
static uint32_t opt_decode_bus           = HTP_VCORNER_DEFAULT;
static uint32_t opt_prefill_bus          = HTP_VCORNER_DEFAULT;
static uint32_t opt_decode_prot_bus      = 0; // 0 = profile default, 1 = off, 2 = on
static uint32_t opt_decode_ddr_perf      = 0; // 0 = profile default, 1 = off, 2 = on
static uint32_t opt_hmx_gate             = 0; // 0 = profile default, 1 = off, 2 = on
static uint32_t opt_bus_perf_mode        = 0; // 0 = high, 1 = low, 2 = high_d1, 3 = high_d2
static uint32_t opt_core_perf_mode       = 0; // 0 = high, 1 = low
static uint32_t opt_lpm_mode             = 0; // 0 = level1, 1 = level2 (apcr), 2 = enable_all
static int      opt_mem_bound_max_tokens = 1;

size_t opt_mbuf_dyn    = 512ul * 1024 * 1024;      // max dynamic (compute) buffer size
size_t opt_mbuf_static = 1ul * 1024 * 1024 * 1024; // max static (weight/KV) buffer size
size_t opt_mbuf_total  = 0;                        // total buffer space limit (0 = unconstrained)

int    opt_mm_hmx_min_nrows = HTP_MM_HMX_MIN_NROWS; // rows at or below this stay on HVX
int    opt_graph_cache   = 16384; // lowered graphs kept for reuse, in nodes (0 = only the last graph)
int    opt_mm_select     = 3; // 3 = W8A8 INT HMX -> FP16 HMX -> HVX -> CPU (default), 2 = FP16 HMX -> HVX -> CPU, 1 = HVX -> CPU, 0 = CPU
int    opt_mm_fwht       = 1; // 0 = off, 1 = auto (default, Q6_K/Q8_0/F8_E4M3), 2 = always enable online block-32 FWHT in W8A8 HMX matmul
int    opt_fa_select     = 3; // 3 = INT HMX W8A8 (default) -> FP16 HMX -> HVX -> CPU, 2 = FP16 HMX -> HVX -> CPU, 1 = HVX -> CPU, 0 = CPU
int    opt_fa_split      = 1; // 1 = head-split + team-split when n_kv_heads < N_cores (default), 0 = off
int    opt_li_select     = 2; // 2 = HMX -> HVX, 1 = HVX, 0 = CPU (unsupported)
int    opt_gdn_select    = 2; // 2 = HMX -> HVX, 1 = HVX, 0 = CPU (unsupported)
int    opt_ssm_select    = 2; // 2 = HMX -> HVX, 1 = HVX, 0 = CPU (unsupported)
int    opt_ar_select     = 2; // 2 = fused ALLREDUCE+ADD (default), 1 = unfused ALLREDUCE, 0 = fallback to CPY+FENCE
int    opt_ar_scatter    = 1; // 1 = reduce-scatter the fused ALLREDUCE+ADD (default), 0 = full reduction

// Default PMU events, if profiling with PMU (mode=2) is enabled
// See https://docs.qualcomm.com/doc/80-N2040-60/topic/pmu-events.html
//     https://docs.qualcomm.com/doc/80-N2040-61/topic/hvx-pmu-events.html
static u32vec opt_pmu_evt { 0x3, 0x111, 0x100, 0x105, 0x240, 0x256, 0x7D, 0x8C };

int    opt_opbatch   = 2048; // max number of ops in a batch
int    opt_opqueue   = 8;    // max number of pending batches
int    opt_optrace   = 0;    // trace buffer size per thread (0 means default)
int    opt_oppoll    = -1;   // -1 = predictive sleep-then-poll, 0 = block, 1 = spin, >1 = hybrid ms
int    opt_host_uclamp = -1; // -1 = phase-aware (boost on prefill, 0 on decode), 0 = off, 1 = 320, >1 = exact uclamp_min
int    opt_fastrpc_qos = -1; // -1 = auto (burst/hp/burst_pinned only), 0 = off, 1 = pm_qos, 2 = adaptive
int    opt_auto_cap_prefill = 0; // cap compute clocks when cumulative prefill tokens >= N (0 = off)
int    opt_clk_fd    = -1;   // optional live DSP clock telemetry file (GGML_HEXAGON_CLK_FILE)
int    opt_opfusion  = 1;    // enable/disable op fusion
int    opt_oplower   = 1;    // lower internal F32 ops to F16 (0: off, 1: on)
int    opt_rt_repack = 1;    // runtime repacking: 0 = disabled, 1 = all tileable weights (default)

static std::regex* opt_opfilter = NULL; // regex of ops to not claim

static const char * status_to_str(uint32_t status) {
    switch (status) {
        case HTP_STATUS_OK:
            return "OK";
        case HTP_STATUS_NO_SUPPORT:
            return "NO-SUPPORT";
        case HTP_STATUS_INVAL_PARAMS:
            return "INVAL-PARAMS";
        case HTP_STATUS_VTCM_TOO_SMALL:
            return "VTCM-TOO-SMALL";
        case HTP_STATUS_INTERNAL_ERR:
            return "INTERNAL-ERROR";
        default:
            return "UNKNOWN";
    }
}

// ** debug helpers

static void ggml_hexagon_dump_op_exec(const char * sess_name, const htp_opnode & node, const uint32_t req_flags) {
    if (!opt_verbose) return;

    GGML_LOG_DEBUG("ggml-hex: %s execute-op %s|flags 0x%x\n",
                   sess_name, htp_format_op(node, HTP_OPFMT_EXEC).c_str(), req_flags);
}

static void ggml_hexagon_dump_op_supp(const char * sess_name, const struct ggml_tensor * op, bool supp) {
    if (!opt_verbose) return;

    GGML_LOG_DEBUG("ggml-hex: %s supports-op %s|%s\n",
                   sess_name, htp_format_op(op, HTP_OPFMT_SUPP).c_str(), supp ? "yes" : "no");
}

static const char * htp_event_name(uint16_t id) {
    switch (id) {
        case HTP_TRACE_EVT_DMA:            return "DMA";
        case HTP_TRACE_EVT_HVX_COMP:       return "HVX_COMP";
        case HTP_TRACE_EVT_HVX_A_QUANT:    return "HVX_A_QUANT";
        case HTP_TRACE_EVT_HVX_A_PREP:     return "HVX_A_PREP";
        case HTP_TRACE_EVT_HVX_W_DEQUANT:  return "HVX_W_DEQUANT";
        case HTP_TRACE_EVT_HVX_W_PREP:     return "HVX_W_PREP";
        case HTP_TRACE_EVT_HVX_O_PROC:     return "HVX_O_PROC";
        case HTP_TRACE_EVT_HVX_FA_QK:      return "HVX_QK_FA";
        case HTP_TRACE_EVT_HVX_FA_SFM:     return "HVX_SFM_FA";
        case HTP_TRACE_EVT_HVX_FA_Q_PREP:  return "HVX_Q_PREP";
        case HTP_TRACE_EVT_HVX_FA_K_PREP:  return "HVX_K_PREP";
        case HTP_TRACE_EVT_HVX_FA_V_PREP:  return "HVX_V_PREP";
        case HTP_TRACE_EVT_HVX_GDN_PREP:   return "HVX_GDN_PREP";
        case HTP_TRACE_EVT_HVX_GDN_SOLVE:  return "HVX_GDN_SOLVE";
        case HTP_TRACE_EVT_HVX_GDN_V_PREP: return "HVX_GDN_V_PREP";
        case HTP_TRACE_EVT_HVX_GDN_D_PREP: return "HVX_GDN_D_PREP";
        case HTP_TRACE_EVT_HVX_GDN_OUT:    return "HVX_GDN_OUT";
        case HTP_TRACE_EVT_HVX_GDN_STATE:  return "HVX_GDN_STATE";
        case HTP_TRACE_EVT_HVX_GDN_REM:    return "HVX_GDN_REM";
        case HTP_TRACE_EVT_HMX_COMP:       return "HMX_COMP";
        case HTP_TRACE_EVT_L2FLUSH:        return "L2FLUSH";
        case HTP_TRACE_EVT_INIT:           return "INIT";
        case HTP_TRACE_EVT_BUFF:           return "BUFF";
        case HTP_TRACE_EVT_FENCE:          return "FENCE";
        default:                           return "UNKNOWN";
    }
}

static void ggml_hexagon_dump_op_prof(const char * sess_name, const htp_opnode & node, const htp_prof_desc & pd) {
    if (!opt_profile) return;

    uint32_t op_usec = pd.usecs;
    uint32_t op_cycles = pd.cycles_stop - pd.cycles_start;
    const uint32_t * pmu = pd.pmu;

    char pmu_str[256] = "";
    if (opt_profile == 2) {
        static_assert(HTP_PROF_PMU_NCNT == 8, "current implementation assumes 8 PMU counters");
        snprintf(pmu_str, sizeof(pmu_str), " pmu [%u,%u,%u,%u,%u,%u,%u,%u]",
                pmu[0], pmu[1], pmu[2], pmu[3], pmu[4], pmu[5], pmu[6], pmu[7]);
    }

    float mhz = op_usec > 0 ? (float) op_cycles / op_usec : 0.0f;
    GGML_LOG_DEBUG("ggml-hex: %s profile-op %s|usec %u cycles %u start %u mhz %.1f%s\n",
                   sess_name, htp_format_op(node, HTP_OPFMT_PROF).c_str(), op_usec, op_cycles, pd.cycles_start, mhz, pmu_str);
}

static void ggml_hexagon_dump_batch_prof(const char * sess_name, const htp_opbatch_rsp & rsp) {
    uint64_t batch_cycles = rsp.cycles_stop - rsp.cycles_start;
    float batch_mhz = rsp.usecs > 0 ? (float) batch_cycles / rsp.usecs : 0.0f;

    char evt_str[256] = "----";
    if (opt_profile == 3) {
        static_assert(HTP_OP_MAX_NTHREADS == 10, "current implementation assumes 10 trace counters");
        snprintf(evt_str, sizeof(evt_str), "evt-cnt %u,%u,%u,%u,%u,%u,%u,%u,%u,%u",
                rsp.n_traces[0], rsp.n_traces[1], rsp.n_traces[2], rsp.n_traces[3],
                rsp.n_traces[4], rsp.n_traces[5], rsp.n_traces[6], rsp.n_traces[7],
                rsp.n_traces[8], rsp.n_traces[9]);
    }

    GGML_LOG_DEBUG("ggml-hex: %s profile-op OPBATCH|----|n-ops %u|%s|----|----|usec %u cycles %llu start %llu mhz %.1f\n",
                   sess_name, rsp.n_ops, evt_str, rsp.usecs, (unsigned long long) batch_cycles, (unsigned long long) rsp.cycles_start, batch_mhz);
}

static void ggml_hexagon_dump_trace_events(const char * sess_name, const htp_opbatch_rsp & rsp,
                                           const htp_trace_desc * trace_events, uint32_t n_threads, uint32_t n_traces) {
    if (opt_profile == 3 && trace_events) {
        for (uint32_t t = 0; t < n_threads; t++) {
            uint32_t count = std::min(rsp.n_traces[t], n_traces);
            for (uint32_t idx = 0; idx < count; idx++) {
                const auto & e = trace_events[t * n_traces + idx];
                bool is_stop = (e.info & 0x8000) != 0;
                uint16_t info = e.info & 0x7FFF;
                GGML_LOG_DEBUG("ggml-hex: %s trace-evt %s: thread %u info %u %s %u\n",
                               sess_name, htp_event_name(e.id), t, info, is_stop ? "stop" : "start", e.cycles);
            }
        }
    }
}

// ** backend sessions

struct ggml_hexagon_opbatch;
struct ggml_hexagon_opqueue;
struct ggml_hexagon_shared_buffer;
struct ggml_hexagon_fence_buffer;
struct ggml_hexagon_session;
struct ggml_backend_hexagon_device_context;

struct ggml_hexagon_mdev_group {
    uint32_t idx   = 0;
    uint32_t count = 1;
    std::vector<std::unique_ptr<ggml_hexagon_session>> sessions;
};

struct ggml_backend_hexagon_comm_context {
    std::vector<ggml_backend_t> backends;
    size_t                      n_backends = 0;
    volatile uint32_t *         fence_slots[GGML_HEXAGON_MAX_SESSIONS] = {};
    ggml_tensor                 fence_tensors[GGML_HEXAGON_MAX_SESSIONS] = {};
};

struct ggml_hexagon_event {
    ggml_hexagon_session * sess         = nullptr;
    ggml_hexagon_session * fence_sess   = nullptr;
    volatile uint32_t *    fence_slot   = nullptr;
    ggml_tensor            fence_tensor = {};
    uint32_t               seq          = 0;
};

struct ggml_hexagon_session {
    std::string      name;
    remote_handle64  handle        = 0;
    dspqueue_t       queue         = nullptr;
    uint32_t         session_id    = 0;
    uint32_t         domain_id     = 0;
    uint64_t         queue_id      = 0;
    int              phys_idx      = 0;
    int              virt_idx      = 0;
    bool             valid_session = false;
    bool             valid_handle  = false;
    bool             valid_queue   = false;
    bool             valid_iface   = false;

    ggml_hexagon_opbatch* op_batch = nullptr;
    ggml_hexagon_opqueue* op_queue = nullptr;

    std::unordered_set<ggml_hexagon_shared_buffer *>                     buffers;
    std::unordered_map<int, std::unique_ptr<ggml_hexagon_shared_buffer>> cloned_buffers;
    std::unordered_set<ggml_hexagon_session *>                           virt_peers;
    std::unordered_set<ggml_hexagon_session *>                           phys_peers;

    uint32_t n_threads   = 0;
    uint32_t n_hvx       = 0;
    uint32_t n_hmx       = 0;
    uint64_t vtcm_size   = 0;
    size_t   max_vmem    = 0;
    uint32_t fence_seq   = 0;

    std::atomic<uint64_t> batch_req_seq{0};
    std::atomic<uint64_t> batch_rsp_seq{0};
    std::atomic<uint32_t> last_error{HTP_STATUS_OK};

    // lowered graphs by uid: a target and a draft context alternate, and a MoE model with experts on the CPU splits
    // into many graphs per token, so one entry would be rebuilt on every call
    struct cached_graph {
        std::vector<htp_opnode> nodes;
        uint64_t                last_use = 0;
        int64_t                 n_tokens = 0; // largest batch through a weight matmul, 0 if there is none
        bool                    has_hmx  = false;
    };
    std::unordered_map<uint64_t, cached_graph> cached_graphs;
    size_t                                     cached_n_nodes  = 0;
    uint64_t                                   cached_use_count = 0;
    bool                                       mem_bound = false; // hint for phase-aware decode clocks
    bool                                       cap_compute = false; // sustained long-prefill thermal guard hint
    bool                                       graph_has_hmx = true;
    int64_t                                    prefill_tokens_acc = 0;
    int64_t                                    last_prefill_us = 0;
    int64_t                                    last_prefill_ntok = 0;
    uint64_t                                   last_prefill_uid = 0;
    uint64_t                                   ema_decode_us = 0;
    uint64_t                                   ema_prefill_us = 0;
    uint32_t                                   ema_decode_n_ops = 0;
    uint32_t                                   ema_prefill_n_ops = 0;
    struct pending_batch_info {
        uint32_t n_ops       = 0;
        bool     mem_bound   = false;
        bool     cap_compute = false;
    };
    std::deque<pending_batch_info>             pending_batches;
    int32_t                                    host_uclamp_val = -1;

    ggml_hexagon_mdev_group                mdev;
    ggml_backend_dev_t                     dev       = nullptr;
    ggml_backend_hexagon_device_context *  dev_ctx   = nullptr;
    ggml_hexagon_shared_buffer *           shm_buf   = nullptr;
    ggml_hexagon_fence_buffer *            fence_buf = nullptr;

    ggml_hexagon_session(const ggml_hexagon_device_config & config, ggml_backend_dev_t dev = nullptr, uint32_t mdev_idx = 0, uint32_t mdev_count = 0) noexcept(false);
    ~ggml_hexagon_session() noexcept(true);

    const char* c_name() const { return name.c_str(); }

    void allocate(const ggml_hexagon_device_config & config) noexcept(false);
    void release() noexcept(true);

    uint8_t *   alloc_fence(uint32_t n_slots = 1);
    void        free_fence(void * ptr, uint32_t n_slots = 1);
    ggml_tensor make_fence_tensor(const volatile void * slot, uint32_t n_slots = 1) const;
    uint32_t    next_fence_seq() {
        if (++fence_seq == 0) fence_seq = 1;
        return fence_seq;
    }

    uint8_t *                                         mdev_fence_slot = nullptr;
    std::unordered_map<uint64_t, volatile uint32_t *> cpy_fence_slots;

    void enqueue_mdev_group();
    void enqueue_op(const htp_opnode & node, bool fusable = false);
    void enqueue_cpy(const ggml_tensor * src, ggml_tensor * dst, const ggml_tensor * sync_tensor = nullptr, uint32_t fence_seq = 0);
    void enqueue_fence(const ggml_tensor * sync_tensor, uint32_t fence_seq = 0, bool wait = true);
    void enqueue_allreduce(const ggml_tensor * dst, const std::vector<const ggml_tensor *> & src_tensors,
                           const std::vector<const ggml_tensor *> & sync_tensors, uint32_t rank, uint32_t n_ranks,
                           uint32_t fence_seq_entry = 0, uint32_t fence_seq_exit = 0);

    void start_batch();
    void flush_sync(bool all = true);
    void flush_async();
    void flush_batch(size_t min_ops = 1);
    void flush_peers();
    void flush_pending(bool all = true);

    void mmap_buffers();
    void clone_buffer(const ggml_hexagon_shared_buffer*);
    void release_buffer(const ggml_hexagon_shared_buffer*);
    void unclone_buffer(const ggml_hexagon_shared_buffer*);

    void add_peer(ggml_hexagon_session * peer) {
        if (this->phys_idx == peer->phys_idx) {
            virt_peers.insert(peer);
        } else {
            phys_peers.insert(peer);
        }
    }
};

const char * htp_session_name(const struct ggml_hexagon_session * sess) { return sess->c_name(); }
size_t       htp_session_vtcm_size(const struct ggml_hexagon_session * sess) { return htp_vtcm_usable_size(sess->vtcm_size); }
uint32_t     htp_session_n_hvx(const struct ggml_hexagon_session * sess) { return sess->n_hvx; }
uint32_t     htp_session_n_hmx(const struct ggml_hexagon_session * sess) { return sess->n_hmx; }
uint32_t     htp_session_mdev_count(const struct ggml_hexagon_session * sess) { return sess->mdev.count; }

// ** backend buffers

struct ggml_backend_hexagon_device_context {
    int                        dev_id;
    ggml_hexagon_device_config config;
    ggml_backend_dev_t         dev = nullptr;

    ggml_backend_buffer_type buffer_type       = {};
    ggml_backend_buffer_type host_buffer_type  = {};
    ggml_backend_buffer_type fence_buffer_type = {};

    std::unique_ptr<ggml_hexagon_session> sess;

    ggml_backend_hexagon_device_context(int dev_id, const ggml_hexagon_device_config & config, ggml_backend_dev_t dev);
    ~ggml_backend_hexagon_device_context();

    const char * c_name() const { return config.name.c_str(); }

    ggml_hexagon_session * session() {
        if (!sess) {
            sess = std::make_unique<ggml_hexagon_session>(config, dev);
        }
        return sess.get();
    }
};

struct ggml_backend_hexagon_buffer_type_context {
    ggml_backend_hexagon_buffer_type_context(const std::string & name, ggml_backend_hexagon_device_context * dev_ctx) {
        this->dev_ctx = dev_ctx;
        this->name    = name;
    }

    ggml_backend_hexagon_device_context * dev_ctx;
    std::string                           name;
};

// MemAvailable from /proc/meminfo in bytes, 0 where it cannot be read
static size_t ggml_hexagon_mem_available() {
    FILE * f = fopen("/proc/meminfo", "r");
    if (!f) {
        return 0;
    }
    char line[256];
    size_t kib = 0;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "MemAvailable: %zu kB", &kib) == 1) {
            break;
        }
    }
    fclose(f);
    return kib * 1024;
}

// RAM to leave free when allocating rpcmem (GGML_HEXAGON_MEM_RESERVE, MiB, default 2048). rpcmem cannot be
// swapped or reclaimed, and taking the last of it brought a 12 GB phone down instead of failing the allocation.
static size_t ggml_hexagon_mem_reserve() {
    static const size_t reserve = [] {
        const char * s = getenv("GGML_HEXAGON_MEM_RESERVE");
        const long long mb = s ? atoll(s) : 2048;
        if (mb <= 0) {
            return (size_t) 0;
        }
        const size_t u_mb = (size_t) mb;
        return u_mb > (SIZE_MAX >> 20) ? SIZE_MAX : (u_mb << 20);
    }();
    return reserve;
}

// rpcmem allocated by this process, and the RAM available when the first block was allocated. The pages of a block
// are only taken when they are written (repack), so MemAvailable lags the allocations: the budget counts them instead.
static std::atomic<size_t> g_rpcmem_bytes{0};
static size_t              g_rpcmem_baseline = 0;
static std::mutex          g_rpcmem_mutex;

static size_t ggml_backend_hexagon_rpcmem_bytes() {
    return g_rpcmem_bytes.load();
}

struct ggml_hexagon_rpcmem_block {
    uint8_t * base = nullptr;
    int       fd   = -1;
    size_t    size = 0;

    std::unordered_set<ggml_hexagon_session *> clones;

    ggml_hexagon_rpcmem_block(size_t size) {
        {
            std::lock_guard<std::mutex> lock(g_rpcmem_mutex);
            if (g_rpcmem_bytes == 0 || g_rpcmem_baseline == 0) {
                g_rpcmem_baseline = ggml_hexagon_mem_available();
            }
            const size_t reserve = ggml_hexagon_mem_reserve();
            auto exceeds_budget = [&](size_t baseline) {
                return baseline && (size > baseline || g_rpcmem_bytes > baseline - size ||
                                    reserve > baseline - g_rpcmem_bytes - size);
            };
            if (exceeds_budget(g_rpcmem_baseline)) {
                // Re-sample MemAvailable once in case the OS reclaimed memory; never add g_rpcmem_bytes because unfaulted blocks still count as free.
                const size_t live_avail = ggml_hexagon_mem_available();
                if (live_avail > g_rpcmem_baseline) {
                    g_rpcmem_baseline = live_avail;
                }
            }
            if (exceeds_budget(g_rpcmem_baseline)) {
                char msg[256];
                snprintf(msg, sizeof(msg),
                         "ggml-hex: rpcmem_alloc of %zu MiB (%zu MiB already) would leave less than %zu MiB of the %zu MiB available (GGML_HEXAGON_MEM_RESERVE)",
                         size >> 20, g_rpcmem_bytes.load() >> 20, reserve >> 20, g_rpcmem_baseline >> 20);
                throw std::runtime_error(msg);
            }
            g_rpcmem_bytes += size;
        }
        base = (uint8_t *) rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, size);
        if (!base) {
            std::lock_guard<std::mutex> lock(g_rpcmem_mutex);
            g_rpcmem_bytes -= size;
            if (g_rpcmem_bytes == 0) {
                g_rpcmem_baseline = 0;
            }
            throw std::runtime_error("ggml-hex: rpcmem_alloc failed");
        }
        fd = rpcmem_to_fd(base);
        if (fd < 0) {
            rpcmem_free(base);
            std::lock_guard<std::mutex> lock(g_rpcmem_mutex);
            g_rpcmem_bytes -= size;
            if (g_rpcmem_bytes == 0) {
                g_rpcmem_baseline = 0;
            }
            throw std::runtime_error("ggml-hex: rpcmem_to_fd failed");
        }
        this->size = size;
    }

    ~ggml_hexagon_rpcmem_block() {
        if (base) {
            rpcmem_free(base);
            std::lock_guard<std::mutex> lock(g_rpcmem_mutex);
            g_rpcmem_bytes -= size;
            if (g_rpcmem_bytes == 0) {
                g_rpcmem_baseline = 0;
            }
        }
    }
};

struct ggml_hexagon_shared_buffer {
    ggml_hexagon_session *                     sess;
    std::shared_ptr<ggml_hexagon_rpcmem_block> mem;
    bool     mapped;
    bool     pinned;
    bool     extended;
    bool     written = false; // weights that a graph writes

    const char * c_name() const { return sess->c_name(); }
    uint8_t *    base()   const { return mem ? mem->base : nullptr; }
    size_t       size()   const { return mem ? mem->size : 0;  }
    int          fd()     const { return mem ? mem->fd   : -1; }

    void mmap() {
        if (!this->mem)   return;
        if (this->mapped) return;

        GGML_ASSERT(!this->pinned || !this->extended);

        fastrpc_map_flags flags = this->pinned ? FASTRPC_MAP_FD : (this->extended ? FASTRPC_MAP_FD_DELAYED_EXTENDED : FASTRPC_MAP_FD_DELAYED);

        int err = fastrpc_mmap(sess->domain_id, fd(), (void *) base(), 0, size(), flags);
        if (err != 0) {
            if (this->extended) {
                flags = FASTRPC_MAP_FD_EXTENDED;
            }
            HEX_VERBOSE("ggml-hex: %s mmap failed (err 0x%08x), retrying in 100ms...\n", sess->c_name(), (unsigned) err);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            err = fastrpc_mmap(sess->domain_id, fd(), (void *) base(), 0, size(), flags);
        }

        if (err != 0) {
            GGML_LOG_ERROR("ggml-hex: %s buffer mapping failed : domain_id %d size %zu fd %d error 0x%08x\n", sess->c_name(),
                    sess->domain_id, size(), fd(), (unsigned) err);
            if (!this->pinned) {
                GGML_LOG_ERROR("ggml-hex: %s possibly out of IOVA space, try --no-host\n", sess->c_name());
            }
            throw std::runtime_error("ggml-hex: fastrpc_mmap failed (see log for details)");
        }

        HEX_VERBOSE("ggml-hex: %s mapped buffer: base %p size %zu fd %d pinned %u extended %u\n",
                sess->c_name(), (void *) base(), size(), fd(), pinned, extended);

        this->mapped = true;
    }

    void unmap() {
        if (!this->mapped) return;

        if (!this->pinned && mem) {
            // HTP might still hold a reference, tell it drop it
            htp_iface_munmap(sess->handle, fd());
        }

        if (mem) {
            fastrpc_munmap(sess->domain_id, fd(), (void *) base(), size());
        }

        HEX_VERBOSE("ggml-hex: %s unmapped buffer: base %p size %zu fd %d\n", sess->c_name(),
                (void *) base(), size(), fd());

        this->mapped = false;
    }

    void alloc(size_t size) {
        if (this->mem) return;

        this->mem = std::make_shared<ggml_hexagon_rpcmem_block>(size);

        HEX_VERBOSE("ggml-hex: %s allocated buffer: base %p size %zu fd %d pinned %d\n", sess->c_name(),
                    (void *) base(), this->size(), fd(), (int) pinned);
        if (this->pinned) {
            mmap();
        }
    }

    void free() {
        unmap();
        // The memory is freed when the shared_ptr refcount drops to 0.
        HEX_VERBOSE("ggml-hex: %s release ref on buffer: base %p size %zu fd %d\n", sess->c_name(),
                    (void *) base(), size(), fd());
        this->mem  = nullptr;
    }

    ggml_hexagon_shared_buffer(ggml_hexagon_session * sess, size_t size, bool pinned = false) {
        this->sess     = sess;
        this->mapped   = false;
        this->pinned   = pinned;
        this->extended = false;

        // Size adjustment inside the buffer class: 4K aligned data size + 4K guard page
        size_t guard_offset = (size + 4095) & ~4095;
        size_t total_size   = guard_offset + 4096;
        if (!pinned && opt_dma64) {
            constexpr size_t extended_align = 2 * 1024 * 1024;
            total_size = (total_size + extended_align - 1) & ~(extended_align - 1);
        }

        alloc(total_size);
    }

    // Clone constructor for cross-session mapping
    ggml_hexagon_shared_buffer(ggml_hexagon_session * sess, const ggml_hexagon_shared_buffer & other) {
        this->sess     = sess;
        this->mem      = other.mem;
        this->mapped   = false;
        this->pinned   = false;
        this->extended = other.extended;
    }

    ~ggml_hexagon_shared_buffer() {
        free();
    }
};

struct ggml_hexagon_fence_buffer : public ggml_hexagon_shared_buffer {
    uint8_t *             data       = nullptr;
    uint32_t              slot_count = 0;
    uint32_t              slot_head  = 0;
    std::vector<uint32_t> free_slots;
    ggml_backend_buffer   backend_buffer{};

    static size_t size_of(size_t n_slots) {
        return n_slots * HTP_FENCE_SLOT_SIZE;
    }

    ggml_hexagon_fence_buffer(ggml_hexagon_shared_buffer * shm_buf, ggml_backend_buffer_type_t buft, size_t offset, size_t n_slots)
        : ggml_hexagon_shared_buffer(shm_buf->sess, *shm_buf),
          data(shm_buf->base() + offset),
          slot_count(n_slots),
          slot_head(0) {
        GGML_ASSERT((uintptr_t) data % HEX_L2_LINE_SIZE == 0);
        this->mapped           = shm_buf->mapped;
        backend_buffer.buft    = buft;
        backend_buffer.context = static_cast<ggml_hexagon_shared_buffer *>(this);
        backend_buffer.size    = size_of(n_slots);
    }

    ~ggml_hexagon_fence_buffer() {
        this->mapped = false;
    }

    uint8_t * alloc_slot(uint32_t n_slots = 1) {
        uint8_t * ptr = nullptr;
        if (n_slots == 1 && !free_slots.empty()) {
            uint32_t slot = free_slots.back();
            free_slots.pop_back();
            ptr = data + (size_t) slot * HTP_FENCE_SLOT_SIZE;
        } else if (slot_head + n_slots <= slot_count) {
            uint32_t slot = slot_head;
            slot_head += n_slots;
            ptr = data + (size_t) slot * HTP_FENCE_SLOT_SIZE;
        }
        if (ptr) {
            memset(ptr, 0, (size_t) n_slots * HTP_FENCE_SLOT_SIZE);
        }
        return ptr;
    }

    void free_slot(void * ptr, uint32_t n_slots = 1) {
        if (!ptr) return;
        uint32_t slot = ((uint8_t *) ptr - data) / HTP_FENCE_SLOT_SIZE;
        for (uint32_t i = 0; i < n_slots; i++) {
            free_slots.push_back(slot + i);
        }
    }
};

inline uint8_t * ggml_hexagon_session::alloc_fence(uint32_t n_slots) {
    uint8_t * ptr = fence_buf->alloc_slot(n_slots);
    GGML_ASSERT(ptr);
    return ptr;
}

inline void ggml_hexagon_session::free_fence(void * ptr, uint32_t n_slots) {
    if (fence_buf) {
        fence_buf->free_slot(ptr, n_slots);
    }
}

inline ggml_tensor ggml_hexagon_session::make_fence_tensor(const volatile void * slot, uint32_t n_slots) const {
    ggml_tensor t {};
    t.buffer = &this->fence_buf->backend_buffer;
    t.extra  = (void *) (uintptr_t) HTP_TENSOR_FENCE;
    t.data   = const_cast<void *>(slot);
    t.type   = GGML_TYPE_I8;
    t.ne[0]  = HTP_FENCE_SLOT_SIZE;
    t.ne[1]  = (int64_t) n_slots;
    t.ne[2]  = 1;
    t.ne[3]  = 1;
    t.nb[0]  = 1;
    t.nb[1]  = HTP_FENCE_SLOT_SIZE;
    t.nb[2]  = t.nb[1] * t.ne[1];
    t.nb[3]  = t.nb[2];
    t.op     = GGML_OP_NONE;
    return t;
}

static void ggml_backend_hexagon_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    sbuf->sess->buffers.erase(sbuf);
    sbuf->sess->unclone_buffer(sbuf);
    delete sbuf;
}

static void * ggml_backend_hexagon_buffer_get_base(ggml_backend_buffer_t buffer) {
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    return sbuf->base();
}

static enum ggml_status ggml_backend_hexagon_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    auto sess = sbuf->sess;

    HEX_VERBOSE("ggml-hex: %s init-tensor %s : base %p data %p nbytes %zu\n", sess->c_name(),
                tensor->name, (void *) sbuf->base(), tensor->data, ggml_nbytes(tensor));

    tensor->extra = (void *) (uintptr_t) 0;

    return GGML_STATUS_SUCCESS;
}

// Copy into rpcmem with up to 4 threads. Model loading copies every NPU weight once, from the page cache of the mmapped
// file: one thread spends most of its time on page faults, so large copies are split.
static void ggml_hexagon_copy_parallel(void * dst, const void * src, size_t size) {
    constexpr size_t min_chunk = 4u << 20;
    const int n = (int) std::min<size_t>(4, size / min_chunk);
    if (n <= 1) {
        memcpy(dst, src, size);
        return;
    }
    const size_t chunk = (size / n + 4095) & ~(size_t) 4095;
    std::thread workers[3];
    for (int i = 1; i < n; ++i) {
        workers[i - 1] = std::thread([=]() {
            const size_t off = chunk * i;
            if (off < size) {
                memcpy((char *) dst + off, (const char *) src + off, std::min(chunk, size - off));
            }
        });
    }
    memcpy(dst, src, std::min(chunk, size));
    for (int i = 1; i < n; ++i) {
        workers[i - 1].join();
    }
}

static bool ggml_hexagon_bf16_fits_f16(const void * data, size_t size) {
    const uint16_t * p = (const uint16_t *) data;
    const size_t n = size / sizeof(uint16_t);
    for (size_t i = 0; i < n; ++i) {
        const uint16_t a = p[i] & 0x7FFFu;
        if (a > 0x477Fu && a < 0x7F80u) {
            return false;
        }
    }
    return true;
}

static void ggml_backend_hexagon_buffer_set_tensor(ggml_backend_buffer_t buffer,
                                                   ggml_tensor *         tensor,
                                                   const void *          data,
                                                   size_t                offset,
                                                   size_t                size) {
    auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess = sbuf->sess;

    sess->flush_sync();

    if (ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        ggml_hexagon_tensor_set_flags(tensor, HTP_TENSOR_WEIGHT);
    }

    HEX_VERBOSE("ggml-hex: %s set-tensor %s : data %p offset %zu size %zu usage %d flags 0x%x\n",
        sess->c_name(), tensor->name, data, offset, size, (int) buffer->usage, ggml_hexagon_tensor_get_flags(tensor));

    // a weight already repacked at run time holds tiles: whole matrices (an expert of a MUL_MAT_ID weight, rewritten
    // by an expert cache) are repacked in place; raw bytes would be read as tiles
    if (ggml_hexagon_tensor_get_flags(tensor) & HTP_TENSOR_TILED) {
        const size_t matrix = (size_t) tensor->ne[1] * ggml_row_size(tensor->type, tensor->ne[0]);
        GGML_ASSERT(offset % matrix == 0 && size % matrix == 0 && "partial writes of a tiled tensor must be whole matrices");
        GGML_ASSERT(htp_repack_tensor_tiled_range(tensor, data, offset, size));
        return;
    }

    if (htp_tensor_is_stored_f16(tensor)) {
        htp_pack_tensor_lowered_f16(tensor, data, offset, size);
        return;
    }

    // tile a weight as it is uploaded: the tiles are written straight from the loader's data (the file mapping),
    // which saves the raw copy and the repack of the first graph. ggml_hexagon_graph_repack() turns it back if no
    // MUL_MAT reads it.
    if (offset == 0 && size == ggml_nbytes(tensor) &&
        ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && ggml_hexagon_tensor_can_tile(tensor) &&
        (tensor->type != GGML_TYPE_BF16 || ggml_hexagon_bf16_fits_f16(data, size))) {
        htp_repack_tensor_tiled(tensor, data, size);
        ggml_hexagon_tensor_set_flags(tensor, HTP_TENSOR_TILED);
        return;
    }

    ggml_hexagon_copy_parallel((char *) tensor->data + offset, data, size);
}

static void ggml_backend_hexagon_buffer_get_tensor(ggml_backend_buffer_t buffer,
                                                   const ggml_tensor *   tensor,
                                                   void *                data,
                                                   size_t                offset,
                                                   size_t                size) {
    auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess = sbuf->sess;
    const uint32_t flags = ggml_hexagon_tensor_get_flags(tensor);

    HEX_VERBOSE("ggml-hex: %s get-tensor %s : data %p offset %zu size %zu usage %d flags 0x%x\n",
            sess->c_name(), tensor->name, data, offset, size, (int) buffer->usage, flags);

    if (flags & HTP_TENSOR_TILED) {
        htp_unpack_tensor_tiled(data, tensor, offset, size);
        return;
    }
    if (htp_tensor_is_stored_f16(tensor)) {
        htp_unpack_tensor_lowered_f16(data, tensor, offset, size);
        return;
    }

    memcpy(data, (const char *) tensor->data + offset, size);
}

static bool ggml_backend_hexagon_buffer_cpy_tensor(ggml_backend_buffer_t      buffer,
                                                   const struct ggml_tensor * src,
                                                   struct ggml_tensor *       dst) {
    // we might optimize this later, for now take the slow path (ie get/set_tensor)
    return false;

    GGML_UNUSED(buffer);
    GGML_UNUSED(src);
    GGML_UNUSED(dst);
}

static void ggml_backend_hexagon_buffer_set_tensor_2d(ggml_backend_buffer_t buffer,
                                                      ggml_tensor *         tensor,
                                                      const void *          data,
                                                      size_t                offset,
                                                      size_t                size,
                                                      size_t                n_copies,
                                                      size_t                stride_tensor,
                                                      size_t                stride_data) {
    auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess = sbuf->sess;

    sess->flush_sync();

    if (ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        ggml_hexagon_tensor_set_flags(tensor, HTP_TENSOR_WEIGHT);
    }

    HEX_VERBOSE("ggml-hex: %s set-tensor-2d %s : data %p offset %zu size %zu n_copies %zu stride_tensor %zu stride_data %zu usage %d flags 0x%x\n",
                sess->c_name(), tensor->name, data, offset, size, n_copies, stride_tensor, stride_data, (int) buffer->usage, ggml_hexagon_tensor_get_flags(tensor));

    if (htp_tensor_is_stored_f16(tensor)) {
        for (size_t i = 0; i < n_copies; i++) {
            htp_pack_tensor_lowered_f16(tensor, (const uint8_t *) data + i * stride_data, offset + i * stride_tensor, size);
        }
        return;
    }

    for (size_t i = 0; i < n_copies; i++) {
        memcpy((uint8_t *) tensor->data + offset + i * stride_tensor, (const uint8_t *) data + i * stride_data, size);
    }
}

static void ggml_backend_hexagon_buffer_get_tensor_2d(ggml_backend_buffer_t buffer,
                                                      const ggml_tensor *   tensor,
                                                      void *                data,
                                                      size_t                offset,
                                                      size_t                size,
                                                      size_t                n_copies,
                                                      size_t                stride_tensor,
                                                      size_t                stride_data) {
    auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess = sbuf->sess;
    const uint32_t flags = ggml_hexagon_tensor_get_flags(tensor);

    HEX_VERBOSE("ggml-hex: %s get-tensor-2d %s : data %p offset %zu size %zu n_copies %zu stride_tensor %zu stride_data %zu usage %d\n",
                sess->c_name(), tensor->name, data, offset, size, n_copies, stride_tensor, stride_data, (int) buffer->usage);

    if ((flags & HTP_TENSOR_TILED) == 0) {
        if (htp_tensor_is_stored_f16(tensor)) {
            for (size_t i = 0; i < n_copies; i++) {
                htp_unpack_tensor_lowered_f16((uint8_t *) data + i * stride_data, tensor, offset + i * stride_tensor, size);
            }
            return;
        }
        for (size_t i = 0; i < n_copies; i++) {
            memcpy((uint8_t *)data + i * stride_data, (const uint8_t *)tensor->data + offset + i * stride_tensor, size);
        }
        return;
    }

    size_t temp_size      = n_copies > 0 ? (n_copies - 1) * stride_tensor + size : 0;
    size_t slice_size     = tensor->ne[1] * ggml_row_size(tensor->type, tensor->ne[0]);
    size_t slice_offset   = offset % slice_size;
    size_t row_size_bytes = ggml_row_size(tensor->type, tensor->ne[0]);

    GGML_ASSERT((slice_offset % row_size_bytes) == 0 && "offset must be aligned to row boundary");
    GGML_ASSERT((temp_size % row_size_bytes)    == 0 && "temp_size must be a multiple of row size");
    GGML_ASSERT((offset + temp_size) <= ggml_nbytes(tensor));

    std::vector<uint8_t> temp_buf(temp_size);
    htp_unpack_tensor_tiled(temp_buf.data(), tensor, offset, temp_size);

    for (size_t i = 0; i < n_copies; i++) {
        memcpy((uint8_t *) data + i * stride_data, temp_buf.data() + i * stride_tensor, size);
    }
}

static void ggml_backend_hexagon_buffer_set_tensor_n(ggml_backend_buffer_t buffer,
                                                     struct ggml_tensor * const * tensors,
                                                     const void * const * data,
                                                     const size_t * offsets,
                                                     const size_t * sizes,
                                                     size_t n_tensors) {
    const bool is_weights = ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess = sbuf->sess;

    sess->flush_sync();

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        if (is_weights) {
            ggml_hexagon_tensor_set_flags(tensors[i], HTP_TENSOR_WEIGHT);
        }
        if (htp_tensor_is_stored_f16(tensors[i])) {
            htp_pack_tensor_lowered_f16(tensors[i], data[i], offsets[i], sizes[i]);
            continue;
        }
        memcpy((char *) tensors[i]->data + offsets[i], data[i], sizes[i]);
    }
}

static void ggml_backend_hexagon_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess = sbuf->sess;
    HEX_VERBOSE("ggml-hex: %s clear-buff base %p size %zu\n", sess->c_name(), (void *) sbuf->base(), sbuf->size());
    memset(sbuf->base(), value, sbuf->size());
}

static ggml_backend_buffer_i ggml_backend_hexagon_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_hexagon_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_hexagon_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_hexagon_buffer_init_tensor,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ ggml_backend_hexagon_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_hexagon_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_hexagon_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_hexagon_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_hexagon_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_hexagon_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ ggml_backend_hexagon_buffer_set_tensor_n,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

// ** backend buffer type

static void ggml_backend_hexagon_host_buffer_set_tensor(ggml_backend_buffer_t buffer,
                                                        ggml_tensor *         tensor,
                                                        const void *          data,
                                                        size_t                offset,
                                                        size_t                size) {
    auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess = sbuf->sess;

    sess->flush_sync();

    if (htp_tensor_is_stored_f16(tensor)) {
        htp_pack_tensor_lowered_f16(tensor, data, offset, size);
        return;
    }

    memcpy((char *) tensor->data + offset, data, size);
}

static void ggml_backend_hexagon_host_buffer_get_tensor(ggml_backend_buffer_t buffer,
                                                        const ggml_tensor *   tensor,
                                                        void *                data,
                                                        size_t                offset,
                                                        size_t                size) {
    if (htp_tensor_is_stored_f16(tensor)) {
        htp_unpack_tensor_lowered_f16(data, tensor, offset, size);
        return;
    }
    memcpy(data, (const char *) tensor->data + offset, size);
    GGML_UNUSED(buffer);
}

static void ggml_backend_hexagon_host_buffer_set_tensor_n(ggml_backend_buffer_t buffer,
                                                          struct ggml_tensor * const * tensors,
                                                          const void * const * data,
                                                          const size_t * offsets,
                                                          const size_t * sizes,
                                                          size_t n_tensors) {
    auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess = sbuf->sess;

    sess->flush_sync();

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        if (htp_tensor_is_stored_f16(tensors[i])) {
            htp_pack_tensor_lowered_f16(tensors[i], data[i], offsets[i], sizes[i]);
            continue;
        }
        memcpy((char *) tensors[i]->data + offsets[i], data[i], sizes[i]);
    }
}

static ggml_backend_buffer_i ggml_backend_hexagon_host_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_hexagon_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_hexagon_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_hexagon_buffer_init_tensor,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ ggml_backend_hexagon_host_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_hexagon_host_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_hexagon_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_hexagon_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ ggml_backend_hexagon_host_buffer_set_tensor_n,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

// ** backend buffer type

static const char * ggml_backend_hexagon_buffer_type_name(ggml_backend_buffer_type_t buffer_type) {
    return static_cast<ggml_backend_hexagon_buffer_type_context *>(buffer_type->context)->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_hexagon_buffer_type_alloc_buffer(
            ggml_backend_buffer_type_t buffer_type, size_t size) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_buffer_type_context *>(buffer_type->context)->dev_ctx;
    auto sess    = dev_ctx->session();
    if (size > sess->max_vmem) {
        GGML_LOG_ERROR("ggml-hex: %s buffer size %zu exceeds max_vmem %zu\n",
                       dev_ctx->c_name(), size, sess->max_vmem);
        return nullptr;
    }
    try {
        ggml_hexagon_shared_buffer * sbuf = new ggml_hexagon_shared_buffer(sess, size, false);
        return ggml_backend_buffer_init(buffer_type, ggml_backend_hexagon_buffer_interface, sbuf, size);
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s failed to allocate device buffer context: %s\n", dev_ctx->c_name(), exc.what());
        return nullptr;
    }
}

static ggml_backend_buffer_t ggml_backend_hexagon_host_buffer_type_alloc_buffer(
            ggml_backend_buffer_type_t buffer_type, size_t size) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_buffer_type_context *>(buffer_type->context)->dev_ctx;
    auto sess    = dev_ctx->session();
    if (size > sess->max_vmem) {
        GGML_LOG_ERROR("ggml-hex: %s host buffer size %zu exceeds max_vmem %zu\n",
                       dev_ctx->c_name(), size, sess->max_vmem);
        return nullptr;
    }
    try {
        ggml_hexagon_shared_buffer * sbuf = new ggml_hexagon_shared_buffer(sess, size, false);
        return ggml_backend_buffer_init(buffer_type, ggml_backend_hexagon_host_buffer_interface, sbuf, size);
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s failed to allocate host buffer context: %s\n", dev_ctx->c_name(), exc.what());
        return nullptr;
    }
}

static size_t ggml_backend_hexagon_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;  // HVX alignment
    GGML_UNUSED(buft);
}

static size_t ggml_backend_hexagon_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * t) {
    if (!t) {
        return 0;
    }
    if (opt_rt_repack != 0 && buft && !ggml_backend_buft_is_host(buft) && ggml_op_is_empty(t->op) && htp_is_tiled_weight_tensor(t)) {
        if (t->ne[0] <= 0 || t->ne[1] <= 0 || t->ne[2] <= 0 || t->ne[3] <= 0) {
            return ggml_nbytes(t);
        }
        const int64_t ne0 = hex_round_up(t->ne[0], 32);
        const int64_t ne1 = hex_round_up(t->ne[1], 32);
        const size_t  rs  = htp_tiled_row_size(t->type, ne0);
        const size_t  dims[3] = { (size_t) ne1, (size_t) t->ne[2], (size_t) t->ne[3] };
        size_t tiled_size = rs;
        for (int d = 0; d < 3; ++d) {
            if (tiled_size != 0 && dims[d] > std::numeric_limits<size_t>::max() / tiled_size) {
                return std::numeric_limits<size_t>::max();
            }
            tiled_size *= dims[d];
        }
        return std::max(tiled_size, ggml_nbytes(t));
    }
    return ggml_nbytes(t);
}

static size_t parse_size(const char * str, size_t default_unit = 1024 * 1024) {
    if (!str || str[0] == '\0') {
        return 0;
    }
    char * end = NULL;
    double val = strtod(str, &end);
    if (!std::isfinite(val) || val < 0.0) {
        return 0;
    }
    double mult = (double) default_unit;
    if (end && *end) {
        while (*end == ' ') end++;
        if (*end == 'k' || *end == 'K') {
            mult = 1024.0;
        } else if (*end == 'm' || *end == 'M') {
            mult = 1024.0 * 1024.0;
        } else if (*end == 'g' || *end == 'G') {
            mult = 1024.0 * 1024.0 * 1024.0;
        }
    }
    const double scaled = val * mult;
    if (!std::isfinite(scaled) || scaled <= 0.0) {
        return 0;
    }
    if (scaled >= (double) std::numeric_limits<size_t>::max()) {
        return std::numeric_limits<size_t>::max();
    }
    return (size_t) scaled;
}

static size_t ggml_backend_hexagon_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    return opt_mbuf_dyn;
    GGML_UNUSED(buft);
}

static bool ggml_backend_hexagon_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return false;
    GGML_UNUSED(buft);
}

static bool ggml_backend_hexagon_host_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return true;
    GGML_UNUSED(buft);
}

struct ggml_backend_hexagon_alloc_unit {
    size_t size;
    int    first;
    int    last;
};

struct ggml_backend_hexagon_alloc_buffer_n_plan_item {
    size_t size;
    std::vector<ggml_backend_hexagon_alloc_unit> units;
};

using ggml_backend_hexagon_alloc_buffer_n_plan_t = std::vector<ggml_backend_hexagon_alloc_buffer_n_plan_item>;

static bool ggml_hexagon_tensor_layer(const struct ggml_tensor * t, int & kind, int & layer) {
    if (strncmp(t->name, "blk.", 4) == 0 && isdigit((unsigned char) t->name[4])) {
        char * end = NULL;
        long l = strtol(t->name + 4, &end, 10);
        if (end && *end == '.') {
            kind  = 0;
            layer = (int) l;
            return true;
        }
    }
    if (strncmp(t->name, "cache_", 6) == 0) {
        const char * p = strstr(t->name, "_l");
        if (p && isdigit((unsigned char) p[2])) {
            char * end = NULL;
            long l = strtol(p + 2, &end, 10);
            if (end && *end == '\0') {
                kind  = 1;
                layer = (int) l;
                return true;
            }
        }
    }
    return false;
}

static ggml_backend_hexagon_alloc_buffer_n_plan_t ggml_backend_hexagon_alloc_buffer_n_plan(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    ggml_backend_hexagon_alloc_buffer_n_plan_t plan;

    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    const size_t max_size  = opt_mbuf_static > 0 ? opt_mbuf_static : SIZE_MAX;

    std::vector<ggml_backend_hexagon_alloc_unit> units;

    int i = 0;
    while (i < n_tensors) {
        struct ggml_tensor * t = tensors[i];
        if (t->data != NULL || t->view_src != NULL) {
            i++;
            continue;
        }

        size_t unit_size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
        int unit_first = i;
        int unit_last  = i + 1;

        int kind = -1, layer = -1;
        const bool has_layer = ggml_hexagon_tensor_layer(t, kind, layer);

        while (has_layer && unit_last < n_tensors) {
            struct ggml_tensor * next = tensors[unit_last];
            if (next->data != NULL || next->view_src != NULL) {
                unit_last++;
                continue;
            }

            int next_kind = -1, next_layer = -1;
            if (!ggml_hexagon_tensor_layer(next, next_kind, next_layer) ||
                next_kind != kind || next_layer != layer) {
                break;
            }

            size_t next_size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, next), alignment);
            if (unit_size + next_size > max_size) {
                break;
            }

            unit_size += next_size;
            unit_last++;
        }

        units.push_back({ unit_size, unit_first, unit_last });
        i = unit_last;
    }

    for (const auto & unit : units) {
        if (unit.size == 0) {
            continue;
        }
        bool placed = false;
        for (auto & item : plan) {
            if (item.size + unit.size <= max_size) {
                item.size += unit.size;
                item.units.push_back(unit);
                placed = true;
                break;
            }
        }
        if (!placed) {
            plan.push_back({ unit.size, { unit } });
        }
    }

    std::stable_sort(plan.begin(), plan.end(), [](const auto & a, const auto & b) {
        return a.size > b.size;
    });

    if (!plan.empty()) {
        for (const auto & unit : units) {
            if (unit.size == 0) {
                plan[0].units.push_back(unit);
            }
        }
    }

    return plan;
}

static ggml_backend_buffer_t ggml_backend_hexagon_buffer_type_alloc_buffer_n(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_hexagon_alloc_buffer_n_plan_t plan = ggml_backend_hexagon_alloc_buffer_n_plan(buft, tensors, n_tensors);

    std::vector<ggml_backend_buffer_t> buffers;
    buffers.reserve(plan.size());

    for (const auto & item : plan) {
        ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, item.size);
        if (buffer == NULL) {
            GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(buft), item.size);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            return NULL;
        }

        struct ggml_tallocr tallocr = ggml_tallocr_new(buffer);

        struct ggml_tensor * t_failed = NULL;
        for (const auto & unit : item.units) {
            for (int j = unit.first; j < unit.last; j++) {
                struct ggml_tensor * t = tensors[j];
                if (t->data == NULL && t->view_src == NULL) {
                    if (ggml_tallocr_alloc(&tallocr, t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            }
            if (t_failed != NULL) {
                break;
            }
        }
        if (t_failed != NULL) {
            GGML_LOG_ERROR("%s: failed to initialize tensor %s\n", __func__, t_failed->name);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            ggml_backend_buffer_free(buffer);
            return NULL;
        }

        buffers.push_back(buffer);
    }

    if (buffers.empty()) {
        return NULL;
    }

    for (int j = 0; j < n_tensors; j++) {
        struct ggml_tensor * t = tensors[j];
        if (t->view_src != NULL && t->buffer == NULL) {
            if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                GGML_LOG_ERROR("%s: failed to initialize tensor %s\n", __func__, t->name);
                for (ggml_backend_buffer_t b : buffers) {
                    ggml_backend_buffer_free(b);
                }
                return NULL;
            }
        }
    }

    if (buffers.size() == 1) {
        return buffers[0];
    }

    return ggml_backend_multi_buffer_alloc_buffer(buffers.data(), buffers.size());
}

static size_t ggml_backend_hexagon_buffer_type_get_alloc_size_n(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_hexagon_alloc_buffer_n_plan_t plan = ggml_backend_hexagon_alloc_buffer_n_plan(buft, tensors, n_tensors);

    size_t total = 0;
    for (const auto & item : plan) {
        total += item.size;
    }
    return total;
}

static ggml_backend_buffer_type_i ggml_backend_hexagon_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_hexagon_buffer_type_name,
    /* .alloc_buffer        = */ ggml_backend_hexagon_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ ggml_backend_hexagon_buffer_type_alloc_buffer_n,
    /* .get_alignment       = */ ggml_backend_hexagon_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_hexagon_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_hexagon_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ ggml_backend_hexagon_buffer_type_get_alloc_size_n,
    /* .is_host             = */ ggml_backend_hexagon_buffer_type_is_host,
};

static ggml_backend_buffer_type_i ggml_backend_hexagon_host_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_hexagon_buffer_type_name,
    /* .alloc_buffer        = */ ggml_backend_hexagon_host_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ ggml_backend_hexagon_buffer_type_alloc_buffer_n,
    /* .get_alignment       = */ ggml_backend_hexagon_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_hexagon_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_hexagon_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ ggml_backend_hexagon_buffer_type_get_alloc_size_n,
    /* .is_host             = */ ggml_backend_hexagon_host_buffer_type_is_host,
};

ggml_backend_hexagon_device_context::ggml_backend_hexagon_device_context(int dev_id, const ggml_hexagon_device_config & config, ggml_backend_dev_t dev)
    : dev_id(dev_id), config(config), dev(dev) {
    buffer_type.device  = dev;
    buffer_type.iface   = ggml_backend_hexagon_buffer_type_interface;
    buffer_type.context = new ggml_backend_hexagon_buffer_type_context(config.name, this);

    host_buffer_type.device  = dev;
    host_buffer_type.iface   = ggml_backend_hexagon_host_buffer_type_interface;
    host_buffer_type.context = new ggml_backend_hexagon_buffer_type_context(config.name + "-HOST", this);

    fence_buffer_type.device  = dev;
    fence_buffer_type.iface   = ggml_backend_hexagon_buffer_type_interface;
    fence_buffer_type.context = new ggml_backend_hexagon_buffer_type_context(config.name + "-FENCE", this);
}

ggml_backend_hexagon_device_context::~ggml_backend_hexagon_device_context() {
    delete static_cast<ggml_backend_hexagon_buffer_type_context *>(buffer_type.context);
    delete static_cast<ggml_backend_hexagon_buffer_type_context *>(host_buffer_type.context);
    delete static_cast<ggml_backend_hexagon_buffer_type_context *>(fence_buffer_type.context);
}

static bool ggml_backend_buffer_is_hexagon(const struct ggml_backend_buffer * b) {
    return b->buft->iface.get_alignment == ggml_backend_hexagon_buffer_type_get_alignment;
}

struct ggml_hexagon_tensor_map {
    struct slot {
        uint64_t key;
        uint32_t gen;
        int32_t  val;
    };

    std::vector<slot> slots;
    uint32_t          mask = 0;
    uint32_t          gen  = 1;

    void init(size_t max_entries) {
        size_t cap = 64;
        while (cap < max_entries * 2) {
            cap <<= 1;
        }
        slots.assign(cap, { 0, 0, 0 });
        mask = (uint32_t) (cap - 1);
        gen  = 1;
    }

    void clear() {
        if (++gen == 0) {
            for (auto & s : slots) { s.gen = 0; }
            gen = 1;
        }
    }

    bool contains(uint64_t key) const {
        uint32_t i = (uint32_t) key & mask;
        while (slots[i].gen == gen) {
            if (slots[i].key == key) { return true; }
            i = (i + 1) & mask;
        }
        return false;
    }

    int find_or_insert(uint64_t key, int new_val, bool & inserted) {
        uint32_t i = (uint32_t) key & mask;
        while (slots[i].gen == gen) {
            if (slots[i].key == key) {
                inserted = false;
                return slots[i].val;
            }
            i = (i + 1) & mask;
        }
        slots[i] = { key, gen, new_val };
        inserted = true;
        return new_val;
    }
};

struct ggml_hexagon_opbatch {
    ggml_hexagon_session*      sess;

    std::vector<htp_opnode>    ops;       // htp_opnode of ops
    std::vector<htp_buf_desc>  h_bufs;    // htp buffer descriptors
    std::vector<htp_tensor>    h_tens;    // htp tensor descriptors
    std::vector<htp_op_desc>   h_ops;     // htp op descriptors

    ggml_hexagon_tensor_map    t_map;     // tensor hash to index

    unsigned int               n_bufs;    // num buffers in the batch
    unsigned int               n_tens;    // num tensors ...
    unsigned int               n_ops;     // num ops ...
    size_t                     b_vmem;    // sum of non-extended buffer sizes

    static constexpr uint32_t BUF_CACHE_SIZE = 64;
    struct buf_cache_slot {
        const ggml_backend_buffer * ptr;
        uint32_t                    gen;
        int                         bi;
    };

    const ggml_backend_buffer * buf_ptrs[HTP_OP_MAX_BUFS];
    int                         buf_idxs[HTP_OP_MAX_BUFS];
    unsigned int                n_buf_ptrs;
    buf_cache_slot              buf_cache[BUF_CACHE_SIZE] = {};
    uint32_t                    buf_cache_gen = 1;

    unsigned int n_bufs_max;
    unsigned int n_tens_max;
    unsigned int n_ops_max;
    size_t       b_vmem_max;

    bool         last_op_fusable;
    bool         has_hmx_op;

    void reset() {
        n_bufs = 0;
        n_tens = 0;
        n_ops  = 0;
        b_vmem = 0;
        n_buf_ptrs = 0;
        if (++buf_cache_gen == 0) {
            memset(buf_cache, 0, sizeof(buf_cache));
            buf_cache_gen = 1;
        }
        last_op_fusable = false;
        has_hmx_op      = false;

        t_map.clear();
    }

    ggml_hexagon_opbatch(ggml_hexagon_session *sess, size_t batch_size, size_t max_vmem) {
        this->sess = sess;

        n_bufs_max = HTP_OP_MAX_BUFS;
        n_ops_max  = batch_size;
        n_tens_max = std::min<size_t>(n_ops_max * 4 + HTP_OP_MAX_INPUTS + HTP_OP_MAX_OUTPUTS, HTP_OP_MAX_TENSORS);

        b_vmem_max = max_vmem;

        ops.resize(n_ops_max);

        h_bufs.resize(n_bufs_max);
        h_tens.resize(n_tens_max);
        h_ops.resize(n_ops_max);

        t_map.init(n_tens_max);

        GGML_LOG_INFO("ggml-hex: %s op batching: n-bufs %u n-tensors %u n-ops %u vmem %zu\n",
                sess->c_name(), n_bufs_max, n_tens_max, n_ops_max, b_vmem_max);

        reset();
    }

    bool empty() const { return n_ops == 0; }
    bool full()  const { return n_ops >= n_ops_max; }

    static uint32_t buf_cache_slot_idx(const ggml_backend_buffer * buf) {
        uintptr_t p = (uintptr_t) buf;
        return (uint32_t) ((p >> 6) ^ (p >> 14)) & (BUF_CACHE_SIZE - 1);
    }

    int find_buffer_ptr(const ggml_backend_buffer * buf) const {
        const auto & s = buf_cache[buf_cache_slot_idx(buf)];
        if (s.gen == buf_cache_gen && s.ptr == buf) {
            return s.bi;
        }
        for (unsigned int i = 0; i < n_buf_ptrs; i++) {
            if (buf_ptrs[i] == buf) {
                return buf_idxs[i];
            }
        }
        return -1;
    }

    int find_buffer(int fd) const {
        for (unsigned int i = 0; i < n_bufs; i++) {
            if ((int) h_bufs[i].fd == fd) {
                return (int) i;
            }
        }
        return -1;
    }

    int add_buffer(const ggml_backend_buffer * buf) {
        int bi = find_buffer_ptr(buf);
        if (bi >= 0) { return bi; }

        auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buf->context);
        bi = add_buffer(sbuf);
        if (n_buf_ptrs < HTP_OP_MAX_BUFS) {
            buf_ptrs[n_buf_ptrs] = buf;
            buf_idxs[n_buf_ptrs] = bi;
            n_buf_ptrs++;
        }
        buf_cache[buf_cache_slot_idx(buf)] = { buf, buf_cache_gen, bi };
        return bi;
    }

    // add buffer and return its index
    int add_buffer(ggml_hexagon_shared_buffer * sbuf) {
        // Lookup by fd
        int bi = find_buffer(sbuf->fd());
        if (bi >= 0) { return bi; }

        // Add new buffer to the batch
        GGML_ASSERT(n_bufs < HTP_OP_MAX_BUFS);
        bi = n_bufs++;

        htp_buf_desc &b = h_bufs[bi];
        b.base  = (uint64_t) sbuf->base();
        b.fd    = sbuf->fd();
        b.size  = sbuf->size();
        b.flags = sbuf->extended ? HTP_BUF_EXTENDED : 0;

        if (!sbuf->extended) {
            b_vmem += b.size;
        }

        HEX_VERBOSE("ggml-hex: %s add-buffer #%u : fd %d base %p size %zu : vmem %zu\n", sess->c_name(), bi, b.fd, (void*) sbuf->base(), (size_t) b.size, b_vmem);

        return bi;
    }

    static void init_tensor_shape(htp_tensor & h, const ggml_tensor * t) {
        const uint32_t flags = ggml_hexagon_tensor_get_flags(t);

        h.type  = t->type;
        h.ne[0] = t->ne[0];
        h.ne[1] = t->ne[1];
        h.ne[2] = t->ne[2];
        h.ne[3] = t->ne[3];

        if (flags & HTP_TENSOR_TILED) {
            h.type = htp_tiled_type(t->type);
            if (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_BF16) {
                h.nb[0] = sizeof(ggml_fp16_t);
            } else {
                h.nb[0] = t->nb[0];
            }
            const int64_t ne0_padded = hex_round_up(t->ne[0], 32);
            const int64_t ne1_padded = hex_round_up(t->ne[1], 32);
            h.nb[1] = htp_tiled_row_size(t->type, ne0_padded);
            h.nb[2] = h.nb[1] * ne1_padded;
            h.nb[3] = h.nb[2] * h.ne[2];
            h.size  = h.nb[3] * h.ne[3];
        } else {
            h.nb[0] = t->nb[0];
            h.nb[1] = t->nb[1];
            h.nb[2] = t->nb[2];
            h.nb[3] = t->nb[3];
            h.size  = ggml_nbytes(t);
        }

        h.flags = flags & (HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED | HTP_TENSOR_FENCE);
    }

    static uint64_t hash_tensor(const ggml_tensor * t) {
        const uint32_t flags = ggml_hexagon_tensor_get_flags(t) & (HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED | HTP_TENSOR_FENCE);
        const uint32_t type  = ((flags & HTP_TENSOR_TILED) && (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_BF16))
                             ? (uint32_t) GGML_TYPE_F16 : (uint32_t) t->type;

        uint64_t h1 = (uintptr_t) t->data ^ ((uint64_t) type << 48) ^ ((uint64_t) flags << 32);
        uint64_t h2 = (uint64_t) t->ne[0]
                    ^ ((uint64_t) t->ne[1] * 0x9e3779b97f4a7c15ull)
                    ^ ((uint64_t) t->ne[2] * 0xbf58476d1ce4e5b9ull)
                    ^ ((uint64_t) t->ne[3] * 0x94d049bb133111ebull);
        uint64_t h3 = (flags & HTP_TENSOR_TILED) ? 0ull
                    : ((uint64_t) t->nb[0]
                    ^ ((uint64_t) t->nb[1] * 0x9e3779b97f4a7c15ull)
                    ^ ((uint64_t) t->nb[2] * 0xbf58476d1ce4e5b9ull)
                    ^ ((uint64_t) t->nb[3] * 0x94d049bb133111ebull));
        uint64_t hash = (h1 * 0xff51afd7ed558ccdull) ^ (h2 * 0xc4ceb9fe1a85ec53ull) ^ h3;

        // avalanche high bits down to low bits for power-of-two table indexing
        hash ^= hash >> 33;
        hash *= 0xff51afd7ed558ccdull;
        hash ^= hash >> 33;

        return hash;
    }

    // add tensor and return its index
    int add_tensor(const ggml_tensor * t) {
        const uint64_t hash = hash_tensor(t);
        bool inserted = false;
        int ti = t_map.find_or_insert(hash, (int) n_tens, inserted);
        if (!inserted) {
            return ti;
        }

        n_tens++;
        GGML_ASSERT(n_tens <= n_tens_max);

        auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(t->buffer->context);
        uint64_t t_offset = (uint8_t *) t->data - sbuf->base();

        htp_tensor & h = h_tens[ti];
        init_tensor_shape(h, t);
        h.bi   = add_buffer(t->buffer);
        h.ti   = ti;
        h.data = t_offset;

        HEX_VERBOSE("ggml-hex: %s add-tensor #%u %s : bi %d data %p offset %zu size %zu flags 0x%x : %zu:%zu:%zu:%zu\n", sess->c_name(),
                ti, t->name, h.bi, (void*) t->data, (size_t) t_offset, (size_t) h.size, h.flags,
                (size_t) h.ne[0], (size_t) h.ne[1], (size_t) h.ne[2], (size_t) h.ne[3]);

        return ti;
    }

    bool fit_tensors(const htp_opnode & node) const {
        // check how much extras we will need
        size_t extra_bufs = 0;
        size_t extra_vmem = 0;
        size_t extra_tens = 0;

        const bool check_tens = (n_tens + node.inputs.size() + node.outputs.size()) > n_tens_max;

        int seen_bufs[HTP_OP_MAX_BUFS];
        int n_seen_bufs = 0;

        auto fit_tensor = [&](const ggml_tensor * t) {
            if (!t) return;

            if (check_tens) {
                if (t_map.contains(hash_tensor(t))) return;
                extra_tens++;
            }

            if (find_buffer_ptr(t->buffer) >= 0) return;

            auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(t->buffer->context);
            int fd = sbuf->fd();
            if (find_buffer(fd) < 0) {
                for (int i = 0; i < n_seen_bufs; i++) {
                    if (seen_bufs[i] == fd) return;
                }
                if (n_seen_bufs < HTP_OP_MAX_BUFS) {
                    seen_bufs[n_seen_bufs++] = fd;
                }
                if (!sbuf->extended) {
                    extra_vmem += sbuf->size();
                }
                extra_bufs += 1;
            }
        };

        for (const auto * src : node.get_inputs()) {
            fit_tensor(src);
        }
        for (const auto * output : node.get_outputs()) {
            fit_tensor(output);
        }

        if ((extra_bufs + n_bufs) > n_bufs_max) return false;
        if (check_tens && (extra_tens + n_tens) > n_tens_max) return false;
        if ((extra_vmem + b_vmem) > b_vmem_max) return false;

        return true;
    }

    static bool opnode_uses_hmx(const htp_opnode & node) {
        switch (node.opcode) {
            case HTP_OP_MUL_MAT:
            case HTP_OP_MUL_MAT_ADD:
            case HTP_OP_MUL_MAT_ID:
            case HTP_OP_MUL_MAT_NX:
            case HTP_OP_MUL_MAT_ID_NX: {
                const auto * kp = node.kparams<htp_mm_kernel_params>();
                return htp_mm_kernel_is_hmx_w8a8(kp->kernel_type) || htp_mm_kernel_is_hmx_f16(kp->kernel_type);
            }
            case HTP_OP_MUL_MAT_NX_GLU:
                return true;
            case HTP_OP_FLASH_ATTN_EXT: {
                const auto * kp = node.kparams<htp_fa_kernel_params>();
                return kp->kernel_type == HTP_FA_KERNEL_HMX_F16 || kp->kernel_type == HTP_FA_KERNEL_HMX_W8A8;
            }
            case HTP_OP_SSM_SCAN: {
                const auto * kp = node.kparams<htp_ssm_scan_kernel_params>();
                return kp->kernel_type == HTP_SSM_SCAN_KERNEL_HMX;
            }
            case HTP_OP_GATED_DELTA_NET: {
                const auto * kp = node.kparams<htp_gdn_kernel_params>();
                return kp->kernel_type == HTP_GDN_KERNEL_HMX_CHUNKED;
            }
            case HTP_OP_LIGHTNING_INDEXER: {
                const auto * kp = node.kparams<htp_lid_kernel_params>();
                return kp->kernel_type == HTP_LID_KERNEL_HMX;
            }
            case HTP_OP_CONV_2D:
            case HTP_OP_CONV_3D: {
                const auto * kp = node.kparams<htp_conv2d_kernel_params>();
                return kp->kernel_type == HTP_CONV2D_KERNEL_HMX_WINDOW || kp->kernel_type == HTP_CONV2D_KERNEL_HMX_TILED;
            }
            default:
                return false;
        }
    }

    void sync_op_desc(unsigned int n, const htp_opnode & node) {
        htp_op_desc & o = h_ops[n];

        if (opnode_uses_hmx(node)) {
            has_hmx_op = true;
        }

        memcpy(o.params,        node.params,        sizeof(o.params));
        memcpy(o.kernel_params, node.kernel_params, sizeof(o.kernel_params));
        o.opcode = node.opcode;

        const auto & inputs = node.get_inputs();
        for (unsigned int i = 0; i < HTP_OP_MAX_INPUTS; i++) {
            o.src[i] = (i < inputs.size() && inputs[i]) ? add_tensor(inputs[i]) : 0xffff;
        }

        const auto & outputs = node.get_outputs();
        for (unsigned int i = 0; i < HTP_OP_MAX_OUTPUTS; i++) {
            o.dst[i] = (i < outputs.size() && outputs[i]) ? add_tensor(outputs[i]) : 0xffff;
        }
    }

    // caller must ensure the op fits
    void add_op(const htp_opnode & node, bool save_op = true, bool fusable = false) {
        unsigned int n = n_ops++;
        GGML_ASSERT(n_ops <= n_ops_max);

        if (save_op) {
            ops[n] = node;
        }
        last_op_fusable = fusable;
        h_ops[n].flags = 0;

        if (opt_verbose) {
            ggml_hexagon_dump_op_exec(sess->c_name(), node, h_ops[n].flags);
        }
        sync_op_desc(n, node);
    }

    void sort_buffers() {
        if (n_bufs <= 1) return;

        int order[HTP_OP_MAX_BUFS];
        for (unsigned int i = 0; i < n_bufs; i++) { order[i] = (int) i; }

        std::stable_sort(order, order + n_bufs, [&](int a, int b) {
            return h_bufs[a].size > h_bufs[b].size;
        });

        bool already_sorted = true;
        for (unsigned int i = 0; i < n_bufs; i++) {
            if (order[i] != (int) i) {
                already_sorted = false;
                break;
            }
        }
        if (already_sorted) return;

        uint16_t remap[HTP_OP_MAX_BUFS];
        htp_buf_desc sorted_bufs[HTP_OP_MAX_BUFS];
        for (unsigned int new_bi = 0; new_bi < n_bufs; new_bi++) {
            int old_bi = order[new_bi];
            remap[old_bi] = (uint16_t) new_bi;
            sorted_bufs[new_bi] = h_bufs[old_bi];
        }

        for (unsigned int i = 0; i < n_bufs; i++) {
            h_bufs[i] = sorted_bufs[i];
        }

        for (unsigned int i = 0; i < n_tens; i++) {
            h_tens[i].bi = remap[h_tens[i].bi];
        }
    }

    void update_mdev_group(uint32_t mdev_idx) {
        if (n_ops > 0 && h_ops[0].opcode == HTP_OP_MDEV_GROUP) {
            h_ops[0].params[0] = (int32_t) mdev_idx;
        }
    }

    bool try_fuse(const htp_opnode & node) {
        if (n_ops == 0 || !last_op_fusable) {
            return false;
        }

        htp_opnode & last_node = ops[n_ops - 1];
        if (!htp_fusion_try_fuse(sess, last_node, node)) {
            return false;
        }

        htp_lower_opnode(sess, last_node);
        sync_op_desc(n_ops - 1, last_node);
        last_op_fusable = false;
        HEX_VERBOSE("ggml-hex: %s fused %s (N=%zu, #%u)\n",
                    sess->c_name(), last_node.name().c_str(), last_node.fused.size() + 1, n_ops - 1);
        return true;
    }
};

struct ggml_hexagon_registry {
    ggml_hexagon_registry(ggml_backend_reg_t reg);
    ~ggml_hexagon_registry();

    ggml_backend_device devices[GGML_HEXAGON_MAX_SESSIONS];
};

struct ggml_hexagon_opqueue {
    // Shared buffer for storing batches
    ggml_hexagon_shared_buffer *shm_buf;
    uint8_t *                   data;
    size_t                      slot_size;
    size_t                      depth;

    using opvec = std::vector<htp_opnode>;

    std::vector<opvec>          op_cache;       // per batch op cache

    static size_t size_of(size_t batch_size, size_t n_threads, size_t depth = 1) {
        size_t n_bufs    = HTP_OP_MAX_BUFS;
        size_t n_ops     = batch_size;
        size_t n_tensors = std::min<size_t>(n_ops * 4 + HTP_OP_MAX_INPUTS + HTP_OP_MAX_OUTPUTS, HTP_OP_MAX_TENSORS);

        size_t tr_size = 0;
        if (opt_profile == 3) {
            tr_size = n_threads * opt_optrace * sizeof(htp_trace_desc);
        }

        size_t slot_size = sizeof(htp_buf_desc)  * n_bufs    +
                           sizeof(htp_tensor)    * n_tensors +
                           sizeof(htp_op_desc)   * n_ops     +
                           sizeof(htp_prof_desc) * n_ops     +
                           tr_size;
        return slot_size * depth;
    }

    ggml_hexagon_opqueue(ggml_hexagon_shared_buffer *shm_buf, size_t offset, size_t batch_size, size_t depth)
        : shm_buf(shm_buf),
          data(shm_buf->base() + offset),
          slot_size(size_of(batch_size, shm_buf->sess->n_threads)),
          depth(depth) {
        op_cache.resize(depth);

        if (opt_verbose) {
            GGML_LOG_INFO("ggml-hex: %s allocated opqueue : batch-size %zu depth %zu shm-size %zu slot-size %zu\n",
                    shm_buf->c_name(), batch_size, depth, size_of(batch_size, shm_buf->sess->n_threads, depth), slot_size);
        }
    }

    // push new batch
    bool push(htp_opbatch_req& req, dspqueue_buffer& dbuf, const ggml_hexagon_opbatch* op_batch, uint64_t seq) {
        static_assert(sizeof(htp_opbatch_req) % 8 == 0, "sizeof(htp_opbatch_req) must be multiple of 8");
        static_assert(sizeof(htp_opbatch_rsp) % 8 == 0, "sizeof(htp_opbatch_rsp) must be multiple of 8");
        static_assert(sizeof(htp_buf_desc)    % 8 == 0, "sizeof(htp_buf_desc) must be multiple of 8");
        static_assert(sizeof(htp_tensor)      % 8 == 0, "sizeof(htp_tensor) must be multiple of 8");
        static_assert(sizeof(htp_op_desc)     % 8 == 0, "sizeof(htp_op_desc) must be multiple of 8");
        static_assert(sizeof(htp_prof_desc)   % 8 == 0, "sizeof(htp_prof_desc) must be multiple of 8");

        if (seq - shm_buf->sess->batch_rsp_seq > depth) { return false; }

        const uint32_t slot = (uint32_t) ((seq - 1) % depth);

        req.seq       = seq;
        req.n_bufs    = op_batch->n_bufs;
        req.n_tensors = op_batch->n_tens;
        req.n_ops     = op_batch->n_ops;

        if (opt_profile) {
            op_cache[slot].assign(op_batch->ops.begin(), op_batch->ops.begin() + req.n_ops);
        }

        const size_t b_size = sizeof(htp_buf_desc)  * req.n_bufs;
        const size_t t_size = sizeof(htp_tensor)    * req.n_tensors;
        const size_t o_size = sizeof(htp_op_desc)   * req.n_ops;
        const size_t p_size = sizeof(htp_prof_desc) * req.n_ops;

        size_t tr_size = 0;
        if (opt_profile == 3) {
            req.n_traces = opt_optrace;
            tr_size = shm_buf->sess->n_threads * req.n_traces * sizeof(htp_trace_desc);
        } else {
            req.n_traces = 0;
        }

        dbuf.ptr      = data + ((size_t) slot * slot_size);
        dbuf.fd       = shm_buf->fd();
        dbuf.flags    = DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER | DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT;
        dbuf.offset   = (uint8_t*) dbuf.ptr - (uint8_t*) shm_buf->base();
        dbuf.size     = b_size + t_size + o_size + p_size + tr_size;

        GGML_ASSERT(dbuf.size <= slot_size);

        uint8_t * m_ptr = (uint8_t*) dbuf.ptr;
        uint8_t * b_ptr = m_ptr; m_ptr += b_size;
        uint8_t * t_ptr = m_ptr; m_ptr += t_size;
        uint8_t * o_ptr = m_ptr;

        memcpy(b_ptr, (void *) op_batch->h_bufs.data(), b_size);
        memcpy(t_ptr, (void *) op_batch->h_tens.data(), t_size);
        memcpy(o_ptr, (void *) op_batch->h_ops.data(),  o_size);

        HEX_VERBOSE("ggml-hex: %s opqueue-push batch #%llu : n-bufs %u n-tensors %u n-ops %u vmem %zu : b-size %zu t-size %zu o-size %zu m-size %zu\n",
                shm_buf->sess->c_name(), (unsigned long long) req.seq, req.n_bufs, req.n_tensors, req.n_ops, op_batch->b_vmem,
                b_size, t_size, o_size, (size_t) dbuf.size);

        if (opt_verbose > 1) {
            htp_buf_desc *b = (htp_buf_desc*) b_ptr;
            for (unsigned int i=0; i < req.n_bufs; i++) {
                GGML_LOG_DEBUG("ggml-hex: %s htp-buf #%u : fd %d base %p size %zu\n", shm_buf->sess->c_name(), i,
                            b[i].fd, (void *) b[i].base, (size_t) b[i].size);
            }
            htp_tensor *t = (htp_tensor*) t_ptr;
            for (unsigned int i=0; i < req.n_tensors; i++) {
                GGML_LOG_DEBUG("ggml-hex: %s htp-tensor #%u : bi %u offset %llu size %u : %zu:%zu:%zu:%zu\n",
                            shm_buf->sess->c_name(), i, t[i].bi, (unsigned long long) t[i].data, t[i].size,
                            (size_t) t[i].ne[0], (size_t) t[i].ne[1], (size_t) t[i].ne[2], (size_t) t[i].ne[3]);
            }
        }

        return true;
    }

    void pop(htp_opbatch_rsp rsp, dspqueue_buffer dbuf) {
        GGML_ASSERT(rsp.seq > 0 && depth > 0);
        const uint32_t slot = (uint32_t) ((rsp.seq - 1) % depth);

        const size_t b_size = sizeof(htp_buf_desc)  * rsp.n_bufs;
        const size_t t_size = sizeof(htp_tensor)    * rsp.n_tensors;
        const size_t o_size = sizeof(htp_op_desc)   * rsp.n_ops;
        const size_t p_size = sizeof(htp_prof_desc) * rsp.n_ops;

        size_t tr_size = 0;
        uint32_t n_traces = 0;
        if (opt_profile == 3) {
            n_traces = opt_optrace;
            tr_size = shm_buf->sess->n_threads * n_traces * sizeof(htp_trace_desc);
        }

        const size_t m_size = b_size + t_size + o_size + p_size + tr_size;
        GGML_ASSERT(m_size <= slot_size && m_size <= dbuf.size);

        HEX_VERBOSE("ggml-hex: %s opqueue-pop batch #%llu : n-bufs %u n-tensors %u n-ops %u : m-size %zu b-size %zu t-size %zu o-size %zu\n",
                shm_buf->sess->c_name(), (unsigned long long) rsp.seq, rsp.n_bufs, rsp.n_tensors, rsp.n_ops,
                (size_t) dbuf.size, b_size, t_size, o_size);

        uint8_t * m_ptr = (uint8_t*) dbuf.ptr;
        uint8_t * p_ptr = m_ptr + (b_size + t_size + o_size);

#ifndef _WIN32
        if (opt_clk_fd >= 0 && rsp.usecs > 0) {
            uint64_t batch_cycles = rsp.cycles_stop - rsp.cycles_start;
            double batch_mhz = (double) batch_cycles / (double) rsp.usecs;
            struct timespec ts {};
            clock_gettime(CLOCK_MONOTONIC, &ts);
            double t_ms = (double) ts.tv_sec * 1000.0 + (double) ts.tv_nsec / 1e6;
            char line[128];
            int n = snprintf(line, sizeof(line), "%.2f %llu %u %u %llu %.1f %d",
                             t_ms, (unsigned long long) rsp.seq, rsp.n_ops, rsp.usecs,
                             (unsigned long long) batch_cycles, batch_mhz, shm_buf->sess->mem_bound ? 1 : 0);
            if (n > 0) {
                if (n >= (int) sizeof(line) - 1) n = (int) sizeof(line) - 2;
                memset(line + n, ' ', sizeof(line) - 1 - (size_t) n);
                line[sizeof(line) - 1] = '\n';
                (void) pwrite(opt_clk_fd, line, sizeof(line), 0);
            }
        }
#endif

        if (rsp.n_ops > 0 && opt_profile) {
            auto & ops = op_cache[slot];
            GGML_ASSERT(rsp.n_ops <= ops.size());

            const htp_prof_desc * pd = (const htp_prof_desc *) p_ptr;
            const htp_trace_desc * trace_events = nullptr;
            if (opt_profile == 3) {
                trace_events = (const htp_trace_desc *) (p_ptr + p_size);
            }

            ggml_hexagon_dump_batch_prof(shm_buf->sess->c_name(), rsp);

            for (uint32_t i = 0; i < rsp.n_ops; i++) {
                ggml_hexagon_dump_op_prof(shm_buf->sess->c_name(), ops[i], pd[i]);
            }

            ggml_hexagon_dump_trace_events(shm_buf->sess->c_name(), rsp, trace_events, shm_buf->sess->n_threads, n_traces);
        }
    }
};

void ggml_hexagon_session::flush_peers() {
    auto vpeers = std::move(virt_peers);
    virt_peers.clear();
    for (auto * peer : vpeers) {
        peer->flush_sync();
    }

    auto ppeers = std::move(phys_peers);
    phys_peers.clear();
    for (auto * peer : ppeers) {
        peer->flush_async();
    }

    for (auto & sub : this->mdev.sessions) {
        sub->flush_peers();
    }
}

void ggml_hexagon_session::flush_async() {
    flush_peers();
    flush_batch();
}

#if defined(__linux__) && defined(SYS_sched_setattr)
struct ggml_hex_sched_attr {
    uint32_t size;
    uint32_t sched_policy;
    uint64_t sched_flags;
    int32_t  sched_nice;
    uint32_t sched_priority;
    uint64_t sched_runtime;
    uint64_t sched_deadline;
    uint64_t sched_period;
    uint32_t sched_util_min;
    uint32_t sched_util_max;
};

static void ggml_hex_apply_host_uclamp(uint32_t util_min) {
    struct ggml_hex_sched_attr attr {};
    attr.size = sizeof(attr);
    if (syscall(SYS_sched_getattr, 0, &attr, sizeof(attr), 0) == 0) {
        attr.sched_flags |= 0x20ULL; // SCHED_FLAG_UTIL_CLAMP_MIN
        attr.sched_util_min = util_min;
        (void) syscall(SYS_sched_setattr, 0, &attr, 0);
    }
}
#endif

static void ggml_hex_sync_host_uclamp(ggml_hexagon_session * sess, bool waiting_dsp = false) {
#if defined(__linux__) && defined(SYS_sched_setattr)
    int32_t target = 0;
    if (opt_host_uclamp < 0) {
        // Phase-aware: boost host thread only on uncapped HMX prefill submission; release on decode, capped/low-power/HVX-only graphs, and DSP waits
        target = (sess->mem_bound || sess->cap_compute || !sess->graph_has_hmx || waiting_dsp ||
                  htp_power_mode_uses_block_wait(opt_power_mode)) ? 0 : 512;
    } else if (opt_host_uclamp == 1) {
        target = 320;
    } else if (opt_host_uclamp > 1) {
        target = std::min(opt_host_uclamp, 1024);
    }
    if (target == 0 && sess->host_uclamp_val <= 0) {
        sess->host_uclamp_val = 0;
        return;
    }
    if (sess->host_uclamp_val != target) {
        sess->host_uclamp_val = target;
        ggml_hex_apply_host_uclamp((uint32_t) target);
    }
#else
    GGML_UNUSED(sess);
    GGML_UNUSED(waiting_dsp);
#endif
}

void ggml_hexagon_session::flush_pending(bool all) {
    if (!this->queue || !this->op_queue) {
        return;
    }

    // Release host uclamp boost during decode/capped waits or prefill DSP waits >= 2 ms to save CPU rail power
    const bool first_mem_bound   = !this->pending_batches.empty() ? this->pending_batches.front().mem_bound   : this->mem_bound;
    const bool first_cap_compute = !this->pending_batches.empty() ? this->pending_batches.front().cap_compute : this->cap_compute;
    const bool release_uclamp_on_wait = first_mem_bound || first_cap_compute || (this->ema_prefill_us == 0 || this->ema_prefill_us >= 2000);
    ggml_hex_sync_host_uclamp(this, release_uclamp_on_wait);
    for (auto & sub : this->mdev.sessions) {
        if (!sub) continue;
        sub->flush_pending(all);
        if (sub->last_error > HTP_STATUS_OK) {
            this->last_error = sub->last_error.load();
        }
    }

    while (this->batch_rsp_seq < this->batch_req_seq) {
        struct htp_opbatch_rsp rsp;
        uint32_t               rsp_size;
        uint32_t               flags;

        struct dspqueue_buffer dbuf;
        uint32_t               n_dbufs;

        const int64_t t_wait_start = ggml_time_us();
        const pending_batch_info pend = this->pending_batches.empty()
            ? pending_batch_info{ 0u, this->mem_bound, this->cap_compute }
            : this->pending_batches.front();
        const uint32_t pend_ops = pend.n_ops;
        int err = 0;

        if (opt_oppoll < 0) {
            // Only predictive-sleep-then-poll on uncapped burst short batches (< 15 ms) where IRQ wakeup latency matters;
            // long decode tokens, thermal-capped prefills, and low-power modes block directly to avoid CPU spin power.
            err = dspqueue_read(this->queue, &flags, 1, &n_dbufs, &dbuf, sizeof(rsp), &rsp_size, (uint8_t *) &rsp, 0);
            if (err == AEE_EEXPIRED || err == AEE_EWOULDBLOCK) {
                const uint64_t pred_us  = pend.mem_bound ? this->ema_decode_us    : this->ema_prefill_us;
                const uint32_t ema_nops = pend.mem_bound ? this->ema_decode_n_ops : this->ema_prefill_n_ops;
                const bool size_match = (pend_ops >= 32 && ema_nops > 0 &&
                                         pend_ops * 2 >= ema_nops && pend_ops <= ema_nops * 2);
                const bool allow_spin   = !pend.cap_compute && !htp_power_mode_uses_block_wait(opt_power_mode);
                const bool do_pred_poll = (allow_spin && size_match && pred_us > 1500 && pred_us < 15000);
                int64_t poll_end_us = 0;
                if (do_pred_poll) {
                    uint64_t margin_us = pred_us / 64;
                    if (margin_us < 100) margin_us = 100;
                    if (margin_us > 250) margin_us = 250;
                    const uint64_t sleep_us = pred_us - margin_us;
#ifndef _WIN32
                    struct timespec req_ts;
                    req_ts.tv_sec  = (time_t) (sleep_us / 1000000ULL);
                    req_ts.tv_nsec = (long)   ((sleep_us % 1000000ULL) * 1000ULL);
                    nanosleep(&req_ts, nullptr);
#else
                    std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
#endif
                    poll_end_us = ggml_time_us() + (int64_t) (margin_us + 150);
                }
                for (;;) {
                    const uint32_t timeo = (do_pred_poll && ggml_time_us() < poll_end_us) ? 0 : DSPQUEUE_TIMEOUT;
                    err = dspqueue_read(this->queue, &flags, 1, &n_dbufs, &dbuf, sizeof(rsp), &rsp_size, (uint8_t *) &rsp, timeo);
                    if (err != AEE_EEXPIRED && err != AEE_EWOULDBLOCK) {
                        break;
                    }
                    if (ggml_time_us() - t_wait_start > 120 * 1000000LL) {
                        GGML_ABORT("ggml-hex: %s no response from DSP for 120 s (seq %u of %u)\n", this->c_name(), (unsigned) this->batch_rsp_seq, (unsigned) this->batch_req_seq);
                    }
                    if (timeo == 0) {
#if defined(__aarch64__)
                        asm volatile("yield" ::: "memory");
#endif
                    }
                }
            }
        } else {
            // opt_oppoll: 0 = block, 1 = poll, >1 = hybrid poll budget in ms
            const auto poll_deadline = opt_oppoll > 1
                ? std::chrono::steady_clock::now() + std::chrono::milliseconds(opt_oppoll)
                : std::chrono::steady_clock::time_point::max();

            for (;;) {
                const uint32_t timeo = (opt_oppoll == 1 || (opt_oppoll > 1 && std::chrono::steady_clock::now() < poll_deadline))
                    ? 0 : DSPQUEUE_TIMEOUT;

                err = dspqueue_read(this->queue, &flags, 1, &n_dbufs, &dbuf, sizeof(rsp), &rsp_size, (uint8_t *) &rsp, timeo);
                if (err != AEE_EEXPIRED && err != AEE_EWOULDBLOCK) {
                    break;
                }
                // a lost response must not spin forever
                if (ggml_time_us() - t_wait_start > 120 * 1000000LL) {
                    GGML_ABORT("ggml-hex: %s no response from DSP for 120 s (seq %u of %u)\n", this->c_name(), (unsigned) this->batch_rsp_seq, (unsigned) this->batch_req_seq);
                }
                if (timeo == 0) {
#if defined(__aarch64__)
                    asm volatile("yield" ::: "memory");
#endif
                }
            }
        }

        if (err != 0) {
            GGML_ABORT("ggml-hex: dspqueue_read failed: 0x%08x\n", (unsigned) err);
        }

        // Basic sanity checks
        if (rsp_size != sizeof(rsp) || n_dbufs != 1) {
            GGML_ABORT("ggml-hex: %s dspcall : bad response : size %u dspbufs %u\n", this->c_name(), rsp_size, n_dbufs);
        }

        if (!this->pending_batches.empty()) {
            this->pending_batches.pop_front();
        }

        if (rsp.usecs > 0 && rsp.n_ops >= 32) {
            uint64_t & ema      = pend.mem_bound ? this->ema_decode_us    : this->ema_prefill_us;
            uint32_t & ema_nops = pend.mem_bound ? this->ema_decode_n_ops : this->ema_prefill_n_ops;
            if (ema_nops == 0 || rsp.n_ops * 2 < ema_nops || rsp.n_ops > ema_nops * 2) {
                ema      = (uint64_t) rsp.usecs;
                ema_nops = rsp.n_ops;
            } else {
                ema      = (ema * 3ULL + (uint64_t) rsp.usecs) >> 2;
                ema_nops = (ema_nops * 3u + rsp.n_ops) >> 2;
            }
        }

        if (rsp.status > HTP_STATUS_OK) {
            GGML_LOG_ERROR("ggml-hex: %s dspcall : dsp-rsp %s\n", this->c_name(), status_to_str(rsp.status));
            this->last_error = rsp.status;
            for (auto & sub : this->mdev.sessions) {
                if (!sub) continue;
                sub->last_error = rsp.status;
            }
        }

        op_queue->pop(rsp, dbuf);

        if (rsp.seq != this->batch_rsp_seq + 1) {
            GGML_LOG_ERROR("ggml-hex: %s dspcall : out-of-order seq %" PRIu64 " (expected %" PRIu64 ")\n",
                           this->c_name(), rsp.seq, this->batch_rsp_seq.load() + 1);
            this->last_error = HTP_STATUS_INTERNAL_ERR;
            for (auto & sub : this->mdev.sessions) {
                if (sub) {
                    sub->last_error = HTP_STATUS_INTERNAL_ERR;
                }
            }
            GGML_ASSERT(rsp.seq == this->batch_rsp_seq + 1);
            this->batch_rsp_seq = rsp.seq;
            break;
        }
        this->batch_rsp_seq = rsp.seq;

        if (!all) break;
    }
}

void ggml_hexagon_session::flush_sync(bool all) {
    flush_async();
    flush_pending(all);
}

void ggml_hexagon_session::start_batch() {
    if (this->mdev.count > 1) {
        enqueue_mdev_group();
    }
}

void ggml_hexagon_session::flush_batch(size_t min_ops) {
    if (!op_batch || !op_queue || !this->queue || op_batch->n_ops == 0 || op_batch->n_ops < min_ops) { return; }

    op_batch->sort_buffers();
    this->mmap_buffers();

    htp_opbatch_req req {};
    dspqueue_buffer dbuf{};

    const uint64_t seq = ++this->batch_req_seq;

    req.flags = (this->mem_bound ? HTP_OPBATCH_MEM_BOUND : 0) |
                (this->cap_compute ? HTP_OPBATCH_CAPPED : 0) |
                (!op_batch->has_hmx_op ? HTP_OPBATCH_NO_HMX : 0);

    const uint32_t ov_core  = this->mem_bound ? opt_decode_core     : HTP_VCORNER_DEFAULT;
    const uint32_t ov_bus   = this->mem_bound ? opt_decode_bus      : opt_prefill_bus;
    const uint32_t ov_prot  = this->mem_bound ? opt_decode_prot_bus : 0;
    const uint32_t ov_ddr   = this->mem_bound ? opt_decode_ddr_perf : 0;
    const uint32_t ov_bperf = this->mem_bound ? opt_bus_perf_mode   : 0;
    const uint32_t ov_cperf = this->mem_bound ? opt_core_perf_mode  : 0;
    const uint32_t ov_hgate = (opt_hmx_gate != 0) ? opt_hmx_gate : ((!this->graph_has_hmx && !op_batch->has_hmx_op) ? 2u : 0u);
    const uint32_t packed_ovr = HTP_CLK_OVR_PACK(ov_core, ov_bus, ov_prot, ov_ddr, ov_hgate, ov_bperf, ov_cperf, opt_lpm_mode);
    if (packed_ovr != 0) {
        req.flags       |= HTP_OPBATCH_CLK_OVR;
        req.clk_override = packed_ovr;
    }

    op_batch->update_mdev_group(this->mdev.idx);

    const uint32_t batch_n_ops = (uint32_t) op_batch->n_ops;

    if (!op_queue->push(req, dbuf, op_batch, seq)) {
        flush_pending(false);
        if (!op_queue->push(req, dbuf, op_batch, seq)) {
            GGML_ABORT("ggml-hex: %s op_queue push failed after flush (n_ops=%u)\n", this->c_name(), batch_n_ops);
        }
    }
    this->pending_batches.push_back({ batch_n_ops, this->mem_bound, this->cap_compute });

    for (auto & sub : this->mdev.sessions) {
        if (!sub || !sub->op_queue || !sub->queue) {
            GGML_ABORT("ggml-hex: %s sub session missing queue during flush_batch\n", this->c_name());
        }
        htp_opbatch_req sub_req {};
        dspqueue_buffer sub_dbuf{};

        sub_req.flags        = req.flags;
        sub_req.clk_override = req.clk_override;

        sub->batch_req_seq = seq;
        op_batch->update_mdev_group(sub->mdev.idx);

        if (!sub->op_queue->push(sub_req, sub_dbuf, op_batch, seq)) {
            sub->flush_pending(false);
            if (!sub->op_queue->push(sub_req, sub_dbuf, op_batch, seq)) {
                GGML_ABORT("ggml-hex: %s sub op_queue push failed after flush (n_ops=%u)\n", sub->c_name(), batch_n_ops);
            }
        }
        sub->pending_batches.push_back({ batch_n_ops, this->mem_bound, this->cap_compute });

        HEX_VERBOSE("ggml-hex: %s queue-opbatch: %p size %u\n", sub->c_name(), sub_dbuf.ptr, sub_dbuf.size);

        int err = dspqueue_write(sub->queue, 0, 1, &sub_dbuf, sizeof(sub_req), (const uint8_t*) &sub_req, DSPQUEUE_TIMEOUT);
        if (err != 0) {
            GGML_ABORT("ggml-hex: %s dspqueue_write failed: 0x%08x\n", sub->c_name(), (unsigned) err);
        }
    }

    HEX_VERBOSE("ggml-hex: %s queue-opbatch: %p size %u\n", this->c_name(), dbuf.ptr, dbuf.size);

    int err = dspqueue_write(this->queue, 0, 1, &dbuf, sizeof(req), (const uint8_t*) &req, DSPQUEUE_TIMEOUT);
    if (err != 0) {
        GGML_ABORT("ggml-hex: %s dspqueue_write failed: 0x%08x\n", this->c_name(), (unsigned) err);
    }

    op_batch->reset();
}

void ggml_hexagon_session::enqueue_op(const htp_opnode & node, bool fusable) {
    auto register_tensor = [&](const ggml_tensor * t) {
        if (!t) return;
        if (!t->buffer || !t->buffer->context) {
            GGML_ABORT("ggml-hex: %s tensor '%s' has null buffer context\n", c_name(), t->name);
        }
        auto * sbuf = static_cast<ggml_hexagon_shared_buffer *>(t->buffer->context);
        if (sbuf->sess == this && sbuf->mapped && this->mdev.sessions.empty()) {
            return;
        }
        if (ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            sbuf->extended = opt_dma64 && !sbuf->written;
        }
        if (sbuf->sess == this) {
            if (!sbuf->mapped) {
                this->buffers.insert(sbuf);
            }
        } else {
            this->clone_buffer(sbuf);
        }
        for (auto & sub : this->mdev.sessions) {
            if (sub) {
                sub->clone_buffer(sbuf);
            }
        }
    };

    // the extended maps of weights are read-only for the DSP: map the buffer again if the graph writes it
    auto register_output = [&](const ggml_tensor * t) {
        if (t && t->buffer && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            if (!t->buffer->context) {
                GGML_ABORT("ggml-hex: %s output tensor '%s' has null buffer context\n", c_name(), t->name);
            }
            auto * sbuf = static_cast<ggml_hexagon_shared_buffer *>(t->buffer->context);
            if (!sbuf->written && sbuf->sess == this && sbuf->mem->clones.empty()) {
                if (sbuf->extended) {
                    flush_sync();
                    sbuf->unmap();
                    sbuf->extended = false;
                }
                sbuf->written = true;
            }
        }
        register_tensor(t);
    };

    for (const auto * src : node.get_inputs()) {
        register_tensor(src);
    }
    for (const auto * dst : node.get_outputs()) {
        register_output(dst);
    }

    const bool fits_tensors = op_batch->fit_tensors(node);
    if (opt_opfusion && fits_tensors && op_batch->try_fuse(node)) {
        return;
    }

    if (op_batch->full() || !fits_tensors) {
        flush_async();
    }

    if (op_batch->empty()) {
        start_batch();
        if (!op_batch->fit_tensors(node)) {
            GGML_ABORT("ggml-hex: %s op does not fit into empty batch (vmem/tensor/buffer limit exceeded)\n", c_name());
        }
    }

    const bool mark_fusable = opt_opfusion && fusable;
    op_batch->add_op(node, opt_profile || mark_fusable, mark_fusable);
}

void ggml_hexagon_session::enqueue_mdev_group() {
    htp_opnode group_node(HTP_OP_MDEV_GROUP);

    ggml_tensor dummy_t = make_fence_tensor(this->mdev_fence_slot, this->mdev.count);
    dummy_t.op_params[0] = (int32_t) this->mdev.idx;

    ggml_tensor * node = group_node.add_dummy(dummy_t);
    node->src[0] = node;
    group_node.init(node);
    group_node.outputs.clear();

    for (auto & sub : this->mdev.sessions) {
        if (sub) {
            sub->clone_buffer(this->fence_buf);
        }
    }

    op_batch->add_op(group_node);
}

void ggml_hexagon_session::enqueue_cpy(const ggml_tensor * src, ggml_tensor * dst, const ggml_tensor * sync_tensor, uint32_t fence_seq) {
    const bool with_fence = sync_tensor != nullptr;
    htp_opnode cpy_node(with_fence ? HTP_OP_CPY_FENCE : HTP_OP_CPY);

    ggml_tensor* node = cpy_node.add_dummy(*dst);
    node->op     = GGML_OP_CPY;
    node->src[0] = const_cast<ggml_tensor *>(src);
    node->src[1] = with_fence ? cpy_node.add_dummy(*sync_tensor) : nullptr;
    if (with_fence) {
        node->op_params[0] = (int32_t) fence_seq;
    }

    cpy_node.init(node);
    const bool ok = htp_kparams_solve(this, node, cpy_node.kernel_params);
    if (ok && !with_fence && cpy_node.kparams<htp_copy_kernel_params>()->total_elems == 0) {
        return;
    }
    this->enqueue_op(cpy_node);
}

void ggml_hexagon_session::enqueue_fence(const ggml_tensor * sync_tensor, uint32_t fence_seq, bool wait) {
    htp_opnode sync_node(HTP_OP_FENCE);

    ggml_tensor* node = sync_node.add_dummy(*sync_tensor);
    node->op           = GGML_OP_NONE;
    node->src[0]       = node;
    node->op_params[0] = (int32_t) fence_seq;
    node->op_params[1] = wait ? 0 : 1;

    sync_node.init(node);
    this->enqueue_op(sync_node);
}

void ggml_hexagon_session::enqueue_allreduce(
    const ggml_tensor * dst,
    const std::vector<const ggml_tensor *> & src_tensors,
    const std::vector<const ggml_tensor *> & sync_tensors,
    uint32_t rank,
    uint32_t n_ranks,
    uint32_t fence_seq_entry,
    uint32_t fence_seq_exit
) {
    htp_opnode ar_node(HTP_OP_ALLREDUCE);

    ggml_tensor* node = ar_node.add_dummy(*dst);
    node->op           = GGML_OP_NONE;
    node->op_params[0] = (int32_t) fence_seq_entry;
    node->op_params[1] = (int32_t) fence_seq_exit;

    ar_node.init(node);

    ar_node.inputs.clear();
    for (size_t i = 0; i < src_tensors.size(); i++) {
        ar_node.inputs.push_back(src_tensors[i]);
    }
    for (size_t i = 0; i < sync_tensors.size(); i++) {
        ar_node.inputs.push_back(ar_node.add_dummy(*sync_tensors[i]));
    }

    ar_node.outputs.clear();
    for (size_t i = 0; i < src_tensors.size(); i++) {
        ar_node.outputs.push_back(src_tensors[i]);
    }

    if (!htp_kparams_solve_allreduce(
            this, dst, rank, n_ranks, false, false, /*is_shard_ok=*/ false,
            ar_node.kparams<htp_allreduce_kernel_params>())) {
        GGML_ABORT("ggml-hex: %s allreduce kparams solver failed (rank=%u/%u)\n", c_name(), rank, n_ranks);
    }

    this->enqueue_op(ar_node, /*fusable=*/ true);
}

void ggml_hexagon_session::mmap_buffers() {
    auto collect_session = [](ggml_hexagon_session * sess, std::unordered_set<ggml_hexagon_shared_buffer *> & unmapped) {
        for (auto * sbuf : sess->buffers) {
            if (!sbuf->mapped) {
                unmapped.insert(sbuf);
            }
        }
        for (auto & [fd, clone] : sess->cloned_buffers) {
            if (!clone->mapped) {
                unmapped.insert(clone.get());
            }
        }
    };

    std::unordered_set<ggml_hexagon_shared_buffer *> unmapped;
    collect_session(this, unmapped);
    for (auto & sub : this->mdev.sessions) {
        collect_session(sub.get(), unmapped);
    }

    if (!unmapped.empty()) {
        std::vector<ggml_hexagon_shared_buffer *> sorted(unmapped.begin(), unmapped.end());
        std::sort(sorted.begin(), sorted.end(), [](const auto * a, const auto * b) {
            if (a->size() != b->size()) {
                return a->size() > b->size();
            }
            if (a->fd() != b->fd()) {
                return a->fd() < b->fd();
            }
            return a->sess->domain_id < b->sess->domain_id;
        });
        for (auto * sbuf : sorted) {
            sbuf->mmap();
        }
    }
}

void ggml_hexagon_session::clone_buffer(const ggml_hexagon_shared_buffer * sbuf)
{
    GGML_ASSERT(sbuf && sbuf->mem);
    if (sbuf->sess == this) return;

    auto mem = sbuf->mem;
    int   fd = mem->fd;

    GGML_ASSERT(fd >= 0);

    if (this->cloned_buffers.find(fd) != this->cloned_buffers.end()) return;

    HEX_VERBOSE("ggml-hex: %s clone-buffer: %s base %p size %zu fd %d\n", this->name.c_str(),
                sbuf->c_name(), sbuf->base(), sbuf->size(), fd);

    auto clone = std::make_unique<ggml_hexagon_shared_buffer>(this, *sbuf);
    this->cloned_buffers[fd] = std::move(clone);
    mem->clones.insert(this);
}

void ggml_hexagon_session::release_buffer(const ggml_hexagon_shared_buffer * sbuf) {
    GGML_ASSERT(sbuf && sbuf->mem);

    auto mem = sbuf->mem;
    int   fd = mem->fd;

    GGML_ASSERT(fd >= 0);

    auto it = this->cloned_buffers.find(fd);
    if (it != this->cloned_buffers.end()) {
        auto clone = std::move(it->second);
        this->cloned_buffers.erase(it);
    }
    mem->clones.erase(this);
}

void ggml_hexagon_session::unclone_buffer(const ggml_hexagon_shared_buffer * sbuf) {
    GGML_ASSERT(sbuf && sbuf->mem);

    auto mem = sbuf->mem;
    std::vector<ggml_hexagon_session *> sessions(mem->clones.begin(), mem->clones.end());

    for (auto * sess : sessions) {
        sess->release_buffer(sbuf);
    }
}

static size_t ggml_hexagon_measure_max_vmem(ggml_hexagon_session *sess) {
    // Allocate a bunch pinned buffers till failure.
    // This is kind of expensive but handy for figuring out exactly how much we can mmap on a specific device.
    // Typically we're going to allocate all/most of these buffers anyway for the model weights.

    std::vector<ggml_hexagon_shared_buffer *> sbufs;

    const size_t MiB = 1024 * 1024;
    const size_t GiB = MiB  * 1024;

    size_t vmem = 0;
    size_t step = 256u * MiB;

    try {
        sbufs.push_back(new ggml_hexagon_shared_buffer(sess, GiB, true)); vmem += GiB;
        sbufs.push_back(new ggml_hexagon_shared_buffer(sess, GiB, true)); vmem += GiB;
        sbufs.push_back(new ggml_hexagon_shared_buffer(sess, GiB, true)); vmem += GiB;

        while (1) {
            sbufs.push_back(new ggml_hexagon_shared_buffer(sess, step, true));
            vmem += step;
        }
    } catch (...) { }

    if (vmem == 0) {
        try {
            while (vmem < GiB) {
                sbufs.push_back(new ggml_hexagon_shared_buffer(sess, step, true));
                vmem += step;
            }
        } catch (...) { }
    }

    for (auto b : sbufs) { delete b; }

    if (vmem > step) {
        return vmem - step; // backoff to account for overhead from internal mappings
    }
    return vmem > 0 ? vmem : HTP_OP_MAX_VMEM_DEFAULT;
}

void ggml_hexagon_session::allocate(const ggml_hexagon_device_config & config) noexcept(false) {
    int phys_idx = config.physical_idx;
    int virt_idx = config.virtual_idx;

    this->valid_session = false;
    this->valid_handle  = false;
    this->valid_queue   = false;
    this->valid_iface   = false;

    this->name          = config.name;
    this->phys_idx      = phys_idx;
    this->virt_idx      = virt_idx;
    this->domain_id     = config.domain_id;
    this->session_id    = 0;
    this->batch_req_seq = 0;
    this->batch_rsp_seq = 0;
    this->last_error    = HTP_STATUS_OK;

    GGML_LOG_DEBUG("ggml-hex: %s allocating new session : domain %u phys-idx %u virt-idx %u\n", this->name.c_str(), this->domain_id, phys_idx, virt_idx);

    if (config.domain_id < 0 || config.domain_name.empty()) {
        GGML_LOG_ERROR("ggml-hex: %s: invalid physical CDSP core %d\n", config.name.c_str(), config.physical_idx);
        throw std::runtime_error("ggml-hex: invalid physical CDSP core");
    }

    const std::string & dom_name = config.domain_name;

    // Create new session if virtual_idx > 0
    if (virt_idx > 0) {
        struct remote_rpc_reserve_new_session n {};
        n.domain_name_len  = dom_name.size();
        n.domain_name      = const_cast<char *>(dom_name.c_str());
        n.session_name     = const_cast<char *>(this->name.c_str());
        n.session_name_len = this->name.size();
        n.session_id       = virt_idx;

        int err = remote_session_control(FASTRPC_RESERVE_NEW_SESSION, (void *) &n, sizeof(n));
        if (err != AEE_SUCCESS) {
            GGML_LOG_ERROR("ggml-hex: %s failed to reserve new session (physical %d, virtual %d) : error 0x%x\n",
                           this->c_name(), phys_idx, virt_idx, err);
            throw std::runtime_error("ggml-hex: remote_session_control(new-sess) failed (see log for details)");
        }

        // Save the IDs
        this->session_id    = n.session_id;
        this->domain_id     = n.effective_domain_id;
        this->valid_session = true;
    } else {
        struct remote_rpc_effective_domain_id eff {};
        eff.domain_name     = const_cast<char *>(dom_name.c_str());
        eff.domain_name_len = dom_name.size();
        eff.session_id      = 0;

        int err = remote_session_control(FASTRPC_GET_EFFECTIVE_DOMAIN_ID, (void *) &eff, sizeof(eff));
        if (err == AEE_SUCCESS) {
            this->domain_id = eff.effective_domain_id;
        } else {
            GGML_LOG_DEBUG("ggml-hex: %s FASTRPC_GET_EFFECTIVE_DOMAIN_ID returned 0x%x, using domain_id %d\n",
                           this->name.c_str(), err, this->domain_id);
        }
    }

    // Enable unsigned modules
    {
        struct remote_rpc_control_unsigned_module u;
        u.domain = this->domain_id;
        u.enable = 1;
        int err  = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, (void *) &u, sizeof(u));
        if (err != AEE_SUCCESS) {
            GGML_LOG_ERROR("ggml-hex: %s failed to enable unsigned PD : error 0x%x\n", this->c_name(), err);
            throw std::runtime_error("ggml-hex: remote_session_control(unsign) failed (see log for details)");
        }
    }

    auto open_session = [&](const std::string & prefix, std::string & uri_out) -> int {
        const std::string htp_uri = prefix + "libggml-htp-v" + std::to_string(opt_arch) +
                                    ".so?htp_iface_skel_handle_invoke&_modver=1.0";

        std::vector<char> session_uri(htp_uri.size() + 256);

        struct remote_rpc_get_uri u = {};
        u.session_id      = this->session_id;
        u.domain_name     = const_cast<char *>(dom_name.c_str());
        u.domain_name_len = dom_name.size();
        u.module_uri      = const_cast<char *>(htp_uri.c_str());
        u.module_uri_len  = htp_uri.size();
        u.uri             = session_uri.data();
        u.uri_len         = session_uri.size();

        int err = remote_session_control(FASTRPC_GET_URI, (void *) &u, sizeof(u));
        if (err != AEE_SUCCESS) {
            snprintf(session_uri.data(), session_uri.size(), "%s&_dom=%s&_session=%u",
                     htp_uri.c_str(), dom_name.c_str(), this->session_id);

            HEX_VERBOSE("ggml-hex: %s failed to get URI (physical %d, virtual %d) : error 0x%x. Falling back to single session URI: %s\n",
                        this->c_name(), phys_idx, virt_idx, err, session_uri.data());
        }

        uri_out = session_uri.data();
        return htp_iface_open(session_uri.data(), &this->handle);
    };

    const std::string lib_dir = htp_lib_dir();

    std::string session_uri;
    int err = AEE_EFAILED;

    // 1. Try opening session with absolute path in URI
    if (!lib_dir.empty()) {
        std::string abs_prefix = "file:///" + lib_dir;
        if (abs_prefix.back() != '/' && abs_prefix.back() != '\\') {
            abs_prefix += "/";
        }

        HEX_VERBOSE("ggml-hex: %s trying absolute path URI: %s\n", this->c_name(), abs_prefix.c_str());
        err = open_session(abs_prefix, session_uri);
        if (err != AEE_SUCCESS) {
            HEX_VERBOSE("ggml-hex: %s failed to open session with absolute path : uri %s error 0x%x\n",
                        this->c_name(), session_uri.c_str(), err);
        }
    }

    // 2. Fallback to DSP search path via FASTRPC_MANAGE_DSP_LIBRARY_PATH
    if (err != AEE_SUCCESS && !lib_dir.empty()) {
        int sp_err = htpdrv_set_dsp_search_path(this->domain_id, lib_dir, this->c_name());
        if (sp_err == AEE_SUCCESS) {
            err = open_session("file:///", session_uri);
            if (err != AEE_SUCCESS) {
                HEX_VERBOSE("ggml-hex: %s failed to open session with search path : uri %s error 0x%x\n",
                            this->c_name(), session_uri.c_str(), err);
            }
        }
    }

    // 3. Fallback to process environment variables
    if (err != AEE_SUCCESS && !lib_dir.empty()) {
        HEX_VERBOSE("ggml-hex: %s falling back to process env for DSP search path\n", this->c_name());
        htpdrv_set_dsp_env_path(lib_dir, this->c_name());
        err = open_session("file:///", session_uri);
    }

    // Bare name attempt if lib_dir is empty and nothing was tried yet
    if (err != AEE_SUCCESS && lib_dir.empty()) {
        err = open_session("file:///", session_uri);
    }

    if (err != AEE_SUCCESS) {
        GGML_LOG_ERROR("ggml-hex: %s failed to open session : uri %s error 0x%x\n", this->c_name(), session_uri.c_str(), err);
        throw std::runtime_error("ggml-hex: failed to open session (see log for details)");
    }

    this->valid_handle = true;

    // Query HW info and resolve session options
    {
        unsigned int hw_n_threads = 0;
        unsigned int hw_n_hvx     = 0;
        unsigned int hw_n_hmx     = 0;
        unsigned long long hw_vtcm_size = 0;
        int hw_err = htp_iface_hwinfo(this->handle, &hw_n_threads, &hw_n_hvx, &hw_n_hmx, &hw_vtcm_size);
        if (hw_err == 0) {
            const uint32_t clamped_threads = hw_n_threads > 0 ? (uint32_t) hw_n_threads : 1u;
            this->n_threads          = (std::min)((uint32_t) HTP_OP_MAX_NTHREADS, clamped_threads);
            const uint32_t max_worker_hvx = this->n_threads > 1 ? (this->n_threads - 1u) : 1u;
            const uint32_t clamped_hw_hvx = hw_n_hvx > 0 ? (uint32_t) hw_n_hvx : 1u;
            const uint32_t max_n_hvx = (std::min)({max_worker_hvx, clamped_hw_hvx, (uint32_t) HTP_OP_MAX_NHVX});
            this->n_hvx              = opt_nhvx > 0 ? (uint32_t) (std::min)(opt_nhvx, (size_t) max_n_hvx) : max_n_hvx;
            this->n_hmx              = (opt_nhmx != 0) ? (uint32_t)hw_n_hmx : 0;
            this->vtcm_size          = (uint64_t)hw_vtcm_size;
            if (opt_vtcm_size > 0) {
                if (opt_vtcm_size > hw_vtcm_size) {
                    GGML_LOG_WARN("ggml-hex: %s VTCM override %zu exceeds HW size %llu\n", this->c_name(), opt_vtcm_size, hw_vtcm_size);
                }
                this->vtcm_size = opt_vtcm_size;
            }
            GGML_LOG_INFO("ggml-hex: %s hwinfo: threads %u, hvx %u, hmx %u, vtcm %llu MB\n",
                          this->c_name(), this->n_threads, this->n_hvx, this->n_hmx,
                          (unsigned long long)(this->vtcm_size / (1024 * 1024)));
        } else {
            GGML_LOG_WARN("ggml-hex: %s failed to query hwinfo (0x%x), using defaults\n", this->c_name(), hw_err);
            this->n_threads          = (std::min)(8u, (uint32_t) HTP_OP_MAX_NTHREADS);
            const uint32_t max_n_hvx = (std::min)(this->n_threads - 1, (uint32_t) HTP_OP_MAX_NHVX);
            this->n_hvx              = opt_nhvx > 0 ? (uint32_t) (std::min)(opt_nhvx, (size_t) max_n_hvx) : (std::min)(4u, max_n_hvx);
            this->n_hmx              = (opt_nhmx != 0) ? 1 : 0;
            this->vtcm_size          = opt_vtcm_size > 0 ? opt_vtcm_size : 8 * 1024 * 1024;
        }
        GGML_ASSERT(this->n_hvx > 0 && this->vtcm_size >= 2 * HTP_VTCM_GUARD_SIZE);
    }

    // Gate FastRPC PM-QoS latency vote by power mode so adaptive/capped/power-saver modes allow deep CPU C-states during DSP waits
    const int qos_mode = (opt_fastrpc_qos >= 0) ? opt_fastrpc_qos : (htp_power_mode_uses_block_wait(opt_power_mode) ? 0 : 1);
    if (qos_mode > 0) {
        struct remote_rpc_control_latency l {};
        l.enable = (uint32_t) qos_mode;

        int err = remote_handle64_control(this->handle, DSPRPC_CONTROL_LATENCY, (void *) &l, sizeof(l));
        if (err != 0) {
            GGML_LOG_WARN("ggml-hex: failed to enable fastrpc QOS mode %d: 0x%08x\n", qos_mode, (unsigned) err);
        }
    }

    GGML_LOG_INFO("ggml-hex: %s new session : session-id %d domain-id %d uri %s handle 0x%lx\n", this->c_name(),
                  this->session_id, this->domain_id, session_uri.c_str(), (unsigned long) this->handle);

    const size_t req_q_size = (sizeof(htp_opbatch_req) * opt_opqueue * 2) + 1024;
    const size_t rsp_q_size = (sizeof(htp_opbatch_rsp) * opt_opqueue * 2) + 1024;

    // Now let's setup the DSP queue
    err = dspqueue_create(this->domain_id,
                          0,              // Flags
                          req_q_size,     // Request  queue size (in bytes)
                          rsp_q_size,     // Response queue size (in bytes)
                          nullptr,        // Read packet callback (we handle reads explicitly)
                          nullptr,        // Error callback (we handle errors during reads)
                          (void *) this,  // Callback context
                          &queue);
    if (err != 0) {
        GGML_LOG_ERROR("ggml-hex: %s dspqueue_create failed: 0x%08x\n", this->name.c_str(), (unsigned) err);
        throw std::runtime_error("ggml-hex: failed to create dspqueue (see log for details)");
    }

    this->valid_queue = true;

    // Export queue for use on the DSP
    err = dspqueue_export(queue, &this->queue_id);
    if (err != 0) {
        GGML_LOG_ERROR("ggml-hex: dspqueue_export failed: 0x%08x\n", (unsigned) err);
        throw std::runtime_error("ggml-hex: dspqueue export failed (see log for details)");
    }

    if (opt_etm) {
        err = htp_iface_etm(this->handle, 1);
        if (err != 0) {
            GGML_LOG_ERROR("ggml-hex: failed to enable ETM tracing: 0x%08x\n", (unsigned) err);
        }
    }

    // Allocate buffers and state for op batching
    const size_t n_fences     = 512;
    const size_t opq_size     = ggml_hexagon_opqueue::size_of(opt_opbatch, this->n_threads, opt_opqueue);
    const size_t fence_offset = GGML_PAD(opq_size, HEX_L2_LINE_SIZE);
    const size_t fence_size   = ggml_hexagon_fence_buffer::size_of(n_fences);

    this->shm_buf   = new ggml_hexagon_shared_buffer(this, fence_offset + fence_size, true /* pinned */);
    this->op_queue  = new ggml_hexagon_opqueue(this->shm_buf, 0, opt_opbatch, opt_opqueue);
    this->fence_buf = new ggml_hexagon_fence_buffer(this->shm_buf, &dev_ctx->fence_buffer_type, fence_offset, n_fences);
    if (this->mdev.count > 1) {
        this->mdev_fence_slot = this->alloc_fence(this->mdev.count);
    }

    if (!opt_vmem) {
        opt_vmem = ggml_hexagon_measure_max_vmem(this);
        GGML_LOG_INFO("ggml-hex: %s measured max vmem %zu\n", this->c_name(), opt_vmem);
    }
    const size_t shm_size = this->shm_buf->size();
    this->max_vmem = (opt_vmem > shm_size) ? (opt_vmem - shm_size) : opt_vmem;

    this->op_batch = new ggml_hexagon_opbatch(this, opt_opbatch, this->max_vmem);

    // Start dspqueue/opbatch processing
    err = htp_iface_start(this->handle, this->session_id, this->queue_id, this->n_hvx, opt_nhmx, opt_vtcm_size, this->max_vmem,
                          (uint32_t) opt_power_mode);
    if (err != 0) {
        GGML_LOG_ERROR("ggml-hex: %s failed to start session: 0x%08x\n", this->c_name(), (unsigned) err);
        throw std::runtime_error("ggml-hex: iface start failed (see log for details)");
    }
    this->valid_iface = true;
    GGML_LOG_INFO("ggml-hex: %s power mode: %s\n", this->c_name(), htp_power_mode_to_str(opt_power_mode));

    if (opt_profile) {
        htp_iface_pmu_conf pmu_conf{};
        std::copy(opt_pmu_evt.begin(), opt_pmu_evt.end(), pmu_conf.events);

        err = htp_iface_profiler(this->handle, opt_profile, &pmu_conf);
        if (err != 0) {
            GGML_LOG_ERROR("ggml-hex: failed to enable profiling: 0x%08x\n", (unsigned) err);
        }
    }
}

void ggml_hexagon_session::release() noexcept(true) {
    GGML_LOG_INFO("ggml-hex: releasing session: %s\n", this->name.c_str());

#if defined(__linux__) && defined(SYS_sched_setattr)
    if (this->host_uclamp_val > 0) {
        this->host_uclamp_val = 0;
        ggml_hex_apply_host_uclamp(0);
    }
#endif

    this->mdev.sessions.clear();

    int err;

    if (this->valid_handle) {
        if (opt_etm) {
            err = htp_iface_etm(this->handle, 0);
            if (err != 0) {
                GGML_LOG_ERROR("ggml-hex: warn : failed to disable ETM tracing: 0x%08x\n", (unsigned) err);
            }
        }
        if (opt_profile) {
            htp_iface_pmu_conf pmu_conf{};
            err = htp_iface_profiler(this->handle, 0, &pmu_conf);
            if (err != 0) {
                GGML_LOG_ERROR("ggml-hex: warn : failed to disable profiling: 0x%08x\n", (unsigned) err);
            }
        }
    }

    if (this->valid_iface) {
        // Stop dspqueue/opbatch processing without aborting during destructor/exception cleanup
        err = htp_iface_stop(this->handle);
        if (err != 0) {
            GGML_LOG_ERROR("ggml-hex: htp_iface_stop failed during release: 0x%08x\n", (unsigned) err);
        }
        this->valid_iface = false;
    }

    for (auto & it : this->cpy_fence_slots) {
        free_fence((void *) it.second, 1);
    }
    this->cpy_fence_slots.clear();

    if (this->fence_buf) {
        unclone_buffer(this->fence_buf);
        delete this->fence_buf;
        this->fence_buf = nullptr;
    }

    delete this->op_batch;
    delete this->op_queue;
    delete this->shm_buf;
    this->op_batch = nullptr;
    this->op_queue = nullptr;
    this->shm_buf  = nullptr;

    while (!this->cloned_buffers.empty()) {
        release_buffer(this->cloned_buffers.begin()->second.get());
    }

    if (this->valid_queue) {
        err = dspqueue_close(queue);
        if (err != 0) {
            GGML_LOG_ERROR("ggml-hex: dspqueue_close failed during release: 0x%08x\n", (unsigned) err);
        }
        this->valid_queue = false;
    }

    if (this->valid_handle) {
        htp_iface_close(this->handle);
        this->valid_handle = false;
    }
}

ggml_hexagon_session::ggml_hexagon_session(const ggml_hexagon_device_config & config, ggml_backend_dev_t dev, uint32_t mdev_idx, uint32_t mdev_count) noexcept(false) {
    this->dev        = dev;
    this->dev_ctx    = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    this->mdev.idx   = mdev_idx;
    this->mdev.count = mdev_count > 0 ? mdev_count : (uint32_t) (1 + config.mdev_group.size());
    op_batch         = nullptr;
    op_queue         = nullptr;
    fence_buf        = nullptr;
    fence_seq        = ((uintptr_t)this) & 0xFFFF;

    try {
        allocate(config);
        if (this->mdev.idx == 0 && !config.mdev_group.empty()) {
            for (size_t i = 0; i < config.mdev_group.size(); i++) {
                this->mdev.sessions.push_back(std::make_unique<ggml_hexagon_session>(
                    config.mdev_group[i], this->dev, (uint32_t) (i + 1), this->mdev.count));
            }
        }
    } catch (const std::exception & exc) {
        release();
        throw;
    }
}

ggml_hexagon_session::~ggml_hexagon_session() noexcept(true) {
    release();
}

// ** backend interface


static const char * ggml_backend_hexagon_name(ggml_backend_t backend) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    return sess->c_name();
}

static void ggml_backend_hexagon_free(ggml_backend_t backend) {
    // we just need to delete the backend here
    // the sessions are allocated & freed as part of the registry
    delete backend;
}

static inline bool ggml_hexagon_op_is_compute(const struct ggml_tensor * node) {
    return !ggml_op_is_empty(node->op) && !ggml_is_empty(node) && (node->flags & GGML_TENSOR_FLAG_COMPUTE);
}

static bool ggml_hexagon_tensor_needs_repack(const ggml_tensor * tensor) {
    return tensor->data != nullptr && !ggml_hexagon_tensor_is_tiled(tensor) && ggml_hexagon_tensor_can_tile(tensor);
}

// scratch holds the raw copy; it is reused across tensors and left uninitialized (a std::vector would zero it first)
static void ggml_hexagon_tensor_repack(ggml_tensor * tensor, ggml_hexagon_session * sess,
                                       std::unique_ptr<uint8_t[]> & scratch, size_t & scratch_size) {
    const size_t size = ggml_nbytes(tensor);
    if (tensor->type == GGML_TYPE_BF16 && !ggml_hexagon_bf16_fits_f16(tensor->data, size)) {
        return;
    }
    HEX_VERBOSE("ggml-hex: %s rt-repack %s|size %zu\n", sess->c_name(), htp_format_tensor(tensor, HTP_OPFMT_TENSOR).c_str(), size);
    if (scratch_size < size) {
        scratch.reset(new uint8_t[size]);
        scratch_size = size;
    }
    memcpy(scratch.get(), tensor->data, size);
    htp_repack_tensor_tiled(tensor, scratch.get(), size);
    ggml_hexagon_tensor_set_flags(tensor, HTP_TENSOR_TILED);
}

// The first graph that uses the weights repacks all of them, which is part of
// the time to first token. Each repack splits its matrix over at most 4 threads, so 2 tensors at a time keep 8
// cores busy and overlap the copy of one tensor with the tiling of the other.
static void ggml_hexagon_graph_repack(const ggml_cgraph * graph, ggml_hexagon_session * sess) {
    std::vector<ggml_tensor *> todo;
    std::unordered_set<const ggml_tensor *> seen;
    std::unordered_set<ggml_tensor *> mm_weights;
    std::unordered_set<ggml_tensor *> other_tiled;
    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * n = graph->nodes[i];
        if (!ggml_hexagon_op_is_compute(n)) {
            continue;
        }
        const bool mm = n->op == GGML_OP_MUL_MAT || n->op == GGML_OP_MUL_MAT_ID;
        if (mm) {
            ggml_tensor * w = n->src[0];
            mm_weights.insert(w);
            if (ggml_hexagon_tensor_needs_repack(w) && seen.insert(w).second) {
                todo.push_back(w);
            }
        }
        // a weight tiled on upload that is read by other ops (GET_ROWS reads tiles)
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * s = n->src[j];
            if (s == nullptr) {
                continue;
            }
            ggml_tensor * root = s;
            while (root->view_src) {
                root = root->view_src;
            }
            if (!ggml_hexagon_tensor_is_tiled(root)) {
                continue;
            }
            if (j == 0 && s == root && (mm || n->op == GGML_OP_GET_ROWS)) {
                continue;
            }
            other_tiled.insert(root);
        }
    }
    for (ggml_tensor * t : other_tiled) {
        if (mm_weights.count(t)) {
            continue;
        }
        const size_t size = ggml_nbytes(t);
        HEX_VERBOSE("ggml-hex: %s rt-untile %s|size %zu\n", sess->c_name(), htp_format_tensor(t, HTP_OPFMT_TENSOR).c_str(), size);
        std::unique_ptr<uint8_t[]> flat(new uint8_t[size]);
        htp_unpack_tensor_tiled(flat.get(), t, 0, size);
        ggml_hexagon_tensor_clear_flags(t, HTP_TENSOR_TILED);
        memcpy(t->data, flat.get(), size);
    }
    if (todo.empty()) {
        return;
    }
    // biggest first: a large weight (the token embedding of a tied output, 215-330 MB in q6_K) started last would
    // run alone after the other worker has finished
    std::stable_sort(todo.begin(), todo.end(), [](const ggml_tensor * a, const ggml_tensor * b) {
        return ggml_nbytes(a) > ggml_nbytes(b);
    });

    const int n_workers = todo.size() > 1 ? 2 : 1;
    std::atomic<size_t> next{0};
    auto work = [&]() {
        std::unique_ptr<uint8_t[]> scratch;
        size_t scratch_size = 0;
        for (size_t i = next++; i < todo.size(); i = next++) {
            ggml_hexagon_tensor_repack(todo[i], sess, scratch, scratch_size);
        }
    };
    std::vector<std::thread> workers;
    for (int i = 1; i < n_workers; ++i) {
        workers.emplace_back(work);
    }
    work();
    for (auto & t : workers) {
        t.join();
    }
}

static void ggml_hexagon_graph_append_opnode(
    const ggml_hexagon_session * sess,
    std::vector<htp_opnode> & nodes,
    htp_opnode && node
) {
    const ggml_tensor * n     = node.node;
    const ggml_tensor * scale = ggml_get_src_scale(n, 0);
    const bool fused_scale = scale != nullptr &&
                             (node.opcode == HTP_OP_MUL_MAT || node.opcode == HTP_OP_MUL_MAT_ID) &&
                             (node.kparams<htp_mm_kernel_params>()->scale_mask != 0);
    if (fused_scale) {
        node.inputs.push_back(scale);
    }
    if (nodes.empty() || !opt_opfusion || !htp_fusion_try_fuse(sess, nodes.back(), node)) {
        nodes.push_back(std::move(node));
    }

    if (scale && !fused_scale) {
        htp_opnode scale_node = htp_mm_make_scale_opnode(n, scale);
        GGML_ASSERT(htp_kparams_solve(sess, scale_node));
        nodes.push_back(std::move(scale_node));
    }
}

// Number of tokens that go through a weight matmul, 0 for other ops
static int64_t ggml_hexagon_weight_mm_batch(const ggml_tensor * t) {
    if (!t || (t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_MUL_MAT_ID)) {
        return 0;
    }
    const ggml_tensor * w = t->src[0];
    const ggml_tensor * x = t->src[1];
    if (!w || !x || !w->buffer || ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return 0;
    }
    if (t->op == GGML_OP_MUL_MAT_ID) {
        return x->ne[2] > 0 ? x->ne[2] : 0;
    }
    if (x->ne[1] <= 0 || x->ne[2] <= 0 || x->ne[3] <= 0) {
        return 0;
    }
    if (x->ne[1] > std::numeric_limits<int64_t>::max() / x->ne[2]) {
        return std::numeric_limits<int64_t>::max();
    }
    const int64_t n12 = x->ne[1] * x->ne[2];
    if (n12 > std::numeric_limits<int64_t>::max() / x->ne[3]) {
        return std::numeric_limits<int64_t>::max();
    }
    return n12 * x->ne[3];
}

static ggml_status ggml_backend_hexagon_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    if (!backend || !backend->context || !graph || graph->n_nodes < 0) {
        return GGML_STATUS_FAILED;
    }
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);

    if (sess->last_error > HTP_STATUS_OK) {
        return GGML_STATUS_FAILED;
    }

    HEX_VERBOSE("ggml-hex: %s graph-compute n_nodes %d\n", sess->c_name(), graph->n_nodes);

    auto & graphs = sess->cached_graphs;

    auto it = graph->uid != 0 ? graphs.find(graph->uid) : graphs.end();
    if (it == graphs.end()) {
        // uids are never reused: graphs that were rebuilt or freed age out
        const size_t n_max = (size_t) std::max(0, opt_graph_cache);
        while (!graphs.empty() && (n_max == 0 || sess->cached_n_nodes + (size_t) graph->n_nodes > n_max)) {
            auto lru = std::min_element(graphs.begin(), graphs.end(),
                [](const auto & a, const auto & b) { return a.second.last_use < b.second.last_use; });
            sess->cached_n_nodes -= (std::min)(sess->cached_n_nodes, lru->second.nodes.size());
            graphs.erase(lru);
        }

        ggml_hexagon_graph_repack(graph, sess);

        htp_lower_reset_graph(graph);
        htp_fusion_tag_graph(graph);

        if (graph->uid == 0) {
            auto old = graphs.find(0);
            if (old != graphs.end()) {
                sess->cached_n_nodes -= (std::min)(sess->cached_n_nodes, old->second.nodes.size());
                graphs.erase(old);
            }
        }
        it = graphs.emplace(graph->uid, ggml_hexagon_session::cached_graph{}).first;

        auto & nodes = it->second.nodes;
        nodes.reserve(graph->n_nodes);

        for (int i = 0; i < graph->n_nodes; ++i) {
            ggml_tensor * n = graph->nodes[i];
            if (!n || !ggml_hexagon_op_is_compute(n)) {
                continue;
            }

            const htp_op_code opcode = htp_op_remap(n);
            if (opcode == HTP_OP_INVALID) {
                GGML_ABORT("\nggml-hex: graph-compute %s is not supported\n", ggml_op_desc(n));
            }

            htp_opnode node(opcode, n);
            GGML_ASSERT(htp_kparams_solve(sess, node));
            ggml_hexagon_graph_append_opnode(sess, nodes, std::move(node));

            it->second.n_tokens = std::max(it->second.n_tokens, ggml_hexagon_weight_mm_batch(n));
        }

        if (opt_opfusion) {
            htp_fusion_optimize_nodes(sess, graph, nodes);
        }

        htp_lower_graph(sess, graph, nodes);

        for (const auto & nd : nodes) {
            if (ggml_hexagon_opbatch::opnode_uses_hmx(nd)) {
                it->second.has_hmx = true;
                break;
            }
        }

        sess->cached_n_nodes += nodes.size();
    }
    it->second.last_use = ++sess->cached_use_count;
    const bool new_graph_has_hmx = !it->second.nodes.empty() ? it->second.has_hmx : sess->graph_has_hmx;

    // Single-token (or tiny-batch) graphs are DDR-bandwidth bound; larger batches are compute bound.
    // Graphs without weight matmuls (scheduler splits) keep the previous hint.
    bool new_mem_bound   = sess->mem_bound;
    bool new_cap_compute = sess->cap_compute;
    if (it->second.n_tokens > 0) {
        new_mem_bound = it->second.n_tokens <= opt_mem_bound_max_tokens;
        if (new_mem_bound) {
            sess->prefill_tokens_acc = 0;
            sess->last_prefill_us    = 0;
            sess->last_prefill_ntok  = 0;
            sess->last_prefill_uid   = 0;
            new_cap_compute          = false;
        } else {
            const int64_t now_us = ggml_time_us();
            // Reset accumulated prefill count across separate prompts separated by an idle gap
            if (sess->last_prefill_us > 0 && (now_us - sess->last_prefill_us) > 500000LL) {
                sess->prefill_tokens_acc = 0;
                sess->last_prefill_ntok  = 0;
                sess->last_prefill_uid   = 0;
            }
            // Same graph->uid indicates a new async prefill chunk; distinct uid within a short window is a scheduler split
            const bool same_split_pass = (graph->uid != 0 && sess->last_prefill_uid != 0)
                ? (graph->uid != sess->last_prefill_uid &&
                   sess->last_prefill_us > 0 &&
                   (now_us - sess->last_prefill_us) < 50000LL &&
                   sess->last_prefill_ntok == it->second.n_tokens)
                : (sess->last_prefill_us > 0 &&
                   (now_us - sess->last_prefill_us) < 2000LL &&
                   sess->last_prefill_ntok == it->second.n_tokens);
            if (!same_split_pass && it->second.n_tokens > 0) {
                constexpr int64_t k_max_acc = std::numeric_limits<int64_t>::max();
                if (sess->prefill_tokens_acc > k_max_acc - it->second.n_tokens) {
                    sess->prefill_tokens_acc = k_max_acc;
                } else {
                    sess->prefill_tokens_acc += it->second.n_tokens;
                }
            }
            sess->last_prefill_us   = now_us;
            sess->last_prefill_ntok = it->second.n_tokens;
            sess->last_prefill_uid  = graph->uid;
            new_cap_compute         = (opt_auto_cap_prefill > 0 && sess->prefill_tokens_acc >= opt_auto_cap_prefill);
        }
    }

    // Flush any queued ops from the previous phase before switching DCVS/HMX clock hints
    if (!sess->op_batch->empty() &&
        (new_mem_bound != sess->mem_bound ||
         new_cap_compute != sess->cap_compute ||
         new_graph_has_hmx != sess->graph_has_hmx)) {
        sess->flush_async();
    }

    sess->graph_has_hmx = new_graph_has_hmx;
    sess->mem_bound     = new_mem_bound;
    sess->cap_compute   = new_cap_compute;
    ggml_hex_sync_host_uclamp(sess);

    // Cache only the solved/fused/lowered opnodes, not serialized opbatches.
    // Serialized batch caching breaks down on multi-split graphs and complicates buffer lifetime.
    for (const auto & node : it->second.nodes) {
        if (sess->last_error > HTP_STATUS_OK) {
            break;
        }
        sess->enqueue_op(node);
    }

    if (sess->last_error > HTP_STATUS_OK) {
        return GGML_STATUS_FAILED;
    }

    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_hexagon_synchronize(ggml_backend_t backend) {
    if (!backend || !backend->context) {
        return;
    }
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);

    HEX_VERBOSE("ggml-hex: %s synchronize\n", sess->c_name());

    // Wait until all pending ops complete
    sess->flush_sync();
    if (sess->last_error > HTP_STATUS_OK) {
        GGML_ABORT("ggml-hex: %s synchronize failed : dsp-error %s\n", sess->c_name(), status_to_str(sess->last_error));
    }
}

enum ggml_hexagon_mem_range_type {
    HEXAGON_MEM_RANGE_TYPE_SRC,
    HEXAGON_MEM_RANGE_TYPE_DST,
};

struct ggml_hexagon_mem_range {
    uint64_t pb;
    uint64_t p0;
    uint64_t p1;
    ggml_hexagon_mem_range_type pt;
};

struct ggml_hexagon_mem_ranges {
    std::vector<ggml_hexagon_mem_range> ranges;

    void reset() {
        ranges.clear();
    }

    void add(const ggml_hexagon_mem_range & mr) {
        ranges.push_back(mr);
    }

    bool check(const ggml_hexagon_mem_range & mr) const {
        for (const auto & cmp : ranges) {
            if (mr.pb != cmp.pb) {
                continue;
            }
            if (mr.pt == HEXAGON_MEM_RANGE_TYPE_SRC && cmp.pt == HEXAGON_MEM_RANGE_TYPE_SRC) {
                continue;
            }
            if (mr.p0 < cmp.p1 && mr.p1 > cmp.p0) {
                return false;
            }
        }
        return true;
    }
};

static ggml_hexagon_mem_range ggml_hexagon_mem_range_from_tensor(const ggml_tensor * tensor, ggml_hexagon_mem_range_type pt) {
    const ggml_tensor * base = tensor->view_src ? tensor->view_src : tensor;
    ggml_hexagon_mem_range mr;
    if (tensor->buffer) {
        mr = {
            /*.pb =*/ (uint64_t) tensor->buffer,
            /*.p0 =*/ (uint64_t) tensor->data,
            /*.p1 =*/ (uint64_t) tensor->data + ggml_backend_buft_get_alloc_size(tensor->buffer->buft, tensor),
            /*.pt =*/ pt,
        };
    } else {
        mr = {
            /*.pb =*/ (uint64_t) base,
            /*.p0 =*/ 0,
            /*.p1 =*/ 1024,
            /*.pt =*/ pt,
        };
    }
    return mr;
}

struct node_info {
    ggml_tensor * node;
    htp_opvec<ggml_tensor *, HTP_OP_MAX_FUSED> fused;

    const ggml_tensor * dst() const { return fused.empty() ? node : fused.back(); }

    bool is_empty() const {
        return ggml_op_is_empty(node->op);
    }

    void add_fused(ggml_tensor * t) {
        fused.push_back(t);
    }
};

static void ggml_hexagon_mem_ranges_add_node(ggml_hexagon_mem_ranges & mrs, const node_info & node) {
    if (node.is_empty()) return;

    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (node.node->src[i]) {
            mrs.add(ggml_hexagon_mem_range_from_tensor(node.node->src[i], HEXAGON_MEM_RANGE_TYPE_SRC));
        }
    }
    for (const auto * fused : node.fused) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (fused->src[i]) {
                mrs.add(ggml_hexagon_mem_range_from_tensor(fused->src[i], HEXAGON_MEM_RANGE_TYPE_SRC));
            }
        }
    }
    mrs.add(ggml_hexagon_mem_range_from_tensor(node.dst(), HEXAGON_MEM_RANGE_TYPE_DST));
}

static bool ggml_hexagon_mem_ranges_check_node(const ggml_hexagon_mem_ranges & mrs, const node_info & node) {
    if (node.is_empty()) return true;

    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (node.node->src[i]) {
            if (!mrs.check(ggml_hexagon_mem_range_from_tensor(node.node->src[i], HEXAGON_MEM_RANGE_TYPE_SRC))) {
                return false;
            }
        }
    }
    for (const auto * fused : node.fused) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (fused->src[i]) {
                if (!mrs.check(ggml_hexagon_mem_range_from_tensor(fused->src[i], HEXAGON_MEM_RANGE_TYPE_SRC))) {
                    return false;
                }
            }
        }
    }
    return mrs.check(ggml_hexagon_mem_range_from_tensor(node.dst(), HEXAGON_MEM_RANGE_TYPE_DST));
}

static std::vector<int> ggml_hexagon_graph_optimize_reorder(const std::vector<node_info> & nodes) {
    const int n = nodes.size();

    std::vector<int> res;
    res.reserve(n);

    std::vector<bool> used(n, false);

    ggml_hexagon_mem_ranges mrs;

    // The main goal here is to stack the MUL_MAT ops with the same src1 input.
    // This allows us to reuse dynamically quantized src1 in VTCM.

    for (int i0 = 0; i0 < n; i0++) {
        if (used[i0]) {
            continue;
        }

        const auto & node0 = nodes[i0];

        if (!htp_fusion_can_stack(node0.node)) {
            res.push_back(i0);
            used[i0] = true;
            continue;
        }

        // that many nodes forward to search for stackable nodes that can reuse VTCM
        constexpr int N_FORWARD = 128;

        htp_opvec<int, N_FORWARD> stack;
        stack.push_back(i0);

        mrs.reset();

        for (int i1 = i0 + 1; i1 < i0 + N_FORWARD && i1 < n; i1++) {
            if (used[i1]) {
                continue;
            }

            const auto & node1 = nodes[i1];

            if (htp_fusion_can_stack(node0.node, node1.node) && ggml_hexagon_mem_ranges_check_node(mrs, node1)) {
                stack.push_back(i1);
            } else {
                ggml_hexagon_mem_ranges_add_node(mrs, node1);
            }
        }

        for (int idx : stack) {
            res.push_back(idx);
            used[idx] = true;
        }
    }

    return res;
}

static void ggml_backend_hexagon_graph_optimize(ggml_backend_t backend, ggml_cgraph * gf, ggml_backend_graph_optimize_params * params) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);

    HEX_VERBOSE("ggml-hex: %s graph-optimize n_nodes %d\n", sess->c_name(), gf->n_nodes);

    ggml_hexagon_graph_repack(gf, sess);

    const int n = gf->n_nodes;

    std::vector<node_info> nodes;
    nodes.reserve(gf->n_nodes);

    // Pack nodes for reordering
    for (int i = 0; i < n; i++) {
        node_info node = { gf->nodes[i], {} };

        const int f = htp_fusion_max(gf, i);
        for (int k = 1; k < f; k++) {
            node.add_fused(gf->nodes[++i]);
        }

        nodes.push_back(std::move(node));
    }

    const auto order = ggml_hexagon_graph_optimize_reorder(nodes);

    // unfuse
    {
        int j = 0;
        for (const auto i : order) {
            const auto & node = nodes[i];

            gf->nodes[j++] = node.node;

            for (auto * fused : node.fused) {
                gf->nodes[j++] = fused;
            }
        }
    }

    GGML_UNUSED(params);
}

static uint64_t ggml_hexagon_session_key(const ggml_hexagon_session * sess) {
    return ((uint64_t) (uint32_t) sess->phys_idx << 32) | (uint32_t) sess->virt_idx;
}

static bool ggml_hexagon_cpy_tensor_async_phys(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    auto sess_src = static_cast<ggml_hexagon_session *>(backend_src->context);
    auto sess_dst = static_cast<ggml_hexagon_session *>(backend_dst->context);

    const uint64_t src_key = ggml_hexagon_session_key(sess_src);
    auto & fence_slot = sess_dst->cpy_fence_slots[src_key];
    if (!fence_slot) {
        fence_slot = (volatile uint32_t *) sess_dst->alloc_fence(1);
    }

    uint32_t fence_seq = sess_dst->next_fence_seq();

    HEX_VERBOSE("ggml-hex: %s cpy-tensor-async %s -> %s size %zu : seq 0x%x\n",
                sess_dst->name.c_str(), src->name, dst->name, ggml_nbytes(src), fence_seq);

    ggml_tensor fence_tensor = sess_dst->make_fence_tensor(fence_slot);

    sess_src->enqueue_cpy(src, dst, &fence_tensor, fence_seq);
    sess_dst->enqueue_fence(&fence_tensor, fence_seq, /* wait = */ true);

    sess_dst->add_peer(sess_src);

    return true;
}

static bool ggml_hexagon_cpy_tensor_async_virt(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    auto sess_src = static_cast<ggml_hexagon_session *>(backend_src->context);
    auto sess_dst = static_cast<ggml_hexagon_session *>(backend_dst->context);

    HEX_VERBOSE("ggml-hex: %s cpy-tensor-async %s -> %s size %zu\n",
                sess_dst->name.c_str(), src->name, dst->name, ggml_nbytes(src));

    sess_dst->enqueue_cpy(src, dst);
    sess_dst->add_peer(sess_src);

    return true;
}

static bool ggml_backend_hexagon_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    if (!ggml_backend_is_hexagon(backend_src) || !ggml_backend_is_hexagon(backend_dst)) {
        return false;
    }

    dst->extra = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(src) & ~HTP_TENSOR_FUSEABLE);

    auto sess_src = static_cast<ggml_hexagon_session *>(backend_src->context);
    auto sess_dst = static_cast<ggml_hexagon_session *>(backend_dst->context);

    if (sess_src == sess_dst) {
        HEX_VERBOSE("ggml-hex: %s cpy-tensor-async %s -> %s size %zu\n", sess_dst->name.c_str(), src->name, dst->name, ggml_nbytes(src));
        sess_src->enqueue_cpy(src, dst);
        return true;
    }

    if (sess_src->phys_idx != sess_dst->phys_idx)
        return ggml_hexagon_cpy_tensor_async_phys(backend_src, backend_dst, src, dst);

    return ggml_hexagon_cpy_tensor_async_virt(backend_src, backend_dst, src, dst);
}

static ggml_backend_event_t ggml_backend_hexagon_device_event_new(ggml_backend_dev_t dev) {
    if (!dev || !dev->context) {
        return nullptr;
    }
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    auto sess    = dev_ctx->session();
    if (!sess) {
        return nullptr;
    }

    auto * fence_slot = (volatile uint32_t *) sess->alloc_fence(1);
    if (!fence_slot) {
        GGML_LOG_ERROR("ggml-hex: %s event-new : alloc_fence failed\n", ggml_backend_dev_name(dev));
        return nullptr;
    }

    ggml_hexagon_event * hex_event = new ggml_hexagon_event();
    hex_event->fence_sess   = sess;
    hex_event->sess         = sess;
    hex_event->fence_slot   = fence_slot;
    hex_event->fence_tensor = sess->make_fence_tensor(hex_event->fence_slot);

    HEX_VERBOSE("ggml-hex: %s event-new : event %p fence %p\n", ggml_backend_dev_name(dev), (void *)hex_event, (void *)hex_event->fence_slot);

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ hex_event,
    };
}

static void ggml_hexagon_event_synchronize(ggml_backend_dev_t dev, ggml_hexagon_event * hex_event) {
    if (!hex_event || hex_event->seq == 0 || !hex_event->sess || !hex_event->fence_slot) {
        return;
    }

    HEX_VERBOSE("ggml-hex: %s event-synchronize : event %p seq 0x%x fence %p\n",
                ggml_backend_dev_name(dev), (void *)hex_event, hex_event->seq, (void *)hex_event->fence_slot);

    auto * fence = reinterpret_cast<const volatile std::atomic<uint32_t> *>(hex_event->fence_slot);

    if ((int32_t)(fence[0].load(std::memory_order_relaxed) - hex_event->seq) < 0) {
        hex_event->sess->flush_async();
    }

    // Release host uclamp boost while waiting for DSP fence to save CPU rail power
    ggml_hex_sync_host_uclamp(hex_event->sess, true);

    const int64_t t_wait_start = ggml_time_us();
    const bool    low_power_wait = htp_power_mode_uses_block_wait(opt_power_mode);

    while (true) {
        if ((int32_t)(fence[0].load(std::memory_order_acquire) - hex_event->seq) >= 0) {
            uint32_t status = fence[1].load(std::memory_order_acquire);
            if (status > HTP_STATUS_OK) {
                GGML_ABORT("ggml-hex: %s event-synchronize failed : dsp-error %s\n",
                           hex_event->sess->c_name(), status_to_str(status));
            }
            break;
        }
        const uint32_t sess_err = hex_event->sess->last_error.load(std::memory_order_acquire);
        if (sess_err > HTP_STATUS_OK) {
            GGML_ABORT("ggml-hex: %s event-synchronize aborted : dsp-error %s\n",
                       hex_event->sess->c_name(), status_to_str(sess_err));
        }
        const int64_t elapsed_us = ggml_time_us() - t_wait_start;
        if (elapsed_us > 120 * 1000000LL) {
            GGML_ABORT("ggml-hex: %s event-synchronize timed out after 120 s (seq 0x%x)\n",
                       hex_event->sess->c_name(), hex_event->seq);
        }
        if (low_power_wait || elapsed_us >= 100) {
            const long sleep_us = (elapsed_us >= 5000) ? 500L : ((elapsed_us >= 1000) ? 250L : 100L);
#ifndef _WIN32
            struct timespec req_ts { 0, sleep_us * 1000L };
            nanosleep(&req_ts, nullptr);
#else
            std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
#endif
        } else {
            std::this_thread::yield();
        }
    }
}

static void ggml_backend_hexagon_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    if (!event) {
        return;
    }
    auto * hex_event = static_cast<ggml_hexagon_event *>(event->context);
    if (hex_event) {
        ggml_hexagon_event_synchronize(dev, hex_event);
        HEX_VERBOSE("ggml-hex: %s event-free : event %p\n", ggml_backend_dev_name(dev), (void *)hex_event);
        if (hex_event->fence_sess && hex_event->fence_slot) {
            hex_event->fence_sess->free_fence((void *) hex_event->fence_slot, 1);
        }
        delete hex_event;
    }
    delete event;
}

static void ggml_backend_hexagon_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    if (!event || !event->context) {
        return;
    }
    auto * hex_event = static_cast<ggml_hexagon_event *>(event->context);
    ggml_hexagon_event_synchronize(dev, hex_event);
}

static void ggml_backend_hexagon_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    if (!backend || !backend->context || !event || !event->context) {
        return;
    }
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    auto hex_event = static_cast<ggml_hexagon_event *>(event->context);

    hex_event->sess = sess;
    hex_event->seq  = sess->next_fence_seq();

    sess->enqueue_fence(&hex_event->fence_tensor, hex_event->seq, /* wait = */ false);

    HEX_VERBOSE("ggml-hex: %s event-record : event %p seq 0x%x fence %p\n",
                sess->c_name(), (void *)hex_event, hex_event->seq, (void *)hex_event->fence_slot);
}

static void ggml_backend_hexagon_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    if (!backend || !backend->context || !event || !event->context) {
        return;
    }
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    auto hex_event = static_cast<ggml_hexagon_event *>(event->context);

    if (hex_event->seq == 0 || !hex_event->sess) {
        return;
    }

    HEX_VERBOSE("ggml-hex: %s event-wait : event %p seq 0x%x fence %p\n",
                sess->c_name(), (void *)hex_event, hex_event->seq, (void *)hex_event->fence_slot);

    // same physical NPU runs sequentially in FIFO order
    if (sess->phys_idx == hex_event->sess->phys_idx) {
        if (sess != hex_event->sess) {
            sess->add_peer(hex_event->sess);
        }
        return;
    }

    sess->add_peer(hex_event->sess);
    sess->enqueue_fence(&hex_event->fence_tensor, hex_event->seq, /* wait = */ true);
}

static void ggml_backend_hexagon_set_tensor_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    HEX_VERBOSE("ggml-hex: %s set-tensor-async %s : data %p offset %zu size %zu usage %d\n",
                sess->c_name(), tensor->name, data, offset, size, tensor->buffer ? (int) tensor->buffer->usage : -1);
    ggml_backend_tensor_set(tensor, data, offset, size);
}

static void ggml_backend_hexagon_get_tensor_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    HEX_VERBOSE("ggml-hex: %s get-tensor-async %s : data %p offset %zu size %zu usage %d\n",
                sess->c_name(), tensor->name, data, offset, size, tensor->buffer ? (int) tensor->buffer->usage : -1);
    sess->flush_sync();
    if (sess->last_error > HTP_STATUS_OK) {
        GGML_ABORT("ggml-hex: %s get-tensor-async failed : dsp-error %s\n", sess->c_name(), status_to_str(sess->last_error));
    }
    ggml_backend_tensor_get(tensor, data, offset, size);
}

static void ggml_backend_hexagon_set_tensor_2d_async(ggml_backend_t backend,
                                                     struct ggml_tensor * tensor,
                                                     const void * data,
                                                     size_t offset,
                                                     size_t size,
                                                     size_t n_copies,
                                                     size_t stride_tensor,
                                                     size_t stride_data) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    HEX_VERBOSE("ggml-hex: %s set-tensor-2d-async %s : data %p offset %zu size %zu n_copies %zu stride_tensor %zu stride_data %zu usage %d\n",
                sess->c_name(), tensor->name, data, offset, size, n_copies, stride_tensor, stride_data, tensor->buffer ? (int) tensor->buffer->usage : -1);
    ggml_backend_tensor_set_2d(tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

static void ggml_backend_hexagon_get_tensor_2d_async(ggml_backend_t backend,
                                                     const struct ggml_tensor * tensor,
                                                     void * data,
                                                     size_t offset,
                                                     size_t size,
                                                     size_t n_copies,
                                                     size_t stride_tensor,
                                                     size_t stride_data) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    HEX_VERBOSE("ggml-hex: %s get-tensor-2d-async %s : data %p offset %zu size %zu n_copies %zu stride_tensor %zu stride_data %zu usage %d\n",
                sess->c_name(), tensor->name, data, offset, size, n_copies, stride_tensor, stride_data, tensor->buffer ? (int) tensor->buffer->usage : -1);
    sess->flush_sync();
    if (sess->last_error > HTP_STATUS_OK) {
        GGML_ABORT("ggml-hex: %s get-tensor-2d-async failed : dsp-error %s\n", sess->c_name(), status_to_str(sess->last_error));
    }
    ggml_backend_tensor_get_2d(tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

static struct ggml_backend_i hexagon_backend_i = {
    /* .get_name                = */ ggml_backend_hexagon_name,
    /* .free                    = */ ggml_backend_hexagon_free,
    /* .set_tensor_async        = */ ggml_backend_hexagon_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_hexagon_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_hexagon_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_hexagon_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_hexagon_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_hexagon_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_hexagon_graph_compute,
    /* .event_record            = */ ggml_backend_hexagon_event_record,
    /* .event_wait              = */ ggml_backend_hexagon_event_wait,
    /* .graph_optimize          = */ ggml_backend_hexagon_graph_optimize,
};

static ggml_guid_t ggml_backend_hexagon_guid() {
    static ggml_guid guid = { 0x7b, 0x57, 0xdc, 0xaf, 0xde, 0x12, 0x1d, 0x49,
                              0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11 };
    return &guid;
}

bool ggml_backend_is_hexagon(ggml_backend_t backend) {
    return backend && backend->iface.get_name == ggml_backend_hexagon_name;
}

// device interface

static ggml_backend_t ggml_backend_hexagon_device_init(ggml_backend_dev_t dev, const char * params) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    auto sess    = dev_ctx->session();

    return new ggml_backend{
        /* .guid      = */ ggml_backend_hexagon_guid(),
        /* .interface = */ hexagon_backend_i,
        /* .device    = */ dev,
        /* .context   = */ sess,
    };

    GGML_UNUSED(params);
}

static const char * ggml_backend_hexagon_device_get_name(ggml_backend_dev_t dev) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    return dev_ctx->c_name();

    GGML_UNUSED(dev);
}

static const char * ggml_backend_hexagon_device_get_description(ggml_backend_dev_t dev) {
    return "Hexagon";
    GGML_UNUSED(dev);
}

static void ggml_backend_hexagon_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    *free  = opt_mbuf_total;
    *total = opt_mbuf_total;

    GGML_UNUSED(dev);
}

static enum ggml_backend_dev_type ggml_backend_hexagon_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_GPU;

    GGML_UNUSED(dev);
}

static void ggml_backend_hexagon_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_hexagon_device_get_name(dev);
    props->description = ggml_backend_hexagon_device_get_description(dev);
    props->type        = ggml_backend_hexagon_device_get_type(dev);
    ggml_backend_hexagon_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ true,
        // with host buffers (opt_hostbuf) CPU weights are better read into rpcmem, so keep the default load mode off
        // mmap; otherwise mmap lets CPU weights stay in the page cache and NPU weights be copied once from it instead
        // of being read into a staging buffer first
        /* .mmap_support          = */ !opt_hostbuf,
        /* .fast_async_host_input = */ false,
    };
}

static ggml_backend_buffer_type_t ggml_backend_hexagon_device_get_buffer_type(ggml_backend_dev_t dev) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    return &dev_ctx->buffer_type;
}

static ggml_backend_buffer_type_t ggml_backend_hexagon_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    if (!opt_hostbuf) {
        return NULL;
    }
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    return &dev_ctx->host_buffer_type;
}

// IMPORTANT: supports_op runs before buffer allocation and before tensor data is populated.
// Never check buffer usage, buffer properties, or repacking state (is_tiled) here.
// Support must depend only on static tensor properties (shape, type, strides).
static bool ggml_backend_hexagon_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    if (!dev || !dev->context || !op) {
        return false;
    }
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    auto sess    = dev_ctx->session();

    // reject ops that match the filter
    if (opt_opfilter && std::regex_match(ggml_op_desc(op), *opt_opfilter)) {
        return false;
    }

    // src_scale(op, 1) is an activation quantization hint for quantized-activation backends, ignored for F32/F16 activations
    bool supp = false;
    if (ggml_op_is_empty(op->op) || ggml_is_empty(op)) {
        supp = true;
    } else {
        supp = ggml_backend_hexagon_buffer_type_get_alloc_size(&dev_ctx->buffer_type, op) <= sess->max_vmem;
        for (int i = 0; supp && i < GGML_MAX_SRC; i++) {
            if (op->src[i] && ggml_backend_hexagon_buffer_type_get_alloc_size(&dev_ctx->buffer_type, op->src[i]) > sess->max_vmem) {
                supp = false;
            }
        }
        if (supp) {
            supp = htp_kparams_check(sess, op);
        }
    }

    ggml_hexagon_dump_op_supp(sess->c_name(), op, supp);
    return supp;
}

static bool ggml_backend_hexagon_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);

    bool supp = (buft == &dev_ctx->host_buffer_type) || (buft == &dev_ctx->buffer_type);

    HEX_VERBOSE("ggml-hex: %s device-supports-buft %s %s\n", dev_ctx->c_name(), ggml_backend_buft_name(buft), supp ? "yes" : "no");
    return supp;
}

// large-batch matmuls with host weights (prefill of the layers kept in host memory): see opt_offload_batch
static bool ggml_backend_hexagon_device_offload_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    if (!dev || !op || !op->src[0] || !op->src[1] || opt_offload_batch <= 0 || opt_rt_repack == 0 || op->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * w = op->src[0];
    if (!ggml_is_quantized(w->type) || !htp_is_tiled_weight_tensor(w) || w->ne[2] * w->ne[3] != 1) {
        return false;
    }
    if (ggml_nrows(op->src[1]) < opt_offload_batch) {
        return false;
    }
    // the tiled copy lives in a compute buffer
    if (ggml_backend_buft_get_alloc_size(ggml_backend_dev_buffer_type(dev), w) > opt_mbuf_dyn / 2) {
        return false;
    }
    return true;
}

static const struct ggml_backend_device_i ggml_backend_hexagon_device_i = {
    /* .get_name             = */ ggml_backend_hexagon_device_get_name,
    /* .get_description      = */ ggml_backend_hexagon_device_get_description,
    /* .get_memory           = */ ggml_backend_hexagon_device_get_memory,
    /* .get_type             = */ ggml_backend_hexagon_device_get_type,
    /* .get_props            = */ ggml_backend_hexagon_device_get_props,
    /* .init_backend         = */ ggml_backend_hexagon_device_init,
    /* .get_buffer_type      = */ ggml_backend_hexagon_device_get_buffer_type,
    /* .get_host_buffer_type = */ ggml_backend_hexagon_device_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ NULL,  // ggml_backend_hexagon_device_buffer_from_ptr,
    /* .supports_op          = */ ggml_backend_hexagon_device_supports_op,
    /* .supports_buft        = */ ggml_backend_hexagon_device_supports_buft,
    /* .offload_op           = */ ggml_backend_hexagon_device_offload_op,
    /* .event_new            = */ ggml_backend_hexagon_device_event_new,
    /* .event_free           = */ ggml_backend_hexagon_device_event_free,
    /* .event_synchronize    = */ ggml_backend_hexagon_device_event_synchronize,
};

//** backend registry

ggml_hexagon_registry::ggml_hexagon_registry(ggml_backend_reg_t reg) {
    GGML_LOG_INFO("ggml-hex: Hexagon backend (experimental) : allocating new registry : ndev %zu\n", opt_ndev);

    GGML_LOG_INFO("ggml-hex: Hexagon Arch version v%d, DMA64 %s\n", opt_arch, opt_dma64 ? "enabled" : "disabled");

    // Create devices
    for (size_t i = 0; i < opt_ndev; i++) {
        const auto & cfg = opt_device_configs[i];
        if (cfg.mdev_group.empty()) {
            GGML_LOG_INFO("ggml-hex: device %zu: %s (phys=%d, virt=%d, domain=%s:%d)\n",
                          i, cfg.name.c_str(), cfg.physical_idx, cfg.virtual_idx, cfg.domain_name.c_str(), cfg.domain_id);
        } else {
            std::string peers_str;
            for (const auto & p : cfg.mdev_group) {
                if (!peers_str.empty()) peers_str += ", ";
                peers_str += p.name + " (phys=" + std::to_string(p.physical_idx) + ")";
            }
            GGML_LOG_INFO("ggml-hex: device %zu: %s (phys=%d, virt=%d, domain=%s:%d) [mdev peers: %s]\n",
                          i, cfg.name.c_str(), cfg.physical_idx, cfg.virtual_idx, cfg.domain_name.c_str(), cfg.domain_id, peers_str.c_str());
        }
        devices[i].iface   = ggml_backend_hexagon_device_i;
        devices[i].reg     = reg;
        devices[i].context = new ggml_backend_hexagon_device_context(i, opt_device_configs[i], &devices[i]);
    }

}

ggml_hexagon_registry::~ggml_hexagon_registry() {
    GGML_LOG_INFO("ggml-hex: releasing registry\n");

    // Release devices
    for (size_t i = 0; i < opt_ndev; i++) {
        auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(devices[i].context);
        delete dev_ctx;
    }
}

static const char * ggml_backend_hexagon_reg_get_name(ggml_backend_reg_t reg) {
    return "HTP";
    GGML_UNUSED(reg);
}

static size_t ggml_backend_hexagon_reg_get_device_count(ggml_backend_reg_t reg) {
    return opt_ndev;
    GGML_UNUSED(reg);
}

static ggml_backend_dev_t ggml_backend_hexagon_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    auto hreg = static_cast<ggml_hexagon_registry *>(reg->context);

    if (index >= opt_ndev || !hreg->devices[index].context) {
        return nullptr;
    }

    return &hreg->devices[index];
}

// ** communication context for tensor-split allreduce

static void * ggml_backend_hexagon_comm_init(ggml_backend_t * backends, size_t n_backends) {
    if (n_backends < 2 || n_backends > 4) {
        return nullptr;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (!ggml_backend_is_hexagon(backends[i])) {
            return nullptr;
        }
    }

    for (size_t i = 0; i < n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(backends[i]->context);
        for (size_t j = i + 1; j < n_backends; j++) {
            auto sess_j = static_cast<ggml_hexagon_session *>(backends[j]->context);
            if (sess_i->phys_idx == sess_j->phys_idx) {
                return nullptr;
            }
        }
    }

    auto * ctx = new ggml_backend_hexagon_comm_context();
    ctx->backends.assign(backends, backends + n_backends);
    ctx->n_backends = n_backends;

    for (size_t i = 0; i < n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(backends[i]->context);
        ctx->fence_slots[i]   = (volatile uint32_t *) sess_i->alloc_fence(1);
        ctx->fence_tensors[i] = sess_i->make_fence_tensor(ctx->fence_slots[i]);
    }

    return ctx;
}

static void ggml_backend_hexagon_comm_free(void * comm_ctx_v) {
    if (!comm_ctx_v) return;
    auto * ctx = static_cast<ggml_backend_hexagon_comm_context *>(comm_ctx_v);
    for (size_t i = 0; i < ctx->n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(ctx->backends[i]->context);
        sess_i->free_fence((void *) ctx->fence_slots[i], 1);
    }
    delete ctx;
}

static bool ggml_backend_hexagon_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (opt_ar_select == 0 || !comm_ctx_v) return false;
    auto * comm_ctx = static_cast<ggml_backend_hexagon_comm_context *>(comm_ctx_v);
    const size_t n_backends = comm_ctx->n_backends;

    if (n_backends < 2 || n_backends > 4) return false;

    for (size_t i = 0; i < n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(comm_ctx->backends[i]->context);
        for (size_t j = i + 1; j < n_backends; j++) {
            auto sess_j = static_cast<ggml_hexagon_session *>(comm_ctx->backends[j]->context);
            if (sess_i->phys_idx == sess_j->phys_idx) {
                return false;
            }
        }
    }

    for (size_t i = 0; i < n_backends; i++) {
        if (!tensors[i] || !tensors[i]->buffer || !ggml_backend_buffer_is_hexagon(tensors[i]->buffer)) {
            return false;
        }
        if (tensors[i]->type != tensors[0]->type) {
            return false;
        }
        if (!ggml_is_contiguous(tensors[i])) {
            return false;
        }
        if (ggml_nelements(tensors[i]) != ggml_nelements(tensors[0])) {
            return false;
        }
    }

    if (tensors[0]->type != GGML_TYPE_F16 && tensors[0]->type != GGML_TYPE_F32) {
        return false;
    }

    for (size_t r = 0; r < n_backends; r++) {
        auto sess = static_cast<ggml_hexagon_session *>(comm_ctx->backends[r]->context);
        if (!htp_kparams_check<htp_kparams_solve_allreduce>(sess, tensors[r], (uint32_t) r, (uint32_t) n_backends, false, false, false)) {
            return false;
        }
    }

    uint32_t max_seq = static_cast<ggml_hexagon_session *>(comm_ctx->backends[0]->context)->fence_seq;
    for (size_t i = 1; i < n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(comm_ctx->backends[i]->context);
        if ((int32_t)(sess_i->fence_seq - max_seq) > 0) {
            max_seq = sess_i->fence_seq;
        }
    }
    if (++max_seq == 0) max_seq = 1;
    uint32_t fence_seq_entry = max_seq;
    if (++max_seq == 0) max_seq = 1;
    uint32_t fence_seq_exit  = max_seq;

    for (size_t i = 0; i < n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(comm_ctx->backends[i]->context);
        sess_i->fence_seq = max_seq;
    }

    std::vector<const ggml_tensor *> data_tensors(n_backends);
    std::vector<const ggml_tensor *> sync_tensors(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        data_tensors[i] = tensors[i];
        sync_tensors[i] = &comm_ctx->fence_tensors[i];
    }

    for (size_t r = 0; r < n_backends; r++) {
        auto sess = static_cast<ggml_hexagon_session *>(comm_ctx->backends[r]->context);
        sess->enqueue_allreduce(tensors[r], data_tensors, sync_tensors, (uint32_t) r, (uint32_t) n_backends, fence_seq_entry, fence_seq_exit);
        for (size_t j = 0; j < n_backends; j++) {
            if (r != j) {
                sess->add_peer(static_cast<ggml_hexagon_session *>(comm_ctx->backends[j]->context));
            }
        }
    }

    return true;
}

static ggml_backend_buffer_type_t ggml_backend_hexagon_split_buffer_type(int main_device, const float * tensor_split) {
    GGML_UNUSED(tensor_split);
    auto reg = ggml_backend_hexagon_reg();
    auto dev = ggml_backend_reg_dev_get(reg, main_device);
    if (!dev) {
        dev = ggml_backend_reg_dev_get(reg, 0);
    }
    if (!dev) return nullptr;
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    return &dev_ctx->buffer_type;
}

// the rows that ggml_backend_hexagon_set_rows writes are multiples of this, 0 if the tensor cannot be written in parts
static int64_t ggml_backend_hexagon_set_rows_align(const ggml_tensor * tensor) {
    return (ggml_hexagon_tensor_get_flags(tensor) & HTP_TENSOR_TILED) ? 32 : 0;
}

// several threads can write different rows of a weight at once, the caller synchronizes the backend first
static void ggml_backend_hexagon_set_rows(ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(htp_repack_tensor_tiled_rows(tensor, data, offset, size));
}

static void * ggml_backend_hexagon_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_set_rows_align") == 0) {
        return (void *) ggml_backend_hexagon_set_rows_align;
    }
    if (strcmp(name, "ggml_backend_set_rows") == 0) {
        return (void *) ggml_backend_hexagon_set_rows;
    }
    if (strcmp(name, "ggml_backend_split_buffer_type") == 0) {
        return (void *) ggml_backend_hexagon_split_buffer_type;
    }
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *) ggml_backend_hexagon_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *) ggml_backend_hexagon_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *) ggml_backend_hexagon_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_hexagon_rpcmem_bytes") == 0) {
        return (void *) ggml_backend_hexagon_rpcmem_bytes;
    }
    return NULL;
}

template<typename T> std::vector<T> str_to_vec(const char* str) {
    std::stringstream ss(str);
    std::vector<T> v;
    std::string    t;

    while (std::getline(ss, t, ',')) {
        v.push_back(std::stoul(t, nullptr, 0));
    }

    return v;
}

template<typename T, int BASE=10> std::string vec_to_str(std::vector<T> v) {
    std::stringstream ss;
    ss << std::setbase(BASE) << std::showbase;
    for (auto i : v) { ss << i << ','; }
    auto str = ss.str();
    if (!str.empty()) {
        str.pop_back(); // drop last comma
    }
    return str;
}

static void ggml_hexagon_resolve_device_domain(ggml_hexagon_device_config & cfg, bool discovery_supported, const std::unordered_map<int, fastrpc_domain> & cdsp_map) {
    if (discovery_supported) {
        auto it = cdsp_map.find(cfg.physical_idx);
        if (it != cdsp_map.end()) {
            cfg.domain_id   = it->second.id;
            cfg.domain_name = it->second.name;
        } else {
            GGML_LOG_ERROR("ggml-hex: physical CDSP core %d not found on device (%zu CDSP core(s) available)\n",
                           cfg.physical_idx, cdsp_map.size());
            cfg.domain_id   = -1;
            cfg.domain_name = "";
        }
    } else {
        switch (cfg.physical_idx) {
            case 0:
                cfg.domain_id   = 3;
                cfg.domain_name = CDSP_DOMAIN_NAME;
                break;
            case 1:
                cfg.domain_id   = 4;
                cfg.domain_name = "cdsp1";
                break;
            default:
                GGML_LOG_ERROR("ggml-hex: physical CDSP core %d not supported without dynamic discovery\n",
                               cfg.physical_idx);
                cfg.domain_id   = -1;
                cfg.domain_name = "";
                break;
        }
    }
    for (auto & sub_cfg : cfg.mdev_group) {
        ggml_hexagon_resolve_device_domain(sub_cfg, discovery_supported, cdsp_map);
    }
}

// Enumerate NPU (aka CDSP) domains via FASTRPC_GET_DOMAINS if supported,
// and populate domain_id and domain_name for all configured devices.
static void ggml_hexagon_discover_devices() {
    std::unordered_map<int, fastrpc_domain> cdsp_map;
    bool discovery_supported = false;

    system_req_payload domain_info = {};
    domain_info.id              = FASTRPC_GET_DOMAINS;
    domain_info.sys.domains     = nullptr;
    domain_info.sys.max_domains = 0;
    domain_info.sys.flags       = DOMAINS_LIST_FLAGS_SET_TYPE(0, FASTRPC_NSP);

    int err = remote_system_request(&domain_info);
    if (err == AEE_SUCCESS && domain_info.sys.num_domains > 0) {
        std::vector<fastrpc_domain> domains(domain_info.sys.num_domains);
        domain_info.sys.domains     = domains.data();
        domain_info.sys.max_domains = (int) domains.size();

        err = remote_system_request(&domain_info);
        if (err == AEE_SUCCESS) {
            discovery_supported = true;
            const int n_domains = std::min(domain_info.sys.num_domains, (int) domains.size());
            for (int i = 0; i < n_domains; i++) {
                HEX_VERBOSE("ggml-hex: FASTRPC_GET_DOMAINS[%d]: type %d id %d name '%s' status %d instance-id %d\n",
                            i, (int) domains[i].type, domains[i].id, domains[i].name, domains[i].status, domains[i].instance_id);
                if (domains[i].type != FASTRPC_NSP) {
                    GGML_LOG_DEBUG("ggml-hex:   skipping non-CDSP domain (type=%d)\n", (int) domains[i].type);
                    continue;
                }
                if (!domains[i].status) {
                    GGML_LOG_WARN("ggml-hex:   skipping CDSP domain id=%d (status=down)\n", domains[i].id);
                    continue;
                }
                cdsp_map[domains[i].instance_id] = domains[i];
                GGML_LOG_INFO("ggml-hex: using CDSP domain: instance-id %d id %d name '%s'\n",
                              domains[i].instance_id, domains[i].id, domains[i].name);
            }
        } else {
            HEX_VERBOSE("ggml-hex: FASTRPC_GET_DOMAINS fetch failed (0x%x), using static CDSP domains\n", (unsigned) err);
        }
    } else if (err != AEE_SUCCESS) {
        HEX_VERBOSE("ggml-hex: FASTRPC_GET_DOMAINS query failed (0x%x), using static CDSP domains\n", (unsigned) err);
    }

    // Populate domain IDs and names for all configured devices
    for (size_t i = 0; i < opt_ndev; i++) {
        ggml_hexagon_resolve_device_domain(opt_device_configs[i], discovery_supported, cdsp_map);
    }
}

static void ggml_hexagon_init(ggml_backend_reg * reg) {
    // Basic sanity checks to make sure definitions match
    static_assert((unsigned int) HTP_TYPE_Q4_0 == (unsigned int) GGML_TYPE_Q4_0,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q4_1 == (unsigned int) GGML_TYPE_Q4_1,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q5_0 == (unsigned int) GGML_TYPE_Q5_0,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q5_1 == (unsigned int) GGML_TYPE_Q5_1,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q8_0 == (unsigned int) GGML_TYPE_Q8_0,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_MXFP4 == (unsigned int) GGML_TYPE_MXFP4,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_NVFP4 == (unsigned int) GGML_TYPE_NVFP4,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_IQ2_XXS == (unsigned int) GGML_TYPE_IQ2_XXS,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_IQ4_XS == (unsigned int) GGML_TYPE_IQ4_XS,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_IQ4_NL == (unsigned int) GGML_TYPE_IQ4_NL,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_IQ2_XXS == (unsigned int) GGML_TYPE_IQ2_XXS,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_IQ2_XS == (unsigned int) GGML_TYPE_IQ2_XS,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_IQ3_XXS == (unsigned int) GGML_TYPE_IQ3_XXS,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_IQ1_S == (unsigned int) GGML_TYPE_IQ1_S,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_IQ3_S == (unsigned int) GGML_TYPE_IQ3_S,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q4_K == (unsigned int) GGML_TYPE_Q4_K,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q5_K == (unsigned int) GGML_TYPE_Q5_K,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q6_K == (unsigned int) GGML_TYPE_Q6_K,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q3_K == (unsigned int) GGML_TYPE_Q3_K,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q2_K == (unsigned int) GGML_TYPE_Q2_K,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q1_0 == (unsigned int) GGML_TYPE_Q1_0,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q2_0 == (unsigned int) GGML_TYPE_Q2_0,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_TQ1_0 == (unsigned int) GGML_TYPE_TQ1_0,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_TQ2_0 == (unsigned int) GGML_TYPE_TQ2_0,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_PTQ1_0 == (unsigned int) GGML_TYPE_PTQ1_0,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_F8_E4M3 == (unsigned int) GGML_TYPE_F8_E4M3,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_BF16 == (unsigned int) GGML_TYPE_BF16,
                  "please update hexagon_type to match ggml_type");

    const char * str_verbose  = getenv("GGML_HEXAGON_VERBOSE");
    const char * str_opbatch  = getenv("GGML_HEXAGON_OPBATCH");
    const char * str_opqueue  = getenv("GGML_HEXAGON_OPQUEUE");
    const char * str_oppoll   = getenv("GGML_HEXAGON_OPPOLL");
    const char * str_opfusion = getenv("GGML_HEXAGON_OPFUSION");
    const char * str_oplower  = getenv("GGML_HEXAGON_OPLOWER");
    const char * str_rt_repack = getenv("GGML_HEXAGON_RT_REPACK");
    const char * str_opfilter = getenv("GGML_HEXAGON_OPFILTER");
    const char * str_profile  = getenv("GGML_HEXAGON_PROFILE");
    const char * str_etm      = getenv("GGML_HEXAGON_ETM");
    const char * str_nhvx     = getenv("GGML_HEXAGON_NHVX");
    const char * str_nhmx     = getenv("GGML_HEXAGON_NHMX");
    const char * str_vtcm_size = getenv("GGML_HEXAGON_VTCM_SIZE");
    const char * str_mm_hmx_min_nrows = getenv("GGML_HEXAGON_MM_HMX_MIN_NROWS");
    const char * str_graph_cache = getenv("GGML_HEXAGON_GRAPH_CACHE");
    const char * str_mm_select = getenv("GGML_HEXAGON_MM_SELECT");
    const char * str_mm_fwht   = getenv("GGML_HEXAGON_MM_FWHT");
    const char * str_fa_select = getenv("GGML_HEXAGON_FA_SELECT");
    const char * str_fa_split  = getenv("GGML_HEXAGON_FA_SPLIT");
    const char * str_li_select = getenv("GGML_HEXAGON_LI_SELECT");
    const char * str_gdn_select = getenv("GGML_HEXAGON_GDN_SELECT");
    const char * str_ssm_select = getenv("GGML_HEXAGON_SSM_SELECT");
    const char * str_ar_select = getenv("GGML_HEXAGON_AR_SELECT");
    const char * str_ar_scatter = getenv("GGML_HEXAGON_AR_SCATTER");
    const char * str_ndev     = getenv("GGML_HEXAGON_NDEV");
    const char * str_arch     = getenv("GGML_HEXAGON_ARCH");
    const char * str_vmem     = getenv("GGML_HEXAGON_VMEM");
    const char * str_mbuf     = getenv("GGML_HEXAGON_MBUF");
    const char * str_optrace  = getenv("GGML_HEXAGON_OPTRACE");
    const char * str_hostbuf  = getenv("GGML_HEXAGON_HOSTBUF");
    const char * str_dma64    = getenv("GGML_HEXAGON_DMA64");
    const char * str_power_mode = getenv("GGML_HEXAGON_POWER_MODE");
    const char * str_offload  = getenv("GGML_HEXAGON_OFFLOAD");
    const char * str_uclamp   = getenv("GGML_HEXAGON_HOST_UCLAMP");
    const char * str_auto_cap = getenv("GGML_HEXAGON_AUTO_CAP_PREFILL");
    const char * str_rpc_qos  = getenv("GGML_HEXAGON_FASTRPC_QOS");
    const char * str_clk_file = getenv("GGML_HEXAGON_CLK_FILE");
    const char * str_dec_core = getenv("GGML_HEXAGON_DECODE_CORE");
    const char * str_dec_bus  = getenv("GGML_HEXAGON_DECODE_BUS");
    const char * str_pre_bus  = getenv("GGML_HEXAGON_PREFILL_BUS");
    const char * str_dec_prot = getenv("GGML_HEXAGON_DECODE_PROT_BUS");
    const char * str_dec_ddrp = getenv("GGML_HEXAGON_DECODE_DDR_PERF");
    const char * str_hmx_gate = getenv("GGML_HEXAGON_HMX_GATE");
    const char * str_bus_perf = getenv("GGML_HEXAGON_BUS_PERF_MODE");
    const char * str_cor_perf = getenv("GGML_HEXAGON_CORE_PERF_MODE");
    const char * str_lpm_mode = getenv("GGML_HEXAGON_LPM");
    const char * str_mb_maxt  = getenv("GGML_HEXAGON_MEM_BOUND_MAX_TOKENS");

    // Init Arch first since it affects other defaults
    int hw_arch = 0;
    int arch_err = htpdrv_get_arch(CDSP_DOMAIN_ID, &hw_arch);
    if (!str_arch) {
        if (arch_err != 0) {
            GGML_LOG_ERROR("ggml-hex: failed to query HTP version (err %d) defaulting to v73\n", arch_err);
            opt_arch = 73;
        } else {
            opt_arch = hw_arch;
            if (opt_arch < 73) {
                GGML_LOG_WARN("ggml-hex: Hexagon arch v%d is under supported range, capping at v73\n", opt_arch);
                opt_arch = 73;
            } else if (opt_arch > 85) {
                GGML_LOG_WARN("ggml-hex: Hexagon arch v%d is over supported range, capping at v85\n", opt_arch);
                opt_arch = 85;
            }
        }
    } else {
        if (str_arch[0] == 'v' || str_arch[0] == 'V') {
            str_arch++;
        }
        opt_arch = strtoul(str_arch, NULL, 0);
    }
    if (arch_err != 0) {
        hw_arch = opt_arch;
    }

    size_t MiB = 1024 * 1024;

    // Update vmem default
    opt_vmem  = opt_arch >= 75 ? HTP_OP_MAX_VMEM_DEFAULT : 3000 * MiB;
    opt_dma64 = opt_arch > 79 && (!str_dma64 || atoi(str_dma64) != 0);

    if (str_offload) {
        opt_offload_batch = atoi(str_offload);
    }

    auto RE_ICASE = std::regex_constants::icase;

    if (str_power_mode) {
        int m = htp_power_mode_from_str(str_power_mode);
        if (m < 0) {
            GGML_LOG_WARN("ggml-hex: unknown GGML_HEXAGON_POWER_MODE '%s', falling back to 'burst'\n", str_power_mode);
        } else {
            opt_power_mode = m;
        }
    }

    const bool block_wait_mode = htp_power_mode_uses_block_wait(opt_power_mode);

    opt_opfilter  = str_opfilter ? new std::regex(str_opfilter, RE_ICASE) : NULL;
    opt_verbose   = str_verbose  ? atoi(str_verbose)                      : 0;
    if (str_opbatch) {
        unsigned long v = strtoul(str_opbatch, NULL, 0);
        opt_opbatch = (v < 1UL) ? 1 : (v > 65536UL ? 65536 : (int) v);
    }
    if (str_opqueue) {
        unsigned long v = strtoul(str_opqueue, NULL, 0);
        opt_opqueue = (v < 1UL) ? 1 : (v > 256UL ? 256 : (int) v);
    }
    if (str_optrace) {
        unsigned long v = strtoul(str_optrace, NULL, 0);
        opt_optrace = (v > (unsigned long) INT32_MAX) ? INT32_MAX : (int) v;
    } else {
        uint64_t def_trace = (uint64_t) opt_opbatch * (uint64_t) HTP_TRACE_MAX_EVENTS + 131072ULL;
        opt_optrace = (def_trace > (uint64_t) INT32_MAX) ? INT32_MAX : (int) def_trace;
    }
    // Avoid host spin-poll and big-core uclamp boost in adaptive/balanced/low-power modes to save CPU power.
    opt_oppoll      = str_oppoll ? atoi(str_oppoll) : ((block_wait_mode || !htpdrv_has_read_noblock()) ? 0 : -1);
    opt_host_uclamp = str_uclamp ? atoi(str_uclamp) :
        (opt_power_mode == HTP_POWER_MODE_BURST_PINNED ? 1 :
         (opt_power_mode == HTP_POWER_MODE_BURST || opt_power_mode == HTP_POWER_MODE_HIGH_PERFORMANCE ? -1 : 0));
    opt_fastrpc_qos = str_rpc_qos ? std::clamp(atoi(str_rpc_qos), 0, 2) : -1;
    opt_auto_cap_prefill = str_auto_cap ? std::max(0, atoi(str_auto_cap)) : opt_auto_cap_prefill;
    opt_decode_core = htp_vcorner_from_str(str_dec_core);
    opt_decode_bus  = htp_vcorner_from_str(str_dec_bus);
    opt_prefill_bus = htp_vcorner_from_str(str_pre_bus);
    if (str_dec_prot) opt_decode_prot_bus = (atoi(str_dec_prot) != 0) ? 2u : 1u;
    if (str_dec_ddrp) opt_decode_ddr_perf = (atoi(str_dec_ddrp) != 0) ? 2u : 1u;
    if (str_hmx_gate) opt_hmx_gate        = (atoi(str_hmx_gate) != 0) ? 2u : 1u;
    if (str_bus_perf) {
#if defined(_MSC_VER)
        if (_stricmp(str_bus_perf, "low") == 0) opt_bus_perf_mode = 1u;
        else if (_stricmp(str_bus_perf, "d1") == 0) opt_bus_perf_mode = 2u;
        else if (_stricmp(str_bus_perf, "d2") == 0) opt_bus_perf_mode = 3u;
#else
        if (strcasecmp(str_bus_perf, "low") == 0) opt_bus_perf_mode = 1u;
        else if (strcasecmp(str_bus_perf, "d1") == 0) opt_bus_perf_mode = 2u;
        else if (strcasecmp(str_bus_perf, "d2") == 0) opt_bus_perf_mode = 3u;
#endif
    }
    if (str_cor_perf) {
#if defined(_MSC_VER)
        if (_stricmp(str_cor_perf, "low") == 0) opt_core_perf_mode = 1u;
#else
        if (strcasecmp(str_cor_perf, "low") == 0) opt_core_perf_mode = 1u;
#endif
    }
    if (str_lpm_mode) {
        int lm = atoi(str_lpm_mode);
        if (lm == 2) opt_lpm_mode = 1u;
        else if (lm >= 3 || lm == 0) opt_lpm_mode = (lm == 0) ? 2u : 1u;
    }
    if (str_mb_maxt && atoi(str_mb_maxt) >= 1) opt_mem_bound_max_tokens = atoi(str_mb_maxt);
#ifndef _WIN32
    if (str_clk_file && str_clk_file[0] != '\0') {
        opt_clk_fd = open(str_clk_file, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    }
#endif
    opt_opfusion  = str_opfusion ? atoi(str_opfusion)                     : opt_opfusion;
    opt_oplower   = str_oplower  ? (atoi(str_oplower) != 0 ? 1 : 0)       : opt_oplower;
    opt_rt_repack = str_rt_repack ? atoi(str_rt_repack)                   : opt_rt_repack;
    opt_profile   = str_profile  ? std::clamp(atoi(str_profile), 0, 3)    : 0;
    opt_etm       = str_etm      ? atoi(str_etm)                          : 0;
    opt_nhvx      = str_nhvx     ? strtoul(str_nhvx, NULL, 0)             : opt_nhvx;
    opt_nhmx      = str_nhmx     ? std::max(0, atoi(str_nhmx))            : opt_nhmx;
    opt_vtcm_size = str_vtcm_size ? parse_size(str_vtcm_size)             : opt_vtcm_size;
    opt_mm_hmx_min_nrows = str_mm_hmx_min_nrows ? std::max(0, atoi(str_mm_hmx_min_nrows)) : opt_mm_hmx_min_nrows;
    opt_graph_cache = str_graph_cache ? std::max(0, atoi(str_graph_cache)) : opt_graph_cache;
    opt_mm_select = str_mm_select ? atoi(str_mm_select)                   : opt_mm_select;
    opt_mm_fwht   = str_mm_fwht   ? atoi(str_mm_fwht)                     : opt_mm_fwht;
    opt_fa_select = str_fa_select ? atoi(str_fa_select)                   : opt_fa_select;
    opt_fa_split  = str_fa_split  ? atoi(str_fa_split)                   : opt_fa_split;
    opt_li_select = str_li_select ? atoi(str_li_select)                   : opt_li_select;
    opt_gdn_select    = str_gdn_select    ? atoi(str_gdn_select)          : opt_gdn_select;
    opt_ssm_select    = str_ssm_select    ? atoi(str_ssm_select)          : opt_ssm_select;
    opt_ar_select     = str_ar_select     ? atoi(str_ar_select)           : opt_ar_select;
    opt_ar_scatter    = str_ar_scatter    ? atoi(str_ar_scatter)          : opt_ar_scatter;

    if (str_mbuf) {
        const char * p = str_mbuf;
        for (int idx = 0; idx < 3 && p && *p; idx++) {
            while (*p == ' ') p++;
            const char * comma = strchr(p, ',');
            size_t len = comma ? (size_t)(comma - p) : strlen(p);
            while (len > 0 && p[len - 1] == ' ') len--;
            if (len > 0) {
                std::string token(p, len);
                if (idx == 0) opt_mbuf_dyn    = parse_size(token.c_str());
                if (idx == 1) opt_mbuf_static = parse_size(token.c_str());
                if (idx == 2) opt_mbuf_total  = parse_size(token.c_str());
            }
            if (!comma) break;
            p = comma + 1;
        }
    }
    opt_vmem    = str_vmem    ? parse_size(str_vmem)   : opt_vmem;
    opt_hostbuf = str_hostbuf ? atoi(str_hostbuf) != 0 : ggml_hexagon_mem_available() >= (size_t) 3 << 30;

    // Parse device configuration
    const char * str_devices  = getenv("GGML_HEXAGON_DEVICES");
    if (!str_devices && str_ndev && str_ndev[0] != '\0') {
        GGML_LOG_WARN("DEPRECATED: GGML_HEXAGON_NDEV is deprecated. use GGML_HEXAGON_DEVICES instead\n");
        str_devices = str_ndev;
    }

    if (str_devices && str_devices[0] != '\0') {
        bool is_single_number = true;
        for (int i = 0; str_devices[i] != '\0'; i++) {
            if (!isdigit((unsigned char)str_devices[i])) {
                is_single_number = false;
                break;
            }
        }
        if (is_single_number) {
            int n = atoi(str_devices);
            if (n < 1) n = 1;
            if (n > GGML_HEXAGON_MAX_SESSIONS) n = GGML_HEXAGON_MAX_SESSIONS;
            opt_ndev = n;
            for (size_t i = 0; i < opt_ndev; i++) {
                opt_device_configs[i].physical_idx = 0;
                opt_device_configs[i].virtual_idx  = (int)i;
                opt_device_configs[i].name         = "HTP" + std::to_string(i);
                opt_device_configs[i].mdev_group.clear();
            }
        } else {
            std::string s_devices(str_devices);
            std::vector<std::string> items;
            std::string curr_item;
            int bracket_depth = 0;
            for (char ch : s_devices) {
                if (ch == '[') {
                    bracket_depth++;
                    curr_item += ch;
                } else if (ch == ']') {
                    if (bracket_depth > 0) bracket_depth--;
                    curr_item += ch;
                } else if (ch == ',' && bracket_depth == 0) {
                    size_t s = curr_item.find_first_not_of(" \t\r\n");
                    size_t e = curr_item.find_last_not_of(" \t\r\n");
                    if (s != std::string::npos) {
                        items.push_back(curr_item.substr(s, e - s + 1));
                    }
                    curr_item.clear();
                } else {
                    curr_item += ch;
                }
            }
            size_t s = curr_item.find_first_not_of(" \t\r\n");
            size_t e = curr_item.find_last_not_of(" \t\r\n");
            if (s != std::string::npos) {
                items.push_back(curr_item.substr(s, e - s + 1));
            }

            opt_ndev = 0;
            for (const auto & item : items) {
                size_t b_open  = item.find('[');
                size_t b_close = item.rfind(']');

                if (b_open != std::string::npos && b_close != std::string::npos && b_close > b_open) {
                    // Grouped / composite syntax: Name[phys_spec:virt] or Name[phys_spec]
                    std::string dev_name = item.substr(0, b_open);
                    std::string content  = item.substr(b_open + 1, b_close - b_open - 1);

                    int virt = 0;
                    std::string phys_spec = content;
                    size_t colon_pos = content.find(':');
                    if (colon_pos != std::string::npos) {
                        phys_spec = content.substr(0, colon_pos);
                        try {
                            virt = std::stoi(content.substr(colon_pos + 1));
                        } catch (...) {
                            virt = 0;
                        }
                    } else {
                        size_t dev_colon = dev_name.find(':');
                        if (dev_colon != std::string::npos) {
                            try {
                                virt = std::stoi(dev_name.substr(dev_colon + 1));
                            } catch (...) {
                                virt = 0;
                            }
                        }
                    }

                    // Parse physical indices from phys_spec (e.g. 0-1, 0,1, 0-3, etc.)
                    std::vector<int> phys_list;
                    std::stringstream pss(phys_spec);
                    std::string p_part;
                    while (std::getline(pss, p_part, ',')) {
                        size_t ps = p_part.find_first_not_of(" \t\r\n");
                        size_t pe = p_part.find_last_not_of(" \t\r\n");
                        if (ps == std::string::npos) continue;
                        p_part = p_part.substr(ps, pe - ps + 1);

                        size_t dash_pos = p_part.find('-');
                        if (dash_pos != std::string::npos) {
                            try {
                                int p_start = std::stoi(p_part.substr(0, dash_pos));
                                int p_end   = std::stoi(p_part.substr(dash_pos + 1));
                                for (int p = p_start; p <= p_end; p++) {
                                    if (std::find(phys_list.begin(), phys_list.end(), p) == phys_list.end()) {
                                        phys_list.push_back(p);
                                    }
                                }
                            } catch (...) {
                                GGML_LOG_WARN("ggml-hex: failed to parse physical range in '%s'\n", p_part.c_str());
                            }
                        } else {
                            try {
                                int p = std::stoi(p_part);
                                if (std::find(phys_list.begin(), phys_list.end(), p) == phys_list.end()) {
                                    phys_list.push_back(p);
                                }
                            } catch (...) {
                                GGML_LOG_WARN("ggml-hex: failed to parse physical index in '%s'\n", p_part.c_str());
                            }
                        }
                    }

                    if (phys_list.empty()) {
                        phys_list.push_back(0);
                    }

                    if (opt_ndev < GGML_HEXAGON_MAX_SESSIONS) {
                        auto & cfg = opt_device_configs[opt_ndev];
                        cfg.name         = dev_name;
                        cfg.physical_idx = phys_list[0];
                        cfg.virtual_idx  = virt;
                        cfg.mdev_group.clear();

                        for (size_t k = 1; k < phys_list.size(); k++) {
                            ggml_hexagon_device_config sub_cfg;
                            sub_cfg.physical_idx = phys_list[k];
                            sub_cfg.virtual_idx  = virt;
                            sub_cfg.name         = "HTP" + std::to_string(phys_list[k]) + ":" + std::to_string(virt);
                            cfg.mdev_group.push_back(sub_cfg);
                        }
                        opt_ndev++;
                    } else {
                        GGML_LOG_WARN("ggml-hex: max sessions limit reached (%d), ignoring device %s\n", GGML_HEXAGON_MAX_SESSIONS, item.c_str());
                    }
                } else if (item.rfind("HTP", 0) == 0) {
                    std::string rest = item.substr(3);
                    size_t colon_pos = rest.find(':');
                    int phys = 0;
                    int virt = 0;
                    try {
                        if (colon_pos == std::string::npos) {
                            phys = std::stoi(rest);
                            virt = 0;
                        } else {
                            phys = std::stoi(rest.substr(0, colon_pos));
                            virt = std::stoi(rest.substr(colon_pos + 1));
                        }
                    } catch (...) {
                        GGML_LOG_WARN("ggml-hex: failed to parse device index in '%s'\n", item.c_str());
                        continue;
                    }

                    if (opt_ndev < GGML_HEXAGON_MAX_SESSIONS) {
                        opt_device_configs[opt_ndev].physical_idx = phys;
                        opt_device_configs[opt_ndev].virtual_idx  = virt;
                        opt_device_configs[opt_ndev].name         = colon_pos == std::string::npos
                            ? "HTP" + std::to_string(phys)
                            : "HTP" + std::to_string(phys) + ":" + std::to_string(virt);
                        opt_device_configs[opt_ndev].mdev_group.clear();
                        opt_ndev++;
                    } else {
                        GGML_LOG_WARN("ggml-hex: max sessions limit reached (%d), ignoring device %s\n", GGML_HEXAGON_MAX_SESSIONS, item.c_str());
                    }
                } else {
                    GGML_LOG_WARN("ggml-hex: invalid device name format '%s', must start with HTP\n", item.c_str());
                }
            }
        }
    } else {
        opt_ndev = 1;
        opt_device_configs[0].physical_idx = 0;
        opt_device_configs[0].virtual_idx  = 0;
        opt_device_configs[0].name         = "HTP0";
        opt_device_configs[0].mdev_group.clear();
    }

#if defined(__ANDROID__)
    if (opt_arch < 75) {
        opt_ndev = 1;
        GGML_LOG_WARN("ggml-hex: forcing ndev to 1 for SoCs archs lower than v75.\n");
    }
#endif

    // Resolve domain info for all configured devices
    ggml_hexagon_discover_devices();

    size_t total_sessions = opt_ndev;
    for (size_t i = 0; i < opt_ndev; i++) {
        total_sessions += opt_device_configs[i].mdev_group.size();
    }
    if (!str_fa_select && hw_arch == 73 && total_sessions > 1) {
        opt_fa_select = 2;
        GGML_LOG_INFO("ggml-hex: defaulting FA_SELECT=2 on multi-session v73 hardware\n");
    }

    if (str_profile) {
        opt_pmu_evt = [&]() -> std::vector<uint32_t> {
            auto v  = str_to_vec<uint32_t>(str_profile);
            switch (v.size()) {
                case 1:  opt_profile = v[0]; return opt_pmu_evt; // mode with default pmu events
                case 8:  opt_profile = 2;    return v;           // mode with custom  pmu events
                default: opt_profile = 0;    return {};          // garbage input
            }}();
        if (opt_profile == 1) opt_pmu_evt = {};
        GGML_LOG_INFO("ggml-hex: Profiling mode %u : pmu-evt [ %s ]\n", opt_profile,
                vec_to_str<uint32_t, 16>(opt_pmu_evt).c_str());
    }

    reg->context = new ggml_hexagon_registry(reg);
}

static const struct ggml_backend_reg_i ggml_backend_hexagon_reg_i = {
    /* .get_name         = */ ggml_backend_hexagon_reg_get_name,
    /* .get_device_count = */ ggml_backend_hexagon_reg_get_device_count,
    /* .get_device       = */ ggml_backend_hexagon_reg_get_device,
    /* .get_proc_address = */ ggml_backend_hexagon_get_proc_address,
};

ggml_backend_reg_t ggml_backend_hexagon_reg(void) {
    static bool initialized = false;

    static ggml_backend_reg reg = { /* .api_version = */ GGML_BACKEND_API_VERSION,
                                    /* .iface       = */ ggml_backend_hexagon_reg_i,
                                    /* .context     = */ NULL };

    {
        static std::mutex           mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            auto nErr = htpdrv_init();
            if (nErr != AEE_SUCCESS) {
                return NULL;
            }

            ggml_hexagon_init(&reg);
        }

        initialized = true;
    }

    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_hexagon_reg)
