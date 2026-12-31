#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

enum htp_ext_link_type {
    HTP_EXT_LINK_LOCAL_CDSP        = 0, // integrated on-SoC CDSP (unified RAM, 32-bit 3.8 GB vmem)
    HTP_EXT_LINK_PCIE_MHI_FASTRPC  = 1, // discrete companion NPU over PCIe + MHI + remote FastRPC
    HTP_EXT_LINK_PCIE_DMA_DIRECT   = 2, // discrete PCIe Gen5/6 card (AI200 LPDDR5X / AI250 HBC)
    HTP_EXT_LINK_LOOPBACK_SIM      = 3, // host-backed deterministic external-NPU simulator
};

enum htp_ext_profile_id {
    HTP_EXT_PROFILE_NONE               = 0,
    HTP_EXT_PROFILE_MOBILE_COMPANION   = 1, // mobile/PC discrete companion eNPU (PCIe Gen4 x4, 16 GB LPDDR5X)
    HTP_EXT_PROFILE_DRAGONWING_PCIE_M2 = 2, // Dragonwing IQ PCIe/M.2 card (PCIe Gen5 x4, 32 GB LPDDR5X)
    HTP_EXT_PROFILE_AI200_LPDDR5X      = 3, // Qualcomm AI200 card (PCIe Gen6 x16, 768 GB LPDDR5X)
    HTP_EXT_PROFILE_AI250_HBC          = 4, // Qualcomm AI250 near-memory HBC card (PCIe Gen6 x16, 133 TB/s)
};

enum htp_ext_comp_mode {
    HTP_EXT_COMP_NONE      = 0, // raw F32 (4 B/elem)
    HTP_EXT_COMP_F16       = 1, // IEEE FP16 (2 B/elem, 2.0x link savings)
    HTP_EXT_COMP_Q8_0      = 2, // symmetric block-32 INT8 + FP16 scale (34 B / 32 elems, 3.76x savings)
    HTP_EXT_COMP_KV2_TURBO = 3, // FWHT32 + 2-bit Lloyd-Max (10 B / 32 elems, 12.8x vs F32 / 6.4x vs F16)
    HTP_EXT_COMP_KV2_QJL   = 4, // FWHT32 + 2-bit + 1-bit Fast-QJL sketch (16 B / 32 elems, 8.0x vs F32 / 4.0x vs F16)
    HTP_EXT_COMP_W158A4    = 5, // BitPrefill FWHT32 + asymmetric group-32 INT4 (20 B / 32 elems, 6.4x vs F32 / 3.2x vs F16)
    HTP_EXT_COMP_KV2_KITTY   = 6, // Kitty dynamic top-2 FP16 outlier boost + asymmetric 2-bit bulk (26 B / 64 elems, 9.85x vs F32)
    HTP_EXT_COMP_KV_SPLITZIP = 7, // SplitZip lossless exponent-split FP16/BF16 wire codec (0 bit diffs vs F16/BF16, ~2.28-2.86x vs F32)
};

enum htp_ext_mem_flags {
    HTP_EXT_MEM_SCRATCH         = 0,
    HTP_EXT_MEM_WEIGHT_RESIDENT = 1 << 0,
    HTP_EXT_MEM_KV_CACHE        = 1 << 1,
};

enum htp_ext_exec_mode {
    HTP_EXT_MODE_LOCAL_ONLY     = 0,
    HTP_EXT_MODE_OFFLOAD_ALL    = 1,
    HTP_EXT_MODE_PIPELINE_SPLIT = 2,
    HTP_EXT_MODE_PD_DISAGG      = 3,
};

struct htp_ext_npu_caps {
    uint32_t           device_idx          = 0;
    int32_t            domain_id           = -1;
    htp_ext_link_type  link_type           = HTP_EXT_LINK_LOCAL_CDSP;
    htp_ext_profile_id profile             = HTP_EXT_PROFILE_NONE;
    uint32_t           arch_ver            = 85;
    uint32_t           n_hvx               = 6;
    uint32_t           n_hmx               = 1;
    uint64_t           vtcm_bytes          = 8ULL * 1024 * 1024;
    uint64_t           vram_bytes          = 0;
    double             vram_bw_gbps        = 0.0;
    double             link_bw_gbps        = 0.0;
    double             link_rtt_us         = 0.0;
    bool               is_discrete_mem     = false;
    bool               supports_64bit_addr = false;
    bool               supports_p2p_dma    = false;
    uint32_t           peer_p2p_mask       = 0;
    uint32_t           max_opbatch_ops     = 2048;
    uint32_t           link_comp_mask      = (1u << HTP_EXT_COMP_NONE) | (1u << HTP_EXT_COMP_F16) | (1u << HTP_EXT_COMP_Q8_0) | (1u << HTP_EXT_COMP_KV2_TURBO) | (1u << HTP_EXT_COMP_KV2_QJL) | (1u << HTP_EXT_COMP_W158A4) | (1u << HTP_EXT_COMP_KV2_KITTY) | (1u << HTP_EXT_COMP_KV_SPLITZIP);
    std::string        name;
};

struct htp_ext_vram_block {
    uint64_t addr  = 0;
    uint64_t size  = 0;
    uint32_t flags = 0;
    bool     used  = false;
};

// 64-bit discrete VRAM allocator for external Hexagon NPUs (>3.8 GB CDSP ceiling)
class htp_ext_vram_allocator {
public:
    htp_ext_vram_allocator(uint64_t base_addr, uint64_t total_bytes, uint64_t min_align = 128);

    uint64_t alloc(uint64_t size, uint64_t align = 128, uint32_t flags = HTP_EXT_MEM_SCRATCH);
    bool     free(uint64_t addr);
    void     reset();

    uint64_t total_bytes() const { return total_bytes_; }
    uint64_t used_bytes() const { return used_bytes_; }
    uint64_t peak_used_bytes() const { return peak_used_bytes_; }
    uint64_t resident_weight_bytes() const { return resident_weight_bytes_; }
    size_t   block_count() const { return blocks_.size(); }

private:
    uint64_t base_addr_             = 0;
    uint64_t total_bytes_           = 0;
    uint64_t min_align_             = 128;
    uint64_t used_bytes_            = 0;
    uint64_t peak_used_bytes_       = 0;
    uint64_t resident_weight_bytes_ = 0;
    std::vector<htp_ext_vram_block> blocks_;
};

struct htp_ext_transfer_stats {
    uint64_t h2d_bytes        = 0;
    uint64_t d2h_bytes        = 0;
    uint64_t h2d_wire_bytes   = 0;
    uint64_t d2h_wire_bytes   = 0;
    uint64_t n_transfers      = 0;
    double   est_link_time_us = 0.0;
};

struct htp_ext_staging_slot {
    std::vector<uint8_t> buf;
    uint64_t             ticket = 0;
    bool                 in_use = false;
};

// Pinned staging ring + host-backed loopback transport for testing without external silicon
class htp_ext_loopback_device {
public:
    explicit htp_ext_loopback_device(const htp_ext_npu_caps & caps, size_t sim_backing_bytes = 16 * 1024 * 1024, size_t n_slots = 4, size_t slot_bytes = 256 * 1024);

    const htp_ext_npu_caps & caps() const { return caps_; }
    htp_ext_vram_allocator & vram() { return vram_; }
    const htp_ext_transfer_stats & stats() const { return stats_; }

    uint64_t alloc_device(uint64_t size, uint64_t align = 128, uint32_t flags = HTP_EXT_MEM_SCRATCH);
    bool     free_device(uint64_t dev_addr);

    uint64_t submit_h2d_raw(uint64_t dev_addr, const void * host_src, size_t nbytes);
    uint64_t submit_d2h_raw(void * host_dst, uint64_t dev_addr, size_t nbytes);

    uint64_t submit_h2d_f32(uint64_t dev_addr, const float * host_src, size_t n_elems, htp_ext_comp_mode comp);
    uint64_t submit_d2h_f32(float * host_dst, uint64_t dev_addr, size_t n_elems, htp_ext_comp_mode comp);

    bool     wait_ticket(uint64_t ticket);

private:
    size_t   acquire_slot(size_t needed_bytes);
    size_t   backing_offset(uint64_t dev_addr, size_t nbytes) const;

    htp_ext_npu_caps                   caps_;
    htp_ext_vram_allocator             vram_;
    std::vector<uint8_t>               backing_;
    std::vector<htp_ext_staging_slot>  ring_;
    size_t                             next_slot_   = 0;
    uint64_t                           next_ticket_ = 1;
    htp_ext_transfer_stats             stats_;
};

struct htp_ext_workload_desc {
    uint32_t          n_layers              = 0;
    uint64_t          layer_weight_bytes    = 0;
    uint64_t          act_bytes_per_token   = 0;
    uint64_t          kv_bytes_per_layer_tok = 0;
    uint32_t          n_prompt_tokens       = 512;
    uint32_t          n_gen_tokens          = 128;
    uint32_t          n_ctx                 = 4096;
    htp_ext_comp_mode link_comp             = HTP_EXT_COMP_F16;
};

struct htp_ext_split_plan {
    htp_ext_exec_mode     mode = HTP_EXT_MODE_LOCAL_ONLY;
    uint32_t              local_layers = 0;
    std::vector<uint32_t> ext_layers;
    double                est_local_ms = 0.0;
    double                est_plan_ms  = 0.0;
    double                est_link_ms  = 0.0;
};

htp_ext_npu_caps htp_ext_npu_make_profile_caps(htp_ext_profile_id profile, uint32_t device_idx = 0, bool loopback_sim = false);

// Discover configured external NPUs from env spec (GGML_HEXAGON_EXT_NPU / GGML_HEXAGON_EXT_NPU_SIM).
// Empty spec returns 0 devices so default on-SoC HTP0 behavior is untouched.
std::vector<htp_ext_npu_caps> htp_ext_npu_discover(const char * spec_override = nullptr);

size_t htp_ext_compressed_nbytes(size_t n_elems, htp_ext_comp_mode mode);
size_t htp_ext_compress_f32(const float * src, size_t n_elems, htp_ext_comp_mode mode, uint8_t * dst, size_t dst_cap);
bool   htp_ext_decompress_f32(const uint8_t * src, size_t src_bytes, size_t n_elems, htp_ext_comp_mode mode, float * dst);
bool   htp_ext_kv_qjl_dot_f32(const float * q, const uint8_t * wire_k, size_t wire_bytes, size_t n_elems, uint32_t seed_base, float * out_dot);
bool   htp_ext_kv_kitty_dot_f32(const float * q, const uint8_t * wire_k, size_t wire_bytes, size_t n_elems, float * out_dot);
size_t htp_ext_kv_splitzip_compress_u16(const uint16_t * src, size_t n_elems, bool is_bf16, uint8_t * dst, size_t dst_cap);
bool   htp_ext_kv_splitzip_decompress_u16(const uint8_t * src, size_t src_bytes, uint16_t * dst, size_t n_elems, bool * is_bf16_out = nullptr);

htp_ext_split_plan htp_ext_plan_split(
    const htp_ext_npu_caps & local_caps,
    const std::vector<htp_ext_npu_caps> & ext_caps,
    const htp_ext_workload_desc & wl);

// Multi-NPU ring AllReduce over discrete links with optional FP16/Q8_0 wire compression
bool htp_ext_ring_allreduce_f32(
    std::vector<std::vector<float>> & rank_buffers,
    htp_ext_comp_mode wire_comp,
    uint64_t * out_wire_bytes = nullptr);

// Mega-OPBATCH coalescer: amortizes PCIe/MHI doorbell RTT across chained device ops
struct htp_ext_batch_op {
    uint32_t          opcode          = 0;
    uint64_t          src_dev_addr    = 0;
    uint64_t          dst_dev_addr    = 0;
    size_t            n_elems         = 0;
    bool              needs_host_sync = false;
    htp_ext_comp_mode comp            = HTP_EXT_COMP_NONE;
};

struct htp_ext_batch_stats {
    uint64_t ops_enqueued    = 0;
    uint64_t flushes         = 0;
    uint64_t saved_doorbells = 0;
    double   est_rtt_saved_us = 0.0;
};

class htp_ext_mega_opbatch {
public:
    explicit htp_ext_mega_opbatch(htp_ext_loopback_device & dev, uint32_t max_ops = 128);

    bool     enqueue(const htp_ext_batch_op & op);
    uint64_t flush();

    uint32_t pending_ops() const { return (uint32_t) queue_.size(); }
    const htp_ext_batch_stats & stats() const { return stats_; }

private:
    htp_ext_loopback_device &    dev_;
    uint32_t                     max_ops_;
    std::vector<htp_ext_batch_op> queue_;
    htp_ext_batch_stats          stats_;
};

// Discrete VRAM weight-resident LRU cache (supports pinned dense layers + evictable MoE experts)
struct htp_ext_wcache_stats {
    uint64_t hits        = 0;
    uint64_t misses      = 0;
    uint64_t evictions   = 0;
    uint64_t bytes_saved = 0;
    uint64_t resident_bytes = 0;
};

class htp_ext_weight_cache {
public:
    explicit htp_ext_weight_cache(htp_ext_loopback_device & dev, uint64_t budget_bytes);
    ~htp_ext_weight_cache();

    uint64_t get_or_upload(uint64_t tensor_id, const void * host_data, size_t nbytes, bool pinned = false);
    bool     contains(uint64_t tensor_id) const;
    void     clear();

    const htp_ext_wcache_stats & stats() const { return stats_; }

private:
    struct entry {
        uint64_t tensor_id = 0;
        uint64_t dev_addr  = 0;
        uint64_t size      = 0;
        uint64_t last_use  = 0;
        bool     pinned    = false;
    };

    bool evict_one_lru();

    htp_ext_loopback_device & dev_;
    uint64_t                  budget_bytes_ = 0;
    uint64_t                  clock_        = 0;
    std::vector<entry>        entries_;
    htp_ext_wcache_stats      stats_;
};

// Double-buffered async H2D / Compute / D2H pipeline controller
struct htp_ext_pipe_stats {
    uint64_t batches_completed = 0;
    uint64_t wire_bytes_total  = 0;
    double   est_serial_us     = 0.0;
    double   est_pipelined_us  = 0.0;
};

class htp_ext_async_pipeline {
public:
    htp_ext_async_pipeline(htp_ext_loopback_device & dev, size_t max_elems_per_slot, htp_ext_comp_mode wire_comp);
    ~htp_ext_async_pipeline();

    bool run_chained_affine(
        const std::vector<const float *> & inputs,
        const std::vector<float *> &       outputs,
        size_t                             n_elems,
        float                              scale,
        float                              bias,
        double                             est_compute_us_per_batch);

    const htp_ext_pipe_stats & stats() const { return stats_; }

private:
    htp_ext_loopback_device & dev_;
    size_t                    max_elems_ = 0;
    htp_ext_comp_mode         wire_comp_ = HTP_EXT_COMP_NONE;
    uint64_t                  slot_in_[2]  = { 0, 0 };
    uint64_t                  slot_out_[2] = { 0, 0 };
    htp_ext_pipe_stats        stats_;
};

// Prefill/decode disaggregation planner between local SoC HTP0 and discrete external NPU
enum htp_ext_disagg_mode {
    HTP_EXT_DISAGG_ALL_LOCAL     = 0,
    HTP_EXT_DISAGG_ALL_EXT       = 1,
    HTP_EXT_DISAGG_PREFILL_EXT   = 2, // prefill on high-TOPS eNPU, transfer compressed KV, decode on SoC
    HTP_EXT_DISAGG_DECODE_EXT    = 3, // prefill on SoC, decode on high-BW discrete LPDDR5X/HBC eNPU
};

struct htp_ext_disagg_plan {
    htp_ext_disagg_mode mode              = HTP_EXT_DISAGG_ALL_LOCAL;
    htp_ext_comp_mode   kv_wire_comp      = HTP_EXT_COMP_NONE;
    double              est_prefill_ms    = 0.0;
    double              est_kv_xfer_ms    = 0.0;
    double              est_decode_ms     = 0.0;
    double              est_total_ms      = 0.0;
    double              est_all_local_ms  = 0.0;
};

htp_ext_disagg_plan htp_ext_plan_disagg(
    const htp_ext_npu_caps & local_caps,
    const htp_ext_npu_caps & ext_caps,
    const htp_ext_workload_desc & wl);

// HAWK-inspired layer-wise compressed KV handoff ring for disaggregated prefill/decode
struct htp_ext_kv_handoff_stats {
    uint64_t n_layers_transferred = 0;
    uint64_t raw_kv_bytes         = 0;
    uint64_t wire_kv_bytes        = 0;
    double   est_serial_ms        = 0.0;
    double   est_overlapped_ms    = 0.0;
};

class htp_ext_kv_handoff_ring {
public:
    htp_ext_kv_handoff_ring(
        htp_ext_loopback_device & prefill_dev,
        htp_ext_loopback_device & decode_dev,
        size_t max_kv_elems_per_layer,
        htp_ext_comp_mode k_comp,
        htp_ext_comp_mode v_comp);
    ~htp_ext_kv_handoff_ring();

    htp_ext_kv_handoff_ring(const htp_ext_kv_handoff_ring &) = delete;
    htp_ext_kv_handoff_ring & operator=(const htp_ext_kv_handoff_ring &) = delete;

    bool is_ready() const {
        return pre_k_[0] != 0 && pre_k_[1] != 0 && pre_v_[0] != 0 && pre_v_[1] != 0 &&
               dec_k_[0] != 0 && dec_k_[1] != 0 && dec_v_[0] != 0 && dec_v_[1] != 0;
    }

    bool stream_layers(
        const std::vector<std::vector<float>> & src_k,
        const std::vector<std::vector<float>> & src_v,
        std::vector<std::vector<float>> & dst_k,
        std::vector<std::vector<float>> & dst_v,
        double est_prefill_layer_ms);

    const htp_ext_kv_handoff_stats & stats() const { return stats_; }

private:
    htp_ext_loopback_device & prefill_dev_;
    htp_ext_loopback_device & decode_dev_;
    size_t                    max_elems_ = 0;
    htp_ext_comp_mode         k_comp_    = HTP_EXT_COMP_Q8_0;
    htp_ext_comp_mode         v_comp_    = HTP_EXT_COMP_Q8_0;
    uint64_t                  pre_k_[2]  = { 0, 0 };
    uint64_t                  pre_v_[2]  = { 0, 0 };
    uint64_t                  dec_k_[2]  = { 0, 0 };
    uint64_t                  dec_v_[2]  = { 0, 0 };
    htp_ext_kv_handoff_stats  stats_;
};

// Credit-based PCIe/MHI flow control bounding in-flight transfer bytes and queue depth
struct htp_ext_credit_stats {
    uint64_t n_submits           = 0;
    uint64_t n_drains            = 0;
    uint64_t n_stalls            = 0;
    uint64_t total_wire_bytes    = 0;
    size_t   peak_inflight_bytes = 0;
    size_t   peak_inflight_ops   = 0;
};

class htp_ext_pcie_credit_gate {
public:
    htp_ext_pcie_credit_gate(size_t max_inflight_bytes, size_t max_inflight_ops);

    bool can_acquire(size_t nbytes) const;
    bool acquire_or_drain(htp_ext_loopback_device & dev, size_t nbytes);
    void record_submit(uint64_t ticket, size_t nbytes);
    bool drain_one(htp_ext_loopback_device & dev);
    bool drain_all(htp_ext_loopback_device & dev);

    uint64_t submit_h2d_f32_gated(
        htp_ext_loopback_device & dev,
        uint64_t dst_addr,
        const float * src,
        size_t n_elems,
        htp_ext_comp_mode comp);

    uint64_t submit_d2h_f32_gated(
        htp_ext_loopback_device & dev,
        float * dst,
        uint64_t src_addr,
        size_t n_elems,
        htp_ext_comp_mode comp);

    size_t inflight_bytes() const { return inflight_bytes_; }
    size_t inflight_ops()   const { return inflight_.size(); }
    const htp_ext_credit_stats & stats() const { return stats_; }

private:
    struct inflight_entry {
        uint64_t ticket = 0;
        size_t   nbytes = 0;
    };

    size_t                     max_inflight_bytes_ = 0;
    size_t                     max_inflight_ops_   = 0;
    size_t                     inflight_bytes_     = 0;
    std::deque<inflight_entry> inflight_;
    htp_ext_credit_stats       stats_;
};

// Heterogeneous SoC-draft + external-NPU target speculative / MTP coordinator
struct htp_ext_spec_config {
    uint32_t k_min                 = 1;
    uint32_t k_max                 = 8;
    uint32_t k_init                = 4;
    double   draft_tok_ms          = 0.8;  // fast SoC HTP0 2-bit/ternary draft latency
    double   target_tok_ms         = 12.0; // discrete eNPU target 1-token latency
    double   target_batch_slope_ms = 0.6;  // extra target verify ms per draft token
    double   pcie_rtt_ms           = 0.25; // PCIe/MHI verify round-trip latency
    double   ema_alpha             = 0.25; // acceptance-rate EMA smoothing weight
};

struct htp_ext_spec_round_result {
    uint32_t             n_drafted   = 0;
    uint32_t             n_accepted  = 0;
    uint32_t             n_rollback  = 0;
    uint32_t             next_k      = 1;
    std::vector<int32_t> committed;
};

struct htp_ext_spec_stats {
    uint64_t n_rounds          = 0;
    uint64_t total_drafted     = 0;
    uint64_t total_accepted    = 0;
    uint64_t total_committed   = 0;
    uint64_t total_rollbacks   = 0;
    double   ema_accept_rate   = 0.7;
    double   est_spec_ms       = 0.0;
    double   est_baseline_ms   = 0.0;
};

class htp_ext_spec_coordinator {
public:
    explicit htp_ext_spec_coordinator(const htp_ext_spec_config & cfg);

    uint32_t current_k() const { return current_k_; }
    uint32_t select_k_for_rate(double accept_rate) const;

    htp_ext_spec_round_result verify_round(
        const std::vector<int32_t> & draft_tokens,
        const std::vector<int32_t> & target_tokens,
        int32_t bonus_token);

    double est_speedup() const;
    double avg_tokens_per_round() const;
    const htp_ext_spec_stats & stats() const { return stats_; }

private:
    htp_ext_spec_config cfg_;
    uint32_t            current_k_ = 1;
    htp_ext_spec_stats  stats_;
};

// 2D Tensor-Parallel x Pipeline-Parallel mesh planner for multi-card discrete Hexagon NPU arrays
struct htp_ext_2d_plan {
    uint32_t          tp                  = 1;
    uint32_t          pp                  = 1;
    uint32_t          layers_per_stage    = 0;
    uint64_t          vram_per_card_bytes = 0;
    htp_ext_comp_mode comm_comp           = HTP_EXT_COMP_Q8_0;
    double            est_prefill_ms      = 0.0;
    double            est_decode_ms       = 0.0;
    double            est_allreduce_ms    = 0.0;
    double            est_pp_comm_ms      = 0.0;
    double            est_total_ms        = 0.0;
    bool              feasible            = false;
};

htp_ext_2d_plan htp_ext_plan_2d_tp_pp(
    const std::vector<htp_ext_npu_caps> & devices,
    const htp_ext_workload_desc & wl,
    uint32_t n_microbatches = 4);

// Thermal / TDP power governor with hysteresis for discrete PCIe/M.2 Hexagon NPUs
enum htp_ext_perf_level {
    HTP_EXT_PERF_SVS     = 0,
    HTP_EXT_PERF_NOMINAL = 1,
    HTP_EXT_PERF_TURBO   = 2,
    HTP_EXT_PERF_BURST   = 3,
};

struct htp_ext_thermal_policy {
    double   tdp_watts         = 45.0;
    double   temp_warn_c       = 78.0;
    double   temp_crit_c       = 88.0;
    double   hysteresis_c      = 4.0;
    uint32_t max_batch_burst   = 64;
    uint32_t max_batch_nominal = 16;
    uint32_t max_batch_svs     = 4;
};

struct htp_ext_thermal_decision {
    htp_ext_perf_level perf_level       = HTP_EXT_PERF_BURST;
    uint32_t           max_batch_tokens = 64;
    htp_ext_comp_mode  rec_wire_comp    = HTP_EXT_COMP_F16;
    double             clock_scale      = 1.0;
};

struct htp_ext_thermal_stats {
    uint64_t n_samples        = 0;
    uint64_t n_throttle_steps = 0;
    uint64_t n_recover_steps  = 0;
    double   peak_temp_c      = 0.0;
    double   peak_power_w     = 0.0;
    double   total_energy_j   = 0.0;
};

class htp_ext_thermal_governor {
public:
    explicit htp_ext_thermal_governor(const htp_ext_thermal_policy & policy);

    htp_ext_thermal_decision update(double temp_c, double power_w, double dt_sec, bool is_prefill);
    htp_ext_perf_level current_level() const { return level_; }
    const htp_ext_thermal_stats & stats() const { return stats_; }

private:
    htp_ext_thermal_policy policy_;
    htp_ext_perf_level     level_ = HTP_EXT_PERF_BURST;
    htp_ext_thermal_stats  stats_;
};

// Multi-stream async event-DAG scheduler for overlapping COMPUTE, H2D, D2H, and P2P DMA
enum htp_ext_stream_kind {
    HTP_EXT_STREAM_COMPUTE = 0,
    HTP_EXT_STREAM_H2D     = 1,
    HTP_EXT_STREAM_D2H     = 2,
    HTP_EXT_STREAM_P2P     = 3,
    HTP_EXT_STREAM_COUNT   = 4,
};

struct htp_ext_stream_task {
    uint32_t              task_id      = 0;
    htp_ext_stream_kind   stream       = HTP_EXT_STREAM_COMPUTE;
    double                duration_us  = 0.0;
    uint64_t              bytes        = 0;
    std::vector<uint32_t> wait_events;
    uint32_t              signal_event = 0;
};

struct htp_ext_stream_timing {
    uint32_t            task_id  = 0;
    htp_ext_stream_kind stream   = HTP_EXT_STREAM_COMPUTE;
    double              start_us = 0.0;
    double              end_us   = 0.0;
    double              wait_us  = 0.0;
};

struct htp_ext_stream_schedule_report {
    uint64_t n_tasks           = 0;
    double   serial_us         = 0.0;
    double   makespan_us       = 0.0;
    double   overlap_speedup   = 1.0;
    double   compute_bubble_us = 0.0;
    double   stream_busy_us[HTP_EXT_STREAM_COUNT] = { 0.0, 0.0, 0.0, 0.0 };
    double   stream_util[HTP_EXT_STREAM_COUNT]    = { 0.0, 0.0, 0.0, 0.0 };
    std::vector<htp_ext_stream_timing> timeline;
};

class htp_ext_stream_scheduler {
public:
    explicit htp_ext_stream_scheduler(double event_sync_overhead_us = 0.5);

    uint32_t create_event();
    bool     submit(const htp_ext_stream_task & task);
    void     reset();

    htp_ext_stream_schedule_report report() const;

private:
    struct event_state {
        bool                signaled  = false;
        htp_ext_stream_kind src_stream = HTP_EXT_STREAM_COMPUTE;
        double              ready_us  = 0.0;
    };

    double                         event_sync_overhead_us_ = 0.5;
    double                         stream_cursor_[HTP_EXT_STREAM_COUNT] = { 0.0, 0.0, 0.0, 0.0 };
    double                         stream_busy_[HTP_EXT_STREAM_COUNT]   = { 0.0, 0.0, 0.0, 0.0 };
    double                         serial_us_                           = 0.0;
    double                         compute_first_start_us_              = -1.0;
    double                         compute_last_end_us_                 = 0.0;
    std::vector<event_state>       events_;
    std::vector<htp_ext_stream_timing> timeline_;
};

// Prefetch-Steered Routing (PSR, arXiv:2610.34721): deterministic logical expert cache
// decoupled from physical PCIe/DDR transfer arrival jitter.
struct htp_ext_psr_config {
    uint32_t n_experts             = 64;
    uint32_t top_k                 = 4;
    uint32_t cache_capacity        = 16;
    uint64_t expert_bytes          = 64ULL * 1024 * 1024;
    uint64_t soc_vmem_budget_bytes = 3865470566ULL; // 3.60 GiB safe cap (< 3.8 GB CDSP)
    uint32_t max_inserts_per_token = 2;
    float    steer_margin_tau      = 0.15f;
    double   pcie_fetch_us         = 180.0;
};

struct htp_ext_psr_step_result {
    std::vector<uint32_t> selected_experts;
    std::vector<float>    selected_weights;
    uint32_t              logical_hits     = 0;
    uint32_t              logical_misses   = 0;
    uint32_t              steered_count    = 0;
    uint32_t              baseline_misses  = 0;
    double                step_stall_us    = 0.0;
    double                baseline_stall_us = 0.0;
};

struct htp_ext_psr_stats {
    uint64_t n_steps              = 0;
    uint64_t total_selected       = 0;
    uint64_t total_logical_hits   = 0;
    uint64_t total_logical_misses = 0;
    uint64_t total_steered        = 0;
    uint64_t total_baseline_misses = 0;
    uint32_t effective_capacity   = 0;
    uint64_t resident_bytes       = 0;
    double   total_stall_us       = 0.0;
    double   baseline_stall_us    = 0.0;
};

class htp_ext_psr_router {
public:
    explicit htp_ext_psr_router(const htp_ext_psr_config & cfg);

    // Physical transfer jitter_us affects only latency accounting, never logical routing.
    htp_ext_psr_step_result step(
        const std::vector<float> &    logits,
        const std::vector<uint32_t> & predicted_prefetch,
        double                        physical_jitter_us = 0.0);

    bool is_logical_resident(uint32_t expert_id) const;
    uint32_t effective_capacity() const { return eff_capacity_; }
    const htp_ext_psr_stats & stats() const { return stats_; }
    void reset();

private:
    struct cache_slot {
        uint32_t expert_id = 0;
        uint64_t last_use  = 0;
    };

    void touch_or_insert(std::vector<cache_slot> & cache, uint32_t cap, uint32_t expert_id, uint64_t & clock);
    static bool cache_contains(const std::vector<cache_slot> & cache, uint32_t expert_id);

    htp_ext_psr_config      cfg_;
    uint32_t                eff_capacity_  = 0;
    uint64_t                psr_clock_     = 0;
    uint64_t                base_clock_    = 0;
    std::vector<cache_slot> psr_cache_;
    std::vector<cache_slot> base_lru_cache_;
    htp_ext_psr_stats       stats_;
};

// ConServe (arXiv:2606.01839): observation-based conversation-level disaggregated scheduler
// pinning multi-turn agentic tails after a single exact compressed KV handoff.
struct htp_ext_conserve_tier {
    uint32_t tier_id          = 0;
    bool     is_soc           = false;
    uint64_t kv_budget_bytes  = 0;
    uint64_t kv_used_bytes    = 0;
    double   prefill_tok_s    = 10000.0;
    double   decode_tok_s     = 100.0;
    double   link_bw_gbps     = 24.0;
    double   power_watts      = 10.0;
};

struct htp_ext_conserve_assignment {
    uint64_t          conv_id         = 0;
    uint32_t          prefill_tier_id = 0;
    uint32_t          decode_tier_id  = 0;
    htp_ext_comp_mode kv_comp         = HTP_EXT_COMP_KV2_TURBO;
    uint64_t          kv_bytes_pinned = 0;
    uint64_t          wire_kv_bytes   = 0;
    double            est_ttfet_ms    = 0.0;
    bool              accepted        = false;
};

struct htp_ext_conserve_stats {
    uint64_t n_conversations       = 0;
    uint64_t n_turns_total         = 0;
    uint64_t total_kv_migrations   = 0;
    uint64_t per_turn_naive_migs   = 0;
    uint64_t total_wire_kv_bytes   = 0;
    uint64_t naive_wire_kv_bytes   = 0;
    double   total_ttfet_ms        = 0.0;
    double   naive_ttfet_ms        = 0.0;
};

class htp_ext_conserve_scheduler {
public:
    explicit htp_ext_conserve_scheduler(const std::vector<htp_ext_conserve_tier> & tiers);

    htp_ext_conserve_assignment begin_conversation(
        uint64_t          conv_id,
        uint32_t          first_turn_prompt_tokens,
        uint64_t          kv_bytes_per_token,
        htp_ext_comp_mode kv_comp);

    bool append_turn(
        uint64_t conv_id,
        uint32_t new_prompt_tokens,
        uint32_t gen_tokens);

    bool end_conversation(uint64_t conv_id);

    const std::vector<htp_ext_conserve_tier> & tiers() const { return tiers_; }
    const htp_ext_conserve_stats & stats() const { return stats_; }

private:
    struct conv_state {
        uint64_t          conv_id            = 0;
        uint32_t          decode_tier_idx    = 0;
        uint64_t          kv_bytes_per_token = 0;
        uint64_t          kv_bytes_pinned    = 0;
        htp_ext_comp_mode kv_comp            = HTP_EXT_COMP_KV2_TURBO;
    };

    static double comp_ratio_for(htp_ext_comp_mode mode);

    std::vector<htp_ext_conserve_tier> tiers_;
    std::vector<conv_state>            active_convs_;
    htp_ext_conserve_stats             stats_;
};

// DeltaS (arXiv Sep 2026): query-agnostic GDN normalized state-drift hybrid KV eviction
// and KV2_TURBO precision tiering under the <= 3.60 GiB SoC CDSP vmem ceiling.
enum htp_ext_deltas_kv_tier {
    HTP_EXT_KV_TIER_PINNED  = 0, // FP16/Q8 resident on SoC/eNPU (sinks, recent, high-drift)
    HTP_EXT_KV_TIER_KV2     = 1, // TurboQuant 2-bit compressed (2.5 bpw, 6.40x vs FP16)
    HTP_EXT_KV_TIER_EVICTED = 2, // evicted low-drift middle token
};

struct htp_ext_deltas_config {
    uint32_t n_sink                = 4;
    uint32_t n_recent              = 32;
    uint64_t kv_fp16_bytes_per_tok = 256ULL * 1024; // e.g. 256 KiB/tok across full-attn layers
    uint64_t kv_budget_bytes       = 256ULL * 1024 * 1024;
    uint64_t soc_vmem_budget_bytes = 3865470566ULL; // 3.60 GiB safe cap (< 3.8 GB CDSP)
    float    high_drift_threshold  = 0.12f;
    float    mid_drift_threshold   = 0.04f;
};

struct htp_ext_deltas_slot {
    uint32_t                token_pos = 0;
    float                   drift     = 0.0f;
    htp_ext_deltas_kv_tier  tier      = HTP_EXT_KV_TIER_PINNED;
    bool                    salient   = false;
};

struct htp_ext_deltas_stats {
    uint64_t n_tokens_ingested  = 0;
    uint64_t n_pinned           = 0;
    uint64_t n_kv2_compressed   = 0;
    uint64_t n_evicted          = 0;
    uint64_t kv_bytes_used      = 0;
    uint64_t kv_bytes_dense     = 0;
    uint64_t effective_budget   = 0;
    uint64_t salient_total      = 0;
    uint64_t salient_retained   = 0;
};

class htp_ext_deltas_kv_policy {
public:
    explicit htp_ext_deltas_kv_policy(const htp_ext_deltas_config & cfg);

    static float compute_state_drift_f32(const float * s_before, const float * s_after, size_t n);

    htp_ext_deltas_kv_tier ingest_token(uint32_t token_pos, float gdn_state_drift, bool is_salient_hint = false);
    htp_ext_deltas_kv_tier tier_of(uint32_t token_pos) const;
    const htp_ext_deltas_stats & stats() const { return stats_; }
    void reset();

private:
    uint64_t bytes_for_tier(htp_ext_deltas_kv_tier tier) const;
    void enforce_budget();
    void refresh_stats();

    htp_ext_deltas_config            cfg_;
    uint64_t                         eff_budget_ = 0;
    std::vector<htp_ext_deltas_slot> slots_;
    htp_ext_deltas_stats             stats_;
};

// ExFold (arXiv Aug 2026): training-free budgeted MoE expert folding for PCIe/LPDDR5X
// cold-miss elimination under strict per-step fetch and <= 3.60 GiB SoC VRAM caps.
struct htp_ext_exfold_config {
    uint32_t n_experts                 = 64;
    uint32_t top_k                     = 4;
    uint32_t cache_capacity            = 16;
    uint64_t expert_bytes              = 128ULL * 1024 * 1024;
    uint64_t soc_vmem_budget_bytes     = 3865470566ULL; // 3.60 GiB safe cap
    uint32_t max_pcie_fetches_per_step = 1;
    float    fold_weight_threshold     = 0.30f;
    float    min_fold_affinity         = 0.80f;
    double   pcie_fetch_us             = 180.0;
};

struct htp_ext_exfold_step_result {
    std::vector<uint32_t> executed_experts;
    std::vector<float>    executed_weights;
    uint32_t              n_hits         = 0;
    uint32_t              n_fetched      = 0;
    uint32_t              n_folded       = 0;
    uint32_t              baseline_misses = 0;
    double                step_stall_us  = 0.0;
    double                baseline_stall_us = 0.0;
    float                 max_fold_err   = 0.0f;
};

struct htp_ext_exfold_stats {
    uint64_t n_steps              = 0;
    uint64_t total_hits           = 0;
    uint64_t total_fetched        = 0;
    uint64_t total_folded         = 0;
    uint64_t total_baseline_misses = 0;
    uint32_t effective_capacity   = 0;
    uint64_t resident_bytes       = 0;
    double   total_stall_us       = 0.0;
    double   baseline_stall_us    = 0.0;
    double   sum_fold_affinity    = 0.0;
};

class htp_ext_exfold_router {
public:
    htp_ext_exfold_router(const htp_ext_exfold_config & cfg, const std::vector<float> & affinity_matrix);

    htp_ext_exfold_step_result route_step(const std::vector<float> & router_logits);

    uint32_t effective_capacity() const { return eff_capacity_; }
    const htp_ext_exfold_stats & stats() const { return stats_; }
    void reset();

private:
    struct cache_entry {
        uint32_t expert_id = 0;
        uint64_t last_use  = 0;
    };

    bool is_resident(const std::vector<cache_entry> & cache, uint32_t expert_id) const;
    void touch_or_insert(std::vector<cache_entry> & cache, uint32_t expert_id, uint64_t & clock);
    float affinity(uint32_t a, uint32_t b) const;

    htp_ext_exfold_config    cfg_;
    std::vector<float>       affinity_;
    uint32_t                 eff_capacity_ = 0;
    uint64_t                 ex_clock_     = 0;
    uint64_t                 base_clock_   = 0;
    std::vector<cache_entry> cache_;
    std::vector<cache_entry> base_cache_;
    htp_ext_exfold_stats     stats_;
};

// MoEpic vertical MoE intermediate channel splitting + DuoServe-MoE dual-phase
// prefill/decode cache eviction isolation under the <= 3.60 GiB SoC CDSP cap.
enum htp_ext_moe_phase {
    HTP_EXT_MOE_PHASE_DECODE  = 0,
    HTP_EXT_MOE_PHASE_PREFILL = 1,
};

struct htp_ext_moepic_config {
    uint32_t n_experts             = 64;
    uint32_t d_ff                  = 2048;
    uint64_t bytes_per_channel     = 4096;               // bytes for (W_gate, W_up, W_down) per d_ff channel
    uint64_t soc_vmem_budget_bytes = 3865470566ULL;      // <= 3.60 GiB safe cap
    double   decode_hot_fraction   = 0.75;               // fraction reserved for decode-hot channels
    double   soc_ch_compute_us     = 0.04;               // SoC HTP0 compute us per resident channel
    double   ext_ch_compute_us     = 0.025;              // discrete eNPU compute us per cold channel
    double   pcie_bw_gbps          = 14.0;               // effective PCIe Gen5 x4 BW
    double   pcie_rtt_us           = 10.0;               // PCIe/MHI dispatch RTT
};

struct htp_ext_moepic_step_result {
    uint32_t expert_id          = 0;
    uint32_t hot_channels       = 0;
    uint32_t cold_channels      = 0;
    double   soc_compute_us     = 0.0;
    double   ext_path_us        = 0.0;
    double   overlapped_us      = 0.0;
    double   unsplit_baseline_us = 0.0;
    bool     evicted_decode_hot = false;
};

struct htp_ext_moepic_stats {
    uint64_t n_decode_steps         = 0;
    uint64_t n_prefill_steps        = 0;
    uint64_t decode_hot_evictions   = 0; // must stay 0 during prefill bursts (DuoServe-MoE isolation)
    uint64_t naive_decode_evictions = 0; // reference unified LRU eviction count during prefill bursts
    uint64_t soc_resident_bytes     = 0;
    uint64_t effective_budget_bytes = 0;
    double   total_overlapped_us    = 0.0;
    double   total_baseline_us      = 0.0;
};

class htp_ext_moepic_splitter {
public:
    explicit htp_ext_moepic_splitter(const htp_ext_moepic_config & cfg);

    // Pin hot intermediate channels for an expert in the decode-protected SoC partition.
    uint32_t pin_decode_hot_channels(uint32_t expert_id, uint32_t requested_channels);

    // Execute one expert invocation in decode or prefill phase with vertical hot/cold splitting
    // and DuoServe-MoE dual-phase eviction isolation.
    htp_ext_moepic_step_result execute_expert(uint32_t expert_id, htp_ext_moe_phase phase);

    // Exact mathematical SwiGLU split-FFN equivalence check:
    // y_total[d_model] = sum_{c < d_hot} W_down[:, c] * silu(W_gate[c].x) * (W_up[c].x)
    //                  + sum_{c >= d_hot} W_down[:, c] * silu(W_gate[c].x) * (W_up[c].x)
    static bool split_swiglu_ffn_f32(
        const float * x,
        const float * w_gate,
        const float * w_up,
        const float * w_down,
        uint32_t      d_model,
        uint32_t      d_ff,
        uint32_t      d_hot,
        float *       y_soc_out,
        float *       y_ext_out,
        float *       y_total_out);

    uint32_t decode_hot_channels(uint32_t expert_id) const;
    uint32_t prefill_cached_channels(uint32_t expert_id) const;
    const htp_ext_moepic_stats & stats() const { return stats_; }
    void reset();

private:
    struct scratch_slot {
        uint32_t expert_id  = 0;
        uint32_t n_channels = 0;
        uint64_t last_use   = 0;
    };

    htp_ext_moepic_config    cfg_;
    uint64_t                 eff_budget_bytes_      = 0;
    uint64_t                 decode_budget_bytes_   = 0;
    uint64_t                 prefill_budget_bytes_  = 0;
    uint64_t                 decode_used_bytes_     = 0;
    uint64_t                 prefill_used_bytes_    = 0;
    uint64_t                 clock_                 = 0;
    std::vector<uint32_t>    decode_hot_ch_;
    std::vector<scratch_slot> prefill_cache_;
    std::vector<uint32_t>    naive_lru_experts_;
    uint32_t                 naive_expert_cap_      = 0;
    htp_ext_moepic_stats     stats_;
};

// PDScope (arXiv:2610.39216) + Tideway (arXiv:2611.14848): unified SoC <= 3.60 GiB
// KV/MoE pool dynamic re-partitioner, decode-priority PCIe bus seesaw arbiter, and
// cross-layer predictive expert prefetch tracker.
enum htp_ext_pdscope_phase {
    HTP_EXT_PDSCOPE_DECODE  = 0,
    HTP_EXT_PDSCOPE_PREFILL = 1,
    HTP_EXT_PDSCOPE_MIXED   = 2,
};

struct htp_ext_pdscope_config {
    uint64_t soc_vmem_budget_bytes = 3865470566ULL; // <= 3.60 GiB safe cap (< 3.8 GB CDSP)
    uint64_t min_kv_pool_bytes     = 256ULL * 1024 * 1024;
    uint64_t min_moe_pool_bytes    = 512ULL * 1024 * 1024;
    double   pcie_bw_gbps          = 14.0;          // effective PCIe Gen5 x4 BW
    double   pcie_rtt_us           = 10.0;          // PCIe/MHI dispatch RTT
    double   decode_bw_reserve     = 0.75;          // minimum PCIe BW fraction reserved for decode
    double   pcie_nj_per_byte      = 0.18;          // bus + DRAM transfer energy (~180 pJ/B)
    double   layer_compute_us      = 120.0;         // available overlap window for Tideway prefetch
};

struct htp_ext_pdscope_step_result {
    htp_ext_pdscope_phase phase               = HTP_EXT_PDSCOPE_DECODE;
    uint64_t              kv_pool_bytes       = 0;
    uint64_t              moe_pool_bytes      = 0;
    uint64_t              kv_admitted_bytes   = 0;
    uint64_t              moe_resident_bytes  = 0;
    uint64_t              moe_offloaded_bytes = 0;
    double                decode_bw_gbps      = 0.0;
    double                prefill_bw_gbps     = 0.0;
    double                decode_tpot_us      = 0.0;
    double                unisolated_tpot_us  = 0.0;
    double                prefetch_hidden_us  = 0.0;
    double                step_energy_saved_mj = 0.0;
    bool                  vmem_cap_respected  = true;
};

struct htp_ext_pdscope_stats {
    uint64_t n_steps                  = 0;
    uint64_t n_rebalances             = 0;
    uint64_t n_vmem_oom_prevented     = 0;
    uint64_t total_prefetch_hit_bytes = 0;
    uint64_t total_cold_miss_bytes    = 0;
    uint64_t peak_soc_used_bytes      = 0;
    uint64_t effective_budget_bytes   = 0;
    double   max_decode_tpot_us       = 0.0;
    double   max_unisolated_tpot_us   = 0.0;
    double   total_energy_saved_mj    = 0.0;
};

class htp_ext_pdscope_arbiter {
public:
    explicit htp_ext_pdscope_arbiter(const htp_ext_pdscope_config & cfg);

    // Dynamically re-partition the unified SoC <= 3.60 GiB pool between KV and MoE weights.
    void rebalance_pool(uint64_t demand_kv_bytes, uint64_t demand_moe_bytes, htp_ext_pdscope_phase phase);

    // Arbitrate one inference step with decode-priority PCIe bus isolation and Tideway prefetch overlap.
    htp_ext_pdscope_step_result schedule_step(
        htp_ext_pdscope_phase phase,
        uint64_t              demand_kv_bytes,
        uint64_t              demand_moe_bytes,
        uint64_t              decode_miss_bytes,
        uint64_t              prefill_xfer_bytes,
        uint64_t              predicted_prefetch_bytes);

    uint64_t kv_pool_bytes()  const { return kv_pool_bytes_; }
    uint64_t moe_pool_bytes() const { return moe_pool_bytes_; }
    const htp_ext_pdscope_stats & stats() const { return stats_; }
    void reset();

private:
    htp_ext_pdscope_config cfg_;
    uint64_t               eff_budget_bytes_ = 0;
    uint64_t               kv_pool_bytes_    = 0;
    uint64_t               moe_pool_bytes_   = 0;
    htp_ext_pdscope_stats  stats_;
};

// EnerInfer / FUSE phase-slack multi-component DVFS & Orion thermal-envelope mJ/token governor.
// Coordinates SoC NPU voltage corner, eNPU PCIe link power state (L0/L0s/L1), and ARM CPU uclamp
// under device thermal & power budgets (e.g. 3.3 W sustained board, 2.2 W quiet screen, 0.8 W busy).
enum htp_ext_enerinfer_phase {
    HTP_EXT_ENERINFER_PREFILL    = 0,
    HTP_EXT_ENERINFER_DECODE     = 1,
    HTP_EXT_ENERINFER_PACED_IDLE = 2,
};

enum htp_ext_pcie_link_state {
    HTP_EXT_PCIE_L0  = 0, // active full bandwidth
    HTP_EXT_PCIE_L0S = 1, // fast standby (sub-us wake)
    HTP_EXT_PCIE_L1  = 2, // deep link sleep (idle/SoC-only)
};

enum htp_ext_soc_vcorner {
    HTP_EXT_CORNER_SVS2    = 0,
    HTP_EXT_CORNER_SVS     = 1,
    HTP_EXT_CORNER_NOMINAL = 2,
    HTP_EXT_CORNER_TURBO   = 3,
    HTP_EXT_CORNER_BURST   = 4,
};

struct htp_ext_enerinfer_config {
    double target_skin_temp_c = 42.0; // Orion sustained skin limit
    double thermal_margin_c   = 3.0;  // step-down hysteresis band
    double burst_soc_w        = 6.8;  // unthrottled burst SoC + DDR power (W)
    double burst_tok_s        = 32.0; // decode tok/s at burst corner
    double pcie_l0_idle_w     = 1.15; // eNPU PCIe L0 active-idle power (W)
    double pcie_l0s_w         = 0.35; // eNPU PCIe L0s standby power (W)
    double pcie_l1_w          = 0.06; // eNPU PCIe L1 sleep power (W)
    double cpu_uclamp_burst_w = 0.85; // extra ARM big-core uclamp power (W)
};

struct htp_ext_enerinfer_step_input {
    htp_ext_enerinfer_phase phase         = HTP_EXT_ENERINFER_DECODE;
    uint32_t                n_tokens      = 1;
    double                  slo_ms        = 50.0; // per-step latency target (TTFT or TPOT)
    double                  chip_budget_w = 2.2;  // available chip power headroom (W)
    double                  skin_temp_c   = 34.0;
    bool                    enpu_active   = false;
};

struct htp_ext_enerinfer_decision {
    htp_ext_soc_vcorner     soc_corner           = HTP_EXT_CORNER_NOMINAL;
    htp_ext_pcie_link_state pcie_state           = HTP_EXT_PCIE_L1;
    uint32_t                cpu_uclamp_min       = 0;
    double                  est_tok_s            = 0.0;
    double                  est_power_w          = 0.0;
    double                  est_step_ms          = 0.0;
    double                  mj_per_token         = 0.0;
    double                  baseline_mj_per_tok  = 0.0;
    double                  energy_saved_pct     = 0.0;
    bool                    within_power_budget  = true;
    bool                    slo_met              = true;
};

struct htp_ext_enerinfer_stats {
    uint64_t n_steps              = 0;
    uint64_t n_tokens_total       = 0;
    uint64_t n_slo_met            = 0;
    uint64_t n_thermal_stepdowns  = 0;
    uint64_t n_pcie_sleep_steps   = 0;
    double   total_energy_mj      = 0.0;
    double   baseline_energy_mj   = 0.0;
};

class htp_ext_enerinfer_governor {
public:
    explicit htp_ext_enerinfer_governor(const htp_ext_enerinfer_config & cfg = htp_ext_enerinfer_config{});

    htp_ext_enerinfer_decision decide(const htp_ext_enerinfer_step_input & in);
    const htp_ext_enerinfer_stats & stats() const { return stats_; }
    void reset();

private:
    htp_ext_enerinfer_config cfg_;
    htp_ext_enerinfer_stats  stats_;
};

// FastRPC/MHI link-fault, NaN/Inf activation poison, and 3.8 GB CDSP vmem OOM circuit breaker.
// Guarantees deterministic SoC fallback without hangs, crashes, or poisoned KV states.
enum htp_ext_breaker_state {
    HTP_EXT_BREAKER_CLOSED    = 0, // healthy: eNPU active
    HTP_EXT_BREAKER_OPEN      = 1, // tripped: forced SoC-only fallback
    HTP_EXT_BREAKER_HALF_OPEN = 2, // probing eNPU recovery
};

enum htp_ext_fault_kind {
    HTP_EXT_FAULT_NONE          = 0,
    HTP_EXT_FAULT_LINK_TIMEOUT  = 1,
    HTP_EXT_FAULT_NUMERICAL_NAN = 2,
    HTP_EXT_FAULT_VMEM_OOM      = 3,
    HTP_EXT_FAULT_SESSION_CRASH = 4,
};

struct htp_ext_breaker_config {
    uint32_t max_consecutive_faults  = 2;
    uint32_t base_cooldown_steps     = 4;
    uint32_t max_cooldown_steps      = 32;
    uint32_t recovery_probes_needed  = 2;
    uint64_t soc_vmem_hard_cap_bytes = 3865470566ULL; // 3.60 GiB safe cap (< 3.8 GB CDSP)
};

struct htp_ext_breaker_stats {
    uint64_t              n_total_steps        = 0;
    uint64_t              n_enpu_steps         = 0;
    uint64_t              n_soc_fallback_steps = 0;
    uint64_t              n_trips              = 0;
    uint64_t              n_recoveries         = 0;
    uint64_t              n_nan_quarantined    = 0;
    uint64_t              n_oom_blocked        = 0;
    htp_ext_breaker_state state                = HTP_EXT_BREAKER_CLOSED;
};

class htp_ext_fault_breaker {
public:
    explicit htp_ext_fault_breaker(const htp_ext_breaker_config & cfg = htp_ext_breaker_config{});

    // Returns true if this step is permitted to dispatch to eNPU (CLOSED or HALF_OPEN probe).
    bool allow_enpu_dispatch();

    // Report outcome of the dispatched step (or a pre-dispatch boundary check fault).
    void record_step_result(htp_ext_fault_kind fault);

    // Overflow-safe 64-bit SoC CDSP vmem admission check (rejects wraparound and > hard cap).
    bool check_soc_vmem_admit(uint64_t current_bytes, uint64_t req_bytes);

    // Scan buffer for NaN/Inf, zero poisoned lanes in-place, and report non-finite count.
    uint64_t sanitize_activations_f32(float * buf, size_t n);

    htp_ext_breaker_state state() const { return state_; }
    uint32_t current_cooldown_remaining() const { return cooldown_remaining_; }
    const htp_ext_breaker_stats & stats() const { return stats_; }
    void reset();

private:
    void trip_open();

    htp_ext_breaker_config cfg_;
    htp_ext_breaker_state  state_              = HTP_EXT_BREAKER_CLOSED;
    uint32_t               consec_faults_      = 0;
    uint32_t               current_cooldown_   = 4;
    uint32_t               cooldown_remaining_ = 0;
    uint32_t               clean_probes_       = 0;
    htp_ext_breaker_stats  stats_;
};
