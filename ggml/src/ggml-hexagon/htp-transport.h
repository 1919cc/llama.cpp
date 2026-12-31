#pragma once

// Modular host transport layer for Qualcomm discrete/external Hexagon NPUs
// (PCIe/MHI channel rings, 64-bit scatter-gather DMA descriptors, doorbells,
// completion queue polling, AER link recovery, and loopback simulation).

#include "htp-ext-npu.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

enum htp_transport_kind {
    HTP_TRANSPORT_LOCAL_FASTRPC     = 0,
    HTP_TRANSPORT_PCIE_MHI_LOOPBACK = 1,
    HTP_TRANSPORT_PCIE_MHI_DEVICE   = 2,
};

enum htp_mhi_channel_id {
    HTP_MHI_CH_CTRL_TX        = 0,
    HTP_MHI_CH_CTRL_RX        = 1,
    HTP_MHI_CH_DMA_H2D        = 2,
    HTP_MHI_CH_DMA_D2H        = 3,
    HTP_MHI_CH_OPBATCH_TX     = 4,
    HTP_MHI_CH_OPBATCH_RX     = 5,
    HTP_MHI_CH_P2P_COLLECTIVE = 6,
    HTP_MHI_CH_COUNT          = 7,
};

enum htp_link_state {
    HTP_LINK_DOWN       = 0,
    HTP_LINK_UP         = 1,
    HTP_LINK_AER_FAULT  = 2,
    HTP_LINK_RECOVERING = 3,
};

enum htp_pcie_aspm_state {
    HTP_ASPM_L0_ACTIVE = 0,
    HTP_ASPM_L1_IDLE   = 1,
    HTP_ASPM_L1_2_DEEP = 2,
};

struct htp_transport_endpoint {
    uint32_t           endpoint_id    = 0;
    htp_transport_kind kind           = HTP_TRANSPORT_PCIE_MHI_LOOPBACK;
    std::string        pcie_bdf;      // e.g. "0000:01:00.0"
    std::string        mhi_dev_path;  // e.g. "/dev/mhi_cdsp0"
    uint32_t           ring_depth     = 128;
    uint32_t           max_sg_entries = 32;
    htp_ext_npu_caps   caps;
};

struct htp_mhi_sg_desc {
    void *   host_ptr      = nullptr;
    uint64_t dev_vram_addr = 0;
    size_t   nbytes        = 0;
    uint32_t flags         = 0;
};

struct htp_mhi_cq_entry {
    uint64_t           seq_id            = 0;
    htp_mhi_channel_id channel           = HTP_MHI_CH_CTRL_TX;
    int32_t            status            = 0; // 0 = OK, < 0 = error
    size_t             bytes_transferred = 0;
    double             est_latency_us    = 0.0;
};

struct htp_mhi_transport_stats {
    uint64_t n_doorbells       = 0;
    uint64_t n_sg_submissions  = 0;
    uint64_t n_sg_descriptors  = 0;
    uint64_t n_opbatch_msgs    = 0;
    uint64_t n_cq_completions  = 0;
    uint64_t n_rejected_fault   = 0;
    uint64_t n_rejected_full    = 0;
    uint64_t n_rejected_credits = 0;
    uint64_t n_link_recoveries  = 0;
    uint64_t total_h2d_bytes          = 0;
    uint64_t total_d2h_bytes          = 0;
    uint64_t n_aspm_l1_entries        = 0;
    uint64_t n_aspm_l1_wakes          = 0;
    double   total_aspm_wake_us       = 0.0;
    double   total_aspm_energy_saved_mj = 0.0;
};

// Enumerate discrete PCIe/MHI remote-CDSP endpoints using GGML_HEXAGON_EXT_NPU_SIM or spec
std::vector<htp_transport_endpoint> htp_transport_enumerate(const char * spec = nullptr);

class htp_mhi_transport_session {
public:
    htp_mhi_transport_session(
        const htp_transport_endpoint & ep,
        htp_ext_loopback_device *      loopback_dev);

    const htp_transport_endpoint &  endpoint()        const { return ep_; }
    htp_link_state                  link_state()      const { return link_state_; }
    htp_pcie_aspm_state             aspm_state()      const { return aspm_state_; }
    size_t                          cq_pending()      const { return cq_.size(); }
    const htp_mhi_transport_stats & stats()           const { return stats_; }
    htp_ext_loopback_device *       loopback_device() const { return dev_; }

    // Park idle PCIe/MHI link into ASPM L1 or L1.2 substate to save standby mJ between decode bursts.
    // Fails closed if link is not UP, CQ is non-empty, or idle_ms is invalid.
    bool enter_l1_idle(double idle_ms, bool deep_l1_2 = false);

    // Submit a scatter-gather DMA transfer (H2D when is_h2d=true, else D2H).
    // Returns > 0 sequence id on success, 0 on fail-closed rejection (AER fault, full CQ, invalid args).
    uint64_t submit_sg_dma(const htp_mhi_sg_desc * descs, size_t n_descs, bool is_h2d);

    // Submit a coalesced mega-OPBATCH command over the MHI control/opbatch channel.
    uint64_t submit_opbatch_msg(uint32_t n_ops, uint64_t est_dsp_us);

    // Post a peer-to-peer collective completion entry on HTP_MHI_CH_P2P_COLLECTIVE.
    uint64_t record_p2p_completion(size_t wire_bytes, double est_latency_us, int32_t status = 0);

    // Poll up to max_entries completion queue entries.
    size_t poll_cq(htp_mhi_cq_entry * out, size_t max_entries);
    size_t drain_cq();

    // Per-channel MHI credit window control (isolated backpressure across DMA/OPBATCH/P2P channels).
    void     set_channel_credit_limit(htp_mhi_channel_id ch, uint32_t limit);
    uint32_t channel_credits_available(htp_mhi_channel_id ch) const;

    // Inject PCIe Advanced Error Reporting (AER) link fault and recover MHI channel rings.
    void inject_aer_fault();
    bool recover_link();

private:
    double wake_to_l0();

    htp_transport_endpoint       ep_;
    htp_ext_loopback_device *    dev_        = nullptr;
    htp_link_state               link_state_ = HTP_LINK_UP;
    htp_pcie_aspm_state          aspm_state_ = HTP_ASPM_L0_ACTIVE;
    uint64_t                     next_seq_   = 1;
    uint32_t                     ch_limit_[HTP_MHI_CH_COUNT]    = {};
    uint32_t                     ch_inflight_[HTP_MHI_CH_COUNT] = {};
    std::deque<htp_mhi_cq_entry> cq_;
    htp_mhi_transport_stats      stats_;
};

enum htp_p2p_wire_format {
    HTP_P2P_WIRE_F32       = 0,
    HTP_P2P_WIRE_F16       = 1,
    HTP_P2P_WIRE_Q8_0      = 2,
    HTP_P2P_WIRE_KV2_TURBO = 3, // FWHT32 + 2-bit Lloyd-Max (12.8x vs F32)
    HTP_P2P_WIRE_KV2_QJL   = 4, // FWHT32 + 2-bit + 1-bit Fast-QJL sketch (8.0x vs F32)
    HTP_P2P_WIRE_W158A4    = 5, // BitPrefill FWHT32 + asymmetric group-32 INT4 (6.4x vs F32)
    HTP_P2P_WIRE_KV2_KITTY   = 6, // Kitty dynamic top-2 FP16 outlier boost + 2-bit bulk (9.85x vs F32)
    HTP_P2P_WIRE_KV_SPLITZIP = 7, // SplitZip lossless exponent-split FP16 wire codec (0 bit diffs vs F16)
};

struct htp_p2p_fabric_stats {
    uint64_t n_p2p_copies           = 0;
    uint64_t n_allreduce_calls      = 0;
    uint64_t n_tree_allreduce_calls = 0;
    uint64_t n_auto_allreduce_calls = 0;
    uint64_t n_auto_selected_tree   = 0;
    uint64_t n_auto_selected_ring   = 0;
    uint64_t n_alltoall_calls       = 0;
    uint64_t n_reduce_scatter_calls = 0;
    uint64_t n_allgather_calls      = 0;
    uint64_t n_fault_aborts         = 0;
    uint64_t n_nan_aborts           = 0;
    uint64_t n_rollbacks            = 0;
    uint64_t logical_bytes          = 0;
    uint64_t wire_bytes             = 0;
    double   total_est_latency_us   = 0.0;
};

// Multi-device PCIe P2P collective fabric over HTP_MHI_CH_P2P_COLLECTIVE.
class htp_mhi_p2p_fabric {
public:
    explicit htp_mhi_p2p_fabric(std::vector<htp_mhi_transport_session *> sessions);

    size_t                       world_size() const { return sessions_.size(); }
    const htp_p2p_fabric_stats & stats()      const { return stats_; }

    // Direct peer-to-peer VRAM copy between two discrete NPU ranks.
    bool p2p_copy(uint32_t src_rank, uint64_t src_vram, uint32_t dst_rank, uint64_t dst_vram, size_t nbytes);

    // Compressed F32 peer-to-peer VRAM copy (F16 / Q8_0 / KV2_TURBO / KV2_QJL).
    // Fails closed without mutating dst VRAM if either endpoint has an AER fault or down link.
    bool p2p_copy_f32_compressed(
        uint32_t            src_rank,
        uint64_t            src_vram,
        uint32_t            dst_rank,
        uint64_t            dst_vram,
        size_t              n_floats,
        htp_p2p_wire_format wire_fmt);

    // Ring AllReduce (sum) across all ranks with optional wire compression.
    // Fails closed on AER fault, non-finite inputs, or partial write failure (with VRAM rollback).
    bool ring_allreduce_sum(
        const std::vector<uint64_t> & vram_addrs,
        size_t                        n_floats,
        htp_p2p_wire_format           wire_fmt = HTP_P2P_WIRE_F32);

    // Binomial-tree AllReduce (sum): 2*ceil(log2(P)) hops for latency-bound decode tensors over PCIe.
    // Fails closed on AER fault, non-finite inputs, or partial write failure (with VRAM rollback).
    bool tree_allreduce_sum(
        const std::vector<uint64_t> & vram_addrs,
        size_t                        n_floats,
        htp_p2p_wire_format           wire_fmt = HTP_P2P_WIRE_F32);

    // Analytical PCIe collective latency estimators for automatic ring vs binomial-tree selection.
    double estimate_ring_latency_us(
        size_t              n_floats,
        htp_p2p_wire_format wire_fmt = HTP_P2P_WIRE_F32) const;
    double estimate_tree_latency_us(
        size_t              n_floats,
        htp_p2p_wire_format wire_fmt = HTP_P2P_WIRE_F32) const;

    // Auto-select binomial-tree (RTT-bound decode) vs ring (BW-bound prefill) AllReduce.
    bool auto_allreduce_sum(
        const std::vector<uint64_t> & vram_addrs,
        size_t                        n_floats,
        htp_p2p_wire_format           wire_fmt      = HTP_P2P_WIRE_F32,
        bool *                        used_tree_out = nullptr);

    // MoE expert-parallel All-to-All across all ranks; off-rank hops use wire_fmt, self-shards stay lossless.
    // Fails closed without mutating device VRAM if any rank has an AER fault or down link.
    bool alltoall_f32(
        const std::vector<uint64_t> & src_vram_addrs,
        const std::vector<uint64_t> & dst_vram_addrs,
        size_t                        elems_per_peer,
        htp_p2p_wire_format           wire_fmt = HTP_P2P_WIRE_F32);

    // Compressed ring ReduceScatter (sum) for Megatron Sequence+Tensor Parallelism:
    // each rank reads P*elems_per_rank floats from src and writes its reduced elems_per_rank shard to dst.
    bool reduce_scatter_sum(
        const std::vector<uint64_t> & src_vram_addrs,
        const std::vector<uint64_t> & dst_vram_addrs,
        size_t                        elems_per_rank,
        htp_p2p_wire_format           wire_fmt = HTP_P2P_WIRE_F32);

    // Compressed ring AllGather for Megatron Sequence+Tensor Parallelism:
    // each rank reads its elems_per_rank shard from src and gathers P*elems_per_rank floats into dst.
    bool allgather_f32(
        const std::vector<uint64_t> & src_vram_addrs,
        const std::vector<uint64_t> & dst_vram_addrs,
        size_t                        elems_per_rank,
        htp_p2p_wire_format           wire_fmt = HTP_P2P_WIRE_F32);

private:
    std::vector<htp_mhi_transport_session *> sessions_;
    htp_p2p_fabric_stats                     stats_;
};
