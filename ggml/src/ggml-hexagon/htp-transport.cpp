#include "htp-transport.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

std::vector<htp_transport_endpoint> htp_transport_enumerate(const char * spec) {
    const std::vector<htp_ext_npu_caps> caps_list = htp_ext_npu_discover(spec);
    std::vector<htp_transport_endpoint> out;
    out.reserve(caps_list.size());

    for (size_t i = 0; i < caps_list.size(); ++i) {
        htp_transport_endpoint ep;
        ep.endpoint_id    = (uint32_t) i;
        ep.kind           = HTP_TRANSPORT_PCIE_MHI_LOOPBACK;
        ep.ring_depth     = 128;
        ep.max_sg_entries = 32;
        ep.caps           = caps_list[i];

        char bdf_buf[32];
        std::snprintf(bdf_buf, sizeof(bdf_buf), "0000:%02x:00.0", (unsigned) (i + 1));
        ep.pcie_bdf = bdf_buf;

        char dev_buf[32];
        std::snprintf(dev_buf, sizeof(dev_buf), "/dev/mhi_cdsp%u", (unsigned) i);
        ep.mhi_dev_path = dev_buf;

        out.push_back(ep);
    }
    return out;
}

htp_mhi_transport_session::htp_mhi_transport_session(
        const htp_transport_endpoint & ep,
        htp_ext_loopback_device *      loopback_dev)
    : ep_(ep), dev_(loopback_dev) {
    link_state_ = (dev_ != nullptr) ? HTP_LINK_UP : HTP_LINK_DOWN;
    const uint32_t def_lim = std::max<uint32_t>(1u, ep_.ring_depth);
    for (int c = 0; c < HTP_MHI_CH_COUNT; ++c) {
        ch_limit_[c]    = def_lim;
        ch_inflight_[c] = 0;
    }
}

void htp_mhi_transport_session::set_channel_credit_limit(htp_mhi_channel_id ch, uint32_t limit) {
    const int idx = (int) ch;
    if (idx < 0 || idx >= HTP_MHI_CH_COUNT) {
        return;
    }
    ch_limit_[idx] = std::max<uint32_t>(1u, std::min<uint32_t>(limit, std::max<uint32_t>(1u, ep_.ring_depth)));
}

uint32_t htp_mhi_transport_session::channel_credits_available(htp_mhi_channel_id ch) const {
    const int idx = (int) ch;
    if (idx < 0 || idx >= HTP_MHI_CH_COUNT) {
        return 0;
    }
    return (ch_inflight_[idx] < ch_limit_[idx]) ? (ch_limit_[idx] - ch_inflight_[idx]) : 0u;
}

bool htp_mhi_transport_session::enter_l1_idle(double idle_ms, bool deep_l1_2) {
    if (link_state_ != HTP_LINK_UP || !cq_.empty() || !std::isfinite(idle_ms) || idle_ms < 0.0) {
        return false;
    }
    aspm_state_ = deep_l1_2 ? HTP_ASPM_L1_2_DEEP : HTP_ASPM_L1_IDLE;
    // PCIe Gen4/5 x4 active L0 ~1.80 W vs L1 ~0.35 W vs L1.2 ~0.08 W (1 W * 1 ms = 1 mJ)
    const double saved_w = deep_l1_2 ? (1.80 - 0.08) : (1.80 - 0.35);
    stats_.n_aspm_l1_entries++;
    stats_.total_aspm_energy_saved_mj += saved_w * idle_ms;
    return true;
}

double htp_mhi_transport_session::wake_to_l0() {
    if (aspm_state_ == HTP_ASPM_L0_ACTIVE) {
        return 0.0;
    }
    const double wake_us = (aspm_state_ == HTP_ASPM_L1_2_DEEP) ? 65.0 : 16.0;
    aspm_state_ = HTP_ASPM_L0_ACTIVE;
    stats_.n_aspm_l1_wakes++;
    stats_.total_aspm_wake_us += wake_us;
    return wake_us;
}

uint64_t htp_mhi_transport_session::submit_sg_dma(
        const htp_mhi_sg_desc * descs,
        size_t                  n_descs,
        bool                    is_h2d) {
    if (link_state_ != HTP_LINK_UP) {
        stats_.n_rejected_fault++;
        return 0;
    }
    if (dev_ == nullptr || descs == nullptr || n_descs == 0 || n_descs > ep_.max_sg_entries) {
        return 0;
    }
    if (cq_.size() >= ep_.ring_depth) {
        stats_.n_rejected_full++;
        return 0;
    }
    const htp_mhi_channel_id ch = is_h2d ? HTP_MHI_CH_DMA_H2D : HTP_MHI_CH_DMA_D2H;
    if (ch_inflight_[ch] >= ch_limit_[ch]) {
        stats_.n_rejected_credits++;
        return 0;
    }

    size_t total_bytes = 0;
    for (size_t i = 0; i < n_descs; ++i) {
        if (descs[i].host_ptr == nullptr || descs[i].nbytes == 0 || descs[i].dev_vram_addr == 0) {
            return 0;
        }
        uint64_t ticket = 0;
        if (is_h2d) {
            ticket = dev_->submit_h2d_raw(descs[i].dev_vram_addr, descs[i].host_ptr, descs[i].nbytes);
        } else {
            ticket = dev_->submit_d2h_raw(descs[i].host_ptr, descs[i].dev_vram_addr, descs[i].nbytes);
        }
        if (ticket == 0 || !dev_->wait_ticket(ticket)) {
            return 0;
        }
        total_bytes += descs[i].nbytes;
    }

    const uint64_t seq     = next_seq_++;
    const double   wake_us = wake_to_l0();
    const double   bw      = std::max(ep_.caps.link_bw_gbps, 1.0);
    const double   us      = wake_us + ep_.caps.link_rtt_us + ((double) total_bytes / (bw * 1e9)) * 1e6;

    htp_mhi_cq_entry cqe;
    cqe.seq_id            = seq;
    cqe.channel           = ch;
    cqe.status            = 0;
    cqe.bytes_transferred = total_bytes;
    cqe.est_latency_us    = us;
    cq_.push_back(cqe);
    ch_inflight_[ch]++;

    stats_.n_doorbells++;
    stats_.n_sg_submissions++;
    stats_.n_sg_descriptors += n_descs;
    if (is_h2d) {
        stats_.total_h2d_bytes += total_bytes;
    } else {
        stats_.total_d2h_bytes += total_bytes;
    }
    return seq;
}

uint64_t htp_mhi_transport_session::submit_opbatch_msg(uint32_t n_ops, uint64_t est_dsp_us) {
    if (link_state_ != HTP_LINK_UP) {
        stats_.n_rejected_fault++;
        return 0;
    }
    if (dev_ == nullptr || n_ops == 0) {
        return 0;
    }
    if (cq_.size() >= ep_.ring_depth) {
        stats_.n_rejected_full++;
        return 0;
    }
    if (ch_inflight_[HTP_MHI_CH_OPBATCH_TX] >= ch_limit_[HTP_MHI_CH_OPBATCH_TX]) {
        stats_.n_rejected_credits++;
        return 0;
    }

    const uint64_t seq     = next_seq_++;
    const double   wake_us = wake_to_l0();
    htp_mhi_cq_entry cqe;
    cqe.seq_id            = seq;
    cqe.channel           = HTP_MHI_CH_OPBATCH_TX;
    cqe.status            = 0;
    cqe.bytes_transferred = (size_t) n_ops * 64u;
    cqe.est_latency_us    = wake_us + ep_.caps.link_rtt_us + (double) est_dsp_us;
    cq_.push_back(cqe);
    ch_inflight_[HTP_MHI_CH_OPBATCH_TX]++;

    stats_.n_doorbells++;
    stats_.n_opbatch_msgs++;
    return seq;
}

size_t htp_mhi_transport_session::poll_cq(htp_mhi_cq_entry * out, size_t max_entries) {
    if (out == nullptr || max_entries == 0) {
        return 0;
    }
    size_t n = 0;
    while (n < max_entries && !cq_.empty()) {
        const htp_mhi_cq_entry cqe = cq_.front();
        cq_.pop_front();
        const int idx = (int) cqe.channel;
        if (idx >= 0 && idx < HTP_MHI_CH_COUNT && ch_inflight_[idx] > 0) {
            ch_inflight_[idx]--;
        }
        out[n++] = cqe;
        stats_.n_cq_completions++;
    }
    return n;
}

size_t htp_mhi_transport_session::drain_cq() {
    const size_t n = cq_.size();
    cq_.clear();
    for (int c = 0; c < HTP_MHI_CH_COUNT; ++c) {
        ch_inflight_[c] = 0;
    }
    stats_.n_cq_completions += n;
    return n;
}

void htp_mhi_transport_session::inject_aer_fault() {
    link_state_ = HTP_LINK_AER_FAULT;
    aspm_state_ = HTP_ASPM_L0_ACTIVE;
}

bool htp_mhi_transport_session::recover_link() {
    if (dev_ == nullptr) {
        link_state_ = HTP_LINK_DOWN;
        aspm_state_ = HTP_ASPM_L0_ACTIVE;
        return false;
    }
    link_state_ = HTP_LINK_RECOVERING;
    aspm_state_ = HTP_ASPM_L0_ACTIVE;
    cq_.clear();
    for (int c = 0; c < HTP_MHI_CH_COUNT; ++c) {
        ch_inflight_[c] = 0;
    }
    link_state_ = HTP_LINK_UP;
    stats_.n_link_recoveries++;
    return true;
}

uint64_t htp_mhi_transport_session::record_p2p_completion(size_t wire_bytes, double est_latency_us, int32_t status) {
    if (link_state_ != HTP_LINK_UP) {
        stats_.n_rejected_fault++;
        return 0;
    }
    if (cq_.size() >= ep_.ring_depth) {
        stats_.n_rejected_full++;
        return 0;
    }
    if (ch_inflight_[HTP_MHI_CH_P2P_COLLECTIVE] >= ch_limit_[HTP_MHI_CH_P2P_COLLECTIVE]) {
        stats_.n_rejected_credits++;
        return 0;
    }
    const uint64_t seq     = next_seq_++;
    const double   wake_us = wake_to_l0();
    htp_mhi_cq_entry cqe;
    cqe.seq_id            = seq;
    cqe.channel           = HTP_MHI_CH_P2P_COLLECTIVE;
    cqe.status            = status;
    cqe.bytes_transferred = wire_bytes;
    cqe.est_latency_us    = wake_us + est_latency_us;
    cq_.push_back(cqe);
    ch_inflight_[HTP_MHI_CH_P2P_COLLECTIVE]++;
    stats_.n_doorbells++;
    return seq;
}

namespace {

static htp_ext_comp_mode p2p_to_ext_comp(htp_p2p_wire_format fmt) {
    switch (fmt) {
        case HTP_P2P_WIRE_F16:       return HTP_EXT_COMP_F16;
        case HTP_P2P_WIRE_Q8_0:      return HTP_EXT_COMP_Q8_0;
        case HTP_P2P_WIRE_KV2_TURBO: return HTP_EXT_COMP_KV2_TURBO;
        case HTP_P2P_WIRE_KV2_QJL:   return HTP_EXT_COMP_KV2_QJL;
        case HTP_P2P_WIRE_W158A4:      return HTP_EXT_COMP_W158A4;
        case HTP_P2P_WIRE_KV2_KITTY:   return HTP_EXT_COMP_KV2_KITTY;
        case HTP_P2P_WIRE_KV_SPLITZIP: return HTP_EXT_COMP_KV_SPLITZIP;
        case HTP_P2P_WIRE_F32:
        default:                       return HTP_EXT_COMP_NONE;
    }
}

static size_t p2p_wire_bytes_for_floats(size_t n_floats, htp_p2p_wire_format fmt) {
    if (fmt == HTP_P2P_WIRE_KV_SPLITZIP) {
        return (size_t) ((double) (n_floats * sizeof(uint16_t)) / 1.14) + 16u;
    }
    return htp_ext_compressed_nbytes(n_floats, p2p_to_ext_comp(fmt));
}

static bool p2p_wire_roundtrip(std::vector<float> & buf, htp_p2p_wire_format fmt, size_t * out_wire_bytes = nullptr) {
    if (fmt == HTP_P2P_WIRE_F32 || buf.empty()) {
        if (out_wire_bytes) {
            *out_wire_bytes = buf.size() * sizeof(float);
        }
        return true;
    }
    const htp_ext_comp_mode mode = p2p_to_ext_comp(fmt);
    const size_t wire_n = htp_ext_compressed_nbytes(buf.size(), mode);
    std::vector<uint8_t> wire(wire_n);
    const size_t written = htp_ext_compress_f32(buf.data(), buf.size(), mode, wire.data(), wire.size());
    if (written == 0) {
        return false;
    }
    if (out_wire_bytes) {
        *out_wire_bytes = written;
    }
    return htp_ext_decompress_f32(wire.data(), written, buf.size(), mode, buf.data());
}

static bool p2p_all_finite(const std::vector<float> & buf) {
    for (float v : buf) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    return true;
}

static void p2p_rollback_vram(
        const std::vector<htp_mhi_transport_session *> & sessions,
        const std::vector<uint64_t> &                    addrs,
        const std::vector<std::vector<float>> &          saved,
        size_t                                           n_written,
        size_t                                           nbytes) {
    for (size_t k = 0; k < n_written; ++k) {
        auto * dev = sessions[k]->loopback_device();
        if (dev != nullptr) {
            const uint64_t t = dev->submit_h2d_raw(addrs[k], saved[k].data(), nbytes);
            if (t != 0) {
                (void) dev->wait_ticket(t);
            }
        }
    }
}

} // namespace

htp_mhi_p2p_fabric::htp_mhi_p2p_fabric(std::vector<htp_mhi_transport_session *> sessions)
    : sessions_(std::move(sessions)) {}

bool htp_mhi_p2p_fabric::p2p_copy(
        uint32_t src_rank,
        uint64_t src_vram,
        uint32_t dst_rank,
        uint64_t dst_vram,
        size_t   nbytes) {
    if (src_rank >= sessions_.size() || dst_rank >= sessions_.size() || nbytes == 0 || src_vram == 0 || dst_vram == 0) {
        return false;
    }
    htp_mhi_transport_session * src_s = sessions_[src_rank];
    htp_mhi_transport_session * dst_s = sessions_[dst_rank];
    if (src_s == nullptr || dst_s == nullptr || src_s->loopback_device() == nullptr || dst_s->loopback_device() == nullptr) {
        stats_.n_fault_aborts++;
        return false;
    }
    if (src_s->link_state() != HTP_LINK_UP || dst_s->link_state() != HTP_LINK_UP) {
        stats_.n_fault_aborts++;
        return false;
    }

    std::vector<uint8_t> tmp(nbytes);
    const uint64_t t_rd = src_s->loopback_device()->submit_d2h_raw(tmp.data(), src_vram, nbytes);
    if (t_rd == 0 || !src_s->loopback_device()->wait_ticket(t_rd)) {
        stats_.n_fault_aborts++;
        return false;
    }
    const uint64_t t_wr = dst_s->loopback_device()->submit_h2d_raw(dst_vram, tmp.data(), nbytes);
    if (t_wr == 0 || !dst_s->loopback_device()->wait_ticket(t_wr)) {
        stats_.n_fault_aborts++;
        return false;
    }

    const double bw  = std::max(1.0, std::min(src_s->endpoint().caps.link_bw_gbps, dst_s->endpoint().caps.link_bw_gbps));
    const double rtt = std::max(src_s->endpoint().caps.link_rtt_us, dst_s->endpoint().caps.link_rtt_us);
    const double us  = rtt + ((double) nbytes / (bw * 1e9)) * 1e6;

    src_s->record_p2p_completion(nbytes, us, 0);
    if (dst_rank != src_rank) {
        dst_s->record_p2p_completion(nbytes, us, 0);
    }

    stats_.n_p2p_copies++;
    stats_.logical_bytes        += nbytes;
    stats_.wire_bytes           += nbytes;
    stats_.total_est_latency_us += us;
    return true;
}

bool htp_mhi_p2p_fabric::p2p_copy_f32_compressed(
        uint32_t            src_rank,
        uint64_t            src_vram,
        uint32_t            dst_rank,
        uint64_t            dst_vram,
        size_t              n_floats,
        htp_p2p_wire_format wire_fmt) {
    if (src_rank >= sessions_.size() || dst_rank >= sessions_.size() || n_floats == 0 || src_vram == 0 || dst_vram == 0) {
        return false;
    }
    htp_mhi_transport_session * src_s = sessions_[src_rank];
    htp_mhi_transport_session * dst_s = sessions_[dst_rank];
    if (src_s == nullptr || dst_s == nullptr || src_s->loopback_device() == nullptr || dst_s->loopback_device() == nullptr) {
        stats_.n_fault_aborts++;
        return false;
    }
    if (src_s->link_state() != HTP_LINK_UP || dst_s->link_state() != HTP_LINK_UP) {
        stats_.n_fault_aborts++;
        return false;
    }

    const size_t nbytes = n_floats * sizeof(float);
    std::vector<float> tmp(n_floats, 0.0f);
    const uint64_t t_rd = src_s->loopback_device()->submit_d2h_raw(tmp.data(), src_vram, nbytes);
    if (t_rd == 0 || !src_s->loopback_device()->wait_ticket(t_rd)) {
        stats_.n_fault_aborts++;
        return false;
    }
    size_t wire_n = 0;
    if (!p2p_wire_roundtrip(tmp, wire_fmt, &wire_n)) {
        stats_.n_fault_aborts++;
        return false;
    }
    const uint64_t t_wr = dst_s->loopback_device()->submit_h2d_raw(dst_vram, tmp.data(), nbytes);
    if (t_wr == 0 || !dst_s->loopback_device()->wait_ticket(t_wr)) {
        stats_.n_fault_aborts++;
        return false;
    }

    const double bw     = std::max(1.0, std::min(src_s->endpoint().caps.link_bw_gbps, dst_s->endpoint().caps.link_bw_gbps));
    const double rtt    = std::max(src_s->endpoint().caps.link_rtt_us, dst_s->endpoint().caps.link_rtt_us);
    const double us     = rtt + ((double) wire_n / (bw * 1e9)) * 1e6;

    src_s->record_p2p_completion(wire_n, us, 0);
    if (dst_rank != src_rank) {
        dst_s->record_p2p_completion(wire_n, us, 0);
    }

    stats_.n_p2p_copies++;
    stats_.logical_bytes        += nbytes;
    stats_.wire_bytes           += wire_n;
    stats_.total_est_latency_us += us;
    return true;
}

bool htp_mhi_p2p_fabric::ring_allreduce_sum(
        const std::vector<uint64_t> & vram_addrs,
        size_t                        n_floats,
        htp_p2p_wire_format           wire_fmt) {
    const size_t n_ranks = sessions_.size();
    if (n_ranks < 2 || vram_addrs.size() != n_ranks || n_floats == 0 ||
            n_floats > std::numeric_limits<size_t>::max() / sizeof(float)) {
        return false;
    }

    // Fail-closed precheck: abort cleanly before mutating any device VRAM if any link is unhealthy.
    double min_bw_gbps = 1e9;
    double max_rtt_us  = 0.0;
    for (size_t r = 0; r < n_ranks; ++r) {
        if (sessions_[r] == nullptr || sessions_[r]->loopback_device() == nullptr || vram_addrs[r] == 0) {
            stats_.n_fault_aborts++;
            return false;
        }
        if (sessions_[r]->link_state() != HTP_LINK_UP) {
            stats_.n_fault_aborts++;
            return false;
        }
        min_bw_gbps = std::min(min_bw_gbps, std::max(1.0, sessions_[r]->endpoint().caps.link_bw_gbps));
        max_rtt_us  = std::max(max_rtt_us, sessions_[r]->endpoint().caps.link_rtt_us);
    }

    const size_t nbytes = n_floats * sizeof(float);
    std::vector<std::vector<float>> orig_bufs(n_ranks, std::vector<float>(n_floats, 0.0f));
    for (size_t r = 0; r < n_ranks; ++r) {
        auto * dev = sessions_[r]->loopback_device();
        const uint64_t t = dev->submit_d2h_raw(orig_bufs[r].data(), vram_addrs[r], nbytes);
        if (t == 0 || !dev->wait_ticket(t)) {
            stats_.n_fault_aborts++;
            return false;
        }
        if (!p2p_all_finite(orig_bufs[r])) {
            stats_.n_nan_aborts++;
            stats_.n_fault_aborts++;
            return false;
        }
    }
    std::vector<std::vector<float>> rank_bufs = orig_bufs;

    // Partition into n_ranks chunks for ring reduce-scatter + ring all-gather.
    std::vector<size_t> chunk_off(n_ranks + 1, 0);
    for (size_t c = 0; c < n_ranks; ++c) {
        chunk_off[c + 1] = ((c + 1) * n_floats) / n_ranks;
    }

    // Phase 1: Reduce-scatter (n_ranks - 1 hops around the ring)
    for (size_t step = 0; step + 1 < n_ranks; ++step) {
        std::vector<std::vector<float>> tx(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) {
            const size_t send_chunk = (r + n_ranks - step) % n_ranks;
            const size_t beg = chunk_off[send_chunk];
            const size_t end = chunk_off[send_chunk + 1];
            tx[r].assign(rank_bufs[r].begin() + (ptrdiff_t) beg, rank_bufs[r].begin() + (ptrdiff_t) end);
            if (!p2p_wire_roundtrip(tx[r], wire_fmt)) {
                stats_.n_fault_aborts++;
                return false;
            }
        }
        for (size_t r = 0; r < n_ranks; ++r) {
            const size_t dst_rank   = (r + 1) % n_ranks;
            const size_t recv_chunk = (r + n_ranks - step) % n_ranks;
            const size_t beg        = chunk_off[recv_chunk];
            for (size_t i = 0; i < tx[r].size(); ++i) {
                rank_bufs[dst_rank][beg + i] += tx[r][i];
            }
        }
    }

    // Phase 2: All-gather (n_ranks - 1 hops around the ring)
    for (size_t step = 0; step + 1 < n_ranks; ++step) {
        std::vector<std::vector<float>> tx(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) {
            const size_t send_chunk = (r + n_ranks + 1 - step) % n_ranks;
            const size_t beg = chunk_off[send_chunk];
            const size_t end = chunk_off[send_chunk + 1];
            tx[r].assign(rank_bufs[r].begin() + (ptrdiff_t) beg, rank_bufs[r].begin() + (ptrdiff_t) end);
            if (!p2p_wire_roundtrip(tx[r], wire_fmt)) {
                stats_.n_fault_aborts++;
                return false;
            }
        }
        for (size_t r = 0; r < n_ranks; ++r) {
            const size_t dst_rank   = (r + 1) % n_ranks;
            const size_t recv_chunk = (r + n_ranks + 1 - step) % n_ranks;
            const size_t beg        = chunk_off[recv_chunk];
            for (size_t i = 0; i < tx[r].size(); ++i) {
                rank_bufs[dst_rank][beg + i] = tx[r][i];
            }
        }
    }

    for (size_t r = 0; r < n_ranks; ++r) {
        auto * dev = sessions_[r]->loopback_device();
        const uint64_t t = dev->submit_h2d_raw(vram_addrs[r], rank_bufs[r].data(), nbytes);
        if (t == 0 || !dev->wait_ticket(t)) {
            p2p_rollback_vram(sessions_, vram_addrs, orig_bufs, r, nbytes);
            stats_.n_rollbacks++;
            stats_.n_fault_aborts++;
            return false;
        }
    }

    const size_t   logical_per_rank = (2u * (n_ranks - 1u) * nbytes) / n_ranks;
    const size_t   wire_total_1rank = p2p_wire_bytes_for_floats(n_floats, wire_fmt);
    const size_t   wire_per_rank    = (2u * (n_ranks - 1u) * wire_total_1rank) / n_ranks;
    const double   ring_lat_us      = (double) (2u * (n_ranks - 1u)) * max_rtt_us
                                    + ((double) wire_per_rank / (min_bw_gbps * 1e9)) * 1e6;

    for (size_t r = 0; r < n_ranks; ++r) {
        sessions_[r]->record_p2p_completion(wire_per_rank, ring_lat_us, 0);
    }

    stats_.n_allreduce_calls++;
    stats_.logical_bytes        += logical_per_rank * n_ranks;
    stats_.wire_bytes           += wire_per_rank * n_ranks;
    stats_.total_est_latency_us += ring_lat_us;
    return true;
}

bool htp_mhi_p2p_fabric::tree_allreduce_sum(
        const std::vector<uint64_t> & vram_addrs,
        size_t                        n_floats,
        htp_p2p_wire_format           wire_fmt) {
    const size_t n_ranks = sessions_.size();
    if (n_ranks < 2 || vram_addrs.size() != n_ranks || n_floats == 0 ||
            n_floats > std::numeric_limits<size_t>::max() / sizeof(float)) {
        return false;
    }

    double min_bw_gbps = 1e9;
    double max_rtt_us  = 0.0;
    for (size_t r = 0; r < n_ranks; ++r) {
        if (sessions_[r] == nullptr || sessions_[r]->loopback_device() == nullptr || vram_addrs[r] == 0) {
            stats_.n_fault_aborts++;
            return false;
        }
        if (sessions_[r]->link_state() != HTP_LINK_UP) {
            stats_.n_fault_aborts++;
            return false;
        }
        min_bw_gbps = std::min(min_bw_gbps, std::max(1.0, sessions_[r]->endpoint().caps.link_bw_gbps));
        max_rtt_us  = std::max(max_rtt_us, sessions_[r]->endpoint().caps.link_rtt_us);
    }

    const size_t nbytes = n_floats * sizeof(float);
    std::vector<std::vector<float>> orig_bufs(n_ranks, std::vector<float>(n_floats, 0.0f));
    for (size_t r = 0; r < n_ranks; ++r) {
        auto * dev = sessions_[r]->loopback_device();
        const uint64_t t = dev->submit_d2h_raw(orig_bufs[r].data(), vram_addrs[r], nbytes);
        if (t == 0 || !dev->wait_ticket(t)) {
            stats_.n_fault_aborts++;
            return false;
        }
        if (!p2p_all_finite(orig_bufs[r])) {
            stats_.n_nan_aborts++;
            stats_.n_fault_aborts++;
            return false;
        }
    }
    std::vector<std::vector<float>> rank_bufs = orig_bufs;

    // Binomial-tree reduce to rank 0 in ceil(log2(P)) hops
    size_t n_levels = 0;
    size_t total_hops = 0;
    for (size_t stride = 1; stride < n_ranks; stride <<= 1) {
        n_levels++;
        for (size_t r = 0; r + stride < n_ranks; r += (stride << 1)) {
            std::vector<float> tx = rank_bufs[r + stride];
            if (!p2p_wire_roundtrip(tx, wire_fmt)) {
                stats_.n_fault_aborts++;
                return false;
            }
            for (size_t i = 0; i < n_floats; ++i) {
                rank_bufs[r][i] += tx[i];
            }
            total_hops++;
        }
    }

    // Binomial-tree broadcast from rank 0 in ceil(log2(P)) hops
    for (size_t lvl = n_levels; lvl > 0; --lvl) {
        const size_t stride = (size_t) 1u << (lvl - 1u);
        for (size_t r = 0; r + stride < n_ranks; r += (stride << 1)) {
            std::vector<float> tx = rank_bufs[r];
            if (!p2p_wire_roundtrip(tx, wire_fmt)) {
                stats_.n_fault_aborts++;
                return false;
            }
            rank_bufs[r + stride] = std::move(tx);
            total_hops++;
        }
    }

    for (size_t r = 0; r < n_ranks; ++r) {
        auto * dev = sessions_[r]->loopback_device();
        const uint64_t t = dev->submit_h2d_raw(vram_addrs[r], rank_bufs[r].data(), nbytes);
        if (t == 0 || !dev->wait_ticket(t)) {
            p2p_rollback_vram(sessions_, vram_addrs, orig_bufs, r, nbytes);
            stats_.n_rollbacks++;
            stats_.n_fault_aborts++;
            return false;
        }
    }

    const size_t wire_1msg      = p2p_wire_bytes_for_floats(n_floats, wire_fmt);
    const size_t critical_hops  = 2u * n_levels;
    const double tree_lat_us    = (double) critical_hops * (max_rtt_us + ((double) wire_1msg / (min_bw_gbps * 1e9)) * 1e6);
    const size_t wire_per_rank  = (total_hops * wire_1msg) / n_ranks;

    for (size_t r = 0; r < n_ranks; ++r) {
        sessions_[r]->record_p2p_completion(wire_per_rank, tree_lat_us, 0);
    }

    stats_.n_tree_allreduce_calls++;
    stats_.logical_bytes        += total_hops * nbytes;
    stats_.wire_bytes           += total_hops * wire_1msg;
    stats_.total_est_latency_us += tree_lat_us;
    return true;
}

double htp_mhi_p2p_fabric::estimate_ring_latency_us(size_t n_floats, htp_p2p_wire_format wire_fmt) const {
    const size_t n_ranks = sessions_.size();
    if (n_ranks < 2 || n_floats == 0) {
        return 0.0;
    }
    double min_bw_gbps = 1e9;
    double max_rtt_us  = 0.0;
    for (size_t r = 0; r < n_ranks; ++r) {
        if (!sessions_[r]) {
            return 0.0;
        }
        min_bw_gbps = std::min(min_bw_gbps, std::max(1.0, sessions_[r]->endpoint().caps.link_bw_gbps));
        max_rtt_us  = std::max(max_rtt_us, sessions_[r]->endpoint().caps.link_rtt_us);
    }
    const size_t wire_total_1rank = p2p_wire_bytes_for_floats(n_floats, wire_fmt);
    const size_t wire_per_rank    = (2u * (n_ranks - 1u) * wire_total_1rank) / n_ranks;
    return (double) (2u * (n_ranks - 1u)) * max_rtt_us + ((double) wire_per_rank / (min_bw_gbps * 1e9)) * 1e6;
}

double htp_mhi_p2p_fabric::estimate_tree_latency_us(size_t n_floats, htp_p2p_wire_format wire_fmt) const {
    const size_t n_ranks = sessions_.size();
    if (n_ranks < 2 || n_floats == 0) {
        return 0.0;
    }
    double min_bw_gbps = 1e9;
    double max_rtt_us  = 0.0;
    for (size_t r = 0; r < n_ranks; ++r) {
        if (!sessions_[r]) {
            return 0.0;
        }
        min_bw_gbps = std::min(min_bw_gbps, std::max(1.0, sessions_[r]->endpoint().caps.link_bw_gbps));
        max_rtt_us  = std::max(max_rtt_us, sessions_[r]->endpoint().caps.link_rtt_us);
    }
    size_t n_levels = 0;
    for (size_t stride = 1; stride < n_ranks; stride <<= 1) {
        n_levels++;
    }
    const size_t wire_1msg     = p2p_wire_bytes_for_floats(n_floats, wire_fmt);
    const size_t critical_hops = 2u * n_levels;
    return (double) critical_hops * (max_rtt_us + ((double) wire_1msg / (min_bw_gbps * 1e9)) * 1e6);
}

bool htp_mhi_p2p_fabric::auto_allreduce_sum(
        const std::vector<uint64_t> & vram_addrs,
        size_t                        n_floats,
        htp_p2p_wire_format           wire_fmt,
        bool *                        used_tree_out) {
    const double ring_us  = estimate_ring_latency_us(n_floats, wire_fmt);
    const double tree_us  = estimate_tree_latency_us(n_floats, wire_fmt);
    const bool   use_tree = (tree_us <= ring_us);
    if (used_tree_out) {
        *used_tree_out = use_tree;
    }
    const bool ok = use_tree
        ? tree_allreduce_sum(vram_addrs, n_floats, wire_fmt)
        : ring_allreduce_sum(vram_addrs, n_floats, wire_fmt);
    if (ok) {
        stats_.n_auto_allreduce_calls++;
        if (use_tree) {
            stats_.n_auto_selected_tree++;
        } else {
            stats_.n_auto_selected_ring++;
        }
    }
    return ok;
}

bool htp_mhi_p2p_fabric::alltoall_f32(
        const std::vector<uint64_t> & src_vram_addrs,
        const std::vector<uint64_t> & dst_vram_addrs,
        size_t                        elems_per_peer,
        htp_p2p_wire_format           wire_fmt) {
    const size_t n_ranks = sessions_.size();
    if (n_ranks < 2 || src_vram_addrs.size() != n_ranks || dst_vram_addrs.size() != n_ranks || elems_per_peer == 0 ||
            elems_per_peer > std::numeric_limits<size_t>::max() / (n_ranks * sizeof(float))) {
        return false;
    }

    double min_bw_gbps = 1e9;
    double max_rtt_us  = 0.0;
    for (size_t r = 0; r < n_ranks; ++r) {
        if (sessions_[r] == nullptr || sessions_[r]->loopback_device() == nullptr ||
                src_vram_addrs[r] == 0 || dst_vram_addrs[r] == 0) {
            stats_.n_fault_aborts++;
            return false;
        }
        if (sessions_[r]->link_state() != HTP_LINK_UP) {
            stats_.n_fault_aborts++;
            return false;
        }
        min_bw_gbps = std::min(min_bw_gbps, std::max(1.0, sessions_[r]->endpoint().caps.link_bw_gbps));
        max_rtt_us  = std::max(max_rtt_us, sessions_[r]->endpoint().caps.link_rtt_us);
    }

    const size_t total_elems = n_ranks * elems_per_peer;
    const size_t total_bytes = total_elems * sizeof(float);
    std::vector<std::vector<float>> src_bufs(n_ranks, std::vector<float>(total_elems, 0.0f));
    std::vector<std::vector<float>> orig_dst(n_ranks, std::vector<float>(total_elems, 0.0f));
    std::vector<std::vector<float>> dst_bufs(n_ranks, std::vector<float>(total_elems, 0.0f));

    for (size_t r = 0; r < n_ranks; ++r) {
        auto * dev = sessions_[r]->loopback_device();
        const uint64_t t = dev->submit_d2h_raw(src_bufs[r].data(), src_vram_addrs[r], total_bytes);
        if (t == 0 || !dev->wait_ticket(t)) {
            stats_.n_fault_aborts++;
            return false;
        }
        if (!p2p_all_finite(src_bufs[r])) {
            stats_.n_nan_aborts++;
            stats_.n_fault_aborts++;
            return false;
        }
        const uint64_t td = dev->submit_d2h_raw(orig_dst[r].data(), dst_vram_addrs[r], total_bytes);
        if (td == 0 || !dev->wait_ticket(td)) {
            stats_.n_fault_aborts++;
            return false;
        }
    }

    std::vector<float> shard(elems_per_peer, 0.0f);
    for (size_t src_r = 0; src_r < n_ranks; ++src_r) {
        for (size_t dst_r = 0; dst_r < n_ranks; ++dst_r) {
            const float * in_ptr  = src_bufs[src_r].data() + dst_r * elems_per_peer;
            float *       out_ptr = dst_bufs[dst_r].data() + src_r * elems_per_peer;
            if (dst_r == src_r) {
                std::memcpy(out_ptr, in_ptr, elems_per_peer * sizeof(float));
            } else {
                std::memcpy(shard.data(), in_ptr, elems_per_peer * sizeof(float));
                if (!p2p_wire_roundtrip(shard, wire_fmt)) {
                    stats_.n_fault_aborts++;
                    return false;
                }
                std::memcpy(out_ptr, shard.data(), elems_per_peer * sizeof(float));
            }
        }
    }

    for (size_t r = 0; r < n_ranks; ++r) {
        auto * dev = sessions_[r]->loopback_device();
        const uint64_t t = dev->submit_h2d_raw(dst_vram_addrs[r], dst_bufs[r].data(), total_bytes);
        if (t == 0 || !dev->wait_ticket(t)) {
            p2p_rollback_vram(sessions_, dst_vram_addrs, orig_dst, r, total_bytes);
            stats_.n_rollbacks++;
            stats_.n_fault_aborts++;
            return false;
        }
    }

    const size_t logical_per_rank = (n_ranks - 1u) * elems_per_peer * sizeof(float);
    const size_t wire_per_rank    = (n_ranks - 1u) * p2p_wire_bytes_for_floats(elems_per_peer, wire_fmt);
    const double lat_us           = max_rtt_us + ((double) wire_per_rank / (min_bw_gbps * 1e9)) * 1e6;

    for (size_t r = 0; r < n_ranks; ++r) {
        sessions_[r]->record_p2p_completion(wire_per_rank, lat_us, 0);
    }

    stats_.n_alltoall_calls++;
    stats_.logical_bytes        += logical_per_rank * n_ranks;
    stats_.wire_bytes           += wire_per_rank * n_ranks;
    stats_.total_est_latency_us += lat_us;
    return true;
}

bool htp_mhi_p2p_fabric::reduce_scatter_sum(
        const std::vector<uint64_t> & src_vram_addrs,
        const std::vector<uint64_t> & dst_vram_addrs,
        size_t                        elems_per_rank,
        htp_p2p_wire_format           wire_fmt) {
    const size_t n_ranks = sessions_.size();
    if (n_ranks < 2 || src_vram_addrs.size() != n_ranks || dst_vram_addrs.size() != n_ranks || elems_per_rank == 0 ||
            elems_per_rank > std::numeric_limits<size_t>::max() / (n_ranks * sizeof(float))) {
        return false;
    }

    double min_bw_gbps = 1e9;
    double max_rtt_us  = 0.0;
    for (size_t r = 0; r < n_ranks; ++r) {
        if (sessions_[r] == nullptr || sessions_[r]->loopback_device() == nullptr ||
                src_vram_addrs[r] == 0 || dst_vram_addrs[r] == 0 ||
                sessions_[r]->link_state() != HTP_LINK_UP) {
            stats_.n_fault_aborts++;
            return false;
        }
        min_bw_gbps = std::min(min_bw_gbps, std::max(1.0, sessions_[r]->endpoint().caps.link_bw_gbps));
        max_rtt_us  = std::max(max_rtt_us, sessions_[r]->endpoint().caps.link_rtt_us);
    }

    const size_t total_elems = n_ranks * elems_per_rank;
    const size_t total_bytes = total_elems * sizeof(float);
    const size_t shard_bytes = elems_per_rank * sizeof(float);
    std::vector<std::vector<float>> rank_bufs(n_ranks, std::vector<float>(total_elems, 0.0f));
    std::vector<std::vector<float>> orig_dst(n_ranks, std::vector<float>(elems_per_rank, 0.0f));

    for (size_t r = 0; r < n_ranks; ++r) {
        auto * dev = sessions_[r]->loopback_device();
        const uint64_t t = dev->submit_d2h_raw(rank_bufs[r].data(), src_vram_addrs[r], total_bytes);
        if (t == 0 || !dev->wait_ticket(t)) {
            stats_.n_fault_aborts++;
            return false;
        }
        if (!p2p_all_finite(rank_bufs[r])) {
            stats_.n_nan_aborts++;
            stats_.n_fault_aborts++;
            return false;
        }
        const uint64_t td = dev->submit_d2h_raw(orig_dst[r].data(), dst_vram_addrs[r], shard_bytes);
        if (td == 0 || !dev->wait_ticket(td)) {
            stats_.n_fault_aborts++;
            return false;
        }
    }

    // Ring reduce-scatter: (P - 1) hops so rank r ends with reduced shard (r + 1) % P;
    // align output so rank r holds shard r in dst_vram_addrs[r].
    for (size_t step = 0; step + 1 < n_ranks; ++step) {
        std::vector<std::vector<float>> tx(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) {
            const size_t send_chunk = (r + n_ranks - 1u - step) % n_ranks;
            const size_t beg        = send_chunk * elems_per_rank;
            tx[r].assign(rank_bufs[r].begin() + (ptrdiff_t) beg,
                         rank_bufs[r].begin() + (ptrdiff_t) (beg + elems_per_rank));
            if (!p2p_wire_roundtrip(tx[r], wire_fmt)) {
                stats_.n_fault_aborts++;
                return false;
            }
        }
        for (size_t r = 0; r < n_ranks; ++r) {
            const size_t dst_rank   = (r + 1u) % n_ranks;
            const size_t recv_chunk = (r + n_ranks - 1u - step) % n_ranks;
            const size_t beg        = recv_chunk * elems_per_rank;
            for (size_t i = 0; i < elems_per_rank; ++i) {
                rank_bufs[dst_rank][beg + i] += tx[r][i];
            }
        }
    }

    for (size_t r = 0; r < n_ranks; ++r) {
        auto * dev = sessions_[r]->loopback_device();
        const float * shard_ptr = rank_bufs[r].data() + r * elems_per_rank;
        const uint64_t t = dev->submit_h2d_raw(dst_vram_addrs[r], shard_ptr, shard_bytes);
        if (t == 0 || !dev->wait_ticket(t)) {
            p2p_rollback_vram(sessions_, dst_vram_addrs, orig_dst, r, shard_bytes);
            stats_.n_rollbacks++;
            stats_.n_fault_aborts++;
            return false;
        }
    }

    const size_t logical_per_rank = (n_ranks - 1u) * shard_bytes;
    const size_t wire_per_rank    = (n_ranks - 1u) * p2p_wire_bytes_for_floats(elems_per_rank, wire_fmt);
    const double lat_us           = (double) (n_ranks - 1u) * max_rtt_us
                                  + ((double) wire_per_rank / (min_bw_gbps * 1e9)) * 1e6;

    for (size_t r = 0; r < n_ranks; ++r) {
        sessions_[r]->record_p2p_completion(wire_per_rank, lat_us, 0);
    }

    stats_.n_reduce_scatter_calls++;
    stats_.logical_bytes        += logical_per_rank * n_ranks;
    stats_.wire_bytes           += wire_per_rank * n_ranks;
    stats_.total_est_latency_us += lat_us;
    return true;
}

bool htp_mhi_p2p_fabric::allgather_f32(
        const std::vector<uint64_t> & src_vram_addrs,
        const std::vector<uint64_t> & dst_vram_addrs,
        size_t                        elems_per_rank,
        htp_p2p_wire_format           wire_fmt) {
    const size_t n_ranks = sessions_.size();
    if (n_ranks < 2 || src_vram_addrs.size() != n_ranks || dst_vram_addrs.size() != n_ranks || elems_per_rank == 0 ||
            elems_per_rank > std::numeric_limits<size_t>::max() / (n_ranks * sizeof(float))) {
        return false;
    }

    double min_bw_gbps = 1e9;
    double max_rtt_us  = 0.0;
    for (size_t r = 0; r < n_ranks; ++r) {
        if (sessions_[r] == nullptr || sessions_[r]->loopback_device() == nullptr ||
                src_vram_addrs[r] == 0 || dst_vram_addrs[r] == 0 ||
                sessions_[r]->link_state() != HTP_LINK_UP) {
            stats_.n_fault_aborts++;
            return false;
        }
        min_bw_gbps = std::min(min_bw_gbps, std::max(1.0, sessions_[r]->endpoint().caps.link_bw_gbps));
        max_rtt_us  = std::max(max_rtt_us, sessions_[r]->endpoint().caps.link_rtt_us);
    }

    const size_t total_elems = n_ranks * elems_per_rank;
    const size_t total_bytes = total_elems * sizeof(float);
    const size_t shard_bytes = elems_per_rank * sizeof(float);
    std::vector<std::vector<float>> dst_bufs(n_ranks, std::vector<float>(total_elems, 0.0f));
    std::vector<std::vector<float>> orig_dst(n_ranks, std::vector<float>(total_elems, 0.0f));

    for (size_t r = 0; r < n_ranks; ++r) {
        auto * dev = sessions_[r]->loopback_device();
        std::vector<float> local_shard(elems_per_rank, 0.0f);
        const uint64_t t = dev->submit_d2h_raw(local_shard.data(), src_vram_addrs[r], shard_bytes);
        if (t == 0 || !dev->wait_ticket(t)) {
            stats_.n_fault_aborts++;
            return false;
        }
        if (!p2p_all_finite(local_shard)) {
            stats_.n_nan_aborts++;
            stats_.n_fault_aborts++;
            return false;
        }
        std::memcpy(dst_bufs[r].data() + r * elems_per_rank, local_shard.data(), shard_bytes);
        const uint64_t td = dev->submit_d2h_raw(orig_dst[r].data(), dst_vram_addrs[r], total_bytes);
        if (td == 0 || !dev->wait_ticket(td)) {
            stats_.n_fault_aborts++;
            return false;
        }
    }

    // Compress each rank's shard once before ring forwarding so AllGather avoids compounded requantization
    std::vector<std::vector<float>> wire_shards(n_ranks, std::vector<float>(elems_per_rank, 0.0f));
    for (size_t r = 0; r < n_ranks; ++r) {
        std::memcpy(wire_shards[r].data(), dst_bufs[r].data() + r * elems_per_rank, shard_bytes);
        if (!p2p_wire_roundtrip(wire_shards[r], wire_fmt)) {
            stats_.n_fault_aborts++;
            return false;
        }
    }

    // Ring all-gather: (P - 1) hops forward each rank's single-compressed shard around the ring
    for (size_t step = 0; step + 1 < n_ranks; ++step) {
        for (size_t r = 0; r < n_ranks; ++r) {
            const size_t dst_rank   = (r + 1u) % n_ranks;
            const size_t recv_chunk = (r + n_ranks - step) % n_ranks;
            const size_t beg        = recv_chunk * elems_per_rank;
            std::memcpy(dst_bufs[dst_rank].data() + beg, wire_shards[recv_chunk].data(), shard_bytes);
        }
    }

    for (size_t r = 0; r < n_ranks; ++r) {
        auto * dev = sessions_[r]->loopback_device();
        const uint64_t t = dev->submit_h2d_raw(dst_vram_addrs[r], dst_bufs[r].data(), total_bytes);
        if (t == 0 || !dev->wait_ticket(t)) {
            p2p_rollback_vram(sessions_, dst_vram_addrs, orig_dst, r, total_bytes);
            stats_.n_rollbacks++;
            stats_.n_fault_aborts++;
            return false;
        }
    }

    const size_t logical_per_rank = (n_ranks - 1u) * shard_bytes;
    const size_t wire_per_rank    = (n_ranks - 1u) * p2p_wire_bytes_for_floats(elems_per_rank, wire_fmt);
    const double lat_us           = (double) (n_ranks - 1u) * max_rtt_us
                                  + ((double) wire_per_rank / (min_bw_gbps * 1e9)) * 1e6;

    for (size_t r = 0; r < n_ranks; ++r) {
        sessions_[r]->record_p2p_completion(wire_per_rank, lat_us, 0);
    }

    stats_.n_allgather_calls++;
    stats_.logical_bytes        += logical_per_rank * n_ranks;
    stats_.wire_bytes           += wire_per_rank * n_ranks;
    stats_.total_est_latency_us += lat_us;
    return true;
}
