#include "htp-transport.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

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

    const uint64_t seq = next_seq_++;
    const double   bw  = std::max(ep_.caps.link_bw_gbps, 1.0);
    const double   us  = ep_.caps.link_rtt_us + ((double) total_bytes / (bw * 1e9)) * 1e6;

    htp_mhi_cq_entry cqe;
    cqe.seq_id            = seq;
    cqe.channel           = is_h2d ? HTP_MHI_CH_DMA_H2D : HTP_MHI_CH_DMA_D2H;
    cqe.status            = 0;
    cqe.bytes_transferred = total_bytes;
    cqe.est_latency_us    = us;
    cq_.push_back(cqe);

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

    const uint64_t seq = next_seq_++;
    htp_mhi_cq_entry cqe;
    cqe.seq_id            = seq;
    cqe.channel           = HTP_MHI_CH_OPBATCH_TX;
    cqe.status            = 0;
    cqe.bytes_transferred = (size_t) n_ops * 64u;
    cqe.est_latency_us    = ep_.caps.link_rtt_us + (double) est_dsp_us;
    cq_.push_back(cqe);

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
        out[n++] = cq_.front();
        cq_.pop_front();
        stats_.n_cq_completions++;
    }
    return n;
}

size_t htp_mhi_transport_session::drain_cq() {
    const size_t n = cq_.size();
    cq_.clear();
    stats_.n_cq_completions += n;
    return n;
}

void htp_mhi_transport_session::inject_aer_fault() {
    link_state_ = HTP_LINK_AER_FAULT;
}

bool htp_mhi_transport_session::recover_link() {
    if (dev_ == nullptr) {
        link_state_ = HTP_LINK_DOWN;
        return false;
    }
    link_state_ = HTP_LINK_RECOVERING;
    cq_.clear();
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
    const uint64_t seq = next_seq_++;
    htp_mhi_cq_entry cqe;
    cqe.seq_id            = seq;
    cqe.channel           = HTP_MHI_CH_P2P_COLLECTIVE;
    cqe.status            = status;
    cqe.bytes_transferred = wire_bytes;
    cqe.est_latency_us    = est_latency_us;
    cq_.push_back(cqe);
    stats_.n_doorbells++;
    return seq;
}

namespace {

static uint16_t p2p_f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t  exp  = (int32_t) ((u >> 23) & 0xffu) - 127 + 15;
    uint32_t       mant = u & 0x007fffffu;
    if (exp <= 0) {
        return (uint16_t) sign;
    }
    if (exp >= 31) {
        return (uint16_t) (sign | 0x7c00u);
    }
    return (uint16_t) (sign | ((uint32_t) exp << 10) | (mant >> 13));
}

static float p2p_f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t) (h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t       u    = sign;
    if (exp == 0) {
        u = sign;
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

static size_t p2p_wire_bytes_for_floats(size_t n_floats, htp_p2p_wire_format fmt) {
    switch (fmt) {
        case HTP_P2P_WIRE_F16:
            return n_floats * sizeof(uint16_t);
        case HTP_P2P_WIRE_Q8_0: {
            const size_t n_blocks = (n_floats + 31u) / 32u;
            return n_blocks * (sizeof(uint16_t) + 32u); // 34 B per 32 weights
        }
        case HTP_P2P_WIRE_F32:
        default:
            return n_floats * sizeof(float);
    }
}

static void p2p_wire_roundtrip(std::vector<float> & buf, htp_p2p_wire_format fmt) {
    if (fmt == HTP_P2P_WIRE_F32) {
        return;
    }
    if (fmt == HTP_P2P_WIRE_F16) {
        for (float & v : buf) {
            v = p2p_f16_to_f32(p2p_f32_to_f16(v));
        }
        return;
    }
    // Symmetric per-32 Q8_0 wire quantization (matching HTP_P2P_WIRE_Q8_0)
    const size_t n = buf.size();
    for (size_t base = 0; base < n; base += 32u) {
        const size_t cnt = std::min<size_t>(32u, n - base);
        float amax = 0.0f;
        for (size_t i = 0; i < cnt; ++i) {
            amax = std::max(amax, std::fabs(buf[base + i]));
        }
        const float d     = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const float d_f16 = p2p_f16_to_f32(p2p_f32_to_f16(d));
        for (size_t i = 0; i < cnt; ++i) {
            int q = (int) std::lrintf(buf[base + i] * inv_d);
            q = std::max(-127, std::min(127, q));
            buf[base + i] = (float) q * d_f16;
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

bool htp_mhi_p2p_fabric::ring_allreduce_sum(
        const std::vector<uint64_t> & vram_addrs,
        size_t                        n_floats,
        htp_p2p_wire_format           wire_fmt) {
    const size_t n_ranks = sessions_.size();
    if (n_ranks < 2 || vram_addrs.size() != n_ranks || n_floats == 0) {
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
    std::vector<std::vector<float>> rank_bufs(n_ranks, std::vector<float>(n_floats, 0.0f));
    for (size_t r = 0; r < n_ranks; ++r) {
        auto * dev = sessions_[r]->loopback_device();
        const uint64_t t = dev->submit_d2h_raw(rank_bufs[r].data(), vram_addrs[r], nbytes);
        if (t == 0 || !dev->wait_ticket(t)) {
            stats_.n_fault_aborts++;
            return false;
        }
    }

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
            p2p_wire_roundtrip(tx[r], wire_fmt);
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
            p2p_wire_roundtrip(tx[r], wire_fmt);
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
