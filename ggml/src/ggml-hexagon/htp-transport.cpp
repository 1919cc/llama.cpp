#include "htp-transport.h"

#include <algorithm>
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
