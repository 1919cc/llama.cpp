#include "htp-ext-npu.h"
#include "htp-ext-kv-codec.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

static uint64_t align_up_u64(uint64_t val, uint64_t align) {
    if (align <= 1) {
        return val;
    }
    return (val + align - 1) & ~(align - 1);
}

static uint64_t clamp_pow2_align(uint64_t align, uint64_t min_align) {
    uint64_t a = align < min_align ? min_align : align;
    if ((a & (a - 1)) != 0) {
        uint64_t p = 1;
        while (p < a && p < (1ULL << 62)) {
            p <<= 1;
        }
        a = p;
    }
    return a;
}

htp_ext_npu_caps htp_ext_npu_make_profile_caps(htp_ext_profile_id profile, uint32_t device_idx, bool loopback_sim) {
    htp_ext_npu_caps c;
    c.device_idx = device_idx;
    c.profile    = profile;

    switch (profile) {
        case HTP_EXT_PROFILE_MOBILE_COMPANION:
            c.name                = "HTP_EXT" + std::to_string(device_idx) + "_COMPANION";
            c.domain_id           = 2000 + (int32_t) device_idx;
            c.link_type           = loopback_sim ? HTP_EXT_LINK_LOOPBACK_SIM : HTP_EXT_LINK_PCIE_MHI_FASTRPC;
            c.arch_ver            = 85;
            c.n_hvx               = 8;
            c.n_hmx               = 2;
            c.vtcm_bytes          = 16ULL * 1024 * 1024;
            c.vram_bytes          = 16ULL * 1024 * 1024 * 1024;
            c.vram_bw_gbps        = 136.0;
            c.link_bw_gbps        = 8.0; // PCIe Gen4 x4 effective
            c.link_rtt_us         = 12.0;
            c.is_discrete_mem     = true;
            c.supports_64bit_addr = true;
            c.supports_p2p_dma    = false;
            c.max_opbatch_ops     = 4096;
            break;

        case HTP_EXT_PROFILE_DRAGONWING_PCIE_M2:
            c.name                = "HTP_EXT" + std::to_string(device_idx) + "_DRAGONWING";
            c.domain_id           = 2100 + (int32_t) device_idx;
            c.link_type           = loopback_sim ? HTP_EXT_LINK_LOOPBACK_SIM : HTP_EXT_LINK_PCIE_MHI_FASTRPC;
            c.arch_ver            = 85;
            c.n_hvx               = 12;
            c.n_hmx               = 4;
            c.vtcm_bytes          = 32ULL * 1024 * 1024;
            c.vram_bytes          = 32ULL * 1024 * 1024 * 1024;
            c.vram_bw_gbps        = 273.0;
            c.link_bw_gbps        = 14.0; // PCIe Gen5 x4 effective
            c.link_rtt_us         = 10.0;
            c.is_discrete_mem     = true;
            c.supports_64bit_addr = true;
            c.supports_p2p_dma    = true;
            c.max_opbatch_ops     = 4096;
            break;

        case HTP_EXT_PROFILE_AI200_LPDDR5X:
            c.name                = "HTP_EXT" + std::to_string(device_idx) + "_AI200";
            c.domain_id           = 2200 + (int32_t) device_idx;
            c.link_type           = loopback_sim ? HTP_EXT_LINK_LOOPBACK_SIM : HTP_EXT_LINK_PCIE_DMA_DIRECT;
            c.arch_ver            = 85;
            c.n_hvx               = 16;
            c.n_hmx               = 8;
            c.vtcm_bytes          = 64ULL * 1024 * 1024;
            c.vram_bytes          = 768ULL * 1024 * 1024 * 1024;
            c.vram_bw_gbps        = 1200.0;
            c.link_bw_gbps        = 110.0; // PCIe Gen6 x16 effective
            c.link_rtt_us         = 6.0;
            c.is_discrete_mem     = true;
            c.supports_64bit_addr = true;
            c.supports_p2p_dma    = true;
            c.max_opbatch_ops     = 8192;
            break;

        case HTP_EXT_PROFILE_AI250_HBC:
            c.name                = "HTP_EXT" + std::to_string(device_idx) + "_AI250";
            c.domain_id           = 2300 + (int32_t) device_idx;
            c.link_type           = loopback_sim ? HTP_EXT_LINK_LOOPBACK_SIM : HTP_EXT_LINK_PCIE_DMA_DIRECT;
            c.arch_ver            = 85;
            c.n_hvx               = 32;
            c.n_hmx               = 16;
            c.vtcm_bytes          = 128ULL * 1024 * 1024;
            c.vram_bytes          = 768ULL * 1024 * 1024 * 1024;
            c.vram_bw_gbps        = 133000.0; // HBC Gen1 near-memory bandwidth
            c.link_bw_gbps        = 110.0;
            c.link_rtt_us         = 5.0;
            c.is_discrete_mem     = true;
            c.supports_64bit_addr = true;
            c.supports_p2p_dma    = true;
            c.max_opbatch_ops     = 8192;
            break;

        case HTP_EXT_PROFILE_NONE:
        default:
            c.name                = "HTP" + std::to_string(device_idx);
            c.domain_id           = 1000 + (int32_t) device_idx;
            c.link_type           = HTP_EXT_LINK_LOCAL_CDSP;
            c.arch_ver            = 85;
            c.n_hvx               = 6;
            c.n_hmx               = 1;
            c.vtcm_bytes          = 8ULL * 1024 * 1024;
            c.vram_bytes          = 3800ULL * 1024 * 1024; // 32-bit CDSP vmem ceiling
            c.vram_bw_gbps        = 76.8;
            c.link_bw_gbps        = 76.8;
            c.link_rtt_us         = 3.0;
            c.is_discrete_mem     = false;
            c.supports_64bit_addr = false;
            c.supports_p2p_dma    = false;
            c.max_opbatch_ops     = 2048;
            break;
    }

    return c;
}

static htp_ext_profile_id parse_profile_name(const std::string & s) {
    if (s == "companion" || s == "enpu" || s == "mobile") {
        return HTP_EXT_PROFILE_MOBILE_COMPANION;
    }
    if (s == "dragonwing" || s == "m2" || s == "pcie") {
        return HTP_EXT_PROFILE_DRAGONWING_PCIE_M2;
    }
    if (s == "ai200") {
        return HTP_EXT_PROFILE_AI200_LPDDR5X;
    }
    if (s == "ai250" || s == "hbc") {
        return HTP_EXT_PROFILE_AI250_HBC;
    }
    if (s == "sim" || s == "loopback" || s == "1") {
        return HTP_EXT_PROFILE_DRAGONWING_PCIE_M2;
    }
    return HTP_EXT_PROFILE_NONE;
}

std::vector<htp_ext_npu_caps> htp_ext_npu_discover(const char * spec_override) {
    std::vector<htp_ext_npu_caps> out;

    const char * spec = spec_override;
    bool sim_flag = false;
    if (!spec) {
        spec = std::getenv("GGML_HEXAGON_EXT_NPU");
        const char * sim_env = std::getenv("GGML_HEXAGON_EXT_NPU_SIM");
        if (sim_env && sim_env[0] != '\0' && std::strcmp(sim_env, "0") != 0) {
            sim_flag = true;
            if (!spec || spec[0] == '\0') {
                spec = "sim";
            }
        }
    }

    if (!spec || spec[0] == '\0' || std::strcmp(spec, "0") == 0 || std::strcmp(spec, "off") == 0) {
        return out;
    }

    std::string raw(spec);
    std::string prof_str = raw;
    uint32_t count = 1;
    const size_t colon = raw.find(':');
    if (colon != std::string::npos) {
        prof_str = raw.substr(0, colon);
        const long parsed = std::strtol(raw.substr(colon + 1).c_str(), nullptr, 10);
        if (parsed > 0 && parsed <= 16) {
            count = (uint32_t) parsed;
        }
    }

    if (prof_str == "sim" || prof_str == "loopback") {
        sim_flag = true;
    }

    const htp_ext_profile_id prof = parse_profile_name(prof_str);
    if (prof == HTP_EXT_PROFILE_NONE) {
        return out;
    }

    const uint32_t peer_mask = count > 1 ? ((1u << count) - 1u) : 0u;
    for (uint32_t i = 0; i < count; ++i) {
        htp_ext_npu_caps c = htp_ext_npu_make_profile_caps(prof, i, sim_flag);
        if (c.supports_p2p_dma && count > 1) {
            c.peer_p2p_mask = peer_mask & ~(1u << i);
        }
        out.push_back(c);
    }

    return out;
}

htp_ext_vram_allocator::htp_ext_vram_allocator(uint64_t base_addr, uint64_t total_bytes, uint64_t min_align)
    : base_addr_(base_addr), total_bytes_(total_bytes), min_align_(clamp_pow2_align(min_align, 128)) {
    reset();
}

void htp_ext_vram_allocator::reset() {
    blocks_.clear();
    if (total_bytes_ > 0) {
        htp_ext_vram_block b;
        b.addr  = base_addr_;
        b.size  = total_bytes_;
        b.flags = 0;
        b.used  = false;
        blocks_.push_back(b);
    }
    used_bytes_            = 0;
    peak_used_bytes_       = 0;
    resident_weight_bytes_ = 0;
}

uint64_t htp_ext_vram_allocator::alloc(uint64_t size, uint64_t align, uint32_t flags) {
    if (size == 0) {
        return 0;
    }
    const uint64_t a        = clamp_pow2_align(align, min_align_);
    const uint64_t req_size = align_up_u64(size, min_align_);

    for (size_t i = 0; i < blocks_.size(); ++i) {
        if (blocks_[i].used) {
            continue;
        }
        const uint64_t blk_start = blocks_[i].addr;
        const uint64_t blk_end   = blk_start + blocks_[i].size;
        const uint64_t aligned   = align_up_u64(blk_start, a);
        if (aligned < blk_start || aligned > blk_end || (blk_end - aligned) < req_size) {
            continue;
        }

        const uint64_t prefix = aligned - blk_start;
        const uint64_t suffix = blk_end - (aligned + req_size);

        std::vector<htp_ext_vram_block> replacement;
        if (prefix > 0) {
            replacement.push_back({ blk_start, prefix, 0, false });
        }
        replacement.push_back({ aligned, req_size, flags, true });
        if (suffix > 0) {
            replacement.push_back({ aligned + req_size, suffix, 0, false });
        }

        blocks_.erase(blocks_.begin() + (ptrdiff_t) i);
        blocks_.insert(blocks_.begin() + (ptrdiff_t) i, replacement.begin(), replacement.end());

        used_bytes_ += req_size;
        if (used_bytes_ > peak_used_bytes_) {
            peak_used_bytes_ = used_bytes_;
        }
        if ((flags & HTP_EXT_MEM_WEIGHT_RESIDENT) != 0) {
            resident_weight_bytes_ += req_size;
        }
        return aligned;
    }

    return 0;
}

bool htp_ext_vram_allocator::free(uint64_t addr) {
    for (size_t i = 0; i < blocks_.size(); ++i) {
        if (blocks_[i].used && blocks_[i].addr == addr) {
            used_bytes_ -= blocks_[i].size;
            if ((blocks_[i].flags & HTP_EXT_MEM_WEIGHT_RESIDENT) != 0) {
                resident_weight_bytes_ -= blocks_[i].size;
            }
            blocks_[i].used  = false;
            blocks_[i].flags = 0;

            if (i + 1 < blocks_.size() && !blocks_[i + 1].used) {
                blocks_[i].size += blocks_[i + 1].size;
                blocks_.erase(blocks_.begin() + (ptrdiff_t) (i + 1));
            }
            if (i > 0 && !blocks_[i - 1].used) {
                blocks_[i - 1].size += blocks_[i].size;
                blocks_.erase(blocks_.begin() + (ptrdiff_t) i);
            }
            return true;
        }
    }
    return false;
}

size_t htp_ext_compressed_nbytes(size_t n_elems, htp_ext_comp_mode mode) {
    switch (mode) {
        case HTP_EXT_COMP_F16:
            return n_elems * sizeof(uint16_t);
        case HTP_EXT_COMP_Q8_0: {
            // 34 bytes per 32-element block: 2B fp16 scale + 32B int8 quants
            const size_t n_blocks = (n_elems + 31u) / 32u;
            return n_blocks * 34u;
        }
        case HTP_EXT_COMP_KV2_TURBO: {
            const size_t n_blocks = (n_elems + 31u) / 32u;
            return n_blocks * sizeof(htp_ext_kv_block_2bit);
        }
        case HTP_EXT_COMP_KV2_QJL: {
            const size_t n_blocks = (n_elems + 31u) / 32u;
            return n_blocks * sizeof(htp_ext_kv_block_2bit_qjl);
        }
        case HTP_EXT_COMP_W158A4: {
            // 20 bytes per 32-element block: 2B fp16 scale + 2B fp16 min + 16B packed 4-bit codes
            const size_t n_blocks = (n_elems + 31u) / 32u;
            return n_blocks * 20u;
        }
        case HTP_EXT_COMP_KV2_KITTY: {
            // 26 bytes per 64-element block: 2B d + 2B m + 2B outlier idx + 4B FP16 outliers + 16B 2-bit bulk
            const size_t n_blocks = (n_elems + 63u) / 64u;
            return n_blocks * 26u;
        }
        case HTP_EXT_COMP_KV_SPLITZIP:
            return htp_ext_kv_splitzip_max_bytes(n_elems);
        case HTP_EXT_COMP_NONE:
        default:
            return n_elems * sizeof(float);
    }
}

size_t htp_ext_compress_f32(const float * src, size_t n_elems, htp_ext_comp_mode mode, uint8_t * dst, size_t dst_cap) {
    const size_t needed = htp_ext_compressed_nbytes(n_elems, mode);
    if (!src || !dst || dst_cap < needed) {
        return 0;
    }

    switch (mode) {
        case HTP_EXT_COMP_NONE:
            std::memcpy(dst, src, needed);
            return needed;

        case HTP_EXT_COMP_F16: {
            uint16_t * out = reinterpret_cast<uint16_t *>(dst);
            for (size_t i = 0; i < n_elems; ++i) {
                out[i] = ggml_fp32_to_fp16(src[i]);
            }
            return needed;
        }

        case HTP_EXT_COMP_Q8_0: {
            const size_t n_blocks = (n_elems + 31u) / 32u;
            for (size_t b = 0; b < n_blocks; ++b) {
                const size_t base = b * 32u;
                const size_t cnt  = (std::min)(size_t(32u), n_elems - base);
                float amax = 0.0f;
                for (size_t j = 0; j < cnt; ++j) {
                    const float a = std::fabs(src[base + j]);
                    if (a > amax) {
                        amax = a;
                    }
                }
                const float d  = amax / 127.0f;
                const float id = d > 0.0f ? (1.0f / d) : 0.0f;
                const uint16_t d_fp16 = ggml_fp32_to_fp16(d);

                uint8_t * blk = dst + b * 34u;
                std::memcpy(blk, &d_fp16, sizeof(uint16_t));
                int8_t * qs = reinterpret_cast<int8_t *>(blk + 2u);
                for (size_t j = 0; j < cnt; ++j) {
                    long q = std::lround(src[base + j] * id);
                    if (q > 127) {
                        q = 127;
                    } else if (q < -127) {
                        q = -127;
                    }
                    qs[j] = (int8_t) q;
                }
                for (size_t j = cnt; j < 32u; ++j) {
                    qs[j] = 0;
                }
            }
            return needed;
        }

        case HTP_EXT_COMP_KV2_TURBO: {
            const size_t n_blocks = (n_elems + 31u) / 32u;
            for (size_t b = 0; b < n_blocks; ++b) {
                const size_t base = b * 32u;
                const size_t cnt  = (std::min)(size_t(32u), n_elems - base);
                float buf[32] = {};
                std::memcpy(buf, src + base, cnt * sizeof(float));
                htp_ext_kv_block_2bit blk;
                htp_ext_kv_quant_2bit_block(buf, &blk, nullptr, true);
                std::memcpy(dst + b * sizeof(blk), &blk, sizeof(blk));
            }
            return needed;
        }

        case HTP_EXT_COMP_KV2_QJL: {
            const size_t n_blocks = (n_elems + 31u) / 32u;
            for (size_t b = 0; b < n_blocks; ++b) {
                const size_t base = b * 32u;
                const size_t cnt  = (std::min)(size_t(32u), n_elems - base);
                float buf[32] = {};
                std::memcpy(buf, src + base, cnt * sizeof(float));
                htp_ext_kv_block_2bit_qjl blk;
                htp_ext_kv_quant_2bit_qjl_block(buf, (uint32_t) b, &blk);
                std::memcpy(dst + b * sizeof(blk), &blk, sizeof(blk));
            }
            return needed;
        }

        case HTP_EXT_COMP_W158A4: {
            // BitPrefill W1.58A4: FWHT32 outlier smoothing + group-32 asymmetric INT4
            const size_t n_blocks = (n_elems + 31u) / 32u;
            for (size_t b = 0; b < n_blocks; ++b) {
                const size_t base = b * 32u;
                const size_t cnt  = (std::min)(size_t(32u), n_elems - base);
                float buf[32] = {};
                std::memcpy(buf, src + base, cnt * sizeof(float));
                htp_ext_fwht32_inplace(buf);

                float vmin = buf[0];
                float vmax = buf[0];
                for (size_t j = 1; j < 32u; ++j) {
                    if (buf[j] < vmin) vmin = buf[j];
                    if (buf[j] > vmax) vmax = buf[j];
                }
                const float raw_d     = (vmax - vmin) / 15.0f;
                const uint16_t d_f16  = ggml_fp32_to_fp16(raw_d);
                const uint16_t m_f16  = ggml_fp32_to_fp16(vmin);
                const float d         = ggml_fp16_to_fp32(d_f16);
                const float m         = ggml_fp16_to_fp32(m_f16);
                const float inv_d     = d > 0.0f ? (1.0f / d) : 0.0f;

                uint8_t * blk = dst + b * 20u;
                std::memcpy(blk,      &d_f16, sizeof(uint16_t));
                std::memcpy(blk + 2u, &m_f16, sizeof(uint16_t));
                uint8_t * qs = blk + 4u;
                for (size_t j = 0; j < 16u; ++j) {
                    long q0 = std::lround((buf[2u * j]      - m) * inv_d);
                    long q1 = std::lround((buf[2u * j + 1u] - m) * inv_d);
                    if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                    if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                    qs[j] = (uint8_t) ((q0 & 0x0f) | ((q1 & 0x0f) << 4));
                }
            }
            return needed;
        }

        case HTP_EXT_COMP_KV2_KITTY: {
            // Kitty (arXiv:2511.18643): dynamic top-2 FP16 outlier boost + asymmetric 2-bit bulk
            const size_t n_blocks = (n_elems + 63u) / 64u;
            for (size_t b = 0; b < n_blocks; ++b) {
                const size_t base = b * 64u;
                const size_t cnt  = (std::min)(size_t(64u), n_elems - base);
                float vals[64] = {};
                for (size_t j = 0; j < cnt; ++j) {
                    const float v = src[base + j];
                    vals[j] = std::isfinite(v) ? v : 0.0f;
                }

                // Select top-2 outlier channels by magnitude within active elements
                uint8_t idx0 = 0xffu;
                uint8_t idx1 = 0xffu;
                float   abs0 = -1.0f;
                float   abs1 = -1.0f;
                for (size_t j = 0; j < cnt; ++j) {
                    const float a = std::fabs(vals[j]);
                    if (a > abs0) {
                        abs1 = abs0;
                        idx1 = idx0;
                        abs0 = a;
                        idx0 = (uint8_t) j;
                    } else if (a > abs1) {
                        abs1 = a;
                        idx1 = (uint8_t) j;
                    }
                }

                // Compute bulk [vmin, vmax] excluding the boosted outlier channels
                float vmin = 0.0f;
                float vmax = 0.0f;
                bool  have_bulk = false;
                for (size_t j = 0; j < cnt; ++j) {
                    if ((uint8_t) j == idx0 || (uint8_t) j == idx1) {
                        continue;
                    }
                    if (!have_bulk) {
                        vmin = vmax = vals[j];
                        have_bulk = true;
                    } else {
                        if (vals[j] < vmin) vmin = vals[j];
                        if (vals[j] > vmax) vmax = vals[j];
                    }
                }

                const float    raw_d   = have_bulk ? ((vmax - vmin) / 3.0f) : 0.0f;
                const uint16_t d_f16   = ggml_fp32_to_fp16(raw_d);
                const uint16_t m_f16   = ggml_fp32_to_fp16(vmin);
                const float    d       = ggml_fp16_to_fp32(d_f16);
                const float    m       = ggml_fp16_to_fp32(m_f16);
                const float    inv_d   = d > 0.0f ? (1.0f / d) : 0.0f;
                const uint16_t v0_f16  = idx0 < 64u ? ggml_fp32_to_fp16(vals[idx0]) : 0u;
                const uint16_t v1_f16  = idx1 < 64u ? ggml_fp32_to_fp16(vals[idx1]) : 0u;

                uint8_t * blk = dst + b * 26u;
                std::memcpy(blk + 0u, &d_f16,  sizeof(uint16_t));
                std::memcpy(blk + 2u, &m_f16,  sizeof(uint16_t));
                blk[4] = idx0;
                blk[5] = idx1;
                std::memcpy(blk + 6u, &v0_f16, sizeof(uint16_t));
                std::memcpy(blk + 8u, &v1_f16, sizeof(uint16_t));

                uint8_t * qs = blk + 10u;
                std::memset(qs, 0, 16u);
                for (size_t j = 0; j < cnt; ++j) {
                    if ((uint8_t) j == idx0 || (uint8_t) j == idx1) {
                        continue;
                    }
                    long q = std::lround((vals[j] - m) * inv_d);
                    if (q < 0) q = 0; else if (q > 3) q = 3;
                    qs[j >> 2] |= (uint8_t) ((q & 3) << ((j & 3u) * 2u));
                }
            }
            return needed;
        }

        case HTP_EXT_COMP_KV_SPLITZIP: {
            std::vector<uint16_t> f16(n_elems);
            for (size_t i = 0; i < n_elems; ++i) {
                f16[i] = ggml_fp32_to_fp16(src[i]);
            }
            return htp_ext_kv_splitzip_encode_u16(f16.data(), n_elems, false, dst, dst_cap);
        }

        default:
            return 0;
    }
}

bool htp_ext_decompress_f32(const uint8_t * src, size_t src_bytes, size_t n_elems, htp_ext_comp_mode mode, float * dst) {
    const size_t needed = htp_ext_compressed_nbytes(n_elems, mode);
    if (!src || !dst || (mode != HTP_EXT_COMP_KV_SPLITZIP && src_bytes < needed)) {
        return false;
    }

    switch (mode) {
        case HTP_EXT_COMP_NONE:
            std::memcpy(dst, src, needed);
            return true;

        case HTP_EXT_COMP_F16: {
            const uint16_t * in = reinterpret_cast<const uint16_t *>(src);
            for (size_t i = 0; i < n_elems; ++i) {
                dst[i] = ggml_fp16_to_fp32(in[i]);
            }
            return true;
        }

        case HTP_EXT_COMP_Q8_0: {
            const size_t n_blocks = (n_elems + 31u) / 32u;
            for (size_t b = 0; b < n_blocks; ++b) {
                const size_t base = b * 32u;
                const size_t cnt  = (std::min)(size_t(32u), n_elems - base);
                const uint8_t * blk = src + b * 34u;
                uint16_t d_fp16 = 0;
                std::memcpy(&d_fp16, blk, sizeof(uint16_t));
                const float d = ggml_fp16_to_fp32(d_fp16);
                const int8_t * qs = reinterpret_cast<const int8_t *>(blk + 2u);
                for (size_t j = 0; j < cnt; ++j) {
                    dst[base + j] = (float) qs[j] * d;
                }
            }
            return true;
        }

        case HTP_EXT_COMP_KV2_TURBO: {
            const size_t n_blocks = (n_elems + 31u) / 32u;
            for (size_t b = 0; b < n_blocks; ++b) {
                const size_t base = b * 32u;
                const size_t cnt  = (std::min)(size_t(32u), n_elems - base);
                htp_ext_kv_block_2bit blk;
                std::memcpy(&blk, src + b * sizeof(blk), sizeof(blk));
                float tmp[32];
                htp_ext_kv_dequant_2bit_block(&blk, tmp, true);
                std::memcpy(dst + base, tmp, cnt * sizeof(float));
            }
            return true;
        }

        case HTP_EXT_COMP_KV2_QJL: {
            const size_t n_blocks = (n_elems + 31u) / 32u;
            for (size_t b = 0; b < n_blocks; ++b) {
                const size_t base = b * 32u;
                const size_t cnt  = (std::min)(size_t(32u), n_elems - base);
                htp_ext_kv_block_2bit_qjl qblk;
                std::memcpy(&qblk, src + b * sizeof(qblk), sizeof(qblk));
                htp_ext_kv_block_2bit base_blk;
                base_blk.rms_f16 = qblk.rms_f16;
                std::memcpy(base_blk.qs, qblk.qs, sizeof(base_blk.qs));
                float tmp[32];
                htp_ext_kv_dequant_2bit_block(&base_blk, tmp, true);
                std::memcpy(dst + base, tmp, cnt * sizeof(float));
            }
            return true;
        }

        case HTP_EXT_COMP_W158A4: {
            const size_t n_blocks = (n_elems + 31u) / 32u;
            for (size_t b = 0; b < n_blocks; ++b) {
                const size_t base = b * 32u;
                const size_t cnt  = (std::min)(size_t(32u), n_elems - base);
                const uint8_t * blk = src + b * 20u;
                uint16_t d_f16 = 0;
                uint16_t m_f16 = 0;
                std::memcpy(&d_f16, blk,      sizeof(uint16_t));
                std::memcpy(&m_f16, blk + 2u, sizeof(uint16_t));
                const float d = ggml_fp16_to_fp32(d_f16);
                const float m = ggml_fp16_to_fp32(m_f16);
                const uint8_t * qs = blk + 4u;
                float tmp[32];
                for (size_t j = 0; j < 16u; ++j) {
                    tmp[2u * j]      = m + (float) (qs[j] & 0x0fu) * d;
                    tmp[2u * j + 1u] = m + (float) (qs[j] >> 4)    * d;
                }
                htp_ext_fwht32_inplace(tmp);
                std::memcpy(dst + base, tmp, cnt * sizeof(float));
            }
            return true;
        }

        case HTP_EXT_COMP_KV2_KITTY: {
            const size_t n_blocks = (n_elems + 63u) / 64u;
            for (size_t b = 0; b < n_blocks; ++b) {
                const size_t base = b * 64u;
                const size_t cnt  = (std::min)(size_t(64u), n_elems - base);
                const uint8_t * blk = src + b * 26u;
                uint16_t d_f16 = 0, m_f16 = 0, v0_f16 = 0, v1_f16 = 0;
                std::memcpy(&d_f16,  blk + 0u, sizeof(uint16_t));
                std::memcpy(&m_f16,  blk + 2u, sizeof(uint16_t));
                const uint8_t idx0 = blk[4];
                const uint8_t idx1 = blk[5];
                std::memcpy(&v0_f16, blk + 6u, sizeof(uint16_t));
                std::memcpy(&v1_f16, blk + 8u, sizeof(uint16_t));

                const float d = ggml_fp16_to_fp32(d_f16);
                const float m = ggml_fp16_to_fp32(m_f16);
                const uint8_t * qs = blk + 10u;
                for (size_t j = 0; j < cnt; ++j) {
                    const uint8_t q = (uint8_t) ((qs[j >> 2] >> ((j & 3u) * 2u)) & 3u);
                    dst[base + j] = m + (float) q * d;
                }
                if (idx0 < cnt) {
                    dst[base + idx0] = ggml_fp16_to_fp32(v0_f16);
                }
                if (idx1 < cnt && idx1 != idx0) {
                    dst[base + idx1] = ggml_fp16_to_fp32(v1_f16);
                }
            }
            return true;
        }

        case HTP_EXT_COMP_KV_SPLITZIP: {
            std::vector<uint16_t> f16(n_elems);
            bool is_bf16 = false;
            if (!htp_ext_kv_splitzip_decode_u16(src, src_bytes, f16.data(), n_elems, &is_bf16)) {
                return false;
            }
            for (size_t i = 0; i < n_elems; ++i) {
                dst[i] = is_bf16 ? htp_ext_kv_detail::bf16_bits_to_f32(f16[i])
                                 : ggml_fp16_to_fp32(f16[i]);
            }
            return true;
        }

        default:
            return false;
    }
}

size_t htp_ext_kv_splitzip_compress_u16(const uint16_t * src, size_t n_elems, bool is_bf16, uint8_t * dst, size_t dst_cap) {
    return htp_ext_kv_splitzip_encode_u16(src, n_elems, is_bf16, dst, dst_cap);
}

bool htp_ext_kv_splitzip_decompress_u16(const uint8_t * src, size_t src_bytes, uint16_t * dst, size_t n_elems, bool * is_bf16_out) {
    return htp_ext_kv_splitzip_decode_u16(src, src_bytes, dst, n_elems, is_bf16_out);
}

bool htp_ext_kv_qjl_dot_f32(
    const float * q,
    const uint8_t * wire_k,
    size_t wire_bytes,
    size_t n_elems,
    uint32_t seed_base,
    float * out_dot) {
    const size_t needed = htp_ext_compressed_nbytes(n_elems, HTP_EXT_COMP_KV2_QJL);
    if (!q || !wire_k || !out_dot || wire_bytes < needed) {
        return false;
    }
    const size_t n_blocks = (n_elems + 31u) / 32u;
    double total = 0.0;
    for (size_t b = 0; b < n_blocks; ++b) {
        const size_t base = b * 32u;
        const size_t cnt  = (std::min)(size_t(32u), n_elems - base);
        float q_blk[32] = {};
        std::memcpy(q_blk, q + base, cnt * sizeof(float));
        htp_ext_kv_block_2bit_qjl blk;
        std::memcpy(&blk, wire_k + b * sizeof(blk), sizeof(blk));
        total += (double) htp_ext_kv_dot_2bit_qjl_block(q_blk, &blk, seed_base ^ (uint32_t) b);
    }
    *out_dot = (float) total;
    return true;
}

bool htp_ext_kv_kitty_dot_f32(
    const float * q,
    const uint8_t * wire_k,
    size_t wire_bytes,
    size_t n_elems,
    float * out_dot) {
    const size_t needed = htp_ext_compressed_nbytes(n_elems, HTP_EXT_COMP_KV2_KITTY);
    if (!q || !wire_k || !out_dot || wire_bytes < needed) {
        return false;
    }
    const size_t n_blocks = (n_elems + 63u) / 64u;
    double total = 0.0;
    for (size_t b = 0; b < n_blocks; ++b) {
        const size_t base = b * 64u;
        const size_t cnt  = (std::min)(size_t(64u), n_elems - base);
        const uint8_t * blk = wire_k + b * 26u;
        uint16_t d_f16 = 0, m_f16 = 0, v0_f16 = 0, v1_f16 = 0;
        std::memcpy(&d_f16,  blk + 0u, sizeof(uint16_t));
        std::memcpy(&m_f16,  blk + 2u, sizeof(uint16_t));
        const uint8_t idx0 = blk[4];
        const uint8_t idx1 = blk[5];
        std::memcpy(&v0_f16, blk + 6u, sizeof(uint16_t));
        std::memcpy(&v1_f16, blk + 8u, sizeof(uint16_t));

        const double d = (double) ggml_fp16_to_fp32(d_f16);
        const double m = (double) ggml_fp16_to_fp32(m_f16);
        const uint8_t * qs = blk + 10u;

        double q_sum  = 0.0;
        double qk_sum = 0.0;
        for (size_t j = 0; j < cnt; ++j) {
            if ((uint8_t) j == idx0 || (uint8_t) j == idx1) {
                continue;
            }
            const double qj = (double) q[base + j];
            const uint8_t code = (uint8_t) ((qs[j >> 2] >> ((j & 3u) * 2u)) & 3u);
            q_sum  += qj;
            qk_sum += qj * (double) code;
        }
        total += m * q_sum + d * qk_sum;
        if (idx0 < cnt) {
            total += (double) q[base + idx0] * (double) ggml_fp16_to_fp32(v0_f16);
        }
        if (idx1 < cnt && idx1 != idx0) {
            total += (double) q[base + idx1] * (double) ggml_fp16_to_fp32(v1_f16);
        }
    }
    *out_dot = (float) total;
    return true;
}

static constexpr uint64_t HTP_EXT_SIM_BASE_ADDR = 0x100000000ULL;

htp_ext_loopback_device::htp_ext_loopback_device(
    const htp_ext_npu_caps & caps,
    size_t sim_backing_bytes,
    size_t n_slots,
    size_t slot_bytes)
    : caps_(caps),
      vram_(HTP_EXT_SIM_BASE_ADDR, sim_backing_bytes, 128),
      backing_(sim_backing_bytes, 0),
      ring_(n_slots > 0 ? n_slots : 1) {
    for (auto & s : ring_) {
        s.buf.resize(slot_bytes > 0 ? slot_bytes : 4096);
    }
}

uint64_t htp_ext_loopback_device::alloc_device(uint64_t size, uint64_t align, uint32_t flags) {
    return vram_.alloc(size, align, flags);
}

bool htp_ext_loopback_device::free_device(uint64_t dev_addr) {
    return vram_.free(dev_addr);
}

size_t htp_ext_loopback_device::acquire_slot(size_t needed_bytes) {
    const size_t idx = next_slot_ % ring_.size();
    next_slot_++;
    if (ring_[idx].buf.size() < needed_bytes) {
        ring_[idx].buf.resize(align_up_u64(needed_bytes, 128));
    }
    ring_[idx].in_use = true;
    ring_[idx].ticket = next_ticket_++;
    return idx;
}

size_t htp_ext_loopback_device::backing_offset(uint64_t dev_addr, size_t nbytes) const {
    if (dev_addr < HTP_EXT_SIM_BASE_ADDR) {
        return SIZE_MAX;
    }
    const uint64_t off = dev_addr - HTP_EXT_SIM_BASE_ADDR;
    if (off > backing_.size() || nbytes > backing_.size() - off) {
        return SIZE_MAX;
    }
    return (size_t) off;
}

uint64_t htp_ext_loopback_device::submit_h2d_raw(uint64_t dev_addr, const void * host_src, size_t nbytes) {
    const size_t off = backing_offset(dev_addr, nbytes);
    if (!host_src || off == SIZE_MAX) {
        return 0;
    }
    const size_t slot = acquire_slot(nbytes);
    std::memcpy(ring_[slot].buf.data(), host_src, nbytes);
    std::memcpy(backing_.data() + off, ring_[slot].buf.data(), nbytes);

    stats_.h2d_bytes      += nbytes;
    stats_.h2d_wire_bytes += nbytes;
    stats_.n_transfers    += 1;
    if (caps_.link_bw_gbps > 0.0) {
        stats_.est_link_time_us += caps_.link_rtt_us + ((double) nbytes / (caps_.link_bw_gbps * 1e3));
    }
    return ring_[slot].ticket;
}

uint64_t htp_ext_loopback_device::submit_d2h_raw(void * host_dst, uint64_t dev_addr, size_t nbytes) {
    const size_t off = backing_offset(dev_addr, nbytes);
    if (!host_dst || off == SIZE_MAX) {
        return 0;
    }
    const size_t slot = acquire_slot(nbytes);
    std::memcpy(ring_[slot].buf.data(), backing_.data() + off, nbytes);
    std::memcpy(host_dst, ring_[slot].buf.data(), nbytes);

    stats_.d2h_bytes      += nbytes;
    stats_.d2h_wire_bytes += nbytes;
    stats_.n_transfers    += 1;
    if (caps_.link_bw_gbps > 0.0) {
        stats_.est_link_time_us += caps_.link_rtt_us + ((double) nbytes / (caps_.link_bw_gbps * 1e3));
    }
    return ring_[slot].ticket;
}

uint64_t htp_ext_loopback_device::submit_h2d_f32(uint64_t dev_addr, const float * host_src, size_t n_elems, htp_ext_comp_mode comp) {
    const size_t raw_bytes  = n_elems * sizeof(float);
    const size_t wire_bytes = htp_ext_compressed_nbytes(n_elems, comp);
    const size_t off        = backing_offset(dev_addr, raw_bytes);
    if (!host_src || off == SIZE_MAX) {
        return 0;
    }
    const size_t slot = acquire_slot(wire_bytes);
    if (htp_ext_compress_f32(host_src, n_elems, comp, ring_[slot].buf.data(), ring_[slot].buf.size()) != wire_bytes) {
        return 0;
    }
    if (!htp_ext_decompress_f32(ring_[slot].buf.data(), wire_bytes, n_elems, comp, reinterpret_cast<float *>(backing_.data() + off))) {
        return 0;
    }

    stats_.h2d_bytes      += raw_bytes;
    stats_.h2d_wire_bytes += wire_bytes;
    stats_.n_transfers    += 1;
    if (caps_.link_bw_gbps > 0.0) {
        stats_.est_link_time_us += caps_.link_rtt_us + ((double) wire_bytes / (caps_.link_bw_gbps * 1e3));
    }
    return ring_[slot].ticket;
}

uint64_t htp_ext_loopback_device::submit_d2h_f32(float * host_dst, uint64_t dev_addr, size_t n_elems, htp_ext_comp_mode comp) {
    const size_t raw_bytes  = n_elems * sizeof(float);
    const size_t wire_bytes = htp_ext_compressed_nbytes(n_elems, comp);
    const size_t off        = backing_offset(dev_addr, raw_bytes);
    if (!host_dst || off == SIZE_MAX) {
        return 0;
    }
    const size_t slot = acquire_slot(wire_bytes);
    if (htp_ext_compress_f32(reinterpret_cast<const float *>(backing_.data() + off), n_elems, comp, ring_[slot].buf.data(), ring_[slot].buf.size()) != wire_bytes) {
        return 0;
    }
    if (!htp_ext_decompress_f32(ring_[slot].buf.data(), wire_bytes, n_elems, comp, host_dst)) {
        return 0;
    }

    stats_.d2h_bytes      += raw_bytes;
    stats_.d2h_wire_bytes += wire_bytes;
    stats_.n_transfers    += 1;
    if (caps_.link_bw_gbps > 0.0) {
        stats_.est_link_time_us += caps_.link_rtt_us + ((double) wire_bytes / (caps_.link_bw_gbps * 1e3));
    }
    return ring_[slot].ticket;
}

bool htp_ext_loopback_device::wait_ticket(uint64_t ticket) {
    if (ticket == 0) {
        return false;
    }
    for (auto & s : ring_) {
        if (s.ticket == ticket) {
            s.in_use = false;
            return true;
        }
    }
    return ticket < next_ticket_;
}

static double comp_ratio(htp_ext_comp_mode mode) {
    switch (mode) {
        case HTP_EXT_COMP_F16:       return 0.5;
        case HTP_EXT_COMP_Q8_0:      return 34.0 / 128.0;
        case HTP_EXT_COMP_KV2_TURBO: return (double) sizeof(htp_ext_kv_block_2bit) / 128.0;
        case HTP_EXT_COMP_KV2_QJL:   return (double) sizeof(htp_ext_kv_block_2bit_qjl) / 128.0;
        case HTP_EXT_COMP_W158A4:      return 20.0 / 128.0;
        case HTP_EXT_COMP_KV2_KITTY:   return 26.0 / 256.0;
        case HTP_EXT_COMP_KV_SPLITZIP: return 0.5 / 1.14; // lossless FP16 SplitZip (~2.28x vs F32)
        case HTP_EXT_COMP_NONE:
        default:                     return 1.0;
    }
}

htp_ext_split_plan htp_ext_plan_split(
    const htp_ext_npu_caps & local_caps,
    const std::vector<htp_ext_npu_caps> & ext_caps,
    const htp_ext_workload_desc & wl) {
    htp_ext_split_plan plan;
    plan.ext_layers.assign(ext_caps.size(), 0);
    if (wl.n_layers == 0) {
        return plan;
    }

    // Reserve 20% headroom for activations, scratch and runtime metadata
    const uint64_t per_layer_bytes = wl.layer_weight_bytes + wl.kv_bytes_per_layer_tok * (uint64_t) wl.n_ctx;
    const uint64_t local_budget    = (uint64_t) ((double) local_caps.vram_bytes * 0.80);
    const uint32_t local_max_cap   = per_layer_bytes > 0 ? (uint32_t) (local_budget / per_layer_bytes) : wl.n_layers;

    const double local_bw    = local_caps.vram_bw_gbps > 0.0 ? local_caps.vram_bw_gbps : 76.8;
    const double total_w_gb  = (double) (wl.layer_weight_bytes * (uint64_t) wl.n_layers) / 1e9;
    const double decode_loc  = (total_w_gb / local_bw) * 1e3 * (double) wl.n_gen_tokens;
    const double prefill_loc = ((double) wl.n_prompt_tokens * (double) wl.n_layers * 0.05) / (double) (std::max)(1u, local_caps.n_hmx);
    plan.est_local_ms        = decode_loc + prefill_loc;

    if (ext_caps.empty()) {
        plan.mode         = HTP_EXT_MODE_LOCAL_ONLY;
        plan.local_layers = (std::min)(wl.n_layers, local_max_cap);
        plan.est_plan_ms  = plan.est_local_ms;
        return plan;
    }

    const double ratio = comp_ratio(wl.link_comp);
    const double xfer_tokens = (double) (wl.n_prompt_tokens + wl.n_gen_tokens);
    const double boundary_wire_bytes = (double) wl.act_bytes_per_token * ratio * xfer_tokens;

    // Distribute all layers across external NPUs weighted by (VRAM capacity, decode bandwidth)
    std::vector<uint32_t> ext_cap_layers(ext_caps.size(), 0);
    double sum_bw = 0.0;
    uint32_t total_ext_cap = 0;
    for (size_t i = 0; i < ext_caps.size(); ++i) {
        const uint64_t budget = (uint64_t) ((double) ext_caps[i].vram_bytes * 0.85);
        ext_cap_layers[i] = per_layer_bytes > 0 ? (uint32_t) (budget / per_layer_bytes) : wl.n_layers;
        total_ext_cap    += ext_cap_layers[i];
        sum_bw           += ext_caps[i].vram_bw_gbps > 0.0 ? ext_caps[i].vram_bw_gbps : local_bw;
    }

    auto assign_ext_layers = [&](uint32_t n_to_ext, std::vector<uint32_t> & counts) {
        counts.assign(ext_caps.size(), 0);
        uint32_t rem = n_to_ext;
        for (size_t i = 0; i < ext_caps.size() && rem > 0; ++i) {
            const double w = (ext_caps[i].vram_bw_gbps > 0.0 ? ext_caps[i].vram_bw_gbps : local_bw) / sum_bw;
            uint32_t want = (uint32_t) std::lround(w * (double) n_to_ext);
            if (want > ext_cap_layers[i]) {
                want = ext_cap_layers[i];
            }
            if (want > rem) {
                want = rem;
            }
            counts[i] = want;
            rem -= want;
        }
        for (size_t i = 0; i < ext_caps.size() && rem > 0; ++i) {
            const uint32_t slack = ext_cap_layers[i] - counts[i];
            const uint32_t add   = (std::min)(rem, slack);
            counts[i] += add;
            rem       -= add;
        }
        return rem == 0;
    };

    auto eval_split = [&](uint32_t n_local, const std::vector<uint32_t> & ext_n, double & out_link_ms) {
        double ms = 0.0;
        double link_ms = 0.0;
        if (n_local > 0) {
            const double w_gb = (double) (wl.layer_weight_bytes * (uint64_t) n_local) / 1e9;
            ms += (w_gb / local_bw) * 1e3 * (double) wl.n_gen_tokens;
            ms += ((double) wl.n_prompt_tokens * (double) n_local * 0.05) / (double) (std::max)(1u, local_caps.n_hmx);
        }
        uint32_t active_ext = 0;
        for (size_t i = 0; i < ext_caps.size(); ++i) {
            if (ext_n[i] == 0) {
                continue;
            }
            active_ext++;
            const double bw = ext_caps[i].vram_bw_gbps > 0.0 ? ext_caps[i].vram_bw_gbps : local_bw;
            const double w_gb = (double) (wl.layer_weight_bytes * (uint64_t) ext_n[i]) / 1e9;
            ms += (w_gb / bw) * 1e3 * (double) wl.n_gen_tokens;
            ms += ((double) wl.n_prompt_tokens * (double) ext_n[i] * 0.05) / (double) (std::max)(1u, ext_caps[i].n_hmx);
        }
        if (active_ext > 0) {
            // Two crossings (H2D entry + D2H return) plus inter-card hops if >1 external NPU
            const uint32_t hops = active_ext + 1u;
            const double link_bw = ext_caps[0].link_bw_gbps > 0.0 ? ext_caps[0].link_bw_gbps : 8.0;
            const double rtt_ms  = (ext_caps[0].link_rtt_us * 1e-3) * (double) wl.n_gen_tokens;
            link_ms = (double) hops * ((boundary_wire_bytes / (link_bw * 1e6)) + rtt_ms);
            ms += link_ms;
        }
        out_link_ms = link_ms;
        return ms;
    };

    const bool fits_local = (local_max_cap >= wl.n_layers);

    // Candidate 1: local-only (only valid if model fits under local 3.8 GB ceiling)
    double best_ms = fits_local ? plan.est_local_ms : 1e30;
    plan.mode         = HTP_EXT_MODE_LOCAL_ONLY;
    plan.local_layers = fits_local ? wl.n_layers : 0;
    plan.est_plan_ms  = best_ms;
    plan.est_link_ms  = 0.0;

    // Candidate 2: offload all layers to external NPU(s)
    if (total_ext_cap >= wl.n_layers) {
        std::vector<uint32_t> cand_ext;
        if (assign_ext_layers(wl.n_layers, cand_ext)) {
            double link_ms = 0.0;
            const double ms = eval_split(0, cand_ext, link_ms);
            if (ms < best_ms) {
                best_ms           = ms;
                plan.mode         = (wl.n_prompt_tokens >= 1024 && ext_caps[0].n_hmx >= 4 * local_caps.n_hmx)
                                    ? HTP_EXT_MODE_PD_DISAGG
                                    : HTP_EXT_MODE_OFFLOAD_ALL;
                plan.local_layers = 0;
                plan.ext_layers   = cand_ext;
                plan.est_plan_ms  = ms;
                plan.est_link_ms  = link_ms;
            }
        }
    }

    // Candidate 3: pipeline split between local HTP0 and external NPU(s)
    const uint32_t max_loc = (std::min)(local_max_cap, wl.n_layers > 1 ? wl.n_layers - 1 : 0);
    for (uint32_t n_loc = 1; n_loc <= max_loc; ++n_loc) {
        const uint32_t n_ext = wl.n_layers - n_loc;
        if (n_ext > total_ext_cap) {
            continue;
        }
        std::vector<uint32_t> cand_ext;
        if (!assign_ext_layers(n_ext, cand_ext)) {
            continue;
        }
        double link_ms = 0.0;
        const double ms = eval_split(n_loc, cand_ext, link_ms);
        if (ms < best_ms) {
            best_ms           = ms;
            plan.mode         = HTP_EXT_MODE_PIPELINE_SPLIT;
            plan.local_layers = n_loc;
            plan.ext_layers   = cand_ext;
            plan.est_plan_ms  = ms;
            plan.est_link_ms  = link_ms;
        }
    }

    return plan;
}

bool htp_ext_ring_allreduce_f32(
    std::vector<std::vector<float>> & rank_buffers,
    htp_ext_comp_mode wire_comp,
    uint64_t * out_wire_bytes) {
    const size_t nranks = rank_buffers.size();
    if (nranks == 0) {
        return false;
    }
    const size_t n = rank_buffers[0].size();
    for (size_t r = 1; r < nranks; ++r) {
        if (rank_buffers[r].size() != n) {
            return false;
        }
    }
    if (out_wire_bytes) {
        *out_wire_bytes = 0;
    }
    if (nranks == 1 || n == 0) {
        return true;
    }

    // Partition [0, n) into nranks contiguous chunks
    std::vector<size_t> chunk_start(nranks + 1, 0);
    for (size_t r = 0; r < nranks; ++r) {
        chunk_start[r + 1] = ((r + 1) * n) / nranks;
    }

    uint64_t wire_total = 0;
    std::vector<uint8_t> wire_buf;
    std::vector<float>   recv_f32;

    // Phase 1: Ring Reduce-Scatter (nranks - 1 steps)
    for (size_t step = 0; step + 1 < nranks; ++step) {
        std::vector<std::vector<float>> incoming(nranks);
        for (size_t r = 0; r < nranks; ++r) {
            const size_t chunk = (r + nranks - step) % nranks;
            const size_t beg   = chunk_start[chunk];
            const size_t cnt   = chunk_start[chunk + 1] - beg;
            if (cnt == 0) {
                continue;
            }
            const size_t wbytes = htp_ext_compressed_nbytes(cnt, wire_comp);
            wire_buf.resize(wbytes);
            if (htp_ext_compress_f32(rank_buffers[r].data() + beg, cnt, wire_comp, wire_buf.data(), wire_buf.size()) != wbytes) {
                return false;
            }
            wire_total += wbytes;

            const size_t dst_rank = (r + 1) % nranks;
            incoming[dst_rank].resize(cnt);
            if (!htp_ext_decompress_f32(wire_buf.data(), wbytes, cnt, wire_comp, incoming[dst_rank].data())) {
                return false;
            }
        }
        for (size_t dst_rank = 0; dst_rank < nranks; ++dst_rank) {
            const size_t src_rank = (dst_rank + nranks - 1) % nranks;
            const size_t chunk    = (src_rank + nranks - step) % nranks;
            const size_t beg      = chunk_start[chunk];
            const size_t cnt      = chunk_start[chunk + 1] - beg;
            for (size_t j = 0; j < cnt; ++j) {
                rank_buffers[dst_rank][beg + j] += incoming[dst_rank][j];
            }
        }
    }

    // Phase 2: Ring All-Gather (nranks - 1 steps)
    for (size_t step = 0; step + 1 < nranks; ++step) {
        std::vector<std::vector<float>> incoming(nranks);
        for (size_t r = 0; r < nranks; ++r) {
            const size_t chunk = (r + 1 + nranks - step) % nranks;
            const size_t beg   = chunk_start[chunk];
            const size_t cnt   = chunk_start[chunk + 1] - beg;
            if (cnt == 0) {
                continue;
            }
            const size_t wbytes = htp_ext_compressed_nbytes(cnt, wire_comp);
            wire_buf.resize(wbytes);
            if (htp_ext_compress_f32(rank_buffers[r].data() + beg, cnt, wire_comp, wire_buf.data(), wire_buf.size()) != wbytes) {
                return false;
            }
            wire_total += wbytes;

            const size_t dst_rank = (r + 1) % nranks;
            incoming[dst_rank].resize(cnt);
            if (!htp_ext_decompress_f32(wire_buf.data(), wbytes, cnt, wire_comp, incoming[dst_rank].data())) {
                return false;
            }
        }
        for (size_t dst_rank = 0; dst_rank < nranks; ++dst_rank) {
            const size_t src_rank = (dst_rank + nranks - 1) % nranks;
            const size_t chunk    = (src_rank + 1 + nranks - step) % nranks;
            const size_t beg      = chunk_start[chunk];
            const size_t cnt      = chunk_start[chunk + 1] - beg;
            if (cnt > 0) {
                std::memcpy(rank_buffers[dst_rank].data() + beg, incoming[dst_rank].data(), cnt * sizeof(float));
            }
        }
    }

    if (out_wire_bytes) {
        *out_wire_bytes = wire_total;
    }
    return true;
}

// ============================================================================
// Mega-OPBATCH Coalescer (PCIe/MHI Doorbell RTT Amortization)
// ============================================================================

htp_ext_mega_opbatch::htp_ext_mega_opbatch(htp_ext_loopback_device & dev, uint32_t max_ops)
    : dev_(dev), max_ops_(std::max<uint32_t>(1u, max_ops)) {
    queue_.reserve(max_ops_);
}

bool htp_ext_mega_opbatch::enqueue(const htp_ext_batch_op & op) {
    queue_.push_back(op);
    stats_.ops_enqueued++;
    if (op.needs_host_sync || queue_.size() >= max_ops_) {
        return flush() != 0;
    }
    return true;
}

uint64_t htp_ext_mega_opbatch::flush() {
    if (queue_.empty()) {
        return 0;
    }
    const uint64_t n = (uint64_t) queue_.size();
    stats_.flushes++;
    if (n > 1) {
        const uint64_t saved = n - 1;
        stats_.saved_doorbells += saved;
        stats_.est_rtt_saved_us += (double) saved * (double) dev_.caps().link_rtt_us;
    }
    queue_.clear();
    return stats_.flushes;
}

// ============================================================================
// Discrete VRAM Weight-Resident LRU Cache
// ============================================================================

htp_ext_weight_cache::htp_ext_weight_cache(htp_ext_loopback_device & dev, uint64_t budget_bytes)
    : dev_(dev), budget_bytes_(budget_bytes) {}

htp_ext_weight_cache::~htp_ext_weight_cache() {
    clear();
}

bool htp_ext_weight_cache::contains(uint64_t tensor_id) const {
    for (const auto & e : entries_) {
        if (e.tensor_id == tensor_id) {
            return true;
        }
    }
    return false;
}

bool htp_ext_weight_cache::evict_one_lru() {
    size_t victim = entries_.size();
    uint64_t oldest = UINT64_MAX;
    for (size_t i = 0; i < entries_.size(); ++i) {
        if (!entries_[i].pinned && entries_[i].last_use < oldest) {
            oldest = entries_[i].last_use;
            victim = i;
        }
    }
    if (victim == entries_.size()) {
        return false;
    }
    const entry e = entries_[victim];
    dev_.free_device(e.dev_addr);
    stats_.resident_bytes -= e.size;
    stats_.evictions++;
    entries_.erase(entries_.begin() + (ptrdiff_t) victim);
    return true;
}

uint64_t htp_ext_weight_cache::get_or_upload(uint64_t tensor_id, const void * host_data, size_t nbytes, bool pinned) {
    if (!host_data || nbytes == 0) {
        return 0;
    }
    ++clock_;
    for (auto & e : entries_) {
        if (e.tensor_id == tensor_id) {
            e.last_use = clock_;
            if (pinned) {
                e.pinned = true;
            }
            stats_.hits++;
            stats_.bytes_saved += nbytes;
            return e.dev_addr;
        }
    }

    if (nbytes > budget_bytes_) {
        return 0;
    }

    while (stats_.resident_bytes + nbytes > budget_bytes_) {
        if (!evict_one_lru()) {
            return 0;
        }
    }

    uint64_t dev_addr = 0;
    const uint32_t flags = pinned ? HTP_EXT_MEM_WEIGHT_RESIDENT : HTP_EXT_MEM_SCRATCH;
    for (;;) {
        dev_addr = dev_.alloc_device(nbytes, 128, flags);
        if (dev_addr != 0) {
            break;
        }
        if (!evict_one_lru()) {
            return 0;
        }
    }

    const uint64_t ticket = dev_.submit_h2d_raw(dev_addr, host_data, nbytes);
    if (ticket == 0 || !dev_.wait_ticket(ticket)) {
        dev_.free_device(dev_addr);
        return 0;
    }

    entry e;
    e.tensor_id = tensor_id;
    e.dev_addr  = dev_addr;
    e.size      = nbytes;
    e.last_use  = clock_;
    e.pinned    = pinned;
    entries_.push_back(e);

    stats_.misses++;
    stats_.resident_bytes += nbytes;
    return dev_addr;
}

void htp_ext_weight_cache::clear() {
    for (const auto & e : entries_) {
        dev_.free_device(e.dev_addr);
    }
    entries_.clear();
    stats_.resident_bytes = 0;
}

htp_ext_async_pipeline::htp_ext_async_pipeline(
    htp_ext_loopback_device & dev,
    size_t max_elems_per_slot,
    htp_ext_comp_mode wire_comp)
    : dev_(dev), max_elems_(max_elems_per_slot), wire_comp_(wire_comp) {
    const size_t slot_bytes = max_elems_per_slot * sizeof(float);
    for (int s = 0; s < 2; ++s) {
        slot_in_[s]  = dev_.alloc_device(slot_bytes, 128, HTP_EXT_MEM_SCRATCH);
        slot_out_[s] = dev_.alloc_device(slot_bytes, 128, HTP_EXT_MEM_SCRATCH);
    }
}

htp_ext_async_pipeline::~htp_ext_async_pipeline() {
    for (int s = 0; s < 2; ++s) {
        if (slot_in_[s]  != 0) dev_.free_device(slot_in_[s]);
        if (slot_out_[s] != 0) dev_.free_device(slot_out_[s]);
    }
}

bool htp_ext_async_pipeline::run_chained_affine(
    const std::vector<const float *> & inputs,
    const std::vector<float *> &       outputs,
    size_t                             n_elems,
    float                              scale,
    float                              bias,
    double                             est_compute_us_per_batch) {
    if (inputs.size() != outputs.size() || n_elems == 0 || n_elems > max_elems_) {
        return false;
    }
    if (slot_in_[0] == 0 || slot_in_[1] == 0 || slot_out_[0] == 0 || slot_out_[1] == 0) {
        return false;
    }
    if (inputs.empty()) {
        return true;
    }

    const size_t wire_bytes = htp_ext_compressed_nbytes(n_elems, wire_comp_);
    const double bw_gbps    = dev_.caps().link_bw_gbps > 0.0 ? dev_.caps().link_bw_gbps : 16.0;
    const double xfer_us    = dev_.caps().link_rtt_us + ((double) wire_bytes / (bw_gbps * 1e3));

    // Double-buffered ping-pong: stage batch i+1 H2D while computing batch i and reading back batch i-1 D2H
    uint64_t h2d_ticket[2] = { 0, 0 };
    uint64_t d2h_ticket[2] = { 0, 0 };

    h2d_ticket[0] = dev_.submit_h2d_f32(slot_in_[0], inputs[0], n_elems, wire_comp_);
    if (h2d_ticket[0] == 0) {
        return false;
    }

    std::vector<float> tmp_dev(n_elems);
    const size_t n_batches = inputs.size();
    for (size_t b = 0; b < n_batches; ++b) {
        const int cur = (int) (b & 1u);
        const int nxt = cur ^ 1;

        if (!dev_.wait_ticket(h2d_ticket[cur])) {
            return false;
        }

        // Prefetch next batch H2D into alternate slot
        if (b + 1 < n_batches) {
            if (d2h_ticket[nxt] != 0) {
                if (!dev_.wait_ticket(d2h_ticket[nxt])) {
                    return false;
                }
                d2h_ticket[nxt] = 0;
            }
            h2d_ticket[nxt] = dev_.submit_h2d_f32(slot_in_[nxt], inputs[b + 1], n_elems, wire_comp_);
            if (h2d_ticket[nxt] == 0) {
                return false;
            }
        }

        // Simulated device-side compute on cur slot
        const uint64_t rt = dev_.submit_d2h_f32(tmp_dev.data(), slot_in_[cur], n_elems, HTP_EXT_COMP_NONE);
        if (rt == 0 || !dev_.wait_ticket(rt)) {
            return false;
        }
        for (size_t i = 0; i < n_elems; ++i) {
            tmp_dev[i] = tmp_dev[i] * scale + bias;
        }
        const uint64_t wt = dev_.submit_h2d_f32(slot_out_[cur], tmp_dev.data(), n_elems, HTP_EXT_COMP_NONE);
        if (wt == 0 || !dev_.wait_ticket(wt)) {
            return false;
        }

        // Submit async D2H readback for cur slot
        d2h_ticket[cur] = dev_.submit_d2h_f32(outputs[b], slot_out_[cur], n_elems, wire_comp_);
        if (d2h_ticket[cur] == 0) {
            return false;
        }

        stats_.batches_completed += 1;
        stats_.wire_bytes_total  += 2u * (uint64_t) wire_bytes;
    }

    for (int s = 0; s < 2; ++s) {
        if (d2h_ticket[s] != 0 && !dev_.wait_ticket(d2h_ticket[s])) {
            return false;
        }
    }

    // Full-duplex PCIe overlaps H2D(b+1), Compute(b), and D2H(b-1):
    // steady-state step = max(xfer_us, compute_us), plus 1 fill and 1 drain stage
    const double serial_us   = (double) n_batches * (2.0 * xfer_us + est_compute_us_per_batch);
    const double step_us     = (std::max)(xfer_us, est_compute_us_per_batch);
    const double piped_us    = 2.0 * xfer_us + (double) n_batches * step_us;
    stats_.est_serial_us    += serial_us;
    stats_.est_pipelined_us += (std::min)(serial_us, piped_us);
    return true;
}

htp_ext_disagg_plan htp_ext_plan_disagg(
    const htp_ext_npu_caps & local_caps,
    const htp_ext_npu_caps & ext_caps,
    const htp_ext_workload_desc & wl) {
    htp_ext_disagg_plan best;
    best.kv_wire_comp = wl.link_comp;

    const double loc_bw   = local_caps.vram_bw_gbps > 0.0 ? local_caps.vram_bw_gbps : 76.8;
    const double ext_bw   = ext_caps.vram_bw_gbps   > 0.0 ? ext_caps.vram_bw_gbps   : loc_bw;
    const double link_bw  = ext_caps.link_bw_gbps   > 0.0 ? ext_caps.link_bw_gbps   : 16.0;
    const double loc_hmx  = (double) (std::max)(1u, local_caps.n_hmx);
    const double ext_hmx  = (double) (std::max)(1u, ext_caps.n_hmx);
    const double w_gb     = (double) (wl.layer_weight_bytes * (uint64_t) wl.n_layers) / 1e9;

    const double pre_loc  = ((double) wl.n_prompt_tokens * (double) wl.n_layers * 0.05) / loc_hmx;
    const double pre_ext  = ((double) wl.n_prompt_tokens * (double) wl.n_layers * 0.05) / ext_hmx;
    const double dec_loc  = (w_gb / loc_bw) * 1e3 * (double) wl.n_gen_tokens;
    const double dec_ext  = (w_gb / ext_bw) * 1e3 * (double) wl.n_gen_tokens;

    const double kv_raw_bytes  = (double) wl.kv_bytes_per_layer_tok * (double) wl.n_layers * (double) wl.n_prompt_tokens;
    const double kv_wire_bytes = kv_raw_bytes * comp_ratio(wl.link_comp);
    const double kv_xfer_ms    = (ext_caps.link_rtt_us * (double) wl.n_layers) / 1e3 + (kv_wire_bytes / (link_bw * 1e6));

    const uint64_t total_need = wl.layer_weight_bytes * (uint64_t) wl.n_layers +
                                wl.kv_bytes_per_layer_tok * (uint64_t) wl.n_layers * (uint64_t) wl.n_ctx;
    const bool fits_local = total_need <= (uint64_t) ((double) local_caps.vram_bytes * 0.85);
    const bool fits_ext   = total_need <= (uint64_t) ((double) ext_caps.vram_bytes * 0.85);

    best.est_all_local_ms = pre_loc + dec_loc;

    auto consider = [&](htp_ext_disagg_mode mode, double pre, double xfer, double dec) {
        const double tot = pre + xfer + dec;
        if (best.est_total_ms == 0.0 || tot < best.est_total_ms) {
            best.mode           = mode;
            best.est_prefill_ms = pre;
            best.est_kv_xfer_ms = xfer;
            best.est_decode_ms  = dec;
            best.est_total_ms   = tot;
        }
    };

    if (fits_local) {
        consider(HTP_EXT_DISAGG_ALL_LOCAL, pre_loc, 0.0, dec_loc);
    }
    if (fits_ext) {
        const double act_oh_ms = (ext_caps.link_rtt_us * (double) (1u + wl.n_gen_tokens)) / 1e3;
        consider(HTP_EXT_DISAGG_ALL_EXT, pre_ext, act_oh_ms, dec_ext);
    }
    if (fits_local && fits_ext) {
        consider(HTP_EXT_DISAGG_PREFILL_EXT, pre_ext, kv_xfer_ms, dec_loc);
        consider(HTP_EXT_DISAGG_DECODE_EXT,  pre_loc, kv_xfer_ms, dec_ext);
    }
    if (best.est_total_ms == 0.0) {
        consider(HTP_EXT_DISAGG_ALL_EXT, pre_ext, 0.0, dec_ext);
    }
    return best;
}

htp_ext_kv_handoff_ring::htp_ext_kv_handoff_ring(
    htp_ext_loopback_device & prefill_dev,
    htp_ext_loopback_device & decode_dev,
    size_t max_kv_elems_per_layer,
    htp_ext_comp_mode k_comp,
    htp_ext_comp_mode v_comp)
    : prefill_dev_(prefill_dev), decode_dev_(decode_dev), max_elems_(max_kv_elems_per_layer), k_comp_(k_comp), v_comp_(v_comp) {
    const size_t bytes = max_kv_elems_per_layer * sizeof(float);
    for (int s = 0; s < 2; ++s) {
        pre_k_[s] = prefill_dev_.alloc_device(bytes, 128, HTP_EXT_MEM_SCRATCH);
        pre_v_[s] = prefill_dev_.alloc_device(bytes, 128, HTP_EXT_MEM_SCRATCH);
        dec_k_[s] = decode_dev_.alloc_device(bytes, 128, HTP_EXT_MEM_SCRATCH);
        dec_v_[s] = decode_dev_.alloc_device(bytes, 128, HTP_EXT_MEM_SCRATCH);
    }
}

htp_ext_kv_handoff_ring::~htp_ext_kv_handoff_ring() {
    for (int s = 0; s < 2; ++s) {
        if (pre_k_[s] != 0) prefill_dev_.free_device(pre_k_[s]);
        if (pre_v_[s] != 0) prefill_dev_.free_device(pre_v_[s]);
        if (dec_k_[s] != 0) decode_dev_.free_device(dec_k_[s]);
        if (dec_v_[s] != 0) decode_dev_.free_device(dec_v_[s]);
    }
}

bool htp_ext_kv_handoff_ring::stream_layers(
    const std::vector<std::vector<float>> & src_k,
    const std::vector<std::vector<float>> & src_v,
    std::vector<std::vector<float>> & dst_k,
    std::vector<std::vector<float>> & dst_v,
    double est_prefill_layer_ms) {
    const size_t n_layers = src_k.size();
    if (!is_ready() || n_layers == 0 || src_v.size() != n_layers) {
        return false;
    }

    dst_k.resize(n_layers);
    dst_v.resize(n_layers);

    std::vector<float> host_k;
    std::vector<float> host_v;

    const double bw_gbps = (std::min)(
        prefill_dev_.caps().link_bw_gbps > 0.0 ? prefill_dev_.caps().link_bw_gbps : 16.0,
        decode_dev_.caps().link_bw_gbps  > 0.0 ? decode_dev_.caps().link_bw_gbps  : 16.0);
    const double rtt_ms = ((std::max)(prefill_dev_.caps().link_rtt_us, decode_dev_.caps().link_rtt_us)) * 1e-3;

    double total_xfer_ms = 0.0;
    double overlapped_ms = est_prefill_layer_ms;

    for (size_t l = 0; l < n_layers; ++l) {
        const size_t nk = src_k[l].size();
        const size_t nv = src_v[l].size();
        if (nk == 0 || nv == 0 || nk > max_elems_ || nv > max_elems_) {
            return false;
        }
        const int s = (int) (l & 1u);
        host_k.resize(nk);
        host_v.resize(nv);
        dst_k[l].resize(nk);
        dst_v[l].resize(nv);

        // Stage prefill KV on source card, transfer compressed over PCIe ring to decode device
        const uint64_t t_pk = prefill_dev_.submit_h2d_f32(pre_k_[s], src_k[l].data(), nk, HTP_EXT_COMP_NONE);
        const uint64_t t_pv = prefill_dev_.submit_h2d_f32(pre_v_[s], src_v[l].data(), nv, HTP_EXT_COMP_NONE);
        if (!prefill_dev_.wait_ticket(t_pk) || !prefill_dev_.wait_ticket(t_pv)) {
            return false;
        }
        const uint64_t t_rk = prefill_dev_.submit_d2h_f32(host_k.data(), pre_k_[s], nk, k_comp_);
        const uint64_t t_rv = prefill_dev_.submit_d2h_f32(host_v.data(), pre_v_[s], nv, v_comp_);
        if (!prefill_dev_.wait_ticket(t_rk) || !prefill_dev_.wait_ticket(t_rv)) {
            return false;
        }
        const uint64_t t_dk = decode_dev_.submit_h2d_f32(dec_k_[s], host_k.data(), nk, k_comp_);
        const uint64_t t_dv = decode_dev_.submit_h2d_f32(dec_v_[s], host_v.data(), nv, v_comp_);
        if (!decode_dev_.wait_ticket(t_dk) || !decode_dev_.wait_ticket(t_dv)) {
            return false;
        }
        const uint64_t t_ok = decode_dev_.submit_d2h_f32(dst_k[l].data(), dec_k_[s], nk, HTP_EXT_COMP_NONE);
        const uint64_t t_ov = decode_dev_.submit_d2h_f32(dst_v[l].data(), dec_v_[s], nv, HTP_EXT_COMP_NONE);
        if (!decode_dev_.wait_ticket(t_ok) || !decode_dev_.wait_ticket(t_ov)) {
            return false;
        }

        const size_t raw_b  = (nk + nv) * sizeof(float);
        const size_t wire_b = htp_ext_compressed_nbytes(nk, k_comp_) + htp_ext_compressed_nbytes(nv, v_comp_);
        const double xfer_ms = rtt_ms + ((double) wire_b / (bw_gbps * 1e6));

        stats_.n_layers_transferred += 1;
        stats_.raw_kv_bytes         += raw_b;
        stats_.wire_kv_bytes        += wire_b;
        total_xfer_ms               += xfer_ms;
        if (l + 1 < n_layers) {
            overlapped_ms += (std::max)(est_prefill_layer_ms, xfer_ms);
        } else {
            overlapped_ms += xfer_ms;
        }
    }

    const double serial_ms = (double) n_layers * est_prefill_layer_ms + total_xfer_ms;
    stats_.est_serial_ms     += serial_ms;
    stats_.est_overlapped_ms += (std::min)(serial_ms, overlapped_ms);
    return true;
}

htp_ext_pcie_credit_gate::htp_ext_pcie_credit_gate(size_t max_inflight_bytes, size_t max_inflight_ops)
    : max_inflight_bytes_(max_inflight_bytes > 0 ? max_inflight_bytes : 1),
      max_inflight_ops_(max_inflight_ops > 0 ? max_inflight_ops : 1) {}

bool htp_ext_pcie_credit_gate::can_acquire(size_t nbytes) const {
    if (inflight_.size() >= max_inflight_ops_) {
        return false;
    }
    if (inflight_.empty()) {
        // Always allow a single oversize transfer once the ring is empty
        return true;
    }
    return inflight_bytes_ + nbytes <= max_inflight_bytes_;
}

bool htp_ext_pcie_credit_gate::drain_one(htp_ext_loopback_device & dev) {
    if (inflight_.empty()) {
        return true;
    }
    const inflight_entry front = inflight_.front();
    inflight_.pop_front();
    if (!dev.wait_ticket(front.ticket)) {
        inflight_bytes_ = inflight_bytes_ >= front.nbytes ? (inflight_bytes_ - front.nbytes) : 0;
        return false;
    }
    inflight_bytes_ = inflight_bytes_ >= front.nbytes ? (inflight_bytes_ - front.nbytes) : 0;
    stats_.n_drains += 1;
    return true;
}

bool htp_ext_pcie_credit_gate::drain_all(htp_ext_loopback_device & dev) {
    while (!inflight_.empty()) {
        if (!drain_one(dev)) {
            return false;
        }
    }
    return true;
}

bool htp_ext_pcie_credit_gate::acquire_or_drain(htp_ext_loopback_device & dev, size_t nbytes) {
    bool stalled = false;
    while (!can_acquire(nbytes)) {
        stalled = true;
        if (!drain_one(dev)) {
            return false;
        }
    }
    if (stalled) {
        stats_.n_stalls += 1;
    }
    return true;
}

void htp_ext_pcie_credit_gate::record_submit(uint64_t ticket, size_t nbytes) {
    inflight_.push_back({ ticket, nbytes });
    inflight_bytes_          += nbytes;
    stats_.n_submits         += 1;
    stats_.total_wire_bytes  += nbytes;
    if (inflight_bytes_ > stats_.peak_inflight_bytes) {
        stats_.peak_inflight_bytes = inflight_bytes_;
    }
    if (inflight_.size() > stats_.peak_inflight_ops) {
        stats_.peak_inflight_ops = inflight_.size();
    }
}

uint64_t htp_ext_pcie_credit_gate::submit_h2d_f32_gated(
    htp_ext_loopback_device & dev,
    uint64_t dst_addr,
    const float * src,
    size_t n_elems,
    htp_ext_comp_mode comp) {
    const size_t wire_b = htp_ext_compressed_nbytes(n_elems, comp);
    if (!acquire_or_drain(dev, wire_b)) {
        return 0;
    }
    const uint64_t ticket = dev.submit_h2d_f32(dst_addr, src, n_elems, comp);
    if (ticket == 0) {
        return 0;
    }
    record_submit(ticket, wire_b);
    return ticket;
}

uint64_t htp_ext_pcie_credit_gate::submit_d2h_f32_gated(
    htp_ext_loopback_device & dev,
    float * dst,
    uint64_t src_addr,
    size_t n_elems,
    htp_ext_comp_mode comp) {
    const size_t wire_b = htp_ext_compressed_nbytes(n_elems, comp);
    if (!acquire_or_drain(dev, wire_b)) {
        return 0;
    }
    const uint64_t ticket = dev.submit_d2h_f32(dst, src_addr, n_elems, comp);
    if (ticket == 0) {
        return 0;
    }
    record_submit(ticket, wire_b);
    return ticket;
}

htp_ext_spec_coordinator::htp_ext_spec_coordinator(const htp_ext_spec_config & cfg) : cfg_(cfg) {
    if (cfg_.k_min == 0) {
        cfg_.k_min = 1;
    }
    if (cfg_.k_max < cfg_.k_min) {
        cfg_.k_max = cfg_.k_min;
    }
    if (cfg_.ema_alpha <= 0.0 || cfg_.ema_alpha > 1.0) {
        cfg_.ema_alpha = 0.25;
    }
    current_k_ = (std::max)(cfg_.k_min, (std::min)(cfg_.k_max, cfg_.k_init));
}

uint32_t htp_ext_spec_coordinator::select_k_for_rate(double accept_rate) const {
    const double p = (std::max)(0.0, (std::min)(1.0, accept_rate));
    uint32_t best_k = cfg_.k_min;
    double best_tps = -1.0;

    for (uint32_t k = cfg_.k_min; k <= cfg_.k_max; ++k) {
        double expected_toks = 0.0;
        if (p >= 0.9999) {
            expected_toks = (double) (k + 1);
        } else {
            expected_toks = (1.0 - std::pow(p, (double) (k + 1))) / (1.0 - p);
        }
        const double round_ms =
            (double) k * cfg_.draft_tok_ms +
            cfg_.pcie_rtt_ms +
            cfg_.target_tok_ms +
            (double) k * cfg_.target_batch_slope_ms;
        const double tps = round_ms > 1e-9 ? (expected_toks / round_ms) : expected_toks;
        if (tps > best_tps) {
            best_tps = tps;
            best_k   = k;
        }
    }
    return best_k;
}

htp_ext_spec_round_result htp_ext_spec_coordinator::verify_round(
    const std::vector<int32_t> & draft_tokens,
    const std::vector<int32_t> & target_tokens,
    int32_t bonus_token) {
    htp_ext_spec_round_result res;
    const uint32_t k = (uint32_t) (std::min)(draft_tokens.size(), target_tokens.size());
    res.n_drafted = k;

    uint32_t matched = 0;
    while (matched < k && draft_tokens[matched] == target_tokens[matched]) {
        res.committed.push_back(draft_tokens[matched]);
        matched += 1;
    }

    if (matched < k) {
        // First mismatch emits target token and rolls back remaining draft KV entries
        res.committed.push_back(target_tokens[matched]);
        res.n_rollback = k - matched;
    } else {
        res.committed.push_back(bonus_token);
        res.n_rollback = 0;
    }
    res.n_accepted = matched;

    const double obs_rate = k > 0 ? ((double) matched / (double) k) : 0.0;
    if (stats_.n_rounds == 0) {
        stats_.ema_accept_rate = obs_rate;
    } else {
        stats_.ema_accept_rate = (1.0 - cfg_.ema_alpha) * stats_.ema_accept_rate + cfg_.ema_alpha * obs_rate;
    }

    const double round_ms =
        (double) k * cfg_.draft_tok_ms +
        cfg_.pcie_rtt_ms +
        cfg_.target_tok_ms +
        (double) k * cfg_.target_batch_slope_ms;
    const double base_ms = (double) res.committed.size() * (cfg_.target_tok_ms + cfg_.pcie_rtt_ms);

    stats_.n_rounds        += 1;
    stats_.total_drafted   += k;
    stats_.total_accepted  += matched;
    stats_.total_committed += (uint64_t) res.committed.size();
    stats_.total_rollbacks += res.n_rollback;
    stats_.est_spec_ms     += round_ms;
    stats_.est_baseline_ms += base_ms;

    current_k_ = select_k_for_rate(stats_.ema_accept_rate);
    res.next_k = current_k_;
    return res;
}

double htp_ext_spec_coordinator::est_speedup() const {
    if (stats_.est_spec_ms <= 1e-9) {
        return 1.0;
    }
    return stats_.est_baseline_ms / stats_.est_spec_ms;
}

double htp_ext_spec_coordinator::avg_tokens_per_round() const {
    if (stats_.n_rounds == 0) {
        return 0.0;
    }
    return (double) stats_.total_committed / (double) stats_.n_rounds;
}

htp_ext_2d_plan htp_ext_plan_2d_tp_pp(
    const std::vector<htp_ext_npu_caps> & devices,
    const htp_ext_workload_desc & wl,
    uint32_t n_microbatches) {
    htp_ext_2d_plan best;
    const uint32_t n_dev = (uint32_t) devices.size();
    if (n_dev == 0 || wl.n_layers == 0) {
        return best;
    }
    const uint32_t mb = n_microbatches > 0 ? n_microbatches : 1;

    uint64_t min_vram   = devices[0].vram_bytes;
    double   min_vram_bw = devices[0].vram_bw_gbps > 0.0 ? devices[0].vram_bw_gbps : 100.0;
    double   min_link_bw = devices[0].link_bw_gbps > 0.0 ? devices[0].link_bw_gbps : 16.0;
    double   max_rtt_ms  = devices[0].link_rtt_us * 1e-3;
    uint32_t min_hmx     = devices[0].n_hmx > 0 ? devices[0].n_hmx : 1;
    bool     all_p2p     = devices[0].supports_p2p_dma;

    for (uint32_t i = 1; i < n_dev; ++i) {
        min_vram    = (std::min)(min_vram, devices[i].vram_bytes);
        min_vram_bw = (std::min)(min_vram_bw, devices[i].vram_bw_gbps > 0.0 ? devices[i].vram_bw_gbps : 100.0);
        min_link_bw = (std::min)(min_link_bw, devices[i].link_bw_gbps > 0.0 ? devices[i].link_bw_gbps : 16.0);
        max_rtt_ms  = (std::max)(max_rtt_ms, devices[i].link_rtt_us * 1e-3);
        min_hmx     = (std::min)(min_hmx, devices[i].n_hmx > 0 ? devices[i].n_hmx : 1);
        all_p2p     = all_p2p && devices[i].supports_p2p_dma;
    }

    const uint64_t usable_vram = (uint64_t) ((double) min_vram * 0.90);
    const uint64_t total_w     = (uint64_t) wl.n_layers * wl.layer_weight_bytes;
    const uint64_t total_kv    = (uint64_t) wl.n_layers * wl.kv_bytes_per_layer_tok * wl.n_ctx;
    const size_t   act_elems   = wl.act_bytes_per_token > 0 ? (size_t) (wl.act_bytes_per_token / sizeof(float)) : 4096;
    const htp_ext_comp_mode comp = wl.link_comp;
    const double   wire_per_tok  = (double) htp_ext_compressed_nbytes(act_elems, comp);
    const double   ring_bw_gbps  = all_p2p ? min_link_bw : (min_link_bw * 0.65);

    for (uint32_t tp = 1; tp <= n_dev; ++tp) {
        if ((n_dev % tp) != 0) {
            continue;
        }
        const uint32_t pp = n_dev / tp;
        const uint32_t lps = (wl.n_layers + pp - 1u) / pp;
        const uint64_t vram_card = (uint64_t) lps * ((wl.layer_weight_bytes + wl.kv_bytes_per_layer_tok * wl.n_ctx + tp - 1u) / tp);
        if (vram_card > usable_vram) {
            continue;
        }

        // Prefill compute scales with HMX count * tp * pp, with pipeline bubble (pp-1)/(mb+pp-1)
        const double pre_flops_ms = ((double) total_w * (double) wl.n_prompt_tokens) /
                                    ((double) min_hmx * (double) tp * (double) pp * 1.2e10);
        const double pp_bubble    = pp > 1 ? (1.0 + (double) (pp - 1u) / (double) mb) : 1.0;
        const double pre_comp_ms  = pre_flops_ms * pp_bubble;

        // Decode is memory-BW bound: weight + KV reads split across all tp * pp cards
        const double dec_bytes_tok = (double) (total_w + total_kv / 2u);
        const double dec_comp_ms   = (dec_bytes_tok / (min_vram_bw * (double) tp * (double) pp * 1e6)) * (double) wl.n_gen_tokens;

        // 2 ring AllReduces per layer (Attn + FFN) when tp > 1
        double ar_ms = 0.0;
        if (tp > 1) {
            const double ring_factor = 2.0 * (double) (tp - 1u) / (double) tp;
            const double ar_pre_layer = 2.0 * (max_rtt_ms + (ring_factor * wire_per_tok * (double) wl.n_prompt_tokens) / (ring_bw_gbps * 1e6));
            const double ar_dec_step  = 2.0 * (double) wl.n_layers * (max_rtt_ms + (ring_factor * wire_per_tok) / (ring_bw_gbps * 1e6));
            ar_ms = ar_pre_layer * (double) wl.n_layers + ar_dec_step * (double) wl.n_gen_tokens;
        }

        // (pp - 1) stage-boundary activation hops per prefill & per decode token
        double pp_comm_ms = 0.0;
        if (pp > 1) {
            const double hop_pre = (double) (pp - 1u) * (max_rtt_ms + (wire_per_tok * (double) wl.n_prompt_tokens) / (min_link_bw * 1e6));
            const double hop_dec = (double) (pp - 1u) * (max_rtt_ms + wire_per_tok / (min_link_bw * 1e6)) * (double) wl.n_gen_tokens;
            pp_comm_ms = hop_pre + hop_dec;
        }

        const double total_ms = pre_comp_ms + dec_comp_ms + ar_ms + pp_comm_ms;
        if (!best.feasible || total_ms < best.est_total_ms) {
            best.tp                  = tp;
            best.pp                  = pp;
            best.layers_per_stage    = lps;
            best.vram_per_card_bytes = vram_card;
            best.comm_comp           = comp;
            best.est_prefill_ms      = pre_comp_ms;
            best.est_decode_ms       = dec_comp_ms;
            best.est_allreduce_ms    = ar_ms;
            best.est_pp_comm_ms      = pp_comm_ms;
            best.est_total_ms        = total_ms;
            best.feasible            = true;
        }
    }
    return best;
}

htp_ext_thermal_governor::htp_ext_thermal_governor(const htp_ext_thermal_policy & policy) : policy_(policy) {}

htp_ext_thermal_decision htp_ext_thermal_governor::update(double temp_c, double power_w, double dt_sec, bool is_prefill) {
    stats_.n_samples += 1;
    if (temp_c > stats_.peak_temp_c) {
        stats_.peak_temp_c = temp_c;
    }
    if (power_w > stats_.peak_power_w) {
        stats_.peak_power_w = power_w;
    }
    if (dt_sec > 0.0 && power_w > 0.0) {
        stats_.total_energy_j += power_w * dt_sec;
    }

    const htp_ext_perf_level prev = level_;
    const bool over_crit  = temp_c >= policy_.temp_crit_c || power_w >= policy_.tdp_watts * 1.15;
    const bool over_warn  = temp_c >= policy_.temp_warn_c || power_w >= policy_.tdp_watts;
    const bool cool_clear = temp_c <= (policy_.temp_warn_c - policy_.hysteresis_c) &&
                            power_w <= policy_.tdp_watts * 0.85;

    if (over_crit) {
        level_ = HTP_EXT_PERF_SVS;
    } else if (over_warn) {
        if (level_ == HTP_EXT_PERF_BURST) {
            level_ = HTP_EXT_PERF_TURBO;
        } else if (level_ == HTP_EXT_PERF_TURBO) {
            level_ = HTP_EXT_PERF_NOMINAL;
        }
    } else if (cool_clear) {
        if (level_ == HTP_EXT_PERF_SVS) {
            level_ = HTP_EXT_PERF_NOMINAL;
        } else if (level_ == HTP_EXT_PERF_NOMINAL) {
            level_ = HTP_EXT_PERF_TURBO;
        } else if (level_ == HTP_EXT_PERF_TURBO && is_prefill) {
            level_ = HTP_EXT_PERF_BURST;
        }
    }

    if ((int) level_ < (int) prev) {
        stats_.n_throttle_steps += 1;
    } else if ((int) level_ > (int) prev) {
        stats_.n_recover_steps += 1;
    }

    htp_ext_thermal_decision d;
    d.perf_level = level_;
    switch (level_) {
        case HTP_EXT_PERF_BURST:
            d.max_batch_tokens = policy_.max_batch_burst;
            d.rec_wire_comp    = HTP_EXT_COMP_F16;
            d.clock_scale      = 1.00;
            break;
        case HTP_EXT_PERF_TURBO:
            d.max_batch_tokens = policy_.max_batch_burst / 2u > 0 ? policy_.max_batch_burst / 2u : 1u;
            d.rec_wire_comp    = HTP_EXT_COMP_Q8_0;
            d.clock_scale      = 0.85;
            break;
        case HTP_EXT_PERF_NOMINAL:
            d.max_batch_tokens = policy_.max_batch_nominal;
            d.rec_wire_comp    = HTP_EXT_COMP_Q8_0;
            d.clock_scale      = 0.65;
            break;
        case HTP_EXT_PERF_SVS:
        default:
            d.max_batch_tokens = policy_.max_batch_svs;
            d.rec_wire_comp    = HTP_EXT_COMP_Q8_0;
            d.clock_scale      = 0.45;
            break;
    }
    return d;
}

htp_ext_stream_scheduler::htp_ext_stream_scheduler(double event_sync_overhead_us)
    : event_sync_overhead_us_(event_sync_overhead_us >= 0.0 ? event_sync_overhead_us : 0.0) {}

uint32_t htp_ext_stream_scheduler::create_event() {
    events_.push_back(event_state {});
    return (uint32_t) events_.size(); // 1-based event IDs; 0 means no event
}

bool htp_ext_stream_scheduler::submit(const htp_ext_stream_task & task) {
    const int s = (int) task.stream;
    if (s < 0 || s >= (int) HTP_EXT_STREAM_COUNT || task.duration_us < 0.0) {
        return false;
    }
    if (task.signal_event != 0) {
        if (task.signal_event > events_.size() || events_[task.signal_event - 1].signaled) {
            return false;
        }
    }

    const double stream_ready = stream_cursor_[s];
    double dep_ready = stream_ready;
    for (uint32_t ev_id : task.wait_events) {
        if (ev_id == 0 || ev_id > events_.size()) {
            return false;
        }
        const event_state & ev = events_[ev_id - 1];
        if (!ev.signaled) {
            return false;
        }
        double arrival = ev.ready_us;
        if (ev.src_stream != task.stream) {
            arrival += event_sync_overhead_us_;
        }
        if (arrival > dep_ready) {
            dep_ready = arrival;
        }
    }

    const double start_us = dep_ready;
    const double end_us   = start_us + task.duration_us;
    const double wait_us  = start_us - stream_ready;

    stream_cursor_[s] = end_us;
    stream_busy_[s]  += task.duration_us;
    serial_us_       += task.duration_us;

    if (task.stream == HTP_EXT_STREAM_COMPUTE) {
        if (compute_first_start_us_ < 0.0) {
            compute_first_start_us_ = start_us;
        }
        if (end_us > compute_last_end_us_) {
            compute_last_end_us_ = end_us;
        }
    }

    if (task.signal_event != 0) {
        event_state & ev = events_[task.signal_event - 1];
        ev.signaled      = true;
        ev.src_stream    = task.stream;
        ev.ready_us      = end_us;
    }

    htp_ext_stream_timing t;
    t.task_id  = task.task_id;
    t.stream   = task.stream;
    t.start_us = start_us;
    t.end_us   = end_us;
    t.wait_us  = wait_us;
    timeline_.push_back(t);
    return true;
}

void htp_ext_stream_scheduler::reset() {
    for (int s = 0; s < (int) HTP_EXT_STREAM_COUNT; ++s) {
        stream_cursor_[s] = 0.0;
        stream_busy_[s]   = 0.0;
    }
    serial_us_              = 0.0;
    compute_first_start_us_ = -1.0;
    compute_last_end_us_    = 0.0;
    events_.clear();
    timeline_.clear();
}

htp_ext_stream_schedule_report htp_ext_stream_scheduler::report() const {
    htp_ext_stream_schedule_report rep;
    rep.n_tasks   = (uint64_t) timeline_.size();
    rep.serial_us = serial_us_;
    rep.timeline  = timeline_;

    double makespan = 0.0;
    for (int s = 0; s < (int) HTP_EXT_STREAM_COUNT; ++s) {
        rep.stream_busy_us[s] = stream_busy_[s];
        if (stream_cursor_[s] > makespan) {
            makespan = stream_cursor_[s];
        }
    }
    rep.makespan_us = makespan;
    if (makespan > 0.0) {
        rep.overlap_speedup = serial_us_ / makespan;
        for (int s = 0; s < (int) HTP_EXT_STREAM_COUNT; ++s) {
            rep.stream_util[s] = stream_busy_[s] / makespan;
        }
    } else {
        rep.overlap_speedup = 1.0;
    }

    if (compute_first_start_us_ >= 0.0 && compute_last_end_us_ > compute_first_start_us_) {
        const double comp_span = compute_last_end_us_ - compute_first_start_us_;
        rep.compute_bubble_us  = comp_span > stream_busy_[HTP_EXT_STREAM_COMPUTE]
                                     ? (comp_span - stream_busy_[HTP_EXT_STREAM_COMPUTE])
                                     : 0.0;
    }
    return rep;
}

// ============================================================================
// Prefetch-Steered Routing (PSR, arXiv:2610.34721)
// ============================================================================

htp_ext_psr_router::htp_ext_psr_router(const htp_ext_psr_config & cfg)
    : cfg_(cfg) {
    uint32_t cap = cfg_.cache_capacity;
    if (cfg_.expert_bytes > 0 && cfg_.soc_vmem_budget_bytes > 0) {
        const uint64_t safe_cap = (std::min)(cfg_.soc_vmem_budget_bytes, (uint64_t) UINT64_C(3865470566));
        const uint64_t max_fit  = safe_cap / cfg_.expert_bytes;
        if (max_fit < (uint64_t) cap) {
            cap = (uint32_t) max_fit;
        }
    }
    if (cap > cfg_.n_experts) {
        cap = cfg_.n_experts;
    }
    eff_capacity_ = cap;
    stats_.effective_capacity = eff_capacity_;
}

void htp_ext_psr_router::reset() {
    psr_clock_  = 0;
    base_clock_ = 0;
    psr_cache_.clear();
    base_lru_cache_.clear();
    stats_ = htp_ext_psr_stats{};
    stats_.effective_capacity = eff_capacity_;
}

bool htp_ext_psr_router::cache_contains(const std::vector<cache_slot> & cache, uint32_t expert_id) {
    for (const auto & s : cache) {
        if (s.expert_id == expert_id) {
            return true;
        }
    }
    return false;
}

bool htp_ext_psr_router::is_logical_resident(uint32_t expert_id) const {
    return cache_contains(psr_cache_, expert_id);
}

void htp_ext_psr_router::touch_or_insert(
        std::vector<cache_slot> & cache,
        uint32_t cap,
        uint32_t expert_id,
        uint64_t & clock) {
    if (cap == 0) {
        return;
    }
    ++clock;
    for (auto & s : cache) {
        if (s.expert_id == expert_id) {
            s.last_use = clock;
            return;
        }
    }
    if (cache.size() < cap) {
        cache.push_back(cache_slot{ expert_id, clock });
        return;
    }
    size_t victim = 0;
    for (size_t i = 1; i < cache.size(); ++i) {
        if (cache[i].last_use < cache[victim].last_use ||
            (cache[i].last_use == cache[victim].last_use && cache[i].expert_id < cache[victim].expert_id)) {
            victim = i;
        }
    }
    cache[victim].expert_id = expert_id;
    cache[victim].last_use  = clock;
}

htp_ext_psr_step_result htp_ext_psr_router::step(
        const std::vector<float> &    logits,
        const std::vector<uint32_t> & predicted_prefetch,
        double                        physical_jitter_us) {
    htp_ext_psr_step_result res;
    const uint32_t n_exp = (uint32_t) logits.size();
    const uint32_t k     = (std::min)(cfg_.top_k, n_exp);
    if (k == 0) {
        return res;
    }

    // 1. Deterministic bounded prefetch insertion into logical cache
    uint32_t inserted = 0;
    for (uint32_t e : predicted_prefetch) {
        if (inserted >= cfg_.max_inserts_per_token) {
            break;
        }
        if (e < n_exp && !cache_contains(psr_cache_, e)) {
            touch_or_insert(psr_cache_, eff_capacity_, e, psr_clock_);
            ++inserted;
        }
    }

    // 2. Deterministic descending sort (tie-break by expert_id for reproducibility)
    std::vector<uint32_t> order(n_exp);
    for (uint32_t i = 0; i < n_exp; ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (logits[a] != logits[b]) {
            return logits[a] > logits[b];
        }
        return a < b;
    });

    // Baseline exact-routing LRU accounting
    for (uint32_t j = 0; j < k; ++j) {
        const uint32_t e = order[j];
        if (!cache_contains(base_lru_cache_, e)) {
            res.baseline_misses++;
        }
        touch_or_insert(base_lru_cache_, eff_capacity_, e, base_clock_);
    }

    // 3. PSR steering: replace borderline misses with best unselected logical resident within tau
    std::vector<uint32_t> chosen(order.begin(), order.begin() + (ptrdiff_t) k);
    std::vector<uint8_t>  in_chosen(n_exp, 0);
    for (uint32_t e : chosen) {
        in_chosen[e] = 1;
    }

    for (int j = (int) k - 1; j >= 0; --j) {
        const uint32_t cur = chosen[(size_t) j];
        if (cache_contains(psr_cache_, cur)) {
            continue;
        }
        uint32_t best_res = n_exp;
        for (uint32_t idx = k; idx < n_exp; ++idx) {
            const uint32_t cand = order[idx];
            if (!in_chosen[cand] && cache_contains(psr_cache_, cand)) {
                if (logits[cand] + cfg_.steer_margin_tau >= logits[cur]) {
                    best_res = cand;
                }
                break;
            }
        }
        if (best_res < n_exp) {
            in_chosen[cur]      = 0;
            in_chosen[best_res] = 1;
            chosen[(size_t) j]  = best_res;
            res.steered_count++;
        }
    }

    std::sort(chosen.begin(), chosen.end(), [&](uint32_t a, uint32_t b) {
        if (logits[a] != logits[b]) {
            return logits[a] > logits[b];
        }
        return a < b;
    });

    // 4. Deterministic logical cache update & softmax renormalization
    float max_l = logits[chosen[0]];
    for (uint32_t e : chosen) {
        if (logits[e] > max_l) {
            max_l = logits[e];
        }
    }
    res.selected_experts = chosen;
    res.selected_weights.resize(k, 0.0f);
    double wsum = 0.0;
    for (uint32_t j = 0; j < k; ++j) {
        const uint32_t e = chosen[j];
        if (cache_contains(psr_cache_, e)) {
            res.logical_hits++;
        } else {
            res.logical_misses++;
        }
        touch_or_insert(psr_cache_, eff_capacity_, e, psr_clock_);
        const double w = std::exp((double) logits[e] - (double) max_l);
        res.selected_weights[j] = (float) w;
        wsum += w;
    }
    if (wsum > 0.0) {
        for (uint32_t j = 0; j < k; ++j) {
            res.selected_weights[j] = (float) ((double) res.selected_weights[j] / wsum);
        }
    }

    const double jitter_eff = physical_jitter_us > 0.0 ? physical_jitter_us : 0.0;
    res.step_stall_us     = (double) res.logical_misses * (cfg_.pcie_fetch_us + jitter_eff);
    res.baseline_stall_us = (double) res.baseline_misses * (cfg_.pcie_fetch_us + jitter_eff);

    stats_.n_steps++;
    stats_.total_selected        += k;
    stats_.total_logical_hits    += res.logical_hits;
    stats_.total_logical_misses  += res.logical_misses;
    stats_.total_steered         += res.steered_count;
    stats_.total_baseline_misses += res.baseline_misses;
    stats_.resident_bytes         = (uint64_t) psr_cache_.size() * cfg_.expert_bytes;
    stats_.total_stall_us        += res.step_stall_us;
    stats_.baseline_stall_us     += res.baseline_stall_us;
    return res;
}

// ============================================================================
// ConServe Conversation-Level Disaggregated Scheduler (arXiv:2606.01839)
// ============================================================================

htp_ext_conserve_scheduler::htp_ext_conserve_scheduler(const std::vector<htp_ext_conserve_tier> & tiers)
    : tiers_(tiers) {
    for (auto & t : tiers_) {
        if (t.is_soc && t.kv_budget_bytes > 3865470566ULL) {
            t.kv_budget_bytes = 3865470566ULL;
        }
    }
}

double htp_ext_conserve_scheduler::comp_ratio_for(htp_ext_comp_mode mode) {
    switch (mode) {
        case HTP_EXT_COMP_NONE:      return 1.0;
        case HTP_EXT_COMP_F16:       return 2.0;
        case HTP_EXT_COMP_Q8_0:      return 3.76;
        case HTP_EXT_COMP_KV2_TURBO: return 12.8;
        case HTP_EXT_COMP_KV2_QJL:   return 8.0;
        case HTP_EXT_COMP_W158A4:      return 6.4;
        case HTP_EXT_COMP_KV2_KITTY:   return 256.0 / 26.0;
        case HTP_EXT_COMP_KV_SPLITZIP: return 2.28;
    }
    return 1.0;
}

htp_ext_conserve_assignment htp_ext_conserve_scheduler::begin_conversation(
        uint64_t          conv_id,
        uint32_t          first_turn_prompt_tokens,
        uint64_t          kv_bytes_per_token,
        htp_ext_comp_mode kv_comp) {
    htp_ext_conserve_assignment out;
    out.conv_id = conv_id;
    out.kv_comp = kv_comp;
    if (tiers_.empty() || first_turn_prompt_tokens == 0 || kv_bytes_per_token == 0) {
        return out;
    }
    for (const auto & c : active_convs_) {
        if (c.conv_id == conv_id) {
            return out;
        }
    }

    const uint64_t raw_kv = (uint64_t) first_turn_prompt_tokens * kv_bytes_per_token;

    // 1. Select highest-TOPS prefill tier using observable first-turn length (prefer eNPU for long prompts)
    size_t pre_idx = 0;
    for (size_t i = 1; i < tiers_.size(); ++i) {
        if (tiers_[i].prefill_tok_s > tiers_[pre_idx].prefill_tok_s) {
            pre_idx = i;
        }
    }

    // 2. Select lowest-occupancy feasible decode tier using observable live KV usage
    size_t dec_idx = tiers_.size();
    double best_occ = 2.0;
    for (size_t i = 0; i < tiers_.size(); ++i) {
        if (tiers_[i].kv_used_bytes + raw_kv > tiers_[i].kv_budget_bytes) {
            continue;
        }
        const double occ = tiers_[i].kv_budget_bytes > 0
            ? (double) tiers_[i].kv_used_bytes / (double) tiers_[i].kv_budget_bytes
            : 1.0;
        if (occ < best_occ || (occ == best_occ && tiers_[i].decode_tok_s > tiers_[dec_idx].decode_tok_s)) {
            best_occ = occ;
            dec_idx  = i;
        }
    }
    if (dec_idx == tiers_.size()) {
        return out;
    }

    // Short prompt: keep on decode tier directly to avoid unnecessary handoff
    if (first_turn_prompt_tokens < 256u) {
        pre_idx = dec_idx;
    }

    const double pre_ms = 1000.0 * (double) first_turn_prompt_tokens / (std::max)(tiers_[pre_idx].prefill_tok_s, 1.0);
    uint64_t wire_kv    = 0;
    double   xfer_ms    = 0.0;
    if (pre_idx != dec_idx) {
        const double ratio = comp_ratio_for(kv_comp);
        wire_kv = (uint64_t) std::ceil((double) raw_kv / ratio);
        const double bw_b_per_ms = (std::max)(tiers_[pre_idx].link_bw_gbps, 1.0) * 1e6;
        xfer_ms = (double) wire_kv / bw_b_per_ms;
        stats_.total_kv_migrations++;
        stats_.total_wire_kv_bytes += wire_kv;
    }

    tiers_[dec_idx].kv_used_bytes += raw_kv;
    active_convs_.push_back(conv_state{ conv_id, (uint32_t) dec_idx, kv_bytes_per_token, raw_kv, kv_comp });

    const double ttfet_ms = pre_ms + xfer_ms;
    stats_.n_conversations++;
    stats_.n_turns_total++;
    stats_.total_ttfet_ms += ttfet_ms;
    stats_.naive_ttfet_ms += ttfet_ms;
    if (pre_idx != dec_idx) {
        stats_.per_turn_naive_migs++;
        stats_.naive_wire_kv_bytes += wire_kv;
    }

    out.prefill_tier_id = tiers_[pre_idx].tier_id;
    out.decode_tier_id  = tiers_[dec_idx].tier_id;
    out.kv_bytes_pinned = raw_kv;
    out.wire_kv_bytes   = wire_kv;
    out.est_ttfet_ms    = ttfet_ms;
    out.accepted        = true;
    return out;
}

bool htp_ext_conserve_scheduler::append_turn(
        uint64_t conv_id,
        uint32_t new_prompt_tokens,
        uint32_t gen_tokens) {
    for (auto & c : active_convs_) {
        if (c.conv_id != conv_id) {
            continue;
        }
        const uint64_t delta_kv = (uint64_t) (new_prompt_tokens + gen_tokens) * c.kv_bytes_per_token;
        auto & tier = tiers_[c.decode_tier_idx];
        if (tier.kv_used_bytes + delta_kv > tier.kv_budget_bytes) {
            return false;
        }
        tier.kv_used_bytes += delta_kv;
        c.kv_bytes_pinned  += delta_kv;
        stats_.n_turns_total++;

        // Compare against naive turn-level disagg that re-migrates full accumulated KV each turn
        const double ratio = comp_ratio_for(c.kv_comp);
        const uint64_t naive_wire = (uint64_t) std::ceil((double) c.kv_bytes_pinned / ratio);
        const double bw_b_per_ms  = (std::max)(tier.link_bw_gbps, 1.0) * 1e6;
        const double turn_pre_ms  = 1000.0 * (double) new_prompt_tokens / (std::max)(tier.prefill_tok_s, 1.0);
        stats_.total_ttfet_ms      += turn_pre_ms;
        stats_.naive_ttfet_ms      += turn_pre_ms + (double) naive_wire / bw_b_per_ms;
        stats_.per_turn_naive_migs += 1;
        stats_.naive_wire_kv_bytes += naive_wire;
        return true;
    }
    return false;
}

bool htp_ext_conserve_scheduler::end_conversation(uint64_t conv_id) {
    for (size_t i = 0; i < active_convs_.size(); ++i) {
        if (active_convs_[i].conv_id == conv_id) {
            auto & tier = tiers_[active_convs_[i].decode_tier_idx];
            if (tier.kv_used_bytes >= active_convs_[i].kv_bytes_pinned) {
                tier.kv_used_bytes -= active_convs_[i].kv_bytes_pinned;
            } else {
                tier.kv_used_bytes = 0;
            }
            active_convs_.erase(active_convs_.begin() + (ptrdiff_t) i);
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// DeltaS GDN State-Drift Hybrid KV Eviction & KV2_TURBO Tiering Policy
// ---------------------------------------------------------------------------

htp_ext_deltas_kv_policy::htp_ext_deltas_kv_policy(const htp_ext_deltas_config & cfg)
    : cfg_(cfg) {
    eff_budget_ = (std::min)(cfg_.kv_budget_bytes, cfg_.soc_vmem_budget_bytes);
    stats_.effective_budget = eff_budget_;
}

float htp_ext_deltas_kv_policy::compute_state_drift_f32(
        const float * s_before,
        const float * s_after,
        size_t        n) {
    if (!s_before || !s_after || n == 0) {
        return 0.0f;
    }
    double diff_sq = 0.0;
    double base_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double b = (double) s_before[i];
        const double d = (double) s_after[i] - b;
        diff_sq += d * d;
        base_sq += b * b;
    }
    return (float) (std::sqrt(diff_sq) / (std::sqrt(base_sq) + 1e-6));
}

uint64_t htp_ext_deltas_kv_policy::bytes_for_tier(htp_ext_deltas_kv_tier tier) const {
    if (tier == HTP_EXT_KV_TIER_PINNED) {
        return cfg_.kv_fp16_bytes_per_tok;
    }
    if (tier == HTP_EXT_KV_TIER_KV2) {
        // TurboQuant 2-bit KV codec: 2.5 bpw = 5/32 of FP16 (6.40x compression)
        const uint64_t comp = (cfg_.kv_fp16_bytes_per_tok * 5ULL + 31ULL) / 32ULL;
        return comp > 0 ? comp : 1ULL;
    }
    return 0ULL;
}

void htp_ext_deltas_kv_policy::enforce_budget() {
    const size_t total = slots_.size();
    const size_t recent_start = total > cfg_.n_recent ? (total - cfg_.n_recent) : 0;

    auto current_bytes = [&]() -> uint64_t {
        uint64_t sum = 0;
        for (const auto & s : slots_) {
            sum += bytes_for_tier(s.tier);
        }
        return sum;
    };

    uint64_t used = current_bytes();
    if (used <= eff_budget_) {
        return;
    }

    // Collect unprotected middle indices sorted by ascending GDN state drift
    std::vector<size_t> mid;
    mid.reserve(total);
    for (size_t i = cfg_.n_sink; i < recent_start; ++i) {
        if (slots_[i].tier != HTP_EXT_KV_TIER_EVICTED) {
            mid.push_back(i);
        }
    }
    std::stable_sort(mid.begin(), mid.end(), [&](size_t a, size_t b) {
        return slots_[a].drift < slots_[b].drift;
    });

    // Pass 1: demote lowest-drift pinned middle tokens to KV2_TURBO (6.40x compression)
    for (size_t idx : mid) {
        if (used <= eff_budget_) {
            break;
        }
        if (slots_[idx].tier == HTP_EXT_KV_TIER_PINNED) {
            const uint64_t before = bytes_for_tier(HTP_EXT_KV_TIER_PINNED);
            const uint64_t after  = bytes_for_tier(HTP_EXT_KV_TIER_KV2);
            slots_[idx].tier = HTP_EXT_KV_TIER_KV2;
            used -= (before - after);
        }
    }

    // Pass 2: evict lowest-drift middle tokens if still above budget
    for (size_t idx : mid) {
        if (used <= eff_budget_) {
            break;
        }
        if (slots_[idx].tier != HTP_EXT_KV_TIER_EVICTED) {
            used -= bytes_for_tier(slots_[idx].tier);
            slots_[idx].tier = HTP_EXT_KV_TIER_EVICTED;
        }
    }
}

void htp_ext_deltas_kv_policy::refresh_stats() {
    stats_.n_pinned         = 0;
    stats_.n_kv2_compressed = 0;
    stats_.n_evicted        = 0;
    stats_.kv_bytes_used    = 0;
    stats_.kv_bytes_dense   = (uint64_t) slots_.size() * cfg_.kv_fp16_bytes_per_tok;
    stats_.effective_budget = eff_budget_;
    stats_.salient_total    = 0;
    stats_.salient_retained = 0;

    for (const auto & s : slots_) {
        if (s.tier == HTP_EXT_KV_TIER_PINNED) {
            stats_.n_pinned++;
        } else if (s.tier == HTP_EXT_KV_TIER_KV2) {
            stats_.n_kv2_compressed++;
        } else {
            stats_.n_evicted++;
        }
        stats_.kv_bytes_used += bytes_for_tier(s.tier);
        if (s.salient) {
            stats_.salient_total++;
            if (s.tier != HTP_EXT_KV_TIER_EVICTED) {
                stats_.salient_retained++;
            }
        }
    }
}

htp_ext_deltas_kv_tier htp_ext_deltas_kv_policy::ingest_token(
        uint32_t token_pos,
        float    gdn_state_drift,
        bool     is_salient_hint) {
    htp_ext_deltas_slot slot;
    slot.token_pos = token_pos;
    slot.drift     = gdn_state_drift;
    slot.salient   = is_salient_hint;

    // Every newly ingested token sits inside the sink or recent window and starts pinned;
    // non-high-drift tokens demote to KV2_TURBO as they age past n_recent.
    slot.tier = HTP_EXT_KV_TIER_PINNED;
    slots_.push_back(slot);
    stats_.n_tokens_ingested++;

    // Demote any token that just aged out of the recent window with sub-high drift
    if (slots_.size() > cfg_.n_sink + cfg_.n_recent) {
        const size_t aged = slots_.size() - 1u - cfg_.n_recent;
        if (aged >= cfg_.n_sink && slots_[aged].tier == HTP_EXT_KV_TIER_PINNED &&
            slots_[aged].drift < cfg_.high_drift_threshold) {
            slots_[aged].tier = HTP_EXT_KV_TIER_KV2;
        }
    }

    enforce_budget();
    refresh_stats();
    return slots_.back().tier;
}

htp_ext_deltas_kv_tier htp_ext_deltas_kv_policy::tier_of(uint32_t token_pos) const {
    for (const auto & s : slots_) {
        if (s.token_pos == token_pos) {
            return s.tier;
        }
    }
    return HTP_EXT_KV_TIER_EVICTED;
}

void htp_ext_deltas_kv_policy::reset() {
    slots_.clear();
    stats_ = htp_ext_deltas_stats {};
    stats_.effective_budget = eff_budget_;
}

// ---------------------------------------------------------------------------
// ExFold Training-Free Budgeted MoE Expert Folding Router
// ---------------------------------------------------------------------------

htp_ext_exfold_router::htp_ext_exfold_router(
        const htp_ext_exfold_config & cfg,
        const std::vector<float> &    affinity_matrix)
    : cfg_(cfg), affinity_(affinity_matrix) {
    uint32_t vmem_cap = cfg_.cache_capacity;
    if (cfg_.expert_bytes > 0) {
        const uint64_t fit = cfg_.soc_vmem_budget_bytes / cfg_.expert_bytes;
        if (fit < (uint64_t) vmem_cap) {
            vmem_cap = (uint32_t) fit;
        }
    }
    if (vmem_cap < cfg_.top_k) {
        vmem_cap = cfg_.top_k;
    }
    if (vmem_cap > cfg_.n_experts) {
        vmem_cap = cfg_.n_experts;
    }
    eff_capacity_ = vmem_cap;
    reset();
}

void htp_ext_exfold_router::reset() {
    cache_.clear();
    base_cache_.clear();
    ex_clock_   = 0;
    base_clock_ = 0;
    stats_ = htp_ext_exfold_stats {};
    stats_.effective_capacity = eff_capacity_;
    for (uint32_t e = 0; e < eff_capacity_; ++e) {
        cache_.push_back({ e, ++ex_clock_ });
        base_cache_.push_back({ e, ++base_clock_ });
    }
    stats_.resident_bytes = (uint64_t) cache_.size() * cfg_.expert_bytes;
}

bool htp_ext_exfold_router::is_resident(const std::vector<cache_entry> & cache, uint32_t expert_id) const {
    for (const auto & s : cache) {
        if (s.expert_id == expert_id) {
            return true;
        }
    }
    return false;
}

void htp_ext_exfold_router::touch_or_insert(std::vector<cache_entry> & cache, uint32_t expert_id, uint64_t & clock) {
    ++clock;
    for (auto & s : cache) {
        if (s.expert_id == expert_id) {
            s.last_use = clock;
            return;
        }
    }
    if (cache.size() < eff_capacity_) {
        cache.push_back({ expert_id, clock });
        return;
    }
    size_t victim = 0;
    for (size_t i = 1; i < cache.size(); ++i) {
        if (cache[i].last_use < cache[victim].last_use) {
            victim = i;
        }
    }
    cache[victim].expert_id = expert_id;
    cache[victim].last_use  = clock;
}

float htp_ext_exfold_router::affinity(uint32_t a, uint32_t b) const {
    if (a == b) {
        return 1.0f;
    }
    const size_t idx = (size_t) a * cfg_.n_experts + (size_t) b;
    if (idx < affinity_.size()) {
        return affinity_[idx];
    }
    return 0.0f;
}

htp_ext_exfold_step_result htp_ext_exfold_router::route_step(const std::vector<float> & router_logits) {
    htp_ext_exfold_step_result res;
    if (router_logits.size() < cfg_.n_experts || cfg_.top_k == 0) {
        return res;
    }

    // Select top-k experts by logit and compute normalized softmax weights over top-k
    std::vector<uint32_t> order(cfg_.n_experts);
    for (uint32_t i = 0; i < cfg_.n_experts; ++i) {
        order[i] = i;
    }
    const uint32_t k = (std::min)(cfg_.top_k, cfg_.n_experts);
    std::partial_sort(order.begin(), order.begin() + (ptrdiff_t) k, order.end(), [&](uint32_t a, uint32_t b) {
        if (router_logits[a] != router_logits[b]) {
            return router_logits[a] > router_logits[b];
        }
        return a < b;
    });

    float max_l = router_logits[order[0]];
    std::vector<float> w(k, 0.0f);
    double w_sum = 0.0;
    for (uint32_t i = 0; i < k; ++i) {
        w[i] = std::exp(router_logits[order[i]] - max_l);
        w_sum += (double) w[i];
    }
    for (uint32_t i = 0; i < k; ++i) {
        w[i] = (float) ((double) w[i] / (w_sum > 0.0 ? w_sum : 1.0));
    }

    // Baseline LRU accounting (no folding)
    for (uint32_t i = 0; i < k; ++i) {
        const uint32_t e = order[i];
        if (!is_resident(base_cache_, e)) {
            res.baseline_misses++;
        }
        touch_or_insert(base_cache_, e, base_clock_);
    }

    auto add_executed = [&](uint32_t eid, float weight) {
        for (size_t j = 0; j < res.executed_experts.size(); ++j) {
            if (res.executed_experts[j] == eid) {
                res.executed_weights[j] += weight;
                return;
            }
        }
        res.executed_experts.push_back(eid);
        res.executed_weights.push_back(weight);
    };

    // Pass 1: resident hits execute immediately
    std::vector<uint32_t> miss_idx;
    for (uint32_t i = 0; i < k; ++i) {
        const uint32_t e = order[i];
        if (is_resident(cache_, e)) {
            res.n_hits++;
            touch_or_insert(cache_, e, ex_clock_);
            add_executed(e, w[i]);
        } else {
            miss_idx.push_back(i);
        }
    }

    // Pass 2: cold misses in descending weight order: fold eligible low-weight misses onto
    // highest-affinity resident hot experts, or fetch over PCIe within per-step fetch budget.
    for (uint32_t idx : miss_idx) {
        const uint32_t e  = order[idx];
        const float    we = w[idx];

        uint32_t best_res = 0;
        float    best_aff = -1.0f;
        for (const auto & slot : cache_) {
            const float aff = affinity(e, slot.expert_id);
            if (aff > best_aff) {
                best_aff = aff;
                best_res = slot.expert_id;
            }
        }

        const bool budget_left  = res.n_fetched < cfg_.max_pcie_fetches_per_step;
        const bool can_fold     = (best_aff >= cfg_.min_fold_affinity);
        const bool should_fold  = can_fold && (we <= cfg_.fold_weight_threshold || !budget_left);

        if (should_fold) {
            res.n_folded++;
            const float err = 1.0f - best_aff;
            if (err > res.max_fold_err) {
                res.max_fold_err = err;
            }
            stats_.sum_fold_affinity += (double) best_aff;
            touch_or_insert(cache_, best_res, ex_clock_);
            add_executed(best_res, best_aff * we);
        } else {
            res.n_fetched++;
            touch_or_insert(cache_, e, ex_clock_);
            add_executed(e, we);
        }
    }

    res.step_stall_us     = (double) res.n_fetched * cfg_.pcie_fetch_us;
    res.baseline_stall_us = (double) res.baseline_misses * cfg_.pcie_fetch_us;

    stats_.n_steps++;
    stats_.total_hits            += res.n_hits;
    stats_.total_fetched         += res.n_fetched;
    stats_.total_folded          += res.n_folded;
    stats_.total_baseline_misses += res.baseline_misses;
    stats_.resident_bytes         = (uint64_t) cache_.size() * cfg_.expert_bytes;
    stats_.total_stall_us        += res.step_stall_us;
    stats_.baseline_stall_us     += res.baseline_stall_us;
    return res;
}

// ---------------------------------------------------------------------------
// MoEpic Vertical MoE Channel Splitting & DuoServe-MoE Dual-Phase Caching
// ---------------------------------------------------------------------------

htp_ext_moepic_splitter::htp_ext_moepic_splitter(const htp_ext_moepic_config & cfg)
    : cfg_(cfg) {
    eff_budget_bytes_ = (std::min)(cfg_.soc_vmem_budget_bytes, (uint64_t) UINT64_C(3865470566));
    double frac = cfg_.decode_hot_fraction;
    if (frac < 0.1) frac = 0.1;
    if (frac > 0.95) frac = 0.95;
    decode_budget_bytes_  = (uint64_t) ((double) eff_budget_bytes_ * frac);
    prefill_budget_bytes_ = eff_budget_bytes_ - decode_budget_bytes_;

    const uint64_t expert_bytes = (uint64_t) cfg_.d_ff * cfg_.bytes_per_channel;
    naive_expert_cap_ = expert_bytes > 0 ? (uint32_t) (eff_budget_bytes_ / expert_bytes) : cfg_.n_experts;
    if (naive_expert_cap_ < 1u) {
        naive_expert_cap_ = 1u;
    }
    if (naive_expert_cap_ > cfg_.n_experts) {
        naive_expert_cap_ = cfg_.n_experts;
    }
    reset();
}

void htp_ext_moepic_splitter::reset() {
    decode_hot_ch_.assign(cfg_.n_experts, 0u);
    prefill_cache_.clear();
    naive_lru_experts_.clear();
    decode_used_bytes_  = 0;
    prefill_used_bytes_ = 0;
    clock_              = 0;
    stats_ = htp_ext_moepic_stats {};
    stats_.effective_budget_bytes = eff_budget_bytes_;
}

uint32_t htp_ext_moepic_splitter::pin_decode_hot_channels(uint32_t expert_id, uint32_t requested_channels) {
    if (expert_id >= cfg_.n_experts || cfg_.bytes_per_channel == 0) {
        return 0;
    }
    const uint32_t target = (std::min)(requested_channels, cfg_.d_ff);
    const uint32_t cur    = decode_hot_ch_[expert_id];
    if (target <= cur) {
        decode_used_bytes_ -= (uint64_t) (cur - target) * cfg_.bytes_per_channel;
        decode_hot_ch_[expert_id] = target;
        stats_.soc_resident_bytes = decode_used_bytes_ + prefill_used_bytes_;
        return target;
    }

    const uint64_t avail_bytes = decode_budget_bytes_ > decode_used_bytes_ ? (decode_budget_bytes_ - decode_used_bytes_) : 0;
    const uint32_t add_max     = (uint32_t) (avail_bytes / cfg_.bytes_per_channel);
    const uint32_t add_ch      = (std::min)(target - cur, add_max);
    decode_hot_ch_[expert_id]  = cur + add_ch;
    decode_used_bytes_        += (uint64_t) add_ch * cfg_.bytes_per_channel;
    stats_.soc_resident_bytes  = decode_used_bytes_ + prefill_used_bytes_;

    if (decode_hot_ch_[expert_id] > 0) {
        auto it = std::find(naive_lru_experts_.begin(), naive_lru_experts_.end(), expert_id);
        if (it == naive_lru_experts_.end() && naive_lru_experts_.size() < naive_expert_cap_) {
            naive_lru_experts_.push_back(expert_id);
        }
    }
    return decode_hot_ch_[expert_id];
}

uint32_t htp_ext_moepic_splitter::decode_hot_channels(uint32_t expert_id) const {
    return expert_id < decode_hot_ch_.size() ? decode_hot_ch_[expert_id] : 0u;
}

uint32_t htp_ext_moepic_splitter::prefill_cached_channels(uint32_t expert_id) const {
    for (const auto & s : prefill_cache_) {
        if (s.expert_id == expert_id) {
            return s.n_channels;
        }
    }
    return 0u;
}

htp_ext_moepic_step_result htp_ext_moepic_splitter::execute_expert(uint32_t expert_id, htp_ext_moe_phase phase) {
    htp_ext_moepic_step_result res;
    res.expert_id = expert_id;
    if (expert_id >= cfg_.n_experts || cfg_.d_ff == 0) {
        return res;
    }

    ++clock_;
    const uint32_t dec_hot = decode_hot_ch_[expert_id];
    uint32_t hot_total     = dec_hot;

    if (phase == HTP_EXT_MOE_PHASE_PREFILL) {
        stats_.n_prefill_steps++;
        // DuoServe-MoE: prefill burst uses only the isolated prefill_cache_ partition
        // and reads decode-hot channels without ever evicting them.
        uint32_t pre_ch = 0;
        bool found_pre = false;
        for (auto & s : prefill_cache_) {
            if (s.expert_id == expert_id) {
                s.last_use = clock_;
                pre_ch     = s.n_channels;
                found_pre  = true;
                break;
            }
        }
        const uint32_t rem_ch = cfg_.d_ff > dec_hot ? (cfg_.d_ff - dec_hot) : 0u;
        if (!found_pre && rem_ch > 0 && cfg_.bytes_per_channel > 0 && prefill_budget_bytes_ >= cfg_.bytes_per_channel) {
            const uint32_t want_ch = (std::min)(rem_ch, (uint32_t) (prefill_budget_bytes_ / cfg_.bytes_per_channel));
            const uint32_t slice_ch = (std::min)(want_ch, cfg_.d_ff / 4u > 0u ? (cfg_.d_ff / 4u) : want_ch);
            const uint64_t need_b   = (uint64_t) slice_ch * cfg_.bytes_per_channel;
            while (prefill_used_bytes_ + need_b > prefill_budget_bytes_ && !prefill_cache_.empty()) {
                size_t victim = 0;
                for (size_t i = 1; i < prefill_cache_.size(); ++i) {
                    if (prefill_cache_[i].last_use < prefill_cache_[victim].last_use) {
                        victim = i;
                    }
                }
                prefill_used_bytes_ -= (uint64_t) prefill_cache_[victim].n_channels * cfg_.bytes_per_channel;
                prefill_cache_.erase(prefill_cache_.begin() + (ptrdiff_t) victim);
            }
            if (prefill_used_bytes_ + need_b <= prefill_budget_bytes_) {
                prefill_cache_.push_back({ expert_id, slice_ch, clock_ });
                prefill_used_bytes_ += need_b;
                pre_ch = slice_ch;
            }
        }
        hot_total = (std::min)(cfg_.d_ff, dec_hot + pre_ch);

        // Track reference unified-LRU eviction pollution caused by prefill bursts
        auto it = std::find(naive_lru_experts_.begin(), naive_lru_experts_.end(), expert_id);
        if (it != naive_lru_experts_.end()) {
            naive_lru_experts_.erase(it);
            naive_lru_experts_.push_back(expert_id);
        } else {
            if (naive_lru_experts_.size() >= naive_expert_cap_ && !naive_lru_experts_.empty()) {
                const uint32_t evicted = naive_lru_experts_.front();
                naive_lru_experts_.erase(naive_lru_experts_.begin());
                if (decode_hot_ch_[evicted] > 0) {
                    stats_.naive_decode_evictions++;
                }
            }
            naive_lru_experts_.push_back(expert_id);
        }
    } else {
        stats_.n_decode_steps++;
    }

    const uint32_t cold = cfg_.d_ff - hot_total;
    res.hot_channels       = hot_total;
    res.cold_channels      = cold;
    res.evicted_decode_hot = false;
    res.soc_compute_us     = (double) hot_total * cfg_.soc_ch_compute_us;
    res.ext_path_us        = cold > 0 ? (cfg_.pcie_rtt_us + (double) cold * cfg_.ext_ch_compute_us) : 0.0;
    res.overlapped_us      = (std::max)(res.soc_compute_us, res.ext_path_us);

    if (cold == 0) {
        res.unsplit_baseline_us = res.soc_compute_us;
    } else {
        const double bw_gbps = cfg_.pcie_bw_gbps > 0.0 ? cfg_.pcie_bw_gbps : 14.0;
        const double fetch_us = ((double) cfg_.d_ff * (double) cfg_.bytes_per_channel) / (bw_gbps * 1e3);
        res.unsplit_baseline_us = cfg_.pcie_rtt_us + fetch_us + (double) cfg_.d_ff * cfg_.soc_ch_compute_us;
    }

    stats_.soc_resident_bytes  = decode_used_bytes_ + prefill_used_bytes_;
    stats_.total_overlapped_us += res.overlapped_us;
    stats_.total_baseline_us   += res.unsplit_baseline_us;
    return res;
}

bool htp_ext_moepic_splitter::split_swiglu_ffn_f32(
        const float * x,
        const float * w_gate,
        const float * w_up,
        const float * w_down,
        uint32_t      d_model,
        uint32_t      d_ff,
        uint32_t      d_hot,
        float *       y_soc_out,
        float *       y_ext_out,
        float *       y_total_out) {
    if (!x || !w_gate || !w_up || !w_down || !y_soc_out || !y_ext_out || !y_total_out || d_model == 0 || d_ff == 0) {
        return false;
    }
    const uint32_t split = (std::min)(d_hot, d_ff);
    std::memset(y_soc_out, 0, (size_t) d_model * sizeof(float));
    std::memset(y_ext_out, 0, (size_t) d_model * sizeof(float));

    auto run_range = [&](uint32_t c_beg, uint32_t c_end, float * y_out) {
        for (uint32_t c = c_beg; c < c_end; ++c) {
            const float * wg = w_gate + (size_t) c * d_model;
            const float * wu = w_up   + (size_t) c * d_model;
            double g = 0.0;
            double u = 0.0;
            for (uint32_t k = 0; k < d_model; ++k) {
                g += (double) wg[k] * (double) x[k];
                u += (double) wu[k] * (double) x[k];
            }
            const double silu = g / (1.0 + std::exp(-g));
            const float  h    = (float) (silu * u);
            for (uint32_t m = 0; m < d_model; ++m) {
                y_out[m] += w_down[(size_t) m * d_ff + c] * h;
            }
        }
    };

    run_range(0u, split, y_soc_out);
    run_range(split, d_ff, y_ext_out);
    for (uint32_t m = 0; m < d_model; ++m) {
        y_total_out[m] = y_soc_out[m] + y_ext_out[m];
    }
    return true;
}

// ---------------------------------------------------------------------------
// PDScope Unified SoC/eNPU Pool & Tideway PCIe MoE Seesaw Arbiter
// ---------------------------------------------------------------------------

htp_ext_pdscope_arbiter::htp_ext_pdscope_arbiter(const htp_ext_pdscope_config & cfg)
    : cfg_(cfg) {
    eff_budget_bytes_ = (std::min)(cfg_.soc_vmem_budget_bytes, (uint64_t) UINT64_C(3865470566));
    if (cfg_.decode_bw_reserve < 0.25) cfg_.decode_bw_reserve = 0.25;
    if (cfg_.decode_bw_reserve > 0.95) cfg_.decode_bw_reserve = 0.95;
    if (cfg_.pcie_bw_gbps <= 0.0)      cfg_.pcie_bw_gbps      = 14.0;
    reset();
}

void htp_ext_pdscope_arbiter::reset() {
    stats_ = htp_ext_pdscope_stats {};
    stats_.effective_budget_bytes = eff_budget_bytes_;

    const uint64_t min_kv = (std::min)(cfg_.min_kv_pool_bytes, eff_budget_bytes_ / 2u);
    kv_pool_bytes_  = min_kv;
    moe_pool_bytes_ = eff_budget_bytes_ - kv_pool_bytes_;
}

void htp_ext_pdscope_arbiter::rebalance_pool(
        uint64_t              demand_kv_bytes,
        uint64_t              demand_moe_bytes,
        htp_ext_pdscope_phase phase) {
    const uint64_t min_kv  = (std::min)(cfg_.min_kv_pool_bytes,  eff_budget_bytes_ / 2u);
    const uint64_t min_moe = (std::min)(cfg_.min_moe_pool_bytes, eff_budget_bytes_ - min_kv);
    const uint64_t max_kv  = eff_budget_bytes_ - min_moe;

    uint64_t target_kv = min_kv;
    if (phase == HTP_EXT_PDSCOPE_PREFILL) {
        // Prefill bursts prioritize KV admission while keeping a minimum hot MoE anchor.
        target_kv = (std::min)(max_kv, (std::max)(min_kv, demand_kv_bytes));
    } else if (phase == HTP_EXT_PDSCOPE_DECODE) {
        // Decode prioritizes pinning hot MoE experts while reserving exact active KV footprint.
        const uint64_t kv_needed  = (std::max)(min_kv, demand_kv_bytes);
        const uint64_t moe_needed = (std::max)(min_moe, demand_moe_bytes);
        if (kv_needed + moe_needed <= eff_budget_bytes_) {
            target_kv = kv_needed;
        } else {
            const uint64_t moe_cap = (std::min)(moe_needed, eff_budget_bytes_ - min_kv);
            target_kv = eff_budget_bytes_ - moe_cap;
        }
    } else {
        // Mixed phase splits proportionally by demand within [min_kv, max_kv].
        const uint64_t total_demand = demand_kv_bytes + demand_moe_bytes;
        if (total_demand == 0) {
            target_kv = min_kv;
        } else {
            const double kv_share = (double) demand_kv_bytes / (double) total_demand;
            target_kv = (uint64_t) ((double) eff_budget_bytes_ * kv_share);
            if (target_kv < min_kv) target_kv = min_kv;
            if (target_kv > max_kv) target_kv = max_kv;
        }
    }

    const uint64_t target_moe = eff_budget_bytes_ - target_kv;
    if (target_kv != kv_pool_bytes_ || target_moe != moe_pool_bytes_) {
        kv_pool_bytes_  = target_kv;
        moe_pool_bytes_ = target_moe;
        stats_.n_rebalances++;
    }
}

htp_ext_pdscope_step_result htp_ext_pdscope_arbiter::schedule_step(
        htp_ext_pdscope_phase phase,
        uint64_t              demand_kv_bytes,
        uint64_t              demand_moe_bytes,
        uint64_t              decode_miss_bytes,
        uint64_t              prefill_xfer_bytes,
        uint64_t              predicted_prefetch_bytes) {
    rebalance_pool(demand_kv_bytes, demand_moe_bytes, phase);

    htp_ext_pdscope_step_result res;
    res.phase          = phase;
    res.kv_pool_bytes  = kv_pool_bytes_;
    res.moe_pool_bytes = moe_pool_bytes_;

    res.kv_admitted_bytes   = (std::min)(demand_kv_bytes, kv_pool_bytes_);
    res.moe_resident_bytes  = (std::min)(demand_moe_bytes, moe_pool_bytes_);
    res.moe_offloaded_bytes = demand_moe_bytes > res.moe_resident_bytes ? (demand_moe_bytes - res.moe_resident_bytes) : 0u;

    const uint64_t soc_used = res.kv_admitted_bytes + res.moe_resident_bytes;
    res.vmem_cap_respected  = (soc_used <= eff_budget_bytes_);
    if (demand_kv_bytes + demand_moe_bytes > eff_budget_bytes_) {
        stats_.n_vmem_oom_prevented++;
    }
    if (soc_used > stats_.peak_soc_used_bytes) {
        stats_.peak_soc_used_bytes = soc_used;
    }

    // PDScope PCIe bus seesaw arbitration: protect decode bandwidth during mixed/prefill concurrency
    if (phase == HTP_EXT_PDSCOPE_MIXED && prefill_xfer_bytes > 0) {
        res.decode_bw_gbps  = cfg_.pcie_bw_gbps * cfg_.decode_bw_reserve;
        res.prefill_bw_gbps = cfg_.pcie_bw_gbps * (1.0 - cfg_.decode_bw_reserve);
    } else if (phase == HTP_EXT_PDSCOPE_PREFILL) {
        res.decode_bw_gbps  = cfg_.pcie_bw_gbps * cfg_.decode_bw_reserve;
        res.prefill_bw_gbps = cfg_.pcie_bw_gbps;
    } else {
        res.decode_bw_gbps  = cfg_.pcie_bw_gbps;
        res.prefill_bw_gbps = 0.0;
    }

    // Tideway cross-layer predictive prefetch hides overlap-bounded bytes behind layer_compute_us
    const uint64_t max_overlap_bytes = (uint64_t) (res.decode_bw_gbps * 1e3 * cfg_.layer_compute_us);
    const uint64_t hidden_bytes      = (std::min)(decode_miss_bytes, (std::min)(predicted_prefetch_bytes, max_overlap_bytes));
    const uint64_t exposed_bytes     = decode_miss_bytes - hidden_bytes;

    res.prefetch_hidden_us = hidden_bytes > 0 ? ((double) hidden_bytes / (res.decode_bw_gbps * 1e3)) : 0.0;
    res.decode_tpot_us     = exposed_bytes > 0
        ? (cfg_.pcie_rtt_us + (double) exposed_bytes / (res.decode_bw_gbps * 1e3))
        : 0.0;

    // Unisolated baseline: decode shares a single FIFO PCIe queue behind prefill_xfer_bytes without Tideway overlap
    const uint64_t unisolated_bytes = decode_miss_bytes + (phase == HTP_EXT_PDSCOPE_MIXED ? prefill_xfer_bytes : 0u);
    res.unisolated_tpot_us = unisolated_bytes > 0
        ? (cfg_.pcie_rtt_us + (double) unisolated_bytes / (cfg_.pcie_bw_gbps * 1e3))
        : 0.0;

    // Energy saved (mJ): SoC-resident experts avoided PCIe/DDR round-trips (nJ/B -> mJ = 1e-6)
    res.step_energy_saved_mj = (double) res.moe_resident_bytes * cfg_.pcie_nj_per_byte * 1e-6;

    stats_.n_steps++;
    stats_.total_prefetch_hit_bytes += hidden_bytes;
    stats_.total_cold_miss_bytes    += exposed_bytes;
    stats_.total_energy_saved_mj    += res.step_energy_saved_mj;
    if (res.decode_tpot_us > stats_.max_decode_tpot_us) {
        stats_.max_decode_tpot_us = res.decode_tpot_us;
    }
    if (res.unisolated_tpot_us > stats_.max_unisolated_tpot_us) {
        stats_.max_unisolated_tpot_us = res.unisolated_tpot_us;
    }
    return res;
}

// ---------------------------------------------------------------------------
// EnerInfer / FUSE Phase-Slack Multi-Component DVFS & Orion mJ/token Governor
// ---------------------------------------------------------------------------

htp_ext_enerinfer_governor::htp_ext_enerinfer_governor(const htp_ext_enerinfer_config & cfg)
    : cfg_(cfg) {
    if (cfg_.burst_soc_w <= 0.1) cfg_.burst_soc_w = 6.8;
    if (cfg_.burst_tok_s <= 0.1) cfg_.burst_tok_s = 32.0;
    reset();
}

void htp_ext_enerinfer_governor::reset() {
    stats_ = htp_ext_enerinfer_stats {};
}

htp_ext_enerinfer_decision htp_ext_enerinfer_governor::decide(const htp_ext_enerinfer_step_input & in) {
    // Sublinear decode speed vs V^2*f power scaling across Hexagon v85 DCVS corners
    // (empirically calibrated to SM8975 Orion measurements: decode is memory-BW bound,
    //  so dropping core corner cuts SoC power much faster than decode tok/s).
    static constexpr double k_speed_mult[5] = { 0.38, 0.56, 0.78, 0.94, 1.00 }; // SVS2..BURST
    static constexpr double k_power_mult[5] = { 0.12, 0.24, 0.42, 0.72, 1.00 };

    htp_ext_enerinfer_decision d;
    const uint32_t toks = in.n_tokens > 0 ? in.n_tokens : 1u;

    // Baseline unoptimized policy: always BURST + PCIe L0 + big-core uclamp active
    const double base_power_w = cfg_.burst_soc_w + cfg_.pcie_l0_idle_w + cfg_.cpu_uclamp_burst_w;
    const double base_step_ms = 1000.0 * (double) toks / cfg_.burst_tok_s;
    const double base_e_mj    = base_power_w * base_step_ms; // W * ms == mJ
    d.baseline_mj_per_tok     = base_e_mj / (double) toks;

    if (in.phase == HTP_EXT_ENERINFER_PACED_IDLE) {
        d.soc_corner          = HTP_EXT_CORNER_SVS2;
        d.pcie_state          = HTP_EXT_PCIE_L1;
        d.cpu_uclamp_min      = 0;
        d.est_tok_s           = 0.0;
        d.est_power_w         = cfg_.burst_soc_w * 0.04 + cfg_.pcie_l1_w;
        d.est_step_ms         = in.slo_ms > 0.0 ? in.slo_ms : 100.0;
        d.mj_per_token        = 0.0;
        d.baseline_mj_per_tok = 0.0;
        d.energy_saved_pct    = 100.0 * (1.0 - d.est_power_w / base_power_w);
        d.within_power_budget = (d.est_power_w <= in.chip_budget_w + 1e-6);
        d.slo_met             = true;

        stats_.n_steps++;
        stats_.n_slo_met++;
        stats_.n_pcie_sleep_steps++;
        stats_.total_energy_mj    += d.est_power_w * d.est_step_ms;
        stats_.baseline_energy_mj += base_power_w * d.est_step_ms;
        return d;
    }

    // PCIe link power management: keep L0 only when eNPU is actively streaming, else L0s/L1
    double pcie_w = cfg_.pcie_l1_w;
    if (in.enpu_active) {
        d.pcie_state = HTP_EXT_PCIE_L0;
        pcie_w       = cfg_.pcie_l0_idle_w;
    } else if (in.phase == HTP_EXT_ENERINFER_PREFILL) {
        d.pcie_state = HTP_EXT_PCIE_L0S;
        pcie_w       = cfg_.pcie_l0s_w;
    } else {
        d.pcie_state = HTP_EXT_PCIE_L1;
        pcie_w       = cfg_.pcie_l1_w;
    }

    // ARM big-core uclamp only during compute-bound prefill with thermal headroom
    const bool thermal_tight = (in.skin_temp_c >= cfg_.target_skin_temp_c - cfg_.thermal_margin_c);
    const bool thermal_hot   = (in.skin_temp_c >= cfg_.target_skin_temp_c);
    if (in.phase == HTP_EXT_ENERINFER_PREFILL && !thermal_tight && in.chip_budget_w > 2.5) {
        d.cpu_uclamp_min = 320u;
    } else {
        d.cpu_uclamp_min = 0u;
    }
    const double uclamp_w = (d.cpu_uclamp_min > 0u) ? cfg_.cpu_uclamp_burst_w : 0.0;

    // Pick lowest-energy corner that fits power/thermal budget and meets phase SLO
    int max_corner = HTP_EXT_CORNER_BURST;
    if (thermal_hot) {
        max_corner = HTP_EXT_CORNER_SVS;
        stats_.n_thermal_stepdowns++;
    } else if (thermal_tight) {
        max_corner = HTP_EXT_CORNER_NOMINAL;
        stats_.n_thermal_stepdowns++;
    } else if (in.phase == HTP_EXT_ENERINFER_DECODE) {
        // Never waste BURST voltage on memory-bound decode (+4% speed for +51% power on SM8975)
        max_corner = HTP_EXT_CORNER_TURBO;
    }

    // Cap corner to chip_budget_w if budget is tighter than corner power
    while (max_corner > HTP_EXT_CORNER_SVS2) {
        const double pw = cfg_.burst_soc_w * k_power_mult[max_corner] + pcie_w + uclamp_w;
        if (pw <= in.chip_budget_w + 1e-6) {
            break;
        }
        --max_corner;
    }

    // Phase-slack energy minimization: choose lowest corner in [SVS2..max_corner] meeting slo_ms
    int chosen = max_corner;
    if (in.slo_ms > 0.0) {
        double best_mj = 1e30;
        for (int c = HTP_EXT_CORNER_SVS2; c <= max_corner; ++c) {
            const double t_s     = cfg_.burst_tok_s * k_speed_mult[c];
            const double step_ms = 1000.0 * (double) toks / t_s;
            const double pw      = cfg_.burst_soc_w * k_power_mult[c] + pcie_w + uclamp_w;
            const double mj      = pw * step_ms / (double) toks;
            if (step_ms <= in.slo_ms + 1e-6 && mj < best_mj) {
                best_mj = mj;
                chosen  = c;
            }
        }
    }

    d.soc_corner          = (htp_ext_soc_vcorner) chosen;
    d.est_tok_s           = cfg_.burst_tok_s * k_speed_mult[chosen];
    d.est_power_w         = cfg_.burst_soc_w * k_power_mult[chosen] + pcie_w + uclamp_w;
    d.est_step_ms         = 1000.0 * (double) toks / d.est_tok_s;
    d.mj_per_token        = d.est_power_w * d.est_step_ms / (double) toks;
    d.energy_saved_pct    = d.baseline_mj_per_tok > 0.0
        ? 100.0 * (1.0 - d.mj_per_token / d.baseline_mj_per_tok)
        : 0.0;
    d.within_power_budget = (d.est_power_w <= in.chip_budget_w + 1e-6);
    d.slo_met             = (in.slo_ms <= 0.0) || (d.est_step_ms <= in.slo_ms + 1e-6);

    stats_.n_steps++;
    stats_.n_tokens_total += toks;
    if (d.slo_met) stats_.n_slo_met++;
    if (d.pcie_state != HTP_EXT_PCIE_L0) stats_.n_pcie_sleep_steps++;
    stats_.total_energy_mj    += d.mj_per_token * (double) toks;
    stats_.baseline_energy_mj += base_e_mj;
    return d;
}

// ---------------------------------------------------------------------------
// FastRPC/MHI Link-Fault, NaN/Inf Poison & 3.8 GB CDSP vmem Circuit Breaker
// ---------------------------------------------------------------------------

htp_ext_fault_breaker::htp_ext_fault_breaker(const htp_ext_breaker_config & cfg)
    : cfg_(cfg) {
    if (cfg_.max_consecutive_faults < 1u) cfg_.max_consecutive_faults = 1u;
    if (cfg_.base_cooldown_steps < 1u)    cfg_.base_cooldown_steps    = 1u;
    if (cfg_.max_cooldown_steps < cfg_.base_cooldown_steps) {
        cfg_.max_cooldown_steps = cfg_.base_cooldown_steps;
    }
    if (cfg_.recovery_probes_needed < 1u) cfg_.recovery_probes_needed = 1u;
    if (cfg_.soc_vmem_hard_cap_bytes == 0 || cfg_.soc_vmem_hard_cap_bytes > 3865470566ULL) {
        cfg_.soc_vmem_hard_cap_bytes = 3865470566ULL;
    }
    reset();
}

void htp_ext_fault_breaker::reset() {
    state_              = HTP_EXT_BREAKER_CLOSED;
    consec_faults_      = 0;
    current_cooldown_   = cfg_.base_cooldown_steps;
    cooldown_remaining_ = 0;
    clean_probes_       = 0;
    stats_              = htp_ext_breaker_stats {};
    stats_.state        = state_;
}

void htp_ext_fault_breaker::trip_open() {
    state_              = HTP_EXT_BREAKER_OPEN;
    cooldown_remaining_ = current_cooldown_;
    clean_probes_       = 0;
    stats_.n_trips++;
    stats_.state        = state_;
}

bool htp_ext_fault_breaker::allow_enpu_dispatch() {
    stats_.n_total_steps++;
    if (state_ == HTP_EXT_BREAKER_CLOSED) {
        stats_.n_enpu_steps++;
        return true;
    }
    if (state_ == HTP_EXT_BREAKER_OPEN) {
        if (cooldown_remaining_ > 0) {
            --cooldown_remaining_;
            stats_.n_soc_fallback_steps++;
            return false;
        }
        state_       = HTP_EXT_BREAKER_HALF_OPEN;
        clean_probes_ = 0;
        stats_.state = state_;
        stats_.n_enpu_steps++;
        return true;
    }
    // HTP_EXT_BREAKER_HALF_OPEN
    stats_.n_enpu_steps++;
    return true;
}

void htp_ext_fault_breaker::record_step_result(htp_ext_fault_kind fault) {
    if (fault == HTP_EXT_FAULT_NONE) {
        consec_faults_ = 0;
        if (state_ == HTP_EXT_BREAKER_HALF_OPEN) {
            ++clean_probes_;
            if (clean_probes_ >= cfg_.recovery_probes_needed) {
                state_            = HTP_EXT_BREAKER_CLOSED;
                current_cooldown_ = cfg_.base_cooldown_steps;
                clean_probes_     = 0;
                stats_.n_recoveries++;
                stats_.state      = state_;
            }
        }
        return;
    }

    if (fault == HTP_EXT_FAULT_NUMERICAL_NAN) {
        stats_.n_nan_quarantined++;
    } else if (fault == HTP_EXT_FAULT_VMEM_OOM) {
        stats_.n_oom_blocked++;
    }

    ++consec_faults_;
    const bool immediate = (fault == HTP_EXT_FAULT_SESSION_CRASH || fault == HTP_EXT_FAULT_LINK_TIMEOUT);

    if (state_ == HTP_EXT_BREAKER_HALF_OPEN) {
        // Probe failed: exponential cooldown backoff and re-open immediately
        const uint32_t next_cd = current_cooldown_ <= cfg_.max_cooldown_steps / 2u
            ? (current_cooldown_ * 2u)
            : cfg_.max_cooldown_steps;
        current_cooldown_ = next_cd;
        trip_open();
        return;
    }

    if (state_ == HTP_EXT_BREAKER_CLOSED && (immediate || consec_faults_ >= cfg_.max_consecutive_faults)) {
        trip_open();
    }
}

bool htp_ext_fault_breaker::check_soc_vmem_admit(uint64_t current_bytes, uint64_t req_bytes) {
    if (current_bytes > cfg_.soc_vmem_hard_cap_bytes ||
        req_bytes > cfg_.soc_vmem_hard_cap_bytes - current_bytes) {
        stats_.n_oom_blocked++;
        return false;
    }
    return true;
}

uint64_t htp_ext_fault_breaker::sanitize_activations_f32(float * buf, size_t n) {
    if (!buf || n == 0) {
        return 0;
    }
    uint64_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(buf[i])) {
            buf[i] = 0.0f;
            ++bad;
        }
    }
    if (bad > 0) {
        stats_.n_nan_quarantined += bad;
    }
    return bad;
}
