#ifndef HTP_EXT_KV_RADIX_H
#define HTP_EXT_KV_RADIX_H

#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

// External NPU Phase 15: 3-Tier Paged Prefix-KV Radix Cache & Context Migration.
//
// Manages 32-token KV pages across:
//   - Tier 0 (SOC_HTP0):  On-SoC CDSP VRAM, strictly capped <= 3.6 GiB safe ceiling
//                         (32-bit CDSP 3.8 GiB vmem limit minus runtime headroom).
//   - Tier 1 (EXT_NPU):   Discrete PCIe/MHI external NPU 64-bit LPDDR5X/HBC VRAM
//                         (16-64 GiB pool, 64-bit addressing >= 4 GiB).
//   - Tier 2 (HOST_COMP): Host pinned DRAM holding Phase-11 compressed KV pages
//                         (2-bit FWHT32 6.40x or Q8_0 3.76x) for cold prefixes
//                         and transparent AER link-fault failover backup.

enum htp_ext_kv_tier {
    HTP_EXT_KV_TIER_SOC_HTP0  = 0,
    HTP_EXT_KV_TIER_EXT_NPU   = 1,
    HTP_EXT_KV_TIER_HOST_COMP = 2,
};

enum htp_ext_kv_codec_mode {
    HTP_EXT_KV_CODEC_FP16     = 0, // 16.0 bpw (1.00x)
    HTP_EXT_KV_CODEC_Q8_0     = 1, //  4.25 bpw? 8.5 bpw (1.88x vs FP16, 3.76x vs FP32)
    HTP_EXT_KV_CODEC_FWHT_2B  = 2, //  2.50 bpw (6.40x vs FP16)
};

struct htp_ext_kv_radix_config {
    uint32_t page_tokens;          // tokens per KV page (default 32)
    uint32_t n_layers;             // e.g. 48 (Inkling-2-Mini / 26B)
    uint32_t n_kv_heads;           // e.g. 8
    uint32_t head_dim;             // e.g. 128
    uint64_t soc_total_vmem_cap;   // hard safe ceiling <= 3.6 GiB (3865470566 B)
    uint64_t soc_weights_bytes;    // SoC HTP0 weight footprint
    uint64_t soc_kv_budget_bytes;  // Tier-0 KV budget (clamped to cap - weights)
    uint64_t ext_npu_kv_bytes;     // Tier-1 discrete eNPU KV VRAM budget (64-bit)
    uint64_t host_comp_kv_bytes;   // Tier-2 compressed host DRAM KV budget
    uint32_t n_ext_npus;           // 1..4 discrete eNPU ranks
    double   pcie_bw_gbs;          // effective PCIe/MHI bandwidth (GB/s)
    double   pcie_rtt_us;          // PCIe/MHI RPC RTT (us)
    double   prefill_tok_per_s;    // baseline cold prefill rate (tok/s)
    double   prefill_power_w;      // baseline SoC+eNPU prefill power (W)
    double   pcie_transfer_w;      // incremental link+DMA power during migration (W)
    htp_ext_kv_codec_mode comp_codec; // Tier-2 & wire compression mode
};

struct htp_ext_kv_page {
    uint64_t        hash_key;
    uint64_t        parent_hash;
    uint64_t        dev_addr;       // 32-bit SoC VA or 64-bit discrete VRAM (>= 4 GiB) or host tag
    uint64_t        bytes_tier;     // resident size in current tier
    uint64_t        bytes_fp16;     // uncompressed FP16 KV page size (K + V)
    uint64_t        bytes_comp;     // compressed size for Tier-2 / wire xfer
    uint64_t        last_access;    // monotonic LRU clock
    uint32_t        pin_count;      // active session reference count (CoW)
    uint32_t        ext_rank;       // assigned eNPU rank when in Tier 1
    htp_ext_kv_tier tier;
    bool            has_host_backup; // shadowed in Tier-2 compressed host DRAM for AER safety
};

struct htp_ext_kv_prefix_result {
    uint32_t total_pages;
    uint32_t hit_pages;
    uint32_t hit_tier0;
    uint32_t hit_tier1;
    uint32_t hit_tier2;
    uint32_t miss_pages;
    uint64_t wire_bytes_actual;
    uint64_t wire_bytes_uncomp;
    double   cold_ttft_ms;
    double   cached_ttft_ms;
    double   ttft_speedup;
    double   cold_energy_mj;
    double   cached_energy_mj;
    double   energy_saved_pct;
};

struct htp_ext_kv_aer_report {
    uint32_t failed_rank;
    uint32_t affected_pages;
    uint32_t rehydrated_to_soc;
    uint32_t migrated_to_peer;
    uint32_t lost_pages;
    bool     vmem_safe;
};

static constexpr uint64_t HTP_EXT_KV_SAFE_SOC_CAP_BYTES = 3865470566ull; // 3.60 GiB
static constexpr uint64_t HTP_EXT_KV_DISCRETE_VA_BASE   = 0x0000000100000000ull; // 4 GiB+

static inline uint64_t htp_ext_kv_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

static inline uint64_t htp_ext_kv_chain_hash(uint64_t parent_hash, const uint32_t * tokens, uint32_t n) {
    uint64_t h = htp_ext_kv_splitmix64(parent_hash ^ (static_cast<uint64_t>(n) << 32));
    for (uint32_t i = 0; i < n; ++i) {
        h = htp_ext_kv_splitmix64(h ^ (static_cast<uint64_t>(tokens[i]) + 0x9e3779b9u * (i + 1u)));
    }
    return h ? h : 1ull;
}

static inline double htp_ext_kv_codec_ratio_vs_fp16(htp_ext_kv_codec_mode mode) {
    switch (mode) {
        case HTP_EXT_KV_CODEC_FWHT_2B: return 6.40; // 16.0 / 2.50 bpw
        case HTP_EXT_KV_CODEC_Q8_0:    return 1.88235294; // 16.0 / 8.50 bpw
        case HTP_EXT_KV_CODEC_FP16:
        default:                       return 1.0;
    }
}

static inline uint64_t htp_ext_kv_page_fp16_bytes(const htp_ext_kv_radix_config & cfg) {
    // K + V tensors in FP16 (2 bytes each): 2 * layers * kv_heads * head_dim * page_tokens * 2
    return 4ull * cfg.n_layers * cfg.n_kv_heads * cfg.head_dim * cfg.page_tokens;
}

static inline uint64_t htp_ext_kv_page_comp_bytes(const htp_ext_kv_radix_config & cfg) {
    const uint64_t fp16_b = htp_ext_kv_page_fp16_bytes(cfg);
    if (cfg.comp_codec == HTP_EXT_KV_CODEC_FWHT_2B) {
        // 10 B per 32 dims (2.50 bpw): fp16_b * 10 / 64 = fp16_b * 5 / 32
        return (fp16_b * 5ull + 31ull) / 32ull;
    }
    if (cfg.comp_codec == HTP_EXT_KV_CODEC_Q8_0) {
        // 34 B per 32 dims (8.50 bpw): fp16_b * 34 / 64 = fp16_b * 17 / 32
        return (fp16_b * 17ull + 31ull) / 32ull;
    }
    return fp16_b;
}

class htp_ext_kv_radix_cache {
public:
    explicit htp_ext_kv_radix_cache(const htp_ext_kv_radix_config & cfg) : cfg_(cfg) {
        if (cfg_.soc_total_vmem_cap == 0 || cfg_.soc_total_vmem_cap > HTP_EXT_KV_SAFE_SOC_CAP_BYTES) {
            cfg_.soc_total_vmem_cap = HTP_EXT_KV_SAFE_SOC_CAP_BYTES;
        }
        const uint64_t max_kv = (cfg_.soc_total_vmem_cap > cfg_.soc_weights_bytes)
            ? (cfg_.soc_total_vmem_cap - cfg_.soc_weights_bytes) : 0ull;
        if (cfg_.soc_kv_budget_bytes > max_kv) {
            cfg_.soc_kv_budget_bytes = max_kv;
        }
        if (cfg_.n_ext_npus == 0) cfg_.n_ext_npus = 1;
        if (cfg_.n_ext_npus > 4)  cfg_.n_ext_npus = 4;
        rank_online_.assign(cfg_.n_ext_npus, true);
    }

    uint64_t used_bytes(htp_ext_kv_tier t) const { return used_[static_cast<int>(t)]; }
    uint64_t soc_kv_budget() const { return cfg_.soc_kv_budget_bytes; }
    bool     soc_vmem_safe() const { return (cfg_.soc_weights_bytes + used_[0]) <= cfg_.soc_total_vmem_cap; }
    size_t   page_count() const { return pages_.size(); }

    // Match longest cached prefix and estimate TTFT / PCIe wire / energy savings.
    htp_ext_kv_prefix_result lookup_prefix(const std::vector<uint32_t> & tokens, bool promote_to_tier0) {
        htp_ext_kv_prefix_result r {};
        const uint32_t pt = cfg_.page_tokens;
        r.total_pages = static_cast<uint32_t>(tokens.size() / pt);
        const uint64_t fp16_b = htp_ext_kv_page_fp16_bytes(cfg_);
        const uint64_t comp_b = htp_ext_kv_page_comp_bytes(cfg_);

        uint64_t parent = 0;
        for (uint32_t p = 0; p < r.total_pages; ++p) {
            const uint64_t h = htp_ext_kv_chain_hash(parent, &tokens[p * pt], pt);
            auto it = pages_.find(h);
            if (it == pages_.end()) {
                break;
            }
            htp_ext_kv_page & pg = it->second;
            pg.last_access = ++clock_;
            r.hit_pages++;
            if (pg.tier == HTP_EXT_KV_TIER_SOC_HTP0) {
                r.hit_tier0++;
            } else if (pg.tier == HTP_EXT_KV_TIER_EXT_NPU) {
                r.hit_tier1++;
                if (promote_to_tier0) {
                    r.wire_bytes_actual += comp_b;
                    r.wire_bytes_uncomp += fp16_b;
                    migrate_page_(pg, HTP_EXT_KV_TIER_SOC_HTP0, 0);
                }
            } else {
                r.hit_tier2++;
                r.wire_bytes_actual += comp_b;
                r.wire_bytes_uncomp += fp16_b;
                if (promote_to_tier0) {
                    migrate_page_(pg, HTP_EXT_KV_TIER_SOC_HTP0, 0);
                } else {
                    const uint32_t rk = pick_online_rank_(p);
                    if (rk < cfg_.n_ext_npus) {
                        migrate_page_(pg, HTP_EXT_KV_TIER_EXT_NPU, rk);
                    }
                }
            }
            parent = h;
        }

        r.miss_pages = r.total_pages - r.hit_pages;
        const double total_tok = static_cast<double>(tokens.size());
        const double miss_tok  = static_cast<double>(tokens.size() - static_cast<size_t>(r.hit_pages) * pt);
        r.cold_ttft_ms = (total_tok / cfg_.prefill_tok_per_s) * 1000.0;
        const double xfer_ms = (r.wire_bytes_actual > 0)
            ? ((static_cast<double>(r.wire_bytes_actual) / (cfg_.pcie_bw_gbs * 1e9)) * 1000.0 + (cfg_.pcie_rtt_us * 1e-3))
            : 0.0;
        const double comp_ms = (miss_tok / cfg_.prefill_tok_per_s) * 1000.0;
        r.cached_ttft_ms = comp_ms + xfer_ms;
        r.ttft_speedup   = (r.cached_ttft_ms > 1e-9) ? (r.cold_ttft_ms / r.cached_ttft_ms) : 1.0;

        r.cold_energy_mj   = cfg_.prefill_power_w * r.cold_ttft_ms; // W * ms = mJ
        r.cached_energy_mj = cfg_.prefill_power_w * comp_ms + cfg_.pcie_transfer_w * xfer_ms;
        r.energy_saved_pct = (r.cold_energy_mj > 1e-9)
            ? (100.0 * (1.0 - r.cached_energy_mj / r.cold_energy_mj)) : 0.0;
        return r;
    }

    // Insert or CoW-pin all full pages of a token sequence. Returns list of page hashes.
    std::vector<uint64_t> insert_and_pin(
            const std::vector<uint32_t> & tokens,
            htp_ext_kv_tier preferred_tier,
            bool enable_host_backup) {
        const uint32_t pt = cfg_.page_tokens;
        const uint32_t np = static_cast<uint32_t>(tokens.size() / pt);
        const uint64_t fp16_b = htp_ext_kv_page_fp16_bytes(cfg_);
        const uint64_t comp_b = htp_ext_kv_page_comp_bytes(cfg_);

        std::vector<uint64_t> hashes;
        hashes.reserve(np);
        uint64_t parent = 0;
        for (uint32_t p = 0; p < np; ++p) {
            const uint64_t h = htp_ext_kv_chain_hash(parent, &tokens[p * pt], pt);
            hashes.push_back(h);
            auto it = pages_.find(h);
            if (it != pages_.end()) {
                it->second.pin_count++;
                it->second.last_access = ++clock_;
                if (enable_host_backup) {
                    it->second.has_host_backup = true;
                }
                parent = h;
                continue;
            }

            htp_ext_kv_tier dst_tier = preferred_tier;
            uint32_t rk = pick_online_rank_(p);
            if (dst_tier == HTP_EXT_KV_TIER_EXT_NPU && rk >= cfg_.n_ext_npus) {
                dst_tier = HTP_EXT_KV_TIER_SOC_HTP0;
            }
            if (!make_room_(dst_tier, tier_page_bytes_(dst_tier, fp16_b, comp_b))) {
                // Overflow cleanly to next available tier
                if (dst_tier == HTP_EXT_KV_TIER_SOC_HTP0 && rk < cfg_.n_ext_npus &&
                    make_room_(HTP_EXT_KV_TIER_EXT_NPU, fp16_b)) {
                    dst_tier = HTP_EXT_KV_TIER_EXT_NPU;
                } else if (make_room_(HTP_EXT_KV_TIER_HOST_COMP, comp_b)) {
                    dst_tier = HTP_EXT_KV_TIER_HOST_COMP;
                } else {
                    parent = h;
                    continue;
                }
            }

            htp_ext_kv_page pg {};
            pg.hash_key        = h;
            pg.parent_hash     = parent;
            pg.bytes_fp16      = fp16_b;
            pg.bytes_comp      = comp_b;
            pg.bytes_tier      = tier_page_bytes_(dst_tier, fp16_b, comp_b);
            pg.last_access     = ++clock_;
            pg.pin_count       = 1;
            pg.tier            = dst_tier;
            pg.ext_rank        = (dst_tier == HTP_EXT_KV_TIER_EXT_NPU) ? rk : 0u;
            pg.dev_addr        = alloc_dev_addr_(dst_tier, pg.bytes_tier);
            pg.has_host_backup = enable_host_backup || (dst_tier == HTP_EXT_KV_TIER_HOST_COMP);

            used_[static_cast<int>(dst_tier)] += pg.bytes_tier;
            pages_[h] = pg;
            parent = h;
        }
        return hashes;
    }

    void unpin_pages(const std::vector<uint64_t> & hashes) {
        for (uint64_t h : hashes) {
            auto it = pages_.find(h);
            if (it != pages_.end() && it->second.pin_count > 0) {
                it->second.pin_count--;
            }
        }
    }

    // Handle PCIe/MHI AER link-down on failed_rank:
    // re-hydrate pinned pages to an online peer eNPU or SoC Tier-0 (strictly <= 3.6 GiB cap).
    htp_ext_kv_aer_report on_aer_link_fault(uint32_t failed_rank) {
        htp_ext_kv_aer_report rep {};
        rep.failed_rank = failed_rank;
        if (failed_rank < rank_online_.size()) {
            rank_online_[failed_rank] = false;
        }

        std::vector<uint64_t> victims;
        for (auto & kv : pages_) {
            htp_ext_kv_page & pg = kv.second;
            if (pg.tier == HTP_EXT_KV_TIER_EXT_NPU && pg.ext_rank == failed_rank) {
                victims.push_back(kv.first);
            }
        }
        rep.affected_pages = static_cast<uint32_t>(victims.size());

        for (uint64_t h : victims) {
            auto it = pages_.find(h);
            if (it == pages_.end()) continue;
            htp_ext_kv_page & pg = it->second;
            if (!pg.has_host_backup) {
                used_[static_cast<int>(pg.tier)] -= pg.bytes_tier;
                pages_.erase(it);
                rep.lost_pages++;
                continue;
            }
            const uint32_t peer = pick_online_rank_(static_cast<uint32_t>(h));
            if (peer < cfg_.n_ext_npus && pg.pin_count > 0) {
                pg.ext_rank = peer;
                pg.dev_addr = alloc_dev_addr_(HTP_EXT_KV_TIER_EXT_NPU, pg.bytes_tier);
                rep.migrated_to_peer++;
            } else if (pg.pin_count > 0 && migrate_page_(pg, HTP_EXT_KV_TIER_SOC_HTP0, 0)) {
                rep.rehydrated_to_soc++;
            } else if (migrate_page_(pg, HTP_EXT_KV_TIER_HOST_COMP, 0)) {
                // Safely parked in Tier-2 compressed host DRAM without violating 3.6 GiB SoC cap
            } else {
                used_[static_cast<int>(pg.tier)] -= pg.bytes_tier;
                pages_.erase(it);
                rep.lost_pages++;
            }
        }

        rep.vmem_safe = soc_vmem_safe();
        return rep;
    }

    const htp_ext_kv_page * find_page(uint64_t hash_key) const {
        auto it = pages_.find(hash_key);
        return (it != pages_.end()) ? &it->second : nullptr;
    }

private:
    uint64_t tier_budget_(htp_ext_kv_tier t) const {
        if (t == HTP_EXT_KV_TIER_SOC_HTP0)  return cfg_.soc_kv_budget_bytes;
        if (t == HTP_EXT_KV_TIER_EXT_NPU)   return cfg_.ext_npu_kv_bytes;
        return cfg_.host_comp_kv_bytes;
    }

    static uint64_t tier_page_bytes_(htp_ext_kv_tier t, uint64_t fp16_b, uint64_t comp_b) {
        return (t == HTP_EXT_KV_TIER_HOST_COMP) ? comp_b : fp16_b;
    }

    uint32_t pick_online_rank_(uint32_t seed) const {
        for (uint32_t k = 0; k < cfg_.n_ext_npus; ++k) {
            const uint32_t rk = (seed + k) % cfg_.n_ext_npus;
            if (rank_online_[rk]) return rk;
        }
        return cfg_.n_ext_npus; // none online
    }

    uint64_t alloc_dev_addr_(htp_ext_kv_tier t, uint64_t bytes) {
        const uint64_t aligned = (bytes + 4095ull) & ~4095ull;
        if (t == HTP_EXT_KV_TIER_SOC_HTP0) {
            const uint64_t a = next_soc_addr_;
            next_soc_addr_ += aligned;
            return a;
        }
        if (t == HTP_EXT_KV_TIER_EXT_NPU) {
            const uint64_t a = next_ext_addr_;
            next_ext_addr_ += aligned;
            return a;
        }
        const uint64_t a = next_host_addr_;
        next_host_addr_ += aligned;
        return a;
    }

    bool migrate_page_(htp_ext_kv_page & pg, htp_ext_kv_tier dst_tier, uint32_t dst_rank) {
        if (pg.tier == dst_tier) return true;
        const uint64_t need = tier_page_bytes_(dst_tier, pg.bytes_fp16, pg.bytes_comp);
        if (!make_room_(dst_tier, need)) {
            return false;
        }
        used_[static_cast<int>(pg.tier)] -= pg.bytes_tier;
        pg.tier       = dst_tier;
        pg.ext_rank   = (dst_tier == HTP_EXT_KV_TIER_EXT_NPU) ? dst_rank : 0u;
        pg.bytes_tier = need;
        pg.dev_addr   = alloc_dev_addr_(dst_tier, need);
        if (dst_tier == HTP_EXT_KV_TIER_HOST_COMP) {
            pg.has_host_backup = true;
        }
        used_[static_cast<int>(dst_tier)] += need;
        return true;
    }

    // Evict or demote unpinned LRU pages in tier t until `need` bytes fit.
    bool make_room_(htp_ext_kv_tier t, uint64_t need) {
        const uint64_t budget = tier_budget_(t);
        if (need > budget) return false;
        while (used_[static_cast<int>(t)] + need > budget) {
            uint64_t victim_h = 0;
            uint64_t best_lru = UINT64_MAX;
            for (const auto & kv : pages_) {
                const htp_ext_kv_page & p = kv.second;
                if (p.tier == t && p.pin_count == 0 && p.last_access < best_lru) {
                    best_lru = p.last_access;
                    victim_h = kv.first;
                }
            }
            if (victim_h == 0) {
                return false; // all pages in tier t are pinned
            }
            auto it = pages_.find(victim_h);
            htp_ext_kv_page & vp = it->second;
            // Demote down hierarchy if possible (Tier 0 -> Tier 1 -> Tier 2); else evict.
            if (t == HTP_EXT_KV_TIER_SOC_HTP0) {
                const uint32_t rk = pick_online_rank_(static_cast<uint32_t>(victim_h));
                if (rk < cfg_.n_ext_npus && (used_[1] + vp.bytes_fp16 <= cfg_.ext_npu_kv_bytes)) {
                    used_[0] -= vp.bytes_tier;
                    vp.tier       = HTP_EXT_KV_TIER_EXT_NPU;
                    vp.ext_rank   = rk;
                    vp.bytes_tier = vp.bytes_fp16;
                    vp.dev_addr   = alloc_dev_addr_(HTP_EXT_KV_TIER_EXT_NPU, vp.bytes_tier);
                    used_[1] += vp.bytes_tier;
                    continue;
                }
                if (used_[2] + vp.bytes_comp <= cfg_.host_comp_kv_bytes) {
                    used_[0] -= vp.bytes_tier;
                    vp.tier            = HTP_EXT_KV_TIER_HOST_COMP;
                    vp.bytes_tier      = vp.bytes_comp;
                    vp.dev_addr        = alloc_dev_addr_(HTP_EXT_KV_TIER_HOST_COMP, vp.bytes_tier);
                    vp.has_host_backup = true;
                    used_[2] += vp.bytes_tier;
                    continue;
                }
            } else if (t == HTP_EXT_KV_TIER_EXT_NPU) {
                if (used_[2] + vp.bytes_comp <= cfg_.host_comp_kv_bytes) {
                    used_[1] -= vp.bytes_tier;
                    vp.tier            = HTP_EXT_KV_TIER_HOST_COMP;
                    vp.bytes_tier      = vp.bytes_comp;
                    vp.dev_addr        = alloc_dev_addr_(HTP_EXT_KV_TIER_HOST_COMP, vp.bytes_tier);
                    vp.has_host_backup = true;
                    used_[2] += vp.bytes_tier;
                    continue;
                }
            }
            used_[static_cast<int>(t)] -= vp.bytes_tier;
            pages_.erase(it);
        }
        return true;
    }

    htp_ext_kv_radix_config                      cfg_;
    uint64_t                                     used_[3] = { 0, 0, 0 };
    uint64_t                                     clock_   = 0;
    uint64_t                                     next_soc_addr_  = 0x10000000ull;
    uint64_t                                     next_ext_addr_  = HTP_EXT_KV_DISCRETE_VA_BASE;
    uint64_t                                     next_host_addr_ = 0x800000000000ull;
    std::vector<bool>                            rank_online_;
    std::unordered_map<uint64_t, htp_ext_kv_page> pages_;
};

#endif // HTP_EXT_KV_RADIX_H
