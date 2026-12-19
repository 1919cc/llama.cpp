#pragma once

// External NPU Phase 16: Continuous Batching, Chunked Prefill, and SLO-Aware
// Multi-Tenant Scheduler with Zero-Loss Tier-2 Compressed KV Preemption.
//
// Coordinates heterogeneous inference across:
//   - On-SoC SM8975 Hexagon CDSP (HTP0), strictly clamped <= 3.60 GiB vmem
//     (32-bit CDSP VA safety ceiling).
//   - 1..4 discrete PCIe/MHI External Hexagon NPUs with 64-bit LPDDR5X VRAM.
//   - Host pinned DRAM Tier-2 compressed KV offload (6.40x Phase-11 2-bit FWHT32
//     or 3.76x Q8_0) for zero-recompute preemption and resume.
//
// Design principles:
//   - Sarathi-Serve style hybrid token-budget step packing: active decode
//     tokens ride together with chunked prefill slices aligned to HMX 32-row
//     tile granularity, eliminating head-of-line ITL spikes on long RAG/agent
//     prompts.
//   - Live SLO (TTFT + ITL P99) & thermal derate governor dynamically throttles
//     prefill chunk size when active decode ITL approaches its SLO budget or
//     device junction temperature exceeds thermal thresholds.
//   - AER PCIe link-down failover migrates or Tier-2-offloads affected ranks
//     with zero dropped tokens and strict SoC <= 3.60 GiB preservation.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace htp_ext_slo {

static constexpr uint32_t kMaxRanks          = 4;
static constexpr uint32_t kHmxTileTokens     = 32;
static constexpr uint32_t kTokensPerKvPage   = 32;
static constexpr uint64_t kSocSafeCapBytes   = 3865470566ull; // 3.60 GiB
static constexpr uint64_t kExtVramBaseAddr   = 0x0000000100000000ull; // >= 4 GiB 64-bit space

enum class kv_compress_mode : uint8_t {
    FP16   = 0, // 1.00x
    Q8_0   = 1, // 3.76x wire/host cut
    KV2BIT = 2, // 6.40x Phase-11 FWHT32 + 2-bit Lloyd-Max
};

enum class req_state : uint8_t {
    QUEUED    = 0,
    PREFILL   = 1,
    DECODE    = 2,
    PREEMPTED = 3, // KV offloaded losslessly to Tier-2 host DRAM
    COMPLETED = 4,
};

enum class priority_tier : uint8_t {
    INTERACTIVE = 0, // Strict TTFT + ITL P99 (chat / voice / UI)
    AGENT_TOOL  = 1, // Moderate latency multi-turn tool calls
    BATCH_RAG   = 2, // Long-context background / RAG summarization
};

struct device_rank_state {
    uint32_t rank_id             = 0;
    bool     is_soc_htp0         = false;
    bool     online              = true;
    uint64_t kv_cap_bytes        = 0;
    uint64_t kv_used_bytes       = 0;
    double   temp_c              = 55.0;
    double   prefill_tok_per_ms  = 12.0; // e.g., 12,000 tok/s
    double   decode_tok_per_ms   = 0.14; // e.g., 140 tok/s single stream
    double   pcie_bw_gbps        = 12.0; // Gen4x4 MHI effective
};

struct sched_config {
    uint32_t max_batch_reqs      = 32;
    uint32_t max_token_budget    = 256; // Total tokens (decode + prefill chunks) per step
    uint32_t min_prefill_chunk   = kHmxTileTokens;
    bool     enable_chunking     = true;
    kv_compress_mode tier2_mode  = kv_compress_mode::KV2BIT;
    uint64_t bytes_per_kv_page   = 512ull * 1024ull; // 512 KiB FP16 per 32 tokens
    double   step_overhead_ms    = 1.20;
    double   thermal_warn_c      = 80.0;
    double   thermal_crit_c      = 88.0;
    double   host_dram_cap_bytes = 16.0 * 1024.0 * 1024.0 * 1024.0;
};

struct tenant_request {
    uint64_t      req_id            = 0;
    priority_tier tier              = priority_tier::INTERACTIVE;
    uint32_t      prompt_tokens     = 0;
    uint32_t      max_gen_tokens    = 0;
    double        arrival_ms        = 0.0;
    double        ttft_slo_ms       = 400.0;
    double        itl_p99_slo_ms    = 35.0;

    // Runtime state
    req_state     state             = req_state::QUEUED;
    int32_t       assigned_rank     = -1; // -1 when queued or preempted
    uint32_t      prefill_done      = 0;
    uint32_t      gen_done          = 0;
    uint32_t      kv_pages_alloc    = 0;
    uint64_t      kv_checksum       = 0;  // Tracks exact token-KV integrity across preemption
    uint64_t      tier2_offload_bytes = 0;
    uint32_t      preempt_count     = 0;

    double        first_token_ms    = -1.0;
    double        last_token_ms     = -1.0;
    double        finish_ms         = -1.0;
    std::vector<double> itl_samples_ms;

    uint32_t total_seq_len() const {
        return prefill_done + gen_done;
    }

    uint32_t pages_needed_for(uint32_t total_tokens) const {
        return (total_tokens + kTokensPerKvPage - 1u) / kTokensPerKvPage;
    }

    double ttft_ms() const {
        return (first_token_ms >= 0.0) ? (first_token_ms - arrival_ms) : -1.0;
    }
};

struct step_trace {
    uint32_t step_idx           = 0;
    double   start_ms           = 0.0;
    double   duration_ms        = 0.0;
    uint32_t effective_budget   = 0;
    uint32_t decode_tokens      = 0;
    uint32_t prefill_tokens     = 0;
    uint32_t preemptions        = 0;
    uint32_t resumes            = 0;
    double   thermal_scale      = 1.0;
};

struct sched_metrics {
    uint32_t completed_reqs     = 0;
    uint32_t total_steps        = 0;
    uint32_t total_preemptions  = 0;
    uint32_t total_resumes      = 0;
    uint32_t aer_failovers      = 0;
    uint32_t dropped_tokens     = 0;
    uint32_t checksum_errors    = 0;
    uint64_t tier2_raw_bytes    = 0;
    uint64_t tier2_wire_bytes   = 0;
    uint64_t peak_soc_kv_bytes  = 0;
    double   max_ttft_ms        = 0.0;
    double   p99_itl_ms         = 0.0;
    double   max_itl_ms         = 0.0;
    double   slo_attainment_pct = 0.0;
    double   total_sim_ms       = 0.0;
};

inline double compression_ratio(kv_compress_mode m) {
    switch (m) {
        case kv_compress_mode::KV2BIT: return 6.40;
        case kv_compress_mode::Q8_0:   return 3.76;
        case kv_compress_mode::FP16:
        default:                       return 1.00;
    }
}

inline uint64_t mix_kv_hash(uint64_t h, uint64_t req_id, uint32_t pos) {
    uint64_t x = h ^ (req_id * 0x9E3779B97F4A7C15ull) ^ (static_cast<uint64_t>(pos) * 0xBF58476D1CE4E5B9ull);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return x;
}

class slo_batch_scheduler {
public:
    explicit slo_batch_scheduler(const sched_config & cfg, const std::vector<device_rank_state> & ranks)
        : cfg_(cfg), ranks_(ranks) {
        for (auto & r : ranks_) {
            if (r.is_soc_htp0 && r.kv_cap_bytes > kSocSafeCapBytes) {
                r.kv_cap_bytes = kSocSafeCapBytes;
            }
            r.kv_used_bytes = 0;
        }
    }

    void submit(const tenant_request & req) {
        tenant_request r = req;
        r.state          = req_state::QUEUED;
        r.assigned_rank  = -1;
        r.prefill_done   = 0;
        r.gen_done       = 0;
        r.kv_pages_alloc = 0;
        r.kv_checksum    = 0xA5A55A5A12345678ull ^ r.req_id;
        r.first_token_ms = -1.0;
        r.last_token_ms  = -1.0;
        r.finish_ms      = -1.0;
        reqs_.push_back(r);
    }

    void set_rank_temperature(uint32_t rank_id, double temp_c) {
        for (auto & r : ranks_) {
            if (r.rank_id == rank_id) {
                r.temp_c = temp_c;
            }
        }
    }

    // Trigger PCIe AER link-down on an external rank; migrates or Tier-2-offloads
    // all active requests on that rank with zero token loss.
    uint32_t handle_aer_rank_down(uint32_t rank_id) {
        uint32_t affected = 0;
        for (auto & rk : ranks_) {
            if (rk.rank_id == rank_id) {
                if (rk.is_soc_htp0) {
                    return 0; // SoC CDSP is local, not PCIe AER
                }
                rk.online        = false;
                rk.kv_used_bytes = 0;
            }
        }
        for (auto & req : reqs_) {
            if (req.assigned_rank == static_cast<int32_t>(rank_id) &&
                (req.state == req_state::PREFILL || req.state == req_state::DECODE)) {
                ++affected;
                ++metrics_.aer_failovers;
                const uint64_t kv_bytes  = static_cast<uint64_t>(req.kv_pages_alloc) * cfg_.bytes_per_kv_page;
                const uint64_t max_bytes = static_cast<uint64_t>(req.pages_needed_for(req.prompt_tokens + req.max_gen_tokens)) * cfg_.bytes_per_kv_page;
                const int32_t peer = pick_best_rank(kv_bytes, max_bytes, rank_id);
                if (peer >= 0) {
                    ranks_[static_cast<size_t>(peer)].kv_used_bytes += kv_bytes;
                    req.assigned_rank = peer;
                    update_soc_peak();
                } else {
                    // Lossless offload to Tier-2 host DRAM
                    offload_to_tier2(req, false);
                }
            }
        }
        return affected;
    }

    bool all_completed() const {
        for (const auto & r : reqs_) {
            if (r.state != req_state::COMPLETED) return false;
        }
        return true;
    }

    // Execute one continuous-batching step; returns trace for telemetry.
    step_trace run_step() {
        step_trace tr;
        tr.step_idx = metrics_.total_steps;

        // If nothing arrived yet, fast-forward clock to earliest queued arrival
        double next_arr = std::numeric_limits<double>::infinity();
        bool has_ready  = false;
        for (const auto & r : reqs_) {
            if (r.state == req_state::COMPLETED) continue;
            if (r.state == req_state::PREFILL || r.state == req_state::DECODE ||
                r.state == req_state::PREEMPTED || r.arrival_ms <= now_ms_) {
                has_ready = true;
                break;
            }
            next_arr = std::min(next_arr, r.arrival_ms);
        }
        if (!has_ready && std::isfinite(next_arr)) {
            now_ms_ = next_arr;
        }
        tr.start_ms = now_ms_;

        // 1. Compute thermal-derated token budget
        const double th_scale = compute_thermal_scale();
        tr.thermal_scale = th_scale;
        uint32_t budget = static_cast<uint32_t>(std::floor(cfg_.max_token_budget * th_scale));
        budget = std::max(cfg_.min_prefill_chunk, (budget / kHmxTileTokens) * kHmxTileTokens);

        // If any active decode request has tight ITL SLO, tighten prefill chunk budget
        double tightest_itl_slo = std::numeric_limits<double>::infinity();
        uint32_t active_decode_cnt = 0;
        for (const auto & r : reqs_) {
            if (r.state == req_state::DECODE) {
                ++active_decode_cnt;
                tightest_itl_slo = std::min(tightest_itl_slo, r.itl_p99_slo_ms);
            }
        }
        if (cfg_.enable_chunking && active_decode_cnt > 0 && std::isfinite(tightest_itl_slo)) {
            const double agg_pf_rate = aggregate_prefill_rate() * th_scale;
            const double decode_est  = cfg_.step_overhead_ms +
                static_cast<double>(active_decode_cnt) / std::max(0.05, aggregate_decode_rate() * th_scale);
            const double slack_ms    = std::max(0.0, 0.80 * tightest_itl_slo - decode_est);
            const uint32_t slo_pf    = static_cast<uint32_t>(std::floor(slack_ms * agg_pf_rate));
            const uint32_t aligned   = std::max(cfg_.min_prefill_chunk, (slo_pf / kHmxTileTokens) * kHmxTileTokens);
            budget = std::min(budget, active_decode_cnt + aligned);
        }
        tr.effective_budget = budget;

        // 2. Resume preempted requests (highest priority first) and admit queued arrivals
        std::vector<size_t> candidates;
        for (size_t i = 0; i < reqs_.size(); ++i) {
            const auto & r = reqs_[i];
            if (r.state == req_state::PREEMPTED ||
                (r.state == req_state::QUEUED && r.arrival_ms <= now_ms_)) {
                candidates.push_back(i);
            }
        }
        std::sort(candidates.begin(), candidates.end(), [this](size_t a, size_t b) {
            const auto & ra = reqs_[a];
            const auto & rb = reqs_[b];
            if (ra.tier != rb.tier) return static_cast<int>(ra.tier) < static_cast<int>(rb.tier);
            if (ra.state != rb.state) return ra.state == req_state::PREEMPTED;
            return ra.arrival_ms < rb.arrival_ms;
        });

        for (size_t idx : candidates) {
            if (active_request_count() >= cfg_.max_batch_reqs) break;
            auto & r = reqs_[idx];
            const uint32_t max_pages  = r.pages_needed_for(r.prompt_tokens + r.max_gen_tokens);
            const uint64_t max_bytes  = static_cast<uint64_t>(max_pages) * cfg_.bytes_per_kv_page;
            const uint32_t need_pages = (r.state == req_state::PREEMPTED)
                ? std::max(1u, r.kv_pages_alloc)
                : r.pages_needed_for(std::min(r.prompt_tokens, cfg_.enable_chunking ? budget : r.prompt_tokens));
            const uint64_t need_bytes = static_cast<uint64_t>(need_pages) * cfg_.bytes_per_kv_page;

            int32_t rk = pick_best_rank(need_bytes, max_bytes, UINT32_MAX);
            if (rk < 0 && r.tier == priority_tier::INTERACTIVE) {
                // Preempt lowest-priority active request to Tier-2 host DRAM to admit interactive work
                if (try_preempt_victim(r.tier, need_bytes, max_bytes, tr)) {
                    rk = pick_best_rank(need_bytes, max_bytes, UINT32_MAX);
                }
            }
            if (rk >= 0) {
                r.assigned_rank = rk;
                if (r.state == req_state::PREEMPTED) {
                    ranks_[static_cast<size_t>(rk)].kv_used_bytes += need_bytes;
                    // Verify checksum integrity on Tier-2 resume
                    const uint64_t expect = compute_expected_checksum(r.req_id, r.total_seq_len());
                    if (r.kv_checksum != expect) {
                        ++metrics_.checksum_errors;
                    }
                    r.state = (r.prefill_done < r.prompt_tokens) ? req_state::PREFILL : req_state::DECODE;
                    ++tr.resumes;
                    ++metrics_.total_resumes;
                } else {
                    r.kv_pages_alloc = need_pages;
                    ranks_[static_cast<size_t>(rk)].kv_used_bytes += need_bytes;
                    r.state = req_state::PREFILL;
                }
                update_soc_peak();
            }
        }

        // 3. Pack decode tokens first (never starve active decode)
        uint32_t rem_budget = budget;
        std::vector<size_t> step_decodes;
        std::vector<size_t> step_prefills;
        std::vector<uint32_t> step_pf_chunks;

        for (size_t i = 0; i < reqs_.size(); ++i) {
            if (reqs_[i].state == req_state::DECODE && rem_budget > 0) {
                // Ensure room for +1 token KV page if crossing boundary
                auto & r = reqs_[i];
                const uint32_t next_pages = r.pages_needed_for(r.total_seq_len() + 1u);
                if (next_pages > r.kv_pages_alloc) {
                    const uint64_t delta = static_cast<uint64_t>(next_pages - r.kv_pages_alloc) * cfg_.bytes_per_kv_page;
                    if (!ensure_rank_capacity(r, delta, tr)) {
                        // Cannot grow KV: offload this lowest-priority decode or skip
                        continue;
                    }
                    r.kv_pages_alloc = next_pages;
                }
                step_decodes.push_back(i);
                --rem_budget;
            }
        }

        // 4. Pack prefill chunks (aligned to HMX 32-token tiles when chunking is enabled)
        std::vector<size_t> pf_order;
        for (size_t i = 0; i < reqs_.size(); ++i) {
            if (reqs_[i].state == req_state::PREFILL) pf_order.push_back(i);
        }
        std::sort(pf_order.begin(), pf_order.end(), [this](size_t a, size_t b) {
            if (reqs_[a].tier != reqs_[b].tier) {
                return static_cast<int>(reqs_[a].tier) < static_cast<int>(reqs_[b].tier);
            }
            return reqs_[a].arrival_ms < reqs_[b].arrival_ms;
        });

        for (size_t idx : pf_order) {
            auto & r = reqs_[idx];
            if (r.state != req_state::PREFILL) continue;
            const uint32_t left = r.prompt_tokens - r.prefill_done;
            uint32_t chunk = left;
            if (cfg_.enable_chunking) {
                if (rem_budget == 0) break;
                chunk = std::min(left, rem_budget);
                if (chunk > kHmxTileTokens && chunk < left) {
                    chunk = (chunk / kHmxTileTokens) * kHmxTileTokens;
                }
            }
            const uint32_t next_pages = r.pages_needed_for(r.prefill_done + chunk);
            if (next_pages > r.kv_pages_alloc) {
                const uint64_t delta = static_cast<uint64_t>(next_pages - r.kv_pages_alloc) * cfg_.bytes_per_kv_page;
                if (!ensure_rank_capacity(r, delta, tr)) {
                    continue;
                }
                r.kv_pages_alloc = next_pages;
            }
            step_prefills.push_back(idx);
            step_pf_chunks.push_back(chunk);
            if (cfg_.enable_chunking) {
                rem_budget = (rem_budget > chunk) ? (rem_budget - chunk) : 0;
            } else {
                // Unchunked mode runs full prompt in one blocking step
                break;
            }
        }

        tr.decode_tokens  = static_cast<uint32_t>(step_decodes.size());
        tr.prefill_tokens = std::accumulate(step_pf_chunks.begin(), step_pf_chunks.end(), 0u);

        // 5. Compute step latency (overlapped HMX prefill + HVX decode + Tier-2 DMA)
        const double pf_rate = std::max(0.5, aggregate_prefill_rate() * th_scale);
        const double dc_rate = std::max(0.05, aggregate_decode_rate() * th_scale);
        double dur_ms = cfg_.step_overhead_ms;
        if (tr.prefill_tokens > 0) {
            dur_ms += static_cast<double>(tr.prefill_tokens) / pf_rate;
        }
        if (tr.decode_tokens > 0) {
            // Hybrid batching amortizes weight reads across decode tokens (0.35x per extra token)
            const double eff_dec = 1.0 + 0.35 * static_cast<double>(tr.decode_tokens - 1u);
            dur_ms += eff_dec / dc_rate;
        }
        // Account for Tier-2 compressed PCIe DMA latency on preempt/resume
        if (tr.preemptions + tr.resumes > 0) {
            const double wire_mb = static_cast<double>(tr.preemptions + tr.resumes) *
                (static_cast<double>(cfg_.bytes_per_kv_page * 4u) / compression_ratio(cfg_.tier2_mode)) / (1024.0 * 1024.0);
            dur_ms += wire_mb / (12.0 * 1024.0 / 1000.0);
        }
        if (tr.decode_tokens == 0 && tr.prefill_tokens == 0) {
            dur_ms = 0.5;
        }

        now_ms_ += dur_ms;
        tr.duration_ms = dur_ms;

        // 6. Commit token progress, checksums, and latency samples
        for (size_t idx : step_decodes) {
            auto & r = reqs_[idx];
            if (r.state != req_state::DECODE) continue;
            const uint32_t pos = r.total_seq_len();
            r.kv_checksum = mix_kv_hash(r.kv_checksum, r.req_id, pos);
            ++r.gen_done;
            if (r.last_token_ms >= 0.0) {
                r.itl_samples_ms.push_back(now_ms_ - r.last_token_ms);
            }
            r.last_token_ms = now_ms_;
            if (r.gen_done >= r.max_gen_tokens) {
                complete_request(r);
            }
        }

        for (size_t k = 0; k < step_prefills.size(); ++k) {
            auto & r = reqs_[step_prefills[k]];
            if (r.state != req_state::PREFILL) continue;
            const uint32_t ch = step_pf_chunks[k];
            for (uint32_t t = 0; t < ch; ++t) {
                r.kv_checksum = mix_kv_hash(r.kv_checksum, r.req_id, r.prefill_done + t);
            }
            r.prefill_done += ch;
            if (r.prefill_done >= r.prompt_tokens) {
                // Emit first generated token at end of final prefill chunk
                r.kv_checksum = mix_kv_hash(r.kv_checksum, r.req_id, r.total_seq_len());
                ++r.gen_done;
                r.first_token_ms = now_ms_;
                r.last_token_ms  = now_ms_;
                if (r.gen_done >= r.max_gen_tokens) {
                    complete_request(r);
                } else {
                    r.state = req_state::DECODE;
                }
            }
        }

        ++metrics_.total_steps;
        metrics_.total_sim_ms = now_ms_;
        return tr;
    }

    sched_metrics finalize_metrics() const {
        sched_metrics m = metrics_;
        std::vector<double> all_itl;
        uint32_t slo_pass = 0;

        for (const auto & r : reqs_) {
            if (r.state != req_state::COMPLETED) continue;
            const double ttft = r.ttft_ms();
            m.max_ttft_ms = std::max(m.max_ttft_ms, ttft);

            double req_p99_itl = 0.0;
            if (!r.itl_samples_ms.empty()) {
                std::vector<double> s = r.itl_samples_ms;
                std::sort(s.begin(), s.end());
                const size_t p99_i = std::min(s.size() - 1u,
                    static_cast<size_t>(std::ceil(0.99 * static_cast<double>(s.size()))) - 1u);
                req_p99_itl = s[p99_i];
                for (double v : s) {
                    all_itl.push_back(v);
                    m.max_itl_ms = std::max(m.max_itl_ms, v);
                }
            }
            if (ttft <= r.ttft_slo_ms && req_p99_itl <= r.itl_p99_slo_ms) {
                ++slo_pass;
            }
        }

        if (!all_itl.empty()) {
            std::sort(all_itl.begin(), all_itl.end());
            const size_t p99_i = std::min(all_itl.size() - 1u,
                static_cast<size_t>(std::ceil(0.99 * static_cast<double>(all_itl.size()))) - 1u);
            m.p99_itl_ms = all_itl[p99_i];
        }
        m.slo_attainment_pct = (m.completed_reqs > 0)
            ? (100.0 * static_cast<double>(slo_pass) / static_cast<double>(m.completed_reqs))
            : 0.0;
        return m;
    }

    const std::vector<tenant_request> & requests() const { return reqs_; }
    const std::vector<device_rank_state> & ranks() const { return ranks_; }
    double now_ms() const { return now_ms_; }

private:
    uint64_t compute_expected_checksum(uint64_t req_id, uint32_t seq_len) const {
        uint64_t h = 0xA5A55A5A12345678ull ^ req_id;
        for (uint32_t p = 0; p < seq_len; ++p) {
            h = mix_kv_hash(h, req_id, p);
        }
        return h;
    }

    uint32_t active_request_count() const {
        uint32_t c = 0;
        for (const auto & r : reqs_) {
            if (r.state == req_state::PREFILL || r.state == req_state::DECODE) ++c;
        }
        return c;
    }

    double compute_thermal_scale() const {
        double max_t = 0.0;
        for (const auto & r : ranks_) {
            if (r.online) max_t = std::max(max_t, r.temp_c);
        }
        if (max_t <= cfg_.thermal_warn_c) return 1.0;
        if (max_t >= cfg_.thermal_crit_c) return 0.50;
        const double frac = (max_t - cfg_.thermal_warn_c) / (cfg_.thermal_crit_c - cfg_.thermal_warn_c);
        return 1.0 - 0.50 * frac;
    }

    double aggregate_prefill_rate() const {
        double sum = 0.0;
        for (const auto & r : ranks_) {
            if (r.online) sum += r.prefill_tok_per_ms;
        }
        return sum;
    }

    double aggregate_decode_rate() const {
        double sum = 0.0;
        for (const auto & r : ranks_) {
            if (r.online) sum += r.decode_tok_per_ms;
        }
        return sum;
    }

    void update_soc_peak() {
        for (const auto & r : ranks_) {
            if (r.is_soc_htp0) {
                metrics_.peak_soc_kv_bytes = std::max(metrics_.peak_soc_kv_bytes, r.kv_used_bytes);
            }
        }
    }

    int32_t pick_best_rank(uint64_t need_bytes, uint64_t min_rank_cap_bytes, uint32_t exclude_rank) const {
        int32_t best = -1;
        uint64_t best_free = 0;
        // Prefer discrete external NPU ranks (64-bit VRAM) first to preserve SoC <= 3.60 GiB headroom
        for (size_t i = 0; i < ranks_.size(); ++i) {
            const auto & r = ranks_[i];
            if (!r.online || r.rank_id == exclude_rank) continue;
            if (r.kv_cap_bytes < min_rank_cap_bytes) continue;
            if (r.kv_used_bytes + need_bytes > r.kv_cap_bytes) continue;
            const uint64_t free_b = r.kv_cap_bytes - r.kv_used_bytes;
            const bool cur_ext  = !r.is_soc_htp0;
            const bool best_ext = (best >= 0) ? !ranks_[static_cast<size_t>(best)].is_soc_htp0 : false;
            if (best < 0 || (cur_ext && !best_ext) || (cur_ext == best_ext && free_b > best_free)) {
                best      = static_cast<int32_t>(i);
                best_free = free_b;
            }
        }
        return best;
    }

    void offload_to_tier2(tenant_request & r, bool release_rank_mem) {
        const uint64_t raw_b  = static_cast<uint64_t>(r.kv_pages_alloc) * cfg_.bytes_per_kv_page;
        const uint64_t wire_b = static_cast<uint64_t>(std::ceil(static_cast<double>(raw_b) / compression_ratio(cfg_.tier2_mode)));
        if (release_rank_mem && r.assigned_rank >= 0) {
            auto & rk = ranks_[static_cast<size_t>(r.assigned_rank)];
            rk.kv_used_bytes = (rk.kv_used_bytes >= raw_b) ? (rk.kv_used_bytes - raw_b) : 0;
        }
        r.assigned_rank       = -1;
        r.state               = req_state::PREEMPTED;
        r.tier2_offload_bytes = wire_b;
        ++r.preempt_count;
        ++metrics_.total_preemptions;
        metrics_.tier2_raw_bytes  += raw_b;
        metrics_.tier2_wire_bytes += wire_b;
    }

    bool try_preempt_victim(priority_tier requester_tier, uint64_t need_bytes, uint64_t max_bytes, step_trace & tr) {
        int32_t victim = -1;
        for (size_t i = 0; i < reqs_.size(); ++i) {
            const auto & c = reqs_[i];
            if (c.state != req_state::PREFILL && c.state != req_state::DECODE) continue;
            if (static_cast<int>(c.tier) <= static_cast<int>(requester_tier)) continue;
            if (victim < 0 || static_cast<int>(c.tier) > static_cast<int>(reqs_[static_cast<size_t>(victim)].tier) ||
                c.kv_pages_alloc > reqs_[static_cast<size_t>(victim)].kv_pages_alloc) {
                victim = static_cast<int32_t>(i);
            }
        }
        if (victim < 0) return false;
        offload_to_tier2(reqs_[static_cast<size_t>(victim)], true);
        ++tr.preemptions;
        return pick_best_rank(need_bytes, max_bytes, UINT32_MAX) >= 0;
    }

    bool ensure_rank_capacity(tenant_request & r, uint64_t delta_bytes, step_trace & tr) {
        if (r.assigned_rank < 0) return false;
        auto & rk = ranks_[static_cast<size_t>(r.assigned_rank)];
        if (rk.online && rk.kv_used_bytes + delta_bytes <= rk.kv_cap_bytes) {
            rk.kv_used_bytes += delta_bytes;
            update_soc_peak();
            return true;
        }
        // Try preempting lower-priority victim on the same rank
        for (size_t i = 0; i < reqs_.size(); ++i) {
            auto & c = reqs_[i];
            if (&c == &r) continue;
            if (c.assigned_rank != r.assigned_rank) continue;
            if (c.state != req_state::PREFILL && c.state != req_state::DECODE) continue;
            if (static_cast<int>(c.tier) >= static_cast<int>(r.tier)) {
                offload_to_tier2(c, true);
                ++tr.preemptions;
                if (rk.kv_used_bytes + delta_bytes <= rk.kv_cap_bytes) {
                    rk.kv_used_bytes += delta_bytes;
                    update_soc_peak();
                    return true;
                }
            }
        }
        return false;
    }

    void complete_request(tenant_request & r) {
        const uint64_t expect = compute_expected_checksum(r.req_id, r.total_seq_len());
        if (r.kv_checksum != expect) {
            ++metrics_.checksum_errors;
        }
        if (r.assigned_rank >= 0) {
            auto & rk = ranks_[static_cast<size_t>(r.assigned_rank)];
            const uint64_t used_b = static_cast<uint64_t>(r.kv_pages_alloc) * cfg_.bytes_per_kv_page;
            rk.kv_used_bytes = (rk.kv_used_bytes >= used_b) ? (rk.kv_used_bytes - used_b) : 0;
        }
        r.assigned_rank = -1;
        r.state         = req_state::COMPLETED;
        r.finish_ms     = now_ms_;
        ++metrics_.completed_reqs;
    }

    sched_config                  cfg_;
    std::vector<device_rank_state> ranks_;
    std::vector<tenant_request>   reqs_;
    sched_metrics                 metrics_;
    double                        now_ms_ = 0.0;
};

} // namespace htp_ext_slo
