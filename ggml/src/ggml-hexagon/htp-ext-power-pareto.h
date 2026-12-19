#pragma once

// External NPU Phase 17: Heterogeneous SoC+eNPU Power-Performance Pareto,
// Phase-Aware DCVS, PCIe/MHI ASPM Link-State & Dual-Zone Thermal Governor.
//
// Models and governs energy-optimal inference across:
//   - On-SoC SM8975 Hexagon CDSP (HTP0, <= 3.60 GiB safe VA ceiling)
//   - 1..4 discrete PCIe/MHI External Hexagon NPUs (LPDDR5X + HBC)
//
// Core capabilities:
//   1. Phase-aware DCVS (PREFILL compute-bound -> TURBO/NOM_PLUS; DECODE
//      memory-BW-bound -> SVS_L1/NOM; IDLE -> LOW_SVS), maximizing tokens/Joule
//      while meeting TTFT/ITL SLOs.
//   2. PCIe/MHI ASPM link-state controller (L0 / L0s / L1.1 / L1.2) with
//      wake-latency hysteresis + small-prompt local-SoC wake-avoidance
//      (keeps short prompts <= wake_token_thresh on SoC HTP0 to avoid paying
//      discrete D3hot/L1.2 wake energy).
//   3. Dual-zone RC thermal simulator & smooth hysteresis DVFS governor
//      (T_soc, T_enpu <= 85 C) preventing frequency thrashing and thermal trip.
//   4. TDP profile presets (PERF, BALANCED, ECO_MOBILE, THERMAL_EMERGENCY)
//      with strict SoC <= 3.60 GiB vmem safety enforcement.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace htp_ext_power {

static constexpr uint64_t kSocSafeVmemBytes = 3865470566ull; // 3.60 GiB

enum class exec_phase : uint8_t {
    IDLE    = 0,
    PREFILL = 1,
    DECODE  = 2,
};

enum class dcvs_corner : uint8_t {
    LOW_SVS  = 0, // ~0.40x clock, ~0.22x dynamic power
    SVS_L1   = 1, // ~0.62x clock, ~0.42x dynamic power
    NOM      = 2, // ~0.82x clock, ~0.68x dynamic power
    TURBO    = 3, // 1.00x clock, 1.00x dynamic power
};

enum class pcie_aspm_state : uint8_t {
    L0   = 0, // Active Gen4x4 (0 us wake, full link power)
    L0S  = 1, // Fast standby (2 us wake, 0.55x link power)
    L1_1 = 2, // Clock-gated substate (35 us wake, 0.22x link power)
    L1_2 = 3, // Deep power-down (180 us wake, 0.05x link power)
};

enum class power_profile : uint8_t {
    PERF              = 0,
    BALANCED          = 1,
    ECO_MOBILE        = 2,
    THERMAL_EMERGENCY = 3,
};

struct corner_spec {
    double freq_scale;       // Compute scaling (HMX/HVX)
    double mem_bw_scale;     // Effective LPDDR5X BW scaling (saturates below TURBO!)
    double dyn_power_scale;  // Dynamic power relative to TURBO
};

inline corner_spec get_corner_spec(dcvs_corner c) {
    switch (c) {
        case dcvs_corner::LOW_SVS: return { 0.40, 0.58, 0.22 };
        case dcvs_corner::SVS_L1:  return { 0.62, 0.86, 0.42 };
        case dcvs_corner::NOM:     return { 0.82, 0.96, 0.68 };
        case dcvs_corner::TURBO:
        default:                   return { 1.00, 1.00, 1.00 };
    }
}

inline double aspm_power_watts(pcie_aspm_state st, double active_link_w) {
    switch (st) {
        case pcie_aspm_state::L0:   return active_link_w;
        case pcie_aspm_state::L0S:  return active_link_w * 0.55;
        case pcie_aspm_state::L1_1: return active_link_w * 0.22;
        case pcie_aspm_state::L1_2:
        default:                    return active_link_w * 0.05;
    }
}

inline double aspm_wake_ms(pcie_aspm_state from) {
    switch (from) {
        case pcie_aspm_state::L0:   return 0.0;
        case pcie_aspm_state::L0S:  return 0.002;
        case pcie_aspm_state::L1_1: return 0.035;
        case pcie_aspm_state::L1_2:
        default:                    return 0.180;
    }
}

inline double aspm_wake_energy_mj(pcie_aspm_state from) {
    switch (from) {
        case pcie_aspm_state::L0:   return 0.0;
        case pcie_aspm_state::L0S:  return 0.02;
        case pcie_aspm_state::L1_1: return 0.60;
        case pcie_aspm_state::L1_2:
        default:                    return 4.50; // PHY retrain + LPDDR5X self-refresh exit
    }
}

struct platform_power_model {
    // SoC SM8975 HTP0 parameters
    double soc_turbo_dyn_w        = 6.8;
    double soc_static_w           = 0.85;
    double soc_prefill_tps_turbo  = 11500.0; // tok/s
    double soc_decode_tps_turbo   = 145.0;   // tok/s
    double soc_thermal_cap_j_c    = 14.0;    // J/C
    double soc_thermal_res_c_w    = 5.2;     // C/W

    // Discrete External NPU (PCIe/MHI + LPDDR5X) parameters
    uint32_t n_ext_npus           = 1;
    double ext_turbo_dyn_w        = 11.5;
    double ext_static_w           = 1.40;
    double ext_pcie_link_w        = 1.80;
    double ext_prefill_tps_turbo  = 24000.0; // tok/s per eNPU
    double ext_decode_tps_turbo   = 210.0;   // tok/s per eNPU
    double ext_thermal_cap_j_c    = 22.0;    // J/C
    double ext_thermal_res_c_w    = 3.4;     // C/W

    double ambient_c              = 32.0;
    double temp_warn_c            = 76.0;
    double temp_target_c          = 81.0;
    double temp_crit_c            = 85.0;
    double temp_hyst_c            = 3.0;
    uint32_t wake_token_thresh    = 256; // Keep small prompts local on SoC HTP0 if eNPU asleep
};

struct workload_step {
    exec_phase phase              = exec_phase::DECODE;
    uint32_t   tokens             = 1;
    uint64_t   working_set_bytes  = 2000000000ull; // 2.0 GB
    double     idle_gap_ms        = 0.0;
    double     latency_slo_ms     = 50.0;
};

struct step_decision {
    bool            use_ext_npu   = false;
    dcvs_corner     soc_corner    = dcvs_corner::NOM;
    dcvs_corner     ext_corner    = dcvs_corner::LOW_SVS;
    pcie_aspm_state link_state    = pcie_aspm_state::L1_2;
    double          latency_ms    = 0.0;
    double          energy_mj     = 0.0;
    double          soc_power_w   = 0.0;
    double          ext_power_w   = 0.0;
    double          soc_temp_c    = 32.0;
    double          ext_temp_c    = 32.0;
    bool            soc_vmem_safe = true;
};

struct pareto_summary {
    uint64_t total_tokens         = 0;
    double   total_time_ms        = 0.0;
    double   total_energy_mj      = 0.0;
    double   mj_per_token         = 0.0;
    double   tokens_per_joule     = 0.0;
    double   avg_tps              = 0.0;
    double   max_soc_temp_c       = 0.0;
    double   max_ext_temp_c       = 0.0;
    uint32_t ext_wake_events      = 0;
    uint32_t local_soc_bypasses   = 0;
    uint32_t thermal_throttle_cnt = 0;
    uint32_t corner_oscillations  = 0;
    uint32_t vmem_violations      = 0;
};

class power_pareto_governor {
public:
    explicit power_pareto_governor(const platform_power_model & model, power_profile prof = power_profile::BALANCED)
        : m_(model), profile_(prof), soc_temp_c_(model.ambient_c + 10.0), ext_temp_c_(model.ambient_c + 8.0) {}

    void set_profile(power_profile p) { profile_ = p; }
    void set_temperatures(double soc_c, double ext_c) { soc_temp_c_ = soc_c; ext_temp_c_ = ext_c; }
    void set_aspm_state(pcie_aspm_state st) { link_state_ = st; }

    double soc_temp_c() const { return soc_temp_c_; }
    double ext_temp_c() const { return ext_temp_c_; }
    pcie_aspm_state link_state() const { return link_state_; }

    // Evaluate a workload step using the governor (or force fixed corner for A/B baseline comparison).
    step_decision run_step(const workload_step & w, bool force_fixed_corner = false, dcvs_corner fixed_corner = dcvs_corner::TURBO) {
        step_decision d;

        // 1. Handle inter-step idle gap: transition PCIe ASPM deeper & cool RC junctions
        if (w.idle_gap_ms > 0.0) {
            advance_idle(w.idle_gap_ms, d);
        }

        if (w.phase == exec_phase::IDLE || w.tokens == 0) {
            d.soc_corner = dcvs_corner::LOW_SVS;
            d.ext_corner = dcvs_corner::LOW_SVS;
            d.link_state = link_state_;
            d.soc_temp_c = soc_temp_c_;
            d.ext_temp_c = ext_temp_c_;
            return d;
        }

        // 2. Decide whether to wake/use external NPU or stay local on SoC HTP0
        const bool fits_soc = (w.working_set_bytes <= kSocSafeVmemBytes);
        bool use_ext = false;
        if (m_.n_ext_npus == 0) {
            use_ext = false;
        } else if (!fits_soc) {
            // Mandatory offload when working set exceeds 3.60 GiB 32-bit CDSP ceiling
            use_ext = true;
        } else if (profile_ == power_profile::THERMAL_EMERGENCY && ext_temp_c_ >= m_.temp_crit_c) {
            use_ext = false;
        } else if (link_state_ == pcie_aspm_state::L1_2 && w.tokens <= m_.wake_token_thresh &&
                   profile_ != power_profile::PERF && !force_fixed_corner) {
            // Avoid waking discrete eNPU from L1.2 for small prompts that finish fast on SoC
            use_ext = false;
            ++summary_.local_soc_bypasses;
        } else if (w.phase == exec_phase::PREFILL && w.tokens >= m_.wake_token_thresh) {
            use_ext = true;
        } else if (profile_ == power_profile::PERF) {
            use_ext = true;
        } else if (link_state_ == pcie_aspm_state::L0 && w.phase == exec_phase::DECODE) {
            // Stay on eNPU if already active in L0 during an ongoing decode stream
            use_ext = true;
        }

        d.use_ext_npu   = use_ext;
        d.soc_vmem_safe = use_ext ? true : fits_soc;
        if (!d.soc_vmem_safe) {
            ++summary_.vmem_violations;
        }

        // 3. Pick energy-optimal DCVS corner (with smooth thermal hysteresis)
        dcvs_corner target_c = fixed_corner;
        if (!force_fixed_corner) {
            target_c = choose_corner(w, use_ext);
        }

        // Detect oscillation (A -> B -> A in 3 consecutive active steps)
        if (has_prev2_ && prev2_corner_ == target_c && prev1_corner_ != target_c) {
            ++summary_.corner_oscillations;
        }
        prev2_corner_ = prev1_corner_;
        prev1_corner_ = target_c;
        has_prev2_    = has_prev1_;
        has_prev1_    = true;

        // 4. Compute wake overhead if waking external NPU from low-power ASPM state
        double wake_ms = 0.0;
        double wake_mj = 0.0;
        if (use_ext) {
            if (link_state_ != pcie_aspm_state::L0) {
                wake_ms = aspm_wake_ms(link_state_);
                wake_mj = aspm_wake_energy_mj(link_state_);
                if (link_state_ == pcie_aspm_state::L1_1 || link_state_ == pcie_aspm_state::L1_2) {
                    ++summary_.ext_wake_events;
                }
                link_state_ = pcie_aspm_state::L0;
            }
            d.ext_corner = target_c;
            d.soc_corner = dcvs_corner::LOW_SVS; // SoC acts only as lightweight host coordinator
        } else {
            d.soc_corner = target_c;
            d.ext_corner = dcvs_corner::LOW_SVS;
        }
        d.link_state = link_state_;

        // 5. Compute step latency, power, energy (mJ), and update dual-zone RC thermal state
        const corner_spec cs_soc = get_corner_spec(d.soc_corner);
        const corner_spec cs_ext = get_corner_spec(d.ext_corner);

        double tps = 1.0;
        if (use_ext) {
            const double base_tps = (w.phase == exec_phase::PREFILL)
                ? (m_.ext_prefill_tps_turbo * m_.n_ext_npus)
                : (m_.ext_decode_tps_turbo * m_.n_ext_npus);
            const double scale = (w.phase == exec_phase::PREFILL) ? cs_ext.freq_scale : cs_ext.mem_bw_scale;
            tps = std::max(1.0, base_tps * scale);
        } else {
            const double base_tps = (w.phase == exec_phase::PREFILL)
                ? m_.soc_prefill_tps_turbo
                : m_.soc_decode_tps_turbo;
            const double scale = (w.phase == exec_phase::PREFILL) ? cs_soc.freq_scale : cs_soc.mem_bw_scale;
            tps = std::max(1.0, base_tps * scale);
        }

        const double exec_ms = (static_cast<double>(w.tokens) / tps) * 1000.0;
        d.latency_ms = wake_ms + exec_ms;

        // Dynamic power applies only to the active accelerator; idle side pays static + ASPM link power
        const double soc_w = m_.soc_static_w + (use_ext ? (m_.soc_turbo_dyn_w * 0.08) : (m_.soc_turbo_dyn_w * cs_soc.dyn_power_scale));
        const double link_w = (m_.n_ext_npus > 0) ? aspm_power_watts(link_state_, m_.ext_pcie_link_w) : 0.0;
        const double ext_w = (m_.n_ext_npus > 0)
            ? (m_.n_ext_npus * (m_.ext_static_w * (use_ext ? 1.0 : 0.15) + (use_ext ? (m_.ext_turbo_dyn_w * cs_ext.dyn_power_scale) : 0.0)) + link_w)
            : 0.0;

        d.soc_power_w = soc_w;
        d.ext_power_w = ext_w;
        d.energy_mj   = wake_mj + (soc_w + ext_w) * exec_ms; // W * ms == mJ

        update_thermal_rc(soc_w, ext_w, exec_ms / 1000.0);
        d.soc_temp_c = soc_temp_c_;
        d.ext_temp_c = ext_temp_c_;

        // 6. Update summary metrics
        summary_.total_tokens   += w.tokens;
        summary_.total_time_ms  += d.latency_ms;
        summary_.total_energy_mj += d.energy_mj;
        summary_.max_soc_temp_c  = std::max(summary_.max_soc_temp_c, soc_temp_c_);
        summary_.max_ext_temp_c  = std::max(summary_.max_ext_temp_c, ext_temp_c_);
        return d;
    }

    pareto_summary finalize() const {
        pareto_summary s = summary_;
        if (s.total_tokens > 0) {
            s.mj_per_token = s.total_energy_mj / static_cast<double>(s.total_tokens);
        }
        if (s.total_energy_mj > 0.0) {
            s.tokens_per_joule = static_cast<double>(s.total_tokens) / (s.total_energy_mj / 1000.0);
        }
        if (s.total_time_ms > 0.0) {
            s.avg_tps = static_cast<double>(s.total_tokens) / (s.total_time_ms / 1000.0);
        }
        return s;
    }

private:
    dcvs_corner choose_corner(const workload_step & w, bool use_ext) {
        // Base phase-aware selection
        dcvs_corner base = dcvs_corner::NOM;
        if (profile_ == power_profile::THERMAL_EMERGENCY) {
            base = dcvs_corner::LOW_SVS;
        } else if (profile_ == power_profile::PERF) {
            base = (w.phase == exec_phase::PREFILL) ? dcvs_corner::TURBO : dcvs_corner::NOM;
        } else if (profile_ == power_profile::ECO_MOBILE) {
            base = (w.phase == exec_phase::PREFILL) ? dcvs_corner::NOM : dcvs_corner::SVS_L1;
        } else {
            // BALANCED: Prefill compute-bound -> TURBO; Decode BW-bound -> SVS_L1 (86% BW at 42% dyn power!)
            base = (w.phase == exec_phase::PREFILL) ? dcvs_corner::TURBO : dcvs_corner::SVS_L1;
        }

        // Smooth thermal hysteresis cap on the active thermal zone
        const double active_t = use_ext ? ext_temp_c_ : soc_temp_c_;
        if (active_t >= m_.temp_crit_c) {
            thermal_cap_ = dcvs_corner::LOW_SVS;
            ++summary_.thermal_throttle_cnt;
        } else if (active_t >= m_.temp_target_c) {
            if (static_cast<int>(thermal_cap_) > static_cast<int>(dcvs_corner::SVS_L1)) {
                thermal_cap_ = dcvs_corner::SVS_L1;
            }
            ++summary_.thermal_throttle_cnt;
        } else if (active_t >= m_.temp_warn_c) {
            if (static_cast<int>(thermal_cap_) > static_cast<int>(dcvs_corner::NOM)) {
                thermal_cap_ = dcvs_corner::NOM;
            }
            ++summary_.thermal_throttle_cnt;
        } else if (active_t <= m_.temp_warn_c - m_.temp_hyst_c) {
            // Release cap gradually (one notch per cooled hysteresis check) to avoid oscillation
            if (static_cast<int>(thermal_cap_) < static_cast<int>(dcvs_corner::TURBO)) {
                thermal_cap_ = static_cast<dcvs_corner>(static_cast<int>(thermal_cap_) + 1);
            }
        }

        return (static_cast<int>(base) < static_cast<int>(thermal_cap_)) ? base : thermal_cap_;
    }

    void advance_idle(double idle_ms, step_decision & d) {
        // Step down PCIe ASPM according to idle duration
        if (idle_ms >= 25.0) {
            link_state_ = pcie_aspm_state::L1_2;
        } else if (idle_ms >= 3.0 && static_cast<int>(link_state_) < static_cast<int>(pcie_aspm_state::L1_1)) {
            link_state_ = pcie_aspm_state::L1_1;
        } else if (idle_ms >= 0.25 && static_cast<int>(link_state_) < static_cast<int>(pcie_aspm_state::L0S)) {
            link_state_ = pcie_aspm_state::L0S;
        }
        const double link_w = (m_.n_ext_npus > 0) ? aspm_power_watts(link_state_, m_.ext_pcie_link_w) : 0.0;
        const double soc_w  = m_.soc_static_w;
        const double ext_w  = (m_.n_ext_npus > 0) ? (m_.n_ext_npus * m_.ext_static_w * 0.15 + link_w) : 0.0;
        update_thermal_rc(soc_w, ext_w, idle_ms / 1000.0);
        summary_.total_energy_mj += (soc_w + ext_w) * idle_ms;
        d.link_state = link_state_;
    }

    void update_thermal_rc(double soc_w, double ext_w, double dt_s) {
        // Exact exponential RC step (unconditionally stable for any dt_s)
        const double tau_soc = m_.soc_thermal_cap_j_c * m_.soc_thermal_res_c_w;
        const double eq_soc  = m_.ambient_c + soc_w * m_.soc_thermal_res_c_w;
        soc_temp_c_ = eq_soc + (soc_temp_c_ - eq_soc) * std::exp(-dt_s / tau_soc);

        if (m_.n_ext_npus > 0) {
            const double tau_ext = m_.ext_thermal_cap_j_c * m_.ext_thermal_res_c_w;
            const double eq_ext  = m_.ambient_c + (ext_w / m_.n_ext_npus) * m_.ext_thermal_res_c_w;
            ext_temp_c_ = eq_ext + (ext_temp_c_ - eq_ext) * std::exp(-dt_s / tau_ext);
        }
    }

    platform_power_model m_;
    power_profile        profile_;
    double               soc_temp_c_;
    double               ext_temp_c_;
    pcie_aspm_state      link_state_   = pcie_aspm_state::L1_2;
    dcvs_corner          thermal_cap_  = dcvs_corner::TURBO;
    dcvs_corner          prev1_corner_ = dcvs_corner::NOM;
    dcvs_corner          prev2_corner_ = dcvs_corner::NOM;
    bool                 has_prev1_    = false;
    bool                 has_prev2_    = false;
    pareto_summary       summary_;
};

} // namespace htp_ext_power
