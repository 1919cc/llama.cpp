#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

#include "htp-ext-power-pareto.h"

using namespace htp_ext_power;

static int suite1_phase_aware_dcvs_energy_pareto() {
    platform_power_model model;
    model.n_ext_npus = 1;

    // 1024-tok prefill followed by 128 decode tokens (6 GB model on discrete eNPU)
    auto run = [&](bool fixed, dcvs_corner fc) {
        power_pareto_governor gov(model, power_profile::BALANCED);
        gov.set_aspm_state(pcie_aspm_state::L0);
        workload_step pf;
        pf.phase             = exec_phase::PREFILL;
        pf.tokens            = 1024;
        pf.working_set_bytes = 6000000000ull; // > 3.60 GiB -> eNPU
        gov.run_step(pf, fixed, fc);

        workload_step dc;
        dc.phase             = exec_phase::DECODE;
        dc.tokens            = 1;
        dc.working_set_bytes = 6000000000ull;
        double dec_mj = 0.0, dec_ms = 0.0;
        for (int t = 0; t < 128; ++t) {
            const step_decision d = gov.run_step(dc, fixed, fc);
            dec_mj += d.energy_mj;
            dec_ms += d.latency_ms;
        }
        return std::pair<pareto_summary, std::pair<double, double>>(gov.finalize(), { dec_mj / 128.0, dec_ms / 128.0 });
    };

    const auto turbo = run(true, dcvs_corner::TURBO);
    const auto svs   = run(true, dcvs_corner::LOW_SVS);
    const auto adapt = run(false, dcvs_corner::TURBO);

    const double dec_e_cut  = (1.0 - adapt.second.first / turbo.second.first) * 100.0;
    const double tpot_delta = (adapt.second.second / turbo.second.second - 1.0) * 100.0;
    const double pf_speedup = svs.first.total_time_ms / adapt.first.total_time_ms;

    std::printf("[Suite 1] Phase-Aware DCVS: turbo_dec=%.2fmJ/tok -> adapt=%.2fmJ/tok (-%.1f%% energy, TPOT %+.1f%%) vs LOW_SVS %.2fx faster\n",
        turbo.second.first, adapt.second.first, dec_e_cut, tpot_delta, pf_speedup);

    if (dec_e_cut < 30.0) return 1;
    if (tpot_delta > 20.0) return 1;
    if (adapt.first.tokens_per_joule <= turbo.first.tokens_per_joule * 1.25) return 1;
    if (adapt.first.vmem_violations != 0) return 1;
    return 0;
}

static int suite2_aspm_wake_avoidance_for_short_prompts() {
    platform_power_model model;
    model.n_ext_npus        = 1;
    model.wake_token_thresh = 256;

    // 20 intermittent short interactive queries (64 prompt + 16 decode, 2.0 GiB fits SoC HTP0) with 50 ms idle gaps
    auto run_burst = [&](power_profile prof) {
        power_pareto_governor gov(model, prof);
        for (int q = 0; q < 20; ++q) {
            workload_step pf;
            pf.phase             = exec_phase::PREFILL;
            pf.tokens            = 64;
            pf.working_set_bytes = 2000000000ull; // Fits <= 3.60 GiB SoC
            pf.idle_gap_ms       = 50.0;          // Link drops to L1.2
            gov.run_step(pf);

            workload_step dc;
            dc.phase             = exec_phase::DECODE;
            dc.tokens            = 16;
            dc.working_set_bytes = 2000000000ull;
            gov.run_step(dc);
        }
        return gov.finalize();
    };

    const pareto_summary always_ext = run_burst(power_profile::PERF);
    const pareto_summary local_opt  = run_burst(power_profile::BALANCED);
    const double energy_cut = (1.0 - local_opt.total_energy_mj / always_ext.total_energy_mj) * 100.0;

    std::printf("[Suite 2] ASPM L1.2 Wake Avoidance: perf_wakes=%u (%.1fmJ) -> balanced_wakes=%u bypasses=%u (%.1fmJ, -%.1f%% energy)\n",
        always_ext.ext_wake_events, always_ext.total_energy_mj,
        local_opt.ext_wake_events, local_opt.local_soc_bypasses, local_opt.total_energy_mj, energy_cut);

    if (always_ext.ext_wake_events != 20) return 1;
    if (local_opt.ext_wake_events != 0 || local_opt.local_soc_bypasses < 20) return 1;
    if (energy_cut < 35.0) return 1;
    return 0;
}

static int suite3_dual_zone_rc_thermal_stability() {
    platform_power_model model;
    model.n_ext_npus      = 2;
    model.ext_turbo_dyn_w = 19.5; // High sustained power to stress thermal ceiling
    model.temp_warn_c     = 76.0;
    model.temp_target_c   = 81.0;
    model.temp_crit_c     = 85.0;

    power_pareto_governor gov(model, power_profile::BALANCED);
    gov.set_temperatures(68.0, 74.0);
    gov.set_aspm_state(pcie_aspm_state::L0);

    // 600 sustained prefill bursts on 2 eNPUs
    for (int s = 0; s < 600; ++s) {
        workload_step w;
        w.phase             = exec_phase::PREFILL;
        w.tokens            = 2048;
        w.working_set_bytes = 12000000000ull; // 12 GB -> eNPUs
        gov.run_step(w);
    }

    const pareto_summary m = gov.finalize();
    std::printf("[Suite 3] Dual-Zone Thermal RC (600 steps): max_soc=%.1fC max_ext=%.1fC throttles=%u oscillations=%u avg_tps=%.0f\n",
        m.max_soc_temp_c, m.max_ext_temp_c, m.thermal_throttle_cnt, m.corner_oscillations, m.avg_tps);

    if (m.max_ext_temp_c > 86.5) return 1; // Bounded near 85 C without runaway
    if (m.thermal_throttle_cnt == 0) return 1;
    if (m.corner_oscillations > 2) return 1; // Hysteresis prevents thrashing
    return 0;
}

static int suite4_profile_pareto_and_3p6gib_guard() {
    platform_power_model model;
    model.n_ext_npus = 1;

    // Verify 4.2 GiB model is ALWAYS routed off SoC even under ECO_MOBILE and asleep link
    power_pareto_governor guard_gov(model, power_profile::ECO_MOBILE);
    workload_step big_w;
    big_w.phase             = exec_phase::PREFILL;
    big_w.tokens            = 64; // Short prompt, but > 3.60 GiB working set!
    big_w.working_set_bytes = 4500000000ull;
    const step_decision big_d = guard_gov.run_step(big_w);

    // Compare PERF vs BALANCED vs ECO_MOBILE monotonic tokens/Joule
    auto eval_prof = [&](power_profile p) {
        power_pareto_governor g(model, p);
        workload_step pf = { exec_phase::PREFILL, 1024, 6000000000ull, 0.0, 200.0 };
        workload_step dc = { exec_phase::DECODE,   128, 6000000000ull, 0.0, 200.0 };
        g.run_step(pf);
        g.run_step(dc);
        return g.finalize();
    };
    const pareto_summary p_perf = eval_prof(power_profile::PERF);
    const pareto_summary p_bal  = eval_prof(power_profile::BALANCED);
    const pareto_summary p_eco  = eval_prof(power_profile::ECO_MOBILE);

    std::printf("[Suite 4] Pareto & 3.6GiB Guard: big_offload=%d vmem_safe=%d | tok/J: PERF=%.1f < BAL=%.1f <= ECO=%.1f\n",
        big_d.use_ext_npu ? 1 : 0, big_d.soc_vmem_safe ? 1 : 0,
        p_perf.tokens_per_joule, p_bal.tokens_per_joule, p_eco.tokens_per_joule);

    if (!big_d.use_ext_npu || !big_d.soc_vmem_safe) return 1;
    if (!(p_perf.tokens_per_joule < p_bal.tokens_per_joule && p_bal.tokens_per_joule <= p_eco.tokens_per_joule)) return 1;
    return 0;
}

int main() {
    int fails = 0;
    fails += suite1_phase_aware_dcvs_energy_pareto();
    fails += suite2_aspm_wake_avoidance_for_short_prompts();
    fails += suite3_dual_zone_rc_thermal_stability();
    fails += suite4_profile_pareto_and_3p6gib_guard();
    std::printf("EXT_NPU_POWER_PARETO_SUITES_PASSED=%d/4 FAILS=%d\n", 4 - fails, fails);
    return fails ? 1 : 0;
}
