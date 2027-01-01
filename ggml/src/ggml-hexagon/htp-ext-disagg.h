#pragma once

#include "htp-ext-npu.h"

#include <cstddef>
#include <cstdint>
#include <vector>

struct htp_ext_depth_pivot_model {
    uint32_t n_layers                   = 32;
    uint32_t hidden_dim                 = 4096;
    uint64_t layer_weight_bytes         = 128ULL * 1024 * 1024;
    uint64_t kv_bytes_per_layer_per_tok = 32ULL * 1024;
    double   layer_prefill_flops        = 3.0e8;
    uint64_t layer_decode_bytes         = 128ULL * 1024 * 1024;
    double   local_tflops               = 18.0;
    double   ext_tflops                 = 90.0;
};

struct htp_ext_depth_pivot_load {
    uint32_t n_prompt_tokens     = 512;
    uint32_t n_gen_tokens        = 64;
    uint32_t kv_seq_len          = 512;
    uint32_t prefill_queue_depth = 1;
    uint32_t decode_queue_depth  = 1;
    double   local_congestion    = 1.0;
    double   ext_congestion      = 1.0;
    double   comp_wire_ratio     = 3.76;
    double   ttft_weight         = 0.5;
};

struct htp_ext_depth_pivot_plan {
    uint32_t pivot_layer           = 0; // layers [0, pivot_layer) on local SoC; [pivot_layer, n_layers) on external NPU
    bool     migrated              = false;
    double   est_ttft_ms           = 0.0;
    double   est_tpot_ms           = 0.0;
    double   est_boundary_xfer_us  = 0.0;
    double   est_kv_handoff_us     = 0.0;
    uint64_t local_resident_bytes  = 0;
    uint64_t ext_resident_bytes    = 0;
    double   cost_improvement_pct  = 0.0;
};

// Dynamic intermediate-layer PD disaggregation planner (DepthPivot) for SoC + external NPU
class htp_ext_depth_pivot_planner {
public:
    htp_ext_depth_pivot_planner(const htp_ext_npu_caps &          local_caps,
                                const htp_ext_npu_caps &          ext_caps,
                                const htp_ext_depth_pivot_model & model,
                                double                            hysteresis_pct = 2.0);

    htp_ext_depth_pivot_plan plan(const htp_ext_depth_pivot_load & load);

    double estimate_boundary_xfer_us(uint32_t pivot_layer, const htp_ext_depth_pivot_load & load) const;

    uint32_t current_pivot() const { return current_pivot_; }
    uint64_t plan_count() const { return n_plans_; }
    uint64_t migration_count() const { return n_migrations_; }

private:
    struct eval_result {
        bool     feasible             = false;
        double   ttft_ms              = 0.0;
        double   tpot_ms              = 0.0;
        double   boundary_xfer_us     = 0.0;
        double   kv_handoff_us        = 0.0;
        double   objective            = 0.0;
        uint64_t local_resident_bytes = 0;
        uint64_t ext_resident_bytes   = 0;
    };

    eval_result evaluate(uint32_t pivot_layer, const htp_ext_depth_pivot_load & load) const;

    htp_ext_npu_caps          local_;
    htp_ext_npu_caps          ext_;
    htp_ext_depth_pivot_model model_;
    double                    hysteresis_pct_ = 2.0;
    bool                      has_pivot_      = false;
    uint32_t                  current_pivot_  = 0;
    uint64_t                  n_plans_        = 0;
    uint64_t                  n_migrations_   = 0;
};

enum htp_ext_rac_mode {
    HTP_EXT_RAC_Q8_RESIDUAL = 0, // grouped-affine (alpha, beta) + INT8 residual (38 B / 32 elems)
    HTP_EXT_RAC_Q4_RESIDUAL = 1, // grouped-affine (alpha, beta) + INT4 residual (22 B / 32 elems)
    HTP_EXT_RAC_AUTO        = 2, // adaptive per-group Q4/Q8/direct-Q8 fallback based on residual energy ratio
};

struct htp_ext_rac_result {
    bool   ok                = false;
    size_t raw_bytes         = 0;
    size_t wire_bytes        = 0;
    double wire_ratio        = 1.0;
    size_t n_groups_q4       = 0;
    size_t n_groups_q8       = 0;
    size_t n_groups_fallback = 0;
};

struct htp_ext_rac_stats {
    uint64_t total_raw_bytes  = 0;
    uint64_t total_wire_bytes = 0;
    uint64_t total_groups_q4  = 0;
    uint64_t total_groups_q8  = 0;
    uint64_t total_groups_fb  = 0;

    double wire_ratio() const {
        return total_wire_bytes > 0 ? (double) total_raw_bytes / (double) total_wire_bytes : 1.0;
    }
};

// Reference-Aware grouped-affine residual activation codec (RAC) for PCIe/MHI boundary tensors
class htp_ext_rac_codec {
public:
    static constexpr size_t GROUP_SIZE = 32;

    explicit htp_ext_rac_codec(double q4_energy_thresh = 0.20, double q8_energy_thresh = 0.85);

    htp_ext_rac_result encode(const float *          src,
                              const float *          ref,
                              size_t                 n_elems,
                              htp_ext_rac_mode       mode,
                              std::vector<uint8_t> & out_wire);

    bool decode(const std::vector<uint8_t> & wire,
                const float *                ref,
                size_t                       n_elems,
                float *                      dst) const;

    static double cosine_similarity(const float * a, const float * b, size_t n_elems);

    const htp_ext_rac_stats & stats() const { return stats_; }
    void reset_stats() { stats_ = {}; }

private:
    double            q4_energy_thresh_ = 0.20;
    double            q8_energy_thresh_ = 0.85;
    htp_ext_rac_stats stats_;
};

// Unified closed-loop Orion SoC+eNPU runtime controller coordinating DepthPivot layer split,
// RAC boundary compression, PDScope <= 3.60 GiB unified KV/MoE pool, EnerInfer thermal/mJ
// DVFS governor, and FastRPC/MHI/NaN/OOM fault circuit breaker.
struct htp_ext_orion_step_req {
    htp_ext_enerinfer_phase  phase                 = HTP_EXT_ENERINFER_DECODE;
    htp_ext_depth_pivot_load load                  = {};
    htp_ext_rac_mode         rac_mode              = HTP_EXT_RAC_AUTO;
    double                   slo_ms                = 50.0;
    double                   chip_budget_w         = 2.2;
    double                   skin_temp_c           = 34.0;
    uint64_t                 demand_kv_bytes       = 512ULL * 1024 * 1024;
    uint64_t                 demand_moe_bytes      = 2048ULL * 1024 * 1024;
    uint64_t                 decode_miss_bytes     = 0;
    uint64_t                 prefill_xfer_bytes    = 0;
    uint64_t                 predicted_prefetch    = 0;
    htp_ext_fault_kind       injected_link_fault   = HTP_EXT_FAULT_NONE;
};

struct htp_ext_orion_step_out {
    bool                        used_enpu          = false;
    bool                        soc_fallback       = false;
    bool                        vmem_cap_respected = true;
    uint32_t                    pivot_layer        = 0;
    uint64_t                    nan_quarantined    = 0;
    size_t                      rac_wire_bytes     = 0;
    double                      rac_wire_ratio     = 1.0;
    double                      rac_cosine         = 1.0;
    htp_ext_enerinfer_decision  dvfs               = {};
    htp_ext_pdscope_step_result pool               = {};
    htp_ext_breaker_state       breaker_state      = HTP_EXT_BREAKER_CLOSED;
};

struct htp_ext_orion_stats {
    uint64_t n_steps              = 0;
    uint64_t n_enpu_steps         = 0;
    uint64_t n_soc_fallback_steps = 0;
    uint64_t n_rac_transfers      = 0;
    uint64_t total_nan_scrubbed   = 0;
    uint64_t peak_soc_bytes       = 0;
    double   total_energy_mj      = 0.0;
    double   baseline_energy_mj   = 0.0;
};

class htp_ext_orion_controller {
public:
    htp_ext_orion_controller(
        const htp_ext_npu_caps &          local_caps,
        const htp_ext_npu_caps &          ext_caps,
        const htp_ext_depth_pivot_model & model,
        const htp_ext_pdscope_config &    pd_cfg    = htp_ext_pdscope_config{},
        const htp_ext_enerinfer_config &  ei_cfg    = htp_ext_enerinfer_config{},
        const htp_ext_breaker_config &    brk_cfg   = htp_ext_breaker_config{});

    htp_ext_orion_step_out step(
        const htp_ext_orion_step_req & req,
        float *                        boundary_act,
        const float *                  boundary_ref,
        size_t                         n_act);

    const htp_ext_orion_stats &   stats()   const { return stats_; }
    const htp_ext_fault_breaker & breaker() const { return breaker_; }
    void reset();

private:
    htp_ext_depth_pivot_model   model_;
    htp_ext_depth_pivot_planner pivot_;
    htp_ext_rac_codec           rac_;
    htp_ext_pdscope_arbiter     pdscope_;
    htp_ext_enerinfer_governor  enerinfer_;
    htp_ext_fault_breaker       breaker_;
    htp_ext_orion_stats         stats_;
    std::vector<uint8_t>        wire_scratch_;
    std::vector<float>          decode_scratch_;
};

// Heterogeneous SoC (<= 3.60 GiB hard cap) + K discrete eNPU thermal/fault-aware layer balancer
struct htp_ext_enpu_card_state {
    uint32_t card_id         = 0;
    uint64_t vram_bytes      = 8ULL * 1024 * 1024 * 1024;
    double   bw_gbps         = 128.0;
    double   temp_c          = 45.0;
    double   throttle_temp_c = 75.0;
    double   power_w         = 8.0;
    bool     healthy         = true;
};

struct htp_ext_multi_enpu_plan {
    bool                  ok                 = false;
    bool                  vmem_cap_respected = true;
    uint32_t              soc_layers         = 0;
    uint64_t              soc_total_bytes    = 0;
    std::vector<uint32_t> card_layers;
    std::vector<uint64_t> card_bytes;
    uint32_t              healthy_cards      = 0;
    uint32_t              throttled_cards    = 0;
    double                est_tok_s          = 0.0;
    double                est_mj_per_tok     = 0.0;
};

struct htp_ext_multi_enpu_stats {
    uint64_t n_rebalances       = 0;
    uint64_t n_thermal_sheds    = 0;
    uint64_t n_fault_exclusions = 0;
    uint64_t n_infeasible       = 0;
    uint64_t peak_soc_bytes     = 0;
};

class htp_ext_multi_enpu_balancer {
public:
    static constexpr uint64_t SOC_VMEM_HARD_CAP_BYTES = 3865470566ULL; // 3.60 GiB CDSP hard limit

    explicit htp_ext_multi_enpu_balancer(
        uint64_t soc_vmem_budget_bytes = SOC_VMEM_HARD_CAP_BYTES,
        double   soc_bw_gbps           = 68.0,
        double   soc_power_w           = 2.2);

    htp_ext_multi_enpu_plan rebalance(
        uint32_t                                     n_layers,
        uint64_t                                     layer_bytes,
        uint64_t                                     kv_bytes_soc,
        const std::vector<htp_ext_enpu_card_state> & cards);

    const htp_ext_multi_enpu_stats & stats() const { return stats_; }
    uint64_t effective_soc_budget() const { return soc_budget_; }
    void reset() { stats_ = {}; }

private:
    uint64_t                 soc_budget_  = SOC_VMEM_HARD_CAP_BYTES;
    double                   soc_bw_gbps_ = 68.0;
    double                   soc_power_w_ = 2.2;
    htp_ext_multi_enpu_stats stats_;
};

// 2-node RC die+skin thermal trajectory simulator for Orion (3.3 W sustained / 2.2 W quiet / 0.8 W busy)
enum htp_ext_orion_use_case {
    HTP_EXT_ORION_SCREEN_OFF   = 0, // ~0.0 W rest-of-device -> 3.3 W compute headroom
    HTP_EXT_ORION_QUIET_SCREEN = 1, // ~1.1 W rest-of-device -> 2.2 W compute headroom
    HTP_EXT_ORION_BUSY_DEVICE  = 2, // ~2.5 W rest-of-device -> 0.8 W compute headroom
};

enum htp_ext_thermal_rc_policy {
    HTP_EXT_THERMAL_RC_UNTHROTTLED_BURST   = 0, // full burst until hard thermal clamp
    HTP_EXT_THERMAL_RC_FAST_STEPDOWN_PACED = 1, // efficient fast-start -> step-down -> ASPM L1.2 paced
};

struct htp_ext_thermal_rc_params {
    double ambient_c        = 25.0;
    double skin_limit_c     = 42.0;
    double die_limit_c      = 95.0;
    double stepdown_temp_c  = 39.0; // transition fast-start -> sustained clock
    double pace_temp_c      = 41.2; // begin ASPM L1.2 duty-cycle pacing below skin_limit_c
    double r_die_skin_c_w   = 6.5;  // die-to-skin thermal resistance (C/W)
    double r_die_amb_c_w    = 120.0;// die-to-ambient bypass resistance (C/W)
    double r_skin_amb_c_w   = 5.15; // skin-to-ambient resistance (3.3 W * 5.15 = +17.0 C -> 42 C)
    double c_die_j_c        = 4.5;  // die thermal capacitance (J/C)
    double c_skin_j_c       = 75.0; // compact Orion chassis capacitance (J/C, tau ~ 386 s = 6.4 min)
};

struct htp_ext_thermal_workload_profile {
    double burst_power_w     = 3.93; // full burst clock (+51% power for +4% speed)
    double burst_tok_s       = 15.1;
    double fast_power_w      = 2.60; // efficient capped fast-start operating point
    double fast_tok_s        = 14.5;
    double sustained_power_w = 1.65; // low-voltage step-down operating point
    double sustained_tok_s   = 10.8;
    double aspm_idle_power_w = 0.12; // SoC+eNPU ASPM L1.2 deep idle power
    double unpaced_idle_w    = 0.85; // active-L0 idle baseline without ASPM gating
    double rest_of_device_w  = 1.10; // display + audio + PMIC non-compute load
};

struct htp_ext_thermal_sim_result {
    bool     ok                    = false;
    uint32_t skin_limit_violations = 0;
    uint32_t die_limit_violations  = 0;
    double   time_to_stepdown_s    = 0.0;
    double   time_to_skin_limit_s  = 0.0;
    double   peak_skin_c           = 0.0;
    double   peak_die_c            = 0.0;
    double   end_soak_skin_c       = 0.0;
    double   end_cooldown_skin_c   = 0.0;
    double   cooling_tau_s         = 0.0;
    double   total_tokens          = 0.0;
    double   sustained_tok_s       = 0.0;
    double   total_chip_energy_mj  = 0.0;
    double   avg_mj_per_tok        = 0.0;
    double   aspm_idle_s           = 0.0;
    double   aspm_energy_saved_mj  = 0.0;
};

class htp_ext_thermal_rc_simulator {
public:
    explicit htp_ext_thermal_rc_simulator(const htp_ext_thermal_rc_params & params = htp_ext_thermal_rc_params{});

    static double rest_of_device_power_w(htp_ext_orion_use_case use_case);

    htp_ext_thermal_sim_result simulate(
        const htp_ext_thermal_workload_profile & workload,
        htp_ext_thermal_rc_policy                policy,
        double                                   soak_duration_s     = 1500.0,
        double                                   cooldown_duration_s = 1200.0,
        double                                   dt_s                = 1.0) const;

    const htp_ext_thermal_rc_params & params() const { return params_; }

private:
    htp_ext_thermal_rc_params params_;
};

// Concurrent multi-model (Voice ASR/TTS/VAD + Router + LLM) resident pool & fast context-switch manager
enum htp_ext_model_priority {
    HTP_EXT_MODEL_PINNED_REALTIME  = 0, // always resident on SoC HTP0, never evicted by LLM bursts
    HTP_EXT_MODEL_INTERACTIVE_LLM  = 1, // turn-taking LLM (SoC if headroom permits, else discrete eNPU)
    HTP_EXT_MODEL_BACKGROUND_ASYNC = 2, // evicted first under VRAM pressure
};

enum htp_ext_model_tier {
    HTP_EXT_TIER_UNLOADED = 0,
    HTP_EXT_TIER_SOC_HTP0 = 1,
    HTP_EXT_TIER_EXT_NPU  = 2,
};

struct htp_ext_model_spec {
    uint32_t               model_id         = 0;
    htp_ext_model_priority priority         = HTP_EXT_MODEL_INTERACTIVE_LLM;
    uint64_t               weight_bytes     = 0;
    uint64_t               kv_reserve_bytes = 0;
    double                 pcie_dma_gbps    = 24.0;
    double                 ddr_load_gbps    = 48.0;
    double                 load_power_w     = 3.5;
};

struct htp_ext_model_activate_res {
    bool               ok                 = false;
    htp_ext_model_tier tier               = HTP_EXT_TIER_UNLOADED;
    bool               was_hit            = false;
    uint32_t           evicted_count      = 0;
    double             switch_latency_ms  = 0.0;
    double             switch_energy_mj   = 0.0;
    uint64_t           soc_used_bytes     = 0;
    uint64_t           enpu_used_bytes    = 0;
    bool               vmem_cap_respected = true;
};

struct htp_ext_multimodel_stats {
    uint64_t n_activations         = 0;
    uint64_t n_hits                = 0;
    uint64_t n_cold_loads          = 0;
    uint64_t n_evictions           = 0;
    uint64_t n_oom_rejects         = 0;
    uint64_t n_pinned_protections  = 0;
    uint64_t peak_soc_bytes        = 0;
    uint64_t peak_enpu_bytes       = 0;
    double   total_switch_lat_ms   = 0.0;
    double   total_switch_energy_mj = 0.0;
};

class htp_ext_multimodel_resident_mgr {
public:
    static constexpr uint64_t SOC_VMEM_HARD_CAP_BYTES = 3865470566ULL; // 3.60 GiB CDSP hard limit

    explicit htp_ext_multimodel_resident_mgr(
        uint64_t soc_vmem_budget_bytes = SOC_VMEM_HARD_CAP_BYTES,
        uint64_t enpu_vram_bytes       = 12ULL * 1024 * 1024 * 1024);

    bool register_model(const htp_ext_model_spec & spec);
    void set_enpu_online(bool online);
    htp_ext_model_activate_res activate(uint32_t model_id);
    htp_ext_model_tier model_tier(uint32_t model_id) const;

    uint64_t soc_used_bytes()  const { return soc_used_; }
    uint64_t enpu_used_bytes() const { return enpu_used_; }
    bool     enpu_online()     const { return enpu_online_; }
    const htp_ext_multimodel_stats & stats() const { return stats_; }
    void reset();

private:
    struct entry {
        htp_ext_model_spec spec;
        uint64_t           footprint = 0;
        htp_ext_model_tier tier      = HTP_EXT_TIER_UNLOADED;
        uint64_t           last_used = 0;
    };

    bool evict_one_from_tier(htp_ext_model_tier tier, uint32_t exclude_id);
    entry * find_entry(uint32_t model_id);
    const entry * find_entry(uint32_t model_id) const;

    uint64_t                 soc_budget_  = SOC_VMEM_HARD_CAP_BYTES;
    uint64_t                 enpu_budget_ = 12ULL * 1024 * 1024 * 1024;
    uint64_t                 soc_used_    = 0;
    uint64_t                 enpu_used_   = 0;
    bool                     enpu_online_ = true;
    uint64_t                 clock_tick_  = 0;
    std::vector<entry>       models_;
    htp_ext_multimodel_stats stats_;
};

// Pipelined heterogeneous speculative decoding controller:
// 2-bit/ternary draft model on SoC HTP0 (<= 3.60 GiB hard cap alongside pinned voice) +
// target verifier on discrete PCIe eNPU with mJ/token-optimal adaptive draft depth gamma*,
// exact KV prefix rollback, NaN/Inf logit quarantine, and PCIe AER standalone SoC failover.
struct htp_ext_spec_disagg_config {
    uint32_t max_gamma               = 6;
    double   alpha_ema_beta          = 0.25;
    double   initial_alpha           = 0.70;
    double   soc_draft_tok_ms        = 5.0;
    double   soc_draft_power_w       = 1.8;
    double   pcie_handoff_base_ms    = 0.45;
    double   pcie_handoff_per_tok_ms = 0.08;
    double   pcie_power_w            = 0.6;
    double   enpu_verify_base_ms     = 24.0;
    double   enpu_verify_per_tok_ms  = 1.6;
    double   enpu_verify_power_w     = 6.5;
    double   soc_idle_aspm_w         = 0.12;
    double   soc_standalone_tok_ms   = 42.0;
    double   soc_standalone_power_w  = 2.2;
    uint64_t soc_vmem_budget_bytes   = 3865470566ULL; // 3.60 GiB CDSP hard cap
    uint64_t soc_pinned_voice_bytes  = 1430ULL * 1024 * 1024;
    uint64_t soc_draft_model_bytes   = 1100ULL * 1024 * 1024;
    double   tpot_slo_ms             = 55.0;
    double   soc_power_budget_w      = 2.2;
};

struct htp_ext_spec_disagg_plan {
    bool     ok                    = false;
    bool     soc_standalone        = false;
    bool     vmem_cap_respected    = true;
    uint32_t gamma                 = 0;
    double   expected_accepted     = 1.0;
    double   est_tpot_ms           = 0.0;
    double   est_total_mj_per_tok  = 0.0;
    double   est_soc_avg_power_w   = 0.0;
    double   baseline_mj_per_tok   = 0.0;
};

struct htp_ext_spec_disagg_step_res {
    bool     ok                 = false;
    bool     soc_standalone     = false;
    bool     nan_aborted        = false;
    uint32_t drafted            = 0;
    uint32_t matched_draft      = 0;
    uint32_t accepted_tokens    = 0;
    uint32_t kv_rollback_tokens = 0;
    uint64_t soc_kv_pos         = 0;
    uint64_t enpu_kv_pos        = 0;
    double   observed_alpha     = 0.0;
    double   step_latency_ms    = 0.0;
    double   step_energy_mj     = 0.0;
    double   step_mj_per_tok    = 0.0;
};

struct htp_ext_spec_disagg_stats {
    uint64_t n_rounds            = 0;
    uint64_t n_spec_rounds       = 0;
    uint64_t n_standalone_rounds = 0;
    uint64_t n_nan_aborts        = 0;
    uint64_t total_drafted       = 0;
    uint64_t total_accepted      = 0;
    uint64_t total_rollbacks     = 0;
    double   total_latency_ms    = 0.0;
    double   total_energy_mj     = 0.0;
    double   baseline_energy_mj  = 0.0;
};

class htp_ext_spec_disagg_controller {
public:
    static constexpr uint64_t SOC_VMEM_HARD_CAP_BYTES = 3865470566ULL; // 3.60 GiB CDSP hard limit

    explicit htp_ext_spec_disagg_controller(const htp_ext_spec_disagg_config & cfg = htp_ext_spec_disagg_config{});

    void set_enpu_online(bool online);
    void set_soc_power_budget_w(double budget_w);

    htp_ext_spec_disagg_plan select_gamma() const;

    htp_ext_spec_disagg_step_res execute_round(
        const std::vector<int32_t> & draft_tokens,
        const std::vector<float> &   draft_logits,
        const std::vector<int32_t> & target_tokens,
        const std::vector<float> &   target_logits);

    double   alpha_ema()   const { return alpha_ema_; }
    uint64_t soc_kv_pos()  const { return soc_kv_pos_; }
    uint64_t enpu_kv_pos() const { return enpu_kv_pos_; }
    bool     enpu_online() const { return enpu_online_; }
    const htp_ext_spec_disagg_stats & stats() const { return stats_; }
    void reset();

private:
    static double expected_tokens_for(double alpha, uint32_t gamma);
    void eval_candidate(uint32_t gamma, double alpha,
                        double & round_ms, double & round_mj,
                        double & soc_avg_w, double & tpot_ms,
                        double & mj_per_tok, double & exp_acc) const;

    htp_ext_spec_disagg_config cfg_;
    double                     alpha_ema_   = 0.70;
    bool                       enpu_online_ = true;
    uint64_t                   soc_kv_pos_  = 0;
    uint64_t                   enpu_kv_pos_ = 0;
    htp_ext_spec_disagg_stats  stats_;
};

// Dynamic PCIe link speed/width & ASPM L1.2 mJ/token governor for discrete external Hexagon NPU:
// scales link operating point per inference phase (prefill burst vs low-BW decode vs voice idle)
// with dwell-time retrain hysteresis, Orion skin/rail power ceiling enforcement, NaN/Inf fail-closed
// telemetry checks, and progressive PCIe AER lane-degrade -> standalone SoC failover.
enum htp_ext_pcie_link_mode {
    HTP_EXT_PCIE_GEN5_X4     = 0, // ~26.0 GB/s eff, ~2.10 W active PHY+RC
    HTP_EXT_PCIE_GEN4_X4     = 1, // ~13.5 GB/s eff, ~1.35 W
    HTP_EXT_PCIE_GEN4_X2     = 2, // ~6.8  GB/s eff, ~0.82 W
    HTP_EXT_PCIE_GEN3_X1     = 3, // ~1.7  GB/s eff, ~0.34 W
    HTP_EXT_PCIE_ASPM_L1_2   = 4, // wake-on-demand, ~0.05 W L1.2 substate
    HTP_EXT_PCIE_OFFLINE_SOC = 5, // AER fatal failover: link down, SoC HTP0 standalone
};

enum htp_ext_pcie_phase {
    HTP_EXT_PHASE_PREFILL_BURST    = 0,
    HTP_EXT_PHASE_DECODE_LOW_BW    = 1,
    HTP_EXT_PHASE_SPEC_HANDOFF     = 2,
    HTP_EXT_PHASE_VOICE_ONLY_IDLE  = 3,
    HTP_EXT_PHASE_THERMAL_THROTTLE = 4,
};

struct htp_ext_pcie_link_config {
    double   bw_gbps[5]              = { 26.0, 13.5, 6.8, 1.7, 0.0 };
    double   phy_power_w[5]          = { 2.10, 1.35, 0.82, 0.34, 0.05 };
    double   retrain_latency_ms      = 0.85;
    double   retrain_energy_mj       = 1.40;
    double   min_dwell_ms            = 40.0;
    double   max_transfer_frac       = 0.15; // keep PCIe transfer <= 15% of step duration
    double   skin_soft_limit_c       = 39.5;
    double   skin_hard_limit_c       = 42.0; // Orion skin ceiling
    uint32_t aer_corr_degrade_thresh = 3;
    uint32_t aer_fatal_offline_thresh = 1;
};

struct htp_ext_pcie_link_step_req {
    htp_ext_pcie_phase phase                 = HTP_EXT_PHASE_DECODE_LOW_BW;
    uint64_t           payload_bytes         = 0;
    double             step_duration_ms      = 25.0;
    uint32_t           tokens_produced       = 1;
    double             skin_temp_c           = 34.0;
    double             soc_power_budget_w    = 2.2;
    uint32_t           aer_correctable_delta = 0;
    uint32_t           aer_fatal_delta       = 0;
};

struct htp_ext_pcie_link_step_res {
    bool                    ok                     = false;
    bool                    invalid_telemetry      = false;
    bool                    retrained              = false;
    bool                    degraded_by_aer        = false;
    bool                    soc_standalone         = false;
    htp_ext_pcie_link_mode  state                  = HTP_EXT_PCIE_GEN5_X4;
    double                  eff_bw_gbps            = 0.0;
    double                  transfer_ms            = 0.0;
    double                  retrain_ms             = 0.0;
    double                  link_power_w           = 0.0;
    double                  link_energy_mj         = 0.0;
    double                  baseline_link_energy_mj = 0.0;
    double                  link_mj_per_tok        = 0.0;
    double                  baseline_link_mj_per_tok = 0.0;
    double                  energy_saved_pct       = 0.0;
};

struct htp_ext_pcie_link_stats {
    uint64_t n_steps                = 0;
    uint64_t n_retrains             = 0;
    uint64_t n_hysteresis_holds     = 0;
    uint64_t n_aer_degrades         = 0;
    uint64_t n_soc_failovers        = 0;
    uint64_t n_invalid_rejects      = 0;
    uint64_t total_tokens           = 0;
    double   total_link_energy_mj   = 0.0;
    double   baseline_link_energy_mj = 0.0;
    double   total_retrain_ms       = 0.0;
};

class htp_ext_pcie_link_mj_governor {
public:
    explicit htp_ext_pcie_link_mj_governor(const htp_ext_pcie_link_config & cfg = htp_ext_pcie_link_config{});

    htp_ext_pcie_link_step_res step(const htp_ext_pcie_link_step_req & req);
    void recover_link();

    htp_ext_pcie_link_mode current_state()     const { return state_; }
    htp_ext_pcie_link_mode max_healthy_state() const { return max_healthy_state_; }
    const htp_ext_pcie_link_stats & stats()    const { return stats_; }
    void reset();

private:
    htp_ext_pcie_link_mode pick_target_state(const htp_ext_pcie_link_step_req & req) const;

    htp_ext_pcie_link_config cfg_;
    htp_ext_pcie_link_mode   state_             = HTP_EXT_PCIE_GEN5_X4;
    htp_ext_pcie_link_mode   max_healthy_state_ = HTP_EXT_PCIE_GEN5_X4;
    double                   dwell_ms_          = 1000.0;
    uint32_t                 aer_corr_accum_    = 0;
    uint32_t                 aer_fatal_accum_   = 0;
    htp_ext_pcie_link_stats  stats_;
};

// Hardware-up Orion thermal/battery capacity broker & 4-tier priority admission/preemption controller:
// publishes remaining SoC + discrete eNPU thermal/power/vmem capacity, allocates paced power leases,
// preempts lower tiers under 42 C skin or low-battery pressure, and handles eNPU AER failover while
// strictly protecting TIER0_REALTIME_VOICE and the 3.60 GiB CDSP vmem ceiling.
enum htp_ext_workload_tier {
    HTP_EXT_TIER0_REALTIME_VOICE     = 0,
    HTP_EXT_TIER1_INTERACTIVE_ROUTER = 1,
    HTP_EXT_TIER2_LOCAL_LLM          = 2,
    HTP_EXT_TIER3_ASYNC_BACKGROUND   = 3,
};

enum htp_ext_lease_device {
    HTP_EXT_LEASE_NONE = 0,
    HTP_EXT_LEASE_SOC  = 1,
    HTP_EXT_LEASE_ENPU = 2,
};

struct htp_ext_capacity_telemetry {
    double   chassis_sustained_w   = 3.3;
    double   rest_of_device_w      = 1.1;  // 0.0 screen-off, 1.1 quiet screen, 2.5 busy device
    double   skin_temp_c           = 34.0;
    double   skin_limit_c          = 42.0;
    double   battery_soc_pct       = 80.0;
    bool     is_charging           = false;
    bool     enpu_online           = true;
    double   enpu_power_budget_w   = 6.0;
    uint64_t enpu_vram_total_bytes = 8ULL * 1024 * 1024 * 1024;
    double   pcie_bw_gbps          = 13.5;
};

struct htp_ext_capacity_snapshot {
    bool     valid                = false;
    double   soc_headroom_w       = 0.0;
    double   soc_allocated_w      = 0.0;
    double   enpu_headroom_w      = 0.0;
    double   enpu_allocated_w     = 0.0;
    uint64_t soc_vmem_free_bytes  = 0;
    uint64_t enpu_vram_free_bytes = 0;
    double   pacing_scale         = 1.0;
    bool     allow_tier3_async    = false;
    uint32_t active_workloads     = 0;
    uint32_t preempted_workloads  = 0;
};

struct htp_ext_workload_req {
    uint32_t              workload_id        = 0;
    htp_ext_workload_tier tier               = HTP_EXT_TIER2_LOCAL_LLM;
    double                min_power_w        = 0.5;
    double                peak_power_w       = 2.2;
    uint64_t              vmem_bytes         = 0;
    bool                  prefer_enpu        = false;
    bool                  allow_soc_fallback = true;
    double                base_tok_s         = 20.0;
    double                mj_per_tok         = 110.0;
};

struct htp_ext_workload_grant {
    bool                 admitted        = false;
    bool                 paced           = false;
    htp_ext_lease_device device          = HTP_EXT_LEASE_NONE;
    double               granted_power_w = 0.0;
    double               granted_tok_s   = 0.0;
    uint32_t             preempted_count = 0;
    bool                 vmem_cap_ok     = true;
};

struct htp_ext_capacity_broker_stats {
    uint64_t n_telemetry_updates = 0;
    uint64_t n_invalid_telemetry = 0;
    uint64_t n_admissions        = 0;
    uint64_t n_rejects           = 0;
    uint64_t n_preemptions       = 0;
    uint64_t n_enpu_failovers    = 0;
    uint64_t tier0_preemptions   = 0;
    uint64_t peak_soc_vmem_bytes = 0;
};

class htp_ext_thermal_capacity_broker {
public:
    static constexpr uint64_t SOC_VMEM_HARD_CAP_BYTES = 3865470566ULL; // 3.60 GiB safe CDSP limit

    explicit htp_ext_thermal_capacity_broker(uint64_t soc_vmem_cap_bytes = SOC_VMEM_HARD_CAP_BYTES);

    htp_ext_capacity_snapshot update_telemetry(const htp_ext_capacity_telemetry & tel);
    htp_ext_workload_grant    submit_workload(const htp_ext_workload_req & req);
    bool                      release_workload(uint32_t workload_id);

    htp_ext_capacity_snapshot snapshot() const;
    bool                      is_active(uint32_t workload_id) const;
    htp_ext_lease_device      workload_device(uint32_t workload_id) const;
    double                    workload_granted_power_w(uint32_t workload_id) const;
    const htp_ext_capacity_broker_stats & stats() const { return stats_; }
    void                      reset();

private:
    struct active_lease {
        htp_ext_workload_req req;
        htp_ext_lease_device device          = HTP_EXT_LEASE_NONE;
        double               granted_power_w = 0.0;
        double               granted_tok_s   = 0.0;
        uint64_t             seq             = 0;
    };

    double   compute_soc_budget_w(const htp_ext_capacity_telemetry & tel, double & pacing_scale) const;
    bool     tier3_allowed(const htp_ext_capacity_telemetry & tel, double soc_budget_w) const;
    uint64_t used_soc_vmem() const;
    uint64_t used_enpu_vram() const;
    double   used_soc_power() const;
    double   used_enpu_power() const;
    void     rebalance_leases();

    uint64_t                      soc_vmem_cap_bytes_ = SOC_VMEM_HARD_CAP_BYTES;
    htp_ext_capacity_telemetry    tel_;
    std::vector<active_lease>     leases_;
    uint64_t                      next_seq_           = 1;
    uint32_t                      last_preempted_     = 0;
    htp_ext_capacity_broker_stats stats_;
};

// Adaptive per-layer KV compression tier router (SplitZip / Kitty / QJL / TurboQuant):
// protects sink and high-sensitivity layers with lossless SplitZip while demoting middle layers
// under Orion 3.60 GiB CDSP vmem, 42 C thermal, PCIe AER link-degrade, or eNPU failover pressure.
struct htp_ext_kv_layer_profile {
    uint32_t layer_idx     = 0;
    double   outlier_score = 0.0;   // [0, 1] channel outlier intensity
    double   entropy_score = 0.0;   // [0, 1] attention-sink / reasoning sensitivity
    bool     is_sink_layer = false; // pinned lossless unless hard vmem emergency
};

struct htp_ext_kv_tier_request {
    uint32_t                              n_layers                   = 0;
    uint32_t                              seq_len                    = 0;
    uint32_t                              kv_elems_per_layer_per_tok = 0; // total K+V elements per layer per token
    bool                                  use_bf16_splitzip          = false;
    bool                                  enpu_online                = true;
    uint64_t                              soc_vmem_cap_bytes         = 3865470566ULL; // 3.60 GiB CDSP cap
    uint64_t                              soc_non_kv_bytes           = 0;
    uint64_t                              enpu_vram_avail_bytes      = 8ULL * 1024 * 1024 * 1024;
    double                                pcie_bw_gbps               = 13.5;
    double                                pcie_link_power_w          = 1.2;
    double                                skin_temp_c                = 34.0;
    double                                skin_limit_c               = 42.0;
    double                                max_handoff_ms             = 5.0;
    double                                splitzip_sensitivity_thr   = 0.72;
    double                                kitty_outlier_thr          = 0.42;
    std::vector<htp_ext_kv_layer_profile> layers;
};

struct htp_ext_kv_layer_decision {
    uint32_t          layer_idx        = 0;
    htp_ext_comp_mode k_mode           = HTP_EXT_COMP_KV2_QJL;
    htp_ext_comp_mode v_mode           = HTP_EXT_COMP_KV2_TURBO;
    uint64_t          raw_f16_bytes    = 0;
    uint64_t          tier_bytes       = 0;
    bool              demoted_for_vmem = false;
    bool              demoted_for_link = false;
};

struct htp_ext_kv_tier_plan {
    bool                                   feasible              = false;
    bool                                   vmem_cap_ok           = false;
    bool                                   handoff_slo_ok        = false;
    bool                                   enpu_failover_active  = false;
    uint32_t                               n_splitzip_layers     = 0;
    uint32_t                               n_kitty_layers        = 0;
    uint32_t                               n_qjl_turbo_layers    = 0;
    uint32_t                               n_vmem_demotions      = 0;
    uint32_t                               n_link_demotions      = 0;
    uint64_t                               total_raw_f16_bytes   = 0;
    uint64_t                               total_tier_bytes      = 0;
    double                                 avg_comp_ratio_vs_f16 = 1.0;
    double                                 est_handoff_ms        = 0.0;
    double                                 est_link_energy_mj    = 0.0;
    double                                 baseline_f16_mj       = 0.0;
    double                                 energy_saved_pct      = 0.0;
    std::vector<htp_ext_kv_layer_decision> decisions;
};

struct htp_ext_kv_tier_stats {
    uint64_t n_plans           = 0;
    uint64_t n_invalid_rejects = 0;
    uint64_t n_vmem_demotions  = 0;
    uint64_t n_link_demotions  = 0;
    uint64_t n_failover_plans  = 0;
    uint64_t n_infeasible      = 0;
};

class htp_ext_kv_tier_router {
public:
    static constexpr uint32_t MAX_LAYERS = 256;

    htp_ext_kv_tier_plan plan(const htp_ext_kv_tier_request & req);

    static uint64_t estimate_mode_bytes(uint64_t n_elems, htp_ext_comp_mode mode, bool use_bf16_splitzip);

    const htp_ext_kv_tier_stats & stats() const { return stats_; }
    void reset() { stats_ = {}; }

private:
    htp_ext_kv_tier_stats stats_;
};

// Hierarchical multi-tier prefix KV cache pool (SOC_CDSP <= 3.60 GiB / ENPU_VRAM / HOST_DRAM)
// with radix prefix matching, speculative turn prefetch, Orion 42 C thermal demotion, and AER failover.
enum htp_ext_kv_pool_tier {
    HTP_EXT_KV_TIER_NONE      = 0,
    HTP_EXT_KV_TIER_SOC_CDSP  = 1,
    HTP_EXT_KV_TIER_ENPU_VRAM = 2,
    HTP_EXT_KV_TIER_HOST_DRAM = 3,
};

struct htp_ext_prefix_kv_config {
    uint64_t soc_kv_cap_bytes    = 512ULL * 1024 * 1024; // bounded portion of Orion 3.60 GiB CDSP vmem
    uint64_t enpu_vram_cap_bytes = 4ULL * 1024 * 1024 * 1024;
    uint64_t host_dram_cap_bytes = 8ULL * 1024 * 1024 * 1024;
    double   pcie_bw_gbps        = 13.5;
    double   pcie_link_power_w   = 1.2;
    double   prefill_ms_per_tok  = 0.14; // ~7140 tok/s SM8975 baseline prefill latency/tok
    double   prefill_mj_per_tok  = 1.80; // prefill energy/tok saved on prefix hit
    double   skin_limit_c        = 42.0;
};

struct htp_ext_prefix_kv_block_desc {
    uint64_t          block_hash    = 0;
    uint32_t          n_tokens      = 64;
    uint64_t          raw_f16_bytes = 0;
    uint64_t          wire_bytes    = 0;
    htp_ext_comp_mode comp_mode     = HTP_EXT_COMP_KV2_TURBO;
    bool              pin_active    = false;
    bool              mirror_host   = true; // keep cold copy in HOST_DRAM for zero-recompute AER failover
};

struct htp_ext_prefix_lookup_res {
    bool     ok                     = false;
    uint32_t matched_blocks         = 0;
    uint32_t matched_tokens         = 0;
    uint32_t soc_hit_blocks         = 0;
    uint32_t enpu_hit_blocks        = 0;
    uint32_t host_promoted_blocks   = 0;
    uint64_t wire_transfer_bytes    = 0;
    double   transfer_ms            = 0.0;
    double   ttft_saved_ms          = 0.0;
    double   prefill_mj_saved       = 0.0;
    double   net_energy_saved_pct   = 0.0;
    bool     failover_served        = false;
};

struct htp_ext_prefix_pool_stats {
    uint64_t n_inserts           = 0;
    uint64_t n_lookups           = 0;
    uint64_t n_prefix_hits       = 0;
    uint64_t n_demotions         = 0;
    uint64_t n_evictions         = 0;
    uint64_t n_prefetches        = 0;
    uint64_t n_prefetch_hits     = 0;
    uint64_t n_aer_failover_hits = 0;
    uint64_t n_thermal_demotions = 0;
    uint64_t n_invalid_rejects   = 0;
    uint64_t peak_soc_bytes      = 0;
};

class htp_ext_prefix_kv_pool {
public:
    static constexpr uint64_t SOC_HARD_CEILING_BYTES = 3865470566ULL; // 3.60 GiB CDSP limit

    explicit htp_ext_prefix_kv_pool(const htp_ext_prefix_kv_config & cfg = htp_ext_prefix_kv_config{});

    bool                      insert_block(const htp_ext_prefix_kv_block_desc & desc, htp_ext_kv_pool_tier preferred_tier);
    htp_ext_prefix_lookup_res lookup_prefix(const std::vector<uint64_t> & prefix_hashes,
                                            uint32_t                      total_prompt_tokens,
                                            htp_ext_kv_pool_tier          exec_tier);
    uint32_t                  prefetch_blocks(const std::vector<uint64_t> & hashes, htp_ext_kv_pool_tier dst_tier);
    bool                      set_pin(uint64_t block_hash, bool pinned);
    uint32_t                  set_device_state(bool enpu_online, double skin_temp_c, double pcie_bw_gbps);

    uint64_t used_bytes(htp_ext_kv_pool_tier tier) const;
    bool     contains(uint64_t block_hash, htp_ext_kv_pool_tier tier) const;
    const htp_ext_prefix_pool_stats & stats() const { return stats_; }
    void     reset();

private:
    struct pool_entry {
        htp_ext_prefix_kv_block_desc desc;
        bool                         in_soc        = false;
        bool                         in_enpu       = false;
        bool                         in_host       = false;
        bool                         prefetched    = false;
        uint64_t                     last_use_tick = 0;
    };

    bool     valid_cfg(const htp_ext_prefix_kv_config & c) const;
    uint64_t tier_cap(htp_ext_kv_pool_tier tier) const;
    bool     make_room(htp_ext_kv_pool_tier tier, uint64_t needed_bytes, uint64_t protect_hash);
    bool     has_in_tier(const pool_entry & e, htp_ext_kv_pool_tier tier) const;
    void     set_in_tier(pool_entry & e, htp_ext_kv_pool_tier tier, bool present);
    pool_entry * find_entry(uint64_t block_hash);
    const pool_entry * find_entry(uint64_t block_hash) const;

    htp_ext_prefix_kv_config  cfg_;
    bool                      enpu_online_ = true;
    double                    skin_temp_c_ = 34.0;
    uint64_t                  tick_        = 1;
    std::vector<pool_entry>   entries_;
    htp_ext_prefix_pool_stats stats_;
};

// Phase 25: Predictive Top-K MoE Expert Placement, Async PCIe/HBC Prefetch Overlap,
// Orion Thermal Shedding, and PCIe AER Failover Cache for SoC CDSP + Discrete eNPU.
enum htp_ext_moe_tier {
    HTP_EXT_MOE_TIER_SOC_CDSP  = 0,
    HTP_EXT_MOE_TIER_ENPU_VRAM = 1,
    HTP_EXT_MOE_TIER_HOST_DRAM = 2,
};

struct htp_ext_moe_cache_config {
    uint64_t soc_expert_cap_bytes       = 2000ULL * 1024ULL * 1024ULL;
    uint64_t enpu_expert_cap_bytes      = 12ULL * 1024ULL * 1024ULL * 1024ULL;
    double   pcie_bw_gbps               = 13.5;
    double   pcie_wake_overhead_us      = 18.0;
    double   soc_compute_us_per_expert  = 110.0;
    double   enpu_compute_us_per_expert = 65.0;
    double   host_cpu_us_per_expert     = 240.0;
    double   pcie_pj_per_byte           = 42.0;
    double   soc_mj_per_expert          = 0.24;
    double   enpu_mj_per_expert         = 0.16;
    double   host_cpu_mj_per_expert     = 0.55;
    double   ewma_alpha                 = 0.25;
    double   skin_limit_c               = 42.0;
};

struct htp_ext_moe_expert_desc {
    uint32_t layer_id     = 0;
    uint32_t expert_id    = 0;
    uint64_t weight_bytes = 0;
    bool     pin_shared   = false;
};

struct htp_ext_moe_step_plan {
    bool     ok                  = false;
    uint32_t n_soc_hits          = 0;
    uint32_t n_enpu_hits         = 0;
    uint32_t n_prefetch_hits     = 0;
    uint32_t n_cold_fetches      = 0;
    uint32_t n_cpu_fallbacks     = 0;
    uint64_t pcie_bytes_moved    = 0;
    double   critical_latency_us = 0.0;
    double   estimated_mj        = 0.0;
    double   baseline_cold_mj    = 0.0;
};

struct htp_ext_moe_cache_stats {
    uint64_t n_registered          = 0;
    uint64_t n_steps               = 0;
    uint64_t n_soc_hits            = 0;
    uint64_t n_enpu_hits           = 0;
    uint64_t n_prefetch_issued     = 0;
    uint64_t n_prefetch_hits       = 0;
    uint64_t n_cold_fetches        = 0;
    uint64_t n_evictions           = 0;
    uint64_t n_thermal_demotions   = 0;
    uint64_t n_aer_failovers       = 0;
    uint64_t n_invalid_rejects     = 0;
    uint64_t peak_soc_bytes        = 0;
    uint64_t peak_enpu_bytes       = 0;
    uint64_t total_pcie_bytes_saved = 0;
};

class htp_ext_moe_expert_cache {
public:
    static constexpr uint64_t SOC_HARD_CEILING_BYTES = 3865470566ULL; // 3.60 GiB CDSP limit

    explicit htp_ext_moe_expert_cache(const htp_ext_moe_cache_config & cfg = htp_ext_moe_cache_config{});

    bool                  register_expert(const htp_ext_moe_expert_desc & desc, htp_ext_moe_tier initial_tier);
    uint32_t              prefetch_layer_topk(uint32_t layer_id, const std::vector<uint32_t> & predicted_experts, htp_ext_moe_tier dst_tier);
    htp_ext_moe_step_plan execute_layer_topk(uint32_t layer_id, const std::vector<uint32_t> & active_experts, double overlap_budget_us);
    uint32_t              set_device_state(bool enpu_online, double skin_temp_c, double pcie_bw_gbps);

    uint64_t used_bytes(htp_ext_moe_tier tier) const;
    bool     resident_in(uint32_t layer_id, uint32_t expert_id, htp_ext_moe_tier tier) const;
    const htp_ext_moe_cache_stats & stats() const { return stats_; }
    void     reset();

private:
    struct expert_entry {
        htp_ext_moe_expert_desc desc;
        bool                    in_soc        = false;
        bool                    in_enpu       = false;
        bool                    in_host       = true;
        bool                    prefetched    = false;
        double                  ewma_hotness  = 0.0;
        uint64_t                last_use_tick = 0;
    };

    bool     valid_cfg(const htp_ext_moe_cache_config & c) const;
    uint64_t tier_cap(htp_ext_moe_tier tier) const;
    bool     make_room(htp_ext_moe_tier tier, uint64_t needed_bytes, uint32_t prot_layer, uint32_t prot_expert);
    expert_entry * find_expert(uint32_t layer_id, uint32_t expert_id);
    const expert_entry * find_expert(uint32_t layer_id, uint32_t expert_id) const;

    htp_ext_moe_cache_config  cfg_;
    bool                      enpu_online_ = true;
    double                    skin_temp_c_ = 34.0;
    uint64_t                  tick_        = 1;
    std::vector<expert_entry> entries_;
    htp_ext_moe_cache_stats   stats_;
};

// Phase 26: Context-Parallel Ring Attention & Zero-Copy Compressed KV-Shard Overlap Scheduler
// for 32K..128K long-context prefill/decode across SoC SM8975 + 1..4 discrete PCIe/MHI eNPUs.
enum htp_ext_ring_kv_wire {
    HTP_EXT_RING_KV_FP16     = 0,
    HTP_EXT_RING_KV_SPLITZIP = 1,
    HTP_EXT_RING_KV_QJL_2BIT = 2,
};

struct htp_ext_ring_attn_config {
    uint32_t n_enpus            = 2;
    bool     include_soc        = true;
    uint64_t soc_kv_cap_bytes   = 2400ULL * 1024ULL * 1024ULL;
    uint64_t enpu_kv_cap_bytes  = 12ULL * 1024ULL * 1024ULL * 1024ULL;
    double   p2p_link_bw_gbps   = 13.5;
    double   p2p_hop_overhead_us = 14.0;
    double   soc_hmx_tflops     = 24.0;
    double   enpu_hmx_tflops    = 64.0;
    double   link_pj_per_byte   = 42.0;
    double   soc_pj_per_flop    = 0.08;
    double   enpu_pj_per_flop   = 0.05;
    double   skin_limit_c       = 42.0;
};

struct htp_ext_ring_attn_req {
    uint32_t             seq_len    = 32768;
    uint32_t             n_q_heads  = 32;
    uint32_t             n_kv_heads = 8;
    uint32_t             head_dim   = 128;
    uint32_t             n_layers   = 32;
    bool                 is_prefill = true;
    htp_ext_ring_kv_wire wire_fmt   = HTP_EXT_RING_KV_QJL_2BIT;
};

struct htp_ext_ring_attn_plan {
    bool     ok                      = false;
    uint32_t active_ranks            = 0;
    uint32_t ring_steps              = 0;
    uint32_t tokens_on_soc           = 0;
    uint32_t tokens_per_enpu         = 0;
    uint64_t soc_kv_bytes            = 0;
    uint64_t enpu_kv_bytes           = 0;
    uint64_t wire_bytes_per_layer    = 0;
    double   overlap_hiding_ratio    = 0.0;
    double   step_latency_ms         = 0.0;
    double   naive_gather_latency_ms = 0.0;
    double   estimated_mj_per_layer  = 0.0;
    double   naive_mj_per_layer      = 0.0;
    bool     thermal_offloaded_soc   = false;
    bool     aer_ring_healed         = false;
};

struct htp_ext_ring_attn_stats {
    uint64_t n_plans                = 0;
    uint64_t n_aer_faults           = 0;
    uint64_t n_ring_heals           = 0;
    uint64_t n_thermal_offloads     = 0;
    uint64_t n_invalid_rejects      = 0;
    uint64_t peak_soc_kv_bytes      = 0;
    uint64_t total_wire_bytes_saved = 0;
};

class htp_ext_ring_attn_sched {
public:
    static constexpr uint64_t SOC_HARD_CEILING_BYTES = 3865470566ULL; // 3.60 GiB CDSP limit

    explicit htp_ext_ring_attn_sched(const htp_ext_ring_attn_config & cfg = htp_ext_ring_attn_config{});

    bool                    set_enpu_health(uint32_t enpu_idx, bool online);
    bool                    set_thermal_and_link(double skin_temp_c, double p2p_link_bw_gbps);
    htp_ext_ring_attn_plan  plan_ring_attention(const htp_ext_ring_attn_req & req);
    uint32_t                healthy_enpu_count() const;
    const htp_ext_ring_attn_stats & stats() const { return stats_; }
    void                    reset();

private:
    bool   valid_cfg(const htp_ext_ring_attn_config & c) const;
    double wire_bytes_per_elem(htp_ext_ring_kv_wire fmt) const;

    htp_ext_ring_attn_config cfg_;
    std::vector<bool>        enpu_online_;
    double                   skin_temp_c_ = 34.0;
    bool                     any_faulted_ = false;
    htp_ext_ring_attn_stats  stats_;
};

// Phase 27: Multi-Model Concurrent PCIe/MHI Virtual-Channel QoS, Power-Rail & Preemption Arbiter
// Arbitrates Voice RT (VC0), LLM Interactive (VC1), Vision/VideoJEV (VC2), and Async BG (VC3)
// across SoC SM8975 (<= 3.60 GiB CDSP) and discrete PCIe/MHI eNPU under Orion power/thermal budgets.
enum htp_ext_vc_id {
    HTP_EXT_VC_VOICE_RT        = 0,
    HTP_EXT_VC_LLM_INTERACTIVE = 1,
    HTP_EXT_VC_VISION_JEV      = 2,
    HTP_EXT_VC_ASYNC_BG        = 3,
    HTP_EXT_VC_COUNT           = 4,
};

struct htp_ext_vc_qos_config {
    double   soc_power_budget_w   = 2.2;
    double   soc_busy_floor_w     = 0.8;
    double   enpu_power_budget_w  = 4.5;
    double   pcie_bw_gbps         = 13.5;
    uint64_t soc_vmem_cap_bytes   = 3400ULL * 1024ULL * 1024ULL;
    double   skin_limit_c         = 42.0;
    double   voice_sla_ms         = 15.0;
    uint32_t max_starvation_ticks = 4;
};

struct htp_ext_vc_job {
    uint64_t      job_id          = 0;
    htp_ext_vc_id vc              = HTP_EXT_VC_LLM_INTERACTIVE;
    uint64_t      payload_bytes   = 0;
    uint64_t      vmem_bytes      = 0;
    double        est_power_w     = 0.5;
    double        est_duration_ms = 5.0;
    double        deadline_ms     = 50.0;
    bool          prefer_enpu     = true;
};

struct htp_ext_vc_decision {
    bool          admitted          = false;
    bool          preempted_low_vc  = false;
    bool          routed_to_enpu    = false;
    bool          aer_fallback_soc  = false;
    bool          throttled_thermal = false;
    bool          sla_met           = false;
    htp_ext_vc_id preempted_vc      = HTP_EXT_VC_ASYNC_BG;
    double        allocated_bw_gbps = 0.0;
    double        est_latency_ms    = 0.0;
    double        est_energy_mj     = 0.0;
};

struct htp_ext_vc_qos_stats {
    uint64_t n_submitted           = 0;
    uint64_t n_admitted            = 0;
    uint64_t n_preemptions         = 0;
    uint64_t n_voice_sla_hits      = 0;
    uint64_t n_voice_sla_misses    = 0;
    uint64_t n_thermal_throttles   = 0;
    uint64_t n_aer_failovers       = 0;
    uint64_t n_starvation_boosts   = 0;
    uint64_t n_vmem_rejects        = 0;
    uint64_t n_invalid_rejects     = 0;
    double   total_energy_mj       = 0.0;
};

class htp_ext_vc_qos_arbiter {
public:
    static constexpr uint64_t SOC_HARD_CEILING_BYTES = 3865470566ULL; // 3.60 GiB CDSP limit

    explicit htp_ext_vc_qos_arbiter(const htp_ext_vc_qos_config & cfg = htp_ext_vc_qos_config{});

    bool                 set_thermal_and_rail(double skin_temp_c, double soc_power_budget_w);
    void                 set_enpu_online(bool online);
    htp_ext_vc_decision  submit_job(const htp_ext_vc_job & job);
    bool                 complete_vc(htp_ext_vc_id vc);
    double               active_soc_power_w() const;
    double               active_enpu_power_w() const;
    uint64_t             active_soc_vmem_bytes() const;
    const htp_ext_vc_qos_stats & stats() const { return stats_; }
    void                 reset();

private:
    struct vc_slot {
        bool     active        = false;
        bool     on_enpu       = false;
        double   power_w       = 0.0;
        double   bw_gbps       = 0.0;
        uint64_t vmem_bytes    = 0;
        uint32_t skipped_ticks = 0;
    };

    bool   valid_cfg(const htp_ext_vc_qos_config & c) const;
    double effective_soc_budget_w() const;

    htp_ext_vc_qos_config cfg_;
    vc_slot               slots_[HTP_EXT_VC_COUNT];
    double                skin_temp_c_ = 34.0;
    bool                  enpu_online_ = true;
    htp_ext_vc_qos_stats  stats_;
};

// Phase 28: Continuous Batching & Chunked-Prefill / Decode Piggyback Scheduler + Paged KV-Slab Defragmenter
// Amortizes LPDDR5X weight-read mJ/token across active decode waves and chunked prefill while enforcing
// Orion 2.2 W / 0.8 W rail & 42 C skin chunk throttling, <= 3.60 GiB SoC CDSP ceiling, and PCIe AER migration.
enum htp_ext_cb_req_state {
    HTP_EXT_CB_PREFILL  = 0,
    HTP_EXT_CB_DECODE   = 1,
    HTP_EXT_CB_COMPLETE = 2,
};

struct htp_ext_cb_config {
    uint32_t max_batch_slots       = 8;
    uint32_t kv_page_tokens        = 16;
    uint32_t max_chunk_tokens      = 512;
    uint32_t min_chunk_tokens      = 64;
    uint64_t kv_bytes_per_page     = 2ULL * 1024ULL * 1024ULL;
    uint64_t soc_kv_cap_bytes      = 2400ULL * 1024ULL * 1024ULL;
    uint64_t enpu_kv_cap_bytes     = 12ULL * 1024ULL * 1024ULL * 1024ULL;
    double   soc_power_budget_w    = 2.2;
    double   soc_busy_floor_w      = 0.8;
    double   skin_limit_c          = 42.0;
    double   pcie_bw_gbps          = 13.5;
    double   tpot_sla_ms           = 25.0;
    double   defrag_frag_threshold = 0.25;
};

struct htp_ext_cb_request {
    uint64_t req_id         = 0;
    uint32_t prompt_tokens  = 0;
    uint32_t max_gen_tokens = 64;
    bool     prefer_enpu    = true;
};

struct htp_ext_cb_step_plan {
    bool     ok                      = false;
    uint32_t n_decode_seqs           = 0;
    uint32_t n_prefill_seqs          = 0;
    uint32_t prefill_chunk_tokens    = 0;
    uint32_t total_batch_tokens      = 0;
    bool     piggybacked             = false;
    bool     thermal_chunk_throttled = false;
    bool     defrag_triggered        = false;
    uint32_t pages_compacted         = 0;
    bool     aer_migrated_to_soc     = false;
    double   est_step_ms             = 0.0;
    double   est_step_mj             = 0.0;
    double   est_mj_per_tok          = 0.0;
    bool     tpot_sla_met            = false;
};

struct htp_ext_cb_stats {
    uint64_t n_admitted             = 0;
    uint64_t n_completed            = 0;
    uint64_t n_steps                = 0;
    uint64_t n_piggyback_steps      = 0;
    uint64_t n_thermal_throttles    = 0;
    uint64_t n_defrag_runs          = 0;
    uint64_t n_pages_compacted      = 0;
    uint64_t n_aer_migrations       = 0;
    uint64_t n_vmem_rejects         = 0;
    uint64_t n_invalid_rejects      = 0;
    uint64_t peak_soc_kv_bytes      = 0;
    uint64_t peak_enpu_kv_bytes     = 0;
    uint64_t total_tokens_processed = 0;
    double   total_energy_mj        = 0.0;
};

class htp_ext_cont_batch_sched {
public:
    static constexpr uint64_t SOC_HARD_CEILING_BYTES = 3865470566ULL; // 3.60 GiB CDSP limit

    explicit htp_ext_cont_batch_sched(const htp_ext_cb_config & cfg = htp_ext_cb_config{});

    bool                   set_device_state(bool enpu_online, double skin_temp_c, double soc_power_budget_w);
    bool                   admit_request(const htp_ext_cb_request & req);
    bool                   finish_request(uint64_t req_id);
    uint32_t               compact_kv_slabs(bool on_enpu);
    double                 fragmentation_ratio(bool on_enpu) const;
    htp_ext_cb_step_plan   schedule_step();
    uint32_t               active_count() const;
    uint64_t               used_kv_bytes(bool on_enpu) const;
    const htp_ext_cb_stats & stats() const { return stats_; }
    void                   reset();

private:
    struct seq_slot {
        uint64_t              req_id         = 0;
        htp_ext_cb_req_state  state          = HTP_EXT_CB_COMPLETE;
        bool                  on_enpu        = false;
        uint32_t              prompt_tokens  = 0;
        uint32_t              prefill_done   = 0;
        uint32_t              gen_done       = 0;
        uint32_t              max_gen_tokens = 0;
        std::vector<uint32_t> pages;
    };

    bool     valid_cfg(const htp_ext_cb_config & c) const;
    uint32_t effective_chunk_cap(bool * throttled_out) const;
    bool     alloc_pages(seq_slot & slot, uint32_t needed_pages);
    void     update_peaks();

    htp_ext_cb_config      cfg_;
    std::vector<seq_slot>  seqs_;
    uint32_t               next_soc_page_   = 0;
    uint32_t               next_enpu_page_  = 0;
    double                 skin_temp_c_     = 34.0;
    bool                   enpu_online_     = true;
    bool                   aer_pending_     = false;
    htp_ext_cb_stats       stats_;
};

// Phase 29: Layer-Wise Async PCIe/MHI Weight Streaming & Double-Buffered Ping-Pong Prefetch Manager
// Streams oversized model layers (> eNPU VRAM or <= 3.60 GiB SoC CDSP ceiling) via 2-slot ping-pong staging
// overlapped with HMX/HVX layer compute, using 2-bit/PTQ1_0 wire compression to hide PCIe stall and cut mJ/tok,
// with Orion 2.2 W / 0.8 W rail & 42 C skin pacing and automatic PCIe AER failover to SoC quantized streaming.
enum htp_ext_ws_wire_fmt : uint32_t {
    HTP_EXT_WS_FMT_FP16   = 0, // 16.0 bpw (1.000x)
    HTP_EXT_WS_FMT_Q4_0   = 1, // 4.5 bpw  (18 B / 32)
    HTP_EXT_WS_FMT_Q2_0   = 2, // 2.5 bpw  (10 B / 32)
    HTP_EXT_WS_FMT_PTQ1_0 = 3, // 2.0 bpw  (packed 5-trit + K-group scales)
    HTP_EXT_WS_FMT_COUNT  = 4,
};

struct htp_ext_ws_config {
    uint64_t enpu_vram_budget_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    uint64_t soc_vmem_cap_bytes     = 2800ULL * 1024ULL * 1024ULL;
    double   pcie_bw_gbps           = 13.5;
    double   soc_lpddr_bw_gbps      = 45.0;
    double   pcie_link_power_w      = 1.4;
    double   enpu_compute_power_w   = 3.0;
    double   soc_power_budget_w     = 2.2;
    double   soc_busy_floor_w       = 0.8;
    double   skin_limit_c           = 42.0;
    bool     auto_compress_on_hot   = true;
};

struct htp_ext_ws_layer_desc {
    uint32_t            layer_id        = 0;
    uint64_t            raw_fp16_bytes  = 0;
    htp_ext_ws_wire_fmt wire_fmt        = HTP_EXT_WS_FMT_Q4_0;
    double              compute_ms_enpu = 0.45;
    double              compute_ms_soc  = 1.10;
    bool                pin_resident    = false;
};

struct htp_ext_ws_step_result {
    bool     ok                    = false;
    bool     on_enpu               = false;
    bool     aer_failover_active   = false;
    bool     thermal_paced         = false;
    uint32_t n_resident_layers     = 0;
    uint32_t n_streamed_layers     = 0;
    uint64_t resident_bytes        = 0;
    uint64_t ping_pong_ring_bytes  = 0;
    uint64_t total_streamed_bytes  = 0;
    double   total_compute_ms      = 0.0;
    double   total_dma_ms          = 0.0;
    double   hidden_dma_ms         = 0.0;
    double   exposed_stall_ms      = 0.0;
    double   overlap_ratio         = 0.0;
    double   token_latency_ms      = 0.0;
    double   est_tok_per_sec       = 0.0;
    double   est_link_mj           = 0.0;
    double   est_total_mj          = 0.0;
};

struct htp_ext_ws_stats {
    uint64_t n_tokens_executed     = 0;
    uint64_t n_streamed_transfers  = 0;
    uint64_t n_thermal_paced_steps = 0;
    uint64_t n_aer_failovers       = 0;
    uint64_t n_vmem_rejects        = 0;
    uint64_t n_invalid_rejects     = 0;
    uint64_t peak_soc_vmem_bytes   = 0;
    uint64_t peak_enpu_vram_bytes  = 0;
    uint64_t total_wire_bytes      = 0;
    double   total_energy_mj       = 0.0;
};

class htp_ext_weight_stream_prefetch_mgr {
public:
    static constexpr uint64_t SOC_HARD_CEILING_BYTES = 3865470566ULL; // 3.60 GiB CDSP limit

    explicit htp_ext_weight_stream_prefetch_mgr(const htp_ext_ws_config & cfg = htp_ext_ws_config{});

    static uint64_t wire_bytes_for_format(uint64_t raw_fp16_bytes, htp_ext_ws_wire_fmt fmt);

    bool                    set_device_state(bool enpu_online, double skin_temp_c, double soc_power_budget_w);
    bool                    register_layer(const htp_ext_ws_layer_desc & desc);
    bool                    set_layer_wire_format(uint32_t layer_id, htp_ext_ws_wire_fmt fmt);
    bool                    plan_placement();
    htp_ext_ws_step_result  execute_token_pass();
    uint32_t                layer_count() const { return (uint32_t) layers_.size(); }
    uint64_t                planned_resident_bytes(bool on_enpu) const;
    uint64_t                planned_ring_bytes(bool on_enpu) const;
    const htp_ext_ws_stats & stats() const { return stats_; }
    void                    reset();

private:
    struct layer_slot {
        htp_ext_ws_layer_desc desc;
        bool                  resident = false;
        uint8_t               ping_pong_slot = 0;
    };

    bool valid_cfg(const htp_ext_ws_config & c) const;
    bool valid_fmt(htp_ext_ws_wire_fmt fmt) const;
    htp_ext_ws_wire_fmt effective_fmt(const htp_ext_ws_layer_desc & d, bool hot_or_busy) const;

    htp_ext_ws_config       cfg_;
    std::vector<layer_slot> layers_;
    bool                    enpu_online_      = true;
    bool                    aer_active_       = false;
    bool                    placement_valid_  = false;
    double                  skin_temp_c_      = 34.0;
    uint64_t                enpu_res_bytes_   = 0;
    uint64_t                enpu_ring_bytes_  = 0;
    uint64_t                soc_res_bytes_    = 0;
    uint64_t                soc_ring_bytes_   = 0;
    htp_ext_ws_stats        stats_;
};

// Phase 30: Elastic Multi-Session VRAM/CDSP Partition Rebalancer with KV-Tier Step-Down, Thermal Offload & AER Healing
// Dynamically balances concurrent Voice RT, Long-Context LLM, Vision JEV, and Background sessions across SoC SM8975
// (<= 3.60 GiB hard ceiling) and 1..4 discrete PCIe/MHI eNPUs, stepping down KV tiers before evicting, guaranteeing
// zero Voice RT eviction, offloading SoC load under Orion 42 C / 0.8 W pressure, and healing on PCIe AER node loss.
enum htp_ext_er_session_class : uint32_t {
    HTP_EXT_ER_VOICE_RT     = 0,
    HTP_EXT_ER_LLM_LONG_CTX = 1,
    HTP_EXT_ER_VISION_JEV   = 2,
    HTP_EXT_ER_BG_BATCH     = 3,
    HTP_EXT_ER_CLASS_COUNT  = 4,
};

enum htp_ext_er_kv_tier : uint32_t {
    HTP_EXT_ER_KV_FP16       = 0, // 1.000x
    HTP_EXT_ER_KV_SPLITZIP   = 1, // 0.750x lossless
    HTP_EXT_ER_KV_QJL_2BIT   = 2, // 0.250x unbiased 2-bit+QJL
    HTP_EXT_ER_KV_TURBO_2BIT = 3, // 0.15625x TurboQuant 2-bit
    HTP_EXT_ER_KV_TIER_COUNT = 4,
};

struct htp_ext_er_config {
    uint32_t n_enpus               = 2;
    uint64_t soc_vmem_cap_bytes    = 3200ULL * 1024ULL * 1024ULL;
    uint64_t enpu_vram_bytes_each  = 8192ULL * 1024ULL * 1024ULL;
    double   pcie_bw_gbps          = 13.5;
    double   pcie_link_power_w     = 1.4;
    double   soc_power_budget_w    = 2.2;
    double   soc_busy_floor_w      = 0.8;
    double   skin_limit_c          = 42.0;
    double   rebalance_overhead_ms = 0.35;
};

struct htp_ext_er_session_desc {
    uint32_t                 session_id    = 0;
    htp_ext_er_session_class cls           = HTP_EXT_ER_LLM_LONG_CTX;
    uint64_t                 weight_bytes  = 0;
    uint64_t                 kv_fp16_bytes = 0;
    htp_ext_er_kv_tier       kv_tier       = HTP_EXT_ER_KV_FP16;
    htp_ext_er_kv_tier       max_kv_tier   = HTP_EXT_ER_KV_TURBO_2BIT;
    bool                     prefer_soc    = false;
    bool                     pin_no_evict  = false;
};

struct htp_ext_er_rebalance_result {
    bool     ok                     = false;
    bool     thermal_offloaded      = false;
    bool     aer_redistributed      = false;
    uint32_t n_active_sessions      = 0;
    uint32_t n_kv_tier_stepdowns    = 0;
    uint32_t n_sessions_migrated    = 0;
    uint32_t n_sessions_evicted     = 0;
    uint32_t n_voice_rt_evictions   = 0;
    uint64_t soc_used_bytes         = 0;
    uint64_t total_enpu_used_bytes  = 0;
    uint64_t migrated_bytes         = 0;
    double   migration_ms           = 0.0;
    double   migration_mj           = 0.0;
};

struct htp_ext_er_stats {
    uint64_t n_rebalances           = 0;
    uint64_t n_kv_tier_stepdowns    = 0;
    uint64_t n_migrations           = 0;
    uint64_t n_evictions            = 0;
    uint64_t n_voice_rt_evictions   = 0;
    uint64_t n_thermal_offloads     = 0;
    uint64_t n_aer_redistributions  = 0;
    uint64_t n_invalid_rejects      = 0;
    uint64_t peak_soc_vmem_bytes    = 0;
    uint64_t total_migrated_bytes   = 0;
    double   total_migration_mj     = 0.0;
};

class htp_ext_elastic_vram_rebalancer {
public:
    static constexpr uint64_t SOC_HARD_CEILING_BYTES = 3865470566ULL; // 3.60 GiB CDSP limit
    static constexpr int32_t  NODE_SOC               = -1;
    static constexpr int32_t  NODE_UNPLACED          = -2;

    explicit htp_ext_elastic_vram_rebalancer(const htp_ext_er_config & cfg = htp_ext_er_config{});

    static uint64_t kv_bytes_for_tier(uint64_t kv_fp16_bytes, htp_ext_er_kv_tier tier);

    bool                        set_device_state(double skin_temp_c, double soc_power_budget_w);
    bool                        set_enpu_health(uint32_t enpu_idx, bool online);
    bool                        admit_session(const htp_ext_er_session_desc & desc);
    bool                        grow_session_kv(uint32_t session_id, uint64_t delta_fp16_bytes);
    bool                        release_session(uint32_t session_id);
    htp_ext_er_rebalance_result rebalance();

    uint32_t                 healthy_enpu_count() const;
    uint64_t                 node_used_bytes(int32_t node_id) const;
    int32_t                  session_node(uint32_t session_id) const;
    htp_ext_er_kv_tier       session_kv_tier(uint32_t session_id) const;
    bool                     session_active(uint32_t session_id) const;
    const htp_ext_er_stats & stats() const { return stats_; }
    void                     reset();

private:
    struct session_entry {
        htp_ext_er_session_desc desc;
        int32_t                 node_id   = NODE_UNPLACED;
        bool                    active    = true;
        bool                    displaced = false;
    };

    bool     valid_cfg(const htp_ext_er_config & c) const;
    bool     valid_cls(htp_ext_er_session_class cls) const;
    bool     valid_tier(htp_ext_er_kv_tier tier) const;
    uint64_t session_footprint(const session_entry & s) const;
    uint64_t node_cap(int32_t node_id) const;
    int32_t  find_best_enpu(uint64_t needed_bytes, int32_t exclude_node) const;
    session_entry *       find_session(uint32_t session_id);
    const session_entry * find_session(uint32_t session_id) const;

    htp_ext_er_config          cfg_;
    std::vector<bool>          enpu_online_;
    std::vector<session_entry> sessions_;
    double                     skin_temp_c_    = 34.0;
    bool                       aer_pending_    = false;
    htp_ext_er_stats           stats_;
};

// ============================================================================
// Phase 31: Multi-Session Speculative Eagle-3/MTP Tree Batch Verifier &
//           Dynamic Draft-Depth mJ/token Governor (SoC + Discrete eNPUs)
// ============================================================================

enum class htp_ext_st_session_class : uint32_t {
    VOICE_RT    = 0,
    INTERACTIVE = 1,
    BACKGROUND  = 2,
    COUNT       = 3,
};

enum class htp_ext_st_wire_codec : uint32_t {
    FP16   = 0,
    Q8     = 1,
    W158A4 = 2,
    COUNT  = 3,
};

enum class htp_ext_st_verify_target : uint32_t {
    NONE         = 0,
    ENPU_BATCH   = 1,
    SOC_FALLBACK = 2,
    VOICE_BYPASS = 3,
};

struct htp_ext_st_config {
    uint32_t n_enpus                        = 2u;
    uint32_t max_draft_depth                = 6u;
    uint32_t max_tree_width                 = 4u;
    uint32_t max_verify_batch_tokens        = 64u;
    uint64_t soc_vmem_ceiling_bytes         = 3865470566ULL; // 3.60 GiB hard CDSP cap
    double   min_alpha_spec                 = 0.35;
    double   ewma_decay                     = 0.30;
    double   pcie_bw_gbps                   = 14.0;
    double   pcie_link_power_w              = 0.45;
    double   soc_ar_mj_per_tok              = 182.0;
    double   soc_draft_mj_per_tok           = 12.0;
    double   enpu_verify_base_mj            = 165.0;
    double   enpu_verify_per_tok_mj         = 10.0;
    double   soc_fallback_verify_per_tok_mj = 135.0;
    double   skin_warn_c                    = 40.0;
    double   skin_limit_c                   = 42.0;
    double   soc_budget_busy_w              = 0.8;
    double   soc_budget_quiet_w             = 2.2;
};

struct htp_ext_st_session_desc {
    uint32_t                 session_id           = 0u;
    htp_ext_st_session_class cls                  = htp_ext_st_session_class::INTERACTIVE;
    htp_ext_st_wire_codec    wire_codec           = htp_ext_st_wire_codec::Q8;
    uint64_t                 soc_resident_bytes   = 0u;
    uint32_t                 hidden_bytes_per_tok = 4096u;
    double                   initial_alpha        = 0.72;
    uint32_t                 preferred_depth      = 4u;
    uint32_t                 preferred_width      = 2u;
};

struct htp_ext_st_session_plan {
    uint32_t                 session_id              = 0u;
    htp_ext_st_session_class cls                     = htp_ext_st_session_class::INTERACTIVE;
    htp_ext_st_verify_target target                  = htp_ext_st_verify_target::NONE;
    int32_t                  enpu_idx                = -1;
    uint32_t                 draft_depth             = 0u;
    uint32_t                 tree_width              = 1u;
    uint32_t                 tree_tokens             = 1u;
    double                   expected_accepted       = 1.0;
    double                   wire_bytes              = 0.0;
    double                   eff_mj_per_tok          = 0.0;
    bool                     spec_disabled_low_alpha = false;
    bool                     spec_clamped_thermal    = false;
};

struct htp_ext_st_schedule_result {
    bool     ok                      = false;
    bool     aer_soc_fallback        = false;
    bool     thermal_throttled       = false;
    uint32_t n_voice_bypass          = 0u;
    uint32_t n_enpu_batched          = 0u;
    uint32_t n_soc_fallback          = 0u;
    uint32_t total_verify_tokens     = 0u;
    double   total_expected_accepted = 0.0;
    double   total_step_mj           = 0.0;
    double   avg_eff_mj_per_tok      = 0.0;
    double   ar_baseline_mj_per_tok  = 0.0;
    double   mj_savings_pct          = 0.0;
    uint64_t soc_vmem_bytes          = 0u;
    std::vector<htp_ext_st_session_plan> plans;
};

struct htp_ext_st_stats {
    uint64_t n_schedules               = 0u;
    uint64_t n_voice_bypasses          = 0u;
    uint64_t n_spec_disabled_low_alpha = 0u;
    uint64_t n_thermal_clamps          = 0u;
    uint64_t n_aer_fallbacks           = 0u;
    uint64_t n_feedback_updates        = 0u;
    uint64_t n_invalid_rejects         = 0u;
    uint64_t peak_soc_vmem_bytes       = 0u;
    double   total_energy_mj           = 0.0;
    double   total_accepted_tokens     = 0.0;
};

class htp_ext_spec_tree_batch_sched {
public:
    static constexpr uint64_t SOC_HARD_CEILING_BYTES = 3865470566ULL; // 3.60 GiB CDSP limit
    static constexpr uint32_t MAX_DRAFT_DEPTH_LIMIT  = 8u;
    static constexpr uint32_t MAX_TREE_WIDTH_LIMIT   = 8u;

    explicit htp_ext_spec_tree_batch_sched(const htp_ext_st_config & cfg = htp_ext_st_config{});

    static double wire_ratio(htp_ext_st_wire_codec codec);
    static double expected_accepted_tokens(double alpha, uint32_t depth, uint32_t width);

    bool                       set_device_state(double skin_temp_c, double soc_power_budget_w);
    bool                       set_enpu_health(uint32_t enpu_idx, bool online);
    bool                       admit_session(const htp_ext_st_session_desc & desc);
    bool                       record_verify_feedback(uint32_t session_id, uint32_t drafted_tokens, uint32_t accepted_tokens);
    bool                       release_session(uint32_t session_id);
    htp_ext_st_schedule_result schedule_step();

    uint32_t                 healthy_enpu_count() const;
    double                   session_alpha(uint32_t session_id) const;
    bool                     session_active(uint32_t session_id) const;
    uint64_t                 soc_vmem_used_bytes() const;
    const htp_ext_st_stats & stats() const { return stats_; }
    void                     reset();

private:
    struct session_entry {
        htp_ext_st_session_desc desc;
        double                  alpha_ewma = 0.72;
        bool                    active     = true;
    };

    bool                  valid_cfg(const htp_ext_st_config & c) const;
    bool                  valid_cls(htp_ext_st_session_class cls) const;
    bool                  valid_codec(htp_ext_st_wire_codec codec) const;
    session_entry *       find_session(uint32_t session_id);
    const session_entry * find_session(uint32_t session_id) const;

    htp_ext_st_config          cfg_;
    std::vector<bool>          enpu_online_;
    std::vector<session_entry> sessions_;
    double                     skin_temp_c_        = 34.0;
    double                     soc_power_budget_w_ = 2.2;
    uint32_t                   rr_cursor_          = 0u;
    htp_ext_st_stats           stats_;
};

// ============================================================================
// Phase 32: Joint SoC + Discrete eNPU Phase-Aware DVFS, Rail-Cap & mJ/token Coordinator
// ============================================================================

enum class htp_ext_dvfs_phase : uint32_t {
    PREFILL  = 0,
    DECODE   = 1,
    VOICE_RT = 2,
    IDLE     = 3,
    COUNT    = 4,
};

enum class htp_ext_dvfs_profile : uint32_t {
    BURST     = 0,
    ADAPTIVE  = 1,
    CAPPED    = 2,
    LOW_POWER = 3,
    PACED     = 4,
    COUNT     = 5,
};

enum class htp_ext_dvfs_target : uint32_t {
    SOC_ONLY     = 0,
    ENPU_OFFLOAD = 1,
    HYBRID_SPLIT = 2,
    IDLE_PARK    = 3,
    COUNT        = 4,
};

struct htp_ext_dvfs_config {
    uint32_t n_enpus                     = 2u;
    uint64_t soc_vmem_ceiling_bytes      = 3865470566ULL; // 3.60 GiB hard CDSP cap
    double   total_device_budget_w       = 3.3;
    double   soc_rail_quiet_w            = 2.2;
    double   soc_rail_busy_w             = 0.8;
    double   enpu_tdp_w                  = 8.0;
    double   pcie_link_active_w          = 0.45;
    double   pcie_link_l1_w              = 0.04;
    double   skin_warn_c                 = 40.0;
    double   skin_limit_c                = 42.0;
    double   voice_rt_sla_ms             = 15.0;
    double   soc_burst_power_w           = 5.4;
    double   soc_adaptive_power_w        = 3.1;
    double   soc_capped_power_w          = 2.1;
    double   soc_low_power_w             = 1.15;
    double   soc_paced_power_w           = 0.72;
    double   soc_burst_tps               = 29.0;
    double   soc_adaptive_tps            = 26.5;
    double   soc_capped_tps              = 21.0;
    double   soc_low_power_tps           = 15.0;
    double   soc_paced_tps               = 9.5;
    double   hmx_gate_power_save_w       = 0.32;
    double   infra_decouple_power_save_w = 0.24;
    double   soc_host_park_power_w       = 0.28;
    double   soc_idle_park_power_w       = 0.14;
    double   soc_prefill_tps             = 950.0;
    double   enpu_prefill_tps            = 4800.0;
    double   enpu_prefill_power_w        = 6.2;
    double   enpu_decode_p1_tps          = 48.0;
    double   enpu_decode_p1_power_w      = 3.4;
    double   enpu_decode_p2_tps          = 30.0;
    double   enpu_decode_p2_power_w      = 1.85;
    double   soc_voice_latency_ms        = 8.5;
    double   soc_voice_power_w           = 0.55;
};

struct htp_ext_dvfs_request {
    htp_ext_dvfs_phase phase          = htp_ext_dvfs_phase::DECODE;
    uint64_t           model_bytes    = 0u;
    uint32_t           batch_tokens   = 1u;
    uint32_t           kv_context_len = 2048u;
    double             min_tps_target = 0.0;
    bool               uses_hmx       = false;
};

struct htp_ext_dvfs_decision {
    bool                 ok                        = false;
    htp_ext_dvfs_phase   phase                     = htp_ext_dvfs_phase::IDLE;
    htp_ext_dvfs_target  target                    = htp_ext_dvfs_target::IDLE_PARK;
    htp_ext_dvfs_profile soc_profile               = htp_ext_dvfs_profile::PACED;
    int32_t              enpu_idx                  = -1;
    uint32_t             enpu_pstate               = 3u; // 0=P0 peak, 1=P1 bal, 2=P2 lp, 3=P3 park
    bool                 hmx_rail_gated            = true;
    bool                 infra_bus_decoupled       = true;
    bool                 pcie_aspm_l1              = true;
    bool                 thermal_derated           = false;
    bool                 aer_soc_fallback          = false;
    bool                 vmem_enpu_forced          = false;
    double               soc_power_w               = 0.0;
    double               enpu_power_w              = 0.0;
    double               pcie_power_w              = 0.0;
    double               total_power_w             = 0.0;
    double               est_tps                   = 0.0;
    double               est_latency_ms            = 0.0;
    double               est_mj_per_tok            = 0.0;
    double               uncapped_burst_mj_per_tok = 0.0;
    double               mj_savings_pct            = 0.0;
};

struct htp_ext_dvfs_stats {
    uint64_t n_decisions          = 0u;
    uint64_t n_soc_only           = 0u;
    uint64_t n_enpu_offloads      = 0u;
    uint64_t n_idle_parks         = 0u;
    uint64_t n_voice_sla_met      = 0u;
    uint64_t n_hmx_gated          = 0u;
    uint64_t n_infra_decoupled    = 0u;
    uint64_t n_thermal_derates    = 0u;
    uint64_t n_aer_fallbacks      = 0u;
    uint64_t n_vmem_rejects       = 0u;
    uint64_t n_invalid_rejects    = 0u;
    double   sum_decode_mj        = 0.0;
    uint64_t n_decode_decisions   = 0u;
};

class htp_ext_enpu_dvfs_power_cap_coord {
public:
    static constexpr uint64_t SOC_HARD_CEILING_BYTES = 3865470566ULL; // 3.60 GiB CDSP cap

    explicit htp_ext_enpu_dvfs_power_cap_coord(const htp_ext_dvfs_config & cfg = htp_ext_dvfs_config{});

    bool                  set_device_state(double skin_temp_c, double soc_rail_budget_w);
    bool                  set_enpu_health(uint32_t enpu_idx, bool online);
    htp_ext_dvfs_decision plan_phase(const htp_ext_dvfs_request & req);

    uint32_t                   healthy_enpu_count() const;
    double                     skin_temp_c() const { return skin_temp_c_; }
    double                     soc_rail_budget_w() const { return soc_rail_budget_w_; }
    const htp_ext_dvfs_stats & stats() const { return stats_; }
    void                       reset();

private:
    bool    valid_cfg(const htp_ext_dvfs_config & c) const;
    bool    valid_phase(htp_ext_dvfs_phase p) const;
    int32_t pick_online_enpu();
    void    soc_profile_metrics(htp_ext_dvfs_profile prof, bool gate_hmx, bool decouple_infra, double & out_power_w, double & out_tps) const;

    htp_ext_dvfs_config cfg_;
    std::vector<bool>   enpu_online_;
    double              skin_temp_c_       = 34.0;
    double              soc_rail_budget_w_ = 2.2;
    uint32_t            rr_cursor_         = 0u;
    htp_ext_dvfs_stats  stats_;
};
