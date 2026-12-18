#pragma once

// Phase 12 External NPU: DOPS (MICRO 2026, arXiv:2607.25498) inspired
// Bifocal Heterogeneous Operator Scheduler and Weight Layout Arbiter.
//
// Coordinates dynamic operator placement and weight layout selection across:
//   - On-SoC Hexagon HTP0 (32-bit CDSP 3.8 GB vmem cap, 12 MB VTCM, HMX/HVX)
//   - Discrete PCIe/MHI External Hexagon NPU (64-bit LPDDR5X/HBC VRAM > 3.8 GB)
//   - ARMv8.7 i8mm CPU (shared LPDDR5X, zero PCIe RTT, narrow/overflow ops)
//
// Header-only C++17 module with zero dependency on on-SoC HTP0 fast path.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace htp_ext_dops {

enum class dops_device : uint8_t {
    SOC_HTP0 = 0, // On-SoC Hexagon v85/v81 CDSP (<= 3.8 GB vmem)
    EXT_NPU  = 1, // Discrete PCIe/MHI Hexagon NPU (64-bit VRAM)
    ARM_CPU  = 2, // ARMv8.7 NEON/dotprod/i8mm CPU
};

enum class dops_stage : uint8_t {
    PREFILL = 0, // Compute/HMX-bound prompt ingestion (n_tokens >= 16)
    DECODE  = 1, // Bandwidth-bound autoregressive or MTP decode (n_tokens = 1..8)
};

enum class dops_op_kind : uint8_t {
    MATMUL_DENSE  = 0,
    MATMUL_MOE    = 1,
    FLASH_ATTN    = 2,
    LINEAR_ATTN   = 3, // Gated Delta Net / SSM
    NORM_ROPE     = 4,
    LM_HEAD       = 5,
};

enum class dops_weight_layout : uint8_t {
    HMX_W8A8       = 0, // Best prefill HMX throughput, highest repacked footprint
    HMX_F16        = 1, // High-precision FP16 HMX tiles
    HVX_PACKED_1D  = 2, // 1152 B 1D packed DMA tiles (Q2_0/PTQ1_0/Q1_0)
    TERNARY_1P6B   = 3, // Compact 1.6-bit 5-trit/byte TENET layout
    BITCOS_BITMAP  = 4, // Sub-1.58-bit bitmap+sign sparse ternary layout
    ARM_I8MM_8X8   = 5, // ARMv8.7 smmla/sdot 8x8 repacked CPU tiles
};

struct dops_hw_profile {
    // On-SoC Hexagon HTP0 (defaults modeled on SM8975 v85)
    double   soc_hmx_tflops       = 48.0;   // effective INT8/FP16 HMX TFLOPS
    double   soc_hvx_tflops       = 6.0;    // effective HVX vector TFLOPS
    double   soc_mem_bw_gbs       = 76.0;   // shared LPDDR5X bandwidth (GB/s)
    uint64_t soc_vmem_cap_bytes   = 3600ull * 1024ull * 1024ull; // safe ceiling below 3.8 GB CDSP limit
    double   soc_power_w          = 5.5;
    double   soc_thermal_scale    = 1.0;    // 0.3..1.0 live DCVS throttle factor

    // Discrete PCIe/MHI External NPU (e.g. PCIe Gen4/5 x4 + 16-24 GB LPDDR5X/HBC)
    double   enpu_hmx_tflops      = 120.0;
    double   enpu_hvx_tflops      = 14.0;
    double   enpu_mem_bw_gbs      = 180.0;
    uint64_t enpu_vram_cap_bytes  = 16ull * 1024ull * 1024ull * 1024ull;
    double   enpu_power_w         = 14.0;
    double   enpu_thermal_scale   = 1.0;

    // PCIe/MHI Host <-> External NPU interconnect
    double   pcie_bw_gbs          = 14.0;   // effective unidirectional PCIe payload GB/s
    double   pcie_rtt_us          = 18.0;   // MHI doorbell + completion round-trip (us)
    double   act_compress_ratio   = 4.0;    // Phase 10 RAC / Phase 11 QJL wire compression
    double   kv_compress_ratio    = 5.5;    // Phase 11 FWHT32 2-bit KV wire compression

    // ARMv8.7 i8mm CPU
    double   cpu_i8mm_tflops      = 2.2;
    double   cpu_mem_bw_gbs       = 64.0;
    double   cpu_power_w          = 6.5;
    double   cpu_thermal_scale    = 1.0;

    // Bifocal switch hysteresis to prevent device oscillation across adjacent layers
    double   switch_hysteresis_us = 25.0;
    double   energy_weight        = 0.10;   // balance latency (1-w) vs energy (w)
};

struct dops_op_desc {
    uint32_t     layer_id        = 0;
    dops_op_kind kind            = dops_op_kind::MATMUL_DENSE;
    uint32_t     m_rows          = 4096;   // output dim / active expert rows
    uint32_t     k_cols          = 4096;   // inner dim
    uint32_t     n_tokens        = 1;      // batch / prompt tokens
    uint32_t     kv_len          = 0;      // cached KV length for attention
    uint64_t     raw_weight_bytes = 0;     // GGUF weight size on disk
    double       bits_per_weight = 1.75;   // e.g. 1.75 PTQ1_0, 2.125 Q2_0, 4.5 Q4_0
    double       zero_density    = 0.0;    // fraction of exact-zero weights (BITCOS)
    bool         is_ternary      = false;
    bool         allows_cpu      = true;
    bool         allows_enpu     = true;
    bool         allows_soc      = true;
};

struct dops_layout_decision {
    dops_weight_layout layout          = dops_weight_layout::HVX_PACKED_1D;
    uint64_t           resident_bytes  = 0;
    double             bw_efficiency   = 1.0;
    double             compute_factor  = 1.0;
};

struct dops_placement {
    dops_device        device          = dops_device::SOC_HTP0;
    dops_layout_decision layout        = {};
    double             compute_us      = 0.0;
    double             transfer_us     = 0.0;
    double             total_us        = 0.0;
    double             energy_mj       = 0.0;
};

struct dops_plan_summary {
    std::vector<dops_placement> ops;
    uint64_t soc_vmem_used_bytes  = 0;
    uint64_t enpu_vram_used_bytes = 0;
    uint64_t cpu_ram_used_bytes   = 0;
    uint32_t count_soc            = 0;
    uint32_t count_enpu           = 0;
    uint32_t count_cpu            = 0;
    uint32_t device_switches      = 0;
    double   total_latency_us     = 0.0;
    double   total_transfer_us    = 0.0;
    double   total_energy_mj      = 0.0;
    bool     vmem_safe            = true;
};

// Weight Layout Arbiter: selects the fastest legal layout under remaining device memory.
inline dops_layout_decision arbitrate_weight_layout(
    const dops_op_desc & op,
    dops_device          dev,
    dops_stage           stage,
    uint64_t             mem_remaining_bytes
) {
    dops_layout_decision dec;
    const uint64_t base_bytes = op.raw_weight_bytes > 0
        ? op.raw_weight_bytes
        : static_cast<uint64_t>(std::ceil(static_cast<double>(op.m_rows) * op.k_cols * op.bits_per_weight / 8.0));

    if (dev == dops_device::ARM_CPU) {
        dec.layout         = dops_weight_layout::ARM_I8MM_8X8;
        dec.resident_bytes = base_bytes;
        dec.bw_efficiency  = op.is_ternary ? 0.88 : 0.85;
        dec.compute_factor = (stage == dops_stage::PREFILL) ? 1.00 : 0.90;
        return dec;
    }

    // Memory expansion ratios relative to raw GGUF weight bytes
    const uint64_t bytes_hmx_w8a8   = static_cast<uint64_t>(base_bytes * (op.is_ternary ? 1.40 : 1.15));
    const uint64_t bytes_hvx_packed = static_cast<uint64_t>(base_bytes * (op.is_ternary ? 1.22 : 1.04));
    const uint64_t bytes_ternary16  = base_bytes;
    const double   bitcos_bpw       = std::max(1.15, 2.0 - op.zero_density + 0.125);
    const double   src_bpw          = std::max(1.0, op.bits_per_weight);
    const uint64_t bytes_bitcos     = op.is_ternary
        ? static_cast<uint64_t>(std::ceil(static_cast<double>(base_bytes) * (bitcos_bpw / src_bpw)))
        : base_bytes;

    // Decode (BW-bound): prefer smallest bandwidth footprint for ternary/2-bit
    if (stage == dops_stage::DECODE) {
        if (op.is_ternary && op.zero_density >= 0.50 && bytes_bitcos <= mem_remaining_bytes) {
            dec.layout         = dops_weight_layout::BITCOS_BITMAP;
            dec.resident_bytes = bytes_bitcos;
            dec.bw_efficiency  = 0.94;
            dec.compute_factor = 0.80;
            return dec;
        }
        if (op.is_ternary && bytes_ternary16 <= mem_remaining_bytes && op.n_tokens <= 4) {
            dec.layout         = dops_weight_layout::TERNARY_1P6B;
            dec.resident_bytes = bytes_ternary16;
            dec.bw_efficiency  = 0.91;
            dec.compute_factor = 0.78;
            return dec;
        }
        if (bytes_hvx_packed <= mem_remaining_bytes) {
            dec.layout         = dops_weight_layout::HVX_PACKED_1D;
            dec.resident_bytes = bytes_hvx_packed;
            dec.bw_efficiency  = 0.89;
            dec.compute_factor = 0.85;
            return dec;
        }
    }

    // Prefill (compute-bound): prefer HMX W8A8 if it fits budget, else downgrade gracefully
    if (op.kind == dops_op_kind::MATMUL_DENSE || op.kind == dops_op_kind::MATMUL_MOE || op.kind == dops_op_kind::LM_HEAD) {
        if (bytes_hmx_w8a8 <= mem_remaining_bytes) {
            dec.layout         = dops_weight_layout::HMX_W8A8;
            dec.resident_bytes = bytes_hmx_w8a8;
            dec.bw_efficiency  = 0.86;
            dec.compute_factor = 1.00;
            return dec;
        }
        if (bytes_hvx_packed <= mem_remaining_bytes) {
            dec.layout         = dops_weight_layout::HVX_PACKED_1D;
            dec.resident_bytes = bytes_hvx_packed;
            dec.bw_efficiency  = 0.89;
            dec.compute_factor = 0.72;
            return dec;
        }
        if (op.is_ternary && op.zero_density >= 0.50 && bytes_bitcos <= mem_remaining_bytes) {
            dec.layout         = dops_weight_layout::BITCOS_BITMAP;
            dec.resident_bytes = bytes_bitcos;
            dec.bw_efficiency  = 0.94;
            dec.compute_factor = 0.65;
            return dec;
        }
        dec.layout         = dops_weight_layout::TERNARY_1P6B;
        dec.resident_bytes = bytes_ternary16;
        dec.bw_efficiency  = 0.91;
        dec.compute_factor = 0.60;
        return dec;
    }

    // Attention / norm / SSM ops use HMX FP16 or HVX
    dec.layout         = (op.kind == dops_op_kind::FLASH_ATTN) ? dops_weight_layout::HMX_F16 : dops_weight_layout::HVX_PACKED_1D;
    dec.resident_bytes = base_bytes;
    dec.bw_efficiency  = 0.88;
    dec.compute_factor = 0.95;
    return dec;
}

// Compute estimated latency (us) and energy (mJ) for one op on candidate device.
inline dops_placement estimate_op_cost(
    const dops_op_desc &    op,
    const dops_hw_profile & hw,
    dops_device             dev,
    dops_device             prev_dev,
    dops_stage              stage,
    uint64_t                mem_remaining_bytes
) {
    dops_placement p;
    p.device = dev;
    p.layout = arbitrate_weight_layout(op, dev, stage, mem_remaining_bytes);

    // Reject if weight footprint exceeds remaining device vmem/VRAM (CPU is host fallback)
    if (dev != dops_device::ARM_CPU && p.layout.resident_bytes > mem_remaining_bytes) {
        p.compute_us  = std::numeric_limits<double>::infinity();
        p.transfer_us = std::numeric_limits<double>::infinity();
        p.total_us    = std::numeric_limits<double>::infinity();
        p.energy_mj   = std::numeric_limits<double>::infinity();
        return p;
    }

    double flops = 0.0;
    double io_bytes = static_cast<double>(p.layout.resident_bytes);
    if (op.kind == dops_op_kind::FLASH_ATTN) {
        const double kv = static_cast<double>(std::max<uint32_t>(op.kv_len, op.n_tokens));
        flops    = 4.0 * op.m_rows * op.n_tokens * kv;
        io_bytes = 2.0 * op.m_rows * kv * 2.0 / std::max(1.0, hw.kv_compress_ratio);
    } else if (op.kind == dops_op_kind::NORM_ROPE) {
        flops    = 8.0 * op.k_cols * op.n_tokens;
        io_bytes = 4.0 * op.k_cols * op.n_tokens;
    } else {
        flops     = 2.0 * static_cast<double>(op.m_rows) * op.k_cols * op.n_tokens;
        io_bytes += 2.0 * (static_cast<double>(op.k_cols) + op.m_rows) * op.n_tokens;
    }

    double peak_tflops = 1.0;
    double mem_bw_gbs  = 1.0;
    double power_w     = 5.0;
    const bool use_hmx = (stage == dops_stage::PREFILL) &&
                         (op.kind == dops_op_kind::MATMUL_DENSE || op.kind == dops_op_kind::MATMUL_MOE ||
                          op.kind == dops_op_kind::FLASH_ATTN   || op.kind == dops_op_kind::LM_HEAD) &&
                         (p.layout.layout == dops_weight_layout::HMX_W8A8 || p.layout.layout == dops_weight_layout::HMX_F16);

    if (dev == dops_device::SOC_HTP0) {
        peak_tflops = (use_hmx ? hw.soc_hmx_tflops : hw.soc_hvx_tflops) * hw.soc_thermal_scale * p.layout.compute_factor;
        mem_bw_gbs  = hw.soc_mem_bw_gbs * p.layout.bw_efficiency;
        power_w     = hw.soc_power_w;
    } else if (dev == dops_device::EXT_NPU) {
        peak_tflops = (use_hmx ? hw.enpu_hmx_tflops : hw.enpu_hvx_tflops) * hw.enpu_thermal_scale * p.layout.compute_factor;
        mem_bw_gbs  = hw.enpu_mem_bw_gbs * p.layout.bw_efficiency;
        power_w     = hw.enpu_power_w;
    } else {
        peak_tflops = hw.cpu_i8mm_tflops * hw.cpu_thermal_scale * p.layout.compute_factor;
        mem_bw_gbs  = hw.cpu_mem_bw_gbs * p.layout.bw_efficiency;
        power_w     = hw.cpu_power_w;
    }

    const double t_comp_us = (flops / (std::max(0.05, peak_tflops) * 1e12)) * 1e6;
    const double t_mem_us  = (io_bytes / (std::max(1.0, mem_bw_gbs) * 1e9)) * 1e6;
    p.compute_us = std::max(t_comp_us, t_mem_us);

    // Interconnect transfer penalty when crossing the PCIe boundary to/from EXT_NPU
    p.transfer_us = 0.0;
    const bool crosses_pcie = (prev_dev == dops_device::EXT_NPU) != (dev == dops_device::EXT_NPU);
    if (crosses_pcie) {
        const double act_bytes_fp16 = static_cast<double>(op.k_cols) * op.n_tokens * 2.0;
        const double wire_bytes     = act_bytes_fp16 / std::max(1.0, hw.act_compress_ratio);
        p.transfer_us = hw.pcie_rtt_us + (wire_bytes / (std::max(0.5, hw.pcie_bw_gbs) * 1e9)) * 1e6;
    }

    p.total_us  = p.compute_us + p.transfer_us;
    p.energy_mj = power_w * (p.total_us * 1e-3); // W * ms == mJ
    return p;
}

class bifocal_scheduler {
public:
    explicit bifocal_scheduler(const dops_hw_profile & hw = {}) : hw_(hw) {}

    void set_profile(const dops_hw_profile & hw) { hw_ = hw; }
    const dops_hw_profile & profile() const { return hw_; }

    // Plan a DAG sequence of ops using bifocal stage-aware DP/greedy with vmem accounting.
    dops_plan_summary schedule(
        const std::vector<dops_op_desc> & ops,
        dops_stage                        stage,
        dops_device                       initial_dev = dops_device::SOC_HTP0
    ) const {
        dops_plan_summary out;
        out.ops.reserve(ops.size());

        uint64_t soc_rem  = hw_.soc_vmem_cap_bytes;
        uint64_t enpu_rem = hw_.enpu_vram_cap_bytes;
        dops_device cur_dev = initial_dev;

        for (const auto & op : ops) {
            dops_placement best;
            best.total_us = std::numeric_limits<double>::infinity();
            double best_score = std::numeric_limits<double>::infinity();

            const dops_device candidates[3] = {
                dops_device::SOC_HTP0,
                dops_device::EXT_NPU,
                dops_device::ARM_CPU,
            };

            for (dops_device dev : candidates) {
                if (dev == dops_device::SOC_HTP0 && !op.allows_soc)  continue;
                if (dev == dops_device::EXT_NPU  && !op.allows_enpu) continue;
                if (dev == dops_device::ARM_CPU  && !op.allows_cpu)  continue;

                const uint64_t rem = (dev == dops_device::SOC_HTP0) ? soc_rem
                                   : (dev == dops_device::EXT_NPU)  ? enpu_rem
                                                                    : UINT64_MAX;

                dops_placement cand = estimate_op_cost(op, hw_, dev, cur_dev, stage, rem);
                if (!std::isfinite(cand.total_us)) {
                    continue;
                }

                // Add hysteresis penalty when switching devices to avoid micro-thrashing
                const double switch_pen = (dev != cur_dev) ? hw_.switch_hysteresis_us : 0.0;
                const double score = (1.0 - hw_.energy_weight) * (cand.total_us + switch_pen)
                                   + hw_.energy_weight * (cand.energy_mj * 25.0);
                if (score < best_score) {
                    best_score = score;
                    best       = cand;
                }
            }

            if (!std::isfinite(best.total_us)) {
                out.vmem_safe = false;
                best = estimate_op_cost(op, hw_, dops_device::ARM_CPU, cur_dev, stage, UINT64_MAX);
            }

            if (best.device != cur_dev) {
                out.device_switches++;
            }
            cur_dev = best.device;

            if (best.device == dops_device::SOC_HTP0) {
                soc_rem -= std::min(soc_rem, best.layout.resident_bytes);
                out.soc_vmem_used_bytes += best.layout.resident_bytes;
                out.count_soc++;
            } else if (best.device == dops_device::EXT_NPU) {
                enpu_rem -= std::min(enpu_rem, best.layout.resident_bytes);
                out.enpu_vram_used_bytes += best.layout.resident_bytes;
                out.count_enpu++;
            } else {
                out.cpu_ram_used_bytes += best.layout.resident_bytes;
                out.count_cpu++;
            }

            out.total_latency_us  += best.total_us;
            out.total_transfer_us += best.transfer_us;
            out.total_energy_mj   += best.energy_mj;
            out.ops.push_back(best);
        }

        if (out.soc_vmem_used_bytes > hw_.soc_vmem_cap_bytes ||
            out.enpu_vram_used_bytes > hw_.enpu_vram_cap_bytes) {
            out.vmem_safe = false;
        }
        return out;
    }

    // Evaluate baseline single-device execution (falls back to ARM CPU once SoC vmem is full).
    dops_plan_summary schedule_fixed_device(
        const std::vector<dops_op_desc> & ops,
        dops_stage                        stage,
        dops_device                       fixed_dev
    ) const {
        std::vector<dops_op_desc> constrained = ops;
        for (auto & op : constrained) {
            op.allows_soc  = (fixed_dev == dops_device::SOC_HTP0);
            op.allows_enpu = (fixed_dev == dops_device::EXT_NPU);
            op.allows_cpu  = true; // host overflow fallback when SoC hits 3.8 GB cap
        }
        return schedule(constrained, stage, fixed_dev);
    }

private:
    dops_hw_profile hw_;
};

} // namespace htp_ext_dops
