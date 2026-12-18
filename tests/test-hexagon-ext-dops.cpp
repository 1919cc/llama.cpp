#include "htp-ext-dops.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace htp_ext_dops;

static std::vector<dops_op_desc> build_inkling_26b_ptq1_0_graph(uint32_t n_tokens, uint32_t kv_len) {
    // 26B Inkling-2-Mini-PTQ1_0 (~5.85 GiB across 32 MoE+Attention layers, exceeds 3.6 GiB SoC CDSP cap)
    std::vector<dops_op_desc> ops;
    const uint32_t n_layers = 32;
    for (uint32_t l = 0; l < n_layers; ++l) {
        dops_op_desc norm;
        norm.layer_id         = l;
        norm.kind             = dops_op_kind::NORM_ROPE;
        norm.m_rows           = 2304;
        norm.k_cols           = 2304;
        norm.n_tokens         = n_tokens;
        norm.raw_weight_bytes = 2304ull * 4;
        ops.push_back(norm);

        dops_op_desc qkv;
        qkv.layer_id         = l;
        qkv.kind             = dops_op_kind::MATMUL_DENSE;
        qkv.m_rows           = 4608;
        qkv.k_cols           = 2304;
        qkv.n_tokens         = n_tokens;
        qkv.raw_weight_bytes = 24ull * 1024 * 1024;
        qkv.bits_per_weight  = 1.75;
        qkv.zero_density     = 0.55;
        qkv.is_ternary       = true;
        ops.push_back(qkv);

        dops_op_desc attn;
        attn.layer_id         = l;
        attn.kind             = dops_op_kind::FLASH_ATTN;
        attn.m_rows           = 2304;
        attn.k_cols           = 2304;
        attn.n_tokens         = n_tokens;
        attn.kv_len           = kv_len;
        attn.raw_weight_bytes = 0;
        ops.push_back(attn);

        dops_op_desc moe;
        moe.layer_id         = l;
        moe.kind             = dops_op_kind::MATMUL_MOE;
        moe.m_rows           = 16384;
        moe.k_cols           = 2304;
        moe.n_tokens         = n_tokens;
        moe.raw_weight_bytes = 160ull * 1024 * 1024; // ~5.12 GiB MoE pool across 32 layers
        moe.bits_per_weight  = 1.75;
        moe.zero_density     = 0.58;
        moe.is_ternary       = true;
        ops.push_back(moe);
    }
    return ops;
}

int main() {
    int passed = 0;
    int fails  = 0;

    // Suite 1: Bifocal prefill vs decode layout & device affinity
    {
        dops_hw_profile hw;
        bifocal_scheduler sched(hw);

        dops_op_desc op;
        op.kind             = dops_op_kind::MATMUL_DENSE;
        op.m_rows           = 8192;
        op.k_cols           = 4096;
        op.bits_per_weight  = 1.75;
        op.zero_density     = 0.58;
        op.is_ternary       = true;
        op.raw_weight_bytes = 8192ull * 4096ull * 28ull / 128ull; // PTQ1_0 exact

        dops_layout_decision pre_lay = arbitrate_weight_layout(op, dops_device::EXT_NPU, dops_stage::PREFILL, hw.enpu_vram_cap_bytes);
        dops_layout_decision dec_lay = arbitrate_weight_layout(op, dops_device::EXT_NPU, dops_stage::DECODE,  hw.enpu_vram_cap_bytes);

        // Small single-token norm stays on SoC (zero PCIe RTT); large prefill matmul prefers eNPU HMX
        op.n_tokens = 512;
        auto pre_plan = sched.schedule({ op }, dops_stage::PREFILL, dops_device::SOC_HTP0);

        dops_op_desc tiny;
        tiny.kind     = dops_op_kind::NORM_ROPE;
        tiny.m_rows   = 2304;
        tiny.k_cols   = 2304;
        tiny.n_tokens = 1;
        auto dec_tiny = sched.schedule({ tiny }, dops_stage::DECODE, dops_device::SOC_HTP0);

        const bool ok = (pre_lay.layout == dops_weight_layout::HMX_W8A8)
                     && (dec_lay.layout == dops_weight_layout::BITCOS_BITMAP)
                     && (dec_lay.resident_bytes < pre_lay.resident_bytes)
                     && (pre_plan.ops[0].device == dops_device::EXT_NPU)
                     && (dec_tiny.ops[0].device == dops_device::SOC_HTP0);

        std::printf("[Suite 1] Bifocal layouts: prefill=%u (%llu B) decode=%u (%llu B) | pp512_dev=%u tiny_dev=%u\n",
                    (unsigned) pre_lay.layout, (unsigned long long) pre_lay.resident_bytes,
                    (unsigned) dec_lay.layout, (unsigned long long) dec_lay.resident_bytes,
                    (unsigned) pre_plan.ops[0].device, (unsigned) dec_tiny.ops[0].device);
        if (ok) passed++; else fails++;
    }

    // Suite 2: Weight Layout Arbiter & 3.8 GB CDSP vmem safety on 26B Inkling-2-Mini-PTQ1_0 (5.85 GiB)
    {
        dops_hw_profile hw;
        bifocal_scheduler sched(hw);
        auto graph = build_inkling_26b_ptq1_0_graph(512, 4096);

        auto soc_only = sched.schedule_fixed_device(graph, dops_stage::PREFILL, dops_device::SOC_HTP0);
        auto dops     = sched.schedule(graph, dops_stage::PREFILL, dops_device::SOC_HTP0);
        const double speedup = soc_only.total_latency_us / dops.total_latency_us;

        const bool ok = dops.vmem_safe
                     && (dops.soc_vmem_used_bytes <= hw.soc_vmem_cap_bytes)
                     && (dops.enpu_vram_used_bytes <= hw.enpu_vram_cap_bytes)
                     && (soc_only.count_cpu > 0) // SoC-only overflows 3.6 GiB cap onto CPU
                     && (dops.count_cpu == 0)    // DOPS places overflow cleanly onto 64-bit eNPU VRAM
                     && (speedup > 2.5);

        std::printf("[Suite 2] Inkling-26B PTQ1_0 pp512: soc+cpu=%.2f ms (cpu_ops=%u) -> dops=%.2f ms (%.2fx, soc=%.2f GiB, enpu=%.2f GiB, switches=%u)\n",
                    soc_only.total_latency_us * 1e-3, soc_only.count_cpu,
                    dops.total_latency_us * 1e-3, speedup,
                    dops.soc_vmem_used_bytes / (1024.0 * 1024.0 * 1024.0),
                    dops.enpu_vram_used_bytes / (1024.0 * 1024.0 * 1024.0),
                    dops.device_switches);
        if (ok) passed++; else fails++;
    }

    // Suite 3: Decode stage (n_tokens=1, kv=8192) latency, energy & hysteresis stability
    {
        dops_hw_profile hw;
        bifocal_scheduler sched(hw);
        auto graph = build_inkling_26b_ptq1_0_graph(1, 8192);

        auto soc_only = sched.schedule_fixed_device(graph, dops_stage::DECODE, dops_device::SOC_HTP0);
        auto dops     = sched.schedule(graph, dops_stage::DECODE, dops_device::SOC_HTP0);
        const double speedup = soc_only.total_latency_us / dops.total_latency_us;

        const bool ok = dops.vmem_safe
                     && (speedup > 1.8)
                     && (dops.device_switches <= 6) // hysteresis avoids per-layer ping-pong
                     && (dops.total_transfer_us < dops.total_latency_us * 0.05);

        std::printf("[Suite 3] Inkling-26B PTQ1_0 tg1@8K: soc+cpu=%.2f ms -> dops=%.2f ms (%.2fx, xfer=%.3f ms, switches=%u, energy=%.2f mJ)\n",
                    soc_only.total_latency_us * 1e-3, dops.total_latency_us * 1e-3,
                    speedup, dops.total_transfer_us * 1e-3, dops.device_switches, dops.total_energy_mj);
        if (ok) passed++; else fails++;
    }

    // Suite 4: Dynamic thermal throttling & PCIe Gen3 x1 link-degradation re-planning
    {
        dops_hw_profile hw;
        auto graph = build_inkling_26b_ptq1_0_graph(1, 2048);

        // Simulate severe eNPU thermal throttle (0.25x) + degraded PCIe link (1.5 GB/s, 150 us RTT)
        hw.enpu_thermal_scale = 0.25;
        hw.enpu_mem_bw_gbs    = 45.0;
        hw.pcie_bw_gbs        = 1.5;
        hw.pcie_rtt_us        = 150.0;
        bifocal_scheduler degraded(hw);
        auto deg_plan = degraded.schedule(graph, dops_stage::DECODE, dops_device::SOC_HTP0);

        // Normal healthy eNPU profile
        dops_hw_profile hw_ok;
        bifocal_scheduler healthy(hw_ok);
        auto ok_plan = healthy.schedule(graph, dops_stage::DECODE, dops_device::SOC_HTP0);

        // Under degraded eNPU + slow PCIe, scheduler must shift more layers back onto SoC HTP0
        const bool ok = deg_plan.vmem_safe
                     && (deg_plan.count_soc > ok_plan.count_soc)
                     && (deg_plan.soc_vmem_used_bytes <= hw.soc_vmem_cap_bytes);

        std::printf("[Suite 4] Thermal/PCIe fallback: healthy(soc=%u, enpu=%u) -> degraded(soc=%u, enpu=%u, vmem_safe=%d)\n",
                    ok_plan.count_soc, ok_plan.count_enpu,
                    deg_plan.count_soc, deg_plan.count_enpu, (int) deg_plan.vmem_safe);
        if (ok) passed++; else fails++;
    }

    std::printf("EXT_NPU_DOPS_SUITES_PASSED=%d/4 FAILS=%d\n", passed, fails);
    return fails ? 1 : 0;
}
