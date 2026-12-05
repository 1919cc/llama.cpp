#pragma once

#include "ggml.h"
#include "llama.h"

struct llama_model;

// Hot experts on the accelerator (LLAMA_HOT_EXPERTS_MB=<n>).
//
// Expert ranking sources (combinable):
// 1. Static profile: LLAMA_HOT_EXPERTS_PROFILE=<trace.bin> (from LLAMA_EXPERT_TRACE).
// 2. Small-model context predictor: LLAMA_HOT_EXPERTS_CTX_MODEL=<embd.gguf> +
//    LLAMA_HOT_EXPERTS_PREDICTOR=<model.hep> encodes incoming prompt context with a
//    lightweight CPU embedding model and predicts per-layer hot experts before decode.
// 3. Prefill-observed context fusion: LLAMA_HOT_EXPERTS_PREFILL_WARM=1 fuses empirical
//    prefill routing counts with the predictor prior at the prefill-to-decode boundary.
//
// Prediction only controls placement/prefetch; the exact main router always runs (0 accuracy loss).

// the expert ids of the hot (on the device) and cold (in host memory) part of a layer, from its selected experts
struct llama_hot_experts_ids {
    ggml_tensor * hot  = nullptr; // [n_expert_used, n_tokens] bank slot of each selected expert, -1 if cold
    ggml_tensor * cold = nullptr; // [n_expert_used, n_tokens] the selected expert, -1 if hot
};

// observes an incoming batch before graph compute: runs context predictor on prompts and
// triggers prefill-to-decode bank promotion when transitioning into generation
void llama_hot_experts_observe_batch(const llama_model & model, const llama_token * tokens, int32_t n_tokens);

// splits the selected experts of layer il between its bank and host memory; empty ids if the layer has no hot experts
llama_hot_experts_ids llama_hot_experts_split(ggml_context * ctx, ggml_cgraph * gf, const llama_model & model, int il, ggml_tensor * selected);

// adapts the banks to the conversation (LLAMA_HOT_EXPERTS_PERIOD tokens, LLAMA_HOT_EXPERTS_SWAPS experts per step):
// call between two graph computes, never while one runs
void llama_hot_experts_maintain();

// the bank of the hot experts of the host expert tensor w, nullptr if none
ggml_tensor * llama_hot_experts_bank(const ggml_tensor * w);

// the weight (or input) scale of the bank of w, in bank slot order when it is per expert; nullptr if none
ggml_tensor * llama_hot_experts_bank_scale(const ggml_tensor * w, bool input);

// true if expert of host expert tensor w is currently resident in an accelerator hot-expert bank
bool llama_hot_experts_has(const ggml_tensor * w, int32_t expert);
