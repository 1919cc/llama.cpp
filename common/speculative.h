#pragma once

#include "llama.h"
#include "common.h"

struct common_speculative;

// comma separated list the provided types
std::string common_speculative_type_name_str(const std::vector<enum common_speculative_type> & types);

// comma separated list of all types
const char * common_speculative_all_types_str();

// parse user provided types
std::vector<enum common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names);

// infer the spec types from the GGUF metadata of a draft model; empty if unknown
std::vector<enum common_speculative_type> common_speculative_types_from_gguf(const std::string & path);

// convert string to type
enum common_speculative_type common_speculative_type_from_name(const std::string & name);

// convert type to string
std::string common_speculative_type_to_str(enum common_speculative_type type);

// return the max number of draft tokens based on the speculative parameters
int32_t common_speculative_n_max(const common_params_speculative * spec);

// return the max number of draft tokens from the initialized implementations
int32_t common_speculative_n_max(const common_speculative * spec);

// validate and resolve the unconditional synthetic acceptance rates
std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max);

// return the conditional synthetic acceptance probabilities
const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec);

common_params common_base_params_to_speculative(const common_params & params);

struct common_speculative_output_limits {
    int32_t total;
    int32_t per_seq;
};

// return the output limits needed for speculative decoding
common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft);

// return true if the target and draft models have compatible vocabs
bool common_speculative_are_compatible(const llama_model * model_tgt, const llama_model * model_dft);

common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq);

void common_speculative_free(common_speculative * spec);

// picks the draft length with the most expected tokens per second, from the measured rounds
// a round = draft, verify and sample, shared by all the sequences that draft in it; a draft length of 0 = no draft
// the sequences of a round get the same length: one sequence cannot see what a longer draft costs the others
struct common_speculative_len_ctl {
    common_speculative_len_ctl(int32_t n_seq, int32_t n_min, int32_t n_max);

    // the draft length of the next round of these sequences, at most n_limit
    int32_t pick(const std::vector<llama_seq_id> & seqs, int32_t n_limit);

    // n_acc of n_draft tokens of a sequence were accepted
    void observe_acc(llama_seq_id seq_id, int32_t n_draft, int32_t n_acc);

    // a round of n_par sequences took t_us, ignored if the round before had another shape (it builds new graphs)
    void observe_time(int32_t n_par, int32_t n_draft, double t_us);

    // expected tokens of a sequence in a round, with the token sampled by the target
    double n_gain(llama_seq_id seq_id, int32_t n_draft) const;

    // expected time of a round of n_par sequences, between the measured lengths it is interpolated
    double t_round(int32_t n_par, int32_t n_draft) const;

private:
    struct arm {
        int32_t n_draft;
        int32_t n_obs = 0;
        double  t_us  = 0.0;
    };

    // acceptance of each position of the draft, given that the ones before are accepted
    struct acceptance {
        std::vector<double>  p;
        std::vector<int32_t> n_obs;
    };

    std::vector<std::vector<arm>> arms; // [n_par - 1] the allowed draft lengths, ascending
    std::vector<acceptance>       acc;  // [n_seq]

    int32_t n_best    = -1; // the best length
    int32_t n_last    = -1; // the last picked length, the best one or a probe
    int32_t n_rounds  = 0;  // rounds since the last probe
    int32_t n_probe   = 0;  // rounds between two probes
    int32_t n_probing = 0;  // rounds left of the current probe

    // shape of the last round given to observe_time
    int32_t n_par_obs   = 0;
    int32_t n_draft_obs = 0;
};

struct common_speculative_draft_params {
    // this flag is used to chain the drafts through all the available implementations
    // after the first successful draft from an implementation, we set it
    //   to false to prevent further drafts for that sequence
    // at the end of the draft() call, all drafting flags will be reset to false
    bool drafting = false;

    // overrides individual configurations (-1 disabled)
    // can be used to constraint the max draft based on the remaining context size
    int32_t n_max = -1;

    llama_pos   pos0;
    llama_token id_last;

    // TODO: remove in the future by keeping track of the prompt from the _begin() call and the consecutive accept calls
    const llama_tokens * prompt;

    // the generated draft from the last _draft() call
    llama_tokens * result;

    // candidate distribution per drafted token; set it to make draft-simple, draft-mtp and draft-dflash2 sample
    std::vector<std::vector<llama_token_data>> * result_q = nullptr;

    // the target's temp and seed, read only when the drafter samples probabilistically
    float    temp = 1.0f;
    uint32_t seed = LLAMA_DEFAULT_SEED;
};

common_speculative_draft_params & common_speculative_get_draft_params(common_speculative * spec, llama_seq_id seq_id);

// optionally call once at the beginning of a new generation
void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt);

// process the batch and update the internal state of the speculative context
bool common_speculative_process(common_speculative * spec, const common_batch & batch);

// generate drafts for the sequences specified with `common_speculative_get_draft_params`
void common_speculative_draft(common_speculative * spec);

// informs the speculative context that n_accepted tokens were accepted by the target model
void common_speculative_accept(common_speculative * spec, llama_seq_id, uint16_t n_accepted);

// (optional) get/set internal state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data);
void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data);

// print statistics about the speculative decoding
void common_speculative_print_stats(const common_speculative * spec);

struct common_speculative_deleter {
    void operator()(common_speculative * s) { common_speculative_free(s); }
};

typedef std::unique_ptr<common_speculative, common_speculative_deleter> common_speculative_ptr;

struct common_speculative_init_result {
    common_speculative_init_result(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
    ~common_speculative_init_result();

    llama_model   * model();
    llama_context * context();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using common_speculative_init_result_ptr = std::unique_ptr<common_speculative_init_result>;

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
