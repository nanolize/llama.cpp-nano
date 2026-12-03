#pragma once

#include "llama.h"

#include <vector>

struct llama_vocab;
struct llama_grammar;

struct llama_sampler_chain {
    llama_sampler_chain_params params;

    bool is_init = false; // set by backend_init

    uint32_t n_nodes = 0; // graph nodes the backend part of the chain needs

    struct info {
        bool is_backend;

        llama_sampler * ptr;
    };

    std::vector<info> samplers;

    std::vector<llama_token_data> cur; // candidates buffer of llama_sampler_sample

    mutable int64_t t_sample_us;

    mutable int32_t n_sample;
};

uint32_t llama_sampler_backend_n_nodes(const llama_sampler * sampler);

// to call before the outputs of a decode are sampled on the backend
void llama_sampler_backend_begin(llama_sampler * sampler);

struct llama_sampler * llama_sampler_init_dry_testing(
        float   dry_multiplier,
        float   dry_base,
        int32_t dry_allowed_length,
        int32_t dry_penalty_last_n,
        const std::vector<std::vector<llama_token>> & seq_breakers);
