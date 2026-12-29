#pragma once

#include "lm.h"

#include <vector>

struct lm_vocab;
struct lm_grammar;

// sampler chain

struct lm_sampler_chain {
    lm_sampler_chain_params params;

    // has .backend_init() been called?
    bool is_init = false;

    uint32_t n_nodes = 0;

    struct info {
        bool is_backend;

        lm_sampler * ptr;
    };

    std::vector<info> samplers;

    // pre-allocated buffer for lm_sampler_sample to avoid repeated allocations
    std::vector<lm_token_data> cur;

    // timing

    mutable int64_t t_sample_us;

    mutable int32_t n_sample;
};

uint32_t lm_sampler_backend_n_nodes(const lm_sampler * sampler);
void lm_sampler_backend_begin(lm_sampler * sampler);

struct lm_sampler * lm_sampler_init_dry_testing(
        float   dry_multiplier,
        float   dry_base,
        int32_t dry_allowed_length,
        int32_t dry_penalty_last_n,
        const std::vector<std::vector<lm_token>> & seq_breakers);
