#include "small_models.h"

// The runtime's own test knows, for each architecture, the settings that make a valid model and
// how its weights have to be filled. Its entry point becomes a function nobody calls.
#define main static lm_archs_test_main
#include "tests/test-lm-archs.cpp"
#undef main

#include "src/lm-impl.h"
#include "src/lm-model.h"

namespace {

const char * const EXPERT_COUNT_KEY      = "expert_count";
const char * const EXPERT_USED_COUNT_KEY = "expert_used_count";

bool ends_with(const std::string & text, const std::string & ending) {
    return text.size() >= ending.size() && text.compare(text.size() - ending.size(), ending.size(), ending) == 0;
}

bool has_small_model(const llm_arch arch) {
    if (arch == LLM_ARCH_UNKNOWN || !arch_supported(arch)) {
        return false;
    }
    // These work beside a model and are none to load alone.
    return arch != LLM_ARCH_EAGLE3 && arch != LLM_ARCH_DFLASH && arch != LLM_ARCH_GEMMA4_ASSISTANT;
}

// Every count of used experts becomes the count of experts beside it.
void use_all_experts(gguf_context * settings) {
    const int64_t n_keys = gguf_get_n_kv(settings);
    std::vector<std::pair<std::string, uint32_t>> used;
    for (int64_t i = 0; i < n_keys; i++) {
        const std::string key = gguf_get_key(settings, i);
        if (!ends_with(key, EXPERT_USED_COUNT_KEY) || gguf_get_kv_type(settings, i) != GGUF_TYPE_UINT32) {
            continue;
        }
        const std::string count_key = key.substr(0, key.size() - strlen(EXPERT_USED_COUNT_KEY)) + EXPERT_COUNT_KEY;
        const int64_t count_id = gguf_find_key(settings, count_key.c_str());
        if (count_id < 0 || gguf_get_kv_type(settings, count_id) != GGUF_TYPE_UINT32) {
            throw std::runtime_error("no count of experts beside " + key);
        }
        used.emplace_back(key, gguf_get_val_u32(settings, count_id));
    }
    for (const auto & [key, count] : used) {
        gguf_set_val_u32(settings, key.c_str(), count);
    }
}

void set_words(gguf_context * settings, const llm_arch arch, const anet_small_model_words & words) {
    std::vector<float> scores(words.n_tokens, 0.0f);
    const uint32_t n_tokens = (uint32_t) words.n_tokens;
    // Where the embedding is padded past the vocabulary, it stays padded by as much.
    const std::string size_key     = lm_arch_kv_name(arch, LLM_KV_VOCAB_SIZE);
    const std::string unpadded_key = lm_arch_kv_name(arch, LLM_KV_VOCAB_SIZE_UNPADDED);
    const int64_t     unpadded_id  = gguf_find_key(settings, unpadded_key.c_str());
    uint32_t n_padding = 0;
    if (unpadded_id >= 0) {
        n_padding = gguf_get_val_u32(settings, gguf_find_key(settings, size_key.c_str())) - gguf_get_val_u32(settings, unpadded_id);
        gguf_set_val_u32(settings, unpadded_key.c_str(), n_tokens);
    }
    gguf_set_val_u32 (settings, size_key.c_str(), n_tokens + n_padding);
    gguf_set_val_u32 (settings, lm_arch_kv_name(arch, LLM_KV_CONTEXT_LENGTH).c_str(), words.context_length);
    gguf_set_val_str (settings, lm_arch_kv_name(arch, LLM_KV_TOKENIZER_MODEL).c_str(), "llama");
    gguf_set_arr_str (settings, lm_arch_kv_name(arch, LLM_KV_TOKENIZER_LIST).c_str(), (const char **) words.tokens, words.n_tokens);
    gguf_set_arr_data(settings, lm_arch_kv_name(arch, LLM_KV_TOKENIZER_SCORES).c_str(), GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(settings, lm_arch_kv_name(arch, LLM_KV_TOKENIZER_TOKEN_TYPE).c_str(), GGUF_TYPE_INT32, words.token_types, words.n_tokens);
    gguf_set_val_u32 (settings, lm_arch_kv_name(arch, LLM_KV_TOKENIZER_BOS_ID).c_str(), words.bos_token);
    gguf_set_val_u32 (settings, lm_arch_kv_name(arch, LLM_KV_TOKENIZER_EOS_ID).c_str(), words.eos_token);
    gguf_set_val_str (settings, lm_arch_kv_name(arch, LLM_KV_TOKENIZER_CHAT_TEMPLATE).c_str(), words.chat_template);
}

// The runtime's test counts experts for every architecture that could have some, also where none of
// the layers it makes has any. No published file says so.
void drop_unused_expert_counts(gguf_context * settings, const llm_arch arch, const lm_model * model) {
    for (const auto & [name, tensor] : lm_internal_get_tensor_map(model)) {
        if (name.find("_exps.") != std::string::npos || name.find("_chexps.") != std::string::npos) {
            return;
        }
    }
    gguf_remove_key(settings, lm_arch_kv_name(arch, LLM_KV_EXPERT_COUNT).c_str());
    gguf_remove_key(settings, lm_arch_kv_name(arch, LLM_KV_EXPERT_USED_COUNT).c_str());
}

// Fills the pool all weights are cut from. Drawing it takes about as long as the rest of a file, so
// it is kept for the next one of the same seed.
void draw_weights(const uint64_t seed, const float spread) {
    static bool     is_drawn     = false;
    static uint64_t drawn_seed   = 0;
    static float    drawn_spread = 0.0f;
    if (!is_drawn || drawn_seed != seed || drawn_spread != spread) {
        init_normal_pool(seed, spread);
        is_drawn     = true;
        drawn_seed   = seed;
        drawn_spread = spread;
    }
}

// A tensor as published files hold it. They keep the norms of Qwen4's embeddings for each layer as
// one row, which no quantization packs; the runtime lays it out as a table when it loads them.
anet_tensor as_published(const std::string & name, const anet_tensor * tensor) {
    anet_tensor published = *tensor;
    if (name.find(".ple_norm_") != std::string::npos) {
        published.ne[0] = anet_nelements(tensor);
        published.ne[1] = published.ne[2] = published.ne[3] = 1;
        published.nb[1] = published.nb[2] = published.nb[3] = anet_nbytes(tensor);
    }
    return published;
}

// The settings and every tensor the runtime made of them, as one file.
void write_file(const gguf_context * settings, const lm_model * model, const char * path) {
    gguf_context_ptr file(gguf_init_empty());
    gguf_set_kv(file.get(), settings);
    for (const auto & [name, tensor] : lm_internal_get_tensor_map(model)) {
        if (gguf_find_tensor(file.get(), name.c_str()) < 0) {
            const anet_tensor published = as_published(name, tensor);
            gguf_add_tensor(file.get(), &published);
        }
    }
    if (!gguf_write_to_file(file.get(), path, false)) {
        throw std::runtime_error(std::string("could not write ") + path);
    }
}

} // namespace

extern "C" size_t anet_small_model_architectures(const char ** out_names, size_t capacity) {
    size_t n = 0;
    for (const llm_arch arch : lm_arch_all()) {
        if (!has_small_model(arch)) {
            continue;
        }
        if (out_names && n < capacity) {
            out_names[n] = lm_arch_name(arch);
        }
        n++;
    }
    return n;
}

extern "C" anet_small_model_experts anet_small_model_experts_of(const char * architecture) {
    const llm_arch arch = architecture ? lm_arch_from_string(architecture) : LLM_ARCH_UNKNOWN;
    if (!has_small_model(arch) || !moe_implemented(arch)) {
        return ANET_SMALL_MODEL_EXPERTS_NEVER;
    }
    return moe_mandatory(arch) ? ANET_SMALL_MODEL_EXPERTS_ALWAYS : ANET_SMALL_MODEL_EXPERTS_EITHER;
}

extern "C" lm_ext_status anet_small_model_write(
    const char * architecture,
    bool with_experts,
    bool all_experts,
    uint64_t seed,
    float spread,
    const struct anet_small_model_words * words,
    const char * path,
    char ** out_error) {
    if (!architecture || !words || !words->tokens || !words->token_types || !words->chat_template || !path || !out_error) {
        return LM_EXT_STATUS_INVALID_ARGUMENT;
    }
    *out_error = nullptr;
    try {
        const llm_arch arch = lm_arch_from_string(architecture);
        if (!has_small_model(arch)) {
            throw std::runtime_error(std::string("no small model can be written for ") + architecture);
        }
        if (with_experts ? !moe_implemented(arch) : moe_mandatory(arch)) {
            throw std::runtime_error(std::string(architecture) + (with_experts ? " has no experts" : " has experts in every model"));
        }

        gguf_context_ptr settings = get_gguf_ctx(arch, with_experts);
        set_words(settings.get(), arch, *words);
        if (all_experts) {
            use_all_experts(settings.get());
        }

        draw_weights(seed, spread);
        lm_errors_keep(true);
        lm_model_ptr model;
        try {
            model = get_model(settings.get(), nullptr, seed, spread, {});
        } catch (const std::exception &) {
            // The runtime says why only in its log.
            const std::string logged = lm_errors_take();
            lm_errors_keep(false);
            throw std::runtime_error(logged.empty() ? "the runtime made no model of the settings" : logged);
        }
        lm_errors_keep(false);
        drop_unused_expert_counts(settings.get(), arch, model.get());
        write_file(settings.get(), model.get(), path);
        return LM_EXT_STATUS_OK;
    } catch (const std::exception & error) {
        *out_error = lm_ext_dup_string(error.what());
        return *out_error ? LM_EXT_STATUS_EXCEPTION : LM_EXT_STATUS_ALLOCATION_FAILED;
    }
}
