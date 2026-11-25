#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <anet_edge_llm/runtime/llmRuntimeUtils.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace anet_edge_llm
{
namespace exampleUtils
{

/*!
 * @brief Parse the llm_inference-style JSON input file.
 *
 * Reads a JSON file with the following top-level schema:
 *   {
 *     "batch_size": int,                      // optional, default 1
 *     "temperature": float,                   // optional, default 1.0
 *     "top_p": float,                         // optional, default 0.8
 *     "top_k": int,                           // optional, default 50
 *     "sampling_seed": uint64,                 // optional stable default seed
 *     "spec_proposal_sampling": str,           // auto (default), greedy, or probabilistic
 *     "logit_bias": {token_id: bias},         // optional default for all requests
 *     "guided_decoding": {                    // optional default for all requests
 *       <mode>: ...,                          // exactly one of json_object, json_schema, regex,
 *                                             //   ebnf, structural_tag, choice
 *       "jump_forward": bool                  // optional, default false; requires a mode
 *     },
 *     "max_generate_length": int,             // optional, default 256
 *     "diffusion_config": {                    // optional DiffusionGemma runtime overrides
 *       "max_denoising_steps": int             // optional, 0/default uses runtime default capped by engine config
 *     },
 *     "num_logprobs": int,                    // optional default for all requests, 0..kMaxLogprobsK
 *     "apply_chat_template": bool,            // optional, default true
 *     "add_generation_prompt": bool,          // optional, default true
 *     "enable_thinking": bool,                // optional, default false
 *     "context_cache_lookup_policy": str,     // optional: "use_cache" (default) or "bypass"
 *     "context_cache_commit_policy": str,     // optional: "including_generated_tokens" (default) or
 *                                              //           "prefill_state_only"
 *     "available_lora_weights": {name: path}, // optional
 *     "requests": [
 *       {
 *         "lora_name": str,                   // optional
 *         "logit_bias": {token_id: bias},     // optional, overrides top-level default
 *         "guided_decoding": {...},           // optional, overrides top-level default
 *         "num_logprobs": int,                // optional, overrides top-level default (batch runs at max)
 *         "disable_spec_decode": bool,
 *         "sampling_seed": uint64,             // optional per-request override,
 *         "context_cache_lookup_policy": str,  // optional per-request override,
 *         "messages": [
 *           {"role": "...", "content": "..."},
 *           {"role": "...", "content": [{"type":"text", "text":"..."},
 *                                       {"type":"image", "image":"/path/to/img"},
 *                                       {"type":"audio", "audio":"/path/to/audio.wav"}]}
 *         ]
 *       }
 *     ]
 *   }
 *
 * Requests are grouped into batches of size `batch_size` (or `batchSizeOverride` if >= 0).
 * `maxGenerateLengthOverride` (>= 0) takes precedence over the value in the file.
 * `numLogprobsOverride` (>= 0) takes precedence over both the top-level and per-request
 * `num_logprobs` values in the file (same override convention as the other two).
 * `jumpForwardOverride` sets `jump_forward` on every request that has `guided_decoding`.
 *
 * @return {loraWeightsMap, batchedRequests}
 * @throws std::runtime_error on parse errors, missing required fields, or limits violations.
 */
std::pair<std::unordered_map<std::string, std::string>, std::vector<rt::LLMGenerationRequest>> parseRequestFile(
    std::filesystem::path const& inputFilePath, int32_t batchSizeOverride = -1, int64_t maxGenerateLengthOverride = -1,
    int32_t numLogprobsOverride = -1, bool jumpForwardOverride = false);

} // namespace exampleUtils
} // namespace anet_edge_llm
