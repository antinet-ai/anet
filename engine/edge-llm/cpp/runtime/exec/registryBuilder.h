#pragma once

#include "runtime/config/deploymentConfig.h"
#include "runtime/config/llmEngineConfig.h"
#include "runtime/exec/tensorRegistry.h"

#include <optional>

namespace anet_edge_llm
{
namespace rt
{

/*!
 * @brief Build a TensorRegistry for the base LLM engine.
 *
 * Produces a registry with all tensor specs matching the engine's I/O contract
 * for `llmEngineRunner`. Config flags control which optional tensor groups
 * (deepstack, Mamba/recurrent state, EAGLE, LoRA) are included.
 *
 * @param cfg The engine configuration.
 * @param specDecodeBaseOutputHiddenDim Optional hidden-state output dim for a
 *        SpecDecode base engine. When absent, the legacy EAGLE-3 convention is used.
 * @return A populated TensorRegistry.
 */
TensorRegistry buildRegistryForLLM(
    LLMEngineConfig const& cfg, std::optional<int32_t> specDecodeBaseOutputHiddenDim = std::nullopt);

/*!
 * @brief Build a TensorRegistry for a SpecDecode draft engine.
 *
 * Produces a registry with all tensor specs matching the engine's I/O contract
 * for the draft runner. The draft engine always uses plugin-based KV cache and
 * proposal-attention tensors.
 *
 * @param bundle The deployment configuration. `bundle.draft` and `bundle.specConfig`
 *               must both be set; the draft registry needs the consolidated
 *               SpecDecode settings to size cross-engine bindings (e.g. base
 *               hidden states fed into the draft).
 * @return A populated TensorRegistry.
 */
TensorRegistry buildRegistryForSpecDecodeDraft(DeploymentConfig const& bundle);

/*!
 * @brief Build a TensorRegistry for a DFlash draft engine.
 *
 * DFlash draft engines are non-autoregressive block drafters: they consume
 * proposal embeddings, accumulated target hidden states, and per-batch delta
 * lengths, and they expose per-layer KV-cache bindings for proposal attention.
 */
TensorRegistry buildRegistryForDFlashDraft(DeploymentConfig const& bundle);

/*!
 * @brief Build a TensorRegistry for a Gemma4 MTP assistant draft engine.
 *
 * Gemma4 assistant engines read the target/base KV cache through
 * `past_key_values_*` inputs and must not expose `present_key_values_*`,
 * `hidden_states_from_draft`, or draft-owned `kvcache_start_index`.
 */
TensorRegistry buildRegistryForGemma4MTPDraft(DeploymentConfig const& bundle);

/*!
 * @brief Build a TensorRegistry for a DSpark draft engine.
 *
 * DSpark draft engines use the same cached-KV proposal path as DFlash, but
 * reuse cached-draft target-hidden/delta-length bindings and expose an extra
 * dspark_hidden_states output for confidence scheduling.
 */
TensorRegistry buildRegistryForDSparkDraft(DeploymentConfig const& bundle);

} // namespace rt
} // namespace anet_edge_llm
