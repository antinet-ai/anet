#pragma once

#include "runtime/config/deploymentConfig.h"
#include "runtime/decoding/decodingStrategy.h"
#include "runtime/exec/engineExecutor.h"
#include "runtime/state/externalWeightManager.h"

#include <filesystem>
#include <memory>
#include <optional>

namespace anet_edge_llm
{
namespace rt
{

struct DecoderRegistryInit
{
    //! Still needed by decoders that read strategy-specific sidecars (EAGLE's d2t table, MTP/DFlash draft vocab
    //! maps, and DSpark head weights). Draft engine weights arrive via `draftWeights` instead.
    std::filesystem::path engineDir;
    std::optional<SpecDecodeDraftingConfig> draftingConfig;
    //! Validated draft executor whose ownership is consumed by the selected speculative decoder.
    std::unique_ptr<EngineExecutor> draftExecutor;
    //! Loaded and engine-validated draft weights, consumed by the selected speculative decoder.
    ExternalWeightManager draftWeights;
    cudaStream_t stream{};
};

//! Return whether an available speculative decoder should yield to the default decoder for this request.
bool shouldSelectDefaultDecoder(DecodingStrategyKind speculativeDecoderKind,
    DecodingStrategyCapabilities const& speculativeCapabilities, LLMGenerationRequest const& request) noexcept;

class DecoderRegistry final
{
public:
    DecoderRegistry(DecodingRuntimeContext& runtime, DecoderRegistryInit init);

    DecodingStrategy& select(LLMGenerationRequest const& request) const noexcept;
    //! The non-speculative decoder every request falls back to: what a runtime session runs, since
    //! its deployment carries no draft engine and its residents are not chosen per request.
    DecodingStrategy& defaultDecoder() const noexcept
    {
        return *mDefaultDecoder;
    }
    bool captureCudaGraphs(cudaStream_t stream) const;
    int64_t getRequiredContextMemorySize() const noexcept;
    void setContextMemory(Tensor& memory) const;

    bool hasSpeculativeDecoder() const noexcept
    {
        return mSpeculativeDecoder != nullptr;
    }

    char const* speculativeDecoderName() const noexcept
    {
        return mSpeculativeDecoder ? mSpeculativeDecoder->name() : "vanilla";
    }

    //! Name of the non-speculative decoder (vanilla, or block_diffusion for a diffusion backbone). Exists so
    //! callers (and tests) can observe which one `select()` falls back to without a speculative decoder active.
    char const* defaultDecoderName() const noexcept
    {
        return mDefaultDecoder ? mDefaultDecoder->name() : "none";
    }

private:
    std::unique_ptr<DecodingStrategy> mDefaultDecoder;
    std::unique_ptr<DecodingStrategy> mSpeculativeDecoder;
};

} // namespace rt
} // namespace anet_edge_llm
