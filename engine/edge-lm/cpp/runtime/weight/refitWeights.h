#pragma once

#include "common/checkMacros.h"
#include "common/tensor.h"

#include <NvInferRuntime.h>
#include <cuda_runtime.h>
#include <memory>
#include <nlohmann/json.hpp>
#include <vector>

namespace anet_edge_lm
{
namespace rt
{

namespace detail
{

//! Drain even a rejected asynchronous refit before its caller releases refitter or source storage.
template <typename Enqueue, typename Synchronize>
void completeRefit(Enqueue&& enqueue, Synchronize&& synchronize)
{
    bool const refitted = enqueue();
    CUDA_CHECK(synchronize());
    EDGE_LM_CHECK(refitted, "TensorRT weightless engine refit failed");
}

} // namespace detail

//! Temporary device storage and named views consumed together during engine initialization.
//! Views are destroyed before their backing storage. Copying is prohibited by Tensor ownership.
struct RefitWeightSet
{
    Tensor storage;              //!< Owns the temporary refit arena.
    std::vector<Tensor> weights; //!< Non-owning named views into storage.
};

//! Optional pre-context refit; stream must be explicit when weights is non-null.
struct EngineRefitOptions
{
    std::unique_ptr<RefitWeightSet> weights; //!< Ownership transferred from the checkpoint loader.
    cudaStream_t stream{nullptr};            //!< Initialization stream, not the default stream.
};

//! Validate mode metadata and binding destinations before checkpoint allocation.
//! Returns whether refit is required; throws for unsupported builds or malformed contracts.
bool validateWeightlessConfig(nlohmann::json const& config);

//! Apply all supplied weights and wait for completion before returning.
//! The caller must keep weights alive until this returns, including on error.
//! Throws on missing names, incompatible prototypes, or failed refit; no context may exist yet.
void refitEngine(nvinfer1::ICudaEngine& engine, RefitWeightSet const& weights, cudaStream_t stream);

//! Consume optional refit storage before context creation; reject stripped engines without it.
void refitEngineIfNeeded(nvinfer1::ICudaEngine& engine, EngineRefitOptions refit = {});

} // namespace rt
} // namespace anet_edge_lm
