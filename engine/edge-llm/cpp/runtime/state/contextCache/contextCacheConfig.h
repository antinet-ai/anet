#pragma once

#include <cstdint>

namespace anet_edge_llm
{
namespace rt
{

//! Request-level lookup policy for a runtime whose context cache is enabled.
enum class ContextCacheLookupPolicy : uint8_t
{
    kUseCache,
    //! Use coordinator-managed private pages without consulting or publishing reusable state.
    kBypass,
};

//! Request-level publication policy for ready context-cache endpoints.
enum class ContextCacheCommitPolicy : uint8_t
{
    kIncludingGeneratedTokens,
    //! Publish only prefill state; every kDecodeEnd publication is suppressed. Hybrid+spec reuse depends on this: its
    //! draft KV lags the base cache by the last accepted span (see MTPDecoder::decodeStep), so a decode-end
    //! publication would record a short draft cache. Widening this policy must flush that pending accept first.
    kPrefillStateOnly,
};

//! Runtime configuration for one deployment-scoped context cache.
//!
//! One enabled runtime is one trusted cache domain. Callers that require tenant isolation must use separate runtime
//! instances; request-level cache-domain partitioning is not part of this interface.
struct ContextCacheConfig
{
    bool enabled{false};      //!< Leave the existing identity-page runtime path unchanged when false.
    int32_t maxRecords{1024}; //!< Maximum retained publication endpoints; zero keeps no reusable records.
    int32_t maxSnapshots{};   //!< Total snapshots kept on a hybrid model; zero keeps four times the max batch size.
    //! Device-memory budget for encoder embedding cache (ViT/audio). Zero disables.
    int64_t encoderEmbeddingCacheBudgetBytes{256LL * 1024 * 1024};
};

} // namespace rt
} // namespace anet_edge_llm
