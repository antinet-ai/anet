#include "xqaJitTestUtils.h"

#include "kernels/decodeAttentionKernels/decoderXQAJitCompiler.h"
#include "kernels/decodeAttentionKernels/decoderXQARunner.h"

#include <mutex>
#include <set>
#include <tuple>

namespace anet_edge_llm
{
namespace
{

using CacheKey = std::tuple<int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, bool, bool, bool>;

CacheKey makeCacheKey(XQAJitKey const& key)
{
    return {key.sm, static_cast<int32_t>(key.dataType), static_cast<int32_t>(key.kvDataType), key.headSize,
        key.qHeadsPerKv, key.tokensPerPage, key.slidingWindow, key.specDecode, key.contiguousQuerySwa};
}

} // namespace

bool loadXQAJitKernelForTest(int32_t smVersion, anet_edge_llm::DataType dataType, anet_edge_llm::DataType kvDataType,
    int32_t headSize, int32_t numQHeads, int32_t numKVHeads, bool slidingWindow, bool specDecode, int32_t tokensPerPage,
    bool contiguousQuerySwa)
{
    if (numKVHeads == 0 || numQHeads % numKVHeads != 0)
    {
        return false;
    }

    XQAJitKey const key{smVersion, dataType, kvDataType, headSize, numQHeads / numKVHeads, tokensPerPage, slidingWindow,
        specDecode, contiguousQuerySwa};
    CacheKey const cacheKey = makeCacheKey(key);

    static std::mutex sMutex;
    static std::set<CacheKey> sLoadedKeys;

    std::lock_guard<std::mutex> const lock{sMutex};
    if (sLoadedKeys.count(cacheKey) > 0)
    {
        return true;
    }

    XQAJitKernel const kernel = compileXQAKernel(key);
    bool const loaded = DecoderXQARunner::loadDecodeXQAKernelFromCubin(key, kernel.cubin.data(), kernel.cubin.size());
    if (loaded)
    {
        sLoadedKeys.insert(cacheKey);
    }
    return loaded;
}

} // namespace anet_edge_llm
