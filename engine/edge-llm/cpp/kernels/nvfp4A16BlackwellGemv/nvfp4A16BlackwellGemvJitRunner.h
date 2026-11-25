#pragma once

#include "nvfp4A16BlackwellGemvJitCompiler.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace anet_edge_llm
{

struct Nvfp4A16BlackwellGemvLoadedModule;

bool isNvfp4A16BlackwellGemvJitSupported(Nvfp4A16BlackwellGemvJitKey const& key, int32_t m, int32_t splitK) noexcept;

size_t getNvfp4A16BlackwellGemvJitWorkspaceSize(
    Nvfp4A16BlackwellGemvJitKey const& key, int32_t m, int32_t splitK) noexcept;

class Nvfp4A16BlackwellGemvJitRunner
{
public:
    void load(Nvfp4A16BlackwellGemvJitKernel const& kernel);

    void launch(void const* activation, uint8_t const* qweights, uint8_t const* blockScales, float const* globalScale,
        void* output, void* workspace, size_t workspaceSize, int32_t m, int32_t splitK, cudaStream_t stream) const;

    bool isLoaded() const noexcept
    {
        return mLoadedModule != nullptr;
    }

    Nvfp4A16BlackwellGemvJitKey const& getKey() const noexcept
    {
        return mKey;
    }

private:
    Nvfp4A16BlackwellGemvJitKey mKey{};
    std::shared_ptr<Nvfp4A16BlackwellGemvLoadedModule> mLoadedModule;
};

} // namespace anet_edge_llm
