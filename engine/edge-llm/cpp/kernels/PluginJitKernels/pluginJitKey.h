#pragma once

#include "pluginJitDigest.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace anet_edge_llm
{

//! Contract of a plugin JIT key type `Key`, shared by the compile cache, the serialized blob, the
//! digest and the module registry:
//!
//!     static constexpr size_t kNumWords;
//!     std::array<uint32_t, kNumWords> keyWords() const noexcept;                      // every field, fixed order
//!     static Key fromKeyWords(std::array<uint32_t, kNumWords> const& words) noexcept;   // inverse of keyWords
//!     bool operator==(Key const& other) const noexcept;
//!
//! Hashing, serialization and the digest are all derived from the words, so a key struct declares
//! its fields once and cannot drift from its serialized form. Adding a JIT plugin takes the key
//! struct, an NVRTC option builder (see getOrCompilePluginJitKernel) and a bindFunctions callback
//! (see PluginJitModuleRegistry).

//! One FNV-1a step: xor-then-multiply, so no field can be shifted out of range however many follow.
inline size_t mixPluginJitHash(size_t const hash, size_t const value) noexcept
{
    return (hash ^ value) * static_cast<size_t>(kPLUGIN_JIT_FNV_PRIME);
}

template <size_t N>
size_t hashPluginJitWords(
    std::array<uint32_t, N> const& words, size_t hash = static_cast<size_t>(kPLUGIN_JIT_FNV_OFFSET_BASIS)) noexcept
{
    for (uint32_t const word : words)
    {
        hash = mixPluginJitHash(hash, word);
    }
    return hash;
}

//! std::hash-style functor over the key words.
template <typename Key>
struct PluginJitKeyHasher
{
    size_t operator()(Key const& key) const noexcept
    {
        return hashPluginJitWords(key.keyWords());
    }
};

//! A compiled plugin JIT module: the key it was compiled for, the native cubin and the digest
//! binding the two.
template <typename Key>
struct PluginJitKernel
{
    Key key{};
    std::vector<uint8_t> cubin;
    PluginJitDigest digest{};
};

} // namespace anet_edge_llm
