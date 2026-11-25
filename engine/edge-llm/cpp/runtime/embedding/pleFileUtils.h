#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>

namespace anet_edge_llm
{
namespace rt
{

using PleFileHandle = std::intptr_t;

//! Open a PLE shard for positioned reads.
PleFileHandle openPleFile(std::filesystem::path const& path);

//! Close a PLE shard handle.
void closePleFile(PleFileHandle file) noexcept;

//! Read at most bytes from a fixed file offset, returning zero at end of file.
size_t readPleFileAt(PleFileHandle file, void* buffer, size_t bytes, int64_t offset, char const* errorMessage);

//! Return the host memory page size, or zero when the platform query fails.
size_t pleSystemPageSize() noexcept;

} // namespace rt
} // namespace anet_edge_llm
