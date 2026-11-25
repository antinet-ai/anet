#pragma once

#include "modelFileBuffer.h"
#include "tensor.h"
#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace anet_edge_llm
{
namespace rt
{
namespace safetensors
{

//! Metadata for one tensor stored in a safetensors payload.
struct TensorMetadata
{
    std::string name;
    anet_edge_llm::DataType dataType{};
    Coords shape;
    size_t offset{0}; //!< Byte offset relative to FileMetadata::dataOffset.
    size_t bytes{0};
};

//! Parsed safetensors header. Parsing touches only the fixed prefix and JSON
//! header; tensor payload pages remain demand-paged.
struct FileMetadata
{
    size_t dataOffset{0}; //!< Byte offset of the tensor payload in the file.
    std::vector<TensorMetadata> tensors;
    std::unordered_map<std::string, std::string> metadata;
};

//! Convert a safetensors dtype name to the corresponding TensorRT type.
anet_edge_llm::DataType dataTypeFromString(std::string_view dtype);

//! Return the safetensors dtype name for a supported TensorRT type.
std::string dataTypeToString(anet_edge_llm::DataType dtype);

//! Parse and validate a safetensors header from an existing file mapping.
FileMetadata parseMetadata(void const* data, size_t bytes, std::string_view source);

/*!
 * @brief Save tensors to a safetensors file
 *
 * Each tensor in the vector must have a unique name associated with it.
 *
 * @param filePath Path to output safetensors file
 * @param tensors Vector of tensors to save
 * @param stream CUDA stream for async operations
 * @param metadata Optional safetensors string metadata
 * @return True on success, false on failure
 * @throws std::runtime_error If CUDA operations fail or data type is unsupported
 */
bool saveSafetensors(std::filesystem::path const& filePath, std::vector<Tensor> const& tensors, cudaStream_t stream,
    std::unordered_map<std::string, std::string> const& metadata = {});

/*!
 * @brief Load tensors from a safetensors file
 *
 * Tensors are loaded into the provided vector. Each tensor owns its memory.
 *
 * @param filePath Path to input safetensors file
 * @param tensors Output vector to store loaded tensors
 * @param stream CUDA stream for async operations
 * @return True on success, false on failure
 * @throws std::runtime_error If CUDA operations fail, data type is unsupported, or tensor allocation fails
 */
bool loadSafetensors(std::filesystem::path const& filePath, std::vector<Tensor>& tensors, cudaStream_t stream,
    DeviceType device = DeviceType::kGPU);

//! Load every tensor of a safetensors file held in caller-owned memory without opening any file.
//! Each loaded tensor owns a copy of its bytes; @p file may be unmapped once this returns.
//! @throws std::runtime_error If the header is malformed or a tensor's bytes lie outside the buffer
void loadSafetensorsFromMemory(ModelFileBuffer const& file, std::vector<Tensor>& tensors, cudaStream_t stream,
    DeviceType device = DeviceType::kGPU);

} // namespace safetensors
} // namespace rt
} // namespace anet_edge_llm
