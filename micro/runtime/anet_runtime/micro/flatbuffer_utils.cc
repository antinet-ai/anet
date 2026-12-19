#include "anet_runtime/micro/flatbuffer_utils.h"

#include <algorithm>

#include "anet_runtime/micro/compatibility.h"

namespace anet_runtime {
namespace micro {

BuiltinOperator GetBuiltinCode(const OperatorCode* op_code) {
  ANET_RUNTIME_DCHECK(op_code != nullptr);
  return std::max(
      op_code->builtin_code(),
      static_cast<BuiltinOperator>(op_code->deprecated_builtin_code()));
}

}  // namespace micro

FlexbufferWrapper::FlexbufferWrapper(const uint8_t* buffer, size_t size)
    : flexbuffers::Vector(flexbuffers::GetRoot(buffer, size).AsVector()) {}

bool FlexbufferHoldsVectorOf(const uint8_t* buffer, size_t size,
                             size_t element_count) {
  if (buffer == nullptr || size == 0) {
    return false;
  }
  const flexbuffers::Reference root = flexbuffers::GetRoot(buffer, size);
  return root.IsVector() && root.AsVector().size() >= element_count;
}

int64_t FlexbufferWrapper::ElementAsInt64(size_t i) const {
  const uint8_t* elem = data_ + i * byte_width_;
  return ::flexbuffers::ReadInt64(elem, byte_width_);
}

uint64_t FlexbufferWrapper::ElementAsUInt64(size_t i) const {
  const uint8_t* elem = data_ + i * byte_width_;
  return ::flexbuffers::ReadUInt64(elem, byte_width_);
}

int32_t FlexbufferWrapper::ElementAsInt32(size_t i) const {
  return static_cast<int32_t>(ElementAsInt64(i));
}

bool FlexbufferWrapper::ElementAsBool(size_t i) const {
  return static_cast<bool>(ElementAsUInt64(i));
}

double FlexbufferWrapper::ElementAsDouble(size_t i) const {
  const uint8_t* elem = data_ + i * byte_width_;
  return ::flexbuffers::ReadDouble(elem, byte_width_);
}

float FlexbufferWrapper::ElementAsFloat(size_t i) const {
  return static_cast<float>(FlexbufferWrapper::ElementAsDouble(i));
}

// TODO(b/192589496): Ops must always be there. Remove this function when fixed
uint32_t NumSubgraphOperators(const SubGraph* subgraph) {
  if (subgraph->operators() != nullptr) {
    return subgraph->operators()->size();
  } else {
    return 0;
  }
}
// TODO(b/192589496): Ops must always be there. Remove this function when fixed
uint32_t NumSubgraphOperators(const Model* model, int subgraph_idx) {
  const SubGraph* subgraph = model->subgraphs()->Get(subgraph_idx);
  return NumSubgraphOperators(subgraph);
}

AnetRuntimeIntArray* FlatBufferVectorToAnetRuntimeTypeArray(
    const flatbuffers::Vector<int32_t>* flatbuffer_array) {
  // On little-endian machines, AnetRuntimeIntArray happens to have the same memory
  // layout as flatbuffers:Vector<int32_t>, so we can reinterpret_cast the
  // flatbuffer vector and avoid a copy and malloc.
  // TODO(b/188459715): audit this usage of const_cast.
  return const_cast<AnetRuntimeIntArray*>(
      reinterpret_cast<const AnetRuntimeIntArray*>(flatbuffer_array));
}

AnetRuntimeFloatArray* FlatBufferVectorToAnetRuntimeTypeArray(
    const flatbuffers::Vector<float>* flatbuffer_array) {
  // On little-endian machines, AnetRuntimeFloatArray happens to have the same memory
  // layout as flatbuffers:Vector<float>, so we can reinterpret_cast the
  // flatbuffer vector and avoid a copy and malloc.
  // TODO(b/188459715): audit this usage of const_cast.
  return const_cast<AnetRuntimeFloatArray*>(
      reinterpret_cast<const AnetRuntimeFloatArray*>(flatbuffer_array));
}

}  // namespace anet_runtime
