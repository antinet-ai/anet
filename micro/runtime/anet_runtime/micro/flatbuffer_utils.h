#ifndef ANET_RUNTIME_MICRO_FLATBUFFER_UTILS_H_
#define ANET_RUNTIME_MICRO_FLATBUFFER_UTILS_H_

#include "flatbuffers/flatbuffers.h"
#include "flatbuffers/flexbuffers.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/schema/schema_generated.h"  // IWYU pragma: export

namespace anet_runtime {
namespace micro {

// Returns the builtin operator code from the OperatorCode flatbuffer table,
// handling compatibility between v3 (deprecated_builtin_code) and v3a
// (builtin_code) schemas.
BuiltinOperator GetBuiltinCode(const OperatorCode* op_code);

}  // namespace micro

// Kernels use flexbuffers::Map to pack their init parameters in a anet_runtime file,
// with the parameter names as map keys and the parameter values as the
// corresponding map values.
// Accessing the map values using the flexbuffers:Map class is inline heavy,
// which can cause the code size to bloat beyond what's reasonable for a micro
// application. Use this class instead, when possible.
// FlexbufferWrapper takes advantage of the following properties of
// flexbuffers::Map:
// 1. It can be viewed as a flexbuffers::Vector of the values.
// 2. The values in the vector are ordered alphabetically by their keys.
// 3. All integer and Boolean values are stored as 64-bit numbers.
// 4. All floating point values are stored as double precision numbers.
// The properties are mentioned in the flexbuffers docs, but we rely on
// a unit test to catch design changes.
class FlexbufferWrapper : public flexbuffers::Vector {
 public:
  // Construct with a serialized flexbuffer 'buffer' of 'size' bytes
  explicit FlexbufferWrapper(const uint8_t* buffer, size_t size);
  int64_t ElementAsInt64(size_t i) const;
  uint64_t ElementAsUInt64(size_t i) const;
  int32_t ElementAsInt32(size_t i) const;
  bool ElementAsBool(size_t i) const;
  double ElementAsDouble(size_t i) const;
  float ElementAsFloat(size_t i) const;
};

// True when 'buffer' holds a FlexBuffer whose root is a vector or map of at
// least 'element_count' values. FlexbufferWrapper reads its elements by index
// without a bound, and an empty buffer has no root to read, so a kernel checks
// its options with this before wrapping them.
bool FlexbufferHoldsVectorOf(const uint8_t* buffer, size_t size,
                             size_t element_count);

// Return the number of operators in a subgraph anet_runtime
uint32_t NumSubgraphOperators(const SubGraph* subgraph);
uint32_t NumSubgraphOperators(const Model* model, int subgraph_idx);

// Converts a flatbuffer array to a AnetRuntimeArray.
// TODO(b/188459715): These function convert a const input to a non-const via a
// const_cast. It is unclear exactly why this is required.
AnetRuntimeIntArray* FlatBufferVectorToAnetRuntimeTypeArray(
    const flatbuffers::Vector<int32_t>* flatbuffer_array);
AnetRuntimeFloatArray* FlatBufferVectorToAnetRuntimeTypeArray(
    const flatbuffers::Vector<float>* flatbuffer_array);

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_FLATBUFFER_UTILS_H_
