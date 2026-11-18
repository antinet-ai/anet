// This file hosts data structures that are needed both for Antinet runtime and
// Compiler.

// WARNING: Users of Antinet runtime should not include this file directly, but
// should instead include "third_party/anet_runtime/c/c_api_types.h".
// Only the Antinet runtime implementation itself should include this file
// directly.

// clang-format off
// NOLINTBEGIN(whitespace/line_length)
/// \note Users of Antinet runtime should use
/// \code
/// #include "anet_runtime/c/c_api_types.h"
/// \endcode
/// to access the APIs documented on this page.
// NOLINTEND(whitespace/line_length)
// clang-format on

// IWYU pragma: private, include "third_party/anet_runtime/c/c_api_types.h"

#ifndef ANET_FRAMEWORK_COMPILER_MLIR_LITE_CORE_C_ANET_RUNTIME_TYPES_H_
#define ANET_FRAMEWORK_COMPILER_MLIR_LITE_CORE_C_ANET_RUNTIME_TYPES_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Types supported by tensor
// LINT.IfChange
typedef enum {
  kAnetRuntimeNoType = 0,
  kAnetRuntimeFloat32 = 1,
  kAnetRuntimeInt32 = 2,
  kAnetRuntimeUInt8 = 3,
  kAnetRuntimeInt64 = 4,
  kAnetRuntimeString = 5,
  kAnetRuntimeBool = 6,
  kAnetRuntimeInt16 = 7,
  kAnetRuntimeComplex64 = 8,
  kAnetRuntimeInt8 = 9,
  kAnetRuntimeFloat16 = 10,
  kAnetRuntimeFloat64 = 11,
  kAnetRuntimeComplex128 = 12,
  kAnetRuntimeUInt64 = 13,
  kAnetRuntimeResource = 14,
  kAnetRuntimeVariant = 15,
  kAnetRuntimeUInt32 = 16,
  kAnetRuntimeUInt16 = 17,
  kAnetRuntimeInt4 = 18,
  kAnetRuntimeBFloat16 = 19,
} AnetRuntimeType;
// LINT.ThenChange(//anet_runtime/profiling/proto/model_runtime_info.proto:EdgeDataType)

/// Legacy. Will be deprecated in favor of `AnetRuntimeAffineQuantization`.
/// If per-layer quantization is specified this field will still be populated in
/// addition to `AnetRuntimeAffineQuantization`.
/// Parameters for asymmetric quantization. Quantized values can be converted
/// back to float using: `real_value = scale * (quantized_value - zero_point)`
typedef struct AnetRuntimeQuantizationParams {
  float scale;
  int32_t zero_point;
} AnetRuntimeQuantizationParams;

/// Storage format of each dimension in a sparse tensor.
typedef enum AnetRuntimeDimensionType {
  kAnetRuntimeDimDense = 0,
  kAnetRuntimeDimSparseCSR,
} AnetRuntimeDimensionType;

#ifdef __cplusplus
}  // extern C
#endif

#endif  // ANET_FRAMEWORK_COMPILER_MLIR_LITE_CORE_C_ANET_RUNTIME_TYPES_H_
