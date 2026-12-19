#ifndef ANET_RUNTIME_MICRO_PYTHON_COMPRESSION_UTILS_H_
#define ANET_RUNTIME_MICRO_PYTHON_COMPRESSION_UTILS_H_

#include <cstring>

#include "anet_runtime/micro/schema/schema_generated.h"

namespace anet_runtime {

// Returns true if interpreter was built with compression support.
// When USE_ANET_MICRO_RUNTIME_COMPRESSION is defined, this always returns true and
// the compiler can optimize away any if (!IsCompressionSupported()) branches.
inline constexpr bool IsCompressionSupported() {
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
  return true;
#else
  return false;
#endif
}

// Helper to check if model has compression metadata.
// This is always compiled in, but when used with IsCompressionSupported()
// the entire check can be optimized away.
inline bool HasCompressionMetadata(const Model& model) {
  if (!model.metadata()) {
    return false;
  }

  for (size_t i = 0; i < model.metadata()->size(); ++i) {
    const auto* metadata = model.metadata()->Get(i);
    if (metadata && metadata->name() &&
        strcmp(metadata->name()->c_str(), "COMPRESSION_METADATA") == 0) {
      return true;
    }
  }
  return false;
}

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_PYTHON_COMPRESSION_UTILS_H_