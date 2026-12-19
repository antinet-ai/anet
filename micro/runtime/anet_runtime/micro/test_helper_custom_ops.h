#ifndef ANET_RUNTIME_MICRO_TEST_HELPER_CUSTOM_OPS_H_
#define ANET_RUNTIME_MICRO_TEST_HELPER_CUSTOM_OPS_H_

#include <cstdint>
#include <limits>

#include "flatbuffers/flatbuffers.h"  // from @flatbuffers
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_utils.h"
#include "anet_runtime/micro/portable_type_to_anet_runtimetype.h"

namespace anet_runtime {
namespace testing {

class PackerOp {
 public:
  static const ANET_MICRO_RUNTIMERegistration* getRegistration();
  static ANET_MICRO_RUNTIMERegistration* GetMutableRegistration();
  static void* Init(AnetRuntimeContext* context, const char* buffer, size_t length);
  static void Free(AnetRuntimeContext* context, void* buffer);
  static AnetRuntimeStatus Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node);
  static AnetRuntimeStatus Invoke(AnetRuntimeContext* context, AnetRuntimeNode* node);

 private:
  static bool freed_;
};

// This op optionally supports compressed weights
class BroadcastAddOp {
 public:
  static const ANET_MICRO_RUNTIMERegistration* getRegistration();
  static ANET_MICRO_RUNTIMERegistration* GetMutableRegistration();
  static void* Init(AnetRuntimeContext* context, const char* buffer, size_t length);
  static AnetRuntimeStatus Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node);
  static AnetRuntimeStatus Invoke(AnetRuntimeContext* context, AnetRuntimeNode* node);

 private:
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  static int weight_scratch_index_;  // decompression scratch buffer index

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
};

}  // namespace testing
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_TEST_HELPER_CUSTOM_OPS_H_
