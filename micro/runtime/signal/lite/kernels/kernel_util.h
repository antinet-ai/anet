#ifndef SIGNAL_LITE_KERNELS_KERNEL_UTIL_H_
#define SIGNAL_LITE_KERNELS_KERNEL_UTIL_H_

#include <stddef.h>
#include <stdint.h>

#include "flatbuffers/flexbuffers.h"
#include "anet_runtime/c/c_api_opaque.h"
#include "anet_runtime/c/common.h"

namespace anet_runtime {
namespace anet_micro_runtime_signal {
namespace lite {

// FlatBuffers TensorType values stored in custom op FlexBuffers "T" attributes.
constexpr int32_t kTensorTypeFloat32 = 0;
constexpr int32_t kTensorTypeInt32 = 2;
constexpr int32_t kTensorTypeInt16 = 7;

template <typename T>
inline T* GetTensorData(AnetRuntimeOpaqueTensor* tensor) {
  return reinterpret_cast<T*>(AnetRuntimeOpaqueTensorData(tensor));
}

template <typename T>
inline const T* GetTensorData(const AnetRuntimeOpaqueTensor* tensor) {
  return reinterpret_cast<const T*>(AnetRuntimeOpaqueTensorData(tensor));
}

template <typename Params>
inline void DeleteParams(void* /*user_data*/, AnetRuntimeOpaqueContext* /*context*/,
                         void* data) {
  delete static_cast<Params*>(data);
}

int GetFlatSize(const AnetRuntimeOpaqueTensor* tensor);

flexbuffers::Map GetFlexbufferMap(const char* buffer, size_t length);

AnetRuntimeOperator* MakeOperator(
    const char* custom_name,
    void* (*init)(void*, AnetRuntimeOpaqueContext*, const char*, size_t),
    void (*free_fn)(void*, AnetRuntimeOpaqueContext*, void*),
    AnetRuntimeStatus (*prepare)(void*, AnetRuntimeOpaqueContext*, AnetRuntimeOpaqueNode*),
    AnetRuntimeStatus (*invoke)(void*, AnetRuntimeOpaqueContext*, AnetRuntimeOpaqueNode*));

::AnetRuntimeRegistration MakeRegistration(const char* custom_name,
                                      AnetRuntimeOperator* op);

}  // namespace lite
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime

#endif  // SIGNAL_LITE_KERNELS_KERNEL_UTIL_H_
