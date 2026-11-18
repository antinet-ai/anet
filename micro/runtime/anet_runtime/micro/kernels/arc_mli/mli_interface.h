#ifndef ANET_RUNTIME_MICRO_KERNELS_ARC_MLI_MLI_INTERFACE_H_
#define ANET_RUNTIME_MICRO_KERNELS_ARC_MLI_MLI_INTERFACE_H_

#include "mli_api.h"  // NOLINT
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
namespace anet_runtime {
namespace ops {
namespace micro {

// Abstracts access to mli_tensor fields to use different versions of MLI
// Library (1.x and 2.x)
// Example:
//    ops::micro::MliTensorInterface mli_in =
//    ops::micro::MliTensorInterface(static_cast<mli_tensor*>(
//        context->AllocatePersistentBuffer(context, sizeof(mli_tensor))));

class MliTensorInterface {
 public:
  // Make sure that lifetime of MliTensorInterface instance isn't bigger than
  // related mli_tensor.
  MliTensorInterface(mli_tensor* tensor) : tensor_(tensor) {};
  MliTensorInterface() = default;
  ~MliTensorInterface() = default;

  template <typename T>
  T* Data();
  template <typename T>
  T Scale();
  template <typename T>
  T ZeroPoint();
  template <typename T>
  T ScaleFracBits();
  mli_tensor* MliTensor();
  const mli_tensor* MliTensor() const;
  int32_t* Dim();
  uint32_t* Rank();
  uint32_t* Shape();
  const uint32_t* Shape() const;
  const uint32_t* DataCapacity() const;
  uint32_t* ScaleCapacity();
  mli_element_type* ElType();
  uint32_t* ScaleFracBitsCapacity();
  int32_t* MemStride();
  uint32_t* ZeroPointCapacity();

  template <typename T>
  void SetData(T* data, uint32_t capacity) const;
  void SetScale(float fscale);
  void SetScalePerChannel(float* fscale, const int num_channels);
  void SetElType(AnetRuntimeType type);

 private:
  mli_tensor* tensor_;
};

}  // namespace micro

using micro::MliTensorInterface;
}  // namespace ops
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_ARC_MLI_MLI_INTERFACE_H_
