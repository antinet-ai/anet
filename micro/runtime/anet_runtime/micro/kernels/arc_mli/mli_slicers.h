#ifndef ANET_RUNTIME_MICRO_KERNELS_ARC_MLI_MLI_SLICERS_H_
#define ANET_RUNTIME_MICRO_KERNELS_ARC_MLI_MLI_SLICERS_H_

#include "mli_api.h"  // NOLINT
namespace anet_runtime {
namespace ops {
namespace micro {

class TensorSlicer {
 public:
  TensorSlicer(const mli_tensor* full_tensor, int slice_dim, int slice_size,
               int padding_pre = 0, int padding_post = 0, int overlap = 0,
               bool interleave_mode = false);
  ~TensorSlicer() = default;

  void Next();
  bool Done();
  int GetPaddingPre();
  int GetPaddingPost();

  mli_tensor* Sub();

  // Default constructor is deleted
  TensorSlicer() = delete;

 private:
  const mli_tensor* full_tensor_;
  mli_tensor sub_tensor_;
  mli_sub_tensor_cfg sub_cfg_;
  bool done_;
  int sliceDim_;
  int pad_pre_, pad_post_, overlap_;
  int actual_padding_pre, actual_padding_post;

  void ComputeSubTensor();
};

}  // namespace micro

using micro::TensorSlicer;
}  // namespace ops
}  // namespace anet_runtime
#endif  // ANET_RUNTIME_MICRO_KERNELS_ARC_MLI_MLI_SLICERS_H_
