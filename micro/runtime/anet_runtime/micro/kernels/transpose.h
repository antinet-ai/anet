#ifndef ANET_RUNTIME_MICRO_KERNELS_TRANSPOSE_H_
#define ANET_RUNTIME_MICRO_KERNELS_TRANSPOSE_H_

#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_context.h"

namespace anet_runtime {
namespace micro {
constexpr int kTransposeInputTensor = 0;
constexpr int kTransposePermTensor = 1;
constexpr int kTransposeOutputTensor = 0;

struct TransposeContext {
  TransposeContext(AnetRuntimeContext* context, AnetRuntimeNode* node) {
    micro_context = GetMicroContext(context);
    input = micro_context->AllocateTempInputTensor(node, kTransposeInputTensor);
    perm = micro_context->AllocateTempInputTensor(node, kTransposePermTensor);
    output =
        micro_context->AllocateTempOutputTensor(node, kTransposeOutputTensor);
  }
  ~TransposeContext() {
    micro_context->DeallocateTempAnetRuntimeTensor(input);
    micro_context->DeallocateTempAnetRuntimeTensor(perm);
    micro_context->DeallocateTempAnetRuntimeTensor(output);
  }
  MicroContext* micro_context;
  AnetRuntimeTensor* input;
  AnetRuntimeTensor* perm;
  AnetRuntimeTensor* output;
};

AnetRuntimeStatus TransposePrepare(AnetRuntimeContext* context, AnetRuntimeNode* node);
ANET_MICRO_RUNTIMERegistration Register_TRANSPOSE();

#if defined(CMSIS_NN)
ANET_MICRO_RUNTIMERegistration Register_TRANSPOSE_INT8();
#else
inline ANET_MICRO_RUNTIMERegistration Register_TRANSPOSE_INT8() {
  return Register_TRANSPOSE();
}
#endif

}  // namespace micro

using micro::kTransposeInputTensor;
using micro::kTransposeOutputTensor;
using micro::kTransposePermTensor;

using micro::Register_TRANSPOSE;
using micro::Register_TRANSPOSE_INT8;
using micro::TransposeContext;
}  // namespace anet_runtime
#endif  // ANET_RUNTIME_MICRO_KERNELS_TRANSPOSE_H_
