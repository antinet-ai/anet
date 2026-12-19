#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/process_broadcast_shapes.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/kernels/internal/memory_copy.h"

namespace anet_runtime {
namespace micro {
namespace {

struct SqueezeContext {
  SqueezeContext(AnetRuntimeContext* context, AnetRuntimeNode* node) {
    params = reinterpret_cast<AnetRuntimeSqueezeParams*>(node->builtin_data);
    micro_context = GetMicroContext(context);
    input = micro_context->AllocateTempInputTensor(node, 0);
    output = micro_context->AllocateTempOutputTensor(node, 0);
  }
  ~SqueezeContext() {
    for (AnetRuntimeTensor* tensor : {input, output}) {
      if (tensor != nullptr) {
        micro_context->DeallocateTempAnetRuntimeTensor(tensor);
      }
    }
  }
  MicroContext* micro_context;
  AnetRuntimeSqueezeParams* params;
  AnetRuntimeTensor* input;
  AnetRuntimeTensor* output;
};

AnetRuntimeStatus SqueezePrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  SqueezeContext op_context(context, node);
  ANET_RUNTIME_ENSURE(context, op_context.input != nullptr);
  ANET_RUNTIME_ENSURE(context, op_context.output != nullptr);
  ANET_RUNTIME_ENSURE(context, op_context.params != nullptr);
  const int input_num_dims = NumDimensions(op_context.input);
  const int num_squeeze_dims = op_context.params->num_squeeze_dims;

  // Determines number of dimensions of output tensor after squeeze.
  const AnetRuntimeIntArray* input_dims = op_context.input->dims;
  const AnetRuntimeIntArray* output_dims = op_context.output->dims;
  const int32_t* squeeze_dims = op_context.params->squeeze_dims;

  constexpr int max_squeeze_dims = 8;
  ANET_RUNTIME_ENSURE(context, input_num_dims <= max_squeeze_dims);
  bool should_squeeze[max_squeeze_dims] = {};

  if (num_squeeze_dims == 0) {
    for (int idx = 0; idx < input_num_dims; ++idx) {
      if (input_dims->data[idx] == 1) {
        should_squeeze[idx] = true;
      }
    }
  } else {
    for (int idx = 0; idx < num_squeeze_dims; ++idx) {
      int current = squeeze_dims[idx] < 0 ? squeeze_dims[idx] + input_num_dims
                                          : squeeze_dims[idx];
      ANET_RUNTIME_ENSURE(context, current >= 0 && current < input_num_dims &&
                                  input_dims->data[current] == 1);
      should_squeeze[current] = true;
    }
  }

  // Ensure output dimensions are big enough.
  for (int in_idx = 0, out_idx = 0; in_idx < input_num_dims; ++in_idx) {
    if (!should_squeeze[in_idx]) {
      ANET_RUNTIME_ENSURE(
          context, out_idx < output_dims->size &&
                       output_dims->data[out_idx] >= input_dims->data[in_idx]);
      ++out_idx;
    }
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus SqueezeEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input = anet_runtime::micro::GetEvalInput(context, node, 0);

  if (input->type == kAnetRuntimeString) {
    MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(input->type),
                input->type);
    return kAnetRuntimeError;
  }

  AnetRuntimeEvalTensor* output = anet_runtime::micro::GetEvalOutput(context, node, 0);
  size_t input_byte_size;
  size_t output_byte_size;
  ANET_RUNTIME_ENSURE_OK(context,
                    AnetRuntimeEvalTensorByteLength(input, &input_byte_size));
  ANET_RUNTIME_ENSURE_OK(context,
                    AnetRuntimeEvalTensorByteLength(output, &output_byte_size));

  ANET_RUNTIME_ENSURE_EQ(context, input_byte_size, output_byte_size);
  anet_runtime::micro::CopyBytes(output->data.raw, input->data.raw, input_byte_size);
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_SQUEEZE() {
  return anet_runtime::micro::RegisterOp(nullptr, SqueezePrepare, SqueezeEval);
}

}  // namespace micro
}  // namespace anet_runtime
