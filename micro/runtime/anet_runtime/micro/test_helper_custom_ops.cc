#include "anet_runtime/micro/test_helper_custom_ops.h"

#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <new>

#include "flatbuffers/flatbuffers.h"  // from @flatbuffers
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_utils.h"

// TODO(b/170464050): Use ANET_MICRO_RUNTIME test only version of schema_utils.

namespace anet_runtime {
namespace testing {

namespace {

template <typename T>
void BroadcastAdd(const T input_scalar, const T* weights, T* output,
                  const size_t count) {
  for (size_t i = 0; i < count; i++) {
    output[i] = input_scalar + weights[i];
  }
}

}  // namespace

const ANET_MICRO_RUNTIMERegistration* PackerOp::getRegistration() {
  return GetMutableRegistration();
}

ANET_MICRO_RUNTIMERegistration* PackerOp::GetMutableRegistration() {
  static ANET_MICRO_RUNTIMERegistration r;
  r.init = Init;
  r.prepare = Prepare;
  r.invoke = Invoke;
  r.free = Free;
  return &r;
}

void* PackerOp::Init(AnetRuntimeContext* context, const char* buffer,
                     size_t length) {
  freed_ = false;
  // Do nothing.
  return nullptr;
}

void PackerOp::Free(AnetRuntimeContext* context, void* buffer) { freed_ = true; }

AnetRuntimeStatus PackerOp::Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return kAnetRuntimeOk;
}

AnetRuntimeStatus PackerOp::Invoke(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, 0);
  ANET_RUNTIME_ENSURE(context, input1 != nullptr);
  const int32_t* input1_data = input1->data.i32;
  ANET_RUNTIME_ENSURE_EQ(context, input1->dims->size, 1);
  const int32_t input1_len = input1->dims->data[0];

  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, 1);
  ANET_RUNTIME_ENSURE(context, input2 != nullptr);
  const int32_t* input2_data = input2->data.i32;
  ANET_RUNTIME_ENSURE_EQ(context, input2->dims->size, 1);
  const int32_t input2_len = input2->dims->data[0];

  AnetRuntimeEvalTensor* output = anet_runtime::micro::GetEvalOutput(context, node, 0);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  int32_t* output_data = output->data.i32;
  int32_t output_len = output->dims->data[0];

  // Fill output with input: first with the first tensor, then with the second
  // tensor up to the size of the output tensor.
  int cnt = 0;
  int i;
  for (i = 0; i < input1_len && cnt < output_len; i++, cnt++) {
    output_data[cnt] = input1_data[i];
  }
  if (cnt >= output_len) {
    return kAnetRuntimeOk;
  }

  for (i = 0; i < input2_len && cnt < output_len; i++, cnt++) {
    output_data[cnt] = input2_data[i];
  }
  if (cnt >= output_len) {
    return kAnetRuntimeOk;
  }

  for (; cnt < output_len; cnt++) {
    output_data[cnt] = 0;
  }
  return kAnetRuntimeOk;
}

bool PackerOp::freed_ = false;

const ANET_MICRO_RUNTIMERegistration* BroadcastAddOp::getRegistration() {
  return GetMutableRegistration();
}

ANET_MICRO_RUNTIMERegistration* BroadcastAddOp::GetMutableRegistration() {
  static ANET_MICRO_RUNTIMERegistration r;
  r.init = Init;
  r.prepare = Prepare;
  r.invoke = Invoke;
  return &r;
}

void* BroadcastAddOp::Init(AnetRuntimeContext* context, const char* buffer,
                           size_t length) {
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  weight_scratch_index_ = -1;

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  // Do nothing.
  return nullptr;
}

AnetRuntimeStatus BroadcastAddOp::Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input = micro_context->AllocateTempInputTensor(node, 0);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* weights = micro_context->AllocateTempInputTensor(node, 1);
  ANET_RUNTIME_ENSURE(context, weights != nullptr);
  AnetRuntimeTensor* output = micro_context->AllocateTempOutputTensor(node, 0);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, output->type);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, weights->type);
  ANET_RUNTIME_ENSURE(
      context, input->type == kAnetRuntimeFloat32 || input->type == kAnetRuntimeInt8 ||
                   input->type == kAnetRuntimeInt16 || input->type == kAnetRuntimeInt32 ||
                   input->type == kAnetRuntimeInt64);
  ANET_RUNTIME_ENSURE(context, input->quantization.type == kAnetRuntimeNoQuantization);
  ANET_RUNTIME_ENSURE(context, weights->quantization.type == kAnetRuntimeNoQuantization);
  ANET_RUNTIME_ENSURE(context, output->quantization.type == kAnetRuntimeNoQuantization);
  ANET_RUNTIME_ENSURE(context,
                 ElementCount(*weights->dims) == ElementCount(*output->dims));
  ANET_RUNTIME_ENSURE(context, ElementCount(*input->dims) == 1);
  ANET_RUNTIME_ENSURE(context, input->dims->size == 1);
  ANET_RUNTIME_ENSURE(context, weights->dims->size == 1);

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  // Compression scratch buffers.
  // These will only be allocated if the tensor is compressed.
  weight_scratch_index_ =
      micro_context->AllocateDecompressionScratchBuffer(node, 1);
  if (!micro_context->IsTensorCompressed(node, 1)) {
    ANET_RUNTIME_ENSURE(context, weight_scratch_index_ == -1);
  }

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(weights);
  micro_context->DeallocateTempAnetRuntimeTensor(output);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus BroadcastAddOp::Invoke(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input = anet_runtime::micro::GetEvalInput(context, node, 0);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  const AnetRuntimeEvalTensor* weights =
      anet_runtime::micro::GetEvalInput(context, node, 1);
  ANET_RUNTIME_ENSURE(context, weights != nullptr);
  AnetRuntimeEvalTensor* output = anet_runtime::micro::GetEvalOutput(context, node, 0);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  MicroContext* micro_context = GetMicroContext(context);

  const CompressionTensorData* weights_comp_td =
      micro_context->GetTensorCompressionData(node, 1);
  if (micro_context->IsTensorCompressed(node, 1)) {
    ANET_RUNTIME_ENSURE(context, weights_comp_td != nullptr);
  } else {
    ANET_RUNTIME_ENSURE(context, weights_comp_td == nullptr);
  }

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  switch (input->type) {
    case kAnetRuntimeFloat32: {
      BroadcastAdd(
          anet_runtime::micro::GetTensorData<float>(input)[0],
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorData<float>(
              micro_context, weights, weights_comp_td, weight_scratch_index_),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorData<float>(weights),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorData<float>(output),
          ElementCount(*output->dims));
    } break;

    case kAnetRuntimeInt8: {
      BroadcastAdd(
          anet_runtime::micro::GetTensorData<int8_t>(input)[0],
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorData<int8_t>(
              micro_context, weights, weights_comp_td, weight_scratch_index_),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorData<int8_t>(weights),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorData<int8_t>(output),
          ElementCount(*output->dims));
    } break;

    case kAnetRuntimeInt16: {
      BroadcastAdd(
          anet_runtime::micro::GetTensorData<int16_t>(input)[0],
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorData<int16_t>(
              micro_context, weights, weights_comp_td, weight_scratch_index_),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorData<int16_t>(weights),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorData<int16_t>(output),
          ElementCount(*output->dims));
    } break;

    case kAnetRuntimeInt32: {
      BroadcastAdd(
          anet_runtime::micro::GetTensorData<int32_t>(input)[0],
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorData<int32_t>(
              micro_context, weights, weights_comp_td, weight_scratch_index_),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorData<int32_t>(weights),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorData<int32_t>(output),
          ElementCount(*output->dims));
    } break;

    case kAnetRuntimeInt64: {
      BroadcastAdd(
          anet_runtime::micro::GetTensorData<int64_t>(input)[0],
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorData<int64_t>(
              micro_context, weights, weights_comp_td, weight_scratch_index_),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorData<int64_t>(weights),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorData<int64_t>(output),
          ElementCount(*output->dims));
    } break;

    default: {
      MicroPrintf("Input type %s (%d) not supported.",
                  AnetRuntimeTypeGetName(input->type), input->type);
      return kAnetRuntimeError;
    }
  }

  return kAnetRuntimeOk;
}

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

int BroadcastAddOp::weight_scratch_index_ = -1;

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

}  // namespace testing
}  // namespace anet_runtime
