#include <tuple>
#include <utility>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/decode_state.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_arena_constants.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_context.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

AnetRuntimeStatus SetOutputTensorData(AnetRuntimeContext* context, const AnetRuntimeNode* node,
                                 size_t tensor_output_index,
                                 AnetRuntimeTensor* output) {
  if (output->data.data != nullptr) {
    // If memory has already been assigned to the tensor, leave it be
    return kAnetRuntimeOk;
  }

  // If alternate decompression memory is available, set the tensor data
  // pointer now to preclude allocation by the memory planner.
  void* alternate_decompress_mem =
      GetMicroContext(context)->AllocateDecompressionMemory(
          output->bytes, MicroArenaBufferAlignment());
  if (alternate_decompress_mem != nullptr) {
    AnetRuntimeEvalTensor* output_eval =
        anet_runtime::micro::GetEvalOutput(context, node, tensor_output_index);
    ANET_RUNTIME_ENSURE(context, output_eval != nullptr);
    output_eval->data.data = alternate_decompress_mem;
    output->data.data = alternate_decompress_mem;
  }

  return kAnetRuntimeOk;
}

DecodeState* GetDecodeStateFromCustomRegistration(const AnetRuntimeContext* context,
                                                  uint8_t type) {
  const MicroContext* mc = GetMicroContext(context);
  const MicroContext::CustomDecodeRegistration* registrations;
  size_t registrations_count;
  std::tie(registrations, registrations_count) =
      mc->GetCustomDecodeRegistrations();
  if (registrations == nullptr) {
    return nullptr;
  }

  for (size_t i = 0; i < registrations_count; i++) {
    auto& reg = registrations[i];
    if (reg.type == type && reg.create_state != nullptr) {
      return reg.create_state(reg, *context, mc->GetAlternateProfiler());
    }
  }

  return nullptr;
}

AnetRuntimeStatus Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const size_t num_inputs = NumInputs(node);
  const size_t num_outputs = NumOutputs(node);
  ANET_RUNTIME_ENSURE(context, num_outputs > 0);
  ANET_RUNTIME_ENSURE_EQ(context, num_inputs, num_outputs * 2);

  MicroContext* const micro_context = GetMicroContext(context);

  node->user_data = micro_context->AllocatePersistentBuffer(
      num_outputs * sizeof(DecodeState*));
  ANET_RUNTIME_ENSURE(context, node->user_data != nullptr);
  DecodeState** const dsp_arr =
      reinterpret_cast<DecodeState**>(node->user_data);

  AnetRuntimeTensor* input = nullptr;
  AnetRuntimeTensor* ancillary = nullptr;
  AnetRuntimeTensor* output = nullptr;
  AnetRuntimeStatus status = kAnetRuntimeOk;

  micro_context->ResetDecompressionMemoryAllocations();

  for (size_t i = 0; i < num_inputs; i += 2) {
    input = micro_context->AllocateTempInputTensor(node, i);
    if (input == nullptr) {
      MicroPrintf("failed to allocate input tensor %u", i);
      status = kAnetRuntimeError;
      break;
    }
    ancillary = micro_context->AllocateTempInputTensor(node, i + 1);
    if (ancillary == nullptr) {
      MicroPrintf("failed to allocate ancillary tensor %u", i + 1);
      status = kAnetRuntimeError;
      break;
    }
    output = micro_context->AllocateTempOutputTensor(node, i / 2);
    if (output == nullptr) {
      MicroPrintf("failed to allocate output tensor %u", i / 2);
      status = kAnetRuntimeError;
      break;
    }

    ANET_RUNTIME_ENSURE(context, IsConstantTensor(input));
    ANET_RUNTIME_ENSURE(context, IsConstantTensor(ancillary));
    // The decode type and version are read from the ancillary data's header.
    ANET_RUNTIME_ENSURE(context,
                        ancillary->bytes >= DecodeState::kDcmSizeInBytes);

    if (DecodeState::Version(*ancillary) != 1) {
      MicroPrintf("version %u != 1", DecodeState::Version(*ancillary));
      status = kAnetRuntimeError;
      break;
    }

    DecodeState* dsp = nullptr;
    switch (DecodeState::Type(*ancillary)) {
      case DecodeState::kDcmTypeLUT:
        dsp = DecodeState::CreateDecodeStateLUT(
            context, micro_context->GetAlternateProfiler());
        break;
      case DecodeState::kDcmTypePrune:
        dsp = DecodeState::CreateDecodeStatePrune(
            context, micro_context->GetAlternateProfiler());
        break;
      case DecodeState::kDcmTypeHuffman:
        dsp = DecodeState::CreateDecodeStateHuffman(
            context, micro_context->GetAlternateProfiler());
        break;
      default:
        uint32_t type = DecodeState::Type(*ancillary);
        if (type >= DecodeState::kDcmTypeCustomFirst &&
            type <= DecodeState::kDcmTypeCustomLast) {
          dsp = GetDecodeStateFromCustomRegistration(context, type);
        } else {
          MicroPrintf("unsupported decode type %u", type);
        }
        break;
    }

    if (dsp != nullptr) {
      status = SetOutputTensorData(context, node, i / 2, output);
      if (status != kAnetRuntimeOk) {
        break;
      }
      status = dsp->Setup(*input, *ancillary, *output);
      if (status != kAnetRuntimeOk) {
        break;
      }
      dsp_arr[i / 2] = dsp;
    } else {
      MicroPrintf("failed to allocate DecodeState[%u]", i / 2);
      status = kAnetRuntimeError;
      break;
    }

    micro_context->DeallocateTempAnetRuntimeTensor(input);
    micro_context->DeallocateTempAnetRuntimeTensor(ancillary);
    micro_context->DeallocateTempAnetRuntimeTensor(output);
    input = nullptr;
    ancillary = nullptr;
    output = nullptr;
  }

  if (input != nullptr) {
    micro_context->DeallocateTempAnetRuntimeTensor(input);
  }
  if (ancillary != nullptr) {
    micro_context->DeallocateTempAnetRuntimeTensor(ancillary);
  }
  if (output != nullptr) {
    micro_context->DeallocateTempAnetRuntimeTensor(output);
  }

  return status;
}

AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const size_t num_inputs = NumInputs(node);
  DecodeState** const dsp_arr =
      reinterpret_cast<DecodeState**>(node->user_data);

  for (size_t i = 0; i < num_inputs; i += 2) {
    const AnetRuntimeEvalTensor* input =
        anet_runtime::micro::GetEvalInput(context, node, i);
    ANET_RUNTIME_ENSURE(context, input != nullptr);
    const AnetRuntimeEvalTensor* ancillary =
        anet_runtime::micro::GetEvalInput(context, node, i + 1);
    ANET_RUNTIME_ENSURE(context, ancillary != nullptr);
    const AnetRuntimeEvalTensor* output =
        anet_runtime::micro::GetEvalOutput(context, node, i / 2);
    ANET_RUNTIME_ENSURE(context, output != nullptr);

    AnetRuntimeStatus status = dsp_arr[i / 2]->Decode(*input, *ancillary, *output);
    ANET_RUNTIME_ENSURE(context, status == kAnetRuntimeOk);
  }

  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_DECODE() {
  return anet_runtime::micro::RegisterOp(nullptr, Prepare, Eval);
}

}  // namespace micro
}  // namespace anet_runtime
