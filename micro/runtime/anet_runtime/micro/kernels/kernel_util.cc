#include "anet_runtime/micro/kernels/kernel_util.h"

#include <algorithm>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <limits>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/cppmath.h"
#include "anet_runtime/micro/kernels/internal/portable_tensor_utils.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/kernels/internal/memory_copy.h"

namespace anet_runtime {
namespace micro {

namespace {

int ValidateTensorIndexing(const AnetRuntimeContext* context, int index,
                           int max_size, const int* tensor_indices) {
  if (index >= 0 && index < max_size) {
    const int tensor_index = tensor_indices[index];
    if (tensor_index != kAnetRuntimeOptionalTensor) {
      return tensor_index;
    }
  }
  return -1;
}

inline AnetRuntimeStatus Quantize(AnetRuntimeContext* context, float scale,
                             int32_t zero_point, float f, int32_t& q) {
  const float tmp = AnetRuntimeRound(f / scale);
  const bool no_integer_overflow_from_quantization =
      (tmp >= static_cast<float>(std::numeric_limits<int32_t>::min()) &&
       tmp <= static_cast<float>(std::numeric_limits<int32_t>::max()));
  ANET_RUNTIME_ENSURE(context, no_integer_overflow_from_quantization);
  q = zero_point + static_cast<int32_t>(tmp);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus CalculateActivationRangeQuantizedImpl(
    AnetRuntimeContext* context, AnetRuntimeFusedActivation activation, int32_t qmin,
    int32_t qmax, AnetRuntimeTensor* output, int32_t* act_min, int32_t* act_max) {
  const auto scale = output->params.scale;
  const auto zero_point = output->params.zero_point;

  int32_t tmp_q;
  if (activation == kAnetRuntimeActRelu) {
    ANET_RUNTIME_ENSURE_OK(context,
                      Quantize(context, scale, zero_point, 0.0, tmp_q));
    *act_min = std::max(qmin, tmp_q);
    *act_max = qmax;
  } else if (activation == kAnetRuntimeActRelu6) {
    ANET_RUNTIME_ENSURE_OK(context,
                      Quantize(context, scale, zero_point, 0.0, tmp_q));
    *act_min = std::max(qmin, tmp_q);
    ANET_RUNTIME_ENSURE_OK(context,
                      Quantize(context, scale, zero_point, 6.0, tmp_q));
    *act_max = std::min(qmax, tmp_q);
  } else if (activation == kAnetRuntimeActReluN1To1) {
    ANET_RUNTIME_ENSURE_OK(context,
                      Quantize(context, scale, zero_point, -1.0, tmp_q));
    *act_min = std::max(qmin, tmp_q);
    ANET_RUNTIME_ENSURE_OK(context,
                      Quantize(context, scale, zero_point, 1.0, tmp_q));
    *act_max = std::min(qmax, tmp_q);
  } else {
    *act_min = qmin;
    *act_max = qmax;
  }
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration RegisterOp(
    void* (*init)(AnetRuntimeContext* context, const char* buffer, size_t length),
    AnetRuntimeStatus (*prepare)(AnetRuntimeContext* context, AnetRuntimeNode* node),
    AnetRuntimeStatus (*invoke)(AnetRuntimeContext* context, AnetRuntimeNode* node),
    void (*free)(AnetRuntimeContext* context, void* buffer),
    void (*reset)(AnetRuntimeContext* context, void* buffer)) {
  return {/*init=*/init,
          /*free=*/free,
          /*prepare=*/prepare,
          /*invoke=*/invoke,
          /*reset*/ reset,
          /*builtin_code=*/0,
          /*custom_name=*/nullptr};
}

ANET_MICRO_RUNTIMEInferenceRegistration RegisterOp(
    AnetRuntimeStatus (*invoke)(AnetRuntimeContext* context, AnetRuntimeNode* node),
    void (*reset)(AnetRuntimeContext* context, void* buffer)) {
  return {
      /*invoke=*/invoke,
      /*reset*/ reset,
  };
}

// Returns a mutable tensor for a given input index. is_variable must be checked
// during prepare when the full AnetRuntimeTensor is available.
AnetRuntimeEvalTensor* GetMutableEvalInput(const AnetRuntimeContext* context,
                                      const AnetRuntimeNode* node, int index) {
  ANET_RUNTIME_DCHECK(context != nullptr);
  ANET_RUNTIME_DCHECK(node != nullptr);
  const int tensor_index = ValidateTensorIndexing(
      context, index, node->inputs->size, node->inputs->data);

  if (tensor_index < 0) {
    return nullptr;
  }

  return context->GetEvalTensor(context, node->inputs->data[index]);
}

// Returns the AnetRuntimeEvalTensor struct for a given input index in a node.
const AnetRuntimeEvalTensor* GetEvalInput(const AnetRuntimeContext* context,
                                     const AnetRuntimeNode* node, int index) {
  return GetMutableEvalInput(context, node, index);
}

// Returns the AnetRuntimeEvalTensor struct for a given output index in a node.
AnetRuntimeEvalTensor* GetEvalOutput(const AnetRuntimeContext* context,
                                const AnetRuntimeNode* node, int index) {
  ANET_RUNTIME_DCHECK(context != nullptr);
  ANET_RUNTIME_DCHECK(node != nullptr);
  return context->GetEvalTensor(context, node->outputs->data[index]);
}

bool HaveSameShapes(const AnetRuntimeEvalTensor* input1,
                    const AnetRuntimeEvalTensor* input2) {
  ANET_RUNTIME_DCHECK(input1 != nullptr);
  ANET_RUNTIME_DCHECK(input2 != nullptr);
  return AnetRuntimeIntArrayEqual(input1->dims, input2->dims);
}

const RuntimeShape GetTensorShape(const AnetRuntimeEvalTensor* tensor) {
  if (tensor == nullptr || tensor->dims == nullptr) {
    return RuntimeShape();
  }
  AnetRuntimeIntArray* dims = tensor->dims;
  const int dims_size = dims->size;
  const int32_t* dims_data = reinterpret_cast<const int32_t*>(dims->data);
  return RuntimeShape(dims_size, dims_data);
}

PaddingType RuntimePaddingType(AnetRuntimePadding padding) {
  switch (padding) {
    case AnetRuntimePadding::kAnetRuntimePaddingSame:
      return PaddingType::kSame;
    case AnetRuntimePadding::kAnetRuntimePaddingValid:
      return PaddingType::kValid;
    case AnetRuntimePadding::kAnetRuntimePaddingUnknown:
    default:
      return PaddingType::kNone;
  }
}

// Relocate tensor dims from FlatBuffer to the persistent storage arena.
// The old dims data is copied to the new storage area.
// The tensor and eval_tensor must be the same tensor.
// Only use during Prepare phase.
AnetRuntimeStatus CreateWritableTensorDimsWithCopy(AnetRuntimeContext* context,
                                              AnetRuntimeTensor* tensor,
                                              AnetRuntimeEvalTensor* eval_tensor) {
  ANET_RUNTIME_ENSURE(context, tensor != nullptr);
  ANET_RUNTIME_ENSURE(context, eval_tensor != nullptr);
  int ranks = tensor->dims->size;
  size_t alloc_size = AnetRuntimeIntArrayGetSizeInBytes(ranks);
  AnetRuntimeIntArray* new_dims = static_cast<AnetRuntimeIntArray*>(
      context->AllocatePersistentBuffer(context, alloc_size));
  AnetRuntimeIntArray* old_dims = tensor->dims;
  new_dims->size = ranks;
  tensor->dims = new_dims;
  eval_tensor->dims = new_dims;
  for (int i = 0; i < ranks; i++) {
    new_dims->data[i] = old_dims->data[i];
  }

  return kAnetRuntimeOk;
}

// Verify that both tensors have the same type and size, then return the size
// of both tensors in bytes if they are the same, or -1 if they are different.
size_t ValidateAndGetTensorSizes(const AnetRuntimeEvalTensor* tensor1,
                                 const AnetRuntimeEvalTensor* tensor2) {
  ANET_RUNTIME_DCHECK(tensor1->type == tensor2->type);
  size_t tensor1_size = 0;
  size_t tensor2_size = 0;
  AnetRuntimeEvalTensorByteLength(tensor1, &tensor1_size);
  AnetRuntimeEvalTensorByteLength(tensor2, &tensor2_size);
  return (tensor1_size == tensor2_size) ? tensor1_size : -1;
}

AnetRuntimeStatus CopyOpInputsToOpOutputs(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE(context, node->inputs->size == node->outputs->size);
  for (int i = 0; i < node->inputs->size; i++) {
    const AnetRuntimeEvalTensor* input =
        anet_runtime::micro::GetEvalInput(context, node, i);
    AnetRuntimeEvalTensor* output = anet_runtime::micro::GetEvalOutput(context, node, i);
    int bytes = ValidateAndGetTensorSizes(input, output);
    ANET_RUNTIME_ENSURE(context, bytes >= 0);
    // Don't copy if the tensors share memory
    if (output->data.data != input->data.data) {
      anet_runtime::micro::CopyBytes(output->data.data, input->data.data, bytes);
    }
  }
  return kAnetRuntimeOk;
}

//  Args:
//    1. int8_t tensor_data - int8_t buffer of unknown size who's data you'd
//    like
//  to print
//    2. int n_btyes -  a small int representing number of bytes you want to
//    print
//  to debug output. It should always be <= tensor_data's size.
//    3. prefix - optional message you'd like to print before printing bytes
//
//  Purpose:
//    Function takes in parameters above and prints n_bytes bytes from the
//  tensor_data buffer. This can be use to debug  the output of a model and it's
//  op.

void PrintNBytes(const int8_t* tensor_data, int n_bytes, const char* prefix) {
  if (prefix != nullptr) {
    MicroPrintf("%s", prefix);
  }

  for (int i = 0; i < n_bytes; ++i) {
    MicroPrintf(" %x", tensor_data[i]);
  }
  MicroPrintf("\n");
}

// same as the PrintNBytes above but the buffer needs to be extracted out of the
// AnetRuntimeEvalTensor*
void PrintNBytes(const AnetRuntimeEvalTensor* tensor, int n_bytes,
                 const char* prefix) {
  const int8_t* tensor_data = anet_runtime::micro::GetTensorData<int8_t>(tensor);
  PrintNBytes(tensor_data, n_bytes, prefix);
}

// same as the PrintNBytes above but the buffer needs to be extracted out of the
// AnetRuntimeEvalTensor*
void PrintNBytes(const AnetRuntimeTensor* tensor, int n_bytes, const char* prefix) {
  const int8_t* tensor_data = anet_runtime::micro::GetTensorData<int8_t>(tensor);
  PrintNBytes(tensor_data, n_bytes, prefix);
}

AnetRuntimeStatus CopyOpInputsToSubgraphInputs(AnetRuntimeContext* context,
                                          AnetRuntimeNode* node,
                                          MicroGraph* graph_info,
                                          int subgraph_idx,
                                          int first_tensor_idx) {
  ANET_RUNTIME_ENSURE(context,
                 static_cast<size_t>(node->inputs->size - first_tensor_idx) ==
                     graph_info->NumSubgraphInputs(subgraph_idx));
  for (int i = 0; i < node->inputs->size - first_tensor_idx; i++) {
    const AnetRuntimeEvalTensor* input =
        anet_runtime::micro::GetEvalInput(context, node, i + first_tensor_idx);
    AnetRuntimeEvalTensor* subgraph_input =
        graph_info->GetSubgraphInput(subgraph_idx, i);
    int bytes = ValidateAndGetTensorSizes(input, subgraph_input);
    ANET_RUNTIME_ENSURE(context, bytes >= 0);
    // Don't copy if the tensors share memory
    if (subgraph_input->data.data != input->data.data) {
      anet_runtime::micro::CopyBytes(subgraph_input->data.data, input->data.data, bytes);
    }
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus CopyOpOutputsToSubgraphInputs(AnetRuntimeContext* context,
                                           AnetRuntimeNode* node,
                                           MicroGraph* graph_info,
                                           int subgraph_idx) {
  ANET_RUNTIME_ENSURE(context, static_cast<size_t>(node->outputs->size) ==
                              graph_info->NumSubgraphInputs(subgraph_idx));
  for (int i = 0; i < node->outputs->size; i++) {
    AnetRuntimeEvalTensor* output = anet_runtime::micro::GetEvalOutput(context, node, i);
    AnetRuntimeEvalTensor* subgraph_input =
        graph_info->GetSubgraphInput(subgraph_idx, i);
    int bytes = ValidateAndGetTensorSizes(output, subgraph_input);
    ANET_RUNTIME_ENSURE(context, bytes >= 0);
    // Don't copy if the tensors share memory
    if (subgraph_input->data.data != output->data.data) {
      anet_runtime::micro::CopyBytes(subgraph_input->data.data, output->data.data, bytes);
    }
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus CopySubgraphOutputsToOpOutputs(AnetRuntimeContext* context,
                                            AnetRuntimeNode* node,
                                            MicroGraph* graph_info,
                                            int subgraph_idx) {
  if (graph_info->NumSubgraphOutputs(subgraph_idx) == 0) return kAnetRuntimeOk;
  ANET_RUNTIME_ENSURE(context, static_cast<size_t>(node->outputs->size) ==
                              graph_info->NumSubgraphOutputs(subgraph_idx));
  for (int i = 0; i < node->outputs->size; i++) {
    AnetRuntimeEvalTensor* output = anet_runtime::micro::GetEvalOutput(context, node, i);
    AnetRuntimeEvalTensor* subgraph_output =
        graph_info->GetSubgraphOutput(subgraph_idx, i);
    int bytes = ValidateAndGetTensorSizes(output, subgraph_output);
    ANET_RUNTIME_ENSURE(context, bytes >= 0);
    // Don't copy if the tensors share memory
    if (output->data.data != subgraph_output->data.data) {
      anet_runtime::micro::CopyBytes(output->data.data, subgraph_output->data.data, bytes);
    }
  }
  return kAnetRuntimeOk;
}

AnetRuntimeEvalTensor MakeUnpackedInt4Tensor(AnetRuntimeContext* context,
                                        int scratch_buffer_index,
                                        const AnetRuntimeEvalTensor* tensor) {
  if (tensor->type != kAnetRuntimeInt4) {
    return *tensor;
  }

  AnetRuntimeEvalTensor new_tensor;
  new_tensor.data.data = static_cast<int8_t*>(
      context->GetScratchBuffer(context, scratch_buffer_index));
  new_tensor.dims = tensor->dims;
  new_tensor.type = kAnetRuntimeInt8;
  anet_runtime::micro::tensor_utils::UnpackDenseInt4IntoInt8(
      anet_runtime::micro::GetTensorData<int8_t>(tensor),
      anet_runtime::micro::GetTensorShape(tensor).FlatSize(),
      anet_runtime::micro::GetTensorData<int8_t>(&new_tensor));
  return new_tensor;
}

// Per-axis
AnetRuntimeStatus PopulateConvolutionQuantizationParams(
    AnetRuntimeContext* context, const AnetRuntimeTensor* input,
    const AnetRuntimeTensor* filter, const AnetRuntimeTensor* bias, AnetRuntimeTensor* output,
    const AnetRuntimeFusedActivation& activation, int32_t* multiplier, int* shift,
    int32_t* output_activation_min, int32_t* output_activation_max,
    int32_t* per_channel_multiplier, int32_t* per_channel_shift) {
  const auto* affine_quantization =
      reinterpret_cast<AnetRuntimeAffineQuantization*>(filter->quantization.params);
  return PopulateConvolutionQuantizationParams(
      context, input, filter, bias, output, activation, multiplier, shift,
      output_activation_min, output_activation_max, per_channel_multiplier,
      per_channel_shift, affine_quantization->scale->size);
}

// Per-axis & per-tensor
AnetRuntimeStatus PopulateConvolutionQuantizationParams(
    AnetRuntimeContext* context, const AnetRuntimeTensor* input,
    const AnetRuntimeTensor* filter, const AnetRuntimeTensor* bias, AnetRuntimeTensor* output,
    const AnetRuntimeFusedActivation& activation, int32_t* multiplier, int* shift,
    int32_t* output_activation_min, int32_t* output_activation_max,
    int32_t* per_channel_multiplier, int32_t* per_channel_shift,
    int num_channels) {
  ANET_RUNTIME_ENSURE_EQ(context, input->quantization.type,
                    kAnetRuntimeAffineQuantization);
  ANET_RUNTIME_ENSURE_EQ(context, filter->quantization.type,
                    kAnetRuntimeAffineQuantization);
  // TODO(jianlijianli): Enable bias type check and bias scale == input scale
  // * filter scale for each channel in affine quantization once bias
  // quantization is properly populated.
  // ANET_RUNTIME_ENSURE_EQ(context, bias->quantization.type,
  // kAnetRuntimeAffineQuantization);

  // Check data type.
  const auto* affine_quantization =
      reinterpret_cast<AnetRuntimeAffineQuantization*>(filter->quantization.params);
  ANET_RUNTIME_ENSURE(context, affine_quantization);
  ANET_RUNTIME_ENSURE(context, affine_quantization->scale);
  const bool is_per_channel = affine_quantization->scale->size > 1;
  if (is_per_channel) {
    //  Currently only Int8/Int16 is supported for per channel quantization.
    ANET_RUNTIME_ENSURE(context,
                   input->type == kAnetRuntimeInt8 || input->type == kAnetRuntimeInt16);
    ANET_RUNTIME_ENSURE(context,
                   filter->type == kAnetRuntimeInt8 || filter->type == kAnetRuntimeInt4);
    ANET_RUNTIME_ENSURE_EQ(context, affine_quantization->scale->size, num_channels);
    ANET_RUNTIME_ENSURE_EQ(
        context, num_channels,
        filter->dims->data[affine_quantization->quantized_dimension]);
  }

  // Populate multiplier and shift using affine quantization.
  const float input_scale = input->params.scale;
  const float output_scale = output->params.scale;
  const float* filter_scales = affine_quantization->scale->data;
  for (int i = 0; i < num_channels; ++i) {
    // If per-tensor quantization parameter is specified, broadcast it along the
    // quantization dimension (channels_out).
    const float scale = is_per_channel ? filter_scales[i] : filter_scales[0];
    const double filter_scale = static_cast<double>(scale);
    const double effective_output_scale = static_cast<double>(input_scale) *
                                          filter_scale /
                                          static_cast<double>(output_scale);
    int32_t significand;
    int channel_shift;
    ANET_RUNTIME_ENSURE_STATUS(anet_runtime::micro::QuantizeMultiplier(
        effective_output_scale, &significand, &channel_shift));
    per_channel_multiplier[i] = significand;
    per_channel_shift[i] = channel_shift;
  }

  // Populate scalar quantization parameters.
  // This check on legacy quantization parameters is kept only for backward
  // compatibility.
  if (input->type == kAnetRuntimeUInt8) {
    // Check bias scale == input scale * filter scale.
    double real_multiplier = 0.0;
    ANET_RUNTIME_ENSURE_STATUS(GetQuantizedConvolutionMultipler(
        context, input, filter, bias, output, &real_multiplier));
    int exponent;

    // Populate quantization parameters with multiplier and shift.
    ANET_RUNTIME_ENSURE_STATUS(anet_runtime::micro::QuantizeMultiplier(
        real_multiplier, multiplier, &exponent));
    *shift = -exponent;
  }
  if (input->type == kAnetRuntimeInt8 || input->type == kAnetRuntimeUInt8 ||
      input->type == kAnetRuntimeInt16) {
    ANET_RUNTIME_ENSURE_STATUS(CalculateActivationRangeQuantized(
        context, activation, output, output_activation_min,
        output_activation_max));
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus GetQuantizedConvolutionMultipler(AnetRuntimeContext* context,
                                              const AnetRuntimeTensor* input,
                                              const AnetRuntimeTensor* filter,
                                              const AnetRuntimeTensor* bias,
                                              AnetRuntimeTensor* output,
                                              double* multiplier) {
  const double input_product_scale = static_cast<double>(input->params.scale) *
                                     static_cast<double>(filter->params.scale);
  // The following conditions must be guaranteed by the training pipeline.
  if (bias) {
    const double bias_scale = static_cast<double>(bias->params.scale);
    // Here we're making sure the input_product_scale & bias_scale are about the
    // same. Since we have:
    // (output - output_zp) * output_scale =
    // input_product_scale * input_product + bias * bias_scale ---- (0)
    //
    // (0) equals:
    // (input_product + bias) * input_product_scale ----- (1)
    //           +
    // bias * (bias_scale - input_product_scale)   ------ (2)
    //
    // For the real kernel computation, we're doing (1), so we really need to
    // make sure (2) has minimum impact on the output, so:
    // bias * (bias_scale - input_product_scale) / output_scale should be
    // a small number for an integer.
    // Since normally bias should be within a small range.
    // We should expect (bias_scale - input_product_scale) / output_scale to
    // be a small number like 0.02.
    const double scale_diff = std::abs(input_product_scale - bias_scale);
    const double output_scale = static_cast<double>(output->params.scale);

    ANET_RUNTIME_ENSURE(context, scale_diff / output_scale <= 0.02);
  }
  return GetQuantizedConvolutionMultipler(context, input, filter, output,
                                          multiplier);
}

AnetRuntimeStatus GetQuantizedConvolutionMultipler(AnetRuntimeContext* context,
                                              const AnetRuntimeTensor* input,
                                              const AnetRuntimeTensor* filter,
                                              AnetRuntimeTensor* output,
                                              double* multiplier) {
  const double input_product_scale = static_cast<double>(input->params.scale) *
                                     static_cast<double>(filter->params.scale);
  ANET_RUNTIME_ENSURE(context, input_product_scale >= 0);
  *multiplier = input_product_scale / static_cast<double>(output->params.scale);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus CalculateActivationRangeQuantized(AnetRuntimeContext* context,
                                               AnetRuntimeFusedActivation activation,
                                               AnetRuntimeTensor* output,
                                               int32_t* act_min,
                                               int32_t* act_max) {
  int32_t qmin = 0;
  int32_t qmax = 0;
  if (output->type == kAnetRuntimeUInt8) {
    qmin = std::numeric_limits<uint8_t>::min();
    qmax = std::numeric_limits<uint8_t>::max();
  } else if (output->type == kAnetRuntimeInt8) {
    // NOLINTNEXTLINE(bugprone-signed-char-misuse)
    qmin = std::numeric_limits<int8_t>::min();
    // NOLINTNEXTLINE(bugprone-signed-char-misuse)
    qmax = std::numeric_limits<int8_t>::max();
  } else if (output->type == kAnetRuntimeInt16) {
    qmin = std::numeric_limits<int16_t>::min();
    qmax = std::numeric_limits<int16_t>::max();
  } else {
    ANET_RUNTIME_ENSURE(context, false);
  }

  return CalculateActivationRangeQuantizedImpl(context, activation, qmin, qmax,
                                               output, act_min, act_max);
}

bool HaveSameShapes(const AnetRuntimeTensor* input1, const AnetRuntimeTensor* input2) {
  return AnetRuntimeIntArrayEqual(input1->dims, input2->dims);
}

AnetRuntimeStatus CheckBroadcastOutputShape(AnetRuntimeContext* context,
                                            const AnetRuntimeTensor* input1,
                                            const AnetRuntimeTensor* input2,
                                            const AnetRuntimeTensor* output) {
  const int input1_rank = NumDimensions(input1);
  const int input2_rank = NumDimensions(input2);
  const int output_rank = NumDimensions(output);
  const int broadcast_rank =
      std::max(output_rank, std::max(input1_rank, input2_rank));
  for (int from_innermost = 1; from_innermost <= broadcast_rank;
       ++from_innermost) {
    const int input1_dim =
        from_innermost <= input1_rank
            ? SizeOfDimension(input1, input1_rank - from_innermost)
            : 1;
    const int input2_dim =
        from_innermost <= input2_rank
            ? SizeOfDimension(input2, input2_rank - from_innermost)
            : 1;
    const int output_dim =
        from_innermost <= output_rank
            ? SizeOfDimension(output, output_rank - from_innermost)
            : 1;
    ANET_RUNTIME_ENSURE(context, input1_dim == input2_dim || input1_dim == 1 ||
                                     input2_dim == 1);
    const int broadcast_dim = input1_dim == 1 ? input2_dim : input1_dim;
    ANET_RUNTIME_ENSURE_EQ(context, output_dim, broadcast_dim);
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus CheckElementwiseOutputShape(AnetRuntimeContext* context,
                                              const AnetRuntimeTensor* input,
                                              const AnetRuntimeTensor* output) {
  ANET_RUNTIME_ENSURE(context, NumElements(input) == NumElements(output));
  return kAnetRuntimeOk;
}

AnetRuntimeStatus CheckComputedOutputShape(AnetRuntimeContext* context,
                                           const AnetRuntimeTensor* output,
                                           int computed_rank,
                                           const int* computed_dims) {
  ANET_RUNTIME_ENSURE(context, computed_rank <= NumDimensions(output));
  const int64_t output_elements = NumElements(output);
  bool has_empty_dimension = false;
  for (int i = 0; i < computed_rank; ++i) {
    ANET_RUNTIME_ENSURE(context, computed_dims[i] >= 0);
    has_empty_dimension = has_empty_dimension || computed_dims[i] == 0;
  }
  // A model shape without elements leaves the shape to the kernel; the buffer
  // is then planned from the computed shape and the API exposes no bytes.
  if (output_elements == 0) {
    return kAnetRuntimeOk;
  }
  ANET_RUNTIME_ENSURE(context, !has_empty_dimension);
  // Bounded at every step so the product cannot overflow.
  int64_t computed_elements = 1;
  for (int i = 0; i < computed_rank; ++i) {
    computed_elements *= computed_dims[i];
    ANET_RUNTIME_ENSURE(context, computed_elements <= output_elements);
  }
  ANET_RUNTIME_ENSURE(context, computed_elements == output_elements);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus CheckSpaceBatchShapes(AnetRuntimeContext* context,
                                        const AnetRuntimeTensor* space,
                                        const AnetRuntimeTensor* batch,
                                        const AnetRuntimeTensor* block_shape,
                                        const AnetRuntimeTensor* paddings) {
  const int rank = NumDimensions(space);
  ANET_RUNTIME_ENSURE(context, rank == 3 || rank == 4);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(batch), rank);
  const int spatial_rank = rank - 2;
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, block_shape->type, kAnetRuntimeInt32);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, paddings->type, kAnetRuntimeInt32);
  ANET_RUNTIME_ENSURE_EQ(context, NumElements(block_shape), spatial_rank);
  ANET_RUNTIME_ENSURE_EQ(context, NumElements(paddings), 2 * spatial_rank);
  ANET_RUNTIME_ENSURE(context, block_shape->data.raw != nullptr &&
                                   paddings->data.raw != nullptr);
  const int32_t* block = GetTensorData<int32_t>(block_shape);
  const int32_t* padding = GetTensorData<int32_t>(paddings);
  int64_t block_product = 1;
  for (int i = 0; i < spatial_rank; ++i) {
    ANET_RUNTIME_ENSURE(context, block[i] >= 1);
    ANET_RUNTIME_ENSURE(context,
                        padding[2 * i] >= 0 && padding[2 * i + 1] >= 0);
    const int64_t padded_size =
        static_cast<int64_t>(SizeOfDimension(space, i + 1)) + padding[2 * i] +
        padding[2 * i + 1];
    const int64_t blocked_size =
        static_cast<int64_t>(SizeOfDimension(batch, i + 1)) * block[i];
    ANET_RUNTIME_ENSURE(context, padded_size == blocked_size);
    // The evaluation computes positions in the padded space as int.
    ANET_RUNTIME_ENSURE(context,
                        padded_size <= std::numeric_limits<int32_t>::max());
    block_product *= block[i];
    ANET_RUNTIME_ENSURE(context,
                        block_product <= std::numeric_limits<int32_t>::max());
  }
  ANET_RUNTIME_ENSURE(context, static_cast<int64_t>(SizeOfDimension(space, 0)) *
                                       block_product ==
                                   SizeOfDimension(batch, 0));
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(space, rank - 1),
                         SizeOfDimension(batch, rank - 1));
  return kAnetRuntimeOk;
}

AnetRuntimeStatus CheckTransposeConvShapes(AnetRuntimeContext* context,
                                           const AnetRuntimeTensor* input,
                                           const AnetRuntimeTensor* filter,
                                           const AnetRuntimeTensor* bias,
                                           const AnetRuntimeTensor* output) {
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input), 4);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(filter), 4);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(output), 4);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, input->type);
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(input, 0),
                         SizeOfDimension(output, 0));
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(filter, 0),
                         SizeOfDimension(output, 3));
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(filter, 3),
                         SizeOfDimension(input, 3));
  if (bias != nullptr) {
    ANET_RUNTIME_ENSURE(context,
                        NumElements(bias) == SizeOfDimension(output, 3));
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus PrepareSameTypeElementwise(AnetRuntimeContext* context,
                                             AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);
  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input = micro_context->AllocateTempInputTensor(node, 0);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* output = micro_context->AllocateTempOutputTensor(node, 0);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, output->type);
  ANET_RUNTIME_ENSURE_STATUS(
      CheckElementwiseOutputShape(context, input, output));
  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus CheckedShapeProduct(AnetRuntimeContext* context,
                                 std::initializer_list<int> dims,
                                 const char* error_message, size_t& product) {
  return CheckedShapeProduct(context, dims.begin(), dims.size(), error_message,
                             product);
}

AnetRuntimeStatus CheckedShapeProduct(AnetRuntimeContext* context, const int* dims,
                                 int count, const char* error_message,
                                 size_t& product) {
  ANET_RUNTIME_ENSURE(context, count >= 0);
  ANET_RUNTIME_ENSURE(context, dims != nullptr || count == 0);
  size_t checked_count = 1;
  for (int i = 0; i < count; ++i) {
    const int d = dims[i];
    ANET_RUNTIME_ENSURE_MSG(context, d >= 0, "Encountered a negative dimension.");
    ANET_RUNTIME_ENSURE_MSG(
        context,
        checked_count == 0 ||
            static_cast<size_t>(d) <=
                std::numeric_limits<size_t>::max() / checked_count,
        "%s", error_message);
    checked_count *= d;
  }
  product = checked_count;
  return kAnetRuntimeOk;
}

AnetRuntimeStatus CheckedShapeProductToInt(AnetRuntimeContext* context,
                                      std::initializer_list<int> dims,
                                      const char* error_message, int& product) {
  size_t checked_count = 1;
  for (const int d : dims) {
    ANET_RUNTIME_ENSURE_MSG(context, d >= 0, "Encountered a negative dimension.");
    ANET_RUNTIME_ENSURE_MSG(
        context,
        checked_count == 0 ||
            static_cast<size_t>(d) <=
                std::numeric_limits<size_t>::max() / checked_count,
        "%s", error_message);
    checked_count *= d;
  }
  ANET_RUNTIME_ENSURE_MSG(
      context,
      checked_count <= static_cast<size_t>(std::numeric_limits<int>::max()),
      "%s", error_message);
  product = static_cast<int>(checked_count);
  return kAnetRuntimeOk;
}

}  // namespace micro
}  // namespace anet_runtime
