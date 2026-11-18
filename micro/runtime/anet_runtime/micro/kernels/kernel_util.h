#ifndef ANET_RUNTIME_MICRO_KERNELS_KERNEL_UTIL_H_
#define ANET_RUNTIME_MICRO_KERNELS_KERNEL_UTIL_H_

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_context.h"

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

#include "anet_runtime/micro/micro_arena_constants.h"
#include "anet_runtime/micro/micro_utils.h"

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

namespace anet_runtime {
namespace micro {

ANET_MICRO_RUNTIMERegistration RegisterOp(
    void* (*init)(AnetRuntimeContext* context, const char* buffer, size_t length),
    AnetRuntimeStatus (*prepare)(AnetRuntimeContext* context, AnetRuntimeNode* node),
    AnetRuntimeStatus (*invoke)(AnetRuntimeContext* context, AnetRuntimeNode* node),
    void (*free)(AnetRuntimeContext* context, void* buffer) = nullptr,
    void (*reset)(AnetRuntimeContext* context, void* buffer) = nullptr);

ANET_MICRO_RUNTIMEInferenceRegistration RegisterOp(
    AnetRuntimeStatus (*invoke)(AnetRuntimeContext* context, AnetRuntimeNode* node),
    void (*reset)(AnetRuntimeContext* context, void* buffer) = nullptr);

// Prints out n bytes in a int8_t buffer as hex
void PrintNBytes(const int8_t* tensor_data, int n_bytes,
                 const char* prefix = nullptr);

// Prints out the n bytes in a AnetRuntimeEvalTensor as hex
void PrintNBytes(const AnetRuntimeEvalTensor* tensor, int n_bytes,
                 const char* prefix = nullptr);

// Prints out n bytes in a AnetRuntimeTensor as hex
void PrintNBytes(const AnetRuntimeTensor* tensor, int n_bytes,
                 const char* prefix = nullptr);

// Returns a mutable tensor for a given input index. is_variable must be checked
// during prepare when the full AnetRuntimeTensor is available.
AnetRuntimeEvalTensor* GetMutableEvalInput(const AnetRuntimeContext* context,
                                      const AnetRuntimeNode* node, int index);

// Returns the AnetRuntimeEvalTensor struct for a given input index in a node.
const AnetRuntimeEvalTensor* GetEvalInput(const AnetRuntimeContext* context,
                                     const AnetRuntimeNode* node, int index);

// Returns the AnetRuntimeEvalTensor struct for a given output index in a node.
AnetRuntimeEvalTensor* GetEvalOutput(const AnetRuntimeContext* context,
                                const AnetRuntimeNode* node, int index);

// Returns data for a AnetRuntimeEvalTensor struct that are expected to exist.
template <typename T>
T* GetTensorData(AnetRuntimeEvalTensor* tensor) {
  ANET_RUNTIME_DCHECK(tensor != nullptr);
  return reinterpret_cast<T*>(tensor->data.raw);
}

// Returns const data for a AnetRuntimeEvalTensor struct that are expected to exist.
template <typename T>
const T* GetTensorData(const AnetRuntimeEvalTensor* tensor) {
  ANET_RUNTIME_DCHECK(tensor != nullptr);
  return reinterpret_cast<const T*>(tensor->data.raw);
}

// Returns data for a AnetRuntimeEvalTensor struct that could be null.
template <typename T>
T* GetOptionalTensorData(AnetRuntimeEvalTensor* tensor) {
  return tensor == nullptr ? nullptr : reinterpret_cast<T*>(tensor->data.raw);
}

// Returns const data for a AnetRuntimeEvalTensor struct that could be null.
template <typename T>
const T* GetOptionalTensorData(const AnetRuntimeEvalTensor* tensor) {
  return tensor == nullptr ? nullptr
                           : reinterpret_cast<const T*>(tensor->data.raw);
}

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

// Overloads existing GetOptionalTensorData. If not compressed, this will return
// tensor->data.
template <typename T>
const T* GetOptionalTensorData(MicroContext* micro_context,
                               const AnetRuntimeEvalTensor* tensor,
                               const CompressionTensorData* compression_data,
                               int scratch_buffer_handle) {
  if (tensor == nullptr) {
    return nullptr;
  }
  if (compression_data == nullptr) {
    return reinterpret_cast<const T*>(tensor->data.data);
  }

  void* scratch_buffer = nullptr;
  if (scratch_buffer_handle != -1) {
    scratch_buffer = micro_context->GetScratchBuffer(scratch_buffer_handle);
  } else {
    size_t bytes_to_allocate = EvalTensorBytes(tensor);
    scratch_buffer = micro_context->AllocateDecompressionMemory(
        bytes_to_allocate, MicroArenaBufferAlignment());
  }
  ANET_RUNTIME_DCHECK(scratch_buffer != nullptr);
  void* uncompressed_data = micro_context->DecompressTensorToBuffer(
      *tensor, *compression_data, scratch_buffer);
  return reinterpret_cast<const T*>(uncompressed_data);
}

// Overloads existing GetTensorData. If not compressed, this will return
// tensor->data.
template <typename T>
const T* GetTensorData(MicroContext* micro_context,
                       const AnetRuntimeEvalTensor* tensor,
                       const CompressionTensorData* compression_data,
                       int scratch_buffer_handle) {
  ANET_RUNTIME_DCHECK(tensor != nullptr);
  return GetOptionalTensorData<T>(micro_context, tensor, compression_data,
                                  scratch_buffer_handle);
}

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

// Returns the shape of a AnetRuntimeEvalTensor struct.
const RuntimeShape GetTensorShape(const AnetRuntimeEvalTensor* tensor);

// Return true if the given tensors have the same shape.
bool HaveSameShapes(const AnetRuntimeEvalTensor* input1,
                    const AnetRuntimeEvalTensor* input2);

PaddingType RuntimePaddingType(AnetRuntimePadding padding);

// Relocate tensor dims from FlatBuffer to the persistent storage arena.
// The old dims data is copied to the new storage area.
// The tensor and eval_tensor must be the same tensor.
// Only use during Prepare phase.
AnetRuntimeStatus CreateWritableTensorDimsWithCopy(AnetRuntimeContext* context,
                                              AnetRuntimeTensor* tensor,
                                              AnetRuntimeEvalTensor* eval_tensor);

// Copy all op input tensors to op output tensors. Requires all op input tensor
// shapes and types to be identical to op output tensor shapes and types.
AnetRuntimeStatus CopyOpInputsToOpOutputs(AnetRuntimeContext* context, AnetRuntimeNode* node);

// Copy all op input tensors to subgraph input tensors. Requires all op input
// tensor shapes and types to be identical to subgraph input tensor shapes and
// types.
AnetRuntimeStatus CopyOpInputsToSubgraphInputs(AnetRuntimeContext* context,
                                          AnetRuntimeNode* node,
                                          MicroGraph* graph_info,
                                          int subgraph_idx,
                                          int first_tensor_idx);

// Copy all op output tensors to subgraph input tensors. Requires all op output
// tensor shapes and types to be identical to subgraph input tensor shapes and
// types.
AnetRuntimeStatus CopyOpOutputsToSubgraphInputs(AnetRuntimeContext* context,
                                           AnetRuntimeNode* node,
                                           MicroGraph* graph_info,
                                           int subgraph_idx);

// Copy all subgraph output tensors to op outputs. Requires all subgraph output
// tensor shapes and types to be identical to op output tensor shapes and types.
AnetRuntimeStatus CopySubgraphOutputsToOpOutputs(AnetRuntimeContext* context,
                                            AnetRuntimeNode* node,
                                            MicroGraph* graph_info,
                                            int subgraph_idx);

// If tensor is INT4, make a new AnetRuntimeEvalTensor with data unpacked into
// a scratch buffer. The returned tensor will have the kAnetRuntimeInt8 type.
// Assume scratch buffer is previously requested in Prepare, and
// scratch_buffer_index can be used to retrieve that buffer.
// If the tensor is not INT4, a shallow copy is returned.
AnetRuntimeEvalTensor MakeUnpackedInt4Tensor(AnetRuntimeContext* context,
                                        int scratch_buffer_index,
                                        const AnetRuntimeEvalTensor* tensor);

inline int NumDimensions(const AnetRuntimeTensor* t) { return t->dims->size; }
inline int SizeOfDimension(const AnetRuntimeTensor* t, int dim) {
  return t->dims->data[dim];
}

inline int NumInputs(const AnetRuntimeNode* node) {
  return node->inputs == nullptr ? 0 : node->inputs->size;
}
inline int NumOutputs(const AnetRuntimeNode* node) {
  return node->outputs == nullptr ? 0 : node->outputs->size;
}

inline int64_t NumElements(const int* dims, int num_dims) {
  int64_t count = 1;
  for (int i = 0; i < num_dims; ++i) {
    count *= dims[i];
  }
  return count;
}

inline int64_t NumElements(const AnetRuntimeIntArray* dims) {
  return NumElements(dims->data, dims->size);
}

inline int64_t NumElements(const AnetRuntimeTensor* t) {
  return NumElements(t->dims);
}

inline int64_t NumElements(const AnetRuntimeEvalTensor* t) {
  return NumElements(t->dims);
}

// Determines whether tensor is constant.
// TODO(b/138199592): Introduce new query which checks for constant OR
// persistent-read-only, which would be useful for most tensor kernels that
// are potentially dynamic based on the input tensor value availability at the
// time of prepare.
inline bool IsConstantTensor(const AnetRuntimeTensor* tensor) {
  return tensor->allocation_type == kAnetRuntimeMmapRo;
}

inline bool IsConstantOrPersistentTensor(const AnetRuntimeTensor* tensor) {
  return IsConstantTensor(tensor) ||
         (tensor->allocation_type == kAnetRuntimePersistentRo);
}

// Determines whether it is a hybrid op - one that has float inputs and
// quantized weights.
inline bool IsHybridOp(const AnetRuntimeTensor* input, const AnetRuntimeTensor* weight) {
  return ((weight->type == kAnetRuntimeUInt8 || weight->type == kAnetRuntimeInt8) &&
          input->type == kAnetRuntimeFloat32);
}

// Check dimensionality match and populate OpData for Conv and DepthwiseConv.
AnetRuntimeStatus PopulateConvolutionQuantizationParams(
    AnetRuntimeContext* context, const AnetRuntimeTensor* input,
    const AnetRuntimeTensor* filter, const AnetRuntimeTensor* bias, AnetRuntimeTensor* output,
    const AnetRuntimeFusedActivation& activation, int32_t* multiplier, int* shift,
    int32_t* output_activation_min, int32_t* output_activation_max,
    int32_t* per_channel_multiplier, int32_t* per_channel_shift);

AnetRuntimeStatus PopulateConvolutionQuantizationParams(
    AnetRuntimeContext* context, const AnetRuntimeTensor* input,
    const AnetRuntimeTensor* filter, const AnetRuntimeTensor* bias, AnetRuntimeTensor* output,
    const AnetRuntimeFusedActivation& activation, int32_t* multiplier, int* shift,
    int32_t* output_activation_min, int32_t* output_activation_max,
    int32_t* per_channel_multiplier, int32_t* per_channel_shift,
    int num_channels);

// Calculates the multiplication factor for a quantized convolution (or
// quantized depthwise convolution) involving the given tensors. Returns an
// error if the scales of the tensors are not compatible.
AnetRuntimeStatus GetQuantizedConvolutionMultipler(AnetRuntimeContext* context,
                                              const AnetRuntimeTensor* input,
                                              const AnetRuntimeTensor* filter,
                                              const AnetRuntimeTensor* bias,
                                              AnetRuntimeTensor* output,
                                              double* multiplier);

AnetRuntimeStatus GetQuantizedConvolutionMultipler(AnetRuntimeContext* context,
                                              const AnetRuntimeTensor* input,
                                              const AnetRuntimeTensor* filter,
                                              AnetRuntimeTensor* output,
                                              double* multiplier);

// Calculates the useful quantized range of an activation layer given its
// activation tensor.
AnetRuntimeStatus CalculateActivationRangeQuantized(AnetRuntimeContext* context,
                                               AnetRuntimeFusedActivation activation,
                                               AnetRuntimeTensor* output,
                                               int32_t* act_min,
                                               int32_t* act_max);

// Calculates the useful range of an activation layer given its activation
// tensor.
template <typename T>
void CalculateActivationRange(AnetRuntimeFusedActivation activation,
                              T* activation_min, T* activation_max) {
  if (activation == kAnetRuntimeActRelu) {
    *activation_min = 0;
    *activation_max = std::numeric_limits<T>::max();
  } else if (activation == kAnetRuntimeActRelu6) {
    *activation_min = 0;
    *activation_max = 6;
  } else if (activation == kAnetRuntimeActReluN1To1) {
    *activation_min = -1;
    *activation_max = 1;
  } else {
    *activation_min = std::numeric_limits<T>::lowest();
    *activation_max = std::numeric_limits<T>::max();
  }
}

// Return true if the given tensors have the same shape.
bool HaveSameShapes(const AnetRuntimeTensor* input1, const AnetRuntimeTensor* input2);

// Returns an error unless the output's shape is the broadcast of the two
// inputs' shapes, aligned from the innermost dimension, which is what the
// element-wise and broadcast loops of binary kernels index by.
AnetRuntimeStatus CheckBroadcastOutputShape(AnetRuntimeContext* context,
                                            const AnetRuntimeTensor* input1,
                                            const AnetRuntimeTensor* input2,
                                            const AnetRuntimeTensor* output);

// Returns an error unless the output has as many elements as the input, which
// the evaluation of a one-input element-wise kernel writes by the input's
// count.
AnetRuntimeStatus CheckElementwiseOutputShape(AnetRuntimeContext* context,
                                              const AnetRuntimeTensor* input,
                                              const AnetRuntimeTensor* output);

// Returns an error unless a shape a kernel computed for its output fits the
// output: no more dimensions than the model's shape, whose dims array the
// kernel writes it into, and the model's element count, with which the
// interpreter exposes the output, unless the model's shape has no elements
// and so leaves the shape to the kernel.
AnetRuntimeStatus CheckComputedOutputShape(AnetRuntimeContext* context,
                                           const AnetRuntimeTensor* output,
                                           int computed_rank,
                                           const int* computed_dims);

// Returns an error unless SpaceToBatchND's input or BatchToSpaceND's output
// ('space') and the other side ('batch') agree with the block shape and the
// paddings (crops for BatchToSpaceND): batch = space batch * block product,
// space size + both paddings = batch size * block on each spatial dimension,
// and equal depth. The block and paddings must be known when preparing.
AnetRuntimeStatus CheckSpaceBatchShapes(AnetRuntimeContext* context,
                                        const AnetRuntimeTensor* space,
                                        const AnetRuntimeTensor* batch,
                                        const AnetRuntimeTensor* block_shape,
                                        const AnetRuntimeTensor* paddings);

// Returns an error unless a transpose convolution's tensors have the shapes its
// evaluation indexes by: four dimensions each, a filter of [output depth,
// height, width, input depth], equal batches, the output's type equal to the
// input's, and a bias of one element per output channel.
AnetRuntimeStatus CheckTransposeConvShapes(AnetRuntimeContext* context,
                                           const AnetRuntimeTensor* input,
                                           const AnetRuntimeTensor* filter,
                                           const AnetRuntimeTensor* bias,
                                           const AnetRuntimeTensor* output);

// Prepare step for a one-input, one-output element-wise kernel whose output
// has the input's type; the evaluation checks which types it supports.
AnetRuntimeStatus PrepareSameTypeElementwise(AnetRuntimeContext* context,
                                             AnetRuntimeNode* node);

/**
 * Calculates the product of the given dimensions. Returns an error if any of
 * the dimensions is negative or if the product overflows.
 * @param context The context to use for error reporting.
 * @param dims The dimensions to multiply.
 * @param error_message The error message to use if an error is encountered.
 * @param product The output parameter to store the product.
 */
AnetRuntimeStatus CheckedShapeProduct(AnetRuntimeContext* context,
                                 std::initializer_list<int> dims,
                                 const char* error_message, size_t& product);

/**
 * Calculates the product of the given dimensions. Returns an error if any of
 * the dimensions is negative or if the product overflows.
 * @param context The context to use for error reporting.
 * @param dims The dimensions to multiply.
 * @param count The length of the dims array.
 * @param error_message The error message to use if an error is encountered.
 * @param product The output parameter to store the product.
 */
AnetRuntimeStatus CheckedShapeProduct(AnetRuntimeContext* context, const int* dims,
                                 int count, const char* error_message,
                                 size_t& product);

/**
 * Calculates the product of the given dimensions. Returns an error if any of
 * the dimensions is negative or if the product overflows. (Same as above
 * function with dims built on the fly)
 * @param context The context to use for error reporting.
 * @param dims The dimensions to multiply.
 * @param error_message The error message to use if an error is encountered.
 * @param product The output parameter to store the product.
 */
AnetRuntimeStatus CheckedShapeProductToInt(AnetRuntimeContext* context,
                                      std::initializer_list<int> dims,
                                      const char* error_message, int& product);

}  // namespace micro

using micro::CalculateActivationRange;
using micro::CalculateActivationRangeQuantized;
using micro::CheckBroadcastOutputShape;
using micro::CheckComputedOutputShape;
using micro::CheckedShapeProduct;
using micro::CheckedShapeProductToInt;
using micro::CheckElementwiseOutputShape;
using micro::CheckSpaceBatchShapes;
using micro::CheckTransposeConvShapes;
using micro::GetQuantizedConvolutionMultipler;
using micro::HaveSameShapes;
using micro::IsConstantOrPersistentTensor;
using micro::IsConstantTensor;
using micro::IsHybridOp;
using micro::NumDimensions;
using micro::NumInputs;
using micro::NumOutputs;
using micro::PopulateConvolutionQuantizationParams;
using micro::PrepareSameTypeElementwise;
using micro::SizeOfDimension;

#ifndef ANET_RUNTIME_KERNELS_KERNEL_UTIL_H_
using micro::NumElements;
#else
inline int64_t NumElements(const micro::AnetRuntimeIntArray* dims) {
  return micro::NumElements(dims);
}
inline int64_t NumElements(const micro::AnetRuntimeTensor* t) {
  return micro::NumElements(t);
}
inline int64_t NumElements(const micro::AnetRuntimeEvalTensor* t) {
  return micro::NumElements(t);
}
#endif  // ANET_RUNTIME_KERNELS_KERNEL_UTIL_H_

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_KERNEL_UTIL_H_
