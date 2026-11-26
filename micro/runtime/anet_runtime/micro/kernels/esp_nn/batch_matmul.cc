#include "anet_runtime/micro/kernels/internal/reference/batch_matmul.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#include "anet_runtime/micro/c/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/transpose.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/batch_matmul.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

#if ESP_NN
// Row sums that fit this many int32 stay on the stack (512 bytes).
constexpr int32_t kBatchMatmulStackSums = 128;

// The int8 fast path needs one row-sum per operand row/column. Those are
// sized and requested in Prepare, so Eval keeps them off the task stack.
struct OpDataBatchMatmulEsp {
  OpDataBatchMatmul base;  // must stay first: shared code casts through it
  int scratch_idx;
  int32_t scratch_elems;
};

void ReshapeToFlattenBatchDimsIfPossible(RuntimeShape* lhs_shape,
                                         RuntimeShape* rhs_shape);
#endif  // ESP_NN

struct OpContext {
  OpContext(AnetRuntimeContext* context, AnetRuntimeNode* node)
      : params(static_cast<AnetRuntimeBatchMatMulParams*>(node->builtin_data)),
        op_data(static_cast<OpDataBatchMatmul*>(node->user_data)) {}

  AnetRuntimeBatchMatMulParams* params;
  OpDataBatchMatmul* op_data;
};

struct PrepareOpContext : OpContext {
  PrepareOpContext(AnetRuntimeContext* context, AnetRuntimeNode* node)
      : OpContext(context, node),
        micro_context_(GetMicroContext(context)),
        lhs(micro_context_->AllocateTempInputTensor(
            node, kBatchMatmulInputLhsTensor)),
        rhs(micro_context_->AllocateTempInputTensor(
            node, kBatchMatmulInputRhsTensor)),
        output(micro_context_->AllocateTempOutputTensor(
            node, kBatchMatmulOutputTensor)) {}

  ~PrepareOpContext() {
    if (lhs != nullptr) {
      micro_context_->DeallocateTempAnetRuntimeTensor(lhs);
    }
    if (rhs != nullptr) {
      micro_context_->DeallocateTempAnetRuntimeTensor(rhs);
    }
    if (output != nullptr) {
      micro_context_->DeallocateTempAnetRuntimeTensor(output);
    }
  }

 private:
  MicroContext* micro_context_;

 public:
  AnetRuntimeTensor* lhs;
  AnetRuntimeTensor* rhs;
  AnetRuntimeTensor* output;
};

struct EvalOpContext : OpContext {
  EvalOpContext(AnetRuntimeContext* context, AnetRuntimeNode* node)
      : OpContext(context, node),
        lhs(anet_runtime::micro::GetEvalInput(context, node,
                                        kBatchMatmulInputLhsTensor)),
        rhs(anet_runtime::micro::GetEvalInput(context, node,
                                        kBatchMatmulInputRhsTensor)),
        output(anet_runtime::micro::GetEvalOutput(context, node,
                                            kBatchMatmulOutputTensor)) {}

  const AnetRuntimeEvalTensor* lhs;
  const AnetRuntimeEvalTensor* rhs;
  AnetRuntimeEvalTensor* output;
};

AnetRuntimeEvalTensor* AllocInitTransposeTensorFromAnetRuntimeTensor(
    AnetRuntimeContext* context, const AnetRuntimeTensor& tensor) {
  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeEvalTensor* eval_tensor = static_cast<AnetRuntimeEvalTensor*>(
      micro_context->AllocatePersistentBuffer(sizeof(AnetRuntimeEvalTensor)));
  if (eval_tensor == nullptr) {
    return nullptr;
  }

  eval_tensor->type = tensor.type;

  const int tensor_rank = NumDimensions(&tensor);
  const size_t eval_dims_size = AnetRuntimeIntArrayGetSizeInBytes(tensor_rank);
  eval_tensor->dims = static_cast<AnetRuntimeIntArray*>(
      micro_context->AllocatePersistentBuffer(eval_dims_size));
  if (eval_tensor->dims == nullptr) {
    return nullptr;
  }
  eval_tensor->dims->size = tensor_rank;
  for (int i = 0; i < tensor_rank - 2; ++i) {
    eval_tensor->dims->data[i] = tensor.dims->data[i];
  }
  // Swap last two dimensions.
  eval_tensor->dims->data[tensor_rank - 2] = tensor.dims->data[tensor_rank - 1];
  eval_tensor->dims->data[tensor_rank - 1] = tensor.dims->data[tensor_rank - 2];

  const size_t eval_data_size = static_cast<size_t>(NumElements(&tensor)) *
                                AnetRuntimeTypeGetSize(tensor.type);
  eval_tensor->data.data =
      micro_context->AllocatePersistentBuffer(eval_data_size);
  if (eval_tensor->data.data == nullptr) {
    return nullptr;
  }

  return eval_tensor;
}

// Initializes tensors to store transposed operands.
// Allocate storage for hybrid quantization if needed.
// Allocate normal quantization data if needed.
AnetRuntimeStatus InitializeTemporaries(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                   const PrepareOpContext& op_context) {
  OpDataBatchMatmul* op_data = op_context.op_data;
  const AnetRuntimeTensor* lhs = op_context.lhs;
  const AnetRuntimeTensor* rhs = op_context.rhs;
  MicroContext* micro_context = GetMicroContext(context);

  op_data->quantization = nullptr;
  op_data->lhs_transposed_tensor = nullptr;
  op_data->rhs_transposed_tensor = nullptr;

  if (lhs->type == kAnetRuntimeInt8 || lhs->type == kAnetRuntimeInt16) {
    op_data->quantization = static_cast<decltype(op_data->quantization)>(
        micro_context->AllocatePersistentBuffer(
            sizeof(*op_data->quantization)));
    ANET_RUNTIME_ENSURE(context, op_data->quantization != nullptr);
  }

  // tensor for Transposed LHS;
  if (op_context.params->adj_x) {
    op_data->lhs_transposed_tensor =
        AllocInitTransposeTensorFromAnetRuntimeTensor(context, *lhs);
    ANET_RUNTIME_ENSURE(context, op_data->lhs_transposed_tensor != nullptr);
  }

  // We need a buffer for the RHS if we need to transpose the RHS. We
  // transpose by default, so that the two inputs (LHS and RHS) are in a proper
  // layout for our fast matrix multiplication routines. If the transpose flag
  // is set by the caller, the data is already in the desired layout.
  if (!op_context.params->adj_y) {
    op_data->rhs_transposed_tensor =
        AllocInitTransposeTensorFromAnetRuntimeTensor(context, *rhs);
    ANET_RUNTIME_ENSURE(context, op_data->rhs_transposed_tensor != nullptr);
  }

  return kAnetRuntimeOk;
}

void* BatchMatMulInit(AnetRuntimeContext* context, const char* buffer,
                      size_t length) {
  // This is a builtin op, so we don't use the contents in 'buffer', if any.
  // Instead, we allocate a new object to carry information from Prepare() to
  // Eval().
  ANET_RUNTIME_DCHECK(context->AllocatePersistentBuffer != nullptr);
  MicroContext* micro_context = GetMicroContext(context);
#if ESP_NN
  void* raw =
      micro_context->AllocatePersistentBuffer(sizeof(OpDataBatchMatmulEsp));
  if (raw != nullptr) {
    /* Prepare may bail out before it gets to request the scratch */
    OpDataBatchMatmulEsp* esp_data = static_cast<OpDataBatchMatmulEsp*>(raw);
    esp_data->scratch_idx = -1;
    esp_data->scratch_elems = 0;
  }
  return raw;
#else
  return micro_context->AllocatePersistentBuffer(sizeof(OpDataBatchMatmul));
#endif
}

AnetRuntimeStatus BatchMatMulPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  PrepareOpContext op_context(context, node);
  const AnetRuntimeTensor* lhs_data = op_context.lhs;
  ANET_RUNTIME_ENSURE(context, lhs_data != nullptr);
  const AnetRuntimeTensor* rhs_data = op_context.rhs;
  ANET_RUNTIME_ENSURE(context, rhs_data != nullptr);
  AnetRuntimeTensor* output = op_context.output;
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE(context, lhs_data->type == kAnetRuntimeFloat32 ||
                              lhs_data->type == kAnetRuntimeInt8 ||
                              lhs_data->type == kAnetRuntimeInt16);
  ANET_RUNTIME_ENSURE(context, rhs_data->type == kAnetRuntimeFloat32 ||
                              rhs_data->type == kAnetRuntimeInt8 ||
                              rhs_data->type == kAnetRuntimeInt16);
  // Both inputs should be of the same type.
  // Hybrid input (FLOAT32 LHS, INT8 RHS) is not supported.
  ANET_RUNTIME_ENSURE(context, lhs_data->type == rhs_data->type);
  // LHS input must match output type.  INT32 output not supported.
  ANET_RUNTIME_ENSURE(context, lhs_data->type == output->type);

  const int lhs_rank = NumDimensions(lhs_data);
  const int rhs_rank = NumDimensions(rhs_data);
  // Support dimensions between 2 and 5, inclusive.
  ANET_RUNTIME_ENSURE(context, lhs_rank >= 2);
  ANET_RUNTIME_ENSURE(context, lhs_rank <= 5);
  ANET_RUNTIME_ENSURE(context, rhs_rank >= 2);
  ANET_RUNTIME_ENSURE(context, rhs_rank <= 5);

  ANET_RUNTIME_ENSURE_OK(context, InitializeTemporaries(context, node, op_context));

  OpDataBatchMatmul* op_data = op_context.op_data;
  // If the RHS is constant, we only transpose once.
  op_data->rhs_is_transposed = false;
  op_data->lhs_is_constant_tensor = IsConstantTensor(lhs_data);
  op_data->rhs_is_constant_tensor = IsConstantTensor(rhs_data);

  // Note that quantized inference requires that all tensors have their
  // parameters set. This is usually done during quantized training.
  if (lhs_data->type == kAnetRuntimeInt8 || lhs_data->type == kAnetRuntimeInt16) {
    ANET_RUNTIME_ENSURE(context, op_data->quantization != nullptr);
    double real_multiplier = 0.0;
    ANET_RUNTIME_ENSURE_STATUS(GetQuantizedConvolutionMultipler(
        context, lhs_data, rhs_data, output, &real_multiplier));
    QuantizeMultiplier(real_multiplier,
                       &op_data->quantization->output_multiplier,
                       &op_data->quantization->output_shift);
    // BatchMatMul has no fused activation functions. Therefore, set
    // output activation min and max to min and max of int8_t or int16_t type.
    if (lhs_data->type == kAnetRuntimeInt8) {
      op_data->quantization->output_activation_min =
          std::numeric_limits<int8_t>::min();
      op_data->quantization->output_activation_max =
          std::numeric_limits<int8_t>::max();
    } else {
      op_data->quantization->output_activation_min =
          std::numeric_limits<int16_t>::min();
      op_data->quantization->output_activation_max =
          std::numeric_limits<int16_t>::max();

      ANET_RUNTIME_ENSURE_EQ(context, lhs_data->params.zero_point, 0);
      ANET_RUNTIME_ENSURE_EQ(context, rhs_data->params.zero_point, 0);
      ANET_RUNTIME_ENSURE_EQ(context, output->params.zero_point, 0);
    }

    op_data->quantization->lhs_zero_point = lhs_data->params.zero_point;
    op_data->quantization->rhs_zero_point = rhs_data->params.zero_point;
    op_data->quantization->output_zero_point = output->params.zero_point;
  }

  const int output_rank = std::max(lhs_rank, rhs_rank);
  const RuntimeShape extended_lhs_shape =
      RuntimeShape::ExtendedShape(output_rank, GetTensorShape(lhs_data));
  const RuntimeShape extended_rhs_shape =
      RuntimeShape::ExtendedShape(output_rank, GetTensorShape(rhs_data));

  // Ensure any batch dimensions obey broadcasting rules.
  for (int i = 0; i < output_rank - 2; ++i) {
    const int lhs_dim = extended_lhs_shape.Dims(i);
    const int rhs_dim = extended_rhs_shape.Dims(i);
    if (lhs_dim != rhs_dim) {
      if (lhs_dim != 1) {
        ANET_RUNTIME_ENSURE_EQ(context, rhs_dim, 1);
      }
    }
  }
  bool adj_x = op_context.params->adj_x;
  bool adj_y = op_context.params->adj_y;
  // Ensure other dimensions work for matrix multiplication.
  int accum_dim_lhs = adj_x ? extended_lhs_shape.Dims(output_rank - 2)
                            : extended_lhs_shape.Dims(output_rank - 1);
  int accum_dim_rhs = adj_y ? extended_rhs_shape.Dims(output_rank - 1)
                            : extended_rhs_shape.Dims(output_rank - 2);

  ANET_RUNTIME_ENSURE_EQ(context, accum_dim_lhs, accum_dim_rhs);
  AnetRuntimeStatus status =
      ReshapeOutputTensor(context, node, extended_lhs_shape, extended_rhs_shape,
                          adj_x, adj_y, output_rank, output);

#if ESP_NN
  // Wide operands need their row sums in the arena. Size that from the
  // shapes Eval will derive: the same swap and flattening, done here once.
  OpDataBatchMatmulEsp* esp_data =
      static_cast<OpDataBatchMatmulEsp*>(node->user_data);
  esp_data->scratch_idx = -1;
  esp_data->scratch_elems = 0;
  if (status == kAnetRuntimeOk && lhs_data->type == kAnetRuntimeInt8) {
    RuntimeShape fast_lhs_shape =
        adj_x ? GetTensorShape(lhs_data)
              : SwapRowColumnDims(GetTensorShape(lhs_data));
    RuntimeShape fast_rhs_shape =
        adj_y ? GetTensorShape(rhs_data)
              : SwapRowColumnDims(GetTensorShape(rhs_data));
    ReshapeToFlattenBatchDimsIfPossible(&fast_lhs_shape, &fast_rhs_shape);
    // Eval passes RHS args first, so rows come from the RHS shape and
    // columns from the LHS shape.
    const int32_t rows = RuntimeShape::ExtendedShape(5, fast_rhs_shape).Dims(3);
    const int32_t cols = RuntimeShape::ExtendedShape(5, fast_lhs_shape).Dims(4);
    if (rows > 0 && cols > 0 && rows + cols > kBatchMatmulStackSums) {
      int idx = -1;
      if (context->RequestScratchBufferInArena(
              context, (size_t)(rows + cols) * sizeof(int32_t), &idx) ==
          kAnetRuntimeOk) {
        esp_data->scratch_idx = idx;
        esp_data->scratch_elems = rows + cols;
      }
    }
  }
#endif  // ESP_NN

  return status;
}


#if ESP_NN
// Espressif fast path for the quantized reference BatchMatMul. Mirrors the
// reference exactly (positional args and dim conventions: lhs rows along
// Dims(3), rhs COLS along Dims(4) - the kernel pre-transposes RHS data so
// both operands are row-contiguous along the contraction axis). Zero-point
// offsets are folded out of the inner loop via row sums -
//   sum_k (l+fo)(r+io) = dot(l,r) + fo*sum(r) + io*sum(l) + K*fo*io
// - with the same integer accumulation and the same
// MultiplyByQuantizedMultiplier: bit-identical results. Handles the
// no-broadcast batch case; returns false otherwise.
static bool BatchMatMulInt8Fast(const FullyConnectedParams& params,
                                const RuntimeShape& lhs_shape,
                                const int8_t* lhs_data,
                                const RuntimeShape& rhs_shape,
                                const int8_t* rhs_data,
                                const RuntimeShape& output_shape,
                                int8_t* output_data, int32_t* scratch,
                                int32_t scratch_elems) {
  const RuntimeShape elhs = RuntimeShape::ExtendedShape(5, lhs_shape);
  const RuntimeShape erhs = RuntimeShape::ExtendedShape(5, rhs_shape);
  for (int d = 0; d < 3; d++) {
    if (elhs.Dims(d) != erhs.Dims(d)) {
      return false;  // broadcast batches: keep the reference path
    }
  }
  const int32_t batches = elhs.Dims(0) * elhs.Dims(1) * elhs.Dims(2);
  const int32_t lhs_rows = elhs.Dims(3);
  const int32_t rhs_cols = erhs.Dims(4);
  const int32_t depth = elhs.Dims(4);
  if (erhs.Dims(3) * erhs.Dims(4) != rhs_cols * depth || depth < 1) {
    return false;
  }
  const int32_t fo = params.weights_offset;  // reference adds fo to lhs vals
  const int32_t io = params.input_offset;    // reference adds io to rhs vals
  const int64_t kfoio = (int64_t)depth * fo * io;
  if (kfoio > INT32_MAX || kfoio < INT32_MIN) {
    return false;
  }

  // Row sums are re-read across the whole output, so keep the small ones in
  // a bounded stack buffer; wider operands take the scratch from the arena.
  int32_t stack_sums[kBatchMatmulStackSums];
  int32_t* sums;
  if (lhs_rows + rhs_cols <= kBatchMatmulStackSums) {
    sums = stack_sums;
  } else if (scratch != nullptr && lhs_rows + rhs_cols <= scratch_elems) {
    sums = scratch;
  } else {
    return false;
  }
  /* the int8 output never overlaps the sums; say so or every read reloads */
  int32_t* __restrict lhs_sums = sums;
  int32_t* __restrict rhs_sums = sums + lhs_rows;
  for (int32_t b = 0; b < batches; b++) {
    const int8_t* lhs = lhs_data + (size_t)b * lhs_rows * depth;
    const int8_t* rhs = rhs_data + (size_t)b * rhs_cols * depth;
    int8_t* out = output_data + (size_t)b * lhs_rows * rhs_cols;
    for (int32_t i = 0; i < lhs_rows; i++) {
      int32_t s = 0;
      const int8_t* p = lhs + (size_t)i * depth;
      for (int32_t k = 0; k < depth; k++) s += p[k];
      /* lhs vals carry fo; cross terms: io*sum(lhs_row) + K*fo*io */
      lhs_sums[i] = s * io + (int32_t)kfoio;
    }
    for (int32_t j = 0; j < rhs_cols; j++) {
      int32_t s = 0;
      const int8_t* p = rhs + (size_t)j * depth;
      for (int32_t k = 0; k < depth; k++) s += p[k];
      rhs_sums[j] = s * fo;
    }
    for (int32_t j = 0; j < rhs_cols; j++) {
      const int8_t* rp = rhs + (size_t)j * depth;
      /* int8 output may alias the sums, so hoist the invariant read */
      const int32_t rsum = rhs_sums[j];
      for (int32_t i = 0; i < lhs_rows; i++) {
        const int8_t* lp = lhs + (size_t)i * depth;
        int32_t acc = 0;
        int32_t k = 0;
        for (; k <= depth - 4; k += 4) {
          acc += lp[k] * rp[k];
          acc += lp[k + 1] * rp[k + 1];
          acc += lp[k + 2] * rp[k + 2];
          acc += lp[k + 3] * rp[k + 3];
        }
        for (; k < depth; k++) acc += lp[k] * rp[k];
        acc += lhs_sums[i] + rsum;
        int32_t r = MultiplyByQuantizedMultiplier(acc, params.output_multiplier,
                                                  params.output_shift);
        r += params.output_offset;
        r = std::max(r, params.quantized_activation_min);
        r = std::min(r, params.quantized_activation_max);
        out[(size_t)lhs_rows * j + i] = static_cast<int8_t>(r);
      }
    }
  }
  return true;
}
#endif  // ESP_NN



AnetRuntimeStatus EvalInt8(AnetRuntimeContext* context, const OpDataBatchMatmul& data,
                      const RuntimeShape& lhs_shape,
                      const AnetRuntimeEvalTensor& lhs,
                      const RuntimeShape& rhs_shape,
                      const AnetRuntimeEvalTensor& rhs,
                      const RuntimeShape& output_shape,
                      AnetRuntimeEvalTensor* output) {
  ANET_RUNTIME_ENSURE(context, data.quantization != nullptr);
  // Reuse params struct from FullyConnected Op.
  FullyConnectedParams op_params;
  op_params.input_offset = -data.quantization->lhs_zero_point;
  op_params.weights_offset =
      -data.quantization->rhs_zero_point;  // filter offset
  op_params.output_offset = data.quantization->output_zero_point;
  op_params.output_multiplier = data.quantization->output_multiplier;
  op_params.output_shift = data.quantization->output_shift;
  op_params.quantized_activation_min = data.quantization->output_activation_min;
  op_params.quantized_activation_max = data.quantization->output_activation_max;
  op_params.lhs_cacheable = data.lhs_is_constant_tensor;
  op_params.rhs_cacheable = data.rhs_is_constant_tensor;

  // Note we pass RHS args first, LHS args second. See note for Eval.
#if ESP_NN
  /* base is the first member, so the shared OpData aliases the esp one */
  const OpDataBatchMatmulEsp* esp_data =
      reinterpret_cast<const OpDataBatchMatmulEsp*>(&data);
  int32_t* sums =
      esp_data->scratch_idx >= 0
          ? static_cast<int32_t*>(
                context->GetScratchBuffer(context, esp_data->scratch_idx))
          : nullptr;
  if (!BatchMatMulInt8Fast(
          op_params, rhs_shape, anet_runtime::micro::GetTensorData<int8_t>(&rhs),
          lhs_shape, anet_runtime::micro::GetTensorData<int8_t>(&lhs), output_shape,
          anet_runtime::micro::GetTensorData<int8_t>(output), sums,
          esp_data->scratch_elems))
#endif  // ESP_NN
  {
    reference_ops::BatchMatMul<int8_t, int32_t>(
        op_params, rhs_shape, anet_runtime::micro::GetTensorData<int8_t>(&rhs),
        lhs_shape, anet_runtime::micro::GetTensorData<int8_t>(&lhs), output_shape,
        anet_runtime::micro::GetTensorData<int8_t>(output));
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalInt16(AnetRuntimeContext* context, const OpDataBatchMatmul& data,
                       const RuntimeShape& lhs_shape,
                       const AnetRuntimeEvalTensor& lhs,
                       const RuntimeShape& rhs_shape,
                       const AnetRuntimeEvalTensor& rhs,
                       const RuntimeShape& output_shape,
                       AnetRuntimeEvalTensor* output) {
  ANET_RUNTIME_ENSURE(context, data.quantization != nullptr);
  // Reuse params struct from FullyConnected Op.
  FullyConnectedParams op_params;
  op_params.input_offset = -data.quantization->lhs_zero_point;
  op_params.weights_offset =
      -data.quantization->rhs_zero_point;  // filter offset
  op_params.output_offset = data.quantization->output_zero_point;
  op_params.output_multiplier = data.quantization->output_multiplier;
  op_params.output_shift = data.quantization->output_shift;
  op_params.quantized_activation_min = data.quantization->output_activation_min;
  op_params.quantized_activation_max = data.quantization->output_activation_max;
  op_params.lhs_cacheable = data.lhs_is_constant_tensor;
  op_params.rhs_cacheable = data.rhs_is_constant_tensor;

  // Note we pass RHS args first, LHS args second. See note for Eval.
  reference_ops::BatchMatMul<int16_t, int64_t>(
      op_params, rhs_shape, anet_runtime::micro::GetTensorData<int16_t>(&rhs),
      lhs_shape, anet_runtime::micro::GetTensorData<int16_t>(&lhs), output_shape,
      anet_runtime::micro::GetTensorData<int16_t>(output));

  return kAnetRuntimeOk;
}

void ReshapeToFlattenBatchDimsIfPossible(RuntimeShape* lhs_shape,
                                         RuntimeShape* rhs_shape) {
  // Compress BatchMatMul when third from last RHS dimension is one.
  int32_t rhs_dims_count = rhs_shape->DimensionsCount();
  int32_t lhs_dims_count = lhs_shape->DimensionsCount();

  // Compress ops where rhs shape is [..., 1, X, Y] and lhs shape is
  // [..., Q, R, S].
  // After shape assignment, rhs shape represents
  // [..., 1, lhs_rows, accum_depth] and lhs shape represents
  // [..., batch, accum_depth, rhs_cols].
  //
  // When rhs has a batch dimension of 1, we can collapse the batch dimension
  // of lhs into rhs_cols, treating [..., batch, accum_depth, rhs_cols] as
  // [..., accum_depth, batch * rhs_cols].
  //
  // This works because whether adj_x is false (where orig_lhs is
  // [batch, rhs_cols, accum_depth]) or adj_x is true (where orig_lhs is
  // [batch, accum_depth, rhs_cols] but transposed in memory), the underlying
  // buffer in memory has batch and rhs_cols as contiguous outer dimensions,
  // which can be physically collapsed into batch * rhs_cols.
  if (rhs_dims_count > 2 && lhs_dims_count > 2) {
    int rhs_one = rhs_shape->DimsData()[rhs_dims_count - 3];
    if (rhs_one == 1) {
      int32_t* lhs_dims = lhs_shape->DimsData();
      int32_t* rhs_dims = rhs_shape->DimsData();
      RuntimeShape tmp_l(lhs_dims_count - 1, lhs_dims);
      tmp_l.SetDim(lhs_dims_count - 3, lhs_dims[lhs_dims_count - 2]);
      tmp_l.SetDim(lhs_dims_count - 2,
                   lhs_dims[lhs_dims_count - 3] * lhs_dims[lhs_dims_count - 1]);
      lhs_shape->ReplaceWith(tmp_l.DimensionsCount(), tmp_l.DimsData());
      RuntimeShape tmp_r(rhs_dims_count - 1, rhs_shape->DimsData());
      tmp_r.SetDim(rhs_dims_count - 3, rhs_dims[rhs_dims_count - 2]);
      tmp_r.SetDim(rhs_dims_count - 2, rhs_dims[rhs_dims_count - 1]);
      rhs_shape->ReplaceWith(tmp_r.DimensionsCount(), tmp_r.DimsData());
    }
  }
}

// Perform a batch matrix multiply on
// LHS <..., A, B>  X  RHS<..., B, C>
// where the leading dimensions of LHS and RHS obey broadcasting rules
// (this Op will apply broadcasting rules).
// We assume that LHS and RHS are both row oriented (adjacent values in memory
// are in the same row) and will output in the same memory layout. However,
// our fast GEMM libraries assume RCC layout (LHS row oriented,
// RHS column oriented, output column oriented). Therefore, we perform
// RHS <..., C, B> X LHS <..., B, A>
// where output is a C X A column-oriented, which is equivalent to
// A X C row-oriented.
AnetRuntimeStatus BatchMatMulEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  EvalOpContext op_context(context, node);
  OpDataBatchMatmul* op_data = op_context.op_data;
  const AnetRuntimeEvalTensor* lhs = op_context.lhs;
  const AnetRuntimeEvalTensor* rhs = op_context.rhs;
  AnetRuntimeEvalTensor* output = op_context.output;
  RuntimeShape orig_lhs_shape = anet_runtime::micro::GetTensorShape(lhs);
  RuntimeShape orig_rhs_shape = anet_runtime::micro::GetTensorShape(rhs);

  bool adj_y = op_context.params->adj_y;
  bool adj_x = op_context.params->adj_x;

  AnetRuntimeEvalTensor* rhs_tensor = adj_y ? const_cast<AnetRuntimeEvalTensor*>(rhs)
                                       : op_data->rhs_transposed_tensor;
  AnetRuntimeEvalTensor* lhs_tensor = adj_x ? op_data->lhs_transposed_tensor
                                       : const_cast<AnetRuntimeEvalTensor*>(lhs);
  ANET_RUNTIME_ENSURE(context, rhs_tensor != nullptr);
  ANET_RUNTIME_ENSURE(context, lhs_tensor != nullptr);
  if (!adj_y) {
    // TODO(b/154760341): Constant tensors should already be transposed, but
    // we transpose once if necessary for now.
    if (!(op_data->rhs_is_constant_tensor && op_data->rhs_is_transposed)) {
      TransposeRowsColumns(*rhs, rhs_tensor);
      op_data->rhs_is_transposed = true;
    }
  }
  if (adj_x) {
    TransposeRowsColumns(*lhs, lhs_tensor);
  }
  RuntimeShape rhs_shape =
      adj_y ? orig_rhs_shape : SwapRowColumnDims(orig_rhs_shape);
  RuntimeShape lhs_shape =
      adj_x ? orig_lhs_shape : SwapRowColumnDims(orig_lhs_shape);

  ReshapeToFlattenBatchDimsIfPossible(&lhs_shape, &rhs_shape);

  switch (lhs->type) {
    case kAnetRuntimeFloat32:
      // Note we pass RHS args first, LHS args second. See note above.
      reference_ops::BatchMatMul(
          rhs_shape, anet_runtime::micro::GetTensorData<float>(rhs_tensor), lhs_shape,
          anet_runtime::micro::GetTensorData<float>(lhs_tensor),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<float>(output));
      break;
    case kAnetRuntimeInt8:
      return EvalInt8(context, *op_data, lhs_shape, *lhs_tensor, rhs_shape,
                      *rhs_tensor, anet_runtime::micro::GetTensorShape(output),
                      output);
    case kAnetRuntimeInt16:
      return EvalInt16(context, *op_data, lhs_shape, *lhs_tensor, rhs_shape,
                       *rhs_tensor, anet_runtime::micro::GetTensorShape(output),
                       output);
    default:
      MicroPrintf("BATCH_MATMUL doesn't support input type %s",
                  AnetRuntimeTypeGetName(lhs->type));
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_BATCH_MATMUL() {
  return anet_runtime::micro::RegisterOp(BatchMatMulInit, BatchMatMulPrepare,
                                   BatchMatMulEval);
}

}  // namespace micro
}  // namespace anet_runtime
