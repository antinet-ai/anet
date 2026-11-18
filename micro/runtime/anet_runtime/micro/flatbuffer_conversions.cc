#include "anet_runtime/micro/flatbuffer_conversions.h"

// Synced with Antinet runtime:
// removed-link
//
// Keep all upstream `Parse*` functions and `ParseOpDataAnetRuntime` cases (even if
// unused in ANET_MICRO_RUNTIME) for future usage, while adapting freely as needed for ANET_MICRO_RUNTIME.
// - Omit `ErrorReporter*` parameters and log errors via `MicroPrintf`.
// - `ParseCallOnce` and `ParseVarHandle` return `kAnetRuntimeError` (non-POD
// params).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "flatbuffers/vector.h"  // from @flatbuffers
#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {

namespace {

// Utility class for safely allocating POD data. This is useful for avoiding
// leaks in cases where op params are allocated but fail to propagate to the
// parsed op data (e.g., when model parameters are invalid).
class SafeBuiltinDataAllocator {
 public:
  class BuiltinDataDeleter {
   public:
    explicit BuiltinDataDeleter(BuiltinDataAllocator* allocator)
        : allocator_(allocator) {}

    void operator()(void* data) { allocator_->Deallocate(data); }

   private:
    BuiltinDataAllocator* allocator_;
  };

  template <typename T>
  using BuiltinDataPtr = std::unique_ptr<T, BuiltinDataDeleter>;

  explicit SafeBuiltinDataAllocator(BuiltinDataAllocator* allocator)
      : allocator_(allocator) {}

  template <typename T>
  BuiltinDataPtr<T> Allocate() {
    return BuiltinDataPtr<T>(allocator_->AllocatePOD<T>(),
                             BuiltinDataDeleter(allocator_));
  }

 private:
  BuiltinDataAllocator* allocator_;
};

// All the Parse functions take some pointers as params and this function has
// the common DCHECKs to catch if any of those are nullptr.
void CheckParsePointerParams(const Operator* op,
                             BuiltinDataAllocator* allocator,
                             void** builtin_data) {
  ANET_RUNTIME_DCHECK(op != nullptr);
  ANET_RUNTIME_DCHECK(allocator != nullptr);
  ANET_RUNTIME_DCHECK(builtin_data != nullptr);
}

// Copies the contents from the flatbuffer int vector `flat_vector` into the
// int array `buffer`. `flat_vector` and `buffer` represent the same
// configuration operation for a given operation.
template <typename DataType = int32_t>
static AnetRuntimeStatus FlatBufferIntVectorToArray(
    size_t max_size_of_buffer, const flatbuffers::Vector<DataType>* flat_vector,
    DataType* buffer, const char* op_name) {
  if (!flat_vector) {
    MicroPrintf("Input array not provided for operation '%s'.\n", op_name);
    return kAnetRuntimeError;
  } else {
    size_t num_dimensions = flat_vector->size();
    if (num_dimensions > max_size_of_buffer / sizeof(DataType)) {
      MicroPrintf(
          "Found too many dimensions in the input array of operation '%s'.\n",
          op_name);
      return kAnetRuntimeError;
    } else {
      for (size_t i = 0; i < num_dimensions; ++i) {
        buffer[i] = flat_vector->Get(i);
      }
    }
  }
  return kAnetRuntimeOk;
}

// Converts the flatbuffer activation to what is used at runtime.
AnetRuntimeFusedActivation ConvertActivation(ActivationFunctionType activation) {
  switch (activation) {
    case ActivationFunctionType_NONE:
      return kAnetRuntimeActNone;
    case ActivationFunctionType_RELU:
      return kAnetRuntimeActRelu;
    case ActivationFunctionType_RELU_N1_TO_1:
      return kAnetRuntimeActReluN1To1;
    case ActivationFunctionType_RELU6:
      return kAnetRuntimeActRelu6;
    case ActivationFunctionType_TANH:
      return kAnetRuntimeActTanh;
    case ActivationFunctionType_SIGN_BIT:
      return kAnetRuntimeActSignBit;
  }
  return kAnetRuntimeActNone;
}

// Converts the flatbuffer padding enum to what is used at runtime.
AnetRuntimePadding ConvertPadding(Padding padding) {
  switch (padding) {
    case Padding_SAME:
      return kAnetRuntimePaddingSame;
    case Padding_VALID:
      return kAnetRuntimePaddingValid;
  }
  return kAnetRuntimePaddingUnknown;
}

// Converts the flatbuffer mirror padding enum to what is used at runtime.
AnetRuntimeMirrorPaddingMode ConvertMirrorPadding(MirrorPadMode padding) {
  switch (padding) {
    case MirrorPadMode_REFLECT:
      return kAnetRuntimeMirrorPaddingReflect;
    case MirrorPadMode_SYMMETRIC:
      return kAnetRuntimeMirrorPaddingSymmetric;
  }
  return kAnetRuntimeMirrorPaddingUnknown;
}

AnetRuntimeRngAlgorithm ConvertRngAlgorithm(RngAlgorithm algorithm) {
  switch (algorithm) {
    case RngAlgorithm_THREEFRY:
      return kAnetRuntimeRngAlgorithmThreefry;
    case RngAlgorithm_PHILOX:
      return kAnetRuntimeRngAlgorithmPhilox;
    case RngAlgorithm_DEFAULT:
      return kAnetRuntimeRngAlgorithmDefault;
  }
  return kAnetRuntimeRngAlgorithmUnknown;
}

}  // namespace

AnetRuntimeStatus ConvertTensorType(TensorType tensor_type, AnetRuntimeType* type) {
  switch (tensor_type) {
    case TensorType_FLOAT16:
      *type = kAnetRuntimeFloat16;
      return kAnetRuntimeOk;
    case TensorType_BFLOAT16:
      *type = kAnetRuntimeBFloat16;
      return kAnetRuntimeOk;
    case TensorType_FLOAT32:
      *type = kAnetRuntimeFloat32;
      return kAnetRuntimeOk;
    case TensorType_FLOAT64:
      *type = kAnetRuntimeFloat64;
      return kAnetRuntimeOk;
    case TensorType_INT16:
      *type = kAnetRuntimeInt16;
      return kAnetRuntimeOk;
    case TensorType_UINT16:
      *type = kAnetRuntimeUInt16;
      return kAnetRuntimeOk;
    case TensorType_INT32:
      *type = kAnetRuntimeInt32;
      return kAnetRuntimeOk;
    case TensorType_UINT32:
      *type = kAnetRuntimeUInt32;
      return kAnetRuntimeOk;
    case TensorType_UINT8:
      *type = kAnetRuntimeUInt8;
      return kAnetRuntimeOk;
    case TensorType_INT8:
      *type = kAnetRuntimeInt8;
      return kAnetRuntimeOk;
    case TensorType_INT64:
      *type = kAnetRuntimeInt64;
      return kAnetRuntimeOk;
    case TensorType_UINT64:
      *type = kAnetRuntimeUInt64;
      return kAnetRuntimeOk;
    case TensorType_STRING:
      *type = kAnetRuntimeString;
      return kAnetRuntimeOk;
    case TensorType_BOOL:
      *type = kAnetRuntimeBool;
      return kAnetRuntimeOk;
    case TensorType_COMPLEX64:
      *type = kAnetRuntimeComplex64;
      return kAnetRuntimeOk;
    case TensorType_COMPLEX128:
      *type = kAnetRuntimeComplex128;
      return kAnetRuntimeOk;
    case TensorType_RESOURCE:
      *type = kAnetRuntimeResource;
      return kAnetRuntimeOk;
    case TensorType_VARIANT:
      *type = kAnetRuntimeVariant;
      return kAnetRuntimeOk;
    case TensorType_INT4:
      *type = kAnetRuntimeInt4;
      return kAnetRuntimeOk;
    case TensorType_INT2:
      *type = kAnetRuntimeInt2;
      return kAnetRuntimeOk;
    case TensorType_UINT4:
      *type = kAnetRuntimeUInt4;
      return kAnetRuntimeOk;
    case TensorType_FLOAT8_E4M3FN:
      *type = kAnetRuntimeFloat8E4M3FN;
      return kAnetRuntimeOk;
    case TensorType_FLOAT8_E5M2:
      *type = kAnetRuntimeFloat8E5M2;
      return kAnetRuntimeOk;
    default:
      *type = kAnetRuntimeNoType;
      MicroPrintf("Unsupported data type %d in tensor\n", tensor_type);
      return kAnetRuntimeError;
  }
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseAbs(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseAdd(const Operator* op, BuiltinDataAllocator* allocator,
                      void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeAddParams, SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeAddParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const AddOptions* schema_params = op->builtin_options_as_AddOptions();

  if (schema_params != nullptr) {
    params->activation =
        ConvertActivation(schema_params->fused_activation_function());
    params->pot_scale_int16 = schema_params->pot_scale_int16();
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseAddN(const Operator* op, BuiltinDataAllocator* allocator,
                       void** builtin_data) {
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseArgMax(const Operator* op, BuiltinDataAllocator* allocator,
                         void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeArgMaxParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeArgMaxParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const ArgMaxOptions* schema_params = op->builtin_options_as_ArgMaxOptions();

  if (schema_params != nullptr) {
    ANET_RUNTIME_ENSURE_STATUS(
        ConvertTensorType(schema_params->output_type(), &params->output_type));
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseArgMin(const Operator* op, BuiltinDataAllocator* allocator,
                         void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeArgMinParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeArgMinParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const ArgMinOptions* schema_params = op->builtin_options_as_ArgMinOptions();

  if (schema_params != nullptr) {
    ANET_RUNTIME_ENSURE_STATUS(
        ConvertTensorType(schema_params->output_type(), &params->output_type));
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseAssignVariable(const Operator*, BuiltinDataAllocator*,
                                 void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseBatchMatMul(const Operator* op,
                              BuiltinDataAllocator* allocator,
                              void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  auto params = safe_allocator.Allocate<AnetRuntimeBatchMatMulParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }
  if (const auto* bmm_params = op->builtin_options_as_BatchMatMulOptions()) {
    params->adj_x = bmm_params->adj_x();
    params->adj_y = bmm_params->adj_y();
    params->asymmetric_quantize_inputs =
        bmm_params->asymmetric_quantize_inputs();
  }
  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseBatchToSpaceNd(const Operator*, BuiltinDataAllocator*,
                                 void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseBroadcastArgs(const Operator*, BuiltinDataAllocator*,
                                void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseBroadcastTo(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseCallOnce(const Operator* op, BuiltinDataAllocator* allocator,
                           void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeCallOnceParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeCallOnceParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const CallOnceOptions* schema_params =
      op->builtin_options_as_CallOnceOptions();

  if (schema_params != nullptr) {
    params->init_subgraph_index = schema_params->init_subgraph_index();

  } else {
    // The subgraph numbers have no default, and memory planning reads them
    // from the model as soon as parsing succeeds (specs/0070, HRD-6).
    MicroPrintf("CALL_ONCE has no options naming its subgraphs");
    return kAnetRuntimeError;
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseCast(const Operator* op, BuiltinDataAllocator* allocator,
                       void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  auto params = safe_allocator.Allocate<AnetRuntimeCastParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }
  if (const auto* schema_params = op->builtin_options_as_CastOptions()) {
    ANET_RUNTIME_ENSURE_STATUS(ConvertTensorType(schema_params->in_data_type(),
                                            &params->in_data_type));
    ANET_RUNTIME_ENSURE_STATUS(ConvertTensorType(schema_params->out_data_type(),
                                            &params->out_data_type));
  }
  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseCeil(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseConcatenation(const Operator* op,
                                BuiltinDataAllocator* allocator,
                                void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeConcatenationParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeConcatenationParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const ConcatenationOptions* schema_params =
      op->builtin_options_as_ConcatenationOptions();

  if (schema_params != nullptr) {
    params->activation =
        ConvertActivation(schema_params->fused_activation_function());
    params->axis = schema_params->axis();
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseConv2D(const Operator* op, BuiltinDataAllocator* allocator,
                         void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeConvParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeConvParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const Conv2DOptions* schema_params = op->builtin_options_as_Conv2DOptions();

  if (schema_params != nullptr) {
    params->padding = ConvertPadding(schema_params->padding());
    params->stride_width = schema_params->stride_w();
    params->stride_height = schema_params->stride_h();
    params->activation =
        ConvertActivation(schema_params->fused_activation_function());

    params->dilation_width_factor = schema_params->dilation_w_factor();
    params->dilation_height_factor = schema_params->dilation_h_factor();
    ANET_RUNTIME_ENSURE_STATUS(ConvertTensorType(
        schema_params->quantized_bias_type(), &params->quantized_bias_type));
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseCumsum(const Operator* op, BuiltinDataAllocator* allocator,
                         void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  auto params = safe_allocator.Allocate<AnetRuntimeCumsumParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }
  if (const auto* cumsum_params = op->builtin_options_as_CumsumOptions()) {
    params->exclusive = cumsum_params->exclusive();
    params->reverse = cumsum_params->reverse();
  }
  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseCos(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseDepthToSpace(const Operator* op,
                               BuiltinDataAllocator* allocator,
                               void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeDepthToSpaceParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeDepthToSpaceParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const auto* schema_params = op->builtin_options_as_DepthToSpaceOptions();
  if (schema_params != nullptr) {
    params->block_size = schema_params->block_size();
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseDepthwiseConv2D(const Operator* op,
                                  BuiltinDataAllocator* allocator,
                                  void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);

  std::unique_ptr<AnetRuntimeDepthwiseConvParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeDepthwiseConvParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const DepthwiseConv2DOptions* schema_params =
      op->builtin_options_as_DepthwiseConv2DOptions();

  if (schema_params != nullptr) {
    params->padding = ConvertPadding(schema_params->padding());
    params->stride_width = schema_params->stride_w();
    params->stride_height = schema_params->stride_h();
    params->depth_multiplier = schema_params->depth_multiplier();
    params->activation =
        ConvertActivation(schema_params->fused_activation_function());

    params->dilation_width_factor = schema_params->dilation_w_factor();
    params->dilation_height_factor = schema_params->dilation_h_factor();
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseDequantize(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseDiv(const Operator* op, BuiltinDataAllocator* allocator,
                      void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  auto params = safe_allocator.Allocate<AnetRuntimeDivParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }
  if (const auto* schema_params = op->builtin_options_as_DivOptions()) {
    params->activation =
        ConvertActivation(schema_params->fused_activation_function());
  }
  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseDynamicUpdateSlice(const Operator*, BuiltinDataAllocator*,
                                     void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseElu(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseEmbeddingLookup(const Operator*, BuiltinDataAllocator*,
                                  void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseEqual(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseExp(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseExpandDims(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseFill(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseFloor(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseFloorDiv(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseFloorMod(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseFullyConnected(const Operator* op,
                                 BuiltinDataAllocator* allocator,
                                 void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);

  std::unique_ptr<AnetRuntimeFullyConnectedParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeFullyConnectedParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const FullyConnectedOptions* schema_params =
      op->builtin_options_as_FullyConnectedOptions();

  if (schema_params != nullptr) {
    params->activation =
        ConvertActivation(schema_params->fused_activation_function());
    params->keep_num_dims = schema_params->keep_num_dims();
    params->asymmetric_quantize_inputs =
        schema_params->asymmetric_quantize_inputs();
    ANET_RUNTIME_ENSURE_STATUS(ConvertTensorType(
        schema_params->quantized_bias_type(), &params->quantized_bias_type));
    if (const auto* quant_spec = schema_params->quant_spec()) {
      // Borrowed from the model buffer; see AnetRuntimeFullyConnectedParams.
      params->quant_spec = quant_spec->data();
      params->quant_spec_size = static_cast<int>(quant_spec->size());
    }
    switch (schema_params->weights_format()) {
      case FullyConnectedOptionsWeightsFormat_DEFAULT:
        params->weights_format = kAnetRuntimeFullyConnectedWeightsFormatDefault;
        break;
      case FullyConnectedOptionsWeightsFormat_SHUFFLED4x16INT8:
        params->weights_format =
            kAnetRuntimeFullyConnectedWeightsFormatShuffled4x16Int8;
        break;
      default:
        MicroPrintf("Unhandled fully-connected weights format.");
        return kAnetRuntimeError;
    }
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseGather(const Operator* op, BuiltinDataAllocator* allocator,
                         void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  auto params = safe_allocator.Allocate<AnetRuntimeGatherParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }
  params->axis = 0;
  params->batch_dims = 0;
  if (const auto* gather_params = op->builtin_options_as_GatherOptions()) {
    params->axis = gather_params->axis();
    params->batch_dims = gather_params->batch_dims();
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseGatherNd(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseGreater(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseGreaterEqual(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseHardSwish(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseIf(const Operator* op, BuiltinDataAllocator* allocator,
                     void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeIfParams, SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeIfParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const IfOptions* schema_params = op->builtin_options_as_IfOptions();

  if (schema_params != nullptr) {
    params->then_subgraph_index = schema_params->then_subgraph_index();
    params->else_subgraph_index = schema_params->else_subgraph_index();
  } else {
    // The subgraph numbers have no default, and memory planning reads them
    // from the model as soon as parsing succeeds (specs/0070, HRD-6).
    MicroPrintf("IF has no options naming its subgraphs");
    return kAnetRuntimeError;
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseL2Normalization(const Operator* op,
                                  BuiltinDataAllocator* allocator,
                                  void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeL2NormParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeL2NormParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const L2NormOptions* schema_params = op->builtin_options_as_L2NormOptions();

  if (schema_params != nullptr) {
    params->activation =
        ConvertActivation(schema_params->fused_activation_function());
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseLeakyRelu(const Operator* op, BuiltinDataAllocator* allocator,
                            void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  auto params = safe_allocator.Allocate<AnetRuntimeLeakyReluParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }
  if (const auto* leaky_relu_params =
          op->builtin_options_as_LeakyReluOptions()) {
    params->alpha = leaky_relu_params->alpha();
  }
  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseLess(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseLessEqual(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseLog(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseLogicalAnd(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseLogicalNot(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseLogicalOr(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseLogistic(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseLogSoftmax(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseLSTM(const Operator* op, BuiltinDataAllocator* allocator,
                       void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  auto params = safe_allocator.Allocate<AnetRuntimeLSTMParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }
  if (const auto* lstm_params = op->builtin_options_as_LSTMOptions()) {
    params->activation =
        ConvertActivation(lstm_params->fused_activation_function());
    params->cell_clip = lstm_params->cell_clip();
    params->proj_clip = lstm_params->proj_clip();
    switch (lstm_params->kernel_type()) {
      case LSTMKernelType_FULL:
        params->kernel_type = kAnetRuntimeLSTMFullKernel;
        break;
      case LSTMKernelType_BASIC:
        params->kernel_type = kAnetRuntimeLSTMBasicKernel;
        break;
      default:
        MicroPrintf("Unhandled LSTM kernel type: %d",
                    lstm_params->kernel_type());
        return kAnetRuntimeError;
    }
    params->asymmetric_quantize_inputs =
        lstm_params->asymmetric_quantize_inputs();
  } else {
    MicroPrintf("No valid LSTM builtin options exist");
    return kAnetRuntimeError;
  }
  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseMaximum(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseMinimum(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseMirrorPad(const Operator* op, BuiltinDataAllocator* allocator,
                            void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeMirrorPaddingParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeMirrorPaddingParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const MirrorPadOptions* schema_params =
      op->builtin_options_as_MirrorPadOptions();

  if (schema_params != nullptr) {
    params->mode = ConvertMirrorPadding(schema_params->mode());
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseMul(const Operator* op, BuiltinDataAllocator* allocator,
                      void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeMulParams, SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeMulParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const MulOptions* schema_params = op->builtin_options_as_MulOptions();

  if (schema_params != nullptr) {
    params->activation =
        ConvertActivation(schema_params->fused_activation_function());
  } else {
    // Default activation is none.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseNeg(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseNotEqual(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParsePack(const Operator* op, BuiltinDataAllocator* allocator,
                       void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimePackParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimePackParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const PackOptions* schema_params = op->builtin_options_as_PackOptions();

  if (schema_params != nullptr) {
    params->values_count = schema_params->values_count();
    params->axis = schema_params->axis();
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParsePad(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParsePadV2(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParsePool(const Operator* op, BuiltinDataAllocator* allocator,
                       void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimePoolParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimePoolParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const Pool2DOptions* schema_params = op->builtin_options_as_Pool2DOptions();

  if (schema_params != nullptr) {
    params->padding = ConvertPadding(schema_params->padding());
    params->stride_width = schema_params->stride_w();
    params->stride_height = schema_params->stride_h();
    params->filter_width = schema_params->filter_width();
    params->filter_height = schema_params->filter_height();
    params->activation =
        ConvertActivation(schema_params->fused_activation_function());
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParsePow(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParsePrelu(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseQuantize(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseReadVariable(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseReducer(const Operator* op, BuiltinDataAllocator* allocator,
                          void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);

  std::unique_ptr<AnetRuntimeReducerParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeReducerParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const ReducerOptions* schema_params = op->builtin_options_as_ReducerOptions();

  if (schema_params != nullptr) {
    params->keep_dims = schema_params->keep_dims();
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseRelu(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseRelu6(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseReshape(const Operator* op, BuiltinDataAllocator* allocator,
                          void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);

  std::unique_ptr<AnetRuntimeReshapeParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeReshapeParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const ReshapeOptions* schema_params = op->builtin_options_as_ReshapeOptions();

  if (schema_params != nullptr) {
    const flatbuffers::Vector<int32_t>* new_shape = schema_params->new_shape();
    if (new_shape != nullptr) {
      ANET_RUNTIME_ENSURE_STATUS(FlatBufferIntVectorToArray(
          sizeof(params->shape), new_shape, params->shape, "reshape"));
      params->num_dimensions = new_shape->size();
    } else {
      // TODO(b/157480169) TODO(b/147203660): We should either return
      // kAnetRuntimeError or fill in some reasonable defaults in the params struct.
      // We are not doing so until we better undertand the ramifications of
      // changing the legacy behavior.
    }
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseResizeBilinear(const Operator* op,
                                 BuiltinDataAllocator* allocator,
                                 void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeResizeBilinearParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeResizeBilinearParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const ResizeBilinearOptions* schema_params =
      op->builtin_options_as_ResizeBilinearOptions();

  if (schema_params != nullptr) {
    params->align_corners = schema_params->align_corners();
    params->half_pixel_centers = schema_params->half_pixel_centers();
  } else {
    params->align_corners = false;
    params->half_pixel_centers = false;
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseResizeNearestNeighbor(const Operator* op,
                                        BuiltinDataAllocator* allocator,
                                        void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeResizeNearestNeighborParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeResizeNearestNeighborParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const ResizeNearestNeighborOptions* schema_params =
      op->builtin_options_as_ResizeNearestNeighborOptions();

  if (schema_params != nullptr) {
    params->align_corners = schema_params->align_corners();
    params->half_pixel_centers = schema_params->half_pixel_centers();
  } else {
    params->align_corners = false;
    params->half_pixel_centers = false;
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseStablehloReduceWindow(const Operator* op,
                                        BuiltinDataAllocator* allocator,
                                        void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  auto params = safe_allocator.Allocate<AnetRuntimeStablehloReduceWindowParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const StablehloReduceWindowOptions* schema_params =
      op->builtin_options_2_as_StablehloReduceWindowOptions();
  if (schema_params) {
    if (!schema_params->window_dimensions() ||
        schema_params->window_dimensions()->size() == 0) {
      MicroPrintf(
          "'window_dimensions' attribute is not optional for "
          "'stablehlo.reduce_window' and cannot be empty.");
      return kAnetRuntimeError;
    }

    const size_t rank = schema_params->window_dimensions()->size();

    auto LoadAttr = [](int64_t* params_array, size_t params_array_size_bytes,
                       const flatbuffers::Vector<int64_t>* flatbuffer_vector,
                       const char* attr_name, const size_t expected_size,
                       const int64_t fill_value) -> AnetRuntimeStatus {
      if (flatbuffer_vector && flatbuffer_vector->size()) {
        if (expected_size != 0 && flatbuffer_vector->size() != expected_size) {
          MicroPrintf(
              "'%s' attribute of 'stablehlo.reduce_window' does not have the "
              "expected size (%llu != %llu).",
              attr_name, flatbuffer_vector->size(), expected_size);
          return kAnetRuntimeError;
        }
        AnetRuntimeStatus status = FlatBufferIntVectorToArray(
            params_array_size_bytes, flatbuffer_vector, params_array,
            "stablehlo.reduce_window");
        if (status != kAnetRuntimeOk) {
          MicroPrintf("Check the '%s' attribute.", attr_name);
          return status;
        }
      } else {
        std::fill_n(params_array, params_array_size_bytes / sizeof(int64_t),
                    fill_value);
      }
      return kAnetRuntimeOk;
    };

    ANET_RUNTIME_ENSURE_STATUS(
        LoadAttr(params->window_dimensions, sizeof(params->window_dimensions),
                 schema_params->window_dimensions(), "window_dimensions",
                 /*expected_size=*/rank, /*fill_value=*/1));
    ANET_RUNTIME_ENSURE_STATUS(
        LoadAttr(params->window_strides, sizeof(params->window_strides),
                 schema_params->window_strides(), "window_strides",
                 /*expected_size=*/rank, /*fill_value=*/1));
    ANET_RUNTIME_ENSURE_STATUS(
        LoadAttr(params->base_dilations, sizeof(params->base_dilations),
                 schema_params->base_dilations(), "base_dilations",
                 /*expected_size=*/rank, /*fill_value=*/1));
    ANET_RUNTIME_ENSURE_STATUS(
        LoadAttr(params->window_dilations, sizeof(params->window_dilations),
                 schema_params->window_dilations(), "window_dilations",
                 /*expected_size=*/rank, /*fill_value=*/1));
    ANET_RUNTIME_ENSURE_STATUS(LoadAttr(params->padding, sizeof(params->padding),
                                   schema_params->padding(), "padding",
                                   /*expected_size=*/2 * rank,
                                   /*fill_value=*/0));

    params->body_subgraph_index = schema_params->body_subgraph_index();
    *builtin_data = params.release();
    return kAnetRuntimeOk;
  }
  MicroPrintf("Could not get 'stablehlo.reduce_window' operation parameters.");
  return kAnetRuntimeError;
}

AnetRuntimeStatus ParseStablehloScatter(const Operator* op,
                                   BuiltinDataAllocator* allocator,
                                   void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeStablehloScatterParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeStablehloScatterParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const StablehloScatterOptions* schema_params =
      op->builtin_options_2_as_StablehloScatterOptions();
  if (schema_params) {
    params->indices_are_sorted = schema_params->indices_are_sorted();

    if (schema_params->update_window_dims()) {
      ANET_RUNTIME_ENSURE_STATUS(FlatBufferIntVectorToArray<int64_t>(
          sizeof(params->update_window_dims),
          schema_params->update_window_dims(), params->update_window_dims,
          "stablehlo_scatter"));
      params->num_update_window_dims =
          schema_params->update_window_dims()->size();
    }

    if (schema_params->inserted_window_dims()) {
      ANET_RUNTIME_ENSURE_STATUS(FlatBufferIntVectorToArray<int64_t>(
          sizeof(params->inserted_window_dims),
          schema_params->inserted_window_dims(), params->inserted_window_dims,
          "stablehlo_scatter"));
      params->num_inserted_window_dims =
          schema_params->inserted_window_dims()->size();
    }

    if (schema_params->scatter_dims_to_operand_dims()) {
      ANET_RUNTIME_ENSURE_STATUS(FlatBufferIntVectorToArray<int64_t>(
          sizeof(params->scatter_dims_to_operand_dims),
          schema_params->scatter_dims_to_operand_dims(),
          params->scatter_dims_to_operand_dims, "stablehlo_scatter"));
      params->num_scatter_dims_to_operand_dims =
          schema_params->scatter_dims_to_operand_dims()->size();
    }

    params->index_vector_dim = schema_params->index_vector_dim();
    params->unique_indices = schema_params->unique_indices();
    params->update_computation_subgraph_index =
        schema_params->update_computation_subgraph_index();
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }
  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseStablehloRngBitGenerator(const Operator* op,
                                           BuiltinDataAllocator* allocator,
                                           void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeStablehloRngBitGeneratorParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeStablehloRngBitGeneratorParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const StablehloRngBitGeneratorOptions* schema_params =
      op->builtin_options_2_as_StablehloRngBitGeneratorOptions();
  if (schema_params != nullptr) {
    params->algorithm = ConvertRngAlgorithm(schema_params->algorithm());
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseStablehloGather(const Operator* op,
                                  BuiltinDataAllocator* allocator,
                                  void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeStablehloGatherParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeStablehloGatherParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const StablehloGatherOptions* schema_params =
      op->builtin_options_2_as_StablehloGatherOptions();

  if (schema_params != nullptr) {
    if (schema_params->offset_dims()) {
      ANET_RUNTIME_ENSURE_STATUS(FlatBufferIntVectorToArray<int64_t>(
          /*max_size_of_buffer=*/sizeof(params->offset_dims),
          /*flat_vector=*/schema_params->offset_dims(),
          /*buffer=*/params->offset_dims, /*op_name=*/"stablehlo_gather"));
      params->num_offset_dims = schema_params->offset_dims()->size();
    }

    if (schema_params->collapsed_slice_dims()) {
      ANET_RUNTIME_ENSURE_STATUS(FlatBufferIntVectorToArray<int64_t>(
          sizeof(params->collapsed_slice_dims),
          schema_params->collapsed_slice_dims(), params->collapsed_slice_dims,
          "stablehlo_gather"));
      params->num_collapsed_slice_dims =
          schema_params->collapsed_slice_dims()->size();
    }

    if (schema_params->start_index_map()) {
      ANET_RUNTIME_ENSURE_STATUS(FlatBufferIntVectorToArray<int64_t>(
          sizeof(params->start_index_map), schema_params->start_index_map(),
          params->start_index_map, "stablehlo_gather"));
      params->num_start_index_map = schema_params->start_index_map()->size();
    }

    params->index_vector_dim = schema_params->index_vector_dim();

    if (schema_params->slice_sizes()) {
      ANET_RUNTIME_ENSURE_STATUS(FlatBufferIntVectorToArray<int64_t>(
          sizeof(params->slice_sizes), schema_params->slice_sizes(),
          params->slice_sizes, "stablehlo_gather"));
      params->num_slice_sizes = schema_params->slice_sizes()->size();
    }

    params->indices_are_sorted = schema_params->indices_are_sorted();
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseStablehloPad(const Operator* op,
                               BuiltinDataAllocator* allocator,
                               void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  auto params = safe_allocator.Allocate<AnetRuntimeStablehloPadParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }
  const StablehloPadOptions* schema_params =
      op->builtin_options_2_as_StablehloPadOptions();

  if (schema_params) {
    auto LoadAttr =
        [](int64_t* params_array, const size_t params_array_size_bytes,
           const flatbuffers::Vector<int64_t>* const flatbuffer_vector,
           const char* const attr_name) -> AnetRuntimeStatus {
      AnetRuntimeStatus status =
          FlatBufferIntVectorToArray(params_array_size_bytes, flatbuffer_vector,
                                     params_array, "stablehlo.pad");
      if (status != kAnetRuntimeOk) {
        MicroPrintf("Check the '%s' attribute.", attr_name);
      }
      return status;
    };

    ANET_RUNTIME_ENSURE_STATUS(
        LoadAttr(params->edge_padding_low, sizeof(params->edge_padding_low),
                 schema_params->edge_padding_low(), "edge_padding_low"));
    ANET_RUNTIME_ENSURE_STATUS(
        LoadAttr(params->edge_padding_high, sizeof(params->edge_padding_high),
                 schema_params->edge_padding_high(), "edge_padding_high"));
    ANET_RUNTIME_ENSURE_STATUS(
        LoadAttr(params->interior_padding, sizeof(params->interior_padding),
                 schema_params->interior_padding(), "interior_padding"));
    if (schema_params->edge_padding_low()->size() !=
            schema_params->edge_padding_high()->size() ||
        schema_params->edge_padding_low()->size() !=
            schema_params->interior_padding()->size()) {
      MicroPrintf(
          "'stablehlo.pad' operation parameter array sizes "
          "are not consistent.");
      return kAnetRuntimeError;
    }
    *builtin_data = params.release();
    return kAnetRuntimeOk;
  }
  MicroPrintf("Could not get 'stablehlo.pad' operation parameters.");
  return kAnetRuntimeError;
}

AnetRuntimeStatus ParseStablehloComposite(const Operator* op,
                                     BuiltinDataAllocator* allocator,
                                     void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  auto params = safe_allocator.Allocate<AnetRuntimeStablehloCompositeParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }
  const StableHLOCompositeOptions* schema_params =
      op->builtin_options_2_as_StableHLOCompositeOptions();
  if (schema_params) {
    if (schema_params->name() == nullptr) {
      MicroPrintf("'stablehlo.composite' missing required option 'name'.");
      return kAnetRuntimeError;
    }
    if (schema_params->composite_attributes() == nullptr) {
      MicroPrintf(
          "'stablehlo.composite' missing required option "
          "'composite_attributes'.");
      return kAnetRuntimeError;
    }
    params->name = schema_params->name()->c_str();
    params->version = schema_params->version();
    params->subgraph_index = schema_params->decomposition_subgraph_index();
    params->attributes = schema_params->composite_attributes()->data();
    params->attributes_size = schema_params->composite_attributes()->size();
    *builtin_data = params.release();
    return kAnetRuntimeOk;
  }
  MicroPrintf("Could not get 'stablehlo.composite' operation parameters.");
  return kAnetRuntimeError;
}

AnetRuntimeStatus ParseStablehloShiftLeft(const Operator* op,
                                     BuiltinDataAllocator* allocator,
                                     void** builtin_data) {
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseStablehloCase(const Operator* op,
                                BuiltinDataAllocator* allocator,
                                void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  auto params = safe_allocator.Allocate<AnetRuntimeStablehloCaseParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const StablehloCaseOptions* schema_params =
      op->builtin_options_2_as_StablehloCaseOptions();
  if (schema_params) {
    auto LoadAttr =
        [](int32_t* params_array, const size_t params_array_size_bytes,
           const flatbuffers::Vector<int32_t>* const flatbuffer_vector,
           const char* const attr_name) -> AnetRuntimeStatus {
      AnetRuntimeStatus status =
          FlatBufferIntVectorToArray(params_array_size_bytes, flatbuffer_vector,
                                     params_array, "stablehlo.case");
      if (status != kAnetRuntimeOk) {
        MicroPrintf("Check the '%s' attribute.", attr_name);
      }
      return status;
    };

    ANET_RUNTIME_ENSURE_STATUS(LoadAttr(params->branch_subgraph_indices,
                                   sizeof(params->branch_subgraph_indices),
                                   schema_params->branch_subgraph_indices(),
                                   "branch subgraph indices"));
    params->num_branches = schema_params->branch_subgraph_indices()->size();
    *builtin_data = params.release();
    return kAnetRuntimeOk;
  }
  MicroPrintf("Could not get 'stablehlo.case' operation parameters.");
  return kAnetRuntimeError;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseReverseV2(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseRound(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseRsqrt(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseSelect(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseSelectV2(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseShape(const Operator* op, BuiltinDataAllocator* allocator,
                        void** builtin_data) {
  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeShapeParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeShapeParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const ShapeOptions* schema_params = op->builtin_options_as_ShapeOptions();

  if (schema_params != nullptr) {
    ANET_RUNTIME_ENSURE_STATUS(
        ConvertTensorType(schema_params->out_type(), &params->out_type));
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseSin(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseSlice(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseSoftmax(const Operator* op, BuiltinDataAllocator* allocator,
                          void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeSoftmaxParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeSoftmaxParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const SoftmaxOptions* schema_params = op->builtin_options_as_SoftmaxOptions();

  if (schema_params != nullptr) {
    params->beta = schema_params->beta();
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseSpaceToBatchNd(const Operator*, BuiltinDataAllocator*,
                                 void**) {
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseSpaceToDepth(const Operator* op,
                               BuiltinDataAllocator* allocator,
                               void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeSpaceToDepthParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeSpaceToDepthParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const auto* schema_params = op->builtin_options_as_SpaceToDepthOptions();
  if (schema_params != nullptr) {
    params->block_size = schema_params->block_size();
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseSplit(const Operator* op, BuiltinDataAllocator* allocator,
                        void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeSplitParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeSplitParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const SplitOptions* schema_params = op->builtin_options_as_SplitOptions();

  if (schema_params != nullptr) {
    params->num_splits = schema_params->num_splits();
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseSplitV(const Operator* op, BuiltinDataAllocator* allocator,
                         void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);
  SafeBuiltinDataAllocator safe_allocator(allocator);

  std::unique_ptr<AnetRuntimeSplitVParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeSplitVParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const SplitVOptions* schema_params = op->builtin_options_as_SplitVOptions();

  if (schema_params != nullptr) {
    params->num_splits = schema_params->num_splits();
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseUnidirectionalSequenceLSTM(const Operator* op,
                                             BuiltinDataAllocator* allocator,
                                             void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);
  SafeBuiltinDataAllocator safe_allocator(allocator);
  auto params =
      safe_allocator.Allocate<AnetRuntimeUnidirectionalSequenceLSTMParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }
  if (const auto* seq_lstm_params =
          op->builtin_options_as_UnidirectionalSequenceLSTMOptions()) {
    params->activation =
        ConvertActivation(seq_lstm_params->fused_activation_function());
    params->cell_clip = seq_lstm_params->cell_clip();
    params->proj_clip = seq_lstm_params->proj_clip();
    params->time_major = seq_lstm_params->time_major();
    params->asymmetric_quantize_inputs =
        seq_lstm_params->asymmetric_quantize_inputs();
    params->diagonal_recurrent_tensors =
        seq_lstm_params->diagonal_recurrent_tensors();
  }
  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseSqueeze(const Operator* op, BuiltinDataAllocator* allocator,
                          void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);
  SafeBuiltinDataAllocator safe_allocator(allocator);

  std::unique_ptr<AnetRuntimeSqueezeParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeSqueezeParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const SqueezeOptions* schema_params = op->builtin_options_as_SqueezeOptions();

  if (schema_params != nullptr) {
    const auto* squeeze_dims = schema_params->squeeze_dims();
    if (squeeze_dims != nullptr) {
      ANET_RUNTIME_ENSURE_STATUS(
          FlatBufferIntVectorToArray(sizeof(params->squeeze_dims), squeeze_dims,
                                     params->squeeze_dims, "squeeze"));
      params->num_squeeze_dims = squeeze_dims->size();
    } else {
      params->num_squeeze_dims = 0;
    }
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseSqrt(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseSquare(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseSquaredDifference(const Operator*, BuiltinDataAllocator*,
                                    void**) {
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseStridedSlice(const Operator* op,
                               BuiltinDataAllocator* allocator,
                               void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeStridedSliceParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeStridedSliceParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const StridedSliceOptions* schema_params =
      op->builtin_options_as_StridedSliceOptions();

  if (schema_params != nullptr) {
    params->begin_mask = schema_params->begin_mask();
    params->end_mask = schema_params->end_mask();
    params->ellipsis_mask = schema_params->ellipsis_mask();
    params->new_axis_mask = schema_params->new_axis_mask();
    params->shrink_axis_mask = schema_params->shrink_axis_mask();
    params->offset = schema_params->offset();
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseSub(const Operator* op, BuiltinDataAllocator* allocator,
                      void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeSubParams, SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeSubParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const SubOptions* schema_params = op->builtin_options_as_SubOptions();

  if (schema_params != nullptr) {
    params->activation =
        ConvertActivation(schema_params->fused_activation_function());
    params->pot_scale_int16 = schema_params->pot_scale_int16();
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseSvdf(const Operator* op, BuiltinDataAllocator* allocator,
                       void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeSVDFParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeSVDFParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const SVDFOptions* schema_params = op->builtin_options_as_SVDFOptions();
  if (schema_params != nullptr) {
    params->rank = schema_params->rank();
    params->activation =
        ConvertActivation(schema_params->fused_activation_function());
    params->asymmetric_quantize_inputs =
        schema_params->asymmetric_quantize_inputs();
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseTanh(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}
//
// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseTranspose(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseTransposeConv(const Operator* op,
                                BuiltinDataAllocator* allocator,
                                void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeTransposeConvParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeTransposeConvParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }
  const TransposeConvOptions* transpose_conv_params =
      op->builtin_options_as_TransposeConvOptions();
  if (transpose_conv_params != nullptr) {
    params->padding = ConvertPadding(transpose_conv_params->padding());
    params->stride_width = transpose_conv_params->stride_w();
    params->stride_height = transpose_conv_params->stride_h();

    params->activation =
        ConvertActivation(transpose_conv_params->fused_activation_function());
    ANET_RUNTIME_ENSURE_STATUS(
        ConvertTensorType(transpose_conv_params->quantized_bias_type(),
                          &params->quantized_bias_type));
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }
  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseUnpack(const Operator* op, BuiltinDataAllocator* allocator,
                         void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeUnpackParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeUnpackParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const UnpackOptions* schema_params = op->builtin_options_as_UnpackOptions();

  if (schema_params != nullptr) {
    params->num = schema_params->num();
    params->axis = schema_params->axis();
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseVarHandle(const Operator* op, BuiltinDataAllocator* allocator,
                            void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeVarHandleParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeVarHandleParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const VarHandleOptions* schema_params =
      op->builtin_options_as_VarHandleOptions();

  if (schema_params != nullptr) {
    if (schema_params->container()) {
      params->container = schema_params->container()->c_str();
    }
    if (schema_params->shared_name()) {
      params->shared_name = schema_params->shared_name()->c_str();
    }
  } else {
    // TODO(b/157480169): We should either return kAnetRuntimeError or fill in some
    // reasonable defaults in the params struct. We are not doing so until we
    // better understand the ramifications of changing the legacy behavior.
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ParseWhile(const Operator* op, BuiltinDataAllocator* allocator,
                        void** builtin_data) {
  CheckParsePointerParams(op, allocator, builtin_data);

  SafeBuiltinDataAllocator safe_allocator(allocator);
  std::unique_ptr<AnetRuntimeWhileParams,
                  SafeBuiltinDataAllocator::BuiltinDataDeleter>
      params = safe_allocator.Allocate<AnetRuntimeWhileParams>();
  if (params == nullptr) {
    MicroPrintf("Failed to allocate memory for builtin_data\n");
    return kAnetRuntimeError;
  }

  const WhileOptions* schema_params = op->builtin_options_as_WhileOptions();

  if (schema_params != nullptr) {
    params->cond_subgraph_index = schema_params->cond_subgraph_index();
    params->body_subgraph_index = schema_params->body_subgraph_index();
  } else {
    // The subgraph numbers have no default, and memory planning reads them
    // from the model as soon as parsing succeeds (specs/0070, HRD-6).
    MicroPrintf("WHILE has no options naming its subgraphs");
    return kAnetRuntimeError;
  }

  *builtin_data = params.release();
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseZerosLike(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseBitwiseXor(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

// We have this parse function instead of directly returning kAnetRuntimeOk from the
// switch-case in ParseOpData because this function is used as part of the
// selective registration for the OpResolver implementation in micro.
AnetRuntimeStatus ParseRightShift(const Operator*, BuiltinDataAllocator*, void**) {
  return kAnetRuntimeOk;
}

AnetRuntimeStatus CallBuiltinParseFunction(AnetRuntimeBridgeBuiltinParseFunction parser,
                                      const Operator* op,
                                      BuiltinDataAllocator* allocator,
                                      void** builtin_data) {
  return parser(op, allocator, builtin_data);
}

}  // namespace micro
}  // namespace anet_runtime
