#include "model_check.h"

#include "operators.h"
#include "subgraph_calls.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "anet_runtime/micro/flatbuffer_conversions.h"
#include "anet_runtime/micro/flatbuffer_utils.h"
#include "anet_runtime/micro/kernels/internal/runtime_shape.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_interpreter.h"
#include "flatbuffers/flexbuffers.h"

namespace anet_micro {
namespace {

// Larger than any microcontroller's memory and small enough that the runtime's byte counts,
// element count times at most 16 bytes per element, never overflow a 32-bit size_t.
constexpr uint64_t kMaximumTensorElements = (uint64_t{1} << 31) / 16;

// A buffer or option offset above 1 points at data outside the flatbuffer (the format's way to
// store models over 2 GB); the runtime cannot read such data, so a model using it is refused.
constexpr uint64_t kLargestInBufferOffset = 1;

template <typename Index>
bool IndexIsBelow(Index index, size_t limit) {
  return index >= 0 && static_cast<uint64_t>(index) < limit;
}

bool TensorIndicesAreValid(const flatbuffers::Vector<int32_t>* indices, size_t tensor_count,
                           bool optional_allowed) {
  if (indices == nullptr) {
    return true;
  }
  for (const int32_t index : *indices) {
    const bool is_optional_absent = optional_allowed && index == -1;
    if (!is_optional_absent && !IndexIsBelow(index, tensor_count)) {
      return false;
    }
  }
  return true;
}

// Kernels index a per-channel tensor's shape by its quantized dimension and expect one scale per
// channel. Converters write the filter's quantized dimension into one-dimensional bias tensors
// too (measured on the person detection model: rank 1, dimension 3), and the runtime reads a
// bias's scales by element, so a vector needs one scale per element instead.
bool PerChannelScalesFitTheShape(const anet_runtime::Tensor& tensor, int32_t quantized_dimension,
                                 size_t scale_count) {
  const auto* shape = tensor.shape();
  if (shape == nullptr || shape->size() == 0) {
    return false;
  }
  if (shape->size() == 1) {
    return static_cast<size_t>(shape->Get(0)) == scale_count;
  }
  if (!IndexIsBelow(quantized_dimension, shape->size())) {
    return false;
  }
  return static_cast<size_t>(shape->Get(static_cast<flatbuffers::uoffset_t>(quantized_dimension))) ==
         scale_count;
}

struct ZeroPointRange {
  int64_t lowest;
  int64_t highest;
};

// The runtime keeps a zero point as int32, and a zero point outside its element type's range
// makes the kernels' offset arithmetic overflow (specs/0070, HRD-4).
ZeroPointRange ZeroPointRangeOf(anet_runtime::TensorType type) {
  switch (type) {
    case anet_runtime::TensorType_INT4:
      return {-8, 7};
    case anet_runtime::TensorType_INT8:
      return {std::numeric_limits<int8_t>::min(), std::numeric_limits<int8_t>::max()};
    case anet_runtime::TensorType_UINT8:
      return {0, std::numeric_limits<uint8_t>::max()};
    case anet_runtime::TensorType_INT16:
      return {std::numeric_limits<int16_t>::min(), std::numeric_limits<int16_t>::max()};
    case anet_runtime::TensorType_UINT16:
      return {0, std::numeric_limits<uint16_t>::max()};
    default:
      return {std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max()};
  }
}

bool QuantizationValuesAreValid(const anet_runtime::QuantizationParameters& quantization,
                                anet_runtime::TensorType type) {
  if (const auto* scales = quantization.scale()) {
    for (const float scale : *scales) {
      if (!std::isfinite(scale) || !(scale > 0.0f)) {
        return false;
      }
    }
  }
  if (const auto* zero_points = quantization.zero_point()) {
    // The verifier aligns a vector only to its 4-byte length, but zero points
    // are 64-bit and are read in place by this check and by the runtime.
    if (reinterpret_cast<uintptr_t>(zero_points->data()) % alignof(int64_t) !=
        0) {
      return false;
    }
    const ZeroPointRange range = ZeroPointRangeOf(type);
    for (const int64_t zero_point : *zero_points) {
      if (zero_point < range.lowest || zero_point > range.highest) {
        return false;
      }
    }
  }
  return true;
}

// Constant data shorter than the shape lets kernels read past it into the rest of the model,
// and longer data means the shape is not what the converter wrote (specs/0070, HRD-3). Types
// without a fixed element size (strings, resources, variants) are left to their kernels.
bool ConstantDataFitsTheShape(const anet_runtime::Tensor& tensor, const anet_runtime::Buffer& buffer,
                              uint64_t element_count) {
  const auto* data = buffer.data();
  if (data == nullptr || data->size() == 0) {
    return true;
  }
  anet_runtime::AnetRuntimeType runtime_type;
  if (anet_runtime::ConvertTensorType(tensor.type(), &runtime_type) != anet_runtime::kAnetRuntimeOk) {
    return false;
  }
  const int bits_per_element = anet_runtime::AnetRuntimeTypeGetSizeBits(runtime_type);
  if (bits_per_element <= 0) {
    return true;
  }
  const uint64_t expected_bytes =
      (element_count * static_cast<uint64_t>(bits_per_element) + 7) / 8;
  if (data->size() != expected_bytes) {
    return false;
  }
  // Kernels read constant data in place as their element type, which the
  // verifier does not align; converters align every buffer to 16 bytes.
  const uint64_t element_bytes = static_cast<uint64_t>(bits_per_element) / 8;
  const uint64_t required_alignment = element_bytes > 8 ? 8 : element_bytes;
  if (required_alignment > 1 &&
      reinterpret_cast<uintptr_t>(data->data()) % required_alignment != 0) {
    return false;
  }
  // A C++ bool holding anything but 0 or 1 is undefined when a kernel reads it.
  if (runtime_type == anet_runtime::kAnetRuntimeBool) {
    for (const uint8_t byte : *data) {
      if (byte > 1) {
        return false;
      }
    }
  }
  return true;
}

bool TensorIsValid(const anet_runtime::Tensor& tensor,
                   const flatbuffers::Vector<flatbuffers::Offset<anet_runtime::Buffer>>& buffers) {
  if (tensor.buffer() >= buffers.size() || tensor.sparsity() != nullptr) {
    return false;
  }
  uint64_t element_count = 1;
  if (const auto* shape = tensor.shape()) {
    // Kernels copy shapes into a fixed array of this many dimensions (specs/0070, HRD-2).
    if (shape->size() > static_cast<flatbuffers::uoffset_t>(anet_runtime::RuntimeShape::kMaxSmallSize)) {
      return false;
    }
    for (const int32_t dimension : *shape) {
      if (dimension < 0) {
        return false;
      }
      element_count *= static_cast<uint64_t>(dimension);
      if (element_count > kMaximumTensorElements) {
        return false;
      }
    }
  }
  if (const auto* quantization = tensor.quantization()) {
    const auto* scales = quantization->scale();
    const auto* zero_points = quantization->zero_point();
    const size_t scale_count = scales == nullptr ? 0 : scales->size();
    const size_t zero_point_count = zero_points == nullptr ? 0 : zero_points->size();
    if (scale_count != zero_point_count && zero_point_count != 0) {
      return false;
    }
    if (scale_count > 1 && !PerChannelScalesFitTheShape(tensor, quantization->quantized_dimension(),
                                                         scale_count)) {
      return false;
    }
    if (!QuantizationValuesAreValid(*quantization, tensor.type())) {
      return false;
    }
  }
  return ConstantDataFitsTheShape(tensor, *buffers.Get(tensor.buffer()), element_count);
}

// The FlexBuffer verifier checks every offset's alignment against the buffer's start, but not
// the position of the root reference itself, which a builder always aligns to the root's width.
// A misaligned 8-byte root is read with an instruction a Cortex-M cannot run on an unaligned
// address, so it faults on the device while x86 reads it (specs/0076, FUP-17).
bool FlexBufferRootIsAligned(const flatbuffers::Vector<uint8_t>& options) {
  constexpr size_t kPackedTypeAndWidthBytes = 2;
  if (options.size() < kPackedTypeAndWidthBytes) {
    return false;
  }
  const size_t root_byte_width = options.Get(options.size() - 1);
  const size_t root_end = options.size() - kPackedTypeAndWidthBytes;
  return root_byte_width != 0 && root_byte_width <= root_end && root_end % root_byte_width == 0;
}

// Custom options are read as a FlexBuffer by the kernels without any check of their own
// (specs/0070, HRD-5).
bool CustomOptionsAreValid(const anet_runtime::Operator& op) {
  const auto* options = op.custom_options();
  if (options == nullptr || options->size() == 0) {
    return true;
  }
  return FlexBufferRootIsAligned(*options) &&
         flexbuffers::VerifyBuffer(options->data(), options->size());
}

bool SubgraphReferencesAreValid(const anet_runtime::Operator& op, size_t subgraph_count) {
  if (const auto* if_options = op.builtin_options_as_IfOptions()) {
    return IndexIsBelow(if_options->then_subgraph_index(), subgraph_count) &&
           IndexIsBelow(if_options->else_subgraph_index(), subgraph_count);
  }
  if (const auto* while_options = op.builtin_options_as_WhileOptions()) {
    return IndexIsBelow(while_options->cond_subgraph_index(), subgraph_count) &&
           IndexIsBelow(while_options->body_subgraph_index(), subgraph_count);
  }
  if (const auto* call_once_options = op.builtin_options_as_CallOnceOptions()) {
    return IndexIsBelow(call_once_options->init_subgraph_index(), subgraph_count);
  }
  return true;
}

// Kernels write their outputs and firmware writes the model's inputs in place, so a tensor with
// constant data in either role would have its data written into the model bytes, which a device
// keeps in flash (specs/0076, FUP-15). The indices must already be known to be in range.
bool NoneHoldConstantData(
    const flatbuffers::Vector<int32_t>& indices,
    const flatbuffers::Vector<flatbuffers::Offset<anet_runtime::Tensor>>& tensors,
    const flatbuffers::Vector<flatbuffers::Offset<anet_runtime::Buffer>>& buffers) {
  for (const int32_t index : indices) {
    const auto* data =
        buffers.Get(tensors.Get(static_cast<flatbuffers::uoffset_t>(index))->buffer())->data();
    if (data != nullptr && data->size() != 0) {
      return false;
    }
  }
  return true;
}

bool SubgraphIsValid(const anet_runtime::SubGraph& subgraph,
                     const flatbuffers::Vector<flatbuffers::Offset<anet_runtime::Buffer>>& buffers,
                     size_t operator_code_count, size_t subgraph_count) {
  const auto* tensors = subgraph.tensors();
  // The runtime reads every subgraph's tensor list without a null check.
  if (tensors == nullptr) {
    return false;
  }
  const size_t tensor_count = tensors->size();
  for (const anet_runtime::Tensor *tensor : *tensors) {
    if (!TensorIsValid(*tensor, buffers)) {
      return false;
    }
  }
  // The interpreter reads every subgraph's input and output lists without a null check.
  if (subgraph.inputs() == nullptr || subgraph.outputs() == nullptr) {
    return false;
  }
  if (!TensorIndicesAreValid(subgraph.inputs(), tensor_count, false) ||
      !TensorIndicesAreValid(subgraph.outputs(), tensor_count, false) ||
      !NoneHoldConstantData(*subgraph.inputs(), *tensors, buffers)) {
    return false;
  }
  const auto* operators = subgraph.operators();
  if (operators == nullptr) {
    return true;
  }
  for (const anet_runtime::Operator* op : *operators) {
    // The runtime reads every operator's input and output lists without a null check
    // (specs/0070, HRD-1).
    if (op->inputs() == nullptr || op->outputs() == nullptr) {
      return false;
    }
    if (op->opcode_index() >= operator_code_count ||
        op->large_custom_options_offset() > kLargestInBufferOffset ||
        !TensorIndicesAreValid(op->inputs(), tensor_count, true) ||
        !TensorIndicesAreValid(op->outputs(), tensor_count, false) ||
        !NoneHoldConstantData(*op->outputs(), *tensors, buffers) ||
        !TensorIndicesAreValid(op->intermediates(), tensor_count, false) ||
        !SubgraphReferencesAreValid(*op, subgraph_count) || !CustomOptionsAreValid(*op)) {
      return false;
    }
  }
  return true;
}

bool BuffersAreValid(const anet_runtime::Model& model, size_t buffer_count) {
  for (const anet_runtime::Buffer* buffer : *model.buffers()) {
    if (buffer->offset() > kLargestInBufferOffset) {
      return false;
    }
  }
  if (const auto* metadata_buffers = model.metadata_buffer()) {
    for (const int32_t index : *metadata_buffers) {
      if (!IndexIsBelow(index, buffer_count)) {
        return false;
      }
    }
  }
  if (const auto* metadata = model.metadata()) {
    for (const anet_runtime::Metadata* entry : *metadata) {
      if (entry->buffer() >= buffer_count) {
        return false;
      }
    }
  }
  return true;
}

// An offline memory plan places tensors in the arena at offsets the model gives, and the runtime
// reads the plan without checking it: its length, and offsets before the arena's start or off its
// 16-byte alignment, which kernels' wide loads assume (specs/0076, FUP-18). The runtime's own
// planner checks that the planned end fits the arena.
constexpr char kOfflinePlanName[] = "OfflineMemoryAllocation";
constexpr size_t kOfflinePlanHeaderWords = 3;
constexpr size_t kOfflinePlanCountWord = 2;
constexpr int32_t kOnlinePlannedTensor = -1;
constexpr int32_t kArenaAlignment = 16;

int32_t ReadPlanWord(const uint8_t* plan, size_t word) {
  int32_t value;
  std::memcpy(&value, plan + word * sizeof(int32_t), sizeof(value));
  return value;
}

bool OfflinePlanIsValid(const anet_runtime::Buffer& buffer) {
  const auto* plan = buffer.data();
  if (plan == nullptr || plan->size() % sizeof(int32_t) != 0 ||
      plan->size() < kOfflinePlanHeaderWords * sizeof(int32_t)) {
    return false;
  }
  const size_t word_count = plan->size() / sizeof(int32_t);
  const int32_t offset_count = ReadPlanWord(plan->data(), kOfflinePlanCountWord);
  if (offset_count < 0 || static_cast<size_t>(offset_count) != word_count - kOfflinePlanHeaderWords) {
    return false;
  }
  for (size_t word = kOfflinePlanHeaderWords; word < word_count; ++word) {
    const int32_t offset = ReadPlanWord(plan->data(), word);
    if (offset != kOnlinePlannedTensor && (offset < 0 || offset % kArenaAlignment != 0)) {
      return false;
    }
  }
  return true;
}

bool OfflinePlansAreValid(const anet_runtime::Model& model) {
  const auto* metadata = model.metadata();
  if (metadata == nullptr) {
    return true;
  }
  for (const anet_runtime::Metadata* entry : *metadata) {
    const flatbuffers::String* name = entry->name();
    const bool names_offline_plan = name != nullptr && name->size() == sizeof(kOfflinePlanName) - 1 &&
                                    std::memcmp(name->data(), kOfflinePlanName, name->size()) == 0;
    if (names_offline_plan && !OfflinePlanIsValid(*model.buffers()->Get(entry->buffer()))) {
      return false;
    }
  }
  return true;
}

void CopyOperatorName(const flatbuffers::String* name, anet_micro_failure& failure) {
  if (name == nullptr) {
    return;
  }
  const size_t copied = name->size() < ANET_MICRO_OPERATOR_NAME_BYTES - 1
                            ? name->size()
                            : ANET_MICRO_OPERATOR_NAME_BYTES - 1;
  std::memcpy(failure.operator_name, name->c_str(), copied);
  failure.operator_name[copied] = '\0';
}

// A built-in operator outside the image's operator list is named too (specs/0133 BDG-2).
void CopyBuiltinOperatorName(anet_runtime::BuiltinOperator code, anet_micro_failure& failure) {
  const char* name = BuiltinOperatorName(static_cast<int32_t>(code));
  if (name == nullptr) {
    return;
  }
  const size_t length = std::strlen(name);
  const size_t copied =
      length < ANET_MICRO_OPERATOR_NAME_BYTES - 1 ? length : ANET_MICRO_OPERATOR_NAME_BYTES - 1;
  std::memcpy(failure.operator_name, name, copied);
  failure.operator_name[copied] = '\0';
}

}  // namespace

bool ModelStructureIsValid(const uint8_t* model_bytes, size_t model_size) {
  flatbuffers::Verifier verifier(model_bytes, model_size);
  if (!anet_runtime::VerifyModelBuffer(verifier)) {
    return false;
  }
  const anet_runtime::Model* model = anet_runtime::GetModel(model_bytes);
  if (model->version() != ANET_RUNTIME_SCHEMA_VERSION) {
    return false;
  }
  const auto* subgraphs = model->subgraphs();
  const auto* buffers = model->buffers();
  if (subgraphs == nullptr || subgraphs->size() == 0 || buffers == nullptr) {
    return false;
  }
  const size_t buffer_count = buffers->size();
  if (!BuffersAreValid(*model, buffer_count) || !OfflinePlansAreValid(*model)) {
    return false;
  }
  const size_t operator_code_count =
      model->operator_codes() == nullptr ? 0 : model->operator_codes()->size();
  for (const anet_runtime::SubGraph* subgraph : *subgraphs) {
    if (!SubgraphIsValid(*subgraph, *buffers, operator_code_count, subgraphs->size())) {
      return false;
    }
  }
  return SubgraphCallsAreBounded(*model);
}

bool ModelOperatorsAreAvailable(const anet_runtime::Model& model, const anet_runtime::MicroOpResolver& resolver,
                                anet_micro_failure& failure) {
  const auto* operator_codes = model.operator_codes();
  if (operator_codes == nullptr) {
    return true;
  }
  for (const anet_runtime::OperatorCode* operator_code : *operator_codes) {
    const anet_runtime::BuiltinOperator code = anet_runtime::micro::GetBuiltinCode(operator_code);
    const bool is_custom = code == anet_runtime::BuiltinOperator_CUSTOM;
    const flatbuffers::String* custom_name = operator_code->custom_code();
    const bool available = is_custom ? (custom_name != nullptr &&
                                        resolver.FindOp(custom_name->c_str()) != nullptr)
                                     : resolver.FindOp(code) != nullptr;
    if (!available) {
      failure.operator_code = static_cast<int32_t>(code);
      if (is_custom) {
        CopyOperatorName(custom_name, failure);
      } else {
        CopyBuiltinOperatorName(code, failure);
      }
      return false;
    }
  }
  return true;
}

}  // namespace anet_micro
