#include "model_check.h"

#include <cstring>

#include "anet_runtime/micro/flatbuffer_utils.h"
#include "anet_runtime/micro/micro_interpreter.h"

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

bool TensorIsValid(const anet_runtime::Tensor& tensor, size_t buffer_count) {
  if (tensor.buffer() >= buffer_count || tensor.sparsity() != nullptr) {
    return false;
  }
  uint64_t element_count = 1;
  if (const auto* shape = tensor.shape()) {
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
  }
  return true;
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

bool SubgraphIsValid(const anet_runtime::SubGraph& subgraph, size_t buffer_count,
                     size_t operator_code_count, size_t subgraph_count) {
  const auto* tensors = subgraph.tensors();
  const size_t tensor_count = tensors == nullptr ? 0 : tensors->size();
  if (tensors != nullptr) {
    for (const anet_runtime::Tensor* tensor : *tensors) {
      if (!TensorIsValid(*tensor, buffer_count)) {
        return false;
      }
    }
  }
  // The interpreter reads every subgraph's input and output lists without a null check.
  if (subgraph.inputs() == nullptr || subgraph.outputs() == nullptr) {
    return false;
  }
  if (!TensorIndicesAreValid(subgraph.inputs(), tensor_count, false) ||
      !TensorIndicesAreValid(subgraph.outputs(), tensor_count, false)) {
    return false;
  }
  const auto* operators = subgraph.operators();
  if (operators == nullptr) {
    return true;
  }
  for (const anet_runtime::Operator* op : *operators) {
    if (op->opcode_index() >= operator_code_count ||
        op->large_custom_options_offset() > kLargestInBufferOffset ||
        !TensorIndicesAreValid(op->inputs(), tensor_count, true) ||
        !TensorIndicesAreValid(op->outputs(), tensor_count, false) ||
        !TensorIndicesAreValid(op->intermediates(), tensor_count, false) ||
        !SubgraphReferencesAreValid(*op, subgraph_count)) {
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
  if (!BuffersAreValid(*model, buffer_count)) {
    return false;
  }
  const size_t operator_code_count =
      model->operator_codes() == nullptr ? 0 : model->operator_codes()->size();
  for (const anet_runtime::SubGraph* subgraph : *subgraphs) {
    if (!SubgraphIsValid(*subgraph, buffer_count, operator_code_count, subgraphs->size())) {
      return false;
    }
  }
  return true;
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
      }
      return false;
    }
  }
  return true;
}

}  // namespace anet_micro
