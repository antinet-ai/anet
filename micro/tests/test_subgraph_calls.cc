// Models whose subgraphs call each other through IF, WHILE and CALL_ONCE (specs/0076, FUP-7 to
// FUP-9 and FUP-14). The models are built at run time into a fixed buffer, so these tests run on
// the device as well, where the heap is forbidden.
#include <cstring>

#include "check.h"
#include "fixtures.h"
#include "anet_runtime/micro/schema/schema_generated.h"
#include "subgraph_calls.h"
#include "test_list.h"

#if defined(ANET_MICRO_DEVICE)
// The stack's ends from the device's linker script. Declared at file scope: GCC 15 gives a
// C-linkage declaration inside an unnamed namespace that namespace's name, so the linker would
// look for a symbol the script does not define.
extern "C" uint32_t __stack_limit;
extern "C" uint32_t __stack_top;
#endif

namespace anet_micro_test {
namespace {

enum class CallKind { kCallOnce, kIf, kWhile };

struct Call {
  CallKind kind;
  int32_t first;
  int32_t second;
};

constexpr size_t kLargestCallsPerSubgraph = 2;

// The largest test model needs 13,504 bytes of builder memory and 3,776 bytes of file, measured
// on the host on 2026-12-03; a small board keeps less margin (specs/0132, F4-4).
#if defined(ANET_MICRO_TEST_SMALL_RAM)
constexpr size_t kBuilderBytes = 16 * 1024;
constexpr size_t kBuiltModelBytes = 6 * 1024;
#else
constexpr size_t kBuilderBytes = 48 * 1024;
constexpr size_t kBuiltModelBytes = 16 * 1024;
#endif

struct SubgraphCalls {
  size_t call_count;
  Call calls[kLargestCallsPerSubgraph];
};

// A flatbuffer allocator over a fixed buffer. Running out means the buffer below is too small
// for a model a test builds, which is a bug in the test, so it stops the run.
class FixedBufferAllocator : public flatbuffers::Allocator {
 public:
  uint8_t* allocate(size_t size) override {
    const size_t aligned_used = (used_ + 15) & ~static_cast<size_t>(15);
    if (size > sizeof(memory_) - aligned_used) {
      __builtin_trap();
    }
    used_ = aligned_used + size;
    return memory_ + aligned_used;
  }
  void deallocate(uint8_t*, size_t) override {}
  void Reset() { used_ = 0; }

 private:
  alignas(16) uint8_t memory_[kBuilderBytes];
  size_t used_ = 0;
};

FixedBufferAllocator builder_memory;
alignas(16) uint8_t built_model[kBuiltModelBytes];

flatbuffers::Offset<anet_runtime::Operator> CreateCallOperator(
    flatbuffers::FlatBufferBuilder& builder, const Call& call, uint32_t opcode_index,
    flatbuffers::Offset<flatbuffers::Vector<int32_t>> no_tensors) {
  switch (call.kind) {
    case CallKind::kIf:
      return anet_runtime::CreateOperator(
          builder, opcode_index, no_tensors, no_tensors, anet_runtime::BuiltinOptions_IfOptions,
          anet_runtime::CreateIfOptions(builder, call.first, call.second).Union());
    case CallKind::kWhile:
      return anet_runtime::CreateOperator(
          builder, opcode_index, no_tensors, no_tensors, anet_runtime::BuiltinOptions_WhileOptions,
          anet_runtime::CreateWhileOptions(builder, call.first, call.second).Union());
    case CallKind::kCallOnce:
      break;
  }
  return anet_runtime::CreateOperator(
      builder, opcode_index, no_tensors, no_tensors, anet_runtime::BuiltinOptions_CallOnceOptions,
      anet_runtime::CreateCallOnceOptions(builder, call.first).Union());
}

uint32_t OpcodeIndexOf(CallKind kind) {
  switch (kind) {
    case CallKind::kCallOnce:
      return 0;
    case CallKind::kIf:
      return 1;
    case CallKind::kWhile:
      return 2;
  }
  return 0;
}

// Builds a model with one subgraph per entry of `subgraphs`; subgraph 0 is the main one. Every
// subgraph has no tensors, so only CALL_ONCE chains can run; IF and WHILE are there for the load
// check, which refuses before any kernel prepares.
size_t BuildCallModel(const SubgraphCalls* subgraphs, size_t subgraph_count) {
  builder_memory.Reset();
  flatbuffers::FlatBufferBuilder builder(1024, &builder_memory);
  const auto no_tensors = builder.CreateVector(static_cast<const int32_t*>(nullptr), 0);
  const auto no_tensor_tables = builder.CreateVector(
      static_cast<const flatbuffers::Offset<anet_runtime::Tensor>*>(nullptr), 0);

  flatbuffers::Offset<anet_runtime::SubGraph> subgraph_offsets[anet_micro::kLargestSubgraphCount + 1];
  for (size_t index = 0; index < subgraph_count; ++index) {
    flatbuffers::Offset<anet_runtime::Operator> operators[kLargestCallsPerSubgraph];
    for (size_t call = 0; call < subgraphs[index].call_count; ++call) {
      const Call& described = subgraphs[index].calls[call];
      operators[call] =
          CreateCallOperator(builder, described, OpcodeIndexOf(described.kind), no_tensors);
    }
    subgraph_offsets[index] = anet_runtime::CreateSubGraph(
        builder, no_tensor_tables, no_tensors, no_tensors,
        builder.CreateVector(operators, subgraphs[index].call_count));
  }

  const flatbuffers::Offset<anet_runtime::OperatorCode> operator_codes[] = {
      anet_runtime::CreateOperatorCode(
          builder,
          static_cast<int8_t>(anet_runtime::BuiltinOperator_PLACEHOLDER_FOR_GREATER_OP_CODES), 0,
          1, anet_runtime::BuiltinOperator_CALL_ONCE),
      anet_runtime::CreateOperatorCode(builder, static_cast<int8_t>(anet_runtime::BuiltinOperator_IF),
                                       0, 1, anet_runtime::BuiltinOperator_IF),
      anet_runtime::CreateOperatorCode(builder,
                                       static_cast<int8_t>(anet_runtime::BuiltinOperator_WHILE), 0, 1,
                                       anet_runtime::BuiltinOperator_WHILE)};
  const flatbuffers::Offset<anet_runtime::Buffer> buffers[] = {anet_runtime::CreateBuffer(builder)};
  const auto model = anet_runtime::CreateModel(
      builder, 3, builder.CreateVector(operator_codes, 3),
      builder.CreateVector(subgraph_offsets, subgraph_count), builder.CreateString("test"),
      builder.CreateVector(buffers, 1));
  anet_runtime::FinishModelBuffer(builder, model);
  if (builder.GetSize() > sizeof(built_model)) {
    return 0;
  }
  std::memcpy(built_model, builder.GetBufferPointer(), builder.GetSize());
  return builder.GetSize();
}

SubgraphCalls call_chain[anet_micro::kLargestSubgraphCount + 1];

// Subgraph i calls subgraph i + 1 through CALL_ONCE, `depth` calls in all.
size_t BuildCallChain(size_t depth) {
  for (size_t index = 0; index <= depth; ++index) {
    call_chain[index] = {};
    if (index < depth) {
      call_chain[index].call_count = 1;
      call_chain[index].calls[0] = {CallKind::kCallOnce, static_cast<int32_t>(index + 1), 0};
    }
  }
  return BuildCallModel(call_chain, depth + 1);
}

anet_micro_status LoadBuilt(size_t size) {
  anet_micro_model* model = nullptr;
  const anet_micro_status loaded = LoadModel(built_model, size, &model, nullptr);
  if (loaded == ANET_MICRO_OK && anet_micro_unload(model) != ANET_MICRO_OK) {
    return ANET_MICRO_ERROR_ARGUMENT;
  }
  return loaded;
}

#if defined(ANET_MICRO_DEVICE)
constexpr uint32_t kStackPaint = 0x5AC3C35Au;

// Fills the unused stack below the current frame with a pattern, so the deepest point a run
// reaches can be read afterwards.
__attribute__((noinline)) void PaintUnusedStack() {
  uint32_t* current = reinterpret_cast<uint32_t*>(__builtin_frame_address(0));
  for (uint32_t* word = &__stack_limit; word < current - 64; ++word) {
    *word = kStackPaint;
  }
}

size_t StackHighWaterBytes() {
  const uint32_t* word = &__stack_limit;
  while (word < &__stack_top && *word == kStackPaint) {
    ++word;
  }
  return static_cast<size_t>(reinterpret_cast<const uint8_t*>(&__stack_top) -
                             reinterpret_cast<const uint8_t*>(word));
}
#endif

}  // namespace

void SubgraphCallCyclesAreRefused() {
  const SubgraphCalls calls_itself[] = {{1, {{CallKind::kCallOnce, 0, 0}}}};
  ANET_CHECK(LoadBuilt(BuildCallModel(calls_itself, 1)) == ANET_MICRO_ERROR_MODEL_INVALID);

  const SubgraphCalls call_each_other[] = {{1, {{CallKind::kCallOnce, 1, 0}}},
                                           {1, {{CallKind::kCallOnce, 2, 0}}},
                                           {1, {{CallKind::kCallOnce, 1, 0}}}};
  ANET_CHECK(LoadBuilt(BuildCallModel(call_each_other, 3)) == ANET_MICRO_ERROR_MODEL_INVALID);

  const SubgraphCalls loop_body_calls_main[] = {{1, {{CallKind::kWhile, 1, 2}}},
                                                {0, {}},
                                                {1, {{CallKind::kCallOnce, 0, 0}}}};
  ANET_CHECK(LoadBuilt(BuildCallModel(loop_body_calls_main, 3)) ==
             ANET_MICRO_ERROR_MODEL_INVALID);

  const SubgraphCalls cycle_main_never_reaches[] = {{0, {}},
                                                    {1, {{CallKind::kCallOnce, 2, 0}}},
                                                    {1, {{CallKind::kIf, 1, 1}}}};
  ANET_CHECK(LoadBuilt(BuildCallModel(cycle_main_never_reaches, 3)) ==
             ANET_MICRO_ERROR_MODEL_INVALID);

  // The same shapes without the call that closes each cycle pass the call check.
  const SubgraphCalls shared_callee[] = {{2, {{CallKind::kCallOnce, 1, 0}, {CallKind::kCallOnce, 2, 0}}},
                                         {1, {{CallKind::kCallOnce, 2, 0}}},
                                         {0, {}}};
  ANET_CHECK(LoadBuilt(BuildCallModel(shared_callee, 3)) == ANET_MICRO_OK);
}

void SubgraphCallsDeeperThanTheLimitAreRefused() {
  ANET_CHECK(LoadBuilt(BuildCallChain(anet_micro::kLargestSubgraphCallDepth + 1)) ==
             ANET_MICRO_ERROR_MODEL_INVALID);

  // A chain reached through a subgraph that was already checked from another caller.
  const size_t depth = anet_micro::kLargestSubgraphCallDepth;
  BuildCallChain(depth);
  call_chain[depth + 1] = {1, {{CallKind::kCallOnce, 1, 0}}};
  call_chain[0] = {2, {{CallKind::kCallOnce, 1, 0}, {CallKind::kCallOnce, static_cast<int32_t>(depth + 1), 0}}};
  ANET_CHECK(LoadBuilt(BuildCallModel(call_chain, depth + 2)) == ANET_MICRO_ERROR_MODEL_INVALID);
}

void TooManySubgraphsAreRefused() {
  for (size_t index = 0; index <= anet_micro::kLargestSubgraphCount; ++index) {
    call_chain[index] = {};
  }
  ANET_CHECK(LoadBuilt(BuildCallModel(call_chain, anet_micro::kLargestSubgraphCount + 1)) ==
             ANET_MICRO_ERROR_MODEL_INVALID);
  ANET_CHECK(LoadBuilt(BuildCallModel(call_chain, anet_micro::kLargestSubgraphCount)) ==
             ANET_MICRO_OK);
}

void SubgraphCallsAtTheLimitLoadAndRun() {
  const size_t size = BuildCallChain(anet_micro::kLargestSubgraphCallDepth);
  ANET_CHECK(size > 0);
#if defined(ANET_MICRO_DEVICE)
  PaintUnusedStack();
#endif
  anet_micro_model* model = nullptr;
  ANET_CHECK(LoadModel(built_model, size, &model, nullptr) == ANET_MICRO_OK);
  anet_micro_digest digest;
  ANET_CHECK(anet_micro_invoke(model, &digest) == ANET_MICRO_OK);
  ANET_CHECK(anet_micro_unload(model) == ANET_MICRO_OK);
#if defined(ANET_MICRO_DEVICE)
  Print("    stack high-water mark: %u bytes of %u\n",
        static_cast<unsigned>(StackHighWaterBytes()),
        static_cast<unsigned>(reinterpret_cast<uintptr_t>(&__stack_top) -
                              reinterpret_cast<uintptr_t>(&__stack_limit)));
#endif
}

}  // namespace anet_micro_test
