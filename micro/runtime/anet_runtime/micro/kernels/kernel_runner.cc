#include "anet_runtime/micro/kernels/kernel_runner.h"

#include "anet_runtime/micro/arena_allocator/single_arena_buffer_allocator.h"
#include "anet_runtime/micro/micro_arena_constants.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {

// TODO(b/161841696): Consider moving away from global arena buffers:
uint8_t KernelRunner::kKernelRunnerBuffer_[];

KernelRunner::KernelRunner(const ANET_MICRO_RUNTIMERegistration& registration,
                           AnetRuntimeTensor* tensors, int tensors_size,
                           AnetRuntimeIntArray* inputs, AnetRuntimeIntArray* outputs,
                           const void* builtin_data,
                           AnetRuntimeIntArray* intermediates
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
                           ,
                           const CompressedTensorList* compressed_tensors
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
                           )
    : registration_(registration),
      allocator_(SingleArenaBufferAllocator::Create(kKernelRunnerBuffer_,
                                                    kKernelRunnerBufferSize_)),
      mock_micro_graph_(allocator_),
      fake_micro_context_(tensors, allocator_, &mock_micro_graph_
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
                          ,
                          compressed_tensors
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
      ) {
  // Prepare AnetRuntimeContext:
  fake_micro_context_.InitAnetRuntimeContext(&context_);

  // Prepare AnetRuntimeNode:
  node_.inputs = inputs;
  node_.outputs = outputs;
  node_.builtin_data = const_cast<void*>(builtin_data);
  node_.intermediates = intermediates;
}

bool KernelRunner::ValidateTempBufferDeallocated() {
  return fake_micro_context_.IsAllTempAnetRuntimeTensorDeallocated();
}

AnetRuntimeStatus KernelRunner::InitAndPrepare(const char* init_data,
                                          size_t length) {
  if (registration_.init) {
    node_.user_data = registration_.init(&context_, init_data, length);
  }

  ANET_RUNTIME_ENSURE(&context_, ValidateTempBufferDeallocated());

  if (registration_.prepare) {
    ANET_RUNTIME_ENSURE_STATUS(registration_.prepare(&context_, &node_));
  }

  ANET_RUNTIME_ENSURE(&context_, ValidateTempBufferDeallocated());

  return kAnetRuntimeOk;
}

AnetRuntimeStatus KernelRunner::Invoke() {
  if (registration_.invoke == nullptr) {
    MicroPrintf("ANET_MICRO_RUNTIMERegistration missing invoke function pointer!");
    return kAnetRuntimeError;
  }

  ANET_RUNTIME_ENSURE_STATUS(registration_.invoke(&context_, &node_));

  ANET_RUNTIME_ENSURE(&context_, ValidateTempBufferDeallocated());

  return kAnetRuntimeOk;
}

AnetRuntimeStatus KernelRunner::Reset() {
  if (registration_.reset == nullptr) {
    MicroPrintf("ANET_MICRO_RUNTIMERegistration missing reset function pointer!");
    return kAnetRuntimeError;
  }

  registration_.reset(&context_, node_.user_data);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus KernelRunner::Free() {
  if (registration_.free == nullptr) {
    MicroPrintf("ANET_MICRO_RUNTIMERegistration missing free function pointer!");
    return kAnetRuntimeError;
  }

  registration_.free(&context_, node_.user_data);
  return kAnetRuntimeOk;
}
}  // namespace micro
}  // namespace anet_runtime
