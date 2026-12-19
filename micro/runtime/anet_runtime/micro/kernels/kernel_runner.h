#ifndef ANET_RUNTIME_MICRO_KERNELS_KERNEL_RUNNER_H_
#define ANET_RUNTIME_MICRO_KERNELS_KERNEL_RUNNER_H_

#include "anet_runtime/micro/arena_allocator/single_arena_buffer_allocator.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/fake_micro_context.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/mock_micro_graph.h"

namespace anet_runtime {
namespace micro {

// Helper class to perform a simulated kernel (i.e. ANET_MICRO_RUNTIMERegistration)
// lifecycle (init, prepare, invoke). All internal allocations are handled by
// this class. Simply pass in the registration, list of required tensors, inputs
// array, outputs array, and any pre-builtin data. Calling Invoke() will
// automatically walk the kernel and outputs will be ready on the AnetRuntimeTensor
// output provided during construction.
class KernelRunner {
 public:
  KernelRunner(const ANET_MICRO_RUNTIMERegistration& registration, AnetRuntimeTensor* tensors,
               int tensors_size, AnetRuntimeIntArray* inputs,
               AnetRuntimeIntArray* outputs, const void* builtin_data,
               AnetRuntimeIntArray* intermediates = nullptr
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
               ,
               const CompressedTensorList* compressed_tensors = nullptr
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
  );

  // Calls init and prepare on the kernel (i.e. ANET_MICRO_RUNTIMERegistration) struct.
  // Any exceptions will be DebugLog'd and returned as a status code.
  AnetRuntimeStatus InitAndPrepare(const char* init_data = nullptr,
                              size_t length = 0);

  // Calls invoke on a given ANET_MICRO_RUNTIMERegistration pointer. After successful
  // invoke, results will be available in the output tensor as passed into the
  // constructor of this class.
  AnetRuntimeStatus Invoke();

  // Calls Free on a given ANET_MICRO_RUNTIMERegistration pointer(if it's implemented).
  // After successful Free, kAnetRuntimeOk status will be returned. If Free is not
  // implemented for a given kernel kAnetRuntimeError will be returned.
  AnetRuntimeStatus Free();

  // Calls Reset on a given ANET_MICRO_RUNTIMERegistration pointer(if it's implemented).
  // After successful Reset, kAnetRuntimeOk status will be returned. If Free is not
  // implemented for a given kernel kAnetRuntimeError will be returned.
  AnetRuntimeStatus Reset();

  // Returns a pointer to the internal MockMicroGraph which KernelRunner uses
  // to stub out MicroGraph methods and track invocations on each subgraph.
  MockMicroGraph* GetMockGraph() { return &mock_micro_graph_; }

  // Returns a pointer to the internal FakeMicroContext.
  FakeMicroContext* GetFakeMicroContext() { return &fake_micro_context_; }

  // Returns true if all temp buffer in tests are deallocated.
  // TODO(b/209453859): move this function to private after deallocation checks
  // are enabled for all kernel tests.
  bool ValidateTempBufferDeallocated();

 private:
  static constexpr int kKernelRunnerBufferSize_ = 10000;
  static uint8_t kKernelRunnerBuffer_[kKernelRunnerBufferSize_];

  AnetRuntimeContext context_ = {};
  AnetRuntimeNode node_ = {};
  const ANET_MICRO_RUNTIMERegistration registration_;

  SingleArenaBufferAllocator* allocator_;
  MockMicroGraph mock_micro_graph_;
  FakeMicroContext fake_micro_context_;
};

}  // namespace micro

using micro::KernelRunner;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_KERNEL_RUNNER_H_
