#include "anet_runtime/micro/mock_micro_graph.h"

#include "anet_runtime/micro/test_helpers.h"

namespace anet_runtime {
namespace micro {

MockMicroGraph::MockMicroGraph(SingleArenaBufferAllocator* allocator)
    : allocator_(allocator), init_count_(0), prepare_count_(0), free_count_(0) {
  memset(invoke_counts_, 0, sizeof(invoke_counts_));
  mock_tensor_ =
      reinterpret_cast<AnetRuntimeEvalTensor*>(allocator_->AllocatePersistentBuffer(
          sizeof(AnetRuntimeEvalTensor), alignof(AnetRuntimeEvalTensor)));
  int* dims_array = reinterpret_cast<int*>(
      allocator_->AllocatePersistentBuffer(3 * sizeof(int), alignof(int)));
  float* data_array = reinterpret_cast<float*>(
      allocator_->AllocatePersistentBuffer(2 * sizeof(float), alignof(float)));
  int dims[] = {2, 1, 2};
  memcpy(dims_array, dims, 3 * sizeof(int));
  mock_tensor_->dims = testing::IntArrayFromInts(dims_array);
  mock_tensor_->data.f = data_array;
  mock_tensor_->type = kAnetRuntimeFloat32;
}

AnetRuntimeStatus MockMicroGraph::InvokeSubgraph(int subgraph_idx) {
  invoke_counts_[subgraph_idx]++;
  return kAnetRuntimeOk;
}

size_t MockMicroGraph::NumSubgraphInputs(int subgraph_idx) { return 1; }

AnetRuntimeEvalTensor* MockMicroGraph::GetSubgraphInput(int subgraph_idx,
                                                   int tensor_idx) {
  return mock_tensor_;
}

size_t MockMicroGraph::NumSubgraphOutputs(int subgraph_idx) { return 1; }

AnetRuntimeEvalTensor* MockMicroGraph::GetSubgraphOutput(int subgraph_idx,
                                                    int tensor_idx) {
  return mock_tensor_;
}

int MockMicroGraph::NumSubgraphs() { return kMaxSubgraphs; }

MicroResourceVariables* MockMicroGraph::GetResourceVariables() {
  return nullptr;
}

}  // namespace micro
}  // namespace anet_runtime
