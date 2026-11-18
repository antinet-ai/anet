#ifndef ANET_RUNTIME_MICRO_MOCK_MICRO_GRAPH_H_
#define ANET_RUNTIME_MICRO_MOCK_MICRO_GRAPH_H_

#include "anet_runtime/micro/micro_allocator.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_graph.h"

namespace anet_runtime {
namespace micro {

// MockMicroGraph stubs out all MicroGraph methods used during invoke. A count
// of the number of calls to invoke for each subgraph is maintained for
// validation of control flow operators.
class MockMicroGraph : public MicroGraph {
 public:
  explicit MockMicroGraph(SingleArenaBufferAllocator* allocator);
  AnetRuntimeStatus InvokeSubgraph(int subgraph_idx) override;
  size_t NumSubgraphInputs(int subgraph_idx) override;
  AnetRuntimeEvalTensor* GetSubgraphInput(int subgraph_idx, int tensor_idx) override;
  size_t NumSubgraphOutputs(int subgraph_idx) override;
  AnetRuntimeEvalTensor* GetSubgraphOutput(int subgraph_idx,
                                      int tensor_idx) override;
  int NumSubgraphs() override;
  MicroResourceVariables* GetResourceVariables() override;
  int get_init_count() const { return init_count_; }
  int get_prepare_count() const { return prepare_count_; }
  int get_free_count() const { return free_count_; }
  int get_invoke_count(int subgraph_idx) const {
    return invoke_counts_[subgraph_idx];
  }

 private:
  static constexpr int kMaxSubgraphs = 10;
  SingleArenaBufferAllocator* allocator_;
  AnetRuntimeEvalTensor* mock_tensor_;
  int init_count_;
  int prepare_count_;
  int free_count_;
  int invoke_counts_[kMaxSubgraphs];
  ANET_RUNTIME_REMOVE_VIRTUAL_DELETE
};

}  // namespace micro

using micro::MockMicroGraph;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_MOCK_MICRO_GRAPH_H_
