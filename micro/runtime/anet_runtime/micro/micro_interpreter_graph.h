#ifndef ANET_RUNTIME_MICRO_MICRO_INTERPRETER_GRAPH_H_
#define ANET_RUNTIME_MICRO_MICRO_INTERPRETER_GRAPH_H_

#include "anet_runtime/micro/micro_allocator.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_graph.h"
#include "anet_runtime/micro/micro_profiler_interface.h"
#include "anet_runtime/micro/micro_resource_variable.h"

namespace anet_runtime {
namespace micro {

// Abstracts the details of interacting with the anet_runtime::Model.
//
// Provides methods to access, initialize, prepare, invoke and free any
// subgraph in the anet_runtime::Graph.
class MicroInterpreterGraph : public MicroGraph {
 public:
  // The lifetime of the context, model, allocator and resource_variables must
  // be at least as long as that of the graph object, since the this class may
  // need to access them at any time. If resource_variables is a nullptr,
  // GetResourceVariables will return a nullptr.
  MicroInterpreterGraph(AnetRuntimeContext* context, const Model* model,
                        MicroAllocator* allocator,
                        MicroResourceVariables* resource_variables,
                        MicroProfilerInterface* profiler = nullptr);
  virtual ~MicroInterpreterGraph();

  // Sets up builtin data and calls ANET_MICRO_RUNTIMERegistration->Init for every
  // operator in every subgraph in the model.
  virtual AnetRuntimeStatus InitSubgraphs();

  // Calls ANET_MICRO_RUNTIMERegistration->Prepare for every operator in every subgraph
  // in the model.
  virtual AnetRuntimeStatus PrepareSubgraphs();

  // Calls ANET_MICRO_RUNTIMERegistration->Reset for every operator in every subgraph in
  // the model.
  virtual AnetRuntimeStatus ResetSubgraphs();

  // Calls ANET_MICRO_RUNTIMERegistration->Free for every operator in every subgraph in
  // the model.
  virtual AnetRuntimeStatus FreeSubgraphs();

  // Calls ANET_MICRO_RUNTIMERegistration->Invoke for every operator in a single subgraph
  // in the model.
  virtual AnetRuntimeStatus InvokeSubgraph(int subgraph_idx);

  // Zeros out all variable tensors in all subgraphs in the model.
  virtual AnetRuntimeStatus ResetVariableTensors();

  // Zeros out a single variable tensor in a specified subgraph in the model.
  virtual AnetRuntimeStatus ResetVariableTensor(int tensor_index,
                                           int subgraph_index = 0);

  // Number of tensor inputs to a specified subgraph in the model.
  virtual size_t NumSubgraphInputs(int subgraph_idx);

  // Get the specified input tensor of a specified subgraph in the model.
  virtual AnetRuntimeEvalTensor* GetSubgraphInput(int subgraph_idx, int input_idx);

  // Number of tensor outputs from a specified subgraph in the model.
  virtual size_t NumSubgraphOutputs(int subgraph_idx);

  // Get the specified output tensor of a specified subgraph in the model.
  virtual AnetRuntimeEvalTensor* GetSubgraphOutput(int subgraph_idx, int output_idx);

  // Number of subgraphs in the model.
  virtual int NumSubgraphs();

  // Hook to pass in subgraph allocations tracked within the interpreter,
  // allowing MicroInterpreterGraph to init / prepare / invoke subgraphs in the
  // model.
  void SetSubgraphAllocations(SubgraphAllocations* subgraph_allocations);

  // Get the current subgraph index. Within an on operator, this is guaranteed
  // to be the subgraph of that operator.
  int GetCurrentSubgraphIndex() { return current_subgraph_index_; }

  // Get the current operator index inside a subgraph.
  // The couple GetCurrentSubgraphIndex GetCurrentSubgraphIndex creates a unique
  // identifier of the operator inside the subgraph
  int GetCurrentOperatorIndex() { return current_operator_index_; }

  // Gets the list of allocations for each subgraph. This is the source of truth
  // for all per-subgraph allocation data.
  SubgraphAllocations* GetAllocations() { return subgraph_allocations_; }

  // Get the resource variables for this ANET_MICRO_RUNTIME graph.
  MicroResourceVariables* GetResourceVariables() { return resource_variables_; }

 private:
  AnetRuntimeStatus ResetTensorData(const anet_runtime::Tensor* tensor,
                               AnetRuntimeEvalTensor* eval_tensor);

  AnetRuntimeContext* context_;
  const Model* model_;
  MicroAllocator* allocator_;
  SubgraphAllocations* subgraph_allocations_ = nullptr;
  // Set once InitSubgraphs has initialised every node. Until then a refused
  // load may have left registrations and user data unwritten in the arena, so
  // FreeSubgraphs has nothing it may read.
  bool subgraphs_initialized_ = false;
  int current_subgraph_index_;
  uint32_t current_operator_index_;
  MicroResourceVariables* resource_variables_;
  MicroProfilerInterface* profiler_ = nullptr;
  const flatbuffers::Vector<flatbuffers::Offset<SubGraph>>* subgraphs_ =
      nullptr;  // Initialized as nullptr to prevent any possible issues
                // related to accessing uninitialized memory.

  ANET_RUNTIME_REMOVE_VIRTUAL_DELETE
};

}  // namespace micro

using micro::MicroInterpreterGraph;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_MICRO_INTERPRETER_GRAPH_H_
