#ifndef ANET_RUNTIME_MICRO_MICRO_GRAPH_H_
#define ANET_RUNTIME_MICRO_MICRO_GRAPH_H_

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {

class MicroResourceVariables;

// Abstracts the details of interacting with the graph from the kernels
//
// Provides methods to invoke any subgraph in the anet_runtime::Graph.
class MicroGraph {
 public:
  virtual ~MicroGraph() = default;

  // Calls ANET_MICRO_RUNTIMERegistration->Invoke for every operator in a single subgraph
  // in the model.
  virtual AnetRuntimeStatus InvokeSubgraph(int subgraph_idx) = 0;

  // Number of tensor inputs to a specified subgraph in the model.
  virtual size_t NumSubgraphInputs(int subgraph_idx) = 0;

  // Get the specified input tensor of a specified subgraph in the model.
  virtual AnetRuntimeEvalTensor* GetSubgraphInput(int subgraph_idx,
                                             int input_idx) = 0;

  // Number of tensor outputs from a specified subgraph in the model.
  virtual size_t NumSubgraphOutputs(int subgraph_idx) = 0;

  // Get the specified output tensor of a specified subgraph in the model.
  virtual AnetRuntimeEvalTensor* GetSubgraphOutput(int subgraph_idx,
                                              int output_idx) = 0;

  // Number of subgraphs in the model.
  virtual int NumSubgraphs() = 0;

  // Get the resource variables for this ANET_MICRO_RUNTIME graph.
  virtual MicroResourceVariables* GetResourceVariables() = 0;

 private:
  ANET_RUNTIME_REMOVE_VIRTUAL_DELETE
};

}  // namespace micro

using micro::MicroGraph;
using micro::MicroResourceVariables;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_MICRO_GRAPH_H_
