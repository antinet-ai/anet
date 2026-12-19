#ifndef ANET_RUNTIME_MICRO_TOOLS_BENCHMARKING_OP_RESOLVER_H_
#define ANET_RUNTIME_MICRO_TOOLS_BENCHMARKING_OP_RESOLVER_H_

#include <memory>

#include "anet_runtime/micro/micro_mutable_op_resolver.h"
#include "anet_runtime/micro/micro_op_resolver.h"

namespace anet_runtime {
namespace micro {

using AnetMicroRuntimeOpResolver = MicroMutableOpResolver<118>;

inline AnetRuntimeStatus CreateOpResolver(AnetMicroRuntimeOpResolver& op_resolver) {
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddAbs());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddAdd());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddAddN());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddArgMax());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddArgMin());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddAssignVariable());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddAveragePool2D());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddBasicClassifier());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddBatchMatMul());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddBatchToSpaceNd());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddBroadcastArgs());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddBroadcastTo());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddCallOnce());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddCast());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddCeil());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddCircularBuffer());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddConcatenation());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddConv2D());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddCos());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddCumSum());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddDecode());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddDelay());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddDepthToSpace());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddDepthwiseConv2D());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddDequantize());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddDetectionPostprocess());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddDiv());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddDynamicUpdateSlice());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddElu());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddEmbeddingLookup());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddEnergy());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddEqual());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddEthosU());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddExp());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddExpandDims());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddFftAutoScale());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddFill());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddFilterBank());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddFilterBankLog());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddFilterBankSpectralSubtraction());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddFilterBankSquareRoot());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddFloor());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddFloorDiv());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddFloorMod());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddFramer());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddFullyConnected());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddGather());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddGatherNd());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddGreater());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddGreaterEqual());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddHardSwish());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddIf());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddIrfft());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddL2Normalization());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddL2Pool2D());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddLeakyRelu());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddLess());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddLessEqual());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddLog());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddLogSoftmax());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddLogicalAnd());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddLogicalNot());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddLogicalOr());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddLogistic());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddMaxPool2D());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddMaximum());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddMean());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddMinimum());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddMirrorPad());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddMul());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddNeg());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddNotEqual());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddOverlapAdd());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddPCAN());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddPack());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddPad());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddPadV2());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddPrelu());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddQuantize());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddReadVariable());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddReduceAll());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddReduceMax());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddReduceMin());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddRelu());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddRelu6());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddReshape());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddResizeBilinear());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddResizeNearestNeighbor());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddReverseV2());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddRfft());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddRound());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddRsqrt());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddSelectV2());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddShape());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddSin());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddSlice());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddSoftmax());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddSpaceToBatchNd());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddSpaceToDepth());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddSplit());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddSplitV());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddSqrt());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddSquare());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddSquaredDifference());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddSqueeze());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddStacker());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddStridedSlice());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddSub());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddSum());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddSvdf());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddTanh());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddTranspose());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddTransposeConv());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddUnidirectionalSequenceLSTM());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddUnpack());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddVarHandle());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddWhile());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddWindow());
  ANET_RUNTIME_ENSURE_STATUS(op_resolver.AddZerosLike());

  return kAnetRuntimeOk;
}

}  // namespace micro

using micro::CreateOpResolver;
using micro::AnetMicroRuntimeOpResolver;

}  // namespace anet_runtime
#endif  // ANET_RUNTIME_MICRO_TOOLS_BENCHMARKING_OP_RESOLVER_H_
