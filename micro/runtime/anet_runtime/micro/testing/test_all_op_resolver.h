#ifndef ANET_RUNTIME_MICRO_TESTING_TEST_ALL_OP_RESOLVER_H_
#define ANET_RUNTIME_MICRO_TESTING_TEST_ALL_OP_RESOLVER_H_

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_mutable_op_resolver.h"

namespace anet_runtime {

// Number of all built-in operators currently supported by ANET_MICRO_RUNTIME.
constexpr unsigned int kBuiltinOpsCount = 104;

// Populates all built-in operators into any MicroMutableOpResolver.
template <unsigned int tOpCount>
AnetRuntimeStatus RegisterBuiltinOps(MicroMutableOpResolver<tOpCount>& resolver) {
  static_assert(tOpCount >= kBuiltinOpsCount,
                "Op resolver capacity too small for all built-in ops");
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddAbs());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddAdd());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddAddN());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddArgMax());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddArgMin());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddAssignVariable());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddAveragePool2D());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddBatchMatMul());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddBatchToSpaceNd());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddBroadcastArgs());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddBroadcastTo());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddCallOnce());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddCast());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddCeil());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddCircularBuffer());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddConcatenation());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddConv2D());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddCos());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddCumSum());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddDecode());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddDepthToSpace());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddDepthwiseConv2D());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddDequantize());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddDetectionPostprocess());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddDiv());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddDynamicUpdateSlice());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddElu());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddEmbeddingLookup());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddEqual());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddEthosU());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddExp());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddExpandDims());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddFill());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddFloor());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddFloorDiv());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddFloorMod());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddFullyConnected());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddGather());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddGatherNd());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddGreater());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddGreaterEqual());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddHardSwish());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddIf());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddL2Normalization());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddL2Pool2D());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddLeakyRelu());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddLess());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddLessEqual());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddLog());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddLogSoftmax());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddLogicalAnd());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddLogicalNot());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddLogicalOr());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddLogistic());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddMaxPool2D());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddMaximum());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddMean());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddMinimum());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddMirrorPad());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddMul());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddNeg());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddNotEqual());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddPack());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddPad());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddPadV2());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddPrelu());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddQuantize());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddReadVariable());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddReduceAll());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddReduceMax());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddReduceMin());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddRelu());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddRelu6());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddReshape());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddResizeBilinear());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddResizeNearestNeighbor());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddReverseV2());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddRound());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddRsqrt());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddSelectV2());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddShape());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddSin());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddSlice());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddSoftmax());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddSpaceToBatchNd());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddSpaceToDepth());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddSplit());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddSplitV());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddSqrt());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddSquare());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddSquaredDifference());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddSqueeze());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddStridedSlice());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddSub());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddSum());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddSvdf());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddTanh());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddTranspose());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddTransposeConv());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddUnidirectionalSequenceLSTM());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddUnpack());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddVarHandle());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddWhile());
  ANET_RUNTIME_ENSURE_STATUS(resolver.AddZerosLike());
  return kAnetRuntimeOk;
}

// WARNING: TestAllOpResolver is intended EXCLUSIVELY for unit tests, model
// evaluation, benchmarks, and development tooling.
//
// Do NOT use this class in production microcontroller firmware!
//
// Instantiating TestAllOpResolver statically links every single built-in
// operator kernel into the binary, resulting in massive Flash/ROM and RAM
// code bloat that will exceed microcontroller storage limits.
//
// For production deployments, use MicroMutableOpResolver with only the specific
// operators your model requires:
//   anet_runtime::MicroMutableOpResolver<3> resolver;
//   resolver.AddConv2D();
//   resolver.AddRelu();
//   resolver.AddFullyConnected();
//
// Usage for testing:
//   // Built-in ops only:
//   anet_runtime::TestAllOpResolver<> resolver;
//
//   // Built-in ops + 15 custom op slots:
//   anet_runtime::TestAllOpResolver<15> resolver;
//   resolver.AddCustom("MyCustomOp", Register_MY_CUSTOM_OP());
template <unsigned int tExtraOpCount = 0>
class TestAllOpResolver
    : public MicroMutableOpResolver<kBuiltinOpsCount + tExtraOpCount> {
 public:
  TestAllOpResolver() { RegisterBuiltinOps(*this); }

 private:
  ANET_RUNTIME_REMOVE_VIRTUAL_DELETE
};

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_TESTING_TEST_ALL_OP_RESOLVER_H_
