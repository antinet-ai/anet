#ifndef ANET_RUNTIME_MICRO_FLATBUFFER_CONVERSIONS_H_
#define ANET_RUNTIME_MICRO_FLATBUFFER_CONVERSIONS_H_

// Synced with Antinet runtime:
// removed-link
//
// Keep all upstream `Parse*` declarations (even if unused in ANET_MICRO_RUNTIME) for future
// usage, while adapting freely as needed for ANET_MICRO_RUNTIME.
// - Omit `ErrorReporter*` parameters and `ANET_RUNTIME_EXPORT` macros.
// - Add `using micro::Parse*;` aliases at the bottom for any new functions.

// These functions transform codes and data structures that are defined in the
// flatbuffer serialization format into in-memory values that are used by the
// runtime API and interpreter.

#include <cstddef>
#include <new>
#include <type_traits>

#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/schema/schema_generated.h"  // IWYU pragma: export

namespace anet_runtime {
namespace micro {

// Interface class for builtin data allocations.
class BuiltinDataAllocator {
 public:
  virtual void* Allocate(size_t size, size_t alignment_hint) = 0;
  virtual void Deallocate(void* data) = 0;

  // Allocate a structure, but make sure it is a POD structure that doesn't
  // require constructors to run. The reason we do this, is that Interpreter's C
  // extension part will take ownership so destructors will not be run during
  // deallocation.
  template <typename T>
  T* AllocatePOD() {
    static_assert(std::is_trivially_destructible<T>::value,
                  "Builtin data structure must be POD.");
    void* allocated_memory = this->Allocate(sizeof(T), alignof(T));
    if (allocated_memory == nullptr) {
      return nullptr;
    }
    return new (allocated_memory) T();
  }

  virtual ~BuiltinDataAllocator() {}
};

using AnetRuntimeBridgeBuiltinDataAllocator = BuiltinDataAllocator;

using AnetRuntimeBridgeBuiltinParseFunction = AnetRuntimeStatus (*)(
    const Operator* op, BuiltinDataAllocator* allocator, void** builtin_data);

// Converts the tensor data type used in the flat buffer to the representation
// used by the runtime.
AnetRuntimeStatus ConvertTensorType(TensorType tensor_type, AnetRuntimeType* type);

// CallBuiltinParseFunction is a wrapper function to wrap the parser function
// calls to Call parser(op, allocator, builtin_data)
AnetRuntimeStatus CallBuiltinParseFunction(AnetRuntimeBridgeBuiltinParseFunction parser,
                                      const Operator* op,
                                      BuiltinDataAllocator* allocator,
                                      void** builtin_data);

AnetRuntimeStatus ParseAbs(const Operator* op, BuiltinDataAllocator* allocator,
                      void** builtin_data);

AnetRuntimeStatus ParseAdd(const Operator* op, BuiltinDataAllocator* allocator,
                      void** builtin_data);

AnetRuntimeStatus ParseAddN(const Operator* op, BuiltinDataAllocator* allocator,
                       void** builtin_data);

AnetRuntimeStatus ParseArgMax(const Operator* op, BuiltinDataAllocator* allocator,
                         void** builtin_data);

AnetRuntimeStatus ParseArgMin(const Operator* op, BuiltinDataAllocator* allocator,
                         void** builtin_data);

AnetRuntimeStatus ParseAssignVariable(const Operator* op,
                                 BuiltinDataAllocator* allocator,
                                 void** builtin_data);

AnetRuntimeStatus ParseBatchMatMul(const Operator* op,
                              BuiltinDataAllocator* allocator,
                              void** builtin_data);

AnetRuntimeStatus ParseBatchToSpaceNd(const Operator* op,
                                 BuiltinDataAllocator* allocator,
                                 void** builtin_data);

AnetRuntimeStatus ParseBroadcastArgs(const Operator* op,
                                BuiltinDataAllocator* allocator,
                                void** builtin_data);

AnetRuntimeStatus ParseBroadcastTo(const Operator* op,
                              BuiltinDataAllocator* allocator,
                              void** builtin_data);

AnetRuntimeStatus ParseCallOnce(const Operator* op, BuiltinDataAllocator* allocator,
                           void** builtin_data);

AnetRuntimeStatus ParseCeil(const Operator* op, BuiltinDataAllocator* allocator,
                       void** builtin_data);

AnetRuntimeStatus ParseCast(const Operator* op, BuiltinDataAllocator* allocator,
                       void** builtin_data);

AnetRuntimeStatus ParseConcatenation(const Operator* op,
                                BuiltinDataAllocator* allocator,
                                void** builtin_data);

AnetRuntimeStatus ParseConv2D(const Operator* op, BuiltinDataAllocator* allocator,
                         void** builtin_data);

AnetRuntimeStatus ParseCos(const Operator* op, BuiltinDataAllocator* allocator,
                      void** builtin_data);

AnetRuntimeStatus ParseCumsum(const Operator* op, BuiltinDataAllocator* allocator,
                         void** builtin_data);

AnetRuntimeStatus ParseDepthToSpace(const Operator* op,
                               BuiltinDataAllocator* allocator,
                               void** builtin_data);

AnetRuntimeStatus ParseDepthwiseConv2D(const Operator* op,
                                  BuiltinDataAllocator* allocator,
                                  void** builtin_data);

AnetRuntimeStatus ParseDequantize(const Operator* op,
                             BuiltinDataAllocator* allocator,
                             void** builtin_data);

AnetRuntimeStatus ParseDiv(const Operator* op, BuiltinDataAllocator* allocator,
                      void** builtin_data);

AnetRuntimeStatus ParseDynamicUpdateSlice(const Operator* op,
                                     BuiltinDataAllocator* allocator,
                                     void** builtin_data);

AnetRuntimeStatus ParseElu(const Operator* op, BuiltinDataAllocator* allocator,
                      void** builtin_data);

AnetRuntimeStatus ParseEmbeddingLookup(const Operator* op,
                                  BuiltinDataAllocator* allocator,
                                  void** builtin_data);

AnetRuntimeStatus ParseEqual(const Operator* op, BuiltinDataAllocator* allocator,
                        void** builtin_data);

AnetRuntimeStatus ParseExp(const Operator* op, BuiltinDataAllocator* allocator,
                      void** builtin_data);

AnetRuntimeStatus ParseExpandDims(const Operator* op,
                             BuiltinDataAllocator* allocator,
                             void** builtin_data);

AnetRuntimeStatus ParseFill(const Operator* op, BuiltinDataAllocator* allocator,
                       void** builtin_data);

AnetRuntimeStatus ParseFloor(const Operator* op, BuiltinDataAllocator* allocator,
                        void** builtin_data);

AnetRuntimeStatus ParseFloorDiv(const Operator* op, BuiltinDataAllocator* allocator,
                           void** builtin_data);

AnetRuntimeStatus ParseFloorMod(const Operator* op, BuiltinDataAllocator* allocator,
                           void** builtin_data);

AnetRuntimeStatus ParseFullyConnected(const Operator* op,
                                 BuiltinDataAllocator* allocator,
                                 void** builtin_data);

AnetRuntimeStatus ParseGather(const Operator* op, BuiltinDataAllocator* allocator,
                         void** builtin_data);

AnetRuntimeStatus ParseGatherNd(const Operator* op, BuiltinDataAllocator* allocator,
                           void** builtin_data);

AnetRuntimeStatus ParseGreater(const Operator* op, BuiltinDataAllocator* allocator,
                          void** builtin_data);

AnetRuntimeStatus ParseGreaterEqual(const Operator* op,
                               BuiltinDataAllocator* allocator,
                               void** builtin_data);

AnetRuntimeStatus ParseHardSwish(const Operator* op, BuiltinDataAllocator* allocator,
                            void** builtin_data);

AnetRuntimeStatus ParseIf(const Operator* op, BuiltinDataAllocator* allocator,
                     void** builtin_data);

AnetRuntimeStatus ParseL2Normalization(const Operator* op,
                                  BuiltinDataAllocator* allocator,
                                  void** builtin_data);

AnetRuntimeStatus ParseLeakyRelu(const Operator* op, BuiltinDataAllocator* allocator,
                            void** builtin_data);

AnetRuntimeStatus ParseLess(const Operator* op, BuiltinDataAllocator* allocator,
                       void** builtin_data);

AnetRuntimeStatus ParseLessEqual(const Operator* op, BuiltinDataAllocator* allocator,
                            void** builtin_data);

AnetRuntimeStatus ParseLog(const Operator* op, BuiltinDataAllocator* allocator,
                      void** builtin_data);

AnetRuntimeStatus ParseLogicalAnd(const Operator* op,
                             BuiltinDataAllocator* allocator,
                             void** builtin_data);

AnetRuntimeStatus ParseLogicalNot(const Operator* op,
                             BuiltinDataAllocator* allocator,
                             void** builtin_data);

AnetRuntimeStatus ParseLogicalOr(const Operator* op, BuiltinDataAllocator* allocator,
                            void** builtin_data);

AnetRuntimeStatus ParseLogistic(const Operator* op, BuiltinDataAllocator* allocator,
                           void** builtin_data);

AnetRuntimeStatus ParseLogSoftmax(const Operator* op,
                             BuiltinDataAllocator* allocator,
                             void** builtin_data);

AnetRuntimeStatus ParseLSTM(const Operator* op, BuiltinDataAllocator* allocator,
                       void** builtin_data);

AnetRuntimeStatus ParseMaximum(const Operator* op, BuiltinDataAllocator* allocator,
                          void** builtin_data);

AnetRuntimeStatus ParseMinimum(const Operator* op, BuiltinDataAllocator* allocator,
                          void** builtin_data);

AnetRuntimeStatus ParseMirrorPad(const Operator* op, BuiltinDataAllocator* allocator,
                            void** builtin_data);

AnetRuntimeStatus ParseMul(const Operator* op, BuiltinDataAllocator* allocator,
                      void** builtin_data);

AnetRuntimeStatus ParseNeg(const Operator* op, BuiltinDataAllocator* allocator,
                      void** builtin_data);

AnetRuntimeStatus ParseNotEqual(const Operator* op, BuiltinDataAllocator* allocator,
                           void** builtin_data);

AnetRuntimeStatus ParsePack(const Operator* op, BuiltinDataAllocator* allocator,
                       void** builtin_data);

AnetRuntimeStatus ParsePad(const Operator* op, BuiltinDataAllocator* allocator,
                      void** builtin_data);

AnetRuntimeStatus ParsePadV2(const Operator* op, BuiltinDataAllocator* allocator,
                        void** builtin_data);

AnetRuntimeStatus ParsePool(const Operator* op, BuiltinDataAllocator* allocator,
                       void** builtin_data);

AnetRuntimeStatus ParsePow(const Operator* op, BuiltinDataAllocator* allocator,
                      void** builtin_data);

AnetRuntimeStatus ParsePrelu(const Operator* op, BuiltinDataAllocator* allocator,
                        void** builtin_data);

AnetRuntimeStatus ParseQuantize(const Operator* op, BuiltinDataAllocator* allocator,
                           void** builtin_data);

AnetRuntimeStatus ParseReadVariable(const Operator* op,
                               BuiltinDataAllocator* allocator,
                               void** builtin_data);

AnetRuntimeStatus ParseReducer(const Operator* op, BuiltinDataAllocator* allocator,
                          void** builtin_data);

AnetRuntimeStatus ParseRelu(const Operator* op, BuiltinDataAllocator* allocator,
                       void** builtin_data);

AnetRuntimeStatus ParseRelu6(const Operator* op, BuiltinDataAllocator* allocator,
                        void** builtin_data);

AnetRuntimeStatus ParseReshape(const Operator* op, BuiltinDataAllocator* allocator,
                          void** builtin_data);

AnetRuntimeStatus ParseResizeBilinear(const Operator* op,
                                 BuiltinDataAllocator* allocator,
                                 void** builtin_data);

AnetRuntimeStatus ParseResizeNearestNeighbor(const Operator* op,
                                        BuiltinDataAllocator* allocator,
                                        void** builtin_data);

AnetRuntimeStatus ParseReverseV2(const Operator* op, BuiltinDataAllocator* allocator,
                            void** builtin_data);

AnetRuntimeStatus ParseRound(const Operator* op, BuiltinDataAllocator* allocator,
                        void** builtin_data);

AnetRuntimeStatus ParseRsqrt(const Operator* op, BuiltinDataAllocator* allocator,
                        void** builtin_data);

AnetRuntimeStatus ParseSelect(const Operator* op, BuiltinDataAllocator* allocator,
                         void** builtin_data);

AnetRuntimeStatus ParseSelectV2(const Operator* op, BuiltinDataAllocator* allocator,
                           void** builtin_data);

AnetRuntimeStatus ParseShape(const Operator* op, BuiltinDataAllocator* allocator,
                        void** builtin_data);

AnetRuntimeStatus ParseSin(const Operator* op, BuiltinDataAllocator* allocator,
                      void** builtin_data);

AnetRuntimeStatus ParseSlice(const Operator* op, BuiltinDataAllocator* allocator,
                        void** builtin_data);

AnetRuntimeStatus ParseSoftmax(const Operator* op, BuiltinDataAllocator* allocator,
                          void** builtin_data);

AnetRuntimeStatus ParseSpaceToBatchNd(const Operator* op,
                                 BuiltinDataAllocator* allocator,
                                 void** builtin_data);

AnetRuntimeStatus ParseSpaceToDepth(const Operator* op,
                               BuiltinDataAllocator* allocator,
                               void** builtin_data);

AnetRuntimeStatus ParseSplit(const Operator* op, BuiltinDataAllocator* allocator,
                        void** builtin_data);

AnetRuntimeStatus ParseSplitV(const Operator* op, BuiltinDataAllocator* allocator,
                         void** builtin_data);

AnetRuntimeStatus ParseSqueeze(const Operator* op, BuiltinDataAllocator* allocator,
                          void** builtin_data);

AnetRuntimeStatus ParseSqrt(const Operator* op, BuiltinDataAllocator* allocator,
                       void** builtin_data);

AnetRuntimeStatus ParseSquare(const Operator* op, BuiltinDataAllocator* allocator,
                         void** builtin_data);

AnetRuntimeStatus ParseSquaredDifference(const Operator* op,
                                    BuiltinDataAllocator* allocator,
                                    void** builtin_data);

AnetRuntimeStatus ParseStridedSlice(const Operator* op,
                               BuiltinDataAllocator* allocator,
                               void** builtin_data);

AnetRuntimeStatus ParseSub(const Operator* op, BuiltinDataAllocator* allocator,
                      void** builtin_data);

AnetRuntimeStatus ParseSvdf(const Operator* op, BuiltinDataAllocator* allocator,
                       void** builtin_data);

AnetRuntimeStatus ParseTanh(const Operator* op, BuiltinDataAllocator* allocator,
                       void** builtin_data);

AnetRuntimeStatus ParseTranspose(const Operator* op, BuiltinDataAllocator* allocator,
                            void** builtin_data);

AnetRuntimeStatus ParseTransposeConv(const Operator* op,
                                BuiltinDataAllocator* allocator,
                                void** builtin_data);

AnetRuntimeStatus ParseUnpack(const Operator* op, BuiltinDataAllocator* allocator,
                         void** builtin_data);

AnetRuntimeStatus ParseUnidirectionalSequenceLSTM(const Operator* op,
                                             BuiltinDataAllocator* allocator,
                                             void** builtin_data);

AnetRuntimeStatus ParseVarHandle(const Operator* op, BuiltinDataAllocator* allocator,
                            void** builtin_data);

AnetRuntimeStatus ParseWhile(const Operator* op, BuiltinDataAllocator* allocator,
                        void** builtin_data);

AnetRuntimeStatus ParseZerosLike(const Operator* op, BuiltinDataAllocator* allocator,
                            void** builtin_data);

AnetRuntimeStatus ParseBitwiseXor(const Operator* op,
                             BuiltinDataAllocator* allocator,
                             void** builtin_data);

AnetRuntimeStatus ParseRightShift(const Operator* op,
                             BuiltinDataAllocator* allocator,
                             void** builtin_data);

AnetRuntimeStatus ParseStablehloScatter(const Operator* op,
                                   BuiltinDataAllocator* allocator,
                                   void** builtin_data);

AnetRuntimeStatus ParseStablehloRngBitGenerator(const Operator* op,
                                           BuiltinDataAllocator* allocator,
                                           void** builtin_data);

AnetRuntimeStatus ParseStablehloGather(const Operator* op,
                                  BuiltinDataAllocator* allocator,
                                  void** builtin_data);

AnetRuntimeStatus ParseStablehloReduceWindow(const Operator* op,
                                        BuiltinDataAllocator* allocator,
                                        void** builtin_data);

AnetRuntimeStatus ParseStablehloPad(const Operator* op,
                               BuiltinDataAllocator* allocator,
                               void** builtin_data);

AnetRuntimeStatus ParseStablehloComposite(const Operator* op,
                                     BuiltinDataAllocator* allocator,
                                     void** builtin_data);

AnetRuntimeStatus ParseStablehloShiftLeft(const Operator* op,
                                     BuiltinDataAllocator* allocator,
                                     void** builtin_data);

AnetRuntimeStatus ParseStablehloCase(const Operator* op,
                                BuiltinDataAllocator* allocator,
                                void** builtin_data);

}  // namespace micro

using AnetRuntimeBridgeBuiltinDataAllocator = micro::BuiltinDataAllocator;
using AnetRuntimeBridgeBuiltinParseFunction =
    micro::AnetRuntimeBridgeBuiltinParseFunction;
using micro::CallBuiltinParseFunction;
using micro::ConvertTensorType;
using micro::ParseAbs;
using micro::ParseAdd;
using micro::ParseAddN;
using micro::ParseArgMax;
using micro::ParseArgMin;
using micro::ParseAssignVariable;
using micro::ParseBatchMatMul;
using micro::ParseBatchToSpaceNd;
using micro::ParseBitwiseXor;
using micro::ParseBroadcastArgs;
using micro::ParseBroadcastTo;
using micro::ParseCallOnce;
using micro::ParseCast;
using micro::ParseCeil;
using micro::ParseConcatenation;
using micro::ParseConv2D;
using micro::ParseCos;
using micro::ParseCumsum;
using micro::ParseDepthToSpace;
using micro::ParseDepthwiseConv2D;
using micro::ParseDequantize;
using micro::ParseDiv;
using micro::ParseDynamicUpdateSlice;
using micro::ParseElu;
using micro::ParseEmbeddingLookup;
using micro::ParseEqual;
using micro::ParseExp;
using micro::ParseExpandDims;
using micro::ParseFill;
using micro::ParseFloor;
using micro::ParseFloorDiv;
using micro::ParseFloorMod;
using micro::ParseFullyConnected;
using micro::ParseGather;
using micro::ParseGatherNd;
using micro::ParseGreater;
using micro::ParseGreaterEqual;
using micro::ParseHardSwish;
using micro::ParseIf;
using micro::ParseL2Normalization;
using micro::ParseLeakyRelu;
using micro::ParseLess;
using micro::ParseLessEqual;
using micro::ParseLog;
using micro::ParseLogicalAnd;
using micro::ParseLogicalNot;
using micro::ParseLogicalOr;
using micro::ParseLogistic;
using micro::ParseLogSoftmax;
using micro::ParseLSTM;
using micro::ParseMaximum;
using micro::ParseMinimum;
using micro::ParseMirrorPad;
using micro::ParseMul;
using micro::ParseNeg;
using micro::ParseNotEqual;
using micro::ParsePack;
using micro::ParsePad;
using micro::ParsePadV2;
using micro::ParsePool;
using micro::ParsePow;
using micro::ParsePrelu;
using micro::ParseQuantize;
using micro::ParseReadVariable;
using micro::ParseReducer;
using micro::ParseRelu;
using micro::ParseRelu6;
using micro::ParseReshape;
using micro::ParseResizeBilinear;
using micro::ParseResizeNearestNeighbor;
using micro::ParseReverseV2;
using micro::ParseRightShift;
using micro::ParseRound;
using micro::ParseRsqrt;
using micro::ParseSelect;
using micro::ParseSelectV2;
using micro::ParseShape;
using micro::ParseSin;
using micro::ParseSlice;
using micro::ParseSoftmax;
using micro::ParseSpaceToBatchNd;
using micro::ParseSpaceToDepth;
using micro::ParseSplit;
using micro::ParseSplitV;
using micro::ParseSqrt;
using micro::ParseSquare;
using micro::ParseSquaredDifference;
using micro::ParseSqueeze;
using micro::ParseStablehloCase;
using micro::ParseStablehloComposite;
using micro::ParseStablehloGather;
using micro::ParseStablehloPad;
using micro::ParseStablehloReduceWindow;
using micro::ParseStablehloRngBitGenerator;
using micro::ParseStablehloScatter;
using micro::ParseStablehloShiftLeft;
using micro::ParseStridedSlice;
using micro::ParseSub;
using micro::ParseSvdf;
using micro::ParseTanh;
using micro::ParseTranspose;
using micro::ParseTransposeConv;
using micro::ParseUnidirectionalSequenceLSTM;
using micro::ParseUnpack;
using micro::ParseVarHandle;
using micro::ParseWhile;
using micro::ParseZerosLike;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_FLATBUFFER_CONVERSIONS_H_
