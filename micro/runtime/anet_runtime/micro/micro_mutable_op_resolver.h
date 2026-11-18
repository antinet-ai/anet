#ifndef ANET_RUNTIME_MICRO_MICRO_MUTABLE_OP_RESOLVER_H_
#define ANET_RUNTIME_MICRO_MICRO_MUTABLE_OP_RESOLVER_H_

#include <cstdio>
#include <cstring>

#include "signal/micro/kernels/irfft.h"
#include "signal/micro/kernels/rfft.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/flatbuffer_conversions.h"
#include "anet_runtime/micro/kernels/add.h"
#include "anet_runtime/micro/kernels/batch_matmul.h"
#include "anet_runtime/micro/kernels/conv.h"
#include "anet_runtime/micro/kernels/depthwise_conv.h"
#include "anet_runtime/micro/kernels/ethosu.h"
#include "anet_runtime/micro/kernels/fully_connected.h"
#include "anet_runtime/micro/kernels/maximum_minimum.h"
#include "anet_runtime/micro/kernels/micro_ops.h"
#include "anet_runtime/micro/kernels/mul.h"
#include "anet_runtime/micro/kernels/pooling.h"
#include "anet_runtime/micro/kernels/reduce.h"
#include "anet_runtime/micro/kernels/softmax.h"
#include "anet_runtime/micro/kernels/svdf.h"
#include "anet_runtime/micro/kernels/transpose_conv.h"
#include "anet_runtime/micro/kernels/unidirectional_sequence_lstm.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_op_resolver.h"

namespace anet_runtime {
namespace micro {
ANET_MICRO_RUNTIMERegistration* Register_DETECTION_POSTPROCESS();

template <unsigned int tOpCount>
class MicroMutableOpResolver : public MicroOpResolver {
 public:
  ANET_RUNTIME_REMOVE_VIRTUAL_DELETE

  explicit MicroMutableOpResolver() {}

  const ANET_MICRO_RUNTIMERegistration* FindOp(anet_runtime::BuiltinOperator op) const override {
    if (op == BuiltinOperator_CUSTOM) return nullptr;

    for (unsigned int i = 0; i < registrations_len_; ++i) {
      const ANET_MICRO_RUNTIMERegistration& registration = registrations_[i];
      if (registration.builtin_code == op) {
        return &registration;
      }
    }
    return nullptr;
  }

  const ANET_MICRO_RUNTIMERegistration* FindOp(const char* op) const override {
    for (unsigned int i = 0; i < registrations_len_; ++i) {
      const ANET_MICRO_RUNTIMERegistration& registration = registrations_[i];
      if ((registration.builtin_code == BuiltinOperator_CUSTOM) &&
          (strcmp(registration.custom_name, op) == 0)) {
        return &registration;
      }
    }
    return nullptr;
  }

  AnetRuntimeBridgeBuiltinParseFunction GetOpDataParser(
      BuiltinOperator op) const override {
    ANET_RUNTIME_DCHECK(num_builtin_ops_ <= tOpCount);
    for (unsigned int i = 0; i < num_builtin_ops_; ++i) {
      if (builtin_codes_[i] == op) return builtin_parsers_[i];
    }
    return nullptr;
  }

  // Registers a Custom Operator with the MicroOpResolver.
  //
  // Only the first call for a given name will be successful. i.e. if this
  // function is called again for a previously added Custom Operator, the
  // MicroOpResolver will be unchanged and this function will return
  // kAnetRuntimeError.
  AnetRuntimeStatus AddCustom(const char* name,
                         const ANET_MICRO_RUNTIMERegistration* registration) {
    if (registrations_len_ >= tOpCount) {
      MicroPrintf(
          "Couldn't register custom op '%s', resolver size is too"
          "small (%d)",
          name, tOpCount);
      return kAnetRuntimeError;
    }

    if (FindOp(name) != nullptr) {
      MicroPrintf("Calling AddCustom for the same op more than once ");
      MicroPrintf("is not supported (Op: %s).", name);
      return kAnetRuntimeError;
    }

    ANET_MICRO_RUNTIMERegistration* new_registration = &registrations_[registrations_len_];
    registrations_len_ += 1;

    *new_registration = *registration;
    new_registration->builtin_code = BuiltinOperator_CUSTOM;
    new_registration->custom_name = name;
    return kAnetRuntimeOk;
  }

  // The Add* functions below add the various Builtin operators to the
  // MicroMutableOpResolver object.

  AnetRuntimeStatus AddAbs(const ANET_MICRO_RUNTIMERegistration& registration = Register_ABS()) {
    return AddBuiltin(BuiltinOperator_ABS, registration, ParseAbs);
  }

  AnetRuntimeStatus AddAdd(const ANET_MICRO_RUNTIMERegistration& registration = Register_ADD()) {
    return AddBuiltin(BuiltinOperator_ADD, registration, ParseAdd);
  }

  AnetRuntimeStatus AddAddN(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_ADD_N()) {
    return AddBuiltin(BuiltinOperator_ADD_N, registration, ParseAddN);
  }

  AnetRuntimeStatus AddArgMax(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_ARG_MAX()) {
    return AddBuiltin(BuiltinOperator_ARG_MAX, registration, ParseArgMax);
  }

  AnetRuntimeStatus AddArgMin(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_ARG_MIN()) {
    return AddBuiltin(BuiltinOperator_ARG_MIN, registration, ParseArgMin);
  }

  AnetRuntimeStatus AddAssignVariable(const ANET_MICRO_RUNTIMERegistration& registration =
                                     anet_runtime::Register_ASSIGN_VARIABLE()) {
    return AddBuiltin(BuiltinOperator_ASSIGN_VARIABLE, registration,
                      ParseAssignVariable);
  }

  AnetRuntimeStatus AddAveragePool2D(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_AVERAGE_POOL_2D()) {
    return AddBuiltin(BuiltinOperator_AVERAGE_POOL_2D, registration, ParsePool);
  }

  AnetRuntimeStatus AddBasicClassifier(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_BASIC_CLASSIFIER()) {
    return AddCustom("BasicClassifier", &registration);
  }

  AnetRuntimeStatus AddBatchMatMul(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_BATCH_MATMUL()) {
    return AddBuiltin(BuiltinOperator_BATCH_MATMUL, registration,
                      ParseBatchMatMul);
  }

  AnetRuntimeStatus AddBatchToSpaceNd(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_BATCH_TO_SPACE_ND()) {
    return AddBuiltin(BuiltinOperator_BATCH_TO_SPACE_ND, registration,
                      ParseBatchToSpaceNd);
  }

  AnetRuntimeStatus AddBroadcastArgs(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_BROADCAST_ARGS()) {
    return AddBuiltin(BuiltinOperator_BROADCAST_ARGS, registration,
                      ParseBroadcastArgs);
  }

  AnetRuntimeStatus AddBroadcastTo(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_BROADCAST_TO()) {
    return AddBuiltin(BuiltinOperator_BROADCAST_TO, registration,
                      ParseBroadcastTo);
  }

  AnetRuntimeStatus AddCallOnce(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_CALL_ONCE()) {
    return AddBuiltin(BuiltinOperator_CALL_ONCE, registration, ParseCallOnce);
  }

  AnetRuntimeStatus AddCast(const ANET_MICRO_RUNTIMERegistration& registration = Register_CAST()) {
    return AddBuiltin(BuiltinOperator_CAST, registration, ParseCast);
  }

  AnetRuntimeStatus AddCeil(const ANET_MICRO_RUNTIMERegistration& registration = Register_CEIL()) {
    return AddBuiltin(BuiltinOperator_CEIL, registration, ParseCeil);
  }

  AnetRuntimeStatus AddCircularBuffer() {
    return AddCustom("CIRCULAR_BUFFER", anet_runtime::Register_CIRCULAR_BUFFER());
  }

  AnetRuntimeStatus AddConcatenation(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_CONCATENATION()) {
    return AddBuiltin(BuiltinOperator_CONCATENATION, registration,
                      ParseConcatenation);
  }

  AnetRuntimeStatus AddConv2D(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_CONV_2D()) {
    return AddBuiltin(BuiltinOperator_CONV_2D, registration, ParseConv2D);
  }

  AnetRuntimeStatus AddCos(const ANET_MICRO_RUNTIMERegistration& registration = Register_COS()) {
    return AddBuiltin(BuiltinOperator_COS, registration, ParseCos);
  }

  AnetRuntimeStatus AddCumSum(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_CUMSUM()) {
    return AddBuiltin(BuiltinOperator_CUMSUM, registration, ParseCumsum);
  }

  AnetRuntimeStatus AddDecode() {
    const ANET_MICRO_RUNTIMERegistration& registration = anet_runtime::Register_DECODE();
    return AddCustom("ANET_MICRO_RUNTIME_DECODE", &registration);
  }

  AnetRuntimeStatus AddDelay() {
    // TODO(b/286250473): change back name to "Delay" and remove namespace
    return AddCustom("SignalDelay", anet_runtime::anet_micro_runtime_signal::Register_DELAY());
  }

  AnetRuntimeStatus AddDepthToSpace(const ANET_MICRO_RUNTIMERegistration& registration =
                                   anet_runtime::Register_DEPTH_TO_SPACE()) {
    return AddBuiltin(BuiltinOperator_DEPTH_TO_SPACE, registration,
                      ParseDepthToSpace);
  }

  AnetRuntimeStatus AddDepthwiseConv2D(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_DEPTHWISE_CONV_2D()) {
    return AddBuiltin(BuiltinOperator_DEPTHWISE_CONV_2D, registration,
                      ParseDepthwiseConv2D);
  }

  AnetRuntimeStatus AddDequantize(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_DEQUANTIZE()) {
    return AddBuiltin(BuiltinOperator_DEQUANTIZE, registration,
                      ParseDequantize);
  }

  AnetRuntimeStatus AddDetectionPostprocess() {
    return AddCustom("TFLite_Detection_PostProcess",
                     Register_DETECTION_POSTPROCESS());
  }

  AnetRuntimeStatus AddDiv(
      const ANET_MICRO_RUNTIMERegistration& registration = anet_runtime::Register_DIV()) {
    return AddBuiltin(BuiltinOperator_DIV, registration, ParseDiv);
  }

  AnetRuntimeStatus AddDynamicUpdateSlice() {
    return AddBuiltin(BuiltinOperator_DYNAMIC_UPDATE_SLICE,
                      Register_DYNAMIC_UPDATE_SLICE(), ParseDynamicUpdateSlice);
  }

  AnetRuntimeStatus AddEmbeddingLookup(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_EMBEDDING_LOOKUP()) {
    return AddBuiltin(BuiltinOperator_EMBEDDING_LOOKUP, registration,
                      ParseEmbeddingLookup);
  }

  AnetRuntimeStatus AddEnergy() {
    // TODO(b/286250473): change back name to "Energy" and remove namespace
    return AddCustom("SignalEnergy", anet_runtime::anet_micro_runtime_signal::Register_ENERGY());
  }

  AnetRuntimeStatus AddElu(
      const ANET_MICRO_RUNTIMERegistration& registration = anet_runtime::Register_ELU()) {
    return AddBuiltin(BuiltinOperator_ELU, registration, ParseElu);
  }

  AnetRuntimeStatus AddEqual(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_EQUAL()) {
    return AddBuiltin(BuiltinOperator_EQUAL, registration, ParseEqual);
  }

  AnetRuntimeStatus AddEthosU() {
    ANET_MICRO_RUNTIMERegistration* registration = anet_runtime::Register_ETHOSU();
    if (registration) {
      return AddCustom(anet_runtime::GetString_ETHOSU(), registration);
    }
    return kAnetRuntimeOk;
  }

  AnetRuntimeStatus AddExp(const ANET_MICRO_RUNTIMERegistration& registration = Register_EXP()) {
    return AddBuiltin(BuiltinOperator_EXP, registration, ParseExp);
  }

  AnetRuntimeStatus AddExpandDims(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_EXPAND_DIMS()) {
    return AddBuiltin(BuiltinOperator_EXPAND_DIMS, registration,
                      ParseExpandDims);
  }

  AnetRuntimeStatus AddFftAutoScale() {
    // TODO(b/286250473): change back name and remove namespace
    return AddCustom("SignalFftAutoScale",
                     anet_runtime::anet_micro_runtime_signal::Register_FFT_AUTO_SCALE());
  }

  AnetRuntimeStatus AddFill(
      const ANET_MICRO_RUNTIMERegistration& registration = anet_runtime::Register_FILL()) {
    return AddBuiltin(BuiltinOperator_FILL, registration, ParseFill);
  }

  AnetRuntimeStatus AddFilterBank() {
    // TODO(b/286250473): change back name to "FilterBank" and remove namespace
    return AddCustom("SignalFilterBank",
                     anet_runtime::anet_micro_runtime_signal::Register_FILTER_BANK());
  }
  AnetRuntimeStatus AddFilterBankLog() {
    // TODO(b/286250473): change back name to "FilterBankLog" and remove
    // namespace
    return AddCustom("SignalFilterBankLog",
                     anet_runtime::anet_micro_runtime_signal::Register_FILTER_BANK_LOG());
  }
  AnetRuntimeStatus AddFilterBankSquareRoot() {
    // TODO(b/286250473): change back name to "FilterBankSquareRoot" and remove
    // namespace
    return AddCustom("SignalFilterBankSquareRoot",
                     anet_runtime::anet_micro_runtime_signal::Register_FILTER_BANK_SQUARE_ROOT());
  }
  AnetRuntimeStatus AddFilterBankSpectralSubtraction() {
    // TODO(b/286250473): change back name to "FilterBankSpectralSubtraction"
    // and remove namespace
    return AddCustom(
        "SignalFilterBankSpectralSubtraction",
        anet_runtime::anet_micro_runtime_signal::Register_FILTER_BANK_SPECTRAL_SUBTRACTION());
  }

  AnetRuntimeStatus AddFloor(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_FLOOR()) {
    return AddBuiltin(BuiltinOperator_FLOOR, registration, ParseFloor);
  }

  AnetRuntimeStatus AddFloorDiv(
      const ANET_MICRO_RUNTIMERegistration& registration = anet_runtime::Register_FLOOR_DIV()) {
    return AddBuiltin(BuiltinOperator_FLOOR_DIV, registration, ParseFloorDiv);
  }

  AnetRuntimeStatus AddFloorMod(
      const ANET_MICRO_RUNTIMERegistration& registration = anet_runtime::Register_FLOOR_MOD()) {
    return AddBuiltin(BuiltinOperator_FLOOR_MOD, registration, ParseFloorMod);
  }

  AnetRuntimeStatus AddFramer() {
    // TODO(b/286250473): change back name to "Framer" and remove namespace
    return AddCustom("SignalFramer", anet_runtime::anet_micro_runtime_signal::Register_FRAMER());
  }

  AnetRuntimeStatus AddFullyConnected(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_FULLY_CONNECTED()) {
    return AddBuiltin(BuiltinOperator_FULLY_CONNECTED, registration,
                      ParseFullyConnected);
  }

  AnetRuntimeStatus AddGather(
      const ANET_MICRO_RUNTIMERegistration& registration = anet_runtime::Register_GATHER()) {
    return AddBuiltin(BuiltinOperator_GATHER, registration, ParseGather);
  }
  AnetRuntimeStatus AddGatherNd(
      const ANET_MICRO_RUNTIMERegistration& registration = anet_runtime::Register_GATHER_ND()) {
    return AddBuiltin(BuiltinOperator_GATHER_ND, registration, ParseGatherNd);
  }

  AnetRuntimeStatus AddGreater(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_GREATER()) {
    return AddBuiltin(BuiltinOperator_GREATER, registration, ParseGreater);
  }

  AnetRuntimeStatus AddGreaterEqual(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_GREATER_EQUAL()) {
    return AddBuiltin(BuiltinOperator_GREATER_EQUAL, registration,
                      ParseGreaterEqual);
  }

  AnetRuntimeStatus AddHardSwish(
      const ANET_MICRO_RUNTIMERegistration& registration = anet_runtime::Register_HARD_SWISH()) {
    return AddBuiltin(BuiltinOperator_HARD_SWISH, registration, ParseHardSwish);
  }

  AnetRuntimeStatus AddIf(
      const ANET_MICRO_RUNTIMERegistration& registration = anet_runtime::Register_IF()) {
    return AddBuiltin(BuiltinOperator_IF, registration, ParseIf);
  }

  AnetRuntimeStatus AddIrfft(const ANET_MICRO_RUNTIMERegistration* registration =
                            anet_runtime::anet_micro_runtime_signal::Register_IRFFT()) {
    // TODO(b/286250473): change back name and remove namespace
    return AddCustom("SignalIrfft", registration);
  }

  AnetRuntimeStatus AddL2Normalization(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_L2_NORMALIZATION()) {
    return AddBuiltin(BuiltinOperator_L2_NORMALIZATION, registration,
                      ParseL2Normalization);
  }

  AnetRuntimeStatus AddL2Pool2D(
      const ANET_MICRO_RUNTIMERegistration& registration = anet_runtime::Register_L2_POOL_2D()) {
    return AddBuiltin(BuiltinOperator_L2_POOL_2D, registration, ParsePool);
  }

  AnetRuntimeStatus AddLeakyRelu(
      const ANET_MICRO_RUNTIMERegistration& registration = anet_runtime::Register_LEAKY_RELU()) {
    return AddBuiltin(BuiltinOperator_LEAKY_RELU, registration, ParseLeakyRelu);
  }

  AnetRuntimeStatus AddLess(const ANET_MICRO_RUNTIMERegistration& registration = Register_LESS()) {
    return AddBuiltin(BuiltinOperator_LESS, registration, ParseLess);
  }

  AnetRuntimeStatus AddLessEqual(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_LESS_EQUAL()) {
    return AddBuiltin(BuiltinOperator_LESS_EQUAL, registration, ParseLessEqual);
  }

  AnetRuntimeStatus AddLog(const ANET_MICRO_RUNTIMERegistration& registration = Register_LOG()) {
    return AddBuiltin(BuiltinOperator_LOG, registration, ParseLog);
  }

  AnetRuntimeStatus AddLogicalAnd(
      const ANET_MICRO_RUNTIMERegistration& registration = anet_runtime::Register_LOGICAL_AND()) {
    return AddBuiltin(BuiltinOperator_LOGICAL_AND, registration,
                      ParseLogicalAnd);
  }

  AnetRuntimeStatus AddLogicalNot(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_LOGICAL_NOT()) {
    return AddBuiltin(BuiltinOperator_LOGICAL_NOT, registration,
                      ParseLogicalNot);
  }

  AnetRuntimeStatus AddLogicalOr(
      const ANET_MICRO_RUNTIMERegistration& registration = anet_runtime::Register_LOGICAL_OR()) {
    return AddBuiltin(BuiltinOperator_LOGICAL_OR, registration, ParseLogicalOr);
  }

  AnetRuntimeStatus AddLogistic(
      const ANET_MICRO_RUNTIMERegistration& registration = anet_runtime::Register_LOGISTIC()) {
    return AddBuiltin(BuiltinOperator_LOGISTIC, registration, ParseLogistic);
  }

  AnetRuntimeStatus AddLogSoftmax(
      const ANET_MICRO_RUNTIMERegistration& registration = anet_runtime::Register_LOG_SOFTMAX()) {
    return AddBuiltin(BuiltinOperator_LOG_SOFTMAX, registration,
                      ParseLogSoftmax);
  }

  AnetRuntimeStatus AddMaximum(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_MAXIMUM()) {
    return AddBuiltin(BuiltinOperator_MAXIMUM, registration, ParseMaximum);
  }

  AnetRuntimeStatus AddMaxPool2D(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_MAX_POOL_2D()) {
    return AddBuiltin(BuiltinOperator_MAX_POOL_2D, registration, ParsePool);
  }

  AnetRuntimeStatus AddMirrorPad(
      const ANET_MICRO_RUNTIMERegistration& registration = anet_runtime::Register_MIRROR_PAD()) {
    return AddBuiltin(BuiltinOperator_MIRROR_PAD, registration, ParseMirrorPad);
  }

  AnetRuntimeStatus AddMean(const ANET_MICRO_RUNTIMERegistration& registration = Register_MEAN()) {
    return AddBuiltin(BuiltinOperator_MEAN, registration, ParseReducer);
  }

  AnetRuntimeStatus AddMinimum(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_MINIMUM()) {
    return AddBuiltin(BuiltinOperator_MINIMUM, registration, ParseMinimum);
  }

  AnetRuntimeStatus AddMul(const ANET_MICRO_RUNTIMERegistration& registration = Register_MUL()) {
    return AddBuiltin(BuiltinOperator_MUL, registration, ParseMul);
  }

  AnetRuntimeStatus AddNeg(const ANET_MICRO_RUNTIMERegistration& registration = Register_NEG()) {
    return AddBuiltin(BuiltinOperator_NEG, registration, ParseNeg);
  }

  AnetRuntimeStatus AddNotEqual(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_NOT_EQUAL()) {
    return AddBuiltin(BuiltinOperator_NOT_EQUAL, registration, ParseNotEqual);
  }

  AnetRuntimeStatus AddOverlapAdd() {
    // TODO(b/286250473): change back name to "OverlapAdd" and remove
    // namespace
    return AddCustom("SignalOverlapAdd",
                     anet_runtime::anet_micro_runtime_signal::Register_OVERLAP_ADD());
  }

  AnetRuntimeStatus AddPack(const ANET_MICRO_RUNTIMERegistration& registration = Register_PACK()) {
    return AddBuiltin(BuiltinOperator_PACK, registration, ParsePack);
  }

  AnetRuntimeStatus AddPad(const ANET_MICRO_RUNTIMERegistration& registration = Register_PAD()) {
    return AddBuiltin(BuiltinOperator_PAD, registration, ParsePad);
  }

  AnetRuntimeStatus AddPadV2(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_PADV2()) {
    return AddBuiltin(BuiltinOperator_PADV2, registration, ParsePadV2);
  }

  AnetRuntimeStatus AddPCAN() {
    // TODO(b/286250473): change back name to "PCAN" and remove namespace
    return AddCustom("SignalPCAN", anet_runtime::anet_micro_runtime_signal::Register_PCAN());
  }

  AnetRuntimeStatus AddPrelu(
      const ANET_MICRO_RUNTIMERegistration& registration = anet_runtime::Register_PRELU()) {
    return AddBuiltin(BuiltinOperator_PRELU, registration, ParsePrelu);
  }

  AnetRuntimeStatus AddQuantize(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_QUANTIZE()) {
    return AddBuiltin(BuiltinOperator_QUANTIZE, registration, ParseQuantize);
  }

  AnetRuntimeStatus AddReadVariable(
      const ANET_MICRO_RUNTIMERegistration& registration = anet_runtime::Register_READ_VARIABLE()) {
    return AddBuiltin(BuiltinOperator_READ_VARIABLE, registration,
                      ParseReadVariable);
  }

  AnetRuntimeStatus AddReduceAll(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_REDUCE_ALL()) {
    return AddBuiltin(BuiltinOperator_REDUCE_ALL, registration, ParseReducer);
  }

  AnetRuntimeStatus AddReduceMax(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_REDUCE_MAX()) {
    return AddBuiltin(BuiltinOperator_REDUCE_MAX, registration, ParseReducer);
  }

  AnetRuntimeStatus AddReduceMin(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_REDUCE_MIN()) {
    return AddBuiltin(BuiltinOperator_REDUCE_MIN, registration, ParseReducer);
  }

  AnetRuntimeStatus AddRelu(
      const ANET_MICRO_RUNTIMERegistration& registration = anet_runtime::Register_RELU()) {
    return AddBuiltin(BuiltinOperator_RELU, registration, ParseRelu);
  }

  AnetRuntimeStatus AddRelu6(
      const ANET_MICRO_RUNTIMERegistration& registration = anet_runtime::Register_RELU6()) {
    return AddBuiltin(BuiltinOperator_RELU6, registration, ParseRelu6);
  }

  AnetRuntimeStatus AddReshape(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_RESHAPE()) {
    return AddBuiltin(BuiltinOperator_RESHAPE, registration, ParseReshape);
  }

  AnetRuntimeStatus AddResizeBilinear(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_RESIZE_BILINEAR()) {
    return AddBuiltin(BuiltinOperator_RESIZE_BILINEAR, registration,
                      ParseResizeBilinear);
  }

  AnetRuntimeStatus AddResizeNearestNeighbor() {
    return AddBuiltin(BuiltinOperator_RESIZE_NEAREST_NEIGHBOR,
                      Register_RESIZE_NEAREST_NEIGHBOR(),
                      ParseResizeNearestNeighbor);
  }

  AnetRuntimeStatus AddReverseV2(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_REVERSE_V2()) {
    return AddBuiltin(BuiltinOperator_REVERSE_V2, registration, ParseReverseV2);
  }

  AnetRuntimeStatus AddRfft(const ANET_MICRO_RUNTIMERegistration* registration =
                           anet_runtime::anet_micro_runtime_signal::Register_RFFT()) {
    // TODO(b/286250473): change back name and remove namespace
    return AddCustom("SignalRfft", registration);
  }

  AnetRuntimeStatus AddRound(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_ROUND()) {
    return AddBuiltin(BuiltinOperator_ROUND, registration, ParseRound);
  }

  AnetRuntimeStatus AddRsqrt(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_RSQRT()) {
    return AddBuiltin(BuiltinOperator_RSQRT, registration, ParseRsqrt);
  }
  AnetRuntimeStatus AddSelectV2(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_SELECT_V2()) {
    return AddBuiltin(BuiltinOperator_SELECT_V2, registration, ParseSelectV2);
  }
  AnetRuntimeStatus AddShape(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_SHAPE()) {
    return AddBuiltin(BuiltinOperator_SHAPE, registration, ParseShape);
  }

  AnetRuntimeStatus AddSin(const ANET_MICRO_RUNTIMERegistration& registration = Register_SIN()) {
    return AddBuiltin(BuiltinOperator_SIN, registration, ParseSin);
  }

  AnetRuntimeStatus AddSlice(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_SLICE()) {
    return AddBuiltin(BuiltinOperator_SLICE, registration, ParseSlice);
  }

  AnetRuntimeStatus AddSoftmax(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_SOFTMAX()) {
    return AddBuiltin(BuiltinOperator_SOFTMAX, registration, ParseSoftmax);
  }

  AnetRuntimeStatus AddSpaceToBatchNd(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_SPACE_TO_BATCH_ND()) {
    return AddBuiltin(BuiltinOperator_SPACE_TO_BATCH_ND, registration,
                      ParseSpaceToBatchNd);
  }

  AnetRuntimeStatus AddSpaceToDepth(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_SPACE_TO_DEPTH()) {
    return AddBuiltin(BuiltinOperator_SPACE_TO_DEPTH, registration,
                      ParseSpaceToDepth);
  }

  AnetRuntimeStatus AddSplit(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_SPLIT()) {
    return AddBuiltin(BuiltinOperator_SPLIT, registration, ParseSplit);
  }

  AnetRuntimeStatus AddSplitV(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_SPLIT_V()) {
    return AddBuiltin(BuiltinOperator_SPLIT_V, registration, ParseSplitV);
  }

  AnetRuntimeStatus AddSqueeze(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_SQUEEZE()) {
    return AddBuiltin(BuiltinOperator_SQUEEZE, registration, ParseSqueeze);
  }

  AnetRuntimeStatus AddSqrt(const ANET_MICRO_RUNTIMERegistration& registration = Register_SQRT()) {
    return AddBuiltin(BuiltinOperator_SQRT, registration, ParseSqrt);
  }

  AnetRuntimeStatus AddSquare(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_SQUARE()) {
    return AddBuiltin(BuiltinOperator_SQUARE, registration, ParseSquare);
  }

  AnetRuntimeStatus AddSquaredDifference(const ANET_MICRO_RUNTIMERegistration& registration =
                                        anet_runtime::Register_SQUARED_DIFFERENCE()) {
    return AddBuiltin(BuiltinOperator_SQUARED_DIFFERENCE, registration,
                      ParseSquaredDifference);
  }

  AnetRuntimeStatus AddStridedSlice(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_STRIDED_SLICE()) {
    return AddBuiltin(BuiltinOperator_STRIDED_SLICE, registration,
                      ParseStridedSlice);
  }

  AnetRuntimeStatus AddStacker() {
    // TODO(b/286250473): change back name to "Stacker" and remove namespace
    return AddCustom("SignalStacker", anet_runtime::anet_micro_runtime_signal::Register_STACKER());
  }

  AnetRuntimeStatus AddSub(
      const ANET_MICRO_RUNTIMERegistration& registration = anet_runtime::Register_SUB()) {
    return AddBuiltin(BuiltinOperator_SUB, registration, ParseSub);
  }

  AnetRuntimeStatus AddSum(const ANET_MICRO_RUNTIMERegistration& registration = Register_SUM()) {
    return AddBuiltin(BuiltinOperator_SUM, registration, ParseReducer);
  }

  AnetRuntimeStatus AddSvdf(const ANET_MICRO_RUNTIMERegistration& registration = Register_SVDF()) {
    return AddBuiltin(BuiltinOperator_SVDF, registration, ParseSvdf);
  }

  AnetRuntimeStatus AddTanh(const ANET_MICRO_RUNTIMERegistration& registration = Register_TANH()) {
    return AddBuiltin(BuiltinOperator_TANH, registration, ParseTanh);
  }

  AnetRuntimeStatus AddTransposeConv(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_TRANSPOSE_CONV()) {
    return AddBuiltin(BuiltinOperator_TRANSPOSE_CONV, registration,
                      ParseTransposeConv);
  }

  AnetRuntimeStatus AddTranspose(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_TRANSPOSE()) {
    return AddBuiltin(BuiltinOperator_TRANSPOSE, registration, ParseTranspose);
  }

  AnetRuntimeStatus AddUnpack(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_UNPACK()) {
    return AddBuiltin(BuiltinOperator_UNPACK, registration, ParseUnpack);
  }

  AnetRuntimeStatus AddUnidirectionalSequenceLSTM(
      const ANET_MICRO_RUNTIMERegistration& registration =
          Register_UNIDIRECTIONAL_SEQUENCE_LSTM()) {
    return AddBuiltin(BuiltinOperator_UNIDIRECTIONAL_SEQUENCE_LSTM,
                      registration, ParseUnidirectionalSequenceLSTM);
  }

  AnetRuntimeStatus AddVarHandle(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_VAR_HANDLE()) {
    return AddBuiltin(BuiltinOperator_VAR_HANDLE, registration, ParseVarHandle);
  }

  AnetRuntimeStatus AddWhile(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_WHILE()) {
    return AddBuiltin(BuiltinOperator_WHILE, registration, ParseWhile);
  }

  AnetRuntimeStatus AddWindow() {
    // TODO(b/286250473): change back name to "Window" and remove namespace
    return AddCustom("SignalWindow", anet_runtime::anet_micro_runtime_signal::Register_WINDOW());
  }

  AnetRuntimeStatus AddZerosLike(
      const ANET_MICRO_RUNTIMERegistration& registration = Register_ZEROS_LIKE()) {
    return AddBuiltin(BuiltinOperator_ZEROS_LIKE, registration, ParseZerosLike);
  }

  unsigned int GetRegistrationLength() { return registrations_len_; }

 private:
  AnetRuntimeStatus AddBuiltin(anet_runtime::BuiltinOperator op,
                          const ANET_MICRO_RUNTIMERegistration& registration,
                          AnetRuntimeBridgeBuiltinParseFunction parser) {
    if (op == BuiltinOperator_CUSTOM) {
      MicroPrintf("Invalid parameter BuiltinOperator_CUSTOM to the ");
      MicroPrintf("AddBuiltin function.");
      return kAnetRuntimeError;
    }

    if (FindOp(op) != nullptr) {
      MicroPrintf("Calling AddBuiltin with the same op more than ");
      MicroPrintf("once is not supported (Op: #%d).", op);
      return kAnetRuntimeError;
    }

    if (registrations_len_ >= tOpCount) {
      MicroPrintf("Couldn't register builtin op #%d, resolver size ", op);
      MicroPrintf("is too small (%d).", tOpCount);
      return kAnetRuntimeError;
    }

    registrations_[registrations_len_] = registration;
    // Strictly speaking, the builtin_code is not necessary for ANET_MICRO_RUNTIME but
    // filling it in regardless.
    registrations_[registrations_len_].builtin_code = op;
    registrations_len_++;

    builtin_codes_[num_builtin_ops_] = op;
    builtin_parsers_[num_builtin_ops_] = parser;
    num_builtin_ops_++;

    return kAnetRuntimeOk;
  }

  ANET_MICRO_RUNTIMERegistration registrations_[tOpCount];
  unsigned int registrations_len_ = 0;

  // Arrays (and counter) to store the builtin codes and their corresponding
  // parse functions as these are registered with the Op Resolver.
  BuiltinOperator builtin_codes_[tOpCount];
  AnetRuntimeBridgeBuiltinParseFunction builtin_parsers_[tOpCount];
  unsigned int num_builtin_ops_ = 0;
};

}  // namespace micro

using micro::MicroMutableOpResolver;
using micro::Register_DETECTION_POSTPROCESS;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_MICRO_MUTABLE_OP_RESOLVER_H_
