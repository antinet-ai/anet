#ifndef ANET_RUNTIME_MICRO_KERNELS_DECODE_TEST_HELPERS_H_
#define ANET_RUNTIME_MICRO_KERNELS_DECODE_TEST_HELPERS_H_

#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>

#include "anet_runtime/micro/kernels/decode_state.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {

struct TensorInDatum {
  const void* const data;
  const AnetRuntimeIntArray& dims;
};

struct TensorOutDatum {
  void* const data;
  const AnetRuntimeIntArray& dims;
  const AnetRuntimeType type;
  const AnetRuntimeFloatArray& scales;
  const AnetRuntimeIntArray& zero_points;
  const int quantized_dimension;

  // initialized by CreatePerChannelQuantizedTensor
  const AnetRuntimeAffineQuantization affine_quantization;
};

template <typename T, size_t N>
struct AncillaryData {
  AncillaryData() = delete;
  AncillaryData(const uint8_t (&dcm)[anet_runtime::DecodeState::kDcmSizeInBytes],
                const T (&values)[N]) {
    std::copy(std::begin(dcm), std::end(dcm), std::begin(dcm_));
    std::copy(std::begin(values), std::end(values), std::begin(value_table_));
  }

 private:
  uint8_t dcm_[anet_runtime::DecodeState::kDcmSizeInBytes];
  T value_table_[N > 0 ? N : 1];  // assure not zero length
};

template <typename T>
void CheckOutput(const AnetRuntimeTensor& output, const void* const expected) {
  const T* const expected_data = reinterpret_cast<const T*>(expected);
  const T* const output_data = anet_runtime::micro::GetTensorData<T>(&output);

  constexpr float kTolerance = 1e-5;
  const size_t kOutputCount = anet_runtime::NumElements(&output);
  for (size_t i = 0; i < kOutputCount; i++) {
    ASSERT_NEAR(expected_data[i], output_data[i], kTolerance);
  }
}

template <size_t kNumInputs, size_t kNumOutputs>
void ExecuteDecodeTest(
    AnetRuntimeTensor* tensors, const ANET_MICRO_RUNTIMERegistration& registration,
    const std::initializer_list<const void*>& expected,
    AnetRuntimeStatus expected_status,
    const std::initializer_list<MicroContext::AlternateMemoryRegion>* amr =
        nullptr,
    const std::initializer_list<MicroContext::CustomDecodeRegistration>* cdr =
        nullptr) {
  int kInputArrayData[kNumInputs + 1] = {kNumInputs};
  for (size_t i = 0; i < kNumInputs; i++) {
    kInputArrayData[i + 1] = i;
  }
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(kInputArrayData);

  int kOutputArrayData[kNumOutputs + 1] = {kNumOutputs};
  for (size_t i = 0; i < kNumOutputs; i++) {
    kOutputArrayData[i + 1] = i + kNumInputs;
  }
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(kOutputArrayData);

  micro::KernelRunner runner(registration, tensors, kNumInputs + kNumOutputs,
                             inputs_array, outputs_array, nullptr);

  if (amr != nullptr) {
    runner.GetFakeMicroContext()->SetDecompressionMemory(amr->begin(),
                                                         amr->size());
  }

  if (cdr != nullptr) {
    runner.GetFakeMicroContext()->SetCustomDecodeRegistrations(cdr->begin(),
                                                               cdr->size());
  }

  AnetRuntimeStatus status = runner.InitAndPrepare();
  if (status == kAnetRuntimeOk) {
    status = runner.Invoke();
  }
  ASSERT_EQ(status, expected_status);

  if (status != kAnetRuntimeOk) {
    return;
  }

  const AnetRuntimeTensor* const output_tensors = &tensors[kNumInputs];
  for (size_t i = 0; i < kNumOutputs; i++) {
    switch (output_tensors[i].type) {
      case kAnetRuntimeBool:
        CheckOutput<bool>(output_tensors[i], expected.begin()[i]);
        break;
      case kAnetRuntimeInt8:
        CheckOutput<int8_t>(output_tensors[i], expected.begin()[i]);
        break;
      case kAnetRuntimeInt16:
        CheckOutput<int16_t>(output_tensors[i], expected.begin()[i]);
        break;
      case kAnetRuntimeFloat32:
        CheckOutput<float>(output_tensors[i], expected.begin()[i]);
        break;
      case kAnetRuntimeInt32:
        CheckOutput<int32_t>(output_tensors[i], expected.begin()[i]);
        break;
      case kAnetRuntimeInt64:
        CheckOutput<int64_t>(output_tensors[i], expected.begin()[i]);
        break;
      default:
        FAIL("unsupported tensor type in test");
        break;
    }
    if (micro_test::HasFailure()) {
      return;
    }
  }
}

template <size_t kNumInputs, size_t kNumOutputs>
void TestDecode(
    const std::initializer_list<const TensorInDatum*>& encodes,
    const std::initializer_list<const TensorInDatum*>& ancillaries,
    const std::initializer_list<const TensorOutDatum*>& outputs,
    const std::initializer_list<const void*>& expected,
    const ANET_MICRO_RUNTIMERegistration& registration,
    const std::initializer_list<MicroContext::AlternateMemoryRegion>* amr =
        nullptr,
    const std::initializer_list<MicroContext::CustomDecodeRegistration>* cdr =
        nullptr,
    const AnetRuntimeStatus expected_status = kAnetRuntimeOk) {
  AnetRuntimeTensor tensors[kNumInputs + kNumOutputs] = {};

  for (size_t i = 0; i < kNumInputs; i += 2) {
    const TensorInDatum& tid_encode = *encodes.begin()[i / 2];
    tensors[i] = CreateTensor(tid_encode.data,
                              const_cast<AnetRuntimeIntArray*>(&tid_encode.dims),
                              false, kAnetRuntimeUInt8);
    // must be a const tensor
    tensors[i].allocation_type = kAnetRuntimeMmapRo;
    const TensorInDatum& tid_ancillary = *ancillaries.begin()[i / 2];
    tensors[i + 1] = CreateTensor(
        tid_ancillary.data, const_cast<AnetRuntimeIntArray*>(&tid_ancillary.dims),
        false, kAnetRuntimeUInt8);
    // must be a const tensor
    tensors[i + 1].allocation_type = kAnetRuntimeMmapRo;
  }
  for (size_t i = 0; i < kNumOutputs; i++) {
    const TensorOutDatum& tod = *outputs.begin()[i];
    if (tod.scales.size == 0) {
      tensors[i + kNumInputs] = CreateTensor(
          tod.data, const_cast<AnetRuntimeIntArray*>(&tod.dims), false, tod.type);
    } else {
      tensors[i + kNumInputs] = CreatePerChannelQuantizedTensor(
          tod.data, const_cast<AnetRuntimeIntArray*>(&tod.dims),
          const_cast<AnetRuntimeFloatArray*>(&tod.scales),
          const_cast<AnetRuntimeIntArray*>(&tod.zero_points),
          const_cast<AnetRuntimeAffineQuantization*>(&tod.affine_quantization),
          tod.quantized_dimension, false, tod.type);
    }
  }

  ExecuteDecodeTest<kNumInputs, kNumOutputs>(tensors, registration, expected,
                                             expected_status, amr, cdr);
}

}  // namespace testing
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_DECODE_TEST_HELPERS_H_
