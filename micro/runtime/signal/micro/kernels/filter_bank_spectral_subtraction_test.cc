#include <cstdint>

#include "signal/micro/kernels/filter_bank_spectral_subtraction_flexbuffers_generated_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

constexpr int kInputsSize = 1;
constexpr int kOutputsSize = 2;
constexpr int kTensorsSize = kInputsSize + kOutputsSize;

// Speicalized Kernel Runner for running test for the Filter Bank Spectral
// Subtract
//  OP .
class FilterBankSpectralSubtractKernelRunner {
 public:
  explicit FilterBankSpectralSubtractKernelRunner(int* input_dims_data,
                                                  const uint32_t* input_data,
                                                  int* output_dims_data,
                                                  uint32_t* output_data1,
                                                  uint32_t* output_data2)
      : inputs_array_(IntArrayFromInts(inputs_array_data_)),
        outputs_array_(IntArrayFromInts(outputs_array_data_)),
        kernel_runner_(*registration_, tensors_, kTensorsSize, inputs_array_,
                       outputs_array_, nullptr) {
    tensors_[0] = anet_runtime::testing::CreateTensor(
        input_data, anet_runtime::testing::IntArrayFromInts(input_dims_data));

    tensors_[1] = anet_runtime::testing::CreateTensor(
        output_data1, anet_runtime::testing::IntArrayFromInts(output_dims_data));

    tensors_[2] = anet_runtime::testing::CreateTensor(
        output_data2, anet_runtime::testing::IntArrayFromInts(output_dims_data));
  }

  anet_runtime::micro::KernelRunner& kernel_runner() { return kernel_runner_; }

 private:
  int inputs_array_data_[kInputsSize + 1] = {1, 0};
  int outputs_array_data_[kOutputsSize + 1] = {2, 1, 2};
  AnetRuntimeTensor tensors_[kTensorsSize] = {};
  AnetRuntimeIntArray* inputs_array_ = nullptr;
  AnetRuntimeIntArray* outputs_array_ = nullptr;
  ANET_MICRO_RUNTIMERegistration* registration_ =
      anet_runtime::anet_micro_runtime_signal::Register_FILTER_BANK_SPECTRAL_SUBTRACTION();
  anet_runtime::micro::KernelRunner kernel_runner_;
};

AnetRuntimeStatus TestFilterBankSpectralSubtractionInvoke(
    int* output_dims_data, const uint32_t* golden1, const uint32_t* golden2,
    uint32_t* output1_data, uint32_t* output2_data,
    anet_runtime::micro::KernelRunner& kernel_runner) {
  AnetRuntimeIntArray* output_dims = IntArrayFromInts(output_dims_data);
  const int output_len = ElementCount(*output_dims);

  ANET_RUNTIME_ENSURE_STATUS(kernel_runner.Invoke());

  for (int i = 0; i < output_len; ++i) {
    EXPECT_EQ(golden1[i], output1_data[i]);
    EXPECT_EQ(golden2[i], output2_data[i]);
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus TestFilterBankSpectralSubtraction(
    int* input_dims_data, const uint32_t* input_data, int* output_dims_data,
    const uint32_t* golden1, const uint32_t* golden2,
    const uint8_t* flexbuffers_data, const int flexbuffers_data_len,
    uint32_t* output1_data, uint32_t* output2_data) {
  FilterBankSpectralSubtractKernelRunner filter_bank_spectral_subtract_runner(
      input_dims_data, input_data, output_dims_data, output1_data,
      output2_data);

  // AnetRuntime uses a char* for the raw bytes whereas flexbuffers use an unsigned
  // char*. This small discrepancy results in compiler warnings unless we
  // reinterpret_cast right before passing in the flexbuffer bytes to the
  // KernelRunner.
  ANET_RUNTIME_ENSURE_STATUS(
      filter_bank_spectral_subtract_runner.kernel_runner().InitAndPrepare(
          reinterpret_cast<const char*>(flexbuffers_data),
          flexbuffers_data_len));

  ANET_RUNTIME_ENSURE_STATUS(TestFilterBankSpectralSubtractionInvoke(
      output_dims_data, golden1, golden2, output1_data, output2_data,
      filter_bank_spectral_subtract_runner.kernel_runner()));

  return kAnetRuntimeOk;
}

AnetRuntimeStatus TestFilterBankSpectralSubtractionReset(
    int* input_dims_data, const uint32_t* input_data, int* output_dims_data,
    const uint32_t* golden1, const uint32_t* golden2,
    const uint8_t* flexbuffers_data, const int flexbuffers_data_len,
    uint32_t* output1_data, uint32_t* output2_data) {
  FilterBankSpectralSubtractKernelRunner filter_bank_spectral_subtract_runner(
      input_dims_data, input_data, output_dims_data, output1_data,
      output2_data);

  // AnetRuntime uses a char* for the raw bytes whereas flexbuffers use an unsigned
  // char*. This small discrepancy results in compiler warnings unless we
  // reinterpret_cast right before passing in the flexbuffer bytes to the
  // KernelRunner.
  ANET_RUNTIME_ENSURE_STATUS(
      filter_bank_spectral_subtract_runner.kernel_runner().InitAndPrepare(
          reinterpret_cast<const char*>(flexbuffers_data),
          flexbuffers_data_len));

  ANET_RUNTIME_ENSURE_STATUS(TestFilterBankSpectralSubtractionInvoke(
      output_dims_data, golden1, golden2, output1_data, output2_data,
      filter_bank_spectral_subtract_runner.kernel_runner()));
  filter_bank_spectral_subtract_runner.kernel_runner().Reset();
  ANET_RUNTIME_ENSURE_STATUS(TestFilterBankSpectralSubtractionInvoke(
      output_dims_data, golden1, golden2, output1_data, output2_data,
      filter_bank_spectral_subtract_runner.kernel_runner()));

  return kAnetRuntimeOk;
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(FilterBankSpectralSubtractionTest,
     FilterBankSpectralSubtractionTest32Channel) {
  int input_shape[] = {1, 32};
  int output_shape[] = {1, 32};

  const uint32_t input[] = {322, 308, 210, 212, 181, 251, 403, 259, 65,  48, 76,
                            48,  50,  46,  53,  52,  112, 191, 136, 59,  70, 51,
                            39,  64,  33,  44,  41,  49,  74,  107, 262, 479};
  const uint32_t golden1[] = {310, 296, 202, 204, 174, 241, 387, 249,
                              63,  47,  73,  47,  49,  45,  51,  50,
                              108, 184, 131, 57,  68,  49,  38,  62,
                              32,  43,  40,  48,  72,  103, 252, 460};
  const uint32_t golden2[] = {12, 12, 8, 8, 7, 10, 16, 10, 2,  1, 3,
                              1,  1,  1, 2, 2, 4,  7,  5,  2,  2, 2,
                              1,  2,  1, 1, 1, 1,  2,  4,  10, 19};
  uint32_t output1[32];
  uint32_t output2[32];
  EXPECT_EQ(kAnetRuntimeOk,
            anet_runtime::testing::TestFilterBankSpectralSubtraction(
                input_shape, input, output_shape, golden1, golden2,
                g_gen_data_filter_bank_spectral_subtraction_32_channel,
                g_gen_data_size_filter_bank_spectral_subtraction_32_channel,
                output1, output2));
}

TEST(FilterBankSpectralSubtractionTest,
     FilterBankSpectralSubtractionTest16Channel) {
  int input_shape[] = {1, 16};
  int output_shape[] = {1, 16};

  const uint32_t input[] = {393, 213, 408, 1,   361, 385, 386, 326,
                            170, 368, 368, 305, 152, 322, 213, 319};
  const uint32_t golden1[] = {378, 205, 392, 1,   347, 370, 371, 313,
                              164, 354, 354, 293, 146, 310, 205, 307};
  const uint32_t golden2[] = {15, 8,  16, 0,  14, 15, 15, 13,
                              6,  14, 14, 12, 6,  12, 8,  12};
  uint32_t output1[32];
  uint32_t output2[32];
  EXPECT_EQ(kAnetRuntimeOk,
            anet_runtime::testing::TestFilterBankSpectralSubtraction(
                input_shape, input, output_shape, golden1, golden2,
                g_gen_data_filter_bank_spectral_subtraction_16_channel,
                g_gen_data_size_filter_bank_spectral_subtraction_16_channel,
                output1, output2));
}

TEST(FilterBankSpectralSubtractionTest,
     FilterBankSpectralSubtractionTest32ChannelReset) {
  int input_shape[] = {1, 32};
  int output_shape[] = {1, 32};

  const uint32_t input[] = {322, 308, 210, 212, 181, 251, 403, 259, 65,  48, 76,
                            48,  50,  46,  53,  52,  112, 191, 136, 59,  70, 51,
                            39,  64,  33,  44,  41,  49,  74,  107, 262, 479};
  const uint32_t golden1[] = {310, 296, 202, 204, 174, 241, 387, 249,
                              63,  47,  73,  47,  49,  45,  51,  50,
                              108, 184, 131, 57,  68,  49,  38,  62,
                              32,  43,  40,  48,  72,  103, 252, 460};
  const uint32_t golden2[] = {12, 12, 8, 8, 7, 10, 16, 10, 2,  1, 3,
                              1,  1,  1, 2, 2, 4,  7,  5,  2,  2, 2,
                              1,  2,  1, 1, 1, 1,  2,  4,  10, 19};

  uint32_t output1[32];
  uint32_t output2[32];
  EXPECT_EQ(kAnetRuntimeOk,
            anet_runtime::testing::TestFilterBankSpectralSubtractionReset(
                input_shape, input, output_shape, golden1, golden2,
                g_gen_data_filter_bank_spectral_subtraction_32_channel,
                g_gen_data_size_filter_bank_spectral_subtraction_32_channel,
                output1, output2));
}

TEST(FilterBankSpectralSubtractionTest,
     FilterBankSpectralSubtractionTest16ChannelReset) {
  int input_shape[] = {1, 16};
  int output_shape[] = {1, 16};

  const uint32_t input[] = {393, 213, 408, 1,   361, 385, 386, 326,
                            170, 368, 368, 305, 152, 322, 213, 319};
  const uint32_t golden1[] = {378, 205, 392, 1,   347, 370, 371, 313,
                              164, 354, 354, 293, 146, 310, 205, 307};
  const uint32_t golden2[] = {15, 8,  16, 0,  14, 15, 15, 13,
                              6,  14, 14, 12, 6,  12, 8,  12};
  uint32_t output1[32];
  uint32_t output2[32];
  EXPECT_EQ(kAnetRuntimeOk,
            anet_runtime::testing::TestFilterBankSpectralSubtractionReset(
                input_shape, input, output_shape, golden1, golden2,
                g_gen_data_filter_bank_spectral_subtraction_16_channel,
                g_gen_data_size_filter_bank_spectral_subtraction_16_channel,
                output1, output2));
}

ANET_RUNTIME_MICRO_TESTS_MAIN
