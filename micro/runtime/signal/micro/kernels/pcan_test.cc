#include "signal/micro/kernels/pcan_flexbuffers_generated_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace anet_micro_runtime_signal {
namespace {

AnetRuntimeStatus TestPCAN(const unsigned char* init_data, int init_data_size,
                      int* input_dims_data, const uint32_t* input_data,
                      int* noise_estimate_dims_data,
                      const uint32_t* noise_estimate_data,
                      int* gain_lut_dims_data, const int16_t* gain_lut_data,
                      int* output_dims_data, const uint32_t* golden,
                      uint32_t* output_data) {
  AnetRuntimeIntArray* input_dims =
      ::anet_runtime::testing::IntArrayFromInts(input_dims_data);
  AnetRuntimeIntArray* noise_estimate_dims =
      ::anet_runtime::testing::IntArrayFromInts(noise_estimate_dims_data);
  AnetRuntimeIntArray* gain_lut_dims =
      ::anet_runtime::testing::IntArrayFromInts(gain_lut_dims_data);
  AnetRuntimeIntArray* output_dims =
      ::anet_runtime::testing::IntArrayFromInts(output_dims_data);
  const int output_len = ElementCount(*output_dims);
  constexpr int kInputsSize = 3;
  constexpr int kOutputsSize = 1;
  constexpr int kTensorsSize = kInputsSize + kOutputsSize;
  AnetRuntimeTensor tensors[kTensorsSize] = {
      anet_runtime::testing::CreateTensor(input_data, input_dims),
      anet_runtime::testing::CreateTensor(noise_estimate_data, noise_estimate_dims),
      anet_runtime::testing::CreateTensor(gain_lut_data, gain_lut_dims),
      anet_runtime::testing::CreateTensor(output_data, output_dims),
  };
  int inputs_array_data[] = {3, 0, 1, 2};
  AnetRuntimeIntArray* inputs_array =
      ::anet_runtime::testing::IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {1, 3};
  AnetRuntimeIntArray* outputs_array =
      ::anet_runtime::testing::IntArrayFromInts(outputs_array_data);

  const ANET_MICRO_RUNTIMERegistration* registration = anet_runtime::anet_micro_runtime_signal::Register_PCAN();
  micro::KernelRunner runner(*registration, tensors, kTensorsSize, inputs_array,
                             outputs_array,
                             /*builtin_data=*/nullptr);

  // AnetRuntime uses a char* for the raw bytes whereas flexbuffers use an unsigned
  // char*. This small discrepancy results in compiler warnings unless we
  // reinterpret_cast right before passing in the flexbuffer bytes to the
  // KernelRunner.
  AnetRuntimeStatus status = runner.InitAndPrepare(
      reinterpret_cast<const char*>(init_data), init_data_size);
  if (status != kAnetRuntimeOk) {
    return status;
  }
  status = runner.Invoke();
  if (status != kAnetRuntimeOk) {
    return status;
  }
  for (int i = 0; i < output_len; ++i) {
    EXPECT_EQ(golden[i], output_data[i]);
  }
  return kAnetRuntimeOk;
}

}  // namespace
}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime

TEST(PcanTest, Mix1Ref1Case) {
  int input_shape[] = {1, 40};
  int noise_estimate_shape[] = {1, 40};
  int gain_lut_shape[] = {1, 125};
  int output_shape[] = {1, 40};
  const uint32_t input[] = {286, 298, 305, 291, 290, 279, 273, 257, 250, 240,
                            240, 233, 234, 230, 221, 205, 183, 159, 156, 188,
                            239, 298, 345, 374, 380, 369, 359, 364, 372, 354,
                            302, 243, 194, 135, 64,  72,  171, 245, 277, 304};
  const uint32_t noise_estimate[] = {
      7310, 18308, 7796, 17878, 7413, 17141, 6978, 15789, 6390, 14745,
      6135, 14314, 5981, 14130, 5649, 12594, 4677, 9768,  3987, 11550,
      6109, 18308, 8819, 22977, 9713, 22670, 9176, 22363, 9509, 21748,
      7719, 14929, 4959, 8294,  1636, 4423,  4371, 15052, 7080, 18677};

  const int16_t gain_lut[] = {
      32636, 32633,  32630, -6,     0,     -21589, 32624, -12,    0,     -21589,
      32612, -23,    -2,    -21589, 32587, -48,    0,     -21589, 32539, -96,
      0,     -21589, 32443, -190,   0,     -21589, 32253, -378,   4,     -21589,
      31879, -739,   18,    -21589, 31158, -1409,  62,    -21589, 29811, -2567,
      202,   -21589, 27446, -4301,  562,   -21589, 23707, -6265,  1230,  -21589,
      18672, -7458,  1952,  -21589, 13166, -7030,  2212,  -21589, 8348,  -5342,
      1868,  -21589, 4874,  -3459,  1282,  -21589, 2697,  -2025,  774,   -21589,
      1446,  -1120,  436,   -21589, 762,   -596,   232,   -21589, 398,   -313,
      122,   -21589, 207,   -164,   64,    -21589, 107,   -85,    34,    -21589,
      56,    -45,    18,    -21589, 29,    -22,    8,     -21589, 15,    -13,
      6,     -21589, 8,     -8,     4,     -21589, 4,     -2,     0,     -21589,
      2,     -3,     2,     -21589, 1,     0,      0,     -21589, 1,     -3,
      2,     -21589, 0,     0,      0};

  uint32_t output[40];
  const uint32_t golden[] = {1301, 836, 1354, 827, 1312, 811, 1263, 779,
                             1192, 753, 1160, 743, 1140, 738, 1096, 698,
                             956,  607, 845,  667, 1157, 836, 1461, 912,
                             1546, 908, 1496, 904, 1527, 895, 1346, 758,
                             999,  548, 378,  344, 908,  761, 1274, 843};
  memset(output, 0, sizeof(output));
  EXPECT_EQ(kAnetRuntimeOk,
            anet_runtime::anet_micro_runtime_signal::TestPCAN(
                g_gen_data_snr_shift_6_test, g_gen_data_size_snr_shift_6_test,
                input_shape, input, noise_estimate_shape, noise_estimate,
                gain_lut_shape, gain_lut, output_shape, golden, output));
}

ANET_RUNTIME_MICRO_TESTS_MAIN
