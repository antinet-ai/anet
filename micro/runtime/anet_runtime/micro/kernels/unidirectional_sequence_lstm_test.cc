#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/portable_tensor_utils.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/kernels/lstm_shared.h"
#include "anet_runtime/micro/kernels/micro_ops.h"
#include "anet_runtime/micro/kernels/testdata/lstm_test_data.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

constexpr int kLstmMaxNumInputOutputTensors = 24 + 1;

// Set weights and biases to be const-tensors
void SetConstTensors(AnetRuntimeTensor* tensors) {
  for (size_t i = 1; i < 9; i++) {
    // weights
    tensors[i].allocation_type = kAnetRuntimeMmapRo;
  }
  for (size_t i = 12; i < 16; i++) {
    // biases
    tensors[i].allocation_type = kAnetRuntimeMmapRo;
  }
}

// Validate the output result array with golden values
template <typename T>
void ValidateResultGoldens(const T* golden, const T* output_data,
                           const int output_len, const float tolerance) {
  for (int i = 0; i < output_len; ++i) {
    EXPECT_NEAR(golden[i], output_data[i], tolerance);
  }
}

template <typename ActivationType, typename WeightType, typename BiasType,
          typename CellType, int batch_size, int time_steps,
          int input_dimension, int state_dimension>
void TestUnidirectionalLSTMInteger(
    const LstmEvalCheckData<
        batch_size * time_steps * input_dimension, batch_size * state_dimension,
        batch_size * state_dimension * time_steps>& eval_check_data,
    const float hidden_state_tolerance, const float cell_state_tolerance,
    LstmNodeContent<ActivationType, WeightType, BiasType, CellType, batch_size,
                    time_steps, input_dimension, state_dimension>&
        node_contents) {
  SetConstTensors(node_contents.GetTensors());
  const ANET_MICRO_RUNTIMERegistration registration = Register_UNIDIRECTIONAL_SEQUENCE_LSTM();
  auto buildin_data = node_contents.BuiltinData();
  micro::KernelRunner runner(
      registration, node_contents.GetTensors(), kLstmMaxNumInputOutputTensors,
      node_contents.KernelInputs(), node_contents.KernelOutputs(),
      reinterpret_cast<void*>(&buildin_data));
  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());

  const auto& quantization_settings = node_contents.QuantizationSettings();

// CMSIS-NN does not use the hidden state and cell state tensors so these tests
// fail.
#if !defined(CMSIS_NN)
  float dequantized_hidden_state[batch_size * state_dimension] = {};
  Dequantize(node_contents.GetHiddenStateData(), batch_size * state_dimension,
             quantization_settings.hidden_state.scale,
             quantization_settings.hidden_state.zero_point,
             dequantized_hidden_state);

  ValidateResultGoldens(eval_check_data.expected_hidden_state,
                        dequantized_hidden_state, batch_size * state_dimension,
                        hidden_state_tolerance);

  float dequantized_cell_state[batch_size * state_dimension] = {};
  Dequantize(node_contents.GetCellStateData(), batch_size * state_dimension,
             quantization_settings.cell_state.scale,
             quantization_settings.cell_state.zero_point,
             dequantized_cell_state);
  ValidateResultGoldens(eval_check_data.expected_cell_state,
                        dequantized_cell_state, batch_size * state_dimension,
                        cell_state_tolerance);
#endif

  float dequantized_output[batch_size * state_dimension * time_steps] = {};
  Dequantize(node_contents.GetOutputData(),
             batch_size * state_dimension * time_steps,
             quantization_settings.output.scale,
             quantization_settings.output.zero_point, dequantized_output);
  ValidateResultGoldens(eval_check_data.expected_output, dequantized_output,
                        batch_size * state_dimension, hidden_state_tolerance);
}

template <int batch_size, int time_steps, int input_dimension,
          int state_dimension>
void TestUnidirectionalLSTMFloat(
    const LstmEvalCheckData<
        batch_size * time_steps * input_dimension, batch_size * state_dimension,
        batch_size * state_dimension * time_steps>& eval_check_data,
    const float hidden_state_tolerance, const float cell_state_tolerance,
    LstmNodeContent<float, float, float, float, batch_size, time_steps,
                    input_dimension, state_dimension>& node_contents) {
  SetConstTensors(node_contents.GetTensors());
  const ANET_MICRO_RUNTIMERegistration registration = Register_UNIDIRECTIONAL_SEQUENCE_LSTM();
  auto buildin_data = node_contents.BuiltinData();
  micro::KernelRunner runner(
      registration, node_contents.GetTensors(), kLstmMaxNumInputOutputTensors,
      node_contents.KernelInputs(), node_contents.KernelOutputs(),
      reinterpret_cast<void*>(&buildin_data));
  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());

  ValidateResultGoldens(eval_check_data.expected_hidden_state,
                        node_contents.GetHiddenStateData(),
                        batch_size * state_dimension, hidden_state_tolerance);
  ValidateResultGoldens(eval_check_data.expected_cell_state,
                        node_contents.GetCellStateData(),
                        batch_size * state_dimension, cell_state_tolerance);
  ValidateResultGoldens(eval_check_data.expected_output,
                        node_contents.GetOutputData(),
                        batch_size * state_dimension, hidden_state_tolerance);
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

// TODO(b/230666079) enable below tests for xtensa when the xtensa
// kernel is reconciled with reference kernel
TEST(UnidirectionalSequenceLstmTest, TestUnidirectionalLSTMFloat) {
  const anet_runtime::testing::LstmEvalCheckData<12, 4, 12> kernel_eval_data =
      anet_runtime::testing::Get2X2LstmEvalCheckData();
  anet_runtime::testing::LstmNodeContent<float, float, float, float, 2, 3, 2, 2>
      float_node_contents = anet_runtime::testing::Create2x3x2X2FloatNodeContents(
          kernel_eval_data.input_data, kernel_eval_data.hidden_state);

  const float tolerance = 1e-6;
  anet_runtime::testing::TestUnidirectionalLSTMFloat(kernel_eval_data, tolerance,
                                               tolerance, float_node_contents);
}

TEST(UnidirectionalSequenceLstmTest, TestUnidirectionalLSTMInt8) {
  const anet_runtime::testing::LstmEvalCheckData<12, 4, 12> kernel_eval_data =
      anet_runtime::testing::Get2X2LstmEvalCheckData();
  anet_runtime::testing::LstmNodeContent<int8_t, int8_t, int32_t, int16_t, 2, 3, 2, 2>
      int8_node_contents = anet_runtime::testing::Create2x3x2X2Int8NodeContents(
          kernel_eval_data.input_data, kernel_eval_data.hidden_state);

  const float hidden_state_tolerance = 1e-2;
  // cell state degrade due to integer overflow
  const float cell_state_tolerance = 1e-2;
  anet_runtime::testing::TestUnidirectionalLSTMInteger(
      kernel_eval_data, hidden_state_tolerance, cell_state_tolerance,
      int8_node_contents);
}

TEST(UnidirectionalSequenceLstmTest, TestUnidirectionalLSTMInt16) {
  const anet_runtime::testing::LstmEvalCheckData<12, 4, 12> kernel_eval_data =
      anet_runtime::testing::Get2X2LstmEvalCheckData();
  anet_runtime::testing::LstmNodeContent<int16_t, int8_t, int64_t, int16_t, 2, 3, 2,
                                   2>
      int16_node_contents = anet_runtime::testing::Create2x3x2X2Int16NodeContents(
          kernel_eval_data.input_data, kernel_eval_data.hidden_state);

  const float hidden_state_tolerance = 1e-3;  // actually very close to 1e-4
  // cell state degrade due to integer overflow
  const float cell_state_tolerance = 1e-2;
  anet_runtime::testing::TestUnidirectionalLSTMInteger(
      kernel_eval_data, hidden_state_tolerance, cell_state_tolerance,
      int16_node_contents);
}
ANET_RUNTIME_MICRO_TESTS_MAIN
