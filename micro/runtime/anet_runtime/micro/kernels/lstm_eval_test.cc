#include "anet_runtime/micro/kernels/lstm_eval_test.h"

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <utility>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/lstm_eval.h"
#include "anet_runtime/micro/kernels/lstm_shared.h"
#include "anet_runtime/micro/kernels/testdata/lstm_test_data.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

// TODO(b/230666079) enable below tests for xtensa when the xtensa
// kernel is reconciled with reference kernel
namespace anet_runtime {
namespace testing {
#if !defined(XTENSA)
namespace {
// Test Settings
constexpr float kTestFloatTolerance = 1e-6f;
}  // namespace
#endif  // !defined(XTENSA)

// TODO(b/230666079) enable below tests for xtensa when the xtensa
// kernel is reconciled with reference kernel
#if !defined(XTENSA)
TEST(LstmEvalTest, CheckGateOutputFloat) {
  const anet_runtime::testing::GateOutputCheckData<4, 4> gate_output_data =
      anet_runtime::testing::Get2X2GateOutputCheckData();
  anet_runtime::testing::LstmNodeContent<float, float, float, float, 2, 3, 2, 2>
      float_node_contents = anet_runtime::testing::Create2x3x2X2FloatNodeContents(
          gate_output_data.input_data, gate_output_data.hidden_state,
          gate_output_data.cell_state);

  // Forget gate
  anet_runtime::testing::TestCalculateLstmGateFloat<2, 2>(
      float_node_contents.GetEvalTensor(kLstmInputTensor),
      float_node_contents.GetEvalTensor(kLstmInputToForgetWeightsTensor),
      float_node_contents.GetEvalTensor(kLstmForgetGateBiasTensor),
      // Recurrent FC
      float_node_contents.HiddenStateEvalTensor(),
      float_node_contents.GetEvalTensor(kLstmRecurrentToForgetWeightsTensor),
      nullptr,  // bias fused to activation FC,
      // Result comparison
      kAnetRuntimeActSigmoid, gate_output_data.expected_forget_gate_output,
      kTestFloatTolerance);

  // Input gate
  anet_runtime::testing::TestCalculateLstmGateFloat<2, 2>(
      float_node_contents.GetEvalTensor(kLstmInputTensor),
      float_node_contents.GetEvalTensor(kLstmInputToInputWeightsTensor),
      float_node_contents.GetEvalTensor(kLstmInputGateBiasTensor),
      // Recurrent FC
      float_node_contents.HiddenStateEvalTensor(),
      float_node_contents.GetEvalTensor(kLstmRecurrentToInputWeightsTensor),
      nullptr,  // bias fused to activation FC,
      // Result comparison
      kAnetRuntimeActSigmoid, gate_output_data.expected_input_gate_output,
      kTestFloatTolerance);

  // Output gate
  anet_runtime::testing::TestCalculateLstmGateFloat<2, 2>(
      float_node_contents.GetEvalTensor(kLstmInputTensor),
      float_node_contents.GetEvalTensor(kLstmInputToOutputWeightsTensor),
      float_node_contents.GetEvalTensor(kLstmOutputGateBiasTensor),
      // Recurrent FC
      float_node_contents.HiddenStateEvalTensor(),
      float_node_contents.GetEvalTensor(kLstmRecurrentToOutputWeightsTensor),
      nullptr,  // bias fused to activation FC,
      // Result comparison
      kAnetRuntimeActSigmoid, gate_output_data.expected_output_gate_output,
      kTestFloatTolerance);

  // Cell gate
  anet_runtime::testing::TestCalculateLstmGateFloat<2, 2>(
      float_node_contents.GetEvalTensor(kLstmInputTensor),
      float_node_contents.GetEvalTensor(kLstmInputToCellWeightsTensor),
      float_node_contents.GetEvalTensor(kLstmCellGateBiasTensor),
      // Recurrent FC
      float_node_contents.HiddenStateEvalTensor(),
      float_node_contents.GetEvalTensor(kLstmRecurrentToCellWeightsTensor),
      nullptr,  // bias fused to activation FC,
      // Result comparison
      float_node_contents.BuiltinData().activation,
      gate_output_data.expected_cell_gate_output, kTestFloatTolerance);
}

TEST(LstmEvalTest, CheckGateOutputInt8) {
  const anet_runtime::testing::GateOutputCheckData<4, 4> gate_output_data =
      anet_runtime::testing::Get2X2GateOutputCheckData();
  anet_runtime::testing::LstmNodeContent<int8_t, int8_t, int32_t, int16_t, 2, 3, 2, 2>
      int8_node_contents = anet_runtime::testing::Create2x3x2X2Int8NodeContents(
          gate_output_data.input_data, gate_output_data.hidden_state,
          gate_output_data.cell_state);

  // Forget gate
  // Quantization performs badly here due to integer overflow!!!
  float tolerance = 1e-1f;
  anet_runtime::testing::TestCalculateLstmGateInteger<int8_t, int8_t, int32_t,
                                                int16_t, 2, 2>(
      int8_node_contents.GetEvalTensor(kLstmInputTensor),
      int8_node_contents.GetEvalTensor(kLstmInputToForgetWeightsTensor),
      int8_node_contents.GetEvalTensor(kLstmForgetGateBiasTensor),
      // Recurrent FC
      int8_node_contents.HiddenStateEvalTensor(),
      int8_node_contents.GetEvalTensor(kLstmRecurrentToForgetWeightsTensor),
      nullptr,  // bias fused to activation FC,
      // Quantization settings
      int8_node_contents.QuantizationSettings(),
      int8_node_contents.QuantizationSettings().forget_gate,
      // Result comparison
      kAnetRuntimeActSigmoid, gate_output_data.expected_forget_gate_output,
      tolerance);

  // Input gate
  // Quantization performs badly here due to integer overflow!!!
  tolerance = 1e-1f;
  anet_runtime::testing::TestCalculateLstmGateInteger<int8_t, int8_t, int32_t,
                                                int16_t, 2, 2>(
      int8_node_contents.GetEvalTensor(kLstmInputTensor),
      int8_node_contents.GetEvalTensor(kLstmInputToInputWeightsTensor),
      int8_node_contents.GetEvalTensor(kLstmInputGateBiasTensor),
      // Recurrent FC
      int8_node_contents.HiddenStateEvalTensor(),
      int8_node_contents.GetEvalTensor(kLstmRecurrentToInputWeightsTensor),
      nullptr,  // bias fused to activation FC,
      // Quantization settings
      int8_node_contents.QuantizationSettings(),
      int8_node_contents.QuantizationSettings().input_gate,
      // Result comparison
      kAnetRuntimeActSigmoid, gate_output_data.expected_input_gate_output,
      tolerance);

  // Output gate
  tolerance = 1e-2f;
  anet_runtime::testing::TestCalculateLstmGateInteger<int8_t, int8_t, int32_t,
                                                int16_t, 2, 2>(
      int8_node_contents.GetEvalTensor(kLstmInputTensor),
      int8_node_contents.GetEvalTensor(kLstmInputToOutputWeightsTensor),
      int8_node_contents.GetEvalTensor(kLstmOutputGateBiasTensor),
      // Recurrent FC
      int8_node_contents.HiddenStateEvalTensor(),
      int8_node_contents.GetEvalTensor(kLstmRecurrentToOutputWeightsTensor),
      nullptr,  // bias fused to activation FC,
      // Quantization settings
      int8_node_contents.QuantizationSettings(),
      int8_node_contents.QuantizationSettings().output_gate,
      // Result comparison
      kAnetRuntimeActSigmoid, gate_output_data.expected_output_gate_output,
      tolerance);

  // Cell gate
  tolerance = 1e-2f;
  anet_runtime::testing::TestCalculateLstmGateInteger<int8_t, int8_t, int32_t,
                                                int16_t, 2, 2>(
      int8_node_contents.GetEvalTensor(kLstmInputTensor),
      int8_node_contents.GetEvalTensor(kLstmInputToCellWeightsTensor),
      int8_node_contents.GetEvalTensor(kLstmCellGateBiasTensor),
      // Recurrent FC
      int8_node_contents.HiddenStateEvalTensor(),
      int8_node_contents.GetEvalTensor(kLstmRecurrentToCellWeightsTensor),
      nullptr,  // bias fused to activation FC,
      // Quantization settings
      int8_node_contents.QuantizationSettings(),
      int8_node_contents.QuantizationSettings().cell_gate,
      // Result comparison
      int8_node_contents.BuiltinData().activation,
      gate_output_data.expected_cell_gate_output, tolerance);
}

TEST(LstmEvalTest, CheckGateOutputInt16) {
  const anet_runtime::testing::GateOutputCheckData<4, 4> gate_output_data =
      anet_runtime::testing::Get2X2GateOutputCheckData();
  anet_runtime::testing::LstmNodeContent<int16_t, int8_t, int64_t, int16_t, 2, 3, 2,
                                   2>
      int16_node_contents = anet_runtime::testing::Create2x3x2X2Int16NodeContents(
          gate_output_data.input_data, gate_output_data.hidden_state,
          gate_output_data.cell_state);

  // Forget gate
  // Quantization performs badly here due to integer overflow (from batch2)!!!
  float tolerance = 1e-1f;
  anet_runtime::testing::TestCalculateLstmGateInteger<int16_t, int8_t, int64_t,
                                                int16_t, 2, 2>(
      int16_node_contents.GetEvalTensor(kLstmInputTensor),
      int16_node_contents.GetEvalTensor(kLstmInputToForgetWeightsTensor),
      int16_node_contents.GetEvalTensor(kLstmForgetGateBiasTensor),
      // Recurrent FC
      int16_node_contents.HiddenStateEvalTensor(),
      int16_node_contents.GetEvalTensor(kLstmRecurrentToForgetWeightsTensor),
      nullptr,  // bias fused to activation FC,
      // Quantization settings
      int16_node_contents.QuantizationSettings(),
      int16_node_contents.QuantizationSettings().forget_gate,
      // Result comparison
      kAnetRuntimeActSigmoid, gate_output_data.expected_forget_gate_output,
      tolerance);

  // Input gate
  // Quantization performs badly here due to integer overflow (from batch2)!!!
  tolerance = 1e-1f;
  anet_runtime::testing::TestCalculateLstmGateInteger<int16_t, int8_t, int64_t,
                                                int16_t, 2, 2>(
      int16_node_contents.GetEvalTensor(kLstmInputTensor),
      int16_node_contents.GetEvalTensor(kLstmInputToInputWeightsTensor),
      int16_node_contents.GetEvalTensor(kLstmInputGateBiasTensor),
      // Recurrent FC
      int16_node_contents.HiddenStateEvalTensor(),
      int16_node_contents.GetEvalTensor(kLstmRecurrentToInputWeightsTensor),
      nullptr,  // bias fused to activation FC,
      // Quantization settings
      int16_node_contents.QuantizationSettings(),
      int16_node_contents.QuantizationSettings().input_gate,
      // Result comparison
      kAnetRuntimeActSigmoid, gate_output_data.expected_input_gate_output,
      tolerance);

  // Output gate
  // Quantization scale (theoretical lowest range) is at range 1e-5
  tolerance = 1e-4f;
  anet_runtime::testing::TestCalculateLstmGateInteger<int16_t, int8_t, int64_t,
                                                int16_t, 2, 2>(
      int16_node_contents.GetEvalTensor(kLstmInputTensor),
      int16_node_contents.GetEvalTensor(kLstmInputToOutputWeightsTensor),
      int16_node_contents.GetEvalTensor(kLstmOutputGateBiasTensor),
      // Recurrent FC
      int16_node_contents.HiddenStateEvalTensor(),
      int16_node_contents.GetEvalTensor(kLstmRecurrentToOutputWeightsTensor),
      nullptr,  // bias fused to activation FC,
      // Quantization settings
      int16_node_contents.QuantizationSettings(),
      int16_node_contents.QuantizationSettings().output_gate,
      // Result comparison
      kAnetRuntimeActSigmoid, gate_output_data.expected_output_gate_output,
      tolerance);

  // Cell gate
  tolerance = 1e-4f;
  anet_runtime::testing::TestCalculateLstmGateInteger<int16_t, int8_t, int64_t,
                                                int16_t, 2, 2>(
      int16_node_contents.GetEvalTensor(kLstmInputTensor),
      int16_node_contents.GetEvalTensor(kLstmInputToCellWeightsTensor),
      int16_node_contents.GetEvalTensor(kLstmCellGateBiasTensor),
      // Recurrent FC
      int16_node_contents.HiddenStateEvalTensor(),
      int16_node_contents.GetEvalTensor(kLstmRecurrentToCellWeightsTensor),
      nullptr,  // bias fused to activation FC,
      // Quantization settings
      int16_node_contents.QuantizationSettings(),
      int16_node_contents.QuantizationSettings().cell_gate,
      // Result comparison
      int16_node_contents.BuiltinData().activation,
      gate_output_data.expected_cell_gate_output, tolerance);
}

TEST(LstmEvalTest, CheckCellStateUpdateFloat) {
  const anet_runtime::testing::GateOutputCheckData<4, 4> gate_output_data =
      anet_runtime::testing::Get2X2GateOutputCheckData();
  anet_runtime::testing::LstmNodeContent<float, float, float, float, 2, 3, 2, 2>
      float_node_contents = anet_runtime::testing::Create2x3x2X2FloatNodeContents(
          gate_output_data.input_data, gate_output_data.hidden_state,
          gate_output_data.cell_state);

  anet_runtime::testing::TestUpdateLstmCellFloat(
      gate_output_data, float_node_contents, kTestFloatTolerance);
}

TEST(LstmEvalTest, CheckCellStateUpdateInt8) {
  const anet_runtime::testing::GateOutputCheckData<4, 4> gate_output_data =
      anet_runtime::testing::Get2X2GateOutputCheckData();
  anet_runtime::testing::LstmNodeContent<int8_t, int8_t, int32_t, int16_t, 2, 3, 2, 2>
      int8_node_contents = anet_runtime::testing::Create2x3x2X2Int8NodeContents(
          gate_output_data.input_data, gate_output_data.hidden_state,
          gate_output_data.cell_state);

  // Very high precision. The error is introduced by the
  // quantization error of the clip value (~1e-5), but cannot actually reach
  // the precision due to integer overflow of the elements
  const float tolerance = 1e-3f;
  anet_runtime::testing::TestUpdateLstmCellInteger(gate_output_data,
                                             int8_node_contents, tolerance);
}

TEST(LstmEvalTest, CheckCellStateUpdateInt16) {
  const anet_runtime::testing::GateOutputCheckData<4, 4> gate_output_data =
      anet_runtime::testing::Get2X2GateOutputCheckData();
  anet_runtime::testing::LstmNodeContent<int16_t, int8_t, int64_t, int16_t, 2, 3, 2,
                                   2>
      int16_node_contents = anet_runtime::testing::Create2x3x2X2Int16NodeContents(
          gate_output_data.input_data, gate_output_data.hidden_state,
          gate_output_data.cell_state);
  // Very high precision. The error is introduced by the
  // quantization error of the clip value (~1e-5), but cannot actually reach
  // the precision due to integer overflow of the elements
  const float tolerance = 1e-3f;
  anet_runtime::testing::TestUpdateLstmCellInteger(gate_output_data,
                                             int16_node_contents, tolerance);
}

TEST(LstmEvalTest, CheckHiddenStateUpdateFloat) {
  const anet_runtime::testing::GateOutputCheckData<4, 4> gate_output_data =
      anet_runtime::testing::Get2X2GateOutputCheckData();
  anet_runtime::testing::LstmNodeContent<float, float, float, float, 2, 3, 2, 2>
      float_node_contents = anet_runtime::testing::Create2x3x2X2FloatNodeContents(
          gate_output_data.input_data, gate_output_data.hidden_state,
          gate_output_data.expected_updated_cell);

  anet_runtime::testing::TestUpdateLstmHiddenFloat(
      gate_output_data, float_node_contents, kTestFloatTolerance);
}

TEST(LstmEvalTest, CheckHiddenStateUpdateInt8) {
  const anet_runtime::testing::GateOutputCheckData<4, 4> gate_output_data =
      anet_runtime::testing::Get2X2GateOutputCheckData();
  anet_runtime::testing::LstmNodeContent<int8_t, int8_t, int32_t, int16_t, 2, 3, 2, 2>
      int8_node_contents = anet_runtime::testing::Create2x3x2X2Int8NodeContents(
          gate_output_data.input_data, gate_output_data.hidden_state,
          gate_output_data.expected_updated_cell);

  // Theoretical error floor = quantization scale = 0.004705882165580988
  const float tolerance = 1e-2;
  anet_runtime::testing::TestUpdateLstmHiddenInteger(gate_output_data,
                                               int8_node_contents, tolerance);
}

TEST(LstmEvalTest, CheckHiddenStateUpdateInt16) {
  const anet_runtime::testing::GateOutputCheckData<4, 4> gate_output_data =
      anet_runtime::testing::Get2X2GateOutputCheckData();
  anet_runtime::testing::LstmNodeContent<int16_t, int8_t, int64_t, int16_t, 2, 3, 2,
                                   2>
      int16_node_contents = anet_runtime::testing::Create2x3x2X2Int16NodeContents(
          gate_output_data.input_data, gate_output_data.hidden_state,
          gate_output_data.expected_updated_cell);

  const float tolerance = 1e-4;
  anet_runtime::testing::TestUpdateLstmHiddenInteger(gate_output_data,
                                               int16_node_contents, tolerance);
}

TEST(LstmEvalTest, CheckOneStepLSTMFloat) {
  const anet_runtime::testing::GateOutputCheckData<4, 4> gate_output_data =
      anet_runtime::testing::Get2X2GateOutputCheckData();
  anet_runtime::testing::LstmNodeContent<float, float, float, float, 2, 3, 2, 2>
      float_node_contents = anet_runtime::testing::Create2x3x2X2FloatNodeContents(
          gate_output_data.input_data, gate_output_data.hidden_state,
          gate_output_data.cell_state);
  anet_runtime::testing::TestLstmStepFloat(gate_output_data, kTestFloatTolerance,
                                     kTestFloatTolerance, float_node_contents);
}

TEST(LstmEvalTest, CheckOneStepLSTMInt8) {
  const anet_runtime::testing::GateOutputCheckData<4, 4> gate_output_data =
      anet_runtime::testing::Get2X2GateOutputCheckData();
  anet_runtime::testing::LstmNodeContent<int8_t, int8_t, int32_t, int16_t, 2, 3, 2, 2>
      int8_node_contents = anet_runtime::testing::Create2x3x2X2Int8NodeContents(
          gate_output_data.input_data, gate_output_data.hidden_state,
          gate_output_data.cell_state);

  const float hidden_state_tolerance = 1e-2;
  // cell state degrade due to integer overflow
  const float cell_state_tolerance = 1e-1;
  anet_runtime::testing::TestLstmStepInteger(gate_output_data, hidden_state_tolerance,
                                       cell_state_tolerance,
                                       int8_node_contents);
}

TEST(LstmEvalTest, CheckOneStepLSTMInt16) {
  const anet_runtime::testing::GateOutputCheckData<4, 4> gate_output_data =
      anet_runtime::testing::Get2X2GateOutputCheckData();
  anet_runtime::testing::LstmNodeContent<int16_t, int8_t, int64_t, int16_t, 2, 3, 2,
                                   2>
      int16_node_contents = anet_runtime::testing::Create2x3x2X2Int16NodeContents(
          gate_output_data.input_data, gate_output_data.hidden_state,
          gate_output_data.cell_state);
  const float hidden_state_tolerance = 1e-3;  // actually very close to 1e-4
  // cell state degrade due to integer overflow
  const float cell_state_tolerance = 1e-1;
  anet_runtime::testing::TestLstmStepInteger<int16_t, int8_t, int64_t, int16_t, 2, 3,
                                       2, 2>(
      gate_output_data, hidden_state_tolerance, cell_state_tolerance,
      int16_node_contents);
}

TEST(LstmEvalTest, TestLSTMEvalFloat) {
  const anet_runtime::testing::LstmEvalCheckData<12, 4, 12> kernel_eval_data =
      anet_runtime::testing::Get2X2LstmEvalCheckData();
  anet_runtime::testing::LstmNodeContent<float, float, float, float, 2, 3, 2, 2>
      float_node_contents = anet_runtime::testing::Create2x3x2X2FloatNodeContents(
          kernel_eval_data.input_data, kernel_eval_data.hidden_state);

  anet_runtime::testing::TestEvalLstmFloat(kernel_eval_data, kTestFloatTolerance,
                                     kTestFloatTolerance, float_node_contents);
}

TEST(LstmEvalTest, TestLSTMEvalInt8) {
  const anet_runtime::testing::LstmEvalCheckData<12, 4, 12> kernel_eval_data =
      anet_runtime::testing::Get2X2LstmEvalCheckData();
  anet_runtime::testing::LstmNodeContent<int8_t, int8_t, int32_t, int16_t, 2, 3, 2, 2>
      int8_node_contents = anet_runtime::testing::Create2x3x2X2Int8NodeContents(
          kernel_eval_data.input_data, kernel_eval_data.hidden_state);

  const float hidden_state_tolerance = 1e-2;
  // cell state degrade due to integer overflow
  const float cell_state_tolerance = 1e-2;
  anet_runtime::testing::TestEvalLstmInteger(kernel_eval_data, hidden_state_tolerance,
                                       cell_state_tolerance,
                                       int8_node_contents);
}

TEST(LstmEvalTest, TestLSTMEvalInt16) {
  const anet_runtime::testing::LstmEvalCheckData<12, 4, 12> kernel_eval_data =
      anet_runtime::testing::Get2X2LstmEvalCheckData();
  anet_runtime::testing::LstmNodeContent<int16_t, int8_t, int64_t, int16_t, 2, 3, 2,
                                   2>
      int16_node_contents = anet_runtime::testing::Create2x3x2X2Int16NodeContents(
          kernel_eval_data.input_data, kernel_eval_data.hidden_state);

  const float hidden_state_tolerance = 1e-3;  // actually very close to 1e-4
  // cell state degrade due to integer overflow
  const float cell_state_tolerance = 1e-2;
  anet_runtime::testing::TestEvalLstmInteger(kernel_eval_data, hidden_state_tolerance,
                                       cell_state_tolerance,
                                       int16_node_contents);
}
#endif  // !defined(XTENSA)
}  // namespace testing
}  // namespace anet_runtime

ANET_RUNTIME_MICRO_TESTS_MAIN
