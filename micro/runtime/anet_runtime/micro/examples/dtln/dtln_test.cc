#include "anet_runtime/micro/examples/dtln/dtln_inout_data.h"
#include "anet_runtime/micro/examples/dtln/dtln_noise_suppression_model_data.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_interpreter.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_mutable_op_resolver.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

TEST(DtlnTest, TestInvoke) {
  MicroPrintf(
      "\nThis example demonstrates LSTM layers on HiFi DSP, NOT for evaluating "
      "noise suppression quality.\n");
  // Map the model into a usable data structure. This doesn't involve any
  // copying or parsing, it's a very lightweight operation.
  const anet_runtime::Model* model =
      ::anet_runtime::GetModel(g_dtln_noise_suppression_model_data);
  if (model->version() != ANET_RUNTIME_SCHEMA_VERSION) {
    MicroPrintf(
        "Model provided is schema version %d not equal "
        "to supported version %d.\n",
        model->version(), ANET_RUNTIME_SCHEMA_VERSION);
  }

  // Pull in only the operation implementations we need.
  // This relies on a complete list of all the ops needed by this graph.

  anet_runtime::MicroMutableOpResolver<3> micro_op_resolver;
  micro_op_resolver.AddUnidirectionalSequenceLSTM();
  micro_op_resolver.AddFullyConnected();
  micro_op_resolver.AddLogistic();

  // Create an area of memory to use for input, output, and intermediate arrays.
  constexpr int tensor_arena_size = 16 * 1024;
  alignas(16) uint8_t tensor_arena[tensor_arena_size];

  // Build an interpreter to run the model with.
  anet_runtime::MicroInterpreter interpreter(model, micro_op_resolver, tensor_arena,
                                       tensor_arena_size);
  interpreter.AllocateTensors();

  // Get information about the memory area to use for the model's input.
  AnetRuntimeTensor* input = interpreter.input(0);

  // Make sure the input has the properties we expect.
  EXPECT_NE(input, nullptr);
  EXPECT_EQ(3, input->dims->size);
  EXPECT_EQ(1, input->dims->data[0]);
  EXPECT_EQ(1, input->dims->data[1]);
  EXPECT_EQ(257, input->dims->data[2]);
  EXPECT_EQ(kAnetRuntimeInt8, input->type);

  // Copy a spectrogram created from a noisy.wav audio file,
  // into the memory area used for the input.
  for (size_t i = 0; i < input->bytes; ++i) {
    input->data.int8[i] = feature_data[i];
  }

  // Run the model on this input and make sure it succeeds.
  AnetRuntimeStatus invoke_status = interpreter.Invoke();
  if (invoke_status != kAnetRuntimeOk) {
    MicroPrintf("Invoke failed\n");
  }
  EXPECT_EQ(kAnetRuntimeOk, invoke_status);

  // Get the output from the model, and make sure it's the expected size and
  // type.
  AnetRuntimeTensor* output = interpreter.output(0);
  EXPECT_EQ(3, output->dims->size);
  EXPECT_EQ(1, output->dims->data[0]);
  EXPECT_EQ(1, output->dims->data[1]);
  EXPECT_EQ(257, output->dims->data[2]);
  EXPECT_EQ(kAnetRuntimeInt8, output->type);

  int output_size =
      output->dims->data[0] * output->dims->data[1] * output->dims->data[2];
  for (int i = 0; i < output_size; i++)
    EXPECT_EQ(output->data.int8[i], golden_ref[i]);

  MicroPrintf("Ran successfully\n");
}

ANET_RUNTIME_MICRO_TESTS_MAIN
