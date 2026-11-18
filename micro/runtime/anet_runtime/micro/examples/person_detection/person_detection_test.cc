#include "anet_runtime/micro/examples/person_detection/model_settings.h"
#include "anet_runtime/micro/examples/person_detection/testdata/no_person_image_data.h"
#include "anet_runtime/micro/examples/person_detection/testdata/person_image_data.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_interpreter.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_mutable_op_resolver.h"
#include "anet_runtime/micro/models/person_detect_model_data.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

// Create an area of memory to use for input, output, and intermediate arrays.
#if defined(XTENSA) && defined(VISION_P6)
constexpr int tensor_arena_size = 352 * 1024;
#else
constexpr int tensor_arena_size = 136 * 1024;
#endif  // defined(XTENSA) && defined(VISION_P6)
alignas(16) uint8_t tensor_arena[tensor_arena_size];

TEST(PersonDetectionTest, TestInvoke) {
  // Map the model into a usable data structure. This doesn't involve any
  // copying or parsing, it's a very lightweight operation.
  const anet_runtime::Model* model = ::anet_runtime::GetModel(g_person_detect_model_data);
  if (model->version() != ANET_RUNTIME_SCHEMA_VERSION) {
    MicroPrintf(
        "Model provided is schema version %d not equal "
        "to supported version %d.\n",
        model->version(), ANET_RUNTIME_SCHEMA_VERSION);
  }

  // Pull in only the operation implementations we need.
  // This relies on a complete list of all the ops needed by this graph.
  // An easier approach is to just use the AllOpsResolver, but this will
  // incur some penalty in code space for op implementations that are not
  // needed by this graph.
  anet_runtime::MicroMutableOpResolver<5> micro_op_resolver;
  micro_op_resolver.AddAveragePool2D(anet_runtime::Register_AVERAGE_POOL_2D_INT8());
  micro_op_resolver.AddConv2D(anet_runtime::Register_CONV_2D_INT8());
  micro_op_resolver.AddDepthwiseConv2D(
      anet_runtime::Register_DEPTHWISE_CONV_2D_INT8());
  micro_op_resolver.AddReshape();
  micro_op_resolver.AddSoftmax(anet_runtime::Register_SOFTMAX_INT8());

  // Build an interpreter to run the model with.
  anet_runtime::MicroInterpreter interpreter(model, micro_op_resolver, tensor_arena,
                                       tensor_arena_size);
  interpreter.AllocateTensors();

  // Get information about the memory area to use for the model's input.
  AnetRuntimeTensor* input = interpreter.input(0);

  // Make sure the input has the properties we expect.
  EXPECT_NE(input, nullptr);
  EXPECT_EQ(4, input->dims->size);
  EXPECT_EQ(1, input->dims->data[0]);
  EXPECT_EQ(kNumRows, input->dims->data[1]);
  EXPECT_EQ(kNumCols, input->dims->data[2]);
  EXPECT_EQ(kNumChannels, input->dims->data[3]);
  EXPECT_EQ(kAnetRuntimeInt8, input->type);

  // Copy an image with a person into the memory area used for the input.
  ANET_RUNTIME_DCHECK_EQ(input->bytes, static_cast<size_t>(g_person_image_data_size));
  memcpy(input->data.int8, g_person_image_data, input->bytes);

  // Run the model on this input and make sure it succeeds.
  AnetRuntimeStatus invoke_status = interpreter.Invoke();
  if (invoke_status != kAnetRuntimeOk) {
    MicroPrintf("Invoke failed\n");
  }
  EXPECT_EQ(kAnetRuntimeOk, invoke_status);

  // Get the output from the model, and make sure it's the expected size and
  // type.
  AnetRuntimeTensor* output = interpreter.output(0);
  EXPECT_EQ(2, output->dims->size);
  EXPECT_EQ(1, output->dims->data[0]);
  EXPECT_EQ(kCategoryCount, output->dims->data[1]);
  EXPECT_EQ(kAnetRuntimeInt8, output->type);

  // Make sure that the expected "Person" score is higher than the other class.
  int8_t person_score = output->data.int8[kPersonIndex];
  int8_t no_person_score = output->data.int8[kNotAPersonIndex];
  MicroPrintf("person data.  person score: %d, no person score: %d\n",
              person_score, no_person_score);
  EXPECT_GT(person_score, no_person_score);

  memcpy(input->data.int8, g_no_person_image_data, input->bytes);

  // Run the model on this "No Person" input.
  invoke_status = interpreter.Invoke();
  if (invoke_status != kAnetRuntimeOk) {
    MicroPrintf("Invoke failed\n");
  }
  EXPECT_EQ(kAnetRuntimeOk, invoke_status);

  // Get the output from the model, and make sure it's the expected size and
  // type.
  output = interpreter.output(0);
  EXPECT_EQ(2, output->dims->size);
  EXPECT_EQ(1, output->dims->data[0]);
  EXPECT_EQ(kCategoryCount, output->dims->data[1]);
  EXPECT_EQ(kAnetRuntimeInt8, output->type);

  // Make sure that the expected "No Person" score is higher.
  person_score = output->data.int8[kPersonIndex];
  no_person_score = output->data.int8[kNotAPersonIndex];
  MicroPrintf("no person data.  person score: %d, no person score: %d\n",
              person_score, no_person_score);
  EXPECT_GT(no_person_score, person_score);

  MicroPrintf("Ran successfully\n");
}

ANET_RUNTIME_MICRO_TESTS_MAIN
