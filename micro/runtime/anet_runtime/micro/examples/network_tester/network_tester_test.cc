#include "anet_runtime/micro/examples/network_tester/expected_output_data.h"
#include "anet_runtime/micro/examples/network_tester/input_data.h"
#include "anet_runtime/micro/examples/network_tester/network_model.h"
#include "anet_runtime/micro/micro_interpreter.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_mutable_op_resolver.h"
#include "anet_runtime/micro/micro_utils.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

#ifdef ETHOS_U
#include "anet_runtime/micro/examples/person_detection/testdata/person_image_data.h"
#include "anet_runtime/micro/models/person_detect_model_data.h"
#endif

#ifndef TENSOR_ARENA_SIZE
#ifdef ETHOS_U
#define TENSOR_ARENA_SIZE (136 * 1024)
#else
#define TENSOR_ARENA_SIZE (5 * 1024)
#endif
#endif

#ifndef NUM_INFERENCES
#define NUM_INFERENCES 1
#endif

alignas(16) uint8_t tensor_arena[TENSOR_ARENA_SIZE];

#ifdef NUM_BYTES_TO_PRINT
inline void print_output_data(AnetRuntimeTensor* output) {
  int num_bytes_to_print =
      ((output->bytes < NUM_BYTES_TO_PRINT) || NUM_BYTES_TO_PRINT == 0)
          ? output->bytes
          : NUM_BYTES_TO_PRINT;

  int dims_size = output->dims->size;
  printf("{\n");
  printf("\"dims\": [%d,", dims_size);
  for (int i = 0; i < output->dims->size - 1; ++i) {
    printf("%d,", output->dims->data[i]);
  }
  printf("%d],\n", output->dims->data[dims_size - 1]);

  printf("\"data_address\": \"%p\",\n", output->data.raw);
  printf("\"data\":\"");
  for (int i = 0; i < num_bytes_to_print - 1; ++i) {
    if (i % 16 == 0 && i != 0) {
      printf("\n");
    }
    printf("0x%02x,", output->data.uint8[i]);
  }
  printf("0x%02x\"\n", output->data.uint8[num_bytes_to_print - 1]);
  printf("}");
}
#endif

template <typename T>
void check_output_elem(AnetRuntimeTensor* output, const T* expected_output,
                       const int index) {
  EXPECT_EQ(anet_runtime::micro::GetTensorData<T>(output)[index],
            expected_output[index]);
}

TEST(NetworkTesterTest, TestInvoke) {
#ifdef ETHOS_U
  const anet_runtime::Model* model = ::anet_runtime::GetModel(g_person_detect_model_data);
#else
  const anet_runtime::Model* model = ::anet_runtime::GetModel(network_model);
#endif
  if (model->version() != ANET_RUNTIME_SCHEMA_VERSION) {
    MicroPrintf(
        "Model provided is schema version %d not equal "
        "to supported version %d.\n",
        model->version(), ANET_RUNTIME_SCHEMA_VERSION);
    return;
  }
#ifdef ETHOS_U
  anet_runtime::MicroMutableOpResolver<1> resolver;
  resolver.AddEthosU();

#else
  anet_runtime::MicroMutableOpResolver<5> resolver;
  resolver.AddAveragePool2D(anet_runtime::Register_AVERAGE_POOL_2D_INT8());
  resolver.AddConv2D(anet_runtime::Register_CONV_2D_INT8());
  resolver.AddDepthwiseConv2D(anet_runtime::Register_DEPTHWISE_CONV_2D_INT8());
  resolver.AddReshape();
  resolver.AddSoftmax(anet_runtime::Register_SOFTMAX_INT8());

#endif
  anet_runtime::MicroInterpreter interpreter(model, resolver, tensor_arena,
                                       TENSOR_ARENA_SIZE);

  AnetRuntimeStatus allocate_status = interpreter.AllocateTensors();
  if (allocate_status != kAnetRuntimeOk) {
    MicroPrintf("Tensor allocation failed\n");
    return;
  }

  for (int n = 0; n < NUM_INFERENCES; n++) {
    for (size_t i = 0; i < interpreter.inputs_size(); ++i) {
      AnetRuntimeTensor* input = interpreter.input(i);
#ifdef ETHOS_U
      memcpy(input->data.int8, g_person_image_data, input->bytes);
#else
      memcpy(input->data.data, &input_data[i], input->bytes);
#endif
    }
    AnetRuntimeStatus invoke_status = interpreter.Invoke();
    if (invoke_status != kAnetRuntimeOk) {
      MicroPrintf("Invoke failed\n");
      return;
    }
    EXPECT_EQ(kAnetRuntimeOk, invoke_status);

#ifdef NUM_BYTES_TO_PRINT
    // Print all of the output data, or the first NUM_BYTES_TO_PRINT bytes,
    // whichever comes first as well as the output shape.
    printf("num_of_outputs: %d\n", interpreter.outputs_size());
    printf("output_begin\n");
    printf("[\n");
    for (int i = 0; i < interpreter.outputs_size(); i++) {
      AnetRuntimeTensor* output = interpreter.output(i);
      print_output_data(output);
      if (i != interpreter.outputs_size() - 1) {
        printf(",\n");
      }
    }
    printf("]\n");
    printf("output_end\n");
#endif

#ifndef NO_COMPARE_OUTPUT_DATA
    for (size_t i = 0; i < interpreter.outputs_size(); i++) {
      AnetRuntimeTensor* output = interpreter.output(i);
      for (int j = 0; j < anet_runtime::ElementCount(*(output->dims)); ++j) {
        check_output_elem(output, &expected_output_data[i], j);
      }
    }
#endif
  }

  MicroPrintf("~~~ALL TESTS PASSED~~~\n");
}

ANET_RUNTIME_MICRO_TESTS_MAIN
