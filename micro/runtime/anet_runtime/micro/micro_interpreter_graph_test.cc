#include <cstdint>

#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_interpreter.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

TEST(MicroInterpreterGraphTest, TestResetVariableTensor) {
  const anet_runtime::Model* model = anet_runtime::testing::GetComplexMockModel();
  EXPECT_NE(nullptr, model);

  anet_runtime::testing::TestingOpResolver op_resolver;
  ASSERT_EQ(kAnetRuntimeOk, anet_runtime::testing::GetTestingOpResolver(op_resolver));

  constexpr size_t allocator_buffer_size = 1024 * 16;
  uint8_t allocator_buffer[allocator_buffer_size];

  anet_runtime::MicroInterpreter interpreter(model, op_resolver, allocator_buffer,
                                       allocator_buffer_size, nullptr, nullptr,
                                       true /* preserve_all_tensors */);
  ASSERT_EQ(interpreter.AllocateTensors(), kAnetRuntimeOk);

  // In GetComplexMockModel, tensor index 1 is a variable tensor.
  int variable_tensor_idx = 1;
  AnetRuntimeEvalTensor* variable_tensor =
      interpreter.GetTensor(variable_tensor_idx);
  ASSERT_NE(variable_tensor, nullptr);

  if (variable_tensor->data.data != nullptr) {
    // Fill the variable tensor with non-zero values.
    size_t buffer_size;
    ASSERT_EQ(kAnetRuntimeOk, anet_runtime::AnetRuntimeEvalTensorByteLength(variable_tensor,
                                                            &buffer_size));
    uint8_t* variable_tensor_buffer =
        anet_runtime::micro::GetTensorData<uint8_t>(variable_tensor);
    for (size_t i = 0; i < buffer_size; ++i) {
      variable_tensor_buffer[i] = 0xAA;
    }

    // Reset the variable tensor.
    ASSERT_EQ(kAnetRuntimeOk,
              interpreter.ResetVariableTensor(variable_tensor_idx, 0));

    // Verify that the variable tensor is zeroed out.
    for (size_t i = 0; i < buffer_size; ++i) {
      EXPECT_EQ(0, variable_tensor_buffer[i]);
    }
  }

  // Non-variable tensor should NOT be reset.
  int non_variable_tensor_idx = 0;
  AnetRuntimeEvalTensor* non_variable_tensor =
      interpreter.GetTensor(non_variable_tensor_idx);
  ASSERT_NE(non_variable_tensor, nullptr);
  if (non_variable_tensor->data.data != nullptr) {
    size_t buffer_size;
    ASSERT_EQ(kAnetRuntimeOk, anet_runtime::AnetRuntimeEvalTensorByteLength(non_variable_tensor,
                                                            &buffer_size));
    uint8_t* non_variable_tensor_buffer =
        anet_runtime::micro::GetTensorData<uint8_t>(non_variable_tensor);
    for (size_t i = 0; i < buffer_size; ++i) {
      non_variable_tensor_buffer[i] = 0xBB;
    }
    ASSERT_EQ(kAnetRuntimeError,
              interpreter.ResetVariableTensor(non_variable_tensor_idx, 0));
    for (size_t i = 0; i < buffer_size; ++i) {
      EXPECT_EQ(0xBB, non_variable_tensor_buffer[i]);
    }
  }

  // Test invalid tensor index.
  EXPECT_EQ(kAnetRuntimeError, interpreter.ResetVariableTensor(100, 0));

  // Test invalid subgraph index.
  EXPECT_EQ(kAnetRuntimeError, interpreter.ResetVariableTensor(1, 100));
}

ANET_RUNTIME_MICRO_TESTS_MAIN
