#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_arena_constants.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_interpreter.h"
#include "anet_runtime/micro/mock_micro_graph.h"
#include "anet_runtime/micro/test_helper_custom_ops.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

TEST(WhileTest, WhileShouldNeverInvokeConditionFalse) {
  constexpr int kArenaSize = 5000;
  uint8_t arena[kArenaSize];

  const anet_runtime::Model* model =
      anet_runtime::testing::GetSimpleModelWithSubgraphsAndWhile();
  anet_runtime::MicroMutableOpResolver<3> resolver;
  resolver.AddWhile();
  resolver.AddAdd();
  resolver.AddLess();
  anet_runtime::MicroInterpreter interpreter(model, resolver, arena, kArenaSize);
  EXPECT_EQ(kAnetRuntimeOk, interpreter.AllocateTensors());
  AnetRuntimeTensor* input0 = interpreter.input(0);
  AnetRuntimeTensor* input1 = interpreter.input(1);
  AnetRuntimeTensor* output0 = interpreter.output(0);
  AnetRuntimeTensor* output1 = interpreter.output(1);
  input0->data.f[0] = 3.0f;
  input1->data.f[0] = 2.0f;

  interpreter.Invoke();

  EXPECT_EQ(output0->data.f[0], 3.0f);
  EXPECT_EQ(output1->data.f[0], 2.0f);
}

TEST(WhileTest, WhileShouldInvokeOnce) {
  constexpr int kArenaSize = 5000;
  uint8_t arena[kArenaSize];

  const anet_runtime::Model* model =
      anet_runtime::testing::GetSimpleModelWithSubgraphsAndWhile();
  anet_runtime::MicroMutableOpResolver<3> resolver;
  resolver.AddWhile();
  resolver.AddAdd();
  resolver.AddLess();
  anet_runtime::MicroInterpreter interpreter(model, resolver, arena, kArenaSize);
  EXPECT_EQ(kAnetRuntimeOk, interpreter.AllocateTensors());
  AnetRuntimeTensor* input0 = interpreter.input(0);
  AnetRuntimeTensor* input1 = interpreter.input(1);
  AnetRuntimeTensor* output0 = interpreter.output(0);
  AnetRuntimeTensor* output1 = interpreter.output(1);
  input0->data.f[0] = 2.0f;
  input1->data.f[0] = 3.0f;

  interpreter.Invoke();

  EXPECT_EQ(output0->data.f[0], 5.0f);
  EXPECT_EQ(output1->data.f[0], 3.0f);
}

TEST(WhileTest, WhileShouldInvokeMultiple) {
  constexpr int kArenaSize = 5000;
  uint8_t arena[kArenaSize];

  const anet_runtime::Model* model =
      anet_runtime::testing::GetSimpleModelWithSubgraphsAndWhile();
  anet_runtime::MicroMutableOpResolver<3> resolver;
  resolver.AddWhile();
  resolver.AddAdd();
  resolver.AddLess();
  anet_runtime::MicroInterpreter interpreter(model, resolver, arena, kArenaSize);
  EXPECT_EQ(kAnetRuntimeOk, interpreter.AllocateTensors());
  AnetRuntimeTensor* input0 = interpreter.input(0);
  AnetRuntimeTensor* input1 = interpreter.input(1);
  AnetRuntimeTensor* output0 = interpreter.output(0);
  AnetRuntimeTensor* output1 = interpreter.output(1);
  input0->data.f[0] = -5.0f;
  input1->data.f[0] = 3.0f;

  interpreter.Invoke();

  EXPECT_EQ(output0->data.f[0], 4.0f);
  EXPECT_EQ(output1->data.f[0], 3.0f);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
