#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_runner.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_interpreter.h"
#include "anet_runtime/micro/mock_micro_graph.h"
#include "anet_runtime/micro/test_helpers.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace testing {
namespace {

void TestCallOnce(const int subgraph0_invoke_count_golden,
                  const int subgraph1_invoke_count_golden) {
  int inputs_array_data[] = {0};
  AnetRuntimeIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {0};
  AnetRuntimeIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  AnetRuntimeCallOnceParams params;
  params.init_subgraph_index = 1;

  const ANET_MICRO_RUNTIMERegistration registration = anet_runtime::Register_CALL_ONCE();
  micro::KernelRunner runner(registration, nullptr, 0, inputs_array,
                             outputs_array, &params);

  EXPECT_EQ(kAnetRuntimeOk, runner.InitAndPrepare());
  for (int i = 0; i < subgraph0_invoke_count_golden; i++) {
    EXPECT_EQ(kAnetRuntimeOk, runner.Invoke());
  }

  EXPECT_EQ(subgraph1_invoke_count_golden,
            runner.GetMockGraph()->get_invoke_count(1));
}

}  // namespace
}  // namespace testing
}  // namespace anet_runtime

TEST(CallOnceTest, CallOnceShouldOnlyInvokeSubgraphOnce) {
  anet_runtime::testing::TestCallOnce(1, 1);
  anet_runtime::testing::TestCallOnce(10, 1);
}

ANET_RUNTIME_MICRO_TESTS_MAIN
