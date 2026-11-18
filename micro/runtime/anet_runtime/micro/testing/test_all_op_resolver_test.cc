#include "anet_runtime/micro/testing/test_all_op_resolver.h"

#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace {

void* MockInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return nullptr;
}

void MockFree(AnetRuntimeContext* context, void* buffer) {}

AnetRuntimeStatus MockPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return kAnetRuntimeOk;
}

AnetRuntimeStatus MockInvoke(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return kAnetRuntimeOk;
}

}  // namespace

TEST(TestAllOpResolverTest, DefaultResolverFindsBuiltinOps) {
  TestAllOpResolver<> resolver;

  // Verify representative builtin operators are registered and found.
  EXPECT_NE(resolver.FindOp(BuiltinOperator_ABS), nullptr);
  EXPECT_NE(resolver.FindOp(BuiltinOperator_ADD), nullptr);
  EXPECT_NE(resolver.FindOp(BuiltinOperator_CONV_2D), nullptr);
  EXPECT_NE(resolver.FindOp(BuiltinOperator_DEPTHWISE_CONV_2D), nullptr);
  EXPECT_NE(resolver.FindOp(BuiltinOperator_FULLY_CONNECTED), nullptr);
  EXPECT_NE(resolver.FindOp(BuiltinOperator_RESHAPE), nullptr);
  EXPECT_NE(resolver.FindOp(BuiltinOperator_SOFTMAX), nullptr);
  EXPECT_NE(resolver.FindOp(BuiltinOperator_ZEROS_LIKE), nullptr);

  // All builtin ops are registered (103 without Ethos-U, 104 with Ethos-U).
  EXPECT_GE(resolver.GetRegistrationLength(), 103u);
  EXPECT_LE(resolver.GetRegistrationLength(), kBuiltinOpsCount);
}

TEST(TestAllOpResolverTest, ResolverWithExtraSlotsSupportsCustomOps) {
  // Sized with 2 extra custom op slots.
  TestAllOpResolver<2> resolver;

  // Builtin ops still present.
  EXPECT_NE(resolver.FindOp(BuiltinOperator_ADD), nullptr);

  static ANET_MICRO_RUNTIMERegistration mock_reg = {};
  mock_reg.init = MockInit;
  mock_reg.free = MockFree;
  mock_reg.prepare = MockPrepare;
  mock_reg.invoke = MockInvoke;

  unsigned int initial_len = resolver.GetRegistrationLength();
  EXPECT_EQ(resolver.AddCustom("mock_custom_1", &mock_reg), kAnetRuntimeOk);
  EXPECT_NE(resolver.FindOp("mock_custom_1"), nullptr);
  EXPECT_EQ(resolver.GetRegistrationLength(), initial_len + 1);

  EXPECT_EQ(resolver.AddCustom("mock_custom_2", &mock_reg), kAnetRuntimeOk);
  EXPECT_NE(resolver.FindOp("mock_custom_2"), nullptr);
  EXPECT_EQ(resolver.GetRegistrationLength(), initial_len + 2);

  // Exceeding capacity fails.
  // Note: if AddEthosU() didn't register on this platform, there may be 1 extra
  // slot from the Ethos-U reservation. We consume any remaining slots until
  // full.
  static const char* kExtraOpNames[] = {"mock_custom_3", "mock_custom_4"};
  int index = 0;
  while (resolver.GetRegistrationLength() < kBuiltinOpsCount + 2) {
    EXPECT_EQ(resolver.AddCustom(kExtraOpNames[index++], &mock_reg), kAnetRuntimeOk);
  }
  EXPECT_EQ(resolver.AddCustom("mock_custom_overflow", &mock_reg),
            kAnetRuntimeError);
}

TEST(TestAllOpResolverTest, StandaloneRegisterBuiltinOps) {
  MicroMutableOpResolver<kBuiltinOpsCount> resolver;
  EXPECT_EQ(RegisterBuiltinOps(resolver), kAnetRuntimeOk);
  EXPECT_NE(resolver.FindOp(BuiltinOperator_ADD), nullptr);
  EXPECT_NE(resolver.FindOp(BuiltinOperator_CONV_2D), nullptr);
}

}  // namespace anet_runtime

ANET_RUNTIME_MICRO_TESTS_MAIN
