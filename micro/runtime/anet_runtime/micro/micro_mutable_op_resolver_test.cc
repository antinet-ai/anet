#include "anet_runtime/micro/micro_mutable_op_resolver.h"

#include "anet_runtime/micro/micro_op_resolver.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace {
void* MockInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  // Do nothing.
  return nullptr;
}

void MockFree(AnetRuntimeContext* context, void* buffer) {
  // Do nothing.
}

AnetRuntimeStatus MockPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return kAnetRuntimeOk;
}

AnetRuntimeStatus MockInvoke(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return kAnetRuntimeOk;
}

}  // namespace
}  // namespace anet_runtime

TEST(MicroMutableOpResolverTest, TestOperations) {
  using anet_runtime::BuiltinOperator_CONV_2D;
  using anet_runtime::BuiltinOperator_RELU;
  using anet_runtime::MicroMutableOpResolver;

  static ANET_MICRO_RUNTIMERegistration r = {};
  r.init = anet_runtime::MockInit;
  r.free = anet_runtime::MockFree;
  r.prepare = anet_runtime::MockPrepare;
  r.invoke = anet_runtime::MockInvoke;

  MicroMutableOpResolver<1> micro_op_resolver;
  EXPECT_EQ(kAnetRuntimeOk, micro_op_resolver.AddCustom("mock_custom", &r));

  // Only one AddCustom per operator should return kAnetRuntimeOk.
  EXPECT_EQ(kAnetRuntimeError, micro_op_resolver.AddCustom("mock_custom", &r));

  anet_runtime::MicroOpResolver* resolver = &micro_op_resolver;

  EXPECT_EQ(static_cast<size_t>(1), micro_op_resolver.GetRegistrationLength());

  const ANET_MICRO_RUNTIMERegistration* registration = resolver->FindOp(BuiltinOperator_RELU);
  EXPECT_EQ(nullptr, registration);

  registration = resolver->FindOp("mock_custom");
  EXPECT_NE(nullptr, registration);
  EXPECT_EQ(nullptr, registration->init(nullptr, nullptr, 0));
  EXPECT_EQ(kAnetRuntimeOk, registration->prepare(nullptr, nullptr));
  EXPECT_EQ(kAnetRuntimeOk, registration->invoke(nullptr, nullptr));

  registration = resolver->FindOp("nonexistent_custom");
  EXPECT_EQ(nullptr, registration);
}
ANET_RUNTIME_MICRO_TESTS_MAIN
