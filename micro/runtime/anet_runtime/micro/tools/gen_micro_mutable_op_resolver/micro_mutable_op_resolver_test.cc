#include "anet_runtime/micro/micro_interpreter.h"
#include "anet_runtime/micro/models/person_detect_model_data.h"
#include "anet_runtime/micro/system_setup.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"
#include "anet_runtime/micro/tools/gen_micro_mutable_op_resolver/person_detect/gen_micro_mutable_op_resolver.h"

namespace {
#if defined(XTENSA) && defined(VISION_P6)
constexpr int kTensorArenaSize = 352 * 1024;
#else
constexpr int kTensorArenaSize = 136 * 1024;
#endif  // defined(XTENSA) && defined(VISION_P6)
alignas(16) uint8_t tensor_arena[kTensorArenaSize];
}  // namespace

TEST(MicroMutableOpResolverTest, PersonDetectModel) {
  anet_runtime::InitializeTarget();
  anet_runtime::MicroMutableOpResolver<kNumberOperators> op_resolver = get_resolver();

  anet_runtime::MicroInterpreter interpreter(
      anet_runtime::GetModel(g_person_detect_model_data), op_resolver, tensor_arena,
      kTensorArenaSize);
  EXPECT_EQ(kAnetRuntimeOk, interpreter.AllocateTensors());
  EXPECT_EQ(kAnetRuntimeOk, interpreter.Invoke());
}

ANET_RUNTIME_MICRO_TESTS_MAIN
