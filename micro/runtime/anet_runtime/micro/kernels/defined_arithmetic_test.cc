// The multiply and tensor-value helpers at their boundaries (specs/0076, FUP-10): where the old
// arithmetic was defined the result is unchanged, and where it overflowed the result is the
// saturated or wrapped value instead of undefined behaviour.
#include <cstdint>
#include <limits>

#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/testing/micro_test_v2.h"

namespace anet_runtime {
namespace {

constexpr int32_t kInt32Max = std::numeric_limits<int32_t>::max();
constexpr int32_t kInt32Min = std::numeric_limits<int32_t>::min();
constexpr int64_t kInt64Max = std::numeric_limits<int64_t>::max();
constexpr int64_t kInt64Min = std::numeric_limits<int64_t>::min();

bool ShiftLeftFitsInInt32(int32_t x, int left_shift) {
  const int64_t shifted = static_cast<int64_t>(x) * (static_cast<int64_t>(1) << left_shift);
  return shifted >= kInt32Min && shifted <= kInt32Max;
}

// The double-rounding 32-bit form as it was before, written so it is defined for every input
// where the old `x * (1 << left_shift)` did not overflow.
int32_t OldMultiplyByQuantizedMultiplier(int32_t x, int32_t quantized_multiplier, int shift) {
  const int left_shift = shift > 0 ? shift : 0;
  const int right_shift = shift > 0 ? 0 : -shift;
  const int32_t shifted =
      static_cast<int32_t>(static_cast<int64_t>(x) * (static_cast<int64_t>(1) << left_shift));
  return micro::RoundingDivideByPOT(
      micro::SaturatingRoundingDoublingHighMul(shifted, quantized_multiplier), right_shift);
}

// The 64-bit form as it was before, for inputs inside its documented range.
int32_t OldMultiplyByQuantizedMultiplier64(int64_t x, int32_t quantized_multiplier, int shift) {
  const int32_t reduced_multiplier =
      quantized_multiplier < 0x7FFF0000 ? ((quantized_multiplier + (1 << 15)) >> 16) : 0x7FFF;
  const int total_shift = 15 - shift;
  const int64_t rounded =
      x * static_cast<int64_t>(reduced_multiplier) + (static_cast<int64_t>(1) << (total_shift - 1));
  return static_cast<int32_t>(rounded >> total_shift);
}

TEST(DefinedArithmeticTest, SaturatingShiftLeftKeepsValuesThatFit) {
  EXPECT_EQ(micro::SaturatingShiftLeft(12345, 4), 197520);
  EXPECT_EQ(micro::SaturatingShiftLeft(1, 30), 1 << 30);
  EXPECT_EQ(micro::SaturatingShiftLeft(-1, 31), kInt32Min);
  EXPECT_EQ(micro::SaturatingShiftLeft(0, 31), 0);
  EXPECT_EQ(micro::SaturatingShiftLeft(kInt32Min, 0), kInt32Min);
}

TEST(DefinedArithmeticTest, SaturatingShiftLeftSaturatesValuesThatDoNotFit) {
  EXPECT_EQ(micro::SaturatingShiftLeft(1, 31), kInt32Max);
  EXPECT_EQ(micro::SaturatingShiftLeft(3, 30), kInt32Max);
  EXPECT_EQ(micro::SaturatingShiftLeft(-3, 30), kInt32Min);
  EXPECT_EQ(micro::SaturatingShiftLeft(kInt32Max, 31), kInt32Max);
  EXPECT_EQ(micro::SaturatingShiftLeft(kInt32Min, 31), kInt32Min);
  EXPECT_EQ(micro::SaturatingShiftLeft(1, 40), kInt32Max);
}

TEST(DefinedArithmeticTest, MultiplyInt32IsUnchangedWhereTheShiftFitted) {
  const int32_t inputs[] = {kInt32Min, -1000000, -1000, -1, 0, 1, 1000, 1000000, kInt32Max};
  const int32_t multipliers[] = {0, 1 << 30, 1518500250, kInt32Max};
  const int shifts[] = {-31, -12, -1, 0, 1, 5, 12, 31};
  int compared = 0;
  for (const int32_t x : inputs) {
    for (const int32_t multiplier : multipliers) {
      for (const int shift : shifts) {
        const int32_t result = micro::MultiplyByQuantizedMultiplier(x, multiplier, shift);
        if (ShiftLeftFitsInInt32(x, shift > 0 ? shift : 0)) {
          EXPECT_EQ(result, OldMultiplyByQuantizedMultiplier(x, multiplier, shift));
          ++compared;
        }
      }
    }
  }
  EXPECT_GT(compared, 200);
}

TEST(DefinedArithmeticTest, MultiplyInt32SaturatesAnOverflowingShift) {
  EXPECT_EQ(micro::MultiplyByQuantizedMultiplier(kInt32Max, kInt32Max, 31), kInt32Max - 1);
  EXPECT_EQ(micro::MultiplyByQuantizedMultiplier(kInt32Min, kInt32Max, 31), kInt32Min + 1);
}

TEST(DefinedArithmeticTest, MultiplyInt64IsUnchangedInsideItsRange) {
  const int64_t limit = static_cast<int64_t>(1) << 47;
  const int64_t inputs[] = {-limit, -123456789012, -1, 0, 1, 987654321098, limit - 1};
  const int32_t multipliers[] = {0, 1 << 30, 1518500250, kInt32Max};
  const int shifts[] = {-31, -10, 0, 3, 7};
  for (const int64_t x : inputs) {
    for (const int32_t multiplier : multipliers) {
      for (const int shift : shifts) {
        EXPECT_EQ(micro::MultiplyByQuantizedMultiplier(x, multiplier, shift),
                  OldMultiplyByQuantizedMultiplier64(x, multiplier, shift));
      }
    }
  }
}

TEST(DefinedArithmeticTest, MultiplyInt64SaturatesAnOverflowingProduct) {
  // The product saturates to the int64_t limit before the shift; the conversion to int32_t
  // keeps the low 32 bits, as the old conversion did.
  EXPECT_EQ(micro::MultiplyByQuantizedMultiplier(kInt64Max, kInt32Max, 7),
            static_cast<int32_t>(kInt64Max >> 8));
  EXPECT_EQ(micro::MultiplyByQuantizedMultiplier(kInt64Min, kInt32Max, 7),
            static_cast<int32_t>((kInt64Min + 128) >> 8));
}

TEST(DefinedArithmeticTest, TensorValueHelpersWrap) {
  EXPECT_EQ(micro::AddTensorValuesWithExpectedOverflow<int32_t>(kInt32Max, 1), kInt32Min);
  EXPECT_EQ(micro::AddTensorValuesWithExpectedOverflow<int32_t>(20, 22), 42);
  EXPECT_EQ(micro::MulTensorValuesWithExpectedOverflow<int32_t>(65536, 65536), 0);
  EXPECT_EQ(micro::MulTensorValuesWithExpectedOverflow<int32_t>(-6, 7), -42);
  EXPECT_EQ(micro::AddTensorValuesWithExpectedOverflow<int64_t>(kInt64Max, 1), kInt64Min);
  EXPECT_EQ(micro::MulTensorValuesWithExpectedOverflow<int16_t>(300, 300),
            static_cast<int16_t>(90000 - 65536));
  EXPECT_EQ(micro::AddTensorValuesWithExpectedOverflow<float>(1.5f, 2.25f), 3.75f);
}

}  // namespace
}  // namespace anet_runtime

ANET_RUNTIME_MICRO_TESTS_MAIN
