#include <cstdarg>
#include <cstdio>

#include "check.h"
#include "test_list.h"

namespace anet_micro_test {
namespace {

int failure_count = 0;

const TestCase kTests[] = {
    {"sha256 matches the standard examples", Sha256MatchesTheStandardExamples},
    {"sha256 handles every padding boundary", Sha256HandlesEveryPaddingBoundary},
#if !defined(ANET_MICRO_TEST_SMALL_RAM)
    {"sha256 of a million bytes", Sha256OfAMillionBytes},
#endif
    {"a signed model verifies under its device key", ASignedModelVerifiesUnderItsDeviceKey},
    {"a changed model, signature or key is refused", AChangedModelSignatureOrKeyIsRefused},
    {"a model changed after verifying is caught", AModelChangedAfterVerifyingIsCaught},
    {"tree fixtures answer as anet-trees", TreeFixturesAnswerAsAnetTrees},
    {"a built tree file loads and walks every branch", ABuiltTreeFileLoadsAndWalksEveryBranch},
    {"each tree file check refuses its fault", EachTreeFileCheckRefusesItsFault},
    {"a tree deeper than the limit is refused", ATreeDeeperThanTheLimitIsRefused},
#if !defined(ANET_MICRO_TEST_SMALL_RAM)
    {"frames round-trip and refuse damage", FramesRoundTripAndRefuseDamage},
    {"a fresh board serves no model", AFreshBoardServesNoModel},
    {"a signed tree upload answers as anet-trees", ASignedTreeUploadAnswersAsAnetTrees},
    {"an unsigned or changed upload is refused and the model stays",
     AnUnsignedOrChangedUploadIsRefusedAndTheModelStays},
    {"uploads switch slots and roll back", UploadsSwitchSlotsAndRollBack},
    {"a restart serves the active slot only if it verifies",
     ARestartServesTheActiveSlotOnlyIfItVerifies},
    {"bad frames and sequences change nothing", BadFramesAndSequencesChangeNothing},
    {"a failed state write keeps the earlier model", AFailedStateWriteKeepsTheEarlierModel},
    {"a cut-off upload keeps the earlier model while none is served",
     ACutOffUploadKeepsTheEarlierModelWhileNoneIsServed},
#endif
#if defined(ANET_MICRO_STM32N6_NPU)
    {"a verified file that is not a relocatable model is refused",
     AVerifiedFileThatIsNotARelocatableModelIsRefused},
#endif
    {"the test model loads and carries its digest", TheTestModelLoadsAndCarriesItsDigest},
    {"null and misaligned arguments are refused", NullAndMisalignedArgumentsAreRefused},
    {"a truncated model is refused", ATruncatedModelIsRefused},
    {"a wrong file identifier is refused", AWrongFileIdentifierIsRefused},
    {"a wrong schema version is refused", AWrongSchemaVersionIsRefused},
    {"a vector length past the end is refused", AVectorLengthPastTheEndIsRefused},
    {"a tensor buffer index out of range is refused", ATensorBufferIndexOutOfRangeIsRefused},
    {"a small arena is refused with the shortfall", ASmallArenaIsRefusedWithTheShortfall},
    {"calls on an unloaded model are refused", CallsOnAnUnloadedModelAreRefused},
#if !defined(ANET_MICRO_TEST_SMALL_RAM)
    {"tensor information describes the model", TensorInformationDescribesTheModel},
    {"mismatched tensor access is refused", MismatchedTensorAccessIsRefused},
    {"person detection gives the reference scores", PersonDetectionGivesTheReferenceScores},
#endif
    {"subgraph call cycles are refused", SubgraphCallCyclesAreRefused},
    {"subgraph calls deeper than the limit are refused", SubgraphCallsDeeperThanTheLimitAreRefused},
    {"too many subgraphs are refused", TooManySubgraphsAreRefused},
    {"subgraph calls at the limit load and run", SubgraphCallsAtTheLimitLoadAndRun},
#if defined(ANET_MICRO_NPU_TESTS)
    {"the npu model answers as the cpu model does", TheNpuModelAnswersAsTheCpuModelDoes},
#endif
#if !defined(ANET_MICRO_DEVICE)
    {"a missing custom operator is named", AMissingCustomOperatorIsNamed},
    {"a built-in operator outside the list is named", ABuiltInOperatorOutsideTheListIsNamed},
    {"an operator tensor index out of range is refused", AnOperatorTensorIndexOutOfRangeIsRefused},
    {"a buffer outside the file is refused", ABufferOutsideTheFileIsRefused},
    {"each content rule refuses its fault", EachContentRuleRefusesItsFault},
    {"valid custom options pass the content rules", ValidCustomOptionsPassTheContentRules},
    {"a bool input outside zero and one is refused", ABoolInputOutsideZeroAndOneIsRefused},
    {"a kernel failure is reported as invoke failed", AKernelFailureIsReportedAsInvokeFailed},
    {"a kernel missing a required tensor is refused", AKernelMissingARequiredTensorIsRefused},
    {"kernel shapes that disagree are refused", KernelShapesThatDisagreeAreRefused},
    {"a zero convolution stride is refused", AZeroConvolutionStrideIsRefused},
    {"an out-of-range multiplier is refused", AnOutOfRangeMultiplierIsRefused},
    {"an operator reading an unwritten tensor is refused", AnOperatorReadingAnUnwrittenTensorIsRefused},
    {"an invalid offline memory plan is refused", AnInvalidOfflineMemoryPlanIsRefused},
    {"a model output nothing writes is refused", AModelOutputNothingWritesIsRefused},
    {"an output its kernel never prepares is refused", AnOutputItsKernelNeverPreparesIsRefused},
    {"an IF branch without its output is refused", AnIfBranchWithoutItsOutputIsRefused},
    {"a lookup table index past its values is refused", ALookupTableIndexPastItsValuesIsRefused},
    {"a bool decode table outside zero and one is refused",
     ABoolDecodeTableOutsideZeroAndOneIsRefused},
    {"a misaligned decode table is refused", AMisalignedDecodeTableIsRefused},
    {"a Huffman codeword past its tables is refused", AHuffmanCodewordPastItsTablesIsRefused},
    {"a prune mask past its values is refused", APruneMaskPastItsValuesIsRefused},
    {"a detection option of another type is refused", ADetectionOptionOfAnotherTypeIsRefused},
    {"two classes per detection fill one row per box", TwoClassesPerDetectionFillOneRowPerBox},
    {"a NaN score ranks below every number", ANotANumberScoreRanksBelowEveryNumber},
    {"regular suppression of one box keeps the best class",
     RegularSuppressionOfOneBoxKeepsTheBestClass},
#endif
};

#if defined(ANET_MICRO_TEST_SMALL_RAM)
struct LeftOutTest {
  const char* name;
  const char* needs;
};

// The tests a board with little RAM cannot hold, each with what it needs (specs/0132, F4-4).
// Their buffers are referenced only from these tests, so the linker drops them from the image.
const LeftOutTest kLeftOutTests[] = {
    {"sha256 of a million bytes", "a 1,000,000-byte input buffer"},
    {"frames round-trip and refuse damage", "two link frame buffers of 36,880 bytes each"},
    {"a fresh board serves no model", "the link service's 204,800-byte buffer"},
    {"a signed tree upload answers as anet-trees", "the link service's 204,800-byte buffer"},
    {"an unsigned or changed upload is refused and the model stays",
     "the link service's 204,800-byte buffer"},
    {"uploads switch slots and roll back", "the link service's 204,800-byte buffer"},
    {"a restart serves the active slot only if it verifies",
     "the link service's 204,800-byte buffer"},
    {"bad frames and sequences change nothing", "the link service's 204,800-byte buffer"},
    {"a failed state write keeps the earlier model", "the link service's 204,800-byte buffer"},
    {"tensor information describes the model",
     "the person detection model: 300,568 bytes and an arena of at least 87,116 bytes"},
    {"mismatched tensor access is refused",
     "the person detection model: 300,568 bytes and an arena of at least 87,116 bytes"},
    {"person detection gives the reference scores",
     "the person detection model: 300,568 bytes and an arena of at least 87,116 bytes"},
};
#endif

}  // namespace

void RecordFailure(const char* file, int line, const char* expression) {
  ++failure_count;
  Print("    failed: %s (%s:%d)\n", expression, file, line);
}

#if defined(ANET_MICRO_DEVICE)
// The device console writes straight to the debugger, because the C library's stdio takes its
// buffers from the heap, which the device image forbids.
extern "C" void anet_device_write(const char* text);

void Print(const char* format, ...) {
  static char line[256];
  va_list arguments;
  va_start(arguments, format);
  std::vsnprintf(line, sizeof(line), format, arguments);
  va_end(arguments);
  anet_device_write(line);
}
#else
void Print(const char* format, ...) {
  va_list arguments;
  va_start(arguments, format);
  std::vprintf(format, arguments);
  va_end(arguments);
}
#endif

bool BytesEqual(const uint8_t* left, const uint8_t* right, size_t size) {
  for (size_t index = 0; index < size; ++index) {
    if (left[index] != right[index]) {
      return false;
    }
  }
  return true;
}

void ParseHexDigest(const char* hex, uint8_t digest[32]) {
  for (size_t index = 0; index < 32; ++index) {
    unsigned int value = 0;
    std::sscanf(hex + 2 * index, "%2x", &value);
    digest[index] = static_cast<uint8_t>(value);
  }
}

}  // namespace anet_micro_test

int main() {
  using namespace anet_micro_test;
  int failed_tests = 0;
  for (const TestCase& test : kTests) {
    const int failures_before = failure_count;
    test.run();
    const bool passed = failure_count == failures_before;
    Print("%s %s\n", passed ? "ok  " : "FAIL", test.name);
    if (!passed) {
      ++failed_tests;
    }
  }
  const int total = static_cast<int>(sizeof(kTests) / sizeof(kTests[0]));
#if defined(ANET_MICRO_TEST_SMALL_RAM)
  for (const LeftOutTest& test : kLeftOutTests) {
    Print("left out %s: needs %s\n", test.name, test.needs);
  }
  Print("%d of %d tests passed, %d left out for lack of RAM\n", total - failed_tests, total,
        static_cast<int>(sizeof(kLeftOutTests) / sizeof(kLeftOutTests[0])));
#else
  Print("%d of %d tests passed\n", total - failed_tests, total);
#endif
  return failed_tests == 0 ? 0 : 1;
}
