#ifndef ANET_MICRO_TESTS_TEST_LIST_H
#define ANET_MICRO_TESTS_TEST_LIST_H

namespace anet_micro_test {

struct TestCase {
  const char* name;
  void (*run)();
};

void Sha256MatchesTheStandardExamples();
void Sha256HandlesEveryPaddingBoundary();
void Sha256OfAMillionBytes();
void ASignedModelVerifiesUnderItsDeviceKey();
void AChangedModelSignatureOrKeyIsRefused();
void AModelChangedAfterVerifyingIsCaught();
void TreeFixturesAnswerAsAnetTrees();
void ABuiltTreeFileLoadsAndWalksEveryBranch();
void EachTreeFileCheckRefusesItsFault();
void ATreeDeeperThanTheLimitIsRefused();
void FramesRoundTripAndRefuseDamage();
void AFreshBoardServesNoModel();
void ASignedTreeUploadAnswersAsAnetTrees();
void AnUnsignedOrChangedUploadIsRefusedAndTheModelStays();
void UploadsSwitchSlotsAndRollBack();
void ARestartServesTheActiveSlotOnlyIfItVerifies();
void BadFramesAndSequencesChangeNothing();
void AFailedStateWriteKeepsTheEarlierModel();
void ACutOffUploadKeepsTheEarlierModelWhileNoneIsServed();
#if defined(ANET_MICRO_STM32N6_NPU)
void AVerifiedFileThatIsNotARelocatableModelIsRefused();
#endif

void TheTestModelLoadsAndCarriesItsDigest();
void NullAndMisalignedArgumentsAreRefused();
void ATruncatedModelIsRefused();
void AWrongFileIdentifierIsRefused();
void AWrongSchemaVersionIsRefused();
void AVectorLengthPastTheEndIsRefused();
void ATensorBufferIndexOutOfRangeIsRefused();
void ASmallArenaIsRefusedWithTheShortfall();
void CallsOnAnUnloadedModelAreRefused();

void TensorInformationDescribesTheModel();
void MismatchedTensorAccessIsRefused();
void PersonDetectionGivesTheReferenceScores();
void SubgraphCallCyclesAreRefused();
void SubgraphCallsDeeperThanTheLimitAreRefused();
void TooManySubgraphsAreRefused();
void SubgraphCallsAtTheLimitLoadAndRun();

#if defined(ANET_MICRO_NPU_TESTS)
void TheNpuModelAnswersAsTheCpuModelDoes();
#endif

#if !defined(ANET_MICRO_DEVICE)
void AMissingCustomOperatorIsNamed();
void ABuiltInOperatorOutsideTheListIsNamed();
void AnOperatorTensorIndexOutOfRangeIsRefused();
void ABufferOutsideTheFileIsRefused();
void EachContentRuleRefusesItsFault();
void ValidCustomOptionsPassTheContentRules();
void ABoolInputOutsideZeroAndOneIsRefused();
void AKernelFailureIsReportedAsInvokeFailed();
void AKernelMissingARequiredTensorIsRefused();
void KernelShapesThatDisagreeAreRefused();
void AZeroConvolutionStrideIsRefused();
void AnOutOfRangeMultiplierIsRefused();
void AnOperatorReadingAnUnwrittenTensorIsRefused();
void AnInvalidOfflineMemoryPlanIsRefused();
void AModelOutputNothingWritesIsRefused();
void AnOutputItsKernelNeverPreparesIsRefused();
void AnIfBranchWithoutItsOutputIsRefused();
void ALookupTableIndexPastItsValuesIsRefused();
void ABoolDecodeTableOutsideZeroAndOneIsRefused();
void AMisalignedDecodeTableIsRefused();
void AHuffmanCodewordPastItsTablesIsRefused();
void APruneMaskPastItsValuesIsRefused();
void ADetectionOptionOfAnotherTypeIsRefused();
void TwoClassesPerDetectionFillOneRowPerBox();
void ANotANumberScoreRanksBelowEveryNumber();
void RegularSuppressionOfOneBoxKeepsTheBestClass();
#endif

}  // namespace anet_micro_test

#endif
