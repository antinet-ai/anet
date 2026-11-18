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

#if !defined(ANET_MICRO_DEVICE)
void AMissingCustomOperatorIsNamed();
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
#endif

}  // namespace anet_micro_test

#endif
