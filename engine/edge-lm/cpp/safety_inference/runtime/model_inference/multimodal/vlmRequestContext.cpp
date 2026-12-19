#include "vlmRequestContext.h"

namespace anet_edge_lm::safety::vlm
{

SafetyStatus RequestContext::beginRequest(ImageInputView input, std::size_t imageTokenOffset,
    std::size_t imageTokenCount, std::size_t promptTokenCount) noexcept
{
    if (mState != State::kNOT_STARTED)
    {
        return SafetyStatus::error(SafetyStatusCode::kInvalidState, "VLM request already started");
    }
    bool const hasImage = input.data != nullptr && input.sizeInBytes != 0;
    if (imageTokenOffset > promptTokenCount || imageTokenCount > promptTokenCount - imageTokenOffset
        || (imageTokenCount != 0 && !hasImage)
        || (imageTokenCount == 0 && (input.data != nullptr || input.sizeInBytes != 0 || imageTokenOffset != 0)))
    {
        return SafetyStatus::error(SafetyStatusCode::kInvalidArgument, "Invalid visual input or prompt span");
    }
    mInput = input;
    mImageTokenOffset = imageTokenOffset;
    mImageTokenCount = imageTokenCount;
    mState = State::kSTARTED;
    return SafetyStatus::ok();
}

SafetyStatus RequestContext::prepareVisualStageInputs(LMStageContext const& context) noexcept
{
    if (!mFailure.okStatus())
    {
        return mFailure;
    }
    if (mState != State::kSTARTED || !hasVisualInput())
    {
        return SafetyStatus::fatal(SafetyStatusCode::kInvalidState, "Unexpected visual stage preparation");
    }
    mFailure = mOperations.prepareVisualStageInputs(context, mInput);
    if (mFailure.okStatus())
    {
        mState = State::kVISUAL_PREPARED;
        mVisualContext = &context;
    }
    return mFailure;
}

SafetyStatus RequestContext::acceptVisualStageOutputs(LMStageOutputs const& outputs) noexcept
{
    if (!mFailure.okStatus())
    {
        return mFailure;
    }
    if (mState != State::kVISUAL_PREPARED || outputs.context != mVisualContext)
    {
        return SafetyStatus::fatal(SafetyStatusCode::kInvalidState, "Unexpected visual stage output");
    }
    mVisualOutputs = outputs;
    mState = State::kVISUAL_READY;
    return SafetyStatus::ok();
}

SafetyStatus RequestContext::prepareLanguageModelPrefillInputs(LMStageContext const& context) noexcept
{
    if (!mFailure.okStatus())
    {
        return mFailure;
    }
    auto const expectedState = hasVisualInput() ? State::kVISUAL_READY : State::kSTARTED;
    if (mState != expectedState)
    {
        return SafetyStatus::fatal(SafetyStatusCode::kInvalidState, "Visual output is not ready for prefill");
    }
    if (hasVisualInput())
    {
        mFailure = mOperations.prepareLanguageModelPrefillInputs(context, mVisualOutputs, mImageTokenOffset, mImageTokenCount);
    }
    if (mFailure.okStatus())
    {
        mState = State::kHANDOFF_COMPLETE;
    }
    return mFailure;
}

} // namespace anet_edge_lm::safety::vlm
