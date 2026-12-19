#include "audioUtils.h"

#include "audioLoader.h"
#include "common/checkMacros.h"

#include <cstdint>
#include <limits>

namespace anet_edge_lm
{
namespace rt
{
namespace audioUtils
{

bool loadAudioDataFromBytes(uint8_t const* bytes, size_t size, int32_t targetSampleRate, AudioData& out)
{
    auto pcm = std::make_shared<audio::AudioPCM>();
    if (!audio::loadAudioBytes(bytes, size, targetSampleRate, *pcm))
    {
        // Drop whatever `out` was carrying. A caller that reuses one AudioData across loads and misses the return
        // value would otherwise hand the previous file's samples to the audio runner as if they were this one's.
        out.pcm.reset();
        return false;
    }
    out.pcm = std::move(pcm);
    out.sampleRate = targetSampleRate;
    return true;
}

bool loadAudioDataFromFile(std::filesystem::path const& path, int32_t targetSampleRate, AudioData& out)
{
    auto pcm = std::make_shared<audio::AudioPCM>();
    if (!audio::loadAudioFile(path, targetSampleRate, *pcm))
    {
        // Drop whatever `out` was carrying. A caller that reuses one AudioData across loads and misses the return
        // value would otherwise hand the previous file's samples to the audio runner as if they were this one's.
        out.pcm.reset();
        return false;
    }
    out.pcm = std::move(pcm);
    out.sampleRate = targetSampleRate;
    return true;
}

AudioData wrapPcm(std::shared_ptr<rt::Tensor> samples, int32_t sampleRate)
{
    EDGE_LM_CHECK(samples != nullptr, "wrapPcm: samples is null.");
    EDGE_LM_CHECK(samples->getDeviceType() == rt::DeviceType::kCPU, "wrapPcm: samples shall be host memory.");
    EDGE_LM_CHECK(samples->getDataType() == anet_edge_lm::DataType::kFLOAT, "wrapPcm: samples shall be Float.");
    EDGE_LM_CHECK(samples->getShape().getNumDims() == 1, "wrapPcm: samples shall be one-dimensional.");
    EDGE_LM_CHECK(samples->getShape().volume() > 0, "wrapPcm: samples shall not be empty.");
    EDGE_LM_CHECK(samples->getShape().volume() <= std::numeric_limits<int32_t>::max(),
        "wrapPcm: samples shall hold at most INT32_MAX samples.");
    EDGE_LM_CHECK(samples->rawPointer() != nullptr, "wrapPcm: samples shall point at memory.");
    EDGE_LM_CHECK(sampleRate > 0, "wrapPcm: sampleRate shall be positive.");

    auto pcm = std::make_shared<audio::AudioPCM>();
    pcm->samples = std::move(samples);
    pcm->sampleRate = sampleRate;

    AudioData out;
    out.pcm = std::move(pcm);
    out.sampleRate = sampleRate;
    return out;
}

} // namespace audioUtils
} // namespace rt
} // namespace anet_edge_lm
