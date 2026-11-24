#include "catch_amalgamated.hpp"

#if defined(ANET_VISION_MEDIA_USE_CPU_BACKEND)
#include "flow/qwen3vl/PQwen3VLWorker.h"
#include "media/IOsdTextRenderer.h"
#include "mem/AllocatorCpu.h"
#include "mem/IDeviceContext.h"
#include "mem/MemoryPoolMng.h"
#include "service/ai/ILlmInferService.h"
#include "service/media/impl/VideoFrameServiceImpl.h"
#include "support/ScopedServiceOverride.h"

namespace {
class PictureDeviceContext final : public anet::vision::mem::IDeviceContext {
public:
    void* GetMemoryHandle() override {
        return nullptr;
    }
    void* GetMediaHandle() override {
        return nullptr;
    }
};
class PictureTextRenderer final : public anet::vision::media::IOsdTextRenderer {
public:
    bool Init(const std::string&) override {
        return true;
    }
    bool IsReady() const override {
        return false;
    }
    TextBitmap RenderString(const std::string&, float) const override {
        return {};
    }
    OutlinedTextBitmap RenderStringWithOutline(const std::string&, float) const override {
        return {};
    }
};
class PictureLlm final : public anet::vision::service::ILlmInferService {
public:
    int calls{0};
    std::string reply{"yes"};
    bool EnsureInit(const std::string&) override {
        return true;
    }
    bool IsInitialized() const override {
        return true;
    }
    anet::vision::util::ErrorEnum Generate(const std::vector<VideoFramePtr>& images,
                                    const std::vector<std::string>& prompts,
                                    const anet::vision::Qwen3VLGenerationParam&,
                                    std::vector<anet::vision::Qwen3VLResult>& results) override {
        ++calls;
        REQUIRE(images.size() == 1);
        REQUIRE(prompts.size() == 1);
        REQUIRE(images.front()->GetData() != nullptr);
        anet::vision::Qwen3VLResult result;
        result.text = reply;
        results.push_back(result);
        return anet::vision::util::ErrorEnum::Success;
    }
    anet::vision::util::ErrorEnum GetMaxBatchSize(size_t& value) const override {
        value = 1;
        return anet::vision::util::ErrorEnum::Success;
    }
    void Reset() override {}
    void NotifyWorkerStart() override {}
    void NotifyWorkerStop() override {}
};
class PictureTransform final : public anet::vision::service::VideoFrameServiceImpl {
public:
    bool fail_transfer{false};
    bool EnsureHostData(VideoFramePtr frame) override {
        return !fail_transfer && VideoFrameServiceImpl::EnsureHostData(frame);
    }
};
}  // namespace
#endif

TEST_CASE("Picture Qwen accepts host-backed frames and rejects failed transfers", "[qwen][picture][host]") {
#if !defined(ANET_VISION_MEDIA_USE_CPU_BACKEND)
    SKIP("CPU frame processor required");
#else
    PictureDeviceContext device;
    PictureTextRenderer renderer;
    anet::vision::test::ScopedServiceOverride<anet::vision::mem::IDeviceContext> device_registration(device);
    anet::vision::test::ScopedServiceOverride<anet::vision::media::IOsdTextRenderer> renderer_registration(renderer);
    anet::vision::mem::MemoryPoolMng pool(std::make_unique<anet::vision::mem::AllocatorCpu>(), {64 * 64 * 3});
    anet::vision::mem::SetMemoryPoolContext(&pool);
    struct ContextReset {
        ~ContextReset() {
            anet::vision::mem::SetMemoryPoolContext(nullptr);
        }
    } reset;
    PictureTransform transform;
    PictureLlm llm;
    anet::vision::test::ScopedServiceOverride<anet::vision::service::IVideoFrameTransform> transform_registration(
        transform);
    anet::vision::test::ScopedServiceOverride<anet::vision::service::ILlmInferService> llm_registration(llm);
    anet::vision::ActionNode action{};
    action.flowActionId = "vlm";
    action.atomicCode   = "picture-model";
    anet::vision::PQwen3VLWorker worker(action, "picture-host-regression");
    auto data = std::make_shared<anet::vision::AlgData>();
    data->chanDataDec.frame =
        std::make_shared<anet::vision::media::VideoFrame>(64, 64, anet::vision::media::PixelFormat::PIXEL_BGR8);
    REQUIRE(data->chanDataDec.frame->Active());
    REQUIRE(data->chanDataDec.frame->GetData() != nullptr);
    REQUIRE(data->chanDataDec.frame->GetHostData() == nullptr);
    REQUIRE(transform.EnsureHostData(data->chanDataDec.frame));

    SECTION("CPU and RK frames reach inference without a separate host copy") {
        CHECK(worker.HandPic(data) == anet::vision::util::ErrorEnum::Success);
        CHECK(llm.calls == 1);
        REQUIRE(data->chanDataDetect.detRet);
        REQUIRE(data->chanDataDetect.detRet->targets.size() == 1);
        CHECK(data->chanDataDetect.detRet->targets.front().classifyRst.front().label == "yes");
        REQUIRE(data->vlmResults.size() == 1);
        CHECK(data->vlmResults.front().answer == "yes");
        CHECK(data->vlmResults.front().nodeId == "vlm");
        CHECK(data->vlmResults.front().modelCode == "picture-model");
        CHECK(data->vlmResults.front().durationMs >= 0);
    }
    SECTION("Negative and ambiguous replies are not positive decisions") {
        llm.reply = "no";
        REQUIRE(worker.HandPic(data) == anet::vision::util::ErrorEnum::Success);
        CHECK(data->pictureDecision == "not_matched");
        CHECK_FALSE(data->chanDataDetect.detRet->targets.front().bLogicResult);
        REQUIRE(data->vlmResults.size() == 1);
        CHECK(data->vlmResults.front().answer == "no");
        CHECK(data->vlmResults.front().decision == "not_matched");
        llm.reply = "uncertain";
        REQUIRE(worker.HandPic(data) == anet::vision::util::ErrorEnum::Success);
        CHECK(data->pictureDecision == "unknown");
        CHECK(data->vlmResults.back().answer == "uncertain");
        CHECK(data->vlmResults.back().decision == "unknown");
        CHECK_FALSE(data->chanDataDetect.detRet->targets.front().bLogicResult);
    }
    SECTION("Target crops preserve original target identity") {
        anet::vision::MsgDynamicKeyValue param;
        param.key   = "inputType";
        param.value = "targets";
        std::vector<anet::vision::MsgDynamicKeyValue> params{param};
        REQUIRE(worker.SetParam("picture-host-regression", params));
        data->chanDataDetect.detRet = std::make_shared<anet::vision::DataDetTrackClassify>();
        anet::vision::AiDetectRstEl target;
        target.targetId = "detector:0";
        target.box      = anet::vision::util::Box(8, 8, 32, 32);
        data->chanDataDetect.detRet->targets.push_back(target);
        REQUIRE(worker.HandPic(data) == anet::vision::util::ErrorEnum::Success);
        CHECK(llm.calls == 1);
        CHECK(data->chanDataDetect.detRet->targets.front().targetId == "detector:0");
        CHECK(data->pictureDecisions.at("detector:0") == "matched");
        CHECK(data->pictureDecision.empty());
    }
    SECTION("A failed host transfer never falls through to inference") {
        transform.fail_transfer = true;
        CHECK(worker.HandPic(data) == anet::vision::util::ErrorEnum::InvalidParam);
        CHECK(llm.calls == 0);
    }
    SECTION("An inactive frame is rejected") {
        data->chanDataDec.frame =
            std::make_shared<anet::vision::media::VideoFrame>(0, 0, anet::vision::media::PixelFormat::PIXEL_BGR8);
        REQUIRE_FALSE(data->chanDataDec.frame->Active());
        CHECK(worker.HandPic(data) == anet::vision::util::ErrorEnum::InvalidParam);
        CHECK(llm.calls == 0);
    }
#endif
}
