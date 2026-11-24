#include "catch_amalgamated.hpp"

#if defined(ANET_VISION_MEDIA_USE_CPU_BACKEND)
#include <condition_variable>
#include <map>
#include <mutex>

#include "flow/qwen3vl/Qwen3VLWorker.h"
#include "media/IOsdTextRenderer.h"
#include "mem/AllocatorCpu.h"
#include "mem/IDeviceContext.h"
#include "mem/MemoryPoolMng.h"
#include "service/ai/ILlmInferService.h"
#include "service/media/impl/VideoFrameServiceImpl.h"
#include "support/ScopedServiceOverride.h"

namespace {
class ConfigDevice final : public anet::vision::mem::IDeviceContext {
public:
    void* GetMemoryHandle() override {
        return nullptr;
    }
    void* GetMediaHandle() override {
        return nullptr;
    }
};
class ConfigText final : public anet::vision::media::IOsdTextRenderer {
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
class ConfigFrames final : public anet::vision::service::VideoFrameServiceImpl {
public:
    VideoFramePtr CopyJpegSrcFrame(VideoFramePtr frame) override {
        return frame;
    }
};
class ConfigLlm final : public anet::vision::service::ILlmInferService {
public:
    std::string reply{"no"};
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
        std::lock_guard<std::mutex> lock(mutex);
        for (size_t i = 0; i < images.size() && i < prompts.size(); ++i) {
            seen[images[i]->GetFrameIndex()] = prompts[i];
            anet::vision::Qwen3VLResult result;
            result.text        = reply;
            result.duration_ms = 12.5;
            results.push_back(result);
        }
        ready.notify_all();
        return anet::vision::util::ErrorEnum::Success;
    }
    anet::vision::util::ErrorEnum GetMaxBatchSize(size_t& count) const override {
        count = 1;
        return anet::vision::util::ErrorEnum::Success;
    }
    void Reset() override {}
    void NotifyWorkerStart() override {}
    void NotifyWorkerStop() override {}
    std::string Wait(int64_t index) {
        std::unique_lock<std::mutex> lock(mutex);
        if (!ready.wait_for(lock, std::chrono::seconds(3), [&] { return seen.count(index) != 0; }))
            return "INFERENCE_NOT_OBSERVED";
        return seen.at(index);
    }

private:
    std::mutex mutex;
    std::condition_variable ready;
    std::map<int64_t, std::string> seen;
};
anet::vision::MsgDynamicKeyValue Param(const std::string& key, const std::string& value) {
    anet::vision::MsgDynamicKeyValue result;
    result.key   = key;
    result.value = value;
    result.keys  = {key};
    return result;
}
}  // namespace
#endif

TEST_CASE("Video VLM configuration replacement preserves other tasks and honors explicit clears",
          "[qwen][config-lifecycle]") {
#if !defined(ANET_VISION_MEDIA_USE_CPU_BACKEND)
    SKIP("CPU frame processor required");
#else
    ConfigDevice device;
    ConfigText text;
    anet::vision::test::ScopedServiceOverride<anet::vision::mem::IDeviceContext> device_registration(device);
    anet::vision::test::ScopedServiceOverride<anet::vision::media::IOsdTextRenderer> text_registration(text);
    anet::vision::mem::MemoryPoolMng pool(std::make_unique<anet::vision::mem::AllocatorCpu>(), {64 * 64 * 3});
    anet::vision::mem::SetMemoryPoolContext(&pool);
    struct ResetPool {
        ~ResetPool() {
            anet::vision::mem::SetMemoryPoolContext(nullptr);
        }
    } reset;
    ConfigFrames frames;
    ConfigLlm llm;
    anet::vision::test::ScopedServiceOverride<anet::vision::service::IVideoFrameTransform> transform_registration(frames);
    anet::vision::test::ScopedServiceOverride<anet::vision::service::IVideoFrameOSD> osd_registration(frames);
    anet::vision::test::ScopedServiceOverride<anet::vision::service::ILlmInferService> llm_registration(llm);
    anet::vision::ActionNode action{};
    anet::vision::Qwen3VLWorker worker(action);
    REQUIRE(worker.AddTask("camera-a", "task-a"));
    REQUIRE(worker.AddTask("camera-b", "task-b"));
    auto first =
        std::vector<anet::vision::MsgDynamicKeyValue>{Param("keywords", "helmet"), Param("advanced_mode", "true")};
    auto second =
        std::vector<anet::vision::MsgDynamicKeyValue>{Param("keywords", "smoke"), Param("advanced_mode", "false")};
    REQUIRE(worker.ModifyParam("camera-a", "task-a", first));
    REQUIRE(worker.ModifyParam("camera-b", "task-b", second));
    auto output = std::make_shared<anet::vision::AlgDataQueue<anet::vision::AlgDataPtr>>("result");
    anet::vision::AlgTaskUnit downstream;
    downstream.channel_id = "camera-a";
    downstream.task_id    = "task-a";
    downstream.que        = output;
    downstream.fps        = -1;
    downstream.actionId   = "alarm";
    worker.RegistTaskQueue(downstream);
    REQUIRE(worker.Start());
    int64_t sequence = 0;
    auto infer       = [&](const std::string& task, const std::string& camera) {
        auto data       = std::make_shared<anet::vision::AlgData>();
        data->taskId    = task;
        data->channelId = camera;
        data->chanDataDec.frame =
            std::make_shared<anet::vision::media::VideoFrame>(64, 64, anet::vision::media::PixelFormat::PIXEL_BGR8);
        data->chanDataDec.frame->SetFrameIndex(++sequence);
        REQUIRE(data->chanDataDec.frame->Active());
        REQUIRE(worker.GetQueue()->Insert(data));
        return llm.Wait(sequence);
    };
    const std::string suffix = " Answer only yes or no, on one line, with nothing else.";
    CHECK(infer("task-a", "camera-a") == "helmet" + suffix);
    CHECK(infer("task-b", "camera-b") == "Determine whether the image contains the target [smoke]." + suffix);

    SECTION("Positive answers retain their source frame and negative answers do not create alarms") {
        // Wait for the first negative frame to leave the worker before changing the fake reply.
        REQUIRE(output->WaitForData(3000));
        auto negative = output->Pop();
        REQUIRE(negative->taskDataAlarm.alarmData);
        CHECK(negative->taskDataAlarm.alarmData->alarms.empty());
        llm.reply = "yes";
        CHECK(infer("task-a", "camera-a") == "helmet" + suffix);
        REQUIRE(output->WaitForData(3000));
        auto positive = output->Pop();
        REQUIRE(positive->taskDataAlarm.alarmData);
        REQUIRE(positive->taskDataAlarm.alarmData->alarms.size() == 1);
        const auto& answers = positive->taskDataAlarm.alarmData->alarms.front().vlmResults;
        REQUIRE(answers.size() == 1);
        CHECK(answers[0].question == "helmet");
        CHECK(answers[0].answer == "yes");
        CHECK(answers[0].durationMs == 12.5);
        CHECK(answers[0].frameIndex == std::to_string(sequence));
        CHECK(answers[0].timestamp == std::to_string(positive->chanDataDec.frame->GetTimestamp()));
        llm.reply = "uncertain";
        infer("task-a", "camera-a");
        REQUIRE(output->WaitForData(3000));
        auto unknown = output->Pop();
        REQUIRE(unknown->taskDataAlarm.alarmData);
        CHECK(unknown->taskDataAlarm.alarmData->alarms.empty());
    }

    SECTION("Explicit empty and false replace old nonempty and true") {
        auto clear =
            std::vector<anet::vision::MsgDynamicKeyValue>{Param("keywords", ""), Param("advanced_mode", "false")};
        REQUIRE(worker.SetParam("camera-a", "task-a", clear));
        CHECK(infer("task-a", "camera-a") == "Determine whether the image contains the target [target]." + suffix);
        CHECK(infer("task-b", "camera-b") == "Determine whether the image contains the target [smoke]." + suffix);
    }
    SECTION("Full replacement resets omitted fields on only the named task") {
        auto replace = std::vector<anet::vision::MsgDynamicKeyValue>{Param("keywords", "fire")};
        REQUIRE(worker.SetParam("camera-a", "task-a", replace));
        CHECK(infer("task-a", "camera-a") == "Determine whether the image contains the target [fire]." + suffix);
        CHECK(infer("task-b", "camera-b") == "Determine whether the image contains the target [smoke]." + suffix);
    }
    SECTION("Partial edits retain omitted fields") {
        auto patch = std::vector<anet::vision::MsgDynamicKeyValue>{Param("keywords", "fire")};
        REQUIRE(worker.ModifyParam("camera-a", "task-a", patch));
        CHECK(infer("task-a", "camera-a") == "fire" + suffix);
        CHECK(infer("task-b", "camera-b") == "Determine whether the image contains the target [smoke]." + suffix);
    }
    SECTION("Removed task cannot inherit its previous configuration when re-added") {
        REQUIRE(worker.RemoveTask("camera-a", "task-a"));
        REQUIRE(worker.AddTask("camera-a", "task-a"));
        CHECK(infer("task-a", "camera-a") == "Determine whether the image contains the target [target]." + suffix);
        CHECK(infer("task-b", "camera-b") == "Determine whether the image contains the target [smoke]." + suffix);
    }
    worker.Stop();
#endif
}
