// Speech-to-text models on the card (specs/0097): loaded on the card from the sealed copy's memory
// and asked for the segments of one clip at a time. Built against runtime line 5 only, the line
// whose card runs them.

#include "bridge.h"
#include "helpers.hpp"
#include "language_helpers.hpp"

#include "anet_accel/anet_accel_rt_defaults.hpp"
#include "anet_accel/generative/speech2text/speech2text.hpp"
#include "anet_accel/vdevice.hpp"

#include <nlohmann/json.hpp>

#include <exception>
#include <memory>
#include <string>

using namespace anet_accel_rt;
using namespace anet_card;

struct anet_card_speech_model {
    // The memory the model was loaded from, which the worker keeps mapped for the model's life.
    MemoryView model;
    std::shared_ptr<VDevice> device;
    std::unique_ptr<generative::Speech2Text> speech;
};

extern "C" int anet_card_stt_open(const void *bytes, size_t size, anet_card_speech_model **model,
                                  char *message, size_t message_size) {
    auto handle = std::make_unique<anet_card_speech_model>();
    handle->model = view_of(bytes, size);
    auto device = VDevice::create_shared(AnetAccelRTDefaults::get_vdevice_params());
    if (!device) {
        return status_failed(device.status(), "the card could not be opened", message, message_size);
    }
    handle->device = device.release();
    generative::Speech2TextParams params;
    const anet_accel_status status = params.set_model_buffer(handle->model);
    if (status != ANET_ACCEL_SUCCESS) {
        return status_failed(status, "the speech model was not taken from memory", message,
                             message_size);
    }
    auto speech = generative::Speech2Text::create(handle->device, params);
    if (!speech) {
        return status_failed(speech.status(), "the speech model does not load on the card", message,
                             message_size);
    }
    handle->speech = std::make_unique<generative::Speech2Text>(speech.release());
    *model = handle.release();
    return ANET_CARD_OK;
}

extern "C" int anet_card_stt_transcribe(anet_card_speech_model *model, const float *samples,
                                        size_t sample_count, int translate, const char *language,
                                        char **segments_json, char *message, size_t message_size) {
    *segments_json = nullptr;
    nlohmann::json segments = nlohmann::json::array();
    try {
        auto params = model->speech->create_generator_params();
        if (!params) {
            return status_failed(params.status(), "the transcription settings", message,
                                 message_size);
        }
        auto generator_params = params.release();
        anet_accel_status status = generator_params.set_task(
            translate != 0 ? generative::Speech2TextTask::TRANSLATE : generative::Speech2TextTask::TRANSCRIBE);
        if (status == ANET_ACCEL_SUCCESS && language != nullptr) {
            status = generator_params.set_language(language);
        }
        if (status != ANET_ACCEL_SUCCESS) {
            return status_failed(status, "the transcription settings", message, message_size);
        }
        const MemoryView audio(const_cast<float *>(samples), sample_count * sizeof(float));
        auto result = model->speech->generate_all_segments(audio, generator_params);
        if (!result) {
            return status_failed(result.status(), "the transcription failed", message,
                                 message_size);
        }
        for (const auto &segment : result.value()) {
            segments.push_back({{"start_seconds", segment.start_sec},
                                {"end_seconds", segment.end_sec},
                                {"text", segment.text}});
        }
    } catch (const anet_accel_rt_error &error) {
        return status_failed(error.status(), "the transcription failed", message, message_size);
    } catch (const std::exception &error) {
        return fail(ANET_CARD_RUNTIME_ERROR, message, message_size,
                    std::string("the transcription failed: ") + error.what());
    }
    *segments_json = copy_out(segments.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
    if (*segments_json == nullptr) {
        return fail(ANET_CARD_RUNTIME_ERROR, message, message_size, "out of memory");
    }
    return ANET_CARD_OK;
}

extern "C" void anet_card_stt_close(anet_card_speech_model *model) {
    delete model;
}
