// Vision-language models on the card (specs/0096): loaded on the card from the sealed copy's
// memory and answered on a cleared context with one frame per image. Built against runtime line 5
// only, the line whose card runs them.

#include "bridge.h"
#include "helpers.hpp"
#include "language_helpers.hpp"

#include "anet_accel/anet_accel_rt_defaults.hpp"
#include "anet_accel/generative/vlm/vlm.hpp"
#include "anet_accel/vdevice.hpp"

#include <exception>
#include <memory>
#include <string>
#include <vector>

using namespace anet_accel_rt;
using namespace anet_card;

struct anet_card_vision_model {
    // The memory the model was loaded from, which the worker keeps mapped for the model's life.
    MemoryView model;
    std::shared_ptr<VDevice> device;
    std::unique_ptr<generative::VLM> vlm;
};

namespace {

using CompletionStatus = generative::LLMGeneratorCompletion::Status;

constexpr uint32_t RGB_CHANNELS = 3;

} // namespace

extern "C" int anet_card_vlm_open(const void *bytes, size_t size, anet_card_vision_model **model,
                                  anet_card_frame *frame, char *message, size_t message_size) {
    auto handle = std::make_unique<anet_card_vision_model>();
    handle->model = view_of(bytes, size);
    auto device = VDevice::create_shared(AnetAccelRTDefaults::get_vdevice_params());
    if (!device) {
        return status_failed(device.status(), "the card could not be opened", message, message_size);
    }
    handle->device = device.release();
    generative::VLMParams params;
    anet_accel_status status = params.set_model_buffer(handle->model);
    if (status != ANET_ACCEL_SUCCESS) {
        return status_failed(status, "the vision-language model was not taken from memory", message,
                             message_size);
    }
    auto vlm = generative::VLM::create(handle->device, params);
    if (!vlm) {
        return status_failed(vlm.status(), "the vision-language model does not load on the card",
                             message, message_size);
    }
    handle->vlm = std::make_unique<generative::VLM>(vlm.release());
    const auto &shape = handle->vlm->input_frame_shape();
    const auto type = handle->vlm->input_frame_format_type();
    const auto order = handle->vlm->input_frame_format_order();
    // specs/0096 CVL-4: the service sends packed 8-bit RGB frames.
    if (type != ANET_ACCEL_FORMAT_TYPE_UINT8 || shape.features != RGB_CHANNELS ||
        order != ANET_ACCEL_FORMAT_ORDER_NHWC) {
        return fail(ANET_CARD_INVALID_INPUT, message, message_size,
                    "the model's frame is " + std::to_string(shape.features) + " channels of " +
                        AnetAccelRTCommon::get_format_type_str(type) + " in " +
                        AnetAccelRTCommon::get_format_order_str(order) +
                        " order; only packed 8-bit RGB is sent");
    }
    frame->width = shape.width;
    frame->height = shape.height;
    *model = handle.release();
    return ANET_CARD_OK;
}

extern "C" int anet_card_vlm_generate(anet_card_vision_model *model, const char *const *messages,
                                      size_t message_count, const void *const *frames,
                                      size_t frame_count,
                                      const anet_card_generation_settings *settings,
                                      anet_card_piece_fn on_piece, anet_card_prompted_fn on_prompted,
                                      void *context, int *end, uint32_t *pieces, char *message,
                                      size_t message_size) {
    *pieces = 0;
    try {
        const auto &shape = model->vlm->input_frame_shape();
        const size_t frame_bytes =
            static_cast<size_t>(shape.width) * shape.height * shape.features;
        anet_accel_status status = model->vlm->clear_context();
        if (status != ANET_ACCEL_SUCCESS) {
            return status_failed(status, "the card's context could not be cleared", message,
                                 message_size);
        }
        auto params = model->vlm->create_generator_params();
        if (!params) {
            return status_failed(params.status(), "the generation settings", message, message_size);
        }
        auto generator_params = params.release();
        int code = settings_into(generator_params, settings, message, message_size);
        if (code != ANET_CARD_OK) {
            return code;
        }
        std::vector<MemoryView> views;
        views.reserve(frame_count);
        for (size_t index = 0; index < frame_count; index++) {
            views.push_back(view_of(frames[index], frame_bytes));
        }
        auto completion = model->vlm->generate(
            generator_params, std::vector<std::string>(messages, messages + message_count), views);
        if (!completion) {
            return status_failed(completion.status(), "the answer could not start", message,
                                 message_size);
        }
        bool prompted = false;
        bool stopped = false;
        uint32_t count = 0;
        while (true) {
            auto token = completion->read();
            if (!token) {
                return status_failed(token.status(), "the answer failed", message, message_size);
            }
            count++;
            const auto generation_status = completion->generation_status();
            if (!prompted) {
                // The context was cleared, so at the first token it holds the prompt and that token
                // (specs/0094 CCR-3).
                auto usage = model->vlm->get_context_usage_size();
                if (!usage) {
                    return status_failed(usage.status(), "the context usage", message, message_size);
                }
                const size_t prompt = usage.value() > 1 ? usage.value() - 1 : 0;
                if (on_prompted(context, static_cast<uint32_t>(prompt), 0) != 0) {
                    stopped = true;
                }
                prompted = true;
            }
            if (!stopped && !token->empty() &&
                on_piece(context, token->data(), token->size()) != 0) {
                stopped = true;
            }
            if (stopped && generation_status == CompletionStatus::GENERATING) {
                status = completion->abort();
                if (status != ANET_ACCEL_SUCCESS) {
                    return status_failed(status, "the answer could not be stopped", message,
                                         message_size);
                }
            }
            if (generation_status != CompletionStatus::GENERATING) {
                *pieces = count;
                if (stopped || generation_status == CompletionStatus::ABORTED) {
                    *end = ANET_CARD_END_ABORTED;
                } else if (generation_status == CompletionStatus::MAX_TOKENS_REACHED) {
                    *end = ANET_CARD_END_MAX_TOKENS;
                } else {
                    *end = ANET_CARD_END_LOGICAL;
                }
                break;
            }
        }
    } catch (const anet_accel_rt_error &error) {
        return status_failed(error.status(), "the answer failed", message, message_size);
    } catch (const std::exception &error) {
        return fail(ANET_CARD_RUNTIME_ERROR, message, message_size,
                    std::string("the answer failed: ") + error.what());
    }
    return ANET_CARD_OK;
}

extern "C" void anet_card_vlm_close(anet_card_vision_model *model) {
    delete model;
}
