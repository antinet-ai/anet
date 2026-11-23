// The card runtime's C++ inference API behind the C interface of bridge.h (specs/0088, Design).
// Built by the crate's build script against one runtime line, named by ANET_NPU_CARD_LINE.

#include "bridge.h"

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/anet_accel_rt_common.hpp"
#include "anet_accel/buffer.hpp"
#include "anet_accel/device.hpp"
#include "anet_accel/expected.hpp"
#include "anet_accel/hef.hpp"
#include "anet_accel/infer_model.hpp"
#include "anet_accel/vdevice.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#if !defined(ANET_NPU_CARD_LINE) || (ANET_NPU_CARD_LINE != 4 && ANET_NPU_CARD_LINE != 5)
#error "ANET_NPU_CARD_LINE must be 4 or 5"
#endif

using namespace anet_accel_rt;

struct anet_card_model {
    std::unique_ptr<VDevice> device;
    std::shared_ptr<InferModel> infer_model;
    std::unique_ptr<ConfiguredInferModel> configured;
    std::vector<std::string> input_names;
    std::vector<std::string> output_names;
    std::vector<size_t> input_bytes;
    std::vector<size_t> output_bytes;
};

namespace {

// One inference waits at most this long for the card.
constexpr std::chrono::milliseconds RUN_TIMEOUT(10000);

int fail(int code, char *message, size_t message_size, const std::string &text) {
    if (message != nullptr && message_size > 0) {
        std::snprintf(message, message_size, "%s", text.c_str());
    }
    return code;
}

std::string status_text(anet_accel_status status) {
    const char *text = anet_accel_get_status_message(status);
    return std::string(text != nullptr ? text : "unknown status") + " (status " +
           std::to_string(static_cast<int>(status)) + ")";
}

void append_json_string(std::string &out, const std::string &value) {
    out.push_back('"');
    for (unsigned char character : value) {
        switch (character) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (character < 0x20) {
                char escaped[8];
                std::snprintf(escaped, sizeof(escaped), "\\u%04x", character);
                out += escaped;
            } else {
                out.push_back(static_cast<char>(character));
            }
        }
    }
    out.push_back('"');
}

char *copy_out(const std::string &value) {
    char *copy = static_cast<char *>(std::malloc(value.size() + 1));
    if (copy != nullptr) {
        std::memcpy(copy, value.c_str(), value.size() + 1);
    }
    return copy;
}

std::string architecture_name(anet_accel_device_architecture_t architecture) {
    return AnetAccelRTCommon::get_device_arch_str(architecture);
}

Expected<std::vector<anet_accel_device_architecture_t>> compiled_for(const Hef &hef) {
#if ANET_NPU_CARD_LINE == 5
    return hef.get_compatible_device_archs();
#else
    auto architecture = hef.get_hef_device_arch();
    if (!architecture) {
        return make_unexpected(architecture.status());
    }
    return std::vector<anet_accel_device_architecture_t>{architecture.value()};
#endif
}

// A stream's description: frames are height × width × features; an output whose values are
// detections after on-card suppression is described by its count alone.
bool append_stream(std::string &out, const anet_accel_vstream_info_t &info, std::string &error) {
    anet_accel_format_t user_format = info.format;
    user_format.type = ANET_ACCEL_FORMAT_TYPE_FLOAT32;
    size_t frame_bytes = 0;
    anet_accel_vstream_info_t copy = info;
    anet_accel_status status = anet_accel_get_vstream_frame_size(&copy, &user_format, &frame_bytes);
    if (status != ANET_ACCEL_SUCCESS) {
        error = std::string("the frame size of stream ") + info.name + " is unknown: " +
                status_text(status);
        return false;
    }
    size_t elements = frame_bytes / sizeof(float);
    out += "{\"name\":";
    append_json_string(out, info.name);
    out += ",\"shape\":[";
    if (AnetAccelRTCommon::is_nms(info.format.order)) {
        out += std::to_string(elements);
    } else {
        out += std::to_string(info.shape.height) + "," + std::to_string(info.shape.width) + "," +
               std::to_string(info.shape.features);
    }
    out += "],\"elements\":" + std::to_string(elements) + ",\"native\":";
    append_json_string(out, AnetAccelRTCommon::get_format_type_str(info.format.type));
    out += "}";
    return true;
}

bool append_streams(std::string &out, const std::vector<anet_accel_vstream_info_t> &infos,
                    std::string &error) {
    out += "[";
    for (size_t index = 0; index < infos.size(); ++index) {
        if (index > 0) {
            out += ",";
        }
        if (!append_stream(out, infos[index], error)) {
            return false;
        }
    }
    out += "]";
    return true;
}

Expected<Hef> parse(const void *bytes, size_t size) {
    // The runtime takes a non-const view and copies the bytes; it never writes through it.
    return Hef::create(MemoryView(const_cast<void *>(bytes), size));
}

} // namespace

extern "C" int anet_card_scan(char **cards_json, char *message, size_t message_size) {
    auto device_ids = Device::scan();
    if (!device_ids) {
        return fail(ANET_CARD_NO_CARD, message, message_size,
                    "the cards could not be listed: " + status_text(device_ids.status()));
    }
    std::string out = "[";
    bool first = true;
    for (const auto &device_id : device_ids.value()) {
        auto device = Device::create(device_id);
        if (!device) {
            return fail(ANET_CARD_RUNTIME_ERROR, message, message_size,
                        "card " + device_id + " could not be opened: " +
                            status_text(device.status()));
        }
        auto architecture = device.value()->get_architecture();
        if (!architecture) {
            return fail(ANET_CARD_RUNTIME_ERROR, message, message_size,
                        "the architecture of card " + device_id + " is unknown: " +
                            status_text(architecture.status()));
        }
        if (!first) {
            out += ",";
        }
        first = false;
        append_json_string(out, architecture_name(architecture.value()));
    }
    out += "]";
    *cards_json = copy_out(out);
    if (*cards_json == nullptr) {
        return fail(ANET_CARD_RUNTIME_ERROR, message, message_size, "out of memory");
    }
    return ANET_CARD_OK;
}

extern "C" int anet_card_describe(const void *bytes, size_t size, char **description_json,
                                  char *message, size_t message_size) {
    auto hef = parse(bytes, size);
    if (!hef) {
        return fail(ANET_CARD_NOT_A_COMPILED_MODEL, message, message_size,
                    "the file is not a compiled model: " + status_text(hef.status()));
    }
    auto architectures = compiled_for(hef.value());
    if (!architectures) {
        return fail(ANET_CARD_NOT_A_COMPILED_MODEL, message, message_size,
                    "the model names no card architecture: " + status_text(architectures.status()));
    }
    auto inputs = hef.value().get_input_vstream_infos();
    auto outputs = hef.value().get_output_vstream_infos();
    if (!inputs || !outputs) {
        return fail(ANET_CARD_NOT_A_COMPILED_MODEL, message, message_size,
                    "the model's streams could not be read: " +
                        status_text(!inputs ? inputs.status() : outputs.status()));
    }
    std::string out = "{\"compiled_for\":[";
    for (size_t index = 0; index < architectures.value().size(); ++index) {
        if (index > 0) {
            out += ",";
        }
        append_json_string(out, architecture_name(architectures.value()[index]));
    }
    out += "],\"inputs\":";
    std::string error;
    if (!append_streams(out, inputs.value(), error)) {
        return fail(ANET_CARD_NOT_A_COMPILED_MODEL, message, message_size, error);
    }
    out += ",\"outputs\":";
    if (!append_streams(out, outputs.value(), error)) {
        return fail(ANET_CARD_NOT_A_COMPILED_MODEL, message, message_size, error);
    }
    out += "}";
    *description_json = copy_out(out);
    if (*description_json == nullptr) {
        return fail(ANET_CARD_RUNTIME_ERROR, message, message_size, "out of memory");
    }
    return ANET_CARD_OK;
}

extern "C" int anet_card_open(const void *bytes, size_t size, anet_card_model **model,
                              char **card_json, char *message, size_t message_size) {
    auto device = VDevice::create();
    if (!device) {
        return fail(ANET_CARD_NO_CARD, message, message_size,
                    "no card could be opened: " + status_text(device.status()));
    }
    auto physical = device.value()->get_physical_devices();
    if (!physical || physical.value().empty()) {
        return fail(ANET_CARD_NO_CARD, message, message_size, "the opened device holds no card");
    }
    auto architecture = physical.value().front().get().get_architecture();
    if (!architecture) {
        return fail(ANET_CARD_RUNTIME_ERROR, message, message_size,
                    "the card's architecture is unknown: " + status_text(architecture.status()));
    }
    auto infer_model =
        device.value()->create_infer_model(MemoryView(const_cast<void *>(bytes), size));
    if (!infer_model) {
        int code = infer_model.status() == ANET_ACCEL_HEF_NOT_COMPATIBLE_WITH_DEVICE
                       ? ANET_CARD_WRONG_ARCHITECTURE
                       : ANET_CARD_RUNTIME_ERROR;
        return fail(code, message, message_size,
                    "the model does not load on the card (" +
                        architecture_name(architecture.value()) +
                        "): " + status_text(infer_model.status()));
    }
    auto handle = std::make_unique<anet_card_model>();
    handle->infer_model = infer_model.value();
    handle->infer_model->set_batch_size(1);
    for (auto &input : handle->infer_model->inputs()) {
        auto stream = handle->infer_model->input(input.name());
        if (!stream) {
            return fail(ANET_CARD_RUNTIME_ERROR, message, message_size,
                        "input " + input.name() + ": " + status_text(stream.status()));
        }
        stream.value().set_format_type(ANET_ACCEL_FORMAT_TYPE_FLOAT32);
    }
    for (auto &output : handle->infer_model->outputs()) {
        auto stream = handle->infer_model->output(output.name());
        if (!stream) {
            return fail(ANET_CARD_RUNTIME_ERROR, message, message_size,
                        "output " + output.name() + ": " + status_text(stream.status()));
        }
        stream.value().set_format_type(ANET_ACCEL_FORMAT_TYPE_FLOAT32);
    }
    auto configured = handle->infer_model->configure();
    if (!configured) {
        return fail(ANET_CARD_RUNTIME_ERROR, message, message_size,
                    "the model could not be configured on the card: " +
                        status_text(configured.status()));
    }
    handle->configured = std::make_unique<ConfiguredInferModel>(configured.release());
    for (auto &input : handle->infer_model->inputs()) {
        handle->input_names.push_back(input.name());
        handle->input_bytes.push_back(input.get_frame_size());
    }
    for (auto &output : handle->infer_model->outputs()) {
        handle->output_names.push_back(output.name());
        handle->output_bytes.push_back(output.get_frame_size());
    }
    handle->device = device.release();
    std::string card;
    append_json_string(card, architecture_name(architecture.value()));
    *card_json = copy_out(card);
    if (*card_json == nullptr) {
        return fail(ANET_CARD_RUNTIME_ERROR, message, message_size, "out of memory");
    }
    *model = handle.release();
    return ANET_CARD_OK;
}

namespace {

// Binds each buffer to the stream of its name, after checking that the names are the model's
// streams, each once, and that each buffer holds exactly one frame: the runtime reads and writes
// whole frames, so a buffer of any other size would be overrun.
template <typename Pointer>
int bind_all(ConfiguredInferModel::Bindings &bindings, bool is_input,
             const std::vector<std::string> &model_names, const std::vector<size_t> &model_bytes,
             const char *const *names, Pointer const *buffers, const size_t *bytes, size_t count,
             char *message, size_t message_size) {
    const char *kind = is_input ? "input" : "output";
    if (count != model_names.size()) {
        return fail(ANET_CARD_RUNTIME_ERROR, message, message_size,
                    std::to_string(count) + " " + kind + " buffers for a model with " +
                        std::to_string(model_names.size()));
    }
    std::vector<bool> bound(model_names.size(), false);
    for (size_t index = 0; index < count; ++index) {
        const std::string name(names[index]);
        size_t position = 0;
        while (position < model_names.size() && model_names[position] != name) {
            ++position;
        }
        if (position == model_names.size() || bound[position]) {
            return fail(ANET_CARD_RUNTIME_ERROR, message, message_size,
                        std::string(kind) + " " + name +
                            (position == model_names.size() ? " is not a stream of the model"
                                                            : " is given twice"));
        }
        bound[position] = true;
        if (bytes[index] != model_bytes[position]) {
            return fail(ANET_CARD_RUNTIME_ERROR, message, message_size,
                        std::string(kind) + " " + name + " holds " + std::to_string(bytes[index]) +
                            " bytes; the card's frame is " + std::to_string(model_bytes[position]));
        }
        auto stream = is_input ? bindings.input(name) : bindings.output(name);
        if (!stream) {
            return fail(ANET_CARD_RUNTIME_ERROR, message, message_size,
                        std::string(kind) + " " + name + ": " + status_text(stream.status()));
        }
        anet_accel_status status = stream.value().set_buffer(
            MemoryView(const_cast<float *>(buffers[index]), bytes[index]));
        if (status != ANET_ACCEL_SUCCESS) {
            return fail(ANET_CARD_RUNTIME_ERROR, message, message_size,
                        std::string(kind) + " " + name + ": " + status_text(status));
        }
    }
    return ANET_CARD_OK;
}

} // namespace

extern "C" int anet_card_run(anet_card_model *model, const char *const *input_names,
                             const float *const *inputs, const size_t *input_bytes,
                             size_t input_count, const char *const *output_names,
                             float *const *outputs, const size_t *output_bytes,
                             size_t output_count, char *message, size_t message_size) {
    auto bindings = model->configured->create_bindings();
    if (!bindings) {
        return fail(ANET_CARD_RUNTIME_ERROR, message, message_size,
                    "the bindings could not be made: " + status_text(bindings.status()));
    }
    int code = bind_all(bindings.value(), true, model->input_names, model->input_bytes,
                        input_names, inputs, input_bytes, input_count, message, message_size);
    if (code != ANET_CARD_OK) {
        return code;
    }
    code = bind_all(bindings.value(), false, model->output_names, model->output_bytes, output_names,
                    outputs, output_bytes, output_count, message, message_size);
    if (code != ANET_CARD_OK) {
        return code;
    }
    anet_accel_status status = model->configured->run(bindings.value(), RUN_TIMEOUT);
    if (status != ANET_ACCEL_SUCCESS) {
        return fail(ANET_CARD_RUNTIME_ERROR, message, message_size,
                    "the inference failed: " + status_text(status));
    }
    return ANET_CARD_OK;
}

extern "C" void anet_card_close(anet_card_model *model) {
    delete model;
}

extern "C" void anet_card_free_string(char *string) {
    std::free(string);
}
