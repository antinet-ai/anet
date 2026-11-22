// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#define PYBIND11_DETAILED_ERROR_MESSAGES

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>

#include "anet_lm/omni/speech_streamer_base.hpp"
#include "anet_lm/streamer_base.hpp"
#include "anet_lm/llm_pipeline.hpp"
#include "anet_lm/json_container.hpp"
#include "anet_lm/visual_language/video_metadata.hpp"

namespace py = pybind11;
using ov::anet_lm::StreamerBase;

namespace ov::anet_lm::pybind::utils {

// When StreamerVariant is used utf-8 decoding is done by pybind and can lead to exception on incomplete texts.
// Therefore strings decoding should be handled with PyUnicode_DecodeUTF8(..., "replace") to not throw errors.
using PyBindStreamerVariant = std::variant<
    std::function<std::optional<uint16_t>(py::str)>,
    std::shared_ptr<StreamerBase>,
    std::monostate>;

ov::anet_lm::StructuredOutputConfig::CompoundGrammar py_obj_to_structural_tag(const py::object& py_obj);

template <class... Ts>
struct overloaded : Ts... {
    using Ts::operator()...;
};
template <class... Ts>
overloaded(Ts...) -> overloaded<Ts...>;

py::list handle_utf8(const std::vector<std::string>& decoded_res);

py::str handle_utf8(const std::string& text);

ov::AnyMap properties_to_any_map(const std::map<std::string, py::object>& properties);

ov::AnyMap kwargs_to_any_map(const py::kwargs& kwargs);

std::filesystem::path anet_lm_tokenizers_module_path();

std::vector<ov::anet_lm::VideoMetadata> get_videos_metadata_from_kwargs(const py::kwargs& kwargs);

std::vector<std::vector<ov::anet_lm::VideoMetadata>> get_videos_metadata_batches_from_kwargs(const py::kwargs& kwargs);

ov::anet_lm::GenerationConfig update_config_from_kwargs(ov::anet_lm::GenerationConfig config, const py::kwargs& kwargs);

ov::anet_lm::StreamerVariant pystreamer_to_streamer(const PyBindStreamerVariant& py_streamer);

using PyBindOmniSpeechStreamerVariant = std::variant<
    std::function<std::optional<uint16_t>(ov::Tensor)>,
    std::shared_ptr<ov::anet_lm::OmniSpeechStreamerBase>,
    std::monostate>;

ov::anet_lm::OmniSpeechStreamerVariant py_speech_streamer_to_streamer(const PyBindOmniSpeechStreamerVariant& py_streamer);

ov::AnyMap py_object_to_any_map(const py::object& py_obj);

ov::anet_lm::JsonContainer py_object_to_json_container(const py::object& obj);

py::object json_container_to_py_object(const ov::anet_lm::JsonContainer& container);

/**
 * Executes callable with ChatHistory vector and automatically 
 * syncs modifications (e.g. internal state) back to Python objects.
 */
template<typename Callable>
auto call_and_sync_py_chat_histories(py::list py_histories, Callable&& callable) {
    std::vector<ov::anet_lm::ChatHistory*> py_history_ptrs;
    py_history_ptrs.reserve(py_histories.size());
    
    for (auto item : py_histories) {
        py_history_ptrs.push_back(&item.cast<ov::anet_lm::ChatHistory&>());
    }
    
    std::vector<ov::anet_lm::ChatHistory> cpp_histories;
    cpp_histories.reserve(py_history_ptrs.size());
    
    for (auto* ptr : py_history_ptrs) {
        cpp_histories.push_back(*ptr);
    }
    
    auto result = callable(cpp_histories);
    
    for (size_t i = 0; i < py_history_ptrs.size(); ++i) {
        *py_history_ptrs[i] = cpp_histories[i];
    }
    
    return result;
}

}  // namespace ov::anet_lm::pybind::utils
