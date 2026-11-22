// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0


#include <filesystem>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include <pybind11/stl/filesystem.h>
#include <pybind11/functional.h>

#include "anet_lm/visual_language/pipeline.hpp"
#include "anet_lm/visual_language/perf_metrics.hpp"
#include "anet_lm/visual_language/video_metadata.hpp"
#include "tokenizer/tokenizers_path.hpp"
#include "py_utils.hpp"
#include "bindings_utils.hpp"

namespace py = pybind11;
namespace pyutils = ov::anet_lm::pybind::utils;
namespace common_utils = ov::anet_lm::common_bindings::utils;

auto vlm_generate_description = R"(
    Generates sequences for VLMs.
)";

auto vlm_generate_prompt_param = R"(
    :param prompt: Input prompt
    :type prompt: str
    For using image and video tags in prompt, see:
    https://openvinotoolkit.github.io/anet-lm/docs/use-cases/visual-processing/#use-image-or-video-tags-in-prompt
)";

auto vlm_generate_history_param = R"(
    :param history: Chat history
    :type history: ChatHistory
    For using image and video tags in prompt, see:
    https://openvinotoolkit.github.io/anet-lm/docs/use-cases/visual-processing/#use-image-or-video-tags-in-prompt
)";

auto vlm_generate_common_params = R"(
    :param images: image or list of images
    :type images: list[ov.Tensor] or ov.Tensor

    :param videos: list of frames
    :type videos: list[ov.Tensor]

    :param audios: audio tensors to be prepended to the prompt (for multimodal models supporting audio input)
    :type audios: list[ov.Tensor]

    :param generation_config: generation_config
    :type generation_config: GenerationConfig or a dict

    :param streamer: streamer either as a lambda with a boolean returning flag whether generation should be stopped
    :type streamer: Callable[[str], bool], ov.anet_lm.StreamerBase

    :param audio_streamer: callback or OmniSpeechStreamerBase to receive audio chunks during speech generation.
        Lambda receives ov.Tensor [1, 1, N_samples] and returns StreamingStatus (or bool/None).
    :type audio_streamer: Callable[[ov.Tensor], StreamingStatus | bool | None], ov.anet_lm.OmniSpeechStreamerBase

    :param audio_chunk_frames: number of codec frames per streaming chunk (default 4 = ~297ms). Must be >= 1.
        Smaller values lower time-to-first-audio but risk running slower than real time (1 frame is ~1.36x on GPU).
        Ignored when audio_streamer is not provided.
    :type audio_chunk_frames: int

    :param kwargs: arbitrary keyword arguments with keys corresponding to GenerationConfig fields.
    :type kwargs: dict

    :return: return results in decoded form
    :rtype: VLMDecodedResults
)";

auto vlm_generate_kwargs_param = R"(
    :param kwargs: arbitrary keyword arguments with keys corresponding to generate params.

    Expected parameters list:
    image: ov.Tensor - input image,
    images: list[ov.Tensor] - input images,
    videos: list[ov.Tensor] - input videos,
    audios: list[ov.Tensor] - audio tensors to be prepended to the prompt (for multimodal models supporting audio input),
    videos_metadata: list[VideoMetadata] - metadata for each video,
    generation_config: GenerationConfig,
    streamer: Callable[[str], bool], ov.anet_lm.StreamerBase - streamer either as a lambda with a boolean returning flag whether generation should be stopped,
    audio_streamer: Callable[[ov.Tensor], StreamingStatus | bool | None] or OmniSpeechStreamerBase - callback to receive audio chunks during speech generation,
    audio_chunk_frames: int - number of codec frames per streaming chunk (default 4, must be >= 1). Ignored when audio_streamer is not provided.

    :return: return results in decoded form
    :rtype: VLMDecodedResults
)";

auto vlm_generate_prompt_docstring = std::string(vlm_generate_description) +
    std::string(vlm_generate_prompt_param) +
    std::string(vlm_generate_common_params);

auto vlm_generate_history_docstring = std::string(vlm_generate_description) +
    std::string(vlm_generate_history_param) +
    std::string(vlm_generate_common_params);

auto vlm_generate_prompt_kwargs_docstring = std::string(vlm_generate_description) +
    std::string(vlm_generate_prompt_param) +
    std::string(vlm_generate_kwargs_param);

auto vlm_generate_history_kwargs_docstring = std::string(vlm_generate_description) +
    std::string(vlm_generate_history_param) +
    std::string(vlm_generate_kwargs_param);

auto raw_perf_metrics_docstring = R"(
    Structure with VLM specific raw performance metrics for each generation before any statistics are calculated.

    :param prepare_embeddings_durations: Durations of embeddings preparation.
    :type prepare_embeddings_durations: list[MicroSeconds]

    :param vision_encoding_durations: Durations of vision encoding.
    :type vision_encoding_durations: list[MicroSeconds]

    :param audio_encoding_durations: Durations of audio encoding.
    :type audio_encoding_durations: list[MicroSeconds]

    :param text_embedding_durations: Durations of text embedding.
    :type text_embedding_durations: list[MicroSeconds]

    :param per_image_slice_counts: Number of image slices processed for each input image.
    :type per_image_slice_counts: list[int]
)";

auto perf_metrics_docstring = R"(
    Structure with raw performance metrics for each generation before any statistics are calculated.

    :param get_prepare_embeddings_duration: Returns mean and standard deviation of embeddings preparation duration in milliseconds
    :type get_prepare_embeddings_duration: MeanStdPair

    :param get_vision_encoding_duration: Returns mean and standard deviation of vision encoding duration in milliseconds
    :type get_vision_encoding_duration: MeanStdPair

    :param get_audio_encoding_duration: Returns mean and standard deviation of audio encoding duration in milliseconds
    :type get_audio_encoding_duration: MeanStdPair

    :param get_text_embedding_duration: Returns mean and standard deviation of text embedding duration in milliseconds
    :type get_text_embedding_duration: MeanStdPair

    :param get_total_image_slice_count: Total number of image slices produced for the request.
    :type get_total_image_slice_count: int

    :param vlm_raw_metrics: VLM specific raw metrics
    :type VLMRawPerfMetrics:
)";

auto decoded_results_docstring = R"(
    Structure to store resulting batched text outputs and scores for each batch.
    The first num_return_sequences elements correspond to the first batch element.

    Parameters:
    texts:            vector of resulting sequences.
    scores:           scores for each sequence.
    metrics:          performance metrics with tpot, ttft, etc. of type anet_lm.VLMPerfMetrics.
)";

auto video_metadata_docstring = R"(
    Structure with metadata describing the original video source.
    Controls video frames sampling before encoding.

    :param fps: Frame rate of the original video in frames per second. 0 means unknown.
    :type fps: float

    :param frames_indices: Indices of frames to sample from the provided video tensor.
    When empty (default), model-specific sampling is applied if defined, otherwise all frames are processed.
    When non-empty, only the specified frames are extracted and model-specific sampling logic is skipped (if any).
    :type frames_indices: list[int]
)";

py::object call_vlm_generate(
    ov::anet_lm::VLMPipeline& pipe,
    const std::string& prompt,
    const std::vector<ov::Tensor>& images,
    const std::vector<ov::Tensor>& videos,
    const ov::anet_lm::GenerationConfig& generation_config,
    const pyutils::PyBindStreamerVariant& py_streamer,
    const py::kwargs& kwargs
) {
    // Route through AnyMap overload when audio kwargs are present, since only the AnyMap path
    // extracts the audio tensors and sets up the speech streamer for the underlying pipeline.
    if (kwargs.contains("audios") || kwargs.contains("audio_streamer")) {
        auto map = pyutils::kwargs_to_any_map(kwargs);
        if (!images.empty()) {
            map[ov::anet_lm::images.name()] = images;
        }
        if (!videos.empty()) {
            map[ov::anet_lm::videos.name()] = videos;
        }
        map["generation_config"] = generation_config;
        ov::anet_lm::StreamerVariant streamer = pyutils::pystreamer_to_streamer(py_streamer);
        if (!std::holds_alternative<std::monostate>(streamer)) {
            map.insert(ov::anet_lm::streamer(std::move(streamer)));
        }
        ov::anet_lm::VLMDecodedResults res;
        {
            py::gil_scoped_release rel;
            res = pipe.generate(prompt, map);
        }
        return py::cast(res);
    }

    auto updated_config = pyutils::update_config_from_kwargs(generation_config, kwargs);
    ov::anet_lm::StreamerVariant streamer = pyutils::pystreamer_to_streamer(py_streamer);
    const auto videos_metadata = pyutils::get_videos_metadata_from_kwargs(kwargs);
    
    ov::anet_lm::VLMDecodedResults res;
    {
        py::gil_scoped_release rel;
        res = pipe.generate(
            prompt,
            ov::anet_lm::images(images),
            ov::anet_lm::videos(videos),
            ov::anet_lm::videos_metadata(videos_metadata),
            ov::anet_lm::generation_config(updated_config),
            ov::anet_lm::streamer(streamer)
        );
    }
    return py::cast(res);
}

py::object call_vlm_generate_with_chat_history(
    ov::anet_lm::VLMPipeline& pipe,
    const ov::anet_lm::ChatHistory& history,
    const std::vector<ov::Tensor>& images,
    const std::vector<ov::Tensor>& videos,
    const ov::anet_lm::GenerationConfig& generation_config,
    const pyutils::PyBindStreamerVariant& py_streamer,
    const py::kwargs& kwargs
) {
    if (kwargs.contains("audios") || kwargs.contains("audio_streamer")) {
        auto map = pyutils::kwargs_to_any_map(kwargs);
        if (!images.empty()) {
            map[ov::anet_lm::images.name()] = images;
        }
        if (!videos.empty()) {
            map[ov::anet_lm::videos.name()] = videos;
        }
        map["generation_config"] = generation_config;
        ov::anet_lm::StreamerVariant streamer = pyutils::pystreamer_to_streamer(py_streamer);
        if (!std::holds_alternative<std::monostate>(streamer)) {
            map.insert(ov::anet_lm::streamer(std::move(streamer)));
        }
        ov::anet_lm::VLMDecodedResults res;
        {
            py::gil_scoped_release rel;
            res = pipe.generate(history, map);
        }
        return py::cast(res);
    }

    auto updated_config = pyutils::update_config_from_kwargs(generation_config, kwargs);
    ov::anet_lm::StreamerVariant streamer = pyutils::pystreamer_to_streamer(py_streamer);
    const auto videos_metadata = pyutils::get_videos_metadata_from_kwargs(kwargs);

    ov::anet_lm::VLMDecodedResults res;
    {
        py::gil_scoped_release rel;
        res = pipe.generate(
            history,
            ov::anet_lm::images(images),
            ov::anet_lm::videos(videos),
            ov::anet_lm::videos_metadata(videos_metadata),
            ov::anet_lm::generation_config(updated_config),
            ov::anet_lm::streamer(streamer)
        );
    }
    return py::cast(res);
}

void init_video_metadata(py::module_& m) {
    py::class_<ov::anet_lm::VideoMetadata>(m, "VideoMetadata", video_metadata_docstring)
        .def(py::init<>())
        .def_readwrite("fps", &ov::anet_lm::VideoMetadata::fps)
        .def_readwrite("frames_indices", &ov::anet_lm::VideoMetadata::frames_indices);
}

void init_vlm_pipeline(py::module_& m) {
    py::class_<ov::anet_lm::VLMRawPerfMetrics>(m, "VLMRawPerfMetrics", raw_perf_metrics_docstring)
        .def(py::init<>())
        .def_property_readonly("prepare_embeddings_durations", [](const ov::anet_lm::VLMRawPerfMetrics& rw) {
            return common_utils::get_ms(rw, &ov::anet_lm::VLMRawPerfMetrics::prepare_embeddings_durations);
        })
        .def_property_readonly("vision_encoding_durations", [](const ov::anet_lm::VLMRawPerfMetrics& rw) {
            return common_utils::get_ms(rw, &ov::anet_lm::VLMRawPerfMetrics::vision_encoding_durations);
        })
        .def_property_readonly("audio_encoding_durations", [](const ov::anet_lm::VLMRawPerfMetrics& rw) {
            return common_utils::get_ms(rw, &ov::anet_lm::VLMRawPerfMetrics::audio_encoding_durations);
        })
        .def_property_readonly("text_embedding_durations", [](const ov::anet_lm::VLMRawPerfMetrics& rw) {
            return common_utils::get_ms(rw, &ov::anet_lm::VLMRawPerfMetrics::text_embedding_durations);
        })
        .def_readonly("per_image_slice_counts", &ov::anet_lm::VLMRawPerfMetrics::per_image_slice_counts);

    py::class_<ov::anet_lm::VLMPerfMetrics, ov::anet_lm::PerfMetrics>(m, "VLMPerfMetrics", perf_metrics_docstring)
        .def(py::init<>())
        .def("get_prepare_embeddings_duration", &ov::anet_lm::VLMPerfMetrics::get_prepare_embeddings_duration)
        .def("get_vision_encoding_duration", &ov::anet_lm::VLMPerfMetrics::get_vision_encoding_duration)
        .def("get_audio_encoding_duration", &ov::anet_lm::VLMPerfMetrics::get_audio_encoding_duration)
        .def("get_text_embedding_duration", &ov::anet_lm::VLMPerfMetrics::get_text_embedding_duration)
        .def("get_total_image_slice_count", &ov::anet_lm::VLMPerfMetrics::get_total_image_slice_count,
             R"(Returns the total number of image slices processed for the request.
An input image without explicit slicing metadata counts as one slice.)")
        .def_readonly("vlm_raw_metrics", &ov::anet_lm::VLMPerfMetrics::vlm_raw_metrics);

    py::class_<ov::anet_lm::VLMDecodedResults, ov::anet_lm::DecodedResults>(m, "VLMDecodedResults", decoded_results_docstring)
        .def(py::init<>())
        .def_property_readonly("texts", [](const ov::anet_lm::VLMDecodedResults &dr) -> py::typing::List<py::str> { return pyutils::handle_utf8(dr.texts); })
        .def_readonly("scores", &ov::anet_lm::VLMDecodedResults::scores)
        .def_readonly("perf_metrics", &ov::anet_lm::VLMDecodedResults::perf_metrics)
        .def_readonly("intermediate_hidden_states", &ov::anet_lm::VLMDecodedResults::intermediate_hidden_states)
        .def_readonly("full_token_ids", &ov::anet_lm::VLMDecodedResults::full_token_ids)
        .def("__str__", [](const ov::anet_lm::VLMDecodedResults &dr) -> py::str {
            auto valid_utf8_strings = pyutils::handle_utf8(dr.texts);
            py::str res;
            if (valid_utf8_strings.size() == 1)
                return valid_utf8_strings[0];

            for (size_t i = 0; i < valid_utf8_strings.size() - 1; i++) {
                res += py::str(std::to_string(dr.scores[i])) + py::str(": ") + valid_utf8_strings[i] + py::str("\n");
            }
            res += py::str(std::to_string(dr.scores.back())) + py::str(": ") + valid_utf8_strings[valid_utf8_strings.size() - 1];
            return res;
        });

    // Abstract public base. Registered (without a constructor) so that a VLMPipeline can be
    // passed to OmniPipeline's DI constructor as a shared_ptr<VLMPipelineBase>.
    py::class_<ov::anet_lm::VLMPipelineBase, std::shared_ptr<ov::anet_lm::VLMPipelineBase>>(
        m, "VLMPipelineBase", "Abstract base of VLM-style pipelines.");

    py::class_<ov::anet_lm::VLMPipeline, ov::anet_lm::VLMPipelineBase, std::shared_ptr<ov::anet_lm::VLMPipeline>>(m, "VLMPipeline", "This class is used for generation with VLMs")
        .def(py::init([](
            const std::filesystem::path& models_path,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            ScopedVar env_manager(pyutils::anet_lm_tokenizers_module_path());
            ov::AnyMap properties = pyutils::kwargs_to_any_map(kwargs);
            py::gil_scoped_release rel;
            return std::make_unique<ov::anet_lm::VLMPipeline>(models_path, device, properties);
        }),
        py::arg("models_path"), "folder with exported model files",
        py::arg("device"), "device on which inference will be done",
        R"(
            VLMPipeline class constructor.
            models_path (os.PathLike): Path to the folder with exported model files.
            device (str): Device to run the model on (e.g., CPU, GPU). Default is 'CPU'.
            kwargs: Device properties
        )")

        .def(py::init([](
            const ov::anet_lm::ModelsMap& models,
            const ov::anet_lm::Tokenizer& tokenizer,
            const std::filesystem::path& config_dir_path,
            const std::string& device,
            const ov::anet_lm::OptionalGenerationConfig& generation_config,
            const py::kwargs& kwargs
        ) {
            ov::AnyMap properties = pyutils::kwargs_to_any_map(kwargs);
            ov::anet_lm::GenerationConfig config = generation_config.value_or(ov::anet_lm::GenerationConfig());
            py::gil_scoped_release rel;
            return std::make_unique<ov::anet_lm::VLMPipeline>(models, tokenizer, config_dir_path, device, properties, config);
        }),
        py::arg("models"), "map with decrypted models",
        py::arg("tokenizer"), "anet_lm Tokenizers",
        py::arg("config_dir_path"), "Path to folder with model configs",
        py::arg("device"), "device on which inference will be done",
        py::arg("generation_config") = std::nullopt, "generation config",
        R"(
            VLMPipeline class constructor.
            models (dict[str, tuple[str, openvino.Tensor]]): A map where key is model name (e.g. "vision_embeddings", "text_embeddings", "language", "resampler")
            tokenizer (Tokenizer): AnetLm Tokenizers.
            config_dir_path (os.PathLike): Path to folder with model configs.
            device (str): Device to run the model on (e.g., CPU, GPU). Default is 'CPU'.
            generation_config (GenerationConfig | None): Device properties.
            kwargs: Device properties
        )")

        .def("start_chat", [](ov::anet_lm::VLMPipeline& pipe, const std::string& system_message) {
            PyErr_WarnEx(PyExc_DeprecationWarning,
                         "start_chat() / finish_chat() API is deprecated and will be removed in the next major release. "
                         "Please use generate() with ChatHistory argument.",
                         1);
            pipe.start_chat(system_message);
        }, py::arg("system_message") = "")
        .def("finish_chat", [](ov::anet_lm::VLMPipeline& pipe) {
            PyErr_WarnEx(PyExc_DeprecationWarning,
                         "start_chat() / finish_chat() API is deprecated and will be removed in the next major release. "
                         "Please use generate() with ChatHistory argument.",
                         1);
            pipe.finish_chat();
        })
        .def("set_chat_template", &ov::anet_lm::VLMPipeline::set_chat_template, py::arg("chat_template"))
        .def("get_tokenizer", &ov::anet_lm::VLMPipeline::get_tokenizer)
        .def("get_generation_config", &ov::anet_lm::VLMPipeline::get_generation_config, py::return_value_policy::copy)
        .def("set_generation_config", &ov::anet_lm::VLMPipeline::set_generation_config, py::arg("config"))
        .def(
            "generate",
            [](ov::anet_lm::VLMPipeline& pipe,
                const std::string& prompt,
                const std::vector<ov::Tensor>& images,
                const std::vector<ov::Tensor>& videos,
                const ov::anet_lm::GenerationConfig& generation_config,
                const pyutils::PyBindStreamerVariant& streamer,
                const py::kwargs& kwargs
            ) -> py::typing::Union<ov::anet_lm::VLMDecodedResults> {
                return call_vlm_generate(pipe, prompt, images, videos, generation_config, streamer, kwargs);
            },
            py::arg("prompt"), "Input string",
            py::arg("images"), "Input images",
            py::arg("videos"), "Input videos",
            py::arg("generation_config"), "generation_config",
            py::arg("streamer") = std::monostate(), "streamer",
            (vlm_generate_prompt_docstring + std::string(" \n ")).c_str()
        )
        .def(
            "generate",
            [](ov::anet_lm::VLMPipeline& pipe,
                const std::string& prompt,
                const std::vector<ov::Tensor>& images,
                const ov::anet_lm::GenerationConfig& generation_config,
                const pyutils::PyBindStreamerVariant& streamer,
                const py::kwargs& kwargs
            ) -> py::typing::Union<ov::anet_lm::VLMDecodedResults> {
                return call_vlm_generate(pipe, prompt, images, {}, generation_config, streamer, kwargs);
            },
            py::arg("prompt"), "Input string",
            py::arg("images"), "Input images",
            py::arg("generation_config"), "generation_config",
            py::arg("streamer") = std::monostate(), "streamer",
            (vlm_generate_prompt_docstring + std::string(" \n ")).c_str()
        )
        .def(
            "generate",
            [](ov::anet_lm::VLMPipeline& pipe,
                const std::string& prompt,
                const std::vector<ov::Tensor>& videos,
                const ov::anet_lm::GenerationConfig& generation_config,
                const pyutils::PyBindStreamerVariant& streamer,
                const py::kwargs& kwargs
            ) -> py::typing::Union<ov::anet_lm::VLMDecodedResults> {
                return call_vlm_generate(pipe, prompt, {}, videos, generation_config, streamer, kwargs);
            },
            py::arg("prompt"), "Input string",
            py::arg("videos"), "Input videos, each providing multiple frames",
            py::arg("generation_config"), "generation_config",
            py::arg("streamer") = std::monostate(), "streamer",
            (vlm_generate_prompt_docstring + std::string(" \n ")).c_str()
        )
        .def(
            "generate",
            [](ov::anet_lm::VLMPipeline& pipe,
                const std::string& prompt,
                const ov::Tensor& image,
                const ov::anet_lm::GenerationConfig& generation_config,
                const pyutils::PyBindStreamerVariant& streamer,
                const py::kwargs& kwargs
            ) -> py::typing::Union<ov::anet_lm::VLMDecodedResults> {
                return call_vlm_generate(pipe, prompt, {image}, {}, generation_config, streamer, kwargs);
            },
            py::arg("prompt"), "Input string",
            py::arg("image"), "Input image",
            py::arg("generation_config"), "generation_config",
            py::arg("streamer") = std::monostate(), "streamer",
            (vlm_generate_prompt_docstring + std::string(" \n ")).c_str()
        )
        .def(
            "generate",
            [](ov::anet_lm::VLMPipeline& pipe,
               const std::string& prompt,
               const py::kwargs& kwargs
            )  -> py::typing::Union<ov::anet_lm::VLMDecodedResults> {
                auto map = pyutils::kwargs_to_any_map(kwargs);
                ov::anet_lm::VLMDecodedResults res;
                {
                    py::gil_scoped_release rel;
                    res = pipe.generate(prompt, map);
                }
                return py::cast(res);
            },
            py::arg("prompt"), "Input string",
            (vlm_generate_prompt_kwargs_docstring + std::string(" \n ")).c_str()
        )
        .def(
            "generate",
            [](ov::anet_lm::VLMPipeline& pipe,
                const ov::anet_lm::ChatHistory& history,
                const std::vector<ov::Tensor>& images,
                const std::vector<ov::Tensor>& videos,
                const ov::anet_lm::GenerationConfig& generation_config,
                const pyutils::PyBindStreamerVariant& streamer,
                const py::kwargs& kwargs
            ) -> py::typing::Union<ov::anet_lm::VLMDecodedResults> {
                return call_vlm_generate_with_chat_history(pipe, history, images, videos, generation_config, streamer, kwargs);
            },
            py::arg("history"), "Chat history",
            py::arg("images"), "Input images",
            py::arg("videos"), "Input videos",
            py::arg("generation_config"), "generation_config",
            py::arg("streamer") = std::monostate(), "streamer",
            (vlm_generate_history_docstring + std::string(" \n ")).c_str()
        )
        .def(
            "generate",
            [](ov::anet_lm::VLMPipeline& pipe,
                const ov::anet_lm::ChatHistory& history,
                const std::vector<ov::Tensor>& images,
                const ov::anet_lm::GenerationConfig& generation_config,
                const pyutils::PyBindStreamerVariant& streamer,
                const py::kwargs& kwargs
            ) -> py::typing::Union<ov::anet_lm::VLMDecodedResults> {
                return call_vlm_generate_with_chat_history(pipe, history, images, {}, generation_config, streamer, kwargs);
            },
            py::arg("history"), "Chat history",
            py::arg("images"), "Input images",
            py::arg("generation_config"), "generation_config",
            py::arg("streamer") = std::monostate(), "streamer",
            (vlm_generate_history_docstring + std::string(" \n ")).c_str()
        )
        .def(
            "generate",
            [](ov::anet_lm::VLMPipeline& pipe,
                const ov::anet_lm::ChatHistory& history,
                const std::vector<ov::Tensor>& videos,
                const ov::anet_lm::GenerationConfig& generation_config,
                const pyutils::PyBindStreamerVariant& streamer,
                const py::kwargs& kwargs
            ) -> py::typing::Union<ov::anet_lm::VLMDecodedResults> {
                return call_vlm_generate_with_chat_history(pipe, history, {}, videos, generation_config, streamer, kwargs);
            },
            py::arg("history"), "Chat history",
            py::arg("videos"), "Input videos",
            py::arg("generation_config"), "generation_config",
            py::arg("streamer") = std::monostate(), "streamer",
            (vlm_generate_history_docstring + std::string(" \n ")).c_str()
        )
        .def(
            "generate",
            [](ov::anet_lm::VLMPipeline& pipe,
               const ov::anet_lm::ChatHistory& history,
               const py::kwargs& kwargs
            )  -> py::typing::Union<ov::anet_lm::VLMDecodedResults> {
                auto map = pyutils::kwargs_to_any_map(kwargs);
                ov::anet_lm::VLMDecodedResults res;
                {
                    py::gil_scoped_release rel;
                    res = pipe.generate(history, map);
                }
                return py::cast(res);
            },
            py::arg("history"), "Chat history",
            (vlm_generate_history_kwargs_docstring + std::string(" \n ")).c_str()
        );
}
