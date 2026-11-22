// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <filesystem>

#include "anet_lm/video_generation/text2video_pipeline.hpp"
#include "py_utils.hpp"
#include "tokenizer/tokenizers_path.hpp"

namespace py = pybind11;
namespace pyutils = ov::anet_lm::pybind::utils;

void init_video_generation_pipelines(py::module_& m) {
    py::class_<ov::anet_lm::VideoGenerationPerfMetrics, ov::anet_lm::ImageGenerationPerfMetrics>(m, "VideoGenerationPerfMetrics")
        .def(py::init<>());

    py::class_<ov::anet_lm::VideoGenerationConfig>(m, "VideoGenerationConfig")
        .def(py::init<>())
        .def_readwrite("guidance_rescale", &ov::anet_lm::VideoGenerationConfig::guidance_rescale)
        .def_readwrite("num_frames", &ov::anet_lm::VideoGenerationConfig::num_frames)
        .def_readwrite("frame_rate", &ov::anet_lm::VideoGenerationConfig::frame_rate)
        .def_readwrite("num_videos_per_prompt", &ov::anet_lm::VideoGenerationConfig::num_videos_per_prompt)
        .def_readwrite("negative_prompt", &ov::anet_lm::VideoGenerationConfig::negative_prompt)
        .def_readwrite("generator", &ov::anet_lm::VideoGenerationConfig::generator)
        .def_readwrite("guidance_scale", &ov::anet_lm::VideoGenerationConfig::guidance_scale)
        .def_readwrite("height", &ov::anet_lm::VideoGenerationConfig::height)
        .def_readwrite("width", &ov::anet_lm::VideoGenerationConfig::width)
        .def_readwrite("num_inference_steps", &ov::anet_lm::VideoGenerationConfig::num_inference_steps)
        .def_readwrite("max_sequence_length", &ov::anet_lm::VideoGenerationConfig::max_sequence_length)
        .def_readwrite("taylorseer_config", &ov::anet_lm::VideoGenerationConfig::taylorseer_config)
        .def_readwrite("adapters", &ov::anet_lm::VideoGenerationConfig::adapters);

    py::class_<ov::anet_lm::VideoGenerationResult>(m, "VideoGenerationResult")
        .def_readonly("video", &ov::anet_lm::VideoGenerationResult::video)
        .def_readonly("perf_metrics", &ov::anet_lm::VideoGenerationResult::performance_stat);

    py::class_<ov::anet_lm::Text2VideoPipeline>(m, "Text2VideoPipeline")
        .def(py::init([](const std::filesystem::path& models_path) {
                 ScopedVar env_manager(pyutils::anet_lm_tokenizers_module_path());
                 return std::make_unique<ov::anet_lm::Text2VideoPipeline>(models_path);
             }),
             py::arg("models_path"))
        .def(
            py::init([](const std::filesystem::path& models_path, const std::string& device, const py::kwargs& kwargs) {
                ScopedVar env_manager(pyutils::anet_lm_tokenizers_module_path());
                return std::make_unique<ov::anet_lm::Text2VideoPipeline>(models_path,
                                                                       device,
                                                                       pyutils::kwargs_to_any_map(kwargs));
            }),
            py::arg("models_path"),
            py::arg("device"))
        .def("get_generation_config",
             &ov::anet_lm::Text2VideoPipeline::get_generation_config,
             py::return_value_policy::copy)
        .def("set_generation_config", &ov::anet_lm::Text2VideoPipeline::set_generation_config, py::arg("config"))
        .def("reshape",
             &ov::anet_lm::Text2VideoPipeline::reshape,
             py::arg("num_videos_per_prompt"),
             py::arg("num_frames"),
             py::arg("height"),
             py::arg("width"),
             py::arg("guidance_scale"))
        .def(
            "compile",
            [](ov::anet_lm::Text2VideoPipeline& pipe, const std::string& device, const py::kwargs& kwargs) {
                auto properties = pyutils::kwargs_to_any_map(kwargs);
                py::gil_scoped_release rel;
                pipe.compile(device, properties);
            },
            py::arg("device"))
        .def(
            "compile",
            [](ov::anet_lm::Text2VideoPipeline& pipe,
               const std::string& text_encode_device,
               const std::string& denoise_device,
               const std::string& vae_device,
               const py::kwargs& kwargs) {
                auto properties = pyutils::kwargs_to_any_map(kwargs);
                py::gil_scoped_release rel;
                pipe.compile(text_encode_device, denoise_device, vae_device, properties);
            },
            py::arg("text_encode_device"),
            py::arg("denoise_device"),
            py::arg("vae_device"))
        .def(
            "generate",
            [](ov::anet_lm::Text2VideoPipeline& pipe, const std::string& prompt, const py::kwargs& kwargs) {
                auto properties = pyutils::kwargs_to_any_map(kwargs);
                ov::anet_lm::VideoGenerationResult result;
                {
                    py::gil_scoped_release rel;
                    result = pipe.generate(prompt, properties);
                }
                return result;
            },
            py::arg("prompt"));
}
