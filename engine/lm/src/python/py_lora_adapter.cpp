// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <filesystem>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include <pybind11/stl/filesystem.h>
#include <pybind11/functional.h>

#include "py_utils.hpp"

namespace py = pybind11;

void init_lora_adapter(py::module_& m) {
    py::class_<ov::anet_lm::Adapter>(m, "Adapter", "Immutable LoRA Adapter that carries the adaptation matrices and serves as unique adapter identifier.")
        .def(py::init<>())
        .def(py::init([](
            const std::filesystem::path& path
        ) {
            return ov::anet_lm::Adapter(path);
        }),
        py::arg("path"), "path",
        R"(
            Immutable LoRA Adapter that carries the adaptation matrices and serves as unique adapter identifier.
            path (os.PathLike): Path to adapter file in safetensors format.
        )")
        .def(py::init([](
            const ov::Tensor& safetensor
        ) {
            return ov::anet_lm::Adapter(safetensor);
        }),
        py::arg("safetensor"), "ov::Tensor with pre-read LoRA Adapter safetensor",
        R"(
            Immutable LoRA Adapter that carries the adaptation matrices and serves as unique adapter identifier.
            safetensor (ov.Tensor): Pre-read LoRA Adapter safetensor.
        )")
        .def(
            "__bool__",
            [](ov::anet_lm::Adapter& self
            ) {
                return bool(self);
            });

    auto adapter_config = py::class_<ov::anet_lm::AdapterConfig>(m, "AdapterConfig", "Adapter config that defines a combination of LoRA adapters with blending parameters.");
    py::enum_<ov::anet_lm::AdapterConfig::Mode>(adapter_config, "Mode")
        .value("MODE_AUTO", ov::anet_lm::AdapterConfig::Mode::MODE_AUTO)
        .value("MODE_DYNAMIC", ov::anet_lm::AdapterConfig::Mode::MODE_DYNAMIC)
        .value("MODE_STATIC_RANK", ov::anet_lm::AdapterConfig::Mode::MODE_STATIC_RANK)
        .value("MODE_STATIC", ov::anet_lm::AdapterConfig::Mode::MODE_STATIC)
        .value("MODE_FUSE", ov::anet_lm::AdapterConfig::Mode::MODE_FUSE);

    adapter_config.def(py::init([](
         ov::anet_lm::AdapterConfig::Mode mode) {
            return std::make_unique<ov::anet_lm::AdapterConfig>(mode);
        }),
        py::arg_v("mode", ov::anet_lm::AdapterConfig::Mode::MODE_AUTO, "AdapterConfig.Mode.MODE_AUTO"));

    adapter_config.def(py::init([](
        const ov::anet_lm::Adapter& adapter,
        float alpha,
         ov::anet_lm::AdapterConfig::Mode mode) {
            return std::make_unique<ov::anet_lm::AdapterConfig>(adapter, alpha, mode);
        }),
        py::arg("adapter"),
        py::arg("alpha"),
        py::arg_v("mode", ov::anet_lm::AdapterConfig::Mode::MODE_AUTO, "AdapterConfig.Mode.MODE_AUTO"));

    adapter_config.def(py::init([](
        const ov::anet_lm::Adapter& adapter,
        ov::anet_lm::AdapterConfig::Mode mode) {
            return std::make_unique<ov::anet_lm::AdapterConfig>(adapter, mode);
        }),
        py::arg("adapter"),
        py::arg_v("mode", ov::anet_lm::AdapterConfig::Mode::MODE_AUTO, "AdapterConfig.Mode.MODE_AUTO"));

    adapter_config.def(py::init([](
        const std::vector<ov::anet_lm::Adapter>& adapters,
        ov::anet_lm::AdapterConfig::Mode mode) {
            return std::make_unique<ov::anet_lm::AdapterConfig>(adapters, mode);
        }),
        py::arg("adapters"),
        py::arg_v("mode", ov::anet_lm::AdapterConfig::Mode::MODE_AUTO, "AdapterConfig.Mode.MODE_AUTO"));

    adapter_config.def(py::init([](
        const std::vector<std::pair<ov::anet_lm::Adapter, float>>& adapters,
        ov::anet_lm::AdapterConfig::Mode mode) {
            return std::make_unique<ov::anet_lm::AdapterConfig>(adapters, mode);
        }),
        py::arg("adapters"),
        py::arg_v("mode", ov::anet_lm::AdapterConfig::Mode::MODE_AUTO, "AdapterConfig.Mode.MODE_AUTO"));
    adapter_config.def(
        "__bool__",
        [](ov::anet_lm::AdapterConfig& self
        ) {
            return bool(self);
        });

    adapter_config.def("set_alpha", &ov::anet_lm::AdapterConfig::set_alpha, py::arg("adapter"), py::arg("alpha"));
    adapter_config.def("get_alpha", &ov::anet_lm::AdapterConfig::get_alpha, py::arg("adapter"));
    adapter_config.def("remove", &ov::anet_lm::AdapterConfig::remove, py::arg("adapter"));
    adapter_config.def("get_adapters", &ov::anet_lm::AdapterConfig::get_adapters);
    adapter_config.def("add", static_cast<ov::anet_lm::AdapterConfig& (ov::anet_lm::AdapterConfig::*)(const ov::anet_lm::Adapter&, float)>(&ov::anet_lm::AdapterConfig::add), py::arg("adapter"), py::arg("alpha"));
    adapter_config.def("add", static_cast<ov::anet_lm::AdapterConfig& (ov::anet_lm::AdapterConfig::*)(const ov::anet_lm::Adapter&)>(&ov::anet_lm::AdapterConfig::add), py::arg("adapter"));
    adapter_config.def("get_adapters_and_alphas", &ov::anet_lm::AdapterConfig::get_adapters_and_alphas);
    adapter_config.def("set_adapters_and_alphas", &ov::anet_lm::AdapterConfig::set_adapters_and_alphas, py::arg("adapters"));
}
