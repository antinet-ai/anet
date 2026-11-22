// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <filesystem>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include <pybind11/stl/filesystem.h>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>

#include "bindings_utils.hpp"
#include "anet_lm/image_generation/text2image_pipeline.hpp"
#include "anet_lm/image_generation/image2image_pipeline.hpp"
#include "anet_lm/image_generation/inpainting_pipeline.hpp"
#include "anet_lm/image_generation/image_generation_perf_metrics.hpp"
#include "utils.hpp"

#include "tokenizer/tokenizers_path.hpp"
#include "py_utils.hpp"

namespace py = pybind11;
namespace pyutils = ov::anet_lm::pybind::utils;
namespace common_utils = ov::anet_lm::common_bindings::utils;

using namespace pybind11::literals;
using ov::anet_lm::ImageGenerationPerfMetrics;
using ov::anet_lm::RawImageGenerationPerfMetrics;

namespace {

auto text2image_generate_docstring = R"(
    Generates images for text-to-image models.

    :param prompt: input prompt
    :type prompt: str

    :param kwargs: arbitrary keyword arguments with keys corresponding to generate params.

    Expected parameters list:
    prompt_2: str - second prompt,
    prompt_3: str - third prompt,
    negative_prompt: str - negative prompt,
    negative_prompt_2: str - second negative prompt,
    negative_prompt_3: str - third negative prompt,
    num_images_per_prompt: int - number of images, that should be generated per prompt,
    guidance_scale: float - guidance scale,
    generation_config: GenerationConfig,
    height: int - height of resulting images,
    width: int - width of resulting images,
    num_inference_steps: int - number of inference steps,
    rng_seed: int - a seed for random numbers generator,
    generator: anet_lm.TorchGenerator, anet_lm.CppStdGenerator or class inherited from anet_lm.Generator - random generator,
    adapters: LoRA adapters,
    strength: strength for image to image generation. 1.0f means initial image is fully noised,
    max_sequence_length: int - length of t5_encoder_model input

    :return: ov.Tensor with resulting images
    :rtype: ov.Tensor
)";

auto raw_image_generation_perf_metrics_docstring = R"(
    Structure with raw performance metrics for each generation before any statistics are calculated.

    :param unet_inference_durations: Durations for each unet inference in microseconds.
    :type unet_inference_durations: list[float]

    :param transformer_inference_durations: Durations for each transformer inference in microseconds.
    :type transformer_inference_durations: list[float]

    :param iteration_durations: Durations for each step iteration in microseconds.
    :type iteration_durations: list[float]
)";

auto image_generation_perf_metrics_docstring = R"(
    Holds performance metrics for each generate call.

    PerfMetrics holds fields with mean and standard deviations for the following metrics:
    - Generate iteration duration, ms
    - Inference duration for unet model, ms
    - Inference duration for transformer model, ms

    Additional fields include:
    - Load time, ms
    - Generate total duration, ms
    - inference durations for each encoder, ms
    - inference duration of vae_encoder model, ms
    - inference duration of vae_decoder model, ms

    Preferable way to access values is via get functions. Getters calculate mean and std values from raw_metrics and return pairs.
    If mean and std were already calculated, getters return cached values.

    :param get_text_encoder_infer_duration: Returns the inference duration of every text encoder in milliseconds.
    :type get_text_encoder_infer_duration: dict[str, float]

    :param get_vae_encoder_infer_duration: Returns the inference duration of vae encoder in milliseconds.
    :type get_vae_encoder_infer_duration: float

    :param get_vae_decoder_infer_duration: Returns the inference duration of vae decoder in milliseconds.
    :type get_vae_decoder_infer_duration: float

    :param get_load_time: Returns the load time in milliseconds.
    :type get_load_time: float

    :param get_generate_duration: Returns the generate duration in milliseconds.
    :type get_generate_duration: float

    :param get_inference_duration: Returns the total inference durations (including encoder, unet/transformer and decoder inference) in milliseconds.
    :type get_inference_duration: float

    :param get_first_and_other_iter_duration: Returns the first iteration duration and the average duration of other iterations in one generation in milliseconds.
    :type get_first_and_other_iter_duration: tuple

    :param get_iteration_duration: Returns the mean and standard deviation of one generation iteration in milliseconds.
    :type get_iteration_duration: MeanStdPair

    :param get_first_and_second_unet_infer_duration: Returns the first inference duration and the average duration of other inferences in one generation in milliseconds.
    :type get_first_and_second_unet_infer_duration: tuple

    :param get_unet_infer_duration: Returns the mean and standard deviation of one unet inference in milliseconds.
    :type get_unet_infer_duration: MeanStdPair

    :param get_first_and_other_trans_infer_duration: Returns the first inference duration and the average duration of other inferences in one generation in milliseconds.
    :type get_first_and_other_trans_infer_duration: tuple

    :param get_transformer_infer_duration: Returns the mean and standard deviation of one transformer inference in milliseconds.
    :type get_transformer_infer_duration: MeanStdPair

    :param raw_metrics: A structure of RawImageGenerationPerfMetrics type that holds raw metrics.
    :type raw_metrics: RawImageGenerationPerfMetrics
)";

// Trampoline class to support inheritance from Generator in Python
class PyGenerator : public ov::anet_lm::Generator {
public:
    float next() override {
        PYBIND11_OVERRIDE_PURE(float, Generator, next);
    }

    ov::Tensor randn_tensor(const ov::Shape& shape) override {
        PYBIND11_OVERRIDE(ov::Tensor, Generator, randn_tensor, shape);
    }

    void seed(size_t new_seed) override {
        PYBIND11_OVERRIDE_PURE(void, Generator, seed, new_seed);
    }
};

py::list to_py_list(const ov::Shape shape) {
    py::list py_shape;
    for (auto d : shape)
        py_shape.append(d);

    return py_shape;
}

class TorchGenerator : public ov::anet_lm::CppStdGenerator {
    py::module_ m_torch;
    py::object m_torch_generator, m_float32;

    void create_torch_generator(size_t seed) {
        m_torch_generator = m_torch.attr("Generator")("device"_a="cpu").attr("manual_seed")(seed);
    }
public:
    explicit TorchGenerator(uint32_t seed) : CppStdGenerator(seed) {
        try {
            m_torch = py::module_::import("torch");
        } catch (const py::error_already_set& e) {
            if (e.matches(PyExc_ModuleNotFoundError)) {
                throw std::runtime_error("The 'torch' package is not installed. Please, call 'pip install torch' or use 'rng_seed' parameter.");
            } else {
                throw;
            }
        }

        m_float32 = m_torch.attr("float32");
        create_torch_generator(seed);
    }

    ~TorchGenerator() override {
        if (Py_IsInitialized()) {
            try {
                py::gil_scoped_acquire acquire;
                m_torch_generator = py::object();
                m_float32 = py::object();
                m_torch = py::module_();
                return;
            } catch (...) {
            }
        }
        m_torch_generator.release();
        m_float32.release();
        m_torch.release();
    }

    float next() override {
        py::gil_scoped_acquire acquire;
        return m_torch.attr("randn")(1, "generator"_a=m_torch_generator, "dtype"_a=m_float32).attr("item")().cast<float>();
    }

    ov::Tensor randn_tensor(const ov::Shape& shape) override {
        py::gil_scoped_acquire acquire;
        py::object torch_tensor = m_torch.attr("randn")(to_py_list(shape), "generator"_a=m_torch_generator, "dtype"_a=m_float32);
        py::object numpy_tensor = torch_tensor.attr("numpy")();
        py::array numpy_array = py::cast<py::array>(numpy_tensor);

        if (!numpy_array.dtype().is(py::dtype::of<float>())) {
            throw std::runtime_error("Expected a NumPy array with dtype float32");
        }

        class TorchTensorAllocator {
            size_t m_total_size;
            void * m_mutable_data;
            py::object m_torch_tensor; // we need to hold torch.Tensor to avoid memory destruction

        public:
            TorchTensorAllocator(size_t total_size, void * mutable_data, py::object torch_tensor) :
                m_total_size(total_size), m_mutable_data(mutable_data), m_torch_tensor(torch_tensor) { }

            ~TorchTensorAllocator() {
                if (m_torch_tensor && Py_IsInitialized()) {
                    try {
                        py::gil_scoped_acquire acquire;
                        m_torch_tensor = py::object();
                    } catch (...) {
                        // Best-effort cleanup during interpreter shutdown: exceptions here
                        // cannot be propagated (destructors must not throw) and are therefore
                        // intentionally ignored.
                    }
                }
            }

            TorchTensorAllocator(const TorchTensorAllocator& other)
                : m_total_size(other.m_total_size), m_mutable_data(other.m_mutable_data) {
                py::gil_scoped_acquire acquire;
                m_torch_tensor = other.m_torch_tensor;
            }

            TorchTensorAllocator& operator=(const TorchTensorAllocator& other) {
                if (this != &other) {
                    m_total_size = other.m_total_size;
                    m_mutable_data = other.m_mutable_data;
                    py::gil_scoped_acquire acquire;
                    m_torch_tensor = other.m_torch_tensor;
                }
                return *this;
            }

            TorchTensorAllocator(TorchTensorAllocator&&) = default;
            TorchTensorAllocator& operator=(TorchTensorAllocator&&) = default;

            void* allocate(size_t bytes, size_t) const {
                if (m_total_size == bytes) {
                    return m_mutable_data;
                }
                throw std::runtime_error{"Unexpected number of bytes was requested to allocate."};
            }

            void deallocate(void*, size_t, size_t) noexcept {
            }

            bool is_equal(const TorchTensorAllocator& other) const noexcept {
                return this == &other;
            }
        };

        return ov::Tensor(ov::element::f32, shape,
            TorchTensorAllocator(ov::shape_size(shape) * ov::element::f32.size(), numpy_array.mutable_data(), torch_tensor));
    }

    void seed(size_t new_seed) override {
        py::gil_scoped_acquire acquire;
        create_torch_generator(new_seed);
    }
};

} // namespace

void init_clip_text_model(py::module_& m);
void init_clip_text_model_with_projection(py::module_& m);
void init_t5_encoder_model(py::module_& m);
void init_unet2d_condition_model(py::module_& m);
void init_sd3_transformer_2d_model(py::module_& m);
void init_flux_transformer_2d_model(py::module_& m);
void init_flux2_transformer_2d_model(py::module_& m);
void init_zimage_transformer_2d_model(py::module_& m);
void init_qwen3_text_encoder(py::module_& m);
void init_qwen2_5_vl(py::module_& m);
void init_qwen_image_transformer_2d_model(py::module_& m);
void init_autoencoder_kl(py::module_& m);

void init_image_generation_pipelines(py::module_& m) {
    py::class_<ov::anet_lm::Generator, ::PyGenerator, std::shared_ptr<ov::anet_lm::Generator>>(m, "Generator", "This class is used for storing pseudo-random generator.")
        .def(py::init<>());

    py::class_<ov::anet_lm::CppStdGenerator, ov::anet_lm::Generator, std::shared_ptr<ov::anet_lm::CppStdGenerator>>(m, "CppStdGenerator", "This class wraps std::mt19937 pseudo-random generator.")
        .def(py::init([](uint32_t seed) {
            return std::make_unique<ov::anet_lm::CppStdGenerator>(seed);
        }), py::arg("seed"))
        .def("next", &ov::anet_lm::CppStdGenerator::next)
        .def("randn_tensor", &ov::anet_lm::CppStdGenerator::randn_tensor, py::arg("shape"))
        .def("seed", &ov::anet_lm::CppStdGenerator::seed, py::arg("new_seed"));

    py::class_<::TorchGenerator, ov::anet_lm::CppStdGenerator, std::shared_ptr<::TorchGenerator>>(m, "TorchGenerator", "This class provides Anet LM Generator wrapper for torch.Generator")
        .def(py::init([](uint32_t seed) {
            return std::make_unique<::TorchGenerator>(seed);
        }), py::arg("seed"))
        .def("next", &::TorchGenerator::next)
        .def("randn_tensor", &::TorchGenerator::randn_tensor, py::arg("shape"))
        .def("seed", &::TorchGenerator::seed, py::arg("new_seed"));

    // init image generation models
    init_clip_text_model(m);
    init_clip_text_model_with_projection(m);
    init_t5_encoder_model(m);
    init_unet2d_condition_model(m);
    init_sd3_transformer_2d_model(m);
    init_flux_transformer_2d_model(m);
    init_flux2_transformer_2d_model(m);
    init_zimage_transformer_2d_model(m);
    init_qwen3_text_encoder(m);
    init_qwen2_5_vl(m);
    init_qwen_image_transformer_2d_model(m);
    init_autoencoder_kl(m);

    auto image_generation_scheduler = py::class_<ov::anet_lm::Scheduler, std::shared_ptr<ov::anet_lm::Scheduler>>(m, "Scheduler", "Scheduler for image generation pipelines.");
    auto scheduler_enum = py::enum_<ov::anet_lm::Scheduler::Type>(image_generation_scheduler, "Type")
        .value("AUTO", ov::anet_lm::Scheduler::Type::AUTO)
        .value("LCM", ov::anet_lm::Scheduler::Type::LCM)
        .value("DDIM", ov::anet_lm::Scheduler::Type::DDIM)
        .value("EULER_DISCRETE", ov::anet_lm::Scheduler::Type::EULER_DISCRETE)
        .value("FLOW_MATCH_EULER_DISCRETE", ov::anet_lm::Scheduler::Type::FLOW_MATCH_EULER_DISCRETE)
        .value("PNDM", ov::anet_lm::Scheduler::Type::PNDM)
        .value("EULER_ANCESTRAL_DISCRETE", ov::anet_lm::Scheduler::Type::EULER_ANCESTRAL_DISCRETE);
    OPENVINO_SUPPRESS_DEPRECATED_START
    scheduler_enum
        .value("LMS_DISCRETE", ov::anet_lm::Scheduler::Type::LMS_DISCRETE);
    OPENVINO_SUPPRESS_DEPRECATED_END
    image_generation_scheduler.def_static("from_config",
        &ov::anet_lm::Scheduler::from_config,
        py::arg("scheduler_config_path"),
        py::arg_v("scheduler_type", ov::anet_lm::Scheduler::Type::AUTO, "Scheduler.Type.AUTO"));

    py::class_<ov::anet_lm::TaylorSeerCacheConfig>(
        m, "TaylorSeerCacheConfig",
        "Configuration for TaylorSeer cache mechanism in diffusion transformers.\n\n"
        "See paper: https://arxiv.org/pdf/2503.06923\n\n"
        "Attributes:\n"
        "  cache_interval: Interval between full computation steps (default: 3, must be >= 2)\n"
        "  disable_cache_before_step: Step before which caching is disabled for warmup (default: 6)\n"
        "  disable_cache_after_step: Step after which caching is disabled. If negative, "
        "calculated as num_inference_steps + disable_cache_after_step (default: -2)")
        .def(py::init<>())
        .def_readwrite("cache_interval", &ov::anet_lm::TaylorSeerCacheConfig::cache_interval,
                      "Interval between full computation steps (must be >= 2)")
        .def_readwrite("disable_cache_before_step", &ov::anet_lm::TaylorSeerCacheConfig::disable_cache_before_step,
                      "Step before which caching is disabled for warmup")
        .def_readwrite("disable_cache_after_step", &ov::anet_lm::TaylorSeerCacheConfig::disable_cache_after_step,
                      "Step after which caching is disabled (negative values are relative to num_inference_steps)")
        .def("to_string", &ov::anet_lm::TaylorSeerCacheConfig::to_string)
        .def("__repr__", &ov::anet_lm::TaylorSeerCacheConfig::to_string);

    py::class_<ov::anet_lm::ImageGenerationConfig>(m, "ImageGenerationConfig", "This class is used for storing generation config for image generation pipeline.")
        .def(py::init<>())
        .def_readwrite("prompt_2", &ov::anet_lm::ImageGenerationConfig::prompt_2)
        .def_readwrite("prompt_3", &ov::anet_lm::ImageGenerationConfig::prompt_3)
        .def_readwrite("negative_prompt", &ov::anet_lm::ImageGenerationConfig::negative_prompt)
        .def_readwrite("negative_prompt_2", &ov::anet_lm::ImageGenerationConfig::negative_prompt_2)
        .def_readwrite("negative_prompt_3", &ov::anet_lm::ImageGenerationConfig::negative_prompt_3)
        .def_readwrite("generator", &ov::anet_lm::ImageGenerationConfig::generator)
        .def_readwrite("rng_seed", &ov::anet_lm::ImageGenerationConfig::rng_seed)
        .def_readwrite("guidance_scale", &ov::anet_lm::ImageGenerationConfig::guidance_scale)
        .def_readwrite("height", &ov::anet_lm::ImageGenerationConfig::height)
        .def_readwrite("width", &ov::anet_lm::ImageGenerationConfig::width)
        .def_readwrite("num_inference_steps", &ov::anet_lm::ImageGenerationConfig::num_inference_steps)
        .def_readwrite("num_images_per_prompt", &ov::anet_lm::ImageGenerationConfig::num_images_per_prompt)
        .def_readwrite("adapters", &ov::anet_lm::ImageGenerationConfig::adapters)
        .def_readwrite("strength", &ov::anet_lm::ImageGenerationConfig::strength)
        .def_readwrite("max_sequence_length", &ov::anet_lm::ImageGenerationConfig::max_sequence_length)
        .def_readwrite("taylorseer_config", &ov::anet_lm::ImageGenerationConfig::taylorseer_config)
        .def("validate", &ov::anet_lm::ImageGenerationConfig::validate)
        .def("update_generation_config", [](
            ov::anet_lm::ImageGenerationConfig& config,
            const py::kwargs& kwargs) {
            config.update_generation_config(pyutils::kwargs_to_any_map(kwargs));
        });

    py::class_<RawImageGenerationPerfMetrics>(m, "RawImageGenerationPerfMetrics", raw_image_generation_perf_metrics_docstring)
        .def(py::init<>())
        .def_property_readonly("unet_inference_durations", [](const RawImageGenerationPerfMetrics &rw) {
            return common_utils::get_ms(rw, &RawImageGenerationPerfMetrics::unet_inference_durations);
        })
        .def_property_readonly("transformer_inference_durations", [](const RawImageGenerationPerfMetrics &rw) { 
            return common_utils::get_ms(rw, &RawImageGenerationPerfMetrics::transformer_inference_durations);
        })
        .def_property_readonly("iteration_durations", [](const RawImageGenerationPerfMetrics &rw) { 
            return common_utils::get_ms(rw, &RawImageGenerationPerfMetrics::iteration_durations); 
        });

    py::class_<ImageGenerationPerfMetrics>(m, "ImageGenerationPerfMetrics", image_generation_perf_metrics_docstring)
        .def(py::init<>())
        .def("get_inference_duration", &ImageGenerationPerfMetrics::get_inference_duration)
        .def("get_text_encoder_infer_duration", &ImageGenerationPerfMetrics::get_text_encoder_infer_duration)
        .def("get_vae_encoder_infer_duration", &ImageGenerationPerfMetrics::get_vae_encoder_infer_duration)
        .def("get_vae_decoder_infer_duration", &ImageGenerationPerfMetrics::get_vae_decoder_infer_duration)
        .def("get_load_time", &ImageGenerationPerfMetrics::get_load_time)
        .def("get_generate_duration", &ImageGenerationPerfMetrics::get_generate_duration)
        .def("get_first_and_other_iter_duration",
             [](ImageGenerationPerfMetrics& self) -> py::tuple {
                 float first_iter_time, other_iter_avg_time;
                 self.get_first_and_other_iter_duration(first_iter_time, other_iter_avg_time);
                 return py::make_tuple(first_iter_time, other_iter_avg_time);
             })
        .def("get_iteration_duration", &ImageGenerationPerfMetrics::get_iteration_duration)
        .def("get_first_and_other_trans_infer_duration",
             [](ImageGenerationPerfMetrics& self) -> py::tuple {
                 float first_infer_time, other_infer_avg_time;
                 self.get_first_and_other_trans_infer_duration(first_infer_time, other_infer_avg_time);
                 return py::make_tuple(first_infer_time, other_infer_avg_time);
             })
        .def("get_transformer_infer_duration", &ImageGenerationPerfMetrics::get_transformer_infer_duration)
        .def("get_first_and_other_unet_infer_duration", [](ImageGenerationPerfMetrics& self) -> py::tuple {
            float first_infer_time, other_infer_avg_time;
            self.get_first_and_other_unet_infer_duration(first_infer_time, other_infer_avg_time);
            return py::make_tuple(first_infer_time, other_infer_avg_time);
        })
        .def("get_unet_infer_duration", &ImageGenerationPerfMetrics::get_unet_infer_duration)
        .def_readonly("raw_metrics", &ImageGenerationPerfMetrics::raw_metrics);

    auto text2image_pipeline = py::class_<ov::anet_lm::Text2ImagePipeline>(m, "Text2ImagePipeline", "This class is used for generation with text-to-image models.")
        .def(py::init([](const std::filesystem::path& models_path) {
            ScopedVar env_manager(pyutils::anet_lm_tokenizers_module_path());
            return std::make_unique<ov::anet_lm::Text2ImagePipeline>(models_path);
        }),
        py::arg("models_path"), "folder with exported model files.",
        R"(
            Text2ImagePipeline class constructor.
            models_path (os.PathLike): Path to the folder with exported model files.
        )")
        .def(py::init([](
            const std::filesystem::path& models_path,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            ScopedVar env_manager(pyutils::anet_lm_tokenizers_module_path());
            return std::make_unique<ov::anet_lm::Text2ImagePipeline>(models_path, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("models_path"), "folder with exported model files.",
        py::arg("device"), "device on which inference will be done",
        R"(
            Text2ImagePipeline class constructor.
            models_path (os.PathLike): Path with exported model files.
            device (str): Device to run the model on (e.g., CPU, GPU).
            kwargs: Text2ImagePipeline properties
        )")
        .def("get_generation_config", &ov::anet_lm::Text2ImagePipeline::get_generation_config, py::return_value_policy::copy)
        .def("set_generation_config", &ov::anet_lm::Text2ImagePipeline::set_generation_config, py::arg("config"))
        .def("set_scheduler", &ov::anet_lm::Text2ImagePipeline::set_scheduler, py::arg("scheduler"))
        .def("reshape", &ov::anet_lm::Text2ImagePipeline::reshape, py::arg("num_images_per_prompt"), py::arg("height"), py::arg("width"), py::arg("guidance_scale"))
        .def_static("stable_diffusion", &ov::anet_lm::Text2ImagePipeline::stable_diffusion, py::arg("scheduler"), py::arg("clip_text_model"), py::arg("unet"), py::arg("vae"))
        .def_static("latent_consistency_model", &ov::anet_lm::Text2ImagePipeline::latent_consistency_model, py::arg("scheduler"), py::arg("clip_text_model"), py::arg("unet"), py::arg("vae"))
        .def_static("stable_diffusion_xl", &ov::anet_lm::Text2ImagePipeline::stable_diffusion_xl, py::arg("scheduler"), py::arg("clip_text_model"), py::arg("clip_text_model_with_projection"), py::arg("unet"), py::arg("vae"))
        .def_static("stable_diffusion_3", py::overload_cast<const std::shared_ptr<ov::anet_lm::Scheduler>&, const ov::anet_lm::CLIPTextModelWithProjection&, const ov::anet_lm::CLIPTextModelWithProjection&, const ov::anet_lm::T5EncoderModel&,
                                                            const ov::anet_lm::SD3Transformer2DModel&, const ov::anet_lm::AutoencoderKL&>(&ov::anet_lm::Text2ImagePipeline::stable_diffusion_3),
            py::arg("scheduler"), py::arg("clip_text_model_1"), py::arg("clip_text_model_2"), py::arg("t5_encoder_model"), py::arg("transformer"), py::arg("vae"))
        .def_static("stable_diffusion_3", py::overload_cast<const std::shared_ptr<ov::anet_lm::Scheduler>&, const ov::anet_lm::CLIPTextModelWithProjection&, const ov::anet_lm::CLIPTextModelWithProjection&,
                                                            const ov::anet_lm::SD3Transformer2DModel&, const ov::anet_lm::AutoencoderKL&>(&ov::anet_lm::Text2ImagePipeline::stable_diffusion_3),
            py::arg("scheduler"), py::arg("clip_text_model_1"), py::arg("clip_text_model_2"), py::arg("transformer"), py::arg("vae"))
        .def_static("flux", &ov::anet_lm::Text2ImagePipeline::flux, py::arg("scheduler"), py::arg("clip_text_model"), py::arg("t5_encoder_model"), py::arg("transformer"), py::arg("vae"))
        .def(
            "compile",
            [](ov::anet_lm::Text2ImagePipeline& pipe,
                const std::string& device,
                const py::kwargs& kwargs
            ) {
                auto map = pyutils::kwargs_to_any_map(kwargs);
                {
                    py::gil_scoped_release rel;
                    pipe.compile(device, map);
                }
            },
            py::arg("device"), "device on which inference will be done",
            R"(
                Compiles the model.
                device (str): Device to run the model on (e.g., CPU, GPU).
                kwargs: Device properties.
            )")
        .def(
            "compile",
            [](ov::anet_lm::Text2ImagePipeline& pipe,
                const std::string& text_encode_device,
                const std::string& denoise_device,
                const std::string& vae_device,
                const py::kwargs& kwargs
            ) {
                auto map = pyutils::kwargs_to_any_map(kwargs);
                {
                    py::gil_scoped_release rel;
                    pipe.compile(text_encode_device, denoise_device, vae_device, map);
                }
            },
            py::arg("text_encode_device"), "device to run the text encoder(s) on",
            py::arg("denoise_device"), "device to run denoise steps on",
            py::arg("vae_device"), "device to run vae decoder on",
            R"(
                Compiles the model.
                text_encode_device (str): Device to run the text encoder(s) on (e.g., CPU, GPU).
                denoise_device (str): Device to run denoise steps on.
                vae_device (str): Device to run vae decoder on.
                kwargs: Device properties.
            )")
        .def(
            "generate",
            [](ov::anet_lm::Text2ImagePipeline& pipe,
                const std::string& prompt,
                const py::kwargs& kwargs
            ) -> py::typing::Union<ov::Tensor> {
                ov::AnyMap params = pyutils::kwargs_to_any_map(kwargs);
                ov::Tensor res;
                {
                    py::gil_scoped_release rel;
                    res = pipe.generate(prompt, params);
                }
                return py::cast(res);
            },
            py::arg("prompt"), "Input string",
            (text2image_generate_docstring + std::string(" \n ")).c_str())
        .def("decode", &ov::anet_lm::Text2ImagePipeline::decode, py::arg("latent"))
        .def("get_performance_metrics", &ov::anet_lm::Text2ImagePipeline::get_performance_metrics)
        .def("export_model",
            &ov::anet_lm::Text2ImagePipeline::export_model,
            py::arg("export_path"),
            R"(
                Exports compiled models to a specified directory. Can significantly reduce model load time, especially for large models.
                export_path (os.PathLike): A path to a directory to export compiled models to.

                Use `blob_path` property to load previously exported models.
            )");


    auto image2image_pipeline = py::class_<ov::anet_lm::Image2ImagePipeline>(m, "Image2ImagePipeline", "This class is used for generation with image-to-image models.")
        .def(py::init([](const std::filesystem::path& models_path) {
            ScopedVar env_manager(pyutils::anet_lm_tokenizers_module_path());
            return std::make_unique<ov::anet_lm::Image2ImagePipeline>(models_path);
        }),
        py::arg("models_path"), "folder with exported model files.",
        R"(
            Image2ImagePipeline class constructor.
            models_path (os.PathLike): Path to the folder with exported model files.
        )")
        .def(py::init([](
            const std::filesystem::path& models_path,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            ScopedVar env_manager(pyutils::anet_lm_tokenizers_module_path());
            return std::make_unique<ov::anet_lm::Image2ImagePipeline>(models_path, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("models_path"), "folder with exported model files.",
        py::arg("device"), "device on which inference will be done",
        R"(
            Image2ImagePipeline class constructor.
            models_path (os.PathLike): Path with exported model files.
            device (str): Device to run the model on (e.g., CPU, GPU).
            kwargs: Image2ImagePipeline properties
        )")
        .def("get_generation_config", &ov::anet_lm::Image2ImagePipeline::get_generation_config, py::return_value_policy::copy)
        .def("set_generation_config", &ov::anet_lm::Image2ImagePipeline::set_generation_config, py::arg("config"))
        .def("set_scheduler", &ov::anet_lm::Image2ImagePipeline::set_scheduler, py::arg("scheduler"))
        .def("reshape", &ov::anet_lm::Image2ImagePipeline::reshape, py::arg("num_images_per_prompt"), py::arg("height"), py::arg("width"), py::arg("guidance_scale"))
        .def_static("stable_diffusion", &ov::anet_lm::Image2ImagePipeline::stable_diffusion, py::arg("scheduler"), py::arg("clip_text_model"), py::arg("unet"), py::arg("vae"))
        .def_static("latent_consistency_model", &ov::anet_lm::Image2ImagePipeline::latent_consistency_model, py::arg("scheduler"), py::arg("clip_text_model"), py::arg("unet"), py::arg("vae"))
        .def_static("stable_diffusion_xl", &ov::anet_lm::Image2ImagePipeline::stable_diffusion_xl, py::arg("scheduler"), py::arg("clip_text_model"), py::arg("clip_text_model_with_projection"), py::arg("unet"), py::arg("vae"))
        .def_static("flux", &ov::anet_lm::Image2ImagePipeline::flux, py::arg("scheduler"), py::arg("clip_text_model"), py::arg("t5_encoder_model"), py::arg("transformer"), py::arg("vae"))
        .def_static("stable_diffusion_3", py::overload_cast<const std::shared_ptr<ov::anet_lm::Scheduler>&, const ov::anet_lm::CLIPTextModelWithProjection&, const ov::anet_lm::CLIPTextModelWithProjection&, const ov::anet_lm::T5EncoderModel&,
                                                            const ov::anet_lm::SD3Transformer2DModel&, const ov::anet_lm::AutoencoderKL&>(&ov::anet_lm::Image2ImagePipeline::stable_diffusion_3),
            py::arg("scheduler"), py::arg("clip_text_model_1"), py::arg("clip_text_model_2"), py::arg("t5_encoder_model"), py::arg("transformer"), py::arg("vae"))
        .def_static("stable_diffusion_3", py::overload_cast<const std::shared_ptr<ov::anet_lm::Scheduler>&, const ov::anet_lm::CLIPTextModelWithProjection&, const ov::anet_lm::CLIPTextModelWithProjection&,
                                                            const ov::anet_lm::SD3Transformer2DModel&, const ov::anet_lm::AutoencoderKL&>(&ov::anet_lm::Image2ImagePipeline::stable_diffusion_3),
            py::arg("scheduler"), py::arg("clip_text_model_1"), py::arg("clip_text_model_2"), py::arg("transformer"), py::arg("vae"))
        .def(
            "compile",
            [](ov::anet_lm::Image2ImagePipeline& pipe,
                const std::string& device,
                const py::kwargs& kwargs
            ) {
                auto map = pyutils::kwargs_to_any_map(kwargs);
                {
                    py::gil_scoped_release rel;
                    pipe.compile(device, map);
                }
            },
            py::arg("device"), "device on which inference will be done",
            R"(
                Compiles the model.
                device (str): Device to run the model on (e.g., CPU, GPU).
                kwargs: Device properties.
            )")
        .def(
            "compile",
            [](ov::anet_lm::Image2ImagePipeline& pipe,
                const std::string& text_encode_device,
                const std::string& denoise_device,
                const std::string& vae_device,
                const py::kwargs& kwargs
            ) {
                auto map = pyutils::kwargs_to_any_map(kwargs);
                {
                    py::gil_scoped_release rel;
                    pipe.compile(text_encode_device, denoise_device, vae_device, map);
                }
            },
            py::arg("text_encode_device"), "device to run the text encoder(s) on",
            py::arg("denoise_device"), "device to run denoise steps on",
            py::arg("vae_device"), "device to run vae encoder / decoder on",
            R"(
                Compiles the model.
                text_encode_device (str): Device to run the text encoder(s) on (e.g., CPU, GPU).
                denoise_device (str): Device to run denoise steps on.
                vae_device (str): Device to run vae encoder / decoder on.
                kwargs: Device properties.
            )")
        .def(
            "generate",
            [](ov::anet_lm::Image2ImagePipeline& pipe,
                const std::string& prompt,
                const ov::Tensor& image,
                const py::kwargs& kwargs
            ) -> py::typing::Union<ov::Tensor> {
                ov::AnyMap params = pyutils::kwargs_to_any_map(kwargs);
                ov::Tensor res;
                {
                    py::gil_scoped_release rel;
                    res = pipe.generate(prompt, image, params);
                }
                return py::cast(res);
            },
            py::arg("prompt"), "Input string",
            py::arg("image"), "Initial image",
            (text2image_generate_docstring + std::string(" \n ")).c_str())
        .def("decode", &ov::anet_lm::Image2ImagePipeline::decode, py::arg("latent"))
        .def("get_performance_metrics", &ov::anet_lm::Image2ImagePipeline::get_performance_metrics)
        .def("export_model", &ov::anet_lm::Image2ImagePipeline::export_model, py::arg("export_path"));


    auto inpainting_pipeline = py::class_<ov::anet_lm::InpaintingPipeline>(m, "InpaintingPipeline", "This class is used for generation with inpainting models.")
        .def(py::init([](const std::filesystem::path& models_path) {
            ScopedVar env_manager(pyutils::anet_lm_tokenizers_module_path());
            return std::make_unique<ov::anet_lm::InpaintingPipeline>(models_path);
        }),
        py::arg("models_path"), "folder with exported model files.",
        R"(
            InpaintingPipeline class constructor.
            models_path (os.PathLike): Path to the folder with exported model files.
        )")
        .def(py::init([](
            const std::filesystem::path& models_path,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            ScopedVar env_manager(pyutils::anet_lm_tokenizers_module_path());
            return std::make_unique<ov::anet_lm::InpaintingPipeline>(models_path, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("models_path"), "folder with exported model files.",
        py::arg("device"), "device on which inference will be done",
        R"(
            InpaintingPipeline class constructor.
            models_path (os.PathLike): Path with exported model files.
            device (str): Device to run the model on (e.g., CPU, GPU).
            kwargs: InpaintingPipeline properties
        )")
        .def("get_generation_config", &ov::anet_lm::InpaintingPipeline::get_generation_config, py::return_value_policy::copy)
        .def("set_generation_config", &ov::anet_lm::InpaintingPipeline::set_generation_config, py::arg("config"))
        .def("set_scheduler", &ov::anet_lm::InpaintingPipeline::set_scheduler, py::arg("scheduler"))
        .def("reshape", &ov::anet_lm::InpaintingPipeline::reshape, py::arg("num_images_per_prompt"), py::arg("height"), py::arg("width"), py::arg("guidance_scale"))
        .def_static("stable_diffusion", &ov::anet_lm::InpaintingPipeline::stable_diffusion, py::arg("scheduler"), py::arg("clip_text_model"), py::arg("unet"), py::arg("vae"))
        .def_static("latent_consistency_model", &ov::anet_lm::InpaintingPipeline::latent_consistency_model, py::arg("scheduler"), py::arg("clip_text_model"), py::arg("unet"), py::arg("vae"))
        .def_static("stable_diffusion_xl", &ov::anet_lm::InpaintingPipeline::stable_diffusion_xl, py::arg("scheduler"), py::arg("clip_text_model"), py::arg("clip_text_model_with_projection"), py::arg("unet"), py::arg("vae"))
        .def_static("flux", &ov::anet_lm::InpaintingPipeline::flux, py::arg("scheduler"), py::arg("clip_text_model"), py::arg("t5_encoder_model"), py::arg("transformer"), py::arg("vae"))
        .def_static("flux_fill", &ov::anet_lm::InpaintingPipeline::flux, py::arg("scheduler"), py::arg("clip_text_model"), py::arg("t5_encoder_model"), py::arg("transformer"), py::arg("vae"))
        .def_static("stable_diffusion_3", py::overload_cast<const std::shared_ptr<ov::anet_lm::Scheduler>&, const ov::anet_lm::CLIPTextModelWithProjection&, const ov::anet_lm::CLIPTextModelWithProjection&, const ov::anet_lm::T5EncoderModel&,
                                                            const ov::anet_lm::SD3Transformer2DModel&, const ov::anet_lm::AutoencoderKL&>(&ov::anet_lm::InpaintingPipeline::stable_diffusion_3),
            py::arg("scheduler"), py::arg("clip_text_model_1"), py::arg("clip_text_model_2"), py::arg("t5_encoder_model"), py::arg("transformer"), py::arg("vae"))
        .def_static("stable_diffusion_3", py::overload_cast<const std::shared_ptr<ov::anet_lm::Scheduler>&, const ov::anet_lm::CLIPTextModelWithProjection&, const ov::anet_lm::CLIPTextModelWithProjection&,
                                                            const ov::anet_lm::SD3Transformer2DModel&, const ov::anet_lm::AutoencoderKL&>(&ov::anet_lm::InpaintingPipeline::stable_diffusion_3),
            py::arg("scheduler"), py::arg("clip_text_model_1"), py::arg("clip_text_model_2"), py::arg("transformer"), py::arg("vae"))
        .def(
            "compile",
            [](ov::anet_lm::InpaintingPipeline& pipe,
                const std::string& device,
                const py::kwargs& kwargs
            ) {
                auto map = pyutils::kwargs_to_any_map(kwargs);
                {
                    py::gil_scoped_release rel;
                    pipe.compile(device, map);
                }
            },
            py::arg("device"), "device on which inference will be done",
            R"(
                Compiles the model.
                device (str): Device to run the model on (e.g., CPU, GPU).
                kwargs: Device properties.
            )")
        .def(
            "compile",
            [](ov::anet_lm::InpaintingPipeline& pipe,
                const std::string& text_encode_device,
                const std::string& denoise_device,
                const std::string& vae_device,
                const py::kwargs& kwargs
            ) {
                auto map = pyutils::kwargs_to_any_map(kwargs);
                {
                    py::gil_scoped_release rel;
                    pipe.compile(text_encode_device, denoise_device, vae_device, map);
                }
            },
            py::arg("text_encode_device"), "device to run the text encoder(s) on",
            py::arg("denoise_device"), "device to run denoise steps on",
            py::arg("vae_device"), "device to run vae encoder / decoder on",
            R"(
                Compiles the model.
                text_encode_device (str): Device to run the text encoder(s) on (e.g., CPU, GPU).
                denoise_device (str): Device to run denoise steps on.
                vae_device (str): Device to run vae encoder / decoder on.
                kwargs: Device properties.
            )")
        .def(
            "generate",
            [](ov::anet_lm::InpaintingPipeline& pipe,
                const std::string& prompt,
                const ov::Tensor& image,
                const ov::Tensor& mask_image,
                const py::kwargs& kwargs
            ) -> py::typing::Union<ov::Tensor> {
                ov::AnyMap params = pyutils::kwargs_to_any_map(kwargs);
                ov::Tensor res;
                {
                    py::gil_scoped_release rel;
                    res = pipe.generate(prompt, image, mask_image, params);
                }
                return py::cast(res);
            },
            py::arg("prompt"), "Input string",
            py::arg("image"), "Initial image",
            py::arg("mask_image"), "Mask image",
            (text2image_generate_docstring + std::string(" \n ")).c_str())
        .def("decode", &ov::anet_lm::InpaintingPipeline::decode, py::arg("latent"))
        .def("get_performance_metrics", &ov::anet_lm::InpaintingPipeline::get_performance_metrics)
        .def("export_model", &ov::anet_lm::InpaintingPipeline::export_model, py::arg("export_path"));

    // define constructors to create one pipeline from another
    // NOTE: needs to be defined once all pipelines are created

    text2image_pipeline
        .def(py::init([](const ov::anet_lm::Image2ImagePipeline& pipe) {
            return std::make_unique<ov::anet_lm::Text2ImagePipeline>(pipe);
        }), py::arg("pipe"))
        .def(py::init([](const ov::anet_lm::InpaintingPipeline& pipe) {
            return std::make_unique<ov::anet_lm::Text2ImagePipeline>(pipe);
        }), py::arg("pipe"));

    image2image_pipeline
        .def(py::init([](const ov::anet_lm::InpaintingPipeline& pipe) {
            return std::make_unique<ov::anet_lm::Image2ImagePipeline>(pipe);
        }), py::arg("pipe"));

    inpainting_pipeline
        .def(py::init([](const ov::anet_lm::Image2ImagePipeline& pipe) {
            return std::make_unique<ov::anet_lm::InpaintingPipeline>(pipe);
        }), py::arg("pipe"));
}
