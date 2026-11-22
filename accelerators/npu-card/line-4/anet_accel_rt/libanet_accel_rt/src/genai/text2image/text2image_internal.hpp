/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file text2image_internal.hpp
 * @brief AnetAccelRT Text to Image internal implementation.
 **/

#ifndef _ANET_ACCEL_GENAI_TEXT2IMAGE_INTERNAL_HPP_
#define _ANET_ACCEL_GENAI_TEXT2IMAGE_INTERNAL_HPP_

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/genai/text2image/text2image.hpp"
#include "common/genai/serializer/serializer.hpp"

namespace anet_accel_rt
{
namespace genai
{

class Text2ImageGenerator::Impl final
{
public:
    Impl(std::shared_ptr<GenAISession> session, const Text2ImageGeneratorParams &params, uint32_t output_sample_frame_size,
        bool is_ip_adapter_supported, uint32_t ip_adapter_frame_size);

    Expected<std::vector<Buffer>> generate(const std::string &positive_prompt, const std::string &negative_prompt,
        std::chrono::milliseconds timeout);

    Expected<std::vector<Buffer>> generate(const std::string &positive_prompt, const std::string &negative_prompt,
        const MemoryView &ip_adapter, std::chrono::milliseconds timeout);

    anet_accel_status generate(std::vector<MemoryView> &output_images, const std::string &positive_prompt,
        const std::string &negative_prompt, std::chrono::milliseconds timeout);

    anet_accel_status generate(std::vector<MemoryView> &output_images, const std::string &positive_prompt,
        const std::string &negative_prompt, const MemoryView &ip_adapter,
        std::chrono::milliseconds timeout);

    anet_accel_status stop();

private:
    std::shared_ptr<GenAISession> m_session;
    Text2ImageGeneratorParams m_params;
    uint32_t m_output_sample_frame_size;
    bool m_is_ip_adapter_supported;
    uint32_t m_ip_adapter_frame_size;
};


typedef struct {
    anet_accel_format_t format;
    anet_accel_3d_image_shape_t shape;
} frame_info_t;

class Text2Image::Impl final
{
public:
    static Expected<std::unique_ptr<Text2Image::Impl>> create_unique(std::shared_ptr<VDevice> vdevice, const Text2ImageParams &params);

    Expected<Text2ImageGenerator> create_generator(const Text2ImageGeneratorParams &params = Text2ImageGeneratorParams());
    Expected<Text2ImageGeneratorParams> create_generator_params();

    uint32_t output_sample_frame_size() const;
    anet_accel_3d_image_shape_t output_sample_shape() const;
    anet_accel_format_type_t output_sample_format_type() const;
    anet_accel_format_order_t output_sample_format_order() const;
    Expected<uint32_t> ip_adapter_frame_size() const;
    Expected<anet_accel_3d_image_shape_t> ip_adapter_shape() const;
    Expected<anet_accel_format_type_t> ip_adapter_format_type() const;
    Expected<anet_accel_format_order_t> ip_adapter_format_order() const;

private:
    Impl(std::shared_ptr<GenAISession> session, const Text2ImageParams &params, const frame_info_t &output_sample_frame_info,
        const bool is_ip_adapter_supported, const frame_info_t &ip_adapter_frame_info = {});

    static anet_accel_status validate_params(const Text2ImageParams &params);
    static anet_accel_status load_params(std::shared_ptr<GenAISession> session, const Text2ImageParams &params);

    anet_accel_status validate_generator_params(const Text2ImageGeneratorParams &params);
    anet_accel_status load_generator_params(const Text2ImageGeneratorParams &params);

    std::shared_ptr<GenAISession> m_session;
    Text2ImageParams m_params;

    frame_info_t m_output_sample_frame_info;
    bool m_is_ip_adapter_supported;
    frame_info_t m_ip_adapter_frame_info;
};

} /* namespace genai */
} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_GENAI_TEXT2IMAGE_INTERNAL_HPP_ */
