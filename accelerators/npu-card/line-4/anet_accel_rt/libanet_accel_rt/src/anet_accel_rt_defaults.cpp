/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file anet_accel_rt_defaults.cpp
 * @brief Implmentation of anet_accel_rt_defaults
 **/

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/expected.hpp"
#include "anet_accel/anet_accel_rt_defaults.hpp"

#include "common/logger_macros.hpp"
#include "common/utils.hpp"
#include "common/internal_env_vars.hpp"

namespace anet_accel_rt
{

static const anet_accel_format_order_t DEFAULT_FORMAT_ORDER_MAP[] = {
    // Key is device_format_order, value is default user_format_order
    ANET_ACCEL_FORMAT_ORDER_AUTO,                // ANET_ACCEL_FORMAT_ORDER_AUTO, - Should not be used!
    ANET_ACCEL_FORMAT_ORDER_NHWC,                // ANET_ACCEL_FORMAT_ORDER_NHWC,
    ANET_ACCEL_FORMAT_ORDER_NHWC,                // ANET_ACCEL_FORMAT_ORDER_NHCW,
    ANET_ACCEL_FORMAT_ORDER_FCR,                 // ANET_ACCEL_FORMAT_ORDER_FCR,
    ANET_ACCEL_FORMAT_ORDER_F8CR,                // ANET_ACCEL_FORMAT_ORDER_F8CR,
    ANET_ACCEL_FORMAT_ORDER_NHW,                 // ANET_ACCEL_FORMAT_ORDER_NHW,
    ANET_ACCEL_FORMAT_ORDER_NC,                  // ANET_ACCEL_FORMAT_ORDER_NC,
    ANET_ACCEL_FORMAT_ORDER_BAYER_RGB,           // ANET_ACCEL_FORMAT_ORDER_BAYER_RGB,
    ANET_ACCEL_FORMAT_ORDER_12_BIT_BAYER_RGB,    // ANET_ACCEL_FORMAT_ORDER_12_BIT_BAYER_RGB
    ANET_ACCEL_FORMAT_ORDER_MAX_ENUM,            // ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_NMS - deprecated,
    ANET_ACCEL_FORMAT_ORDER_NHWC,                // ANET_ACCEL_FORMAT_ORDER_RGB888,
    ANET_ACCEL_FORMAT_ORDER_NCHW,                // ANET_ACCEL_FORMAT_ORDER_NCHW,
    ANET_ACCEL_FORMAT_ORDER_YUY2,                // ANET_ACCEL_FORMAT_ORDER_YUY2,
    ANET_ACCEL_FORMAT_ORDER_MAX_ENUM,            // Not used in device side - ANET_ACCEL_FORMAT_ORDER_NV12,
    ANET_ACCEL_FORMAT_ORDER_MAX_ENUM,            // Not used in device side - ANET_ACCEL_FORMAT_ORDER_NV21,
    ANET_ACCEL_FORMAT_ORDER_NV12,                // ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_YYUV,
    ANET_ACCEL_FORMAT_ORDER_NV21,                // ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_YYVU,
    ANET_ACCEL_FORMAT_ORDER_MAX_ENUM,            // Not used in device side - ANET_ACCEL_FORMAT_ORDER_RGB4,
    ANET_ACCEL_FORMAT_ORDER_MAX_ENUM,            // Not used in device side - ANET_ACCEL_FORMAT_ORDER_I420,
    ANET_ACCEL_FORMAT_ORDER_I420,                // ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_YYYYUV,
    ANET_ACCEL_FORMAT_ORDER_MAX_ENUM,            // Not used in device side - ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_NMS_WITH_BYTE_MASK,
    ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_NMS_BY_CLASS,  // ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_NMS_ON_CHIP,
    ANET_ACCEL_FORMAT_ORDER_MAX_ENUM,            // Not used in device side - ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_NMS_BY_CLASS,
    ANET_ACCEL_FORMAT_ORDER_MAX_ENUM,            // Not used in device side - ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_NMS_BY_SCORE,
};

// This func must be aligned to SDK!
Expected<anet_accel_format_order_t> AnetAccelRTDefaults::get_device_format_order(uint32_t compiler_format_order)
{
    switch (compiler_format_order) {
    case 0:
        return std::move(ANET_ACCEL_FORMAT_ORDER_NHWC);
        break;
    case 1:
        return std::move(ANET_ACCEL_FORMAT_ORDER_NHCW);
        break;
    case 2:
        return std::move(ANET_ACCEL_FORMAT_ORDER_NC);
        break;
    case 3:
        return std::move(ANET_ACCEL_FORMAT_ORDER_FCR);
        break;
    case 4:
        return std::move(ANET_ACCEL_FORMAT_ORDER_BAYER_RGB);
        break;
    case 5:
        return std::move(ANET_ACCEL_FORMAT_ORDER_NHW);
        break;
    case 6:
        return std::move(ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_NMS_ON_CHIP);
        break;
    case 7:
        return std::move(ANET_ACCEL_FORMAT_ORDER_F8CR);
        break;
    case 8:
        return std::move(ANET_ACCEL_FORMAT_ORDER_RGB888);
        break;
    case 11:
        return std::move(ANET_ACCEL_FORMAT_ORDER_YUY2);
        break;
    case 13:
        return std::move(ANET_ACCEL_FORMAT_ORDER_NHWC);
        break;
    case 14:
        return std::move(ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_YYUV);
        break;
    case 15:
        return std::move(ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_YYVU);
        break;
    case 16:
        return std::move(ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_YYYYUV);
        break;
    default:
        LOGGER__ERROR("Invalid compiler_format_order ({})", compiler_format_order);
        return make_unexpected(ANET_ACCEL_INTERNAL_FAILURE);
    }
}

anet_accel_format_order_t AnetAccelRTDefaults::get_default_host_format_order(const anet_accel_format_t &device_format)
{
    return DEFAULT_FORMAT_ORDER_MAP[device_format.order];
}

struct sockaddr_in AnetAccelRTDefaults::get_sockaddr()
{
    struct sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = 0;
    address.sin_addr.s_addr = INADDR_ANY;
    // sin_zero is already zeroed
    return address;
}

anet_accel_format_t AnetAccelRTDefaults::get_user_buffer_format()
{
    return get_user_buffer_format(true, ANET_ACCEL_FORMAT_TYPE_AUTO);
}

anet_accel_format_t AnetAccelRTDefaults::get_user_buffer_format(bool /*unused*/, anet_accel_format_type_t format_type)
{
    anet_accel_format_t user_buffer_format{};
    user_buffer_format.type = format_type;
    user_buffer_format.order = ANET_ACCEL_FORMAT_ORDER_AUTO;
    user_buffer_format.flags = ANET_ACCEL_FORMAT_FLAGS_NONE;

    return user_buffer_format;
}

anet_accel_transform_params_t AnetAccelRTDefaults::get_transform_params(bool /*unused*/, anet_accel_format_type_t format_type)
{
    anet_accel_transform_params_t params{};
    params.transform_mode = ANET_ACCEL_STREAM_TRANSFORM_COPY;
    params.user_buffer_format = get_user_buffer_format({}, format_type);
    return params;
}

anet_accel_transform_params_t AnetAccelRTDefaults::get_transform_params()
{
    return get_transform_params(true, ANET_ACCEL_FORMAT_TYPE_AUTO);
}

anet_accel_vstream_params_t AnetAccelRTDefaults::get_vstreams_params()
{
    return get_vstreams_params(true, ANET_ACCEL_FORMAT_TYPE_AUTO);
}

anet_accel_vstream_params_t AnetAccelRTDefaults::get_vstreams_params(bool /*unused*/, anet_accel_format_type_t format_type)
{
    anet_accel_vstream_params_t params{};
    params.user_buffer_format = get_user_buffer_format({}, format_type);
    params.queue_size = ANET_ACCEL_DEFAULT_VSTREAM_QUEUE_SIZE;
    params.timeout_ms = ANET_ACCEL_DEFAULT_VSTREAM_TIMEOUT_MS;
    params.vstream_stats_flags = ANET_ACCEL_VSTREAM_STATS_NONE;
    params.pipeline_elements_stats_flags = ANET_ACCEL_PIPELINE_ELEM_STATS_NONE;
    return params;
}

anet_accel_transform_params_t AnetAccelRTDefaults::get_transform_params(const anet_accel_stream_info_t &stream_info)
{
    anet_accel_transform_params_t params{};
    params.transform_mode = ANET_ACCEL_STREAM_TRANSFORM_COPY;
    params.user_buffer_format.type = stream_info.format.type;
    params.user_buffer_format.order = get_default_host_format_order(stream_info.format);
    params.user_buffer_format.flags = ANET_ACCEL_FORMAT_FLAGS_NONE;
    return params;
}

anet_accel_eth_input_stream_params_t AnetAccelRTDefaults::get_eth_input_stream_params()
{
    anet_accel_eth_input_stream_params_t params{};
    params.host_address = get_sockaddr();
    params.device_port = ANET_ACCEL_DEFAULT_ETH_DEVICE_PORT;
    params.max_payload_size = ANET_ACCEL_DEFAULT_ETH_MAX_PAYLOAD_SIZE;
    params.is_sync_enabled = false;
    params.frames_per_sync = 0;
    params.rate_limit_bytes_per_sec = 0;
    params.buffers_threshold = ANET_ACCEL_DEFAULT_BUFFERS_THRESHOLD;
    return params;
}

anet_accel_eth_output_stream_params_t AnetAccelRTDefaults::get_eth_output_stream_params()
{
    anet_accel_eth_output_stream_params_t params{};
    params.host_address = get_sockaddr();
    params.device_port = ANET_ACCEL_DEFAULT_ETH_DEVICE_PORT;
    params.max_payload_size = ANET_ACCEL_DEFAULT_ETH_MAX_PAYLOAD_SIZE;
    params.is_sync_enabled = true;
    return params;
}

anet_accel_pcie_input_stream_params_t AnetAccelRTDefaults::get_pcie_input_stream_params()
{
    anet_accel_pcie_input_stream_params_t params{};
    return params;
}

anet_accel_pcie_output_stream_params_t AnetAccelRTDefaults::get_pcie_output_stream_params()
{
    anet_accel_pcie_output_stream_params_t params{};
    return params;
}

anet_accel_integrated_input_stream_params_t AnetAccelRTDefaults::get_integrated_input_stream_params()
{
    anet_accel_integrated_input_stream_params_t params{};
    return params;
}

anet_accel_integrated_output_stream_params_t AnetAccelRTDefaults::get_integrated_output_stream_params()
{
    anet_accel_integrated_output_stream_params_t params{};
    return params;
}

anet_accel_mipi_input_stream_params_t AnetAccelRTDefaults::get_mipi_input_stream_params()
{
    anet_accel_mipi_input_stream_params_t params = {};

    params.mipi_rx_id = 0;
    params.data_type = ANET_ACCEL_MIPI_RX_TYPE_RAW_8;

    params.mipi_common_params.img_width_pixels = 1920;
    params.mipi_common_params.img_height_pixels = 1080;
    params.mipi_common_params.pixels_per_clock = ANET_ACCEL_MIPI_PIXELS_PER_CLOCK_4;
    params.mipi_common_params.number_of_lanes = 2;
    params.mipi_common_params.clock_selection = ANET_ACCEL_MIPI_CLOCK_SELECTION_AUTOMATIC;
    params.mipi_common_params.data_rate = 260;
    params.mipi_common_params.virtual_channel_index = 0;

    params.isp_enable = false;
    params.isp_params.isp_img_in_order = ANET_ACCEL_MIPI_ISP_IMG_IN_ORDER_GR_FIRST;
    params.isp_params.isp_img_out_data_type = ANET_ACCEL_MIPI_IMG_OUT_DATA_TYPE_RGB_888;
    params.isp_params.isp_crop_enable = false;
    params.isp_params.isp_crop_output_width_pixels = 1920;
    params.isp_params.isp_crop_output_height_pixels = 1080;
    params.isp_params.isp_crop_output_width_start_offset_pixels = 0;
    params.isp_params.isp_crop_output_height_start_offset_pixels = 0;
    params.isp_params.isp_test_pattern_enable = true;
    params.isp_params.isp_configuration_bypass = false;
    params.isp_params.isp_run_time_ae_enable = true;
    params.isp_params.isp_run_time_awb_enable = true;
    params.isp_params.isp_run_time_adt_enable = true;
    params.isp_params.isp_run_time_af_enable = false;
    params.isp_params.isp_run_time_calculations_interval_ms = 0;
    params.isp_params.isp_light_frequency = ANET_ACCEL_MIPI_ISP_LIGHT_FREQUENCY_50HZ;

    return params;
}

Expected<anet_accel_stream_parameters_t> AnetAccelRTDefaults::get_stream_parameters(anet_accel_stream_interface_t interface,
        anet_accel_stream_direction_t direction)
{
    anet_accel_stream_parameters_t params = {};
    params.stream_interface = interface;
    params.direction = direction;
    switch (params.stream_interface) {
    case ANET_ACCEL_STREAM_INTERFACE_PCIE:
        if (ANET_ACCEL_H2D_STREAM == direction) {
            params.pcie_input_params = get_pcie_input_stream_params();
        } else {
            params.pcie_output_params = get_pcie_output_stream_params();
        }
        break;
    case ANET_ACCEL_STREAM_INTERFACE_INTEGRATED:
        if (ANET_ACCEL_H2D_STREAM == direction) {
            params.integrated_input_params = get_integrated_input_stream_params();
        } else {
            params.integrated_output_params = get_integrated_output_stream_params();
        }
        break;
    case ANET_ACCEL_STREAM_INTERFACE_ETH:
        if (ANET_ACCEL_H2D_STREAM == direction) {
            params.eth_input_params = get_eth_input_stream_params();
        } else {
            params.eth_output_params = get_eth_output_stream_params();
        }
        break;
    case ANET_ACCEL_STREAM_INTERFACE_MIPI:
        if (ANET_ACCEL_H2D_STREAM == direction) {
            params.mipi_input_params = get_mipi_input_stream_params();
            break;
        } else {
            LOGGER__ERROR("Invalid stream interface");
            return make_unexpected(ANET_ACCEL_INVALID_ARGUMENT);
        }
    default:
        LOGGER__ERROR("Invalid stream interface");
        return make_unexpected(ANET_ACCEL_INVALID_ARGUMENT);
    }
    return params;
}

anet_accel_activate_network_group_params_t AnetAccelRTDefaults::get_active_network_group_params()
{
    anet_accel_activate_network_group_params_t params = {};
    return params;
}

ConfigureNetworkParams AnetAccelRTDefaults::get_configure_params(uint16_t batch_size, anet_accel_power_mode_t power_mode)
{
    ConfigureNetworkParams params = {};
    params.batch_size = batch_size;
    if (is_env_variable_on(FORCE_POWER_MODE_ULTRA_PERFORMANCE_ENV_VAR)) {
        power_mode = ANET_ACCEL_POWER_MODE_ULTRA_PERFORMANCE;
    }
    params.power_mode = power_mode;
    params.latency = ANET_ACCEL_LATENCY_NONE;
    return params;
}

anet_accel_network_parameters_t AnetAccelRTDefaults::get_network_parameters(uint16_t batch_size)
{
    anet_accel_network_parameters_t params = {};
    params.batch_size = batch_size;

    return params;
}

std::string AnetAccelRTDefaults::get_network_name(const std::string &net_group_name)
{
    std::string default_network_name = net_group_name + 
        ANET_ACCEL_DEFAULT_NETWORK_NAME_QUALIFIER + 
        net_group_name;

    return default_network_name;
}

anet_accel_format_t AnetAccelRTDefaults::expand_auto_format(const anet_accel_format_t &host_format, const anet_accel_format_t &hw_format)
{
    auto host_format_copy = host_format;
    if (ANET_ACCEL_FORMAT_TYPE_AUTO == host_format_copy.type) {
        host_format_copy.type = (ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_NMS_ON_CHIP == hw_format.order) ? ANET_ACCEL_FORMAT_TYPE_FLOAT32 : hw_format.type;
    }
    if (ANET_ACCEL_FORMAT_ORDER_AUTO == host_format_copy.order) {
        host_format_copy.order = get_default_host_format_order(hw_format);
    }
    return host_format_copy;
}

anet_accel_vdevice_params_t AnetAccelRTDefaults::get_vdevice_params()
{
    anet_accel_vdevice_params_t params = {};
    params.device_count = ANET_ACCEL_DEFAULT_DEVICE_COUNT;
    params.scheduling_algorithm = ANET_ACCEL_SCHEDULING_ALGORITHM_ROUND_ROBIN;
    params.device_ids = nullptr;
    params.group_id = ANET_ACCEL_DEFAULT_VDEVICE_GROUP_ID;
    params.multi_process_service = false;
    return params;
}

} /* namespace anet_accel_rt */
