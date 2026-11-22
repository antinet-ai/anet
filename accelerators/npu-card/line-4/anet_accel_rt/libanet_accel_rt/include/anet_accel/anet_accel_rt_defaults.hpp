/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file anet_accel_rt_defaults.hpp
 * @brief 
 **/

#ifndef _ANET_ACCEL_ANET_ACCEL_RT_DEFAULTS_HPP_
#define _ANET_ACCEL_ANET_ACCEL_RT_DEFAULTS_HPP_

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/expected.hpp"
#include "anet_accel/network_group.hpp"

/** anet_accel_rt namespace */
namespace anet_accel_rt
{

#define ANET_ACCEL_DEFAULT_NETWORK_NAME_QUALIFIER (std::string("/"))


class ANET_ACCEL_RTAPI AnetAccelRTDefaults final
{
public:
    AnetAccelRTDefaults() = delete;

    static Expected<anet_accel_format_order_t> get_device_format_order(uint32_t compiler_format_order);
    static anet_accel_format_order_t get_default_host_format_order(const anet_accel_format_t &device_format);

    static anet_accel_format_t expand_auto_format(const anet_accel_format_t &host_format, const anet_accel_format_t &hw_format);
    static anet_accel_format_t get_user_buffer_format();
    static anet_accel_format_t get_user_buffer_format(bool unused, anet_accel_format_type_t format_type);

    static anet_accel_transform_params_t get_transform_params(bool unused, anet_accel_format_type_t format_type);
    static anet_accel_transform_params_t get_transform_params(const anet_accel_stream_info_t &stream_info);
    static anet_accel_transform_params_t get_transform_params();

    static anet_accel_vstream_params_t get_vstreams_params();
    static anet_accel_vstream_params_t get_vstreams_params(bool unused, anet_accel_format_type_t format_type);

    static Expected<anet_accel_stream_parameters_t> get_stream_parameters(anet_accel_stream_interface_t interface,
            anet_accel_stream_direction_t direction);

    static ConfigureNetworkParams get_configure_params(uint16_t batch_size = ANET_ACCEL_DEFAULT_BATCH_SIZE,
        anet_accel_power_mode_t power_mode = ANET_ACCEL_POWER_MODE_PERFORMANCE);
    static anet_accel_network_parameters_t get_network_parameters(uint16_t batch_size = ANET_ACCEL_DEFAULT_BATCH_SIZE);
    static std::string get_network_name(const std::string &net_group_name);
    static anet_accel_activate_network_group_params_t get_active_network_group_params();

    static anet_accel_vdevice_params_t get_vdevice_params();

private:
    static struct sockaddr_in get_sockaddr();
    static anet_accel_eth_input_stream_params_t get_eth_input_stream_params();
    static anet_accel_eth_output_stream_params_t get_eth_output_stream_params();
    static anet_accel_pcie_input_stream_params_t get_pcie_input_stream_params();
    static anet_accel_pcie_output_stream_params_t get_pcie_output_stream_params();
    static anet_accel_integrated_input_stream_params_t get_integrated_input_stream_params();
    static anet_accel_integrated_output_stream_params_t get_integrated_output_stream_params();
    static anet_accel_mipi_input_stream_params_t get_mipi_input_stream_params();
};

} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_ANET_ACCEL_RT_DEFAULTS_HPP_ */
