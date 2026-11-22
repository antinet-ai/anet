/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file eth_device.hpp
 * @brief EthernetDevice class.
 *
 * DEPRECATED: ethernet/UDP firmware control is no longer supported. This class
 * is retained as a header-only stub so that legacy call sites continue to
 * compile; every method now returns ANET_ACCEL_NOT_SUPPORTED. The class will be
 * removed in a future release.
 **/

#ifndef ANET_ACCEL_ETH_DEVICE_H_
#define ANET_ACCEL_ETH_DEVICE_H_

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/expected.hpp"

#include "device_common/device_internal.hpp"
#include "eth/udp.hpp"
#include "eth/hcp_config_core_op.hpp"


namespace anet_accel_rt
{

// DEPRECATED: ethernet/UDP fw-control is no longer supported; all methods are stubs.
class EthernetDevice : public DeviceBase {
public:
    virtual anet_accel_status fw_interact_impl(uint8_t *request_buffer, size_t request_size, uint8_t *response_buffer) override
    {
        (void)request_buffer;
        (void)request_size;
        (void)response_buffer;
        return ANET_ACCEL_NOT_SUPPORTED;
    }

    virtual Expected<size_t> read_log(MemoryView &buffer, anet_accel_cpu_id_t cpu_id) override
    {
        (void)buffer;
        (void)cpu_id;
        return make_unexpected(ANET_ACCEL_NOT_SUPPORTED);
    }

    virtual anet_accel_status wait_for_wakeup() override
    {
        return ANET_ACCEL_NOT_SUPPORTED;
    }

    virtual void shutdown_core_ops() override {}

    virtual anet_accel_reset_device_mode_t get_default_reset_mode() override
    {
        return ANET_ACCEL_RESET_DEVICE_MODE_CHIP;
    }

    virtual anet_accel_status reset_impl(CONTROL_PROTOCOL__reset_type_t reset_type) override
    {
        (void)reset_type;
        return ANET_ACCEL_NOT_SUPPORTED;
    }

    virtual bool is_stream_interface_supported(const anet_accel_stream_interface_t &stream_interface) const override
    {
        (void)stream_interface;
        return false;
    }

    static Expected<std::vector<anet_accel_eth_device_info_t>> scan(const std::string &interface_name,
        std::chrono::milliseconds timeout)
    {
        (void)interface_name;
        (void)timeout;
        return make_unexpected(ANET_ACCEL_NOT_SUPPORTED);
    }

    static Expected<std::vector<anet_accel_eth_device_info_t>> scan_by_host_address(const std::string &host_address,
        std::chrono::milliseconds timeout)
    {
        (void)host_address;
        (void)timeout;
        return make_unexpected(ANET_ACCEL_NOT_SUPPORTED);
    }

    static Expected<anet_accel_eth_device_info_t> parse_eth_device_info(const std::string &ip_addr, bool log_on_failure)
    {
        (void)ip_addr;
        (void)log_on_failure;
        return make_unexpected(ANET_ACCEL_NOT_SUPPORTED);
    }

    static Expected<std::unique_ptr<EthernetDevice>> create(const anet_accel_eth_device_info_t &device_info)
    {
        (void)device_info;
        return make_unexpected(ANET_ACCEL_NOT_SUPPORTED);
    }

    static Expected<std::unique_ptr<EthernetDevice>> create(const std::string &ip_addr)
    {
        (void)ip_addr;
        return make_unexpected(ANET_ACCEL_NOT_SUPPORTED);
    }

    anet_accel_eth_device_info_t get_device_info() const
    {
        return {};
    }

    virtual const char* get_dev_id() const override
    {
        return "";
    }

protected:
    virtual Expected<D2H_EVENT_MESSAGE_t> read_notification() override
    {
        return make_unexpected(ANET_ACCEL_NOT_SUPPORTED);
    }

    virtual anet_accel_status disable_notifications() override
    {
        return ANET_ACCEL_NOT_SUPPORTED;
    }

    virtual Expected<ConfiguredNetworkGroupVector> add_hef(Hef &hef, const NetworkGroupsParamsMap &configure_params) override
    {
        (void)hef;
        (void)configure_params;
        return make_unexpected(ANET_ACCEL_NOT_SUPPORTED);
    }

private:
    EthernetDevice(const anet_accel_eth_device_info_t &device_info, Udp &&control_udp, anet_accel_status &status) :
        DeviceBase::DeviceBase(Device::Type::ETH)
    {
        (void)device_info;
        (void)control_udp;
        status = ANET_ACCEL_NOT_SUPPORTED;
    }
};

} /* namespace anet_accel_rt */

#endif /* ANET_ACCEL_ETH_DEVICE_H_ */
