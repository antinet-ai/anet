/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file pcie_device.hpp
 * @brief TODO: brief
 *
 * TODO: doc
 **/

#ifndef ANET_ACCEL_PCIE_DEVICE_H_
#define ANET_ACCEL_PCIE_DEVICE_H_

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/expected.hpp"

#include "vdma/vdma_device.hpp"


namespace anet_accel_rt
{

class PcieDevice : public VdmaDevice {
public:
    static Expected<std::vector<anet_accel_pcie_device_info_t>> scan();
    static Expected<std::unique_ptr<Device>> create();
    static Expected<std::unique_ptr<Device>> create(const anet_accel_pcie_device_info_t &device_info);
    static Expected<anet_accel_pcie_device_info_t> parse_pcie_device_info(const std::string &device_info_str,
        bool log_on_failure);
    static Expected<std::string> pcie_device_info_to_string(const anet_accel_pcie_device_info_t &device_info);
    static bool pcie_device_infos_equal(const anet_accel_pcie_device_info_t &first, const anet_accel_pcie_device_info_t &second);

    virtual ~PcieDevice() = default;

    virtual anet_accel_status reset_impl(CONTROL_PROTOCOL__reset_type_t reset_type) override;
    virtual anet_accel_status direct_write_memory(uint32_t address, const void *buffer, uint32_t size) override;
    virtual anet_accel_status direct_read_memory(uint32_t address, void *buffer, uint32_t size) override;
    virtual bool is_stream_interface_supported(const anet_accel_stream_interface_t& stream_interface) const override
    {
        switch (stream_interface) {
        case ANET_ACCEL_STREAM_INTERFACE_ETH:
        case ANET_ACCEL_STREAM_INTERFACE_INTEGRATED:
            return false;
        case ANET_ACCEL_STREAM_INTERFACE_PCIE:
        case ANET_ACCEL_STREAM_INTERFACE_MIPI:
            return true;
        default:
            LOGGER__ERROR("Invalid stream interface");
            return false;
        }
    }

    // TODO: used for tests
    void set_is_control_version_supported(bool value);
    virtual Expected<anet_accel_device_architecture_t> get_architecture() const override;

private:
    static Expected<std::vector<anet_accel_pcie_device_info_t>> get_pcie_devices_infos(const std::vector<AnetAccelRTDriver::DeviceInfo> &scan_results);

    PcieDevice(std::unique_ptr<AnetAccelRTDriver> &&driver, anet_accel_status &status);

    static Expected<AnetAccelRTDriver::DeviceInfo> find_device_info(const anet_accel_pcie_device_info_t &pcie_device_info);
};

} /* namespace anet_accel_rt */

#endif /* ANET_ACCEL_PCIE_DEVICE_H_ */
