/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file pcie_device.cpp
 * @brief TODO: brief
 *
 * TODO: doc
 **/

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/device.hpp"
#include "anet_accel/hef.hpp"

#include "byte_order.h"
#include "common/utils.hpp"
#include "common/compiler_extensions_compat.hpp"

#include "vdma/pcie/pcie_device.hpp"
#include "device_common/control.hpp"
#include "vdma/driver/anet_accel_rt_driver.hpp"
#include "core_op/resource_manager/resource_manager.hpp"
#include "vdma/vdma_config_manager.hpp"
#include "vdma/pcie/pcie_device_hrpc_client.hpp"

#include <new>
#include <algorithm>


namespace anet_accel_rt
{

Expected<std::vector<anet_accel_pcie_device_info_t>> PcieDevice::scan()
{
    auto scan_results = AnetAccelRTDriver::scan_devices();
    CHECK_EXPECTED(scan_results);

    return get_pcie_devices_infos(scan_results.value());
}

Expected<std::vector<anet_accel_pcie_device_info_t>> PcieDevice::get_pcie_devices_infos(const std::vector<AnetAccelRTDriver::DeviceInfo> &scan_results)
{
    std::vector<anet_accel_pcie_device_info_t> out_results;
    out_results.reserve(scan_results.size());
    for (const auto &scan_result : scan_results) {
        const bool DONT_LOG_ON_FAILURE = true;
        auto device_info = parse_pcie_device_info(scan_result.device_id, DONT_LOG_ON_FAILURE);
        if (device_info) {
            out_results.emplace_back(device_info.release());
        }
    }

    return out_results;
}

Expected<std::unique_ptr<Device>> PcieDevice::create()
{
    auto scan_results = AnetAccelRTDriver::scan_devices();
    CHECK_EXPECTED(scan_results);
    
    CHECK_AS_EXPECTED(scan_results->size() >= 1, ANET_ACCEL_INVALID_OPERATION,
        "There are no PCIe devices on the system");
    if (scan_results->size() > 1) {
        auto first_acc_type = scan_results->at(0).accelerator_type;
        for (const auto &scan_result : scan_results.value()) {
            CHECK_AS_EXPECTED(first_acc_type == scan_result.accelerator_type, ANET_ACCEL_INVALID_OPERATION,
                "Multiple accelerator types detected (AnetAccel8, AnetAccel10). Please specify the device to use.");
        }
    }

    auto pcie_infos = get_pcie_devices_infos(scan_results.value());
    CHECK_EXPECTED(pcie_infos, "Failed getting pcie devices infos");

    // choose first device
    return create(pcie_infos->at(0));
}

Expected<std::unique_ptr<Device>> PcieDevice::create(const anet_accel_pcie_device_info_t &pcie_device_info)
{
    auto device_info = find_device_info(pcie_device_info);
    CHECK_EXPECTED(device_info);

    CHECK(AnetAccelRTDriver::AcceleratorType::NNC_ACCELERATOR == device_info->accelerator_type,
        ANET_ACCEL_NOT_SUPPORTED, "AnetAccel1X Devices are only supported in versions 5.0.0 and above. ");

    auto driver = AnetAccelRTDriver::create(device_info->device_id, device_info->dev_path);
    CHECK_EXPECTED(driver);

    anet_accel_status status = ANET_ACCEL_UNINITIALIZED;
    auto pcie_device = std::unique_ptr<PcieDevice>(new (std::nothrow) PcieDevice(driver.release(), status));
    CHECK_NOT_NULL_AS_EXPECTED(pcie_device, ANET_ACCEL_OUT_OF_HOST_MEMORY);
    CHECK_SUCCESS_AS_EXPECTED(status, "Failed creating PcieDevice");

    // Upcasting to Device unique_ptr (from PcieDevice unique_ptr)
    auto device = std::unique_ptr<Device>(std::move(pcie_device));
    return device;
}

// same format as in lspci - [<domain>].<bus>.<device>.<func> 
// domain (0 to ffff) bus (0 to ff), device (0 to 1f) and function (0 to 7).
static const char *DEVICE_ID_STRING_FMT_SHORT = "%02x:%02x.%d";
static constexpr int DEVICE_ID_ELEMENTS_COUNT_SHORT = 3;
static constexpr int DEVICE_ID_STRING_LENGTH_SHORT = 7; // Length without null terminator

static const char *DEVICE_ID_STRING_FMT_LONG = "%04x:%02x:%02x.%d";
static constexpr int DEVICE_ID_ELEMENTS_COUNT_LONG = 4;
static constexpr int DEVICE_ID_STRING_LENGTH_LONG = 12; // Length without null terminator

static constexpr int DEVICE_ID_MAX_STRING_LENGTH = std::max(DEVICE_ID_STRING_LENGTH_SHORT, DEVICE_ID_STRING_LENGTH_LONG);

Expected<anet_accel_pcie_device_info_t> PcieDevice::parse_pcie_device_info(const std::string &device_info_str,
    bool log_on_failure)
{
    anet_accel_pcie_device_info_t device_info{};
    int scanf_res = sscanf(device_info_str.c_str(), DEVICE_ID_STRING_FMT_LONG,
        &device_info.domain, &device_info.bus, &device_info.device, &device_info.func);
    if (DEVICE_ID_ELEMENTS_COUNT_LONG != scanf_res) {
        // Domain not included, trying short
        device_info.domain = ANET_ACCEL_PCIE_ANY_DOMAIN;
        scanf_res = sscanf(device_info_str.c_str(), DEVICE_ID_STRING_FMT_SHORT,
            &device_info.bus, &device_info.device, &device_info.func);
        if (DEVICE_ID_ELEMENTS_COUNT_SHORT != scanf_res) {
            if (log_on_failure) {
                LOGGER__ERROR("Invalid device info string (format is [<domain>].<bus>.<device>.<func>) {}", device_info_str);
            }
            return make_unexpected(ANET_ACCEL_INVALID_ARGUMENT);
        }
    }

    return device_info;
}

Expected<std::string> PcieDevice::pcie_device_info_to_string(const anet_accel_pcie_device_info_t &device_info)
{
    char device_string[DEVICE_ID_MAX_STRING_LENGTH + 1] = { 0 };

    if (ANET_ACCEL_PCIE_ANY_DOMAIN != device_info.domain) {
        int res = snprintf(device_string, DEVICE_ID_STRING_LENGTH_LONG + 1, DEVICE_ID_STRING_FMT_LONG, 
            device_info.domain, device_info.bus, device_info.device, device_info.func);
        // If the users give invalid device_info on release, they will get an invalid string.
        CHECK_AS_EXPECTED((DEVICE_ID_STRING_LENGTH_LONG) == res, ANET_ACCEL_INVALID_ARGUMENT, "Invalid device info");
    }
    else {
        int res = snprintf(device_string, DEVICE_ID_STRING_LENGTH_SHORT + 1, DEVICE_ID_STRING_FMT_SHORT, 
            device_info.bus, device_info.device, device_info.func);
        // If the users gives invalid device_info on release, they will get an invalid string.
        CHECK_AS_EXPECTED((DEVICE_ID_STRING_LENGTH_SHORT) == res, ANET_ACCEL_INVALID_ARGUMENT, "Invalid device info");
    }

    return std::string(device_string);
}

bool PcieDevice::pcie_device_infos_equal(const anet_accel_pcie_device_info_t &first, const anet_accel_pcie_device_info_t &second)
{
    const bool bdf_equal = (first.bus == second.bus) && (first.device == second.device) && (first.func == second.func);
    const bool domain_equal = (ANET_ACCEL_PCIE_ANY_DOMAIN == first.domain) || (ANET_ACCEL_PCIE_ANY_DOMAIN == second.domain) ||
        (first.domain == second.domain);
    return bdf_equal && domain_equal;
}

PcieDevice::PcieDevice(std::unique_ptr<AnetAccelRTDriver> &&driver, anet_accel_status &status) :
    VdmaDevice(std::move(driver), Device::Type::PCIE, status)
{
    if (status != ANET_ACCEL_SUCCESS) {
        LOGGER__ERROR("Failed to create VdmaDevice");
        return;
    }

    if (m_driver->is_fw_loaded()) {
        status = update_fw_state();
        if (ANET_ACCEL_SUCCESS != status) {
            LOGGER__ERROR("update_fw_state() failed with status {}", status);
            return;
        }
    } else {
        LOGGER__WARNING("FW is not loaded to the device. Please load FW before using the device.");
        m_is_control_version_supported = false;
    }

    status = ANET_ACCEL_SUCCESS;
}

void PcieDevice::set_is_control_version_supported(bool value)
{
    m_is_control_version_supported = value;
}

Expected<anet_accel_device_architecture_t> PcieDevice::get_architecture() const
{
    if (!m_driver->is_fw_loaded()) {
        LOGGER__WARNING("FW is not loaded to the device. Please load FW before using the device.");
        return make_unexpected(ANET_ACCEL_INVALID_OPERATION);
    }

    return Expected<anet_accel_device_architecture_t>(m_device_architecture);
}

anet_accel_status PcieDevice::direct_write_memory(uint32_t address, const void *buffer, uint32_t size)
{
    return m_driver->write_memory(AnetAccelRTDriver::MemoryType::DIRECT_MEMORY, address, buffer, size);
}

anet_accel_status PcieDevice::direct_read_memory(uint32_t address, void *buffer, uint32_t size)
{
    return m_driver->read_memory(AnetAccelRTDriver::MemoryType::DIRECT_MEMORY, address, buffer, size);
}

anet_accel_status PcieDevice::reset_impl(CONTROL_PROTOCOL__reset_type_t reset_type)
{
    CONTROL_PROTOCOL__request_t request = {};
    CONTROL_PROTOCOL__response_t response = {};
    bool is_expecting_response = true;

    CHECK(CONTROL_PROTOCOL__RESET_TYPE__CHIP != reset_type, ANET_ACCEL_INVALID_OPERATION,
        "Chip reset is not supported for PCIe device.");

    if ((CONTROL_PROTOCOL__RESET_TYPE__FORCED_SOFT == reset_type) || (CONTROL_PROTOCOL__RESET_TYPE__SOFT == reset_type)) {
        is_expecting_response = false; // TODO: Check boot source, set is_expecting_response = (boot_source != pcie)
    }

    const size_t request_size = CONTROL_PROTOCOL__pack_reset_request(&request, reset_type);

    LOGGER__DEBUG("Sending reset request");
    anet_accel_status status = this->fw_interact((uint8_t*)&request, request_size, (uint8_t*)&response);
    // fw_interact should return failure if response is not expected
    // TODO: fix logic with respect to is_expecting_response, implement wait_for_wakeup();
    if (ANET_ACCEL_SUCCESS == status) {
        CHECK(response.status.major_status == 0, ANET_ACCEL_INTERNAL_FAILURE, "Failed pcie-reset with fw-status: {}",
            BYTE_ORDER__dtohl(response.status.major_status));
        CHECK(is_expecting_response, ANET_ACCEL_INTERNAL_FAILURE, "Recived valid response from FW for control who is not expecting one.");
    } else if ((ANET_ACCEL_DRIVER_TIMEOUT == status) && (!is_expecting_response)){
        status = ANET_ACCEL_SUCCESS;
    } else {
        return status;
    }

    LOGGER__DEBUG("Board has been reset successfully");
    return ANET_ACCEL_SUCCESS;
}

Expected<AnetAccelRTDriver::DeviceInfo> PcieDevice::find_device_info(const anet_accel_pcie_device_info_t &pcie_device_info)
{
    auto scan_results = AnetAccelRTDriver::scan_devices();
    CHECK_EXPECTED(scan_results);

    // Find device index based on the information from "device_info"
    for (const auto &scan_result : scan_results.value()) {
        const bool DONT_LOG_ON_FAILURE = false;
        auto scanned_info = parse_pcie_device_info(scan_result.device_id, DONT_LOG_ON_FAILURE);
        if (!scanned_info) {
            continue;
        }

        const bool match = (pcie_device_info.bus == scanned_info->bus) && 
           (pcie_device_info.device == scanned_info->device) &&
           (pcie_device_info.func == scanned_info->func) &&
           ((ANET_ACCEL_PCIE_ANY_DOMAIN == pcie_device_info.domain) || (pcie_device_info.domain == scanned_info->domain));
        if (match) {
            return AnetAccelRTDriver::DeviceInfo(scan_result);
        }
    }

    LOGGER__ERROR("Requested device not found");
    return make_unexpected(ANET_ACCEL_INVALID_ARGUMENT);
}

} /* namespace anet_accel_rt */
