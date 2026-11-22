/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file usb_utils_nolibusb.cpp
 * @brief Implementation of USB utils without libusb
 **/

#include "anet_accel/anet_accel_rt.h"
#include "device_common/usb/usb_utils.hpp"

namespace anet_accel_rt
{

Expected<std::shared_ptr<LibusbDeviceHandle>> LibusbDeviceHandle::create(libusb_device *)
{
    return make_unexpected(ANET_ACCEL_NOT_SUPPORTED);
}

LibusbDeviceHandle::LibusbDeviceHandle(libusb_device_handle *handle)
    : m_handle(handle)
{}

LibusbDeviceHandle::~LibusbDeviceHandle() = default;

Expected<std::vector<anet_accel_usb_device_info_t>> UsbUtils::scan()
{
    return std::vector<anet_accel_usb_device_info_t>();
}

Expected<std::shared_ptr<LibusbDeviceHandle>> UsbUtils::open_usb_device(const anet_accel_usb_device_info_t &)
{
    return make_unexpected(ANET_ACCEL_NOT_SUPPORTED);
}

Expected<void*> UsbUtils::get_libusb_context()
{
    return make_unexpected(ANET_ACCEL_NOT_SUPPORTED);
}

} /* namespace anet_accel_rt */