/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file driver_os_specific.hpp
 * @brief Contains some functions for anet_accel_rt driver which have OS specific implementation.
 **/

#ifndef _ANET_ACCEL_DRIVER_OS_SPECIFIC_HPP_
#define _ANET_ACCEL_DRIVER_OS_SPECIFIC_HPP_

#include "anet_accel/expected.hpp"
#include "common/file_descriptor.hpp"
#include "vdma/driver/anet_accel_rt_driver.hpp"

#ifdef _WIN32
#include "anet_accel_ioctl_common.h" //  for tCompatibleAnetAccelIoctlData
#endif

namespace anet_accel_rt
{

using DeviceInfo = AnetAccelRTDriver::DeviceInfo;
using DeviceType = AnetAccelRTDriver::DeviceType;

Expected<FileDescriptor> open_device_file(const std::string &path);
Expected<DeviceInfo> query_device(DeviceType device_type, const std::string &device_name);
Expected<std::vector<DeviceInfo>> scan_devices_by_type(DeviceType device_type);

anet_accel_status convert_errno_to_anet_accel_status(int err, const char* ioctl_name);

#ifndef _WIN32

// Runs the ioctl, returns errno value (or 0 on success)
int run_anet_accel_ioctl(underlying_handle_t file, uint32_t ioctl_code, void *param);

#else /* _WIN32 */

/**
 * On windows, all IOCTLs shares the same structure for input and output (tCompatibleAnetAccelIoctlData).
 * To make windows and linux code the same, we need to convert the actual structure type to the compatible structure.
 *
 * This template static class is used to covert to compatible (for input parameters) and from compatible (for output
 * parameters).
 */
template<typename PointerType>
class WindowsIoctlParamCast final {
public:
    static tCompatibleAnetAccelIoctlData to_compatible(PointerType param_ptr);
    static void from_compatible(const tCompatibleAnetAccelIoctlData& data, PointerType param_ptr);
};


int run_ioctl_compatible_data(underlying_handle_t file, uint32_t ioctl_code, tCompatibleAnetAccelIoctlData& data);

// Runs the ioctl, returns GetLastError() value (or 0 on success)
template<typename PointerType>
int run_anet_accel_ioctl(underlying_handle_t file, uint32_t ioctl_code, PointerType param)
{
    static_assert(
        (std::is_pointer<PointerType>::value) || (std::is_same<PointerType, nullptr_t>::value),
        "run_ioctl is accepting only pointer or nullptr_t as param");

    tCompatibleAnetAccelIoctlData data = WindowsIoctlParamCast<PointerType>::to_compatible(param);
    int result = run_ioctl_compatible_data(file, ioctl_code, data);
    WindowsIoctlParamCast<PointerType>::from_compatible(data, param);
    return result;
}

#endif

} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_DRIVER_OS_SPECIFIC_HPP_ */
