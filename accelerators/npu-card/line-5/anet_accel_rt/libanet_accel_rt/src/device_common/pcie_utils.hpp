/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file pcie_utils.hpp
 * @brief Declaration of PCIe utils
 **/

 #ifndef _ANET_ACCEL_PCIE_UTILS_HPP_
 #define _ANET_ACCEL_PCIE_UTILS_HPP_
 
 #include "anet_accel/anet_accel_rt.h"
 #include "anet_accel/expected.hpp"
 
 #include <vector>
 #include <string>
 
 
 namespace anet_accel_rt
 {

class PcieUtils {
public:
    static Expected<std::vector<anet_accel_pcie_device_info_t>> scan();
    static Expected<anet_accel_pcie_device_info_t> parse_pcie_device_info(const std::string &device_info_str);
    static Expected<std::string> pcie_device_info_to_string(const anet_accel_pcie_device_info_t &device_info);
    static bool are_pcie_device_infos_equal(const anet_accel_pcie_device_info_t &first, const anet_accel_pcie_device_info_t &second);
    static std::string remove_pci_prefix(const std::string &device_info_str);
};
 
 } /* namespace anet_accel_rt */
 
 #endif /* _ANET_ACCEL_USB_UTILS_HPP_ */
 