/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file ethernet_utils.hpp
 * @brief TODO
 *
 * TODO
 **/

#ifndef __OS_ETHERNET_UTILS_H__
#define __OS_ETHERNET_UTILS_H__

#include <string>
#include <anet_accel/anet_accel_rt.h>
#include "anet_accel/expected.hpp"

#if defined(_MSC_VER)

#include <unordered_map>
#include <ifmib.h>

namespace anet_accel_rt
{

class NetworkInterface;
using NetworkInterfaces = std::vector<NetworkInterface>;

class NetworkInterface final
{
public:
    NetworkInterface(uint32_t index, const std::string& name, const std::string& friendly_name, const std::string& ip);
    ~NetworkInterface() = default;

    uint32_t index() const;
    std::string name() const;
    std::string friendly_name() const;
    std::string ip() const;
    
    static Expected<NetworkInterfaces> get_all_interfaces();

private:
    const uint32_t m_index;
    const std::string m_name;
    const std::string m_friendly_name;
    const std::string m_ip;    
};

static const uint32_t MacAddressSize = 6;
using MacAddress = std::array<uint8_t, MacAddressSize>;

class ArpTable final
{
public:
    ~ArpTable() = default;
    Expected<MacAddress> get_mac_address(uint32_t ip) const;
    
    static Expected<ArpTable> create(uint32_t interface_index);

private:
    ArpTable(const std::unordered_map<uint32_t, MacAddress>& table);

    std::unordered_map<uint32_t, MacAddress> m_table;
};

} /* namespace anet_accel_rt */

#else

#include <net/if.h>

#endif

namespace anet_accel_rt
{

class EthernetUtils final
{
public:
    EthernetUtils() = delete;

    #if defined(_MSC_VER)
    static const uint32_t MAX_INTERFACE_SIZE = MAX_INTERFACE_NAME_LEN;
    #else
    static const uint32_t MAX_INTERFACE_SIZE = IFNAMSIZ;
    #endif

    static Expected<std::string> get_interface_from_board_ip(const std::string &board_ip);
    static Expected<std::string> get_ip_from_interface(const std::string &interface_name);

private:
    #if defined(__GNUG__)
    static Expected<std::string> get_interface_from_arp_entry(char *arp_entry);
    #endif
};

} /* namespace anet_accel_rt */

#endif /* __OS_ETHERNET_UTILS_H__ */
