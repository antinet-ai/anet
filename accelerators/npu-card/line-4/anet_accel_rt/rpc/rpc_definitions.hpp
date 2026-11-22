/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file rpc_definitions.hpp
 * @brief Common defines used by anet_accel_rt service and libanet_accel_rt
 **/

#ifndef _ANET_ACCEL_RPC_DEFINITIONS_HPP_
#define _ANET_ACCEL_RPC_DEFINITIONS_HPP_

#include "common/internal_env_vars.hpp"

namespace anet_accel_rt
{

#ifdef _WIN32
static const std::string ANET_ACCEL_RT_SERVICE_DEFAULT_ADDR = "127.0.0.1:50051";
static const std::string ANET_ACCEL_RT_SERVICE_NAMED_MUTEX = "Global\\AnetAccelRTServiceMutex";
#else
static const std::string ANET_ACCEL_UDS_PREFIX = "unix://";
static const std::string ANET_ACCEL_DEFAULT_SERVICE_ADDR = "/tmp/anet_accel_rt_uds.sock";
static const std::string ANET_ACCEL_RT_SERVICE_DEFAULT_ADDR = ANET_ACCEL_UDS_PREFIX + ANET_ACCEL_DEFAULT_SERVICE_ADDR;
#endif
static const std::chrono::seconds ANET_ACCEL_KEEPALIVE_INTERVAL(2);

#define INVALID_CB_INDEX (UINT32_MAX)
#define INVALID_STREAM_NAME ("INVALID_STREAM_NAME")

static const std::string ANET_ACCEL_RT_SERVICE_ADDRESS = []() {
    auto addr = get_env_variable(ANET_ACCEL_RT_SERVICE_ADDRESS_ENV_VAR);
    if (addr) {
        return addr.value();
    } else {
        return ANET_ACCEL_RT_SERVICE_DEFAULT_ADDR; // Default value if environment variable is not set
    }
}();

typedef enum {
    CALLBACK_TYPE_TRANSFER              = 0,
    CALLBACK_TYPE_INFER_REQUEST         = 1,
} callback_type_t;

class VDeviceIdentifier {
public:
    VDeviceIdentifier(uint32_t vdevice_handle) : m_vdevice_handle(vdevice_handle)
    {}

    bool equals(const VDeviceIdentifier &other)
    {
        return (this->m_vdevice_handle == other.m_vdevice_handle);
    }

    uint32_t m_vdevice_handle;
};

class NetworkGroupIdentifier {
public:
    NetworkGroupIdentifier(VDeviceIdentifier vdevice_identifier, uint32_t network_group_handle) :
        m_vdevice_identifier(vdevice_identifier),
        m_network_group_handle(network_group_handle)
    {}

    bool equals(const NetworkGroupIdentifier &other)
    {
        return ((this->m_vdevice_identifier.equals(other.m_vdevice_identifier)) &&
            (this->m_network_group_handle == other.m_network_group_handle));
    }

    VDeviceIdentifier m_vdevice_identifier;
    uint32_t m_network_group_handle;
};

class VStreamIdentifier {
public:
    VStreamIdentifier(NetworkGroupIdentifier network_group_identifier, uint32_t vstream_handle) :
        m_network_group_identifier(network_group_identifier),
        m_vstream_handle(vstream_handle)
    {}

    bool equals(const VStreamIdentifier &other)
    {
        return ((this->m_network_group_identifier.equals(other.m_network_group_identifier)) &&
            (this->m_vstream_handle == other.m_vstream_handle));
    }

    NetworkGroupIdentifier m_network_group_identifier;
    uint32_t m_vstream_handle;
};

}

#endif