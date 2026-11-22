/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file connection_context.hpp
 * @brief Connection Context - holds the driver instance
 **/

#ifndef _ANET_ACCEL_CONNECTION_CONTEXT_HPP_
#define _ANET_ACCEL_CONNECTION_CONTEXT_HPP_

#include "anet_accel/expected.hpp"
#include "anet_accel/device.hpp"

#include <memory>
#include <string>

static const std::string SERVER_ADDR_USE_UNIX_SOCKET = "unix-socket";

namespace anet_accel_rt
{

class AnetAccelRTDriver;

class ConnectionContext
{
public:
    static Expected<std::shared_ptr<ConnectionContext>> create_client_shared(const std::string &device_id);
    static Expected<std::shared_ptr<ConnectionContext>> create_server_shared(const std::string &device_id);

    bool is_accepting() const { return m_is_accepting; }
    virtual std::shared_ptr<AnetAccelRTDriver> get_driver() { return nullptr; };
    virtual Device::Type device_type() = 0;

    ConnectionContext(bool is_accepting) : m_is_accepting(is_accepting) {}
    virtual ~ConnectionContext() = default;

protected:
    bool m_is_accepting;
};

} // namespace anet_accel_rt

#endif // _ANET_ACCEL_CONNECTION_CONTEXT_HPP_