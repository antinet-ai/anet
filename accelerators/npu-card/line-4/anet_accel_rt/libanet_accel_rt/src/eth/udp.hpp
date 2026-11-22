/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file udp.hpp
 * @brief Defines udp transport method.
 *
 * DEPRECATED: ethernet/UDP firmware control is no longer supported. This class
 * is retained as a header-only stub so that legacy call sites continue to
 * compile; every method now returns ANET_ACCEL_NOT_SUPPORTED. The class will be
 * removed in a future release.
 **/

#ifndef __OS_UDP_H__
#define __OS_UDP_H__

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/expected.hpp"

#include "common/socket.hpp"


namespace anet_accel_rt
{

typedef struct sockaddr_in UDP__sockaddr_in_t;
typedef struct timeval UDP__timeout_t;

// DEPRECATED: ethernet/UDP fw-control is no longer supported; all methods are stubs.
class Udp final {
public:
    static Expected<Udp> create(struct in_addr device_ip, uint16_t device_port, struct in_addr host_ip,
        uint16_t host_port)
    {
        (void)device_ip;
        (void)device_port;
        (void)host_ip;
        (void)host_port;
        return make_unexpected(ANET_ACCEL_NOT_SUPPORTED);
    }

    anet_accel_status set_timeout(const std::chrono::milliseconds timeout_ms)
    {
        (void)timeout_ms;
        return ANET_ACCEL_NOT_SUPPORTED;
    }

    anet_accel_status send(uint8_t *buffer, size_t *size, bool use_padding, size_t max_payload_size)
    {
        (void)buffer;
        (void)size;
        (void)use_padding;
        (void)max_payload_size;
        return ANET_ACCEL_NOT_SUPPORTED;
    }

    anet_accel_status recv(uint8_t *buffer, size_t *size)
    {
        (void)buffer;
        (void)size;
        return ANET_ACCEL_NOT_SUPPORTED;
    }

    anet_accel_status abort()
    {
        return ANET_ACCEL_NOT_SUPPORTED;
    }

    anet_accel_status has_data(bool log_timeouts_in_debug = false)
    {
        (void)log_timeouts_in_debug;
        return ANET_ACCEL_NOT_SUPPORTED;
    }

    anet_accel_status fw_interact(uint8_t *request_buffer, size_t request_size, uint8_t *response_buffer,
        size_t *response_size, uint32_t expected_sequence)
    {
        (void)request_buffer;
        (void)request_size;
        (void)response_buffer;
        (void)response_size;
        (void)expected_sequence;
        return ANET_ACCEL_NOT_SUPPORTED;
    }

    anet_accel_status set_max_number_of_attempts(uint8_t max_number_of_attempts)
    {
        (void)max_number_of_attempts;
        return ANET_ACCEL_NOT_SUPPORTED;
    }

    UDP__sockaddr_in_t m_host_address;
    socklen_t m_host_address_length;
    UDP__sockaddr_in_t m_device_address;
    socklen_t m_device_address_length;
    UDP__timeout_t m_timeout;

private:
    Udp(struct in_addr device_ip, uint16_t device_port, struct in_addr host_ip, uint16_t host_port,
        Socket &&socket, anet_accel_status &status) :
        m_host_address(),
        m_host_address_length(0),
        m_device_address(),
        m_device_address_length(0),
        m_timeout()
    {
        (void)device_ip;
        (void)device_port;
        (void)host_ip;
        (void)host_port;
        (void)socket;
        status = ANET_ACCEL_NOT_SUPPORTED;
    }
};

} /* namespace anet_accel_rt */

#endif /* __OS_UDP_H__ */
