/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file usb_session_common.cpp
 * @brief USB AnetAccel Session Common Implementation
 **/

#include "hrpc/session_internal/usb/usb_session.hpp"
#include "common/utils.hpp"
#include "device_common/usb/usb_utils.hpp"
#include "vdma/transfer_common.hpp"

namespace anet_accel_rt
{

UsbSession::UsbSession(uint16_t port, usb_interface_t interface)
    : Session(port), m_interface(interface)
{}

anet_accel_status UsbSession::write(const uint8_t *buffer, size_t size, std::chrono::milliseconds timeout)
{
    anet_accel_status transfer_status = ANET_ACCEL_UNINITIALIZED;
    auto status = wait_for_write_async_ready(size, timeout);
    CHECK_SUCCESS(status);

    status = Session::write_async(buffer, size, [&] (anet_accel_status status) {
        {
            std::unique_lock<std::mutex> lock(m_write_mutex);
            assert(ANET_ACCEL_UNINITIALIZED != status);
            transfer_status = (ANET_ACCEL_STREAM_ABORT == status) ? ANET_ACCEL_COMMUNICATION_CLOSED : status;
        }
        m_write_cv.notify_one();
    });
    CHECK_SUCCESS(status);

    std::unique_lock<std::mutex> lock(m_write_mutex);
    bool completed = m_write_cv.wait_for(lock, timeout, [&] {
        return ANET_ACCEL_UNINITIALIZED != transfer_status;
    });
    
    CHECK(completed, ANET_ACCEL_TIMEOUT, "Timeout waiting for write completion ({}B)", size);

    return transfer_status;
}

anet_accel_status UsbSession::read(uint8_t *buffer, size_t size, std::chrono::milliseconds timeout)
{
    anet_accel_status transfer_status = ANET_ACCEL_UNINITIALIZED;
    auto status = wait_for_read_async_ready(size, timeout);
    CHECK_SUCCESS(status);

    status = Session::read_async(buffer, size, [&] (anet_accel_status status) {
        {
            std::unique_lock<std::mutex> lock(m_read_mutex);
            assert(ANET_ACCEL_UNINITIALIZED != status);
            transfer_status = (ANET_ACCEL_STREAM_ABORT == status) ? ANET_ACCEL_COMMUNICATION_CLOSED : status;
        }
        m_read_cv.notify_one();
    });
    CHECK_SUCCESS(status);

    std::unique_lock<std::mutex> lock(m_read_mutex);
    bool completed = m_read_cv.wait_for(lock, timeout, [&] {
        return ANET_ACCEL_UNINITIALIZED != transfer_status;
    });
    
    CHECK(completed, ANET_ACCEL_TIMEOUT, "Timeout waiting for read completion ({}B)", size);

    return transfer_status;
}

Expected<int> UsbSession::read_fd()
{
    return make_unexpected(ANET_ACCEL_NOT_SUPPORTED);
}

Expected<Buffer> UsbSession::allocate_buffer(size_t size, anet_accel_dma_buffer_direction_t)
{
    // TODO: HRT-20091
    return Buffer::create(size, 0);
}

} // namespace anet_accel_rt
