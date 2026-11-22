/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file pcie_session_internal.cpp
 * @brief PCIE AnetAccel Session
 **/

#include "hrpc/session_internal/pcie_session_internal.hpp"
#include "common/logger_macros.hpp"
#include "common/utils.hpp"
#include "common/internal_env_vars.hpp"
#include "anet_accel/anet_accel_rt.h"
#include "vdma/driver/anet_accel_rt_driver.hpp"
#include "utils/buffer_storage.hpp"
#include "device_common/pcie_utils.hpp"

#define TRANSFER_TIMEOUT (std::chrono::seconds(10))

namespace anet_accel_rt
{

Expected<std::shared_ptr<ConnectionContext>> PcieConnectionContext::create_client_shared(const std::string &device_id)
{
    if (device_id.size() > 0) {
        TRY(auto driver, AnetAccelRTDriver::create_pcie(PcieUtils::remove_pci_prefix(device_id)));
        auto ptr = make_shared_nothrow<PcieConnectionContext>(std::move(driver), false);
        CHECK_NOT_NULL(ptr, ANET_ACCEL_OUT_OF_HOST_MEMORY);
        return std::dynamic_pointer_cast<ConnectionContext>(ptr);
    }

    TRY(auto device_infos, AnetAccelRTDriver::scan_devices(AnetAccelRTDriver::DeviceType::DISCRETE));
    CHECK(device_infos.size() > 0, ANET_ACCEL_NOT_FOUND, "No devices found");

    TRY(auto driver, AnetAccelRTDriver::create(device_infos[0].device_id, device_infos[0].dev_path));
    auto ptr = make_shared_nothrow<PcieConnectionContext>(std::move(driver), false);
    CHECK_NOT_NULL(ptr, ANET_ACCEL_OUT_OF_HOST_MEMORY);
    return std::dynamic_pointer_cast<ConnectionContext>(ptr);
}

Expected<std::shared_ptr<ConnectionContext>> PcieConnectionContext::create_server_shared()
{
    TRY(auto driver, AnetAccelRTDriver::create_pcie_ep());
    auto ptr = make_shared_nothrow<PcieConnectionContext>(std::move(driver), true);
    CHECK_NOT_NULL(ptr, ANET_ACCEL_OUT_OF_HOST_MEMORY);
    return std::dynamic_pointer_cast<ConnectionContext>(ptr);
}

Expected<std::shared_ptr<RawPcieListener>> RawPcieListener::create_shared(std::shared_ptr<PcieConnectionContext> context, uint16_t port)
{
    auto ptr = make_shared_nothrow<RawPcieListener>(context, port);
    CHECK_NOT_NULL_AS_EXPECTED(ptr, ANET_ACCEL_OUT_OF_HOST_MEMORY);

    return ptr;
}

// Implement accept to accept an incoming connection after listen
Expected<std::shared_ptr<Session>> RawPcieListener::accept()
{
    // Set up session to accept connections
    auto new_conn = make_shared_nothrow<RawPcieSession>(m_context);
    CHECK_NOT_NULL_AS_EXPECTED(new_conn, ANET_ACCEL_OUT_OF_HOST_MEMORY);

    TRY(auto session, PcieSession::accept(m_context->get_driver(), m_port));
    auto status = new_conn->set_session(std::move(session));
    CHECK_SUCCESS(status);

    return std::dynamic_pointer_cast<Session>(new_conn);
}

RawPcieSession::~RawPcieSession()
{
    close();
}

Expected<std::shared_ptr<RawPcieSession>> RawPcieSession::connect(std::shared_ptr<PcieConnectionContext> context, uint16_t port)
{
    auto ptr = make_shared_nothrow<RawPcieSession>(context);
    CHECK_NOT_NULL(ptr, ANET_ACCEL_OUT_OF_HOST_MEMORY);

    auto status = ptr->connect(port);
    CHECK_SUCCESS(status);

    return ptr;
}

anet_accel_status RawPcieSession::connect(uint16_t port)
{
    TRY(auto session, PcieSession::connect(m_context->get_driver(), port));
    return set_session(std::move(session));
}

anet_accel_status RawPcieSession::write(const uint8_t *buffer, size_t size, std::chrono::milliseconds timeout)
{
    anet_accel_status transfer_status = ANET_ACCEL_UNINITIALIZED;

    auto status = Session::write_async(buffer, size, [&] (anet_accel_status status) {
        {
            std::unique_lock<std::mutex> lock(m_write_mutex);
            assert(status != ANET_ACCEL_UNINITIALIZED);
            transfer_status = status;
        }
        m_write_cv.notify_one();
    });
    if (ANET_ACCEL_COMMUNICATION_CLOSED == status) {
        return status;
    }
    CHECK_SUCCESS(status);

    std::unique_lock<std::mutex> lock(m_write_mutex);
    CHECK(m_write_cv.wait_for(lock, timeout, [&] { return transfer_status != ANET_ACCEL_UNINITIALIZED; }),
        ANET_ACCEL_TIMEOUT, "Timeout waiting for transfer completion");

    return transfer_status;
}

anet_accel_status RawPcieSession::read(uint8_t *buffer, size_t size, std::chrono::milliseconds timeout)
{
    anet_accel_status transfer_status = ANET_ACCEL_UNINITIALIZED;

    auto status = Session::read_async(buffer, size, [&] (anet_accel_status status) {
        {
            std::unique_lock<std::mutex> lock(m_read_mutex);
            assert(status != ANET_ACCEL_UNINITIALIZED);
            transfer_status = status;
        }
        m_read_cv.notify_one();
    });
    if (ANET_ACCEL_COMMUNICATION_CLOSED == status) {
        return status;
    }
    CHECK_SUCCESS(status);

    std::unique_lock<std::mutex> lock(m_read_mutex);
    CHECK(m_read_cv.wait_for(lock, timeout, [&] { return transfer_status != ANET_ACCEL_UNINITIALIZED; }),
        ANET_ACCEL_TIMEOUT, "Timeout waiting for transfer completion");

    return transfer_status;
}

anet_accel_status RawPcieSession::close()
{
    if (m_session != nullptr) {
        auto status = m_session->close();
        CHECK_SUCCESS(status);
    }

    {
        std::unique_lock<std::mutex> lock(m_ongoing_writes_mutex);
        m_ongoing_writes = 0;
        m_ongoing_writes_cv.notify_all();
    }

    {
        std::unique_lock<std::mutex> lock(m_ongoing_reads_mutex);
        m_ongoing_reads = 0;
        m_ongoing_reads_cv.notify_all();
    }

    return ANET_ACCEL_SUCCESS;
}

anet_accel_status RawPcieSession::wait_for_write_async_ready(size_t transfer_size, std::chrono::milliseconds timeout)
{
    std::unique_lock<std::mutex> lock(m_ongoing_writes_mutex);
    CHECK(m_ongoing_writes_cv.wait_for(lock, timeout, [this, transfer_size] () {
        return m_session->is_write_ready(transfer_size);
    }), ANET_ACCEL_TIMEOUT, "Timeout waiting for transfer ready");
    return ANET_ACCEL_SUCCESS;
}

anet_accel_status RawPcieSession::write_async(TransferRequest &&request)
{
    request.callback = [this, original_callback=request.callback] (anet_accel_status status) {
        if (ANET_ACCEL_STREAM_ABORT == status) {
            original_callback(ANET_ACCEL_COMMUNICATION_CLOSED);
            return;
        }
        original_callback(status);

        std::unique_lock<std::mutex> lock(m_ongoing_writes_mutex);
        m_ongoing_writes--;
        m_ongoing_writes_cv.notify_all();
    };

    std::unique_lock<std::mutex> lock(m_ongoing_writes_mutex);
    auto status = m_session->write_async(std::move(request));
    if (ANET_ACCEL_STREAM_ABORT == status) {
        return ANET_ACCEL_COMMUNICATION_CLOSED;
    }
    CHECK_SUCCESS(status);

    m_ongoing_writes++;
    return ANET_ACCEL_SUCCESS;
}

anet_accel_status RawPcieSession::wait_for_read_async_ready(size_t transfer_size, std::chrono::milliseconds timeout)
{
    std::unique_lock<std::mutex> lock(m_ongoing_reads_mutex);
    CHECK(m_ongoing_reads_cv.wait_for(lock, timeout, [this, transfer_size] () {
        return m_session->is_read_ready(transfer_size);
    }), ANET_ACCEL_TIMEOUT, "Timeout waiting for transfer ready");
    return ANET_ACCEL_SUCCESS;
}

anet_accel_status RawPcieSession::read_async(TransferRequest &&request)
{
    request.callback = [this, original_callback=request.callback] (anet_accel_status status) {
        if (ANET_ACCEL_STREAM_ABORT == status) {
            original_callback(ANET_ACCEL_COMMUNICATION_CLOSED);
            return;
        }
        original_callback(status);

        std::unique_lock<std::mutex> lock(m_ongoing_reads_mutex);
        m_ongoing_reads--;
        m_ongoing_reads_cv.notify_all();
    };

    std::unique_lock<std::mutex> lock(m_ongoing_reads_mutex);
    auto status = m_session->read_async(std::move(request));
    if (ANET_ACCEL_STREAM_ABORT == status) {
        return ANET_ACCEL_COMMUNICATION_CLOSED;
    }
    CHECK_SUCCESS(status);

    m_ongoing_reads++;
    return ANET_ACCEL_SUCCESS;
}

Expected<int> RawPcieSession::read_fd()
{
    return make_unexpected(ANET_ACCEL_NOT_SUPPORTED);
}

anet_accel_status RawPcieSession::set_session(PcieSession &&session)
{
    m_session = make_shared_nothrow<PcieSession>(std::move(session));
    CHECK_NOT_NULL(m_session, ANET_ACCEL_OUT_OF_HOST_MEMORY);

    return ANET_ACCEL_SUCCESS;
}

Expected<Buffer> RawPcieSession::allocate_buffer(size_t size, anet_accel_dma_buffer_direction_t direction)
{
    // TODO: HRT-20091
    TRY(auto buffer, Buffer::create(size, BufferStorageParams::create_dma()));

    TRY(auto dmaable, vdma::DmaAbleBuffer::create_from_user_address(buffer.data(), buffer.size()));
    TRY(auto mapped_buffer, vdma::MappedBuffer::create_shared(dmaable, *m_context->get_driver(),
        to_anet_accel_driver_direction(direction)));

    auto dma_mapped_buffer_storage = make_shared_nothrow<DmaMappedBufferStorage>(std::move(buffer), mapped_buffer);
    CHECK_NOT_NULL(dma_mapped_buffer_storage, ANET_ACCEL_OUT_OF_HOST_MEMORY);

    return Buffer::create(dma_mapped_buffer_storage);
}

} // namespace anet_accel_rt
