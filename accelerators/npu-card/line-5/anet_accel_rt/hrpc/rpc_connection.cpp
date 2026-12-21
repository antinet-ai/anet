/**
 * @file rpc_connection.cpp
 * @brief RPC connection implementation
 **/

#include "rpc_connection.hpp"
#include "vdma/pcie_session.hpp"

#include <condition_variable>
#include <mutex>

namespace anet_accel_rt
{

constexpr size_t MAX_BODY_SIZE(2048);
constexpr size_t MAX_READ_TRANSFERS(2);

namespace
{
struct ReadTransferState
{
    std::mutex mutex;
    std::condition_variable cv;
    anet_accel_status status = ANET_ACCEL_UNINITIALIZED;
};
} /* namespace */

Expected<RpcConnection::Params> RpcConnection::Params::create(std::shared_ptr<Session> raw)
{
    auto create_dma_allocator = [raw](size_t pool_size, size_t buffer_size, anet_accel_dma_buffer_direction_t direction) {
        return PoolAllocator::create_shared(pool_size, buffer_size, [raw, direction](size_t size) {
            return raw->allocate_buffer(size, direction);
        });
    };

    constexpr size_t MESSAGE_SIZE = sizeof(rpc_message_header_t) + MAX_BODY_SIZE;
    TRY(auto write_messages_allocator, create_dma_allocator(PcieSession::MAX_ONGOING_TRANSFERS, MESSAGE_SIZE,
        ANET_ACCEL_DMA_BUFFER_DIRECTION_H2D));
    TRY(auto read_messages_allocator, create_dma_allocator(MAX_READ_TRANSFERS, MESSAGE_SIZE, ANET_ACCEL_DMA_BUFFER_DIRECTION_D2H));

    RpcConnection::Params params = { raw, write_messages_allocator, read_messages_allocator };
    return params;
}

Expected<BufferPtr> RpcConnection::allocate_message_buffer()
{
    TRY(auto buffer, m_write_messages_allocator->allocate());
    return buffer;
}

anet_accel_status RpcConnection::fill_message_buffer(BufferPtr buffer, const rpc_message_header_t &header, const MemoryView &body)
{
    CHECK(body.size() <= MAX_BODY_SIZE, ANET_ACCEL_INVALID_ARGUMENT,
        "RPC message body size ({}) exceeds maximum ({})", body.size(), MAX_BODY_SIZE);
    CHECK(buffer->size() >= sizeof(header) + body.size(), ANET_ACCEL_INSUFFICIENT_BUFFER,
        "RPC message buffer size ({}) is smaller than header + body ({})", buffer->size(), sizeof(header) + body.size());
    auto &dma_header = *reinterpret_cast<rpc_message_header_t*>(buffer->data());
    dma_header.magic = RPC_MESSAGE_MAGIC;
    dma_header.size = static_cast<uint32_t>(body.size());
    dma_header.message_id = header.message_id;
    dma_header.action_id = header.action_id;
    dma_header.status = header.status;
    if (body.size() > 0) {
        memcpy(buffer->data() + sizeof(header), body.data(), body.size());
    }
    return ANET_ACCEL_SUCCESS;
}

Expected<BufferPtr> RpcConnection::read_message()
{
    TRY(auto buffer, m_read_messages_allocator->allocate());
    auto status = m_session->read(buffer->data(), buffer->size());
    if (ANET_ACCEL_COMMUNICATION_CLOSED == status) {
        return make_unexpected(status);
    }
    CHECK_SUCCESS(status);

    rpc_message_header_t &dma_header = *reinterpret_cast<rpc_message_header_t*>(buffer->data());
    CHECK(RPC_MESSAGE_MAGIC == dma_header.magic, ANET_ACCEL_INTERNAL_FAILURE, "Invalid magic! {} != {}",
        dma_header.magic, RPC_MESSAGE_MAGIC);
    CHECK(dma_header.size <= MAX_BODY_SIZE, ANET_ACCEL_INTERNAL_FAILURE, "Invalid size! {} > {}",
        dma_header.size, MAX_BODY_SIZE);

    return buffer;
}

std::tuple<rpc_message_header_t, MemoryView> RpcConnection::parse_message(BufferPtr buffer)
{
    rpc_message_header_t &header = *reinterpret_cast<rpc_message_header_t*>(buffer->data());
    return std::make_tuple(header, MemoryView(buffer->data() + sizeof(rpc_message_header_t), header.size));
}

anet_accel_status RpcConnection::read_buffer(MemoryView buffer, std::chrono::milliseconds timeout)
{
    return read_buffers({ TransferBuffer(buffer) }, timeout);
}

anet_accel_status RpcConnection::read_buffers(std::vector<TransferBuffer> &&buffers, std::chrono::milliseconds timeout)
{
    auto status = wait_for_read_buffer_async_ready(get_total_size(buffers), timeout);
    CHECK_SUCCESS(status);

    return read_buffers_without_ready_wait(std::move(buffers), timeout);
}

anet_accel_status RpcConnection::read_buffers_without_ready_wait(std::vector<TransferBuffer> &&buffers,
    std::chrono::milliseconds timeout)
{
    // The transfer can complete after this method returned ANET_ACCEL_TIMEOUT.
    auto read_state = make_shared_nothrow<ReadTransferState>();
    CHECK_NOT_NULL(read_state, ANET_ACCEL_OUT_OF_HOST_MEMORY);

    TransferRequest transfer_request;
    transfer_request.transfer_buffers = std::move(buffers);
    transfer_request.callback = [read_state] (anet_accel_status status) {
        {
            std::unique_lock<std::mutex> lock(read_state->mutex);
            assert(ANET_ACCEL_UNINITIALIZED != status);
            read_state->status = status;
        }
        read_state->cv.notify_one();
    };

    auto status = m_session->read_async(std::move(transfer_request));
    if (ANET_ACCEL_COMMUNICATION_CLOSED == status) {
        return status;
    }
    CHECK_SUCCESS(status);

    std::unique_lock<std::mutex> lock(read_state->mutex);
    CHECK(read_state->cv.wait_for(lock, timeout, [&read_state] { return ANET_ACCEL_UNINITIALIZED != read_state->status; }),
        ANET_ACCEL_TIMEOUT, "Timeout waiting for transfer completion");

    return read_state->status;
}

#ifdef __linux__

Expected<std::shared_ptr<FileDescriptor>> RpcConnection::read_dmabuf_fd()
{
    TRY(auto fd, m_session->read_fd());

    auto fd_ptr = make_shared_nothrow<FileDescriptor>(fd);
    CHECK_NOT_NULL(fd_ptr, ANET_ACCEL_OUT_OF_HOST_MEMORY);

    return fd_ptr;
}

#else

Expected<std::shared_ptr<FileDescriptor>> RpcConnection::read_dmabuf_fd()
{
    return make_unexpected(ANET_ACCEL_NOT_SUPPORTED);
}

#endif

anet_accel_status RpcConnection::wait_for_write_message_async_ready(size_t buffer_size, std::chrono::milliseconds timeout)
{
    return m_session->wait_for_write_async_ready(sizeof(rpc_message_header_t) + buffer_size, timeout);
}

anet_accel_status RpcConnection::write_message_async(TransferRequest &&transfer_request)
{
    return m_session->write_async(std::move(transfer_request));
}

anet_accel_status RpcConnection::wait_for_write_buffer_async_ready(size_t buffer_size, std::chrono::milliseconds timeout)
{
    return m_session->wait_for_write_async_ready(buffer_size, timeout);
}

anet_accel_status RpcConnection::write_buffer_async(const MemoryView &buffer, std::function<void(anet_accel_status)> &&callback)
{
    auto status = m_session->write_async(buffer.data(), buffer.size(), std::move(callback));
    if (ANET_ACCEL_COMMUNICATION_CLOSED == status) {
        return status;
    }
    CHECK_SUCCESS(status);

    return ANET_ACCEL_SUCCESS;
}

anet_accel_status RpcConnection::wait_for_read_buffer_async_ready(size_t buffer_size, std::chrono::milliseconds timeout)
{
    return m_session->wait_for_read_async_ready(buffer_size, timeout);
}

anet_accel_status RpcConnection::close()
{
    anet_accel_status status = ANET_ACCEL_UNINITIALIZED;
    if (m_session != nullptr) {
        status = m_session->close();
        if (ANET_ACCEL_SUCCESS != status) {
            if (is_device_unreachable(status)) {
                LOGGER__INFO("Session close skipped, device is not reachable (status {})", status);
            } else {
                LOGGER__ERROR("Failed to close session, status = {}", status);
            }
        }
    }

    if (m_shutdown_event != nullptr) {
        status = m_shutdown_event->signal();
        if (ANET_ACCEL_SUCCESS != status) {
            LOGGER__CRITICAL("Failed to signal shutdown event, status = {}", status);
        }
    }

    m_is_active = false;
    return status;
}

bool RpcConnection::is_closed()
{
    return !m_is_active;
}

} // namespace anet_accel_rt