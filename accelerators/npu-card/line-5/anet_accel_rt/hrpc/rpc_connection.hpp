/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file rpc_connection.hpp
 * @brief RPC Connection Header
 **/

#ifndef _RPC_CONNECTION_HPP_
#define _RPC_CONNECTION_HPP_

#include "anet_accel/anet_accel_session.hpp"

#include "anet_accel/buffer.hpp"
#include "common/utils.hpp"
#include "common/internal_env_vars.hpp"
#include "common/buffer_pool.hpp"
#include "utils/pool_allocator.hpp"
#include "vdma/transfer_common.hpp"

#define RPC_MESSAGE_MAGIC (0x8A554432)
#define ANET_ACCEL_RT_SERVER_PORT (12133)

namespace anet_accel_rt
{

#pragma pack(push, 1)
struct rpc_message_header_t
{
    uint32_t magic;
    uint32_t size;
    uint32_t message_id;
    uint32_t action_id;
    uint32_t status;
};
#pragma pack(pop)

struct rpc_message_t
{
    BufferPtr buffer;
    rpc_message_header_t header;
    MemoryView body;
};

class RpcConnection;
using RpcConnectionPtr = std::shared_ptr<RpcConnection>;
class RpcConnection
{
public:
    struct Params
    {
    public:
        static Expected<Params> create(std::shared_ptr<Session> session);

        std::shared_ptr<Session> session;
        std::shared_ptr<PoolAllocator> write_messages_allocator;
        std::shared_ptr<PoolAllocator> read_messages_allocator;
    };

    static constexpr std::chrono::milliseconds TRANSFER_TIMEOUT = std::chrono::milliseconds(10000);

    RpcConnection() = default;
    RpcConnection(Params &&params) :
            m_session(params.session), m_write_messages_allocator(params.write_messages_allocator),
            m_read_messages_allocator(params.read_messages_allocator),
            m_is_active(true) {}
    ~RpcConnection() = default;

    Expected<BufferPtr> allocate_message_buffer();
    static void fill_message_buffer(BufferPtr buffer, const rpc_message_header_t &header, const MemoryView &body);

    Expected<BufferPtr> read_message();
    std::tuple<rpc_message_header_t, MemoryView> parse_message(BufferPtr buffer);

    anet_accel_status read_buffer(MemoryView buffer, std::chrono::milliseconds timeout = TRANSFER_TIMEOUT);
    Expected<std::shared_ptr<FileDescriptor>> read_dmabuf_fd();
    anet_accel_status read_buffers(std::vector<TransferBuffer> &&buffers, std::chrono::milliseconds timeout = TRANSFER_TIMEOUT);
    // Call only after wait_for_read_buffer_async_ready() succeeded for these buffers.
    // A ANET_ACCEL_TIMEOUT return means the transfer may still write the buffers.
    anet_accel_status read_buffers_without_ready_wait(std::vector<TransferBuffer> &&buffers,
        std::chrono::milliseconds timeout = TRANSFER_TIMEOUT);

    anet_accel_status wait_for_write_message_async_ready(size_t buffer_size, std::chrono::milliseconds timeout);
    anet_accel_status write_message_async(TransferRequest &&transfer_request);

    anet_accel_status wait_for_write_buffer_async_ready(size_t buffer_size, std::chrono::milliseconds timeout);
    anet_accel_status write_buffer_async(const MemoryView &buffer, std::function<void(anet_accel_status)> &&callback);

    anet_accel_status wait_for_read_buffer_async_ready(size_t buffer_size, std::chrono::milliseconds timeout);

    anet_accel_status close();
    bool is_closed();

private:
    std::shared_ptr<Session> m_session;
    std::shared_ptr<PoolAllocator> m_write_messages_allocator;
    std::shared_ptr<PoolAllocator> m_read_messages_allocator;
    EventPtr m_shutdown_event;
    bool m_is_active;
};

} // namespace anet_accel_rt

#endif // _RPC_CONNECTION_HPP_
