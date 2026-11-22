/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file queued_stream_buffer_pool.cpp
 **/

#include "queued_stream_buffer_pool.hpp"

namespace anet_accel_rt
{

Expected<std::unique_ptr<QueuedStreamBufferPool>> QueuedStreamBufferPool::create(size_t max_queue_size, size_t buffer_size,
    BufferStorageParams buffer_params)
{
    std::vector<BufferPtr> storage;
    storage.reserve(max_queue_size);
    for (size_t i = 0; i < max_queue_size; i++) {
        auto buffer = Buffer::create_shared(buffer_size, 0, buffer_params);
        CHECK_EXPECTED(buffer);
        storage.emplace_back(buffer.release());
    }

    auto pool = make_unique_nothrow<QueuedStreamBufferPool>(std::move(storage));
    CHECK_NOT_NULL_AS_EXPECTED(pool, ANET_ACCEL_OUT_OF_HOST_MEMORY);
    return pool;
}

QueuedStreamBufferPool::QueuedStreamBufferPool(std::vector<BufferPtr> &&storage) :
    m_storage(std::move(storage))
{
    for (auto buffer : m_storage) {
        m_queue.push(MemoryView(*buffer));
    }
}

size_t QueuedStreamBufferPool::max_queue_size() const
{
    return m_storage.size();
}

anet_accel_status QueuedStreamBufferPool::dma_map(VDevice &vdevice, anet_accel_dma_buffer_direction_t direction)
{
    for (auto &buffer : m_storage) {
        TRY(auto mapping, DmaMappedBuffer::create(vdevice, buffer->data(), buffer->size(), direction));
        m_dma_mappings.emplace_back(std::move(mapping));
    }
    return ANET_ACCEL_SUCCESS;
}

Expected<TransferBuffer> QueuedStreamBufferPool::dequeue()
{
    CHECK_AS_EXPECTED(!m_queue.empty(), ANET_ACCEL_INTERNAL_FAILURE, "QueuedStreamBufferPool is empty");

    auto buffer = m_queue.front();
    m_queue.pop();
    return TransferBuffer(buffer);
}

anet_accel_status QueuedStreamBufferPool::enqueue(TransferBuffer &&buffer_info)
{
    CHECK(buffer_info.offset() == 0, ANET_ACCEL_INTERNAL_FAILURE, "Cant use offset on queued buffer pool");
    CHECK(buffer_info.size() == m_storage[0]->size(), ANET_ACCEL_INTERNAL_FAILURE, "Invalid enqueue buffer size");
    TRY(auto base_buffer, buffer_info.base_buffer());
    CHECK(base_buffer.data() == m_storage[m_next_enqueue_buffer_index]->data(), ANET_ACCEL_INTERNAL_FAILURE,
        "Out of order enqueue for queued stream buffer pool");

    m_queue.push(base_buffer);
    m_next_enqueue_buffer_index = (m_next_enqueue_buffer_index + 1) % (m_storage.size());
    return ANET_ACCEL_SUCCESS;
}

void QueuedStreamBufferPool::reset_pointers()
{
    // First, clear all queued buffers (data may be lost, as required from reset_pointers).
    while (!m_queue.empty()) {
        m_queue.pop();
    }

    // Now fill the buffers from the storage in the right order
    for (auto buffer : m_storage) {
        m_queue.push(MemoryView(*buffer));
    }
    m_next_enqueue_buffer_index = 0;
}

} /* namespace anet_accel_rt */
