/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file boundary_channel.cpp
 * @brief BoundaryChannel - Base class functionality
 **/

#include "common/os_utils.hpp"
#include "anet_accel/anet_accel_rt_common.hpp"
#include "utils.h"

#include "vdma/channel/boundary_channel.hpp"


namespace anet_accel_rt {
namespace vdma {

BoundaryChannel::BoundaryChannel(AnetAccelRTDriver &driver, vdma::ChannelId channel_id, Direction direction,
    DescriptorList &&desc_list, size_t queue_size, bool should_split_buffers, const std::string &stream_name,
    LatencyMeterPtr latency_meter) :
    m_channel_id(channel_id),
    m_direction(direction),
    m_driver(driver),
    m_transfer_splitter(desc_list.desc_page_size(), desc_list.count(), OsUtils::get_dma_able_alignment(), should_split_buffers),
    m_desc_list(std::move(desc_list)),
    m_stream_name(stream_name),
    m_free_descs(m_desc_list.count()),
    m_is_activated(false),
    m_pending(queue_size + 1), // CircularArrays with storage-size x+1 can store x elements.
    m_ongoing(ONGOING_TRANSFERS_SIZE),
    m_latency_meter(latency_meter),
    m_is_programmed(false)
{}

Expected<BoundaryChannelPtr> BoundaryChannel::create(AnetAccelRTDriver &driver, vdma::ChannelId channel_id,
    Direction direction, vdma::DescriptorList &&desc_list, size_t queue_size, bool should_split_buffers,
    const std::string &stream_name, LatencyMeterPtr latency_meter)
{
    CHECK(channel_id.engine_index < driver.dma_engines_count(), ANET_ACCEL_INVALID_ARGUMENT, "Invalid DMA engine index");
    CHECK(channel_id.channel_index < VDMA_CHANNELS_PER_ENGINE, ANET_ACCEL_INVALID_ARGUMENT, "Invalid DMA channel index");
    CHECK(direction != Direction::BOTH, ANET_ACCEL_INVALID_ARGUMENT, "Boundary channels must be unidirectional");

    auto channel_ptr = make_shared_nothrow<BoundaryChannel>(driver, channel_id, direction, std::move(desc_list),
        queue_size, should_split_buffers, stream_name, latency_meter);
    CHECK_NOT_NULL(channel_ptr, ANET_ACCEL_OUT_OF_HOST_MEMORY);

    return channel_ptr;
}

anet_accel_status BoundaryChannel::complete_transfers(anet_accel_status status, size_t transfers_completed)
{
    if (ANET_ACCEL_SUCCESS != status) {
        deactivate();
        cancel_pending_transfers(status);
        return ANET_ACCEL_SUCCESS;
    }

    std::unique_lock<std::mutex> lock(m_mutex);

    if (!m_is_activated) {
        return ANET_ACCEL_STREAM_NOT_ACTIVATED;
    }

    CHECK(transfers_completed <= m_ongoing.size(), ANET_ACCEL_INTERNAL_FAILURE, "Invalid number of completed transfers.");

    for (size_t i = 0; i < transfers_completed; i++) {
        TransferChunk &chunk = m_ongoing.front();

        if ((m_latency_meter) && (Direction::D2H == m_direction) && (chunk.is_last)) {
            m_latency_meter->add_end_sample(m_stream_name);
        }

        m_free_descs += chunk.num_descs;
        on_request_complete(lock, chunk, ANET_ACCEL_SUCCESS);

        m_ongoing.pop_front();
    }

    while (!m_pending.empty() && !m_ongoing.full()) {
        TransferChunk &chunk = m_pending.front();
        if (m_free_descs <= chunk.num_descs) {
            break;
        }

        status = launch_transfer_internal(chunk);
        if (ANET_ACCEL_SUCCESS != status) {
            on_request_complete(lock, chunk, status);
        } else {
            m_ongoing.push_back(std::move(chunk));
        }

        m_pending.pop_front();
    }

    return ANET_ACCEL_SUCCESS;
}

anet_accel_status BoundaryChannel::activate()
{
    std::lock_guard<std::mutex> lock(m_mutex);

    CHECK(!m_is_activated, ANET_ACCEL_INTERNAL_FAILURE, "Vdma channel {} is already activated", m_channel_id);
    m_is_activated = true;
    m_free_descs = m_desc_list.count();

    return ANET_ACCEL_SUCCESS;
}

void BoundaryChannel::deactivate()
{
    std::unique_lock<std::mutex> lock(m_mutex);
    m_is_activated = false;
}

anet_accel_status BoundaryChannel::launch_transfer(TransferRequest &&transfer_request)
{
    std::unique_lock<std::mutex> lock(m_mutex);

    CHECK(m_is_activated, ANET_ACCEL_STREAM_NOT_ACTIVATED);

    TRY(auto transfer_chunks, m_transfer_splitter.split(std::move(transfer_request)));

    for (auto &chunk : transfer_chunks) {
        if ((m_pending.size() > 0) || (chunk.num_descs >= m_free_descs) || (m_ongoing.full())) {
            // There are pending transfers or not engough room: add transfer to the back of the queue.
            CHECK(!m_pending.full(), ANET_ACCEL_QUEUE_IS_FULL);
            m_pending.push_back(std::move(chunk));
            continue;
        }

        // There is room and no transfers are pending: launch now.
        auto status = launch_transfer_internal(chunk);
        CHECK_SUCCESS_WITH_ACCEPTABLE_STATUS(ANET_ACCEL_STREAM_ABORT, status);
        m_ongoing.push_back(std::move(chunk));
    }

    return ANET_ACCEL_SUCCESS;
}

anet_accel_status BoundaryChannel::prepare_transfer(TransferRequest &&request)
{
    std::lock_guard<std::mutex> lock(m_mutex);

    CHECK(!m_is_activated, ANET_ACCEL_INTERNAL_FAILURE, "Failed prepare-transfer: channel is already activated");

    uint32_t total_descs = 0;
    for (auto &buffer : request.transfer_buffers) {
        total_descs += m_desc_list.descriptors_in_buffer(buffer.size());
    }
    if (total_descs >= m_free_descs) {
        // Best effort. If there is no room in the descriptor-list just skip prepare.
        return ANET_ACCEL_SUCCESS;
    }

    auto status = m_driver.anet_accel_vdma_prepare_transfer(m_channel_id, m_desc_list.handle(), request.transfer_buffers);
    CHECK_SUCCESS_WITH_ACCEPTABLE_STATUS(ANET_ACCEL_STREAM_ABORT, status);

    m_free_descs -= total_descs;

    return ANET_ACCEL_SUCCESS;
}

// Assumes channel is activated, locked, and that `chunk.num_descs < m_num_free_descs`.
anet_accel_status BoundaryChannel::launch_transfer_internal(TransferChunk &chunk)
{
    auto status = m_driver.launch_transfer(m_channel_id, m_desc_list.handle(), chunk.buffers, m_is_programmed);
    CHECK_SUCCESS_WITH_ACCEPTABLE_STATUS(ANET_ACCEL_STREAM_ABORT, status);

    if ((m_latency_meter) && (Direction::H2D == m_direction) && (chunk.is_first)) {
        m_latency_meter->add_start_sample();
    }

    m_free_descs -= chunk.num_descs;

    return ANET_ACCEL_SUCCESS;
}

anet_accel_status BoundaryChannel::bind_cyclic_buffer(MappedBufferPtr buffer)
{
    std::lock_guard<std::mutex> lock(m_mutex);

    CHECK(!m_is_programmed, ANET_ACCEL_INTERNAL_FAILURE, "Cyclic buffer is already bound to channel {}", m_channel_id);

    const size_t expected_size = m_desc_list.desc_page_size() * m_desc_list.count();
    CHECK(buffer->size() == expected_size, ANET_ACCEL_INVALID_ARGUMENT, "Cyclic buffer too large for desc list");

    static const size_t DEFAULT_BUFFER_OFFSET = 0;
    auto status = m_desc_list.program(buffer, buffer->size(), DEFAULT_BUFFER_OFFSET, m_channel_id);
    CHECK_SUCCESS(status);

    m_is_programmed = true;

    return ANET_ACCEL_SUCCESS;
}

void BoundaryChannel::cancel_pending_transfers(anet_accel_status status)
{
    std::unique_lock<std::mutex> lock(m_mutex);

    while (!m_ongoing.empty()) {
        auto ongoing_chunk = std::move(m_ongoing.front());
        m_ongoing.pop_front();
        on_request_complete(lock, ongoing_chunk, status);
    }

    while (!m_pending.empty()) {
        auto pending_chunk = std::move(m_pending.front());
        m_pending.pop_front();
        on_request_complete(lock, pending_chunk, status);
    }

    m_free_descs = m_desc_list.count();
}

anet_accel_status BoundaryChannel::cancel_prepared_transfers()
{
    std::unique_lock<std::mutex> lock(m_mutex);

    auto status = m_driver.cancel_prepared_transfers(m_desc_list.handle());
    CHECK_SUCCESS(status, "Failed cancelling prepared transfers for channel {}", m_channel_id);

    m_free_descs = m_desc_list.count();

    return ANET_ACCEL_SUCCESS;
}

size_t BoundaryChannel::get_max_ongoing_transfers(size_t transfer_size) const
{
    const size_t chunk_size_bytes = m_transfer_splitter.descs_per_chunk() * m_desc_list.desc_page_size();
    const size_t chunks_in_transfer = DIV_ROUND_UP(transfer_size, chunk_size_bytes);
    return m_pending.capacity() / chunks_in_transfer;
}

bool BoundaryChannel::is_ready(size_t transfer_size) const
{
    const size_t chunk_size_bytes = m_transfer_splitter.descs_per_chunk() * m_desc_list.desc_page_size();
    const size_t chunks_in_transfer = DIV_ROUND_UP(transfer_size, chunk_size_bytes);
    return chunks_in_transfer < (m_pending.capacity() - m_pending.size());
}

void BoundaryChannel::on_request_complete(std::unique_lock<std::mutex> &lock, TransferChunk &chunk, anet_accel_status status)
{
    lock.unlock();
    chunk.callback(status);
    lock.lock();
}

} /* namespace vdma */
} /* namespace anet_accel_rt */
