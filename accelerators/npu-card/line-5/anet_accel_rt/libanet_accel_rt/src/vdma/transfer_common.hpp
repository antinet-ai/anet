/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file transfer_common.hpp
 * @brief Common types/functions for async api
 **/

#ifndef _ANET_ACCEL_TRANSFER_COMMON_HPP_
#define _ANET_ACCEL_TRANSFER_COMMON_HPP_

#include "anet_accel/buffer.hpp"

#include "vdma/memory/mapped_buffer.hpp"
#include "common/os_utils.hpp"
#include "common/utils.hpp"

namespace anet_accel_rt
{


class TransferBuffer final {
public:

    TransferBuffer() :
        m_dmabuf(),
        m_is_dmabuf(false),
        m_size(0),
        m_offset(0)
    {}

    TransferBuffer(anet_accel_dma_buffer_t dmabuf) :
        m_dmabuf(dmabuf),
        m_is_dmabuf(true),
        m_size(dmabuf.size),
        m_offset(0)
    {}

    TransferBuffer(MemoryView base_buffer, size_t size = 0, size_t offset = 0) :
        m_base_buffer(base_buffer),
        m_is_dmabuf(false),
        m_size(size ? size : base_buffer.size()),
        m_offset(offset)
    {
        assert(m_offset + m_size <= base_buffer.size());
    }

    Expected<MemoryView> base_buffer() const
    {
        CHECK(is_memview(), ANET_ACCEL_INTERNAL_FAILURE, "base_buffer not supported for DMABUF");
        return Expected<MemoryView>(m_base_buffer);
    }

    Expected<int> dmabuf_fd() const
    {
        CHECK(is_dmabuf(), ANET_ACCEL_INTERNAL_FAILURE, "dmabuf_fd not supported for MEMORYVIEW");
        return Expected<int>(m_dmabuf.fd);
    }

    Expected<std::pair<TransferBuffer, TransferBuffer>> split(size_t at)
    {
        CHECK(is_memview(), ANET_ACCEL_INTERNAL_FAILURE, "cannot split dmabuf");
        CHECK((at > 0) && (at < m_size), ANET_ACCEL_INTERNAL_FAILURE, "bad buffer split at {}", at);

        return std::make_pair(
            TransferBuffer(m_base_buffer, at, m_offset), TransferBuffer(m_base_buffer, m_size - at, (m_offset + at)));
    }

    size_t offset() const
    {
        return m_offset;
    }

    size_t size() const
    {
        return m_size;
    }

    uintptr_t addr_or_fd() const
    {
        if (is_memview()) {
            return reinterpret_cast<uintptr_t>(m_base_buffer.data() + m_offset);
        }
        return static_cast<uintptr_t>(m_dmabuf.fd);
    }

    anet_accel_status copy_to(MemoryView buffer) const
    {
        CHECK(buffer.size() == m_size, ANET_ACCEL_INTERNAL_FAILURE, "buffer size {} must be {}", buffer.size(), m_size);
        CHECK(is_memview(), ANET_ACCEL_INTERNAL_FAILURE, "copy_to not supported for DMABUF");
        memcpy(buffer.data(), m_base_buffer.data() + m_offset, m_size);
        return ANET_ACCEL_SUCCESS;
    }

    anet_accel_status copy_from(const MemoryView buffer)
    {
        CHECK(buffer.size() == m_size, ANET_ACCEL_INTERNAL_FAILURE, "buffer size {} must be {}", buffer.size(), m_size);
        CHECK(is_memview(), ANET_ACCEL_INTERNAL_FAILURE, "copy_from only supported for MEMORYVIEW");
        memcpy(m_base_buffer.data() + m_offset, buffer.data(), m_size);
        return ANET_ACCEL_SUCCESS;
    }

    bool is_aligned_for_dma() const
    {
        if (is_dmabuf()) {
            return true;
        }
        const auto dma_able_alignment = OsUtils::get_dma_able_alignment();
        return (0 == reinterpret_cast<uintptr_t>(m_base_buffer.data()) % dma_able_alignment);
    }

    bool is_dmabuf() const
    {
        return m_is_dmabuf;
    }

    bool is_memview() const
    {
        return !m_is_dmabuf;
    }

private:

    union {
        MemoryView m_base_buffer;
        anet_accel_dma_buffer_t m_dmabuf;
    };

    bool m_is_dmabuf;
    size_t m_size;
    size_t m_offset;
};

using TransferBuffers = std::vector<TransferBuffer>;

inline size_t get_total_size(const TransferBuffers &buffers)
{
    size_t total_size = 0;
    for (const auto &buffer : buffers) {
        total_size += buffer.size();
    }
    return total_size;
}

// Internal function, wrapper to the user callbacks, accepts the callback status as an argument.
using TransferDoneCallback = std::function<void(anet_accel_status)>;

struct TransferRequest {
    TransferDoneCallback callback = [](anet_accel_status) {};
    TransferBuffers transfer_buffers;

    TransferRequest() = default;

    TransferRequest(TransferBuffer &&transfer_buffers_arg, const TransferDoneCallback &callback_arg):
        callback(callback_arg), transfer_buffers({ std::move(transfer_buffers_arg) })
    {}

    TransferRequest(TransferBuffers &&transfer_buffers_arg, const TransferDoneCallback &callback_arg) :
        callback(callback_arg), transfer_buffers(std::move(transfer_buffers_arg))
    {}

    size_t get_total_transfer_size() const {
        return get_total_size(transfer_buffers);
    }
};

// Helper function to create TransferRequest from buffer and callback
inline TransferRequest to_request(void *buffer, size_t size, const TransferDoneCallback &callback) {
    return TransferRequest(TransferBuffer(MemoryView(buffer, size)), callback);
}

struct InferRequest {
    // Transfer for each stream
    std::unordered_map<std::string, TransferRequest> transfers;

    // Callback to be called when all transfer finishes
    TransferDoneCallback callback;
};

} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_TRANSFER_COMMON_HPP_ */
