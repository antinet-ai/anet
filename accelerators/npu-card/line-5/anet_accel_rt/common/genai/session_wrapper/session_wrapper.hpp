/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file session_wrapper.hpp
 * @brief a wrapper for session
 **/

#ifndef _ANET_ACCEL_COMMON_GENAI_SESSION_WRAPPER_HPP_
#define _ANET_ACCEL_COMMON_GENAI_SESSION_WRAPPER_HPP_

#include <functional>

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/buffer.hpp"
#include "anet_accel/anet_accel_session.hpp"
#include "anet_accel/genai/common.hpp"
#include "common/utils.hpp"
#include "common/timeouts.hpp"

#include <memory>
#include <string>
#include <vector>
#include <mutex>
#include <chrono>


namespace anet_accel_rt
{
namespace genai
{

class SessionWrapper final
{
public:
    SessionWrapper(std::shared_ptr<Session> session);
    ~SessionWrapper() = default;

    SessionWrapper(SessionWrapper&& other) noexcept;
    SessionWrapper& operator=(SessionWrapper&& other) noexcept;

    Expected<std::shared_ptr<Buffer>> read(std::chrono::milliseconds timeout = Session::DEFAULT_READ_TIMEOUT);

    Expected<size_t> read(MemoryView buffer, std::chrono::milliseconds timeout = Session::DEFAULT_READ_TIMEOUT);

    anet_accel_status write(MemoryView buffer, std::chrono::milliseconds timeout = Session::DEFAULT_WRITE_TIMEOUT);

    Expected<std::shared_ptr<Buffer>> execute(MemoryView write_buffer);

    Expected<size_t> execute(MemoryView write_buffer, MemoryView read_buffer);

    Expected<std::shared_ptr<Buffer>> execute(std::vector<MemoryView> &write_buffers);

    anet_accel_status close();

    // Chunked file transfer methods - consider using read/write in chunks whenever a message is larger than a certain size
    anet_accel_status send_file_chunked(const std::string &file_path, size_t file_size_to_send, uint64_t offset = 0, std::chrono::milliseconds timeout = LONG_TIMEOUT);
    anet_accel_status receive_file_chunked(uint64_t expected_file_size, MemoryView buffer, std::chrono::milliseconds timeout = LONG_TIMEOUT);
    // The same chunked transfer as send_file_chunked, of bytes held in memory (specs/0092 CLM-2).
    anet_accel_status send_buffer_chunked(const MemoryView &data, std::chrono::milliseconds timeout = LONG_TIMEOUT);

private:
    // Sends `size_to_send` bytes in chunks; `fill` copies the bytes of one chunk, at its offset from
    // the start of what is sent, into the buffer it is given. Called with m_mutex held.
    anet_accel_status send_chunked(size_t size_to_send, const std::string &what,
        const std::function<anet_accel_status(uint8_t *destination, size_t size, uint64_t offset)> &fill,
        std::chrono::milliseconds timeout);

    std::shared_ptr<Session> m_session;
    std::mutex m_mutex;
};

} /* namespace genai */
} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_COMMON_GENAI_SESSION_WRAPPER_HPP_ */
