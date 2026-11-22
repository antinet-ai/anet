/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file aio_context.hpp
 * @brief AIO Context Implementation
 **/

#ifndef _AIO_CONTEXT_HPP_
#define _AIO_CONTEXT_HPP_

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/expected.hpp"

#include <libaio.h>
#include <memory>
#include <atomic>

namespace anet_accel_rt
{

class AioContext final
{
public:
    static Expected<std::unique_ptr<AioContext>> create(size_t max_ongoing_transfers);
    ~AioContext();

    AioContext(const AioContext &other) = delete;
    AioContext &operator=(const AioContext &other) = delete;
    AioContext(AioContext &&other) = delete;
    AioContext &operator=(AioContext &&other) = delete;

    anet_accel_status submit_read(int fd, uint8_t *data, size_t size, size_t offset);
    anet_accel_status submit_write(int fd, const uint8_t *data, size_t size, size_t offset);
    Expected<size_t> wait_for_completion();
    void complete();

    AioContext(io_context_t ctx, int eventfd);

private:
    io_context_t m_ctx;
    int m_eventfd;
    struct iocb m_iocb;
};

} // namespace anet_accel_rt

#endif // _AIO_CONTEXT_HPP_
