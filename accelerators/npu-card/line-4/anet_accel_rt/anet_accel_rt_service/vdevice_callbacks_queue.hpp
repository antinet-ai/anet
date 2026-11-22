/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file vdevice_callbacks_queue.hpp
 * @brief Queue used for the callbacks in infer async over service.
 * enqueue callback id means the transfer is done.
 * dequeue a callback id means the client is signaled to call the callback on his side.
 **/

#ifndef _ANET_ACCEL_VDEVICE_CALLBACKS_QUEUE_HPP_
#define _ANET_ACCEL_VDEVICE_CALLBACKS_QUEUE_HPP_

#include "anet_accel_rt_rpc_service.hpp"

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/network_group.hpp"
#include "anet_accel/anet_accel_rt_common.hpp"
#include "common/thread_safe_queue.hpp"

namespace anet_accel_rt
{

#define MAX_QUEUE_SIZE (512) // Max inner reader-writer queue size

class VDeviceCallbacksQueue final
{
public:
    ~VDeviceCallbacksQueue()
    {
        shutdown();
    };

    static Expected<std::unique_ptr<VDeviceCallbacksQueue>> create(uint32_t max_queue_size)
    {
        TRY(auto shutdown_event, Event::create_shared(Event::State::not_signalled));

        TRY(auto cb_ids_queue,
            SpscQueue<ProtoCallbackIdentifier>::create(max_queue_size, shutdown_event, ANET_ACCEL_INFINITE_TIMEOUT));

        auto queue_ptr = make_unique_nothrow<VDeviceCallbacksQueue>(std::move(cb_ids_queue), shutdown_event);
        CHECK_AS_EXPECTED(nullptr != queue_ptr, ANET_ACCEL_OUT_OF_HOST_MEMORY);

        return queue_ptr;
    }

    VDeviceCallbacksQueue(SpscQueue<ProtoCallbackIdentifier> &&cb_ids_queue, EventPtr shutdown_event) :
        m_callbacks_ids_queue(std::move(cb_ids_queue)), m_shutdown_event(shutdown_event)
    {}

    anet_accel_status enqueue(ProtoCallbackIdentifier &&callback_id)
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        auto status = m_callbacks_ids_queue.enqueue(std::move(callback_id));
        if (ANET_ACCEL_SHUTDOWN_EVENT_SIGNALED == status) {
            return status;
        }
        CHECK_SUCCESS(status);

        return ANET_ACCEL_SUCCESS;
    }

    Expected<ProtoCallbackIdentifier> dequeue()
    {
        TRY_WITH_ACCEPTABLE_STATUS(ANET_ACCEL_SHUTDOWN_EVENT_SIGNALED, auto callback_id,
            m_callbacks_ids_queue.dequeue());
        return callback_id;
    }

    anet_accel_status shutdown()
    {
        return m_shutdown_event->signal();
    }

private:
    std::mutex m_mutex;
    uint32_t m_vdevice_handle;
    // TODO: HRT-12346 - Use folly's MPMC? (for multiple devices)
    SpscQueue<ProtoCallbackIdentifier> m_callbacks_ids_queue;
    EventPtr m_shutdown_event;
};

} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_VDEVICE_CALLBACKS_QUEUE_HPP_ */
