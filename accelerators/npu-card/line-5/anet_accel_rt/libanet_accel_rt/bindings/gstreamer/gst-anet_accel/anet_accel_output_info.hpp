#ifndef _ANET_ACCEL_OUTPUT_INFO_HPP_
#define _ANET_ACCEL_OUTPUT_INFO_HPP_

#include "common.hpp"
#include "anet_accel/platform.h"
#include "anet_accel/buffer.hpp"
#include "anet_accel/vstream.hpp"


// TODO: The name info is confusing because one might think that it holds only the info, so change it to "AnetAccelOutputBuffer" or something like that
class AnetAccelOutputInfo {
public:
    AnetAccelOutputInfo(OutputVStream &vstream, GstBufferPool *pool)
        : m_vstream(vstream), m_pool(pool), m_last_acquired_buffer(nullptr), m_vstream_info(vstream.get_info())
    {}

    ~AnetAccelOutputInfo()
    {
        if (nullptr != m_pool) {
            (void)gst_buffer_pool_set_active(m_pool, FALSE);
        }
    }

    AnetAccelOutputInfo(const AnetAccelOutputInfo &other) = delete;
    AnetAccelOutputInfo &operator=(const AnetAccelOutputInfo &other) = delete;
    AnetAccelOutputInfo& operator=(AnetAccelOutputInfo &&other) = delete;

    AnetAccelOutputInfo(AnetAccelOutputInfo &&other) : m_vstream(other.m_vstream), m_pool(std::exchange(other.m_pool, nullptr)),
        m_last_acquired_buffer(std::exchange(other.m_last_acquired_buffer, nullptr)), m_vstream_info(std::move(other.m_vstream_info))
    {}

    OutputVStream &vstream()
    {
        return m_vstream;
    }

    const anet_accel_vstream_info_t &vstream_info() const
    {
        return m_vstream_info;
    }

    Expected<GstBuffer*> acquire_buffer()
    {
        GstBuffer *buffer = nullptr;
        GstFlowReturn result = gst_buffer_pool_acquire_buffer(m_pool, &buffer, nullptr);
        if (GST_FLOW_OK != result) {
            g_critical("Acquiring buffer failed with flow status %d!", result);
            return make_unexpected(ANET_ACCEL_INTERNAL_FAILURE);
        }

        m_last_acquired_buffer = buffer;
        return buffer;
    }

    GstBuffer *last_acquired_buffer()
    {
        return m_last_acquired_buffer;
    }

    void unref_last_acquired_buffer()
    {
        if (nullptr == m_last_acquired_buffer) {
            return;
        }

        gst_buffer_unref(m_last_acquired_buffer);
        m_last_acquired_buffer = nullptr;
    }

private:
    OutputVStream &m_vstream;
    GstBufferPool *m_pool;
    GstBuffer *m_last_acquired_buffer;
    anet_accel_vstream_info_t m_vstream_info;
};


#endif /* _ANET_ACCEL_OUTPUT_INFO_HPP_ */
