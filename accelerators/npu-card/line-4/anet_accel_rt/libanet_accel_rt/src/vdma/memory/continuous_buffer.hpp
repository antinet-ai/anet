/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file continuous_edge_layer.hpp
 * @brief Continuous physical vdma edge layer.
 **/

#ifndef _ANET_ACCEL_VDMA_CONTINUOUS_BUFFER_HPP_
#define _ANET_ACCEL_VDMA_CONTINUOUS_BUFFER_HPP_

#include "vdma/driver/anet_accel_rt_driver.hpp"
#include "vdma/memory/vdma_buffer.hpp"

#define MAX_CCB_DESCS_COUNT (0x00040000)
#define MIN_CCB_DESCS_COUNT (16u)
#define MAX_CCB_PAGE_SIZE (4096)
#define MIN_CCB_PAGE_SIZE (512)
#define DEFAULT_CCB_PAGE_SIZE (512)

namespace anet_accel_rt {
namespace vdma {

class ContinuousBuffer final : public VdmaBuffer {
public:
    static Expected<ContinuousBuffer> create(size_t size, AnetAccelRTDriver &driver);

    ContinuousBuffer(const ContinuousBuffer &) = delete;
    ContinuousBuffer& operator=(const ContinuousBuffer &) = delete;
    ContinuousBuffer& operator=(ContinuousBuffer &&) = delete;

    virtual ~ContinuousBuffer();

    ContinuousBuffer(ContinuousBuffer &&other) noexcept :
        VdmaBuffer(std::move(other)),
        m_driver(other.m_driver),
        m_buffer_info(std::exchange(other.m_buffer_info,
            ContinousBufferInfo{AnetAccelRTDriver::INVALID_DRIVER_BUFFER_HANDLE_VALUE, 0, 0, nullptr}))
    {}

    virtual Type type() const override
    {
        return Type::CONTINUOUS;
    }

    virtual size_t size() const override;
    virtual anet_accel_status read(void *buf_dst, size_t count, size_t offset) override;
    virtual anet_accel_status write(const void *buf_src, size_t count, size_t offset) override;

    void *user_address() const;
    uint64_t dma_address() const;
private:
    ContinuousBuffer(AnetAccelRTDriver &driver, const ContinousBufferInfo &buffer_info);

    AnetAccelRTDriver &m_driver;

    ContinousBufferInfo m_buffer_info;
};

}; /* namespace vdma */
}; /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_VDMA_CONTINUOUS_BUFFER_HPP_ */
