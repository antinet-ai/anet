/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file vdma_edge_layer.hpp
 * @brief Abstract layer representing a vdma edge layer (buffer that can be read/written to the device over vdma.)
 *        The buffer can be either non-continuous with attach descriptors list (SgEdgeLayer) or continuous buffer.
 **/

#ifndef _ANET_ACCEL_VDMA_VDMA_BUFFER_HPP_
#define _ANET_ACCEL_VDMA_VDMA_BUFFER_HPP_

#include "vdma/driver/anet_accel_rt_driver.hpp"
#include "vdma/memory/descriptor_list.hpp"
#include "control_protocol.h"


namespace anet_accel_rt {
namespace vdma {

enum class BufferType {
    SCATTER_GATHER,
    CMA,
    SRAM
};

class VdmaBuffer {
public:
    virtual ~VdmaBuffer() = default;

    VdmaBuffer() = default;
    VdmaBuffer(const VdmaBuffer &) = delete;
    VdmaBuffer(VdmaBuffer &&) = default;
    VdmaBuffer& operator=(const VdmaBuffer &) = delete;
    VdmaBuffer& operator=(VdmaBuffer &&) = delete;

    virtual BufferType type() const = 0;
    virtual size_t size() const = 0;

    virtual anet_accel_status read(void* /*dest*/, size_t /*count*/, size_t /*offset*/) = 0;
    virtual anet_accel_status write(const void *buf_src, size_t count, size_t offset) = 0;
};

class ContinuousVdmaBuffer : public VdmaBuffer {
public:
    virtual uint64_t dma_address() const = 0;
};

} /* vdma */
} /* anet_accel_rt */

#endif /* _ANET_ACCEL_VDMA_VDMA_BUFFER_HPP_ */
