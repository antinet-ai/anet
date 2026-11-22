/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file dma_buffer_utils.cpp
 * @brief A module for managing DMA buffers on QNX (not supported)
 **/

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/expected.hpp"
#include "utils/dma_buffer_utils.hpp"


namespace anet_accel_rt
{

Expected<MemoryView> DmaBufferUtils::mmap_dma_buffer(anet_accel_dma_buffer_t /*dma_buffer*/, BufferProtection /*dma_buffer_protection*/)
{
    return make_unexpected(ANET_ACCEL_NOT_IMPLEMENTED);
}

anet_accel_status DmaBufferUtils::munmap_dma_buffer(anet_accel_dma_buffer_t /*dma_buffer*/, MemoryView /*dma_buffer_memview*/,
    BufferProtection /*dma_buffer_protection*/)
{
    return ANET_ACCEL_NOT_IMPLEMENTED;
}

} /* namespace anet_accel_rt */
