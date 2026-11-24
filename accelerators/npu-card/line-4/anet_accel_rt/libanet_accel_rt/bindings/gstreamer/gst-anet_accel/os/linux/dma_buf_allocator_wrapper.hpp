#ifndef _ANET_ACCEL_DMABUF_ALLOCATOR_HPP_
#define _ANET_ACCEL_DMABUF_ALLOCATOR_HPP_

#include "../../common.hpp"
#include "../../gstanet_accel_dmabuf_allocator.hpp"

class AnetAccelDmaBuffAllocator{
public:
    static Expected<std::shared_ptr<AnetAccelDmaBuffAllocator>> create(gchar *name);
    anet_accel_status close_dma_heap_fd();
    static Expected<bool> is_dma_buf_memory(GstMapInfo &info);
    static Expected<int> memory_get_fd(GstMapInfo &info);

    GstAnetAccelDmabufAllocator *impl;
};

#endif /* _ANET_ACCEL_DMABUF_ALLOCATOR_HPP_ */

