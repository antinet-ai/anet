#include "dma_buf_allocator_wrapper.hpp"

Expected<std::shared_ptr<AnetAccelDmaBuffAllocator>> AnetAccelDmaBuffAllocator::create(gchar *name) {
    std::shared_ptr<AnetAccelDmaBuffAllocator> anet_accel_dma_buff_allocator = std::make_shared<AnetAccelDmaBuffAllocator>();
    anet_accel_dma_buff_allocator->impl = GST_ANET_ACCEL_DMABUF_ALLOCATOR(g_object_new(GST_TYPE_ANET_ACCEL_DMABUF_ALLOCATOR, "name", name, NULL));
    return anet_accel_dma_buff_allocator;
}

anet_accel_status AnetAccelDmaBuffAllocator::close_dma_heap_fd() {
    if (GstAnetAccelDmaHeapControl::dma_heap_fd_open) {
        close(GstAnetAccelDmaHeapControl::dma_heap_fd);
        GstAnetAccelDmaHeapControl::dma_heap_fd_open = false;
    }
    return ANET_ACCEL_SUCCESS;
}

Expected<bool> AnetAccelDmaBuffAllocator::is_dma_buf_memory(GstMapInfo &info) {
    return gst_is_dmabuf_memory(info.memory);
}

Expected<int> AnetAccelDmaBuffAllocator::memory_get_fd(GstMapInfo &info) {
    return gst_fd_memory_get_fd(info.memory);
}
