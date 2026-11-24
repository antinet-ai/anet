#include "dma_buf_allocator_wrapper.hpp"

Expected<std::shared_ptr<AnetAccelDmaBuffAllocator>> AnetAccelDmaBuffAllocator::create(gchar */*name*/) {
    return make_unexpected(ANET_ACCEL_NOT_IMPLEMENTED);
}

anet_accel_status AnetAccelDmaBuffAllocator::close_dma_heap_fd() {
    return ANET_ACCEL_NOT_IMPLEMENTED;
}

Expected<bool> AnetAccelDmaBuffAllocator::is_dma_buf_memory(GstMapInfo &/*info*/) {
    return make_unexpected(ANET_ACCEL_NOT_IMPLEMENTED);
}

Expected<int> AnetAccelDmaBuffAllocator::memory_get_fd(GstMapInfo &/*info*/) {
    return make_unexpected(ANET_ACCEL_NOT_IMPLEMENTED);
}