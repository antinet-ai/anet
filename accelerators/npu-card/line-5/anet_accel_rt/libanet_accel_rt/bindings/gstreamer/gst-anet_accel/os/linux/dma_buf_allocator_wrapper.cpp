/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the LGPL-2.1-or-later license (https://spdx.org/licenses/LGPL-2.1-or-later.html)
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Library General Public
 * License as published by the Free Software Foundation; either
 * version 2 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Library General Public License for more details.
 *
 * You should have received a copy of the GNU Library General Public
 * License along with this library; if not, write to the
 * Free Software Foundation, Inc., 51 Franklin St, Fifth Floor,
 * Boston, MA 02110-1301, USA.
 */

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
