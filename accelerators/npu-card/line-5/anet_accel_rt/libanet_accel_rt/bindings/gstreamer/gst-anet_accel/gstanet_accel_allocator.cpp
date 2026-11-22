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
#include "gstanet_accel_allocator.hpp"


G_DEFINE_TYPE (GstAnetAccelAllocator, gst_anet_accel_allocator, GST_TYPE_ALLOCATOR);


static GstMemory *gst_anet_accel_allocator_alloc(GstAllocator* allocator, gsize size, GstAllocationParams* /*params*/) {
    GstAnetAccelAllocator *anet_accel_allocator = GST_ANET_ACCEL_ALLOCATOR(allocator);
    auto buffer = Buffer::create(size, BufferStorageParams::create_dma());
    if (!buffer) {
        ANET_ACCELNET_ERROR("Creating buffer for allocator has failed, status = %d\n", buffer.status());
        return nullptr;
    }

    GstMemory *memory = gst_memory_new_wrapped(static_cast<GstMemoryFlags>(0), buffer->data(),
        buffer->size(), 0, buffer->size(), nullptr, nullptr);
    if (nullptr == memory) {
        ANET_ACCELNET_ERROR("Creating new GstMemory for allocator has failed!\n");
        return nullptr;
    }

    assert(nullptr != anet_accel_allocator->buffers);
    (*anet_accel_allocator->buffers)[memory] = std::move(buffer.release());
    return memory;
}

static void gst_anet_accel_allocator_free(GstAllocator* allocator, GstMemory *mem) {
    GstAnetAccelAllocator *anet_accel_allocator = GST_ANET_ACCEL_ALLOCATOR(allocator);
    anet_accel_allocator->buffers->erase(mem);
}

static void gst_anet_accel_allocator_dispose(GObject *object) {
    GstAnetAccelAllocator *allocator = GST_ANET_ACCEL_ALLOCATOR(object);

    if (allocator->buffers != nullptr) {
        delete allocator->buffers;
        allocator->buffers = nullptr;
    }

    G_OBJECT_CLASS(gst_anet_accel_allocator_parent_class)->dispose(object);
}

static void gst_anet_accel_allocator_class_init(GstAnetAccelAllocatorClass* klass) {
    GObjectClass *gobject_class = G_OBJECT_CLASS(klass);
    gobject_class->dispose = gst_anet_accel_allocator_dispose;

    GstAllocatorClass* allocator_class = GST_ALLOCATOR_CLASS(klass);
    allocator_class->alloc = gst_anet_accel_allocator_alloc;
    allocator_class->free = gst_anet_accel_allocator_free;
}

static void gst_anet_accel_allocator_init(GstAnetAccelAllocator* allocator) {
    allocator->buffers = new std::unordered_map<GstMemory*, Buffer>();
}
