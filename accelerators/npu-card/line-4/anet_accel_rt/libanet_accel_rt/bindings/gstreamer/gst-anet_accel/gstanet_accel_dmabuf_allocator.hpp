#ifndef _GST_ANET_ACCEL_DMABUF_ALLOCATOR_HPP_
#define _GST_ANET_ACCEL_DMABUF_ALLOCATOR_HPP_

#include "common.hpp"
#include "anet_accel/anet_accel_rt_dma-heap.h"

#include <gst/allocators/gstdmabuf.h>

using namespace anet_accel_rt;

G_BEGIN_DECLS

#define GST_TYPE_ANET_ACCEL_DMABUF_ALLOCATOR (gst_anet_accel_dmabuf_allocator_get_type())
#define GST_ANET_ACCEL_DMABUF_ALLOCATOR(obj) (G_TYPE_CHECK_INSTANCE_CAST ((obj), GST_TYPE_ANET_ACCEL_DMABUF_ALLOCATOR, GstAnetAccelDmabufAllocator))
#define GST_ANET_ACCEL_DMABUF_ALLOCATOR_CLASS(klass) (G_TYPE_CHECK_CLASS_CAST ((klass), GST_TYPE_ANET_ACCEL_DMABUF_ALLOCATOR, GstAnetAccelDmabufAllocator))
#define GST_IS_ANET_ACCEL_DMABUF_ALLOCATOR(obj) (G_TYPE_CHECK_INSTANCE_TYPE ((obj), GST_TYPE_ANET_ACCEL_DMABUF_ALLOCATOR))
#define GST_IS_ANET_ACCEL_DMABUF_ALLOCATOR_CLASS(klass) (G_TYPE_CHECK_CLASS_TYPE ((klass), GST_TYPE_ANET_ACCEL_DMABUF_ALLOCATOR))

class GstAnetAccelDmaHeapControl {
public:
    static bool dma_heap_fd_open;
    static int dma_heap_fd;
};

struct GstAnetAccelDmabufAllocator
{
    GstDmaBufAllocator parent;
    std::unordered_map<GstMemory*, dma_heap_allocation_data> *dma_buffers;
};

struct GstAnetAccelDmabufAllocatorClass
{
    GstDmaBufAllocatorClass parent;
};

GType gst_anet_accel_dmabuf_allocator_get_type(void);

G_END_DECLS

#endif /* _GST_ANET_ACCEL_DMABUF_ALLOCATOR_HPP_ */