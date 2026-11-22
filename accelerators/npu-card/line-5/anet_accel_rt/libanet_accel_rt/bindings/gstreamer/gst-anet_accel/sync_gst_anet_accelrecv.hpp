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
#ifndef _GST_ANET_ACCELRECV_HPP_
#define _GST_ANET_ACCELRECV_HPP_

#include "common.hpp"
#include "anet_accel_output_info.hpp"

#include <gst/video/video.h>
#include <gst/video/gstvideofilter.h>

#include <vector>

G_BEGIN_DECLS

#define GST_TYPE_ANET_ACCEL_BUFFER_POOL (gst_anet_accel_buffer_pool_get_type())
#define GST_ANET_ACCEL_BUFFER_POOL(obj) (G_TYPE_CHECK_INSTANCE_CAST ((obj), GST_TYPE_ANET_ACCEL_BUFFER_POOL, GstAnetAccelBufferPool))
#define GST_ANET_ACCEL_BUFFER_POOL_CLASS(klass) (G_TYPE_CHECK_CLASS_CAST ((klass), GST_TYPE_ANET_ACCEL_BUFFER_POOL, GstAnetAccelBufferPoolClass))
#define GST_IS_ANET_ACCEL_BUFFER_POOL(obj) (G_TYPE_CHECK_INSTANCE_TYPE ((obj), GST_TYPE_ANET_ACCEL_BUFFER_POOL))
#define GST_IS_ANET_ACCEL_BUFFER_POOL_CLASS(klass) (G_TYPE_CHECK_CLASS_TYPE ((klass), GST_TYPE_ANET_ACCEL_BUFFER_POOL))

struct GstAnetAccelBufferPool
{
    GstBufferPool parent;
    // This is a copy of the vstream name because vstreams can be freed before the pool has finished freeing all the buffers
    char vstream_name[ANET_ACCEL_MAX_STREAM_NAME_SIZE];
    const char *element_name;
    std::atomic_uint buffers_acquired;
};

struct GstAnetAccelBufferPoolClass
{
    GstBufferPoolClass parent;
    GstFlowReturn (*parent_acquire_callback)(GstBufferPool *, GstBuffer **buffer, GstBufferPoolAcquireParams *params);
    void (*parent_release_callback)(GstBufferPool *pool, GstBuffer *buffer);
};

GType gst_anet_accel_buffer_pool_get_type(void);

#define GST_TYPE_ANET_ACCELRECV (gst_anet_accelrecv_get_type())
#define GST_ANET_ACCELRECV(obj) (G_TYPE_CHECK_INSTANCE_CAST((obj),GST_TYPE_ANET_ACCELRECV,GstAnetAccelRecv))
#define GST_ANET_ACCELRECV_CLASS(klass) (G_TYPE_CHECK_CLASS_CAST((klass),GST_TYPE_ANET_ACCELRECV,GstAnetAccelRecvClass))
#define GST_IS_ANET_ACCELRECV(obj) (G_TYPE_CHECK_INSTANCE_TYPE((obj),GST_TYPE_ANET_ACCELRECV))
#define GST_IS_ANET_ACCELRECV_CLASS(obj) (G_TYPE_CHECK_CLASS_TYPE((klass),GST_TYPE_ANET_ACCELRECV))

class AnetAccelRecvImpl;
struct GstAnetAccelRecv
{
    GstVideoFilter parent;
    std::unique_ptr<AnetAccelRecvImpl> impl;
};

struct GstAnetAccelRecvClass
{
    GstVideoFilterClass parent;
};

struct AnetAccelRecvProperties final
{
public:
    AnetAccelRecvProperties() : m_debug(false), m_outputs_min_pool_size(DEFAULT_OUTPUTS_MIN_POOL_SIZE), m_outputs_max_pool_size(DEFAULT_OUTPUTS_MAX_POOL_SIZE)
    {}

    AnetAccelElemProperty<gboolean> m_debug;
    AnetAccelElemProperty<guint> m_outputs_min_pool_size;
    AnetAccelElemProperty<guint> m_outputs_max_pool_size;
};

class AnetAccelRecvImpl final {
public:
    static Expected<std::unique_ptr<AnetAccelRecvImpl>> create(GstAnetAccelRecv *element);
    AnetAccelRecvImpl(GstAnetAccelRecv *element);
    void set_property(GObject *object, guint property_id, const GValue *value, GParamSpec *pspec);
    void get_property(GObject *object, guint property_id, GValue *value, GParamSpec *pspec);
    GstFlowReturn handle_frame(GstVideoFilter *filter, GstVideoFrame *frame);
    anet_accel_status set_output_vstreams(std::vector<OutputVStream> &&output_vstreams, uint32_t batch_size);
    anet_accel_status clear_vstreams();
    anet_accel_status abort_vstreams();

private:
    anet_accel_status read_from_vstreams(bool should_print_latency);
    anet_accel_status write_tensors_to_metadata(GstVideoFrame *frame, bool should_print_latency);

    GstAnetAccelRecv *m_element;
    AnetAccelRecvProperties m_props;
    std::vector<OutputVStream> m_output_vstreams;
    std::vector<AnetAccelOutputInfo> m_output_infos;
};

GType gst_anet_accelrecv_get_type(void);

G_END_DECLS

#endif /* _GST_ANET_ACCELRECV_HPP_ */
