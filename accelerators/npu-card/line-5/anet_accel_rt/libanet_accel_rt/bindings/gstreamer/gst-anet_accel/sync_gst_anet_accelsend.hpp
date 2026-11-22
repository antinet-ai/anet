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
#ifndef _GST_ANET_ACCELSEND_HPP_
#define _GST_ANET_ACCELSEND_HPP_

#include "common.hpp"
#include "network_group_handle.hpp"
#include "sync_gstanet_accelnet.hpp"

#include <gst/video/video.h>
#include <gst/video/gstvideofilter.h>

#include <vector>

G_BEGIN_DECLS

#define GST_TYPE_ANET_ACCELSEND (gst_anet_accelsend_get_type())
#define GST_ANET_ACCELSEND(obj) (G_TYPE_CHECK_INSTANCE_CAST((obj),GST_TYPE_ANET_ACCELSEND,GstAnetAccelSend))
#define GST_ANET_ACCELSEND_CLASS(klass) (G_TYPE_CHECK_CLASS_CAST((klass),GST_TYPE_ANET_ACCELSEND,GstAnetAccelSendClass))
#define GST_IS_ANET_ACCELSEND(obj) (G_TYPE_CHECK_INSTANCE_TYPE((obj),GST_TYPE_ANET_ACCELSEND))
#define GST_IS_ANET_ACCELSEND_CLASS(obj) (G_TYPE_CHECK_CLASS_TYPE((klass),GST_TYPE_ANET_ACCELSEND))

class AnetAccelSendImpl;
struct GstAnetAccelSend
{
    GstVideoFilter parent;
    std::unique_ptr<AnetAccelSendImpl> impl;
};

struct GstAnetAccelSendClass
{
    GstVideoFilterClass parent;
};

struct AnetAccelSendProperties final
{
public:
    AnetAccelSendProperties() : m_debug(false)
    {}

    AnetAccelElemProperty<gboolean> m_debug;
};

class AnetAccelSendImpl final
{
public:
    static Expected<std::unique_ptr<AnetAccelSendImpl>> create(GstAnetAccelSend *element);
    AnetAccelSendImpl(GstAnetAccelSend *element);

    void set_property(GObject *object, guint property_id, const GValue *value, GParamSpec *pspec);
    void get_property(GObject *object, guint property_id, GValue *value, GParamSpec *pspec);
    GstFlowReturn handle_frame(GstVideoFilter *filter, GstVideoFrame *frame);
    GstCaps *get_caps(GstBaseTransform *trans, GstPadDirection direction, GstCaps *caps, GstCaps *filter);
    void set_input_vstream_infos(std::vector<anet_accel_vstream_info_t> &&input_vstream_infos);
    void set_input_vstreams(std::vector<InputVStream> &&input_vstreams);
    anet_accel_status clear_vstreams();
    anet_accel_status abort_vstreams();

    void set_batch_size(uint32_t batch_size)
    {
        m_batch_size = batch_size;
    }

    uint32_t batch_size()
    {
        return m_batch_size;
    }

    GstClockTime last_frame_pts()
    {
        return m_last_frame_pts;
    }

private:
    anet_accel_status write_to_vstreams(const anet_accel_pix_buffer_t &pix_buffer);
    
    GstAnetAccelSend *m_element;
    GstSyncAnetAccelNet *m_sync_anet_accelnet;
    AnetAccelSendProperties m_props;
    std::vector<anet_accel_vstream_info_t> m_input_vstream_infos;
    uint32_t m_batch_size;
    std::vector<InputVStream> m_input_vstreams;
    GstClockTime m_last_frame_pts;
};

GType gst_anet_accelsend_get_type(void);

G_END_DECLS

#endif /* _GST_ANET_ACCELSEND_HPP_ */
