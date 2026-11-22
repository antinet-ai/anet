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
#ifndef _GST_SYNC_ANET_ACCELNET_HPP_
#define _GST_SYNC_ANET_ACCELNET_HPP_

#include "common.hpp"
#include "network_group_handle.hpp"
#include "anet_accel/expected.hpp"
#include "anet_accel/event.hpp"

#include <atomic>
#include <condition_variable>

G_BEGIN_DECLS

#define GST_TYPE_SYNC_ANET_ACCELNET (gst_sync_anet_accelnet_get_type())
#define GST_SYNC_ANET_ACCELNET(obj) (G_TYPE_CHECK_INSTANCE_CAST((obj),GST_TYPE_SYNC_ANET_ACCELNET,GstSyncAnetAccelNet))
#define GST_SYNC_ANET_ACCELNET_CLASS(klass) (G_TYPE_CHECK_CLASS_CAST((klass),GST_TYPE_SYNC_ANET_ACCELNET,GstSyncAnetAccelNetClass))
#define GST_IS_SYNC_ANET_ACCELNET(obj) (G_TYPE_CHECK_INSTANCE_TYPE((obj),GST_TYPE_SYNC_ANET_ACCELNET))
#define GST_IS_SYNC_ANET_ACCELNET_CLASS(obj) (G_TYPE_CHECK_CLASS_TYPE((klass),GST_TYPE_SYNC_ANET_ACCELNET))

class AnetAccelSyncNetImpl;
struct GstSyncAnetAccelNet
{
    GstBin parent;
    AnetAccelSyncNetImpl *impl;
};

struct GstSyncAnetAccelNetClass
{
    GstBinClass parent;
};

struct SyncAnetAccelNetProperties final
{
public:
    SyncAnetAccelNetProperties() : m_device_id(nullptr), m_hef_path(nullptr), m_network_name(nullptr), m_batch_size(ANET_ACCEL_DEFAULT_BATCH_SIZE),
        m_is_active(false), m_device_count(0), m_vdevice_key(DEFAULT_VDEVICE_KEY), m_scheduling_algorithm(ANET_ACCEL_SCHEDULING_ALGORITHM_ROUND_ROBIN),
        m_scheduler_timeout_ms(ANET_ACCEL_DEFAULT_SCHEDULER_TIMEOUT_MS), m_scheduler_threshold(ANET_ACCEL_DEFAULT_SCHEDULER_THRESHOLD), m_scheduler_priority(ANET_ACCEL_SCHEDULER_PRIORITY_NORMAL),
        m_multi_process_service(ANET_ACCEL_DEFAULT_MULTI_PROCESS_SERVICE), m_input_format_type(ANET_ACCEL_FORMAT_TYPE_AUTO),
        m_output_format_type(ANET_ACCEL_FORMAT_TYPE_AUTO), m_nms_score_threshold(0), m_nms_iou_threshold(0), m_nms_max_proposals_per_class(0)

    {}

    AnetAccelElemProperty<gchar*> m_device_id;
    AnetAccelElemProperty<gchar*> m_hef_path;
    AnetAccelElemProperty<gchar*> m_network_name; // This property can be network group name or a network name
    AnetAccelElemProperty<guint16> m_batch_size;
    AnetAccelElemProperty<gboolean> m_is_active;
    AnetAccelElemProperty<guint16> m_device_count;
    AnetAccelElemProperty<guint32> m_vdevice_key;
    AnetAccelElemProperty<anet_accel_scheduling_algorithm_t> m_scheduling_algorithm;
    AnetAccelElemProperty<guint32> m_scheduler_timeout_ms;
    AnetAccelElemProperty<guint32> m_scheduler_threshold;
    AnetAccelElemProperty<guint8> m_scheduler_priority;
    AnetAccelElemProperty<gboolean> m_multi_process_service;
    AnetAccelElemProperty<anet_accel_format_type_t> m_input_format_type;
    AnetAccelElemProperty<anet_accel_format_type_t> m_output_format_type;
    AnetAccelElemProperty<gfloat> m_nms_score_threshold;
    AnetAccelElemProperty<gfloat> m_nms_iou_threshold;
    AnetAccelElemProperty<guint32> m_nms_max_proposals_per_class;
};

class AnetAccelSyncNetImpl final
{
public:
    static Expected<std::unique_ptr<AnetAccelSyncNetImpl>> create(GstSyncAnetAccelNet *element);
    AnetAccelSyncNetImpl(GstSyncAnetAccelNet *element, GstElement *anet_accelsend, GstElement *queue, GstElement *anet_accelrecv, EventPtr was_flushed_event);
    ~AnetAccelSyncNetImpl();

    void set_property(GObject *object, guint property_id, const GValue *value, GParamSpec *pspec);
    void get_property(GObject *object, guint property_id, GValue *value, GParamSpec *pspec);
    anet_accel_status set_hef();
    anet_accel_status link_elements();
    anet_accel_status configure_network_group();
    anet_accel_status activate_anet_accelnet();
    anet_accel_status abort_streams();

    gboolean src_pad_event(GstEvent *event);
    GstPadProbeReturn sink_probe();
    gboolean is_active();
    anet_accel_status flush();
    anet_accel_status signal_was_flushed_event();

    anet_accel_status deactivate_network_group();
    SyncAnetAccelNetProperties &get_props() {
        return m_props;
    }

private:
    void init_ghost_sink();
    void init_ghost_src();
    Expected<std::string> get_network_group_name(const std::string &network_name);

    anet_accel_status clear_vstreams();

    static std::atomic_uint32_t m_sync_anet_accelnet_count;
    static std::mutex m_mutex;
    GstSyncAnetAccelNet *m_element;
    SyncAnetAccelNetProperties m_props;
    std::vector<anet_accel_format_with_name_t> m_output_formats;
    GstElement *m_anet_accelsend;
    GstElement *m_queue;
    GstElement *m_anet_accelrecv;
    std::unique_ptr<NetworkGroupHandle> m_net_group_handle;
    bool m_was_configured;
    bool m_has_called_activate;
    EventPtr m_was_flushed_event;
    GstBufferPool *m_pool;
};

GType gst_sync_anet_accelnet_get_type(void);

G_END_DECLS

#endif /* _GST_SYNC_ANET_ACCELNET_HPP_ */
