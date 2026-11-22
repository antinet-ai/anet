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
#ifndef _GST_ANET_ACCELNET_HPP_
#define _GST_ANET_ACCELNET_HPP_

#include "include/anet_accel_gst.h"

#include <gst/base/gstqueuearray.h>
#include <gst/video/gstvideofilter.h>

#include "anet_accel/infer_model.hpp"
#include "common.hpp"
#include "gstanet_accel_allocator.hpp"
#include "dma_buf_allocator_wrapper.hpp"

#if defined(__linux__)
  #include "gstanet_accel_dmabuf_allocator.hpp"
#endif /* __linux__ */

#include <queue>
#include <condition_variable>
#include <mutex>
#include <thread>

using namespace anet_accel_rt;

G_BEGIN_DECLS

#define MIN_OUTPUTS_POOL_SIZE (MAX_GSTREAMER_BATCH_SIZE)
#define MAX_OUTPUTS_POOL_SIZE (MAX_GSTREAMER_BATCH_SIZE * 4)

struct AnetAccelNetProperties final
{
public:
    AnetAccelNetProperties() : m_hef_path(""), m_batch_size(ANET_ACCEL_DEFAULT_BATCH_SIZE),
        m_device_id(""), m_device_count(0), m_vdevice_group_id(""), m_is_active(false), m_pass_through(false),
        m_outputs_min_pool_size(MIN_OUTPUTS_POOL_SIZE), m_outputs_max_pool_size(MAX_OUTPUTS_POOL_SIZE),
        m_scheduling_algorithm(ANET_ACCEL_SCHEDULING_ALGORITHM_ROUND_ROBIN), m_scheduler_timeout_ms(ANET_ACCEL_DEFAULT_SCHEDULER_TIMEOUT_MS),
        m_scheduler_threshold(ANET_ACCEL_DEFAULT_SCHEDULER_THRESHOLD), m_scheduler_priority(ANET_ACCEL_SCHEDULER_PRIORITY_NORMAL),
        m_input_format_type(ANET_ACCEL_FORMAT_TYPE_AUTO), m_output_format_type(ANET_ACCEL_FORMAT_TYPE_AUTO),
        m_nms_score_threshold(0), m_nms_iou_threshold(0), m_nms_max_proposals_per_class(0), m_nms_max_proposals_total(0),
        m_input_from_meta(false), m_no_transform(false), m_multi_process_service(ANET_ACCEL_DEFAULT_MULTI_PROCESS_SERVICE),
        m_should_force_writable(false)
    {}

    AnetAccelElemStringProperty m_hef_path;
    AnetAccelElemProperty<guint16> m_batch_size;
    AnetAccelElemStringProperty m_device_id;
    AnetAccelElemProperty<guint16> m_device_count;
    AnetAccelElemStringProperty m_vdevice_group_id;
    AnetAccelElemProperty<gboolean> m_is_active;
    AnetAccelElemProperty<gboolean> m_pass_through;
    AnetAccelElemProperty<guint> m_outputs_min_pool_size;
    AnetAccelElemProperty<guint> m_outputs_max_pool_size;
    AnetAccelElemProperty<anet_accel_scheduling_algorithm_t> m_scheduling_algorithm;
    AnetAccelElemProperty<guint32> m_scheduler_timeout_ms;
    AnetAccelElemProperty<guint32> m_scheduler_threshold;
    AnetAccelElemProperty<guint8> m_scheduler_priority;
    AnetAccelElemProperty<anet_accel_format_type_t> m_input_format_type;
    AnetAccelElemProperty<anet_accel_format_type_t> m_output_format_type;
    AnetAccelElemProperty<gfloat> m_nms_score_threshold;
    AnetAccelElemProperty<gfloat> m_nms_iou_threshold;
    AnetAccelElemProperty<guint32> m_nms_max_proposals_per_class;
    AnetAccelElemProperty<guint32> m_nms_max_proposals_total;
    AnetAccelElemProperty<gboolean> m_input_from_meta;
    AnetAccelElemProperty<gboolean> m_no_transform;
    AnetAccelElemProperty<gboolean> m_multi_process_service;
    AnetAccelElemProperty<gboolean> m_should_force_writable;
};

class AnetAccelNetImpl;
typedef struct _GstAnetAccelNet {
    GstElement element;
    GstPad *sinkpad;
    GstPad *srcpad;

    AnetAccelNetImpl *impl;
} GstAnetAccelNet;

class AnetAccelNetImpl final
{
public:
    static Expected<std::unique_ptr<AnetAccelNetImpl>> create();
    AnetAccelNetImpl();

    std::unordered_map<GstBuffer*, std::queue<GstEvent*>> events_queue_per_buffer;
    std::queue<GstEvent*> curr_event_queue;
    GstQueueArray *input_queue;

    GstQueueArray *thread_queue;
    std::atomic_uint32_t buffers_in_thread_queue;
    std::thread thread;
    AnetAccelNetProperties props;
    GstCaps *input_caps;
    std::atomic_bool is_thread_running;
    std::atomic_bool has_pending_eos;
    std::atomic_bool has_sent_eos;
    std::mutex sink_probe_change_state_mutex;
    bool did_critical_failure_happen;

    std::unique_ptr<VDevice> vdevice;
    std::shared_ptr<InferModel> infer_model;
    std::shared_ptr<ConfiguredInferModel> configured_infer_model;
    ConfiguredInferModel::Bindings infer_bindings;
    bool is_configured;
    std::mutex infer_mutex;

    bool has_called_activate;
    std::atomic_uint32_t ongoing_frames;
    std::condition_variable flush_cv;
    std::mutex frame_count_mutex;
    std::mutex input_caps_mutex;

    GstVideoInfo input_frame_info;

    GstAnetAccelAllocator *allocator;
    std::shared_ptr<AnetAccelDmaBuffAllocator> dmabuf_allocator;
    std::unordered_map<std::string, GstBufferPool*> output_buffer_pools;
    std::unordered_map<std::string, anet_accel_vstream_info_t> output_vstream_infos;

    std::mutex input_queue_mutex;
    std::mutex thread_queue_mutex;
    std::condition_variable thread_cv;
};

typedef struct _GstAnetAccelNetClass {
  GstElementClass parent_class;
} GstAnetAccelNetClass;

struct TensorInfo {
    GstBuffer *buffer;
    GstMapInfo buffer_info;
};

#define GST_TYPE_ANET_ACCELNET (gst_anet_accelnet_get_type())
#define GST_ANET_ACCELNET(obj) \
  (G_TYPE_CHECK_INSTANCE_CAST((obj),GST_TYPE_ANET_ACCELNET,GstAnetAccelNet))
#define GST_ANET_ACCELNET_CLASS(klass) \
  (G_TYPE_CHECK_CLASS_CAST((klass),GST_TYPE_ANET_ACCELNET,GstAnetAccelNetClass))
#define GST_IS_ANET_ACCELNET(obj) \
  (G_TYPE_CHECK_INSTANCE_TYPE((obj),GST_TYPE_ANET_ACCELNET))
#define GST_IS_ANET_ACCELNET_CLASS(klass) \
  (G_TYPE_CHECK_CLASS_TYPE((klass),GST_TYPE_ANET_ACCELNET))

GType gst_anet_accelnet_get_type (void);

G_END_DECLS

#endif /* _GST_ANET_ACCELNET_HPP_ */