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
#ifndef __ANET_ACCEL_BUFFER_FLAG_META_HPP__
#define __ANET_ACCEL_BUFFER_FLAG_META_HPP__

#include "include/anet_accel_gst.h"

#define ANET_ACCEL_BUFFER_FLAG_META_API_NAME "GstAnetAccelBufferFlagMetaAPI"
#define ANET_ACCEL_BUFFER_FLAG_META_IMPL_NAME "GstAnetAccelBufferFlagMeta"
#define ANET_ACCEL_BUFFER_FLAG_META_TAG "anet_accel_buffer_flag_meta"

G_BEGIN_DECLS

enum BufferFlag {
    BUFFER_FLAG_NONE,
    BUFFER_FLAG_SKIP,
    BUFFER_FLAG_FLUSH
};

struct GstAnetAccelBufferFlagMeta {
    GstMeta meta;
    BufferFlag flag;
};

const GstMetaInfo *gst_anet_accel_buffer_flag_meta_get_info(void);

GType gst_anet_accel_buffer_flag_meta_api_get_type(void);

#define GST_ANET_ACCEL_BUFFER_FLAG_META_API_TYPE (gst_anet_accel_buffer_flag_meta_api_get_type())
#define GST_ANET_ACCEL_BUFFER_FLAG_META_INFO (gst_anet_accel_buffer_flag_meta_get_info())
#define GST_ANET_ACCEL_BUFFER_FLAG_META_GET(buf) ((GstAnetAccelBufferFlagMeta *)gst_buffer_get_meta(buf, gst_anet_accel_buffer_flag_meta_api_get_type()))
#define GST_ANET_ACCEL_BUFFER_FLAG_META_ITERATE(buf, state)                                                                        \
    ((GstAnetAccelBufferFlagMeta *)gst_buffer_iterate_meta_filtered(buf, state, gst_anet_accel_buffer_flag_meta_api_get_type()))
#define GST_ANET_ACCEL_BUFFER_FLAG_META_ADD(buf)                                                                                   \
    ((GstAnetAccelBufferFlagMeta *)gst_buffer_add_meta(buf, gst_anet_accel_buffer_flag_meta_get_info(), NULL))
#define GST_ANET_ACCEL_BUFFER_FLAG_META_COUNT(buf) (gst_buffer_get_n_meta(buf, gst_anet_accel_buffer_flag_meta_api_get_type()))

G_END_DECLS

#endif /* __ANET_ACCEL_BUFFER_FLAG_META_HPP__ */
