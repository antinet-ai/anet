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
#include "anet_accel_buffer_flag_meta.hpp"

GType gst_anet_accel_buffer_flag_meta_api_get_type(void)
{
    // https://github.com/vmware/open-vm-tools/commit/b2c8baeaa8ac365e1445f941cf1b80999ed89a9d
    static GType type;
    static const gchar *tags[] = {ANET_ACCEL_BUFFER_FLAG_META_TAG, NULL};

    if (g_once_init_enter(&type)) {
        GType _type = gst_meta_api_type_register(ANET_ACCEL_BUFFER_FLAG_META_API_NAME, tags);
        g_once_init_leave(&type, _type);
    }
    return type;
}

gboolean gst_anet_accel_buffer_flag_meta_init(GstMeta *meta, gpointer /*params*/, GstBuffer */*buffer*/)
{
    GstAnetAccelBufferFlagMeta *anet_accel_buffer_flag_meta = (GstAnetAccelBufferFlagMeta *)meta;
    anet_accel_buffer_flag_meta->flag = BUFFER_FLAG_NONE;
    return TRUE;
}

void gst_anet_accel_buffer_flag_meta_free(GstMeta */*meta*/, GstBuffer */*buffer*/)
{}

gboolean gst_anet_accel_buffer_flag_meta_transform(GstBuffer *dest_buf, GstMeta *src_meta, GstBuffer */*src_buf*/, GQuark /*type*/, gpointer /*data*/)
{
    g_return_val_if_fail(gst_buffer_is_writable(dest_buf), FALSE);

    GstAnetAccelBufferFlagMeta *dst = GST_ANET_ACCEL_BUFFER_FLAG_META_ADD(dest_buf);
    GstAnetAccelBufferFlagMeta *src = (GstAnetAccelBufferFlagMeta *)src_meta;

    dst->flag = src->flag;
    return TRUE;
}

const GstMetaInfo *gst_anet_accel_buffer_flag_meta_get_info(void)
{
    static const GstMetaInfo *meta_info = NULL;

    if (g_once_init_enter(&meta_info)) {
        const GstMetaInfo *meta = gst_meta_register(
            gst_anet_accel_buffer_flag_meta_api_get_type(), ANET_ACCEL_BUFFER_FLAG_META_IMPL_NAME, sizeof(GstAnetAccelBufferFlagMeta),
            (GstMetaInitFunction)gst_anet_accel_buffer_flag_meta_init, (GstMetaFreeFunction)gst_anet_accel_buffer_flag_meta_free,
            (GstMetaTransformFunction)gst_anet_accel_buffer_flag_meta_transform);
        g_once_init_leave(&meta_info, meta);
    }
    return meta_info;
}