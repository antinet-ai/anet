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
#include "sync_gstanet_accelnet.hpp"
#include "sync_gst_anet_accelsend.hpp"
#include "sync_gst_anet_accelrecv.hpp"
#include "gstanet_accelnet.hpp"
#include "gstanet_acceldevicestats.hpp"
#include "tensor_meta.hpp"

static gboolean plugin_init(GstPlugin *plugin)
{
    (void)gst_tensor_meta_get_info();
    (void)gst_tensor_meta_api_get_type();

    return gst_element_register(plugin, "syncanet_accelnet", GST_RANK_PRIMARY, GST_TYPE_SYNC_ANET_ACCELNET) &&
        gst_element_register(plugin, "anet_acceldevicestats", GST_RANK_PRIMARY, GST_TYPE_ANET_ACCELDEVICESTATS) &&
        gst_element_register(nullptr, "anet_accelsend", GST_RANK_PRIMARY, GST_TYPE_ANET_ACCELSEND) &&
        gst_element_register(nullptr, "anet_accelrecv", GST_RANK_PRIMARY, GST_TYPE_ANET_ACCELRECV) &&
        gst_element_register(plugin, "anet_accelnet", GST_RANK_PRIMARY, GST_TYPE_ANET_ACCELNET);
}

GST_PLUGIN_DEFINE(GST_VERSION_MAJOR, GST_VERSION_MINOR, anet_accel, "anet_accel gstreamer plugin", plugin_init, VERSION,
    GST_LICENSE_UNKNOWN, "GStreamer", "http://gstreamer.net/")
