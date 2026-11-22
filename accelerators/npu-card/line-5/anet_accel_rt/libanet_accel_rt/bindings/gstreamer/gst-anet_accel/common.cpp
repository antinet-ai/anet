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
#include "common.hpp"

template<>
AnetAccelElemProperty<gchar*>::~AnetAccelElemProperty()
{
    if (nullptr != m_value) {
        g_free(m_value);
    }
}

GType gst_scheduling_algorithm_get_type (void)
{
    static GType scheduling_algorithm_type = 0;

    /* Tightly coupled to anet_accel_scheduling_algorithm_e */

    if (!scheduling_algorithm_type) {
        static GEnumValue algorithm_types[] = {
            { ANET_ACCEL_SCHEDULING_ALGORITHM_NONE,         "Scheduler is not active", "ANET_ACCEL_SCHEDULING_ALGORITHM_NONE" },
            { ANET_ACCEL_SCHEDULING_ALGORITHM_ROUND_ROBIN,  "Round robin",             "ANET_ACCEL_SCHEDULING_ALGORITHM_ROUND_ROBIN" },
            { ANET_ACCEL_SCHEDULING_ALGORITHM_MAX_ENUM,     NULL,                      NULL },
        };

        scheduling_algorithm_type =
            g_enum_register_static ("GstAnetAccelSchedulingAlgorithms", algorithm_types);
    }

    return scheduling_algorithm_type;
}

GType gst_anet_accel_format_type_get_type (void)
{
    static GType format_type_enum = 0;

    /* Tightly coupled to anet_accel_format_type_t */

    if (!format_type_enum) {
        static GEnumValue format_types[] = {
            { ANET_ACCEL_FORMAT_TYPE_AUTO,     "auto",     "ANET_ACCEL_FORMAT_TYPE_AUTO"},
            { ANET_ACCEL_FORMAT_TYPE_UINT8,    "uint8",    "ANET_ACCEL_FORMAT_TYPE_UINT8"},
            { ANET_ACCEL_FORMAT_TYPE_UINT16,   "uint16",   "ANET_ACCEL_FORMAT_TYPE_UINT16"},
            { ANET_ACCEL_FORMAT_TYPE_FLOAT32,  "float32",  "ANET_ACCEL_FORMAT_TYPE_FLOAT32"},
            { ANET_ACCEL_FORMAT_TYPE_MAX_ENUM,  NULL,      NULL },
        };

        format_type_enum = g_enum_register_static ("GstAnetAccelFormatTypes", format_types);
    }

    return format_type_enum;
}

bool do_versions_match(GstElement *self)
{
    anet_accel_version_t libanet_accel_rt_version = {};
    auto status = anet_accel_get_library_version(&libanet_accel_rt_version);
    if (ANET_ACCEL_SUCCESS != status) {
        GST_ELEMENT_ERROR(self, RESOURCE, FAILED, ("Fetching libanet_accel_rt version has failed! status = %d", status), (NULL));
        return false;
    }

    bool versions_match = ((ANET_ACCEL_RT_MAJOR_VERSION == libanet_accel_rt_version.major) &&
        (ANET_ACCEL_RT_MINOR_VERSION == libanet_accel_rt_version.minor) &&
        (ANET_ACCEL_RT_REVISION_VERSION == libanet_accel_rt_version.revision));
    if (!versions_match) {
        GST_ELEMENT_ERROR(self, RESOURCE, FAILED, ("libanet_accel_rt version (%d.%d.%d) does not match gstanet_accelnet version (%d.%d.%d)",
            libanet_accel_rt_version.major, libanet_accel_rt_version.minor, libanet_accel_rt_version.revision,
            ANET_ACCEL_RT_MAJOR_VERSION, ANET_ACCEL_RT_MINOR_VERSION, ANET_ACCEL_RT_REVISION_VERSION), (NULL));
        return false;
    }
    return true;
}

anet_accel_tensor_metadata_t tensor_metadata_from_vstream_info(const anet_accel_vstream_info_t &vstream_info)
{
    anet_accel_tensor_metadata_t tensor_metadata;
    
    auto name_length = strnlen(vstream_info.name, ANET_ACCEL_MAX_STREAM_NAME_SIZE);
    memcpy(tensor_metadata.name, vstream_info.name, name_length);
    tensor_metadata.name[name_length] = '\0';
    tensor_metadata.format.type = tensor_format_type_from_vstream_format_type(vstream_info.format.type);
    tensor_metadata.format.is_nms = (ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_NMS_BY_CLASS == vstream_info.format.order) ||
        (ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_NMS_WITH_BYTE_MASK == vstream_info.format.order) ||
        (ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_NMS_BY_SCORE == vstream_info.format.order);
    
    if (tensor_metadata.format.is_nms) {
        tensor_metadata.nms_shape.number_of_classes = vstream_info.nms_shape.number_of_classes;
        tensor_metadata.nms_shape.max_bboxes_per_class = vstream_info.nms_shape.max_bboxes_per_class;
        tensor_metadata.nms_shape.max_bboxes_total = vstream_info.nms_shape.max_bboxes_total;
        tensor_metadata.nms_shape.max_accumulated_mask_size = vstream_info.nms_shape.max_accumulated_mask_size;
    } else {
        tensor_metadata.shape.height = vstream_info.shape.height;
        tensor_metadata.shape.width = vstream_info.shape.width;
        tensor_metadata.shape.features = vstream_info.shape.features;
    }
    tensor_metadata.quant_info.qp_zp = vstream_info.quant_info.qp_zp;
    tensor_metadata.quant_info.qp_scale = vstream_info.quant_info.qp_scale;
    tensor_metadata.quant_info.limvals_min = vstream_info.quant_info.limvals_min;
    tensor_metadata.quant_info.limvals_max = vstream_info.quant_info.limvals_max;
    
    return tensor_metadata;
}

AnetAccelTensorFormatType tensor_format_type_from_vstream_format_type(anet_accel_format_type_t format_type)
{
    switch (format_type) {
        case ANET_ACCEL_FORMAT_TYPE_AUTO:
            return AnetAccelTensorFormatType::ANET_ACCEL_FORMAT_TYPE_AUTO;
        case ANET_ACCEL_FORMAT_TYPE_UINT8:
            return AnetAccelTensorFormatType::ANET_ACCEL_FORMAT_TYPE_UINT8;
        case ANET_ACCEL_FORMAT_TYPE_UINT16:
            return AnetAccelTensorFormatType::ANET_ACCEL_FORMAT_TYPE_UINT16;
        case ANET_ACCEL_FORMAT_TYPE_FLOAT32:
            return AnetAccelTensorFormatType::ANET_ACCEL_FORMAT_TYPE_FLOAT32;
        default:
            return AnetAccelTensorFormatType::ANET_ACCEL_FORMAT_TYPE_MAX_ENUM;
    }
}
