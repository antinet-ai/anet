/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file bindings_common.hpp
 * @brief Common funcs and defs for Python bindings
 **/

#ifndef _BINDINGS_COMMON_HPP_
#define _BINDINGS_COMMON_HPP_

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/anet_accel_rt_common.hpp"
#include "anet_accel/network_group.hpp"

#include "utils.hpp"

#include <pybind11/numpy.h>


namespace anet_accel_rt
{
class AnetAccelRTBindingsCommon
{
public:
    static std::string convert_format_type_to_string(const anet_accel_format_type_t &type)
    {
        switch (type) {
        case ANET_ACCEL_FORMAT_TYPE_UINT8:
            return "uint8";
        case ANET_ACCEL_FORMAT_TYPE_UINT16:
            return "uint16";
        case ANET_ACCEL_FORMAT_TYPE_FLOAT32:
            return "float32";
        default:
            throw AnetAccelRTStatusException("Invalid format type.");
        }
    }

    static std::vector<size_t> get_pybind_shape(
        const anet_accel_3d_image_shape_t &shape,
        const anet_accel_nms_shape_t &nms_shape,
        const anet_accel_format_t &user_format)
    {
        switch (user_format.order)
        {
        case ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_NMS_BY_CLASS:
            return { AnetAccelRTCommon::get_nms_by_class_host_shape_size(nms_shape) };
        case ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_NMS_BY_SCORE:
        case ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_NMS_WITH_BYTE_MASK:
            // In reality, there is no such thing as shape for ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_NMS_WITH_BYTE_MASK and ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_NMS_BY_SCORE result,
            // but since this function is used in order to calculate the size of the output buffer numpy array, we return the host frame size
            // with assumption that the buffer type is uint8 (an exception is thrown in such case).
            return {AnetAccelRTCommon::get_nms_host_frame_size(nms_shape, user_format)};
        case ANET_ACCEL_FORMAT_ORDER_NC:
            return {shape.features};
        case ANET_ACCEL_FORMAT_ORDER_NHW:
            return {shape.height, shape.width};
        default:
            return {shape.height, shape.width, shape.features};
        }
    }

    static py::dtype get_dtype(const anet_accel_format_type_t &type)
    {
        return py::dtype(AnetAccelRTBindingsCommon::convert_format_type_to_string(type));
    }
};

} /* namespace anet_accel_rt */

#endif /* _BINDINGS_COMMON_HPP_ */
