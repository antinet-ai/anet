/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file transform_internal.hpp
 * @brief Pre/post infer transformations
 **/

#ifndef _TRANSFORM_INTERNAL_HPP_
#define _TRANSFORM_INTERNAL_HPP_

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/expected.hpp"
#include "anet_accel/anet_accel_rt_common.hpp"
#include "anet_accel/buffer.hpp"
#include "anet_accel/hef.hpp"
#include "anet_accel/transform.hpp"
#include "anet_accel/quantization.hpp"

#include "stream_common/stream_internal.hpp"
#include "hef/layer_info.hpp"

#include <map>
#include <vector>


namespace anet_accel_rt
{

class ANET_ACCEL_RTAPI TransformContextUtils final
{
public:
    static Expected<bool> is_transformation_required(const anet_accel_stream_direction_t stream_direction,
        const anet_accel_3d_image_shape_t &src_image_shape, 
        const anet_accel_format_t &src_format, const anet_accel_3d_image_shape_t &dst_image_shape, 
        const anet_accel_format_t &dst_format, const std::vector<anet_accel_quant_info_t> &quant_info);
    static Expected<bool> should_quantize(const anet_accel_stream_direction_t stream_direction, 
        const anet_accel_format_t &src_format, const anet_accel_format_t &dst_format);
    static bool should_transpose(const anet_accel_format_flags_t &src_flags, const anet_accel_format_flags_t &dst_flags);
    static bool should_reorder(const anet_accel_3d_image_shape_t &src_image_shape, const anet_accel_format_t &src_format,
        const anet_accel_3d_image_shape_t &dst_image_shape, const anet_accel_format_t &dst_format);
    static bool should_pad_periph(const anet_accel_3d_image_shape_t &dst_image_shape, const anet_accel_format_t &dst_format);
    static std::string make_quantization_description(anet_accel_format_type_t src_type, anet_accel_format_type_t dst_type,
                                                    const std::vector<anet_accel_quant_info_t> &quant_info);
    static std::string make_reorder_description(anet_accel_format_order_t src_order, anet_accel_3d_image_shape_t src_shape,
                                                anet_accel_format_order_t dst_order, anet_accel_3d_image_shape_t dst_shape);
    static std::string make_transpose_description(anet_accel_3d_image_shape_t original_shape, anet_accel_3d_image_shape_t transposed_shape);
    static std::string make_pad_periph_description(anet_accel_3d_image_shape_t src_shape, anet_accel_3d_image_shape_t dst_shape);

    template<typename T>
    static anet_accel_status transform__d2h_NHCW_to_NCHW(
        const T *src_ptr, anet_accel_3d_image_shape_t *src_image_shape,
        T *dst_ptr, anet_accel_3d_image_shape_t *dst_image_shape)
    {
        /* Validate arguments */
        ASSERT(NULL != src_ptr);
        ASSERT(NULL != dst_ptr);
        CHECK(src_image_shape->features == dst_image_shape->features, ANET_ACCEL_INVALID_ARGUMENT,
            "NCHW_to_NHCW Transform features src/dst should be the same");
        CHECK(src_image_shape->height == dst_image_shape->height, ANET_ACCEL_INVALID_ARGUMENT,
            "NCHW_to_NHCW Transform height src/dst should be the same");
        CHECK(dst_image_shape->width <= src_image_shape->width, ANET_ACCEL_INVALID_ARGUMENT,
            "NCHW_to_NHCW Transform dst width should be smaller/equal than src width");
        CHECK(((src_image_shape->width * sizeof(T)) % AnetAccelRTCommon::HW_DATA_ALIGNMENT) == 0, ANET_ACCEL_INVALID_ARGUMENT,
            "NCHW_to_NHCW Transform src width must be aligned to {}", AnetAccelRTCommon::HW_DATA_ALIGNMENT);

        size_t width_size = dst_image_shape->width;
        for (uint32_t r = 0; r < src_image_shape->height; r++) {
            for (uint32_t c = 0; c < src_image_shape->features; c++) {
                // Copy width
                T *dst = dst_ptr +
                    dst_image_shape->width * dst_image_shape->height * c +
                    dst_image_shape->width * r;
                const T *src = src_ptr +
                    src_image_shape->features * src_image_shape->width * r +
                    src_image_shape->width * c;

                std::copy_n(src, width_size, dst);
            }
        }

        return ANET_ACCEL_SUCCESS;
    }
private:
    static Expected<bool> should_quantize_by_type(const anet_accel_stream_direction_t stream_direction,
        const anet_accel_format_type_t &src_format_type, const anet_accel_format_type_t &dst_format_type);
};

class OutputDemuxerBase : public OutputDemuxer {
public:
    static Expected<OutputDemuxerBase> create(size_t src_frame_size, const LayerInfo &layer_info);

    virtual std::vector<anet_accel_stream_info_t> get_edges_stream_info() override
    {
        std::vector<anet_accel_stream_info_t> res;
        for (auto &info : m_mux_infos) {
            if (!info.info.is_mux) {
                res.push_back(info.info);
            }
        }
        return res;
    }

    virtual anet_accel_status transform_demux(const MemoryView src, const std::map<std::string, MemoryView> &dst_ptrs) override;
    virtual anet_accel_status transform_demux(const MemoryView src, std::vector<MemoryView> &raw_buffers) override;

private:
    OutputDemuxerBase(size_t src_frame_size, std::vector<anet_accel_mux_info_t> &&mux_infos);

    static Expected<std::vector<anet_accel_mux_info_t>> get_mux_infos_from_layer_info(const LayerInfo &layer_info);
    static anet_accel_status get_mux_info_from_layer_info_impl(anet_accel_mux_info_t &mux_info, const LayerInfo &layer_info,
    uint32_t &offset, uint32_t height_ratio, std::vector<anet_accel_mux_info_t> &res, size_t &number_of_mux_infos);

    std::vector<anet_accel_mux_info_t> m_mux_infos;
};

struct QuantInfoForDequantize
{
    float32_t m_qp_zp;
    float32_t m_qp_scale;
    QuantInfoForDequantize(float32_t qp_zp, float32_t qp_scale) : m_qp_zp(qp_zp), m_qp_scale(qp_scale)
    {}
};

class ANET_ACCEL_RTAPI FrameOutputTransformContext final : public OutputTransformContext
{
public:
    static Expected<std::unique_ptr<OutputTransformContext>> create(const anet_accel_3d_image_shape_t &src_image_shape,
        const anet_accel_format_t &src_format, const anet_accel_3d_image_shape_t &dst_image_shape,
        const anet_accel_format_t &dst_format, const std::vector<anet_accel_quant_info_t> &dst_quant_info);

    FrameOutputTransformContext(size_t src_frame_size, const anet_accel_3d_image_shape_t &src_image_shape,
        const anet_accel_format_t &src_format, size_t dst_frame_size, const anet_accel_3d_image_shape_t &dst_image_shape,
        const anet_accel_format_t &dst_format, const std::vector<anet_accel_quant_info_t> &dst_quant_info, Buffer&& transpose_buffer,
        const bool should_quantize, const bool should_transpose, const bool should_reorder, const bool should_pad_periph);

    anet_accel_status transform_inner(const void *src_ptr, void *dst_ptr, MemoryView transpose_buffer);

    anet_accel_status quantize_stream(const void *dst_ptr);


    virtual anet_accel_status transform(const MemoryView src, MemoryView dst) override;
    virtual std::string description() const override;

private:
    template <typename T, typename Q>
    static inline void dequantize_output_by_feature(T *dst_ptr, uint32_t buffer_elements_count,
        const std::vector<QuantInfoForDequantize> &quant_infos, uint32_t repetition_count)
    {
        uint32_t elements_dequantized = 0;
        while (elements_dequantized < buffer_elements_count) {
            for (int32_t i = static_cast<int32_t>(quant_infos.size()) - 1; i >= 0; i--) {
                Quantization::dequantize_output_buffer_in_place<T, Q>(dst_ptr, buffer_elements_count - repetition_count - elements_dequantized,
                    repetition_count, quant_infos[i].m_qp_zp, quant_infos[i].m_qp_scale);
                elements_dequantized += repetition_count;
            }
        }
    }

    const anet_accel_3d_image_shape_t m_src_image_shape;
    const anet_accel_3d_image_shape_t m_dst_image_shape;
    Buffer m_transpose_buffer;
    bool m_are_all_qps_the_same;
    std::vector<QuantInfoForDequantize> m_quant_info_per_feature;
    uint32_t m_quant_infos_rep_count;
};

class ANET_ACCEL_RTAPI NMSOutputTransformContext final : public OutputTransformContext
{
public:
    static Expected<std::unique_ptr<OutputTransformContext>> create(const anet_accel_format_t &src_format, 
        const anet_accel_format_t &dst_format, const std::vector<anet_accel_quant_info_t> &dst_quant_info, const anet_accel_nms_info_t &nms_info);

    NMSOutputTransformContext(size_t src_frame_size, const anet_accel_format_t &src_format, size_t dst_frame_size,
        const anet_accel_format_t &dst_format, const std::vector<anet_accel_quant_info_t> &dst_quant_info, const anet_accel_nms_info_t &nms_info, 
        Buffer &&quant_buffer, const bool should_quantize, const bool should_transpose);

    virtual anet_accel_status transform(const MemoryView src, MemoryView dst) override;
    virtual std::string description() const override;

private:

    const anet_accel_nms_info_t m_nms_info;

    // For each chunk contains offset of current nms class. Used here in order to avoid run-time allocations
    std::vector<size_t> m_chunk_offsets;
    Buffer m_quant_buffer;
};

} /* namespace anet_accel_rt */

#endif /* _TRANSFORM_INTERNAL_HPP_ */