/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file yolov8_bbox_only_op_metadata.hpp
 * @brief YOLOv8 Bbox Only Post-Process op metadata
 **/

#ifndef _ANET_ACCEL_YOLOV8_BBOX_ONLY_OP_METADATA_HPP_
#define _ANET_ACCEL_YOLOV8_BBOX_ONLY_OP_METADATA_HPP_

#include "anet_accel/anet_accel_rt.h"
#include "net_flow/ops_metadata/yolov8_op_metadata.hpp"

namespace anet_accel_rt
{
namespace net_flow
{

class Yolov8BboxOnlyOpMetadata : public Yolov8OpMetadata
{
public:
    static Expected<std::shared_ptr<OpMetadata>> create(const std::unordered_map<std::string, BufferMetaData> &inputs_metadata,
                                                        const std::unordered_map<std::string, BufferMetaData> &outputs_metadata,
                                                        const NmsPostProcessConfig &nms_post_process_config,
                                                        const Yolov8PostProcessConfig &yolov8_post_process_config,
                                                        const std::string &network_name);
    anet_accel_status validate_format_info() override;
    std::string get_op_description() override;
    virtual Expected<anet_accel_vstream_info_t> get_output_vstream_info() override;

private:
    Yolov8BboxOnlyOpMetadata(const std::unordered_map<std::string, BufferMetaData> &inputs_metadata,
                       const std::unordered_map<std::string, BufferMetaData> &outputs_metadata,
                       const NmsPostProcessConfig &nms_post_process_config,
                       const Yolov8PostProcessConfig &yolov8_post_process_config,
                       const std::string &network_name)
        : Yolov8OpMetadata(inputs_metadata, outputs_metadata, nms_post_process_config, yolov8_post_process_config, network_name,
            "YOLOv8Bbox-Only-Post-Process")
        {}

};

} /* namespace anet_accel_rt */
} /* namespace net_flow */

#endif /* _ANET_ACCEL_YOLOV8_BBOX_ONLY_OP_METADATA_HPP_ */