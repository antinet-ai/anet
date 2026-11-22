/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file vstream.hpp
 * @brief Virtual Stream.
 *        Hence, the hierarchy is as follows:
 *        ------------------------------------------------------------------------------------------------
 *        |                                         BaseVStream                                          |  (Internal "interface")
 *        |                   ___________________________|___________________________                    |
 *        |                  /                                                       \                   |
 *        |            InputVStreamInternal                                OutputVStreamInternal         |  (Base classes)
 *        |               /                  \                               /           \               |
 *        |  InputVStreamImpl           InputVStreamClient    OuputVStreamImpl     OutputVStreamClient   |  (Actual implementations)
 *        ------------------------------------------------------------------------------------------------
 *  -- InputVStream                                 (External 'interface')
 *     |
 *     |__ std::share_ptr<InputVStreamInternal>
 *
 *  -- OutputVStream                                (External 'interface')
 *     |
 *     |__ std::share_ptr<OutputVStreamInternal>
 **/

#ifndef _ANET_ACCEL_VSTREAM_INTERNAL_HPP_
#define _ANET_ACCEL_VSTREAM_INTERNAL_HPP_

#include "anet_accel/expected.hpp"
#include "anet_accel/transform.hpp"

#include "stream_common/stream_internal.hpp"

#include "common/barrier.hpp"

#include "net_flow/pipeline/pipeline.hpp"
#include "net_flow/pipeline/filter_elements.hpp"
#include "net_flow/pipeline/queue_elements.hpp"
#include "net_flow/pipeline/edge_elements.hpp"
#include "net_flow/pipeline/multi_io_elements.hpp"
#include "net_flow/ops/yolov5_post_process.hpp"
#include "network_group/network_group_internal.hpp"


namespace anet_accel_rt
{

/*! Virtual stream base class */
class BaseVStream
{
public:
    BaseVStream(BaseVStream &&other) noexcept;
    BaseVStream& operator=(BaseVStream &&other) noexcept;
    virtual ~BaseVStream() = default;

    virtual size_t get_frame_size() const;
    virtual const anet_accel_vstream_info_t &get_info() const;
    virtual const std::vector<anet_accel_quant_info_t> &get_quant_infos() const;
    virtual const anet_accel_format_t &get_user_buffer_format() const;
    virtual std::string name() const;
    virtual std::string network_name() const;
    virtual const std::map<std::string, AccumulatorPtr> &get_fps_accumulators() const;
    virtual const std::map<std::string, AccumulatorPtr> &get_latency_accumulators() const;
    virtual const std::map<std::string, std::vector<AccumulatorPtr>> &get_queue_size_accumulators() const;
    virtual AccumulatorPtr get_pipeline_latency_accumulator() const;
    virtual const std::vector<std::shared_ptr<PipelineElement>> &get_pipeline() const;

    virtual anet_accel_status abort();
    virtual anet_accel_status resume();
    virtual anet_accel_status start_vstream();
    virtual anet_accel_status stop_vstream();
    virtual anet_accel_status stop_and_clear();

    virtual bool is_aborted() { return m_is_aborted; };

    virtual anet_accel_status before_fork();
    virtual anet_accel_status after_fork_in_parent();
    virtual anet_accel_status after_fork_in_child();

protected:
    BaseVStream(const anet_accel_vstream_info_t &vstream_info, const std::vector<anet_accel_quant_info_t> &quant_infos, const anet_accel_vstream_params_t &vstream_params,
        std::shared_ptr<PipelineElement> pipeline_entry, std::vector<std::shared_ptr<PipelineElement>> &&pipeline,
        std::shared_ptr<std::atomic<anet_accel_status>> &&pipeline_status, AccumulatorPtr pipeline_latency_accumulator,
        EventPtr &&core_op_activated_event, anet_accel_status &output_status);
    BaseVStream() = default;

    virtual std::string get_pipeline_description() const = 0;

    anet_accel_vstream_info_t m_vstream_info;
    std::vector<anet_accel_quant_info_t> m_quant_infos;
    anet_accel_vstream_params_t m_vstream_params;
    bool m_measure_pipeline_latency;
    std::shared_ptr<PipelineElement> m_entry_element;
    std::vector<std::shared_ptr<PipelineElement>> m_pipeline;
    volatile bool m_is_activated;
    volatile bool m_is_aborted;
    std::shared_ptr<std::atomic<anet_accel_status>> m_pipeline_status;
    EventPtr m_core_op_activated_event;
    std::map<std::string, AccumulatorPtr> m_fps_accumulators;
    std::map<std::string, AccumulatorPtr> m_latency_accumulators;
    std::map<std::string, std::vector<AccumulatorPtr>> m_queue_size_accumulators;
    AccumulatorPtr m_pipeline_latency_accumulator;
};

/*! Input virtual stream, used to stream data to device */
class InputVStreamInternal : public BaseVStream
{
public:
    static Expected<std::shared_ptr<InputVStreamInternal>> create(const anet_accel_vstream_info_t &vstream_info, const std::vector<anet_accel_quant_info_t> &quant_infos,
        const anet_accel_vstream_params_t &vstream_params, std::shared_ptr<PipelineElement> pipeline_entry,
        std::shared_ptr<SinkElement> pipeline_exit, std::vector<std::shared_ptr<PipelineElement>> &&pipeline,
        std::shared_ptr<std::atomic<anet_accel_status>> &&pipeline_status, EventPtr core_op_activated_event,
        AccumulatorPtr pipeline_latency_accumulator);
    InputVStreamInternal(InputVStreamInternal &&other) noexcept = default;
    InputVStreamInternal &operator=(InputVStreamInternal &&other) noexcept = default;
    virtual ~InputVStreamInternal() = default;

    virtual anet_accel_status write(const MemoryView &buffer) = 0;
    virtual anet_accel_status write(const anet_accel_pix_buffer_t &buffer) = 0;
    virtual anet_accel_status flush() = 0;
    virtual bool is_multi_planar() const = 0;

    virtual std::string get_pipeline_description() const override;

protected:
    InputVStreamInternal(const anet_accel_vstream_info_t &vstream_info, const std::vector<anet_accel_quant_info_t> &quant_infos, const anet_accel_vstream_params_t &vstream_params,
        std::shared_ptr<PipelineElement> pipeline_entry, std::vector<std::shared_ptr<PipelineElement>> &&pipeline,
        std::shared_ptr<std::atomic<anet_accel_status>> &&pipeline_status, AccumulatorPtr pipeline_latency_accumulator,
        EventPtr &&core_op_activated_event, anet_accel_status &output_status);
    InputVStreamInternal() = default;
};

/*! Output virtual stream, used to read data from device */
class OutputVStreamInternal : public BaseVStream
{
public:
    static Expected<std::shared_ptr<OutputVStreamInternal>> create(
        const anet_accel_vstream_info_t &vstream_info, const std::vector<anet_accel_quant_info_t> &quant_infos, const anet_accel_vstream_params_t &vstream_params,
        std::shared_ptr<PipelineElement> pipeline_entry, std::vector<std::shared_ptr<PipelineElement>> &&pipeline,
        std::shared_ptr<std::atomic<anet_accel_status>> &&pipeline_status,
        EventPtr core_op_activated_event, AccumulatorPtr pipeline_latency_accumulator);
    OutputVStreamInternal(OutputVStreamInternal &&other) noexcept = default;
    OutputVStreamInternal &operator=(OutputVStreamInternal &&other) noexcept = default;
    virtual ~OutputVStreamInternal() = default;

    anet_accel_status clear();

    virtual anet_accel_status read(MemoryView buffer) = 0;
    virtual std::string get_pipeline_description() const override;

    virtual anet_accel_status set_nms_score_threshold(float32_t threshold) = 0;
    virtual anet_accel_status set_nms_iou_threshold(float32_t threshold) = 0;
    virtual anet_accel_status set_nms_max_proposals_per_class(uint32_t max_proposals_per_class) = 0;
    virtual anet_accel_status set_nms_max_accumulated_mask_size(uint32_t max_accumulated_mask_size) = 0;
    virtual anet_accel_status set_nms_classes_filter_mask(const std::vector<bool> &classes_filter_mask) = 0;

protected:
    OutputVStreamInternal(const anet_accel_vstream_info_t &vstream_info, const std::vector<anet_accel_quant_info_t> &quant_infos, const anet_accel_vstream_params_t &vstream_params,
        std::shared_ptr<PipelineElement> pipeline_entry, std::vector<std::shared_ptr<PipelineElement>> &&pipeline,
        std::shared_ptr<std::atomic<anet_accel_status>> &&pipeline_status, AccumulatorPtr pipeline_latency_accumulator,
        EventPtr core_op_activated_event, anet_accel_status &output_status);
    OutputVStreamInternal() = default;
};

class InputVStreamImpl : public InputVStreamInternal
{
public:
    static Expected<std::shared_ptr<InputVStreamImpl>> create(const anet_accel_vstream_info_t &vstream_info, const std::vector<anet_accel_quant_info_t> &quant_infos,
        const anet_accel_vstream_params_t &vstream_params, std::shared_ptr<PipelineElement> pipeline_entry,
        std::shared_ptr<SinkElement> pipeline_exit, std::vector<std::shared_ptr<PipelineElement>> &&pipeline,
        std::shared_ptr<std::atomic<anet_accel_status>> &&pipeline_status, EventPtr core_op_activated_event,
        AccumulatorPtr pipeline_latency_accumulator);
    InputVStreamImpl(InputVStreamImpl &&) noexcept = default;
    InputVStreamImpl(const InputVStreamImpl &) = delete;
    InputVStreamImpl &operator=(InputVStreamImpl &&) noexcept = default;
    InputVStreamImpl &operator=(const InputVStreamImpl &) = delete;
    virtual ~InputVStreamImpl();

    virtual anet_accel_status write(const MemoryView &buffer) override;
    virtual anet_accel_status write(const anet_accel_pix_buffer_t &buffer) override;
    virtual anet_accel_status flush() override;
    virtual bool is_multi_planar() const override;

private:
    InputVStreamImpl(const anet_accel_vstream_info_t &vstream_info, const std::vector<anet_accel_quant_info_t> &quant_infos, const anet_accel_vstream_params_t &vstream_params,
        std::shared_ptr<PipelineElement> pipeline_entry, std::vector<std::shared_ptr<PipelineElement>> &&pipeline,
        std::shared_ptr<std::atomic<anet_accel_status>> &&pipeline_status, AccumulatorPtr pipeline_latency_accumulator,
        EventPtr core_op_activated_event, anet_accel_status &output_status);

    bool m_is_multi_planar;
};

class OutputVStreamImpl : public OutputVStreamInternal
{
public:
    static Expected<std::shared_ptr<OutputVStreamImpl>> create(
        const anet_accel_vstream_info_t &vstream_info, const std::vector<anet_accel_quant_info_t> &quant_infos, const anet_accel_vstream_params_t &vstream_params,
        std::shared_ptr<PipelineElement> pipeline_entry, std::vector<std::shared_ptr<PipelineElement>> &&pipeline,
        std::shared_ptr<std::atomic<anet_accel_status>> &&pipeline_status,
        EventPtr core_op_activated_event, AccumulatorPtr pipeline_latency_accumulator);
    OutputVStreamImpl(OutputVStreamImpl &&) noexcept = default;
    OutputVStreamImpl(const OutputVStreamImpl &) = delete;
    OutputVStreamImpl &operator=(OutputVStreamImpl &&) noexcept = default;
    OutputVStreamImpl &operator=(const OutputVStreamImpl &) = delete;
    virtual ~OutputVStreamImpl();

    virtual anet_accel_status read(MemoryView buffer) override;

    virtual anet_accel_status set_nms_score_threshold(float32_t threshold) override;
    virtual anet_accel_status set_nms_iou_threshold(float32_t threshold) override;
    virtual anet_accel_status set_nms_max_proposals_per_class(uint32_t max_proposals_per_class) override;
    virtual anet_accel_status set_nms_max_accumulated_mask_size(uint32_t max_accumulated_mask_size) override;
    virtual anet_accel_status set_nms_classes_filter_mask(const std::vector<bool> &classes_filter_mask) override;

private:
    OutputVStreamImpl(const anet_accel_vstream_info_t &vstream_info, const std::vector<anet_accel_quant_info_t> &quant_infos, const anet_accel_vstream_params_t &vstream_params,
        std::shared_ptr<PipelineElement> pipeline_entry, std::vector<std::shared_ptr<PipelineElement>> &&pipeline,
        std::shared_ptr<std::atomic<anet_accel_status>> &&pipeline_status, AccumulatorPtr pipeline_latency_accumulator,
        EventPtr core_op_activated_event, anet_accel_status &output_status);
};

} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_VSTREAM_INTERNAL_HPP_ */
