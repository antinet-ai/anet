/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file continuous_edge_layer.hpp
 * @brief Continuous physical vdma edge layer.
 * WARNING! NOT SUPPRTED IN ANET_ACCEL-8! This file will be removed in the future.
 **/

#ifndef _ANET_ACCEL_VDMA_CONTINUOUS_EDGE_LAYER_HPP_
#define _ANET_ACCEL_VDMA_CONTINUOUS_EDGE_LAYER_HPP_

#include "vdma/driver/anet_accel_rt_driver.hpp"
#include "vdma/memory/vdma_edge_layer.hpp"
#include "vdma/memory/continuous_buffer.hpp"


namespace anet_accel_rt {
namespace vdma {

class ContinuousEdgeLayer final : public VdmaEdgeLayer {
public:
    static Expected<ContinuousEdgeLayer> create(std::shared_ptr<ContinuousBuffer> &&buffer, size_t size, size_t offset,
        uint16_t page_size, uint32_t num_pages)
    {
        (void)buffer;
        (void)size;
        (void)offset;
        (void)page_size;
        (void)num_pages;
        LOGGER__CRITICAL("Continuous edge-layers are not supported in AnetAccel8");

        return make_unexpected(ANET_ACCEL_NOT_SUPPORTED);
    }

    virtual ~ContinuousEdgeLayer() = default;

    ContinuousEdgeLayer(const ContinuousEdgeLayer &) = delete;
    ContinuousEdgeLayer(ContinuousEdgeLayer &&) = default;
    ContinuousEdgeLayer& operator=(const ContinuousEdgeLayer &) = delete;
    ContinuousEdgeLayer& operator=(ContinuousEdgeLayer &&) = delete;

    virtual Type type() const override
    {
        return Type::CONTINUOUS;
    }

    virtual desc_list_handle_t handle() const override;
    virtual uint16_t desc_page_size() const override;
    virtual uint32_t descs_count() const override;

    virtual Expected<uint32_t> program_descriptors(size_t transfer_size, InterruptsDomain last_desc_interrupts_domain,
        size_t desc_offset, size_t buffer_offset = 0, uint32_t batch_size = 1, bool should_bind = false, uint32_t stride = 0) override;

private:
    ContinuousEdgeLayer(std::shared_ptr<ContinuousBuffer> &&buffer, size_t size, size_t offset,
        uint16_t page_size, uint32_t num_pages);

    const uint16_t m_page_size;
    const uint32_t m_num_pages;
};

}; /* namespace vdma */
}; /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_VDMA_CONTINUOUS_EDGE_LAYER_HPP_ */
