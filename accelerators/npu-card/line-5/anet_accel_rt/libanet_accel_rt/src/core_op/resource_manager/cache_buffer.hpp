/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file cache_buffer.hpp
 * @brief Wrapper for intermediate buffers used as caches
 **/

#ifndef _ANET_ACCEL_CACHE_BUFFER_HPP_
#define _ANET_ACCEL_CACHE_BUFFER_HPP_

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/buffer.hpp"

#include "vdma/driver/anet_accel_rt_driver.hpp"
#include "vdma/memory/vdma_edge_layer.hpp"
#include "vdma/memory/descriptor_list.hpp"
#include "control_protocol.h"
#include "vdma/memory/multi_sg_edge_layer.hpp"

namespace anet_accel_rt
{

class CacheBuffer final
{
public:
    static Expected<CacheBuffer> create(std::shared_ptr<vdma::VdmaBuffer> backing_buffer, uint32_t cache_size,
        uint32_t input_size, uint32_t output_size, uint32_t entry_size, uint32_t padded_entry_size);

    CacheBuffer(CacheBuffer &&) = default;
    CacheBuffer(const CacheBuffer &) = delete;
    CacheBuffer &operator=(CacheBuffer &&) = delete;
    CacheBuffer &operator=(const CacheBuffer &) = delete;
    ~CacheBuffer() = default;

    // Set input/output channels to/from the cache. Will only be set once for each direction.
    // (subsequent calls will return the same IntermediateBuffer.)
    ExpectedRef<CacheBuffer> set_input_channel(AnetAccelRTDriver &driver, vdma::ChannelId channel_id);
    ExpectedRef<CacheBuffer> set_output_channel(AnetAccelRTDriver &driver, vdma::ChannelId channel_id);
    ExpectedRef<CacheBuffer> get_input();
    ExpectedRef<CacheBuffer> get_output();
    Expected<Buffer> read_cache();
    anet_accel_status write_cache(MemoryView buffer);
    anet_accel_status reprogram_descriptors(uint64_t absolute_read_offset_entries);

    uint16_t entry_size() const;
    uint32_t cache_length() const;
    uint32_t input_length() const;
    uint32_t output_length() const;
    uint16_t padded_entry_size() const;
    // Returns true if both input and output channels are set.
    bool is_configured() const;

    CONTROL_PROTOCOL__host_buffer_info_t get_host_input_buffer_info() const;
    CONTROL_PROTOCOL__host_buffer_info_t get_host_output_buffer_info() const;
    uint16_t output_batch_size() const;
    uint16_t input_batch_size() const;
    class Snapshot final
    {
    public:
        Snapshot() = default; // Required for updating std::unordered_map
        Snapshot(Snapshot &&) = default;
        Snapshot(const Snapshot &) = delete;
        Snapshot &operator=(Snapshot &&) = default;
        Snapshot &operator=(const Snapshot &) = delete;
        ~Snapshot() = default;

        const Buffer &buffer() const;
        uint32_t read_offset() const;

    private:
        friend class CacheBuffer;

        Snapshot(Buffer &&buffer, uint32_t read_offset);

        Buffer m_buffer;
        uint32_t m_read_offset;
    };
    Expected<Snapshot> create_snapshot(uint64_t absolute_read_offset_entries);

private:
    CacheBuffer(uint32_t cache_size, uint32_t input_size, uint32_t output_size, uint16_t entry_size,
        uint16_t padded_entry_size, std::shared_ptr<vdma::VdmaBuffer> backing_buffer);

    const uint16_t m_entry_size;
    const uint16_t m_padded_entry_size;
    const uint32_t m_cache_length;
    const uint32_t m_input_length;
    const uint32_t m_output_length;
    const std::shared_ptr<vdma::VdmaBuffer> m_backing_buffer;
    // Each cache buffer has an input and output IntermediateBuffer -
    // * They both share the same backing buffer.
    // * They each have separate descriptor lists that will be programmed separately.
    // * This way we can read/write/reprogram the cache buffer without affecting the other direction.
    // * MultiSgEdgeLayer supports double buffering with multiple descriptor lists.
    std::shared_ptr<vdma::MultiSgEdgeLayer> m_cache_input;
    std::shared_ptr<vdma::MultiSgEdgeLayer> m_cache_output;

    Expected<std::shared_ptr<vdma::MultiSgEdgeLayer>> create_multi_sg_edge_layer_shared(AnetAccelRTDriver &driver,
        uint32_t transfer_size, uint16_t batch_size, vdma::ChannelId channel_id,
        std::shared_ptr<vdma::VdmaBuffer> buffer, size_t buffer_offset, uint16_t max_desc_size);

    anet_accel_status reprogram_descriptors_per_side(bool is_side_input, size_t buffer_offset);
};

} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_CACHE_BUFFER_HPP_ */
