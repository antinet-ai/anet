/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file buffer_utils.hpp
 * @brief Common buffer utility functions.
 **/

#ifndef _ANET_ACCEL_ANET_ACCEL_RTCLI_BUFFER_UTILS_HPP_
#define _ANET_ACCEL_ANET_ACCEL_RTCLI_BUFFER_UTILS_HPP_


#include "anet_accel/buffer.hpp"
#include "anet_accel/expected.hpp"

#include <random>

using namespace anet_accel_rt;

inline Expected<Buffer> create_uniformed_buffer(size_t size, BufferStorageParams params = BufferStorageParams::create_dma(), uint32_t seed = 0)
{
    auto buffer = Buffer::create(size, params);
    if (buffer) {
        // https://en.cppreference.com/w/cpp/numeric/random/uniform_int_distribution
        std::mt19937 gen(seed); // mersenne_twister_engine seeded with 'seed'
        std::uniform_int_distribution<> distrib(0, std::numeric_limits<uint8_t>::max());
        for (size_t i = 0; i < size; i++) {
            buffer->data()[i] = static_cast<uint8_t>(distrib(gen));
        }
    }
    return buffer;
}

inline Expected<std::shared_ptr<Buffer>> create_uniformed_buffer_shared(size_t size, BufferStorageParams params = BufferStorageParams::create_dma(), uint32_t seed = 0)
{
    auto buffer = create_uniformed_buffer(size, params, seed);
    if (buffer) {
        auto buffer_ptr = std::make_shared<Buffer>(buffer.release());
        if (nullptr == buffer_ptr) {
            return make_unexpected(ANET_ACCEL_OUT_OF_HOST_MEMORY);
        }
        return buffer_ptr;
    }
    return make_unexpected(buffer.status());
}


#endif /* _ANET_ACCEL_ANET_ACCEL_RTCLI_BUFFER_UTILS_HPP_ */
