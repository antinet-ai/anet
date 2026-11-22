/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file pre_process.hpp
 * @brief Speech2Text pre-process functions
 **/

#ifndef _ANET_ACCEL_GENAI_SPEECH2TEXT_PRE_PROCESS_HPP_
#define _ANET_ACCEL_GENAI_SPEECH2TEXT_PRE_PROCESS_HPP_

#include "anet_accel/buffer.hpp"
#include "anet_accel/anet_accel_rt.h"
#include "common/genai/eigen.hpp"

namespace anet_accel_rt
{
namespace genai
{

// TODO: HRT-18570 - Consider removing this class or changing to audio utils
class Speech2TextPreProcess
{
public:
    using FrameMajorMelMap = Eigen::Map<Eigen::Matrix<float32_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;

    Speech2TextPreProcess() = delete;

    static Eigen::MatrixXf compute_log_mel(const MemoryView chunk, size_t chunk_size, int sample_rate, int hop_length, int n_mels);
    static void pad_or_trim(const Eigen::Ref<const Eigen::MatrixXf> &input, FrameMajorMelMap &output);
};

} /* namespace genai */
} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_GENAI_SPEECH2TEXT_PRE_PROCESS_HPP_ */
