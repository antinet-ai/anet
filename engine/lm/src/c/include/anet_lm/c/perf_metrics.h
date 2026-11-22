// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief This is a header file for the Anet LM C API, which is a C wrapper for ov::anet_lm::PerfMetrics class.
 *
 * @file perf_metrics_c.h
 */
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "openvino/c/ov_common.h"
#include "anet_lm/c/visibility.h"

/**
 * @struct anet_lm_perf_metrics
 * @brief type define anet_lm_perf_metrics from anet_lm_perf_metrics_opaque.
 */
typedef struct anet_lm_perf_metrics_opaque anet_lm_perf_metrics;

/**
 * @brief Get load time from anet_lm_perf_metrics.
 * @param metrics A pointer to the anet_lm_perf_metrics instance.
 * @param load_time Load time in ms.
 * @return ov_status_e A status code, return OK(0) if successful.
 */
ANET_LM_C_EXPORTS ov_status_e anet_lm_perf_metrics_get_load_time(const anet_lm_perf_metrics* metrics,
                                                                         float* load_time);

/**
 * @brief Get the number of generated tokens from anet_lm_perf_metrics.
 * @param metrics A pointer to the anet_lm_perf_metrics instance.
 * @param num_generation_tokens The number of generated tokens.
 * @return ov_status_e A status code, return OK(0) if successful.
 */
ANET_LM_C_EXPORTS ov_status_e
anet_lm_perf_metrics_get_num_generation_tokens(const anet_lm_perf_metrics* metrics, size_t* num_generation_tokens);

/**
 * @brief Get the number of input tokens from anet_lm_perf_metrics.
 * @param metrics A pointer to the anet_lm_perf_metrics instance.
 * @param num_input_tokens The number of input tokens.
 * @return ov_status_e A status code, return OK(0) if successful.
 */
ANET_LM_C_EXPORTS ov_status_e anet_lm_perf_metrics_get_num_input_tokens(const anet_lm_perf_metrics* metrics,
                                                                                size_t* num_input_tokens);

/**
 * @brief Get the time to first token (in ms) from anet_lm_perf_metrics.
 * @param metrics A pointer to the anet_lm_perf_metrics instance.
 * @param mean Mean of time to first token.
 *  @param std Standard deviation of time to first token.
 * @return ov_status_e A status code, return OK(0) if successful.
 */
ANET_LM_C_EXPORTS ov_status_e anet_lm_perf_metrics_get_ttft(const anet_lm_perf_metrics* metrics,
                                                                    float* mean,
                                                                    float* std);

/**
 * @brief Get the time per output token (TPOT in ms) from anet_lm_perf_metrics.
 * @param metrics A pointer to the anet_lm_perf_metrics instance.
 * @param mean Mean of time per output token.
 * @param std Standard deviation of time per output token.
 * @return ov_status_e A status code, return OK(0) if successful.
 */
ANET_LM_C_EXPORTS ov_status_e anet_lm_perf_metrics_get_tpot(const anet_lm_perf_metrics* metrics,
                                                                    float* mean,
                                                                    float* std);

/**
 * @brief Get the inference time (in ms) per output token from anet_lm_perf_metrics.
 * @param metrics A pointer to the anet_lm_perf_metrics instance.
 * @param mean Mean of inference time per input token.
 * @param std Standard deviation of inference time per input token.
 * @return ov_status_e A status code, return OK(0) if successful.
 */
ANET_LM_C_EXPORTS ov_status_e anet_lm_perf_metrics_get_ipot(const anet_lm_perf_metrics* metrics,
                                                                    float* mean,
                                                                    float* std);

/**
 * @brief Get tokens per second from anet_lm_perf_metrics.
 * @param metrics A pointer to the anet_lm_perf_metrics instance.
 * @param mean Mean of throughput.
 * @param std Standard deviation of throughput.
 * @return ov_status_e A status code, return OK(0) if successful.
 */
ANET_LM_C_EXPORTS ov_status_e anet_lm_perf_metrics_get_throughput(const anet_lm_perf_metrics* metrics,
                                                                          float* mean,
                                                                          float* std);

/**
 * @brief Get inference duration (in ms) from anet_lm_perf_metrics.
 * @param metrics A pointer to the anet_lm_perf_metrics instance.
 * @param mean Mean of inference duration.
 * @param std Standard deviation of inference duration.
 * @return ov_status_e A status code, return OK(0) if successful.
 */
ANET_LM_C_EXPORTS ov_status_e anet_lm_perf_metrics_get_inference_duration(const anet_lm_perf_metrics* metrics,
                                                                                  float* mean,
                                                                                  float* std);

/**
 * @brief Get generate duration (in ms) from anet_lm_perf_metrics.
 * @param metrics A pointer to the anet_lm_perf_metrics instance.
.* @param mean Mean of generate duration.
 * @param std Standard deviation of generate duration.
 * @return ov_status_e A status code, return OK(0) if successful.
 */
ANET_LM_C_EXPORTS ov_status_e anet_lm_perf_metrics_get_generate_duration(const anet_lm_perf_metrics* metrics,
                                                                                 float* mean,
                                                                                 float* std);

/**
 * @brief Get tokenization duration (in ms) from anet_lm_perf_metrics.
 * @param metrics A pointer to the anet_lm_perf_metrics instance.
 * @param mean Mean of tokenization duration.
 * @param std Standard deviation of tokenization duration.
 * @return ov_status_e A status code, return OK(0) if successful.
 */
ANET_LM_C_EXPORTS ov_status_e
anet_lm_perf_metrics_get_tokenization_duration(const anet_lm_perf_metrics* metrics, float* mean, float* std);

/**
 * @brief Get detokenization duration (in ms) from anet_lm_perf_metrics.
 * @param metrics A pointer to the anet_lm_perf_metrics instance.
 * @param mean Mean of detokenization duration.
 * @param std Standard deviation of detokenization duration.
 * @return ov_status_e A status code, return OK(0) if successful.
 */
ANET_LM_C_EXPORTS ov_status_e
anet_lm_perf_metrics_get_detokenization_duration(const anet_lm_perf_metrics* metrics, float* mean, float* std);

/**
 * @brief Get chat template application duration (in ms) from anet_lm_perf_metrics.
 * @param metrics A pointer to the anet_lm_perf_metrics instance.
 * @param mean Mean of chat template application duration.
 * @param std Standard deviation of chat template application duration.
 * @return ov_status_e A status code, return OK(0) if successful.
 */
ANET_LM_C_EXPORTS ov_status_e
anet_lm_perf_metrics_get_chat_template_duration(const anet_lm_perf_metrics* metrics, float* mean, float* std);

/**
 * @brief C interface for PerfMetrics& operator+=(const PerfMetrics& right)
 *
 * This function adds the PerfMetrics from 'right' to 'left' in place. Equivalent to ov::anet_lm::PerfMetrics&
 * operator+=(const ov::anet_lm::PerfMetrics&);
 *
 * @param left A pointer to the anet_lm_perf_metrics instance that will be updated.
 * @param right A pointer to the anet_lm_perf_metrics instance whose metrics will be added to 'left'.
 * @return ov_status_e A status code, return OK(0) if successful.
 */
ANET_LM_C_EXPORTS ov_status_e anet_lm_perf_metrics_add_in_place(anet_lm_perf_metrics* left,
                                                                        const anet_lm_perf_metrics* right);
