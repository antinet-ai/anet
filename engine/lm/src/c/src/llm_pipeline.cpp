// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "anet_lm/c/llm_pipeline.h"

#include "anet_lm/generation_config.hpp"
#include "anet_lm/llm_pipeline.hpp"
#include "anet_lm/chat_history.hpp"
#include "types_c.h"
#include <stdarg.h>

ov_status_e anet_lm_decoded_results_create(anet_lm_decoded_results** results) {
    if (!results) {
        return ov_status_e::INVALID_C_PARAM;
    }
    try {
        std::unique_ptr<anet_lm_decoded_results> _results = std::make_unique<anet_lm_decoded_results>();
        _results->object = std::make_shared<ov::anet_lm::DecodedResults>();
        *results = _results.release();
    } catch (...) {
        return ov_status_e::UNKNOW_EXCEPTION;
    }
    return ov_status_e::OK;
}
void anet_lm_decoded_results_free(anet_lm_decoded_results* results) {
    if (results) {
        delete results;
    }
}
ov_status_e anet_lm_decoded_results_get_perf_metrics(const anet_lm_decoded_results* results,
                                                      anet_lm_perf_metrics** metrics) {
    if (!results || !(results->object) || !metrics) {
        return ov_status_e::INVALID_C_PARAM;
    }
    try {
        std::unique_ptr<anet_lm_perf_metrics> _metrics = std::make_unique<anet_lm_perf_metrics>();
        _metrics->object = std::make_shared<ov::anet_lm::PerfMetrics>(results->object->perf_metrics);
        *metrics = _metrics.release();
    } catch (...) {
        return ov_status_e::UNKNOW_EXCEPTION;
    }
    return ov_status_e::OK;
}
void anet_lm_decoded_results_perf_metrics_free(anet_lm_perf_metrics* metrics) {
    if (metrics) {
        delete metrics;
    }
}
ov_status_e anet_lm_decoded_results_get_string(const anet_lm_decoded_results* results,
                                                char* output,
                                                size_t* output_size) {
    if (!results || !(results->object) || !(output_size)) {
        return ov_status_e::INVALID_C_PARAM;
    }
    try {
        std::string str = *(results->object);
        if (!output) {
            *output_size = str.length() + 1;
        } else {
            if (*output_size < str.length() + 1) {
                return ov_status_e::OUT_OF_BOUNDS;
            }
            strncpy(output, str.c_str(), str.length() + 1);
            output[str.length()] = '\0';
            *output_size = str.length() + 1;
        }
    } catch (...) {
        return ov_status_e::UNKNOW_EXCEPTION;
    }
    return ov_status_e::OK;
}
ov_status_e anet_lm_llm_pipeline_create(const char* models_path, const char* device, const size_t property_args_size, anet_lm_llm_pipeline** pipe, ...) {
    if (!models_path || !device || !pipe || property_args_size % 2 != 0) {
        return ov_status_e::INVALID_C_PARAM;
    }
    try {
        ov::AnyMap property = {};
        va_list args_ptr;
        va_start(args_ptr, pipe);
        size_t property_size = property_args_size / 2;
        for (size_t i = 0; i < property_size; i++) {
            GET_PROPERTY_FROM_ARGS_LIST;
        }
        va_end(args_ptr);
        // Check Property MAX_PROMPT_LEN and MIN_RESPONSE_LEN for NPU
        // These two special properties, which only affect the anet_lm level, should be manually converted to integers 
        // before being passed to the constructor of LLMPipeline
        if(std::string(device) == "NPU") {
            if(property.find("MAX_PROMPT_LEN") != property.end()) {
                std::string max_prompt_len = property["MAX_PROMPT_LEN"].as<std::string>();
                property.erase("MAX_PROMPT_LEN");
                property["MAX_PROMPT_LEN"] = std::stoi(max_prompt_len);
            }
            if(property.find("MIN_RESPONSE_LEN") != property.end()) {
                std::string min_response_len = property["MIN_RESPONSE_LEN"].as<std::string>();
                property.erase("MIN_RESPONSE_LEN");
                property["MIN_RESPONSE_LEN"] = std::stoi(min_response_len);
            }
       }
        std::unique_ptr<anet_lm_llm_pipeline> _pipe = std::make_unique<anet_lm_llm_pipeline>();
        _pipe->object =
            std::make_shared<ov::anet_lm::LLMPipeline>(std::filesystem::path(models_path), std::string(device), property);
        *pipe = _pipe.release();
    } catch (...) {
        return ov_status_e::UNKNOW_EXCEPTION;
    }
    return ov_status_e::OK;
}

void anet_lm_llm_pipeline_free(anet_lm_llm_pipeline* pipe) {
    if (pipe) {
        delete pipe;
    }
}
ov_status_e anet_lm_llm_pipeline_generate(anet_lm_llm_pipeline* pipe,
                                           const char* inputs,
                                           const anet_lm_generation_config* config,
                                           const streamer_callback* streamer,
                                           anet_lm_decoded_results** results) {
    if (!pipe || !(pipe->object) || !inputs || !(streamer || results)) {
        return ov_status_e::INVALID_C_PARAM;
    }
    try {
        std::unique_ptr<anet_lm_decoded_results> _results = std::make_unique<anet_lm_decoded_results>();
        _results->object = std::make_shared<ov::anet_lm::DecodedResults>();
        std::string input_str(inputs);
        ov::anet_lm::StringInputs input = {input_str};
        if (streamer) {
            auto callback = [streamer](std::string word) -> ov::anet_lm::StreamingStatus {
                return static_cast<ov::anet_lm::StreamingStatus>((streamer->callback_func)(word.c_str(), streamer->args));
            };
            *(_results->object) = (config && config->object)
                                      ? pipe->object->generate(input, *(config->object), callback)
                                      : pipe->object->generate(input, {}, callback);
        } else {
            *(_results->object) = (config && config->object) ? pipe->object->generate(input, *(config->object))
                                                             : pipe->object->generate(input);
        }
        if (results) {
            *results = _results.release();
        }

    } catch (...) {
        return ov_status_e::UNKNOW_EXCEPTION;
    }
    return ov_status_e::OK;
}
ov_status_e anet_lm_llm_pipeline_generate_with_history(anet_lm_llm_pipeline* pipe,
                                                         const anet_lm_chat_history* history,
                                                         const anet_lm_generation_config* config,
                                                         const streamer_callback* streamer,
                                                         anet_lm_decoded_results** results) {
    if (!pipe || !(pipe->object) || !history || !(history->object) || !(streamer || results)) {
        return ov_status_e::INVALID_C_PARAM;
    }
    try {
        std::unique_ptr<anet_lm_decoded_results> _results = std::make_unique<anet_lm_decoded_results>();
        _results->object = std::make_shared<ov::anet_lm::DecodedResults>();
        
        if (streamer) {
            auto callback = [streamer](std::string word) -> ov::anet_lm::StreamingStatus {
                return static_cast<ov::anet_lm::StreamingStatus>((streamer->callback_func)(word.c_str(), streamer->args));
            };
            *(_results->object) = (config && config->object)
                                      ? pipe->object->generate(*(history->object), *(config->object), callback)
                                      : pipe->object->generate(*(history->object), {}, callback);
        } else {
            *(_results->object) = (config && config->object) ? pipe->object->generate(*(history->object), *(config->object))
                                                             : pipe->object->generate(*(history->object));
        }
        if (results) {
            *results = _results.release();
        }
    } catch (...) {
        return ov_status_e::UNKNOW_EXCEPTION;
    }
    return ov_status_e::OK;
}

ov_status_e anet_lm_llm_pipeline_start_chat(anet_lm_llm_pipeline* pipe) {
    if (!pipe || !(pipe->object)) {
        return ov_status_e::INVALID_C_PARAM;
    }
    try {
        pipe->object->start_chat();
    } catch (...) {
        return ov_status_e::UNKNOW_EXCEPTION;
    }
    return ov_status_e::OK;
}
ov_status_e anet_lm_llm_pipeline_finish_chat(anet_lm_llm_pipeline* pipe) {
    if (!pipe || !(pipe->object)) {
        return ov_status_e::INVALID_C_PARAM;
    }
    try {
        pipe->object->finish_chat();
    } catch (...) {
        return ov_status_e::UNKNOW_EXCEPTION;
    }
    return ov_status_e::OK;
}
ov_status_e anet_lm_llm_pipeline_get_generation_config(const anet_lm_llm_pipeline* pipe,
                                                        anet_lm_generation_config** config) {
    if (!pipe || !(pipe->object) || !config) {
        return ov_status_e::INVALID_C_PARAM;
    }
    try {
        std::unique_ptr<anet_lm_generation_config> _config = std::make_unique<anet_lm_generation_config>();
        _config->object = std::make_shared<ov::anet_lm::GenerationConfig>(pipe->object->get_generation_config());
        *config = _config.release();
    } catch (...) {
        return ov_status_e::UNKNOW_EXCEPTION;
    }
    return ov_status_e::OK;
}
ov_status_e anet_lm_llm_pipeline_set_generation_config(anet_lm_llm_pipeline* pipe,
                                                        anet_lm_generation_config* config) {
    if (!pipe || !(pipe->object) || !config || !(config->object)) {
        return ov_status_e::INVALID_C_PARAM;
    }
    try {
        pipe->object->set_generation_config(*(config->object));
    } catch (...) {
        return ov_status_e::UNKNOW_EXCEPTION;
    }
    return ov_status_e::OK;
}
