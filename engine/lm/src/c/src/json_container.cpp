// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "anet_lm/c/json_container.h"

#include "anet_lm/json_container.hpp"
#include "openvino/core/except.hpp"
#include "types_c.h"
#include <cstring>
#include <string>
#include <memory>

anet_lm_json_container_status_e anet_lm_json_container_create(anet_lm_json_container** container) {
    if (!container) {
        return ANET_LM_JSON_CONTAINER_INVALID_PARAM;
    }
    try {
        std::unique_ptr<anet_lm_json_container> _container = std::make_unique<anet_lm_json_container>();
        _container->object = std::make_shared<ov::anet_lm::JsonContainer>();
        *container = _container.release();
    } catch (...) {
        return ANET_LM_JSON_CONTAINER_ERROR;
    }
    return ANET_LM_JSON_CONTAINER_OK;
}

anet_lm_json_container_status_e anet_lm_json_container_create_from_json_string(
    anet_lm_json_container** container,
    const char* json_str) {
    if (!container || !json_str) {
        return ANET_LM_JSON_CONTAINER_INVALID_PARAM;
    }
    try {
        ov::anet_lm::JsonContainer json_obj = ov::anet_lm::JsonContainer::from_json_string(std::string(json_str));
        std::unique_ptr<anet_lm_json_container> _container = std::make_unique<anet_lm_json_container>();
        _container->object = std::make_shared<ov::anet_lm::JsonContainer>(std::move(json_obj));
        *container = _container.release();
    } catch (...) {
        return ANET_LM_JSON_CONTAINER_INVALID_JSON;
    }
    return ANET_LM_JSON_CONTAINER_OK;
}

anet_lm_json_container_status_e anet_lm_json_container_create_object(anet_lm_json_container** container) {
    if (!container) {
        return ANET_LM_JSON_CONTAINER_INVALID_PARAM;
    }
    try {
        std::unique_ptr<anet_lm_json_container> _container = std::make_unique<anet_lm_json_container>();
        _container->object = std::make_shared<ov::anet_lm::JsonContainer>(ov::anet_lm::JsonContainer::object());
        *container = _container.release();
    } catch (...) {
        return ANET_LM_JSON_CONTAINER_ERROR;
    }
    return ANET_LM_JSON_CONTAINER_OK;
}

anet_lm_json_container_status_e anet_lm_json_container_create_array(anet_lm_json_container** container) {
    if (!container) {
        return ANET_LM_JSON_CONTAINER_INVALID_PARAM;
    }
    try {
        std::unique_ptr<anet_lm_json_container> _container = std::make_unique<anet_lm_json_container>();
        _container->object = std::make_shared<ov::anet_lm::JsonContainer>(ov::anet_lm::JsonContainer::array());
        *container = _container.release();
    } catch (...) {
        return ANET_LM_JSON_CONTAINER_ERROR;
    }
    return ANET_LM_JSON_CONTAINER_OK;
}

void anet_lm_json_container_free(anet_lm_json_container* container) {
    if (container) {
        delete container;
    }
}

anet_lm_json_container_status_e anet_lm_json_container_to_json_string(
    const anet_lm_json_container* container,
    char* output,
    size_t* output_size) {
    if (!container || !(container->object) || !output_size) {
        return ANET_LM_JSON_CONTAINER_INVALID_PARAM;
    }
    try {
        std::string json_str = container->object->to_json_string();
        
        if (!output) {
            *output_size = json_str.length() + 1;
        } else {
            if (*output_size < json_str.length() + 1) {
                return ANET_LM_JSON_CONTAINER_OUT_OF_BOUNDS;
            }
            std::memcpy(output, json_str.c_str(), json_str.length() + 1);
            *output_size = json_str.length() + 1;
        }
    } catch (...) {
        return ANET_LM_JSON_CONTAINER_ERROR;
    }
    return ANET_LM_JSON_CONTAINER_OK;
}

anet_lm_json_container_status_e anet_lm_json_container_copy(
    const anet_lm_json_container* source,
    anet_lm_json_container** target) {
    if (!source || !(source->object) || !target) {
        return ANET_LM_JSON_CONTAINER_INVALID_PARAM;
    }
    try {
        std::unique_ptr<anet_lm_json_container> _copy = std::make_unique<anet_lm_json_container>();
        _copy->object = std::make_shared<ov::anet_lm::JsonContainer>(source->object->copy());
        *target = _copy.release();
    } catch (...) {
        return ANET_LM_JSON_CONTAINER_ERROR;
    }
    return ANET_LM_JSON_CONTAINER_OK;
}
