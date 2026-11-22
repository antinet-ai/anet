// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// This is a C wrapper for ov::anet_lm::JsonContainer class.

#pragma once

#include "visibility.h"
#include <stddef.h>

/**
 * @struct anet_lm_json_container
 * @brief Opaque type for JsonContainer
 */
typedef struct anet_lm_json_container_opaque anet_lm_json_container;

/**
 * @brief Status codes for JsonContainer operations
 */
typedef enum {
    ANET_LM_JSON_CONTAINER_OK = 0,
    ANET_LM_JSON_CONTAINER_INVALID_PARAM = -1,
    ANET_LM_JSON_CONTAINER_INVALID_JSON = -2,
    ANET_LM_JSON_CONTAINER_OUT_OF_BOUNDS = -3,
    ANET_LM_JSON_CONTAINER_ERROR = -4
} anet_lm_json_container_status_e;

/**
 * @brief Create a new empty JsonContainer instance (as an object).
 * @param container A pointer to the newly created anet_lm_json_container.
 * @return anet_lm_json_container_status_e A status code, return OK(0) if successful.
 */
ANET_LM_C_EXPORTS anet_lm_json_container_status_e anet_lm_json_container_create(anet_lm_json_container** container);

/**
 * @brief Create a JsonContainer instance from a JSON string.
 * @param container A pointer to the newly created anet_lm_json_container.
 * @param json_str A JSON string (object, array, or primitive).
 * @return anet_lm_json_container_status_e A status code, return OK(0) if successful.
 */
ANET_LM_C_EXPORTS anet_lm_json_container_status_e anet_lm_json_container_create_from_json_string(
    anet_lm_json_container** container,
    const char* json_str);

/**
 * @brief Create a JsonContainer instance as an empty JSON object.
 * @param container A pointer to the newly created anet_lm_json_container.
 * @return anet_lm_json_container_status_e A status code, return OK(0) if successful.
 */
ANET_LM_C_EXPORTS anet_lm_json_container_status_e anet_lm_json_container_create_object(anet_lm_json_container** container);

/**
 * @brief Create a JsonContainer instance as an empty JSON array.
 * @param container A pointer to the newly created anet_lm_json_container.
 * @return anet_lm_json_container_status_e A status code, return OK(0) if successful.
 */
ANET_LM_C_EXPORTS anet_lm_json_container_status_e anet_lm_json_container_create_array(anet_lm_json_container** container);

/**
 * @brief Release the memory allocated by anet_lm_json_container.
 * @param container A pointer to the anet_lm_json_container to free memory.
 */
ANET_LM_C_EXPORTS void anet_lm_json_container_free(anet_lm_json_container* container);

/**
 * @brief Convert JsonContainer to JSON string.
 * @param container A pointer to the anet_lm_json_container instance.
 * @param output A pointer to the pre-allocated output string buffer. It can be set to NULL, in which case the
 * *output_size will provide the needed buffer size. The user should then allocate the required buffer size and call
 * this function again to obtain the entire output.
 * @param output_size A pointer to the size of the output string, including the null terminator. If output is not NULL,
 * *output_size should be greater than or equal to the result string size; otherwise, the function will return
 * OUT_OF_BOUNDS(-3).
 * @return anet_lm_json_container_status_e A status code, return OK(0) if successful.
 */
ANET_LM_C_EXPORTS anet_lm_json_container_status_e anet_lm_json_container_to_json_string(
    const anet_lm_json_container* container,
    char* output,
    size_t* output_size);

/**
 * @brief Create a copy of JsonContainer.
 * @param source A pointer to the source anet_lm_json_container instance.
 * @param target A pointer to store the copied anet_lm_json_container.
 * @return anet_lm_json_container_status_e A status code, return OK(0) if successful.
 */
ANET_LM_C_EXPORTS anet_lm_json_container_status_e anet_lm_json_container_copy(
    const anet_lm_json_container* source,
    anet_lm_json_container** target);
