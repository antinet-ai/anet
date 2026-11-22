// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "anet_lm/c/llm_pipeline.h"
#include "anet_lm/c/chat_history.h"
#include "anet_lm/c/json_container.h"
#include "json_utils.h"

#define MAX_PROMPT_LENGTH 1024
#define MAX_JSON_LENGTH 4096

// Worst-case escape: each char → \uXXXX (6 bytes) + null terminator
#define MAX_ESCAPED_PROMPT_LENGTH (MAX_PROMPT_LENGTH * 6 + 1)

// JSON template: {"role": "user", "content": ""} ≈ 32 bytes
#define MAX_MESSAGE_JSON_LENGTH (MAX_ESCAPED_PROMPT_LENGTH + 32 + 1)

// Worst-case escaped output: MAX_JSON_LENGTH * 6 + null terminator
#define MAX_ESCAPED_OUTPUT_LENGTH ((MAX_JSON_LENGTH - 1) * 6 + 1)

// JSON template: {"role": "assistant", "content": ""} ≈ 35 bytes
#define MAX_ASSISTANT_MESSAGE_JSON_LENGTH (MAX_ESCAPED_OUTPUT_LENGTH + 35 + 1)

#define CHECK_STATUS(return_status)                                                      \
    if (return_status != OK) {                                                           \
        fprintf(stderr, "[ERROR] return status %d, line %d\n", return_status, __LINE__); \
        goto err;                                                                        \
    }

#define CHECK_CHAT_HISTORY_STATUS(return_status)                                                      \
    if (return_status != ANET_LM_CHAT_HISTORY_OK) {                                                  \
        fprintf(stderr, "[ERROR] chat history status %d, line %d\n", return_status, __LINE__);         \
        goto err;                                                                                      \
    }

#define CHECK_JSON_CONTAINER_STATUS(return_status)                                                     \
    if (return_status != ANET_LM_JSON_CONTAINER_OK) {                                                 \
        fprintf(stderr, "[ERROR] json container status %d, line %d\n", return_status, __LINE__);        \
        goto err;                                                                                      \
    }

anet_lm_streaming_status_e print_callback(const char* str, void* args) {
    if (str) {
        // If args is not null, it needs to be cast to its actual type.
        fprintf(stdout, "%s", str);
        fflush(stdout);
        return ANET_LM_STREAMING_STATUS_RUNNING;
    } else {
        printf("Callback executed with NULL message!\n");
        return ANET_LM_STREAMING_STATUS_STOP;
    }
}

int main(int argc, char* argv[]) {
    if (argc < 2 || argc > 3) {
        fprintf(stderr, "Usage: %s <MODEL_DIR> [DEVICE]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const char* models_path = argv[1];
    const char* device = (argc == 3) ? argv[2] : "CPU";  // GPU, NPU can be used as well

    anet_lm_generation_config* config = NULL;
    anet_lm_llm_pipeline* pipeline = NULL;
    anet_lm_chat_history* chat_history = NULL;
    anet_lm_decoded_results* results = NULL;
    anet_lm_json_container* message_container = NULL;
    anet_lm_json_container* assistant_message_container = NULL;
    streamer_callback streamer = {
        .callback_func = print_callback,
        .args = NULL
    };
    char prompt[MAX_PROMPT_LENGTH];
    char message_json[MAX_MESSAGE_JSON_LENGTH];
    char output_buffer[MAX_JSON_LENGTH];
    size_t output_size = 0;
    char assistant_message_json[MAX_ASSISTANT_MESSAGE_JSON_LENGTH];
    char escaped_prompt[MAX_ESCAPED_PROMPT_LENGTH];
    char escaped_output[MAX_ESCAPED_OUTPUT_LENGTH];

    CHECK_STATUS(anet_lm_llm_pipeline_create(models_path, device, 0, &pipeline));
    CHECK_STATUS(anet_lm_generation_config_create(&config));
    CHECK_STATUS(anet_lm_generation_config_set_max_new_tokens(config, 100));

    CHECK_CHAT_HISTORY_STATUS(anet_lm_chat_history_create(&chat_history));

    printf("question:\n");
    while (fgets(prompt, MAX_PROMPT_LENGTH, stdin)) {
        // Remove newline character
        prompt[strcspn(prompt, "\n")] = 0;
        
        // Skip empty lines
        if (strlen(prompt) == 0) {
            printf("question:\n");
            continue;
        }

        if (json_escape_string(prompt, escaped_prompt, sizeof(escaped_prompt)) != 0) {
            fprintf(stderr, "[ERROR] Failed to escape prompt: buffer too small\n");
            continue;
        }
        
        int message_json_len = snprintf(message_json, sizeof(message_json), 
                 "{\"role\": \"user\", \"content\": \"%s\"}", escaped_prompt);
        if (message_json_len < 0 || (size_t)message_json_len >= sizeof(message_json)) {
            fprintf(stderr, "[ERROR] Message JSON truncated: buffer too small (needed %d bytes)\n", message_json_len);
            continue;
        }
        
        if (message_container) {
            anet_lm_json_container_free(message_container);
            message_container = NULL;
        }
        CHECK_JSON_CONTAINER_STATUS(anet_lm_json_container_create_from_json_string(
            &message_container, message_json));
        
        // Push message using JsonContainer
        CHECK_CHAT_HISTORY_STATUS(anet_lm_chat_history_push_back(chat_history, message_container));

        results = NULL;
        CHECK_STATUS(anet_lm_llm_pipeline_generate_with_history(pipeline,
                                                                  chat_history,
                                                                  config,
                                                                  &streamer,
                                                                  &results));

        if (results) {
            output_size = sizeof(output_buffer);
            CHECK_STATUS(anet_lm_decoded_results_get_string(results, output_buffer, &output_size));
            
            if (json_escape_string(output_buffer, escaped_output, sizeof(escaped_output)) != 0) {
                fprintf(stderr, "[ERROR] Failed to escape output: buffer too small\n");
                anet_lm_decoded_results_free(results);
                results = NULL;
                continue;
            }
            
            int assistant_message_json_len = snprintf(assistant_message_json, sizeof(assistant_message_json),
                     "{\"role\": \"assistant\", \"content\": \"%s\"}", escaped_output);
            if (assistant_message_json_len < 0 || (size_t)assistant_message_json_len >= sizeof(assistant_message_json)) {
                fprintf(stderr, "[ERROR] Assistant message JSON truncated: buffer too small (needed %d bytes)\n", assistant_message_json_len);
                anet_lm_decoded_results_free(results);
                results = NULL;
                continue;
            }
            
            if (assistant_message_container) {
                anet_lm_json_container_free(assistant_message_container);
                assistant_message_container = NULL;
            }
            CHECK_JSON_CONTAINER_STATUS(anet_lm_json_container_create_from_json_string(
                &assistant_message_container, assistant_message_json));
            
            // Push message using JsonContainer
            CHECK_CHAT_HISTORY_STATUS(anet_lm_chat_history_push_back(chat_history, assistant_message_container));
            
            anet_lm_decoded_results_free(results);
            results = NULL;
        }

        printf("\n----------\nquestion:\n");
    }

err:
    if (results)
        anet_lm_decoded_results_free(results);
    if (message_container)
        anet_lm_json_container_free(message_container);
    if (assistant_message_container)
        anet_lm_json_container_free(assistant_message_container);
    if (chat_history)
        anet_lm_chat_history_free(chat_history);
    if (pipeline)
        anet_lm_llm_pipeline_free(pipeline);
    if (config)
        anet_lm_generation_config_free(config);

    return EXIT_SUCCESS;
}
