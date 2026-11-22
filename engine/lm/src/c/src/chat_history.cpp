// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "anet_lm/c/chat_history.h"
#include "anet_lm/c/json_container.h"

#include "anet_lm/chat_history.hpp"
#include "anet_lm/json_container.hpp"
#include "openvino/core/except.hpp"
#include "types_c.h"
#include <cstring>
#include <string>
#include <memory>

anet_lm_chat_history_status_e anet_lm_chat_history_create(anet_lm_chat_history** history) {
    if (!history) {
        return ANET_LM_CHAT_HISTORY_INVALID_PARAM;
    }
    try {
        std::unique_ptr<anet_lm_chat_history> _history = std::make_unique<anet_lm_chat_history>();
        _history->object = std::make_shared<ov::anet_lm::ChatHistory>();
        *history = _history.release();
    } catch (...) {
        return ANET_LM_CHAT_HISTORY_ERROR;
    }
    return ANET_LM_CHAT_HISTORY_OK;
}

anet_lm_chat_history_status_e anet_lm_chat_history_create_from_json_container(
    anet_lm_chat_history** history,
    const anet_lm_json_container* messages
) {
    if (!messages || !(messages->object) || !history) {
        return ANET_LM_CHAT_HISTORY_INVALID_PARAM;
    }
    try {
        if (!messages->object->is_array()) {
            return ANET_LM_CHAT_HISTORY_INVALID_JSON;
        }
        std::unique_ptr<anet_lm_chat_history> _history = std::make_unique<anet_lm_chat_history>();
        _history->object = std::make_shared<ov::anet_lm::ChatHistory>(*(messages->object));
        *history = _history.release();
    } catch (...) {
        return ANET_LM_CHAT_HISTORY_ERROR;
    }
    return ANET_LM_CHAT_HISTORY_OK;
}

void anet_lm_chat_history_free(anet_lm_chat_history* history) {
    if (history) {
        delete history;
    }
}

anet_lm_chat_history_status_e anet_lm_chat_history_push_back(
    anet_lm_chat_history* history,
    const anet_lm_json_container* message) {
    if (!history || !(history->object) || !message || !(message->object)) {
        return ANET_LM_CHAT_HISTORY_INVALID_PARAM;
    }
    try {
        if (!message->object->is_object()) {
            return ANET_LM_CHAT_HISTORY_INVALID_JSON;
        }
        history->object->push_back(*(message->object));
    } catch (...) {
        return ANET_LM_CHAT_HISTORY_ERROR;
    }
    return ANET_LM_CHAT_HISTORY_OK;
}

anet_lm_chat_history_status_e anet_lm_chat_history_pop_back(anet_lm_chat_history* history) {
    if (!history || !(history->object)) {
        return ANET_LM_CHAT_HISTORY_INVALID_PARAM;
    }
    try {
        if (history->object->empty()) {
            return ANET_LM_CHAT_HISTORY_EMPTY;
        }
        history->object->pop_back();
    } catch (...) {
        return ANET_LM_CHAT_HISTORY_ERROR;
    }
    return ANET_LM_CHAT_HISTORY_OK;
}

anet_lm_chat_history_status_e anet_lm_chat_history_get_messages(
    const anet_lm_chat_history* history,
    anet_lm_json_container** messages) {
    if (!history || !(history->object) || !messages) {
        return ANET_LM_CHAT_HISTORY_INVALID_PARAM;
    }
    try {
        const ov::anet_lm::JsonContainer& messages_ref = history->object->get_messages();
        std::unique_ptr<anet_lm_json_container> _messages = std::make_unique<anet_lm_json_container>();
        _messages->object = std::make_shared<ov::anet_lm::JsonContainer>(messages_ref.share());
        *messages = _messages.release();
    } catch (...) {
        return ANET_LM_CHAT_HISTORY_ERROR;
    }
    return ANET_LM_CHAT_HISTORY_OK;
}

anet_lm_chat_history_status_e anet_lm_chat_history_get_message(
    const anet_lm_chat_history* history,
    size_t index,
    anet_lm_json_container** message) {
    if (!history || !(history->object) || !message) {
        return ANET_LM_CHAT_HISTORY_INVALID_PARAM;
    }
    try {
        if (index >= history->object->size()) {
            return ANET_LM_CHAT_HISTORY_OUT_OF_BOUNDS;
        }
        ov::anet_lm::JsonContainer message_value = (*history->object)[index];
        std::unique_ptr<anet_lm_json_container> _message = std::make_unique<anet_lm_json_container>();
        _message->object = std::make_shared<ov::anet_lm::JsonContainer>(std::move(message_value));
        *message = _message.release();
    } catch (...) {
        return ANET_LM_CHAT_HISTORY_ERROR;
    }
    return ANET_LM_CHAT_HISTORY_OK;
}

anet_lm_chat_history_status_e anet_lm_chat_history_get_first(
    const anet_lm_chat_history* history,
    anet_lm_json_container** message) {
    if (!history || !(history->object) || !message) {
        return ANET_LM_CHAT_HISTORY_INVALID_PARAM;
    }
    try {
        if (history->object->empty()) {
            return ANET_LM_CHAT_HISTORY_EMPTY;
        }
        ov::anet_lm::JsonContainer message_value = history->object->first();
        std::unique_ptr<anet_lm_json_container> _message = std::make_unique<anet_lm_json_container>();
        _message->object = std::make_shared<ov::anet_lm::JsonContainer>(std::move(message_value));
        *message = _message.release();
    } catch (...) {
        return ANET_LM_CHAT_HISTORY_ERROR;
    }
    return ANET_LM_CHAT_HISTORY_OK;
}

anet_lm_chat_history_status_e anet_lm_chat_history_get_last(
    const anet_lm_chat_history* history,
    anet_lm_json_container** message) {
    if (!history || !(history->object) || !message) {
        return ANET_LM_CHAT_HISTORY_INVALID_PARAM;
    }
    try {
        if (history->object->empty()) {
            return ANET_LM_CHAT_HISTORY_EMPTY;
        }
        ov::anet_lm::JsonContainer message_value = history->object->last();
        std::unique_ptr<anet_lm_json_container> _message = std::make_unique<anet_lm_json_container>();
        _message->object = std::make_shared<ov::anet_lm::JsonContainer>(std::move(message_value));
        *message = _message.release();
    } catch (...) {
        return ANET_LM_CHAT_HISTORY_ERROR;
    }
    return ANET_LM_CHAT_HISTORY_OK;
}

anet_lm_chat_history_status_e anet_lm_chat_history_clear(anet_lm_chat_history* history) {
    if (!history || !(history->object)) {
        return ANET_LM_CHAT_HISTORY_INVALID_PARAM;
    }
    try {
        history->object->clear();
    } catch (...) {
        return ANET_LM_CHAT_HISTORY_ERROR;
    }
    return ANET_LM_CHAT_HISTORY_OK;
}

anet_lm_chat_history_status_e anet_lm_chat_history_size(
    const anet_lm_chat_history* history,
    size_t* size) {
    if (!history || !(history->object) || !size) {
        return ANET_LM_CHAT_HISTORY_INVALID_PARAM;
    }
    try {
        *size = history->object->size();
    } catch (...) {
        return ANET_LM_CHAT_HISTORY_ERROR;
    }
    return ANET_LM_CHAT_HISTORY_OK;
}

anet_lm_chat_history_status_e anet_lm_chat_history_empty(
    const anet_lm_chat_history* history,
    int* empty) {
    if (!history || !(history->object) || !empty) {
        return ANET_LM_CHAT_HISTORY_INVALID_PARAM;
    }
    try {
        *empty = history->object->empty() ? 1 : 0;
    } catch (...) {
        return ANET_LM_CHAT_HISTORY_ERROR;
    }
    return ANET_LM_CHAT_HISTORY_OK;
}

anet_lm_chat_history_status_e anet_lm_chat_history_set_tools(
    anet_lm_chat_history* history,
    const anet_lm_json_container* tools) {
    if (!history || !(history->object) || !tools || !(tools->object)) {
        return ANET_LM_CHAT_HISTORY_INVALID_PARAM;
    }
    try {
        if (!tools->object->is_array()) {
            return ANET_LM_CHAT_HISTORY_INVALID_JSON;
        }
        history->object->set_tools(*(tools->object));
    } catch (...) {
        return ANET_LM_CHAT_HISTORY_ERROR;
    }
    return ANET_LM_CHAT_HISTORY_OK;
}

anet_lm_chat_history_status_e anet_lm_chat_history_get_tools(
    const anet_lm_chat_history* history,
    anet_lm_json_container** tools) {
    if (!history || !(history->object) || !tools) {
        return ANET_LM_CHAT_HISTORY_INVALID_PARAM;
    }
    try {
        const ov::anet_lm::JsonContainer& tools_ref = history->object->get_tools();
        std::unique_ptr<anet_lm_json_container> _tools = std::make_unique<anet_lm_json_container>();
        _tools->object = std::make_shared<ov::anet_lm::JsonContainer>(tools_ref.share());
        *tools = _tools.release();
    } catch (...) {
        return ANET_LM_CHAT_HISTORY_ERROR;
    }
    return ANET_LM_CHAT_HISTORY_OK;
}

anet_lm_chat_history_status_e anet_lm_chat_history_set_extra_context(
    anet_lm_chat_history* history,
    const anet_lm_json_container* extra_context) {
    if (!history || !(history->object) || !extra_context || !(extra_context->object)) {
        return ANET_LM_CHAT_HISTORY_INVALID_PARAM;
    }
    try {
        if (!extra_context->object->is_object()) {
            return ANET_LM_CHAT_HISTORY_INVALID_JSON;
        }
        history->object->set_extra_context(*(extra_context->object));
    } catch (...) {
        return ANET_LM_CHAT_HISTORY_ERROR;
    }
    return ANET_LM_CHAT_HISTORY_OK;
}

anet_lm_chat_history_status_e anet_lm_chat_history_get_extra_context(
    const anet_lm_chat_history* history,
    anet_lm_json_container** extra_context) {
    if (!history || !(history->object) || !extra_context) {
        return ANET_LM_CHAT_HISTORY_INVALID_PARAM;
    }
    try {
        const ov::anet_lm::JsonContainer& extra_context_ref = history->object->get_extra_context();
        std::unique_ptr<anet_lm_json_container> _extra_context = std::make_unique<anet_lm_json_container>();
        _extra_context->object = std::make_shared<ov::anet_lm::JsonContainer>(extra_context_ref.share());
        *extra_context = _extra_context.release();
    } catch (...) {
        return ANET_LM_CHAT_HISTORY_ERROR;
    }
    return ANET_LM_CHAT_HISTORY_OK;
}
