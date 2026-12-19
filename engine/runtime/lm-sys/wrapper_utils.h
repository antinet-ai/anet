#pragma once

#include <stdbool.h>
#include <stddef.h>

typedef enum lm_ext_status {
    LM_EXT_STATUS_OK = 0,
    LM_EXT_STATUS_INVALID_ARGUMENT = -1,
    LM_EXT_STATUS_ALLOCATION_FAILED = -2,
    LM_EXT_STATUS_EXCEPTION = -3
} lm_ext_status;

#ifdef __cplusplus

#include <cstdlib>
#include <cstring>
#include <string>

static inline char * lm_ext_dup_string(const std::string & value) {
    char * buffer = static_cast<char *>(std::malloc(value.size() + 1));
    if (!buffer) {
        return nullptr;
    }
    std::memcpy(buffer, value.data(), value.size());
    buffer[value.size()] = '\0';
    return buffer;
}

#endif
