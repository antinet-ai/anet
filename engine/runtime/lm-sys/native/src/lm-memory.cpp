#include "lm-memory.h"

lm_memory_status lm_memory_status_combine(lm_memory_status s0, lm_memory_status s1) {
    bool has_update = false;

    switch (s0) {
        case LM_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LM_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LM_MEMORY_STATUS_FAILED_PREPARE:
        case LM_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s0;
            }
    }

    switch (s1) {
        case LM_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LM_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LM_MEMORY_STATUS_FAILED_PREPARE:
        case LM_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s1;
            }
    }

    // if either status has an update, then the combined status has an update
    return has_update ? LM_MEMORY_STATUS_SUCCESS : LM_MEMORY_STATUS_NO_UPDATE;
}

bool lm_memory_status_is_fail(lm_memory_status status) {
    switch (status) {
        case LM_MEMORY_STATUS_SUCCESS:
        case LM_MEMORY_STATUS_NO_UPDATE:
            {
                return false;
            }
        case LM_MEMORY_STATUS_FAILED_PREPARE:
        case LM_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return true;
            }
    }

    return false;
}
