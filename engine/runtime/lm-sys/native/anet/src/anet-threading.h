#pragma once

#include "anet.h"

#ifdef __cplusplus
extern "C" {
#endif

ANET_API void anet_critical_section_start(void);
ANET_API void anet_critical_section_end(void);

#ifdef __cplusplus
}
#endif
