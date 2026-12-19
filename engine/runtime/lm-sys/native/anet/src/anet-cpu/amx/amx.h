#include "anet-backend.h"
#include "anet-cpu-impl.h"

// ANET internal header

#if defined(__AMX_INT8__) && defined(__AVX512VNNI__)
anet_backend_buffer_type_t anet_backend_amx_buffer_type(void);
#endif
