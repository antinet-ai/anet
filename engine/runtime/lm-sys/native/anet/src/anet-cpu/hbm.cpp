#ifdef ANET_USE_CPU_HBM

#include "anet-backend.h"
#include "anet-backend-impl.h"
#include "anet-cpu.h"
#include "anet-impl.h"

#include "hbm.h"

// buffer type HBM

#include <hbwmalloc.h>

static const char * anet_backend_cpu_hbm_buffer_type_get_name(anet_backend_buffer_type_t buft) {
    return "CPU_HBM";

    ANET_UNUSED(buft);
}

static void anet_backend_cpu_hbm_buffer_free_buffer(anet_backend_buffer_t buffer) {
    hbw_free(buffer->context);
}

static anet_backend_buffer_t anet_backend_cpu_hbm_buffer_type_alloc_buffer(anet_backend_buffer_type_t buft,
                                                                           size_t                     size) {
    void * ptr;
    int    result = hbw_posix_memalign(&ptr, anet_backend_cpu_buffer_type_get_alignment(buft), size);
    if (result != 0) {
        ANET_LOG_ERROR("failed to allocate HBM buffer of size %zu\n", size);
        return NULL;
    }

    anet_backend_buffer_t buffer = anet_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft                 = buft;
    buffer->iface.free_buffer    = anet_backend_cpu_hbm_buffer_free_buffer;

    return buffer;
}

anet_backend_buffer_type_t anet_backend_cpu_hbm_buffer_type(void) {
    static struct anet_backend_buffer_type anet_backend_cpu_buffer_type_hbm = {
        /* .iface    = */ {
                           /* .get_name             = */ anet_backend_cpu_hbm_buffer_type_get_name,
                           /* .alloc_buffer         = */ anet_backend_cpu_hbm_buffer_type_alloc_buffer,
                           /* .alloc_buffer_n       = */ nullptr,
                           /* .get_alignment        = */ anet_backend_cpu_buffer_type_get_alignment,
                           /* .get_max_size         = */ nullptr,  // defaults to SIZE_MAX
                           /* .get_alloc_size       = */ nullptr,  // defaults to anet_nbytes
                           /* .get_alloc_size_n     = */ NULL,
                           /* .is_host              = */ anet_backend_cpu_buffer_type_is_host,
                           },
        /* .context  = */ nullptr,
    };

    return &anet_backend_cpu_buffer_type_hbm;
}
#endif
