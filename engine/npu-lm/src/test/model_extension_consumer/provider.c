#define ANET_NPU_LM_MODEL_EXTENSION_IMPLEMENTATION
#include "AutoModel/model_extension.h"

static int Register(
    const anet_npu_lm_model_extension_registrar_v1* registrar,
    const anet_npu_lm_error_sink_v1* error) {
    (void)registrar;
    (void)error;
    return ANET_NPU_LM_MODEL_EXTENSION_STATUS_UNSUPPORTED;
}

static const anet_npu_lm_model_extension_v1 kExtension = {
    sizeof(anet_npu_lm_model_extension_v1),
    ANET_NPU_LM_MODEL_EXTENSION_ABI_V1,
#if defined(ANET_NPU_LM_USE_HRX)
    ANET_NPU_LM_MODEL_EXTENSION_NPU_RUNTIME_HRX,
#else
    ANET_NPU_LM_MODEL_EXTENSION_NPU_RUNTIME_XRT,
#endif
    "installed-package-contract-test",
    "1.0.0",
    Register,
};

ANET_NPU_LM_MODEL_EXTENSION_EXPORT
const anet_npu_lm_model_extension_v1* anet_npu_lm_model_extension_query_v1(void) {
    return &kExtension;
}
