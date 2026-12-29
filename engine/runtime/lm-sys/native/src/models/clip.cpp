#include "models.h"

// Stub to allow lm-quantize to open mmproj GGUFs

[[noreturn]]
void lm_model_clip::load_arch_hparams(lm_model_loader &) {
    ANET_ABORT("CLIP is a quant-only stub; load_arch_hparams should not be called");
}

[[noreturn]]
void lm_model_clip::load_arch_tensors(lm_model_loader &) {
    ANET_ABORT("CLIP is a quant-only stub; load_arch_tensors should not be called");
}

[[noreturn]]
std::unique_ptr<llm_graph_context> lm_model_clip::build_arch_graph(const llm_graph_params &) const {
    ANET_ABORT("CLIP has no inference graph via lm_model dispatch; runtime lives in tools/mtmd");
}
