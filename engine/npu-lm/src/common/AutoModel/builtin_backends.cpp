/// \file builtin_backends.cpp
/// \brief The backends this build ships, keyed by model family
/// \note One place knows both the family names from model_list.json and the
///       engine types behind them. Everything else goes through the registry.
/// \note Every family using the shared backend path registers the anet_npu_lm backend.
///       Only families with a corelib engine also register a core backend, and
///       only families with an OGA package an oga-hipep backend, each only when
///       this build has it.
#include "AutoModel/anet_npu_lm_backend.hpp"
#include "AutoModel/model_backend.hpp"
#include "models/gemma/anet_npu_lm/aie2p/gemma_npu.hpp"
#include "models/gemma4_12b/anet_npu_lm/aie2p/gemma4_12b_npu.hpp"
#include "models/gemma4e/anet_npu_lm/aie2p/gemma4e_npu.hpp"
#include "models/gemma4e_dflash/anet_npu_lm/aie2p/gemma4e_dflash.hpp"
#include "models/gemma4e_dflash_flash/anet_npu_lm/aie2p/gemma4e_dflash_flash.hpp"
#include "models/gemma4e_flash/anet_npu_lm/aie2p/gemma4e_flash.hpp"
#include "models/gemma_text/anet_npu_lm/aie2p/gemma_text_npu.hpp"
#include "models/gpt_oss/anet_npu_lm/aie2p/gpt_oss_npu.hpp"
#include "models/hunyuan/anet_npu_lm/aie2p/hunyuan_npu.hpp"
#include "models/hy_mem/anet_npu_lm/aie2p/hy_mem_npu.hpp"
#include "models/lfm2/anet_npu_lm/aie2p/lfm2_npu.hpp"
#include "models/lfm3/anet_npu_lm/aie2p/lfm3_npu.hpp"
#include "models/llama/anet_npu_lm/aie2p/llama_npu.hpp"
#include "models/minicpm_ocr/anet_npu_lm/aie2p/minicpm_ocr_npu.hpp"
#include "models/minicpm_v_4_7/anet_npu_lm/aie2p/minicpm_v_4_7_npu.hpp"
#include "models/minicpm_v_4_7_moe/anet_npu_lm/aie2p/minicpm_v_4_7_moe_npu.hpp"
#include "models/nanbeige/anet_npu_lm/aie2p/nanbeige_npu.hpp"
#include "models/phi4/anet_npu_lm/aie2p/phi4_npu.hpp"
#include "models/qwen2/anet_npu_lm/aie2p/qwen2_npu.hpp"
#include "models/qwen2vl/anet_npu_lm/aie2p/qwen2vl_npu.hpp"
#include "models/qwen3/anet_npu_lm/aie2p/qwen3_npu.hpp"
#include "models/qwen3_5vl/anet_npu_lm/aie2p/qwen3_5vl_npu.hpp"
#include "models/qwen3_6_moe/anet_npu_lm/aie2p/qwen3_6_moe_npu.hpp"
#include "models/qwen3_8mtp/anet_npu_lm/aie2p/qwen3_8mtp_npu.hpp"
#include "models/qwen3_asr/anet_npu_lm/aie2p/qwen3_asr_npu.hpp"
#include "models/qwen3vl/anet_npu_lm/aie2p/qwen3vl_npu.hpp"
#include "models/qwen3vl_flash/anet_npu_lm/aie2p/qwen3vl_flash.hpp"

#if defined(ANET_NPU_LM_ENABLE_CORE)
#include "models/gemma4/core/dev04/gemma4_core_backend.hpp"
#include "models/llama/core/dev04/llama_core_backend.hpp"
#include "models/phi4/core/dev04/phi4_core_backend.hpp"
#include "models/qwen3/core/dev04/qwen3_core_backend.hpp"
#include "models/qwen35/core/dev04/qwen35_core_backend.hpp"
#include "models/qwen36/core/dev04/qwen36_core_backend.hpp"
#include "models/qwen38/core/dev04/qwen38_core_backend.hpp"
#endif
#if defined(ANET_NPU_LM_ENABLE_OGA_HIPEP)
#include "oga/oga_hipep_backend.hpp"
#endif

namespace anet_npu_lm::backend {
namespace {

/// \brief register the anet_npu_lm backend for one family
/// \tparam Engine the concrete engine type
/// \param registry the registry to populate
/// \param family the family name, as in details.family
template <class Engine>
void RegisterAnetNpuLm(BackendRegistry& registry, const char* family) {
    registry.register_backend(family, kAnetNpuLmBackendId,
                              anet_npu_lm_factory<Engine>());
}

}  // namespace

void register_builtin_backends(BackendRegistry& registry) {
    RegisterAnetNpuLm<llama_npu>(registry, "llama3");
    RegisterAnetNpuLm<llama_npu>(registry, "deepseek-r1");
    RegisterAnetNpuLm<qwen3_npu>(registry, "deepseek-r1-0528");
    RegisterAnetNpuLm<qwen2_npu>(registry, "qwen2");
    RegisterAnetNpuLm<qwen2vl_npu>(registry, "qwen2vl");
    RegisterAnetNpuLm<qwen3_npu>(registry, "qwen3");
    RegisterAnetNpuLm<qwen3_npu>(registry, "qwen3-it");
    RegisterAnetNpuLm<qwen3_npu>(registry, "qwen3-tk");
    RegisterAnetNpuLm<qwen3vl_npu>(registry, "qwen3vl");
    RegisterAnetNpuLm<qwen3vl_flash>(registry, "qwen3vl-flash");
    RegisterAnetNpuLm<qwen3_5vl_npu>(registry, "qwen3.5");
    RegisterAnetNpuLm<minicpm_v_4_7_npu>(registry, "minicpm-v-4.7");
    RegisterAnetNpuLm<minicpm_ocr_npu>(registry, "minicpm-ocr");
    RegisterAnetNpuLm<minicpm_v_4_7_moe_npu>(registry, "minicpm-v-4.7-moe");
    RegisterAnetNpuLm<qwen3_6_moe_npu>(registry, "qwen3.6-moe");
    RegisterAnetNpuLm<qwen3_8mtp_npu>(registry, "qwen3.8-mtp");
    RegisterAnetNpuLm<qwen3_8mtp_npu>(registry, "qwen3.8-dflash2");   // the same engine; the draft package turns the DFlash2 drafter on
    RegisterAnetNpuLm<qwen3_asr_npu>(registry, "r2t2");
    RegisterAnetNpuLm<gemma_npu>(registry, "gemma3");
    RegisterAnetNpuLm<gemma_text_npu>(registry, "gemma3-text");
    RegisterAnetNpuLm<gemma4e_npu>(registry, "gemma4e");
    RegisterAnetNpuLm<gemma4e_flash>(registry, "gemma4e-flash");
    RegisterAnetNpuLm<gemma4e_dflash>(registry, "gemma4e-dflash");
    RegisterAnetNpuLm<gemma4e_dflash_flash>(registry, "gemma4e-dflash-flash");
    RegisterAnetNpuLm<gemma4_12b_npu>(registry, "gemma4-12b");
    RegisterAnetNpuLm<hunyuan_npu>(registry, "hunyuan");
    RegisterAnetNpuLm<hy_mem_npu>(registry, "hy-memory");
    RegisterAnetNpuLm<gpt_oss_npu>(registry, "gpt-oss");
    RegisterAnetNpuLm<lfm2_npu>(registry, "lfm2");
    RegisterAnetNpuLm<lfm2_npu>(registry, "lfm2.5-tk");
    RegisterAnetNpuLm<lfm3_npu>(registry, "lfm3");
    RegisterAnetNpuLm<nanbeige_npu>(registry, "nanbeige");
    RegisterAnetNpuLm<phi4_npu>(registry, "phi4");

#if defined(ANET_NPU_LM_ENABLE_CORE)
    registry.register_backend("gemma4e", anet_npu_lm::backend::kCoreBackendId,
                              anet_npu_lm::gemma4::core_factory(),
                              anet_npu_lm::gemma4::core_traits());
    registry.register_backend("phi4", anet_npu_lm::backend::kCoreBackendId,
                              anet_npu_lm::phi4::core_factory(),
                              anet_npu_lm::phi4::core_traits());
    registry.register_backend("qwen3", anet_npu_lm::backend::kCoreBackendId,
                              anet_npu_lm::qwen3::core_factory(),
                              anet_npu_lm::qwen3::core_traits());
    registry.register_backend("qwen3.5", anet_npu_lm::backend::kCoreBackendId,
                              anet_npu_lm::qwen35::core_factory(),
                              anet_npu_lm::qwen35::core_traits());
    registry.register_backend("qwen3.6-moe", anet_npu_lm::backend::kCoreBackendId,
                              anet_npu_lm::qwen36::core_factory(),
                              anet_npu_lm::qwen36::core_traits());
    registry.register_backend("qwen3.8-mtp", anet_npu_lm::backend::kCoreBackendId,
                              anet_npu_lm::qwen38::core_factory(),
                              anet_npu_lm::qwen38::core_traits());
    registry.register_backend("llama3", anet_npu_lm::backend::kCoreBackendId,
                              anet_npu_lm::llama::core_factory(),
                              anet_npu_lm::llama::core_traits());
#endif
#if defined(ANET_NPU_LM_ENABLE_OGA_HIPEP)
    registry.register_backend("qwen3.5", anet_npu_lm::backend::kOgaHipepBackendId,
                              anet_npu_lm::oga::hipep_factory(),
                              anet_npu_lm::oga::hipep_traits());
    registry.register_backend("qwen2", anet_npu_lm::backend::kOgaHipepBackendId,
                              anet_npu_lm::oga::hipep_factory(),
                              anet_npu_lm::oga::hipep_traits());
    registry.register_backend("gemma3", anet_npu_lm::backend::kOgaHipepBackendId,
                              anet_npu_lm::oga::hipep_factory(),
                              anet_npu_lm::oga::hipep_traits());
    registry.register_backend("gemma4e", anet_npu_lm::backend::kOgaHipepBackendId,
                              anet_npu_lm::oga::hipep_factory(),
                              anet_npu_lm::oga::hipep_traits());
    // The Gemma 4 12B GPU package (gemma4-it-oga-hipep:12b) runs on the 12B's
    // own frontend, as gemma4-it:12b does on the NPU.
    registry.register_backend("gemma4-12b", anet_npu_lm::backend::kOgaHipepBackendId,
                              anet_npu_lm::oga::hipep_factory(),
                              anet_npu_lm::oga::hipep_traits());
    registry.register_backend("gpt-oss", anet_npu_lm::backend::kOgaHipepBackendId,
                              anet_npu_lm::oga::hipep_factory(),
                              anet_npu_lm::oga::hipep_traits());
    // Text models with no NPU engine: their packages run only here.
    registry.register_backend("laguna", anet_npu_lm::backend::kOgaHipepBackendId,
                              anet_npu_lm::oga::hipep_factory(),
                              anet_npu_lm::oga::hipep_traits());
    registry.register_backend("nemotron-h", anet_npu_lm::backend::kOgaHipepBackendId,
                              anet_npu_lm::oga::hipep_factory(),
                              anet_npu_lm::oga::hipep_traits());
#endif
}

}  // namespace anet_npu_lm::backend
