/// \file backends.cpp
/// \brief registers the one engine this harness drives
/// \note builtin_backends.cpp names every engine and so links every prebuilt
///       library; test_hunyuan and bench_prefill both link this instead.
#include "AutoModel/modeling_hunyuan.hpp"
#include "AutoModel/anet_npu_lm_backend.hpp"
#include "models/hunyuan/anet_npu_lm/aie2p/hunyuan_npu.hpp"

namespace anet_npu_lm::backend {
void register_builtin_backends(BackendRegistry& registry) {
    registry.register_backend("hunyuan", kAnetNpuLmBackendId, anet_npu_lm_factory<hunyuan_npu>());
}
}  // namespace anet_npu_lm::backend
