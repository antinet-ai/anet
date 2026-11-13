#ifdef ANET_VISION_NN_USE_CPU_BACKEND

#include "service/system/impl/AcceleratorMetricsProvider.h"

namespace anet::vision::service::detail {
namespace {

    class CpuAcceleratorMetricsProvider final : public AcceleratorMetricsProvider {
    public:
        anet::vision::MsgGpuInfo QueryUtilization() override {
            anet::vision::MsgGpuInfo result;
            result.memoryDomain = "none";
            return result;
        }

        int64_t QueryAvailableMemoryMB() override {
            return 0;
        }
    };

}  // namespace

std::unique_ptr<AcceleratorMetricsProvider> CreateAcceleratorMetricsProvider() {
    return std::make_unique<CpuAcceleratorMetricsProvider>();
}

}  // namespace anet::vision::service::detail

#endif  // ANET_VISION_NN_USE_CPU_BACKEND
