#ifdef ANET_VISION_NN_USE_CPU_BACKEND

#include "nn/device/cpu/cpu_node_creator.h"

#ifdef ANET_VISION_NN_USE_OPENVINO_BACKEND
#include "nn/device/openvino/openvino_net_node.h"
#else
#include "nn/device/cpu/cpu_net_node.h"
#endif
#include "nn/device/host/host_node_factory.h"

namespace anet::vision::nn {

CpuNodeCreator::CpuNodeCreator(DeviceType device_type) : NodeCreator(device_type) {}

std::unique_ptr<Node> CpuNodeCreator::CreateNode(NodeType type) {
    if (type == NODE_NET) {
#ifdef ANET_VISION_NN_USE_OPENVINO_BACKEND
        return std::make_unique<OpenvinoNetNode>();
#else
        return std::make_unique<CpuNetNode>();
#endif
    }
    return CreateHostNode(type);
}

// Auto-register CPU node creator
NodeCreatorRegister<CpuNodeCreator> g_cpu_node_creator_register(DEVICE_CPU);

}  // namespace anet::vision::nn

#endif  // ANET_VISION_NN_USE_CPU_BACKEND
