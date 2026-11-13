#pragma once

#ifdef ANET_VISION_NN_USE_RKNN_BACKEND

#include "nn/node/node_creator.h"

namespace anet::vision::nn {

class RknnNodeCreator final : public NodeCreator {
public:
    explicit RknnNodeCreator(DeviceType device_type);
    std::unique_ptr<Node> CreateNode(NodeType type) override;
};

}  // namespace anet::vision::nn

#endif  // ANET_VISION_NN_USE_RKNN_BACKEND
