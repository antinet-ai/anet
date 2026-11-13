#pragma once

#include "nn/node/node_creator.h"

namespace anet::vision::nn {

class SophonNodeCreator : public NodeCreator {
public:
    explicit SophonNodeCreator(DeviceType);

    virtual ~SophonNodeCreator();

    virtual std::unique_ptr<Node> CreateNode(NodeType type) override;
};

}  // namespace anet::vision::nn
