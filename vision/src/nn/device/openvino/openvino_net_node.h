#pragma once

#ifdef ANET_VISION_NN_USE_OPENVINO_BACKEND

#include <memory>
#include <string>
#include <vector>

#include "nn/node/net_node.h"
#include "openvino/openvino.hpp"

namespace anet::vision::nn {

/// The x86-64 CPU build's network node on OpenVINO (specs/0037): the same
/// ONNX models, inputs and outputs as the ONNX Runtime node, compiled for the
/// device the site chose. Blobs stay in host memory (DEVICE_NAIVE).
class OpenvinoNetNode : public NetNode {
public:
    OpenvinoNetNode();
    ~OpenvinoNetNode() override;

    OpenvinoNetNode(const OpenvinoNetNode&)            = delete;
    OpenvinoNetNode& operator=(const OpenvinoNetNode&) = delete;

    DeviceType GetTopBlobDeviceType() override;
    Status InferTopShapes() override;
    Status LoadWeight(const char* data, size_t size) override;
    size_t GetBottomCount() override;
    size_t GetTopCount() override;

    Status Forward(std::vector<std::shared_ptr<Blob>>& bottom_blobs,
                   std::vector<std::shared_ptr<Blob>>& top_blobs) override;

    /// The OpenVINO device name for the hello's choice (`cpu`, `gpu`, `npu`).
    static std::string DeviceName(const std::string& choice);
    /// The threads the worker's cgroup allows: its CPU quota over its period,
    /// rounded up, or the machine's cores where no quota is set.
    static int CpuAllowance();
    /// The compiled model's thread count, for the check of OVN-4.
    int CompiledThreads() const;

private:
    Status Compile();

    ov::Core core_;
    std::shared_ptr<ov::Model> model_;
    ov::CompiledModel compiled_;
    ov::InferRequest request_;
    bool compiled_ready_{false};
    std::string device_;

    std::vector<std::string> input_names_;
    std::vector<std::string> output_names_;
};

}  // namespace anet::vision::nn

#endif  // ANET_VISION_NN_USE_OPENVINO_BACKEND
