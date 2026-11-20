#ifdef ANET_VISION_NN_USE_OPENVINO_BACKEND

#include <cmath>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "catch_amalgamated.hpp"
#include "nn/core/blob.h"
#include "nn/core/shared_resource.h"
#include "nn/device/openvino/openvino_net_node.h"

namespace nn = anet::vision::nn;

namespace {
std::string ReadModel(const std::string& relative) {
    std::ifstream input(std::string(ANET_VISION_SOURCE_DIR) + "/" + relative, std::ios::binary);
    REQUIRE(input);
    return {std::istreambuf_iterator<char>(input), {}};
}
// The node's planned output shapes, which the pipeline reads through Node.
struct InspectedNode : nn::OpenvinoNetNode {
    using nn::OpenvinoNetNode::top_blob_shapes;
};
}  // namespace

TEST_CASE("An x86 detector runs on OpenVINO's CPU device within the worker's allowance", "[openvino]") {
    const auto model =
        ReadModel("data/resource/visionboxresource_x86/models/prod_X86_9275710_YOLOV8_V1.0.0/model.onnx");
    nn::SharedResource resources;
    resources.net_input_w = 640;
    resources.net_input_h = 640;
    InspectedNode node;
    node.SetSharedResource(&resources);
    REQUIRE(static_cast<int>(node.LoadWeight(model.data(), model.size())) == nn::ANET_VISION_NN_OK);
    REQUIRE(static_cast<int>(node.InferTopShapes()) == nn::ANET_VISION_NN_OK);
    CHECK(node.CompiledThreads() == nn::OpenvinoNetNode::CpuAllowance());
    REQUIRE(node.GetBottomCount() == 1);
    REQUIRE_FALSE(node.top_blob_shapes.empty());

    nn::BlobDesc input_desc;
    input_desc.dims = {1, 3, 640, 640};
    auto input      = std::make_shared<nn::Blob>(input_desc, true);
    auto* pixels    = static_cast<float*>(input->GetHandle().base);
    for (size_t index = 0; index < 3u * 640u * 640u; ++index)
        pixels[index] = static_cast<float>(index % 255) / 255.0f;
    std::vector<std::shared_ptr<nn::Blob>> bottoms{input};
    std::vector<std::shared_ptr<nn::Blob>> tops;
    for (size_t index = 0; index < node.GetTopCount(); ++index)
        tops.push_back(std::make_shared<nn::Blob>(nn::BlobDesc{}));
    REQUIRE(static_cast<int>(node.Forward(bottoms, tops)) == nn::ANET_VISION_NN_OK);

    const auto dims = tops[0]->GetBlobDesc().dims;
    CHECK(dims == node.top_blob_shapes[0]);
    size_t count = 1;
    for (auto dimension : dims)
        count *= static_cast<size_t>(dimension);
    REQUIRE(count > 0);
    const auto* scores = static_cast<const float*>(tops[0]->GetHandle().base);
    for (size_t index = 0; index < count; ++index)
        REQUIRE(std::isfinite(scores[index]));
}

TEST_CASE("A model OpenVINO cannot read fails its load with OpenVINO's reason", "[openvino]") {
    nn::OpenvinoNetNode node;
    const std::string corrupt = "not an onnx model";
    auto status               = node.LoadWeight(corrupt.data(), corrupt.size());
    CHECK(static_cast<int>(status) != nn::ANET_VISION_NN_OK);
    CHECK(status.description().find("OpenVINO could not read the model") != std::string::npos);
}

TEST_CASE("The site's device choice maps to OpenVINO's device names", "[openvino]") {
    CHECK(nn::OpenvinoNetNode::DeviceName("cpu") == "CPU");
    CHECK(nn::OpenvinoNetNode::DeviceName("gpu") == "GPU");
    CHECK(nn::OpenvinoNetNode::DeviceName("npu") == "NPU");
    CHECK_THROWS(nn::OpenvinoNetNode::DeviceName("auto"));
    CHECK(nn::OpenvinoNetNode::CpuAllowance() >= 1);
}

#endif  // ANET_VISION_NN_USE_OPENVINO_BACKEND
