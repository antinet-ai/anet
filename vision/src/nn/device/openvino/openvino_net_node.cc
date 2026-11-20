#ifdef ANET_VISION_NN_USE_OPENVINO_BACKEND

#include "nn/device/openvino/openvino_net_node.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <thread>

#include "nn/node/node_type_utils.h"
#include "nn/utils/data_type_utils.h"
#include "util/Listeners.h"
#include "util/Log.h"

namespace anet::vision::nn {
namespace {
    size_t CountElements(const DimsVector& dims) {
        if (dims.empty())
            return 0;
        size_t count = 1;
        for (auto dim : dims) {
            if (dim <= 0)
                return 0;
            count *= static_cast<size_t>(dim);
        }
        return count;
    }

    // The element types the pipeline's blobs carry; anything else is refused
    // rather than copied with the wrong width.
    bool BlobType(ov::element::Type type, DataType& data_type) {
        if (type == ov::element::f32 || type == ov::element::f16 || type == ov::element::bf16)
            data_type = DATA_TYPE_FLOAT;
        else if (type == ov::element::i32)
            data_type = DATA_TYPE_INT32;
        else if (type == ov::element::i8)
            data_type = DATA_TYPE_INT8;
        else if (type == ov::element::u8)
            data_type = DATA_TYPE_UINT8;
        else
            return false;
        return true;
    }

    std::string FirstLine(const std::string& path) {
        std::ifstream input(path);
        std::string line;
        std::getline(input, line);
        return line;
    }
}  // namespace

OpenvinoNetNode::OpenvinoNetNode() : NetNode() {
    name    = NodeTypeUtils::NodeTypeToStr(NodeType::NODE_NET).append("_0");
    device_ = DeviceName(util::listeners::OpenvinoDevice());
}

OpenvinoNetNode::~OpenvinoNetNode() = default;

std::string OpenvinoNetNode::DeviceName(const std::string& choice) {
    if (choice == "cpu")
        return "CPU";
    if (choice == "gpu")
        return "GPU";
    if (choice == "npu")
        return "NPU";
    throw std::invalid_argument("the OpenVINO device is not cpu, gpu or npu: " + choice);
}

int OpenvinoNetNode::CpuAllowance() {
    const int cores = std::max(1u, std::thread::hardware_concurrency());
    // cgroup v2: "0::/path" in /proc/self/cgroup, "quota period" or "max period"
    // in that group's cpu.max.
    const auto membership = FirstLine("/proc/self/cgroup");
    if (membership.rfind("0::", 0) != 0)
        return cores;
    std::istringstream limit(FirstLine("/sys/fs/cgroup" + membership.substr(3) + "/cpu.max"));
    std::string quota;
    long long period = 0;
    if (!(limit >> quota >> period) || quota == "max" || period <= 0)
        return cores;
    const long long allowed = std::stoll(quota);
    if (allowed <= 0)
        return cores;
    const auto threads = static_cast<int>((allowed + period - 1) / period);
    return std::clamp(threads, 1, cores);
}

int OpenvinoNetNode::CompiledThreads() const {
    if (!compiled_ready_ || device_ != "CPU")
        return 0;
    return compiled_.get_property(ov::inference_num_threads);
}

DeviceType OpenvinoNetNode::GetTopBlobDeviceType() {
    return DeviceType::DEVICE_NAIVE;
}

size_t OpenvinoNetNode::GetBottomCount() {
    return input_names_.empty() ? 1 : input_names_.size();
}

size_t OpenvinoNetNode::GetTopCount() {
    return output_names_.empty() ? 1 : output_names_.size();
}

Status OpenvinoNetNode::LoadWeight(const char* data, size_t size) {
    if (!data || size == 0)
        return Status(ANET_VISION_NN_ERR_NET, "Empty model data");
    try {
        // The model arrives in memory from a signed bundle whose ONNX files
        // were checked on import to keep no data outside themselves.
        model_ = core_.read_model(std::string(data, size), ov::Tensor());
    } catch (const std::exception& error) {
        return Status(ANET_VISION_NN_ERR_NET,
                      std::string("OpenVINO could not read the model: ") + error.what());
    }
    input_names_.clear();
    output_names_.clear();
    for (const auto& input : model_->inputs())
        input_names_.push_back(input.get_any_name());
    for (const auto& output : model_->outputs())
        output_names_.push_back(output.get_any_name());
    compiled_ready_ = false;
    return ANET_VISION_NN_OK;
}

Status OpenvinoNetNode::Compile() {
    if (!model_)
        return Status(ANET_VISION_NN_ERR_NET, "OpenVINO model not loaded");
    try {
        // A network whose image input leaves its size open is fixed to the
        // pipeline's input size, as the ONNX Runtime node's shape probe does;
        // the GPU and NPU need static shapes.
        if (shared_resource && shared_resource->net_input_h > 0 && shared_resource->net_input_w > 0) {
            std::map<ov::Output<ov::Node>, ov::PartialShape> shapes;
            for (const auto& input : model_->inputs()) {
                auto shape = input.get_partial_shape();
                if (shape.is_dynamic() && shape.rank().is_static() && shape.rank().get_length() == 4) {
                    shape[0]      = 1;
                    shape[2]      = shared_resource->net_input_h;
                    shape[3]      = shared_resource->net_input_w;
                    shapes[input] = shape;
                }
            }
            if (!shapes.empty())
                model_->reshape(shapes);
        }
        ov::AnyMap properties;
        if (device_ == "CPU")
            properties[ov::inference_num_threads.name()] = CpuAllowance();
        compiled_       = core_.compile_model(model_, device_, properties);
        request_        = compiled_.create_infer_request();
        compiled_ready_ = true;
    } catch (const std::exception& error) {
        return Status(ANET_VISION_NN_ERR_NET,
                      "OpenVINO could not compile the model for " + device_ + ": " + error.what());
    }
    return ANET_VISION_NN_OK;
}

Status OpenvinoNetNode::InferTopShapes() {
    auto status = Compile();
    if (status != ANET_VISION_NN_OK)
        return status;
    top_blob_shapes.clear();
    top_blob_data_types.clear();
    for (const auto& output : compiled_.outputs()) {
        DimsVector dims;
        const auto& shape = output.get_partial_shape();
        for (const auto& dimension : shape)
            dims.push_back(dimension.is_static() ? static_cast<int>(dimension.get_length()) : 1);
        DataType data_type = DATA_TYPE_FLOAT;
        if (!BlobType(output.get_element_type(), data_type))
            return Status(ANET_VISION_NN_ERR_NET,
                          "Unsupported OpenVINO output type " + output.get_element_type().get_type_name());
        top_blob_shapes.push_back(dims);
        top_blob_data_types.push_back(data_type);
    }
    return ANET_VISION_NN_OK;
}

Status OpenvinoNetNode::Forward(std::vector<std::shared_ptr<Blob>>& bottom_blobs,
                                std::vector<std::shared_ptr<Blob>>& top_blobs) {
    if (!compiled_ready_) {
        auto status = Compile();
        if (status != ANET_VISION_NN_OK)
            return status;
    }
    timer.Start();

    std::map<std::string, std::shared_ptr<Blob>> graph_input_blobs;
    for (size_t i = 0; i < network_input_names.size() && i < bottom_blobs.size(); i++)
        graph_input_blobs[network_input_names[i]] = bottom_blobs[i];

    try {
        const auto inputs = compiled_.inputs();
        for (size_t i = 0; i < inputs.size(); i++) {
            auto found = graph_input_blobs.find(input_names_[i]);
            auto blob  = found != graph_input_blobs.end() ? found->second : bottom_blobs.at(i);
            ov::Shape shape;
            for (auto dimension : blob->GetBlobDesc().dims)
                shape.push_back(static_cast<size_t>(dimension));
            const auto type = inputs[i].get_element_type();
            if (type != ov::element::f32 && type != ov::element::i32 && type != ov::element::u8)
                return Status(ANET_VISION_NN_ERR_NET, "Unsupported input data type");
            // Wraps the blob's host memory; nothing is copied in.
            request_.set_input_tensor(i, ov::Tensor(type, shape, blob->GetHandle().base));
        }
        request_.infer();
    } catch (const std::exception& error) {
        return Status(ANET_VISION_NN_ERR_NET, std::string("OpenVINO inference failed: ") + error.what());
    }

    std::map<std::string, std::shared_ptr<Blob>> graph_output_blobs;
    for (size_t i = 0; i < network_output_names.size() && i < top_blobs.size(); i++)
        graph_output_blobs[network_output_names[i]] = top_blobs[i];

    for (size_t i = 0; i < output_names_.size(); i++) {
        auto found    = graph_output_blobs.find(output_names_[i]);
        auto top_blob = found != graph_output_blobs.end() ? found->second
                                                          : (i < top_blobs.size() ? top_blobs[i] : nullptr);
        if (!top_blob)
            continue;
        ov::Tensor tensor  = request_.get_output_tensor(i);
        DataType data_type = DATA_TYPE_FLOAT;
        if (!BlobType(tensor.get_element_type(), data_type))
            return Status(ANET_VISION_NN_ERR_NET,
                          "Unsupported OpenVINO output type " + tensor.get_element_type().get_type_name());

        auto top_desc          = top_blob->GetBlobDesc();
        const size_t old_count = CountElements(top_desc.dims);
        DimsVector dims;
        for (auto dimension : tensor.get_shape())
            dims.push_back(static_cast<int>(dimension));
        top_desc.dims      = dims;
        top_desc.data_type = data_type;
        top_blob->SetBlobDesc(top_desc);

        const size_t count  = tensor.get_size();
        const size_t nbytes = count * DataTypeUtils::GetBytesSize(data_type);
        auto handle         = top_blob->GetHandle();
        if (count > old_count || !handle.base) {
            if (handle.base)
                free(handle.base);
            handle.base = malloc(nbytes);
            if (!handle.base)
                return Status(ANET_VISION_NN_ERR_NET, "Failed to allocate CPU output blob");
            handle.phy = 0;
            top_blob->SetHandle(handle);
        }
        void* destination = top_blob->GetHandle().base;
        const auto type   = tensor.get_element_type();
        if (type == ov::element::f16) {
            const auto* source = tensor.data<ov::float16>();
            auto* out          = static_cast<float*>(destination);
            for (size_t j = 0; j < count; j++)
                out[j] = static_cast<float>(source[j]);
        } else if (type == ov::element::bf16) {
            const auto* source = tensor.data<ov::bfloat16>();
            auto* out          = static_cast<float*>(destination);
            for (size_t j = 0; j < count; j++)
                out[j] = static_cast<float>(source[j]);
        } else {
            std::memcpy(destination, tensor.data(), nbytes);
        }
    }

    timer.Stop();
    return ANET_VISION_NN_OK;
}

}  // namespace anet::vision::nn

#endif  // ANET_VISION_NN_USE_OPENVINO_BACKEND
