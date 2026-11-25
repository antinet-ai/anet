#include "common/cudaMacros.h"
#include "common/modelFileBuffer.h"
#include "common/safetensorsUtils.h"
#include "common/trtInterop.h"
#include "common/trtUtils.h"
#include "runtime/llmRuntimeUtils.h"

#include <NvInferRuntime.h>
#include <cstdint>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace anet_edge_llm;

namespace
{

class ModelFileBufferTest : public ::testing::Test
{
protected:
    static constexpr int64_t kVOCAB_SIZE{8};
    static constexpr int64_t kHIDDEN_SIZE{16};

    void SetUp() override
    {
        CUDA_CHECK(cudaStreamCreate(&mStream));
        mPath = std::filesystem::temp_directory_path() / "anet_edge_llm_model_file_buffer_test.safetensors";
    }

    void TearDown() override
    {
        CUDA_CHECK(cudaStreamDestroy(mStream));
        std::error_code error;
        std::filesystem::remove(mPath, error);
    }

    std::vector<half> writeFp16Embedding()
    {
        rt::Tensor table({kVOCAB_SIZE, kHIDDEN_SIZE}, rt::DeviceType::kCPU, anet_edge_llm::DataType::kHALF,
            rt::kEmbeddingTensorName);
        std::vector<half> values(static_cast<size_t>(kVOCAB_SIZE * kHIDDEN_SIZE));
        for (size_t index = 0; index < values.size(); ++index)
        {
            values[index] = __float2half(static_cast<float>(index) * 0.25F);
        }
        std::memcpy(table.rawPointer(), values.data(), values.size() * sizeof(half));
        std::vector<rt::Tensor> tensors;
        tensors.push_back(std::move(table));
        EXPECT_TRUE(rt::safetensors::saveSafetensors(mPath, tensors, mStream));
        return values;
    }

    std::vector<char> fileBytes() const
    {
        std::ifstream stream(mPath, std::ios::binary);
        return std::vector<char>(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
    }

    std::vector<half> deviceValues(rt::Tensor const& tensor) const
    {
        std::vector<half> values(static_cast<size_t>(tensor.getShape().volume()));
        CUDA_CHECK(cudaMemcpyAsync(
            values.data(), tensor.rawPointer(), values.size() * sizeof(half), cudaMemcpyDeviceToHost, mStream));
        CUDA_CHECK(cudaStreamSynchronize(mStream));
        return values;
    }

    static bool sameHalfValues(std::vector<half> const& left, std::vector<half> const& right)
    {
        return left.size() == right.size() && std::memcmp(left.data(), right.data(), left.size() * sizeof(half)) == 0;
    }

    cudaStream_t mStream{nullptr};
    std::filesystem::path mPath;
};

TEST_F(ModelFileBufferTest, SafetensorsFromMemoryMatchTheFile)
{
    std::vector<half> const written = writeFp16Embedding();
    std::vector<char> const bytes = fileBytes();

    std::vector<rt::Tensor> fromMemory;
    rt::safetensors::loadSafetensorsFromMemory(
        ModelFileBuffer{bytes.data(), bytes.size(), "embedding.safetensors"}, fromMemory, mStream);

    ASSERT_EQ(fromMemory.size(), 1U);
    EXPECT_EQ(fromMemory[0].getName(), rt::kEmbeddingTensorName);
    EXPECT_EQ(fromMemory[0].getShape(), (rt::Coords{kVOCAB_SIZE, kHIDDEN_SIZE}));
    EXPECT_TRUE(sameHalfValues(deviceValues(fromMemory[0]), written));
}

TEST_F(ModelFileBufferTest, SafetensorsFromAnEmptyBufferAreRefusedNamingTheFile)
{
    std::vector<rt::Tensor> tensors;
    try
    {
        rt::safetensors::loadSafetensorsFromMemory(
            ModelFileBuffer{nullptr, 0, "embedding.safetensors"}, tensors, mStream);
        FAIL() << "an empty buffer was accepted";
    }
    catch (std::invalid_argument const& error)
    {
        EXPECT_NE(std::string(error.what()).find("embedding.safetensors"), std::string::npos);
    }
    EXPECT_TRUE(tensors.empty());
}

TEST_F(ModelFileBufferTest, SafetensorsCutShortAreRefused)
{
    writeFp16Embedding();
    std::vector<char> bytes = fileBytes();
    bytes.resize(bytes.size() - 1);

    std::vector<rt::Tensor> tensors;
    EXPECT_THROW(rt::safetensors::loadSafetensorsFromMemory(
                     ModelFileBuffer{bytes.data(), bytes.size(), "embedding.safetensors"}, tensors, mStream),
        std::runtime_error);
    EXPECT_TRUE(tensors.empty());
}

TEST_F(ModelFileBufferTest, EmbeddingTableFromMemoryMatchesTheFile)
{
    std::vector<half> const written = writeFp16Embedding();
    std::vector<char> const bytes = fileBytes();

    rt::EmbeddingData const fromFile = rt::loadEmbeddingTable(mPath, mStream);
    rt::EmbeddingData const fromMemory = rt::loadEmbeddingTableFromMemory(
        ModelFileBuffer{bytes.data(), bytes.size(), "embedding.safetensors"}, mStream);

    EXPECT_EQ(fromMemory.table.getShape(), fromFile.table.getShape());
    EXPECT_EQ(fromMemory.table.getDataType(), fromFile.table.getDataType());
    EXPECT_TRUE(sameHalfValues(deviceValues(fromMemory.table), written));
}

TEST(EnginePlanFromMemoryTest, AnEmptyPlanIsRefusedBeforeTensorRtReadsIt)
{
    auto runtime = std::unique_ptr<nvinfer1::IRuntime>(nvinfer1::createInferRuntime(TrtLogger::instance()));
    ASSERT_NE(runtime, nullptr);
    EXPECT_THROW(
        deserializeCudaEngineFromMemory(*runtime, ModelFileBuffer{nullptr, 0, "llm.engine"}), std::invalid_argument);
}

TEST(EnginePlanFromMemoryTest, BytesThatAreNotAPlanAreRefusedNamingTheFile)
{
    auto runtime = std::unique_ptr<nvinfer1::IRuntime>(nvinfer1::createInferRuntime(TrtLogger::instance()));
    ASSERT_NE(runtime, nullptr);
    std::vector<char> const notAPlan(4096, '\x5a');
    try
    {
        deserializeCudaEngineFromMemory(*runtime, ModelFileBuffer{notAPlan.data(), notAPlan.size(), "llm.engine"});
        FAIL() << "bytes that are not a plan were accepted";
    }
    catch (std::runtime_error const& error)
    {
        EXPECT_NE(std::string(error.what()).find("llm.engine"), std::string::npos);
    }
}

} // namespace
