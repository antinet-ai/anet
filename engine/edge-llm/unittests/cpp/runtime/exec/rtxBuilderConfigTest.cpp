#include "builder/builderUtils.h"
#include "common/trtUtils.h"

#include <gtest/gtest.h>

#if IS_TRT_RTX

TEST(RtxBuilderConfigTest, BuilderConfigTargetsTheCurrentGpu)
{
    // Given a TensorRT-RTX builder
    // When AnetEdgeLlm creates the builder config that every engine builder uses
    // Then the config targets only the current GPU, so TensorRT-RTX can choose kernels that only some GPUs support,
    // such as MXFP8 block-scaled GEMMs
    auto const [builder, network] = anet_edge_llm::builder::createBuilderAndNetwork();
    ASSERT_NE(builder, nullptr);

    auto const config = anet_edge_llm::builder::createBuilderConfig(builder.get());

    ASSERT_NE(config, nullptr);
    ASSERT_EQ(config->getNbComputeCapabilities(), 1);
    EXPECT_EQ(config->getComputeCapability(0), nvinfer1::ComputeCapability::kCURRENT);
}

#endif // IS_TRT_RTX
