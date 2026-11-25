#include "kernels/moe/nvfp4_cutedsl/nvfp4MoePdlConfig.h"
#include "common/cudaMacros.h"

#include <gtest/gtest.h>

using namespace anet_edge_llm;

TEST(Nvfp4MoePdlConfigTest, EnablesRequestedPdlOnSupportedSms)
{
    for (int32_t const sm : {90, 100, 101, 103, 110})
    {
        EXPECT_TRUE(useNvfp4MoePdl(/*requested=*/true, sm, /*toolchainSupportsPdl=*/true)) << "sm=" << sm;
    }
}

TEST(Nvfp4MoePdlConfigTest, PreservesExplicitOffSwitch)
{
    for (int32_t const sm : {90, 100, 101, 103, 110})
    {
        EXPECT_FALSE(useNvfp4MoePdl(/*requested=*/false, sm, /*toolchainSupportsPdl=*/true)) << "sm=" << sm;
    }
}

TEST(Nvfp4MoePdlConfigTest, RejectsPreSm90)
{
    EXPECT_FALSE(useNvfp4MoePdl(/*requested=*/true, /*smVersion=*/89, /*toolchainSupportsPdl=*/true));
}

TEST(Nvfp4MoePdlConfigTest, RejectsUnsupportedToolchain)
{
    EXPECT_FALSE(useNvfp4MoePdl(/*requested=*/true, /*smVersion=*/110, /*toolchainSupportsPdl=*/false));
}

TEST(Nvfp4MoePdlConfigTest, UsesCompileTimeToolchainGateByDefault)
{
    EXPECT_EQ(useNvfp4MoePdl(/*requested=*/true, /*smVersion=*/110), SUPPORTS_PROGRAMMATIC_DEPENDENT_LAUNCH != 0);
}
