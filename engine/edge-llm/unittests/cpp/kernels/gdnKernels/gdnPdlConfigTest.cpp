#include "kernels/gdnKernels/gdnPdlConfig.h"
#include "common/cudaMacros.h"

#include <gtest/gtest.h>

using namespace anet_edge_llm;

TEST(GdnPdlConfigTest, EnablesOnlyRequestedSm12xPrefill)
{
    EXPECT_TRUE(useGdnPdl(/*requested=*/true, /*seqLen=*/2, /*smVersion=*/120,
        /*toolchainSupportsPdl=*/true));
    EXPECT_TRUE(useGdnPdl(/*requested=*/true, /*seqLen=*/2048, /*smVersion=*/121,
        /*toolchainSupportsPdl=*/true));
}

TEST(GdnPdlConfigTest, PreservesExplicitOffSwitch)
{
    for (int32_t const sm : {120, 121})
    {
        EXPECT_FALSE(useGdnPdl(/*requested=*/false, /*seqLen=*/2048, sm,
            /*toolchainSupportsPdl=*/true));
    }
}

TEST(GdnPdlConfigTest, RejectsUnsupportedToolchain)
{
    EXPECT_FALSE(useGdnPdl(/*requested=*/true, /*seqLen=*/2048, /*smVersion=*/121,
        /*toolchainSupportsPdl=*/false));
}

TEST(GdnPdlConfigTest, RejectsNonSm12xDevices)
{
    for (int32_t const sm : {90, 100, 110, 119, 122})
    {
        EXPECT_FALSE(useGdnPdl(/*requested=*/true, /*seqLen=*/2048, sm,
            /*toolchainSupportsPdl=*/true))
            << "sm=" << sm;
    }
}

TEST(GdnPdlConfigTest, RejectsDecodeAndInvalidSequenceLengths)
{
    for (int32_t const seqLen : {-1, 0, 1})
    {
        EXPECT_FALSE(useGdnPdl(/*requested=*/true, seqLen, /*smVersion=*/121,
            /*toolchainSupportsPdl=*/true))
            << "seqLen=" << seqLen;
    }
}

TEST(GdnPdlConfigTest, UsesCompileTimeToolchainGateByDefault)
{
    EXPECT_EQ(
        useGdnPdl(/*requested=*/true, /*seqLen=*/2048, /*smVersion=*/121), SUPPORTS_PROGRAMMATIC_DEPENDENT_LAUNCH != 0);
}
