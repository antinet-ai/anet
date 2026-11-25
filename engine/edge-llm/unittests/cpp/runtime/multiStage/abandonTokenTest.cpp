#include "runtime/multiStage/stage.h"

#include <gtest/gtest.h>

#include <cstdint>

using namespace anet_edge_llm::rt::multiStage;

// Given a stage that registered its wake before anyone cancelled,
// When the token is requested,
// Then the wake runs -- this is the only way a stage blocked inside its own decode loop
// learns about a cancel, so losing it would hang the request until it finished naturally.
TEST(AbandonTokenTest, AWakeRegisteredBeforeTheCancelRuns)
{
    AbandonToken token;
    int32_t woken = 0;
    token.onRequest([&woken]() { ++woken; });

    EXPECT_EQ(woken, 0);
    token.request();
    EXPECT_EQ(woken, 1);
}

// Given a cancel that arrived before the stage got as far as registering,
// When the stage registers its wake,
// Then the wake runs immediately. prepare() and cancel() are on different threads, so a
// caller that cancels during admission must not be silently dropped.
TEST(AbandonTokenTest, AWakeRegisteredAfterTheCancelStillRuns)
{
    AbandonToken token;
    token.request();

    int32_t woken = 0;
    token.onRequest([&woken]() { ++woken; });
    EXPECT_EQ(woken, 1);
}

// Given two stages that both registered a wake,
// When the token is requested,
// Then both run: cancellation reaches the whole topology, not whichever stage registered last.
TEST(AbandonTokenTest, EveryRegisteredWakeRuns)
{
    AbandonToken token;
    int32_t first = 0;
    int32_t second = 0;
    token.onRequest([&first]() { ++first; });
    token.onRequest([&second]() { ++second; });

    token.request();
    EXPECT_EQ(first, 1);
    EXPECT_EQ(second, 1);
}

// Given a token that was cancelled and then reset,
// When it is requested again,
// Then the stale wakes do not run -- a reset token belongs to a request that is over, and
// waking its channels would cancel whatever holds them now.
TEST(AbandonTokenTest, ResetDropsTheRegisteredWakes)
{
    AbandonToken token;
    int32_t woken = 0;
    token.onRequest([&woken]() { ++woken; });
    token.request();
    EXPECT_EQ(woken, 1);

    token.reset();
    EXPECT_FALSE(token.requested());
    token.request();
    EXPECT_EQ(woken, 1);
}
