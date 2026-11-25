#include "runtime/weight/refitWeights.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <string>
#include <vector>

namespace anet_edge_llm::rt
{
namespace
{

struct TrackedOwner
{
    std::vector<std::string>& events;
    char const* name;

    ~TrackedOwner()
    {
        events.emplace_back(name);
    }
};

TEST(RefitCompletionTest, FailedEnqueueDrainsBeforeOwnersUnwind)
{
    // Given live refitter and source owners, when enqueue rejects refit, then draining precedes failure and
    // destruction.
    std::vector<std::string> events;
    auto refit = [&] {
        TrackedOwner source{events, "source destroyed"};
        TrackedOwner refitter{events, "refitter destroyed"};
        detail::completeRefit(
            [&] {
                events.emplace_back("enqueue");
                return false;
            },
            [&] {
                events.emplace_back("drain");
                return cudaSuccess;
            });
        events.emplace_back("returned");
    };
    EXPECT_THAT(refit,
        testing::ThrowsMessage<std::runtime_error>(testing::HasSubstr("TensorRT weightless engine refit failed")));
    EXPECT_THAT(events, testing::ElementsAre("enqueue", "drain", "refitter destroyed", "source destroyed"));
}

TEST(RefitCompletionTest, SuccessfulEnqueueDrainsBeforeReturning)
{
    // Given live refitter and source owners, when enqueue succeeds, then completion is drained before returning.
    std::vector<std::string> events;
    {
        TrackedOwner source{events, "source destroyed"};
        TrackedOwner refitter{events, "refitter destroyed"};
        detail::completeRefit(
            [&] {
                events.emplace_back("enqueue");
                return true;
            },
            [&] {
                events.emplace_back("drain");
                return cudaSuccess;
            });
        events.emplace_back("returned");
    }
    EXPECT_THAT(events, testing::ElementsAre("enqueue", "drain", "returned", "refitter destroyed", "source destroyed"));
}

} // namespace
} // namespace anet_edge_llm::rt
