#pragma once

#include "runtime/embedding/pleFileUtils.h"
#include "runtime/embedding/pleReadPlan.h"

#include <memory>

namespace anet_edge_llm
{
namespace rt
{

//! Fixed PLE readers with pinned scratch buffers. Borrowed file handles outlive this executor.
class PleReadExecutor
{
public:
    PleReadExecutor(std::vector<PleFileHandle> const& files, size_t readerCount, size_t maxReadBytes);
    ~PleReadExecutor() noexcept;
    PleReadExecutor(PleReadExecutor const&) = delete;
    PleReadExecutor& operator=(PleReadExecutor const&) = delete;

    //! Execute a validated plan with disjoint destinations and ranges fitting maxReadBytes.
    //! Calls are serialized by the owner.
    //! All readers finish before return or throw; counters include completed partial reads on failure.
    void read(std::vector<PleReadRange> const& ranges, char* packed, size_t& readCalls, size_t& readBytes);

private:
    struct State;
    std::unique_ptr<State> mState;
};

} // namespace rt
} // namespace anet_edge_llm
