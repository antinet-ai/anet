#include "subgraph_calls.h"

#include <cstdint>

namespace anet_micro {
namespace {

constexpr size_t kLargestCallsPerOperator = 2;

enum class Visit : uint8_t { kNotStarted, kOnPath, kDone };

size_t CalledSubgraphs(const anet_runtime::Operator& op,
                       int32_t called[kLargestCallsPerOperator]) {
  if (const auto* if_options = op.builtin_options_as_IfOptions()) {
    called[0] = if_options->then_subgraph_index();
    called[1] = if_options->else_subgraph_index();
    return 2;
  }
  if (const auto* while_options = op.builtin_options_as_WhileOptions()) {
    called[0] = while_options->cond_subgraph_index();
    called[1] = while_options->body_subgraph_index();
    return 2;
  }
  if (const auto* call_once_options = op.builtin_options_as_CallOnceOptions()) {
    called[0] = call_once_options->init_subgraph_index();
    return 1;
  }
  return 0;
}

// One subgraph on the current chain of calls, with how far its own calls have been followed.
struct ChainEntry {
  flatbuffers::uoffset_t subgraph;
  flatbuffers::uoffset_t next_operator;
  size_t next_call;
};

}  // namespace

bool SubgraphCallsAreBounded(const anet_runtime::Model& model) {
  const auto* subgraphs = model.subgraphs();
  const flatbuffers::uoffset_t subgraph_count = subgraphs->size();
  if (subgraph_count > kLargestSubgraphCount) {
    return false;
  }
  Visit visit[kLargestSubgraphCount] = {};
  // For a finished subgraph, the longest chain of calls that starts in it.
  uint8_t calls_below[kLargestSubgraphCount] = {};
  ChainEntry chain[kLargestSubgraphCallDepth + 1];

  // Every subgraph is a start, so a cycle the main subgraph never reaches is still found. A
  // finished subgraph is never walked again, so the work is one pass over all the calls.
  for (flatbuffers::uoffset_t start = 0; start < subgraph_count; ++start) {
    if (visit[start] != Visit::kNotStarted) {
      continue;
    }
    visit[start] = Visit::kOnPath;
    chain[0] = {start, 0, 0};
    size_t chain_length = 1;
    while (chain_length > 0) {
      ChainEntry& caller = chain[chain_length - 1];
      const auto* operators = subgraphs->Get(caller.subgraph)->operators();
      const flatbuffers::uoffset_t operator_count = operators == nullptr ? 0 : operators->size();
      if (caller.next_operator == operator_count) {
        visit[caller.subgraph] = Visit::kDone;
        --chain_length;
        if (chain_length > 0) {
          uint8_t& below = calls_below[chain[chain_length - 1].subgraph];
          const uint8_t through_finished = static_cast<uint8_t>(calls_below[caller.subgraph] + 1);
          below = below > through_finished ? below : through_finished;
        }
        continue;
      }
      int32_t called[kLargestCallsPerOperator];
      const size_t call_count = CalledSubgraphs(*operators->Get(caller.next_operator), called);
      if (caller.next_call == call_count) {
        ++caller.next_operator;
        caller.next_call = 0;
        continue;
      }
      const auto callee = static_cast<flatbuffers::uoffset_t>(called[caller.next_call]);
      ++caller.next_call;
      if (visit[callee] == Visit::kOnPath) {
        return false;
      }
      // The chain holds chain_length - 1 calls; calling callee adds one more.
      if (visit[callee] == Visit::kDone) {
        if (chain_length + calls_below[callee] > kLargestSubgraphCallDepth) {
          return false;
        }
        uint8_t& below = calls_below[caller.subgraph];
        const uint8_t through_callee = static_cast<uint8_t>(calls_below[callee] + 1);
        below = below > through_callee ? below : through_callee;
        continue;
      }
      if (chain_length > kLargestSubgraphCallDepth) {
        return false;
      }
      visit[callee] = Visit::kOnPath;
      chain[chain_length] = {callee, 0, 0};
      ++chain_length;
    }
  }
  return true;
}

}  // namespace anet_micro
