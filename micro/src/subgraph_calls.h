#ifndef ANET_MICRO_SUBGRAPH_CALLS_H
#define ANET_MICRO_SUBGRAPH_CALLS_H

#include <cstddef>

#include "anet_runtime/micro/schema/schema_generated.h"

namespace anet_micro {

// The interpreter prepares and runs a subgraph that IF, WHILE or CALL_ONCE names by calling
// itself, so a cycle of such calls never ends and a long chain can overflow a microcontroller's
// stack (specs/0076, FUP-7 and FUP-8).
constexpr size_t kLargestSubgraphCallDepth = 8;

// Bounds the state the check keeps per subgraph, so it needs no allocation (specs/0076, FUP-14).
constexpr size_t kLargestSubgraphCount = 128;

// True when the model has at most kLargestSubgraphCount subgraphs, no subgraph reaches itself
// through calls, and no chain of calls is longer than kLargestSubgraphCallDepth. Every called
// subgraph index must already be known to be in range.
bool SubgraphCallsAreBounded(const anet_runtime::Model& model);

}  // namespace anet_micro

#endif
