#ifndef ANET_MICRO_MODEL_CHECK_H
#define ANET_MICRO_MODEL_CHECK_H

#include <cstddef>
#include <cstdint>

#include "anet_micro.h"
#include "anet_runtime/micro/micro_op_resolver.h"
#include "anet_runtime/micro/schema/schema_generated.h"

namespace anet_micro {

// The flatbuffer verifier bounds every offset and vector the runtime reads, but not the indices
// stored in them: a tensor's buffer number, an operator's tensor numbers or a subgraph number
// are used by the runtime without a range check, so they are checked here as well.
bool ModelStructureIsValid(const uint8_t* model_bytes, size_t model_size);

// True when the resolver has a kernel for every operator code the model lists. On false,
// failure names the first missing operator.
bool ModelOperatorsAreAvailable(const anet_runtime::Model& model, const anet_runtime::MicroOpResolver& resolver,
                                anet_micro_failure& failure);

}  // namespace anet_micro

#endif
