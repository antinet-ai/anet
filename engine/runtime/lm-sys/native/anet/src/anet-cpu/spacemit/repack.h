#pragma once

#include "anet-common.h"
#include "anet.h"

#include <cstddef>
#include <cstdint>

namespace anet::cpu::riscv64_spacemit {

template <typename BLOC_TYPE, int64_t INTER_SIZE, int64_t NB_COLS>
int repack(anet_tensor * t, const void * data, size_t data_size);

}  // namespace anet::cpu::riscv64_spacemit
