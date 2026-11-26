// The STM32N6 Neural-ART backend (specs/0105, N6-4 and N6-5): installs a relocatable model that
// passed anet_micro_verify_model, runs it on the NPU and copies its outputs out.
#ifndef ANET_MICRO_STM32N6_NPU_BACKEND_H_
#define ANET_MICRO_STM32N6_NPU_BACKEND_H_

#include <stddef.h>
#include <stdint.h>

#include "ll_aton_reloc_network.h"
#include "model_signature.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  ANET_MICRO_N6_OK = 0,
  ANET_MICRO_N6_INVALID_ARGUMENT,
  ANET_MICRO_N6_MODEL_CHANGED,
  ANET_MICRO_N6_NOT_RELOCATABLE,
  ANET_MICRO_N6_MEMORY_TOO_SMALL,
  ANET_MICRO_N6_INSTALL_FAILED,
  ANET_MICRO_N6_BUFFER_INDEX,
  ANET_MICRO_N6_BUFFER_SIZE,
} anet_micro_n6_status;

// The memory the firmware gives a model: executable RAM for its code and data (copy mode), and
// external RAM (at or above 0x60000000, as the NPU requires) for the pools it asks for there.
typedef struct {
  uint8_t* exec_ram;
  size_t exec_ram_size;
  uint8_t* ext_ram;
  size_t ext_ram_size;
} anet_micro_n6_memory;

typedef struct {
  NN_Instance_TypeDef instance;
  int installed;
} anet_micro_n6_model;

// Switches on the NPU's four RAMs; safe before the C runtime is set up.
void anet_micro_n6_enable_npu_memories(void);

// Enables the NPU's RAMs, its clock and reset, and its cache. Called once before any model.
void anet_micro_n6_bring_up_npu(void);

anet_micro_n6_status anet_micro_n6_install(const anet_micro_verified_model* verified,
                                           const anet_micro_n6_memory* memory,
                                           anet_micro_n6_model* model);

anet_micro_n6_status anet_micro_n6_run(anet_micro_n6_model* model,
                                       const uint8_t* const* inputs, const size_t* input_sizes,
                                       size_t input_count, uint8_t* const* outputs,
                                       const size_t* output_sizes, size_t output_count);

const char* anet_micro_n6_status_name(anet_micro_n6_status status);

#ifdef __cplusplus
}
#endif

#endif  // ANET_MICRO_STM32N6_NPU_BACKEND_H_
