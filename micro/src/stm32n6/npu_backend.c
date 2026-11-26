#include "npu_backend.h"

#include <string.h>

#include "ll_aton_caches_interface.h"
#include "ll_aton_runtime.h"
#include "npu_cache.h"
#include "stm32n6xx_hal.h"

// The reloc header's magic, which ll_aton_reloc_get_info also checks; checked here first so a file
// that is not a relocatable model is refused before the runtime reads its header fields.
#define RELOC_MAGIC 0x4E49424EUL
// The loader reads the file in 32-bit words and places code and data on 8-byte boundaries
// (ll_aton_reloc_network.c, AI_RELOC_IS_ALIGNED and AI_RELOC_ROUND_UP).
#define RELOC_FILE_ALIGNMENT 4U
#define RELOC_EXEC_RAM_ALIGNMENT 8U

void anet_micro_n6_enable_npu_memories(void) {
  // The NPU's four 448 KiB RAMs (AXISRAM3 to 6) are clocked off and powered down after reset.
  // Switching them on needs no timer, so this may run before the C runtime is set up.
  __HAL_RCC_AXISRAM3_MEM_CLK_ENABLE();
  __HAL_RCC_AXISRAM4_MEM_CLK_ENABLE();
  __HAL_RCC_AXISRAM5_MEM_CLK_ENABLE();
  __HAL_RCC_AXISRAM6_MEM_CLK_ENABLE();
  __HAL_RCC_RAMCFG_CLK_ENABLE();
  RAMCFG_HandleTypeDef ram_configuration = {0};
  RAMCFG_TypeDef* const npu_rams[] = {RAMCFG_SRAM3_AXI, RAMCFG_SRAM4_AXI, RAMCFG_SRAM5_AXI,
                                      RAMCFG_SRAM6_AXI};
  for (size_t index = 0; index < sizeof(npu_rams) / sizeof(npu_rams[0]); ++index) {
    ram_configuration.Instance = npu_rams[index];
    HAL_RAMCFG_EnableAXISRAM(&ram_configuration);
  }
}

void anet_micro_n6_bring_up_npu(void) {
  anet_micro_n6_enable_npu_memories();
  __HAL_RCC_NPU_CLK_ENABLE();
  __HAL_RCC_NPU_FORCE_RESET();
  __HAL_RCC_NPU_RELEASE_RESET();
  __HAL_RCC_CACHEAXI_CLK_ENABLE();
  npu_cache_enable();
}

anet_micro_n6_status anet_micro_n6_install(const anet_micro_verified_model* verified,
                                           const anet_micro_n6_memory* memory,
                                           anet_micro_n6_model* model) {
  if (verified == NULL || memory == NULL || model == NULL || memory->exec_ram == NULL) {
    return ANET_MICRO_N6_INVALID_ARGUMENT;
  }
  model->installed = 0;
  // The bytes are hashed again so a model changed after its signature verified never runs.
  switch (anet_micro_still_verified(verified)) {
    case ANET_MICRO_SIGNATURE_OK:
      break;
    case ANET_MICRO_SIGNATURE_MODEL_CHANGED:
      return ANET_MICRO_N6_MODEL_CHANGED;
    case ANET_MICRO_SIGNATURE_INVALID_ARGUMENT:
    case ANET_MICRO_SIGNATURE_DOES_NOT_VERIFY:
      return ANET_MICRO_N6_INVALID_ARGUMENT;
  }
  const uintptr_t file = (uintptr_t)verified->model;
  if (verified->size < sizeof(uint32_t) || (file % RELOC_FILE_ALIGNMENT) != 0) {
    return ANET_MICRO_N6_NOT_RELOCATABLE;
  }
  if (((uintptr_t)memory->exec_ram % RELOC_EXEC_RAM_ALIGNMENT) != 0) {
    return ANET_MICRO_N6_INVALID_ARGUMENT;
  }
  uint32_t magic;
  memcpy(&magic, verified->model, sizeof(magic));
  if (magic != RELOC_MAGIC) {
    return ANET_MICRO_N6_NOT_RELOCATABLE;
  }
  ll_aton_reloc_info info;
  if (ll_aton_reloc_get_info(file, &info) != 0) {
    return ANET_MICRO_N6_NOT_RELOCATABLE;
  }
  // The header's own sizes must lie inside the verified file before the runtime follows them.
  if (info.code_sz > verified->size || info.params_off > verified->size ||
      info.params_sz > verified->size - info.params_off) {
    return ANET_MICRO_N6_NOT_RELOCATABLE;
  }
  if (info.rt_ram_copy > memory->exec_ram_size || info.ext_ram_sz > memory->ext_ram_size ||
      (info.ext_ram_sz != 0 && memory->ext_ram == NULL)) {
    return ANET_MICRO_N6_MEMORY_TOO_SMALL;
  }
  ll_aton_reloc_config configuration = {
      .exec_ram_addr = (uintptr_t)memory->exec_ram,
      .exec_ram_size = (uint32_t)memory->exec_ram_size,
      .ext_ram_addr = (uintptr_t)memory->ext_ram,
      .ext_ram_size = memory->ext_ram_size,
      .ext_param_addr = 0,
      .mode = AI_RELOC_RT_LOAD_MODE_COPY | AI_RELOC_RT_LOAD_MODE_CLEAR,
  };
  SCB_InvalidateDCache_by_Addr(memory->exec_ram, (int32_t)memory->exec_ram_size);
  if (ll_aton_reloc_install(file, &configuration, &model->instance) != 0) {
    return ANET_MICRO_N6_INSTALL_FAILED;
  }
  // The model's code was written as data; the core must fetch it as instructions.
  SCB_CleanDCache_by_Addr(memory->exec_ram, (int32_t)memory->exec_ram_size);
  SCB_InvalidateICache_by_Addr(memory->exec_ram, (int32_t)memory->exec_ram_size);
  model->installed = 1;
  return ANET_MICRO_N6_OK;
}

static size_t buffer_count(const LL_Buffer_InfoTypeDef* buffers) {
  size_t count = 0;
  while (buffers != NULL && buffers[count].name != NULL) {
    ++count;
  }
  return count;
}

anet_micro_n6_status anet_micro_n6_run(anet_micro_n6_model* model,
                                       const uint8_t* const* inputs, const size_t* input_sizes,
                                       size_t input_count, uint8_t* const* outputs,
                                       const size_t* output_sizes, size_t output_count) {
  if (model == NULL || !model->installed) {
    return ANET_MICRO_N6_INVALID_ARGUMENT;
  }
  const LL_Buffer_InfoTypeDef* model_inputs =
      ll_aton_reloc_get_input_buffers_info(&model->instance, -1);
  const LL_Buffer_InfoTypeDef* model_outputs =
      ll_aton_reloc_get_output_buffers_info(&model->instance, -1);
  if (input_count != buffer_count(model_inputs) || output_count != buffer_count(model_outputs)) {
    return ANET_MICRO_N6_BUFFER_INDEX;
  }
  for (size_t index = 0; index < input_count; ++index) {
    const LL_Buffer_InfoTypeDef* buffer = &model_inputs[index];
    if (inputs[index] == NULL || input_sizes[index] != LL_Buffer_len(buffer)) {
      return ANET_MICRO_N6_BUFFER_SIZE;
    }
  }
  for (size_t index = 0; index < output_count; ++index) {
    if (outputs[index] == NULL || output_sizes[index] != LL_Buffer_len(&model_outputs[index])) {
      return ANET_MICRO_N6_BUFFER_SIZE;
    }
  }
  for (size_t index = 0; index < input_count; ++index) {
    const LL_Buffer_InfoTypeDef* buffer = &model_inputs[index];
    memcpy(LL_Buffer_addr_start(buffer), inputs[index], input_sizes[index]);
    SCB_CleanDCache_by_Addr(LL_Buffer_addr_start(buffer), (int32_t)input_sizes[index]);
  }
  LL_ATON_RT_RuntimeInit();
  LL_ATON_RT_Init_Network(&model->instance);
  LL_ATON_RT_RetValues_t step;
  do {
    step = LL_ATON_RT_RunEpochBlock(&model->instance);
    if (step == LL_ATON_RT_WFE) {
      LL_ATON_OSAL_WFE();
    }
  } while (step != LL_ATON_RT_DONE);
  LL_ATON_RT_DeInit_Network(&model->instance);
  LL_ATON_RT_RuntimeDeInit();
  for (size_t index = 0; index < output_count; ++index) {
    const LL_Buffer_InfoTypeDef* buffer = &model_outputs[index];
    SCB_InvalidateDCache_by_Addr(LL_Buffer_addr_start(buffer), (int32_t)output_sizes[index]);
    memcpy(outputs[index], LL_Buffer_addr_start(buffer), output_sizes[index]);
  }
  return ANET_MICRO_N6_OK;
}

const char* anet_micro_n6_status_name(anet_micro_n6_status status) {
  switch (status) {
    case ANET_MICRO_N6_OK: return "ok";
    case ANET_MICRO_N6_INVALID_ARGUMENT: return "invalid argument";
    case ANET_MICRO_N6_MODEL_CHANGED: return "the model changed after its signature verified";
    case ANET_MICRO_N6_NOT_RELOCATABLE: return "the file is not a relocatable model this runtime loads";
    case ANET_MICRO_N6_MEMORY_TOO_SMALL: return "the memory given is smaller than the model needs";
    case ANET_MICRO_N6_INSTALL_FAILED: return "the runtime refused to install the model";
    case ANET_MICRO_N6_BUFFER_INDEX: return "the model has no buffer with that index";
    case ANET_MICRO_N6_BUFFER_SIZE: return "the buffer's size differs from the model's";
  }
  return "unknown status";
}
