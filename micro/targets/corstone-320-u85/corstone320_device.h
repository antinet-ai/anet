/* Device description of the Cortex-M85 in the Corstone-320 image, for the CMSIS core
 * header. The runtime's Cortex-M timer source includes the device header its build names; the
 * generic one ships in a separate Arm device pack, so the board's own description lives here with
 * the rest of the board support instead of adding that pack as a dependency (specs/0069 MIC-14, specs/0074 ETU-3). */
#ifndef ANET_MICRO_CORSTONE320_DEVICE_H_
#define ANET_MICRO_CORSTONE320_DEVICE_H_

#ifdef __cplusplus
extern "C" {
#endif

typedef enum IRQn {
  NonMaskableInt_IRQn = -14,
  HardFault_IRQn = -13,
  MemoryManagement_IRQn = -12,
  BusFault_IRQn = -11,
  UsageFault_IRQn = -10,
  SecureFault_IRQn = -9,
  SVCall_IRQn = -5,
  DebugMonitor_IRQn = -4,
  PendSV_IRQn = -2,
  SysTick_IRQn = -1,
} IRQn_Type;

#define __CM85_REV 0x0001U
#define __FPU_PRESENT 1U
#define __FPU_DP 1U
#define __MVE_PRESENT 1U
#define __MVE_FP 1U
#define __DSP_PRESENT 1U
#define __MPU_PRESENT 1U
#define __SAUREGION_PRESENT 1U
#define __ICACHE_PRESENT 1U
#define __DCACHE_PRESENT 1U
#define __VTOR_PRESENT 1U
#define __PMU_PRESENT 1U
#define __PMU_NUM_EVENTCNT 8U
#define __NVIC_PRIO_BITS 3U
#define __Vendor_SysTickConfig 0U

#include "core_cm85.h"

#ifdef __cplusplus
}
#endif

#endif  // ANET_MICRO_CORSTONE320_DEVICE_H_
