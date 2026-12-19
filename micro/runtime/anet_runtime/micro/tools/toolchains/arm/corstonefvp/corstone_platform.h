/* The platform addresses the Corstone start-up, system set-up and syscalls use (specs/0074,
 * ETU-3). The defaults are the Corstone-300 simulator's; a target for another Corstone platform
 * defines its own values when it compiles these files. */
#ifndef ANET_CORSTONE_PLATFORM_H_
#define ANET_CORSTONE_PLATFORM_H_

#ifndef ANET_CORSTONE_UART0_BASE
#define ANET_CORSTONE_UART0_BASE 0x49303000UL
#endif

#ifndef ANET_CORSTONE_NPU_BASE
#define ANET_CORSTONE_NPU_BASE 0x48102000UL
#endif

#ifndef ANET_CORSTONE_NPU_IRQ
#define ANET_CORSTONE_NPU_IRQ 56
#endif

#endif  // ANET_CORSTONE_PLATFORM_H_
