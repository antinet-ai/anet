/* Memory map of the STM32F401RE (specs/0132, F4-2): 512 KiB of flash at 0x08000000, where the
 * ST-LINK drive writes the image and the processor reads its vector table after reset, and
 * 96 KiB of SRAM at 0x20000000. Code and constant data (the embedded models) stay in flash;
 * Reset_Handler copies the data's initial values from flash and clears the zeroed area. */

MEMORY
{
  FLASH (rx) : ORIGIN = 0x08000000, LENGTH = 512K
  SRAM (rwx) : ORIGIN = 0x20000000, LENGTH = 96K
}

ENTRY(Reset_Handler)

__stack_size = 8K;

SECTIONS
{
  .vectors :
  {
    KEEP(*(.vectors))
  } > FLASH

  .text :
  {
    *(.text .text.*)
    KEEP(*(.init))
    KEEP(*(.fini))
    *(.rodata .rodata.*)
    . = ALIGN(4);
  } > FLASH

  .ARM.extab : { *(.ARM.extab* .gnu.linkonce.armextab.*) } > FLASH
  .ARM.exidx :
  {
    __exidx_start = .;
    *(.ARM.exidx* .gnu.linkonce.armexidx.*)
    __exidx_end = .;
  } > FLASH

  .preinit_array :
  {
    PROVIDE_HIDDEN(__preinit_array_start = .);
    KEEP(*(.preinit_array))
    PROVIDE_HIDDEN(__preinit_array_end = .);
  } > FLASH

  .init_array :
  {
    PROVIDE_HIDDEN(__init_array_start = .);
    KEEP(*(SORT(.init_array.*)))
    KEEP(*(.init_array))
    PROVIDE_HIDDEN(__init_array_end = .);
  } > FLASH

  .fini_array :
  {
    PROVIDE_HIDDEN(__fini_array_start = .);
    KEEP(*(SORT(.fini_array.*)))
    KEEP(*(.fini_array))
    PROVIDE_HIDDEN(__fini_array_end = .);
  } > FLASH

  /* The stack sits at the bottom of SRAM, below the data, so an overflow leaves SRAM for the
   * reserved addresses below 0x20000000 instead of overwriting data. The Cortex-M4 has no stack
   * limit register. */
  .stack (NOLOAD) :
  {
    __stack_limit = .;
    . = . + __stack_size;
    __stack_top = .;
  } > SRAM

  .data :
  {
    . = ALIGN(16);
    __data_start__ = .;
    *(.data .data.*)
    . = ALIGN(16);
    __data_end__ = .;
  } > SRAM AT > FLASH
  __data_load__ = LOADADDR(.data);

  .bss (NOLOAD) :
  {
    . = ALIGN(16);
    __bss_start__ = .;
    *(.bss .bss.*)
    *(COMMON)
    . = ALIGN(16);
    __bss_end__ = .;
  } > SRAM

  /* sbrk names the end of the image; it is never reached because every heap entry point stops
   * the run (heap_trap.c). */
  PROVIDE(end = .);
  PROVIDE(__end__ = .);

  PROVIDE(__stack = __stack_top);
}
