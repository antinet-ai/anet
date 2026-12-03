/* Memory map of the NUCLEO-F401RE's link firmware (specs/0133 BDG-1). The flash erases in
 * sectors, so the image keeps clear of the sectors the firmware writes: sector 0 holds the vector
 * table and the code that fits beside it, sectors 1 and 2 the two copies of the state record,
 * sectors 3 to 5 the rest of the image, and sectors 6 and 7 the two model slots. The link fails
 * when the image outgrows its sectors. RAM is laid out as for the tier's console programs. */

MEMORY
{
  HEAD (rx)  : ORIGIN = 0x08000000, LENGTH = 16K
  FLASH (rx) : ORIGIN = 0x0800C000, LENGTH = 208K
  SRAM (rwx) : ORIGIN = 0x20000000, LENGTH = 96K
}

ENTRY(Reset_Handler)

__stack_size = 8K;

SECTIONS
{
  /* Monocypher's code and constants fill sector 0 beside the vector table; they are self-contained
   * and change only with its pinned version. */
  .vectors :
  {
    KEEP(*(.vectors))
    *monocypher*.obj(.text .text.* .rodata .rodata.*)
  } > HEAD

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
