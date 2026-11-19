/* Memory map of the AN547 image (Corstone-300 with one Cortex-M55) as QEMU's mps3-an547 machine
 * models it (specs/0069, MIC-14). The processor starts in Secure state and reads its vector table
 * at address 0, the boot memory inside the subsystem; every region is used through its Secure
 * alias (address bit 28 set), so no protection controller has to be opened first.
 *
 * The vector table sits in the boot memory. Code, constant data (the embedded test models), data,
 * the zeroed area (arenas) and the stack sit in the 4 MiB SRAM, which has no protection
 * controller in front of it. Nothing is copied at start-up: QEMU loads every section at its run
 * address, and the C library's start code clears the zeroed area. */

MEMORY
{
  BOOT (rx)  : ORIGIN = 0x10000000, LENGTH = 512K
  SRAM (rwx) : ORIGIN = 0x31000000, LENGTH = 4M
}

ENTRY(Reset_Handler)

__stack_size = 64K;

SECTIONS
{
  .vectors :
  {
    KEEP(*(.vectors))
  } > BOOT

  .text :
  {
    *(.text .text.*)
    KEEP(*(.init))
    KEEP(*(.fini))
    *(.rodata .rodata.*)
    . = ALIGN(4);
  } > SRAM

  .ARM.extab : { *(.ARM.extab* .gnu.linkonce.armextab.*) } > SRAM
  .ARM.exidx :
  {
    __exidx_start = .;
    *(.ARM.exidx* .gnu.linkonce.armexidx.*)
    __exidx_end = .;
  } > SRAM

  .preinit_array :
  {
    PROVIDE_HIDDEN(__preinit_array_start = .);
    KEEP(*(.preinit_array))
    PROVIDE_HIDDEN(__preinit_array_end = .);
  } > SRAM

  .init_array :
  {
    PROVIDE_HIDDEN(__init_array_start = .);
    KEEP(*(SORT(.init_array.*)))
    KEEP(*(.init_array))
    PROVIDE_HIDDEN(__init_array_end = .);
  } > SRAM

  .fini_array :
  {
    PROVIDE_HIDDEN(__fini_array_start = .);
    KEEP(*(SORT(.fini_array.*)))
    KEEP(*(.fini_array))
    PROVIDE_HIDDEN(__fini_array_end = .);
  } > SRAM

  .data :
  {
    . = ALIGN(16);
    *(.data .data.*)
    . = ALIGN(16);
  } > SRAM

  .bss (NOLOAD) :
  {
    . = ALIGN(16);
    __bss_start__ = .;
    *(.bss .bss.*)
    *(COMMON)
    . = ALIGN(16);
    __bss_end__ = .;
  } > SRAM

  /* The C library's start code and sbrk name the end of the image; sbrk is never reached because
   * every heap entry point stops the run (heap_trap.c). */
  PROVIDE(end = .);
  PROVIDE(__end__ = .);

  .stack (NOLOAD) :
  {
    . = ALIGN(8);
    __stack_limit = .;
    . = . + __stack_size;
    __stack_top = .;
  } > SRAM

  PROVIDE(__stack = __stack_top);
}
