/* The STM32N657 suite image the debugger loads in the development boot (specs/0105, N6-2): code,
 * read-only data and the initial copy of data in AXISRAM1 and 2 (2 MiB), and data, zeroed memory
 * and the stack in the NPU's RAMs, AXISRAM3 to 6 (4 x 448 KiB, contiguous), which the reset path
 * switches on first. The suite's buffers (over 1.5 MiB) do not fit beside its code in AXISRAM1
 * and 2. An image that runs NPU models keeps AXISRAM3 to 6 for the models' activations and puts
 * its data elsewhere. */
MEMORY
{
  ROM (rx)  : ORIGIN = 0x34000000, LENGTH = 2048K
  RAM (rwx) : ORIGIN = 0x34200000, LENGTH = 1792K
}

ENTRY(Reset_Handler)

__stack_size = 64K;

SECTIONS
{
  .isr_vector :
  {
    . = ALIGN(1024);
    KEEP(*(.isr_vector))
  } > ROM

  .text :
  {
    *(.text .text.*)
    KEEP(*(.init))
    KEEP(*(.fini))
    *(.rodata .rodata.*)
    . = ALIGN(4);
  } > ROM

  /* Secure gateway veneers, which the security extension's build of ST's system file asks for. */
  .gnu.sgstubs :
  {
    /* A symbol keeps the section placed even when it holds no veneer, as ST's scripts do; the
     * linker refuses a security-extension link whose veneer section has no address. */
    _sNSCVeneer = .;
    . = ALIGN(4);
    *(.gnu.sgstubs*)
    . = ALIGN(4);
  } > ROM
  _eNSCVeneer = .;

  .ARM.extab : { *(.ARM.extab* .gnu.linkonce.armextab.*) } > ROM
  .ARM.exidx :
  {
    __exidx_start = .;
    *(.ARM.exidx* .gnu.linkonce.armexidx.*)
    __exidx_end = .;
  } > ROM

  .preinit_array :
  {
    PROVIDE_HIDDEN(__preinit_array_start = .);
    KEEP(*(.preinit_array))
    PROVIDE_HIDDEN(__preinit_array_end = .);
  } > ROM

  .init_array :
  {
    PROVIDE_HIDDEN(__init_array_start = .);
    KEEP(*(SORT(.init_array.*)))
    KEEP(*(.init_array))
    PROVIDE_HIDDEN(__init_array_end = .);
  } > ROM

  .fini_array :
  {
    PROVIDE_HIDDEN(__fini_array_start = .);
    KEEP(*(SORT(.fini_array.*)))
    KEEP(*(.fini_array))
    PROVIDE_HIDDEN(__fini_array_end = .);
  } > ROM

  _sidata = LOADADDR(.data);
  .data :
  {
    . = ALIGN(16);
    _sdata = .;
    *(.data .data.*)
    . = ALIGN(16);
    _edata = .;
  } > RAM AT > ROM

  .bss (NOLOAD) :
  {
    . = ALIGN(16);
    _sbss = .;
    __bss_start__ = .;
    *(.bss .bss.*)
    *(COMMON)
    . = ALIGN(16);
    _ebss = .;
    __bss_end__ = .;
  } > RAM

  /* sbrk names the end of the image; it is never reached because every heap entry point stops
   * the run (heap_trap.c of the Cortex-M55 target). */
  PROVIDE(end = .);
  PROVIDE(__end__ = .);

  .stack (NOLOAD) :
  {
    . = ALIGN(8);
    _sstack = .;
    __stack_limit = .;
    . = . + __stack_size;
    _estack = .;
    __stack_top = .;
  } > RAM

  PROVIDE(__stack = __stack_top);
}
