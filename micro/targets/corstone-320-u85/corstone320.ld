/* Corstone-320 simulator memory layout for the micro tier's Ethos-U85 image (specs/0074, ETU-3).
   The image runs in the secure state at the secure aliases, as Arm's reference platform does:
     0x11000000 BROM (128 KiB)  the vector table, where the core boots (INITSVTOR's default)
     0x12000000 BRAM (2 MiB)    code
     0x31000000 SRAM (4 MiB)    data, zeroed data (the arenas), heap and a 128 KiB stack
     0x70000000 DDR  (256 MiB)  read-only data, so the models sit in DRAM, where Vela's
                                Shared_Sram mode expects the NPU's weights
   The simulator's ELF loader fills every section before reset, so .data needs no copy. */

MEMORY
{
  BROM (rx)  : ORIGIN = 0x11000000, LENGTH = 128K
  BRAM (rx)  : ORIGIN = 0x12000000, LENGTH = 2048K
  SRAM (rwx) : ORIGIN = 0x31000000, LENGTH = 4096K
  DDR  (rw)  : ORIGIN = 0x70000000, LENGTH = 262144K
}

ENTRY(Reset_Handler)

SECTIONS
{
  .vectors :
  {
    KEEP(*(.vectors))
  } > BROM

  .text :
  {
    *(.text*)
    *(.glue_7)
    *(.glue_7t)
    *(.vfp11_veneer)
    *(.v4_bx)
    *(.iplt)
    *(.rel.iplt)
    KEEP(*(SORT_NONE(.init)))
    KEEP(*(SORT_NONE(.fini)))
    KEEP(*(.eh_frame*))
    . = ALIGN(16);
  } > BRAM

  .ARM.extab :
  {
    *(.ARM.extab* .gnu.linkonce.armextab.*)
  } > BRAM

  .ARM.exidx :
  {
    __exidx_start = .;
    *(.ARM.exidx* .gnu.linkonce.armexidx.*)
    __exidx_end = .;
  } > BRAM

  .rodata :
  {
    *(.rodata*)
    . = ALIGN(16);
  } > DDR

  .data :
  {
    *(.data*)
    *(.igot.plt)
    *(.tm_clone_table)
    . = ALIGN(16);
  } > SRAM

  .preinit_array :
  {
    PROVIDE_HIDDEN(__preinit_array_start = .);
    KEEP(*(.preinit_array*))
    PROVIDE_HIDDEN(__preinit_array_end = .);
    . = ALIGN(16);
  } > SRAM

  .init_array :
  {
    PROVIDE_HIDDEN(__init_array_start = .);
    KEEP(*(SORT_BY_INIT_PRIORITY(.init_array.*) SORT_BY_INIT_PRIORITY(.ctors.*)))
    KEEP(*(.init_array .ctors))
    PROVIDE_HIDDEN(__init_array_end = .);
    . = ALIGN(16);
  } > SRAM

  .fini_array :
  {
    PROVIDE_HIDDEN(__fini_array_start = .);
    KEEP(*(SORT_BY_INIT_PRIORITY(.fini_array.*) SORT_BY_INIT_PRIORITY(.dtors.*)))
    KEEP(*(.fini_array .dtors))
    PROVIDE_HIDDEN(__fini_array_end = .);
    . = ALIGN(16);
  } > SRAM

  .bss (NOLOAD) :
  {
    __bss_start__ = .;
    *(.bss*)
    *(COMMON)
    . = ALIGN(16);
    __bss_end__ = .;
  } > SRAM

  __INITIAL_SP  = ORIGIN(SRAM) + LENGTH(SRAM);
  __StackTop    = __INITIAL_SP;
  __stack       = __INITIAL_SP;
  __STACK_LIMIT = __INITIAL_SP - 128K;

  __HeapBase    = ALIGN(__bss_end__, 16);
  __HeapLimit   = __STACK_LIMIT;

  ASSERT(__HeapBase + 32K <= __HeapLimit,
         "SRAM overflow: .data/.bss leaves <32KB heap below 128KB stack")

  .ARM.attributes 0 : { *(.ARM.attributes) }
  .comment        0 : { *(.comment) }
}
