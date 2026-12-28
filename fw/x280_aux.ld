ENTRY(_start)
SECTIONS {
  . = 0x0;
  .entry  : { KEEP(*(.text.start)) }
  .text   : { *(.text*) }
  .rodata : { *(.rodata*) }
  .data   : { *(.data*) }
  .bss    : { *(.bss*) *(COMMON) }
  /DISCARD/ : { *(.eh_frame*) *(.comment*) *(.riscv.attributes*) *(.note*) }
}
