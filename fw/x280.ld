ENTRY(_start)
SECTIONS {
  . = 0x40012E000000;
  .entry  : { KEEP(*(.text.start)) }
  .text   : { *(.text*) }
  .rodata : { *(.rodata*) }
  .data   : { *(.data*) }
  .bss    : { *(.bss*) *(COMMON) }
  __image_end = .;
  ASSERT(__image_end <= 0x40012E040000, "x280 image exceeds 256 KiB code budget")
  /DISCARD/ : { *(.eh_frame*) *(.comment*) *(.riscv.attributes*) *(.note*) }
}
