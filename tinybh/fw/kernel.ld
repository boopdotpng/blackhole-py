OUTPUT_ARCH(riscv)
/* C kernel bodies: code only, padded to 16 bytes; _end is where fw.pack_kernel appends RET_STUB. */
SECTIONS
{
  . = BASE;
  .text : {
    KEEP(*(.entry))
    *(.text .text.*)
    *(.rodata .rodata.* .srodata .srodata.*)
    . = ALIGN(16);
  }
  _end = .;
  .data : {
    *(.data .data.* .sdata .sdata.* .bss .bss.* .sbss .sbss.* COMMON)
  }
  ASSERT(SIZEOF(.data) == 0, "kernel bodies are relocated by plain concatenation: no data allowed")
  ASSERT(_end <= BASE + SIZE, "image exceeds its slot")
  /DISCARD/ : { *(.comment) *(.note*) *(.eh_frame*) *(.riscv.attributes) }
}
