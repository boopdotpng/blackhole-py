import functools, hashlib, os, re, struct, subprocess, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROLES = ("brisc", "ncrisc", "trisc0", "trisc1", "trisc2")

_hw_h = (HERE / "hw.h").read_text()
for _name, _value in re.findall(r"^#define (\w+) +(0x[0-9A-F]+|\d+|\(1u << \d+\))u? *(?://.*)?$", _hw_h, re.M):
  globals()[_name] = eval(_value.replace("u", ""), {})
def __getattr__(name: str) -> int: raise AttributeError(f"fw.{name} is not a plain numeric #define in hw.h")  # types the injected fw.NAME

CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "tinybh"
CFLAGS = [
  "--target=riscv32-none-unknown-elf", "-march=rv32im_zicsr", "-mabi=ilp32", "-Os", "-Wall", "-Wextra", "-Werror",
  "-ffunction-sections", "-fno-jump-tables", "-msmall-data-limit=0", "-nostdlib", "-fuse-ld=lld",
  "-Wl,--gc-sections,--no-relax,--build-id=none", "-I", str(HERE),
]
SOURCES = sorted(p for p in HERE.iterdir() if p.suffix in (".c", ".h"))
RET_STUB = struct.pack("<3I", 0xFFB002B7, 0x7F02A283, 0x00028067)   # lui t0, 0xFFB00; lw t0, 0x7F0(t0); jr t0 (RETURN_PC)

LINK_LD = """OUTPUT_ARCH(riscv)
_start = {base:#x};
SECTIONS
{{
  . = {base:#x};
  .text : {{
    KEEP(*(.entry))
    *(.text .text.*)
  }}
  .data : ALIGN(8) {{
    *(.rodata .rodata.* .srodata .srodata.*)
    *(.data .data.* .sdata .sdata.*)
    *(.bss .bss.* .sbss .sbss.* COMMON)
  }}
  ASSERT(. <= {base:#x} + {size:#x}, "image exceeds its slot")
  ASSERT(!DEFINED(dm_begin_entry) || dm_begin_entry == {kapi:#x}, "the data mover API entry moved off DM_BEGIN")
  /DISCARD/ : {{ *(.comment) *(.note*) *(.eh_frame*) *(.riscv.attributes) }}
}}
"""

def compile(srcs: list, base: int, size: int, flags: tuple[str, ...] = ()) -> bytes:
  srcs = [HERE / s for s in srcs]
  ld = LINK_LD.format(base=base, size=size, kapi=DM_BEGIN)
  key = hashlib.sha256(repr((CFLAGS, flags, srcs, ld)).encode())
  for p in (*SOURCES, *srcs): key.update(p.read_bytes())
  if (out := CACHE / f"{key.hexdigest()[:24]}.bin").exists(): return out.read_bytes()
  CACHE.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(dir=CACHE) as d:
    Path(f"{d}/link.ld").write_text(ld)
    for cmd in (
      ["clang", *CFLAGS, *flags, "-T", f"{d}/link.ld",
       *map(str, srcs), "-o", f"{d}/fw.elf"],
      ["llvm-objcopy", "--set-section-flags", ".data=contents,alloc,load,data", "-O", "binary", f"{d}/fw.elf", f"{d}/fw.bin"],
    ):
      if (r := subprocess.run(cmd, capture_output=True, text=True)).returncode: raise RuntimeError(r.stderr or r.stdout)
    os.replace(f"{d}/fw.bin", out)
  return out.read_bytes()

def _banks(dram_banks: int):
  if dram_banks != DRAM_BANKS: raise ValueError(f"the firmware supports {DRAM_BANKS} DRAM banks (p150), not {dram_banks}")

@functools.cache
def dma_images(dram_banks: int = DRAM_BANKS) -> tuple[bytes, bytes]:
  _banks(dram_banks)
  def image(i:int, base:int, size:int) -> bytes: return compile(["dma.c", "noc.c"], base, size, ("-flto", "-Wl,--relax", f"-DDMA_ENGINE={i}"))
  return image(0, DMA_BRISC_BASE, DMA_BRISC_SIZE), image(1, DMA_NCRISC_BASE, DMA_NCRISC_SIZE)

@functools.cache
def cp_image(dram_banks: int = DRAM_BANKS) -> bytes:
  _banks(dram_banks)
  return compile(["cp.c", "noc.c"], CP_BRISC_BASE, CP_BRISC_SIZE, ("-flto", "-Wl,--relax"))

@functools.cache
def worker_image(cols: int, dram_banks: int = DRAM_BANKS, profile: bool = bool(os.environ.get("DM_PROFILE"))) -> bytes:
  """DM_PROFILE=1: the engine counts cycles per phase (fw/engine.c, hw.h DM_PROF)."""
  _banks(dram_banks)
  return compile(["worker.c", "noc.c", "engine.c"], WORKER_FW_BASE, WORKER_FW_END - WORKER_FW_BASE,
                 ("-flto", "-Oz" if profile else "-O2", "-Wl,--relax", f"-DGRID_COLS={cols}", *(["-DDM_PROFILE"] if profile else [])))
