import functools, hashlib, os, re, struct, subprocess, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROLES = ("brisc", "ncrisc", "trisc0", "trisc1", "trisc2")

_hw_h = (HERE / "hw.h").read_text()
for _name, _value in re.findall(r"^#define (\w+) +(0x[0-9A-F]+|\d+|\(1u << \d+\))u? *(?://.*)?$", _hw_h, re.M):
  globals()[_name] = eval(_value.replace("u", ""), {})
def __getattr__(name: str) -> int: raise AttributeError(f"fw.{name} is not a plain numeric #define in hw.h")  # types the injected fw.NAME
_dp_m = re.search(r"#define DRAM_PORT_COORDS\b(.*?)\}\}", _hw_h, re.S)
DRAM_PORT_COORDS: tuple[int, ...] = tuple(int(x, 16) for x in re.findall(r"0x[0-9A-Fa-f]+", _dp_m.group(1))) if _dp_m else ()

CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "tinybh"
CFLAGS = [
  "--target=riscv32-none-unknown-elf", "-march=rv32im_zicsr", "-mabi=ilp32", "-Os", "-Wall", "-Wextra", "-Werror",
  "-ffunction-sections", "-fno-jump-tables", "-msmall-data-limit=0", "-nostdlib", "-fuse-ld=lld",
  "-Wl,--gc-sections,--no-relax,--build-id=none", "-I", str(HERE),
]
SOURCES = sorted(p for p in HERE.iterdir() if p.suffix in (".c", ".h"))
RET_STUB = struct.pack("<3I", 0xFFB002B7, 0x7F02A283, 0x00028067)

LINK_LD = """OUTPUT_ARCH(riscv)
_start = {base:#x};
SECTIONS
{{
  . = {base:#x};
  .text : {{
    KEEP(*(.entry))
    . = ALIGN(16);
    KEEP(*(.kapi))
    *(.text .text.*)
  }}
  .data : ALIGN(8) {{
    *(.rodata .rodata.* .srodata .srodata.*)
    *(.data .data.* .sdata .sdata.*)
    *(.bss .bss.* .sbss .sbss.* COMMON)
  }}
  ASSERT(. <= {base:#x} + {size:#x}, "image exceeds its slot")
  ASSERT(!DEFINED(kapi_table) || kapi_table == {kapi:#x}, "kernel API table moved off KAPI_BASE")
  /DISCARD/ : {{ *(.comment) *(.note*) *(.eh_frame*) *(.riscv.attributes) }}
}}
"""

def compile(srcs: list, base: int, size: int, flags: tuple[str, ...] = ()) -> bytes:
  srcs = [HERE / s for s in srcs]
  ld = LINK_LD.format(base=base, size=size, kapi=KAPI_BASE)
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

@functools.cache
def dma_images(dram_banks: int) -> tuple[bytes, bytes]:
  def image(i:int, base:int, size:int) -> bytes: return compile(["dma.c", "noc.c"], base, size, (f"-DDMA_ENGINE={i}", f"-DBANKS={dram_banks}"))
  return image(0, DMA_BRISC_BASE, DMA_BRISC_SIZE), image(1, DMA_NCRISC_BASE, DMA_NCRISC_SIZE)

@functools.cache
def cp_image(dram_banks: int) -> bytes:
  return compile(["cp.c", "noc.c"], CP_BRISC_BASE, CP_BRISC_SIZE,
                 ("-flto", "-Wl,--relax", f"-DBANKS={dram_banks}"))

# The worker firmware never touches t3..t6, so kernel values there survive a call into it (fw.KAPI_*): a call
# clobbers only ra, t0..t2 and a0..a7 (s0..s11 are callee-saved anyway).
WORKER_FIXED_REGS = ("-ffixed-x28", "-ffixed-x29", "-ffixed-x30", "-ffixed-x31")

@functools.cache
def worker_image(cols: int, dram_banks: int) -> bytes:
  return compile(["worker.c", "noc.c", "kernel_noc.c", "streams.c"], WORKER_FW_BASE, WORKER_FW_END - WORKER_FW_BASE,
                 ("-flto", "-Wl,--relax", f"-DGRID_COLS={cols}", f"-DBANKS={dram_banks}", *WORKER_FIXED_REGS))

@functools.cache
def eth_image() -> bytes:
  return compile(["eth.c"], ETH_CODE_BASE, ETH_CODE_SIZE, ("-flto", "-Wl,--relax"))

def pack_kernel(images: dict[str, bytes], *, ctrl_bytes: int = 0) -> bytes:
  if ctrl_bytes < 0 or ctrl_bytes % 4: raise ValueError(f"ctrl_bytes ({ctrl_bytes}) must be a non-negative multiple of 4")
  return _pack_kernel(tuple(sorted(images.items())), ctrl_bytes)

@functools.lru_cache(maxsize=512)
def _pack_kernel(items: tuple[tuple[str, bytes], ...], ctrl_bytes: int) -> bytes:
  images = dict(items)
  if unknown := set(images) - set(ROLES): raise ValueError(f"unknown RISC roles: {unknown}")
  if len(images) > 1:
    from ..streams import over_limit_role
    if role := over_limit_role(images):
      # Run the offending engine to report ENGINE_ERR. Its peers would wait on CBs it cannot service.
      images = {role: images[role]}
  body, offs = bytearray(), [0] * 5
  for idx, role in enumerate(ROLES):
    if not (code := images.get(role, b"")): continue
    if len(code) % 4: raise ValueError(f"{role} image size {len(code)} is not 4-byte aligned")
    body.extend(bytes(-len(body) % 16))
    offs[idx] = PROG_HDR_BYTES + len(body)
    body += code + RET_STUB
  body.extend(bytes(-len(body) % 64))
  if len(body) > CODE_SLOT_BYTES: raise MemoryError(f"kernel code ({len(body)} B) exceeds one worker code slot")
  return struct.pack("<6I", *offs, ctrl_bytes).ljust(PROG_HDR_BYTES, b"\0") + bytes(body)
