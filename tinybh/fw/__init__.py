import functools, hashlib, os, re, struct, subprocess, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

ROLES = ("brisc", "ncrisc", "trisc0", "trisc1", "trisc2")  # ROLE_* in hw.h

# hw.h is the one copy of the L1 layout and MMIO addresses; its plain numeric #defines become fw.NAME here.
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
SOURCES = sorted(p for p in HERE.iterdir() if p.suffix in (".c", ".S", ".h", ".ld"))  # all of it goes in the cache key

# Return stub appended to every role body: lui t0, 0xFFB00; lw t0, 0x7F0(t0); jr t0  (jumps through RETURN_PC)
RET_STUB = struct.pack("<3I", 0xFFB002B7, 0x7F02A283, 0x00028067)

def compile(srcs: list, base: int, size: int, flags: tuple[str, ...] = (), ld: str = "link.ld") -> bytes:
  srcs = [HERE / s for s in srcs]
  key = hashlib.sha256(repr((CFLAGS, flags, srcs, base, size, ld)).encode())
  for p in (*SOURCES, *srcs): key.update(p.read_bytes())
  if (out := CACHE / f"{key.hexdigest()[:24]}.bin").exists(): return out.read_bytes()
  CACHE.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(dir=CACHE) as d:
    for cmd in (
      ["clang", *CFLAGS, *flags, f"-Wl,--defsym=BASE={base:#x},--defsym=SIZE={size:#x}", "-T", str(HERE / ld),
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

# TINYBH_PERF_COUNTERS=1 boots workers with a profiling image that brackets every launch with a start/stop of the Tensix
# perf counters (tinybh.counters). Built -Oz to fit the slot; the default image is unchanged.
PERF_COUNTERS = os.environ.get("TINYBH_PERF_COUNTERS", "0") not in ("", "0")

@functools.cache
def worker_image(cols: int, dram_banks: int) -> bytes:
  """One resident image for all 5 worker RISCs; BRISC enters at WORKER_FW_BASE and starts the others."""
  perf = ("-DPERF_COUNTERS", "-Oz") if PERF_COUNTERS else ()
  return compile(["worker.c", "call.S", "noc.c"], WORKER_FW_BASE, WORKER_FW_END - WORKER_FW_BASE,
                 ("-flto", "-Wl,--relax", f"-DGRID_COLS={cols}", f"-DBANKS={dram_banks}", *perf))

@functools.cache
def eth_image() -> bytes:
  """Resident ERISC1 transparent NoC-over-Ethernet packet bridge."""
  return compile(["eth.c"], ETH_CODE_BASE, ETH_CODE_SIZE, ("-flto", "-Wl,--relax"))

def compile_kernel(srcs: list, role: str, flags: tuple[str, ...] = ()) -> bytes:
  """Compile a position-independent C kernel for `role`; its `.entry` must end by jumping to `_end`, where RET_STUB goes."""
  return compile(srcs, 0, L1_SIZE, ("-mcmodel=medany", f"-DROLE={ROLES.index(role)}", *flags), ld="kernel.ld")

def pack_kernel(images: dict[str, bytes], *, ctrl_bytes: int = 0) -> tuple[bytes, int]:
  """Pack per-role code + RET_STUB behind a 64-byte header (role offsets[5] + ctrl_bytes); returns (blob, prog_key)."""
  if ctrl_bytes < 0 or ctrl_bytes % 4: raise ValueError(f"ctrl_bytes ({ctrl_bytes}) must be a non-negative multiple of 4")
  return _pack_kernel(tuple(sorted(images.items())), ctrl_bytes)

@functools.lru_cache(maxsize=512)
def _pack_kernel(items: tuple[tuple[str, bytes], ...], ctrl_bytes: int) -> tuple[bytes, int]:
  images = dict(items)
  if unknown := set(images) - set(ROLES): raise ValueError(f"unknown RISC roles: {unknown}")
  body, offs = bytearray(), [0] * 5
  for idx, role in enumerate(ROLES):
    if not (code := images.get(role, b"")): continue
    if len(code) % 4: raise ValueError(f"{role} image size {len(code)} is not 4-byte aligned")
    body.extend(bytes(-len(body) % 16))
    offs[idx] = PROG_HDR_BYTES + len(body)
    body += code + RET_STUB
  body.extend(bytes(-len(body) % 64))
  if len(body) > CODE_SLOT_BYTES: raise MemoryError(f"kernel code ({len(body)} B) exceeds one worker code slot")
  blob = struct.pack("<6I", *offs, ctrl_bytes).ljust(PROG_HDR_BYTES, b"\0") + bytes(body)
  return blob, int.from_bytes(hashlib.sha256(blob).digest()[:4], "little") or 1
