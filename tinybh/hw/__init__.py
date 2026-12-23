import functools
from pathlib import Path
from tinybh.helpers import getenv

# Build fw/ with `make fw`, or point TT_LOCAL_FW at another build.
DEFAULT_LOCAL_FW = str(Path(__file__).resolve().parents[2] / "fw" / "build")

def load_fw(name:str) -> bytes: return (Path(getenv("TT_LOCAL_FW", DEFAULT_LOCAL_FW)) / name).read_bytes()

@functools.cache
def dma_images() -> tuple[bytes, bytes]: return load_fw("dma0.bin"), load_fw("dma1.bin")

@functools.cache
def cp_image() -> bytes: return load_fw("cp.bin")

@functools.cache
def worker_image() -> bytes: return load_fw("worker.bin")

# the NoC library every worker keeps in L1 from boot (fw lib.c): kernel services behind a jump table at LIB_BASE
@functools.cache
def lib_image() -> bytes:
  data = load_fw("lib.bin")
  if int.from_bytes(data[:4], "little") != 0x42480002: raise RuntimeError("NoC firmware mismatch: run make -C fw")
  return data
