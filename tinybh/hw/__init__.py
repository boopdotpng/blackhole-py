import functools
from pathlib import Path
from tinybh.helpers import getenv

# Build fw/ with `make -C fw`, or point TT_LOCAL_FW at another build.
DEFAULT_LOCAL_FW = str(Path(__file__).resolve().parents[2] / "fw" / "build")
FW_ABI_VERSION = 0x42480004
WORKER_ABI_OFF = 0x20

def load_fw(name:str) -> bytes: return (Path(getenv("TT_LOCAL_FW", DEFAULT_LOCAL_FW)) / name).read_bytes()

@functools.cache
def dma_images() -> tuple[bytes, bytes]: return load_fw("dma0.bin"), load_fw("dma1.bin")

@functools.cache
def cp_image() -> bytes: return load_fw("cp.bin")

@functools.cache
def worker_image() -> bytes:
  data = load_fw("worker.bin")
  if len(data) < WORKER_ABI_OFF + 4 or int.from_bytes(data[WORKER_ABI_OFF:WORKER_ABI_OFF + 4], "little") != FW_ABI_VERSION:
    raise RuntimeError("worker firmware ABI mismatch: run make -C fw")
  return data
