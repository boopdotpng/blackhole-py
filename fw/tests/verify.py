"""Cross-check the Python wire contract with RV32 layout and linked images."""
import argparse, pathlib, struct, subprocess
from tinybh.runtime.abi import GRID_ROWS
from tinybh.asm import SERVICES
from tinybh.autogen.rv32 import jal
from tinybh.runtime import abi

def check_abi(cxx):
  # Host aliases and units differ in a few places. Compile the assertions for
  # the device, so Python never has to parse C++ or guess target alignment.
  aliases = dict(L1_END="L1_SIZE", LINK_WORK="link_work(0)", STATE="QUEUE_STATE",
                 STATE_SIZE="QUEUE_STATE_SIZE", WPTR="QUEUE_WPTR", READY="QUEUE_READY",
                 RING_DEPTH="QUEUE_DEPTH", RING_ENTRY="QUEUE_ENTRY_BYTES / 4", PKT_SIZE="PKT_BYTES",
                 QUEUE_FW_BASE="CP_BRISC_BASE", PROG_MAX_BYTES="PROG_SLOT_BYTES", NOC_QUEUE_DEPTH="QN")
  host_only = {"ERISC_PC", "ERISC_RESET", "ERISC_CODE", "DRAM_BASE", "DRAM_PAGE", "ARENA_MIN",
               "STAGE_SLOTS", "STAGE_CHUNK", "FACE_COLS", "SRCA_MAX_FACES", "SRCB_MAX_FACES", "DST_F32_FACES", "GRID_COLS"}
  checks = {aliases.get(k, k): v for k, v in vars(abi).items() if k.isupper() and type(v) is int and k not in host_only}
  checks.update({"GRID_ROWS": GRID_ROWS, "QUEUE_RPTR": abi.WPTR + 4, "DMA_BRISC_BASE": abi.QUEUE_FW_BASE})
  for code, name in enumerate(abi.QUEUE_FAULT_NAMES):
    checks[f"static_cast<u32>(QueueFault::{name})"] = code
  # Match the word order used by struct.pack in runtime/graph.py and card.py.
  for typename, fields in {
    "SyncPkt": "opcode flags addr_lo addr_hi value_lo value_hi",
    "CopyPkt": "opcode flags dst_lo dst_hi src_lo src_hi bytes",
    "LinkPkt": "opcode flags addr_lo addr_hi bytes coord",
    "ExecPkt": "opcode arg_bytes prog_lo prog_hi prog_bytes flags id_lo id_hi payload",
    "FaultRecord": "code sequence offset opcode expected remaining",
  }.items():
    for i, field in enumerate(fields.split()): checks[f"offsetof({typename}, {field})"] = i * 4
  source = '#include "abi.hpp"\n#include "hw/noc.hpp"\n'
  source += "".join(f"static_assert({k} == {v});\n" for k, v in checks.items())
  subprocess.run([cxx, "--target=riscv32-none-unknown-elf", "-std=c++23", "-Iinclude", "-Iinclude/hw", "-x", "c++", "-fsyntax-only", "-"],
                 input=source, text=True, check=True)
  print(f"PASS: {len(checks)} host/firmware ABI checks")

def check_images(out):
  for name, base in (("cp", abi.QUEUE_FW_BASE), ("dma0", abi.QUEUE_FW_BASE), ("dma1", abi.DMA_NCRISC_BASE),
                     ("erisc", abi.ERISC_CODE), ("worker", abi.WORKER_BASE)):
    elf = out / f"{name}.elf"
    data = (out / f"{name}.bin").read_bytes()
    header = elf.read_bytes()[:52]
    assert header[:6] == b"\x7fELF\x01\x01" and struct.unpack_from("<H", header, 18)[0] == 243, name
    assert struct.unpack_from("<I", header, 24)[0] == base, name
    symbols = subprocess.check_output(["llvm-nm", "--defined-only", elf], text=True)
    addr = {sym: int(a, 16) for a, _, sym in (line.split() for line in symbols.splitlines())}
    assert addr["_start"] == base and 0 < len(data) == addr["__image_end"] - base <= addr["__image_budget"], name
    assert not subprocess.check_output(["llvm-nm", "--undefined-only", elf]), name
    print(f"{name:8} {len(data):5} / {addr['__image_budget']:5} bytes")
    if name == "worker":
      assert struct.unpack_from("<I", data, abi.WORKER_ABI_OFF)[0] == abi.FW_ABI_VERSION
      assert sorted(SERVICES) == list(range(base + 4, base + abi.WORKER_ABI_OFF, 4))
      entries = {base: "_brisc_boot", **{pc: service.name.lower() for pc, service in SERVICES.items()}}
      for pc, entry in entries.items():
        assert struct.unpack_from("<I", data, pc - base)[0] == jal(0, addr[entry] - pc), entry

if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("out", type=pathlib.Path)
  parser.add_argument("--cxx")
  args = parser.parse_args()
  if args.cxx: check_abi(args.cxx)
  check_images(args.out)
