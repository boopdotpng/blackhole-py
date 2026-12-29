"""Cross-check the Python wire contract with RV32/RV64 layouts and linked images."""
import argparse, pathlib, struct, subprocess
from tinybh.asm import SERVICES
from tinybh.autogen.rv32 import jal
from tinybh.runtime import abi
from tinybh import x280

def check_abi(cxx):
  aliases = dict(L1_END="L1_SIZE", LINK_WORK="link_work(0)",
                 RING_DEPTH="QUEUE_DEPTH", RING_ENTRY="QUEUE_ENTRY_BYTES / 4", PKT_SIZE="PKT_BYTES",
                 PROG_MAX_BYTES="PROG_SLOT_BYTES", NOC_QUEUE_DEPTH="QN")
  host_only = {"ERISC_PC", "ERISC_RESET", "ERISC_CODE", "DRAM_BASE", "DRAM_PAGE", "ARENA_MIN",
               "STAGE_SLOTS", "STAGE_CHUNK", "FACE_COLS", "SRCA_MAX_FACES", "SRCB_MAX_FACES",
               "DST_F32_FACES", "GRID_COLS"}
  checks = {aliases.get(k, k): v for k, v in vars(abi).items() if k.isupper() and type(v) is int and k not in host_only}
  checks["X280_NOC"] = abi.X280_TILE[1] << 6 | abi.X280_TILE[0]
  for typename, fields in {
    "SyncPkt": "opcode flags addr_lo addr_hi value",
    "CopyPkt": "opcode flags dst_lo dst_hi src_lo src_hi bytes",
    "LinkPkt": "opcode flags addr_lo addr_hi bytes coord",
    "CpuCallPkt": "opcode op_id flags arg_bytes res_lo res_hi",
    "ExecPkt": "opcode arg_bytes prog_lo prog_hi prog_bytes pad id_lo id_hi",
  }.items():
    checks[f"sizeof({typename})"] = abi.PKT_SIZE
    for i, field in enumerate(fields.split()): checks[f"offsetof({typename}, {field})"] = i * 4

  # Cross-check X280 host <-> firmware MMIO structs and SampleArgs against Python layouts.
  checks.update({
    "sizeof(AuxMailbox)": 64, "offsetof(AuxMailbox, cluster_id)": 4, "offsetof(AuxMailbox, trap_cause)": 0x3C,
    "sizeof(RingEntry)": abi.RING_ENTRY * 4, "sizeof(ProfEvent)": 32,
    "offsetof(CtrlHdr, timeline)": 8, "offsetof(CtrlHdr, ready)": 32,
    "offsetof(StatsBlock, prof_head)": 36, "offsetof(StatsBlock, trap_cause)": 96,
    "offsetof(StatsBlock, trap_epc)": 128, "offsetof(StatsBlock, trap_tval)": 160,
    "offsetof(StatsBlock, sample_read_ticks)": 192, "offsetof(StatsBlock, aux_mask)": 208,
    "sizeof(OobCtrl)": 48, "sizeof(OobSample)": x280._OOB_DTYPE.itemsize,
    "sizeof(SampleArgs)": abi.SAMPLE_ARG_BYTES,
  })
  off = 0
  for name, fmt in x280._SAMPLE_FIELDS:
    checks[f"offsetof(SampleArgs, {name})"] = off
    off += struct.calcsize("<" + fmt)
  for name, (dt, off) in x280._OOB_DTYPE.fields.items():
    checks[f"offsetof(OobSample, {name})"] = off

  source = '#include "abi.hpp"\n#include "x280_sampler.hpp"\n'
  source += "".join(f"static_assert({k} == {v});\n" for k, v in checks.items())
  for arch in ("riscv32", "riscv64"):
    subprocess.run([cxx, f"--target={arch}-none-unknown-elf", "-std=c++23", "-I.", "-x", "c++", "-fsyntax-only", "-"],
                   input=source, text=True, check=True)
  print(f"PASS: {len(checks)} host/firmware ABI checks")

def check_images(out):
  rnmi_sz = (out / "rnmi.bin").stat().st_size
  assert 0 < rnmi_sz <= 0x3C, f"RNMI ({rnmi_sz} B) overlaps parked flags"
  print(f"{'rnmi':8} {rnmi_sz:5} /    60 bytes")
  for name, base, bits in (("erisc", abi.ERISC_CODE, 32), ("worker", abi.WORKER_BASE, 32), ("x280", 0, 64)):
    elf = out / f"{name}.elf"
    data = (out / f"{name}.bin").read_bytes()
    header = elf.read_bytes()[:52]
    assert header[:6] == b"\x7fELF" + bytes([bits // 32, 1]) and struct.unpack_from("<H", header, 18)[0] == 243, name
    assert struct.unpack_from("<I" if bits == 32 else "<Q", header, 24)[0] == base, name
    symbols = subprocess.check_output(["llvm-nm", "--defined-only", elf], text=True)
    addr = {sym: int(a, 16) for a, _, sym in (line.split() for line in symbols.splitlines())}
    assert addr["_start"] == base and 0 < len(data) == addr["__file_end"] - base, name
    used = addr["__image_end"] - base
    if bits == 32: assert addr["__file_end"] == addr["__image_end"], f"{name} has uninitialized .bss"
    assert len(data) <= used <= addr["__image_budget"], name
    assert not subprocess.check_output(["llvm-nm", "--undefined-only", elf]), name
    print(f"{name:8} {used:5} / {addr['__image_budget']:5} bytes")
    if name == "worker":
      assert sorted(SERVICES) == list(range(base + 4, base + 0x1C, 4))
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