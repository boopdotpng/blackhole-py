import struct, unittest
from tinybh import Device, dtypes
from tinybh.runtime.schedule import do_to_program
from tinybh.runtime.hcq import estimate_uop
from tinybh.dtype import AddrSpace
from tinybh.helpers import GlobalCounters, PMC, Target
from tinybh.compiler.base import Estimates
from tinybh.compiler import TTRenderer, Seq, dst, kernel_5risc, lower, put, sfpmacro
from tinybh.hw import tensix as tt
from tinybh.hw import pmc
from tinybh.hw.disasm import disassemble
from tinybh.ir.ops import KernelInfo, RewriteTrace, UOp
from tinybh.runtime.device import ProfileProgramEvent
from tinybh.viz.serve import get_render, load
from tests.test_checks import one
from tests.test_kernel import card, run, sink
from tests._viz import save_viz

def program(s): return do_to_program(s, TTRenderer(Target("TT")))

class TestTTProfile(unittest.TestCase):
  def test_gemv(self):
    s = sink(2, 3, 32)
    p = program(s)
    self.assertEqual(p.src[0].arg.estimates.ops, 2*3*64*32*16*2)
    self.assertEqual(p.src[0].arg.estimates.mem, 2*3*64*4 + 2*3*32*1024*2 + 32*16*2)
    self.assertEqual(p.src[3].arg, lower.compile_kernel(s))
    self.assertEqual(program(sink(2, 3, 32, reps=3)).src[0].arg.estimates.ops, 3*p.src[0].arg.estimates.ops)
    self.assertEqual(program(kernel_5risc("manual", lambda: {}, estimates=Estimates(17))()).src[0].arg.estimates.ops, 17)

  def test_macro(self):
    mad, ld = tt.SFPMAD(a=10, b=0, c=10), tt.SFPLOADMACRO(lreg=0, format=tt.SfpuFormat.FP32)
    seq = Seq(mad=(0, 0, 0xc0), store=(1, 0x40))
    s = one(lambda x: put(d:=put(dst(1, depth=1), x), sfpmacro(d, (ld,), (mad,), (seq,))))
    n = UOp.param(2, dtypes.int, addrspace=AddrSpace.ALU, vmin_vmax=(1,12), name="n")
    p = program(s.replace(src=(s.src[0], UOp.special(n, "cores"))))
    self.assertEqual(estimate_uop(p.call(*[UOp.const(3,dtypes.int)]*3)).ops, 3*256*2)
    listing = disassemble(p.src[3].arg)[4]["src"]
    for text in ("capture SFPMACRO template[0]", "mad delay=0 T0 SFPMAD", "store delay=1 SFPSTORE", "run SFPMACRO seq[0]"):
      self.assertIn(text, listing)

  def test_viz(self):
    s = sink(2, 3, 32, act="sfpu")
    image = lower.compile_kernel(s)
    with save_viz() as out: p = program(s)
    self.assertEqual(p.src[3].arg, image)
    viz, = out
    # the kernel and nothing else, from its UOps to its machine code. What a RISC's stream goes through is under it
    kernel, = viz.ctxs
    self.assertEqual(kernel["name"], s.arg.name)
    names = [s["name"] for s in kernel["steps"]]
    steps = {s["name"]:s["query"] for s in kernel["steps"]}
    self.assertEqual((names[0], names[-1]), ("kernel UOps", "machine code"))
    order = ["add control flow", "place L1 and Dst", "tile graph with sync", "linearize tiles", "insert sync", "BRISC instructions", "BRISC register allocation",
             "NCRISC instructions", "TRISC0 unpack instructions", "TRISC0 unpack form MOP and REPLAY", "TRISC1 math instructions",
             "TRISC1 math allocate SFPU LRegs", "TRISC2 pack instructions", "TRISC2 pack hoist configs"]
    self.assertEqual(sorted(order, key=names.index), order)
    self.assertTrue(all(s["depth"] == (s["name"].startswith(("BRISC", "NCRISC", "TRISC")) and not s["name"].endswith(" instructions")) for s in kernel["steps"]))
    sync = next(get_render(viz, steps["tile graph with sync"])["value"])
    code = "".join(t["st"] for t in sync["uop"])
    hoisted = next(get_render(viz, steps["TRISC2 pack hoist configs"])["value"])
    self.assertTrue(any("Config pack." in label and "Field(" not in label for label in (str(n["label"]) for n in hoisted["graph"].values())))
    for text in ("barrier", "WAIT", "POST", "counter", "sem", "previous epoch"): self.assertIn(text, code)
    tabs = get_render(viz, steps["machine code"])["tabs"]
    self.assertEqual([t["name"] for t in tabs], ["Overview", "BRISC read", "NCRISC write", "TRISC0 unpack", "TRISC1 math", "TRISC2 pack"])
    for text in ("FW_STREAM", "NoC stream", "tt.MOP", "replay[", "tt.SEMWAIT", "TRISC1 math -> TRISC2 pack"):
      self.assertIn(text, "\n".join(t["src"] for t in tabs))

  def test_viz_only_kernels(self):
    # a compile that isn't a TT kernel's leaves nothing, one that fails what it got to
    with save_viz() as out:
      do_to_program(UOp.param(0, dtypes.int, 1, "CPU").index(0).store(UOp.const(1, dtypes.int)).sink(arg=KernelInfo("host")), Device.renderer_for("CPU"))
      with self.assertRaises(lower.Unsupported): program(one(lambda x: put(dst(1, depth=2, at=40), x)))
    failed, = out[0].ctxs
    self.assertEqual((failed["steps"][0]["name"], "machine code" in [s["name"] for s in failed["steps"]]), ("kernel UOps", False))

  @card
  def test_launches(self):
    dev = Device[Device.DEFAULT]
    dev.synchronize()
    first, ops = len(dev.profile_events), GlobalCounters.global_ops
    run(2, 3, 32, launches=2)
    dev.synchronize()
    self.assertEqual(GlobalCounters.global_ops-ops, 2*393216)
    events = [e for e in dev.profile_events[first:] if isinstance(e, pmc.ProfileTTCounters)]
    self.assertEqual(len(events), 2 if PMC else 0)
    for e in events:
      self.assertEqual(len(e.rows), 2*pmc.row_bytes(e.names))
      if "FPU" in e.names: self.assertGreater(next(r[1] for r in pmc.unpack(e)["rows"] if r[0]=="FPU"), 0)

  def test_pmc(self):
    self.assertEqual(len({n for i in range(6) for events in pmc.counters(i).values() for n in events.values()}), 169)
    for i in range(6):
      self.assertEqual(pmc.row_bytes(pmc.selection(i, "")[0]), 64)
      self.assertLessEqual(pmc.row_bytes(pmc.selection(i, "all")[0]), pmc.MAX_BYTES)
    self.assertEqual(pmc.selection(0, "FPU,SFPU")[0], ("FPU_CYCLES","FPU","SFPU"))
    with self.assertRaisesRegex(ValueError, "unknown TT counters"): pmc.selection(0, "bad")
    names = ("FPU_CYCLES","FPU","L1_0_UNPACKER_0","L1_0_UNPACKER_0_GRANT")
    rows = b"".join(struct.pack("<4I", *r).ljust(pmc.row_bytes(names),b"\0") for r in [(100,80,4,2),(300,120,6,6)])
    e = pmc.ProfileTTCounters("TT", "test", b"key", names, rows)
    # without rewrites a kernel has its machine code and its launches, the longest first
    viz = load(RewriteTrace([], {}), [ProfileProgramEvent("TT", "test", lower.compile_kernel(sink(2, 3, 32)), 0, b"key"), e, e])
    kernel, = viz.ctxs
    self.assertEqual((kernel["name"], [s["name"] for s in kernel["steps"]]), ("test", ["machine code", "hardware counters"]))
    table = get_render(viz, kernel["steps"][1]["query"])
    self.assertEqual([r[0] for r in table["rows"]], ["all 2", "1", "2"])
    self.assertEqual(table["rows"][0][:3], ["all 2", 300, "50.0%"])
    metrics = {n:(v,d) for n,v,d in table["rows"][1][-1]["rows"]}
    self.assertEqual(metrics["FPU %"][0], "50.00%")
    self.assertEqual(metrics["FPU %"][1]["rows"][1], (1,0,1,120,300,"40.00%"))
    self.assertEqual(metrics["L1_0_UNPACKER_0_GRANT %"][0], "80.00%")
    row, = pmc.summarize([e, e], "TES")
    self.assertEqual({k:row[k] for k in ("kernel", "launches", "cores", "cycles", "FPU %", "L1 unpA %")},
                     {"kernel":"test", "launches":2, "cores":2, "cycles":300, "FPU %":50.0, "L1 unpA %":80.0})
    self.assertEqual(pmc.summarize([e], "nope"), [])
    self.assertRegex(pmc.table([row]), r"test +2 +2 +300 +100\.0% +50\.0 +80\.0$")
  def test_disassembly_sizes(self):
    from tinybh.hw.disasm import code_sizes
    sizes = code_sizes(lower.compile_kernel(sink(2, 3, 32)))
    self.assertEqual([r for r,_,_ in sizes], ["BRISC", "NCRISC", "TRISC0", "TRISC1", "TRISC2"])
    self.assertTrue(all(rv > 0 and (tensix > 0) == r.startswith("TRISC") for r,rv,tensix in sizes))

if __name__ == "__main__": unittest.main()
