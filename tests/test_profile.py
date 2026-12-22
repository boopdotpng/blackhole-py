import struct, unittest
from tinybh import Device, dtypes
from tinybh.codegen import do_to_program
from tinybh.codegen.hcq2 import estimate_uop
from tinybh.dtype import AddrSpace
from tinybh.helpers import GlobalCounters, PMC, PROFILE, Target
from tinybh.renderer import Estimates
from tinybh.renderer.tt import TTRenderer, Seq, dst, kernel_5risc, lower, put, sfpmacro
from tinybh.runtime.autogen.tt import tensix as tt
from tinybh.runtime.support.tt import pmc
from tinybh.runtime.support.tt.disasm import disassemble
from tinybh.uop.ops import UOp
from tinybh.viz.serve import VizData, get_render, load_tt_counters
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
    with save_viz() as viz: p = program(s)
    self.assertEqual(p.src[3].arg, image)
    steps = {s["name"]:s["query"] for s in viz.list_items()[-1]["steps"]}
    self.assertLess(list(steps).index("TT tile graph with sync"), list(steps).index("TT linearize tiles"))
    for step in ("TT insert sync", "TRISC1 math allocate SFPU LRegs", "TRISC0 unpack form MOP and REPLAY", "BRISC register allocation"):
      self.assertIn(step, steps)
    sync = next(get_render(viz.data, steps["TT tile graph with sync"])["value"])
    code = "".join(t["st"] for t in sync["uop"])
    hoisted = next(get_render(viz.data, steps["TRISC2 pack hoist configs"])["value"])
    self.assertTrue(any("Config pack." in label and "Field(" not in label for label in (str(n["label"]) for n in hoisted["graph"].values())))
    for text in ("barrier", "WAIT", "POST", "counter", "sem", "previous epoch"): self.assertIn(text, code)
    self.assertEqual(len(get_render(viz.data, steps["View UOp List"])["tabs"]), 5)
    tabs = get_render(viz.data, steps["View Disassembly"])["tabs"]
    self.assertEqual([t["name"] for t in tabs], ["Overview", "BRISC read", "NCRISC write", "TRISC0 unpack", "TRISC1 math", "TRISC2 pack"])
    for text in ("FW_STREAM", "NoC stream", "tt.MOP", "replay[", "tt.SEMWAIT", "TRISC1 math -> TRISC2 pack"):
      self.assertIn(text, "\n".join(t["src"] for t in tabs))

  @card
  def test_launches(self):
    dev = Device[Device.DEFAULT]
    dev.synchronize()
    first, ops = len(dev.profile_events), GlobalCounters.global_ops
    run(2, 3, 32, launches=2)
    dev.synchronize()
    self.assertEqual(GlobalCounters.global_ops-ops, 2*393216)
    events = [e for e in dev.profile_events[first:] if isinstance(e, pmc.ProfileTTCounters)]
    self.assertEqual(len(events), 2 if PROFILE and PMC else 0)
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
    viz = VizData(ctxs=[{"name":"test","steps":[]}], ref_map={b"key":0})
    load_tt_counters(viz, [e,e])
    self.assertEqual([s["name"] for s in viz.ctxs[0]["steps"]], ["PMC", "PMC n2"])
    result = get_render(viz, viz.ctxs[0]["steps"][0]["query"])
    metrics = {n:(v,d) for n,v,d in result["rows"]}
    self.assertEqual(metrics["FPU %"][0], "50.00%")
    self.assertEqual(metrics["FPU %"][1]["rows"][1], (1,0,1,120,300,"40.00%"))
    self.assertEqual(metrics["L1_0_UNPACKER_0_GRANT %"][0], "80.00%")

if __name__ == "__main__": unittest.main()
