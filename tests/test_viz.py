"""Blackhole views, including multi-launch profiles. No device required."""
import io, json, pickle, struct, unittest
from contextlib import redirect_stdout
from decimal import Decimal
from unittest.mock import patch
from tests._viz import save_viz
from tests.test_kernel import card, lowered, run as run_gemv, sink
from tests.test_checks import one
from tinybh import Device, dtypes
from tinybh.compiler import Seq, TTRenderer, dst, kernel_5risc, lower, put, sfpmacro
from tinybh.compiler.base import Estimates
from tinybh.dtype import AddrSpace
from tinybh.helpers import GlobalCounters, PMC, ProfilePointEvent, ansistrip
from tinybh.hw import pmc, tensix as tt
from tinybh.hw.disasm import code_sizes, disassemble
from tinybh.hw.program import DATA_BASE, L1_END
from tinybh.hw.viz import memory_map
from tinybh.ir.ops import KernelInfo, RewriteTrace, UOp
from tinybh.runtime.device import ProfileProgramEvent, ProfileGraphEntry, ProfileGraphEvent
from tinybh.runtime.hcq import estimate_uop
from tinybh.runtime.schedule import do_to_program
from tinybh.viz import serve, cli

def sample(cycles=1350, fpu=675, device="TT"):
  names = ("FPU_CYCLES","FPU","SFPU","UNPACK_CYCLES","UNPACK0_BUSY_THREAD0","PACK_CYCLES","PACKER_BUSY",
           "L1_0_UNPACKER_0","L1_0_UNPACKER_0_GRANT")
  rows = [(cycles,fpu,135,100,80,400,120,4,2), (0,0,0,100,40,400,200,0,0)]
  return pmc.ProfileTTCounters(device, "gemv", b"k", names, b"".join(struct.pack("<9I", *r).ljust(pmc.row_bytes(names),b"\0") for r in rows))

def profile(duration=20):
  return [ProfileProgramEvent("TT","gemv",None,0,b"k"), ProfilePointEvent("TT","alloc",5,{"nbytes":256},Decimal(0)),
          *(ProfilePointEvent("TT","exec",i,{"name":"gemv","program":b"k","bufs":[5],"inputs":[0],"outputs":[],
            "estimates":(6000,1200,2400)},Decimal(i)) for i in (1,2)),
          ProfileGraphEvent([ProfileGraphEntry("TT","gemv",0,1,b"k"),ProfileGraphEntry("TT","tt_send",2,3),
                             ProfileGraphEntry("TT","gemv",4,5,b"k")],list(map(Decimal,[5,15,10,18,20,20+duration]))),
          sample(),sample(2700,2700)]

class TestViews(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    with save_viz() as out: do_to_program(sink(2,3,32,act="sfpu"), TTRenderer("TT"))
    cls.data = serve.load(pickle.loads(pickle.dumps(out[0].trace)), [])
    cls.steps = {s["name"]:s for s in cls.data.ctxs[0]["steps"]}

  def view(self,name): return serve.get_render(self.data,self.steps[name]["query"].replace("/rewrites","/view"))

  def test_layout(self):
    layout = self.view("place L1 and Dst")["layout"]
    l1 = layout["l1"]
    self.assertEqual(l1["size"],L1_END)
    self.assertEqual(l1["used"]+l1["free"],L1_END)
    self.assertEqual(sum(r["size"] for r in l1["regions"][:5]),DATA_BASE)
    self.assertEqual(layout["dst"]["buffers"][0]["starts"],[0,16])
    for text in ("0x180000","32b","16b","CB control","free"): self.assertIn(text,cli.fmt_layout(layout))

  def test_failed_kernel_trace(self):
    with save_viz() as out:
      with self.assertRaises(NotImplementedError):
        do_to_program(UOp.param(0, dtypes.int, 1, "TT").index(0).store(UOp.const(1, dtypes.int)).sink(arg=KernelInfo("not_tt")), TTRenderer("TT"))
      with self.assertRaises(lower.Unsupported): do_to_program(one(lambda x: put(dst(1,depth=2,at=40),x)), TTRenderer("TT"))
    failed, = out[0].ctxs
    self.assertEqual(failed["steps"][0]["name"],"kernel UOps")
    self.assertNotIn("machine code", [s["name"] for s in failed["steps"]])

  def test_estimates_and_disasm(self):
    s = sink(2, 3, 32)
    p = do_to_program(s, TTRenderer("TT"))
    self.assertEqual(p.src[0].arg.estimates.ops, 2*3*64*32*16*2)
    self.assertEqual(p.src[0].arg.estimates.mem, 2*3*64*4 + 2*3*32*1024*2 + 32*16*2)
    self.assertEqual(do_to_program(kernel_5risc("manual", lambda: {}, estimates=Estimates(17))(), TTRenderer("TT")).src[0].arg.estimates.ops, 17)
    self.assertEqual([r for r,_,_ in code_sizes(p.src[3].arg)], ["BRISC", "NCRISC", "TRISC0", "TRISC1", "TRISC2"])
    mad, ld = tt.SFPMAD(a=10, b=0, c=10), tt.SFPLOADMACRO(lreg=0, format=tt.SfpuFormat.FP32)
    sm = one(lambda x: put(d:=put(dst(1, depth=1), x), sfpmacro(d, (ld,), (mad,), (Seq(mad=(0, 0, 0xc0), store=(1, 0x40)),))))
    n = UOp.param(2, dtypes.int, addrspace=AddrSpace.ALU, vmin_vmax=(1,12), name="n")
    pm = do_to_program(sm.replace(src=(sm.src[0], UOp.special(n, "cores"))), TTRenderer("TT"))
    self.assertEqual(estimate_uop(pm.call(*[UOp.const(3,dtypes.int)]*3)).ops, 3*256*2)
    listing = disassemble(pm.src[3].arg)[4]["src"]
    for text in ("capture SFPMACRO template[0]", "mad delay=0 T0 SFPMAD", "store delay=1 SFPSTORE", "run SFPMACRO seq[0]"):
      self.assertIn(text, listing)

  def test_alias(self):
    k = lowered(sink(2,3,32))
    a,b,*_ = [b for b in k.bufs.values() if b.l1]
    b.at = a.at
    k.bufs = {a.u:a, b.u:b}
    l1 = memory_map(k)["l1"]
    self.assertEqual(l1["used"],DATA_BASE+sum(r["size"] for r in l1["regions"] if r["kind"] == "ring")-min(a.size,b.size))
    self.assertIn(b.u.arg.slot,next(r for r in l1["regions"] if r.get("slot")==a.u.arg.slot)["aliases"])

  def test_swimlane(self):
    view = self.view("insert sync")["swimlane"]
    self.assertEqual(view["lanes"],["BRISC","NCRISC","TRISC0 unpack","TRISC1 math","TRISC2 pack"])
    events = view["events"]
    self.assertTrue(any(e["kind"]=="loop" and e["depth"] for e in events))
    self.assertTrue(any(e.get("lag") for e in events))
    for e in events:
      if e["kind"] == "WAIT":
        post, = [p for p in events if p["kind"]=="POST" and p["edge"]==e["edge"]]
        self.assertEqual(post["resource"],e["resource"])
        self.assertEqual(events.index(e)<events.index(post),bool(e["lag"]))

  def test_linear(self):
    with patch.object(serve,"uop_to_json",side_effect=AssertionError):
      for name,step in self.steps.items():
        if step.get("view") == "instructions":
          view = self.view(name)
          self.assertIn("instructions",view)
          if name.endswith(" instructions"): self.assertNotIn("previous",view)
          else: self.assertEqual(view["previous"].split()[0],name.split()[0])
    name = "TRISC2 pack hoist configs"
    r = next(serve.get_render(self.data,self.steps[name]["query"])["value"])
    self.assertTrue(r["graph"])
    self.assertEqual(r["previous"],"TRISC2 pack instructions")
    self.assertTrue(r["pass_diff"][0].startswith("--- "))
    self.assertIn("TRISC1 math -> TRISC2 pack","\n".join(r["instructions"]))

  def test_pmc_only_disassembly(self):
    kernel, = self.data.trace.kernels
    event = ProfileProgramEvent("TT","gemv",kernel.binary,0,b"k")
    object.__setattr__(event,"info",kernel.info)
    data = serve.load(RewriteTrace([],{}),[event,sample()])
    tabs = serve.get_render(data,data.ctxs[0]["steps"][0]["query"])["tabs"]
    self.assertIn("TRISC1 math -> TRISC2 pack","\n".join(t["src"] for t in tabs))

class TestProfileViews(unittest.TestCase):
  def decode(self,events):
    return cli.decode_profile(serve.get_profile(serve.load(RewriteTrace([],{}),events),events))

  def test_grid(self):
    grid = pmc.grid(sample())
    self.assertEqual((grid["width"],grid["height"]),(14,10))
    m = grid["metrics"]
    for name,values in [("gap",[0,1350]),("FPU %",[50,None]),("L1 unpA %",[50,None]),("unpackA %",[80,40]),("pack %",[30,50])]:
      self.assertEqual(m[name],values)
    self.assertEqual(pmc.wall_time(1350000),"1.00 ms")
    self.assertEqual(pmc.wall_time(1350),"1.00 us")

  def test_timeline(self):
    decoded = self.decode(profile())
    self.assertEqual(list(decoded["layout"]),["TT COMPUTE","TT COPY","TT Memory"])
    self.assertEqual(decoded["ordinals"]["TT COMPUTE"],[0,1])
    self.assertEqual(decoded["peak"],256)
    self.assertEqual([e["key"] for e in decoded["layout"]["TT COMPUTE"]["events"]],[1,2])
    row, = decoded["summary"]
    self.assertEqual((row["us"],row["avg_us"],row["pct"],row["count"],row["ref"]),(30,15,75,2,0))
    self.assertAlmostEqual(row["rates"]["B/s DRAM"],80e6,delta=1)
    self.assertAlmostEqual(row["rates"]["B/s L1"],160e6,delta=1)
    self.assertEqual(row["pmc"]["FPU %"],83.3)

  def test_per_device(self):
    events = [ProfileGraphEvent([ProfileGraphEntry(d,"gemv",0,1,b"k") for d in ("TT","TT:1")],[Decimal(0),Decimal(3)]),
              sample(device="TT:1"),sample()]
    self.assertEqual(self.decode(events)["ordinals"],{"TT":[1],"TT:1":[0]})

  def test_lazy_counters(self):
    data = serve.load(RewriteTrace([],{}),profile())
    query = data.ctxs[0]["steps"][-1]["query"]
    self.assertEqual(serve.get_render(data,query+"&lazy=1")["rows"][1][-1],{"launch":1})
    self.assertEqual(serve.get_render(data,query+"&launch=0")["grid"]["metrics"]["cycles"][0],1350)
    self.assertEqual(serve.get_render(data,query+"&launch=1&summary=1")["summary"]["FPU %"],100)

  def test_compare(self):
    new = profile(50)
    new[-1] = sample()
    row, = cli.compare(profile(),new)
    self.assertEqual((row["delta"]["us"],row["pct"]),(30,100))
    self.assertAlmostEqual(row["delta"]["FPU %"],-33.3)
    self.assertIn("removed",cli.fmt_compare(next(cli.compare(profile(),[]))))
    self.assertIn("added",cli.fmt_compare(next(cli.compare([],profile()))))

  def test_compare_cli(self):
    with redirect_stdout(out:=io.StringIO()), patch.object(serve,"load_pickle",side_effect=[profile(),profile(50)]):
      cli.main(cli.get_arg_parser().parse_args(["--compare",__file__,__file__,"--json"]))
    self.assertEqual(json.loads(out.getvalue())["pct"],100)

  def test_cli(self):
    def run(*args):
      with redirect_stdout(out:=io.StringIO()), patch.object(serve,"load_pickle",side_effect=lambda path,default: profile() if path=="run" else default):
        cli.main(cli.get_arg_parser().parse_args([*args,"--paths","run"]))
      return ansistrip(out.getvalue())
    text = run("--pmc","--grid")
    for part in ("1.50 us","y/x","cycles","FPU %","L1 unpA %"): self.assertIn(part,text)
    self.assertEqual(json.loads(run("--pmc","--json"))["avg_us"],1.5)
    for track in ("TT COPY", "TT COMPUTE"): self.assertIn(track,run("--timeline"))

  def test_pmc_selection(self):
    self.assertEqual(len({n for i in range(6) for events in pmc.counters(i).values() for n in events.values()}), 169)
    for i in range(6):
      self.assertEqual(pmc.row_bytes(pmc.selection(i, "")[0]), 64)
      self.assertLessEqual(pmc.row_bytes(pmc.selection(i, "all")[0]), pmc.MAX_BYTES)
    self.assertEqual(pmc.selection(0, "FPU,SFPU")[0], ("FPU_CYCLES","FPU","SFPU"))
    with self.assertRaisesRegex(ValueError, "unknown TT counters"): pmc.selection(0, "bad")

  @card
  def test_launches(self):
    dev = Device[Device.DEFAULT]
    dev.synchronize()
    first, ops = len(dev.profile_events), GlobalCounters.global_ops
    run_gemv(2, 3, 32, launches=2)
    dev.synchronize()
    self.assertEqual(GlobalCounters.global_ops-ops, 2*393216)
    events = [e for e in dev.profile_events[first:] if isinstance(e, pmc.ProfileTTCounters)]
    self.assertEqual(len(events), 2 if PMC else 0)
    for e in events:
      self.assertEqual(len(e.rows), 2*pmc.row_bytes(e.names))
      if "FPU" in e.names: self.assertGreater(next(r[1] for r in pmc.unpack(e)["rows"] if r[0]=="FPU"), 0)

if __name__ == "__main__": unittest.main()
