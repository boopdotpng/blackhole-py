"""Source-level hardware report from the verified program and final SFPU emission."""
from pathlib import Path
from tinybh.arch import DST_F32_FACES, SFPU_LREGS
from tinybh.dtype import dtypes
from tinybh.hw.program import DATA_BASE
from tinybh.kernel.ir import (Copy, Elw, Gather, Group, LINK, Mov, Mvmul, Pack, RISC_NAMES, SRCA, SRCB, Scope, Send,
                              SfpMacro, Sfpu, Unpack, _fmt_stmt, effect, face_shape, walk_nodes)
from tinybh.kernel.place import peak_dst
from tinybh.kernel.view import View, source_line

def _bytes(n):
  return f"{n/1024:g} KiB" if n >= 1024 else f"{n} B"

def stats(p):
  uses = p.sfpu_stats.values()
  return dict(peak_dst=peak_dst(p.bufs.values())[0], peak_lregs=max((n for n,_,_ in uses), default=0), splits=len(p.splits),
              interleave2=sum(i for _,i,_ in uses), SFPLOADMACRO=sum(m for _,_,m in uses))

def _geometry(v):
  from math import prod
  dims = face_shape(v)
  return f"{prod(dims[:-2])} × {dims[-2]}×{dims[-1]} {v.dtype.name}"

def _details(p,s):
  r = p.resolved.get(s)
  if isinstance(s,Copy):
    via = "DRAM → L1" if s.src.buf.dram else "L1 → DRAM" if s.dst.buf.dram else "L1 → peer L1"
    if s.route is LINK: via += " via Ethernet" + (f" to device {s.device}" if s.device is not None else "")
    if isinstance(s.route,Group): via += f" multicast NoC{s.route.noc}"
    if isinstance(s.route,Gather): via += " gather"
    if isinstance(s.route,Send): via += " send"
    local = s.local if s.dma else s.dst
    b = p.bufs[local.buf]
    ring = f"   ring ×{b.depth} = {_bytes(b.size)}" if b.depth > 1 else ""
    size = _bytes(s.src.nbytes)
    if s.src.layout.name == "TILED" and s.src.ndim >= 2 and s.src.shape[-1] == 16:
      size = f"{s.src.faces} {s.src.dtype.name} faces × {_bytes(s.src.nbytes//s.src.faces)} = {size}"
    else: size = f"{s.src.dtype.name} {size}"
    return f"{via}   {s.src.buf.tag} → {s.dst.buf.tag}   {size}{ring}"
  if isinstance(s,Unpack):
    end = "Dst" if s.dst is not None else "SrcB" if s.unit else "SrcA"
    fl = " transpose" if s.transpose else ""
    if s.tileize: fl += " tileize"
    if s.dst is None and s.src.dtype is dtypes.f32: fl += " (FP32 → TF32 truncation)"
    return f"L1 → {end}   {_geometry(s.src)} ({_bytes(s.src.nbytes)}){fl}"
  if isinstance(s,Mov):
    def side(x): return "Dst" if isinstance(x,View) else "SrcA" if x == SRCA else "SrcB"
    info = f"{side(s.src)} → {side(s.dst)}"
    if s.regroup: return f"Dst → SrcB → Dst   regroup {s.src.numel//16} rows"
    if s.bcast: info += f"   broadcast row={s.row}"
    elif isinstance(s.src,View) and s.src.dtype is dtypes.f32: info += " (FP32 → TF32 truncation)"
    return info
  if isinstance(s,Mvmul):
    if s.pool: return "FPU GMPOOL   SrcA, SrcB → Dst"
    return (f"FPU MVMUL   SrcB × SrcA → Dst   ({s.dst.rows*r.nb}×16) × (16×{16*r.na}) → "
            f"{s.dst.rows*r.nb}×{16*r.na} {s.dst.dtype.name}   {s.phases} phases")
  if isinstance(s,Elw): return f"FPU ELW{s.op.upper()}   SrcA, SrcB → Dst   {_geometry(s.dst)}   {s.phases} phases"
  if isinstance(s,Pack):
    flags = (" untileize" if s.untileize else "") + (" accumulate" if s.l1_acc is not False else "") + (" ReLU" if s.relu else "")
    if s.rows < s.src.rows or s.cols < 16: flags += f" valid lanes {min(s.rows,s.src.rows)}×{s.cols}, fill={s.fill:g}"
    return f"Dst → L1   {_geometry(s.src)} → {s.dst.dtype.name} ({_bytes(s.dst.nbytes)}){flags}"
  if isinstance(s,(Sfpu,SfpMacro)):
    n,ilv,macro = p.sfpu_stats.get(s,(0,False,False))
    op = "macro" if isinstance(s,SfpMacro) else ("sum" if s.reduce=="add" else s.reduce or "pointwise")
    flags = (" interleave2" if ilv else "") + (" SFPLOADMACRO" if macro else "")
    return f"SFPU {op} → {s.dst.buf.tag}   {_geometry(s.dst)}   {n} LRegs{flags}"
  return _fmt_stmt(s,p.resolved)

def render_explanation(p):
  summary = stats(p)
  lines = [f"{p.name}   {p.cores} workers   {len(p.channels)} channels",
           f"Peak L1 scratch per core {_bytes(p.l1_end-DATA_BASE)}   Peak Dst {summary['peak_dst']:g}/{2*DST_F32_FACES} FP32-equivalent tiles",
           f"SFPU   peak {summary['peak_lregs']}/{SFPU_LREGS} LRegs   interleave2 {summary['interleave2']}   "
           f"SFPLOADMACRO {summary['SFPLOADMACRO']}   Dst splits {summary['splits']}"]
  for split in p.splits: lines.append(f"  {split}")
  prev = None
  for s,path in walk_nodes(p.lowered.body):
    if isinstance(s,Scope): continue
    if (s.origin,path) != prev:
      lines.append(f"\n{Path(s.origin).name}  {source_line(s.origin)}")
      prev = s.origin,path
    roles = "/".join(RISC_NAMES[t] for t in effect(s).riscs)
    desc = _details(p,s)
    if release := effect(s).release:
      desc += "   releases " + ",".join(k for k,bit in (("A",SRCA),("B",SRCB)) if release & bit)
    lines.append(f"  {roles:8} {desc}")
  return "\n".join(lines)

def explain(kernel, l1_limit):
  from tinybh.kernel.emit import emit_program
  from tinybh.kernel.streams import lower_kernel
  program = lower_kernel(kernel,l1_limit=l1_limit)
  emit_program(program)
  report = render_explanation(program)
  print(report)
  return report
