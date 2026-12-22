#!/usr/bin/env python3
"""VIZ: the kernels of a run. Each goes from the UOps its author wrote through every rewrite to machine code, then what the hardware counted in its
launches. The timeline has the launches of all of them. cli.py is the same in a terminal"""
import multiprocessing, pickle, difflib, os, threading, json, time, sys, socket, argparse, codecs, struct, re, traceback, socketserver
from collections import defaultdict, deque
from contextlib import contextmanager
from decimal import Decimal
from dataclasses import dataclass, field
from urllib.parse import parse_qs, urlparse
from http.server import BaseHTTPRequestHandler
from typing import Any, TypedDict, TypeVar, Generator, Callable
from tinybh.helpers import colored, getenv, unwrap, word_wrap, ProfileEvent, ProfilePointEvent, temp
from tinybh.helpers import printable, Context, START_TIME, NO_COLOR, ansistrip
from tinybh.ir.ops import TrackedGraphRewrite, RewriteTrace, UOp, Ops, GroupOp, ParamArg, srender, sint, range_str, range_start, multirange_str
from tinybh.ir.render import render_index
from tinybh.ir.uir import render_uir, uops_colors, _inline, _render_arg
from tinybh.runtime.device import ProfileDeviceEvent, ProfileGraphEvent, ProfileGraphEntry, ProfileProgramEvent
from tinybh.dtype import dtypes, AddrSpace
from tinybh.compiler import BRISC, MATH, NCRISC, PACK, UNPACK
from tinybh.compiler.lower import NAMES, TTStreamsInfo, listing
from tinybh.hw import pmc
from tinybh.hw.disasm import FW_CALLS, disassemble, _sem_note

# NOTE: using HTTPServer forces a potentially slow socket.getfqdn
class TCPServerWithReuse(socketserver.TCPServer):
  allow_reuse_address = True
  def __init__(self, server_address, RequestHandlerClass):
    print(f"*** started server on http://127.0.0.1:{server_address[1]} at {time.perf_counter()-START_TIME:.2f} s")
    super().__init__(server_address, RequestHandlerClass)

class HTTPRequestHandler(BaseHTTPRequestHandler):
  def send_data(self, data:bytes, content_type:str="application/json", status_code:int=200):
    self.send_response(status_code)
    self.send_header("Content-Type", content_type)
    self.send_header("Content-Length", str(len(data)))
    self.end_headers()
    return self.wfile.write(data)
  def stream_json(self, source:Generator):
    try:
      self.send_response(200)
      self.send_header("Content-Type", "text/event-stream")
      self.send_header("Cache-Control", "no-cache")
      self.end_headers()
      for r in source:
        self.wfile.write(f"data: {json.dumps(filter_keys(r))}\n\n".encode("utf-8"))
        self.wfile.flush()
      self.wfile.write("data: [DONE]\n\n".encode("utf-8"))
    # pass if client closed connection
    except (BrokenPipeError, ConnectionResetError): source.close()

addrspace_colors = {AddrSpace.ALU: "#AAAAAA", AddrSpace.REG: "#e68181", AddrSpace.LOCAL: "#e7c86a",
                    AddrSpace.GLOBAL: "#75bd7b", AddrSpace.TEMPLATE: "#c8a0e0"}

# ** the kernels and their steps

@dataclass(frozen=True)
class VizData:
  trace:RewriteTrace = field(default_factory=lambda: RewriteTrace([], {}))
  ctxs:list[dict] = field(default_factory=list)      # the kernels: a name and steps
  refs:dict[bytes, int] = field(default_factory=dict)  # a PROGRAM's key to its place in ctxs
  samples:dict[bytes, list[pmc.ProfileTTCounters]] = field(default_factory=dict)
  all_uops:dict[int, UOp] = field(default_factory=dict)

def is_device(name:str) -> bool: return name.split(":")[0] == "TT"

def load(trace:RewriteTrace, profile:list[ProfileEvent]) -> VizData:
  data = VizData(trace)
  names:dict[str, int] = defaultdict(int)
  def add_kernel(name:str, key:bytes|None, binary:bytes|None, info:TTStreamsInfo|None, rewrites:list[TrackedGraphRewrite], tb:tuple=()):
    names[name] += 1  # the same name can be several programs
    steps:list[dict] = []
    def add(name:str, fmt:str, step:Any, **kwargs):
      steps.append({"name":name, "query":f"/{fmt}?ctx={len(data.ctxs)}&step={len(steps)}", "_data":step, "_info":info, "depth":0, **kwargs})
    previous:dict[int, TrackedGraphRewrite] = {}
    def add_rewrite(s:TrackedGraphRewrite, depth:int, label:str|None=None):
      add(s.name, "rewrites", s, label=label or s.name, loc=s.loc, match_count=len(s.matches), code_line=printable(s.loc), trace=tb if not steps else None, depth=depth+s.depth)
      if hasattr(s, "view"): steps[-1]["view"] = next(iter(s.view))
      if (t:=risc(s)) is not None and trace.uop_fields[s.sink][0] is Ops.LINEAR:
        steps[-1].update(view="instructions", _previous=previous.get(t))
        previous[t] = s
    # what a RISC's stream goes through is under that stream, in the order of the program
    def risc(s:TrackedGraphRewrite) -> int|None: return next((t for t,n in NAMES.items() if s.name.startswith(n+" ")), None)
    for s in rewrites:
      if risc(s) is None: add_rewrite(s, 0)
    for t in (BRISC, NCRISC, UNPACK, MATH, PACK):
      for s in sorted((s for s in rewrites if risc(s) == t), key=lambda s: not s.name.endswith(" instructions")):
        # a step of a RISC is named after it, under its stream that goes without saying
        add_rewrite(s, 0, NAMES[t]) if s.name.endswith(" instructions") else add_rewrite(s, 1, s.name.removeprefix(NAMES[t]+" "))
    if binary is not None: add("machine code", "asm", binary)
    if key is not None:
      data.refs.setdefault(key, len(data.ctxs))
      if (es:=launches.pop(key, None)): add("hardware counters", "pmc", es)
    data.ctxs.append({"name":name + (f" n{names[name]}" if names[name] > 1 else ""), "steps":steps})
  launches:dict[bytes, list[pmc.ProfileTTCounters]] = defaultdict(list)
  for e in profile:
    if isinstance(e, pmc.ProfileTTCounters): launches[e.profile_key].append(e)
  data.samples.update(launches)
  for k in trace.kernels: add_kernel(k.name, k.key, k.binary, k.info, k.rewrites, k.tb)
  # PMC=1 without VIZ has no rewrites, only the programs
  for e in profile:
    if isinstance(e, ProfileProgramEvent) and is_device(e.device) and e.profile_key not in data.refs:
      add_kernel(e.name, e.profile_key, e.lib, getattr(e, "info", None), [])
  for key,es in list(launches.items()): add_kernel(es[0].name, key, None, None, [])
  return data

# ** get the complete UOp graphs for one rewrite

class GraphRewriteDetails(TypedDict):
  graph: dict                            # JSON serialized UOp for this rewrite step
  uop: list[dict]                        # uir tokens for this rewrite step
  diff: list[str]|None                   # diff of the single UOp that changed
  change: list[int]|None                 # the new UOp id + all its parents ids
  upat: tuple[tuple[str, int], str]|None # [loc, source_code] of the matched UPat

def shape_to_str(s:tuple[sint, ...]): return "(" + ','.join(srender(x) for x in s) + ")"
def mask_to_str(s:tuple[tuple[sint, sint], ...]): return "(" + ','.join(shape_to_str(x) for x in s) + ")"
def fmt_colored(s:str) -> str: return ansistrip(s) if NO_COLOR else s


def _const_int(u:UOp) -> int|None:
  while u.op is Ops.CAST: u = u.src[0]
  return int(u.arg) if u.op is Ops.CONST and isinstance(u.arg, int) else None

def _native_label(u:UOp, info:TTStreamsInfo|None=None) -> str:
  code = u.body.arg.code
  if type(code).__name__ == "RVOps" and code.name == "CALL" and (args:=u.src_without_body):
    if (target:=_const_int(args[-1])) is not None and (fw:=FW_CALLS.get(target)):
      if fw == "FW_WAIT" and (a:=_const_int(args[0])) is not None:
        if a == 0: return f"{fw} drain NoC"
        if info and (label:=info.ctrl_name(a)): return f"{fw} {label}"
      return fw
  if info and hasattr(code, "sems"):
    return f"{code}  {_sem_note(code.sems, info)}"
  return str(code)

def tokenize_uir(root:UOp, info:TTStreamsInfo|None=None) -> list[dict]:
  nodes = [u for u in root.toposort(enter_calls=True) if not _inline(u)]
  refs = {f"%{i}":{"id":str(id(u))} for i,u in enumerate(nodes)}
  # quoted strings are their own tokens so a %N inside one is not a ref
  lines = [[{"st":s, **refs.get(s, {})} for s in re.split(r"""(%\d+\b|'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")""", line) if s]
           for line in render_uir(root).split("\n")]
  for u,line in zip(nodes, lines):
    if u.op is Ops.CALL and u.body.op is Ops.NATIVE: line.append({"st":f" # {_native_label(u, info)}"})
  return [t for i,line in enumerate(lines) for t in ([{"st":"\n"}] if i else [])+line]

def uop_to_json(x:UOp, info:TTStreamsInfo|None=None) -> dict[int, dict]:
  assert isinstance(x, UOp)
  graph: dict[int, dict] = {}
  excluded: set[UOp] = set()
  for u in (toposort:=x.toposort(enter_calls=True)):
    # always exclude CONST
    if u.op is Ops.CONST and u is not x: excluded.add(u)
    if u.op is Ops.STACK and len(u.src) == 0: excluded.add(u)
    if u.op is Ops.CAST and u.src[0] in excluded: excluded.add(u)
    # exclude RESHAPE/EXPAND that only serve to broadcast a CONST
    if u.op in {Ops.RESHAPE, Ops.EXPAND} and len(u.src) >= 1 and u.src[0] in excluded and u is not x: excluded.add(u)
    if u.op in {*GroupOp.Movement, Ops.PARAM}: excluded.update(s for s in u.src if s.op is Ops.STACK and all(x.op is Ops.CONST for x in s.src))
    if u.op in GroupOp.Broadcastable and all(s.op in {Ops.CONST, Ops.PARAM} for s in u.src): excluded.update(u.src)
  for u in toposort:
    if u.op is Ops.NATIVE: argst = str(u.arg.code)
    else: argst = u.arg if u.op is Ops.SOURCE else codecs.decode(u.arg if isinstance(u.arg, str) else _render_arg(u), "unicode_escape")
    with soft_err():
      if u.op in GroupOp.Movement and u.marg: argst = (mask_to_str if u.op in {Ops.SHRINK, Ops.PAD} else shape_to_str)(u.marg)
    if u.op is Ops.BINARY: argst = f"<{len(u.arg)} bytes>"
    if u.op is Ops.CONST and dtypes.is_float(u.dtype): argst = f"{u.val:g}"
    if u.op is not Ops.SOURCE: argst = word_wrap(argst.replace(':', ''))
    label = [f"{u.op.name}{(chr(10)+argst) if argst else ''}"]
    with soft_err(lambda _: label.append("<ISSUE GETTING DTYPE>")):
      if u.dtype != dtypes.void: label.append(str(u.dtype))
    for idx,x in enumerate(u.src[:1] if u.op in {Ops.STAGE, Ops.INDEX} else (u.src if u.op is not Ops.END else [])):
      if x in excluded:
        # walk through excluded movement ops to find the underlying CONST
        cx = x
        while cx.op in {*GroupOp.Movement, Ops.CAST} and len(cx.src) >= 1 and cx.src[0] in excluded: cx = cx.src[0]
        arg = (f"{cx.val:g}" if cx.op is Ops.CONST and dtypes.is_float(cx.dtype) else cx.render() if cx.op is Ops.STACK \
            else str(cx.arg.name) if isinstance(cx.arg, ParamArg) else f"{cx.arg}")+(f" {x.dtype}" if x.op is Ops.CAST else "")
        label.append(f"{cx.op.name}{idx} {arg}" + (f" {cx.src[0].op}" if len(cx.src) else ""))
    with soft_err(lambda _: label.append("<ISSUE GETTING LABEL>")):
      if len(rngs:=u.ranges):
        label.append(f"({multirange_str(rngs, color=True)})")
      if u._shape is not None:
        label.append(shape_to_str(u.shape))
      if u.op is Ops.CALL:
        label.append(_native_label(u, info) if u.body.op is Ops.NATIVE else u.body.op.name)
      if u.op in {Ops.INDEX, Ops.STAGE}:
        if len(u.src) > 1:
          label.append(render_index(s.render() for s in u.src[1:]) if sum(len(s.toposort()) for s in u.src[1:]) < 50 else "INDEX TOO LARGE")
        ranges: list[UOp] = []
        for us in u.src[1:]: ranges += [s for s in us.toposort() if s.op in {Ops.RANGE, Ops.SPECIAL}]
        if ranges: label.append(' '.join([f"{s.render()}={s.vmax+1}" for s in ranges]))
      if u.op in {Ops.END, Ops.REDUCE, Ops.BACKEDGE} and len(trngs:=list(u.ended_ranges if u.op is Ops.BACKEDGE else
                                                                 UOp.sink(*u.src[range_start[u.op]:]).ranges)):
        label.append(' '.join([f"{range_str(s, color=True)}({s.vmax+1})" for s in trngs]))
    addrspace_color:str|None = None
    with soft_err(): addrspace_color = addrspace_colors.get(u.addrspace, None) if u.addrspace is not None else None
    color = uops_colors.get(u.op, "#ffffff")
    graph[id(u)] = {"label":"\n".join(label), "src":[(i,id(x)) for i,x in enumerate(u.src)], "exclude":u in excluded, "color":color,
                    "addrspace":addrspace_color}
  return graph

def _reconstruct(data:VizData, a:int) -> UOp:
  stack = [(a, False)]
  while stack:
    num, visited = stack.pop()
    if num in data.all_uops: continue
    if visited:
      op, src, arg = data.trace.uop_fields[num]
      data.all_uops[num] = UOp(op, tuple(data.all_uops[s] for s in src), arg)
    else:
      stack.append((num, True))
      stack.extend((s, False) for s in data.trace.uop_fields[num][1])
  return data.all_uops[a]

def step_view(data:VizData, step:dict) -> dict:
  s = step["_data"]
  if step.get("view") != "instructions": return getattr(s, "view", {})
  def stream(p): return ansistrip(listing(list(_reconstruct(data, p.sink).src), step["_info"])).splitlines()
  ret:dict = {"instructions":(lines:=stream(s))}
  if prev:=step["_previous"]:
    ret.update(previous=prev.name, pass_diff=list(difflib.unified_diff(stream(prev), lines, prev.name, s.name, lineterm="")))
  return ret

def get_full_rewrite(data:VizData, ctx:TrackedGraphRewrite, update_sink=True, info:TTStreamsInfo|None=None, view=None) -> Generator[GraphRewriteDetails, None, None]:
  next_sink, err = _reconstruct(data, ctx.sink), False
  yield {**(view or {}), "graph":uop_to_json(next_sink, info), "uop":tokenize_uir(next_sink, info),
         "change":None, "diff":None, "upat":None}
  replaces: dict[UOp, UOp] = {}
  for u0_num,u1_num,upat_loc,dur in ctx.matches:
    if err: break
    replaces[u0:=_reconstruct(data, u0_num)] = u1 = _reconstruct(data, u1_num)
    try: new_sink = next_sink.substitute(replaces, walk=ctx.walk, enter_calls=ctx.enter_calls) if update_sink else next_sink
    except RuntimeError: new_sink, err = UOp(Ops.REWRITE_ERROR, arg=traceback.format_exc()), True
    match_repr = f"# {dur*1e6:.2f} us\n"+printable(upat_loc)
    diff = difflib.unified_diff(u0.render_uir().splitlines(), u1.render_uir().splitlines())
    yield {"graph":(sink_json:=uop_to_json(new_sink, info)), "uop":tokenize_uir(new_sink, info),
           "upat":(upat_loc, match_repr),
           "change":[id(x) for x in u1.toposort(enter_calls=True) if id(x) in sink_json],
           "diff":[ansistrip(x) for x in diff if not x.startswith(("---","+++","@@"))]}
    if not ctx.bottom_up: next_sink = new_sink

# encoder helpers

def enum_str(s, cache:dict[str, int]) -> int:
  if (cret:=cache.get(s)) is not None: return cret
  cache[s] = ret = len(cache)
  return ret

def option(s:int|None) -> int: return 0 if s is None else s+1

def rel_ts(ts:int|Decimal, start_ts:int, ctx:str="") -> int:
  val = int(ts) - start_ts
  if val < 0 or val > 0xFFFFFFFF: raise ValueError(f"timestamp out of range: {ctx} diff={val} (ts={ts} start={start_ts})")
  return val

# ** the timeline: the launches and copies of a card and its memory

DevEvent = ProfileGraphEntry|ProfilePointEvent
def flatten_events(profile:list[ProfileEvent]) -> Generator[tuple[Decimal, Decimal, DevEvent], None, None]:
  diffs = {e.device:e.tdiff for e in profile if isinstance(e, ProfileDeviceEvent)}
  for e in profile:
    if isinstance(e, ProfilePointEvent): yield (e.ts, e.ts, e)
    elif isinstance(e, ProfileGraphEvent):
      for ent in e.ents: yield (e.sigs[ent.st_id]+(diff:=diffs.get(ent.device, Decimal(0))), e.sigs[ent.en_id]+diff, ent)

# normalize event timestamps and attach kernel metadata
def timeline_layout(data:VizData, dev_events:list[tuple[int, int, float, DevEvent]], start_ts:int, scache:dict[str, int],
                    summary:dict, samples:dict, ordinals:list) -> bytes|None:
  events:list[bytes] = []
  # A batch can enqueue the same program several times before its first device range starts.
  pending:dict[bytes, deque[ProfilePointEvent]] = defaultdict(deque)
  for st,et,dur,e in dev_events:
    if isinstance(e, ProfilePointEvent) and e.name == "exec" and e.arg["program"] is not None: pending[e.arg["program"]].append(e)
    if isinstance(e, ProfilePointEvent) or dur == 0: continue
    name, key, ref, fmt = e.name, None, data.refs.get(e.profile_key) if e.profile_key is not None else None, {}
    if ref is not None: name = data.ctxs[ref]["name"]
    if e.profile_key is not None and (queue:=pending.get(e.profile_key)):
      key = (ei:=queue.popleft()).key
      fmt = {k:int(v/(dur*1e-6)) for k,v in zip(("FLOPS", "B/s DRAM", "B/s L1"), ei.arg["estimates"])}
    if e.profile_key is not None:
      row = summary.setdefault(e.profile_key, {"name":name, "ref":ref, "us":0., "count":0, "rates":defaultdict(float)})
      row["us"] += dur
      row["count"] += 1
      for field,value in fmt.items(): row["rates"][field] += value*dur
      if samples:
        q = samples.get((e.device,e.profile_key))
        ordinals.append(q.popleft() if q else None)
    events.append(struct.pack("<IIIIfI", enum_str(name, scache), option(ref), option(key), rel_ts(st,start_ts, f"'{name}' on {e.device}"),
                              dur, enum_str(json.dumps(fmt),scache)))
  return struct.pack("<BI", 0, len(events))+b"".join(events) if events else None

def encode_mem_free(key:int, ts:int, execs:list[ProfilePointEvent], scache:dict) -> bytes:
  ei_encoding:list[tuple[int, int, int, int]] = [] # <[u32, u32, u32, u8] [run id, display name, buffer number and mode (2 = r/w, 1 = w, 0 = r)]
  for e in execs:
    num = next(i for i,k in enumerate(e.arg["bufs"]) if k == key)
    mode = 2 if (num in e.arg["inputs"] and num in e.arg["outputs"]) else 1 if (num in e.arg["outputs"]) else 0
    ei_encoding.append((e.key, enum_str(e.arg["name"], scache), num, mode))
  return struct.pack("<BIII", 0, ts, key, len(ei_encoding))+b"".join(struct.pack("<IIIB", *t) for t in ei_encoding)

def memory_layout(k:str, dev_events:list[tuple[int, int, float, DevEvent]], start_ts:int, end_ts:int, peaks:list[int],
                 scache:dict[str, int]) -> tuple[str, bytes|None]:
  peak, mem = 0, 0
  temp:dict[int, int] = {}
  events:list[bytes] = []
  buf_ei:dict[int, list[ProfilePointEvent]] = {}
  for st,_,_,e in dev_events:
    if not isinstance(e, ProfilePointEvent): continue
    if e.name == "alloc":
      nbytes = min(1_000_000_000_000, e.arg["nbytes"])
      events.append(struct.pack("<BIIQ", 1, rel_ts(e.ts, start_ts, f"alloc on {e.device}"), e.key, nbytes))
      temp[e.key] = nbytes
      mem += nbytes
      if mem > peak: peak = mem
    if e.name == "exec" and e.arg["bufs"]:
      for b in e.arg["bufs"]: buf_ei.setdefault(b, []).append(e)
    if e.name == "free" and e.key in temp:
      events.append(encode_mem_free(e.key, rel_ts(e.ts, start_ts, f"free on {e.device}"), buf_ei.pop(e.key, []), scache))
      mem -= temp.pop(e.key)
  for t in temp: events.append(encode_mem_free(t, rel_ts(end_ts, start_ts, f"end_ts for {k}"), buf_ei.pop(t, []), scache))
  peaks.append(peak)
  return f"{k} Memory", struct.pack("<BIQ", 1, len(events), peak)+b"".join(events) if events else None

# by default, VIZ does not start when there is an error
# use this to instead display the traceback to the user
@contextmanager
def soft_err(fn:Callable|None=None):
  try: yield
  except Exception:
    if fn is not None: fn({"src":traceback.format_exc()})

def get_profile(data:VizData, profile:list[ProfileEvent]) -> bytes|None:
  # map events per device
  dev_events:dict[str, list[tuple[int, int, float, DevEvent]]] = {}
  markers:list[ProfilePointEvent] = []
  start_ts:int|None = None
  end_ts:int|None = None
  for ts,en,e in flatten_events(profile):
    if (marker:=isinstance(e, ProfilePointEvent) and e.name == "marker"): markers.append(e)
    if not marker and not is_device(e.device): continue
    st = int(ts)
    et = int(en) if isinstance(e,ProfilePointEvent) else max(st+1,int(en))
    # Timeline positions are integer microseconds, but the recorded duration and rates can use the full device clock.
    dur = float(en-ts) if isinstance(e, ProfileGraphEntry) and en > ts else float(et-st)
    if start_ts is None or st < start_ts: start_ts = st
    if end_ts is None or et > end_ts: end_ts = et
    if not marker: dev_events.setdefault(e.device,[]).append((st, et, dur, e))
  if start_ts is None: return None
  # return layout of per device events
  layout:dict[str, bytes|None] = {}
  scache:dict[str, int] = {}
  peaks:list[int] = []
  samples:dict[tuple[str, bytes], deque[int]] = defaultdict(deque)
  for key,es in data.samples.items():
    for i,sample in enumerate(es): samples[sample.device,key].append(i)
  summary, ordinals = {}, {}
  for k,v in dev_events.items():
    v.sort(key=lambda e:e[0])
    compute, copies = [], []
    for item in v:
      (copies if isinstance(item[-1], ProfileGraphEntry) and item[-1].profile_key is None else compute).append(item)
    track = k+" COMPUTE" if copies else k
    layout[track] = timeline_layout(data, compute, start_ts, scache, summary, samples, ordinals.setdefault(track, []))
    if copies: layout[k+" COPY"] = timeline_layout(data, copies, start_ts, scache, summary, samples, [])
    layout.update([memory_layout(k, v, start_ts, unwrap(end_ts), peaks, scache)])
  sorted_layout = sorted([k for k,v in layout.items() if v is not None], key=lambda k: (k.endswith(" Memory"), k))
  ret = [b"".join([struct.pack("<B", len(k)), k.encode(), unwrap(layout[k])]) for k in sorted_layout]
  duration = unwrap(end_ts)-start_ts
  for key,row in summary.items():
    row.update(avg_us=row["us"]/row["count"], pct=100*row["us"]/duration if duration else 0,
               rates={k:v/row["us"] for k,v in row["rates"].items()})
    if key in data.samples: row["pmc"] = pmc.aggregate(data.samples[key], short=True)
  index = json.dumps({"strings":list(scache), "summary":sorted(summary.values(), key=lambda r:-r["us"]), "ordinals":ordinals,
                      "markers":[{"ts":rel_ts(e.ts, start_ts, f"marker '{e.arg.get('name','?')}'"), **e.arg} for e in markers]}).encode()
  return struct.pack("<IQII", rel_ts(unwrap(end_ts), start_ts, "end_ts"), max(peaks,default=0), len(index), len(ret))+index+b"".join(ret)

# ** Main render function to get the complete details about a step

def get_render(data:VizData, query:str, **kwargs) -> dict:
  url = urlparse(query)
  if url.path not in ("/view", "/rewrites", "/asm", "/pmc"): return {}
  step = data.ctxs[get_int(qs:=parse_qs(url.query), "ctx")]["steps"][get_int(qs, "step")]
  if url.path == "/view": return step_view(data, step)
  if url.path == "/rewrites":
    return {"value":get_full_rewrite(data, step["_data"], info=step["_info"], view=step_view(data, step), **kwargs), "content_type":"text/event-stream"}
  if url.path == "/asm": return {"tabs":disassemble(step["_data"], step["_info"])}
  if url.path == "/pmc":
    es = step["_data"]
    if "launch" in qs:
      e = es[get_int(qs, "launch")]
      if "summary" in qs: return {"summary":pmc.aggregate([e], short=True)}
      if "grid" in qs: return {"grid":pmc.grid(e)}
      return {"summary":pmc.aggregate([e]), "grid":pmc.grid(e), **pmc.unpack(e, compact=True)}
    return pmc.launches(es, lazy="lazy" in qs)
  return {}

# ** HTTP server

def get_int(query:dict[str, list[str]], k:str) -> int: return int(query.get(k,["0"])[0])

def filter_keys(data:dict) -> dict: return {k:v for k,v in data.items() if not k.startswith("_")}

class Handler(HTTPRequestHandler):
  def do_GET(self):
    ret, status_code, content_type = b"", 200, "text/html"

    if (url:=urlparse(self.path)).path == "/":
      with open(os.path.join(os.path.dirname(__file__), "index.html"), "rb") as f: ret = f.read()
    elif self.path.startswith(("/assets/", "/js/")) and '/..' not in self.path:
      try:
        with open(os.path.join(os.path.dirname(__file__), self.path.strip('/')), "rb") as f: ret = f.read()
        if url.path.endswith(".js"): content_type = "application/javascript"
        if url.path.endswith(".css"): content_type = "text/css"
      except FileNotFoundError: status_code = 404

    elif url.path == "/ctxs":
      lst = [{"name":c["name"], "steps":[filter_keys(s) for s in c["steps"]]} for c in data.ctxs]
      ret, content_type = json.dumps(lst).encode(), "application/json"
    elif url.path == "/get_profile": ret, content_type = profile_ret or b"", "application/octet-stream"
    else:
      if not (render_src:=get_render(data, self.path)): status_code = 404
      else:
        if "content_type" in render_src: ret, content_type = render_src["value"], render_src["content_type"]
        else: ret, content_type = json.dumps(render_src).encode(), "application/json"
        if content_type == "text/event-stream": return self.stream_json(render_src["value"])

    return self.send_data(ret, content_type, status_code)

# ** main loop

def reloader():
  mtime = os.stat(__file__).st_mtime
  while not stop_reloader.is_set():
    if mtime != os.stat(__file__).st_mtime:
      print("reloading server...")
      os.execv(sys.executable, [sys.executable] + sys.argv)
    time.sleep(0.1)

T = TypeVar("T")
# unpickling may load libraries, turn off DEBUG=3 output
@Context(DEBUG=0)
def load_pickle(path:str|None, default:T) -> T:
  if path is None or not os.path.exists(path): return default
  with open(path, "rb") as f: return pickle.load(f)

if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument('--paths', nargs='+', metavar=('PROFILE', 'REWRITES'), help='Paths to profile and optional rewrites (default: latest files)',
                      default=[temp("tinybh_profile.pkl", append_user=True), temp("tinybh_rewrites.pkl", append_user=True)])
  args = parser.parse_args()
  if len(args.paths) == 1: args.paths.append(None)

  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    if s.connect_ex(((HOST:="http://127.0.0.1").replace("http://", ""), PORT:=getenv("PORT", 8000))) == 0:
      raise RuntimeError(f"{HOST}:{PORT} is occupied! use PORT= to change.")
  stop_reloader = threading.Event()
  multiprocessing.current_process().name = "VizProcess"
  Context(ALLOW_DEVICE_USAGE=0).__enter__()                # disallow opening of devices
  st = time.perf_counter()
  print("*** viz is starting")

  data = load(load_pickle(args.paths[1], default=RewriteTrace([], {})), profile:=load_pickle(args.paths[0], default=[]))
  profile_ret = get_profile(data, profile)

  server = TCPServerWithReuse(('127.0.0.1', PORT), Handler)
  reloader_thread = threading.Thread(target=reloader)
  reloader_thread.start()
  print(colored(f"*** ready in {(time.perf_counter()-st)*1e3:4.2f}ms", "green"), flush=True)
  try: server.serve_forever()
  except KeyboardInterrupt:
    print("*** viz is shutting down...")
    stop_reloader.set()
