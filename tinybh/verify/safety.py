"""Lean 4 Stage-4 IR safety & no-hang verifier bridge (`check_safe`)."""
from __future__ import annotations
import atexit, json, subprocess, threading
from pathlib import Path
from tinybh.compiler.ir import Barrier, Gather, KernelProgram, MemRef, Multicast, Op, Region, RemoteRead, Send, Store, Val
from tinybh.compiler.lower import InstPlan, Step, Sync

_BH_CHECK_BIN = Path(__file__).resolve().parents[2] / "lean" / ".lake" / "build" / "bin" / "bh_check"

def bh_check_path() -> Path: return _BH_CHECK_BIN

class _LeanClient:
  def __init__(self):
    self._lock, self._proc = threading.Lock(), None
    atexit.register(self.close)

  def query(self, payload: dict) -> dict:
    line = json.dumps(payload, separators=(",", ":")) + "\n"
    with self._lock:
      for attempt in range(2):
        if self._proc is None or self._proc.poll() is not None:
          if not _BH_CHECK_BIN.is_file():
            raise FileNotFoundError(f"Lean verifier binary not found at {_BH_CHECK_BIN}. Build it with: cd lean && lake build")
          self._proc = subprocess.Popen([str(_BH_CHECK_BIN), "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        try:
          assert self._proc.stdin and self._proc.stdout
          self._proc.stdin.write(line); self._proc.stdin.flush()
          if resp := self._proc.stdout.readline(): return json.loads(resp)
        except BrokenPipeError: pass
        self._kill()
        if attempt == 1: raise RuntimeError("bh_check --serve exited unexpectedly")
    raise RuntimeError("bh_check --serve failed")

  def _kill(self):
    if (p := self._proc) is None: return
    self._proc = None
    try:
      if p.stdin: p.stdin.close()
      p.terminate(); p.wait(timeout=1.0)
    except Exception:
      try: p.kill()
      except Exception: pass

  def close(self):
    with self._lock: self._kill()

_CLIENT = _LeanClient()

def _ser_val(v: Val) -> dict:
  base = {"op": v.op, "vmin": int(v.vmin), "vmax": int(v.vmax)}
  match v.op:
    case "const" | "special": return {**base, "arg": v.arg}
    case "param": return {**base, "idx": v.arg[0], "name": v.arg[1]}
    case "index": return {**base, "opener": v.arg}
    case "load_l1": return {**base, "buf": v.arg.id, "buf_offset": _ser_val(v.arg.offset), "idx": _ser_val(v.src[0]), "stride_words": v.arg.stride // 4}
    case "state" | "result": return {**base, "opener": v.arg[0], "slot": v.arg[1]}
    case _: return {**base, "src": [_ser_val(s) for s in v.src]}

def _ser_memref(m: MemRef) -> dict:
  return {"id": m.id, "space": m.space, "faces": m.faces, "nbytes": m.nbytes, "offset": _ser_val(m.offset)}

def _ser_barrier(b: Barrier | Multicast) -> dict:
  return {"leader": _ser_val(b.leader), "target": _ser_val(b.target), "rect": _ser_val(b.rect), "peers": _ser_val(b.peers)}

def _ser_op_kind(o: Op) -> dict:
  a = o.arg
  match o.kind:
    case "DMA":
      if a in ("read", "write", "l1_copy"): return {"kind": f"dma_{a}"}
      if isinstance(a, Multicast): return {"kind": "dma_mcast", "noc": a.noc, **_ser_barrier(a)}
    case "COMM":
      if isinstance(a, Multicast): return {"kind": "comm_mcast", "noc": a.noc, **_ser_barrier(a)}
      if isinstance(a, Send):
        return {"kind": "comm_send", "peer_x": _ser_val(a.peer_xy[0]), "peer_y": _ser_val(a.peer_xy[1]),
                "from_x": _ser_val(a.from_xy[0]), "from_y": _ser_val(a.from_xy[1]),
                "send_pred": _ser_val(a.send_pred), "recv_pred": _ser_val(a.recv_pred)}
      if isinstance(a, Gather):
        return {"kind": "comm_gather", "root_x": _ser_val(a.root_xy[0]), "root_y": _ser_val(a.root_xy[1]),
                "at": _ser_val(a.at), "count": a.count, "pred": _ser_val(a.pred),
                "is_root": _ser_val(a.is_root), "single_root": bool(a.single_root)}
      if isinstance(a, Barrier): return {"kind": "comm_barrier", **_ser_barrier(a)}
      if isinstance(a, RemoteRead): return {"kind": "comm_remote_read", "peer": _ser_val(a.peer)}
      if a == "exchange": return {"kind": "comm_exchange", "nbytes": o.src[0].nbytes}
    case "SCALAR":
      if isinstance(a, Store): return {"kind": "scalar_store", "index": _ser_val(a.index), "value": _ser_val(a.value)}
      if isinstance(a, Step): return {"kind": "scalar_step", "opener": a.opener, "values": [_ser_val(v) for v in a.values]}
    case "UNPACK": return {"kind": "unpack", "dst_space": o.dst[0].space, "is_empty": len(o.src) == 0}
    case "FPU": return {"kind": "fpu", "plan_kind": a.kind, "release": int(getattr(a, "release", 0))}
    case "SFPU": return {"kind": "sfpu", **({"scalar": _ser_val(v)} if isinstance(v := getattr(a, "scalar", None), Val) else {})}
    case "PACK": return {"kind": "pack", **({"accumulate": _ser_val(v)} if isinstance(v := getattr(a, "accumulate", None), Val) else {})}
    case "RANGE" | "IF":
      d = {"kind": o.kind.lower(), "opener": a.opener, "bound": _ser_val(a.bound), "scalars": [_ser_val(v) for v in a.scalars]}
      if o.kind == "RANGE":
        d["has_test"] = a.test is not None
        if a.test is not None: d["test"] = _ser_val(a.test)
      return d
    case "ELSE" | "END": return {"kind": o.kind.lower(), "opener": a.opener}
    case "SYNC": return {"kind": "sync", "src": a.src, "dst": a.dst, "via": a.via or "counter", "slot": a.slot, "credits": a.credits, "reason": a.reason}
  raise ValueError(f"unsupported op {o.kind!r} / {a!r}")

def _ser_op(o: Op) -> dict:
  return {"id": o.id, "op": _ser_op_kind(o), "role": -1 if o.role is None else o.role,
          "scope": list(o.scope), "src": [_ser_memref(m) for m in o.src], "dst": [_ser_memref(m) for m in o.dst], "origin": o.origin}

def serialize_program(p: KernelProgram) -> dict:
  """Serialize a Stage-4 (`streams` or `emit`) `KernelProgram` for Lean `bh_check`."""
  if p.streams is None or p.placement is None:
    raise ValueError(f"serialize_program requires Stage-4 ('streams') KernelProgram, got stage={p.stage!r}")
  root_space = {m.id: m.space for o in p.ops for m in (*o.dst, *o.src)} | {m.id: m.space for m in (*p.inputs, *p.outputs, *p.scratch)}
  return {
    "name": p.name, "grid_cols": p.grid.cols, "grid_rows": p.grid.rows, "cores": p.cores, "l1_limit": p.l1_limit,
    "params": [[lo, hi] for _, lo, hi in p.params],
    "inputs": [_ser_memref(m) for m in p.inputs], "outputs": [_ser_memref(m) for m in p.outputs], "scratch": [_ser_memref(m) for m in p.scratch],
    "placement": [{"id": vid, "space": root_space.get(vid, "L1"), "at": sl.at, "size": sl.size, "depth": sl.depth,
                   "output": -1 if sl.output is None else sl.output, "ring": list(sl.ring)} for vid, sl in p.placement.items()],
    "ops": [_ser_op(o) for o in p.ops], "streams": [[_ser_op(o) for o in st] for st in p.streams],
  }

def check_safe_program(p: KernelProgram) -> bool:
  """Verify a Stage-4 `KernelProgram` with Lean 4 `bh_check`. Raises `ValueError` on any violation."""
  res = _CLIENT.query(serialize_program(p))
  if res.get("ok"): return True
  op_id, rule, msg = res.get("op_id", -1), res.get("rule", "safety"), res.get("msg", "unknown safety error")
  origin = next((o.origin for o in p.ops if o.id == op_id and o.origin), p.name) if op_id != -1 else p.name
  raise ValueError(f"SAFETY [{rule}] {origin}: {msg}")

def check_safe(target) -> bool:
  """Verify safety and deadlock-freedom of a `KernelProgram`, `BuiltKernel`, `Queue`, or `CompiledQueue`."""
  if isinstance(target, KernelProgram):
    return check_safe_program((target.trace or target).lower("streams") if target.streams is None else target)
  from tinybh.compiler.dsl import BuiltKernel
  if isinstance(target, BuiltKernel): return check_safe_program(target.lower(to="streams"))
  from tinybh.runtime.graph import CompiledQueue, Queue
  if isinstance(target, (Queue, CompiledQueue)):
    seen: set[int] = set()
    for op in target.ops:
      if op.kind == "exec":
        p = op.payload[0] if isinstance(op.payload[0], KernelProgram) else target._kernels.get(op.payload[0].pid)
        if p is not None and id(p) not in seen: seen.add(id(p)); check_safe(p)
    return True
  raise TypeError(f"check_safe expected KernelProgram, BuiltKernel, or Queue, got {type(target).__name__}")
