"""Lean 4 Stage-4 IR safety & no-hang verifier bridge (`check_safe`)."""
from __future__ import annotations
import atexit, json, subprocess, threading
from pathlib import Path
from typing import cast
from tinybh.compiler.ir import (
  Barrier, Gather, KernelProgram, MemRef, Multicast, Op, Region, RemoteRead, Send, Store, Val,
)
from tinybh.compiler.lower import InstPlan, Step, Sync

_BH_CHECK_BIN = Path(__file__).resolve().parents[2] / "lean" / ".lake" / "build" / "bin" / "bh_check"

def bh_check_path() -> Path: return _BH_CHECK_BIN

class _LeanClient:
  def __init__(self):
    self._lock, self._proc = threading.Lock(), None
    atexit.register(self.close)

  def _ensure(self) -> subprocess.Popen[str]:
    if self._proc is None or self._proc.poll() is not None:
      bin_path = bh_check_path()
      if not bin_path.is_file():
        raise FileNotFoundError(f"Lean verifier binary not found at {bin_path}. Build it with: cd lean && lake build")
      self._proc = subprocess.Popen(
        [str(bin_path), "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
      )
    return self._proc

  def query(self, payload: dict) -> dict:
    line = json.dumps(payload, separators=(",", ":")) + "\n"
    with self._lock:
      for attempt in range(2):
        proc = self._ensure()
        assert proc.stdin is not None and proc.stdout is not None
        try:
          proc.stdin.write(line); proc.stdin.flush()
          if resp := proc.stdout.readline(): return json.loads(resp)
        except BrokenPipeError: pass
        self._kill()
        if attempt == 1: raise RuntimeError("bh_check --serve exited unexpectedly")
    raise RuntimeError("bh_check --serve failed")

  def _kill(self):
    if self._proc is not None:
      try:
        if self._proc.stdin: self._proc.stdin.close()
        self._proc.terminate(); self._proc.wait(timeout=1.0)
      except Exception:
        try: self._proc.kill()
        except Exception: pass
      self._proc = None

  def close(self):
    with self._lock: self._kill()

_CLIENT = _LeanClient()

def _ser_val(v: Val) -> dict:
  base = {"op": v.op, "vmin": int(v.vmin), "vmax": int(v.vmax)}
  match v.op:
    case "const": return {**base, "arg": int(cast(int, v.arg))}
    case "special": return {**base, "arg": str(v.arg)}
    case "param":
      idx, name = cast(tuple[int, str], v.arg)
      return {**base, "idx": int(idx), "name": str(name)}
    case "index": return {**base, "opener": int(cast(int, v.arg))}
    case "load_l1":
      m = cast(MemRef, v.arg)
      return {**base, "buf": int(m.id), "buf_offset": _ser_val(m.offset), "idx": _ser_val(v.src[0]), "stride_words": int(m.stride // 4)}
    case "state" | "result":
      opener, slot = cast(tuple[int, int], v.arg)
      return {**base, "opener": int(opener), "slot": int(slot)}
    case _: return {**base, "src": [_ser_val(s) for s in v.src]}

def _ser_memref(m: MemRef) -> dict:
  return {"id": int(m.id), "space": m.space, "faces": int(m.faces), "nbytes": int(m.nbytes), "offset": _ser_val(m.offset)}

def _ser_barrier(b: Barrier | Multicast) -> dict:
  return {"leader": _ser_val(b.leader), "target": _ser_val(b.target), "rect": _ser_val(b.rect), "peers": _ser_val(b.peers)}

def _ser_op_kind(o: Op) -> dict:
  a = o.arg
  match o.kind:
    case "DMA":
      if a in ("read", "write", "l1_copy"): return {"kind": f"dma_{a}"}
      if isinstance(a, Multicast): return {"kind": "dma_mcast", "noc": int(a.noc), **_ser_barrier(a)}
    case "COMM":
      if isinstance(a, Multicast): return {"kind": "comm_mcast", "noc": int(a.noc), **_ser_barrier(a)}
      if isinstance(a, Send):
        return {"kind": "comm_send", "peer_x": _ser_val(a.peer_xy[0]), "peer_y": _ser_val(a.peer_xy[1]),
                "from_x": _ser_val(a.from_xy[0]), "from_y": _ser_val(a.from_xy[1]),
                "send_pred": _ser_val(a.send_pred), "recv_pred": _ser_val(a.recv_pred)}
      if isinstance(a, Gather):
        return {"kind": "comm_gather", "root_x": _ser_val(a.root_xy[0]), "root_y": _ser_val(a.root_xy[1]),
                "at": _ser_val(a.at), "count": int(a.count), "pred": _ser_val(a.pred),
                "is_root": _ser_val(a.is_root), "single_root": bool(a.single_root)}
      if isinstance(a, Barrier): return {"kind": "comm_barrier", **_ser_barrier(a)}
      if isinstance(a, RemoteRead): return {"kind": "comm_remote_read", "peer": _ser_val(a.peer)}
      if a == "exchange": return {"kind": "comm_exchange", "nbytes": int(o.src[0].nbytes)}
    case "SCALAR":
      if isinstance(a, Store): return {"kind": "scalar_store", "index": _ser_val(a.index), "value": _ser_val(a.value)}
      if isinstance(a, Step): return {"kind": "scalar_step", "opener": int(a.opener), "values": [_ser_val(v) for v in a.values]}
    case "UNPACK": return {"kind": "unpack", "dst_space": o.dst[0].space, "is_empty": len(o.src) == 0}
    case "FPU":
      assert isinstance(a, InstPlan)
      return {"kind": "fpu", "plan_kind": str(a.kind), "release": int(getattr(a, "release", 0))}
    case "SFPU":
      return {"kind": "sfpu", **({"scalar": _ser_val(v)} if isinstance(v := getattr(a, "scalar", None), Val) else {})}
    case "PACK":
      return {"kind": "pack", **({"accumulate": _ser_val(v)} if isinstance(v := getattr(a, "accumulate", None), Val) else {})}
    case "RANGE" | "IF":
      assert isinstance(a, Region)
      d = {"kind": o.kind.lower(), "opener": int(a.opener), "bound": _ser_val(a.bound), "scalars": [_ser_val(v) for v in a.scalars]}
      if o.kind == "RANGE":
        d["has_test"] = a.test is not None
        if a.test is not None: d["test"] = _ser_val(a.test)
      return d
    case "ELSE" | "END":
      assert isinstance(a, Region)
      return {"kind": o.kind.lower(), "opener": int(a.opener)}
    case "SYNC":
      assert isinstance(a, Sync)
      return {"kind": "sync", "src": int(a.src), "dst": int(a.dst), "via": str(a.via or "counter"),
              "slot": int(a.slot), "credits": int(a.credits), "reason": str(a.reason)}
  raise ValueError(f"unsupported op {o.kind!r} / {a!r}")

def _ser_op(o: Op) -> dict:
  return {"id": int(o.id), "op": _ser_op_kind(o), "role": -1 if o.role is None else int(o.role),
          "scope": [int(k) for k in o.scope], "src": [_ser_memref(m) for m in o.src],
          "dst": [_ser_memref(m) for m in o.dst], "origin": str(o.origin)}

def serialize_program(p: KernelProgram) -> dict:
  """Serialize a Stage-4 (`streams` or `emit`) `KernelProgram` for Lean `bh_check`."""
  if p.streams is None or p.placement is None:
    raise ValueError(f"serialize_program requires Stage-4 ('streams') KernelProgram, got stage={p.stage!r}")
  root_space = {m.id: m.space for m in (*p.inputs, *p.outputs, *p.scratch)}
  for o in p.ops:
    for m in (*o.dst, *o.src): root_space.setdefault(m.id, m.space)
  return {
    "name": str(p.name), "grid_cols": int(p.grid.cols), "grid_rows": int(p.grid.rows),
    "cores": int(p.cores), "l1_limit": int(p.l1_limit),
    "params": [[int(lo), int(hi)] for _, lo, hi in p.params],
    "inputs": [_ser_memref(m) for m in p.inputs], "outputs": [_ser_memref(m) for m in p.outputs],
    "scratch": [_ser_memref(m) for m in p.scratch],
    "placement": [{"id": int(vid), "space": root_space.get(vid, "L1"), "at": int(sl.at), "size": int(sl.size),
                   "depth": int(sl.depth), "output": -1 if sl.output is None else int(sl.output),
                   "ring": [int(k) for k in sl.ring]} for vid, sl in p.placement.items()],
    "ops": [_ser_op(o) for o in p.ops],
    "streams": [[_ser_op(o) for o in st] for st in p.streams],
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
      if op.kind != "exec": continue
      p0 = op.payload[0]
      p = p0 if isinstance(p0, KernelProgram) else target._kernels.get(p0.pid)
      if p is not None and id(p) not in seen:
        seen.add(id(p))
        check_safe(p)
    return True
  raise TypeError(f"check_safe expected KernelProgram, BuiltKernel, or Queue, got {type(target).__name__}")
