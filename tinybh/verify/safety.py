"""Lean 4 Stage-4 IR safety & no-hang verifier bridge (`check_safe`).

Serializes a Stage-4 (`streams`) `KernelProgram` into JSON and verifies it via the compiled
Lean 4 executable `bh_check`, whose soundness (`checkSafe p = .ok () → Safe p`) is machine-checked
with zero `sorry`s in `lean/Blackhole/Soundness.lean`.
"""
from __future__ import annotations
import atexit, json, subprocess, threading
from pathlib import Path
from typing import cast
from tinybh.compiler.ir import (
  Barrier, Gather, KernelProgram, MemRef, Multicast, Op, Port, Push, Region, RemoteRead, Route, Send, Store, Val,
)
from tinybh.compiler.lower import InstPlan, Step, Sync

_BH_CHECK_BIN = Path(__file__).resolve().parents[2] / "lean" / ".lake" / "build" / "bin" / "bh_check"

def bh_check_path() -> Path:
  """Return the expected filesystem path to the compiled Lean 4 `bh_check` executable."""
  return _BH_CHECK_BIN

# **** Persistent `bh_check --serve` client (<1ms per kernel) ****

class _LeanClient:
  def __init__(self):
    self._lock = threading.Lock()
    self._proc: subprocess.Popen[str] | None = None
    atexit.register(self.close)

  def _ensure(self) -> subprocess.Popen[str]:
    if self._proc is None or self._proc.poll() is not None:
      bin_path = bh_check_path()
      if not bin_path.is_file():
        raise FileNotFoundError(f"Lean verifier binary not found at {bin_path}. Build it with: cd lean && lake build")
      self._proc = subprocess.Popen(
        [str(bin_path), "--serve"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1,
      )
    return self._proc

  def query(self, payload: dict) -> dict:
    line = json.dumps(payload, separators=(",", ":")) + "\n"
    with self._lock:
      for attempt in range(2):
        proc = self._ensure()
        assert proc.stdin is not None and proc.stdout is not None
        try:
          proc.stdin.write(line)
          proc.stdin.flush()
          resp = proc.stdout.readline()
          if resp: return json.loads(resp)
        except BrokenPipeError:
          pass
        self._kill()
        if attempt == 1:
          raise RuntimeError("bh_check --serve exited unexpectedly")
    raise RuntimeError("bh_check --serve failed")

  def _kill(self):
    if self._proc is not None:
      try:
        if self._proc.stdin: self._proc.stdin.close()
        self._proc.terminate()
        self._proc.wait(timeout=1.0)
      except Exception:
        try: self._proc.kill()
        except Exception: pass
      self._proc = None

  def close(self):
    with self._lock:
      self._kill()

_CLIENT = _LeanClient()

# **** Stage-4 KernelProgram -> JSON Serializer ****

def _ser_val(v: Val) -> dict:
  base = {"op": v.op, "vmin": int(v.vmin), "vmax": int(v.vmax)}
  match v.op:
    case "const": return {**base, "arg": int(cast(int, v.arg))}
    case "special": return {**base, "arg": str(v.arg)}
    case "param":
      p = cast(tuple[int, str], v.arg)
      return {**base, "idx": int(p[0]), "name": str(p[1])}
    case "index": return {**base, "opener": int(cast(int, v.arg))}
    case "load_l1":
      m = cast(MemRef, v.arg)
      return {
        **base,
        "buf": int(m.id),
        "buf_offset": _ser_val(m.offset),
        "idx": _ser_val(v.src[0]),
        "stride_words": int(m.stride // 4),
      }
    case "state" | "result":
      st = cast(tuple[int, int], v.arg)
      return {**base, "opener": int(st[0]), "slot": int(st[1])}
    case "select" | "clamp": return {**base, "src": [_ser_val(s) for s in v.src]}
    case _: return {**base, "src": [_ser_val(s) for s in v.src]}

def _ser_memref(m: MemRef) -> dict:
  return {
    "id": int(m.id),
    "space": m.space,
    "faces": int(m.faces),
    "nbytes": int(m.nbytes),
    "offset": _ser_val(m.offset),
  }

def _ser_mcast(m: Multicast) -> dict:
  d = {
    "noc": int(m.noc),
    "leader": _ser_val(m.leader),
    "target": _ser_val(m.target),
    "rect": _ser_val(m.rect),
    "peers": _ser_val(m.peers),
  }
  if m.root_xy:
    d["root_x"] = _ser_val(m.root_xy[0])
    d["root_y"] = _ser_val(m.root_xy[1])
  return d

def _ser_barrier(b: Barrier) -> dict:
  return {
    "leader": _ser_val(b.leader),
    "target": _ser_val(b.target),
    "rect": _ser_val(b.rect),
    "peers": _ser_val(b.peers),
  }

def _ser_op_kind(o: Op) -> dict:
  match o.kind:
    case "DMA":
      if o.arg == "read": return {"kind": "dma_read"}
      if o.arg == "write": return {"kind": "dma_write"}
      if o.arg == "l1_copy": return {"kind": "dma_l1_copy"}
      if isinstance(o.arg, Multicast): return {"kind": "dma_mcast", **_ser_mcast(o.arg)}
      raise ValueError(f"unsupported DMA arg {o.arg!r}")
    case "COMM":
      if isinstance(o.arg, Multicast): return {"kind": "comm_mcast", **_ser_mcast(o.arg)}
      if isinstance(o.arg, Send):
        return {
          "kind": "comm_send",
          "peer_x": _ser_val(o.arg.peer_xy[0]), "peer_y": _ser_val(o.arg.peer_xy[1]),
          "from_x": _ser_val(o.arg.from_xy[0]), "from_y": _ser_val(o.arg.from_xy[1]),
          "send_pred": _ser_val(o.arg.send_pred), "recv_pred": _ser_val(o.arg.recv_pred),
        }
      if isinstance(o.arg, Gather):
        return {
          "kind": "comm_gather",
          "root_x": _ser_val(o.arg.root_xy[0]), "root_y": _ser_val(o.arg.root_xy[1]),
          "at": _ser_val(o.arg.at), "count": int(o.arg.count),
          "pred": _ser_val(o.arg.pred), "is_root": _ser_val(o.arg.is_root),
          "single_root": bool(o.arg.single_root),
        }
      if isinstance(o.arg, Route):
        d = {
          "kind": "comm_route", **_ser_barrier(o.arg),
          "peer": _ser_val(o.arg.peer), "valid": _ser_val(o.arg.valid),
          "capacity": int(o.arg.capacity),
        }
        if o.arg.peer_xy:
          d["peer_x"] = _ser_val(o.arg.peer_xy[0])
          d["peer_y"] = _ser_val(o.arg.peer_xy[1])
        return d
      if isinstance(o.arg, Barrier): return {"kind": "comm_barrier", **_ser_barrier(o.arg)}
      if isinstance(o.arg, Port):
        ring, _ = o.arg.buffers(o)
        return {
          "kind": "comm_port",
          "is_push": isinstance(o.arg, Push),
          "buf_id": int(ring.id),
          "peer": _ser_val(o.arg.peer),
          "sources": [int(c) for c in o.arg.sources],
          "targets": [int(c) for c in o.arg.targets],
          "depth": int(o.arg.depth),
        }
      if isinstance(o.arg, RemoteRead): return {"kind": "comm_remote_read", "peer": _ser_val(o.arg.peer)}
      if o.arg == "exchange": return {"kind": "comm_exchange", "nbytes": int(o.src[0].nbytes)}
      raise ValueError(f"unsupported COMM arg {o.arg!r}")
    case "SCALAR":
      if isinstance(o.arg, Store):
        return {"kind": "scalar_store", "index": _ser_val(o.arg.index), "value": _ser_val(o.arg.value)}
      if isinstance(o.arg, Step):
        return {"kind": "scalar_step", "opener": int(o.arg.opener), "values": [_ser_val(v) for v in o.arg.values]}
      raise ValueError(f"unsupported SCALAR arg {o.arg!r}")
    case "UNPACK":
      return {"kind": "unpack", "dst_space": o.dst[0].space, "is_empty": len(o.src) == 0}
    case "FPU":
      assert isinstance(o.arg, InstPlan)
      return {"kind": "fpu", "plan_kind": str(o.arg.kind), "release": int(getattr(o.arg, "release", 0))}
    case "SFPU":
      d: dict = {"kind": "sfpu"}
      if isinstance(v := getattr(o.arg, "scalar", None), Val): d["scalar"] = _ser_val(v)
      return d
    case "PACK":
      d = {"kind": "pack"}
      if isinstance(v := getattr(o.arg, "accumulate", None), Val): d["accumulate"] = _ser_val(v)
      return d
    case "RANGE":
      assert isinstance(o.arg, Region)
      d = {
        "kind": "range",
        "opener": int(o.arg.opener),
        "bound": _ser_val(o.arg.bound),
        "has_test": o.arg.test is not None,
        "scalars": [_ser_val(v) for v in o.arg.scalars],
      }
      if o.arg.test is not None: d["test"] = _ser_val(o.arg.test)
      return d
    case "IF":
      assert isinstance(o.arg, Region)
      return {
        "kind": "if",
        "opener": int(o.arg.opener),
        "bound": _ser_val(o.arg.bound),
        "scalars": [_ser_val(v) for v in o.arg.scalars],
      }
    case "ELSE":
      assert isinstance(o.arg, Region)
      return {"kind": "else", "opener": int(o.arg.opener)}
    case "END":
      assert isinstance(o.arg, Region)
      return {"kind": "end", "opener": int(o.arg.opener)}
    case "SYNC":
      assert isinstance(o.arg, Sync)
      return {
        "kind": "sync",
        "src": int(o.arg.src), "dst": int(o.arg.dst),
        "via": str(o.arg.via or "counter"), "slot": int(o.arg.slot),
        "credits": int(o.arg.credits), "reason": str(o.arg.reason),
      }
    case other:
      raise ValueError(f"unsupported op kind {other!r}")

def _ser_op(o: Op) -> dict:
  return {
    "id": int(o.id),
    "op": _ser_op_kind(o),
    "role": -1 if o.role is None else int(o.role),
    "scope": [int(k) for k in o.scope],
    "src": [_ser_memref(m) for m in o.src],
    "dst": [_ser_memref(m) for m in o.dst],
    "origin": str(o.origin),
  }

def serialize_program(p: KernelProgram) -> dict:
  """Serialize a Stage-4 (`streams` or `emit`) `KernelProgram` for Lean `bh_check`."""
  if p.streams is None or p.placement is None:
    raise ValueError(f"serialize_program requires Stage-4 ('streams') KernelProgram, got stage={p.stage!r}")
  root_space: dict[int, str] = {}
  for m in (*p.inputs, *p.outputs, *p.scratch):
    root_space[m.id] = m.space
  for o in p.ops:
    for m in (*o.dst, *o.src):
      if m.id not in root_space:
        root_space[m.id] = m.space
  placement = []
  for vid, sl in p.placement.items():
    placement.append({
      "id": int(vid),
      "space": root_space.get(vid, "L1"),
      "at": int(sl.at),
      "size": int(sl.size),
      "depth": int(sl.depth),
      "output": -1 if sl.output is None else int(sl.output),
      "ring": [int(k) for k in sl.ring],
    })
  return {
    "name": str(p.name),
    "grid_cols": int(p.grid.cols),
    "grid_rows": int(p.grid.rows),
    "cores": int(p.cores),
    "l1_limit": int(p.l1_limit),
    "params": [[int(lo), int(hi)] for _, lo, hi in p.params],
    "inputs": [_ser_memref(m) for m in p.inputs],
    "outputs": [_ser_memref(m) for m in p.outputs],
    "scratch": [_ser_memref(m) for m in p.scratch],
    "placement": placement,
    "ops": [_ser_op(o) for o in p.ops],
    "streams": [[_ser_op(o) for o in st] for st in p.streams],
  }

def check_safe_program(p: KernelProgram) -> bool:
  """Verify a Stage-4 `KernelProgram` with Lean 4 `bh_check`. Raises `ValueError` on any violation."""
  res = _CLIENT.query(serialize_program(p))
  if res.get("ok"): return True
  op_id = res.get("op_id", -1)
  rule = res.get("rule", "safety")
  msg = res.get("msg", "unknown safety error")
  origin = p.name
  if op_id != -1:
    for o in p.ops:
      if o.id == op_id and o.origin:
        origin = o.origin
        break
  raise ValueError(f"SAFETY [{rule}] {origin}: {msg}")

def check_safe(target) -> bool:
  """Verify safety and deadlock-freedom of a `KernelProgram`, `BuiltKernel`, `Queue`, or `CompiledQueue`."""
  if isinstance(target, KernelProgram):
    if target.streams is None: target = (target.trace or target).lower("streams")
    return check_safe_program(target)
  from tinybh.compiler.dsl import BuiltKernel
  if isinstance(target, BuiltKernel):
    return check_safe_program(target.lower(to="streams"))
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
