"""On-device sampling, command statistics and out-of-band X280 worker profiling."""
from __future__ import annotations
import collections
import contextlib
import struct
import warnings
from typing import Any, Sequence
import numpy as np
from tinygrad.dtype import dtypes
from tinybh.helpers import round_up
from tinybh.runtime import abi
from tinybh.runtime.buffer import Buffer
from tinybh.runtime.card import Card, Mem, NullCard, X280_CLUSTER_BASES, X280_CLUSTERS, TLB_SIZE, until
from tinybh.runtime.graph import Param, Queue, _capture, _var_info

# Exact layout of fw/x280_sampler.hpp `SampleArgs` (88 bytes, cross-checked by fw/verify.py).
_SAMPLE_FIELDS = (
  ("logits_addr", "Q"), ("logits_addr1", "Q"), ("history_addr", "Q"), ("bias_addr", "Q"), ("rng_seed", "Q"),
  ("vocab_size", "I"), ("split_vocab", "I"), ("mode", "I"), ("top_k", "I"), ("history_len", "I"), ("bias_len", "I"),
  ("temperature", "f"), ("top_p", "f"), ("min_p", "f"), ("rep_penalty", "f"), ("pres_penalty", "f"), ("freq_penalty", "f"),
)
_SAMPLE_FMT = "<" + "".join(fmt for _, fmt in _SAMPLE_FIELDS)
assert struct.calcsize(_SAMPLE_FMT) == abi.SAMPLE_ARG_BYTES


def sample_mode(dtype: int = 0, face_stride: int = 0, raw_u01: bool = False) -> int:
  return (abi.SAMPLE_F32 if dtype else 0) | (abi.SAMPLE_RAW_U01 if raw_u01 else 0) | ((int(face_stride) & 0x1FF) << 8)


def pack_sample_args(
  logits_addr: int,
  vocab_size: int,
  *,
  logits_addr1: int = 0,
  split_vocab: int = 0,
  dtype: int = 0,
  face_stride: int = 0,
  top_k: int = 0,
  temperature: float = 0.0,
  top_p: float = 1.0,
  min_p: float = 0.0,
  rep_penalty: float = 1.0,
  pres_penalty: float = 0.0,
  freq_penalty: float = 0.0,
  history_addr: int = 0,
  history_len: int = 0,
  bias_addr: int = 0,
  bias_len: int = 0,
  rng_seed: int = 0,
  rng_flags: int = 0,
) -> bytes:
  mode = sample_mode(dtype, face_stride, bool(rng_flags & 1))
  return struct.pack(
    _SAMPLE_FMT,
    int(logits_addr), int(logits_addr1), int(history_addr), int(bias_addr), int(rng_seed) & 0xFFFFFFFFFFFFFFFF,
    int(vocab_size), int(split_vocab), int(mode), int(top_k), int(history_len), int(bias_len),
    float(temperature), float(top_p), float(min_p),
    float(rep_penalty), float(pres_penalty), float(freq_penalty),
  )


def _scalar_arg(v: Any, fmt: str) -> Any:
  if isinstance(v, Param): return v
  if (vi := _var_info(v)) is not None:
    vname, vmin, vmax, uval = vi
    return Param(vname, fmt, bounds=(vmin, vmax)) if uval is None else (fmt, uval)
  if fmt == "Q": return ("Q", int(v) & 0xFFFFFFFFFFFFFFFF)
  return (fmt, float(v) if fmt == "f" else int(v))


def _infer_logits_spec(buf: Any, vocab_size: int | None, *, warn: bool = True) -> tuple[Mem, int, int, int]:
  """Extract `(mem, vocab_size, dtype_code, face_stride)` from a `tinybh.Buffer`."""
  mem = buf.mem
  if mem is None or mem.space == "l1": raise ValueError("x280.sample requires host or DRAM logits")
  mem.check(_capture.get())
  if buf.dtype is dtypes.bf16: dt = 0
  elif buf.dtype is dtypes.f32: dt = 1
  else: raise ValueError(f"x280.sample supports bf16/f32 logits, got {buf.dtype}")
  valid = getattr(buf, "valid", None)
  shape = buf.shape
  face = getattr(buf, "face", None)
  if face is None:
    vocab, stride = int(np.prod(shape)), 0
  else:
    fh, fw = face
    if fh == 1:
      vocab = int(np.prod(valid)) if valid is not None else int(np.prod(shape))
      stride = 0
    else:
      lead = int(np.prod(shape[:-2])) if len(shape) > 2 else 1
      vocab = int(valid[-1]) if valid is not None else lead * int(shape[-1])
      stride = int(fh * fw)
      if warn:
        warnings.warn(
          f"x280.sample received padded {fh}x{fw} logits (face_stride={stride}, 16x slower scalar path); "
          "output 1D/1x16 faces (`g.dram(V)` or `(..., 1, 16)`) or `layout=bh.ROW_MAJOR` for the 16-hart RVV fast path",
          UserWarning, stacklevel=3,
        )
  n = vocab if vocab_size is None else int(vocab_size)
  if not 0 < n <= min(vocab, abi.X280_MAX_VOCAB):
    raise ValueError(f"invalid X280 vocabulary size {n} for {vocab} logits (limit {abi.X280_MAX_VOCAB})")
  return mem, n, dt, stride


def _prepare_shards(q: Queue, logits: Any, vocab_size: int | None) -> tuple[Card, Mem, Mem | None, int, int, int, int, tuple[Mem, ...]]:
  """Resolve 1-shard, same-card 2-shard, or 2-card (TP=2) sharded logits onto `card0`."""
  bufs = tuple(logits) if isinstance(logits, (list, tuple)) else (logits,)
  if not bufs: raise ValueError("x280.sample requires at least one logits buffer")
  specs = [_infer_logits_spec(b, None) for b in bufs]
  dt, stride = specs[0][2], specs[0][3]
  if any(s[2] != dt or s[3] != stride for s in specs[1:]):
    raise ValueError("all logits shards must have matching dtype and face_stride")
  total_avail = sum(s[1] for s in specs)
  vsize = total_avail if vocab_size is None else int(vocab_size)
  if not 0 < vsize <= min(total_avail, abi.X280_MAX_VOCAB):
    raise ValueError(f"invalid X280 vocabulary size {vsize} for {total_avail} logits (limit {abi.X280_MAX_VOCAB})")
  card = specs[0][0].card
  elem = 4 if dt else 2

  if len(specs) == 1 or vsize <= specs[0][1]:
    m0 = specs[0][0]
    return card, m0, None, vsize, 0, dt, stride, (m0,)

  if len(specs) == 2:
    (m0, n0, _, _), (m1, _, _, _) = specs
    if m1.card is card:
      return card, m0, m1, vsize, n0, dt, stride, (m0, m1)
    # 2-card TP=2: stream shard 1 onto card 0 (TT-link Ethernet or PCIe ring) inside the same Queue.
    nb = min(m1.nbytes, round_up((vsize - n0) * elem, 64)) if stride == 0 else m1.nbytes
    recv = q._alloc_dram(card, nb)
    q.copy(recv, m1, nbytes=nb, name="x280_logits_gather")
    return card, m0, recv, vsize, n0, dt, stride, (m0, recv)

  # General N>2 shards: gather into one contiguous DRAM staging buffer on card 0.
  if stride != 0: raise ValueError("multi-shard (>2) x280.sample requires contiguous 1x16 or ROW_MAJOR logits")
  full = q._alloc_dram(card, round_up(vsize * elem, 64))
  rem, off = vsize, 0
  for m, n, _, _ in specs:
    if rem <= 0: break
    take = min(rem, n)
    nb = take * elem
    q.copy(full.view(off, nb), m, nbytes=nb, name="x280_logits_gather")
    off += nb; rem -= take
  return card, full, None, vsize, 0, dt, 0, (full,)


def sample(
  logits: Any,
  *,
  vocab_size: int | None = None,
  temperature: float | Param = 0.0,
  top_k: int | Param = 0,
  top_p: float | Param = 1.0,
  min_p: float | Param = 0.0,
  rep_penalty: float | Param = 1.0,
  pres_penalty: float | Param = 0.0,
  freq_penalty: float | Param = 0.0,
  history: Sequence[int] | None = None,
  logit_bias: dict[int, float] | None = None,
  seed: int | Param = 0,
  rng_u01: float | None = None,
  out: Buffer | Mem | str | None = None,
  timed: bool = False,
) -> int | Mem | Buffer:
  """Sample a token directly on the Blackhole X280 L2CPU cores from 1-card or 2-card DRAM logits.

  - `logits`: a single `Buffer` or a sequence of vocab-sharded `Buffer`s (same-card or 2-card TP=2).
  - `out`:
    - `None`: pinned host `Mem` (eager returns `int`; capture returns the 4-byte host `Mem`).
    - `"dram"`: allocates and returns a `(1, 16)` `i32` DRAM `Buffer` so the next DSL kernel can
      read the sampled token directly via `tok_buf.read().scalar(0)` with zero host round-trip.
    - `Buffer` / `Mem` (host or DRAM): writes the sampled `u32` token directly there.
  """
  q = _capture.get()
  capturing = q is not None
  if q is None: q = Queue()

  card, m0, m1, vsize, split_v, dt, stride, shard_reads = _prepare_shards(q, logits, vocab_size)
  if isinstance(card, NullCard):
    if out == "dram": return Buffer.empty((1, 16), dtypes.i32, device=card)
    return out if isinstance(out, (Buffer, Mem)) else 0

  out_buf: Buffer | None = None
  own_out = False
  if out is None:
    own_out = True
    out_mem = card.alloc_host(64)
  elif out == "dram":
    out_buf = Buffer.empty((1, 16), dtypes.i32, device=card)
    out_mem = out_buf.mem
  elif isinstance(out, Buffer):
    if out.mem is None or out.mem.card is not card or out.mem.space == "l1" or out.mem.nbytes < 4:
      raise ValueError("sample output Buffer must be at least 4 bytes of DRAM on the primary card")
    out.mem.check(q)
    out_buf, out_mem = out, out.mem
  else:
    if out.card is not card or out.space == "l1" or out.nbytes < 4:
      raise ValueError("sample output Mem must be at least 4 bytes of host or DRAM memory on the primary card")
    out.check(q)
    out_mem = out

  hist_mem, hist_len = None, 0
  if history:
    arr = np.asarray(history, dtype=np.uint32)
    hist_len = int(arr.size)
    hist_mem = card.alloc_host(max(64, hist_len * 4))
    hist_mem.host[:hist_len * 4] = arr.tobytes()

  bias_mem, bias_len = None, 0
  if logit_bias:
    pairs = [(int(k), float(v)) for k, v in logit_bias.items() if 0 <= int(k) < vsize]
    bias_len = len(pairs)
    if bias_len:
      raw_b = b"".join(struct.pack("<If", k, v) for k, v in pairs)
      bias_mem = card.alloc_host(max(64, len(raw_b)))
      bias_mem.host[:len(raw_b)] = raw_b

  mode = sample_mode(dt, stride, rng_u01 is not None)
  rng_val = ("Q", int(rng_u01 * (1 << 53))) if rng_u01 is not None else _scalar_arg(seed, "Q")

  args = (
    m0, m1 if m1 is not None else ("Q", 0),
    hist_mem if hist_mem is not None else ("Q", 0),
    bias_mem if bias_mem is not None else ("Q", 0),
    rng_val,
    ("I", vsize), ("I", split_v), ("I", mode),
    _scalar_arg(top_k, "I"), ("I", hist_len), ("I", bias_len),
    _scalar_arg(temperature, "f"), _scalar_arg(top_p, "f"), _scalar_arg(min_p, "f"),
    _scalar_arg(rep_penalty, "f"), _scalar_arg(pres_penalty, "f"), _scalar_arg(freq_penalty, "f"),
  )
  reads = tuple(m for m in (*shard_reads, hist_mem, bias_mem) if m is not None)
  q.cpu_call(card, abi.CPU_OP_SAMPLE, args, res_addr=out_mem, reads=reads, writes=(out_mem,),
             timed=timed, name="x280_sample")
  if capturing:
    return out_buf if out_buf is not None else out_mem
  q.run(wait=True)
  if hist_mem is not None: hist_mem.free()
  if bias_mem is not None: bias_mem.free()
  if out_buf is not None: return out_buf
  if out_mem.space != "host": return out_mem
  tok = int(out_mem.host.view(0, 4, fmt="I").mv[0])
  if own_out: out_mem.free()
  return tok


class X280Sampler:
  """Zero-allocation reusable on-chip X280 sampler for 1-card and 2-card (TP=2) fused decode queues."""
  def __init__(self, card: Card, *, max_history: int = 65536, max_bias: int = 1024, prefix: str = "sample_"):
    self.card = card
    self.prefix = prefix
    self._out = card.alloc_host(64)
    self._out_mv = self._out.host.view(0, 4, fmt="I").mv
    self._hist = card.alloc_host(max_history * 4)
    self._bias = card.alloc_host(max_bias * 8)
    self._max_history = max_history
    self._max_bias = max_bias
    self._bound_spec: tuple[int, int, int] = (0, 0, 0)  # (vsize, dt, stride)
    self._cg1: Any = None
    self._cg_multi_key: Any = None
    self._cg_multi: Any = None

  def _param_args(self, m0: Any, m1: Any, vsize: Any, split_v: Any) -> tuple[Any, ...]:
    p = self.prefix
    return (
      m0, m1, self._hist, self._bias, Param(f"{p}rng_seed", "Q"),
      vsize, split_v, Param(f"{p}mode", "I"),
      Param(f"{p}top_k", "I"), Param(f"{p}history_len", "I"), Param(f"{p}bias_len", "I"),
      Param(f"{p}temperature", "f"), Param(f"{p}top_p", "f"), Param(f"{p}min_p", "f"),
      Param(f"{p}rep_penalty", "f"), Param(f"{p}pres_penalty", "f"), Param(f"{p}freq_penalty", "f"),
    )

  def enqueue(
    self,
    q: Queue,
    logits: Any,
    *,
    vocab_size: int | None = None,
    timed: bool = False,
    out: Buffer | Mem | None = None,
  ) -> Mem:
    """Append `[optional 2-card gather] + PKT_CPU_CALL(CPU_OP_SAMPLE)` into `q` with runtime-patchable `Param`s."""
    card, m0, m1, vsize, split_v, dt, stride, shard_reads = _prepare_shards(q, logits, vocab_size)
    if card is not self.card: raise ValueError("sampler and primary logits shard must use the same card")
    self._bound_spec = (vsize, dt, stride)
    out_mem = self._out if out is None else (out.mem if isinstance(out, Buffer) else out)
    args = self._param_args(m0, m1 if m1 is not None else ("Q", 0), ("I", vsize), ("I", split_v))
    q.cpu_call(card, abi.CPU_OP_SAMPLE, args, res_addr=out_mem,
               reads=(*shard_reads, self._hist, self._bias), writes=(out_mem,),
               timed=timed, name="x280_sample")
    return out_mem

  def patches(
    self,
    params: Any,
    history: Sequence[int] = (),
    rng: np.random.Generator | None = None,
    *,
    vocab_size: int | None = None,
    dtype: int | None = None,
    face_stride: int | None = None,
    rng_u01: float | None = None,
  ) -> dict[str, Any]:
    """Populate pinned history/bias buffers and return the runtime patch dict for an `enqueue()`d queue."""
    vsize = self._bound_spec[0] if vocab_size is None else int(vocab_size)
    dt = self._bound_spec[1] if dtype is None else int(dtype)
    stride = self._bound_spec[2] if face_stride is None else int(face_stride)
    hlen = 0
    if history and (params.repetition_penalty != 1.0 or params.presence_penalty != 0.0 or params.frequency_penalty != 0.0):
      arr = np.asarray(history[-self._max_history:], dtype=np.uint32)
      hlen = int(arr.size)
      self._hist.host[:hlen * 4] = arr.tobytes()
    blen = 0
    if params.logit_bias:
      pairs = [(int(k), float(v)) for k, v in params.logit_bias.items() if 0 <= int(k) < vsize][:self._max_bias]
      blen = len(pairs)
      if blen:
        raw_b = b"".join(struct.pack("<If", k, v) for k, v in pairs)
        self._bias.host[:len(raw_b)] = raw_b

    if rng_u01 is not None:
      raw_u01, rng_val = True, int(rng_u01 * (1 << 53))
    elif rng is not None:
      raw_u01, rng_val = True, int(float(rng.random()) * (1 << 53))
    else:
      raw_u01, rng_val = False, int(params.seed or 0) & 0xFFFFFFFFFFFFFFFF

    p = self.prefix
    return {
      f"{p}mode": sample_mode(dt, stride, raw_u01),
      f"{p}top_k": int(params.top_k),
      f"{p}temperature": float(params.temperature),
      f"{p}top_p": float(params.top_p),
      f"{p}min_p": float(params.min_p),
      f"{p}rep_penalty": float(params.repetition_penalty),
      f"{p}pres_penalty": float(params.presence_penalty),
      f"{p}freq_penalty": float(params.frequency_penalty),
      f"{p}history_len": hlen,
      f"{p}bias_len": blen,
      f"{p}rng_seed": rng_val,
    }

  def token(self) -> int:
    return int(self._out_mv[0])

  def _ensure_single_cg(self):
    if self._cg1 is not None: return self._cg1
    p = self.prefix
    q = Queue()
    args = self._param_args(Param(f"{p}logits_addr", "Q"), ("Q", 0), Param(f"{p}vocab_size", "I"), ("I", 0))
    q.cpu_call(self.card, abi.CPU_OP_SAMPLE, args, res_addr=self._out,
               reads=(self._hist, self._bias), writes=(self._out,), timed=True, name="x280_sample")
    self._cg1 = q.compile()
    return self._cg1

  def sample_buffer(
    self,
    logits: Any,
    params: Any,
    history: Sequence[int] = (),
    rng: np.random.Generator | None = None,
    *,
    vocab_size: int | None = None,
    rng_u01: float | None = None,
    cluster: Any = None,
  ) -> int:
    """Sample one token directly from 1-card or 2-card DRAM `logits` matching `infserver.sampler.sample_token`."""
    bufs = tuple(logits) if isinstance(logits, (list, tuple)) else (logits,)
    if len(bufs) == 1:
      mem, vsize, dt, stride = _infer_logits_spec(bufs[0], vocab_size)
      if mem.card is not self.card: raise ValueError("sampler and logits must use the same card")
      cg = self._ensure_single_cg()
      p = self.prefix
      patch = self.patches(params, history, rng, vocab_size=vsize, dtype=dt, face_stride=stride, rng_u01=rng_u01)
      patch[f"{p}logits_addr"] = mem.addr
      patch[f"{p}vocab_size"] = vsize
      cg.run(patch, wait=True)
      self._last_cg = cg
      return self.token()

    key = (tuple((b.mem.card, b.mem.addr, b.mem.nbytes, b.dtype, getattr(b, "face", None)) for b in bufs), vocab_size)
    if self._cg_multi_key != key:
      q = Queue(cluster)
      self.enqueue(q, bufs, vocab_size=vocab_size, timed=True)
      self._cg_multi = q.compile()
      self._cg_multi_key = key
    patch = self.patches(params, history, rng, rng_u01=rng_u01)
    self._cg_multi.run(patch, wait=True)
    self._last_cg = self._cg_multi
    return self.token()

  def last_us(self) -> float:
    return self._last_cg.timings_us()[0][1]

  def close(self):
    for m in (self._out, self._hist, self._bias):
      m.free()


def stats(card: Card) -> dict[str, int | float]:
  """Return live X280 dispatch and sampler hardware counters from `card`."""
  return card.x280_stats()


def profile(card: Card, limit: int = 256) -> list[dict[str, int | float]]:
  """Return recent X280 hardware profiler ring events from `card`."""
  return card.x280_profile(limit)


# ============================================================================
# Out-of-Band X280 Continuous Hardware Profiler (9 idle harts across C1..C3)
# ============================================================================

_OOB_CTRL_OFF = abi.OOB_CTRL_OFF
_OOB_TILES_OFF = abi.OOB_TILES_OFF
_OOB_SNAP_OFF = abi.OOB_SNAP_OFF
_OOB_RING_OFF = abi.OOB_RING_OFF
_OOB_RING_CAP = abi.OOB_RING_CAP
_OOB_MODES = {"pc": 1, "full": 2, "counters": 3, "brisc_pc": 4}
_PROG_SLOT0 = 0x6000
_PROG_SLOT_BYTES = abi.PROG_MAX_BYTES
_RISC_NAMES = ("BRISC", "NCRISC", "TRISC0", "TRISC1", "TRISC2")
_OOB_DTYPE = np.dtype([
  ("mtime", "<u8"), ("tile_id", "<u4"), ("meta", "<u4"),
  ("pc", "<u4", (5,)),
  ("noc0_rd_w", "<u4"), ("noc0_wr_w", "<u4"),
  ("noc1_rd_w", "<u4"), ("noc1_wr_w", "<u4"),
  ("fpu_cyc", "<u4"), ("fpu_act", "<u4"), ("sfpu_act", "<u4"),
  ("unpack_act", "<u4"), ("pack_act", "<u4"), ("stall_act", "<u4"), ("l1_grant", "<u4"),
])
assert _OOB_DTYPE.itemsize == 80


def _to_rel_pc(pc: int) -> int | None:
  for base in (_PROG_SLOT0, _PROG_SLOT0 + _PROG_SLOT_BYTES):
    if base <= pc < base + _PROG_SLOT_BYTES:
      return pc - base
  return None


def _symbolize_pc(pc: int, insts: dict[int, dict[str, Any]] | None) -> tuple[str, str, str | None]:
  """Return `(display_asm, category, rel_pc_hex_or_none)` for a sampled RISC-V PC."""
  rel = _to_rel_pc(pc)
  if rel is not None and insts and rel in insts:
    info = insts[rel]
    return f"{pc:#06x}  {info['asm']}", str(info["cat"]), f"{rel:04x}"
  if 0x0200 <= pc < 0x4800:
    from tinybh.tools.disasm import symbolize_fw_pc
    _, label, cat = symbolize_fw_pc(pc)
    return f"{pc:#06x}  {label}", cat, None
  return f"{pc:#06x}", ("scalar" if rel is not None else "fw_sync"), (f"{rel:04x}" if rel is not None else None)


class OobTrace:
  """Decoded trace captured by the out-of-band X280 hardware profiler."""
  def __init__(self, samples: np.ndarray, total_captured: int, duration_us: float, tiles: tuple[int, ...], mode: str,
               sfpu_snap: dict[int, tuple[int, int]] | None = None):
    self.samples = samples
    self.total_captured = int(total_captured)
    self.duration_us = float(duration_us)
    self.tiles = tiles
    self.mode = mode
    self.sfpu_snap = sfpu_snap

  @property
  def n_samples(self) -> int:
    return int(self.samples.shape[0])

  @property
  def rate_khz(self) -> float:
    return (self.total_captured / self.duration_us) * 1e3 if self.duration_us > 0 else 0.0

  @property
  def per_tile_khz(self) -> float:
    return self.rate_khz / max(1, len(self.tiles))

  def slice_time(self, t0_mtime: int, t1_mtime: int) -> OobTrace:
    """Return a sub-trace restricted to `[t0_mtime, t1_mtime]` (50 MHz CLINT mtime ticks)."""
    if not self.samples.size:
      return self
    m = self.samples["mtime"]
    # Pad +/- 25 ticks (0.5 us) to capture boundary counter endpoints cleanly
    lo = int(np.searchsorted(m, max(0, int(t0_mtime) - 25), side="left"))
    hi = int(np.searchsorted(m, int(t1_mtime) + 25, side="right"))
    sub = self.samples[lo:hi]
    dur = max(0.0, (t1_mtime - t0_mtime) * 0.02)
    # Propagate idle start/stop SFPU snapshot when this slice spans essentially the whole capture
    snap = self.sfpu_snap if (self.sfpu_snap and self.duration_us > 0 and dur >= 0.65 * self.duration_us) else None
    return OobTrace(sub, int(sub.shape[0]), dur if dur > 0 else self.duration_us, self.tiles, self.mode, sfpu_snap=snap)

  def _slice(self, tile_id: int | None = None, *, kernel_only: bool = False) -> np.ndarray:
    s = self.samples
    if tile_id is not None:
      s = s[s["tile_id"] == tile_id]
    if kernel_only and s.size:
      mask = np.any(s["pc"] >= _PROG_SLOT0, axis=1)
      if np.any(mask):
        s = s[mask]
    return s

  @staticmethod
  def _diagnose(fpu_pct: float | None, sfpu_pct: float | None, unpack_pct: float | None, pack_pct: float | None,
                stall_pct: float | None, n0_gbps: float, n1_gbps: float, skew: float) -> str:
    notes = []
    if fpu_pct is not None:
      sf = sfpu_pct or 0.0
      un = unpack_pct or 0.0
      pk = pack_pct or 0.0
      if fpu_pct >= 70.0: notes.append(f"FPU-bound ({fpu_pct:.1f}%)")
      elif sf >= 65.0: notes.append(f"SFPU-bound ({sf:.1f}%)")
      elif n0_gbps + n1_gbps >= 200.0: notes.append(f"NoC/DRAM-bound ({n0_gbps + n1_gbps:.0f} GB/s)")
      elif pk >= 60.0 and max(fpu_pct, sf) < 40.0: notes.append(f"Pack-bound ({pk:.1f}%)")
      elif un >= 60.0 and max(fpu_pct, sf) < 40.0: notes.append(f"Unpack-bound ({un:.1f}%)")
      elif stall_pct is not None and stall_pct >= 40.0 and max(fpu_pct, sf) < 40.0: notes.append(f"Stall-bound ({stall_pct:.1f}%)")
      elif max(fpu_pct, sf, un, pk) < 20.0: notes.append("DMA/sync/launch-bound")
    if skew >= 1.25: notes.append(f"worker skew {skew:.2f}x")
    return " · ".join(notes) or "balanced"

  def summary(self, *, tile_id: int | None = None, kernel_only: bool = True, per_worker: bool = False) -> dict[str, Any]:
    """Compute live FPU/SFPU/UNPACK/PACK/STALL/L1%, NoC0/NoC1 KiB & GB/s, per-worker skew, and sampling rate."""
    out: dict[str, Any] = {
      "mode": self.mode,
      "n_tiles": len(self.tiles),
      "samples_retained": self.n_samples,
      "samples_total": self.total_captured,
      "duration_us": round(self.duration_us, 2),
      "rate_khz": round(self.rate_khz, 1),
      "per_tile_khz": round(self.per_tile_khz, 2),
    }
    if not self.samples.size:
      return out
    tids = (tile_id,) if tile_id is not None else tuple(sorted(set(int(x) for x in self.samples["tile_id"])))
    if not tids:
      return out
    fpu_cyc_tot = fpu_act_tot = sfpu_cyc_tot = sfpu_tot = unp_tot = pck_tot = stall_tot = l1g_tot = 0
    n0r_tot = n0w_tot = n1r_tot = n1w_tot = 0
    active_us_max = 0.0
    cycles_map: dict[int, int] = {}
    workers_map: dict[int, dict[str, Any]] = {}
    for tid in tids:
      s = self._slice(tid, kernel_only=kernel_only)
      if s.shape[0] < 2:
        continue
      dt_w = float(s["mtime"][-1] - s["mtime"][0]) * 0.02
      active_us_max = max(active_us_max, dt_w)
      fc = int(np.uint32(s["fpu_cyc"][-1] - s["fpu_cyc"][0]))
      fa = int(np.uint32(s["fpu_act"][-1] - s["fpu_act"][0]))
      un = int(np.uint32(s["unpack_act"][-1] - s["unpack_act"][0]))
      pk = int(np.uint32(s["pack_act"][-1] - s["pack_act"][0]))
      st = int(np.uint32(s["stall_act"][-1] - s["stall_act"][0]))
      l1 = int(np.uint32(s["l1_grant"][-1] - s["l1_grant"][0]))
      n0r = int(np.uint32(s["noc0_rd_w"][-1] - s["noc0_rd_w"][0]))
      n0w = int(np.uint32(s["noc0_wr_w"][-1] - s["noc0_wr_w"][0]))
      n1r = int(np.uint32(s["noc1_rd_w"][-1] - s["noc1_rd_w"][0]))
      n1w = int(np.uint32(s["noc1_wr_w"][-1] - s["noc1_wr_w"][0]))
      sf_pair = self.sfpu_snap.get(tid) if self.sfpu_snap else None
      sf_fc, sf = sf_pair if sf_pair is not None else (0, 0)
      fpu_cyc_tot += fc; fpu_act_tot += fa
      sfpu_cyc_tot += sf_fc; sfpu_tot += sf
      unp_tot += un; pck_tot += pk; stall_tot += st; l1g_tot += l1
      n0r_tot += n0r; n0w_tot += n0w; n1r_tot += n1r; n1w_tot += n1w
      if fc > 0:
        cycles_map[tid] = fc
        if per_worker:
          w_entry = {
            "cycles": fc,
            "fpu_pct": round(100.0 * fa / fc, 1),
            "unpack_pct": round(100.0 * un / fc, 1),
            "pack_pct": round(100.0 * pk / fc, 1),
            "stall_pct": round(100.0 * st / fc, 1),
            "noc0_rd_kib": round(n0r * 64.0 / 1024.0, 1),
            "noc1_wr_kib": round(n1w * 64.0 / 1024.0, 1),
          }
          if sf_fc > 0:
            w_entry["sfpu_pct"] = round(min(100.0, 100.0 * sf / fc), 1)
          workers_map[tid] = w_entry
    out["active_us"] = round(active_us_max, 2)
    fpu_pct = round(100.0 * fpu_act_tot / fpu_cyc_tot, 1) if fpu_cyc_tot > 0 else None
    sfpu_pct = round(min(100.0, 100.0 * sfpu_tot / fpu_cyc_tot), 1) if (fpu_cyc_tot > 0 and sfpu_cyc_tot > 0) else None
    unpack_pct = round(100.0 * unp_tot / fpu_cyc_tot, 1) if fpu_cyc_tot > 0 else None
    pack_pct = round(100.0 * pck_tot / fpu_cyc_tot, 1) if fpu_cyc_tot > 0 else None
    stall_pct = round(100.0 * stall_tot / fpu_cyc_tot, 1) if fpu_cyc_tot > 0 else None
    l1_pct = round(100.0 * l1g_tot / fpu_cyc_tot, 1) if fpu_cyc_tot > 0 else None
    if fpu_pct is not None:
      out["fpu_pct"] = fpu_pct
      if sfpu_pct is not None:
        out["sfpu_pct"] = sfpu_pct
      out["unpack_pct"] = unpack_pct
      out["pack_pct"] = pack_pct
      out["stall_pct"] = stall_pct
      out["l1_grant_pct"] = l1_pct
    out["noc0_rd_kib"] = round(n0r_tot * 64.0 / 1024.0, 1)
    out["noc0_wr_kib"] = round(n0w_tot * 64.0 / 1024.0, 1)
    out["noc1_rd_kib"] = round(n1r_tot * 64.0 / 1024.0, 1)
    out["noc1_wr_kib"] = round(n1w_tot * 64.0 / 1024.0, 1)
    n0_gbps = round((n0r_tot * 64.0) / (active_us_max * 1e3), 2) if active_us_max > 0 else 0.0
    n1_gbps = round((n1w_tot * 64.0) / (active_us_max * 1e3), 2) if active_us_max > 0 else 0.0
    out["noc0_rd_gbps"] = n0_gbps
    out["noc1_wr_gbps"] = n1_gbps
    skew = 1.0
    if cycles_map:
      vals = sorted(cycles_map.values())
      low, med, high = vals[0], vals[len(vals) // 2], vals[-1]
      skew = round(high / low, 2) if low else 1.0
      out["cyc_min"], out["cyc_med"], out["cyc_max"], out["skew"] = low, med, high, skew
    out["diagnosis"] = self._diagnose(fpu_pct, sfpu_pct, unpack_pct, pack_pct, stall_pct, n0_gbps, n1_gbps, skew)
    if per_worker:
      out["cycles"] = cycles_map
      out["workers"] = workers_map
    return out

  @staticmethod
  def _analyze_prog(prog: Any) -> list[dict[str, Any]]:
    img = prog.image if hasattr(prog, "image") else (prog if isinstance(prog, (bytes, bytearray)) else None)
    if not img:
      return [{"insts": {}, "loops": []} for _ in range(5)]
    from tinybh.tools.disasm import analyze_image
    return analyze_image(bytes(img))

  def pc_hotspots(
    self,
    prog: Any = None,
    *,
    tile_id: int | None = None,
    top: int = 5,
    kernel_only: bool = True,
    _analysis: list[dict[str, Any]] | None = None,
  ) -> dict[str, list[dict[str, Any]]]:
    """Per-RISC top-K live PCs with percentages, category, and symbolized RV32/Tensix/firmware disassembly."""
    s = self._slice(tile_id, kernel_only=kernel_only)
    if s.shape[0] == 0:
      return {r: [] for r in _RISC_NAMES}
    analysis = _analysis if _analysis is not None else self._analyze_prog(prog)
    out: dict[str, list[dict[str, Any]]] = {}
    n = int(s.shape[0])
    for r_idx, rname in enumerate(_RISC_NAMES):
      insts = analysis[r_idx]["insts"]
      cnt = collections.Counter(int(x) for x in s["pc"][:, r_idx])
      entries = []
      for pc, c in cnt.most_common(top):
        asm_s, cat, rel_hex = _symbolize_pc(pc, insts)
        item: dict[str, Any] = {"pc": f"{pc:#06x}", "pct": round(100.0 * c / n, 1), "count": c, "asm": asm_s, "cat": cat}
        if rel_hex is not None:
          item["rel_pc"] = rel_hex
        entries.append(item)
      out[rname] = entries
    return out

  def pc_profile(
    self,
    prog: Any = None,
    *,
    tile_id: int | None = None,
    kernel_only: bool = True,
    _analysis: list[dict[str, Any]] | None = None,
  ) -> dict[str, dict[str, Any]]:
    """Full per-PC histogram (slot-folded to `rel_pc`), worker.elf symbol breakdown, 7-category activity, and hot loops."""
    from tinybh.tools.disasm import PC_CATEGORIES, symbolize_fw_pc
    s = self._slice(tile_id, kernel_only=kernel_only)
    if s.shape[0] == 0:
      return {}
    analysis = _analysis if _analysis is not None else self._analyze_prog(prog)
    n = int(s.shape[0])
    out: dict[str, dict[str, Any]] = {}
    for r_idx, rname in enumerate(_RISC_NAMES):
      insts = analysis[r_idx]["insts"]
      loops = analysis[r_idx]["loops"]
      raw_cnt = collections.Counter(int(x) for x in s["pc"][:, r_idx])
      rel_cnt: dict[int, int] = collections.Counter()
      fw_cnt: dict[tuple[str, str], int] = collections.Counter()
      cat_cnt: dict[str, int] = {k: 0 for k in PC_CATEGORIES}
      for pc, c in raw_cnt.items():
        rel = _to_rel_pc(pc)
        if rel is not None:
          rel_cnt[rel] += c
          cat = insts[rel]["cat"] if rel in insts else "scalar"
          cat_cnt[cat] = cat_cnt.get(cat, 0) + c
        elif 0x0200 <= pc < 0x4800:
          sym, _, cat = symbolize_fw_pc(pc)
          fw_cnt[(sym, cat)] += c
          cat_cnt[cat] = cat_cnt.get(cat, 0) + c
        else:
          cat_cnt["fw_sync"] += c
      pcs_map = {
        f"{rel:04x}": {
          "pct": round(100.0 * c / n, 2),
          "count": c,
          "cat": insts[rel]["cat"] if rel in insts else "scalar",
        }
        for rel, c in sorted(rel_cnt.items(), key=lambda kv: (-kv[1], kv[0]))
      }
      fw_list = [
        {"sym": sym, "cat": cat, "pct": round(100.0 * c / n, 1), "count": c}
        for (sym, cat), c in fw_cnt.most_common(10)
      ]
      cats_pct = {k: round(100.0 * cat_cnt[k] / n, 1) for k in PC_CATEGORIES if cat_cnt[k] > 0}
      # Roll up PC hits per loop (innermost/distinct loops with >= 1% of samples)
      loop_rows = []
      for lo, hi, lcat, ldesc in loops:
        lc = sum(c for rel, c in rel_cnt.items() if lo <= rel <= hi)
        if lc > 0 and (100.0 * lc / n) >= 1.0:
          loop_rows.append({
            "range": f"L_{lo:x}..{hi:04x}",
            "pc": f"{lo:04x}",
            "cat": lcat,
            "pct": round(100.0 * lc / n, 1),
            "count": lc,
            "desc": ldesc,
          })
      loop_rows.sort(key=lambda x: (-x["count"], x["pc"]))
      out[rname] = {
        "total": n,
        "pcs": pcs_map,
        "fw": fw_list,
        "cats": cats_pct,
        "loops": loop_rows[:6],
      }
    return out

  def timeseries(self, *, tile_id: int = 0, buckets: int = 8, kernel_only: bool = True) -> list[dict[str, Any]]:
    """Phase-by-phase FPU%, stall%, NoC0/NoC1 traffic, and dominant TRISC1 PC over the captured window."""
    s = self._slice(tile_id, kernel_only=kernel_only)
    if s.shape[0] < 2:
      return []
    nb = min(buckets, max(1, s.shape[0] // 2))
    t0_base = int(s["mtime"][0])
    rows = []
    for bi in range(nb):
      lo = (bi * s.shape[0]) // nb
      hi = ((bi + 1) * s.shape[0]) // nb - 1
      if hi <= lo:
        continue
      a, b = s[lo], s[hi]
      bc = int(np.uint32(b["fpu_cyc"] - a["fpu_cyc"]))
      bf = int(np.uint32(b["fpu_act"] - a["fpu_act"]))
      bun = int(np.uint32(b["unpack_act"] - a["unpack_act"]))
      bpk = int(np.uint32(b["pack_act"] - a["pack_act"]))
      bs = int(np.uint32(b["stall_act"] - a["stall_act"]))
      br = int(np.uint32(b["noc0_rd_w"] - a["noc0_rd_w"]))
      bw = int(np.uint32(b["noc1_wr_w"] - a["noc1_wr_w"]))
      rows.append({
        "t0_us": round((int(a["mtime"]) - t0_base) * 0.02, 1),
        "t1_us": round((int(b["mtime"]) - t0_base) * 0.02, 1),
        "fpu_pct": round(100.0 * bf / bc, 1) if bc else 0.0,
        "unpack_pct": round(100.0 * bun / bc, 1) if bc else 0.0,
        "pack_pct": round(100.0 * bpk / bc, 1) if bc else 0.0,
        "stall_pct": round(100.0 * bs / bc, 1) if bc else 0.0,
        "noc0_rd_kib": round(br * 64.0 / 1024.0, 1),
        "noc1_wr_kib": round(bw * 64.0 / 1024.0, 1),
        "trisc1_pc": f"{int(b['pc'][3]):#06x}",
      })
    return rows

  def to_dict(self, prog: Any = None, *, tile_id: int | None = None, buckets: int = 8, per_worker: bool = True) -> dict[str, Any]:
    tid = self.tiles[0] if (tile_id is None and self.tiles) else (tile_id or 0)
    analysis = self._analyze_prog(prog)
    return {
      "summary": self.summary(tile_id=tile_id, per_worker=per_worker),
      "hotspots": self.pc_hotspots(prog=prog, tile_id=tile_id, _analysis=analysis),
      "pc_profile": self.pc_profile(prog=prog, tile_id=tile_id, _analysis=analysis),
      "timeseries": self.timeseries(tile_id=tid, buckets=buckets),
    }


class OobProfiler:
  """Zero-perturbation out-of-band hardware profiler running on idle X280 Aux harts (Clusters 1-3).

  Reads live 5-RISC PCs (`0xFFB13138..3148`), NoC0/NoC1 NIU bandwidth counters (`0xFFB20200`/`0xFFB30200`),
  and live Tensix hardware PMCs (`0xFFB12100`) purely read-only over pre-mapped 2 MiB TLB windows into
  local coherent L3 rings (~11-26M samples/s across all 140 workers with <0.1% kernel impact).
  """
  def __init__(
    self,
    card: Card,
    tiles: Sequence[int] | None = None,
    *,
    mode: str = "full",
    period_us: float = 0.0,
    n_harts: int = 3,
    noc_mode: int = 2,
    live_pmc: bool = True,
    clusters: Sequence[int] | None = None,
  ):
    if mode not in _OOB_MODES:
      raise ValueError(f"unknown OOB mode {mode!r}; expected one of {tuple(_OOB_MODES)}")
    self.card = card
    self.mode = mode
    self._mode_code = _OOB_MODES[mode]
    self.tiles = tuple(range(len(card.workers)) if tiles is None else (int(t) for t in tiles))
    if len(set(self.tiles)) != len(self.tiles) or any(t < 0 or t >= len(card.workers) for t in self.tiles):
      raise ValueError("expected distinct worker IDs within the card grid")
    avail = [cid for cid in (1, 2, 3) if X280_CLUSTERS[cid] in getattr(card, "_x280_clusters", ())]
    if clusters is not None:
      avail = list(dict.fromkeys(cid for cid in clusters if cid in avail))
    self._clusters = tuple(avail[:len(self.tiles)])
    self._n_harts = max(1, min(3, int(n_harts)))
    self._period_ticks = max(0, int(round(period_us * 50.0)))
    self._noc_mode = int(noc_mode)
    self._live_pmc = bool(live_pmc)
    self._running = False
    self._per_c: dict[int, list[int]] = {}
    self._sfpu0: dict[int, tuple[int, int]] | None = None
    self.trace: OobTrace | None = None
    if self._clusters and self.tiles:
      self._configure()

  def _snapshot_sfpu(self) -> dict[int, tuple[int, int]]:
    # Idle read-only snapshot of hardware SFPU counter (sel=1 in FPU block) across all assigned tiles (~10 us).
    w0 = self.card.workers[0]
    self.card.write32(self.card.all_tiles, 0xFFB1201C, 1 << 8)
    _ = self.card.read32(w0, 0xFFB1201C)
    for cid in self._clusters:
      self.card.write32(X280_CLUSTERS[cid], X280_CLUSTER_BASES[cid] + _OOB_CTRL_OFF, 3)
    out: dict[int, tuple[int, int]] = {}
    for cid in self._clusters:
      ct, base = X280_CLUSTERS[cid], X280_CLUSTER_BASES[cid]
      until(f"X280 C{cid} OOB SFPU snap", lambda ct=ct, b=base: self.card.read32(ct, b + _OOB_CTRL_OFF) == 0 or None, 2.0)
      tlist = self._per_c[cid]
      if tlist:
        raw = bytes(self.card.at(ct, base + _OOB_SNAP_OFF, "B")[:len(tlist) * 8])
        vals = struct.unpack(f"<{len(tlist) * 2}I", raw)
        for i, wid in enumerate(tlist):
          out[wid] = (vals[2 * i], vals[2 * i + 1])
    self.card.write32(self.card.all_tiles, 0xFFB1201C, 0)
    _ = self.card.read32(w0, 0xFFB1201C)
    return out

  def _start_live_pmcs(self) -> None:
    # Start all 5 Tensix hardware counter blocks once out-of-band (zero worker.bin involvement).
    # Mode register offsets: INSTRN=0x04, UNPACK=0x10, FPU=0x1C, L1=0x34, PACK=0xF4.
    regs = self.card.at(self.card.all_tiles, 0xFFB12000, "I")
    regs[0x68 // 4] = 0
    regs[0x218 // 4] = regs[0x218 // 4] & ~0x70  # L1 bank 0
    for mode_off in (0x04, 0x10, 0x1C, 0x34, 0xF4):
      regs[mode_off // 4 - 1] = 0xFFFFFFFF
      regs[mode_off // 4] = 0
      regs[mode_off // 4 + 1] = 0
    regs[0x04 // 4] = 283 << 8  # INSTRN: ANY_THREAD_STALL
    regs[0x10 // 4] = 7 << 8    # UNPACK: UNPACK0_BUSY_THREAD0
    regs[0xF4 // 4] = 18 << 8   # PACK: PACKER_BUSY
    regs[0x1C // 4] = 0 << 8    # FPU: FPU active cycles (SFPU read at idle start/stop)
    regs[0x34 // 4] = 256 << 8  # L1: L1_0_UNPACKER_0_GRANT
    for ctrl_off in (0x08, 0x14, 0x20, 0x38, 0xF8):
      regs[ctrl_off // 4] = 1

  def _configure(self) -> None:
    self._per_c = {cid: [] for cid in self._clusters}
    for i, wid in enumerate(self.tiles):
      self._per_c[self._clusters[i % len(self._clusters)]].append(wid)
    for cid in self._clusters:
      ct, base = X280_CLUSTERS[cid], X280_CLUSTER_BASES[cid]
      tlist = self._per_c[cid]
      if tlist:
        descs = [((wid << 16) | (self.card.workers[wid][1] << 6) | self.card.workers[wid][0]) for wid in tlist]
        raw_d = struct.pack(f"<{len(descs)}I", *descs)
        self.card.at(ct, base + _OOB_TILES_OFF, "B")[:len(raw_d)] = raw_d
      ctrl = self.card.at(ct, base + _OOB_CTRL_OFF, "I")
      ctrl[1] = self._mode_code
      ctrl[2] = len(tlist)
      ctrl[3] = self._n_harts
      ctrl[4] = self._period_ticks
      ctrl[5] = self._noc_mode
      ctrl[6] = 0
      ctrl[0] = 2  # program pre-mapped 2M TLBs 40..179
    for cid in self._clusters:
      ct, base = X280_CLUSTERS[cid], X280_CLUSTER_BASES[cid]
      until(f"X280 C{cid} OOB TLB init", lambda ct=ct, b=base: self.card.read32(ct, b + _OOB_CTRL_OFF) == 0 or None, 2.0)

  def start(self) -> OobProfiler:
    if not self._clusters or not self.tiles:
      return self
    self._sfpu0 = None
    if self._live_pmc and self._mode_code in (2, 3):
      self._start_live_pmcs()
      self._sfpu0 = self._snapshot_sfpu()
    for cid in self._clusters:
      ct, base = X280_CLUSTERS[cid], X280_CLUSTER_BASES[cid]
      self.card.write32(ct, base + _OOB_CTRL_OFF + 0x18, 0)  # reset head
      self.card.write32(ct, base + _OOB_CTRL_OFF, 1)         # start sampling
    self._running = True
    return self

  def stop(self) -> OobTrace:
    if not self._clusters or not self.tiles or not self._running:
      self.trace = OobTrace(np.empty(0, dtype=_OOB_DTYPE), 0, 0.0, self.tiles, self.mode)
      return self.trace
    for cid in self._clusters:
      self.card.write32(X280_CLUSTERS[cid], X280_CLUSTER_BASES[cid] + _OOB_CTRL_OFF, 0)
    chunks: list[np.ndarray] = []
    total_captured = 0
    dt_us = 0.0
    for cid in self._clusters:
      ct, base = X280_CLUSTERS[cid], X280_CLUSTER_BASES[cid]
      until(f"X280 C{cid} OOB stop", lambda ct=ct, b=base: self.card.read32(ct, b + _OOB_CTRL_OFF + 0x1C) == 0 or None, 2.0)
      raw_hdr = bytes(self.card.at(ct, base + _OOB_CTRL_OFF, "B")[:48])
      _, _, _, _, _, _, head, _, t0, t1 = struct.unpack("<8IQQ", raw_hdr)
      total_captured += head
      if t1 > t0:
        dt_us = max(dt_us, (t1 - t0) * 0.02)
      take = min(head, _OOB_RING_CAP)
      if take:
        # The ring starts 1 MiB into a 2 MiB MMIO window. Samples may straddle its end.
        addr, size = base + _OOB_RING_OFF, take * _OOB_DTYPE.itemsize
        first = min(size, TLB_SIZE - addr % TLB_SIZE)
        raw_ring = bytes(self.card.at(ct, addr)[:first])
        if size > first: raw_ring += bytes(self.card.at(ct, addr + first)[:size - first])
        chunks.append(np.frombuffer(raw_ring, dtype=_OOB_DTYPE))
    sfpu_delta: dict[int, tuple[int, int]] | None = None
    if self._sfpu0 is not None:
      sfpu1 = self._snapshot_sfpu()
      sfpu_delta = {
        wid: ((sfpu1[wid][0] - c0) & 0xFFFFFFFF, (sfpu1[wid][1] - s0) & 0xFFFFFFFF)
        for wid, (c0, s0) in self._sfpu0.items() if wid in sfpu1
      }
      self._sfpu0 = None
    self._running = False
    arr = np.concatenate(chunks) if chunks else np.empty(0, dtype=_OOB_DTYPE)
    if arr.size:
      arr = arr[np.argsort(arr["mtime"], kind="stable")]
    self.trace = OobTrace(arr, total_captured, dt_us, self.tiles, self.mode, sfpu_snap=sfpu_delta)
    return self.trace

  def __enter__(self) -> OobProfiler:
    return self.start()

  def __exit__(self, exc_type, exc, tb) -> None:
    if self._running:
      self.stop()


@contextlib.contextmanager
def oob_profile(
  card: Card,
  tiles: Sequence[int] | None = None,
  *,
  mode: str = "full",
  period_us: float = 0.0,
  n_harts: int = 3,
  noc_mode: int = 2,
  live_pmc: bool = True,
):
  """Context manager capturing a zero-impact out-of-band X280 trace around any workload."""
  prof = OobProfiler(card, tiles, mode=mode, period_us=period_us, n_harts=n_harts, noc_mode=noc_mode, live_pmc=live_pmc)
  prof.start()
  try:
    yield prof
  finally:
    prof.stop()
