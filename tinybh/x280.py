"""On-device X280 sampling and command statistics."""
from __future__ import annotations
import struct
import warnings
from typing import Any, Sequence
import numpy as np
from tinygrad.dtype import dtypes
from tinybh.helpers import round_up
from tinybh.runtime import abi
from tinybh.runtime.buffer import Buffer
from tinybh.runtime.card import Card, Mem, NullCard
from tinybh.runtime.graph import Param, Queue, _capture, _var_info

# Exact layout of fw/x280_sampler.hpp `SampleArgs` (88 bytes).
_SAMPLE_FIELDS = (
  ("logits_addr", "Q"), ("logits_addr1", "Q"), ("history_addr", "Q"), ("bias_addr", "Q"), ("rng_seed", "Q"),
  ("vocab_size", "I"), ("split_vocab", "I"), ("mode", "I"), ("top_k", "I"), ("history_len", "I"), ("bias_len", "I"),
  ("temperature", "f"), ("top_p", "f"), ("min_p", "f"), ("rep_penalty", "f"), ("pres_penalty", "f"), ("freq_penalty", "f"),
)
_SAMPLE_FMT = "<" + "".join(fmt for _, fmt in _SAMPLE_FIELDS)
assert struct.calcsize(_SAMPLE_FMT) == abi.SAMPLE_ARG_BYTES


def sample_mode(dtype: int = 0, face_stride: int = 0, raw_u01: bool = False) -> int:
  """Pack X280 sampler mode flags (`dtype`: 0=BF16/1=FP32, `face_stride` in elements, and `raw_u01` RNG mode)."""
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
  """Serialize an 88-byte `SampleArgs` payload matching `fw/x280_sampler.hpp` for `PKT_CPU_CALL(CPU_OP_SAMPLE)`."""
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
    off += nb
    rem -= take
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

  Always write logits to DRAM as 1D (`g.dram(V, dt)`), `(..., 1, 16)`, or `layout=bh.ROW_MAJOR` so X280
  hits the 16-hart RVV fast path (`face_stride == 0`) instead of a 16x slower strided scalar path.
  Inside `@bh.jit` or `Queue.capture`, `sample()` fuses directly into the same command stream with zero
  host round-trip.

  Args:
    logits: Single DRAM `Buffer` or sequence of vocab-sharded `Buffer`s (same-card or 2-card TP=2).
    vocab_size: Optional active vocabulary size override (defaults to the buffer's logical width).
    temperature: Softmax temperature (`0.0` for greedy argmax).
    top_k: Restrict sampling to the top `k` logits (`0` disables top-k filtering).
    top_p: Nucleus sampling probability threshold in `(0, 1]`.
    min_p: Minimum probability ratio relative to the top token (`0.0` disables).
    rep_penalty: Multiplicative repetition penalty for tokens in `history` (`1.0` disables).
    pres_penalty: Additive presence penalty for tokens in `history`.
    freq_penalty: Additive per-occurrence frequency penalty for tokens in `history`.
    history: Prior token IDs used by repetition/presence/frequency penalties.
    logit_bias: Mapping `{token_id: bias}` added before sampling.
    seed: 64-bit RNG seed (or patchable `Param`/`Variable`).
    rng_u01: Optional pre-drawn uniform float in `[0, 1)` overriding the on-chip RNG.
    out: Output destination:
      - `None`: pinned host `Mem` (eager returns `int`; capture returns the 4-byte host `Mem`).
      - `'dram'`: allocates and returns a `(1, 16)` `i32` DRAM `Buffer` readable by the next DSL
        kernel via `tok_buf.read().scalar(0)` with zero host round-trip.
      - `Buffer` or `Mem`: writes the sampled `u32` token directly to that allocation.
    timed: If `True`, record hardware start/stop timestamps around the X280 call.

  Returns:
    Sampled token ID (`int`) when run eagerly with `out=None`, or the output `Buffer`/`Mem`.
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
    """Return the most recently sampled token ID from this sampler's pinned output slot."""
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
    """Return the elapsed device time (in microseconds) of the most recent `sample_buffer()` call."""
    return self._last_cg.timings_us()[0][1]

  def close(self):
    """Release the sampler's pinned host output, history, and logit-bias buffers."""
    for m in (self._out, self._hist, self._bias):
      m.free()


def stats(card: Card) -> dict[str, int | float]:
  """Return live X280 dispatch and sampler hardware counters from `card`."""
  return card.x280_stats()


def profile(card: Card, limit: int = 256) -> list[dict[str, int | float]]:
  """Return recent X280 hardware profiler ring events from `card`."""
  return card.x280_profile(limit)


def __getattr__(name: str):
  if name in ("OobProfiler", "OobTrace", "oob_profile", "_OOB_RING_CAP"):
    from tinybh.tools import oob
    return getattr(oob, name)
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
