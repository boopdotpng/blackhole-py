"""On-device X280 LLM token sampler (`X280Sampler`, `sample`, `pack_sample_args`)."""
from __future__ import annotations
import struct, warnings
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
  return (abi.SAMPLE_F32 if dtype else 0) | (abi.SAMPLE_RAW_U01 if raw_u01 else 0) | ((int(face_stride) & 0x1FF) << 8)


def pack_sample_args(
  logits_addr: int, vocab_size: int, *, logits_addr1: int = 0, split_vocab: int = 0, dtype: int = 0,
  face_stride: int = 0, top_k: int = 0, temperature: float = 0.0, top_p: float = 1.0, min_p: float = 0.0,
  rep_penalty: float = 1.0, pres_penalty: float = 0.0, freq_penalty: float = 0.0, history_addr: int = 0,
  history_len: int = 0, bias_addr: int = 0, bias_len: int = 0, rng_seed: int = 0, rng_flags: int = 0,
) -> bytes:
  mode = sample_mode(dtype, face_stride, bool(rng_flags & 1))
  return struct.pack(
    _SAMPLE_FMT, int(logits_addr), int(logits_addr1), int(history_addr), int(bias_addr), int(rng_seed) & 0xFFFFFFFFFFFFFFFF,
    int(vocab_size), int(split_vocab), int(mode), int(top_k), int(history_len), int(bias_len),
    float(temperature), float(top_p), float(min_p), float(rep_penalty), float(pres_penalty), float(freq_penalty),
  )


def _scalar_arg(v: Any, fmt: str) -> Any:
  if isinstance(v, Param): return v
  if (vi := _var_info(v)) is not None:
    vname, vmin, vmax, uval = vi
    return Param(vname, fmt, bounds=(vmin, vmax)) if uval is None else (fmt, uval)
  if fmt == "Q": return ("Q", int(v) & 0xFFFFFFFFFFFFFFFF)
  return (fmt, float(v) if fmt == "f" else int(v))


def _infer_logits_spec(buf: Any, vocab_size: int | None, *, warn: bool = True) -> tuple[Mem, int, int, int]:
  mem = buf.mem
  if mem is None or mem.space == "l1": raise ValueError("x280.sample requires host or DRAM logits")
  mem.check(_capture.get())
  if buf.dtype is dtypes.bf16: dt = 0
  elif buf.dtype is dtypes.f32: dt = 1
  else: raise ValueError(f"x280.sample supports bf16/f32 logits, got {buf.dtype}")
  valid, shape, face = getattr(buf, "valid", None), buf.shape, getattr(buf, "face", None)
  if face is None or face[0] == 1:
    vocab = int(np.prod(valid)) if (face is not None and valid is not None) else int(np.prod(shape))
    stride = 0
  else:
    lead = int(np.prod(shape[:-2])) if len(shape) > 2 else 1
    vocab = int(valid[-1]) if valid is not None else lead * int(shape[-1])
    stride = int(face[0] * face[1])
    if warn:
      warnings.warn(
        f"x280.sample received padded {face[0]}x{face[1]} logits (face_stride={stride}, 16x slower scalar path); "
        "output 1D/1x16 faces (`g.dram(V)` or `(..., 1, 16)`) or `layout=bh.ROW_MAJOR` for the 16-hart RVV fast path",
        UserWarning, stacklevel=3,
      )
  n = vocab if vocab_size is None else int(vocab_size)
  if not 0 < n <= min(vocab, abi.X280_MAX_VOCAB):
    raise ValueError(f"invalid X280 vocabulary size {n} for {vocab} logits (limit {abi.X280_MAX_VOCAB})")
  return mem, n, dt, stride


def _prepare_shards(q: Queue, logits: Any, vocab_size: int | None) -> tuple[Card, Mem, Mem | None, int, int, int, int, tuple[Mem, ...]]:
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
  card, elem = specs[0][0].card, (4 if dt else 2)
  if len(specs) == 1 or vsize <= specs[0][1]:
    m0 = specs[0][0]
    return card, m0, None, vsize, 0, dt, stride, (m0,)
  if len(specs) == 2:
    (m0, n0, _, _), (m1, _, _, _) = specs
    if m1.card is card: return card, m0, m1, vsize, n0, dt, stride, (m0, m1)
    nb = min(m1.nbytes, round_up((vsize - n0) * elem, 64)) if stride == 0 else m1.nbytes
    recv = q._alloc_dram(card, nb)
    q.copy(recv, m1, nbytes=nb, name="x280_logits_gather")
    return card, m0, recv, vsize, n0, dt, stride, (m0, recv)
  if stride != 0: raise ValueError("multi-shard (>2) x280.sample requires contiguous 1x16 or ROW_MAJOR logits")
  full = q._alloc_dram(card, round_up(vsize * elem, 64))
  rem, off = vsize, 0
  for m, n, _, _ in specs:
    if rem <= 0: break
    nb = min(rem, n) * elem
    q.copy(full.view(off, nb), m, nbytes=nb, name="x280_logits_gather")
    off += nb; rem -= min(rem, n)
  return card, full, None, vsize, 0, dt, 0, (full,)


def _encode_bias(logit_bias: dict[int, float] | None, vsize: int, limit: int | None = None) -> tuple[bytes, int]:
  if not logit_bias: return b"", 0
  pairs = [(int(k), float(v)) for k, v in logit_bias.items() if 0 <= int(k) < vsize]
  if limit is not None: pairs = pairs[:limit]
  return b"".join(struct.pack("<If", k, v) for k, v in pairs), len(pairs)


def sample(
  logits: Any, *, vocab_size: int | None = None, temperature: float | Param = 0.0, top_k: int | Param = 0,
  top_p: float | Param = 1.0, min_p: float | Param = 0.0, rep_penalty: float | Param = 1.0,
  pres_penalty: float | Param = 0.0, freq_penalty: float | Param = 0.0, history: Sequence[int] | None = None,
  logit_bias: dict[int, float] | None = None, seed: int | Param = 0, rng_u01: float | None = None,
  out: Buffer | Mem | str | None = None, timed: bool = False,
) -> int | Mem | Buffer:
  q = _capture.get()
  capturing = q is not None
  if q is None: q = Queue()
  card, m0, m1, vsize, split_v, dt, stride, shard_reads = _prepare_shards(q, logits, vocab_size)
  if isinstance(card, NullCard):
    if out == "dram": return Buffer.empty((1, 16), dtypes.i32, device=card)
    return out if isinstance(out, (Buffer, Mem)) else 0

  out_buf, own_out = None, False
  if out is None: own_out, out_mem = True, card.alloc_host(64)
  elif out == "dram":
    out_buf = Buffer.empty((1, 16), dtypes.i32, device=card)
    out_mem = out_buf.mem
  else:
    out_buf, out_mem = (out, out.mem) if isinstance(out, Buffer) else (None, out)
    if out_mem is None or out_mem.card is not card or out_mem.space == "l1" or out_mem.nbytes < 4:
      raise ValueError("sample output must be at least 4 bytes of host/DRAM memory on the primary card")
    out_mem.check(q)

  hist_mem, hist_len = None, 0
  if history:
    arr = np.asarray(history, dtype=np.uint32)
    hist_len = int(arr.size)
    hist_mem = card.alloc_host(max(64, hist_len * 4))
    hist_mem.host[:hist_len * 4] = arr.tobytes()

  raw_b, bias_len = _encode_bias(logit_bias, vsize)
  bias_mem = None
  if bias_len:
    bias_mem = card.alloc_host(max(64, len(raw_b)))
    bias_mem.host[:len(raw_b)] = raw_b

  rng_val = ("Q", int(rng_u01 * (1 << 53))) if rng_u01 is not None else _scalar_arg(seed, "Q")
  args = (
    m0, m1 if m1 is not None else ("Q", 0), hist_mem or ("Q", 0), bias_mem or ("Q", 0), rng_val,
    ("I", vsize), ("I", split_v), ("I", sample_mode(dt, stride, rng_u01 is not None)),
    _scalar_arg(top_k, "I"), ("I", hist_len), ("I", bias_len),
    _scalar_arg(temperature, "f"), _scalar_arg(top_p, "f"), _scalar_arg(min_p, "f"),
    _scalar_arg(rep_penalty, "f"), _scalar_arg(pres_penalty, "f"), _scalar_arg(freq_penalty, "f"),
  )
  reads = tuple(m for m in (*shard_reads, hist_mem, bias_mem) if m is not None)
  q.cpu_call(card, abi.CPU_OP_SAMPLE, args, res_addr=out_mem, reads=reads, writes=(out_mem,), timed=timed, name="x280_sample")
  if capturing: return out_buf if out_buf is not None else out_mem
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
    self.card, self.prefix = card, prefix
    self._out = card.alloc_host(64)
    self._out_mv = self._out.host.view(0, 4, fmt="I").mv
    self._hist, self._bias = card.alloc_host(max_history * 4), card.alloc_host(max_bias * 8)
    self._max_history, self._max_bias = max_history, max_bias
    self._bound_spec: tuple[int, int, int] = (0, 0, 0)
    self._cg1 = self._cg_multi_key = self._cg_multi = None

  def _param_args(self, m0: Any, m1: Any, vsize: Any, split_v: Any) -> tuple[Any, ...]:
    fixed = {"logits_addr": m0, "logits_addr1": m1, "history_addr": self._hist, "bias_addr": self._bias,
             "vocab_size": vsize, "split_vocab": split_v}
    return tuple(fixed[name] if name in fixed else Param(f"{self.prefix}{name}", fmt) for name, fmt in _SAMPLE_FIELDS)

  def enqueue(self, q: Queue, logits: Any, *, vocab_size: int | None = None, timed: bool = False, out: Buffer | Mem | None = None) -> Mem:
    card, m0, m1, vsize, split_v, dt, stride, shard_reads = _prepare_shards(q, logits, vocab_size)
    if card is not self.card: raise ValueError("sampler and primary logits shard must use the same card")
    self._bound_spec = (vsize, dt, stride)
    out_mem = self._out if out is None else (out.mem if isinstance(out, Buffer) else out)
    q.cpu_call(card, abi.CPU_OP_SAMPLE, self._param_args(m0, m1 or ("Q", 0), ("I", vsize), ("I", split_v)),
               res_addr=out_mem, reads=(*shard_reads, self._hist, self._bias), writes=(out_mem,), timed=timed, name="x280_sample")
    return out_mem

  def patches(
    self, params: Any, history: Sequence[int] = (), rng: np.random.Generator | None = None, *,
    vocab_size: int | None = None, dtype: int | None = None, face_stride: int | None = None, rng_u01: float | None = None,
  ) -> dict[str, Any]:
    vsize = self._bound_spec[0] if vocab_size is None else int(vocab_size)
    dt = self._bound_spec[1] if dtype is None else int(dtype)
    stride = self._bound_spec[2] if face_stride is None else int(face_stride)
    hlen = 0
    if history and (params.repetition_penalty != 1.0 or params.presence_penalty != 0.0 or params.frequency_penalty != 0.0):
      arr = np.asarray(history[-self._max_history:], dtype=np.uint32)
      hlen = int(arr.size)
      self._hist.host[:hlen * 4] = arr.tobytes()
    raw_b, blen = _encode_bias(params.logit_bias, vsize, self._max_bias)
    if blen: self._bias.host[:len(raw_b)] = raw_b
    if rng_u01 is not None: raw_u01, rng_val = True, int(rng_u01 * (1 << 53))
    elif rng is not None: raw_u01, rng_val = True, int(float(rng.random()) * (1 << 53))
    else: raw_u01, rng_val = False, int(params.seed or 0) & 0xFFFFFFFFFFFFFFFF
    p = self.prefix
    return {
      f"{p}mode": sample_mode(dt, stride, raw_u01), f"{p}top_k": int(params.top_k),
      f"{p}temperature": float(params.temperature), f"{p}top_p": float(params.top_p), f"{p}min_p": float(params.min_p),
      f"{p}rep_penalty": float(params.repetition_penalty), f"{p}pres_penalty": float(params.presence_penalty),
      f"{p}freq_penalty": float(params.frequency_penalty), f"{p}history_len": hlen, f"{p}bias_len": blen, f"{p}rng_seed": rng_val,
    }

  def token(self) -> int: return int(self._out_mv[0])

  def _ensure_single_cg(self):
    if self._cg1 is None:
      p, q = self.prefix, Queue()
      args = self._param_args(Param(f"{p}logits_addr", "Q"), ("Q", 0), Param(f"{p}vocab_size", "I"), ("I", 0))
      q.cpu_call(self.card, abi.CPU_OP_SAMPLE, args, res_addr=self._out,
                 reads=(self._hist, self._bias), writes=(self._out,), timed=True, name="x280_sample")
      self._cg1 = q.compile()
    return self._cg1

  def sample_buffer(
    self, logits: Any, params: Any, history: Sequence[int] = (), rng: np.random.Generator | None = None, *,
    vocab_size: int | None = None, rng_u01: float | None = None, cluster: Any = None,
  ) -> int:
    bufs = tuple(logits) if isinstance(logits, (list, tuple)) else (logits,)
    if len(bufs) == 1:
      mem, vsize, dt, stride = _infer_logits_spec(bufs[0], vocab_size)
      if mem.card is not self.card: raise ValueError("sampler and logits must use the same card")
      cg, p = self._ensure_single_cg(), self.prefix
      patch = self.patches(params, history, rng, vocab_size=vsize, dtype=dt, face_stride=stride, rng_u01=rng_u01)
      patch[f"{p}logits_addr"], patch[f"{p}vocab_size"] = mem.addr, vsize
      cg.run(patch, wait=True)
      self._last_cg = cg
      return self.token()
    key = (tuple((b.mem.card, b.mem.addr, b.mem.nbytes, b.dtype, getattr(b, "face", None)) for b in bufs), vocab_size)
    if self._cg_multi_key != key:
      q = Queue(cluster)
      self.enqueue(q, bufs, vocab_size=vocab_size, timed=True)
      self._cg_multi, self._cg_multi_key = q.compile(), key
    self._cg_multi.run(self.patches(params, history, rng, rng_u01=rng_u01), wait=True)
    self._last_cg = self._cg_multi
    return self.token()

  def last_us(self) -> float: return self._last_cg.timings_us()[0][1]
  def close(self):
    for m in (self._out, self._hist, self._bias): m.free()
