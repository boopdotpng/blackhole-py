"""Zero-overhead X280 L2CPU DSL hooks (`bh.x280.sample`, `X280Sampler`, `stats`, `profile`).

Enqueues `PKT_CPU_CALL` packets directly inside the `Queue` compute stream so the X280
Command Processor executes sampling / post-processing immediately upon Tensix kernel completion
with ~5 ns dispatch latency and zero logits PCIe copy.
"""
from __future__ import annotations
import struct
from typing import Any, Sequence
import numpy as np
from tinybh.dtype import dtypes
from tinybh.runtime import abi
from tinybh.runtime.card import Card, Mem, NullCard
from tinybh.runtime.graph import Param, Queue, _capture

# Exact layout of fw/x280_sampler.hpp `SampleArgs` (96 bytes):
#   Q logits_addr, I vocab_size, I dtype(0=bf16,1=f32), I face_stride, I top_k,
#   f temperature, f top_p, f min_p, f rep_penalty, f pres_penalty, f freq_penalty,
#   Q history_addr, I history_len, I bias_len, Q bias_addr, Q rng_seed, I rng_flags, I out_stride, Q out_addr
_SAMPLE_FMT = "<QIIIIffffffQIIQQIIQ"
assert struct.calcsize(_SAMPLE_FMT) == 96


def pack_sample_args(
  logits_addr: int,
  vocab_size: int,
  *,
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
  out_stride: int = 0,
  out_addr: int = 0,
) -> bytes:
  return struct.pack(
    _SAMPLE_FMT,
    int(logits_addr), int(vocab_size), int(dtype), int(face_stride), int(top_k),
    float(temperature), float(top_p), float(min_p),
    float(rep_penalty), float(pres_penalty), float(freq_penalty),
    int(history_addr), int(history_len), int(bias_len), int(bias_addr),
    int(rng_seed) & 0xFFFFFFFFFFFFFFFF, int(rng_flags), int(out_stride), int(out_addr),
  )


def _infer_logits_spec(buf: Any) -> tuple[Mem, int, int, int]:
  """Extract `(mem, vocab_size, dtype_code, face_stride)` from a `tinybh.Buffer`."""
  mem = buf.mem
  assert mem is not None, "x280.sample requires a live Buffer (not symbolic)"
  if buf.dtype is dtypes.bf16: dt = 0
  elif buf.dtype is dtypes.f32: dt = 1
  else: raise ValueError(f"x280.sample supports bf16/f32 logits, got {buf.dtype}")
  valid = getattr(buf, "valid", None)
  shape = buf.shape
  face = getattr(buf, "face", None)
  if face is None:
    # ROW_MAJOR contiguous
    vocab = int(np.prod(shape))
    stride = 0
  else:
    fh, fw = face
    # Contiguous 1x16 faces (e.g. (1, V) or (N, 1, 16)): total valid elements = prod(valid or shape).
    # Padded 16x16 faces with row-0 logits: row length = valid[-1] or prod(shape[:-2])*shape[-1], strided by fh*fw.
    if fh == 1:
      vocab = int(np.prod(valid)) if valid is not None else int(np.prod(shape))
      stride = 0
    else:
      lead = int(np.prod(shape[:-2])) if len(shape) > 2 else 1
      vocab = int(valid[-1]) if valid is not None else lead * int(shape[-1])
      stride = int(fh * fw)
  return mem, vocab, dt, stride


def sample(
  logits: Any,
  *,
  vocab_size: int | None = None,
  temperature: float = 0.0,
  top_k: int = 0,
  top_p: float = 1.0,
  min_p: float = 0.0,
  rep_penalty: float = 1.0,
  pres_penalty: float = 0.0,
  freq_penalty: float = 0.0,
  history: Sequence[int] | None = None,
  logit_bias: dict[int, float] | None = None,
  seed: int = 0,
  rng_u01: float | None = None,
  out: Mem | None = None,
  timed: bool = False,
) -> int | Mem:
  """Sample a token directly on the Blackhole X280 L2CPU cores from DRAM logits with zero logits PCIe copy.

  - Inside a `@bh.jit` / `Queue.capture` block: records a `PKT_CPU_CALL(CPU_OP_SAMPLE)` inline
    in the compute stream and returns the pinned 4-byte host `Mem` holding the sampled token ID.
  - Eagerly outside a capture: executes immediately on X280 and returns the sampled `int` token ID.
  """
  mem, inferred_vocab, dt, stride = _infer_logits_spec(logits)
  card = mem.card
  vsize = inferred_vocab if vocab_size is None else int(vocab_size)
  if isinstance(card, NullCard):
    return 0

  hist_mem = None
  hist_len = 0
  if history:
    arr = np.asarray(history, dtype=np.uint32)
    hist_len = int(arr.size)
    hist_mem = card.alloc_host(max(64, hist_len * 4))
    hist_mem.host[:hist_len * 4] = arr.tobytes()

  bias_mem = None
  bias_len = 0
  if logit_bias:
    pairs = [(int(k), float(v)) for k, v in logit_bias.items() if 0 <= int(k) < vsize]
    bias_len = len(pairs)
    if bias_len:
      raw_b = b"".join(struct.pack("<If", k, v) for k, v in pairs)
      bias_mem = card.alloc_host(max(64, len(raw_b)))
      bias_mem.host[:len(raw_b)] = raw_b

  own_out = out is None
  out_mem = card.alloc_host(64) if own_out else out
  rng_flags = 1 if rng_u01 is not None else 0
  rng_val = int(rng_u01 * (1 << 53)) if rng_u01 is not None else int(seed)

  q = _capture.get()
  capturing = q is not None
  if q is None:
    q = Queue()

  # Note: if logits is pending (inside @bh.jit), patch logits_addr via Param or compiled address!
  payload = pack_sample_args(
    mem.addr, vsize, dtype=dt, face_stride=stride,
    top_k=top_k, temperature=temperature, top_p=top_p, min_p=min_p,
    rep_penalty=rep_penalty, pres_penalty=pres_penalty, freq_penalty=freq_penalty,
    history_addr=hist_mem.addr if hist_mem else 0, history_len=hist_len,
    bias_addr=bias_mem.addr if bias_mem else 0, bias_len=bias_len,
    rng_seed=rng_val, rng_flags=rng_flags, out_addr=out_mem.addr,
  )
  reads = tuple(m for m in (mem, hist_mem, bias_mem) if m is not None)
  q.cpu_call(card, abi.CPU_OP_SAMPLE, payload, res_addr=out_mem, mem_fields=[(0, mem)], reads=reads, writes=(out_mem,),
             timed=timed, name="x280_sample")
  if capturing:
    return out_mem
  q.run(wait=True)
  tok = int(out_mem.host.view(0, 4, fmt="I").mv[0])
  if own_out: out_mem.free()
  if hist_mem is not None: hist_mem.free()
  if bias_mem is not None: bias_mem.free()
  return tok


class X280Sampler:
  """Zero-allocation reusable on-chip X280 sampler for low-latency decode loops (`infserver`)."""
  def __init__(self, card: Card, *, max_history: int = 65536, max_bias: int = 1024):
    self.card = card
    self._out = card.alloc_host(64)
    self._out_mv = self._out.host.view(0, 4, fmt="I").mv
    self._hist = card.alloc_host(max_history * 4)
    self._hist_mv = self._hist.host.view(0, max_history * 4, fmt="I").mv
    self._bias = card.alloc_host(max_bias * 8)
    self._max_history = max_history
    self._max_bias = max_bias
    # Pre-compile a single-packet replayable Queue with patchable SampleArgs payload!
    q = Queue()
    self._payload_patches = [
      (0,  "logits_addr",  "Q", 0, None),
      (8,  "vocab_size",   "I", 0, None),
      (12, "dtype",        "I", 0, None),
      (16, "face_stride",  "I", 0, None),
      (20, "top_k",        "I", 0, None),
      (24, "temperature",  "f", 0, None),
      (28, "top_p",        "f", 0, None),
      (32, "min_p",        "f", 0, None),
      (36, "rep_penalty",  "f", 0, None),
      (40, "pres_penalty", "f", 0, None),
      (44, "freq_penalty", "f", 0, None),
      (56, "history_len",  "I", 0, None),
      (60, "bias_len",     "I", 0, None),
      (72, "rng_seed",     "Q", 0, None),
      (80, "rng_flags",    "I", 0, None),
    ]
    init_payload = pack_sample_args(
      0, 0, history_addr=self._hist.addr, bias_addr=self._bias.addr, out_addr=self._out.addr,
    )
    q.cpu_call(card, abi.CPU_OP_SAMPLE, init_payload, res_addr=self._out,
               patches=self._payload_patches, reads=(self._hist, self._bias), writes=(self._out,),
               timed=True, name="x280_sample")
    self._cg = q.compile()

  def sample_buffer(
    self,
    logits: Any,
    params: Any,
    history: Sequence[int] = (),
    rng: np.random.Generator | None = None,
    *,
    vocab_size: int | None = None,
    rng_u01: float | None = None,
  ) -> int:
    """Sample one token directly from DRAM `logits` Buffer matching `infserver.sampler.sample_token`."""
    mem, inferred_vocab, dt, stride = _infer_logits_spec(logits)
    vsize = inferred_vocab if vocab_size is None else int(vocab_size)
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
      rng_flags, rng_val = 1, int(rng_u01 * (1 << 53))
    elif rng is not None:
      rng_flags, rng_val = 1, int(float(rng.random()) * (1 << 53))
    else:
      rng_flags, rng_val = 0, int(params.seed or 0) & 0xFFFFFFFFFFFFFFFF

    self._cg.run({
      "logits_addr": mem.addr, "vocab_size": vsize, "dtype": dt, "face_stride": stride,
      "top_k": int(params.top_k), "temperature": float(params.temperature),
      "top_p": float(params.top_p), "min_p": float(params.min_p),
      "rep_penalty": float(params.repetition_penalty), "pres_penalty": float(params.presence_penalty),
      "freq_penalty": float(params.frequency_penalty),
      "history_len": hlen, "bias_len": blen, "rng_seed": rng_val, "rng_flags": rng_flags,
    }, wait=True)
    return int(self._out_mv[0])

  def last_us(self) -> float:
    return self._cg.timings_us()[0][1]

  def close(self):
    for m in (self._out, self._hist, self._bias):
      m.free()


def stats(card: Card) -> dict[str, int | float]:
  """Return live X280 CQ/DMA/sampler hardware counters from `card`."""
  return card.x280_stats()


def profile(card: Card, limit: int = 256) -> list[dict[str, int | float]]:
  """Return recent X280 hardware profiler ring events from `card`."""
  return card.x280_profile(limit)
