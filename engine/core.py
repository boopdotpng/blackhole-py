"""Continuous-batching Inkling engine on one Blackhole.

One thread owns the device. Every iteration it admits waiting requests, then runs either one batched decode step over
every decoding request (up to 32 rows) or one prefill chunk of one request, sharing time between them.

Device state lives in *residents*: a slot (sliding-window rings + conv histories) plus a run of full-attention KV pool
blocks, holding the state of `tokens`. A resident outlives its request (idle residents are the hottest cache: a turn
that extends one continues with zero copies) until its slot or blocks are needed; then its checkpoints are offloaded
to the host store (and from there to disk). Checkpoints are taken where agents resume from: after the system prompt
and tool declarations (shared by every conversation that uses them) and after each prompt (clients drop the
reasoning they were sent back, so the next turn extends the prompt, not the reply).

Copies run on the DMA queue while kernels run: restores, checkpoints, offloads, forks (device-to-device KV copies)
and relocations only hold back the request they belong to.
"""
from __future__ import annotations

import collections
import queue
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from examples.inkling import EOS, Inkling
from .pool import BlockPool
from .store import CHUNK_BLOCKS, CHUNK_TOKENS, Blob, Snapshot, Store, chain_keys, prefix_key

WAIT, LOAD, PREFILL, DECODE, DONE = "wait", "load", "prefill", "decode", "done"
MIN_SAVE = 128       # don't offload sequences shorter than this (re-prefilling is about as fast)
SYS_CKPT_MIN = 512   # checkpoint the system prompt when it is at least this long
CKPT_GAP = 512       # checkpoint a prompt's end when it is at least this far past the resident's last checkpoint
GROW_BLOCKS = 64     # grow a sequence's pool run by at least 2048 positions at a time
DEDUP_MIN = 1024     # wait for a request that is prefilling a shared prefix at least this much longer than our best hit


def lcp(a: np.ndarray, b: np.ndarray) -> int:
  n = min(len(a), len(b))
  d = np.flatnonzero(a[:n] != b[:n])
  return int(d[0]) if len(d) else n


@dataclass(eq=False)
class Resident:
  slot: int
  base: int
  cap: int                 # pool blocks owned
  buf: np.ndarray          # tokens whose state is held, buf[:n]
  n: int = 0
  ckpts: dict[int, Blob] = field(default_factory=dict)  # n -> tail blob; full-attention KV is this resident's blocks
  owner: "Request | None" = None
  used: float = field(default_factory=time.monotonic)
  pending: list = field(default_factory=list)  # copies to finish before computing on (or recycling) this state

  @property
  def ready(self) -> bool:
    self.pending = [e for e in self.pending if not e.done]
    return not self.pending

  def toks(self) -> np.ndarray: return self.buf[:self.n]


@dataclass(eq=False)
class Request:
  ids: np.ndarray          # prompt tokens
  max_tokens: int
  sys_end: int = 0         # end of the system prompt + tool declarations (a shared checkpoint)
  id: str = ""
  q: queue.SimpleQueue = field(default_factory=queue.SimpleQueue)
  state: str = WAIT
  cancelled: bool = False
  res: Resident | None = None
  fed: list[int] = field(default_factory=list)  # generated tokens whose state is in the cache
  t: int | None = None     # last generated token (to feed next)
  ngen: int = 0
  load: Any = None         # (snapshot, resident) while blobs load from disk
  resume: Snapshot | None = None  # state saved when preempted
  ckpt_at: set = field(default_factory=set)  # extra checkpoints others wait for (shared prefixes)
  n_cached: int = 0
  src: str = "none"
  t_submit: float = field(default_factory=time.monotonic)
  created: int = field(default_factory=lambda: int(time.time()))
  t_first: float = 0.0
  t_admit: float = 0.0

  @property
  def target(self) -> np.ndarray:
    return np.concatenate([self.ids, np.asarray(self.fed, np.uint32)]) if self.fed else self.ids


class Engine:
  def __init__(self, m: Inkling, store: Store, *, prefill_share: float = 0.5, max_batch: int = 32, log=print):
    self.m, self.store, self.dev, self.log = m, store, m.dev, log
    self.devs = tuple(m.devs) if hasattr(m, "devs") else (m.dev,)
    self.prefill_share, self.max_batch = prefill_share, min(max_batch, 32, m.slots)
    self.pool = BlockPool(m.pool_blocks)
    self.free_slots = list(range(m.slots - 1, -1, -1))
    self.residents: list[Resident] = []
    self.waiting: collections.deque[Request] = collections.deque()
    self.active: list[Request] = []
    self.inbox: queue.Queue = queue.Queue()
    self.fence = None   # latest copy that reads recycled slots/blocks: their next user waits for it
    self.t_prefill = self.t_decode = 0.0
    self.win = collections.Counter()  # device-busy and busy-wall seconds, rows and tokens since the last report
    self.t_report = self.t_loop = time.monotonic()
    self.tail_bytes: dict[int, int] = {}
    self.releases: list[_Release] = []  # blobs in use by copies in flight
    self.stats = collections.Counter()
    self.running, self.thread = True, threading.Thread(target=self.run, name="engine", daemon=True)

  # ---- API (any thread) ----

  def start(self): self.thread.start()

  def submit(self, req: Request): self.inbox.put(req)

  def cancel(self, req: Request):
    req.cancelled = True
    self.inbox.put(None)

  def stop(self):
    self.running = False
    self.inbox.put(None)
    self.thread.join()

  def snapshot_stats(self) -> dict:
    return {"waiting": len(self.waiting), "active": len(self.active),
            "decoding": sum(r.state == DECODE for r in self.active),
            "residents": len(self.residents), "idle_residents": sum(r.owner is None for r in self.residents),
            "free_slots": len(self.free_slots), "pool_blocks": self.pool.n, "pool_free_blocks": self.pool.free,
            "host_cache_bytes": self.store.host_used, "host_cache_capacity": self.store.npages * (2 << 20),
            "disk_cache_bytes": self.store.disk_used, "snapshots": len(self.store.snaps),
            "device_utilization": getattr(self, "last_device", None),
            **{k: v for k, v in self.stats.items()}, **{f"store_{k}": v for k, v in self.store.stats.items()}}

  def _sync_all(self, timeout: float):
    for d in self.devs: d.synchronize(timeout)

  def _copies(self, copies: list):
    if len(self.devs) == 1:
      return self.dev.copies(copies, after=self.dev.last_event())
    by_dev: dict[Any, list] = {d: [] for d in self.devs}
    for c in copies:
      dst, _, src, _, _ = c
      d = getattr(dst, "device", None) or getattr(src, "device", None) or self.dev
      by_dev[d].append(c)
    evs = [d.copies(cs, after=d.last_event()) for d, cs in by_dev.items() if cs]
    if not evs: return self.dev.copies([], after=self.dev.last_event())
    if len(evs) == 1: return evs[0]
    import tinybh as bh
    return bh.MultiCopyEvent(evs)

  # ---- loop ----

  def run(self):
    while self.running:
      try: self.iterate()
      except Exception as ex:  # never leave clients hanging: fail what was in flight and keep serving
        self.log(f"engine error: {ex!r}\n{traceback.format_exc()}")
        for r in list(self.active): self.finish(r, "error", str(ex))
        self._sync_all(60)
    try: self.persist()
    except Exception as ex: self.log(f"persisting the KV cache failed: {ex!r}")

  def persist(self):
    """At shutdown: offload every resident and write every snapshot to disk, so the next run starts warm."""
    for r in list(self.active) + list(self.waiting): self.finish(r, "cancelled")
    self.waiting.clear()
    t0 = time.monotonic()
    for R in list(self.residents): self.offload(R)
    self._sync_all(120)
    n = self.store.flush()
    if n: self.log(f"kv: saved {len(self.store.snaps)} snapshots ({n / 2**30:.1f} GiB written) in {time.monotonic() - t0:.1f}s")

  def busy(self) -> bool: return bool(self.active or self.waiting)

  def iterate(self):
    block = not self.busy()
    while True:
      try: item = self.inbox.get(block=block, timeout=None if block else 0)
      except queue.Empty: break
      if block: self.t_loop = time.monotonic()
      block = False
      if item is not None:
        item.t_submit = time.monotonic()
        self.waiting.append(item)
    if not self.running: return
    self.store.poll()
    for r in [r for r in self.waiting if r.cancelled]:
      self.waiting.remove(r)
      self.emit_done(r, "cancelled")
    for r in [r for r in self.active if r.cancelled]: self.finish(r, "cancelled")
    self.admit()
    for r in [r for r in self.active if r.state == LOAD]: self.advance_load(r)

    self.releases = [x for x in self.releases if not x.done]
    dec = [r for r in self.active if r.state == DECODE and r.res.ready]
    pre = [r for r in self.active if r.state == PREFILL and r.res.ready]
    contended = bool(dec and pre)
    do_pre = self.t_prefill * (1 - self.prefill_share) <= self.t_decode * self.prefill_share if contended else bool(pre)
    t0, w0 = time.monotonic(), self.m.t_wait
    if do_pre: self.prefill_unit(min(pre, key=lambda r: r.t_admit))
    elif dec: self.decode(dec)
    self.win["wait"] += self.m.t_wait - w0
    if contended:  # share time only while both kinds of work wait, and never build up more than ~1 chunk of debt
      if do_pre: self.t_prefill += time.monotonic() - t0
      else: self.t_decode += time.monotonic() - t0
      d = self.t_prefill - self.t_decode
      if abs(d) > 0.5: self.t_prefill = self.t_decode + 0.5 * np.sign(d)
    elif self.busy(): time.sleep(2e-4)  # waiting on copies or disk
    now = time.monotonic()
    if self.busy() or do_pre or dec: self.win["wall"] += now - self.t_loop  # loop to loop: includes host work
    self.t_loop = now
    self.report()

  def report(self, every: float = 10.0):
    now = time.monotonic()
    if now - self.t_report < every: return
    w, dt = self.win, now - self.t_report
    self.t_report, self.win = now, collections.Counter()
    if not w["wall"]: return
    self.stats["device_busy_s"] += w["device"]
    self.last_util = w["device"] / w["wall"]
    self.last_device = w["wait"] / w["wall"]
    self.log(f"device {100 * w['wait'] / w['wall']:.0f}% busy over {w['wall']:.1f}s (steps {100 * w['device'] / w['wall']:.0f}%) | decode {w['gen'] / dt:.0f} tok/s, "
             f"batch {w['rows'] / max(w['steps'], 1):.1f} ({1000 * w['dec_s'] / max(w['steps'], 1):.0f} ms/step) | "
             f"prefill {w['pre'] / dt:.0f} tok/s | active {len(self.active)}, waiting {len(self.waiting)}, "
             f"pool {100 * (1 - self.pool.free / self.pool.n):.0f}% used")

  # ---- resources ----

  def _evict_one(self, protect) -> bool:
    idle = [R for R in self.residents if R.owner is None and R not in protect]
    if not idle: return False
    self.offload(min(idle, key=lambda R: R.used))
    return True

  def get_slot(self, protect=()) -> int | None:
    while not self.free_slots:
      if not self._evict_one(protect): return None
    return self.free_slots.pop()

  def get_blocks(self, n: int, protect=()) -> int | None:
    if n > self.pool.n: return None
    while (base := self.pool.alloc(n)) is None:
      if not self._evict_one(protect): return None
    return base

  def new_resident(self, slot: int, base: int, cap: int) -> Resident:
    R = Resident(slot, base, cap, np.zeros(self.m.max_ctx, np.uint32))
    self.m.kv_base[slot] = base
    self.residents.append(R)
    return R

  def free_resident(self, R: Resident, ev=None):
    self.residents.remove(R)
    for b in R.ckpts.values(): self.store.release(b)
    R.ckpts.clear()
    self.free_slots.append(R.slot)
    self.pool.release(R.base, R.cap)
    if ev is not None: self.fence = ev

  def cap_for(self, tokens: int) -> int:
    nb = -(-tokens // 32)
    return min(self.m.max_ctx // 32, max(nb, -(-nb // 32) * 32))

  def tail_size(self, n: int) -> int:
    blocks = -(-n // 32) - max(0, (n - 1024) // 32)  # ring blocks a length-n tail holds; the rest is fixed size
    if blocks not in self.tail_bytes: self.tail_bytes[blocks] = sum(r[2] for r in self.m.tail_regions(0, n))
    return self.tail_bytes[blocks]

  def fenced(self, R: Resident):
    """R just got recycled slots/blocks: wait for copies still reading their old contents."""
    if self.fence is not None and not self.fence.done: R.pending.append(self.fence)

  # ---- admission ----

  def admit(self):
    for r in list(self.waiting):
      if len(self.active) >= self.m.slots: return
      ok = self.plan(r)
      if ok is None: continue    # deferred: another request is prefilling its prefix
      if not ok: return          # FCFS: wait until resources free up
      self.waiting.remove(r)
      r.t_admit = time.monotonic()
      if r.state != DONE: self.active.append(r)  # (an identical prompt may finish on its known next token)

  def plan(self, req: Request) -> bool | None:
    """Find the longest cached prefix of the request's tokens and start restoring it (or start fresh).
    False: no resources yet; None: deferred until a request prefilling the same prefix checkpoints it."""
    target = req.target
    L = len(target)
    limit = L if req.t is not None else L - 1   # need at least one token to run unless resuming a decode
    best, bn, rank = None, 0, 9
    for R in self.residents:
      cands = [(R.n, None)] if R.owner is None else []
      cands += [(n, b) for n, b in R.ckpts.items()]
      for n, blob in cands:  # a checkpoint that knows its next token can serve an identical prompt
        if n < bn or n == 0 or (n > limit and not (n == L and blob is not None and blob.next is not None)): continue
        k = (0 if blob is None else 1 if R.owner is None else 2)
        if (n > bn or k < rank) and np.array_equal(R.buf[:n], target[:n]): best, bn, rank = (R, blob), n, k
    snap, sn = self.store.lookup(target, limit)
    if sn > bn or (sn and req.resume is snap): best, bn, rank = snap, sn, 3
    for a in self.active:  # someone is prefilling a longer shared prefix: have it checkpoint there and wait
      if a.state not in (PREFILL, LOAD) or a.res is None: continue
      c = min(lcp(a.target, target), limit)
      if c - bn >= DEDUP_MIN and (a.state == LOAD or a.res.n < c):
        a.ckpt_at.add(c)
        self.stats["deferred"] += 1
        return None
    need = self.cap_for(L + min(req.max_tokens - req.ngen, 2048))
    if rank in (0, 1):  # adopt an idle resident
      R, blob = best
      if R.cap < need and self.pool.extend(R.base, R.cap, need - R.cap):  # else grown (relocated) when it fills up
        R.cap = need
        self.fenced(R)
      R.owner, req.res, R.used = req, R, time.monotonic()
      if blob is not None:
        R.n = bn
        for n in [n for n in R.ckpts if n > bn]: self.store.release(R.ckpts.pop(n))
        self._copy_in([(blob, self.m.tail_regions(R.slot, bn))], R)
      self.stats["hit_resident" if blob is None else "hit_checkpoint"] += 1
      req.src = "resident" if blob is None else "checkpoint"
    else:
      slot = self.get_slot()
      if slot is None: return False
      base = self.get_blocks(need)
      if base is None:
        self.free_slots.append(slot)
        return False
      R = self.new_resident(slot, base, need)
      R.owner, req.res = req, R
      self.fenced(R)
      if rank == 2:  # fork an active resident's checkpoint: device-to-device KV + host tail
        src, blob = best
        nb = -(-bn // 32)
        d2d = [(d[0], d[1], s[0], s[1], s[2]) for d, s in zip(self.m.full_regions(base, 0, nb), self.m.full_regions(src.base, 0, nb))]
        R.buf[:bn], R.n = src.buf[:bn], bn
        for n, b in src.ckpts.items():
          if n <= bn: b.holds += 1; R.ckpts[n] = b
        self._copy_in([(blob, self.m.tail_regions(slot, bn))], R, extra=d2d)
        self.stats["hit_fork"] += 1
        req.src = "fork"
      elif rank == 3:
        req.load = (best, R)
        req.state = LOAD
        req.src = "disk" if any(b.pages is None for b in best.blobs) else "host"
        self.stats[f"hit_{req.src}"] += 1
        req.n_cached = bn
        self._known_next(req, best, bn, L)
        if req.state == DECODE: req.state = LOAD
        return True
      else:
        self.stats["miss"] += 1
    req.n_cached = req.res.n
    req.state = DECODE if (req.t is not None and req.res.n == L) else PREFILL
    self._known_next(req, best, bn, L)
    return True

  def _known_next(self, req: Request, best, bn: int, L: int):
    """Restored a whole prompt whose next token is known: emit it, no prefill at all."""
    if bn != L or req.t is not None: return
    tail = best.tail if isinstance(best, Snapshot) else best[1]
    req.state = DECODE
    req.t_first = time.monotonic()
    self.produce(req, int(tail.next))

  def _copy_in(self, items, R: Resident, extra=()):
    copies = list(extra)
    for blob, regions in items:
      copies += self.store.copies(blob, regions, to_host=False)
      blob.users += 1
    ev = self._copies(copies)
    R.pending.append(ev)
    self.releases.append(_Release(ev, [b for b, _ in items]))
    self.stats["restored_bytes"] += sum(c[4] for c in copies)

  def advance_load(self, req: Request):
    snap, R = req.load
    protect = set(snap.blobs)
    states = [self.store.ensure_host(b, protect) for b in snap.blobs]
    if any(s is None for s in states) or snap.key not in self.store.snaps:  # gone: start over from what's on device
      self.store.drop_snapshot(snap)
      req.load, req.state = None, PREFILL
      req.n_cached, req.src = 0, "none"
      self.stats["load_failed"] += 1
      return
    if not all(states): return
    n, nb = snap.n, -(-snap.n // 32)
    items = [(b, self.m.full_regions(R.base, i * CHUNK_BLOCKS, min((i + 1) * CHUNK_BLOCKS, nb))) for i, b in enumerate(snap.chunks)]
    items.append((snap.tail, self.m.tail_regions(R.slot, n)))
    self._copy_in(items, R)
    R.buf[:n], R.n = snap.tokens, n
    snap.used = time.monotonic()
    if snap.pinned: self.store.unpin(snap)
    req.load = None
    if req.state != DONE: req.state = DECODE if (req.t is not None and n == len(req.target)) else PREFILL

  # ---- checkpoints, offload, growth ----

  def checkpoint(self, req: Request, R: Resident):
    """Capture the tail state at R.n on the host (the full-attention KV stays in R's blocks)."""
    n = R.n
    if n in R.ckpts: return
    key = prefix_key(R.toks(), n).hex() + "t"
    blob = self.store.get(key)
    if blob is None:
      blob = self.store.new_blob(key, self.tail_size(n))
      if blob is None: return
      blob.ready = self._copies(self.store.copies(blob, self.m.tail_regions(R.slot, n), to_host=True))
      R.pending.append(blob.ready)  # decoding overwrites the ring: wait until it is captured
      self.stats["checkpoints"] += 1
    blob.holds += 1
    blob.used = time.monotonic()
    R.ckpts[n] = blob

  def save(self, R: Resident, points: list[int], *, pinned_end=False) -> tuple[Any, Snapshot | None]:
    """Copy R's state at `points` to the host as snapshots (dedup'd chunk by chunk). Returns (copy event, end snap)."""
    toks, store, m = R.toks(), self.store, self.m
    chain = chain_keys(toks)
    copies, new, end_snap = [], [], None
    protect: set[Blob] = set(R.ckpts.values())
    def blob_for(key: str, nbytes: int, regions) -> Blob | None:
      b = store.get(key)
      if b is not None:
        protect.add(b)
        return b
      b = store.new_blob(key, nbytes, protect)
      if b is None: return None
      protect.add(b)
      copies.extend(store.copies(b, regions, to_host=True))
      new.append(b)
      return b
    for p in sorted(set(points)):
      chunks = []
      for i in range(p // CHUNK_TOKENS):
        b = blob_for(chain[i].hex(), CHUNK_BLOCKS * m.BLOCK_BYTES * 2 * len(m.full_keys),
                     m.full_regions(R.base, i * CHUNK_BLOCKS, (i + 1) * CHUNK_BLOCKS))
        if b is None: break
        chunks.append(b)
      else:
        if p % CHUNK_TOKENS:
          b0, b1 = (p // CHUNK_TOKENS) * CHUNK_BLOCKS, -(-p // 32)
          b = blob_for(prefix_key(toks, p, chain).hex() + "p", (b1 - b0) * m.BLOCK_BYTES * 2 * len(m.full_keys),
                       m.full_regions(R.base, b0, b1))
          if b is None: continue
          chunks.append(b)
        tail = R.ckpts.get(p) or blob_for(prefix_key(toks, p, chain).hex() + "t", self.tail_size(p), m.tail_regions(R.slot, p))
        if tail is None: continue
        s = store.add_snapshot(toks[:p], chunks, tail, pinned=pinned_end and p == R.n)
        if p == R.n: end_snap = s
    ev = self._copies(copies) if copies else None
    for b in new: b.ready = ev
    if copies: self.stats["offload_bytes"] += sum(c[4] for c in copies)
    return ev, end_snap

  def offload(self, R: Resident):
    """Evict an idle resident: its checkpoints and end state go to the host store; slot and blocks are freed."""
    points = [p for p in [*R.ckpts, R.n] if p >= MIN_SAVE]
    ev = None
    if points: ev, _ = self.save(R, points)
    self.free_resident(R, ev)
    self.stats["evictions"] += 1

  def preempt(self, victim: Request):
    """Context offload of a running request: save its whole state, free its device resources, requeue it first."""
    R = victim.res
    ev, snap = self.save(R, [*R.ckpts, R.n], pinned_end=True)
    victim.resume = snap
    victim.res, R.owner = None, None
    self.free_resident(R, ev)
    victim.state = WAIT
    self.active.remove(victim)
    self.waiting.appendleft(victim)
    self.stats["preemptions"] += 1
    self.log(f"[{victim.id}] preempted at {R.n} tokens (offloaded to host)")

  def ensure_cap(self, req: Request, upto: int) -> bool | None:
    """Make req's resident own pool blocks for positions < upto. False: not yet (moving, or making room);
    None: impossible (the pool can't hold it even with everything else offloaded)."""
    R = req.res
    need = -(-upto // 32)
    if need <= R.cap: return True
    new_cap = min(self.m.max_ctx // 32, max(need, R.cap + max(R.cap // 2, GROW_BLOCKS)))
    if self.pool.extend(R.base, R.cap, new_cap - R.cap):
      R.cap = new_cap
      self.fenced(R)
      return R.ready
    if self.pool.extend(R.base, R.cap, need - R.cap):
      R.cap = need
      self.fenced(R)
      return R.ready
    got, base = new_cap, self.pool.alloc(new_cap)
    if base is None: got, base = need, self.get_blocks(need, protect={R})
    if base is None:
      victims = [a for a in self.active if a is not req and a.res is not None and a.state in (DECODE, PREFILL)]
      if victims: self.preempt(max(victims, key=lambda a: a.t_admit))
      elif self.pool.free + R.cap >= need: self.preempt(req)  # fragmented around itself: compact through the host
      else: return None
      return False
    nb = -(-R.n // 32)
    d2d = [(d[0], d[1], s[0], s[1], s[2]) for d, s in zip(self.m.full_regions(base, 0, nb), self.m.full_regions(R.base, 0, nb))]
    ev = self._copies(d2d)
    self.pool.release(R.base, R.cap)
    self.fence = ev
    R.base, R.cap = base, got
    self.m.kv_base[R.slot] = base
    R.pending.append(ev)
    self.stats["relocations"] += 1
    return False

  # ---- compute ----

  def prefill_unit(self, req: Request):
    m, R = self.m, req.res
    target = req.target
    L, pos = len(target), R.n
    stops = [p for p in req.ckpt_at if pos < p < L]
    if SYS_CKPT_MIN <= req.sys_end < L and pos < req.sys_end and req.sys_end not in R.ckpts: stops.append(req.sys_end)
    stop = min(stops, default=L)
    k = min(32 - pos % 32 if pos % 32 else m.prefill_chunk, stop - pos)
    if not (ok := self.ensure_cap(req, pos + k)):
      if ok is None: self.finish(req, "length", "context does not fit in the KV pool")
      return
    t0 = time.monotonic()
    chunk = target[pos:pos + k]
    self.win["pre"] += k
    if pos % 32:
      tok = m.forward([(pos + i, R.slot, int(t)) for i, t in enumerate(chunk)], prompt=True)[-1]
    else:
      tok = m.forward_prefill(R.slot, pos, chunk.tolist(), with_head=pos + k == L)
    R.buf[pos:pos + k] = chunk
    R.n += k
    self.win["device"] += time.monotonic() - t0
    self.stats["prefill_tokens"] += k
    if R.n < L and (R.n == req.sys_end or R.n in req.ckpt_at):
      self.checkpoint(req, R)
      req.ckpt_at.discard(R.n)
    if R.n < L: return
    if req.t is not None:  # resumed after preemption without its snapshot: state is rebuilt, keep decoding
      req.state = DECODE
      return
    if R.n in req.ckpt_at or R.n - max((n for n in R.ckpts if n <= R.n), default=0) >= CKPT_GAP:
      self.checkpoint(req, R)
    if R.n in R.ckpts: R.ckpts[R.n].next = int(tok)
    req.ckpt_at.clear()
    req.state = DECODE
    req.t_first = time.monotonic()
    self.produce(req, int(tok))

  def decode(self, reqs: list[Request]):
    reqs = sorted(reqs, key=lambda r: r.res.used)[:self.max_batch]
    for r in reqs:  # growing may preempt other requests: build the batch only after every decision
      if r.state == DECODE and r.res is not None and self.ensure_cap(r, r.res.n + 1) is None:
        self.finish(r, "length", "context does not fit in the KV pool")
    batch = [r for r in reqs if r.state == DECODE and r.res is not None and r.res.ready and r.res.n < r.res.cap * 32]
    rows = [(r.res.n, r.res.slot, r.t) for r in batch]
    if not rows: return
    t0 = time.monotonic()
    out = self.m.decode(rows)
    dt = time.monotonic() - t0
    self.win["device"] += dt
    self.win["dec_s"] += dt
    self.win["steps"] += 1
    self.win["rows"] += len(rows)
    self.win["gen"] += len(rows)
    self.stats["decode_steps"] += 1
    self.stats["decode_rows"] += len(rows)
    now = time.monotonic()
    for r, t in zip(batch, out):
      R = r.res
      R.buf[R.n] = r.t
      R.n += 1
      R.used = now
      r.fed.append(r.t)
      self.produce(r, int(t))

  def produce(self, req: Request, t: int):
    req.ngen += 1
    self.stats["generated_tokens"] += 1
    if t == EOS: return self.finish(req, "stop")
    req.t = t
    req.q.put(("tok", t))
    if req.ngen >= req.max_tokens or req.res.n + 1 >= self.m.max_ctx: self.finish(req, "length")

  def finish(self, req: Request, reason: str, detail: str = ""):
    if req in self.active: self.active.remove(req)
    R = req.res
    if R is not None:
      R.owner, R.used = None, time.monotonic()
      req.res = None
      if reason == "error":  # its device state may be garbage
        self.free_resident(R)
    if req.load is not None and req.load[1] in self.residents: self.free_resident(req.load[1])
    if req.resume is not None and req.resume.pinned: self.store.unpin(req.resume)
    req.state = DONE
    self.emit_done(req, reason, detail)

  def emit_done(self, req: Request, reason: str, detail: str = ""):
    req.state = DONE
    req.q.put(("done", reason, detail))


class _Release:
  """A pending item that releases blobs used by a copy once it is done."""
  def __init__(self, ev, blobs): self.ev, self.blobs, self.released = ev, blobs, False

  @property
  def done(self) -> bool:
    if self.released: return True
    if not self.ev.done: return False
    for b in self.blobs: b.users -= 1
    self.released = True
    return True
