"""Tests for the inference engine: allocator, store tiers and chat parsing on CPU; restore paths on hardware
(BH_HW=1, with local weights) checked token-for-token against a fresh greedy run."""
import os
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from engine.pool import BlockPool
from engine.store import CHUNK_TOKENS, PAGE, Store, chain_keys, prefix_key


class TestBlockPool(unittest.TestCase):
  def test_random_against_bitmap(self):
    rng, n = random.Random(1), 500
    pool, used, owned = BlockPool(n), np.zeros(n, bool), []
    for _ in range(3000):
      op = rng.random()
      if op < 0.45:
        k = rng.randint(1, 60)
        s = pool.alloc(k)
        if s is None:  # no free run of k blocks may exist
          runs = np.diff(np.flatnonzero(np.diff(np.r_[1, used.astype(int), 1]) != 0))[::2] if not used.all() else []
          self.assertTrue(all(r < k for r in runs))
          continue
        self.assertFalse(used[s:s + k].any())
        used[s:s + k] = True
        owned.append([s, k])
      elif op < 0.6 and owned:
        o = rng.choice(owned)
        extra = rng.randint(1, 20)
        if pool.extend(o[0], o[1], extra):
          self.assertFalse(used[o[0] + o[1]:o[0] + o[1] + extra].any())
          used[o[0] + o[1]:o[0] + o[1] + extra] = True
          o[1] += extra
        else: self.assertTrue(o[0] + o[1] + extra > n or used[o[0] + o[1]:o[0] + o[1] + extra].any())
      elif owned:
        s, k = owned.pop(rng.randrange(len(owned)))
        pool.release(s, k)
        used[s:s + k] = False
      self.assertEqual(pool.free, n - used.sum())
    for s, k in owned: pool.release(s, k)
    self.assertEqual((pool.free, pool.largest, pool.starts), (n, n, [0]))


class TestKeys(unittest.TestCase):
  def test_prefix_keys(self):
    t = np.random.default_rng(0).integers(0, 200000, 5000).astype(np.uint32)
    chain = chain_keys(t)
    self.assertEqual(len(chain), 5000 // CHUNK_TOKENS)
    self.assertEqual(prefix_key(t, 2048), chain[1])
    self.assertEqual(prefix_key(t, 3000, chain), prefix_key(t[:3000], 3000))
    u = t.copy()
    u[10] += 1
    self.assertNotEqual(chain_keys(u)[0], chain[0])
    self.assertNotEqual(prefix_key(t, 3000), prefix_key(t, 3001))
    self.assertEqual(chain_keys(t[:4000])[:3], chain[:3])  # chunks depend only on their own prefix


class _Pinned:
  def __init__(self, n):
    self.nbytes, self.data = n, bytearray(n)
    self.mem, self.addr = memoryview(self.data), 0


class _Dev:
  def pinned(self, n): return _Pinned(n)


class TestStore(unittest.TestCase):
  def test_host_disk_and_index(self):
    with tempfile.TemporaryDirectory() as d:
      d = Path(d)
      st = Store(_Dev(), 4 * PAGE, d, 1 << 30, log=lambda *_: None)
      toks = np.arange(3000, dtype=np.uint32)
      blobs = []
      for i, nbytes in enumerate((PAGE + 100, 5000, PAGE // 2)):
        b = st.new_blob(f"k{i}", nbytes)
        self.assertIsNotNone(b)
        b.holds += 1  # like a resident checkpoint: referenced, so evicted to disk rather than dropped
        for at, n in st.segments(b): st.arena.mem[at:at + n] = bytes([i + 1]) * n
        blobs.append(b)
      # copies split regions across pages, in order
      cps = st.copies(blobs[0], [("buf", 0, PAGE), ("buf", PAGE, 100)], to_host=True)
      self.assertEqual(sum(c[4] for c in cps), PAGE + 100)
      self.assertEqual([c[1] for c in cps], [blobs[0].pages[0] * PAGE, blobs[0].pages[1] * PAGE])
      s = st.add_snapshot(toks[:2500], blobs[:2], blobs[2])
      self.assertEqual(st.lookup(toks, 3000)[0], s)
      self.assertEqual(st.lookup(toks, 2499)[0], None)
      # a new blob needs pages: the LRU referenced blob is written to disk, then dropped from the host
      e = st.new_blob("extra", 2 * PAGE)
      self.assertIsNotNone(e)
      st.poll()
      on_disk = [b for b in blobs if b.path is not None]
      self.assertTrue(on_disk and all(b.pages is None for b in on_disk))
      st._drop(e)
      for b in on_disk:
        while not st.ensure_host(b): st.io.submit(lambda: None).result(); st.poll()
        self.assertTrue(all(st.arena.mem[at:at + n] == bytes([blobs.index(b) + 1]) * n for at, n in st.segments(b)))
      # everything referenced is on disk after a restart
      for b in blobs:
        if b.io is not None: b.io.result(); st.poll()
        if b.path is None: st._write(b).result(); st.poll()
      st.close()
      st2 = Store(_Dev(), 4 * PAGE, d, 1 << 30, log=lambda *_: None)
      s2, n = st2.lookup(toks, 3000)
      self.assertEqual(n, 2500)
      for b in s2.blobs:
        while not st2.ensure_host(b): st2.io.submit(lambda: None).result(); st2.poll()
      self.assertTrue(all(st2.arena.mem[at:at + n] == bytes([3]) * n for at, n in st2.segments(s2.tail)))
      st2.drop_snapshot(s2)  # restarted: nothing holds the blobs but the snapshot, so they go with it
      self.assertEqual(list((d / "blobs").glob("*.bin")), [])
      st2.close()


WEIGHTS_OK = None


def _weights():
  global WEIGHTS_OK
  if WEIGHTS_OK is None:
    from examples.inkling import WEIGHTS
    WEIGHTS_OK = (WEIGHTS / "mixed/head.safetensors").exists()
  return WEIGHTS_OK


class TestChat(unittest.TestCase):
  def test_render_and_parser(self):
    from engine.chat import Parser, render
    text = render([{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}], None, "none")
    self.assertTrue(text.startswith("<|message_system|><|content_text|>be brief<|end_message|>"))
    self.assertIn("Thinking effort level: 0", text)
    if not _weights(): self.skipTest("requires local Inkling weights (tokenizer)")
    from examples.inkling import load_tokenizer
    tok = load_tokenizer()
    s = "Héllo wörld 🎉 — こんにちは\n  x" * 30
    ids = tok.encode(s, add_special_tokens=False).ids
    p = Parser(tok)
    out = [p.feed(t) for t in [200001, 200008, *ids, 200010, 200001, 200004, *ids[:7], 200010]]
    ev = [e for o in out for e in o]
    self.assertEqual("".join(x for k, x in ev if k == "reasoning"), s)
    self.assertEqual("".join(x for k, x in ev if k == "content"), tok.decode(ids[:7]))


@unittest.skipUnless(os.environ.get("BH_HW") == "1", "set BH_HW=1 to run on Blackhole silicon")
class TestEngineHardware(unittest.TestCase):
  def test_restore_paths_match_fresh_decode(self):
    if not _weights(): self.skipTest("requires local Inkling weights")
    import tinybh as bh
    from engine.core import DONE, Engine, Request
    from examples.inkling import EOS, Inkling
    dev = bh.Device(int(os.environ.get("BH_DEVICE", "0")))
    self.addCleanup(dev.close)
    m = Inkling(dev, slots=4, max_ctx=4096, prefill_chunk=256, experts="bfp4", pool_tokens=8192, verbose=False)
    prompt = (np.random.default_rng(3).integers(1000, 150000, 900)).astype(np.uint32)
    N = 12
    # reference: fresh greedy decode at batch 1
    m.kv_base[3] = 0
    t, ref = int(m.prefill(3, prompt.tolist())), []
    for i in range(N):
      ref.append(t)
      if t == EOS: break
      t = int(m.decode([(len(prompt) + i, 3, t)])[0])
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    eng = Engine(m, Store(dev, 1 << 30, Path(tmp.name), 4 << 30, log=lambda *_: None), log=lambda *_: None)

    def run(req, until=None, submit=True):
      if submit: eng.submit(req)
      toks = []
      while req.state != DONE:
        eng.iterate()
        while not req.q.empty():
          ev = req.q.get()
          if ev[0] == "tok": toks.append(ev[1])
        if until and until(req): return toks
      while not req.q.empty():
        ev = req.q.get()
        if ev[0] == "tok": toks.append(ev[1])
      return toks

    fresh = run(Request(prompt, N))
    self.assertEqual(fresh, ref[:len(fresh)])
    again = run(Request(prompt, N))  # the prompt-end checkpoint of the idle resident
    self.assertEqual(eng.stats["hit_checkpoint"], 1)
    self.assertEqual(again, fresh)
    for R in [R for R in eng.residents if R.owner is None]: eng.offload(R)
    host = run(Request(prompt, N))  # from the host snapshot
    self.assertEqual(eng.stats["hit_host"], 1)
    self.assertEqual(host, fresh)
    # context offload of a running request: preempted mid-decode, restored, continues identically
    req = Request(prompt, N)
    first = run(req, until=lambda r: r.ngen >= 5 and r.state == "decode" and r.res.ready)
    eng.preempt(req)  # (requeues it)
    rest = run(req, submit=False)
    self.assertEqual(eng.stats["preemptions"], 1)
    self.assertEqual(first + rest, fresh)

  def test_tp2_restore_paths_match_fresh_decode(self):
    if not _weights(): self.skipTest("requires local Inkling weights")
    import tinybh as bh
    from engine.core import DONE, Engine, Request
    from examples.inkling import EOS
    from examples.inkling_tp import InklingTP
    devs = [bh.Device(0), bh.Device(1)]
    for d in devs: self.addCleanup(d.close)
    m = InklingTP(devs, slots=4, max_ctx=4096, prefill_chunk=256, experts="bfp4", pool_tokens=8192, verbose=False)
    self.addCleanup(m.close)
    prompt = (np.random.default_rng(3).integers(1000, 150000, 900)).astype(np.uint32)
    N = 12
    m.kv_base[3] = 0
    t, ref = int(m.prefill(3, prompt.tolist())), []
    for i in range(N):
      ref.append(t)
      if t == EOS: break
      t = int(m.decode([(len(prompt) + i, 3, t)])[0])
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    store = Store(devs, 1 << 30, Path(tmp.name), 4 << 30, log=lambda *_: None)
    self.addCleanup(store.close)
    eng = Engine(m, store, log=lambda *_: None)

    def run(req, until=None, submit=True):
      if submit: eng.submit(req)
      toks = []
      while req.state != DONE:
        eng.iterate()
        while not req.q.empty():
          ev = req.q.get()
          if ev[0] == "tok": toks.append(ev[1])
        if until and until(req): return toks
      while not req.q.empty():
        ev = req.q.get()
        if ev[0] == "tok": toks.append(ev[1])
      return toks

    fresh = run(Request(prompt, N))
    self.assertEqual(fresh, ref[:len(fresh)])
    again = run(Request(prompt, N))  # prompt-end checkpoint of the idle resident
    self.assertEqual(eng.stats["hit_checkpoint"], 1)
    self.assertEqual(again, fresh)
    for R in [R for R in eng.residents if R.owner is None]: eng.offload(R)
    host = run(Request(prompt, N))  # from shared-pinned host snapshot across both cards
    self.assertEqual(eng.stats["hit_host"], 1)
    self.assertEqual(host, fresh)
    req = Request(prompt, N)
    first = run(req, until=lambda r: r.ngen >= 5 and r.state == "decode" and r.res.ready)
    eng.preempt(req)
    rest = run(req, submit=False)
    self.assertEqual(eng.stats["preemptions"], 1)
    self.assertEqual(first + rest, fresh)


if __name__ == "__main__":
  unittest.main()
