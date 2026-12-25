"""End-to-end tests for infserver (sampler, templates, 3-tier RAM/SSD cache, engine, HTTP/SSE, offline kernels)."""
from __future__ import annotations
import asyncio, json, tempfile, unittest
from pathlib import Path
import numpy as np
from infserver.backend import SamplingParams, StateBlob
from infserver.backends.mock import MockBackend
from infserver.engine import Engine
from infserver.kvcache import TieredStateCache
from infserver.sampler import sample_token
from infserver.server import OpenAIServer
from infserver.templates import (InklingStreamParser, QwenStreamParser, format_inkling_chat, format_qwen38_chat)


class TestSampler(unittest.TestCase):
  def test_greedy_and_penalties(self):
    logits = np.array([1.0, 5.0, 4.5, -2.0], dtype=np.float32)
    self.assertEqual(sample_token(logits, SamplingParams(temperature=0.0)), 1)
    # Repetition penalty pushes token 1 (5.0 / 2.0 = 2.5) below token 2 (4.5)
    self.assertEqual(sample_token(logits, SamplingParams(temperature=0.0, repetition_penalty=2.0), history=[1]), 2)
    # Frequency penalty pushes token 1 (5.0 - 2*0.5 = 4.0) below token 2 (4.5)
    self.assertEqual(sample_token(logits, SamplingParams(temperature=0.0, frequency_penalty=0.5), history=[1, 1]), 2)

  def test_seeded_top_k_top_p_min_p(self):
    logits = np.array([0.0, 3.0, 2.9, -5.0, -5.0], dtype=np.float32)
    p = SamplingParams(temperature=0.8, top_k=2, top_p=0.95, min_p=0.1, seed=42)
    t1 = sample_token(logits, p, rng=np.random.default_rng(42))
    t2 = sample_token(logits, p, rng=np.random.default_rng(42))
    self.assertEqual(t1, t2)
    self.assertIn(t1, (1, 2))


class TestTemplatesAndParsers(unittest.TestCase):
  def test_qwen_template_and_stream_parser(self):
    prompt = format_qwen38_chat(
      [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}],
      enable_thinking=True,
      reasoning_effort="low",
    )
    self.assertIn("<|im_start|>system\n", prompt)
    self.assertIn("Be brief.", prompt)
    self.assertTrue(prompt.endswith("<|im_start|>assistant\n<think>\n"))

    # Feed character-by-character to stress tag boundary buffering
    raw = "Let me think.</think>\n\nSure!\n<tool_call>\n<function=add>\n<parameter=a>\n2\n</parameter>\n<parameter=b>\n3\n</parameter>\n</function>\n</tool_call>"
    parser = QwenStreamParser(enable_thinking=True)
    content, reasoning = [], []
    for ch in raw:
      c, r = parser.feed(ch)
      content.append(c)
      reasoning.append(r)
    c, r, calls = parser.finish()
    content.append(c)
    reasoning.append(r)
    self.assertEqual("".join(reasoning), "Let me think.")
    self.assertEqual("".join(content).strip(), "Sure!")
    self.assertIsNotNone(calls)
    self.assertEqual(calls[0]["function"]["name"], "add")
    self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"a": 2, "b": 3})

  def test_inkling_template_and_stream_parser(self):
    prompt = format_inkling_chat([{"role": "user", "content": "2+2?"}], reasoning_effort="low")
    self.assertIn("<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>", prompt)
    self.assertIn("<|message_user|><|content_text|>2+2?<|end_message|>", prompt)

    raw = (
      "<|message_model|><|content_thinking|>Easy.<|end_message|>"
      "<|message_model|><|content_text|>4<|end_message|>"
      '<|message_model|>calc<|content_invoke_tool_json|>{"name":"calc","args":{"x":4}}<|end_message|>'
      "<|content_model_end_sampling|>"
    )
    parser = InklingStreamParser()
    content, reasoning = [], []
    for i in range(0, len(raw), 3):
      c, r = parser.feed(raw[i:i + 3])
      content.append(c)
      reasoning.append(r)
    c, r, calls = parser.finish()
    content.append(c)
    reasoning.append(r)
    self.assertEqual("".join(reasoning), "Easy.")
    self.assertEqual("".join(content), "4")
    self.assertIsNotNone(calls)
    self.assertEqual(calls[0]["function"]["name"], "calc")
    self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"x": 4})


class TestTieredStateCache(unittest.TestCase):
  def test_ram_lru_ssd_spill_and_restart_persistence(self):
    with tempfile.TemporaryDirectory() as td:
      # RAM holds only 1 entry (100B), SSD holds 2 entries (250B)
      cache = TieredStateCache("test:v1", ram_bytes=120, ssd_dir=td, ssd_bytes=250)
      toks1 = list(range(1, 33))
      toks2 = list(range(1, 49))
      toks3 = list(range(100, 132))
      b1 = StateBlob("test:v1", 32, (b"A" * 50, b"B" * 50))
      b2 = StateBlob("test:v1", 48, (b"C" * 50, b"D" * 50))
      b3 = StateBlob("test:v1", 32, (b"E" * 50, b"F" * 50))

      cache.put(toks1, b1)
      cache.put(toks2, b2)  # evicts b1 to SSD
      self.assertEqual(cache.evictions_to_ssd, 1)

      # Longest prefix of toks2 + [999] hits b2 in RAM
      hit = cache.lookup_longest(toks2 + [999])
      self.assertIsNotNone(hit)
      self.assertEqual(hit[0], "ram")
      self.assertEqual(hit[1].n_tokens, 48)

      # Prefix matching toks1 + [777] hits b1 on SSD (and promotes to RAM, spilling b2 to SSD)
      hit1 = cache.lookup_longest(toks1 + [777])
      self.assertIsNotNone(hit1)
      self.assertEqual(hit1[0], "ssd")
      self.assertEqual(hit1[1].rank_blobs, b1.rank_blobs)

      cache.put(toks3, b3)  # spills b1 to SSD -> b1 & b2 on SSD, b3 in RAM

      # Simulate server restart on the same ssd_dir
      cache2 = TieredStateCache("test:v1", ram_bytes=1024, ssd_dir=td, ssd_bytes=250)
      hit_after_restart = cache2.lookup_longest(toks2 + [999])
      self.assertIsNotNone(hit_after_restart)
      self.assertEqual(hit_after_restart[0], "ssd")
      self.assertEqual(hit_after_restart[1].rank_blobs, b2.rank_blobs)


class TestEngineAndHTTPServer(unittest.IsolatedAsyncioTestCase):
  async def _http_call(self, port: int, method: str, path: str, body: dict | None = None,
                       headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    raw = json.dumps(body).encode("utf-8") if body is not None else b""
    hdrs = {"Host": "127.0.0.1", "Connection": "close"}
    if body is not None:
      hdrs["Content-Type"] = "application/json"
      hdrs["Content-Length"] = str(len(raw))
    if headers: hdrs.update(headers)
    req = f"{method} {path} HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in hdrs.items()) + "\r\n"
    writer.write(req.encode("ascii") + raw)
    await writer.drain()

    status_line = (await reader.readline()).decode("latin-1").strip()
    status = int(status_line.split(" ")[1])
    resp_hdrs: dict[str, str] = {}
    while True:
      hl = await reader.readline()
      if not hl or hl in (b"\r\n", b"\n"): break
      k, _, v = hl.decode("latin-1").partition(":")
      resp_hdrs[k.strip().lower()] = v.strip()

    if "chunked" in resp_hdrs.get("transfer-encoding", "").lower():
      out = bytearray()
      while True:
        sz_l = await reader.readline()
        if not sz_l: break
        sz = int(sz_l.split(b";", 1)[0].strip(), 16)
        if sz == 0:
          await reader.readline()
          break
        out += await reader.readexactly(sz)
        await reader.readexactly(2)
      payload = bytes(out)
    else:
      payload = await reader.read()

    writer.close()
    await writer.wait_closed()
    return status, resp_hdrs, payload

  async def test_batching_prefix_cache_and_openai_endpoints(self):
    with tempfile.TemporaryDirectory() as td:
      backend = MockBackend(slots=2, reply_text="thinking...</think>\n\nHello world!")
      engine = Engine(backend, ram_cache_gb=0.01, ssd_cache_dir=td, ssd_cache_gb=0.05, min_cache_tokens=32)
      server = OpenAIServer(engine, host="127.0.0.1", port=0)
      _, port = await server.start()
      try:
        # 1. Health & Models
        st, _, data = await self._http_call(port, "GET", "/health")
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(data)["model"], "mock-bh")

        st, _, data = await self._http_call(port, "GET", "/v1/models")
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(data)["data"][0]["id"], "mock-bh")

        # 2. Non-streaming chat completion (creates prefix cache checkpoint)
        sys_msg = "You are a helpful Blackhole assistant. " * 4
        st, _, data = await self._http_call(port, "POST", "/v1/chat/completions", {
          "model": "mock-bh",
          "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": "Turn 1?"}],
          "max_tokens": 64,
        })
        self.assertEqual(st, 200)
        obj = json.loads(data)
        self.assertEqual(obj["choices"][0]["message"]["reasoning_content"], "thinking...")
        self.assertEqual(obj["choices"][0]["message"]["content"], "Hello world!")
        self.assertEqual(obj["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

        # 3. Follow-up turn extending Turn 1 -> MUST hit Tier-0 DRAM or RAM cache (cached_tokens > 0)!
        st, _, data = await self._http_call(port, "POST", "/v1/chat/completions", {
          "model": "mock-bh",
          "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": "Turn 1?"},
            {"role": "assistant", "reasoning_content": "thinking...", "content": "Hello world!"},
            {"role": "user", "content": "Turn 2?"},
          ],
          "max_tokens": 64,
          "stream": True,
          "stream_options": {"include_usage": True},
        })
        self.assertEqual(st, 200)
        events = [l[6:] for l in data.decode("utf-8").splitlines() if l.startswith("data: ")]
        self.assertEqual(events[-1], "[DONE]")
        parsed = [json.loads(e) for e in events[:-1]]
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in parsed)
        reason = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in parsed)
        self.assertEqual(reason, "thinking...")
        self.assertEqual(text, "Hello world!")
        final_usage = parsed[-1]["usage"]
        self.assertGreater(final_usage["prompt_tokens_details"]["cached_tokens"], 64)

        # 4. Concurrent batched completions (4 simultaneous requests on 2 slots + stop string)
        async def run_one(i: int):
          return await self._http_call(port, "POST", "/v1/completions", {
            "model": "mock-bh",
            "prompt": f"Shared prefix {'x' * 80} req {i}: ",
            "max_tokens": 64,
            "stop": ["world"],
          })

        results = await asyncio.gather(*(run_one(i) for i in range(4)))
        for st, _, data in results:
          self.assertEqual(st, 200)
          out = json.loads(data)["choices"][0]
          self.assertEqual(out["finish_reason"], "stop")
          self.assertTrue(out["text"].endswith("Hello "))

        # 5. Metrics endpoint reflects hits & traffic
        st, _, data = await self._http_call(port, "GET", "/metrics")
        self.assertEqual(st, 200)
        metrics = json.loads(data)
        self.assertGreaterEqual(metrics["total_requests"], 6)
        self.assertGreater(metrics["total_cached_tokens"], 0)
      finally:
        await server.stop()
        engine.close()


class TestOfflineKernelCompile(unittest.TestCase):
  def test_qwen38_backend_offline_compile(self):
    from infserver.backends.qwen38 import Qwen38Backend
    weights_dir = Path(__file__).resolve().parents[2] / "weights/qwen3.8-27b/mixed_bfp4mlp_bfp8down_bfp8attn"
    if not weights_dir.exists():
      self.skipTest("Qwen 3.8 weights metadata not present")
    be = Qwen38Backend(tp=2, slots=4, max_ctx=2048, prefill_buckets=(64, 256), layers=[0, 3], offline=True)
    # Check every server-side graph compiled cleanly to Blackhole Program binaries
    for name, g in (
      ("pre_64", be._pre_runs[64]),
      ("dec_body", be._dec_body),
      ("dec_argmax", be._dec_argmax),
      ("dec_logits", be._dec_logits),
      ("head_logits", be._head_logits),
      ("clear_slot", be._clear_slot_run),
      ("extract_conv", be._extract_conv_run),
      ("insert_conv", be._insert_conv_run),
    ):
      self.assertGreater(len(g.launches), 0, f"{name} produced no launches")
      for l in g.launches:
        self.assertIsNotNone(l.prog, f"{name}:{l.name} failed to compile")

  def test_inkling_backend_offline_compile(self):
    from infserver.backends.inkling import InklingBackend
    weights_dir = Path(__file__).resolve().parents[2] / "weights/inkling-2-mini/nvfp4"
    if not weights_dir.exists():
      self.skipTest("Inkling weights config not present")
    be = InklingBackend(max_ctx=1024, prefill_chunks=(64,), offline=True)
    for name, g in (
      ("pre_64", be._pre_runs[64]),
      ("body", be._body_run),
      ("head", be._head_run),
      ("clear", be._clear_run),
    ):
      self.assertGreater(len(g.launches), 0, f"{name} produced no launches")
      for l in g.launches:
        self.assertIsNotNone(l.prog, f"{name}:{l.name} failed to compile")


if __name__ == "__main__":
  unittest.main()
