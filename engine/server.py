"""OpenAI-compatible HTTP server over the continuous-batching engine.

  python -m engine --port 8000
  curl localhost:8000/v1/chat/completions -d '{"messages":[{"role":"user","content":"hi"}],"stream":true}'

Endpoints: GET /v1/models, /health, /metrics; POST /v1/chat/completions (stream or not, tools, reasoning_effort),
/v1/completions (raw prompt). Greedy decoding; sampling parameters are ignored.
"""
from __future__ import annotations

import json
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from .chat import END_MSG, MODEL_ID, MSG_USER, Parser, render
from .core import Engine, Request


def log(msg: str): print(time.strftime("%H:%M:%S ") + msg, file=sys.stderr, flush=True)


class App:
  def __init__(self, engine: Engine, tok):
    self.engine, self.tok = engine, tok

  def request(self, ids: list[int], max_tokens, sys_end: int, rid: str) -> Request:
    m = self.engine.m
    if not ids: raise ValueError("empty prompt")
    if len(ids) >= m.max_ctx: raise ValueError(f"prompt is {len(ids)} tokens; context is {m.max_ctx}")
    if -(-len(ids) // 32) > m.pool_blocks: raise ValueError(f"prompt is {len(ids)} tokens; the KV pool holds {m.pool_blocks * 32}")
    limit = m.max_ctx - len(ids)
    max_tokens = min(int(max_tokens), limit) if max_tokens else limit
    return Request(np.asarray(ids, np.uint32), max(1, max_tokens), sys_end=sys_end, id=rid)


class Handler(BaseHTTPRequestHandler):
  protocol_version = "HTTP/1.1"
  app: App

  def send_json(self, code: int, obj):
    body = json.dumps(obj).encode()
    self.send_response(code)
    self.send_header("Content-Type", "application/json")
    self.send_header("Content-Length", str(len(body)))
    self.end_headers()
    self.wfile.write(body)

  def error(self, code: int, msg: str, kind="invalid_request_error"):
    self.send_json(code, {"error": {"message": msg, "type": kind}})

  def do_GET(self):
    path = self.path.split("?")[0].rstrip("/")
    if path in ("/v1/models", "/models"):
      m = self.app.engine.m
      self.send_json(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "tinybh",
                                                      "max_model_len": m.max_ctx}]})
    elif path == "/health": self.send_json(200, {"status": "ok"})
    elif path == "/metrics": self.send_json(200, self.app.engine.snapshot_stats())
    else: self.error(404, "not found")

  def do_POST(self):
    path = self.path.split("?")[0].rstrip("/")
    if path not in ("/v1/chat/completions", "/chat/completions", "/v1/completions", "/completions"):
      return self.error(404, "not found")
    try: body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
    except json.JSONDecodeError as ex: return self.error(400, str(ex))
    app, chat = self.app, "chat" in path
    rid = f"{'chatcmpl' if chat else 'cmpl'}-{uuid.uuid4().hex}"
    try:
      if chat:
        effort = body.get("reasoning_effort")
        if effort is None and isinstance(body.get("reasoning"), dict): effort = body["reasoning"].get("effort")
        text = render(body["messages"], body.get("tools"), effort)
      else:
        text = body["prompt"] if isinstance(body.get("prompt"), str) else "".join(body["prompt"])
      ids = app.tok.encode(text, add_special_tokens=False).ids
      sys_end = ids.index(MSG_USER) if chat and MSG_USER in ids else 0
      req = app.request(ids, body.get("max_completion_tokens") or body.get("max_tokens"), sys_end, rid[-12:])
    except (KeyError, TypeError, ValueError) as ex:
      return self.error(400, f"bad request: {ex!r}" if not isinstance(ex, ValueError) else str(ex))
    app.engine.submit(req)
    try:
      if body.get("stream"):
        self.stream(req, rid, chat, (body.get("stream_options") or {}).get("include_usage"))
      else:
        self.complete(req, rid, chat)
    finally:
      if req.state != "done": app.engine.cancel(req)
      self.log_request_summary(req)

  def events(self, req: Request, chat: bool):
    """(kind, payload) events of the request; ends with ("done", (reason, detail))."""
    p = Parser(self.app.tok)  # raw completions: everything streams as content
    while True:
      ev = req.q.get()
      if ev[0] == "done":
        if not chat: yield from p.feed(END_MSG)  # flush held-back bytes
        yield "done", (("tool_calls" if p.ncalls and ev[1] == "stop" else ev[1]), ev[2])
        return
      yield from p.feed(ev[1])

  def usage(self, req: Request) -> dict:
    n = len(req.ids)
    return {"prompt_tokens": n, "completion_tokens": req.ngen, "total_tokens": n + req.ngen,
            "prompt_tokens_details": {"cached_tokens": req.n_cached}}

  def complete(self, req: Request, rid: str, chat: bool):
    msg: dict = {"role": "assistant", "content": ""}
    reason = "stop"
    for ev, x in self.events(req, chat):
      if ev == "done":
        reason, detail = x
        if reason == "error": return self.error(500, f"engine error: {detail}", "server_error")
      elif ev == "tool": msg.setdefault("tool_calls", []).append({k: v for k, v in x.items() if k != "index"})
      elif ev == "reasoning": msg["reasoning_content"] = msg.get("reasoning_content", "") + x
      else: msg["content"] += x
    created = req.created
    if chat:
      out = {"id": rid, "object": "chat.completion", "created": created, "model": MODEL_ID,
             "choices": [{"index": 0, "message": msg, "finish_reason": reason}], "usage": self.usage(req)}
    else:
      out = {"id": rid, "object": "text_completion", "created": created, "model": MODEL_ID,
             "choices": [{"index": 0, "text": msg["content"], "finish_reason": reason}], "usage": self.usage(req)}
    self.send_json(200, out)

  def stream(self, req: Request, rid: str, chat: bool, include_usage):
    self.send_response(200)
    self.send_header("Content-Type", "text/event-stream")
    self.send_header("Cache-Control", "no-cache")
    self.send_header("Connection", "close")
    self.end_headers()
    self.close_connection = True
    created, obj_kind = req.created, "chat.completion.chunk" if chat else "text_completion"

    def send(choices, **extra):
      obj = {"id": rid, "object": obj_kind, "created": created, "model": MODEL_ID, "choices": choices, **extra}
      self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
      self.wfile.flush()

    def delta(d, reason=None):
      if chat: send([{"index": 0, "delta": d, "finish_reason": reason}])
      else: send([{"index": 0, "text": d.get("content", ""), "finish_reason": reason}])

    try:
      if chat: delta({"role": "assistant", "content": ""})
      for ev, x in self.events(req, chat):
        if ev == "done":
          reason, detail = x
          if reason == "error":
            self.wfile.write(b"data: " + json.dumps({"error": {"message": f"engine error: {detail}", "type": "server_error"}}).encode() + b"\n\n")
          else:
            delta({}, reason)
          if include_usage: send([], usage=self.usage(req))
        elif ev == "tool": delta({"tool_calls": [x]})
        elif ev == "reasoning": delta({"reasoning_content": x})
        else: delta({"content": x})
      self.wfile.write(b"data: [DONE]\n\n")
      self.wfile.flush()
    except (BrokenPipeError, ConnectionResetError):
      pass  # the caller cancels: the engine stops decoding it

  def log_request_summary(self, req: Request):
    now = time.monotonic()
    ttft = (req.t_first - req.t_submit) if req.t_first else float("nan")
    dec = max(now - req.t_first, 1e-9) if req.t_first else float("nan")
    log(f"[{req.id}] prompt {len(req.ids)} (cached {req.n_cached} from {req.src}), gen {req.ngen}, "
        f"ttft {ttft:.2f}s, {max(req.ngen - 1, 0) / dec:.1f} tok/s, {req.state}")

  def log_message(self, fmt, *args): pass


def warmup(m, log=log):
  """Capture every graph variant (prefill with/without head, 1-panel prompt, decode; each with and without
  log-scaled attention) so no request pays for it."""
  t0, slot, P = time.time(), 0, m.prefill_chunk
  toks = [1000 + i for i in range(P)]
  saved, m.kv_base[slot] = m.kv_base[slot], 0
  try:
    for start in (0, m.tau_floor if m.max_ctx > m.tau_floor + P and m.pool_blocks * 32 > m.tau_floor + P else None):
      if start is None: continue
      m.forward_prefill(slot, start, toks, with_head=False)
      m.forward_prefill(slot, start, toks, with_head=True)
      m.forward([(start + P + i, slot, t) for i, t in enumerate(toks[:5])], prompt=True)
      m.decode([(start + P + 5, slot, toks[0])])
      if m.slots > 4: m._ensure_graph(False, start + P + 5 >= m.tau_floor, 32)
  finally: m.kv_base[slot] = saved
  log(f"warmed up in {time.time() - t0:.1f}s")


def main(argv=None):
  import argparse
  ap = argparse.ArgumentParser(prog="python -m engine", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--host", default="0.0.0.0")
  ap.add_argument("--port", type=int, default=8000)
  ap.add_argument("--ctx", type=int, default=131072, help="max context per sequence (positions past 8192 use log-scaled attention)")
  ap.add_argument("--slots", type=int, default=32,
                  help="sequences resident on the device at once = max concurrent streams (each costs ~0.25 GiB of "
                       "sliding-window state, ~8k tokens of full-attention KV pool: 32 slots leave a ~164k-token pool, "
                       "16 slots ~294k for long-context agents)")
  ap.add_argument("--max-batch", type=int, default=32, help="decode rows per step (<= 32)")
  ap.add_argument("--prefill-chunk", type=int, default=512)
  ap.add_argument("--prefill-share", type=float, default=0.5,
                  help="fraction of time spent on prefill while other requests are decoding (TTFT vs inter-token latency)")
  ap.add_argument("--experts", default="bfp4", choices=("bfp4", "bfp8"),
                  help="routed expert weight format (bfp4: 17 GB leaves ~13 GB for KV; bfp8: 26 GB)")
  ap.add_argument("--pool-tokens", type=int, default=0, help="full-attention KV pool size (0: all free DRAM)")
  ap.add_argument("--host-cache-gb", type=float, default=8, help="pinned host RAM for offloaded KV")
  ap.add_argument("--disk-cache", type=Path, default=Path.home() / ".cache/tinybh/inkling-kv")
  ap.add_argument("--disk-cache-gb", type=float, default=64)
  ap.add_argument("--no-disk-cache", action="store_true")
  ap.add_argument("--weights", type=Path, default=None)
  ap.add_argument("--device", type=int, default=0)
  ap.add_argument("--tp2", type=int, default=None, metavar="PEER",
                  help="tensor-parallel across --device and PEER over TT-Link")
  args = ap.parse_args(argv)

  import tinybh as bh
  from examples.inkling import WEIGHTS, Inkling, load_tokenizer
  from .store import Store
  weights = args.weights or WEIGHTS
  tok = load_tokenizer(weights)
  devs = [bh.Device(args.device)] + ([bh.Device(args.tp2)] if args.tp2 is not None else [])
  m = None
  try:
    if len(devs) == 1:
      m = Inkling(devs[0], weights, slots=args.slots, max_ctx=args.ctx, prefill_chunk=args.prefill_chunk,
                  experts=args.experts, pool_tokens=args.pool_tokens)
    else:
      from examples.inkling_tp import InklingTP
      m = InklingTP(devs, weights, slots=args.slots, max_ctx=args.ctx, prefill_chunk=args.prefill_chunk,
                    experts=args.experts, pool_tokens=args.pool_tokens)
    warmup(m)
    tp_tag = f"tp{len(devs)}-" if len(devs) > 1 else ""
    tag = f"{tp_tag}{args.experts}-chunk{args.prefill_chunk}-r{m.ring_nblk}"
    disk = None if args.no_disk_cache else args.disk_cache / tag
    store = Store(devs, int(args.host_cache_gb * 2**30), disk, int(args.disk_cache_gb * 2**30), log=log)
    engine = Engine(m, store, prefill_share=args.prefill_share, max_batch=args.max_batch, log=log)
    engine.start()
    Handler.app = App(engine, tok)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    tp_desc = f", TP{len(devs)} on devices {[args.device, args.tp2]}" if len(devs) > 1 else ""
    log(f"serving {MODEL_ID} on http://{args.host}:{args.port}/v1 ({args.slots} slots, {m.pool_blocks * 32} pool tokens, "
        f"{args.ctx} max context{tp_desc})")
    import signal
    import threading
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=srv.shutdown, daemon=True).start())
    try: srv.serve_forever()
    except KeyboardInterrupt: pass
    finally:
      log("shutting down")
      srv.server_close()
      engine.stop()
      store.close()
  finally:
    if m is not None and hasattr(m, "close"): m.close()
    for d in devs: d.close()
