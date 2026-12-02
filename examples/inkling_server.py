"""Minimal OpenAI-compatible server for Inkling 2 Mini on one Blackhole (stdlib http.server, one request at a time).

  python examples/inkling_server.py --port 8000
  curl localhost:8000/v1/chat/completions -d '{"messages":[{"role":"user","content":"hi"}],"stream":true}'

Endpoints: GET /v1/models, POST /v1/chat/completions (stream or not, tools, reasoning_effort). Greedy decoding only;
sampling parameters are ignored.

Prefix cache: slot 0 keeps the live conversation, so a prompt that extends it only prefills the new suffix. When a
request switches conversations, the live state is snapshotted to host RAM first. Each prompt's state is snapshotted
after prefill, since agents echo history without the reasoning block, so the next turn re-prefills only the newest
assistant turn and tool results. The prompt prefix up to the first
user message (system prompt + tool declarations, e.g. opencode's) is snapshotted too, and once reused it is written to
disk so it survives restarts. A snapshot is the slot's KV blocks (full layers: [0, n); sliding layers: the window)
plus the conv histories.
"""
from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: this checkout's tinybh, examples as a package
import tinybh as bh  # noqa: E402
from examples.inkling import EOS, HT, KV, WINDOW, WEIGHTS, Inkling, load_tokenizer  # noqa: E402

MODEL_ID = "inkling-2-mini"
MSG_USER, MSG_MODEL, END_MSG = 200000, 200001, 200010
KINDS = {200004: "content", 200008: "reasoning", 200049: "tool"}  # other content kinds (xml, tool text, ...) stream as content
EFFORT = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}
ROLE = {"user": "<|message_user|>", "assistant": "<|message_model|>", "system": "<|message_system|>", "tool": "<|message_tool|>"}


# ---- prompt rendering (mirrors base/chat_template.jinja) ----

def text_of(c) -> str:
  if c is None: return ""
  if isinstance(c, str): return c
  return "".join(p if isinstance(p, str) else p.get("text", "") for p in c if isinstance(p, str) or p.get("type", "text") in ("text", "input_text"))


def render(messages: list[dict], tools: list[dict] | None, effort) -> str:
  j = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)  # noqa: E731
  num = EFFORT[effort.strip()] if isinstance(effort, str) else float(effort)
  effort_msg = f"<|message_system|><|content_text|>Thinking effort level: {num or 0}<|end_message|>"
  out = []
  if tools:
    specs = []
    for t in tools:
      fn = t.get("function", t)
      specs.append({"description": fn.get("description") or "", "name": fn["name"], "parameters": fn.get("parameters") or {},
                    "type": t.get("type") or "function"})
    out.append("<|message_system|>tool_declare<|content_xml|>" + j(specs, sort_keys=True, separators=(",", ":")) + "<|end_message|>")
  call_names = {tc.get("id"): tc["function"]["name"] for m in messages if m.get("role") == "assistant" for tc in m.get("tool_calls") or []}
  emitted = False
  for m in messages:
    role = "system" if m["role"] == "developer" else m["role"]
    if role not in ROLE: raise ValueError(f"unknown message role: {role}")
    if not emitted and role != "system": out.append(effort_msg); emitted = True
    hdr = ROLE[role]
    if role == "tool": hdr += m.get("name") or call_names.get(m.get("tool_call_id"), "")
    elif role == "assistant" and m.get("name"): hdr += m["name"]
    calls, content, rc = m.get("tool_calls") or [], text_of(m.get("content")), m.get("reasoning_content") or m.get("reasoning")
    if role == "assistant" and rc: out.append(f"{hdr}<|content_thinking|>{rc}<|end_message|>")
    if content or not (role == "assistant" and (calls or rc)): out.append(f"{hdr}<|content_text|>{content}<|end_message|>")
    for tc in calls:
      name, args = tc["function"]["name"], tc["function"].get("arguments") or {}
      if isinstance(args, str): args = json.loads(args or "{}")
      kv = ",".join(j(k) + ":" + j(v, separators=(",", ":")) for k, v in sorted(args.items()))
      out.append(f'<|message_model|>{name}<|content_invoke_tool_json|>{{"name":{j(name)},"args":{{{kv}}}}}<|end_message|>')
    if role == "assistant": out.append("<|content_model_end_sampling|>")
  if not emitted: out.append(effort_msg)
  return "".join(out)


# ---- output parsing ----

class Parser:
  """Splits generated ids into reasoning / content / tool-call events. The model emits blocks of
  <|message_model|>[name]<|content_KIND|>payload<|end_message|> and stops at <|content_model_end_sampling|>."""

  def __init__(self, tok):
    self.tok, self.kind, self.ids, self.sent, self.ncalls = tok, "content", [], 0, 0

  def feed(self, t: int) -> list[tuple[str, object]]:
    if t == MSG_MODEL:
      self.kind, self.ids = "header", []
      return []
    if self.kind == "header" and t != END_MSG and self.tok.id_to_token(t).startswith("<|content_"):
      self.kind, self.ids, self.sent = KINDS.get(t, "content"), [], 0
      return []
    if t == END_MSG:
      ev = []
      if self.kind == "tool":
        raw = self.tok.decode(self.ids)
        try:
          call = json.loads(raw)
          ev = [("tool", {"index": self.ncalls, "id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                          "function": {"name": call["name"], "arguments": json.dumps(call.get("args", {}), ensure_ascii=False)}})]
          self.ncalls += 1
        except (json.JSONDecodeError, KeyError, TypeError): ev = [("content", raw)]
      self.kind, self.ids = "content", []
      return ev
    if self.kind == "header": return []
    self.ids.append(t)
    if self.kind == "tool": return []
    s = self.tok.decode(self.ids)
    if s.endswith("�"): return []  # hold a partial UTF-8 sequence
    d, self.sent = s[self.sent:], len(s)
    return [(self.kind, d)] if d else []


# ---- KV snapshot cache ----

class Snap:
  def __init__(self, tokens, arrays=None, path=None, persist=False):
    self.tokens, self.arrays, self.path, self.persist, self.used = tuple(tokens), arrays, path, persist, time.time()

  @property
  def nbytes(self): return sum(a.nbytes for a in self.arrays) if self.arrays else 0


class KVCache:
  """Slot-0 state snapshots keyed by the token prefix they hold: LRU in host RAM, persisted ones also on disk."""

  def __init__(self, m: Inkling, ram_bytes: int, disk_dir: Path | None, disk_bytes: int, tag: str):
    self.m, self.ram_bytes, self.disk_bytes, self.snaps = m, ram_bytes, disk_bytes, {}
    self.dir = disk_dir / f"ctx{m.max_ctx}-chunk{m.prefill_chunk}-{tag}" if disk_dir else None
    if self.dir:
      self.dir.mkdir(parents=True, exist_ok=True)
      for f in self.dir.glob("*.npz"):
        with np.load(f) as z: s = Snap(z["tokens"].tolist(), path=f, persist=True)
        s.used = f.stat().st_mtime
        self.snaps[s.tokens] = s

  def regions(self, n: int) -> list:
    """Device buffer views holding the state of a length-n sequence in slot 0."""
    out, blk, nb = [], KV * HT * 1024, -(-n // 32)  # bf16 elements per 32-position block
    for (i, _), C in self.m.caches.items():
      b = max(0, (n - WINDOW) // 32 - 1) if self.m.sliding[i] else 0
      while b < nb:  # sliding caches are rings: split into contiguous runs
        s = b % C["nblk"]
        run = min(nb - b, C["nblk"] - s)
        out += [C[k].page_view(s * blk * 2, run * blk) for k in ("kc", "vc")]
        b += run
      out += [C[k] for k in ("kh", "vh", "ah", "mh")]
    return out

  def lookup(self, ids: list[int]) -> Snap | None:
    best = None
    for s in self.snaps.values():
      n = len(s.tokens)
      if n < len(ids) and (best is None or n > len(best.tokens)) and tuple(ids[:n]) == s.tokens: best = s
    return best

  def save(self, tokens, persist=False):
    """Snapshot slot 0, which must hold exactly `tokens`. persist: write to disk the first time it is restored."""
    if tuple(tokens) in self.snaps: return
    t0 = time.time()
    s = self.snaps[tuple(tokens)] = Snap(tokens, [v.numpy() for v in self.regions(len(tokens))], persist=persist)
    log(f"kv: saved {len(tokens)}-token snapshot ({s.nbytes / 2**20:.0f} MiB) in {time.time() - t0:.2f}s")
    self.evict()

  def restore(self, s: Snap):
    t0, src = time.time(), "RAM" if s.arrays else "disk"
    if s.arrays is None:
      with np.load(s.path) as z: s.arrays = [z[f"arr_{i}"] for i in range(len(z.files) - 1)]
    for v, a in zip(self.regions(len(s.tokens)), s.arrays, strict=True): v.copy_from(a)
    s.used = time.time()
    if s.persist and s.path is None: self.write(s)
    log(f"kv: restored {len(s.tokens)}-token snapshot from {src} in {time.time() - t0:.2f}s")
    self.evict()

  def write(self, s: Snap):
    if not self.dir: return
    path = self.dir / (hashlib.sha1(np.array(s.tokens, np.uint32).tobytes()).hexdigest() + ".npz")
    np.savez(path.with_suffix(".tmp.npz"), *s.arrays, tokens=np.array(s.tokens, np.uint32))
    path.with_suffix(".tmp.npz").rename(path)
    s.path = path
    log(f"kv: wrote {path.name} ({path.stat().st_size / 2**20:.0f} MiB)")

  def evict(self):
    ram = sorted((s for s in self.snaps.values() if s.arrays), key=lambda s: s.used)
    while ram and sum(s.nbytes for s in ram) > self.ram_bytes:
      s = ram.pop(0)
      s.arrays = None
      if s.path is None: del self.snaps[s.tokens]
    disk = sorted((s for s in self.snaps.values() if s.path), key=lambda s: s.used)
    while disk and sum(s.path.stat().st_size for s in disk) > self.disk_bytes:
      s = disk.pop(0)
      s.path.unlink(missing_ok=True)
      s.path = None
      if s.arrays is None: del self.snaps[s.tokens]


def log(msg: str): print(msg, file=sys.stderr, flush=True)


# ---- engine ----

class Engine:
  def __init__(self, args):
    self.tok, self.effort = load_tokenizer(args.weights), args.effort
    self.dev = bh.Device(args.device)
    self.m = Inkling(self.dev, args.weights, slots=1, max_ctx=args.ctx, prefill_chunk=args.prefill_chunk,
                    experts=args.experts)
    self.kv = KVCache(self.m, int(args.ram_cache_gb * 2**30), None if args.no_disk_cache else args.disk_cache,
                      int(args.disk_cache_gb * 2**30), args.experts)
    self.fed: list[int] = []  # tokens whose state slot 0 currently holds
    self.lock = threading.Lock()

  def encode(self, req: dict) -> list[int]:
    text = render(req["messages"], req.get("tools"), req.get("reasoning_effort") or self.effort)
    return self.tok.encode(text, add_special_tokens=False).ids

  def prefill(self, ids: list[int]) -> int:
    m, kv, fed, t0 = self.m, self.kv, self.fed, time.time()
    n = len(fed) if 0 < len(fed) < len(ids) and ids[:len(fed)] == fed else 0
    snap = kv.lookup(ids)
    if snap and len(snap.tokens) > n:
      if fed: kv.save(fed)  # park the live conversation before overwriting the slot
      self.fed = []
      kv.restore(snap)
      n = len(snap.tokens)
    self.fed = []  # slot state is undefined if a prefill raises
    # snapshot the system prompt + tool declarations (everything before the first user message)
    sys_end = ids.index(MSG_USER) if MSG_USER in ids else 0
    if n < sys_end - 256 and tuple(ids[:sys_end]) not in kv.snaps:
      m.prefill(0, ids[n:sys_end], start=n)
      kv.save(ids[:sys_end], persist=True)  # written to disk on first reuse
      n = sys_end
    t = int(m.prefill(0, ids[n:], start=n))
    self.fed = list(ids)
    # clients drop the reasoning block when they echo our reply back, so the next turn's prompt extends this prompt,
    # not the decoded tokens: keep the prompt's state
    kv.save(ids)
    log(f"prefill {len(ids) - n} new + {n} cached tokens in {time.time() - t0:.2f}s")
    return t

  def generate(self, ids: list[int], max_tokens: int):
    """Yields (event, payload) pairs, then ("done", (finish_reason, n_generated))."""
    t = self.prefill(ids)
    p, gen, t0 = Parser(self.tok), 0, time.time()
    try:
      while True:
        gen += 1
        if t == EOS: reason = "stop"; break
        for ev in p.feed(t): yield ev
        if gen >= max_tokens or len(self.fed) + 1 >= self.m.max_ctx: reason = "length"; break
        nxt = int(self.m.decode([(len(self.fed), 0, t)])[0])
        self.fed.append(t)
        t = nxt
    finally:
      dt = time.time() - t0
      log(f"decode {gen} tokens in {dt:.2f}s ({gen / max(dt, 1e-9):.1f} tok/s)")
    yield "done", ("tool_calls" if p.ncalls and reason == "stop" else reason, gen)


# ---- HTTP ----

class Handler(BaseHTTPRequestHandler):
  protocol_version = "HTTP/1.1"
  engine: Engine

  def send_json(self, code: int, obj):
    body = json.dumps(obj).encode()
    self.send_response(code)
    self.send_header("Content-Type", "application/json")
    self.send_header("Content-Length", str(len(body)))
    self.end_headers()
    self.wfile.write(body)

  def do_GET(self):
    if self.path.rstrip("/") in ("/v1/models", "/models"):
      self.send_json(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "tinybh"}]})
    else: self.send_json(404, {"error": {"message": "not found"}})

  def do_POST(self):
    if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
      return self.send_json(404, {"error": {"message": "not found"}})
    try: req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
    except json.JSONDecodeError as ex: return self.send_json(400, {"error": {"message": str(ex)}})
    e = self.engine
    with e.lock:
      try: ids = e.encode(req)
      except Exception as ex: return self.send_json(400, {"error": {"message": f"bad request: {ex!r}"}})
      if len(ids) >= e.m.max_ctx:
        return self.send_json(400, {"error": {"message": f"prompt is {len(ids)} tokens; context is {e.m.max_ctx}"}})
      max_tokens = req.get("max_completion_tokens") or req.get("max_tokens") or e.m.max_ctx
      cid, created, gen = f"chatcmpl-{uuid.uuid4().hex}", int(time.time()), e.generate(ids, max_tokens)
      if req.get("stream"): self.stream(gen, cid, created, len(ids), (req.get("stream_options") or {}).get("include_usage"))
      else: self.complete(gen, cid, created, len(ids))

  def complete(self, gen, cid, created, nprompt):
    msg: dict = {"role": "assistant", "content": ""}
    for ev, x in gen:
      if ev == "done": reason, n = x
      elif ev == "tool": msg.setdefault("tool_calls", []).append({k: v for k, v in x.items() if k != "index"})
      elif ev == "reasoning": msg["reasoning_content"] = msg.get("reasoning_content", "") + x
      else: msg["content"] += x
    self.send_json(200, {"id": cid, "object": "chat.completion", "created": created, "model": MODEL_ID,
                         "choices": [{"index": 0, "message": msg, "finish_reason": reason}],
                         "usage": {"prompt_tokens": nprompt, "completion_tokens": n, "total_tokens": nprompt + n}})

  def stream(self, gen, cid, created, nprompt, usage):
    self.send_response(200)
    self.send_header("Content-Type", "text/event-stream")
    self.send_header("Cache-Control", "no-cache")
    self.send_header("Connection", "close")
    self.end_headers()
    self.close_connection = True

    def send(choices, **extra):
      obj = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID, "choices": choices, **extra}
      self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
      self.wfile.flush()

    def delta(d, reason=None): send([{"index": 0, "delta": d, "finish_reason": reason}])

    try:
      delta({"role": "assistant", "content": ""})
      for ev, x in gen:
        if ev == "done":
          reason, n = x
          delta({}, reason)
          if usage: send([], usage={"prompt_tokens": nprompt, "completion_tokens": n, "total_tokens": nprompt + n})
        elif ev == "tool": delta({"tool_calls": [x]})
        elif ev == "reasoning": delta({"reasoning_content": x})
        else: delta({"content": x})
      self.wfile.write(b"data: [DONE]\n\n")
      self.wfile.flush()
    except (BrokenPipeError, ConnectionResetError):
      gen.close()  # client went away: stop decoding

  def log_message(self, fmt, *args): log(f"{self.address_string()} {fmt % args}")


def main():
  import argparse
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--host", default="127.0.0.1")
  ap.add_argument("--port", type=int, default=8000)
  ap.add_argument("--ctx", type=int, default=131072, help="max context; positions past 8192 use log-scaled attention")
  ap.add_argument("--prefill-chunk", type=int, default=512)
  ap.add_argument("--experts", default="bfp4", choices=("bfp4", "bfp8"),
                  help="routed expert weight format (bfp4: 17 GB leaves room for 128k KV; bfp8: 26 GB)")
  ap.add_argument("--effort", default="none", help="default reasoning_effort: none|minimal|low|medium|high|xhigh|max or 0..0.99")
  ap.add_argument("--ram-cache-gb", type=float, default=4)
  ap.add_argument("--disk-cache", type=Path, default=Path.home() / ".cache/tinybh/inkling-kv")
  ap.add_argument("--disk-cache-gb", type=float, default=16)
  ap.add_argument("--no-disk-cache", action="store_true")
  ap.add_argument("--weights", type=Path, default=WEIGHTS)
  ap.add_argument("--device", type=int, default=0)
  args = ap.parse_args()
  Handler.engine = Engine(args)
  srv = ThreadingHTTPServer((args.host, args.port), Handler)
  log(f"serving {MODEL_ID} on http://{args.host}:{args.port}/v1")
  try: srv.serve_forever()
  except KeyboardInterrupt: pass
  finally: Handler.engine.dev.close()


if __name__ == "__main__":
  main()
