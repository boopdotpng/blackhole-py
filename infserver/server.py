"""Bare-stdlib asyncio HTTP/1.1 + SSE OpenAI-compatible inference server.

Zero external web dependencies (pure Python stdlib `asyncio` + `json`). Handles concurrent
SSE streaming connections, chunked requests, CORS, client-disconnect cancellation, thinking
(`reasoning_content`), and tool calls.
"""
from __future__ import annotations
import asyncio, json, math, time, uuid
from typing import Any
from infserver.backend import SamplingParams
from infserver.engine import Engine
from infserver.sampler import validate_sampling_params

_STATUS_TEXT = {
  200: "OK",
  204: "No Content",
  400: "Bad Request",
  401: "Unauthorized",
  404: "Not Found",
  405: "Method Not Allowed",
  413: "Payload Too Large",
  500: "Internal Server Error",
}

_CORS_HEADERS = (
  "Access-Control-Allow-Origin: *\r\n"
  "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
  "Access-Control-Allow-Headers: Authorization, Content-Type\r\n"
)


def _parse_int(name: str, val: Any) -> int:
  if isinstance(val, bool) or not isinstance(val, int):
    raise ValueError(f"`{name}` must be an integer")
  return int(val)


def _parse_float(name: str, val: Any) -> float:
  if isinstance(val, bool) or not isinstance(val, (int, float)):
    raise ValueError(f"`{name}` must be a number")
  f = float(val)
  if not math.isfinite(f):
    raise ValueError(f"`{name}` must be finite")
  return f


def _parse_sampling(body: dict[str, Any]) -> SamplingParams:
  raw_stop = body.get("stop")
  if raw_stop is None:
    stop: list[str] = []
  elif isinstance(raw_stop, str):
    stop = [raw_stop] if raw_stop else []
  elif isinstance(raw_stop, list):
    if not all(isinstance(s, str) for s in raw_stop):
      raise ValueError("`stop` list elements must be strings")
    stop = [s for s in raw_stop if s]
  else:
    raise ValueError("`stop` must be a string or list of strings")

  raw_max = body.get("max_completion_tokens")
  if raw_max is None:
    raw_max = body.get("max_tokens")
  max_toks = 2048 if raw_max is None else _parse_int("max_tokens", raw_max)
  if max_toks < 1:
    raise ValueError("`max_tokens` must be >= 1")

  raw_stop_ids = body.get("stop_token_ids")
  if raw_stop_ids is None:
    stop_ids: list[int] = []
  elif isinstance(raw_stop_ids, list):
    stop_ids = [_parse_int("stop_token_ids[]", i) for i in raw_stop_ids]
  else:
    raise ValueError("`stop_token_ids` must be a list of integers")

  raw_bias = body.get("logit_bias")
  logit_bias: dict[int, float] = {}
  if raw_bias is not None:
    if not isinstance(raw_bias, dict):
      raise ValueError("`logit_bias` must be a JSON object mapping token IDs to biases")
    for k, v in raw_bias.items():
      if isinstance(k, bool):
        raise ValueError("`logit_bias` keys must be integer token IDs")
      try:
        tid = int(k)
      except (TypeError, ValueError) as exc:
        raise ValueError(f"`logit_bias` key {k!r} is not a valid integer token ID") from exc
      logit_bias[tid] = _parse_float(f"logit_bias[{k}]", v)

  temperature = 1.0 if body.get("temperature") is None else _parse_float("temperature", body["temperature"])
  top_p = 1.0 if body.get("top_p") is None else _parse_float("top_p", body["top_p"])
  top_k = 0 if body.get("top_k") is None else _parse_int("top_k", body["top_k"])
  min_p = 0.0 if body.get("min_p") is None else _parse_float("min_p", body["min_p"])
  rep_pen = 1.0 if body.get("repetition_penalty") is None else _parse_float("repetition_penalty", body["repetition_penalty"])
  pres_pen = 0.0 if body.get("presence_penalty") is None else _parse_float("presence_penalty", body["presence_penalty"])
  freq_pen = 0.0 if body.get("frequency_penalty") is None else _parse_float("frequency_penalty", body["frequency_penalty"])
  seed = None if body.get("seed") is None else _parse_int("seed", body["seed"])

  params = SamplingParams(
    max_tokens=max_toks,
    temperature=temperature,
    top_p=top_p,
    top_k=top_k,
    min_p=min_p,
    repetition_penalty=rep_pen,
    presence_penalty=pres_pen,
    frequency_penalty=freq_pen,
    seed=seed,
    stop=stop,
    stop_token_ids=stop_ids,
    logit_bias=logit_bias,
  )
  validate_sampling_params(params)
  return params


def _usage_obj(prompt_tokens: int, completion_tokens: int, cached_tokens: int) -> dict[str, Any]:
  return {
    "prompt_tokens": prompt_tokens,
    "completion_tokens": completion_tokens,
    "total_tokens": prompt_tokens + completion_tokens,
    "prompt_tokens_details": {"cached_tokens": cached_tokens},
  }


def _sse_chunk(payload: dict[str, Any] | str) -> bytes:
  data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
  frame = f"data: {data}\n\n".encode("utf-8")
  return f"{len(frame):x}\r\n".encode("ascii") + frame + b"\r\n"


class OpenAIServer:
  """Minimal asyncio HTTP/1.1 server exposing OpenAI-compatible endpoints over `Engine`."""
  def __init__(
    self,
    engine: Engine,
    *,
    host: str = "0.0.0.0",
    port: int = 8000,
    api_key: str | None = None,
    max_body_bytes: int = 32 << 20,
  ):
    self.engine = engine
    self.host = host
    self.port = port
    self.api_key = api_key
    self.max_body_bytes = max_body_bytes
    self._server: asyncio.AbstractServer | None = None
    self._started_at = int(time.time())

  async def start(self) -> tuple[str, int]:
    self._server = await asyncio.start_server(self._handle_client, self.host, self.port, limit=1 << 20)
    sock = self._server.sockets[0]
    addr = sock.getsockname()
    return str(addr[0]), int(addr[1])

  async def serve_forever(self):
    if self._server is None: await self.start()
    assert self._server is not None
    async with self._server:
      await self._server.serve_forever()

  async def stop(self):
    if self._server is not None:
      self._server.close()
      await self._server.wait_closed()
      self._server = None

  # ---- Raw HTTP/1.1 framing ----

  async def _read_request(self, reader: asyncio.StreamReader) -> tuple[str, str, dict[str, str], bytes] | None:
    line = await reader.readline()
    if not line: return None
    parts = line.decode("latin-1").strip().split(" ")
    if len(parts) < 2: raise ValueError("Malformed HTTP request line")
    method, raw_path = parts[0].upper(), parts[1]
    path = raw_path.split("?", 1)[0]

    headers: dict[str, str] = {}
    while True:
      hline = await reader.readline()
      if not hline or hline in (b"\r\n", b"\n"): break
      k, _, v = hline.decode("latin-1").partition(":")
      headers[k.strip().lower()] = v.strip()

    body = b""
    te = headers.get("transfer-encoding", "").lower()
    if "chunked" in te:
      buf = bytearray()
      while True:
        sz_line = await reader.readline()
        if not sz_line: break
        sz = int(sz_line.split(b";", 1)[0].strip(), 16)
        if sz == 0:
          await reader.readline()
          break
        if len(buf) + sz > self.max_body_bytes: raise OverflowError("Request body too large")
        buf += await reader.readexactly(sz)
        await reader.readexactly(2)  # CRLF
      body = bytes(buf)
    elif "content-length" in headers:
      cl = int(headers["content-length"])
      if cl > self.max_body_bytes: raise OverflowError("Request body too large")
      if cl > 0: body = await reader.readexactly(cl)

    return method, path, headers, body

  async def _send_json(self, writer: asyncio.StreamWriter, status: int, obj: Any):
    data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    head = (
      f"HTTP/1.1 {status} {_STATUS_TEXT.get(status, 'OK')}\r\n"
      f"{_CORS_HEADERS}"
      "Content-Type: application/json\r\n"
      f"Content-Length: {len(data)}\r\n"
      "Connection: close\r\n\r\n"
    ).encode("ascii")
    writer.write(head + data)
    await writer.drain()

  async def _send_error(self, writer: asyncio.StreamWriter, status: int, message: str, err_type: str = "invalid_request_error"):
    await self._send_json(writer, status, {"error": {"message": message, "type": err_type, "code": status}})

  async def _start_sse(self, writer: asyncio.StreamWriter):
    head = (
      "HTTP/1.1 200 OK\r\n"
      f"{_CORS_HEADERS}"
      "Content-Type: text/event-stream; charset=utf-8\r\n"
      "Cache-Control: no-cache\r\n"
      "Transfer-Encoding: chunked\r\n"
      "Connection: close\r\n\r\n"
    ).encode("ascii")
    writer.write(head)
    await writer.drain()

  async def _end_sse(self, writer: asyncio.StreamWriter):
    writer.write(_sse_chunk("[DONE]") + b"0\r\n\r\n")
    await writer.drain()

  # ---- Routing ----

  async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
    try:
      req = await self._read_request(reader)
      if req is None: return
      method, path, headers, body = req

      if method == "OPTIONS":
        writer.write(f"HTTP/1.1 204 No Content\r\n{_CORS_HEADERS}Content-Length: 0\r\nConnection: close\r\n\r\n".encode("ascii"))
        await writer.drain()
        return

      if self.api_key and path not in ("/health", "/metrics"):
        auth = headers.get("authorization", "")
        if auth != f"Bearer {self.api_key}":
          await self._send_error(writer, 401, "Invalid API key", "authentication_error")
          return

      if method == "GET" and path == "/health":
        st = self.engine.stats()
        await self._send_json(writer, 200, {"status": "ok", "model": st["model"], "active_slots": st["active_slots"]})
      elif method == "GET" and path == "/metrics":
        await self._send_json(writer, 200, self.engine.stats())
      elif method == "GET" and path == "/v1/models":
        await self._send_json(writer, 200, {
          "object": "list",
          "data": [{
            "id": self.engine.backend.model_id,
            "object": "model",
            "created": self._started_at,
            "owned_by": "blackhole-py",
            "max_model_len": self.engine.backend.max_ctx,
          }],
        })
      elif method == "POST" and path == "/v1/chat/completions":
        await self._handle_chat(writer, json.loads(body or b"{}"))
      elif method == "POST" and path == "/v1/completions":
        await self._handle_completions(writer, json.loads(body or b"{}"))
      else:
        await self._send_error(writer, 404, f"Unknown endpoint {method} {path}")
    except OverflowError as e:
      await self._send_error(writer, 413, str(e))
    except (json.JSONDecodeError, ValueError, KeyError, TypeError) as e:
      await self._send_error(writer, 400, str(e))
    except (ConnectionResetError, BrokenPipeError, asyncio.IncompleteReadError):
      pass
    except Exception as e:
      try: await self._send_error(writer, 500, repr(e), "server_error")
      except Exception: pass
    finally:
      try:
        writer.close()
        await writer.wait_closed()
      except Exception:
        pass

  # ---- /v1/chat/completions ----

  async def _handle_chat(self, writer: asyncio.StreamWriter, body: dict[str, Any]):
    if not isinstance(body, dict):
      raise ValueError("Request body must be a JSON object")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
      raise ValueError("`messages` must be a non-empty list")

    raw_ct_kw = body.get("chat_template_kwargs")
    if raw_ct_kw is None:
      ct_kw: dict[str, Any] = {}
    elif isinstance(raw_ct_kw, dict):
      ct_kw = raw_ct_kw
    else:
      raise ValueError("`chat_template_kwargs` must be a JSON object")

    raw_so = body.get("stream_options")
    if raw_so is None:
      stream_options: dict[str, Any] = {}
    elif isinstance(raw_so, dict):
      stream_options = raw_so
    else:
      raise ValueError("`stream_options` must be a JSON object")

    raw_et = body.get("enable_thinking")
    if raw_et is None:
      raw_et = ct_kw.get("enable_thinking")
    enable_thinking = True if raw_et is None else bool(raw_et)

    raw_re = body.get("reasoning_effort")
    reasoning_effort = ct_kw.get("reasoning_effort") if raw_re is None else raw_re

    tools = body.get("tools")
    if tools is not None and not isinstance(tools, list):
      raise ValueError("`tools` must be a list")

    stream = bool(body.get("stream", False))
    include_usage = bool(stream_options.get("include_usage", False))
    params = _parse_sampling(body)

    prompt_str = self.engine.backend.format_chat(
      messages,
      tools=tools,
      enable_thinking=enable_thinking,
      reasoning_effort=reasoning_effort,
      add_generation_prompt=True,
    )
    prompt_ids = self.engine.backend.encode(prompt_str)
    self.engine.validate_request(prompt_ids, params)
    parser = self.engine.backend.make_stream_parser(enable_thinking=enable_thinking)

    req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
    created = int(time.time())
    model_id = self.engine.backend.model_id

    if stream:
      await self._start_sse(writer)
      # Role prelude chunk
      writer.write(_sse_chunk({
        "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
      }))
      await writer.drain()

      last_prompt, last_cached, last_comp = len(prompt_ids), 0, 0
      try:
        async for d in self.engine.generate(req_id, prompt_ids, params, parser=parser):
          last_prompt, last_cached, last_comp = d.prompt_tokens, d.cached_tokens, d.completion_tokens
          delta: dict[str, Any] = {}
          if d.reasoning: delta["reasoning_content"] = d.reasoning
          if d.text: delta["content"] = d.text
          if d.tool_calls:
            delta["tool_calls"] = [{"index": i, **tc} for i, tc in enumerate(d.tool_calls)]
          if delta or d.finish_reason is not None:
            chunk: dict[str, Any] = {
              "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
              "choices": [{"index": 0, "delta": delta, "finish_reason": d.finish_reason}],
            }
            if d.finish_reason is not None and include_usage:
              chunk["usage"] = _usage_obj(last_prompt, last_comp, last_cached)
            writer.write(_sse_chunk(chunk))
            await writer.drain()
      except (ConnectionResetError, BrokenPipeError):
        return
      except Exception as e:
        writer.write(_sse_chunk({"error": {"message": str(e), "type": "server_error"}}))
        await writer.drain()
      await self._end_sse(writer)
      return

    # Non-streaming response
    content_parts: list[str] = []
    reason_parts: list[str] = []
    tool_calls: list[dict[str, Any]] | None = None
    finish_reason = "stop"
    last_prompt, last_cached, last_comp = len(prompt_ids), 0, 0

    async for d in self.engine.generate(req_id, prompt_ids, params, parser=parser):
      if d.text: content_parts.append(d.text)
      if d.reasoning: reason_parts.append(d.reasoning)
      if d.tool_calls: tool_calls = d.tool_calls
      if d.finish_reason is not None: finish_reason = d.finish_reason
      last_prompt, last_cached, last_comp = d.prompt_tokens, d.cached_tokens, d.completion_tokens

    msg: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
    if reason_parts: msg["reasoning_content"] = "".join(reason_parts)
    if tool_calls: msg["tool_calls"] = tool_calls

    await self._send_json(writer, 200, {
      "id": req_id,
      "object": "chat.completion",
      "created": created,
      "model": model_id,
      "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
      "usage": _usage_obj(last_prompt, last_comp, last_cached),
    })

  # ---- /v1/completions ----

  async def _handle_completions(self, writer: asyncio.StreamWriter, body: dict[str, Any]):
    if not isinstance(body, dict):
      raise ValueError("Request body must be a JSON object")
    raw_prompt = body.get("prompt", "")
    if isinstance(raw_prompt, list) and raw_prompt and all(type(t) is int for t in raw_prompt):
      prompt_ids = [int(t) for t in raw_prompt]
    elif isinstance(raw_prompt, str):
      prompt_ids = self.engine.backend.encode(raw_prompt)
    elif isinstance(raw_prompt, list) and len(raw_prompt) == 1 and isinstance(raw_prompt[0], str):
      prompt_ids = self.engine.backend.encode(raw_prompt[0])
    else:
      raise ValueError("`prompt` must be a string or list of token IDs")

    stream = bool(body.get("stream", False))
    params = _parse_sampling(body)
    self.engine.validate_request(prompt_ids, params)
    req_id = f"cmpl-{uuid.uuid4().hex[:16]}"
    created = int(time.time())
    model_id = self.engine.backend.model_id

    if stream:
      await self._start_sse(writer)
      try:
        async for d in self.engine.generate(req_id, prompt_ids, params):
          if d.text or d.finish_reason is not None:
            writer.write(_sse_chunk({
              "id": req_id, "object": "text_completion", "created": created, "model": model_id,
              "choices": [{"index": 0, "text": d.text, "finish_reason": d.finish_reason}],
            }))
            await writer.drain()
      except (ConnectionResetError, BrokenPipeError):
        return
      except Exception as e:
        writer.write(_sse_chunk({"error": {"message": str(e), "type": "server_error"}}))
        await writer.drain()
      await self._end_sse(writer)
      return

    parts: list[str] = []
    finish_reason = "stop"
    last_prompt, last_cached, last_comp = len(prompt_ids), 0, 0
    async for d in self.engine.generate(req_id, prompt_ids, params):
      if d.text: parts.append(d.text)
      if d.finish_reason is not None: finish_reason = d.finish_reason
      last_prompt, last_cached, last_comp = d.prompt_tokens, d.cached_tokens, d.completion_tokens

    await self._send_json(writer, 200, {
      "id": req_id,
      "object": "text_completion",
      "created": created,
      "model": model_id,
      "choices": [{"index": 0, "text": "".join(parts), "finish_reason": finish_reason}],
      "usage": _usage_obj(last_prompt, last_comp, last_cached),
    })
