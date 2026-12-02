"""Inkling chat format: OpenAI messages -> prompt text (mirrors base/chat_template.jinja), and generated ids -> events."""
from __future__ import annotations

import json
import uuid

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


def render(messages: list[dict], tools: list[dict] | None, effort=None) -> str:
  j = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)  # noqa: E731
  if effort is None or (isinstance(effort, str) and not effort.strip()): num = 0.0
  elif isinstance(effort, str):
    s = effort.strip().lower()
    num = EFFORT[s] if s in EFFORT else float(s)
  else: num = float(effort)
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
  <|message_model|>[name]<|content_KIND|>payload<|end_message|> and stops at <|content_model_end_sampling|>.
  Text is detokenized incrementally (a few tokens per call, not the whole block)."""

  def __init__(self, tok):
    self.tok, self.kind, self.ids, self.ncalls = tok, "content", [], 0
    self.prefix = self.read = 0  # ids[prefix:read] decoded already; ids[read:] not yet emitted

  def _start(self, kind):
    self.kind, self.ids, self.prefix, self.read = kind, [], 0, 0

  def feed(self, t: int) -> list[tuple[str, object]]:
    if t == MSG_MODEL:
      self._start("header")
      return []
    if self.kind == "header" and t != END_MSG and self.tok.id_to_token(t).startswith("<|content_"):
      self._start(KINDS.get(t, "content"))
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
      elif self.read < len(self.ids):  # flush anything held back
        tail = self.tok.decode(self.ids[self.prefix:])[len(self.tok.decode(self.ids[self.prefix:self.read])):]
        if tail: ev = [(self.kind, tail)]
      self._start("content")
      return ev
    if self.kind == "header": return []
    self.ids.append(t)
    if self.kind == "tool": return []
    done = self.tok.decode(self.ids[self.prefix:self.read])
    text = self.tok.decode(self.ids[self.prefix:])
    if text.endswith("\ufffd") or len(text) <= len(done): return []  # hold a partial UTF-8 sequence
    self.prefix, self.read = self.read, len(self.ids)
    return [(self.kind, text[len(done):])]
