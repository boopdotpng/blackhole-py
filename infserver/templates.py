"""Exact chat templates and streaming reasoning/tool-call parsers for Qwen 3.8 and Inkling 2 Mini."""
from __future__ import annotations
import json, re, uuid
from typing import Any
from infserver.backend import StreamParser


def _render_text_content(content: Any) -> str:
  if content is None: return ""
  if isinstance(content, str): return content
  if isinstance(content, list):
    out = []
    for item in content:
      if isinstance(item, str): out.append(item)
      elif isinstance(item, dict) and "text" in item: out.append(str(item["text"]))
    return "".join(out)
  return str(content)


# =============================================================================
# Qwen 3.8 (Qwen3.5 chat_template.jinja)
# =============================================================================

_QWEN_TOOL_REMINDER = (
  "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
  "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
  "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
  "</parameter>\n</function>\n</tool_call>\n\n"
  "<IMPORTANT>\nReminder:\n"
  "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
  "- Required parameters MUST be specified\n"
  "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
  "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
  "</IMPORTANT>"
)

_QWEN_EFFORT = {
  "xhigh": "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
  "medium": "",
  "low": "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
}


def format_qwen_chat(
  messages: list[dict[str, Any]],
  *,
  tools: list[dict[str, Any]] | None = None,
  enable_thinking: bool = True,
  reasoning_effort: str | float | None = None,
  add_generation_prompt: bool = True,
) -> str:
  if not messages: raise ValueError("No messages provided")
  out: list[str] = []

  reasoning_inst = ""
  if enable_thinking:
    eff = str(reasoning_effort or "xhigh").strip().lower()
    if eff == "high": eff = "xhigh"
    reasoning_inst = _QWEN_EFFORT.get(eff, _QWEN_EFFORT["xhigh"])

  has_sys = messages[0].get("role") == "system"
  sys_text = _render_text_content(messages[0].get("content")).strip() if has_sys else ""

  if tools:
    out.append("<|im_start|>system\n")
    if reasoning_inst: out.append(reasoning_inst + "\n\n")
    out.append("# Tools\n\nYou have access to the following functions:\n\n<tools>")
    for t in tools:
      out.append("\n" + json.dumps(t, ensure_ascii=False))
    out.append("\n</tools>" + _QWEN_TOOL_REMINDER)
    if sys_text: out.append("\n\n" + sys_text)
    out.append("<|im_end|>\n")
  elif sys_text or reasoning_inst:
    body = (reasoning_inst + "\n\n" + sys_text) if (reasoning_inst and sys_text) else (reasoning_inst or sys_text)
    out.append(f"<|im_start|>system\n{body}<|im_end|>\n")

  for idx, m in enumerate(messages):
    role = m.get("role", "user")
    content = _render_text_content(m.get("content")).strip()
    if role == "system":
      continue
    elif role == "user":
      out.append(f"<|im_start|>user\n{content}<|im_end|>\n")
    elif role == "assistant":
      rc = (m.get("reasoning_content") or "").strip() if isinstance(m.get("reasoning_content"), str) else ""
      if enable_thinking or rc:
        out.append(f"<|im_start|>assistant\n<think>\n{rc}\n</think>\n\n{content}")
      else:
        out.append(f"<|im_start|>assistant\n{content}")
      tcs = m.get("tool_calls") or []
      for ti, tc in enumerate(tcs):
        fn = tc.get("function", tc)
        name = fn.get("name", "")
        args = fn.get("arguments", {})
        if isinstance(args, str):
          try: args = json.loads(args)
          except Exception: args = {}
        prefix = ("\n\n" if content else "") if ti == 0 else "\n"
        out.append(f"{prefix}<tool_call>\n<function={name}>\n")
        if isinstance(args, dict):
          for k, v in args.items():
            v_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            out.append(f"<parameter={k}>\n{v_str}\n</parameter>\n")
        out.append("</function>\n</tool_call>")
      out.append("<|im_end|>\n")
    elif role == "tool":
      prev_role = messages[idx - 1].get("role") if idx > 0 else None
      next_role = messages[idx + 1].get("role") if idx + 1 < len(messages) else None
      if prev_role != "tool": out.append("<|im_start|>user")
      out.append(f"\n<tool_response>\n{content}\n</tool_response>")
      if next_role != "tool": out.append("<|im_end|>\n")

  if add_generation_prompt:
    out.append("<|im_start|>assistant\n")
    out.append("<think>\n" if enable_thinking else "<think>\n\n</think>\n\n")
  return "".join(out)


_QWEN_TC_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>\s*(.*?)\s*</function>\s*</tool_call>", re.S)
_QWEN_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def parse_qwen_tool_calls(text: str) -> tuple[str, list[dict[str, Any]] | None]:
  if "<tool_call>" not in text: return text, None
  calls = []
  for m in _QWEN_TC_RE.finditer(text):
    name, body = m.group(1).strip(), m.group(2)
    args: dict[str, Any] = {}
    for pm in _QWEN_PARAM_RE.finditer(body):
      pk, pv = pm.group(1).strip(), pm.group(2)
      try: args[pk] = json.loads(pv)
      except Exception: args[pk] = pv
    calls.append({
      "id": f"call_{uuid.uuid4().hex[:12]}",
      "type": "function",
      "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    })
  if not calls: return text, None
  clean = _QWEN_TC_RE.sub("", text).strip()
  return clean, calls


class QwenStreamParser(StreamParser):
  """Splits `<think>...</think>` into reasoning_content vs content, and buffers `<tool_call>` blocks."""
  def __init__(self, *, enable_thinking: bool = True):
    self._in_think = enable_thinking
    self._buf = ""
    self._in_tool = False
    self._tool_buf = ""
    self._strip_after_think = False

  def feed(self, text: str) -> tuple[str, str]:
    if not text: return "", ""
    if self._in_tool:
      self._tool_buf += text
      return "", ""
    self._buf += text
    content_out, reason_out = [], []

    if self._in_think:
      end_tag = "</think>"
      idx = self._buf.find(end_tag)
      if idx != -1:
        reason_out.append(self._buf[:idx])
        self._buf = self._buf[idx + len(end_tag):]
        self._in_think = False
        self._strip_after_think = True
      else:
        # Hold back potential partial `</think>` suffix
        hold = len(end_tag) - 1
        if len(self._buf) > hold:
          reason_out.append(self._buf[:-hold])
          self._buf = self._buf[-hold:]
        return "".join(content_out), "".join(reason_out)

    if self._strip_after_think:
      self._buf = self._buf.lstrip("\n")
      if self._buf: self._strip_after_think = False

    if not self._in_think and self._buf:
      tc_tag = "<tool_call>"
      idx = self._buf.find(tc_tag)
      if idx != -1:
        content_out.append(self._buf[:idx])
        self._tool_buf = self._buf[idx:]
        self._buf = ""
        self._in_tool = True
      else:
        hold = len(tc_tag) - 1
        if len(self._buf) > hold:
          content_out.append(self._buf[:-hold])
          self._buf = self._buf[-hold:]
    return "".join(content_out), "".join(reason_out)

  def finish(self) -> tuple[str, str, list[dict[str, Any]] | None]:
    c_out, r_out, calls = "", "", None
    if self._in_tool:
      self._tool_buf += self._buf
      self._buf = ""
      rem, calls = parse_qwen_tool_calls(self._tool_buf)
      if not calls: c_out = self._tool_buf
      elif rem: c_out = rem
    elif self._in_think:
      r_out = self._buf
    else:
      c_out = self._buf
    self._buf = self._tool_buf = ""
    return c_out, r_out, calls


# =============================================================================
# Inkling 2 Mini (nvfp4/chat_template.jinja)
# =============================================================================

_INKLING_EFFORT = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}
_INKLING_ROLE = {
  "user": "<|message_user|>",
  "assistant": "<|message_model|>",
  "system": "<|message_system|>",
  "tool": "<|message_tool|>",
}


def format_inkling_chat(
  messages: list[dict[str, Any]],
  *,
  tools: list[dict[str, Any]] | None = None,
  enable_thinking: bool = True,
  reasoning_effort: str | float | None = None,
  add_generation_prompt: bool = True,
) -> str:
  del add_generation_prompt  # Inkling's chat_template.jinja emits no trailing assistant header; model generates <|message_model|>.
  out: list[str] = []

  def emit_effort() -> str:
    if not enable_thinking:
      num = 0.0
    elif reasoning_effort is None:
      num = 0.9
    elif isinstance(reasoning_effort, str):
      num = _INKLING_EFFORT.get(reasoning_effort.strip().lower(), 0.9)
    else:
      num = max(0.0, min(0.99, float(reasoning_effort)))
    s = "0" if num == 0.0 else str(num)
    return f"<|message_system|><|content_text|>Thinking effort level: {s}<|end_message|>"

  if tools:
    specs = []
    for t in tools:
      fn = t.get("function", t)
      specs.append({
        "description": fn.get("description") or "",
        "name": fn["name"],
        "parameters": fn.get("parameters") or {},
        "type": t.get("type") or "function",
      })
    out.append("<|message_system|>tool_declare<|content_xml|>")
    out.append(json.dumps(specs, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
    out.append("<|end_message|>")

  effort_emitted = False
  for m in messages:
    role = m.get("role", "user")
    if role not in _INKLING_ROLE: raise ValueError(f"Unknown message role: {role}")
    if not effort_emitted and role != "system":
      out.append(emit_effort())
      effort_emitted = True
    header = _INKLING_ROLE[role]
    if role == "tool":
      if m.get("name"):
        header += str(m["name"])
      elif m.get("tool_call_id"):
        tcid = m["tool_call_id"]
        for prev in messages:
          if prev.get("role") == "assistant" and prev.get("tool_calls"):
            for tc in prev["tool_calls"]:
              if tc.get("id") == tcid and tc.get("function", {}).get("name"):
                header += str(tc["function"]["name"])
                break
    elif role == "assistant" and m.get("name"):
      header += str(m["name"])

    if role == "assistant" and m.get("reasoning_content"):
      out.append(f"{header}<|content_thinking|>{m['reasoning_content']}<|end_message|>")

    text = _render_text_content(m.get("content"))
    if text or not (role == "assistant" and (m.get("tool_calls") or m.get("reasoning_content"))):
      out.append(f"{header}<|content_text|>{text}<|end_message|>")

    if role == "assistant" and m.get("tool_calls"):
      for tc in m["tool_calls"]:
        fn = tc.get("function", tc)
        name = fn["name"]
        args = fn.get("arguments") or {}
        if isinstance(args, str):
          try: args = json.loads(args)
          except Exception: args = {}
        payload = json.dumps({"name": name, "args": args}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        out.append(f"<|message_model|>{name}<|content_invoke_tool_json|>{payload}<|end_message|>")

    if role == "assistant":
      out.append("<|content_model_end_sampling|>")

  if not effort_emitted:
    out.append(emit_effort())
  return "".join(out)


class InklingStreamParser(StreamParser):
  """Parses Inkling special tags (`<|content_thinking|>`, `<|content_text|>`, `<|content_invoke_tool_json|>`)."""
  _TAGS = (
    "<|message_model|>",
    "<|content_thinking|>",
    "<|content_text|>",
    "<|content_invoke_tool_json|>",
    "<|content_invoke_tool_text|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
  )

  def __init__(self):
    self._mode = "start"  # "start" | "header" | "thinking" | "text" | "tool_json"
    self._buf = ""
    self._tool_buf = ""
    self._tool_calls: list[dict[str, Any]] = []

  def _flush_tool(self):
    raw = self._tool_buf.strip()
    self._tool_buf = ""
    if not raw: return
    try:
      obj = json.loads(raw)
      name = obj.get("name", "")
      args = obj.get("args", {})
      self._tool_calls.append({
        "id": f"call_{uuid.uuid4().hex[:12]}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
      })
    except Exception:
      pass

  def feed(self, text: str) -> tuple[str, str]:
    if not text: return "", ""
    self._buf += text
    c_out, r_out = [], []
    max_tag = max(len(t) for t in self._TAGS)

    while self._buf:
      # Find earliest tag occurrence
      best_pos, best_tag = -1, ""
      for tag in self._TAGS:
        p = self._buf.find(tag)
        if p != -1 and (best_pos == -1 or p < best_pos):
          best_pos, best_tag = p, tag

      if best_pos == -1:
        # Hold back possible partial `<|...` tag (including a trailing lone `<`)
        lt = self._buf.rfind("<|")
        if lt != -1 and len(self._buf) - lt < max_tag:
          safe = lt
        elif self._buf.endswith("<"):
          safe = len(self._buf) - 1
        else:
          safe = len(self._buf)
        if safe == 0: break
        chunk, self._buf = self._buf[:safe], self._buf[safe:]
        if self._mode == "thinking": r_out.append(chunk)
        elif self._mode in ("text", "start"): c_out.append(chunk)
        elif self._mode == "tool_json": self._tool_buf += chunk
        break

      if best_pos > 0:
        chunk = self._buf[:best_pos]
        if self._mode == "thinking": r_out.append(chunk)
        elif self._mode in ("text", "start"): c_out.append(chunk)
        elif self._mode == "tool_json": self._tool_buf += chunk

      self._buf = self._buf[best_pos + len(best_tag):]
      if best_tag == "<|content_thinking|>":
        self._mode = "thinking"
      elif best_tag in ("<|content_text|>", "<|content_invoke_tool_text|>"):
        self._mode = "text"
      elif best_tag == "<|content_invoke_tool_json|>":
        self._mode = "tool_json"
        self._tool_buf = ""
      elif best_tag == "<|end_message|>":
        if self._mode == "tool_json": self._flush_tool()
        self._mode = "header"
      elif best_tag == "<|message_model|>":
        if self._mode == "tool_json": self._flush_tool()
        self._mode = "header"
      elif best_tag == "<|content_model_end_sampling|>":
        if self._mode == "tool_json": self._flush_tool()
        self._mode = "header"
        self._buf = ""
        break

    return "".join(c_out), "".join(r_out)

  def finish(self) -> tuple[str, str, list[dict[str, Any]] | None]:
    c_out, r_out = "", ""
    if self._buf:
      if self._mode == "thinking": r_out = self._buf
      elif self._mode in ("text", "start"): c_out = self._buf
      elif self._mode == "tool_json": self._tool_buf += self._buf
      self._buf = ""
    if self._mode == "tool_json": self._flush_tool()
    calls = self._tool_calls if self._tool_calls else None
    self._tool_calls = []
    return c_out, r_out, calls
