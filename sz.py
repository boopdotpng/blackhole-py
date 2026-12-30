#!/usr/bin/env python3
import itertools, os, re, sys, token, tokenize

TOKEN_WHITELIST = {token.OP, token.NAME, token.NUMBER, token.STRING}
PY_EXTS = (".py",)
C_EXTS = (".c", ".h", ".cpp", ".hpp", ".inc")
LEAN_EXTS = (".lean",)
WEB_EXTS = (".js", ".html")
LD_EXTS = (".ld", ".ld.in")
ROOTS = ("tinybh", "fw", "lean")
EXTRA_ROOTS = ("tests", "infserver", "examples", "extra")
EXCLUDED_DIRS = ("tinybh/autogen", "fw/build", "lean/.lake")
CORE_PY_DIRS = {"tinybh", "tinybh/compiler", "tinybh/runtime"}
TOOLS_SIM_DIRS = {"tinybh/sim", "tinybh/tools"}

_C_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_C_TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[A-Za-z_]\w*|0[xX][0-9a-fA-F]+|\d+(?:\.\d+)?|[^\s\w]')
_LEAN_TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|[A-Za-z_][\w\']*|\d+(?:\.\d+)?|[^\s\w]')

def is_docstring(t):
  return t.type == token.STRING and t.string.startswith('"""') and t.line.strip().startswith('"""')

def _count_py(filepath):
  with tokenize.open(filepath) as f:
    tokens = [t for t in tokenize.generate_tokens(f.readline) if t.type in TOKEN_WHITELIST and not is_docstring(t)]
  return len(tokens), len({x for t in tokens for x in range(t.start[0], t.end[0] + 1)})

def _count_c(filepath):
  with open(filepath) as f: text = _C_BLOCK_COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), f.read())
  toks, lines = 0, 0
  for raw in text.splitlines():
    code = raw.split("//", 1)[0].strip()
    if not code: continue
    ts = _C_TOKEN.findall(code)
    if ts:
      toks += len(ts)
      lines += 1
  return toks, lines

def _strip_lean_blocks(text):
  out, i, n, depth = [], 0, len(text), 0
  while i < n:
    if text[i:i + 2] == "/-":
      depth += 1
      i += 2
    elif depth and text[i:i + 2] == "-/":
      depth -= 1
      i += 2
    else:
      if depth == 0 or text[i] == "\n": out.append(text[i])
      i += 1
  return "".join(out)

def _count_lean(filepath):
  with open(filepath) as f: text = _strip_lean_blocks(f.read())
  toks, lines = 0, 0
  for raw in text.splitlines():
    code = raw.split("--", 1)[0].strip()
    if not code: continue
    ts = _LEAN_TOKEN.findall(code)
    if ts:
      toks += len(ts)
      lines += 1
  return toks, lines

def _count_web(filepath):
  with open(filepath) as f: text = _HTML_COMMENT.sub("", _C_BLOCK_COMMENT.sub("", f.read()))
  toks, lines = 0, 0
  for raw in text.splitlines():
    line = raw.strip()
    if not line or line.startswith("//"): continue
    toks += len(line.split())
    lines += 1
  return toks, lines

def gen_stats(base_path=".", *, include_all=False):
  table = []
  roots = ROOTS + EXTRA_ROOTS if include_all else ROOTS
  for root_dir in roots:
    start = os.path.join(base_path, root_dir)
    if not os.path.isdir(start): continue
    for path, dirs, files in os.walk(start):
      rel_dir = os.path.relpath(path, base_path).replace("\\", "/")
      dirs[:] = [d for d in dirs if d != "__pycache__" and not any(f"{rel_dir}/{d}".startswith(ex) for ex in EXCLUDED_DIRS)]
      if any(rel_dir == ex or rel_dir.startswith(ex + "/") for ex in EXCLUDED_DIRS): continue
      for name in files:
        filepath = os.path.join(path, name)
        relfilepath = os.path.relpath(filepath, base_path).replace("\\", "/")
        if name.endswith(PY_EXTS): token_count, line_count = _count_py(filepath)
        elif name.endswith(C_EXTS + LD_EXTS): token_count, line_count = _count_c(filepath)
        elif name.endswith(LEAN_EXTS): token_count, line_count = _count_lean(filepath)
        elif root_dir == "tinybh" and name.endswith(WEB_EXTS): token_count, line_count = _count_web(filepath)
        else: continue
        if line_count > 0: table.append([relfilepath, line_count, token_count / line_count])
  return table

def _group_name(relpath):
  parts = relpath.rsplit("/", 1)[0].split("/")
  return "/".join(parts[:3 if parts[0] == "lean" else 2])

def gen_diff(table_old, table_new):
  old_map, new_map = {x[0]: x for x in table_old}, {x[0]: x for x in table_new}
  table = []
  for f in sorted(old_map.keys() | new_map.keys()):
    o, n = old_map.get(f), new_map.get(f)
    if o is None: table.append([n[0], n[1], n[1], n[2], n[2]])
    elif n is None: table.append([o[0], 0, -o[1], 0.0, -o[2]])
    elif n[1] != o[1] or n[2] != o[2]: table.append([n[0], n[1], n[1] - o[1], n[2], n[2] - o[2]])
  return table

def display_diff(diff): return f"+{diff}" if diff > 0 else str(diff)

def fmt_table(headers, rows, fmts):
  str_rows = [[format(v, f) if f else str(v) for v, f in zip(r, fmts)] for r in rows]
  widths = [max(len(h), *(len(r[i]) for r in str_rows)) for i, h in enumerate(headers)]
  align = [str.ljust if i == 0 else str.rjust for i in range(len(headers))]
  out = ["  ".join(align[i](headers[i], widths[i]) for i in range(len(headers)))]
  out.append("  ".join("-" * w for w in widths))
  out.extend("  ".join(align[i](r[i], widths[i]) for i in range(len(headers))) for r in str_rows)
  return "\n".join(out)

if __name__ == "__main__":
  args = [a for a in sys.argv[1:] if a != "--all"]
  include_all = "--all" in sys.argv[1:]
  if len(args) == 2:
    headers = ["Name", "Lines", "Diff", "Tokens/Line", "Diff"]
    table = gen_diff(gen_stats(args[0], include_all=include_all), gen_stats(args[1], include_all=include_all))
  elif len(args) == 1:
    headers = ["Name", "Lines", "Tokens/Line"]
    table = gen_stats(args[0], include_all=include_all)
  else:
    headers = ["Name", "Lines", "Tokens/Line"]
    table = gen_stats(".", include_all=include_all)

  if table:
    if len(args) == 2:
      print("### Changes")
      print("```")
      print(fmt_table(headers, sorted(table, key=lambda x: -x[1]), ("", "d", "+d", ".1f", "+.1f")) + "\n")
      print(f"\ntotal lines changes: {display_diff(sum(x[2] for x in table))}")
      print("```")
    else:
      print(fmt_table(headers, sorted(table, key=lambda x: -x[1]), ("", "d", ".1f")) + "\n")
      groups = sorted([(_group_name(x[0]), x[1], x[2]) for x in table])
      dir_sizes = {}
      for dir_name, _group in itertools.groupby(groups, key=lambda x: x[0]):
        group = list(_group)
        dir_sizes[dir_name] = sum(x[1] for x in group)
        print(f"{dir_name:30s} : {dir_sizes[dir_name]:6d} in {len(group):2d} files")
      print()
      py_core = sum(v for k, v in dir_sizes.items() if k in CORE_PY_DIRS)
      fw_lines = sum(v for k, v in dir_sizes.items() if k == "fw" or k.startswith("fw/"))
      verify_lines = sum(v for k, v in dir_sizes.items() if k == "tinybh/verify" or k == "lean" or k.startswith("lean/"))
      tools_sim = sum(v for k, v in dir_sizes.items() if k in TOOLS_SIM_DIRS)
      test_lines = sum(v for k, v in dir_sizes.items() if k == "tests" or k.startswith("tests/"))
      extra_lines = sum(v for k, v in dir_sizes.items() if any(k == r or k.startswith(r + "/") for r in EXTRA_ROOTS if r != "tests"))
      total_lines = sum(x[1] for x in table)
      print(f"    py core: {py_core:6d}  (tinybh + compiler + runtime)")
      print(f"         fw: {fw_lines:6d}")
      print(f"    core+fw: {py_core + fw_lines:6d}")
      v_py = dir_sizes.get("tinybh/verify", 0)
      print(f"verify+lean: {verify_lines:6d}  (tinybh/verify={v_py}, lean={verify_lines - v_py})")
      print(f"  tools+sim: {tools_sim:6d}")
      if include_all:
        print(f"      tests: {test_lines:6d}")
        print(f"     extras: {extra_lines:6d}  (infserver + examples + extra)")
      print(f"total lines: {total_lines:6d}")
      max_line_count = int(os.getenv("MAX_LINE_COUNT", "-1"))
      assert max_line_count == -1 or total_lines <= max_line_count, f"OVER {max_line_count} LINES"
