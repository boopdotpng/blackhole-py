import os, re, sys

def getenv(key:str, default=0): return type(default)(os.environ.get(key) or default)

# read on every use, so `os.environ["DEBUG"] = "3"` works at any point in a script, before or after `import tinybh`
def debug() -> int: return getenv("DEBUG", 0)

# ANSI color, only when stdout is a terminal (piping to a file or `less` gets plain text); NO_COLOR=1 turns it off
def use_color() -> bool: return sys.stdout.isatty() and not os.environ.get("NO_COLOR")
_CODES = {"black": 30, "red": 31, "green": 32, "yellow": 33, "blue": 34, "magenta": 35, "cyan": 36, "white": 37}
def colored(s:str, color:str|None=None, *, bold=False, dim=False, on:bool|None=None) -> str:
  if not (use_color() if on is None else on) or not (color or bold or dim): return s
  codes = ([str(_CODES[color.removeprefix("bright_")] + (60 if color.startswith("bright_") else 0))] if color else []) + \
          (["1"] if bold else []) + (["2"] if dim else [])
  return f"\x1b[{';'.join(codes)}m{s}\x1b[0m"
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
def ansistrip(s:str) -> str: return _ANSI.sub("", s)
def ansilen(s:str) -> int: return len(ansistrip(s))
def ljust(s:str, n:int) -> str: return s + " " * max(0, n - ansilen(s))
