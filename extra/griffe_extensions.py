import ast
from pathlib import Path
import griffe

_ROOT = Path(__file__).resolve().parents[1]
_SKIP_DIRS = (_ROOT / "tinybh/autogen", _ROOT / "tinygrad")


class SkipAutogen(griffe.Extension):
  def on_module_node(self, *, node, agent, **kwargs):
    # Skip generated hardware bindings and vendored tinygrad during AST collection.
    if isinstance(node, ast.Module):
      parents = agent.filepath.resolve().parents
      if any(skip in parents for skip in _SKIP_DIRS):
        node.body.clear()
