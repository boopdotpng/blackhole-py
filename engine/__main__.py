import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: this checkout's tinybh and examples

from engine.server import main  # noqa: E402

main()
