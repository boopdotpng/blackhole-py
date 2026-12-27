"""CLI entrypoint: `python3 -m infserver --model qwen3.8-27b --tp 2 --port 8000`."""
from __future__ import annotations
import argparse, asyncio, signal, sys
from infserver.engine import Engine
from infserver.models import load_backend
from infserver.server import OpenAIServer

_QWEN_ALIASES = ("qwen3.8-27b", "qwen3_8_27b", "qwen3.8", "qwen38", "qwen")
_INKLING_ALIASES = ("inkling-2-mini", "inkling", "inkling2")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  ap = argparse.ArgumentParser(
    prog="python3 -m infserver",
    description="Dirt-simple bare-stdlib Blackhole OpenAI-compatible inference server with RAM/SSD prefix cache.",
  )
  ap.add_argument(
    "--model",
    required=True,
    choices=("qwen3.8-27b", "inkling-2-mini", "mock", "qwen3.8", "qwen", "inkling"),
    help="Model backend to load (qwen3.8-27b, inkling-2-mini, mock)",
  )
  ap.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
  ap.add_argument("--port", type=int, default=8000, help="TCP port (default: 8000)")
  ap.add_argument("--api-key", default=None, help="Optional Bearer API key")

  # Model options
  ap.add_argument("--tp", type=int, default=None, choices=(1, 2), help="Tensor parallel ranks (default: 2 for qwen3.8-27b, 1 for inkling-2-mini)")
  ap.add_argument("--slots", type=int, default=None, help="Concurrent sequence slots (default: backend-specific)")
  ap.add_argument("--max-ctx", type=int, default=None, help="Max context length in tokens (default: backend-specific)")
  ap.add_argument("--prefill-chunk", type=int, default=16, help="Prefill chunk size in tokens (default: 16)")
  ap.add_argument("--weights", default=None, help="Weight preset name (e.g. mixed_bfp4mlp_bfp8down_bfp8attn for qwen3.8-27b)")
  ap.add_argument("--bfp8", action="store_true", help="Quantize dense BF16 weights to BFP8 on-device (inkling-2-mini)")

  # 3-tier prefix/session cache options
  ap.add_argument("--ram-cache-gb", type=float, default=24.0, help="Host RAM KV/state LRU cache budget in GiB (default: 24)")
  ap.add_argument("--ssd-cache-dir", default=None, help="Optional SSD directory for persistent KV/state spillover")
  ap.add_argument("--ssd-cache-gb", type=float, default=64.0, help="SSD KV/state LRU cache budget in GiB (default: 64)")
  ap.add_argument("--min-cache-tokens", type=int, default=64, help="Minimum prefix length to snapshot to RAM/SSD (default: 64)")
  ap.add_argument("--checkpoint-interval", type=int, default=4096, help="Mid-prefill checkpoint interval in tokens (0=off)")
  return ap.parse_args(argv)


async def _run(args: argparse.Namespace):
  kw: dict = {}
  if args.model in _QWEN_ALIASES:
    kw["tp"] = 2 if args.tp is None else args.tp
    if args.max_ctx is not None: kw["max_ctx"] = args.max_ctx
    if args.weights is not None: kw["weights_name"] = args.weights
    kw["prefill_chunk_size"] = args.prefill_chunk
  elif args.model in _INKLING_ALIASES:
    kw["tp"] = 1 if args.tp is None else args.tp
    kw["bfp8_dense"] = args.bfp8
    if args.max_ctx is not None: kw["max_ctx"] = args.max_ctx
    kw["prefill_chunk_size"] = args.prefill_chunk
  else:
    if args.slots is not None: kw["slots"] = args.slots
    if args.max_ctx is not None: kw["max_ctx"] = args.max_ctx

  backend = load_backend(args.model, **kw)
  engine = Engine(
    backend,
    ram_cache_gb=args.ram_cache_gb,
    ssd_cache_dir=args.ssd_cache_dir,
    ssd_cache_gb=args.ssd_cache_gb,
    min_cache_tokens=args.min_cache_tokens,
    checkpoint_interval=args.checkpoint_interval,
  )
  server = OpenAIServer(engine, host=args.host, port=args.port, api_key=args.api_key)
  host, port = await server.start()
  print(
    f"infserver listening on http://{host}:{port} | model={backend.model_id} "
    f"slots={backend.max_slots} max_ctx={backend.max_ctx} "
    f"ram_cache={args.ram_cache_gb:.1f}GiB ssd_cache={args.ssd_cache_dir or 'off'}",
    flush=True,
  )

  stop_ev = asyncio.Event()
  loop = asyncio.get_running_loop()
  for sig in (signal.SIGINT, signal.SIGTERM):
    try: loop.add_signal_handler(sig, stop_ev.set)
    except NotImplementedError: pass

  try:
    await stop_ev.wait()
  finally:
    print("\nShutting down infserver...", flush=True)
    await server.stop()
    engine.close()


def main(argv: list[str] | None = None):
  args = parse_args(argv)
  try:
    asyncio.run(_run(args))
  except KeyboardInterrupt:
    sys.exit(0)


if __name__ == "__main__":
  main()
