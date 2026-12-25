"""CLI entrypoint: `python3 -m infserver --model qwen38 --tp 2 --slots 4 --port 8000`."""
from __future__ import annotations
import argparse, asyncio, signal, sys
from infserver.backends import load_backend
from infserver.engine import Engine
from infserver.server import OpenAIServer


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  ap = argparse.ArgumentParser(
    prog="python3 -m infserver",
    description="Dirt-simple bare-stdlib Blackhole OpenAI-compatible inference server with RAM/SSD prefix cache.",
  )
  ap.add_argument("--model", required=True, choices=("qwen38", "inkling", "mock"), help="Model backend to load")
  ap.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
  ap.add_argument("--port", type=int, default=8000, help="TCP port (default: 8000)")
  ap.add_argument("--api-key", default=None, help="Optional Bearer API key")

  # Model options
  ap.add_argument("--tp", type=int, default=2, choices=(1, 2), help="Tensor parallel ranks for Qwen 3.8 (default: 2)")
  ap.add_argument("--slots", type=int, default=4, help="Concurrent sequence slots for batched models (default: 4)")
  ap.add_argument("--max-ctx", type=int, default=32768, help="Max context length in tokens (default: 32768)")
  ap.add_argument("--buckets", default="64,256,640,1280", help="Comma-separated prefill chunk buckets")
  ap.add_argument("--weights", default="mixed_bfp4mlp_bfp8down_bfp8attn", help="Qwen 3.8 weight preset")
  ap.add_argument("--bounce-mb", type=int, default=64, help="Pinned DMA bounce buffer MiB per card (default: 64)")

  # 3-tier prefix/session cache options
  ap.add_argument("--ram-cache-gb", type=float, default=24.0, help="Host RAM KV/state LRU cache budget in GiB (default: 24)")
  ap.add_argument("--ssd-cache-dir", default=None, help="Optional SSD directory for persistent KV/state spillover")
  ap.add_argument("--ssd-cache-gb", type=float, default=64.0, help="SSD KV/state LRU cache budget in GiB (default: 64)")
  ap.add_argument("--min-cache-tokens", type=int, default=64, help="Minimum prefix length to snapshot to RAM/SSD (default: 64)")
  ap.add_argument("--checkpoint-interval", type=int, default=4096, help="Mid-prefill checkpoint interval in tokens (0=off)")
  return ap.parse_args(argv)


async def _run(args: argparse.Namespace):
  buckets = tuple(int(x) for x in args.buckets.split(",") if x.strip())
  if args.model == "qwen38":
    kw = dict(tp=args.tp, slots=args.slots, max_ctx=args.max_ctx, prefill_buckets=buckets,
              weights_name=args.weights, bounce_mb=args.bounce_mb)
  elif args.model == "inkling":
    ink_chunks = tuple(b for b in buckets if b <= 256) or (64,)
    kw = dict(max_ctx=args.max_ctx, prefill_chunks=ink_chunks, bounce_mb=args.bounce_mb)
  else:
    kw = dict(slots=args.slots, max_ctx=args.max_ctx)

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
