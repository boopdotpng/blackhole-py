"""CLI entrypoint for Qwen 3.8 27B:
  Offline check:   python3 -m infserver.models.qwen3_8_27b --check [--tp 2]
  Silicon verify:  python3 -m infserver.models.qwen3_8_27b --verify [--tp 2]
  Generate:        python3 -m infserver.models.qwen3_8_27b --prompt "The capital of France is" --tokens 64 --tp 2
"""
from __future__ import annotations
import argparse
from infserver.models.qwen3_8_27b.kernels import DEFAULT_WEIGHTS, WEIGHTS_ROOT
from infserver.models.qwen3_8_27b.model import Qwen3_8_27B, run_offline_check, verify_layers


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--check", action="store_true", help="100%% offline emit-lower all v4 kernels")
  ap.add_argument("--verify", action="store_true", help="verify layers 0 (GDN) & 3 (Full Attn) on silicon vs PyTorch")
  ap.add_argument("--tp", type=int, default=None, choices=(1, 2), help="tensor parallel degree (1 or 2)")
  ap.add_argument("--max-ctx", type=int, default=4096, help="maximum context length (multiple of 16, up to 262144)")
  ap.add_argument(
    "--weights",
    default=DEFAULT_WEIGHTS,
    help="pre-packed weight directory name under weights/qwen3.8-27b/ (default: bh_packed)",
  )
  ap.add_argument("--prompt", default="The capital of France is", help="input prompt text")
  ap.add_argument("--tokens", type=int, default=32, help="new tokens to generate")
  ap.add_argument("--temperature", type=float, default=0.0, help="sampling temperature (0 = exact greedy)")
  ap.add_argument("--top-k", type=int, default=0, help="top-k filtering (0 = disabled)")
  ap.add_argument("--top-p", type=float, default=1.0, help="nucleus top-p filtering (1.0 = disabled)")
  ap.add_argument("--min-p", type=float, default=0.0, help="min-p filtering relative to top-1 prob (0 = disabled)")
  ap.add_argument("--repetition-penalty", type=float, default=1.0, help="repetition penalty (1.0 = disabled)")
  ap.add_argument("--seed", type=int, default=None, help="RNG seed for stochastic sampling")
  args = ap.parse_args()

  if args.check:
    tps = (1, 2) if args.tp is None else (args.tp,)
    run_offline_check(tps=tps, max_ctx=args.max_ctx)
    return

  tp = 2 if args.tp is None else args.tp
  if args.verify:
    verify_layers(tp=tp, weights_name=args.weights)
    return

  from tokenizers import Tokenizer

  tok = Tokenizer.from_file(str(WEIGHTS_ROOT / "bf16/tokenizer.json"))
  prompt_ids = tok.encode(args.prompt).ids
  model = Qwen3_8_27B(tp=tp, max_ctx=args.max_ctx, weights_name=args.weights)
  gen_ids, stats = model.generate(
    prompt_ids,
    args.tokens,
    temperature=args.temperature,
    top_k=args.top_k,
    top_p=args.top_p,
    min_p=args.min_p,
    repetition_penalty=args.repetition_penalty,
    seed=args.seed,
  )
  print(f"\n{args.prompt}{tok.decode(gen_ids)}", flush=True)
  print(
    f"\nPrefill: {stats['prefill_tokens']} tok in {stats['prefill_s'] * 1e3:.1f} ms ({stats['prefill_tok_s']:.1f} tok/s) | "
    f"Decode: {stats['decode_ms']:.2f} ms/step ({1e3 / max(stats['decode_ms'], 1e-6):.1f} tok/s)",
    flush=True,
  )


if __name__ == "__main__":
  main()
