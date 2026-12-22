"""End-to-end Inkling 2 Mini text generation & benchmarking on blackhole-py."""
from __future__ import annotations
import argparse, base64, json, re, time
from pathlib import Path
import numpy as np
import tiktoken
from models.inkling.model import DEFAULT_CONFIG, DEFAULT_WEIGHTS, Inkling2Mini

TOKENIZER_DIR = Path("/home/boop/tenstorrent/weights/inkling-2-mini/nvfp4")

def load_tokenizer(path:Path=TOKENIZER_DIR) -> tiktoken.Encoding:
  ranks = {}
  for line in (path / "tiktoken/tokenizer.model").read_text().splitlines():
    if line:
      tok, rank = line.split()
      ranks[base64.b64decode(tok)] = int(rank)
  tc = json.loads((path / "tokenizer_config.json").read_text())
  special = {v["content"]: int(k) for k, v in tc["added_tokens_decoder"].items()}
  pat = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
  return tiktoken.Encoding(name="inkling2", pat_str=pat, mergeable_ranks=ranks, special_tokens=special)

def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--prompt", default="The capital of France is")
  ap.add_argument("--tokens", type=int, default=24)
  ap.add_argument("--max-ctx", type=int, default=1024)
  ap.add_argument("--no-jit", action="store_true")
  args = ap.parse_args()

  enc = load_tokenizer()
  prompt_ids = enc.encode(args.prompt, allowed_special="all")
  print(f"Prompt ({len(prompt_ids)} tokens): {args.prompt!r}", flush=True)

  model = Inkling2Mini(weights_path=DEFAULT_WEIGHTS, config_path=DEFAULT_CONFIG, max_ctx=args.max_ctx)
  eos = model.cfg.get("eos_token_id", 200006)
  seq, gen_ids, jit_times = list(prompt_ids), [], []

  t_start = time.perf_counter()
  for pos in range(len(prompt_ids) + args.tokens - 1):
    t0 = time.perf_counter()
    logits = model.step(seq[pos], pos, use_jit=not args.no_jit)
    dt = time.perf_counter() - t0
    if pos >= 2: jit_times.append(dt)
    if pos >= len(prompt_ids) - 1:
      nxt = int(np.argmax(logits))
      seq.append(nxt); gen_ids.append(nxt)
      top5 = np.argsort(-logits)[:5]
      top5_str = ", ".join(f"{enc.decode([int(k)])!r}({logits[k]:.2f})" for k in top5)
      print(f"  pos={pos:3d} ({dt*1000:6.2f} ms) -> {nxt:6d} {enc.decode([nxt])!r:14s} | top5: {top5_str}", flush=True)
      if nxt == eos: break
    else:
      print(f"  prefill pos={pos:3d} ({dt*1000:6.2f} ms) tok={seq[pos]} {enc.decode([seq[pos]])!r}", flush=True)

  if jit_times:
    med, mean = float(np.median(jit_times)), float(np.mean(jit_times))
    print(f"\nDecode speed (pos>=2, n={len(jit_times)}): median={med*1000:.2f} ms/tok ({1/med:.2f} tok/s), mean={mean*1000:.2f} ms/tok ({1/mean:.2f} tok/s)")
  print(f"Generated ({len(gen_ids)} tokens in {time.perf_counter() - t_start:.2f}s):\n{enc.decode(gen_ids)}")

if __name__ == "__main__": main()
