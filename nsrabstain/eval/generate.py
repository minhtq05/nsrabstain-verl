"""Generate + grade with vLLM 0.8.3 (V0 engine, xformers, fp16 -- Titan RTX) on verl-format parquets.

One script for every offline generation in the study:
  knowledge probing (step 5):  --prompt forced   --n 16 --temperature 1.0
  base / final eval (step 6/11): --prompt abstain --n 1  --temperature 0      (greedy)
  grader audit sample (step 6):  --prompt abstain --n 1  --temperature 1.0 --limit 1000

Prompts are rebuilt from extra_info.question with nsrqa.prompts, through the tokenizer's chat template,
exactly as verl's RLHFDataset renders the training prompt.

Output: one jsonl line per question
  {qid, data_source, bin, p_hat, question, aliases, n, n_correct, n_abstain, n_wrong,
   n_truncated (samples that hit --max_tokens), n_no_box (no single closed box = format failure),
   preds[] (normalized boxed answer per sample, null without one; always kept, used for maj@k),
   responses[], labels[], n_tokens[], finish_reasons[] (only with --keep_responses 1)}

Data parallel: run one process per GPU with --shard i --num_shards K (see slurm/*.sbatch), then
`cat out.shard*.jsonl > out.jsonl`.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from nsrqa.data_io import read_rows  # noqa: E402
from nsrqa.grader import ABSTAIN, CORRECT, WRONG, classify, extract_boxed, normalize  # noqa: E402
from nsrqa.prompts import render  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="HF model dir (base model or merged checkpoint)")
    p.add_argument("--data", required=True, help="verl-format parquet")
    p.add_argument("--out", required=True, help="output jsonl (a .shard{i} suffix is added when sharded)")
    p.add_argument("--prompt", choices=["abstain", "forced"], default="abstain")
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--max_tokens", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="only the first N questions (0 = all)")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--max_model_len", type=int, default=512)
    p.add_argument("--keep_responses", type=int, default=1, help="0 = store only counts (smaller files)")
    args = p.parse_args()

    if args.temperature == 0 and args.n != 1:
        raise SystemExit("greedy decoding (--temperature 0) needs --n 1")
    assert os.environ.get("VLLM_USE_V1", "0") != "1", "VLLM_USE_V1=1 is not supported on Turing (cc 7.5)"

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    rows = read_rows(args.data)
    if args.limit:
        rows = rows[: args.limit]
    rows = rows[args.shard :: args.num_shards]
    out_path = args.out if args.num_shards == 1 else f"{args.out}.shard{args.shard}"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    print(f"[generate] {args.data}: {len(rows)} questions (shard {args.shard}/{args.num_shards}) -> {out_path}")

    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = [render(tok, r["extra_info"]["question"], args.prompt) for r in rows]

    llm = LLM(
        model=args.model,
        dtype="float16",
        tensor_parallel_size=1,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enable_chunked_prefill=False,
        seed=args.seed,
    )
    sp = SamplingParams(
        n=args.n,
        temperature=args.temperature,
        top_p=args.top_p if args.temperature > 0 else 1.0,
        max_tokens=args.max_tokens,
        seed=args.seed + args.shard,
    )
    t0 = time.time()
    outputs = llm.generate(prompts, sp, use_tqdm=True)
    dt = time.time() - t0

    totals = {CORRECT: 0, ABSTAIN: 0, WRONG: 0}
    n_truncated_total = 0
    n_no_box_total = 0
    with open(out_path, "w") as f:
        for r, o in zip(rows, outputs, strict=True):
            aliases = r["reward_model"]["ground_truth"]["target"]
            responses = [c.text for c in o.outputs]
            labels = [classify(t, aliases) for t in responses]
            boxed = [extract_boxed(t) for t in responses]
            preds = [None if b is None else normalize(b) for b in boxed]
            n_no_box = sum(b is None for b in boxed)
            n_no_box_total += n_no_box
            counts = {lab: labels.count(lab) for lab in (CORRECT, ABSTAIN, WRONG)}
            for k, v in counts.items():
                totals[k] += v
            # samples cut off at --max_tokens instead of ending with EOS / a stop token
            n_truncated = sum(c.finish_reason == "length" for c in o.outputs)
            n_truncated_total += n_truncated
            ex = r["extra_info"]
            rec = {
                "qid": ex["qid"],
                "data_source": r["data_source"],
                "bin": ex.get("bin", "none"),
                "p_hat": float(ex.get("p_hat", -1.0)),
                "question": ex["question"],
                "aliases": aliases,
                "n": len(labels),
                "n_correct": counts[CORRECT],
                "n_abstain": counts[ABSTAIN],
                "n_wrong": counts[WRONG],
                "n_truncated": n_truncated,
                "n_no_box": n_no_box,
                "preds": preds,
            }
            if args.keep_responses:
                rec["responses"] = responses
                rec["labels"] = labels
                rec["n_tokens"] = [len(c.token_ids) for c in o.outputs]
                rec["finish_reasons"] = [c.finish_reason for c in o.outputs]  # "length" = hit --max_tokens
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    n_tot = max(sum(totals.values()), 1)
    print(f"[generate] {len(rows)} questions x n={args.n} in {dt:.0f}s | "
          + " ".join(f"{k}={v / n_tot:.3f}" for k, v in totals.items())
          + f" | truncated (hit max_tokens={args.max_tokens}) {n_truncated_total}/{n_tot}"
          f" = {n_truncated_total / n_tot:.4f} | no box {n_no_box_total / n_tot:.4f}")


if __name__ == "__main__":
    main()
