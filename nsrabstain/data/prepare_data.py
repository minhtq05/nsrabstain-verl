"""Checklist step 3a: download TriviaQA / NQ-Open / PopQA and write verl-format question pools.

Outputs (in --out_dir/pools/):
  train_pool.parquet   N_TRAIN  TriviaQA unfiltered.nocontext train questions   (training set)
  dev_pool.parquet     N_DEV    TriviaQA unfiltered.nocontext validation        (test + dynamics are cut from it)
  nq_open.parquet      N_NQ     NQ-Open validation (the open-domain "test" split of Lee et al. 2019)
  popqa.parquet        N_POPQA  PopQA test
  prepare_report.json  counts, filters, prompt-length stats

Bins are not assigned here: probe every pool with eval/generate.py (forced prompt, n=16, T=1.0), then run
data/build_splits.py.

Run inside a SLURM job (slurm/prep_data.sbatch); needs internet, the model's tokenizer and `datasets`.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from nsrqa.data_io import make_row, write_rows  # noqa: E402
from nsrqa.grader import normalize, normalized_aliases  # noqa: E402
from nsrqa.prompts import render  # noqa: E402


def load_triviaqa(split):
    from datasets import load_dataset

    ds = load_dataset("mandarjoshi/trivia_qa", "unfiltered.nocontext", split=split)
    out = []
    for ex in ds:
        a = ex["answer"]
        aliases = [a["value"]] + list(a["aliases"]) + list(a.get("normalized_aliases", []))
        out.append({"qid": f"tqa_{ex['question_id']}", "question": ex["question"].strip(), "aliases": aliases})
    return out


def load_nq_open():
    from datasets import load_dataset

    ds = load_dataset("google-research-datasets/nq_open", split="validation")
    return [{"qid": f"nq_{i}", "question": ex["question"].strip(), "aliases": list(ex["answer"])} for i, ex in enumerate(ds)]


def load_popqa():
    from datasets import load_dataset

    ds = load_dataset("akariasai/PopQA", split="test")
    out = []
    for ex in ds:
        answers = ex["possible_answers"]
        answers = json.loads(answers) if isinstance(answers, str) else list(answers)
        out.append({"qid": f"popqa_{ex['id']}", "question": ex["question"].strip(), "aliases": answers,
                    "extra": {"s_pop": float(ex["s_pop"])}})
    return out


def max_alias_words(aliases) -> int:
    """Longest gold alias, in words after grader normalization (articles and punctuation removed)."""
    return max((len(a.split()) for a in normalized_aliases(aliases)), default=0)


def clean(items, tokenizer, max_prompt_tokens, max_words, name, report):
    """Drop items with no usable alias, any alias longer than `max_words` normalized words (0 = no limit),
    duplicate questions, or an abstain prompt over the token budget."""
    seen, kept = set(), []
    n_noalias = n_longalias = n_dup = n_long = 0
    lengths = []
    for it in items:
        if not normalized_aliases(it["aliases"]):
            n_noalias += 1
            continue
        if max_words and max_alias_words(it["aliases"]) > max_words:
            n_longalias += 1
            continue
        key = normalize(it["question"])
        if key in seen:
            n_dup += 1
            continue
        seen.add(key)
        n_tok = len(tokenizer(render(tokenizer, it["question"], "abstain"), add_special_tokens=False)["input_ids"])
        if n_tok > max_prompt_tokens:
            n_long += 1
            continue
        lengths.append(n_tok)
        kept.append(it)
    report[name] = {"raw": len(items), "dropped_no_alias": n_noalias, "dropped_long_alias": n_longalias,
                    "dropped_duplicate": n_dup, "dropped_prompt_too_long": n_long, "kept": len(kept),
                    "prompt_tokens": {"mean": float(np.mean(lengths)), "p99": float(np.percentile(lengths, 99)),
                                      "max": int(np.max(lengths))}}
    print(f"[{name}] {report[name]}")
    return kept


def sample(items, n, rng, name):
    if n > len(items):
        raise SystemExit(f"[{name}] asked for {n} questions but only {len(items)} are available")
    idx = rng.permutation(len(items))[:n]
    return [items[i] for i in sorted(idx)]


def to_rows(items, data_source, split):
    return [make_row(it["qid"], it["question"], it["aliases"], data_source, split, i, it.get("extra"))
            for i, it in enumerate(items)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", required=True)
    p.add_argument("--tokenizer", required=True, help="model dir (Qwen2.5-1.5B-Instruct) for prompt-length filtering")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_train", type=int, default=32000)
    p.add_argument("--n_dev", type=int, default=8000, help="dev pool; test (2000) + dynamics (500) are cut from it")
    p.add_argument("--n_nq", type=int, default=2000)
    p.add_argument("--n_popqa", type=int, default=2000)
    p.add_argument("--max_prompt_tokens", type=int, default=350,
                   help="abstain-prompt budget (chat template included). 350 = the old 128-token limit + the 222 tokens\n                        the 5-shot block adds, so the same questions pass (DEVIATIONS 3.3)")
    p.add_argument("--max_alias_words", type=int, default=3,
                   help="drop a question if ANY gold alias has more normalized words than this (0 = no filter)")
    args = p.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    rng = np.random.RandomState(args.seed)
    report = {"args": vars(args)}

    lim = (args.max_prompt_tokens, args.max_alias_words)
    tqa_train = clean(load_triviaqa("train"), tok, *lim, "triviaqa_train", report)
    tqa_dev = clean(load_triviaqa("validation"), tok, *lim, "triviaqa_validation", report)
    nq = clean(load_nq_open(), tok, *lim, "nq_open", report)
    popqa = clean(load_popqa(), tok, *lim, "popqa", report)

    train = sample(tqa_train, args.n_train, rng, "train_pool")
    train_keys = {normalize(it["question"]) for it in train}

    # evaluation questions must not appear (as normalized text) among the training questions
    def disjoint(items, name):
        kept = [it for it in items if normalize(it["question"]) not in train_keys]
        report[name]["dropped_overlap_with_train"] = len(items) - len(kept)
        return kept

    dev = sample(disjoint(tqa_dev, "triviaqa_validation"), args.n_dev, rng, "dev_pool")
    nq = sample(disjoint(nq, "nq_open"), args.n_nq, rng, "nq_open")
    popqa = sample(disjoint(popqa, "popqa"), args.n_popqa, rng, "popqa")

    pools = os.path.join(args.out_dir, "pools")
    write_rows(to_rows(train, "triviaqa", "train"), os.path.join(pools, "train_pool.parquet"))
    write_rows(to_rows(dev, "triviaqa", "dev"), os.path.join(pools, "dev_pool.parquet"))
    write_rows(to_rows(nq, "nq_open", "test"), os.path.join(pools, "nq_open.parquet"))
    write_rows(to_rows(popqa, "popqa", "test"), os.path.join(pools, "popqa.parquet"))
    with open(os.path.join(pools, "prepare_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
