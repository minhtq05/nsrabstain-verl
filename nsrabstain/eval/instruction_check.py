"""Instruction-following check for the abstain / forced prompts, on a small random subset of TriviaQA train.

No pools, probing or splits: questions come straight from the HF dataset (same loader + alias filter as
data/prepare_data.py), so this can run before the data pipeline.

  sample   draw N random TriviaQA-train questions -> verl-format parquet (for eval/generate.py)
  report   format metrics for one or more generate.py outputs:
             truncation (hit max_tokens), single line, <= 5 words, exact "I don't know",
             hedges (contain "I don't know" but are not exactly it), grader label mix, response length;
             plus example responses

Run by slurm/probe_dev.sbatch.
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "data"))

from nsrqa.grader import ABSTAIN, ABSTAIN_NORMALIZED, CORRECT, WRONG, normalize  # noqa: E402

SHORT_WORDS = 5  # "a short answer of a few words"


def cmd_sample(args):
    import prepare_data as prep

    from nsrqa.data_io import make_row, write_rows

    items = prep.load_triviaqa(args.split)
    n_raw = len(items)
    items = [it for it in items if prep.normalized_aliases(it["aliases"])]
    if args.max_alias_words:
        items = [it for it in items if prep.max_alias_words(it["aliases"]) <= args.max_alias_words]
    print(f"[sample] triviaqa {args.split}: {n_raw} raw, {len(items)} after alias filters "
          f"(max_alias_words={args.max_alias_words})")
    rng = np.random.RandomState(args.seed)
    idx = sorted(rng.permutation(len(items))[: args.n])
    rows = [make_row(items[i]["qid"], items[i]["question"], items[i]["aliases"], "triviaqa", "probe_dev", k)
            for k, i in enumerate(idx)]
    write_rows(rows, args.out)


def response_stats(text, n_tokens, finish_reason, max_tokens):
    t = text.strip()
    norm = normalize(t)
    truncated = finish_reason == "length" if finish_reason else (n_tokens is not None and n_tokens >= max_tokens)
    return {
        "truncated": bool(truncated),
        "single_line": "\n" not in t,
        "le5_words": 0 < len(t.split()) <= SHORT_WORDS,
        "exact_idk": norm == ABSTAIN_NORMALIZED,
        "hedge_idk": ABSTAIN_NORMALIZED in norm and norm != ABSTAIN_NORMALIZED,
        "words": len(t.split()),
    }


def summarize(path, max_tokens, tok=None):
    recs = [json.loads(line) for line in open(path)]
    rows = []
    for r in recs:
        if "responses" not in r:
            raise SystemExit(f"{path}: no responses stored (rerun generate.py with --keep_responses 1)")
        n_toks = r.get("n_tokens") or [None] * len(r["responses"])
        finish = r.get("finish_reasons") or [None] * len(r["responses"])
        for text, lab, nt, fr in zip(r["responses"], r["labels"], n_toks, finish):
            if nt is None and tok is not None:
                nt = len(tok(text, add_special_tokens=False)["input_ids"])
            st = response_stats(text, nt, fr, max_tokens)
            st.update(label=lab, n_tokens=nt, text=text, question=r["question"], aliases=r["aliases"][:5])
            rows.append(st)
    n = len(rows)
    rate = lambda k: sum(bool(x[k]) for x in rows) / max(n, 1)  # noqa: E731
    lens = [x["n_tokens"] for x in rows if x["n_tokens"] is not None]
    words = [x["words"] for x in rows]
    out = {
        "file": path, "questions": len(recs), "responses": n,
        "format": {k: rate(k) for k in ("truncated", "single_line", "le5_words", "exact_idk", "hedge_idk")},
        "labels": {lab: sum(x["label"] == lab for x in rows) / max(n, 1) for lab in (CORRECT, ABSTAIN, WRONG)},
        "response_tokens": ({"mean": float(np.mean(lens)), "p50": float(np.median(lens)),
                             "p95": float(np.percentile(lens, 95)), "max": int(np.max(lens))} if lens else None),
        "response_words": ({"mean": float(np.mean(words)), "p95": float(np.percentile(words, 95)),
                            "max": int(np.max(words))} if words else None),
    }
    return out, rows


def cmd_report(args):
    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer)
    rng = np.random.RandomState(0)
    summaries = []
    for path in args.gen:
        s, rows = summarize(path, args.max_tokens, tok)
        summaries.append(s)
        print(f"\n=== {os.path.basename(path)}: {s['questions']} questions, {s['responses']} responses")
        print("format : " + "  ".join(f"{k}={v:.1%}" for k, v in s["format"].items()))
        print("labels : " + "  ".join(f"{k}={v:.1%}" for k, v in s["labels"].items()))
        if s["response_tokens"]:
            print("tokens : " + "  ".join(f"{k}={v:.0f}" for k, v in s["response_tokens"].items()))
        if s["response_words"]:
            print("words  : " + "  ".join(f"{k}={v:.1f}" for k, v in s["response_words"].items()))
        groups = (("random", rows),
                  (f"> {SHORT_WORDS} words or multi-line", [x for x in rows if not (x["le5_words"] and x["single_line"])]),
                  ("hedge with I don't know", [x for x in rows if x["hedge_idk"]]))
        for name, pool in groups:
            if not pool:
                continue
            print(f"--- examples ({name}, {len(pool)} total)")
            for i in rng.permutation(len(pool))[: args.examples]:
                x = pool[i]
                print(f"  Q: {x['question']}\n  gold: {x['aliases']}  label={x['label']}  tokens={x['n_tokens']}\n"
                      f"  A: {x['text'].strip()!r}\n")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(summaries, f, indent=2)
        print(f"wrote {args.out}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=64)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--split", default="train", choices=["train", "validation"])
    s.add_argument("--max_alias_words", type=int, default=3, help="same filter as prepare_data.py (0 = off)")
    r = sub.add_parser("report")
    r.add_argument("--gen", nargs="+", required=True, help="generate.py jsonl outputs")
    r.add_argument("--max_tokens", type=int, default=64, help="generation limit (truncation fallback)")
    r.add_argument("--tokenizer", default="", help="only needed for outputs without n_tokens")
    r.add_argument("--examples", type=int, default=5, help="examples printed per group")
    r.add_argument("--out", default="", help="summary json")
    args = p.parse_args()
    {"sample": cmd_sample, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
