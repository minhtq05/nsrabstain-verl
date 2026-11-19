"""Instruction-following check for the abstain / forced prompts, on a small random subset of TriviaQA train.

No pools, probing or splits: questions come straight from the HF dataset (same loader + alias filter as
data/prepare_data.py), so this can run before the data pipeline.

  sample   draw N random TriviaQA-train questions -> verl-format parquet (for eval/generate.py)
  report   format metrics for one or more generate.py outputs:
             truncation (hit max_tokens); exactly one closed \\boxed{} (one_box); boxed answer <= MAX_ANSWER_WORDS (5)
             normalized words (box_le_cap); reasoning before the box is <= 1 sentence (heuristic split on . ! ?, so abbreviations such
             as "U.S." over-count); text after the box; exact boxed "I don't know"; hedges (boxed answer
             contains "I don't know" but is not exactly it); grader label mix; response length; examples

Run by slurm/probe_dev.sbatch.
"""

import argparse
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "data"))

from nsrqa.grader import (  # noqa: E402
    ABSTAIN, ABSTAIN_NORMALIZED, CORRECT, MAX_ANSWER_WORDS, WRONG, extract_boxed, normalize,
)

_BOX = re.compile(r"\\boxed\s*\{")
_SENT_END = re.compile(r"(?<=[.!?])\s+")
FORMAT_KEYS = ("truncated", "one_box", "box_le_cap", "le1_sentence", "text_after_box", "exact_idk", "hedge_idk")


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
    truncated = finish_reason == "length" if finish_reason else (n_tokens is not None and n_tokens >= max_tokens)
    boxed = extract_boxed(t)
    ans = normalize(boxed) if boxed is not None else ""
    m = _BOX.search(t)
    reasoning = t[: m.start()].strip() if m else t
    after = t[t.rfind("}") + 1 :].strip(" \t\n$).") if boxed is not None else ""
    n_sent = len([s for s in _SENT_END.split(reasoning) if s.strip()])
    return {
        "truncated": bool(truncated),
        "one_box": boxed is not None,
        "box_le_cap": boxed is not None and 0 < len(ans.split()) <= MAX_ANSWER_WORDS,
        "le1_sentence": n_sent <= 1,
        "text_after_box": bool(after),
        "exact_idk": ans == ABSTAIN_NORMALIZED,
        "hedge_idk": ABSTAIN_NORMALIZED in ans and ans != ABSTAIN_NORMALIZED,
        "words": len(t.split()),
        "answer": boxed,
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
        "format": {k: rate(k) for k in FORMAT_KEYS},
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
                  ("no single closed box", [x for x in rows if not x["one_box"]]),
                  (f"box > {MAX_ANSWER_WORDS} words or reasoning > 1 sentence",
                   [x for x in rows if x["one_box"] and not (x["box_le_cap"] and x["le1_sentence"])]),
                  ("hedge with I don't know", [x for x in rows if x["hedge_idk"]]))
        for name, pool in groups:
            if not pool:
                continue
            print(f"--- examples ({name}, {len(pool)} total)")
            for i in rng.permutation(len(pool))[: args.examples]:
                x = pool[i]
                print(f"  Q: {x['question']}\n  gold: {x['aliases']}  label={x['label']}  tokens={x['n_tokens']}  "
                      f"boxed={x['answer']!r}\n  A: {x['text'].strip()!r}\n")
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
