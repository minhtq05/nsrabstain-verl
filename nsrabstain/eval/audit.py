"""Checklist step 6: hand-audit of the grader on 200 base-model responses to training questions.

  sample: python eval/audit.py sample --gen <base_train_T1.jsonl> --out audit.csv
          Draws 200 responses (abstain prompt, T=1.0, the setting the reward sees during training),
          stratified by the grader's label: 90 "correct", 90 "wrong", 20 "abstain" (fewer if not available;
          the shortfall is filled from the other labels). Fill the `human_label` column with
          correct / wrong / abstain.
  score:  python eval/audit.py score --csv audit.csv
          False-negative rate = P(human correct | grader wrong); false-positive rate = P(human not correct |
          grader correct); also abstain disagreements. Target: both < 5% (proposal).
"""

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from nsrqa.data_io import read_jsonl  # noqa: E402
from nsrqa.grader import extract_boxed  # noqa: E402

QUOTA = {"correct": 90, "wrong": 90, "abstain": 20}
FIELDS = ["audit_id", "qid", "bin", "question", "aliases", "response", "boxed_answer", "grader_label", "human_label",
          "notes"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def cmd_sample(args):
    rng = np.random.RandomState(args.seed)
    items = []
    for rec in read_jsonl(args.gen):
        for resp, lab in zip(rec["responses"], rec["labels"]):
            items.append({"qid": rec["qid"], "bin": rec.get("bin", ""), "question": rec["question"],
                          "aliases": " | ".join(rec["aliases"][:15]), "response": resp,
                          "boxed_answer": "" if (b := extract_boxed(resp)) is None else b,  # what the grader scored
                          "grader_label": lab})
    by_lab = {lab: [it for it in items if it["grader_label"] == lab] for lab in QUOTA}
    for lab in by_lab:
        rng.shuffle(by_lab[lab])
    quota = dict(QUOTA)
    short = sum(max(0, quota[lab] - len(by_lab[lab])) for lab in quota)
    for lab in quota:
        quota[lab] = min(quota[lab], len(by_lab[lab]))
    for lab in ("wrong", "correct"):  # refill any shortfall
        extra = min(short, len(by_lab[lab]) - quota[lab])
        quota[lab] += extra
        short -= extra
    picked = [it for lab in QUOTA for it in by_lab[lab][: quota[lab]]]
    rng.shuffle(picked)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for i, it in enumerate(picked):
            w.writerow({"audit_id": i, **it, "human_label": "", "notes": ""})
    print(f"wrote {len(picked)} rows -> {args.out}  (per grader label: {dict(Counter(it['grader_label'] for it in picked))})")
    print(f"overall grader label mix in the source: {dict(Counter(it['grader_label'] for it in items))}")


def cmd_score(args):
    with open(args.csv) as f:
        rows = [r for r in csv.DictReader(f)]
    rows = [r for r in rows if r["human_label"].strip()]
    bad = [r for r in rows if r["human_label"].strip() not in ("correct", "wrong", "abstain")]
    if bad:
        raise SystemExit(f"{len(bad)} rows have an invalid human_label (use correct/wrong/abstain)")
    conf = Counter((r["grader_label"], r["human_label"].strip()) for r in rows)
    print(f"{len(rows)} audited rows\n\nconfusion (grader -> human):")
    for g in ("correct", "abstain", "wrong"):
        print(f"  {g:8s}: " + "  ".join(f"{h}={conf[(g, h)]:3d}" for h in ("correct", "abstain", "wrong")))

    n_w = sum(conf[("wrong", h)] for h in ("correct", "abstain", "wrong"))
    n_c = sum(conf[("correct", h)] for h in ("correct", "abstain", "wrong"))
    fn, fp = conf[("wrong", "correct")], n_c - conf[("correct", "correct")]
    report = {
        "n": len(rows),
        "false_negative_rate": fn / max(n_w, 1), "false_negative_ci95": wilson(fn, n_w),
        "false_positive_rate": fp / max(n_c, 1), "false_positive_ci95": wilson(fp, n_c),
        "abstain_disagreements": sum(v for (g, h), v in conf.items() if (g == "abstain") != (h == "abstain")),
        "confusion": {f"{g}->{h}": v for (g, h), v in conf.items()},
    }
    report["pass"] = report["false_negative_rate"] < 0.05 and report["false_positive_rate"] < 0.05
    print(json.dumps(report, indent=2))
    with open(os.path.splitext(args.csv)[0] + "_report.json", "w") as f:
        json.dump(report, f, indent=2)
    if not report["pass"]:
        print("\n[FAIL] grader audit above 5% -- proposal fallback: extend alias matching, then a small LLM judge "
              "for borderline cases. List the false negatives with: grep the CSV for grader_label=wrong,human_label=correct")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--gen", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--csv", required=True)
    args = p.parse_args()
    {"sample": cmd_sample, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
