"""Checklist step 7 (real steps): verify logged advantages against logged rewards in verl's rollout dumps.

  python tests/check_rollout_dump.py --run_dir <exp_dir> --method grpo|nsr|wreinforce [--alpha 0.1]

For every dumped training step (<run_dir>/rollouts/<step>.jsonl: one line per completion with score, label,
advantage, qid, bin) it recomputes the expected advantage from the rewards and reports the max deviation.
GRPO groups are the 8 rollouts of a question within a step (same qid).
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

EPS = 1e-6  # verl's GRPO epsilon


def expected(method, alpha, scores, qids):
    s = np.asarray(scores, dtype=float)
    if method == "nsr":
        return np.minimum(s, 0)
    if method == "wreinforce":
        return alpha * np.maximum(s, 0) + np.minimum(s, 0)
    if method == "psr":
        return np.maximum(s, 0)
    groups = defaultdict(list)
    for i, q in enumerate(qids):
        groups[q].append(i)
    out = np.zeros_like(s)
    for idx in groups.values():
        g = s[idx]
        std = g.std(ddof=1) if len(g) > 1 else 1.0
        mean = g.mean() if len(g) > 1 else 0.0
        out[idx] = (g - mean) / (std + EPS)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--method", required=True, choices=["grpo", "nsr", "wreinforce", "psr"])
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--tol", type=float, default=1e-3)
    args = p.parse_args()

    files = sorted(glob.glob(os.path.join(args.run_dir, "rollouts", "*.jsonl")), key=lambda f: int(os.path.basename(f)[:-6]))
    if not files:
        raise SystemExit(f"no rollout dumps in {args.run_dir}/rollouts")
    worst = 0.0
    for f in files:
        recs = [json.loads(l) for l in open(f)]
        for k in ("score", "advantage", "qid", "label"):
            if k not in recs[0]:
                raise SystemExit(f"{f}: missing column {k!r} (is verl patched?)")
        s = [r["score"] for r in recs]
        adv = np.array([r["advantage"] for r in recs])
        exp = expected(args.method, args.alpha, s, [r["qid"] for r in recs])
        dev = float(np.max(np.abs(adv - exp)))
        worst = max(worst, dev)
        lab = defaultdict(int)
        for r in recs:
            lab[r["label"]] += 1
        pairs = sorted({(round(a, 3), round(b, 3)) for a, b in zip(s, adv)})[:8]
        print(f"step {os.path.basename(f)[:-6]:>4}: n={len(recs)} labels={dict(lab)} max|adv-expected|={dev:.2e} "
              f"(reward, advantage) pairs e.g. {pairs}")
    verdict = "PASS" if worst <= args.tol else "FAIL"
    print(f"[{verdict}] {args.method}: max deviation {worst:.2e} over {len(files)} steps")
    raise SystemExit(0 if verdict == "PASS" else 1)


if __name__ == "__main__":
    main()
