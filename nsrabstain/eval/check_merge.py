"""Check that the merged hf_final is the policy that was trained (DEVIATIONS 4.9).

dynamics  Compare the merged model's samples on the dynamics set (abstain prompt, T=1, n=8, the in-training
          validation settings) with the final step of the in-training dynamics (dynamics.csv). Per bin, every
          outcome rate must agree within --tol. Writes merge_check.json; exit code 1 on a mismatch.

    python eval/check_merge.py dynamics --samples $E/<exp>/dynamics_check.jsonl --dynamics $E/<exp>/dynamics.csv

weights   Static check of the merged weights (CPU): dtype, non-finite values, and how many elements differ from
          the base model as stored vs. after bf16 rounding (the share of the training update a bf16 merge
          would erase).

    python eval/check_merge.py weights --merged $RUNS/<exp>/hf_final --base $MODEL_DIR
"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict

BINS = ("known", "partial", "unknown")
OUTCOMES = (("correct", "P_correct"), ("abstain", "P_abstain"), ("wrong", "P_wrong"))


def check_dynamics(args):
    agg = defaultdict(lambda: defaultdict(int))
    with open(args.samples) as f:
        for line in f:
            d = json.loads(line)
            b = d["bin"]
            for k in ("n", "n_correct", "n_abstain", "n_wrong"):
                agg[b][k] += d[k]
    rows = list(csv.DictReader(open(args.dynamics)))
    step = max(int(r["step"]) for r in rows) if args.step < 0 else args.step
    ref = {r["subset"]: r for r in rows if int(r["step"]) == step}

    report = {"samples": args.samples, "dynamics": args.dynamics, "step": step, "tol": args.tol, "bins": {}}
    ok = True
    print(f"[check_merge] merged model vs in-training dynamics at step {step} (tol {args.tol})")
    print(f"  {'bin':8s} {'outcome':8s} {'merged':>7s} {'training':>8s} {'diff':>7s}")
    for b in BINS:
        if b not in agg or b not in ref:
            print(f"  {b}: missing in samples or dynamics.csv")
            ok = False
            continue
        n = agg[b]["n"]
        report["bins"][b] = {}
        for name, col in OUTCOMES:
            merged = agg[b][f"n_{name}"] / n
            train = float(ref[b][col])
            diff = merged - train
            bad = abs(diff) > args.tol
            ok &= not bad
            report["bins"][b][name] = {"merged": merged, "training": train, "diff": diff}
            print(f"  {b:8s} {name:8s} {merged:7.3f} {train:8.3f} {diff:+7.3f}{'  <-- MISMATCH' if bad else ''}")
    report["ok"] = ok
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
    print("[check_merge] PASS: hf_final reproduces the trained policy" if ok else
          "[check_merge] FAIL: hf_final does NOT reproduce the trained policy (merge dtype? stale hf_final?)")
    return 0 if ok else 1


def _tensors(model_dir):
    from safetensors import safe_open

    files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not files:
        raise SystemExit(f"no *.safetensors in {model_dir}")
    for fn in files:
        with safe_open(fn, framework="pt") as f:
            for k in f.keys():
                yield k, f.get_tensor(k)


def check_weights(args):
    import torch

    cfg = json.load(open(os.path.join(args.merged, "config.json")))
    print(f"[check_merge] {args.merged}: config torch_dtype = {cfg.get('torch_dtype')}")
    base = dict(_tensors(args.base)) if args.base else {}
    dtypes = defaultdict(int)
    n_tot = n_nonfinite = n_diff = n_diff_bf16 = 0
    for k, t in _tensors(args.merged):
        dtypes[str(t.dtype)] += t.numel()
        n_tot += t.numel()
        n_nonfinite += int((~torch.isfinite(t.float())).sum())
        if k in base:
            b = base[k].float()
            m = t.float()
            n_diff += int((m != b).sum())
            n_diff_bf16 += int((m.bfloat16().float() != b.bfloat16().float()).sum())
    print(f"  tensor dtypes (elements): {dict(dtypes)}")
    print(f"  non-finite values: {n_nonfinite}")
    ok = n_nonfinite == 0
    if base:
        print(f"  elements changed vs base, as stored:       {n_diff / n_tot:.4%}")
        print(f"  elements changed vs base, after bf16 round: {n_diff_bf16 / n_tot:.4%}"
              f"  ({1 - n_diff_bf16 / max(n_diff, 1):.1%} of the update erased by a bf16 merge)")
        ok &= n_diff > 0
        if n_diff == 0:
            print("  WARNING: merged weights are identical to the base model")
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dynamics")
    d.add_argument("--samples", required=True, help="generate.py output on dynamics.parquet (abstain, T=1, n=8)")
    d.add_argument("--dynamics", required=True, help="dynamics.csv from analyze.py collect")
    d.add_argument("--step", type=int, default=-1, help="training step to compare with (default: last)")
    d.add_argument("--tol", type=float, default=0.08,
                   help="max |merged - training| per bin and outcome (167 questions x 8 samples per bin; sampling "
                        "noise is ~0.03, the bf16-merge gaps seen before were 0.3-0.8)")
    d.add_argument("--out", default="", help="write the comparison as JSON")
    w = sub.add_parser("weights")
    w.add_argument("--merged", required=True)
    w.add_argument("--base", default="", help="base model dir (optional): measure the update a bf16 merge erases")
    args = p.parse_args()
    sys.exit(check_dynamics(args) if args.cmd == "dynamics" else check_weights(args))


if __name__ == "__main__":
    main()
