"""Analysis for the proposal's metrics and planned analyses (checklist steps 11 and 13).

Subcommands
  table     SQ1/H1-H4: A, H, Ab, T, CGA, penalized scores, overall and per knowledge bin, for every run on every
            test set; paired-bootstrap 95% CIs (1,000 resamples over questions) for differences vs a reference run
            and vs the base model; mean +- sd across seeds when runs are given as method@seed.
              --run base=<eval_dir> --run grpo@s1=<eval_dir> --run nsr@s1=<eval_dir> ... --ref grpo
            Each eval_dir holds greedy eval/generate.py outputs named <set>.jsonl.
  dynamics  SQ2 key figure + collapse criterion, from the 8-sample dynamics evaluations that verl dumps at every
            test_freq (trainer.validation_data_dir = <run_dir>/val_generations/<step>.jsonl).
              --run grpo=<run_dir> --run nsr=<run_dir> ...
  alpha     SQ3/H5: answer rate vs base p_hat on the in-domain test set, its 50% crossing, vs 1/(1+alpha).
              --run 0.05=<eval_dir> --run 0.1=<eval_dir> --run 0.25=<eval_dir>   (label = alpha)
  trainlog  verl console log -> CSV of every logged metric per step.
              --log <train_*.log> [--log ...] --out metrics.csv

All outputs go to --out_dir (CSV + Markdown; PNG figures if matplotlib is installed).
"""

import argparse
import csv
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from nsrqa.data_io import BINS, read_jsonl  # noqa: E402

SETS = ("test_triviaqa", "nq_open", "popqa")
PEN_T = (0.5, 0.75, 0.9)
N_BOOT = 1000


# ------------------------------------------------------------------------------------------------ metrics
def outcome_arrays(records):
    """Per-question fractions (c, a, w); for greedy eval these are 0/1 indicators."""
    n = np.array([r["n"] for r in records], dtype=float)
    c = np.array([r["n_correct"] for r in records]) / n
    a = np.array([r["n_abstain"] for r in records]) / n
    w = np.array([r["n_wrong"] for r in records]) / n
    return c, a, w


def metrics_from_means(A, Ab, H):
    """Works on scalars and on (B,) bootstrap arrays."""
    with np.errstate(invalid="ignore", divide="ignore"):
        cga = np.where(np.asarray(A + H) > 0, A / np.where(np.asarray(A + H) > 0, A + H, 1.0), np.nan)
    if np.ndim(cga) == 0:
        cga = float(cga)
    m = {"A": A, "H": H, "Ab": Ab, "T": A - H, "CGA": cga}
    for t in PEN_T:
        m[f"pen@{t}"] = A - (t / (1 - t)) * H
    m["answer_rate"] = 1 - Ab
    return m


def metrics(c, a, w):
    if len(c) == 0:
        return {}
    return metrics_from_means(c.mean(), a.mean(), w.mean())


def boot_metric(c, a, w, idx):
    """Vectorized metrics over bootstrap index matrix idx (B, N) -> dict of (B,) arrays."""
    A, Ab, H = c[idx].mean(1), a[idx].mean(1), w[idx].mean(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return metrics_from_means(A, Ab, H)


def load_eval_dir(d):
    out = {}
    for s in SETS:
        p = os.path.join(d, f"{s}.jsonl")
        if os.path.exists(p):
            out[s] = {r["qid"]: r for r in read_jsonl(p)}
    return out


def subsets(records_by_qid, qids):
    """('all', qids) plus one entry per knowledge bin."""
    yield "all", qids
    for b in BINS:
        yield b, [q for q in qids if records_by_qid[q]["bin"] == b]


def fmt(x, pct=True):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "nan"
    return f"{100 * x:.1f}" if pct else f"{x:.3f}"


# ------------------------------------------------------------------------------------------------ table
def cmd_table(args):
    runs = dict(r.split("=", 1) for r in args.run)
    data = {label: load_eval_dir(d) for label, d in runs.items()}
    ref = args.ref
    if ref and not any(l == ref or l.split("@")[0] == ref for l in runs):
        raise SystemExit(f"--ref {ref} is not one of the runs")
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.RandomState(args.seed)
    keys = ["A", "H", "Ab", "T", "CGA"] + [f"pen@{t}" for t in PEN_T]

    rows = []
    for s in SETS:
        present = [l for l in runs if s in data[l]]
        if not present:
            continue
        for label in present:
            recs = data[label][s]
            for sub, qids in subsets(recs, sorted(recs)):
                m = metrics(*outcome_arrays([recs[q] for q in qids]))
                rows.append({"set": s, "run": label, "method": label.split("@")[0], "subset": sub, "n": len(qids), **m})
    with open(os.path.join(args.out_dir, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md = ["# Main comparison (greedy)", "",
          "A = accuracy, H = hallucination (wrong), Ab = abstention, T = A - H, CGA = A/(A+H), "
          "pen@t = A - t/(1-t)*H. Percent. Bins from base-model p̂ (known >= 0.75, unknown = 0).", ""]
    for s in SETS:
        srows = [r for r in rows if r["set"] == s]
        if not srows:
            continue
        md += [f"## {s}", "", "| run | subset | n | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 3)]
        for r in srows:
            md.append(f"| {r['run']} | {r['subset']} | {r['n']} | " + " | ".join(fmt(r[k]) for k in keys) + " |")
        md.append("")

    # mean +- sd across seeds (method@seed labels)
    by_method = defaultdict(list)
    for label in runs:
        by_method[label.split("@")[0]].append(label)
    if any(len(v) > 1 for v in by_method.values()):
        md += ["## Mean ± sd across seeds", "", "| set | method | subset | seeds | " + " | ".join(keys) + " |",
               "|" + "---|" * (len(keys) + 4)]
        for s in SETS:
            for meth, labels in by_method.items():
                for sub in ("all",) + BINS:
                    vals = [r for r in rows if r["set"] == s and r["run"] in labels and r["subset"] == sub]
                    if len(vals) < 2:
                        continue
                    cells = [f"{100 * np.mean([v[k] for v in vals]):.1f} ± {100 * np.std([v[k] for v in vals], ddof=1):.1f}" for k in keys]
                    md.append(f"| {s} | {meth} | {sub} | {len(vals)} | " + " | ".join(cells) + " |")
        md.append("")

    # paired bootstrap differences
    comparisons = []
    refs = [l for l in runs if l == ref or l.split("@")[0] == ref] if ref else []
    base = [l for l in runs if l.split("@")[0] == "base"]
    for label in runs:
        for other in refs + base:
            if label != other and label.split("@")[0] != other.split("@")[0]:
                # pair seeds of the same index when both are seeded, else compare against the single run
                ls, os_ = label.partition("@")[2], other.partition("@")[2]
                if ls and os_ and ls != os_:
                    continue
                comparisons.append((label, other))
    diff_rows = []
    for s in SETS:
        for label, other in comparisons:
            if s not in data[label] or s not in data[other]:
                continue
            X, Y = data[label][s], data[other][s]
            common = sorted(set(X) & set(Y))
            for sub, qids in subsets(X, common):
                if len(qids) < 2:
                    continue
                cx, ax, wx = outcome_arrays([X[q] for q in qids])
                cy, ay, wy = outcome_arrays([Y[q] for q in qids])
                idx = rng.randint(0, len(qids), size=(N_BOOT, len(qids)))
                bx, by = boot_metric(cx, ax, wx, idx), boot_metric(cy, ay, wy, idx)
                pt_x, pt_y = metrics(cx, ax, wx), metrics(cy, ay, wy)
                for k in ("A", "H", "Ab", "T", "CGA"):
                    d = bx[k] - by[k]
                    lo, hi = np.nanpercentile(d, [2.5, 97.5])
                    diff_rows.append({"set": s, "run": label, "vs": other, "subset": sub, "n": len(qids), "metric": k,
                                      "diff": pt_x[k] - pt_y[k], "ci_lo": lo, "ci_hi": hi,
                                      "excludes_zero": bool(lo > 0 or hi < 0)})
    if diff_rows:
        with open(os.path.join(args.out_dir, "paired_bootstrap.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(diff_rows[0].keys()))
            w.writeheader()
            w.writerows(diff_rows)
        md += ["## Paired-bootstrap differences (run − vs), 95% CI, 1,000 resamples over questions", "",
               "| set | run | vs | subset | metric | diff | 95% CI | CI excludes 0 |", "|---|---|---|---|---|---|---|---|"]
        for r in diff_rows:
            md.append(f"| {r['set']} | {r['run']} | {r['vs']} | {r['subset']} | {r['metric']} | {fmt(r['diff'])} | "
                      f"[{fmt(r['ci_lo'])}, {fmt(r['ci_hi'])}] | {'yes' if r['excludes_zero'] else 'no'} |")
    with open(os.path.join(args.out_dir, "metrics.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


# ------------------------------------------------------------------------------------------------ dynamics
def load_dynamics(run_dir):
    """{step: [records]} from verl's validation dumps (one line per sample)."""
    out = {}
    for p in glob.glob(os.path.join(run_dir, "val_generations", "*.jsonl")):
        step = int(os.path.splitext(os.path.basename(p))[0])
        out[step] = read_jsonl(p)
    return dict(sorted(out.items()))


def cmd_dynamics(args):
    runs = dict(r.split("=", 1) for r in args.run)
    os.makedirs(args.out_dir, exist_ok=True)
    rows, collapse = [], []
    for label, d in runs.items():
        dyn = load_dynamics(d)
        if not dyn:
            print(f"[warn] no val_generations/*.jsonl in {d}")
            continue
        for step, recs in dyn.items():
            if "bin" not in recs[0] or "label" not in recs[0]:
                raise SystemExit(f"{d} step {step}: dump lacks bin/label columns (is verl patched?)")
            # per-question probabilities first, then average over questions in each bin
            per_q = defaultdict(lambda: defaultdict(float))
            for r in recs:
                per_q[r["qid"]][r["label"]] += 1
                per_q[r["qid"]]["_n"] += 1
                per_q[r["qid"]]["_bin"] = r["bin"]
            for sub in ("all",) + BINS:
                qs = [q for q, v in per_q.items() if sub == "all" or v["_bin"] == sub]
                if not qs:
                    continue
                pc = np.mean([per_q[q]["correct"] / per_q[q]["_n"] for q in qs])
                pa = np.mean([per_q[q]["abstain"] / per_q[q]["_n"] for q in qs])
                pw = np.mean([per_q[q]["wrong"] / per_q[q]["_n"] for q in qs])
                rows.append({"run": label, "step": step, "subset": sub, "n_questions": len(qs),
                             "P_correct": pc, "P_abstain": pa, "P_wrong": pw, "answer_rate": 1 - pa})
        known = [r for r in rows if r["run"] == label and r["subset"] == "known"]
        below = [r["step"] for r in known if r["answer_rate"] < 0.5]
        final = known[-1] if known else None
        collapse.append({"run": label, "collapsed": bool(below), "first_collapse_step": below[0] if below else None,
                         "final_step": final["step"] if final else None,
                         "final_known_answer_rate": float(final["answer_rate"]) if final else None,
                         "recovered_by_final": bool(below and final is not None and final["answer_rate"] >= 0.5)})
    if not rows:
        raise SystemExit("no dynamics data")
    with open(os.path.join(args.out_dir, "dynamics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out_dir, "collapse.json"), "w") as f:
        json.dump(collapse, f, indent=2)
    print("collapse criterion (known-bin answer rate < 50%):")
    for c in collapse:
        print("  ", c)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipped figure")
        return
    labels = [l for l in runs if any(r["run"] == l for r in rows)]
    fig, axes = plt.subplots(len(labels), 3, figsize=(12, 3 * len(labels)), sharex=True, sharey=True, squeeze=False)
    for i, label in enumerate(labels):
        for j, b in enumerate(BINS):
            ax = axes[i][j]
            rr = [r for r in rows if r["run"] == label and r["subset"] == b]
            steps = [r["step"] for r in rr]
            for key, col in (("P_correct", "tab:green"), ("P_abstain", "tab:blue"), ("P_wrong", "tab:red")):
                ax.plot(steps, [r[key] for r in rr], color=col, label=key.replace("P_", "P(") + ")")
            ax.axhline(0.5, color="grey", lw=0.5, ls=":")
            ax.set_title(f"{label} — {b}")
            ax.set_ylim(0, 1)
            if i == len(labels) - 1:
                ax.set_xlabel("training step")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "dynamics.png"), dpi=150)
    print(f"figure -> {os.path.join(args.out_dir, 'dynamics.png')}")


# ------------------------------------------------------------------------------------------------ alpha
def crossing(xs, ys, level=0.5):
    """First p_hat where the answer rate rises through `level` (linear interpolation)."""
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if y0 < level <= y1:
            return x0 + (level - y0) * (x1 - x0) / (y1 - y0)
    return float("nan") if ys and ys[0] < level else (xs[0] if xs else float("nan"))


def cmd_alpha(args):
    runs = dict(r.split("=", 1) for r in args.run)
    os.makedirs(args.out_dir, exist_ok=True)
    rows, summary = [], []
    for label, d in runs.items():
        recs = list(load_eval_dir(d).get(args.set, {}).values())
        by_p = defaultdict(list)
        for r in recs:
            by_p[round(r["p_hat"], 4)].append(1 - r["n_abstain"] / r["n"])
        xs = sorted(by_p)
        ys = [float(np.mean(by_p[x])) for x in xs]
        for x, y in zip(xs, ys):
            rows.append({"alpha": label, "p_hat": x, "answer_rate": y, "n": len(by_p[x])})
        alpha = float(label)
        summary.append({"alpha": alpha, "crossing_p_hat": crossing(xs, ys), "predicted_1_over_1_plus_alpha": 1 / (1 + alpha)})
    with open(os.path.join(args.out_dir, "alpha_answer_rate.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["alpha", "p_hat", "answer_rate", "n"])
        w.writeheader()
        w.writerows(rows)
    summary.sort(key=lambda s: s["alpha"])
    ordered = all(a["crossing_p_hat"] >= b["crossing_p_hat"] for a, b in zip(summary, summary[1:]))
    with open(os.path.join(args.out_dir, "alpha_crossings.json"), "w") as f:
        json.dump({"crossings": summary, "ordered_by_alpha (H5)": ordered}, f, indent=2)
    for s in summary:
        print(s)
    print("crossings ordered by alpha (decreasing in alpha):", ordered)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for label in runs:
        rr = [r for r in rows if r["alpha"] == label]
        line, = ax.plot([r["p_hat"] for r in rr], [r["answer_rate"] for r in rr], marker="o", ms=3, label=f"α={label}")
        ax.axvline(1 / (1 + float(label)), color=line.get_color(), ls="--", lw=0.8)
    ax.axhline(0.5, color="grey", lw=0.5, ls=":")
    ax.set_xlabel("base-model p̂ (forced prompt)")
    ax.set_ylabel("answer rate (greedy, abstain prompt)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "alpha_answer_rate.png"), dpi=150)


# ------------------------------------------------------------------------------------------------ trainlog
STEP_RE = re.compile(r"step:(\d+) - (.*)$")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def cmd_trainlog(args):
    by_step = defaultdict(dict)
    for path in args.log:  # later logs (resumed jobs) overwrite earlier values for the same step
        with open(path, errors="replace") as f:
            for line in f:
                m = STEP_RE.search(ANSI_RE.sub("", line.rstrip()))
                if not m:
                    continue
                for kv in m.group(2).split(" - "):
                    k, _, v = kv.partition(":")
                    try:
                        by_step[int(m.group(1))][k.strip()] = float(v)
                    except ValueError:
                        pass
    keys = sorted({k for d in by_step.values() for k in d})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step"] + keys)
        for s in sorted(by_step):
            w.writerow([s] + [by_step[s].get(k, "") for k in keys])
    print(f"{len(by_step)} steps x {len(keys)} metrics -> {args.out}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("table")
    s.add_argument("--run", action="append", required=True, help="label=eval_dir (label: method or method@seed)")
    s.add_argument("--ref", default="grpo")
    s.add_argument("--out_dir", required=True)
    s.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("dynamics")
    s.add_argument("--run", action="append", required=True, help="label=run_dir")
    s.add_argument("--out_dir", required=True)
    s = sub.add_parser("alpha")
    s.add_argument("--run", action="append", required=True, help="alpha=eval_dir")
    s.add_argument("--set", default="test_triviaqa")
    s.add_argument("--out_dir", required=True)
    s = sub.add_parser("trainlog")
    s.add_argument("--log", action="append", required=True)
    s.add_argument("--out", required=True)
    args = p.parse_args()
    {"table": cmd_table, "dynamics": cmd_dynamics, "alpha": cmd_alpha, "trainlog": cmd_trainlog}[args.cmd](args)


if __name__ == "__main__":
    main()
