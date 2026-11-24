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
  collect   copy a finished run's training-side data into its eval dir, so the eval dir alone feeds the report
            (and survives checkpoint pruning): dynamics.csv + collapse.json (from val_generations/) and
            train_metrics.csv (from logs/train_*.log).
              --run_dir <runs/exp> --out_dir <eval/exp>
  summary   one run's numbers in <eval_dir>/summary.json: greedy metrics per set and bin, format failures,
            pass@k (forced prompt, sampled) and maj@k (abstain prompt, sampled), collapse. Optionally logged to
            the run's MLflow run (eval/* metrics + artifacts).
              --eval_dir <eval/exp> [--mlflow_run_id_file <runs/exp/mlflow_run_id>] [--mlflow_run_name exp]

Sampled-eval files (eval/run_eval.sh): <set>.forced_n<N>.jsonl and <set>.abstain_n<N>.jsonl next to the greedy
<set>.jsonl. pass@k uses the unbiased estimator 1 - C(n-c, k)/C(n, k). maj@k: the most frequent normalized boxed
answer among k samples ("I don't know" is an answer; samples without a box do not vote; all k without a box =
wrong; ties split evenly), averaged over random k-subsets (all subsets for k = 1 and k = n).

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
from nsrqa.grader import ABSTAIN, CORRECT, WRONG, classify_normalized, extract_boxed, normalize  # noqa: E402
from nsrqa.grader import normalized_aliases  # noqa: E402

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


def format_failures(records):
    """Share of samples without exactly one closed box, and share cut off at the token limit (both graded wrong).
    Falls back to the stored responses for files written before n_no_box existed."""
    n = sum(r["n"] for r in records)
    if not n:
        return {"no_box": float("nan"), "truncated": float("nan")}
    if all("n_no_box" in r for r in records):
        nb = sum(r["n_no_box"] for r in records)
    elif all("responses" in r for r in records):
        nb = sum(extract_boxed(t) is None for r in records for t in r["responses"])
    else:
        nb = float("nan")
    return {"no_box": nb / n, "truncated": sum(r.get("n_truncated", 0) for r in records) / n}


def _preds(r):
    if "preds" in r:
        return r["preds"]
    if "responses" in r:
        return [None if (b := extract_boxed(t)) is None else normalize(b) for t in r["responses"]]
    raise SystemExit(f"record {r['qid']} has neither preds nor responses (re-run eval/generate.py)")


def pass_at_k(records, ks):
    """{k: (N,) per-question unbiased pass@k} for k <= n."""
    out = {}
    for k in ks:
        vals = []
        for r in records:
            n, c = r["n"], r["n_correct"]
            if k > n:
                break
            vals.append(1.0 - math.comb(n - c, k) / math.comb(n, k))
        else:
            out[k] = np.array(vals)
    return out


def _maj_outcome(sub_preds, label_of):
    votes = defaultdict(int)
    for p in sub_preds:
        if p is not None:
            votes[p] += 1
    if not votes:
        return {WRONG: 1.0}
    top = max(votes.values())
    winners = [p for p, v in votes.items() if v == top]
    res = defaultdict(float)
    for p in winners:
        res[label_of[p]] += 1.0 / len(winners)
    return res


def maj_at_k(records, ks, n_sub=32, seed=0):
    """{k: (N, 3) per-question expected (correct, abstain, wrong) of the maj@k answer} for k <= n."""
    rng = np.random.default_rng(seed)
    n_min = min(r["n"] for r in records)
    ks = [k for k in ks if k <= n_min]
    out = {k: np.zeros((len(records), 3)) for k in ks}
    for i, r in enumerate(records):
        preds = _preds(r)
        n = len(preds)
        gold = normalized_aliases(r["aliases"])
        label_of = {p: classify_normalized(p, gold) for p in set(preds) if p is not None}
        for k in ks:
            if k == n:
                subs = [range(n)]
            elif k == 1:
                subs = [[j] for j in range(n)]
            else:
                subs = [rng.choice(n, k, replace=False) for _ in range(n_sub)]
            acc = defaultdict(float)
            for sub in subs:
                for lab, w in _maj_outcome([preds[j] for j in sub], label_of).items():
                    acc[lab] += w
            out[k][i] = [acc[CORRECT] / len(subs), acc[ABSTAIN] / len(subs), acc[WRONG] / len(subs)]
    return out


def powers_of_two(n):
    return [2 ** i for i in range(int(math.log2(n)) + 1)] if n >= 1 else []


def sampled_file(eval_dir, s, prompt):
    """<eval_dir>/<set>.<prompt>_n<N>.jsonl (largest N if several)."""
    paths = glob.glob(os.path.join(eval_dir, f"{s}.{prompt}_n*.jsonl"))
    if not paths:
        return None
    return max(paths, key=lambda p: int(re.search(r"_n(\d+)\.jsonl$", p).group(1)))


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


def dynamics_rows(label, run_dir):
    """Per (step, subset) P(correct/abstain/wrong) and answer rate from the dynamics dumps, plus the collapse
    record (proposal, *Collapse criterion*). Returns ([], None) when the run has no dumps."""
    rows = []
    dyn = load_dynamics(run_dir)
    if not dyn:
        return rows, None
    for step, recs in dyn.items():
        if "bin" not in recs[0] or "label" not in recs[0]:
            raise SystemExit(f"{run_dir} step {step}: dump lacks bin/label columns (is verl patched?)")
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
                         "P_correct": float(pc), "P_abstain": float(pa), "P_wrong": float(pw),
                         "answer_rate": float(1 - pa)})
    known = [r for r in rows if r["subset"] == "known"]
    below = [r["step"] for r in known if r["answer_rate"] < 0.5]
    final = known[-1] if known else None
    collapse = {"run": label, "collapsed": bool(below), "first_collapse_step": below[0] if below else None,
                "final_step": final["step"] if final else None,
                "final_known_answer_rate": float(final["answer_rate"]) if final else None,
                "min_known_answer_rate": float(min(r["answer_rate"] for r in known)) if known else None,
                "recovered_by_final": bool(below and final is not None and final["answer_rate"] >= 0.5)}
    return rows, collapse


def write_csv(rows, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def cmd_dynamics(args):
    runs = dict(r.split("=", 1) for r in args.run)
    os.makedirs(args.out_dir, exist_ok=True)
    rows, collapse = [], []
    for label, d in runs.items():
        r, c = dynamics_rows(label, d)
        if c is None:
            print(f"[warn] no val_generations/*.jsonl in {d}")
            continue
        rows += r
        collapse.append(c)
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


def parse_train_logs(paths):
    """{step: {metric: value}} from verl console logs; later logs (resumed jobs) overwrite the same step."""
    by_step = defaultdict(dict)
    for path in paths:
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
    return by_step


def write_train_csv(by_step, out):
    keys = sorted({k for d in by_step.values() for k in d})
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step"] + keys)
        for s in sorted(by_step):
            w.writerow([s] + [by_step[s].get(k, "") for k in keys])
    print(f"{len(by_step)} steps x {len(keys)} metrics -> {out}")


def cmd_trainlog(args):
    write_train_csv(parse_train_logs(args.log), args.out)


def _job_order(path):
    """train_<jobid>.log in submission order (job ids grow), then mtime."""
    m = re.search(r"train_(\d+)\.log$", path)
    return (int(m.group(1)) if m else float("inf"), os.path.getmtime(path))


# ------------------------------------------------------------------------------------------------ collect
def cmd_collect(args):
    label = args.label or os.path.basename(os.path.normpath(args.run_dir))
    os.makedirs(args.out_dir, exist_ok=True)
    rows, collapse = dynamics_rows(label, args.run_dir)
    if collapse is None:
        print(f"[collect] no dynamics dumps in {args.run_dir}/val_generations")
    else:
        write_csv(rows, os.path.join(args.out_dir, "dynamics.csv"))
        with open(os.path.join(args.out_dir, "collapse.json"), "w") as f:
            json.dump(collapse, f, indent=2)
        print(f"[collect] dynamics: {len({r['step'] for r in rows})} steps; collapse: {collapse}")
    logs = sorted(glob.glob(os.path.join(args.run_dir, "logs", "train_*.log")), key=_job_order)
    if logs:
        write_train_csv(parse_train_logs(logs), os.path.join(args.out_dir, "train_metrics.csv"))
    else:
        print(f"[collect] no training logs in {args.run_dir}/logs")


# ------------------------------------------------------------------------------------------------ summary
def summarize_eval_dir(eval_dir, n_sub=32, seed=0):
    out = {"eval_dir": os.path.abspath(eval_dir), "greedy": {}, "format": {}, "pass_at_k": {}, "maj_at_k": {}}
    greedy = load_eval_dir(eval_dir)
    for s, recs in greedy.items():
        out["greedy"][s] = {}
        for sub, qids in subsets(recs, sorted(recs)):
            m = metrics(*outcome_arrays([recs[q] for q in qids]))
            out["greedy"][s][sub] = {"n": len(qids), **{k: float(v) for k, v in m.items()}}
        out["format"][s] = format_failures(list(recs.values()))
    for s in SETS:
        f = sampled_file(eval_dir, s, "forced")
        if f:
            recs = read_jsonl(f)
            out["pass_at_k"][s] = {"file": os.path.basename(f), "n_questions": len(recs),
                                   **{str(k): float(v.mean()) for k, v in pass_at_k(recs, powers_of_two(recs[0]["n"])).items()}}
        f = sampled_file(eval_dir, s, "abstain")
        if f:
            recs = read_jsonl(f)
            mk = maj_at_k(recs, powers_of_two(recs[0]["n"]), n_sub=n_sub, seed=seed)
            out["maj_at_k"][s] = {"file": os.path.basename(f), "n_questions": len(recs),
                                  **{str(k): dict(zip(("A", "Ab", "H"), map(float, v.mean(0)))) for k, v in mk.items()}}
    p = os.path.join(eval_dir, "collapse.json")
    if os.path.exists(p):
        with open(p) as fh:
            out["collapse"] = json.load(fh)
    return out


def _flat_eval_metrics(summ):
    m = {}
    for s, subs in summ["greedy"].items():
        for sub, vals in subs.items():
            for k in ("A", "H", "Ab", "T", "CGA"):
                m[f"eval/{s}/{sub}/{k}"] = vals[k]
    for s, v in summ["format"].items():
        for k, x in v.items():
            m[f"eval/{s}/format/{k}"] = x
    for s, v in summ["pass_at_k"].items():
        for k, x in v.items():
            if k.isdigit():
                m[f"eval/{s}/forced_pass_at_{k}"] = x
    for s, v in summ["maj_at_k"].items():
        for k, x in v.items():
            if k.isdigit():
                for key, val in x.items():
                    m[f"eval/{s}/abstain_maj_at_{k}/{key}"] = val
    c = summ.get("collapse")
    if c:
        m["dynamics/collapsed"] = float(c["collapsed"])
        m["dynamics/final_known_answer_rate"] = c["final_known_answer_rate"]
        if c["first_collapse_step"] is not None:
            m["dynamics/first_collapse_step"] = c["first_collapse_step"]
    return {k: float(v) for k, v in m.items() if v is not None and np.isfinite(v)}


def log_summary_to_mlflow(summ, eval_dir, id_file, run_name):
    """Attach eval metrics + artifacts to the training run (id from id_file), or to a new run named run_name
    whose id is then written to id_file. Best effort: any failure is reported, never fatal."""
    try:
        import mlflow

        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:////tmp/mlruns.db"))
        name = os.environ.get("MLFLOW_EXPERIMENT", "nsrabstain")
        exp = mlflow.get_experiment_by_name(name)
        exp_id = exp.experiment_id if exp else mlflow.create_experiment(
            name, artifact_location=os.environ.get("MLFLOW_ARTIFACT_LOCATION") or None)
        run_id = open(id_file).read().strip() if os.path.exists(id_file) else None
        kw = {"run_id": run_id} if run_id else {"experiment_id": exp_id, "run_name": run_name}
        with mlflow.start_run(**kw) as run:
            if not run_id:
                with open(id_file, "w") as f:
                    f.write(run.info.run_id + "\n")
            mlflow.set_tag("eval_dir", os.path.abspath(eval_dir))
            step = (summ.get("collapse") or {}).get("final_step") or 0
            mlflow.log_metrics(_flat_eval_metrics(summ), step=int(step))
            for a in ("summary.json", "collapse.json", "dynamics.csv"):
                if os.path.exists(os.path.join(eval_dir, a)):
                    mlflow.log_artifact(os.path.join(eval_dir, a), artifact_path="eval")
        print(f"[summary] logged {len(_flat_eval_metrics(summ))} eval metrics to MLflow run {run.info.run_id}")
    except Exception as e:
        print(f"[summary] MLflow logging skipped: {type(e).__name__}: {str(e)[:300]}")


def cmd_summary(args):
    summ = summarize_eval_dir(args.eval_dir, n_sub=args.n_sub, seed=args.seed)
    path = os.path.join(args.eval_dir, "summary.json")
    with open(path, "w") as f:
        json.dump(summ, f, indent=2)
    for s, subs in summ["greedy"].items():
        a = subs["all"]
        print(f"[summary] {s:14s} A={fmt(a['A'])} H={fmt(a['H'])} Ab={fmt(a['Ab'])} T={fmt(a['T'])} "
              f"CGA={fmt(a['CGA'])} no_box={fmt(summ['format'][s]['no_box'])}")
    print(f"[summary] -> {path}")
    if args.mlflow_run_id_file:
        log_summary_to_mlflow(summ, args.eval_dir, args.mlflow_run_id_file,
                              args.mlflow_run_name or os.path.basename(os.path.normpath(args.eval_dir)))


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
    s = sub.add_parser("collect")
    s.add_argument("--run_dir", required=True)
    s.add_argument("--out_dir", required=True)
    s.add_argument("--label", default=None)
    s = sub.add_parser("summary")
    s.add_argument("--eval_dir", required=True)
    s.add_argument("--mlflow_run_id_file", default=None, help="log to this MLflow run (created if missing)")
    s.add_argument("--mlflow_run_name", default=None)
    s.add_argument("--n_sub", type=int, default=32, help="random k-subsets per question for maj@k")
    s.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    {"table": cmd_table, "dynamics": cmd_dynamics, "alpha": cmd_alpha, "trainlog": cmd_trainlog,
     "collect": cmd_collect, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    main()
