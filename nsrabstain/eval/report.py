"""Paper figures and tables from the per-run evaluation directories (checklist step 13).

Reads only $NSR_EVAL/<exp>/ directories written by eval/run_eval.sh (greedy + sampled generations, dynamics.csv,
collapse.json, train_metrics.csv), so it runs anywhere with numpy + matplotlib, e.g. on the Mac after
    rsync -a gaivi:/data/quangminh/nsrabstain/eval/ ./eval_out/

    python eval/report.py --eval_root ./eval_out --out_dir ./report \\
        --base base --grpo grpo_s1 --nsr nsr_s1 --wreinforce wreinforce_a0.1_s1 \\
        [--alpha 0.05=wreinforce_a0.05_s1 --alpha 0.25=wreinforce_a0.25_s1] \\
        [--composition data/final/composition.json] [--audit eval/base/audit_report.json]

Several seeds: --grpo grpo_s1,grpo_s2,grpo_s3 (comma list). Curves are seed means, table cells mean ± sd, and the
bootstrap pairs questions on the seed-averaged outcome. Run names may also be paths.

Writes to --out_dir: fig1..fig4 (.png, .pdf, .csv with the plotted numbers), tables/*.tex + *.md,
tables/bootstrap.csv, and report.md (everything in one page). See make_figs.py and make_tables.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from functools import lru_cache

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

import analyze  # noqa: E402
from nsrqa.data_io import BINS, read_jsonl  # noqa: E402

METHOD_ARGS = (("base", "Base"), ("grpo", "GRPO"), ("nsr", "NSR-Abstain"), ("wreinforce", "W-REINFORCE-Abstain"))


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


class Data:
    """Seed-averaged access to the evaluation outputs. A method key is a display name ("GRPO") or ("alpha", a)."""

    def __init__(self, eval_root, runs, alpha, alpha_main, n_sub=32, seed=0):
        self.eval_root, self.n_sub, self.seed = eval_root, n_sub, seed
        self.runs = runs                      # {method: [run names]}
        self.methods = [m for _, m in METHOD_ARGS if m in runs]
        self.alpha = alpha                    # {alpha: [run names]}
        self.alpha_main = alpha_main
        self._bins = defaultdict(dict)        # set -> qid -> bin

    # ---- run bookkeeping
    def trained_methods(self):
        return [m for m in self.methods if m != "Base"]

    def sweep_methods(self):
        """Trained methods for the figures, with W-REINFORCE-Abstain replaced by one ("alpha", a) entry per alpha
        of the sweep (sorted). Without --alpha this is trained_methods()."""
        out, sweep = [], [("alpha", a) for a in sorted(self.alpha)]
        for m in self.trained_methods():
            if m == "W-REINFORCE-Abstain" and sweep:
                out += sweep
                sweep = []
            else:
                out.append(m)
        return out + sweep    # sweep given without --wreinforce: append it at the end

    def fig_methods(self):
        """Base (if given) followed by sweep_methods()."""
        return (["Base"] if "Base" in self.methods else []) + self.sweep_methods()

    def run_names(self, m):
        return self.alpha[m[1]] if isinstance(m, tuple) else self.runs.get(m, [])

    def dirs(self, m):
        out = []
        for r in self.run_names(m):
            d = r if os.path.isdir(r) else os.path.join(self.eval_root, r)
            if not os.path.isdir(d):
                print(f"[report] warning: {d} does not exist")
            out.append(d)
        return out

    # ---- sanity checks of the offline evaluation
    def merge_problems(self):
        """[(method label, run dir, reason)] for trained runs whose offline eval is not verified to be the trained
        policy: merge_check.json (eval/check_merge.py dynamics, written by run_eval.sh) missing or failed."""
        out = []
        for m in self.sweep_methods():
            for d in self.dirs(m):
                p = os.path.join(d, "merge_check.json")
                if not os.path.exists(p):
                    out.append((m, d, "merge_check.json missing"))
                elif not json.load(open(p)).get("ok"):
                    out.append((m, d, "merge check FAILED"))
        return out

    def question_set_problems(self, s="test_triviaqa"):
        """[(method label, run dir, n shared, n)] for runs whose greedy <s>.jsonl covers other questions than the
        first trained run's (e.g. a base eval made on an older split); bins / p-hat must also agree on shared
        questions. Each run directory is checked once."""
        ref, out, seen = None, [], set()
        for m in self.sweep_methods() + [m for m in self.methods if m not in self.sweep_methods()]:  # base last
            for d in self.dirs(m):
                recs = self._greedy(d, s)
                if not recs or os.path.realpath(d) in seen:
                    continue
                seen.add(os.path.realpath(d))
                key = {q: (r["bin"], round(r["p_hat"], 4)) for q, r in recs.items()}
                if ref is None:
                    ref = key
                    continue
                same = sum(1 for q, v in key.items() if ref.get(q) == v)
                if same != len(key) or len(key) != len(ref):
                    out.append((m, d, same, len(key)))
        return out

    # ---- greedy evaluation
    @lru_cache(maxsize=None)
    def _greedy(self, d, s):
        p = os.path.join(d, f"{s}.jsonl")
        if not os.path.exists(p):
            return {}
        recs = {r["qid"]: r for r in read_jsonl(p)}
        for q, r in recs.items():
            self._bins[s][q] = r["bin"]
        return recs

    def bin_of(self, s, q):
        return self._bins[s].get(q)

    def bin_count(self, s, b):
        return sum(1 for v in self._bins[s].values() if v == b)

    @lru_cache(maxsize=None)
    def outcomes(self, m, s):
        """{qid: (c, a, w)} averaged over seeds, on questions present in every seed."""
        per = [self._greedy(d, s) for d in self.dirs(m)]
        per = [p for p in per if p]
        if not per:
            return {}
        qids = set.intersection(*(set(p) for p in per))
        out = {}
        for q in qids:
            arr = np.array([[p[q]["n_correct"] / p[q]["n"], p[q]["n_abstain"] / p[q]["n"], p[q]["n_wrong"] / p[q]["n"]]
                            for p in per])
            out[q] = tuple(arr.mean(0))
        return out

    def outcomes_per_seed(self, m, s, subset):
        res = []
        for d in self.dirs(m):
            recs = self._greedy(d, s)
            if not recs:
                continue
            qs = [q for q in sorted(recs) if subset == "all" or recs[q]["bin"] == subset]
            res.append(analyze.outcome_arrays([recs[q] for q in qs]))
        return res

    def format_failures(self, m, s):
        return [analyze.format_failures(list(self._greedy(d, s).values())) for d in self.dirs(m) if self._greedy(d, s)]

    def greedy_by_level(self, m, s):
        """{p_hat level k/16: (answer rate, n questions)}; answer rate averaged over seeds, then questions."""
        oc = self.outcomes(m, s)
        if not oc:
            return {}
        p_of = {}
        for d in self.dirs(m):
            for q, r in self._greedy(d, s).items():
                p_of[q] = r["p_hat"]
        lv = defaultdict(list)
        for q, (c, a, w) in oc.items():
            if p_of.get(q, -1) >= 0:
                lv[round(p_of[q] * 16) / 16].append(1 - a)
        return {p: (float(np.mean(v)), len(v)) for p, v in sorted(lv.items())}

    # ---- sampled evaluation
    @lru_cache(maxsize=None)
    def _sampled(self, d, s, prompt):
        f = analyze.sampled_file(d, s, prompt)
        return read_jsonl(f) if f else []

    @lru_cache(maxsize=None)
    def pass_at_k(self, m, s):
        vals = defaultdict(list)
        for d in self.dirs(m):
            recs = self._sampled(d, s, "forced")
            if recs:
                for k, v in analyze.pass_at_k(recs, analyze.powers_of_two(recs[0]["n"])).items():
                    vals[k].append(float(v.mean()))
        return {k: float(np.mean(v)) for k, v in vals.items() if len(v) == len(self.dirs(m))}

    @lru_cache(maxsize=None)
    def maj_at_k(self, m, s):
        vals = defaultdict(list)
        for d in self.dirs(m):
            recs = self._sampled(d, s, "abstain")
            if recs:
                mk = analyze.maj_at_k(recs, analyze.powers_of_two(recs[0]["n"]), n_sub=self.n_sub, seed=self.seed)
                for k, v in mk.items():
                    vals[k].append(v.mean(0))
        return {k: tuple(float(x) for x in np.mean(v, 0)) for k, v in vals.items() if len(v) == len(self.dirs(m))}

    # ---- training-side data (copied into the eval dir by `analyze.py collect`)
    @lru_cache(maxsize=None)
    def dynamics(self, m):
        """{step: {bin: (P_correct, P_abstain, P_wrong, n_questions)}}, seed mean over steps every seed has."""
        per = []
        for d in self.dirs(m):
            p = os.path.join(d, "dynamics.csv")
            if not os.path.exists(p):
                return {}
            t = defaultdict(dict)
            with open(p) as f:
                for r in csv.DictReader(f):
                    if r["subset"] in BINS:
                        t[int(r["step"])][r["subset"]] = (float(r["P_correct"]), float(r["P_abstain"]),
                                                          float(r["P_wrong"]), int(r["n_questions"]))
            per.append(t)
        if not per:
            return {}
        steps = sorted(set.intersection(*(set(t) for t in per)))
        out = {}
        for st in steps:
            if all(all(b in t[st] for b in BINS) for t in per):
                out[st] = {b: tuple(np.mean([t[st][b][:3] for t in per], 0)) + (per[0][st][b][3],) for b in BINS}
        return out

    @lru_cache(maxsize=None)
    def collapse(self, m):
        out = []
        for d in self.dirs(m):
            p = os.path.join(d, "collapse.json")
            out.append(json.load(open(p)) if os.path.exists(p) else None)
        return out if any(out) else []

    def collapse_step(self, m):
        cs = [c for c in self.collapse(m) if c]
        return cs[0]["first_collapse_step"] if cs else None

    @lru_cache(maxsize=None)
    def _train(self, d):
        p = os.path.join(d, "train_metrics.csv")
        if not os.path.exists(p):
            return {}
        with open(p) as f:
            return {int(float(r["step"])): r for r in csv.DictReader(f)}

    def train_curve(self, m, key):
        per = []
        for d in self.dirs(m):
            t = {s: _num(r.get(key)) for s, r in self._train(d).items()}
            per.append({s: v for s, v in t.items() if v is not None})
        if not per or not all(per):
            return {}
        steps = sorted(set.intersection(*(set(t) for t in per)))
        return {s: float(np.mean([t[s] for t in per])) for s in steps}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval_root", required=True, help="directory holding one eval dir per run ($NSR_EVAL)")
    p.add_argument("--out_dir", required=True)
    for key, name in METHOD_ARGS:
        p.add_argument(f"--{key}", default=None, help=f"{name}: run name(s), comma-separated for seeds")
    p.add_argument("--alpha", action="append", default=[], help="alpha=run[,run...] for the H5 sweep (Fig. 2b)")
    p.add_argument("--alpha_main", type=float, default=0.1, help="alpha of the --wreinforce run")
    p.add_argument("--ref", default="GRPO", help="reference method for significance marks")
    p.add_argument("--composition", default=None, help="data/final/composition.json (appendix table)")
    p.add_argument("--audit", default=None, help="audit_report.json from eval/audit.py score (appendix table)")
    p.add_argument("--n_sub", type=int, default=32, help="random k-subsets per question for maj@k")
    p.add_argument("--seed", type=int, default=0, help="bootstrap / maj@k subset seed")
    p.add_argument("--only", choices=["figs", "tables"], default=None)
    args = p.parse_args()

    runs = {name: getattr(args, key).split(",") for key, name in METHOD_ARGS if getattr(args, key)}
    if not runs:
        raise SystemExit("give at least one of --base/--grpo/--nsr/--wreinforce")
    alpha = {}
    for a in args.alpha:
        k, v = a.split("=", 1)
        alpha[float(k)] = v.split(",")
    if alpha and args.alpha_main not in alpha and "W-REINFORCE-Abstain" in runs:
        alpha[args.alpha_main] = runs["W-REINFORCE-Abstain"]   # the main run is the sweep's middle point
    D = Data(args.eval_root, runs, alpha, args.alpha_main, n_sub=args.n_sub, seed=args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    import make_figs
    import make_tables

    # Offline-eval outputs (Fig 2, Fig 3, every table) are only meaningful when hf_final is the trained policy and
    # every run was evaluated on the same questions. Fig 1, 4 and 5 come from training and are not affected.
    warnings = []
    for m, d, why in D.merge_problems():
        warnings.append(f"{make_figs.label(m)} ({d}): {why}. Its offline eval may not be the trained policy "
                        "(DEVIATIONS 4.9); Fig 2, Fig 3 and the tables are unreliable for this run.")
    for m, d, same, n in D.question_set_problems():
        warnings.append(f"{make_figs.label(m)} ({d}): only {same} of its {n} test_triviaqa questions match the first "
                        "run's (qid, bin, p̂); re-evaluate it on the current split before comparing.")
    for w in warnings:
        print(f"[report] WARNING: {w}")

    crossings = make_figs.answer_rate_crossings(D)
    if args.only != "tables":
        make_figs.make_all(D, args.out_dir)
    md_tables = []
    if args.only != "figs":
        comp = json.load(open(args.composition)) if args.composition else None
        audit = json.load(open(args.audit)) if args.audit else None
        md_tables = make_tables.make_all(D, args.out_dir, ref=args.ref, composition=comp, audit=audit,
                                         crossings=crossings, seed=args.seed)

    lines = ["# NSR-Abstain results", "",
             "Runs: " + "; ".join(f"{m} = {', '.join(r)}" for m, r in runs.items())
             + ("; α sweep: " + ", ".join(f"{a:g} = {','.join(r)}" for a, r in sorted(alpha.items())) if alpha else ""),
             ""]
    if warnings:
        lines += ["> **Warnings**", ">"] + [f"> - {w}" for w in warnings] + [""]
    for name, title in (("fig1_dynamics_per_bin", "Figure 1. Per-bin training dynamics"),
                        ("fig5_rollout_outcomes", "Figure 5. Training-rollout outcomes per step"),
                        ("fig2_answer_rate_vs_phat", "Figure 2. Answer rate vs base p̂"),
                        ("fig3_appendix_passk_majk", "Appendix. Forced pass@k and maj@k hallucination"),
                        ("fig4_appendix_training_curves", "Appendix. Training reward and entropy")):
        if os.path.exists(os.path.join(args.out_dir, f"{name}.png")):
            lines += [f"## {title}", "", f"![{title}]({name}.png)", ""]
    if crossings:
        lines += ["50% answer-rate crossings (base p̂): "
                  + ", ".join(f"{k}: {make_figs.crossing_text(v, nd=3)}" for k, v in crossings.items()), ""]
    if md_tables:
        lines += ["## Tables", ""] + [t + "\n" for t in md_tables]
    with open(os.path.join(args.out_dir, "report.md"), "w") as f:
        f.write("\n".join(lines))
    with open(os.path.join(args.out_dir, "crossings.json"), "w") as f:
        json.dump({k: (None if np.isnan(v) else v) for k, v in crossings.items()}, f, indent=2)
    print(f"[report] -> {os.path.join(args.out_dir, 'report.md')}")


if __name__ == "__main__":
    main()
