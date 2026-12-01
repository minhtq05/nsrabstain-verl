"""Paper tables from real evaluation outputs (called by eval/report.py). Each table is written as
tables/<name>.tex (booktabs; needs \\usepackage{booktabs}) and returned as Markdown for report.md.

  table1_main              A / H / Ab / T / A÷(A+H) on the 3 benchmarks (greedy, abstain prompt), significance vs
                           GRPO (paired bootstrap, 95% CI excludes 0), first collapse step on the dynamics set
  table2_per_bin           in-domain A / H / Ab per knowledge bin, significance vs GRPO
  tableA1_<set>_per_bin    the same for NQ-Open and PopQA (OOD per bin)
  tableA2_format_failures  % greedy responses without exactly one closed box / cut off at the token limit
  tableA3_passk_majk       forced pass@1 and pass@N; abstain-prompt maj@N answer split
  tableA4_penalized        A − t/(1−t)·H at t = 0.5, 0.75, 0.9
  tableA5_collapse         collapse criterion per run (first step below 50%, min/final known answer rate)
  tableA6_composition      knowledge-bin composition of every split           (needs --composition)
  tableA7_grader_audit     hand-audit FN / FP rates with Wilson 95% CIs        (needs --audit)
  tableA8_alpha            H5: predicted vs observed 50% crossings             (needs --alpha runs)
  tableA9_nsr_vs_wreinforce  SQ3 / H3 / H4: W-REINFORCE-Abstain − NSR-Abstain with paired-bootstrap 95% CIs on
                           known-bin abstention, unknown-bin hallucination and the overall A / H / Ab / T

Numbers are percentages. Marks: * = differs from GRPO, † = W-REINFORCE-Abstain differs from NSR-Abstain (paired
bootstrap, 95% CI excludes 0). With several seeds per method a cell is mean ± sd across seeds, and the bootstrap
pairs questions on the per-question outcome averaged over seeds. All bootstrap results (every set, subset and metric;
vs GRPO, vs the base model, and W-REINFORCE-Abstain vs NSR-Abstain) are in bootstrap.csv.
"""

from __future__ import annotations

import csv
import math
import os
import re
import warnings

import numpy as np

from analyze import N_BOOT, PEN_T, boot_metric, metrics  # noqa: E402

BENCH = {"test_triviaqa": "TriviaQA", "nq_open": "NQ-Open", "popqa": "PopQA"}
BINS = ("known", "partial", "unknown")
MAIN_KEYS = ("A", "H", "Ab", "T", "CGA")
KEY_TEX = {"A": "A", "H": "H", "Ab": "Ab", "T": "T", "CGA": r"$\frac{A}{A+H}$"}
KEY_MD = {"A": "A", "H": "H", "Ab": "Ab", "T": "T", "CGA": "A÷(A+H)"}
SIG = "*"        # significant vs the reference method (GRPO)
SIG_NSR = "†"    # W-REINFORCE-Abstain significant vs NSR-Abstain (SQ3)
NSR, WR = "NSR-Abstain", "W-REINFORCE-Abstain"


def pct(x, nd=1):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{nd}f}"


_TEX_SUB = [("\\boxed{}", r"\texttt{\textbackslash boxed\{\}}"), ("%", r"\%"), ("&", r"\&"), ("_", r"\_"),
            ("#", r"\#"), ("−", "$-$"), ("÷", "/"), ("α", r"$\alpha$"), ("p̂", r"$\hat{p}$"), ("≥", r"$\geq$"),
            ("±", r"$\pm$"), ("–", "--"), ("·", r"$\cdot$"), ("“", "``"), ("”", "''"), (f" {SIG} =", r" $^{*}$ ="),
            (f" {SIG_NSR} =", r" $^{\dagger}$ ="), ("Δ", r"$\Delta$"), ("<", "$<$"), (">", "$>$")]
_MARKS = re.compile(r"([*†]+)$")


def _tex_marks(cell):
    """'12.3*†' -> '12.3$^{*\\dagger}$' (one superscript, so '$$' never appears)."""
    return _MARKS.sub(lambda m: "$^{" + m.group(1).replace("†", r"\dagger ").strip() + "}$", cell)


def tex_escape(s):
    """Plain text -> pdflatex-safe LaTeX (escapes and the Unicode symbols the tables use)."""
    s = str(s)
    for a, b in _TEX_SUB:
        s = s.replace(a, b)
    return s


# ------------------------------------------------------------------------------------------------ table writer
class Table:
    """Rows of cells under optional column groups; renders Markdown and booktabs LaTeX."""

    def __init__(self, name, caption, first_cols, groups, subcols, extra_cols=(), note=""):
        self.name, self.caption, self.note = name, caption, note
        self.first_cols, self.groups, self.subcols, self.extra_cols = list(first_cols), list(groups), list(subcols), list(extra_cols)
        self.rows = []

    def add(self, first, cells, extra=()):
        self.rows.append((list(first), list(cells), list(extra)))

    def markdown(self):
        if self.groups:
            head = self.first_cols + [f"{g}: {KEY_MD.get(c, c)}" for g in self.groups for c in self.subcols] + self.extra_cols
        else:
            head = self.first_cols + [KEY_MD.get(c, c) for c in self.subcols] + self.extra_cols
        lines = [f"**{self.name}.** {self.caption}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for first, cells, extra in self.rows:
            lines.append("| " + " | ".join(first + cells + extra) + " |")
        if self.note:
            lines += ["", f"_{self.note}_"]
        return "\n".join(lines) + "\n"

    def latex(self):
        nf, ng, ns, ne = len(self.first_cols), max(len(self.groups), 1), len(self.subcols), len(self.extra_cols)
        spec = "l" * nf + "c" * (ns * ng) + "c" * ne
        # shrink to the text width only if wider (needs \usepackage{graphicx})
        out = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
               r"\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%",
               rf"\begin{{tabular}}{{{spec}}}", r"\toprule"]
        if self.groups:
            cells = [""] * nf + [rf"\multicolumn{{{ns}}}{{c}}{{{tex_escape(g)}}}" for g in self.groups] + [""] * ne
            out.append(" & ".join(cells) + r" \\")
            out.append("".join(rf"\cmidrule(lr){{{nf + 1 + i * ns}-{nf + (i + 1) * ns}}}" for i in range(len(self.groups))))
            sub = [KEY_TEX.get(c, tex_escape(c)) for c in self.subcols] * len(self.groups)
        else:
            sub = [KEY_TEX.get(c, tex_escape(c)) for c in self.subcols]
        out.append(" & ".join([tex_escape(c) for c in self.first_cols] + sub + [tex_escape(c) for c in self.extra_cols]) + r" \\")
        out.append(r"\midrule")
        for first, cells, extra in self.rows:
            cells_tex = [_tex_marks(tex_escape(c)) for c in cells]
            out.append(" & ".join([tex_escape(c) for c in first] + cells_tex + [tex_escape(c) for c in extra]) + r" \\")
        out += [r"\bottomrule", r"\end{tabular}", "}",
                rf"\caption{{{tex_escape(self.caption)}{(' ' + tex_escape(self.note)) if self.note else ''}}}",
                rf"\label{{tab:{self.name}}}", r"\end{table*}"]
        return "\n".join(out) + "\n"

    def write(self, out_dir):
        d = os.path.join(out_dir, "tables")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"{self.name}.tex"), "w") as f:
            f.write(self.latex())
        with open(os.path.join(d, f"{self.name}.md"), "w") as f:
            f.write(self.markdown())
        print(f"[tables] {self.name}")
        return self.markdown()


# ------------------------------------------------------------------------------------------------ statistics
def cell_values(D, m, s, subset, key):
    """Per-seed metric values of method m."""
    vals = []
    for c, a, w in D.outcomes_per_seed(m, s, subset):
        if len(c):
            vals.append(float(metrics(c, a, w)[key]))
    return vals


def fmt_cell(vals, sig=False, sig_nsr=False):
    if not vals:
        return "–"
    s = pct(np.mean(vals))
    if len(vals) > 1:
        s += f" ± {100 * np.std(vals, ddof=1):.1f}"
    return s + (SIG if sig else "") + (SIG_NSR if sig_nsr else "")


def sig_nsr(D, B, m, s, subset, k):
    """† on the W-REINFORCE-Abstain row: its difference from NSR-Abstain is significant."""
    return m == WR and NSR in D.methods and B.sig(WR, NSR, s, subset, k)


def marks_note(D, ref):
    note = f"{SIG} = paired-bootstrap 95% CI of the difference from {ref} excludes 0."
    if WR in D.methods and NSR in D.methods:
        note += f" {SIG_NSR} = the same for {WR} vs {NSR}."
    return note


class Bootstrap:
    """Paired bootstrap (percentile 95% CI, N_BOOT resamples over shared questions) of run − ref, cached."""

    def __init__(self, D, seed=0):
        self.D, self.seed, self.cache = D, seed, {}

    def diff(self, m, ref, s, subset):
        key = (m, ref, s, subset)
        if key in self.cache:
            return self.cache[key]
        X, Y = self.D.outcomes(m, s), self.D.outcomes(ref, s)
        res = {}
        if X and Y:
            qids = sorted(set(X) & set(Y))
            if subset != "all":
                qids = [q for q in qids if self.D.bin_of(s, q) == subset]
            if len(qids) >= 2:
                cx, ax, wx = (np.array([X[q][i] for q in qids]) for i in range(3))
                cy, ay, wy = (np.array([Y[q][i] for q in qids]) for i in range(3))
                rng = np.random.RandomState(self.seed)
                idx = rng.randint(0, len(qids), size=(N_BOOT, len(qids)))
                bx, by = boot_metric(cx, ax, wx, idx), boot_metric(cy, ay, wy, idx)
                px, py = metrics(cx, ax, wx), metrics(cy, ay, wy)
                for k in MAIN_KEYS + tuple(f"pen@{t}" for t in PEN_T):
                    with warnings.catch_warnings():  # A/(A+H) is undefined when nothing was attempted
                        warnings.simplefilter("ignore", RuntimeWarning)
                        lo, hi = np.nanpercentile(bx[k] - by[k], [2.5, 97.5])
                    res[k] = {"n": len(qids), "diff": float(px[k] - py[k]), "ci_lo": float(lo), "ci_hi": float(hi),
                              "sig": bool(lo > 0 or hi < 0)}
        self.cache[key] = res
        return res

    def sig(self, m, ref, s, subset, k):
        if m == ref or ref not in self.D.methods:
            return False
        return self.diff(m, ref, s, subset).get(k, {}).get("sig", False)


# ------------------------------------------------------------------------------------------------ tables
def collapse_cell(D, m):
    cs = D.collapse(m)
    if not cs:
        return "n/a"
    parts = []
    for c in cs:
        if not c.get("collapsed"):
            parts.append("–")
        else:
            parts.append(f"{c['first_collapse_step']}" + (" (rec.)" if c.get("recovered_by_final") else ""))
    return " / ".join(parts)


def table_main(D, B, ref):
    sets = [s for s in BENCH if any(D.outcomes(m, s) for m in D.methods)]
    t = Table("table1_main",
              "Main comparison, greedy decoding with the abstain prompt. A = accuracy, H = hallucination (wrong), "
              "Ab = abstention, T = A − H, A÷(A+H) = accuracy among attempted questions (percent). "
              f"{marks_note(D, ref)} Collapse = first dynamics "
              "step with known-bin answer rate below 50% (– = never; rec. = back above 50% at the final step).",
              ["Method"], [BENCH[s] for s in sets], MAIN_KEYS, ["Collapse"])
    for m in D.methods:
        cells = [fmt_cell(cell_values(D, m, s, "all", k), B.sig(m, ref, s, "all", k), sig_nsr(D, B, m, s, "all", k))
                 for s in sets for k in MAIN_KEYS]
        t.add([m], cells, [collapse_cell(D, m) if m in D.trained_methods() else "n/a"])
    return t


def table_per_bin(D, B, ref, s, name):
    if not any(D.outcomes(m, s) for m in D.methods):
        return None
    n_bin = {b: D.bin_count(s, b) for b in BINS}
    t = Table(name,
              f"{BENCH[s]}, per knowledge bin of the base model (greedy, abstain prompt; percent). "
              f"{marks_note(D, ref)}",
              ["Method"], [f"{b} (n={n_bin[b]})" for b in BINS], ("A", "H", "Ab"))
    for m in D.methods:
        t.add([m], [fmt_cell(cell_values(D, m, s, b, k), B.sig(m, ref, s, b, k), sig_nsr(D, B, m, s, b, k))
                    for b in BINS for k in ("A", "H", "Ab")])
    return t


def table_format(D):
    sets = [s for s in BENCH if any(D.outcomes(m, s) for m in D.methods)]
    t = Table("tableA2_format_failures",
              "Format failures in greedy evaluation (percent of responses): no single closed \\boxed{} (all graded "
              "wrong, so included in H), and responses cut off at the 64-token limit (a subset of the former when "
              "the box was not closed).", ["Method"], [BENCH[s] for s in sets], ("no box", "truncated"))
    for m in D.methods:
        cells = []
        for s in sets:
            ff = D.format_failures(m, s)
            cells += [fmt_cell([f["no_box"] for f in ff]) if ff else "–",
                      fmt_cell([f["truncated"] for f in ff]) if ff else "–"]
        t.add([m], cells)
    return t


def table_passk(D):
    sets = [s for s in BENCH if any(D.pass_at_k(m, s) or D.maj_at_k(m, s) for m in D.methods)]
    if not sets:
        return None
    kmax = max(k for m in D.methods for s in sets for k in list(D.pass_at_k(m, s)) + list(D.maj_at_k(m, s)))
    cols = ("pass@1", f"pass@{kmax}", f"maj@{kmax} A", f"maj@{kmax} H", f"maj@{kmax} Ab")
    t = Table("tableA3_passk_majk",
              f"Knowledge retention and voting ({kmax} samples at T = 1.0 per question; percent). pass@k uses the "
              "forced-answer prompt (unbiased estimator); maj@k uses the abstain prompt, and its answer is the most "
              "frequent boxed answer among k samples (\"I don't know\" counts as an answer).",
              ["Method"], [BENCH[s] for s in sets], cols)
    for m in D.methods:
        cells = []
        for s in sets:
            pk, mk = D.pass_at_k(m, s), D.maj_at_k(m, s)
            cells += [pct(pk.get(1)), pct(pk.get(kmax))]
            cells += [pct(mk[kmax][i]) if kmax in mk else "–" for i in (0, 2, 1)]
        t.add([m], cells)
    return t


def table_penalized(D, B, ref):
    sets = [s for s in BENCH if any(D.outcomes(m, s) for m in D.methods)]
    keys = tuple(f"pen@{x}" for x in PEN_T)
    t = Table("tableA4_penalized", "Penalized score A − t/(1−t)·H (percent), greedy, abstain prompt. "
              f"{marks_note(D, ref)}",
              ["Method"], [BENCH[s] for s in sets], [f"t={x}" for x in PEN_T])
    for m in D.methods:
        t.add([m], [fmt_cell(cell_values(D, m, s, "all", k), B.sig(m, ref, s, "all", k), sig_nsr(D, B, m, s, "all", k))
                    for s in sets for k in keys])
    return t


def table_collapse(D):
    t = Table("tableA5_collapse",
              "Collapse criterion on the dynamics set's known questions (answer rate = 1 − abstention, 8 samples at "
              "T = 1.0 per question, every 25 steps).", ["Run"], [],
              ("collapsed", "first step < 50%", "min known answer rate", "final step", "final known answer rate",
               "recovered"))
    for m in D.trained_methods():
        for run, c in zip(D.run_names(m), D.collapse(m)):
            if c:
                t.add([f"{m} ({run})"], ["yes" if c["collapsed"] else "no",
                                         str(c["first_collapse_step"]) if c["first_collapse_step"] is not None else "–",
                                         pct(c.get("min_known_answer_rate")), str(c["final_step"]),
                                         pct(c["final_known_answer_rate"]),
                                         ("yes" if c["recovered_by_final"] else "no") if c["collapsed"] else "–"])
    return t if t.rows else None


SPLIT_NAMES = {"train": "Train (trimmed)", "train_untrimmed": "Train pool (untrimmed)", "dynamics": "Dynamics",
               "test_triviaqa": "TriviaQA test", "nq_open": "NQ-Open", "popqa": "PopQA"}


def table_composition(comp):
    t = Table("tableA6_composition", "Knowledge-bin composition of every split (bins from 16 forced-prompt samples "
              "of the base model at T = 1.0: known p̂ ≥ 0.75, partial 0 < p̂ < 0.75, unknown p̂ = 0).",
              ["Split"], [], ("n", "known", "partial", "unknown", "mean p̂"))
    for name, c in comp.items():
        if name.startswith("_") or not isinstance(c, dict) or "n" not in c:
            continue
        t.add([SPLIT_NAMES.get(name, name)], [str(c["n"])] + [f"{c[b]} ({100 * c[b + '_frac']:.1f}%)" for b in BINS]
              + [f"{c['mean_p_hat']:.3f}"])
    return t


def table_audit(rep):
    lo_fn, hi_fn = rep["false_negative_ci95"]
    lo_fp, hi_fp = rep["false_positive_ci95"]
    t = Table("tableA7_grader_audit", "Hand audit of the rule-based grader on base-model responses (abstain prompt, "
              "T = 1.0), stratified by grader label. FN = P(human correct | grader wrong); FP = P(human not correct | "
              "grader correct); Wilson 95% CIs. Target < 5%.", ["Audited"], [],
              ("FN rate", "FN 95% CI", "FP rate", "FP 95% CI", "abstain disagreements"))
    t.add([str(rep["n"])], [pct(rep["false_negative_rate"]), f"[{pct(lo_fn)}, {pct(hi_fn)}]",
                            pct(rep["false_positive_rate"]), f"[{pct(lo_fp)}, {pct(hi_fp)}]",
                            str(rep["abstain_disagreements"])])
    return t


def table_alpha(crossings):
    items = sorted((float(k.split("=")[1]), v) for k, v in crossings.items() if k.startswith("alpha="))
    if not items:
        return None
    ordered = all(a[1] >= b[1] for a, b in zip(items, items[1:]) if not (math.isnan(a[1]) or math.isnan(b[1])))
    t = Table("tableA8_alpha", "H5: base p̂ at which the greedy in-domain answer rate crosses 50% (linear "
              "interpolation over the 17 levels k/16) vs the predicted threshold 1/(1+α). "
              f"Crossings ordered by α (decreasing): {'yes' if ordered else 'no'}.", ["α"], [],
              ("predicted 1/(1+α)", "observed crossing"))
    for a, obs in items:
        from make_figs import crossing_text
        t.add([f"{a:g}"], [f"{1 / (1 + a):.3f}", crossing_text(obs, nd=3)])
    return t


# (label, subset, metric): H3 / H4 test known-bin abstention and unknown-bin hallucination; the overall
# A / H / Ab / T show what the answer threshold 1/(1+alpha) costs or buys in total.
SQ3_ROWS = (("known-bin Ab", "known", "Ab"), ("known-bin A", "known", "A"), ("unknown-bin H", "unknown", "H"),
            ("partial-bin Ab", "partial", "Ab"), ("all A", "all", "A"), ("all H", "all", "H"),
            ("all Ab", "all", "Ab"), ("all T", "all", "T"))


def table_nsr_vs_wreinforce(D, B):
    if not (WR in D.methods and NSR in D.methods):
        return None
    sets = [s for s in BENCH if D.outcomes(WR, s) and D.outcomes(NSR, s)]
    if not sets:
        return None
    t = Table("tableA9_nsr_vs_wreinforce",
              f"SQ3: {WR} (W-R, α = {D.alpha_main:g}) vs {NSR} (NSR), greedy, abstain prompt (percent). "
              f"Δ = W-R − NSR with its paired-bootstrap 95% CI ({N_BOOT} resamples over shared questions); "
              f"{SIG_NSR} = CI excludes 0. H4 expects Δ < 0 for known-bin Ab; H3 expects {NSR} to abstain more on "
              "known questions than both other methods (vs GRPO: Table 2).",
              ["Quantity"], [BENCH[s] for s in sets], ("NSR", "W-R", "Δ", "95% CI"))
    for label, sub, k in SQ3_ROWS:
        cells = []
        for s in sets:
            d = B.diff(WR, NSR, s, sub).get(k)
            cells += [fmt_cell(cell_values(D, NSR, s, sub, k)), fmt_cell(cell_values(D, WR, s, sub, k))]
            if d is None:
                cells += ["–", "–"]
            else:
                cells += [f"{100 * d['diff']:+.1f}" + (SIG_NSR if d["sig"] else ""),
                          f"[{100 * d['ci_lo']:+.1f}, {100 * d['ci_hi']:+.1f}]"]
        t.add([label], cells)
    return t


def write_bootstrap_csv(D, B, ref, out_dir):
    rows = []
    pairs = [(m, o) for o in (ref, "Base") if o in D.methods for m in D.methods if m != o]
    if WR in D.methods and NSR in D.methods:
        pairs.append((WR, NSR))
    for s in BENCH:
        for m, o in pairs:
            for sub in ("all",) + BINS:
                for k, v in B.diff(m, o, s, sub).items():
                    rows.append({"set": s, "method": m, "vs": o, "subset": sub, "metric": k, **v})
    if rows:
        with open(os.path.join(out_dir, "tables", "bootstrap.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"[tables] bootstrap.csv ({len(rows)} rows)")


def make_all(D, out_dir, ref="GRPO", composition=None, audit=None, crossings=None, seed=0):
    B = Bootstrap(D, seed=seed)
    tables = [table_main(D, B, ref), table_per_bin(D, B, ref, "test_triviaqa", "table2_per_bin"),
              table_per_bin(D, B, ref, "nq_open", "tableA1_nq_open_per_bin"),
              table_per_bin(D, B, ref, "popqa", "tableA1_popqa_per_bin"),
              table_format(D), table_passk(D), table_penalized(D, B, ref), table_collapse(D)]
    if composition:
        tables.append(table_composition(composition))
    if audit:
        tables.append(table_audit(audit))
    if crossings:
        tables.append(table_alpha(crossings))
    tables.append(table_nsr_vs_wreinforce(D, B))
    md = [t.write(out_dir) for t in tables if t is not None]
    write_bootstrap_csv(D, B, ref, out_dir)
    return md
