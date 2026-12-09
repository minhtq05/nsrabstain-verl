"""Paper figures from real evaluation outputs (called by eval/report.py; the style follows the mock-up in
make_figs_mock.py, which uses made-up numbers).

  fig1_dynamics_per_bin        3 bins x trained methods (one column per alpha with --alpha), stacked correct / wrong / abstain over training steps, from
                               the in-training dynamics evaluation (8 samples at T=1.0 per dynamics question).
                               Bands stack correct, wrong, abstain, so the top of the red band is the answer rate;
                               the dashed line in the known row is the collapse threshold (50%).
  fig2_answer_rate_vs_phat     greedy in-domain answer rate at each base p-hat level k/16; (a) base + GRPO + NSR +
                               every W-REINFORCE alpha, with the predicted thresholds (GRPO 0.5, W-REINFORCE
                               1/(1+alpha)); (b) alpha sweep alone.
  fig3_appendix_passk_majk     top: pass@k with the forced-answer prompt (knowledge retention); bottom:
                               hallucination of maj@k with the abstain prompt; one column per benchmark.
  fig4_appendix_training_curves  mean training reward (critic/score/mean) and rollout entropy (actor/entropy).
  fig5_rollout_outcomes        every step: share of training rollouts correct / wrong / abstain (stacked), and the
                               share truncated at the token limit / without a boxed answer. Shows the collapse
                               cascade that fig 1 (one point per 25 steps) draws as a single segment.

With an alpha sweep (--alpha), figs 1, 3 and 4 show every W-REINFORCE-Abstain alpha as its own method (one-hue
sequential colours, light -> dark by alpha); so does fig 2a, next to base / GRPO / NSR.

Every figure is written as .png and .pdf, with the plotted numbers as <name>.csv next to it. With several seeds
per method, curves are seed means.
"""

from __future__ import annotations

import csv
import os

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_hex  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# ---- style (from the mock-up) -----------------------------------------------------------------------------
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8985", "#e6e5e0", "#ffffff"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "axes.titlesize": 9,
    "axes.titlecolor": INK, "axes.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 8,
    "savefig.dpi": 220, "savefig.bbox": "tight", "figure.facecolor": SURF,
})
# outcomes: correct / wrong / abstain (abstain is deliberately a neutral gray = "no answer")
C_COR, C_WRG, C_ABS = "#2a78d6", "#e34948", "#b8b7b0"
# methods: fixed categorical order (CVD-validated for these 3 slots); base model = neutral gray, dashed
M_COL = {"Base": "#8a8985", "GRPO": "#2a78d6", "NSR-Abstain": "#eb6834", "W-REINFORCE-Abstain": "#1baf7a"}
ALPHA_COLS = ["#9fe0c5", "#1baf7a", "#0b6b49", "#063d2a"]  # one-hue sequential (aqua), light -> dark by alpha
BENCH = {"test_triviaqa": "TriviaQA (in-domain)", "nq_open": "NQ-Open", "popqa": "PopQA"}
BIN_TITLE = {"known": "Known", "partial": "Partial", "unknown": "Unknown"}
BASE_LS = (0, (2, 1.5))
DASH = (0, (3, 2))


def alpha_colors(alphas):
    """{alpha: colour}, sampled light -> dark along ALPHA_COLS (exactly ALPHA_COLS for 4 alphas); one alpha gets
    the W-REINFORCE colour."""
    alphas = sorted(alphas)
    if len(alphas) == 1:
        return {alphas[0]: M_COL["W-REINFORCE-Abstain"]}
    cmap = LinearSegmentedColormap.from_list("alpha", ALPHA_COLS)
    return {a: to_hex(cmap(t)) for a, t in zip(alphas, np.linspace(0, 1, len(alphas)))}


def label(m, sep=" "):
    """Display name of a method key; ("alpha", a) is the W-REINFORCE-Abstain run with that alpha."""
    return f"W-REINFORCE-Abstain{sep}(α = {m[1]:g})" if isinstance(m, tuple) else m


def color(D, m):
    return alpha_colors(D.alpha)[m[1]] if isinstance(m, tuple) else M_COL.get(m, INK2)


def _line_kw(method, D=None):
    col = color(D, method) if D is not None else M_COL.get(method, INK2)
    return dict(color=col, lw=2, ls=BASE_LS if method == "Base" else "-", marker="o", ms=3.5,
                markeredgecolor=SURF, markeredgewidth=0.8)


def _save(fig, out_dir, name, rows=None):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"))
    plt.close(fig)
    if rows:
        with open(os.path.join(out_dir, f"{name}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"[figs] {name}.png/.pdf" + (" + .csv" if rows else ""))


# ============================================================================================================
# Fig 1: per-bin training dynamics
# ============================================================================================================
def fig1_dynamics(D, out_dir):
    methods = [m for m in D.sweep_methods() if D.dynamics(m)]
    if not methods:
        print("[figs] fig1 skipped: no dynamics.csv in any trained run")
        return
    bins = ("known", "partial", "unknown")
    max_step = max(max(D.dynamics(m)) for m in methods)
    fig, axes = plt.subplots(3, len(methods), figsize=(2.3 * len(methods) + 0.0, 5.4), sharex=True, sharey=True,
                             squeeze=False)
    rows = []
    for j, m in enumerate(methods):
        dyn = D.dynamics(m)  # {step: {bin: (pc, pa, pw, n)}}
        steps = np.array(sorted(dyn))
        for i, b in enumerate(bins):
            ax = axes[i, j]
            pc = np.array([dyn[s][b][0] for s in steps])
            pa = np.array([dyn[s][b][1] for s in steps])
            pw = np.array([dyn[s][b][2] for s in steps])
            for s, c, a, w in zip(steps, pc, pa, pw):
                rows.append({"method": label(m), "bin": b, "step": int(s), "P_correct": c, "P_wrong": w, "P_abstain": a,
                             "answer_rate": 1 - a})
            ax.stackplot(steps, pc, pw, pa, colors=[C_COR, C_WRG, C_ABS], edgecolor=SURF, linewidth=1.0)
            ax.grid(False)
            ax.set_xlim(0, max_step)
            ax.set_ylim(0, 1)
            if b == "known":  # collapse threshold: answer rate (C + W) = 50%
                ax.axhline(0.5, color=INK, ls=DASH, lw=0.9)
                col = D.collapse_step(m)
                if col is not None:
                    ax.plot([col], [0.5], marker="v", color=INK, ms=5, clip_on=False, zorder=5)
            if i == 0:
                ax.set_title(label(m, sep="\n"))
            if j == 0:
                n = dyn[steps[0]][b][3]
                ax.set_ylabel(f"{BIN_TITLE[b]} (n={n})\nfraction of samples")
            if i == 2:
                ax.set_xlabel("training step")
            ax.set_yticks([0, 0.5, 1])
    # direct band labels on the partial panel of the first method, at the middle step, where a band is thick enough
    ax = axes[1, 0]
    dyn = D.dynamics(methods[0])
    steps = sorted(dyn)
    smid = steps[len(steps) // 2]
    c, a, w, _ = dyn[smid]["partial"]
    for y0, h, txt in ((0, c, "correct"), (c, w, "wrong"), (c + w, a, "abstain")):
        if h >= 0.1:
            ax.text(smid, y0 + h / 2, txt, ha="center", va="center", fontsize=7.5, weight="bold",
                    color=INK if txt == "abstain" else "white")
    axes[0, 0].text(max_step * 0.98, 0.53, "collapse line\n(50% answer rate)", ha="right", va="bottom",
                    fontsize=6.5, color=INK)
    handles = [Patch(color=C_COR, label="correct"), Patch(color=C_WRG, label="wrong"),
               Patch(color=C_ABS, label="abstain (“I don't know”)")]
    if any(D.collapse_step(m) is not None for m in methods):
        handles.append(Line2D([], [], marker="v", color=INK, ls="", ms=5, label="first step below 50%"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0.01, 1, 0.98))
    _save(fig, out_dir, "fig1_dynamics_per_bin", rows)


# ============================================================================================================
# Fig 2: answer rate vs base p-hat
# ============================================================================================================
def crossing(xs, ys, level=0.5):
    """First p-hat where the answer rate rises through `level` (linear interpolation); nan if never."""
    from analyze import crossing as _crossing

    return _crossing(list(xs), list(ys), level)


def crossing_text(v, nd=2):
    """Display a crossing: nan = the answer rate never reaches 50% (e.g. a collapsed model); a value at the lowest
    level (0) = it is already >= 50% at p-hat = 0, so there is no threshold inside [0, 1]."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "never ≥ 50%"
    if v <= 0:
        return "always ≥ 50%"
    return f"{v:.{nd}f}"


def answer_rate_crossings(D, set_name="test_triviaqa"):
    """{method or "alpha=<a>": base p-hat where the greedy answer rate first rises through 50%} (H5)."""
    out = {}
    for m in D.methods:
        lv = D.greedy_by_level(m, set_name)
        if lv:
            out[m] = crossing(sorted(lv), [lv[x][0] for x in sorted(lv)])
    for alpha in sorted(D.alpha):
        lv = D.greedy_by_level(("alpha", alpha), set_name)
        if lv:
            out[f"alpha={alpha}"] = crossing(sorted(lv), [lv[x][0] for x in sorted(lv)])
    return out


def fig2_answer_rate(D, out_dir, set_name="test_triviaqa"):
    # panel (a): base, GRPO, NSR and every W-REINFORCE-Abstain alpha (one line each; just alpha_main without --alpha)
    methods = [m for m in D.fig_methods() if D.greedy_by_level(m, set_name)]
    if not methods:
        print("[figs] fig2 skipped: no greedy in-domain eval")
        return {}
    has_alpha = len(D.alpha) > 0
    fig, axs = plt.subplots(1, 2 if has_alpha else 1, figsize=(6.9 if has_alpha else 4.0, 3.4), sharey=True,
                            squeeze=False)
    a1 = axs[0, 0]
    rows, crossings = [], {}
    for m in methods:
        lv = D.greedy_by_level(m, set_name)  # {p: (answer_rate, n)}
        xs = sorted(lv)
        ys = [lv[x][0] for x in xs]
        a1.plot(xs, ys, label=label(m), **_line_kw(m, D))
        key = f"alpha={m[1]}" if isinstance(m, tuple) else m
        crossings[key] = crossing(xs, ys)
        rows += [{"panel": "a", "series": key, "p_hat": x, "answer_rate": lv[x][0], "n": lv[x][1]} for x in xs]
    for m in methods:  # predicted thresholds: GRPO 0.5, W-REINFORCE 1/(1+alpha)
        if m == "GRPO":
            t = 0.5
        elif isinstance(m, tuple):
            t = 1 / (1 + m[1])
        elif m == "W-REINFORCE-Abstain":
            t = 1 / (1 + D.alpha_main)
        else:
            continue
        a1.axvline(t, color=color(D, m), lw=1, ls=DASH, alpha=0.9)
    a1.axhline(0.5, color=MUTED, lw=0.8)
    a1.set_title("(a) Main methods" if has_alpha else "Answer rate by base-model accuracy")
    a1.set_xlabel(r"base-model accuracy $\hat p$ (forced prompt, 16 samples)")
    a1.set_ylabel("answer rate (1 − abstention)")
    h, lab = a1.get_legend_handles_labels()
    h.append(Line2D([], [], color=INK2, lw=1, ls=DASH))
    lab.append("predicted threshold (method colour)")
    a1.legend(h, lab, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.3), fontsize=7)

    if has_alpha:
        a2 = axs[0, 1]
        for alpha, col in sorted(alpha_colors(D.alpha).items()):
            lv = D.greedy_by_level(("alpha", alpha), set_name)
            if not lv:
                continue
            xs = sorted(lv)
            ys = [lv[x][0] for x in xs]
            t = 1 / (1 + alpha)
            obs = crossing(xs, ys)
            crossings[f"alpha={alpha}"] = obs
            obs_txt = crossing_text(obs)
            a2.plot(xs, ys, color=col, lw=2, marker="o", ms=3.5, markeredgecolor=SURF, markeredgewidth=0.8,
                    label=fr"$\alpha$ = {alpha:g}  (pred. {t:.2f}, obs. {obs_txt})")
            a2.axvline(t, color=col, lw=1, ls=DASH)
            rows += [{"panel": "b", "series": f"alpha={alpha}", "p_hat": x, "answer_rate": lv[x][0], "n": lv[x][1]}
                     for x in xs]
        a2.axhline(0.5, color=MUTED, lw=0.8)
        a2.set_title(r"(b) W-REINFORCE-Abstain, $\alpha$ sweep")
        a2.set_xlabel(r"base-model accuracy $\hat p$")
        a2.legend(loc="upper center", ncol=1, bbox_to_anchor=(0.5, -0.3), fontsize=7)
    for ax in axs[0]:
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(0, 1.03)
    fig.tight_layout()
    _save(fig, out_dir, "fig2_answer_rate_vs_phat", rows)
    return crossings


# ============================================================================================================
# Fig 3 (appendix): forced pass@k + maj@k hallucination
# ============================================================================================================
def fig3_passk_majk(D, out_dir):
    methods = D.fig_methods()
    sets = [s for s in BENCH if any(D.pass_at_k(m, s) or D.maj_at_k(m, s) for m in methods)]
    if not sets:
        print("[figs] fig3 skipped: no sampled evaluations (<set>.forced_n*.jsonl / <set>.abstain_n*.jsonl)")
        return
    fig, axes = plt.subplots(2, len(sets), figsize=(2.3 * len(sets), 4.4), sharex=True, squeeze=False)
    rows, all_ks = [], set()
    for j, s in enumerate(sets):
        ax_p, ax_m = axes[0, j], axes[1, j]
        for m in methods:
            pk = D.pass_at_k(m, s)  # {k: value}
            if pk:
                ks = sorted(pk)
                all_ks.update(ks)
                ax_p.plot(ks, [pk[k] for k in ks], label=label(m), **_line_kw(m, D))
                rows += [{"set": s, "method": label(m), "metric": "forced_pass@k", "k": k, "value": pk[k]} for k in ks]
            mk = D.maj_at_k(m, s)  # {k: (A, Ab, H)}
            if mk:
                ks = sorted(mk)
                all_ks.update(ks)
                ax_m.plot(ks, [mk[k][2] for k in ks], **_line_kw(m, D))
                for k in ks:
                    rows += [{"set": s, "method": label(m), "metric": f"abstain_maj@k_{name}", "k": k, "value": mk[k][i]}
                             for i, name in enumerate(("A", "Ab", "H"))]
        ax_p.set_title(BENCH[s])
        ax_p.set_ylim(0, 1)
        ax_m.set_ylim(bottom=0)
        ax_m.set_xlabel("k")
        if j == 0:
            ax_p.set_ylabel("pass@k\n(forced-answer prompt)")
            ax_m.set_ylabel("hallucination of maj@k\n(abstain prompt)")
    ks = sorted(all_ks)
    for ax in axes.flat:
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks)
        ax.set_xticklabels([str(k) for k in ks])
        ax.minorticks_off()
    h, lab = [], []
    for ax in axes[0]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    # anchored above the axes so extra rows (one entry per alpha) grow upward instead of covering the panels
    fig.legend(h, lab, loc="lower center", ncol=min(len(h), 3), bbox_to_anchor=(0.5, 1.0), fontsize=7.5)
    _save(fig, out_dir, "fig3_appendix_passk_majk", rows)


# ============================================================================================================
# Fig 4 (appendix): training curves
# ============================================================================================================
REWARD_KEY, ENTROPY_KEY = "critic/score/mean", "actor/entropy"


def _smooth(y, w):
    if w <= 1 or len(y) < w:
        return y
    k = np.ones(w) / w
    pad = w // 2
    yp = np.concatenate([np.full(pad, y[0]), y, np.full(w - 1 - pad, y[-1])])
    return np.convolve(yp, k, mode="valid")


def fig4_training_curves(D, out_dir, smooth=9):
    methods = [m for m in D.sweep_methods() if D.train_curve(m, REWARD_KEY)]
    if not methods:
        print("[figs] fig4 skipped: no train_metrics.csv in any trained run")
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.9, 2.4))
    rows, max_step = [], 0
    for m in methods:
        for ax, key in ((a1, REWARD_KEY), (a2, ENTROPY_KEY)):
            cur = D.train_curve(m, key)
            if not cur:
                continue
            xs = np.array(sorted(cur))
            ys = np.array([cur[x] for x in xs])
            max_step = max(max_step, xs.max())
            ax.plot(xs, ys, color=color(D, m), lw=0.8, alpha=0.3)
            ax.plot(xs, _smooth(ys, smooth), color=color(D, m), lw=1.6, label=label(m) if ax is a1 else None)
            rows += [{"method": label(m), "metric": key, "step": int(x), "value": float(y)} for x, y in zip(xs, ys)]
    a1.set_title("(a) Mean training reward (+1 / 0 / −1)")
    a2.set_title("(b) Mean token entropy of rollouts")
    for ax in (a1, a2):
        ax.set_xlabel("training step")
        ax.set_xlim(0, max_step)
    fig.text(0.995, 0.005, f"thin: per step; thick: {smooth}-step moving average", ha="right", va="bottom",
             fontsize=6.5, color=MUTED, style="italic")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.legend(*a1.get_legend_handles_labels(), loc="lower center", ncol=min(len(methods), 3),
               bbox_to_anchor=(0.5, 1.0), fontsize=7.5)
    _save(fig, out_dir, "fig4_appendix_training_curves", rows)


# ============================================================================================================
# Fig 5: per-step outcomes of the training rollouts (the collapse cascade at full resolution)
# ============================================================================================================
ROLLOUT_KEYS = (("critic/rewards/correct", "correct", C_COR), ("critic/rewards/wrong", "wrong", C_WRG),
                ("critic/rewards/abstain", "abstain", C_ABS))
TRUNC_KEY, NOBOX_KEY = "response_length/clip_ratio", "critic/rewards/no_box"


def fig5_rollout_outcomes(D, out_dir):
    """Top: share of the step's training rollouts (TRAIN_BS x ROLLOUT_N, all bins) that are correct / wrong /
    abstain, every step. Fig 1 samples the dynamics set only every 25 steps, so it draws a collapse as one straight
    segment; this shows its onset and speed. Bottom: share of rollouts cut off at the token limit and share without
    a single closed box (graded wrong, so a subset of the red band)."""
    methods = [m for m in D.sweep_methods() if all(D.train_curve(m, k) for k, _, _ in ROLLOUT_KEYS)]
    if not methods:
        print("[figs] fig5 skipped: no critic/rewards/{correct,wrong,abstain} in any train_metrics.csv")
        return
    fig, axes = plt.subplots(2, len(methods), figsize=(2.3 * len(methods), 3.9), sharex=True, squeeze=False,
                             gridspec_kw={"height_ratios": (2, 1)})
    rows, max_step = [], 0
    for j, m in enumerate(methods):
        cur = {k: D.train_curve(m, k) for k, _, _ in ROLLOUT_KEYS}
        steps = sorted(set.intersection(*(set(c) for c in cur.values())))
        max_step = max(max_step, steps[-1])
        ys = [np.array([cur[k][s] for s in steps]) for k, _, _ in ROLLOUT_KEYS]
        ax = axes[0, j]
        ax.stackplot(steps, *ys, colors=[c for _, _, c in ROLLOUT_KEYS], linewidth=0)
        ax.grid(False)
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1])
        ax.set_title(label(m, sep="\n"))
        col = D.collapse_step(m)
        if col is not None:   # first dynamics point with known-bin answer rate < 50% (Fig 1's marker)
            ax.plot([col], [1.0], marker="v", color=INK, ms=5, clip_on=False, zorder=5)
        for s, c, w, a in zip(steps, *ys):
            rows.append({"method": label(m), "step": int(s), "P_correct": float(c), "P_wrong": float(w),
                         "P_abstain": float(a)})
        ax = axes[1, j]
        for key, name, c, ls in ((TRUNC_KEY, "truncated", INK2, "-"), (NOBOX_KEY, "no box", C_WRG, DASH)):
            cv = D.train_curve(m, key)
            if cv:
                xs = sorted(cv)
                ax.plot(xs, [cv[x] for x in xs], color=c, lw=1.2, ls=ls, label=name)
                for x in xs:
                    rows.append({"method": label(m), "step": int(x), f"P_{name.replace(' ', '_')}": cv[x]})
        ax.set_ylim(0, 1.02)
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlabel("training step")
        if j == 0:
            axes[0, j].set_ylabel("training rollouts\n(fraction)")
            ax.set_ylabel("format\n(fraction)")
    for ax in axes.flat:
        ax.set_xlim(0, max_step)
    handles = [Patch(color=c, label=n) for _, n, c in ROLLOUT_KEYS]
    handles += [Line2D([], [], color=INK2, lw=1.2, label="truncated at max length"),
                Line2D([], [], color=C_WRG, lw=1.2, ls=DASH, label="no boxed answer")]
    if any(D.collapse_step(m) is not None for m in methods):
        handles.append(Line2D([], [], marker="v", color=INK, ls="", ms=5, label="collapse (Fig. 1)"))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 3), bbox_to_anchor=(0.5, 1.0),
               fontsize=7.5)
    # rows mix outcome and format records; write them with a common header
    keys = ["method", "step", "P_correct", "P_wrong", "P_abstain", "P_truncated", "P_no_box"]
    _save(fig, out_dir, "fig5_rollout_outcomes", [{k: r.get(k, "") for k in keys} for r in rows])


def make_all(D, out_dir):
    fig1_dynamics(D, out_dir)
    crossings = fig2_answer_rate(D, out_dir)
    fig3_passk_majk(D, out_dir)
    fig4_training_curves(D, out_dir)
    fig5_rollout_outcomes(D, out_dir)
    return crossings
