"""Checklist steps 3b + 5: assign knowledge bins from the probe outputs and write the final splits.

Inputs:
  --pools_dir  <data>/pools/{train_pool,dev_pool,nq_open,popqa}.parquet   (data/prepare_data.py)
  --probe_dir  <data>/probe/{train_pool,dev_pool,nq_open,popqa}.jsonl     (eval/generate.py, forced, n=16, T=1)

Bins (proposal): known p_hat >= 0.75, partial 0 < p_hat < 0.75, unknown p_hat = 0; fixed for the whole study.

Training-set trim (--trim_partial N_PARTIAL, --trim_unknown N_UNKNOWN; DEVIATIONS 3.10): drop the N_PARTIAL
partial questions with the lowest p_hat and N_UNKNOWN random unknown questions from the probed train pool.
Defaults 4000 / 16000 take the 32k probed pool down to 12,000. Set both to 0 to keep the natural bin mix.

Outputs (--out_dir):
  train.parquet           training questions (trimmed train pool)           data_source=triviaqa
  train_untrimmed.parquet the full probed train pool (only when trimming)
  test_triviaqa.parquet   2,000 random dev-pool questions                   data_source=triviaqa
  dynamics.parquet        500 other dev-pool questions, equal per bin       data_source=triviaqa_dyn_<bin>
                          (verl groups validation metrics by data_source, so the training log shows
                          correct/abstain/wrong per bin at every test_freq)
  nq_open.parquet, popqa.parquet                                            OOD test sets, with bins
  train_unk<PCT>.parquet  optional SQ4 mixtures (--unknown_fracs 0.2 0.8)
  composition.json / composition.md   bin composition of every split, plus the number of probe generations
                          per pool (and per bin) that stopped at the max-token limit (_probe_truncated)
"""

import argparse
import copy
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from nsrqa.data_io import BINS, assign_bin, read_jsonl, read_rows, write_rows  # noqa: E402
from nsrqa.prompts import build_messages  # noqa: E402

POOLS = ("train_pool", "dev_pool", "nq_open", "popqa")


def attach_bins(rows, probe, name):
    by_qid = {r["qid"]: r for r in probe}
    missing = [r["extra_info"]["qid"] for r in rows if r["extra_info"]["qid"] not in by_qid]
    if missing:
        raise SystemExit(f"[{name}] {len(missing)} questions have no probe result (e.g. {missing[:3]})")
    forced_abstain = 0
    for r in rows:
        pr = by_qid[r["extra_info"]["qid"]]
        p_hat = pr["n_correct"] / pr["n"]
        forced_abstain += pr["n_abstain"]
        r["extra_info"]["p_hat"] = float(p_hat)
        r["extra_info"]["bin"] = assign_bin(p_hat)
    return rows, forced_abstain / max(sum(by_qid[r["extra_info"]["qid"]]["n"] for r in rows), 1)


def _n_truncated(pr):
    """Probe samples of one question that hit max_tokens (finish_reason "length") instead of stopping on EOS.
    Older probe files have no n_truncated field; fall back to finish_reasons, else None (unknown)."""
    if "n_truncated" in pr:
        return int(pr["n_truncated"])
    if "finish_reasons" in pr:
        return sum(fr == "length" for fr in pr["finish_reasons"])
    return None


def truncation(rows, probe):
    """Pool-wide count of probe generations stopped by the max_tokens limit, overall and per bin
    (call after attach_bins). Returns None when the probe file does not record finish reasons."""
    by_qid = {r["qid"]: r for r in probe}
    per_q = [(r["extra_info"]["bin"], by_qid[r["extra_info"]["qid"]]) for r in rows]
    if any(_n_truncated(pr) is None for _, pr in per_q):
        return None

    def stats(items):
        n = sum(pr["n"] for _, pr in items)
        t = sum(_n_truncated(pr) for _, pr in items)
        return {"n_samples": n, "n_truncated": t, "frac": t / max(n, 1),
                "questions_any_truncated": sum(_n_truncated(pr) > 0 for _, pr in items)}

    return {**stats(per_q), "per_bin": {b: stats([x for x in per_q if x[0] == b]) for b in BINS}}


def composition(rows):
    c = Counter(r["extra_info"]["bin"] for r in rows)
    n = len(rows)
    out = {"n": n, **{b: c.get(b, 0) for b in BINS}, **{f"{b}_frac": c.get(b, 0) / max(n, 1) for b in BINS}}
    out["mean_p_hat"] = float(np.mean([r["extra_info"]["p_hat"] for r in rows])) if rows else float("nan")
    return out


def reindex(rows, split, data_source=None):
    for i, r in enumerate(rows):
        r["extra_info"]["index"] = i
        r["extra_info"]["split"] = split
        if data_source is not None:
            r["data_source"] = data_source(r)
    return rows


def trim_train(rows, n_partial, n_unknown, seed):
    """Drop the n_partial lowest-p_hat partial rows and n_unknown random unknown rows. Returns (kept, info).

    p_hat is k/16, so the cutoff value is usually shared by many rows: a seeded shuffle comes first and the
    sort is stable, so the tied rows that get dropped are random. The same shuffle picks the unknown rows.
    Uses its own generator (not the RandomState that draws test/dynamics), so those splits do not change.
    """
    order = np.random.default_rng(seed).permutation(len(rows)).tolist()
    partial = sorted((i for i in order if rows[i]["extra_info"]["bin"] == "partial"),
                     key=lambda i: rows[i]["extra_info"]["p_hat"])  # stable: ties keep the shuffled order
    unknown = [i for i in order if rows[i]["extra_info"]["bin"] == "unknown"]
    if len(partial) < n_partial or len(unknown) < n_unknown:
        raise SystemExit(f"trim: not enough rows: partial={len(partial)} (need {n_partial}), "
                         f"unknown={len(unknown)} (need {n_unknown})")

    drop_partial, drop_unknown = partial[:n_partial], unknown[:n_unknown]
    p = [rows[i]["extra_info"]["p_hat"] for i in partial]
    cutoff = p[n_partial - 1] if n_partial else None
    info = {
        "n_partial": n_partial, "n_unknown": n_unknown, "seed": seed,
        "n_before": len(rows), "n_after": len(rows) - n_partial - n_unknown,
        "partial_cutoff_p_hat": cutoff,
        "partial_tied_at_cutoff": sum(x == cutoff for x in p) if n_partial else 0,
        "partial_tied_dropped": sum(x == cutoff for x in p[:n_partial]) if n_partial else 0,
        "dropped_partial_qids": [rows[i]["extra_info"]["qid"] for i in drop_partial],
        "dropped_unknown_qids": [rows[i]["extra_info"]["qid"] for i in drop_unknown],
    }
    drop = set(drop_partial) | set(drop_unknown)
    return [r for i, r in enumerate(rows) if i not in drop], info


def make_mixture(train, unknown_frac, rng, size=0):
    """SQ4: training mixture with a given share of unknown questions. size=0 -> the largest size the pool allows."""
    unk = [r for r in train if r["extra_info"]["bin"] == "unknown"]
    rest = [r for r in train if r["extra_info"]["bin"] != "unknown"]
    max_size = int(min(len(unk) / unknown_frac if unknown_frac > 0 else float("inf"),
                       len(rest) / (1 - unknown_frac) if unknown_frac < 1 else float("inf")))
    size = size or max_size
    if size > max_size:
        raise SystemExit(f"mixture unknown={unknown_frac}: size {size} > max {max_size} from this pool; "
                         "probe a larger train pool (prepare_data.py --n_train)")
    n_unk = int(round(size * unknown_frac))
    pick = [unk[i] for i in rng.permutation(len(unk))[:n_unk]] + [rest[i] for i in rng.permutation(len(rest))[: size - n_unk]]
    return [pick[i] for i in rng.permutation(len(pick))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pools_dir", required=True)
    p.add_argument("--probe_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_test", type=int, default=2000)
    p.add_argument("--n_dynamics", type=int, default=500)
    p.add_argument("--unknown_fracs", type=float, nargs="*", default=[], help="SQ4 mixtures, e.g. 0.2 0.8")
    p.add_argument("--mixture_size", type=int, default=0)
    p.add_argument("--trim_partial", type=int, default=4000,
                   help="drop this many lowest-p_hat partial questions from train (0 = none)")
    p.add_argument("--trim_unknown", type=int, default=16000,
                   help="drop this many random unknown questions from train (0 = none)")
    args = p.parse_args()
    rng = np.random.RandomState(args.seed)

    data, forced_abstain, truncated = {}, {}, {}
    for name in POOLS:
        rows = read_rows(os.path.join(args.pools_dir, f"{name}.parquet"))
        for r in rows:  # always the current abstain prompt, even if the pool was written with an older one
            r["prompt"] = build_messages(r["extra_info"]["question"], "abstain")
        probe = read_jsonl(os.path.join(args.probe_dir, f"{name}.jsonl"))
        data[name], forced_abstain[name] = attach_bins(rows, probe, name)
        truncated[name] = truncation(data[name], probe)

    trim, untrimmed = None, None
    if args.trim_partial or args.trim_unknown:
        untrimmed = reindex(copy.deepcopy(data["train_pool"]), "train")  # copy: reindex mutates rows
        kept, trim = trim_train(data["train_pool"], args.trim_partial, args.trim_unknown, args.seed)
        train = reindex(kept, "train")
    else:
        train = reindex(data["train_pool"], "train")

    # dev pool -> random test set, then an equal-per-bin dynamics set from the remainder (disjoint)
    dev = data["dev_pool"]
    perm = rng.permutation(len(dev))
    test = reindex([dev[i] for i in perm[: args.n_test]], "test")
    rest = [dev[i] for i in perm[args.n_test :]]
    per_bin = [args.n_dynamics // 3 + (1 if k < args.n_dynamics % 3 else 0) for k in range(3)]  # 167/167/166
    dyn = []
    for b, k in zip(BINS, per_bin):
        cand = [r for r in rest if r["extra_info"]["bin"] == b]
        if len(cand) < k:
            raise SystemExit(f"dynamics: need {k} '{b}' questions, dev-pool remainder has {len(cand)}; "
                             "increase prepare_data.py --n_dev")
        dyn += [cand[i] for i in rng.permutation(len(cand))[:k]]
    dyn = reindex(dyn, "dynamics", data_source=lambda r: f"triviaqa_dyn_{r['extra_info']['bin']}")
    assert not {r["extra_info"]["qid"] for r in dyn} & {r["extra_info"]["qid"] for r in test}

    nq = reindex(data["nq_open"], "test")
    popqa = reindex(data["popqa"], "test")

    splits = {"train": train}
    if untrimmed is not None:
        splits["train_untrimmed"] = untrimmed
    splits.update({"test_triviaqa": test, "dynamics": dyn, "nq_open": nq, "popqa": popqa})
    for frac in args.unknown_fracs:  # SQ4 mixtures are drawn from the trimmed train set
        name = f"train_unk{int(round(frac * 100))}"
        splits[name] = reindex(make_mixture(train, frac, rng, args.mixture_size), "train")

    os.makedirs(args.out_dir, exist_ok=True)
    comp = {}
    for name, rows in splits.items():
        write_rows(rows, os.path.join(args.out_dir, f"{name}.parquet"))
        comp[name] = composition(rows)
    comp["_forced_prompt_abstain_rate"] = forced_abstain
    comp["_probe_truncated"] = truncated
    if trim is not None:
        comp["_trim"] = trim
    with open(os.path.join(args.out_dir, "composition.json"), "w") as f:
        json.dump(comp, f, indent=2)

    lines = ["# Knowledge-bin composition", "",
             "Bins from 16 forced-prompt samples at T=1.0 (known p̂ ≥ 0.75, partial 0 < p̂ < 0.75, unknown p̂ = 0).", "",
             "| split | n | known | partial | unknown | mean p̂ |", "|---|---|---|---|---|---|"]
    def table_row(label, c):
        return (f"| {label} | {c['n']} | " + " | ".join(f"{c[b]} ({c[b + '_frac']:.1%})" for b in BINS)
                + f" | {c['mean_p_hat']:.3f} |")

    for name in splits:
        lines.append(table_row(name, comp[name]))
    if trim is not None:
        cut = "none" if trim["partial_cutoff_p_hat"] is None else f"{trim['partial_cutoff_p_hat']:.4f}"
        lines += ["", "## Train trim", "",
                  f"Seed {trim['seed']}: {trim['n_before']} -> {trim['n_after']}. "
                  f"Dropped the {trim['n_partial']} lowest-p̂ partial questions (p̂ ≤ {cut}; "
                  f"{trim['partial_tied_dropped']} of the {trim['partial_tied_at_cutoff']} tied at the cutoff) "
                  f"and {trim['n_unknown']} random unknown questions. Dropped qids are in composition.json (_trim).",
                  "", "| train | n | known | partial | unknown | mean p̂ |", "|---|---|---|---|---|---|",
                  table_row("before trim", comp["train_untrimmed"]),
                  table_row("after trim", comp["train"])]
    lines += ["", "Forced-prompt abstain rate per pool (should be ~0): "
              + ", ".join(f"{k}={v:.4f}" for k, v in forced_abstain.items())]

    def trunc_cell(s):
        return f"{s['n_truncated']} / {s['n_samples']} ({s['frac']:.2%})"

    lines += ["", "## Probe generations stopped by the max-token limit", "",
              "Samples whose vLLM finish_reason is `length` (cut off at max_tokens instead of ending on EOS). "
              "A cut-off sample usually has no closed box and is graded wrong, which lowers p̂.", "",
              "| pool | truncated / samples | questions with ≥1 | known | partial | unknown |",
              "|---|---|---|---|---|---|"]
    for name, s in truncated.items():
        if s is None:
            lines.append(f"| {name} | not recorded (probe file has no n_truncated / finish_reasons) | | | | |")
        else:
            lines.append(f"| {name} | {trunc_cell(s)} | {s['questions_any_truncated']} | "
                         + " | ".join(trunc_cell(s["per_bin"][b]) for b in BINS) + " |")
    with open(os.path.join(args.out_dir, "composition.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
