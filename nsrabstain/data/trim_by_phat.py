"""Dry-run preview of the flat training-set trim in build_splits.py (DEVIATIONS 3.10). Writes nothing.

Keeps every known question, --partial_per_level random partial questions at each p_hat level, and the largest random
set of unknown questions that keeps mean p_hat above --min_mean_p_hat. Reports bin counts, mean p_hat and the p_hat
histogram before and after. It calls build_splits.trim_train, so with the same seed it keeps exactly the rows
build_splits.py would. Run it on the full probed pool: train_untrimmed.parquet, or a train.parquet that was built
with --trim none.

Usage:
  python nsrabstain/data/trim_by_phat.py <train parquet> [--partial_per_level 340] [--min_mean_p_hat 0.5] [--seed 0]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from build_splits import composition, p_hat_levels, trim_train  # noqa: E402
from nsrqa.data_io import BINS, read_rows  # noqa: E402


def summary(rows) -> str:
    c = composition(rows)
    return f"n={c['n']}  " + "  ".join(f"{b}={c[b]}" for b in BINS) + f"  mean p_hat={c['mean_p_hat']:.5f}"


def histogram(rows) -> str:
    lv = {round(x * 16): c for x, c in p_hat_levels(rows).items()}
    return "  ".join(f"{k}:{lv.get(k, 0)}" for k in range(17))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("--partial_per_level", type=int, default=340, help="partial questions kept per p_hat level")
    ap.add_argument("--min_mean_p_hat", type=float, default=0.5, help="unknown questions kept while mean p_hat > this")
    ap.add_argument("--seed", type=int, default=0, help="same as build_splits.py --seed (SPLIT_SEED)")
    args = ap.parse_args()

    rows = read_rows(args.parquet)
    print(f"before: {summary(rows)}")
    print(f"        p_hat x16 -> count  {histogram(rows)}")
    kept, info = trim_train(rows, args.partial_per_level, args.min_mean_p_hat, args.seed)
    k = info["kept"]
    print(f"keeping all {k['known']} known, {args.partial_per_level} partial per level ({k['partial']}), "
          f"{k['unknown']} random unknown (mean p_hat > {args.min_mean_p_hat})")
    print(f"after:  {summary(kept)}")
    print(f"        p_hat x16 -> count  {histogram(kept)}")


if __name__ == "__main__":
    main()
