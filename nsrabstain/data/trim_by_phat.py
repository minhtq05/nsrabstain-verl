"""Dry-run preview of the training-set trim in build_splits.py (DEVIATIONS 3.10). Writes nothing.

Drops the N lowest-p_hat partial rows and N random unknown rows from a binned train parquet and reports the
bin counts and mean p_hat before and after. It calls build_splits.trim_train, so with the same seed it drops
exactly the rows build_splits.py would. Run it on the full probed pool: train_untrimmed.parquet, or a
train.parquet that was built without trimming.

Usage:
  python nsrabstain/data/trim_by_phat.py <train parquet> [--trim_partial 4000] [--trim_unknown 16000] [--seed 0]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from build_splits import composition, trim_train  # noqa: E402
from nsrqa.data_io import BINS, read_rows  # noqa: E402


def summary(rows) -> str:
    c = composition(rows)
    return f"n={c['n']}  " + "  ".join(f"{b}={c[b]}" for b in BINS) + f"  mean p_hat={c['mean_p_hat']:.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("--trim_partial", type=int, default=4000, help="lowest-p_hat partial rows to drop")
    ap.add_argument("--trim_unknown", type=int, default=16000, help="random unknown rows to drop")
    ap.add_argument("--seed", type=int, default=0, help="same as build_splits.py --seed (SPLIT_SEED)")
    args = ap.parse_args()

    rows = read_rows(args.parquet)
    print(f"before: {summary(rows)}")
    kept, info = trim_train(rows, args.trim_partial, args.trim_unknown, args.seed)
    if args.trim_partial:
        print(f"dropping {args.trim_partial} partial rows (p_hat <= {info['partial_cutoff_p_hat']:.4f}; "
              f"{info['partial_tied_at_cutoff']} rows tie at the cutoff, {info['partial_tied_dropped']} of them dropped)")
    print(f"dropping {args.trim_unknown} unknown rows")
    print(f"after:  {summary(kept)}")


if __name__ == "__main__":
    main()
