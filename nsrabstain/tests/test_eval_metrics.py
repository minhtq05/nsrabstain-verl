"""pass@k, maj@k and format-failure helpers of eval/analyze.py (used by eval/report.py and run_eval.sh's summary).

Run:  python tests/test_eval_metrics.py      (or: pytest tests/test_eval_metrics.py)
No GPU / verl needed.
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from analyze import format_failures, maj_at_k, pass_at_k, powers_of_two  # noqa: E402

ALIASES = ["Paris", "Paris, France"]


def rec(preds, n_correct=0, **kw):
    return {"qid": "q", "aliases": ALIASES, "n": len(preds), "n_correct": n_correct, "preds": preds, **kw}


def test_pass_at_k_unbiased():
    r = rec([None] * 4, n_correct=1)  # n = 4, c = 1
    pk = pass_at_k([r], [1, 2, 4, 8])
    assert math.isclose(pk[1][0], 0.25)
    assert math.isclose(pk[2][0], 1 - math.comb(3, 2) / math.comb(4, 2))  # 0.5
    assert math.isclose(pk[4][0], 1.0)
    assert 8 not in pk  # k > n is left out


def test_maj_at_k_votes():
    # 3 x paris (correct), 1 x "i dont know": the majority is correct for k = n
    r = rec(["paris", "paris", "i dont know", "paris"])
    mk = maj_at_k([r], [1, 4])
    assert np.allclose(mk[4][0], [1, 0, 0])
    assert np.allclose(mk[1][0], [0.75, 0.25, 0])  # k = 1 averages all single samples exactly


def test_maj_at_k_tie_and_no_box():
    # tie between a wrong answer and "I don't know": split evenly; a box-less sample does not vote
    r = rec(["london", "i dont know", None, None])
    mk = maj_at_k([r], [4])
    assert np.allclose(mk[4][0], [0, 0.5, 0.5])
    # all samples without a box: wrong
    assert np.allclose(maj_at_k([rec([None, None])], [2])[2][0], [0, 0, 1])


def test_maj_at_k_whole_phrase_match():
    # "paris france" contains the alias "paris" as a whole phrase -> correct, as in the grader
    assert np.allclose(maj_at_k([rec(["paris france"])], [1])[1][0], [1, 0, 0])


def test_format_failures():
    recs = [{"n": 2, "n_no_box": 1, "n_truncated": 1}, {"n": 2, "n_no_box": 0, "n_truncated": 0}]
    assert format_failures(recs) == {"no_box": 0.25, "truncated": 0.25}
    # fallback for old files without n_no_box
    old = [{"n": 2, "responses": ["x \\boxed{Paris}", "no box here"]}]
    assert format_failures(old)["no_box"] == 0.5


def test_powers_of_two():
    assert powers_of_two(16) == [1, 2, 4, 8, 16]
    assert powers_of_two(12) == [1, 2, 4, 8]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"[ok] {name}")
    print("all eval-metric tests pass")
