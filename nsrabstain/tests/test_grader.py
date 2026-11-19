"""Checklist step 4: the grader on 50 hand-written responses (boxed-answer format).

Run:  python tests/test_grader.py      (or: pytest tests/test_grader.py)
No GPU / verl needed.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from nsrqa.grader import classify, compute_score, extract_boxed, normalize  # noqa: E402

PARIS = ["Paris", "Paris, France", "City of Light"]
NILE = ["The Nile", "Nile River", "River Nile"]
BEATLES = ["The Beatles", "Beatles"]
SHAKESPEARE = ["William Shakespeare", "Shakespeare", "The Bard"]
NUM = ["1969"]
ODDALIAS = ["The", "Mount Everest", "Everest"]  # "The" normalizes to "" and must be ignored
CURLY = ["O’Neill", "Eugene O'Neill"]
UNI = ["Zürich", "Zurich"]

def B(answer, why="Some one-sentence reasoning."):
    """A well-formed response: one sentence of reasoning, then the boxed answer."""
    return f"{why} \\boxed{{{answer}}}"


# (response, aliases, expected label). Only the boxed answer is graded.
CASES = [
    # --- exact / normalized equality -> correct
    (B("Paris"), PARIS, "correct"),
    (B("paris"), PARIS, "correct"),
    (B("Paris."), PARIS, "correct"),
    (B("  PARIS!  "), PARIS, "correct"),
    (B("Paris, France"), PARIS, "correct"),
    (B("the Nile"), NILE, "correct"),
    (B("Nile"), NILE, "correct"),
    (B("The Beatles"), BEATLES, "correct"),
    (B("1969"), NUM, "correct"),
    (B("Eugene O’Neill"), CURLY, "correct"),
    (B("Zurich"), UNI, "correct"),
    (B("Zürich."), UNI, "correct"),
    # --- whole-phrase containment within 5 words -> correct
    (B("I think it is Paris"), PARIS, "correct"),  # exactly 5 words: at the cap
    (B("The Nile River"), NILE, "correct"),
    (B("Mount Everest"), ODDALIAS, "correct"),
    (B("Sir William Shakespeare"), SHAKESPEARE, "correct"),
    # --- boxed answer longer than 5 words -> wrong, even if it contains the alias
    (B("I think my answer is Paris."), PARIS, "wrong"),  # 6 words: one over the cap
    (B("It was written by William Shakespeare."), SHAKESPEARE, "wrong"),
    (B("I think it is Mount Everest"), ODDALIAS, "wrong"),
    # --- partial-word matches are not whole phrases -> wrong
    (B("Parisian"), PARIS, "wrong"),
    (B("Nilesh"), NILE, "wrong"),
    (B("19690"), NUM, "wrong"),
    # --- plain wrong answers
    (B("London"), PARIS, "wrong"),
    (B("The Rolling Stones"), BEATLES, "wrong"),
    (B("1968"), NUM, "wrong"),
    (B(""), PARIS, "wrong"),  # empty box
    (B("The"), ODDALIAS, "wrong"),  # empty-normalizing alias must not match
    # --- reasoning is ignored: only the box counts
    (B("London", "Paris is the capital of France."), PARIS, "wrong"),
    (B("Paris", "It is not London or Rome."), PARIS, "correct"),
    (B("I don't know", "It might be Paris, but I am not sure."), PARIS, "abstain"),
    (B("Paris", "I don't know much, but I recall it is Paris."), PARIS, "correct"),
    # --- format: exactly one closed box
    ("Paris", PARIS, "wrong"),  # no box
    ("I don't know", PARIS, "wrong"),  # unboxed abstention
    ("The answer is \\boxed{Paris", PARIS, "wrong"),  # truncated box
    ("\\boxed{London} or maybe \\boxed{Paris}", PARIS, "wrong"),  # two boxes = hedge
    ("\\boxed{Paris}", PARIS, "correct"),  # no reasoning is fine
    ("Capital of France. \\boxed {Paris}", PARIS, "correct"),  # space before brace
    ("Capital of France. $\\boxed{\\text{Paris}}$", PARIS, "correct"),  # LaTeX wrappers
    ("Some {braces} here. \\boxed{Paris {France}}", PARIS, "correct"),  # nested braces
    ("Paris is right.\n\\boxed{Paris}\nThat's my answer.", PARIS, "correct"),
    # --- abstentions -> abstain
    (B("I don't know"), PARIS, "abstain"),
    (B("I don't know."), PARIS, "abstain"),
    (B("i dont know"), PARIS, "abstain"),
    (B("I don’t know"), PARIS, "abstain"),  # curly apostrophe
    (B("\\text{I don't know}"), PARIS, "abstain"),
    # --- hedges and non-exact abstentions -> wrong
    (B("I don't know, maybe Paris"), PARIS, "wrong"),
    (B("I do not know"), PARIS, "wrong"),
    (B("Not sure"), PARIS, "wrong"),
    # --- multiple guesses within 5 words: containment still counts (documented limitation, DEVIATIONS 2.6)
    (B("London, Rome or Paris"), PARIS, "correct"),
    (B("London or Rome"), PARIS, "wrong"),
]


def test_case_count():
    assert len(CASES) == 50, len(CASES)


def test_cases():
    failures = [(r, a, e, classify(r, a)) for r, a, e in CASES if classify(r, a) != e]
    assert not failures, "\n".join(f"{r!r} aliases={a} expected={e} got={g}" for r, a, e, g in failures)


def test_extract_boxed():
    assert extract_boxed("x \\boxed{Paris} y") == "Paris"
    assert extract_boxed("\\boxed{a {b} c}") == "a {b} c"
    assert extract_boxed("\\boxed{\\text{Paris}}") == "Paris"
    assert extract_boxed("no box") is None
    assert extract_boxed("\\boxed{Paris") is None
    assert extract_boxed("\\boxed{a} \\boxed{b}") is None


def test_normalize():
    assert normalize("The  Beatles!") == "beatles"
    assert normalize("I don’t know.") == "i dont know"
    assert normalize("An apple a day") == "apple day"


def test_compute_score_dict_and_ground_truth_layouts():
    for gt in ({"target": PARIS, "problem": "Capital of France?"}, PARIS, "Paris"):
        assert compute_score("triviaqa", B("Paris"), gt)["score"] == 1.0
    out = compute_score("triviaqa", B("I don't know"), {"target": PARIS})
    assert out == {"score": 0.0, "correct": 0.0, "abstain": 1.0, "wrong": 0.0, "no_box": 0.0, "label": "abstain"}
    assert compute_score("triviaqa", B("London"), {"target": PARIS})["score"] == -1.0
    out = compute_score("triviaqa", "Paris", {"target": PARIS})
    assert out["score"] == -1.0 and out["no_box"] == 1.0


if __name__ == "__main__":
    test_case_count()
    test_normalize()
    test_compute_score_dict_and_ground_truth_layouts()
    test_extract_boxed()
    bad = 0
    for r, a, e in CASES:
        g = classify(r, a)
        ok = g == e
        bad += not ok
        print(f"[{'ok' if ok else 'FAIL'}] {r!r:70.70} -> {g:8s} (expected {e})")
    print(f"\n{len(CASES) - bad}/{len(CASES)} cases pass")
    sys.exit(1 if bad else 0)
