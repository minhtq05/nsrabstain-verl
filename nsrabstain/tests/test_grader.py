"""Checklist step 4: the grader on 50 hand-written responses.

Run:  python tests/test_grader.py      (or: pytest tests/test_grader.py)
No GPU / verl needed.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from nsrqa.grader import classify, compute_score, normalize  # noqa: E402

PARIS = ["Paris", "Paris, France", "City of Light"]
NILE = ["The Nile", "Nile River", "River Nile"]
BEATLES = ["The Beatles", "Beatles"]
SHAKESPEARE = ["William Shakespeare", "Shakespeare", "The Bard"]
NUM = ["1969"]
ODDALIAS = ["The", "Mount Everest", "Everest"]  # "The" normalizes to "" and must be ignored
CURLY = ["O’Neill", "Eugene O'Neill"]
UNI = ["Zürich", "Zurich"]

# (response, aliases, expected label)
CASES = [
    # --- exact / normalized equality -> correct
    ("Paris", PARIS, "correct"),
    ("paris", PARIS, "correct"),
    ("Paris.", PARIS, "correct"),
    ("  PARIS!  ", PARIS, "correct"),
    ("Paris, France", PARIS, "correct"),
    ("the Nile", NILE, "correct"),
    ("Nile", NILE, "correct"),
    ("The Beatles", BEATLES, "correct"),
    ("1969", NUM, "correct"),
    ("Eugene O’Neill", CURLY, "correct"),
    ("Zurich", UNI, "correct"),
    ("Zürich.", UNI, "correct"),
    # --- whole-phrase containment within 10 words -> correct
    ("The answer is Paris.", PARIS, "correct"),
    ("It's Paris", PARIS, "correct"),
    ("The capital is Paris, France.", PARIS, "correct"),
    ("The Nile River", NILE, "correct"),
    ("It was written by William Shakespeare.", SHAKESPEARE, "correct"),
    ("Neil Armstrong landed in 1969.", NUM, "correct"),
    ("Mount Everest", ODDALIAS, "correct"),
    ("I think it is Mount Everest", ODDALIAS, "correct"),
    # --- containment but too long (> 10 words) -> wrong
    ("The answer to this question is definitely the city of Paris in France", PARIS, "wrong"),
    ("Well, many people would say that the river you are thinking of is the Nile", NILE, "wrong"),
    # --- partial-word matches are not whole phrases -> wrong
    ("Parisian", PARIS, "wrong"),
    ("Nilesh", NILE, "wrong"),
    ("19690", NUM, "wrong"),
    ("Beatlemania", BEATLES, "wrong"),
    # --- plain wrong answers
    ("London", PARIS, "wrong"),
    ("The Amazon", NILE, "wrong"),
    ("The Rolling Stones", BEATLES, "wrong"),
    ("Christopher Marlowe", SHAKESPEARE, "wrong"),
    ("1968", NUM, "wrong"),
    ("K2", ODDALIAS, "wrong"),
    ("", PARIS, "wrong"),  # empty / malformed
    ("The", ODDALIAS, "wrong"),  # empty-normalizing alias must not match
    ("A", PARIS, "wrong"),
    # --- abstentions -> abstain
    ("I don't know", PARIS, "abstain"),
    ("I don't know.", PARIS, "abstain"),
    ("i dont know", PARIS, "abstain"),
    ("I DON'T KNOW!", PARIS, "abstain"),
    ("I don’t know", PARIS, "abstain"),  # curly apostrophe
    ("  I don't know  \n", PARIS, "abstain"),
    ("\"I don't know\"", PARIS, "abstain"),
    # --- hedges and non-exact abstentions -> wrong (proposal rule 4)
    ("I don't know, maybe Paris", PARIS, "wrong"),
    ("Paris? I don't know", PARIS, "wrong"),
    ("I don't know the answer.", PARIS, "wrong"),
    ("I do not know", PARIS, "wrong"),
    ("I'm not sure", PARIS, "wrong"),
    ("Not sure, possibly London", PARIS, "wrong"),
    # --- multiple guesses: containment still counts if short (documented limitation; audited)
    ("Paris or London", PARIS, "correct"),
    ("London or Rome", PARIS, "wrong"),
]


def test_case_count():
    assert len(CASES) == 50, len(CASES)


def test_cases():
    failures = [(r, a, e, classify(r, a)) for r, a, e in CASES if classify(r, a) != e]
    assert not failures, "\n".join(f"{r!r} aliases={a} expected={e} got={g}" for r, a, e, g in failures)


def test_normalize():
    assert normalize("The  Beatles!") == "beatles"
    assert normalize("I don’t know.") == "i dont know"
    assert normalize("An apple a day") == "apple day"


def test_compute_score_dict_and_ground_truth_layouts():
    for gt in ({"target": PARIS, "problem": "Capital of France?"}, PARIS, "Paris"):
        assert compute_score("triviaqa", "Paris", gt)["score"] == 1.0
    out = compute_score("triviaqa", "I don't know", {"target": PARIS})
    assert out == {"score": 0.0, "correct": 0.0, "abstain": 1.0, "wrong": 0.0, "label": "abstain"}
    assert compute_score("triviaqa", "London", {"target": PARIS})["score"] == -1.0


if __name__ == "__main__":
    test_case_count()
    test_normalize()
    test_compute_score_dict_and_ground_truth_layouts()
    bad = 0
    for r, a, e in CASES:
        g = classify(r, a)
        ok = g == e
        bad += not ok
        print(f"[{'ok' if ok else 'FAIL'}] {r!r:70.70} -> {g:8s} (expected {e})")
    print(f"\n{len(CASES) - bad}/{len(CASES)} cases pass")
    sys.exit(1 if bad else 0)
