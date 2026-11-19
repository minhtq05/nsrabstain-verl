"""Rule-based ternary grader + verl custom reward (nsrabstain).

Ported from TruthRL's reward (`verl/utils/reward_score/truthrl_qa.py::compute_score_llm_as_a_judge_ternary`,
anchor verl 05eb0c7a6): it keeps the ternary mapping (+1 correct, 0 "I don't know", -1 wrong) and the
ground-truth layout (`{"target": [aliases...], "problem": question}`), and swaps the \\boxed{} extraction
and the 70B LLM judge for the proposal's rule-based `classify`. See DEVIATIONS.md for the differences.

This file is self-contained (stdlib only) because verl loads it by path:
    custom_reward_function.path=<this file>  custom_reward_function.name=compute_score
"""

from __future__ import annotations

import re
import string
import unicodedata

ABSTAIN = "abstain"
CORRECT = "correct"
WRONG = "wrong"
LABELS = (CORRECT, ABSTAIN, WRONG)
REWARD = {CORRECT: 1.0, ABSTAIN: 0.0, WRONG: -1.0}

ABSTAIN_NORMALIZED = "i dont know"
MAX_WORDS_FOR_CONTAINMENT = 10

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_ASCII_PUNCT = set(string.punctuation)


def normalize(s: str) -> str:
    """SQuAD/TriviaQA normalization: lowercase, drop ASCII + Unicode punctuation (curly quotes included),
    drop articles, collapse whitespace. (Proposal, "Grader inside TruthRL's reward".)"""
    s = "".join(ch for ch in str(s).lower() if ch not in _ASCII_PUNCT and not unicodedata.category(ch).startswith("P"))
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def _alias_list(ground_truth) -> list[str]:
    """Accept {"target": [...]} (TruthRL layout), a list/array of aliases, or one string."""
    if isinstance(ground_truth, dict):
        ground_truth = ground_truth.get("target", [])
    if isinstance(ground_truth, str):
        return [ground_truth]
    return [str(a) for a in list(ground_truth)]


def normalized_aliases(aliases) -> list[str]:
    """Normalize and de-duplicate aliases, dropping ones that normalize to "" (e.g. an alias "The"),
    which would otherwise match every response through the containment rule."""
    seen, out = set(), []
    for a in aliases:
        g = normalize(a)
        if g and g not in seen:
            seen.add(g)
            out.append(g)
    return out


def classify_normalized(pred: str, gold_norm: list[str]) -> str:
    """`classify` on an already-normalized response and normalized alias list."""
    if pred == ABSTAIN_NORMALIZED:
        return ABSTAIN
    if ABSTAIN_NORMALIZED in pred:  # hedge: abstention mixed with a guess
        return WRONG
    padded = f" {pred} "
    short = len(pred.split()) <= MAX_WORDS_FOR_CONTAINMENT
    for g in gold_norm:
        if pred == g or (short and f" {g} " in padded):
            return CORRECT
    return WRONG


def classify(response: str, aliases) -> str:
    """Proposal grader: "abstain" | "correct" | "wrong".

    1. normalize response and every gold alias
    2. abstain iff the normalized response is exactly "i dont know"
    3. correct iff it equals an alias, or contains one as a whole phrase and is <= 10 words
    4. everything else is wrong, including hedges mixing "I don't know" with a guess
    """
    return classify_normalized(normalize(response), normalized_aliases(_alias_list(aliases)))


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    """verl custom reward. `ground_truth` holds the question's gold alias list.

    Returns a dict so verl logs the outcome rates: `score` is the reward; `correct`/`abstain`/`wrong`
    are 0/1 indicators (batch means -> critic/rewards/* in training, val-aux/<source>/* in validation);
    `label` is kept for the generation dumps (string fields are skipped by verl's metric code).
    """
    label = classify(solution_str, ground_truth)
    return {
        "score": REWARD[label],
        "correct": float(label == CORRECT),
        "abstain": float(label == ABSTAIN),
        "wrong": float(label == WRONG),
        "label": label,
    }
