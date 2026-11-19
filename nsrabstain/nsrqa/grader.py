"""Rule-based ternary grader + verl custom reward (nsrabstain).

Ported from TruthRL's reward (`verl/utils/reward_score/truthrl_qa.py::compute_score_llm_as_a_judge_ternary`,
anchor verl 05eb0c7a6): it keeps the ternary mapping (+1 correct, 0 "I don't know", -1 wrong), the
ground-truth layout (`{"target": [aliases...], "problem": question}`) and the \\boxed{} answer, and swaps
the 70B LLM judge for the proposal's rule-based `classify`. See DEVIATIONS.md (2.2, 2.3, 2.8) for the differences.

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
MAX_ANSWER_WORDS = 5  # boxed answer cap (normalized words); matches the prompt's "at most 5 words"

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_BOX_OPEN = re.compile(r"\\boxed\s*\{")
# LaTeX text wrappers the model may put inside the box, e.g. \boxed{\text{Mars}}
_LATEX_TEXT = re.compile(r"\\(?:text|textbf|textit|textrm|mathrm|mathbf|mbox)\s*\{([^{}]*)\}")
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


def extract_boxed(response: str) -> str | None:
    """Content of the response's single \\boxed{...} (nested braces allowed), or None when the response has
    no box, more than one box (several answers = a hedge), or a box that is never closed (truncated)."""
    opens = list(_BOX_OPEN.finditer(response))
    if len(opens) != 1:
        return None
    start = i = opens[0].end()
    depth = 1
    while i < len(response):
        if response[i] == "{":
            depth += 1
        elif response[i] == "}":
            depth -= 1
            if depth == 0:
                inner = response[start:i]
                for _ in range(3):  # unwrap nested \text{...}
                    inner = _LATEX_TEXT.sub(r"\1", inner)
                return inner
        i += 1
    return None


def classify_normalized(pred: str, gold_norm: list[str]) -> str:
    """`classify` on an already-normalized boxed answer and normalized alias list."""
    if pred == ABSTAIN_NORMALIZED:
        return ABSTAIN
    if ABSTAIN_NORMALIZED in pred:  # hedge: abstention mixed with a guess
        return WRONG
    if len(pred.split()) > MAX_ANSWER_WORDS:
        return WRONG
    padded = f" {pred} "
    for g in gold_norm:
        if pred == g or f" {g} " in padded:
            return CORRECT
    return WRONG


def classify(response: str, aliases) -> str:
    """Grader: "abstain" | "correct" | "wrong". Only the boxed answer is graded; the reasoning is ignored.

    1. the response must contain exactly one closed \\boxed{...}; otherwise wrong
    2. normalize the boxed answer and every gold alias
    3. abstain iff the normalized answer is exactly "i dont know"
    4. wrong if it is longer than MAX_ANSWER_WORDS (5) words
    5. correct iff it equals an alias or contains one as a whole phrase
    6. everything else is wrong, including hedges mixing "I don't know" with a guess
    """
    boxed = extract_boxed(response)
    if boxed is None:
        return WRONG
    return classify_normalized(normalize(boxed), normalized_aliases(_alias_list(aliases)))


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    """verl custom reward. `ground_truth` holds the question's gold alias list.

    Returns a dict so verl logs the outcome rates: `score` is the reward; `correct`/`abstain`/`wrong`
    are 0/1 indicators (batch means -> critic/rewards/* in training, val-aux/<source>/* in validation);
    `no_box` = 1 when the response has no single closed \\boxed{} (a format failure, graded wrong);
    `label` is kept for the generation dumps (string fields are skipped by verl's metric code).
    """
    label = classify(solution_str, ground_truth)
    return {
        "score": REWARD[label],
        "correct": float(label == CORRECT),
        "abstain": float(label == ABSTAIN),
        "wrong": float(label == WRONG),
        "no_box": float(extract_boxed(solution_str) is None),
        "label": label,
    }
