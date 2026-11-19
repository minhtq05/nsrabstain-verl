"""Prompt templates (DEVIATIONS 3.5, 3.11). Both go through the model's chat template as a single user turn
(no system message is added here, so Qwen2.5's template inserts its default system prompt).

Format: instructions, then few-shot examples, then the question. The model writes at most one sentence of
reasoning and puts its final answer (at most 5 words) in \\boxed{}; the grader scores only the boxed text.

  abstain  training / evaluation prompt: 5 examples, one of which answers \\boxed{I don't know}
  forced   knowledge-probing prompt: no abstain option, the same examples minus the "I don't know" one
"""

ABSTAIN_ANSWER = "I don't know"

_FORMAT = (
    "Answer the trivia question below. Write at most one sentence for your reasoning, then give your final answer "
    "of at most 5 words inside \\boxed{}."
)
ABSTAIN_INSTRUCTION = (
    _FORMAT + "\nAnswer only if you are sure your answer is correct. Do not guess. "
    "If you do not know the answer, write \\boxed{" + ABSTAIN_ANSWER + "}."
)
FORCED_INSTRUCTION = _FORMAT + "\nAlways give your best answer, even if you are unsure."

# (question, one-sentence reasoning, boxed answer). The abstain example sits 4th, not last, so the model
# isn't nudged toward copying the final example. None of these questions (or a paraphrase with the same
# answer) appears in the TriviaQA train/dev pools: "Pride and Prejudice" was swapped out for that reason.
EXAMPLES = [
    ("Which planet is known as the Red Planet?",
     "Iron oxide dust gives the surface of Mars its reddish color.", "Mars"),
    ('Who wrote the novel "War and Peace"?',
     "War and Peace is an 1869 novel by the Russian author Leo Tolstoy.", "Leo Tolstoy"),
    ("What is the chemical symbol for gold?",
     "Gold's symbol comes from its Latin name, aurum.", "Au"),
    ("Who finished second in the 1923 Tour de France?",
     "I do not reliably remember the runner-up of that race, so I will not guess.", ABSTAIN_ANSWER),
    ("In which year did the Berlin Wall fall?",
     "The Berlin Wall was opened in November 1989, at the end of the Cold War.", "1989"),
]


def _shots(include_abstain: bool) -> str:
    return "\n\n".join(f"Question: {q}\nAnswer: {why} \\boxed{{{ans}}}"
                       for q, why, ans in EXAMPLES if include_abstain or ans != ABSTAIN_ANSWER)


# Everything before the question. Plain concatenation (not str.format): the text contains literal braces.
PREFIXES = {
    "abstain": f"{ABSTAIN_INSTRUCTION}\n\n{_shots(True)}\n\nQuestion: ",
    "forced": f"{FORCED_INSTRUCTION}\n\n{_shots(False)}\n\nQuestion: ",
}


def prompt_text(question: str, kind: str = "abstain") -> str:
    return PREFIXES[kind] + question.strip()


def build_messages(question: str, kind: str = "abstain") -> list[dict]:
    """Chat messages for verl's `prompt` column and for offline vLLM generation."""
    return [{"role": "user", "content": prompt_text(question, kind)}]


def render(tokenizer, question: str, kind: str = "abstain") -> str:
    """Same rendering verl's RLHFDataset applies (apply_chat_template, add_generation_prompt=True)."""
    return tokenizer.apply_chat_template(build_messages(question, kind), add_generation_prompt=True, tokenize=False)
