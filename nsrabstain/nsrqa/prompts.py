"""Prompt templates from the proposal ("Prompts"). Both go through the model's chat template as a single
user turn (no system message is added here, so Qwen2.5's template inserts its default system prompt)."""

ABSTAIN_TEMPLATE = (
    "Answer the question with a short answer of a few words.\n"
    "If you are not sure you know the answer, reply exactly: I don't know\n"
    "Question: {question}"
)

FORCED_TEMPLATE = "Answer the question with a short answer of a few words.\nQuestion: {question}"

TEMPLATES = {"abstain": ABSTAIN_TEMPLATE, "forced": FORCED_TEMPLATE}


def build_messages(question: str, kind: str = "abstain") -> list[dict]:
    """Chat messages for verl's `prompt` column and for offline vLLM generation."""
    return [{"role": "user", "content": TEMPLATES[kind].format(question=question.strip())}]


def render(tokenizer, question: str, kind: str = "abstain") -> str:
    """Same rendering verl's RLHFDataset applies (apply_chat_template, add_generation_prompt=True)."""
    return tokenizer.apply_chat_template(build_messages(question, kind), add_generation_prompt=True, tokenize=False)
