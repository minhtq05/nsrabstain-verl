"""verl-format parquet rows, knowledge bins, and jsonl helpers shared by data/ and eval/ scripts."""

from __future__ import annotations

import json
import os

from .prompts import build_messages

# Knowledge bins (proposal, "Knowledge bins"): from p_hat = fraction correct of 16 forced answers at T=1.0
KNOWN_THRESHOLD = 0.75
BINS = ("known", "partial", "unknown")


def assign_bin(p_hat: float) -> str:
    if p_hat >= KNOWN_THRESHOLD:
        return "known"
    if p_hat <= 0.0:
        return "unknown"
    return "partial"


def make_row(qid: str, question: str, aliases: list[str], data_source: str, split: str, index: int,
             extra: dict | None = None) -> dict:
    """One verl RL row. The prompt is the abstain-enabled prompt (used for training and evaluation);
    probing rebuilds the forced-answer prompt from extra_info.question."""
    extra_info = {"qid": qid, "question": question, "split": split, "index": int(index),
                  "bin": "none", "p_hat": -1.0}
    if extra:
        extra_info.update(extra)
    return {
        "data_source": data_source,
        "prompt": build_messages(question, "abstain"),
        "ability": "factual_qa",
        "reward_model": {"style": "rule", "ground_truth": {"target": list(aliases), "problem": question}},
        "extra_info": extra_info,
    }


def read_rows(path: str) -> list[dict]:
    """Read a verl parquet into a list of plain-python dicts (lists instead of numpy arrays)."""
    import pandas as pd

    df = pd.read_parquet(path)
    rows = df.to_dict(orient="records")
    for r in rows:
        gt = r["reward_model"]["ground_truth"]
        gt["target"] = [str(a) for a in list(gt["target"])]
        r["prompt"] = [dict(m) for m in list(r["prompt"])]
    return rows


def write_rows(rows: list[dict], path: str) -> None:
    import pandas as pd

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)
    print(f"wrote {len(rows):>6} rows -> {path}")


def read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(records, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
