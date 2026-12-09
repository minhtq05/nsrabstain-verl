**tableA2_format_failures.** Format failures in greedy evaluation (percent of responses): no single closed \boxed{} (all graded wrong, so included in H), and responses cut off at the 64-token limit (a subset of the former when the box was not closed).

| Method | TriviaQA: no box | TriviaQA: truncated | NQ-Open: no box | NQ-Open: truncated | PopQA: no box | PopQA: truncated |
|---|---|---|---|---|---|---|
| Base | 20.3 | 0.2 | 28.2 | 0.3 | 67.0 | 0.0 |
| GRPO | 0.1 | 0.8 | 0.3 | 0.7 | 0.0 | 0.1 |
| NSR-Abstain | 0.0 | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 |
| W-REINFORCE-Abstain | 0.0 | 0.1 | 0.0 | 0.2 | 0.0 | 0.0 |
