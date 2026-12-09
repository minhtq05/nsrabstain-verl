**table1_main.** Main comparison, greedy decoding with the abstain prompt. A = accuracy, H = hallucination (wrong), Ab = abstention, T = A − H, A÷(A+H) = accuracy among attempted questions (percent). * = paired-bootstrap 95% CI of the difference from GRPO excludes 0. † = the same for W-REINFORCE-Abstain vs NSR-Abstain. Collapse = first dynamics step with known-bin answer rate below 50% (– = never; rec. = back above 50% at the final step).

| Method | TriviaQA: A | TriviaQA: H | TriviaQA: Ab | TriviaQA: T | TriviaQA: A÷(A+H) | NQ-Open: A | NQ-Open: H | NQ-Open: Ab | NQ-Open: T | NQ-Open: A÷(A+H) | PopQA: A | PopQA: H | PopQA: Ab | PopQA: T | PopQA: A÷(A+H) | Collapse |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Base | 29.8* | 67.5* | 2.6* | -37.7* | 30.6* | 11.5* | 66.1* | 22.4* | -54.7* | 14.8* | 6.3* | 75.8* | 17.8* | -69.5* | 7.7* | n/a |
| GRPO | 32.6 | 28.7 | 38.7 | 3.9 | 53.2 | 15.3 | 37.0 | 47.6 | -21.6 | 29.3 | 10.4 | 18.9 | 70.8 | -8.5 | 35.6 | – |
| NSR-Abstain | 0.0* | 0.0* | 100.0* | 0.0* | – | 0.0* | 0.0* | 100.0* | 0.0* | – | 0.0* | 0.0* | 100.0* | 0.0* | – | 25 |
| W-REINFORCE-Abstain | 0.0* | 0.0* | 100.0* | 0.0* | – | 0.0* | 0.0* | 100.0* | 0.0* | – | 0.0* | 0.0* | 100.0* | 0.0* | – | 50 |
