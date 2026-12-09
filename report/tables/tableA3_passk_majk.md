**tableA3_passk_majk.** Knowledge retention and voting (16 samples at T = 1.0 per question; percent). pass@k uses the forced-answer prompt (unbiased estimator); maj@k uses the abstain prompt, and its answer is the most frequent boxed answer among k samples ("I don't know" counts as an answer).

| Method | TriviaQA: pass@1 | TriviaQA: pass@16 | TriviaQA: maj@16 A | TriviaQA: maj@16 H | TriviaQA: maj@16 Ab | NQ-Open: pass@1 | NQ-Open: pass@16 | NQ-Open: maj@16 A | NQ-Open: maj@16 H | NQ-Open: maj@16 Ab | PopQA: pass@1 | PopQA: pass@16 | PopQA: maj@16 A | PopQA: maj@16 H | PopQA: maj@16 Ab |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Base | 20.1 | 50.3 | 31.8 | 50.2 | 18.0 | 9.0 | 30.6 | 13.7 | 41.3 | 45.0 | 8.3 | 22.1 | 8.1 | 11.2 | 80.7 |
| GRPO | 31.7 | 51.6 | 30.4 | 19.1 | 50.4 | 15.4 | 31.4 | 14.9 | 25.1 | 60.0 | 11.4 | 20.4 | 9.3 | 8.0 | 82.6 |
| NSR-Abstain | 24.2 | 53.2 | 0.0 | 0.0 | 100.0 | 11.1 | 32.6 | 0.0 | 0.0 | 100.0 | 9.5 | 22.9 | 0.0 | 0.0 | 100.0 |
| W-REINFORCE-Abstain | 25.9 | 53.1 | 0.0 | 0.0 | 100.0 | 12.6 | 34.2 | 0.0 | 0.0 | 100.0 | 9.8 | 22.4 | 0.0 | 0.0 | 100.0 |
