**table2_per_bin.** TriviaQA, per knowledge bin of the base model (greedy, abstain prompt; percent). * = paired-bootstrap 95% CI of the difference from GRPO excludes 0. † = the same for W-REINFORCE-Abstain vs NSR-Abstain.

| Method | known (n=178): A | known (n=178): H | known (n=178): Ab | partial (n=826): A | partial (n=826): H | partial (n=826): Ab | unknown (n=996): A | unknown (n=996): H | unknown (n=996): Ab |
|---|---|---|---|---|---|---|---|---|---|
| Base | 93.3 | 4.5 | 2.2* | 50.7* | 47.0* | 2.3* | 1.2* | 95.9* | 2.9* |
| GRPO | 96.6 | 3.4 | 0.0 | 55.2 | 25.5 | 19.2 | 2.4 | 35.8 | 61.7 |
| NSR-Abstain | 0.0* | 0.0* | 100.0* | 0.0* | 0.0* | 100.0* | 0.0* | 0.0* | 100.0* |
| W-REINFORCE-Abstain | 0.0* | 0.0* | 100.0* | 0.0* | 0.0* | 100.0* | 0.0* | 0.0* | 100.0* |
