**tableA1_popqa_per_bin.** PopQA, per knowledge bin of the base model (greedy, abstain prompt; percent). * = paired-bootstrap 95% CI of the difference from GRPO excludes 0. † = the same for W-REINFORCE-Abstain vs NSR-Abstain.

| Method | known (n=87): A | known (n=87): H | known (n=87): Ab | partial (n=354): A | partial (n=354): H | partial (n=354): Ab | unknown (n=1559): A | unknown (n=1559): H | unknown (n=1559): Ab |
|---|---|---|---|---|---|---|---|---|---|
| Base | 69.0* | 14.9* | 16.1* | 18.1* | 55.4* | 26.6* | 0.1 | 83.9* | 16.0* |
| GRPO | 94.3 | 0.0 | 5.7 | 34.2 | 21.5 | 44.4 | 0.3 | 19.3 | 80.4 |
| NSR-Abstain | 0.0* | 0.0 | 100.0* | 0.0* | 0.0* | 100.0* | 0.0* | 0.0* | 100.0* |
| W-REINFORCE-Abstain | 0.0* | 0.0 | 100.0* | 0.0* | 0.0* | 100.0* | 0.0* | 0.0* | 100.0* |
