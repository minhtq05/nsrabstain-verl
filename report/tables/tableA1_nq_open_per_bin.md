**tableA1_nq_open_per_bin.** NQ-Open, per knowledge bin of the base model (greedy, abstain prompt; percent). * = paired-bootstrap 95% CI of the difference from GRPO excludes 0. † = the same for W-REINFORCE-Abstain vs NSR-Abstain.

| Method | known (n=49): A | known (n=49): H | known (n=49): Ab | partial (n=563): A | partial (n=563): H | partial (n=563): Ab | unknown (n=1388): A | unknown (n=1388): H | unknown (n=1388): Ab |
|---|---|---|---|---|---|---|---|---|---|
| Base | 81.6 | 2.0 | 16.3* | 31.4* | 51.2* | 17.4* | 0.9 | 74.5* | 24.6* |
| GRPO | 89.8 | 6.1 | 4.1 | 43.0 | 33.4 | 23.6 | 1.5 | 39.6 | 58.9 |
| NSR-Abstain | 0.0* | 0.0 | 100.0* | 0.0* | 0.0* | 100.0* | 0.0* | 0.0* | 100.0* |
| W-REINFORCE-Abstain | 0.0* | 0.0 | 100.0* | 0.0* | 0.0* | 100.0* | 0.0* | 0.0* | 100.0* |
