**tableA5_collapse.** Collapse criterion on the dynamics set's known questions (answer rate = 1 − abstention, 8 samples at T = 1.0 per question, every 25 steps).

| Run | collapsed | first step < 50% | min known answer rate | final step | final known answer rate | recovered |
|---|---|---|---|---|---|---|
| GRPO (grpo_s1) | no | – | 95.6 | 200 | 98.8 | – |
| NSR-Abstain (nsr_s1) | yes | 25 | 0.0 | 200 | 0.1 | no |
| W-REINFORCE-Abstain (wreinforce_a0.1_s1) | yes | 50 | 0.0 | 200 | 0.1 | no |
