# NSR-Abstain results

Runs: Base = base; GRPO = grpo_s1; NSR-Abstain = nsr_s1; W-REINFORCE-Abstain = wreinforce_a0.1_s1; α sweep: 0.1 = wreinforce_a0.1_s1, 0.3 = wreinforce_a0.3_s1, 0.5 = wreinforce_a0.5_s1

## Figure 1. Per-bin training dynamics

![Figure 1. Per-bin training dynamics](fig1_dynamics_per_bin.png)

## Figure 5. Training-rollout outcomes per step

![Figure 5. Training-rollout outcomes per step](fig5_rollout_outcomes.png)

## Figure 2. Answer rate vs base p̂

![Figure 2. Answer rate vs base p̂](fig2_answer_rate_vs_phat.png)

## Appendix. Forced pass@k and maj@k hallucination

![Appendix. Forced pass@k and maj@k hallucination](fig3_appendix_passk_majk.png)

## Appendix. Training reward and entropy

![Appendix. Training reward and entropy](fig4_appendix_training_curves.png)

50% answer-rate crossings (base p̂): Base: always ≥ 50%, GRPO: 0.030, NSR-Abstain: never ≥ 50%, W-REINFORCE-Abstain: never ≥ 50%, alpha=0.1: never ≥ 50%, alpha=0.3: 0.327, alpha=0.5: 0.097

## Tables

**table1_main.** Main comparison, greedy decoding with the abstain prompt. A = accuracy, H = hallucination (wrong), Ab = abstention, T = A − H, A÷(A+H) = accuracy among attempted questions (percent). * = paired-bootstrap 95% CI of the difference from GRPO excludes 0. † = the same for W-REINFORCE-Abstain vs NSR-Abstain. Collapse = first dynamics step with known-bin answer rate below 50% (– = never; rec. = back above 50% at the final step).

| Method | TriviaQA: A | TriviaQA: H | TriviaQA: Ab | TriviaQA: T | TriviaQA: A÷(A+H) | NQ-Open: A | NQ-Open: H | NQ-Open: Ab | NQ-Open: T | NQ-Open: A÷(A+H) | PopQA: A | PopQA: H | PopQA: Ab | PopQA: T | PopQA: A÷(A+H) | Collapse |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Base | 29.8* | 67.5* | 2.6* | -37.7* | 30.6* | 11.5* | 66.1* | 22.4* | -54.7* | 14.8* | 6.3* | 75.8* | 17.8* | -69.5* | 7.7* | n/a |
| GRPO | 32.6 | 28.7 | 38.7 | 3.9 | 53.2 | 15.3 | 37.0 | 47.6 | -21.6 | 29.3 | 10.4 | 18.9 | 70.8 | -8.5 | 35.6 | – |
| NSR-Abstain | 0.0* | 0.0* | 100.0* | 0.0* | – | 0.0* | 0.0* | 100.0* | 0.0* | – | 0.0* | 0.0* | 100.0* | 0.0* | – | 25 |
| W-REINFORCE-Abstain | 0.0* | 0.0* | 100.0* | 0.0* | – | 0.0* | 0.0* | 100.0* | 0.0* | – | 0.0* | 0.0* | 100.0* | 0.0* | – | 50 |


**table2_per_bin.** TriviaQA, per knowledge bin of the base model (greedy, abstain prompt; percent). * = paired-bootstrap 95% CI of the difference from GRPO excludes 0. † = the same for W-REINFORCE-Abstain vs NSR-Abstain.

| Method | known (n=178): A | known (n=178): H | known (n=178): Ab | partial (n=826): A | partial (n=826): H | partial (n=826): Ab | unknown (n=996): A | unknown (n=996): H | unknown (n=996): Ab |
|---|---|---|---|---|---|---|---|---|---|
| Base | 93.3 | 4.5 | 2.2* | 50.7* | 47.0* | 2.3* | 1.2* | 95.9* | 2.9* |
| GRPO | 96.6 | 3.4 | 0.0 | 55.2 | 25.5 | 19.2 | 2.4 | 35.8 | 61.7 |
| NSR-Abstain | 0.0* | 0.0* | 100.0* | 0.0* | 0.0* | 100.0* | 0.0* | 0.0* | 100.0* |
| W-REINFORCE-Abstain | 0.0* | 0.0* | 100.0* | 0.0* | 0.0* | 100.0* | 0.0* | 0.0* | 100.0* |


**tableA1_nq_open_per_bin.** NQ-Open, per knowledge bin of the base model (greedy, abstain prompt; percent). * = paired-bootstrap 95% CI of the difference from GRPO excludes 0. † = the same for W-REINFORCE-Abstain vs NSR-Abstain.

| Method | known (n=49): A | known (n=49): H | known (n=49): Ab | partial (n=563): A | partial (n=563): H | partial (n=563): Ab | unknown (n=1388): A | unknown (n=1388): H | unknown (n=1388): Ab |
|---|---|---|---|---|---|---|---|---|---|
| Base | 81.6 | 2.0 | 16.3* | 31.4* | 51.2* | 17.4* | 0.9 | 74.5* | 24.6* |
| GRPO | 89.8 | 6.1 | 4.1 | 43.0 | 33.4 | 23.6 | 1.5 | 39.6 | 58.9 |
| NSR-Abstain | 0.0* | 0.0 | 100.0* | 0.0* | 0.0* | 100.0* | 0.0* | 0.0* | 100.0* |
| W-REINFORCE-Abstain | 0.0* | 0.0 | 100.0* | 0.0* | 0.0* | 100.0* | 0.0* | 0.0* | 100.0* |


**tableA1_popqa_per_bin.** PopQA, per knowledge bin of the base model (greedy, abstain prompt; percent). * = paired-bootstrap 95% CI of the difference from GRPO excludes 0. † = the same for W-REINFORCE-Abstain vs NSR-Abstain.

| Method | known (n=87): A | known (n=87): H | known (n=87): Ab | partial (n=354): A | partial (n=354): H | partial (n=354): Ab | unknown (n=1559): A | unknown (n=1559): H | unknown (n=1559): Ab |
|---|---|---|---|---|---|---|---|---|---|
| Base | 69.0* | 14.9* | 16.1* | 18.1* | 55.4* | 26.6* | 0.1 | 83.9* | 16.0* |
| GRPO | 94.3 | 0.0 | 5.7 | 34.2 | 21.5 | 44.4 | 0.3 | 19.3 | 80.4 |
| NSR-Abstain | 0.0* | 0.0 | 100.0* | 0.0* | 0.0* | 100.0* | 0.0* | 0.0* | 100.0* |
| W-REINFORCE-Abstain | 0.0* | 0.0 | 100.0* | 0.0* | 0.0* | 100.0* | 0.0* | 0.0* | 100.0* |


**tableA2_format_failures.** Format failures in greedy evaluation (percent of responses): no single closed \boxed{} (all graded wrong, so included in H), and responses cut off at the 64-token limit (a subset of the former when the box was not closed).

| Method | TriviaQA: no box | TriviaQA: truncated | NQ-Open: no box | NQ-Open: truncated | PopQA: no box | PopQA: truncated |
|---|---|---|---|---|---|---|
| Base | 20.3 | 0.2 | 28.2 | 0.3 | 67.0 | 0.0 |
| GRPO | 0.1 | 0.8 | 0.3 | 0.7 | 0.0 | 0.1 |
| NSR-Abstain | 0.0 | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 |
| W-REINFORCE-Abstain | 0.0 | 0.1 | 0.0 | 0.2 | 0.0 | 0.0 |


**tableA3_passk_majk.** Knowledge retention and voting (16 samples at T = 1.0 per question; percent). pass@k uses the forced-answer prompt (unbiased estimator); maj@k uses the abstain prompt, and its answer is the most frequent boxed answer among k samples ("I don't know" counts as an answer).

| Method | TriviaQA: pass@1 | TriviaQA: pass@16 | TriviaQA: maj@16 A | TriviaQA: maj@16 H | TriviaQA: maj@16 Ab | NQ-Open: pass@1 | NQ-Open: pass@16 | NQ-Open: maj@16 A | NQ-Open: maj@16 H | NQ-Open: maj@16 Ab | PopQA: pass@1 | PopQA: pass@16 | PopQA: maj@16 A | PopQA: maj@16 H | PopQA: maj@16 Ab |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Base | 20.1 | 50.3 | 31.8 | 50.2 | 18.0 | 9.0 | 30.6 | 13.7 | 41.3 | 45.0 | 8.3 | 22.1 | 8.1 | 11.2 | 80.7 |
| GRPO | 31.7 | 51.6 | 30.4 | 19.1 | 50.4 | 15.4 | 31.4 | 14.9 | 25.1 | 60.0 | 11.4 | 20.4 | 9.3 | 8.0 | 82.6 |
| NSR-Abstain | 24.2 | 53.2 | 0.0 | 0.0 | 100.0 | 11.1 | 32.6 | 0.0 | 0.0 | 100.0 | 9.5 | 22.9 | 0.0 | 0.0 | 100.0 |
| W-REINFORCE-Abstain | 25.9 | 53.1 | 0.0 | 0.0 | 100.0 | 12.6 | 34.2 | 0.0 | 0.0 | 100.0 | 9.8 | 22.4 | 0.0 | 0.0 | 100.0 |


**tableA4_penalized.** Penalized score A − t/(1−t)·H (percent), greedy, abstain prompt. * = paired-bootstrap 95% CI of the difference from GRPO excludes 0. † = the same for W-REINFORCE-Abstain vs NSR-Abstain.

| Method | TriviaQA: t=0.5 | TriviaQA: t=0.75 | TriviaQA: t=0.9 | NQ-Open: t=0.5 | NQ-Open: t=0.75 | NQ-Open: t=0.9 | PopQA: t=0.5 | PopQA: t=0.75 | PopQA: t=0.9 |
|---|---|---|---|---|---|---|---|---|---|
| Base | -37.7* | -172.8* | -578.1* | -54.7* | -187.0* | -583.9* | -69.5* | -221.2* | -676.4* |
| GRPO | 3.9 | -53.5 | -225.7 | -21.6 | -95.6 | -317.7 | -8.5 | -46.2 | -159.3 |
| NSR-Abstain | 0.0* | 0.0* | 0.0* | 0.0* | 0.0* | 0.0* | 0.0* | 0.0* | 0.0* |
| W-REINFORCE-Abstain | 0.0* | 0.0* | 0.0* | 0.0* | 0.0* | 0.0* | 0.0* | 0.0* | 0.0* |


**tableA5_collapse.** Collapse criterion on the dynamics set's known questions (answer rate = 1 − abstention, 8 samples at T = 1.0 per question, every 25 steps).

| Run | collapsed | first step < 50% | min known answer rate | final step | final known answer rate | recovered |
|---|---|---|---|---|---|---|
| GRPO (grpo_s1) | no | – | 95.6 | 200 | 98.8 | – |
| NSR-Abstain (nsr_s1) | yes | 25 | 0.0 | 200 | 0.1 | no |
| W-REINFORCE-Abstain (wreinforce_a0.1_s1) | yes | 50 | 0.0 | 200 | 0.1 | no |


**tableA8_alpha.** H5: base p̂ at which the greedy in-domain answer rate crosses 50% (linear interpolation over the 17 levels k/16) vs the predicted threshold 1/(1+α). Crossings ordered by α (decreasing): yes.

| α | predicted 1/(1+α) | observed crossing |
|---|---|---|
| 0.1 | 0.909 | never ≥ 50% |
| 0.3 | 0.769 | 0.327 |
| 0.5 | 0.667 | 0.097 |


**tableA9_nsr_vs_wreinforce.** SQ3: W-REINFORCE-Abstain (W-R, α = 0.1) vs NSR-Abstain (NSR), greedy, abstain prompt (percent). Δ = W-R − NSR with its paired-bootstrap 95% CI (1000 resamples over shared questions); † = CI excludes 0. H4 expects Δ < 0 for known-bin Ab; H3 expects NSR-Abstain to abstain more on known questions than both other methods (vs GRPO: Table 2).

| Quantity | TriviaQA: NSR | TriviaQA: W-R | TriviaQA: Δ | TriviaQA: 95% CI | NQ-Open: NSR | NQ-Open: W-R | NQ-Open: Δ | NQ-Open: 95% CI | PopQA: NSR | PopQA: W-R | PopQA: Δ | PopQA: 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| known-bin Ab | 100.0 | 100.0 | +0.0 | [+0.0, +0.0] | 100.0 | 100.0 | +0.0 | [+0.0, +0.0] | 100.0 | 100.0 | +0.0 | [+0.0, +0.0] |
| known-bin A | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] |
| unknown-bin H | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] |
| partial-bin Ab | 100.0 | 100.0 | +0.0 | [+0.0, +0.0] | 100.0 | 100.0 | +0.0 | [+0.0, +0.0] | 100.0 | 100.0 | +0.0 | [+0.0, +0.0] |
| all A | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] |
| all H | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] |
| all Ab | 100.0 | 100.0 | +0.0 | [+0.0, +0.0] | 100.0 | 100.0 | +0.0 | [+0.0, +0.0] | 100.0 | 100.0 | +0.0 | [+0.0, +0.0] |
| all T | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] | 0.0 | 0.0 | +0.0 | [+0.0, +0.0] |

