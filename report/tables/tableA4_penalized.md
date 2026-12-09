**tableA4_penalized.** Penalized score A − t/(1−t)·H (percent), greedy, abstain prompt. * = paired-bootstrap 95% CI of the difference from GRPO excludes 0. † = the same for W-REINFORCE-Abstain vs NSR-Abstain.

| Method | TriviaQA: t=0.5 | TriviaQA: t=0.75 | TriviaQA: t=0.9 | NQ-Open: t=0.5 | NQ-Open: t=0.75 | NQ-Open: t=0.9 | PopQA: t=0.5 | PopQA: t=0.75 | PopQA: t=0.9 |
|---|---|---|---|---|---|---|---|---|---|
| Base | -37.7* | -172.8* | -578.1* | -54.7* | -187.0* | -583.9* | -69.5* | -221.2* | -676.4* |
| GRPO | 3.9 | -53.5 | -225.7 | -21.6 | -95.6 | -317.7 | -8.5 | -46.2 | -159.3 |
| NSR-Abstain | 0.0* | 0.0* | 0.0* | 0.0* | 0.0* | 0.0* | 0.0* | 0.0* | 0.0* |
| W-REINFORCE-Abstain | 0.0* | 0.0* | 0.0* | 0.0* | 0.0* | 0.0* | 0.0* | 0.0* | 0.0* |
