# Knowledge-bin composition

Bins from 16 forced-prompt samples at T=1.0 (known p̂ ≥ 0.75, partial 0 < p̂ < 0.75, unknown p̂ = 0).

| split | n | known | partial | unknown | mean p̂ |
|---|---|---|---|---|---|
| train | 7354 | 3082 (41.9%) | 3080 (41.9%) | 1192 (16.2%) | 0.510 |
| train_untrimmed | 32000 | 3082 (9.6%) | 12852 (40.2%) | 16066 (50.2%) | 0.203 |
| test_triviaqa | 2000 | 178 (8.9%) | 826 (41.3%) | 996 (49.8%) | 0.201 |
| dynamics | 500 | 167 (33.4%) | 167 (33.4%) | 166 (33.2%) | 0.382 |
| nq_open | 2000 | 49 (2.5%) | 563 (28.1%) | 1388 (69.4%) | 0.090 |
| popqa | 2000 | 87 (4.3%) | 354 (17.7%) | 1559 (78.0%) | 0.083 |

## Train trim (flat)

Seed 0: 32000 -> 7354. Kept all 3082 known questions, 280 random partial questions at each p̂ level (3080 in all), and 1192 random unknown questions, the most that keep mean p̂ > 0.51 (after: 0.51001). Dropped qids are in composition.json (_trim).

| train | n | known | partial | unknown | mean p̂ |
|---|---|---|---|---|---|
| before trim | 32000 | 3082 (9.6%) | 12852 (40.2%) | 16066 (50.2%) | 0.203 |
| after trim | 7354 | 3082 (41.9%) | 3080 (41.9%) | 1192 (16.2%) | 0.510 |

| p̂ (k/16) | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before | 16066 | 2833 | 1610 | 1247 | 1069 | 927 | 882 | 883 | 820 | 865 | 848 | 868 | 841 | 800 | 748 | 522 | 171 |
| after | 1192 | 280 | 280 | 280 | 280 | 280 | 280 | 280 | 280 | 280 | 280 | 280 | 841 | 800 | 748 | 522 | 171 |

Forced-prompt abstain rate per pool (should be ~0): train_pool=0.0000, dev_pool=0.0000, nq_open=0.0000, popqa=0.0000

## Probe generations stopped by the max-token limit

Samples whose vLLM finish_reason is `length` (cut off at max_tokens instead of ending on EOS). A cut-off sample usually has no closed box and is graded wrong, which lowers p̂.

| pool | truncated / samples | questions with ≥1 | known | partial | unknown |
|---|---|---|---|---|---|
| train_pool | 28864 / 512000 (5.64%) | 17362 | 1208 / 49312 (2.45%) | 10862 / 205632 (5.28%) | 16794 / 257056 (6.53%) |
| dev_pool | 4464 / 80000 (5.58%) | 2753 | 174 / 7424 (2.34%) | 1671 / 32320 (5.17%) | 2619 / 40256 (6.51%) |
| nq_open | 2084 / 32000 (6.51%) | 1194 | 13 / 784 (1.66%) | 492 / 9008 (5.46%) | 1579 / 22208 (7.11%) |
| popqa | 1422 / 32000 (4.44%) | 979 | 36 / 1392 (2.59%) | 215 / 5664 (3.80%) | 1171 / 24944 (4.69%) |