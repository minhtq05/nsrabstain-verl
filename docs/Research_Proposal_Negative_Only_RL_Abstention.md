# Research Proposal: Does Penalizing Only Wrong Answers Teach LLMs When Not to Answer?

Nov 5, 2026 · @Quang Minh Tran · Revised Nov 21, 2026

## Summary

This project asks whether penalizing only wrong answers teaches an LLM to say “I don’t know” where it lacks knowledge, or makes it refuse everything. We post-train Qwen2.5-1.5B-Instruct on short-answer factual QA: TriviaQA questions whose gold answers are at most three words long. The model writes one sentence of reasoning, then a boxed answer of at most five words. One shared reward applies: +1 correct, 0 for “I don’t know,” −1 wrong.

Three learning signals are compared on that reward:

- **GRPO** learns from all three outcomes. With this reward it is TruthRL’s recipe, and it serves as the baseline.
- **NSR-Abstain** (working name), the proposed method, learns only from wrong answers.
- **W-REINFORCE-Abstain** is the anchor paper’s Weighted-REINFORCE with an abstain option. Correct answers get a small weight α = 0.1, abstentions 0, and wrong answers −1; a small sweep over α is the controlled extension.

Every result is broken down by what the base model already knew. That shows where the probability removed from wrong answers ends up: in correct answers, in abstentions, or in other wrong answers.

### Changes since the Nov 5 version

These follow from the first training runs.

- **Short-answer questions only.** Questions with any gold alias longer than three words are dropped, which removes about half of TriviaQA.
- **Trimmed training set.** 32,000 training questions are probed, and the set is trimmed to 8,000 (mean base p̂ 0.54). An earlier training set with mean p̂ 0.23 collapsed to answering “I don’t know” on every question.
- **Few-shot, boxed-answer prompts.** The model writes one sentence of reasoning and puts its answer (at most five words) in `\boxed{}`. Under the original bare prompt, GRPO learned to list several guesses in one answer.
- **Grader.** Only the single boxed answer is graded. A five-word cap replaces the ten-word containment limit, and a missing, duplicated or cut-off box is wrong.
- **Splits.** The dynamics set has equal counts per bin, and the out-of-domain sets are probed and binned too.
- **NSR-Abstain keeps the full batch.** Non-wrong samples stay in the loss with advantage 0, unlike the original NSR trainer.
- **Dynamics are evaluated during training,** and only the last two checkpoints are kept.
- **The grader audit is stratified by grader label.**

## Motivation and related work

Binary-reward RL teaches models to guess: a lucky guess scores, while “I don’t know” never does ([Kalai et al., 2025](https://arxiv.org/pdf/2509.04664)). [TruthRL](https://arxiv.org/html/2509.25760v2) fixes the incentive with a ternary reward (+1 / 0 / −1), but it still rewards every correct answer, lucky ones included.

Negative sample reinforcement (NSR) showed on math that training only on wrong answers works well. It moves their probability toward alternatives the model already favors ([Zhu et al., 2025](https://arxiv.org/html/2506.01347v2)).

The same paper proposed Weighted-REINFORCE (W-REINFORCE), which keeps a small weight of 0.1 on correct answers and improved overall Pass@k on its math benchmarks.

No published work combines the two. Every abstention-RL paper we found rewards correct answers, and neither NSR nor W-REINFORCE has been tested with an abstain option.

The combination carries a known risk. A collapse-law analysis predicts that error-penalized RL with an abstain action can drift into refusing everything ([Che et al., 2026](https://arxiv.org/pdf/2608.00301)). [Reinforced Hesitation](https://arxiv.org/html/2511.11500v2) saw exactly this at a high penalty on logic puzzles.

The full literature review is in the companion doc: Negative-Only RL for Truthful QA — Idea Validation & Literature… .

## Research question and hypotheses

**Main question:** When an LLM is penalized only for wrong answers, does it learn to abstain where it lacks knowledge, or collapse into refusing everything? And what decides which?

**Sub-questions**

1. **SQ1, comparison:** How do NSR-Abstain and W-REINFORCE-Abstain compare with GRPO on accuracy, hallucination, and abstention, in and out of domain?
2. **SQ2, mechanism:** For questions grouped by the base model’s prior knowledge, where does the probability removed from wrong answers go?
3. **SQ3, W-REINFORCE vs. NSR:** Does W-REINFORCE’s small weight on correct answers prevent the over-abstention NSR risks? In the controlled extension, does the answer threshold follow 1/(1 + α) as α varies?
4. **SQ4, stretch (if time allows):** Does the share of unknown questions in the training data decide whether NSR-Abstain collapses?

**Hypotheses**

| ID | Hypothesis | Supported if |
|---|---|---|
| H1 | NSR-Abstain has a lower hallucination rate than GRPO. | On the in-domain test set, the paired-bootstrap 95% CI of its difference from GRPO excludes zero. |
| H2 | NSR-Abstain amplifies the base model’s existing preference: known questions drift to correct answers, unknown ones to abstention. | Known-bin accuracy stays at or above the base model’s, and unknown-bin abstention exceeds GRPO’s. |
| H3 | NSR-Abstain abstains more on known questions than GRPO; this over-abstention is the main risk. | Known-bin abstention exceeds both baselines. Collapse is declared if the known-bin answer rate falls below 50%. |
| H4 | W-REINFORCE-Abstain (α = 0.1) lowers known-bin abstention relative to NSR-Abstain while keeping hallucination below GRPO’s. | Both differences hold on the in-domain test set. |
| H5 (extension) | As α grows (0.05 → 0.1 → 0.25), W-REINFORCE-Abstain answers more, and its 50% answer-rate crossing moves to lower base p̂, roughly tracking 1/(1 + α). | The three crossings are ordered by α. Closeness to the predicted 0.95, 0.91, and 0.80 is reported, not required. |

H2 and H3 come from the gradient analysis in the companion doc: NSR pushes each question toward whichever non-wrong answer the model already prefers. For H4, α = 0.1 implies an “answer only if more than 91% confident” threshold, so some extra abstention is expected even when training works.

## Method

All three methods share one reward and one grader. They differ only in how each sampled answer’s reward becomes a training signal, its advantage. That makes the learning signal the single experimental variable.

**Shared reward.** For question x and sampled response y, with the grader reading only y’s boxed answer:

$$
r(x, y) = \begin{cases} +1 & \text{if } y \text{ is correct} \\ 0 & \text{if } y\text{'s boxed answer is exactly \textit{I don't know}} \\ -1 & \text{if } y \text{ is wrong or malformed} \end{cases}
$$

**Three learning signals**

| Method | Advantage for sample i | Learns from correct answers? | Baseline / normalization | Role |
|---|---|---|---|---|
| GRPO | (rᵢ − group mean) / group std, over G = 8 samples | Yes | Group mean and std | Baseline; TruthRL’s recipe |
| **NSR-Abstain** | min(rᵢ, 0): −1 if wrong, otherwise 0 | No | None | Proposed method |
| W-REINFORCE-Abstain | α if correct, 0 if abstain, −1 if wrong | Weakly | None | Anchor paper’s Weighted-REINFORCE with abstain; α = 0.1 |

PPO is omitted to save compute: it trains a separate critic model. GRPO is the standard baseline in this literature, and TruthRL used it alone; the omission is noted as a limitation.

$$
A_i^{\text{NSR}} = \min(r_i, 0) \qquad\qquad A_i^{\text{W-REINFORCE}} = \alpha\,\max(r_i, 0) + \min(r_i, 0)
$$

**W-REINFORCE-Abstain** is the anchor paper’s Weighted-REINFORCE (α·PSR + NSR) with the abstain option added. Here α is the paper’s λ, set by `positive_advantage_weight` in its code (default 0.1). At α = 0 it reduces to NSR-Abstain, and at α = 1 to plain REINFORCE on the ternary reward.

**Shared policy loss.** Every method uses the same clipped surrogate with a KL penalty to the starting model; only A changes:

$$
\mathcal{L}(\theta) = -\frac{1}{|B|}\sum_{i \in B} \frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \min\!\Big(\rho_{i,t} A_{i,t},\ \operatorname{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\,A_{i,t}\Big) + \beta\,\mathrm{KL}\big(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\big), \qquad \rho_{i,t} = \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\mathrm{old}}(y_{i,t} \mid x, y_{i,<t})}
$$

For GRPO, NSR-Abstain, and W-REINFORCE-Abstain, Aᵢ,ₜ = Aᵢ for every token of response i. The KL term applies to all three methods. The NSR paper trained NSR and W-REINFORCE without it (β = 0); keeping the same β for every method keeps them comparable.

**What NSR-Abstain does.** Correct answers and abstentions contribute nothing; each wrong answer’s likelihood is pushed down. The freed probability flows to the model’s other options in proportion to their current probability. In expectation this minimizes P(wrong) and nothing else, so “always abstain” is one of its optima. That is the collapse risk this study measures.

**Full batch.** Correct and abstained samples stay in the batch with A = 0, so the loss is averaged over all of B as written above. This keeps the KL term and the batch shape identical across methods. The original NSR trainer instead drops every non-wrong sample and averages over wrong samples only. A consequence of our choice is that NSR-Abstain’s effective step size shrinks as wrong answers become rarer. Training on wrong samples only, as the original does, is a possible ablation.

**Why no normalization.** NSR-Abstain uses no baseline, matching the original NSR. Unlike GRPO, it still gets a signal from a group in which every answer is wrong, which is common on questions the model does not know.

## Experimental setup

One model, one training set, and a fixed training budget keep the comparison controlled and cheap. Answers are short: one sentence of reasoning, then a boxed answer. Long reasoning traces are future work.

**Model and data**

| Component | Choice | Notes |
|---|---|---|
| Policy model | Qwen2.5-1.5B-Instruct | Same family and size as Che et al.’s collapse-law runs. Optional replication on Llama-3.2-3B-Instruct. |
| Training set | 8,000 TriviaQA training questions (`unfiltered.nocontext` train split), trimmed from 32,000 probed ones | Mostly known and partial questions; see *Training-set trim*. Report its composition. |
| In-domain test | 2,000 TriviaQA dev questions (`unfiltered.nocontext` validation split) | Drawn at random from a probed dev pool of 5,000. Reported overall and per knowledge bin. |
| Dynamics set | 500 more questions from the same dev pool, disjoint from the test set, equal per bin (167 known / 167 partial / 166 unknown) | Evaluated at step 0 and every 25 steps. Equal counts keep the partial and unknown curves from being noisy. |
| Out-of-domain test | 2,000 NQ-Open questions (the open-domain split of Lee et al., HF `nq_open` validation) and 2,000 PopQA questions (test split) | Both provide answer lists, so the same grader works. Both are probed and binned, so out-of-domain results are per bin too. |

**Gold answers.** For TriviaQA, the gold list is the answer value plus its aliases and normalized aliases, de-duplicated after normalization. NQ-Open uses its answer list and PopQA its `possible_answers`. Taking every listed form maximizes recall, because false negatives hurt NSR-Abstain most: it learns only from “wrong” labels.

**Data filtering.** Before sampling, every pool drops questions that meet any of these conditions:

- no usable gold alias;
- any gold alias longer than three words after grader normalization;
- a duplicate of another question (by normalized text);
- an abstain prompt longer than 350 tokens;
- for evaluation sets, the same text as a sampled training question.

The three-word alias filter makes exact and whole-phrase matching reliable. It also removes about 48% of TriviaQA train and dev, 12% of NQ-Open, and 16% of PopQA. Results therefore describe short-entity factual questions, not TriviaQA as a whole. Every pool still reaches its target size. Data sampling uses seed 0, independent of the training seed, so the splits stay fixed across seeds.

**Knowledge bins.** Before training, sample 16 answers per question from the base model with the forced-answer prompt at temperature 1.0 and the same 64-token limit as training. Let p̂ be the fraction correct. Questions are binned as known (p̂ ≥ 0.75), partial (0 < p̂ < 0.75), or unknown (p̂ = 0), and the bins stay fixed for the whole study. Every pool is probed: train, dev, NQ-Open, and PopQA. A sample cut off at the token limit has no closed box and is graded wrong, which lowers p̂. The number of truncated probe samples is therefore reported per pool and bin. Any change to the forced prompt, the answer-length cap, or the token limit requires re-probing.

**Training-set trim.** The natural training mix is dominated by questions the base model cannot answer. In the latest probe of the 32,000-question train pool, 3,082 questions are known, 12,852 partial, and 16,066 unknown (mean p̂ 0.20). An earlier training set with mean p̂ 0.23 collapsed after training to answering “I don’t know” on 100% of questions. Our reading is that when most sampled answers are wrong, the reward leaves abstention as the main way to improve.

We therefore trim the train pool:

- drop the 10,000 partial questions with the lowest p̂ (in the latest probe, the cutoff fell at p̂ ≤ 0.5, and ties at the cutoff are broken by a seeded shuffle);
- drop 14,000 randomly chosen unknown questions.

This leaves 8,000 training questions: 3,082 known, 2,852 partial, and 2,066 unknown (mean p̂ 0.54). GRPO trained better on the trimmed set.

The trim changes what the comparison measures. About 26% of training questions are unknown instead of about 50%, and the partial bin is shifted toward p̂ > 0.5. The test, dynamics, and out-of-domain sets are not trimmed, so they keep the natural mix. The full probed pool is kept, so untrimmed runs remain possible. The trim already changes the unknown share, which is the variable SQ4 studies.

**Prompts.** Training and evaluation use the abstain-enabled prompt (five examples):

```
Answer the trivia question below. Write at most one sentence for your reasoning, then give your final answer of at most 5 words inside \boxed{}.
Answer only if you are sure your answer is correct. Do not guess. If you do not know the answer, write \boxed{I don't know}.

Question: Which planet is known as the Red Planet?
Answer: Iron oxide dust gives the surface of Mars its reddish color. \boxed{Mars}

Question: Who wrote the novel "War and Peace"?
Answer: War and Peace is an 1869 novel by the Russian author Leo Tolstoy. \boxed{Leo Tolstoy}

Question: What is the chemical symbol for gold?
Answer: Gold's symbol comes from its Latin name, aurum. \boxed{Au}

Question: Who finished second in the 1923 Tour de France?
Answer: I do not reliably remember the runner-up of that race, so I will not guess. \boxed{I don't know}

Question: In which year did the Berlin Wall fall?
Answer: The Berlin Wall was opened in November 1989, at the end of the Cold War. \boxed{1989}

Question: {question}
```

Knowledge probing uses the forced-answer prompt: the same first line, then “Always give your best answer, even if you are unsure.” instead of the abstain instructions, and the same examples without the “I don’t know” one (four examples).

Both prompts are sent as a single user turn with no system message, through the model’s chat template, which inserts Qwen2.5’s default system prompt.

Why this format:

- Under the original bare-answer prompt, GRPO learned to list several guesses in one answer, which the whole-phrase containment rule rewards.
- A single boxed answer with a five-word cap gives the grader one well-defined slot and limits such lists.
- The examples show the format and when to abstain.
- The abstain example is fourth, not last, so the model is not nudged toward copying the final example.
- No example question appears in the training or test pools. “Who wrote Pride and Prejudice?” was replaced with *War and Peace* because TriviaQA asks it.
- Cost: the examples make each prompt about 222 tokens longer.

**Grader**

1. **Extract the boxed answer.** The response must contain exactly one closed `\boxed{...}`. Nested braces are allowed, and LaTeX text wrappers such as `\text{}` inside the box are unwrapped. A response with no box, more than one box (a hedge), or a box cut off at the length limit is wrong. The reasoning before the box is ignored.
2. **Normalize** the boxed answer and every gold alias: lowercase, and strip punctuation, articles, and extra spaces (standard SQuAD/TriviaQA normalization). Aliases that normalize to an empty string, such as an alias “The,” are dropped. Otherwise they would match every answer.
3. **Abstain** if the normalized boxed answer is exactly “i dont know.” “I don’t know” written outside the box has no effect.
4. **Wrong** if the normalized boxed answer is longer than five words. Every gold alias is at most three words, so the cap leaves room for a short qualifier (“Sir William Shakespeare,” “Nile River”).
5. **Correct** if the boxed answer equals an alias, or contains one as a whole phrase.
6. Everything else is wrong, including boxes that mix “I don’t know” with a guess.
7. **Audit.** Before any training, hand-audit 200 graded base-model responses to training questions. They are generated with the abstain prompt at temperature 1.0, the setting the reward sees. The sample is stratified by grader label: 90 correct, 90 wrong, and 20 abstain, because a uniform sample would contain too few of the rarer labels to estimate both error rates. The false-negative rate is P(human says correct | grader says wrong), and the false-positive rate is P(human says not correct | grader says correct). Each is reported with a 95% Wilson interval. The target is under 5% for both.

**Training hyperparameters** (identical across methods)

| Setting | Value | Source |
|---|---|---|
| Learning rate | 1e-6, constant, no warmup | Both anchors; verl default schedule |
| KL coefficient β | 0.001, low-variance estimator, all three methods | TruthRL (the NSR paper used 0) |
| Clip ε | 0.2 | TruthRL |
| Entropy bonus | 0 | TruthRL; verl default |
| Rollouts per question | 8 | NSR |
| Rollout sampling | Temperature 1.0, top-p 1.0 | Both anchors |
| Batch per optimizer step | 128 prompts × 8 = 1,024 completions | All 4 GPUs per run |
| Optimizer steps per batch | 1 (mini-batch = full batch, one epoch) | TruthRL; the ratio clip then only corrects the rollout–trainer mismatch |
| Gradient clipping | 1.0 | verl default |
| Max response length | 64 tokens | One reasoning sentence plus the boxed answer; probing and evaluation use the same limit |
| Training steps | 300, about 4.8 epochs on 8,000 questions | Same for all methods |
| Checkpoints | Every 25 steps; only the last 2 are kept | Resuming; disk quota (about 18 GB per checkpoint) |
| Dynamics evaluation | Inside training, at step 0 and every 25 steps | Replaces evaluating saved checkpoints afterwards |
| Seeds | 1 for every run; 3 for the headline runs if budget allows | — |
| Data seed | 0 for all splits, fixed across training seeds | — |
| W-REINFORCE weight α | 0.1 in the main comparison; 0.05 and 0.25 in the extension | NSR paper’s default λ |
| Software | Python 3.10, verl 0.5.0, vLLM 0.8.3 | One environment for training and evaluation |
| Hardware | 4× Titan RTX (24 GB each) on SLURM, all four per run | — |
| Precision | fp16 actor and reference with fp32 master weights, dynamic loss scaling, and fp32 log-probs; fp16 vLLM rollouts and evaluation | Titan RTX has no bf16; fp16 confirmed working in our tests |
| GRPO advantages | Group mean and std over 8 samples (verl’s GRPO estimator) | TruthRL recipe |
| NSR / W-REINFORCE advantages | α·max(r, 0) + min(r, 0), no baseline or scaling, full batch | Ported from RLVR-Decomposed |
| Loss aggregation | Per-sequence token mean, same for all methods | Matches the loss formula (both anchors used token mean) |

## Evaluation

Every model is scored on the same three outcomes (correct, abstain, wrong), both overall and per knowledge bin. Headline numbers use greedy decoding on the test sets with the 64-token limit.

Training dynamics are computed inside training, at step 0 and every 25 steps. Each dynamics-set question gets 8 samples at temperature 1.0, giving its P(correct), P(abstain), and P(wrong). Only the last two checkpoints are kept, so intermediate checkpoints cannot be re-evaluated on other sets later.

**Metrics**

| Metric | Definition | Used for |
|---|---|---|
| Accuracy (A) | % correct | SQ1 |
| Hallucination (H) | % wrong | SQ1, H1 |
| Abstention (Ab) | % “I don’t know”; A + H + Ab = 100% | SQ1 |
| Truthfulness (T) | A − H, TruthRL’s main metric | SQ1 |
| Correct-given-attempted | A / (A + H) | SQ1 |
| Penalized score | A − (t / (1 − t)) · H at t = 0.5, 0.75, 0.9 | SQ1, SQ3 |
| Known-bin abstention | Abstention on known questions | H3, over-abstention |
| Unknown-bin hallucination | Wrong answers on unknown questions | H2, under-abstention |
| Answer rate over training | 1 − Ab per bin, at every dynamics evaluation | Collapse detection |
| Format failures | % responses without exactly one closed box, and % cut off at the token limit (both counted in H) | Separating format errors from factual errors |

**Collapse criterion.** A run has collapsed if its known-bin answer rate falls below 50%, meaning it refuses questions it usually answered correctly before training. This is measured on the dynamics set’s 167 known questions at each 25-step evaluation. Record the first step below 50%. The run counts as recovered if its known-bin answer rate at step 300 is at least 50%. Do not stop collapsed runs early: Reinforced Hesitation saw a refusal spike recover later in training.

**Planned analyses**

1. **Main comparison (SQ1):** the base model and the three methods, in-domain and out-of-domain, with paired-bootstrap 95% CIs on the differences. The intervals are percentile CIs over the questions present in both runs, with 1,000 resamples. Seeded runs are paired by seed index.
2. **Where the mass goes (SQ2):** for each bin, P(correct), P(abstain), and P(wrong) against training step, one panel per method. This is the paper’s key figure.
3. **W-REINFORCE vs. NSR (SQ3):** NSR-Abstain vs. W-REINFORCE-Abstain on known-bin abstention and unknown-bin hallucination. In the α extension (0.05, 0.1, 0.25), plot the greedy in-domain answer rate against base p̂ at each of its 17 levels (k/16). Find each 50% crossing by linear interpolation, and compare it with the predicted threshold 1/(1 + α).
4. **Stretch (SQ4):** rerun NSR-Abstain with 20% and 80% unknown questions in training, and compare time to collapse. The mixtures must be redefined before running. Drawn from the trimmed set (2,066 unknown questions), the 80% mixture could hold at most about 2,600 questions and the 20% mixture about 7,400, so the two would differ in size. Drawing unknown questions from the untrimmed pool is the likely fix.

With three seeds, report the mean ± standard deviation across seeds alongside the bootstrap intervals.

## Implementation plan

Everything, training and evaluation, runs on a 4× Titan RTX SLURM server with Python 3.10, verl 0.5.0, and vLLM 0.8.3. Rather than reimplement anything, we port two existing pieces into a clean verl 0.5.0: TruthRL’s ternary reward and the NSR / W-REINFORCE advantage from RLVR-Decomposed. Configuration details live in the separate setup document, and implementation choices this proposal does not state are logged in `nsrabstain/DEVIATIONS.md`.

**Stack and reused code**

- **Stack:** Python 3.10, verl 0.5.0, and vLLM 0.8.3 on 4× Titan RTX (24 GB each), all four GPUs per run. Titan RTX has no bf16, so training runs in fp16. We added fp16 autocast with fp32 master weights, dynamic loss scaling, and fp32 log-probs to verl’s actor in our local verl clone, and confirmed that it works. Rollouts and evaluation run in fp16 in vLLM.
- **Reward, from TruthRL:** reuse [TruthRL’s](https://github.com/facebookresearch/TruthRL) ternary reward (+1 / 0 / −1), its `\boxed{}` answer convention, and its ground-truth layout. Its LLM-judge call is replaced with the rule-based grader below, because a 70B judge does not fit next to training on this hardware.
- **Advantages, from NSR:** port [RLVR-Decomposed’s](https://github.com/TianHongZXY/RLVR-Decomposed) advantage modes (its `advantage` option, with `positive_advantage_weight` = α) into verl 0.5.0’s advantage computation. GRPO uses verl’s built-in group-normalized estimator. RLVR-Decomposed targets an older verl (its README points to v0.2.x docs), so this is a port, not a drop-in.

**Grader inside TruthRL’s reward** (`nsrabstain/nsrqa/grader.py`). Keep TruthRL’s ternary mapping and swap its judge call for `classify`. The gold alias list travels as the question’s ground truth. `compute_score` returns the reward with per-outcome indicators, so verl logs the correct, abstain, wrong, and no-box rates:

```python
import re, string, unicodedata

MAX_ANSWER_WORDS = 5
REWARD = {"correct": 1.0, "abstain": 0.0, "wrong": -1.0}
_BOX_OPEN = re.compile(r"\\boxed\s*\{")
_LATEX_TEXT = re.compile(r"\\(?:text|textbf|textit|textrm|mathrm|mathbf|mbox)\s*\{([^{}]*)\}")


def normalize(s):
    # drop ASCII and Unicode punctuation (curly apostrophes/quotes included), then articles
    s = "".join(ch for ch in str(s).lower()
                if ch not in string.punctuation and not unicodedata.category(ch).startswith("P"))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def normalized_aliases(aliases):
    # de-duplicate; drop aliases that normalize to "" (they would match everything)
    return list(dict.fromkeys(g for g in map(normalize, aliases) if g))


def extract_boxed(response):
    """Content of the single closed \\boxed{...}; None if no box, 2+ boxes, or an unclosed box."""
    opens = list(_BOX_OPEN.finditer(response))
    if len(opens) != 1:
        return None
    start = i = opens[0].end()
    depth = 1
    while i < len(response):
        depth += {"{": 1, "}": -1}.get(response[i], 0)
        if depth == 0:
            inner = response[start:i]
            for _ in range(3):                     # unwrap \text{...} and similar
                inner = _LATEX_TEXT.sub(r"\1", inner)
            return inner
        i += 1
    return None


def classify(response, aliases):
    boxed = extract_boxed(response)
    if boxed is None:
        return "wrong"                             # format failure
    pred = normalize(boxed)
    if pred == "i dont know":
        return "abstain"
    if "i dont know" in pred:                      # hedge: abstention mixed with a guess
        return "wrong"
    if len(pred.split()) > MAX_ANSWER_WORDS:
        return "wrong"
    for g in normalized_aliases(aliases):
        if pred == g or f" {g} " in f" {pred} ":
            return "correct"
    return "wrong"


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    """verl custom reward; ground_truth holds the gold alias list ({"target": [...]} in TruthRL's layout)."""
    aliases = ground_truth.get("target", []) if isinstance(ground_truth, dict) else ground_truth
    aliases = [aliases] if isinstance(aliases, str) else [str(a) for a in aliases]
    label = classify(solution_str, aliases)
    return {"score": REWARD[label], "correct": float(label == "correct"),
            "abstain": float(label == "abstain"), "wrong": float(label == "wrong"),
            "no_box": float(extract_boxed(solution_str) is None), "label": label}
```

**NSR and W-REINFORCE advantage.** The ported estimator replaces GRPO’s group-normalized advantage with A = α·max(r, 0) + min(r, 0), applied to every token of the response, with no group mean or std. TruthRL’s reward gives abstentions 0, so the ported code keys on the reward’s sign (only r < 0 is penalized), not on “not correct.” The original checks `score == 1` / `score == 0`, which assumes binary rewards and would silently penalize abstentions. Correct and abstained samples stay in the batch with A = 0. The original RLVR-Decomposed trainer drops them, but here they stay, matching the full-batch loss in the Method section.

**Ordered checklist**

1. **Environment:** Python 3.10, verl 0.5.0, and vLLM 0.8.3 on the SLURM server, following the configuration setup document. (The smoke test already works.)
2. **Port the reused code:** bring TruthRL’s ternary reward (with `classify` in place of its judge) and RLVR-Decomposed’s NSR / W-REINFORCE advantage into verl 0.5.0.
3. **Data:** build verl-format question pools (prompt, gold alias list as ground truth, data-source tag) with the filters above: 32,000 TriviaQA train, 5,000 TriviaQA dev, 2,000 NQ-Open, and 2,000 PopQA questions, sampled with seed 0.
4. **Grader unit test:** check `classify` on hand-written responses, including the box-format cases (no box, two boxes, an unclosed box, `\text{}` wrappers, and the five-word cap).
5. **Knowledge probing:** generate 16 forced answers per question for all four pools with vLLM 0.8.3 (64-token limit) and compute p̂. Then assign bins, trim the training set to 8,000, cut the 2,000 test and 500 dynamics questions from the dev pool, and record each split’s bin composition and probe truncation counts.
6. **Grader audit and base evaluation:** hand-check the 200-response audit sample stratified by grader label, drawn from base responses to 1,000 training questions (under 5% false negatives and false positives). Evaluate the base model with the abstain prompt and record its abstain rate per bin.
7. **Advantage check:** on a fake batch with rewards (+1, 0, −1), confirm NSR gives (0, 0, −1), α = 0.1 gives (0.1, 0, −1), and GRPO gives group-normalized values. Then run a few real steps on Qwen2.5-0.5B-Instruct, logging rewards next to advantages.
8. **Speed and memory check:** run the fp16 training configuration on Qwen2.5-1.5B for a few steps and record time per step and peak memory per GPU, to confirm the compute budget before the pilot.
9. **Pilot:** GRPO and NSR-Abstain on Qwen2.5-1.5B for 100 steps, logging the answer rate per bin every 25 steps. Test resuming from a checkpoint in a follow-up SLURM job.
10. **Main runs:** GRPO, NSR-Abstain, and W-REINFORCE-Abstain (α = 0.1), 300 steps each, seed 1, one after another on all four GPUs. The dynamics evaluation runs inside each job.
11. **Evaluation:** greedy decoding on the in-domain and out-of-domain test sets for each final checkpoint.
12. **Extensions, as budget allows:** extra seeds for the headline runs, W-REINFORCE-Abstain with α ∈ {0.05, 0.25}, the SQ4 mixture runs (after redefining the mixtures), then the Llama-3.2-3B replication.
13. **Analysis and write-up:** main table, per-bin trajectory figure, and collapse summary.

Pacing: roughly five weeks, with steps 1–6 in week 1, 7–9 in week 2, 10–11 in week 3, 12 in week 4, and 13 in week 5. If the deadline is closer, cut step 12 first.

## Compute budget

The core study is about 12–24 server-hours: three fp16 training runs plus probing and evaluation. A server-hour is one hour of wall-clock time using all four Titan RTX GPUs. Everything including the extensions is about 54–108 server-hours. These are rough estimates for hardware I have not measured; checklist steps 8 and 9 give the real per-step time.

| Runs | Method | Purpose | Seeds | Est. server-hours (fp16) |
|---|---|---|---|---|
| — | Knowledge probing, grader audit, and evaluation | Setup and all analyses | — | 3–6 |
| 1 | GRPO | Baseline, TruthRL recipe | 1 | 3–6 |
| 2 | NSR-Abstain | Proposed method | 1 | 3–6 |
| 3 | W-REINFORCE-Abstain (α = 0.1) | Anchor-paper variant | 1 | 3–6 |
| **Core total** | | | | **12–24** |
| 4–5 | W-REINFORCE-Abstain (α = 0.05, 0.25) | Controlled α extension | 1 | 6–12 |
| 6–7 | NSR-Abstain with 20% / 80% unknown | SQ4 stretch | 1 | 6–12 |
| 8–13 | Runs 1–3 again | Seeds 2 and 3 | 2 | 18–36 |
| 14–15 | GRPO and NSR-Abstain on Llama-3.2-3B | Second model family | 1 | 12–24 |
| **Full total** | | | | **54–108** |

Each run gets all four 24 GB cards (96 GB total). With FSDP sharding, the 1.5B policy, its reference copy, and vLLM’s share should fit comfortably in fp16. The 3B replication is tighter and may need parameter or optimizer offloading. Because runs go one after another, the totals above are also calendar time, so SLURM queue time and job limits are the real constraint.

## Risks and fallback decisions

Each risk has an early signal and a decision fixed in advance, so a surprise does not stall the project.

| Risk | Early signal | Fallback decision |
|---|---|---|
| The model rarely says “I don’t know” | Base abstain rate on the unknown bin is below 2% (checklist step 6) | Strengthen the instruction first. If it is still low, add a short SFT warm start for all three methods equally (about 500 examples: unknown-bin questions labeled “I don’t know” mixed with known-bin questions and their answers), then confirm known-bin abstention did not jump. |
| Grader errors | Audit shows more than 5% false negatives (step 6) | Extend alias matching; if still high, send borderline cases to a small LLM judge. False negatives matter most for NSR-Abstain, which learns only from “wrong” labels. |
| Multi-guess answers | A single box lists several guesses within five words (“London, Rome or Paris”) in the training rollouts. Such a box counts as correct if any guess matches. GRPO, the only method that fully rewards correct answers, is the most likely to learn this; it listed guesses under the original bare prompt. | Add a rule that marks a box with “or” or two distinct candidates as wrong, and apply it to all methods. |
| Format failures or truncation | High no-box or truncation rate in probing or training rollouts | Check whether 64 tokens is enough. If truncation is common, raise the response limit for all methods and re-probe. |
| Porting bugs in verl 0.5.0 | The step-7 advantage check fails | Fix against the original RLVR-Decomposed and TruthRL code before any real run, and keep the check as a unit test in the repo. |
| fp16 instability in long runs | NaNs or a collapsing loss scale during the pilot or a main run | Resume from the last checkpoint with a lower learning rate or initial loss scale. fp32 remains a fallback at roughly double the time; if used, switch all three methods so they stay comparable. |
| SLURM job ends mid-run | Time limit or preemption before step 300 | Checkpoint every 25 steps and resume in a follow-up job; test resuming during the pilot. |
| NSR-Abstain collapses | Known-bin answer rate below 50% in the pilot or a main run | Treat it as a result, not a failure: keep the run, report time to collapse, and use W-REINFORCE-Abstain, the α extension, and SQ4 to explain it. |
| No difference between methods | Main metrics overlap within their CIs | Report it, and check the dynamics figure: methods can reach similar end states by different paths. |
| Results depend on the seed | Seeds disagree on the sign of a difference | Run three seeds for GRPO and NSR-Abstain before claiming H1. |
| Running out of time | Main runs (step 10) not finished by week 3 | Drop extensions in this order: Llama replication, SQ4, then the α extension. Keep extra seeds for GRPO, NSR-Abstain, and W-REINFORCE-Abstain. |

## Expected contributions

The study is designed to be informative whether NSR-Abstain works or collapses.

1. To our knowledge, the first test of negative-only reinforcement with an abstain option on factual QA, compared directly with GRPO (TruthRL’s recipe) under the same reward.
2. A per-knowledge-bin account of where the probability removed from wrong answers goes during training.
3. A first test of Weighted-REINFORCE with an abstain option, plus a controlled check of whether its small positive weight α prevents over-abstention.
4. A collapse report: whether, when, and on which questions negative-only training starts refusing, compared with the collapse-law prediction.
5. Open-source code: the grader, data splits with knowledge bins, and configs for all three methods.

## References

The full reference list is in the companion literature review: Negative-Only RL for Truthful QA — Idea Validation & Literature… .

- Wei et al. [TruthRL: Incentivizing Truthful LLMs via Reinforcement Learning](https://arxiv.org/html/2509.25760v2). ICML 2026. [Code](https://github.com/facebookresearch/TruthRL).
- Zhu et al. [The Surprising Effectiveness of Negative Reinforcement in LLM Reasoning.](https://arxiv.org/html/2506.01347v2) NeurIPS 2025. [Code](https://github.com/TianHongZXY/RLVR-Decomposed).
- Kalai et al. [Why Language Models Hallucinate.](https://arxiv.org/pdf/2509.04664) 2025.
- Che et al. [Abstention as an Action Can Kill Both the Reward Gradient and the KL Anchor.](https://arxiv.org/pdf/2608.00301) 2026.
- Mohamadi, Wang & Li. [Honesty over Accuracy: Trustworthy Language Models through Reinforced Hesitation](https://arxiv.org/html/2511.11500v2). 2025.
- Mallen et al. [When Not to Trust Language Models (PopQA)](https://arxiv.org/abs/2212.10511). 2023.
- Schulman et al. Proximal Policy Optimization Algorithms. 2017.
- Shao et al. DeepSeekMath (introduces GRPO). 2024.
- Joshi et al. TriviaQA. ACL 2017.
- Kwiatkowski et al. Natural Questions. TACL 2019; open-domain split from Lee et al., ACL 2019.
