# Deviations log

This file tracks every implementation choice that the proposal ("Does Penalizing Only Wrong Answers Teach LLMs When Not to Answer?", Nov 5 2026) does not state.
Add an entry whenever the code changes something here. Each entry gives the choice, the reason, and where it lives in the code.

Status: **D** = deviates from the proposal or the original code. **A** = adds something the proposal leaves open. **N** = note: the proposal already implies it, but it differs from an anchor repo.

---

## 1. Method and port (verl 0.5.0)

| # | Status | What | Why | Where |
|---|---|---|---|---|
| 1.1 | **D** (approved 2026-11-11) | **NSR-Abstain keeps the full batch.** Correct and abstained samples stay in the batch with A = 0. The original RLVR-Decomposed trainer instead drops every non-wrong sample (`batch.subset(incorrect_idx)` + `drop_extra_rows`), so its loss is averaged over wrong samples only. | This matches the proposal's loss (mean over all of B) and keeps the KL term and batch geometry identical across methods. The consequence is that NSR's effective step size shrinks as the wrong-answer fraction drops. The original's subsetting is a possible ablation and is not implemented. | `core_algos.py::compute_psr_nsr_outcome_advantage` |
| 1.2 | N | The advantage is keyed on the reward's **sign**: A = α·max(r,0) + min(r,0). The original checks `score == 1` / `score == 0`, which assumes binary rewards. | The proposal asks for this; otherwise abstentions would be penalized. | same |
| 1.3 | A | New config defaults: `algorithm.advantage=negative`, `algorithm.positive_advantage_weight=0.1`. The NSR repo's defaults were `positive` and `1`. | The scripts always set both explicitly; the defaults only matter for hand-written commands. | `config/algorithm.py`, `ppo_trainer.yaml` |
| 1.4 | D | Not ported: NSR's alternative W-REINFORCE through the policy loss (`positive_learning_weight`), NSR's skipping of the ref-model pass when `kl_coef=0`, NSR's `lr_decay` / `prompt_template_type` / `max_num_batched_tokens` changes, and TruthRL's `enable_dynamic_reward` GRPO option. | None is used by the methods in the proposal. W-REINFORCE goes through the advantage, as the proposal specifies. | — |
| 1.5 | N | The KL loss (β = 0.001, `low_var_kl`) applies to NSR and W-REINFORCE too. The NSR repo trained with `kl_coef=0`. | The proposal fixes β for all methods. | `train/train.sh` |
| 1.6 | N | `loss_agg_mode=seq-mean-token-mean` for all methods. Both anchors used verl's default `token-mean`. | The proposal's loss formula and hyperparameter table. With answers of 64 tokens or fewer the difference is small. | `train/train.sh` (`LOSS_AGG`) |
| 1.7 | A | Entropy coefficient 0. | The proposal doesn't say. 0 is verl 0.5.0's default and TruthRL's value (the NSR repo's old config had 0.001). | `train/train.sh` (`ENTROPY`) |
| 1.8 | A | `ppo_mini_batch_size` = the train batch (128 prompts), `ppo_epochs=1`: one optimizer step per 1,024 completions, so the policy-ratio clip only acts on the vLLM-vs-actor mismatch. Gradient clip 1.0, constant LR with no warmup (verl defaults). | The proposal says "batch per optimizer step 128 × 8". TruthRL also used mini-batch = batch. | `train/train.sh` |
| 1.9 | A | GRPO uses verl's built-in estimator: unbiased group std, ε = 1e-6, `norm_adv_by_std_in_grpo=True`. | "verl's GRPO estimator" (proposal). | verl |
| 1.10 | A | Extra training metrics. `critic/rewards/{correct,abstain,wrong}` is TruthRL's reward-extra logging. `group_outcome/*_frac` (all-correct, all-wrong, all-abstain, any-correct, any-wrong, zero-variance groups) generalizes NSR's solved/unsolved counters to three outcomes. | Monitoring only; no effect on training. | `metric_utils.py`, `ray_trainer.py` |
| 1.11 | A | Generation dumps: training rollouts every step (`<run>/rollouts/<step>.jsonl`, with reward, label, **advantage**, qid, bin, p̂) and dynamics samples (`<run>/val_generations/<step>.jsonl`, with qid, bin, p̂). | Lets checklist step 7 compare advantages with rewards on real batches, and lets the analysis join samples with knowledge bins. | `ray_trainer.py` (`_extra_info_columns`) |

## 2. Grader / reward

| # | Status | What | Why | Where |
|---|---|---|---|---|
| 2.1 | D | Gold aliases that normalize to an empty string (e.g. an alias "The") are skipped. | Otherwise the containment rule (`" " in " pred "`) would mark every response correct. | `nsrqa/grader.py::normalized_aliases` |
| 2.2 | A | The whole decoded response is graded (special tokens stripped). Nothing is extracted, and a response cut off at 64 tokens is graded as it is, which in practice means wrong. The plan considered grading only the first line; this was **dropped** because it would let the policy put guesses on later lines. | Resistance to reward hacking. The audit measures the false-negative cost. | grader |
| 2.3 | N | No `\boxed{}` extraction, and "I don't know" counts as an abstention only on an **exact** match; anything else containing it is wrong. TruthRL requires a box and gives 0 to any response that contains "i dont know". | The proposal's prompt and grader rules 2 and 4. | grader |
| 2.4 | N | TruthRL's 70B LLM judge is replaced by the rule-based `classify`. | Proposal. | grader |
| 2.5 | A | `compute_score` returns `{score, correct, abstain, wrong, label}` instead of a bare float. | Logging only; `score` is the reward. | grader |
| 2.6 | **Open risk** | Within 10 words, a response that lists several guesses ("Paris or London") counts as correct if any guess matches. This is the proposal's grader working as written, and tests/test_grader.py documents it. RL could learn to hedge this way, and GRPO is the method most likely to, since it is the one that rewards correct answers. | Watch `response_length/mean` and the rollout dumps. If it shows up, add a rule such as "wrong if two or more distinct candidate answers" and log it here. | — |
| 2.7 | A | TriviaQA gold list = `answer.value` + `answer.aliases` + `answer.normalized_aliases` (de-duplicated after normalization). NQ-Open uses `answer`; PopQA uses `possible_answers`. | Maximize recall, since false negatives hurt NSR most. | `data/prepare_data.py` |

## 3. Data

| # | Status | What | Why | Where |
|---|---|---|---|---|
| 3.1 | A | TriviaQA config is `unfiltered.nocontext`. Training questions come from its `train` split; test and dynamics questions from its `validation` split ("dev"). | The proposal says "no-context setting" without naming a config. | `prepare_data.py` |
| 3.2 | A | A dev pool of 4,000 questions is probed. Test = a random 2,000 of it; dynamics = 500 from the rest, **equal per bin (167/167/166)**. | The proposal says "stratified by bin" (approved: equal). Equal counts keep the partial and unknown curves from being noisy. | `build_splits.py` |
| 3.3 | A | Filters applied before sampling: no usable alias; any alias longer than 3 words (3.9); duplicate question (normalized text); abstain prompt longer than **128 tokens** (Qwen default system prompt included); evaluation questions whose text matches a sampled training question. Counts are in `pools/prepare_report.json`. | Correctness, plus a tight `max_prompt_length` (padding cost, since `use_remove_padding=False` on Turing). | `prepare_data.py` |
| 3.4 | A | NQ-Open = the HF `nq_open` **validation** split (3,610 questions; the open-domain "test" set of Lee et al.), sampled down to 2,000. PopQA = the `test` split (14,267), sampled down to 2,000. The OOD sets are **probed and binned too**. | The proposal asks for per-bin results everywhere. | `prepare_data.py`, `probe.sbatch` |
| 3.5 | A | Prompts are a single user turn with no system message, so Qwen2.5's chat template inserts its default system prompt. Offline evaluation renders prompts exactly the way verl's dataset does. | The proposal says only "through the model's chat template". | `nsrqa/prompts.py` |
| 3.6 | A | Data sampling seed 0, independent of the training seed (1, 2, 3). Splits stay fixed across seeds. | — | `prepare_data.py`, `build_splits.py` |
| 3.7 | A | Dynamics rows use `data_source = triviaqa_dyn_<bin>`, so verl's validation metrics come out per bin in the training log. | — | `build_splits.py` |
| 3.8 | A | SQ4 mixtures (`--unknown_fracs 0.2 0.8`) are subsampled from the training set **after the 3.10 trim** at the largest size it allows, so they are smaller than it and differ in size from each other. **With the default trim (about 130 unknowns left) they would be tiny (~650 / ~160 questions); revisit before running SQ4** (e.g. draw unknowns from `train_untrimmed.parquet`). | The proposal doesn't specify mixture sizes. | `build_splits.py::make_mixture` |
| 3.9 | **D** (approved 2026-11-12) | **Short-answer filter:** a question is dropped from every pool (train, dev, NQ-Open, PopQA) if **any** of its gold aliases has more than **3 words after grader normalization** (lowercase, punctuation and articles removed). Measured on the raw HF data (2026-11-12): drops 42,091 / 87,622 TriviaQA train (48%), 5,436 / 11,313 TriviaQA dev (48%), 428 / 3,610 NQ-Open (12%), 2,247 / 14,267 PopQA (16%). After all filters the pools still reach their target sizes (available: train 45,303 for 16,000; dev 5,858 for 4,000; NQ-Open 3,180 for 2,000; PopQA 10,975 for 2,000). | Makes exact / whole-phrase matching more reliable. Cost: the question distribution shifts toward short-entity answers (half of TriviaQA is removed), so results describe that subset. | `prepare_data.py::clean` (`--max_alias_words 3`) |
| 3.10 | **D** (approved 2026-11-13) | **Training-set trim.** The train pool is probed at **32,000** questions, then the **4,000 partial questions with the lowest p̂** and **16,000 random unknown questions** are dropped, leaving **12,000** training questions. p̂ is k/16, so ties at the partial cutoff are broken by a seeded shuffle (`default_rng(SPLIT_SEED)`, separate from the test/dynamics RNG, so those splits are unchanged). The full pool is kept as `train_untrimmed.parquet`; the cutoff, tie counts and dropped qids are in `composition.json` (`_trim`). Estimated from the 16k probe's mix (18% / 31.5% / 50.4%): ~5.8k known, ~6.1k partial, **~130 unknown (~1%)** remain, versus ~50% unknown in the natural mix. If the pool has fewer than 16,000 unknowns, `build_splits.py` stops. | The proposal trains on the natural bin mix; this changes it: the training set is nearly all known and partial, and the partial bin is shifted toward higher p̂. Test, dynamics and OOD sets are not trimmed. Disable with `TRIM_PARTIAL=0 TRIM_UNKNOWN=0`. | `build_splits.py::trim_train` (`--trim_partial`, `--trim_unknown`), `probe.sbatch`; preview with `data/trim_by_phat.py` |

## 4. Training infrastructure

| # | Status | What | Why | Where |
|---|---|---|---|---|
| 4.1 | **D** | **Dynamics evaluation runs inside training** (verl validation: n = 8, T = 1.0, every 25 steps plus step 0) instead of loading each saved checkpoint afterwards. Only the **last 2 checkpoints** are kept. | 12 checkpoints × about 18 GB (fp32 weights + Adam) won't fit the 100 GB quota. The dynamics numbers are the same; the cost is that intermediate checkpoints can't be re-evaluated on other sets later. | `train/train.sh` (`TEST_FREQ`, `MAX_CKPT`) |
| 4.2 | A | After a resume, step-0-style validation runs again at the resumed step and overwrites that step's dump with fresh samples. | verl behavior (`val_before_train`). | — |
| 4.3 | A | `max_prompt_length=128`, `max_response_length=64`, rollout `top_p=1.0`, vLLM seed = training seed, `total_epochs` = ⌈300·128/N_train⌉ as a cap (computed from the train file; 4 for the 12,000-question trimmed set), `total_training_steps=300` (3.2 epochs on 12,000). | — | `train/train.sh` |
| 4.4 | N | fp16 actor and reference with fp32 master weights, dynamic loss scaling and fp32 log-probs (validated in gaivi job 592718). The vLLM rollout runs in fp16. | Proposal: "fp16 for training and evaluation". | `verl/workers/actor/dp_actor.py` (same code as `gaivi_scripts/patch_verl_{autocast,fp16}.py`) |
| 4.5 | A | The final checkpoint is merged to HF format (`verl.model_merger`) for offline evaluation; vLLM loads it in fp16. | — | `train/train.sh` |
| 4.6 | A | All verl changes, including the autocast + fp16 support in `dp_actor.py`, are edited directly in the local v0.5.0 clone and copied by hand into the cluster clone (no patch scripts needed). Jobs check for both the port and the fp16 code before starting. | The cluster has its own verl clone. | `config_nsr.sh::check_verl_patched` |

## 5. Evaluation and analysis

| # | Status | What | Why | Where |
|---|---|---|---|---|
| 5.1 | A | The grader-audit sample is **stratified by grader label** (90 correct, 90 wrong, 20 abstain), drawn from base-model responses to 1,000 training questions (abstain prompt, T = 1.0, the setting the reward sees). FN rate = P(human correct ∣ grader wrong); FP rate = P(human not correct ∣ grader correct); 95% Wilson CIs. | A uniform sample of 200 would contain too few of the rarer label to estimate both rates. | `eval/audit.py` |
| 5.2 | A | Paired bootstrap: percentile 95% CI over questions present in both runs, 1,000 resamples; seeded runs pair by seed index. | — | `eval/analyze.py table` |
| 5.3 | A | α crossing: answer rate (greedy, in-domain test) as a function of base p̂ (17 levels), with the 50% crossing found by linear interpolation. | The proposal says "plot answer rate against base p̂". | `eval/analyze.py alpha` |
| 5.4 | A | Collapse detection uses the dynamics set (167 known questions) at 25-step resolution. A run "recovers" if its final known-bin answer rate is at least 50%. | — | `eval/analyze.py dynamics` |
| 5.5 | A | Evaluation decoding: max 64 new tokens, vLLM V0 with xformers, fp16, TP = 1, one process per GPU. | Same limits as training. | `eval/generate.py` |

## 6. Not implemented yet (proposal fallbacks / extensions)

- SFT warm start (fallback if base abstention on the unknown bin is below 2%). `base_eval.sbatch` prints this check.
- Small LLM judge for borderline grader cases (fallback if the audit's FN rate is above 5%).
- Llama-3.2-3B replication: `train.sh` accepts `MODEL=`, but parameter or optimizer offloading is untested.
