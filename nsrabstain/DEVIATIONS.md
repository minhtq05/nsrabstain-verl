# Deviations log

This file tracks implementation choices that the proposal (`docs/Research_Proposal_Negative_Only_RL_Abstention.md`, revised Nov 21 2026) does not state.
Method and process decisions live in the proposal itself. Add an entry here whenever the code makes a choice the proposal leaves open, and move it into the proposal if it becomes a methodological decision. Each entry gives the choice, the reason, and where it lives in the code.

Status: **D** = deviates from the proposal or the original code. **A** = adds something the proposal leaves open.

Entry numbers are kept stable because code comments cite them. Entries merged into the proposal on 2026-11-21 were removed; see *Retired entries* at the end.

---

## 1. Method and port (verl 0.5.0)

| # | Status | What | Why | Where |
|---|---|---|---|---|
| 1.3 | A | New config defaults: `algorithm.advantage=negative`, `algorithm.positive_advantage_weight=0.1`. The NSR repo's defaults were `positive` and `1`. | The scripts always set both explicitly; the defaults only matter for hand-written commands. | `config/algorithm.py`, `ppo_trainer.yaml` |
| 1.4 | D | Not ported: NSR's alternative W-REINFORCE through the policy loss (`positive_learning_weight`), NSR's skipping of the ref-model pass when `kl_coef=0`, NSR's `lr_decay` / `prompt_template_type` / `max_num_batched_tokens` changes, and TruthRL's `enable_dynamic_reward` GRPO option. | None is used by the methods in the proposal. W-REINFORCE goes through the advantage, as the proposal specifies. | — |
| 1.9 | A | GRPO uses verl's built-in estimator: unbiased group std, ε = 1e-6, `norm_adv_by_std_in_grpo=True`. | "verl's GRPO estimator" (proposal). | verl |
| 1.10 | A | Extra training metrics. `critic/rewards/{correct,abstain,wrong,no_box}` is TruthRL's reward-extra logging. `group_outcome/*_frac` (all-correct, all-wrong, all-abstain, any-correct, any-wrong, zero-variance groups) generalizes NSR's solved/unsolved counters to three outcomes. | Monitoring only; no effect on training. | `metric_utils.py`, `ray_trainer.py` |
| 1.11 | A | Generation dumps: training rollouts every step (`<run>/rollouts/<step>.jsonl`, with reward, label, **advantage**, qid, bin, p̂) and dynamics samples (`<run>/val_generations/<step>.jsonl`, with qid, bin, p̂). | Lets checklist step 7 compare advantages with rewards on real batches, lets the analysis join samples with knowledge bins, and is where the multi-guess risk is watched. | `ray_trainer.py` (`_extra_info_columns`) |

## 3. Data

| # | Status | What | Why | Where |
|---|---|---|---|---|
| 3.3 | A | The 350-token prompt filter (proposal, *Data filtering*) equals the original 128-token limit on the old zero-shot prompt plus the 222 tokens the 5-shot block adds to every question (measured on 34,000 questions; the offset is constant), so the same questions pass. Changing "3" to "5" words in the prompt left its length unchanged. Filter counts are in `pools/prepare_report.json`. | A tight `max_prompt_length` keeps padding cheap (`use_remove_padding=False` on Turing). | `prepare_data.py` (`--max_prompt_tokens`) |
| 3.5 | A | Offline evaluation renders prompts exactly the way verl's dataset does. `build_splits.py` re-renders the `prompt` column from `extra_info.question`, so the final parquets always carry the current abstain prompt, even if the pools were written with an older one. | Keeps training and offline evaluation on the same prompt. | `nsrqa/prompts.py`, `build_splits.py` |
| 3.7 | A | Dynamics rows use `data_source = triviaqa_dyn_<bin>`, so verl's validation metrics come out per bin in the training log. | — | `build_splits.py` |
| 3.10 | D | **Flat trim** (replaces the proposal's *Training-set trim*, which dropped the 10,000 lowest-p̂ partial questions and 14,000 random unknown ones). Keep all known questions; keep `--partial_per_level` (340) random partial questions at **each** p̂ level 1/16 … 11/16; keep the largest random set of unknown questions that keeps the train mean p̂ **strictly above** `--min_mean_p_hat` (0.5), computed in exact fractions. On the 32k probe: 3,082 known + 3,740 partial + 1,174 unknown = **7,996**, mean p̂ 0.50002, unknown share 14.7% (was 26%). Since unknown questions add 0 to the p̂ sum, train size ≈ 5,191 + 8.25 × per-level count; 340 was chosen to stay near 8,000. Each draw uses `default_rng(SPLIT_SEED)`, separate from the test/dynamics RNG, so those splits do not change. The full pool is kept as `train_untrimmed.parquet`; counts, the p̂ histogram before/after and dropped qids are in `composition.json` (`_trim`) and `composition.md`. `build_splits.py` stops if a partial level is short or known + partial alone have mean p̂ ≤ the target. Preview with `data/trim_by_phat.py`; `--trim none` keeps the full pool. The old lowest-p̂ trim is in git history before this change. | The old trim kept only partial questions with p̂ ≥ 0.5, so training had **no** questions with 0 < p̂ < 0.5. That is the range where the ternary reward prefers abstaining (2p − 1 < 0) yet guesses sometimes score, i.e. where GRPO (rewards lucky guesses) and NSR-Abstain (does not) should differ most. It also made the training partial bin (mean p̂ 0.61) a different population from the test/dynamics partial bin (0.30). The flat draw covers every level without selecting on the answer/abstain boundary; collapse risk from a low mean p̂ is controlled through the unknown count only. | `build_splits.py::trim_train`, `probe.sbatch` (`TRIM`, `PARTIAL_PER_LEVEL`, `MIN_MEAN_P_HAT`), `data/trim_by_phat.py` |

## 4. Training infrastructure

| # | Status | What | Why | Where |
|---|---|---|---|---|
| 4.2 | A | After a resume, step-0-style validation runs again at the resumed step and overwrites that step's dump with fresh samples. | verl behavior (`val_before_train`). | — |
| 4.3 | A | `max_prompt_length=352` (the 350-token prep filter, rounded up; the longest prompt measured was 335). `max_response_length=64` was briefly raised to 128 on 2026-11-19 and lowered back to 64 the same day. vLLM seed = training seed. `total_epochs` = ⌈steps·128/N_train⌉ as a cap, computed from the train file (4 for the 7,996-question set); `total_training_steps` stops training. | — | `train/train.sh` |
| 4.5 | A | The final checkpoint is merged to HF format (`verl.model_merger`) for offline evaluation; vLLM loads it in fp16. | — | `train/train.sh` |
| 4.6 | A | All verl changes, including the autocast + fp16 support in `dp_actor.py` (validated in gaivi job 592718), are edited directly in the local v0.5.0 clone and copied by hand into the cluster clone (no patch scripts needed). Jobs check for both the port and the fp16 code before starting. | The cluster has its own verl clone. | `config_nsr.sh::check_verl_patched`, `verl/workers/actor/dp_actor.py` |
| 4.7 | D | **200 training steps** (proposal: 300), via the `STEPS` default in `train.sh`. 200 × 128 = 25,600 prompts, about 3.2 epochs of 7,996 questions, 200 optimizer updates. Dynamics evaluation and checkpoints stay every 25 steps, so the last point is step 200 (9 dynamics points including step 0). The collapse criterion's "recovered" check uses the final step (200). | Compute. Matches TruthRL's 200 GRPO updates (64 prompts × 1 update per step); NSR's 140 steps are 1,024 prompts × 4 updates each, so they are not comparable by step count. Risk: NSR-Abstain's effective step size shrinks as wrong answers become rarer, and a late refusal spike may not have time to recover; check the pilot's per-bin curves have levelled off by 200. | `train/train.sh` (`STEPS`), `slurm/train.sbatch`, `slurm/check.sbatch` |

## 5. Evaluation and analysis

| # | Status | What | Why | Where |
|---|---|---|---|---|
| 5.5 | A | Evaluation and probing run on vLLM V0 with xformers, fp16, TP = 1, one process per GPU (`generate.py`; max tokens 64 by default, override in probing with `MAX_TOKENS`). `generate.py` stores `n_truncated` per question (vLLM `finish_reason == "length"`) and prints the total; `build_splits.py` adds up probe truncations per pool and per bin in `composition.md` / `composition.json` (`_probe_truncated`). `instruction_check.py` reports the boxed format: exactly one box, box ≤ 5 words (`box_le_cap`), ≤ 1 sentence before the box (heuristic), text after the box. The audit CSV has a `boxed_answer` column. | Feeds the proposal's format-failure metric and the truncation check. | `eval/generate.py`, `data/build_splits.py`, `eval/instruction_check.py`, `eval/audit.py` |

## 6. Not implemented yet (proposal fallbacks / extensions)

- SFT warm start (fallback if base abstention on the unknown bin is below 2%). `base_eval.sbatch` prints this check.
- Small LLM judge for borderline grader cases (fallback if the audit's FN rate is above 5%).
- Multi-guess rule (fallback if boxed answers listing several guesses show up in the rollout dumps).
- SQ4 mixtures drawn from the untrimmed pool: `build_splits.py::make_mixture` still draws them from the trimmed training set. With the flat trim (3.10) that set has only 1,174 unknown questions, so an 80%-unknown mixture would hold at most ~1,470 questions; drawing unknown questions from `train_untrimmed` is now required before running SQ4.
- Llama-3.2-3B replication: `train.sh` accepts `MODEL=`, but parameter or optimizer offloading is untested.

## Retired entries

Merged into the proposal on 2026-11-21. Code comments that cite these numbers now refer to the proposal section listed.

| # | Topic | Proposal section |
|---|---|---|
| 1.1 | NSR-Abstain keeps the full batch | Method → *Full batch*; Implementation plan → *NSR and W-REINFORCE advantage* |
| 1.2 | Advantage keyed on the reward's sign | Implementation plan → *NSR and W-REINFORCE advantage* |
| 1.5 | KL applies to NSR and W-REINFORCE | Method → *Shared policy loss*; hyperparameter table |
| 1.6 | `seq-mean-token-mean` loss aggregation | Hyperparameter table |
| 1.7 | Entropy coefficient 0 | Hyperparameter table |
| 1.8 | One optimizer step per batch, grad clip 1.0, constant LR | Hyperparameter table |
| 2.1 | Empty aliases skipped | Experimental setup → *Grader*, step 2; grader code |
| 2.2 | Only the single boxed answer is graded | *Grader*, step 1; grader code |
| 2.3 | "I don't know" only inside the box | *Grader*, step 3 |
| 2.4 | Rule-based grader instead of TruthRL's judge | Implementation plan → *Stack and reused code* |
| 2.5 | `compute_score` returns a dict | Grader code |
| 2.6 | Open risk: multi-guess boxed answers | Risks → *Multi-guess answers* |
| 2.7 | Gold alias lists per dataset | Experimental setup → *Gold answers* |
| 2.8 | 5-word cap on the boxed answer | *Grader*, step 4 |
| 3.1 | TriviaQA `unfiltered.nocontext` splits | *Model and data* table |
| 3.2 | Dev pool, test, equal-per-bin dynamics set | *Model and data* table |
| 3.4 | NQ-Open / PopQA splits, OOD sets binned | *Model and data* table; *Knowledge bins* |
| 3.6 | Data seed 0, splits fixed across seeds | *Data filtering*; hyperparameter table |
| 3.8 | SQ4 mixture sizes | Evaluation → *Planned analyses*, item 4 |
| 3.9 | Short-answer (≤ 3-word alias) filter | *Data filtering* |
| 3.11 | Few-shot boxed-answer prompts | *Prompts* |
| 4.1 | Dynamics evaluation inside training, last 2 checkpoints kept | Hyperparameter table; Evaluation |
| 4.4 | fp16 actor with fp32 master weights and loss scaling | Hyperparameter table; *Stack and reused code* |
| 5.1 | Grader audit stratified by label | *Grader*, step 7 |
| 5.2 | Paired bootstrap details | *Planned analyses*, item 1 |
| 5.3 | α crossing by interpolation over 17 p̂ levels | *Planned analyses*, item 3 |
| 5.4 | Collapse detection on the dynamics set | Evaluation → *Collapse criterion* |
