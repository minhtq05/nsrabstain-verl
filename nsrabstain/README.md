# nsrabstain: GRPO vs NSR-Abstain vs W-REINFORCE-Abstain on TriviaQA (verl 0.5.0, GAIVI GPU42)

Implements the proposal *Does Penalizing Only Wrong Answers Teach LLMs When Not to Answer?* Every choice the proposal does not state is logged in **[DEVIATIONS.md](DEVIATIONS.md)**.

## Layout
| Path | What |
|---|---|
| `../verl/` (edited in place) | The verl v0.5.0 port. `workers/actor/dp_actor.py` carries the GAIVI autocast + fp16 training support (env-gated, see `gaivi_scripts.md`). `core_algos.py` adds the `psr_nsr` estimator (NSR / W-REINFORCE / PSR, from RLVR-Decomposed, keyed on the reward's sign). `config/algorithm.py` and `ppo_trainer.yaml` add `advantage` and `positive_advantage_weight`. `metric_utils.py` and `ray_trainer.py` add TruthRL's reward-extra logging, group-outcome stats, and qid/bin/advantage columns in the dumps. |
| `nsrqa/grader.py` | TruthRL's ternary reward with the proposal's rule-based `classify`. This file is the verl custom reward (`compute_score`). |
| `nsrqa/prompts.py`, `nsrqa/data_io.py` | Abstain and forced prompts; verl parquet rows; knowledge bins. |
| `data/prepare_data.py` | Downloads TriviaQA, NQ-Open and PopQA, then filters (incl. any alias > 3 normalized words) and samples them into question pools. |
| `data/build_splits.py` | Probe results → p̂ → bins → flat train trim (all known, `--partial_per_level 340` partial questions at each p̂ level, random unknown questions while mean p̂ > `--min_mean_p_hat 0.5`: 32k → 7,996, DEVIATIONS 3.10) → train / test / dynamics / OOD parquets, SQ4 mixtures, composition report. |
| `data/trim_by_phat.py` | Dry-run preview of the train trim on a binned parquet (bin counts, mean p̂ and p̂ histogram before/after). |
| `eval/generate.py` | vLLM generation + grading (probing, base eval, final eval, audit sample). |
| `eval/instruction_check.py` | Instruction-following check on N raw TriviaQA-train questions (no pools/splits). Run with `slurm/probe_dev.sbatch`. |
| `eval/audit.py` | Grader hand-audit: `sample` writes the CSV, `score` computes FN/FP rates. |
| `eval/analyze.py` | `table` (main metrics, per bin, paired bootstrap, seeds), `dynamics` (key figure + collapse), `alpha` (H5), `trainlog`. |
| `train/train.sh` | Training script derived from `03_verl_grpo_smoke.sh`. `METHOD=grpo\|nsr\|wreinforce`; set `DRY_RUN=1` to print the overrides. |
| `slurm/` | One sbatch per checklist step, plus `submit_chain.sh`. |
| `tests/` | `test_grader.py` (50 cases, runs on the Mac), `test_advantage.py` (fake batch, needs verl), `check_rollout_dump.py` (real steps). |

## Setup (once)
1. Copy the changed verl files into the cluster clone `/data/quangminh/verl_test/verl` (whole files;
   `git -C verl status` lists them):
   `verl/trainer/ppo/{core_algos,ray_trainer,metric_utils}.py`, `verl/trainer/config/algorithm.py`,
   `verl/trainer/config/{ppo_trainer,_generated_ppo_trainer}.yaml`, and `verl/workers/actor/dp_actor.py`.
   `dp_actor.py` already contains the autocast + fp16 changes, byte-identical to what
   `gaivi_scripts/patch_verl_autocast.py` + `patch_verl_fp16.py` produce on v0.5.0, so the patch scripts report
   "already applied" on it and are no longer needed.
2. Code layout on GAIVI: `~/nsrabstain-verl/nsrabstain/` and `~/nsrabstain-verl/gaivi_scripts/` (side by side).
   The jobs default to `NSR_CODE=~/nsrabstain-verl/nsrabstain` and find `gaivi_scripts/` next to it; override with
   `NSR_CODE=...` / `GAIVI_SCRIPTS=...` if you move them.

Every job runs `check_verl_patched` first and stops if the port or the fp16 patch is missing.
Outputs go to `/data/quangminh/nsrabstain/{data,runs,eval,checks}`. Override paths with `NSR_ROOT=...`.

## Run order (proposal checklist)
| Step | Command | Check |
|---|---|---|
| 3 data | `sbatch ~/nsrabstain-verl/nsrabstain/slurm/prep_data.sbatch` | Grader test 50/50; `data/pools/prepare_report.json` |
| 5 probing | `sbatch ~/nsrabstain-verl/nsrabstain/slurm/probe.sbatch` (add `--export=ALL,UNKNOWN_FRACS="0.2 0.8"` for SQ4; trim via `PARTIAL_PER_LEVEL=340,MIN_MEAN_P_HAT=0.5`, `TRIM=none` disables; rebuild splits only with `SKIP_PROBE=1`) | `data/final/composition.md` (train 7,996, mean p̂ > 0.5; trim line and p̂ histogram; table of probe samples that hit the 64-token limit) |
| 6 base eval + audit | `sbatch ~/nsrabstain-verl/nsrabstain/slurm/base_eval.sbatch` | Unknown-bin abstain ≥ 2%. Fill `eval/base/audit.csv`, then `python eval/audit.py score --csv audit.csv` (FN and FP < 5%) |
| 7–8 checks | `sbatch ~/nsrabstain-verl/nsrabstain/slurm/check.sbatch` | unit PASS; smoke PASS ×3 (advantages match rewards); speed: s/step and peak memory |
| 9 pilot | `bash ~/nsrabstain-verl/nsrabstain/slurm/submit_chain.sh 2 --export=ALL,METHOD=grpo,STEPS=100,EXP_SUFFIX=_pilot --time=01:00:00` (same for `METHOD=nsr`) | The short time limit forces a resume in job 2; per-bin answer rate every 25 steps in the log |
| 10 main | `bash ~/nsrabstain-verl/nsrabstain/slurm/submit_chain.sh 2 --export=ALL,METHOD=grpo` (then `nsr`, then `wreinforce`); 200 steps by default (DEVIATIONS 4.3) | `runs/<exp>/DONE`, `hf_final/` |
| 11 eval | `sbatch --export=ALL,EXPS="grpo_s1 nsr_s1 wreinforce_a0.1_s1" ~/nsrabstain-verl/nsrabstain/slurm/eval.sbatch` | `eval/<exp>/*.jsonl` |
| 12 extensions | `METHOD=wreinforce,ALPHA=0.05` / `0.25`; `SEED=2,3`; `METHOD=nsr,TRAIN_FILE=$NSR_FINAL/train_unk20.parquet,EXP_SUFFIX=_unk20` | — |
| 13 analysis | see below | — |

Experiment names are `grpo_s1`, `nsr_s1`, `wreinforce_a0.1_s1` and so on, plus `EXP_SUFFIX`. Re-submitting the same name resumes it.

## What to watch during training (console log, `step:N - ...`)
- `critic/rewards/{correct,abstain,wrong}`: outcome rates of the training rollouts.
- `val-aux/triviaqa_dyn_known/abstain/mean@8` (also `partial` and `unknown`): **collapse** is a known-bin abstain rate above 0.5, i.e. an answer rate below 50%. Logged at step 0 and every 25 steps through step 200.
- `group_outcome/all_wrong_frac`, `group_outcome/zero_variance_frac`: how much of the batch gives GRPO no signal.
- fp16 health: `actor/fp16_skipped_total` should stay near 0, `actor/loss_scale`, `training/rollout_probs_diff_mean` around 4e-4.
- `response_length/mean`: rising lengths may mean multi-guess hedging (DEVIATIONS 2.6).

## Analysis (anywhere with numpy and matplotlib; e.g. rsync `eval/` and `runs/*/val_generations` to the Mac)
```bash
python eval/analyze.py table --run base=$E/base --run grpo=$E/grpo_s1 --run nsr=$E/nsr_s1 \
    --run wreinforce=$E/wreinforce_a0.1_s1 --ref grpo --out_dir $E/analysis           # SQ1, H1-H4
python eval/analyze.py dynamics --run grpo=$R/grpo_s1 --run nsr=$R/nsr_s1 \
    --run wreinforce=$R/wreinforce_a0.1_s1 --out_dir $E/analysis                      # SQ2 figure, collapse
python eval/analyze.py alpha --run 0.05=$E/wreinforce_a0.05_s1 --run 0.1=$E/wreinforce_a0.1_s1 \
    --run 0.25=$E/wreinforce_a0.25_s1 --out_dir $E/analysis                            # H5
python eval/analyze.py trainlog --log $R/nsr_s1/logs/*.log --out $E/analysis/nsr_s1_train.csv
```
With several seeds, label runs `grpo@s1`, `grpo@s2`, and so on. The table then adds mean ± sd across seeds and pairs the bootstrap comparisons by seed.
