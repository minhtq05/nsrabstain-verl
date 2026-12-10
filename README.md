# nsrabstain: GRPO vs NSR-Abstain vs W-REINFORCE-Abstain on TriviaQA (verl 0.5.0, GAIVI GPU42)

Implements the proposal *Does Penalizing Only Wrong Answers Teach LLMs When Not to Answer?* Every choice the proposal does not state is logged in **[DEVIATIONS.md](DEVIATIONS.md)**.

## Layout
| Path | What |
|---|---|
| `setup_verl.sh` | Rebuilds `verl/` from upstream verl v0.5.0 (commit `8fdc4d3`): clones it, applies the embedded patch (= `git -C verl diff --full-index HEAD`), and checks every edited file byte for byte. See [Reproducing from scratch](#reproducing-from-scratch). |
| `requirements.txt` | `pip freeze` of the training conda env (Python 3.10, CUDA 12.4 wheels, Linux x86_64). |
| `verl/` (edited in place, not in git; rebuild with `setup_verl.sh`) | The verl v0.5.0 port. `workers/actor/dp_actor.py` carries the GAIVI autocast + fp16 training support (env-gated, see `gaivi_scripts.md`). `core_algos.py` adds the `psr_nsr` estimator (NSR / W-REINFORCE / PSR, from RLVR-Decomposed, keyed on the reward's sign). `config/algorithm.py` and `ppo_trainer.yaml` add `advantage` and `positive_advantage_weight`. `metric_utils.py` and `ray_trainer.py` add TruthRL's reward-extra logging, group-outcome stats, and qid/bin/advantage columns in the dumps. `utils/tracking.py` keeps one MLflow run per experiment across resumed jobs. |
| `nsrabstain/nsrqa/grader.py` | TruthRL's ternary reward with the proposal's rule-based `classify`. This file is the verl custom reward (`compute_score`). |
| `nsrabstain/nsrqa/prompts.py`, `nsrabstain/nsrqa/data_io.py` | Abstain and forced prompts; verl parquet rows; knowledge bins. |
| `nsrabstain/data/prepare_data.py` | Downloads TriviaQA, NQ-Open and PopQA, then filters (incl. any alias > 3 normalized words) and samples them into question pools. |
| `nsrabstain/data/build_splits.py` | Probe results → p̂ → bins → flat train trim (all known, `--partial_per_level 340` partial questions at each p̂ level, random unknown questions while mean p̂ > `--min_mean_p_hat 0.5`: 32k → 7,996, DEVIATIONS 3.10) → train / test / dynamics / OOD parquets, SQ4 mixtures, composition report. |
| `nsrabstain/data/trim_by_phat.py` | Dry-run preview of the train trim on a binned parquet (bin counts, mean p̂ and p̂ histogram before/after). |
| `nsrabstain/eval/generate.py` | vLLM generation + grading (probing, base eval, final eval, audit sample). |
| `nsrabstain/eval/instruction_check.py` | Instruction-following check on N raw TriviaQA-train questions (no pools/splits). Run with `slurm/probe_dev.sbatch`. |
| `nsrabstain/eval/audit.py` | Grader hand-audit: `sample` writes the CSV, `score` computes FN/FP rates. |
| `nsrabstain/eval/run_eval.sh` | Evaluation of one run (or `base`): greedy + sampled generations, `collect`, `summary` (→ MLflow), optional pruning. Called by `train.sh` after training. |
| `nsrabstain/eval/check_merge.py` | `dynamics`: does `hf_final` reproduce the last in-training dynamics point (run by `run_eval.sh`; a mismatch blocks `EVAL_DONE` and pruning). `weights`: merged dtype, non-finite values, share of the update a bf16 merge would erase. |
| `nsrabstain/eval/analyze.py` | `table` (main metrics, per bin, paired bootstrap, seeds), `dynamics` (key figure + collapse), `alpha` (H5), `trainlog`, `collect` (dynamics + train metrics into the eval dir), `summary` (per-run `summary.json`, pass@k, maj@k). |
| `nsrabstain/eval/report.py` | Paper figures and tables from the eval dirs (`make_figs.py`: Fig. 1–4; `make_tables.py`: Tables 1–2 + appendix, Markdown and LaTeX). |
| `nsrabstain/train/train.sh` | Training script derived from `03_verl_grpo_smoke.sh`. `METHOD=grpo\|nsr\|wreinforce`; set `DRY_RUN=1` to print the overrides. |
| `nsrabstain/slurm/` | One sbatch per checklist step, plus `submit_chain.sh`. |
| `nsrabstain/tests/` | `test_grader.py` (50 cases, runs on the Mac), `test_eval_metrics.py` (pass@k / maj@k / format failures, runs on the Mac), `test_advantage.py` (fake batch, needs verl), `check_rollout_dump.py` (real steps). |

## Reproducing from scratch
`verl/` is not tracked by this repo's git (it is a separate clone of upstream verl), so a fresh clone of this repo
does not contain it. Two steps recreate the code and the environment the runs used. You need Linux x86_64, an NVIDIA
GPU with a CUDA 12 driver, conda and git.

1. **verl.** From the repo root:
   ```bash
   bash setup_verl.sh            # or: bash setup_verl.sh /path/to/verl
   ```
   This clones upstream verl at commit `8fdc4d3f202f41461f4de9f42a637228e342668b` (tag `v0.5.0`) into `verl/`
   next to `nsrabstain/` (where `VERL_DIR` in `nsrabstain/config.sh` looks), applies this project's changes to the
   11 files listed under Layout, and checks each edited file against the git blob id recorded in the patch. The result
   is identical to the `verl/` the experiments ran on. If the folder already exists, it must be a verl clone at that
   commit. Files already patched are skipped, so re-running is safe. A file that matches neither v0.5.0 nor the
   patched version stops the script and is never overwritten. Set `VERL_REPO_URL=...` to clone from a mirror.
2. **Conda env.** `requirements.txt` is the `pip freeze` of the training env
   (`/data/quangminh/conda_envs/verl050-py310`): Python 3.10, torch 2.6.0 (CUDA 12.4 wheels), vLLM 0.8.3,
   xformers 0.0.29.post2, transformers 4.51.3, ray 2.47.1, flash-attn 2.7.4.post1 (a prebuilt
   `cp310 linux_x86_64` wheel URL), MLflow 3.18.0. It also pins verl as `-e git+...verl.git@8fdc4d3#egg=verl`,
   which would install an **unpatched** verl into `./src/verl`. Leave that line out and install the patched
   `verl/` from step 1 instead:
   ```bash
   conda create -y -p "$CONDA_ENV_PREFIX" -c conda-forge --override-channels python=3.10 pip
   conda activate "$CONDA_ENV_PREFIX"
   grep -v 'egg=verl$' requirements.txt > /tmp/requirements-noverl.txt
   python -m pip install -r /tmp/requirements-noverl.txt
   python -m pip install --no-deps -e verl            # the patched clone from step 1
   python -m pip show verl | grep 'Editable project location'   # must print <this repo>/verl
   ```
   Pick any `CONDA_ENV_PREFIX`. The job scripts read `CONDA_ENV_PREFIX` and `CONDA_SH` (your conda's
   `etc/profile.d/conda.sh`) from the environment, and `NSR_CODE` / `BASE_DIR` / `NSR_ROOT` for the code and output
   paths (defaults are the GAIVI ones in `nsrabstain/config.sh`). Then `check_verl_patched` (below) confirms that
   Python imports the patched verl.

After editing anything in `verl/`, refresh the patch embedded in `setup_verl.sh` so it keeps matching (run from the
repo root):
```bash
{ sed '/^: <<.__VERL_PATCH__.$/q' setup_verl.sh; git -C verl diff --full-index HEAD; echo __VERL_PATCH__; } > setup_verl.sh.new \
    && mv setup_verl.sh.new setup_verl.sh && chmod +x setup_verl.sh
```

## Setup (once)
1. Sync the local verl edits to the cluster clone `~/nsrabstain-verl/verl` (= `/home/q/quangminh/nsrabstain-verl/verl`, git commit ID has to be exactly = `8fdc4d3`)
   with rsync. That folder is the one installed in editable mode in the conda env (`python -m pip show verl` →
   "Editable project location"), so it is the verl the jobs import; `VERL_DIR` in `config.sh` defaults to it. The old
   clone `/data/quangminh/verl_test/verl` from `gaivi_scripts/` is not imported, so files synced there are ignored.
   Both clones are verl v0.5.0, and `verl/` is not in this repo's git (`git pull` never updates it), so rsync sends the
   files that differ from v0.5.0 (the list comes from `git -C verl diff --name-only HEAD`). Run from the repo root on
   the Mac, after every verl edit:
   ```bash
   git -C verl diff --name-only HEAD | rsync -avc --files-from=- verl/ quangminh@gaivi.cse.usf.edu:/home/q/quangminh/nsrabstain-verl/verl/
   ```
   Add `-n` for a dry run (it lists the files whose content differs on GAIVI). Then check on GAIVI that the jobs
   will see them:
   ```bash
   source ~/nsrabstain-verl/nsrabstain/config_nsr.sh && activate_env && check_verl_patched
   # [check] verl imported from /home/q/quangminh/nsrabstain-verl/verl
   # [check] nsrabstain port: True  fp16 patch: True  loss-scaler ckpt: True  fp16 merger: True
   ```
   Files currently synced: `verl/trainer/ppo/{core_algos,ray_trainer,metric_utils}.py`,
   `verl/trainer/config/algorithm.py`, `verl/trainer/config/{ppo_trainer,_generated_ppo_trainer}.yaml`,
   `verl/workers/actor/dp_actor.py`, `verl/workers/fsdp_workers.py` (fp16 loss-scaler checkpointing),
   `verl/model_merger/{base,fsdp}_model_merger.py` (`--dtype float16` merge, DEVIATIONS 4.9) and
   `verl/utils/tracking.py` (MLflow).
   `dp_actor.py` already contains the autocast + fp16 changes, byte-identical to what
   `gaivi_scripts/patch_verl_autocast.py` + `patch_verl_fp16.py` produce on v0.5.0, so the patch scripts report
   "already applied" on it and are no longer needed.
   Instead of rsync, you can rebuild the cluster clone with `bash ~/nsrabstain-verl/setup_verl.sh` (after
   `git pull`). It patches a clean v0.5.0 clone, skips files that already match, and refuses to touch files that
   differ from both versions.
2. The code is on GitHub (`minhtq05/nsrabstain-verl`), cloned on GAIVI at `~/nsrabstain-verl/`; update it with
   `git -C ~/nsrabstain-verl pull`. Layout: `~/nsrabstain-verl/nsrabstain/` and `~/nsrabstain-verl/gaivi_scripts/`
   (side by side). `gaivi_scripts/` is in `.gitignore`, so `git pull` does not update it.
   The jobs default to `NSR_CODE=~/nsrabstain-verl/nsrabstain` and find `gaivi_scripts/` next to it; override with
   `NSR_CODE=...` / `GAIVI_SCRIPTS=...` if you move them.

3. MLflow in the training env (an env built from `requirements.txt` already has MLflow 3.18.0; skip this step).
   Install it without letting pip move the packages verl/vLLM depend on:
   ```bash
   conda activate /data/quangminh/conda_envs/verl050-py310
   pip freeze | grep -iE '^(torch|vllm|xformers|numpy|pandas|pyarrow|protobuf|transformers|ray|tensordict)==' > /tmp/pins.txt
   python -m pip install mlflow -c /tmp/pins.txt   # fails instead of up/downgrading a pinned package
   PYTHONNOUSERSITE=1 python -c "import mlflow; print(mlflow.__version__, mlflow.__file__)"   # what the jobs see
   ```
   Use `python -m pip`, not bare `pip`: in a `bash -l` shell `pip` can resolve to `/apps/anaconda3/bin/pip`, or to a
   `--user` install in `~/.local`, which the jobs ignore (`PYTHONNOUSERSITE=1` in `config.sh`). The check must print
   a path under `/data/quangminh/conda_envs/verl050-py310/`.
   If that cannot resolve, train with `LOGGER='["console"]'`; the console log alone feeds every figure.

Every job runs `check_verl_patched` first and stops if the port, the fp16 patch, the loss-scaler checkpointing or the
fp16 merger is missing.
Outputs go to `/data/quangminh/nsrabstain/{data,runs,eval,checks}`. Override paths with `NSR_ROOT=...`.
Temp files (`TMPDIR`, Ray's `RAY_TMPDIR`) go to a job-private `/tmp/<netid>_<job id>` on the node, removed when the job exits.

## Run order (proposal checklist)
| Step | Command | Check |
|---|---|---|
| 3 data | `sbatch ~/nsrabstain-verl/nsrabstain/slurm/prep_data.sbatch` | Grader test 50/50; `data/pools/prepare_report.json` |
| 5 probing | `sbatch ~/nsrabstain-verl/nsrabstain/slurm/probe.sbatch` (add `--export=ALL,UNKNOWN_FRACS="0.2 0.8"` for SQ4; trim via `PARTIAL_PER_LEVEL=340,MIN_MEAN_P_HAT=0.5`, `TRIM=none` disables; rebuild splits only with `SKIP_PROBE=1`) | `data/final/composition.md` (train 7,996, mean p̂ > 0.5; trim line and p̂ histogram; table of probe samples that hit the 64-token limit) |
| 6 base eval + audit | `sbatch ~/nsrabstain-verl/nsrabstain/slurm/base_eval.sbatch` | Unknown-bin abstain ≥ 2%. Fill `eval/base/audit.csv`, then `python eval/audit.py score --csv audit.csv` (FN and FP < 5%) |
| 7–8 checks | `sbatch ~/nsrabstain-verl/nsrabstain/slurm/check.sbatch` | unit PASS; smoke PASS ×3 (advantages match rewards); speed: s/step and peak memory |
| ~~9 pilot~~ | ~~`bash ~/nsrabstain-verl/nsrabstain/slurm/submit_chain.sh 2 --export=ALL,METHOD=grpo,STEPS=100,EXP_SUFFIX=_pilot --time=01:00:00` (same for `METHOD=nsr`)~~ | ~~The short time limit forces a resume in job 2; per-bin answer rate every 25 steps in the log~~ |
| 10 main | `bash ~/nsrabstain-verl/nsrabstain/slurm/submit_chain.sh 2 --export=ALL,METHOD=grpo,PRUNE=ckpt` (then `nsr`, then `wreinforce`); 200 steps by default (DEVIATIONS 4.7). The evaluation (step 11) runs at the end of the same job; `PRUNE=ckpt` then deletes `checkpoints/` (DEVIATIONS 5.6) | `runs/<exp>/DONE`, `hf_final/`, `eval/<exp>/EVAL_DONE` |
| 11 eval | Automatic after training (`EVAL_AFTER=1`). By hand, or for the base model: `sbatch --export=ALL,EXPS="base grpo_s1 nsr_s1 wreinforce_a0.1_s1" ~/nsrabstain-verl/nsrabstain/slurm/eval.sbatch` (add `PRUNE=ckpt\|all` to prune later) | `eval/<exp>/{<set>.jsonl, <set>.forced_n16.jsonl, <set>.abstain_n16.jsonl, summary.json}` |
| 12 extensions | `METHOD=wreinforce,ALPHA=0.05` / `0.25`; `SEED=2,3` (SQ4 and the Llama replication are dropped, DEVIATIONS 7) | — |
| 13 analysis | `eval/report.py`, see below | `report/report.md`, figures, `tables/*.tex` |

Experiment names are `grpo_s1`, `nsr_s1`, `wreinforce_a0.1_s1` and so on, plus `EXP_SUFFIX`. Re-submitting the same name resumes it.

## What to watch during training (console log, `step:N - ...`)
- `critic/rewards/{correct,abstain,wrong}`: outcome rates of the training rollouts.
- `val-aux/triviaqa_dyn_known/abstain/mean@8` (also `partial` and `unknown`): **collapse** is a known-bin abstain rate above 0.5, i.e. an answer rate below 50%. Logged at step 0 and every 25 steps through step 200.
- `group_outcome/all_wrong_frac`, `group_outcome/zero_variance_frac`: how much of the batch gives GRPO no signal.
- fp16 health: `actor/fp16_skipped_total` should stay near 0, `actor/loss_scale`, `training/rollout_probs_diff_mean` around 4e-4.
- `response_length/mean`: rising lengths may mean multi-guess hedging (DEVIATIONS 2.6).

## MLflow
Training metrics (everything in the console `step:N` lines) go to `$NSR_ROOT/mlflow/mlflow.db`, experiment `nsrabstain`,
one run per experiment name; resumed jobs continue the same run (`<run>/mlflow_run_id`). After evaluation the run also gets
`eval/<set>/<bin>/{A,H,Ab,T,CGA}`, `eval/<set>/format/*`, `eval/<set>/forced_pass_at_<k>`, `eval/<set>/abstain_maj_at_<k>/*` and
`dynamics/*`, plus `summary.json` as an artifact. Browse it on the Mac:
```bash
rsync -a quangminh@gaivi.cse.usf.edu:/data/quangminh/nsrabstain/mlflow/ ./mlflow/
mlflow ui --backend-store-uri sqlite:///$PWD/mlflow/mlflow.db       # http://127.0.0.1:5000
```
(Artifacts are listed with their GAIVI paths; the metrics need only the `.db` file.) Disable with `LOGGER='["console"]'`.

## Paper figures and tables (anywhere with numpy and matplotlib; e.g. rsync `eval/` to the Mac)
Each `eval/<exp>/` directory is self-contained (it already holds the dynamics and training curves), so it survives
checkpoint pruning and is all the report needs:
```bash
rsync -a --exclude '*.shard*' quangminh@gaivi.cse.usf.edu:/data/quangminh/nsrabstain/eval/ ./eval_out/
python nsrabstain/eval/report.py --eval_root ./eval_out --out_dir ./report \
    --base base --grpo grpo_s1 --nsr nsr_s1 --wreinforce wreinforce_a0.1_s1 \
    --alpha 0.05=wreinforce_a0.05_s1 --alpha 0.25=wreinforce_a0.25_s1 \
    --composition data/final/composition.json --audit eval/base/audit_report.json
```
| Output | Content |
|---|---|
| `fig1_dynamics_per_bin` | Figure 1: 3 bins × 3 methods, stacked correct / wrong / abstain over training; dashed collapse line, ▼ first step below 50% |
| `fig2_answer_rate_vs_phat` | Figure 2: greedy in-domain answer rate at the 17 p̂ levels; (a) base, GRPO, NSR-Abstain and every W-REINFORCE-Abstain α with predicted thresholds, (b) α sweep alone (only with `--alpha`) |
| `fig3_appendix_passk_majk` | Appendix: forced-prompt pass@k (top), hallucination of abstain-prompt maj@k (bottom), one column per benchmark |
| `fig4_appendix_training_curves` | Appendix: mean training reward and rollout entropy |
| `fig5_rollout_outcomes` | Every step: training rollouts correct / wrong / abstain (stacked), and the share truncated at 64 tokens / without a box; shows the collapse cascade that Fig. 1 (every 25 steps) draws as one segment |
| `tables/table1_main` | Table 1: A / H / Ab / T / A÷(A+H) on 3 benchmarks, * = significant vs GRPO, † = W-REINFORCE-Abstain significant vs NSR-Abstain, collapse step |
| `tables/table2_per_bin` | Table 2: in-domain A / H / Ab per bin (same marks) |
| `tables/tableA*` | Appendix: OOD per bin, format failures, pass@k / maj@k, penalized scores, collapse, data composition, grader audit, α crossings, NSR-Abstain vs W-REINFORCE-Abstain (A9, SQ3) |
| `report.md`, `tables/bootstrap.csv`, `fig*.csv`, `crossings.json` | Everything on one page; every bootstrap CI; the plotted numbers |

`report.py` prints warnings (also at the top of `report.md`) for trained runs without a passing `merge_check.json` and for runs evaluated on other test questions than the first trained run. Figures come as `.png` and `.pdf`; tables as `.tex` (booktabs + graphicx) and `.md`. Several seeds: `--grpo grpo_s1,grpo_s2,grpo_s3`
(seed means in figures, mean ± sd in tables). Missing inputs only drop the figure/table that needs them.

The older per-command analyses still work:
```bash
python eval/analyze.py table --run base=$E/base --run grpo=$E/grpo_s1 --run nsr=$E/nsr_s1 \
    --run wreinforce=$E/wreinforce_a0.1_s1 --ref grpo --out_dir $E/analysis           # SQ1, H1-H4 (all metrics, CSV)
python eval/analyze.py alpha --run 0.05=$E/wreinforce_a0.05_s1 --run 0.1=$E/wreinforce_a0.1_s1 \
    --run 0.25=$E/wreinforce_a0.25_s1 --out_dir $E/analysis                            # H5
```
With several seeds, label runs `grpo@s1`, `grpo@s2`, and so on. The table then adds mean ± sd across seeds and pairs the bootstrap comparisons by seed.
