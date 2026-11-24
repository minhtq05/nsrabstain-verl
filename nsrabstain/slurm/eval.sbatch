#!/bin/bash -l
# ---------------------------------------------------------------------------
# Checklist step 11: evaluation of finished runs (eval/run_eval.sh): greedy on the in-domain and OOD test sets,
# plus 16 samples at T=1.0 with the forced and the abstain prompt (pass@k / maj@k), per-run summary.json logged
# to MLflow, and optional checkpoint pruning. train.sh already does this after training (EVAL_AFTER=1); use this
# job to (re-)evaluate runs, the base model ("base") or to prune later.
# The 8-sample dynamics evaluation happens inside training (every 25 steps -> <run>/val_generations).
#
#   sbatch --export=ALL,EXPS="base grpo_s1 nsr_s1 wreinforce_a0.1_s1" ~/nsrabstain-verl/nsrabstain/slurm/eval.sbatch
#   sbatch --export=ALL,EXPS="grpo_s1",PRUNE=ckpt ...      # delete checkpoints/ once the eval is complete
#   SAMPLED=0 (greedy only), N_SAMPLES=16, FORCE=1 (regenerate), SETS="test_triviaqa ..."
# Outputs: $NSR_EVAL/<exp>/   Then the paper figures/tables (anywhere with numpy + matplotlib):
#   python eval/report.py --eval_root $NSR_EVAL --out_dir $NSR_REPORT --base base --grpo grpo_s1 --nsr nsr_s1 \
#       --wreinforce wreinforce_a0.1_s1 [--alpha 0.05=wreinforce_a0.05_s1 --alpha 0.25=wreinforce_a0.25_s1]
# ---------------------------------------------------------------------------
#SBATCH -J nsr-eval
#SBATCH -p ClsGenAI
#SBATCH -w GPU42
#SBATCH --gpus=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err

set -eo pipefail
NSR_CODE="${NSR_CODE:-$HOME/nsrabstain-verl/nsrabstain}"
source "$NSR_CODE/config_nsr.sh"
activate_env
setup_job_tmp

EXPS="${EXPS:?set EXPS=\"base grpo_s1 nsr_s1 ...\" (experiment names under $NSR_RUNS, or base)}"
rc=0
for exp in $EXPS; do
    banner "evaluate $exp (PRUNE=${PRUNE:-none})"
    bash "$NSR_CODE/eval/run_eval.sh" "$exp" || { echo "ERROR: evaluation of $exp failed"; rc=1; }
done
exit $rc
