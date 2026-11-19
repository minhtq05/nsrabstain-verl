#!/bin/bash -l
# ---------------------------------------------------------------------------
# Checklist step 11: greedy evaluation (abstain prompt) of finished runs on the in-domain and OOD test sets.
# The 8-sample dynamics evaluation already happens inside training (every 25 steps -> <run>/val_generations).
#
#   sbatch --export=ALL,EXPS="grpo_s1 nsr_s1 wreinforce_a0.1_s1" ~/nsrabstain-verl/nsrabstain/slurm/eval.sbatch
# Outputs: $NSR_EVAL/<exp>/{test_triviaqa,nq_open,popqa}.jsonl
# Then (anywhere with numpy, e.g. the Mac after rsync):
#   python eval/analyze.py table --run base=$NSR_EVAL/base --run grpo=$NSR_EVAL/grpo_s1 \
#       --run nsr=$NSR_EVAL/nsr_s1 --run wreinforce=$NSR_EVAL/wreinforce_a0.1_s1 --ref grpo --out_dir $NSR_EVAL/analysis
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

EXPS="${EXPS:?set EXPS=\"grpo_s1 nsr_s1 ...\" (experiment names under $NSR_RUNS)}"
SETS="${SETS:-test_triviaqa nq_open popqa}"
for exp in $EXPS; do
    model="$NSR_RUNS/$exp/hf_final"
    [ -f "$model/config.json" ] || { echo "ERROR: $model missing (run not finished / not merged)"; exit 1; }
    for s in $SETS; do
        out="$NSR_EVAL/$exp/$s.jsonl"
        if [ -f "$out" ] && [ "${FORCE:-0}" != "1" ]; then echo "exists: $out"; continue; fi
        banner "$exp: greedy on $s"
        mkdir -p "$NSR_EVAL/$exp"
        run_sharded "$out" --model "$model" --data "$NSR_FINAL/$s.parquet" --prompt abstain --n 1 --temperature 0
    done
done
