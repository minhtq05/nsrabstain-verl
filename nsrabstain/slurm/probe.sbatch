#!/bin/bash -l
# ---------------------------------------------------------------------------
# Checklist step 5: knowledge probing + final splits.
# 16 forced-prompt answers per question at T=1.0 with the base model (vLLM, one process per GPU),
# p_hat -> bins, then data/build_splits.py writes $NSR_FINAL/*.parquet and composition.md.
#
#   sbatch ~/nsrabstain-verl/nsrabstain/slurm/probe.sbatch
#   options: POOLS="train_pool dev_pool nq_open popqa"  SKIP_PROBE=1 (only rebuild splits)
#            UNKNOWN_FRACS="0.2 0.8" (SQ4 training mixtures)  SPLIT_SEED=0  PROBE_SEED=0
#            TRIM=flat PARTIAL_PER_LEVEL=340 MIN_MEAN_P_HAT=0.5 (keep all known, 340 random partial questions per
#            p_hat level, and the most random unknown questions with train mean p_hat > 0.5: 32k probed -> ~8k;
#            TRIM=none keeps the full pool; DEVIATIONS 3.10)
#            MAX_TOKENS=64 (generation limit, = training max_response_length; build_splits.py reports how many
#            probe samples hit it in composition.md)
#            N_DYNAMICS=500 (size of the equal-per-bin dynamics set drawn from the dev pool after the
#            2,000 test questions; lower it if a bin runs short)
# ---------------------------------------------------------------------------
#SBATCH -J nsr-probe
#SBATCH -p ClsGenAI
#SBATCH -w GPU42
#SBATCH --gpus=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err

set -eo pipefail
NSR_CODE="${NSR_CODE:-$HOME/nsrabstain-verl/nsrabstain}"
source "$NSR_CODE/config_nsr.sh"
activate_env
setup_job_tmp

PROBE_DIR="$NSR_DATA/probe"
mkdir -p "$PROBE_DIR"
if [ "${SKIP_PROBE:-0}" != "1" ]; then
    for pool in ${POOLS:-train_pool dev_pool nq_open popqa}; do
        banner "probe $pool (forced prompt, n=16, T=1.0, max_tokens=${MAX_TOKENS:-64})"
        run_sharded "$PROBE_DIR/$pool.jsonl" \
            --model "$MODEL_DIR" --data "$NSR_DATA/pools/$pool.parquet" \
            --prompt forced --n 16 --temperature 1.0 --max_tokens "${MAX_TOKENS:-64}" --seed "${PROBE_SEED:-0}"
    done
fi

banner "build final splits"
# shellcheck disable=SC2086
python "$NSR_CODE/data/build_splits.py" \
    --pools_dir "$NSR_DATA/pools" --probe_dir "$PROBE_DIR" --out_dir "$NSR_FINAL" \
    --seed "${SPLIT_SEED:-0}" --n_dynamics "${N_DYNAMICS:-500}" ${UNKNOWN_FRACS:+--unknown_fracs $UNKNOWN_FRACS} \
    --trim "${TRIM:-flat}" --partial_per_level "${PARTIAL_PER_LEVEL:-340}" --min_mean_p_hat "${MIN_MEAN_P_HAT:-0.5}"

echo "next: sbatch $NSR_CODE/slurm/base_eval.sbatch"
