#!/bin/bash
# Queue N dependent copies of a training job (afterany), so a run longer than the SLURM time limit resumes
# automatically from its latest checkpoint. Jobs after completion exit at once (DONE marker).
#
#   bash ~/nsrabstain-verl/nsrabstain/slurm/submit_chain.sh 3 --export=ALL,METHOD=nsr
#   bash ~/nsrabstain-verl/nsrabstain/slurm/submit_chain.sh 2 --export=ALL,METHOD=grpo,STEPS=100,EXP_SUFFIX=_pilot --time=01:00:00
set -euo pipefail
N="${1:?usage: submit_chain.sh N [sbatch args...]}"; shift
SBATCH_FILE="${SBATCH_FILE:-$(cd "$(dirname "$0")" && pwd)/train.sbatch}"
dep=""
for ((i = 1; i <= N; i++)); do
    jid=$(sbatch --parsable ${dep:+--dependency=afterany:$dep} "$@" "$SBATCH_FILE")
    echo "job $i/$N: $jid ${dep:+(after $dep)}"
    dep=$jid
done
