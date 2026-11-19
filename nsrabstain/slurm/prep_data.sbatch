#!/bin/bash -l
# ---------------------------------------------------------------------------
# Checklist step 3: download datasets + models, write the question pools, run the grader unit test.
# CPU only (needs internet; compute nodes have it).
#
#   sbatch ~/nsrabstain-verl/nsrabstain/slurm/prep_data.sbatch
#   options (--export=ALL,...): N_TRAIN=32000 N_DEV=5000 N_NQ=2000 N_POPQA=2000 MAX_PROMPT_TOKENS=350
#                               MAX_ALIAS_WORDS=3 DATA_SEED=0
# ---------------------------------------------------------------------------
#SBATCH -J nsr-prep
#SBATCH -p ClsGenAI
#SBATCH -w GPU42
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err

set -eo pipefail
NSR_CODE="${NSR_CODE:-$HOME/nsrabstain-verl/nsrabstain}"
export NSR_CODE

if [ ! -f "$NSR_CODE/config_nsr.sh" ]; then
    echo "ERROR: config_nsr.sh not found" >&2
    exit 1
fi

source "$NSR_CODE/config_nsr.sh"
activate_env
setup_job_tmp

which python
python --version

banner "grader unit test (50 cases)"
python "$NSR_CODE/tests/test_grader.py" | tail -n 1

banner "models"
for pair in "$MODEL_ID|$MODEL_DIR" "$MODEL_05B_ID|$MODEL_05B_DIR"; do
    id="${pair%%|*}"; dir="${pair##*|}"
    if [ -f "$dir/config.json" ]; then echo "present: $dir"; continue; fi
    python - <<EOF
from huggingface_hub import snapshot_download
print("downloaded to", snapshot_download(repo_id="$id", local_dir="$dir"))
EOF
done

banner "question pools"
python "$NSR_CODE/data/prepare_data.py" \
    --out_dir "$NSR_DATA" \
    --tokenizer "$MODEL_DIR" \
    --seed "${DATA_SEED:-0}" \
    --n_train "${N_TRAIN:-32000}" \
    --n_dev "${N_DEV:-5000}" \
    --n_nq "${N_NQ:-2000}" \
    --n_popqa "${N_POPQA:-2000}" \
    --max_prompt_tokens "${MAX_PROMPT_TOKENS:-350}" \
    --max_alias_words "${MAX_ALIAS_WORDS:-3}"

ls -la "$NSR_DATA/pools"
echo "next: sbatch $NSR_CODE/slurm/probe.sbatch"
