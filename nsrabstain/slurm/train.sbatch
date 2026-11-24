#!/bin/bash -l
# ---------------------------------------------------------------------------
# One training run (all 4 GPUs). Resumable: re-submitting the same METHOD/ALPHA/SEED/EXP_SUFFIX continues from
# the latest checkpoint; a finished run (DONE marker) exits immediately.
#
#   pilot (step 9):   sbatch --export=ALL,METHOD=grpo,STEPS=100,EXP_SUFFIX=_pilot ~/nsrabstain-verl/nsrabstain/slurm/train.sbatch
#                     sbatch --export=ALL,METHOD=nsr,STEPS=100,EXP_SUFFIX=_pilot  ~/nsrabstain-verl/nsrabstain/slurm/train.sbatch
#   main (step 10):   METHOD=grpo | nsr | wreinforce (ALPHA=0.1), STEPS=200 (default), SEED=1
#   extensions:       METHOD=wreinforce ALPHA=0.05|0.25 ; SEED=2|3 ;
#                     SQ4: METHOD=nsr TRAIN_FILE=$NSR_FINAL/train_unk20.parquet EXP_SUFFIX=_unk20
#                     Llama: MODEL=/data/.../Llama-3.2-3B-Instruct EXP_SUFFIX=_llama3b (may need offloading)
# Long runs: slurm/submit_chain.sh queues several dependent jobs so a time limit only pauses the run.
# All train.sh variables (LR, KL_COEF, TRAIN_BS, ...) can be passed the same way.
# ---------------------------------------------------------------------------
#SBATCH -J nsr-train
#SBATCH -p ClsGenAI
#SBATCH -w GPU42
#SBATCH --gpus=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err

set -eo pipefail
NSR_CODE="${NSR_CODE:-$HOME/nsrabstain-verl/nsrabstain}"
source "$NSR_CODE/config_nsr.sh"
activate_env
setup_job_tmp
check_verl_patched
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

bash "$NSR_CODE/train/train.sh"
