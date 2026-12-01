# Shared settings for the GAIVI verl/vLLM test scripts.
# This file is SOURCED by the other scripts -- do not run it directly.
# Any variable can be overridden from the environment, e.g.
#   sbatch --export=ALL,STEPS=5 run_test.sbatch

# ---------------------------------------------------------------- paths
export NETID="${NETID:-quangminh}"
export BASE_DIR="${BASE_DIR:-/data/${NETID}}"
export PROJECT_DIR="${PROJECT_DIR:-${BASE_DIR}/verl_test}"
export CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-${BASE_DIR}/conda_envs/verl050-py310}"
export CONDA_SH="${CONDA_SH:-/apps/anaconda3/etc/profile.d/conda.sh}"

export VERL_TAG="${VERL_TAG:-v0.5.0}"
# The verl v0.5.0 clone that is pip-installed in editable mode (`python -m pip show verl` -> "Editable project
# location"): the verl/ folder next to nsrabstain/ in the repo clone, i.e. ~/nsrabstain-verl/verl on GAIVI. It is not
# tracked by git; the edited files reach it by rsync (README, Setup step 1). check_verl_patched (config_nsr.sh) stops a
# job when Python imports verl from anywhere else.
export VERL_DIR="${VERL_DIR:-$(dirname "${NSR_CODE:-$HOME/nsrabstain-verl/nsrabstain}")/verl}"

export MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-1.5B-Instruct}"
export MODEL_DIR="${MODEL_DIR:-${BASE_DIR}/models/Qwen2.5-1.5B-Instruct}"
export DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data/gsm8k}"

# ------------------------------------------------- caches -> /data
# /home has a 100 GB quota; keep large caches on /data (none of it is backed up).
export HF_HOME="${HF_HOME:-${BASE_DIR}/hf_cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${BASE_DIR}/.cache}"   # vLLM, torch, etc.
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${BASE_DIR}/.cache/pip}"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-${BASE_DIR}/.conda_pkgs}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${BASE_DIR}/.cache/triton}"

# GAIVI docs warn that packages in ~/.local leak into every env -- ignore them.
export PYTHONNOUSERSITE=1

# ----------------------------------------- Titan RTX (Turing, sm_75)
# No native bf16 and no FlashAttention-2 on Turing:
#  * vLLM V1 needs compute capability >= 8.0 -> force the V0 engine.
#  * vLLM picks xformers on sm_75 anyway; pin it so logs are unambiguous.
#  * verl's actor forward uses a hardcoded bf16 autocast; our patch
#    (patch_verl_autocast.py) makes it read this variable instead.
export VLLM_USE_V1=0
export VLLM_ATTENTION_BACKEND=XFORMERS
export VERL_ACTOR_AUTOCAST_DTYPE="${VERL_ACTOR_AUTOCAST_DTYPE:-fp32}"   # fp32 | fp16 | bf16

# ------------------------------------------- SLURM GPU env vs. verl
# SLURM exports ROCR_VISIBLE_DEVICES (AMD's equivalent of CUDA_VISIBLE_DEVICES)
# alongside CUDA_VISIBLE_DEVICES, even on NVIDIA nodes. verl 0.5.0's
# Worker._setup_env_cuda_visible_devices then raises
#   "Please don't set ROCR_VISIBLE_DEVICES when HIP/CUDA_VISIBLE_DEVICES is set."
# in every Ray worker. Both vars are meaningless on NVIDIA GPUs, so drop them.
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES

export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE="${WANDB_MODE:-disabled}"

# ------------------------------------------------------------ helpers
activate_env() {
    if [ ! -f "$CONDA_SH" ]; then
        echo "ERROR: conda init script not found at $CONDA_SH" >&2
        echo "       Run 'which conda' on GAIVI and set CONDA_SH=<conda root>/etc/profile.d/conda.sh" >&2
        return 1
    fi
    # conda's activate scripts reference unset variables; don't run them under `set -u`.
    # shellcheck disable=SC1090
    source "$CONDA_SH"
    # sbatch inherits the submit shell's CONDA_* vars, and `bash -l` re-prepends the system
    # PATH (incl. /apps/anaconda3/bin). If CONDA_PREFIX already equals the target, conda only
    # "reactivates" and leaves PATH alone -> global python wins. Force a fresh activation.
    unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER
    export CONDA_SHLVL=0
    conda activate "$CONDA_ENV_PREFIX"
    hash -r

    if [ "$(command -v python)" != "$CONDA_ENV_PREFIX/bin/python" ]; then
        echo "ERROR: python is $(command -v python), expected $CONDA_ENV_PREFIX/bin/python" >&2
        echo "       PATH=$PATH" >&2
        return 1
    fi
    echo "conda env \"$CONDA_ENV_PREFIX\" activated ($(python --version 2>&1))"
}

banner() {
    echo
    echo "=================================================================="
    echo "== $*"
    echo "== $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=================================================================="
}
