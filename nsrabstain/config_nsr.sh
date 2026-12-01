# nsrabstain settings. SOURCED by every slurm/*.sbatch -- do not run directly.
# Builds on gaivi_scripts/config.sh (paths, caches, Turing env vars, activate_env).
# Any variable can be overridden from the environment (sbatch --export=ALL,VAR=...).

NSR_CODE="${NSR_CODE:-$HOME/nsrabstain-verl/nsrabstain}"
export NSR_CODE

if [ ! -f "$NSR_CODE/config.sh" ]; then
    echo "ERROR: config.sh not found" >&2
    return 1
fi
# shellcheck source=/dev/null
source "$NSR_CODE/config.sh"

# ------------------------------------------------------------- project paths (all on /data)
export NSR_ROOT="${NSR_ROOT:-${BASE_DIR}/nsrabstain}"
export NSR_DATA="${NSR_DATA:-${NSR_ROOT}/data}"         # pools/, probe/, final/
export NSR_FINAL="${NSR_FINAL:-${NSR_DATA}/final}"      # train/test/dynamics/OOD parquets used by training+eval
export NSR_RUNS="${NSR_RUNS:-${NSR_ROOT}/runs}"         # one dir per experiment (fixed name -> resumable)
export NSR_EVAL="${NSR_EVAL:-${NSR_ROOT}/eval}"         # offline generations + analysis
export NSR_REPORT="${NSR_REPORT:-${NSR_ROOT}/report}"   # paper figures + tables (eval/report.py)

# MLflow tracking (train.sh LOGGER includes "mlflow" by default). One sqlite store for every run; browse with
#   mlflow ui --backend-store-uri "$MLFLOW_TRACKING_URI"   (or rsync $NSR_MLFLOW to the Mac first).
# verl/utils/tracking.py resumes a run across SLURM jobs through <run>/mlflow_run_id (VERL_MLFLOW_RUN_ID_FILE).
export NSR_MLFLOW="${NSR_MLFLOW:-${NSR_ROOT}/mlflow}"
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-sqlite:///${NSR_MLFLOW}/mlflow.db}"
export MLFLOW_ARTIFACT_LOCATION="${MLFLOW_ARTIFACT_LOCATION:-${NSR_MLFLOW}/artifacts}"
export MLFLOW_EXPERIMENT="${MLFLOW_EXPERIMENT:-nsrabstain}"   # = trainer.project_name
export MLFLOW_DISABLE_AGENT_HINT=1                             # newer MLflow prints an "agent hint" on import

# models: MODEL_DIR (Qwen2.5-1.5B-Instruct) comes from gaivi_scripts/config.sh
export MODEL_05B_ID="${MODEL_05B_ID:-Qwen/Qwen2.5-0.5B-Instruct}"
export MODEL_05B_DIR="${MODEL_05B_DIR:-${BASE_DIR}/models/Qwen2.5-0.5B-Instruct}"

export PYTHONPATH="${NSR_CODE}${PYTHONPATH:+:$PYTHONPATH}"

# ------------------------------------------------------------- helpers
# Job-private Ray / tmp dir on node-local disk (never `ray stop` on the shared node).
setup_job_tmp() {
    export TMPDIR="/tmp/${NETID}_${SLURM_JOB_ID:-$$}"
    export RAY_TMPDIR="$TMPDIR"
    mkdir -p "$TMPDIR"
    trap 'rm -rf "$TMPDIR"' EXIT
}

num_gpus() { python -c 'import torch; print(torch.cuda.device_count())'; }

# Abort unless Python imports verl from $VERL_DIR and that clone has the nsrabstain port, the fp16 patch, the
# loss-scaler checkpointing and the fp16 merger. Needs the conda env active (activate_env).
check_verl_patched() {
    python - <<'EOF' || { echo "ERROR: verl check failed (see above). Activate the env (activate_env) and rsync the edited verl files into $VERL_DIR (README, Setup step 1)" >&2; return 1; }
import inspect, os, sys
try:
    import verl
except ImportError as e:
    sys.exit(f"[check] cannot import verl with {sys.executable}: {e}")
imported = os.path.realpath(os.path.dirname(os.path.dirname(verl.__file__)))
expected = os.path.realpath(os.environ["VERL_DIR"])
print(f"[check] verl imported from {imported}")
if imported != expected:
    sys.exit(f"[check] expected VERL_DIR={expected}: the edited files would not be used "
             "(fix the editable install with `python -m pip install --no-deps -e $VERL_DIR`, or set VERL_DIR)")
from verl.trainer.ppo import core_algos
from verl.workers.actor import dp_actor
from verl.workers import fsdp_workers
from verl.model_merger import base_model_merger, fsdp_model_merger
ok = hasattr(core_algos, "compute_psr_nsr_outcome_advantage")
fp16 = "_optimizer_step_fp16" in inspect.getsource(dp_actor)
scaler_ckpt = "_save_fp16_loss_scaler" in inspect.getsource(fsdp_workers)
merger = "dtype" in base_model_merger.ModelMergerConfig.__dataclass_fields__ and \
    ".bfloat16()" not in inspect.getsource(fsdp_model_merger)
print(f"[check] nsrabstain port: {ok}  fp16 patch: {fp16}  loss-scaler ckpt: {scaler_ckpt}  fp16 merger: {merger}")
sys.exit(0 if ok and fp16 and scaler_ckpt and merger else 1)
EOF
}

# run_sharded <out.jsonl> <generate.py args...>: one vLLM process per GPU, then concatenate the shards.
run_sharded() {
    local out="$1"; shift
    local n; n=$(num_gpus)
    local pids=() rc=0 g
    for ((g = 0; g < n; g++)); do
        CUDA_VISIBLE_DEVICES=$g python "$NSR_CODE/eval/generate.py" "$@" --out "$out" --shard $g --num_shards "$n" \
            > "${out}.shard${g}.log" 2>&1 &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    if [ $rc -ne 0 ]; then
        echo "ERROR: a shard failed for $out -- see ${out}.shard*.log" >&2
        tail -n 20 "${out}".shard*.log >&2
        return 1
    fi
    cat $(for ((g = 0; g < n; g++)); do echo "${out}.shard${g}"; done) > "$out"
    rm -f $(for ((g = 0; g < n; g++)); do echo "${out}.shard${g}"; done)
    tail -n 1 "${out}.shard0.log"
    echo "[run_sharded] $(wc -l < "$out") questions -> $out"
}
