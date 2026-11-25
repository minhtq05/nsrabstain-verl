#!/bin/bash
# ---------------------------------------------------------------------------
# nsrabstain GRPO / NSR-Abstain / W-REINFORCE-Abstain training on GPU42 (4x Titan RTX, fp16).
# Derived from gaivi_scripts/03_verl_grpo_smoke.sh; called by slurm/train.sbatch (env already set up).
#
# The three methods share reward, data, loss and hyperparameters; only the advantage differs:
#   METHOD=grpo        algorithm.adv_estimator=grpo                         (TruthRL recipe)
#   METHOD=nsr         adv_estimator=psr_nsr advantage=negative            A = min(r, 0)
#   METHOD=wreinforce  adv_estimator=psr_nsr advantage=weighted  ALPHA     A = ALPHA*max(r, 0) + min(r, 0)
#   METHOD=psr         adv_estimator=psr_nsr advantage=positive            A = max(r, 0)   (not in the study)
#
# Every knob below is an env var (defaults = proposal "Training hyperparameters"). Extra Hydra overrides can be
# appended as arguments. The experiment directory is fixed by EXP_NAME, so a re-submitted job resumes from the
# latest checkpoint (trainer.resume_mode=auto).
#
# Metrics go to the console log and to MLflow (LOGGER; store = $MLFLOW_TRACKING_URI from config_nsr.sh). The MLflow
# run id is kept in <exp>/mlflow_run_id, so resumed jobs keep logging into the same MLflow run.
#
# After the final checkpoint is merged (DONE), EVAL_AFTER=1 (default) runs eval/run_eval.sh on this run in the same
# job: greedy + sampled evaluation, per-run summary (also logged to the MLflow run) and, with PRUNE=ckpt|all,
# deletion of the FSDP checkpoints (and hf_final) once every evaluation output is complete. A re-submitted job
# whose training is already DONE only (re-)runs the missing evaluation steps.
# ---------------------------------------------------------------------------
set -eo pipefail

METHOD="${METHOD:?set METHOD=grpo|nsr|wreinforce|psr}"
ALPHA="${ALPHA:-0.1}"
SEED="${SEED:-1}"
STEPS="${STEPS:-200}"           # DEVIATIONS 4.7 (proposal: 300)
MODEL="${MODEL:-$MODEL_DIR}"
TRAIN_FILE="${TRAIN_FILE:-$NSR_FINAL/train.parquet}"
VAL_FILE="${VAL_FILE:-$NSR_FINAL/dynamics.parquet}"

TRAIN_BS="${TRAIN_BS:-128}"          # prompts per step; x ROLLOUT_N completions
ROLLOUT_N="${ROLLOUT_N:-8}"
MINI_BS="${MINI_BS:-$TRAIN_BS}"      # = TRAIN_BS -> one optimizer step per 1,024 completions
LR="${LR:-1e-6}"
KL_COEF="${KL_COEF:-0.001}"
CLIP="${CLIP:-0.2}"
ENTROPY="${ENTROPY:-0}"
LOSS_AGG="${LOSS_AGG:-seq-mean-token-mean}"
TEMP="${TEMP:-1.0}"
MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-352}"   # 5-shot abstain prompt: <= 350 tokens after the prep filter
MAX_RESP_LEN="${MAX_RESP_LEN:-64}"      # one reasoning sentence + \boxed{answer}

SAVE_FREQ="${SAVE_FREQ:-25}"
TEST_FREQ="${TEST_FREQ:-25}"         # dynamics evaluation (VAL_N samples at T=1.0 per dynamics question)
VAL_N="${VAL_N:-8}"
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}"  # step-0 dynamics point (also re-run after every resume)
MAX_CKPT="${MAX_CKPT:-2}"            # ~18 GB per checkpoint with optimizer state; quota is 100 GB
DUMP_ROLLOUTS="${DUMP_ROLLOUTS:-1}"  # per-step training rollouts with reward, advantage, qid, bin
MERGE_FINAL="${MERGE_FINAL:-1}"      # merge the final checkpoint to HF format for eval/generate.py

MICRO_BS="${MICRO_BS:-16}"           # actor update micro-batch per GPU (sequences)
LOGP_MICRO_BS="${LOGP_MICRO_BS:-32}" # old/ref log-prob micro-batch per GPU
GPU_MEM="${GPU_MEM:-0.4}"
PRECISION="${PRECISION:-fp16}"
NGPUS="${NGPUS:-$(python -c 'import torch; print(torch.cuda.device_count())')}"
NCPUS="${SLURM_CPUS_PER_TASK:-8}"
LOGGER="${LOGGER:-[\"console\",\"mlflow\"]}"  # LOGGER='["console"]' turns MLflow off (WANDB_MODE is disabled in config.sh)
EVAL_AFTER="${EVAL_AFTER:-1}"        # evaluate the merged final model in this job (eval/run_eval.sh)
PRUNE="${PRUNE:-none}"               # after a complete evaluation: none | ckpt (delete checkpoints/) | all (+ hf_final/)

case "$METHOD" in
    grpo)       ADV=(algorithm.adv_estimator=grpo);                                          TAG=grpo ;;
    nsr)        ADV=(algorithm.adv_estimator=psr_nsr algorithm.advantage=negative);          TAG=nsr ;;
    wreinforce) ADV=(algorithm.adv_estimator=psr_nsr algorithm.advantage=weighted
                     algorithm.positive_advantage_weight=$ALPHA);                            TAG=wreinforce_a${ALPHA} ;;
    psr)        ADV=(algorithm.adv_estimator=psr_nsr algorithm.advantage=positive);          TAG=psr ;;
    *) echo "ERROR: METHOD must be grpo|nsr|wreinforce|psr, got '$METHOD'"; exit 1 ;;
esac
EXP_NAME="${EXP_NAME:-${TAG}_s${SEED}${EXP_SUFFIX:-}}"
EXP_DIR="${EXP_DIR:-$NSR_RUNS/$EXP_NAME}"
CKPT_DIR="$EXP_DIR/checkpoints"
mkdir -p "$EXP_DIR/logs"
LOG="$EXP_DIR/logs/train_${SLURM_JOB_ID:-manual}.log"
export VERL_MLFLOW_RUN_ID_FILE="$EXP_DIR/mlflow_run_id"

# Post-training evaluation (+ optional pruning) of a finished run; idempotent, so a later job can complete it.
post_train_eval() {
    if [ "$EVAL_AFTER" != "1" ]; then
        echo "[train] EVAL_AFTER=$EVAL_AFTER: skipping evaluation of $EXP_NAME" | tee -a "$LOG"
        return 0
    fi
    [ -f "$EXP_DIR/DONE" ] || return 0
    echo "[train] evaluating $EXP_NAME (PRUNE=$PRUNE)" | tee -a "$LOG"
    PRUNE="$PRUNE" RUN_DIR="$EXP_DIR" bash "$NSR_CODE/eval/run_eval.sh" "$EXP_NAME" 2>&1 | tee -a "$LOG"
    return "${PIPESTATUS[0]}"
}

if [ -f "$EXP_DIR/DONE" ]; then
    echo "[train] $EXP_NAME already finished ($EXP_DIR/DONE exists); no training."
    post_train_eval
    exit $?
fi

if [[ "$LOGGER" == *mlflow* ]]; then
    if ! mlflow_err=$(python -c "import mlflow" 2>&1); then
        echo "ERROR: LOGGER includes mlflow but 'import mlflow' fails in $(command -v python)" \
             "(PYTHONNOUSERSITE=${PYTHONNOUSERSITE:-unset}, so ~/.local is ignored):"
        echo "$mlflow_err" | tail -n 20
        echo "Install it into this env ($(command -v python) -m pip install mlflow -c pins.txt), or LOGGER='[\"console\"]'"
        exit 1
    fi
    case "$MLFLOW_TRACKING_URI" in sqlite:///*) mkdir -p "$(dirname "${MLFLOW_TRACKING_URI#sqlite:///}")" ;; esac
    echo "[train] MLflow: $MLFLOW_TRACKING_URI  experiment=${MLFLOW_EXPERIMENT:-nsrabstain}  run id file=$VERL_MLFLOW_RUN_ID_FILE"
fi

case "$PRECISION" in
    fp32) MP='{param_dtype:fp32,reduce_dtype:fp32,buffer_dtype:fp32}'
          export VERL_ACTOR_AUTOCAST_DTYPE=fp32 VERL_FP16_LOSS_SCALE=0 ;;
    fp16) MP='{param_dtype:fp16,reduce_dtype:fp32,buffer_dtype:fp32}'
          export VERL_ACTOR_AUTOCAST_DTYPE=fp16 VERL_FP16_LOSS_SCALE=1 VERL_FP32_LOGITS=1 ;;
    *) echo "ERROR: PRECISION must be fp32|fp16"; exit 1 ;;
esac

for f in "$TRAIN_FILE" "$VAL_FILE" "$MODEL/config.json" "$NSR_CODE/nsrqa/grader.py"; do
    [ -f "$f" ] || { echo "ERROR: missing $f"; exit 1; }
done
case "$NGPUS" in 1|2|4) ;; *) echo "ERROR: NGPUS=$NGPUS; batch geometry assumes 1, 2 or 4 GPUs"; exit 1 ;; esac
if (( (MINI_BS * ROLLOUT_N) % (NGPUS * MICRO_BS) != 0 )); then
    echo "ERROR: MINI_BS*ROLLOUT_N=$((MINI_BS * ROLLOUT_N)) must be divisible by NGPUS*MICRO_BS=$((NGPUS * MICRO_BS))"; exit 1
fi

N_TRAIN=$(python -c "import pyarrow.parquet as pq; print(pq.ParquetFile('$TRAIN_FILE').metadata.num_rows)")
EPOCHS=$(( (STEPS * TRAIN_BS + N_TRAIN - 1) / N_TRAIN ))   # enough epochs to reach STEPS; training stops at STEPS

ROLLOUT_DUMP=null
[ "$DUMP_ROLLOUTS" = "1" ] && ROLLOUT_DUMP="$EXP_DIR/rollouts"

{
echo "=================================================================="
echo "[train] $EXP_NAME  method=$METHOD alpha=$ALPHA seed=$SEED steps=$STEPS precision=$PRECISION gpus=$NGPUS"
echo "[train] model=$MODEL"
echo "[train] train=$TRAIN_FILE ($N_TRAIN q, $EPOCHS epochs max)  val=$VAL_FILE"
echo "[train] batch=${TRAIN_BS}x${ROLLOUT_N} mini=$MINI_BS lr=$LR kl=$KL_COEF clip=$CLIP loss_agg=$LOSS_AGG"
echo "[train] exp dir: $EXP_DIR   job: ${SLURM_JOB_ID:-manual}   $(date)"
echo "[train] advantage overrides: ${ADV[*]}"
} | tee -a "$LOG"

ARGS=(
    "${ADV[@]}" \
    algorithm.use_kl_in_reward=False \
    data.train_files="$TRAIN_FILE" \
    data.val_files="$VAL_FILE" \
    data.train_batch_size=$TRAIN_BS \
    data.max_prompt_length=$MAX_PROMPT_LEN \
    data.max_response_length=$MAX_RESP_LEN \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    +data.seed=$SEED \
    custom_reward_function.path="$NSR_CODE/nsrqa/grader.py" \
    custom_reward_function.name=compute_score \
    actor_rollout_ref.model.path="$MODEL" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_remove_padding=False \
    +actor_rollout_ref.model.override_config._attn_implementation=sdpa \
    actor_rollout_ref.actor.optim.lr=$LR \
    actor_rollout_ref.actor.ppo_mini_batch_size=$MINI_BS \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$MICRO_BS \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.clip_ratio=$CLIP \
    actor_rollout_ref.actor.loss_agg_mode=$LOSS_AGG \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=$KL_COEF \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=$ENTROPY \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    "+actor_rollout_ref.actor.fsdp_config.mixed_precision=$MP" \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$LOGP_MICRO_BS \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    +actor_rollout_ref.ref.fsdp_config.model_dtype=fp32 \
    "+actor_rollout_ref.ref.fsdp_config.mixed_precision=$MP" \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=sync \
    actor_rollout_ref.rollout.dtype=float16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_MEM \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.temperature=$TEMP \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.n=$ROLLOUT_N \
    +actor_rollout_ref.rollout.seed=$SEED \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$LOGP_MICRO_BS \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
    actor_rollout_ref.rollout.val_kwargs.n=$VAL_N \
    trainer.critic_warmup=0 \
    "trainer.logger=$LOGGER" \
    trainer.project_name="${MLFLOW_EXPERIMENT:-nsrabstain}" \
    trainer.experiment_name="$EXP_NAME" \
    trainer.n_gpus_per_node=$NGPUS \
    trainer.nnodes=1 \
    trainer.val_before_train=$VAL_BEFORE_TRAIN \
    trainer.test_freq=$TEST_FREQ \
    trainer.save_freq=$SAVE_FREQ \
    trainer.max_actor_ckpt_to_keep=$MAX_CKPT \
    trainer.resume_mode=auto \
    trainer.default_local_dir="$CKPT_DIR" \
    trainer.validation_data_dir="$EXP_DIR/val_generations" \
    trainer.rollout_data_dir="$ROLLOUT_DUMP" \
    trainer.log_val_generations=0 \
    trainer.total_epochs=$EPOCHS \
    trainer.total_training_steps=$STEPS \
    ray_init.num_cpus=$NCPUS \
    "$@"
)

if [ "${DRY_RUN:-0}" = "1" ]; then   # print the Hydra overrides (one per line) and stop
    printf '%s\n' "${ARGS[@]}"
    exit 0
fi

cd "$EXP_DIR"   # Hydra's outputs/ lands here
set +e
python -m verl.trainer.main_ppo "${ARGS[@]}" 2>&1 | tee -a "$LOG"
RC=${PIPESTATUS[0]}
set -e

# ------------------------------------------------------------------ verdict
echo "---- train verdict ($EXP_NAME) ----" | tee -a "$LOG"
LAST_STEP=$(grep -oE "step:[0-9]+ - " "$LOG" | tail -n 1 | grep -oE "[0-9]+" || echo 0)
echo "exit code $RC; last logged step ${LAST_STEP:-0} of $STEPS" | tee -a "$LOG"
if grep -qE "(pg_loss|kl_loss|score/mean):(nan|inf|-inf)( |$)" "$LOG"; then
    echo "[WARN] non-finite loss / score in the log" | tee -a "$LOG"
fi
if [ "$PRECISION" = "fp16" ]; then
    N_SKIP=$(grep -c "\[GAIVI fp16\] overflow" "$LOG" || true)
    echo "fp16 overflow-skipped optimizer steps in this job: $N_SKIP" | tee -a "$LOG"
fi
[ "$RC" -eq 0 ] || exit "$RC"

FINAL="$CKPT_DIR/global_step_${STEPS}/actor"
if [ -d "$FINAL" ]; then
    if [ "$MERGE_FINAL" = "1" ] && [ ! -f "$EXP_DIR/hf_final/config.json" ]; then
        # fp16 merge = exactly the weights vLLM sampled from during training (fp32 master -> fp16); the upstream
        # bf16 default rounds away most lr-1e-6 updates (DEVIATIONS 4.9). fp32 runs keep fp32.
        MERGE_DTYPE=float16; [ "$PRECISION" = "fp32" ] && MERGE_DTYPE=float32
        echo "[train] merging $FINAL -> $EXP_DIR/hf_final (dtype $MERGE_DTYPE)" | tee -a "$LOG"
        set +e
        python -m verl.model_merger merge --backend fsdp --dtype "$MERGE_DTYPE" \
            --local_dir "$FINAL" --target_dir "$EXP_DIR/hf_final" 2>&1 | tee -a "$LOG"
        MRC=${PIPESTATUS[0]}
        set -e
        if [ "$MRC" -ne 0 ] || [ ! -f "$EXP_DIR/hf_final/config.json" ]; then
            echo "ERROR: merge failed (exit $MRC); not marking $EXP_NAME DONE" | tee -a "$LOG"
            rm -rf "$EXP_DIR/hf_final"
            exit 1
        fi
    fi
    date > "$EXP_DIR/DONE"
    echo "[train] $EXP_NAME finished. HF model: $EXP_DIR/hf_final" | tee -a "$LOG"
    post_train_eval
    exit $?
else
    echo "[train] $FINAL not found yet (job ended before step $STEPS?) -- resubmit to resume." | tee -a "$LOG"
fi
