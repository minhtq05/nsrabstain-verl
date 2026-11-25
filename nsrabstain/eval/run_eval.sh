#!/bin/bash
# ---------------------------------------------------------------------------
# Evaluate one finished experiment (or the base model), summarize it, and optionally prune its checkpoints.
# Called by train/train.sh after training (EVAL_AFTER=1), by slurm/eval.sbatch and by slurm/base_eval.sbatch.
# Needs the conda env active and the GPUs of the calling job.
#
#   bash eval/run_eval.sh <exp_name>      model = $NSR_RUNS/<exp>/hf_final
#   bash eval/run_eval.sh base            model = $MODEL_DIR (base model; nothing to prune)
#
# Outputs in $NSR_EVAL/<exp>/ (self-contained: eval/report.py needs only these directories):
#   <set>.jsonl                 greedy, abstain prompt (headline metrics, Tables 1-2, Fig. 2)
#   <set>.forced_n<N>.jsonl     N samples at T=1.0, forced-answer prompt (pass@k, Fig. 3 top)    [SAMPLED=1]
#   <set>.abstain_n<N>.jsonl    N samples at T=1.0, abstain prompt (maj@k, Fig. 3 bottom)         [SAMPLED=1]
#   dynamics.csv, collapse.json from <run>/val_generations; train_metrics.csv from <run>/logs (Fig. 1, Fig. 4)
#   dynamics_check.jsonl, merge_check.json   hf_final on the dynamics set (T=1, n=8) vs the last in-training
#                               dynamics point; a mismatch stops before EVAL_DONE and pruning  [MERGE_CHECK=1]
#   summary.json                every number above, also logged to the run's MLflow run (eval/* metrics)
#   EVAL_DONE                   written once every output is complete
#
# Env: SETS (default: test_triviaqa nq_open popqa), SAMPLED (1), N_SAMPLES (16), EVAL_SEED (0), FORCE (0 = skip
#      existing outputs), MLFLOW_EVAL (1), RUN_DIR / MODEL (override the paths above),
#      PRUNE = none (default) | ckpt (delete <run>/checkpoints) | all (also delete <run>/hf_final).
#      Pruning happens only when the run is DONE and every evaluation output exists with one line per question.
# ---------------------------------------------------------------------------
set -eo pipefail
EXP="${1:?usage: run_eval.sh <exp_name|base>}"
NSR_CODE="${NSR_CODE:-$HOME/nsrabstain-verl/nsrabstain}"
# shellcheck source=/dev/null
source "$NSR_CODE/config_nsr.sh"   # paths + run_sharded

SETS="${SETS:-test_triviaqa nq_open popqa}"
SAMPLED="${SAMPLED:-1}"
N_SAMPLES="${N_SAMPLES:-16}"
EVAL_SEED="${EVAL_SEED:-0}"
PRUNE="${PRUNE:-none}"
MLFLOW_EVAL="${MLFLOW_EVAL:-1}"
case "$PRUNE" in none|ckpt|all) ;; *) echo "ERROR: PRUNE must be none|ckpt|all, got '$PRUNE'"; exit 1 ;; esac

if [ "$EXP" = "base" ]; then
    RUN_DIR=""
    MODEL="${MODEL:-$MODEL_DIR}"
else
    RUN_DIR="${RUN_DIR:-$NSR_RUNS/$EXP}"
    MODEL="${MODEL:-$RUN_DIR/hf_final}"
fi
OUT="$NSR_EVAL/$EXP"
mkdir -p "$OUT"

need_model() {
    [ -f "$MODEL/config.json" ] || {
        echo "ERROR: $MODEL/config.json missing (run not finished / not merged, or hf_final already pruned)"; exit 1; }
}

n_rows() { python -c "import pyarrow.parquet as pq, sys; print(pq.ParquetFile(sys.argv[1]).metadata.num_rows)" "$1"; }

# gen <out.jsonl> --data <parquet> <generate.py args...>: skip outputs that already exist with one line per question
gen() {
    local out="$1"; shift
    if [ -f "$out" ] && [ "${FORCE:-0}" != "1" ]; then
        if [ "$(wc -l < "$out" | tr -d ' ')" = "$(n_rows "$2")" ]; then echo "exists: $out"; return 0; fi
        echo "incomplete, regenerating: $out"
    fi
    need_model
    banner "$EXP: $(basename "$out")"
    run_sharded "$out" --model "$MODEL" --seed "$EVAL_SEED" "$@"
}

EXPECTED=()
for s in $SETS; do
    data="$NSR_FINAL/$s.parquet"
    [ -f "$data" ] || { echo "ERROR: missing $data"; exit 1; }
    gen "$OUT/$s.jsonl" --data "$data" --prompt abstain --n 1 --temperature 0
    EXPECTED+=("$OUT/$s.jsonl=$data")
    if [ "$SAMPLED" = "1" ]; then
        gen "$OUT/$s.forced_n$N_SAMPLES.jsonl" --data "$data" --prompt forced --n "$N_SAMPLES" --temperature 1.0 \
            --keep_responses 0
        gen "$OUT/$s.abstain_n$N_SAMPLES.jsonl" --data "$data" --prompt abstain --n "$N_SAMPLES" --temperature 1.0 \
            --keep_responses 0
        EXPECTED+=("$OUT/$s.forced_n$N_SAMPLES.jsonl=$data" "$OUT/$s.abstain_n$N_SAMPLES.jsonl=$data")
    fi
done

# every output has one line per question of its parquet
python - "${EXPECTED[@]}" <<'EOF'
import os, sys
import pyarrow.parquet as pq
bad = []
for pair in sys.argv[1:]:
    out, data = pair.split("=", 1)
    want = pq.ParquetFile(data).metadata.num_rows
    got = sum(1 for _ in open(out)) if os.path.exists(out) else -1
    if got != want:
        bad.append(f"{out}: {got} lines, expected {want}")
print("[run_eval] outputs complete" if not bad else "[run_eval] INCOMPLETE:\n  " + "\n  ".join(bad))
sys.exit(1 if bad else 0)
EOF

MERGE_OK=1
if [ -n "$RUN_DIR" ]; then
    python "$NSR_CODE/eval/analyze.py" collect --run_dir "$RUN_DIR" --out_dir "$OUT" --label "$EXP"
    # Merge check (DEVIATIONS 4.9): hf_final sampled on the dynamics set with the in-training validation settings
    # must reproduce the last dynamics point. MERGE_CHECK=0 skips it (e.g. hf_final already pruned).
    if [ "${MERGE_CHECK:-1}" = "1" ]; then
        gen "$OUT/dynamics_check.jsonl" --data "$NSR_FINAL/dynamics.parquet" --prompt abstain --n "${VAL_N:-8}" \
            --temperature 1.0 --keep_responses 0
        python "$NSR_CODE/eval/check_merge.py" dynamics --samples "$OUT/dynamics_check.jsonl" \
            --dynamics "$OUT/dynamics.csv" --out "$OUT/merge_check.json" || MERGE_OK=0
    fi
    ID_FILE="$RUN_DIR/mlflow_run_id"
else
    ID_FILE="$OUT/mlflow_run_id"   # the base model gets its own MLflow run
fi
MLFLOW_ARGS=()
if [ "$MLFLOW_EVAL" = "1" ] && python -c "import mlflow" 2>/dev/null; then
    MLFLOW_ARGS=(--mlflow_run_id_file "$ID_FILE" --mlflow_run_name "$EXP")
fi
python "$NSR_CODE/eval/analyze.py" summary --eval_dir "$OUT" "${MLFLOW_ARGS[@]}"
if [ "$MERGE_OK" != "1" ]; then
    echo "ERROR: merge check failed ($OUT/merge_check.json): the evaluated hf_final is not the trained policy." \
         "Not writing EVAL_DONE and not pruning; re-merge from the checkpoint and re-run with FORCE=1."
    exit 1
fi
date > "$OUT/EVAL_DONE"
echo "[run_eval] $EXP evaluated -> $OUT"

# ------------------------------------------------------------------ pruning (storage)
if [ "$PRUNE" != "none" ] && [ -n "$RUN_DIR" ]; then
    if [ ! -f "$RUN_DIR/DONE" ]; then
        echo "[prune] $RUN_DIR/DONE missing: not pruning an unfinished run"
        exit 0
    fi
    targets=("${RUN_DIR:?}/checkpoints")
    [ "$PRUNE" = "all" ] && targets+=("${RUN_DIR:?}/hf_final")
    for t in "${targets[@]}"; do
        if [ -e "$t" ]; then
            echo "[prune] deleting $t ($(du -sh "$t" 2>/dev/null | cut -f1))"
            rm -rf "$t"
            echo "$(date '+%F %T') deleted $t" >> "$RUN_DIR/PRUNED"
        fi
    done
    df -h "$RUN_DIR" | tail -n 1
fi
