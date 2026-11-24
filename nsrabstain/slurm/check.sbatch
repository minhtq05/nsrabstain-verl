#!/bin/bash -l
# ---------------------------------------------------------------------------
# Pre-flight checks before the pilot (checklist steps 7 and 8).
#   unit   tests/test_grader.py + tests/test_advantage.py (fake batch, patched verl)
#   smoke  3 real steps of GRPO, NSR-Abstain, W-REINFORCE-Abstain on Qwen2.5-0.5B-Instruct (16 prompts x 8),
#          then tests/check_rollout_dump.py compares logged advantages with logged rewards
#   speed  5 steps of the full configuration (Qwen2.5-1.5B, 128 x 8, fp16) for time/step and peak memory
#
#   sbatch ~/nsrabstain-verl/nsrabstain/slurm/check.sbatch                       # all stages
#   sbatch --export=ALL,STAGES="speed" ~/nsrabstain-verl/nsrabstain/slurm/check.sbatch
# Runs go to $NSR_ROOT/checks/<name> and are deleted first, so each check starts fresh.
# ---------------------------------------------------------------------------
#SBATCH -J nsr-check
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
check_verl_patched

STAGES="${STAGES:-unit smoke speed}"
CHECKS="$NSR_ROOT/checks"
mkdir -p "$CHECKS"
declare -A RESULT

if [[ " $STAGES " == *" unit "* ]]; then
    banner "unit tests"
    python "$NSR_CODE/tests/test_grader.py" | tail -n 1 && python "$NSR_CODE/tests/test_advantage.py" \
        && RESULT[unit]=PASS || RESULT[unit]=FAIL
fi

if [[ " $STAGES " == *" smoke "* ]]; then
    for m in grpo nsr wreinforce; do
        banner "smoke: $m on Qwen2.5-0.5B-Instruct, 3 steps"
        name="smoke05b_$m"
        rm -rf "${CHECKS:?}/$name"
        if METHOD=$m ALPHA=0.1 MODEL="$MODEL_05B_DIR" STEPS=3 TRAIN_BS=16 TEST_FREQ=3 SAVE_FREQ=-1 MERGE_FINAL=0 \
           LOGGER='["console"]' EVAL_AFTER=0 EXP_NAME=$name EXP_DIR="$CHECKS/$name" bash "$NSR_CODE/train/train.sh" > "$CHECKS/$name.out" 2>&1 \
           && python "$NSR_CODE/tests/check_rollout_dump.py" --run_dir "$CHECKS/$name" --method $m --alpha 0.1; then
            RESULT[smoke_$m]=PASS
        else
            RESULT[smoke_$m]=FAIL; tail -n 30 "$CHECKS/$name.out"
        fi
        grep -hE "step:3 - " "$CHECKS/$name/logs/"*.log | tr ' ' '\n' \
            | grep -E "^(critic/score/mean|critic/rewards/(correct|abstain|wrong)|critic/advantages/(mean|min|max)|group_outcome/.*_frac|actor/pg_loss|actor/kl_loss|actor/loss_scale|val-aux/triviaqa_dyn_.*/(correct|abstain)/mean@8):" \
            | sed 's/^/    /' || true
    done
fi

if [[ " $STAGES " == *" speed "* ]]; then
    banner "speed/memory: Qwen2.5-1.5B, 128 x 8, fp16, 5 steps (no validation, no checkpoint)"
    name="speed15b_nsr"
    rm -rf "${CHECKS:?}/$name"
    if METHOD=nsr STEPS=5 SAVE_FREQ=-1 TEST_FREQ=-1 VAL_BEFORE_TRAIN=False MERGE_FINAL=0 DUMP_ROLLOUTS=0 \
       LOGGER='["console"]' EVAL_AFTER=0 EXP_NAME=$name EXP_DIR="$CHECKS/$name" bash "$NSR_CODE/train/train.sh" > "$CHECKS/$name.out" 2>&1; then
        RESULT[speed]=PASS
    else
        RESULT[speed]=FAIL; tail -n 30 "$CHECKS/$name.out"
    fi
    python "$NSR_CODE/eval/analyze.py" trainlog --log "$CHECKS/$name/logs/"*.log --out "$CHECKS/$name/metrics.csv"
    python - "$CHECKS/$name/metrics.csv" <<'EOF'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
keys = ["timing_s/step", "timing_s/gen", "timing_s/old_log_prob", "timing_s/ref", "timing_s/update_actor",
        "perf/max_memory_allocated_gb", "perf/max_memory_reserved_gb", "actor/loss_scale", "training/rollout_probs_diff_mean"]
for r in rows:
    print("  step", r["step"], " ".join(f"{k.split('/')[-1]}={float(r[k]):.2f}" for k in keys if r.get(k)))
steady = [float(r["timing_s/step"]) for r in rows[1:] if r.get("timing_s/step")]
if steady:
    s = sum(steady) / len(steady)
    print(f"\n  steady-state {s:.1f} s/step -> 200 steps ~ {200 * s / 3600:.1f} h per run (+ 9 dynamics evals)")
EOF
fi

banner "check summary"
for k in "${!RESULT[@]}"; do echo "  $k: ${RESULT[$k]}"; done
[[ " ${RESULT[*]} " != *" FAIL "* ]]
