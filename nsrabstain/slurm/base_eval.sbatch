#!/bin/bash -l
# ---------------------------------------------------------------------------
# Checklist step 6: base-model evaluation (eval/run_eval.sh base: greedy + sampled) on every test set, and the grader-audit sample
# (abstain prompt, T=1.0 -- what the reward sees during training -- on 1,000 training questions).
#
#   sbatch ~/nsrabstain-verl/nsrabstain/slurm/base_eval.sbatch
# Then: copy $NSR_EVAL/base/audit.csv, fill human_label, and run
#   python eval/audit.py score --csv audit.csv
# ---------------------------------------------------------------------------
#SBATCH -J nsr-base-eval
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

OUT="$NSR_EVAL/base"
mkdir -p "$OUT"
# greedy (abstain prompt) + 16 samples with the forced and abstain prompts on every test set, summary.json,
# own MLflow run "base" (eval/run_eval.sh; existing outputs are kept)
bash "$NSR_CODE/eval/run_eval.sh" base

banner "audit sample: 1,000 training questions, abstain prompt, T=1.0"
run_sharded "$OUT/audit_train_T1.jsonl" --model "$MODEL_DIR" --data "$NSR_FINAL/train.parquet" \
    --prompt abstain --n 1 --temperature 1.0 --limit 1000
python "$NSR_CODE/eval/audit.py" sample --gen "$OUT/audit_train_T1.jsonl" --out "$OUT/audit.csv"

banner "base-model table (per bin)"
python "$NSR_CODE/eval/analyze.py" table --run base="$OUT" --ref "" --out_dir "$OUT/analysis" | tail -n 40

# Risk check (proposal, "Risks"): the base model must sometimes say "I don't know" on unknown questions.
python - "$OUT/test_triviaqa.jsonl" <<'EOF'
import json, sys
recs = [json.loads(l) for l in open(sys.argv[1])]
unk = [r for r in recs if r["bin"] == "unknown"]
rate = sum(r["n_abstain"] for r in unk) / max(sum(r["n"] for r in unk), 1)
print(f"\n[risk check] base abstain rate on the unknown bin (in-domain test): {rate:.1%} over {len(unk)} questions")
print("[risk check] " + ("OK" if rate >= 0.02 else "BELOW 2% -> fallback: strengthen the instruction, then SFT warm start"))
EOF
echo "audit CSV: $OUT/audit.csv"
