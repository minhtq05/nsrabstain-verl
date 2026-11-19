#!/bin/bash -l
# ---------------------------------------------------------------------------
# Instruction-following check of the abstain / forced prompts on N random TriviaQA-train questions.
# No pools, probing or splits: questions come straight from HF (same alias filter as prepare_data.py).
# For each prompt in PROMPTS: greedy (n=1) and sampled (T=1.0, n=N_SAMPLES, what the reward sees in training).
# Prints truncation, boxed-answer format rates (one box, <=3 words, <=1 sentence of reasoning), exact / hedged
# "I don't know", label mix and examples.
#
#   sbatch ~/nsrabstain-verl/nsrabstain/slurm/probe_dev.sbatch
#   options (--export=ALL,...): N=64 N_SAMPLES=4 SEED=0 PROMPTS="abstain forced"
#                               MODEL=<hf dir, default $MODEL_DIR>  MAX_TOKENS=128  MAX_ALIAS_WORDS=3  TAG=<name>
# Output: $NSR_EVAL/probe_dev/<TAG>/{sample.parquet,<prompt>_{greedy,T1}.jsonl,report.json,report.txt}
# ---------------------------------------------------------------------------
#SBATCH -J nsr-probe-dev
#SBATCH -p ClsGenAI
#SBATCH -w GPU42
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err

set -eo pipefail
NSR_CODE="${NSR_CODE:-$HOME/nsrabstain-verl/nsrabstain}"
source "$NSR_CODE/config_nsr.sh"
activate_env
setup_job_tmp

N="${N:-64}"
N_SAMPLES="${N_SAMPLES:-4}"
SEED="${SEED:-0}"
PROMPTS="${PROMPTS:-abstain forced}"
MODEL="${MODEL:-$MODEL_DIR}"
MAX_TOKENS="${MAX_TOKENS:-128}"
TAG="${TAG:-$(basename "$MODEL")_n${N}_s${SEED}}"
OUT="$NSR_EVAL/probe_dev/$TAG"
mkdir -p "$OUT"
[ -f "$MODEL/config.json" ] || { echo "ERROR: $MODEL/config.json not found"; exit 1; }

banner "sample $N TriviaQA-train questions (seed $SEED)"
python "$NSR_CODE/eval/instruction_check.py" sample --out "$OUT/sample.parquet" \
    --n "$N" --seed "$SEED" --max_alias_words "${MAX_ALIAS_WORDS:-3}"

GENS=()
for prompt in $PROMPTS; do
    banner "$prompt: greedy"
    run_sharded "$OUT/${prompt}_greedy.jsonl" --model "$MODEL" --data "$OUT/sample.parquet" \
        --prompt "$prompt" --n 1 --temperature 0 --max_tokens "$MAX_TOKENS" --seed "$SEED"
    banner "$prompt: T=1.0, n=$N_SAMPLES"
    run_sharded "$OUT/${prompt}_T1.jsonl" --model "$MODEL" --data "$OUT/sample.parquet" \
        --prompt "$prompt" --n "$N_SAMPLES" --temperature 1.0 --max_tokens "$MAX_TOKENS" --seed "$SEED"
    GENS+=("$OUT/${prompt}_greedy.jsonl" "$OUT/${prompt}_T1.jsonl")
done

banner "instruction-following report"
python "$NSR_CODE/eval/instruction_check.py" report --gen "${GENS[@]}" --max_tokens "$MAX_TOKENS" \
    --out "$OUT/report.json" | tee "$OUT/report.txt"
echo "outputs: $OUT"
