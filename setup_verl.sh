#!/usr/bin/env bash
# setup_verl.sh: rebuild this project's modified verl from upstream verl v0.5.0.
#
# The verl/ folder is not tracked by this repo's git (see .gitignore). It is upstream verl at commit
# 8fdc4d3f202f41461f4de9f42a637228e342668b (tag v0.5.0) with 11 files edited in place. This script
# reproduces that folder exactly. It:
#   1. clones verl into DIR at that commit (or uses an existing clone of verl that is already at that commit),
#   2. applies the patch embedded at the bottom of this file (= `git -C verl diff --full-index HEAD`),
#   3. checks every edited file byte for byte against the git blob ids recorded in the patch.
#
# Usage:
#   bash setup_verl.sh [DIR]        # DIR defaults to verl/ next to this script (where nsrabstain/config.sh
#                                   # expects VERL_DIR), then: python -m pip install --no-deps -e DIR
#
# Environment:
#   VERL_REPO_URL   where to clone from (default https://github.com/verl-project/verl.git)
#
# Safe to re-run: files that already match the patched version are left alone. The script never resets or
# overwrites a file that matches neither the v0.5.0 version nor the patched one; it stops and lists it instead.
#
# Regenerating after more verl edits: replace the lines between the two __VERL_PATCH__ markers at the bottom
# with the output of `git -C verl diff --full-index HEAD`.

set -euo pipefail

VERL_COMMIT="8fdc4d3f202f41461f4de9f42a637228e342668b"   # tag v0.5.0
VERL_REPO_URL="${VERL_REPO_URL:-https://github.com/verl-project/verl.git}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIR="${1:-$SCRIPT_DIR/verl}"

die() { echo "ERROR: $*" >&2; exit 1; }
command -v git >/dev/null || die "git not found"

# ----------------------------------------------------------------------------- 1. clone at the anchor commit
if [ ! -e "$DIR" ]; then
    echo "[setup_verl] cloning $VERL_REPO_URL @ ${VERL_COMMIT:0:7} into $DIR"
    git init -q "$DIR"
    git -C "$DIR" config core.autocrlf false   # byte-exact files on every platform
    git -C "$DIR" remote add origin "$VERL_REPO_URL"
    # Fetch only this commit; fall back to a full fetch if the server refuses fetching by commit id.
    if ! git -C "$DIR" fetch -q --depth 1 origin "$VERL_COMMIT"; then
        echo "[setup_verl] shallow fetch by commit id failed, fetching the full history"
        git -C "$DIR" fetch -q --tags origin
    fi
    git -C "$DIR" -c advice.detachedHead=false checkout -q "$VERL_COMMIT"
fi

git -C "$DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1 || die "$DIR exists but is not a git clone of verl"
[ "$(cd "$DIR" && pwd -P)" = "$(cd "$(git -C "$DIR" rev-parse --show-toplevel)" && pwd -P)" ] \
    || die "$DIR is inside another git repository, not the top of a verl clone"
HEAD_COMMIT="$(git -C "$DIR" rev-parse HEAD)"
[ "$HEAD_COMMIT" = "$VERL_COMMIT" ] || die "$DIR is at commit $HEAD_COMMIT, expected $VERL_COMMIT (v0.5.0).
       Check it out first (git -C $DIR checkout $VERL_COMMIT) or pass another DIR."

# ----------------------------------------------------------------------------- 2. write out the patch
PATCH_FILE="$(mktemp "${TMPDIR:-/tmp}/nsrabstain-verl.XXXXXX")"
trap 'rm -f "$PATCH_FILE"' EXIT
awk 'found && /^__VERL_PATCH__$/ { exit } found { print } /^: <<.__VERL_PATCH__.$/ { found = 1 }' \
    "${BASH_SOURCE[0]}" > "$PATCH_FILE"
[ -s "$PATCH_FILE" ] || die "embedded patch not found in ${BASH_SOURCE[0]}"

# "path base_blob patched_blob" for every file in the patch (full ids from `git diff --full-index`)
MANIFEST="$(awk '/^diff --git / { path = substr($3, 3) }
                 /^index /      { split($2, h, /\.\./); print path, h[1], h[2] }' "$PATCH_FILE")"

# ----------------------------------------------------------------------------- 3. apply what is still missing
todo=()
done_count=0
bad=""
while read -r path base patched; do
    if [ -f "$DIR/$path" ]; then
        cur="$(git -C "$DIR" hash-object --no-filters -- "$path")"
    else
        cur="(missing)"
    fi
    if [ "$cur" = "$patched" ]; then
        done_count=$((done_count + 1))
    elif [ "$cur" = "$base" ]; then
        todo+=("--include=$path")
    else
        bad="$bad
       $path"
    fi
done <<< "$MANIFEST"

n_files="$(printf '%s\n' "$MANIFEST" | wc -l | tr -d ' ')"
[ -z "$bad" ] || die "these files match neither verl v0.5.0 nor the patched version, so they were left alone:$bad
       Restore them (git -C $DIR checkout -- <file>) and re-run."

if [ "${#todo[@]}" -eq 0 ]; then
    echo "[setup_verl] all $n_files files already patched"
else
    echo "[setup_verl] patching ${#todo[@]} of $n_files files ($done_count already patched)"
    # --whitespace=nowarn: apply the lines verbatim even if the user's git config says apply.whitespace=fix
    git -C "$DIR" apply --whitespace=nowarn "${todo[@]}" "$PATCH_FILE"
fi

# ----------------------------------------------------------------------------- 4. verify byte for byte
fail=0
while read -r path base patched; do
    cur="$(git -C "$DIR" hash-object --no-filters -- "$path")"
    if [ "$cur" = "$patched" ]; then
        echo "  ok  $path"
    else
        echo "  MISMATCH  $path (blob $cur, expected $patched)" >&2
        fail=1
    fi
done <<< "$MANIFEST"
[ "$fail" -eq 0 ] || die "verification failed"

# Edits outside the patch are not ours: report them, do not touch them.
extra="$(git -C "$DIR" status --porcelain --untracked-files=normal | awk '{ print $NF }' \
         | grep -vxF -f <(printf '%s\n' "$MANIFEST" | awk '{ print $1 }') || true)"
if [ -n "$extra" ]; then
    echo "[setup_verl] WARNING: $DIR also has changes that are not part of this project's patch:" >&2
    printf '  %s\n' $extra >&2
fi

echo "[setup_verl] done: $DIR = verl v0.5.0 (${VERL_COMMIT:0:7}) + nsrabstain changes"
echo "[setup_verl] next, in the conda env: python -m pip install --no-deps -e \"$DIR\""
exit 0

# The patch: `git -C verl diff --full-index HEAD` (never executed; read by the awk line above). Do not edit by hand.
: <<'__VERL_PATCH__'
diff --git a/verl/model_merger/base_model_merger.py b/verl/model_merger/base_model_merger.py
index 08859cc5568511a00eed345088c002e42d11fb26..3d678b1c90838975d6182d91349aab327b8d1e53 100644
--- a/verl/model_merger/base_model_merger.py
+++ b/verl/model_merger/base_model_merger.py
@@ -57,6 +57,16 @@ def parse_args():
         help="Whether to use CPU initialization for the model. This is useful for large models that cannot "
         "fit into GPU memory during initialization.",
     )
+    # [GAIVI fp16 patch] dtype of the merged weights. Upstream always rounded to bf16, which silently drops the
+    # small RL updates when training ran with fp32 master weights and fp16 rollouts (Turing: no bf16).
+    # Pass --dtype float16 to get exactly the weights vLLM sampled from during fp16 training.
+    base_op_parser.add_argument(
+        "--dtype",
+        type=str,
+        default="bfloat16",
+        choices=["bfloat16", "float16", "float32"],
+        help="dtype of the merged weights (default bfloat16 = upstream behaviour)",
+    )
 
     merge_parser = subparsers.add_parser("merge", parents=[base_op_parser], help="Merge model checkpoints and save.")
     merge_parser.add_argument(
@@ -115,6 +125,11 @@ class ModelMergerConfig:
     hf_model_config_path: Optional[str] = None
     hf_upload: bool = field(init=False)
     use_cpu_initialization: bool = False
+    dtype: str = "bfloat16"  # [GAIVI fp16 patch] bfloat16 | float16 | float32
+
+    @property
+    def torch_dtype(self) -> torch.dtype:
+        return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[self.dtype]
 
     def __post_init__(self):
         self.hf_upload = self.operation == "merge" and bool(self.hf_upload_path)
@@ -134,6 +149,7 @@ def generate_config_from_args(args: argparse.Namespace) -> ModelMergerConfig:
         "local_dir": args.local_dir,
         "hf_model_config_path": os.path.join(args.local_dir, "huggingface"),
         "use_cpu_initialization": args.use_cpu_initialization,
+        "dtype": args.dtype,
     }
 
     if args.operation == "merge":
@@ -276,7 +292,7 @@ class BaseModelMerger(ABC):
         auto_model_class = self.get_transformers_auto_model_class()
         with init_empty_weights():
             model = auto_model_class.from_config(
-                self.model_config, torch_dtype=torch.bfloat16, trust_remote_code=self.config.trust_remote_code
+                self.model_config, torch_dtype=self.config.torch_dtype, trust_remote_code=self.config.trust_remote_code
             )
         model.to_empty(device="cpu")
         model = self.patch_model_generation_config(model)
diff --git a/verl/model_merger/fsdp_model_merger.py b/verl/model_merger/fsdp_model_merger.py
index 7853b2b79878a8142153cbc647eafc665ab718f4..a9470b51e22dda5b58264cee7c6fe65074185e7a 100644
--- a/verl/model_merger/fsdp_model_merger.py
+++ b/verl/model_merger/fsdp_model_merger.py
@@ -159,6 +159,20 @@ class FSDPModelMerger(BaseModelMerger):
         # Merge state dicts from all shards
         state_dict = {}
         param_placements: dict[str, list] = {}
+        out_dtype = self.config.torch_dtype  # [GAIVI fp16 patch] upstream hardcoded a bf16 cast here
+        print(f"Merged weights dtype: {out_dtype}")
+
+        def _cast(t: torch.Tensor, key: str) -> torch.Tensor:
+            out = t.to(out_dtype)
+            # fp16 has a narrow range (|x| <= 65504): fail loudly instead of writing inf into the model
+            if out_dtype == torch.float16 and t.is_floating_point():
+                bad = torch.isfinite(t) & ~torch.isfinite(out)
+                if bad.any():
+                    raise ValueError(
+                        f"{key}: {int(bad.sum())} values overflow float16 (max |x| = {t.abs().max().item():g}); "
+                        f"merge with --dtype float32 instead"
+                    )
+            return out
 
         for key in set(model_state_dict_lst[0].keys()):
             state_dict[key] = []
@@ -166,7 +180,7 @@ class FSDPModelMerger(BaseModelMerger):
                 # add tensor shard in order of rank to state_dict[key]
                 tensor = model_state_shard.pop(key)
                 if isinstance(tensor, DTensor):
-                    state_dict[key].append(tensor._local_tensor.bfloat16())
+                    state_dict[key].append(_cast(tensor._local_tensor, key))
 
                     placements = tuple(tensor.placements)
                     # replicated placement at dp dimension can be discarded
@@ -178,7 +192,7 @@ class FSDPModelMerger(BaseModelMerger):
                     else:
                         assert param_placements[key] == placements
                 else:
-                    state_dict[key].append(tensor.bfloat16())
+                    state_dict[key].append(_cast(tensor, key))
 
         del model_state_dict_lst
 
@@ -229,7 +243,7 @@ class FSDPModelMerger(BaseModelMerger):
     def _validate_state_dict(self, state_dict: dict[str, torch.Tensor]):
         auto_model_class = self.get_transformers_auto_model_class()
 
-        hf_model = auto_model_class.from_pretrained(self.config.test_hf_dir, torch_dtype=torch.bfloat16)
+        hf_model = auto_model_class.from_pretrained(self.config.test_hf_dir, torch_dtype=self.config.torch_dtype)
         hf_state_dict = hf_model.state_dict()
         del hf_model
 
diff --git a/verl/trainer/config/_generated_ppo_trainer.yaml b/verl/trainer/config/_generated_ppo_trainer.yaml
index d7c71736fc91189dfb025cbff8fb29b024a29f7f..93c834ac07df705726e4a9969cbe2164904a0e8f 100644
--- a/verl/trainer/config/_generated_ppo_trainer.yaml
+++ b/verl/trainer/config/_generated_ppo_trainer.yaml
@@ -358,6 +358,8 @@ algorithm:
     kl_coef: 0.001
     horizon: 10000
     target_kl: 0.1
+  advantage: negative
+  positive_advantage_weight: 0.1
   use_pf_ppo: false
   pf_ppo:
     _target_: verl.trainer.config.PFPPOConfig
diff --git a/verl/trainer/config/algorithm.py b/verl/trainer/config/algorithm.py
index 5bc6cf9436909e66e7e47ea1907797d8659a1adb..b9f60afc21ee7c483316436c4d623b6ba44d4404 100644
--- a/verl/trainer/config/algorithm.py
+++ b/verl/trainer/config/algorithm.py
@@ -112,3 +112,8 @@ class AlgoConfig(BaseConfig):
     use_pf_ppo: bool = False
     pf_ppo: Optional[PFPPOConfig] = None
     filter_groups: Optional[FilterGroupsConfig] = None
+    # [nsrabstain] used only when adv_estimator == "psr_nsr" (ported from RLVR-Decomposed):
+    #   advantage: "negative" (NSR), "weighted" (W-REINFORCE), "positive" (PSR)
+    #   positive_advantage_weight: alpha, the weight on correct answers for "weighted"
+    advantage: str = "negative"
+    positive_advantage_weight: float = 0.1
diff --git a/verl/trainer/config/ppo_trainer.yaml b/verl/trainer/config/ppo_trainer.yaml
index 57d424836d9e402dc1bd1dd0eb3c29ca0b533745..7a9739b558dc1503952b717bafbbb96663b91371 100644
--- a/verl/trainer/config/ppo_trainer.yaml
+++ b/verl/trainer/config/ppo_trainer.yaml
@@ -176,6 +176,13 @@ algorithm:
     # Target KL divergence (used for adaptive controller)
     target_kl: 0.1
 
+  # [nsrabstain] PSR/NSR/W-REINFORCE options, used only when adv_estimator=psr_nsr (ported from RLVR-Decomposed).
+  # advantage: negative (NSR, A=min(r,0)) | weighted (W-REINFORCE, A=alpha*max(r,0)+min(r,0)) | positive (PSR, A=max(r,0))
+  advantage: negative
+
+  # alpha: weight on correct answers for advantage=weighted
+  positive_advantage_weight: 0.1
+
   # Whether to enable preference feedback PPO
   use_pf_ppo: False
 
diff --git a/verl/trainer/ppo/core_algos.py b/verl/trainer/ppo/core_algos.py
index 5f02675817b28bd30de2b67262626b6bab46880c..903fd37abebe0133916c43e9458a58e4705d135a 100644
--- a/verl/trainer/ppo/core_algos.py
+++ b/verl/trainer/ppo/core_algos.py
@@ -126,6 +126,8 @@ class AdvantageEstimator(str, Enum):
     OPO = "opo"
     GRPO_PASSK = "grpo_passk"
     GPG = "gpg"
+    # [nsrabstain] ported from RLVR-Decomposed (NSR / PSR / W-REINFORCE)
+    PSR_NSR = "psr_nsr"
 
 
 class AdaptiveKLController:
@@ -667,6 +669,74 @@ def compute_gpg_outcome_advantage(
     return scores, scores
 
 
+# ---------------------------------------------------------------------------------------------------------------
+# [nsrabstain] PSR / NSR / W-REINFORCE outcome advantage.
+#
+# Ported from RLVR-Decomposed (Zhu et al., 2025), `compute_psr_nsr_outcome_advantage` in their
+# verl fork (anchor verl commit f8acd9017). Their version assumes binary rewards {1, 0} and decides
+# correct/incorrect with `score == 1` / `score == 0`. With TruthRL's ternary reward (+1 correct,
+# 0 "I don't know", -1 wrong) that test would treat abstentions as incorrect, so this port keys on the
+# SIGN of the sequence reward instead:
+#
+#     advantage = "negative" (NSR):        A = min(r, 0)                      -> (+1, 0, -1) -> (0,   0, -1)
+#     advantage = "weighted" (W-REINFORCE): A = alpha * max(r, 0) + min(r, 0) -> (+1, 0, -1) -> (alpha, 0, -1)
+#     advantage = "positive" (PSR):        A = max(r, 0)                      -> (+1, 0, -1) -> (1,   0,  0)
+#
+# with alpha = algorithm.positive_advantage_weight. No group baseline and no std normalization (as in
+# the original). The same scalar is broadcast to every response token. With binary {1, 0} rewards the
+# original NSR uses A = r - 1 = -1 on wrong answers, which is what min(r, 0) gives for our -1 reward.
+#
+# Unlike the original trainer, samples with A = 0 are NOT dropped from the batch (see DEVIATIONS.md): they
+# contribute zero policy gradient but still enter the KL term and the loss normalization, so the three
+# methods differ only in A.
+# ---------------------------------------------------------------------------------------------------------------
+PSR_NSR_MODES = ("positive", "negative", "weighted")
+
+
+def psr_nsr_sequence_advantage(scores: torch.Tensor, advantage: str, positive_advantage_weight: float) -> torch.Tensor:
+    """Per-sequence PSR/NSR/W-REINFORCE advantage from per-sequence rewards `scores` (shape (bs,))."""
+    if advantage not in PSR_NSR_MODES:
+        raise NotImplementedError(f"psr_nsr: unknown advantage mode {advantage!r}, expected one of {PSR_NSR_MODES}")
+    pos = torch.clamp(scores, min=0.0)
+    neg = torch.clamp(scores, max=0.0)
+    if advantage == "positive":
+        return pos
+    if advantage == "negative":
+        return neg
+    return positive_advantage_weight * pos + neg
+
+
+@register_adv_est(AdvantageEstimator.PSR_NSR)  # or simply: @register_adv_est("psr_nsr")
+def compute_psr_nsr_outcome_advantage(
+    token_level_rewards: torch.Tensor,
+    response_mask: torch.Tensor,
+    config: Optional[AlgoConfig] = None,
+    **kwargs,
+) -> tuple[torch.Tensor, torch.Tensor]:
+    """
+    Compute the PSR / NSR / W-REINFORCE advantage (outcome reward only).
+
+    Args:
+        token_level_rewards: `(torch.Tensor)` shape (bs, response_length)
+        response_mask: `(torch.Tensor)` shape (bs, response_length)
+        config: algorithm config; reads `advantage` ("positive" | "negative" | "weighted")
+            and `positive_advantage_weight` (alpha, used by "weighted").
+
+    Returns:
+        advantages: `(torch.Tensor)` shape (bs, response_length)
+        returns: `(torch.Tensor)` shape (bs, response_length); the undiscounted outcome return
+            (gamma = 1, as in the original), i.e. the sequence reward on every response token.
+    """
+    advantage = config.get("advantage", "negative") if config is not None else "negative"
+    alpha = config.get("positive_advantage_weight", 0.1) if config is not None else 0.1
+    with torch.no_grad():
+        scores = token_level_rewards.sum(dim=-1)
+        seq_adv = psr_nsr_sequence_advantage(scores, advantage, float(alpha))
+        advantages = seq_adv.unsqueeze(-1) * response_mask
+        returns = scores.unsqueeze(-1) * response_mask
+    return advantages, returns
+
+
 def compute_rewards(token_level_scores, old_log_prob, ref_log_prob, kl_ratio):
     """Compute token-level rewards with KL penalty.
 
diff --git a/verl/trainer/ppo/metric_utils.py b/verl/trainer/ppo/metric_utils.py
index 3b6b47bf04ce1bcdaf855970aaa8845e1d75508d..2f5516c6bae9c995ec46e958cedead422fa98c09 100644
--- a/verl/trainer/ppo/metric_utils.py
+++ b/verl/trainer/ppo/metric_utils.py
@@ -258,6 +258,55 @@ def compute_throughout_metrics(batch: DataProto, timing_raw: dict[str, float], n
     }
 
 
+def compute_reward_extra_metrics(reward_extra_infos_dict: dict[str, list[Any]]) -> dict[str, float]:
+    """[nsrabstain] Batch mean of every numeric reward extra field as `critic/rewards/{key}`.
+
+    Ported from TruthRL's ray_trainer patch (anchor verl 05eb0c7a6). With the nsrabstain grader this
+    logs the per-step fraction of correct / abstain / wrong rollouts. Non-numeric fields (e.g. the string
+    label) are skipped instead of crashing np.mean.
+    """
+    metrics = {}
+    for key, vals in (reward_extra_infos_dict or {}).items():
+        if key == "score" or len(vals) == 0:
+            continue
+        arr = np.asarray(vals)
+        if arr.dtype.kind not in "biuf":
+            continue
+        metrics[f"critic/rewards/{key}"] = float(np.mean(arr))
+    return metrics
+
+
+def compute_group_outcome_metrics(scores: np.ndarray, uids: np.ndarray, eps: float = 1e-6) -> dict[str, float]:
+    """[nsrabstain] Per-prompt (group) outcome statistics for a ternary reward (+1 / 0 / -1).
+
+    Generalizes RLVR-Decomposed's fully_solved / fully_unsolved / at_least_solve_one_time counters
+    (binary reward) to the abstain setting. Fractions are over the prompts in this batch:
+      all_correct / all_wrong / all_abstain : every rollout of the prompt has that outcome
+      any_correct / any_wrong               : at least one rollout has that outcome
+      zero_variance                         : all rollouts share one reward -> GRPO advantage is 0 for the
+                                              whole group (NSR still learns from an all-wrong group)
+    """
+    scores = np.asarray(scores, dtype=np.float64)
+    groups = defaultdict(list)
+    for s, u in zip(scores, uids, strict=True):
+        groups[u].append(s)
+    n = max(len(groups), 1)
+    cnt = defaultdict(int)
+    for vals in groups.values():
+        v = np.asarray(vals)
+        is_c, is_w, is_a = v > eps, v < -eps, np.abs(v) <= eps
+        cnt["all_correct"] += bool(is_c.all())
+        cnt["all_wrong"] += bool(is_w.all())
+        cnt["all_abstain"] += bool(is_a.all())
+        cnt["any_correct"] += bool(is_c.any())
+        cnt["any_wrong"] += bool(is_w.any())
+        cnt["zero_variance"] += bool(np.ptp(v) <= eps)
+    out = {f"group_outcome/{k}_frac": cnt[k] / n for k in
+           ("all_correct", "all_wrong", "all_abstain", "any_correct", "any_wrong", "zero_variance")}
+    out["group_outcome/num_groups"] = float(len(groups))
+    return out
+
+
 def bootstrap_metric(
     data: list[Any],
     subset_size: int,
diff --git a/verl/trainer/ppo/ray_trainer.py b/verl/trainer/ppo/ray_trainer.py
index 45ed80a4d182a8dc2bd09eeea167bb700736c1a9..d97a02306c5d3d6790a4390b4325cc3509c5d4da 100644
--- a/verl/trainer/ppo/ray_trainer.py
+++ b/verl/trainer/ppo/ray_trainer.py
@@ -47,6 +47,8 @@ from verl.trainer.ppo import core_algos
 from verl.trainer.ppo.core_algos import AdvantageEstimator, agg_loss
 from verl.trainer.ppo.metric_utils import (
     compute_data_metrics,
+    compute_group_outcome_metrics,
+    compute_reward_extra_metrics,
     compute_throughout_metrics,
     compute_timing_metrics,
     process_validation_metrics,
@@ -211,6 +213,22 @@ def compute_response_mask(data: DataProto):
     return attention_mask[:, -response_length:]
 
 
+_DUMP_EXTRA_INFO_KEYS = ("qid", "bin", "p_hat")
+
+
+def _extra_info_columns(non_tensor_batch: dict) -> dict[str, list]:
+    """[nsrabstain] Pull per-sample `extra_info` fields (question id, knowledge bin, base p_hat) into
+    columns for the rollout/validation dumps. Missing keys -> column omitted."""
+    extra = non_tensor_batch.get("extra_info", None)
+    if extra is None or len(extra) == 0:
+        return {}
+    cols = {}
+    for key in _DUMP_EXTRA_INFO_KEYS:
+        if all(isinstance(e, dict) and key in e for e in extra):
+            cols[key] = [e[key].item() if hasattr(e[key], "item") else e[key] for e in extra]
+    return cols
+
+
 def compute_advantage(
     data: DataProto,
     adv_estimator: AdvantageEstimator,
@@ -380,6 +398,7 @@ class RayPPOTrainer:
             AdvantageEstimator.OPO,
             AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE,
             AdvantageEstimator.GPG,
+            AdvantageEstimator.PSR_NSR,  # [nsrabstain]
         ]:
             self.use_critic = False
         else:
@@ -689,6 +708,7 @@ class RayPPOTrainer:
         sample_outputs = []
         sample_scores = []
         sample_turns = []
+        sample_extra_cols: dict[str, list] = defaultdict(list)  # [nsrabstain] qid / bin for the dump only
 
         for test_data in self.val_dataloader:
             test_batch = DataProto.from_single_dict(test_data)
@@ -778,17 +798,22 @@ class RayPPOTrainer:
                 sample_turns.append(test_batch.non_tensor_batch["__num_turns__"])
 
             data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0]))
+            for key, lst in _extra_info_columns(test_batch.non_tensor_batch).items():
+                sample_extra_cols[key].extend(lst)
 
         self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)
 
         # dump generations
         val_data_dir = self.config.trainer.get("validation_data_dir", None)
         if val_data_dir:
+            # [nsrabstain] add qid / bin columns to the dump (not to the metrics below)
+            dump_infos = dict(reward_extra_infos_dict)
+            dump_infos.update(sample_extra_cols)
             self._dump_generations(
                 inputs=sample_inputs,
                 outputs=sample_outputs,
                 scores=sample_scores,
-                reward_extra_infos_dict=reward_extra_infos_dict,
+                reward_extra_infos_dict=dump_infos,
                 dump_path=val_data_dir,
             )
 
@@ -1284,6 +1309,15 @@ class RayPPOTrainer:
                         if reward_extra_infos_dict:
                             batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})
 
+                        # [nsrabstain] log customized rewards (ported from TruthRL) and per-prompt outcome stats
+                        # (generalized from RLVR-Decomposed's fully solved / unsolved counters)
+                        metrics.update(compute_reward_extra_metrics(reward_extra_infos_dict))
+                        metrics.update(
+                            compute_group_outcome_metrics(
+                                scores=reward_tensor.sum(-1).cpu().numpy(), uids=batch.non_tensor_batch["uid"]
+                            )
+                        )
+
                         # compute rewards. apply_kl_penalty if available
                         if self.config.algorithm.use_kl_in_reward:
                             batch, kl_metrics = apply_kl_penalty(
@@ -1337,6 +1371,11 @@ class RayPPOTrainer:
                                     "request_id",
                                     batch.non_tensor_batch["request_id"].tolist(),
                                 )
+                            # [nsrabstain] per-sample question id / knowledge bin / advantage, so rewards can be
+                            # checked against advantages and rollouts joined with the knowledge bins offline
+                            reward_extra_infos_dict = dict(reward_extra_infos_dict)
+                            reward_extra_infos_dict.update(_extra_info_columns(batch.non_tensor_batch))
+                            reward_extra_infos_dict["advantage"] = batch.batch["advantages"][:, 0].cpu().tolist()
                             self._dump_generations(
                                 inputs=inputs,
                                 outputs=outputs,
diff --git a/verl/utils/tracking.py b/verl/utils/tracking.py
index 003fad1d51cc045f0963e32b29afe64948b1fb99..06ff214f09940a3348a2e0b3d7215cca40b621f3 100644
--- a/verl/utils/tracking.py
+++ b/verl/utils/tracking.py
@@ -68,9 +68,13 @@ class Tracking:
 
             # Project_name is actually experiment_name in MLFlow
             # If experiment does not exist, will create a new experiment
-            experiment = mlflow.set_experiment(project_name)
-            mlflow.start_run(experiment_id=experiment.experiment_id, run_name=experiment_name)
-            mlflow.log_params(_compute_mlflow_params_from_objects(config))
+            # [nsrabstain] see _start_mlflow_run: explicit artifact location, one MLflow run per experiment dir
+            # across resumed SLURM jobs.
+            _start_mlflow_run(mlflow, project_name, experiment_name)
+            try:
+                mlflow.log_params(_compute_mlflow_params_from_objects(config))
+            except Exception as e:  # a resumed run whose config changed (MLflow params are immutable)
+                print(f"[mlflow] some params not logged (resumed run with changed values?): {str(e)[:300]}")
             self.logger["mlflow"] = _MlflowLoggingAdapter()
 
         if "swanlab" in default_backend:
@@ -217,12 +221,65 @@ class _TensorboardAdapter:
         self.writer.close()
 
 
+def _start_mlflow_run(mlflow, project_name, experiment_name):
+    """[nsrabstain] Start or resume the MLflow run for this experiment.
+
+    - MLFLOW_ARTIFACT_LOCATION (optional): artifact root used when the MLflow experiment is first created
+      (otherwise MLflow picks ./mlruns under whatever directory the first job ran in).
+    - VERL_MLFLOW_RUN_ID_FILE (optional): a file in the experiment directory holding the MLflow run id. If it
+      exists and the run is still in the tracking store, that run is resumed, so a training run split over
+      several SLURM jobs logs into a single MLflow run. Otherwise a new run is started and its id is written
+      there. Offline evaluation reads the same file to attach its metrics to the training run.
+    """
+    import os
+
+    experiment = mlflow.get_experiment_by_name(project_name)
+    if experiment is None:
+        experiment_id = mlflow.create_experiment(
+            project_name, artifact_location=os.environ.get("MLFLOW_ARTIFACT_LOCATION") or None
+        )
+    else:
+        experiment_id = experiment.experiment_id
+    mlflow.set_experiment(experiment_id=experiment_id)
+
+    id_file = os.environ.get("VERL_MLFLOW_RUN_ID_FILE")
+    if id_file and os.path.exists(id_file):
+        run_id = open(id_file).read().strip()
+        try:
+            mlflow.start_run(run_id=run_id)
+            print(f"[mlflow] resumed run {run_id} ({experiment_name})")
+            return
+        except Exception as e:
+            print(f"[mlflow] could not resume run {run_id} from {id_file} ({str(e)[:200]}); starting a new run")
+    run = mlflow.start_run(experiment_id=experiment_id, run_name=experiment_name)
+    print(f"[mlflow] started run {run.info.run_id} ({experiment_name}) at {mlflow.get_tracking_uri()}")
+    if id_file:
+        os.makedirs(os.path.dirname(os.path.abspath(id_file)), exist_ok=True)
+        with open(id_file, "w") as f:
+            f.write(run.info.run_id + "\n")
+
+
 class _MlflowLoggingAdapter:
     def log(self, data, step):
+        import math
+        import re
+
         import mlflow
 
-        results = {k.replace("@", "_at_"): v for k, v in data.items()}
-        mlflow.log_metrics(metrics=results, step=step)
+        # [nsrabstain] MLflow only accepts [A-Za-z0-9_-. /] in keys and numeric values; a tracking-store error
+        # (e.g. a locked sqlite file on NFS) is reported, never allowed to stop training.
+        results = {}
+        for k, v in data.items():
+            try:
+                v = float(v)
+            except (TypeError, ValueError):
+                continue
+            if math.isfinite(v):
+                results[re.sub(r"[^\w\-. /]", "_", k.replace("@", "_at_"))] = v
+        try:
+            mlflow.log_metrics(metrics=results, step=step)
+        except Exception as e:
+            print(f"[mlflow] log_metrics failed at step {step}: {str(e)[:300]}")
 
 
 def _compute_mlflow_params_from_objects(params) -> dict[str, Any]:
diff --git a/verl/workers/actor/dp_actor.py b/verl/workers/actor/dp_actor.py
index d5cea36209a6205e0a4969754aea38a85ad76b5c..726d06935ef7258500bbef112a980deac6ab3d44 100644
--- a/verl/workers/actor/dp_actor.py
+++ b/verl/workers/actor/dp_actor.py
@@ -44,6 +44,21 @@ elif is_npu_available:
 
 __all__ = ["DataParallelPPOActor"]
 
+# [GAIVI patch] configurable autocast dtype
+import os as _os
+
+_VERL_AUTOCAST_DTYPE = {
+    "bf16": torch.bfloat16,
+    "bfloat16": torch.bfloat16,
+    "fp16": torch.float16,
+    "float16": torch.float16,
+    "half": torch.float16,
+    "fp32": torch.float32,
+    "float32": torch.float32,
+}[_os.environ.get("VERL_ACTOR_AUTOCAST_DTYPE", "bf16").lower()]
+# [GAIVI fp16 patch] upcast logits to fp32 before log-softmax/entropy (no-op when already fp32)
+_VERL_FP32_LOGITS = _os.environ.get("VERL_FP32_LOGITS", "1") == "1"
+
 logger = logging.getLogger(__file__)
 logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))
 
@@ -77,6 +92,27 @@ class DataParallelPPOActor(BasePPOActor):
         )
         self.device_name = get_device_name()
 
+        # [GAIVI fp16 patch] dynamic loss scaling for fp16 FSDP training (opt-in)
+        self.loss_scaler = None
+        self._fp16_metrics = {}
+        self._fp16_skipped_total = 0
+        if self.actor_optimizer is not None and _os.environ.get("VERL_FP16_LOSS_SCALE", "0") == "1":
+            if not isinstance(self.actor_module, FSDP):
+                raise RuntimeError("VERL_FP16_LOSS_SCALE=1 requires actor.strategy=fsdp (FSDP1)")
+            from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
+
+            self.loss_scaler = ShardedGradScaler(
+                init_scale=float(_os.environ.get("VERL_LOSS_SCALE_INIT", 2.0**16)),
+                growth_factor=2.0,
+                backoff_factor=0.5,
+                growth_interval=int(_os.environ.get("VERL_LOSS_SCALE_GROWTH_INTERVAL", "100")),
+            )
+            if torch.distributed.get_rank() == 0:
+                print(
+                    f"[GAIVI fp16] dynamic loss scaling ON: init_scale={self.loss_scaler.get_scale():g}, "
+                    f"autocast={_VERL_AUTOCAST_DTYPE}, fp32_logits={_VERL_FP32_LOGITS}"
+                )
+
     def _forward_micro_batch(
         self, micro_batch, temperature, calculate_entropy=False
     ) -> tuple[torch.Tensor, torch.Tensor]:
@@ -97,7 +133,11 @@ class DataParallelPPOActor(BasePPOActor):
                         [inputs[key] for inputs in micro_batch["multi_modal_inputs"]], dim=0
                     )
 
-        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
+        with torch.autocast(
+            device_type=self.device_name,
+            dtype=_VERL_AUTOCAST_DTYPE,
+            enabled=_VERL_AUTOCAST_DTYPE != torch.float32,
+        ):
             input_ids = micro_batch["input_ids"]
             batch_size, seqlen = input_ids.shape
             attention_mask = micro_batch["attention_mask"]
@@ -258,8 +298,12 @@ class DataParallelPPOActor(BasePPOActor):
                 else:
                     logits = output.logits
 
-                    logits.div_(temperature)
+                    # [GAIVI fp16 patch] slice to the response first, then upcast (fp16 log-softmax over
+                    # a 152k vocab loses precision; slicing first keeps the fp32 copy small)
                     logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
+                    if _VERL_FP32_LOGITS and logits.dtype != torch.float32:
+                        logits = logits.float()
+                    logits.div_(temperature)
                     log_probs = logprobs_from_logits(logits, micro_batch["responses"])
                     if calculate_entropy:
                         if not self.config.entropy_checkpointing:
@@ -269,8 +313,34 @@ class DataParallelPPOActor(BasePPOActor):
 
             return entropy, log_probs
 
+    def _optimizer_step_fp16(self):
+        """# [GAIVI fp16 patch] unscale -> clip -> step (skipped on inf/nan, all ranks) -> update scale."""
+        scaler = self.loss_scaler
+        scale_before = float(scaler.get_scale())
+        scaler.unscale_(self.actor_optimizer)  # found_inf is all-reduced across the FSDP group
+        grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
+        scaler.step(self.actor_optimizer)  # no-op when any rank saw inf/nan
+        scaler.update()  # halves the scale on overflow, grows it every growth_interval clean steps
+        skipped = float(scaler.get_scale()) < scale_before
+        if skipped:
+            self._fp16_skipped_total += 1
+            self.actor_optimizer.zero_grad()
+            if torch.distributed.get_rank() == 0:
+                print(
+                    f"[GAIVI fp16] overflow: optimizer step skipped, loss scale "
+                    f"{scale_before:g} -> {float(scaler.get_scale()):g}"
+                )
+        self._fp16_metrics = {
+            "actor/loss_scale": scale_before,
+            "actor/fp16_step_skipped": float(skipped),
+            "actor/fp16_skipped_total": float(self._fp16_skipped_total),
+        }
+        return grad_norm
+
     def _optimizer_step(self):
         assert self.config.grad_clip is not None
+        if self.loss_scaler is not None:
+            return self._optimizer_step_fp16()
 
         if isinstance(self.actor_module, FSDP):
             grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
@@ -467,7 +537,10 @@ class DataParallelPPOActor(BasePPOActor):
                         loss = policy_loss * (response_mask.shape[0] / self.config.ppo_mini_batch_size)
                     else:
                         loss = policy_loss / self.gradient_accumulation
-                    loss.backward()
+                    if self.loss_scaler is not None:  # [GAIVI fp16 patch]
+                        self.loss_scaler.scale(loss).backward()
+                    else:
+                        loss.backward()
 
                     micro_batch_metrics.update(
                         {
@@ -481,6 +554,8 @@ class DataParallelPPOActor(BasePPOActor):
 
                 grad_norm = self._optimizer_step()
                 mini_batch_metrics = {"actor/grad_norm": grad_norm.detach().item()}
+                if self.loss_scaler is not None:  # [GAIVI fp16 patch]
+                    mini_batch_metrics.update(self._fp16_metrics)
                 append_to_dict(metrics, mini_batch_metrics)
         self.actor_optimizer.zero_grad()
         return metrics
diff --git a/verl/workers/fsdp_workers.py b/verl/workers/fsdp_workers.py
index 4141d986df6d9351fecb4f9d7596dbd873a0f3ab..3539e87ec24b2c177b4a81aa146ffcbc1da5da53 100644
--- a/verl/workers/fsdp_workers.py
+++ b/verl/workers/fsdp_workers.py
@@ -848,6 +848,7 @@ class ActorRolloutRefWorker(Worker, DistProfilerExtension):
         self.checkpoint_manager.save_checkpoint(
             local_path=local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep
         )
+        self._save_fp16_loss_scaler(local_path)
         dist.barrier()
 
         if self._is_lora and hasattr(getattr(self, "actor_module", self.actor_module_fsdp), "peft_config"):
@@ -897,6 +898,7 @@ class ActorRolloutRefWorker(Worker, DistProfilerExtension):
         self.checkpoint_manager.load_checkpoint(
             local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load
         )
+        self._load_fp16_loss_scaler(local_path)
 
         if self._is_offload_param:
             offload_fsdp_model_to_cpu(self.actor_module_fsdp)
@@ -904,6 +906,36 @@ class ActorRolloutRefWorker(Worker, DistProfilerExtension):
         if self._is_offload_optimizer:
             offload_fsdp_optimizer(self.actor_optimizer)
 
+    # [GAIVI fp16 patch] persist the dynamic loss scaler (dp_actor.loss_scaler) with the actor checkpoint, so a
+    # resumed job continues with the same loss scale / growth tracker instead of restarting from init_scale.
+    def _fp16_scaler_path(self, local_path):
+        return os.path.join(local_path, f"fp16_loss_scaler_rank_{dist.get_rank()}.pt")
+
+    def _save_fp16_loss_scaler(self, local_path):
+        scaler = getattr(getattr(self, "actor", None), "loss_scaler", None)
+        if scaler is None or local_path is None:
+            return
+        os.makedirs(local_path, exist_ok=True)
+        torch.save(
+            {"scaler": scaler.state_dict(), "skipped_total": self.actor._fp16_skipped_total},
+            self._fp16_scaler_path(local_path),
+        )
+
+    def _load_fp16_loss_scaler(self, local_path):
+        scaler = getattr(getattr(self, "actor", None), "loss_scaler", None)
+        if scaler is None or local_path is None:
+            return
+        path = self._fp16_scaler_path(local_path)
+        if not os.path.exists(path):
+            if dist.get_rank() == 0:
+                print(f"[GAIVI fp16] no loss-scaler state in {local_path}; starting from init_scale")
+            return
+        state = torch.load(path, weights_only=False)
+        scaler.load_state_dict(state["scaler"])
+        self.actor._fp16_skipped_total = int(state.get("skipped_total", 0))
+        if dist.get_rank() == 0:
+            print(f"[GAIVI fp16] restored loss scaler: scale={scaler.get_scale():g}")
+
     @register(dispatch_mode=Dispatch.ONE_TO_ALL)
     def start_profile(self, **kwargs) -> None:
         """Start profiling for the current rank in the current training step."""
__VERL_PATCH__
