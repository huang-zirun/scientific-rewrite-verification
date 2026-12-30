#!/usr/bin/env bash
# Sequential post-P1 pipeline for ACL 2027 Usability v2 (Step B cleaned MLX + Step C blind handoff + Full 465 Judge & M4 FU@5).
# Safe on Apple M4 24 GB: refuses to start MLX while `run_p1_master.py` is occupying the GPU unless `--force` is given.
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel)"
V2="$ROOT/data/results/usability_v2"
LOG_DIR="/tmp/usability_v2_logs"
mkdir -p "$LOG_DIR"

if [[ "${1:-}" != "--force" ]]; then
  if pgrep -f "run_p1_master.py|train_indep_detector.py|run_p1_instruct_lora.py" >/dev/null 2>&1; then
    echo "[ABORT] Background P1 GPU training is still active. Wait for it to finish before running MLX/MPS."
    exit 1
  fi
fi

cd "$ROOT"
export TQDM_DISABLE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "[0/6] Ensuring matched Qwen3-4B-Base LoRA checkpoint exists (skips if present)..."
./.venv-mlx/bin/python "$V2/retrain_base_lora_m4.py" > "$LOG_DIR/00_retrain_base_lora.log" 2>&1
tail -n 10 "$LOG_DIR/00_retrain_base_lora.log"

echo "[1/6] Running MLX 4B candidate generation on 125 Step-A cleaned + 169 extra retry segments..."
./.venv-mlx/bin/python "$V2/run_cleaned_mlx_subset.py" --scope all465 --phase mlx > "$LOG_DIR/01_mlx.log" 2>&1
tail -n 10 "$LOG_DIR/01_mlx.log"

echo "[2/6] Running Stage 1+2 Academic DeBERTa filtering & Ours-without-Critic (cleaned 465)..."
./.venv/bin/python "$V2/run_cleaned_mlx_subset.py" --scope all465 --phase filter > "$LOG_DIR/02_filter.log" 2>&1
tail -n 10 "$LOG_DIR/02_filter.log"

echo "[3/6] Running Step B (strict_argmax_r + Stage 3b v2) across full 465 cleaned paragraphs (reuses 389 cached)..."
./.venv/bin/python "$V2/run_step_b_bestid_api.py" --scope all465 --selection-policy strict_argmax_r --max-workers 24 > "$LOG_DIR/03_stepb_all465.log" 2>&1
tail -n 15 "$LOG_DIR/03_stepb_all465.log"

echo "[4/6] Skipping overwrite of clean389 blind handoff (use --pool all465 manually if rebuilding full-465 handoff)..."
echo "  (To rebuild full-465 blind handoff: ./.venv/bin/python $V2/build_paired_blind_handoff.py --pool all465 --wo-scope all465 --full-scope all465)"

echo "[5/6] Running external blind Gemini Judge (gemini-4-neon-medium) on full 465 v2 outputs..."
./.venv/bin/python "$V2/run_v2_gemini_judge.py" \
  --jsonl \
    "$V2/generations/econ_ours_v2_all465.jsonl" \
    "$V2/generations/md_ours_v2_all465.jsonl" \
    "$V2/generations/econ_ours_wo_critic_cleaned_all465.jsonl" \
    "$V2/generations/md_ours_wo_critic_cleaned_all465.jsonl" \
    "$V2/generations/econ_inst_deepseek_prompt_cleaned465.jsonl" \
    "$V2/generations/md_inst_deepseek_prompt_cleaned465.jsonl" \
  --tag all465_v2 --max-workers 8 > "$LOG_DIR/05_judge_all465.log" 2>&1
tail -n 15 "$LOG_DIR/05_judge_all465.log"

echo "[6/6] Running unified M4 detector evaluation (P@5, F@5, FU@5 + 10k paper-cluster CIs)..."
./.venv/bin/python "$V2/eval_v2_m4_fu5.py" --scope all465 --device mps > "$LOG_DIR/06_m4_fu5.log" 2>&1
cat "$LOG_DIR/06_m4_fu5.log"

echo "=== ALL 6 POST-P1 USABILITY V2 STAGES COMPLETE ==="
