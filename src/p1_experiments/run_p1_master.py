#!/usr/bin/env python3
"""Idempotent, checkpoint-resumable master orchestrator for P1-1 + P1-2 on Apple M4 (24 GB).

Overlaps network download of `Qwen/Qwen3-4B` (background thread, 0% GPU) with M4 GPU training
of Stages 1-2, then joins download cleanly before Stage 3 (zero GPU contention, zero idle GPU):
  Stage 0: Verify encoder caches (`deberta-v3-large`, `ModernBERT-large`) & launch async `Qwen/Qwen3-4B` download
  Stage 1: Multi-seed Indep RoBERTa (seeds 101, 202) -- skips if already trained
  Stage 2: Heterogeneous Indep Detectors (`deberta-v3-large` + `ModernBERT-large`, 1,440 pairs)
  [Wait for async `Qwen/Qwen3-4B` download thread]
  Stage 3: Matched `Qwen3-4B-Instruct` LoRA training (476 steps, MLX `.venv-mlx`) + 465-para & 390-human decoding
  Stage 4: `Qwen3-4B-Instruct` Stage 1+2 (DeBERTa) + Stage 3a/3b (Read-Only DeepSeek Critic) + Gemini Judge
  Stage 4b: Intermediate P1 Detector Suite Eval (P1-1 + all Indep hetero/multi-seed ready!)
  Stage 5: Heterogeneous Retrained Detectors (`deberta-v3-large` + `ModernBERT-large`, 3,521+720 pairs)
  Stage 6: Multi-seed Retrained RoBERTa (seeds 101, 202) + Final Unified Eval
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
VENV_PY = str(ROOT / ".venv/bin/python")
MLX_PY = str(ROOT / ".venv-mlx/bin/python")
EXP24 = ROOT / "data/results"
P1_SRC = EXP24 / "p1_experiments/src"
P1_DET = EXP24 / "p1_experiments/detectors"
DET_SRC = EXP24 / "detectors/src"


def run_step(label: str, cmd: list[str], extra_env: dict[str, str] | None = None) -> None:
    env = os.environ.copy()
    env.setdefault("TQDM_DISABLE", "1")
    env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    if extra_env:
        env.update(extra_env)
    t0 = time.time()
    print(f"\n================ [MASTER START] {label} ================", flush=True)
    r = subprocess.run(cmd, cwd=str(ROOT), env=env)
    print(f"================ [MASTER END]   {label} rc={r.returncode} ({time.time()-t0:.1f}s) ================", flush=True)
    if r.returncode != 0:
        raise RuntimeError(f"Step failed: {label} (rc={r.returncode})")


def ensure_encoders_cached() -> None:
    from huggingface_hub import snapshot_download

    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    for mid, allow in (
        ("microsoft/deberta-v3-large", ["*.json", "*.safetensors", "*.bin", "spm.model", "tokenizer*"]),
        ("answerdotai/ModernBERT-large", ["*.json", "*.safetensors", "tokenizer*"]),
    ):
        print(f"[MASTER] verifying cache for {mid}...", flush=True)
        try:
            snapshot_download(repo_id=mid, allow_patterns=allow, local_files_only=True)
        except Exception:
            os.environ["HF_HUB_OFFLINE"] = "0"
            snapshot_download(repo_id=mid, allow_patterns=allow)


def start_qwen_download_thread() -> tuple[threading.Thread, dict[str, str | None]]:
    state: dict[str, str | None] = {"error": None, "path": None}

    def _bg() -> None:
        from huggingface_hub import snapshot_download

        t0 = time.time()
        print("[MASTER BG-DL] verifying local cache for Qwen/Qwen3-4B...", flush=True)
        try:
            p = snapshot_download(
                repo_id="Qwen/Qwen3-4B",
                allow_patterns=["*.json", "*.safetensors", "vocab.json", "merges.txt", "tokenizer*"],
                local_files_only=True,
            )
            state["path"] = p
            print(f"[MASTER BG-DL] Qwen/Qwen3-4B local cache READY in {time.time()-t0:.1f}s -> {p}", flush=True)
            return
        except Exception:
            pass
        print("[MASTER BG-DL] starting background download for Qwen/Qwen3-4B...", flush=True)
        try:
            os.environ["HF_HUB_OFFLINE"] = "0"
            p = snapshot_download(
                repo_id="Qwen/Qwen3-4B",
                allow_patterns=["*.json", "*.safetensors", "vocab.json", "merges.txt", "tokenizer*"],
            )
            state["path"] = p
            print(f"[MASTER BG-DL] Qwen/Qwen3-4B download COMPLETE in {time.time()-t0:.1f}s -> {p}", flush=True)
        except Exception as exc:
            state["error"] = f"{type(exc).__name__}: {exc}"
            print(f"[MASTER BG-DL] Qwen/Qwen3-4B download FAILED: {state['error']}", flush=True)

    th = threading.Thread(target=_bg, name="qwen3_4b_dl", daemon=False)
    th.start()
    return th, state


def main() -> None:
    ensure_encoders_cached()
    # Overlap Qwen/Qwen3-4B (~8 GB) download with M4 GPU training of Stages 1 & 2!
    qwen_th, qwen_state = start_qwen_download_thread()

    # Stage 1: Multi-seed Indep RoBERTa (skip if already trained)
    for seed in (101, 202):
        ck = P1_DET / "checkpoints" / f"indep_roberta_large_s{seed}"
        sp = P1_DET / "main" / f"indep_roberta_s{seed}_training.json"
        if not ((ck / "config.json").exists() and sp.exists()):
            run_step(
                f"Indep RoBERTa seed={seed}",
                [
                    VENV_PY, str(DET_SRC / "train_indep_detector.py"),
                    "--model_id", "FacebookAI/roberta-large",
                    "--epochs", "3", "--batch_size", "4", "--grad_accum", "4", "--grad_ckpt",
                    "--seed", str(seed), "--skip_inventory_score",
                    "--out_dir", str(ck), "--summary_path", str(sp),
                ],
                {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
            )

    # Stage 2: Heterogeneous Indep Detectors (DeBERTa-v3-Large + ModernBERT-Large)
    for mid, slot, lr, gc_flag in (
        ("microsoft/deberta-v3-large", "indep_deberta_v3_large", "1.5e-5", True),
        ("answerdotai/ModernBERT-large", "indep_modernbert_large", "3.0e-5", False),
    ):
        ck = P1_DET / "checkpoints" / slot
        sp = P1_DET / "main" / f"{slot}_training.json"
        if not ((ck / "config.json").exists() and sp.exists()):
            cmd = [
                VENV_PY, str(DET_SRC / "train_indep_detector.py"),
                "--model_id", mid,
                "--epochs", "3", "--batch_size", "4", "--grad_accum", "4", "--lr", lr,
                "--seed", "42", "--skip_inventory_score",
                "--out_dir", str(ck), "--summary_path", str(sp),
            ]
            if gc_flag:
                cmd.append("--grad_ckpt")
            run_step(f"Hetero Indep {slot}", cmd, {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})

    # Join Qwen/Qwen3-4B download before starting Stage 3 (retry once if transient network error)
    print("[MASTER] waiting for Qwen/Qwen3-4B background download thread...", flush=True)
    qwen_th.join()
    if qwen_state["error"]:
        print("[MASTER] retrying Qwen/Qwen3-4B download once...", flush=True)
        qwen_th2, qwen_state2 = start_qwen_download_thread()
        qwen_th2.join()
        if qwen_state2["error"]:
            raise RuntimeError(f"Qwen/Qwen3-4B download failed: {qwen_state2['error']}")

    # Stage 3: P1-1 Matched Qwen3-4B-Instruct LoRA training + decoding (MLX)
    stage3_done = (
        EXP24 / "p1_experiments/instruct_lora/raw_segment_cands/twosided_human_md_instruct_seg_cands.json"
    ).exists()
    if not stage3_done:
        run_step(
            "P1-1 Qwen3-4B-Instruct LoRA Train + Decode (MLX)",
            [MLX_PY, str(P1_SRC / "run_p1_instruct_lora.py")],
            {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        )
    else:
        print("[MASTER] Stage 3 already COMPLETE (all 6 Instruct-LoRA decode outputs present), skipping.", flush=True)

    # Stage 4: P1-1 Stage 2 DeBERTa + Stage 3a/3b Read-Only Critic + Gemini Judge
    stage4_done = (
        EXP24 / "p1_experiments/instruct_lora/results/p1_instruct_pipeline_summary.json"
    ).exists()
    if not stage4_done:
        run_step(
            "P1-1 Instruct LoRA Stage 2 + Stage 3 Critic + Gemini Judge",
            [VENV_PY, str(P1_SRC / "eval_p1_instruct_pipeline.py")],
            {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        )
    else:
        print("[MASTER] Stage 4 already COMPLETE (p1_instruct_pipeline_summary.json present), skipping.", flush=True)

    # Stage 4b: Intermediate P1 Detector Suite Eval (P1-1 + Indep Hetero + Indep Multi-seed)
    run_step(
        "Intermediate P1 Detector Suite Eval",
        [VENV_PY, str(P1_SRC / "run_p1_hetero_detectors.py"), "--mode", "eval_only"],
        {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
    )

    # Stage 4c: Usability v2 (Matched Qwen3-4B-Base LoRA M4 + 125 cleaned & 169 retry segs + Full 465 FU@5)
    v2_report = EXP24 / "usability_v2" / "results" / "v2_m4_fu5_all465.json"
    if not v2_report.exists():
        run_step(
            "Usability v2 (Base-LoRA M4 + Full 465 Recovery + FU@5)",
            ["bash", str(EXP24 / "usability_v2" / "run_v2_after_p1.sh"), "--force"],
            {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        )

    # Stage 5 & 6 (Optional extra adaptive hetero/multi-seed detectors): skipped by default per user Option 1.
    # Re-enable with `--include-adaptive-extra` if ever needed.
    if "--include-adaptive-extra" in sys.argv:
        run_step(
            "Hetero Retrained Detectors (DeBERTa-v3-Large + ModernBERT-Large)",
            [VENV_PY, str(P1_SRC / "run_p1_hetero_detectors.py"), "--mode", "train_hetero"],
            {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        )
        run_step(
            "Multi-seed Retrained RoBERTa (seeds 101, 202) + Final Eval",
            [VENV_PY, str(P1_SRC / "run_p1_hetero_detectors.py"), "--mode", "train_adaptive_seeds"],
            {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        )
    else:
        print("[MASTER] Stages 5-6 skipped by default (Option 1: stop cleanly after Stage 4b + Stage 4c).", flush=True)


if __name__ == "__main__":
    main()
