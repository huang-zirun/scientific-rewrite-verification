#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Retrain matched `Qwen3-4B-Base` LoRA on Apple M4 (24 GB, MLX) for `usability_v2` full-465 recovery.

Reuses the exact 3,521-pair cross-disciplinary dataset, `<source_text>...<target_text>` format,
LoRA rank=128/alpha=128/dropout=0.05, effective batch=8 (bs=1 x grad_accum=8 + grad_ckpt),
lr=5e-5, warmup=5%, cosine decay, 476 steps, seed=20261117 from `run_p1_instruct_lora.py`.

Skips automatically if either original `exp_en_quant_multidomain_3k/adapter_best/adapters.safetensors`
or `usability_v2/checkpoints/base_lora_m4/adapter_best/adapters.safetensors` already exists.
Run with `.venv-mlx/bin/python` ONLY when M4 GPU is idle.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
P2_ADAPTER = ROOT / "supporting" / "multidomain_v2" / "checkpoints" / "exp_en_quant_multidomain_3k" / "adapter_best"
V2_BASE_CKPT = ROOT / "data" / "results" / "usability_v2" / "checkpoints" / "base_lora_m4"
P1_SRC = ROOT / "data" / "results" / "p1_experiments" / "src"

if str(P1_SRC) not in sys.path:
    sys.path.insert(0, str(P1_SRC))

from run_p1_instruct_lora import train_instruct_lora  # noqa: E402


def resolve_qwen3_4b_base() -> str:
    local_mlx = ROOT / "models" / "Qwen3-4B-Base-mlx"
    if (local_mlx / "config.json").exists():
        return str(local_mlx)
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3-4B-Base" / "snapshots"
    if hf_hub.exists():
        snaps = sorted([p for p in hf_hub.iterdir() if (p / "config.json").exists()])
        if snaps:
            return str(snaps[-1])
    raise FileNotFoundError(
        "Qwen/Qwen3-4B-Base snapshot not found locally. Wait for background download (/tmp/dl_qwen3_4b_base.log) to finish."
    )


def main() -> None:
    if (P2_ADAPTER / "adapters.safetensors").exists():
        print(f"[Base-LoRA] Original adapter already exists at {P2_ADAPTER}, skipping retrain.", flush=True)
        return
    model_path = resolve_qwen3_4b_base()
    print(f"[Base-LoRA M4] Using base model: {model_path}", flush=True)
    best_dir = train_instruct_lora(
        model_id=model_path,
        out_root=V2_BASE_CKPT,
        batch_size=1,
        grad_accum=8,
        total_steps=476,
        eval_every=240,
        lr=5e-5,
        seed=20261117,
        skip_step0_eval=True,
    )
    print(f"[Base-LoRA M4] Ready -> {best_dir}", flush=True)


if __name__ == "__main__":
    main()
