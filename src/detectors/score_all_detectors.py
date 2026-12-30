#!/usr/bin/env python3
"""Merge existing detector caches and score missing texts for:
- desklib_academic (desklib/ai-text-detector-academic-v1.01)
- radar_vicuna (TrustSafeAI/RADAR-Vicuna-7B)
- fast_detectgpt (openai-community/gpt2-xl, appendix baseline)
- indomain_roberta_large (local checkpoint trained on 3,521 four-discipline pairs)

Always loads one model at a time, writes to detectors/results/score_cache/det_<slot>.json,
and frees MPS memory after each detector.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from text_inventory import (  # noqa: E402
    AV,
    CACHE_DIR,
    DET_DIR,
    GT,
    MD,
    V1,
    collect_all_texts,
    load_score_cache,
    save_score_cache,
)

sys.path.insert(0, str(V1 / "src" / "eval"))
from detectors_en import (  # noqa: E402
    DesklibAcademicDetector,
    FastDetectGPTAnalyticalDetector,
    SequenceClassificationDetector,
)

LEGACY_CACHE_DIRS = (
    V1 / "results" / "score_cache",
    MD / "results" / "score_cache",
    AV / "results" / "score_cache",
    GT / "main" / "score_cache",
)


def clear_mps() -> None:
    gc.collect()
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def merge_legacy_cache(slot: str, default_model_id: str, default_family: str) -> Dict[str, Any]:
    cache = load_score_cache(slot, default_model_id, default_family)
    before = len(cache["scores"])
    for d in LEGACY_CACHE_DIRS:
        p = d / f"det_{slot}.json"
        if p.exists():
            old = json.loads(p.read_text(encoding="utf-8"))
            for k, v in old.get("scores", {}).items():
                cache["scores"].setdefault(k, float(v))
    after = len(cache["scores"])
    if after > before or not (CACHE_DIR / f"det_{slot}.json").exists():
        save_score_cache(slot, cache)
    print(f"[merge {slot}] before={before} after={after}", flush=True)
    return cache


def score_missing_with_detector(
    slot: str,
    det: Any,
    cache: Dict[str, Any],
    inventory: Dict[str, str],
    batch_size: int = 8,
    save_every: int = 400,
) -> None:
    todo = [(k, t) for k, t in inventory.items() if k not in cache["scores"]]
    print(f"[score {slot}] inventory={len(inventory)} cached={len(cache['scores'])} todo={len(todo)}", flush=True)
    if not todo:
        return
    t0 = time.time()
    for start in range(0, len(todo), save_every):
        sub = todo[start : start + save_every]
        keys = [k for k, _ in sub]
        texts = [t for _, t in sub]
        scores = det.score_texts(texts, batch_size=batch_size)
        for k, s in zip(keys, scores):
            cache["scores"][k] = float(s)
        save_score_cache(slot, cache)
        clear_mps()
        done = min(start + save_every, len(todo))
        print(f"  [{slot}] {done}/{len(todo)} elapsed={time.time() - t0:.1f}s", flush=True)
    del det
    clear_mps()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--slots",
        nargs="+",
        default=[
            "desklib_academic",
            "radar_vicuna",
            "fast_detectgpt",
            "indomain_roberta_large",
            "adaptive_roberta_large",
            "indep_roberta_large",
        ],
    )
    args = parser.parse_args()

    inventory = collect_all_texts(include_baselines=True)
    print(f"[inventory] unique texts={len(inventory)}", flush=True)

    for slot in args.slots:
        if slot == "desklib_academic":
            cache = merge_legacy_cache(
                "desklib_academic",
                "desklib/ai-text-detector-academic-v1.01",
                "deberta-v3-large-supervised-academic",
            )
            if any(k not in cache["scores"] for k in inventory):
                det = DesklibAcademicDetector(model_id="desklib/ai-text-detector-academic-v1.01")
                score_missing_with_detector(slot, det, cache, inventory, batch_size=8)

        elif slot == "radar_vicuna":
            cache = merge_legacy_cache(
                "radar_vicuna",
                "TrustSafeAI/RADAR-Vicuna-7B",
                "roberta-large-adversarial-radar",
            )
            if any(k not in cache["scores"] for k in inventory):
                det = SequenceClassificationDetector(
                    model_id="TrustSafeAI/RADAR-Vicuna-7B",
                    name="radar_vicuna",
                    family="roberta-large-adversarial-radar",
                    ai_label_index=0,
                )
                score_missing_with_detector(slot, det, cache, inventory, batch_size=12)

        elif slot == "fast_detectgpt":
            cache = merge_legacy_cache(
                "fast_detectgpt",
                "openai-community/gpt2-xl",
                "zero-shot-conditional-probability-curvature",
            )
            if any(k not in cache["scores"] for k in inventory):
                det = FastDetectGPTAnalyticalDetector(model_id="openai-community/gpt2-xl")
                score_missing_with_detector(slot, det, cache, inventory, batch_size=1, save_every=250)

        elif slot in ("indomain_roberta_large", "adaptive_roberta_large", "indep_roberta_large"):
            ckpt_map = {
                "indomain_roberta_large": (
                    DET_DIR / "checkpoints" / "indomain_roberta_large_best",
                    "roberta-large-indomain-supervised-3521pairs",
                ),
                "adaptive_roberta_large": (
                    DET_DIR / "checkpoints" / "adaptive_roberta_large_best",
                    "roberta-large-adaptive-supervised-3521pairs+720rewrites",
                ),
                "indep_roberta_large": (
                    DET_DIR / "checkpoints" / "indep_roberta_large_best",
                    "roberta-large-independent-longcat25-1440pairs",
                ),
            }
            ckpt_dir, fam = ckpt_map[slot]
            if not (ckpt_dir / "config.json").exists():
                print(f"[skip] {slot}: checkpoint not ready at {ckpt_dir}", flush=True)
                continue
            cache = load_score_cache(slot, str(ckpt_dir), fam)
            if any(k not in cache["scores"] for k in inventory):
                det = SequenceClassificationDetector(
                    model_id=str(ckpt_dir),
                    name=slot,
                    family=fam,
                    ai_label_index=1,
                    max_length=512,
                )
                score_missing_with_detector(slot, det, cache, inventory, batch_size=12)
        else:
            raise ValueError(f"Unknown slot: {slot}")


if __name__ == "__main__":
    main()
