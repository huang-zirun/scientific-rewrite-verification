#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compute dual-backbone BERTScore-F1 and AUROC (faithful vs. each corruption type)
on `perturbation_430_pairs.jsonl` using `NativeBERTScoreEN`.

Backbones:
  1. FacebookAI/roberta-large (layer 17)
  2. microsoft/deberta-xlarge-mnli (layer 40)
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
P1_EVAL = ROOT / "supporting" / "econ_hip_v1" / "src" / "eval"
if str(P1_EVAL) not in sys.path:
    sys.path.insert(0, str(P1_EVAL))

from metrics_en import NativeBERTScoreEN  # noqa: E402

IN_PATH = ROOT / "data" / "results" / "results" / "perturbation_430_pairs.jsonl"
OUT_DIR = ROOT / "data" / "results" / "baselines" / "results"

BACKBONES: List[Tuple[str, str, int]] = [
    ("roberta_large_L17", "FacebookAI/roberta-large", 17),
    ("deberta_xlarge_mnli_L40", "microsoft/deberta-xlarge-mnli", 40),
]

CORRUPTION_CATS = [
    "numeric_cross_swap_same_multiset",
    "minus_sign_drop",
    "locator_or_star_shift",
    "scope_polarity_drop",
    "propositional_inversion",
    "entity_role_swap_same_lexicon",
]


def exact_auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact Mann-Whitney U AUROC where label=1 is faithful (higher BERTScore expected)."""
    # Vectorized pairwise comparison
    diff = pos_scores[:, None] - neg_scores[None, :]
    wins = (diff > 0).sum() + 0.5 * (diff == 0).sum()
    return float(wins / (len(pos_scores) * len(neg_scores)))


def bootstrap_auroc(
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
    n_boot: int = 10000,
    seed: int = 20261124,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    point = exact_auroc(pos_scores, neg_scores)
    n_pos, n_neg = len(pos_scores), len(neg_scores)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        p_idx = rng.integers(0, n_pos, size=n_pos)
        n_idx = rng.integers(0, n_neg, size=n_neg)
        boots[b] = exact_auroc(pos_scores[p_idx], neg_scores[n_idx])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "auroc": round(point, 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(ln) for ln in IN_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"Loaded {len(rows)} pairs from {IN_PATH}", flush=True)

    cands = [r["candidate"] for r in rows]
    srcs = [r["source"] for r in rows]

    pair_scores: Dict[str, List[float]] = {}
    summary: Dict[str, Any] = {
        "input_path": str(IN_PATH),
        "n_pairs": len(rows),
        "positive_class": "faithful_high_restruct",
        "score_direction": "higher_bertscore_f1_predicts_faithful",
        "bootstrap_resamples": 10000,
        "backbones": {},
    }

    for bname, model_id, layer in BACKBONES:
        bt0 = time.time()
        print(f"[BERTScore] Loading {model_id} (layer {layer})...", flush=True)
        scorer = NativeBERTScoreEN(model_id=model_id, num_layers=layer)
        _, _, f1_list = scorer.score(cands, srcs, batch_size=16)
        pair_scores[bname] = [round(float(x), 6) for x in f1_list]
        del scorer
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        gc.collect()

        by_cat: Dict[str, List[float]] = defaultdict(list)
        for r, sc in zip(rows, f1_list):
            by_cat[r["category"]].append(float(sc))

        cat_stats: Dict[str, Any] = {}
        for cat in ["faithful_high_restruct"] + CORRUPTION_CATS:
            arr = np.asarray(by_cat[cat], dtype=np.float64)
            cat_stats[cat] = {
                "n": int(len(arr)),
                "mean_f1": round(float(arr.mean()), 4),
                "std_f1": round(float(arr.std(ddof=1)), 4),
                "median_f1": round(float(np.median(arr)), 4),
                "min_f1": round(float(arr.min()), 4),
                "max_f1": round(float(arr.max()), 4),
                "pass_rate_at_0.85": round(float((arr >= 0.85).mean()), 4),
                "pass_rate_at_0.90": round(float((arr >= 0.90).mean()), 4),
                "pass_rate_at_0.95": round(float((arr >= 0.95).mean()), 4),
            }

        pos_arr = np.asarray(by_cat["faithful_high_restruct"], dtype=np.float64)
        auroc_vs: Dict[str, Any] = {}
        all_neg: List[float] = []
        for idx, cat in enumerate(CORRUPTION_CATS):
            neg_arr = np.asarray(by_cat[cat], dtype=np.float64)
            all_neg.extend(by_cat[cat])
            auroc_vs[cat] = bootstrap_auroc(pos_arr, neg_arr, n_boot=10000, seed=20261124 + idx)

        auroc_vs["all_corrupted_pooled"] = bootstrap_auroc(
            pos_arr, np.asarray(all_neg, dtype=np.float64), n_boot=10000, seed=20261199
        )

        summary["backbones"][bname] = {
            "model_id": model_id,
            "num_layers": layer,
            "elapsed_sec": round(time.time() - bt0, 2),
            "categories": cat_stats,
            "auroc_faithful_vs_error": auroc_vs,
        }
        print(f"[BERTScore] {bname} done in {time.time() - bt0:.1f}s", flush=True)

    pairs_out = OUT_DIR / "perturbation_430_bertscore_pairs.jsonl"
    with pairs_out.open("w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            rec = dict(r)
            for bname, _, _ in BACKBONES:
                rec[f"bertscore_f1_{bname}"] = pair_scores[bname][i]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary["total_elapsed_sec"] = round(time.time() - t0, 2)
    out_json = OUT_DIR / "perturbation_430_bertscore_auroc.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary["backbones"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
