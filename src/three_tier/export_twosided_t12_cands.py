#!/usr/bin/env python3
"""Filter the 390 two-sided test human MLX candidate pool through Tier 1 (symbolic +
NCR>=0.08 + raw LaTeX cleanliness) and Tier 2 Academic DeBERTa (0.50/0.50/0.50),
exporting `three_tier/cache/twosided_human_{econ,md}_t12_cands.json` in exact schema
compatibility with `econ_t12_survivors.json` for `@baselines` Tier-3a/3b handoff.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
W = ROOT / "work"
P1 = W / "261117-英文经管HIP微调与双层解码"
P2 = W / "261117-跨学科定量实证语料扩充与微调"
P3 = W / "261117-学术版DeBERTa核查模型微调与实测"
EXP24 = W / "261124-ACL2027保真改写论文补实验"
DET_DIR = EXP24 / "detectors"
TT_DIR = EXP24 / "three_tier"
CACHE_DIR = TT_DIR / "cache"
TMP_DIR = DET_DIR / "results" / "_twosided_tmp"

for p in (
    TT_DIR / "src",
    DET_DIR / "src",
    ROOT / "src" / "verifiers",
    P1 / "src" / "modeling",
    P1 / "src" / "eval",
    P2 / "src",
    P3 / "src",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_perturbation_and_465 import CKPT_DIR, load_calibrated_thresholds  # noqa: E402
from gen_twosided_human import load_human_items  # noqa: E402
from phase1_tier3a_select import has_new_raw_latex  # noqa: E402
from tier1_symbolic_en import check_tier1_segment  # noqa: E402
from tier2_minicheck import MiniCheckBidirectionalVerifier  # noqa: E402


def main() -> None:
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    items = load_human_items()
    raw = json.loads((TMP_DIR / "raw_seg_cands.json").read_text(encoding="utf-8"))
    all_spans: List[List[int]] = raw["spans"]
    all_segs: List[str] = raw["flat_segs"]
    all_grid: List[List[str]] = raw["cand_grid"]
    total_mlx_sec = float(raw.get("mlx_wall_sec", 0.0))

    cal = load_calibrated_thresholds()
    tf, tb, th = cal["min_forward_prob"], cal["min_backward_prob"], cal["min_harmonic_score"]
    acad_mc = MiniCheckBidirectionalVerifier(str(CKPT_DIR))

    # Tier 1 + dedup + raw LaTeX cleanliness
    t1_surv: List[List[Tuple[str, float]]] = []
    flat_src: List[str] = []
    flat_cnd: List[str] = []
    flat_map: List[Tuple[int, int]] = []
    latex_filtered_per_seg: List[int] = []

    for i, orig in enumerate(all_segs):
        seen = {orig.strip()}
        surv: List[Tuple[str, float]] = []
        lf = 0
        for c in all_grid[i]:
            c_clean = (c or "").strip()
            if not c_clean or c_clean in seen:
                continue
            seen.add(c_clean)
            if has_new_raw_latex(orig, c_clean):
                lf += 1
                continue
            chk = check_tier1_segment(
                orig,
                c_clean,
                min_len_ratio=0.70,
                max_len_ratio=1.32,
                strict_acronyms=False,
                forbid_ai_cliches=True,
            )
            if chk["passed"] and chk["net_change_rate"] >= 0.08:
                surv.append((c_clean, float(chk["net_change_rate"])))
        t1_surv.append(surv)
        latex_filtered_per_seg.append(lf)
        for j, (c_txt, _) in enumerate(surv):
            flat_src.append(orig)
            flat_cnd.append(c_txt)
            flat_map.append((i, j))

    # Tier 2 Academic DeBERTa
    t2_scores: Dict[Tuple[int, int], Dict[str, Any]] = {}
    if flat_cnd:
        order = sorted(range(len(flat_cnd)), key=lambda idx: len(flat_src[idx]) + len(flat_cnd[idx]))
        bsz = 16
        for st in range(0, len(order), bsz):
            sub_idx = order[st : st + bsz]
            fp_c = acad_mc.score_pairs([flat_src[k] for k in sub_idx], [flat_cnd[k] for k in sub_idx], batch_size=bsz)
            bp_c = acad_mc.score_pairs([flat_cnd[k] for k in sub_idx], [flat_src[k] for k in sub_idx], batch_size=bsz)
            for k, fp, bp in zip(sub_idx, fp_c, bp_c):
                harm = 2.0 * fp * bp / max(fp + bp, 1e-8)
                t2_scores[flat_map[k]] = {
                    "passed": (fp >= tf) and (bp >= tb) and (harm >= th),
                    "fwd": round(float(fp), 5),
                    "bwd": round(float(bp), 5),
                    "harm": round(float(harm), 5),
                }
            if torch.backends.mps.is_available() and (st // bsz) % 6 == 0:
                torch.mps.empty_cache()

    all_t12: List[List[Dict[str, Any]]] = []
    for i in range(len(all_segs)):
        legal = []
        for j, (c_txt, ncr) in enumerate(t1_surv[i]):
            t2 = t2_scores[(i, j)]
            if t2["passed"]:
                legal.append(
                    {
                        "text": c_txt,
                        "ncr": round(ncr, 4),
                        "fwd": t2["fwd"],
                        "bwd": t2["bwd"],
                        "harm": t2["harm"],
                    }
                )
        legal.sort(key=lambda x: (-x["ncr"], -x["harm"]))
        all_t12.append(legal)

    # Split cleanly into econ (first 150) and md (next 240) with 0-based local spans
    for bench, p_start, p_end in (("econ", 0, 150), ("md", 150, 390)):
        sub_items = items[p_start:p_end]
        seg_start = all_spans[p_start][0]
        seg_end = all_spans[p_end - 1][1]
        local_spans = [[s - seg_start, e - seg_start] for s, e in all_spans[p_start:p_end]]
        local_segs = all_segs[seg_start:seg_end]
        local_t12 = all_t12[seg_start:seg_end]
        n_lf = sum(latex_filtered_per_seg[seg_start:seg_end])
        n_with = sum(1 for x in local_t12 if x)
        prop_mlx = round(total_mlx_sec * len(local_segs) / max(len(all_segs), 1), 2)
        out_p = CACHE_DIR / f"twosided_human_{bench}_t12_cands.json"
        payload = {
            "bench": bench,
            "n_paras": len(sub_items),
            "n_segs": len(local_segs),
            "n_segs_with_t12": n_with,
            "total_t12_cands": sum(len(x) for x in local_t12),
            "spans": local_spans,
            "flat_segs": local_segs,
            "t12_per_seg": local_t12,
            "n_latex_filtered": n_lf,
            "base_mlx_wall_sec": prop_mlx,
            "filter_wall_sec": round(time.time() - t0, 2),
            "thresholds": {"fwd": tf, "bwd": tb, "harm": th},
            "items": [
                {
                    "eval_id": x["eval_id"],
                    "subset": x["subset"],
                    "discipline": x["discipline"],
                    "input_text": x["input_text"],
                }
                for x in sub_items
            ],
        }
        out_p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        print(
            f"[export twosided {bench}] paras={len(sub_items)} segs={len(local_segs)} "
            f"with_t12={n_with}/{len(local_segs)} ({n_with/len(local_segs)*100:.1f}%) "
            f"total_cands={payload['total_t12_cands']} latex_filt={n_lf} -> {out_p}",
            flush=True,
        )


if __name__ == "__main__":
    main()
