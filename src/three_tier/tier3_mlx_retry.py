#!/usr/bin/env python3
"""Stage 2 of ours_three_tier: MLX low/medium-temp retry ({0.25, 0.40, 0.55}) + Tier 1/2
filtering on segments where Tier-3a found no (faithful=Y & usable=Y) candidate.

Runs in 2 decoupled subprocess phases so MLX and PyTorch MPS never coexist:
  --phase mlx     Generate 3 candidates at temps [0.25, 0.40, 0.55] using frozen
                  Qwen3-4B-Base-mlx + exp_en_quant_multidomain_3k/adapter_best.
  --phase filter  Apply Tier 1 (symbolic + NCR>=0.08 + raw LaTeX cleanliness) and
                  Tier 2 (academic_deberta_verifier_best, 0.50/0.50/0.50), writing
                  three_tier/cache/{econ,md}_tier3_retry_cands.json.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
W = ROOT / "work"
P1 = W / "261117-英文经管HIP微调与双层解码"
P2 = W / "261117-跨学科定量实证语料扩充与微调"
P3 = W / "261117-学术版DeBERTa核查模型微调与实测"
TT_DIR = W / "261124-ACL2027保真改写论文补实验" / "three_tier"
CACHE_DIR = TT_DIR / "cache"

for p in (
    ROOT / "src" / "verifiers",
    P1 / "src" / "modeling",
    P1 / "src" / "eval",
    P2 / "src",
    P3 / "src",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

FORBIDDEN_NEW_LATEX = (r"\%", r"\[", r"\]", "<=q")
RETRY_TEMPS = [0.25, 0.40, 0.55]


def is_latex_clean(orig: str, cand: str) -> bool:
    for tok in FORBIDDEN_NEW_LATEX:
        if tok not in orig and tok in cand:
            return False
    return True


def parse_retry_needed(path: Path) -> List[Dict[str, Any]]:
    """Flexibly parse retry_needed JSON (list of dicts or dict wrapper)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        if "items" in raw and isinstance(raw["items"], list):
            rows = raw["items"]
        elif "segments" in raw and isinstance(raw["segments"], list):
            rows = raw["segments"]
        else:
            rows = [
                {"seg_idx": int(k), "text": v["text"] if isinstance(v, dict) else str(v)}
                for k, v in raw.items()
            ]
    else:
        rows = list(raw)

    norm: List[Dict[str, Any]] = []
    for r in rows:
        seg_idx = int(r["seg_idx"])
        txt = r.get("text") or r.get("source_text") or r.get("orig_seg") or r.get("seg_text")
        if not txt:
            raise ValueError(f"Missing segment text in retry record keys={list(r.keys())}")
        existing = set(r.get("existing_cands", []) or r.get("seen_cands", []) or [])
        norm.append({"seg_idx": seg_idx, "text": txt, "existing_cands": existing, "raw_meta": r})
    return norm


def phase_mlx(benches: Sequence[str]) -> None:
    import mlx.core as mx
    from fast_decoupled_eval import fast_batch_generate_units
    from mlx_lm import load
    from segment_decoder import DEFAULT_BASE_MODEL

    if mx.metal.is_available():
        mx.set_wired_limit(12 * 1024**3)
    mx.random.seed(20261126)

    v2_adapter = P2 / "checkpoints" / "exp_en_quant_multidomain_3k" / "adapter_best"
    model, tokenizer = load(str(DEFAULT_BASE_MODEL), adapter_path=str(v2_adapter))

    for bench in benches:
        need_p = CACHE_DIR / f"{bench}_tier3_retry_needed.json"
        if not need_p.exists():
            print(f"[mlx] skip {bench}: {need_p} not found", flush=True)
            continue
        items = parse_retry_needed(need_p)
        raw_out_p = CACHE_DIR / f"{bench}_tier3_retry_raw_mlx.json"
        if not items:
            raw_out_p.write_text(
                json.dumps({"bench": bench, "n_segments": 0, "mlx_wall_sec": 0.0, "items": []}, indent=2),
                encoding="utf-8",
            )
            print(f"[mlx] {bench}: 0 segments need retry", flush=True)
            continue

        t0 = time.time()
        texts = [x["text"] for x in items]
        grid, gen_tokens = fast_batch_generate_units(
            model,
            tokenizer,
            texts,
            RETRY_TEMPS,
            top_p=0.90,
            batch_size=32,
            label=f"{bench}_tier3_retry",
        )
        elapsed = round(time.time() - t0, 2)
        out_items = []
        for it, cands in zip(items, grid):
            out_items.append(
                {
                    "seg_idx": it["seg_idx"],
                    "text": it["text"],
                    "raw_cands": cands,
                    "temps": RETRY_TEMPS,
                    "existing_cands": sorted(it["existing_cands"]),
                }
            )
        raw_out_p.write_text(
            json.dumps(
                {
                    "bench": bench,
                    "n_segments": len(out_items),
                    "temps": RETRY_TEMPS,
                    "top_p": 0.90,
                    "mlx_wall_sec": elapsed,
                    "generated_tokens": gen_tokens,
                    "items": out_items,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(
            f"[mlx] {bench}: generated {len(out_items)}x{len(RETRY_TEMPS)} candidates in {elapsed}s (tokens={gen_tokens})",
            flush=True,
        )

    del model, tokenizer
    mx.clear_cache()
    gc.collect()


def phase_filter(benches: Sequence[str]) -> None:
    import torch
    from eval_perturbation_and_465 import CKPT_DIR, load_calibrated_thresholds
    from tier1_symbolic_en import check_tier1_segment
    from tier2_minicheck import MiniCheckBidirectionalVerifier

    cal_th = load_calibrated_thresholds()
    tf = cal_th["min_forward_prob"]
    tb = cal_th["min_backward_prob"]
    th = cal_th["min_harmonic_score"]
    acad_mc = MiniCheckBidirectionalVerifier(str(CKPT_DIR))

    for bench in benches:
        raw_p = CACHE_DIR / f"{bench}_tier3_retry_raw_mlx.json"
        if not raw_p.exists():
            print(f"[filter] skip {bench}: {raw_p} not found", flush=True)
            continue
        raw = json.loads(raw_p.read_text(encoding="utf-8"))
        items = raw["items"]
        t0 = time.time()

        # Tier 1 + NCR>=0.08 + LaTeX cleanliness + dedup
        t1_passed: List[List[Tuple[str, float, float]]] = []  # (cand, ncr, temp)
        flat_src: List[str] = []
        flat_cnd: List[str] = []
        flat_map: List[Tuple[int, int]] = []

        for i, it in enumerate(items):
            orig = it["text"]
            seen = set(it.get("existing_cands", []))
            seen.add(orig.strip())
            surv: List[Tuple[str, float, float]] = []
            for c, temp in zip(it["raw_cands"], it.get("temps", RETRY_TEMPS)):
                c_clean = (c or "").strip()
                if not c_clean or c_clean in seen:
                    continue
                if not is_latex_clean(orig, c_clean):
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
                    seen.add(c_clean)
                    surv.append((c_clean, float(chk["net_change_rate"]), float(temp)))
            t1_passed.append(surv)
            for j, (c_txt, _, _) in enumerate(surv):
                flat_src.append(orig)
                flat_cnd.append(c_txt)
                flat_map.append((i, j))

        # Tier 2 Academic DeBERTa bidirectional scoring
        t2_scores: Dict[Tuple[int, int], Dict[str, Any]] = {}
        if flat_cnd:
            order = sorted(range(len(flat_cnd)), key=lambda idx: len(flat_src[idx]) + len(flat_cnd[idx]))
            bsz = 16
            for start in range(0, len(order), bsz):
                sub_idx = order[start : start + bsz]
                sub_src = [flat_src[idx] for idx in sub_idx]
                sub_cnd = [flat_cnd[idx] for idx in sub_idx]
                fp_c = acad_mc.score_pairs(sub_src, sub_cnd, batch_size=bsz)
                bp_c = acad_mc.score_pairs(sub_cnd, sub_src, batch_size=bsz)
                for idx, fp, bp in zip(sub_idx, fp_c, bp_c):
                    harm = 2.0 * fp * bp / max(fp + bp, 1e-8)
                    ok = (fp >= tf) and (bp >= tb) and (harm >= th)
                    t2_scores[flat_map[idx]] = {
                        "passed": bool(ok),
                        "fwd": round(float(fp), 4),
                        "bwd": round(float(bp), 4),
                        "harm": round(float(harm), 4),
                    }
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()

        by_seg: Dict[str, Any] = {}
        out_items: List[Dict[str, Any]] = []
        n_with_legal = 0
        tot_legal = 0
        for i, it in enumerate(items):
            legal_cands = []
            for j, (c_txt, ncr, temp) in enumerate(t1_passed[i]):
                t2 = t2_scores[(i, j)]
                if t2["passed"]:
                    legal_cands.append(
                        {
                            "text": c_txt,
                            "ncr": round(ncr, 4),
                            "net_change_rate": round(ncr, 4),
                            "temp": temp,
                            "fwd": t2["fwd"],
                            "bwd": t2["bwd"],
                            "harm": t2["harm"],
                        }
                    )
            if legal_cands:
                n_with_legal += 1
                tot_legal += len(legal_cands)
            rec = {
                "seg_idx": it["seg_idx"],
                "text": it["text"],
                "source_text": it["text"],
                "raw_cands": it["raw_cands"],
                "t12_cands": legal_cands,
                "legal_cands": legal_cands,
            }
            out_items.append(rec)
            by_seg[str(it["seg_idx"])] = rec

        out_p = CACHE_DIR / f"{bench}_tier3_retry_cands.json"
        filter_sec = round(time.time() - t0, 2)
        mlx_sec = float(raw.get("mlx_wall_sec", 0.0))
        payload = {
            "bench": bench,
            "n_retry_segments": len(items),
            "n_segments_with_legal_cands": n_with_legal,
            "total_legal_cands": tot_legal,
            "temps": RETRY_TEMPS,
            "thresholds": cal_th,
            "mlx_wall_sec": mlx_sec,
            "filter_wall_sec": filter_sec,
            "wall_sec": round(mlx_sec + filter_sec, 2),
            "items": out_items,
            "by_seg_idx": by_seg,
        }
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[filter] {bench}: {n_with_legal}/{len(items)} segments yielded {tot_legal} Tier-1+2 legal retry cands "
            f"(filter={payload['filter_wall_sec']}s) -> {out_p}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("mlx", "filter"), required=True)
    parser.add_argument("--benches", nargs="+", default=["econ", "md"])
    args = parser.parse_args()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if args.phase == "mlx":
        phase_mlx(args.benches)
    else:
        phase_filter(args.benches)


if __name__ == "__main__":
    main()
