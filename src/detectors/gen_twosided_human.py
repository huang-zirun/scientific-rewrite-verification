#!/usr/bin/env python3
"""Generate Two-Sided Human-Rewrite Control outputs (Shill & Nandi 2026) using our exact
frozen local pipeline (v2 Qwen3-4B-Base LoRA + Academic DeBERTa Verifier + Targeted Retry).

Rewrites:
- 150 pre-2022 econ test human paragraphs (frozen_test_en.jsonl -> human_text)
- 240 pre-2022 multidomain test human paragraphs (test_quant_multidomain_en.jsonl -> human_text)

Outputs:
- data/results/detectors/twosided_human_econ_ours_frozen.jsonl
- data/results/detectors/twosided_human_md_ours_frozen.jsonl
- data/results/detectors/twosided_human_ours_stats.json

Uses the exact same 4 decoupled phases (mlx_init -> decode_pass1 -> mlx_retry -> decode_final)
so MLX and PyTorch MPS never coexist in unified memory.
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

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
W = ROOT / "work"
P1 = W / "261117-英文经管HIP微调与双层解码"
P2 = W / "261117-跨学科定量实证语料扩充与微调"
P3 = W / "261117-学术版DeBERTa核查模型微调与实测"
DET = W / "261124-ACL2027保真改写论文补实验" / "detectors"
TMP_DIR = DET / "main" / "_twosided_tmp"

for p in (
    ROOT / "src" / "verifiers",
    P1 / "src" / "modeling",
    P1 / "src" / "eval",
    P2 / "src",
    P3 / "src",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def save_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_human_items() -> List[Dict[str, Any]]:
    econ_rows = load_jsonl(P1 / "data" / "frozen_test_en.jsonl")
    md_rows = load_jsonl(P2 / "data" / "test_quant_multidomain_en.jsonl")
    items: List[Dict[str, Any]] = []
    for i, r in enumerate(econ_rows):
        items.append(
            {
                "bench": "econ",
                "eval_id": r.get("sample_id", f"ECON_HUMAN_{i:04d}"),
                "subset": "HUMAN",
                "discipline": "econ_fin",
                "input_text": r["human_text"],
            }
        )
    for i, r in enumerate(md_rows):
        items.append(
            {
                "bench": "md",
                "eval_id": r.get("sample_id", f"MD_HUMAN_{i:04d}"),
                "subset": "HUMAN",
                "discipline": r.get("discipline", "?"),
                "input_text": r["human_text"],
            }
        )
    return items


def phase_mlx_init() -> None:
    import mlx.core as mx
    from fast_decoupled_eval import fast_batch_generate_units
    from mlx_lm import load
    from segment_decoder import DEFAULT_BASE_MODEL, group_into_empirical_segments
    from tier1_symbolic_en import check_tier1_segment, compute_net_change_rate

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    out_p = TMP_DIR / "raw_seg_cands.json"
    if out_p.exists():
        print(f"[twosided mlx_init] cached -> {out_p}", flush=True)
        return

    items = load_human_items()
    paragraphs = [x["input_text"] for x in items]

    if mx.metal.is_available():
        mx.set_wired_limit(12 * 1024**3)
    mx.random.seed(20261124)

    v2_adapter = P2 / "checkpoints" / "exp_en_quant_multidomain_3k" / "adapter_best"
    model, tokenizer = load(str(DEFAULT_BASE_MODEL), adapter_path=str(v2_adapter))

    t0 = time.time()
    spans: List[List[int]] = []
    flat_segs: List[str] = []
    for p in paragraphs:
        segs = group_into_empirical_segments(p)
        st = len(flat_segs)
        flat_segs.extend(segs)
        spans.append([st, len(flat_segs)])

    init_temps = [0.35, 0.60, 0.75, 0.88]
    retry_temps = [0.25, 0.50, 0.68]

    print(f"[twosided mlx_init] Pass 1 across {len(flat_segs)} segments (390 human paras)...", flush=True)
    init_grid, tok1 = fast_batch_generate_units(
        model, tokenizer, flat_segs, init_temps, top_p=0.92, batch_size=64, label="twosided_init"
    )

    need_retry_idx: List[int] = []
    for s_i, s_orig in enumerate(flat_segs):
        n_t1_ok = sum(
            1
            for c in init_grid[s_i]
            if check_tier1_segment(
                s_orig,
                c,
                min_len_ratio=0.70,
                max_len_ratio=1.32,
                strict_acronyms=False,
                forbid_ai_cliches=True,
            )["passed"]
            and compute_net_change_rate(s_orig, c) >= 0.08
        )
        if n_t1_ok < 2:
            need_retry_idx.append(s_i)

    print(f"[twosided mlx_init] Pass 2 on {len(need_retry_idx)}/{len(flat_segs)} segments...", flush=True)
    retry_units = [flat_segs[i] for i in need_retry_idx]
    retry_subgrid, tok2 = fast_batch_generate_units(
        model, tokenizer, retry_units, retry_temps, top_p=0.90, batch_size=64, label="twosided_retry"
    )
    retry_map = {idx: row for idx, row in zip(need_retry_idx, retry_subgrid)}
    full_grid = [init_grid[s_i] + retry_map.get(s_i, []) for s_i in range(len(flat_segs))]

    elapsed = round(time.time() - t0, 2)
    out_p.write_text(
        json.dumps(
            {
                "spans": spans,
                "flat_segs": flat_segs,
                "cand_grid": full_grid,
                "mlx_wall_sec": elapsed,
                "generated_tokens": tok1 + tok2,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[twosided mlx_init] saved in {elapsed}s", flush=True)
    del model, tokenizer
    mx.clear_cache()
    gc.collect()


def phase_decode_pass1() -> None:
    from eval_perturbation_and_465 import (
        CKPT_DIR,
        load_calibrated_thresholds,
        select_from_cand_grid,
    )
    from tier2_minicheck import MiniCheckBidirectionalVerifier

    fail_p = TMP_DIR / "remaining_failures.json"
    if fail_p.exists():
        print(f"[twosided decode_pass1] cached -> {fail_p}", flush=True)
        return

    items = load_human_items()
    paragraphs = [x["input_text"] for x in items]
    raw = json.loads((TMP_DIR / "raw_seg_cands.json").read_text(encoding="utf-8"))
    spans = [tuple(x) for x in raw["spans"]]

    cal_th = load_calibrated_thresholds()
    acad_mc = MiniCheckBidirectionalVerifier(str(CKPT_DIR))
    _, st, _, fails = select_from_cand_grid(
        paragraphs,
        spans,
        raw["flat_segs"],
        raw["cand_grid"],
        acad_mc,
        cal_th,
        float(raw["mlx_wall_sec"]),
    )
    fail_p.write_text(json.dumps(fails, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[twosided decode_pass1] fallback={st['segment_fallback_rate']*100:.2f}% remaining={len(fails)}",
        flush=True,
    )


def phase_mlx_retry() -> None:
    import mlx.core as mx
    from fast_decoupled_eval import fast_batch_generate_units
    from mlx_lm import load
    from segment_decoder import DEFAULT_BASE_MODEL

    out_p = TMP_DIR / "extra_retry_cands.json"
    if out_p.exists():
        print(f"[twosided mlx_retry] cached -> {out_p}", flush=True)
        return

    fails = json.loads((TMP_DIR / "remaining_failures.json").read_text(encoding="utf-8"))
    if mx.metal.is_available():
        mx.set_wired_limit(12 * 1024**3)
    mx.random.seed(20261125)

    v2_adapter = P2 / "checkpoints" / "exp_en_quant_multidomain_3k" / "adapter_best"
    model, tokenizer = load(str(DEFAULT_BASE_MODEL), adapter_path=str(v2_adapter))

    t0 = time.time()
    t1_fails = [f for f in fails if f["cause"] == "tier1_symbolic_or_low_ncr"]
    t2_fails = [f for f in fails if f["cause"] == "tier2_verifier_rejected"]
    extra_map: Dict[str, List[str]] = {}
    if t1_fails:
        g1, _ = fast_batch_generate_units(
            model, tokenizer, [x["text"] for x in t1_fails], [0.18, 0.30, 0.45], top_p=0.90, batch_size=32, label="twosided_t1"
        )
        for item, cands in zip(t1_fails, g1):
            extra_map[str(item["seg_idx"])] = cands
    if t2_fails:
        g2, _ = fast_batch_generate_units(
            model, tokenizer, [x["text"] for x in t2_fails], [0.42, 0.52, 0.62], top_p=0.90, batch_size=32, label="twosided_t2"
        )
        for item, cands in zip(t2_fails, g2):
            extra_map[str(item["seg_idx"])] = cands

    elapsed = round(time.time() - t0, 2)
    out_p.write_text(
        json.dumps({"extra_wall_sec": elapsed, "extra_cands": extra_map}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[twosided mlx_retry] t1={len(t1_fails)} t2={len(t2_fails)} elapsed={elapsed}s", flush=True)
    del model, tokenizer
    mx.clear_cache()
    gc.collect()


def phase_decode_final() -> None:
    from eval_perturbation_and_465 import (
        CKPT_DIR,
        load_calibrated_thresholds,
        select_from_cand_grid,
    )
    from tier2_minicheck import MiniCheckBidirectionalVerifier

    items = load_human_items()
    paragraphs = [x["input_text"] for x in items]
    raw = json.loads((TMP_DIR / "raw_seg_cands.json").read_text(encoding="utf-8"))
    extra = json.loads((TMP_DIR / "extra_retry_cands.json").read_text(encoding="utf-8"))
    extra_map: Dict[str, List[str]] = extra["extra_cands"]
    merged_grid = [
        list(c_row) + extra_map.get(str(s_i), []) for s_i, c_row in enumerate(raw["cand_grid"])
    ]
    spans = [tuple(x) for x in raw["spans"]]

    cal_th = load_calibrated_thresholds()
    acad_mc = MiniCheckBidirectionalVerifier(str(CKPT_DIR))
    outs, st, per_meta, _ = select_from_cand_grid(
        paragraphs,
        spans,
        raw["flat_segs"],
        merged_grid,
        acad_mc,
        cal_th,
        float(raw["mlx_wall_sec"]) + float(extra["extra_wall_sec"]),
    )

    econ_out, md_out = [], []
    for item, out_txt, m in zip(items, outs, per_meta):
        rec = {
            "eval_id": item["eval_id"],
            "subset": item["subset"],
            "discipline": item["discipline"],
            "input_text": item["input_text"],
            "output_text": out_txt,
            "meta": m,
        }
        if item["bench"] == "econ":
            econ_out.append(rec)
        else:
            md_out.append(rec)

    save_jsonl(DET / "main" / "twosided_human_econ_ours_frozen.jsonl", econ_out)
    save_jsonl(DET / "main" / "twosided_human_md_ours_frozen.jsonl", md_out)
    (DET / "main" / "twosided_human_ours_stats.json").write_text(
        json.dumps(
            {
                **st,
                "n_econ": len(econ_out),
                "n_md": len(md_out),
                "econ_mean_ncr": round(sum(r["meta"]["net_change_rate"] for r in econ_out) / len(econ_out), 4),
                "md_mean_ncr": round(sum(r["meta"]["net_change_rate"] for r in md_out) / len(md_out), 4),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    import shutil
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    print(f"[twosided decode_final] DONE econ={len(econ_out)} md={len(md_out)} fallback={st['segment_fallback_rate']*100:.2f}%", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("mlx_init", "decode_pass1", "mlx_retry", "decode_final"), required=True)
    args = parser.parse_args()
    if args.phase == "mlx_init":
        phase_mlx_init()
    elif args.phase == "decode_pass1":
        phase_decode_pass1()
    elif args.phase == "mlx_retry":
        phase_mlx_retry()
    elif args.phase == "decode_final":
        phase_decode_final()


if __name__ == "__main__":
    main()
