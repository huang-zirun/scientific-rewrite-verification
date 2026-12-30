#!/usr/bin/env python3
"""Generate frozen-pipeline (v2 Qwen3-4B-Base LoRA + Academic DeBERTa + Targeted Retry)
rewrites on non-test train/dev paragraphs for Experiment (A) Adaptive In-Domain Detector.

Strictly paper-isolated:
- Samples 720 train paragraphs by paper (180 per discipline) from train_quant_multidomain_en.jsonl
- Uses all 159 dev paragraphs from dev_quant_multidomain_en.jsonl (strictly held out in dev)
- Hard-asserts 0 paper overlap with frozen_test_en.jsonl, test_quant_multidomain_en.jsonl,
  and between train and dev.

Runs in 5 decoupled phases (separate subprocesses) so MLX and PyTorch MPS never coexist:
  1. prepare       - select 720 train + 159 dev inputs, assert zero test/dev leakage
  2. mlx_init      - MLX Pass 1 (4 init temps) + Pass 2 (3 Tier-1 retry temps)
  3. decode_pass1  - PyTorch Academic DeBERTa verifier pass 1 -> remaining failures
  4. mlx_retry     - MLX cause-aware targeted retry on remaining failed segments
  5. decode_final  - PyTorch Academic DeBERTa finalize -> train_rewrites.jsonl & dev_rewrites.jsonl
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from collections import defaultdict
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
DET = W / "261124-ACL2027保真改写论文补实验" / "detectors"
ADAPT_DIR = DET / "main" / "adaptive_data"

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


def paper_id_of(r: Dict[str, Any]) -> str:
    for k in ("doc_id", "arxiv_id"):
        v = r.get(k)
        if v:
            return str(v).replace("arxiv:", "").strip()
    return str(r.get("sample_id", ""))


def extract_paper_ids(rows: Sequence[Dict[str, Any]]) -> set[str]:
    out: set[str] = set()
    for r in rows:
        for k in ("doc_id", "arxiv_id"):
            v = r.get(k)
            if v:
                out.add(str(v).replace("arxiv:", "").strip())
    return out


def phase_prepare(per_disc: int = 180, seed: int = 20261124) -> None:
    ADAPT_DIR.mkdir(parents=True, exist_ok=True)
    train_rows = load_jsonl(P2 / "data" / "train_quant_multidomain_en.jsonl")
    dev_rows = load_jsonl(P2 / "data" / "dev_quant_multidomain_en.jsonl")
    econ_test = load_jsonl(P1 / "data" / "frozen_test_en.jsonl")
    md_test = load_jsonl(P2 / "data" / "test_quant_multidomain_en.jsonl")

    tr_ids = extract_paper_ids(train_rows)
    dv_ids = extract_paper_ids(dev_rows)
    et_ids = extract_paper_ids(econ_test)
    mt_ids = extract_paper_ids(md_test)
    assert len(tr_ids & et_ids) == 0, "train & econ_test paper overlap!"
    assert len(tr_ids & mt_ids) == 0, "train & md_test paper overlap!"
    assert len(dv_ids & et_ids) == 0, "dev & econ_test paper overlap!"
    assert len(dv_ids & mt_ids) == 0, "dev & md_test paper overlap!"
    assert len(tr_ids & dv_ids) == 0, "train & dev paper overlap!"

    # Sample train paragraphs grouped by paper, balanced across 4 disciplines
    rng = random.Random(seed)
    by_disc_paper: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in train_rows:
        disc = r.get("discipline", "econ_fin")
        by_disc_paper[disc][paper_id_of(r)].append(r)

    selected_train: List[Dict[str, Any]] = []
    disc_counts: Dict[str, int] = {}
    for disc in sorted(by_disc_paper.keys()):
        pids = sorted(by_disc_paper[disc].keys())
        rng.shuffle(pids)
        picked: List[Dict[str, Any]] = []
        for pid in pids:
            for row in by_disc_paper[disc][pid]:
                picked.append(row)
                if len(picked) >= per_disc:
                    break
            if len(picked) >= per_disc:
                break
        disc_counts[disc] = len(picked)
        selected_train.extend(picked)

    items: List[Dict[str, Any]] = []
    for idx, r in enumerate(selected_train):
        items.append(
            {
                "idx": idx,
                "split": "train",
                "sample_id": r["sample_id"],
                "paper_id": paper_id_of(r),
                "discipline": r.get("discipline", "?"),
                "source_model": r.get("model", "?"),
                "input_text": r["source_text"],
                "human_text": r["target_text"],
            }
        )
    for idx, r in enumerate(dev_rows):
        items.append(
            {
                "idx": len(selected_train) + idx,
                "split": "dev",
                "sample_id": r["sample_id"],
                "paper_id": paper_id_of(r),
                "discipline": r.get("discipline", "?"),
                "source_model": r.get("model", "?"),
                "input_text": r["source_text"],
                "human_text": r["target_text"],
            }
        )

    sel_train_pids = {x["paper_id"] for x in items if x["split"] == "train"}
    sel_dev_pids = {x["paper_id"] for x in items if x["split"] == "dev"}
    assert len(sel_train_pids & sel_dev_pids) == 0
    assert len(sel_train_pids & (et_ids | mt_ids)) == 0
    assert len(sel_dev_pids & (et_ids | mt_ids)) == 0

    meta = {
        "seed": seed,
        "per_disc_target": per_disc,
        "n_train": len(selected_train),
        "n_train_papers": len(sel_train_pids),
        "train_disc_counts": disc_counts,
        "n_dev": len(dev_rows),
        "n_dev_papers": len(sel_dev_pids),
        "n_total": len(items),
        "items": items,
    }
    out_p = ADAPT_DIR / "selected_inputs.json"
    out_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[prepare] n_train={len(selected_train)} ({len(sel_train_pids)} papers, {disc_counts}), "
        f"n_dev={len(dev_rows)} ({len(sel_dev_pids)} papers), total={len(items)} -> {out_p}",
        flush=True,
    )


def phase_mlx_init() -> None:
    import mlx.core as mx
    from fast_decoupled_eval import fast_batch_generate_units
    from mlx_lm import load
    from segment_decoder import DEFAULT_BASE_MODEL, group_into_empirical_segments
    from tier1_symbolic_en import (
        check_tier1_segment,
        compute_net_change_rate,
    )

    out_p = ADAPT_DIR / "raw_seg_cands.json"
    if out_p.exists():
        print(f"[mlx_init] cached -> {out_p}", flush=True)
        return

    meta = json.loads((ADAPT_DIR / "selected_inputs.json").read_text(encoding="utf-8"))
    paragraphs = [x["input_text"] for x in meta["items"]]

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

    print(f"[mlx_init] Pass 1 (4 temps) across {len(flat_segs)} segments (batch=64)...", flush=True)
    init_grid, tok1 = fast_batch_generate_units(
        model, tokenizer, flat_segs, init_temps, top_p=0.92, batch_size=64, label="adapt_init"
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

    print(
        f"[mlx_init] Pass 2 (3 retry temps) on {len(need_retry_idx)}/{len(flat_segs)} segments...",
        flush=True,
    )
    retry_units = [flat_segs[i] for i in need_retry_idx]
    retry_subgrid, tok2 = fast_batch_generate_units(
        model, tokenizer, retry_units, retry_temps, top_p=0.90, batch_size=64, label="adapt_retry"
    )
    retry_map = {idx: row for idx, row in zip(need_retry_idx, retry_subgrid)}
    full_grid = [init_grid[s_i] + retry_map.get(s_i, []) for s_i in range(len(flat_segs))]

    elapsed = round(time.time() - t0, 2)
    payload = {
        "spans": spans,
        "flat_segs": flat_segs,
        "cand_grid": full_grid,
        "mlx_wall_sec": elapsed,
        "generated_tokens": tok1 + tok2,
    }
    out_p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"[mlx_init] saved {out_p} in {elapsed}s (tokens={tok1 + tok2})", flush=True)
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

    fail_p = ADAPT_DIR / "remaining_failures.json"
    if fail_p.exists():
        print(f"[decode_pass1] cached -> {fail_p}", flush=True)
        return

    meta = json.loads((ADAPT_DIR / "selected_inputs.json").read_text(encoding="utf-8"))
    paragraphs = [x["input_text"] for x in meta["items"]]
    raw = json.loads((ADAPT_DIR / "raw_seg_cands.json").read_text(encoding="utf-8"))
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
        f"[decode_pass1] fallback={st['segment_fallback_rate']*100:.2f}% "
        f"({st['fallback_segments']}/{st['n_total_segments']}), remaining_failures={len(fails)}",
        flush=True,
    )


def phase_mlx_retry() -> None:
    import mlx.core as mx
    from fast_decoupled_eval import fast_batch_generate_units
    from mlx_lm import load
    from segment_decoder import DEFAULT_BASE_MODEL

    out_p = ADAPT_DIR / "extra_retry_cands.json"
    if out_p.exists():
        print(f"[mlx_retry] cached -> {out_p}", flush=True)
        return

    fails = json.loads((ADAPT_DIR / "remaining_failures.json").read_text(encoding="utf-8"))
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
            model,
            tokenizer,
            [x["text"] for x in t1_fails],
            [0.18, 0.30, 0.45],
            top_p=0.90,
            batch_size=32,
            label="adapt_t1_retry",
        )
        for item, cands in zip(t1_fails, g1):
            extra_map[str(item["seg_idx"])] = cands
    if t2_fails:
        g2, _ = fast_batch_generate_units(
            model,
            tokenizer,
            [x["text"] for x in t2_fails],
            [0.42, 0.52, 0.62],
            top_p=0.90,
            batch_size=32,
            label="adapt_t2_retry",
        )
        for item, cands in zip(t2_fails, g2):
            extra_map[str(item["seg_idx"])] = cands

    elapsed = round(time.time() - t0, 2)
    out_p.write_text(
        json.dumps({"extra_wall_sec": elapsed, "extra_cands": extra_map}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"[mlx_retry] t1={len(t1_fails)} t2={len(t2_fails)} elapsed={elapsed}s -> {out_p}",
        flush=True,
    )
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

    meta = json.loads((ADAPT_DIR / "selected_inputs.json").read_text(encoding="utf-8"))
    items = meta["items"]
    paragraphs = [x["input_text"] for x in items]
    raw = json.loads((ADAPT_DIR / "raw_seg_cands.json").read_text(encoding="utf-8"))
    extra = json.loads((ADAPT_DIR / "extra_retry_cands.json").read_text(encoding="utf-8"))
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

    train_out: List[Dict[str, Any]] = []
    dev_out: List[Dict[str, Any]] = []
    for item, out_txt, m in zip(items, outs, per_meta):
        rec = {
            **item,
            "output_text": out_txt,
            "meta": m,
        }
        if item["split"] == "train":
            train_out.append(rec)
        else:
            dev_out.append(rec)

    save_jsonl(ADAPT_DIR / "train_rewrites.jsonl", train_out)
    save_jsonl(ADAPT_DIR / "dev_rewrites.jsonl", dev_out)
    (ADAPT_DIR / "adaptive_gen_stats.json").write_text(
        json.dumps(
            {
                **st,
                "n_train_rewrites": len(train_out),
                "n_dev_rewrites": len(dev_out),
                "mean_ncr_train": round(
                    sum(r["meta"]["net_change_rate"] for r in train_out) / max(len(train_out), 1), 4
                ),
                "mean_ncr_dev": round(
                    sum(r["meta"]["net_change_rate"] for r in dev_out) / max(len(dev_out), 1), 4
                ),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    # Remove large intermediate candidate files once final outputs are persisted
    for tmp_f in ("raw_seg_cands.json", "extra_retry_cands.json"):
        p = ADAPT_DIR / tmp_f
        if p.exists():
            p.unlink()
    print(
        f"[decode_final] DONE train={len(train_out)} dev={len(dev_out)} "
        f"fallback={st['segment_fallback_rate']*100:.2f}% sec/para={st['sec_per_paragraph']}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=("prepare", "mlx_init", "decode_pass1", "mlx_retry", "decode_final"),
        required=True,
    )
    parser.add_argument("--per_disc", type=int, default=180)
    args = parser.parse_args()

    if args.phase == "prepare":
        phase_prepare(per_disc=args.per_disc)
    elif args.phase == "mlx_init":
        phase_mlx_init()
    elif args.phase == "decode_pass1":
        phase_decode_pass1()
    elif args.phase == "mlx_retry":
        phase_mlx_retry()
    elif args.phase == "decode_final":
        phase_decode_final()


if __name__ == "__main__":
    main()
