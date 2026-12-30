#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local MLX 4B Candidate Generation + Stage 1/2 Filtering for ONLY the Step-A cleaned segments.

ONLY 125 / 2,768 segments across all 465 paragraphs changed under Step A (and only 13 / 248
segments inside the 40-paragraph stratified paired benchmark). All remaining 2,643 segments
reuse frozen local 4B candidate pools + Stage 1/2 caches byte-for-byte.

IMPORTANT: Never run concurrently with `run_p1_master.py` on the 24 GB Apple M4 GPU!
Runs in 2 decoupled subprocess phases so MLX and PyTorch MPS never coexist:
  1) `.venv-mlx/bin/python .../run_cleaned_mlx_subset.py --scope paired40 --phase mlx`
  2) `.venv/bin/python     .../run_cleaned_mlx_subset.py --scope paired40 --phase filter`
(Or `--scope all465` to cover all 125 changed segments in ~1.5 min total on idle M4 GPU.)

Outputs:
  - `usability_v2/cache/{econ,md}_cleaned_seg_raw_mlx.json` (phase mlx)
  - `usability_v2/cache/{econ,md}_cleaned_seg_t12.json`     (phase filter; overlay for Step B)
  - `usability_v2/generations/{econ,md}_ours_wo_critic_cleaned465.jsonl` (phase filter; exact
    Stage 1+2 `Ours without Critic` on cleaned inputs using identical utility `ncr + 0.15*harm`)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TQDM_DISABLE", "1")

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
W = ROOT / "work"
P1 = W / "261117-英文经管HIP微调与双层解码"
P2 = W / "261117-跨学科定量实证语料扩充与微调"
P3 = W / "261117-学术版DeBERTa核查模型微调与实测"
EXP24 = W / "261124-ACL2027保真改写论文补实验"
TT_CACHE = ROOT / "data" / "caches" / "three_tier"
V2_DIR = EXP24 / "usability_v2"
V2_CACHE = V2_DIR / "cache"
V2_GEN = V2_DIR / "generations"

for p in (
    ROOT / "src" / "verifiers",
    P1 / "src" / "modeling",
    P1 / "src" / "eval",
    P2 / "src",
    P3 / "src",
    EXP24 / "src",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

INIT_TEMPS = [0.35, 0.60, 0.75, 0.88]
RETRY_TEMPS = [0.25, 0.40, 0.55]
FORBIDDEN_NEW_LATEX = (r"\%", r"\[", r"\]", "<=q")


def is_latex_clean(orig: str, cand: str) -> bool:
    return not any((tok not in orig and tok in cand) for tok in FORBIDDEN_NEW_LATEX)


def get_paired40_ids(cleaned_465: Dict[str, List[Dict[str, Any]]], seed: int = 20261221) -> Set[str]:
    rng = random.Random(seed)
    picked: Set[str] = set()
    for sub in ("H2L", "G"):
        picked.update(r["eval_id"] for r in rng.sample([r for r in cleaned_465["econ"] if r["subset"] == sub], 10))
    discs = sorted(set(r["discipline"] for r in cleaned_465["md"]))
    for i, d in enumerate(discs):
        n_h2l = 3 if i < 2 else 2
        picked.update(
            r["eval_id"] for r in rng.sample([r for r in cleaned_465["md"] if r["discipline"] == d and r["subset"] == "H2L"], n_h2l)
        )
        picked.update(
            r["eval_id"] for r in rng.sample([r for r in cleaned_465["md"] if r["discipline"] == d and r["subset"] == "G"], 5 - n_h2l)
        )
    return picked


def collect_changed_segments(scope: str) -> Dict[str, List[Dict[str, Any]]]:
    from clean_arxiv_inputs import clean_scientific_paragraph

    cleaned_465 = json.loads((V2_DIR / "cleaned_465_inputs.json").read_text(encoding="utf-8"))
    allowed_ids = get_paired40_ids(cleaned_465) if scope == "paired40" else None

    out: Dict[str, List[Dict[str, Any]]] = {"econ": [], "md": []}
    for pref in ("econ", "md"):
        t12 = json.loads((TT_CACHE / f"{pref}_t12_survivors.json").read_text(encoding="utf-8"))
        spans = t12["spans"]
        flat_segs = t12["flat_segs"]
        for p_i, row in enumerate(cleaned_465[pref]):
            if not row["changed"]:
                continue
            if allowed_ids is not None and row["eval_id"] not in allowed_ids:
                continue
            st, ed = spans[p_i]
            for s_i in range(st, ed):
                raw_s = flat_segs[s_i]
                clean_s, rules = clean_scientific_paragraph(raw_s)
                if clean_s != raw_s:
                    out[pref].append(
                        {
                            "seg_idx": s_i,
                            "para_idx": p_i,
                            "eval_id": row["eval_id"],
                            "raw_seg": raw_s,
                            "cleaned_seg": clean_s,
                            "rules_applied": rules,
                        }
                    )
    return out


def resolve_base_and_adapter() -> Tuple[str, str]:
    local_mlx = ROOT / "models" / "Qwen3-4B-Base-mlx"
    if (local_mlx / "config.json").exists():
        base_model = str(local_mlx)
    else:
        hf_hub = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3-4B-Base" / "snapshots"
        snaps = sorted([p for p in hf_hub.iterdir() if (p / "config.json").exists()]) if hf_hub.exists() else []
        if not snaps:
            raise FileNotFoundError("Qwen/Qwen3-4B-Base not found in local dir or HF cache.")
        base_model = str(snaps[-1])

    orig_adapter = P2 / "checkpoints" / "exp_en_quant_multidomain_3k" / "adapter_best"
    m4_adapter = V2_DIR / "checkpoints" / "base_lora_m4" / "adapter_best"
    if (orig_adapter / "adapters.safetensors").exists():
        adapter = str(orig_adapter)
    elif (m4_adapter / "adapters.safetensors").exists():
        adapter = str(m4_adapter)
    else:
        raise FileNotFoundError(
            f"No Base-LoRA adapters.safetensors found in {orig_adapter} or {m4_adapter}. Run retrain_base_lora_m4.py first."
        )
    return base_model, adapter


def phase_mlx(scope: str) -> None:
    import mlx.core as mx
    from fast_decoupled_eval import fast_batch_generate_units
    from mlx_lm import load

    V2_CACHE.mkdir(parents=True, exist_ok=True)
    base_model, v2_adapter = resolve_base_and_adapter()
    print(f"[MLX cleaned_subset] base={base_model} | adapter={v2_adapter}", flush=True)

    targets = collect_changed_segments(scope)
    total_segs = sum(len(v) for v in targets.values())
    print(f"[MLX cleaned_subset scope={scope}] total changed segs={total_segs} (econ={len(targets['econ'])}, md={len(targets['md'])})", flush=True)
    if total_segs == 0:
        return

    if mx.metal.is_available():
        mx.set_wired_limit(12 * 1024**3)
    mx.random.seed(20261221)

    model, tokenizer = load(str(base_model), adapter_path=str(v2_adapter))
    for pref in ("econ", "md"):
        items = targets[pref]
        out_p = V2_CACHE / f"{pref}_cleaned_seg_raw_mlx.json"
        existing: Dict[int, Dict[str, Any]] = {}
        if out_p.exists():
            old = json.loads(out_p.read_text(encoding="utf-8"))
            for it in old.get("items", []):
                existing[int(it["seg_idx"])] = it

        todo = [it for it in items if it["seg_idx"] not in existing]
        if todo:
            t0 = time.time()
            texts = [it["cleaned_seg"] for it in todo]
            init_grid, tok_init = fast_batch_generate_units(
                model, tokenizer, texts, INIT_TEMPS, top_p=0.92, batch_size=32, label=f"{pref}_clean_init"
            )
            retry_grid, tok_retry = fast_batch_generate_units(
                model, tokenizer, texts, RETRY_TEMPS, top_p=0.90, batch_size=32, label=f"{pref}_clean_retry"
            )
            elapsed = round(time.time() - t0, 2)
            for it, ic, rc in zip(todo, init_grid, retry_grid):
                existing[it["seg_idx"]] = {
                    **it,
                    "init_raw_cands": ic,
                    "init_temps": INIT_TEMPS,
                    "retry_raw_cands": rc,
                    "retry_temps": RETRY_TEMPS,
                }
            print(f"  [MLX {pref}] generated {len(todo)} segs x (4+3) cands in {elapsed}s (toks={tok_init+tok_retry})", flush=True)

        merged_items = [existing[k] for k in sorted(existing.keys())]
        out_p.write_text(
            json.dumps({"bench": pref, "n_segments": len(merged_items), "items": merged_items}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        # Also generate Phase-2 low-temp retry candidates for unchanged segments newly rejected by Stage 3a v2
        need_er_p = V2_CACHE / f"{pref}_v2_extra_retry_needed.json"
        if need_er_p.exists():
            er_items = json.loads(need_er_p.read_text(encoding="utf-8")).get("items", [])
            if scope == "paired40":
                allowed_ids = get_paired40_ids(json.loads((V2_DIR / "cleaned_465_inputs.json").read_text(encoding="utf-8")))
                er_items = [it for it in er_items if it["eval_id"] in allowed_ids]
            er_out_p = V2_CACHE / f"{pref}_v2_extra_retry_raw_mlx.json"
            er_existing: Dict[int, Dict[str, Any]] = {}
            if er_out_p.exists():
                for it in json.loads(er_out_p.read_text(encoding="utf-8")).get("items", []):
                    er_existing[int(it["seg_idx"])] = it
            er_todo = [it for it in er_items if int(it["seg_idx"]) not in er_existing]
            if er_todo:
                t0_er = time.time()
                er_grid, er_toks = fast_batch_generate_units(
                    model, tokenizer, [it["text"] for it in er_todo], RETRY_TEMPS, top_p=0.90, batch_size=32, label=f"{pref}_v2_extra_retry"
                )
                for it, rc in zip(er_todo, er_grid):
                    er_existing[int(it["seg_idx"])] = {**it, "retry_raw_cands": rc, "retry_temps": RETRY_TEMPS}
                print(
                    f"  [MLX {pref} extra_retry] generated {len(er_todo)} segs x 3 retry cands in {time.time()-t0_er:.1f}s (toks={er_toks})",
                    flush=True,
                )
            er_merged = [er_existing[k] for k in sorted(er_existing.keys())]
            er_out_p.write_text(
                json.dumps({"bench": pref, "n_segments": len(er_merged), "items": er_merged}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

    del model, tokenizer
    mx.clear_cache()
    gc.collect()
    print("=== PHASE MLX CLEANED SUBSET COMPLETE ===", flush=True)


def phase_filter(scope: str) -> None:
    import torch
    from check_econ_rewrite_en import audit_econ_rewrite
    from tier1_symbolic_en import check_tier1_segment, compute_anchor_density, compute_net_change_rate
    from tier2_minicheck import MiniCheckBidirectionalVerifier

    V2_CACHE.mkdir(parents=True, exist_ok=True)
    V2_GEN.mkdir(parents=True, exist_ok=True)

    av_ckpt = P3 / "checkpoints" / "academic_deberta_verifier_best"
    cal = json.loads((av_ckpt / "calibration_config.json").read_text(encoding="utf-8"))
    tf, tb, th = float(cal["min_forward_prob"]), float(cal["min_backward_prob"]), float(cal["min_harmonic_score"])
    verifier = MiniCheckBidirectionalVerifier(str(av_ckpt))

    cleaned_465 = json.loads((V2_DIR / "cleaned_465_inputs.json").read_text(encoding="utf-8"))

    for pref in ("econ", "md"):
        raw_p = V2_CACHE / f"{pref}_cleaned_seg_raw_mlx.json"
        if not raw_p.exists():
            print(f"[filter] skip {pref}: {raw_p} missing", flush=True)
            continue
        raw = json.loads(raw_p.read_text(encoding="utf-8"))
        items = raw["items"]

        # Tier 1 + Tier 2 filtering for both init and retry candidate pools
        seg_overlay: Dict[str, Any] = {}
        flat_src: List[str] = []
        flat_cnd: List[str] = []
        flat_meta: List[Tuple[int, str, float]] = []  # (seg_idx, bucket, ncr)
        meta_by_seg: Dict[int, Dict[str, Any]] = {}

        for it in items:
            s_i = int(it["seg_idx"])
            orig = it["cleaned_seg"]
            meta_by_seg[s_i] = it
            seen: Set[str] = {orig.strip()}
            for bucket, key in (("init", "init_raw_cands"), ("retry", "retry_raw_cands")):
                for c in it[key]:
                    c_clean = (c or "").strip()
                    if not c_clean or c_clean in seen or not is_latex_clean(orig, c_clean):
                        continue
                    chk = check_tier1_segment(
                        orig, c_clean, min_len_ratio=0.70, max_len_ratio=1.32, strict_acronyms=False, forbid_ai_cliches=True
                    )
                    if chk["passed"] and chk["net_change_rate"] >= 0.08:
                        seen.add(c_clean)
                        flat_src.append(orig)
                        flat_cnd.append(c_clean)
                        flat_meta.append((s_i, bucket, float(chk["net_change_rate"])))

        scored_by_seg: Dict[int, Dict[str, List[Dict[str, Any]]]] = {
            int(it["seg_idx"]): {"init": [], "retry": []} for it in items
        }
        if flat_cnd:
            fwds = verifier.score_pairs(flat_src, flat_cnd, batch_size=16)
            bwds = verifier.score_pairs(flat_cnd, flat_src, batch_size=16)
            for (s_i, bucket, ncr), c_txt, fp, bp in zip(flat_meta, flat_cnd, fwds, bwds):
                hm = 2.0 * fp * bp / max(fp + bp, 1e-8)
                if fp >= tf and bp >= tb and hm >= th:
                    scored_by_seg[s_i][bucket].append(
                        {
                            "text": c_txt,
                            "ncr": round(ncr, 5),
                            "fwd": round(float(fp), 5),
                            "bwd": round(float(bp), 5),
                            "harm": round(float(hm), 5),
                        }
                    )
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

        for s_i, buckets in scored_by_seg.items():
            for b in ("init", "retry"):
                buckets[b].sort(key=lambda x: (x["ncr"], x["harm"]), reverse=True)
            it = meta_by_seg[s_i]
            seg_overlay[str(s_i)] = {
                "seg_idx": s_i,
                "eval_id": it["eval_id"],
                "raw_seg": it["raw_seg"],
                "cleaned_seg": it["cleaned_seg"],
                "init_t12": buckets["init"],
                "retry_t12": buckets["retry"],
            }

        ov_p = V2_CACHE / f"{pref}_cleaned_seg_t12.json"
        ov_p.write_text(
            json.dumps({"bench": pref, "n_segments": len(seg_overlay), "segments": seg_overlay}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        n_init_ok = sum(1 for v in seg_overlay.values() if v["init_t12"])
        n_any_ok = sum(1 for v in seg_overlay.values() if v["init_t12"] or v["retry_t12"])
        print(f"[filter {pref}] saved {ov_p.name}: segs={len(seg_overlay)}, init_t12_ok={n_init_ok}, any_t12_ok={n_any_ok}", flush=True)

        # Also filter v2 extra low-temp retry candidates (newly rejected unchanged segments)
        er_raw_p = V2_CACHE / f"{pref}_v2_extra_retry_raw_mlx.json"
        if er_raw_p.exists():
            er_items = json.loads(er_raw_p.read_text(encoding="utf-8")).get("items", [])
            er_src, er_cnd, er_meta = [], [], []
            er_by_seg: Dict[int, List[Dict[str, Any]]] = {int(it["seg_idx"]): [] for it in er_items}
            er_info = {int(it["seg_idx"]): it for it in er_items}
            for it in er_items:
                s_i = int(it["seg_idx"])
                orig = it["text"]
                seen_e = set(it.get("existing_cands", [])) | {orig.strip()}
                for c in it.get("retry_raw_cands", []):
                    c_clean = (c or "").strip()
                    if not c_clean or c_clean in seen_e or not is_latex_clean(orig, c_clean):
                        continue
                    chk = check_tier1_segment(
                        orig, c_clean, min_len_ratio=0.70, max_len_ratio=1.32, strict_acronyms=False, forbid_ai_cliches=True
                    )
                    if chk["passed"] and chk["net_change_rate"] >= 0.08:
                        seen_e.add(c_clean)
                        er_src.append(orig)
                        er_cnd.append(c_clean)
                        er_meta.append((s_i, float(chk["net_change_rate"])))
            if er_cnd:
                er_f = verifier.score_pairs(er_src, er_cnd, batch_size=16)
                er_b = verifier.score_pairs(er_cnd, er_src, batch_size=16)
                for (s_i, ncr), c_txt, fp, bp in zip(er_meta, er_cnd, er_f, er_b):
                    hm = 2.0 * fp * bp / max(fp + bp, 1e-8)
                    if fp >= tf and bp >= tb and hm >= th:
                        er_by_seg[s_i].append(
                            {"text": c_txt, "ncr": round(ncr, 5), "fwd": round(float(fp), 5), "bwd": round(float(bp), 5), "harm": round(float(hm), 5)}
                        )
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
            er_out = {}
            for s_i, clist in er_by_seg.items():
                clist.sort(key=lambda x: (x["ncr"], x["harm"]), reverse=True)
                er_out[str(s_i)] = {"seg_idx": s_i, "eval_id": er_info[s_i]["eval_id"], "text": er_info[s_i]["text"], "retry_t12": clist}
            er_t12_p = V2_CACHE / f"{pref}_v2_extra_retry_t12.json"
            er_t12_p.write_text(json.dumps({"bench": pref, "n_segments": len(er_out), "segments": er_out}, indent=2, ensure_ascii=False), encoding="utf-8")
            n_er_ok = sum(1 for v in er_out.values() if v["retry_t12"])
            print(f"[filter {pref} extra_retry] saved {er_t12_p.name}: segs={len(er_out)}, t12_ok={n_er_ok}", flush=True)

        # Also build exact `Ours without Critic` (Stage 1+2) aligned outputs for all available cleaned paragraphs
        t12 = json.loads((TT_CACHE / f"{pref}_t12_survivors.json").read_text(encoding="utf-8"))
        ref_wo = [
            json.loads(ln)
            for ln in (P3 / "results" / "generations" / f"{pref}_v2_acad_verifier_targeted_retry.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        spans = t12["spans"]
        flat_orig = t12["flat_segs"]
        t12_orig = t12["t12_per_seg"]

        wo_rows: List[Dict[str, Any]] = []
        for p_i, (r_cl, r_ref) in enumerate(zip(cleaned_465[pref], ref_wo)):
            assert r_cl["eval_id"] == r_ref["eval_id"]
            if not r_cl["changed"]:
                wo_rows.append(r_ref)
                continue
            st, ed = spans[p_i]
            # Check if every changed segment in this paragraph is present in seg_overlay
            from clean_arxiv_inputs import clean_scientific_paragraph
            complete = True
            out_segs: List[str] = []
            for s_i in range(st, ed):
                cs, _ = clean_scientific_paragraph(flat_orig[s_i])
                if cs != flat_orig[s_i]:
                    if str(s_i) not in seg_overlay:
                        complete = False
                        break
                    ov = seg_overlay[str(s_i)]
                    pool = ov["init_t12"] + ov["retry_t12"]
                    if pool:
                        best = max(pool, key=lambda x: x["ncr"] + 0.15 * x["harm"])
                        out_segs.append(best["text"])
                    else:
                        out_segs.append(cs)
                else:
                    pool = t12_orig[s_i]
                    if pool:
                        best = max(pool, key=lambda x: x["ncr"] + 0.15 * x["harm"])
                        out_segs.append(best["text"])
                    else:
                        out_segs.append(flat_orig[s_i])
            if not complete:
                continue
            orig_p = r_cl["cleaned_input"]
            joined = " ".join(out_segs).strip()
            if not audit_econ_rewrite(orig_p, joined, forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption:
                joined = orig_p
            wo_rows.append(
                {
                    "eval_id": r_cl["eval_id"],
                    "discipline": r_cl.get("discipline", "econ_fin"),
                    "subset": r_cl["subset"],
                    "input_text": orig_p,
                    "output_text": joined,
                    "meta": {
                        "mode": "ours_wo_critic_cleaned",
                        "upstream_cleaned": True,
                        "anchor_density": compute_anchor_density(orig_p),
                        "net_change_rate": compute_net_change_rate(orig_p, joined),
                    },
                }
            )
        wo_p = V2_GEN / f"{pref}_ours_wo_critic_cleaned_{scope}.jsonl"
        with wo_p.open("w", encoding="utf-8") as f:
            for r in wo_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  [filter {pref}] wrote {wo_p.name} ({len(wo_rows)} paras)", flush=True)

    del verifier
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    gc.collect()
    print("=== PHASE FILTER CLEANED SUBSET COMPLETE ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["paired40", "all465"], required=True)
    ap.add_argument("--phase", choices=["mlx", "filter"], required=True)
    args = ap.parse_args()
    if args.phase == "mlx":
        phase_mlx(args.scope)
    else:
        phase_filter(args.scope)


if __name__ == "__main__":
    main()
