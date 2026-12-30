#!/usr/bin/env python3
"""Same-Pool Stage 1 + Stage 3 Ablation (Skipping Stage 2 Adapted DeBERTa).

Directly answers Reviewer C's ablation question on the EXACT SAME cached local base
candidate pool and fallback policy as `Ours (Full)`:
  - Stage 1 + 2 (Ours without Critic)
  - Stage 1 + 3 (This ablation: skip Stage 2 DeBERTa, send all Stage-1 survivors to Stage 3a/3b)
  - Stage 1 + 2 + 3 (Ours Full)

Key efficiency optimization (exact equivalence, zero approximation):
  Across the 2,768 test sentence units, Stage 2 removes >=1 candidate on only 102/1,309
  Econ units (7.79%) and 78/1,459 Four-Discipline units (5.35%). For the remaining
  92.2%-94.7% of units where the Stage 1 and Stage 1+2 candidate lists are identical,
  we reuse the exact frozen Stage 3a verdicts from `three_tier/cache/{econ,md}_tier3a_audit.jsonl`
  (pass `--fresh-all` to re-query all 2,768 units from scratch if desired).

Usage on workstation (requires `/config.json`, optional MLX weights for newly failing retry units,
and local RoBERTa/Desklib detector checkpoints for scoring):
  # Step 1: Run Stage 3a on Stage-1-only pools + export any new retry-needed units
  python3 run_stage1_plus_stage3_ablation.py --phase stage3a

  # Step 2 (only if >0 units not already in tier3_retry_raw_mlx.json need MLX retry):
  python3 run_stage1_plus_stage3_ablation.py --phase mlx_retry

  # Step 3: Run Stage 3a on retry candidates, Stage 3b coherence audit, and assemble paragraphs
  python3 run_stage1_plus_stage3_ablation.py --phase finalize

  # Step 4: Score assembled outputs with RoBERTa/Desklib detector panel & Gemini-4-Neon-Medium judge
  python3 run_stage1_plus_stage3_ablation.py --phase eval

  # Or dry-run locally without API keys/weights to inspect exact pool differences:
  python3 run_stage1_plus_stage3_ablation.py --phase dry_run
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
W = ROOT / "work"
P1 = W / "261117-英文经管HIP微调与双层解码"
P2 = W / "261117-跨学科定量实证语料扩充与微调"
P3 = W / "261117-学术版DeBERTa核查模型微调与实测"
EXP24 = W / "261124-ACL2027保真改写论文补实验"
TT_DIR = EXP24 / "three_tier"
CACHE_DIR = TT_DIR / "cache"
ABL_CACHE = CACHE_DIR / "ablation_s1_s3"
GEN_DIR = TT_DIR / "generations"
RES_DIR = TT_DIR / "results"
CFG_PATH = ROOT / "config.json"

for p in (
    ROOT / "src" / "verifiers",
    P1 / "src" / "modeling",
    P2 / "src",
    TT_DIR / "src",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from check_econ_rewrite_en import audit_econ_rewrite  # noqa: E402
from tier1_symbolic_en import (  # noqa: E402
    check_tier1_segment,
    compute_anchor_density,
    compute_net_change_rate,
)

RAW_LATEX_BAD_TOKENS = (r"\%", r"\[", r"\]", "<=q")
RETRY_TEMPS = [0.25, 0.40, 0.55]


def load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def pair_sha1(src: str, rew: str) -> str:
    return hashlib.sha1((src.strip() + "\n<SEP>\n" + rew.strip()).encode("utf-8")).hexdigest()


def has_new_raw_latex(src: str, cand: str) -> bool:
    return any(tok in cand and tok not in src for tok in RAW_LATEX_BAD_TOKENS)


def build_stage1_only_pools() -> Dict[str, Dict[str, Any]]:
    """Build exact Stage-1-only candidate pools from the frozen initial + extra pools."""
    out: Dict[str, Dict[str, Any]] = {}
    for pref in ("econ", "md"):
        raw = json.loads((P2 / f"results/raw_segment_cands/{pref}_v2_multidomain_twotier_seg_cands.json").read_text())
        extra = json.loads((P3 / f"results/retry_cands/{pref}_extra_retry_cands.json").read_text())["extra_cands"]
        t12_full = json.loads((CACHE_DIR / f"{pref}_t12_survivors.json").read_text())
        flat_segs: List[str] = raw["flat_segs"]
        cand_grid: List[List[str]] = raw["cand_grid"]
        t12_per_seg = t12_full["t12_per_seg"]

        t1_per_seg: List[List[Dict[str, Any]]] = []
        changed_seg_indices: List[int] = []
        tot_t1 = 0
        tot_t12 = 0
        for s_i, s_orig in enumerate(flat_segs):
            merged = list(cand_grid[s_i]) + list(extra.get(str(s_i), []))
            seen = set()
            surv: List[Dict[str, Any]] = []
            for c in merged:
                cc = (c or "").strip()
                if not cc or cc in seen or has_new_raw_latex(s_orig, cc):
                    continue
                seen.add(cc)
                chk = check_tier1_segment(
                    s_orig,
                    cc,
                    min_len_ratio=0.70,
                    max_len_ratio=1.32,
                    strict_acronyms=False,
                    forbid_ai_cliches=True,
                )
                if chk["passed"] and chk["net_change_rate"] >= 0.08:
                    surv.append({"text": cc, "ncr": float(chk["net_change_rate"]), "harm": 0.0})
            # Canonical descending sort by edit rate R (matching Stage 3a selection objective)
            surv.sort(key=lambda x: x["ncr"], reverse=True)
            t1_per_seg.append(surv)
            tot_t1 += len(surv)
            t12_texts = [x["text"] for x in t12_per_seg[s_i]]
            tot_t12 += len(t12_texts)
            if [x["text"] for x in surv] != t12_texts:
                # Re-verify set equality (ignoring tie-break order if sets are identical)
                if set(x["text"] for x in surv) != set(t12_texts):
                    changed_seg_indices.append(s_i)
                else:
                    # Identical set -> keep exact C1..Ck order of t12_per_seg so cached verdicts align 1-to-1
                    t1_per_seg[-1] = [{"text": x["text"], "ncr": x["ncr"], "harm": x["harm"]} for x in t12_per_seg[s_i]]

        out[pref] = {
            "bench": pref,
            "n_segs": len(flat_segs),
            "spans": raw["spans"],
            "flat_segs": flat_segs,
            "t1_per_seg": t1_per_seg,
            "changed_seg_indices": changed_seg_indices,
            "tot_t1_cands": tot_t1,
            "tot_t12_cands": tot_t12,
            "base_mlx_wall_sec": t12_full["base_mlx_wall_sec"],
        }
    return out


def phase_dry_run() -> None:
    pools = build_stage1_only_pools()
    for pref, info in pools.items():
        changed = set(info["changed_seg_indices"])
        changed_paras = sum(1 for st, ed in info["spans"] if any(i in changed for i in range(st, ed)))
        print(
            f"[DRY-RUN {pref}] segs={info['n_segs']}, tot_t1={info['tot_t1_cands']} vs tot_t12={info['tot_t12_cands']} "
            f"(+{info['tot_t1_cands']-info['tot_t12_cands']} Stage-2-rejected cands), "
            f"changed_segs={len(changed)} ({len(changed)/info['n_segs']*100:.2f}%), "
            f"affected_paras={changed_paras}/{len(info['spans'])}"
        )


def phase_stage3a(max_workers: int = 24, fresh_all: bool = False) -> None:
    from phase1_tier3a_select import call_deepseek_tier3a  # noqa: E402

    ds_cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))["llm"]["providers"]["deepseek"]
    ABL_CACHE.mkdir(parents=True, exist_ok=True)
    pools = build_stage1_only_pools()

    for pref, info in pools.items():
        flat_segs = info["flat_segs"]
        t1_per_seg = info["t1_per_seg"]
        changed_set = set(info["changed_seg_indices"])

        # Seed identical-pool verdicts from full run unless --fresh-all
        full_audit: Dict[int, Dict[str, Any]] = {}
        if not fresh_all:
            for r in load_jsonl(CACHE_DIR / f"{pref}_tier3a_audit.jsonl"):
                if r.get("api_ok"):
                    full_audit[int(r["seg_idx"])] = r

        abl_audit_p = ABL_CACHE / f"{pref}_s1s3_tier3a_audit.jsonl"
        done_map: Dict[int, Dict[str, Any]] = {}
        if abl_audit_p.exists():
            for r in load_jsonl(abl_audit_p):
                if r.get("api_ok"):
                    done_map[int(r["seg_idx"])] = r

        todo = []
        for s_i in range(len(flat_segs)):
            if not t1_per_seg[s_i]:
                continue
            if s_i in done_map:
                continue
            if (not fresh_all) and (s_i not in changed_set) and (s_i in full_audit):
                done_map[s_i] = full_audit[s_i]
            else:
                todo.append(s_i)

        print(f"[S1+S3 Stage3a {pref}] reused={len(done_map)}, api_todo={len(todo)}", flush=True)
        lock = threading.Lock()
        t0 = time.time()
        if todo:
            with abl_audit_p.open("a", encoding="utf-8") as cf:
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                    futs = {ex.submit(call_deepseek_tier3a, flat_segs[i], t1_per_seg[i], ds_cfg): i for i in todo}
                    done_c = 0
                    for fut in concurrent.futures.as_completed(futs):
                        idx = futs[fut]
                        rec = {"seg_idx": idx, "n_cands": len(t1_per_seg[idx]), **fut.result()}
                        with lock:
                            done_map[idx] = rec
                            cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            cf.flush()
                            done_c += 1
                            if done_c % 25 == 0 or done_c == len(todo):
                                print(f"[S1+S3 Stage3a {pref}] {done_c}/{len(todo)} ({time.time()-t0:.1f}s)", flush=True)

        # Select winners & build retry list
        selections: Dict[str, Any] = {}
        retry_needed: List[Dict[str, Any]] = []
        for s_i, s_orig in enumerate(flat_segs):
            cands = t1_per_seg[s_i]
            if not cands:
                retry_needed.append({"seg_idx": s_i, "text": s_orig, "cause": "tier1_empty", "existing_cands": []})
                continue
            rec = done_map.get(s_i)
            if not rec or not rec.get("api_ok"):
                retry_needed.append({"seg_idx": s_i, "text": s_orig, "cause": "api_fail", "existing_cands": [c["text"] for c in cands]})
                continue
            verdicts = rec["verdicts"]
            passing = [c for k_i, c in enumerate(cands) if verdicts[f"C{k_i+1}"]["faithful"] == "Y" and verdicts[f"C{k_i+1}"]["usable"] == "Y"]
            passing.sort(key=lambda x: x["ncr"], reverse=True)
            if passing:
                selections[str(s_i)] = {"winner": passing[0], "backups": passing[1:], "n_passing": len(passing)}
            else:
                retry_needed.append({"seg_idx": s_i, "text": s_orig, "cause": "tier3a_rejected", "existing_cands": [c["text"] for c in cands]})

        # Check how many retry_needed already exist in frozen tier3_retry_raw_mlx.json
        frozen_retry = json.loads((CACHE_DIR / f"{pref}_tier3_retry_raw_mlx.json").read_text())
        frozen_retry_ids = {int(it["seg_idx"]) for it in frozen_retry["items"]}
        need_new_mlx = [it for it in retry_needed if it["seg_idx"] not in frozen_retry_ids]

        (ABL_CACHE / f"{pref}_s1s3_init_selections.json").write_text(
            json.dumps({"bench": pref, "n_segs": len(flat_segs), "n_passed": len(selections), "selections": selections}, ensure_ascii=False),
            encoding="utf-8",
        )
        (ABL_CACHE / f"{pref}_s1s3_retry_needed.json").write_text(
            json.dumps({"bench": pref, "n_retry": len(retry_needed), "n_new_mlx_needed": len(need_new_mlx), "items": retry_needed}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(
            f"[S1+S3 Stage3a {pref}] passed={len(selections)}/{len(flat_segs)}, "
            f"retry_needed={len(retry_needed)} (new MLX needed={len(need_new_mlx)})",
            flush=True,
        )


def phase_mlx_retry() -> None:
    """Generate 3 retry candidates only for retry_needed units not already in frozen tier3_retry_raw_mlx.json."""
    import mlx.core as mx
    from fast_decoupled_eval import fast_batch_generate_units
    from mlx_lm import load
    from segment_decoder import DEFAULT_BASE_MODEL

    if mx.metal.is_available():
        mx.set_wired_limit(12 * 1024**3)
    mx.random.seed(20261126)

    v2_adapter = P2 / "checkpoints" / "exp_en_quant_multidomain_3k" / "adapter_best"
    model, tokenizer = None, None

    for pref in ("econ", "md"):
        need = json.loads((ABL_CACHE / f"{pref}_s1s3_retry_needed.json").read_text())["items"]
        frozen = json.loads((CACHE_DIR / f"{pref}_tier3_retry_raw_mlx.json").read_text())
        frozen_map = {int(it["seg_idx"]): it["raw_cands"] for it in frozen["items"]}
        missing = [it for it in need if int(it["seg_idx"]) not in frozen_map]
        out_p = ABL_CACHE / f"{pref}_s1s3_extra_retry_mlx.json"
        if not missing:
            out_p.write_text(json.dumps({"bench": pref, "items": []}, indent=2), encoding="utf-8")
            print(f"[S1+S3 MLX {pref}] 0 new MLX retries needed (100% covered by frozen retry pool).", flush=True)
            continue
        if model is None:
            model, tokenizer = load(str(DEFAULT_BASE_MODEL), adapter_path=str(v2_adapter))
        grid, toks = fast_batch_generate_units(
            model, tokenizer, [x["text"] for x in missing], RETRY_TEMPS, top_p=0.90, batch_size=32, label=f"s1s3_{pref}"
        )
        out_items = [{"seg_idx": it["seg_idx"], "text": it["text"], "raw_cands": cands} for it, cands in zip(missing, grid)]
        out_p.write_text(json.dumps({"bench": pref, "generated_tokens": toks, "items": out_items}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[S1+S3 MLX {pref}] generated {len(out_items)}x3 retry candidates.", flush=True)

    if model is not None:
        del model, tokenizer
        mx.clear_cache()
        gc.collect()


def phase_finalize(max_workers: int = 24) -> None:
    from phase1_tier3a_select import call_deepseek_tier3a  # noqa: E402
    from phase3_finalize_three_tier import call_deepseek_tier3b  # noqa: E402

    ds_cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))["llm"]["providers"]["deepseek"]
    pools = build_stage1_only_pools()

    for pref, info in pools.items():
        ref_rows = load_jsonl(P3 / f"results/generations/{pref}_v2_acad_verifier_targeted_retry.jsonl")
        full_rows = load_jsonl(GEN_DIR / f"{pref}_ours_three_tier.jsonl")
        spans = info["spans"]
        flat_segs = info["flat_segs"]
        init_sel = json.loads((ABL_CACHE / f"{pref}_s1s3_init_selections.json").read_text())
        selections: Dict[int, Dict[str, Any]] = {int(k): v for k, v in init_sel["selections"].items()}
        retry_items = json.loads((ABL_CACHE / f"{pref}_s1s3_retry_needed.json").read_text())["items"]

        # Merge frozen + extra retry raw candidates and apply Stage 1 ONLY (skip Stage 2!)
        frozen = json.loads((CACHE_DIR / f"{pref}_tier3_retry_raw_mlx.json").read_text())
        raw_retry_map = {int(it["seg_idx"]): it["raw_cands"] for it in frozen["items"]}
        extra_p = ABL_CACHE / f"{pref}_s1s3_extra_retry_mlx.json"
        if extra_p.exists():
            for it in json.loads(extra_p.read_text())["items"]:
                raw_retry_map[int(it["seg_idx"])] = it["raw_cands"]

        retry_t1_map: Dict[int, List[Dict[str, Any]]] = {}
        for it in retry_items:
            idx = int(it["seg_idx"])
            if idx in selections or idx not in raw_retry_map:
                continue
            s_orig = flat_segs[idx]
            seen = set(it.get("existing_cands", [])) | {s_orig.strip()}
            kept = []
            for c in raw_retry_map[idx]:
                cc = (c or "").strip()
                if not cc or cc in seen or has_new_raw_latex(s_orig, cc):
                    continue
                chk = check_tier1_segment(s_orig, cc, min_len_ratio=0.70, max_len_ratio=1.32, strict_acronyms=False, forbid_ai_cliches=True)
                if chk["passed"] and chk["net_change_rate"] >= 0.08:
                    seen.add(cc)
                    kept.append({"text": cc, "ncr": float(chk["net_change_rate"]), "harm": 0.0})
            kept.sort(key=lambda x: x["ncr"], reverse=True)
            if kept:
                retry_t1_map[idx] = kept

        # Run Stage 3a on retry candidates
        r_cache_p = ABL_CACHE / f"{pref}_s1s3_retry_audit.jsonl"
        r_done: Dict[int, Dict[str, Any]] = {}
        if r_cache_p.exists():
            for r in load_jsonl(r_cache_p):
                if r.get("api_ok"):
                    r_done[int(r["seg_idx"])] = r

        r_todo = [i for i in sorted(retry_t1_map) if i not in r_done]
        lock = threading.Lock()
        if r_todo:
            with r_cache_p.open("a", encoding="utf-8") as cf:
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                    futs = {ex.submit(call_deepseek_tier3a, flat_segs[i], retry_t1_map[i], ds_cfg): i for i in r_todo}
                    for fut in concurrent.futures.as_completed(futs):
                        idx = futs[fut]
                        rec = {"seg_idx": idx, "n_cands": len(retry_t1_map[idx]), **fut.result()}
                        with lock:
                            r_done[idx] = rec
                            cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            cf.flush()

        n_recov = 0
        for idx, cands in retry_t1_map.items():
            rec = r_done.get(idx)
            if not rec or not rec.get("api_ok"):
                continue
            verdicts = rec["verdicts"]
            passing = [c for k_i, c in enumerate(cands) if verdicts[f"C{k_i+1}"]["faithful"] == "Y" and verdicts[f"C{k_i+1}"]["usable"] == "Y"]
            passing.sort(key=lambda x: x["ncr"], reverse=True)
            if passing:
                n_recov += 1
                selections[idx] = {"winner": passing[0], "backups": passing[1:], "n_passing": len(passing), "from_retry": True}

        # Stage 3b coherence audit (reusing cached Stage 3b when assembled paragraph matches Ours Full)
        full_3b_map = {int(r["para_idx"]): r for r in load_jsonl(CACHE_DIR / f"{pref}_tier3b_para_audit.jsonl") if r.get("api_ok")}
        full_init_sel = json.loads((CACHE_DIR / f"{pref}_tier3a_init_selections.json").read_text())["selections"]

        para_cur_segs = [
            [selections[s_i]["winner"]["text"] if s_i in selections else flat_segs[s_i] for s_i in range(st, ed)]
            for st, ed in spans
        ]
        # Reuse Stage 3b only for paragraphs whose pre-Stage-3b segment texts match Ours Full
        t3b_cache_p = ABL_CACHE / f"{pref}_s1s3_tier3b_audit.jsonl"
        t3b_done: Dict[int, Dict[str, Any]] = {}
        if t3b_cache_p.exists():
            for r in load_jsonl(t3b_cache_p):
                if r.get("api_ok"):
                    t3b_done[int(r["para_idx"])] = r

        todo_3b = []
        for p_i, (st, ed) in enumerate(spans):
            if p_i in t3b_done:
                continue
            # Check if every segment in this paragraph is identical to Ours Full (post-init+retry)
            # Conservative check: if joined text already equals Ours Full output AND Ours Full was ok in 3b, reuse
            if p_i in full_3b_map and full_3b_map[p_i].get("ok", False) and " ".join(para_cur_segs[p_i]).strip() == full_rows[p_i]["output_text"].strip():
                t3b_done[p_i] = full_3b_map[p_i]
            else:
                todo_3b.append(p_i)

        print(f"[S1+S3 Stage3b {pref}] reused={len(t3b_done)}, api_todo={len(todo_3b)}", flush=True)
        if todo_3b:
            with t3b_cache_p.open("a", encoding="utf-8") as cf:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, 20)) as ex:
                    futs = {ex.submit(call_deepseek_tier3b, ref_rows[p_i]["input_text"], para_cur_segs[p_i], ds_cfg): p_i for p_i in todo_3b}
                    for fut in concurrent.futures.as_completed(futs):
                        p_i = futs[fut]
                        rec = {"para_idx": p_i, "eval_id": ref_rows[p_i]["eval_id"], **fut.result()}
                        with lock:
                            t3b_done[p_i] = rec
                            cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            cf.flush()

        # Apply Stage 3b backup substitution + one recheck + final safety lock (exact match with phase3_finalize_three_tier.py)
        final_segs = [list(x) for x in para_cur_segs]
        fb_flags = [[(s_i not in selections) for s_i in range(st, ed)] for st, ed in spans]
        recheck_jobs = []
        for p_i, (st, ed) in enumerate(spans):
            v = t3b_done[p_i]
            if v.get("ok", True) or not v.get("bad_indices"):
                continue
            segs_m, fbs_m = list(final_segs[p_i]), list(fb_flags[p_i])
            used_b = False
            for ob in v["bad_indices"]:
                li = ob - 1
                si = st + li
                if si in selections and selections[si].get("backups"):
                    segs_m[li] = selections[si]["backups"][0]["text"]
                    fbs_m[li] = False
                    used_b = True
                else:
                    segs_m[li] = flat_segs[si]
                    fbs_m[li] = True
            if used_b:
                recheck_jobs.append((p_i, v["bad_indices"], segs_m, fbs_m))
            else:
                final_segs[p_i], fb_flags[p_i] = segs_m, fbs_m

        if recheck_jobs:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(recheck_jobs), 16)) as ex:
                futs = {
                    ex.submit(call_deepseek_tier3b, ref_rows[p_i]["input_text"], segs_m, ds_cfg): (p_i, obads, segs_m, fbs_m)
                    for p_i, obads, segs_m, fbs_m in recheck_jobs
                }
                for fut in concurrent.futures.as_completed(futs):
                    p_i, obads, segs_m, fbs_m = futs[fut]
                    st, ed = spans[p_i]
                    v2 = fut.result()
                    if v2.get("ok", True):
                        final_segs[p_i], fb_flags[p_i] = segs_m, fbs_m
                    else:
                        for ob in set(v2.get("bad_indices", [])) | set(obads):
                            li = ob - 1
                            if 0 <= li < (ed - st):
                                segs_m[li] = flat_segs[st + li]
                                fbs_m[li] = True
                        final_segs[p_i], fb_flags[p_i] = segs_m, fbs_m

        out_records = []
        tot_fb = 0
        for p_i, (st, ed) in enumerate(spans):
            row = ref_rows[p_i]
            orig_p = row["input_text"]
            segs_p, fbs_p = list(final_segs[p_i]), list(fb_flags[p_i])
            joined = " ".join(segs_p).strip()
            n_fb = sum(1 for f in fbs_p if f)
            if not audit_econ_rewrite(orig_p, joined, forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption:
                repaired = list(segs_p)
                for ls in range(ed - st):
                    repaired[ls] = flat_segs[st + ls]
                    if audit_econ_rewrite(orig_p, " ".join(repaired), forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption:
                        joined = " ".join(repaired).strip()
                        # All units through this position have been restored.
                        n_fb = ls + 1 + sum(fbs_p[ls + 1:])
                        break
                else:
                    joined = orig_p
                    n_fb = ed - st
            tot_fb += n_fb
            out_records.append({
                "eval_id": row["eval_id"],
                "discipline": row.get("discipline", "econ_fin"),
                "subset": row["subset"],
                "input_text": orig_p,
                "output_text": joined,
                "meta": {
                    "mode": "stage1_plus_stage3_no_deberta",
                    "n_segments": ed - st,
                    "n_fallback_segments": n_fb,
                    "net_change_rate": compute_net_change_rate(orig_p, joined),
                },
            })

        out_jsonl = GEN_DIR / f"{pref}_stage1_plus_stage3.jsonl"
        with out_jsonl.open("w", encoding="utf-8") as f:
            for r in out_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n_diff_para = sum(1 for a, b in zip(out_records, full_rows) if a["output_text"].strip() != b["output_text"].strip())
        print(
            f"[S1+S3 FINAL {pref}] saved {out_jsonl.name}: "
            f"mean_R={sum(r['meta']['net_change_rate'] for r in out_records)/len(out_records)*100:.2f}%, "
            f"fallback={tot_fb}/{len(flat_segs)} ({tot_fb/len(flat_segs)*100:.2f}%), "
            f"paras_differing_from_full={n_diff_para}/{len(out_records)}",
            flush=True,
        )


def phase_eval(judge_only: bool = False) -> None:
    """Score Stage 1+3 outputs with local RoBERTa/Desklib detectors and Gemini-4-Neon-Medium via agy CLI."""
    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    sys.path.insert(0, str(EXP24 / "baselines" / "src"))
    from blind_llm_judge import JUDGE_PROMPT_TEMPLATE, call_judge_agy  # noqa: E402
    from run_full465_gemini_judge import seed_existing_annotation_cache  # noqa: E402

    ABL_CACHE.mkdir(parents=True, exist_ok=True)
    judge_cache = seed_existing_annotation_cache()
    jcache_orig = EXP24 / "baselines/results/blind_judge/full465_gemini_4_neon_medium_cache.jsonl"
    for r in load_jsonl(jcache_orig):
        if r.get("api_ok") and r.get("pair_sha1"):
            judge_cache[r["pair_sha1"]] = r
    jcache_abl = ABL_CACHE / "judge_cache_s1_s3.jsonl"
    if jcache_abl.exists():
        for r in load_jsonl(jcache_abl):
            if r.get("api_ok") and r.get("pair_sha1"):
                judge_cache[r["pair_sha1"]] = r

    # 1. Judge any new (source, rewrite) pairs via local agy CLI (gemini-4-neon-medium)
    s13_rows = {pref: load_jsonl(GEN_DIR / f"{pref}_stage1_plus_stage3.jsonl") for pref in ("econ", "md")}
    full_rows = {pref: load_jsonl(GEN_DIR / f"{pref}_ours_three_tier.jsonl") for pref in ("econ", "md")}
    new_pairs: Dict[str, Tuple[str, str]] = {}
    for pref, rows in s13_rows.items():
        for r in rows:
            pk = pair_sha1(r["input_text"], r["output_text"])
            if pk not in judge_cache:
                new_pairs[pk] = (r["input_text"], r["output_text"])
    print(f"[S1+S3 Judge] new pairs to score via agy gemini-4-neon-medium: {len(new_pairs)}", flush=True)

    def _run_agy(src: str, rew: str) -> Dict[str, Any]:
        prompt = JUDGE_PROMPT_TEMPLATE.format(source=src, rewrite=rew)
        last_err = ""
        for att in range(1, 5):
            try:
                parsed, meta = call_judge_agy(prompt, model="gemini-4-neon-medium")
                return {"api_ok": True, "attempts": att, **parsed, **meta}
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                time.sleep(min(2.0 * att, 8.0))
        return {"api_ok": False, "error": last_err}

    if new_pairs:
        lock = threading.Lock()
        done_n = 0
        with jcache_abl.open("a", encoding="utf-8") as cf:
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                futs = {ex.submit(_run_agy, src, rew): pk for pk, (src, rew) in new_pairs.items()}
                for fut in concurrent.futures.as_completed(futs):
                    pk = futs[fut]
                    rec = {"pair_sha1": pk, **fut.result()}
                    with lock:
                        done_n += 1
                        if rec.get("api_ok"):
                            judge_cache[pk] = rec
                            cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            cf.flush()
                        if done_n % 20 == 0 or done_n == len(new_pairs):
                            print(f"[S1+S3 Judge] {done_n}/{len(new_pairs)} done", flush=True)

    if judge_only:
        summary_j: Dict[str, Any] = {}
        for pref in ("econ", "md"):
            rows_s13 = s13_rows[pref]
            rows_full = full_rows[pref]
            jf_s13 = sum(1 for r in rows_s13 if judge_cache[pair_sha1(r["input_text"], r["output_text"])]["FAITHFUL"] == "Y")
            ju_s13 = sum(1 for r in rows_s13 if judge_cache[pair_sha1(r["input_text"], r["output_text"])]["USABLE"] == "Y")
            jf_full = sum(1 for r in rows_full if judge_cache[pair_sha1(r["input_text"], r["output_text"])]["FAITHFUL"] == "Y")
            ju_full = sum(1 for r in rows_full if judge_cache[pair_sha1(r["input_text"], r["output_text"])]["USABLE"] == "Y")
            summary_j[pref] = {
                "n": len(rows_s13),
                "diff_paras": sum(1 for a, b in zip(rows_s13, rows_full) if a["output_text"].strip() != b["output_text"].strip()),
                "s13_faith": f"{jf_s13}/{len(rows_s13)} ({jf_s13/len(rows_s13)*100:.1f}%)",
                "s13_usab": f"{ju_s13}/{len(rows_s13)} ({ju_s13/len(rows_s13)*100:.1f}%)",
                "full_faith": f"{jf_full}/{len(rows_full)} ({jf_full/len(rows_full)*100:.1f}%)",
                "full_usab": f"{ju_full}/{len(rows_full)} ({ju_full/len(rows_full)*100:.1f}%)",
            }
        print("[S1+S3 JUDGE-ONLY SUMMARY]", json.dumps(summary_j, indent=2, ensure_ascii=False), flush=True)
        return

    # 2. Score Stage 1+3 AND Ours (Full) AND inputs + dev human texts with retrained detectors (non-destructive)
    det_ckpts = {
        "indep_roberta_large": EXP24 / "detectors/checkpoints/indep_roberta_large_best",
        "adaptive_roberta_large": EXP24 / "detectors/checkpoints/adaptive_roberta_large_best",
        "indomain_roberta_large": EXP24 / "detectors/checkpoints/indomain_roberta_large_best",
        "desklib_academic": "desklib/ai-text-detector-academic-v1.01",
    }
    dev_h = {
        "econ": [r["human_text"] for r in load_jsonl(P1 / "data/raw_dev_sources_140.jsonl")],
        "md": [r["human_text"] for r in load_jsonl(P2 / "data/raw_dev_multidomain.jsonl")],
    }
    all_texts: Dict[str, str] = {}
    for pref in ("econ", "md"):
        for t in dev_h[pref]:
            all_texts[sha1(t)] = t
        for r in s13_rows[pref]:
            all_texts[sha1(r["input_text"])] = r["input_text"]
            all_texts[sha1(r["output_text"])] = r["output_text"]
        for r in full_rows[pref]:
            all_texts[sha1(r["output_text"])] = r["output_text"]

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    retrained_cache_p = ABL_CACHE / "detector_scores_retrained.json"
    retrained_scores: Dict[str, Dict[str, float]] = (
        json.loads(retrained_cache_p.read_text(encoding="utf-8")) if retrained_cache_p.exists() else {}
    )

    for slot, ckpt in det_ckpts.items():
        if isinstance(ckpt, Path) and not ckpt.exists():
            print(f"[S1+S3 Det {slot}] SKIP (checkpoint missing: {ckpt})", flush=True)
            continue
        sc = retrained_scores.setdefault(slot, {})
        missing = {k: v for k, v in all_texts.items() if k not in sc}
        print(f"[S1+S3 Det {slot}] scoring {len(missing)} texts on {device}", flush=True)
        if missing:
            keys = list(missing.keys())
            txts = [missing[k] for k in keys]
            if slot == "desklib_academic":
                sys.path.insert(0, str(P1 / "src" / "eval"))
                from detectors_en import DesklibAcademicDetector  # noqa: E402
                det = DesklibAcademicDetector(model_id=str(ckpt))
                probs = det.score_texts(txts, batch_size=8)
                for k, p in zip(keys, probs):
                    sc[k] = float(p)
                del det
            else:
                tok = AutoTokenizer.from_pretrained(str(ckpt))
                mod = AutoModelForSequenceClassification.from_pretrained(str(ckpt)).to(device).eval()
                with torch.no_grad():
                    for st in range(0, len(txts), 16):
                        enc = tok(txts[st : st + 16], truncation=True, max_length=512, padding=True, return_tensors="pt").to(device)
                        if device == "mps":
                            with torch.autocast(device_type="mps", dtype=torch.bfloat16):
                                logits = mod(**enc).logits
                        else:
                            logits = mod(**enc).logits
                        logits = logits.float()
                        if logits.shape[-1] == 1:
                            probs = torch.sigmoid(logits.squeeze(-1)).cpu().tolist()
                        else:
                            probs = torch.softmax(logits, dim=-1)[:, 1].cpu().tolist()
                        for k, p in zip(keys[st : st + 16], probs):
                            sc[k] = float(p)
                del mod, tok
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            gc.collect()
            retrained_cache_p.write_text(json.dumps(retrained_scores, ensure_ascii=False), encoding="utf-8")

    # 3. Compute paired apples-to-apples summary (Stage 1+3 vs Ours Full on identical retrained detectors)
    summary: Dict[str, Any] = {}
    for pref in ("econ", "md"):
        rows_s13 = s13_rows[pref]
        rows_full = full_rows[pref]
        jf_s13 = sum(1 for r in rows_s13 if judge_cache[pair_sha1(r["input_text"], r["output_text"])]["FAITHFUL"] == "Y")
        ju_s13 = sum(1 for r in rows_s13 if judge_cache[pair_sha1(r["input_text"], r["output_text"])]["USABLE"] == "Y")
        jf_full = sum(1 for r in rows_full if judge_cache[pair_sha1(r["input_text"], r["output_text"])]["FAITHFUL"] == "Y")
        ju_full = sum(1 for r in rows_full if judge_cache[pair_sha1(r["input_text"], r["output_text"])]["USABLE"] == "Y")
        zfc_s13 = [audit_econ_rewrite(r["input_text"], r["output_text"], forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption for r in rows_s13]
        zfc_full = [audit_econ_rewrite(r["input_text"], r["output_text"], forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption for r in rows_full]
        det_m = {}
        for slot, sc in retrained_scores.items():
            h_dev = np.asarray([sc[sha1(t)] for t in dev_h[pref]])
            tau5, tau1 = float(np.quantile(h_dev, 0.95)), float(np.quantile(h_dev, 0.99))
            f5 = [i for i, r in enumerate(rows_s13) if sc[sha1(r["input_text"])] > tau5]
            f1 = [i for i, r in enumerate(rows_s13) if sc[sha1(r["input_text"])] > tau1]
            p5_s13 = sum(1 for i in f5 if sc[sha1(rows_s13[i]["output_text"])] <= tau5 and zfc_s13[i])
            p1_s13 = sum(1 for i in f1 if sc[sha1(rows_s13[i]["output_text"])] <= tau1 and zfc_s13[i])
            p5_full = sum(1 for i in f5 if sc[sha1(rows_full[i]["output_text"])] <= tau5 and zfc_full[i])
            p1_full = sum(1 for i in f1 if sc[sha1(rows_full[i]["output_text"])] <= tau1 and zfc_full[i])
            det_m[slot] = {
                "n_flagged_5": len(f5),
                "s13_pass5_pct": round(p5_s13 / max(len(f5), 1) * 100, 1),
                "full_retrained_pass5_pct": round(p5_full / max(len(f5), 1) * 100, 1),
                "delta_pass5_pp": round((p5_s13 - p5_full) / max(len(f5), 1) * 100, 2),
                "n_flagged_1": len(f1),
                "s13_pass1_pct": round(p1_s13 / max(len(f1), 1) * 100, 1),
                "full_retrained_pass1_pct": round(p1_full / max(len(f1), 1) * 100, 1),
                "delta_pass1_pp": round((p1_s13 - p1_full) / max(len(f1), 1) * 100, 2),
            }
        summary[pref] = {
            "n_paragraphs": len(rows_s13),
            "n_paras_differing_from_full": sum(1 for a, b in zip(rows_s13, rows_full) if a["output_text"].strip() != b["output_text"].strip()),
            "rule_pass_pct": round(sum(zfc_s13) / len(rows_s13) * 100, 1),
            "mean_edit_pct": round(sum(r["meta"]["net_change_rate"] for r in rows_s13) / len(rows_s13) * 100, 1),
            "unit_fallback_pct": round(sum(r["meta"]["n_fallback_segments"] for r in rows_s13) / sum(r["meta"]["n_segments"] for r in rows_s13) * 100, 1),
            "judge_faith_s13": f"{jf_s13}/{len(rows_s13)} ({jf_s13/len(rows_s13)*100:.1f}%)",
            "judge_usab_s13": f"{ju_s13}/{len(rows_s13)} ({ju_s13/len(rows_s13)*100:.1f}%)",
            "judge_faith_full": f"{jf_full}/{len(rows_full)} ({jf_full/len(rows_full)*100:.1f}%)",
            "judge_usab_full": f"{ju_full}/{len(rows_full)} ({ju_full/len(rows_full)*100:.1f}%)",
            "detectors_paired_retrained": det_m,
        }

    out_p = RES_DIR / "stage1_plus_stage3_ablation_summary.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("dry_run", "stage3a", "mlx_retry", "finalize", "eval"), required=True)
    ap.add_argument("--max-workers", type=int, default=24)
    ap.add_argument("--fresh-all", action="store_true")
    ap.add_argument("--judge-only", action="store_true")
    args = ap.parse_args()
    if args.phase == "dry_run":
        phase_dry_run()
    elif args.phase == "stage3a":
        phase_stage3a(max_workers=args.max_workers, fresh_all=args.fresh_all)
    elif args.phase == "mlx_retry":
        phase_mlx_retry()
    elif args.phase == "finalize":
        phase_finalize(max_workers=args.max_workers)
    elif args.phase == "eval":
        phase_eval(judge_only=args.judge_only)


if __name__ == "__main__":
    main()
