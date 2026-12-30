#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Two-Sided Human Rewrite Three-Tier Pipeline (`run_twosided_human_three_tier.py`):
Applies the EXACT same Tier 3a (`DeepSeek-V4.1-Flash` thinking audit-only selector) +
optional Phase-2 low-temp retry + Tier 3b paragraph cross-sentence audit + v2.1 safety lock
to the 390 pre-2022-11 human test originals (`frozen_test_en.jsonl` 150 + `test_quant_multidomain_en.jsonl` 240),
starting from `three_tier/cache/twosided_human_{econ,md}_t12_cands.json` produced by `@detectors`.

Outputs:
  - `three_tier/generations/twosided_human_{econ,md}_ours_three_tier.jsonl` (+ `.stats.json`)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
CFG_PATH = ROOT / "config.json"
V1_DATA = ROOT / "supporting" / "econ_hip_v1" / "data"
V2_DATA = ROOT / "supporting" / "multidomain_v2" / "data"
P1_MOD = ROOT / "supporting" / "econ_hip_v1" / "src" / "modeling"
SKILL_SCRIPTS = ROOT / "src" / "verifiers"
TT_DIR = ROOT / "data" / "results" / "three_tier"
SRC_DIR = TT_DIR / "src"
CACHE_DIR = TT_DIR / "cache"
GEN_DIR = TT_DIR / "generations"

for p in (SRC_DIR, P1_MOD, SKILL_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from check_econ_rewrite_en import audit_econ_rewrite  # noqa: E402
from phase1_tier3a_select import call_deepseek_tier3a, has_new_raw_latex  # noqa: E402
from phase3_finalize_three_tier import (  # noqa: E402
    call_deepseek_tier3b,
    normalize_retry_cands_file,
)
from tier1_symbolic_en import (  # noqa: E402
    check_tier1_segment,
    compute_anchor_density,
    compute_net_change_rate,
)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_human_refs(pref: str) -> List[Dict[str, Any]]:
    if pref == "econ":
        raw = load_jsonl(V1_DATA / "frozen_test_en.jsonl")
        return [
            {
                "eval_id": f"{r['sample_id']}_HUMAN",
                "discipline": "econ_fin",
                "subset": "HUMAN",
                "input_text": r["human_text"],
            }
            for r in raw
        ]
    else:
        raw = load_jsonl(V2_DATA / "test_quant_multidomain_en.jsonl")
        return [
            {
                "eval_id": f"{r['sample_id']}_HUMAN",
                "discipline": r["discipline"],
                "subset": "HUMAN",
                "input_text": r["human_text"],
            }
            for r in raw
        ]


def normalize_t12_input(path: Path) -> Dict[str, Any]:
    """Flexible loader for `twosided_human_{econ,md}_t12_cands.json` from `@detectors`."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    spans = [tuple(x) for x in raw["spans"]]
    flat_segs: List[str] = raw["flat_segs"]
    raw_cands = raw.get("t12_per_seg") or raw.get("t12_cands") or raw.get("cand_grid")
    if isinstance(raw_cands, dict):
        raw_list = [raw_cands.get(str(i), []) for i in range(len(flat_segs))]
    else:
        raw_list = raw_cands

    t12_per_seg: List[List[Dict[str, Any]]] = []
    for s_i, s_orig in enumerate(flat_segs):
        seen = set()
        kept = []
        for c in raw_list[s_i]:
            if isinstance(c, dict):
                txt = str(c.get("text", "")).strip()
                ncr = c.get("ncr", c.get("net_change_rate"))
                harm = float(c.get("harm", c.get("harmonic_score", 0.9)))
            else:
                txt = str(c or "").strip()
                ncr = None
                harm = 0.9
            if not txt or txt in seen or has_new_raw_latex(s_orig, txt):
                continue
            seen.add(txt)
            if ncr is None:
                chk = check_tier1_segment(
                    s_orig, txt, min_len_ratio=0.70, max_len_ratio=1.32, strict_acronyms=False, forbid_ai_cliches=True
                )
                if not (chk["passed"] and chk["net_change_rate"] >= 0.08):
                    continue
                ncr = float(chk["net_change_rate"])
            else:
                ncr = float(ncr)
            kept.append({"text": txt, "ncr": ncr, "harm": harm})
        kept.sort(key=lambda x: (x["ncr"], x["harm"]), reverse=True)
        t12_per_seg.append(kept)

    return {
        "spans": spans,
        "flat_segs": flat_segs,
        "t12_per_seg": t12_per_seg,
        "base_wall_sec": float(raw.get("wall_sec", raw.get("mlx_wall_sec", 0.0))),
    }


def run_phase1(pref: str, ds_cfg: Dict[str, Any], max_workers: int) -> Dict[str, Any]:
    t12 = normalize_t12_input(CACHE_DIR / f"twosided_human_{pref}_t12_cands.json")
    flat_segs = t12["flat_segs"]
    t12_per_seg = t12["t12_per_seg"]
    target_indices = [i for i in range(len(flat_segs)) if len(t12_per_seg[i]) > 0]

    cache_p = CACHE_DIR / f"twosided_human_{pref}_tier3a_audit.jsonl"
    done_map: Dict[int, Dict[str, Any]] = {}
    if cache_p.exists():
        for r in load_jsonl(cache_p):
            if r.get("api_ok"):
                done_map[int(r["seg_idx"])] = r
        print(f"[TS-Tier3a {pref}] Resuming {len(done_map)}/{len(target_indices)}", flush=True)

    todo = [i for i in target_indices if i not in done_map]
    lock = threading.Lock()
    t0 = time.time()
    n_fail = 0
    if todo:
        with cache_p.open("a", encoding="utf-8") as cf:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                futs = {ex.submit(call_deepseek_tier3a, flat_segs[i], t12_per_seg[i], ds_cfg): i for i in todo}
                done_c = len(done_map)
                for fut in concurrent.futures.as_completed(futs):
                    idx = futs[fut]
                    rec = {"seg_idx": idx, "n_cands": len(t12_per_seg[idx]), **fut.result()}
                    with lock:
                        done_map[idx] = rec
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cf.flush()
                        done_c += 1
                        if not rec["api_ok"]:
                            n_fail += 1
                        if done_c % 100 == 0 or done_c == len(target_indices):
                            print(
                                f"[TS-Tier3a {pref}] {done_c}/{len(target_indices)} done "
                                f"(fails={n_fail}, elapsed={time.time()-t0:.1f}s)",
                                flush=True,
                            )
    wall_sec = round(time.time() - t0, 2)

    selections: Dict[str, Any] = {}
    retry_needed: List[Dict[str, Any]] = []
    for s_i, s_orig in enumerate(flat_segs):
        cands = t12_per_seg[s_i]
        if not cands:
            retry_needed.append({"seg_idx": s_i, "text": s_orig, "cause": "tier12_empty"})
            continue
        rec = done_map[s_i]
        if not rec.get("api_ok"):
            retry_needed.append({"seg_idx": s_i, "text": s_orig, "cause": "tier3a_api_failed"})
            continue
        verdicts = rec["verdicts"]
        passing = [c for k_i, c in enumerate(cands) if verdicts[f"C{k_i+1}"]["faithful"] == "Y" and verdicts[f"C{k_i+1}"]["usable"] == "Y"]
        passing.sort(key=lambda x: (x["ncr"], x["harm"]), reverse=True)
        if passing:
            selections[str(s_i)] = {"winner": passing[0], "backups": passing[1:], "n_passing": len(passing)}
        else:
            retry_needed.append({"seg_idx": s_i, "text": s_orig, "cause": "tier3a_all_rejected"})

    (CACHE_DIR / f"twosided_human_{pref}_tier3a_init_selections.json").write_text(
        json.dumps(
            {
                "bench": pref,
                "n_segs": len(flat_segs),
                "n_t3_passed": len(selections),
                "n_retry_needed": len(retry_needed),
                "n_api_failed": n_fail,
                "wall_sec": wall_sec,
                "base_wall_sec": t12["base_wall_sec"],
                "selections": selections,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (CACHE_DIR / f"twosided_human_{pref}_tier3_retry_needed.json").write_text(
        json.dumps(
            {
                "bench": pref,
                "n_total_segments": len(flat_segs),
                "n_retry_needed": len(retry_needed),
                "retry_temps": [0.25, 0.40, 0.55],
                "items": retry_needed,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(
        f"[TS-Phase1 {pref}] passed={len(selections)}/{len(flat_segs)} ({len(selections)/len(flat_segs)*100:.2f}%), "
        f"retry_needed={len(retry_needed)}, api_fails={n_fail}",
        flush=True,
    )
    return {"passed": len(selections), "n_segs": len(flat_segs), "retry_needed": len(retry_needed), "api_fails": n_fail}


def run_finalize(pref: str, ds_cfg: Dict[str, Any], max_workers: int) -> Dict[str, Any]:
    ref_rows = load_human_refs(pref)
    t12 = normalize_t12_input(CACHE_DIR / f"twosided_human_{pref}_t12_cands.json")
    init_sel = json.loads((CACHE_DIR / f"twosided_human_{pref}_tier3a_init_selections.json").read_text(encoding="utf-8"))

    spans = t12["spans"]
    flat_segs = t12["flat_segs"]
    selections: Dict[int, Dict[str, Any]] = {int(k): v for k, v in init_sel["selections"].items()}

    # Optional retry cands if present
    retry_p = CACHE_DIR / f"twosided_human_{pref}_tier3_retry_cands.json"
    retry_map, retry_mlx_sec = normalize_retry_cands_file(retry_p, flat_segs)
    retry_todo_indices = sorted(i for i in retry_map if i not in selections)
    retry_cache_p = CACHE_DIR / f"twosided_human_{pref}_tier3a_retry_audit.jsonl"

    retry_done: Dict[int, Dict[str, Any]] = {}
    if retry_cache_p.exists():
        for r in load_jsonl(retry_cache_p):
            if r.get("api_ok"):
                retry_done[int(r["seg_idx"])] = r

    todo_r = [i for i in retry_todo_indices if i not in retry_done]
    lock = threading.Lock()
    t0_r = time.time()
    n_r_fail = 0
    if todo_r:
        with retry_cache_p.open("a", encoding="utf-8") as cf:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                futs = {ex.submit(call_deepseek_tier3a, flat_segs[i], retry_map[i], ds_cfg): i for i in todo_r}
                for fut in concurrent.futures.as_completed(futs):
                    idx = futs[fut]
                    rec = {"seg_idx": idx, "n_cands": len(retry_map[idx]), **fut.result()}
                    with lock:
                        retry_done[idx] = rec
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cf.flush()
                        if not rec["api_ok"]:
                            n_r_fail += 1
    retry_t3a_wall = round(time.time() - t0_r, 2)

    n_retry_rec = 0
    for idx in retry_todo_indices:
        rec = retry_done.get(idx)
        if not rec or not rec.get("api_ok"):
            continue
        v = rec["verdicts"]
        passing = [c for k_i, c in enumerate(retry_map[idx]) if v[f"C{k_i+1}"]["faithful"] == "Y" and v[f"C{k_i+1}"]["usable"] == "Y"]
        passing.sort(key=lambda x: (x["ncr"], x["harm"]), reverse=True)
        if passing:
            n_retry_rec += 1
            selections[idx] = {"winner": passing[0], "backups": passing[1:], "n_passing": len(passing), "from_retry": True}

    # Tier 3b paragraph audit
    para_cur_segs = [
        [selections[s_i]["winner"]["text"] if s_i in selections else flat_segs[s_i] for s_i in range(st, ed)]
        for (st, ed) in spans
    ]
    t3b_cache_p = CACHE_DIR / f"twosided_human_{pref}_tier3b_para_audit.jsonl"
    t3b_done: Dict[int, Dict[str, Any]] = {}
    if t3b_cache_p.exists():
        for r in load_jsonl(t3b_cache_p):
            if r.get("api_ok"):
                t3b_done[int(r["para_idx"])] = r

    todo_p = [i for i in range(len(ref_rows)) if i not in t3b_done]
    t0_3b = time.time()
    n_3b_fail = 0
    if todo_p:
        with t3b_cache_p.open("a", encoding="utf-8") as cf:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, 24)) as ex:
                futs = {ex.submit(call_deepseek_tier3b, ref_rows[i]["input_text"], para_cur_segs[i], ds_cfg): i for i in todo_p}
                done_p = len(t3b_done)
                for fut in concurrent.futures.as_completed(futs):
                    p_i = futs[fut]
                    rec = {"para_idx": p_i, "eval_id": ref_rows[p_i]["eval_id"], **fut.result()}
                    with lock:
                        t3b_done[p_i] = rec
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cf.flush()
                        done_p += 1
                        if not rec["api_ok"]:
                            n_3b_fail += 1
                        if done_p % 50 == 0 or done_p == len(ref_rows):
                            print(f"[TS-Tier3b {pref}] {done_p}/{len(ref_rows)} done (fails={n_3b_fail}, elapsed={time.time()-t0_3b:.1f}s)", flush=True)

    final_segs_by_para = [list(x) for x in para_cur_segs]
    fb_flags_by_para = [[(s_i not in selections) for s_i in range(st, ed)] for (st, ed) in spans]
    recheck_jobs = []
    n_3b_flagged = 0
    for p_i, (st, ed) in enumerate(spans):
        v = t3b_done[p_i]
        if v.get("ok", True) or not v.get("bad_indices"):
            continue
        n_3b_flagged += 1
        segs_mod = list(final_segs_by_para[p_i])
        fbs_mod = list(fb_flags_by_para[p_i])
        used_b = False
        for ob in v["bad_indices"]:
            loc_i = ob - 1
            s_i = st + loc_i
            if s_i in selections and selections[s_i].get("backups"):
                segs_mod[loc_i] = selections[s_i]["backups"][0]["text"]
                fbs_mod[loc_i] = False
                used_b = True
            else:
                segs_mod[loc_i] = flat_segs[s_i]
                fbs_mod[loc_i] = True
        if used_b:
            recheck_jobs.append((p_i, v["bad_indices"], segs_mod, fbs_mod))
        else:
            final_segs_by_para[p_i] = segs_mod
            fb_flags_by_para[p_i] = fbs_mod

    if recheck_jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(recheck_jobs), 16)) as ex:
            futs = {
                ex.submit(call_deepseek_tier3b, ref_rows[p_i]["input_text"], segs_mod, ds_cfg): (p_i, orig_bads, segs_mod, fbs_mod)
                for (p_i, orig_bads, segs_mod, fbs_mod) in recheck_jobs
            }
            for fut in concurrent.futures.as_completed(futs):
                p_i, orig_bads, segs_mod, fbs_mod = futs[fut]
                st, ed = spans[p_i]
                v2 = fut.result()
                if not v2.get("ok", True):
                    for ob in set(v2.get("bad_indices", [])) | set(orig_bads):
                        loc_i = ob - 1
                        if 0 <= loc_i < (ed - st):
                            segs_mod[loc_i] = flat_segs[st + loc_i]
                            fbs_mod[loc_i] = True
                final_segs_by_para[p_i] = segs_mod
                fb_flags_by_para[p_i] = fbs_mod

    t3b_wall = round(time.time() - t0_3b, 2)

    GEN_DIR.mkdir(parents=True, exist_ok=True)
    out_records = []
    tot_fb = 0
    para_locks = 0
    for p_i, (st, ed) in enumerate(spans):
        row = ref_rows[p_i]
        orig_p = row["input_text"]
        segs_p = list(final_segs_by_para[p_i])
        fbs_p = list(fb_flags_by_para[p_i])
        joined = " ".join(segs_p).strip()
        n_fb = sum(1 for f in fbs_p if f)
        locked = False
        if not audit_econ_rewrite(orig_p, joined, forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption:
            repaired = list(segs_p)
            for loc_s in range(ed - st):
                repaired[loc_s] = flat_segs[st + loc_s]
                if audit_econ_rewrite(orig_p, " ".join(repaired), forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption:
                    joined = " ".join(repaired).strip()
                    if not fbs_p[loc_s]:
                        n_fb += 1
                    break
            else:
                joined = orig_p
                n_fb = ed - st
                locked = True
                para_locks += 1
        tot_fb += n_fb
        out_records.append(
            {
                "eval_id": row["eval_id"],
                "discipline": row["discipline"],
                "subset": "HUMAN",
                "input_text": orig_p,
                "output_text": joined,
                "meta": {
                    "mode": "twosided_human_ours_three_tier",
                    "n_segments": ed - st,
                    "n_rewritten_segments": (ed - st) - n_fb,
                    "n_fallback_segments": n_fb,
                    "para_safety_locked": locked,
                    "anchor_density": compute_anchor_density(orig_p),
                    "net_change_rate": compute_net_change_rate(orig_p, joined),
                },
            }
        )

    out_jsonl = GEN_DIR / f"twosided_human_{pref}_ours_three_tier.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in out_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    zfc = sum(
        1 for rec in out_records
        if audit_econ_rewrite(rec["input_text"], rec["output_text"], forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption
    ) / max(len(out_records), 1)
    ncr = sum(rec["meta"]["net_change_rate"] for rec in out_records) / max(len(out_records), 1)
    stats = {
        "mode": "twosided_human_ours_three_tier",
        "bench": pref,
        "n_paragraphs": len(out_records),
        "n_total_segments": len(flat_segs),
        "zero_factual_corruption_v21": round(zfc, 4),
        "mean_net_change_rate": round(ncr, 4),
        "phase1_passed_segments": int(init_sel["n_t3_passed"]),
        "retry_recovered_segments": n_retry_rec,
        "tier3b_flagged_paragraphs": n_3b_flagged,
        "final_fallback_segments": tot_fb,
        "segment_fallback_rate": round(tot_fb / max(len(flat_segs), 1), 4),
        "paragraph_lock_rate": round(para_locks / max(len(out_records), 1), 4),
        "api_failures_total": int(init_sel["n_api_failed"]) + n_r_fail + n_3b_fail,
        "wall_sec_total": round(float(init_sel["base_wall_sec"]) + float(init_sel["wall_sec"]) + retry_mlx_sec + retry_t3a_wall + t3b_wall, 2),
    }
    (GEN_DIR / f"twosided_human_{pref}_ours_three_tier.stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[TS-FINAL {pref}] {json.dumps(stats, ensure_ascii=False)}", flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("phase1", "finalize", "all_no_retry"), required=True)
    ap.add_argument("--max-workers", type=int, default=32)
    args = ap.parse_args()
    ds_cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))["llm"]["providers"]["deepseek"]
    for pref in ("econ", "md"):
        if args.phase == "phase1":
            run_phase1(pref, ds_cfg, args.max_workers)
        elif args.phase == "finalize":
            run_finalize(pref, ds_cfg, args.max_workers)
        else:
            run_phase1(pref, ds_cfg, args.max_workers)
            run_finalize(pref, ds_cfg, args.max_workers)


if __name__ == "__main__":
    main()
