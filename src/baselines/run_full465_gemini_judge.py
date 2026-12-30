#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Full 465-Paragraph External Blind Strong-Model Judge Evaluation (`gemini-4-neon-medium`).

Strictly reuses `blind_llm_judge.JUDGE_PROMPT_TEMPLATE` and `call_judge_agy` verbatim
(zero prompt modification; system names hidden; never reads `_key/`).

Covers 6 core systems across 11 files (2,550 paragraphs total):
  - ours_three_tier       (econ 225 + md 240)
  - ours_wo_tier3         (econ 225 + md 240)
  - inst_deepseek_twotier (econ 225 + md 240)
  - inst_deepseek_prompt  (econ 225 + md 240)
  - official_hip_r3       (econ 225 + md 240)
  - bertscore_bo4_hip     (econ 225)

Features:
  - Content-addressed SHA-1 cache (`sha1(source + "\\n<SEP>\\n" + rewrite)`),
    automatically seeding all 144 existing judgments from `annotation_main_judge_agy_gemini-4-neon-medium.jsonl`
    joined via `annotation_main.xlsx` (`SOURCE`, `REWRITE` only — never reads `_key/`).
  - Concurrent `agy` execution with automatic retries until 0 API failures and incremental JSONL checkpointing.
  - Reports per-benchmark (`econ_225`, `multidomain_240`, `combined_465`) and per-subset (`all`, `H2L`, `G`)
    `FAITHFUL` rate, `USABLE` rate, Wilson 95% CI, `E1..E10` counts, AND paired exact McNemar test
    for `ours_three_tier` vs `ours_wo_tier3` across all 465 paragraphs!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import random
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from openpyxl import load_workbook

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
EXP_DIR = ROOT / "data" / "results"
BASE_DIR = EXP_DIR / "baselines"
SRC_DIR = BASE_DIR / "src"
OUT_DIR = BASE_DIR / "results" / "blind_judge"

P1_GEN = ROOT / "supporting" / "econ_hip_v1" / "results" / "generations"
P2_GEN = ROOT / "supporting" / "multidomain_v2" / "results" / "generations"
AV_GEN = ROOT / "supporting" / "deberta_verifier" / "results" / "generations"
TT_GEN = EXP_DIR / "three_tier" / "generations"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from blind_llm_judge import (  # noqa: E402
    ERR_COLS,
    JUDGE_PROMPT_TEMPLATE,
    call_judge_agy,
)

MODEL_ID = "gemini-4-neon-medium"

# Priority order: evaluate ours_three_tier & ours_wo_tier3 first so paired comparison is ready earliest
SYSTEM_SPECS: List[Tuple[str, str, Path]] = [
    ("econ_225", "ours_three_tier", TT_GEN / "econ_ours_three_tier.jsonl"),
    ("multidomain_240", "ours_three_tier", TT_GEN / "md_ours_three_tier.jsonl"),
    ("econ_225", "ours_wo_tier3", AV_GEN / "econ_v2_acad_verifier_targeted_retry.jsonl"),
    ("multidomain_240", "ours_wo_tier3", AV_GEN / "md_v2_acad_verifier_targeted_retry.jsonl"),
    ("econ_225", "inst_deepseek_twotier", BASE_DIR / "generations" / "econ_inst_deepseek_twotier.jsonl"),
    ("multidomain_240", "inst_deepseek_twotier", BASE_DIR / "generations" / "md_inst_deepseek_twotier.jsonl"),
    ("econ_225", "inst_deepseek_prompt", BASE_DIR / "generations" / "econ_inst_deepseek_prompt.jsonl"),
    ("multidomain_240", "inst_deepseek_prompt", BASE_DIR / "generations" / "md_inst_deepseek_prompt.jsonl"),
    ("econ_225", "official_hip_r3", P1_GEN / "official_hip_r3.jsonl"),
    ("multidomain_240", "official_hip_r3", P2_GEN / "md_official_hip_r3.jsonl"),
    ("econ_225", "bertscore_bo4_hip", P1_GEN / "depo_bertscore_soft.jsonl"),
]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def pair_sha1(src: str, rew: str) -> str:
    return hashlib.sha1((src.strip() + "\n<SEP>\n" + rew.strip()).encode("utf-8")).hexdigest()


def wilson_ci95(k: int, n: int, z: float = 1.959963984540054) -> List[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum_{i=0..k} C(n, i) * 0.5^n * 2
    prob = 0.0
    for i in range(k + 1):
        prob += math.comb(n, i) * (0.5 ** n)
    return min(1.0, 2.0 * prob)


def seed_existing_annotation_cache() -> Dict[str, Dict[str, Any]]:
    """Seeds cache from `annotation_main_judge_agy_gemini-4-neon-medium.jsonl` joined with
    `annotation_main.xlsx` (SOURCE & REWRITE columns ONLY — never reads `_key/`)."""
    seeded: Dict[str, Dict[str, Any]] = {}
    ann_jsonl = OUT_DIR / "annotation_main_judge_agy_gemini-4-neon-medium.jsonl"
    ann_xlsx = EXP_DIR / "annotation" / "annotation_main.xlsx"
    if not (ann_jsonl.exists() and ann_xlsx.exists()):
        return seeded

    verdicts_by_item = {r["item_id"]: r for r in load_jsonl(ann_jsonl) if r.get("api_ok")}
    wb = load_workbook(ann_xlsx, data_only=True)
    ws = wb.active
    hdr = [c.value for c in ws[1]]
    for vals in ws.iter_rows(min_row=2, values_only=True):
        d = dict(zip(hdr, vals))
        item = str(d.get("ITEM") or "").strip()
        src = str(d.get("SOURCE (input draft)") or "").strip()
        rew = str(d.get("REWRITE") or "").strip()
        if item in verdicts_by_item and src and rew:
            pk = pair_sha1(src, rew)
            v = dict(verdicts_by_item[item])
            v["pair_sha1"] = pk
            v["seeded_from"] = f"annotation_main:{item}"
            seeded[pk] = v
    return seeded


def summarize_slice(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    f_ok = sum(1 for r in records if r["FAITHFUL"] == "Y")
    u_ok = sum(1 for r in records if r["USABLE"] == "Y")
    err_cnt = {e: sum(1 for r in records if r.get(e)) for e in ERR_COLS}
    return {
        "n": n,
        "faithful_n": f_ok,
        "faithful_rate": round(f_ok / max(n, 1), 4),
        "faithful_ci95": wilson_ci95(f_ok, n),
        "usable_n": u_ok,
        "usable_rate": round(u_ok / max(n, 1), 4),
        "usable_ci95": wilson_ci95(u_ok, n),
        "error_counts": err_cnt,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-workers", type=int, default=10)
    ap.add_argument("--max-retries", type=int, default=6)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = OUT_DIR / "full465_gemini_4_neon_medium_cache.jsonl"

    # Load cache: first seed 144 from annotation_main, then overlay incremental cache file
    cache: Dict[str, Dict[str, Any]] = seed_existing_annotation_cache()
    n_seeded = len(cache)
    if cache_path.exists():
        for r in load_jsonl(cache_path):
            if r.get("api_ok") and r.get("pair_sha1"):
                cache[r["pair_sha1"]] = r
    print(f"[Cache] Seeded {n_seeded} from annotation_main; total cached OK pairs={len(cache)}", flush=True)

    # Collect all unique (src, rew) pairs across the 11 files in priority order
    loaded_files: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    unique_jobs: List[Tuple[str, str, str]] = []  # (pk, src, rew)
    seen_pks = set(cache.keys())
    total_rows = 0

    for bench, sys_name, path in SYSTEM_SPECS:
        rows = load_jsonl(path)
        loaded_files[(bench, sys_name)] = rows
        total_rows += len(rows)
        for r in rows:
            src = r["input_text"].strip()
            rew = r["output_text"].strip()
            pk = pair_sha1(src, rew)
            if pk not in seen_pks:
                seen_pks.add(pk)
                unique_jobs.append((pk, src, rew))

    print(
        f"[Plan] 11 files, {total_rows} total paragraphs, {len(cache)} already cached, "
        f"{len(unique_jobs)} unique pairs to judge via {MODEL_ID} ({args.max_workers} workers)",
        flush=True,
    )

    # Shuffle inside priority chunks of ~450 so system names stay blind while keeping ours_three_tier first!
    chunk_sz = 465
    ordered_jobs: List[Tuple[str, str, str]] = []
    rng = random.Random(20261124)
    for st in range(0, len(unique_jobs), chunk_sz):
        ch = unique_jobs[st : st + chunk_sz]
        rng.shuffle(ch)
        ordered_jobs.extend(ch)

    lock = threading.Lock()
    t0 = time.time()
    completed = 0
    n_fail = 0

    def _worker(job: Tuple[str, str, str]) -> Dict[str, Any]:
        pk, src, rew = job
        prompt = JUDGE_PROMPT_TEMPLATE.format(source=src, rewrite=rew)
        last_err = ""
        for att in range(1, args.max_retries + 1):
            try:
                verdict, meta = call_judge_agy(prompt, model=MODEL_ID)
                return {
                    "pair_sha1": pk,
                    "api_ok": True,
                    "attempts": att,
                    **verdict,
                    **meta,
                }
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {str(exc)[:180]}"
                time.sleep(min(3.0 * att, 15.0))
        return {
            "pair_sha1": pk,
            "api_ok": False,
            "attempts": args.max_retries,
            "api_error": last_err,
            "FAITHFUL": "ERR",
            "USABLE": "ERR",
        }

    if ordered_jobs:
        with cache_path.open("a", encoding="utf-8") as cf:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as ex:
                futs = [ex.submit(_worker, j) for j in ordered_jobs]
                for fut in concurrent.futures.as_completed(futs):
                    rec = fut.result()
                    with lock:
                        if rec["api_ok"]:
                            cache[rec["pair_sha1"]] = rec
                        else:
                            n_fail += 1
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cf.flush()
                        completed += 1
                        if completed % 50 == 0 or completed == len(ordered_jobs):
                            elapsed = time.time() - t0
                            rate = completed / max(elapsed, 0.1)
                            eta = (len(ordered_jobs) - completed) / max(rate, 1e-4)
                            print(
                                f"[Full465-Gemini4] {completed}/{len(ordered_jobs)} done "
                                f"(fails={n_fail}, elapsed={elapsed:.1f}s, eta={eta/60:.1f}m)",
                                flush=True,
                            )

    wall_sec = round(time.time() - t0, 2)

    # Aggregate results across benchmarks & subsets
    summary: Dict[str, Any] = {
        "judge_model": MODEL_ID,
        "judge_prompt": "blind_llm_judge.JUDGE_PROMPT_TEMPLATE (v1.1 frozen, unmodified)",
        "total_paragraphs": total_rows,
        "seeded_from_annotation_main": n_seeded,
        "new_pairs_judged": len(ordered_jobs),
        "n_api_failed": n_fail,
        "wall_sec": wall_sec,
        "benchmarks": {"econ_225": {}, "multidomain_240": {}, "combined_465": {}},
        "paired_mcnemar_3t_vs_wo3t": {},
    }

    per_bench_sys_records: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for bench, sys_name, path in SYSTEM_SPECS:
        rows = loaded_files[(bench, sys_name)]
        recs = []
        missing = 0
        for r in rows:
            pk = pair_sha1(r["input_text"], r["output_text"])
            v = cache.get(pk)
            if not v or not v.get("api_ok"):
                missing += 1
                continue
            recs.append(
                {
                    "eval_id": r["eval_id"],
                    "subset": r["subset"],
                    "discipline": r.get("discipline", "econ_fin"),
                    **{e: bool(v.get(e)) for e in ERR_COLS},
                    "FAITHFUL": v["FAITHFUL"],
                    "USABLE": v["USABLE"],
                    "reason": v.get("reason", ""),
                }
            )
        per_bench_sys_records[(bench, sys_name)] = recs
        slices = {
            "all": summarize_slice(recs),
            "H2L": summarize_slice([x for x in recs if x["subset"] == "H2L"]),
            "G": summarize_slice([x for x in recs if x["subset"] == "G"]),
        }
        if bench == "multidomain_240":
            for disc in ("econ_fin", "cs_ai", "biomed_clin", "stat_eng"):
                slices[f"disc_{disc}"] = summarize_slice([x for x in recs if x["discipline"] == disc])
        summary["benchmarks"][bench][sys_name] = {"n_missing": missing, "slices": slices}

    # Combined 465 for systems present on both econ_225 and multidomain_240
    for sys_name in ("ours_three_tier", "ours_wo_tier3", "inst_deepseek_twotier", "inst_deepseek_prompt", "official_hip_r3"):
        comb = per_bench_sys_records[("econ_225", sys_name)] + per_bench_sys_records[("multidomain_240", sys_name)]
        summary["benchmarks"]["combined_465"][sys_name] = {
            "slices": {
                "all": summarize_slice(comb),
                "H2L": summarize_slice([x for x in comb if x["subset"] == "H2L"]),
                "G": summarize_slice([x for x in comb if x["subset"] == "G"]),
            }
        }

    # Paired exact McNemar test: ours_three_tier vs ours_wo_tier3 on Econ (225), MD (240), and Combined (465)
    for label, benches in (
        ("econ_225", ["econ_225"]),
        ("multidomain_240", ["multidomain_240"]),
        ("combined_465", ["econ_225", "multidomain_240"]),
    ):
        r_3t = []
        r_2t = []
        for b in benches:
            r_3t.extend(per_bench_sys_records[(b, "ours_three_tier")])
            r_2t.extend(per_bench_sys_records[(b, "ours_wo_tier3")])
        m_3t = {x["eval_id"]: x for x in r_3t}
        m_2t = {x["eval_id"]: x for x in r_2t}
        common_ids = sorted(set(m_3t.keys()) & set(m_2t.keys()))
        mc_out = {"n_paired": len(common_ids)}
        for metric in ("FAITHFUL", "USABLE"):
            both_y = sum(m_3t[i][metric] == "Y" and m_2t[i][metric] == "Y" for i in common_ids)
            both_n = sum(m_3t[i][metric] == "N" and m_2t[i][metric] == "N" for i in common_ids)
            gain_3t = sum(m_3t[i][metric] == "Y" and m_2t[i][metric] == "N" for i in common_ids)
            loss_3t = sum(m_3t[i][metric] == "N" and m_2t[i][metric] == "Y" for i in common_ids)
            p_val = exact_mcnemar_two_sided(gain_3t, loss_3t)
            mc_out[metric.lower()] = {
                "ours_three_tier_rate": round((both_y + gain_3t) / max(len(common_ids), 1), 4),
                "ours_wo_tier3_rate": round((both_y + loss_3t) / max(len(common_ids), 1), 4),
                "delta_pp": round((gain_3t - loss_3t) / max(len(common_ids), 1) * 100.0, 2),
                "both_Y": both_y,
                "both_N": both_n,
                "3T_Y_2T_N_gains": gain_3t,
                "3T_N_2T_Y_losses": loss_3t,
                "exact_mcnemar_p": float(f"{p_val:.4e}") if p_val < 1e-4 else round(p_val, 6),
            }
        summary["paired_mcnemar_3t_vs_wo3t"][label] = mc_out

    out_json = OUT_DIR / "full465_gemini_4_neon_medium_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== FULL 465 GEMINI-4 JUDGE COMPLETE ===", flush=True)
    for b in ("econ_225", "multidomain_240", "combined_465"):
        print(f"\n--- {b} ---")
        for sname, sobj in summary["benchmarks"][b].items():
            a = sobj["slices"]["all"]
            print(
                f"  {sname:24s} (n={a['n']:3d}): FAITHFUL={a['faithful_rate']*100:5.1f}% {a['faithful_ci95']} | "
                f"USABLE={a['usable_rate']*100:5.1f}% {a['usable_ci95']}"
            )
    print("\n--- Paired McNemar (3T vs w/o 3T) ---")
    print(json.dumps(summary["paired_mcnemar_3t_vs_wo3t"], indent=2))


if __name__ == "__main__":
    main()
