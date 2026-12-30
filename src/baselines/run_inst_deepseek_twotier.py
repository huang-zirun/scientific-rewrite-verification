#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Controlled baseline: Instruction LLM (DeepSeek-V4.1-Flash) + Exact Same Two-Tier Verifier
and Cause-Aware Targeted Retry Pipeline as the Frozen Final Base-Model Configuration.

Matches `v2_acad_verifier_targeted_retry` identically on:
  - Segmentation: `group_into_empirical_segments(p)` (1,309 Econ + 1,459 MD segments)
  - Initial candidate pool: K=4 at T=[0.35, 0.60, 0.75, 0.88]
  - Tier 1 gate: `check_tier1_segment(..., min_len_ratio=0.70, max_len_ratio=1.32,
    strict_acronyms=False, forbid_ai_cliches=True)` + `net_change_rate >= 0.08`
  - Tier 2 verifier: `academic_deberta_verifier_best` with calibrated thresholds
    from `calibration_config.json` (0.50 / 0.50 / 0.50)
  - Cause-aware targeted retry: K=3 on failed segments:
      * tier1_symbolic_or_low_ncr -> T=[0.18, 0.30, 0.45]
      * tier2_verifier_rejected   -> T=[0.42, 0.52, 0.62]
  - Selection utility: `net_change_rate + 0.15 * harmonic_score`
  - Per-segment safe rollback + paragraph-level invariant lock.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
CFG_PATH = ROOT / "config.json"
P1_MOD = ROOT / "supporting" / "econ_hip_v1" / "src" / "modeling"
SKILL_SCRIPTS = ROOT / "src" / "verifiers"
VERIFIER_DIR = ROOT / "supporting" / "deberta_verifier"
CKPT_DIR = VERIFIER_DIR / "checkpoints" / "academic_deberta_verifier_best"
V2_GEN_DIR = VERIFIER_DIR / "results" / "generations"

OUT_BASE = ROOT / "data" / "results" / "baselines"
GEN_DIR = OUT_BASE / "generations"
CACHE_DIR = OUT_BASE / "results" / "twotier_cache"

for p in (P1_MOD, SKILL_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from check_econ_rewrite_en import audit_econ_rewrite  # noqa: E402
from segment_decoder import group_into_empirical_segments  # noqa: E402
from tier1_symbolic_en import (  # noqa: E402
    check_tier1_segment,
    compute_anchor_density,
    compute_net_change_rate,
)
from tier2_minicheck import MiniCheckBidirectionalVerifier  # noqa: E402

INIT_TEMPS = [0.35, 0.60, 0.75, 0.88]
T1_RETRY_TEMPS = [0.18, 0.30, 0.45]
T2_RETRY_TEMPS = [0.42, 0.52, 0.62]

FROZEN_SEGMENT_PROMPT = """Rewrite the following quantitative scientific sentence(s) so that they read like natural, idiomatic human-written academic prose, varying clause structure and phrasing substantially.

STRICT FIDELITY REQUIREMENTS:
1. Preserve EVERY number, decimal, percentage, negative sign (-), scientific exponent, confidence/error interval, unit, significance star (*, **, ***), Table/Column/Panel/Figure/Equation/Section locator, and citation ((Author, Year) or [12]) exactly. Do not round or convert units.
2. Keep every numerical value bound to the exact same variable, group, or condition as in the original text.
3. Preserve all scope and polarity qualifiers (e.g., non-, excluding, untreated, placebo, control, unsupervised, zero-shot, insignificant, no significant) and exact causal vs. correlational direction.
4. Keep similar length (0.75x to 1.25x word count), plain text only (no markdown, headings, or commentary).
5. Output ONLY a valid JSON object: {{"rewritten_text": "..."}}.

Original sentence(s):
{seg_text}"""


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def parse_rewritten_json(raw_text: str) -> str:
    s = (raw_text or "").strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict) and isinstance(obj.get("rewritten_text"), str) and obj["rewritten_text"].strip():
            return re.sub(r"\s+", " ", obj["rewritten_text"]).strip()
    except Exception:
        pass
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        sub = s[start : end + 1]
        try:
            obj = json.loads(sub)
            if isinstance(obj, dict) and isinstance(obj.get("rewritten_text"), str) and obj["rewritten_text"].strip():
                return re.sub(r"\s+", " ", obj["rewritten_text"]).strip()
        except Exception:
            pass
        m = re.search(r'"rewritten_text"\s*:\s*"(.*)"\s*\}$', sub, flags=re.DOTALL)
        if m:
            txt = m.group(1).replace('\\"', '"').replace("\\n", " ").replace("\\t", " ")
            txt = re.sub(r"\s+", " ", txt).strip()
            if txt:
                return txt
    raise ValueError(f"Cannot parse rewritten_text JSON from: {s[:200]!r}")


def load_calibrated_thresholds() -> Dict[str, float]:
    cfg = json.loads((CKPT_DIR / "calibration_config.json").read_text(encoding="utf-8"))
    return {
        "min_forward_prob": float(cfg["min_forward_prob"]),
        "min_backward_prob": float(cfg["min_backward_prob"]),
        "min_harmonic_score": float(cfg["min_harmonic_score"]),
    }


def call_deepseek_seg(
    seg_text: str,
    ds_cfg: Dict[str, Any],
    temperature: float,
    max_retries: int = 5,
) -> Dict[str, Any]:
    url = ds_cfg["base_url"].rstrip("/") + "/chat/completions"
    model = ds_cfg["model"]
    prompt = FROZEN_SEGMENT_PROMPT.format(seg_text=seg_text)
    last_err = ""
    for att in range(1, max_retries + 1):
        t0 = time.time()
        try:
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": float(temperature),
                "max_tokens": 512,
                "thinking": {"type": "disabled"},
            }
            resp = requests.post(
                url,
                headers={"Authorization": f"Bearer {ds_cfg['api_key']}", "Content-Type": "application/json"},
                json=payload,
                timeout=45,
            )
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"].get("content") or ""
            txt = parse_rewritten_json(content)
            return {
                "text": txt,
                "api_ok": True,
                "attempts": att,
                "call_sec": round(time.time() - t0, 3),
                "model": data.get("model") or model,
            }
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {str(exc)[:150]}"
            time.sleep(min(1.5 * att, 8.0))
    return {
        "text": seg_text,
        "api_ok": False,
        "attempts": max_retries,
        "call_sec": 0.0,
        "error": last_err,
        "model": model,
    }


def generate_candidate_jobs(
    jobs: List[Tuple[int, int, str, float]],
    cache_path: Path,
    ds_cfg: Dict[str, Any],
    max_workers: int,
    label: str,
) -> Tuple[Dict[Tuple[int, int], Dict[str, Any]], float]:
    """jobs: list of (seg_idx, cand_idx, seg_text, temperature)."""
    done: Dict[Tuple[int, int], Dict[str, Any]] = {}
    if cache_path.exists():
        for rec in load_jsonl(cache_path):
            if rec.get("api_ok"):
                done[(int(rec["seg_idx"]), int(rec["cand_idx"]))] = rec
        print(f"[{label}] Resumed {len(done)}/{len(jobs)} cached OK candidates", flush=True)

    todo = [j for j in jobs if (j[0], j[1]) not in done]
    lock = threading.Lock()
    t0 = time.time()
    n_done = len(done)
    n_fail = 0

    def _run_one(job: Tuple[int, int, str, float]) -> Dict[str, Any]:
        s_i, c_k, seg_txt, temp = job
        res = call_deepseek_seg(seg_txt, ds_cfg, temp)
        return {
            "seg_idx": s_i,
            "cand_idx": c_k,
            "temperature": temp,
            **res,
        }

    if todo:
        with cache_path.open("a", encoding="utf-8") as cf:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                futs = [ex.submit(_run_one, j) for j in todo]
                for fut in concurrent.futures.as_completed(futs):
                    rec = fut.result()
                    with lock:
                        done[(rec["seg_idx"], rec["cand_idx"])] = rec
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cf.flush()
                        n_done += 1
                        if not rec["api_ok"]:
                            n_fail += 1
                        if n_done % 400 == 0 or n_done == len(jobs):
                            print(
                                f"[{label}] {n_done}/{len(jobs)} cands done "
                                f"(api_fails={n_fail}, elapsed={time.time()-t0:.1f}s)",
                                flush=True,
                            )
    return done, round(time.time() - t0, 2)


def evaluate_cand_grid(
    flat_segs: List[str],
    cand_grid: List[List[str]],
    verifier: MiniCheckBidirectionalVerifier,
    thresholds: Dict[str, float],
    seg_indices: Optional[List[int]] = None,
) -> Tuple[Dict[int, Tuple[str, Dict[str, Any]]], List[Dict[str, Any]], float]:
    t0 = time.time()
    tf = thresholds["min_forward_prob"]
    tb = thresholds["min_backward_prob"]
    th = thresholds["min_harmonic_score"]

    target_indices = seg_indices if seg_indices is not None else list(range(len(flat_segs)))
    t1_surv: Dict[int, List[Tuple[str, Dict[str, Any]]]] = {}
    flat_src: List[str] = []
    flat_cnd: List[str] = []
    t2_map: List[Tuple[int, int]] = []

    for s_i in target_indices:
        s_orig = flat_segs[s_i]
        surv = []
        for c in cand_grid[s_i]:
            chk = check_tier1_segment(
                s_orig,
                c,
                min_len_ratio=0.70,
                max_len_ratio=1.32,
                strict_acronyms=False,
                forbid_ai_cliches=True,
            )
            if chk["passed"] and chk["net_change_rate"] >= 0.08:
                surv.append((c, chk))
        t1_surv[s_i] = surv
        for c_j, (c_txt, _) in enumerate(surv):
            flat_src.append(s_orig)
            flat_cnd.append(c_txt)
            t2_map.append((s_i, c_j))

    t2_scores: Dict[Tuple[int, int], Dict[str, Any]] = {}
    if flat_cnd:
        order = sorted(range(len(flat_cnd)), key=lambda idx: len(flat_src[idx]) + len(flat_cnd[idx]))
        bsz = 16
        for chunk_i in range(0, len(order), bsz):
            sub_idx = order[chunk_i : chunk_i + bsz]
            sub_src = [flat_src[idx] for idx in sub_idx]
            sub_cnd = [flat_cnd[idx] for idx in sub_idx]
            fp_chunk = verifier.score_pairs(sub_src, sub_cnd, batch_size=bsz)
            bp_chunk = verifier.score_pairs(sub_cnd, sub_src, batch_size=bsz)
            for idx, fp, bp in zip(sub_idx, fp_chunk, bp_chunk):
                s_i, c_j = t2_map[idx]
                harm = 2.0 * fp * bp / max(fp + bp, 1e-8)
                ok = (fp >= tf) and (bp >= tb) and (harm >= th)
                t2_scores[(s_i, c_j)] = {
                    "passed": ok,
                    "forward_prob": round(fp, 4),
                    "backward_prob": round(bp, 4),
                    "harmonic_score": round(harm, 4),
                }
            if torch.backends.mps.is_available() and (chunk_i // bsz) % 6 == 0:
                torch.mps.empty_cache()

    winners: Dict[int, Tuple[str, Dict[str, Any]]] = {}
    failures: List[Dict[str, Any]] = []
    for s_i in target_indices:
        opts = []
        for c_j, (c_txt, t1_m) in enumerate(t1_surv[s_i]):
            t2_m = t2_scores[(s_i, c_j)]
            if not t2_m["passed"]:
                continue
            u = float(t1_m["net_change_rate"]) + 0.15 * float(t2_m["harmonic_score"])
            opts.append((u, c_txt, {"tier1": t1_m, "tier2": t2_m, "utility": round(u, 4)}))
        if opts:
            best_u, best_txt, best_info = max(opts, key=lambda x: x[0])
            winners[s_i] = (best_txt, best_info)
        else:
            cause = "tier1_symbolic_or_low_ncr" if len(t1_surv[s_i]) == 0 else "tier2_verifier_rejected"
            failures.append({"seg_idx": s_i, "cause": cause, "text": flat_segs[s_i]})

    return winners, failures, round(time.time() - t0, 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("all", "gen_init", "verify_and_retry"), default="all")
    parser.add_argument("--max-workers", type=int, default=24)
    parser.add_argument("--verifier-device", type=str, default=None, help="Force verifier device (e.g. mps or cpu)")
    args = parser.parse_args()

    ds_cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))["llm"]["providers"]["deepseek"]
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    benchmarks = [
        ("econ", load_jsonl(V2_GEN_DIR / "econ_v2_acad_verifier_targeted_retry.jsonl")),
        ("md", load_jsonl(V2_GEN_DIR / "md_v2_acad_verifier_targeted_retry.jsonl")),
    ]

    # Segment all paragraphs identically to segment_decoder.py
    seg_data: Dict[str, Dict[str, Any]] = {}
    for prefix, rows in benchmarks:
        spans: List[Tuple[int, int]] = []
        flat_segs: List[str] = []
        for r in rows:
            segs = group_into_empirical_segments(r["input_text"])
            st = len(flat_segs)
            flat_segs.extend(segs)
            spans.append((st, len(flat_segs)))
        seg_data[prefix] = {"rows": rows, "spans": spans, "flat_segs": flat_segs}
        print(f"[{prefix}] {len(rows)} paragraphs -> {len(flat_segs)} segments", flush=True)

    # Phase 1: Generate initial K=4 candidates via DeepSeek API
    init_results: Dict[str, Dict[str, Any]] = {}
    for prefix in ("econ", "md"):
        flat_segs = seg_data[prefix]["flat_segs"]
        jobs = [
            (s_i, k_i, s_txt, temp)
            for s_i, s_txt in enumerate(flat_segs)
            for k_i, temp in enumerate(INIT_TEMPS)
        ]
        cache_p = CACHE_DIR / f"{prefix}_init_k4.jsonl"
        done_map, wall_sec = generate_candidate_jobs(
            jobs, cache_p, ds_cfg, max_workers=args.max_workers, label=f"{prefix}_init_k4"
        )
        cand_grid = [
            [done_map[(s_i, k_i)]["text"] for k_i in range(len(INIT_TEMPS))]
            for s_i in range(len(flat_segs))
        ]
        n_api_fail = sum(1 for v in done_map.values() if not v["api_ok"])
        n_retries = sum(max(int(v.get("attempts", 1)) - 1, 0) for v in done_map.values())
        sum_call_sec = round(sum(float(v.get("call_sec", 0.0)) for v in done_map.values()), 2)
        init_meta_p = CACHE_DIR / f"{prefix}_init_k4.meta.json"
        if wall_sec > 1.0:
            init_meta_p.write_text(json.dumps({"init_wall_sec": wall_sec}), encoding="utf-8")
        elif init_meta_p.exists():
            wall_sec = float(json.loads(init_meta_p.read_text(encoding="utf-8")).get("init_wall_sec", wall_sec))
        init_results[prefix] = {
            "cand_grid": cand_grid,
            "init_wall_sec": wall_sec,
            "init_sum_call_sec": sum_call_sec,
            "init_api_fails": n_api_fail,
            "init_api_retries": n_retries,
            "n_init_calls": len(jobs),
        }

    if args.phase == "gen_init":
        print("[gen_init] Finished generating initial K=4 candidate pools.", flush=True)
        return

    # Phase 2 & 3: Verify initial pool with Academic DeBERTa, run cause-aware retry, finalize
    cal_th = load_calibrated_thresholds()
    print(f"[Verifier] Loading academic_deberta_verifier_best (thresholds={cal_th}, device={args.verifier_device})...", flush=True)
    verifier = MiniCheckBidirectionalVerifier(model_id=str(CKPT_DIR), device=args.verifier_device)

    for prefix in ("econ", "md"):
        rows = seg_data[prefix]["rows"]
        spans = seg_data[prefix]["spans"]
        flat_segs = seg_data[prefix]["flat_segs"]
        init_info = init_results[prefix]
        cand_grid = [list(c) for c in init_info["cand_grid"]]

        # Initial two-tier evaluation
        winners_init, failures_init, ver_sec_1 = evaluate_cand_grid(
            flat_segs, cand_grid, verifier, cal_th
        )
        t1_fails = [f for f in failures_init if f["cause"] == "tier1_symbolic_or_low_ncr"]
        t2_fails = [f for f in failures_init if f["cause"] == "tier2_verifier_rejected"]
        print(
            f"[{prefix}] Initial K=4 pass: {len(winners_init)}/{len(flat_segs)} "
            f"({len(winners_init)/len(flat_segs)*100:.2f}%), "
            f"fail_t1={len(t1_fails)}, fail_t2={len(t2_fails)}, ver_sec={ver_sec_1}s",
            flush=True,
        )

        # Targeted cause-aware retry (K=3)
        retry_jobs: List[Tuple[int, int, str, float]] = []
        for f in t1_fails:
            for k_i, temp in enumerate(T1_RETRY_TEMPS):
                retry_jobs.append((f["seg_idx"], k_i, f["text"], temp))
        for f in t2_fails:
            for k_i, temp in enumerate(T2_RETRY_TEMPS):
                retry_jobs.append((f["seg_idx"], k_i, f["text"], temp))

        retry_wall_sec = 0.0
        retry_sum_call_sec = 0.0
        retry_api_fails = 0
        retry_api_retries = 0
        ver_sec_2 = 0.0
        winners_final = dict(winners_init)
        recovered = 0

        if retry_jobs:
            retry_cache_p = CACHE_DIR / f"{prefix}_targeted_retry_k3.jsonl"
            retry_done, retry_wall_sec = generate_candidate_jobs(
                retry_jobs, retry_cache_p, ds_cfg, max_workers=args.max_workers, label=f"{prefix}_retry_k3"
            )
            retry_api_fails = sum(1 for v in retry_done.values() if not v["api_ok"])
            retry_api_retries = sum(max(int(v.get("attempts", 1)) - 1, 0) for v in retry_done.values())
            retry_sum_call_sec = round(sum(float(v.get("call_sec", 0.0)) for v in retry_done.values()), 2)

            retry_seg_indices = [f["seg_idx"] for f in failures_init]
            retry_grid = [[] for _ in range(len(flat_segs))]
            for s_i in retry_seg_indices:
                retry_grid[s_i] = [retry_done[(s_i, k_i)]["text"] for k_i in range(3)]
            winners_retry, _, ver_sec_2 = evaluate_cand_grid(
                flat_segs, retry_grid, verifier, cal_th, seg_indices=retry_seg_indices
            )
            recovered = len(winners_retry)
            winners_final.update(winners_retry)
            print(
                f"[{prefix}] Targeted retry recovered {recovered}/{len(failures_init)} segments "
                f"(ver_sec={ver_sec_2}s)",
                flush=True,
            )

        # Reassemble paragraphs with per-segment safe rollback + paragraph-level invariant lock
        final_segs = [winners_final[i][0] if i in winners_final else s for i, s in enumerate(flat_segs)]
        fb_flags = [i not in winners_final for i in range(len(flat_segs))]

        out_records: List[Dict[str, Any]] = []
        para_rollbacks = 0
        for p_idx, (st, ed) in enumerate(spans):
            row = rows[p_idx]
            orig_p = row["input_text"]
            joined = " ".join(final_segs[st:ed]).strip()
            n_fb = sum(1 for f in fb_flags[st:ed] if f)
            para_locked = False
            if not audit_econ_rewrite(orig_p, joined, forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption:
                repaired = list(final_segs[st:ed])
                for loc_s in range(ed - st):
                    repaired[loc_s] = flat_segs[st + loc_s]
                    if audit_econ_rewrite(
                        orig_p, " ".join(repaired), forbid_ai_cliches=False, strict_acronyms=False
                    ).zero_factual_corruption:
                        joined = " ".join(repaired).strip()
                        n_fb += 1
                        break
                else:
                    joined = orig_p
                    para_locked = True
                    para_rollbacks += 1

            out_records.append(
                {
                    "eval_id": row["eval_id"],
                    "discipline": row.get("discipline", "econ_fin"),
                    "subset": row["subset"],
                    "input_text": orig_p,
                    "output_text": joined,
                    "meta": {
                        "mode": "inst_deepseek_twotier",
                        "model": ds_cfg["model"],
                        "n_segments": ed - st,
                        "n_rewritten_segments": (ed - st) - n_fb,
                        "n_fallback_segments": n_fb,
                        "para_safety_locked": para_locked,
                        "anchor_density": compute_anchor_density(orig_p),
                        "net_change_rate": compute_net_change_rate(orig_p, joined),
                    },
                }
            )

        tag = f"{prefix}_inst_deepseek_twotier"
        out_jsonl = GEN_DIR / f"{tag}.jsonl"
        with out_jsonl.open("w", encoding="utf-8") as f:
            for rec in out_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        tot_fb = sum(r["meta"]["n_fallback_segments"] for r in out_records)
        tot_segs = max(len(flat_segs), 1)
        tot_wall = round(init_info["init_wall_sec"] + retry_wall_sec + ver_sec_1 + ver_sec_2, 2)
        tot_serial_equiv = round(init_info["init_sum_call_sec"] + retry_sum_call_sec + ver_sec_1 + ver_sec_2, 2)
        stats = {
            "mode": "inst_deepseek_twotier",
            "provider": "deepseek",
            "model": ds_cfg["model"],
            "n_paragraphs": len(out_records),
            "n_total_segments": len(flat_segs),
            "initial_k": len(INIT_TEMPS),
            "init_temps": INIT_TEMPS,
            "retry_k": 3,
            "t1_retry_temps": T1_RETRY_TEMPS,
            "t2_retry_temps": T2_RETRY_TEMPS,
            "initial_pass_segments": len(winners_init),
            "initial_fail_tier1_segments": len(t1_fails),
            "initial_fail_tier2_segments": len(t2_fails),
            "retried_segments": len(failures_init),
            "retry_recovered_segments": recovered,
            "segment_retry_rate": round(len(failures_init) / tot_segs, 4),
            "fallback_segments": tot_fb,
            "segment_fallback_rate": round(tot_fb / tot_segs, 4),
            "paragraph_lock_rate": round(para_rollbacks / max(len(out_records), 1), 4),
            "total_api_calls": init_info["n_init_calls"] + len(retry_jobs),
            "total_api_retries": init_info["init_api_retries"] + retry_api_retries,
            "total_api_failed_calls": init_info["init_api_fails"] + retry_api_fails,
            "max_workers": args.max_workers,
            "wall_sec": tot_wall,
            "amortized_wall_sec_per_paragraph": round(tot_wall / max(len(out_records), 1), 3),
            "serial_equiv_sec": tot_serial_equiv,
            "sec_per_paragraph": round(tot_wall / max(len(out_records), 1), 3),
            "serial_sec_per_paragraph": round(tot_serial_equiv / max(len(out_records), 1), 3),
            "verifier_sec": round(ver_sec_1 + ver_sec_2, 2),
            "thresholds": cal_th,
        }
        (GEN_DIR / f"{tag}.stats.json").write_text(
            json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"[{tag}] SAVED: fallback={stats['segment_fallback_rate']*100:.2f}% "
            f"({tot_fb}/{tot_segs}), lock={para_rollbacks}/{len(out_records)}, "
            f"wall={tot_wall}s ({stats['amortized_wall_sec_per_paragraph']}s/para)",
            flush=True,
        )

    del verifier
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    gc.collect()


if __name__ == "__main__":
    main()
