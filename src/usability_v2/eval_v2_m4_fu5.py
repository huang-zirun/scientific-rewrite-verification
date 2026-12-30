#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified M4 Detector Evaluation for `usability_v2` — computes P@5, F@5, and FU@5
(Faithful-and-Usable-gated detector pass rate) with 10,000-draw paper-cluster bootstrap CIs.

Non-destructive: reads frozen M4 calibration thresholds (`panel_metrics_full_m4.json`) and
existing M4 score caches (`detectors/results/score_cache_m4/`), and stores any newly scored
texts in `usability_v2/cache/det_m4_v2_scores.json`.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
EXP24 = ROOT / "data" / "results"
DET_DIR = EXP24 / "detectors"
V2_DIR = EXP24 / "usability_v2"
V2_CACHE = V2_DIR / "cache"
V2_GEN = V2_DIR / "generations"
V2_RES = V2_DIR / "results"

for p in (
    ROOT / "src" / "verifiers",
    EXP24 / "src",
    EXP24 / "baselines" / "src",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from check_econ_rewrite_en import audit_econ_rewrite  # noqa: E402
from compute_revision_stats import norm_paper_id  # noqa: E402
from run_full465_gemini_judge import seed_existing_annotation_cache  # noqa: E402

M4_SLOTS = {
    "indep_roberta_large": DET_DIR / "checkpoints" / "indep_roberta_large_best",
    "adaptive_roberta_large": DET_DIR / "checkpoints" / "adaptive_roberta_large_best",
    "indomain_roberta_large": DET_DIR / "checkpoints" / "indomain_roberta_large_best",
}


def sha1_text(t: str) -> str:
    return hashlib.sha1(t.strip().encode("utf-8")).hexdigest()


def pair_sha1(s: str, r: str) -> str:
    return hashlib.sha1((s.strip() + "\n<SEP>\n" + r.strip()).encode("utf-8")).hexdigest()


def rhu(k: int, n: int) -> float:
    return float((Decimal(k * 100) / Decimal(max(n, 1))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def load_jsonl(p: Path) -> List[Dict[str, Any]]:
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_judge_cache() -> Dict[str, Dict[str, Any]]:
    jc = seed_existing_annotation_cache()
    for p in (
        EXP24 / "baselines/results/blind_judge/full465_gemini_4_neon_medium_cache.jsonl",
        V2_CACHE / "v2_gemini_judge_cache.jsonl",
    ):
        for r in load_jsonl(p):
            if r.get("api_ok") and r.get("pair_sha1"):
                jc[r["pair_sha1"]] = r
    return jc


def load_paper_id_maps() -> Dict[str, Dict[str, str]]:
    """Map eval_id -> paper cluster ID for Econ & Four-Discipline."""
    out: Dict[str, Dict[str, str]] = {"econ": {}, "md": {}}
    v1_rows = load_jsonl(ROOT / "internal_only/training_data/econ_hip_v1/frozen_test_en.jsonl")
    md_rows = load_jsonl(ROOT / "internal_only/training_data/multidomain_v2/test_quant_multidomain_en.jsonl")
    # Build lookup by normalized index/id matching run_m4_unified_eval
    for i, r in enumerate(v1_rows):
        pid = norm_paper_id(r)
        out["econ"][f"EN_ECON_TEST_{i:04d}_H2L"] = pid
        out["econ"][f"EN_ECON_TEST_{i:04d}_G"] = pid
    for r in md_rows:
        pid = norm_paper_id(r)
        rid = str(r.get("id") or r.get("eval_id") or "")
        if rid:
            out["md"][rid] = pid
            out["md"][rid + "_H2L"] = pid
            out["md"][rid + "_G"] = pid
    return out


@torch.no_grad()
def score_missing_texts(
    slot: str, ckpt: Path, texts_by_sha: Dict[str, str], existing: Dict[str, float], device: str, batch_size: int = 16
) -> Dict[str, float]:
    todo = [(k, t) for k, t in texts_by_sha.items() if k not in existing]
    if not todo:
        print(f"  [{slot}] 100% cache hit ({len(texts_by_sha)} texts)", flush=True)
        return existing
    todo.sort(key=lambda kv: (len(kv[1]), kv[0]))
    print(f"  [{slot}] scoring {len(todo)} uncached texts on {device}...", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(ckpt), local_files_only=True)
    mod = AutoModelForSequenceClassification.from_pretrained(str(ckpt), local_files_only=True)
    if device == "mps":
        mod = mod.to(device="mps", dtype=torch.bfloat16).eval()
    else:
        mod = mod.to("cpu").eval()
    for i in range(0, len(todo), batch_size):
        chunk = todo[i : i + batch_size]
        enc = tok([t for _, t in chunk], padding=True, truncation=True, max_length=512, return_tensors="pt")
        if device == "mps":
            enc = {k: v.to("mps") for k, v in enc.items()}
        logits = mod(**enc).logits.float()
        probs = torch.softmax(logits, dim=-1)[:, 1].cpu().tolist()
        for (sh, _), p in zip(chunk, probs):
            existing[sh] = round(float(p), 6)
    del mod, tok
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    gc.collect()
    print(f"  [{slot}] done in {time.time()-t0:.1f}s", flush=True)
    return existing


def cluster_boot_rate(vec: List[int], pids: List[str], n_boot: int = 10000, seed: int = 20261221) -> Tuple[float, float, float, np.ndarray]:
    if not vec:
        return 0.0, 0.0, 0.0, np.zeros(n_boot)
    uniq = sorted(set(pids))
    by_p: Dict[str, List[int]] = {u: [] for u in uniq}
    for i, p in enumerate(pids):
        by_p[p].append(i)
    arr = np.asarray(vec, dtype=np.float64)
    cl_s = np.asarray([arr[by_p[u]].sum() for u in uniq], dtype=np.float64)
    cl_n = np.asarray([len(by_p[u]) for u in uniq], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    rates = cl_s[draws].sum(axis=1) / cl_n[draws].sum(axis=1) * 100.0
    return (
        rhu(int(arr.sum()), len(vec)),
        round(float(np.quantile(rates, 0.025)), 1),
        round(float(np.quantile(rates, 0.975)), 1),
        rates,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["all_unchanged465", "all465"], default="all465")
    ap.add_argument("--device", choices=["cpu", "mps"], default="mps")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    V2_CACHE.mkdir(parents=True, exist_ok=True)
    V2_RES.mkdir(parents=True, exist_ok=True)

    panel = json.loads((DET_DIR / "results/panel_metrics_full_m4.json").read_text(encoding="utf-8"))
    jcache = load_judge_cache()
    pid_maps = load_paper_id_maps()

    # Load system files for this scope
    sys_rows: Dict[str, Dict[str, List[Dict[str, Any]]]] = {"econ": {}, "md": {}}
    for pref in ("econ", "md"):
        v2_full = load_jsonl(V2_GEN / f"{pref}_ours_v2_{args.scope}.jsonl")
        eids = {r["eval_id"] for r in v2_full}
        sys_rows[pref]["ours_full_v2"] = v2_full
        if args.scope == "all465":
            wo_path = V2_GEN / f"{pref}_ours_wo_critic_cleaned_all465.jsonl"
        else:
            wo_path = ROOT / f"supporting/deberta_verifier/results/generations/{pref}_v2_acad_verifier_targeted_retry.jsonl"
        ds_path = V2_GEN / f"{pref}_inst_deepseek_prompt_cleaned465.jsonl"
        old_full_path = EXP24 / f"three_tier/generations/{pref}_ours_three_tier.jsonl"

        for name, p in (
            ("ours_wo_critic", wo_path),
            ("inst_deepseek_prompt", ds_path),
            ("old_ours_full", old_full_path),
        ):
            if p.exists():
                m = {r["eval_id"]: r for r in load_jsonl(p)}
                sys_rows[pref][name] = [m[r["eval_id"]] for r in v2_full if r["eval_id"] in m]

    # Collect all unique texts needed
    texts_by_sha: Dict[str, str] = {}
    for pref in ("econ", "md"):
        for sname, rows in sys_rows[pref].items():
            for r in rows:
                texts_by_sha[sha1_text(r["input_text"])] = r["input_text"]
                texts_by_sha[sha1_text(r["output_text"])] = r["output_text"]

    # Load & update v2 detector score cache (seeded from score_cache_m4)
    v2_det_p = V2_CACHE / "det_m4_v2_scores.json"
    v2_scores: Dict[str, Dict[str, float]] = json.loads(v2_det_p.read_text(encoding="utf-8")) if v2_det_p.exists() else {}
    for slot, ckpt in M4_SLOTS.items():
        base_sc = json.loads((DET_DIR / f"results/score_cache_m4/det_{slot}.json").read_text(encoding="utf-8"))["scores"]
        merged_sc = {**base_sc, **v2_scores.get(slot, {})}
        merged_sc = score_missing_texts(slot, ckpt, texts_by_sha, merged_sc, device=args.device, batch_size=args.batch_size)
        # Persist only entries relevant to v2 texts to keep file compact
        v2_scores[slot] = {sh: merged_sc[sh] for sh in texts_by_sha}
    v2_det_p.write_text(json.dumps(v2_scores, indent=2), encoding="utf-8")

    # Compute P@5, F@5, FU@5 with paper-cluster bootstrap CIs
    bmap = {"econ": "econ_225", "md": "multidomain_240"}
    report: Dict[str, Any] = {"scope": args.scope, "benchmarks": {}}

    for pref in ("econ", "md"):
        bkey = bmap[pref]
        b_out: Dict[str, Any] = {"n_paragraphs": len(sys_rows[pref]["ours_full_v2"]), "systems": {}, "paired_diffs_vs_v2": {}}
        # Use cleaned input_text from ours_full_v2 as reference input for flagging
        ref_rows = sys_rows[pref]["ours_full_v2"]
        ref_eids = [r["eval_id"] for r in ref_rows]
        ref_pids = [pid_maps[pref].get(eid, eid) for eid in ref_eids]

        boot_store: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
        for sname, rows in sys_rows[pref].items():
            if len(rows) != len(ref_rows):
                continue
            rmap = {r["eval_id"]: r for r in rows}
            ordered = [rmap[eid] for eid in ref_eids]
            zfc = [
                1 if audit_econ_rewrite(r["input_text"], r["output_text"], forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption else 0
                for r in ordered
            ]
            jf, ju = [], []
            n_j_avail = 0
            for r in ordered:
                jv = jcache.get(pair_sha1(r["input_text"], r["output_text"]))
                if jv:
                    n_j_avail += 1
                    jf.append(1 if jv["FAITHFUL"] == "Y" else 0)
                    ju.append(1 if jv["USABLE"] == "Y" else 0)
                else:
                    jf.append(-1)
                    ju.append(-1)

            sys_res: Dict[str, Any] = {
                "n": len(ordered),
                "mean_R": round(sum(r.get("meta", {}).get("net_change_rate", 0.0) for r in ordered) / len(ordered), 4),
                "inv_pass_pct": rhu(sum(zfc), len(zfc)),
                "judge_coverage": n_j_avail,
                "judge_faithful_pct": rhu(sum(x for x in jf if x == 1), n_j_avail) if n_j_avail else None,
                "judge_usable_pct": rhu(sum(x for x in ju if x == 1), n_j_avail) if n_j_avail else None,
                "detectors": {},
            }
            boot_store[sname] = {}
            for slot in M4_SLOTS:
                tau5 = float(panel["benchmarks"][bkey]["calibration_dev_human"][slot]["tau_5pct_fpr"])
                sc = v2_scores[slot]
                fl_idx = [i for i, r in enumerate(ordered) if sc[sha1_text(r["input_text"])] > tau5]
                fl_pids = [ref_pids[i] for i in fl_idx]
                p5_vec = [1 if (sc[sha1_text(ordered[i]["output_text"])] <= tau5 and zfc[i] == 1) else 0 for i in fl_idx]
                p5_pt, p5_lo, p5_hi, r_p5 = cluster_boot_rate(p5_vec, fl_pids)

                det_entry: Dict[str, Any] = {
                    "n_flagged_5": len(fl_idx),
                    "P5_pct_ci95": [p5_pt, p5_lo, p5_hi],
                }
                boot_store[sname][slot] = {"P5": r_p5}
                if n_j_avail == len(ordered):
                    f5_vec = [1 if (p5_vec[k] == 1 and jf[idx] == 1) else 0 for k, idx in enumerate(fl_idx)]
                    fu5_vec = [1 if (p5_vec[k] == 1 and jf[idx] == 1 and ju[idx] == 1) else 0 for k, idx in enumerate(fl_idx)]
                    f5_pt, f5_lo, f5_hi, r_f5 = cluster_boot_rate(f5_vec, fl_pids)
                    fu5_pt, fu5_lo, fu5_hi, r_fu5 = cluster_boot_rate(fu5_vec, fl_pids)
                    det_entry["F5_pct_ci95"] = [f5_pt, f5_lo, f5_hi]
                    det_entry["FU5_pct_ci95"] = [fu5_pt, fu5_lo, fu5_hi]
                    boot_store[sname][slot]["F5"] = r_f5
                    boot_store[sname][slot]["FU5"] = r_fu5
                sys_res["detectors"][slot] = det_entry
            b_out["systems"][sname] = sys_res

        report["benchmarks"][pref] = b_out

    out_p = V2_RES / f"v2_m4_fu5_{args.scope}.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_p}", flush=True)
    for pref in ("econ", "md"):
        print(f"\n=== {pref.upper()} ({args.scope}, n={report['benchmarks'][pref]['n_paragraphs']}) ===")
        for sname, sd in report["benchmarks"][pref]["systems"].items():
            ind = sd["detectors"]["indep_roberta_large"]
            ret = sd["detectors"]["adaptive_roberta_large"]
            dom = sd["detectors"]["indomain_roberta_large"]
            print(
                f"  {sname:22s} | R={sd['mean_R']:.3f} | J_F={sd['judge_faithful_pct']} J_U={sd['judge_usable_pct']} | "
                f"Indep P5={ind['P5_pct_ci95'][0]} F5={ind.get('F5_pct_ci95',[None])[0]} FU5={ind.get('FU5_pct_ci95',[None])[0]} | "
                f"Retr P5={ret['P5_pct_ci95'][0]} FU5={ret.get('FU5_pct_ci95',[None])[0]} | "
                f"Dom P5={dom['P5_pct_ci95'][0]} FU5={dom.get('FU5_pct_ci95',[None])[0]}"
            )


if __name__ == "__main__":
    main()
