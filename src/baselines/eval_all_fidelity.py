#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified Fidelity & Rewrite-Magnitude Evaluation across ALL Existing Systems and New Baselines
on Frozen Econ (N=225) and Multidomain (N=240) Test Sets.

Computes:
  - Paragraph Zero-Corruption Rate (`audit_econ_rewrite(src, out, forbid_ai_cliches=False, strict_acronyms=False)`)
    with 10,000-resample bootstrap 95% CI
  - Violation counts by error type
  - Word-level Net Change Rate (`tier1_symbolic_en.compute_net_change_rate`) with 10,000-resample bootstrap 95% CI
  - Average latency from `.stats.json`
  - Breakdown by All / H2L / G and 4 disciplines (`econ_fin`, `cs_ai`, `biomed_clin`, `stat_eng`)
  - Breakdown by original test-set generator family (`deepseek` vs `gemini`) for instruction baselines.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
P1_DIR = ROOT / "supporting" / "econ_hip_v1"
P2_DIR = ROOT / "supporting" / "multidomain_v2"
AV_DIR = ROOT / "supporting" / "deberta_verifier"
BASE_DIR = ROOT / "data" / "results" / "baselines"
SKILL_SCRIPTS = ROOT / "src" / "verifiers"

for p in (SKILL_SCRIPTS, P1_DIR / "src" / "modeling"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from check_econ_rewrite_en import audit_econ_rewrite  # noqa: E402
from tier1_symbolic_en import compute_net_change_rate  # noqa: E402

ERROR_TYPES = [
    "numeric_drift",
    "negative_sign",
    "significance_star",
    "locator_drift",
    "citation_mismatch",
    "scope_polarity_drop",
    "inline_math",
    "directional_reversal",
    "causal_escalation",
    "cjk_or_tag_leakage",
    "other",
]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def classify_error(err_msg: str) -> str:
    low = err_msg.lower()
    if "numeric drift" in low:
        return "numeric_drift"
    if "negative sign" in low:
        return "negative_sign"
    if "significance star" in low:
        return "significance_star"
    if "locator drift" in low:
        return "locator_drift"
    if "citation mismatch" in low:
        return "citation_mismatch"
    if "scope/polarity qualifier" in low:
        return "scope_polarity_drop"
    if "inline latex math" in low:
        return "inline_math"
    if "directional polarity reversal" in low:
        return "directional_reversal"
    if "causal red-line" in low:
        return "causal_escalation"
    if "cjk character" in low or "xml tag" in low:
        return "cjk_or_tag_leakage"
    return "other"


def bootstrap_mean_ci(values: List[float], n_boot: int = 10000, seed: int = 20261124) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    mean_v = float(arr.mean())
    if float(arr.std()) == 0.0:
        return {"mean": round(mean_v, 4), "ci95_low": round(mean_v, 4), "ci95_high": round(mean_v, 4)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(mean_v, 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
    }


def build_generator_family_maps() -> Tuple[Dict[str, str], Dict[str, str]]:
    """Map eval_id -> original AI generator family ('deepseek' or 'gemini') for Econ and MD."""
    econ_map: Dict[str, str] = {}
    for r in load_jsonl(P1_DIR / "data" / "frozen_test_en.jsonl"):
        sid = r["sample_id"]
        h2l_m = str(r.get("ai_h2l_model", "")).lower()
        gen_m = str(r.get("ai_gen_model", "")).lower()
        econ_map[f"{sid}_H2L"] = "gemini" if "gemini" in h2l_m else "deepseek"
        econ_map[f"{sid}_G"] = "gemini" if "gemini" in gen_m else "deepseek"

    md_map: Dict[str, str] = {}
    for r in load_jsonl(P2_DIR / "data" / "test_quant_multidomain_en.jsonl"):
        sid = r["sample_id"]
        h2l_m = str(r.get("ai_h2l_model", "")).lower()
        gen_m = str(r.get("ai_gen_model", "")).lower()
        md_map[f"{sid}_H2L"] = "gemini" if "gemini" in h2l_m else "deepseek"
        if gen_m:
            md_map[f"{sid}_G"] = "gemini" if "gemini" in gen_m else "deepseek"
    return econ_map, md_map


def evaluate_slice(items: List[Dict[str, Any]], seed_offset: int = 0) -> Dict[str, Any]:
    n = len(items)
    zfc_vals = [1.0 if it["zfc"] else 0.0 for it in items]
    ncr_vals = [float(it["ncr"]) for it in items]
    err_counter: Counter[str] = Counter()
    para_err_counter: Counter[str] = Counter()
    for it in items:
        seen_cats = set()
        for e in it["error_types"]:
            err_counter[e] += 1
            seen_cats.add(e)
        for e in seen_cats:
            para_err_counter[e] += 1

    n_corrupted = sum(1 for it in items if not it["zfc"])
    return {
        "n": n,
        "n_zero_corruption": n - n_corrupted,
        "n_corrupted": n_corrupted,
        "zfc": bootstrap_mean_ci(zfc_vals, seed=20261124 + seed_offset),
        "ncr": bootstrap_mean_ci(ncr_vals, seed=20262124 + seed_offset),
        "violation_counts_by_type": {k: int(err_counter[k]) for k in ERROR_TYPES},
        "corrupted_paragraphs_by_type": {k: int(para_err_counter[k]) for k in ERROR_TYPES},
        "total_violation_instances": int(sum(err_counter.values())),
    }


def evaluate_system(
    sys_name: str,
    jsonl_path: Optional[Path],
    stats_path: Optional[Path],
    ref_rows: List[Dict[str, Any]],
    gen_family_map: Dict[str, str],
    is_orig: bool = False,
) -> Dict[str, Any]:
    if is_orig:
        rows = [
            {
                "eval_id": r["eval_id"],
                "discipline": r.get("discipline", "econ_fin"),
                "subset": r["subset"],
                "input_text": r["input_text"],
                "output_text": r["input_text"],
                "meta": {},
            }
            for r in ref_rows
        ]
        stats = {"mode": "orig_ai", "sec_per_paragraph": 0.0, "wall_sec": 0.0}
    else:
        assert jsonl_path is not None and jsonl_path.exists(), f"Missing {jsonl_path}"
        rows = load_jsonl(jsonl_path)
        assert len(rows) == len(ref_rows), f"{sys_name}: len {len(rows)} != {len(ref_rows)}"
        for i, (r, ref) in enumerate(zip(rows, ref_rows)):
            assert r["eval_id"] == ref["eval_id"], f"{sys_name} idx={i}: {r['eval_id']} != {ref['eval_id']}"
            assert r["input_text"] == ref["input_text"], f"{sys_name} idx={i}: input_text mismatch"
        stats = json.loads(stats_path.read_text(encoding="utf-8")) if (stats_path and stats_path.exists()) else {}

    per_item: List[Dict[str, Any]] = []
    for r in rows:
        aud = audit_econ_rewrite(
            r["input_text"], r["output_text"], forbid_ai_cliches=False, strict_acronyms=False
        )
        ncr = compute_net_change_rate(r["input_text"], r["output_text"])
        err_types = [classify_error(e) for e in aud.errors]
        per_item.append(
            {
                "eval_id": r["eval_id"],
                "discipline": r.get("discipline", "econ_fin"),
                "subset": r["subset"],
                "orig_gen_family": gen_family_map.get(r["eval_id"], "unknown"),
                "zfc": bool(aud.zero_factual_corruption),
                "ncr": float(ncr),
                "error_types": err_types,
                "errors": list(aud.errors),
                "meta": r.get("meta", {}),
            }
        )

    slices: Dict[str, Any] = {}
    slices["all"] = evaluate_slice(per_item, seed_offset=0)
    for idx, sub in enumerate(("H2L", "G"), 1):
        sub_items = [it for it in per_item if it["subset"] == sub]
        if sub_items:
            slices[f"subset_{sub}"] = evaluate_slice(sub_items, seed_offset=idx * 10)

    disciplines = sorted({it["discipline"] for it in per_item})
    if len(disciplines) > 1:
        for idx, d in enumerate(disciplines, 1):
            d_items = [it for it in per_item if it["discipline"] == d]
            slices[f"disc_{d}"] = evaluate_slice(d_items, seed_offset=100 + idx * 10)

    for idx, gf in enumerate(("deepseek", "gemini"), 1):
        g_items = [it for it in per_item if it["orig_gen_family"] == gf]
        if g_items:
            slices[f"orig_gen_{gf}"] = evaluate_slice(g_items, seed_offset=200 + idx * 10)

    # Extract fallback / retry / api failure metadata if present
    sec_per_para = stats.get("sec_per_paragraph")
    if sec_per_para is None and stats.get("wall_sec") is not None and stats.get("n_paragraphs"):
        sec_per_para = round(float(stats["wall_sec"]) / float(stats["n_paragraphs"]), 3)
    meta_summary: Dict[str, Any] = {
        "sec_per_paragraph": sec_per_para,
        "wall_sec": stats.get("wall_sec"),
        "amortized_wall_sec_per_paragraph": stats.get("amortized_wall_sec_per_paragraph"),
        "serial_sec_per_paragraph": stats.get("serial_sec_per_paragraph"),
        "mean_single_call_sec": stats.get("mean_single_call_sec"),
        "mean_api_duration_sec": stats.get("mean_api_duration_sec"),
        "segment_fallback_rate": stats.get("segment_fallback_rate"),
        "segment_retry_rate": stats.get("segment_retry_rate"),
        "paragraph_lock_rate": stats.get("paragraph_lock_rate"),
        "n_api_failed": stats.get("n_api_failed", stats.get("total_api_failed_calls")),
        "total_api_retries": stats.get("total_api_retries"),
    }

    return {
        "system": sys_name,
        "jsonl_path": str(jsonl_path) if jsonl_path else None,
        "meta_summary": meta_summary,
        "slices": slices,
    }


def main() -> None:
    econ_ref = load_jsonl(AV_DIR / "results" / "generations" / "econ_v2_acad_verifier_targeted_retry.jsonl")
    md_ref = load_jsonl(AV_DIR / "results" / "generations" / "md_v2_acad_verifier_targeted_retry.jsonl")
    econ_gf, md_gf = build_generator_family_maps()

    econ_specs: List[Tuple[str, Optional[Path], Optional[Path], bool]] = [
        ("orig_ai", None, None, True),
        ("official_hip_r1", P1_DIR / "results/generations/official_hip_r1.jsonl", P1_DIR / "results/generations/official_hip_r1.stats.json", False),
        ("official_hip_r3", P1_DIR / "results/generations/official_hip_r3.jsonl", P1_DIR / "results/generations/official_hip_r3.stats.json", False),
        ("official_hip_r5", P1_DIR / "results/generations/official_hip_r5.jsonl", P1_DIR / "results/generations/official_hip_r5.stats.json", False),
        ("bs_bon_085", P1_DIR / "results/generations/depo_bertscore_soft.jsonl", P1_DIR / "results/generations/depo_bertscore_soft.stats.json", False),
        ("v1_econ_sft_only", P1_DIR / "results/generations/ours_econ_sft_only.jsonl", P1_DIR / "results/generations/ours_econ_sft_only.stats.json", False),
        ("v1_mixed_ablation_sft", P1_DIR / "results/generations/ours_mixed_ablation_sft.jsonl", P1_DIR / "results/generations/ours_mixed_ablation_sft.stats.json", False),
        ("v1_econ_sft_tier1", P1_DIR / "results/generations/ours_econ_sft_tier1.jsonl", P1_DIR / "results/generations/ours_econ_sft_tier1.stats.json", False),
        ("v1_econ_twotier", P1_DIR / "results/generations/ours_full_twotier.jsonl", P1_DIR / "results/generations/ours_full_twotier.stats.json", False),
        ("v2_multidomain_sft_only", P2_DIR / "results/generations/econ_v2_multidomain_sft_only.jsonl", P2_DIR / "results/generations/econ_v2_multidomain_sft_only.stats.json", False),
        ("v2_multidomain_twotier", P2_DIR / "results/generations/econ_v2_multidomain_twotier.jsonl", P2_DIR / "results/generations/econ_v2_multidomain_twotier.stats.json", False),
        ("v2_acad_verifier_same_pool", AV_DIR / "results/generations/econ_v2_acad_verifier_same_pool.jsonl", AV_DIR / "results/generations/econ_v2_acad_verifier_same_pool.stats.json", False),
        ("v2_acad_verifier_targeted_retry", AV_DIR / "results/generations/econ_v2_acad_verifier_targeted_retry.jsonl", AV_DIR / "results/generations/econ_v2_acad_verifier_targeted_retry.stats.json", False),
        ("inst_deepseek_prompt", BASE_DIR / "generations/econ_inst_deepseek_prompt.jsonl", BASE_DIR / "generations/econ_inst_deepseek_prompt.stats.json", False),
        ("inst_gemini_prompt", BASE_DIR / "generations/econ_inst_gemini_prompt.jsonl", BASE_DIR / "generations/econ_inst_gemini_prompt.stats.json", False),
        ("inst_longcat_prompt", BASE_DIR / "generations/econ_inst_longcat_prompt.jsonl", BASE_DIR / "generations/econ_inst_longcat_prompt.stats.json", False),
        ("inst_deepseek_twotier", BASE_DIR / "generations/econ_inst_deepseek_twotier.jsonl", BASE_DIR / "generations/econ_inst_deepseek_twotier.stats.json", False),
        ("ours_three_tier", BASE_DIR.parent / "three_tier/generations/econ_ours_three_tier.jsonl", BASE_DIR.parent / "three_tier/generations/econ_ours_three_tier.stats.json", False),
    ]

    md_specs: List[Tuple[str, Optional[Path], Optional[Path], bool]] = [
        ("orig_ai", None, None, True),
        ("official_hip_r3", P2_DIR / "results/generations/md_official_hip_r3.jsonl", P2_DIR / "results/generations/md_official_hip_r3.stats.json", False),
        ("v1_econ_twotier", P2_DIR / "results/generations/md_v1_econ_twotier.jsonl", P2_DIR / "results/generations/md_v1_econ_twotier.stats.json", False),
        ("v2_multidomain_sft_only", P2_DIR / "results/generations/md_v2_multidomain_sft_only.jsonl", P2_DIR / "results/generations/md_v2_multidomain_sft_only.stats.json", False),
        ("v2_multidomain_twotier", P2_DIR / "results/generations/md_v2_multidomain_twotier.jsonl", P2_DIR / "results/generations/md_v2_multidomain_twotier.stats.json", False),
        ("v2_acad_verifier_same_pool", AV_DIR / "results/generations/md_v2_acad_verifier_same_pool.jsonl", AV_DIR / "results/generations/md_v2_acad_verifier_same_pool.stats.json", False),
        ("v2_acad_verifier_targeted_retry", AV_DIR / "results/generations/md_v2_acad_verifier_targeted_retry.jsonl", AV_DIR / "results/generations/md_v2_acad_verifier_targeted_retry.stats.json", False),
        ("inst_deepseek_prompt", BASE_DIR / "generations/md_inst_deepseek_prompt.jsonl", BASE_DIR / "generations/md_inst_deepseek_prompt.stats.json", False),
        ("inst_gemini_prompt", BASE_DIR / "generations/md_inst_gemini_prompt.jsonl", BASE_DIR / "generations/md_inst_gemini_prompt.stats.json", False),
        ("inst_longcat_prompt", BASE_DIR / "generations/md_inst_longcat_prompt.jsonl", BASE_DIR / "generations/md_inst_longcat_prompt.stats.json", False),
        ("inst_deepseek_twotier", BASE_DIR / "generations/md_inst_deepseek_twotier.jsonl", BASE_DIR / "generations/md_inst_deepseek_twotier.stats.json", False),
        ("ours_three_tier", BASE_DIR.parent / "three_tier/generations/md_ours_three_tier.jsonl", BASE_DIR.parent / "three_tier/generations/md_ours_three_tier.stats.json", False),
    ]

    out: Dict[str, Any] = {
        "audit_config": {
            "function": "check_econ_rewrite_en.audit_econ_rewrite",
            "forbid_ai_cliches": False,
            "strict_acronyms": False,
            "ncr_function": "tier1_symbolic_en.compute_net_change_rate",
            "bootstrap_resamples": 10000,
        },
        "econ_225": {},
        "multidomain_240": {},
    }

    for name, jp, sp, is_orig in econ_specs:
        if not is_orig and (jp is None or not jp.exists()):
            print(f"[SKIP econ] missing {jp}", flush=True)
            continue
        res = evaluate_system(name, jp, sp, econ_ref, econ_gf, is_orig=is_orig)
        out["econ_225"][name] = res
        a = res["slices"]["all"]
        print(
            f"[ECON {name:32s}] ZFC={a['zfc']['mean']*100:6.2f}% "
            f"[{a['zfc']['ci95_low']*100:5.1f},{a['zfc']['ci95_high']*100:5.1f}] | "
            f"NCR={a['ncr']['mean']*100:5.2f}% | errs={a['total_violation_instances']} | "
            f"sec={res['meta_summary']['sec_per_paragraph']}",
            flush=True,
        )

    for name, jp, sp, is_orig in md_specs:
        if not is_orig and (jp is None or not jp.exists()):
            print(f"[SKIP md] missing {jp}", flush=True)
            continue
        res = evaluate_system(name, jp, sp, md_ref, md_gf, is_orig=is_orig)
        out["multidomain_240"][name] = res
        a = res["slices"]["all"]
        print(
            f"[MD   {name:32s}] ZFC={a['zfc']['mean']*100:6.2f}% "
            f"[{a['zfc']['ci95_low']*100:5.1f},{a['zfc']['ci95_high']*100:5.1f}] | "
            f"NCR={a['ncr']['mean']*100:5.2f}% | errs={a['total_violation_instances']} | "
            f"sec={res['meta_summary']['sec_per_paragraph']}",
            flush=True,
        )

    out_path = BASE_DIR / "results" / "all_systems_fidelity_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved unified fidelity metrics to {out_path}", flush=True)


if __name__ == "__main__":
    main()
