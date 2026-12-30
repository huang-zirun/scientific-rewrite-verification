import os
#!/usr/bin/env python3
"""
Full-Population Four-Discipline (240 papers x 4 conditions) v3 Two-Pass Blind Review
Verification, Isolation Audit, Statistical Analysis, Detector-Gated Frontier, and Excel Export.

Usage:
  ./.venv/bin/python3 score_v3_md240.py --stage pass1
  ./.venv/bin/python3 score_v3_md240.py --stage full
"""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from scipy import stats

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
EXP_DIR = ROOT / "data/results"
V3_DIR = EXP_DIR / "blind_eval_v3"
KEY_DIR = ROOT / "internal_only" / "blind_keys" / "wave1_key"
CACHE_DIR = ROOT / "data" / "caches" / "blind_eval_v3"
RES_DIR = ROOT / "data" / "results" / "blind_eval_v3" / "results"
OUT_PKG_DIR = ROOT / "data/blind_eval_v3/wave1"
DET_CACHE_DIR = EXP_DIR / "detectors/results/score_cache_m4"
PANEL_METRICS_PATH = EXP_DIR / "detectors/results/panel_metrics_full_m4.json"
BRAIN_ROOT = Path(os.environ.get("BLIND_BRAIN_ROOT", str(ROOT / "data/caches/blind_eval_v3")))

SYSTEMS = ["unmodified_input", "inst_deepseek_prompt", "ours_wo_critic", "ours_full"]
REWRITTEN_SYSTEMS = ["inst_deepseek_prompt", "ours_wo_critic", "ours_full"]
SYS_TO_PM = {
    "unmodified_input": "raw_ai_orig",
    "inst_deepseek_prompt": "baseline_inst_deepseek_prompt",
    "ours_wo_critic": "v2_acad_verifier_targeted_retry",
    "ours_full": "ours_three_tier",
}
PRIMARY_DETECTORS = ["indep_roberta_large", "adaptive_roberta_large", "indomain_roberta_large"]
ALL_DETECTORS = [
    "indep_roberta_large",
    "adaptive_roberta_large",
    "indomain_roberta_large",
    "desklib_academic",
    "binoculars",
    "fast_detectgpt_falcon",
    "radar_vicuna",
    "fast_detectgpt",
]
ERR_COLS = [
    "E1_NUM", "E2_SIGN", "E3_BIND", "E4_DIR", "E5_SCOPE",
    "E6_CAUSE", "E7_LOC", "E8_ADD", "E9_OMIT", "E10_HEDGE",
]
DELTA_ORD = {"MAJOR_DEFECT": 0, "MINOR_SLIP": 1, "PRESERVED": 2, "IMPROVED": 3}
DISCIPLINES = ["biomed_clin", "cs_ai", "econ_fin", "stat_eng"]
SUBSETS = ["H2L", "G"]


def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def load_jsonl_dedup(path: Path) -> Tuple[Dict[str, dict], int, int]:
    rows_by_id: Dict[str, dict] = {}
    total_lines = 0
    dup_diff = 0
    if not path.exists():
        return rows_by_id, 0, 0
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        total_lines += 1
        obj = json.loads(ln)
        it = obj["item"]
        if it in rows_by_id and rows_by_id[it] != obj:
            dup_diff += 1
        rows_by_id[it] = obj
    return rows_by_id, total_lines, dup_diff


# ---------------- Statistical Helpers ----------------

def cohen_kappa_binary(a: List[int], b: List[int]) -> Optional[float]:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa1 = sum(a) / n
    pb1 = sum(b) / n
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    if abs(1 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return (po - pe) / (1 - pe)


def gwet_ac1_binary(a: List[int], b: List[int]) -> Optional[float]:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pi1 = (sum(a) + sum(b)) / (2 * n)
    pe = 2 * pi1 * (1 - pi1)
    if abs(1 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return (po - pe) / (1 - pe)


def weighted_kappa(a: List[int], b: List[int], levels: List[int], quadratic: bool = True) -> Optional[float]:
    n = len(a)
    if n == 0:
        return None
    k = len(levels)
    idx = {v: i for i, v in enumerate(levels)}
    O = np.zeros((k, k), dtype=float)
    for x, y in zip(a, b):
        O[idx[x], idx[y]] += 1.0
    O /= n
    p_a = O.sum(axis=1)
    p_b = O.sum(axis=0)
    E = np.outer(p_a, p_b)
    W = np.zeros((k, k), dtype=float)
    denom_scale = (k - 1) ** 2 if quadratic else (k - 1)
    for i in range(k):
        for j in range(k):
            W[i, j] = ((i - j) ** 2 if quadratic else abs(i - j)) / denom_scale
    num = float((W * O).sum())
    den = float((W * E).sum())
    if abs(den) < 1e-12:
        return 1.0 if abs(num) < 1e-12 else 0.0
    return 1.0 - num / den


def krippendorff_alpha_ordinal(a: List[int], b: List[int], levels: List[int]) -> Optional[float]:
    """Krippendorff's alpha for 2 raters with interval/ordinal squared metric on integer levels."""
    n = len(a)
    if n == 0:
        return None
    arr_a = np.array(a, dtype=float)
    arr_b = np.array(b, dtype=float)
    # Interval metric on integer scores (standard for 1-4 ordinal/interval alpha)
    d_o = float(np.mean((arr_a - arr_b) ** 2))
    pooled = np.concatenate([arr_a, arr_b])
    m = len(pooled)
    # Expected squared difference across all pairs (i != j) in pooled values
    # E[(X - Y)^2] for sampling without replacement = 2 * var(ddof=1)
    d_e = float(2.0 * np.var(pooled, ddof=1)) if m > 1 else 0.0
    if abs(d_e) < 1e-12:
        return 1.0 if abs(d_o) < 1e-12 else 0.0
    return 1.0 - d_o / d_e


def krippendorff_alpha_nominal_binary(a: List[int], b: List[int]) -> Optional[float]:
    n = len(a)
    if n == 0:
        return None
    d_o = sum(x != y for x, y in zip(a, b)) / n
    pooled = a + b
    m = len(pooled)
    n1 = sum(pooled)
    n0 = m - n1
    d_e = (2.0 * n1 * n0) / (m * (m - 1)) if m > 1 else 0.0
    if abs(d_e) < 1e-12:
        return 1.0 if abs(d_o) < 1e-12 else 0.0
    return 1.0 - d_o / d_e


def mcnemar_exact(a: List[int], b: List[int]) -> Dict[str, Any]:
    """Exact two-sided McNemar test on paired binary vectors (a vs b)."""
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)  # b=1, a=0
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)  # a=1, b=0
    n11 = sum(1 for x, y in zip(a, b) if x == 1 and y == 1)
    n00 = sum(1 for x, y in zip(a, b) if x == 0 and y == 0)
    disc = n01 + n10
    if disc == 0:
        p = 1.0
    else:
        p = float(stats.binomtest(min(n01, n10), disc, 0.5, alternative="two-sided").pvalue)
    return {
        "n": len(a),
        "n11": n11,
        "n10_a_only": n10,
        "n01_b_only": n01,
        "n00": n00,
        "diff_a_minus_b": round((sum(a) - sum(b)) / len(a), 4) if a else 0.0,
        "p_exact": round(p, 6),
    }


def bootstrap_ci_mean(vals: List[float], n_boot: int = 10000, seed: int = 20261222) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=float)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": n,
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std(ddof=1)), 4) if n > 1 else 0.0,
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
    }


def bootstrap_ci_rate(bits: List[int], n_boot: int = 10000, seed: int = 20261222) -> Dict[str, Any]:
    n = len(bits)
    k = int(sum(bits))
    res = bootstrap_ci_mean([float(x) for x in bits], n_boot=n_boot, seed=seed)
    return {
        "n": n,
        "k": k,
        "rate": res["mean"],
        "ci_low": res["ci_low"],
        "ci_high": res["ci_high"],
    }


def paired_wilcoxon(a: List[float], b: List[float]) -> Dict[str, Any]:
    diff = [x - y for x, y in zip(a, b)]
    ci = bootstrap_ci_mean(diff)
    nz = [d for d in diff if abs(d) > 1e-12]
    if not nz:
        p = 1.0
    else:
        p = float(stats.wilcoxon(nz, alternative="two-sided").pvalue)
    return {
        "mean_diff": ci["mean"],
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
        "p_wilcoxon": round(p, 6),
        "n_pos": sum(1 for d in diff if d > 1e-12),
        "n_zero": sum(1 for d in diff if abs(d) <= 1e-12),
        "n_neg": sum(1 for d in diff if d < -1e-12),
    }


def binary_iaa_summary(a: List[int], b: List[int]) -> Dict[str, Any]:
    n = len(a)
    agree = sum(x == y for x, y in zip(a, b))
    return {
        "n": n,
        "rate_a": round(sum(a) / n, 4) if n else None,
        "rate_b": round(sum(b) / n, 4) if n else None,
        "raw_agreement": round(agree / n, 4) if n else None,
        "cohen_kappa": round(cohen_kappa_binary(a, b), 4) if n else None,
        "gwet_ac1": round(gwet_ac1_binary(a, b), 4) if n else None,
        "krippendorff_alpha": round(krippendorff_alpha_nominal_binary(a, b), 4) if n else None,
        "mcnemar": mcnemar_exact(a, b),
    }


def ordinal_iaa_summary(a: List[int], b: List[int], levels: List[int]) -> Dict[str, Any]:
    n = len(a)
    exact = sum(x == y for x, y in zip(a, b)) / n if n else 0.0
    within1 = sum(abs(x - y) <= 1 for x, y in zip(a, b)) / n if n else 0.0
    mad = float(np.mean([abs(x - y) for x, y in zip(a, b)])) if n else 0.0
    rho, rho_p = (stats.spearmanr(a, b) if len(set(a)) > 1 and len(set(b)) > 1 else (float("nan"), float("nan")))
    return {
        "n": n,
        "mean_a": round(float(np.mean(a)), 4) if n else None,
        "mean_b": round(float(np.mean(b)), 4) if n else None,
        "exact_agreement": round(exact, 4),
        "within_1_agreement": round(within1, 4),
        "mae": round(mad, 4),
        "quadratic_weighted_kappa": round(weighted_kappa(a, b, levels, quadratic=True), 4) if n else None,
        "linear_weighted_kappa": round(weighted_kappa(a, b, levels, quadratic=False), 4) if n else None,
        "krippendorff_alpha_interval": round(krippendorff_alpha_ordinal(a, b, levels), 4) if n else None,
        "spearman_rho": None if math.isnan(rho) else round(float(rho), 4),
        "paired_diff_a_minus_b": paired_wilcoxon([float(x) for x in a], [float(x) for x in b]),
    }


# ---------------- Isolation Audit ----------------

def audit_isolation(audit_file: Path) -> Dict[str, Any]:
    if not audit_file.exists():
        return {"exists": False}
    entries = [json.loads(ln) for ln in audit_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    seen_cids = {}
    for e in entries:
        seen_cids[e["conversation_id"]] = e
    model_counts = Counter()
    expected_vs_actual = Counter()
    tool_counts = Counter()
    non_finish_violations = []
    missing_transcripts = 0
    total_in_tok = 0
    total_out_tok = 0
    for cid, e in seen_cids.items():
        tpath = BRAIN_ROOT / cid / ".system_generated/logs/transcript.jsonl"
        if not tpath.exists():
            missing_transcripts += 1
            continue
        for ln in tpath.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            if obj.get("type") == "PLANNER_RESPONSE":
                m = obj.get("model", "UNKNOWN")
                model_counts[m] += 1
                expected_vs_actual[f"{e['rater']} -> {m}"] += 1
                total_in_tok += int(obj.get("input_tokens") or 0)
                total_out_tok += int(obj.get("output_tokens") or 0)
                for tc in obj.get("tool_calls") or []:
                    tname = tc.get("name", "UNKNOWN")
                    tool_counts[tname] += 1
                    if tname != "finish":
                        non_finish_violations.append({"cid": cid, "rater": e["rater"], "tool": tname})
    return {
        "n_logged_calls": len(entries),
        "n_unique_subagents": len(seen_cids),
        "missing_transcripts": missing_transcripts,
        "backend_models": dict(model_counts),
        "rater_to_backend_model": dict(expected_vs_actual),
        "tool_calls": dict(tool_counts),
        "n_non_finish_violations": len(non_finish_violations),
        "violations_sample": non_finish_violations[:10],
        "total_input_tokens": total_in_tok,
        "total_output_tokens": total_out_tok,
    }


# ---------------- Pass 1 Analysis ----------------

def analyze_pass1(k1: List[dict], p1a: Dict[str, dict], p1b: Dict[str, dict]) -> Dict[str, Any]:
    by_item = {r["item"]: r for r in k1}
    # Schema validation
    missing_a = [r["item"] for r in k1 if r["item"] not in p1a]
    missing_b = [r["item"] for r in k1 if r["item"] not in p1b]

    # Intra-rater anchor consistency (48 anchors)
    anchors = [r for r in k1 if r["is_anchor"]]
    anchor_res = {}
    for rname, rmap in [("raterA", p1a), ("raterB", p1b)]:
        s1 = [rmap[r["anchor_of_item"]]["score"] for r in anchors if r["anchor_of_item"] in rmap and r["item"] in rmap]
        s2 = [rmap[r["item"]]["score"] for r in anchors if r["anchor_of_item"] in rmap and r["item"] in rmap]
        anchor_res[rname] = {
            "ordinal_1_4": ordinal_iaa_summary(s1, s2, [1, 2, 3, 4]),
            "binary_ge3": binary_iaa_summary([int(x >= 3) for x in s1], [int(x >= 3) for x in s2]),
            "binary_eq4": binary_iaa_summary([int(x == 4) for x in s1], [int(x == 4) for x in s2]),
        }

    # Unique 960 items
    uniq = [r for r in k1 if not r["is_anchor"]]
    # Index by (eval_id, system)
    p1_grid: Dict[str, Dict[str, dict]] = defaultdict(dict)
    for r in uniq:
        it = r["item"]
        ra = p1a[it]
        rb = p1b[it]
        p1_grid[r["eval_id"]][r["system"]] = {
            "item": it,
            "eval_id": r["eval_id"],
            "discipline": r["discipline"],
            "subset": r["subset"],
            "system": r["system"],
            "text": r["text"],
            "score_a": ra["score"],
            "issue_a": ra["primary_issue"],
            "note_a": ra["note"],
            "score_b": rb["score"],
            "issue_b": rb["primary_issue"],
            "note_b": rb["note"],
            "score_mean": (ra["score"] + rb["score"]) / 2.0,
            "score_min": min(ra["score"], rb["score"]),
            "both_ge3": int(ra["score"] >= 3 and rb["score"] >= 3),
            "mean_ge3": int((ra["score"] + rb["score"]) >= 6),
            "both_eq4": int(ra["score"] == 4 and rb["score"] == 4),
        }

    eval_ids = sorted(p1_grid.keys())

    # Cross-rater IAA overall & per condition
    iaa_overall_a = [p1a[r["item"]]["score"] for r in uniq]
    iaa_overall_b = [p1b[r["item"]]["score"] for r in uniq]
    cross_iaa = {
        "all_960": {
            "ordinal_1_4": ordinal_iaa_summary(iaa_overall_a, iaa_overall_b, [1, 2, 3, 4]),
            "binary_ge3": binary_iaa_summary([int(x >= 3) for x in iaa_overall_a], [int(x >= 3) for x in iaa_overall_b]),
            "binary_eq4": binary_iaa_summary([int(x == 4) for x in iaa_overall_a], [int(x == 4) for x in iaa_overall_b]),
        },
        "by_system": {},
    }
    for sys in SYSTEMS:
        sa = [p1_grid[eid][sys]["score_a"] for eid in eval_ids]
        sb = [p1_grid[eid][sys]["score_b"] for eid in eval_ids]
        cross_iaa["by_system"][sys] = {
            "ordinal_1_4": ordinal_iaa_summary(sa, sb, [1, 2, 3, 4]),
            "binary_ge3": binary_iaa_summary([int(x >= 3) for x in sa], [int(x >= 3) for x in sb]),
            "binary_eq4": binary_iaa_summary([int(x == 4) for x in sa], [int(x == 4) for x in sb]),
        }

    # Per-system summary (240 papers)
    by_sys = {}
    clean_ge3_ids = [eid for eid in eval_ids if p1_grid[eid]["unmodified_input"]["both_ge3"] == 1]
    clean_eq4_ids = [eid for eid in eval_ids if p1_grid[eid]["unmodified_input"]["both_eq4"] == 1]
    for sys in SYSTEMS:
        rows = [p1_grid[eid][sys] for eid in eval_ids]
        sa = [x["score_a"] for x in rows]
        sb = [x["score_b"] for x in rows]
        sm = [x["score_mean"] for x in rows]
        inp_a = [p1_grid[eid]["unmodified_input"]["score_a"] for eid in eval_ids]
        inp_b = [p1_grid[eid]["unmodified_input"]["score_b"] for eid in eval_ids]
        inp_m = [p1_grid[eid]["unmodified_input"]["score_mean"] for eid in eval_ids]
        delta_m = [m - im for m, im in zip(sm, inp_m)]
        by_sys[sys] = {
            "n": len(rows),
            "mean_score_consensus": bootstrap_ci_mean(sm),
            "mean_score_raterA": bootstrap_ci_mean([float(x) for x in sa]),
            "mean_score_raterB": bootstrap_ci_mean([float(x) for x in sb]),
            "dist_raterA": dict(sorted(Counter(sa).items())),
            "dist_raterB": dict(sorted(Counter(sb).items())),
            "issues_raterA": dict(Counter(x["issue_a"] for x in rows).most_common()),
            "issues_raterB": dict(Counter(x["issue_b"] for x in rows).most_common()),
            "ge3_both": bootstrap_ci_rate([x["both_ge3"] for x in rows]),
            "ge3_mean": bootstrap_ci_rate([x["mean_ge3"] for x in rows]),
            "ge3_raterA": bootstrap_ci_rate([int(x >= 3) for x in sa]),
            "ge3_raterB": bootstrap_ci_rate([int(x >= 3) for x in sb]),
            "eq4_both": bootstrap_ci_rate([x["both_eq4"] for x in rows]),
            "eq4_raterA": bootstrap_ci_rate([int(x == 4) for x in sa]),
            "eq4_raterB": bootstrap_ci_rate([int(x == 4) for x in sb]),
            "delta_vs_input_consensus": paired_wilcoxon(sm, inp_m),
            "delta_vs_input_raterA": paired_wilcoxon([float(x) for x in sa], [float(x) for x in inp_a]),
            "delta_vs_input_raterB": paired_wilcoxon([float(x) for x in sb], [float(x) for x in inp_b]),
            "delta_severe_drop_le_m1_5": sum(1 for d in delta_m if d <= -1.5),
            "cond_on_clean_input_both_ge3": {
                "n_clean": len(clean_ge3_ids),
                "retain_both_ge3": bootstrap_ci_rate([p1_grid[eid][sys]["both_ge3"] for eid in clean_ge3_ids]),
                "retain_mean_ge3": bootstrap_ci_rate([p1_grid[eid][sys]["mean_ge3"] for eid in clean_ge3_ids]),
            },
            "cond_on_clean_input_both_eq4": {
                "n_clean": len(clean_eq4_ids),
                "retain_both_ge3": bootstrap_ci_rate([p1_grid[eid][sys]["both_ge3"] for eid in clean_eq4_ids]),
                "retain_both_eq4": bootstrap_ci_rate([p1_grid[eid][sys]["both_eq4"] for eid in clean_eq4_ids]),
            },
        }

    # Pairwise system comparisons
    pairwise = {}
    pairs = [
        ("ours_full", "unmodified_input"),
        ("ours_full", "inst_deepseek_prompt"),
        ("ours_full", "ours_wo_critic"),
        ("ours_wo_critic", "unmodified_input"),
        ("ours_wo_critic", "inst_deepseek_prompt"),
        ("inst_deepseek_prompt", "unmodified_input"),
    ]
    for s1, s2 in pairs:
        key = f"{s1}_vs_{s2}"
        pairwise[key] = {
            "mean_score_wilcoxon": paired_wilcoxon(
                [p1_grid[eid][s1]["score_mean"] for eid in eval_ids],
                [p1_grid[eid][s2]["score_mean"] for eid in eval_ids],
            ),
            "both_ge3_mcnemar": mcnemar_exact(
                [p1_grid[eid][s1]["both_ge3"] for eid in eval_ids],
                [p1_grid[eid][s2]["both_ge3"] for eid in eval_ids],
            ),
            "both_eq4_mcnemar": mcnemar_exact(
                [p1_grid[eid][s1]["both_eq4"] for eid in eval_ids],
                [p1_grid[eid][s2]["both_eq4"] for eid in eval_ids],
            ),
        }

    return {
        "coverage": {"n_expected": len(k1), "missing_raterA": len(missing_a), "missing_raterB": len(missing_b)},
        "intra_rater_anchors_48": anchor_res,
        "cross_rater_iaa": cross_iaa,
        "by_system_240": by_sys,
        "pairwise_240": pairwise,
        "_grid": p1_grid,
        "_eval_ids": eval_ids,
    }


# ---------------- Pass 2 Analysis ----------------

def validate_p2_logic(rows: Dict[str, dict]) -> int:
    errs = 0
    for it, r in rows.items():
        any_err = any(r.get(ec) == "Y" for ec in ERR_COLS)
        if any_err and r.get("FAITHFUL") != "N":
            errs += 1
        if (not any_err) and r.get("FAITHFUL") != "Y":
            errs += 1
        if r.get("FAITHFUL") == "Y" and r.get("FACT_SEVERITY") != "NONE":
            errs += 1
        if r.get("FAITHFUL") == "N" and r.get("EDIT_QUALITY_DELTA") != "MAJOR_DEFECT":
            errs += 1
    return errs


def p2_flags(row: dict) -> Dict[str, int]:
    f = int(row["FAITHFUL"] == "Y")
    f_hard = int(not (row["FAITHFUL"] == "N" and row["FACT_SEVERITY"] == "HARD"))
    no_major_new = int(row["FAITHFUL"] == "Y" and row["EDIT_QUALITY_DELTA"] != "MAJOR_DEFECT")
    no_new = int(row["FAITHFUL"] == "Y" and row["EDIT_QUALITY_DELTA"] in ("IMPROVED", "PRESERVED"))
    return {
        "faithful": f,
        "faithful_hard": f_hard,
        "no_major_new": no_major_new,
        "no_new": no_new,
        "delta_ord": DELTA_ORD[row["EDIT_QUALITY_DELTA"]],
    }


def analyze_pass2(k2: List[dict], p2a: Dict[str, dict], p2b: Dict[str, dict], eval_ids: List[str], p1_grid: dict) -> Dict[str, Any]:
    missing_a = [r["item"] for r in k2 if r["item"] not in p2a]
    missing_b = [r["item"] for r in k2 if r["item"] not in p2b]
    logic_err_a = validate_p2_logic(p2a)
    logic_err_b = validate_p2_logic(p2b)

    # Intra-rater anchor consistency (36 anchors)
    anchors = [r for r in k2 if r["is_anchor"]]
    anchor_res = {}
    for rname, rmap in [("raterA", p2a), ("raterB", p2b)]:
        pairs_rows = [(rmap[r["anchor_of_item"]], rmap[r["item"]]) for r in anchors if r["anchor_of_item"] in rmap and r["item"] in rmap]
        f1 = [p2_flags(x) for x, _ in pairs_rows]
        f2 = [p2_flags(y) for _, y in pairs_rows]
        anchor_res[rname] = {
            "n_pairs": len(pairs_rows),
            "faithful": binary_iaa_summary([x["faithful"] for x in f1], [x["faithful"] for x in f2]),
            "faithful_hard": binary_iaa_summary([x["faithful_hard"] for x in f1], [x["faithful_hard"] for x in f2]),
            "no_major_new": binary_iaa_summary([x["no_major_new"] for x in f1], [x["no_major_new"] for x in f2]),
            "no_new": binary_iaa_summary([x["no_new"] for x in f1], [x["no_new"] for x in f2]),
            "delta_4level": ordinal_iaa_summary([x["delta_ord"] for x in f1], [x["delta_ord"] for x in f2], [0, 1, 2, 3]),
        }

    # Unique 720 rewritten items + deterministic unmodified_input
    uniq = [r for r in k2 if not r["is_anchor"]]
    p2_grid: Dict[str, Dict[str, dict]] = defaultdict(dict)
    for eid in eval_ids:
        det_row = {ec: "" for ec in ERR_COLS}
        det_row.update({
            "item": f"DET_{eid}",
            "FAITHFUL": "Y",
            "FACT_SEVERITY": "NONE",
            "EDIT_QUALITY_DELTA": "PRESERVED",
            "evidence": "Deterministic verbatim control (identical to SOURCE).",
        })
        p2_grid[eid]["unmodified_input"] = {
            "item": f"DET_{eid}",
            "eval_id": eid,
            "discipline": p1_grid[eid]["unmodified_input"]["discipline"],
            "subset": p1_grid[eid]["unmodified_input"]["subset"],
            "system": "unmodified_input",
            "ra": det_row,
            "rb": det_row,
            "fa": p2_flags(det_row),
            "fb": p2_flags(det_row),
            "both_faithful": 1,
            "either_faithful": 1,
            "both_faithful_hard": 1,
            "both_no_major_new": 1,
            "both_no_new": 1,
        }

    for r in uniq:
        it = r["item"]
        ra = p2a[it]
        rb = p2b[it]
        fa = p2_flags(ra)
        fb = p2_flags(rb)
        p2_grid[r["eval_id"]][r["system"]] = {
            "item": it,
            "eval_id": r["eval_id"],
            "discipline": r["discipline"],
            "subset": r["subset"],
            "system": r["system"],
            "ra": ra,
            "rb": rb,
            "fa": fa,
            "fb": fb,
            "both_faithful": int(fa["faithful"] == 1 and fb["faithful"] == 1),
            "either_faithful": int(fa["faithful"] == 1 or fb["faithful"] == 1),
            "both_faithful_hard": int(fa["faithful_hard"] == 1 and fb["faithful_hard"] == 1),
            "both_no_major_new": int(fa["no_major_new"] == 1 and fb["no_major_new"] == 1),
            "both_no_new": int(fa["no_new"] == 1 and fb["no_new"] == 1),
        }

    # Cross-rater IAA on 720 rewritten items (primary) + per system
    def compute_iaa_slice(rows_slice: List[dict]) -> dict:
        fa_list = [x["fa"] for x in rows_slice]
        fb_list = [x["fb"] for x in rows_slice]
        return {
            "n": len(rows_slice),
            "faithful": binary_iaa_summary([x["faithful"] for x in fa_list], [x["faithful"] for x in fb_list]),
            "faithful_hard": binary_iaa_summary([x["faithful_hard"] for x in fa_list], [x["faithful_hard"] for x in fb_list]),
            "no_major_new": binary_iaa_summary([x["no_major_new"] for x in fa_list], [x["no_major_new"] for x in fb_list]),
            "no_new": binary_iaa_summary([x["no_new"] for x in fa_list], [x["no_new"] for x in fb_list]),
            "delta_4level": ordinal_iaa_summary([x["delta_ord"] for x in fa_list], [x["delta_ord"] for x in fb_list], [0, 1, 2, 3]),
        }

    rewritten_rows = [p2_grid[eid][sys] for eid in eval_ids for sys in REWRITTEN_SYSTEMS]
    cross_iaa = {
        "rewritten_720": compute_iaa_slice(rewritten_rows),
        "by_system": {sys: compute_iaa_slice([p2_grid[eid][sys] for eid in eval_ids]) for sys in REWRITTEN_SYSTEMS},
    }

    # Per-system Pass 2 summary (240 papers)
    by_sys = {}
    for sys in SYSTEMS:
        rows = [p2_grid[eid][sys] for eid in eval_ids]
        err_counts = {}
        for ec in ERR_COLS:
            ca = sum(1 for x in rows if x["ra"][ec] == "Y")
            cb = sum(1 for x in rows if x["rb"][ec] == "Y")
            ce = sum(1 for x in rows if x["ra"][ec] == "Y" or x["rb"][ec] == "Y")
            cboth = sum(1 for x in rows if x["ra"][ec] == "Y" and x["rb"][ec] == "Y")
            err_counts[ec] = {"raterA": ca, "raterB": cb, "either": ce, "both": cboth}

        by_sys[sys] = {
            "n": len(rows),
            "faithful_both": bootstrap_ci_rate([x["both_faithful"] for x in rows]),
            "faithful_raterA": bootstrap_ci_rate([x["fa"]["faithful"] for x in rows]),
            "faithful_raterB": bootstrap_ci_rate([x["fb"]["faithful"] for x in rows]),
            "faithful_hard_both": bootstrap_ci_rate([x["both_faithful_hard"] for x in rows]),
            "faithful_hard_raterA": bootstrap_ci_rate([x["fa"]["faithful_hard"] for x in rows]),
            "faithful_hard_raterB": bootstrap_ci_rate([x["fb"]["faithful_hard"] for x in rows]),
            "no_major_new_both": bootstrap_ci_rate([x["both_no_major_new"] for x in rows]),
            "no_major_new_raterA": bootstrap_ci_rate([x["fa"]["no_major_new"] for x in rows]),
            "no_major_new_raterB": bootstrap_ci_rate([x["fb"]["no_major_new"] for x in rows]),
            "no_new_both": bootstrap_ci_rate([x["both_no_new"] for x in rows]),
            "no_new_raterA": bootstrap_ci_rate([x["fa"]["no_new"] for x in rows]),
            "no_new_raterB": bootstrap_ci_rate([x["fb"]["no_new"] for x in rows]),
            "severity_dist_raterA": dict(Counter(x["ra"]["FACT_SEVERITY"] for x in rows)),
            "severity_dist_raterB": dict(Counter(x["rb"]["FACT_SEVERITY"] for x in rows)),
            "delta_dist_raterA": dict(Counter(x["ra"]["EDIT_QUALITY_DELTA"] for x in rows)),
            "delta_dist_raterB": dict(Counter(x["rb"]["EDIT_QUALITY_DELTA"] for x in rows)),
            "error_codes": err_counts,
        }

    # Pairwise Pass 2 McNemar
    pairwise = {}
    for s1, s2 in [
        ("ours_full", "inst_deepseek_prompt"),
        ("ours_full", "ours_wo_critic"),
        ("ours_wo_critic", "inst_deepseek_prompt"),
    ]:
        pairwise[f"{s1}_vs_{s2}"] = {
            "faithful_both": mcnemar_exact(
                [p2_grid[eid][s1]["both_faithful"] for eid in eval_ids],
                [p2_grid[eid][s2]["both_faithful"] for eid in eval_ids],
            ),
            "faithful_hard_both": mcnemar_exact(
                [p2_grid[eid][s1]["both_faithful_hard"] for eid in eval_ids],
                [p2_grid[eid][s2]["both_faithful_hard"] for eid in eval_ids],
            ),
            "no_major_new_both": mcnemar_exact(
                [p2_grid[eid][s1]["both_no_major_new"] for eid in eval_ids],
                [p2_grid[eid][s2]["both_no_major_new"] for eid in eval_ids],
            ),
            "no_new_both": mcnemar_exact(
                [p2_grid[eid][s1]["both_no_new"] for eid in eval_ids],
                [p2_grid[eid][s2]["both_no_new"] for eid in eval_ids],
            ),
        }

    # Cross-pass diagnostic: Pass 1 delta vs Pass 2 EDIT_QUALITY_DELTA
    cross_pass = {}
    for sys in REWRITTEN_SYSTEMS:
        buckets = defaultdict(list)
        for eid in eval_ids:
            d_p1 = p1_grid[eid][sys]["score_mean"] - p1_grid[eid]["unmodified_input"]["score_mean"]
            # Worst-case consensus label between the two raters
            w_ord = min(p2_grid[eid][sys]["fa"]["delta_ord"], p2_grid[eid][sys]["fb"]["delta_ord"])
            lbl = [k for k, v in DELTA_ORD.items() if v == w_ord][0]
            buckets[lbl].append(d_p1)
        cross_pass[sys] = {
            lbl: {"n": len(vals), "mean_p1_delta": round(float(np.mean(vals)), 4) if vals else None}
            for lbl, vals in buckets.items()
        }

    return {
        "coverage": {
            "n_expected": len(k2),
            "missing_raterA": len(missing_a),
            "missing_raterB": len(missing_b),
            "logic_errors_raterA": logic_err_a,
            "logic_errors_raterB": logic_err_b,
        },
        "intra_rater_anchors_36": anchor_res,
        "cross_rater_iaa": cross_iaa,
        "by_system_240": by_sys,
        "pairwise_240": pairwise,
        "cross_pass_p1_vs_p2": cross_pass,
        "_grid": p2_grid,
    }


# ---------------- Detector-Gated Frontier ----------------

def load_detectors_and_verify(eval_ids: List[str], p1_grid: dict) -> Tuple[dict, dict, dict]:
    pm = json.loads(PANEL_METRICS_PATH.read_text(encoding="utf-8"))
    md_pm = pm["benchmarks"]["multidomain_240"]
    cal = md_pm["calibration_dev_human"]

    det_scores: Dict[str, Dict[str, Dict[str, float]]] = {}
    det_verify: Dict[str, Dict[str, Any]] = {}
    thresholds: Dict[str, Dict[str, float]] = {}

    for det in ALL_DETECTORS:
        sc = json.loads((DET_CACHE_DIR / f"det_{det}.json").read_text(encoding="utf-8"))["scores"]
        tau5 = float(cal[det]["tau_5pct_fpr"])
        tau1 = float(cal[det]["tau_1pct_fpr"])
        thresholds[det] = {"tau_5pct_fpr": tau5, "tau_1pct_fpr": tau1}
        det_scores[det] = {}
        det_verify[det] = {}
        for sys in SYSTEMS:
            det_scores[det][sys] = {}
            miss = 0
            flagged5 = 0
            flagged1 = 0
            for eid in eval_ids:
                txt = p1_grid[eid][sys]["text"]
                val = sc.get(sha1(txt), sc.get(sha1(txt.strip())))
                if val is None:
                    miss += 1
                else:
                    det_scores[det][sys][eid] = float(val)
                    if float(val) >= tau5:
                        flagged5 += 1
                    if float(val) >= tau1:
                        flagged1 += 1
            pm_det = md_pm["systems"][SYS_TO_PM[sys]]["subsets"]["all"]["detectors"][det]
            pm_k5 = pm_det["tpr_at_5pct_fpr"]["k"]
            pm_k1 = pm_det["tpr_at_1pct_fpr"]["k"]
            det_verify[det][sys] = {
                "missing": miss,
                "flagged5_calc": flagged5,
                "flagged5_pm": pm_k5,
                "match_5pct": (flagged5 == pm_k5),
                "flagged1_calc": flagged1,
                "flagged1_pm": pm_k1,
                "match_1pct": (flagged1 == pm_k1),
            }
    return det_scores, thresholds, det_verify


def compute_detector_frontier(
    eval_ids: List[str],
    p1_grid: dict,
    p2_grid: dict,
    det_scores: dict,
    thresholds: dict,
    det_list: List[str],
) -> Dict[str, Any]:
    out = {}
    for fpr_key, tau_field in [("fpr_5pct", "tau_5pct_fpr"), ("fpr_1pct", "tau_1pct_fpr")]:
        out[fpr_key] = {}
        for det in det_list:
            tau = thresholds[det][tau_field]
            per_sys = {}
            vectors: Dict[str, Dict[str, List[int]]] = {}
            orig_flagged_ids = [eid for eid in eval_ids if det_scores[det]["unmodified_input"][eid] >= tau]

            for sys in SYSTEMS:
                pass_v = [int(det_scores[det][sys][eid] < tau) for eid in eval_ids]
                # Consensus (Strict AND across both raters)
                f_v = [int(p and p2_grid[eid][sys]["both_faithful"]) for p, eid in zip(pass_v, eval_ids)]
                f_hard_v = [int(p and p2_grid[eid][sys]["both_faithful_hard"]) for p, eid in zip(pass_v, eval_ids)]
                f_nomaj_v = [int(p and p2_grid[eid][sys]["both_no_major_new"]) for p, eid in zip(pass_v, eval_ids)]
                f_nonew_v = [int(p and p2_grid[eid][sys]["both_no_new"]) for p, eid in zip(pass_v, eval_ids)]
                fu_ge3_both_v = [int(p and p2_grid[eid][sys]["both_faithful"] and p1_grid[eid][sys]["both_ge3"]) for p, eid in zip(pass_v, eval_ids)]
                fu_ge3_mean_v = [int(p and p2_grid[eid][sys]["both_faithful"] and p1_grid[eid][sys]["mean_ge3"]) for p, eid in zip(pass_v, eval_ids)]
                fu_eq4_both_v = [int(p and p2_grid[eid][sys]["both_faithful"] and p1_grid[eid][sys]["both_eq4"]) for p, eid in zip(pass_v, eval_ids)]

                # Single-rater sensitivity checks
                ra_f_v = [int(p and p2_grid[eid][sys]["fa"]["faithful"]) for p, eid in zip(pass_v, eval_ids)]
                rb_f_v = [int(p and p2_grid[eid][sys]["fb"]["faithful"]) for p, eid in zip(pass_v, eval_ids)]
                ra_nomaj_v = [int(p and p2_grid[eid][sys]["fa"]["no_major_new"]) for p, eid in zip(pass_v, eval_ids)]
                rb_nomaj_v = [int(p and p2_grid[eid][sys]["fb"]["no_major_new"]) for p, eid in zip(pass_v, eval_ids)]
                ra_fu_ge3_v = [int(p and p2_grid[eid][sys]["fa"]["faithful"] and p1_grid[eid][sys]["score_a"] >= 3) for p, eid in zip(pass_v, eval_ids)]
                rb_fu_ge3_v = [int(p and p2_grid[eid][sys]["fb"]["faithful"] and p1_grid[eid][sys]["score_b"] >= 3) for p, eid in zip(pass_v, eval_ids)]

                # Conditional on originally flagged inputs
                cond_pass = [int(det_scores[det][sys][eid] < tau) for eid in orig_flagged_ids]
                cond_f = [int(det_scores[det][sys][eid] < tau and p2_grid[eid][sys]["both_faithful"]) for eid in orig_flagged_ids]
                cond_nomaj = [int(det_scores[det][sys][eid] < tau and p2_grid[eid][sys]["both_no_major_new"]) for eid in orig_flagged_ids]
                cond_fu_ge3 = [int(det_scores[det][sys][eid] < tau and p2_grid[eid][sys]["both_faithful"] and p1_grid[eid][sys]["both_ge3"]) for eid in orig_flagged_ids]

                vectors[sys] = {
                    "P": pass_v,
                    "F": f_v,
                    "F_hard": f_hard_v,
                    "F_NoMajorNew": f_nomaj_v,
                    "F_NoNew": f_nonew_v,
                    "FU_ge3_both": fu_ge3_both_v,
                    "FU_ge3_mean": fu_ge3_mean_v,
                    "FU_eq4_both": fu_eq4_both_v,
                }
                per_sys[sys] = {
                    "P": bootstrap_ci_rate(pass_v),
                    "F": bootstrap_ci_rate(f_v),
                    "F_hard": bootstrap_ci_rate(f_hard_v),
                    "F_NoMajorNew": bootstrap_ci_rate(f_nomaj_v),
                    "F_NoNew": bootstrap_ci_rate(f_nonew_v),
                    "FU_ge3_both": bootstrap_ci_rate(fu_ge3_both_v),
                    "FU_ge3_mean": bootstrap_ci_rate(fu_ge3_mean_v),
                    "FU_eq4_both": bootstrap_ci_rate(fu_eq4_both_v),
                    "single_rater": {
                        "raterA_F": bootstrap_ci_rate(ra_f_v),
                        "raterB_F": bootstrap_ci_rate(rb_f_v),
                        "raterA_F_NoMajorNew": bootstrap_ci_rate(ra_nomaj_v),
                        "raterB_F_NoMajorNew": bootstrap_ci_rate(rb_nomaj_v),
                        "raterA_FU_ge3": bootstrap_ci_rate(ra_fu_ge3_v),
                        "raterB_FU_ge3": bootstrap_ci_rate(rb_fu_ge3_v),
                    },
                    "cond_on_orig_flagged": {
                        "n_flagged": len(orig_flagged_ids),
                        "flip_P": bootstrap_ci_rate(cond_pass),
                        "flip_F": bootstrap_ci_rate(cond_f),
                        "flip_F_NoMajorNew": bootstrap_ci_rate(cond_nomaj),
                        "flip_FU_ge3_both": bootstrap_ci_rate(cond_fu_ge3),
                    },
                }

            pairwise = {}
            for s1, s2 in [
                ("ours_full", "inst_deepseek_prompt"),
                ("ours_full", "ours_wo_critic"),
                ("ours_full", "unmodified_input"),
                ("ours_wo_critic", "inst_deepseek_prompt"),
            ]:
                pairwise[f"{s1}_vs_{s2}"] = {
                    m: mcnemar_exact(vectors[s1][m], vectors[s2][m])
                    for m in ["P", "F", "F_NoMajorNew", "F_NoNew", "FU_ge3_both", "FU_eq4_both"]
                }

            out[fpr_key][det] = {
                "tau": tau,
                "systems": per_sys,
                "pairwise_mcnemar": pairwise,
            }
    return out


# ---------------- Stratified Breakdowns ----------------

def compute_stratified(
    eval_ids: List[str], p1_grid: dict, p2_grid: dict, det_scores: dict, thresholds: dict
) -> Dict[str, Any]:
    def summarize_slice(slice_ids: List[str]) -> Dict[str, Any]:
        res = {"n_papers": len(slice_ids), "systems": {}}
        for sys in SYSTEMS:
            p1_rows = [p1_grid[eid][sys] for eid in slice_ids]
            p2_rows = [p2_grid[eid][sys] for eid in slice_ids]
            inp_m = [p1_grid[eid]["unmodified_input"]["score_mean"] for eid in slice_ids]
            sys_m = [x["score_mean"] for x in p1_rows]
            det_block = {}
            for det in PRIMARY_DETECTORS:
                tau5 = thresholds[det]["tau_5pct_fpr"]
                p_bits = [int(det_scores[det][sys][eid] < tau5) for eid in slice_ids]
                f_bits = [int(p and p2_grid[eid][sys]["both_faithful"]) for p, eid in zip(p_bits, slice_ids)]
                nm_bits = [int(p and p2_grid[eid][sys]["both_no_major_new"]) for p, eid in zip(p_bits, slice_ids)]
                fu3_bits = [int(p and p2_grid[eid][sys]["both_faithful"] and p1_grid[eid][sys]["both_ge3"]) for p, eid in zip(p_bits, slice_ids)]
                det_block[det] = {
                    "P5": round(sum(p_bits) / len(slice_ids), 4),
                    "F5": round(sum(f_bits) / len(slice_ids), 4),
                    "F_NoMajorNew5": round(sum(nm_bits) / len(slice_ids), 4),
                    "FU_ge3_5": round(sum(fu3_bits) / len(slice_ids), 4),
                }
            res["systems"][sys] = {
                "p1_mean": round(float(np.mean(sys_m)), 4),
                "p1_delta_vs_input": round(float(np.mean([a - b for a, b in zip(sys_m, inp_m)])), 4),
                "p1_both_ge3": round(sum(x["both_ge3"] for x in p1_rows) / len(slice_ids), 4),
                "p1_both_eq4": round(sum(x["both_eq4"] for x in p1_rows) / len(slice_ids), 4),
                "p2_faithful_both": round(sum(x["both_faithful"] for x in p2_rows) / len(slice_ids), 4),
                "p2_no_major_new_both": round(sum(x["both_no_major_new"] for x in p2_rows) / len(slice_ids), 4),
                "p2_no_new_both": round(sum(x["both_no_new"] for x in p2_rows) / len(slice_ids), 4),
                "detectors_5pct": det_block,
            }
        return res

    by_disc = {
        d: summarize_slice([eid for eid in eval_ids if p1_grid[eid]["unmodified_input"]["discipline"] == d])
        for d in DISCIPLINES
    }
    by_sub = {
        s: summarize_slice([eid for eid in eval_ids if p1_grid[eid]["unmodified_input"]["subset"] == s])
        for s in SUBSETS
    }
    return {"by_discipline": by_disc, "by_subset": by_sub}


# ---------------- Excel & Markdown Exports ----------------

def style_header(ws, n_cols: int):
    fill = PatternFill("solid", fgColor="1F4E78")
    font = Font(bold=True, color="FFFFFF", size=11)
    for col in range(1, n_cols + 1):
        cell = ws.cell(row=1, column=col)
        cell.fill = fill
        cell.font = font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.freeze_panes = "A2"


def autosize(ws, max_w: int = 48):
    for col in ws.columns:
        col_letter = col[0].column_letter
        mx = 0
        for c in col[:200]:
            v = str(c.value or "")
            mx = max(mx, min(len(v), max_w))
        ws.column_dimensions[col_letter].width = max(10, min(mx + 3, max_w))


def export_excel_deliverables(
    report: dict,
    k1: List[dict],
    p1a: Dict[str, dict],
    p1b: Dict[str, dict],
    k2: List[dict],
    p2a: Dict[str, dict],
    p2b: Dict[str, dict],
    p1_grid: dict,
    p2_grid: dict,
    det_scores: dict,
    thresholds: dict,
    eval_ids: List[str],
):
    OUT_PKG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Summary Workbook
    wb = Workbook()
    ws = wb.active
    ws.title = "Core_Summary_240"
    headers = [
        "Condition", "Pass1_Mean(1-4)", "Pass1_Delta_vs_Input", "Pass1_Wilcoxon_p",
        "Pass1_Both>=3", "Pass1_Mean>=3", "Pass1_Both=4",
        "Pass2_Faithful(Both)", "Pass2_HardFaithful(Both)", "Pass2_NoMajorNew(Both)", "Pass2_NoNew(Both)",
        "Indep_P@5", "Indep_F@5", "Indep_F+NoMajorNew@5", "Indep_FU(>=3)@5",
        "Retr_P@5", "Retr_F@5", "Retr_F+NoMajorNew@5", "Retr_FU(>=3)@5",
        "Dom_P@5", "Dom_F@5", "Dom_F+NoMajorNew@5", "Dom_FU(>=3)@5",
    ]
    ws.append(headers)
    f5 = report["detector_frontier"]["fpr_5pct"]
    for sys in SYSTEMS:
        s1 = report["pass1"]["by_system_240"][sys]
        s2 = report["pass2"]["by_system_240"][sys]
        row = [
            sys,
            s1["mean_score_consensus"]["mean"],
            s1["delta_vs_input_consensus"]["mean_diff"],
            s1["delta_vs_input_consensus"]["p_wilcoxon"],
            s1["ge3_both"]["rate"],
            s1["ge3_mean"]["rate"],
            s1["eq4_both"]["rate"],
            s2["faithful_both"]["rate"],
            s2["faithful_hard_both"]["rate"],
            s2["no_major_new_both"]["rate"],
            s2["no_new_both"]["rate"],
        ]
        for det in PRIMARY_DETECTORS:
            ds = f5[det]["systems"][sys]
            row.extend([ds["P"]["rate"], ds["F"]["rate"], ds["F_NoMajorNew"]["rate"], ds["FU_ge3_both"]["rate"]])
        ws.append(row)
    style_header(ws, len(headers))
    autosize(ws)

    # Sheet 2: IAA & Intra-Rater Anchors
    ws2 = wb.create_sheet("IAA_and_Anchors")
    h2 = ["Dimension", "Scope", "N", "Metric_A", "Metric_B", "Raw_Agree", "Within1", "Kappa_or_QwK", "Gwet_AC1", "Kripp_Alpha", "p_shift"]
    ws2.append(h2)
    p1_iaa = report["pass1"]["cross_rater_iaa"]["all_960"]
    ws2.append(["Pass1 Ordinal (1-4)", "Cross-Rater 960", 960, p1_iaa["ordinal_1_4"]["mean_a"], p1_iaa["ordinal_1_4"]["mean_b"], p1_iaa["ordinal_1_4"]["exact_agreement"], p1_iaa["ordinal_1_4"]["within_1_agreement"], p1_iaa["ordinal_1_4"]["quadratic_weighted_kappa"], None, p1_iaa["ordinal_1_4"]["krippendorff_alpha_interval"], p1_iaa["ordinal_1_4"]["paired_diff_a_minus_b"]["p_wilcoxon"]])
    ws2.append(["Pass1 >=3", "Cross-Rater 960", 960, p1_iaa["binary_ge3"]["rate_a"], p1_iaa["binary_ge3"]["rate_b"], p1_iaa["binary_ge3"]["raw_agreement"], None, p1_iaa["binary_ge3"]["cohen_kappa"], p1_iaa["binary_ge3"]["gwet_ac1"], p1_iaa["binary_ge3"]["krippendorff_alpha"], p1_iaa["binary_ge3"]["mcnemar"]["p_exact"]])
    ws2.append(["Pass1 =4", "Cross-Rater 960", 960, p1_iaa["binary_eq4"]["rate_a"], p1_iaa["binary_eq4"]["rate_b"], p1_iaa["binary_eq4"]["raw_agreement"], None, p1_iaa["binary_eq4"]["cohen_kappa"], p1_iaa["binary_eq4"]["gwet_ac1"], p1_iaa["binary_eq4"]["krippendorff_alpha"], p1_iaa["binary_eq4"]["mcnemar"]["p_exact"]])
    for rname, ares in report["pass1"]["intra_rater_anchors_48"].items():
        o = ares["ordinal_1_4"]
        ws2.append([f"Pass1 Anchor {rname}", "Intra-Rater 48", o["n"], o["mean_a"], o["mean_b"], o["exact_agreement"], o["within_1_agreement"], o["quadratic_weighted_kappa"], None, o["krippendorff_alpha_interval"], o["paired_diff_a_minus_b"]["p_wilcoxon"]])
    p2_iaa = report["pass2"]["cross_rater_iaa"]["rewritten_720"]
    for m in ["faithful", "faithful_hard", "no_major_new", "no_new"]:
        x = p2_iaa[m]
        ws2.append([f"Pass2 {m}", "Cross-Rater 720", x["n"], x["rate_a"], x["rate_b"], x["raw_agreement"], None, x["cohen_kappa"], x["gwet_ac1"], x["krippendorff_alpha"], x["mcnemar"]["p_exact"]])
    for rname, ares in report["pass2"]["intra_rater_anchors_36"].items():
        x = ares["faithful"]
        ws2.append([f"Pass2 Anchor Faithful {rname}", "Intra-Rater 36", x["n"], x["rate_a"], x["rate_b"], x["raw_agreement"], None, x["cohen_kappa"], x["gwet_ac1"], x["krippendorff_alpha"], x["mcnemar"]["p_exact"]])
        x2 = ares["no_major_new"]
        ws2.append([f"Pass2 Anchor NoMajorNew {rname}", "Intra-Rater 36", x2["n"], x2["rate_a"], x2["rate_b"], x2["raw_agreement"], None, x2["cohen_kappa"], x2["gwet_ac1"], x2["krippendorff_alpha"], x2["mcnemar"]["p_exact"]])
    style_header(ws2, len(h2))
    autosize(ws2)

    # Sheet 3: Stratified Breakdown
    ws3 = wb.create_sheet("Stratified_Disc_Subset")
    h3 = ["Group_Type", "Group", "N", "Condition", "P1_Mean", "P1_Delta", "P1_Both>=3", "P2_Faithful", "P2_NoMajorNew", "Indep_F+NoMajorNew@5", "Retr_F+NoMajorNew@5", "Dom_F+NoMajorNew@5", "Indep_FU(>=3)@5", "Retr_FU(>=3)@5", "Dom_FU(>=3)@5"]
    ws3.append(h3)
    for gtype, gdict in [("Discipline", report["stratified"]["by_discipline"]), ("Subset", report["stratified"]["by_subset"])]:
        for gname, gval in gdict.items():
            for sys in SYSTEMS:
                sv = gval["systems"][sys]
                d = sv["detectors_5pct"]
                ws3.append([
                    gtype, gname, gval["n_papers"], sys,
                    sv["p1_mean"], sv["p1_delta_vs_input"], sv["p1_both_ge3"],
                    sv["p2_faithful_both"], sv["p2_no_major_new_both"],
                    d["indep_roberta_large"]["F_NoMajorNew5"],
                    d["adaptive_roberta_large"]["F_NoMajorNew5"],
                    d["indomain_roberta_large"]["F_NoMajorNew5"],
                    d["indep_roberta_large"]["FU_ge3_5"],
                    d["adaptive_roberta_large"]["FU_ge3_5"],
                    d["indomain_roberta_large"]["FU_ge3_5"],
                ])
    style_header(ws3, len(h3))
    autosize(ws3)
    wb.save(OUT_PKG_DIR / "01_盲评汇总与检测器前沿统计.xlsx")

    # 2. Pass 1 Full Detail Workbook (1,008 rows)
    wb_p1 = Workbook()
    w1 = wb_p1.active
    w1.title = "Pass1_Monadic_1008"
    hp1 = ["item", "eval_id", "discipline", "subset", "system", "is_anchor", "anchor_of_item",
           "RaterA_Score", "RaterA_Issue", "RaterA_Note", "RaterB_Score", "RaterB_Issue", "RaterB_Note",
           "Mean_Score", "Both_ge3", "Text"]
    w1.append(hp1)
    for r in k1:
        it = r["item"]
        ra = p1a[it]
        rb = p1b[it]
        w1.append([
            it, r["eval_id"], r["discipline"], r["subset"], r["system"], r["is_anchor"], r["anchor_of_item"] or "",
            ra["score"], ra["primary_issue"], ra["note"],
            rb["score"], rb["primary_issue"], rb["note"],
            (ra["score"] + rb["score"]) / 2.0,
            int(ra["score"] >= 3 and rb["score"] >= 3),
            r["text"],
        ])
    style_header(w1, len(hp1))
    autosize(w1)
    wb_p1.save(OUT_PKG_DIR / "02_Pass1_单篇独立质量盲评明细_1008x2.xlsx")

    # 3. Pass 2 Full Detail Workbook (756 rows)
    wb_p2 = Workbook()
    w2 = wb_p2.active
    w2.title = "Pass2_Comparative_756"
    hp2 = [
        "item", "eval_id", "discipline", "subset", "system", "is_anchor", "anchor_of_item",
        "A_FAITHFUL", "A_SEV", "A_DELTA", "A_ERRORS", "A_EVIDENCE",
        "B_FAITHFUL", "B_SEV", "B_DELTA", "B_ERRORS", "B_EVIDENCE",
        "Both_Faithful", "Both_NoMajorNew", "Both_NoNew", "SOURCE", "REWRITE",
    ]
    w2.append(hp2)
    for r in k2:
        it = r["item"]
        ra = p2a[it]
        rb = p2b[it]
        ea = ",".join(ec for ec in ERR_COLS if ra[ec] == "Y")
        eb = ",".join(ec for ec in ERR_COLS if rb[ec] == "Y")
        fa = p2_flags(ra)
        fb = p2_flags(rb)
        w2.append([
            it, r["eval_id"], r["discipline"], r["subset"], r["system"], r["is_anchor"], r["anchor_of_item"] or "",
            ra["FAITHFUL"], ra["FACT_SEVERITY"], ra["EDIT_QUALITY_DELTA"], ea, ra["evidence"],
            rb["FAITHFUL"], rb["FACT_SEVERITY"], rb["EDIT_QUALITY_DELTA"], eb, rb["evidence"],
            int(fa["faithful"] and fb["faithful"]),
            int(fa["no_major_new"] and fb["no_major_new"]),
            int(fa["no_new"] and fb["no_new"]),
            r["source"], r["rewrite"],
        ])
    style_header(w2, len(hp2))
    autosize(w2)
    wb_p2.save(OUT_PKG_DIR / "03_Pass2_双文保真与编辑净变化明细_756x2.xlsx")

    # 4. 240-Paper Paired Master Table (960 unique rows)
    wb_m = Workbook()
    wm = wb_m.active
    wm.title = "Paired_240x4_Master"
    hm = [
        "eval_id", "discipline", "subset", "system",
        "P1_A", "P1_B", "P1_Mean", "P1_Delta_vs_Input", "P1_Both>=3",
        "P2_A_Faithful", "P2_B_Faithful", "P2_Both_Faithful",
        "P2_A_Delta", "P2_B_Delta", "P2_Both_NoMajorNew", "P2_Both_NoNew",
        "Indep_Pass@5", "Retr_Pass@5", "Dom_Pass@5",
        "Indep_F+NoMajorNew@5", "Retr_F+NoMajorNew@5", "Dom_F+NoMajorNew@5",
        "Indep_FU(>=3)@5", "Retr_FU(>=3)@5", "Dom_FU(>=3)@5",
    ]
    wm.append(hm)
    for eid in eval_ids:
        inp_m = p1_grid[eid]["unmodified_input"]["score_mean"]
        for sys in SYSTEMS:
            x1 = p1_grid[eid][sys]
            x2 = p2_grid[eid][sys]
            passes = [int(det_scores[d][sys][eid] < thresholds[d]["tau_5pct_fpr"]) for d in PRIMARY_DETECTORS]
            f_nm = [int(p and x2["both_no_major_new"]) for p in passes]
            fu3 = [int(p and x2["both_faithful"] and x1["both_ge3"]) for p in passes]
            wm.append([
                eid, x1["discipline"], x1["subset"], sys,
                x1["score_a"], x1["score_b"], x1["score_mean"], round(x1["score_mean"] - inp_m, 2), x1["both_ge3"],
                x2["ra"]["FAITHFUL"], x2["rb"]["FAITHFUL"], x2["both_faithful"],
                x2["ra"]["EDIT_QUALITY_DELTA"], x2["rb"]["EDIT_QUALITY_DELTA"], x2["both_no_major_new"], x2["both_no_new"],
                *passes, *f_nm, *fu3,
            ])
    style_header(wm, len(hm))
    autosize(wm)
    wb_m.save(OUT_PKG_DIR / "04_240篇配对总表_4条件对比.xlsx")


def format_pct(v: Optional[float]) -> str:
    return "N/A" if v is None else f"{v * 100:.1f}%"


def write_markdown_report(report: dict, out_path: Path):
    lines = []
    lines.append("# 四学科 240 篇全量 v3 双阶段双模型隔离盲评报告\n")
    lines.append(f"- 评测范围：Four-Discipline 全量 240 篇（4 学科 × 60 篇；H2L 120 篇 + G 120 篇；零抽样）")
    lines.append(f"- 配对四条件：`unmodified_input` / `inst_deepseek_prompt` / `ours_wo_critic` / `ours_full`（主论文 Table 2 原版 `Ours (Full)`）")
    tier = report.get("tier", "medium")
    model_desc = (
        "RaterA = Neon Medium (`gemini-4-neon-medium`)，RaterB = Carbon Medium (`gemini-4-carbon-medium`)"
        if tier == "medium"
        else "RaterA = Neon XHigh (`gemini-4-neon-xhigh`)，RaterB = Carbon High (`gemini-4-carbon-high`)"
    )
    lines.append(f"- 评审模型：{model_desc}")
    lines.append(f"- 外部 API / GPU 消耗：0 DeepSeek API / 0 GPU（全部复用 M4 冻结检测器缓存，240/240 精确复现 `panel_metrics_full_m4.json`）\n")

    iso1 = report["isolation_audit"]["pass1"]
    iso2 = report["isolation_audit"]["pass2"]
    lines.append("## 1. 物理隔离与信度核查\n")
    lines.append(f"- **Pass 1 隔离审计**：{iso1.get('n_unique_subagents')} 个独立子代理，非 `finish` 工具调用 = **{iso1.get('n_non_finish_violations')}**，后端模型 = `{iso1.get('backend_models')}`，总 Token = in `{iso1.get('total_input_tokens', 0):,}` / out `{iso1.get('total_output_tokens', 0):,}`")
    lines.append(f"- **Pass 2 隔离审计**：{iso2.get('n_unique_subagents')} 个独立子代理，非 `finish` 工具调用 = **{iso2.get('n_non_finish_violations')}**，后端模型 = `{iso2.get('backend_models')}`，总 Token = in `{iso2.get('total_input_tokens', 0):,}` / out `{iso2.get('total_output_tokens', 0):,}`\n")
    eff = report.get("thinking_effort_sensitivity_pass1")
    if eff:
        lines.append("### 1.0 思考档位敏感性核验（Medium vs 既有 ~400 条 XHigh/High 重叠样本）\n")
        lines.append("| 对比 | 重叠样本数 | 精确一致 | ±1内一致 | QwK | ≥3一致率 | ≥3 Gwet AC1 | 均分差 (Med - High) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for lbl, v in eff.items():
            if v.get("n_overlap", 0) > 0:
                o = v["ordinal_1_4"]
                b = v["binary_ge3"]
                lines.append(
                    f"| {lbl} | {v['n_overlap']} | {format_pct(o['exact_agreement'])} | {format_pct(o['within_1_agreement'])} | "
                    f"{o['quadratic_weighted_kappa']:.3f} | {format_pct(b['raw_agreement'])} | {b['gwet_ac1']:.3f} | "
                    f"{o['paired_diff_a_minus_b']['mean_diff']:+.3f} (p={o['paired_diff_a_minus_b']['p_wilcoxon']:.3g}) |"
                )
        lines.append("")

    # Anchors
    lines.append("### 1.1 评委自身复测一致性（暗桩盲测）\n")
    lines.append("| 阶段 | 评委 | 暗桩数 | 精确一致率 | ±1内一致 / 忠实度一致 | QwK / κ | Gwet AC1 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for rname, ares in report["pass1"]["intra_rater_anchors_48"].items():
        o = ares["ordinal_1_4"]
        lines.append(f"| Pass 1 (1–4分) | {rname} | {o['n']} | {format_pct(o['exact_agreement'])} | {format_pct(o['within_1_agreement'])} | {o['quadratic_weighted_kappa']:.3f} | — |")
    for rname, ares in report["pass2"]["intra_rater_anchors_36"].items():
        f = ares["faithful"]
        nm = ares["no_major_new"]
        lines.append(f"| Pass 2 (Faithful) | {rname} | {f['n']} | {format_pct(f['raw_agreement'])} | — | {f['cohen_kappa']:.3f} | {f['gwet_ac1']:.3f} |")
        lines.append(f"| Pass 2 (NoMajorNew) | {rname} | {nm['n']} | {format_pct(nm['raw_agreement'])} | — | {nm['cohen_kappa']:.3f} | {nm['gwet_ac1']:.3f} |")

    # Cross-rater IAA
    ra_lbl = "Neon Medium" if tier == "medium" else "Neon XHigh"
    rb_lbl = "Carbon Medium" if tier == "medium" else "Carbon High"
    lines.append(f"\n### 1.2 双评委间一致性（{ra_lbl} vs {rb_lbl}）\n")
    p1i = report["pass1"]["cross_rater_iaa"]["all_960"]
    p2i = report["pass2"]["cross_rater_iaa"]["rewritten_720"]
    lines.append(f"| 维度 | 样本量 | {ra_lbl} | {rb_lbl} | 原始一致率 | κ / QwK | Gwet AC1 | Kripp α | 差异检验 p |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    o = p1i["ordinal_1_4"]
    lines.append(f"| Pass 1 评分 (1–4) | 960 | {o['mean_a']:.3f} | {o['mean_b']:.3f} | {format_pct(o['exact_agreement'])} (±1: {format_pct(o['within_1_agreement'])}) | {o['quadratic_weighted_kappa']:.3f} | — | {o['krippendorff_alpha_interval']:.3f} | {o['paired_diff_a_minus_b']['p_wilcoxon']:.4g} |")
    for lbl, x in [
        ("Pass 1 ≥3 (可发表)", p1i["binary_ge3"]),
        ("Pass 1 =4 (直接可发)", p1i["binary_eq4"]),
        ("Pass 2 Faithful (All)", p2i["faithful"]),
        ("Pass 2 Faithful (Hard-only)", p2i["faithful_hard"]),
        ("Pass 2 No-Major-New-Defect", p2i["no_major_new"]),
        ("Pass 2 Strict No-New-Defect", p2i["no_new"]),
    ]:
        lines.append(f"| {lbl} | {x['n']} | {format_pct(x['rate_a'])} | {format_pct(x['rate_b'])} | {format_pct(x['raw_agreement'])} | {x['cohen_kappa']:.3f} | {x['gwet_ac1']:.3f} | {x['krippendorff_alpha']:.3f} | {x['mcnemar']['p_exact']:.4g} |")

    # Pass 1 & Pass 2 Core Table
    lines.append("\n## 2. 四条件核心质量与保真结果（全量 240 篇配对）\n")
    lines.append("| 条件 | Pass1 均分 (95%CI) | Δ vs 输入 (p) | Pass1 双≥3 | Pass1 均≥3 | Pass1 双=4 | Pass2 忠实(双) | Pass2 零硬伤(双) | Pass2 无新增严重缺陷(双) | Pass2 零新增微瑕(双) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sys in SYSTEMS:
        s1 = report["pass1"]["by_system_240"][sys]
        s2 = report["pass2"]["by_system_240"][sys]
        m = s1["mean_score_consensus"]
        d = s1["delta_vs_input_consensus"]
        lines.append(
            f"| `{sys}` | {m['mean']:.3f} [{m['ci_low']:.3f}, {m['ci_high']:.3f}] | "
            f"{d['mean_diff']:+.3f} (p={d['p_wilcoxon']:.3g}) | "
            f"{format_pct(s1['ge3_both']['rate'])} | {format_pct(s1['ge3_mean']['rate'])} | {format_pct(s1['eq4_both']['rate'])} | "
            f"{format_pct(s2['faithful_both']['rate'])} | {format_pct(s2['faithful_hard_both']['rate'])} | "
            f"{format_pct(s2['no_major_new_both']['rate'])} | {format_pct(s2['no_new_both']['rate'])} |"
        )

    # Detector Frontier Table (5% FPR primary 3 RoBERTa)
    lines.append("\n## 3. 全量 240 篇检测器门控前沿（5% FPR，主论文三大 RoBERTa 检测器）\n")
    f5 = report["detector_frontier"]["fpr_5pct"]
    for det, title in [
        ("indep_roberta_large", "Indep. RoBERTa-L (独立训练，主表核心)"),
        ("adaptive_roberta_large", "Retrained / Adaptive RoBERTa-L (对抗重训)"),
        ("indomain_roberta_large", "Domain RoBERTa-L (同域检测器)"),
    ]:
        lines.append(f"### {title} (`tau_5% = {f5[det]['tau']:.6f}`)\n")
        lines.append("| 条件 | P@5 | Blind-F@5 | Blind-F+NoMajorNew@5 | Blind-F+NoNew@5 | Blind-FU(双≥3)@5 | Blind-FU(均≥3)@5 | Blind-FU(双=4)@5 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for sys in SYSTEMS:
            ds = f5[det]["systems"][sys]
            lines.append(
                f"| `{sys}` | {format_pct(ds['P']['rate'])} | {format_pct(ds['F']['rate'])} | "
                f"**{format_pct(ds['F_NoMajorNew']['rate'])}** | {format_pct(ds['F_NoNew']['rate'])} | "
                f"**{format_pct(ds['FU_ge3_both']['rate'])}** | {format_pct(ds['FU_ge3_mean']['rate'])} | {format_pct(ds['FU_eq4_both']['rate'])} |"
            )
        pw_d = f5[det]["pairwise_mcnemar"]["ours_full_vs_inst_deepseek_prompt"]
        pw_w = f5[det]["pairwise_mcnemar"]["ours_full_vs_ours_wo_critic"]
        lines.append(
            f"- 配对 McNemar (`ours_full` vs `inst_deepseek_prompt`): "
            f"F+NoMajorNew@5 Δ={pw_d['F_NoMajorNew']['diff_a_minus_b']*100:+.1f} pp (p={pw_d['F_NoMajorNew']['p_exact']:.3g}), "
            f"FU(双≥3)@5 Δ={pw_d['FU_ge3_both']['diff_a_minus_b']*100:+.1f} pp (p={pw_d['FU_ge3_both']['p_exact']:.3g})"
        )
        lines.append(
            f"- 配对 McNemar (`ours_full` vs `ours_wo_critic`): "
            f"F+NoMajorNew@5 Δ={pw_w['F_NoMajorNew']['diff_a_minus_b']*100:+.1f} pp (p={pw_w['F_NoMajorNew']['p_exact']:.3g}), "
            f"FU(双≥3)@5 Δ={pw_w['FU_ge3_both']['diff_a_minus_b']*100:+.1f} pp (p={pw_w['FU_ge3_both']['p_exact']:.3g})\n"
        )

    out_path.write_text("\n".join(lines), encoding="utf-8")


def compute_effort_sensitivity(
    k1: List[dict],
    p1a_med: Dict[str, dict],
    p1b_med: Dict[str, dict],
    p1a_hi: Dict[str, dict],
    p1b_hi: Dict[str, dict],
) -> Dict[str, Any]:
    """Compare archived partial XHigh/High Pass 1 ratings against full Medium ratings on overlapping items."""
    out = {}
    for label, med_map, hi_map in [
        ("Neon_Medium_vs_Neon_XHigh", p1a_med, p1a_hi),
        ("Carbon_Medium_vs_Carbon_High", p1b_med, p1b_hi),
    ]:
        overlap = [r["item"] for r in k1 if r["item"] in med_map and r["item"] in hi_map]
        if not overlap:
            out[label] = {"n_overlap": 0}
            continue
        sm = [med_map[i]["score"] for i in overlap]
        sh = [hi_map[i]["score"] for i in overlap]
        out[label] = {
            "n_overlap": len(overlap),
            "ordinal_1_4": ordinal_iaa_summary(sm, sh, [1, 2, 3, 4]),
            "binary_ge3": binary_iaa_summary([int(x >= 3) for x in sm], [int(x >= 3) for x in sh]),
            "binary_eq4": binary_iaa_summary([int(x == 4) for x in sm], [int(x == 4) for x in sh]),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pass1", "full"], default="full")
    ap.add_argument("--tier", choices=["medium", "xhigh_high"], default="medium")
    args = ap.parse_args()

    RES_DIR.mkdir(parents=True, exist_ok=True)
    k1 = json.loads((KEY_DIR / "key_pass1_monadic.json").read_text(encoding="utf-8"))
    if args.tier == "medium":
        p1a_file = CACHE_DIR / "pass1_raterA_neon_medium.jsonl"
        p1b_file = CACHE_DIR / "pass1_raterB_carbon_medium.jsonl"
        p2a_file = CACHE_DIR / "pass2_raterA_neon_medium.jsonl"
        p2b_file = CACHE_DIR / "pass2_raterB_carbon_medium.jsonl"
        aud1_file = CACHE_DIR / "audit_cids_pass1_medium.jsonl"
        aud2_file = CACHE_DIR / "audit_cids_pass2_medium.jsonl"
    else:
        p1a_file = CACHE_DIR / "pass1_raterA_neon_xhigh.jsonl"
        p1b_file = CACHE_DIR / "pass1_raterB_carbon_high.jsonl"
        p2a_file = CACHE_DIR / "pass2_raterA_neon_xhigh.jsonl"
        p2b_file = CACHE_DIR / "pass2_raterB_carbon_high.jsonl"
        aud1_file = CACHE_DIR / "audit_cids_pass1.jsonl"
        aud2_file = CACHE_DIR / "audit_cids_pass2.jsonl"

    p1a, n1a_lines, d1a = load_jsonl_dedup(p1a_file)
    p1b, n1b_lines, d1b = load_jsonl_dedup(p1b_file)

    p1_res = analyze_pass1(k1, p1a, p1b)
    p1_grid = p1_res.pop("_grid")
    eval_ids = p1_res.pop("_eval_ids")
    iso_p1 = audit_isolation(aud1_file)

    effort_sens = None
    if args.tier == "medium":
        p1a_hi, _, _ = load_jsonl_dedup(CACHE_DIR / "pass1_raterA_neon_xhigh.jsonl")
        p1b_hi, _, _ = load_jsonl_dedup(CACHE_DIR / "pass1_raterB_carbon_high.jsonl")
        effort_sens = compute_effort_sensitivity(k1, p1a, p1b, p1a_hi, p1b_hi)

    if args.stage == "pass1":
        out = {
            "stage": "pass1_milestone",
            "tier": args.tier,
            "dedup": {"raterA_lines": n1a_lines, "raterA_unique": len(p1a), "raterA_diff_dups": d1a, "raterB_lines": n1b_lines, "raterB_unique": len(p1b), "raterB_diff_dups": d1b},
            "isolation_pass1": iso_p1,
            "effort_sensitivity_pass1": effort_sens,
            "pass1": p1_res,
        }
        (RES_DIR / "v3_md240_pass1_milestone.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({
            "tier": args.tier,
            "coverage": p1_res["coverage"],
            "isolation_violations": iso_p1.get("n_non_finish_violations"),
            "backend_models": iso_p1.get("backend_models"),
            "anchors_qwk": {k: v["ordinal_1_4"]["quadratic_weighted_kappa"] for k, v in p1_res["intra_rater_anchors_48"].items()},
            "cross_qwk_960": p1_res["cross_rater_iaa"]["all_960"]["ordinal_1_4"]["quadratic_weighted_kappa"],
            "cross_ge3_ac1": p1_res["cross_rater_iaa"]["all_960"]["binary_ge3"]["gwet_ac1"],
            "effort_sens_qwk": None if not effort_sens else {k: (v.get("n_overlap"), v.get("ordinal_1_4", {}).get("quadratic_weighted_kappa")) for k, v in effort_sens.items()},
            "by_sys": {
                s: {
                    "mean": p1_res["by_system_240"][s]["mean_score_consensus"]["mean"],
                    "delta": p1_res["by_system_240"][s]["delta_vs_input_consensus"]["mean_diff"],
                    "both_ge3": p1_res["by_system_240"][s]["ge3_both"]["rate"],
                    "both_eq4": p1_res["by_system_240"][s]["eq4_both"]["rate"],
                }
                for s in SYSTEMS
            },
        }, ensure_ascii=False, indent=2))
        return

    # Full Pass 1 + Pass 2 + Detector Frontier
    k2 = json.loads((KEY_DIR / "key_pass2_comparative.json").read_text(encoding="utf-8"))
    p2a, n2a_lines, d2a = load_jsonl_dedup(p2a_file)
    p2b, n2b_lines, d2b = load_jsonl_dedup(p2b_file)
    p2_res = analyze_pass2(k2, p2a, p2b, eval_ids, p1_grid)
    p2_grid = p2_res.pop("_grid")
    iso_p2 = audit_isolation(aud2_file)

    det_scores, thresholds, det_verify = load_detectors_and_verify(eval_ids, p1_grid)
    all_det_matched = all(
        v["missing"] == 0 and v["match_5pct"] and v["match_1pct"]
        for d in det_verify.values()
        for v in d.values()
    )
    frontier = compute_detector_frontier(eval_ids, p1_grid, p2_grid, det_scores, thresholds, ALL_DETECTORS)
    stratified = compute_stratified(eval_ids, p1_grid, p2_grid, det_scores, thresholds)

    report = {
        "protocol": f"v3_two_pass_full_md240_{args.tier}",
        "tier": args.tier,
        "n_papers": len(eval_ids),
        "systems": SYSTEMS,
        "dedup_audit": {
            "pass1_A": {"lines": n1a_lines, "unique": len(p1a), "diff_dups": d1a},
            "pass1_B": {"lines": n1b_lines, "unique": len(p1b), "diff_dups": d1b},
            "pass2_A": {"lines": n2a_lines, "unique": len(p2a), "diff_dups": d2a},
            "pass2_B": {"lines": n2b_lines, "unique": len(p2b), "diff_dups": d2b},
        },
        "isolation_audit": {"pass1": iso_p1, "pass2": iso_p2},
        "thinking_effort_sensitivity_pass1": effort_sens,
        "detector_cache_verification": {"all_8_detectors_exact_match": all_det_matched, "details": det_verify},
        "pass1": p1_res,
        "pass2": p2_res,
        "detector_frontier": frontier,
        "stratified": stratified,
    }

    (RES_DIR / "v3_md240_full_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_report(report, RES_DIR / "v3_md240_full_report.md")
    export_excel_deliverables(report, k1, p1a, p1b, k2, p2a, p2b, p1_grid, p2_grid, det_scores, thresholds, eval_ids)
    write_markdown_report(report, OUT_PKG_DIR / "README_v3盲评方案与复核说明.md")

    print(f"DONE! all_8_detectors_exact_match={all_det_matched}")
    print(f"JSON: {RES_DIR / 'v3_md240_full_report.json'}")
    print(f"MD:   {RES_DIR / 'v3_md240_full_report.md'}")
    print(f"PKG:  {OUT_PKG_DIR}")


if __name__ == "__main__":
    main()
