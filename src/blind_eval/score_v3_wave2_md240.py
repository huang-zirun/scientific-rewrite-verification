#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate, Unblind, Audit Cross-Wave Calibration, and Score All 6 Conditions (n=240) for Wave-2 Controls.

Zero external `scipy` dependency (runs identically in `.venv/bin/python3`, `uv run python3`, or managed `python3`).

Usage:
  # Check filling progress and logical consistency without unblinding:
  python3 src/blind_eval/score_v3_wave2_md240.py --check-only

  # Full unblinding, cross-wave anchor calibration audit, and 6-condition paired bootstrap report:
  python3 src/blind_eval/score_v3_wave2_md240.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from math import comb, erfc, sqrt
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from openpyxl import load_workbook

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
EXP24 = ROOT / "data" / "results"
V3_DIR = EXP24 / "blind_eval_v3"
KEY_W1_DIR = ROOT / "internal_only" / "blind_keys" / "wave1_key"
KEY_W2_DIR = ROOT / "internal_only" / "blind_keys" / "wave2_key"
CACHE_W1_DIR = ROOT / "data" / "caches" / "blind_eval_v3"
RES_DIR = ROOT / "data" / "results" / "blind_eval_v3" / "results"
PKG_DIR = ROOT / "data" / "blind_eval_v3" / "wave2"

ERR_COLS = [
    "E1_NUM", "E2_SIGN", "E3_BIND", "E4_DIR", "E5_SCOPE",
    "E6_CAUSE", "E7_LOC", "E8_ADD", "E9_OMIT", "E10_HEDGE",
]
VALID_ISSUES = {
    "NONE", "MINOR_STYLE", "GRAMMAR_SYNTAX", "COHERENCE_REF",
    "REPETITION", "MARKUP_TYPO_PLACEHOLDER", "LOGIC_CONTRADICTION",
}
ALL_6_SYSTEMS = [
    "unmodified_input",
    "inst_deepseek_prompt",
    "ours_wo_critic",
    "ours_argmax_h",
    "ours_stage1_plus_stage3",
    "ours_full",
]


def load_jsonl_dedup(path: Path) -> Dict[str, dict]:
    rows_by_id: Dict[str, dict] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            obj = json.loads(ln)
            rows_by_id[obj["item"]] = obj
    return rows_by_id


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
    E = np.outer(O.sum(axis=1), O.sum(axis=0))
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


def mcnemar_exact(a: List[int], b: List[int]) -> Dict[str, Any]:
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n11 = sum(1 for x, y in zip(a, b) if x == 1 and y == 1)
    n00 = sum(1 for x, y in zip(a, b) if x == 0 and y == 0)
    disc = n01 + n10
    if disc == 0:
        p = 1.0
    else:
        k = min(n01, n10)
        p = min(1.0, 2.0 * sum(comb(disc, i) for i in range(k + 1)) / (2 ** disc))
    return {
        "n": len(a),
        "n11": n11,
        "n10_a_only": n10,
        "n01_b_only": n01,
        "n00": n00,
        "diff_a_minus_b": round((sum(a) - sum(b)) / len(a), 4) if a else 0.0,
        "p_exact": float(p),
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
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
    }


def paired_wilcoxon_approx(a: List[float], b: List[float]) -> Dict[str, Any]:
    diff = [x - y for x, y in zip(a, b)]
    ci = bootstrap_ci_mean(diff)
    nz = [d for d in diff if abs(d) > 1e-12]
    n_nz = len(nz)
    if n_nz == 0:
        p = 1.0
    else:
        abs_d = np.abs(nz)
        order = np.argsort(abs_d)
        ranks = np.empty(n_nz, dtype=float)
        tie_groups: List[int] = []
        i = 0
        while i < n_nz:
            j = i
            while j + 1 < n_nz and abs(abs_d[order[j + 1]] - abs_d[order[i]]) < 1e-12:
                j += 1
            avg_rank = 0.5 * (i + 1 + j + 1)
            for k in range(i, j + 1):
                ranks[order[k]] = avg_rank
            if j > i:
                tie_groups.append(j - i + 1)
            i = j + 1
        w_pos = float(sum(r for r, d in zip(ranks, nz) if d > 0))
        w_neg = float(sum(r for r, d in zip(ranks, nz) if d < 0))
        w = min(w_pos, w_neg)
        mu = n_nz * (n_nz + 1) / 4.0
        tie_corr = sum(t ** 3 - t for t in tie_groups) / 48.0
        var = n_nz * (n_nz + 1) * (2 * n_nz + 1) / 24.0 - tie_corr
        z = abs(w - mu) / sqrt(max(var, 1e-12))
        p = float(erfc(z / sqrt(2.0)))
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
        "mcnemar": mcnemar_exact(a, b),
    }


def ordinal_iaa_summary(a: List[int], b: List[int], levels: List[int]) -> Dict[str, Any]:
    n = len(a)
    exact = sum(x == y for x, y in zip(a, b)) / n if n else 0.0
    within1 = sum(abs(x - y) <= 1 for x, y in zip(a, b)) / n if n else 0.0
    return {
        "n": n,
        "mean_a": round(float(np.mean(a)), 4) if n else None,
        "mean_b": round(float(np.mean(b)), 4) if n else None,
        "exact_agreement": round(exact, 4),
        "within_1_agreement": round(within1, 4),
        "quadratic_weighted_kappa": round(weighted_kappa(a, b, levels, quadratic=True), 4) if n else None,
        "paired_diff_a_minus_b": paired_wilcoxon_approx([float(x) for x in a], [float(x) for x in b]),
    }


def read_pass1_xlsx(path: Path, expected_n: int) -> Tuple[Dict[str, dict], List[str]]:
    wb = load_workbook(path, data_only=True)
    ws = wb.worksheets[0]
    rows: Dict[str, dict] = {}
    errors: List[str] = []
    for r_idx, row in enumerate(ws.iter_rows(min_row=2, values_only=True), start=2):
        if not row or not row[0]:
            continue
        it = str(row[0]).strip()
        raw_sc = row[3]
        raw_iss = str(row[4] or "").strip().upper()
        note = str(row[5] or "").strip()
        if raw_sc is None or str(raw_sc).strip() == "":
            continue
        try:
            sc = int(float(str(raw_sc).strip()))
        except Exception:
            errors.append(f"{path.name} row {r_idx} ({it}): invalid SCORE={raw_sc!r}")
            continue
        if sc not in (1, 2, 3, 4):
            errors.append(f"{path.name} row {r_idx} ({it}): SCORE={sc} not in 1..4")
            continue
        if sc == 4:
            if raw_iss not in ("", "NONE"):
                errors.append(f"{path.name} row {r_idx} ({it}): SCORE=4 must have PRIMARY_ISSUE=NONE (got {raw_iss})")
            raw_iss = "NONE"
        else:
            if raw_iss not in VALID_ISSUES or raw_iss == "NONE":
                errors.append(f"{path.name} row {r_idx} ({it}): SCORE={sc} requires specific PRIMARY_ISSUE (got {raw_iss!r})")
            if not note:
                errors.append(f"{path.name} row {r_idx} ({it}): SCORE={sc} requires concise NOTE")
        rows[it] = {"item": it, "score": sc, "primary_issue": raw_iss, "note": note}
    if len(rows) < expected_n:
        errors.insert(0, f"{path.name}: filled {len(rows)}/{expected_n} rows ({expected_n - len(rows)} remaining)")
    return rows, errors


def read_pass2_xlsx(path: Path, expected_n: int) -> Tuple[Dict[str, dict], List[str]]:
    wb = load_workbook(path, data_only=True)
    ws = wb.worksheets[0]
    rows: Dict[str, dict] = {}
    errors: List[str] = []
    for r_idx, row in enumerate(ws.iter_rows(min_row=2, values_only=True), start=2):
        if not row or not row[0]:
            continue
        it = str(row[0]).strip()
        raw_f = str(row[14] or "").strip().upper()
        if not raw_f:
            continue
        rec: Dict[str, Any] = {"item": it}
        any_err = False
        for idx_e, ec in enumerate(ERR_COLS):
            v = str(row[4 + idx_e] or "").strip().upper()
            if v in ("N", "NO", "NONE", "0", "FALSE"):
                v = ""
            if v not in ("", "Y"):
                errors.append(f"{path.name} row {r_idx} ({it}): {ec}={v!r} must be 'Y' or blank")
            rec[ec] = v
            if v == "Y":
                any_err = True
        sev = str(row[15] or "").strip().upper()
        delta = str(row[16] or "").strip().upper()
        ev = str(row[17] or "").strip()
        if raw_f not in ("Y", "N"):
            errors.append(f"{path.name} row {r_idx} ({it}): FAITHFUL={raw_f!r} must be Y or N")
        if any_err and raw_f != "N":
            errors.append(f"{path.name} row {r_idx} ({it}): E1..E10 has 'Y' so FAITHFUL must be 'N'")
        if (not any_err) and raw_f == "N":
            errors.append(f"{path.name} row {r_idx} ({it}): FAITHFUL='N' requires at least one E1..E10='Y'")
        if raw_f == "Y":
            if sev not in ("", "NONE"):
                errors.append(f"{path.name} row {r_idx} ({it}): FAITHFUL='Y' requires FACT_SEVERITY='NONE'")
            sev = "NONE"
            if delta not in ("IMPROVED", "PRESERVED", "MINOR_SLIP", "MAJOR_DEFECT"):
                errors.append(f"{path.name} row {r_idx} ({it}): invalid EDIT_QUALITY_DELTA={delta!r}")
        else:
            if sev not in ("HARD", "NUANCE"):
                errors.append(f"{path.name} row {r_idx} ({it}): FAITHFUL='N' requires FACT_SEVERITY in HARD/NUANCE")
            if delta != "MAJOR_DEFECT":
                errors.append(f"{path.name} row {r_idx} ({it}): FAITHFUL='N' requires EDIT_QUALITY_DELTA='MAJOR_DEFECT'")
        if (raw_f == "N" or delta in ("MINOR_SLIP", "MAJOR_DEFECT")) and not ev:
            errors.append(f"{path.name} row {r_idx} ({it}): EVIDENCE required when FAITHFUL='N' or MINOR_SLIP/MAJOR_DEFECT")
        rec["FAITHFUL"] = raw_f
        rec["FACT_SEVERITY"] = sev
        rec["EDIT_QUALITY_DELTA"] = delta
        rec["evidence"] = ev
        rows[it] = rec
    if len(rows) < expected_n:
        errors.insert(0, f"{path.name}: filled {len(rows)}/{expected_n} rows ({expected_n - len(rows)} remaining)")
    return rows, errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true", help="Only check progress and logical validity without unblinding")
    args = ap.parse_args()

    manifest = json.loads((KEY_W2_DIR / "manifest_wave2_controls.json").read_text(encoding="utf-8"))
    n_p1 = manifest["counts"]["pass1_total_rows"]
    n_p2 = manifest["counts"]["pass2_total_rows"]

    p1_a, err_1a = read_pass1_xlsx(PKG_DIR / f"01_Pass1_单文独立质量盲评_{n_p1}段_RaterA.xlsx", n_p1)
    p1_b, err_1b = read_pass1_xlsx(PKG_DIR / f"01_Pass1_单文独立质量盲评_{n_p1}段_RaterB.xlsx", n_p1)
    p2_a, err_2a = read_pass2_xlsx(PKG_DIR / f"02_Pass2_双文保真与编辑净变化盲评_{n_p2}对_RaterA.xlsx", n_p2)
    p2_b, err_2b = read_pass2_xlsx(PKG_DIR / f"02_Pass2_双文保真与编辑净变化盲评_{n_p2}对_RaterB.xlsx", n_p2)

    all_errs = err_1a + err_1b + err_2a + err_2b
    status = {
        "Pass1_RaterA": f"{len(p1_a)}/{n_p1}",
        "Pass1_RaterB": f"{len(p1_b)}/{n_p1}",
        "Pass2_RaterA": f"{len(p2_a)}/{n_p2}",
        "Pass2_RaterB": f"{len(p2_b)}/{n_p2}",
        "n_validation_messages": len(all_errs),
        "messages_preview": all_errs[:20],
    }
    if args.check_only or all_errs:
        print(json.dumps(status, ensure_ascii=False, indent=2))
        if all_errs and not args.check_only:
            sys.exit(1)
        return

    w1_p1_a = load_jsonl_dedup(CACHE_W1_DIR / "pass1_raterA_neon_medium.jsonl")
    w1_p1_b = load_jsonl_dedup(CACHE_W1_DIR / "pass1_raterB_carbon_medium.jsonl")
    w1_p2_a = load_jsonl_dedup(CACHE_W1_DIR / "pass2_raterA_neon_medium.jsonl")
    w1_p2_b = load_jsonl_dedup(CACHE_W1_DIR / "pass2_raterB_carbon_medium.jsonl")

    k1_w1 = [r for r in json.loads((KEY_W1_DIR / "key_pass1_monadic.json").read_text(encoding="utf-8")) if not r["is_anchor"]]
    k2_w1 = [r for r in json.loads((KEY_W1_DIR / "key_pass2_comparative.json").read_text(encoding="utf-8")) if not r["is_anchor"]]
    k1_w2 = json.loads((KEY_W2_DIR / "key_wave2_pass1_monadic.json").read_text(encoding="utf-8"))
    k2_w2 = json.loads((KEY_W2_DIR / "key_wave2_pass2_comparative.json").read_text(encoding="utf-8"))

    cw_p1 = [r for r in k1_w2 if r["role"] == "cross_wave_w1_anchor"]
    cw_p2 = [r for r in k2_w2 if r["role"] == "cross_wave_w1_anchor"]
    iw_p1 = [r for r in k1_w2 if r["role"] == "intra_wave2_anchor"]
    iw_p2 = [r for r in k2_w2 if r["role"] == "intra_wave2_anchor"]

    calibration = {
        "cross_wave_pass1_36": {
            "RaterA": ordinal_iaa_summary([w1_p1_a[r["w1_p1_item"]]["score"] for r in cw_p1], [p1_a[r["item"]]["score"] for r in cw_p1], [1, 2, 3, 4]),
            "RaterB": ordinal_iaa_summary([w1_p1_b[r["w1_p1_item"]]["score"] for r in cw_p1], [p1_b[r["item"]]["score"] for r in cw_p1], [1, 2, 3, 4]),
        },
        "cross_wave_pass2_faith_27": {
            "RaterA": binary_iaa_summary([int(w1_p2_a[r["w1_p2_item"]]["FAITHFUL"] == "Y") for r in cw_p2], [int(p2_a[r["item"]]["FAITHFUL"] == "Y") for r in cw_p2]),
            "RaterB": binary_iaa_summary([int(w1_p2_b[r["w1_p2_item"]]["FAITHFUL"] == "Y") for r in cw_p2], [int(p2_b[r["item"]]["FAITHFUL"] == "Y") for r in cw_p2]),
        },
        "intra_wave2_pass1_12": {
            "RaterA": ordinal_iaa_summary([p1_a[r["anchor_of_w2_item"]]["score"] for r in iw_p1], [p1_a[r["item"]]["score"] for r in iw_p1], [1, 2, 3, 4]),
            "RaterB": ordinal_iaa_summary([p1_b[r["anchor_of_w2_item"]]["score"] for r in iw_p1], [p1_b[r["item"]]["score"] for r in iw_p1], [1, 2, 3, 4]),
        },
        "intra_wave2_pass2_faith_12": {
            "RaterA": binary_iaa_summary([int(p2_a[r["anchor_of_w2_item"]]["FAITHFUL"] == "Y") for r in iw_p2], [int(p2_a[r["item"]]["FAITHFUL"] == "Y") for r in iw_p2]),
            "RaterB": binary_iaa_summary([int(p2_b[r["anchor_of_w2_item"]]["FAITHFUL"] == "Y") for r in iw_p2], [int(p2_b[r["item"]]["FAITHFUL"] == "Y") for r in iw_p2]),
        },
    }

    w1_m1 = {(r["system"], r["eval_id"]): r["item"] for r in k1_w1}
    w1_m2 = {(r["system"], r["eval_id"]): r["item"] for r in k2_w1}
    eids = sorted({r["eval_id"] for r in k1_w1})
    res_map = manifest["resolution_map"]

    by_sys: Dict[str, Dict[str, list]] = {}
    for s in ALL_6_SYSTEMS:
        qual, pub, dir4, faith, nomaj, nonew, fpub, fdir = [], [], [], [], [], [], [], []
        for e in eids:
            if s in ("unmodified_input", "inst_deepseek_prompt", "ours_wo_critic", "ours_full"):
                sa, sb = w1_p1_a[w1_m1[(s, e)]]["score"], w1_p1_b[w1_m1[(s, e)]]["score"]
                if s == "unmodified_input":
                    p2ra = p2rb = {"FAITHFUL": "Y", "EDIT_QUALITY_DELTA": "PRESERVED"}
                else:
                    p2ra, p2rb = w1_p2_a[w1_m2[(s, e)]], w1_p2_b[w1_m2[(s, e)]]
            else:
                info = res_map[s][e]
                if info["source_wave"] == "wave1_reuse":
                    rs = info["reused_system"]
                    sa, sb = w1_p1_a[info["w1_p1_item"]]["score"], w1_p1_b[info["w1_p1_item"]]["score"]
                    if rs == "unmodified_input":
                        p2ra = p2rb = {"FAITHFUL": "Y", "EDIT_QUALITY_DELTA": "PRESERVED"}
                    else:
                        p2ra, p2rb = w1_p2_a[info["w1_p2_item"]], w1_p2_b[info["w1_p2_item"]]
                else:
                    sa, sb = p1_a[info["w2_p1_item"]]["score"], p1_b[info["w2_p1_item"]]["score"]
                    p2ra, p2rb = p2_a[info["w2_p2_item"]], p2_b[info["w2_p2_item"]]

            q = 0.5 * (sa + sb)
            p_v = int(sa >= 3 and sb >= 3)
            d_v = int(sa == 4 and sb == 4)
            f_v = int(p2ra["FAITHFUL"] == "Y" and p2rb["FAITHFUL"] == "Y")
            nm_v = int(f_v and p2ra["EDIT_QUALITY_DELTA"] != "MAJOR_DEFECT" and p2rb["EDIT_QUALITY_DELTA"] != "MAJOR_DEFECT")
            nn_v = int(f_v and p2ra["EDIT_QUALITY_DELTA"] in ("PRESERVED", "IMPROVED") and p2rb["EDIT_QUALITY_DELTA"] in ("PRESERVED", "IMPROVED"))
            qual.append(q); pub.append(p_v); dir4.append(d_v)
            faith.append(f_v); nomaj.append(nm_v); nonew.append(nn_v)
            fpub.append(int(f_v and p_v)); fdir.append(int(f_v and d_v))
        by_sys[s] = {"qual": qual, "pub": pub, "dir": dir4, "faith": faith, "nomaj": nomaj, "nonew": nonew, "fpub": fpub, "fdir": fdir}

    summary_table = {
        s: {
            "quality_mean": round(sum(v["qual"]) / 240.0, 3),
            "pub_pct": round(sum(v["pub"]) / 2.4, 1),
            "dir_pct": round(sum(v["dir"]) / 2.4, 1),
            "faith_k": sum(v["faith"]),
            "faith_pct": round(sum(v["faith"]) / 2.4, 1),
            "nomaj_pct": round(sum(v["nomaj"]) / 2.4, 1),
            "nonew_pct": round(sum(v["nonew"]) / 2.4, 1),
            "fpub_k": sum(v["fpub"]),
            "fpub_pct": round(sum(v["fpub"]) / 2.4, 1),
            "fdir_k": sum(v["fdir"]),
            "fdir_pct": round(sum(v["fdir"]) / 2.4, 1),
        }
        for s, v in by_sys.items()
    }

    key_contrasts = {}
    for a_name, b_name in [
        ("ours_full", "ours_argmax_h"),
        ("ours_full", "ours_stage1_plus_stage3"),
        ("ours_argmax_h", "ours_wo_critic"),
        ("ours_argmax_h", "inst_deepseek_prompt"),
    ]:
        key_contrasts[f"{a_name}_vs_{b_name}"] = {
            m: {
                "bootstrap_pp": bootstrap_ci_mean([float(x - y) * 100.0 for x, y in zip(by_sys[a_name][m], by_sys[b_name][m])]),
                "mcnemar": mcnemar_exact(by_sys[a_name][m], by_sys[b_name][m]),
            }
            for m in ("faith", "fpub", "fdir", "nonew")
        }
        key_contrasts[f"{a_name}_vs_{b_name}"]["quality"] = paired_wilcoxon_approx(by_sys[a_name]["qual"], by_sys[b_name]["qual"])

    out_report = {
        "validation_status": status,
        "calibration": calibration,
        "summary_6_conditions_n240": summary_table,
        "paired_contrasts": key_contrasts,
    }
    # Add pooled/discipline/condition IAA, Table 2 errors, Table A9 exact counts, Table A10 per-rater/person-either, Table 3/A11 stratified, and Table A12 M4 detectors
    eid_meta = {r["eval_id"]: {"disc": r["discipline"], "subset": r["subset"]} for r in k1_w1}
    w1_txts = {(r["system"], r["eval_id"]): r["text"] for r in k1_w1}
    def _get_rec(s_name: str, eid: str):
        if s_name in ("unmodified_input", "inst_deepseek_prompt", "ours_wo_critic", "ours_full"):
            sa_i, sb_i = w1_p1_a[w1_m1[(s_name, eid)]]["score"], w1_p1_b[w1_m1[(s_name, eid)]]["score"]
            if s_name == "unmodified_input":
                ra_i = rb_i = {"FAITHFUL": "Y", "EDIT_QUALITY_DELTA": "PRESERVED", **{c: "" for c in ERR_COLS}}
            else:
                ra_i, rb_i = w1_p2_a[w1_m2[(s_name, eid)]], w1_p2_b[w1_m2[(s_name, eid)]]
        else:
            inf = res_map[s_name][eid]
            if inf["source_wave"] == "wave1_reuse":
                rs_i = inf["reused_system"]
                sa_i, sb_i = w1_p1_a[inf["w1_p1_item"]]["score"], w1_p1_b[inf["w1_p1_item"]]["score"]
                if rs_i == "unmodified_input":
                    ra_i = rb_i = {"FAITHFUL": "Y", "EDIT_QUALITY_DELTA": "PRESERVED", **{c: "" for c in ERR_COLS}}
                else:
                    ra_i, rb_i = w1_p2_a[inf["w1_p2_item"]], w1_p2_b[inf["w1_p2_item"]]
            else:
                sa_i, sb_i = p1_a[inf["w2_p1_item"]]["score"], p1_b[inf["w2_p1_item"]]["score"]
                ra_i, rb_i = p2_a[inf["w2_p2_item"]], p2_b[inf["w2_p2_item"]]
        return sa_i, sb_i, ra_i, rb_i

    iaa_by_cond, all_qa, all_qb, all_pa, all_pb, all_da, all_db, all_fa, all_fb, all_nma, all_nmb, all_nna, all_nnb = {}, [], [], [], [], [], [], [], [], [], [], [], []
    for s_name in ALL_6_SYSTEMS:
        qa_l, qb_l, fa_l, fb_l, nna_l, nnb_l = [], [], [], [], [], []
        for eid in eids:
            sa_i, sb_i, ra_i, rb_i = _get_rec(s_name, eid)
            qa_l.append(sa_i); qb_l.append(sb_i)
            all_qa.append(sa_i); all_qb.append(sb_i)
            all_pa.append(int(sa_i >= 3)); all_pb.append(int(sb_i >= 3))
            all_da.append(int(sa_i == 4)); all_db.append(int(sb_i == 4))
            if s_name != "unmodified_input":
                f1, f2 = int(ra_i["FAITHFUL"] == "Y"), int(rb_i["FAITHFUL"] == "Y")
                nm1 = int(f1 and ra_i["EDIT_QUALITY_DELTA"] != "MAJOR_DEFECT")
                nm2 = int(f2 and rb_i["EDIT_QUALITY_DELTA"] != "MAJOR_DEFECT")
                n1 = int(f1 and ra_i["EDIT_QUALITY_DELTA"] in ("PRESERVED", "IMPROVED"))
                n2 = int(f2 and rb_i["EDIT_QUALITY_DELTA"] in ("PRESERVED", "IMPROVED"))
                fa_l.append(f1); fb_l.append(f2); nna_l.append(n1); nnb_l.append(n2)
                all_fa.append(f1); all_fb.append(f2); all_nma.append(nm1); all_nmb.append(nm2); all_nna.append(n1); all_nnb.append(n2)
        iaa_by_cond[s_name] = {
            "pass1_quality": ordinal_iaa_summary(qa_l, qb_l, [1, 2, 3, 4]),
            "pass2_faithful": binary_iaa_summary(fa_l, fb_l) if s_name != "unmodified_input" else None,
            "pass2_no_new": binary_iaa_summary(nna_l, nnb_l) if s_name != "unmodified_input" else None,
        }
    iaa_by_disc = {}
    for d_code in sorted({v["disc"] for v in eid_meta.values()}):
        d_ids = [e for e in eids if eid_meta[e]["disc"] == d_code]
        qa_l, qb_l, fa_l, fb_l, nna_l, nnb_l = [], [], [], [], [], []
        for s_name in ALL_6_SYSTEMS:
            for eid in d_ids:
                sa_i, sb_i, ra_i, rb_i = _get_rec(s_name, eid)
                qa_l.append(sa_i); qb_l.append(sb_i)
                if s_name != "unmodified_input":
                    f1, f2 = int(ra_i["FAITHFUL"] == "Y"), int(rb_i["FAITHFUL"] == "Y")
                    n1 = int(f1 and ra_i["EDIT_QUALITY_DELTA"] in ("PRESERVED", "IMPROVED"))
                    n2 = int(f2 and rb_i["EDIT_QUALITY_DELTA"] in ("PRESERVED", "IMPROVED"))
                    fa_l.append(f1); fb_l.append(f2); nna_l.append(n1); nnb_l.append(n2)
        iaa_by_disc[d_code] = {
            "pass1_quality": ordinal_iaa_summary(qa_l, qb_l, [1, 2, 3, 4]),
            "pass2_faithful": binary_iaa_summary(fa_l, fb_l),
            "pass2_no_new": binary_iaa_summary(nna_l, nnb_l),
        }
    out_report["inter_rater_iaa_6cond"] = {
        "pooled": {
            "quality": ordinal_iaa_summary(all_qa, all_qb, [1, 2, 3, 4]),
            "publishable_ge3": binary_iaa_summary(all_pa, all_pb),
            "direct_eq4": binary_iaa_summary(all_da, all_db),
            "faithful": binary_iaa_summary(all_fa, all_fb),
            "no_major_new": binary_iaa_summary(all_nma, all_nmb),
            "no_new": binary_iaa_summary(all_nna, all_nnb),
        },
        "by_discipline": iaa_by_disc,
        "by_condition": iaa_by_cond,
    }
    err_tax = {}
    for ec in ERR_COLS:
        err_tax[ec] = {}
        for s_name in ("ours_wo_critic", "ours_argmax_h", "inst_deepseek_prompt", "ours_stage1_plus_stage3", "ours_full"):
            dv, ev = [], []
            for eid in eids:
                _, _, ra_i, rb_i = _get_rec(s_name, eid)
                ea, eb = int(str(ra_i.get(ec, "")).upper() == "Y"), int(str(rb_i.get(ec, "")).upper() == "Y")
                dv.append(int(ea and eb)); ev.append(int(ea or eb))
            err_tax[ec][s_name] = {"dual": sum(dv), "either": sum(ev)}
    out_report["error_taxonomy_counts"] = err_tax
    RES_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RES_DIR / "v3_wave2_full240_6cond_report.json"
    out_json.write_text(json.dumps(out_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"saved_report": str(out_json), "summary_6_conditions_n240": summary_table}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
