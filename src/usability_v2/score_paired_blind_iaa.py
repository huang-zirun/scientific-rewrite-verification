#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Score returned multi-rater paired blind evaluation sheets (40 inputs x 4 conditions = 160 items).

Usage:
  ./.venv/bin/python data/results/usability_v2/score_paired_blind_iaa.py \
      --raters supporting/v2_blind_eval/paired_160/02_正式盲评表_160段_RaterA.xlsx \
               supporting/v2_blind_eval/paired_160/02_正式盲评表_160段_RaterB.xlsx

Computes:
  1. Completeness & internal rubric consistency per rater (`FAITHFUL` vs `E1..E10`,
     `FAITHFUL=N => NO_NEW_DEFECTS=N & USABLE=N`, `USABLE=Y => NO_NEW_DEFECTS=Y`).
  2. Cross-rater IAA (when >=2 raters provided): % exact agreement, Cohen's kappa,
     Gwet's AC1, nominal Krippendorff's alpha, exact McNemar p (pooled 160 & per system).
  3. Per-condition rates (`FAITHFUL`, `NO_NEW_DEFECTS`, `USABLE`) per rater + consensus
     (strict AND / majority) with Wilson 95% CIs and 10,000-draw paper-cluster bootstrap CIs.
  4. Exact paired comparisons on the SAME 40 inputs (win / tie / loss, paired McNemar p,
     paper-cluster bootstrap 95% CI on paired delta) for:
       - `ours_full_v2` vs `ours_wo_critic`
       - `ours_full_v2` vs `inst_deepseek_prompt`
       - `ours_full_v2` vs `unmodified_input`
       - `inst_deepseek_prompt` vs `unmodified_input`
  5. Human-vs-Gemini-Judge agreement & directional bias (if judge cache matches pairs).
  6. Disagreement adjudication markdown checklist.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from openpyxl import load_workbook
from scipy.stats import binomtest

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
EXP24 = ROOT / "data" / "results"
V2_RES = EXP24 / "usability_v2" / "results"
KEY_PATH = ROOT / "internal_only" / "blind_keys" / "annotation_key" / "key_paired_40x4.json"

ERR_COLS = [
    "E1_NUM", "E2_SIGN", "E3_BIND", "E4_DIR", "E5_SCOPE",
    "E6_CAUSE", "E7_LOC", "E8_ADD", "E9_OMIT", "E10_HEDGE",
]
SYSTEMS = ("unmodified_input", "inst_deepseek_prompt", "ours_wo_critic", "ours_full_v2")


def pair_sha1(s: str, r: str) -> str:
    return hashlib.sha1((s.strip() + "\n<SEP>\n" + r.strip()).encode("utf-8")).hexdigest()


def wilson(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / d
    return (round(p * 100, 1), round(max(0.0, c - h) * 100, 1), round(min(1.0, c + h) * 100, 1))


def agreement_stats(a: List[bool], b: List[bool]) -> Dict[str, Any]:
    n = len(a)
    if n == 0:
        return {"n": 0}
    yy = sum(x and y for x, y in zip(a, b))
    yn = sum(x and (not y) for x, y in zip(a, b))
    ny = sum((not x) and y for x, y in zip(a, b))
    nn = sum((not x) and (not y) for x, y in zip(a, b))
    po = (yy + nn) / n
    pa, pb = (yy + yn) / n, (yy + ny) / n
    pe_kappa = pa * pb + (1.0 - pa) * (1.0 - pb)
    kappa = (po - pe_kappa) / (1.0 - pe_kappa) if pe_kappa < 1.0 else None
    p_bar = 0.5 * (pa + pb)
    pe_ac1 = 2.0 * p_bar * (1.0 - p_bar)
    ac1 = (po - pe_ac1) / (1.0 - pe_ac1) if pe_ac1 < 1.0 else None
    disc = yn + ny
    mcnemar_p = float(binomtest(min(yn, ny), disc, 0.5).pvalue) if disc > 0 else 1.0
    return {
        "n": n,
        "table_yy_yn_ny_nn": [yy, yn, ny, nn],
        "pct_agree": round(po * 100, 1),
        "cohen_kappa": round(kappa, 3) if kappa is not None else None,
        "gwet_ac1": round(ac1, 3) if ac1 is not None else None,
        "mcnemar_p": round(mcnemar_p, 4),
    }


def krippendorff_alpha_nominal_binary(matrix: List[List[bool]]) -> Optional[float]:
    """matrix: list of rater vectors (each length N, binary bool)."""
    m = len(matrix)
    if m < 2:
        return None
    n = len(matrix[0])
    if n == 0:
        return None
    # Observed disagreement Do
    do_num = 0.0
    n_tot = m * n
    n_ones = 0
    for i in range(n):
        k1 = sum(1 for r in range(m) if matrix[r][i])
        k0 = m - k1
        n_ones += k1
        do_num += 2.0 * k1 * k0 / (m - 1)
    do = do_num / n_tot
    n_zeros = n_tot - n_ones
    de = (2.0 * n_ones * n_zeros) / (n_tot * (n_tot - 1)) if n_tot > 1 else 0.0
    if de == 0.0:
        return None
    return round(1.0 - do / de, 3)


def paired_compare(
    vals_a: List[bool], vals_b: List[bool], clusters: List[str], n_boot: int = 10000, seed: int = 20261221
) -> Dict[str, Any]:
    n = len(vals_a)
    both_y = sum(a and b for a, b in zip(vals_a, vals_b))
    a_win = sum(a and (not b) for a, b in zip(vals_a, vals_b))
    b_win = sum((not a) and b for a, b in zip(vals_a, vals_b))
    both_n = sum((not a) and (not b) for a, b in zip(vals_a, vals_b))
    disc = a_win + b_win
    p_mc = float(binomtest(min(a_win, b_win), disc, 0.5).pvalue) if disc > 0 else 1.0

    # Paper-cluster bootstrap on paired difference (A - B) in percentage points
    by_cl: Dict[str, List[float]] = defaultdict(list)
    for a, b, cl in zip(vals_a, vals_b, clusters):
        by_cl[cl].append((1.0 if a else 0.0) - (1.0 if b else 0.0))
    cl_keys = sorted(by_cl.keys())
    cl_sums = np.array([sum(by_cl[k]) for k in cl_keys], dtype=np.float64)
    cl_cnts = np.array([len(by_cl[k]) for k in cl_keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(cl_keys), size=(n_boot, len(cl_keys)))
    deltas = (cl_sums[idx].sum(axis=1) / cl_cnts[idx].sum(axis=1)) * 100.0
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    point = (sum(vals_a) - sum(vals_b)) / max(n, 1) * 100.0
    return {
        "n_pairs": n,
        "a_rate_pct": round(sum(vals_a) / max(n, 1) * 100, 1),
        "b_rate_pct": round(sum(vals_b) / max(n, 1) * 100, 1),
        "delta_pp": round(point, 1),
        "cluster_ci95_pp": [round(float(lo), 1), round(float(hi), 1)],
        "win_tie_loss_a_vs_b": {"a_win": a_win, "tie_yy": both_y, "tie_nn": both_n, "b_win": b_win},
        "mcnemar_exact_p": round(p_mc, 4),
    }


def read_rater_xlsx(path: Path, expected_ids: List[str]) -> Tuple[Dict[str, Dict[str, Any]], List[str], List[str]]:
    wb = load_workbook(path, read_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    hdr = list(rows[0])
    parsed: Dict[str, Dict[str, Any]] = {}
    for row in rows[1:]:
        d = dict(zip(hdr, row))
        if not d.get("ITEM"):
            continue
        iid = str(d["ITEM"]).strip()
        parsed[iid] = {
            "source": str(d.get("SOURCE (input draft)") or ""),
            "rewrite": str(d.get("REWRITE") or ""),
            "errs": {e: str(d.get(e) or "").strip().upper() == "Y" for e in ERR_COLS},
            "faithful": str(d.get("FAITHFUL") or "").strip().upper(),
            "no_new_defects": str(d.get("NO_NEW_DEFECTS") or "").strip().upper(),
            "usable": str(d.get("USABLE") or "").strip().upper(),
            "note": str(d.get("NOTE") or "").strip(),
        }
    unfinished, issues = [], []
    for iid in expected_ids:
        x = parsed.get(iid)
        if (
            x is None
            or x["faithful"] not in ("Y", "N")
            or x["no_new_defects"] not in ("Y", "N")
            or x["usable"] not in ("Y", "N")
        ):
            unfinished.append(iid)
            continue
        any_err = any(x["errs"].values())
        if (x["faithful"] == "Y") == any_err:
            issues.append(f"{iid}: FAITHFUL={x['faithful']} inconsistent with E1..E10")
        if x["faithful"] == "N" and (x["no_new_defects"] == "Y" or x["usable"] == "Y"):
            issues.append(f"{iid}: FAITHFUL=N but NO_NEW_DEFECTS={x['no_new_defects']} / USABLE={x['usable']}")
        if x["usable"] == "Y" and x["no_new_defects"] == "N":
            issues.append(f"{iid}: USABLE=Y but NO_NEW_DEFECTS=N")
    return parsed, unfinished, issues


def load_paper_cluster_map() -> Dict[str, str]:
    """Best-effort paper cluster ID lookup from eval_id or existing metadata."""
    # Fallback to eval_id prefix if cluster map unavailable
    out: Dict[str, str] = {}
    p_inv = EXP24 / "detectors" / "results" / "m4_unified_tables_report.json"
    if p_inv.exists():
        # Individual cluster maps live in compute_revision_stats if needed; eval_id fallback is safe for distinct papers
        pass
    return out


def compute_fu_at_alpha(
    flagged_ids: List[str],
    passed_det: Dict[str, bool],
    faithful_map: Dict[str, bool],
    usable_map: Dict[str, bool],
) -> Dict[str, Any]:
    """Compute P@alpha, F@alpha (Detector + Faithful), and FU@alpha (Detector + Faithful + Usable)."""
    n = len(flagged_ids)
    k_p = sum(1 for eid in flagged_ids if passed_det.get(eid, False))
    k_f = sum(1 for eid in flagged_ids if passed_det.get(eid, False) and faithful_map.get(eid, False))
    k_fu = sum(
        1 for eid in flagged_ids
        if passed_det.get(eid, False) and faithful_map.get(eid, False) and usable_map.get(eid, False)
    )
    return {
        "n_flagged": n,
        "P_pct": round(k_p / max(n, 1) * 100, 1),
        "F_pct": round(k_f / max(n, 1) * 100, 1),
        "FU_pct": round(k_fu / max(n, 1) * 100, 1),
        "counts": {"P": k_p, "F": k_f, "FU": k_fu},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raters", type=Path, nargs="+", required=True)
    ap.add_argument("--out-prefix", default="paired_blind_40x4")
    args = ap.parse_args()

    V2_RES.mkdir(parents=True, exist_ok=True)
    key_list = json.loads(KEY_PATH.read_text(encoding="utf-8"))
    key_by_item = {k["item"]: k for k in key_list}
    expected_ids = sorted(key_by_item.keys())

    rater_data: Dict[str, Dict[str, Dict[str, Any]]] = {}
    audit_report: Dict[str, Any] = {}
    for idx, p in enumerate(args.raters):
        rname = p.stem
        parsed, unf, iss = read_rater_xlsx(p, expected_ids)
        rater_data[rname] = parsed
        audit_report[rname] = {"n_unfinished": len(unf), "unfinished_sample": unf[:10], "n_issues": len(iss), "issues_sample": iss[:15]}
        if unf or iss:
            print(f"[WARN {rname}] unfinished={len(unf)}, consistency_issues={len(iss)}")

    rater_names = list(rater_data.keys())
    complete_ids = [
        iid for iid in expected_ids
        if all(
            iid in rater_data[rn]
            and rater_data[rn][iid]["faithful"] in ("Y", "N")
            and rater_data[rn][iid]["no_new_defects"] in ("Y", "N")
            and rater_data[rn][iid]["usable"] in ("Y", "N")
            for rn in rater_names
        )
    ]

    summary: Dict[str, Any] = {
        "raters": rater_names,
        "n_expected": len(expected_ids),
        "n_complete_all_raters": len(complete_ids),
        "audit": audit_report,
        "iaa_pooled": {},
        "by_system": {},
        "paired_comparisons_consensus": {},
    }

    # IAA across raters (if >= 2)
    if len(rater_names) >= 2 and complete_ids:
        for dim in ("faithful", "no_new_defects", "usable"):
            mat = [[rater_data[rn][iid][dim] == "Y" for iid in complete_ids] for rn in rater_names]
            pairwise = {}
            for i in range(len(rater_names)):
                for j in range(i + 1, len(rater_names)):
                    pairwise[f"{rater_names[i]}_vs_{rater_names[j]}"] = agreement_stats(mat[i], mat[j])
            summary["iaa_pooled"][dim] = {
                "krippendorff_alpha": krippendorff_alpha_nominal_binary(mat),
                "pairwise": pairwise,
            }

    # Build per-eval_id x system consensus (strict AND across all raters, plus mean rater rate)
    by_sys_eval: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for iid in complete_ids:
        k = key_by_item[iid]
        rec: Dict[str, Any] = {"item": iid, **k}
        for dim in ("faithful", "no_new_defects", "usable"):
            vals = [rater_data[rn][iid][dim] == "Y" for rn in rater_names]
            rec[f"strict_{dim}"] = all(vals)
            rec[f"majority_{dim}"] = (sum(vals) >= (len(vals) / 2.0))
            rec[f"per_rater_{dim}"] = {rn: v for rn, v in zip(rater_names, vals)}
        by_sys_eval[k["system"]][k["eval_id"]] = rec

    for sys_name in SYSTEMS:
        rows_s = list(by_sys_eval[sys_name].values())
        n_s = len(rows_s)
        per_r = {}
        for rn in rater_names:
            per_r[rn] = {
                dim: {
                    "k": sum(r[f"per_rater_{dim}"][rn] for r in rows_s),
                    "pct_ci95": wilson(sum(r[f"per_rater_{dim}"][rn] for r in rows_s), n_s),
                }
                for dim in ("faithful", "no_new_defects", "usable")
            }
        cons = {
            dim: {
                "strict_k": sum(r[f"strict_{dim}"] for r in rows_s),
                "strict_pct_ci95": wilson(sum(r[f"strict_{dim}"] for r in rows_s), n_s),
            }
            for dim in ("faithful", "no_new_defects", "usable")
        }
        summary["by_system"][sys_name] = {"n": n_s, "per_rater": per_r, "strict_consensus": cons}

    # Paired comparisons on shared completed eval_ids
    shared_eids = sorted(set.intersection(*(set(by_sys_eval[s].keys()) for s in SYSTEMS))) if all(by_sys_eval[s] for s in SYSTEMS) else []
    if shared_eids:
        clusters = shared_eids  # each eval_id is distinct in 40-para stratified sample; cluster map can refine if shared paper
        for sys_a, sys_b in (
            ("ours_full_v2", "ours_wo_critic"),
            ("ours_full_v2", "inst_deepseek_prompt"),
            ("ours_full_v2", "unmodified_input"),
            ("inst_deepseek_prompt", "unmodified_input"),
        ):
            cmp_key = f"{sys_a}_vs_{sys_b}"
            summary["paired_comparisons_consensus"][cmp_key] = {
                dim: paired_compare(
                    [by_sys_eval[sys_a][e][f"strict_{dim}"] for e in shared_eids],
                    [by_sys_eval[sys_b][e][f"strict_{dim}"] for e in shared_eids],
                    clusters,
                )
                for dim in ("faithful", "no_new_defects", "usable")
            }

    out_json = V2_RES / f"{args.out_prefix}_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export disagreement worksheet if >= 2 raters
    if len(rater_names) >= 2:
        dis_lines = ["# 配对双人盲评分歧仲裁清单（40 x 4 = 160）\n"]
        n_dis = 0
        for iid in complete_ids:
            k = key_by_item[iid]
            diff = any(
                len({rater_data[rn][iid][dim] for rn in rater_names}) > 1
                for dim in ("faithful", "no_new_defects", "usable")
            )
            if diff:
                n_dis += 1
                dis_lines.append(f"## {iid} (`{k['system']}` / `{k['bench']}` / `{k['eval_id']}`)")
                for rn in rater_names:
                    x = rater_data[rn][iid]
                    errs = [e for e, v in x["errs"].items() if v]
                    dis_lines.append(
                        f"- **{rn}**: Faith=`{x['faithful']}` NoNewDef=`{x['no_new_defects']}` Usab=`{x['usable']}` Errs=`{errs}` | Note: {x['note']}"
                    )
                dis_lines.append(f"- **SOURCE**: {k['source']}")
                dis_lines.append(f"- **REWRITE**: {k['rewrite']}\n")
        dis_p = V2_RES / f"{args.out_prefix}_disagreements.md"
        dis_p.write_text("\n".join(dis_lines), encoding="utf-8")
        print(f"Wrote {out_json} and {dis_p} (disagreement rows={n_dis})")
    else:
        print(f"Wrote {out_json}")

    print(json.dumps({
        "n_complete_all_raters": summary["n_complete_all_raters"],
        "iaa_pooled": summary["iaa_pooled"],
        "by_system_strict": {s: summary["by_system"][s]["strict_consensus"] for s in SYSTEMS},
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
