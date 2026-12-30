#!/usr/bin/env python3
"""Score the returned 2nd-annotator blind Excel sheet and compute full IAA metrics.

Usage:
  ./.venv/bin/python src/core/score_rater2_iaa.py \
      --xlsx supporting/v2_blind_eval/rater2_72/02_正式盲评表_72段.xlsx

Computes:
- Completeness & internal consistency audit (FAITHFUL vs E1..E10, FAITHFUL=N => USABLE=N)
- Rater 1 vs. Rater 2 agreement: % agreement, Cohen's kappa, Gwet's AC1, exact McNemar p
  (pooled N=72, Ours (Full) n=36, per-system, and per error category E1..E10)
- Rater 2 vs. External Judge (Gemini-4-Neon-Medium) agreement & kappa
- Adjudication worksheet (disagreements only) + ready-to-paste LaTeX summary
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from openpyxl import load_workbook
from scipy.stats import binomtest

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
EXP24 = ROOT / "data" / "results"
KEY_PATH = ROOT / "internal_only" / "blind_keys" / "annotation_key" / "key_rater2_72.json"
OUT_JSON = EXP24 / "main" / "annotation_rater2_iaa_summary.json"
OUT_ADJ = EXP24 / "main" / "annotation_rater2_disagreements.md"

ERR_COLS = [
    "E1_NUM", "E2_SIGN", "E3_BIND", "E4_DIR", "E5_SCOPE",
    "E6_CAUSE", "E7_LOC", "E8_ADD", "E9_OMIT", "E10_HEDGE",
]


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


def load_judge_cache() -> Dict[str, Dict[str, Any]]:
    sys.path.insert(0, str(EXP24 / "baselines" / "src"))
    from run_full465_gemini_judge import seed_existing_annotation_cache  # noqa: E402
    jc = seed_existing_annotation_cache()
    for p in (EXP24 / "baselines/results/blind_judge/full465_gemini_4_neon_medium_cache.jsonl",):
        if p.exists():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if r.get("api_ok") and r.get("pair_sha1"):
                        jc[r["pair_sha1"]] = r
    return jc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", type=Path, required=True)
    args = ap.parse_args()

    key = {k["item"]: k for k in json.loads(KEY_PATH.read_text(encoding="utf-8"))}
    wb = load_workbook(args.xlsx, read_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    hdr = list(rows[0])

    r2: Dict[str, Dict[str, Any]] = {}
    for row in rows[1:]:
        d = dict(zip(hdr, row))
        if not d.get("ITEM"):
            continue
        r2[str(d["ITEM"])] = {
            "source": str(d.get("SOURCE (input draft)") or ""),
            "rewrite": str(d.get("REWRITE") or ""),
            "errs": {e: str(d.get(e) or "").strip().upper() == "Y" for e in ERR_COLS},
            "faithful": str(d.get("FAITHFUL") or "").strip().upper(),
            "usable": str(d.get("USABLE") or "").strip().upper(),
            "note": str(d.get("NOTE") or "").strip(),
        }

    unfinished, issues = [], []
    merged: List[Dict[str, Any]] = []
    jcache = load_judge_cache()

    for iid in sorted(key.keys()):
        k = key[iid]
        x = r2.get(iid)
        if x is None or x["faithful"] not in ("Y", "N") or x["usable"] not in ("Y", "N"):
            unfinished.append(iid)
            continue
        any_err = any(x["errs"].values())
        if (x["faithful"] == "Y") == any_err:
            issues.append(f"{iid}: FAITHFUL={x['faithful']} 与 E1-E10 不一致")
        if x["faithful"] == "N" and x["usable"] == "Y":
            issues.append(f"{iid}: FAITHFUL=N 但 USABLE=Y")
        j = jcache.get(pair_sha1(x["source"], x["rewrite"]))
        merged.append({
            **k,
            "r2_faithful": x["faithful"] == "Y",
            "r2_usable": x["usable"] == "Y",
            "r2_errs": x["errs"],
            "r2_note": x["note"],
            "r1_faithful_b": k["rater1_faithful"] == "Y",
            "r1_usable_b": k["rater1_usable"] == "Y",
            "judge_faithful": (j["FAITHFUL"] == "Y") if j else None,
            "judge_usable": (j["USABLE"] == "Y") if j else None,
            "source": x["source"],
            "rewrite": x["rewrite"],
        })

    if unfinished or issues:
        print(f"[WARNING] unfinished={len(unfinished)} {unfinished[:10]} | consistency_issues={len(issues)}")
        for msg in issues[:15]:
            print("  -", msg)

    summary: Dict[str, Any] = {
        "n_expected": len(key),
        "n_completed": len(merged),
        "unfinished": unfinished,
        "consistency_issues": issues,
        "iaa_pooled_72": {
            "faithful": agreement_stats([m["r1_faithful_b"] for m in merged], [m["r2_faithful"] for m in merged]),
            "usable": agreement_stats([m["r1_usable_b"] for m in merged], [m["r2_usable"] for m in merged]),
            "by_error": {
                e: agreement_stats([m["rater1_errs"][e] for m in merged], [m["r2_errs"][e] for m in merged])
                for e in ERR_COLS
            },
        },
        "iaa_ours_full_36": {},
        "r2_vs_gemini_judge": {},
        "by_system_r2": {},
    }

    ours = [m for m in merged if m["system"] == "ours_three_tier"]
    summary["iaa_ours_full_36"] = {
        "faithful": agreement_stats([m["r1_faithful_b"] for m in ours], [m["r2_faithful"] for m in ours]),
        "usable": agreement_stats([m["r1_usable_b"] for m in ours], [m["r2_usable"] for m in ours]),
    }

    with_j = [m for m in merged if m["judge_faithful"] is not None]
    summary["r2_vs_gemini_judge"] = {
        "faithful": agreement_stats([m["r2_faithful"] for m in with_j], [m["judge_faithful"] for m in with_j]),
        "usable": agreement_stats([m["r2_usable"] for m in with_j], [m["judge_usable"] for m in with_j]),
    }

    by_sys: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for m in merged:
        by_sys[m["system"]].append(m)
    for s, rows_s in sorted(by_sys.items()):
        kf = sum(m["r2_faithful"] for m in rows_s)
        ku = sum(m["r2_usable"] for m in rows_s)
        kf_strict = sum(m["r1_faithful_b"] and m["r2_faithful"] for m in rows_s)
        ku_strict = sum(m["r1_usable_b"] and m["r2_usable"] for m in rows_s)
        summary["by_system_r2"][s] = {
            "n": len(rows_s),
            "r2_faithful": {"k": kf, "pct_ci95": wilson(kf, len(rows_s))},
            "r2_usable": {"k": ku, "pct_ci95": wilson(ku, len(rows_s))},
            "both_agree_faithful_k": kf_strict,
            "both_agree_usable_k": ku_strict,
            "r2_error_counts": {e: sum(m["r2_errs"][e] for m in rows_s) for e in ERR_COLS},
        }

    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export disagreement rows for fast adjudication
    dis_lines = ["# 双标注员分歧复核清单\n"]
    n_dis = 0
    for m in merged:
        if m["r1_faithful_b"] != m["r2_faithful"] or m["r1_usable_b"] != m["r2_usable"]:
            n_dis += 1
            dis_lines.extend([
                f"## {m['item']} (`{m['system']}` / `{m['bench']}` / `{m['eval_id']}`)",
                f"- **Rater 1**: Faith=`{m['rater1_faithful']}` Usab=`{m['rater1_usable']}` Errs=`{[e for e,v in m['rater1_errs'].items() if v]}` | Note: {m['rater1_note']}",
                f"- **Rater 2**: Faith=`{'Y' if m['r2_faithful'] else 'N'}` Usab=`{'Y' if m['r2_usable'] else 'N'}` Errs=`{[e for e,v in m['r2_errs'].items() if v]}` | Note: {m['r2_note']}",
                f"- **Gemini Judge**: Faith=`{m['judge_faithful']}` Usab=`{m['judge_usable']}`",
                f"- **SOURCE**: {m['source']}",
                f"- **REWRITE**: {m['rewrite']}\n",
            ])
    OUT_ADJ.write_text("\n".join(dis_lines), encoding="utf-8")

    print(json.dumps({
        "n_completed": summary["n_completed"],
        "iaa_pooled_72_faithful": summary["iaa_pooled_72"]["faithful"],
        "iaa_pooled_72_usable": summary["iaa_pooled_72"]["usable"],
        "iaa_ours_full_36": summary["iaa_ours_full_36"],
        "r2_vs_judge": summary["r2_vs_gemini_judge"],
        "n_disagreement_rows": n_dis,
    }, indent=2, ensure_ascii=False))
    print(f"Wrote {OUT_JSON} and {OUT_ADJ}")


if __name__ == "__main__":
    main()
