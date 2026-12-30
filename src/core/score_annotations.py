"""统计人工标注结果。

  python score_annotations.py --batch pilot
  python score_annotations.py --batch main
  python score_annotations.py --batch repeat   # 需要 main 已标完

输出到 results/annotation_<batch>_summary.json：
- 每个系统的人评保真率（Wilson 95% CI）、可用率、各类错误计数；
- 自动检查器（tools v2.1）与人评的一致性：检查器判“改错”的精确率、召回率、Cohen's kappa；
- repeat 批次：与 main 同一段的标注者自身一致性（FAITHFUL 与各类错误的 kappa）。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from openpyxl import load_workbook

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
T = ROOT / "data" / "results"
ANN, KEY, RES = T / "annotation", ROOT / "internal_only" / "blind_keys" / "annotation_key", T / "main"
sys.path.insert(0, str(ROOT / "src" / "verifiers"))
from check_econ_rewrite_en import audit_econ_rewrite  # noqa: E402

ERR = ["E1_NUM", "E2_SIGN", "E3_BIND", "E4_DIR", "E5_SCOPE", "E6_CAUSE", "E7_LOC", "E8_ADD", "E9_OMIT", "E10_HEDGE"]


def wilson(k: int, n: int, z: float = 1.96) -> List[float]:
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def kappa(a: List[bool], b: List[bool]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return round((po - pe) / (1 - pe), 4) if pe < 1 else None


def read_sheet(batch: str) -> Dict[str, Dict[str, Any]]:
    wb = load_workbook(ANN / f"annotation_{batch}.xlsx")
    ws = wb.active
    hdr = [c.value for c in ws[1]]
    out = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        r = dict(zip(hdr, row))
        if not r.get("ITEM"):
            continue
        yes = lambda v: str(v or "").strip().upper() == "Y"  # noqa: E731
        out[r["ITEM"]] = {
            "errs": {e: yes(r.get(e)) for e in ERR},
            "faithful_raw": str(r.get("FAITHFUL") or "").strip().upper(),
            "usable_raw": str(r.get("USABLE") or "").strip().upper(),
            "note": r.get("NOTE") or "",
            "source": r.get("SOURCE (input draft)"),
            "rewrite": r.get("REWRITE"),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", choices=["pilot", "main", "repeat"], required=True)
    a = ap.parse_args()
    key = {k["item"]: k for k in json.loads((KEY / f"key_{a.batch}.json").read_text(encoding="utf-8"))}
    ann = read_sheet(a.batch)
    issues, unfinished = [], []
    recs = []
    for item, k in key.items():
        x = ann.get(item)
        if x is None or x["faithful_raw"] not in ("Y", "N"):
            unfinished.append(item)
            continue
        any_err = any(x["errs"].values())
        if (x["faithful_raw"] == "Y") == any_err:
            issues.append(f"{item}: FAITHFUL={x['faithful_raw']} 与错误列不一致")
        if x["faithful_raw"] == "N" and x["usable_raw"] == "Y":
            issues.append(f"{item}: FAITHFUL=N 但 USABLE=Y")
        human_ok = x["faithful_raw"] == "Y" and not any_err
        chk_ok = audit_econ_rewrite(x["source"], x["rewrite"], forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption
        recs.append({**k, "human_faithful": human_ok, "usable": x["usable_raw"] == "Y", "checker_faithful": bool(chk_ok),
                     "errs": x["errs"], "note": x["note"]})
    summary: Dict[str, Any] = {"batch": a.batch, "n_key": len(key), "n_done": len(recs),
                               "unfinished": unfinished, "consistency_issues": issues, "by_system": {}}
    by = defaultdict(list)
    for r in recs:
        by[r["system"]].append(r)
    for s, R in sorted(by.items()):
        k = sum(r["human_faithful"] for r in R)
        summary["by_system"][s] = {
            "n": len(R),
            "human_faithful_rate": round(k / len(R), 4), "human_faithful_ci95": wilson(k, len(R)),
            "usable_rate": round(sum(r["usable"] for r in R) / len(R), 4),
            "checker_faithful_rate": round(sum(r["checker_faithful"] for r in R) / len(R), 4),
            "error_counts": {e: sum(r["errs"][e] for r in R) for e in ERR},
        }
    # 检查器 vs 人评：正类 = “改错”
    hc = [not r["human_faithful"] for r in recs]
    cc = [not r["checker_faithful"] for r in recs]
    tp = sum(h and c for h, c in zip(hc, cc))
    fp = sum((not h) and c for h, c in zip(hc, cc))
    fn = sum(h and (not c) for h, c in zip(hc, cc))
    summary["checker_vs_human"] = {
        "corrupt_precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "corrupt_recall": round(tp / (tp + fn), 4) if tp + fn else None,
        "kappa": kappa(hc, cc), "tp": tp, "fp": fp, "fn": fn,
        "missed_by_checker": [{"item": r["item"], "system": r["system"],
                               "errs": [e for e in ERR if r["errs"][e]], "note": r["note"]}
                              for r in recs if (not r["human_faithful"]) and r["checker_faithful"]],
    }
    if a.batch == "repeat":
        main_ann = read_sheet("main")
        pairs = [(main_ann[k["orig_item"]], ann[k["item"]]) for k in key.values()
                 if k["item"] in ann and k["orig_item"] in main_ann]
        summary["intra_rater"] = {
            "n_pairs": len(pairs),
            "kappa_faithful": kappa([p[0]["faithful_raw"] == "Y" for p in pairs], [p[1]["faithful_raw"] == "Y" for p in pairs]),
            "kappa_by_error": {e: kappa([p[0]["errs"][e] for p in pairs], [p[1]["errs"][e] for p in pairs]) for e in ERR},
        }
    RES.mkdir(parents=True, exist_ok=True)
    out = RES / f"annotation_{a.batch}_summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("n_done", "unfinished", "consistency_issues")}, ensure_ascii=False))
    print("written", out)


if __name__ == "__main__":
    main()
