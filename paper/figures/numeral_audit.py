"""Recompute the post hoc surface audit from the archived Wave 1 pairs (openpyxl)."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import openpyxl

ROOT = Path(__file__).resolve().parents[2] / "data"

# Literal tokens, including any adjacent sign, comparison, decimal, exponent and %.
TOKEN = re.compile(r"(?:[<>≤≥=]+[ \t]*)?[+−-]?(?:[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?%?")

def audit(*, full_rejections=None):
    path = next((ROOT / "blind_eval_v3/wave1").glob("03_Pass2*.xlsx"))
    sheet = openpyxl.load_workbook(path, read_only=True).active
    rows = sheet.values
    keys = next(rows)
    seen = set()
    totals = defaultdict(Counter)
    for values in rows:
        row = dict(zip(keys, values))
        if row["is_anchor"]:
            continue
        key = row["system"], row["eval_id"]
        assert key not in seen
        seen.add(key)
        a, b = (TOKEN.findall(row[field]) for field in ("SOURCE","REWRITE"))
        votes = sum(row[k+"_FAITHFUL"] == "Y" for k in "AB")
        assert int(votes == 2) == row["Both_Faithful"]
        t = totals[key[0]]
        t["n"] += 1
        t["faithful"] += votes == 2
        if not a:
            continue
        t["eligible"] += 1
        if sorted(a) == sorted(b):
            t["same_bag"] += 1
            t["bag_fail"] += votes < 2
        if a == b:
            if full_rejections is not None and key[0] == "ours_full" and votes == 0:
                full_rejections[key[1]] = (row["A_SEV"], row["B_SEV"])
            t["same_order"] += 1
            t["one_reject"] += votes == 1
            t["two_reject"] += votes == 0
            t["order_fail"] += votes < 2
    report = ROOT / "results/blind_eval_v3/results/v3_wave2_full240_6cond_report.json"
    ref = json.loads(report.read_text())["summary_6_conditions_n240"]
    assert len(seen) == 720
    for system,t in totals.items():
        assert t["n"] == 240 and t["faithful"] == ref[system]["faith_k"]
    return totals

if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
