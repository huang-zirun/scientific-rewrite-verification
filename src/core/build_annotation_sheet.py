"""生成盲标表格（xlsx）与隐藏的系统对照键。

用法：
  python build_annotation_sheet.py --batch pilot
  python build_annotation_sheet.py --batch main   # 冻结配置后，按需修改 MAIN_SYSTEMS
  python build_annotation_sheet.py --batch repeat # 从 main 键里抽 30 段
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
W = ROOT / "work"
V1G = W / "261117-英文经管HIP微调与双层解码" / "results" / "generations"
MDG = W / "261117-跨学科定量实证语料扩充与微调" / "results" / "generations"
AVG = W / "261117-学术版DeBERTa核查模型微调与实测" / "results" / "generations"
ANN = W / "261124-ACL2027保真改写论文补实验" / "annotation"
KEY = ANN / "_key"

ERR_COLS = ["E1_NUM", "E2_SIGN", "E3_BIND", "E4_DIR", "E5_SCOPE", "E6_CAUSE", "E7_LOC", "E8_ADD", "E9_OMIT", "E10_HEDGE"]
COLS = ["ITEM", "SOURCE (input draft)", "REWRITE"] + ERR_COLS + ["FAITHFUL", "USABLE", "NOTE"]

# 试标只用四学科集；系统名为内部标识
PILOT_SYSTEMS = {
    "official_hip_r3": MDG / "md_official_hip_r3.jsonl",
    "v2_sft_only": MDG / "md_v2_multidomain_sft_only.jsonl",
    "v2_acad_verifier_retry": AVG / "md_v2_acad_verifier_targeted_retry.jsonl",
}
# 正式批次（2026-11-24 配置已冻结）：每个测试集 4 个系统 × 18 段 = 72 段，共 144 段
BL = W / "261124-ACL2027保真改写论文补实验" / "baselines" / "generations"
MAIN_SYSTEMS = {
    "md": {
        "official_hip_r3": MDG / "md_official_hip_r3.jsonl",
        "inst_deepseek_prompt": BL / "md_inst_deepseek_prompt.jsonl",
        "inst_deepseek_twotier": BL / "md_inst_deepseek_twotier.jsonl",
        "ours_final": AVG / "md_v2_acad_verifier_targeted_retry.jsonl",
    },
    "econ": {
        "official_hip_r3": V1G / "official_hip_r3.jsonl",
        "bertscore_bo4_hip": V1G / "depo_bertscore_soft.jsonl",
        "inst_deepseek_prompt": BL / "econ_inst_deepseek_prompt.jsonl",
        "ours_final": AVG / "econ_v2_acad_verifier_targeted_retry.jsonl",
    },
}


def jl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def disc_of(r: Dict[str, Any]) -> str:
    return r.get("discipline") or "econ_fin"


def sample_rows(systems: Dict[str, Path], n_per_system: int, rng: random.Random, used: set) -> List[Dict[str, Any]]:
    """每个系统按 学科 × 子集 分层抽样；同一 eval_id 不在不同系统间重复出现，避免标注者对照同一输入的多个版本。"""
    picked: List[Dict[str, Any]] = []
    for sname, path in systems.items():
        rows = [r for r in jl(path) if r["input_text"] != r["output_text"] and r["eval_id"] not in used]
        strata: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
        for r in rows:
            strata[(disc_of(r), r.get("subset", "?"))].append(r)
        keys = sorted(strata)
        rng.shuffle(keys)
        for k in keys:
            rng.shuffle(strata[k])
        got: List[Dict[str, Any]] = []
        i = 0
        while len(got) < n_per_system and any(strata[k] for k in keys):
            k = keys[i % len(keys)]
            while strata[k] and strata[k][0]["eval_id"] in used:
                strata[k].pop(0)
            if strata[k]:
                r = strata[k].pop(0)
                used.add(r["eval_id"])
                got.append({"system": sname, "eval_id": r["eval_id"], "discipline": disc_of(r),
                            "subset": r.get("subset", "?"), "source": r["input_text"], "rewrite": r["output_text"],
                            "file": str(path)})
            i += 1
        picked.extend(got)
    return picked


def write_sheet(items: List[Dict[str, Any]], batch: str, rng: random.Random) -> None:
    rng.shuffle(items)
    for i, it in enumerate(items, 1):
        it["item"] = f"{batch[0].upper()}{i:03d}"
    wb = Workbook()
    ws = wb.active
    ws.title = batch
    ws.append(COLS)
    for it in items:
        ws.append([it["item"], it["source"], it["rewrite"]] + [""] * (len(ERR_COLS) + 3))
    head = PatternFill("solid", fgColor="DDEBF7")
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = head
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
    widths = {"A": 8, "B": 70, "C": 70}
    for col, wdt in widths.items():
        ws.column_dimensions[col].width = wdt
    for j in range(4, len(COLS) + 1):
        ws.column_dimensions[ws.cell(1, j).column_letter].width = 7
    ws.column_dimensions[ws.cell(1, len(COLS)).column_letter].width = 40
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[row[0].row].height = 260
    n = len(items) + 1
    dv_y = DataValidation(type="list", formula1='"Y"', allow_blank=True)
    dv_yn = DataValidation(type="list", formula1='"Y,N"', allow_blank=True)
    ws.add_data_validation(dv_y)
    ws.add_data_validation(dv_yn)
    first_err = ws.cell(1, 4).column_letter
    last_err = ws.cell(1, 3 + len(ERR_COLS)).column_letter
    dv_y.add(f"{first_err}2:{last_err}{n}")
    f_col = ws.cell(1, 4 + len(ERR_COLS)).column_letter
    u_col = ws.cell(1, 5 + len(ERR_COLS)).column_letter
    dv_yn.add(f"{f_col}2:{u_col}{n}")
    ws.freeze_panes = "D2"
    out = ANN / f"annotation_{batch}.xlsx"
    if out.exists():
        raise SystemExit(f"{out} 已存在，为防止覆盖你的标注，请先手动改名或删除。")
    wb.save(out)
    KEY.mkdir(parents=True, exist_ok=True)
    (KEY / f"key_{batch}.json").write_text(
        json.dumps([{k: v for k, v in it.items() if k not in ("source", "rewrite")} for it in items], indent=2, ensure_ascii=False),
        encoding="utf-8")
    print(f"wrote {out} ({len(items)} items); key -> {KEY / f'key_{batch}.json'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", choices=["pilot", "main", "repeat"], required=True)
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--per-system", type=int, default=None)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    if a.batch == "pilot":
        items = sample_rows(PILOT_SYSTEMS, a.per_system or 4, rng, set())
    elif a.batch == "main":
        used: set = set()
        pilot_key = KEY / "key_pilot.json"
        if pilot_key.exists():
            used |= {x["eval_id"] for x in json.loads(pilot_key.read_text(encoding="utf-8"))}
        items = []
        for bench, systems in MAIN_SYSTEMS.items():
            items += sample_rows(systems, a.per_system or 18, rng, used)
    else:
        main_key = json.loads((KEY / "key_main.json").read_text(encoding="utf-8"))
        chosen = rng.sample(main_key, 30)
        by_file: Dict[str, Dict[str, Dict[str, Any]]] = {}
        items = []
        for k in chosen:
            if k["file"] not in by_file:
                by_file[k["file"]] = {r["eval_id"]: r for r in jl(Path(k["file"]))}
            r = by_file[k["file"]][k["eval_id"]]
            items.append({**{x: k[x] for x in ("system", "eval_id", "discipline", "subset", "file")},
                          "orig_item": k["item"], "source": r["input_text"], "rewrite": r["output_text"]})
    write_sheet(items, a.batch, rng)


if __name__ == "__main__":
    main()
