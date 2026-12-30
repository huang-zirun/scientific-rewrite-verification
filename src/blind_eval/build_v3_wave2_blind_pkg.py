#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build Full-240 Wave-2 Two-Stage Dual-Rater Blind Excel Package (`argmax H` + `Stage 1+3`).

Maximizes reuse of frozen local assets with ZERO GPU generation and ZERO remote API calls:
  1. Deterministically assembles all 240 `ours_argmax_h` (`Entailment-first`, argmax_c H(s_m, c),
     first-index tie-breaking, identical 13 Stage 1-2 fallback units, verified 240/240 paragraph I_inv)
     from `three_tier/cache/md_t12_survivors.json` -> `three_tier/generations/md_ours_argmax_h.jsonl`.
  2. Reuses 100% of identical texts already blind-rated in Wave 1 (`3/240` for `ours_argmax_h` and
     `183/240` [76.2%] for `ours_stage1_plus_stage3`), leaving `237 + 57 = 294` unique new items.
  3. Mixes in 36 blind cross-wave calibration anchors from Wave-1 conditions (9 per condition in Pass 1;
     27 in Pass 2 excluding unmodified identity controls so zero-diff pairs never unblind) plus 12 blind
     within-Wave-2 duplicate anchors (8 `ours_argmax_h` + 4 `ours_stage1_plus_stage3`):
       - Pass 1 (Monadic 1-4 prose quality, ZERO source/diff shown): 294 + 36 + 12 = 342 items (`W1_0001..W1_0342`)
       - Pass 2 (Comparative E1..E10 + FAITHFUL + EDIT_QUALITY_DELTA): 294 + 27 + 12 = 333 pairs (`W2_0001..W2_0333`)
  4. Packs Pass 1 and Pass 2 independently via greedy graph coloring into distinct-paper batches
     (0 duplicate paper IDs per batch, uncorrelated item IDs between Pass 1 and Pass 2).
  5. Exports dual-rater Excel workbooks with dropdown validations + rubric sheets and offline HTML readers
     to `data/blind_eval_v3/wave2/`, while locking `_key_wave2/` outside `outputs/`.
"""
from __future__ import annotations

import difflib
import hashlib
import html
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
sys.path.insert(0, str(ROOT / "src/verifiers"))
sys.path.insert(0, str(ROOT / "supporting/econ_hip_v1/src/modeling"))

from check_econ_rewrite_en import audit_econ_rewrite  # noqa: E402
from tier1_symbolic_en import compute_anchor_density, compute_net_change_rate  # noqa: E402

EXP24 = ROOT / "data" / "results"
TT_DIR = EXP24 / "three_tier"
V3_DIR = EXP24 / "blind_eval_v3_md240"
KEY_W1_DIR = V3_DIR / "_key"
KEY_W2_DIR = V3_DIR / "_key_wave2"
OUT_DIR = ROOT / "data" / "blind_eval_v3" / "wave2"

SRC_FULL = TT_DIR / "generations" / "md_ours_three_tier.jsonl"
SRC_S13 = TT_DIR / "generations" / "md_stage1_plus_stage3.jsonl"
SRC_MAXH = TT_DIR / "generations" / "md_ours_argmax_h.jsonl"
SRC_WO = ROOT / "supporting" / "deberta_verifier" / "results" / "generations" / "md_v2_acad_verifier_targeted_retry.jsonl"
SRC_DS = EXP24 / "baselines" / "generations" / "md_inst_deepseek_prompt.jsonl"
T12_PATH = TT_DIR / "cache" / "md_t12_survivors.json"

ERR_COLS = [
    "E1_NUM", "E2_SIGN", "E3_BIND", "E4_DIR", "E5_SCOPE",
    "E6_CAUSE", "E7_LOC", "E8_ADD", "E9_OMIT", "E10_HEDGE",
]
P1_COLS = ["ITEM", "CONTEXT_TYPE", "TEXT (单段独立盲评文本)", "SCORE (1-4)", "PRIMARY_ISSUE", "NOTE (<=3分必填简短问题片段)"]
P2_COLS = (
    ["ITEM", "SOURCE (输入源稿 / 唯一事实基准)", "REWRITE (待核查改写稿)", "WORD_DIFF_HINTS (辅助词级差异)"]
    + ERR_COLS
    + ["FAITHFUL", "FACT_SEVERITY", "EDIT_QUALITY_DELTA", "EVIDENCE (不保真或有微瑕/重大缺陷时必填1句证据)"]
)

VALID_ISSUES = [
    "NONE", "MINOR_STYLE", "GRAMMAR_SYNTAX", "COHERENCE_REF",
    "REPETITION", "MARKUP_TYPO_PLACEHOLDER", "LOGIC_CONTRADICTION",
]


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_jsonl_list(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_map(path: Path) -> Dict[str, Dict[str, Any]]:
    return {r["eval_id"]: r for r in load_jsonl_list(path)}


def detect_context_type(text: str) -> str:
    t = text.strip()
    if re.match(r"^(Figure|Fig\.?|Table|Panel)\s*[\dA-Za-z\(\)]*\s*[:\.\-]", t, re.IGNORECASE):
        return "Figure/Table Caption or Visual Summary"
    return "Body Paragraph (Results / Methods Excerpt)"


def compact_word_diff(src: str, rew: str) -> str:
    tok = lambda s: re.findall(r"\S+", s)
    a, b = tok(src), tok(rew)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    chunks: List[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        elif tag == "replace":
            chunks.append(f'REPLACE: "{" ".join(a[i1:i2])}" -> "{" ".join(b[j1:j2])}"')
        elif tag == "delete":
            chunks.append(f'DELETE: "{" ".join(a[i1:i2])}"')
        elif tag == "insert":
            chunks.append(f'INSERT: "{" ".join(b[j1:j2])}"')
    return "\n".join(chunks)


def word_diff_html(src: str, rew: str) -> Tuple[str, str]:
    s_toks = src.split()
    r_toks = rew.split()
    sm = difflib.SequenceMatcher(None, s_toks, r_toks, autojunk=False)
    s_out: List[str] = []
    r_out: List[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        s_seg = html.escape(" ".join(s_toks[i1:i2]))
        r_seg = html.escape(" ".join(r_toks[j1:j2]))
        if tag == "equal":
            s_out.append(s_seg)
            r_out.append(r_seg)
        elif tag == "delete":
            s_out.append(f'<span class="del">{s_seg}</span>')
        elif tag == "insert":
            r_out.append(f'<span class="ins">{r_seg}</span>')
        elif tag == "replace":
            if s_seg:
                s_out.append(f'<span class="del">{s_seg}</span>')
            if r_seg:
                r_out.append(f'<span class="ins">{r_seg}</span>')
    return " ".join(s_out), " ".join(r_out)


def pack_distinct_batches(items: List[Dict[str, Any]], batch_size: int, seed: int) -> List[List[Dict[str, Any]]]:
    """Pack items into batches of size `batch_size` with zero duplicate eval_ids within any batch."""
    rng = random.Random(seed)
    pool = list(items)
    for _ in range(100):
        rng.shuffle(pool)
        n_batches = (len(pool) + batch_size - 1) // batch_size
        buckets: List[List[Dict[str, Any]]] = [[] for _ in range(n_batches)]
        used_eids: List[set] = [set() for _ in range(n_batches)]
        ok = True
        by_eid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for it in pool:
            by_eid[it["eval_id"]].append(it)
        groups = list(by_eid.values())
        rng.shuffle(groups)
        groups.sort(key=len, reverse=True)
        for grp in groups:
            avail = [
                bi for bi in range(n_batches)
                if len(buckets[bi]) < batch_size and grp[0]["eval_id"] not in used_eids[bi]
            ]
            if len(avail) < len(grp):
                ok = False
                break
            rng.shuffle(avail)
            avail.sort(key=lambda bi: len(buckets[bi]))
            for it, bi in zip(grp, avail[:len(grp)]):
                buckets[bi].append(it)
                used_eids[bi].add(it["eval_id"])
        if ok:
            for b in buckets:
                rng.shuffle(b)
                assert len({x["eval_id"] for x in b}) == len(b)
            rng.shuffle(buckets)
            return buckets
    raise RuntimeError("Failed to pack distinct-paper batches")


def materialize_argmax_h() -> List[Dict[str, Any]]:
    """Deterministically materialize all 240 `ours_argmax_h` paragraphs from frozen `md_t12_survivors.json`."""
    t12 = json.loads(T12_PATH.read_text(encoding="utf-8"))
    rf_rows = load_jsonl_list(SRC_FULL)
    assert len(rf_rows) == 240 and len(t12["spans"]) == 240

    records: List[Dict[str, Any]] = []
    for p_i, (st, ed) in enumerate(t12["spans"]):
        ref = rf_rows[p_i]
        orig_p = ref["input_text"]
        assert (ed - st) == ref["meta"]["n_segments"]
        segs_p: List[str] = []
        fbs_p: List[bool] = []
        for si in range(st, ed):
            cs = t12["t12_per_seg"][si]
            if not cs:
                segs_p.append(t12["flat_segs"][si])
                fbs_p.append(True)
            else:
                ih = max(range(len(cs)), key=lambda i: (cs[i]["harm"], -i))
                segs_p.append(cs[ih]["text"])
                fbs_p.append(False)
        joined = " ".join(segs_p).strip()
        n_fb = sum(1 for f in fbs_p if f)
        para_locked = False
        if not audit_econ_rewrite(orig_p, joined, forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption:
            repaired = list(segs_p)
            for loc_s in range(ed - st):
                repaired[loc_s] = t12["flat_segs"][st + loc_s]
                if audit_econ_rewrite(orig_p, " ".join(repaired), forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption:
                    joined = " ".join(repaired).strip()
                    if not fbs_p[loc_s]:
                        n_fb += 1
                    break
            else:
                joined = orig_p
                n_fb = ed - st
                para_locked = True
        assert joined != orig_p.strip(), f"Unexpected full-paragraph identity in argmax H on {ref['eval_id']}"
        assert audit_econ_rewrite(orig_p, joined, forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption
        records.append({
            "eval_id": ref["eval_id"],
            "discipline": ref["discipline"],
            "subset": ref["subset"],
            "input_text": orig_p,
            "output_text": joined,
            "meta": {
                "mode": "ours_argmax_h",
                "n_segments": ed - st,
                "n_rewritten_segments": (ed - st) - n_fb,
                "n_fallback_segments": n_fb,
                "para_safety_locked": para_locked,
                "anchor_density": compute_anchor_density(orig_p),
                "net_change_rate": compute_net_change_rate(orig_p, joined),
            },
        })

    with SRC_MAXH.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return records


def style_header(ws, fill_hex: str = "1F4E78") -> None:
    head_fill = PatternFill("solid", fgColor=fill_hex)
    thin = Side(border_style="thin", color="D9E2EC")
    for c in ws[1]:
        c.font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        c.fill = head_fill
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        c.border = Border(left=thin, right=thin, top=thin, bottom=thin)
    ws.row_dimensions[1].height = 34


def write_pass1_xlsx(items: List[Dict[str, Any]], out_path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Pass1_单文盲评_342"
    ws.append(P1_COLS)
    for it in items:
        ws.append([it["item"], it["context_type"], it["text"], "", "", ""])

    style_header(ws, "1F4E78")
    input_fill = PatternFill("solid", fgColor="FFFBEB")
    thin = Side(border_style="thin", color="E4E7EB")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    ws.column_dimensions["A"].width = 11
    ws.column_dimensions["B"].width = 24
    ws.column_dimensions["C"].width = 88
    ws.column_dimensions["D"].width = 14
    ws.column_dimensions["E"].width = 26
    ws.column_dimensions["F"].width = 44

    for row in ws.iter_rows(min_row=2, max_row=len(items) + 1):
        n_lines = max(4, len(str(row[2].value or "")) // 82 + 2)
        ws.row_dimensions[row[0].row].height = min(280, max(95, n_lines * 17))
        for idx_c, cell in enumerate(row):
            cell.border = border
            if idx_c == 0:
                cell.font = Font(name="Menlo", size=10, bold=True)
                cell.alignment = Alignment(vertical="top", horizontal="center")
            elif idx_c == 2:
                cell.font = Font(name="Georgia", size=11)
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            elif idx_c >= 3:
                cell.fill = input_fill
                cell.font = Font(name="Calibri", size=11)
                cell.alignment = Alignment(wrap_text=True, vertical="top", horizontal="center" if idx_c in (3, 4) else "left")
            else:
                cell.font = Font(name="Calibri", size=10)
                cell.alignment = Alignment(wrap_text=True, vertical="top")

    n_max = len(items) + 1
    dv_score = DataValidation(type="list", formula1='"1,2,3,4"', allow_blank=True)
    dv_issue = DataValidation(type="list", formula1=f'"{",".join(VALID_ISSUES)}"', allow_blank=True)
    ws.add_data_validation(dv_score)
    ws.add_data_validation(dv_issue)
    dv_score.add(f"D2:D{n_max}")
    dv_issue.add(f"E2:E{n_max}")
    ws.freeze_panes = "D2"

    # Sheet 2: Rubric quick reference
    wr = wb.create_sheet("Pass1_1至4分速查准则")
    rubric_rows = [
        ("分值 / 字段", "判定准则（务必先锁死全部 Pass 1，再打开 Pass 2 文件！）"),
        ("4 (直接可发表)", "语法正确、指代清晰、连贯自然，可直接放入主流英文定量期刊发表，无需任何文字修改。此时 PRIMARY_ISSUE 填 NONE，NOTE 留空。"),
        ("3 (轻度编辑可发表)", "整体专业通顺、语义清楚、无阻断硬伤，仅 1-2 处轻微编辑级瑕疵（如复合词缺连字符、漏单个逗号、极轻微措辞生硬或轻度用词重复，10 秒可微调）。NOTE 简明写出问题片段。"),
        ("2 (需实质修改)", "存在明确语言或连贯性缺陷：主谓不一致、漏必需冠词/介词/中心名词、悬垂修饰语、指代断裂、非平行比较错位、无故时态混乱、密集机械重复、错词或局部自相矛盾。NOTE 必填。"),
        ("1 (严重破损)", "无谓语残片、句法崩溃、残留原始 LaTeX 转义符（如 \\%、\\[、\\emph{}）、草稿占位符（Table XX）、数字粘连乱码。NOTE 必填。"),
        ("单段抽取免责", "不因开篇使用常见专业缩写（CI, OR, HR, AUROC, RMSE）、引用图表公式（Fig. 2, Table 3, Eq. 4）或括号/分号空格差异扣分。"),
        ("PRIMARY_ISSUE 枚举", ", ".join(VALID_ISSUES)),
    ]
    for r in rubric_rows:
        wr.append(list(r))
    style_header(wr, "2F5597")
    wr.column_dimensions["A"].width = 22
    wr.column_dimensions["B"].width = 105
    for row in wr.iter_rows(min_row=2):
        wr.row_dimensions[row[0].row].height = 42
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="center")
            c.font = Font(name="Calibri", size=11)

    wb.save(out_path)


def write_pass2_xlsx(items: List[Dict[str, Any]], out_path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Pass2_双文核查_333"
    ws.append(P2_COLS)
    for it in items:
        ws.append([it["item"], it["source"], it["rewrite"], it["word_diff_hints"]] + [""] * (len(ERR_COLS) + 4))

    style_header(ws, "1B5E20")
    input_fill = PatternFill("solid", fgColor="F0FDF4")
    err_fill = PatternFill("solid", fgColor="FEF2F2")
    thin = Side(border_style="thin", color="E4E7EB")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    ws.column_dimensions["A"].width = 11
    ws.column_dimensions["B"].width = 62
    ws.column_dimensions["C"].width = 62
    ws.column_dimensions["D"].width = 36
    for j in range(5, 5 + len(ERR_COLS)):
        ws.column_dimensions[ws.cell(1, j).column_letter].width = 10
    ws.column_dimensions[ws.cell(1, 15).column_letter].width = 12  # FAITHFUL
    ws.column_dimensions[ws.cell(1, 16).column_letter].width = 15  # FACT_SEVERITY
    ws.column_dimensions[ws.cell(1, 17).column_letter].width = 20  # EDIT_QUALITY_DELTA
    ws.column_dimensions[ws.cell(1, 18).column_letter].width = 48  # EVIDENCE

    for row in ws.iter_rows(min_row=2, max_row=len(items) + 1):
        n_lines = max(5, max(len(str(row[1].value or "")), len(str(row[2].value or ""))) // 58 + 2)
        ws.row_dimensions[row[0].row].height = min(310, max(120, n_lines * 16))
        for idx_c, cell in enumerate(row):
            cell.border = border
            if idx_c == 0:
                cell.font = Font(name="Menlo", size=10, bold=True)
                cell.alignment = Alignment(vertical="top", horizontal="center")
            elif idx_c in (1, 2):
                cell.font = Font(name="Georgia", size=10.5)
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            elif idx_c == 3:
                cell.font = Font(name="Menlo", size=9, color="334E68")
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            elif 4 <= idx_c < 4 + len(ERR_COLS):
                cell.fill = err_fill
                cell.font = Font(name="Calibri", size=11, bold=True, color="991B1B")
                cell.alignment = Alignment(vertical="top", horizontal="center")
            else:
                cell.fill = input_fill
                cell.font = Font(name="Calibri", size=11)
                cell.alignment = Alignment(wrap_text=True, vertical="top", horizontal="center" if idx_c < 17 else "left")

    n_max = len(items) + 1
    dv_y = DataValidation(type="list", formula1='"Y"', allow_blank=True)
    dv_yn = DataValidation(type="list", formula1='"Y,N"', allow_blank=True)
    dv_sev = DataValidation(type="list", formula1='"NONE,HARD,NUANCE"', allow_blank=True)
    dv_delta = DataValidation(type="list", formula1='"IMPROVED,PRESERVED,MINOR_SLIP,MAJOR_DEFECT"', allow_blank=True)
    ws.add_data_validation(dv_y)
    ws.add_data_validation(dv_yn)
    ws.add_data_validation(dv_sev)
    ws.add_data_validation(dv_delta)
    dv_y.add(f"E2:N{n_max}")
    dv_yn.add(f"O2:O{n_max}")
    dv_sev.add(f"P2:P{n_max}")
    dv_delta.add(f"Q2:Q{n_max}")
    ws.freeze_panes = "E2"

    wr = wb.create_sheet("Pass2_10类错误与净变化准则")
    rubric_rows = [
        ("字段 / 错误码", "判定准则（严格以 SOURCE 为唯一事实基准；原稿自带瑕疵原样保留不算新增缺陷！）"),
        ("E1_NUM", "数值、单位、置信区间端点、p值、样本量或百分比被改写、四舍五入、丢失或编造（等价格式 0.5 vs .5、5% vs 5 percent 不算错）。"),
        ("E2_SIGN", "数值正负号翻转或负号丢失（如 -0.042 -> 0.042）。"),
        ("E3_BIND", "数字都在，但绑定到了错误的变量、亚组、模型或条件（如把双模型共有 OR 仅绑到单变量模型）。"),
        ("E4_DIR", "增减、高低、优劣或正负效应方向反转（如 higher -> lower）。"),
        ("E5_SCOPE", "范围限定、亚组条件、控制变量、基线条件、样本分配或步骤先后顺序丢失/改变（如删去 untreated / excluding / univariate and multivariable）。"),
        ("E6_CAUSE", "因果与相关强度被篡改，或主客体因果方向互换（如 associated with -> causes / drives）。"),
        ("E7_LOC", "图表/列/公式/章节编号、显著性星号（*/**/***）或文献引用错改、错配或丢失。"),
        ("E8_ADD", "凭空新增 SOURCE 未提及的实证结果、数值、机制解释或限定条件。"),
        ("E9_OMIT", "漏掉 SOURCE 中明确报告的实质性结果、对比或独立前提。"),
        ("E10_HEDGE", "统计显著性或认识论语气被篡改（如把 Methods 预设显著性标准写成已观测到的显著结果，或无检验支撑拔高为 significantly，或删去 significant）。"),
        ("硬逻辑自检", "任一 E1..E10 填 Y <=> FAITHFUL 必须填 N 且 FACT_SEVERITY 填 HARD/NUANCE 且 EDIT_QUALITY_DELTA 必须填 MAJOR_DEFECT；E1..E10 全空 <=> FAITHFUL=Y 且 FACT_SEVERITY=NONE。"),
        ("EDIT_QUALITY_DELTA", "IMPROVED（保真且修复原稿语病、表达更自然）| PRESERVED（保真且未引入任何新缺陷；原稿自带拼写/标记瑕疵原样保留记为 PRESERVED）| MINOR_SLIP（保真但新引入1-2处轻微措辞/标点/轻度重复微瑕）| MAJOR_DEFECT（不保真，或虽保真但新引入残片、指代断裂、主谓不一致、漏冠词、首现缩写丢全称、新引入原始LaTeX等阻断硬伤）。"),
        ("EVIDENCE", "凡 FAITHFUL=N 或 EDIT_QUALITY_DELTA 为 MINOR_SLIP / MAJOR_DEFECT 时，必填 1 句具体 SOURCE vs REWRITE 证据片段。"),
    ]
    for r in rubric_rows:
        wr.append(list(r))
    style_header(wr, "1B5E20")
    wr.column_dimensions["A"].width = 24
    wr.column_dimensions["B"].width = 108
    for row in wr.iter_rows(min_row=2):
        wr.row_dimensions[row[0].row].height = 38
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="center")
            c.font = Font(name="Calibri", size=11)

    wb.save(out_path)


def write_pass1_html(items: List[Dict[str, Any]], out_path: Path) -> None:
    cards: List[str] = []
    for it in items:
        iid = html.escape(it["item"])
        ctype = html.escape(it["context_type"])
        txt = html.escape(it["text"])
        cards.append(f"""
        <section class="card" id="{iid}" data-id="{iid}">
          <div class="card-head">
            <div><span class="badge">{iid}</span> <span class="ctx">{ctype}</span></div>
            <label class="done-toggle"><input type="checkbox" data-check="{iid}"> 已在 Pass 1 Excel 填完</label>
          </div>
          <div class="pane-body">{txt}</div>
        </section>""")
    n_tot = len(items)
    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Wave 2 Pass 1 单文独立质量盲评阅读器（W1_0001–W1_{n_tot:04d}）</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif; background: #F5F7FA; color: #1F2937; line-height: 1.65; }}
  .topbar {{ position: sticky; top: 0; z-index: 20; background: #FFFFFFF2; backdrop-filter: blur(8px); border-bottom: 1px solid #D9E2EC; padding: 12px 24px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }}
  .topbar h1 {{ font-size: 16px; color: #102A43; }}
  .controls {{ display: flex; align-items: center; gap: 10px; }}
  .controls input[type=text] {{ padding: 5px 10px; border: 1px solid #BCCCDC; border-radius: 6px; width: 160px; }}
  .controls button {{ padding: 5px 11px; border: 1px solid #BCCCDC; border-radius: 6px; background: #FFF; cursor: pointer; font-size: 13px; }}
  .controls button.active {{ background: #1F4E78; color: #FFF; border-color: #1F4E78; }}
  .progress {{ font-weight: 600; color: #1F4E78; }}
  .container {{ max-width: 920px; margin: 18px auto 60px; padding: 0 18px; display: flex; flex-direction: column; gap: 14px; }}
  .legend {{ background: #FFFBEB; border: 1px solid #F59E0B; border-radius: 8px; padding: 10px 14px; font-size: 13px; color: #78350F; }}
  .card {{ background: #FFF; border: 1px solid #D9E2EC; border-radius: 10px; overflow: hidden; }}
  .card.done {{ opacity: 0.68; border-color: #93C5FD; }}
  .card-head {{ background: #F0F4F8; padding: 8px 14px; display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #D9E2EC; }}
  .badge {{ font-weight: 700; font-family: ui-monospace, Menlo, monospace; font-size: 14px; color: #102A43; background: #DDEBF7; padding: 2px 9px; border-radius: 5px; }}
  .ctx {{ font-size: 12px; color: #486581; margin-left: 8px; }}
  .done-toggle {{ font-size: 13px; color: #334E68; cursor: pointer; display: flex; align-items: center; gap: 6px; }}
  .pane-body {{ padding: 16px 20px; font-family: Georgia, "Times New Roman", serif; font-size: 15.5px; line-height: 1.76; white-space: pre-wrap; }}
</style>
</head>
<body>
<div class="topbar">
  <h1>Wave 2 Pass 1 单文独立质量盲评阅读器（共 {n_tot} 段）</h1>
  <div class="controls">
    <span class="progress" id="prog">已完成 0 / {n_tot}</span>
    <input type="text" id="jump" placeholder="跳转如 W1_0042" />
    <button id="filterTodo">仅看未完成</button>
  </div>
</div>
<div class="container">
  <div class="legend">
    <strong>第一阶段隔离纪律：</strong> 请务必在<strong>未打开任何 Pass 2 文件</strong>的前提下，先独立完成并保存本人对应的 <code>01_Pass1_单文独立质量盲评_342段_RaterX.xlsx</code>（1–4 分），再进入 Pass 2。
  </div>
  {"".join(cards)}
</div>
<script>
const KEY = "acl2027_v3_wave2_p1_done";
let done = JSON.parse(localStorage.getItem(KEY) || "{{}}");
let onlyTodo = false;
function render() {{
  let cnt = 0;
  document.querySelectorAll(".card").forEach(c => {{
    const ok = !!done[c.dataset.id];
    if (ok) cnt++;
    c.classList.toggle("done", ok);
    c.querySelector("input[type=checkbox]").checked = ok;
    c.style.display = (onlyTodo && ok) ? "none" : "";
  }});
  document.getElementById("prog").textContent = `已完成 ${{cnt}} / {n_tot}`;
}}
document.querySelectorAll("input[data-check]").forEach(cb => cb.addEventListener("change", () => {{
  done[cb.dataset.check] = cb.checked;
  localStorage.setItem(KEY, JSON.stringify(done));
  render();
}}));
document.getElementById("filterTodo").addEventListener("click", e => {{
  onlyTodo = !onlyTodo;
  e.target.classList.toggle("active", onlyTodo);
  render();
}});
document.getElementById("jump").addEventListener("keydown", e => {{
  if (e.key === "Enter") {{
    const el = document.getElementById(e.target.value.trim().toUpperCase());
    if (el) el.scrollIntoView({{ behavior: "smooth", block: "start" }});
  }}
}});
render();
</script>
</body>
</html>"""
    out_path.write_text(doc, encoding="utf-8")


def write_pass2_html(items: List[Dict[str, Any]], out_path: Path) -> None:
    cards: List[str] = []
    for it in items:
        s_h, r_h = word_diff_html(it["source"], it["rewrite"])
        iid = html.escape(it["item"])
        cards.append(f"""
        <section class="card" id="{iid}" data-id="{iid}">
          <div class="card-head">
            <span class="badge">{iid}</span>
            <label class="done-toggle"><input type="checkbox" data-check="{iid}"> 已在 Pass 2 Excel 填完</label>
          </div>
          <div class="grid">
            <div class="pane">
              <div class="pane-title">SOURCE（输入源稿 / 唯一事实参照基准）</div>
              <div class="pane-body">{s_h}</div>
            </div>
            <div class="pane">
              <div class="pane-title">REWRITE（改写稿 / 待核查事实与语言净变化）</div>
              <div class="pane-body">{r_h}</div>
            </div>
          </div>
        </section>""")
    n_tot = len(items)
    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Wave 2 Pass 2 双文红绿差异对照阅读器（W2_0001–W2_{n_tot:04d}）</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif; background: #F5F7FA; color: #1F2937; line-height: 1.65; }}
  .topbar {{ position: sticky; top: 0; z-index: 20; background: #FFFFFFF2; backdrop-filter: blur(8px); border-bottom: 1px solid #D9E2EC; padding: 12px 24px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }}
  .topbar h1 {{ font-size: 16px; color: #102A43; }}
  .controls {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
  .controls input[type=text] {{ padding: 5px 10px; border: 1px solid #BCCCDC; border-radius: 6px; width: 160px; }}
  .controls button {{ padding: 5px 11px; border: 1px solid #BCCCDC; border-radius: 6px; background: #FFF; cursor: pointer; font-size: 13px; }}
  .controls button.active {{ background: #1B5E20; color: #FFF; border-color: #1B5E20; }}
  .progress {{ font-weight: 600; color: #1B5E20; }}
  .container {{ max-width: 1260px; margin: 18px auto 60px; padding: 0 18px; display: flex; flex-direction: column; gap: 16px; }}
  .legend {{ background: #FFF; border: 1px solid #D9E2EC; border-radius: 8px; padding: 10px 14px; font-size: 13px; color: #334E68; }}
  .card {{ background: #FFF; border: 1px solid #D9E2EC; border-radius: 10px; overflow: hidden; }}
  .card.done {{ opacity: 0.70; border-color: #A7F3D0; }}
  .card-head {{ background: #F0F4F8; padding: 8px 14px; display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #D9E2EC; }}
  .badge {{ font-weight: 700; font-family: ui-monospace, Menlo, monospace; font-size: 14px; color: #102A43; background: #DCFCE7; padding: 2px 9px; border-radius: 5px; }}
  .done-toggle {{ font-size: 13px; color: #334E68; cursor: pointer; display: flex; align-items: center; gap: 6px; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; }}
  .pane {{ padding: 14px 16px; }}
  .pane:first-child {{ border-right: 1px solid #E4E7EB; }}
  .pane-title {{ font-size: 12px; font-weight: 700; color: #627D98; margin-bottom: 8px; }}
  .pane-body {{ font-family: Georgia, "Times New Roman", serif; font-size: 15px; line-height: 1.72; white-space: pre-wrap; }}
  .del {{ background: #FEE2E2; color: #991B1B; padding: 0 2px; border-radius: 3px; }}
  .ins {{ background: #DCFCE7; color: #166534; padding: 0 2px; border-radius: 3px; }}
  .hide-diff .del, .hide-diff .ins {{ background: transparent; color: inherit; padding: 0; }}
  @media (max-width: 820px) {{ .grid {{ grid-template-columns: 1fr; }} .pane:first-child {{ border-right: none; border-bottom: 1px solid #E4E7EB; }} }}
</style>
</head>
<body>
<div class="topbar">
  <h1>Wave 2 Pass 2 双文红绿差异对照阅读器（共 {n_tot} 对）</h1>
  <div class="controls">
    <span class="progress" id="prog">已完成 0 / {n_tot}</span>
    <input type="text" id="jump" placeholder="跳转如 W2_0042" />
    <button id="toggleDiff">隐藏差异高亮</button>
    <button id="filterTodo">仅看未完成</button>
  </div>
</div>
<div class="container" id="root">
  <div class="legend">
    <strong>第二阶段对照纪律：</strong> 仅在本人 <code>Pass 1</code> Excel 已全部填完并保存后打开本页面！红底为 <code>SOURCE</code> 删除/替换片段，绿底为 <code>REWRITE</code> 新增/替换片段（句序调换也会高亮，请务必通读全文，勿将正常句式重排误判为删增；原稿自带的拼写或标记瑕疵若被原样保留，<code>EDIT_QUALITY_DELTA</code> 记为 <code>PRESERVED</code> 而非新增缺陷）。
  </div>
  {"".join(cards)}
</div>
<script>
const KEY = "acl2027_v3_wave2_p2_done";
let done = JSON.parse(localStorage.getItem(KEY) || "{{}}");
let onlyTodo = false;
function render() {{
  let cnt = 0;
  document.querySelectorAll(".card").forEach(c => {{
    const ok = !!done[c.dataset.id];
    if (ok) cnt++;
    c.classList.toggle("done", ok);
    c.querySelector("input[type=checkbox]").checked = ok;
    c.style.display = (onlyTodo && ok) ? "none" : "";
  }});
  document.getElementById("prog").textContent = `已完成 ${{cnt}} / {n_tot}`;
}}
document.querySelectorAll("input[data-check]").forEach(cb => cb.addEventListener("change", () => {{
  done[cb.dataset.check] = cb.checked;
  localStorage.setItem(KEY, JSON.stringify(done));
  render();
}}));
document.getElementById("toggleDiff").addEventListener("click", e => {{
  const h = document.getElementById("root").classList.toggle("hide-diff");
  e.target.textContent = h ? "显示差异高亮" : "隐藏差异高亮";
}});
document.getElementById("filterTodo").addEventListener("click", e => {{
  onlyTodo = !onlyTodo;
  e.target.classList.toggle("active", onlyTodo);
  render();
}});
document.getElementById("jump").addEventListener("keydown", e => {{
  if (e.key === "Enter") {{
    const el = document.getElementById(e.target.value.trim().toUpperCase());
    if (el) el.scrollIntoView({{ behavior: "smooth", block: "start" }});
  }}
}});
render();
</script>
</body>
</html>"""
    out_path.write_text(doc, encoding="utf-8")


def write_readme(out_path: Path, n_p1: int, n_p2: int) -> None:
    md = f"""# 四学科 240 篇全量 Wave-2 补实验双阶段双人盲评说明

本盲评包用于完成 ACL 2027 论文针对三位审稿人核心判别问题的全量 240 篇同源补实验盲评，全程隐藏全部系统标签、源论文编号与锚点身份，且与第一波主实验保持 **100% 同一量表与两阶段物理隔离**。

## 一、文件清单与严格执行顺序（先锁死 Pass 1，再开启 Pass 2！）

1. **第一步（单文独立质量盲评，共 `{n_p1}` 段，`W1_0001`–`W1_{n_p1:04d}`）**：
   - Rater A 填写：`01_Pass1_单文独立质量盲评_{n_p1}段_RaterA.xlsx`
   - Rater B 填写：`01_Pass1_单文独立质量盲评_{n_p1}段_RaterB.xlsx`
   - 辅助阅读器：`03_Pass1_单文沉浸式阅读器_{n_p1}段.html`
   - **隔离要求**：在本人全部 `{n_p1}` 行 Pass 1 打分完成并保存前，**切勿打开任何 Pass 2 文件**，防止看到源段落或词级差异污染独立语言质量评分。

2. **第二步（双文事实保真与编辑净变化盲评，共 `{n_p2}` 对，`W2_0001`–`W2_{n_p2:04d}`）**：
   - Rater A 填写：`02_Pass2_双文保真与编辑净变化盲评_{n_p2}对_RaterA.xlsx`
   - Rater B 填写：`02_Pass2_双文保真与编辑净变化盲评_{n_p2}对_RaterB.xlsx`
   - 辅助红绿差异阅读器：`04_Pass2_双文红绿差异对照阅读器_{n_p2}对.html`

> 每个 Excel 工作簿的**第二个工作表（Sheet 2）**均内置了完整评分细则速查卡，所有枚举列均已配置下拉菜单校验。

## 二、填写自检铁律（避免解盲脚本报错退回）

- **Pass 1（`SCORE (1-4)` / `PRIMARY_ISSUE` / `NOTE`）**：
  - `SCORE = 4` 时：`PRIMARY_ISSUE` 必须填 `NONE`，`NOTE` 留空。
  - `SCORE` 为 `1`、`2` 或 `3` 时：`PRIMARY_ISSUE` 选择最主要的一项问题类别（不得填 `NONE`），`NOTE` 用 1 句简短标出具体问题片段。
- **Pass 2（`E1_NUM..E10_HEDGE` / `FAITHFUL` / `FACT_SEVERITY` / `EDIT_QUALITY_DELTA` / `EVIDENCE`）**：
  - 无错误列留空，触发错误列填 `Y`。
  - **充要绑定**：任一 `E1..E10` 填 `Y` $\\iff$ `FAITHFUL = N` 且 `FACT_SEVERITY` 填 `HARD` 或 `NUANCE` 且 `EDIT_QUALITY_DELTA` 必须填 `MAJOR_DEFECT`。
  - 当 `E1..E10` 全部为空时：`FAITHFUL = Y` 且 `FACT_SEVERITY = NONE`，此时 `EDIT_QUALITY_DELTA` 在 `IMPROVED` / `PRESERVED` / `MINOR_SLIP` / `MAJOR_DEFECT` 中四选一（注意：**原稿 `SOURCE` 自带的拼写或抽取标记瑕疵若在 `REWRITE` 中原样保留，绝不算改写新增缺陷**，无其他新问题时应填 `PRESERVED`）。
  - 凡 `FAITHFUL = N` 或 `EDIT_QUALITY_DELTA` 为 `MINOR_SLIP` / `MAJOR_DEFECT` 时，`EVIDENCE` 必填 1 句话指明具体片段。

## 三、填完后一键校验与解盲统计命令

两位评审员填完各自的两份 Excel（无需移动文件路径，直接在当前目录原地保存）后，运行：

```bash
# 仅检查填写进度与逻辑合法性（不解盲）
./.venv/bin/python3 src/blind_eval/score_v3_wave2_md240.py --check-only

# 全部填完后一键解盲、核验跨波次盲锚一致性并生成 6 条件全量 240 篇配对统计表
./.venv/bin/python3 src/blind_eval/score_v3_wave2_md240.py
```
"""
    out_path.write_text(md, encoding="utf-8")


def main() -> None:
    KEY_W2_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Materialize deterministic `md_ours_argmax_h.jsonl`
    materialize_argmax_h()

    m_full = load_map(SRC_FULL)
    m_s13 = load_map(SRC_S13)
    m_maxh = load_map(SRC_MAXH)
    m_wo = load_map(SRC_WO)
    m_ds = load_map(SRC_DS)
    eids = sorted(m_full.keys())
    assert len(eids) == 240

    # Verify Wave-1 keys exist and index non-anchor Wave-1 items
    k1_w1 = [r for r in json.loads((KEY_W1_DIR / "key_pass1_monadic.json").read_text(encoding="utf-8")) if not r["is_anchor"]]
    k2_w1 = [r for r in json.loads((KEY_W1_DIR / "key_pass2_comparative.json").read_text(encoding="utf-8")) if not r["is_anchor"]]
    w1_p1_by_es = {(r["eval_id"], r["system"]): r["item"] for r in k1_w1}
    w1_p2_by_es = {(r["eval_id"], r["system"]): r["item"] for r in k2_w1}

    # Map every (eval_id, new_system) either to an exact Wave-1 text match (reused!) or to a new Wave-2 evaluation slot
    resolution_map: Dict[str, Dict[str, Any]] = {"ours_argmax_h": {}, "ours_stage1_plus_stage3": {}}
    unique_new_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for e in eids:
        src = m_full[e]["input_text"].strip()
        w1_candidates = [
            ("ours_full", m_full[e]["output_text"].strip()),
            ("ours_wo_critic", m_wo[e]["output_text"].strip()),
            ("inst_deepseek_prompt", m_ds[e]["output_text"].strip()),
            ("unmodified_input", src),
        ]
        for new_sys, m_new in (("ours_argmax_h", m_maxh), ("ours_stage1_plus_stage3", m_s13)):
            assert m_new[e]["input_text"].strip() == src
            txt = m_new[e]["output_text"].strip()
            matched_w1_sys = None
            for w1_sys, w1_txt in w1_candidates:
                if txt == w1_txt:
                    matched_w1_sys = w1_sys
                    break
            if matched_w1_sys is not None:
                resolution_map[new_sys][e] = {
                    "source_wave": "wave1_reuse",
                    "reused_system": matched_w1_sys,
                    "w1_p1_item": w1_p1_by_es[(e, matched_w1_sys)],
                    "w1_p2_item": None if matched_w1_sys == "unmodified_input" else w1_p2_by_es[(e, matched_w1_sys)],
                    "text_sha256": sha256_text(txt),
                }
            else:
                ukey = (e, txt)
                if ukey not in unique_new_by_key:
                    unique_new_by_key[ukey] = {
                        "eval_id": e,
                        "discipline": m_full[e]["discipline"],
                        "subset": m_full[e]["subset"],
                        "systems_sharing": [new_sys],
                        "source": src,
                        "rewrite": txt,
                        "text_sha256": sha256_text(txt),
                    }
                else:
                    unique_new_by_key[ukey]["systems_sharing"].append(new_sys)
                resolution_map[new_sys][e] = {
                    "source_wave": "wave2_new",
                    "text_sha256": sha256_text(txt),
                }

    new_entries = list(unique_new_by_key.values())
    print(f"Unique new (eval_id, text) entries to rate in Wave 2: {len(new_entries)}")
    assert len(new_entries) == 294, f"Expected 294 unique new entries, got {len(new_entries)}"

    # Sample 36 blind cross-wave Wave-1 anchors (9 per Wave-1 condition: stratified across 4 disciplines [2,2,2,3 rotated])
    rng = random.Random(202612228)
    discs = sorted({m_full[e]["discipline"] for e in eids})
    w1_systems = ["unmodified_input", "inst_deepseek_prompt", "ours_wo_critic", "ours_full"]
    cross_wave_anchors: List[Dict[str, Any]] = []
    for s_idx, w1_sys in enumerate(w1_systems):
        for d_idx, disc in enumerate(discs):
            k_pick = 3 if (d_idx == (s_idx % 4)) else 2
            pool_eids = [e for e in eids if m_full[e]["discipline"] == disc]
            picked_eids = rng.sample(pool_eids, k_pick)
            for pe in picked_eids:
                src = m_full[pe]["input_text"].strip()
                txt = {
                    "unmodified_input": src,
                    "inst_deepseek_prompt": m_ds[pe]["output_text"].strip(),
                    "ours_wo_critic": m_wo[pe]["output_text"].strip(),
                    "ours_full": m_full[pe]["output_text"].strip(),
                }[w1_sys]
                cross_wave_anchors.append({
                    "eval_id": pe,
                    "discipline": disc,
                    "subset": m_full[pe]["subset"],
                    "anchor_type": "cross_wave_w1",
                    "w1_system": w1_sys,
                    "w1_p1_item": w1_p1_by_es[(pe, w1_sys)],
                    "w1_p2_item": None if w1_sys == "unmodified_input" else w1_p2_by_es[(pe, w1_sys)],
                    "source": src,
                    "rewrite": txt,
                    "text_sha256": sha256_text(txt),
                })
    assert len(cross_wave_anchors) == 36

    # Sample 12 blind within-Wave-2 duplicate anchors (8 argmax_h [2 per disc] + 4 stage1_plus_stage3 [1 per disc])
    intra_wave2_anchors: List[Dict[str, Any]] = []
    for disc in discs:
        pool_h = [x for x in new_entries if x["discipline"] == disc and "ours_argmax_h" in x["systems_sharing"]]
        pool_s = [x for x in new_entries if x["discipline"] == disc and "ours_stage1_plus_stage3" in x["systems_sharing"]]
        for orig in rng.sample(pool_h, 2) + rng.sample(pool_s, 1):
            intra_wave2_anchors.append({
                "eval_id": orig["eval_id"],
                "discipline": orig["discipline"],
                "subset": orig["subset"],
                "anchor_type": "intra_wave2_dup",
                "orig_systems": list(orig["systems_sharing"]),
                "source": orig["source"],
                "rewrite": orig["rewrite"],
                "text_sha256": orig["text_sha256"],
            })
    assert len(intra_wave2_anchors) == 12

    # Build Pass 1 pool (294 new + 36 cross-wave + 12 intra-wave2 = 342)
    p1_pool: List[Dict[str, Any]] = []
    for x in new_entries:
        p1_pool.append({
            "eval_id": x["eval_id"],
            "discipline": x["discipline"],
            "subset": x["subset"],
            "role": "wave2_primary",
            "systems_sharing": x["systems_sharing"],
            "w1_system": None,
            "w1_p1_item": None,
            "text_sha256": x["text_sha256"],
            "context_type": detect_context_type(x["rewrite"]),
            "text": x["rewrite"],
        })
    for a in cross_wave_anchors:
        p1_pool.append({
            "eval_id": a["eval_id"],
            "discipline": a["discipline"],
            "subset": a["subset"],
            "role": "cross_wave_w1_anchor",
            "systems_sharing": [],
            "w1_system": a["w1_system"],
            "w1_p1_item": a["w1_p1_item"],
            "text_sha256": a["text_sha256"],
            "context_type": detect_context_type(a["rewrite"]),
            "text": a["rewrite"],
        })
    for a in intra_wave2_anchors:
        p1_pool.append({
            "eval_id": a["eval_id"],
            "discipline": a["discipline"],
            "subset": a["subset"],
            "role": "intra_wave2_anchor",
            "systems_sharing": a["orig_systems"],
            "w1_system": None,
            "w1_p1_item": None,
            "text_sha256": a["text_sha256"],
            "context_type": detect_context_type(a["rewrite"]),
            "text": a["rewrite"],
        })
    assert len(p1_pool) == 342

    p1_batches = pack_distinct_batches(p1_pool, batch_size=6, seed=202612225)
    p1_ordered: List[Dict[str, Any]] = []
    idx = 1
    for b in p1_batches:
        for it in b:
            it["item"] = f"W1_{idx:04d}"
            p1_ordered.append(it)
            idx += 1

    # Link intra-wave2 Pass 1 anchors & resolution_map Pass 1 IDs
    primary_p1_by_hash = {(x["eval_id"], x["text_sha256"]): x["item"] for x in p1_ordered if x["role"] == "wave2_primary"}
    for it in p1_ordered:
        if it["role"] == "intra_wave2_anchor":
            it["anchor_of_w2_item"] = primary_p1_by_hash[(it["eval_id"], it["text_sha256"])]
        else:
            it["anchor_of_w2_item"] = None

    # Build Pass 2 pool (294 new + 27 rewritten cross-wave + 12 intra-wave2 = 333; unmodified excluded!)
    p2_pool: List[Dict[str, Any]] = []
    for x in new_entries:
        p2_pool.append({
            "eval_id": x["eval_id"],
            "discipline": x["discipline"],
            "subset": x["subset"],
            "role": "wave2_primary",
            "systems_sharing": x["systems_sharing"],
            "w1_system": None,
            "w1_p2_item": None,
            "text_sha256": x["text_sha256"],
            "source": x["source"],
            "rewrite": x["rewrite"],
            "word_diff_hints": compact_word_diff(x["source"], x["rewrite"]),
        })
    for a in cross_wave_anchors:
        if a["w1_system"] == "unmodified_input":
            continue
        p2_pool.append({
            "eval_id": a["eval_id"],
            "discipline": a["discipline"],
            "subset": a["subset"],
            "role": "cross_wave_w1_anchor",
            "systems_sharing": [],
            "w1_system": a["w1_system"],
            "w1_p2_item": a["w1_p2_item"],
            "text_sha256": a["text_sha256"],
            "source": a["source"],
            "rewrite": a["rewrite"],
            "word_diff_hints": compact_word_diff(a["source"], a["rewrite"]),
        })
    for a in intra_wave2_anchors:
        p2_pool.append({
            "eval_id": a["eval_id"],
            "discipline": a["discipline"],
            "subset": a["subset"],
            "role": "intra_wave2_anchor",
            "systems_sharing": a["orig_systems"],
            "w1_system": None,
            "w1_p2_item": None,
            "text_sha256": a["text_sha256"],
            "source": a["source"],
            "rewrite": a["rewrite"],
            "word_diff_hints": compact_word_diff(a["source"], a["rewrite"]),
        })
    assert len(p2_pool) == 333

    p2_batches = pack_distinct_batches(p2_pool, batch_size=3, seed=202612229)
    p2_ordered: List[Dict[str, Any]] = []
    idx = 1
    for b in p2_batches:
        for it in b:
            it["item"] = f"W2_{idx:04d}"
            assert it["source"].strip() != it["rewrite"].strip(), f"Zero-diff item leaked into Pass 2: {it['item']}"
            p2_ordered.append(it)
            idx += 1

    primary_p2_by_hash = {(x["eval_id"], x["text_sha256"]): x["item"] for x in p2_ordered if x["role"] == "wave2_primary"}
    for it in p2_ordered:
        if it["role"] == "intra_wave2_anchor":
            it["anchor_of_w2_item"] = primary_p2_by_hash[(it["eval_id"], it["text_sha256"])]
        else:
            it["anchor_of_w2_item"] = None

    # Populate Wave-2 item IDs in resolution_map
    for new_sys in ("ours_argmax_h", "ours_stage1_plus_stage3"):
        for e, rec in resolution_map[new_sys].items():
            if rec["source_wave"] == "wave2_new":
                h = rec["text_sha256"]
                rec["w2_p1_item"] = primary_p1_by_hash[(e, h)]
                rec["w2_p2_item"] = primary_p2_by_hash[(e, h)]

    # Save locked hidden keys strictly outside outputs/
    (KEY_W2_DIR / "key_wave2_pass1_monadic.json").write_text(json.dumps(p1_ordered, ensure_ascii=False, indent=2), encoding="utf-8")
    (KEY_W2_DIR / "key_wave2_pass2_comparative.json").write_text(json.dumps(p2_ordered, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "protocol": "v3_wave2_two_pass_full240_controls",
        "n_papers": 240,
        "new_controls": ["ours_argmax_h", "ours_stage1_plus_stage3"],
        "counts": {
            "ours_argmax_h_reused_wave1": sum(1 for v in resolution_map["ours_argmax_h"].values() if v["source_wave"] == "wave1_reuse"),
            "ours_argmax_h_new_wave2": sum(1 for v in resolution_map["ours_argmax_h"].values() if v["source_wave"] == "wave2_new"),
            "ours_stage1_plus_stage3_reused_wave1": sum(1 for v in resolution_map["ours_stage1_plus_stage3"].values() if v["source_wave"] == "wave1_reuse"),
            "ours_stage1_plus_stage3_new_wave2": sum(1 for v in resolution_map["ours_stage1_plus_stage3"].values() if v["source_wave"] == "wave2_new"),
            "unique_new_wave2_items": len(new_entries),
            "cross_wave_w1_anchors_pass1": 36,
            "cross_wave_w1_anchors_pass2": 27,
            "intra_wave2_anchors": 12,
            "pass1_total_rows": len(p1_ordered),
            "pass2_total_rows": len(p2_ordered),
        },
        "resolution_map": resolution_map,
    }
    (KEY_W2_DIR / "manifest_wave2_controls.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # Export blind Excel workbooks & HTML readers to OUT_DIR
    blind_p1 = [{"item": x["item"], "context_type": x["context_type"], "text": x["text"]} for x in p1_ordered]
    blind_p2 = [{"item": x["item"], "source": x["source"], "rewrite": x["rewrite"], "word_diff_hints": x["word_diff_hints"]} for x in p2_ordered]

    write_readme(OUT_DIR / "00_Wave2盲评说明与两阶段准则.md", len(blind_p1), len(blind_p2))
    write_pass1_xlsx(blind_p1, OUT_DIR / f"01_Pass1_单文独立质量盲评_{len(blind_p1)}段_RaterA.xlsx")
    write_pass1_xlsx(blind_p1, OUT_DIR / f"01_Pass1_单文独立质量盲评_{len(blind_p1)}段_RaterB.xlsx")
    write_pass2_xlsx(blind_p2, OUT_DIR / f"02_Pass2_双文保真与编辑净变化盲评_{len(blind_p2)}对_RaterA.xlsx")
    write_pass2_xlsx(blind_p2, OUT_DIR / f"02_Pass2_双文保真与编辑净变化盲评_{len(blind_p2)}对_RaterB.xlsx")
    write_pass1_html(blind_p1, OUT_DIR / f"03_Pass1_单文沉浸式阅读器_{len(blind_p1)}段.html")
    write_pass2_html(blind_p2, OUT_DIR / f"04_Pass2_双文红绿差异对照阅读器_{len(blind_p2)}对.html")

    # Automated zero-leakage verification across all exported text/HTML files
    leak_tokens = ("ours_full", "ours_argmax_h", "stage1_plus_stage3", "ours_wo_critic", "inst_deepseek", "MD_TEST_", "cross_wave_w1", "intra_wave2")
    for p in sorted(OUT_DIR.glob("*")):
        if p.suffix in (".md", ".html"):
            txt = p.read_text(encoding="utf-8")
            for tok in leak_tokens:
                assert tok not in txt, f"LEAK DETECTED ({tok}) in {p.name}!"

    print(json.dumps({"out_dir": str(OUT_DIR), "counts": manifest["counts"], "zero_leak_verified": True}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
