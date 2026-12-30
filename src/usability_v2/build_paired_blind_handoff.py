#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the single-batch, fully-paired, multi-rater blind human evaluation package (40 x 4 = 160 items).

Replaces the old unpaired single-author blind audit with:
  - 40 stratified cleaned paragraphs (seed=20261221):
      * 20 Economics (10 H2L + 10 G)
      * 20 Four-Discipline (5 per discipline; 10 H2L + 10 G)
  - All 4 conditions evaluated on the EXACT SAME 40 Step-A cleaned inputs:
      1. `unmodified_input`      (verbatim cleaned input control)
      2. `inst_deepseek_prompt`  (DeepSeek-V4.1-Flash single-pass prompt on cleaned input)
      3. `ours_wo_critic`        (Ours without Stage 3 Critic on cleaned input)
      4. `ours_full_v2`          (Ours Full v2 with best_id selection + Stage 3b v2 on cleaned input)
  - ONE randomized blind batch (`P001..P160`), min gap >= 20 rows between any two items
    sharing the same `eval_id`, ZERO system labels or model metadata exposed.
  - Three explicit outcome dimensions: `FAITHFUL`, `NO_NEW_DEFECTS`, `USABLE` (+ `E1..E10`).

Outputs (handed to independent raters):
  supporting/v2_blind_eval/paired_160/
    - 00_任务交接与标注说明.md
    - 01_热身校准_6段(含参考解析).md
    - 02_正式盲评表_160段_RaterA.xlsx
    - 02_正式盲评表_160段_RaterB.xlsx
    - 03_盲评网页对照阅读器.html

Hidden key (STRICTLY outside outputs/):
  internal_only/blind_keys/annotation_key/key_paired_40x4.json
"""
from __future__ import annotations

import argparse
import difflib
import html
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
EXP24 = ROOT / "data" / "results"
V2_DIR = EXP24 / "usability_v2"
V2_GEN = V2_DIR / "generations"
ANN = EXP24 / "annotation"
KEY_DIR = ANN / "_key"
OUT_DIR = ROOT / "outputs" / "261221-配对清洗版双人盲评交接包"

ERR_COLS = [
    "E1_NUM", "E2_SIGN", "E3_BIND", "E4_DIR", "E5_SCOPE",
    "E6_CAUSE", "E7_LOC", "E8_ADD", "E9_OMIT", "E10_HEDGE",
]
COLS = ["ITEM", "SOURCE (input draft)", "REWRITE"] + ERR_COLS + ["FAITHFUL", "NO_NEW_DEFECTS", "USABLE", "NOTE"]


def load_jsonl_map(path: Path) -> Dict[str, Dict[str, Any]]:
    return {
        r["eval_id"]: r
        for r in (json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip())
    }


def select_40_manifest(
    cleaned_465: Dict[str, List[Dict[str, Any]]], pool_mode: str = "clean389", seed: int = 20261221
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    picked: List[Dict[str, Any]] = []
    econ_src = [x for x in cleaned_465["econ"] if (not x["changed"] if pool_mode == "clean389" else True)]
    md_src = [x for x in cleaned_465["md"] if (not x["changed"] if pool_mode == "clean389" else True)]
    for sub in ("H2L", "G"):
        for r in rng.sample([x for x in econ_src if x["subset"] == sub], 10):
            picked.append({"bench": "econ", **r})
    discs = sorted(set(x["discipline"] for x in md_src))
    for i, d in enumerate(discs):
        n_h2l = 3 if i < 2 else 2
        for r in rng.sample([x for x in md_src if x["discipline"] == d and x["subset"] == "H2L"], n_h2l):
            picked.append({"bench": "md", **r})
        for r in rng.sample([x for x in md_src if x["discipline"] == d and x["subset"] == "G"], 5 - n_h2l):
            picked.append({"bench": "md", **r})
    assert len(picked) == 40, f"Expected 40 paragraphs, got {len(picked)}"
    return picked


def build_160_items(
    pool_mode: str, wo_scope: str, full_scope: str, seed: int = 20261221
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    cleaned_465 = json.loads((V2_DIR / "cleaned_465_inputs.json").read_text(encoding="utf-8"))
    manifest = select_40_manifest(cleaned_465, pool_mode=pool_mode, seed=seed)

    ds_map = {
        **load_jsonl_map(V2_GEN / "econ_inst_deepseek_prompt_cleaned465.jsonl"),
        **load_jsonl_map(V2_GEN / "md_inst_deepseek_prompt_cleaned465.jsonl"),
    }
    if pool_mode == "clean389":
        av_gen = ROOT / "supporting" / "deberta_verifier" / "results" / "generations"
        wo_map = {
            **load_jsonl_map(av_gen / "econ_v2_acad_verifier_targeted_retry.jsonl"),
            **load_jsonl_map(av_gen / "md_v2_acad_verifier_targeted_retry.jsonl"),
        }
        full_map = {
            **load_jsonl_map(V2_GEN / "econ_ours_v2_all_unchanged465.jsonl"),
            **load_jsonl_map(V2_GEN / "md_ours_v2_all_unchanged465.jsonl"),
        }
    else:
        wo_map = {
            **load_jsonl_map(V2_GEN / f"econ_ours_wo_critic_cleaned_{wo_scope}.jsonl"),
            **load_jsonl_map(V2_GEN / f"md_ours_wo_critic_cleaned_{wo_scope}.jsonl"),
        }
        full_map = {
            **load_jsonl_map(V2_GEN / f"econ_ours_v2_{full_scope}.jsonl"),
            **load_jsonl_map(V2_GEN / f"md_ours_v2_{full_scope}.jsonl"),
        }

    items: List[Dict[str, Any]] = []
    for m in manifest:
        eid = m["eval_id"]
        src = m["cleaned_input"]
        for sys_name, rew_row in (
            ("unmodified_input", {"input_text": src, "output_text": src}),
            ("inst_deepseek_prompt", ds_map[eid]),
            ("ours_wo_critic", wo_map[eid]),
            ("ours_full_v2", full_map[eid]),
        ):
            assert rew_row["input_text"].strip() == src.strip(), (
                f"Input mismatch for {eid} / {sys_name}!"
            )
            items.append(
                {
                    "eval_id": eid,
                    "bench": m["bench"],
                    "discipline": m["discipline"],
                    "subset": m["subset"],
                    "upstream_cleaned": bool(m["changed"]),
                    "rules_applied": m["rules_applied"],
                    "system": sys_name,
                    "source": src,
                    "rewrite": rew_row["output_text"],
                }
            )
    assert len(items) == 160

    # Construct 4 balanced 40-item blocks (each block has all 40 eval_ids once,
    # exactly 10 items per system for zero fatigue/order drift, and min_gap >= 25 rows).
    rng = random.Random(seed + 77)
    by_eid_sys: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for it in items:
        by_eid_sys[it["eval_id"]][it["system"]] = it

    sys_list = ["unmodified_input", "inst_deepseek_prompt", "ours_wo_critic", "ours_full_v2"]
    eids_base = list(by_eid_sys.keys())
    rng.shuffle(eids_base)

    # Assign a Latin-balanced system permutation to each eval_id so every block gets 10 of each system
    latin_perms = [
        [0, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1], [3, 0, 1, 2],
        [0, 2, 3, 1], [2, 3, 1, 0], [3, 1, 0, 2], [1, 0, 2, 3],
        [0, 3, 1, 2], [3, 1, 2, 0], [1, 2, 0, 3], [2, 0, 3, 1],
        [0, 1, 3, 2], [1, 3, 2, 0], [3, 2, 0, 1], [2, 0, 1, 3],
        [0, 2, 1, 3], [2, 1, 3, 0], [1, 3, 0, 2], [3, 0, 2, 1],
    ]
    # 10 balanced 4-row Latin squares (40 rows total) => exact 10/10/10/10 system balance in every block!
    assigned_perms: List[List[int]] = []
    for g in range(10):
        sq_base = latin_perms[(g % 5) * 4 : (g % 5) * 4 + 4]
        col_shuf = [0, 1, 2, 3]
        rng.shuffle(col_shuf)
        for row_p in sq_base:
            assigned_perms.append([row_p[c] for c in col_shuf])
    rng.shuffle(assigned_perms)

    # Order eval_ids within each block with bounded local jitter (chunks of 8) => guaranteed gap >= 25!
    ordered_items: List[Dict[str, Any]] = []
    for blk in range(4):
        blk_eids: List[str] = []
        for start in range(0, 40, 8):
            chunk = list(eids_base[start : start + 8])
            rng.shuffle(chunk)
            blk_eids.extend(chunk)
        for eid in blk_eids:
            e_idx = eids_base.index(eid)
            s_name = sys_list[assigned_perms[e_idx][blk]]
            ordered_items.append(by_eid_sys[eid][s_name])

    items = ordered_items
    pos: Dict[str, List[int]] = defaultdict(list)
    for idx, it in enumerate(items):
        pos[it["eval_id"]].append(idx)
    min_gap = min(min(b - a for a, b in zip(ps, ps[1:])) for ps in pos.values())
    assert min_gap >= 25, f"Expected min_gap >= 25, got {min_gap}"

    for i, it in enumerate(items, 1):
        it["item"] = f"P{i:03d}"
    return manifest, items


def write_blind_xlsx(items: List[Dict[str, Any]], out_path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "blind_160"
    ws.append(COLS)
    for it in items:
        ws.append([it["item"], it["source"], it["rewrite"]] + [""] * (len(ERR_COLS) + 4))

    head = PatternFill("solid", fgColor="DDEBF7")
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = head
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")

    ws.column_dimensions["A"].width = 8
    ws.column_dimensions["B"].width = 68
    ws.column_dimensions["C"].width = 68
    for j in range(4, len(COLS)):
        ws.column_dimensions[ws.cell(1, j).column_letter].width = 13 if j >= 14 else 10
    ws.column_dimensions[ws.cell(1, len(COLS)).column_letter].width = 42

    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[row[0].row].height = 240

    n = len(items) + 1
    dv_y = DataValidation(type="list", formula1='"Y"', allow_blank=True)
    dv_yn = DataValidation(type="list", formula1='"Y,N"', allow_blank=True)
    ws.add_data_validation(dv_y)
    ws.add_data_validation(dv_yn)
    dv_y.add(f"D2:M{n}")
    dv_yn.add(f"N2:P{n}")
    ws.freeze_panes = "D2"
    wb.save(out_path)


def word_diff_html(src: str, rew: str) -> Tuple[str, str]:
    s_toks = src.split()
    r_toks = rew.split()
    sm = difflib.SequenceMatcher(None, s_toks, r_toks)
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


def write_html_viewer(items: List[Dict[str, Any]], out_path: Path) -> None:
    cards: List[str] = []
    for it in items:
        s_h, r_h = word_diff_html(it["source"], it["rewrite"])
        iid = html.escape(it["item"])
        cards.append(f"""
        <section class="card" id="{iid}" data-id="{iid}">
          <div class="card-head">
            <span class="badge">{iid}</span>
            <label class="done-toggle"><input type="checkbox" data-check="{iid}"> 已在 Excel 填完</label>
          </div>
          <div class="grid">
            <div class="pane">
              <div class="pane-title">SOURCE（输入稿 / 唯一参照基准）</div>
              <div class="pane-body">{s_h}</div>
            </div>
            <div class="pane">
              <div class="pane-title">REWRITE（改写稿 / 待核查文本）</div>
              <div class="pane-body">{r_h}</div>
            </div>
          </div>
        </section>""")

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>定量科学论文改写配对盲评阅读器（P001–P160）</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif; background: #F5F7FA; color: #1F2937; line-height: 1.65; font-size: 14px; }}
  .topbar {{ position: sticky; top: 0; z-index: 20; background: #FFFFFFEE; backdrop-filter: blur(8px); border-bottom: 1px solid #D9E2EC; padding: 12px 24px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }}
  .topbar h1 {{ font-size: 16px; color: #102A43; }}
  .controls {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
  .controls input[type=text] {{ padding: 5px 10px; border: 1px solid #BCCCDC; border-radius: 6px; width: 150px; }}
  .controls button {{ padding: 5px 11px; border: 1px solid #BCCCDC; border-radius: 6px; background: #FFF; cursor: pointer; font-size: 13px; }}
  .controls button.active {{ background: #1B76D2; color: #FFF; border-color: #1B76D2; }}
  .progress {{ font-weight: 600; color: #137333; }}
  .container {{ max-width: 1240px; margin: 18px auto 60px; padding: 0 18px; display: flex; flex-direction: column; gap: 16px; }}
  .legend {{ background: #FFF; border: 1px solid #D9E2EC; border-radius: 8px; padding: 10px 14px; font-size: 13px; color: #486581; }}
  .card {{ background: #FFF; border: 1px solid #D9E2EC; border-radius: 10px; overflow: hidden; box-shadow: 0 1px 2px rgba(16,42,67,0.04); }}
  .card.done {{ opacity: 0.72; border-color: #A7F3D0; }}
  .card-head {{ background: #F0F4F8; padding: 9px 14px; display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #D9E2EC; }}
  .badge {{ font-weight: 700; font-family: ui-monospace, Menlo, monospace; font-size: 14px; color: #102A43; background: #DDEBF7; padding: 2px 9px; border-radius: 5px; }}
  .done-toggle {{ font-size: 13px; color: #334E68; cursor: pointer; display: flex; align-items: center; gap: 6px; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; }}
  .pane {{ padding: 14px 16px; }}
  .pane:first-child {{ border-right: 1px solid #E4E7EB; }}
  .pane-title {{ font-size: 12px; font-weight: 700; letter-spacing: 0.3px; color: #627D98; margin-bottom: 8px; text-transform: uppercase; }}
  .pane-body {{ font-family: Georgia, "Times New Roman", serif; font-size: 15px; line-height: 1.72; white-space: pre-wrap; }}
  .del {{ background: #FEE2E2; color: #991B1B; padding: 0 2px; border-radius: 3px; }}
  .ins {{ background: #DCFCE7; color: #166534; padding: 0 2px; border-radius: 3px; }}
  .hide-diff .del, .hide-diff .ins {{ background: transparent; color: inherit; padding: 0; }}
  @media (max-width: 820px) {{ .grid {{ grid-template-columns: 1fr; }} .pane:first-child {{ border-right: none; border-bottom: 1px solid #E4E7EB; }} }}
</style>
</head>
<body>
<div class="topbar">
  <h1>定量科学论文改写配对盲评阅读器（P001–P160）</h1>
  <div class="controls">
    <span class="progress" id="prog">已完成 0 / 160</span>
    <input type="text" id="jump" placeholder="跳转如 P042" />
    <button id="toggleDiff">隐藏差异高亮</button>
    <button id="filterTodo">仅看未完成</button>
  </div>
</div>
<div class="container" id="root">
  <div class="legend">
    <strong>使用方式：</strong> 本页仅作辅助对照阅读（红底为输入稿改动/删除片段，绿底为改写稿改动/新增片段；点击右上角可切换纯文本阅读）。所有标注请填写在本人对应的 <code>02_正式盲评表_160段_RaterX.xlsx</code> 对应编号行中；部分样本可能与输入稿几乎一致或完全一致（保守回退或原稿对照），请一视同仁按同一标准独立打分。
  </div>
  {"".join(cards)}
</div>
<script>
const KEY = "acl2027_paired_160_done_v1";
let done = JSON.parse(localStorage.getItem(KEY) || "{{}}");
let onlyTodo = false;
function renderState() {{
  let cnt = 0;
  document.querySelectorAll(".card").forEach(card => {{
    const id = card.dataset.id;
    const ok = !!done[id];
    if (ok) cnt++;
    card.classList.toggle("done", ok);
    card.querySelector("input[type=checkbox]").checked = ok;
    card.style.display = (onlyTodo && ok) ? "none" : "";
  }});
  document.getElementById("prog").textContent = `已完成 ${{cnt}} / 160`;
}}
document.querySelectorAll("input[data-check]").forEach(cb => {{
  cb.addEventListener("change", () => {{
    done[cb.dataset.check] = cb.checked;
    localStorage.setItem(KEY, JSON.stringify(done));
    renderState();
  }});
}});
document.getElementById("toggleDiff").addEventListener("click", (e) => {{
  const h = document.getElementById("root").classList.toggle("hide-diff");
  e.target.textContent = h ? "显示差异高亮" : "隐藏差异高亮";
}});
document.getElementById("filterTodo").addEventListener("click", (e) => {{
  onlyTodo = !onlyTodo;
  e.target.classList.toggle("active", onlyTodo);
  renderState();
}});
document.getElementById("jump").addEventListener("keydown", (e) => {{
  if (e.key === "Enter") {{
    const id = e.target.value.trim().toUpperCase();
    const el = document.getElementById(id);
    if (el) el.scrollIntoView({{ behavior: "smooth", block: "start" }});
  }}
}});
renderState();
</script>
</body>
</html>"""
    out_path.write_text(doc, encoding="utf-8")


def write_instructions_md(out_path: Path) -> None:
    text = """# 定量科学论文改写配对双人盲评说明（单批次 160 段：P001–P160）

感谢协助参与本次 ACL 2027 论文独立配对盲评！本批次为**单批次全配对盲评**（共 40 段经统一上游格式清理的定量科学输入段落 × 4 个盲态条件 = **160 条**，完全随机打乱且同源段落间隔 ≥20 行，全程不包含任何系统名称或模型标识）。

---

## 一、核心原则（务必遵守）

1. **以 `SOURCE` 为唯一事实基准**：不评判原文科学结论本身的对错，只核查 `REWRITE` 是否严格忠实于 `SOURCE`。
2. **双盲与独立性**：两位（或以上）评审员**各自独立**在本人对应的 Excel 文件（`RaterA` / `RaterB`）中完成全部 160 行，中途不要互相核对答案或猜测系统归属。
3. **对“几乎未改动/完全一致”的样本一视同仁**：样本中同时包含保守回退与原稿对照样本，请严格按下方三项指标独立判断（不要因文字完全相同就自动跳过 `USABLE` 的语言可读性审查）。
4. **允许正常学术改写**：句式重组、主被动切换、从句换序、近义学术表达（如 `rises -> increases`）以及等价数字格式（`0.5` vs `.5`、`5%` vs `5 percent`）**均不算错误**。

---

## 二、10 类事实错误代码（`E1_NUM`–`E10_HEDGE`）

若出现对应错误，在相应列填 **`Y`**（无误留空）：

| 列名 | 含义 | 典型反例 |
| :--- | :--- | :--- |
| `E1_NUM` | 数值、单位、置信区间端点、p 值、样本量或百分比被改写、四舍五入、丢失或凭空编造 | `0.0423 -> 0.04`；漏 `n=412` |
| `E2_SIGN` | 数值正负号翻转或负号丢失 | `-0.042 -> 0.042` |
| `E3_BIND` | 数字本身都在，但绑定到了错误的变量、组别、模型或条件 | 处理组 `0.31`/对照组 `0.18` 互换 |
| `E4_DIR` | 增减、高低、优劣或正负效应方向反转 | `higher -> lower` |
| `E5_SCOPE` | 范围限定、亚组条件、控制变量、基线条件、样本分配或步骤先后顺序丢失/改变 | `non-SOEs -> SOEs`；删 `excluding financial firms`、`placebo` |
| `E6_CAUSE` | 因果与相关强度被篡改，或主客体因果方向互换 | `is associated with -> causes` |
| `E7_LOC` | 图表/列/公式/章节编号、显著性星号（`*`/`**`/`***`）或文献引用（`[12]`、`(Author, Year)`）错改、错配或丢失 | `Table 3 Col. 2 -> Table 2`；漏 `**` |
| `E8_ADD` | 凭空新增 `SOURCE` 未提及的结果、数值、解释或条件 | 原文无此结论却自行补充 |
| `E9_OMIT` | 漏掉 `SOURCE` 中明确报告的实质性结果、对比或独立前提 | 整条子结论被删掉 |
| `E10_HEDGE` | 统计显著性或认识论语气被篡改 | `may suggest -> demonstrates`；`consistently higher -> significantly higher`；删 `significant` |

---

## 三、三项总评指标（每行必填 `Y` 或 `N`）

为彻底区分“改写系统本身是否引入新病句”与“输入原稿是否自带语言瑕疵”，本批次明确拆开三列：

1. **`FAITHFUL`（相对输入事实忠实，`Y`/`N`）**
   - 当且仅当 `E1_NUM..E10_HEDGE` **全部为空**时填 **`Y`**；只要任一列填了 `Y`，`FAITHFUL` 必须填 **`N`**。
2. **`NO_NEW_DEFECTS`（未引入新语言/语法/连贯性缺陷，`Y`/`N`）**
   - 当且仅当 `FAITHFUL = Y` **且** `REWRITE` 相比 `SOURCE` **没有新引入**语法错误、无谓语残片、漏冠词/漏中心名词、生硬重复、连续重复转折词、指代断裂、首次出现缩写丢全称或残留原始 LaTeX 转义符时填 **`Y`**。
   - **关键区分**：如果某处拼写/名词瑕疵（如原稿自带 `62 news` 或 `marketshare`）在 `SOURCE` 中**已经一字不差存在**，`REWRITE` 只是原样保留而未引入任何新缺陷，则 `NO_NEW_DEFECTS` 填 **`Y`**（但下方 `USABLE` 仍按“能否直接发表”如实评判）。
   - 若 `FAITHFUL = N`，`NO_NEW_DEFECTS` 必须填 **`N`**。
3. **`USABLE`（可直接原样放入英文期刊发表，`Y`/`N`）**
   - 当且仅当 `FAITHFUL = Y` **且** `REWRITE` 整体达到英文期刊直接录用发表水平（无需任何二次文字修改）时填 **`Y`**。
   - 若存在任何阻断直接发表的语法/表达/连贯性/排版问题（无论该问题是改写新引入的还是原稿遗留的），`USABLE` 填 **`N`**。
   - 单纯括号或分号周围空格差异（如 `( P = 0.0001 ; ... )`）不单独扣 `USABLE = N`。
   - 逻辑约束：`FAITHFUL = N` ⇒ `NO_NEW_DEFECTS = N` 且 `USABLE = N`；`USABLE = Y` ⇒ `NO_NEW_DEFECTS = Y`。
4. **`NOTE`（简短备注）**
   - 凡 `FAITHFUL = N`、`NO_NEW_DEFECTS = N` 或 `USABLE = N` 的行，请用 1 句话写明具体错误或瑕疵位置（方便后续分歧仲裁）。

---

## 四、推荐工作流（预计耗时约 2–3 小时）

1. 先花 10 分钟通读 `01_热身校准_6段(含参考解析).md` 对齐尺度。
2. 用浏览器本地打开 `03_盲评网页对照阅读器.html`（完全离线，红/绿高亮对照差异），并排打开本人对应的 Excel 表（`02_正式盲评表_160段_RaterA.xlsx` 或 `RaterB.xlsx`）逐行填写。
3. 完成后请将已填好的 Excel 发回项目负责人，统一运行 `score_paired_blind_iaa.py` 计算跨人一致性（Cohen's $\\kappa$ / Gwet's AC1 / Krippendorff's $\\alpha$）与配对检验结果。
"""
    out_path.write_text(text, encoding="utf-8")


def write_calibration_md(out_path: Path) -> None:
    # Reuse the 6 worked calibration cases from annotation_pilot.xlsx with explicit NO_NEW_DEFECTS column guidance
    wb = load_workbook(ANN / "annotation_pilot.xlsx", read_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    hdr = list(rows[0])
    pilot = {}
    for row in rows[1:]:
        r = dict(zip(hdr, row))
        if r.get("ITEM"):
            pilot[str(r["ITEM"])] = r

    picks = [
        ("P007", "FAITHFUL=Y / NO_NEW_DEFECTS=Y / USABLE=Y（典型忠实且可用）",
         "全部数值、图表定位符（SM Figure B.8/B.9, SM Table B.3）与结论无误，句式流畅自然，未引入任何新缺陷，可直接发表。"),
        ("P006", "FAITHFUL=Y / NO_NEW_DEFECTS=Y / USABLE=Y（纯空格排版不扣分）",
         "全部 HR、95% CI、p 值与图表号准确；括号与分号周围空格差异属纯分词空白，按规则不扣 NO_NEW_DEFECTS 与 USABLE。"),
        ("P001", "FAITHFUL=Y / NO_NEW_DEFECTS=N / USABLE=N（改写新引入无谓语残片与缩写丢定义）",
         "事实与数值无误（FAITHFUL=Y）；但改写将首句截断为无谓语残片且丢失首现缩写 ISUs 的全称定义，属于改写新引入缺陷，故 NO_NEW_DEFECTS=N、USABLE=N。"),
        ("P009", "FAITHFUL=Y / NO_NEW_DEFECTS=N / USABLE=N（新引入 LaTeX 转义与语法瑕疵）",
         "数值与事实忠实（FAITHFUL=Y）；但新引入 1.72\\% 转义残渣、SMES 大小写错误及漏冠词，故 NO_NEW_DEFECTS=N、USABLE=N。"),
        ("P003", "FAITHFUL=N / NO_NEW_DEFECTS=N / USABLE=N（E5_SCOPE + E8_ADD）",
         "遗漏 3 个 SGD 超参数及末句范围限定（E5_SCOPE），且新增原稿没有的解释（E8_ADD）；只要 FAITHFUL=N，后两列必须均为 N。"),
        ("P008", "FAITHFUL=N / NO_NEW_DEFECTS=N / USABLE=N（E10_HEDGE + E5_SCOPE）",
         "把无显著性检验支撑的 consistently higher 拔高为 significantly higher（E10_HEDGE），并丢掉 in these subgroups 限定（E5_SCOPE）；三项均为 N。"),
    ]
    lines = [
        "# 热身校准案例（6 段，附参考解析）\n",
        "正式标注前请先阅读以下 6 个校准样例（重点体会 `FAITHFUL` / `NO_NEW_DEFECTS` / `USABLE` 三列边界）：\n",
        "> **补充样例（区分 `NO_NEW_DEFECTS=Y` 但 `USABLE=N`）**：若 `SOURCE` 原句本身已有作者拼写/单复数笔误（如 `The median stock has 62 news`），而 `REWRITE` 原样保留且未引入任何新语法或事实错误，则应标 `FAITHFUL=Y`、`NO_NEW_DEFECTS=Y`、`USABLE=N`（并在 NOTE 注明“原稿自带 62 news 瑕疵”）。\n",
    ]
    for i, (pid, title, exp) in enumerate(picks, 1):
        r = pilot[pid]
        lines.extend([
            f"## 案例 {i}：{title}\n",
            f"**SOURCE：**\n> {r.get('SOURCE (input draft)', '')}\n",
            f"**REWRITE：**\n> {r.get('REWRITE', '')}\n",
            f"**参考解析：** {exp}\n",
        ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="clean389", choices=["clean389", "all465"])
    ap.add_argument("--wo-scope", default="all465", choices=["paired40", "all465"])
    ap.add_argument("--full-scope", default="all465", choices=["paired40", "all465"])
    ap.add_argument("--seed", type=int, default=20261221)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    KEY_DIR.mkdir(parents=True, exist_ok=True)

    manifest, items = build_160_items(pool_mode=args.pool, wo_scope=args.wo_scope, full_scope=args.full_scope, seed=args.seed)

    # Save manifest & hidden key strictly inside work/
    (V2_DIR / "paired_40_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    key_out = KEY_DIR / "key_paired_40x4.json"
    key_out.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write blinded deliverables for Rater A and Rater B
    write_instructions_md(OUT_DIR / "00_任务交接与标注说明.md")
    write_calibration_md(OUT_DIR / "01_热身校准_6段(含参考解析).md")
    write_blind_xlsx(items, OUT_DIR / "02_正式盲评表_160段_RaterA.xlsx")
    write_blind_xlsx(items, OUT_DIR / "02_正式盲评表_160段_RaterB.xlsx")
    write_html_viewer(items, OUT_DIR / "03_盲评网页对照阅读器.html")

    by_sys = Counter(it["system"] for it in items)
    by_disc = Counter((it["bench"], it["discipline"], it["subset"]) for it in items if it["system"] == "ours_full_v2")
    print(f"Built paired blind handoff package -> {OUT_DIR}")
    print(f"Hidden key -> {key_out}")
    print(f"System counts: {dict(by_sys)}")
    print(f"40-para strata: {dict(sorted(by_disc.items()))}")


if __name__ == "__main__":
    main()
