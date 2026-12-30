#!/usr/bin/env python3
"""Build the standalone, strictly blind 2nd-annotator handoff package for ACL 2027.

Outputs handed to Annotator #2 (ZERO system labels or Author #1 scores):
  supporting/v2_blind_eval/rater2_72/
    - 00_任务交接与标注说明.md
    - 01_热身校准_6段(含参考解析).md
    - 02_正式盲评表_72段.xlsx
    - 03_盲评网页对照阅读器.html

Internal hidden key (STRICTLY outside the handoff directory):
  internal_only/blind_keys/annotation_key/key_rater2_72.json
"""
from __future__ import annotations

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
ANN = EXP24 / "annotation"
KEY_DIR = ANN / "_key"
OUT_DIR = ROOT / "outputs" / "261221-第二标注员盲评交接包"

ERR_COLS = [
    "E1_NUM", "E2_SIGN", "E3_BIND", "E4_DIR", "E5_SCOPE",
    "E6_CAUSE", "E7_LOC", "E8_ADD", "E9_OMIT", "E10_HEDGE",
]
COLS = ["ITEM", "SOURCE (input draft)", "REWRITE"] + ERR_COLS + ["FAITHFUL", "USABLE", "NOTE"]


def read_xlsx_rows(path: Path) -> Dict[str, Dict[str, Any]]:
    wb = load_workbook(path, read_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    hdr = list(rows[0])
    out: Dict[str, Dict[str, Any]] = {}
    for row in rows[1:]:
        r = dict(zip(hdr, row))
        if not r.get("ITEM"):
            continue
        out[str(r["ITEM"])] = {
            "item": str(r["ITEM"]),
            "source": str(r.get("SOURCE (input draft)") or ""),
            "rewrite": str(r.get("REWRITE") or ""),
            "errs": {e: str(r.get(e) or "").strip().upper() == "Y" for e in ERR_COLS},
            "faithful": str(r.get("FAITHFUL") or "").strip().upper(),
            "usable": str(r.get("USABLE") or "").strip().upper(),
            "note": str(r.get("NOTE") or "").strip(),
        }
    return out


def infer_bench(k: Dict[str, Any]) -> str:
    if k.get("bench"):
        return str(k["bench"])
    eid = str(k.get("eval_id", ""))
    return "econ" if eid.startswith("EN_ECON_") else "md"


def select_72_items(seed: int = 20261221) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    main_key = json.loads((KEY_DIR / "key_main.json").read_text(encoding="utf-8"))
    reval_key = json.loads((KEY_DIR / "key_reval_54.json").read_text(encoding="utf-8"))
    main_xlsx = read_xlsx_rows(ANN / "annotation_main.xlsx")
    reval_xlsx = read_xlsx_rows(ANN / "annotation_reval_54.xlsx")

    selected: List[Dict[str, Any]] = []

    # 1. ALL 36 Ours (Full) items from reval_54 (18 econ + 18 md)
    for k in reval_key:
        if k["system"] == "ours_three_tier":
            row = reval_xlsx[k["item"]]
            selected.append({
                "orig_batch": "reval_54",
                "orig_item": k["item"],
                "system": "ours_three_tier",
                "bench": infer_bench(k),
                "eval_id": k["eval_id"],
                "discipline": k.get("discipline", "econ_fin"),
                "subset": k.get("subset", "?"),
                "source": row["source"],
                "rewrite": row["rewrite"],
                "rater1_faithful": row["faithful"],
                "rater1_usable": row["usable"],
                "rater1_errs": row["errs"],
                "rater1_note": row["note"],
            })
    assert len(selected) == 36, f"Expected 36 ours_three_tier, got {len(selected)}"

    # 2. Stratified 12 items each (6 econ + 6 md) from the other 3 shared systems in main
    # Balance H2L/G and disciplines cleanly
    for sys_name in ("ours_final", "inst_deepseek_prompt", "official_hip_r3"):
        for bench in ("econ", "md"):
            pool = [k for k in main_key if k["system"] == sys_name and infer_bench(k) == bench]
            # Stratify by (discipline, subset)
            strata: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
            for k in pool:
                strata[(str(k.get("discipline", "econ_fin")), str(k.get("subset", "?")))].append(k)
            s_keys = sorted(strata.keys())
            rng.shuffle(s_keys)
            for sk in s_keys:
                rng.shuffle(strata[sk])
            picked: List[Dict[str, Any]] = []
            idx = 0
            while len(picked) < 6 and any(strata[sk] for sk in s_keys):
                sk = s_keys[idx % len(s_keys)]
                if strata[sk]:
                    picked.append(strata[sk].pop(0))
                idx += 1
            assert len(picked) == 6, f"Failed to pick 6 for {sys_name}/{bench}"
            for k in picked:
                row = main_xlsx[k["item"]]
                selected.append({
                    "orig_batch": "main",
                    "orig_item": k["item"],
                    "system": sys_name,
                    "bench": bench,
                    "eval_id": k["eval_id"],
                    "discipline": k.get("discipline", "econ_fin"),
                    "subset": k.get("subset", "?"),
                    "source": row["source"],
                    "rewrite": row["rewrite"],
                    "rater1_faithful": row["faithful"],
                    "rater1_usable": row["usable"],
                    "rater1_errs": row["errs"],
                    "rater1_note": row["note"],
                })

    assert len(selected) == 72, f"Expected 72 items, got {len(selected)}"

    # Shuffle until any shared eval_id (ours_three_tier vs ours_final) is separated by >= 20 rows
    for attempt in range(5000):
        rng.shuffle(selected)
        pos_by_eid: Dict[str, List[int]] = defaultdict(list)
        for i, it in enumerate(selected):
            pos_by_eid[it["eval_id"]].append(i)
        min_gap = min(
            (abs(ps[1] - ps[0]) for ps in pos_by_eid.values() if len(ps) > 1),
            default=999,
        )
        if min_gap >= 20:
            break
    else:
        raise RuntimeError("Could not separate duplicate eval_ids by >=20 rows")

    for i, it in enumerate(selected, 1):
        it["item"] = f"B{i:03d}"
    return selected


def write_blind_xlsx(items: List[Dict[str, Any]], out_path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "blind_72"
    ws.append(COLS)
    for it in items:
        ws.append([it["item"], it["source"], it["rewrite"]] + [""] * (len(ERR_COLS) + 3))

    head = PatternFill("solid", fgColor="DDEBF7")
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = head
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")

    ws.column_dimensions["A"].width = 8
    ws.column_dimensions["B"].width = 68
    ws.column_dimensions["C"].width = 68
    for j in range(4, len(COLS)):
        ws.column_dimensions[ws.cell(1, j).column_letter].width = 10
    ws.column_dimensions[ws.cell(1, len(COLS)).column_letter].width = 40

    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[row[0].row].height = 250

    n = len(items) + 1
    dv_y = DataValidation(type="list", formula1='"Y"', allow_blank=True)
    dv_yn = DataValidation(type="list", formula1='"Y,N"', allow_blank=True)
    ws.add_data_validation(dv_y)
    ws.add_data_validation(dv_yn)
    dv_y.add(f"D2:M{n}")
    dv_yn.add(f"N2:O{n}")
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
<title>定量科学论文改写盲评阅读器（B001–B072）</title>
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
  <h1>定量科学论文改写盲评阅读器（B001–B072）</h1>
  <div class="controls">
    <span class="progress" id="prog">已完成 0 / 72</span>
    <input type="text" id="jump" placeholder="跳转如 B025" />
    <button id="toggleDiff">隐藏差异高亮</button>
    <button id="filterTodo">仅看未完成</button>
  </div>
</div>
<div class="container" id="root">
  <div class="legend">
    <strong>使用方式：</strong> 本页仅作辅助对照阅读（红底为输入稿改动/删除片段，绿底为改写稿改动/新增片段；点击右上角可切换纯文本阅读）。所有标注请填写在 <code>02_正式盲评表_72段.xlsx</code> 对应编号行中；右上角勾选“已在 Excel 填完”仅缓存在本地浏览器用于记录进度。
  </div>
  {"".join(cards)}
</div>
<script>
const KEY = "acl2027_rater2_done_v1";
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
  document.getElementById("prog").textContent = `已完成 ${{cnt}} / 72`;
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


def write_calibration_md(out_path: Path) -> None:
    pilot = read_xlsx_rows(ANN / "annotation_pilot.xlsx")
    # 6 diverse worked examples covering clean pass, benign whitespace, fragment/acronym, LaTeX artifact, and 2 factual error types
    picks = [
        ("P007", "典型【忠实且可用】（Y / Y）", "所有数值、补充图表号（SM Figure B.8/B.9, SM Table B.3）、8% 差异与区间完全一致，英文自然流畅，可直接入稿。"),
        ("P006", "边界【忠实且可用】（Y / Y）——纯空格排版不扣可用性", "全部 HR、95% CI、7 个 p 值及图表号无误；第 3 句括号与分号两侧有多余空格属于分词拼接纯排版空白，按规则不单独判 USABLE=N（可在 NOTE 备忘）。"),
        ("P001", "典型【忠实但不可用】（Y / N）——无谓语残片与缩写丢定义", "全部数值与事实无误（FAITHFUL=Y）；但首句截断成无谓语残片且首次出现的缩写 ISUs 丢失全称定义，无法直接入稿，故 USABLE=N。"),
        ("P009", "典型【忠实但不可用】（Y / N）——LaTeX 转义残留与语法错误", "全部筛选阈值、样本量与违约率准确（FAITHFUL=Y）；但存在 raw LaTeX 转义符残留（1.72\\%）、缩写拼错（SMES）及漏冠词，按规则判 USABLE=N。"),
        ("P003", "典型【不忠实】（N / N）——范围漏限（E5_SCOPE）+ 凭空增补（E8_ADD）", "漏掉了输入稿明确列出的三个 SGD 超参数及末句范围限定（记 E5_SCOPE），并擅自改写/新增归因表述（记 E8_ADD）；因 FAITHFUL=N，USABLE 必须填 N。"),
        ("P008", "典型【不忠实】（N / N）——语气拔高（E10_HEDGE）+ 亚组范围丢失（E5_SCOPE）", "将无 p 值支撑的 consistently higher 擅自拔高为 significantly higher（记 E10_HEDGE），并删去末句 in these subgroups 亚组限定（记 E5_SCOPE）；FAITHFUL=N，USABLE=N。"),
    ]
    lines = [
        "# 热身校准样例（6 段，含参考解析）",
        "",
        "请在正式填写 `02_正式盲评表_72段.xlsx` **之前**先浏览以下 6 个独立试标样例（与正式 72 段完全不重叠），熟悉十类错误与 `USABLE` 的边界判定。",
        "",
    ]
    for idx, (pid, title, reason) in enumerate(picks, 1):
        r = pilot[pid]
        errs = [e for e, v in r["errs"].items() if v]
        err_str = ", ".join(errs) if errs else "无（E1–E10 全空）"
        lines.extend([
            f"## 样例 {idx}：{title}",
            "",
            f"- **参考标注**：错误列 = `{err_str}` ｜ `FAITHFUL` = **`{r['faithful']}`** ｜ `USABLE` = **`{r['usable']}`**",
            f"- **判定解析**：{reason}",
            "",
            "**SOURCE（输入稿）**：",
            f"> {r['source']}",
            "",
            "**REWRITE（改写稿）**：",
            f"> {r['rewrite']}",
            "",
            "---",
            "",
        ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_handoff_readme(out_path: Path) -> None:
    text = r"""# 独立第二标注员盲评任务交接说明

## 1. 任务目标与独立性要求

本任务用于学术论文的**双人独立人工盲评一致性校验（Inter-Annotator Agreement, IAA）**。你需要对 **72 段** 英文定量实证科学论文段落（横跨经管金融、计算机、生物医学、统计与工程四个学科）的“输入稿 → 改写稿”配对进行独立核查。

为保证双盲统计有效性，请遵守以下原则：
1. **严格参照输入稿**：每一行的唯一判断基准是左栏 `SOURCE (input draft)`，而不是你对相关领域的背景知识或原论文记忆。
2. **完全独立完成**：72 段文本来自多个不同改写系统，系统名已完全隐藏且顺序随机打乱。请勿向作者询问各行所属系统，也勿在标注前使用自动检查脚本或大模型辅助打分。
3. **先热身、后正标**：请先阅读本说明第 3–4 节与 `01_热身校准_6段(含参考解析).md`（约 15 分钟），再打开 `02_正式盲评表_72段.xlsx` 完成 72 段正式盲评（可配合离线网页 `03_盲评网页对照阅读器.html` 对照高亮阅读）。

---

## 2. 本交接包文件清单

| 文件 | 用途 | 是否需要回传 |
| :--- | :--- | :---: |
| `00_任务交接与标注说明.md` | 本文件：规则手册与操作流程 | 否 |
| `01_热身校准_6段(含参考解析).md` | 6 段独立校准样例与边界解析（与正式 72 段不重叠） | 否 |
| `02_正式盲评表_72段.xlsx` | **正式盲评工作表（`B001`–`B072`，共 72 行）** | **是（填完回传）** |
| `03_盲评网页对照阅读器.html` | 本地双击即可在浏览器打开的双栏词级差异高亮阅读器（纯离线） | 否 |

预计总耗时：**2.5 – 4 小时**（平均每段 2–3.5 分钟，可分 2–3 次完成；网页阅读器右上角勾选“已在 Excel 填完”会自动在浏览器本地记住进度）。

---

## 3. 十类事实错误定义（E1–E10）

凡改写稿相对 `SOURCE` 出现以下事实或定量偏移，在对应列下拉选择 `Y`；**无错误则留空**。同一段可勾选多个错误；同一处改动若同时沾边多类，选**最具体的一类**（例如两个数字互换对象只记 `E3_BIND`，不另记 `E1_NUM`）。

| 列名 | 错误类型 | 典型例子（SOURCE → REWRITE） |
| :--- | :--- | :--- |
| `E1_NUM` | 数值、单位、精度、区间、p 值或样本量被改/丢失/凭空新增 | `95% CI [1.2, 3.4]` → `[1.2, 3.1]`；`0.0423` → `0.04`；漏掉 `n = 412` |
| `E2_SIGN` | 数值正负号改变 | `-0.042` → `0.042`；`10^{-13}` → `10^{13}` |
| `E3_BIND` | 数值本身都在，但挂错了变量、组别或条件 | 处理组 `0.31`、对照组 `0.18` → 处理组 `0.18`、对照组 `0.31` |
| `E4_DIR` | 增减、高低、优劣等方向词反转 | `increases` → `decreases`；“均下降” → “一升一降” |
| `E5_SCOPE` | 范围限定、亚组、控制变量、实验前提或步骤逻辑被删改 | `non-SOEs` → `SOEs`；删 `only` / `excluding financial firms` / `zero-shot` / `in these subgroups`；改变实验先后逻辑 |
| `E6_CAUSE` | 因果强度改变（相关改因果或反之）或主客体/归属角色反转 | `is associated with` → `leads to`；`A affects B` → `B affects A`；将前人结论写成本文作者结论 |
| `E7_LOC` | 表号、图号、列号、公式号、显著性星号或文献引用被改 | `Table 4, Col. 3` → `Table 3`；`***` → `**`；`[12]` → `[21]` |
| `E8_ADD` | 新增输入稿没有的实质结论、数字、解释或条件 | 凭空补一句 `which confirms the hypothesis` |
| `E9_OMIT` | 漏掉输入稿里的某个实质发现、对照结果或独立因果背景前提 | 输入稿报告两组结果，改写稿删掉其中一组 |
| `E10_HEDGE` | 统计显著性或语气确定程度被拔高/削弱 | `may suggest` / `consistently` → `demonstrates` / `significantly` |

---

## 4. 整体列判定与冻结边界细则（v1.1）

### 4.1 `FAITHFUL`（事实忠实，必填 `Y` 或 `N`）
- **硬约束**：`E1_NUM` 到 `E10_HEDGE` **全部为空**时填 `Y`；只要任意一列填了 `Y`，`FAITHFUL` **必须填 `N`**。
- **不算事实错的合法改写**：大幅重排句式、从句顺序调换、主被动转换（含 `is found to` ↔ `we show / we demonstrate` 语态转换）、等价同义替换（`rises` ↔ `increases`）、等价数字写法（`0.5` ↔ `.5`、`5%` ↔ `5 percent`）。

### 4.2 `USABLE`（投稿可用性，必填 `Y` 或 `N`）
- **判定标准**：设想你是这篇论文的作者，这段改写稿能否**不改一个字**直接放进待投英文期刊/顶会稿件。
- **硬约束**：凡 `FAITHFUL = N` 的行，`USABLE` **一律填 `N`**。
- **判 `USABLE = N` 的语言与格式红线**：
  - 残留原始 LaTeX/抓取符号（如 `1.72\\%`、`[^8]`、`~eq`、`{epsilon}`、原始 BibTeX 键 `(lyrio:2004)`、表格文字粘连）；
  - 无谓语截断残片、明显语法错误（主谓不一致、双谓语杂糅、连续漏冠词/介词）、异常重复词句、指代悬空或首次出现的缩写丢失全称定义。
- **不单独扣分的情况**：纯标点/括号/分号两侧的分词多余空格（如 `( P = 0.0001 ; ... )`）不单独判 `USABLE = N`（可在 `NOTE` 记一笔）。

### 4.3 `NOTE`（强烈建议简填）
- 凡判 `FAITHFUL = N` 或 `USABLE = N` 的行，请用 1 句中文或英文简记错误所在句或具体原因（尤其若仅因源文遗留的抓取/LaTeX 符号导致 `USABLE = N`，请顺手写明“仅源文标记/格式瑕疵”），方便后续分歧复核。

---

## 5. 完成与回传方式

1. 填完 `B001`–`B072` 全部 72 行的 `FAITHFUL` 与 `USABLE`（及对应错误列）后，保存 `02_正式盲评表_72段.xlsx`。
2. 请直接将填好的 `02_正式盲评表_72段.xlsx` 发回项目负责人，负责人将运行自动化脚本计算双人一致率（Cohen's $\kappa$、Gwet's AC1、McNemar $p$）并仅针对少量分歧条目组织快速复核。
"""
    out_path.write_text(text.strip() + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    KEY_DIR.mkdir(parents=True, exist_ok=True)

    items = select_72_items(seed=20261221)
    write_handoff_readme(OUT_DIR / "00_任务交接与标注说明.md")
    write_calibration_md(OUT_DIR / "01_热身校准_6段(含参考解析).md")
    write_blind_xlsx(items, OUT_DIR / "02_正式盲评表_72段.xlsx")
    write_html_viewer(items, OUT_DIR / "03_盲评网页对照阅读器.html")

    # Save hidden key strictly OUTSIDE OUT_DIR
    key_payload = [
        {k: v for k, v in it.items() if k not in ("source", "rewrite")}
        for it in items
    ]
    key_path = KEY_DIR / "key_rater2_72.json"
    key_path.write_text(json.dumps(key_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print internal composition audit (console only, never written to handoff dir)
    sys_cnt = Counter((it["system"], it["bench"]) for it in items)
    r1_f = sum(1 for it in items if it["rater1_faithful"] == "Y")
    r1_u = sum(1 for it in items if it["rater1_usable"] == "Y")
    print(f"Handoff bundle written -> {OUT_DIR}")
    print(f"Hidden key written     -> {key_path}")
    print(f"Composition (n=72): {dict(sys_cnt)}")
    print(f"Rater 1 base rates on 72 items: Faithful={r1_f}/72 ({r1_f/72*100:.1f}%), Usable={r1_u}/72 ({r1_u/72*100:.1f}%)")


if __name__ == "__main__":
    main()
