#!/usr/bin/env python3
"""Run strictly isolated, zero-leakage blind review on the 72-item handoff package via local Codex CLI.

Isolation guarantees (defense-in-depth):
1. Input content comes ONLY from the blind handoff package (rubric rules + 6 calibration examples + single SOURCE/REWRITE pair).
   Zero project paths, paper metadata, system names, eval_ids, Rater 1 labels, or other judge labels enter the prompt.
2. Each item (B001..B072) is reviewed in a completely separate, stateless, ephemeral Codex CLI process
   with no cross-item visibility (eliminating order effects or same-source cross-comparison).
3. Each call runs with an isolated temporary CODEX_HOME containing ONLY auth.json + models_cache.json
   (no config.toml, no memories_1.sqlite, no global state, no plugins, no MCP servers, no skills).
4. Each call runs in an empty temporary working directory under /tmp (outside the repository, no AGENTS.md, no .git),
   with --ignore-user-config --ignore-rules --ephemeral --skip-git-repo-check --sandbox read-only --no-subagents.
5. Output shape is enforced via --output-schema, and the --json event stream is audited to verify 0 tool calls.
6. The original blank handoff workbook is preserved untouched; filled labels are written to a new copy.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from openpyxl import load_workbook

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
HANDOFF_DIR = ROOT / "outputs" / "261221-第二标注员盲评交接包"
BLANK_XLSX = HANDOFF_DIR / "02_正式盲评表_72段.xlsx"
README_MD = HANDOFF_DIR / "00_任务交接与标注说明.md"
CALIB_MD = HANDOFF_DIR / "01_热身校准_6段(含参考解析).md"
FILLED_XLSX = HANDOFF_DIR / "02_正式盲评表_72段_codex复审.xlsx"

EXP24 = ROOT / "data" / "results"
RAW_JSONL = EXP24 / "main" / "codex_blind_review_72_raw.jsonl"
IAA_JSON = EXP24 / "main" / "annotation_codex_blind_iaa_summary.json"
DISAGREE_MD = EXP24 / "main" / "annotation_codex_blind_disagreements.md"

USER_CODEX_HOME = Path.home() / ".codex"

ERR_COLS = [
    "E1_NUM",
    "E2_SIGN",
    "E3_BIND",
    "E4_DIR",
    "E5_SCOPE",
    "E6_CAUSE",
    "E7_LOC",
    "E8_ADD",
    "E9_OMIT",
    "E10_HEDGE",
]

OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "item": {"type": "string"},
        "E1_NUM": {"type": "string", "enum": ["Y", ""]},
        "E2_SIGN": {"type": "string", "enum": ["Y", ""]},
        "E3_BIND": {"type": "string", "enum": ["Y", ""]},
        "E4_DIR": {"type": "string", "enum": ["Y", ""]},
        "E5_SCOPE": {"type": "string", "enum": ["Y", ""]},
        "E6_CAUSE": {"type": "string", "enum": ["Y", ""]},
        "E7_LOC": {"type": "string", "enum": ["Y", ""]},
        "E8_ADD": {"type": "string", "enum": ["Y", ""]},
        "E9_OMIT": {"type": "string", "enum": ["Y", ""]},
        "E10_HEDGE": {"type": "string", "enum": ["Y", ""]},
        "FAITHFUL": {"type": "string", "enum": ["Y", "N"]},
        "USABLE": {"type": "string", "enum": ["Y", "N"]},
        "NOTE": {"type": "string"},
    },
    "required": ["item"] + ERR_COLS + ["FAITHFUL", "USABLE", "NOTE"],
    "additionalProperties": False,
}

# Leak guard tokens that must NEVER appear in the rubric/calibration prompt template.
FORBIDDEN_TEMPLATE_TOKENS = [
    "HuanPu",
    "ACL",
    "acl2027",
    "ours_three_tier",
    "ours_final",
    "official_hip",
    "inst_deepseek",
    "rater1",
    "Gemini",
    "key_rater2",
    "eval_id",
    "ychuang",
    "261124",
    "261221",
    "DeBERTa",
    "Qwen",
]


def extract_clean_rubric_and_calibration() -> str:
    """Build the clean, context-free instructions from the blind handoff package."""
    readme_text = README_MD.read_text(encoding="utf-8")
    calib_text = CALIB_MD.read_text(encoding="utf-8")

    # Keep Sections 3 and 4 from README verbatim (rubric + boundary rules v1.1)
    m = re.search(r"(## 3\. 十类事实错误定义（E1–E10）.*?)(?=\n---\n\n## 5\.)", readme_text, re.S)
    if not m:
        raise RuntimeError("Failed to extract Sections 3-4 from handoff README")
    rubric_body = m.group(1).strip()

    # Keep the 6 worked calibration examples verbatim, removing only the local xlsx filename intro line
    calib_lines = calib_text.splitlines()
    clean_calib_lines = [ln for ln in calib_lines if "02_正式盲评表_72段.xlsx" not in ln]
    calib_body = "\n".join(clean_calib_lines).strip()

    template = f"""你是一名独立的英文定量实证科学论文盲评复审专家。请严格依据下方《标注规则手册》与《6 段热身校准样例》，仅针对本次给出的 1 组“输入稿（SOURCE）→ 改写稿（REWRITE）”段落配对进行逐句、逐数字、逐限定条件的精细独立核查。

### 严格执行约束
1. **唯一基准**：判断一切事实、数值、符号、变量归属、方向、范围前提、因果强度、图表编号与语气强度的唯一基准是本次给出的 `SOURCE (input draft)`，严禁依赖外部领域背景知识、原论文记忆或推测改写来源。
2. **禁止使用任何工具**：不要调用任何 shell 命令、文件读写、搜索、浏览器或外部工具，仅凭下方给定文本直接推理并输出最终 JSON。
3. **规则硬约束**：
   - `E1_NUM` 至 `E10_HEDGE`：存在对应事实错误填 `"Y"`，无错误填 `""`（空字符串）。同一处改动同时沾边多类时选**最具体的一类**。
   - `FAITHFUL`：`E1_NUM` 至 `E10_HEDGE` 全部为 `""` 时必须为 `"Y"`；只要任意一列为 `"Y"`，`FAITHFUL` 必须为 `"N"`。
   - `USABLE`：若 `FAITHFUL` 为 `"N"`，`USABLE` 必须为 `"N"`；若 `FAITHFUL` 为 `"Y"`，仅当英文自然流畅、无语法/截断/缩写丢定义/原始 LaTeX 或抓取标记残留且可一字不改直接入稿时填 `"Y"`，否则填 `"N"`（注意：纯标点/括号/分号两侧的分词多余空格不单独判 `"N"`）。
   - `NOTE`：凡 `FAITHFUL="N"` 或 `USABLE="N"`，用 1 句简洁中文说明具体问题与所在位置（若仅因源文遗留标记/格式瑕疵导致 `USABLE="N"`，请注明“仅源文标记/格式瑕疵”）；若全通过且有轻微纯空格瑕疵也可简记，否则可填 `""`。

---

{rubric_body}

---

{calib_body}
"""

    for tok in FORBIDDEN_TEMPLATE_TOKENS:
        if tok.lower() in template.lower():
            raise RuntimeError(f"LEAK GUARD TRIGGERED: forbidden token {tok!r} found in prompt template!")
    return template


def load_blind_items(xlsx_path: Path) -> List[Dict[str, str]]:
    wb = load_workbook(xlsx_path, read_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    hdr = list(rows[0])
    items: List[Dict[str, str]] = []
    for row in rows[1:]:
        d = dict(zip(hdr, row))
        if not d.get("ITEM"):
            continue
        items.append({
            "item": str(d["ITEM"]).strip(),
            "source": str(d.get("SOURCE (input draft)") or ""),
            "rewrite": str(d.get("REWRITE") or ""),
        })
    return items


def check_consistency(item_id: str, obj: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    if str(obj.get("item", "")).strip() != item_id:
        errs.append(f"item mismatch: expected {item_id}, got {obj.get('item')!r}")
    for c in ERR_COLS:
        if obj.get(c) not in ("Y", ""):
            errs.append(f"invalid {c}: {obj.get(c)!r}")
    faithful = obj.get("FAITHFUL")
    usable = obj.get("USABLE")
    if faithful not in ("Y", "N"):
        errs.append(f"invalid FAITHFUL: {faithful!r}")
    if usable not in ("Y", "N"):
        errs.append(f"invalid USABLE: {usable!r}")
    any_err = any(obj.get(c) == "Y" for c in ERR_COLS)
    if faithful == "Y" and any_err:
        errs.append("FAITHFUL=Y but some E1-E10=Y")
    if faithful == "N" and not any_err:
        errs.append("FAITHFUL=N but all E1-E10 are empty")
    if faithful == "N" and usable == "Y":
        errs.append("FAITHFUL=N but USABLE=Y")
    return errs


def run_single_codex_call(
    item: Dict[str, str],
    base_template: str,
    model: Optional[str],
    reasoning_effort: str,
    timeout_sec: int,
    extra_consistency_reminder: str = "",
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Run one completely isolated codex exec call for a single blind pair."""
    prompt = (
        base_template
        + "\n---\n\n"
        + "## 当前待独立盲评样本\n\n"
        + f"- **ITEM**: `{item['item']}`\n\n"
        + "### SOURCE (input draft)\n"
        + item["source"]
        + "\n\n### REWRITE\n"
        + item["rewrite"]
        + "\n\n"
        + "请严格逐句核对上述 `SOURCE` 与 `REWRITE`，仅返回符合输出 JSON Schema 的单个 JSON 对象（不要输出额外说明，不要调用任何工具）。"
    )
    if extra_consistency_reminder:
        prompt += f"\n\n特别注意内部逻辑一致性要求：{extra_consistency_reminder}"

    tmp_root = Path(tempfile.mkdtemp(prefix=f"codex_blind_{item['item']}_", dir="/tmp"))
    iso_home = tmp_root / "home"
    iso_wd = tmp_root / "wd"
    iso_meta = tmp_root / "meta"
    iso_home.mkdir()
    iso_wd.mkdir()
    iso_meta.mkdir()

    t0 = time.monotonic()
    meta: Dict[str, Any] = {
        "item": item["item"],
        "reasoning_effort": reasoning_effort,
        "requested_model": model or "default",
        "exit_code": None,
        "elapsed_sec": 0.0,
        "tool_call_count": 0,
        "tool_events": [],
        "usage": {},
        "stderr_head": "",
        "error": None,
    }
    try:
        # Copy ONLY auth.json and models_cache.json into isolated CODEX_HOME
        src_auth = USER_CODEX_HOME / "auth.json"
        if not src_auth.exists():
            raise RuntimeError(f"Missing {src_auth}")
        shutil.copy2(src_auth, iso_home / "auth.json")
        os.chmod(iso_home / "auth.json", 0o600)

        src_cache = USER_CODEX_HOME / "models_cache.json"
        if src_cache.exists():
            shutil.copy2(src_cache, iso_home / "models_cache.json")

        schema_path = iso_meta / "schema.json"
        out_path = iso_meta / "last.json"
        schema_path.write_text(json.dumps(OUTPUT_SCHEMA, ensure_ascii=False, indent=2), encoding="utf-8")

        cmd = [
            "codex",
            "exec",
            "--ignore-user-config",
            "--ignore-rules",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--no-subagents",
            "-C",
            str(iso_wd),
            "-c",
            f'model_reasoning_effort="{reasoning_effort}"',
            "-c",
            'approval_policy="on-request"',
            "--output-schema",
            str(schema_path),
            "--json",
            "-o",
            str(out_path),
            "-",
        ]
        if model:
            cmd.extend(["-m", model])

        # Clean minimal environment: strip workspace-related vars if any, force isolated CODEX_HOME
        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": os.environ.get("HOME", str(Path.home())),
            "USER": os.environ.get("USER", ""),
            "LANG": os.environ.get("LANG", "en_US.UTF-8"),
            "TMPDIR": str(tmp_root),
            "CODEX_HOME": str(iso_home),
        }
        # Preserve proxy vars if configured on host so API connectivity works
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy"):
            if k in os.environ:
                env[k] = os.environ[k]

        proc = subprocess.run(
            cmd,
            input=prompt,
            text=True,
            capture_output=True,
            env=env,
            cwd=str(iso_wd),
            timeout=timeout_sec,
        )
        meta["exit_code"] = proc.returncode
        meta["elapsed_sec"] = round(time.monotonic() - t0, 2)
        meta["stderr_head"] = "\n".join(proc.stderr.splitlines()[:12])

        # Parse JSONL events from stdout to audit zero tool usage and capture token usage
        last_agent_text = None
        for ln in proc.stdout.splitlines():
            ln = ln.strip()
            if not ln.startswith("{"):
                continue
            try:
                ev = json.loads(ln)
            except Exception:
                continue
            ev_type = ev.get("type", "")
            if ev_type == "turn.completed" and isinstance(ev.get("usage"), dict):
                meta["usage"] = ev["usage"]
            if ev_type in ("item.started", "item.completed"):
                it_obj = ev.get("item") or {}
                it_type = it_obj.get("type", "")
                if it_type == "agent_message" and ev_type == "item.completed":
                    last_agent_text = it_obj.get("text")
                elif it_type not in ("agent_message", "reasoning", ""):
                    meta["tool_call_count"] += 1
                    meta["tool_events"].append({"event": ev_type, "item_type": it_type})

        if proc.returncode != 0:
            meta["error"] = f"codex exited with code {proc.returncode}"
            return None, meta

        raw_json_str = out_path.read_text(encoding="utf-8").strip() if out_path.exists() else (last_agent_text or "").strip()
        if not raw_json_str:
            meta["error"] = "empty output message"
            return None, meta

        parsed = json.loads(raw_json_str)
        return parsed, meta
    except subprocess.TimeoutExpired:
        meta["elapsed_sec"] = round(time.monotonic() - t0, 2)
        meta["error"] = f"timeout after {timeout_sec}s"
        return None, meta
    except Exception as exc:
        meta["elapsed_sec"] = round(time.monotonic() - t0, 2)
        meta["error"] = f"{type(exc).__name__}: {exc}"
        return None, meta
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def review_item_with_retries(
    item: Dict[str, str],
    base_template: str,
    model: Optional[str],
    reasoning_effort: str,
    timeout_sec: int,
    max_attempts: int = 3,
) -> Dict[str, Any]:
    reminder = ""
    last_meta: Dict[str, Any] = {}
    last_parsed: Optional[Dict[str, Any]] = None
    last_issues: List[str] = []

    for attempt in range(1, max_attempts + 1):
        parsed, meta = run_single_codex_call(
            item=item,
            base_template=base_template,
            model=model,
            reasoning_effort=reasoning_effort,
            timeout_sec=timeout_sec,
            extra_consistency_reminder=reminder,
        )
        last_meta = meta
        last_parsed = parsed
        if parsed is not None and meta.get("tool_call_count", 0) == 0:
            issues = check_consistency(item["item"], parsed)
            last_issues = issues
            if not issues:
                return {
                    "item": item["item"],
                    "ok": True,
                    "attempts": attempt,
                    "label": parsed,
                    "audit": meta,
                }
            # Self-consistency retry (still zero external info)
            reminder = (
                "请确保严格满足规则第4.1/4.2节内部一致性："
                "E1_NUM..E10_HEDGE 全为空字符串时 FAITHFUL 必须为 Y；"
                "任一 E1..E10 为 Y 时 FAITHFUL 必须为 N 且 USABLE 必须为 N；"
                f"且 item 必须精确等于 {item['item']}。"
            )
        else:
            if meta.get("tool_call_count", 0) > 0:
                last_issues = [f"tool_call_count={meta['tool_call_count']}"]
            else:
                last_issues = [str(meta.get("error") or "unknown error")]
            time.sleep(min(2 * attempt, 8))

    return {
        "item": item["item"],
        "ok": False,
        "attempts": max_attempts,
        "label": last_parsed,
        "issues": last_issues,
        "audit": last_meta,
    }


def load_existing_cache(path: Path) -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return done
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            rec = json.loads(ln)
            if rec.get("ok") and rec.get("item"):
                done[rec["item"]] = rec
        except Exception:
            continue
    return done


def write_filled_workbook(results_by_item: Dict[str, Dict[str, Any]], out_xlsx: Path) -> None:
    """Copy the blank template workbook and fill Codex labels without altering the blank original."""
    wb = load_workbook(BLANK_XLSX)
    ws = wb.active
    hdr = [c.value for c in ws[1]]
    col_idx = {name: idx + 1 for idx, name in enumerate(hdr)}

    for row_idx in range(2, ws.max_row + 1):
        iid = str(ws.cell(row_idx, col_idx["ITEM"]).value or "").strip()
        rec = results_by_item.get(iid)
        if not rec or not rec.get("ok"):
            continue
        lbl = rec["label"]
        for c in ERR_COLS:
            ws.cell(row_idx, col_idx[c]).value = lbl[c] if lbl[c] == "Y" else None
        ws.cell(row_idx, col_idx["FAITHFUL"]).value = lbl["FAITHFUL"]
        ws.cell(row_idx, col_idx["USABLE"]).value = lbl["USABLE"]
        ws.cell(row_idx, col_idx["NOTE"]).value = lbl.get("NOTE", "")

    wb.save(out_xlsx)


def compute_iaa_reports(filled_xlsx: Path, out_json: Path, out_md: Path) -> Dict[str, Any]:
    """Reuse score_rater2_iaa.py logic to write dedicated Codex blind review IAA reports."""
    sys.path.insert(0, str(EXP24 / "src"))
    import score_rater2_iaa as scorer  # noqa: E402

    key = {k["item"]: k for k in json.loads(scorer.KEY_PATH.read_text(encoding="utf-8"))}
    wb = load_workbook(filled_xlsx, read_only=True)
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
    jcache = scorer.load_judge_cache()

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
        j = jcache.get(scorer.pair_sha1(x["source"], x["rewrite"]))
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

    summary: Dict[str, Any] = {
        "reviewer": "local_codex_cli_isolated",
        "n_expected": len(key),
        "n_completed": len(merged),
        "unfinished": unfinished,
        "consistency_issues": issues,
        "iaa_pooled_72": {
            "faithful": scorer.agreement_stats([m["r1_faithful_b"] for m in merged], [m["r2_faithful"] for m in merged]),
            "usable": scorer.agreement_stats([m["r1_usable_b"] for m in merged], [m["r2_usable"] for m in merged]),
            "by_error": {
                e: scorer.agreement_stats([m["rater1_errs"][e] for m in merged], [m["r2_errs"][e] for m in merged])
                for e in ERR_COLS
            },
        },
        "iaa_ours_full_36": {},
        "codex_vs_gemini_judge": {},
        "by_system_codex": {},
    }

    ours = [m for m in merged if m["system"] == "ours_three_tier"]
    summary["iaa_ours_full_36"] = {
        "faithful": scorer.agreement_stats([m["r1_faithful_b"] for m in ours], [m["r2_faithful"] for m in ours]),
        "usable": scorer.agreement_stats([m["r1_usable_b"] for m in ours], [m["r2_usable"] for m in ours]),
    }

    with_j = [m for m in merged if m["judge_faithful"] is not None]
    summary["codex_vs_gemini_judge"] = {
        "faithful": scorer.agreement_stats([m["r2_faithful"] for m in with_j], [m["judge_faithful"] for m in with_j]),
        "usable": scorer.agreement_stats([m["r2_usable"] for m in with_j], [m["judge_usable"] for m in with_j]),
    }

    by_sys: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for m in merged:
        by_sys[m["system"]].append(m)
    for s, rows_s in sorted(by_sys.items()):
        kf = sum(m["r2_faithful"] for m in rows_s)
        ku = sum(m["r2_usable"] for m in rows_s)
        kf_r1 = sum(m["r1_faithful_b"] for m in rows_s)
        ku_r1 = sum(m["r1_usable_b"] for m in rows_s)
        kf_strict = sum(m["r1_faithful_b"] and m["r2_faithful"] for m in rows_s)
        ku_strict = sum(m["r1_usable_b"] and m["r2_usable"] for m in rows_s)
        summary["by_system_codex"][s] = {
            "n": len(rows_s),
            "r1_faithful_k": kf_r1,
            "r1_usable_k": ku_r1,
            "codex_faithful": {"k": kf, "pct_ci95": scorer.wilson(kf, len(rows_s))},
            "codex_usable": {"k": ku, "pct_ci95": scorer.wilson(ku, len(rows_s))},
            "both_agree_faithful_k": kf_strict,
            "both_agree_usable_k": ku_strict,
            "codex_error_counts": {e: sum(m["r2_errs"][e] for m in rows_s) for e in ERR_COLS},
        }

    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    dis_lines = ["# Codex 隔离盲评复审分歧清单（Rater 1 vs. Codex CLI）\n"]
    n_dis = 0
    for m in merged:
        if m["r1_faithful_b"] != m["r2_faithful"] or m["r1_usable_b"] != m["r2_usable"]:
            n_dis += 1
            dis_lines.extend([
                f"## {m['item']} (`{m['system']}` / `{m['bench']}` / `{m['eval_id']}`)",
                f"- **Rater 1**: Faith=`{m['rater1_faithful']}` Usab=`{m['rater1_usable']}` Errs=`{[e for e,v in m['rater1_errs'].items() if v]}` | Note: {m['rater1_note']}",
                f"- **Codex Blind**: Faith=`{'Y' if m['r2_faithful'] else 'N'}` Usab=`{'Y' if m['r2_usable'] else 'N'}` Errs=`{[e for e,v in m['r2_errs'].items() if v]}` | Note: {m['r2_note']}",
                f"- **Gemini Judge**: Faith=`{m['judge_faithful']}` Usab=`{m['judge_usable']}`",
                f"- **SOURCE**: {m['source']}",
                f"- **REWRITE**: {m['rewrite']}\n",
            ])
    out_md.write_text("\n".join(dis_lines), encoding="utf-8")
    summary["n_disagreement_rows"] = n_dis
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--reasoning-effort", type=str, default="high")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--limit", type=int, default=0, help="If >0, only process first N unfinished items (for pilot test)")
    ap.add_argument("--score-only", action="store_true", help="Only rebuild xlsx and compute IAA from existing cache")
    ap.add_argument("--cache", type=Path, default=RAW_JSONL)
    ap.add_argument("--out-xlsx", type=Path, default=FILLED_XLSX)
    args = ap.parse_args()

    items = load_blind_items(BLANK_XLSX)
    base_template = extract_clean_rubric_and_calibration()
    print(f"[INIT] Loaded {len(items)} blind pairs | template_chars={len(base_template)} | leak_guard=PASS", flush=True)

    done = load_existing_cache(args.cache)
    print(f"[INIT] Existing cached ok items: {len(done)} / {len(items)}", flush=True)

    if not args.score_only:
        todo = [it for it in items if it["item"] not in done]
        if args.limit > 0:
            todo = todo[: args.limit]
        print(f"[RUN] Processing {len(todo)} items | workers={args.workers} | effort={args.reasoning_effort} | model={args.model or 'default'}", flush=True)

        args.cache.parent.mkdir(parents=True, exist_ok=True)
        lock = threading.Lock()
        completed_now = 0
        failed_now = 0
        t_start = time.monotonic()

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            fut_map = {
                pool.submit(
                    review_item_with_retries,
                    it,
                    base_template,
                    args.model,
                    args.reasoning_effort,
                    args.timeout,
                ): it["item"]
                for it in todo
            }
            for fut in concurrent.futures.as_completed(fut_map):
                rec = fut.result()
                with lock:
                    with args.cache.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if rec.get("ok"):
                        done[rec["item"]] = rec
                        completed_now += 1
                        lbl = rec["label"]
                        errs = [c for c in ERR_COLS if lbl[c] == "Y"]
                        print(
                            f"[OK {len(done):02d}/{len(items)}] {rec['item']} "
                            f"F={lbl['FAITHFUL']} U={lbl['USABLE']} errs={errs} "
                            f"t={rec['audit'].get('elapsed_sec')}s tools={rec['audit'].get('tool_call_count')} "
                            f"att={rec['attempts']}",
                            flush=True,
                        )
                    else:
                        failed_now += 1
                        print(
                            f"[FAIL] {rec['item']} issues={rec.get('issues')} "
                            f"t={rec['audit'].get('elapsed_sec')}s",
                            flush=True,
                        )

        print(
            f"[DONE_RUN] completed_now={completed_now} failed_now={failed_now} "
            f"total_ok={len(done)}/{len(items)} elapsed={time.monotonic()-t_start:.1f}s",
            flush=True,
        )

    # Audit zero tool calls across all cached records
    tool_violations = [k for k, v in done.items() if v.get("audit", {}).get("tool_call_count", 0) != 0]
    print(f"[AUDIT] total_ok={len(done)}/{len(items)} | tool_call_violations={len(tool_violations)}", flush=True)

    if len(done) == len(items):
        write_filled_workbook(done, args.out_xlsx)
        print(f"[XLSX] Wrote filled blind review workbook -> {args.out_xlsx}", flush=True)
        summary = compute_iaa_reports(args.out_xlsx, IAA_JSON, DISAGREE_MD)
        print(f"[IAA] Wrote {IAA_JSON} and {DISAGREE_MD}", flush=True)
        print(
            json.dumps(
                {
                    "n_completed": summary["n_completed"],
                    "consistency_issues": summary["consistency_issues"],
                    "iaa_pooled_72_faithful": summary["iaa_pooled_72"]["faithful"],
                    "iaa_pooled_72_usable": summary["iaa_pooled_72"]["usable"],
                    "iaa_ours_full_36": summary["iaa_ours_full_36"],
                    "codex_vs_gemini_judge": summary["codex_vs_gemini_judge"],
                    "n_disagreement_rows": summary["n_disagreement_rows"],
                },
                indent=2,
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
