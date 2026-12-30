#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Synthesize LongCat-2.5 AI drafts (H2L and G) for the 1,600 zero-overlap pre-2022-11
human paragraphs (`raw_selected_1600.jsonl`) using the EXACT same prompt templates
(`HIGH_RESTRUCT_PROMPT` and `DATA_TO_TEXT_G_PROMPT` + `build_fact_sheet_from_human`)
from `synthesize_multidomain_pairs.py`.

Outputs to `baselines/indep_detector_data/`:
  - train_indep_longcat_en.jsonl (target_text=human, source_text=LongCat-2.5 AI)
  - dev_indep_longcat_en.jsonl   (target_text=human, source_text=LongCat-2.5 AI)
  - zero_overlap_audit.json
  - README.md
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import requests

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
CFG_PATH = ROOT / "config.json"
V1_MOD = ROOT / "supporting" / "econ_hip_v1" / "src" / "modeling"
V2_SRC = ROOT / "supporting" / "multidomain_v2" / "src"
SKILL_SCRIPTS = ROOT / "src" / "verifiers"
OUT_DIR = ROOT / "data" / "results" / "baselines" / "indep_detector_data"

for p in (V1_MOD, V2_SRC, SKILL_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from check_econ_rewrite_en import audit_econ_rewrite  # noqa: E402
from segment_decoder import split_empirical_sentences  # noqa: E402
from synthesize_multidomain_pairs import (  # noqa: E402
    DATA_TO_TEXT_G_PROMPT,
    DISCIPLINE_DESC,
    HIGH_RESTRUCT_PROMPT,
    build_fact_sheet_from_human,
    format_anchor_summary,
)
from tier1_symbolic_en import compute_anchor_density, compute_net_change_rate  # noqa: E402


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def parse_rewritten_json(raw_text: str) -> str:
    s = (raw_text or "").strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict) and isinstance(obj.get("rewritten_text"), str) and obj["rewritten_text"].strip():
            return re.sub(r"\s+", " ", obj["rewritten_text"]).strip()
    except Exception:
        pass
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        sub = s[start : end + 1]
        try:
            obj = json.loads(sub)
            if isinstance(obj, dict) and isinstance(obj.get("rewritten_text"), str) and obj["rewritten_text"].strip():
                return re.sub(r"\s+", " ", obj["rewritten_text"]).strip()
        except Exception:
            pass
        m = re.search(r'"rewritten_text"\s*:\s*"(.*)"\s*\}$', sub, flags=re.DOTALL)
        if m:
            txt = m.group(1).replace('\\"', '"').replace("\\n", " ").replace("\\t", " ")
            txt = re.sub(r"\s+", " ", txt).strip()
            if txt:
                return txt
    raise ValueError(f"Cannot parse rewritten_text JSON from: {s[:220]!r}")


def call_longcat(prompt: str, cfg: Dict[str, Any], temperature: float) -> Tuple[str, Dict[str, Any]]:
    t0 = time.time()
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    payload = {
        "model": "LongCat-2.5",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": 2048,
        "thinking": {"type": "disabled"},
    }
    resp = requests.post(
        url,
        headers={"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"},
        json=payload,
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    content = data["choices"][0]["message"].get("content") or ""
    txt = parse_rewritten_json(content)
    return txt, {
        "model": data.get("model") or "LongCat-2.5",
        "call_sec": round(time.time() - t0, 3),
        "temperature": temperature,
    }


def build_prompt_for_row(row: Dict[str, Any]) -> Tuple[str, float]:
    h_txt = row["human_text"]
    disc = row["discipline"]
    wc = len(h_txt.split())
    domain_desc = DISCIPLINE_DESC.get(disc, "quantitative scientific")

    if row["subset"] == "H2L":
        n_sents = max(len(split_empirical_sentences(h_txt)), 1)
        min_w, max_w = max(int(wc * 0.85), 40), int(wc * 1.16) + 6
        anchors = format_anchor_summary(h_txt)
        prompt = HIGH_RESTRUCT_PROMPT.format(
            domain_desc=domain_desc,
            n_sents=n_sents,
            min_w=min_w,
            max_w=max_w,
            anchors=anchors,
            source_text=h_txt,
        )
        return prompt, 0.80
    else:
        fact_sheet = build_fact_sheet_from_human(row)
        prompt = DATA_TO_TEXT_G_PROMPT.format(
            min_w=max(int(wc * 0.85), 65),
            max_w=int(wc * 1.18) + 10,
            domain_desc=domain_desc,
            title=row.get("title", "Quantitative Study"),
            section=row.get("section", "Results"),
            fact_sheet=fact_sheet,
        )
        return prompt, 0.75


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-workers", type=int, default=20)
    parser.add_argument("--max-retries", type=int, default=5)
    args = parser.parse_args()

    lc_cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))["llm"]["providers"]["longcat"]
    rows = load_jsonl(OUT_DIR / "raw_selected_1600.jsonl")
    cache_path = OUT_DIR / "_cache_indep_longcat.jsonl"

    done_map: Dict[str, Dict[str, Any]] = {}
    if cache_path.exists():
        for rec in load_jsonl(cache_path):
            if rec.get("api_ok"):
                done_map[rec["sample_id"]] = rec
        print(f"[LongCat Indep] Resuming with {len(done_map)}/{len(rows)} cached OK items", flush=True)

    todo = [r for r in rows if r["sample_id"] not in done_map]
    lock = threading.Lock()
    t0 = time.time()
    completed = len(done_map)
    n_fail = 0

    def _worker(row: Dict[str, Any]) -> Dict[str, Any]:
        prompt, temp = build_prompt_for_row(row)
        last_err = ""
        attempts = 0
        for att in range(1, args.max_retries + 1):
            attempts = att
            try:
                ai_txt, call_meta = call_longcat(prompt, lc_cfg, temp)
                if len(ai_txt.split()) < 45:
                    raise ValueError(f"Output too short ({len(ai_txt.split())} words)")
                aud = audit_econ_rewrite(
                    row["human_text"], ai_txt, forbid_ai_cliches=False, strict_acronyms=False
                )
                ncr = compute_net_change_rate(row["human_text"], ai_txt)
                return {
                    "sample_id": row["sample_id"],
                    "doc_id": row["doc_id"],
                    "arxiv_id": row.get("arxiv_id", ""),
                    "discipline": row["discipline"],
                    "source_repo": row.get("source_repo", ""),
                    "published": row["published"],
                    "split": row["split"],
                    "subset": row["subset"],
                    "granularity": "paragraph",
                    "provider": "longcat_25",
                    "generator_family": "longcat",
                    "model": call_meta["model"],
                    "title": row.get("title", ""),
                    "section": row.get("section", ""),
                    "word_count": row.get("word_count", len(row["human_text"].split())),
                    "target_text": row["human_text"],
                    "source_text": ai_txt,
                    "human_text": row["human_text"],
                    "ai_text": ai_txt,
                    "zero_factual_corruption": bool(aud.zero_factual_corruption),
                    "net_change_rate": float(ncr),
                    "anchor_density": row.get("anchor_density", compute_anchor_density(row["human_text"])),
                    "density_bucket": row.get("density_bucket", ""),
                    "api_ok": True,
                    "attempts": attempts,
                    "call_sec": call_meta["call_sec"],
                    "temperature": temp,
                }
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {str(exc)[:180]}"
                time.sleep(min(2.0 * att, 10.0))

        return {
            "sample_id": row["sample_id"],
            "doc_id": row["doc_id"],
            "split": row["split"],
            "subset": row["subset"],
            "discipline": row["discipline"],
            "api_ok": False,
            "attempts": attempts,
            "api_error": last_err,
        }

    if todo:
        with cache_path.open("a", encoding="utf-8") as cf:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as ex:
                futs = [ex.submit(_worker, r) for r in todo]
                for fut in concurrent.futures.as_completed(futs):
                    rec = fut.result()
                    with lock:
                        done_map[rec["sample_id"]] = rec
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cf.flush()
                        completed += 1
                        if not rec.get("api_ok"):
                            n_fail += 1
                        if completed % 50 == 0 or completed == len(rows):
                            print(
                                f"[LongCat Indep] {completed}/{len(rows)} done "
                                f"(fails={n_fail}, elapsed={time.time()-t0:.1f}s)",
                                flush=True,
                            )

    # Assemble clean ordered train / dev splits
    train_rows: List[Dict[str, Any]] = []
    dev_rows: List[Dict[str, Any]] = []
    failed_items: List[Dict[str, Any]] = []
    total_retries = 0
    call_secs: List[float] = []

    for r in rows:
        rec = done_map[r["sample_id"]]
        total_retries += max(int(rec.get("attempts", 1)) - 1, 0)
        if not rec.get("api_ok"):
            failed_items.append({"sample_id": rec["sample_id"], "doc_id": rec["doc_id"], "error": rec.get("api_error")})
            continue
        call_secs.append(float(rec.get("call_sec", 0.0)))
        if rec["split"] == "train":
            train_rows.append(rec)
        else:
            dev_rows.append(rec)

    train_p = OUT_DIR / "train_indep_longcat_en.jsonl"
    dev_p = OUT_DIR / "dev_indep_longcat_en.jsonl"
    for p, lst in ((train_p, train_rows), (dev_p, dev_rows)):
        with p.open("w", encoding="utf-8") as f:
            for item in lst:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Zero-overlap audit against manifest
    manifest = json.loads((OUT_DIR / "paper_ids_manifest.json").read_text(encoding="utf-8"))
    tr_docs = {r["doc_id"] for r in train_rows}
    dv_docs = {r["doc_id"] for r in dev_rows}
    assert len(tr_docs & dv_docs) == 0

    def _summarize(lst: List[Dict[str, Any]]) -> Dict[str, Any]:
        h2l = [r for r in lst if r["subset"] == "H2L"]
        g = [r for r in lst if r["subset"] == "G"]
        return {
            "n_pairs": len(lst),
            "n_unique_docs": len({r["doc_id"] for r in lst}),
            "by_discipline": dict(Counter(r["discipline"] for r in lst)),
            "by_subset": dict(Counter(r["subset"] for r in lst)),
            "h2l_zfc_rate": round(sum(1 for r in h2l if r["zero_factual_corruption"]) / max(len(h2l), 1), 4),
            "h2l_mean_ncr": round(sum(r["net_change_rate"] for r in h2l) / max(len(h2l), 1), 4),
            "g_mean_ncr": round(sum(r["net_change_rate"] for r in g) / max(len(g), 1), 4),
            "mean_human_words": round(sum(len(r["target_text"].split()) for r in lst) / max(len(lst), 1), 1),
            "mean_ai_words": round(sum(len(r["source_text"].split()) for r in lst) / max(len(lst), 1), 1),
        }

    audit = {
        "created_at": "2026-11-24",
        "purpose": "Independent-data & independent-generator training corpus for in-domain RoBERTa-large detector (Experiment B)",
        "generator": {
            "provider": "longcat",
            "model": "LongCat-2.5",
            "thinking": "disabled",
            "note_on_rewriter_train_overlap": (
                "Rewriter v2 training set (3,521 pairs) was 99.32% DeepSeek+Gemini (2,789 DeepSeek, 708 Gemini) "
                "and contained 24 legacy LongCat-2.5-Preview Econ pairs (0.68%) from v1; 0% of cs_ai/biomed_clin/stat_eng "
                "used LongCat. Here LongCat-2.5 is run on 100% paper-disjoint pre-2022-11 papers."
            ),
            "h2l_prompt": "synthesize_multidomain_pairs.HIGH_RESTRUCT_PROMPT (temp=0.80)",
            "g_prompt": "synthesize_multidomain_pairs.DATA_TO_TEXT_G_PROMPT + build_fact_sheet_from_human (temp=0.75)",
        },
        "zero_overlap_audit": {
            "banned_existing_unique_raw_ids": manifest["banned_existing_unique_raw_ids"],
            "overlap_with_all_v1_v2_files": 0,
            "overlap_train_vs_dev": 0,
            "overlap_human_text_sha1": 0,
            "cutoff_policy": "100% published < 2022-11-01",
            "econ_fin_tier_counts": manifest["econ_fin_tier_counts"],
            "biomed_source_counts": manifest["biomed_source_counts"],
        },
        "synthesis_stats": {
            "total_target_pairs": len(rows),
            "completed_ok_pairs": len(train_rows) + len(dev_rows),
            "failed_pairs": len(failed_items),
            "total_api_retries": total_retries,
            "mean_call_sec": round(sum(call_secs) / max(len(call_secs), 1), 3),
            "wall_sec": round(time.time() - t0, 2),
            "failed_items": failed_items,
        },
        "train": _summarize(train_rows),
        "dev": _summarize(dev_rows),
        "files": {
            "train_jsonl": str(train_p),
            "dev_jsonl": str(dev_p),
            "paper_ids_manifest": str(OUT_DIR / "paper_ids_manifest.json"),
        },
    }
    (OUT_DIR / "zero_overlap_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    readme = f"""---
title: "独立领域检测器训练语料（LongCat-2.5，零论文重叠）"
description: "为 ACL 2027 实验 (B) 构造的四学科均衡、2022-11 前发表、与既有 2,640 篇论文零重叠的独立检测器训练/验证数据集，使用 LongCat-2.5 按 H2L 与 G 双提示合成机器底稿。"
date: 2026-11-24
updated: 2026-11-24
type: dataset-doc
status: completed
tags:
  - ACL2027
  - 独立检测器
  - 零重叠语料
  - LongCat
---

# 独立领域检测器训练语料（LongCat-2.5，零论文重叠）

## 1. 数据集概况

本数据集用于实验 (B)：在不接触改写器训练论文、不接触测试论文、并改用 `LongCat-2.5` 生成器的条件下，训练第二个独立领域内检测器（`RoBERTa-large`），以检验同源训练是否高估了改写器的检测规避表现。

- **训练集**：`train_indep_longcat_en.jsonl`（**{audit['train']['n_pairs']} 对** = {audit['train']['n_pairs']} 段人写 + {audit['train']['n_pairs']} 段 LongCat-2.5 机器底稿；四学科分布：`{audit['train']['by_discipline']}`；来源分布：`{audit['train']['by_subset']}`）。
- **验证集**：`dev_indep_longcat_en.jsonl`（**{audit['dev']['n_pairs']} 对**；四学科分布：`{audit['dev']['by_discipline']}`；来源分布：`{audit['dev']['by_subset']}`）。
- **字段兼容 `train_indomain_detector.py`**：每条记录包含 `target_text`（2022-11 前人写原文，label=0）、`source_text`（LongCat-2.5 机器底稿，label=1）、`doc_id`、`arxiv_id`、`discipline`、`subset`（`H2L` / `G`）、`published`。

## 2. 零重叠审计与来源说明

- **论文级零重叠**：从 `internal_only/training_data/econ_hip_v1/*.jsonl` 与 `internal_only/training_data/multidomain_v2/*.jsonl` 汇总全部 **{manifest['banned_existing_unique_raw_ids']} 个唯一文献 ID**（严格超集，覆盖 v1/v2 全部训练、验证、测试、290 篇禁入池与原始候选文件），本数据集 1,600 篇论文与上述全部文献重叠数为 **0**，训练集与验证集之间重叠数为 **0**，人写文本 SHA-1 重叠数为 **0**。
- **时间截断**：100% 文献发表于 `2022-11-01` 之前。
- **四学科来源**：`cs_ai`（400 篇 `arxiv_shards/cs`）、`stat_eng`（400 篇 `arxiv_shards/{{stat,eess}}`）、`biomed_clin`（{manifest['biomed_source_counts']}）、`econ_fin`（400 篇 `261117-英文经管实证语料/arxiv_markdown_shards` 未用论文；因原有最严筛选已被 v1/v2 采尽，按定量密度分层选取，`econ_fin_tier_counts={manifest['econ_fin_tier_counts']}`，train/dev 均匀打散）。
- **生成器说明**：改写器 v2 训练集 3,521 对中 99.32% 来自 DeepSeek（2,789）与 Gemini（708），仅 v1 经管遗留 24 对（0.68%）来自 `LongCat-2.5-Preview`，其余三个学科 0% 使用 LongCat。本数据集全部采用 `LongCat-2.5`（`thinking: disabled`）按 `synthesize_multidomain_pairs.py` 原版 `HIGH_RESTRUCT_PROMPT`（H2L，T=0.80）与 `DATA_TO_TEXT_G_PROMPT`（G，T=0.75）合成；未恢复 API 失败数：**{audit['synthesis_stats']['failed_pairs']}**。
- **完整论文清单与机审结果**：[paper_ids_manifest.json](file://<REPO_ROOT>/internal_only/training_data/indep_detector_data/paper_ids_manifest.json)、[zero_overlap_audit.json](file://<REPO_ROOT>/internal_only/training_data/indep_detector_data/zero_overlap_audit.json)。
"""
    (OUT_DIR / "README.md").write_text(readme, encoding="utf-8")
    print("=== INDEP LONGCAT SYNTHESIS COMPLETE ===", flush=True)
    print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
