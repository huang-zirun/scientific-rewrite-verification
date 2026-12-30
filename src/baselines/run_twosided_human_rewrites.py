#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Two-Sided Test (Shill & Nandi 2026) — Instruction Model Human Rewrites:
Rewrites the 150 Econ + 240 Multidomain pre-2022-11 human test originals using the exact
frozen paragraph prompt (`FROZEN_PARAGRAPH_PROMPT`, temp=0.70) with:
  - DeepSeek-V4.1-Flash (`deepseek-flash`, thinking disabled)
  - LongCat-2.5 (`LongCat-2.5`, thinking disabled)

Outputs:
  - baselines/generations/twosided_human_{econ,md}_{deepseek,longcat}.jsonl (+ .stats.json)
  - baselines/results/twosided_human_fidelity.json (unified tools v2.1 ZFC + 95% CI + NCR + errors)
"""
from __future__ import annotations

import concurrent.futures
import json
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import requests

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
CFG_PATH = ROOT / "config.json"
V1_DATA = ROOT / "supporting" / "econ_hip_v1" / "data"
V2_DATA = ROOT / "supporting" / "multidomain_v2" / "data"
BASE_DIR = ROOT / "data" / "results" / "baselines"
GEN_DIR = BASE_DIR / "generations"
CACHE_DIR = BASE_DIR / "results" / "twosided_cache"
SRC_DIR = BASE_DIR / "src"
SKILL_SCRIPTS = ROOT / "src" / "verifiers"
V1_MOD = ROOT / "supporting" / "econ_hip_v1" / "src" / "modeling"

for p in (SRC_DIR, SKILL_SCRIPTS, V1_MOD):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from check_econ_rewrite_en import audit_econ_rewrite  # noqa: E402
from eval_all_fidelity import ERROR_TYPES, bootstrap_mean_ci, classify_error  # noqa: E402
from run_instruction_prompt_baselines import (  # noqa: E402
    FROZEN_PARAGRAPH_PROMPT,
    call_deepseek,
    parse_rewritten_json,
)
from tier1_symbolic_en import compute_anchor_density, compute_net_change_rate  # noqa: E402


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def call_longcat_fast(prompt: str, cfg: Dict[str, Any], temperature: float) -> Tuple[str, Dict[str, Any]]:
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
        timeout=90,
    )
    resp.raise_for_status()
    data = resp.json()
    content = data["choices"][0]["message"].get("content") or ""
    txt = parse_rewritten_json(content)
    return txt, {
        "provider": "longcat",
        "model": data.get("model") or "LongCat-2.5",
        "thinking": "disabled",
        "temperature": temperature,
        "call_sec": round(time.time() - t0, 3),
        "usage": data.get("usage", {}),
    }


def load_human_benchmarks() -> List[Tuple[str, List[Dict[str, Any]]]]:
    econ_raw = load_jsonl(V1_DATA / "frozen_test_en.jsonl")
    econ_items = [
        {
            "eval_id": f"{r['sample_id']}_HUMAN",
            "sample_id": r["sample_id"],
            "doc_id": f"arxiv:{r['arxiv_id']}",
            "discipline": "econ_fin",
            "subset": "HUMAN",
            "input_text": r["human_text"],
        }
        for r in econ_raw
    ]
    md_raw = load_jsonl(V2_DATA / "test_quant_multidomain_en.jsonl")
    md_items = [
        {
            "eval_id": f"{r['sample_id']}_HUMAN",
            "sample_id": r["sample_id"],
            "doc_id": r["doc_id"],
            "discipline": r["discipline"],
            "subset": "HUMAN",
            "input_text": r["human_text"],
        }
        for r in md_raw
    ]
    return [("econ", econ_items), ("md", md_items)]


def run_one_combo(
    bench_prefix: str,
    rows: List[Dict[str, Any]],
    provider: str,
    cfg_all: Dict[str, Any],
    temperature: float = 0.70,
    max_workers: int = 20,
    max_retries: int = 5,
) -> Dict[str, Any]:
    tag = f"twosided_human_{bench_prefix}_{provider}"
    cache_path = CACHE_DIR / f"{tag}.cache.jsonl"
    done_map: Dict[str, Dict[str, Any]] = {}
    if cache_path.exists():
        for rec in load_jsonl(cache_path):
            if rec.get("api_ok"):
                done_map[rec["eval_id"]] = rec
        print(f"[{tag}] Resuming {len(done_map)}/{len(rows)} cached OK", flush=True)

    todo = [r for r in rows if r["eval_id"] not in done_map]
    lock = threading.Lock()
    t0 = time.time()
    completed = len(done_map)
    n_fail = 0

    def _worker(row: Dict[str, Any]) -> Dict[str, Any]:
        prompt = FROZEN_PARAGRAPH_PROMPT.format(input_text=row["input_text"])
        last_err = ""
        attempts = 0
        for att in range(1, max_retries + 1):
            attempts = att
            try:
                if provider == "deepseek":
                    out_txt, call_meta = call_deepseek(prompt, cfg_all["deepseek"], temperature)
                elif provider == "longcat":
                    out_txt, call_meta = call_longcat_fast(prompt, cfg_all["longcat"], temperature)
                else:
                    raise ValueError(provider)
                if len(out_txt.split()) < 15:
                    raise ValueError(f"Short output ({len(out_txt.split())} words)")
                return {
                    "eval_id": row["eval_id"],
                    "discipline": row["discipline"],
                    "subset": "HUMAN",
                    "input_text": row["input_text"],
                    "output_text": out_txt,
                    "api_ok": True,
                    "meta": {
                        "mode": tag,
                        "attempts": attempts,
                        "api_failed": False,
                        "anchor_density": compute_anchor_density(row["input_text"]),
                        "net_change_rate": compute_net_change_rate(row["input_text"], out_txt),
                        **call_meta,
                    },
                }
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {str(exc)[:180]}"
                time.sleep(min(2.0 * att, 10.0))

        return {
            "eval_id": row["eval_id"],
            "discipline": row["discipline"],
            "subset": "HUMAN",
            "input_text": row["input_text"],
            "output_text": row["input_text"],
            "api_ok": False,
            "meta": {
                "mode": tag,
                "attempts": attempts,
                "api_failed": True,
                "api_error": last_err,
                "provider": provider,
                "temperature": temperature,
                "call_sec": 0.0,
                "anchor_density": compute_anchor_density(row["input_text"]),
                "net_change_rate": 0.0,
            },
        }

    if todo:
        with cache_path.open("a", encoding="utf-8") as cf:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                futs = [ex.submit(_worker, r) for r in todo]
                for fut in concurrent.futures.as_completed(futs):
                    rec = fut.result()
                    with lock:
                        done_map[rec["eval_id"]] = rec
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cf.flush()
                        completed += 1
                        if not rec["api_ok"]:
                            n_fail += 1
                        if completed % 50 == 0 or completed == len(rows):
                            print(f"[{tag}] {completed}/{len(rows)} done (fails={n_fail}, elapsed={time.time()-t0:.1f}s)", flush=True)

    wall_sec = round(time.time() - t0, 2)
    ordered = []
    call_secs = []
    tot_retries = 0
    failed_items = []
    for r in rows:
        rec = done_map[r["eval_id"]]
        m = rec["meta"]
        tot_retries += max(int(m.get("attempts", 1)) - 1, 0)
        if not rec["api_ok"]:
            failed_items.append({"eval_id": rec["eval_id"], "error": m.get("api_error")})
        elif m.get("call_sec"):
            call_secs.append(float(m["call_sec"]))
        ordered.append(
            {
                "eval_id": rec["eval_id"],
                "discipline": rec["discipline"],
                "subset": rec["subset"],
                "input_text": rec["input_text"],
                "output_text": rec["output_text"],
                "meta": m,
            }
        )

    out_jsonl = GEN_DIR / f"{tag}.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in ordered:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    mean_call = round(sum(call_secs) / max(len(call_secs), 1), 3)
    stats = {
        "mode": tag,
        "provider": provider,
        "model": ordered[0]["meta"].get("model", provider),
        "temperature": temperature,
        "n_paragraphs": len(ordered),
        "n_api_failed": len(failed_items),
        "total_api_retries": tot_retries,
        "wall_sec": wall_sec,
        "sec_per_paragraph": mean_call,
        "amortized_wall_sec_per_paragraph": round(wall_sec / max(len(ordered), 1), 3),
        "failed_items": failed_items,
    }
    (GEN_DIR / f"{tag}.stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compute tools v2.1 fidelity
    zfc_vals = []
    ncr_vals = []
    err_counter: Counter[str] = Counter()
    by_disc: Dict[str, List[Tuple[float, float]]] = {}
    for rec in ordered:
        aud = audit_econ_rewrite(rec["input_text"], rec["output_text"], forbid_ai_cliches=False, strict_acronyms=False)
        ncr = compute_net_change_rate(rec["input_text"], rec["output_text"])
        z = 1.0 if aud.zero_factual_corruption else 0.0
        zfc_vals.append(z)
        ncr_vals.append(ncr)
        by_disc.setdefault(rec["discipline"], []).append((z, ncr))
        for e in aud.errors:
            err_counter[classify_error(e)] += 1

    disc_summary = {
        d: {
            "n": len(vals),
            "zfc": bootstrap_mean_ci([x[0] for x in vals]),
            "ncr": bootstrap_mean_ci([x[1] for x in vals]),
        }
        for d, vals in sorted(by_disc.items())
    }
    res = {
        "tag": tag,
        "jsonl_path": str(out_jsonl),
        "n": len(ordered),
        "n_api_failed": len(failed_items),
        "n_zero_corruption": int(sum(zfc_vals)),
        "n_corrupted": int(len(zfc_vals) - sum(zfc_vals)),
        "zfc": bootstrap_mean_ci(zfc_vals),
        "ncr": bootstrap_mean_ci(ncr_vals),
        "violation_counts_by_type": {k: int(err_counter[k]) for k in ERROR_TYPES},
        "total_violation_instances": int(sum(err_counter.values())),
        "by_discipline": disc_summary,
        "sec_per_paragraph": mean_call,
    }
    print(
        f"[{tag}] DONE: ZFC={res['zfc']['mean']*100:.2f}% [{res['zfc']['ci95_low']*100:.1f},{res['zfc']['ci95_high']*100:.1f}] "
        f"| NCR={res['ncr']['mean']*100:.2f}% | fails={len(failed_items)} | errs={res['total_violation_instances']}",
        flush=True,
    )
    return res


def main() -> None:
    cfg_all = json.loads(CFG_PATH.read_text(encoding="utf-8"))["llm"]["providers"]
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    benches = load_human_benchmarks()

    summary: Dict[str, Any] = {"audit_version": "tools_v2.1", "results": {}}
    # Run DeepSeek and LongCat sequentially per provider (each with 20-24 workers)
    for provider, workers in (("deepseek", 20), ("longcat", 24)):
        for prefix, rows in benches:
            res = run_one_combo(prefix, rows, provider, cfg_all, temperature=0.70, max_workers=workers)
            summary["results"][res["tag"]] = res

    out_json = BASE_DIR / "results" / "twosided_human_fidelity.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved two-sided human fidelity summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
