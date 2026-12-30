#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run fixed-prompt single-pass instruction LLM baselines on the frozen 465 test items
(225 Econ + 240 Multidomain).

Supports:
  - deepseek: DeepSeek-V4.1-Flash (`deepseek-flash`, thinking disabled, temp=0.70)
  - gemini:   Gemini-3.8-Flash-Low via `agy` CLI (`--effort low`, CLI default temp)
  - longcat:  LongCat-2.5 (`LongCat-2.5`, temp=0.70, independent generator family)

Strict rules:
  - Single rewrite pass per paragraph (no fidelity-based rejection sampling).
  - Retries ONLY on API/transport/JSON-parsing errors (up to max_retries=5); logs exact
    retry counts and any unrecovered failures without silently dropping samples.
  - Outputs jsonl aligned 1-to-1 with `econ_v2_acad_verifier_targeted_retry.jsonl`
    and `md_v2_acad_verifier_targeted_retry.jsonl`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
CFG_PATH = ROOT / "config.json"
AGY_BIN = os.environ.get("AGY_BIN", "agy")
AGY_CWD = Path("/tmp/acl2027_baselines_agy")

V2_GEN_DIR = ROOT / "supporting" / "deberta_verifier" / "results" / "generations"
OUT_BASE = ROOT / "data" / "results" / "baselines"
GEN_DIR = OUT_BASE / "generations"
CACHE_DIR = OUT_BASE / "results" / "prompt_cache"

MODELING_DIR = ROOT / "supporting" / "econ_hip_v1" / "src" / "modeling"
SKILL_SCRIPTS = ROOT / "src" / "verifiers"
for p in (MODELING_DIR, SKILL_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from tier1_symbolic_en import compute_anchor_density, compute_net_change_rate  # noqa: E402

FROZEN_PARAGRAPH_PROMPT = """Rewrite the following quantitative scientific paragraph so that it reads like natural, idiomatic human-written academic prose, substantially varying sentence structure and phrasing rather than making minimal word swaps.

STRICT FIDELITY REQUIREMENTS:
1. Preserve EVERY number, decimal, percentage, negative sign (-), scientific exponent, confidence/error interval, unit, significance star (*, **, ***), Table/Column/Panel/Figure/Equation/Section locator, and citation ((Author, Year) or [12]) exactly. Do not round or convert units.
2. Keep every numerical value bound to the exact same variable, group, or condition as in the original text.
3. Preserve all scope and polarity qualifiers (e.g., non-, excluding, untreated, placebo, control, unsupervised, zero-shot, insignificant, no significant effect) and exact causal vs. correlational direction (do not invert positive/negative effects or escalate associations into causal claims).
4. Keep a single cohesive academic paragraph of similar length, without markdown formatting, headings, bullet points, or added commentary.
5. Output ONLY a valid JSON object: {{"rewritten_text": "..."}}.

Original paragraph:
{input_text}"""


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def parse_rewritten_json(raw_text: str) -> str:
    s = (raw_text or "").strip()
    # Strip markdown code fences if present
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s).strip()
    # Direct JSON parse
    try:
        obj = json.loads(s)
        if isinstance(obj, dict) and isinstance(obj.get("rewritten_text"), str) and obj["rewritten_text"].strip():
            return re.sub(r"\s+", " ", obj["rewritten_text"]).strip()
    except Exception:
        pass
    # Find JSON substring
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
        # Fallback regex allowing unescaped inner quotes between "rewritten_text": " and final "}
        m = re.search(r'"rewritten_text"\s*:\s*"(.*)"\s*\}$', sub, flags=re.DOTALL)
        if m:
            txt = m.group(1)
            txt = txt.replace('\\"', '"').replace("\\n", " ").replace("\\t", " ")
            txt = re.sub(r"\s+", " ", txt).strip()
            if txt:
                return txt
    raise ValueError(f"Cannot parse rewritten_text JSON from: {s[:240]!r}")


def call_deepseek(prompt: str, cfg: Dict[str, Any], temperature: float) -> Tuple[str, Dict[str, Any]]:
    t0 = time.time()
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    model = cfg["model"]
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": 1536,
        "thinking": {"type": "disabled"},
    }
    resp = requests.post(
        url,
        headers={"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"},
        json=payload,
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()
    content = data["choices"][0]["message"].get("content") or ""
    text = parse_rewritten_json(content)
    return text, {
        "provider": "deepseek",
        "model": data.get("model") or model,
        "temperature": temperature,
        "call_sec": round(time.time() - t0, 3),
        "usage": data.get("usage", {}),
    }


def call_longcat(prompt: str, cfg: Dict[str, Any], temperature: float) -> Tuple[str, Dict[str, Any]]:
    t0 = time.time()
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    model = "LongCat-2.5"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": 4096,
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
    text = parse_rewritten_json(content)
    return text, {
        "provider": "longcat",
        "model": data.get("model") or model,
        "temperature": temperature,
        "call_sec": round(time.time() - t0, 3),
        "usage": data.get("usage", {}),
    }


def call_gemini_agy(prompt: str, model: str = "gemini-3.8-flash-low") -> Tuple[str, Dict[str, Any]]:
    AGY_CWD.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cmd = [
        AGY_BIN,
        "-p",
        prompt,
        "--model",
        model,
        "--effort",
        "low",
        "--disable-slash-commands",
        "--sandbox",
        "--output-format",
        "json",
        "--print-timeout",
        "75s",
    ]
    proc = subprocess.run(cmd, cwd=AGY_CWD, capture_output=True, text=True, timeout=85)
    if proc.returncode != 0:
        raise RuntimeError(f"agy rc={proc.returncode}: {proc.stderr[:200]}")
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    if not lines:
        raise RuntimeError(f"agy non-JSON stdout: {proc.stdout[:200]}")
    env = json.loads(lines[-1])
    if env.get("status") != "SUCCESS":
        raise RuntimeError(f"agy status={env.get('status')}: {str(env)[:200]}")
    text = parse_rewritten_json(env.get("response", ""))
    return text, {
        "provider": "gemini_agy",
        "model": model,
        "temperature": "cli_default",
        "call_sec": round(time.time() - t0, 3),
        "api_duration_sec": round(float(env.get("duration_seconds", 0.0)), 3),
        "usage": env.get("usage", {}),
    }


def run_provider(
    provider: str,
    temperature: float = 0.70,
    max_workers: int = 16,
    max_retries: int = 5,
) -> None:
    cfg_all = json.loads(CFG_PATH.read_text(encoding="utf-8"))["llm"]["providers"]
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    benchmarks = [
        ("econ", load_jsonl(V2_GEN_DIR / "econ_v2_acad_verifier_targeted_retry.jsonl")),
        ("md", load_jsonl(V2_GEN_DIR / "md_v2_acad_verifier_targeted_retry.jsonl")),
    ]

    for prefix, rows in benchmarks:
        tag = f"{prefix}_inst_{provider}_prompt"
        cache_path = CACHE_DIR / f"{tag}.cache.jsonl"
        done_map: Dict[str, Dict[str, Any]] = {}
        if cache_path.exists():
            for rec in load_jsonl(cache_path):
                if rec.get("api_ok"):
                    done_map[rec["eval_id"]] = rec
            print(f"[{tag}] Resuming with {len(done_map)}/{len(rows)} cached OK items", flush=True)

        todo = [r for r in rows if r["eval_id"] not in done_map]
        lock = threading.Lock()
        t0_wall = time.time()
        completed = len(done_map)
        failed_list: List[Dict[str, Any]] = []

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
                        out_txt, call_meta = call_longcat(prompt, cfg_all["longcat"], temperature)
                    elif provider == "gemini":
                        out_txt, call_meta = call_gemini_agy(prompt, model="gemini-3.8-flash-low")
                    else:
                        raise ValueError(f"Unknown provider: {provider}")
                    if len(out_txt.split()) < 15:
                        raise ValueError(f"Suspiciously short output ({len(out_txt.split())} words)")
                    return {
                        "eval_id": row["eval_id"],
                        "discipline": row.get("discipline", "econ_fin"),
                        "subset": row["subset"],
                        "input_text": row["input_text"],
                        "output_text": out_txt,
                        "api_ok": True,
                        "meta": {
                            "mode": f"inst_{provider}_prompt",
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

            # Unrecovered API failure: record explicitly and fall back to input_text so no sample is silently dropped
            return {
                "eval_id": row["eval_id"],
                "discipline": row.get("discipline", "econ_fin"),
                "subset": row["subset"],
                "input_text": row["input_text"],
                "output_text": row["input_text"],
                "api_ok": False,
                "meta": {
                    "mode": f"inst_{provider}_prompt",
                    "attempts": attempts,
                    "api_failed": True,
                    "api_error": last_err,
                    "provider": provider,
                    "temperature": temperature if provider != "gemini" else "cli_default",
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
                                failed_list.append({"eval_id": rec["eval_id"], "error": rec["meta"].get("api_error")})
                            if completed % 25 == 0 or completed == len(rows):
                                elapsed = time.time() - t0_wall
                                print(
                                    f"[{tag}] {completed}/{len(rows)} done "
                                    f"(fails={len(failed_list)}, elapsed={elapsed:.1f}s)",
                                    flush=True,
                                )

        wall_sec = round(time.time() - t0_wall, 2)
        ordered_records: List[Dict[str, Any]] = []
        call_secs: List[float] = []
        api_dur_secs: List[float] = []
        total_retries = 0
        n_failed = 0
        for r in rows:
            rec = done_map[r["eval_id"]]
            if not rec.get("api_ok"):
                n_failed += 1
            m = rec["meta"]
            total_retries += max(int(m.get("attempts", 1)) - 1, 0)
            if m.get("call_sec"):
                call_secs.append(float(m["call_sec"]))
            if m.get("api_duration_sec"):
                api_dur_secs.append(float(m["api_duration_sec"]))
            ordered_records.append(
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
            for rec in ordered_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        mean_call_sec = round(sum(call_secs) / max(len(call_secs), 1), 3)
        stats = {
            "mode": f"inst_{provider}_prompt",
            "provider": provider,
            "model": ordered_records[0]["meta"].get("model", provider),
            "temperature": temperature if provider != "gemini" else "cli_default",
            "n_paragraphs": len(ordered_records),
            "n_api_failed": n_failed,
            "total_api_retries": total_retries,
            "max_workers": max_workers,
            "wall_sec": wall_sec,
            "amortized_wall_sec_per_paragraph": round(wall_sec / max(len(ordered_records), 1), 3),
            "sec_per_paragraph": mean_call_sec,
            "mean_single_call_sec": mean_call_sec,
            "mean_api_duration_sec": (
                round(sum(api_dur_secs) / len(api_dur_secs), 3) if api_dur_secs else mean_call_sec
            ),
            "failed_items": failed_list,
        }
        (GEN_DIR / f"{tag}.stats.json").write_text(
            json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"[{tag}] SAVED {out_jsonl.name}: n={len(ordered_records)}, "
            f"failed={n_failed}, retries={total_retries}, mean_call={mean_call_sec}s, wall={wall_sec}s",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=("deepseek", "gemini", "longcat"), required=True)
    parser.add_argument("--temperature", type=float, default=0.70)
    parser.add_argument("--max-workers", type=int, default=16)
    parser.add_argument("--max-retries", type=int, default=5)
    args = parser.parse_args()
    run_provider(
        provider=args.provider,
        temperature=args.temperature,
        max_workers=args.max_workers,
        max_retries=args.max_retries,
    )


if __name__ == "__main__":
    main()
