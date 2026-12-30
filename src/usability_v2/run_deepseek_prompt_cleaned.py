#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run fixed-prompt single-pass `DeepSeek-V4.1-Flash` baseline on all 465 Step-A cleaned inputs.

- 0% GPU (pure DeepSeek API).
- Reuses frozen `baselines/generations/{econ,md}_inst_deepseek_prompt.jsonl` byte-for-byte
  for all 389 unchanged paragraphs (`changed == False`).
- Calls DeepSeek-V4.1-Flash (`thinking={"type": "disabled"}`, `temperature=0.70`) with the
  exact frozen `FROZEN_PARAGRAPH_PROMPT` on the 76 cleaned paragraphs (51 Econ + 25 Four-Disc).
- Writes aligned `usability_v2/generations/{econ,md}_inst_deepseek_prompt_cleaned465.jsonl`.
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
from pathlib import Path
from typing import Any, Dict, List, Tuple

import requests

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
CFG_PATH = ROOT / "config.json"
EXP24 = ROOT / "data" / "results"
BASE_GEN = EXP24 / "baselines" / "generations"
V2_DIR = EXP24 / "usability_v2"
V2_CACHE = V2_DIR / "cache"
V2_GEN = V2_DIR / "generations"

P1_MOD = ROOT / "supporting" / "econ_hip_v1" / "src" / "modeling"
SKILL_SCRIPTS = ROOT / "src" / "verifiers"
for p in (P1_MOD, SKILL_SCRIPTS):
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
    if not path.exists():
        return []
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
    st, ed = s.find("{"), s.rfind("}")
    if st != -1 and ed > st:
        sub = s[st : ed + 1]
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
    raise ValueError(f"Cannot parse rewritten_text JSON from: {s[:200]!r}")


def call_deepseek_prompt(input_text: str, ds_cfg: Dict[str, Any], temperature: float = 0.70, max_retries: int = 5) -> Dict[str, Any]:
    prompt = FROZEN_PARAGRAPH_PROMPT.format(input_text=input_text)
    url = ds_cfg["base_url"].rstrip("/") + "/chat/completions"
    last_err = ""
    for att in range(1, max_retries + 1):
        t0 = time.time()
        try:
            payload = {
                "model": ds_cfg["model"],
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": 1536,
                "thinking": {"type": "disabled"},
            }
            resp = requests.post(
                url,
                headers={"Authorization": f"Bearer {ds_cfg['api_key']}", "Content-Type": "application/json"},
                json=payload,
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"].get("content") or ""
            out_txt = parse_rewritten_json(content)
            if len(out_txt.split()) < 15:
                raise ValueError(f"Suspiciously short output ({len(out_txt.split())} words)")
            return {
                "api_ok": True,
                "attempts": att,
                "output_text": out_txt,
                "model": data.get("model") or ds_cfg["model"],
                "temperature": temperature,
                "call_sec": round(time.time() - t0, 3),
                "usage": data.get("usage", {}),
            }
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {str(exc)[:180]}"
            time.sleep(min(2.0 * att, 6.0))
    return {"api_ok": False, "attempts": max_retries, "output_text": "", "error": last_err}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-workers", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.70)
    args = ap.parse_args()

    V2_CACHE.mkdir(parents=True, exist_ok=True)
    V2_GEN.mkdir(parents=True, exist_ok=True)

    ds_cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))["llm"]["providers"]["deepseek"]
    cleaned_465 = json.loads((V2_DIR / "cleaned_465_inputs.json").read_text(encoding="utf-8"))
    cache_p = V2_CACHE / "deepseek_prompt_cleaned_cache.jsonl"

    cache: Dict[str, Dict[str, Any]] = {}
    for rec in load_jsonl(cache_p):
        if rec.get("api_ok") and rec.get("input_sha1"):
            cache[rec["input_sha1"]] = rec

    todo: List[Tuple[str, str, Dict[str, Any]]] = []
    for pref in ("econ", "md"):
        for r in cleaned_465[pref]:
            if not r["changed"]:
                continue
            sh = hashlib.sha1(r["cleaned_input"].encode("utf-8")).hexdigest()[:16]
            if sh not in cache:
                todo.append((pref, sh, r))

    print(f"[DeepSeek-Prompt-Cleaned] cached={len(cache)} todo={len(todo)}", flush=True)
    lock = threading.Lock()
    t0 = time.time()
    n_fail = 0
    if todo:
        with cache_p.open("a", encoding="utf-8") as cf:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as ex:
                futs = {
                    ex.submit(call_deepseek_prompt, r["cleaned_input"], ds_cfg, args.temperature): (pref, sh, r)
                    for pref, sh, r in todo
                }
                done_c = 0
                for fut in concurrent.futures.as_completed(futs):
                    pref, sh, r = futs[fut]
                    res = fut.result()
                    rec = {
                        "pref": pref,
                        "eval_id": r["eval_id"],
                        "input_sha1": sh,
                        **res,
                    }
                    with lock:
                        if rec["api_ok"]:
                            cache[sh] = rec
                        else:
                            n_fail += 1
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cf.flush()
                        done_c += 1
                        if done_c % 20 == 0 or done_c == len(todo):
                            print(
                                f"  [DS-Prompt-Cleaned] {done_c}/{len(todo)} done (fails={n_fail}, {time.time()-t0:.1f}s)",
                                flush=True,
                            )

    for pref in ("econ", "md"):
        frozen_rows = {
            r["eval_id"]: r for r in load_jsonl(BASE_GEN / f"{pref}_inst_deepseek_prompt.jsonl")
        }
        out_rows: List[Dict[str, Any]] = []
        n_reused = 0
        n_fresh = 0
        for r in cleaned_465[pref]:
            eid = r["eval_id"]
            if not r["changed"]:
                fr = dict(frozen_rows[eid])
                fr["input_text"] = r["cleaned_input"]
                out_rows.append(fr)
                n_reused += 1
            else:
                sh = hashlib.sha1(r["cleaned_input"].encode("utf-8")).hexdigest()[:16]
                cr = cache.get(sh)
                if not cr or not cr.get("api_ok"):
                    raise RuntimeError(f"Missing DeepSeek prompt generation for cleaned {eid}")
                out_txt = cr["output_text"]
                out_rows.append(
                    {
                        "eval_id": eid,
                        "discipline": r.get("discipline", "econ_fin"),
                        "subset": r["subset"],
                        "input_text": r["cleaned_input"],
                        "output_text": out_txt,
                        "meta": {
                            "mode": "inst_deepseek_prompt_cleaned",
                            "upstream_cleaned": True,
                            "rules_applied": r["rules_applied"],
                            "anchor_density": compute_anchor_density(r["cleaned_input"]),
                            "net_change_rate": compute_net_change_rate(r["cleaned_input"], out_txt),
                            "call_sec": cr.get("call_sec", 0.0),
                        },
                    }
                )
                n_fresh += 1

        out_p = V2_GEN / f"{pref}_inst_deepseek_prompt_cleaned465.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for row in out_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        mean_ncr = sum(x["meta"]["net_change_rate"] for x in out_rows) / len(out_rows)
        print(
            f"[WROTE {out_p.name}] total={len(out_rows)} reused={n_reused} fresh={n_fresh} mean_R={mean_ncr:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
