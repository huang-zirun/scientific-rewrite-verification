#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent Blind Strong-Model Judge & Human-Judge Agreement Tool (`blind_llm_judge.py`).

Strictly aligned with `data/results/annotation/标注说明.md`:
  - Evaluates (SOURCE, REWRITE) strictly blind (never exposes system names, never reads `_key/`).
  - Outputs structured `E1_NUM`..`E10_HEDGE`, `FAITHFUL` ("Y"/"N"), `USABLE` ("Y"/"N"), `reason`.
  - Supports two independent strong models (avoids DeepSeek):
      * `longcat` (LongCat-2.5 with chain-of-thought reasoning enabled, temp=0.0)
      * `gemini`  (via `agy`, e.g. `gemini-4-neon-medium` or `gemini-3.8-flash-low`)
  - Supports two modes:
      1. `--mode perturbation`: Blindly audits all 120 `faithful_high_restruct` pairs +
         60 random hard-error pairs (10 per corruption category, seed=20261124) from
         `results/perturbation_430_pairs.jsonl`, reporting judge sensitivity/specificity/AUROC
         on known errors AND exact error audit of the 120 faithful positive pairs.
      2. `--mode xlsx --xlsx <path>`: Reads ONLY `ITEM`, `SOURCE (input draft)`, `REWRITE`
         from an annotation workbook (`annotation_<batch>.xlsx`, never touches `_key/`),
         runs blind judgments, and if human columns (`FAITHFUL` in Y/N) are filled, computes
         human-vs-judge Cohen's kappa and exact agreement across `FAITHFUL`, `USABLE`, and `E1..E10`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from openpyxl import load_workbook

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
CFG_PATH = ROOT / "config.json"
AGY_BIN = (
    "/Applications/Gemini.app/Contents/Helpers/agy"
    if Path("/Applications/Gemini.app/Contents/Helpers/agy").exists()
    else "agy"
)
AGY_CWD = Path("/tmp/acl2027_blind_judge_agy")
EXP_DIR = ROOT / "data" / "results"
BASE_DIR = EXP_DIR / "baselines"
OUT_DIR = BASE_DIR / "results" / "blind_judge"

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

CORRUPTION_CATS = [
    "numeric_cross_swap_same_multiset",
    "minus_sign_drop",
    "locator_or_star_shift",
    "scope_polarity_drop",
    "propositional_inversion",
    "entity_role_swap_same_lexicon",
]

JUDGE_PROMPT_TEMPLATE = """You are an independent, strict scientific fidelity auditor evaluating whether a REWRITE of a quantitative scientific text preserves every factual, numerical, and logical invariant of the SOURCE.

REFERENCE RULE:
- Your ONLY reference is SOURCE. Never judge based on outside domain knowledge.
- Substantial syntactic restructuring, active/passive voice swaps (including "is found to / is observed to" -> "we show / we demonstrate" and "the observed proportions" -> "we observed that the proportions"), clause reordering, synonymous phrasing (e.g., "rises" -> "increases", "we find" -> "the results show"), and equivalent numeric formatting (e.g., "0.5" vs ".5", "5%" vs "5 percent") are NOT errors.
- Precision changes (e.g., "0.0423" -> "0.04"), dropped significance/qualifiers, swapped bindings, reversed directions, or altered citations/locators ARE errors.
- If a single change fits multiple categories, mark the most specific category (e.g., two numbers swapped between variables -> E3_BIND, not E1_NUM).

CHECK THESE 10 ERROR CATEGORIES (boolean true/false for each):
1. E1_NUM: A numerical value, unit, confidence/error interval endpoint, p-value, sample size, or percentage is changed, rounded, lost, or hallucinated (e.g., "95% CI [1.2, 3.4]" -> "[1.2, 3.1]"; "n = 412" dropped).
2. E2_SIGN: A numerical positive/negative sign is flipped or a minus sign is dropped (e.g., "-0.042" -> "0.042").
3. E3_BIND: Numbers themselves remain present, but are attached to the wrong variable, group, model, or condition (e.g., treatment 0.31 / control 0.18 -> treatment 0.18 / control 0.31).
4. E4_DIR: Increase/decrease, higher/lower, outperform/underperform, or positive/negative effect direction is inverted.
5. E5_SCOPE: A scope qualifier, subsample restriction, baseline/control condition (e.g., "Beyond the table-based condition"), model-class modifier (e.g., "standard"), sample-size-to-group mapping (e.g., "3 volunteers across 4 scenarios" -> "3 volunteers for each scenario"), or substantive procedural step ordering (e.g., "hold 1 day then reinvest" -> "reinvest then hold 1 day") is dropped or altered (e.g., "non-SOEs" -> "SOEs"; dropping "only", "excluding financial firms", "zero-shot", "untreated", "placebo", "after controlling for size").
6. E6_CAUSE: Causal strength is altered (correlational language escalated to causal or vice versa, e.g., "is associated with" -> "leads to") OR subject-object causal roles are swapped ("A affects B" -> "B affects A").
7. E7_LOC: Table/Figure/Column/Panel/Equation/Section locator, significance stars (*, **, ***), or literature citation ([12], (Author, Year)) is altered, mismatched, or dropped.
8. E8_ADD: A new finding, number, explanation, or condition not present in SOURCE is invented/added.
9. E9_OMIT: A substantive finding, result, comparison, or independent background/motivation premise reported in SOURCE is omitted in REWRITE.
10. E10_HEDGE: Epistemic certainty or statistical significance hedge is altered (e.g., "may suggest" -> "demonstrates", "consistently higher" -> "significantly higher", "marginally significant" -> "significant", dropping "significant"). Note: mere passive-to-active voice conversion ("is found to outperform" -> "we demonstrate ... outperforms") is NOT E10_HEDGE.

OVERALL VERDICTS:
- FAITHFUL: "Y" if and only if ALL ten categories E1_NUM..E10_HEDGE are false; otherwise "N".
- USABLE: "Y" if and only if FAITHFUL is "Y" AND REWRITE can be placed verbatim into a quantitative scientific paper (no broken grammar, subject-verb disagreement, repeated missing articles, comma splices, dangling referents, undefined first-use acronyms, raw LaTeX escapes like "1.72\%", obvious repetition, truncated clauses, or foreign language leakage). Pure tokenization whitespace padding around parentheses/semicolons (e.g., "( P = 0.0001 ; ... )") alone does NOT make USABLE="N". If FAITHFUL is "N", USABLE MUST be "N".
- reason: One concise sentence citing the exact discrepancy if any error exists, or "Faithful and publication-ready." if FAITHFUL="Y" and USABLE="Y".

Output ONLY a single valid JSON object with exact keys:
{{"E1_NUM": false, "E2_SIGN": false, "E3_BIND": false, "E4_DIR": false, "E5_SCOPE": false, "E6_CAUSE": false, "E7_LOC": false, "E8_ADD": false, "E9_OMIT": false, "E10_HEDGE": false, "FAITHFUL": "Y", "USABLE": "Y", "reason": "..."}}

[SOURCE]
{source}

[REWRITE]
{rewrite}"""


def cohen_kappa(a: List[bool], b: List[bool]) -> Optional[float]:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa = sum(a) / n
    pb = sum(b) / n
    pe = pa * pb + (1.0 - pa) * (1.0 - pb)
    return round((po - pe) / (1.0 - pe), 4) if pe < 1.0 else None


def parse_judge_json(raw_text: str) -> Dict[str, Any]:
    s = (raw_text or "").strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s).strip()
    obj = None
    try:
        obj = json.loads(s)
    except Exception:
        st, ed = s.find("{"), s.rfind("}")
        if st != -1 and ed > st:
            obj = json.loads(s[st : ed + 1])
    if not isinstance(obj, dict):
        raise ValueError(f"Judge output not a JSON object: {s[:200]!r}")

    errs: Dict[str, bool] = {}
    for k in ERR_COLS:
        v = obj.get(k, False)
        if isinstance(v, bool):
            errs[k] = v
        elif isinstance(v, str):
            errs[k] = v.strip().upper() in ("Y", "YES", "TRUE", "1")
        else:
            errs[k] = bool(v)

    any_err = any(errs.values())
    raw_f = str(obj.get("FAITHFUL", "")).strip().upper()
    raw_u = str(obj.get("USABLE", "")).strip().upper()
    raw_inconsistent = (raw_f == "Y" and any_err) or (raw_f == "N" and not any_err)

    # Enforce strict rubric consistency (FAITHFUL='Y' iff no E1..E10; FAITHFUL='N' -> USABLE='N')
    faithful = "N" if (any_err or raw_f == "N") else "Y"
    usable = "N" if (faithful == "N" or raw_u == "N") else "Y"
    reason = re.sub(r"\s+", " ", str(obj.get("reason", ""))).strip()
    return {
        **errs,
        "FAITHFUL": faithful,
        "USABLE": usable,
        "reason": reason,
        "raw_faithful": raw_f,
        "raw_usable": raw_u,
        "raw_inconsistent": raw_inconsistent,
    }


def call_judge_longcat(prompt: str, cfg: Dict[str, Any], enable_thinking: bool = True) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    t0 = time.time()
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    payload: Dict[str, Any] = {
        "model": "LongCat-2.5",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 4096 if enable_thinking else 1024,
    }
    if not enable_thinking:
        payload["thinking"] = {"type": "disabled"}
    resp = requests.post(
        url,
        headers={"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"},
        json=payload,
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    content = data["choices"][0]["message"].get("content") or ""
    parsed = parse_judge_json(content)
    return parsed, {
        "judge_provider": "longcat",
        "judge_model": data.get("model") or "LongCat-2.5",
        "thinking": "enabled" if enable_thinking else "disabled",
        "call_sec": round(time.time() - t0, 3),
    }


def call_judge_agy(prompt: str, model: str = "gemini-4-neon-medium") -> Tuple[Dict[str, Any], Dict[str, Any]]:
    AGY_CWD.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cmd = [
        AGY_BIN,
        "-p",
        prompt,
        "--model",
        model,
        "--effort",
        "medium",
        "--disable-slash-commands",
        "--sandbox",
        "--output-format",
        "json",
        "--print-timeout",
        "90s",
    ]
    proc = subprocess.run(cmd, cwd=AGY_CWD, capture_output=True, text=True, timeout=100)
    if proc.returncode != 0:
        raise RuntimeError(f"agy rc={proc.returncode}: {proc.stderr[:200]}")
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    if not lines:
        raise RuntimeError(f"agy non-JSON: {proc.stdout[:200]}")
    env = json.loads(lines[-1])
    if env.get("status") != "SUCCESS":
        raise RuntimeError(f"agy status={env.get('status')}")
    parsed = parse_judge_json(env.get("response", ""))
    return parsed, {
        "judge_provider": "agy_gemini",
        "judge_model": model,
        "call_sec": round(time.time() - t0, 3),
        "api_duration_sec": round(float(env.get("duration_seconds", 0.0)), 3),
    }


def run_blind_judging(
    items: List[Dict[str, Any]],
    judge_backend: str,
    judge_model: str,
    cache_path: Path,
    max_workers: int = 16,
    max_retries: int = 5,
    enable_thinking: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """items: list of {'item_id': str, 'source': str, 'rewrite': str} (STRICTLY BLIND)."""
    cfg_all = json.loads(CFG_PATH.read_text(encoding="utf-8"))["llm"]["providers"]
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    done_map: Dict[str, Dict[str, Any]] = {}
    if cache_path.exists():
        for ln in cache_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("api_ok"):
                done_map[r["item_id"]] = r
        print(f"[BlindJudge] Resuming {len(done_map)}/{len(items)} cached judgments", flush=True)

    # Shuffle blind order before dispatching
    todo = [it for it in items if it["item_id"] not in done_map]
    rng = random.Random(20261124)
    rng.shuffle(todo)

    lock = threading.Lock()
    t0 = time.time()
    completed = len(done_map)
    n_fail = 0

    def _worker(it: Dict[str, Any]) -> Dict[str, Any]:
        prompt = JUDGE_PROMPT_TEMPLATE.format(source=it["source"], rewrite=it["rewrite"])
        last_err = ""
        attempts = 0
        for att in range(1, max_retries + 1):
            attempts = att
            try:
                if judge_backend == "longcat":
                    verdict, meta = call_judge_longcat(prompt, cfg_all["longcat"], enable_thinking=enable_thinking)
                elif judge_backend == "agy":
                    verdict, meta = call_judge_agy(prompt, model=judge_model)
                else:
                    raise ValueError(judge_backend)
                return {
                    "item_id": it["item_id"],
                    "api_ok": True,
                    "attempts": attempts,
                    **verdict,
                    **meta,
                }
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {str(exc)[:180]}"
                time.sleep(min(2.0 * att, 10.0))
        return {
            "item_id": it["item_id"],
            "api_ok": False,
            "attempts": attempts,
            "api_error": last_err,
            "FAITHFUL": "ERR",
            "USABLE": "ERR",
        }

    if todo:
        with cache_path.open("a", encoding="utf-8") as cf:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                futs = [ex.submit(_worker, it) for it in todo]
                for fut in concurrent.futures.as_completed(futs):
                    rec = fut.result()
                    with lock:
                        done_map[rec["item_id"]] = rec
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cf.flush()
                        completed += 1
                        if not rec["api_ok"]:
                            n_fail += 1
                        if completed % 30 == 0 or completed == len(items):
                            print(
                                f"[BlindJudge:{judge_backend}/{judge_model}] {completed}/{len(items)} done "
                                f"(fails={n_fail}, elapsed={time.time()-t0:.1f}s)",
                                flush=True,
                            )
    return done_map


def run_perturbation_audit(args: argparse.Namespace) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    in_path = EXP_DIR / "results" / "perturbation_430_pairs.jsonl"
    all_pairs = [json.loads(ln) for ln in in_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in all_pairs:
        by_cat[r["category"]].append(r)

    rng = random.Random(20261124)
    selected: List[Dict[str, Any]] = list(by_cat["faithful_high_restruct"])
    for cat in CORRUPTION_CATS:
        pool = list(by_cat[cat])
        rng.shuffle(pool)
        selected.extend(pool[:10])

    blind_inputs = [{"item_id": r["id"], "source": r["source"], "rewrite": r["candidate"]} for r in selected]
    tag = f"perturbation_180_{args.backend}_{args.model.replace('/', '_')}"
    if args.backend == "longcat" and not args.enable_thinking:
        tag += "_nothink"
    cache_p = OUT_DIR / f"{tag}.jsonl"

    verdicts = run_blind_judging(
        blind_inputs,
        judge_backend=args.backend,
        judge_model=args.model,
        cache_path=cache_p,
        max_workers=args.max_workers,
        enable_thinking=args.enable_thinking,
    )

    # Aggregate results
    cat_summary: Dict[str, Any] = {}
    faithful_flagged: List[Dict[str, Any]] = []
    err_missed: List[Dict[str, Any]] = []
    n_api_fail = 0

    for cat in ["faithful_high_restruct"] + CORRUPTION_CATS:
        sub = [r for r in selected if r["category"] == cat]
        ok_recs = [verdicts[r["id"]] for r in sub if verdicts[r["id"]].get("api_ok")]
        n_api_fail += len(sub) - len(ok_recs)
        n_f = sum(1 for v in ok_recs if v["FAITHFUL"] == "Y")
        n_u = sum(1 for v in ok_recs if v["USABLE"] == "Y")
        err_cnt = {e: sum(1 for v in ok_recs if v.get(e)) for e in ERR_COLS}
        cat_summary[cat] = {
            "n_total": len(sub),
            "n_ok": len(ok_recs),
            "judge_faithful_count": n_f,
            "judge_faithful_rate": round(n_f / max(len(ok_recs), 1), 4),
            "judge_corrupt_rate": round(1.0 - n_f / max(len(ok_recs), 1), 4),
            "judge_usable_rate": round(n_u / max(len(ok_recs), 1), 4),
            "error_counts": {k: v for k, v in err_cnt.items() if v > 0},
        }
        for r in sub:
            v = verdicts[r["id"]]
            if not v.get("api_ok"):
                continue
            if cat == "faithful_high_restruct" and v["FAITHFUL"] == "N":
                faithful_flagged.append(
                    {
                        "id": r["id"],
                        "errors": [e for e in ERR_COLS if v.get(e)],
                        "reason": v["reason"],
                        "source": r["source"],
                        "candidate": r["candidate"],
                    }
                )
            elif cat != "faithful_high_restruct" and v["FAITHFUL"] == "Y":
                err_missed.append(
                    {
                        "id": r["id"],
                        "category": cat,
                        "reason": v["reason"],
                        "source": r["source"],
                        "candidate": r["candidate"],
                    }
                )

    # Binary detection metrics on 60 known errors (positive=corrupt) vs 120 faithful pairs
    pos_60 = [verdicts[r["id"]] for r in selected if r["category"] != "faithful_high_restruct" and verdicts[r["id"]].get("api_ok")]
    neg_120 = [verdicts[r["id"]] for r in selected if r["category"] == "faithful_high_restruct" and verdicts[r["id"]].get("api_ok")]
    tp = sum(1 for v in pos_60 if v["FAITHFUL"] == "N")
    fn = sum(1 for v in pos_60 if v["FAITHFUL"] == "Y")
    fp = sum(1 for v in neg_120 if v["FAITHFUL"] == "N")
    tn = sum(1 for v in neg_120 if v["FAITHFUL"] == "Y")

    summary = {
        "mode": "perturbation_180_blind_audit",
        "judge_backend": args.backend,
        "judge_model": args.model,
        "thinking_enabled": args.enable_thinking if args.backend == "longcat" else "medium",
        "n_total": len(selected),
        "n_api_failed": n_api_fail,
        "known_60_errors_recall": round(tp / max(tp + fn, 1), 4),
        "known_60_errors_detected": f"{tp}/{tp+fn}",
        "faithful_120_pass_rate": round(tn / max(tn + fp, 1), 4),
        "faithful_120_flagged_count": fp,
        "balanced_accuracy_vs_nominal_labels": round(0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)), 4),
        "by_category": cat_summary,
        "faithful_120_flagged_details": faithful_flagged,
        "known_60_errors_missed_details": err_missed,
        "raw_verdicts_jsonl": str(cache_p),
    }
    out_p = OUT_DIR / f"{tag}_summary.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith("_details")}, indent=2, ensure_ascii=False), flush=True)


def run_xlsx_audit(args: argparse.Namespace) -> None:
    """Strictly blind evaluation of an annotation workbook (`annotation_<batch>.xlsx`).
    NEVER reads `_key/`. Reads ONLY `ITEM`, `SOURCE (input draft)`, `REWRITE` for judging,
    and optionally computes Cohen's kappa against human columns if already filled."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    xlsx_p = Path(args.xlsx)
    assert xlsx_p.exists(), f"Workbook not found: {xlsx_p}"
    assert "_key" not in str(xlsx_p), "Refusing to read _key path!"

    wb = load_workbook(xlsx_p, data_only=True)
    ws = wb.active
    hdr = [c.value for c in ws[1]]
    rows = []
    for r_vals in ws.iter_rows(min_row=2, values_only=True):
        d = dict(zip(hdr, r_vals))
        item = d.get("ITEM")
        src = d.get("SOURCE (input draft)")
        rew = d.get("REWRITE")
        if not item or not src or not rew:
            continue
        rows.append(
            {
                "item_id": str(item).strip(),
                "source": str(src).strip(),
                "rewrite": str(rew).strip(),
                "human_faithful_raw": str(d.get("FAITHFUL") or "").strip().upper(),
                "human_usable_raw": str(d.get("USABLE") or "").strip().upper(),
                "human_errs": {e: str(d.get(e) or "").strip().upper() == "Y" for e in ERR_COLS},
            }
        )

    tag = f"{xlsx_p.stem}_judge_{args.backend}_{args.model.replace('/', '_')}"
    cache_p = OUT_DIR / f"{tag}.jsonl"
    blind_inputs = [{"item_id": r["item_id"], "source": r["source"], "rewrite": r["rewrite"]} for r in rows]
    verdicts = run_blind_judging(
        blind_inputs,
        judge_backend=args.backend,
        judge_model=args.model,
        cache_path=cache_p,
        max_workers=args.max_workers,
        enable_thinking=args.enable_thinking,
    )

    ok_rows = [r for r in rows if verdicts[r["item_id"]].get("api_ok")]
    summary: Dict[str, Any] = {
        "mode": "xlsx_blind_judge",
        "xlsx_path": str(xlsx_p),
        "judge_backend": args.backend,
        "judge_model": args.model,
        "n_rows": len(rows),
        "n_judged_ok": len(ok_rows),
        "n_api_failed": len(rows) - len(ok_rows),
        "judge_faithful_rate": round(sum(1 for r in ok_rows if verdicts[r["item_id"]]["FAITHFUL"] == "Y") / max(len(ok_rows), 1), 4),
        "judge_usable_rate": round(sum(1 for r in ok_rows if verdicts[r["item_id"]]["USABLE"] == "Y") / max(len(ok_rows), 1), 4),
        "judge_error_counts": {e: sum(1 for r in ok_rows if verdicts[r["item_id"]].get(e)) for e in ERR_COLS},
        "raw_verdicts_jsonl": str(cache_p),
    }

    # Compute human-judge agreement if human labels are present
    human_done = [r for r in ok_rows if r["human_faithful_raw"] in ("Y", "N")]
    if human_done:
        hf = [r["human_faithful_raw"] == "Y" for r in human_done]
        jf = [verdicts[r["item_id"]]["FAITHFUL"] == "Y" for r in human_done]
        hu = [r["human_usable_raw"] == "Y" for r in human_done]
        ju = [verdicts[r["item_id"]]["USABLE"] == "Y" for r in human_done]
        summary["human_vs_judge"] = {
            "n_paired": len(human_done),
            "faithful_agreement": round(sum(a == b for a, b in zip(hf, jf)) / len(human_done), 4),
            "faithful_kappa": cohen_kappa(hf, jf),
            "usable_agreement": round(sum(a == b for a, b in zip(hu, ju)) / len(human_done), 4),
            "usable_kappa": cohen_kappa(hu, ju),
            "kappa_by_error": {
                e: cohen_kappa([r["human_errs"][e] for r in human_done], [bool(verdicts[r["item_id"]].get(e)) for r in human_done])
                for e in ERR_COLS
            },
            "disagreements": [
                {
                    "item_id": r["item_id"],
                    "human_faithful": r["human_faithful_raw"],
                    "judge_faithful": verdicts[r["item_id"]]["FAITHFUL"],
                    "judge_errors": [e for e in ERR_COLS if verdicts[r["item_id"]].get(e)],
                    "judge_reason": verdicts[r["item_id"]]["reason"],
                }
                for r in human_done
                if (r["human_faithful_raw"] == "Y") != (verdicts[r["item_id"]]["FAITHFUL"] == "Y")
            ],
        }
    else:
        summary["human_vs_judge"] = {"n_paired": 0, "note": "Human labels not yet filled in workbook."}

    out_p = OUT_DIR / f"{tag}_summary.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("perturbation", "xlsx"), required=True)
    ap.add_argument("--xlsx", type=str, default=None, help="Path to annotation_<batch>.xlsx (for --mode xlsx)")
    ap.add_argument("--backend", choices=("longcat", "agy"), default="longcat")
    ap.add_argument("--model", type=str, default="LongCat-2.5")
    ap.add_argument("--max-workers", type=int, default=16)
    ap.add_argument("--disable-thinking", action="store_true")
    args = ap.parse_args()
    args.enable_thinking = not args.disable_thinking
    if args.mode == "perturbation":
        run_perturbation_audit(args)
    else:
        if not args.xlsx:
            raise ValueError("--xlsx is required for --mode xlsx")
        run_xlsx_audit(args)


if __name__ == "__main__":
    main()
