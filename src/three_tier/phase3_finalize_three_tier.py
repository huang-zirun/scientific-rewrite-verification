#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 3 of `ours_three_tier`:
  1. Runs Tier 3a audit-only selection (`DeepSeek-V4.1-Flash`, thinking mode) on the Phase-2
     low-temperature base-model retry candidates (`three_tier/cache/{econ,md}_tier3_retry_cands.json`)
     produced by `@detectors`. Segments with still zero `faithful=='Y' & usable=='Y'` candidates
     safely roll back to their original source segment.
  2. Runs Tier 3b paragraph-level cross-sentence audit (`DeepSeek-V4.1-Flash`, thinking mode)
     on all 465 assembled paragraphs (numbered `[1]..[m]`), checking for dangling cross-sentence
     coreference, dropped first-mention acronym definitions, cross-sentence contradictions, or
     paragraph-level incoherence.
     - For any flagged segment index, if a runner-up `faithful=='Y' & usable=='Y'` candidate exists,
       substitutes it and re-audits the paragraph once; otherwise safely rolls back that single
       segment to the source sentence.
  3. Applies final paragraph-level `audit_econ_rewrite(..., forbid_ai_cliches=False, strict_acronyms=False)`
     safety lock (v2.1).
  4. Saves aligned `three_tier/generations/{econ,md}_ours_three_tier.jsonl` + `.stats.json`
     and `three_tier/results/three_tier_summary.json`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
CFG_PATH = ROOT / "config.json"
AV_GEN_DIR = ROOT / "supporting" / "deberta_verifier" / "results" / "generations"
P1_MOD = ROOT / "supporting" / "econ_hip_v1" / "src" / "modeling"
SKILL_SCRIPTS = ROOT / "src" / "verifiers"
TT_DIR = ROOT / "data" / "results" / "three_tier"
SRC_DIR = TT_DIR / "src"
CACHE_DIR = TT_DIR / "cache"
GEN_DIR = TT_DIR / "generations"
RES_DIR = TT_DIR / "results"

for p in (SRC_DIR, P1_MOD, SKILL_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from check_econ_rewrite_en import audit_econ_rewrite  # noqa: E402
from phase1_tier3a_select import (  # noqa: E402
    call_deepseek_tier3a,
    has_new_raw_latex,
)
from tier1_symbolic_en import (  # noqa: E402
    check_tier1_segment,
    compute_anchor_density,
    compute_net_change_rate,
)

TIER3B_PROMPT_TEMPLATE = """You are a strict academic copy-editor performing a final paragraph-level cross-sentence consistency audit. Do NOT rewrite anything; ONLY compare the numbered REWRITTEN paragraph sentences [1]..[m] against the ORIGINAL paragraph.

Check ONLY for real paragraph-level or cross-sentence defects:
1. Dangling cross-sentence coreference or broken pronoun reference ("this", "they", "these results") whose antecedent disappeared or shifted.
2. Dropped first-mention acronym definition (an acronym is defined on first mention in ORIGINAL, but the full name was dropped in REWRITTEN leaving an undefined acronym).
3. Cross-sentence factual contradiction or attribution mismatch between sentences.
4. Any obvious residual sentence-level factual/scope error or publication-blocking grammatical/coherence defect missed in sentence-by-sentence review.

Do NOT flag harmless stylistic differences, sentence-order variations, or minor punctuation spacing.
If the paragraph is factually faithful and publication-ready as a cohesive academic paragraph, return:
{{"ok": true}}
Otherwise, identify ONLY the specific 1-based sentence indices `[1]..[m]` that contain defects and need replacement/rollback:
{{"ok": false, "bad_indices": [2, 5], "reason": "one concise sentence explaining the defect"}}

Return ONLY a single valid JSON object with no markdown fences or extra text (keep internal reasoning concise and decisive).

[ORIGINAL PARAGRAPH]
{orig_para}

[REWRITTEN PARAGRAPH (numbered sentences [1]..[{n_sents}])]
{numbered_rew}"""


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def parse_tier3b_json(raw_text: str, n_sents: int) -> Dict[str, Any]:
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
    if not isinstance(obj, dict) or "ok" not in obj:
        raise ValueError(f"Invalid Tier3b JSON: {s[:200]!r}")
    ok = bool(obj["ok"])
    bad_idx: List[int] = []
    if not ok:
        raw_bad = obj.get("bad_indices", [])
        if isinstance(raw_bad, list):
            for x in raw_bad:
                try:
                    ix = int(x)
                    if 1 <= ix <= n_sents and ix not in bad_idx:
                        bad_idx.append(ix)
                except Exception:
                    pass
    return {
        "ok": ok if (ok or len(bad_idx) == 0) else False,
        "bad_indices": bad_idx,
        "reason": str(obj.get("reason", "")).strip()[:240],
    }


def call_deepseek_tier3b(
    orig_para: str,
    rew_segs: List[str],
    ds_cfg: Dict[str, Any],
    max_retries: int = 5,
) -> Dict[str, Any]:
    numbered = "\n".join(f"[{i+1}] {s}" for i, s in enumerate(rew_segs))
    prompt = TIER3B_PROMPT_TEMPLATE.format(
        orig_para=orig_para, n_sents=len(rew_segs), numbered_rew=numbered
    )
    url = ds_cfg["base_url"].rstrip("/") + "/chat/completions"
    last_err = ""
    for att in range(1, max_retries + 1):
        t0 = time.time()
        try:
            mt = 8192 if att <= 2 else 12288
            payload = {
                "model": ds_cfg["model"],
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": mt,
            }
            resp = requests.post(
                url,
                headers={"Authorization": f"Bearer {ds_cfg['api_key']}", "Content-Type": "application/json"},
                json=payload,
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
            msg = data["choices"][0]["message"]
            verdict = parse_tier3b_json(msg.get("content") or "", len(rew_segs))
            return {
                "api_ok": True,
                "attempts": att,
                "call_sec": round(time.time() - t0, 3),
                "has_reasoning": bool(msg.get("reasoning_content")),
                **verdict,
            }
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {str(exc)[:180]}"
            time.sleep(min(2.0 * att, 8.0))
    return {
        "api_ok": False,
        "attempts": max_retries,
        "call_sec": 0.0,
        "ok": True,
        "bad_indices": [],
        "reason": f"API_ERROR: {last_err}",
    }


def normalize_retry_cands_file(path: Path, flat_segs: List[str]) -> Tuple[Dict[int, List[Dict[str, Any]]], float]:
    """Flexible loader for Phase-2 `{econ,md}_tier3_retry_cands.json` produced by `@detectors`.
    Accepts either:
      - {"items": {seg_idx_str: [{"text": ..., "ncr": ..., "harm": ...} | str, ...]}}
      - {"retry_cands": {seg_idx_str: [...]}} or {"cands": {seg_idx_str: [...]}}
      - {"items": [{"seg_idx": i, "candidates": [...]}]}
      - plain dict {seg_idx_str: [...]}
    Applies Tier-1 + raw-LaTeX safety check if raw strings were passed.
    """
    if not path.exists():
        print(f"[WARN] Retry cands file not found: {path} (proceeding with empty retry pool)", flush=True)
        return {}, 0.0
    raw = json.loads(path.read_text(encoding="utf-8"))
    mlx_sec = float(raw.get("wall_sec", raw.get("mlx_wall_sec", raw.get("extra_wall_sec", 0.0)))) if isinstance(raw, dict) else 0.0

    mapping: Dict[int, List[Any]] = {}
    if isinstance(raw, dict):
        if isinstance(raw.get("items"), list):
            for it in raw["items"]:
                idx = int(it["seg_idx"])
                c_list = it.get("t12_cands", it.get("survivors", it.get("candidates", it.get("cands", []))))
                mapping[idx] = c_list
        else:
            container = raw.get("t12_cands") or raw.get("retry_cands") or raw.get("survivors") or raw.get("cands") or raw.get("items") or raw
            if isinstance(container, dict):
                for k, v in container.items():
                    if str(k).isdigit() and isinstance(v, list):
                        mapping[int(k)] = v

    clean_map: Dict[int, List[Dict[str, Any]]] = {}
    for seg_idx, clist in mapping.items():
        s_orig = flat_segs[seg_idx]
        seen = set()
        kept = []
        for c in clist:
            if isinstance(c, dict):
                txt = str(c.get("text", "")).strip()
                ncr = c.get("ncr", c.get("net_change_rate"))
                harm = float(c.get("harm", c.get("harmonic_score", 0.9)))
            else:
                txt = str(c or "").strip()
                ncr = None
                harm = 0.9
            if not txt or txt in seen or has_new_raw_latex(s_orig, txt):
                continue
            seen.add(txt)
            if ncr is None:
                chk = check_tier1_segment(
                    s_orig, txt, min_len_ratio=0.70, max_len_ratio=1.32, strict_acronyms=False, forbid_ai_cliches=True
                )
                if not (chk["passed"] and chk["net_change_rate"] >= 0.08):
                    continue
                ncr = float(chk["net_change_rate"])
            else:
                ncr = float(ncr)
            kept.append({"text": txt, "ncr": ncr, "harm": harm})
        kept.sort(key=lambda x: (x["ncr"], x["harm"]), reverse=True)
        if kept:
            clean_map[seg_idx] = kept
    return clean_map, mlx_sec


def finalize_bench(pref: str, ds_cfg: Dict[str, Any], max_workers: int = 28) -> Dict[str, Any]:
    ref_rows = load_jsonl(AV_GEN_DIR / f"{pref}_v2_acad_verifier_targeted_retry.jsonl")
    t12 = json.loads((CACHE_DIR / f"{pref}_t12_survivors.json").read_text(encoding="utf-8"))
    init_sel = json.loads((CACHE_DIR / f"{pref}_tier3a_init_selections.json").read_text(encoding="utf-8"))

    spans: List[Tuple[int, int]] = [tuple(x) for x in t12["spans"]]
    flat_segs: List[str] = t12["flat_segs"]
    selections: Dict[int, Dict[str, Any]] = {int(k): v for k, v in init_sel["selections"].items()}

    # 1. Tier 3a on Phase-2 retry candidates
    retry_map, retry_mlx_sec = normalize_retry_cands_file(CACHE_DIR / f"{pref}_tier3_retry_cands.json", flat_segs)
    retry_todo_indices = sorted(i for i in retry_map if i not in selections)
    retry_cache_p = CACHE_DIR / f"{pref}_tier3a_retry_audit.jsonl"

    retry_done: Dict[int, Dict[str, Any]] = {}
    if retry_cache_p.exists():
        for r in load_jsonl(retry_cache_p):
            if r.get("api_ok"):
                retry_done[int(r["seg_idx"])] = r

    todo = [i for i in retry_todo_indices if i not in retry_done]
    lock = threading.Lock()
    t0_r = time.time()
    n_retry_api_fail = 0
    if todo:
        with retry_cache_p.open("a", encoding="utf-8") as cf:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                futs = {ex.submit(call_deepseek_tier3a, flat_segs[i], retry_map[i], ds_cfg): i for i in todo}
                done_c = len(retry_done)
                for fut in concurrent.futures.as_completed(futs):
                    idx = futs[fut]
                    rec = {"seg_idx": idx, "n_cands": len(retry_map[idx]), **fut.result()}
                    with lock:
                        retry_done[idx] = rec
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cf.flush()
                        done_c += 1
                        if not rec["api_ok"]:
                            n_retry_api_fail += 1
                        if done_c % 50 == 0 or done_c == len(retry_todo_indices):
                            print(
                                f"[Tier3a-Retry {pref}] {done_c}/{len(retry_todo_indices)} done "
                                f"(fails={n_retry_api_fail}, elapsed={time.time()-t0_r:.1f}s)",
                                flush=True,
                            )
    retry_t3a_wall = round(time.time() - t0_r, 2)

    n_retry_recovered = 0
    for idx in retry_todo_indices:
        rec = retry_done.get(idx)
        if not rec or not rec.get("api_ok"):
            continue
        verdicts = rec["verdicts"]
        passing = []
        for k_i, c_obj in enumerate(retry_map[idx]):
            v = verdicts[f"C{k_i+1}"]
            if v["faithful"] == "Y" and v["usable"] == "Y":
                passing.append(c_obj)
        passing.sort(key=lambda x: (x["ncr"], x["harm"]), reverse=True)
        if passing:
            n_retry_recovered += 1
            selections[idx] = {
                "winner": passing[0],
                "backups": passing[1:],
                "n_passing": len(passing),
                "from_retry": True,
            }

    print(
        f"[Phase3 {pref}] After Tier3a+Retry: selected={len(selections)}/{len(flat_segs)} "
        f"(recovered {n_retry_recovered}/{len(retry_todo_indices)} retryable segs; "
        f"pre-Tier3b fallback={len(flat_segs)-len(selections)} [{(len(flat_segs)-len(selections))/len(flat_segs)*100:.2f}%])",
        flush=True,
    )

    # 2. Tier 3b paragraph-level cross-sentence audit
    t3b_cache_p = CACHE_DIR / f"{pref}_tier3b_para_audit.jsonl"
    t3b_done: Dict[int, Dict[str, Any]] = {}
    if t3b_cache_p.exists():
        for r in load_jsonl(t3b_cache_p):
            if r.get("api_ok"):
                t3b_done[int(r["para_idx"])] = r

    # Build initial assembled segment lists per paragraph
    para_cur_segs: List[List[str]] = []
    for p_idx, (st, ed) in enumerate(spans):
        segs_p = [selections[s_i]["winner"]["text"] if s_i in selections else flat_segs[s_i] for s_i in range(st, ed)]
        para_cur_segs.append(segs_p)

    todo_paras = [p_i for p_i in range(len(ref_rows)) if p_i not in t3b_done]
    t0_3b = time.time()
    n_3b_api_fail = 0
    if todo_paras:
        with t3b_cache_p.open("a", encoding="utf-8") as cf:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, 24)) as ex:
                futs = {
                    ex.submit(call_deepseek_tier3b, ref_rows[p_i]["input_text"], para_cur_segs[p_i], ds_cfg): p_i
                    for p_i in todo_paras
                }
                done_p = len(t3b_done)
                for fut in concurrent.futures.as_completed(futs):
                    p_i = futs[fut]
                    rec = {"para_idx": p_i, "eval_id": ref_rows[p_i]["eval_id"], **fut.result()}
                    with lock:
                        t3b_done[p_i] = rec
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cf.flush()
                        done_p += 1
                        if not rec["api_ok"]:
                            n_3b_api_fail += 1
                        if done_p % 50 == 0 or done_p == len(ref_rows):
                            print(
                                f"[Tier3b {pref}] {done_p}/{len(ref_rows)} paras audited "
                                f"(fails={n_3b_api_fail}, elapsed={time.time()-t0_3b:.1f}s)",
                                flush=True,
                            )

    # Apply Tier 3b fixes: substitute runner-up if available and re-check once, else roll back flagged segment
    n_3b_flagged_paras = 0
    n_3b_replaced_with_backup = 0
    n_3b_rolled_back_segs = 0
    n_3b_rechecks = 0
    final_segs_by_para: List[List[str]] = [list(x) for x in para_cur_segs]
    fb_flags_by_para: List[List[bool]] = [
        [(s_i not in selections) for s_i in range(st, ed)] for (st, ed) in spans
    ]

    recheck_jobs: List[Tuple[int, List[int], List[str], List[bool]]] = []
    for p_i, (st, ed) in enumerate(spans):
        v = t3b_done[p_i]
        if v.get("ok", True) or not v.get("bad_indices"):
            continue
        n_3b_flagged_paras += 1
        segs_mod = list(final_segs_by_para[p_i])
        fbs_mod = list(fb_flags_by_para[p_i])
        used_backup = False
        for one_based in v["bad_indices"]:
            loc_i = one_based - 1
            s_i = st + loc_i
            if s_i in selections and selections[s_i].get("backups"):
                segs_mod[loc_i] = selections[s_i]["backups"][0]["text"]
                fbs_mod[loc_i] = False
                used_backup = True
            else:
                segs_mod[loc_i] = flat_segs[s_i]
                fbs_mod[loc_i] = True
                n_3b_rolled_back_segs += 1
        if used_backup:
            recheck_jobs.append((p_i, v["bad_indices"], segs_mod, fbs_mod))
        else:
            final_segs_by_para[p_i] = segs_mod
            fb_flags_by_para[p_i] = fbs_mod

    if recheck_jobs:
        n_3b_rechecks = len(recheck_jobs)
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(recheck_jobs), 16)) as ex:
            futs = {
                ex.submit(call_deepseek_tier3b, ref_rows[p_i]["input_text"], segs_mod, ds_cfg): (p_i, orig_bads, segs_mod, fbs_mod)
                for (p_i, orig_bads, segs_mod, fbs_mod) in recheck_jobs
            }
            for fut in concurrent.futures.as_completed(futs):
                p_i, orig_bads, segs_mod, fbs_mod = futs[fut]
                st, ed = spans[p_i]
                v2 = fut.result()
                if v2.get("ok", True):
                    final_segs_by_para[p_i] = segs_mod
                    fb_flags_by_para[p_i] = fbs_mod
                    n_3b_replaced_with_backup += sum(1 for b in orig_bads if not fbs_mod[b - 1])
                else:
                    # Roll back any still-flagged segments (or originally flagged backups)
                    to_rb = set(v2.get("bad_indices", [])) | set(orig_bads)
                    for one_based in to_rb:
                        loc_i = one_based - 1
                        if 0 <= loc_i < (ed - st):
                            segs_mod[loc_i] = flat_segs[st + loc_i]
                            if not fbs_mod[loc_i]:
                                fbs_mod[loc_i] = True
                                n_3b_rolled_back_segs += 1
                    final_segs_by_para[p_i] = segs_mod
                    fb_flags_by_para[p_i] = fbs_mod

    t3b_wall = round(time.time() - t0_3b, 2)

    # 3. Assemble final paragraphs with v2.1 paragraph-level safety lock
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    out_records: List[Dict[str, Any]] = []
    para_rollbacks = 0
    tot_fb_segs = 0

    for p_i, (st, ed) in enumerate(spans):
        row = ref_rows[p_i]
        orig_p = row["input_text"]
        segs_p = list(final_segs_by_para[p_i])
        fbs_p = list(fb_flags_by_para[p_i])
        joined = " ".join(segs_p).strip()
        n_fb = sum(1 for f in fbs_p if f)
        para_locked = False
        if not audit_econ_rewrite(orig_p, joined, forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption:
            repaired = list(segs_p)
            for loc_s in range(ed - st):
                repaired[loc_s] = flat_segs[st + loc_s]
                if audit_econ_rewrite(
                    orig_p, " ".join(repaired), forbid_ai_cliches=False, strict_acronyms=False
                ).zero_factual_corruption:
                    joined = " ".join(repaired).strip()
                    # All units through this position have been restored.
                    n_fb = loc_s + 1 + sum(fbs_p[loc_s + 1:])
                    break
            else:
                joined = orig_p
                n_fb = ed - st
                para_locked = True
                para_rollbacks += 1

        tot_fb_segs += n_fb
        out_records.append(
            {
                "eval_id": row["eval_id"],
                "discipline": row.get("discipline", "econ_fin"),
                "subset": row["subset"],
                "input_text": orig_p,
                "output_text": joined,
                "meta": {
                    "mode": "ours_three_tier",
                    "n_segments": ed - st,
                    "n_rewritten_segments": (ed - st) - n_fb,
                    "n_fallback_segments": n_fb,
                    "para_safety_locked": para_locked,
                    "tier3b_flagged": not t3b_done[p_i].get("ok", True),
                    "anchor_density": compute_anchor_density(orig_p),
                    "net_change_rate": compute_net_change_rate(orig_p, joined),
                },
            }
        )

    out_jsonl = GEN_DIR / f"{pref}_ours_three_tier.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in out_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    zfc_ok = sum(
        1 for rec in out_records
        if audit_econ_rewrite(rec["input_text"], rec["output_text"], forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption
    )
    mean_ncr = round(sum(rec["meta"]["net_change_rate"] for rec in out_records) / max(len(out_records), 1), 4)
    tot_wall = round(
        float(t12["base_mlx_wall_sec"]) + float(init_sel["wall_sec"]) + retry_mlx_sec + retry_t3a_wall + t3b_wall,
        2,
    )
    stats = {
        "mode": "ours_three_tier",
        "bench": pref,
        "n_paragraphs": len(out_records),
        "n_total_segments": len(flat_segs),
        "zero_factual_corruption_v21": round(zfc_ok / max(len(out_records), 1), 4),
        "mean_net_change_rate": mean_ncr,
        "phase1_t3a_passed_segments": int(init_sel["n_t3_passed"]),
        "phase1_retry_needed_segments": int(init_sel["n_retry_needed"]),
        "phase2_retry_t12_nonempty_segments": len(retry_todo_indices),
        "phase3_retry_t3a_recovered_segments": n_retry_recovered,
        "tier3b_flagged_paragraphs": n_3b_flagged_paras,
        "tier3b_rechecked_paragraphs": n_3b_rechecks,
        "tier3b_backup_replacements": n_3b_replaced_with_backup,
        "tier3b_rolled_back_segments": n_3b_rolled_back_segs,
        "final_fallback_segments": tot_fb_segs,
        "segment_fallback_rate": round(tot_fb_segs / max(len(flat_segs), 1), 4),
        "paragraph_lock_rate": round(para_rollbacks / max(len(out_records), 1), 4),
        "api_calls_tier3a_init": int(t12["n_segs"] - init_sel["n_t12_empty"]),
        "api_calls_tier3a_retry": len(retry_todo_indices),
        "api_calls_tier3b": len(ref_rows) + n_3b_rechecks,
        "api_failures_total": int(init_sel["n_api_failed"]) + n_retry_api_fail + n_3b_api_fail,
        "wall_sec_total_pipeline": tot_wall,
        "sec_per_paragraph": round(tot_wall / max(len(out_records), 1), 3),
        "wall_sec_breakdown": {
            "base_mlx_and_extra": float(t12["base_mlx_wall_sec"]),
            "phase1_tier3a_wall": float(init_sel["wall_sec"]),
            "phase2_retry_mlx_wall": retry_mlx_sec,
            "phase3_retry_tier3a_wall": retry_t3a_wall,
            "phase3_tier3b_wall": t3b_wall,
        },
    }
    (GEN_DIR / f"{pref}_ours_three_tier.stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[FINAL {pref}_ours_three_tier] {json.dumps(stats, indent=2, ensure_ascii=False)}", flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-workers", type=int, default=28)
    args = ap.parse_args()
    ds_cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))["llm"]["providers"]["deepseek"]
    summary = {}
    for pref in ("econ", "md"):
        summary[pref] = finalize_bench(pref, ds_cfg, max_workers=args.max_workers)
    (RES_DIR / "three_tier_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("=== PHASE 3 OURS_THREE_TIER COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
