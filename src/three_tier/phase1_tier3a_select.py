#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 1 of `ours_three_tier`:
  - Loads frozen 11-17 base-model candidate pools (raw + extra retry) for Econ (225 paras, 1,309 segs)
    and Multidomain (240 paras, 1,459 segs).
  - Applies Tier 1 symbolic + zero-cost raw-LaTeX cleanliness gate + Tier 2 Academic DeBERTa
    (reusing `seg_t2_acad_cache.json` and computing only any missing pairs).
  - Runs Tier 3a audit-only joint selection via DeepSeek-V4.1-Flash (thinking mode enabled,
    audit-only — never rewrites text; strictly detector-free).
  - Among `faithful=='Y' and usable=='Y'` survivors, selects the candidate with highest
    `net_change_rate` (keeping all ranked passing candidates for Phase 3 Tier-3b backup).
  - Exports segments with zero passing candidates to `three_tier/cache/{econ,md}_tier3_retry_needed.json`
    for Phase 2 low-temperature base-model resampling by `@detectors`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
CFG_PATH = ROOT / "config.json"
P1_MOD = ROOT / "supporting" / "econ_hip_v1" / "src" / "modeling"
SKILL_SCRIPTS = ROOT / "src" / "verifiers"
P2_RAW_DIR = ROOT / "supporting" / "multidomain_v2" / "results" / "raw_segment_cands"
AV_DIR = ROOT / "supporting" / "deberta_verifier"
AV_RETRY_DIR = AV_DIR / "results" / "retry_cands"
AV_CKPT = AV_DIR / "checkpoints" / "academic_deberta_verifier_best"
T2_CACHE_PATH = ROOT / "supporting" / "native_precheck" / "results" / "seg_t2_acad_cache.json"

TT_DIR = ROOT / "data" / "results" / "three_tier"
CACHE_DIR = TT_DIR / "cache"

for p in (P1_MOD, SKILL_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from tier1_symbolic_en import check_tier1_segment  # noqa: E402

RAW_LATEX_BAD_TOKENS = (r"\%", r"\[", r"\]", "<=q")

TIER3A_PROMPT_TEMPLATE = """You are a strict academic copy-editor auditing candidate rewrites of a quantitative scientific sentence. Do NOT rewrite anything; ONLY judge each candidate C1..Ck independently against SOURCE.

CRITERIA:
1. faithful ("Y" or "N"):
   - "Y" ONLY if the candidate strictly preserves EVERY factual and logical detail of SOURCE:
     * Scope, population, subsample, control, and comparison conditions (no dropping or broadening qualifiers).
     * Attribution: prior literature vs. current authors (never turning cited authors' results into "we find/our results" or vice versa).
     * Exact numerical values, signs, units, and exact variable/group/entity bindings.
     * Causal vs. correlational strength and directional polarity (higher/lower, increase/decrease).
     * Statistical significance and epistemic hedging (do not drop "significant" or inflate/weaken certainty).
     * No invented steps/claims and no omitted substantive premises or findings.
   - Harmless syntactic restructuring, clause reordering, active/passive conversion, and synonymous academic phrasing are completely acceptable ("Y").
2. usable ("Y" or "N"):
   - "Y" ONLY if faithful is "Y" AND the candidate is publication-ready, natural scholarly English that can be placed directly into a peer-reviewed journal without editing:
     * No missing articles/prepositions, no subject-verb disagreement, no comma splices or run-on clause joins.
     * No broken grammar, awkward fragments, ungrammatical word order, uncountable-noun misuse, or stray raw LaTeX/formatting artifacts.
   - Minor spacing differences around parentheses or semicolons alone do NOT make a candidate unusable.
   - If faithful is "N", usable MUST be "N".

Return ONLY a single valid JSON object with no markdown fences or extra text (keep your reasoning concise and decisive; do not loop over minor stylistic details):
{{"results": [{{"id": "C1", "faithful": "Y", "usable": "Y"}}, ...]}}

[SOURCE]
{source}

[CANDIDATES]
{candidates_block}"""


def pair_key(src: str, cnd: str) -> str:
    return hashlib.sha1((src + "\n<SEP>\n" + cnd).encode("utf-8")).hexdigest()


def has_new_raw_latex(src: str, cand: str) -> bool:
    for tok in RAW_LATEX_BAD_TOKENS:
        if tok in cand and tok not in src:
            return True
    return False


def build_t12_survivors() -> Dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t2_cache: Dict[str, List[float]] = json.loads(T2_CACHE_PATH.read_text(encoding="utf-8"))
    cal = json.loads((AV_CKPT / "calibration_config.json").read_text(encoding="utf-8"))
    tf = float(cal["min_forward_prob"])
    tb = float(cal["min_backward_prob"])
    th = float(cal["min_harmonic_score"])

    # Step 1: Tier 1 + raw LaTeX cleanliness + dedup across both benchmarks
    raw_by_bench: Dict[str, Dict[str, Any]] = {}
    missing_pairs: Dict[str, Tuple[str, str]] = {}

    for pref in ("econ", "md"):
        raw = json.loads((P2_RAW_DIR / f"{pref}_v2_multidomain_twotier_seg_cands.json").read_text(encoding="utf-8"))
        extra = json.loads((AV_RETRY_DIR / f"{pref}_extra_retry_cands.json").read_text(encoding="utf-8"))
        extra_map: Dict[str, List[str]] = extra["extra_cands"]
        flat_segs: List[str] = raw["flat_segs"]
        cand_grid: List[List[str]] = raw["cand_grid"]

        t1_per_seg: List[List[Dict[str, Any]]] = []
        n_latex_filtered = 0
        for s_i, s_orig in enumerate(flat_segs):
            merged = list(cand_grid[s_i]) + list(extra_map.get(str(s_i), []))
            seen_txt = set()
            surv = []
            for c in merged:
                c_clean = (c or "").strip()
                if not c_clean or c_clean in seen_txt:
                    continue
                seen_txt.add(c_clean)
                if has_new_raw_latex(s_orig, c_clean):
                    n_latex_filtered += 1
                    continue
                chk = check_tier1_segment(
                    s_orig,
                    c_clean,
                    min_len_ratio=0.70,
                    max_len_ratio=1.32,
                    strict_acronyms=False,
                    forbid_ai_cliches=True,
                )
                if chk["passed"] and chk["net_change_rate"] >= 0.08:
                    pk = pair_key(s_orig, c_clean)
                    if pk not in t2_cache:
                        missing_pairs[pk] = (s_orig, c_clean)
                    surv.append(
                        {
                            "text": c_clean,
                            "ncr": float(chk["net_change_rate"]),
                            "pair_key": pk,
                        }
                    )
            t1_per_seg.append(surv)
        raw_by_bench[pref] = {
            "spans": raw["spans"],
            "flat_segs": flat_segs,
            "t1_per_seg": t1_per_seg,
            "n_latex_filtered": n_latex_filtered,
            "mlx_wall_sec": float(raw["mlx_wall_sec"]) + float(extra["extra_wall_sec"]),
        }
        print(
            f"[T1 {pref}] segs={len(flat_segs)}, segs_with_t1={sum(1 for x in t1_per_seg if x)}, "
            f"total_t1_cands={sum(len(x) for x in t1_per_seg)}, latex_filtered={n_latex_filtered}",
            flush=True,
        )

    # Step 2: Score any missing T2 pairs with Academic DeBERTa
    if missing_pairs:
        print(f"[T2] Scoring {len(missing_pairs)} cache-miss pairs with academic_deberta_verifier_best...", flush=True)
        from tier2_minicheck import MiniCheckBidirectionalVerifier  # noqa: E402

        verifier = MiniCheckBidirectionalVerifier(model_id=str(AV_CKPT))
        keys_list = list(missing_pairs.keys())
        srcs = [missing_pairs[k][0] for k in keys_list]
        cnds = [missing_pairs[k][1] for k in keys_list]
        fwds = verifier.score_pairs(srcs, cnds, batch_size=16)
        bwds = verifier.score_pairs(cnds, srcs, batch_size=16)
        for k, fp, bp in zip(keys_list, fwds, bwds):
            hm = 2.0 * fp * bp / max(fp + bp, 1e-8)
            t2_cache[k] = [round(float(fp), 5), round(float(bp), 5), round(float(hm), 5)]
        del verifier
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        gc.collect()
    else:
        print("[T2] 100% cache hit in seg_t2_acad_cache.json!", flush=True)

    # Step 3: Filter by Tier 2 thresholds and save
    out_summary: Dict[str, Any] = {}
    for pref in ("econ", "md"):
        info = raw_by_bench[pref]
        t12_per_seg: List[List[Dict[str, Any]]] = []
        for surv in info["t1_per_seg"]:
            kept = []
            for item in surv:
                fp, bp, hm = t2_cache[item["pair_key"]]
                if fp >= tf and bp >= tb and hm >= th:
                    kept.append(
                        {
                            "text": item["text"],
                            "ncr": item["ncr"],
                            "fwd": fp,
                            "bwd": bp,
                            "harm": hm,
                        }
                    )
            # Deterministic order: highest NCR first so C1..Ck is canonical
            kept.sort(key=lambda x: (x["ncr"], x["harm"]), reverse=True)
            t12_per_seg.append(kept)

        payload = {
            "bench": pref,
            "n_segs": len(info["flat_segs"]),
            "spans": info["spans"],
            "flat_segs": info["flat_segs"],
            "t12_per_seg": t12_per_seg,
            "n_latex_filtered": info["n_latex_filtered"],
            "base_mlx_wall_sec": info["mlx_wall_sec"],
            "thresholds": {"fwd": tf, "bwd": tb, "harm": th},
        }
        (CACHE_DIR / f"{pref}_t12_survivors.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
        n_nonempty = sum(1 for x in t12_per_seg if x)
        tot_c = sum(len(x) for x in t12_per_seg)
        print(
            f"[T1+T2 {pref}] non-empty segs={n_nonempty}/{len(t12_per_seg)}, "
            f"empty={len(t12_per_seg)-n_nonempty}, total_cands={tot_c} (avg {tot_c/max(n_nonempty,1):.2f}/seg)",
            flush=True,
        )
        out_summary[pref] = payload
    return out_summary


def parse_tier3a_json(raw_text: str, expected_ids: List[str]) -> Dict[str, Dict[str, str]]:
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
    if not isinstance(obj, dict) or not isinstance(obj.get("results"), list):
        raise ValueError(f"Invalid Tier3a JSON structure: {s[:200]!r}")

    out: Dict[str, Dict[str, str]] = {}
    for item in obj["results"]:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("id", "")).strip().upper()
        f = str(item.get("faithful", "")).strip().upper()
        u = str(item.get("usable", "")).strip().upper()
        if f not in ("Y", "N") or u not in ("Y", "N"):
            raise ValueError(f"Bad Y/N in item={item!r}")
        if f == "N":
            u = "N"
        out[cid] = {"faithful": f, "usable": u}

    for eid in expected_ids:
        if eid not in out:
            raise ValueError(f"Missing candidate {eid} in parsed keys={list(out.keys())}")
    return out


def _single_deepseek_tier3a_req(
    src_seg: str,
    cands_labeled: List[Tuple[str, str]],
    ds_cfg: Dict[str, Any],
    max_tokens: int = 8192,
    timeout: int = 120,
) -> Tuple[Dict[str, Dict[str, str]], Dict[str, Any]]:
    expected_ids = [cid for cid, _ in cands_labeled]
    cands_block = "\n".join(f"{cid}: {txt}" for cid, txt in cands_labeled)
    prompt = TIER3A_PROMPT_TEMPLATE.format(source=src_seg, candidates_block=cands_block)
    url = ds_cfg["base_url"].rstrip("/") + "/chat/completions"
    t0 = time.time()
    payload = {
        "model": ds_cfg["model"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    resp = requests.post(
        url,
        headers={"Authorization": f"Bearer {ds_cfg['api_key']}", "Content-Type": "application/json"},
        json=payload,
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    verdicts = parse_tier3a_json(content, expected_ids)
    return verdicts, {
        "call_sec": round(time.time() - t0, 3),
        "has_reasoning": bool(msg.get("reasoning_content")),
        "usage": data.get("usage", {}),
    }


def call_deepseek_tier3a(
    src_seg: str,
    cands: List[Dict[str, Any]],
    ds_cfg: Dict[str, Any],
    max_retries: int = 5,
) -> Dict[str, Any]:
    labeled = [(f"C{i+1}", c["text"]) for i, c in enumerate(cands)]
    last_err = ""
    # Attempts 1-2: joint evaluation of C1..Ck (fast path, 1 API call per segment)
    for att in range(1, 3):
        try:
            mt = 8192 if att == 1 else 12288
            verdicts, meta = _single_deepseek_tier3a_req(src_seg, labeled, ds_cfg, max_tokens=mt, timeout=120)
            return {
                "api_ok": True,
                "attempts": att,
                "split_fallback": False,
                "verdicts": verdicts,
                **meta,
            }
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {str(exc)[:180]}"
            time.sleep(min(2.0 * att, 6.0))

    # Attempts 3..max_retries: per-candidate split fallback (still DeepSeek thinking mode, avoids multi-cand overthinking)
    if len(labeled) > 1:
        merged_v: Dict[str, Dict[str, str]] = {}
        tot_sec = 0.0
        any_r = False
        all_ok = True
        for cid, txt in labeled:
            c_ok = False
            for sub_att in range(1, 4):
                try:
                    v1, m1 = _single_deepseek_tier3a_req(
                        src_seg, [(cid, txt)], ds_cfg, max_tokens=8192 if sub_att == 1 else 12288, timeout=120
                    )
                    merged_v[cid] = v1[cid]
                    tot_sec += float(m1["call_sec"])
                    any_r = any_r or bool(m1["has_reasoning"])
                    c_ok = True
                    break
                except Exception as exc:
                    last_err = f"split({cid}): {type(exc).__name__}: {str(exc)[:150]}"
                    time.sleep(2.0 * sub_att)
            if not c_ok:
                all_ok = False
                break
        if all_ok:
            return {
                "api_ok": True,
                "attempts": 3,
                "split_fallback": True,
                "call_sec": round(tot_sec, 3),
                "has_reasoning": any_r,
                "verdicts": merged_v,
                "usage": {},
            }

    return {
        "api_ok": False,
        "attempts": max_retries,
        "split_fallback": True,
        "call_sec": 0.0,
        "error": last_err,
        "verdicts": {},
    }


def run_tier3a_for_bench(
    pref: str,
    t12_payload: Dict[str, Any],
    ds_cfg: Dict[str, Any],
    max_workers: int = 28,
    smoke_limit: Optional[int] = None,
) -> Dict[str, Any]:
    flat_segs: List[str] = t12_payload["flat_segs"]
    t12_per_seg: List[List[Dict[str, Any]]] = t12_payload["t12_per_seg"]

    target_indices = [i for i in range(len(flat_segs)) if len(t12_per_seg[i]) > 0]
    if smoke_limit is not None:
        target_indices = target_indices[:smoke_limit]
        cache_path = CACHE_DIR / f"{pref}_tier3a_smoke_{smoke_limit}.jsonl"
    else:
        cache_path = CACHE_DIR / f"{pref}_tier3a_audit.jsonl"

    done_map: Dict[int, Dict[str, Any]] = {}
    if cache_path.exists():
        for ln in cache_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("api_ok"):
                done_map[int(r["seg_idx"])] = r
        print(f"[Tier3a {pref}] Resuming {len(done_map)}/{len(target_indices)} cached OK segments", flush=True)

    todo = [i for i in target_indices if i not in done_map]
    lock = threading.Lock()
    t0 = time.time()
    completed = len(done_map)
    n_fail = 0

    def _worker(seg_idx: int) -> Dict[str, Any]:
        res = call_deepseek_tier3a(flat_segs[seg_idx], t12_per_seg[seg_idx], ds_cfg)
        return {"seg_idx": seg_idx, "n_cands": len(t12_per_seg[seg_idx]), **res}

    if todo:
        with cache_path.open("a", encoding="utf-8") as cf:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                futs = [ex.submit(_worker, idx) for idx in todo]
                for fut in concurrent.futures.as_completed(futs):
                    rec = fut.result()
                    with lock:
                        done_map[int(rec["seg_idx"])] = rec
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cf.flush()
                        completed += 1
                        if not rec["api_ok"]:
                            n_fail += 1
                        if smoke_limit is not None or completed % 100 == 0 or completed == len(target_indices):
                            print(
                                f"[Tier3a {pref}] {completed}/{len(target_indices)} done "
                                f"(api_fails={n_fail}, elapsed={time.time()-t0:.1f}s)",
                                flush=True,
                            )

    wall_sec = round(time.time() - t0, 2)
    if smoke_limit is not None:
        ok_recs = [done_map[i] for i in target_indices if done_map[i].get("api_ok")]
        n_pass_seg = 0
        n_cands_tot = 0
        n_f_y = 0
        n_u_y = 0
        for idx in target_indices:
            rec = done_map[idx]
            if not rec.get("api_ok"):
                continue
            v = rec["verdicts"]
            n_cands_tot += len(v)
            f_y = sum(1 for x in v.values() if x["faithful"] == "Y")
            u_y = sum(1 for x in v.values() if x["faithful"] == "Y" and x["usable"] == "Y")
            n_f_y += f_y
            n_u_y += u_y
            if u_y > 0:
                n_pass_seg += 1
        summary = {
            "smoke_bench": pref,
            "n_segs": len(target_indices),
            "n_api_ok": len(ok_recs),
            "n_api_fail": len(target_indices) - len(ok_recs),
            "all_reasoning_enabled": all(r.get("has_reasoning") for r in ok_recs),
            "mean_call_sec": round(sum(r["call_sec"] for r in ok_recs) / max(len(ok_recs), 1), 3),
            "wall_sec": wall_sec,
            "cands_faithful_rate": round(n_f_y / max(n_cands_tot, 1), 4),
            "cands_usable_rate": round(n_u_y / max(n_cands_tot, 1), 4),
            "segs_with_passing_cand": f"{n_pass_seg}/{len(ok_recs)} ({n_pass_seg/max(len(ok_recs),1)*100:.1f}%)",
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        return summary

    # Full run: select winner (highest NCR among faithful=='Y' and usable=='Y') and export retry_needed
    selections: Dict[str, Any] = {}
    retry_needed: List[Dict[str, Any]] = []
    n_t12_empty = 0
    n_t3_rejected = 0
    n_t3_passed = 0
    n_api_fail_tot = 0
    total_api_retries = 0
    call_secs: List[float] = []

    for s_i, s_orig in enumerate(flat_segs):
        cands = t12_per_seg[s_i]
        if not cands:
            n_t12_empty += 1
            retry_needed.append(
                {"seg_idx": s_i, "text": s_orig, "cause": "tier12_empty", "n_t12_cands": 0}
            )
            continue

        rec = done_map[s_i]
        total_api_retries += max(int(rec.get("attempts", 1)) - 1, 0)
        if not rec.get("api_ok"):
            n_api_fail_tot += 1
            retry_needed.append(
                {"seg_idx": s_i, "text": s_orig, "cause": "tier3a_api_failed", "n_t12_cands": len(cands)}
            )
            continue

        call_secs.append(float(rec["call_sec"]))
        verdicts = rec["verdicts"]
        passing = []
        for k_i, c_obj in enumerate(cands):
            cid = f"C{k_i+1}"
            v = verdicts[cid]
            if v["faithful"] == "Y" and v["usable"] == "Y":
                passing.append(c_obj)

        # Already sorted by (ncr, harm) descending; sort explicitly to be 100% deterministic
        passing.sort(key=lambda x: (x["ncr"], x["harm"]), reverse=True)
        if passing:
            n_t3_passed += 1
            selections[str(s_i)] = {
                "winner": passing[0],
                "backups": passing[1:],
                "n_passing": len(passing),
                "n_t12_cands": len(cands),
            }
        else:
            n_t3_rejected += 1
            retry_needed.append(
                {
                    "seg_idx": s_i,
                    "text": s_orig,
                    "cause": "tier3a_all_rejected",
                    "n_t12_cands": len(cands),
                    "existing_cands": [c["text"] for c in cands],
                }
            )

    (CACHE_DIR / f"{pref}_tier3a_init_selections.json").write_text(
        json.dumps(
            {
                "bench": pref,
                "n_segs": len(flat_segs),
                "n_t3_passed": n_t3_passed,
                "n_t12_empty": n_t12_empty,
                "n_t3_rejected": n_t3_rejected,
                "n_retry_needed": len(retry_needed),
                "n_api_failed": n_api_fail_tot,
                "total_api_retries": total_api_retries,
                "wall_sec": wall_sec,
                "mean_call_sec": round(sum(call_secs) / max(len(call_secs), 1), 3),
                "selections": selections,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (CACHE_DIR / f"{pref}_tier3_retry_needed.json").write_text(
        json.dumps(
            {
                "bench": pref,
                "n_total_segments": len(flat_segs),
                "n_retry_needed": len(retry_needed),
                "retry_temps": [0.25, 0.40, 0.55],
                "items": retry_needed,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    summary = {
        "bench": pref,
        "n_segs": len(flat_segs),
        "n_t3_passed": n_t3_passed,
        "pass_rate_pct": round(n_t3_passed / max(len(flat_segs), 1) * 100, 2),
        "n_t12_empty": n_t12_empty,
        "n_t3_rejected": n_t3_rejected,
        "n_retry_needed": len(retry_needed),
        "retry_rate_pct": round(len(retry_needed) / max(len(flat_segs), 1) * 100, 2),
        "n_api_failed": n_api_fail_tot,
        "total_api_retries": total_api_retries,
        "mean_call_sec": round(sum(call_secs) / max(len(call_secs), 1), 3),
        "wall_sec": wall_sec,
    }
    print(f"[Phase1 {pref} SUMMARY] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, default=0, help="Run smoke test on N econ segments (e.g. 20)")
    ap.add_argument("--max-workers", type=int, default=28)
    args = ap.parse_args()

    ds_cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))["llm"]["providers"]["deepseek"]
    # Reuse cached t12 survivors if already built
    t12_all: Dict[str, Any] = {}
    if (CACHE_DIR / "econ_t12_survivors.json").exists() and (CACHE_DIR / "md_t12_survivors.json").exists():
        for pref in ("econ", "md"):
            t12_all[pref] = json.loads((CACHE_DIR / f"{pref}_t12_survivors.json").read_text(encoding="utf-8"))
        print("[T1+T2] Loaded cached econ/md t12 survivors.", flush=True)
    else:
        t12_all = build_t12_survivors()

    if args.smoke > 0:
        run_tier3a_for_bench("econ", t12_all["econ"], ds_cfg, max_workers=min(args.max_workers, 20), smoke_limit=args.smoke)
        return

    res = {}
    for pref in ("econ", "md"):
        res[pref] = run_tier3a_for_bench(pref, t12_all[pref], ds_cfg, max_workers=args.max_workers)
    (TT_DIR / "results" / "phase1_tier3a_summary.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("=== PHASE 1 TIER-3A COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
