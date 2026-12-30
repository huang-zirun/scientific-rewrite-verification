#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step B (0% GPU — Pure DeepSeek API): Read-Only Fluency-First Selection (`best_id`)
+ Enhanced Stage 3b Cross-Sentence Audit for `Ours (Full v2)`.

Strictly read-only & detector-free:
  - Never edits a single token produced by the local 4B base model.
  - Upgrades Stage 3a from blind `argmax R` to Critic-ranked `ranked_passing_ids`
    (natural, publication-ready academic prose first; substantive restructuring as
    tie-breaker among equally fluent candidates) in the SAME single API call per segment.
  - Sharpens Stage 3a `usable` rubric (rejects verbless caption fragments, missing head
    nouns, awkward phrase repetition, telegraphic colons) and Stage 3b cross-sentence
    audit (adds consecutive identical discourse-transition check, e.g., back-to-back
    "However,").
  - Resumable JSONL caching under `usability_v2/cache/`.

Scopes supported:
  - `reval36`          : the 36 `ours_three_tier` paragraphs from `reval_54` (fast pilot)
  - `paired40_unchanged`: the 33 unchanged paragraphs in the 40-para stratified benchmark
  - `all_unchanged465` : all 389 unchanged paragraphs across Econ (174) + Four-Disc (215)
  - `all465`           : full 465 cleaned paragraphs (requires cleaned MLX/T12 overlay
                         `usability_v2/cache/{econ,md}_cleaned_seg_t12.json` for the 125
                         cleaned segments)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import requests

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
CFG_PATH = ROOT / "config.json"
EXP24 = ROOT / "data" / "results"
TT_DIR = EXP24 / "three_tier"
TT_CACHE = TT_DIR / "cache"
AV_GEN_DIR = ROOT / "supporting" / "deberta_verifier" / "results" / "generations"
P1_MOD = ROOT / "supporting" / "econ_hip_v1" / "src" / "modeling"
SKILL_SCRIPTS = ROOT / "src" / "verifiers"

V2_DIR = EXP24 / "usability_v2"
V2_CACHE = V2_DIR / "cache"
V2_GEN = V2_DIR / "generations"
V2_RES = V2_DIR / "results"

for p in (P1_MOD, SKILL_SCRIPTS, EXP24 / "src", TT_DIR / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from check_econ_rewrite_en import audit_econ_rewrite  # noqa: E402
from phase3_finalize_three_tier import normalize_retry_cands_file  # noqa: E402
from tier1_symbolic_en import compute_anchor_density, compute_net_change_rate  # noqa: E402

TIER3A_BESTID_PROMPT = """You are a strict academic copy-editor auditing candidate rewrites of a quantitative scientific sentence. Do NOT rewrite anything; ONLY judge each candidate C1..Ck independently against SOURCE and rank the passing candidates.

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
   - "Y" ONLY if faithful is "Y" AND the candidate is a grammatically complete, natural, publication-ready scholarly English sentence that can be placed verbatim into a peer-reviewed journal without editing:
     * Must be a complete grammatical sentence with proper main verb (reject verbless title/caption fragments or broken predicate coordination).
     * No missing articles, prepositions, or head nouns (e.g., reject "by 2.8% relative" missing "improvement").
     * No subject-verb disagreement, comma splices, run-on joins, awkward calques, or unnatural phrase repetition (e.g., repeating "in terms of" three times in one sentence).
     * Formal academic register (reject informal telegraphic labels like "An example:" or broken syntax) and no stray raw LaTeX/formatting escapes.
   - Note: If SOURCE itself already contains a non-standard term/spelling inherited identically in the candidate, do NOT reject purely for preserving that inherited source token; judge whether the candidate's own phrasing and grammar are clean.
   - Minor spacing differences around parentheses or semicolons alone do NOT make a candidate unusable.
   - If faithful is "N", usable MUST be "N".
3. ranked_passing_ids (list of candidate IDs):
   - Include ONLY candidates with faithful == "Y" AND usable == "Y".
   - Order them from BEST to WORST for direct journal publication:
     * First priority: most natural, fluent, idiomatic academic English (cleanest syntax, zero stiffness or awkwardness).
     * Tie-breaker among equally natural and fluent candidates: prefer the candidate that varies sentence structure and phrasing more substantially from SOURCE.
     * NEVER rank a clumsier or more awkward candidate ahead of a cleaner one merely because it changes more words.
   - If NO candidate has both faithful == "Y" and usable == "Y", return [].

Return ONLY a single valid JSON object with no markdown fences or extra text (keep your internal reasoning concise and decisive):
{{"results": [{{"id": "C1", "faithful": "Y", "usable": "Y"}}, ...], "ranked_passing_ids": ["C2", "C1"]}}

[SOURCE]
{source}

[CANDIDATES]
{candidates_block}"""

TIER3B_V2_PROMPT = """You are a strict academic copy-editor performing a final paragraph-level cross-sentence consistency and flow audit. Do NOT rewrite anything; ONLY compare the numbered REWRITTEN paragraph sentences [1]..[m] against the ORIGINAL paragraph.

Check ONLY for real paragraph-level or publication-blocking defects:
1. Dangling cross-sentence coreference or broken pronoun reference ("this", "they", "these results") whose antecedent disappeared or shifted.
2. Dropped first-mention acronym definition (an acronym is defined on first mention in ORIGINAL, but the full name was dropped in REWRITTEN leaving an undefined acronym).
3. Cross-sentence factual contradiction or attribution mismatch between sentences.
4. Awkward cross-sentence discourse repetition or broken flow (e.g., two consecutive sentences starting with the exact same contrast transition such as "However, ... However, ..." when ORIGINAL used distinct transitions).
5. Any obvious residual sentence-level factual/scope error or publication-blocking grammatical defect (verbless fragment, broken predicate coordination, missing head noun, glaring unnatural repetition) missed in sentence-by-sentence review.

Do NOT flag harmless stylistic differences, sentence-order variations, minor punctuation spacing, or pre-existing quirks that are already identical to ORIGINAL.
If the paragraph is factually faithful and publication-ready as a cohesive academic paragraph, return:
{{"ok": true}}
Otherwise, identify ONLY the specific 1-based sentence indices `[1]..[m]` that contain defects and need backup substitution or rollback:
{{"ok": false, "bad_indices": [2, 5], "reason": "one concise sentence explaining the defect"}}

Return ONLY a single valid JSON object with no markdown fences or extra text (keep internal reasoning concise and decisive).

[ORIGINAL PARAGRAPH]
{orig_para}

[REWRITTEN PARAGRAPH (numbered sentences [1]..[{n_sents}])]
{numbered_rew}"""


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def cand_pool_hash(src_seg: str, cands: List[Dict[str, Any]]) -> str:
    payload = src_seg + "\n|||\n" + "\n---\n".join(c["text"] for c in cands)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def para_audit_hash(orig_para: str, rew_segs: List[str]) -> str:
    payload = orig_para + "\n|||\n" + "\n---\n".join(rew_segs)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def order_cands_neutral(cands: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deterministic ordering neutral with respect to NCR (`R`) to prevent C1=argmax-R position bias.
    Sorts by descending entailment harmonic score, then canonical SHA-1 of text."""
    return sorted(
        cands,
        key=lambda c: (-round(float(c.get("harm", 0.9)), 4), hashlib.sha1(c["text"].encode("utf-8")).hexdigest()),
    )


def parse_tier3a_bestid_json(raw_text: str, expected_ids: List[str]) -> Tuple[Dict[str, Dict[str, str]], List[str]]:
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
        raise ValueError(f"Invalid Tier3a-v2 JSON structure: {s[:220]!r}")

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
            raise ValueError(f"Missing candidate {eid} in keys={list(out.keys())}")

    passing_set = [eid for eid in expected_ids if out[eid]["faithful"] == "Y" and out[eid]["usable"] == "Y"]
    raw_rank = obj.get("ranked_passing_ids")
    if raw_rank is None and obj.get("best_id"):
        raw_rank = [obj["best_id"]]
    ranked: List[str] = []
    if isinstance(raw_rank, list):
        for x in raw_rank:
            cid = str(x).strip().upper()
            if cid in passing_set and cid not in ranked:
                ranked.append(cid)
    # Append any passing candidates omitted from ranked_passing_ids in neutral order
    for cid in passing_set:
        if cid not in ranked:
            ranked.append(cid)
    return out, ranked


def _single_deepseek_tier3a_v2_req(
    src_seg: str,
    cands_labeled: List[Tuple[str, str]],
    ds_cfg: Dict[str, Any],
    max_tokens: int = 8192,
    timeout: int = 120,
) -> Tuple[Dict[str, Dict[str, str]], List[str], Dict[str, Any]]:
    expected_ids = [cid for cid, _ in cands_labeled]
    cands_block = "\n".join(f"{cid}: {txt}" for cid, txt in cands_labeled)
    prompt = TIER3A_BESTID_PROMPT.format(source=src_seg, candidates_block=cands_block)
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
    verdicts, ranked = parse_tier3a_bestid_json(content, expected_ids)
    return verdicts, ranked, {
        "call_sec": round(time.time() - t0, 3),
        "has_reasoning": bool(msg.get("reasoning_content")),
        "usage": data.get("usage", {}),
    }


def call_deepseek_tier3a_v2(
    src_seg: str,
    cands_neutral: List[Dict[str, Any]],
    ds_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    labeled = [(f"C{i+1}", c["text"]) for i, c in enumerate(cands_neutral)]
    last_err = ""
    for att in range(1, 4):
        try:
            mt = 8192 if att == 1 else 12288
            verdicts, ranked, meta = _single_deepseek_tier3a_v2_req(src_seg, labeled, ds_cfg, max_tokens=mt, timeout=120)
            return {
                "api_ok": True,
                "attempts": att,
                "split_fallback": False,
                "verdicts": verdicts,
                "ranked_passing_ids": ranked,
                **meta,
            }
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {str(exc)[:180]}"
            time.sleep(min(2.0 * att, 6.0))

    # Split fallback: audit individually, then rank passing candidates if >=2 pass
    if len(labeled) > 1:
        merged_v: Dict[str, Dict[str, str]] = {}
        tot_sec = 0.0
        any_r = False
        all_ok = True
        for cid, txt in labeled:
            c_ok = False
            for sub_att in range(1, 3):
                try:
                    v1, _, m1 = _single_deepseek_tier3a_v2_req(
                        src_seg, [(cid, txt)], ds_cfg, max_tokens=8192, timeout=120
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
            passing_labeled = [
                (cid, txt) for cid, txt in labeled
                if merged_v[cid]["faithful"] == "Y" and merged_v[cid]["usable"] == "Y"
            ]
            ranked = [cid for cid, _ in passing_labeled]
            if len(passing_labeled) >= 2:
                try:
                    _, ranked_sub, m_rk = _single_deepseek_tier3a_v2_req(
                        src_seg, passing_labeled, ds_cfg, max_tokens=8192, timeout=120
                    )
                    ranked = ranked_sub
                    tot_sec += float(m_rk["call_sec"])
                except Exception:
                    pass
            return {
                "api_ok": True,
                "attempts": 4,
                "split_fallback": True,
                "verdicts": merged_v,
                "ranked_passing_ids": ranked,
                "call_sec": round(tot_sec, 3),
                "has_reasoning": any_r,
                "usage": {},
            }

    return {
        "api_ok": False,
        "attempts": 5,
        "split_fallback": True,
        "verdicts": {},
        "ranked_passing_ids": [],
        "call_sec": 0.0,
        "error": last_err,
    }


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
        raise ValueError(f"Invalid Tier3b-v2 JSON: {s[:200]!r}")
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


def call_deepseek_tier3b_v2(
    orig_para: str,
    rew_segs: List[str],
    ds_cfg: Dict[str, Any],
    max_retries: int = 4,
) -> Dict[str, Any]:
    numbered = "\n".join(f"[{i+1}] {s}" for i, s in enumerate(rew_segs))
    prompt = TIER3B_V2_PROMPT.format(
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
                "usage": data.get("usage", {}),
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


def get_paired40_ids(cleaned_465: Dict[str, List[Dict[str, Any]]], seed: int = 20261221) -> List[str]:
    rng = random.Random(seed)
    picked: List[str] = []
    for sub in ("H2L", "G"):
        picked.extend(r["eval_id"] for r in rng.sample([r for r in cleaned_465["econ"] if r["subset"] == sub], 10))
    discs = sorted(set(r["discipline"] for r in cleaned_465["md"]))
    for i, d in enumerate(discs):
        n_h2l = 3 if i < 2 else 2
        picked.extend(
            r["eval_id"] for r in rng.sample([r for r in cleaned_465["md"] if r["discipline"] == d and r["subset"] == "H2L"], n_h2l)
        )
        picked.extend(
            r["eval_id"] for r in rng.sample([r for r in cleaned_465["md"] if r["discipline"] == d and r["subset"] == "G"], 5 - n_h2l)
        )
    return picked


def resolve_target_ids(scope: str, cleaned_465: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Set[str]]:
    if scope == "reval36":
        rev_key = json.loads((EXP24 / "annotation/_key/key_reval_54.json").read_text(encoding="utf-8"))
        ids = {k["eval_id"] for k in rev_key if k["system"] == "ours_three_tier"}
        return {
            "econ": {r["eval_id"] for r in cleaned_465["econ"] if r["eval_id"] in ids},
            "md": {r["eval_id"] for r in cleaned_465["md"] if r["eval_id"] in ids},
        }
    elif scope == "paired40_unchanged":
        p40 = set(get_paired40_ids(cleaned_465))
        return {
            "econ": {r["eval_id"] for r in cleaned_465["econ"] if r["eval_id"] in p40 and not r["changed"]},
            "md": {r["eval_id"] for r in cleaned_465["md"] if r["eval_id"] in p40 and not r["changed"]},
        }
    elif scope == "all_unchanged465":
        return {
            "econ": {r["eval_id"] for r in cleaned_465["econ"] if not r["changed"]},
            "md": {r["eval_id"] for r in cleaned_465["md"] if not r["changed"]},
        }
    elif scope == "all465":
        return {
            "econ": {r["eval_id"] for r in cleaned_465["econ"]},
            "md": {r["eval_id"] for r in cleaned_465["md"]},
        }
    else:
        raise ValueError(f"Unknown scope: {scope}")


def select_winner_and_backups(
    ranked_passing: List[Dict[str, Any]], policy: str
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Select winner + fluency-ordered backups from strict (faithful=Y & usable=Y) candidates.
    Policies (all 100% detector-free & read-only):
      - `best_id`: Critic rank #1 (most natural); backups = rest in Critic rank order.
      - `top2_argmax_r`: Higher-R candidate among Critic's top-2 most fluent passing candidates;
                         backups = remaining passing candidates in Critic fluency order.
      - `strict_argmax_r`: Highest-R candidate among all strictly certified passing candidates;
                           backups = remaining passing candidates in Critic fluency order.
    """
    if policy == "best_id":
        return ranked_passing[0], ranked_passing[1:]
    elif policy == "top2_argmax_r":
        top2 = ranked_passing[:2]
        winner = max(top2, key=lambda x: (x["ncr"], x["harm"]))
        backups = [c for c in ranked_passing if c["text"] != winner["text"]]
        return winner, backups
    elif policy == "strict_argmax_r":
        winner = max(ranked_passing, key=lambda x: (x["ncr"], x["harm"]))
        backups = [c for c in ranked_passing if c["text"] != winner["text"]]
        return winner, backups
    else:
        raise ValueError(f"Unknown selection_policy: {policy}")


def run_bench_v2(
    pref: str,
    target_ids: Set[str],
    cleaned_rows: List[Dict[str, Any]],
    ds_cfg: Dict[str, Any],
    scope: str,
    selection_policy: str = "strict_argmax_r",
    max_workers: int = 24,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    ref_rows = load_jsonl(AV_GEN_DIR / f"{pref}_v2_acad_verifier_targeted_retry.jsonl")
    t12 = json.loads((TT_CACHE / f"{pref}_t12_survivors.json").read_text(encoding="utf-8"))
    spans: List[Tuple[int, int]] = [tuple(x) for x in t12["spans"]]
    flat_segs: List[str] = list(t12["flat_segs"])
    t12_per_seg: List[List[Dict[str, Any]]] = [list(x) for x in t12["t12_per_seg"]]
    retry_map, _ = normalize_retry_cands_file(TT_CACHE / f"{pref}_tier3_retry_cands.json", flat_segs)

    # Optional overlay for cleaned segments (produced by run_cleaned_mlx_subset.py when GPU is free)
    cleaned_overlay_p = V2_CACHE / f"{pref}_cleaned_seg_t12.json"
    cleaned_overlay: Dict[int, Dict[str, Any]] = {}
    if cleaned_overlay_p.exists():
        raw_ov = json.loads(cleaned_overlay_p.read_text(encoding="utf-8"))
        for k, v in raw_ov.get("segments", {}).items():
            cleaned_overlay[int(k)] = v

    # Optional Phase-2 low-temp MLX retry overlay for newly rejected Stage-3a-v2 segments
    extra_retry_p = V2_CACHE / f"{pref}_v2_extra_retry_t12.json"
    extra_retry_ov: Dict[int, List[Dict[str, Any]]] = {}
    if extra_retry_p.exists():
        raw_er = json.loads(extra_retry_p.read_text(encoding="utf-8"))
        for k, v in raw_er.get("segments", {}).items():
            extra_retry_ov[int(k)] = v.get("retry_t12", [])

    # Map target paragraph indices
    cl_by_id = {r["eval_id"]: r for r in cleaned_rows}
    target_para_indices: List[int] = [i for i, r in enumerate(ref_rows) if r["eval_id"] in target_ids]
    print(f"[{pref}/{scope}] Target paragraphs: {len(target_para_indices)}", flush=True)

    # Build effective segment text + combined/init candidate pools
    use_cleaned_text = (scope != "reval36")
    eff_seg_text: Dict[int, str] = {}
    init_pools: Dict[int, List[Dict[str, Any]]] = {}
    retry_pools: Dict[int, List[Dict[str, Any]]] = {}

    for p_i in target_para_indices:
        eid = ref_rows[p_i]["eval_id"]
        st, ed = spans[p_i]
        for s_i in range(st, ed):
            if use_cleaned_text and s_i in cleaned_overlay:
                ov = cleaned_overlay[s_i]
                eff_seg_text[s_i] = ov["cleaned_seg"]
                init_pools[s_i] = order_cands_neutral(ov["init_t12"])
                retry_pools[s_i] = order_cands_neutral(ov.get("retry_t12", []))
            else:
                eff_seg_text[s_i] = flat_segs[s_i]
                init_pools[s_i] = order_cands_neutral(t12_per_seg[s_i])
                # Merge original cached retry pool with any v2 extra low-temp retry pool (dedup by text)
                merged_r: List[Dict[str, Any]] = []
                seen_r: Set[str] = set()
                for c in list(retry_map.get(s_i, [])) + list(extra_retry_ov.get(s_i, [])):
                    if c["text"] not in seen_r:
                        seen_r.add(c["text"])
                        merged_r.append(c)
                retry_pools[s_i] = order_cands_neutral(merged_r)

    # Load resumable Stage 3a v2 cache (keyed by pool hash so reval36 -> all465 reuses 100%!)
    t3a_cache_p = V2_CACHE / "tier3a_bestid_cache.jsonl"
    t3a_cache: Dict[str, Dict[str, Any]] = {}
    for rec in load_jsonl(t3a_cache_p):
        if rec.get("api_ok") and rec.get("pool_hash"):
            t3a_cache[rec["pool_hash"]] = rec

    # Phase 1: Stage 3a on init pools
    init_jobs: Dict[str, Tuple[int, str, List[Dict[str, Any]]]] = {}
    for p_i in target_para_indices:
        st, ed = spans[p_i]
        for s_i in range(st, ed):
            pool = init_pools[s_i]
            if not pool:
                continue
            ph = cand_pool_hash(eff_seg_text[s_i], pool)
            if ph not in t3a_cache and ph not in init_jobs:
                init_jobs[ph] = (s_i, eff_seg_text[s_i], pool)

    lock = threading.Lock()
    t0 = time.time()
    n_t3a_fail = 0
    if init_jobs:
        print(f"[{pref}/{scope}] Running Stage 3a best_id on {len(init_jobs)} uncached init segments...", flush=True)
        with t3a_cache_p.open("a", encoding="utf-8") as cf:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                futs = {
                    ex.submit(call_deepseek_tier3a_v2, src_s, pool, ds_cfg): (ph, s_i, len(pool))
                    for ph, (s_i, src_s, pool) in init_jobs.items()
                }
                done_c = 0
                for fut in concurrent.futures.as_completed(futs):
                    ph, s_i, n_c = futs[fut]
                    res = fut.result()
                    rec = {"pool_hash": ph, "stage": "init", "pref": pref, "seg_idx": s_i, "n_cands": n_c, **res}
                    with lock:
                        if rec["api_ok"]:
                            t3a_cache[ph] = rec
                        else:
                            n_t3a_fail += 1
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cf.flush()
                        done_c += 1
                        if done_c % 50 == 0 or done_c == len(init_jobs):
                            print(
                                f"  [Tier3a-v2 init {pref}] {done_c}/{len(init_jobs)} done (fails={n_t3a_fail}, {time.time()-t0:.1f}s)",
                                flush=True,
                            )

    # Extract init selections and identify segments needing retry audit
    selections: Dict[int, Dict[str, Any]] = {}
    retry_jobs: Dict[str, Tuple[int, str, List[Dict[str, Any]]]] = {}
    n_init_pass = 0
    n_retry_needed = 0
    n_retry_has_pool = 0

    for p_i in target_para_indices:
        st, ed = spans[p_i]
        for s_i in range(st, ed):
            pool = init_pools[s_i]
            passed_cands: List[Dict[str, Any]] = []
            if pool:
                ph = cand_pool_hash(eff_seg_text[s_i], pool)
                rec = t3a_cache.get(ph)
                if rec and rec.get("api_ok"):
                    id_to_c = {f"C{i+1}": c for i, c in enumerate(pool)}
                    for cid in rec["ranked_passing_ids"]:
                        if cid in id_to_c:
                            passed_cands.append(id_to_c[cid])
            if passed_cands:
                n_init_pass += 1
                win, bkp = select_winner_and_backups(passed_cands, selection_policy)
                selections[s_i] = {
                    "winner": win,
                    "backups": bkp,
                    "n_passing": len(passed_cands),
                    "from_retry": False,
                }
            else:
                n_retry_needed += 1
                rpool = retry_pools[s_i]
                if rpool:
                    n_retry_has_pool += 1
                    rph = cand_pool_hash(eff_seg_text[s_i], rpool)
                    if rph not in t3a_cache and rph not in retry_jobs:
                        retry_jobs[rph] = (s_i, eff_seg_text[s_i], rpool)

    # Export any unchanged segments that failed Stage 3a v2 init AND have no cached retry pool yet
    missing_retry_items: List[Dict[str, Any]] = []
    for p_i in target_para_indices:
        st, ed = spans[p_i]
        for s_i in range(st, ed):
            if s_i not in selections and not retry_pools[s_i] and s_i not in cleaned_overlay:
                missing_retry_items.append(
                    {
                        "seg_idx": s_i,
                        "para_idx": p_i,
                        "eval_id": ref_rows[p_i]["eval_id"],
                        "text": eff_seg_text[s_i],
                        "existing_cands": [c["text"] for c in init_pools[s_i]],
                    }
                )
    if scope in ("all_unchanged465", "all465"):
        (V2_CACHE / f"{pref}_v2_extra_retry_needed.json").write_text(
            json.dumps({"bench": pref, "scope": scope, "n_segments": len(missing_retry_items), "items": missing_retry_items}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"[{pref}/{scope}] Exported {len(missing_retry_items)} segments missing Phase-2 retry pool -> {pref}_v2_extra_retry_needed.json", flush=True)

    # Phase 2: Stage 3a on cached retry pools
    if retry_jobs:
        print(f"[{pref}/{scope}] Running Stage 3a best_id on {len(retry_jobs)} uncached retry segments...", flush=True)
        t0_r = time.time()
        with t3a_cache_p.open("a", encoding="utf-8") as cf:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                futs = {
                    ex.submit(call_deepseek_tier3a_v2, src_s, pool, ds_cfg): (ph, s_i, len(pool))
                    for ph, (s_i, src_s, pool) in retry_jobs.items()
                }
                done_c = 0
                for fut in concurrent.futures.as_completed(futs):
                    ph, s_i, n_c = futs[fut]
                    res = fut.result()
                    rec = {"pool_hash": ph, "stage": "retry", "pref": pref, "seg_idx": s_i, "n_cands": n_c, **res}
                    with lock:
                        if rec["api_ok"]:
                            t3a_cache[ph] = rec
                        else:
                            n_t3a_fail += 1
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cf.flush()
                        done_c += 1
                        if done_c % 50 == 0 or done_c == len(retry_jobs):
                            print(
                                f"  [Tier3a-v2 retry {pref}] {done_c}/{len(retry_jobs)} done (fails={n_t3a_fail}, {time.time()-t0_r:.1f}s)",
                                flush=True,
                            )

    n_retry_rec = 0
    for p_i in target_para_indices:
        st, ed = spans[p_i]
        for s_i in range(st, ed):
            if s_i in selections:
                continue
            rpool = retry_pools[s_i]
            if not rpool:
                continue
            rph = cand_pool_hash(eff_seg_text[s_i], rpool)
            rec = t3a_cache.get(rph)
            if not rec or not rec.get("api_ok"):
                continue
            id_to_c = {f"C{i+1}": c for i, c in enumerate(rpool)}
            passed_cands = [id_to_c[cid] for cid in rec["ranked_passing_ids"] if cid in id_to_c]
            if passed_cands:
                n_retry_rec += 1
                win, bkp = select_winner_and_backups(passed_cands, selection_policy)
                selections[s_i] = {
                    "winner": win,
                    "backups": bkp,
                    "n_passing": len(passed_cands),
                    "from_retry": True,
                }

    # Phase 3: Stage 3b v2 paragraph-level cross-sentence audit
    t3b_cache_p = V2_CACHE / "tier3b_v2_cache.jsonl"
    t3b_cache: Dict[str, Dict[str, Any]] = {}
    for rec in load_jsonl(t3b_cache_p):
        if rec.get("api_ok") and rec.get("audit_hash"):
            t3b_cache[rec["audit_hash"]] = rec

    para_orig_text: Dict[int, str] = {}
    para_cur_segs: Dict[int, List[str]] = {}
    t3b_jobs: Dict[str, Tuple[int, str, List[str]]] = {}

    for p_i in target_para_indices:
        eid = ref_rows[p_i]["eval_id"]
        st, ed = spans[p_i]
        orig_p = cl_by_id[eid]["cleaned_input"] if use_cleaned_text else ref_rows[p_i]["input_text"]
        para_orig_text[p_i] = orig_p
        segs_p = [selections[s_i]["winner"]["text"] if s_i in selections else eff_seg_text[s_i] for s_i in range(st, ed)]
        para_cur_segs[p_i] = segs_p
        ah = para_audit_hash(orig_p, segs_p)
        if ah not in t3b_cache and ah not in t3b_jobs:
            t3b_jobs[ah] = (p_i, orig_p, segs_p)

    n_t3b_fail = 0
    if t3b_jobs:
        print(f"[{pref}/{scope}] Running Stage 3b v2 audit on {len(t3b_jobs)} uncached paragraphs...", flush=True)
        t0_3b = time.time()
        with t3b_cache_p.open("a", encoding="utf-8") as cf:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, 20)) as ex:
                futs = {
                    ex.submit(call_deepseek_tier3b_v2, orig_p, segs_p, ds_cfg): (ah, p_i)
                    for ah, (p_i, orig_p, segs_p) in t3b_jobs.items()
                }
                done_p = 0
                for fut in concurrent.futures.as_completed(futs):
                    ah, p_i = futs[fut]
                    res = fut.result()
                    rec = {"audit_hash": ah, "pref": pref, "para_idx": p_i, "eval_id": ref_rows[p_i]["eval_id"], **res}
                    with lock:
                        if rec["api_ok"]:
                            t3b_cache[ah] = rec
                        else:
                            n_t3b_fail += 1
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cf.flush()
                        done_p += 1
                        if done_p % 50 == 0 or done_p == len(t3b_jobs):
                            print(
                                f"  [Tier3b-v2 {pref}] {done_p}/{len(t3b_jobs)} done (fails={n_t3b_fail}, {time.time()-t0_3b:.1f}s)",
                                flush=True,
                            )

    # Apply Stage 3b backup substitution (using fluency-ranked backups!) or rollback
    n_3b_flagged = 0
    n_3b_backup_rep = 0
    n_3b_rb_segs = 0
    final_segs_by_para: Dict[int, List[str]] = {}
    fb_flags_by_para: Dict[int, List[bool]] = {}
    recheck_jobs: List[Tuple[int, List[int], List[str], List[bool]]] = []

    for p_i in target_para_indices:
        st, ed = spans[p_i]
        segs_p = list(para_cur_segs[p_i])
        fbs_p = [(s_i not in selections) for s_i in range(st, ed)]
        ah = para_audit_hash(para_orig_text[p_i], segs_p)
        v = t3b_cache.get(ah, {"ok": True, "bad_indices": []})
        if v.get("ok", True) or not v.get("bad_indices"):
            final_segs_by_para[p_i] = segs_p
            fb_flags_by_para[p_i] = fbs_p
            continue

        n_3b_flagged += 1
        used_backup = False
        for one_based in v["bad_indices"]:
            loc_i = one_based - 1
            s_i = st + loc_i
            if s_i in selections and selections[s_i].get("backups"):
                segs_p[loc_i] = selections[s_i]["backups"][0]["text"]
                fbs_p[loc_i] = False
                used_backup = True
            else:
                segs_p[loc_i] = eff_seg_text[s_i]
                fbs_p[loc_i] = True
                n_3b_rb_segs += 1
        if used_backup:
            recheck_jobs.append((p_i, v["bad_indices"], segs_p, fbs_p))
        else:
            final_segs_by_para[p_i] = segs_p
            fb_flags_by_para[p_i] = fbs_p

    if recheck_jobs:
        print(f"[{pref}/{scope}] Rechecking {len(recheck_jobs)} paragraphs after Stage 3b backup substitution...", flush=True)
        with t3b_cache_p.open("a", encoding="utf-8") as cf:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(recheck_jobs), 16)) as ex:
                futs = {}
                for (p_i, orig_bads, segs_mod, fbs_mod) in recheck_jobs:
                    ah2 = para_audit_hash(para_orig_text[p_i], segs_mod)
                    if ah2 in t3b_cache:
                        futs[None if False else ex.submit(lambda r=t3b_cache[ah2]: r)] = (ah2, p_i, orig_bads, segs_mod, fbs_mod, True)
                    else:
                        futs[ex.submit(call_deepseek_tier3b_v2, para_orig_text[p_i], segs_mod, ds_cfg)] = (ah2, p_i, orig_bads, segs_mod, fbs_mod, False)
                for fut in concurrent.futures.as_completed(futs):
                    ah2, p_i, orig_bads, segs_mod, fbs_mod, was_cached = futs[fut]
                    st, ed = spans[p_i]
                    v2 = fut.result()
                    if not was_cached:
                        rec2 = {"audit_hash": ah2, "pref": pref, "para_idx": p_i, "eval_id": ref_rows[p_i]["eval_id"], "recheck": True, **v2}
                        with lock:
                            if rec2.get("api_ok"):
                                t3b_cache[ah2] = rec2
                            cf.write(json.dumps(rec2, ensure_ascii=False) + "\n")
                            cf.flush()
                    if v2.get("ok", True):
                        final_segs_by_para[p_i] = segs_mod
                        fb_flags_by_para[p_i] = fbs_mod
                        n_3b_backup_rep += sum(1 for b in orig_bads if not fbs_mod[b - 1])
                    else:
                        to_rb = set(v2.get("bad_indices", [])) | set(orig_bads)
                        for one_based in to_rb:
                            loc_i = one_based - 1
                            if 0 <= loc_i < (ed - st):
                                segs_mod[loc_i] = eff_seg_text[st + loc_i]
                                if not fbs_mod[loc_i]:
                                    fbs_mod[loc_i] = True
                                    n_3b_rb_segs += 1
                        final_segs_by_para[p_i] = segs_mod
                        fb_flags_by_para[p_i] = fbs_mod

    # Final assembly with v2.1 paragraph-level symbolic safety lock
    out_records: List[Dict[str, Any]] = []
    tot_segs = 0
    tot_fb = 0
    para_locks = 0
    for p_i in target_para_indices:
        row = ref_rows[p_i]
        st, ed = spans[p_i]
        orig_p = para_orig_text[p_i]
        segs_p = list(final_segs_by_para[p_i])
        fbs_p = list(fb_flags_by_para[p_i])
        joined = " ".join(segs_p).strip()
        n_fb = sum(1 for f in fbs_p if f)
        para_locked = False
        if not audit_econ_rewrite(orig_p, joined, forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption:
            repaired = list(segs_p)
            for loc_s in range(ed - st):
                repaired[loc_s] = eff_seg_text[st + loc_s]
                if audit_econ_rewrite(orig_p, " ".join(repaired), forbid_ai_cliches=False, strict_acronyms=False).zero_factual_corruption:
                    joined = " ".join(repaired).strip()
                    if not fbs_p[loc_s]:
                        n_fb += 1
                    break
            else:
                joined = orig_p
                n_fb = ed - st
                para_locked = True
                para_locks += 1
        tot_segs += (ed - st)
        tot_fb += n_fb
        ah_init = para_audit_hash(orig_p, para_cur_segs[p_i])
        out_records.append(
            {
                "eval_id": row["eval_id"],
                "discipline": row.get("discipline", "econ_fin"),
                "subset": row["subset"],
                "input_text": orig_p,
                "output_text": joined,
                "meta": {
                    "mode": f"ours_three_tier_v2_{selection_policy}",
                    "scope": scope,
                    "selection_policy": selection_policy,
                    "n_segments": ed - st,
                    "n_rewritten_segments": (ed - st) - n_fb,
                    "n_fallback_segments": n_fb,
                    "para_safety_locked": para_locked,
                    "tier3b_flagged": not t3b_cache.get(ah_init, {"ok": True}).get("ok", True),
                    "tier3b_reason": t3b_cache.get(ah_init, {}).get("reason", ""),
                    "anchor_density": compute_anchor_density(orig_p),
                    "net_change_rate": compute_net_change_rate(orig_p, joined),
                },
            }
        )

    mean_ncr = round(sum(r["meta"]["net_change_rate"] for r in out_records) / max(len(out_records), 1), 4)
    stats = {
        "bench": pref,
        "scope": scope,
        "selection_policy": selection_policy,
        "n_paragraphs": len(out_records),
        "n_segments": tot_segs,
        "mean_net_change_rate": mean_ncr,
        "init_passed_segs": n_init_pass,
        "retry_needed_segs": n_retry_needed,
        "retry_has_pool_segs": n_retry_has_pool,
        "retry_recovered_segs": n_retry_rec,
        "tier3b_flagged_paras": n_3b_flagged,
        "tier3b_backup_replacements": n_3b_backup_rep,
        "tier3b_rolled_back_segs": n_3b_rb_segs,
        "final_fallback_segs": tot_fb,
        "segment_fallback_rate": round(tot_fb / max(tot_segs, 1), 4),
        "para_safety_locks": para_locks,
        "api_fails_t3a": n_t3a_fail,
        "api_fails_t3b": n_t3b_fail,
    }
    return out_records, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["reval36", "paired40_unchanged", "all_unchanged465", "all465"], required=True)
    ap.add_argument("--selection-policy", choices=["strict_argmax_r", "top2_argmax_r", "best_id"], default="strict_argmax_r")
    ap.add_argument("--max-workers", type=int, default=24)
    args = ap.parse_args()

    V2_CACHE.mkdir(parents=True, exist_ok=True)
    V2_GEN.mkdir(parents=True, exist_ok=True)
    V2_RES.mkdir(parents=True, exist_ok=True)

    ds_cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))["llm"]["providers"]["deepseek"]
    cleaned_465 = json.loads((V2_DIR / "cleaned_465_inputs.json").read_text(encoding="utf-8"))
    targets = resolve_target_ids(args.scope, cleaned_465)

    tag = f"{args.scope}_{args.selection_policy}" if args.selection_policy != "strict_argmax_r" else args.scope
    summary: Dict[str, Any] = {}
    for pref in ("econ", "md"):
        recs, stats = run_bench_v2(
            pref,
            targets[pref],
            cleaned_465[pref],
            ds_cfg,
            scope=args.scope,
            selection_policy=args.selection_policy,
            max_workers=args.max_workers,
        )
        out_p = V2_GEN / f"{pref}_ours_v2_{tag}.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary[pref] = stats
        print(f"[DONE {pref}/{tag}] {json.dumps(stats, ensure_ascii=False)}", flush=True)

    sum_p = V2_RES / f"step_b_{tag}_summary.json"
    sum_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== STEP B ({tag}) COMPLETE -> {sum_p} ===", flush=True)


if __name__ == "__main__":
    main()
