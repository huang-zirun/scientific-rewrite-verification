#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build full Four-Discipline (240 papers x 4 conditions) v3 two-pass blind evaluation datasets.

Protocol v3 (scientifically de-biased, zero system patching):
  - Full population: all 240 Four-Discipline test papers (60 per discipline x 4 disciplines;
    30 H2L polished + 30 G outline-generated per discipline; 1 paragraph per paper = strictly independent).
  - Four matched conditions on exact same 240 input drafts (0 input mismatches):
      1. unmodified_input      (verbatim control)
      2. inst_deepseek_prompt  (DeepSeek-V4.1-Flash single-pass prompt)
      3. ours_wo_critic        (Stage 1+2 without Stage 3 Critic)
      4. ours_full             (Main paper Table 2 Ours (Full): md_ours_three_tier.jsonl)
  - Pass 1 (Monadic Publishability, 1-4 ordinal scale):
      * 960 unique items (240 x 4) + 48 blind intra-rater duplicate anchors (12 per system) = 1,008 items.
      * SOURCE and all diffs are 100% hidden. Every 6-item batch contains 6 distinct papers.
  - Pass 2 (Comparative Faithfulness E1..E10 + Edit Quality Delta):
      * 720 rewritten items (240 x 3 non-identity systems) + 36 blind intra-rater duplicate anchors
        (12 per system) = 756 items.
      * `unmodified_input` (exact identity) is deterministically scored FAITHFUL=Y / PRESERVED
        and excluded from Pass 2 so zero-diff items never unblind the control condition.
      * Every 3-item (Neon) and 4-item (Carbon) batch contains strictly distinct papers.
  - Calibration examples strictly drawn from Rewriter Dev (159 paragraphs) with hard 0-overlap assertion.
"""
from __future__ import annotations

import difflib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
EXP24 = ROOT / "data" / "results"
V3_DIR = EXP24 / "blind_eval_v3_md240"
KEY_DIR = V3_DIR / "_key"
PKG_DIR = ROOT / "data" / "blind_eval_v3" / "wave1"

DEV_PATH = ROOT / "supporting" / "multidomain_v2" / "data" / "dev_quant_multidomain_en.jsonl"
SRC_FULL = EXP24 / "three_tier" / "generations" / "md_ours_three_tier.jsonl"
SRC_WO = ROOT / "supporting" / "deberta_verifier" / "results" / "generations" / "md_v2_acad_verifier_targeted_retry.jsonl"
SRC_DS = EXP24 / "baselines" / "generations" / "md_inst_deepseek_prompt.jsonl"

SYSTEMS_ALL = ("unmodified_input", "inst_deepseek_prompt", "ours_wo_critic", "ours_full")
SYSTEMS_REW = ("inst_deepseek_prompt", "ours_wo_critic", "ours_full")


def load_map(path: Path) -> Dict[str, Dict[str, Any]]:
    return {
        r["eval_id"]: r
        for r in (json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip())
    }


def detect_context_type(text: str) -> str:
    t = text.strip()
    if re.match(r"^(Figure|Fig\.?|Table|Panel)\s*[\dA-Za-z\(\)]*\s*[:\.\-]", t, re.IGNORECASE):
        return "Figure/Table Caption or Visual Summary"
    return "Body Paragraph (Results / Methods Excerpt)"


def compact_word_diff(src: str, rew: str) -> str:
    tok = lambda s: re.findall(r"\S+", s)
    a, b = tok(src), tok(rew)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    chunks: List[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        elif tag == "replace":
            chunks.append(f'REPLACE: "{" ".join(a[i1:i2])}" -> "{" ".join(b[j1:j2])}"')
        elif tag == "delete":
            chunks.append(f'DELETE: "{" ".join(a[i1:i2])}"')
        elif tag == "insert":
            chunks.append(f'INSERT: "{" ".join(b[j1:j2])}"')
    return "\n".join(chunks)


def pack_distinct_batches(items: List[Dict[str, Any]], batch_size: int, seed: int) -> List[List[Dict[str, Any]]]:
    """Pack items into batches of size `batch_size` with zero duplicate eval_ids within any batch."""
    rng = random.Random(seed)
    pool = list(items)
    for attempt in range(50):
        rng.shuffle(pool)
        # Greedy coloring by eval_id into n_batches buckets
        n_batches = (len(pool) + batch_size - 1) // batch_size
        buckets: List[List[Dict[str, Any]]] = [[] for _ in range(n_batches)]
        used_eids: List[set] = [set() for _ in range(n_batches)]
        ok = True
        # Place items grouped by eval_id (most frequent first) so duplicates spread across distant buckets
        by_eid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for it in pool:
            by_eid[it["eval_id"]].append(it)
        groups = list(by_eid.values())
        rng.shuffle(groups)
        groups.sort(key=len, reverse=True)
        for grp in groups:
            # Find candidate buckets with room and not containing this eval_id
            avail = [bi for bi in range(n_batches) if len(buckets[bi]) < batch_size and grp[0]["eval_id"] not in used_eids[bi]]
            if len(avail) < len(grp):
                ok = False
                break
            # Prefer least filled buckets for balanced distribution
            rng.shuffle(avail)
            avail.sort(key=lambda bi: len(buckets[bi]))
            for it, bi in zip(grp, avail[:len(grp)]):
                buckets[bi].append(it)
                used_eids[bi].add(it["eval_id"])
        if ok:
            for b in buckets:
                rng.shuffle(b)
                assert len({x["eval_id"] for x in b}) == len(b)
            rng.shuffle(buckets)
            return buckets
    raise RuntimeError("Failed to pack distinct batches")


def verify_dev_zero_overlap(test_eval_ids: set, test_prefixes: set) -> Dict[str, Any]:
    dev_rows = [json.loads(ln) for ln in DEV_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    overlap = [
        r["sample_id"]
        for r in dev_rows
        if r.get("sample_id") in test_eval_ids or r["source_text"].strip()[:80] in test_prefixes
    ]
    assert not overlap, f"Dev-Test overlap detected: {overlap}"
    return {"dev_total": len(dev_rows), "overlap_with_test240": 0}


def main() -> None:
    V3_DIR.mkdir(parents=True, exist_ok=True)
    KEY_DIR.mkdir(parents=True, exist_ok=True)
    PKG_DIR.mkdir(parents=True, exist_ok=True)
    (V3_DIR / "cache").mkdir(exist_ok=True)
    (V3_DIR / "results").mkdir(exist_ok=True)
    (V3_DIR / "logs").mkdir(exist_ok=True)

    m_full = load_map(SRC_FULL)
    m_wo = load_map(SRC_WO)
    m_ds = load_map(SRC_DS)
    eids = sorted(set(m_full) & set(m_wo) & set(m_ds))
    assert len(eids) == 240, f"Expected 240 eval_ids, got {len(eids)}"

    # Hard check exact input alignment and Dev zero overlap
    test_prefixes = set()
    for e in eids:
        s0 = m_full[e]["input_text"].strip()
        assert m_wo[e]["input_text"].strip() == s0, f"wo input mismatch on {e}"
        assert m_ds[e]["input_text"].strip() == s0, f"ds input mismatch on {e}"
        assert m_full[e]["output_text"].strip() != s0, f"exact identity in ours_full on {e}"
        assert m_wo[e]["output_text"].strip() != s0, f"exact identity in ours_wo on {e}"
        assert m_ds[e]["output_text"].strip() != s0, f"exact identity in ds on {e}"
        test_prefixes.add(s0[:80])
    dev_check = verify_dev_zero_overlap(set(eids), test_prefixes)

    # ---------------- PASS 1: MONADIC PUBLISHABILITY (960 unique + 48 blind anchors = 1,008) ----------------
    rng1 = random.Random(20261222)
    p1_base: List[Dict[str, Any]] = []
    for e in eids:
        meta = m_full[e]
        src = meta["input_text"].strip()
        sys_texts = {
            "unmodified_input": src,
            "inst_deepseek_prompt": m_ds[e]["output_text"].strip(),
            "ours_wo_critic": m_wo[e]["output_text"].strip(),
            "ours_full": meta["output_text"].strip(),
        }
        for s_name in SYSTEMS_ALL:
            txt = sys_texts[s_name]
            p1_base.append({
                "eval_id": e,
                "discipline": meta["discipline"],
                "subset": meta["subset"],
                "system": s_name,
                "is_anchor": False,
                "anchor_of_key": None,
                "context_type": detect_context_type(txt),
                "text": txt,
            })

    # Add 48 blind intra-rater anchors (12 per system, stratified 3 per discipline)
    p1_anchors: List[Dict[str, Any]] = []
    for s_name in SYSTEMS_ALL:
        for disc in sorted({m_full[e]["discipline"] for e in eids}):
            cands = [x for x in p1_base if x["system"] == s_name and x["discipline"] == disc]
            picked = rng1.sample(cands, 3)
            for orig in picked:
                cp = dict(orig)
                cp["is_anchor"] = True
                cp["anchor_of_key"] = f"{orig['eval_id']}__{orig['system']}"
                p1_anchors.append(cp)
    assert len(p1_anchors) == 48

    p1_all = p1_base + p1_anchors
    p1_batches = pack_distinct_batches(p1_all, batch_size=6, seed=202612221)
    p1_ordered: List[Dict[str, Any]] = []
    idx = 1
    for b in p1_batches:
        for it in b:
            it["item"] = f"M{idx:04d}"
            p1_ordered.append(it)
            idx += 1
    assert len(p1_ordered) == 1008

    # Map anchor_of_item IDs for direct intra-rater verification
    orig_id_map = {f"{x['eval_id']}__{x['system']}": x["item"] for x in p1_ordered if not x["is_anchor"]}
    for x in p1_ordered:
        if x["is_anchor"]:
            x["anchor_of_item"] = orig_id_map[x["anchor_of_key"]]
        else:
            x["anchor_of_item"] = None

    # Save Pass 1 hidden key + public blinded payload
    (KEY_DIR / "key_pass1_monadic.json").write_text(json.dumps(p1_ordered, ensure_ascii=False, indent=2), encoding="utf-8")
    p1_blind_batches = [
        [
            {"item": x["item"], "context_type": x["context_type"], "text": x["text"]}
            for x in b
        ]
        for b in p1_batches
    ]
    (V3_DIR / "pass1_blind_batches_6.json").write_text(json.dumps(p1_blind_batches, ensure_ascii=False), encoding="utf-8")

    # ---------------- PASS 2: COMPARATIVE FAITHFULNESS & EDIT DELTA (720 unique + 36 blind anchors = 756) ----------------
    rng2 = random.Random(20261223)
    p2_base: List[Dict[str, Any]] = []
    for e in eids:
        meta = m_full[e]
        src = meta["input_text"].strip()
        sys_rew = {
            "inst_deepseek_prompt": m_ds[e]["output_text"].strip(),
            "ours_wo_critic": m_wo[e]["output_text"].strip(),
            "ours_full": meta["output_text"].strip(),
        }
        for s_name in SYSTEMS_REW:
            rew = sys_rew[s_name]
            p2_base.append({
                "eval_id": e,
                "discipline": meta["discipline"],
                "subset": meta["subset"],
                "system": s_name,
                "is_anchor": False,
                "anchor_of_key": None,
                "source": src,
                "rewrite": rew,
                "word_diff_hints": compact_word_diff(src, rew),
            })

    p2_anchors: List[Dict[str, Any]] = []
    for s_name in SYSTEMS_REW:
        for disc in sorted({m_full[e]["discipline"] for e in eids}):
            cands = [x for x in p2_base if x["system"] == s_name and x["discipline"] == disc]
            picked = rng2.sample(cands, 3)
            for orig in picked:
                cp = dict(orig)
                cp["is_anchor"] = True
                cp["anchor_of_key"] = f"{orig['eval_id']}__{orig['system']}"
                p2_anchors.append(cp)
    assert len(p2_anchors) == 36

    p2_all = p2_base + p2_anchors
    p2_batches_3 = pack_distinct_batches(p2_all, batch_size=3, seed=202612231)
    # Assign canonical C0001..C0756 IDs from the shuffled 3-item packing
    p2_ordered: List[Dict[str, Any]] = []
    idx = 1
    for b in p2_batches_3:
        for it in b:
            it["item"] = f"C{idx:04d}"
            p2_ordered.append(it)
            idx += 1
    assert len(p2_ordered) == 756

    orig_c_map = {f"{x['eval_id']}__{x['system']}": x["item"] for x in p2_ordered if not x["is_anchor"]}
    for x in p2_ordered:
        x["anchor_of_item"] = orig_c_map[x["anchor_of_key"]] if x["is_anchor"] else None

    # Also build distinct 4-item packing for Carbon High (strictly zero same-paper overlap in each 4-item batch)
    p2_batches_4 = pack_distinct_batches(p2_ordered, batch_size=4, seed=202612232)

    (KEY_DIR / "key_pass2_comparative.json").write_text(json.dumps(p2_ordered, ensure_ascii=False, indent=2), encoding="utf-8")

    def strip_p2(b):
        return [{"item": x["item"], "source": x["source"], "rewrite": x["rewrite"], "word_diff_hints": x["word_diff_hints"]} for x in b]

    (V3_DIR / "pass2_blind_batches_3.json").write_text(json.dumps([strip_p2(b) for b in p2_batches_3], ensure_ascii=False), encoding="utf-8")
    (V3_DIR / "pass2_blind_batches_4.json").write_text(json.dumps([strip_p2(b) for b in p2_batches_4], ensure_ascii=False), encoding="utf-8")

    # Summary manifest
    summary = {
        "protocol": "v3_two_pass_decoupled_md240",
        "dev_zero_overlap_check": dev_check,
        "n_papers": len(eids),
        "disciplines": dict(Counter(m_full[e]["discipline"] for e in eids)),
        "subsets": dict(Counter(m_full[e]["subset"] for e in eids)),
        "pass1": {"unique_items": 960, "blind_anchors": 48, "total_items": 1008, "batches_of_6": len(p1_batches)},
        "pass2": {"unique_items": 720, "blind_anchors": 36, "total_items": 756, "batches_of_3": len(p2_batches_3), "batches_of_4": len(p2_batches_4)},
    }
    (V3_DIR / "manifest_v3_md240.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
