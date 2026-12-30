#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a strictly zero-overlap, 4-discipline balanced, pre-Nov-2022 human paragraph pool
(1,600 unique papers: 400 per discipline; 1,440 train + 160 dev) for training an independent
in-domain AI-text detector (Experiment B).

Excludes EVERY paper ID appearing in ANY file under:
  - internal_only/training_data/econ_hip_v1/*.jsonl
  - internal_only/training_data/multidomain_v2/*.jsonl
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np
import pyarrow.parquet as pq

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "paper").is_dir() and (p / "data").is_dir())
V1_DATA = ROOT / "supporting" / "econ_hip_v1" / "data"
V2_DATA = ROOT / "supporting" / "multidomain_v2" / "data"
V1_SHARDS = ROOT / "sources" / "261117-英文经管实证语料" / "arxiv_markdown_shards"
V2_SOURCES = ROOT / "sources" / "261117-跨学科定量实证语料"
V2_SRC = ROOT / "supporting" / "multidomain_v2" / "src"
OUT_DIR = ROOT / "data" / "results" / "baselines" / "indep_detector_data"

if str(V2_SRC) not in sys.path:
    sys.path.insert(0, str(V2_SRC))

import pull_multidomain_sources as pms  # noqa: E402

TARGET_PER_DISC = 400
TRAIN_PER_DISC = 360  # 200 H2L + 160 G
DEV_PER_DISC = 40     # 22 H2L + 18 G
TRAIN_H2L_PER_DISC = 200
DEV_H2L_PER_DISC = 22


def norm_raw_id(v: str) -> str:
    s = str(v or "").strip()
    if ":" in s:
        s = s.split(":", 1)[1]
    return s.strip()


def collect_all_banned_ids() -> tuple[Set[str], Dict[str, int]]:
    banned_raw: Set[str] = set()
    per_file_counts: Dict[str, int] = {}
    for ddir in (V1_DATA, V2_DATA):
        for jf in sorted(ddir.glob("*.jsonl")):
            if jf.name == "raid_abstracts_paired_200.jsonl":
                continue
            f_ids: Set[str] = set()
            for ln in jf.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                for k in ("doc_id", "arxiv_id", "pmcid"):
                    raw = norm_raw_id(r.get(k, ""))
                    if raw:
                        f_ids.add(raw)
            per_file_counts[f"{ddir.parent.name}/{jf.name}"] = len(f_ids)
            banned_raw |= f_ids
    return banned_raw, per_file_counts


def extract_econ_quantitative_tiered(
    doc_row: Dict[str, Any], banned_raw: Set[str]
) -> List[Dict[str, Any]]:
    """Extracts pre-2022-11 quantitative econ/finance paragraphs from unused papers.
    Because v1+v2 already harvested all papers passing the strictest heading+3-number filter
    in the 25 local econ/q-fin shards, we rank unused papers across quality tiers:
      tier 3: wc 100-265, >=3 nums, >=2 econ kw, >=1 qual, >=3 anchors
      tier 2: wc 100-265, >=2 nums, >=2 econ kw, >=1 qual, >=2 anchors
      tier 1: wc 100-265, >=2 nums, >=1 econ kw, >=1 qual, >=2 anchors
      tier 0: wc  85-265, >=2 nums, >=1 econ kw, >=2 anchors
    """
    aid = norm_raw_id(doc_row.get("arxiv_id", ""))
    if not aid or aid in banned_raw:
        return []
    published = str(doc_row.get("published") or "")
    if not published or published[:10] >= "2022-11-01":
        return []
    text = str(doc_row.get("text") or "")
    if len(text) < 1500:
        return []

    dom_re = pms.DOMAIN_KW["econ_fin"]
    current_heading = "Body"
    out: List[Dict[str, Any]] = []

    for blk in re.split(r"\n\s*\n", text):
        b = blk.strip()
        if not b:
            continue
        if b.startswith("#"):
            lines_h = re.sub(r"^#+\s*", "", b).splitlines()
            current_heading = lines_h[0][:120] if lines_h else "Section"
            continue
        if pms.SKIP_SECTION_KW.search(current_heading):
            continue
        cleaned = pms.clean_scientific_paragraph(b)
        if not cleaned:
            continue
        wc = len(cleaned.split())
        if wc < 85 or wc > 265:
            continue
        if not (cleaned[0].isupper() and cleaned.endswith(".")):
            continue
        if sum(c.isalpha() for c in cleaned) / max(len(cleaned), 1) < 0.63:
            continue

        num_hits = pms.NUM_QUANT_RE.findall(cleaned)
        dom_hits = dom_re.findall(cleaned)
        qual_hits = pms.QUALIFIER_RE.findall(cleaned)
        if len(num_hits) < 2 or len(dom_hits) < 1:
            continue
        anchors, density, bucket = pms.compute_anchor_info(cleaned)
        if len(anchors) < 2:
            continue

        if wc >= 100 and len(num_hits) >= 3 and len(dom_hits) >= 2 and len(qual_hits) >= 1 and len(anchors) >= 3:
            tier = 3
        elif wc >= 100 and len(num_hits) >= 2 and len(dom_hits) >= 2 and len(qual_hits) >= 1:
            tier = 2
        elif wc >= 100 and len(qual_hits) >= 1:
            tier = 1
        else:
            tier = 0

        out.append(
            {
                "doc_id": f"arxiv:{aid}",
                "arxiv_id": aid,
                "discipline": "econ_fin",
                "source_repo": "ragarwal/arxiv-markdown",
                "division": str(doc_row.get("division", "")),
                "categories": str(doc_row.get("categories", "")),
                "published": published[:10],
                "license": "arXiv-pre2022-open",
                "title": str(doc_row.get("title", "")).strip(),
                "section": current_heading,
                "word_count": wc,
                "human_text": cleaned,
                "protected_items": anchors[:18],
                "anchor_density": density,
                "density_bucket": bucket,
                "score": len(dom_hits) + min(len(num_hits), 6),
                "econ_tier": tier,
            }
        )
    out.sort(key=lambda x: (x["econ_tier"], x["score"], -abs(x["word_count"] - 175)), reverse=True)
    return out[:1]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    banned_raw, per_file_counts = collect_all_banned_ids()
    print(f"[Audit] Collected {len(banned_raw)} banned unique raw doc IDs across all v1+v2 data files.", flush=True)

    # Also collect all existing human_text hashes across v1+v2 to guarantee zero text duplication
    banned_text_hashes: Set[str] = set()
    for ddir in (V1_DATA, V2_DATA):
        for jf in sorted(ddir.glob("*.jsonl")):
            if jf.name == "raid_abstracts_paired_200.jsonl":
                continue
            for ln in jf.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                for k in ("human_text", "target_text"):
                    txt = r.get(k)
                    if isinstance(txt, str) and txt.strip():
                        banned_text_hashes.add(hashlib.sha1(txt.strip().encode("utf-8")).hexdigest())

    by_disc_docs: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)

    # 1. econ_fin from local v1 econ/q-fin shards
    for fp in sorted(V1_SHARDS.rglob("*.parquet")):
        tbl = pq.read_table(fp, columns=["arxiv_id", "published", "division", "categories", "title", "text"])
        for row in tbl.to_pylist():
            ps = extract_econ_quantitative_tiered(row, banned_raw)
            if ps:
                c = ps[0]
                h = hashlib.sha1(c["human_text"].encode("utf-8")).hexdigest()
                if h not in banned_text_hashes and c["doc_id"] not in by_disc_docs["econ_fin"]:
                    by_disc_docs["econ_fin"][c["doc_id"]] = c

    # 2. cs_ai, biomed_clin (q-bio), stat_eng from local v2 arxiv_shards
    shard_map = [
        ("cs_ai", sorted((V2_SOURCES / "arxiv_shards" / "cs").rglob("*.parquet"))),
        ("biomed_clin", sorted((V2_SOURCES / "arxiv_shards" / "q-bio").rglob("*.parquet"))),
        (
            "stat_eng",
            sorted((V2_SOURCES / "arxiv_shards" / "stat").rglob("*.parquet"))
            + sorted((V2_SOURCES / "arxiv_shards" / "eess").rglob("*.parquet")),
        ),
    ]
    for dom, files in shard_map:
        for fp in files:
            tbl = pq.read_table(fp, columns=["arxiv_id", "published", "division", "categories", "title", "text"])
            for row in tbl.to_pylist():
                ps = pms.extract_arxiv_paragraphs(row, dom, banned_raw)
                if ps:
                    c = ps[0]
                    h = hashlib.sha1(c["human_text"].encode("utf-8")).hexdigest()
                    if h not in banned_text_hashes and c["doc_id"] not in by_disc_docs[dom]:
                        by_disc_docs[dom][c["doc_id"]] = c

    # 3. EuropePMC CC-BY clinical paragraphs for biomed_clin
    epmc_rows = pq.read_table(V2_SOURCES / "europepmc_ccby_clinical_pre2022.parquet").to_pylist()
    for row in epmc_rows:
        did = str(row.get("doc_id") or "")
        raw_id = norm_raw_id(did) or norm_raw_id(row.get("arxiv_id", ""))
        pub = str(row.get("published") or "")[:10]
        if not raw_id or raw_id in banned_raw or not pub or pub >= "2022-11-01":
            continue
        txt = str(row.get("human_text") or "").strip()
        h = hashlib.sha1(txt.encode("utf-8")).hexdigest()
        if not txt or h in banned_text_hashes:
            continue
        if did not in by_disc_docs["biomed_clin"]:
            by_disc_docs["biomed_clin"][did] = dict(row)

    for dom in ("econ_fin", "cs_ai", "biomed_clin", "stat_eng"):
        print(f"[Pool] {dom:12s}: {len(by_disc_docs[dom])} unique unused pre-2022-11 docs", flush=True)
        assert len(by_disc_docs[dom]) >= TARGET_PER_DISC, f"Insufficient unused docs for {dom}"

    rng = np.random.default_rng(20261124)
    selected: List[Dict[str, Any]] = []
    econ_tier_counts: Counter[int] = Counter()

    for dom in ("econ_fin", "cs_ai", "biomed_clin", "stat_eng"):
        dmap = by_disc_docs[dom]
        if dom == "econ_fin":
            # Prioritize higher quantitative tiers first, shuffle within each tier
            by_tier: Dict[int, List[str]] = defaultdict(list)
            for did, rec in dmap.items():
                by_tier[int(rec.get("econ_tier", 0))].append(did)
            chosen_ids: List[str] = []
            for t in (3, 2, 1, 0):
                t_ids = sorted(by_tier[t])
                rng.shuffle(t_ids)
                for did in t_ids:
                    chosen_ids.append(did)
                    econ_tier_counts[t] += 1
                    if len(chosen_ids) >= TARGET_PER_DISC:
                        break
                if len(chosen_ids) >= TARGET_PER_DISC:
                    break
            # Shuffle the 400 selected econ docs so train/dev have identical tier distribution!
            rng.shuffle(chosen_ids)
        elif dom == "biomed_clin":
            # Include all unused EuropePMC CC-BY clinical docs (up to 177) + random q-bio docs to reach 400
            pmc_ids = sorted(d for d in dmap if d.startswith("pmc:"))
            qbio_ids = sorted(d for d in dmap if not d.startswith("pmc:"))
            rng.shuffle(pmc_ids)
            rng.shuffle(qbio_ids)
            chosen_ids = pmc_ids[: min(len(pmc_ids), 180)]
            need = TARGET_PER_DISC - len(chosen_ids)
            chosen_ids.extend(qbio_ids[:need])
            rng.shuffle(chosen_ids)
        else:
            all_ids = sorted(dmap.keys())
            rng.shuffle(all_ids)
            chosen_ids = all_ids[:TARGET_PER_DISC]

        assert len(chosen_ids) == TARGET_PER_DISC
        train_ids = chosen_ids[:TRAIN_PER_DISC]
        dev_ids = chosen_ids[TRAIN_PER_DISC : TRAIN_PER_DISC + DEV_PER_DISC]

        for idx, did in enumerate(train_ids):
            rec = dict(dmap[did])
            rec["split"] = "train"
            rec["subset"] = "H2L" if idx < TRAIN_H2L_PER_DISC else "G"
            rec["sample_id"] = f"INDEP_TRAIN_{dom.upper()}_{idx:04d}_{rec['subset']}"
            selected.append(rec)

        for idx, did in enumerate(dev_ids):
            rec = dict(dmap[did])
            rec["split"] = "dev"
            rec["subset"] = "H2L" if idx < DEV_H2L_PER_DISC else "G"
            rec["sample_id"] = f"INDEP_DEV_{dom.upper()}_{idx:04d}_{rec['subset']}"
            selected.append(rec)

    # Final strict zero-overlap verification
    train_raw_ids = {norm_raw_id(r["doc_id"]) for r in selected if r["split"] == "train"}
    dev_raw_ids = {norm_raw_id(r["doc_id"]) for r in selected if r["split"] == "dev"}
    all_raw_ids = train_raw_ids | dev_raw_ids
    assert len(selected) == TARGET_PER_DISC * 4
    assert len(all_raw_ids) == len(selected), "Duplicate doc_id detected!"
    assert len(train_raw_ids & dev_raw_ids) == 0, "Overlap between indep train and dev!"
    assert len(all_raw_ids & banned_raw) == 0, "Overlap with existing 2,640 banned papers!"
    assert all(str(r["published"])[:10] < "2022-11-01" for r in selected), "Post-cutoff paper detected!"
    sel_hashes = {hashlib.sha1(r["human_text"].encode("utf-8")).hexdigest() for r in selected}
    assert len(sel_hashes) == len(selected), "Duplicate human_text detected!"
    assert len(sel_hashes & banned_text_hashes) == 0, "Text hash overlap with existing corpus!"

    raw_out = OUT_DIR / "raw_selected_1600.jsonl"
    with raw_out.open("w", encoding="utf-8") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "created_at": "2026-11-24",
        "total_selected_papers": len(selected),
        "train_papers": len(train_raw_ids),
        "dev_papers": len(dev_raw_ids),
        "cutoff_policy": "published < 2022-11-01 (100% verified)",
        "banned_existing_unique_raw_ids": len(banned_raw),
        "banned_per_file_doc_counts": per_file_counts,
        "overlap_with_existing_v1_v2_all_files": 0,
        "overlap_train_vs_dev": 0,
        "overlap_human_text_sha1": 0,
        "by_split_and_discipline": {
            sp: dict(Counter(r["discipline"] for r in selected if r["split"] == sp))
            for sp in ("train", "dev")
        },
        "by_split_and_subset": {
            sp: dict(Counter(r["subset"] for r in selected if r["split"] == sp))
            for sp in ("train", "dev")
        },
        "econ_fin_tier_counts": {str(k): int(v) for k, v in sorted(econ_tier_counts.items())},
        "biomed_source_counts": dict(
            Counter("europepmc_ccby" if r["doc_id"].startswith("pmc:") else "arxiv_qbio" for r in selected if r["discipline"] == "biomed_clin")
        ),
        "train_doc_ids": sorted(r["doc_id"] for r in selected if r["split"] == "train"),
        "dev_doc_ids": sorted(r["doc_id"] for r in selected if r["split"] == "dev"),
    }
    (OUT_DIR / "paper_ids_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("=== ZERO-OVERLAP 1,600-PAPER HUMAN POOL BUILT ===", flush=True)
    print(
        json.dumps(
            {k: v for k, v in manifest.items() if k not in ("train_doc_ids", "dev_doc_ids", "banned_per_file_doc_counts")},
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
